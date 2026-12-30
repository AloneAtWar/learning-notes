"""Unit tests for Layer 1 (Sources), Layer 2 (Subtitles + Gate), and Layer 3 (ASR Fallback)."""

from __future__ import annotations

import base64
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.parse
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ln_cli
from ln_core.asr import (
    ASR_REGISTRY,
    ASREngine,
    AsrKitEngine,
    TranscribeOptions,
    find_asr_kit,
    transcribe_with_fallback,
)
from ln_core.config import load_config
from ln_core.errors import ConfigOrAuthError, FallbackError, TransientError
from ln_core.models import MediaMeta, TranscriptDoc, TranscriptSegment
from ln_core.shell import CmdResult
from ln_core.sources import BaiduNetdiskAdapter, YouTubeAdapter, resolve_source_adapter
from ln_core.sources.baidu_netdisk import (
    OpenListClient,
    decode_dav_href,
    encode_dav_path,
    parse_propfind_xml,
)
from ln_core.subtitles import (
    SubtitleChain,
    SubtitleContext,
    evaluate_transcript_language,
    parse_chunk_source_lines,
    parse_opencli_bilibili_json,
    parse_srt_or_vtt,
)


class SourcesSubtitlesASRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()

    def test_source_adapter_routing(self) -> None:
        self.assertEqual(resolve_source_adapter("https://www.bilibili.com/video/BV1demo000001", self.config).name, "bilibili")
        self.assertEqual(resolve_source_adapter("BV1demo000001", self.config).name, "bilibili")
        self.assertEqual(resolve_source_adapter("https://youtu.be/demoVid0001", self.config).name, "youtube")
        self.assertEqual(resolve_source_adapter("baidu-netdisk:/课程/第一讲.mp4", self.config).name, "baidu-netdisk")
        self.assertEqual(resolve_source_adapter("bdpan:/课程/第一讲.mp4", self.config).name, "baidu-netdisk")
        self.assertEqual(resolve_source_adapter("baidupan:/课程/第一讲.mp4", self.config).name, "baidu-netdisk")
        self.assertEqual(resolve_source_adapter("openlist:/课程/第一讲.mp4", self.config).name, "baidu-netdisk")
        self.assertEqual(
            resolve_source_adapter(
                "https://pan.baidu.com/disk/main#/index?category=all&path=%2F%E8%AF%BE%E7%A8%8B",
                self.config,
            ).name,
            "baidu-netdisk",
        )
        # QuarkPan adapter was removed; generic HTTP URLs fall back to web
        self.assertEqual(resolve_source_adapter("https://pan.quark.cn/s/xyz987", self.config).name, "web")
        self.assertEqual(resolve_source_adapter("https://example.com/article", self.config).name, "web")
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "demo.txt"
            f.write_text("hello", encoding="utf-8")
            self.assertEqual(resolve_source_adapter(str(f), self.config).name, "local")

    def test_baidu_netdisk_path_encoding_and_share_url_rejection(self) -> None:
        self.assertEqual(
            BaiduNetdiskAdapter.extract_remote_path("baidu-netdisk:/学习/第1讲.mp4"),
            "/学习/第1讲.mp4",
        )
        self.assertEqual(
            BaiduNetdiskAdapter.extract_remote_path(
                "https://pan.baidu.com/disk/main#/index?category=all&path=%2F%E5%AD%A6%E4%B9%A0%2F%E8%AF%BE%E7%A8%8B"
            ),
            "/学习/课程",
        )
        with self.assertRaises(ConfigOrAuthError) as ctx:
            BaiduNetdiskAdapter.extract_remote_path("https://pan.baidu.com/s/1abcDEF?pwd=1234")
        self.assertEqual(ctx.exception.code, "BAIDU_SHARE_UNSUPPORTED")

        encoded = encode_dav_path("/学习/第1讲.mp4", mount_prefix="/baidu")
        self.assertEqual(encoded, "/dav/baidu/%E5%AD%A6%E4%B9%A0/%E7%AC%AC1%E8%AE%B2.mp4")
        decoded, double_enc = decode_dav_href(encoded, mount_prefix="/baidu")
        self.assertEqual(decoded, "/学习/第1讲.mp4")
        self.assertFalse(double_enc)

        # Double-encoded href detection
        _, is_double = decode_dav_href("/dav/%25E7%25AC%25AC1%25E8%25AE%25B2.mp4")
        self.assertTrue(is_double)

    def test_baidu_netdisk_openlist_webdav_e2e_and_lifecycle(self) -> None:
        srt_bytes = (
            "1\n00:00:01,000 --> 00:00:10,000\n"
            "今天我们来系统学习百度网盘本地 OpenList 适配器的核心实现原理与工程实践。\n"
        ).encode("utf-8")
        mp4_bytes = b"\x00\x00\x00\x18ftypmp42fakevideo"
        expected_auth = "Basic " + base64.b64encode(b"tester:secret123").decode("ascii")

        def _xml_response(items: list[tuple[str, str, bool, int | None]]) -> bytes:
            blocks = []
            for href, name, is_dir, size in items:
                rt = "<D:collection/>" if is_dir else ""
                sz = f"<D:getcontentlength>{size}</D:getcontentlength>" if size is not None else ""
                blocks.append(
                    f"<D:response>"
                    f"<D:href>{href}</D:href>"
                    f"<D:propstat><D:prop>"
                    f"<D:displayname>{name}</D:displayname>"
                    f"<D:resourcetype>{rt}</D:resourcetype>"
                    f"{sz}"
                    f"</D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat>"
                    f"</D:response>"
                )
            return (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<D:multistatus xmlns:D="DAV:">' + "".join(blocks) + "</D:multistatus>"
            ).encode("utf-8")

        course_href = "/dav/%E8%AF%BE%E7%A8%8B/"
        mp4_href = "/dav/%E8%AF%BE%E7%A8%8B/%E7%AC%AC1%E8%AE%B2.mp4"
        srt_href = "/dav/%E8%AF%BE%E7%A8%8B/%E7%AC%AC1%E8%AE%B2.zh.srt"

        class _MockOpenListHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/public/settings":
                    body = json.dumps({"code": 200, "data": {"version": "v4.0.0"}}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.headers.get("Authorization") != expected_auth:
                    self.send_response(401)
                    self.end_headers()
                    return
                if self.path == mp4_href:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(mp4_bytes)
                    return
                if self.path == srt_href:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(srt_bytes)
                    return
                self.send_response(404)
                self.end_headers()

            def do_PROPFIND(self) -> None:  # noqa: N802
                if self.headers.get("Authorization") != expected_auth:
                    self.send_response(401)
                    self.end_headers()
                    return
                depth = self.headers.get("Depth", "0")
                norm = urllib.parse.unquote(self.path).rstrip("/")
                if norm == "/dav/课程":
                    if depth == "0":
                        payload = _xml_response([(course_href, "课程", True, None)])
                    else:
                        payload = _xml_response(
                            [
                                (course_href, "课程", True, None),
                                (mp4_href, "第1讲.mp4", False, len(mp4_bytes)),
                                (srt_href, "第1讲.zh.srt", False, len(srt_bytes)),
                            ]
                        )
                    self.send_response(207)
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if norm == "/dav/课程/第1讲.mp4":
                    payload = _xml_response([(mp4_href, "第1讲.mp4", False, len(mp4_bytes))])
                    self.send_response(207)
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if norm == "/dav/课程/第1讲.zh.srt":
                    payload = _xml_response([(srt_href, "第1讲.zh.srt", False, len(srt_bytes))])
                    self.send_response(207)
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenListHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                env_file = root / "openlist.env"
                env_file.write_text(
                    f"OPENLIST_URL=http://127.0.0.1:{port}\n"
                    "OPENLIST_USER=tester\n"
                    "OPENLIST_PASS=secret123\n",
                    encoding="utf-8",
                )
                cfg = load_config(
                    cli_overrides={
                        "sources": {
                            "baidu_netdisk": {
                                "env_file": str(env_file),
                                "auto_start": False,
                            }
                        }
                    }
                )
                adapter = BaiduNetdiskAdapter(cfg)

                # 1. list_files on directory + --find filtering
                files = adapter.list_files("baidu-netdisk:/课程")
                self.assertEqual(len(files), 2)
                self.assertEqual(files[0]["name"], "第1讲.mp4")
                self.assertTrue(files[0]["is_media"])
                self.assertEqual(files[1]["name"], "第1讲.zh.srt")
                self.assertTrue(files[1]["is_subtitle"])

                mp4_only = adapter.list_files("baidu-netdisk:/课程", find="*.mp4")
                self.assertEqual([f["name"] for f in mp4_only], ["第1讲.mp4"])

                # 1b. Missing remote path gives actionable search suggestion
                with self.assertRaises(ConfigOrAuthError) as nf_ctx:
                    adapter.fetch_meta("baidu-netdisk:/课程/不存在的课.mp4")
                self.assertEqual(nf_ctx.exception.code, "OPENLIST_NOT_FOUND")
                self.assertIn("--list-files --find", nf_ctx.exception.suggested_action or "")
                self.assertIn("baidu-netdisk:/课程", nf_ctx.exception.suggested_action or "")
                self.assertIn("不存在的课", nf_ctx.exception.suggested_action or "")

                # 2. fetch_meta on single video
                meta = adapter.fetch_meta("baidu-netdisk:/课程/第1讲.mp4")
                self.assertEqual(meta.platform, "baidu-netdisk")
                self.assertEqual(meta.title, "第1讲")
                self.assertEqual(meta.source_type, "video")

                # 3. fetch_subtitle probes companion .zh.srt without downloading the .mp4
                sub_dir = root / "subs"
                doc, sub_path = adapter.fetch_subtitle("baidu-netdisk:/课程/第1讲.mp4", lang="zh-CN", out_dir=sub_dir)
                self.assertEqual(doc.provider, "baidu-netdisk-sidecar")
                self.assertTrue(sub_path and sub_path.exists())
                self.assertIn("OpenList", doc.full_text)

                # 4. download_media with --files "1" downloads selected video + companion subtitle
                dl_dir = root / "media"
                media_paths = adapter.download_media("baidu-netdisk:/课程", dl_dir, file_selection="1")
                self.assertEqual(len(media_paths), 1)
                self.assertEqual(media_paths[0].read_bytes(), mp4_bytes)
                self.assertTrue((dl_dir / "第1讲.zh.srt").exists())

                # 5. Lifecycle auto-stop runs ONLY when started_by_us is True
                with mock.patch.object(
                    OpenListClient,
                    "ensure_online",
                    return_value={"action": "started", "started_by_us": True, "online": True},
                ), mock.patch.object(OpenListClient, "stop_service") as mock_stop:
                    adapter.list_files("baidu-netdisk:/课程")
                    mock_stop.assert_called_once()
        finally:
            server.shutdown()
            server.server_close()

    def test_parsers_handle_all_real_world_formats(self) -> None:
        # 1. opencli bilibili JSON with "0.08s" string timestamps
        bili = {
            "lan": "ai-zh",
            "body": [
                {"from": "0.08s", "to": "2.40s", "content": "大家好欢迎回来"},
                {"from": "2.40s", "to": "5.10s", "content": "今天聊聊系统架构"},
            ],
        }
        doc = parse_opencli_bilibili_json(bili)
        self.assertEqual(doc.origin, "ai_sub")
        self.assertTrue(doc.needs_asr_review)
        self.assertAlmostEqual(doc.segments[0].start_sec, 0.08)
        self.assertAlmostEqual(doc.segments[1].end_sec, 5.10)

        # 2. Mixed MM:SS.mm and HH:MM:SS.mm SRT in the same file
        mixed_srt = (
            "1\n00:02.00 --> 00:05.50\n开场白\n\n"
            "2\n01:10:22.00 --> 01:10:25.50\n一小时后的结语\n"
        )
        srt_doc = parse_srt_or_vtt(mixed_srt)
        self.assertEqual(len(srt_doc.segments), 2)
        self.assertAlmostEqual(srt_doc.segments[0].start_sec, 2.0)
        self.assertAlmostEqual(srt_doc.segments[1].start_sec, 4222.0)

        # 3. chunked source lines: both [id start–end] and single-timestamp [MM:SS]
        chunk_txt = "[1 00:01–00:04] 第一句台词\n[12:34] 单时间点台词\n"
        segs = parse_chunk_source_lines(chunk_txt)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[1].start_sec, 754.0)

    def test_subtitle_chain_sidecar_and_english_mismatch_saves_aux(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "lesson.mp4"
            video.write_bytes(b"fake")
            en_srt = root / "lesson.srt"
            en_srt.write_text(
                "1\n00:00:01,000 --> 00:00:10,000\n"
                "This is an English translated subtitle track with enough latin characters to fail Chinese gate.\n",
                encoding="utf-8",
            )
            adapter = resolve_source_adapter(str(video), self.config)
            meta = MediaMeta(source_id="lesson", platform="local", title="lesson", duration_sec=600)
            out_dir = root / "subtitles"
            chain = SubtitleChain(self.config, provider_names=["sidecar"])
            outcome = chain.acquire(
                SubtitleContext(
                    ref=str(video),
                    adapter=adapter,
                    meta=meta,
                    out_dir=out_dir,
                    expected_lang="zh",
                    media_paths=[video],
                )
            )
            self.assertTrue(outcome.needs_asr)
            self.assertIsNotNone(outcome.aux_en_sub_path)
            self.assertTrue(outcome.aux_en_sub_path.exists())

            # Now replace with valid Chinese sidecar subtitle -> passes gate!
            en_srt.write_text(
                "1\n00:00:01,000 --> 00:08:30,000\n"
                "今天我们来系统拆解学习笔记的分层架构设计，如何平衡提示词与脚本之间的边界，以及未来如何优雅扩展多平台与多存储后端。\n",
                encoding="utf-8",
            )
            outcome_zh = chain.acquire(
                SubtitleContext(
                    ref=str(video),
                    adapter=adapter,
                    meta=meta,
                    out_dir=out_dir,
                    expected_lang="zh",
                    media_paths=[video],
                )
            )
            self.assertFalse(outcome_zh.needs_asr)
            self.assertEqual(outcome_zh.provider, "sidecar")
            self.assertEqual(outcome_zh.gate.verdict, "pass")

    def test_asr_fallback_chain(self) -> None:
        class _FailEngine(ASREngine):
            name = "_test_fail"

            def is_available(self) -> bool:
                return True

            def transcribe(self, media_path: Path, out_dir: Path, options: TranscribeOptions) -> TranscriptDoc:
                raise FallbackError("Simulated OOM")

        class _OkEngine(ASREngine):
            name = "_test_ok"

            def is_available(self) -> bool:
                return True

            def transcribe(self, media_path: Path, out_dir: Path, options: TranscribeOptions) -> TranscriptDoc:
                return TranscriptDoc(
                    language="zh",
                    origin="asr",
                    provider=f"{self.name}:{options.model}",
                    segments=[TranscriptSegment(id=1, start_sec=0.0, end_sec=5.0, text="这是一段模拟转录的中文内容测试文本。")],
                    needs_asr_review=True,
                )

        ASR_REGISTRY.register("_test_fail", _FailEngine, priority=1)
        ASR_REGISTRY.register("_test_ok", _OkEngine, priority=2)
        try:
            cfg = load_config(
                cli_overrides={
                    "asr": {
                        "default_engine": "_test_fail",
                        "fallback_chain": ["_test_fail", "_test_ok"],
                    }
                }
            )
            with tempfile.TemporaryDirectory() as td:
                media = Path(td) / "a.mp4"
                media.write_bytes(b"0")
                doc, used, attempts = transcribe_with_fallback(media, Path(td) / "out", cfg)
                self.assertEqual(used, "_test_ok")
                self.assertEqual(len(attempts), 2)
                self.assertEqual(doc.origin, "asr")
                gate = evaluate_transcript_language(doc, expected="zh", min_letters=10)
                self.assertEqual(gate.verdict, "pass")
        finally:
            ASR_REGISTRY._entries.pop("_test_fail", None)
            ASR_REGISTRY._entries.pop("_test_ok", None)

    def test_asr_kit_discovery_and_missing_installation(self) -> None:
        cfg = load_config(cli_overrides={"asr": {"executable": "custom-asr"}})
        self.assertIsInstance(ASR_REGISTRY.create("asr-kit", cfg), AsrKitEngine)
        with mock.patch.dict(os.environ, {"ASR_KIT_BIN": "env-asr"}), mock.patch(
            "ln_core.asr.engines.shutil.which", side_effect=lambda name: name
        ):
            self.assertEqual(find_asr_kit(cfg), "env-asr")
            del os.environ["ASR_KIT_BIN"]
            self.assertEqual(find_asr_kit(cfg), "custom-asr")
            self.assertEqual(find_asr_kit(), "asr-kit")
            self.assertTrue(AsrKitEngine(cfg).is_available())
        with mock.patch("ln_core.asr.engines.shutil.which", return_value=None):
            self.assertFalse(AsrKitEngine(cfg).is_available())
            with self.assertRaises(ConfigOrAuthError) as ctx:
                transcribe_with_fallback(Path("missing.wav"), Path("unused"), cfg, engine_name="auto")
        self.assertEqual(ctx.exception.code, "ASR_KIT_NOT_INSTALLED")
        self.assertIn("uv tool install", ctx.exception.suggested_action)
        self.assertIn("asr-kit setup --yes", ctx.exception.suggested_action)

    def test_asr_kit_json_transcript_and_explicit_options(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            media = Path(td) / "访谈 第一节.wav"
            out = Path(td) / "ASR output"
            path = Path(td) / "结果.json"
            runtime = {"actual_device": "cpu", "batch_size": 1, "fallback_reason": "GPU memory low"}
            update = {"current": "0.1.0", "latest": "0.2.0", "upgrade_cmd": "asr-kit update --yes"}
            transcript = {
                "schema_version": "1.0", "language": "zh", "detected_language": "zh",
                "origin": "asr", "provider": "faster-whisper", "audio_duration_sec": 8,
                "segment_count": 2, "diarization": {"enabled": True}, "runtime_meta": runtime,
                "segments": [
                    {"id": 1, "start_sec": 0.1, "end_sec": 4.3, "text": "你好。", "speaker": "嘉宾"},
                    {"id": 2, "start_sec": 4.3, "end_sec": 8, "text": "再见。", "speaker": None},
                ],
            }
            path.write_text(json.dumps(transcript, ensure_ascii=False), encoding="utf-8-sig")
            attempts = [{"engine": "faster-whisper", "status": "ok"}]
            response = {
                "ok": True, "command": "transcribe",
                "data": {"engine": "faster-whisper", "model": "small", "routing_reason": "explicit",
                         "attempts": attempts, "outputs": {"json": str(path)}, "runtime_meta": runtime},
                "warnings": ["精度已调整"], "update_available": update,
            }
            opts = TranscribeOptions(
                model="small", language="zh", device="auto", device_index=1, compute_type="float16",
                batch_size=4, beam_size=3, vad_filter=False, min_silence_duration_ms=200,
                progress_file=out / "progress.json", lock_timeout_sec=0, no_update_check=True,
            )
            result = CmdResult(0, "\ufeff" + json.dumps(response, ensure_ascii=False), "progress", [])
            with mock.patch("ln_core.asr.engines.find_asr_kit", return_value="asr-kit"), mock.patch(
                "ln_core.asr.engines.run_cmd", return_value=result
            ) as run:
                doc, used, actual = transcribe_with_fallback(
                    media, out, self.config, engine_name="faster-whisper", options=opts
                )
            argv = run.call_args.args[0]
            self.assertEqual(argv[:7], ["asr-kit", "transcribe", str(media), "--format", "json", "--out-dir", str(out)])
            self.assertIn("--json", argv)
            self.assertNotIn(" ", argv[argv.index("--output-stem") + 1])
            for flag, value in {
                "--engine": "faster-whisper", "--model": "small", "--lang": "zh", "--device": "auto",
                "--device-index": "1", "--compute-type": "float16", "--batch-size": "4", "--beam-size": "3",
                "--min-silence-duration-ms": "200", "--progress-file": str(opts.progress_file), "--lock-timeout": "0",
            }.items():
                self.assertEqual(argv[argv.index(flag) + 1], value)
            self.assertIn("--no-vad", argv)
            self.assertIn("--no-update-check", argv)
            self.assertNotIn("--vad", argv)
            self.assertEqual((used, actual), ("faster-whisper", attempts))
            self.assertEqual((doc.provider, doc.origin, doc.language), ("faster-whisper:small", "asr", "zh"))
            self.assertTrue(doc.needs_asr_review)
            self.assertEqual(doc.segments[0], TranscriptSegment(1, 0.1, 4.3, "你好。", "嘉宾"))
            self.assertIsNone(doc.segments[1].speaker)
            self.assertEqual(doc.track_meta["runtime_meta"], runtime)
            self.assertEqual(doc.track_meta["actual_device"], "cpu")
            self.assertEqual(doc.track_meta["actual_batch_size"], 1)
            self.assertEqual(doc.track_meta["fallback_reason"], "GPU memory low")
            self.assertEqual(doc.track_meta["routing_reason"], "explicit")
            self.assertEqual(doc.track_meta["asr_kit_warnings"], ["精度已调整"])
            self.assertEqual(doc.track_meta["update_available"], update)

    def test_asr_kit_backend_routing_and_defaults(self) -> None:
        self.assertIsNone(TranscribeOptions().model)
        with tempfile.TemporaryDirectory() as td, mock.patch(
            "ln_core.asr.engines.find_asr_kit", return_value="asr-kit"
        ), mock.patch("ln_core.asr.engines.run_cmd") as run:
            out = Path(td)
            path = out / "output.json"
            path.write_text('{"schema_version":"1.0","language":"zh","segments":[]}', encoding="utf-8")
            for backend in ("auto", "funasr", "cloud-asr", "faster-whisper", "asr-kit"):
                with self.subTest(backend=backend):
                    actual = backend if backend in ("faster-whisper", "cloud-asr") else "funasr"
                    data = {"engine": actual, "model": "resolved", "outputs": {"json": str(path)}}
                    run.return_value = CmdResult(0, json.dumps({"ok": True, "data": data}), "", [])
                    cfg = load_config(cli_overrides={"asr": {"engine": backend, "model": "auto"}})
                    doc, used, attempts = transcribe_with_fallback(out / "progress.mp3", out, cfg)
                    self.assertEqual((used, attempts[0]["engine"]), (actual, actual))
                    self.assertNotIn("update_available", doc.track_meta)
                    argv = run.call_args.args[0]
                    if backend == "asr-kit":
                        self.assertNotIn("--engine", argv)
                    else:
                        self.assertEqual(argv[argv.index("--engine") + 1], backend)
                    self.assertNotIn("--model", argv)
                    self.assertEqual(argv[argv.index("--batch-size") + 1], "auto")
                    self.assertEqual(argv[argv.index("--device-index") + 1], "0")
                    self.assertEqual(argv[argv.index("--lock-timeout") + 1], "600")
                    self.assertIn("--vad", argv)
                    self.assertNotEqual(argv[argv.index("--output-stem") + 1], "progress")

    def test_asr_kit_error_envelope_preserves_advice_and_details(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch(
            "ln_core.asr.engines.find_asr_kit", return_value="asr-kit"
        ), mock.patch("ln_core.asr.engines.run_cmd") as run:
            for code, error_type, status in (
                ("GPU_LOCKED", TransientError, 2),
                ("ALL_ASR_FAILED", FallbackError, 1),
                ("CONFIG_ERROR", ConfigOrAuthError, 0),
            ):
                with self.subTest(code=code):
                    error = {
                        "code": code, "message": "识别失败", "retryable": error_type is TransientError,
                        "fallbackable": error_type is FallbackError, "suggested_action": "Check the engine.",
                        "details": {"pid": 42, "attempts": [{"engine": "funasr"}]},
                    }
                    run.return_value = CmdResult(status, json.dumps({"ok": False, "error": error}), "", [])
                    with self.assertRaises(error_type) as ctx:
                        transcribe_with_fallback(Path(td) / "input.mp3", Path(td), self.config, engine_name="auto")
                    exc = ctx.exception
                    self.assertEqual((exc.code, str(exc)), (code, error["message"]))
                    self.assertEqual(exc.fallbackable, error["fallbackable"])
                    self.assertEqual(exc.suggested_action, error["suggested_action"])
                    self.assertEqual(exc.details, error["details"])

    def test_asr_kit_invalid_response_or_unreadable_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch(
            "ln_core.asr.engines.find_asr_kit", return_value="asr-kit"
        ), mock.patch("ln_core.asr.engines.run_cmd") as run:
            for status, output, code in (
                (0, "bad json", "ASR_KIT_INVALID_RESPONSE"),
                (1, '{"ok":true,"data":{}}', "ASR_KIT_FAILED"),
                (0, '{"ok":true,"data":{}}', "ASR_KIT_INVALID_TRANSCRIPT"),
            ):
                run.return_value = CmdResult(status, output, "", [])
                with self.assertRaises(ConfigOrAuthError) as ctx:
                    AsrKitEngine(self.config).transcribe(Path("sample.wav"), Path(td), TranscribeOptions())
                self.assertEqual(ctx.exception.code, code)

    def test_fetch_download_on_miss_backfills_duration_and_retries_embedded_subtitle(self) -> None:
        from ln_core.sources.base import SourceAdapter

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws_dir = root / "ws"
            cfg_file = root / "cfg.json"
            cfg_file.write_text(json.dumps({"workspace": {"root": str(root / "workspaces")}}), encoding="utf-8")

            class _FakeCloudAdapter(SourceAdapter):
                name = "fake-cloud"
                capabilities = frozenset({"meta", "download", "subtitle"})

                @classmethod
                def can_handle(cls, ref: str) -> bool:
                    return ref.startswith("fake-cloud:")

                @classmethod
                def extract_source_id(cls, ref: str) -> str:
                    return "ep01"

                def fetch_meta(self, ref: str) -> MediaMeta:
                    return MediaMeta(source_id="ep01", platform=self.name, title="测试课_dec", duration_sec=None)

                def fetch_subtitle(self, ref: str, *, lang: str = "zh-CN", out_dir: Path | None = None):
                    raise FallbackError("No remote sidecar", code="NO_REMOTE_SUBTITLE")

                def download_media(self, ref: str, out_dir: Path, **kwargs) -> list[Path]:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    mp4 = out_dir / "ep01.mp4"
                    mp4.write_bytes(b"fake-mp4-bytes")
                    return [mp4]

            def _fake_embedded_acquire(self_provider, ctx):
                if not ctx.media_paths:
                    raise FallbackError("No local media yet", code="NO_LOCAL_MEDIA")
                doc = TranscriptDoc(
                    language="zh",
                    origin="human_sub",
                    provider="embedded",
                    segments=[
                        TranscriptSegment(
                            id=1,
                            start_sec=0.0,
                            end_sec=520.0,
                            text=(
                                "今天这节课我们系统讲解学习笔记引擎的内嵌字幕自动补测机制与媒体时长回填逻辑，"
                                "下载完成后无需人工补跑探测命令就能直接得到规范化字幕与真实时长数据。"
                            ),
                        )
                    ],
                )
                return doc, ctx.out_dir / "embedded-ep01.srt"

            fake_adapter = _FakeCloudAdapter(self.config)
            buf = io.StringIO()
            with mock.patch("ln_cli.resolve_source_adapter", return_value=fake_adapter), mock.patch(
                "ln_cli.probe_media_duration", return_value=560.5
            ), mock.patch(
                "ln_core.subtitles.chain.EmbeddedStreamSubtitleProvider.acquire",
                new=_fake_embedded_acquire,
            ), redirect_stdout(buf):
                code = ln_cli.main(
                    [
                        "--config",
                        str(cfg_file),
                        "fetch",
                        "fake-cloud:/ep01.mp4",
                        "--workspace",
                        str(ws_dir),
                        "--download-on-miss",
                    ]
                )

            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            data = payload["data"]
            self.assertEqual(data["duration_sec"], 560.5)
            self.assertTrue(data["subtitle_acquired"])
            self.assertFalse(data["needs_asr"])
            self.assertEqual(data["subtitle_provider"], "embedded")
            self.assertTrue(any(a.get("after_download") and a.get("status") == "pass" for a in data["subtitle_attempts"]))

            saved_meta = json.loads((ws_dir / "meta" / "media_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_meta["duration_sec"], 560.5)
            saved_manifest = json.loads((ws_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_manifest["identity"]["duration_sec"], 560.5)

    def test_fetch_list_files_exposes_max_depth_and_cli_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_file = root / "cfg.json"
            cfg_file.write_text(json.dumps({"workspace": {"root": str(root / "workspaces")}}), encoding="utf-8")

            observed_depths: list[int] = []

            def _fake_list_files(self_adapter, ref: str, *, find: str | None = None, refresh: bool = False):
                observed_depths.append(int(self_adapter.config.get("sources", "baidu_netdisk", "max_depth", default=4)))
                return []

            buf = io.StringIO()
            with mock.patch.object(BaiduNetdiskAdapter, "list_files", new=_fake_list_files), redirect_stdout(buf):
                code = ln_cli.main(
                    [
                        "--config",
                        str(cfg_file),
                        "fetch",
                        "baidu-netdisk:/学习",
                        "--list-files",
                        "--find",
                        "1-1-2",
                        "--max-depth",
                        "6",
                    ]
                )
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(observed_depths, [6])
            self.assertEqual(payload["data"]["max_depth"], 6)
            self.assertEqual(payload["data"]["limit"], 200)
            self.assertIn("--max-depth", payload["next_action"])
            # Listing files MUST NOT leave a zombie empty workspace directory behind
            ws_root = root / "workspaces"
            self.assertFalse(ws_root.exists() and any(ws_root.iterdir()))

            # Passing --list-files to an unsupported source fails with LIST_FILES_UNSUPPORTED
            local_txt = root / "sample.txt"
            local_txt.write_text("hello", encoding="utf-8")
            buf_bad = io.StringIO()
            with redirect_stdout(buf_bad):
                code_bad = ln_cli.main(["--config", str(cfg_file), "fetch", str(local_txt), "--list-files"])
            self.assertEqual(code_bad, 2)
            bad_payload = json.loads(buf_bad.getvalue())
            self.assertEqual(bad_payload["error"]["code"], "LIST_FILES_UNSUPPORTED")
            self.assertFalse(ws_root.exists() and any(ws_root.iterdir()))

            # Failed fetch_meta MUST NOT create a zombie workspace directory
            buf_fail = io.StringIO()
            with mock.patch.object(
                BaiduNetdiskAdapter,
                "fetch_meta",
                side_effect=ConfigOrAuthError("not found", code="OPENLIST_NOT_FOUND"),
            ), redirect_stdout(buf_fail):
                code_fail = ln_cli.main(["--config", str(cfg_file), "fetch", "baidu-netdisk:/missing.mp4"])
            self.assertEqual(code_fail, 2)
            self.assertFalse(ws_root.exists() and any(ws_root.iterdir()))

    def test_youtube_adapter_opencli_v2_meta_subtitle_comments_and_fallback(self) -> None:
        yt = YouTubeAdapter(self.config)
        url = "https://www.youtube.com/watch?v=demoVid0002"

        # 1. fetch_meta unwraps OpenCLI v2 {"ok": true, "data": [{"field", "value"}]}
        meta_json = json.dumps(
            {
                "ok": True,
                "data": [
                    {"field": "title", "value": "分布式系统可观测性实战"},
                    {"field": "channel", "value": "示例技术频道"},
                    {"field": "duration", "value": "2703s"},
                    {"field": "publishDate", "value": "2026-01-15T08:00:00Z"},
                    {"field": "views", "value": "102,651"},
                    {"field": "likes", "value": "1.6K"},
                    {"field": "subscribers", "value": "13.4万位订阅者"},
                ],
            },
            ensure_ascii=False,
        )
        with mock.patch.object(YouTubeAdapter, "_run_opencli", return_value=meta_json):
            meta = yt.fetch_meta(url)
        self.assertEqual(meta.source_id, "demoVid0002")
        self.assertEqual(meta.title, "分布式系统可观测性实战")
        self.assertEqual(meta.author, "示例技术频道")
        self.assertEqual(meta.duration_sec, 2703.0)
        self.assertEqual(meta.publish_date, "2026-01-15")
        self.assertEqual(meta.stats["views"], 102651)
        self.assertEqual(meta.stats["likes"], 1600)
        self.assertIn("comments", meta.capabilities)

        # 2. fetch_subtitle passes -f json, unwraps v2 envelope, and parses structured segments
        sub_json = json.dumps(
            {
                "ok": True,
                "data": [
                    {"index": 1, "start": "0.00s", "end": "9.80s", "text": "今天我们来系统复盘分布式系统的三大可观测支柱与链路采样结构。"},
                    {"index": 2, "start": "9.80s", "end": "2680.50s", "text": "同样是收集运行日志，全量落盘和按尾延迟动态采样的成本完全不同。"},
                ],
            },
            ensure_ascii=False,
        )
        with tempfile.TemporaryDirectory() as td:
            sub_dir = Path(td)
            seen_args: list[list[str]] = []

            def _fake_run(self_adapter, args: list[str], *, timeout_sec: float = 120.0) -> str:
                seen_args.append(args)
                return sub_json

            with mock.patch.object(YouTubeAdapter, "_run_opencli", new=_fake_run):
                chain = SubtitleChain(self.config, provider_names=["platform"])
                outcome = chain.acquire(
                    SubtitleContext(
                        ref=url,
                        adapter=yt,
                        meta=meta,
                        out_dir=sub_dir,
                        expected_lang="zh",
                    )
                )
            self.assertFalse(outcome.needs_asr)
            self.assertIsNotNone(outcome.doc)
            assert outcome.doc is not None
            self.assertEqual(outcome.doc.origin, "human_sub")
            self.assertEqual(len(outcome.doc.segments), 2)
            self.assertAlmostEqual(outcome.doc.segments[0].end_sec, 9.8)
            self.assertIn("--lang", seen_args[0])
            self.assertEqual(seen_args[0][seen_args[0].index("--lang") + 1], "zh")
            self.assertIn("-f", seen_args[0])
            self.assertTrue((sub_dir / "raw-youtube-zh.json").exists())

            # 2b. Severely truncated subtitle (<70% duration coverage) MUST fail coverage gate and trigger needs_asr
            truncated_sub_json = json.dumps(
                {
                    "ok": True,
                    "data": [
                        {"index": 1, "start": "0.00s", "end": "40.00s", "text": "这几年关于微服务架构的演进网上有一种流行说法叫单体架构已经彻底过时。"},
                        {"index": 2, "start": "40.00s", "end": "83.93s", "text": "今天这期演示我们就顺着通信延迟和部署复杂度把整段演进逻辑讲清楚。"},
                    ],
                },
                ensure_ascii=False,
            )
            with mock.patch.object(YouTubeAdapter, "_run_opencli", return_value=truncated_sub_json):
                trunc_outcome = chain.acquire(
                    SubtitleContext(
                        ref=url,
                        adapter=yt,
                        meta=meta,
                        out_dir=sub_dir,
                        expected_lang="zh",
                    )
                )
            self.assertTrue(trunc_outcome.needs_asr)
            self.assertEqual(trunc_outcome.attempts[0]["status"], "gate_uncertain")

            # 3. Transient opencli failure during fetch_subtitle degrades cleanly to FallbackError -> needs_asr=True
            with mock.patch.object(
                YouTubeAdapter,
                "_run_opencli",
                side_effect=TransientError(
                    "HTTP 429",
                    code="OPENCLI_FAILED",
                    suggested_action="Run `ln_cli.py doctor` to inspect opencli and browser connection, then retry.",
                ),
            ):
                with self.assertRaises(FallbackError) as fallback_ctx:
                    yt.fetch_subtitle(url, lang="zh", out_dir=sub_dir)
                self.assertIn(
                    "opencli plugin install github:AloneAtWar/opencli-plugins/youtube-panel",
                    fallback_ctx.exception.suggested_action,
                )
                self.assertIn("--download-on-miss", fallback_ctx.exception.suggested_action)

                miss_outcome = chain.acquire(
                    SubtitleContext(
                        ref=url,
                        adapter=yt,
                        meta=meta,
                        out_dir=sub_dir,
                        expected_lang="zh",
                    )
                )
            self.assertTrue(miss_outcome.needs_asr)
            self.assertEqual(miss_outcome.attempts[0]["status"], "miss")

            # 3b. Browser bridge disconnected suggests installing browserless youtube-panel plugin
            with mock.patch.object(
                YouTubeAdapter,
                "_run_opencli",
                side_effect=ConfigOrAuthError(
                    "opencli browser bridge is not connected.",
                    code="OPENCLI_BRIDGE_DISCONNECTED",
                ),
            ):
                with self.assertRaises(ConfigOrAuthError) as bridge_ctx:
                    yt.fetch_subtitle(url, lang="zh", out_dir=sub_dir)
                self.assertEqual(bridge_ctx.exception.code, "OPENCLI_BRIDGE_DISCONNECTED")
                self.assertIn(
                    "opencli plugin install github:AloneAtWar/opencli-plugins/youtube-panel",
                    bridge_ctx.exception.suggested_action,
                )

        # 4. fetch_comments parses YouTube human counts (e.g. 1.2K, 1.5万)
        comments_json = json.dumps(
            {
                "ok": True,
                "data": [
                    {
                        "rank": 1,
                        "author": "@viewer1",
                        "text": "这期分析把链路采样策略讲透了",
                        "likes": "1.2K",
                        "replies": "15",
                        "time": "3 hours ago",
                    },
                    {
                        "rank": 2,
                        "author": "@viewer2",
                        "text": "存储成本那段账算得非常清楚",
                        "likes": "1.5万",
                        "replies": "",
                        "time": "5 hours ago",
                    },
                ],
            },
            ensure_ascii=False,
        )
        with mock.patch.object(YouTubeAdapter, "_run_opencli", return_value=comments_json):
            comments = yt.fetch_comments(url, limit=20)
        self.assertEqual(len(comments), 2)
        self.assertEqual(comments[0].author, "viewer1")
        self.assertEqual(comments[0].likes, 1200)
        self.assertEqual(comments[0].replies, 15)
        self.assertEqual(comments[0].rpid, "yt-demoVid0002-1")
        self.assertEqual(comments[1].author, "viewer2")
        self.assertEqual(comments[1].likes, 15000)
        self.assertEqual(comments[1].replies, 0)


if __name__ == "__main__":
    unittest.main()
