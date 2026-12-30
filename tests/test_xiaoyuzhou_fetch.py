"""Unit tests for Xiaoyuzhou (小宇宙) source adapter, Shownotes injection, and CLI fetch flow."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ln_cli
from ln_core.config import load_config
from ln_core.doctor import run_doctor
from ln_core.errors import ConfigOrAuthError
from ln_core.sources import XiaoyuzhouAdapter, resolve_source_adapter
from ln_core.subtitles import parse_opencli_bilibili_json


EID = "69dd0c98e2c8be31551f6a33"
PID = "67891a429407dcd1bfbfcfcb"
EPISODE_URL = f"https://www.xiaoyuzhoufm.com/episode/{EID}"
PODCAST_URL = f"https://www.xiaoyuzhoufm.com/podcast/{PID}"

EPISODE_PAYLOAD = {
    "eid": EID,
    "pid": PID,
    "title": "0414 资讯早班车与AI观察",
    "podcast": "资讯早7点",
    "author": "资讯早7点",
    "podcast_author": "王子Wz",
    "podcasters": ["王子Wz"],
    "duration_sec": 1056,
    "duration": "17:36",
    "publish_date": "2026-04-14",
    "pub_date_iso": "2026-04-13T23:00:00.000Z",
    "plays": 69004,
    "comments": 83,
    "likes": 88,
    "favorites": 79,
    "pay_type": "FREE",
    "podcast_pay_type": "FREE",
    "trial_type": None,
    "is_trial": False,
    "is_paid_locked": False,
    "is_transcript_enabled": True,
    "audio_url": f"https://media.xyzcdn.net/{PID}/demo.m4a",
    "url": EPISODE_URL,
    "podcast_url": PODCAST_URL,
    "plugin_provider": "xiaoyuzhou-web",
    "shownotes_text": "00:15 公积金政策观察\n03:32 嘉宾王博士介绍机器人进展",
}

TRANSCRIPT_TEXT = "各位听友大家好，欢迎收听资讯早七点，今天我们一起来梳理过去二十四小时里最值得关注的经济与科技新闻动态。"
TRANSCRIPT_CUES = [
    {
        "index": 1,
        "from": "2.16s",
        "to": "500.00s",
        "content": TRANSCRIPT_TEXT,
        "language": "zh-CN",
        "track_type": "ai",
        "vendor": "*文稿由小宇宙自动生成",
    },
    {
        "index": 2,
        "from": "500.00s",
        "to": "1051.28s",
        "content": TRANSCRIPT_TEXT,
        "language": "zh-CN",
        "track_type": "ai",
        "vendor": "*文稿由小宇宙自动生成",
    },
]

COMMENTS_PAYLOAD = [
    {
        "rank": 1,
        "rpid": "69dd8bf11aefec435e4e3069",
        "author": "听友甲",
        "text": "03:32 这段关于机器人的分析很透彻",
        "likes": 19,
        "replies": 1,
        "created_at": "2026-04-14 08:36",
        "pinned": False,
    }
]


class XiaoyuzhouFetchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.ws = self.tmp / "workspace"

    def test_routing_and_source_id_extraction(self) -> None:
        for ref, expected_id in [
            (EPISODE_URL, EID),
            (f"{EPISODE_URL}?s=eyJ1IjoiMTIzIn0%3D", EID),
            (f"我正在小宇宙收听《资讯早7点》 {EPISODE_URL} 推荐给你", EID),
            (f"xiaoyuzhou:{EID}", EID),
            (f"xyz:{EID}", EID),
            (PODCAST_URL, f"podcast_{PID}"),
        ]:
            adapter = resolve_source_adapter(ref, self.config)
            self.assertEqual(adapter.name, "xiaoyuzhou", ref)
            self.assertEqual(adapter.extract_source_id(ref), expected_id, ref)

        short_ref = "https://xyzfm.link/s/abc123"
        adapter = resolve_source_adapter(short_ref, self.config)
        self.assertEqual(adapter.name, "xiaoyuzhou")
        self.assertTrue(adapter.extract_source_id(short_ref).startswith("short_"))

    def test_fetch_with_official_transcript_shownotes_and_comments(self) -> None:
        def fake_opencli(args: list[str], *, timeout_sec: float = 120.0) -> str:
            sub = args[1]
            if sub == "episode":
                return json.dumps({"ok": True, "data": EPISODE_PAYLOAD}, ensure_ascii=False)
            if sub == "transcript":
                return json.dumps({"ok": True, "data": TRANSCRIPT_CUES}, ensure_ascii=False)
            if sub == "comments":
                return json.dumps({"ok": True, "data": COMMENTS_PAYLOAD}, ensure_ascii=False)
            raise AssertionError(f"Unexpected opencli call: {args}")

        buf = io.StringIO()
        with mock.patch.object(XiaoyuzhouAdapter, "_run_opencli", side_effect=fake_opencli), redirect_stdout(buf):
            rc = ln_cli.main(["fetch", EPISODE_URL, "--workspace", str(self.ws), "--comments", "--download-on-miss"])
        self.assertEqual(rc, 0, buf.getvalue())
        res = json.loads(buf.getvalue())
        data = res["data"]
        self.assertTrue(res["ok"])
        self.assertEqual(data["platform"], "xiaoyuzhou")
        self.assertEqual(data["source_id"], EID)
        self.assertEqual(data["author"], "资讯早7点")
        self.assertEqual(data["series"], "资讯早7点")
        self.assertEqual(data["publish_date"], "2026-04-14")
        self.assertEqual(data["duration_sec"], 1056.0)
        self.assertTrue(data["subtitle_acquired"])
        self.assertEqual(data["subtitle_provider"], "platform")
        self.assertFalse(data["needs_asr"])
        self.assertEqual(data["comments_count"], 1)
        self.assertEqual(data["media_files"], [])

        # Shownotes persisted separately and stripped from media_meta.json
        shownotes_file = self.ws / "meta" / "shownotes.md"
        self.assertTrue(shownotes_file.is_file())
        self.assertIn("嘉宾王博士", shownotes_file.read_text(encoding="utf-8"))
        self.assertEqual(data["shownotes_path"], str(shownotes_file.resolve()))

        meta = json.loads((self.ws / "meta" / "media_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["source_type"], "audio")
        self.assertEqual(meta["author"], "资讯早7点")
        self.assertEqual(meta["extra"]["podcast_author"], "王子Wz")
        self.assertNotIn("_shownotes_text", meta["extra"])

        doc = json.loads((self.ws / "subtitles" / "transcript.canonical.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["origin"], "ai_sub")
        self.assertTrue(doc["needs_asr_review"])
        self.assertEqual(doc["provider"], "xiaoyuzhou-opencli")

        # Verify prepare --stages front & outline include Shownotes reference
        prep_buf = io.StringIO()
        with redirect_stdout(prep_buf):
            rc2 = ln_cli.main(["prepare", str(self.ws), "--stages", "outline,front", "--inline"])
        self.assertEqual(rc2, 0, prep_buf.getvalue())
        prep_res = json.loads(prep_buf.getvalue())
        for stage_plan in prep_res["data"]["stages"]:
            prompt_text = stage_plan["packets"][0]["prompt_text"]
            self.assertIn("Shownotes", prompt_text)
            self.assertIn("嘉宾王博士", prompt_text)

    def test_unauthenticated_transcript_falls_back_to_audio_download(self) -> None:
        audio_file = self.ws / "media" / f"{EID}_demo.m4a"

        def fake_opencli(args: list[str], *, timeout_sec: float = 120.0) -> str:
            sub = args[1]
            if sub == "episode":
                return json.dumps({"ok": True, "data": EPISODE_PAYLOAD}, ensure_ascii=False)
            if sub == "transcript":
                raise ConfigOrAuthError(
                    "opencli reported AUTH_REQUIRED (login needed).",
                    code="OPENCLI_AUTH_REQUIRED",
                )
            if sub == "comments":
                return json.dumps({"ok": True, "data": COMMENTS_PAYLOAD}, ensure_ascii=False)
            if sub == "download":
                audio_file.parent.mkdir(parents=True, exist_ok=True)
                audio_file.write_bytes(b"fake-m4a-audio-payload")
                return json.dumps(
                    {"ok": True, "data": {"eid": EID, "status": "success", "file": str(audio_file)}},
                    ensure_ascii=False,
                )
            raise AssertionError(f"Unexpected opencli call: {args}")

        buf = io.StringIO()
        with (
            mock.patch.object(XiaoyuzhouAdapter, "_run_opencli", side_effect=fake_opencli),
            mock.patch("ln_core.subtitles.chain.shutil.which", return_value=None),
            redirect_stdout(buf),
        ):
            rc = ln_cli.main(["fetch", EPISODE_URL, "--workspace", str(self.ws), "--comments", "--download-on-miss"])
        self.assertEqual(rc, 0, buf.getvalue())
        data = json.loads(buf.getvalue())["data"]
        self.assertFalse(data["subtitle_acquired"])
        self.assertTrue(data["needs_asr"])
        self.assertEqual(data["comments_count"], 1)
        self.assertEqual(data["media_files"], [str(audio_file)])
        self.assertTrue(
            any(a.get("code") == "XIAOYUZHOU_TRANSCRIPT_AUTH_REQUIRED" for a in data["subtitle_attempts"])
        )

    def test_disconnected_bridge_transcript_falls_back_to_audio_download(self) -> None:
        audio_file = self.ws / "media" / f"{EID}_demo.m4a"

        def fake_opencli(args: list[str], *, timeout_sec: float = 120.0) -> str:
            sub = args[1]
            if sub == "episode":
                return json.dumps({"ok": True, "data": EPISODE_PAYLOAD}, ensure_ascii=False)
            if sub == "transcript":
                raise ConfigOrAuthError(
                    "opencli browser bridge is not connected.",
                    code="OPENCLI_BRIDGE_DISCONNECTED",
                )
            if sub == "download":
                audio_file.parent.mkdir(parents=True, exist_ok=True)
                audio_file.write_bytes(b"fake-m4a-audio-payload")
                return json.dumps(
                    {"ok": True, "data": {"eid": EID, "status": "success", "file": str(audio_file)}},
                    ensure_ascii=False,
                )
            raise AssertionError(f"Unexpected opencli call: {args}")

        buf = io.StringIO()
        with (
            mock.patch.object(XiaoyuzhouAdapter, "_run_opencli", side_effect=fake_opencli),
            mock.patch("ln_core.subtitles.chain.shutil.which", return_value=None),
            redirect_stdout(buf),
        ):
            rc = ln_cli.main(["fetch", EPISODE_URL, "--workspace", str(self.ws), "--download-on-miss"])
        self.assertEqual(rc, 0, buf.getvalue())
        data = json.loads(buf.getvalue())["data"]
        self.assertFalse(data["subtitle_acquired"])
        self.assertTrue(data["needs_asr"])
        self.assertEqual(data["media_files"], [str(audio_file)])
        self.assertTrue(
            any(a.get("code") == "XIAOYUZHOU_TRANSCRIPT_BRIDGE_DISCONNECTED" for a in data["subtitle_attempts"])
        )

    def test_short_link_names_workspace_using_resolved_eid(self) -> None:
        ws_root = self.tmp / "ws-root"

        def fake_opencli(args: list[str], *, timeout_sec: float = 120.0) -> str:
            sub = args[1]
            if sub == "episode":
                return json.dumps({"ok": True, "data": EPISODE_PAYLOAD}, ensure_ascii=False)
            if sub == "transcript":
                return json.dumps({"ok": True, "data": TRANSCRIPT_CUES}, ensure_ascii=False)
            raise AssertionError(f"Unexpected opencli call: {args}")

        buf = io.StringIO()
        with (
            mock.patch.object(XiaoyuzhouAdapter, "_run_opencli", side_effect=fake_opencli),
            mock.patch.dict("os.environ", {"LN_WORKSPACE_ROOT": str(ws_root)}),
            redirect_stdout(buf),
        ):
            rc = ln_cli.main(["fetch", "https://xyzfm.link/s/demoShort"])
        self.assertEqual(rc, 0, buf.getvalue())
        data = json.loads(buf.getvalue())["data"]
        self.assertEqual(data["source_id"], EID)
        self.assertEqual(Path(data["workspace"]).name, f"xiaoyuzhou-{EID}")

    def test_podcast_url_list_files_and_direct_fetch_rejection(self) -> None:
        # 1. Direct fetch on podcast URL fails fast with actionable --list-files hint
        buf_err = io.StringIO()
        with redirect_stdout(buf_err):
            rc_err = ln_cli.main(["fetch", PODCAST_URL, "--workspace", str(self.ws)])
        self.assertEqual(rc_err, 2)
        err_payload = json.loads(buf_err.getvalue())
        self.assertEqual(err_payload["error"]["code"], "XIAOYUZHOU_PODCAST_USE_LIST_FILES")
        self.assertIn("--list-files", err_payload["error"]["suggested_action"])
        self.assertFalse(self.ws.exists())

        # 2. --list-files returns normalized episode list with URL-based next_action
        def fake_list(args: list[str], *, timeout_sec: float = 120.0) -> str:
            self.assertEqual(args[:2], ["xiaoyuzhou", "podcast-episodes"])
            return json.dumps(
                {
                    "ok": True,
                    "data": [
                        {
                            "index": 1,
                            "eid": EID,
                            "title": "0414 资讯早班车",
                            "duration_sec": 1056,
                            "duration": "17:36",
                            "plays": 69004,
                            "publish_date": "2026-04-14",
                            "pay_type": "FREE",
                            "is_trial": False,
                            "url": EPISODE_URL,
                        }
                    ],
                },
                ensure_ascii=False,
            )

        buf_list = io.StringIO()
        with mock.patch.object(XiaoyuzhouAdapter, "_run_opencli", side_effect=fake_list), redirect_stdout(buf_list):
            rc_list = ln_cli.main(["fetch", PODCAST_URL, "--list-files", "--find", "0414"])
        self.assertEqual(rc_list, 0, buf_list.getvalue())
        listed = json.loads(buf_list.getvalue())
        self.assertEqual(listed["data"]["count"], 1)
        self.assertEqual(listed["data"]["files"][0]["url"], EPISODE_URL)
        self.assertIn("<item_url>", listed["next_action"])

    def test_parser_handles_raw_start_ms_and_speaker(self) -> None:
        raw_xyz = [
            {"text": "第一句", "startMs": 2160, "speaker": "主播A"},
            {"text": "第二句", "startMs": 14050, "speaker": "嘉宾B"},
        ]
        doc = parse_opencli_bilibili_json(raw_xyz, language="zh-CN", provider="xiaoyuzhou-opencli")
        self.assertEqual(len(doc.segments), 2)
        self.assertAlmostEqual(doc.segments[0].start_sec, 2.16)
        self.assertAlmostEqual(doc.segments[0].end_sec, 14.05)
        self.assertEqual(doc.segments[0].speaker, "主播A")
        self.assertEqual(doc.segments[1].speaker, "嘉宾B")

    def test_doctor_reports_xiaoyuzhou_source(self) -> None:
        opencli_ok = {"available": True, "resolved_path": "opencli", "mode": "native"}
        with tempfile.TemporaryDirectory() as home_dir:
            env = {"HOME": home_dir, "USERPROFILE": home_dir}
            with (
                mock.patch.dict("os.environ", env),
                mock.patch("ln_core.doctor._probe_opencli", return_value=opencli_ok),
                mock.patch("ln_core.asr.engines.find_asr_kit", return_value=None),
            ):
                rep_missing = run_doctor(self.config, check_network=False)
                xyz_missing = next(s for s in rep_missing["sources"] if s["name"] == "xiaoyuzhou")
                self.assertFalse(xyz_missing["available"])
                self.assertFalse(xyz_missing["details"]["plugin_installed"])
                self.assertTrue(
                    any("opencli-plugins/xiaoyuzhou-web" in msg for msg in xyz_missing.get("issues", []))
                )

                (Path(home_dir) / ".opencli" / "plugins" / "xiaoyuzhou-web").mkdir(parents=True)
                rep_present = run_doctor(self.config, check_network=False)
                xyz_present = next(s for s in rep_present["sources"] if s["name"] == "xiaoyuzhou")
                self.assertTrue(xyz_present["available"])
                self.assertTrue(xyz_present["details"]["plugin_installed"])
                self.assertIn("browser-cookie", xyz_present["auth_source"])
                self.assertNotIn("credentials_path", xyz_present["details"])
                self.assertFalse(xyz_present.get("issues"))


if __name__ == "__main__":
    unittest.main()
