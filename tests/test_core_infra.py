"""Unit tests for core infrastructure: config layering, registry, retry/circuit-breaker, workspace."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ln_cli
from ln_core.config import load_config
from ln_core.doctor import probe_whisper_lock, run_doctor
from ln_core.errors import ConfigOrAuthError, FallbackError, TransientError
from ln_core.logging_utils import emit_cli_result
from ln_core.models import MediaMeta
from ln_core.registry import PluginRegistry
from ln_core.retry import RetryPolicy, run_with_retry
from ln_core.workspace import Workspace


class CoreInfraTests(unittest.TestCase):
    def test_layered_config_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / ".learning-notes.json").write_text(
                '{"asr": {"model": "medium"}, "content": {"default_profile": "concise"}}',
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"LN_ASR_MODEL": "large-v3-turbo"}, clear=False):
                cfg = load_config(
                    workspace_dir=ws,
                    cli_overrides={"content": {"default_profile": "interview"}},
                )
            # env beats workspace file; cli beats workspace file
            self.assertEqual(cfg.get("asr", "model"), "large-v3-turbo")
            self.assertEqual(cfg.get("content", "default_profile"), "interview")
            # defaults remain intact
            self.assertEqual(cfg.get("retry", "max_attempts"), 3)

    def test_plugin_registry_extensibility(self) -> None:
        reg: PluginRegistry[str] = PluginRegistry("demo")
        reg.register("second", lambda x: f"2:{x}", priority=20)
        reg.register("first", lambda x: f"1:{x}", priority=10)
        self.assertEqual(reg.names(), ["first", "second"])
        self.assertEqual(reg.create("first", "hi"), "1:hi")
        with self.assertRaises(ConfigOrAuthError):
            reg.create("missing")

    def test_retry_retries_transient_but_circuit_breaks_fallback(self) -> None:
        sleeps: list[float] = []
        calls = {"n": 0}

        def flaky() -> str:
            calls["n"] += 1
            if calls["n"] < 3:
                raise TransientError("network blip")
            return "ok"

        res = run_with_retry(
            flaky,
            policy=RetryPolicy(max_attempts=3, base_delay_sec=1.0, backoff_factor=2.0),
            sleep_fn=sleeps.append,
        )
        self.assertEqual(res, "ok")
        self.assertEqual(sleeps, [1.0, 2.0])

        # FallbackError (e.g. HTTP 412) must NEVER retry
        fb_calls = {"n": 0}

        def blocked_412() -> str:
            fb_calls["n"] += 1
            raise FallbackError("HTTP 412")

        with self.assertRaises(FallbackError):
            run_with_retry(blocked_412, policy=RetryPolicy(max_attempts=4), sleep_fn=sleeps.append)
        self.assertEqual(fb_calls["n"], 1)

    def test_workspace_manifest_and_disk_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Workspace.for_source(Path(td), "bilibili", "BV1xx411c7mD")
            meta = MediaMeta(source_id="BV1xx411c7mD", platform="bilibili", title="测试视频", author="测试UP")
            ws.save_meta(meta)
            v = ws.verify_artifacts()
            self.assertTrue(v["meta"]["exists"])
            self.assertTrue(v["meta"]["non_empty"])
            loaded = ws.load_meta()
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.title, "测试视频")

    def test_emit_cli_result_survives_cp936_stdout_encoding(self) -> None:
        # Simulate Windows cp936 stdout piped with characters outside GBK (emoji, symbols, etc.)
        raw_buf = io.BytesIO()
        cp936_stdout = io.TextIOWrapper(raw_buf, encoding="cp936", errors="strict")
        with mock.patch.object(sys, "stdout", cp936_stdout):
            emit_cli_result(
                ok=False,
                command="fetch",
                error={"code": "OPENLIST_NOT_FOUND", "message": "未找到文件 ⚠️ 课程✔🎯"},
                next_action="运行 `ln_cli.py fetch \"baidu-netdisk:/\" --list-files --find \"课程\"` 搜索",
            )
        decoded = raw_buf.getvalue().decode("utf-8")
        parsed = json.loads(decoded)
        self.assertFalse(parsed["ok"])
        self.assertIn("⚠️", parsed["error"]["message"])
        self.assertIn("--list-files --find", parsed["next_action"])

    def test_windows_auto_workspace_root_prefers_localappdata_temp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_local = Path(td) / "Local"
            (fake_local / "Temp").mkdir(parents=True)
            cfg = load_config(cli_overrides={"workspace": {"root": "auto"}})
            with mock.patch("ln_core.config.os.name", "nt"), mock.patch.dict(
                os.environ, {"LOCALAPPDATA": str(fake_local)}, clear=False
            ):
                ws_root = cfg.workspace_root()
            self.assertEqual(ws_root, fake_local / "Temp" / "learning-notes")

    def test_doctor_and_plugins_check_and_whisper_lock_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            lock_file = tmp / "whisper-gpu.lock"

            # 1. Active lock (current process PID)
            lock_file.write_text(str(os.getpid()), encoding="utf-8")
            with mock.patch("ln_core.doctor.tempfile.gettempdir", return_value=str(tmp)), mock.patch.dict(
                os.environ, {"LOCALAPPDATA": str(tmp / "no_local")}, clear=False
            ):
                st_active = probe_whisper_lock()
            self.assertTrue(st_active["locked"])
            self.assertEqual(st_active["active_locks"][0]["pid"], os.getpid())

            # 2. Stale lock (non-existent PID)
            lock_file.write_text("99999999", encoding="utf-8")
            with mock.patch("ln_core.doctor.tempfile.gettempdir", return_value=str(tmp)), mock.patch.dict(
                os.environ, {"LOCALAPPDATA": str(tmp / "no_local")}, clear=False
            ):
                st_stale = probe_whisper_lock()
            self.assertFalse(st_stale["locked"])
            self.assertEqual(len(st_stale["stale_locks"]), 1)

            # 3. CLI doctor & plugins --check JSON envelopes
            for argv, cmd in (
                (["doctor", "--no-network"], "doctor"),
                (["plugins", "--check", "--no-network"], "plugins"),
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = ln_cli.main(argv)
                self.assertEqual(code, 0)
                payload = json.loads(buf.getvalue())
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["command"], cmd)
                data = payload["data"]
                self.assertIn("issues", data)
                self.assertIn("gpu", data)
                self.assertIn("whisper_lock", data)
                for group in ("sources", "asr_engines", "storage_sinks"):
                    self.assertTrue(data[group])
                    for entry in data[group]:
                        self.assertIn("available", entry)
                        self.assertIn("resolved_path", entry)
                        self.assertIn("auth_source", entry)
                wgpu = next(e for e in data["asr_engines"] if e["name"] == "whisper-gpu")
                self.assertIn("gpu_available", wgpu)
                self.assertIn("locked", wgpu)
                # Ensure compact JSON output (< 8 KB so terminal tools won't truncate)
                self.assertLess(len(buf.getvalue().encode("utf-8")), 8192)


if __name__ == "__main__":
    unittest.main()
