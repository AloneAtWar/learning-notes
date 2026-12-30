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
from ln_core.asr import probe_asr_kit
from ln_core.errors import ConfigOrAuthError, FallbackError, TransientError
from ln_core.logging_utils import emit_cli_result
from ln_core.models import MediaMeta
from ln_core.registry import PluginRegistry
from ln_core.retry import RetryPolicy, run_with_retry
from ln_core.shell import CmdResult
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

    def test_asr_environment_overrides(self) -> None:
        overrides = {
            "LN_ASR_ENGINE": "faster-whisper", "LN_ASR_MODEL": "tiny",
            "LN_ASR_DEVICE": "cpu", "LN_ASR_LANGUAGE": "en",
            "LN_ASR_EXECUTABLE": "custom-asr", "LN_ASR_NO_UPDATE_CHECK": "1",
        }
        with mock.patch.dict(os.environ, overrides):
            asr = load_config().get("asr")
            for key in ("engine", "model", "device", "language", "executable"):
                self.assertEqual(asr[key], overrides[f"LN_ASR_{key.upper()}"])
            self.assertIs(asr["no_update_check"], True)
            os.environ["LN_ASR_NO_UPDATE_CHECK"] = "false"
            self.assertIs(load_config().get("asr", "no_update_check"), False)

    def _diagnostics(self, *argv: str) -> dict:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = ln_cli.main([*argv, "--no-network"])
        payload = json.loads(buf.getvalue())
        self.assertEqual(code, 0, payload)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["command"], argv[0])
        self.assertLess(len(buf.getvalue().encode("utf-8")), 8192)
        data = payload["data"]
        for group in ("sources", "asr_engines", "storage_sinks"):
            self.assertTrue(data[group])
            for entry in data[group]:
                self.assertIn("available", entry)
                self.assertIn("resolved_path", entry)
                self.assertIn("auth_source", entry)
        return payload

    def test_doctor_and_plugins_use_kit_backends_locks_and_cached_notice(self) -> None:
        update = {"current": "0.1.0", "latest": "0.2.0", "upgrade_cmd": "asr-kit update --yes",
                  "release_url": "https://github.com/AloneAtWar/asr-kit/releases/tag/v0.2.0"}
        gpu = {"available": True, "devices": [{"name": "GPU", "memory_free_mb": 6000}]}
        locks = {"locked": True, "active_locks": [{"pid": 42}], "stale_locks": []}
        report = {
            "version": "0.1.0", "hardware": {"nvidia": gpu}, "gpu_locks": locks,
            "tools": {"ffmpeg": "ffmpeg"},
            "backends": [
                {"backend": "faster-whisper", "installed": True, "mode": "isolated",
                 "python_path": "venv/python", "accelerator": "cuda"},
                {"backend": "funasr", "installed": False},
                {"backend": "cloud-asr", "installed": True, "mode": "api",
                 "api_key_env": "ASR_KEY", "api_key_present": True},
            ],
            "models": {"installed_count": 1000, "installed_aliases": ["tiny"] * 1000},
            "routing": {"fallback_chain": ["funasr", "faster-whisper", "cloud-asr"]},
            "issues": ["Wait for GPU 0 or select --device cpu."],
        }
        with mock.patch("ln_core.asr.engines.find_asr_kit", return_value="asr-kit"), mock.patch(
            "ln_core.asr.engines.run_cmd"
        ) as run, mock.patch("ln_core.doctor.probe_gpu") as local_gpu, mock.patch.dict(
            os.environ, {"LN_ASR_NO_UPDATE_CHECK": "false"}
        ):
            for argv in (("doctor",), ("plugins", "--check")):
                response = {"ok": True, "command": "doctor", "data": dict(report)}
                if argv[0] == "doctor":
                    response["update_available"] = update
                else:
                    response["data"]["update_available"] = update
                run.return_value = CmdResult(0, json.dumps(response), "", [])
                payload = self._diagnostics(*argv)
                run.assert_called_once_with(["asr-kit", "doctor", "--json", "--no-network"], timeout_sec=15)
                run.reset_mock()
                local_gpu.assert_not_called()
                data = payload["data"]
                self.assertEqual(data["gpu"], gpu)
                self.assertEqual(data["gpu_locks"], locks)
                self.assertTrue(data["asr_kit"]["available"])
                self.assertEqual(data["asr_kit"]["version"], "0.1.0")
                self.assertEqual(data["asr_update_available"], update)
                self.assertIn("asr-kit update --yes", payload["warnings"][0])
                self.assertIn("0.2.0", payload["warnings"][0])
                self.assertIn(report["issues"][0], [issue["message"] for issue in data["issues"]])
                engines = data["asr_engines"]
                self.assertEqual([e["name"] for e in engines], ["faster-whisper", "funasr", "cloud-asr"])
                self.assertEqual([e["available"] for e in engines], [True, False, True])
                self.assertEqual(engines[0]["resolved_path"], "venv/python")
                self.assertEqual(engines[2]["auth_source"], "env:ASR_KEY")

    def test_doctor_and_plugins_missing_asr_kit(self) -> None:
        gpu = {"available": False, "devices": []}
        with mock.patch("ln_core.asr.engines.find_asr_kit", return_value=None), mock.patch(
            "ln_core.asr.engines.run_cmd"
        ) as run, mock.patch("ln_core.doctor.probe_gpu", return_value=gpu):
            for argv in (("doctor",), ("plugins", "--check")):
                payload = self._diagnostics(*argv)
                data = payload["data"]
                self.assertEqual(data["gpu"], gpu)
                self.assertEqual(data["gpu_locks"], {})
                self.assertFalse(data["asr_kit"]["available"])
                self.assertFalse(data.get("asr_update_available"))
                self.assertNotIn("warnings", payload)
                engine, = data["asr_engines"]
                self.assertEqual(engine["name"], "asr-kit")
                self.assertFalse(engine["available"])
                self.assertIn("uv tool install", engine["issues"][0])
                self.assertTrue(any("asr-kit setup --yes" in item["message"] for item in data["issues"]))
            run.assert_not_called()

    def test_asr_kit_probe_handles_timeout_and_update_opt_out(self) -> None:
        cfg = load_config(cli_overrides={"asr": {"no_update_check": True}})
        with mock.patch("ln_core.asr.engines.find_asr_kit", return_value="kit"), mock.patch(
            "ln_core.asr.engines.run_cmd", side_effect=TransientError("Timeout")
        ) as run:
            result = probe_asr_kit(cfg)
        run.assert_called_once_with(["kit", "doctor", "--json", "--no-update-check"], timeout_sec=15)
        self.assertFalse(result["available"])
        self.assertIn("Timeout", result["issues"][0])

    def test_doctor_probes_youtube_panel_plugin(self) -> None:
        gpu = {"available": False, "devices": []}
        opencli_ok = {"available": True, "resolved_path": "opencli", "mode": "native"}
        with tempfile.TemporaryDirectory() as td:
            env = {"HOME": td, "USERPROFILE": td}
            with mock.patch.dict(os.environ, env), mock.patch(
                "ln_core.doctor._probe_opencli", return_value=opencli_ok
            ), mock.patch("ln_core.asr.engines.find_asr_kit", return_value=None), mock.patch(
                "ln_core.doctor.probe_gpu", return_value=gpu
            ):
                # 1. Plugin missing -> reported in details & actionable issue
                payload_missing = self._diagnostics("doctor")
                yt_missing = next(s for s in payload_missing["data"]["sources"] if s["name"] == "youtube")
                self.assertTrue(yt_missing["available"])
                self.assertFalse(yt_missing["details"]["youtube_panel_installed"])
                self.assertTrue(
                    any(
                        "opencli plugin install github:AloneAtWar/opencli-plugins/youtube-panel" in msg
                        for msg in yt_missing.get("issues", [])
                    )
                )

                # 2. Plugin directory installed -> detected cleanly without plugin warning
                (Path(td) / ".opencli" / "plugins" / "youtube-panel").mkdir(parents=True)
                payload_present = self._diagnostics("doctor")
                yt_present = next(s for s in payload_present["data"]["sources"] if s["name"] == "youtube")
                self.assertTrue(yt_present["available"])
                self.assertTrue(yt_present["details"]["youtube_panel_installed"])
                self.assertFalse(
                    any("youtube-panel" in msg for msg in yt_present.get("issues", []))
                )


if __name__ == "__main__":
    unittest.main()
