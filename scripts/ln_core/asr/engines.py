"""Adapter for the asr-kit command line and its v1.0 transcript format."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from ..config import AppConfig, expand_path
from ..errors import ConfigOrAuthError, FallbackError, LearningNotesError, TransientError
from ..models import TranscriptDoc, TranscriptSegment
from ..shell import CmdResult, run_cmd
from .base import ASREngine, TranscribeOptions

_INSTALL = (
    "Install asr-kit (`uv tool install git+https://github.com/AloneAtWar/asr-kit.git`) "
    "and run `asr-kit setup --yes`."
)


def find_asr_kit(config: AppConfig | None = None) -> str | None:
    """Resolve an executable path or command name in override order."""
    configured = config.get("asr", "executable") if config else None
    for candidate in (os.environ.get("ASR_KIT_BIN"), configured):
        if candidate:
            resolved = shutil.which(str(expand_path(candidate)))
            if resolved:
                return resolved
    return shutil.which("asr-kit")


def _envelope(result: CmdResult) -> dict[str, Any]:
    try:
        payload = json.loads(result.stdout.lstrip("\ufeff"))
        if not isinstance(payload, dict) or not isinstance(payload.get("ok"), bool):
            raise ValueError("Missing asr-kit result status")
    except ValueError as exc:
        raise ConfigOrAuthError(
            "asr-kit did not return a valid JSON envelope.",
            code="ASR_KIT_INVALID_RESPONSE",
            suggested_action="Check the configured executable with `asr-kit doctor --json`.",
            details={"exit_code": result.returncode, "stderr": (result.stderr or "").strip()[:500]},
        ) from exc
    if result.returncode or not payload["ok"]:
        error = payload["error"] if isinstance(payload.get("error"), dict) else {}
        error_type: type[LearningNotesError]
        if error.get("retryable"):
            error_type = TransientError
        elif error.get("fallbackable"):
            error_type = FallbackError
        else:
            error_type = ConfigOrAuthError
        failure = error_type(
            error.get("message") or f"asr-kit exited with status {result.returncode}.",
            code=error.get("code") or "ASR_KIT_FAILED",
            suggested_action=error.get("suggested_action") or payload.get("next_action"),
            details=error.get("details"),
        )
        # A retryable asr-kit error (e.g. GPU_LOCKED) can forbid switching engines.
        failure.fallbackable = error.get("fallbackable", failure.fallbackable)
        raise failure
    if not isinstance(payload.get("data"), dict):
        raise ConfigOrAuthError("Missing asr-kit result data.", code="ASR_KIT_INVALID_RESPONSE")
    return payload


def _load_transcript(payload: dict[str, Any]) -> TranscriptDoc:
    data = payload["data"]
    try:
        path = Path(data["outputs"]["json"])
        transcript = json.loads(path.read_text(encoding="utf-8-sig"))
        if transcript["schema_version"] != "1.0":
            raise ValueError(f"Unsupported schema version {transcript['schema_version']}")
        segments = [TranscriptSegment.from_dict(s) for s in transcript["segments"]]
        engine, model = data["engine"], data["model"]
        runtime = data.get("runtime_meta") or transcript.get("runtime_meta") or {}
        if not isinstance(runtime, dict):
            raise ValueError("Expected runtime_meta to be an object")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigOrAuthError(
            f"Cannot read the asr-kit v1.0 transcript: {exc}",
            code="ASR_KIT_INVALID_TRANSCRIPT",
            suggested_action="Check the JSON output path and asr-kit version, then retry transcribe.",
        ) from exc

    meta = {
        "actual_device": runtime.get("actual_device"),
        "actual_batch_size": runtime.get("actual_batch_size", runtime.get("batch_size")),
        "fallback_reason": runtime.get("fallback_reason"),
        "routing_reason": data.get("routing_reason"),
        "runtime_meta": runtime,
        "asr_kit_engine": engine,
        "asr_kit_model": model,
        "asr_kit_attempts": data.get("attempts") or [],
        "asr_kit_warnings": payload.get("warnings") or [],
    }
    if payload.get("update_available"):
        meta["update_available"] = payload["update_available"]
    return TranscriptDoc(
        language=transcript.get("language") or data.get("language") or "unknown",
        origin="asr",
        provider=f"{engine}:{model}",
        segments=segments,
        needs_asr_review=True,
        track_meta=meta,
    )


class AsrKitEngine(ASREngine):
    """Delegate backend selection and recognition to the external asr-kit CLI."""

    name = "asr-kit"

    def is_available(self) -> bool:
        return find_asr_kit(self.config) is not None

    def transcribe(
        self, media_path: Path, out_dir: Path, options: TranscribeOptions, *, backend_engine: str | None = None
    ) -> TranscriptDoc:
        exe = find_asr_kit(self.config)
        if not exe:
            raise ConfigOrAuthError(
                "asr-kit CLI is not installed or not in PATH.",
                code="ASR_KIT_NOT_INSTALLED",
                suggested_action=_INSTALL,
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        # Keep output separate from progress.json and transcript.review.json.
        stem = re.sub(r"[^\w.-]+", "_", media_path.stem).strip("._-")[:80] or "audio"
        argv = [
            exe, "transcribe", str(media_path), "--format", "json", "--out-dir", str(out_dir),
            "--output-stem", f"asr-{stem}", "--json",
        ]
        if backend_engine and backend_engine != self.name:
            argv.extend(["--engine", backend_engine])
        if options.model and options.model != "auto":
            argv.extend(["--model", options.model])
        for flag, value in (
            ("--lang", options.language),
            ("--device", options.device),
            ("--device-index", options.device_index),
            ("--compute-type", options.compute_type),
            ("--batch-size", options.batch_size),
            ("--beam-size", options.beam_size),
            ("--min-silence-duration-ms", options.min_silence_duration_ms),
            ("--progress-file", options.progress_file),
            ("--lock-timeout", options.lock_timeout_sec),
        ):
            if value is not None and value != "":
                argv.extend([flag, str(value)])
        if options.vad_filter is not None:
            argv.append("--vad" if options.vad_filter else "--no-vad")
        if options.no_update_check:
            argv.append("--no-update-check")

        return _load_transcript(_envelope(run_cmd(argv, timeout_sec=7200.0)))


def probe_asr_kit(config: AppConfig, *, check_network: bool = True) -> dict[str, Any]:
    """Report CLI and backend readiness without making ASR mandatory."""
    exe = find_asr_kit(config)
    if not exe:
        return {"available": False, "resolved_path": None, "issues": [_INSTALL]}
    argv = [exe, "doctor", "--json"]
    if not check_network:
        argv.append("--no-network")
    if config.get("asr", "no_update_check"):
        argv.append("--no-update-check")
    try:
        payload = _envelope(run_cmd(argv, timeout_sec=15))
    except (LearningNotesError, OSError) as exc:
        issue = f"asr-kit doctor failed: {exc}"
        if isinstance(exc, LearningNotesError) and exc.suggested_action:
            issue += f" {exc.suggested_action}"
        return {"available": False, "resolved_path": exe, "issues": [issue]}

    data = payload["data"]
    return {
        "available": True,
        "resolved_path": exe,
        "version": data.get("version"),
        "hardware": data.get("hardware") or {},
        "tools": data.get("tools") or {},
        "gpu_locks": data.get("gpu_locks") or {},
        "backends": data.get("backends") or [],
        "models": data.get("models") or {},
        "routing": data.get("routing") or {},
        "issues": data.get("issues") or [],
        "update_available": payload.get("update_available") or data.get("update_available"),
    }
