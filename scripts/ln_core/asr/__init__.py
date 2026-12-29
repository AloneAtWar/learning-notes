"""ASR engine registry & fallback chain execution."""

from __future__ import annotations

from pathlib import Path

from ..config import AppConfig
from ..errors import FallbackError, LearningNotesError
from ..logging_utils import EventLogger
from ..models import TranscriptDoc
from ..registry import PluginRegistry
from .base import ASREngine, DEFAULT_ASR_MODEL, TranscribeOptions
from .engines import (
    CloudASREngine,
    FasterWhisperPythonEngine,
    StandardWhisperEngine,
    WhisperGpuEngine,
)

ASR_REGISTRY: PluginRegistry[ASREngine] = PluginRegistry("asr_engine")
ASR_REGISTRY.register("faster-whisper", FasterWhisperPythonEngine, priority=10)
ASR_REGISTRY.register("whisper-gpu", WhisperGpuEngine, priority=20)
ASR_REGISTRY.register("openai-whisper", StandardWhisperEngine, priority=30)
ASR_REGISTRY.register("cloud-asr", CloudASREngine, priority=40)


def transcribe_with_fallback(
    media_path: Path,
    out_dir: Path,
    config: AppConfig,
    *,
    engine_name: str | None = None,
    options: TranscribeOptions | None = None,
    logger: EventLogger | None = None,
) -> tuple[TranscriptDoc, str, list[dict]]:
    """Run transcription via explicit engine or configured fallback chain."""
    opts = options or TranscribeOptions(
        model=str(config.get("asr", "model", default=DEFAULT_ASR_MODEL)),
        language=config.get("asr", "language", default="zh"),
        device=str(config.get("asr", "device", default="auto")),
        device_index=int(config.get("asr", "device_index", default=0)),
        compute_type=str(config.get("asr", "compute_type", default="float16")),
        batch_size=int(config.get("asr", "batch_size", default=8)),
        beam_size=int(config.get("asr", "beam_size", default=5)),
        vad_filter=bool(config.get("asr", "vad_filter", default=True)),
        min_silence_duration_ms=int(config.get("asr", "min_silence_duration_ms", default=500)),
        progress_file=out_dir / "progress.json",
    )
    if engine_name:
        chain = [engine_name]
    else:
        default_eng = config.get("asr", "default_engine")
        fallback_list = list(
            config.get("asr", "fallback_chain", default=["faster-whisper", "whisper-gpu", "openai-whisper"])
        )
        chain = ([default_eng] if default_eng else []) + [e for e in fallback_list if e != default_eng]

    attempts: list[dict] = []
    last_error: LearningNotesError | None = None
    for name in chain:
        engine = ASR_REGISTRY.create(name, config, logger)
        if not engine.is_available():
            attempts.append({"engine": name, "status": "unavailable"})
            continue
        try:
            doc = engine.transcribe(media_path, out_dir, opts)
            attempts.append({"engine": name, "status": "ok", "segments": len(doc.segments)})
            return doc, name, attempts
        except LearningNotesError as exc:
            attempts.append({"engine": name, "status": "failed", "code": exc.code, "error": str(exc)})
            if exc.suggested_action:
                attempts[-1]["suggested_action"] = exc.suggested_action
            last_error = exc
            if not exc.fallbackable:
                raise
            if logger:
                logger.warn("asr", f"Engine '{name}' failed, trying next fallback: {exc}")

    if engine_name:
        advice = (last_error and last_error.suggested_action) or f"Check {engine_name} with ln_cli.py doctor and retry the selected engine."
    else:
        advice = (last_error and last_error.suggested_action) or "Check faster-whisper installation (`pip install faster-whisper nvidia-cublas-cu12 nvidia-cudnn-cu12`) or configure cloud-asr."
    raise FallbackError(
        f"All ASR engines in chain {chain} failed or were unavailable. Last error: {last_error}",
        code="ALL_ASR_FAILED",
        suggested_action=advice,
        details={"attempts": attempts},
    )


__all__ = [
    "ASR_REGISTRY",
    "ASREngine",
    "TranscribeOptions",
    "WhisperGpuEngine",
    "StandardWhisperEngine",
    "FasterWhisperPythonEngine",
    "CloudASREngine",
    "transcribe_with_fallback",
]
