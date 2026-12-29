"""ASR plugins and delegation to asr-kit's backend router."""

from __future__ import annotations

from pathlib import Path

from ..config import AppConfig
from ..errors import FallbackError, LearningNotesError
from ..logging_utils import EventLogger
from ..models import TranscriptDoc
from ..registry import PluginRegistry
from .base import ASREngine, TranscribeOptions
from .engines import AsrKitEngine, find_asr_kit, probe_asr_kit

ASR_REGISTRY: PluginRegistry[ASREngine] = PluginRegistry("asr_engine")
ASR_REGISTRY.register("asr-kit", AsrKitEngine, priority=10)


def transcribe_with_fallback(
    media_path: Path,
    out_dir: Path,
    config: AppConfig,
    *,
    engine_name: str | None = None,
    options: TranscribeOptions | None = None,
    logger: EventLogger | None = None,
) -> tuple[TranscriptDoc, str, list[dict]]:
    """Run a registered plugin chain or delegate a backend selection once."""
    opts = options or TranscribeOptions.from_config(config, out_dir)
    selected = engine_name or config.get("asr", "engine") or "auto"
    # Existing third-party plugins can still configure their own fallback chain.
    legacy_plugin = config.get("asr", "default_engine")
    if not engine_name and selected == "auto" and legacy_plugin and legacy_plugin in ASR_REGISTRY:
        selected = legacy_plugin
    chain = [selected]
    if not engine_name and selected in ASR_REGISTRY and selected != AsrKitEngine.name:
        chain.extend(name for name in config.get("asr", "fallback_chain", default=[]) if name != selected)

    attempts: list[dict] = []
    last_error: LearningNotesError | None = None
    for name in chain:
        plugin = name if name in ASR_REGISTRY else AsrKitEngine.name
        engine = ASR_REGISTRY.create(plugin, config, logger)
        if isinstance(engine, AsrKitEngine):
            # The CLI owns backend fallbacks and returns structured retry advice.
            doc = engine.transcribe(media_path, out_dir, opts, backend_engine=name)
            used = doc.track_meta["asr_kit_engine"]
            attempts.extend(doc.track_meta.get("asr_kit_attempts") or [
                {"engine": used, "status": "ok", "segments": len(doc.segments)}
            ])
            return doc, used, attempts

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
                logger.warn("asr", f"Engine '{name}' failed: {exc}")

    raise FallbackError(
        f"All ASR plugins in {chain} failed or were unavailable.",
        code="ALL_ASR_FAILED",
        suggested_action=(last_error and last_error.suggested_action) or "Check the selected ASR plugin.",
        details={"attempts": attempts},
    )


__all__ = [
    "ASR_REGISTRY",
    "ASREngine",
    "TranscribeOptions",
    "AsrKitEngine",
    "find_asr_kit",
    "probe_asr_kit",
    "transcribe_with_fallback",
]
