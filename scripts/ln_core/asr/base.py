"""Abstract base class for pluggable ASR / speech-to-text engines (Layer 3)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..logging_utils import EventLogger
from ..models import TranscriptDoc


DEFAULT_ASR_MODEL = "large-v3-turbo-ct2"
BUILTIN_MODEL_ALIASES: dict[str, str] = {
    "large-v3-turbo-ct2": "deepdml/faster-whisper-large-v3-turbo-ct2",
}
OPENAI_WHISPER_MODEL_FALLBACKS: dict[str, str] = {
    "large-v3-turbo-ct2": "large-v3-turbo",
    "deepdml/faster-whisper-large-v3-turbo-ct2": "large-v3-turbo",
}


@dataclass
class TranscribeOptions:
    model: str = DEFAULT_ASR_MODEL
    language: str | None = "zh"
    device: str = "auto"  # auto | cuda | cpu
    device_index: int = 0
    compute_type: str = "float16"
    batch_size: int = 8
    beam_size: int = 5
    vad_filter: bool = True
    min_silence_duration_ms: int = 500
    progress_file: Path | None = None
    progress_interval: int = 5
    extra: dict[str, Any] = field(default_factory=dict)


class ASREngine(ABC):
    """Plugin interface for interchangeable Whisper / ASR backends."""

    name: str = "base"

    def __init__(self, config: AppConfig, logger: EventLogger | None = None) -> None:
        self.config = config
        self.logger = logger

    def resolve_model_id(self, model: str) -> str:
        """Resolve short model aliases (e.g. large-v3-turbo-ct2) to backend model IDs."""
        aliases = dict(BUILTIN_MODEL_ALIASES)
        cfg_aliases = self.config.get("asr", "model_aliases", default={}) or {}
        if isinstance(cfg_aliases, dict):
            for k, v in cfg_aliases.items():
                if k and v:
                    aliases[str(k)] = str(v)
        return aliases.get(model, model)

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this engine's runtime/executable/credentials are usable."""

    @abstractmethod
    def transcribe(
        self,
        media_path: Path,
        out_dir: Path,
        options: TranscribeOptions,
    ) -> TranscriptDoc:
        """Transcribe ``media_path`` and return a normalized ``TranscriptDoc``."""

    @staticmethod
    def read_progress(progress_file: Path) -> dict[str, Any] | None:
        """Safely read JSON progress file, tolerating partial writes or NUL bytes."""
        if not progress_file.exists():
            return None
        try:
            raw = progress_file.read_bytes()
            if not raw or raw.strip(b"\x00 \t\r\n") == b"":
                return None
            return json.loads(raw.decode("utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            return None
