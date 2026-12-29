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


@dataclass
class TranscribeOptions:
    model: str | None = None
    language: str | None = "zh"
    device: str = "auto"  # auto | cuda | cpu
    device_index: int = 0
    compute_type: str | None = None
    batch_size: int | str | None = None
    beam_size: int | None = None
    vad_filter: bool | None = None
    min_silence_duration_ms: int | None = None
    progress_file: Path | None = None
    lock_timeout_sec: float | None = None
    no_update_check: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: AppConfig, out_dir: Path) -> TranscribeOptions:
        """Share the same resolved options between CLI and library calls."""
        asr = config.get("asr", default={}) or {}
        return cls(
            model=asr.get("model"),
            language=asr.get("language", "zh"),
            device=asr.get("device", "auto"),
            device_index=asr.get("device_index", 0),
            compute_type=asr.get("compute_type"),
            batch_size=asr.get("batch_size"),
            beam_size=asr.get("beam_size"),
            vad_filter=asr.get("vad_filter"),
            min_silence_duration_ms=asr.get("min_silence_duration_ms"),
            progress_file=out_dir / "progress.json",
            lock_timeout_sec=asr.get("lock_timeout_sec"),
            no_update_check=asr.get("no_update_check", False),
        )


class ASREngine(ABC):
    """Plugin interface for speech recognition."""

    name: str = "base"

    def __init__(self, config: AppConfig, logger: EventLogger | None = None) -> None:
        self.config = config
        self.logger = logger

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
