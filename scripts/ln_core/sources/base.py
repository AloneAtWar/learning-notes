"""Abstract base class for platform / media source adapters (Layer 1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..errors import FallbackError
from ..logging_utils import EventLogger
from ..models import CommentItem, MediaMeta, TranscriptDoc


class SourceAdapter(ABC):
    """Plugin interface for video platforms, cloud drives, local files, and web pages."""

    name: str = "base"
    capabilities: frozenset[str] = frozenset({"meta"})

    def __init__(self, config: AppConfig, logger: EventLogger | None = None) -> None:
        self.config = config
        self.logger = logger

    @classmethod
    @abstractmethod
    def can_handle(cls, ref: str) -> bool:
        """Return True if this adapter recognizes ``ref`` (URL, ID, or file path)."""

    @classmethod
    @abstractmethod
    def extract_source_id(cls, ref: str) -> str:
        """Return a stable, filesystem-safe identifier for deduplication and workspace naming."""

    @abstractmethod
    def fetch_meta(self, ref: str) -> MediaMeta:
        """Fetch source metadata normalized into ``MediaMeta``."""

    def fetch_subtitle(
        self,
        ref: str,
        *,
        lang: str = "zh-CN",
        out_dir: Path | None = None,
    ) -> tuple[TranscriptDoc, Path | None]:
        """Optional: fetch platform-provided subtitle normalized into ``TranscriptDoc``."""
        raise FallbackError(
            f"Source '{self.name}' does not provide direct subtitle API.",
            code="NO_PLATFORM_SUBTITLE",
        )

    def list_files(
        self,
        ref: str,
        *,
        find: str | None = None,
        refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Optional: list or search candidate files inside a cloud drive or directory."""
        return []

    def download_media(
        self,
        ref: str,
        out_dir: Path,
        *,
        quality: str | None = None,
        file_selection: str | None = None,
        dry_run: bool = False,
    ) -> list[Path]:
        """Optional: download media file(s) to ``out_dir`` and return local paths."""
        raise FallbackError(
            f"Source '{self.name}' does not support media download.",
            code="DOWNLOAD_UNSUPPORTED",
        )

    def fetch_comments(self, ref: str, *, limit: int = 50) -> list[CommentItem]:
        """Optional: fetch audience comments normalized into ``CommentItem`` list."""
        return []
