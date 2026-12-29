"""Abstract storage/publish sink interface (Layer 5)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..logging_utils import EventLogger
from ..models import MediaMeta
from ..workspace import Workspace

_PLACEHOLDER_AUTHORS = {"", "未知", "unknown", "none", "null", "n/a", "-", "未分类", "general"}


def parse_frontmatter(text: str) -> dict[str, Any]:
    """Parse leading YAML Frontmatter from Markdown text into a flat/mapping dict."""
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return {}
    end_idx = normalized.find("\n---", 4)
    if end_idx == -1:
        return {}
    fm_body = normalized[4:end_idx]

    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(fm_body)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass

    # Lightweight line-by-line fallback (tolerates unquoted colons in values or missing PyYAML)
    parsed: dict[str, Any] = {}
    for raw_line in fm_body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        if raw_line.startswith((" ", "\t", "-")):
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1].strip()
        if key:
            parsed[key] = val
    return parsed


def _clean_meta_str(val: Any) -> str:
    if val is None or isinstance(val, (list, dict, bool)):
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def resolve_publish_metadata(
    draft_text: str,
    meta: MediaMeta | None,
    *,
    title_override: str | None = None,
    author_override: str | None = None,
    target_override: str | None = None,
    fallback_title: str = "untitled",
) -> tuple[str, str]:
    """Resolve effective ``(title, author)`` for publish path & Git commit metadata.

    Priority (high -> low):
    - title:  CLI `--title` > draft.md Frontmatter `title` > target filename stem (if `.md`) > media_meta.title > fallback
    - author: CLI `--author` > draft.md Frontmatter `author`/`channel` > media_meta.author/channel > ""
    """
    fm = parse_frontmatter(draft_text)

    target_stem = ""
    if target_override:
        tp = Path(target_override)
        if tp.suffix.lower() == ".md":
            target_stem = tp.stem.strip()

    title_candidates = [
        _clean_meta_str(title_override),
        _clean_meta_str(fm.get("title")),
        target_stem,
        _clean_meta_str(meta.title if meta else ""),
        _clean_meta_str(fallback_title),
    ]
    title = next((c for c in title_candidates if c), "untitled")

    def _valid_author(raw: Any) -> str:
        cleaned = _clean_meta_str(raw)
        if cleaned.lower() in _PLACEHOLDER_AUTHORS:
            return ""
        return cleaned

    author_candidates = [
        _clean_meta_str(author_override),
        _valid_author(fm.get("author")),
        _valid_author(fm.get("channel")),
        _valid_author(meta.author if meta else ""),
        _valid_author(meta.channel if meta else ""),
    ]
    author = next((c for c in author_candidates if c), "")
    return title, author


@dataclass
class PublishPlan:
    sink: str
    target_path: str
    assets_dir: str = ""
    asset_transfers: list[dict[str, str]] = field(default_factory=list)
    existing_target: bool = False
    related_notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PublishResult:
    sink: str
    target_path: str
    copied_assets: list[str] = field(default_factory=list)
    wikilink_checks: dict[str, Any] = field(default_factory=dict)
    git_commit: str | None = None
    git_pushed: bool = False
    verified: bool = False
    warnings: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StorageSink(ABC):
    """Plugin interface decoupling note storage from Obsidian or any specific backend."""

    name: str = "base"

    def __init__(self, config: AppConfig, logger: EventLogger | None = None) -> None:
        self.config = config
        self.logger = logger

    @abstractmethod
    def plan_publish(
        self,
        workspace: Workspace,
        *,
        target_override: str | None = None,
        title_override: str | None = None,
        author_override: str | None = None,
    ) -> PublishPlan:
        """Compute a dry-run publish plan (paths, asset copies, conflicts, related notes)."""

    @abstractmethod
    def publish(
        self,
        workspace: Workspace,
        plan: PublishPlan,
        *,
        commit: bool = False,
        push: bool = False,
    ) -> PublishResult:
        """Execute ``plan`` and verify the published artifact."""
