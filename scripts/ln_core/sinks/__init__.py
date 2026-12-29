"""Storage sink registry."""

from __future__ import annotations

from ..config import AppConfig
from ..logging_utils import EventLogger
from ..registry import PluginRegistry
from .base import PublishPlan, PublishResult, StorageSink, parse_frontmatter, resolve_publish_metadata
from .obsidian_git import (
    ObsidianGitSink,
    check_obsidian_wikilinks,
    detect_vault_root_from_target,
    sanitize_filename,
    strip_draft_markers_linewise,
)
from .other_sinks import LocalMarkdownSink, NotionSink, markdown_to_notion_blocks

SINK_REGISTRY: PluginRegistry[StorageSink] = PluginRegistry("storage_sink")
SINK_REGISTRY.register("obsidian-git", ObsidianGitSink, priority=10)
SINK_REGISTRY.register("local-md", LocalMarkdownSink, priority=20)
SINK_REGISTRY.register("notion", NotionSink, priority=30)


def create_sink(
    config: AppConfig,
    *,
    sink_name: str | None = None,
    logger: EventLogger | None = None,
) -> StorageSink:
    name = sink_name or str(config.get("storage", "default_sink", default="obsidian-git"))
    return SINK_REGISTRY.create(name, config, logger)


__all__ = [
    "SINK_REGISTRY",
    "StorageSink",
    "PublishPlan",
    "PublishResult",
    "ObsidianGitSink",
    "LocalMarkdownSink",
    "NotionSink",
    "create_sink",
    "parse_frontmatter",
    "resolve_publish_metadata",
    "detect_vault_root_from_target",
    "check_obsidian_wikilinks",
    "sanitize_filename",
    "strip_draft_markers_linewise",
    "markdown_to_notion_blocks",
]
