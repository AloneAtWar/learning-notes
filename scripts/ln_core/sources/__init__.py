"""Source adapter registry & auto-routing."""

from __future__ import annotations

from ..config import AppConfig
from ..errors import UnsupportedSourceError
from ..logging_utils import EventLogger
from ..registry import PluginRegistry
from .baidu_netdisk import BaiduNetdiskAdapter
from .base import SourceAdapter
from .bilibili import BilibiliAdapter
from .local_web import LocalFileAdapter, WebPageAdapter
from .xiaoyuzhou import XiaoyuzhouAdapter
from .youtube import YouTubeAdapter

SOURCE_REGISTRY: PluginRegistry[SourceAdapter] = PluginRegistry("source")
SOURCE_REGISTRY.register("bilibili", BilibiliAdapter, priority=10)
SOURCE_REGISTRY.register("youtube", YouTubeAdapter, priority=20)
SOURCE_REGISTRY.register("xiaoyuzhou", XiaoyuzhouAdapter, priority=25)
SOURCE_REGISTRY.register("baidu-netdisk", BaiduNetdiskAdapter, priority=30)
SOURCE_REGISTRY.register("local", LocalFileAdapter, priority=50)
SOURCE_REGISTRY.register("web", WebPageAdapter, priority=90)


def resolve_source_adapter(
    ref: str,
    config: AppConfig,
    *,
    explicit_name: str | None = None,
    logger: EventLogger | None = None,
) -> SourceAdapter:
    """Resolve explicit or auto-matched ``SourceAdapter`` for ``ref``."""
    if explicit_name:
        return SOURCE_REGISTRY.create(explicit_name, config, logger)
    for name in SOURCE_REGISTRY.names():
        cls = SOURCE_REGISTRY.get_factory(name)
        if getattr(cls, "can_handle", None) and cls.can_handle(ref):  # type: ignore[attr-defined]
            return cls(config, logger)
    raise UnsupportedSourceError(
        f"No registered source adapter can handle: {ref}",
        suggested_action=f"Pass --source explicitly ({', '.join(SOURCE_REGISTRY.names())}) or check the path/URL.",
    )


__all__ = [
    "SOURCE_REGISTRY",
    "SourceAdapter",
    "BilibiliAdapter",
    "YouTubeAdapter",
    "XiaoyuzhouAdapter",
    "BaiduNetdiskAdapter",
    "LocalFileAdapter",
    "WebPageAdapter",
    "resolve_source_adapter",
]
