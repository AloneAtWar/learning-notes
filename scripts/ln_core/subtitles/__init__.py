"""Subtitle layer public exports."""

from .chain import (
    SUBTITLE_REGISTRY,
    EmbeddedStreamSubtitleProvider,
    PlatformSubtitleProvider,
    SidecarSubtitleProvider,
    SubtitleChain,
    SubtitleChainOutcome,
    SubtitleContext,
    SubtitleProvider,
    probe_media_duration,
)
from .language_gate import LanguageGateResult, evaluate_subtitle_file, evaluate_transcript_language
from .parsers import (
    parse_auto_subtitle,
    parse_chunk_source_lines,
    parse_opencli_bilibili_json,
    parse_srt_or_vtt,
    parse_subtitle_file,
    parse_timestamp_sec,
)

__all__ = [
    "SUBTITLE_REGISTRY",
    "SubtitleProvider",
    "SubtitleContext",
    "SubtitleChain",
    "SubtitleChainOutcome",
    "SidecarSubtitleProvider",
    "PlatformSubtitleProvider",
    "EmbeddedStreamSubtitleProvider",
    "probe_media_duration",
    "LanguageGateResult",
    "evaluate_subtitle_file",
    "evaluate_transcript_language",
    "parse_timestamp_sec",
    "parse_opencli_bilibili_json",
    "parse_srt_or_vtt",
    "parse_chunk_source_lines",
    "parse_auto_subtitle",
    "parse_subtitle_file",
]
