"""Canonical Intermediate Representation (IR) models shared across all layers.

Every upstream layer (Source, Subtitle, ASR) normalizes into these dataclasses,
and every downstream layer (Chunker, Processor, Assembler, Auditor, Sink)
consumes them without knowing the original platform or engine quirks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class MediaMeta:
    source_id: str
    platform: str  # bilibili | youtube | xiaoyuzhou | baidu-netdisk | local | web | text
    title: str
    author: str = ""
    url: str = ""
    channel: str = ""
    duration_sec: float | None = None
    publish_date: str = ""
    series: str = ""
    episode: str = ""
    source_type: str = "video"  # video | audio | web | text
    stats: dict[str, Any] = field(default_factory=dict)
    capabilities: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MediaMeta":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


@dataclass
class TranscriptSegment:
    id: int
    start_sec: float
    end_sec: float
    text: str
    speaker: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["speaker"] is None:
            del d["speaker"]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptSegment":
        return cls(
            id=int(data["id"]),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            text=str(data["text"]),
            speaker=data.get("speaker"),
        )


@dataclass
class TranscriptDoc:
    language: str  # e.g. zh, en, mixed, unknown
    origin: str  # human_sub | ai_sub | asr | raw_text | web
    provider: str  # e.g. bilibili-opencli, sidecar-srt, funasr:paraformer-zh
    segments: list[TranscriptSegment] = field(default_factory=list)
    needs_asr_review: bool = False
    track_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def total_duration_sec(self) -> float:
        if not self.segments:
            return 0.0
        return max(seg.end_sec for seg in self.segments)

    @property
    def full_text(self) -> str:
        return "\n".join(seg.text for seg in self.segments if seg.text.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "origin": self.origin,
            "provider": self.provider,
            "needs_asr_review": self.needs_asr_review,
            "segment_count": len(self.segments),
            "total_duration_sec": round(self.total_duration_sec, 2),
            "track_meta": self.track_meta,
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptDoc":
        return cls(
            language=str(data.get("language", "unknown")),
            origin=str(data.get("origin", "unknown")),
            provider=str(data.get("provider", "unknown")),
            needs_asr_review=bool(data.get("needs_asr_review", False)),
            track_meta=dict(data.get("track_meta") or {}),
            segments=[TranscriptSegment.from_dict(s) for s in data.get("segments", [])],
        )


@dataclass
class CommentItem:
    rpid: str
    author: str
    text: str
    likes: int = 0
    replies: int = 0
    created_at: str = ""
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CommentItem":
        return cls(
            rpid=str(data.get("rpid", data.get("id", ""))),
            author=str(data.get("author", "")),
            text=str(data.get("text", data.get("content", ""))),
            likes=int(data.get("likes", 0) or 0),
            replies=int(data.get("replies", 0) or 0),
            created_at=str(data.get("created_at", data.get("time", ""))),
            rank=int(data.get("rank", 0) or 0),
        )


@dataclass
class AuditIssue:
    severity: str  # error | warning
    code: str
    message: str
    location: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["location"] is None:
            del d["location"]
        return d


@dataclass
class AuditReport:
    target: str
    profile: str
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    errors: list[AuditIssue] = field(default_factory=list)
    warnings: list[AuditIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "profile": self.profile,
            "passed": self.passed,
            "metrics": self.metrics,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
        }


def format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"
