"""Workspace & Manifest state machine — single source of truth on disk.

Eliminates cross-video mixups, stale subagent self-reports, and fragile
cross-session recovery by recording identity, stage status, artifact paths,
and SHA-256 digests in ``manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .errors import GateFailedError
from .logging_utils import EventLogger, utc_now_iso
from .models import CommentItem, MediaMeta, TranscriptDoc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def slugify_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip())
    return cleaned.strip("_")[:80] or "task"


def workspace_json(path: Path, root_type: type, *, repair: str) -> Any:
    """Keep malformed workspace files out of generic tracebacks."""
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(value, root_type):
            raise ValueError(f"expected {root_type.__name__}")
        return value
    except ValueError as exc:
        raise GateFailedError(
            f"Invalid workspace JSON in {path}: {exc}", code="INVALID_WORKSPACE_JSON",
            details={"path": str(path)}, suggested_action=repair,
        ) from exc


class Workspace:
    """Manages a single task workspace directory and its ``manifest.json``."""

    SUBDIRS = ("meta", "subtitles", "media", "work", "work/chunks", "work/polished", "work/prompts", "output", "logs")

    def __init__(self, root: Path, *, log_level: str = "info") -> None:
        self.root = root.resolve()
        self.manifest_path = self.root / "manifest.json"
        self.logger = EventLogger(self.root / "logs" / "run.jsonl", level=log_level)

    @classmethod
    def for_source(
        cls,
        workspace_root: Path,
        platform: str,
        source_id: str,
        *,
        log_level: str = "info",
    ) -> "Workspace":
        ws_dir = workspace_root / f"{slugify_id(platform)}-{slugify_id(source_id)}"
        ws = cls(ws_dir, log_level=log_level)
        ws.ensure_layout()
        return ws

    def ensure_layout(self) -> None:
        for rel in self.SUBDIRS:
            (self.root / rel).mkdir(parents=True, exist_ok=True)
        if not self.manifest_path.exists():
            self._write_manifest(
                {
                    "schema_version": 1,
                    "created_at": utc_now_iso(),
                    "updated_at": utc_now_iso(),
                    "identity": {},
                    "profile": None,
                    "glossary": None,
                    "stages": {},
                    "artifacts": {},
                }
            )

    def read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            self.ensure_layout()
        repair = "Restore manifest.json from a backup or fetch into a separate workspace."
        data = workspace_json(self.manifest_path, dict, repair=repair)
        if (not isinstance(data.get("stages"), dict)
                or any(not isinstance(v, dict) for v in data["stages"].values())
                or any(not isinstance(data.get(k, {}), dict) for k in ("identity", "artifacts"))):
            raise GateFailedError(f"Invalid manifest fields in {self.manifest_path}.",
                                  code="INVALID_MANIFEST", suggested_action=repair)
        return data

    def _write_manifest(self, data: dict[str, Any]) -> None:
        data["updated_at"] = utc_now_iso()
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def update_identity(self, meta: MediaMeta) -> None:
        m = self.read_manifest()
        m["identity"] = {
            "platform": meta.platform,
            "source_id": meta.source_id,
            "title": meta.title,
            "author": meta.author,
            "url": meta.url,
            "duration_sec": meta.duration_sec,
        }
        self._write_manifest(m)

    def set_config_field(self, key: str, value: Any) -> None:
        m = self.read_manifest()
        m[key] = value
        self._write_manifest(m)

    def record_stage(
        self,
        stage: str,
        status: str,
        *,
        artifact_path: Path | None = None,
        artifact_key: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        m = self.read_manifest()
        entry: dict[str, Any] = {
            "status": status,
            "updated_at": utc_now_iso(),
        }
        if artifact_path is not None:
            resolved = artifact_path.resolve()
            exists = resolved.exists() and resolved.is_file()
            entry["path"] = str(resolved)
            entry["exists"] = exists
            if exists:
                entry["bytes"] = resolved.stat().st_size
                entry["sha256"] = sha256_file(resolved)
            if artifact_key:
                m.setdefault("artifacts", {})[artifact_key] = str(resolved)
        if details:
            entry["details"] = details
        m.setdefault("stages", {})[stage] = entry
        self._write_manifest(m)
        self.logger.info(stage, f"stage={stage} status={status}", **(details or {}))
        return entry

    def verify_artifacts(self) -> dict[str, dict[str, Any]]:
        """Re-check every recorded artifact against actual disk state."""
        m = self.read_manifest()
        report: dict[str, dict[str, Any]] = {}
        for key, raw_path in (m.get("artifacts") or {}).items():
            p = Path(raw_path)
            exists = p.exists() and p.is_file()
            size = p.stat().st_size if exists else 0
            report[key] = {
                "path": str(p),
                "exists": exists,
                "non_empty": size > 0,
                "bytes": size,
            }
        return report

    # ---- Convenience typed artifact I/O ----

    @property
    def meta_path(self) -> Path:
        return self.root / "meta" / "media_meta.json"

    @property
    def comments_path(self) -> Path:
        return self.root / "meta" / "comments.json"

    @property
    def shownotes_path(self) -> Path:
        return self.root / "meta" / "shownotes.md"

    @property
    def transcript_path(self) -> Path:
        return self.root / "subtitles" / "transcript.canonical.json"

    @property
    def aux_en_sub_path(self) -> Path:
        return self.root / "subtitles" / "aux_en_sub.json"

    @property
    def draft_path(self) -> Path:
        return self.root / "output" / "draft.md"

    def save_meta(self, meta: MediaMeta) -> Path:
        self.ensure_layout()
        self.meta_path.write_text(
            json.dumps(meta.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.update_identity(meta)
        self.record_stage("meta", "done", artifact_path=self.meta_path, artifact_key="meta")
        return self.meta_path

    def load_meta(self) -> MediaMeta | None:
        if not self.meta_path.exists():
            return None
        return MediaMeta.from_dict(workspace_json(self.meta_path, dict, repair="Check media_meta.json or fetch again."))

    def save_transcript(self, doc: TranscriptDoc, *, stage: str = "subtitle") -> Path:
        self.ensure_layout()
        self.transcript_path.write_text(
            json.dumps(doc.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.record_stage(
            stage,
            "done",
            artifact_path=self.transcript_path,
            artifact_key="transcript",
            details={
                "language": doc.language,
                "origin": doc.origin,
                "provider": doc.provider,
                "segments": len(doc.segments),
                "duration_sec": round(doc.total_duration_sec, 2),
                "needs_asr_review": doc.needs_asr_review,
            },
        )
        return self.transcript_path

    def load_transcript(self) -> TranscriptDoc | None:
        if not self.transcript_path.exists():
            return None
        return TranscriptDoc.from_dict(
            workspace_json(self.transcript_path, dict, repair="Restore the transcript, fetch or transcribe again.")
        )

    def save_comments(self, comments: list[CommentItem]) -> Path:
        self.ensure_layout()
        self.comments_path.write_text(
            json.dumps([c.to_dict() for c in comments], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.record_stage(
            "comments",
            "done",
            artifact_path=self.comments_path,
            artifact_key="comments",
            details={"count": len(comments)},
        )
        return self.comments_path

    def load_comments(self) -> list[CommentItem]:
        if not self.comments_path.exists():
            return []
        raw = workspace_json(self.comments_path, list, repair="Restore comments.json or fetch again with --comments.")
        return [CommentItem.from_dict(item) for item in raw]

    def save_shownotes(self, text: str) -> Path:
        self.ensure_layout()
        cleaned = text.strip()
        self.shownotes_path.write_text(cleaned + ("\n" if cleaned else ""), encoding="utf-8")
        self.record_stage(
            "shownotes",
            "done",
            artifact_path=self.shownotes_path,
            artifact_key="shownotes",
            details={"chars": len(cleaned)},
        )
        return self.shownotes_path

    def load_shownotes(self) -> str:
        if not self.shownotes_path.is_file():
            return ""
        return self.shownotes_path.read_text(encoding="utf-8-sig", errors="replace").strip()
