"""Bilibili source adapter (opencli primary, yt-dlp 412 circuit-breaker aware)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..errors import ConfigOrAuthError, FallbackError
from ..models import CommentItem, MediaMeta, TranscriptDoc
from ..subtitles.parsers import parse_opencli_bilibili_json
from ._opencli import (
    check_opencli_errors as _check_opencli_errors,
    extract_json_payload as _extract_json_payload,
    parse_duration_sec as _parse_duration_sec,
    run_opencli_command,
    unwrap_opencli_envelope as _unwrap_opencli_envelope,
)
from .base import SourceAdapter

BV_RE = re.compile(r"\b(BV[0-9A-Za-z]{8,14})\b")


class BilibiliAdapter(SourceAdapter):
    """Bilibili video adapter via opencli (with WSL -> Windows bridge & retry)."""

    name = "bilibili"
    capabilities = frozenset({"meta", "subtitle", "download", "comments"})

    @classmethod
    def can_handle(cls, ref: str) -> bool:
        s = ref.strip()
        return bool(
            "bilibili.com" in s.lower()
            or "b23.tv" in s.lower()
            or re.fullmatch(r"BV[0-9A-Za-z]{8,14}", s)
        )

    @classmethod
    def extract_source_id(cls, ref: str) -> str:
        m = BV_RE.search(ref)
        if not m:
            raise ConfigOrAuthError(
                f"Cannot extract BV id from reference: {ref}",
                code="INVALID_BILIBILI_REF",
                suggested_action="Pass a Bilibili URL containing a BV id (e.g. `https://www.bilibili.com/video/BV1...`) or a bare `BV...` id.",
            )
        return m.group(1)

    def _run_opencli(self, args: list[str], *, timeout_sec: float = 120.0) -> str:
        return run_opencli_command(self.config, args, timeout_sec=timeout_sec, logger=self.logger)

    def fetch_meta(self, ref: str) -> MediaMeta:
        bv = self.extract_source_id(ref)
        out = self._run_opencli(["bilibili", "video", bv, "-f", "json"])
        raw = _unwrap_opencli_envelope(_extract_json_payload(out))
        if isinstance(raw, list) and raw:
            raw = raw[0]
        if not isinstance(raw, dict):
            raw = {"title": bv}
        author = str(raw.get("author") or raw.get("owner") or raw.get("up") or "")
        stats = {
            k: raw[k]
            for k in ("views", "play", "likes", "like", "coins", "coin", "favorites", "favorite", "shares", "share", "danmaku", "comments", "reply")
            if k in raw
        }
        return MediaMeta(
            source_id=bv,
            platform=self.name,
            title=str(raw.get("title") or bv),
            author=author,
            channel=author,
            url=f"https://www.bilibili.com/video/{bv}",
            duration_sec=_parse_duration_sec(raw.get("duration")),
            publish_date=str(raw.get("publishDate") or raw.get("pubdate") or raw.get("date") or ""),
            source_type="video",
            stats=stats,
            capabilities=sorted(self.capabilities),
            extra={"raw_meta": raw},
        )

    def fetch_subtitle(
        self,
        ref: str,
        *,
        lang: str = "zh-CN",
        out_dir: Path | None = None,
    ) -> tuple[TranscriptDoc, Path | None]:
        bv = self.extract_source_id(ref)
        out = self._run_opencli(["bilibili", "subtitle", bv, "-f", "json", "--lang", lang])
        payload = _unwrap_opencli_envelope(_extract_json_payload(out))
        raw_path: Path | None = None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            raw_path = out_dir / f"raw-{self.name}-{lang}.json"
            raw_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        doc = parse_opencli_bilibili_json(
            payload,
            language=lang,
            provider="bilibili-opencli",
        )
        if not doc.segments:
            raise FallbackError(
                f"Bilibili subtitle payload for {bv} contained 0 segments.",
                code="SUBTITLE_EMPTY",
            )
        return doc, raw_path

    def download_media(
        self,
        ref: str,
        out_dir: Path,
        *,
        quality: str | None = None,
        file_selection: str | None = None,
        dry_run: bool = False,
    ) -> list[Path]:
        bv = self.extract_source_id(ref)
        q = quality or str(self.config.get("sources", "bilibili", "default_quality", default="480p"))
        out_dir.mkdir(parents=True, exist_ok=True)
        if dry_run:
            return []
        self._run_opencli(
            ["bilibili", "download", bv, "--output", str(out_dir), "--quality", q],
            timeout_sec=1800.0,
        )
        # opencli may put files directly under out_dir or under out_dir/<BV>/
        exts = {".mp4", ".flv", ".mkv", ".webm", ".m4a", ".mp3"}
        found = sorted(
            p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts
        )
        if not found:
            raise FallbackError(
                f"opencli download reported success but no media file found under {out_dir}",
                code="DOWNLOAD_FILE_MISSING",
                suggested_action="Check browser login / video availability and retry `fetch --download`, or provide a local media file.",
            )
        return found

    def fetch_comments(self, ref: str, *, limit: int = 50) -> list[CommentItem]:
        bv = self.extract_source_id(ref)
        try:
            out = self._run_opencli(
                ["bilibili", "comments", bv, "--limit", str(limit), "-f", "json"]
            )
        except FallbackError:
            return []
        payload = _unwrap_opencli_envelope(_extract_json_payload(out))
        if isinstance(payload, dict):
            items = payload.get("comments") or payload.get("items") or payload.get("data") or []
        elif isinstance(payload, list):
            items = payload
        else:
            items = []
        comments: list[CommentItem] = []
        for idx, item in enumerate(items, 1):
            if not isinstance(item, dict):
                continue
            c = CommentItem.from_dict(item)
            if not c.rank:
                c.rank = idx
            if not c.rpid:
                c.rpid = str(idx)
            comments.append(c)
        return comments
