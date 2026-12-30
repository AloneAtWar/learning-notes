"""Xiaoyuzhou (小宇宙) podcast source adapter via OpenCLI (`xiaoyuzhou-web` plugin).

Supports:
- Single episode URLs (`https://www.xiaoyuzhoufm.com/episode/<eid>`)
- Short share links (`https://xyzfm.link/...`) and App share text containing a URL
- Podcast pages (`https://www.xiaoyuzhoufm.com/podcast/<pid>`) with `--list-files` / `--find`
- Optional official AI transcripts via live browser cookies (sign in at
  `xiaoyuzhoufm.com`; strictly in memory with no local token file), falling
  back seamlessly to audio download + `asr-kit` when unauthenticated,
  browser bridge is disconnected, or transcript is absent
- Public top-20 hot comments without login
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..errors import ConfigOrAuthError, FallbackError, TransientError
from ..models import CommentItem, MediaMeta, TranscriptDoc
from ..subtitles.parsers import parse_opencli_bilibili_json
from ._opencli import (
    extract_json_payload,
    normalize_opencli_meta,
    parse_duration_sec,
    run_opencli_command,
    unwrap_opencli_envelope,
)
from .base import SourceAdapter

HEX24_RE = re.compile(r"^[0-9a-f]{24}$", re.IGNORECASE)
EPISODE_URL_RE = re.compile(r"xiaoyuzhoufm\.com/episodes?/([0-9a-f]{24})", re.IGNORECASE)
PODCAST_URL_RE = re.compile(r"xiaoyuzhoufm\.com/podcasts?/([0-9a-f]{24})", re.IGNORECASE)
SHORT_LINK_RE = re.compile(r"https?://(?:www\.)?xyzfm\.link/[^\s\"'<>]+", re.IGNORECASE)
ANY_XYZ_URL_RE = re.compile(
    r"https?://(?:[a-z0-9-]+\.)?(?:xiaoyuzhoufm\.com|xyzfm\.link)/[^\s\"'<>]+",
    re.IGNORECASE,
)
SCHEME_PREFIXES = ("xiaoyuzhou:", "xyz:")
AUDIO_EXTS = {".m4a", ".mp3", ".aac", ".wav", ".flac", ".ogg", ".opus", ".mp4"}
XIAOYUZHOU_PLUGIN_NAME = "xiaoyuzhou-web"
XIAOYUZHOU_PLUGIN_INSTALL_CMD = "opencli plugin install github:AloneAtWar/opencli-plugins/xiaoyuzhou-web"
PLUGIN_INSTALL_HINT = (
    f"Install the public-first plugin via `{XIAOYUZHOU_PLUGIN_INSTALL_CMD}` "
    "(sign in at xiaoyuzhoufm.com in your browser for official AI transcripts; no local token file required)."
)
UTC8 = timezone(timedelta(hours=8))


def _extract_target_ref(ref: str) -> str:
    """Extract canonical Xiaoyuzhou URL or ID from raw input (including App share text)."""
    raw = ref.strip()
    lower = raw.lower()
    for prefix in SCHEME_PREFIXES:
        if lower.startswith(prefix):
            return raw[len(prefix) :].strip()
    m_url = ANY_XYZ_URL_RE.search(raw)
    if m_url:
        return m_url.group(0).rstrip(".,);】）》」")
    return raw


def _normalize_xiaoyuzhou_date(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s or s == "-":
        return ""
    # Already YYYY-MM-DD (UTC+8 from xiaoyuzhou-web plugin)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    # ISO-8601 timestamp with timezone -> convert to UTC+8 display date
    if "T" in s:
        try:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is not None:
                return dt.astimezone(UTC8).date().isoformat()
            return dt.date().isoformat()
        except ValueError:
            pass
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", s)
    return m.group(1) if m else ""


def _int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        return int(float(str(val).replace(",", "").strip()))
    except (TypeError, ValueError):
        return None


class XiaoyuzhouAdapter(SourceAdapter):
    """Xiaoyuzhou (小宇宙) podcast adapter backed by OpenCLI (`xiaoyuzhou-web` plugin)."""

    name = "xiaoyuzhou"
    capabilities = frozenset({"meta", "subtitle", "download", "comments", "list_files"})

    @classmethod
    def can_handle(cls, ref: str) -> bool:
        s = ref.strip()
        lower = s.lower()
        if lower.startswith(SCHEME_PREFIXES):
            return True
        if EPISODE_URL_RE.search(s) or PODCAST_URL_RE.search(s) or SHORT_LINK_RE.search(s):
            return True
        return False

    @classmethod
    def extract_source_id(cls, ref: str) -> str:
        target = _extract_target_ref(ref)
        m_ep = EPISODE_URL_RE.search(target)
        if m_ep:
            return m_ep.group(1).lower()
        m_pod = PODCAST_URL_RE.search(target)
        if m_pod:
            return f"podcast_{m_pod.group(1).lower()}"
        if HEX24_RE.fullmatch(target):
            return target.lower()
        if SHORT_LINK_RE.search(target):
            digest = hashlib.sha1(target.encode("utf-8")).hexdigest()[:10]
            return f"short_{digest}"
        raise ConfigOrAuthError(
            f"Cannot extract Xiaoyuzhou episode or podcast ID from: {ref}",
            code="INVALID_XIAOYUZHOU_REF",
            suggested_action=(
                "Pass a Xiaoyuzhou episode URL (`https://www.xiaoyuzhoufm.com/episode/<eid>`), "
                "a `xyzfm.link` short link, or a podcast URL with `--list-files`."
            ),
        )

    def _run_opencli(self, args: list[str], *, timeout_sec: float = 120.0) -> str:
        return run_opencli_command(self.config, args, timeout_sec=timeout_sec, logger=self.logger)

    def list_files(
        self,
        ref: str,
        *,
        find: str | None = None,
        refresh: bool = False,
    ) -> list[dict[str, Any]]:
        _ = refresh
        target = _extract_target_ref(ref)
        if EPISODE_URL_RE.search(target) and not PODCAST_URL_RE.search(target):
            raise ConfigOrAuthError(
                "`--list-files` expects a Xiaoyuzhou podcast URL (`xiaoyuzhoufm.com/podcast/<pid>`), not a single episode URL.",
                code="XIAOYUZHOU_LIST_NEEDS_PODCAST",
                suggested_action=f'Omit `--list-files` to fetch this episode directly: `ln_cli.py fetch "{target}" --download-on-miss`.',
            )
        limit = int(self.config.get("sources", "xiaoyuzhou", "list_limit", default=20) or 20)
        cmd = ["xiaoyuzhou", "podcast-episodes", target, "--limit", str(limit), "-f", "json"]
        if find:
            cmd.extend(["--find", find])
        try:
            out = self._run_opencli(cmd)
        except ConfigOrAuthError as exc:
            raise ConfigOrAuthError(
                str(exc),
                code=exc.code,
                suggested_action=f"{exc.suggested_action or ''} {PLUGIN_INSTALL_HINT}".strip(),
                details=exc.details,
            ) from exc
        except FallbackError:
            return []

        payload = unwrap_opencli_envelope(extract_json_payload(out))
        rows = payload if isinstance(payload, list) else []
        items: list[dict[str, Any]] = []
        for idx, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                continue
            eid = str(row.get("eid") or "").strip()
            title = str(row.get("title") or eid).strip()
            url = str(row.get("url") or (f"https://www.xiaoyuzhoufm.com/episode/{eid}" if eid else "")).strip()
            items.append(
                {
                    "index": int(row.get("index") or idx),
                    "eid": eid,
                    "name": title,
                    "title": title,
                    "url": url,
                    "duration_sec": parse_duration_sec(row.get("duration_sec")) or parse_duration_sec(row.get("duration")),
                    "duration": str(row.get("duration") or ""),
                    "plays": _int_or_none(row.get("plays")),
                    "comments": _int_or_none(row.get("comments")),
                    "likes": _int_or_none(row.get("likes")),
                    "publish_date": _normalize_xiaoyuzhou_date(row.get("publish_date") or row.get("date")),
                    "pay_type": str(row.get("pay_type") or ""),
                    "is_trial": bool(row.get("is_trial", False)),
                }
            )
        return items

    def fetch_meta(self, ref: str) -> MediaMeta:
        target = _extract_target_ref(ref)
        if PODCAST_URL_RE.search(target) and not EPISODE_URL_RE.search(target):
            raise ConfigOrAuthError(
                f"Got a Xiaoyuzhou podcast page URL instead of a single episode: {target}",
                code="XIAOYUZHOU_PODCAST_USE_LIST_FILES",
                suggested_action=f'List episodes first with `ln_cli.py fetch "{target}" --list-files`, then fetch the chosen episode URL.',
            )

        try:
            out = self._run_opencli(["xiaoyuzhou", "episode", target, "-f", "json"])
        except ConfigOrAuthError as exc:
            raise ConfigOrAuthError(
                str(exc),
                code=exc.code,
                suggested_action=f"{PLUGIN_INSTALL_HINT} ({exc.suggested_action or ''})".strip(),
                details=exc.details,
            ) from exc

        raw = normalize_opencli_meta(extract_json_payload(out))
        fallback_id = self.extract_source_id(target)
        eid = str(raw.get("eid") or fallback_id).strip().lower()
        podcast_title = str(raw.get("podcast") or "").strip()
        podcast_author = str(raw.get("podcast_author") or "").strip()
        # User preference: use podcast show title as canonical author for Obsidian folder grouping
        canonical_author = podcast_title or str(raw.get("author") or "").strip() or podcast_author

        stats: dict[str, Any] = {}
        for key in ("plays", "comments", "likes", "favorites", "podcast_subscribers", "podcast_episodes"):
            val = _int_or_none(raw.get(key))
            if val is not None:
                stats[key] = val

        shownotes_text = str(raw.get("shownotes_text") or "").strip()
        extra: dict[str, Any] = {
            "pid": str(raw.get("pid") or ""),
            "podcast_author": podcast_author,
            "podcasters": list(raw.get("podcasters") or []),
            "pay_type": str(raw.get("pay_type") or ""),
            "podcast_pay_type": str(raw.get("podcast_pay_type") or ""),
            "trial_type": raw.get("trial_type"),
            "is_trial": bool(raw.get("is_trial", False)),
            "is_paid_locked": bool(raw.get("is_paid_locked", False)),
            "is_transcript_enabled": bool(raw.get("is_transcript_enabled", False)),
            "has_video": bool(raw.get("has_video", False)),
            "audio_url": str(raw.get("audio_url") or ""),
            "podcast_url": str(raw.get("podcast_url") or ""),
            "plugin_provider": str(raw.get("plugin_provider") or "opencli-builtin"),
            "has_shownotes": bool(shownotes_text),
            "shownotes_chars": len(shownotes_text),
        }
        if shownotes_text:
            # Extracted into `meta/shownotes.md` by `_cmd_fetch` before saving `media_meta.json`
            extra["_shownotes_text"] = shownotes_text

        duration_sec = (
            parse_duration_sec(raw.get("duration_sec"))
            or parse_duration_sec(raw.get("duration"))
        )
        publish_date = _normalize_xiaoyuzhou_date(
            raw.get("publish_date") or raw.get("date") or raw.get("pub_date_iso")
        )
        canonical_url = str(raw.get("url") or f"https://www.xiaoyuzhoufm.com/episode/{eid}").strip()

        return MediaMeta(
            source_id=eid,
            platform=self.name,
            title=str(raw.get("title") or "").strip() or eid,
            author=canonical_author,
            channel=podcast_title or canonical_author,
            url=canonical_url,
            duration_sec=duration_sec,
            publish_date=publish_date,
            series=podcast_title,
            episode="",
            source_type="audio",
            stats=stats,
            capabilities=sorted(self.capabilities),
            extra=extra,
        )

    def fetch_subtitle(
        self,
        ref: str,
        *,
        lang: str = "zh-CN",
        out_dir: Path | None = None,
    ) -> tuple[TranscriptDoc, Path | None]:
        if not bool(self.config.get("sources", "xiaoyuzhou", "use_official_transcript", default=True)):
            raise FallbackError(
                "Xiaoyuzhou official transcript lookup is disabled by config (`sources.xiaoyuzhou.use_official_transcript=false`).",
                code="XIAOYUZHOU_TRANSCRIPT_DISABLED",
            )

        target = _extract_target_ref(ref)
        try:
            out = self._run_opencli(
                ["xiaoyuzhou", "transcript", target, "--mode", "raw", "-f", "json"]
            )
        except ConfigOrAuthError as exc:
            # Missing browser session or disconnected bridge should never block public audio download + ASR fallback
            if exc.code == "OPENCLI_BRIDGE_DISCONNECTED":
                raise FallbackError(
                    f"Xiaoyuzhou official transcript requires an active browser bridge ({exc}); falling back to audio download + ASR.",
                    code="XIAOYUZHOU_TRANSCRIPT_BRIDGE_DISCONNECTED",
                    suggested_action=(
                        "Open your desktop browser signed in to xiaoyuzhoufm.com with the opencli extension active, "
                        "or use `--download-on-miss` for ASR."
                    ),
                ) from exc
            raise FallbackError(
                f"Xiaoyuzhou official transcript requires browser login ({exc}); falling back to audio download + ASR.",
                code="XIAOYUZHOU_TRANSCRIPT_AUTH_REQUIRED",
                suggested_action="Sign in to xiaoyuzhoufm.com in your desktop browser to enable official AI transcripts, or use `--download-on-miss` for ASR.",
            ) from exc
        except TransientError as exc:
            raise FallbackError(
                f"Xiaoyuzhou transcript fetch failed via opencli: {exc}",
                code=exc.code or "XIAOYUZHOU_SUBTITLE_FAILED",
                suggested_action="Retry with `--download-on-miss` so audio download + ASR can handle transcription.",
            ) from exc

        payload = unwrap_opencli_envelope(extract_json_payload(out))
        raw_path: Path | None = None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            raw_path = out_dir / f"raw-{self.name}-{lang}.json"
            raw_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        doc = parse_opencli_bilibili_json(
            payload,
            language=lang,
            provider="xiaoyuzhou-opencli",
        )
        # Official Xiaoyuzhou transcripts are platform AI-generated; mark for terminology review
        if doc.segments and doc.origin != "ai_sub":
            track_type = str(doc.track_meta.get("track_type") or "").strip().lower()
            vendor = str(doc.track_meta.get("vendor") or "").strip()
            if track_type == "ai" or "自动生成" in vendor or doc.provider == "xiaoyuzhou-opencli":
                doc.origin = "ai_sub"
                doc.needs_asr_review = True
        if not doc.segments:
            raise FallbackError(
                f"Xiaoyuzhou transcript payload for {target} contained 0 segments.",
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
        _ = (quality, file_selection)
        target = _extract_target_ref(ref)
        out_dir.mkdir(parents=True, exist_ok=True)
        if dry_run:
            return []

        timeout_sec = int(self.config.get("sources", "xiaoyuzhou", "download_timeout", default=1800) or 1800)
        allow_trial = bool(self.config.get("sources", "xiaoyuzhou", "allow_trial", default=False))
        cmd = [
            "xiaoyuzhou",
            "download",
            target,
            "--output",
            str(out_dir),
            "--timeout",
            str(timeout_sec),
            "-f",
            "json",
        ]
        if allow_trial:
            cmd.append("--allow-trial")

        try:
            out = self._run_opencli(cmd, timeout_sec=float(timeout_sec) + 30.0)
        except ConfigOrAuthError as exc:
            raise ConfigOrAuthError(
                str(exc),
                code=exc.code,
                suggested_action=f"{exc.suggested_action or ''} {PLUGIN_INSTALL_HINT}".strip(),
                details=exc.details,
            ) from exc

        reported_file: Path | None = None
        try:
            payload = normalize_opencli_meta(extract_json_payload(out))
            raw_file = str(payload.get("file") or "").strip()
            if raw_file and raw_file != "-":
                cand = Path(raw_file)
                if cand.is_file():
                    reported_file = cand
        except TransientError:
            pass

        if reported_file is not None:
            return [reported_file]

        found = sorted(
            p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        if not found:
            raise FallbackError(
                f"opencli xiaoyuzhou download reported success but no audio file was found under {out_dir}",
                code="DOWNLOAD_FILE_MISSING",
                suggested_action="Verify episode accessibility and retry `fetch --download-on-miss`.",
            )
        return found

    def fetch_comments(self, ref: str, *, limit: int = 50) -> list[CommentItem]:
        target = _extract_target_ref(ref)
        try:
            out = self._run_opencli(
                ["xiaoyuzhou", "comments", target, "--limit", str(limit), "-f", "json"]
            )
        except (FallbackError, TransientError, ConfigOrAuthError) as exc:
            if self.logger:
                self.logger.warn("comments", f"Xiaoyuzhou comments unavailable for {target}: {exc}")
            return []

        payload = unwrap_opencli_envelope(extract_json_payload(out))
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
            text = str(item.get("text", item.get("content", ""))).strip()
            if not text:
                continue
            c = CommentItem.from_dict(item)
            if not c.rank:
                c.rank = idx
            if not c.rpid:
                c.rpid = f"xyz-{idx}"
            comments.append(c)
        return comments
