"""YouTube source adapter (opencli transcript/meta/comments + yt-dlp download)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..errors import ConfigOrAuthError, FallbackError, TransientError
from ..models import CommentItem, MediaMeta, TranscriptDoc
from ..retry import RetryPolicy, run_with_retry
from ..shell import resolve_opencli_invocation, run_cmd
from ..subtitles.parsers import parse_auto_subtitle, parse_opencli_bilibili_json
from .base import SourceAdapter
from .bilibili import (
    _check_opencli_errors,
    _extract_json_payload,
    _parse_duration_sec,
    _unwrap_opencli_envelope,
)

YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T")
COUNT_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*([KkMmBb万亿])?$")
OPENCLI_INSTALL_CMD = "npm i -g @jackwener/opencli"
YOUTUBE_PANEL_PLUGIN_NAME = "youtube-panel"
YOUTUBE_PANEL_INSTALL_CMD = "opencli plugin install github:AloneAtWar/opencli-plugins/youtube-panel"


def _parse_human_count(val: Any) -> int:
    """Parse counts such as 1668, '1,668', '1.2K', '1.5万', or '' into an int."""
    if isinstance(val, bool):
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val or "").strip().replace(",", "").replace(" ", "")
    if not s:
        return 0
    m = COUNT_RE.match(s)
    if not m:
        digits = re.sub(r"[^\d]", "", s)
        return int(digits) if digits else 0
    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    mult = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000, "万": 10_000, "亿": 100_000_000}.get(unit, 1)
    return int(round(num * mult))


def _normalize_youtube_meta(payload: Any, vid: str) -> dict[str, Any]:
    """Normalize OpenCLI v2 `{"ok": true, "data": [{"field", "value"}]}` or flat dicts."""
    unwrapped = _unwrap_opencli_envelope(payload)
    if isinstance(unwrapped, list):
        if unwrapped and all(isinstance(item, dict) and "field" in item and "value" in item for item in unwrapped):
            return {str(item["field"]): item["value"] for item in unwrapped}
        if unwrapped and isinstance(unwrapped[0], dict):
            return dict(unwrapped[0])
        return {"title": vid}
    if isinstance(unwrapped, dict):
        return dict(unwrapped)
    return {"title": vid}


def _normalize_publish_date(raw: Any) -> str:
    s = str(raw or "").strip()
    m = ISO_DATE_PREFIX_RE.match(s)
    return m.group(1) if m else s


class YouTubeAdapter(SourceAdapter):
    """YouTube video adapter via opencli and yt-dlp."""

    name = "youtube"
    capabilities = frozenset({"meta", "subtitle", "download", "comments"})

    @classmethod
    def can_handle(cls, ref: str) -> bool:
        s = ref.strip().lower()
        return "youtube.com/" in s or "youtu.be/" in s

    @classmethod
    def extract_source_id(cls, ref: str) -> str:
        parsed = urlparse(ref.strip())
        host = parsed.netloc.lower()
        if "youtu.be" in host:
            vid = parsed.path.lstrip("/").split("/")[0]
            if vid:
                return vid
        if "youtube.com" in host:
            qs = parse_qs(parsed.query)
            if "v" in qs and qs["v"]:
                return qs["v"][0]
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live"):
                return parts[1]
        if YT_ID_RE.match(ref.strip()):
            return ref.strip()
        raise ConfigOrAuthError(
            f"Cannot extract YouTube video ID from: {ref}",
            code="INVALID_YOUTUBE_REF",
            suggested_action="Pass a standard YouTube URL (e.g. `https://www.youtube.com/watch?v=...` or `https://youtu.be/...`).",
        )

    def _run_opencli(self, args: list[str], *, timeout_sec: float = 120.0) -> str:
        prefer_win = bool(self.config.get("sources", "opencli", "prefer_windows_in_wsl", default=True))
        win_cwd = self.config.get("sources", "opencli", "windows_workdir")
        retry_policy = RetryPolicy.from_dict(self.config.get("retry"))

        def _invoke() -> str:
            argv, cwd = resolve_opencli_invocation(
                args, prefer_windows_in_wsl=prefer_win, windows_workdir=win_cwd
            )
            res = run_cmd(argv, cwd=cwd, timeout_sec=timeout_sec)
            _check_opencli_errors(res.stdout, res.stderr, res.returncode)
            return res.stdout

        return run_with_retry(
            _invoke,
            policy=retry_policy,
            operation=f"opencli {' '.join(args[:3])}",
            logger=self.logger,
        )

    def fetch_meta(self, ref: str) -> MediaMeta:
        vid = self.extract_source_id(ref)
        url = f"https://www.youtube.com/watch?v={vid}"
        out = self._run_opencli(["youtube", "video", url, "-f", "json"])
        payload = _extract_json_payload(out)
        raw = _normalize_youtube_meta(payload, vid)
        channel = str(raw.get("channel") or raw.get("author") or raw.get("uploader") or "")
        stats: dict[str, Any] = {}
        for k in ("views", "likes"):
            if k in raw and str(raw[k]).strip() != "":
                stats[k] = _parse_human_count(raw[k])
        if raw.get("subscribers"):
            stats["subscribers"] = str(raw["subscribers"])
        return MediaMeta(
            source_id=vid,
            platform=self.name,
            title=str(raw.get("title") or vid),
            author=channel,
            channel=channel,
            url=url,
            duration_sec=_parse_duration_sec(raw.get("duration")),
            publish_date=_normalize_publish_date(raw.get("publishDate") or raw.get("uploadDate")),
            source_type="video",
            stats=stats,
            capabilities=sorted(self.capabilities),
            extra={"raw_meta": raw},
        )

    def fetch_subtitle(
        self,
        ref: str,
        *,
        lang: str = "zh",
        out_dir: Path | None = None,
    ) -> tuple[TranscriptDoc, Path | None]:
        vid = self.extract_source_id(ref)
        url = f"https://www.youtube.com/watch?v={vid}"
        try:
            out = self._run_opencli(
                ["youtube", "transcript", url, "--lang", lang, "--mode", "raw", "-f", "json"]
            )
        except ConfigOrAuthError as exc:
            if exc.code == "OPENCLI_BRIDGE_DISCONNECTED":
                raise ConfigOrAuthError(
                    str(exc),
                    code=exc.code,
                    suggested_action=(
                        f"Install `{YOUTUBE_PANEL_PLUGIN_NAME}` (`{YOUTUBE_PANEL_INSTALL_CMD}`) for browserless "
                        "YouTube transcript extraction, or open your browser with the opencli extension active and retry."
                    ),
                ) from exc
            raise
        except TransientError as exc:
            raise FallbackError(
                f"YouTube transcript fetch failed via opencli: {exc}",
                code=exc.code or "YOUTUBE_SUBTITLE_FAILED",
                suggested_action=(
                    f"Install the `{YOUTUBE_PANEL_PLUGIN_NAME}` plugin (`{YOUTUBE_PANEL_INSTALL_CMD}`) to bypass "
                    "official `/api/timedtext` HTTP 429 & browser requirements, or retry with `--download-on-miss` "
                    "so yt-dlp + ASR can handle transcription."
                ),
            ) from exc

        raw_path: Path | None = None
        try:
            payload = _unwrap_opencli_envelope(_extract_json_payload(out))
        except TransientError:
            # Compatibility fallback for plain-text/SRT custom adapters
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                raw_path = out_dir / f"raw-youtube-{lang}.txt"
                raw_path.write_text(out, encoding="utf-8")
            doc = parse_auto_subtitle(out, suffix=".txt", language=lang, provider="youtube-opencli")
            if not doc.segments:
                raise FallbackError(f"YouTube transcript for {vid} was empty.", code="SUBTITLE_EMPTY")
            return doc, raw_path

        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            raw_path = out_dir / f"raw-youtube-{lang}.json"
            raw_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        doc = parse_opencli_bilibili_json(
            payload,
            language=lang,
            provider="youtube-opencli",
        )
        if not doc.segments:
            raise FallbackError(f"YouTube transcript for {vid} was empty.", code="SUBTITLE_EMPTY")
        return doc, raw_path

    def fetch_comments(self, ref: str, *, limit: int = 50) -> list[CommentItem]:
        vid = self.extract_source_id(ref)
        url = f"https://www.youtube.com/watch?v={vid}"
        try:
            out = self._run_opencli(
                ["youtube", "comments", url, "--limit", str(limit), "-f", "json"]
            )
        except (FallbackError, TransientError) as exc:
            if self.logger:
                self.logger.warn("comments", f"YouTube comments unavailable for {vid}: {exc}")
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
            text = str(item.get("text", item.get("content", ""))).strip()
            if not text:
                continue
            rpid = str(item.get("rpid") or item.get("id") or f"yt-{vid}-{idx}")
            comments.append(
                CommentItem(
                    rpid=rpid,
                    author=str(item.get("author", "")).strip().lstrip("@"),
                    text=text,
                    likes=_parse_human_count(item.get("likes", 0)),
                    replies=_parse_human_count(item.get("replies", 0)),
                    created_at=str(item.get("created_at", item.get("time", ""))),
                    rank=int(item.get("rank") or idx),
                )
            )
        return comments

    def download_media(
        self,
        ref: str,
        out_dir: Path,
        *,
        quality: str | None = None,
        file_selection: str | None = None,
        dry_run: bool = False,
    ) -> list[Path]:
        vid = self.extract_source_id(ref)
        url = f"https://www.youtube.com/watch?v={vid}"
        if dry_run:
            return []
        yt_dlp = shutil.which("yt-dlp")
        if not yt_dlp:
            raise ConfigOrAuthError(
                "yt-dlp is required to download YouTube media.",
                code="YTDLP_MISSING",
                suggested_action="Install yt-dlp (`pip install yt-dlp` or package manager).",
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        fmt = quality or "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
        cmd = [yt_dlp]

        js_runtime = str(self.config.get("sources", "youtube", "js_runtime", default="auto") or "").strip()
        if js_runtime == "auto":
            if shutil.which("node"):
                cmd.extend(["--js-runtimes", "node"])
        elif js_runtime and js_runtime.lower() != "none":
            cmd.extend(["--js-runtimes", js_runtime])

        cookies_file = str(self.config.get("sources", "youtube", "cookies_file", default="") or "").strip()
        cookies_browser = str(
            self.config.get("sources", "youtube", "cookies_from_browser", default="") or ""
        ).strip()
        if cookies_file:
            cmd.extend(["--cookies", str(Path(cookies_file).expanduser())])
        elif cookies_browser:
            cmd.extend(["--cookies-from-browser", cookies_browser])

        cmd.extend(["-f", fmt, url, "-o", str(out_dir / "%(title)s.%(ext)s")])
        res = run_cmd(cmd, timeout_sec=1800.0)
        if res.returncode != 0:
            raise TransientError(
                f"yt-dlp failed: {res.stderr.strip()[:200]}",
                code="YTDLP_FAILED",
                suggested_action="Check network/yt-dlp status (`ln_cli.py doctor`); for YouTube bot checks, configure `sources.youtube.cookies_file` or `cookies_from_browser`.",
            )
        exts = {".mp4", ".mkv", ".webm", ".m4a", ".mp3"}
        found = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        if not found:
            raise FallbackError(
                f"No downloaded file found in {out_dir}",
                code="DOWNLOAD_FILE_MISSING",
                suggested_action="Retry `fetch --download-on-miss` with `--quality` adjusted, or pass a locally downloaded file.",
            )
        return found
