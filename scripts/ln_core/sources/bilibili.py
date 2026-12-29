"""Bilibili source adapter (opencli primary, yt-dlp 412 circuit-breaker aware)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..errors import ConfigOrAuthError, FallbackError, TransientError
from ..models import CommentItem, MediaMeta, TranscriptDoc
from ..retry import RetryPolicy, run_with_retry
from ..shell import resolve_opencli_invocation, run_cmd
from ..subtitles.parsers import parse_opencli_bilibili_json
from .base import SourceAdapter

BV_RE = re.compile(r"\b(BV[0-9A-Za-z]{8,14})\b")


def _extract_json_payload(stdout: str) -> Any:
    """Parse JSON safely from stdout, skipping any leading non-JSON banner lines."""
    text = stdout.strip()
    if not text:
        raise TransientError(
            "opencli returned empty output",
            code="OPENCLI_EMPTY",
            suggested_action="Retry the fetch or run `ln_cli.py doctor` to verify opencli and its browser bridge.",
        )
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Find the first '[' or '{' and attempt strict JSONDecoder parsing
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(text):
            if ch in "[{":
                try:
                    obj, _ = decoder.raw_decode(text[idx:])
                    return obj
                except json.JSONDecodeError:
                    continue
        raise TransientError(
            f"Failed to decode JSON from opencli output: {text[:160]}",
            code="OPENCLI_BAD_JSON",
            suggested_action="Run `ln_cli.py doctor` to verify opencli version/bridge status, then retry.",
        )


def _unwrap_opencli_envelope(payload: Any) -> Any:
    """Unwrap OpenCLI v2 ``{"ok": true, "data": ...}`` envelopes transparently."""
    if isinstance(payload, dict) and payload.get("ok") is True and "data" in payload:
        return payload["data"]
    return payload


def _check_opencli_errors(stdout: str, stderr: str, returncode: int) -> None:
    combined = f"{stdout}\n{stderr}"
    if returncode == 69 or "BROWSER_CONNECT" in combined or "Failed to start opencli daemon" in combined:
        raise ConfigOrAuthError(
            "opencli browser bridge is not connected.",
            code="OPENCLI_BRIDGE_DISCONNECTED",
            suggested_action="Open your desktop browser with the opencli extension active and retry.",
        )
    if returncode == 77 or "AUTH_REQUIRED" in combined:
        raise ConfigOrAuthError(
            "opencli reported AUTH_REQUIRED (login needed in browser).",
            code="OPENCLI_AUTH_REQUIRED",
            suggested_action="Sign in to the target site in your desktop browser and retry.",
        )
    if (
        returncode == 66
        or "EMPTY_RESULT" in combined
        or "没有发现外挂或智能字幕" in combined
        or "no data" in combined.lower()
        or "no transcript available" in combined.lower()
    ):
        raise FallbackError(
            "opencli returned EMPTY_RESULT (no data available for this endpoint).",
            code="OPENCLI_EMPTY_RESULT",
            suggested_action="Verify the URL/ID is accessible in your browser, or use `--download-on-miss` to fall back to ASR when subtitles are absent.",
        )
    if returncode != 0:
        if "412" in combined:
            raise FallbackError(
                "Bilibili anti-bot HTTP 412 triggered; do not retry same path.",
                code="BILIBILI_HTTP_412",
                suggested_action="Open Bilibili in your desktop browser to refresh the session, or pass a local media/subtitle file instead.",
            )
        raise TransientError(
            f"opencli exited with code {returncode}: {(stderr or stdout).strip()[:200]}",
            code="OPENCLI_FAILED",
            suggested_action="Run `ln_cli.py doctor` to inspect opencli and browser connection, then retry.",
        )


def _parse_duration_sec(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    m = re.match(r"^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?$", s)
    if m and any(m.groups()):
        h, mi, se = (int(x or 0) for x in m.groups())
        return float(h * 3600 + mi * 60 + se)
    parts = s.split(":")
    if len(parts) in (2, 3) and all(p.isdigit() for p in parts):
        nums = [int(p) for p in parts]
        if len(nums) == 2:
            return float(nums[0] * 60 + nums[1])
        return float(nums[0] * 3600 + nums[1] * 60 + nums[2])
    return None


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
