"""Unified subtitle parsers normalizing all platform/ASR formats into TranscriptDoc.

Handles every real-world format quirk:
- opencli bilibili JSON where from/to are strings like "0.08s"
- SRT mixing MM:SS.mm (<1h) and HH:MM:SS.mm (>=1h) in one file
- standard SRT (HH:MM:SS,mmm) and WebVTT (HH:MM:SS.mmm)
- opencli plain output ("0 00:00:01,000 --> 00:00:03,500 text")
- chunked transcripts: "[id start–end] text" AND single-timestamp "[MM:SS] text"
- plain text fallback
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..models import TranscriptDoc, TranscriptSegment

TEXT_KEYS = ("content", "text", "body", "subtitle", "sentence", "line", "transcript")

# Supports HH:MM:SS,mmm | HH:MM:SS.mm | MM:SS.mm | MM:SS
TS_RE = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?$")
SRT_ARROW_RE = re.compile(
    r"^((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)\s*-->\s*((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)"
)
PLAIN_OPENCLI_RE = re.compile(
    r"^\d+\s+((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)\s*-->\s*((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)\s+(.+)$"
)
CHUNK_RANGE_RE = re.compile(
    r"^\[(\d+)\s+((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)[–-]((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)\]\s*(.+)$"
)
CHUNK_SINGLE_TS_RE = re.compile(r"^\[((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)\]\s+(.+)$")


def parse_timestamp_sec(raw: Any) -> float:
    """Parse float/int, '"0.08s"', 'MM:SS.mm', 'HH:MM:SS,mmm', or 'MM:SS' to seconds."""
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if s.endswith("s"):
        try:
            return float(s[:-1].strip())
        except ValueError:
            pass
    try:
        return float(s)
    except ValueError:
        pass
    m = TS_RE.match(s)
    if not m:
        raise ValueError(f"Unrecognized timestamp: {raw!r}")
    h_str, m_str, s_str, frac = m.groups()
    hours = int(h_str) if h_str is not None else 0
    mins = int(m_str)
    secs = int(s_str)
    frac_val = float(f"0.{frac}") if frac else 0.0
    return round(hours * 3600 + mins * 60 + secs + frac_val, 3)


def parse_opencli_bilibili_json(
    payload: Any,
    *,
    language: str = "zh-CN",
    provider: str = "bilibili-opencli",
) -> TranscriptDoc:
    """Normalize opencli bilibili subtitle JSON (handles `"0.08s"` string timestamps)."""
    items: list[dict[str, Any]] = []
    track_meta: dict[str, Any] = {}
    if isinstance(payload, list):
        items = [x for x in payload if isinstance(x, dict)]
    elif isinstance(payload, dict):
        track_meta = {k: v for k, v in payload.items() if not isinstance(v, list)}
        for key in ("body", "subtitles", "segments", "items", "data"):
            val = payload.get(key)
            if isinstance(val, list):
                items = [x for x in val if isinstance(x, dict)]
                break
    segments: list[TranscriptSegment] = []
    for idx, item in enumerate(items, 1):
        for key in ("language", "lan", "lang", "track_type", "ai_type", "vendor"):
            if item.get(key) not in (None, "") and track_meta.get(key) in (None, ""):
                track_meta[key] = item[key]
        text = ""
        for k in TEXT_KEYS:
            if isinstance(item.get(k), str) and item[k].strip():
                text = item[k].strip()
                break
        if not text:
            continue
        if "startMs" in item and item.get("startMs") not in (None, ""):
            start = round(float(item["startMs"]) / 1000.0, 3)
        else:
            start = parse_timestamp_sec(item.get("from", item.get("start", item.get("start_sec", 0))))
        if "endMs" in item and item.get("endMs") not in (None, ""):
            end = round(float(item["endMs"]) / 1000.0, 3)
        else:
            end = parse_timestamp_sec(item.get("to", item.get("end", item.get("end_sec", start))))
        raw_speaker = item.get("speaker")
        speaker = str(raw_speaker).strip() if isinstance(raw_speaker, str) and raw_speaker.strip() else None
        segments.append(TranscriptSegment(id=idx, start_sec=start, end_sec=end, text=text, speaker=speaker))

    # Backfill end_sec for startMs-only tracks (e.g. raw Xiaoyuzhou transcript arrays)
    if segments and all(s.end_sec == s.start_sec for s in segments) and any(s.start_sec > 0 for s in segments):
        for i in range(len(segments) - 1):
            if segments[i + 1].start_sec >= segments[i].start_sec:
                segments[i].end_sec = segments[i + 1].start_sec

    lang_hint = str(track_meta.get("lan") or track_meta.get("lang") or track_meta.get("language") or language).strip()
    ai_type = str(track_meta.get("ai_type") or "").strip().lower()
    is_ai = (
        str(track_meta.get("track_type") or "").strip().lower() == "ai"
        or "ai" in re.split(r"[-_]", lang_hint.lower())
        or ai_type not in ("", "0", "false", "none")
    )
    return TranscriptDoc(
        language=lang_hint,
        origin="ai_sub" if is_ai else "human_sub",
        provider=provider,
        segments=segments,
        needs_asr_review=is_ai,
        track_meta=track_meta,
    )


def parse_srt_or_vtt(
    text: str,
    *,
    language: str = "unknown",
    origin: str = "human_sub",
    provider: str = "srt-parser",
    needs_asr_review: bool = False,
) -> TranscriptDoc:
    """Parse standard SRT, WebVTT, or mixed MM:SS.mm / HH:MM:SS.mm SRT."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    segments: list[TranscriptSegment] = []
    idx = 0
    n = len(lines)
    seg_id = 0
    while idx < n:
        line = lines[idx].strip()
        if not line or line.upper().startswith("WEBVTT") or line.startswith("NOTE"):
            idx += 1
            continue
        # Optional numeric index line
        if line.isdigit() and idx + 1 < n and SRT_ARROW_RE.match(lines[idx + 1].strip()):
            idx += 1
            line = lines[idx].strip()
        m = SRT_ARROW_RE.match(line)
        if m:
            start = parse_timestamp_sec(m.group(1))
            end = parse_timestamp_sec(m.group(2))
            idx += 1
            body_lines: list[str] = []
            while idx < n and lines[idx].strip():
                clean = re.sub(r"<[^>]+>", "", lines[idx].strip())
                if clean:
                    body_lines.append(clean)
                idx += 1
            body = " ".join(body_lines).strip()
            if body:
                seg_id += 1
                segments.append(TranscriptSegment(id=seg_id, start_sec=start, end_sec=end, text=body))
        else:
            idx += 1
    return TranscriptDoc(
        language=language,
        origin=origin,
        provider=provider,
        segments=segments,
        needs_asr_review=needs_asr_review,
    )


def parse_chunk_source_lines(text: str) -> list[TranscriptSegment]:
    """Parse chunked source files supporting both `[id start–end] text` and `[MM:SS] text`."""
    segments: list[TranscriptSegment] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m_range = CHUNK_RANGE_RE.match(line)
        if m_range:
            segments.append(
                TranscriptSegment(
                    id=int(m_range.group(1)),
                    start_sec=parse_timestamp_sec(m_range.group(2)),
                    end_sec=parse_timestamp_sec(m_range.group(3)),
                    text=m_range.group(4).strip(),
                )
            )
            continue
        m_single = CHUNK_SINGLE_TS_RE.match(line)
        if m_single:
            t = parse_timestamp_sec(m_single.group(1))
            segments.append(
                TranscriptSegment(
                    id=len(segments) + 1,
                    start_sec=t,
                    end_sec=t,
                    text=m_single.group(2).strip(),
                )
            )
            continue
        m_plain = PLAIN_OPENCLI_RE.match(line)
        if m_plain:
            segments.append(
                TranscriptSegment(
                    id=len(segments) + 1,
                    start_sec=parse_timestamp_sec(m_plain.group(1)),
                    end_sec=parse_timestamp_sec(m_plain.group(2)),
                    text=m_plain.group(3).strip(),
                )
            )
    return segments


def parse_auto_subtitle(
    text: str,
    *,
    suffix: str = ".txt",
    language: str = "unknown",
    origin: str = "human_sub",
    provider: str = "auto-parser",
    needs_asr_review: bool = False,
) -> TranscriptDoc:
    """Auto-detect format (canonical JSON, opencli JSON, SRT/VTT, chunked lines, plain text)."""
    ext = suffix.lower()
    if ext == ".json":
        data = json.loads(text)
        if isinstance(data, dict) and "segments" in data and "provider" in data:
            return TranscriptDoc.from_dict(data)
        return parse_opencli_bilibili_json(data, language=language, provider=provider)

    if ext in (".srt", ".vtt") or "-->" in text:
        # Check opencli one-line format first
        plain_segs = parse_chunk_source_lines(text)
        srt_doc = parse_srt_or_vtt(
            text,
            language=language,
            origin=origin,
            provider=provider,
            needs_asr_review=needs_asr_review,
        )
        if len(srt_doc.segments) >= len(plain_segs) and srt_doc.segments:
            return srt_doc
        if plain_segs:
            return TranscriptDoc(
                language=language,
                origin=origin,
                provider=provider,
                segments=plain_segs,
                needs_asr_review=needs_asr_review,
            )

    chunk_segs = parse_chunk_source_lines(text)
    if chunk_segs:
        return TranscriptDoc(
            language=language,
            origin=origin,
            provider=provider,
            segments=chunk_segs,
            needs_asr_review=needs_asr_review,
        )

    # Plain text fallback (one line per segment)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return TranscriptDoc(
        language=language,
        origin="raw_text" if origin == "human_sub" else origin,
        provider=provider,
        segments=[
            TranscriptSegment(id=i, start_sec=0.0, end_sec=0.0, text=ln)
            for i, ln in enumerate(lines, 1)
        ],
        needs_asr_review=needs_asr_review,
    )


def parse_subtitle_file(
    path: Path,
    *,
    language: str = "unknown",
    origin: str = "human_sub",
    provider: str = "file",
    needs_asr_review: bool = False,
) -> TranscriptDoc:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    return parse_auto_subtitle(
        raw,
        suffix=path.suffix,
        language=language,
        origin=origin,
        provider=provider,
        needs_asr_review=needs_asr_review,
    )
