"""Keep source order and use optional outline hints when choosing work boundaries."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from ..config import DEFAULT_CHUNK_MAX_CHARS
from ..errors import ConfigOrAuthError
from ..models import TranscriptDoc, TranscriptSegment, format_mmss
from ..workspace import Workspace, sha256_file
from .progress import WorkState

JSON_FENCE_RE = re.compile(r"```json\s*(.*?)\s*```", re.S | re.I)
RANGE_CONTAINER_KEYS = ("sections", "outline", "ranges", "chapters")
RANGE_ITEM_KEYS = ("start_seg_id", "start_id", "end_seg_id", "end_id")


def _is_range_payload(parsed: Any) -> bool:
    """Distinguish outline slicing-range JSON from ordinary JSON code examples inside prose."""
    if isinstance(parsed, dict):
        return any(_is_range_payload(parsed[k]) for k in RANGE_CONTAINER_KEYS if isinstance(parsed.get(k), list))
    if isinstance(parsed, list):
        return any(
            isinstance(item, dict) and any(k in item for k in RANGE_ITEM_KEYS)
            for item in parsed
        )
    return False


@dataclass
class ChunkMeta:
    index: int
    filename: str
    start_seg_id: int
    end_seg_id: int
    start_sec: float
    end_sec: float
    segment_count: int
    char_count: int
    section_title: str = ""
    has_leading_duplicate: bool = False
    text_char_count: int = 0
    parts: list[dict[str, int]] = field(default_factory=list)


def _normalize_outline_items(raw: Any, warnings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        for key in RANGE_CONTAINER_KEYS:
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for index, item in enumerate(raw, 1):
        try:
            if not isinstance(item, dict):
                raise ValueError
            s_id = int(str(item.get("start_seg_id", item.get("start_id"))))
            e_id = int(str(item.get("end_seg_id", item.get("end_id"))))
            if e_id < s_id:
                raise ValueError
        except (TypeError, ValueError):
            warnings.append({"code": "INVALID_OUTLINE_RANGE", "source": "outline", "item": index,
                             "message": "区间缺少有效的起止编号或终点早于起点，已忽略这条切块提示。"})
            continue
        normalized = dict(item)
        normalized["start_seg_id"] = s_id
        normalized["end_seg_id"] = e_id
        normalized["title"] = str(item.get("title") or item.get("h2") or item.get("h3") or "").strip()
        out.append(normalized)
    return out


def parse_outline_ranges(path: Path, *, warnings: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Accept a prose outline, optionally annotated with JSON ranges (also legacy JSON files)."""
    if not path.is_file():
        raise ConfigOrAuthError(
            f"Outline file not found: {path}", code="OUTLINE_NOT_FOUND",
            suggested_action="Check --outline-json or use the workspace outline.",
        )
    text = path.read_text(encoding="utf-8-sig").strip()
    issues = warnings if warnings is not None else []
    is_json_file = path.suffix.lower() == ".json"
    candidates = JSON_FENCE_RE.findall(text)
    # A Markdown link or a bracketed topic at the start is ordinary prose.
    if not candidates and (is_json_file or re.match(r'^(?:\[\s*)?\{\s*"', text)):
        candidates = [text]
    saw_invalid_json = False
    saw_range_candidate = is_json_file
    for block in candidates:
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            saw_invalid_json = True
            continue
        if not is_json_file and not _is_range_payload(parsed):
            continue
        saw_range_candidate = True
        items = _normalize_outline_items(parsed, issues)
        if items:
            return items
    has_unclosed_fence = not candidates and "```json" in text.lower()
    if (saw_invalid_json or has_unclosed_fence or (saw_range_candidate and candidates)) and not issues:
        issues.append({"code": "INVALID_OUTLINE_FORMAT", "source": "outline",
                       "message": "没有可用的 JSON 区间，保留语义大纲并按全文预算切块。"})
    return []


def discover_outline_ranges(
    work_dir: Path, *, warnings: list[dict[str, Any]] | None = None, state: WorkState | None = None
) -> tuple[list[dict[str, Any]] | None, Path | None]:
    """A prose outline is valid even when it has no slicing hints."""
    for path in (work_dir / "outline.json", work_dir / "outline.md"):
        if path.is_file() and not (state and state.stale(path)):
            ranges = parse_outline_ranges(path, warnings=warnings)
            if ranges or path.suffix == ".md":
                return ranges or None, path
    return None, None


def segment_warnings(
    doc: TranscriptDoc, counts: Counter[int], *, source: str
) -> list[dict[str, Any]]:
    """Report actual IDs, never assume they start at one or form a dense sequence."""
    issues = []
    for code, label, ids in (
        ("UNCOVERED_SEGMENTS", "未覆盖", [s.id for s in doc.segments if not counts[s.id]]),
        ("OVERLAPPING_SEGMENTS", "重复覆盖", [s.id for s in doc.segments if counts[s.id] > 1]),
    ):
        if ids:
            first = next(s for s in doc.segments if s.id == ids[0])
            issues.append({
                "code": code, "source": source, "segments": ids, "text": first.text[:160],
                "message": f"{'大纲区间' if source == 'outline' else '工作分块'}{label} {len(ids)} 段，请对照原文判断归属或取舍。",
            })
    return issues


def _outline_hints(
    doc: TranscriptDoc, ranges: list[dict[str, Any]], warnings: list[dict[str, Any]]
) -> tuple[set[int], dict[int, str]]:
    """Translate valid ranges into preferred cuts, never a selection of source text."""
    positions = {seg.id: i for i, seg in enumerate(doc.segments)}
    cuts: set[int] = set()
    titles: dict[int, str] = {}
    changes: Counter[int] = Counter()
    previous = -1
    for index, item in enumerate(ranges, 1):
        start, end = item["start_seg_id"], item["end_seg_id"]
        if start not in positions or end not in positions or positions[start] > positions[end]:
            warnings.append({"code": "OUTLINE_RANGE_OUT_OF_BOUNDS", "source": "outline",
                             "item": index, "start_seg_id": start, "end_seg_id": end,
                             "message": "起止编号与转录不符，已忽略这条切块提示。"})
            continue
        left, right = positions[start], positions[end] + 1
        if left < previous:
            warnings.append({"code": "OUTLINE_OUT_OF_ORDER", "source": "outline", "item": index,
                             "message": "大纲区间顺序与原文不同，工作分块仍保留原文顺序。"})
        previous = left
        cuts.update((left, right))
        changes[left] += 1
        changes[right] -= 1
        titles[left] = str(item.get("title", ""))
    if ranges:
        counts: Counter[int] = Counter()
        active = 0
        for i, seg in enumerate(doc.segments):
            active += changes[i]
            counts[seg.id] = active
        warnings.extend(segment_warnings(doc, counts, source="outline"))
    return cuts, titles


def _format_segment_line(seg: TranscriptSegment) -> str:
    start = format_mmss(seg.start_sec)
    end = format_mmss(seg.end_sec)
    prefix = f"[{seg.id} {start}–{end}]"
    speaker = f"{seg.speaker}: " if seg.speaker else ""
    return f"{prefix} {speaker}{seg.text}"


def _split_long_segments(segments: list[TranscriptSegment], budget: int):
    """Keep original IDs and timestamps. Offsets address the unmodified parent text."""
    pieces, offsets, boundaries = [], {}, [0]
    for seg in segments:
        text = seg.text
        if len(text) <= budget:
            pieces.append(seg)
        else:
            start = 0
            while start < len(text):
                end = min(start + budget, len(text))
                if end < len(text):
                    # Prefer a sentence break in the latter half. Never drop the delimiter.
                    cut = max(text.rfind(c, start + budget // 2, end) for c in "。！？；.!?;\n")
                    if cut >= start:
                        end = cut + 1
                offsets[len(pieces)] = {"id": seg.id, "start": start, "end": end}
                pieces.append(replace(seg, text=text[start:end]))
                start = end
        boundaries.append(len(pieces))
    return pieces, offsets, boundaries


def chunk_transcript(
    doc: TranscriptDoc,
    out_dir: Path,
    *,
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    min_tail_chars: int = 200,
    outline_ranges: list[dict[str, Any]] | None = None,
    dedup_adjacent_identical: bool = True,
    warnings: list[dict[str, Any]] | None = None,
) -> list[ChunkMeta]:
    """Emit every segment once. The legacy dedup flag now only marks boundary repeats."""
    if max_chars <= 0:
        raise ConfigOrAuthError("Chunk budget must be positive.", code="INVALID_CHUNK_BUDGET",
                                suggested_action="Pass a positive --max-chars value.")
    issues = warnings if warnings is not None else []
    cuts, titles = _outline_hints(doc, outline_ranges or [], issues)
    pieces, offsets, positions = _split_long_segments(doc.segments, max_chars)
    cuts = {positions[i] for i in cuts}
    titles = {positions[i]: title for i, title in titles.items()}
    groups = _split_by_budget(pieces, max_chars, 0 if offsets else min_tail_chars, cuts)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas: list[ChunkMeta] = []
    for idx, (left, right) in enumerate(groups, 1):
        segs = pieces[left:right]
        # A repeated phrase can be intentional. Preserve its ID and let the writer decide.
        leading_dup = (dedup_adjacent_identical and left > 0 and segs[0].id != pieces[left - 1].id
                       and segs[0].text.strip() == pieces[left - 1].text.strip())
        content = "\n".join(_format_segment_line(s) for s in segs) + "\n"
        fname = f"source-{idx:02d}.txt"
        (out_dir / fname).write_text(content, encoding="utf-8")
        metas.append(ChunkMeta(
            index=idx, filename=fname, start_seg_id=segs[0].id, end_seg_id=segs[-1].id,
            start_sec=segs[0].start_sec, end_sec=segs[-1].end_sec,
            segment_count=len(segs), char_count=len(content), section_title=titles.get(left, ""),
            parts=[offsets[j] for j in range(left, right) if j in offsets],
            has_leading_duplicate=leading_dup, text_char_count=sum(len(s.text.strip()) for s in segs),
        ))
    for old in out_dir.glob("source-*.txt"):
        match = re.fullmatch(r"source-(\d+)\.txt", old.name)
        if match and int(match[1]) > len(metas):
            old.unlink()
    (out_dir / "chunks_manifest.json").write_text(
        json.dumps([asdict(m) for m in metas], ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return metas


def _split_by_budget(
    segments: list[TranscriptSegment], max_chars: int, min_tail_chars: int, cuts: set[int]
) -> list[tuple[int, int]]:
    """Pack short topics together. Prefer a nearby semantic break when a block fills."""
    out: list[tuple[int, int]] = []
    left = 0
    while left < len(segments):
        right = left
        preferred = None
        size = 0
        while right < len(segments):
            if right > left and segments[right].id == segments[right - 1].id:
                break
            added = len(segments[right].text.strip())
            if right > left and size + added > max_chars:
                break
            right += 1
            size += added
            if right in cuts and size * 2 >= max_chars:
                preferred = right
        if right < len(segments) and preferred is not None:
            right = preferred
        out.append((left, right))
        left = right
    if len(out) >= 2:
        tail_size = sum(len(s.text.strip()) for s in segments[out[-1][0]:])
        if tail_size < min(min_tail_chars, max(1, max_chars // 2)):
            out[-2:] = [(out[-2][0], len(segments))]
    return out


def prepare_chunks(
    ws: Workspace, doc: TranscriptDoc, *, max_chars: int, min_tail_chars: int,
    outline_path: Path | None = None, no_outline: bool = False, state: WorkState | None = None,
    overrides: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Share outline discovery, diagnostics and persisted settings across chunk and prepare."""
    work = ws.root / "work"
    issues: list[dict[str, Any]] = []
    own_state = state is None
    state = state or WorkState(ws)
    if own_state:
        state.require_ready()
        state.refresh(rebuilding=True)
    source = None
    ranges = None
    if not no_outline:
        if outline_path:
            source = outline_path.resolve()
            if source.is_relative_to(ws.root):
                state.check(source)
            ranges = parse_outline_ranges(source, warnings=issues)
        else:
            ranges, source = discover_outline_ranges(work, warnings=issues, state=state)
    metas = chunk_transcript(doc, work / "chunks", max_chars=max_chars, min_tail_chars=min_tail_chars,
                             outline_ranges=ranges, warnings=issues)
    details = {
        "chunks": len(metas), "max_chars": max_chars, "min_tail_chars": min_tail_chars,
        "overrides": overrides or {},
        "outline_used": bool(ranges), "outline_source": str(source) if source else None,
        "outline_mode": "off" if no_outline else "explicit" if outline_path else "auto",
        "warnings": issues,
        "transcript_sha256": sha256_file(ws.transcript_path) if ws.transcript_path.exists() else None,
    }
    ws.record_stage("chunk", "done", details=details)
    if own_state:
        state.refresh()
        state.save()
    return [asdict(m) for m in metas], details
