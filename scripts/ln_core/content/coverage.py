"""Normalized-probe chunk coverage auditor (supports all source timestamp formats).

Fixes the historic silent-0-lines false pass bug: if a source file yields 0
parseable segments, the chunk is explicitly marked FAILED (`ZERO_SOURCE_LINES`).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from ..models import TranscriptDoc
from ..subtitles.parsers import CHUNK_RANGE_RE, parse_chunk_source_lines, parse_subtitle_file
from .chunker import _format_segment_line, segment_warnings
from .glossary import Glossary
from .progress import read_catalog

PARTICLES = "啊呢呀嘛吧啦哈哦呗"
STRONG_RE = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
PUNCT_RE = re.compile(r"[\s，。？！、；：“”‘’\"'（）《》——…,.:;!?()\-—]")


@dataclass
class ChunkCoverageItem:
    index: int
    source_path: str
    polished_path: str
    source_lines: int
    unmatched: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_for_probe(text: str, aliases: dict[str, str] | None = None) -> str:
    # The writing profiles ask for inline emphasis, which can bisect an otherwise exact probe.
    out = STRONG_RE.sub(r"\2", text)
    for k, v in (aliases or {}).items():
        out = out.replace(k, v)
    out = re.sub(f"[{PARTICLES}]", "", out)
    out = re.sub("[的地得]", "的", out)
    return PUNCT_RE.sub("", out)


def load_source_texts(path: Path, *, explicit_ids: list[int] | None = None) -> list[str]:
    if path.suffix.lower() in (".json", ".srt", ".vtt"):
        doc = parse_subtitle_file(path)
        return [s.text for s in doc.segments if s.text.strip()]
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    if explicit_ids is not None:
        # The parser also accepts time-only lines, whose synthetic IDs restart in each file.
        explicit_ids.extend(int(m[1]) for line in raw.splitlines() if (m := CHUNK_RANGE_RE.match(line.strip())))
    segs = parse_chunk_source_lines(raw)
    return [s.text for s in segs if s.text.strip()]


def load_polished_full_text(path: Path, aliases: dict[str, str] | None = None) -> str:
    # Include `>` dialogue blockquotes, skip Markdown heading lines
    raw_lines = [
        ln
        for ln in path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        if not ln.lstrip().startswith("#")
    ]
    return normalize_for_probe("".join(raw_lines), aliases)


def audit_chunk_coverage(
    chunks_dir: Path,
    polished_dir: Path,
    *,
    start_index: int = 1,
    end_index: int | None = None,
    transcript: TranscriptDoc | None = None,
    glossary: Glossary | None = None,
    min_probe_len: int = 4,
) -> dict[str, Any]:
    aliases = glossary.aliases if glossary else {}
    items: list[ChunkCoverageItem] = []
    total_unmatched = 0
    zero_line_errors = 0

    check_ids = transcript is not None and start_index == 1 and end_index is None
    source_ids: list[int] = []
    catalog = chunks_dir / "chunks_manifest.json"
    rows = read_catalog(catalog) if check_ids and catalog.is_file() else []
    split_rows = {row["index"]: row for row in rows if row.get("parts")}
    spans = {(row["index"], part["id"]): part for row in split_rows.values() for part in row["parts"]}
    split_ids = {sid for _, sid in spans}
    parents = {s.id: s for s in transcript.segments} if transcript else {}
    positions = {sid: pos for pos, sid in enumerate(parents)}
    ends: dict[int, int] = {}
    bad_parts: set[int] = set()
    legacy_files: list[str] = []
    sources = sorted(
        (int(m[1]), path) for path in chunks_dir.glob("source-*.txt")
        if (m := re.fullmatch(r"source-(\d+)\.txt", path.name))
    )
    for n, src_path in sources:
        if n < start_index or (end_index is not None and n > end_index):
            continue
        pol_path = polished_dir / f"polished-{n:02d}.md"
        chunk_ids: list[int] = []
        if n in split_rows and transcript is not None:
            # The legacy line parser strips whitespace and cannot represent multiline spans.
            # Reconstruct this chunk from parent offsets and compare the entire serialized text.
            row = split_rows[n]
            left = positions.get(row.get("start_seg_id"), 0)
            right = positions.get(row.get("end_seg_id"), -1) + 1
            expected_lines, src_lines = [], []
            used = set()
            for seg in transcript.segments[left:right]:
                sid = seg.id
                chunk_ids.append(sid)
                if sid in split_ids:
                    span = spans.get((n, sid), {})
                    start, end = span.get("start"), span.get("end")
                    if (type(start) is not int or type(end) is not int or start != ends.get(sid, 0)
                            or not 0 <= start < end <= len(seg.text)
                            or (start and (not source_ids or source_ids[-1] != sid))):
                        bad_parts.add(sid)
                        continue
                    used.add(sid)
                    if not start:
                        source_ids.append(sid)
                    ends[sid] = end
                    seg = replace(seg, text=seg.text[start:end])
                else:
                    source_ids.append(sid)
                src_lines.append((f"{seg.speaker}: " if seg.speaker else "") + seg.text)
                expected_lines.append(_format_segment_line(seg))
            if (len(used) != len(row["parts"]) or src_path.read_text(encoding="utf-8-sig")
                    != ("\n".join(expected_lines) + "\n").replace("\r\n", "\n").replace("\r", "\n")):
                bad_parts.update(part["id"] for part in row["parts"])
        else:
            src_lines = load_source_texts(src_path, explicit_ids=chunk_ids if check_ids else None)
            source_ids.extend(chunk_ids)
            bad_parts.update(split_ids.intersection(chunk_ids))
        if check_ids and len(chunk_ids) < len(src_lines):
            legacy_files.append(src_path.name)
        if not pol_path.exists():
            items.append(
                ChunkCoverageItem(
                    index=n,
                    source_path=str(src_path),
                    polished_path=str(pol_path),
                    source_lines=len(src_lines),
                    error="POLISHED_FILE_MISSING",
                )
            )
            zero_line_errors += 1
            continue

        if not src_lines:
            zero_line_errors += 1
            items.append(
                ChunkCoverageItem(
                    index=n,
                    source_path=str(src_path),
                    polished_path=str(pol_path),
                    source_lines=0,
                    error="ZERO_SOURCE_LINES: check source timestamp format (never treat 0 lines as pass)",
                )
            )
            continue

        full = load_polished_full_text(pol_path, aliases)
        unmatched: list[dict[str, Any]] = []
        for idx, line in enumerate(src_lines, 1):
            probe = normalize_for_probe(line, aliases)
            if len(probe) >= min_probe_len and probe not in full:
                unmatched.append({"line": idx, "probe": probe[:32], "raw": line[:48]})
        total_unmatched += len(unmatched)
        items.append(
            ChunkCoverageItem(
                index=n,
                source_path=str(src_path),
                polished_path=str(pol_path),
                source_lines=len(src_lines),
                unmatched=unmatched,
            )
        )

    passed = bool(items) and zero_line_errors == 0
    coverage: dict[str, Any] = {}
    if check_ids and transcript is not None and legacy_files and not split_ids:
        coverage = {
            "source_segments": len(transcript.segments),
            "covered_segments": None,
            "warnings": [{
                "code": "SOURCE_IDS_UNAVAILABLE", "source": "chunks", "files": legacy_files,
                "message": "部分分块只有时间戳，无法按原始编号核对覆盖率。已保留逐行文本比对结果。",
            }],
        }
    elif check_ids and transcript is not None:
        bad_parts.update(sid for sid in split_ids if sid not in parents or ends.get(sid) != len(parents[sid].text))
        counts = Counter(source_ids)
        for sid in bad_parts:
            counts.pop(sid, None)
        expected = [seg.id for seg in transcript.segments]
        issues = segment_warnings(transcript, counts, source="chunks")
        if bad_parts:
            issues.append({"code": "INVALID_SEGMENT_PARTS", "source": "chunks", "segments": sorted(bad_parts),
                           "message": "超长片段的分段区间或原文不连续，请重新切块。"})
            passed = False
        unknown = sorted(set(counts).difference(expected))
        if unknown:
            issues.append({"code": "UNKNOWN_SEGMENTS", "source": "chunks", "segments": unknown,
                           "message": "工作分块含原转录中不存在的片段编号，请检查工作区。"})
        if not issues and source_ids != expected:
            issues.append({"code": "SEGMENTS_OUT_OF_ORDER", "source": "chunks",
                           "message": "工作分块的片段顺序与原转录不同，请核对。"})
        coverage = {
            "source_segments": len(expected),
            "covered_segments": sum(1 for sid in expected if counts[sid]),
            "warnings": issues,
        }
    return {
        **coverage,
        "passed": passed,
        "chunks_checked": len(items),
        "zero_line_or_missing_errors": zero_line_errors,
        "total_manual_review": total_unmatched,
        "items": [it.to_dict() for it in items],
    }


def coverage_page(report: dict[str, Any], offset: int, limit: int) -> dict[str, Any]:
    """Page by individual unmatched probes, including when one chunk has thousands."""
    items = []
    cursor = 0
    for row in report["items"]:
        unmatched = row["unmatched"]
        lo, hi = max(0, offset - cursor), min(len(unmatched), offset + limit - cursor)
        if lo < hi:
            items.append({**row, "unmatched": unmatched[lo:hi]})
        cursor += len(unmatched)
    failures = [{"index": it["index"], "error": it["error"]} for it in report["items"] if it["error"]]
    return {**report, "items": items, "failed_chunks": failures[:limit],
            "page": {"offset": offset, "limit": limit, "next_offset": offset + limit if offset + limit < cursor else None}}
