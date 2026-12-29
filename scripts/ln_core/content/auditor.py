"""Schema-driven Markdown note quality auditor (supports v4 adaptive H2/H3/H4 + legacy v3 notes)."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..models import AuditIssue, AuditReport
from .glossary import Glossary
from .profiles import PromptComposer

TIME_SCAFFOLD_PATTERNS = [
    r"\*\*原文 `",
    r"\[!info\] 时间范围",
    r"^#{2,6}\s+`?\d{1,2}:\d{2}",
]
INLINE_CALLOUT_RE = re.compile(r"[^\s\n>`][ \t]*> \[!(?:note|info|warning|tip|important|caution)\]", re.I)
ANY_HEADING_RE = re.compile(r"^(#{1,6}) (.+)$")
BODY_HEADING_RE = re.compile(r"^(#{2,6}) (.+)$")
MALFORMED_WIKILINK_HEADING_RE = re.compile(r"\[\[#{2,6}")
MALFORMED_NOSPACE_HEADING_RE = re.compile(r"^#{2,6}[^\s#]")
MALFORMED_INLINE_HEADING_RE = re.compile(r"[^\s\n#>!]#{3,6}\s+\S")
CALLOUT_START_RE = re.compile(r"^>\s*\[!", re.I)
TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$")
ZONE_MARKER_RE = re.compile(r"^\s*<!--\s*ln:zone=(front|body|comments|analysis)\s*-->\s*$")
FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
YAML_KV_LINE_RE = re.compile(r"^[A-Za-z0-9_-]+\s*:")

# Matches bold lead-ins with colon EITHER inside or outside `**...**`
BOLD_COLON_PREFIX_RE = re.compile(
    r"^\s*(?:[-*+]\s+|\d+\.\s+)?\*\*([^*\n]{2,20}?)(?:([：:])\*\*|\*\*\s*([：:]))"
)
CLICHE_META_STEMS = (
    "问题还原",
    "独立检验",
    "对照与迁移",
    "对照原说法",
    "结论与修正",
    "反向视角",
    "因此可以得出",
    "边界探测",
    "理论纵深",
    "现实印证",
)
BOLD_CLICHE_OPENER_RE = re.compile(
    r"^\s*(?:从)?\*\*((?:问题还原|独立检验|对照与迁移|对照原说法|结论与修正|反向视角|因此可以得出|边界探测|理论纵深|现实印证)[^*\n]{0,12}?)\*\*"
)
META_PROMPT_LEAK_TERMS = (
    "知识迁移实战",
    "知识迁移演练",
    "问题还原",
    "独立检验",
    "对照与迁移",
    "结论与修正",
    "反向视角",
    "论证密度",
    "核心论点审视",
)
CANONICAL_EVIDENCE_TAGS = {
    "官方确认",
    "学术核实",
    "媒体核实",
    "解释/评论",
    "网络说法",
    "尚无最终结论",
}
_EVIDENCE_TOKEN_PAT = r"(?:官方确认|学术核实|媒体核实|解释/评论|网络说法|尚无最终结论)"
MIXED_EVIDENCE_TAG_RE = re.compile(
    rf"\[({_EVIDENCE_TOKEN_PAT}(?:\s*[/、|＋+]\s*{_EVIDENCE_TOKEN_PAT})+)\]"
)
CANONICAL_EVIDENCE_TAG_RE = re.compile(rf"\[{_EVIDENCE_TOKEN_PAT}\]")
FACT_CALLOUT_TITLE_RE = re.compile(r"(?:核验|核实|事实)")
BACKTICK_BRACKET_TAG_RE = re.compile(r"`\[([\u4e00-\u9fff/]{2,12})\]`")
FRONT_LIKE_H2_TITLES = {
    "视频元信息",
    "来源元信息",
    "来源信息",
    "核心总结",
    "关键知识点",
    "内容结构图",
    "摘要",
    "导读",
    "导语",
    "速览",
    "目录",
}


def _strip_bom_and_crlf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n")


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.strip()
    return len(stripped) >= fence_len and set(stripped) == {fence_char}


def _strip_inline_code(line: str) -> str:
    """Replace inline backtick spans `` `...` `` with spaces so code examples don't trigger syntax errors."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "`":
            j = i
            while j < n and line[j] == "`":
                j += 1
            tick_len = j - i
            close_idx = line.find("`" * tick_len, j)
            if close_idx != -1:
                out.append(" ")
                i = close_idx + tick_len
                continue
            out.append(line[i:j])
            i = j
            continue
        out.append(line[i])
        i += 1
    return "".join(out)


def _strip_frontmatter_end(lines: list[str]) -> int:
    """Return index of closing `---` for valid YAML frontmatter at line 0, or -1 if absent."""
    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                interior = lines[1:idx]
                has_kv = any(YAML_KV_LINE_RE.match(ln.strip()) for ln in interior)
                has_heading = any(ln.lstrip().startswith("#") for ln in interior)
                if has_kv and not has_heading:
                    return idx
                return -1
    return -1


def _scan_fences(lines: list[str], *, start_idx: int = 0) -> tuple[list[tuple[int, str]], int, bool]:
    """Return (non-fence (idx, line) pairs, fence_delimiter_count, has_unclosed_fence)."""
    out: list[tuple[int, str]] = []
    fence_char = ""
    fence_len = 0
    fence_delims = 0
    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        if fence_char:
            if _is_closing_fence(line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
                fence_delims += 1
            continue
        fm = FENCE_OPEN_RE.match(line)
        if fm and fm.group(1)[0] not in fm.group(2):
            fence_char = fm.group(1)[0]
            fence_len = len(fm.group(1))
            fence_delims += 1
            continue
        out.append((idx, line))
    return out, fence_delims, bool(fence_char)


def _iter_non_fence_lines(lines: list[str], *, start_idx: int = 0) -> list[tuple[int, str]]:
    out, _, _ = _scan_fences(lines, start_idx=start_idx)
    return out


def find_malformed_headings(text: str) -> list[str]:
    """Detect broken Markdown heading syntax outside code fences and inline backticks."""
    lines = _strip_bom_and_crlf(text).splitlines()
    fm_end = _strip_frontmatter_end(lines)
    findings: list[str] = []
    for idx, raw_line in _iter_non_fence_lines(lines, start_idx=fm_end + 1):
        no_code = _strip_inline_code(raw_line)
        stripped = raw_line.strip()
        if (
            MALFORMED_WIKILINK_HEADING_RE.search(no_code)
            or MALFORMED_NOSPACE_HEADING_RE.match(no_code.lstrip())
            or MALFORMED_INLINE_HEADING_RE.search(no_code)
        ):
            findings.append(f"L{idx + 1}: {stripped[:60]}")
    return findings


def _extract_zones(
    text: str,
    *,
    body_heading: str,
    body_heading_aliases: list[str],
    deep_heading: str,
    schema_body_uses_h2: bool,
) -> dict[str, Any]:
    """Split note into front / body / comments / analysis zones via anchors or heading fallback."""
    lines = _strip_bom_and_crlf(text).splitlines()
    fm_end = _strip_frontmatter_end(lines)
    non_fence, fence_delims, has_unclosed_fence = _scan_fences(lines, start_idx=fm_end + 1)

    zone_lines: dict[str, list[int]] = defaultdict(list)
    heading_lines: list[tuple[int, int, str, str]] = []  # (idx, level, raw_heading, title)
    hr_lines: list[int] = []

    for idx, line in non_fence:
        zm = ZONE_MARKER_RE.match(line)
        if zm:
            zone_lines[zm.group(1)].append(idx)
            continue
        stripped = line.strip()
        if stripped == "---":
            hr_lines.append(idx)
            continue
        hm = ANY_HEADING_RE.match(line.lstrip())
        if hm:
            lv = len(hm.group(1))
            title = hm.group(2).strip()
            heading_lines.append((idx, lv, f"{'#' * lv} {title}", title))

    accepted_wrappers = list(dict.fromkeys([body_heading, *body_heading_aliases]))
    wrapper_hits = [idx for idx, lv, raw_h, _ in heading_lines if lv == 2 and raw_h in accepted_wrappers]
    comments_hits = [idx for idx, lv, raw_h, _ in heading_lines if lv == 2 and raw_h == "## 评论区精选"]
    wrong_comments_hits = [idx for idx, lv, raw_h, _ in heading_lines if lv == 3 and raw_h == "### 评论区精选"]
    deep_hits = [idx for idx, lv, raw_h, _ in heading_lines if lv == 2 and raw_h == deep_heading]
    h1_hits = [idx for idx, lv, _, _ in heading_lines if lv == 1]

    comments_start = zone_lines["comments"][0] if zone_lines["comments"] else (comments_hits[0] if comments_hits else None)
    analysis_start = zone_lines["analysis"][0] if zone_lines["analysis"] else (deep_hits[0] if deep_hits else None)
    post_body_cands = [p for p in (comments_start, analysis_start) if p is not None]
    post_body_earliest = min(post_body_cands) if post_body_cands else len(lines)

    zone_mode = "missing"
    body_start: int | None = None
    body_content_start: int | None = None
    effective_body_uses_h2 = schema_body_uses_h2
    front_end = len(lines)

    if zone_lines["body"]:
        zone_mode = "anchored"
        body_start = zone_lines["body"][0]
        front_end = body_start
        body_limit_cands = [p for p in (comments_start, analysis_start) if p is not None and p > body_start]
        body_limit = min(body_limit_cands) if body_limit_cands else len(lines)
        first_body_heading = next((h for h in heading_lines if body_start < h[0] < body_limit), None)
        if first_body_heading and first_body_heading[1] == 2 and first_body_heading[2] in accepted_wrappers:
            effective_body_uses_h2 = False
            body_content_start = first_body_heading[0] + 1
        else:
            effective_body_uses_h2 = schema_body_uses_h2
            body_content_start = body_start + 1
    elif wrapper_hits:
        zone_mode = "legacy_wrapper"
        body_start = wrapper_hits[0]
        front_end = body_start
        body_content_start = body_start + 1
        effective_body_uses_h2 = False
    elif schema_body_uses_h2:
        # Standalone / hand-edited v4 note without HTML zone anchors: only inspect H2s BEFORE comments/analysis
        content_h2s = [
            idx
            for idx, lv, raw_h, _ in heading_lines
            if lv == 2 and idx < post_body_earliest and raw_h != "## 评论区精选" and raw_h != deep_heading
        ]
        if content_h2s:
            h2_title_by_idx = {idx: title for idx, lv, _, title in heading_lines if lv == 2}
            first_h1 = h1_hits[0] if h1_hits else fm_end
            hrs_before_post = [i for i in hr_lines if first_h1 < i < post_body_earliest]
            # Skip leading front-like H2s (e.g. `## 来源信息`, `## 核心总结`) when an HR or non-front H2 follows
            first_non_front_h2 = next(
                (i for i in content_h2s if h2_title_by_idx.get(i, "") not in FRONT_LIKE_H2_TITLES),
                None,
            )
            if first_non_front_h2 is not None and first_non_front_h2 != content_h2s[0]:
                hrs_between = [i for i in hrs_before_post if content_h2s[0] < i < first_non_front_h2]
                front_end = hrs_between[-1] if hrs_between else first_non_front_h2
                body_start = first_non_front_h2
            else:
                first_h2 = content_h2s[0]
                hr_before_first = [i for i in hrs_before_post if i < first_h2]
                front_end = hr_before_first[-1] if hr_before_first else first_h2
                body_start = first_h2
            body_content_start = body_start
            zone_mode = "h2_inferred"
            effective_body_uses_h2 = True

    # Determine end boundaries respecting actual order
    if body_start is not None and body_content_start is not None:
        end_cands = [
            p
            for p in (comments_start, analysis_start)
            if p is not None and p > body_start
        ]
        body_end = min(end_cands) if end_cands else len(lines)
        body_text = "\n".join(lines[body_content_start:body_end])
    else:
        body_end = None
        body_text = ""

    front_text = "\n".join(lines[fm_end + 1 : front_end])

    if comments_start is not None:
        c_end = analysis_start if (analysis_start is not None and analysis_start > comments_start) else len(lines)
        comments_text = "\n".join(lines[comments_start:c_end])
    else:
        comments_text = ""

    analysis_text = "\n".join(lines[analysis_start:]) if analysis_start is not None else ""

    return {
        "zone_mode": zone_mode,
        "effective_body_uses_h2": effective_body_uses_h2,
        "front": front_text,
        "body": body_text,
        "comments": comments_text,
        "analysis": analysis_text,
        "front_start_line": fm_end + 1,
        "body_start": body_start,
        "body_content_start": body_content_start,
        "comments_start": comments_start,
        "analysis_start": analysis_start,
        "heading_lines": heading_lines,
        "non_fence_lines": non_fence,
        "fence_delims": fence_delims,
        "has_unclosed_fence": has_unclosed_fence,
        "wrapper_hits": wrapper_hits,
        "comments_hits": comments_hits,
        "wrong_comments_hits": wrong_comments_hits,
        "deep_hits": deep_hits,
        "h1_hits": h1_hits,
    }


def split_prose_and_callout_lines(body: str) -> tuple[str, str]:
    """Separate body prose (including normal `>` dialogue/quotes) from `> [!callout]` blocks, headings, and `!` embeds.

    Prevents false positives when a calibration callout quotes an erroneous ASR alias,
    while keeping `interview` dialogue blocks audited for bold density and ASR residuals.
    """
    prose_lines: list[str] = []
    meta_lines: list[str] = []
    in_callout = False
    for _, ln in _iter_non_fence_lines(_strip_bom_and_crlf(body).splitlines()):
        stripped = ln.lstrip()
        if not stripped:
            in_callout = False
            prose_lines.append(ln)
            continue
        if CALLOUT_START_RE.match(stripped):
            in_callout = True
            meta_lines.append(ln)
            continue
        if in_callout and stripped.startswith(">"):
            meta_lines.append(ln)
            continue
        in_callout = False
        if stripped.startswith("!") or ANY_HEADING_RE.match(stripped):
            meta_lines.append(ln)
        elif stripped.startswith(">"):
            # Normal blockquote / interview dialogue belongs to prose
            prose_lines.append(stripped.lstrip(">").strip())
        else:
            prose_lines.append(ln)
    return "\n".join(prose_lines), "\n".join(meta_lines)


def _analyze_body_headings(
    body: str,
    *,
    major_lv: int = 2,
    short_heading_max_chars: int = 180,
) -> dict[str, Any]:
    """Analyze heading distribution, sub-per-major fanout, density, and short leaf fragments."""
    sub_lv = major_lv + 1
    deep_lv = major_lv + 2
    too_deep_min_lv = major_lv + 3

    lines = _strip_bom_and_crlf(body).splitlines()
    headings: list[tuple[int, str, int]] = []  # (level, title, line_idx)
    prose_non_heading_lines: list[str] = []
    in_callout = False
    for idx, line in _iter_non_fence_lines(lines):
        stripped = line.lstrip()
        if not stripped:
            in_callout = False
            continue
        if CALLOUT_START_RE.match(stripped):
            in_callout = True
            continue
        if in_callout and stripped.startswith(">"):
            continue
        in_callout = False
        m = BODY_HEADING_RE.match(stripped)
        if m:
            headings.append((len(m.group(1)), m.group(2).strip(), idx))
        elif stripped.startswith(">"):
            prose_non_heading_lines.append(stripped.lstrip(">").strip())
        elif not stripped.startswith("!"):
            prose_non_heading_lines.append(line)

    counts = {lv: sum(1 for hlv, _, _ in headings if hlv == lv) for lv in (2, 3, 4, 5, 6)}

    # Track sub_lv count per major_lv
    sub_per_major: list[tuple[str, int]] = []
    cur_major_title: str | None = None
    cur_sub_count = 0
    for lv, title, _ in headings:
        if lv == major_lv:
            if cur_major_title is not None:
                sub_per_major.append((cur_major_title, cur_sub_count))
            cur_major_title = title
            cur_sub_count = 0
        elif lv == sub_lv and cur_major_title is not None:
            cur_sub_count += 1
    if cur_major_title is not None:
        sub_per_major.append((cur_major_title, cur_sub_count))

    # Inspect leaf sub_lv / deep_lv sections for single-short-paragraph fragmentation
    short_fragments: list[tuple[int, str, int]] = []
    for i, (lv, title, start_idx) in enumerate(headings):
        if lv not in (sub_lv, deep_lv):
            continue
        next_lv = headings[i + 1][0] if i + 1 < len(headings) else 0
        is_leaf = lv == deep_lv or (lv == sub_lv and next_lv != deep_lv)
        if not is_leaf:
            continue
        end_idx = headings[i + 1][2] if i + 1 < len(headings) else len(lines)
        sec_lines = lines[start_idx + 1 : end_idx]

        has_rich_block = False
        fence_char = ""
        fence_len = 0
        in_sec_callout = False
        visible_chars = 0
        for sl in sec_lines:
            st = sl.strip()
            if fence_char:
                if _is_closing_fence(sl, fence_char, fence_len):
                    fence_char = ""
                    fence_len = 0
                continue
            fm = FENCE_OPEN_RE.match(sl)
            if fm and fm.group(1)[0] not in fm.group(2):
                fence_char = fm.group(1)[0]
                fence_len = len(fm.group(1))
                has_rich_block = True
                continue
            if TABLE_SEP_RE.match(st):
                has_rich_block = True
                continue
            if not st:
                in_sec_callout = False
                continue
            if CALLOUT_START_RE.match(st):
                in_sec_callout = True
                continue
            if in_sec_callout and st.startswith(">"):
                continue
            in_sec_callout = False
            if st.startswith("!"):
                continue
            cleaned = st.lstrip(">").strip()
            visible_chars += len(re.sub(r"\s+", "", cleaned))

        if not has_rich_block and short_heading_max_chars > 0 and visible_chars < short_heading_max_chars:
            short_fragments.append((lv, title, visible_chars))

    prose_chars = len(re.sub(r"\s+", "", "".join(prose_non_heading_lines)))
    total_headings = sum(counts.values())
    avg_chars_per_heading = round(prose_chars / total_headings, 1) if total_headings else 0.0
    max_sub_in_single_major = max((cnt for _, cnt in sub_per_major), default=0)
    too_deep_count = sum(cnt for lv, cnt in counts.items() if lv >= too_deep_min_lv)

    return {
        "h2": counts[2],
        "h3": counts[3],
        "h4": counts[4],
        "h5": counts[5],
        "h6": counts[6],
        "major_count": counts.get(major_lv, 0),
        "sub_count": counts.get(sub_lv, 0),
        "deep_count": counts.get(deep_lv, 0),
        "too_deep_count": too_deep_count,
        "total_body_headings": total_headings,
        "prose_chars": prose_chars,
        "avg_chars_per_heading": avg_chars_per_heading,
        "sub_per_major": sub_per_major,
        "max_sub_in_single_major": max_sub_in_single_major,
        "short_fragments": short_fragments,
        "headings": headings,
    }


def _find_skipped_heading_levels(zone_text: str, *, initial_level: int, line_offset: int = 0) -> list[str]:
    """Detect heading level jumps > 1 (e.g. H1 -> H3, H2 -> H4, H3 -> H5) inside a zone."""
    lines = _strip_bom_and_crlf(zone_text).splitlines()
    skipped: list[str] = []
    prev_lv = initial_level
    for idx, line in _iter_non_fence_lines(lines):
        hm = ANY_HEADING_RE.match(line.lstrip())
        if not hm:
            continue
        lv = len(hm.group(1))
        title = hm.group(2).strip()
        if lv > prev_lv + 1:
            skipped.append(f"L{line_offset + idx + 1}: H{prev_lv}→H{lv} (`{title[:30]}`)")
        prev_lv = lv
    return skipped


def _normalize_prefix_stem(raw: str) -> tuple[str, bool]:
    """Return (canonical_stem, is_cliche_meta).

    Known meta-step cliches normalize by prefix (so `问题还原与检验标准` -> `问题还原`);
    general bold labels only trim trailing parenthetical suffixes (never splitting on `的`/`与` to avoid false positives).
    """
    cleaned = raw.strip(" ：:()（）")
    for cliche in CLICHE_META_STEMS:
        if cleaned.startswith(cliche):
            return cliche, True
    stem = re.split(r"[（(]", cleaned, maxsplit=1)[0].strip()
    return (stem if len(stem) >= 2 else cleaned), False


def _detect_repeated_analysis_prefixes(analysis_text: str) -> list[tuple[str, int]]:
    """Find repeated bold lead-in labels across distinct subsections in `## 深度分析`.

    - Known banned meta-step cliches (e.g. `问题还原`, `独立检验`, `对照与迁移`): trigger at >= 2 subsections.
    - Other exact bold lead-in labels: trigger at >= 3 subsections.
    """
    lines = _strip_bom_and_crlf(analysis_text).splitlines()
    subsec_id = 0
    stem_to_subsecs: dict[str, set[int]] = defaultdict(set)
    cliche_stems_seen: set[str] = set()

    for _, line in _iter_non_fence_lines(lines):
        hm = ANY_HEADING_RE.match(line.lstrip())
        if hm and len(hm.group(1)) in (3, 4):
            subsec_id += 1
            continue
        if subsec_id == 0:
            continue
        m_colon = BOLD_COLON_PREFIX_RE.match(line)
        if m_colon:
            stem, is_cliche = _normalize_prefix_stem(m_colon.group(1))
            if len(stem) >= 2:
                stem_to_subsecs[stem].add(subsec_id)
                if is_cliche:
                    cliche_stems_seen.add(stem)
            continue
        m_cliche = BOLD_CLICHE_OPENER_RE.match(line)
        if m_cliche:
            stem, is_cliche = _normalize_prefix_stem(m_cliche.group(1))
            stem_to_subsecs[stem].add(subsec_id)
            if is_cliche:
                cliche_stems_seen.add(stem)

    repeated: list[tuple[str, int]] = []
    for stem, sids in stem_to_subsecs.items():
        threshold = 2 if stem in cliche_stems_seen else 3
        if len(sids) >= threshold:
            repeated.append((stem, len(sids)))
    repeated.sort(key=lambda pair: (-pair[1], pair[0]))
    return repeated


def _detect_meta_prompt_leaks(analysis_text: str) -> list[str]:
    """Detect prompt-instruction meta terms leaked into headings under `## 深度分析`."""
    leaks: list[str] = []
    for _, line in _iter_non_fence_lines(_strip_bom_and_crlf(analysis_text).splitlines()):
        hm = ANY_HEADING_RE.match(line.lstrip())
        if not hm or len(hm.group(1)) < 3:
            continue
        title = hm.group(2).strip()
        for term in META_PROMPT_LEAK_TERMS:
            if term in title:
                leaks.append(f"`{title[:40]}`（命中 `{term}`）")
                break
    return leaks


def _detect_malformed_evidence_tags(non_fence_lines: list[tuple[int, str]]) -> list[str]:
    """Detect slash-joined multi-level evidence tags and ad-hoc bracket tags inside fact-check callouts."""
    findings: list[str] = []
    seen: set[tuple[int, str]] = set()

    # 1. Mixed/joined canonical evidence tags anywhere outside code fences (e.g. `[官方确认/媒体核实]`)
    for idx, line in non_fence_lines:
        for m in MIXED_EVIDENCE_TAG_RE.finditer(line):
            raw = m.group(1).strip()
            key = (idx, raw)
            if key not in seen:
                seen.add(key)
                findings.append(f"L{idx + 1}: `[{raw}]`（跨级拼接）")

    # 2. Ad-hoc backticked Chinese bracket tags inside fact-check callouts (e.g. `` `[口径提醒]` ``)
    callout_blocks: list[tuple[str, list[tuple[int, str]]]] = []
    cur_header = ""
    cur_lines: list[tuple[int, str]] = []
    in_callout = False
    for idx, line in non_fence_lines:
        stripped = line.lstrip()
        if CALLOUT_START_RE.match(stripped):
            if in_callout and cur_lines:
                callout_blocks.append((cur_header, cur_lines))
            in_callout = True
            cur_header = stripped
            cur_lines = [(idx, line)]
            continue
        if in_callout and stripped.startswith(">"):
            cur_lines.append((idx, line))
            continue
        if in_callout:
            callout_blocks.append((cur_header, cur_lines))
            in_callout = False
            cur_header = ""
            cur_lines = []
    if in_callout and cur_lines:
        callout_blocks.append((cur_header, cur_lines))

    for header, blk in callout_blocks:
        body_joined = "\n".join(ln for _, ln in blk[1:])
        is_fact_callout = bool(
            FACT_CALLOUT_TITLE_RE.search(header)
            or CANONICAL_EVIDENCE_TAG_RE.search(body_joined)
            or MIXED_EVIDENCE_TAG_RE.search(body_joined)
        )
        if not is_fact_callout:
            continue
        for idx, line in blk[1:]:
            for m in BACKTICK_BRACKET_TAG_RE.finditer(line):
                tag = m.group(1).strip()
                if tag in CANONICAL_EVIDENCE_TAGS:
                    continue
                if (idx, tag) in seen or MIXED_EVIDENCE_TAG_RE.fullmatch(f"[{tag}]"):
                    continue
                seen.add((idx, tag))
                findings.append(f"L{idx + 1}: `[{tag}]`（表外自造标签）")

    return findings


def _verbatim_body(text: str) -> str:
    """Compare written prose, including fenced code, while allowing layout and separate notes."""
    lines = text.splitlines()
    outside = dict(_iter_non_fence_lines(lines))
    result: list[str] = []
    in_note = False
    for i, line in enumerate(lines):
        clean = line.strip()
        if i in outside:
            if CALLOUT_START_RE.match(clean):
                in_note = True
            if in_note and clean.startswith(">"):
                continue
            in_note = False
            if (not clean or ANY_HEADING_RE.match(clean) or clean == "---" or ZONE_MARKER_RE.match(clean)
                    or re.fullmatch(r"<!--\s*要点[：:].*?-->", clean)):
                continue
            clean = clean.replace("**", "").replace("__", "")
            if not clean:
                continue
            if (result and result[-1] and not result[-1].endswith("\n")
                    and result[-1][-1].isascii() and result[-1][-1].isalnum()
                    and clean[0].isascii() and clean[0].isalnum()):
                result.append(" ")
        else:
            clean = line + "\n"
        result.append(clean)
    return "".join(result)


def audit_markdown_note(
    path: Path,
    config: AppConfig,
    *,
    profile_name: str | None = None,
    glossary: Glossary | None = None,
    polished_paths: list[Path] | None = None,
) -> AuditReport:
    text = _strip_bom_and_crlf(path.read_text(encoding="utf-8"))
    composer = PromptComposer(config)
    prof_name = profile_name or str(config.get("content", "default_profile", default="full-polish"))
    bundle = composer.load_profile(prof_name)
    schema: dict[str, Any] = bundle.schema or {}

    errors: list[AuditIssue] = []
    warnings: list[AuditIssue] = []

    schema_body_uses_h2 = bool(schema.get("body_uses_h2", False))
    body_heading = str(schema.get("body_heading", "## 视频内容整理"))
    body_heading_aliases = [str(a) for a in (schema.get("body_heading_aliases") or []) if a]
    deep_heading = str(schema.get("deep_analysis_heading", "## 深度分析"))
    required_headings = list(schema.get("required_headings") or [])
    forbidden_headings = list(schema.get("forbidden_headings") or [])

    zones = _extract_zones(
        text,
        body_heading=body_heading,
        body_heading_aliases=body_heading_aliases,
        deep_heading=deep_heading,
        schema_body_uses_h2=schema_body_uses_h2,
    )
    effective_body_uses_h2 = bool(zones["effective_body_uses_h2"])
    zone_mode = str(zones["zone_mode"])
    body = str(zones["body"])
    if prof_name == "inline-raw" and polished_paths:
        expected = _verbatim_body("\n\n".join(p.read_text(encoding="utf-8-sig") for p in polished_paths))
        actual = _verbatim_body(body)
        if expected != actual:
            pos = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), min(len(expected), len(actual)))
            errors.append(AuditIssue("error", "VERBATIM_BODY_CHANGED",
                                     f"原文直编成稿与分块正文从第 {pos + 1} 字起不一致，请核对合并结果。"))
    front = str(zones["front"])
    analysis = str(zones["analysis"])
    all_headings = zones["heading_lines"]
    all_raw_headings = {raw_h for _, _, raw_h, _ in all_headings}

    # 1. H1, body existence, wrapper multiplicity (legacy), forbidden headings
    if not zones["h1_hits"]:
        errors.append(AuditIssue("error", "MISSING_H1", "缺少一级标题（`# <标题>`）"))

    if not effective_body_uses_h2:
        wrapper_count = len(zones["wrapper_hits"])
        if wrapper_count != 1:
            alias_hint = (
                f"（或 {' / '.join(f'`{a}`' for a in body_heading_aliases)}）" if body_heading_aliases else ""
            )
            errors.append(
                AuditIssue(
                    "error",
                    "BODY_HEADING_COUNT",
                    f"`{body_heading}`{alias_hint} 必须恰好出现一次（实际 {wrapper_count} 次）",
                )
            )
    elif zones["body_start"] is None or not body.strip():
        errors.append(
            AuditIssue(
                "error",
                "MISSING_BODY",
                "未检测到正文区域（v4 模式正文应包含语义 `##` 大章或 `<!-- ln:zone=body -->` 区段）",
            )
        )

    for fh in forbidden_headings:
        if fh in all_raw_headings:
            errors.append(AuditIssue("error", "FORBIDDEN_HEADING", f"存在禁止章节：{fh}"))

    # 2. Required headings (in v4 schemas, only `## 深度分析`)
    for req_h in required_headings:
        if not effective_body_uses_h2 and req_h == body_heading and zones["wrapper_hits"]:
            continue
        if req_h not in all_raw_headings:
            errors.append(AuditIssue("error", "MISSING_HEADING", f"缺少必备章节：{req_h}"))

    if len(zones["deep_hits"]) > 1:
        errors.append(
            AuditIssue("error", "DEEP_ANALYSIS_DUPLICATE", f"`{deep_heading}` 重复出现 {len(zones['deep_hits'])} 次")
        )

    # 3. Four-layer section order check: Body -> Comments (if any) -> Deep Analysis
    pos_body = zones["body_start"]
    pos_comments = zones["comments_start"]
    pos_analysis = zones["analysis_start"]

    if pos_body is not None and pos_analysis is not None and pos_body > pos_analysis:
        errors.append(AuditIssue("error", "SECTION_ORDER", f"正文区域必须在 `{deep_heading}` 之前"))

    if zones["wrong_comments_hits"]:
        errors.append(
            AuditIssue("error", "COMMENTS_WRONG_LEVEL", "检测到 `### 评论区精选`（必须为 H2 `## 评论区精选` 且位于深度分析之前）")
        )
    if len(zones["comments_hits"]) > 1:
        errors.append(
            AuditIssue("error", "COMMENTS_DUPLICATE", f"`## 评论区精选` 重复出现 {len(zones['comments_hits'])} 次")
        )
    elif pos_comments is not None:
        if pos_body is not None and pos_comments < pos_body:
            errors.append(AuditIssue("error", "COMMENTS_ORDER", "`## 评论区精选` 必须在正文之后"))
        if pos_analysis is not None and pos_comments > pos_analysis:
            errors.append(AuditIssue("error", "COMMENTS_ORDER", f"`## 评论区精选` 必须在 `{deep_heading}` 之前"))

    prose_only, _ = split_prose_and_callout_lines(body)

    # 4. Forbidden mechanical time scaffolding (configurable per profile)
    if bool(schema.get("forbid_time_scaffolding", True)):
        body_non_fence = "\n".join(ln for _, ln in _iter_non_fence_lines(body.splitlines()))
        for pat in TIME_SCAFFOLD_PATTERNS:
            if re.search(pat, body_non_fence, re.M):
                errors.append(AuditIssue("error", "TIME_SCAFFOLD", f"正文仍有时间/原文机械标记：{pat}"))

    # 5. Malformed Markdown heading syntax
    malformed = find_malformed_headings(text)
    if malformed:
        sample = "; ".join(malformed[:3])
        errors.append(
            AuditIssue(
                "error",
                "MALFORMED_HEADING",
                f"检测到 {len(malformed)} 处畸形 Markdown 标题语法（如 `[[#####` 或 `#` 后缺空格）：{sample}",
            )
        )

    # 6. Parameterized heading hierarchy, density & fragmentation hygiene
    major_lv = 2 if effective_body_uses_h2 else 3
    sub_lv = major_lv + 1
    deep_lv = major_lv + 2

    short_heading_max_chars = int(schema.get("short_heading_max_chars", 180))
    heading_stats = _analyze_body_headings(
        body,
        major_lv=major_lv,
        short_heading_max_chars=short_heading_max_chars,
    )
    h2 = heading_stats["h2"]
    h3 = heading_stats["h3"]
    h4 = heading_stats["h4"]
    h5 = heading_stats["h5"]
    major_count = heading_stats["major_count"]
    sub_count = heading_stats["sub_count"]
    deep_count = heading_stats["deep_count"]
    too_deep_count = heading_stats["too_deep_count"]
    total_body_headings = heading_stats["total_body_headings"]
    prose_chars = heading_stats["prose_chars"]
    avg_chars_per_heading = heading_stats["avg_chars_per_heading"]
    short_fragments = heading_stats["short_fragments"]
    max_sub_in_single_major = heading_stats["max_sub_in_single_major"]

    short_body_relax_chars = int(schema.get("short_body_relax_chars", 800))
    is_short_body = 0 < prose_chars < short_body_relax_chars
    raw_min_major = int(schema.get("min_major_headings", schema.get("min_h3", 1)))
    raw_require_sub = bool(schema.get("require_sub_headings", schema.get("require_h4", True)))
    eff_min_major = min(raw_min_major, 1) if is_short_body else raw_min_major
    eff_require_sub = False if is_short_body else raw_require_sub

    # A single argument need not be split to satisfy a preferred chapter count.
    # The body still needs an identifiable entry heading; legacy schemas remain strict.
    advisory = effective_body_uses_h2 and bool(schema.get("advisory_heading_counts", False))
    if major_count < eff_min_major:
        code = "LOW_MAJOR_HEADINGS" if effective_body_uses_h2 else "LOW_H3"
        soft = advisory and major_count > 0
        message = (f"正文只有 {major_count} 个 H{major_lv}，若论证完整可保留当前结构。" if soft else
                   f"正文缺少 H{major_lv} 语义章节（现有 {major_count}，至少 {1 if advisory else eff_min_major}）。")
        (warnings if soft else errors).append(AuditIssue("warning" if soft else "error", code, message))
    if eff_require_sub and sub_count == 0 and major_count:
        message = (f"正文无 H{sub_lv}，仅在确有独立子论点时添加。" if advisory else
                   f"正文未形成 H{major_lv}→H{sub_lv} 递进层级。")
        (warnings if advisory else errors).append(
            AuditIssue("warning" if advisory else "error", "FLAT_HEADINGS", message)
        )

    # Heading over-density check
    min_avg_chars = float(schema.get("min_avg_chars_per_heading", 320))
    min_body_for_density = int(schema.get("min_body_chars_for_density", 1500))
    if (
        min_avg_chars > 0
        and prose_chars >= min_body_for_density
        and total_body_headings >= 6
        and avg_chars_per_heading < min_avg_chars
    ):
        warnings.append(
            AuditIssue(
                "warning",
                "HEADINGS_TOO_DENSE",
                f"正文标题过密（共 {total_body_headings} 个标题，平均每标题仅 {avg_chars_per_heading:.0f} 字 < 阈值 {min_avg_chars:.0f} 字），"
                "疑似过度切片或把插曲/单段强升为标题",
            )
        )

    # Deep heading restraint check (independent checks so H5/H6 never masks excessive H4!)
    warn_deep = bool(schema.get("warn_excessive_deep_headings", schema.get("warn_excessive_h5", True)))
    if warn_deep:
        if too_deep_count > 0:
            code = "EXCESSIVE_DEEP_HEADINGS" if effective_body_uses_h2 else "EXCESSIVE_H5"
            warnings.append(
                AuditIssue(
                    "warning",
                    code,
                    f"正文检测到 {too_deep_count} 处过深标题（H{major_lv + 3}+）；正文应控制在 H{major_lv}→H{sub_lv}（克制 H{deep_lv}）",
                )
            )
        if deep_count > 0 and (
            deep_count > sub_count or (sub_count > 0 and deep_count >= 4 and (deep_count / sub_count) > 0.8)
        ):
            code = "EXCESSIVE_DEEP_HEADINGS" if effective_body_uses_h2 else "EXCESSIVE_H5"
            warnings.append(
                AuditIssue(
                    "warning",
                    code,
                    f"H{deep_lv} 数量过多或反超 H{sub_lv}（H{sub_lv}={sub_count}, H{deep_lv}={deep_count}），请克制使用 H{deep_lv} 并合并碎片化小节",
                )
            )

    # Single-short-paragraph leaf heading check
    short_warn_count = int(schema.get("short_heading_warn_count", 3))
    if short_warn_count > 0 and len(short_fragments) >= short_warn_count:
        samples = "、".join(f"{'#' * lv} {t}({c}字)" for lv, t, c in short_fragments[:4])
        warnings.append(
            AuditIssue(
                "warning",
                "SHORT_FRAGMENT_HEADINGS",
                f"检测到 {len(short_fragments)} 处超短单段碎标题（<{short_heading_max_chars} 字）：{samples}",
            )
        )

    # Bloated parent section check
    max_sub_per_major = int(schema.get("max_sub_per_major", schema.get("max_h4_per_h3", 6)))
    if max_sub_per_major > 0:
        bloated = [(t, cnt) for t, cnt in heading_stats["sub_per_major"] if cnt > max_sub_per_major]
        if bloated:
            samples = "、".join(f"`{t}`({cnt}个H{sub_lv})" for t, cnt in bloated[:3])
            code = "BLOATED_MAJOR_SECTION" if effective_body_uses_h2 else "BLOATED_H3"
            warnings.append(
                AuditIssue(
                    "warning",
                    code,
                    f"存在单个 H{major_lv} 下塞入过多 H{sub_lv}（>{max_sub_per_major} 个）：{samples}，请核查是否沿切块边界拼装",
                )
            )

    # Skipped heading level check across front, body, and analysis zones
    if bool(schema.get("warn_skipped_heading_level", True)):
        skipped: list[str] = []
        if front.strip():
            skipped.extend(
                _find_skipped_heading_levels(
                    front,
                    initial_level=1,
                    line_offset=int(zones["front_start_line"] or 0),
                )
            )
        if body.strip():
            skipped.extend(
                _find_skipped_heading_levels(
                    body,
                    initial_level=major_lv - 1,
                    line_offset=int(zones["body_content_start"] or 0),
                )
            )
        if analysis.strip():
            skipped.extend(
                _find_skipped_heading_levels(
                    analysis,
                    initial_level=2,
                    line_offset=int(zones["analysis_start"] or 0),
                )
            )
        if skipped:
            warnings.append(
                AuditIssue(
                    "warning",
                    "SKIPPED_HEADING_LEVEL",
                    f"检测到标题跳级（共 {len(skipped)} 处，如 H1→H3 或 H2→H4）：{'; '.join(skipped[:3])}",
                )
            )

    # Clean left-outline front check (v4): front zone should not contain any H2–H6 headings
    if effective_body_uses_h2 and bool(schema.get("warn_front_clutter_h2", True)) and front.strip():
        front_sub_headings = [
            f"{'#' * len(hm.group(1))} {hm.group(2).strip()}"
            for _, ln in _iter_non_fence_lines(front.splitlines())
            if (hm := ANY_HEADING_RE.match(ln.lstrip())) and len(hm.group(1)) >= 2
        ]
        if front_sub_headings:
            samples = "、".join(f"`{t}`" for t in front_sub_headings[:4])
            warnings.append(
                AuditIssue(
                    "warning",
                    "FRONT_CLUTTER_H2",
                    f"前置导读区出现 {len(front_sub_headings)} 个 H2+ 标题（{samples}），会与正文语义 H2 混排干扰左侧大纲；建议使用折叠 callout 与无标题开篇导语",
                )
            )

    # Anti-template soft warnings in `## 深度分析`
    if analysis.strip():
        if bool(schema.get("warn_repeated_analysis_prefix", True)):
            repeated_prefixes = _detect_repeated_analysis_prefixes(analysis)
            if repeated_prefixes:
                samples = "、".join(f"`**{stem}**`({cnt}节)" for stem, cnt in repeated_prefixes[:3])
                warnings.append(
                    AuditIssue(
                        "warning",
                        "REPEATED_ANALYSIS_PREFIX",
                        f"`{deep_heading}` 下多个小节重复使用相同段首加粗标签（{samples}），疑似模板化八股，建议剥离元步骤标签改为自然行文",
                    )
                )
        if bool(schema.get("warn_meta_prompt_leak", True)):
            meta_leaks = _detect_meta_prompt_leaks(analysis)
            if meta_leaks:
                warnings.append(
                    AuditIssue(
                        "warning",
                        "META_PROMPT_LEAK",
                        f"`{deep_heading}` 标题泄露提示词元术语：{'; '.join(meta_leaks[:3])}，请改为面向具体问题的自然语义标题",
                    )
                )

    # 7. Punctuation & bold emphasis density (prose only)
    han = len(re.findall(r"[\u4e00-\u9fff]", prose_only))
    punc = len(re.findall(r"[，。；：？！]", prose_only))
    bold = len(re.findall(r"\*\*.+?\*\*", prose_only, re.S))
    min_punc_ratio = float(schema.get("min_punctuation_ratio", 0.015))
    raw_min_bold = int(schema.get("min_bold", 8))
    min_bold = min(raw_min_bold, 3) if is_short_body else raw_min_bold
    if han >= 200 and min_punc_ratio > 0 and (punc / han) < min_punc_ratio:
        errors.append(
            AuditIssue(
                "error",
                "LOW_PUNCTUATION",
                f"中文标点密度过低（{punc}/{han}={punc/han:.3%} < {min_punc_ratio:.3%}），疑似仍是 ASR 碎句",
            )
        )
    if min_bold > 0 and bold < min_bold:
        errors.append(AuditIssue("error", "LOW_BOLD", f"正文重点加粗不足（{bold} < {min_bold}）"))

    # 8. Glossary-driven ASR alias & ad keyword residual check (prose lines ONLY!)
    if glossary:
        found_aliases = {k: prose_only.count(k) for k in glossary.aliases if k in prose_only}
        if found_aliases:
            verbatim = prof_name == "inline-raw"
            (warnings if verbatim else errors).append(
                AuditIssue(
                    "warning" if verbatim else "error",
                    "ASR_ALIAS_RESIDUAL",
                    "正文残留已核 ASR 别名：" + ", ".join(f"{k}×{v}" for k, v in found_aliases.items()),
                )
            )
        found_ads = {k: prose_only.count(k) for k in glossary.ad_keywords if k in prose_only}
        if found_ads:
            errors.append(
                AuditIssue(
                    "error",
                    "AD_RESIDUAL",
                    "正文残留广告关键词：" + ", ".join(f"{k}×{v}" for k, v in found_ads.items()),
                )
            )

    # 9. Code fence / Mermaid balance (uses unified fence scanner)
    if zones["has_unclosed_fence"]:
        errors.append(
            AuditIssue(
                "error",
                "UNBALANCED_FENCE",
                f"Markdown 代码围栏未成对闭合（共检测到 {zones['fence_delims']} 个围栏标记），疑似静默截断",
            )
        )

    # 10. Inline callout check (outside code fences & inline backticks) & seam marker residual
    inline_callout_hit = any(
        INLINE_CALLOUT_RE.search(_strip_inline_code(ln)) for _, ln in zones["non_fence_lines"]
    )
    if inline_callout_hit:
        errors.append(AuditIssue("error", "INLINE_CALLOUT", "检测到行内 callout（`> [!note]` 等必须独立成行）"))
    if re.search(r"^……", body, re.M):
        warnings.append(AuditIssue("warning", "SEAM_ELLIPSIS_RESIDUAL", "正文存在行首 `……` 续句残留标记，请核对合并接缝"))

    # 10b. Mixed or ad-hoc evidence tags soft warning (outside code fences)
    if bool(schema.get("warn_mixed_evidence_tag", True)):
        bad_ev_tags = _detect_malformed_evidence_tags(zones["non_fence_lines"])
        if bad_ev_tags:
            warnings.append(
                AuditIssue(
                    "warning",
                    "MIXED_EVIDENCE_TAG",
                    f"检测到 {len(bad_ev_tags)} 处不规范证据分级标签（请按句单标六级标签，勿拼接或自造）：{'; '.join(bad_ev_tags[:4])}",
                )
            )

    # 11. Portable image path check
    if re.search(r"!\[[^]]*\]\(/tmp/", text):
        errors.append(AuditIssue("error", "TMP_IMAGE_PATH", "图片仍引用 /tmp 绝对路径"))

    metrics = {
        "chars": len(text),
        "lines": text.count("\n"),
        "zone_mode": zone_mode,
        "body_uses_h2": effective_body_uses_h2,
        "major_heading_level": major_lv,
        "h2": h2,
        "h3": h3,
        "h4": h4,
        "h5": h5,
        "h6": heading_stats["h6"],
        "total_body_headings": total_body_headings,
        "avg_chars_per_heading": avg_chars_per_heading,
        "short_fragment_headings": len(short_fragments),
        "max_sub_in_single_major": max_sub_in_single_major,
        "han": han,
        "punctuation": punc,
        "punctuation_ratio": round(punc / han, 4) if han else 0.0,
        "bold": bold,
        "fences": zones["fence_delims"],
        "callouts": len(re.findall(r"^> \[!", text, re.M)),
    }
    return AuditReport(
        target=str(path),
        profile=prof_name,
        passed=len(errors) == 0,
        metrics=metrics,
        errors=errors,
        warnings=warnings,
    )
