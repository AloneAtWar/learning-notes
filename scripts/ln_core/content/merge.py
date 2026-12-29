"""Generate an addressable view of polished paragraphs and apply a small edit plan."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from ..errors import GateFailedError
from ..workspace import Workspace
from .assembler import polished_files_for_work
from .progress import WorkState, digest, file_hash

_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_MARKER = re.compile(r"^\s*<!--\s*要点[：:].*?-->\s*$")
_NON_PROSE = re.compile(r"^\s*(?:>|#|\||[-*+]\s|\d+[.)]\s|`{3,}|~{3,}|(?:[-*_]\s*){3,}$)")


def _needs_space(left: str, right: str) -> bool:
    return bool(left and right and left[-1].isascii() and left[-1].isalnum()
                and right[0].isascii() and right[0].isalnum())


def _parse_blocks(files: list[Path]) -> tuple[list[str], list[tuple[int, str, str]], dict[int, list[str]]]:
    """Only address blank-line boundaries outside fenced code. Never sort by text."""
    out: list[str] = []
    seams: list[tuple[int, str, str]] = []
    notes: dict[int, list[str]] = {}
    pending_notes: list[str] = []
    fence = ""
    block: list[str] = []
    prev_file = ""

    def flush() -> None:
        nonlocal block, pending_notes
        if not block:
            return
        out.append("\n".join(block))
        block = []
        if pending_notes:
            notes.setdefault(len(out), []).extend(pending_notes)
            pending_notes = []

    for file in files:
        start_idx = len(out) + 1
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            if fence:
                block.append(line)
                if len(line.strip()) >= len(fence) and set(line.strip()) == {fence[0]}:
                    fence = ""
            elif not line.strip():
                flush()
            elif _MARKER.fullmatch(line):
                pending_notes.append(line.strip())
            else:
                if (match := _FENCE.match(line)) and match[1][0] not in match[2]:
                    fence = match[1]
                block.append(line)
        if not fence:
            flush()
        if len(out) >= start_idx:
            if prev_file and start_idx > 1:
                seams.append((start_idx, prev_file, file.name))
            prev_file = file.name
    if fence or not out:
        raise GateFailedError("Empty prose or unmatched code fence.", code="INVALID_POLISHED_TEXT",
                              suggested_action="Check the polished files and re-prepare headings.")
    if pending_notes:
        notes.setdefault(len(out), []).extend(pending_notes)
    return out, seams, notes


def paragraphs(files: list[Path]) -> list[str]:
    """Only address blank-line boundaries outside fenced code. Never sort by text."""
    return _parse_blocks(files)[0]


def plan_input(state: WorkState, files: list[Path], raw: Path) -> str:
    if state.progress()["pending"]:
        raise GateFailedError("Some polished blocks are missing or stale.", code="INCOMPLETE_POLISHED_CHUNKS",
                              suggested_action='Run ln_cli.py prepare --stages polish --pending before preparing headings.')
    parts, seams, notes = _parse_blocks(files)
    seam_map = {idx: (prev_name, curr_name) for idx, prev_name, curr_name in seams}
    rendered: list[str] = []
    for i, text in enumerate(parts, 1):
        prefix: list[str] = []
        if i in seam_map:
            prev_name, curr_name = seam_map[i]
            prefix.append(f"<!-- === seam before p:{i}: {prev_name} -> {curr_name} === -->")
        if i in notes:
            prefix.extend(notes[i])
        prefix.append(f"<!-- p:{i} -->")
        prefix.append(text)
        rendered.append("\n".join(prefix))
    annotated = "\n\n".join(rendered)
    raw.write_text(annotated + "\n", encoding="utf-8")
    fingerprint = digest(parts)
    if not state.plan or state.plan.get("source") != fingerprint:
        state.invalidate("headings.json")
    state.plan = {"source": fingerprint, "merged": False}
    reference = f"正文共 {len(parts)} 段。完整编号底稿位于 {raw}。"
    extra: list[str] = []
    if seams:
        seam_list = ", ".join(f"p:{idx}({prev}→{curr})" for idx, prev, curr in seams)
        extra.append(f"分块接缝段号（重点核对跨块未完句、重复与说话人归属）：{seam_list}")
    if notes:
        note_lines = [f"- p:{idx} {line}" for idx, lines_ in sorted(notes.items()) for line in lines_][:40]
        extra.append("临时要点标记（合并时脚本会自动移除）：\n" + "\n".join(note_lines))
    header = reference + ("\n" + "\n".join(extra) if extra else "")
    if len(annotated) <= 16000:
        return header + "\n\n" + annotated
    # Supply representative anchors, even near the end. All paragraphs remain addressable in the file.
    step = max(1, (len(parts) + 99) // 100)
    anchors = sorted(set(range(1, len(parts) + 1, step)) | {len(parts)})
    examples = "\n".join(f"p:{i} {' '.join(parts[i-1].split())[:80]}" for i in anchors)
    return header + "\n以下仅为定位摘录。分段阅读编号底稿，核对转折和接缝。可用未列出的段号。\n\n" + examples


def apply_plan(parts: list[str], plan: dict, *, verbatim: bool) -> str:
    if not isinstance(plan, dict) or set(plan) - {"headings", "edits", "join_before"}:
        raise ValueError("expected headings, edits and join_before only")
    headings = plan.get("headings")
    joins = plan.get("join_before", [])
    edits = plan.get("edits", [])
    if not isinstance(headings, list) or not headings or not isinstance(joins, list) or not isinstance(edits, list):
        raise ValueError("headings must be a non-empty array, edits and join_before must be arrays")
    titles: dict[int, str] = {}
    last, previous_level = 0, 1
    for row in headings:
        if not isinstance(row, dict) or set(row) != {"before", "level", "title"}:
            raise ValueError("each heading requires before, level and title")
        index, level, title = row["before"], row["level"], row["title"]
        if type(index) is not int or not last < index <= len(parts) or (not last and index != 1):
            raise ValueError("start at paragraph 1, then use increasing, distinct paragraph numbers")
        if type(level) is not int or not 2 <= level <= min(4, previous_level + 1):
            raise ValueError(f"invalid heading level at p:{index}")
        if (not isinstance(title, str) or not title.strip() or len(title.splitlines()) != 1
                or title.lstrip().startswith("#") or "<!--" in title):
            raise ValueError(f"invalid title at p:{index}")
        titles[index] = "#" * level + " " + title.strip()
        last, previous_level = index, level

    if verbatim and edits:
        raise ValueError("inline-raw forbids text replacements")
    updated = list(parts)
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"paragraph", "old", "new"}:
            raise ValueError("each local edit requires paragraph, old and new")
        i, old, new = edit["paragraph"], edit["old"], edit["new"]
        if (type(i) is not int or not 1 <= i <= len(parts)
                or not isinstance(old, str) or not isinstance(new, str)
                or not old or max(len(old), len(new)) > 200
                or any(c in old + new for c in ("\n", "\r", "<!--"))
                or updated[i-1].count(old) != 1):
            raise ValueError(f"edit at {i!r} must match a unique short span")
        updated[i-1] = updated[i-1].replace(old, new, 1)
        if not updated[i-1].strip():
            raise ValueError(f"cannot remove paragraph {i}")
    for i in joins:
        if type(i) is not int or not 2 <= i <= len(parts) or i in titles:
            raise ValueError(f"cannot join before {i!r}")
        if any("\n" in p or _NON_PROSE.match(p) for p in updated[i-2:i]):
            raise ValueError(f"only join plain prose at p:{i}")
    joined = set(joins)
    lines = []
    for i, text in enumerate(updated, 1):
        if i in titles:
            lines.append(titles[i])
        if i in joined:
            sep = " " if _needs_space(lines[-1], text) else ""
            lines[-1] += sep + text
        else:
            lines.append(text)
    return "\n\n".join(lines) + "\n"


def merge_plan(ws: Workspace) -> dict:
    state = WorkState(ws)
    state.require_ready()
    state.refresh()
    state.save()
    work = state.work
    path = work / "headings.json"
    body = work / "body.md"
    state.check(path)
    if not state.plan or not path.is_file() or state.progress()["pending"]:
        raise GateFailedError("Missing plan or incomplete polished files.", code="MERGE_NOT_READY",
                              suggested_action=f'Run ln_cli.py status "{ws.root}" and finish headings --heading-plan.')
    parts = paragraphs(polished_files_for_work(work))
    if digest(parts) != state.plan["source"]:
        raise GateFailedError("Polished text changed after plan preparation.", code="STALE_HEADING_PLAN",
                              suggested_action=f'Run ln_cli.py prepare "{ws.root}" --stages headings --heading-plan.')
    try:
        plan = json.loads(path.read_text(encoding="utf-8-sig"))
        result = apply_plan(parts, plan, verbatim=ws.read_manifest().get("profile") == "inline-raw")
    except ValueError as exc:
        raise GateFailedError(f"Invalid {path}: {exc}", code="INVALID_HEADING_PLAN",
                              suggested_action=f'Correct work/headings.json, then run ln_cli.py merge "{ws.root}".') from exc
    previous = file_hash(body)
    backup = None
    if previous and previous != state.options.get("generated_body") and body.read_text(encoding="utf-8-sig") != result:
        backup = work / f"body.previous-{previous[:16]}.md"
        if not backup.exists():
            shutil.copy2(body, backup)
    tmp = body.with_suffix(".md.tmp")
    tmp.write_text(result, encoding="utf-8")
    tmp.replace(body)
    state.options["generated_body"] = file_hash(body)
    state.plan.update(merged=True, plan_hash=file_hash(path))
    state.refresh()
    state.save()
    ws.record_stage("merge", "done", artifact_path=body, details={"paragraphs": len(parts)})
    return {"workspace": str(ws.root), "body_path": str(body), "paragraphs": len(parts),
            "headings": len(plan["headings"]), "backup": str(backup) if backup else None}
