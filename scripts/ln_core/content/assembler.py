"""Deterministic Markdown assembler — guarantees four-layer zone isolation, verbatim comments, and clean callouts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..errors import GateFailedError
from ..models import CommentItem
from ..workspace import Workspace
from .progress import read_catalog, read_selection

CALLOUT_TAG_RE = re.compile(r"> \[!(?:note|info|warning|tip|important|caution)\]", re.IGNORECASE)
POLISHED_NUM_RE = re.compile(r"polished-(\d+)\.md$")
ZONE_MARKER_LINE_RE = re.compile(r"^\s*<!--\s*ln:zone=(?:front|body|comments|analysis)\s*-->\s*$")
FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
YAML_KV_LINE_RE = re.compile(r"^[A-Za-z0-9_-]+\s*:")


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.strip()
    return len(stripped) >= fence_len and set(stripped) == {fence_char}


def _strip_bom_and_crlf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n")


def normalize_standalone_callouts(text: str) -> str:
    """Lift inline `...text> [!note]` callouts onto their own paragraph line without touching code or indented quotes."""
    normalized = _strip_bom_and_crlf(text)
    out: list[str] = []
    fence_char = ""
    fence_len = 0

    for line in normalized.splitlines():
        if fence_char:
            if _is_closing_fence(line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
            out.append(line)
            continue

        fm = FENCE_OPEN_RE.match(line)
        if fm:
            marker, rest = fm.group(1), fm.group(2)
            # Only open a fence if closing ticks are not on the same line (ignore inline ```code```)
            if marker[0] not in rest:
                fence_char = marker[0]
                fence_len = len(marker)
                out.append(line)
                continue

        # Scan outside inline backtick spans for callout markers preceded by actual prose text
        result_parts: list[str] = []
        i = 0
        n = len(line)
        in_tick_len = 0
        while i < n:
            if line[i] == "`":
                j = i
                while j < n and line[j] == "`":
                    j += 1
                run = j - i
                if in_tick_len == 0:
                    in_tick_len = run
                elif run == in_tick_len:
                    in_tick_len = 0
                result_parts.append(line[i:j])
                i = j
                continue

            if in_tick_len == 0 and line[i] == ">":
                cm = CALLOUT_TAG_RE.match(line, i)
                if cm:
                    prefix = "".join(result_parts)
                    # Lift ONLY when preceded by non-whitespace, non-quote prose on the same line
                    if prefix.strip() and not prefix.rstrip().endswith(">"):
                        result_parts = [prefix.rstrip(), "\n\n", cm.group(0)]
                        i = cm.end()
                        continue

            result_parts.append(line[i])
            i += 1
        out.append("".join(result_parts))

    return "\n".join(out) + ("\n" if normalized.endswith("\n") else "")


def _strip_zone_markers(text: str) -> str:
    """Remove any existing `<!-- ln:zone=... -->` lines outside code fences for idempotent assembly."""
    out: list[str] = []
    fence_char = ""
    fence_len = 0
    for line in _strip_bom_and_crlf(text).splitlines():
        if fence_char:
            if _is_closing_fence(line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
            out.append(line)
            continue
        fm = FENCE_OPEN_RE.match(line)
        if fm and fm.group(1)[0] not in fm.group(2):
            fence_char = fm.group(1)[0]
            fence_len = len(fm.group(1))
            out.append(line)
            continue
        if ZONE_MARKER_LINE_RE.match(line):
            continue
        out.append(line)
    return "\n".join(out).strip()


def _detect_frontmatter_end(lines: list[str]) -> int:
    """Return closing `---` line index only for valid YAML frontmatter at line 0, else -1."""
    if not lines or lines[0].strip() != "---":
        return -1
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            interior = lines[1:idx]
            has_kv = any(YAML_KV_LINE_RE.match(ln.strip()) for ln in interior)
            has_heading = any(ln.lstrip().startswith("#") for ln in interior)
            if has_kv and not has_heading:
                return idx
            return -1
    return -1


def _strip_edge_hr(
    text: str,
    *,
    strip_leading: bool = False,
    strip_trailing: bool = False,
    preserve_frontmatter: bool = False,
) -> str:
    """Strip redundant leading/trailing standalone `---` rules; only preserve YAML frontmatter when requested."""
    lines = _strip_bom_and_crlf(text).splitlines()
    fm_end = _detect_frontmatter_end(lines) if preserve_frontmatter else -1

    if strip_leading:
        start = 0
        while start < len(lines) and (not lines[start].strip() or lines[start].strip() == "---"):
            if start == 0 and fm_end != -1:
                break
            start += 1
        lines = lines[start:]
        if fm_end != -1:
            fm_end -= start

    if strip_trailing:
        end = len(lines) - 1
        while end > fm_end and (not lines[end].strip() or lines[end].strip() == "---"):
            end -= 1
        lines = lines[: end + 1]

    return "\n".join(lines).strip()


def _resolve_comments(
    comments: list[CommentItem],
    selection: dict[str, Any],
    *,
    max_items: int = 20,
) -> tuple[list[tuple[CommentItem, dict[str, Any]]], list[str]]:
    by_rpid = {c.rpid: c for c in comments}
    selected_entries = list(selection.get("selected") or [])[:max_items]
    resolved: list[tuple[CommentItem, dict[str, Any]]] = []
    missing_rpids: list[str] = []
    seen: set[str] = set()
    for entry in selected_entries:
        rpid = str(entry.get("rpid", ""))
        if rpid in seen:
            continue
        seen.add(rpid)
        if rpid not in by_rpid:
            if rpid:
                missing_rpids.append(rpid)
            continue
        resolved.append((by_rpid[rpid], entry))
    resolved.sort(key=lambda pair: pair[0].likes, reverse=True)
    return resolved, missing_rpids


def render_comments_section(
    comments: list[CommentItem],
    selection: dict[str, Any],
    *,
    platform: str = "平台",
    max_items: int = 20,
) -> str:
    """Render `## 评论区精选` deterministically using verbatim text from `comments.json`."""
    resolved, _ = _resolve_comments(comments, selection, max_items=max_items)
    synthesis = str(selection.get("synthesis") or "").strip()

    lines: list[str] = [
        "## 评论区精选",
        "",
        "> [!note] 评论说明",
        f"> 以下为 {platform} 评论区高赞评论摘录（共 {len(resolved)} 条，至多 {max_items} 条），属于观众观点，不代表事实结论，也不代表本笔记立场；仅用于展示视频引发的讨论语境，与视频论点互相印证、深化或反驳。",
        "",
        "### 精选评论原文（按点赞数降序）",
        "",
    ]

    for comment, entry in resolved:
        clean_author = comment.author.strip().lstrip("@") or "匿名用户"
        summary_title = str(entry.get("summary_title") or f"{clean_author} 的观点").strip()
        likes_label = f"{comment.likes} 赞" if comment.likes else "热评"
        lines.append(f"**{summary_title}（{likes_label} · @{clean_author}）**")
        for raw_line in comment.text.strip().splitlines():
            lines.append(f"> {raw_line.rstrip()}")
        note = str(entry.get("note") or "").strip()
        if note:
            lines.append(f"> [注] {note}")
        lines.append("")

    if synthesis:
        lines.extend(["### 评论综合总结", "", synthesis, ""])

    return "\n".join(lines).strip()


def polished_files_for_work(
    work_dir: Path, warnings: list[str | dict[str, Any]] | None = None,
) -> list[Path]:
    """Ignore outputs from previous chunk layouts. Keep legacy workspaces readable."""
    directory = work_dir / "polished"
    manifest = work_dir / "chunks" / "chunks_manifest.json"
    if not manifest.exists():
        paths = [p for p in directory.glob("polished-*.md") if POLISHED_NUM_RE.fullmatch(p.name)]
        return sorted(paths, key=lambda p: int(p.stem.split("-")[1]))
    chunks = read_catalog(manifest)
    expected = [directory / f"polished-{int(c['index']):02d}.md" for c in chunks]
    present, missing = [], []
    for path in expected:
        if path.is_file() and path.read_text(encoding="utf-8").strip():
            present.append(path)
        else:
            missing.append(path.name)
    if warnings is not None and missing:
        warnings.append({"code": "INCOMPLETE_POLISHED_CHUNKS", "files": missing,
                         "message": "有分片尚未写入或内容为空，合并前请核实进度。"})
    return present


def assemble_workspace_draft(
    workspace: Workspace,
    *,
    body_heading: str = "## 视频内容整理",
    body_heading_aliases: list[str] | None = None,
    body_uses_h2: bool = True,
    max_comments: int = 20,
    output_path: Path | None = None,
    use_body_file: bool = True,
    use_selection: bool = True,
) -> dict[str, Any]:
    """Assemble `front.md` + `body` + optional `comments` + `back.md` into `output/draft.md`.

    Guarantees:
    - Four-layer zone isolation via invisible HTML anchors (`<!-- ln:zone=body|comments|analysis -->`)
    - Exact zone order: Front -> Body -> Comments (if selected) -> Deep Analysis
    - In v4 adaptive mode (`body_uses_h2=True`), body chapters start directly with semantic `##` H2
    - Verbatim comment injection directly from `meta/comments.json`
    - Standalone callout lines & atomic disk write with readback verification
    """
    work_dir = workspace.root / "work"
    front_path = work_dir / "front.md"
    back_path = work_dir / "back.md"
    body_single_path = work_dir / "body.md"
    polished_dir = work_dir / "polished"
    selected_comments_path = work_dir / "selected_comments.json"

    if not front_path.exists() or not front_path.read_text(encoding="utf-8").strip():
        raise GateFailedError(
            f"Missing or empty required slot file: {front_path}",
            code="MISSING_FRONT_SLOT",
            suggested_action=f'Run `ln_cli.py prepare "{workspace.root}" --stages front` and write `work/front.md` first.',
        )

    # Resolve body content (prefer single body.md if present, else numerically sorted polished-NN.md)
    body_parts: list[str] = []
    used_body_files: list[str] = []
    warnings: list[str | dict[str, Any]] = []
    if use_body_file and body_single_path.exists() and body_single_path.read_text(encoding="utf-8").strip():
        body_parts.append(body_single_path.read_text(encoding="utf-8").strip())
        used_body_files.append(str(body_single_path))
    else:
        polished_files = polished_files_for_work(work_dir, warnings)
        if not polished_files:
            raise GateFailedError(
                f"No body content found (neither {body_single_path} nor {polished_dir}/polished-*.md).",
                code="MISSING_BODY_SLOT",
                suggested_action=(
                    f'Write `work/body.md` (long flow) or `work/polished/polished-01.md` (short flow) '
                    f'under "{workspace.root}" before running `assemble`.'
                ),
            )
        if len(polished_files) > 1:
            warnings.append(
                f"检测到 {len(polished_files)} 个 polished-NN.md 直接拼装且缺少 `work/body.md`；"
                "请先执行 `prepare --stages headings`，通读后将带标题的正文写入 `work/body.md`，再运行 assemble。"
            )
        for pf in polished_files:
            txt = pf.read_text(encoding="utf-8").strip()
            if txt:
                body_parts.append(txt)
                used_body_files.append(str(pf))

    front_text = _strip_edge_hr(
        _strip_zone_markers(front_path.read_text(encoding="utf-8")),
        strip_trailing=True,
        preserve_frontmatter=True,
    )
    body_text = _strip_edge_hr(
        _strip_zone_markers("\n\n".join(body_parts)),
        strip_leading=True,
        strip_trailing=True,
        preserve_frontmatter=False,
    )

    accepted_body_headings = list(dict.fromkeys([body_heading, *(body_heading_aliases or [])]))
    body_lines = body_text.splitlines()
    first_body_line = body_lines[0].strip() if body_lines else ""
    if not body_uses_h2:
        if first_body_line not in accepted_body_headings:
            meta_for_heading = workspace.load_meta()
            chosen_heading = body_heading
            if (
                meta_for_heading
                and meta_for_heading.source_type in ("web", "text")
                and body_heading == "## 视频内容整理"
                and "## 内容整理" in accepted_body_headings
            ):
                chosen_heading = "## 内容整理"
            body_text = f"{chosen_heading}\n\n{body_text}"
        body_block = f"<!-- ln:zone=body -->\n\n{body_text}"
    else:
        if first_body_line in accepted_body_headings:
            warnings.append(
                f"正文首行包含旧版包装标题 `{first_body_line}`；v4 模式下正文建议直接以语义 `##` 大章开头。"
            )
            body_block = f"<!-- ln:zone=body -->\n\n{body_text}"
        else:
            body_block = f"---\n\n<!-- ln:zone=body -->\n\n{body_text}"

    sections: list[str] = [front_text, body_block]

    # Optional verbatim comments section (guaranteed H2 BEFORE Deep Analysis!)
    comments_count = 0
    if use_selection and selected_comments_path.exists():
        comments = workspace.load_comments()
        selection = read_selection(selected_comments_path)
        resolved, missing_rpids = _resolve_comments(comments, selection, max_items=max_comments)
        if missing_rpids:
            warnings.append(
                f"`selected_comments.json` 中有 {len(missing_rpids)} 条 rpid 未在 `meta/comments.json` 中命中，已跳过：{', '.join(missing_rpids[:5])}"
            )
        meta = workspace.load_meta()
        platform_label = meta.platform if meta else "平台"
        comments_md = render_comments_section(
            comments, selection, platform=platform_label, max_items=max_comments
        )
        comments_count = len(resolved)
        sections.append(f"<!-- ln:zone=comments -->\n\n{comments_md}")

    if back_path.exists() and back_path.read_text(encoding="utf-8").strip():
        back_text = _strip_edge_hr(
            _strip_zone_markers(back_path.read_text(encoding="utf-8")),
            strip_leading=True,
            preserve_frontmatter=False,
        )
        sections.append(f"---\n\n<!-- ln:zone=analysis -->\n\n{back_text}")

    assembled = normalize_standalone_callouts("\n\n".join(s for s in sections if s).strip() + "\n")

    target = output_path or workspace.draft_path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".md.tmp")
    tmp.write_text(assembled, encoding="utf-8")
    tmp.replace(target)

    # Readback verification against silent truncation
    readback = target.read_text(encoding="utf-8")
    if len(readback) != len(assembled):
        raise GateFailedError(
            f"Readback length mismatch on {target}: wrote {len(assembled)} chars, read {len(readback)}.",
            code="ASSEMBLE_READBACK_MISMATCH",
            suggested_action="Check disk space and file permissions on the workspace directory, then rerun `assemble`.",
        )

    workspace.record_stage(
        "assemble",
        "done",
        artifact_path=target,
        artifact_key="draft",
        details={
            "chars": len(readback),
            "lines": readback.count("\n"),
            "body_files": len(used_body_files),
            "body_uses_h2": body_uses_h2,
            "comments_selected": comments_count,
        },
    )
    return {
        "draft_path": str(target),
        "chars": len(readback),
        "lines": readback.count("\n"),
        "body_files": used_body_files,
        "body_uses_h2": body_uses_h2,
        "comments_selected": comments_count,
        "warnings": warnings,
    }
