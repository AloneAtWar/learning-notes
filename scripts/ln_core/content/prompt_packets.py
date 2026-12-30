"""PromptPacketBuilder — prepares self-contained prompt packets for the host Agent.

Scripts NEVER call external LLM APIs: in an Agent Skill, the host Agent (and its
subagents) owns all semantic reasoning and writing. Scripts only assemble clean,
deterministic inputs/prompts and later validate/assemble/publish the Agent's outputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ..config import AppConfig
from ..errors import ConfigOrAuthError, GateFailedError
from ..models import MediaMeta, TranscriptDoc
from ..sinks.base import parse_frontmatter
from ..sinks.obsidian_git import sanitize_filename
from ..workspace import Workspace, sha256_file
from .progress import WorkState, read_catalog, read_selection
from .merge import plan_input
from .assembler import polished_files_for_work
from .chunker import JSON_FENCE_RE, prepare_chunks
from .glossary import Glossary
from .profiles import PromptComposer

HEADING_LINE_RE = re.compile(r"^#{1,6}\s+")
CALLOUT_HEADER_RE = re.compile(r"^>\s*\[!(info|note|warning|tip|important|caution)\][+-]?\s*(.*)$", re.I)
BOOK_TITLE_RE = re.compile(r"《([^《》\n]{2,48})》")
ITALIC_LATIN_TITLE_RE = re.compile(r'(?<!\*)\*([A-Z][A-Za-z0-9:,\'’"&\-–—.?/ ]{5,120})\*(?!\*)')
PAREN_SEGMENT_RE = re.compile(r"（[^（）]*）|\([^()]*\)")
PROSE_STATUTE_TITLE_RE = re.compile(r"^(?:.{1,8}(?:法|条例|条约|公约|宪章|修正案)|马约|宪法)$")
FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
TRANSCRIPT_EXCERPT_LIMIT = 6000
OUTLINE_INLINE_LIMIT = 36000
BODY_CALLOUT_DIGEST_LIMIT = 2800
COMMENTS_DIGEST_LIMIT = 2800
RELATED_DIGEST_LIMIT = 3600
SHOWNOTES_INLINE_LIMIT = 3000
LEGACY_ANALYSIS_BUCKETS = {
    "总体评价",
    "背景信息补充",
    "延伸扩展讨论",
    "相关阅读与延伸资源",
    "亮点",
    "不足与盲点",
}
READING_HEADING_KEYWORDS = (
    "相关阅读",
    "延伸资源",
    "延伸文献",
    "一手文献",
    "延伸参考",
    "延伸阅读",
    "推荐阅读",
    "参考资料",
)


def _is_reading_list_heading(title: str) -> bool:
    t = title.strip()
    return any(kw in t for kw in READING_HEADING_KEYWORDS)


def _extract_reading_resources(analysis_lines: list[str], reading_lines: list[str], limit: int = 15) -> list[str]:
    """Extract referenced books/papers/reports, prioritizing the dedicated reading-resources section."""
    resources: list[str] = []
    seen_norm: set[str] = set()

    def _add(item: str) -> None:
        cleaned = re.sub(r"\s+", " ", item).strip()
        if not cleaned or len(resources) >= limit:
            return
        norm = cleaned.strip("《》* ").lower()
        if not norm or norm in seen_norm:
            return
        seen_norm.add(norm)
        resources.append(cleaned)

    def _extract_titles_from_text(text: str, *, allow_plain_fallback: bool = False) -> None:
        found_any = False
        for b in BOOK_TITLE_RE.findall(text):
            _add(f"《{b.strip()}》")
            found_any = True
        # Extract English italic titles outside parenthetical translations/journal citations
        outside_parens = PAREN_SEGMENT_RE.sub(" ", text)
        for m in ITALIC_LATIN_TITLE_RE.finditer(outside_parens):
            _add(f"*{m.group(1).strip()}*")
            found_any = True
        if allow_plain_fallback and not found_any:
            cleaned_plain = re.sub(r"[`*]", "", text).strip()
            if len(cleaned_plain) >= 3:
                _add(cleaned_plain[:72])

    # Priority 1: Dedicated `### 相关阅读与延伸资源` / `### 值得对照阅读的一手文献` table & bullet lines
    for ln in reading_lines:
        st = ln.strip()
        if not st:
            continue
        if st.startswith("|") and st.count("|") >= 3:
            cells = [c.strip() for c in st.strip("|").split("|")]
            if len(cells) < 2:
                continue
            col1, col2 = cells[0], cells[1]
            # Skip table header & separator rows
            if re.fullmatch(r"[:\-\s]+", col1) or re.fullmatch(r"[:\-\s]+", col2):
                continue
            if any(h in col2 for h in ("作品", "资料", "书名")) and any(h in col1 for h in ("类别", "维度", "类型")):
                continue
            # Skip pure Obsidian wikilink rows (sibling notes are already listed at top level)
            if (
                "[[" in col2
                and "]]" in col2
                and not BOOK_TITLE_RE.search(col2)
                and not ITALIC_LATIN_TITLE_RE.search(col2)
            ):
                continue
            _extract_titles_from_text(col2, allow_plain_fallback=True)
        elif "[[" not in st:
            _extract_titles_from_text(st, allow_plain_fallback=False)

    # Priority 2: Fallback scan of analysis prose ONLY when dedicated reading section has <4 items,
    # filtering out short statute/treaty names (e.g., `《央行法》`, `《预算法》`, `《马约》`).
    if len(resources) < 4:
        reading_set = set(reading_lines)
        prose_lines = [ln for ln in analysis_lines if ln not in reading_set]
        for b in BOOK_TITLE_RE.findall("\n".join(prose_lines)):
            bt = b.strip()
            if PROSE_STATUTE_TITLE_RE.match(bt):
                continue
            _add(f"《{bt}》")

    return resources


def extract_related_notes_digest(
    related_dir: Path,
    *,
    exclude_title: str = "",
    exclude_source_id: str = "",
    exclude_url: str = "",
    limit: int = 5,
) -> str:
    """Scan sibling Markdown notes in `related_dir` and extract a compact digest for cross-note deduplication."""
    if not related_dir.exists() or not related_dir.is_dir():
        return ""

    md_files = sorted(
        (p for p in related_dir.glob("*.md") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    entries: list[str] = []
    norm_exclude_titles = {
        t.strip().lower()
        for t in (exclude_title, sanitize_filename(exclude_title) if exclude_title else "")
        if t and t.strip()
    }
    norm_exclude_id = exclude_source_id.strip()
    norm_exclude_url = exclude_url.strip()

    for md in md_files:
        if len(entries) >= limit:
            break
        if norm_exclude_titles and md.stem.strip().lower() in norm_exclude_titles:
            continue
        try:
            text = md.read_text(encoding="utf-8").lstrip("\ufeff").replace("\r\n", "\n")
        except Exception:
            continue

        fm = parse_frontmatter(text)
        fm_title = str(fm.get("title") or "").strip().lower()
        fm_ids = {str(fm.get(k) or "").strip() for k in ("videoId", "source_id") if fm.get(k)}
        fm_urls = {str(fm.get(k) or "").strip() for k in ("url", "sourceUrl") if fm.get(k)}
        if (
            (norm_exclude_titles and fm_title in norm_exclude_titles)
            or (norm_exclude_id and norm_exclude_id in fm_ids)
            or (norm_exclude_url and norm_exclude_url in fm_urls)
        ):
            continue

        raw_concepts = fm.get("concepts")
        concepts: list[str] = []
        if isinstance(raw_concepts, list):
            concepts = [str(c).strip() for c in raw_concepts if str(c).strip()]
        elif isinstance(raw_concepts, str) and raw_concepts.strip():
            # Fallback when PyYAML is absent and inline list `[a, b]` was parsed as string
            inner = raw_concepts.strip().strip("[]")
            concepts = [item.strip().strip('"\'') for item in inner.split(",") if item.strip().strip('"\'')]

        lines = text.splitlines()
        fm_end = -1
        if lines and lines[0].strip() == "---":
            for idx in range(1, len(lines)):
                if lines[idx].strip() == "---":
                    fm_end = idx
                    break

        # Extract analysis headings & referenced books/resources under `## 深度分析`
        body_lines = lines[fm_end + 1 :]
        in_analysis = False
        in_reading_sec = False
        fence_char = ""
        fence_len = 0
        analysis_topics: list[str] = []
        analysis_text_lines: list[str] = []
        reading_sec_lines: list[str] = []
        for ln in body_lines:
            if fence_char:
                st_f = ln.strip()
                if len(st_f) >= fence_len and set(st_f) == {fence_char}:
                    fence_char = ""
                    fence_len = 0
                continue
            fm_open = FENCE_OPEN_RE.match(ln)
            if fm_open and fm_open.group(1)[0] not in fm_open.group(2):
                fence_char = fm_open.group(1)[0]
                fence_len = len(fm_open.group(1))
                continue
            st = ln.lstrip()
            if st.startswith("## "):
                in_analysis = st.strip() == "## 深度分析"
                in_reading_sec = False
                continue
            if not in_analysis:
                continue
            analysis_text_lines.append(ln)
            m = re.match(r"^#{3,4}\s+(.+)$", st)
            if m:
                title = m.group(1).strip()
                if _is_reading_list_heading(title):
                    in_reading_sec = True
                else:
                    in_reading_sec = False
                    if title not in LEGACY_ANALYSIS_BUCKETS:
                        analysis_topics.append(title)
                continue
            if in_reading_sec:
                reading_sec_lines.append(ln)

        resources = _extract_reading_resources(analysis_text_lines, reading_sec_lines, limit=15)
        parts = [f"- **[[{md.stem}]]**"]
        if analysis_topics:
            parts.append("  - 已写分析焦点：" + "；".join(analysis_topics[:5]))
        if concepts:
            parts.append("  - 已有核心概念：" + "、".join(concepts[:6]))
        if resources:
            parts.append("  - 已引用书目与资料：" + "、".join(resources))
        entries.append("\n".join(parts))

    digest = "\n".join(entries).strip()
    if len(digest) > RELATED_DIGEST_LIMIT:
        digest = digest[:RELATED_DIGEST_LIMIT].rstrip() + "\n...（已截断）"
    return digest


def _extract_body_callout_digest(work_dir: Path, polished_files: list[Path], *, use_body: bool = True) -> str:
    """Extract compact digest of verification/note callouts already placed in body or polished chunks."""
    sources: list[Path] = []
    body_path = work_dir / "body.md"
    if use_body and body_path.exists() and body_path.stat().st_size > 0:
        sources = [body_path]
    elif polished_files:
        sources = polished_files
    if not sources:
        return ""

    blocks: list[str] = []
    for src in sources:
        lines = src.read_text(encoding="utf-8").lstrip("\ufeff").replace("\r\n", "\n").splitlines()
        fence_char = ""
        fence_len = 0
        i = 0
        while i < len(lines):
            ln = lines[i]
            if fence_char:
                st_f = ln.strip()
                if len(st_f) >= fence_len and set(st_f) == {fence_char}:
                    fence_char = ""
                    fence_len = 0
                i += 1
                continue
            fm_open = FENCE_OPEN_RE.match(ln)
            if fm_open and fm_open.group(1)[0] not in fm_open.group(2):
                fence_char = fm_open.group(1)[0]
                fence_len = len(fm_open.group(1))
                i += 1
                continue
            m = CALLOUT_HEADER_RE.match(ln.lstrip())
            if m:
                ctype = m.group(1).lower()
                title = m.group(2).strip()
                if "评论说明" in title:
                    i += 1
                    continue
                detail_lines: list[str] = []
                i += 1
                while i < len(lines) and lines[i].lstrip().startswith(">"):
                    clean = lines[i].lstrip()[1:].strip()
                    if clean and len(detail_lines) < 2:
                        detail_lines.append(clean[:160])
                    i += 1
                summary = f"- `[{ctype}]` {title}" if title else f"- `[{ctype}]`"
                if detail_lines:
                    summary += "：" + " ".join(detail_lines)
                blocks.append(summary)
                continue
            i += 1

    if not blocks:
        return ""
    digest = "\n".join(blocks)
    if len(digest) > BODY_CALLOUT_DIGEST_LIMIT:
        digest = digest[:BODY_CALLOUT_DIGEST_LIMIT].rstrip() + "\n...（更多核验请直接读 `work/body.md`）"
    return digest


@dataclass
class PromptPacket:
    task_id: str
    stage: str
    prompt_path: str
    target_path: str
    expected_format: str = "markdown"  # markdown | json
    shared_prompt_path: str | None = None
    prompt_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["shared_prompt_path"] is None:
            del d["shared_prompt_path"]
        if d["prompt_text"] is None:
            del d["prompt_text"]
        return d


@dataclass
class StagePromptPlan:
    stage: str
    packets: list[PromptPacket] = field(default_factory=list)
    warnings: list[str | dict[str, Any]] = field(default_factory=list)
    body_raw_path: str | None = None
    indexed_transcript_path: str | None = None
    shared_prompt_path: str | None = None
    shared_prompt_rev: str | None = None
    shared_prompt_text: str | None = None
    needs_headings: bool = False
    progress: dict | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "stage": self.stage,
            "count": len(self.packets),
            "packets": [p.to_dict() for p in self.packets],
        }
        if self.stage == "polish":
            d["needs_headings"] = self.needs_headings
        if self.body_raw_path:
            d["body_raw_path"] = self.body_raw_path
        if self.indexed_transcript_path:
            d["indexed_transcript_path"] = self.indexed_transcript_path
        if self.shared_prompt_path:
            d["shared_prompt_path"] = self.shared_prompt_path
        if self.shared_prompt_rev:
            d["shared_prompt_rev"] = self.shared_prompt_rev
        if self.shared_prompt_text is not None:
            d["shared_prompt_text"] = self.shared_prompt_text
        if self.warnings:
            d["warnings"] = self.warnings
        return d


class PromptPacketBuilder:
    """Renders stage prompt packets combining base-rules, profile, mixins, glossary, and workspace data."""

    VALID_STAGES = ("outline", "polish", "headings", "comments", "front", "back")

    def __init__(
        self,
        config: AppConfig,
        workspace: Workspace,
        *,
        profile_name: str | None = None,
        mixins: list[str] | None = None,
        glossary: Glossary | None = None,
        focus: list[str] | None = None,
        related_dir: Path | str | None = None,
        state: WorkState | None = None,
        pending: bool = False,
        limit: int | None = None,
        heading_plan: bool = False,
    ) -> None:
        self.config = config
        self.workspace = workspace
        self.state = state or WorkState(workspace)
        self.pending = pending
        self.limit = limit
        self.heading_plan = heading_plan
        self.composer = PromptComposer(config)
        self.profile_name = profile_name or str(config.get("content", "default_profile", default="full-polish"))
        self.profile = self.composer.load_profile(self.profile_name)
        self.mixins = list(mixins or [])
        self.glossary = glossary or Glossary()
        self.focus = [f.strip() for f in (focus or []) if f and f.strip()]
        self.related_dir = Path(related_dir).expanduser().resolve() if related_dir else None

    def _require_meta_and_transcript(self) -> tuple[MediaMeta, TranscriptDoc]:
        meta = self.workspace.load_meta()
        doc = self.workspace.load_transcript()
        if meta is None or doc is None:
            raise ConfigOrAuthError(
                f"Workspace {self.workspace.root} is missing meta or canonical transcript.",
                code="WORKSPACE_INCOMPLETE",
                suggested_action="Run `ln_cli.py fetch` (and `transcribe` if needed) first.",
            )
        return meta, doc

    def _estimate_transcript_chars(self, doc: TranscriptDoc) -> int:
        return sum(len(s.text.strip()) for s in doc.segments)

    def _outline_text(self) -> str:
        """Use the chosen outline in every writing stage, even when stored outside work/."""
        work_dir = self.workspace.root / "work"
        details = self.workspace.read_manifest()["stages"].get("chunk", {}).get("details", {})
        mode = self.state.outline_mode(details)
        if mode == "off":
            return ""
        paths = [work_dir / "outline.md", work_dir / "outline.json"]
        if mode == "explicit":
            paths = [Path(details["outline_source"])]
        for path in paths:
            if path.is_file() and not (path.is_relative_to(self.workspace.root) and self.state.stale(path)):
                text = path.read_text(encoding="utf-8-sig").strip()
                if text:
                    # Keep prose separate from slicing hints. Legacy JSON-only outlines still work.
                    prose = JSON_FENCE_RE.sub(
                        lambda m: "" if re.search(r'"start_(?:seg_)?id"\s*:', m[1]) else m[0], text
                    ).strip()
                    return prose or text
        return ""

    @staticmethod
    def _contains_markdown_heading(text: str) -> bool:
        in_fence = False
        for line in text.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if not in_fence and HEADING_LINE_RE.match(stripped):
                return True
        return False

    def prepare_stages(
        self,
        stages: list[str],
        *,
        inline_text: bool = False,
        allow_missing_outline: bool = False,
    ) -> list[StagePromptPlan]:
        if not stages:
            raise ConfigOrAuthError("Empty stage list.", code="UNKNOWN_STAGE",
                                    suggested_action="Select at least one stage with --stages.")
        for st in stages:
            if st not in self.VALID_STAGES:
                raise ConfigOrAuthError(
                    f"Unknown stage '{st}'. Valid stages: {', '.join(self.VALID_STAGES)}",
                    code="UNKNOWN_STAGE",
                    suggested_action=f"Pass one or more of: {', '.join(self.VALID_STAGES)}.",
                )

        if "polish" in stages and not self._outline_text():
            chunk_details = self.workspace.read_manifest().get("stages", {}).get("chunk", {}).get("details", {})
            outline_opted_out = allow_missing_outline or chunk_details.get("outline_mode") == "off"
            _, doc = self._require_meta_and_transcript()
            threshold = self.config.long_form_threshold()
            if self._estimate_transcript_chars(doc) > threshold and not outline_opted_out:
                raise ConfigOrAuthError(
                    "长文写作需要先通读原文并写出语义大纲。可以只用自然语言，无需填写片段区间。",
                    code="OUTLINE_BEFORE_POLISH_REQUIRED",
                    suggested_action=(
                        f'请分步执行：1) `ln_cli.py prepare "{self.workspace.root}" --stages outline` 并写出语义大纲 `work/outline.md`；'
                        f'2) `ln_cli.py chunk "{self.workspace.root}"`；'
                        f'3) `ln_cli.py prepare "{self.workspace.root}" --stages polish`（确需跳过大纲可加 `--allow-no-outline`）。'
                    ),
                )

        # Heading placement depends on the completed prose.
        if "polish" in stages and "headings" in stages:
            raise ConfigOrAuthError(
                "禁止在 `work/polished/polished-NN.md` 尚未产出前将 `polish` 与 `headings` 合并执行。",
                code="POLISH_BEFORE_HEADINGS_REQUIRED",
                suggested_action=(
                    f'请先执行 `ln_cli.py prepare "{self.workspace.root}" --stages polish` 并写出全部 `polished-NN.md`，'
                    f'再执行 `ln_cli.py prepare "{self.workspace.root}" --stages headings`。'
                ),
            )

        plans: list[StagePromptPlan] = []
        for st in stages:
            handler = getattr(self, f"_prepare_{st}")
            plans.append(handler(inline_text=inline_text))
        return plans

    def _shownotes_block(self, *, heading: str = "### 节目 Shownotes / 简介参考（含时间轴、嘉宾与专名，仅作背景校对；正文仍以口播转录为准）") -> str:
        raw = self.workspace.load_shownotes()
        if not raw:
            return ""
        if len(raw) > SHOWNOTES_INLINE_LIMIT:
            excerpt = raw[:SHOWNOTES_INLINE_LIMIT].rstrip()
            return (
                f"{heading}\n"
                f"（完整文本见 `{self.workspace.shownotes_path}`，以下为前 {SHOWNOTES_INLINE_LIMIT} 字）\n"
                f"```text\n{excerpt}\n...\n```"
            )
        return f"{heading}\n```text\n{raw}\n```"

    def _emit_shared_polish_context(
        self,
        *,
        meta: MediaMeta,
        chunk_total: int,
        system_prompt: str,
        outline_text: str,
    ) -> tuple[Path, str, str]:
        prompts_dir = self.workspace.root / "work" / "prompts"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        shared_path = prompts_dir / "polish.shared.md"
        body = self.composer.build_polish_shared_context(
            meta=meta,
            chunk_total=chunk_total,
            system_prompt=system_prompt,
            outline_text=outline_text,
        )
        shownotes = self._shownotes_block()
        if shownotes:
            body = f"{body}\n\n---\n\n{shownotes}"
        rev = hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]
        mixins_str = ", ".join(self.mixins) if self.mixins else "none"
        outline_status = "active" if outline_text.strip() else "none"
        shared_md = (
            f"# Shared Context: polish\n\n"
            f"- **Stage**: `polish`\n"
            f"- **Profile**: `{self.profile_name}`\n"
            f"- **Mixins**: `{mixins_str}`\n"
            f"- **Outline**: `{outline_status}`\n"
            f"- **Revision**: `{rev}`\n\n"
            f"---\n\n"
            f"{body}\n"
        )
        shared_path.write_text(shared_md, encoding="utf-8")
        self.workspace.logger.info(
            "prepare",
            "Prepared shared polish context",
            shared_prompt_path=str(shared_path),
            revision=rev,
        )
        return shared_path, rev, shared_md

    def _emit_packet(
        self,
        *,
        task_id: str,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        target_path: Path,
        expected_format: str = "markdown",
        inline_text: bool = False,
        shared_prompt_path: Path | None = None,
        shared_rev: str | None = None,
        has_outline: bool = False,
    ) -> PromptPacket:
        prompts_dir = self.workspace.root / "work" / "prompts"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = prompts_dir / f"{task_id}.prompt.md"
        if shared_prompt_path is not None:
            scope_note = (
                "共用写作规则、模式、词表与当前有效大纲"
                if has_outline
                else "共用写作规则、模式与词表（当前未启用大纲）"
            )
            rev_badge = f" (`rev: {shared_rev}`)" if shared_rev else ""
            packet_md = (
                f"# Task: {task_id}\n\n"
                f"- **Stage**: `{stage}`\n"
                f"- **Profile**: `{self.profile_name}`\n"
                f"- **Shared Context**: `{shared_prompt_path}`{rev_badge}\n"
                f"- **Target Output File**: `{target_path}`\n"
                f"- **Expected Format**: `{expected_format}`\n\n"
                f"> {scope_note}见上方 `Shared Context`。同一会话连续写作且 `rev` 未变时可复用已读材料；"
                f"换会话或 `rev` 变化时须先读取该文件。本块只向目标文件写入无标题正文。\n\n"
                f"---\n\n"
                f"## Source Input\n\n"
                f"{user_prompt.strip()}\n"
            )
        else:
            packet_md = (
                f"# Task: {task_id}\n\n"
                f"- **Stage**: `{stage}`\n"
                f"- **Profile**: `{self.profile_name}`\n"
                f"- **Target Output File**: `{target_path}`\n"
                f"- **Expected Format**: `{expected_format}`\n\n"
                f"---\n\n"
                f"## Rules & Style Instructions\n\n"
                f"{system_prompt.strip()}\n\n"
                f"---\n\n"
                f"## Source Input\n\n"
                f"{user_prompt.strip()}\n"
            )
        prompt_path.write_text(packet_md, encoding="utf-8")
        self.workspace.logger.info(
            "prepare",
            f"Prepared prompt packet {task_id}",
            prompt_path=str(prompt_path),
            target_path=str(target_path),
        )
        return PromptPacket(
            task_id=task_id,
            stage=stage,
            prompt_path=str(prompt_path),
            target_path=str(target_path),
            expected_format=expected_format,
            shared_prompt_path=str(shared_prompt_path) if shared_prompt_path is not None else None,
            prompt_text=packet_md if inline_text else None,
        )

    def _instructions(self, stage: str) -> str:
        return self.composer.build_system_prompt(
            self.profile, mixins=self.mixins, glossary=self.glossary, schema_stage=stage,
            heading_plan=self.heading_plan,
        )

    def _prepare_outline(self, *, inline_text: bool = False) -> StagePromptPlan:
        meta, doc = self._require_meta_and_transcript()
        target = self.workspace.root / "work" / "outline.md"
        sys_prompt = self._instructions("outline")
        transcript_lines = [f"[{s.id}] {s.text}" for s in doc.segments]
        transcript_text = "\n".join(transcript_lines)
        focus_block = (
            "### 用户指定的关注焦点（规划大纲时确保相关片段归属清晰）\n"
            + "\n".join(f"- {item}" for item in self.focus)
            + "\n\n"
            if self.focus
            else ""
        )
        outline_warnings: list[str | dict[str, Any]] = []
        indexed_path_str: str | None = None
        if len(transcript_text) <= OUTLINE_INLINE_LIMIT:
            transcript_block = (
                "### 完整索引转录\n"
                f"以下为完整带编号原文（共 {len(transcript_text)} 字，{len(doc.segments)} 段）。"
                "请完整通读至末段后再规划 `work/outline.md`。\n"
                f"```text\n{transcript_text}\n```"
            )
        else:
            indexed_path = self.workspace.root / "work" / "transcript.indexed.txt"
            indexed_path.parent.mkdir(parents=True, exist_ok=True)
            indexed_path.write_text(transcript_text + "\n", encoding="utf-8")
            indexed_path_str = str(indexed_path)
            preview = transcript_text[:1500].strip()
            outline_warnings.append(
                f"outline 阶段索引转录共 {len(transcript_text)} 字（> {OUTLINE_INLINE_LIMIT} 字），未全文内联；"
                f"已导出至 `{indexed_path}`（共 {len(doc.segments)} 段），可一次读完或分次读取，"
                "务必看完全文后再写 `work/outline.md`。"
            )
            transcript_block = (
                f"### 完整索引转录未全文内联（共 {len(transcript_text)} 字 > {OUTLINE_INLINE_LIMIT} 字）\n"
                f"完整带编号原文已写入 `{indexed_path}`（共 {len(transcript_text)} 字，{len(doc.segments)} 段）。"
                "可自行决定一次读完或分次读取，但务必看完全文直至末段后再写 `work/outline.md`。\n\n"
                f"#### 开头预览（前 1500 字，仅用于定位，不能代替通读全文）\n```text\n{preview}\n```"
            )
        shownotes_block = self._shownotes_block()
        shownotes_section = f"{shownotes_block}\n\n" if shownotes_block else ""
        user_prompt = (
            f"标题：{meta.title}\n作者：{meta.author}\n总字数：{len(transcript_text)}\n片段总数：{len(doc.segments)}\n\n"
            f"{focus_block}"
            f"{shownotes_section}"
            f"{transcript_block}"
        )
        pkt = self._emit_packet(
            task_id="outline",
            stage="outline",
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            target_path=target,
            inline_text=inline_text,
        )
        return StagePromptPlan(
            stage="outline",
            packets=[pkt],
            warnings=outline_warnings,
            indexed_transcript_path=indexed_path_str,
        )

    def _prepare_polish(self, *, inline_text: bool = False) -> StagePromptPlan:
        meta, doc = self._require_meta_and_transcript()
        work_dir = self.workspace.root / "work"
        chunks_dir = work_dir / "chunks"
        polished_dir = work_dir / "polished"
        polished_dir.mkdir(parents=True, exist_ok=True)
        manifest_file = chunks_dir / "chunks_manifest.json"
        details = self.workspace.read_manifest()["stages"].get("chunk", {}).get("details", {})
        max_chars = self.config.chunk_max_chars()
        min_tail = int(self.config.get("content", "min_tail_chars", default=200))
        overrides = details.get("overrides", {})
        budget = overrides.get("max_chars", max_chars)
        tail = overrides.get("min_tail_chars", min_tail)
        mode = self.state.outline_mode(details)
        explicit = Path(details["outline_source"]) if mode == "explicit" else None
        inputs = [self.workspace.transcript_path]
        if mode == "auto":
            inputs.extend((work_dir / "outline.md", work_dir / "outline.json"))
        elif explicit:
            inputs.append(explicit)
        # Rebuild legacy range-selected manifests once so their gaps cannot silently persist.
        refresh = (not manifest_file.exists() or "outline_mode" not in details
                   or (budget, tail) != (details.get("max_chars"), details.get("min_tail_chars"))
                   or details.get("transcript_sha256") != sha256_file(self.workspace.transcript_path))
        if not refresh:
            changed = manifest_file.stat().st_mtime_ns
            refresh = any(p.exists() and p.stat().st_mtime_ns > changed for p in inputs)
            source = details.get("outline_source")
            refresh = refresh or (source is not None and not Path(source).exists())
        if refresh:
            chunk_metas, details = prepare_chunks(
                self.workspace, doc, max_chars=budget, min_tail_chars=tail, overrides=overrides,
                outline_path=explicit, no_outline=mode == "off", state=self.state,
            )
        else:
            chunk_metas = read_catalog(manifest_file)
        if not chunk_metas or any(not (chunks_dir / cm["filename"]).is_file() for cm in chunk_metas):
            raise ConfigOrAuthError("Missing source chunks.", code="MISSING_SOURCE_CHUNK",
                                    suggested_action=f'Check the transcript, then run ln_cli.py chunk "{self.workspace.root}".')
        warnings = list(details.get("warnings", []))
        outline_text = self._outline_text()
        multi_chunk = len(chunk_metas) > 1 or "long-form-batching" in self.mixins
        sys_prompt = self._instructions("polish" if multi_chunk else "polish_single")

        # Optional English auxiliary subtitle excerpt for disambiguation
        aux_segments: list[dict[str, Any]] = []
        if self.workspace.aux_en_sub_path.exists():
            try:
                aux_segments = json.loads(self.workspace.aux_en_sub_path.read_text(encoding="utf-8")).get("segments", [])
            except Exception:
                aux_segments = []

        self.state.refresh(settings={k: self.state.inputs[k] for k in ("profile", "glossary", "focus")
                                     if k in self.state.inputs})
        progress = self.state.progress()
        todo = set(progress["missing"] + progress["stale"])
        indices = [i for i, cm in enumerate(chunk_metas) if not self.pending or int(cm["index"]) in todo]
        batch = indices[:self.limit]
        # Keep the full index lists in status, not in every batch.
        del progress["missing"], progress["stale"]
        progress.update(current_batch=[int(chunk_metas[i]["index"]) for i in batch],
                        has_more=len(batch) < len(indices))
        packets: list[PromptPacket] = []
        total = len(chunk_metas)
        shared_path: Path | None = None
        shared_rev: str | None = None
        shared_md: str | None = None
        if multi_chunk:
            shared_path, shared_rev, shared_md = self._emit_shared_polish_context(
                meta=meta,
                chunk_total=total,
                system_prompt=sys_prompt,
                outline_text=outline_text,
            )
        else:
            (work_dir / "prompts" / "polish.shared.md").unlink(missing_ok=True)

        for i in batch:
            cm = chunk_metas[i]
            idx = int(cm["index"])
            src_text = (chunks_dir / cm["filename"]).read_text(encoding="utf-8")
            prev_tail = ""
            if idx > 1:
                prev_pol = polished_dir / f"polished-{idx - 1:02d}.md"
                if self.state.valid(prev_pol):
                    prev_tail = prev_pol.read_text(encoding="utf-8")[-400:]
                else:
                    previous = (chunks_dir / chunk_metas[i - 1]["filename"]).read_text(encoding="utf-8")
                    prev_tail = previous[-300:]
                    if len(previous) > 300 and "\n" in prev_tail.rstrip():
                        prev_tail = prev_tail.split("\n", 1)[1]
            next_head = (
                (chunks_dir / chunk_metas[i + 1]["filename"]).read_text(encoding="utf-8")[:300]
                if i + 1 < total
                else ""
            )
            aux_excerpt = ""
            if aux_segments:
                s0 = float(cm.get("start_sec", 0.0)) - 3.0
                s1 = float(cm.get("end_sec", 0.0)) + 3.0
                matched = [
                    f"[{seg.get('start_sec', 0):.1f}s] {seg.get('text', '')}"
                    for seg in aux_segments
                    if s0 <= float(seg.get("start_sec", 0.0)) <= s1
                ]
                aux_excerpt = "\n".join(matched)

            user_prompt = self.composer.build_chunk_polish_prompt(
                meta=meta,
                chunk_index=idx,
                chunk_total=total,
                chunk_text=src_text,
                outline_text="" if multi_chunk else outline_text,
                prev_tail=prev_tail,
                next_head=next_head,
                aux_en_excerpt=aux_excerpt,
            )
            if not multi_chunk:
                shownotes_block = self._shownotes_block()
                if shownotes_block:
                    user_prompt = f"{user_prompt}\n\n{shownotes_block}"
            for issue in warnings:
                ids = [sid for sid in issue.get("segments", [])
                       if cm["start_seg_id"] <= sid <= cm["end_seg_id"]]
                if ids:
                    user_prompt += (f"\n\n大纲提示 {issue['code']}，涉及本段编号 {ids}。"
                                    "请结合原文判断归属和取舍，保留有意义的重复。")
            packets.append(
                self._emit_packet(
                    task_id=f"polish-{idx:02d}",
                    stage="polish",
                    system_prompt="" if multi_chunk else sys_prompt,
                    user_prompt=user_prompt,
                    target_path=polished_dir / f"polished-{idx:02d}.md",
                    inline_text=inline_text,
                    shared_prompt_path=shared_path,
                    shared_rev=shared_rev,
                    has_outline=bool(outline_text.strip()),
                )
            )
        return StagePromptPlan(
            stage="polish",
            packets=packets,
            warnings=warnings,
            shared_prompt_path=str(shared_path) if (shared_path and packets) else None,
            shared_prompt_rev=shared_rev if (shared_rev and packets) else None,
            shared_prompt_text=shared_md if (inline_text and shared_md is not None and packets) else None,
            needs_headings=multi_chunk,
            progress=progress,
        )

    def _prepare_headings(self, *, inline_text: bool = False) -> StagePromptPlan:
        """Merge finished prose into a draft for the Agent to organize as a whole."""
        meta, _ = self._require_meta_and_transcript()
        work_dir = self.workspace.root / "work"
        warnings: list[str | dict[str, Any]] = []
        polished_files = polished_files_for_work(work_dir, warnings)
        self.state.check(*polished_files)
        if not polished_files:
            raise ConfigOrAuthError(
                f"No polished chunks found under {work_dir / 'polished'}.",
                code="MISSING_POLISHED_CHUNKS",
                suggested_action="Run `prepare --stages polish` and write `work/polished/polished-NN.md` first.",
            )

        total = len(polished_files)
        leaked_heading_files: list[str] = []
        raw_contents: list[tuple[Path, str]] = []
        for pf in polished_files:
            content = pf.read_text(encoding="utf-8-sig").strip()
            if total > 1 and self._contains_markdown_heading(content):
                leaked_heading_files.append(pf.name)
            raw_contents.append((pf, content))

        if self.heading_plan:
            raw = work_dir / "body.raw.md"
            reference = plan_input(self.state, polished_files, raw)
            outline = self._outline_text()
            leaked_block = ""
            if leaked_heading_files:
                warnings.append(
                    f"检测到 {len(leaked_heading_files)} 个多块润色分片含 Markdown 标题行（{', '.join(leaked_heading_files)}），"
                    "请在合并前先清理这些分片中的临时标题，再重新生成 headings.json。"
                )
                leaked_block = (
                    "### 已含临时标题的分片（先清理对应分片中的标题行再重新规划）\n- "
                    + "\n- ".join(leaked_heading_files)
                    + "\n\n"
                )
            packet = self._emit_packet(
                task_id="headings", stage="headings", system_prompt=self._instructions("headings"),
                user_prompt=(
                    f"材料标题：{meta.title}\n\n"
                    + leaked_block
                    + (f"### 语义大纲参考（复核跨段结论、修正与限定边界）\n{outline}\n\n" if outline else "")
                    + reference
                ),
                target_path=work_dir / "headings.json", expected_format="json", inline_text=inline_text,
            )
            return StagePromptPlan(stage="headings", packets=[packet], body_raw_path=str(raw), warnings=warnings)

        raw_parts = [
            f"<!-- === chunk {idx:02d}/{total:02d} ({pf.name}) === -->\n\n{content}"
            for idx, (pf, content) in enumerate(raw_contents, 1)
        ]

        merged_body_text = "\n\n".join(raw_parts).strip() + "\n"
        body_raw_path = work_dir / "body.raw.md"
        body_raw_path.write_text(merged_body_text, encoding="utf-8")

        outline_text = self._outline_text()

        if leaked_heading_files:
            warnings.append(
                f"检测到 {len(leaked_heading_files)} 个多块润色分片含 Markdown 标题行（{', '.join(leaked_heading_files)}），"
                "写入 `work/body.md` 时请按全文的论证关系重新组织标题。"
            )
        if not outline_text:
            warnings.append("未找到大纲，请通读合并后的正文再组织标题。")

        sys_prompt = self._instructions("headings")
        user_prompt = self.composer.build_headings_placement_prompt(
            meta=meta,
            body_raw_path=body_raw_path,
            merged_body_text=merged_body_text,
            chunk_files=[p.name for p in polished_files],
            outline_text=outline_text,
            leaked_heading_files=leaked_heading_files,
        )
        pkt = self._emit_packet(
            task_id="headings",
            stage="headings",
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            target_path=work_dir / "body.md",
            inline_text=inline_text,
        )
        return StagePromptPlan(
            stage="headings",
            packets=[pkt],
            warnings=warnings,
            body_raw_path=str(body_raw_path),
        )

    def _prepare_comments(self, *, inline_text: bool = False) -> StagePromptPlan:
        meta, _ = self._require_meta_and_transcript()
        comments = self.workspace.load_comments()
        if not comments:
            return StagePromptPlan(stage="comments", packets=[])
        target = self.workspace.root / "work" / "selected_comments.json"
        max_items = int(self.config.get("content", "comments_max_items", default=20))
        sys_prompt = self._instructions("comments")
        user_prompt = self.composer.build_comments_selection_prompt(
            meta=meta, comments=comments, max_items=max_items
        )
        pkt = self._emit_packet(
            task_id="comments-select",
            stage="comments",
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            target_path=target,
            expected_format="json",
            inline_text=inline_text,
        )
        return StagePromptPlan(stage="comments", packets=[pkt])

    def _build_full_text_reference(self, doc: TranscriptDoc, stage: str) -> tuple[str, list[str]]:
        """Build transcript excerpt + explicit truncation notice & workspace full-text pointers."""
        work_dir = self.workspace.root / "work"
        full_text = doc.full_text
        warnings: list[str] = []
        ref_pointers: list[str] = []
        body_path = work_dir / "body.md"
        if self.state.valid(body_path):
            ref_pointers.append(f"`{body_path}`")
        elif self.state.indices and not self.state.progress()["pending"]:
            if len(self.state.indices) == 1:
                ref_pointers.append(f"`{self.state.block(self.state.indices[0])}`")
            else:
                ref_pointers.append(f"`{self.state.block(1)}` 至 `polished-{self.state.indices[-1]:02d}.md`")
        ref_pointers.append(f"`{self.workspace.transcript_path}`")

        if len(full_text) > TRANSCRIPT_EXCERPT_LIMIT:
            size = TRANSCRIPT_EXCERPT_LIMIT // 3
            middle = (len(full_text) - size) // 2
            samples = [full_text[:size], full_text[middle:middle + size], full_text[-size:]]
            pointers = ", ".join(ref_pointers)
            warnings.append(f"{stage} 仅摘录原文首、中、尾。请结合大纲，按需回读 {pointers}。")
            excerpt = (f"原文共 {len(full_text)} 字，以下为首、中、尾三段摘录（已截断）。"
                       f"原文与正文见 {pointers}。结合大纲检查主线，证据不足时回读相关段落。\n\n"
                       + "\n\n[…节选分界…]\n\n".join(samples))
        else:
            excerpt = full_text
        return excerpt, warnings

    def _build_comments_digest_for_back(self) -> str:
        """Build a compact comments context block for `back` stage (prefers selected_comments.json, falls back to top raw comments)."""
        work_dir = self.workspace.root / "work"
        sel_path = work_dir / "selected_comments.json"
        comments = self.workspace.load_comments()
        selection = None
        if comments and sel_path.is_file() and not self.state.stale(sel_path):
            try:
                # Legacy direct callers can still inspect the matching subset of an old selection.
                selection = read_selection(sel_path, {c.rpid for c in comments} if self.state.inputs else None)
            except GateFailedError:
                pass
        if selection:
            by_rpid = {c.rpid: c for c in comments}
            parts: list[str] = []
            synthesis = str(selection.get("synthesis") or "").strip()
            if synthesis:
                parts.append(f"**评论综合总结**：{synthesis[:600]}\n")
            for entry in list(selection.get("selected") or [])[:12]:
                rpid = str(entry.get("rpid", ""))
                c = by_rpid.get(rpid)
                if c is None:
                    continue
                vtype = str(entry.get("value_type") or "").strip()
                title = str(entry.get("summary_title") or "").strip()
                likes = f"{c.likes}赞" if c and c.likes else ""
                snippet = re.sub(r"\s+", " ", c.text.strip())[:140] if c else ""
                header = " · ".join(x for x in (vtype, likes, title) if x)
                parts.append(f"- **{header}**：{snippet}" if snippet else f"- **{header}**")
            digest = "\n".join(parts).strip()
            return digest[:COMMENTS_DIGEST_LIMIT]
        if comments:
            top = sorted(comments, key=lambda c: c.likes, reverse=True)[:8]
            lines: list[str] = []
            for c in top:
                cleaned = re.sub(r"\s+", " ", c.text.strip())[:140]
                clean_author = c.author.strip().lstrip("@") or "匿名用户"
                lines.append(f"- （{c.likes}赞 · @{clean_author}）{cleaned}")
            return "\n".join(lines)[:COMMENTS_DIGEST_LIMIT]
        return ""

    def _local_source_hint(self, meta: MediaMeta) -> str:
        """Resolve a local source relative to the assembled draft, not the prompt packet."""
        if meta.platform != "local" or not meta.url or not Path(meta.url).is_absolute():
            return ""
        source = Path(meta.url)
        try:
            link = Path(os.path.relpath(source, self.workspace.draft_path.parent)).as_posix()
            link = quote(link, safe="/-._~")
        except ValueError:  # Separate Windows drives cannot use a relative link.
            link = source.as_uri()
        return f"\n\n本地来源如需链接，按成稿 output/draft.md 的位置使用 <{link}>。移到其他目录时重新核对。"

    def _prepare_front(self, *, inline_text: bool = False) -> StagePromptPlan:
        meta, doc = self._require_meta_and_transcript()
        target = self.workspace.root / "work" / "front.md"
        sys_prompt = self._instructions("front")
        focus_block = (
            "\n\n### 用户指定的关注焦点（导读摘要中适当点题呼应）\n"
            + "\n".join(f"- {item}" for item in self.focus)
            if self.focus
            else ""
        )
        outline_text = self._outline_text()
        outline_block = (
            f"\n\n### 全局大纲参考（供导读对齐全片主线、最终结论与限定边界）\n{outline_text}"
            if outline_text
            else ""
        )
        shownotes_block = self._shownotes_block()
        shownotes_section = f"\n\n{shownotes_block}" if shownotes_block else ""
        excerpt, warnings = self._build_full_text_reference(doc, "front")
        user_prompt = (
            f"### 元信息 JSON\n```json\n{json.dumps(meta.to_dict(), ensure_ascii=False, indent=2)}\n```"
            f"{self._local_source_hint(meta)}{focus_block}"
            f"{outline_block}{shownotes_section}\n\n"
            f"### 文字稿\n{excerpt}"
        )
        pkt = self._emit_packet(
            task_id="front",
            stage="front",
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            target_path=target,
            inline_text=inline_text,
        )
        return StagePromptPlan(stage="front", packets=[pkt], warnings=warnings)

    def _prepare_back(self, *, inline_text: bool = False) -> StagePromptPlan:
        meta, doc = self._require_meta_and_transcript()
        target = self.workspace.root / "work" / "back.md"
        sys_prompt = self._instructions("back")
        context_blocks: list[str] = [f"标题：{meta.title}（作者：{meta.author or '未知'}）{self._local_source_hint(meta)}"]
        if self.focus:
            focus_md = "\n".join(f"- {item}" for item in self.focus)
            context_blocks.append(f"### 用户指定的关注焦点（优先正面回应）\n{focus_md}")

        outline_text = self._outline_text()
        if outline_text:
            context_blocks.append(f"### 全局大纲参考（全片论证脉络）\n{outline_text}")

        work_dir = self.workspace.root / "work"
        polished = polished_files_for_work(work_dir)
        callout_digest = _extract_body_callout_digest(
            work_dir, [p for p in polished if self.state.valid(p)], use_body=self.state.valid(work_dir / "body.md")
        )
        if callout_digest:
            context_blocks.append(
                "### 正文已含核验与标注摘要（勿在深度分析重抄同一批零散数字；如其中暴露出口径错位、数据张力或类比滑坡，可优先升格为分析焦点）\n"
                + callout_digest
            )

        comments_digest = self._build_comments_digest_for_back()
        if comments_digest:
            context_blocks.append(
                "### 评论区焦点与高赞反馈（优先关注指出薄弱点、提出反例或真实困惑的观众观点）\n" + comments_digest
            )

        extra_warnings: list[str] = []
        if self.related_dir is not None:
            if not self.related_dir.exists() or not self.related_dir.is_dir():
                extra_warnings.append(f"`--related-dir` 指向的目录不存在或非目录，已跳过跨篇摘要注入：{self.related_dir}")
            else:
                related_digest = extract_related_notes_digest(
                    self.related_dir,
                    exclude_title=meta.title,
                    exclude_source_id=meta.source_id,
                    exclude_url=meta.url,
                )
                if related_digest:
                    context_blocks.append(
                        "### 同目录已有笔记摘要（供跨篇互补与去重：避免重复展开前篇已写透的通用议题或复读相同书单，可准确引用以下已存在的 `[[双链]]`）\n"
                        + related_digest
                    )

        excerpt, warnings = self._build_full_text_reference(doc, "back")
        warnings = [*extra_warnings, *warnings]
        context_blocks.append(f"### 文字稿\n{excerpt}")
        user_prompt = "\n\n".join(context_blocks)
        pkt = self._emit_packet(
            task_id="back",
            stage="back",
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            target_path=target,
            inline_text=inline_text,
        )
        return StagePromptPlan(stage="back", packets=[pkt], warnings=warnings)
