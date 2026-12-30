"""Prompt Profile & Mixin loader + PromptComposer (shared by Agent and API backends)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import AppConfig, SKILL_ROOT, load_structured_file
from ..errors import ConfigOrAuthError
from ..models import CommentItem, MediaMeta
from .glossary import Glossary

BODY_RAW_INLINE_LIMIT = 16000
# Routing uses stage IDs, independent of human-readable headings in the templates.
STAGE_RULES = {
    "outline": ("outline",),
    "polish": ("polish",),
    "polish_single": ("polish", "headings"),
    "headings": ("merge", "headings"),
    "front": ("front",),
    "comments": (),
    "back": (),
}
STAGE_MIXINS = {
    "polish": "long-form-batching",
    "comments": "comments-curation",
    "back": "deep-extension",
}


@dataclass
class ProfileBundle:
    name: str
    prompt_text: str
    schema: dict[str, Any]
    prompt_path: Path
    schema_path: Path | None = None


@dataclass
class PromptComposer:
    config: AppConfig
    prompts_root: Path = field(default_factory=lambda: SKILL_ROOT / "prompts")

    def list_profiles(self) -> list[str]:
        pdir = self.prompts_root / "profiles"
        if not pdir.exists():
            return []
        return sorted(p.stem for p in pdir.glob("*.md"))

    def list_mixins(self) -> list[str]:
        mdir = self.prompts_root / "mixins"
        if not mdir.exists():
            return []
        return sorted(m.stem for m in mdir.glob("*.md"))

    def load_base_rules(self) -> str:
        p = self.prompts_root / "base-rules.md"
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def load_profile(self, name: str) -> ProfileBundle:
        pdir = self.prompts_root / "profiles"
        prompt_path = pdir / f"{name}.md"
        if not prompt_path.exists():
            avail = ", ".join(self.list_profiles()) or "(none)"
            raise ConfigOrAuthError(
                f"Unknown content profile '{name}'. Available: {avail}",
                code="UNKNOWN_PROFILE",
                suggested_action=f"Choose one of: {avail}",
            )
        schema_path = pdir / f"{name}.schema.yaml"
        schema: dict[str, Any] = {}
        if schema_path.exists():
            schema = load_structured_file(schema_path)
        else:
            json_schema = pdir / f"{name}.schema.json"
            if json_schema.exists():
                schema_path = json_schema
                schema = load_structured_file(json_schema)
            else:
                schema_path = None
        return ProfileBundle(
            name=name,
            prompt_text=prompt_path.read_text(encoding="utf-8"),
            schema=schema,
            prompt_path=prompt_path,
            schema_path=schema_path,
        )

    def load_mixins(self, names: list[str] | None) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        mdir = self.prompts_root / "mixins"
        for name in names or []:
            p = mdir / f"{name}.md"
            if not p.exists():
                avail = ", ".join(self.list_mixins()) or "(none)"
                raise ConfigOrAuthError(
                    f"Unknown prompt mixin '{name}'. Available: {avail}",
                    code="UNKNOWN_MIXIN",
                    suggested_action=f"Choose from available mixins: {avail}",
                )
            out.append((name, p.read_text(encoding="utf-8")))
        return out

    def render_schema_gates_block(self, profile: ProfileBundle, *, stage: str | None = None,
                                  heading_plan: bool = False) -> str:
        """Expose only the checks for this output, distinguishing warnings from errors."""
        schema = profile.schema or {}
        if not schema:
            return ""

        body_uses_h2 = bool(schema.get("body_uses_h2", False))
        major_lv = 2 if body_uses_h2 else 3
        sub_lv = major_lv + 1
        deep_lv = major_lv + 2

        body_heading = str(schema.get("body_heading", "## 视频内容整理"))
        required_headings = list(schema.get("required_headings") or [])
        forbidden_headings = list(schema.get("forbidden_headings") or [])
        forbid_time = bool(schema.get("forbid_time_scaffolding", True))
        min_major = int(schema.get("min_major_headings", schema.get("min_h3", 1)))
        require_sub = bool(schema.get("require_sub_headings", schema.get("require_h4", True)))
        min_avg_chars = float(schema.get("min_avg_chars_per_heading", 320))
        min_body_for_density = int(schema.get("min_body_chars_for_density", 1500))
        short_body_relax_chars = int(schema.get("short_body_relax_chars", 800))
        max_sub_per_major = int(schema.get("max_sub_per_major", schema.get("max_h4_per_h3", 6)))
        short_max_chars = int(schema.get("short_heading_max_chars", 180))
        short_warn_count = int(schema.get("short_heading_warn_count", 3))
        warn_deep = bool(schema.get("warn_excessive_deep_headings", schema.get("warn_excessive_h5", True)))
        warn_front_h2 = bool(schema.get("warn_front_clutter_h2", True))
        warn_skipped = bool(schema.get("warn_skipped_heading_level", True))
        warn_rep_prefix = bool(schema.get("warn_repeated_analysis_prefix", True))
        warn_meta_leak = bool(schema.get("warn_meta_prompt_leak", True))
        warn_mixed_ev = bool(schema.get("warn_mixed_evidence_tag", True))
        min_punc_ratio = float(schema.get("min_punctuation_ratio", 0.015))
        min_bold = int(schema.get("min_bold", 8))

        lines: list[str] = []

        include_headings = stage in (None, "headings", "polish_single")
        include_prose = stage in (None, "headings", "polish", "polish_single")
        if stage in (None, "front") and warn_front_h2 and body_uses_h2:
            lines.append("- 导读区不使用二级及更深标题（FRONT_CLUTTER_H2）。")
        if stage in (None, "back") and required_headings:
            lines.append("- 必备入口章节：" + "、".join(required_headings))
        if include_headings:
            if not body_uses_h2:
                lines.append(f"- 拼装器会添加 {body_heading}，正文从 H{major_lv} 开始。")
            if forbidden_headings:
                lines.append("- 禁止章节：" + "、".join(forbidden_headings))

            if body_uses_h2 and schema.get("advisory_heading_counts", False):
                lines.append(
                    f"- 正文至少一个 H2。单一论点可以独立成章。长文未达参考值 `min_major_headings >= {min_major}`"
                    + ("或没有 H3" if require_sub else "")
                    + "时仅提醒复核，无需为此拆段。"
                )
            else:
                lines.append(f"- 常规篇幅 H{major_lv} 至少 {min_major} 个，H{sub_lv} "
                             + ("必需。" if require_sub else "可选。"))
                lines.append(f"- 正文不足 {short_body_relax_chars} 字时允许单章，H{sub_lv} 可选。")
            checks = []
            if min_avg_chars > 0:
                checks.append(f"正文 ≥ {min_body_for_density} 字且有 6 个以上标题时检查密度（`min_avg_chars_per_heading: {min_avg_chars:g}`）")
            if short_max_chars > 0 and short_warn_count > 0:
                checks.append(f"{short_warn_count} 处以上的超短小节（`short_heading_max_chars: {short_max_chars}`）")
            if max_sub_per_major > 0:
                checks.append(f"同章小节过多（`max_sub_per_major: {max_sub_per_major}`）")
            if warn_deep:
                checks.append(f"H{deep_lv} 及更深标题过多")
            if warn_skipped:
                checks.append("标题跳级")
            if checks:
                lines.append("- 这些检查只提示复核，按论证关系取舍。\n  - " + "\n  - ".join(checks))

        if stage in (None, "back"):
            if warn_skipped:
                lines.append("- 检查分析区标题是否跳级（SKIPPED_HEADING_LEVEL）。")
            if warn_rep_prefix:
                lines.append("- 检查多节是否重复使用同一段首标签（REPEATED_ANALYSIS_PREFIX）。")
            if warn_meta_leak:
                lines.append("- 检查标题是否照搬提示词术语（META_PROMPT_LEAK）。")
        if not heading_plan and warn_mixed_ev and stage in (None, "polish", "polish_single", "headings", "back"):
            lines.append(
                "- 如用证据标签，每句选一项，混用会触发 MIXED_EVIDENCE_TAG。可用 [官方确认]、[学术核实]、"
                "[媒体核实]、[解释/评论]、[网络说法]、[尚无最终结论]。"
            )

        if include_prose and not heading_plan:
            if forbid_time:
                lines.append("- 移除转录时间码和原文编号。")
            if min_punc_ratio > 0:
                lines.append(
                    f"- 正文汉字达到 200 时，中文标点与汉字之比至少 {min_punc_ratio:.1%}。"
                )
            if min_bold > 0 and stage == "polish":
                lines.append(f"- 全文合计至少 {min_bold} 处重点加粗，按内容分布，不给每块设配额。")
            if min_bold > 0 and stage != "polish":
                lines.append(
                    f"- 正文加粗至少 {min_bold} 处（`min_bold: {min_bold}`），不足 {short_body_relax_chars} 字时至少 {min(min_bold, 3)} 处。"
                )
            lines.append("- 注解块独立成行，代码围栏成对闭合。")

        return "## 本阶段检查\n\n" + "\n".join(lines) if lines else ""

    def build_system_prompt(
        self,
        profile: ProfileBundle,
        *,
        mixins: list[str] | None = None,
        glossary: Glossary | None = None,
        schema_stage: str | None = None,
        heading_plan: bool = False,
    ) -> str:
        parts = [self.load_base_rules().strip()]
        if schema_stage is None:
            parts.append(profile.prompt_text.strip())
            names = list(mixins or [])
        else:
            rules = ("heading-plan", "headings") if heading_plan and schema_stage == "headings" else STAGE_RULES[schema_stage]
            if schema_stage == "headings" and profile.name == "interview":
                rules = (*rules, "merge-interview")
            for rule in rules:
                path = self.prompts_root / "stages" / f"{rule}.md"
                if not path.is_file():
                    raise ConfigOrAuthError(f"Missing required prompt: {path}", code="MISSING_PROMPT",
                                            suggested_action=f"Restore prompts/stages/{rule}.md from this skill version.")
                parts.append(path.read_text(encoding="utf-8").strip())
            if schema_stage in ("polish", "polish_single"):
                parts.append(profile.prompt_text.strip())
            names = [m for m in mixins or [] if m not in STAGE_MIXINS.values()
                     and (m != "fact-checking" or schema_stage in ("polish", "polish_single", "back"))]
            if schema_stage in STAGE_MIXINS:
                names.append(STAGE_MIXINS[schema_stage])
        dedup_names = list(dict.fromkeys(names))
        for _, mtext in self.load_mixins(dedup_names):
            parts.append(mtext.strip())
        if "fact-checking" in dedup_names and schema_stage in (None, "polish", "polish_single"):
            body_fc = self.prompts_root / "stages" / "fact-checking-body.md"
            if not body_fc.is_file():
                raise ConfigOrAuthError(f"Missing required prompt: {body_fc}", code="MISSING_PROMPT",
                                        suggested_action="Restore prompts/stages/fact-checking-body.md from this skill version.")
            parts.append(body_fc.read_text(encoding="utf-8").strip())
        if glossary and schema_stage != "comments":
            parts.append(glossary.render_prompt_block())
        if schema_stage not in (None, "outline", "comments"):
            parts.append(self.render_schema_gates_block(profile, stage=schema_stage,
                                                        heading_plan=heading_plan and schema_stage == "headings"))
        return "\n\n---\n\n".join(p for p in parts if p)

    def build_polish_shared_context(
        self,
        *,
        meta: MediaMeta,
        chunk_total: int,
        system_prompt: str,
        outline_text: str = "",
    ) -> str:
        blocks = [
            f"材料标题：{meta.title}（作者：{meta.author or '未知'}，平台：{meta.platform}）\n正文分块总数：{chunk_total}",
            f"## Rules & Style Instructions\n\n{system_prompt.strip()}",
        ]
        if outline_text.strip():
            blocks.append(f"## 语义大纲参考（全片通用，可按上下文调整归属）\n\n{outline_text.strip()}")
        return "\n\n---\n\n".join(blocks)

    def build_chunk_polish_prompt(
        self,
        *,
        meta: MediaMeta,
        chunk_index: int,
        chunk_total: int,
        chunk_text: str,
        outline_text: str = "",
        prev_tail: str = "",
        next_head: str = "",
        aux_en_excerpt: str = "",
    ) -> str:
        blocks = [
            f"材料标题：{meta.title}（作者：{meta.author or '未知'}，平台：{meta.platform}）",
            f"当前工作单元：第 {chunk_index}/{chunk_total} 段",
        ]
        if outline_text:
            blocks.append(f"### 语义大纲参考（可按上下文调整归属）\n{outline_text.strip()}")
        if prev_tail:
            blocks.append(f"### 上一段末尾（用于接缝承接，勿重复输出）\n{prev_tail.strip()}")
        blocks.append(f"### 本段源转录\n```text\n{chunk_text.strip()}\n```")
        if next_head:
            blocks.append(f"### 下一段开头（仅用于确认句末是否悬置，勿提前续写）\n{next_head.strip()}")
        if aux_en_excerpt:
            blocks.append(f"### 英文辅助字幕（仅用于专名/同音词消歧参考，勿倒译）\n```text\n{aux_en_excerpt.strip()}\n```")
        return "\n\n".join(blocks)

    def build_headings_placement_prompt(
        self,
        *,
        meta: MediaMeta,
        body_raw_path: Path,
        merged_body_text: str,
        chunk_files: list[str],
        outline_text: str = "",
        leaked_heading_files: list[str] | None = None,
    ) -> str:
        blocks = [
            f"材料标题：{meta.title}（作者：{meta.author or '未知'}，平台：{meta.platform}）",
            f"预合并底稿路径：`{body_raw_path}`（共 {len(chunk_files)} 个润色分片，合计 {len(merged_body_text)} 字）",
        ]
        if leaked_heading_files:
            blocks.append(
                "### 已含临时标题的分片\n"
                "请通读后重新组织这些分片的标题。\n- "
                + "\n- ".join(leaked_heading_files)
            )
        if outline_text:
            blocks.append(f"### 语义大纲参考（复核跨段结论、修正与限定边界）\n{outline_text.strip()}")
        if len(merged_body_text) <= BODY_RAW_INLINE_LIMIT:
            blocks.append(
                f"### 待落位标题的预合并正文（`body.raw.md` 全文）\n```markdown\n{merged_body_text.strip()}\n```"
            )
        else:
            preview = merged_body_text[:1500].strip()
            blocks.append(
                f"### 预合并正文过大（{len(merged_body_text)} 字 > {BODY_RAW_INLINE_LIMIT} 字，未全文内联）\n"
                f"请直接分段读取完整底稿 `{body_raw_path}`（包含分片：{', '.join(chunk_files)}），"
                "在不删减正文段落的前提下统一落位标题并写入 `work/body.md`。\n\n"
                f"#### 开头预览（前 1500 字）\n```markdown\n{preview}\n```"
            )
        return "\n\n".join(blocks)

    def build_comments_selection_prompt(
        self,
        *,
        meta: MediaMeta,
        comments: list[CommentItem],
        max_items: int = 20,
    ) -> str:
        compact = [
            {
                "rpid": c.rpid,
                "author": c.author,
                "likes": c.likes,
                "text": c.text,
            }
            for c in comments
        ]
        return (
            f"视频：{meta.title}（{meta.author}）\n\n"
            f"最多选择 {max_items} 条评论，使用原始 rpid。\n\n"
            f"### 候选评论 JSON\n```json\n{json.dumps(compact, ensure_ascii=False, indent=2)}\n```"
        )
