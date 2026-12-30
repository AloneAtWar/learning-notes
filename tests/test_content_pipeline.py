"""Unit tests for Layer 4: PromptPacketBuilder, Chunker, Assembler, Auditor, Coverage."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ln_core.config import load_config
from ln_core.content import (
    Glossary,
    PromptPacketBuilder,
    assemble_workspace_draft,
    audit_chunk_coverage,
    audit_markdown_note,
    chunk_transcript,
    discover_outline_ranges,
    extract_related_notes_digest,
    load_glossaries,
    parse_outline_ranges,
)
from ln_core.content.assembler import render_comments_section
from ln_core.errors import ConfigOrAuthError
from ln_core.models import CommentItem, MediaMeta, TranscriptDoc, TranscriptSegment
from ln_core.subtitles.parsers import parse_chunk_source_lines
from ln_core.workspace import Workspace


class ContentPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()

    def _make_workspace(self, root: Path) -> Workspace:
        ws = Workspace.for_source(root, "bilibili", "BV1test12345")
        ws.save_meta(MediaMeta(source_id="BV1test12345", platform="bilibili", title="架构设计测试", author="测试作者"))
        ws.save_transcript(
            TranscriptDoc(
                language="zh",
                origin="asr",
                provider="funasr:paraformer-zh",
                needs_asr_review=True,
                segments=[
                    TranscriptSegment(id=1, start_sec=0.0, end_sec=5.0, text="微服雾这个概念其实非常有层次感。"),
                    TranscriptSegment(id=2, start_sec=5.0, end_sec=10.0, text="微服雾这个概念其实非常有层次感。"),
                    TranscriptSegment(id=3, start_sec=10.0, end_sec=18.0, text="我们需要清晰划分提示词与脚本的边界。"),
                ],
            )
        )
        ws.save_comments(
            [
                CommentItem(rpid="r1", author="观众甲", text="边界清晰真的很重要！", likes=120),
                CommentItem(rpid="r2", author="观众乙", text="反驳一下：不要为了抽象而过度设计。", likes=580),
            ]
        )
        return ws

    def test_prompt_packet_builder_composes_profile_mixins_glossary_and_inline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._make_workspace(root / "ws")
            gdir = root / "glossaries"
            gdir.mkdir()
            (gdir / "demo.example.json").write_text(
                json.dumps({"name": "demo-series", "aliases": {"微服雾": "微服务"}}, ensure_ascii=False),
                encoding="utf-8",
            )
            cfg = load_config(cli_overrides={"content": {"glossary_dirs": [str(gdir)]}})
            glossary = load_glossaries(["demo"], cfg)
            self.assertIn("微服雾", glossary.aliases)

            builder = PromptPacketBuilder(
                cfg,
                ws,
                profile_name="full-polish",
                mixins=["deep-extension"],
                glossary=glossary,
            )
            plans = builder.prepare_stages(["outline", "polish", "comments"], inline_text=True)
            self.assertEqual([p.stage for p in plans], ["outline", "polish", "comments"])

            polish_pkt = plans[1].packets[0]
            prompt_file = Path(polish_pkt.prompt_path)
            self.assertTrue(prompt_file.exists())
            self.assertIsNotNone(polish_pkt.prompt_text)
            self.assertIn("微服雾", polish_pkt.prompt_text)
            self.assertIn("微服务", polish_pkt.prompt_text)
            self.assertEqual(plans[2].packets[0].expected_format, "json")

    def test_assemble_and_audit_verbatim_comments_and_callout_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = self._make_workspace(Path(td))
            glossary = Glossary(name="test", aliases={"微服雾": "微服务"}, ad_keywords=["示例推广词"])

            # Simulate host Agent writing v4 adaptive slot files after reading prepared prompt packets
            (ws.root / "work" / "front.md").write_text(
                "---\ntitle: 架构设计测试\nstatus: draft\ntags: [架构, 笔记]\n---\n\n"
                "# 架构设计测试\n\n"
                "> [!info]- 来源信息\n"
                "> 平台：Bilibili · 作者：测试作者\n\n"
                "**核心结论**：把确定性操作下沉到脚本、把语义判断留给提示词，能让笔记既稳健又不模板化。\n",
                encoding="utf-8",
            )
            (ws.root / "work" / "polished" / "polished-01.md").write_text(
                "## 分层解耦的核心原则\n\n"
                "### 提示词与脚本如何划分边界\n\n"
                "**确定性逻辑必须下沉到代码**，包括重试、解析与拼装；"
                "**语义创作留在提示词层**，例如结构规划与深度分析。"
                "**词表外置为配置文件**，**拒绝硬编码个案**。\n\n"
                "## 可扩展的插件化演进\n\n"
                "### 中间格式与插件替换价值\n\n"
                "**统一中间格式**让上游与下游彻底解耦，**支持插件自由替换**，"
                "**降低维护成本**并**提升长期稳定性**。\n\n"
                "> [!note] 字幕校正说明\n"
                "> 源字幕将「微服务」误识为「微服雾」，正文已按词表统一校正。\n",
                encoding="utf-8",
            )
            (ws.root / "work" / "selected_comments.json").write_text(
                json.dumps(
                    {
                        "selected": [
                            {
                                "rpid": "r2",
                                "summary_title": "反驳视角：架构抽象不能脱离真实场景",
                                "value_type": "反驳",
                                "note": "直接呼应正文过度设计讨论",
                            },
                            {"rpid": "r1", "summary_title": "呼应观点：边界清晰很重要", "value_type": "呼应"},
                        ],
                        "synthesis": "共识方面，观众普遍认同分层解耦的价值。\n\n分歧方面，高赞评论提醒避免为抽象而抽象。",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (ws.root / "work" / "back.md").write_text(
                "## 深度分析\n\n本篇厘清了确定性脚本与语义提示词的边界。\n\n"
                "### 过度抽象的真实临界点在哪里？\n\n当抽象层增加的维护成本超过被屏蔽的变更频率时，分工排序就会逆转。\n",
                encoding="utf-8",
            )

            info = assemble_workspace_draft(ws)
            draft = Path(info["draft_path"]).read_text(encoding="utf-8")

            self.assertIn("<!-- ln:zone=body -->", draft)
            self.assertIn("<!-- ln:zone=comments -->", draft)
            self.assertIn("<!-- ln:zone=analysis -->", draft)
            self.assertNotIn("## 视频内容整理", draft)
            self.assertIn("## 评论区精选", draft)
            self.assertIn("> 反驳一下：不要为了抽象而过度设计。", draft)
            self.assertLess(draft.find("<!-- ln:zone=body -->"), draft.find("## 评论区精选"))
            self.assertLess(draft.find("## 评论区精选"), draft.find("## 深度分析"))
            self.assertLess(draft.find("观众乙"), draft.find("观众甲"))

            report = audit_markdown_note(ws.draft_path, self.config, profile_name="full-polish", glossary=glossary)
            self.assertTrue(report.passed, msg=[e.to_dict() for e in report.errors])
            self.assertEqual(report.warnings, [], msg=[w.to_dict() for w in report.warnings])
            self.assertEqual(report.metrics["zone_mode"], "anchored")
            self.assertTrue(report.metrics["body_uses_h2"])

            # Alias inside prose body MUST fail
            ws.draft_path.write_text(draft.replace("确定性逻辑", "微服雾的确定性逻辑"), encoding="utf-8")
            bad = audit_markdown_note(ws.draft_path, self.config, profile_name="full-polish", glossary=glossary)
            self.assertFalse(bad.passed)
            self.assertTrue(any(e.code == "ASR_ALIAS_RESIDUAL" for e in bad.errors))

            # Inline callout on same line MUST fail
            ws.draft_path.write_text(draft.replace("。\n\n> [!note]", "。> [!note]"), encoding="utf-8")
            bad_callout = audit_markdown_note(ws.draft_path, self.config, profile_name="full-polish", glossary=glossary)
            self.assertFalse(bad_callout.passed)
            self.assertTrue(any(e.code == "INLINE_CALLOUT" for e in bad_callout.errors))

    def test_coverage_auditor_supports_single_ts_and_fails_on_zero_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = root / "chunks"
            pdir = root / "polished"
            cdir.mkdir()
            pdir.mkdir()

            (pdir / "polished-01.md").write_text(
                "#### 架构拆解\n\n> 微服务需要清晰边界。\n\n这段论述非常经典。\n", encoding="utf-8"
            )
            doc = TranscriptDoc("zh", "asr", "mock", [
                TranscriptSegment(11, 12, 18, "微服雾需要清晰边界"),
                TranscriptSegment(12, 18, 23, "这段论述非常经典啊"),
            ])
            for prefix in ("[00:12]", "[11 00:12–00:18]"):
                with self.subTest(prefix=prefix):
                    (cdir / "source-01.txt").write_text(
                        f"{prefix} 微服雾需要清晰边界\n[00:18] 这段论述非常经典啊\n", encoding="utf-8"
                    )
                    rep = audit_chunk_coverage(cdir, pdir, transcript=doc,
                                               glossary=Glossary(aliases={"微服雾": "微服务"}))
                    self.assertTrue(rep["passed"])
                    self.assertEqual(rep["total_manual_review"], 0)
                    self.assertEqual(rep["source_segments"], 2)
                    self.assertIsNone(rep["covered_segments"])
                    self.assertEqual([w["code"] for w in rep["warnings"]], ["SOURCE_IDS_UNAVAILABLE"])
                    self.assertEqual(rep["warnings"][0]["files"], ["source-01.txt"])

            (cdir / "source-02.txt").write_text("just unformatted random noise\n", encoding="utf-8")
            (pdir / "polished-02.md").write_text("some text\n", encoding="utf-8")
            rep2 = audit_chunk_coverage(cdir, pdir)
            self.assertFalse(rep2["passed"])
            self.assertEqual(rep2["zero_line_or_missing_errors"], 1)

    def test_coverage_ignores_inline_emphasis_but_flags_missing_text(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            doc = TranscriptDoc("zh", "asr", "mock", [
                TranscriptSegment(1, 1, 2, "一次观察还不能下结论。"),
                TranscriptSegment(2, 2, 3, "需要检查反例与证据。"),
                TranscriptSegment(3, 3, 4, "这句没有进入成稿。"),
            ])
            chunk_transcript(doc, root)
            (root / "polished-01.md").write_text(
                "一次**观察**还不能下结论。需要检查__反例__与证据。", encoding="utf-8"
            )
            report = audit_chunk_coverage(root, root, transcript=doc)
            self.assertEqual(report["covered_segments"], 3)
            self.assertEqual(report["total_manual_review"], 1)
            self.assertEqual(report["items"][0]["unmatched"][0]["line"], 3)

    def test_three_phase_long_form_pipeline_outline_chunk_polish_headings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = Workspace.for_source(root, "bilibili", "BV1longform01")
            ws.save_meta(MediaMeta(source_id="BV1longform01", platform="bilibili", title="长视频结构测试", author="测试UP"))
            segs = [
                TranscriptSegment(
                    id=i,
                    start_sec=float((i - 1) * 10),
                    end_sec=float(i * 10),
                    text=f"第{i}句论证内容，用于测试多块切分与全局大纲边界对齐的真实行为表现。",
                )
                for i in range(1, 13)
            ]
            ws.save_transcript(TranscriptDoc(language="zh", origin="asr", provider="funasr:paraformer-zh", segments=segs))
            cfg = load_config(cli_overrides={"content": {"chunk_max_chars": 260}})

            builder = PromptPacketBuilder(cfg, ws, profile_name="full-polish")

            # Breakpoint A guard: BOTH one-shot `outline,polish` AND standalone `polish` MUST be rejected before outline exists on long transcripts
            with self.assertRaises(ConfigOrAuthError) as ctx:
                builder.prepare_stages(["outline", "polish"])
            self.assertEqual(ctx.exception.code, "OUTLINE_BEFORE_POLISH_REQUIRED")

            with self.assertRaises(ConfigOrAuthError) as ctx_standalone:
                builder.prepare_stages(["polish"])
            self.assertEqual(ctx_standalone.exception.code, "OUTLINE_BEFORE_POLISH_REQUIRED")

            # Phase 0 explains the optional ranges and the semantic outline.
            out_plans = builder.prepare_stages(["outline"], inline_text=True)
            self.assertIn("```json", out_plans[0].packets[0].prompt_text or "")
            self.assertIn("只有文字大纲也可以", out_plans[0].packets[0].prompt_text or "")

            # Simulate Agent writing work/outline.md with fenced JSON ranges
            outline_md = ws.root / "work" / "outline.md"
            outline_md.write_text(
                "# 全局大纲\n\n"
                "- H3-1：提出核心痛点\n- H3-2：拆解落地机制\n\n"
                "```json\n"
                '[\n'
                '  {"title": "为何单段硬切会毁掉阅读脉络", "start_seg_id": 1, "end_seg_id": 6},\n'
                '  {"title": "三阶段流水线如何把标题决策权收归主代理", "start_seg_id": 7, "end_seg_id": 12}\n'
                ']\n'
                "```\n",
                encoding="utf-8",
            )

            # Breakpoint C: Markdown fenced JSON is parsed seamlessly & auto-discovered
            parsed = parse_outline_ranges(outline_md)
            self.assertEqual(len(parsed), 2)
            self.assertEqual(parsed[0]["end_seg_id"], 6)
            discovered, src = discover_outline_ranges(ws.root / "work")
            self.assertEqual(src, outline_md)
            self.assertEqual(len(discovered or []), 2)

            metas = chunk_transcript(ws.load_transcript(), ws.root / "work" / "chunks", max_chars=260, outline_ranges=parsed)  # type: ignore[arg-type]
            self.assertEqual(len(metas), 2)
            self.assertEqual(metas[0].end_seg_id, 6)
            self.assertEqual(metas[1].start_seg_id, 7)

            # Breakpoint B part 1: multi-chunk polish MUST extract shared rules+outline into polish.shared.md,
            # forbid Markdown headings there, and avoid duplicating rules or outline inside each chunk packet
            pol_plans = builder.prepare_stages(["polish"], inline_text=True)
            self.assertEqual(len(pol_plans[0].packets), 2)
            self.assertTrue(pol_plans[0].shared_prompt_path)
            self.assertTrue(pol_plans[0].shared_prompt_rev)
            shared_txt = pol_plans[0].shared_prompt_text or ""
            self.assertIn("严禁输出任何 Markdown 标题行", shared_txt)
            self.assertNotIn("直接以清晰的语义 **H2 大章 → 递进 H3**", shared_txt)
            pol_txt = pol_plans[0].packets[0].prompt_text or ""
            self.assertIn(pol_plans[0].shared_prompt_path or "", pol_txt)
            self.assertNotIn("严禁输出任何 Markdown 标题行", pol_txt)

            # Simulate Phase 1 outputs (polished-02 leaks a heading to verify Phase 2 warning)
            (ws.root / "work" / "polished" / "polished-01.md").write_text(
                "**第一部分纯正文段落**，不含任何标题行。\n", encoding="utf-8"
            )
            (ws.root / "work" / "polished" / "polished-02.md").write_text(
                "### 子代理越权自造标题\n\n**第二部分正文段落**，模拟子代理违规输出标题。\n", encoding="utf-8"
            )

            # Breakpoint B part 2: Phase 2 `headings` creates body.raw.md + exposes body_raw_path + warns on leaked heading
            h_plans = builder.prepare_stages(["headings"], inline_text=True)
            self.assertEqual(h_plans[0].stage, "headings")
            self.assertTrue((ws.root / "work" / "body.raw.md").exists())
            self.assertEqual(h_plans[0].body_raw_path, str(ws.root / "work" / "body.raw.md"))
            self.assertIn("body_raw_path", h_plans[0].to_dict())
            self.assertTrue(h_plans[0].packets[0].target_path.endswith("body.md"))
            self.assertTrue(any("polished-02.md" in w for w in h_plans[0].warnings))

            # Assembling without body.md warns when multiple polished chunks exist
            (ws.root / "work" / "front.md").write_text("# 标题\n", encoding="utf-8")
            info_no_body = assemble_workspace_draft(ws)
            self.assertTrue(info_no_body["warnings"])

            # Writing work/body.md makes assemble use body.md cleanly with 0 warnings
            (ws.root / "work" / "body.md").write_text(
                "### 为何单段硬切会毁掉阅读脉络\n\n#### 真实问题\n\n**第一部分纯正文段落**。\n", encoding="utf-8"
            )
            info_with_body = assemble_workspace_draft(ws)
            self.assertEqual(info_with_body["warnings"], [])
            self.assertTrue(info_with_body["body_files"][0].endswith("body.md"))

    def test_auditor_heading_hygiene_replaces_no_h5_long_and_catches_fragmentation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            front = (
                "---\ntitle: 标题健康度测试\ntags: [测试]\n---\n\n"
                "# 标题健康度测试\n\n## 视频元信息\n\n| 字段 | 值 |\n|---|---|\n| 标题 | 测试 |\n\n"
                "## 核心总结\n\n**核心结论**清晰。\n\n## 关键知识点\n\n| 主题 | 核心要点 |\n|---|---|\n| **架构** | 清晰 |\n\n"
                "## 内容结构图\n\n```mermaid\nmindmap\n  root((测试))\n```\n\n"
            )
            back = (
                "\n\n---\n\n## 深度分析\n\n### 总体评价\n\n评价。\n\n### 背景信息补充\n\n背景。\n\n"
                "### 延伸扩展讨论\n\n#### 讨论一\n\n结论。\n\n### 相关阅读与延伸资源\n\n| 类别 | 作品 | 作者 | 价值 |\n|---|---|---|---|\n"
            )

            # 1. Long body (>13,000 chars) with healthy H3+H4 and 0 H5 MUST NOT emit NO_H5_LONG
            long_para = (
                "**核心论证推进**：作者从真实案例切入，逐步拆解其中的因果机制、历史背景与结构性约束，"
                "并通过前后对照说明表层现象与深层动因之间的逻辑链条，使读者能够沿着问题脉络持续推进理解。"
            ) * 14
            healthy_body = "## 视频内容整理\n\n"
            for i in range(1, 4):
                healthy_body += f"### 论证阶段{i}如何推动主线问题\n\n"
                for j in range(1, 4):
                    healthy_body += f"#### 子论点{i}之{j}的因果拆解\n\n{long_para}\n\n"
            # Include a code block with `###not_heading` to verify code fences are ignored
            healthy_body += "```python\n###not_a_markdown_heading\n```\n"

            healthy_path = root / "healthy.md"
            healthy_path.write_text(front + healthy_body + back, encoding="utf-8")
            rep_ok = audit_markdown_note(healthy_path, self.config, profile_name="full-polish")
            self.assertTrue(rep_ok.passed, msg=[e.to_dict() for e in rep_ok.errors])
            self.assertEqual([w.code for w in rep_ok.warnings], [])

            # 2. Fragmented note: malformed [[#####, dense headings, H5 > H4, short fragments, bloated H3 (>6 H4s)
            short_p = "**观点**：这是一段不到百字的短段落，被强行切成独立标题，破坏阅读脉络。"
            bad_body = "## 视频内容整理\n\n### 塞满无关小节的臃肿大章\n\n"
            for j in range(1, 8):
                bad_body += f"#### 碎小节{j}\n\n{short_p * 4}\n\n"
            bad_body += "### 第二章碎片化示例\n\n#### 唯一子节\n\n"
            for k in range(1, 10):
                bad_body += f"##### 过度细碎的五级标题{k}\n\n{short_p * 2}\n\n"
            bad_body += "[[##### 畸形双链拼标题\n\n###无空格畸形标题\n\n"

            bad_path = root / "fragmented.md"
            bad_path.write_text(front + bad_body + back, encoding="utf-8")
            rep_bad = audit_markdown_note(bad_path, self.config, profile_name="full-polish")
            self.assertFalse(rep_bad.passed)
            err_codes = {e.code for e in rep_bad.errors}
            warn_codes = {w.code for w in rep_bad.warnings}
            self.assertIn("MALFORMED_HEADING", err_codes)
            self.assertIn("HEADINGS_TOO_DENSE", warn_codes)
            self.assertIn("EXCESSIVE_H5", warn_codes)
            self.assertIn("SHORT_FRAGMENT_HEADINGS", warn_codes)
            self.assertIn("BLOATED_H3", warn_codes)
            self.assertNotIn("NO_H5_LONG", warn_codes)

    def test_outline_hints_flag_gaps_overlaps_and_order_without_filtering_source(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            chunks = Path(td) / "chunks"
            doc = TranscriptDoc("zh", "asr", "mock", [
                TranscriptSegment(i, i, i + 1, "这是重复强调。" if i in (40, 41) else f"第{i}段。")
                for i in range(1, 121)
            ])
            ranges = [
                {"start_seg_id": 1, "end_seg_id": 40},
                {"start_seg_id": 81, "end_seg_id": 120},
                {"start_seg_id": 42, "end_seg_id": 82},
                {"start_seg_id": 200, "end_seg_id": 300},
            ]
            warnings = []
            metas = chunk_transcript(doc, chunks, max_chars=100, min_tail_chars=0,
                                     outline_ranges=ranges, warnings=warnings)
            issues = {w["code"]: w for w in warnings}
            self.assertEqual(issues["UNCOVERED_SEGMENTS"]["segments"], [41])
            self.assertEqual(issues["UNCOVERED_SEGMENTS"]["text"], doc.segments[40].text)
            self.assertEqual(issues["OVERLAPPING_SEGMENTS"]["segments"], [81, 82])
            self.assertIn("OUTLINE_OUT_OF_ORDER", issues)
            self.assertIn("OUTLINE_RANGE_OUT_OF_BOUNDS", issues)
            emitted = [seg for m in metas for seg in parse_chunk_source_lines(
                (chunks / m.filename).read_text(encoding="utf-8"))]
            self.assertEqual([(s.id, s.text) for s in emitted], [(s.id, s.text) for s in doc.segments])

    def test_work_units_can_span_topics_and_keep_repeated_phrases_at_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            chunks = Path(td) / "chunks"
            doc = TranscriptDoc("zh", "asr", "mock", [
                TranscriptSegment(i, i, i + 1, "同一个词反复强调") for i in [3, 8, 11, 21, 22, 37]
            ])
            ranges = [
                {"start_seg_id": 3, "end_seg_id": 8},
                {"start_seg_id": 11, "end_seg_id": 21},
                {"start_seg_id": 22, "end_seg_id": 37},
            ]
            issues = []
            one = chunk_transcript(doc, chunks, max_chars=100, outline_ranges=ranges, warnings=issues)
            self.assertEqual(len(one), 1)
            self.assertFalse(issues)
            many = chunk_transcript(doc, chunks, max_chars=16, min_tail_chars=0,
                                    outline_ranges=[{"start_seg_id": 3, "end_seg_id": 37}])
            self.assertEqual([m.segment_count for m in many], [2, 2, 2])
            self.assertTrue(many[1].has_leading_duplicate)
            self.assertEqual(many[1].start_seg_id, 11)
            self.assertEqual(sum(m.segment_count for m in many), 6)

    def test_prose_only_outline_and_partial_merge_are_independent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = self._make_workspace(Path(td))
            work = ws.root / "work"
            outline = "从问题出发，先给反例，随后回到原来的条件。"
            (work / "outline.md").write_text(outline, encoding="utf-8")
            config = load_config(cli_overrides={"content": {"chunk_max_chars": 20, "min_tail_chars": 0}})
            builder = PromptPacketBuilder(config, ws)
            plan = builder.prepare_stages(["polish"], inline_text=True)[0]
            self.assertTrue(plan.needs_headings)
            self.assertFalse(plan.warnings)
            self.assertEqual(len(plan.packets), 3)
            self.assertTrue(plan.shared_prompt_path)
            self.assertIn(outline, plan.shared_prompt_text or "")
            self.assertIn(plan.shared_prompt_path or "", plan.packets[0].prompt_text or "")
            self.assertNotIn(outline, plan.packets[0].prompt_text or "")
            Path(plan.packets[0].target_path).write_text("已完成的正文", encoding="utf-8")
            (work / "polished/polished-04.md").write_text("上轮分片", encoding="utf-8")
            partial = builder.prepare_stages(["headings"], inline_text=True)[0]
            self.assertEqual(partial.warnings[0]["code"], "INCOMPLETE_POLISHED_CHUNKS")
            self.assertEqual(partial.warnings[0]["files"], ["polished-02.md", "polished-03.md"])
            self.assertNotIn("上轮分片", Path(partial.body_raw_path).read_text(encoding="utf-8"))
            self.assertEqual((work / "outline.md").read_text(encoding="utf-8"), outline)

    def test_stage_packets_do_not_leak_unrelated_modules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = self._make_workspace(Path(td))
            builder = PromptPacketBuilder(self.config, ws, profile_name="inline-raw",
                                          mixins=["deep-extension", "comments-curation", "fact-checking"])
            packets = {p.stage: p.packets[0].prompt_text for p in builder.prepare_stages(
                ["outline", "polish", "front", "comments", "back"], inline_text=True)}
            self.assertIn("不执行 AI 润色", packets["polish"])
            self.assertNotIn("润色完整正文", packets["polish"])
            self.assertNotIn("min_avg_chars_per_heading", packets["front"])
            self.assertIn("高信噪比克制原则", packets["polish"])
            for stage, body in packets.items():
                self.assertEqual("YAML Frontmatter" in body, stage == "front")
                self.assertEqual("向内独立检验" in body, stage == "back")
                self.assertEqual("summary_title" in body, stage == "comments")
                self.assertEqual("高信噪比克制原则" in body, stage == "polish")
                self.assertEqual("六级证据标签" in body, stage in ("back", "polish"))

    def test_single_argument_does_not_require_filler_chapters(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            note = Path(td) / "single.md"
            note.write_text(
                "# 原话\n\n导读。\n\n---\n\n<!-- ln:zone=body -->\n\n## 成立的条件\n\n"
                + "这是原话，微服雾重复说明原因。" * 90 +
                "\n\n---\n\n<!-- ln:zone=analysis -->\n\n## 深度分析\n\n### 条件改变时\n\n验证。\n",
                encoding="utf-8",
            )
            result = audit_markdown_note(note, self.config, profile_name="inline-raw",
                                         glossary=Glossary(aliases={"微服雾": "微服务"}))
            self.assertTrue(result.passed, result.errors)
            codes = {issue.code for issue in result.warnings}
            self.assertTrue({"LOW_MAJOR_HEADINGS", "FLAT_HEADINGS", "ASR_ALIAS_RESIDUAL"} <= codes)
            note.write_text(note.read_text(encoding="utf-8").replace("## 成立的条件", ""), encoding="utf-8")
            self.assertFalse(audit_markdown_note(note, self.config, profile_name="inline-raw").passed)

    def test_chunker_uses_pure_text_budget_and_merges_tiny_tail_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "chunks"

            # 1. Many short segments (150 x 15 chars = 2250 spoken chars < 3200): must stay 1 chunk (not inflated by +24 timestamps)
            short_segs = [
                TranscriptSegment(
                    id=i,
                    start_sec=float((i - 1) * 3),
                    end_sec=float(i * 3),
                    text="这是一句十五字的短字幕片段内容",  # 15 chars
                )
                for i in range(1, 151)
            ]
            doc_9min = TranscriptDoc(language="zh", origin="asr", provider="funasr:paraformer-zh", segments=short_segs)
            metas_9min = chunk_transcript(doc_9min, out_dir, max_chars=3200)
            self.assertEqual(len(metas_9min), 1)
            self.assertEqual(metas_9min[0].text_char_count, 2250)

            # 2. Tiny trailing sub-chunk (58 chars < 200) inside an outline section merges into previous chunk
            segs_tail = [
                TranscriptSegment(id=i, start_sec=float(i), end_sec=float(i + 1), text="甲" * 100)
                for i in range(1, 33)  # 3200 spoken chars
            ] + [
                TranscriptSegment(id=33, start_sec=33.0, end_sec=34.0, text="乙" * 29),
                TranscriptSegment(id=34, start_sec=34.0, end_sec=35.0, text="丙" * 29),  # 58 chars tail
            ]
            doc_tail = TranscriptDoc(language="zh", origin="asr", provider="funasr:paraformer-zh", segments=segs_tail)
            metas_merged = chunk_transcript(
                doc_tail,
                out_dir,
                max_chars=3200,
                min_tail_chars=200,
                outline_ranges=[{"title": "第一章", "start_seg_id": 1, "end_seg_id": 34}],
            )
            self.assertEqual(len(metas_merged), 1)
            self.assertEqual(metas_merged[0].end_seg_id, 34)
            self.assertEqual(metas_merged[0].text_char_count, 3258)

            # 3. Disabling min_tail_chars (0) preserves raw 2-chunk split
            metas_unmerged = chunk_transcript(doc_tail, out_dir, max_chars=3200, min_tail_chars=0)
            self.assertEqual(len(metas_unmerged), 2)
            self.assertEqual(metas_unmerged[1].text_char_count, 58)

            # 4. Substantial trailing chunk (>= 200 chars) stays a separate chunk
            segs_big_tail = segs_tail[:-2] + [
                TranscriptSegment(id=33, start_sec=33.0, end_sec=36.0, text="丁" * 350)
            ]
            doc_big_tail = TranscriptDoc(language="zh", origin="asr", provider="funasr:paraformer-zh", segments=segs_big_tail)
            metas_two = chunk_transcript(doc_big_tail, out_dir, max_chars=3200, min_tail_chars=200)
            self.assertEqual(len(metas_two), 2)
            self.assertEqual(metas_two[1].text_char_count, 350)

    def test_prepare_embeds_profile_schema_numeric_gates_into_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = self._make_workspace(Path(td))

            # Outline planning is semantic. Only stages that write final headings need density rules.
            builder = PromptPacketBuilder(self.config, ws, profile_name="full-polish")
            out_plan = builder.prepare_stages(["outline"], inline_text=True)[0]
            out_txt = out_plan.packets[0].prompt_text or ""
            self.assertNotIn("min_major_headings", out_txt)
            self.assertNotIn("min_avg_chars_per_heading", out_txt)
            self.assertNotIn("max_sub_per_major", out_txt)

            (ws.root / "work" / "polished" / "polished-01.md").write_text("**第一段正文**。\n", encoding="utf-8")
            head_plan = builder.prepare_stages(["headings"], inline_text=True)[0]
            head_txt = head_plan.packets[0].prompt_text or ""
            self.assertIn("max_sub_per_major: 6", head_txt)
            self.assertIn("min_avg_chars_per_heading: 320", head_txt)
            self.assertIn("short_heading_max_chars: 180", head_txt)
            self.assertIn("min_bold: 8", head_txt)
            self.assertIn("min_major_headings >= 2", head_txt)
            self.assertIn("无需为此拆段", head_txt)

            front_txt = builder.prepare_stages(["front"], inline_text=True)[0].packets[0].prompt_text or ""
            self.assertIn("FRONT_CLUTTER_H2", front_txt)
            back_txt = builder.prepare_stages(["back"], inline_text=True)[0].packets[0].prompt_text or ""
            self.assertIn("REPEATED_ANALYSIS_PREFIX", back_txt)
            self.assertIn("META_PROMPT_LEAK", back_txt)

            # concise profile renders its own different numbers (200 / 120 / 4)
            concise_builder = PromptPacketBuilder(self.config, ws, profile_name="concise")
            concise_plan = concise_builder.prepare_stages(["headings"], inline_text=True)[0]
            concise_txt = concise_plan.packets[0].prompt_text or ""
            self.assertIn("min_avg_chars_per_heading: 200", concise_txt)
            self.assertIn("short_heading_max_chars: 120", concise_txt)
            self.assertIn("min_bold: 4", concise_txt)

    def test_glossary_strict_error_and_short_note_audit_and_long_front_back_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Missing glossary raises GLOSSARY_NOT_FOUND instead of silent ignore
            with self.assertRaises(ConfigOrAuthError) as g_ctx:
                load_glossaries(["does_not_exist_glossary"], self.config)
            self.assertEqual(g_ctx.exception.code, "GLOSSARY_NOT_FOUND")
            self.assertTrue(g_ctx.exception.suggested_action)

            # 2. Short non-video note (<800 chars) with `## 内容整理`, 1 H3, 0 H4, 3 bolds passes full-polish audit
            short_note = root / "short_web.md"
            short_note.write_text(
                "---\ntitle: 短文测试\ntags: [测试]\n---\n\n# 短文测试\n\n## 来源元信息\n\n表\n\n"
                "## 核心总结\n\n**结论**清晰。\n\n## 关键知识点\n\n表\n\n"
                "## 内容结构图\n\n```mermaid\nmindmap\n  root((测试))\n```\n\n"
                "## 内容整理\n\n### 核心观点\n\n**第一点**，说明问题背景；**第二点**，拆解核心原因；**第三点**，给出落地建议。\n\n"
                "---\n\n## 深度分析\n\n### 总体评价\n\n好。\n\n### 背景信息补充\n\n补。\n\n"
                "### 延伸扩展讨论\n\n#### 讨论\n\n结论。\n\n### 相关阅读与延伸资源\n\n表。\n",
                encoding="utf-8",
            )
            rep_short = audit_markdown_note(short_note, self.config, profile_name="full-polish")
            self.assertTrue(rep_short.passed, msg=[e.to_dict() for e in rep_short.errors])

            # 3. Very long transcript (>24,000 chars) emits explicit truncation notice & injects outline into back
            ws = Workspace.for_source(root / "ws", "bilibili", "BV1long25k00")
            ws.save_meta(MediaMeta(source_id="BV1long25k00", platform="bilibili", title="超长课", author="讲师"))
            ws.save_transcript(
                TranscriptDoc(
                    language="zh",
                    origin="asr",
                    provider="funasr:paraformer-zh",
                    segments=[TranscriptSegment(id=1, start_sec=0.0, end_sec=3600.0, text="长文内容测试" * 4500)],
                )
            )
            (ws.root / "work" / "outline.md").write_text("# 大纲\n- 关键章节点\n", encoding="utf-8")
            builder = PromptPacketBuilder(self.config, ws, profile_name="full-polish")
            back_plan = builder.prepare_stages(["back"], inline_text=True)[0]
            self.assertTrue(back_plan.warnings)
            back_txt = back_plan.packets[0].prompt_text or ""
            self.assertIn("关键章节点", back_txt)
            self.assertIn("已截断", back_txt)

    def test_v4_adaptive_h2_auditor_anti_template_and_skipped_levels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            long_para = (
                "**核心论证推进**：作者从真实案例切入，逐步拆解其中的因果机制、历史背景与结构性约束，"
                "并通过前后对照说明表层现象与深层动因之间的逻辑链条，使读者能够沿着问题脉络持续推进理解。"
            ) * 14

            # 1. Healthy v4 note (clean front, H2->H3->H4 body, free H3/H4 deep analysis, 0 errors & 0 warnings)
            healthy_v4 = root / "v4_healthy.md"
            healthy_v4.write_text(
                "---\ntitle: 弹性大纲测试\ntags: [测试]\n---\n\n"
                "# 弹性大纲测试\n\n"
                "> [!info]- 来源信息\n> 平台：YouTube\n\n"
                "**开篇导读**：本片拆解了核心因果链并检验其适用条件。\n\n"
                "---\n\n<!-- ln:zone=body -->\n\n"
                f"## 第一章：提出问题与历史起点\n\n### 核心痛点的现实切片\n\n{long_para}\n\n"
                f"### 历史起点的制度约束\n\n{long_para}\n\n"
                f"## 第二章：机制拆解与边界检验\n\n### 主机制如何运转\n\n{long_para}\n\n"
                f"#### 并列维度一：短期传导\n\n{long_para}\n\n"
                f"#### 并列维度二：长期约束\n\n{long_para}\n\n"
                "---\n\n<!-- ln:zone=analysis -->\n\n"
                "## 深度分析\n\n整体而言，本片证据链扎实但存在两处边界。\n\n"
                "### 瑞典式快刀出清为何无法直接复制？\n\n"
                "1. **汇率贬值缓冲**：小型开放经济体可借本币大贬拉动出口。\n"
                "2. **家庭债务结构**：不同经济体的个人破产保护制度差异极大。\n\n"
                "#### 排序逆转的条件\n\n只有当中央财政先建立直达家庭的安全网时，快速出清才不会加速通缩。\n\n"
                "### 每年一万亿是一次性投入还是永久承诺？\n\n静态算术必须放进人口老龄化曲线中重新测算。\n",
                encoding="utf-8",
            )
            rep_ok = audit_markdown_note(healthy_v4, self.config, profile_name="full-polish")
            self.assertTrue(rep_ok.passed, msg=[e.to_dict() for e in rep_ok.errors])
            self.assertEqual(rep_ok.warnings, [], msg=[w.to_dict() for w in rep_ok.warnings])
            self.assertEqual(rep_ok.metrics["zone_mode"], "anchored")
            self.assertEqual(rep_ok.metrics["h2"], 2)
            self.assertEqual(rep_ok.metrics["h3"], 3)
            self.assertEqual(rep_ok.metrics["h4"], 2)

            # 2. Standalone v4 note without HTML zone comments + mid-body `---` still infers cleanly
            inferred_v4 = root / "v4_inferred.md"
            inferred_text = healthy_v4.read_text(encoding="utf-8")
            inferred_text = inferred_text.replace("<!-- ln:zone=body -->\n\n", "").replace("<!-- ln:zone=analysis -->\n\n", "")
            inferred_text = inferred_text.replace("## 第二章：", "---\n\n## 第二章：")
            inferred_v4.write_text(inferred_text, encoding="utf-8")
            rep_inf = audit_markdown_note(inferred_v4, self.config, profile_name="full-polish")
            self.assertTrue(rep_inf.passed, msg=[e.to_dict() for e in rep_inf.errors])
            self.assertEqual(rep_inf.warnings, [], msg=[w.to_dict() for w in rep_inf.warnings])
            self.assertEqual(rep_inf.metrics["zone_mode"], "h2_inferred")

            # 3. Faulty v4 note triggers FRONT_CLUTTER_H2, SKIPPED_HEADING_LEVEL, EXCESSIVE_DEEP_HEADINGS,
            #    BLOATED_MAJOR_SECTION, REPEATED_ANALYSIS_PREFIX, and META_PROMPT_LEAK
            faulty_v4 = root / "v4_faulty.md"
            bloated_h3s = "\n\n".join(f"### 拥挤子节{i}\n\n{long_para}" for i in range(1, 8))
            faulty_v4.write_text(
                "---\ntitle: 问题样本\ntags: [测试]\n---\n\n"
                "# 问题样本\n\n## 核心总结\n\n这段放了多余的导读 H2。\n\n"
                "---\n\n<!-- ln:zone=body -->\n\n"
                f"## 第一章：臃肿且跳级\n\n#### 跳级直接进四级\n\n{long_para}\n\n"
                f"##### 正文不该出现五级\n\n{long_para}\n\n"
                f"## 第二章：塞入过多小节\n\n{bloated_h3s}\n\n"
                "---\n\n<!-- ln:zone=analysis -->\n\n"
                "## 深度分析\n\n"
                "#### 深度分析直接跳四级\n\n内容。\n\n"
                "### 焦点一\n\n**问题还原与检验标准**：甲。\n\n**独立检验与机制对比**：乙。\n\n**对照与迁移**：丙。\n\n"
                "### 焦点二\n\n**问题还原与检验标准**：甲。\n\n**独立检验与口径校准**：乙。\n\n**对照与迁移**：丙。\n\n"
                "### 知识迁移实战：焦点三\n\n**问题还原**：甲。\n\n**独立检验**：乙。\n\n**对照与迁移**：丙。\n",
                encoding="utf-8",
            )
            rep_bad = audit_markdown_note(faulty_v4, self.config, profile_name="full-polish")
            warn_codes = {w.code for w in rep_bad.warnings}
            self.assertIn("FRONT_CLUTTER_H2", warn_codes)
            self.assertIn("SKIPPED_HEADING_LEVEL", warn_codes)
            self.assertIn("EXCESSIVE_DEEP_HEADINGS", warn_codes)
            self.assertIn("BLOATED_MAJOR_SECTION", warn_codes)
            self.assertIn("REPEATED_ANALYSIS_PREFIX", warn_codes)
            self.assertIn("META_PROMPT_LEAK", warn_codes)

    def test_back_stage_context_enrichment_focus_comments_callouts_and_related_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._make_workspace(root / "ws")

            # Prepare sibling notes directory (including one with matching videoId that MUST be excluded)
            sib_dir = root / "notes"
            sib_dir.mkdir()
            (sib_dir / "当前笔记旧名.md").write_text(
                "---\ntitle: 架构设计测试\nvideoId: BV1test12345\n---\n\n## 深度分析\n\n### 不应出现的自身标题\n",
                encoding="utf-8",
            )
            (sib_dir / "同系列前篇.md").write_text(
                "---\ntitle: 同系列前篇\nvideoId: BV1other9999\nconcepts:\n  - 服务网格\n  - 尾延迟放大\n---\n\n"
                "# 同系列前篇\n\n## 深度分析\n\n### 分布式缓存一致性为何难以兼顾？\n\n参考《系统设计导论》与《分布式原理》。\n",
                encoding="utf-8",
            )

            # Write body.md with a verification callout (no selected_comments.json yet -> falls back to raw comments)
            (ws.root / "work" / "body.md").write_text(
                "## 第一章\n\n正文内容。\n\n> [!warning] 口径提醒\n> 平均延迟与尾延迟指标存在表面张力，需结合分位解释。\n",
                encoding="utf-8",
            )

            builder = PromptPacketBuilder(
                self.config,
                ws,
                profile_name="full-polish",
                mixins=["fact-checking"],
                focus=["重点检验分层边界何时反转"],
                related_dir=sib_dir,
            )
            back_plan = builder.prepare_stages(["back"], inline_text=True)[0]
            back_txt = back_plan.packets[0].prompt_text or ""

            self.assertIn("重点检验分层边界何时反转", back_txt)
            self.assertIn("口径提醒", back_txt)
            self.assertIn("反驳一下：不要为了抽象而过度设计", back_txt)
            self.assertIn("[[同系列前篇]]", back_txt)
            self.assertIn("分布式缓存一致性为何难以兼顾？", back_txt)
            self.assertIn("《系统设计导论》", back_txt)
            self.assertNotIn("不应出现的自身标题", back_txt)
            self.assertIn("[学术核实]", back_txt)
            self.assertEqual(back_plan.warnings, [])

            # Nonexistent related_dir emits warning cleanly without crashing
            bad_rel_builder = PromptPacketBuilder(
                self.config,
                ws,
                profile_name="full-polish",
                related_dir=root / "no_such_dir",
            )
            bad_rel_plan = bad_rel_builder.prepare_stages(["back"], inline_text=True)[0]
            self.assertTrue(any("--related-dir" in w for w in bad_rel_plan.warnings))

            # Direct helper check
            digest = extract_related_notes_digest(sib_dir, exclude_source_id="BV1test12345")
            self.assertIn("同系列前篇", digest)
            self.assertNotIn("当前笔记旧名", digest)

    def test_review_regressions_assembler_auditor_and_context_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. P0-1 & P0-4: assembler edge `---` on body/back with internal `---`, idempotent re-assembly,
            #    inline code `` `> [!note]` `` preservation, indented list callout, and missing rpid warning
            ws = self._make_workspace(root / "ws_asm")
            ws.save_comments(
                [
                    CommentItem(rpid="r1", author="观众甲", text="第一行\n第二行\n   第三行", likes=200),
                    CommentItem(rpid="r2", author="观众乙", text="第二条评论", likes=50),
                ]
            )
            (ws.root / "work" / "front.md").write_text(
                "\ufeff---\ntitle: 边界测试\ntags: [测试]\n---\n\n# 边界测试\n\n导读。\n\n---\n",
                encoding="utf-8",
            )
            (ws.root / "work" / "body.md").write_text(
                "---\n\n## 第一章\n\n### 子节一\n\n"
                "**加粗一**，**加粗二**，**加粗三**，**加粗四**，**加粗五**，**加粗六**，**加粗七**，**加粗八**。"
                "示例：正文说明不要乱写 `> [!note]` 和 `### 标题` 语法。\n\n"
                "- 列表项\n  > [!note] 缩进提示\n  > 保留缩进。\n\n"
                "---\n\n## 第二章\n\n### 子节二\n\n第二章正文，含足够标点与内容。\n\n---\n",
                encoding="utf-8",
            )
            (ws.root / "work" / "selected_comments.json").write_text(
                json.dumps(
                    {
                        "selected": [
                            {"rpid": "r1", "summary_title": "多行高赞", "value_type": "反驳"},
                            {"rpid": "r_missing", "summary_title": "幻觉评论", "value_type": "补充"},
                        ],
                        "synthesis": "这是最重要的综合总结，绝不能在截断时被裁掉。",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (ws.root / "work" / "back.md").write_text(
                "---\n\n## 深度分析\n\n总体评价。\n\n---\n\n### 焦点一\n\n分析内容。\n",
                encoding="utf-8",
            )
            asm1 = assemble_workspace_draft(ws)
            draft1 = Path(asm1["draft_path"]).read_text(encoding="utf-8")
            self.assertEqual(asm1["comments_selected"], 1)
            self.assertTrue(any("r_missing" in w for w in asm1["warnings"]))
            self.assertIn("`> [!note]`", draft1)
            self.assertIn("`### 标题`", draft1)
            self.assertIn("- 列表项\n  > [!note] 缩进提示", draft1)
            self.assertNotIn("<!-- ln:zone=body -->\n\n---", draft1)
            self.assertNotIn("<!-- ln:zone=analysis -->\n\n---", draft1)
            # Idempotency check
            asm2 = assemble_workspace_draft(ws)
            self.assertEqual(draft1, Path(asm2["draft_path"]).read_text(encoding="utf-8"))

            # Audit MUST pass cleanly despite inline `` `> [!note]` `` and `` `### 标题` ``
            rep = audit_markdown_note(ws.draft_path, self.config, profile_name="full-polish")
            self.assertTrue(rep.passed, msg=[e.to_dict() for e in rep.errors])

            # 2. P0-3 & P2-2: back comments digest collapses multiline raw comments AND preserves synthesis first
            b_sel = PromptPacketBuilder(self.config, ws, profile_name="full-polish")
            back_sel_txt = b_sel.prepare_stages(["back"], inline_text=True)[0].packets[0].prompt_text or ""
            self.assertIn("**评论综合总结**：这是最重要的综合总结", back_sel_txt)
            self.assertIn("第一行 第二行 第三行", back_sel_txt)

            (ws.root / "work" / "selected_comments.json").unlink()
            back_raw_txt = b_sel.prepare_stages(["back"], inline_text=True)[0].packets[0].prompt_text or ""
            self.assertIn("（200赞 · @观众甲）第一行 第二行 第三行", back_raw_txt)

            # 3. P1-1: inner colon `**问题还原：**` caught at >=2 subsections, while `中国的财政/出口/人口` NOT false-flagged!
            p1_fp = root / "no_fp.md"
            p1_fp.write_text(
                "---\ntitle: 正常分析\n---\n\n# 正常分析\n\n导读。\n\n---\n\n<!-- ln:zone=body -->\n\n"
                "## 第一章\n\n### 子一\n\n**甲**、**乙**、**丙**，短文正文。\n\n---\n\n<!-- ln:zone=analysis -->\n\n"
                "## 深度分析\n\n"
                "### 焦点一\n\n- **中国的财政体制**：内容。\n\n"
                "### 焦点二\n\n- **中国的出口结构**：内容。\n\n"
                "### 焦点三\n\n- **中国的人口周期**：内容。\n",
                encoding="utf-8",
            )
            rep_fp = audit_markdown_note(p1_fp, self.config, profile_name="full-polish")
            self.assertNotIn("REPEATED_ANALYSIS_PREFIX", {w.code for w in rep_fp.warnings})

            p1_fn = root / "inner_colon.md"
            p1_fn.write_text(
                "---\ntitle: 内冒号八股\n---\n\n# 内冒号八股\n\n导读。\n\n---\n\n<!-- ln:zone=body -->\n\n"
                "## 第一章\n\n### 子一\n\n**甲**、**乙**、**丙**，短文正文。\n\n---\n\n<!-- ln:zone=analysis -->\n\n"
                "## 深度分析\n\n"
                "### 焦点一\n\n**问题还原：** 甲。\n\n**独立检验：** 乙。\n\n"
                "### 焦点二\n\n**问题还原：** 甲。\n\n**独立检验：** 乙。\n",
                encoding="utf-8",
            )
            rep_fn = audit_markdown_note(p1_fn, self.config, profile_name="full-polish")
            self.assertIn("REPEATED_ANALYSIS_PREFIX", {w.code for w in rep_fn.warnings})

            # 4. P1-2 & P1-3: front `###` caught by FRONT_CLUTTER_H2 + SKIPPED_HEADING_LEVEL;
            #    legacy `## 视频内容整理 -> ####` caught by SKIPPED_HEADING_LEVEL; H5 does NOT mask H4 > H3
            p1_skip = root / "front_h3_and_deep.md"
            p1_skip.write_text(
                "---\ntitle: 跳级测试\n---\n\n# 跳级测试\n\n### 偷偷藏在导读的三级标题\n\n导读。\n\n"
                "---\n\n<!-- ln:zone=body -->\n\n"
                "### 正文开头孤立三级\n\n**甲**、**乙**、**丙**。\n\n"
                "## 第一章\n\n### 子一\n\n#### 细1\n\n#### 细2\n\n#### 细3\n\n##### 五级\n\n正文。\n\n"
                "## 第二章\n\n正文。\n\n---\n\n<!-- ln:zone=analysis -->\n\n## 深度分析\n\n### 焦点一\n\n内容。\n",
                encoding="utf-8",
            )
            rep_skip = audit_markdown_note(p1_skip, self.config, profile_name="full-polish")
            skip_warns = [w.code for w in rep_skip.warnings]
            self.assertIn("FRONT_CLUTTER_H2", skip_warns)
            self.assertIn("SKIPPED_HEADING_LEVEL", skip_warns)
            self.assertGreaterEqual(skip_warns.count("EXCESSIVE_DEEP_HEADINGS"), 2)

            v3_skip = root / "v3_skip.md"
            v3_skip.write_text(
                "---\ntitle: 旧版跳级\n---\n\n# 旧版跳级\n\n## 视频内容整理\n\n#### 直接跳四级\n\n**甲**、**乙**、**丙**。\n\n"
                "### 正章一\n\n正文。\n\n## 深度分析\n\n### 焦点\n\n内容。\n",
                encoding="utf-8",
            )
            rep_v3_skip = audit_markdown_note(v3_skip, self.config, profile_name="full-polish")
            self.assertIn("SKIPPED_HEADING_LEVEL", {w.code for w in rep_v3_skip.warnings})

            # 5. P1-4: All 4 profiles in Phase 1 multi-chunk polish have NO conflicting heading rule,
            #    full-polish retains ad-deletion rule, front.prompt.md does NOT demand `## 深度分析`
            long_ws = Workspace.for_source(root / "ws_long", "bilibili", "BV1allprof01")
            long_ws.save_meta(MediaMeta(source_id="BV1allprof01", platform="bilibili", title="全模式测试", author="UP"))
            long_ws.save_transcript(
                TranscriptDoc(
                    language="zh",
                    origin="platform",
                    provider="bili",
                    segments=[
                        TranscriptSegment(id=i, start_sec=float(i * 10), end_sec=float((i + 1) * 10), text="甲" * 100)
                        for i in range(1, 8)
                    ],
                )
            )
            (long_ws.root / "work" / "outline.md").write_text(
                '```json\n[{"title":"章一","start_seg_id":1,"end_seg_id":4},{"title":"章二","start_seg_id":5,"end_seg_id":7}]\n```',
                encoding="utf-8",
            )
            small_cfg = load_config(cli_overrides={"content": {"chunk_max_chars": 300}})
            for prof in ("full-polish", "concise", "inline-raw", "interview"):
                pb = PromptPacketBuilder(small_cfg, long_ws, profile_name=prof, focus=["用户焦点A"])
                pol_plan = pb.prepare_stages(["polish"], inline_text=True)[0]
                shared_txt = pol_plan.shared_prompt_text or ""
                pol_txt = pol_plan.packets[0].prompt_text or ""
                self.assertIn("严禁输出任何 Markdown 标题行", shared_txt, prof)
                self.assertNotIn("直接以语义 **H2** 组织主干阶段", shared_txt, prof)
                self.assertIn(pol_plan.shared_prompt_path or "", pol_txt, prof)
                self.assertNotIn("严禁输出任何 Markdown 标题行", pol_txt, prof)
                if prof == "full-polish":
                    self.assertIn("商务广告", shared_txt)
                if prof == "concise":
                    self.assertNotIn("不删减作者论述", shared_txt)
                front_txt = pb.prepare_stages(["front"], inline_text=True)[0].packets[0].prompt_text or ""
                self.assertNotIn("必备入口章节：`## 深度分析`", front_txt, prof)
                self.assertIn("用户焦点A", front_txt, prof)

            # 6. P1-6: extract_related_notes_digest handles inline concepts `[a, b]` & web/sanitized-title self-exclusion
            rel_dir = root / "rel_notes"
            rel_dir.mkdir()
            (rel_dir / "架构设计 第一讲.md").write_text(
                '\ufeff---\ntitle: "架构设计：第一讲"\nsourceType: web\nsourceUrl: https://example.com/1\nconcepts: [分层, 解耦]\n---\n\n'
                "# 架构设计：第一讲\n\n## 深度分析\n\n### 自身标题\n",
                encoding="utf-8",
            )
            (rel_dir / "前作笔记.md").write_text(
                "\ufeff---\ntitle: 前作笔记\nconcepts: [背压控制, 尾延迟]\n---\n\n"
                "# 前作笔记\n\n## 深度分析\n\n### 背压控制边界\n",
                encoding="utf-8",
            )
            rel_digest = extract_related_notes_digest(
                rel_dir, exclude_title="架构设计：第一讲", exclude_url="https://example.com/1"
            )
            self.assertNotIn("自身标题", rel_digest)
            self.assertIn("背压控制", rel_digest)
            self.assertIn("尾延迟", rel_digest)

            # 7. P2-1: interview dialogue blocks `> **主持人**：...` count toward bold & ASR alias audit
            iv_note = root / "interview.md"
            iv_note.write_text(
                "---\ntitle: 访谈\n---\n\n# 访谈\n\n导读。\n\n---\n\n<!-- ln:zone=body -->\n\n"
                "## 第一轮交锋\n\n### 核心分歧\n\n"
                "> **主持人**：请问**核心机制**是什么？\n"
                "> **嘉宾**：关键在**背压控制**、**熔断策略**、**队列隔离**、**重试退避**、**链路采样**、**微服雾**。\n\n"
                "## 第二轮交锋\n\n### 收束\n\n> **嘉宾**：总结观点。\n\n"
                "---\n\n<!-- ln:zone=analysis -->\n\n## 深度分析\n\n### 焦点\n\n内容。\n",
                encoding="utf-8",
            )
            rep_iv = audit_markdown_note(
                iv_note, self.config, profile_name="interview", glossary=Glossary(aliases={"微服雾": "微服务"})
            )
            self.assertGreaterEqual(rep_iv.metrics["bold"], 8)
            self.assertTrue(any(e.code == "ASR_ALIAS_RESIDUAL" for e in rep_iv.errors))

    def test_v41_mixed_evidence_tag_warning_and_unlimited_reading_table_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Valid canonical tags (including `[解释/评论]`, separate `[官方确认]` + `[媒体核实]`, and fenced examples)
            #    must NOT trigger MIXED_EVIDENCE_TAG
            clean_note = root / "ev_clean.md"
            clean_note.write_text(
                "---\ntitle: 规范标签\n---\n\n# 规范标签\n\n导读。\n\n---\n\n<!-- ln:zone=body -->\n\n"
                "## 第一章\n\n### 子一\n\n**甲**、**乙**、**丙**，短文正文。\n\n"
                "> [!info] 事实核验（口径）\n"
                "> `[官方确认]` 数据属实；`[媒体核实]` 报道一致；`[解释/评论]` 口径差异属于推演。\n\n"
                "> [!note] 评论说明\n> [注] 观众观点，不代表事实。\n\n"
                "```markdown\n`[官方确认/媒体核实]` 仅作为代码围栏内反例展示。\n```\n\n"
                "---\n\n<!-- ln:zone=analysis -->\n\n## 深度分析\n\n### 焦点一\n\n分析。\n",
                encoding="utf-8",
            )
            rep_clean = audit_markdown_note(clean_note, self.config, profile_name="full-polish")
            self.assertTrue(rep_clean.passed, msg=[e.to_dict() for e in rep_clean.errors])
            self.assertNotIn("MIXED_EVIDENCE_TAG", {w.code for w in rep_clean.warnings})

            # 2. Slash-joined tag and ad-hoc backticked Chinese bracket tag inside fact-check callout MUST trigger warning
            bad_ev_note = root / "ev_bad.md"
            bad_ev_note.write_text(
                "---\ntitle: 混合标签\n---\n\n# 混合标签\n\n导读。\n\n---\n\n<!-- ln:zone=body -->\n\n"
                "## 第一章\n\n### 子一\n\n**甲**、**乙**、**丙**，短文正文。\n\n"
                "> [!info] 事实核验（双源混合）\n"
                "> `[官方确认/媒体核实]` 混标示例；`[口径提醒]` 自造标签示例。\n\n"
                "---\n\n<!-- ln:zone=analysis -->\n\n## 深度分析\n\n### 焦点一\n\n分析。\n",
                encoding="utf-8",
            )
            rep_bad = audit_markdown_note(bad_ev_note, self.config, profile_name="full-polish")
            self.assertTrue(rep_bad.passed)  # Soft warning only, non-blocking
            ev_warns = [w for w in rep_bad.warnings if w.code == "MIXED_EVIDENCE_TAG"]
            self.assertEqual(len(ev_warns), 1)
            self.assertIn("官方确认/媒体核实", ev_warns[0].message)
            self.assertIn("口径提醒", ev_warns[0].message)

            # 3. Unlimited layered reading-resources table + English italic titles + reading H3 filtering in related_dir
            rel_dir = root / "series"
            rel_dir.mkdir()
            (rel_dir / "前篇一.md").write_text(
                "---\ntitle: 前篇一\nconcepts: [尾延迟]\n---\n\n# 前篇一\n\n## 深度分析\n\n"
                "### 尾延迟为何在高负载下放大？\n\n核心检验。\n\n"
                "### 值得对照阅读的一手文献\n\n"
                "- Example Author (2024), *Scaling the \"Control Plane\"*, Systems Journal\n\n"
                "### 相关阅读与延伸资源\n\n"
                "| 类别 | 作品 / 资料 | 作者 / 来源 | 阅读价值 |\n"
                "| :--- | :--- | :--- | :--- |\n"
                "| 同库关联 | [[另一篇笔记]] | 示例作者 | 互链 |\n"
                "| 入门桥梁 | 《书一》 | 甲 | 价值 |\n"
                "| 入门桥梁 | 《书二》 | 乙 | 价值 |\n"
                "| 一手原典 | 《书三》 | 丙 | 价值 |\n"
                "| 一手原典 | 《书四》 | 丁 | 价值 |\n"
                "| 一手原典 | 《书五》 | 戊 | 价值 |\n"
                "| 一手原典 | 《书六》 | 己 | 价值 |\n"
                "| 一手原典 | 《书七》 | 庚 | 价值 |\n"
                "| 国际数据 | Global Systems Benchmark Report (2026) | Benchmark Org | 跨系统对照 |\n"
                "| 反方视角 | *Queues Are Not Databases* | Sample & Demo | 架构边界 |\n",
                encoding="utf-8",
            )
            digest = extract_related_notes_digest(rel_dir)
            self.assertIn("尾延迟为何在高负载下放大？", digest)
            self.assertNotIn("值得对照阅读的一手文献", digest)
            self.assertNotIn("相关阅读与延伸资源", digest)
            self.assertNotIn("[[另一篇笔记]]", digest)
            self.assertIn("《书七》", digest)  # Exceeds old 6-book cap
            self.assertIn("Global Systems Benchmark Report (2026)", digest)
            self.assertIn("Queues Are Not Databases", digest)
            self.assertIn('Scaling the "Control Plane"', digest)

            # 4. Back stage prompt packet carries Option A dual-wing + unlimited reading table + universal rules
            ws = self._make_workspace(root / "ws_v41")
            builder = PromptPacketBuilder(self.config, ws, profile_name="full-polish", mixins=["fact-checking"])
            back_txt = builder.prepare_stages(["back"], inline_text=True)[0].packets[0].prompt_text or ""
            self.assertIn("向内独立检验", back_txt)
            self.assertIn("向外延伸扩展", back_txt)
            self.assertIn("相关阅读与延伸资源", back_txt)
            self.assertIn("不限制数量", back_txt)
            self.assertIn("可建笔记", back_txt)
            self.assertIn("MIXED_EVIDENCE_TAG", back_txt)
            self.assertIn("存量与增量", back_txt)
            self.assertIn("分层切片", back_txt)
            self.assertIn("六级证据标签", back_txt)
            self.assertNotIn("高信噪比克制原则", back_txt)
            self.assertNotIn("关键帧 OCR", back_txt)

    def test_v41_comment_handle_dedup_and_reading_table_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. render_comments_section & back raw-comment digest NEVER emit double `@@`
            #    even when legacy comments.json stores `@handle` or `@@handle`
            comments = [
                CommentItem(rpid="yt-1", author="@viewer_one", text="很有启发", likes=495, rank=1),
                CommentItem(rpid="yt-2", author="@@viewer_two", text="补充反例", likes=120, rank=2),
                CommentItem(rpid="yt-3", author="", text="匿名观点", likes=10, rank=3),
            ]
            selection = {
                "selected": [
                    {"rpid": "yt-1", "summary_title": "焦点一", "note": "备注"},
                    {"rpid": "yt-2", "summary_title": "", "note": ""},
                    {"rpid": "yt-3", "summary_title": "", "note": ""},
                ],
                "synthesis": "综合说明。",
            }
            rendered = render_comments_section(comments, selection, platform="youtube")
            self.assertIn("@viewer_one）**", rendered)
            self.assertIn("@viewer_two）**", rendered)
            self.assertIn("@匿名用户）**", rendered)
            self.assertNotIn("@@", rendered)

            ws = self._make_workspace(root / "ws_at")
            ws.save_comments(comments)
            builder = PromptPacketBuilder(self.config, ws, profile_name="full-polish")
            back_txt = builder.prepare_stages(["back"], inline_text=True)[0].packets[0].prompt_text or ""
            self.assertIn("@viewer_one）很有启发", back_txt)
            self.assertIn("@viewer_two）补充反例", back_txt)
            self.assertNotIn("@@", back_txt)

            # 2. Reading-table priority: inline prose statutes must NOT crowd out reading-table entries,
            #    mixed Chinese+English cells keep BOTH works without duplicating parenthetical subtitles/journals,
            #    and en-dash English titles are extracted intact.
            rel_dir = root / "series_priority"
            rel_dir.mkdir()
            (rel_dir / "复盘篇.md").write_text(
                "---\ntitle: 复盘篇\nconcepts: [背压控制]\n---\n\n# 复盘篇\n\n## 深度分析\n\n"
                "### 队列过载拆解\n\n根据《数据法》、《安全条例》、《通信公约》与《运行宪章》规定，另有《分布式系统研究论文集》讨论。\n\n"
                "### 相关阅读与延伸资源\n\n"
                "| 类别 | 作品 / 资料 | 作者 / 来源 | 阅读价值 |\n"
                "| :--- | :--- | :--- | :--- |\n"
                "| **同库关联笔记** | [[前篇笔记]] | 示例作者 | 姊妹篇 |\n"
                "| **入门桥梁** | 《系统设计导论》 | 作者甲 | 架构基础 |\n"
                "| **入门桥梁** | 《容错模式》（*Patterns for Fault-Tolerant Services*） | 作者乙 | 容错 |\n"
                "| **一手原典** | *Scaling the \"Control Plane\"*（*Journal of Systems*, 2024） | Author A & B | 实证 |\n"
                "| **反方视角** | *The Event-Driven Model of 2020–24*（Tech Papers 101） | Author C | 演进 |\n"
                "| **反方视角** | 《并发编程实践》（*Concurrent Systems*）与 *When Queues Overflow* | 作者丙 / Author D | 对比 |\n"
                "| **反方视角** | *Patterns in Storage: A Primer* 与 *It's Back: Cache Storms* | Author E / F | 假说 |\n",
                encoding="utf-8",
            )
            digest = extract_related_notes_digest(rel_dir)
            self.assertNotIn("《数据法》", digest)
            self.assertNotIn("《安全条例》", digest)
            self.assertNotIn("《通信公约》", digest)
            self.assertNotIn("《运行宪章》", digest)
            self.assertIn("《系统设计导论》", digest)
            self.assertIn("《容错模式》", digest)
            self.assertNotIn("Patterns for Fault-Tolerant Services", digest)
            self.assertIn('*Scaling the "Control Plane"*', digest)
            self.assertNotIn("Journal of Systems", digest)
            self.assertIn("*The Event-Driven Model of 2020–24*", digest)
            self.assertIn("《并发编程实践》", digest)
            self.assertNotIn("Concurrent Systems", digest)
            self.assertIn("*When Queues Overflow*", digest)
            self.assertIn("*Patterns in Storage: A Primer*", digest)
            self.assertIn("*It's Back: Cache Storms*", digest)

    def test_v43_prose_json_examples_interview_merge_and_long_outline_spillover(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Prose outline with JSON code examples (dict / non-range array) MUST NOT emit false warnings
            prose_dict = root / "outline_dict.md"
            prose_dict.write_text(
                "# API 讲解大纲\n\n示例配置：\n```json\n{\"model\": \"gpt-4\", \"temperature\": 0}\n```\n",
                encoding="utf-8",
            )
            warns_dict: list[dict] = []
            self.assertEqual(parse_outline_ranges(prose_dict, warnings=warns_dict), [])
            self.assertEqual(warns_dict, [])

            prose_arr = root / "outline_arr.md"
            prose_arr.write_text(
                "# 对话示例\n\n```json\n[{\"role\": \"user\", \"content\": \"hi\"}]\n```\n",
                encoding="utf-8",
            )
            warns_arr: list[dict] = []
            self.assertEqual(parse_outline_ranges(prose_arr, warnings=warns_arr), [])
            self.assertEqual(warns_arr, [])

            # JSON example followed by real slicing ranges parses cleanly with 0 warnings
            mixed_outline = root / "outline_mixed.md"
            mixed_outline.write_text(
                "# 混合大纲\n\n```json\n[{\"role\": \"user\", \"content\": \"hi\"}]\n```\n\n"
                "```json\n[{\"title\": \"第一部分\", \"start_seg_id\": 1, \"end_seg_id\": 5}]\n```\n",
                encoding="utf-8",
            )
            warns_mixed: list[dict] = []
            parsed_mixed = parse_outline_ranges(mixed_outline, warnings=warns_mixed)
            self.assertEqual(len(parsed_mixed), 1)
            self.assertEqual(parsed_mixed[0]["end_seg_id"], 5)
            self.assertEqual(warns_mixed, [])

            # 2. Interview profile: polish includes bold guidance, headings merge includes Q&A merge check
            ws = self._make_workspace(root / "ws_iv")
            iv_builder = PromptPacketBuilder(self.config, ws, profile_name="interview")
            pol_iv = iv_builder.prepare_stages(["polish"], inline_text=True)[0].packets[0].prompt_text or ""
            self.assertIn("适度加粗", pol_iv)
            (ws.root / "work" / "polished" / "polished-01.md").write_text("正文内容。", encoding="utf-8")
            head_iv = iv_builder.prepare_stages(["headings"], inline_text=True)[0].packets[0].prompt_text or ""
            self.assertIn("对谈与访谈合并跨块问答", head_iv)

            # 3. Ultra-long outline (>36,000 chars) spills to work/transcript.indexed.txt instead of huge inline packet
            ws_huge = Workspace.for_source(root / "ws_huge", "local", "podcast_3h")
            ws_huge.save_meta(MediaMeta("podcast_3h", "local", "三小时超长播客", "主播"))
            ws_huge.save_transcript(
                TranscriptDoc(
                    "zh",
                    "asr",
                    "mock",
                    [TranscriptSegment(i, float(i * 5), float((i + 1) * 5), f"第{i}段播客讨论内容" * 15) for i in range(1, 301)],
                )
            )
            huge_plan = PromptPacketBuilder(self.config, ws_huge).prepare_stages(["outline"], inline_text=True)[0]
            self.assertTrue(huge_plan.indexed_transcript_path)
            indexed_file = Path(huge_plan.indexed_transcript_path or "")
            self.assertTrue(indexed_file.is_file())
            self.assertIn("[300]", indexed_file.read_text(encoding="utf-8"))
            self.assertTrue(huge_plan.warnings)
            huge_prompt = huge_plan.packets[0].prompt_text or ""
            self.assertIn(str(indexed_file), huge_prompt)
            self.assertIn("一次读完或分次读取", huge_prompt)
            self.assertIn("仅用于定位", huge_prompt)
            self.assertNotIn("请分段通读", huge_prompt)
            self.assertLess(len(huge_prompt), 6000)

    def test_outline_36k_exact_boundary_both_sides_and_cross_segment_prompts(self) -> None:
        from ln_core.content.prompt_packets import OUTLINE_INLINE_LIMIT

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Construct exact 36,000-char indexed transcript (`[1] ` + body)
            prefix = "[1] "
            exact_body = "甲" * (OUTLINE_INLINE_LIMIT - len(prefix))
            ws_le = Workspace.for_source(root / "ws_le", "local", "exact_36k")
            ws_le.save_meta(MediaMeta("exact_36k", "local", "边界内测试", "讲师"))
            ws_le.save_transcript(TranscriptDoc("zh", "asr", "mock", [TranscriptSegment(1, 0.0, 60.0, exact_body)]))
            plan_le = PromptPacketBuilder(self.config, ws_le).prepare_stages(["outline"], inline_text=True)[0]
            self.assertIsNone(plan_le.indexed_transcript_path)
            self.assertFalse(plan_le.warnings)
            prompt_le = plan_le.packets[0].prompt_text or ""
            self.assertIn(exact_body[-50:], prompt_le)
            self.assertIn("后文对前文的修正", prompt_le)
            self.assertIn("原文片段编号", prompt_le)

            # Construct exact 36,001-char indexed transcript across two segments (first + final correction)
            seg1_head = "前段汇报称增长 30%。"
            seg2 = "末段更正：仅样本组增长 30%。"
            pad_len = (OUTLINE_INLINE_LIMIT + 1) - len(f"[1] {seg1_head}\n[2] {seg2}")
            seg1 = seg1_head + ("乙" * pad_len)
            ws_gt = Workspace.for_source(root / "ws_gt", "local", "over_36k")
            ws_gt.save_meta(MediaMeta("over_36k", "local", "边界外测试", "讲师"))
            ws_gt.save_transcript(
                TranscriptDoc(
                    "zh",
                    "asr",
                    "mock",
                    [TranscriptSegment(1, 0.0, 30.0, seg1), TranscriptSegment(2, 30.0, 60.0, seg2)],
                )
            )
            plan_gt = PromptPacketBuilder(self.config, ws_gt).prepare_stages(["outline"], inline_text=True)[0]
            self.assertTrue(plan_gt.indexed_transcript_path)
            indexed_text = Path(plan_gt.indexed_transcript_path or "").read_text(encoding="utf-8")
            self.assertIn("[1] 前段汇报称增长 30%。", indexed_text)
            self.assertIn("[2] 末段更正：仅样本组增长 30%。", indexed_text)
            prompt_gt = plan_gt.packets[0].prompt_text or ""
            self.assertIn("一次读完或分次读取", prompt_gt)
            self.assertIn("仅用于定位", prompt_gt)
            self.assertIn("片段总数：2", prompt_gt)
            self.assertNotIn("请分段通读", prompt_gt)


if __name__ == "__main__":
    unittest.main()
