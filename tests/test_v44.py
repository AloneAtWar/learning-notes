"""Local regressions for batching, input changes and recoverable failures."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from urllib.parse import quote
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ln_cli
from ln_core.config import AppConfig
from ln_core.content import audit_chunk_coverage, audit_markdown_note
from ln_core.content.chunker import chunk_transcript
from ln_core.content.merge import apply_plan, paragraphs
from ln_core.errors import GateFailedError
from ln_core.models import CommentItem, TranscriptDoc, TranscriptSegment
from ln_core.sinks.other_sinks import NotionSink, markdown_to_notion_blocks
from ln_core.subtitles.parsers import parse_chunk_source_lines
from ln_core.workspace import Workspace


def write(path, text):
    Path(path).write_text(text, encoding="utf-8")


def read(path):
    return Path(path).read_text(encoding="utf-8")


def packets(response):
    return response["data"]["stages"][0]["packets"]


def rows(n):
    return "\n".join((f"第{i:03d}组，" + "借阅率的分母是什么？核对统计口径和开放日。" * 6)[:100]
                     for i in range(1, n + 1))


FRONT = "---\ntitle: 借阅分析\n---\n\n# 借阅分析\n\n学校图书馆开放日。\n"
BACK = "## 深度分析\n\n### 分母有什么影响\n\n借阅总量受人数影响。\n"
PLAN = {"headings": [{"before": 1, "level": 2, "title": "统计口径"}]}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.w = self.root / "笔记"
        self.work = self.w / "work"
        self.ws = Workspace(self.w)
        self.src = self.root / "材料.txt"
        self.config = self.root / "config 44.json"
        write(self.config, json.dumps({"content": {"chunk_max_chars": 3200, "min_tail_chars": 0, "batch_size": 3}}))
        env = patch.dict(os.environ, LN_WORKSPACE_ROOT=str(self.root))
        env.start()
        self.addCleanup(env.stop)

    def cli(self, *args, code=0):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = ln_cli.main(["--config", str(self.config), *map(str, args)])
        response = json.loads(buf.getvalue())
        self.assertEqual(code, result, (args, response.get("error") or response.get("data", {}).get("note_audit")))
        return response

    def fetch(self, text):
        write(self.src, text)
        return self.cli("fetch", self.src, "--workspace", self.w)

    def prep(self, stage, *args, **kwargs):
        return self.cli("prepare", self.w, "--stages", stage, *args, **kwargs)

    def fill(self, result, *, change=False):
        for packet in packets(result):
            name = packet["task_id"].replace("polish-", "source-") + ".txt"
            segments = parse_chunk_source_lines(read(self.work / "chunks" / name))
            body = "\n\n".join(s.text for s in segments)
            write(packet["target_path"], body.replace("借阅率", "借书率") if change else body)

    def test_batch_resume_and_full_workflow(self):
        result = self.fetch(rows(480))
        self.assertIn(f'--config "{self.config}"', result["next_action"])
        outline = self.prep("outline", "--profile", "inline-raw")
        self.assertTrue(Path(outline["data"]["stages"][0]["indexed_transcript_path"]).is_file())
        write(self.work / "outline.md", "比较分母，结合开馆时间核实。")
        chunk = self.cli("chunk", self.w)
        self.assertEqual(15, chunk["data"]["chunk_count"])
        self.assertIn("--pending --limit 3", chunk["next_action"])
        for start in range(1, 16, 3):
            args = ["--mixins", "fact-checking"] if start == 1 else []
            batch = self.prep("polish", "--pending", *args)
            self.assertEqual(["fact-checking"], batch["data"]["mixins"])
            progress = batch["data"]["progress"]
            self.assertEqual(start - 1, progress["completed"])
            self.assertEqual(list(range(start, start + 3)), progress["current_batch"])
            self.assertEqual(start < 13, progress["has_more"])
            self.assertEqual([f"polish-{i:02d}" for i in range(start, start + 3)],
                             [p["task_id"] for p in packets(batch)])
            if start == 7:
                self.assertIn("上一批已核对", read(packets(batch)[0]["prompt_path"]))
                status = self.cli("status", self.w)
                self.assertEqual(6, status["data"]["progress"]["completed"])
                self.assertIn("--pending --limit 3", status["next_action"])
                self.assertEqual(9, self.cli("status")["data"]["workspaces"][0]["progress"]["pending"])
                self.assertFalse((self.work / "prompts/polish-10.prompt.md").exists())
                self.assertEqual("INCOMPLETE_POLISHED_CHUNKS",
                                 self.prep("headings", "--heading-plan", code=2)["error"]["code"])
            self.fill(batch)
            if start == 4:
                with Path(packets(batch)[-1]["target_path"]).open("a", encoding="utf-8") as out:
                    out.write("\n\n> [!note] 上一批已核对。")
        self.assertNotIn("--pending", batch["next_action"])
        self.assertIn("headings,front --heading-plan", batch["next_action"])
        self.assertEqual([], packets(self.prep("polish", "--pending")))
        head = self.prep("headings,front", "--heading-plan")
        self.assertEqual("json", packets(head)[0]["expected_format"])
        self.assertIn("<!-- p:481 -->", read(self.work / "body.raw.md"))
        self.assertLess(len(read(head["data"]["stages"][1]["packets"][0]["prompt_path"])), 11000)
        write(self.work / "headings.json", json.dumps(PLAN))
        write(self.work / "front.md", FRONT)
        self.assertEqual("MERGE_REQUIRED", self.cli("assemble", self.w, code=2)["error"]["code"])
        self.assertIn("--stages back", self.cli("merge", self.w)["next_action"])
        self.assertNotIn("<!-- p:", read(self.work / "body.md"))
        self.prep("back")
        write(self.work / "back.md", BACK)
        self.cli("assemble", self.w)
        self.assertIn("audit", self.cli("status", self.w)["next_action"])
        report = self.cli("audit", self.w, "--coverage")
        self.assertEqual(480, report["data"]["coverage_audit"]["covered_segments"])
        self.assertEqual(0, report["data"]["coverage_audit"]["total_manual_review"])
        self.cli("publish", self.w, "--output-dir", self.root / "out", "--dry-run")
        write(self.ws.draft_path, read(self.ws.draft_path).replace("第480组，", ""))
        audit = self.cli("audit", self.w, "--coverage", code=1)
        self.assertIn("VERBATIM_BODY_CHANGED", [e["code"] for e in audit["data"]["note_audit"]["errors"]])

    def test_replacement_does_not_reuse_old_work(self):
        self.fetch(rows(65))
        self.ws.save_comments([CommentItem("a", "读者", "旧评论")])
        self.cli("chunk", self.w, "--no-outline")
        pol = self.prep("polish,front,comments")
        self.fill(pol)
        write(self.work / "front.md", FRONT)
        write(self.work / "selected_comments.json", '{"selected":[{"rpid":"a"}]}')
        write(self.work / "body.md", "## 旧正文\n\n旧内容")
        write(self.work / "back.md", BACK)
        self.cli("assemble", self.w)
        self.fetch("水温变化会影响种子发芽，不同种子的条件如何比较？" * 5)
        status = self.cli("status", self.w)["data"]["progress"]
        self.assertEqual("stale", status["slots"]["front.md"])
        self.assertEqual(0, status["completed"])
        self.assertEqual("STALE_WORK_FILES",
                         self.cli("publish", self.w, "--dry-run", code=2)["error"]["code"])
        self.assertEqual("STALE_WORK_FILES", self.cli("assemble", self.w, code=2)["error"]["code"])
        new = self.prep("polish", "--pending")
        self.assertIn("--stages front", new["next_action"])
        self.assertEqual([1], new["data"]["progress"]["current_batch"])
        write(packets(new)[0]["target_path"], "## 水温变化\n\n发芽条件。")
        write(self.work / "front.md", "# 种子\n\n发芽。")
        back = self.prep("back")
        self.assertNotIn("旧评论", read(packets(back)[0]["prompt_path"]))
        write(self.work / "back.md", "## 深度分析\n\n### 光照\n\n比较光照。")
        self.cli("assemble", self.w)
        draft = read(self.ws.draft_path)
        self.assertIn("水温变化", draft)
        for old in ("旧评论", "借阅", "旧正文"):
            self.assertNotIn(old, draft)
        self.assertIn("旧正文", read(self.work / "body.md"))
        self.cli("publish", self.w, "--dry-run", "--output-dir", self.root / "out")

    def test_external_outline_is_bound_to_source(self):
        self.fetch(rows(65))
        outline = self.root / "external.md"
        write(outline, "EXTERNAL-OLD")
        self.cli("chunk", self.w, "--outline-json", outline)
        self.assertIn("EXTERNAL-OLD", read(packets(self.prep("front"))[0]["prompt_path"]))
        self.fetch(rows(65).replace("借阅率", "入学率"))
        self.assertIn("--stages outline", self.cli("status", self.w)["next_action"])
        self.assertNotIn("EXTERNAL-OLD", read(packets(self.prep("front"))[0]["prompt_path"]))
        self.assertEqual("OUTLINE_BEFORE_POLISH_REQUIRED", self.prep("polish", "--pending", code=2)["error"]["code"])
        self.assertEqual("EXTERNAL-OLD", read(outline))

    def test_skip_only_valid_slots(self):
        self.fetch(rows(68))
        self.ws.save_comments([CommentItem("1", "甲", "评论")])
        self.cli("chunk", self.w, "--no-outline")
        write(self.work / "front.md", " \n ")
        selection = self.work / "selected_comments.json"
        for invalid in ('{"selected": [', '{"selected": null}', '{"selected":[{"rpid":"99"}]}'):
            write(selection, invalid)
            self.assertIn("--stages headings,front,comments", self.prep("polish")["next_action"])
            self.assertEqual("INVALID_COMMENT_SELECTION", self.cli("assemble", self.w, code=2)["error"]["code"])
        write(selection, '{"selected":[{"rpid":"1"}]}')
        write(self.work / "front.md", FRONT)
        route = self.prep("polish")["next_action"]
        self.assertIn("headings --heading-plan", route)
        self.assertNotIn("front", route)
        self.assertIn("headings,front", self.prep("polish", "--focus", "新焦点")["next_action"])
        self.ws.save_comments([CommentItem("2", "甲", "更新")])
        self.assertIn("headings,front,comments", self.prep("polish")["next_action"])

    def test_no_outline_rechunk_and_changed_glossary(self):
        self.fetch(rows(96))
        write(self.work / "outline.md", "EXPIRED 已停用旧大纲")
        self.cli("chunk", self.w, "--no-outline")
        glossary = self.root / "terms.json"
        write(glossary, '{"aliases":{"A":"B"}}')
        batch = self.prep("polish", "--glossary", glossary, "--pending")
        self.assertNotIn("EXPIRED", read(batch["data"]["stages"][0]["shared_prompt_path"]))
        self.assertIn("B", read(batch["data"]["stages"][0]["shared_prompt_path"]))
        rev_b = batch["data"]["stages"][0]["shared_prompt_rev"]
        self.fill(batch)
        for result in (batch, self.prep("headings"), self.prep("front"), self.prep("back")):
            self.assertNotIn("EXPIRED", read(packets(result)[0]["prompt_path"]))
        write(glossary, '{"aliases":{"A":"C"}}')
        self.assertEqual([1, 2, 3], self.cli("status", self.w)["data"]["progress"]["stale"])
        updated_batch = self.prep("polish", "--pending")
        self.assertNotEqual(rev_b, updated_batch["data"]["stages"][0]["shared_prompt_rev"])
        shared_c = read(updated_batch["data"]["stages"][0]["shared_prompt_path"])
        self.assertIn("C", shared_c)
        self.assertNotIn("EXPIRED", shared_c)
        self.fill(updated_batch)
        write(self.config, '{"content":{"chunk_max_chars":1600, "min_tail_chars":0}}')
        self.assertTrue(self.cli("status", self.w)["data"]["progress"]["rechunk_required"])
        new = self.prep("polish", "--pending", "--limit", 2)
        self.assertEqual(6, new["data"]["progress"]["total"])
        self.assertEqual([1, 2], new["data"]["progress"]["current_batch"])
        self.assertEqual(3, new["data"]["progress"]["stale_count"])
        write(self.work / "outline.md", "新大纲，开馆时间。\n" + "```" + 'json\n{"sections":[{"name":"普通例子"}]}\n' + "```")
        self.assertFalse(self.cli("chunk", self.w, "--max-chars", 2400).get("warnings"))
        final = self.prep("polish", "--pending")
        self.assertEqual(4, final["data"]["progress"]["total"])
        self.assertIn("新大纲", read(final["data"]["stages"][0]["shared_prompt_path"]))
        self.assertIn(final["data"]["stages"][0]["shared_prompt_path"], read(packets(final)[0]["prompt_path"]))
        self.assertNotIn("新大纲", read(packets(final)[0]["prompt_path"]))

    def test_merge_schema_backup_and_plan_edits(self):
        self.fetch(rows(65))
        self.cli("chunk", self.w, "--no-outline")
        self.fill(self.prep("polish"))
        self.prep("headings", "--heading-plan")
        path = self.work / "headings.json"
        body = self.work / "body.md"
        write(body, "## 人工稿\n\n保留我。")
        for value in ("{", '{"headings":[]}', json.dumps({"headings": [{"before": 2, "level": 3, "title": "错"}]})):
            write(path, value)
            self.assertEqual("INVALID_HEADING_PLAN", self.cli("merge", self.w, code=2)["error"]["code"])
            self.assertIn("保留我", read(body))
        write(path, json.dumps({**PLAN, "edits": [{"paragraph": 2, "old": "第002组", "new": "第二组"}]}))
        merged = self.cli("merge", self.w)
        self.assertIn("第二组", read(body))
        self.assertIn("保留我", read(merged["data"]["backup"]))
        write(path, json.dumps(PLAN))
        self.assertIn("ln_cli.py", self.cli("status", self.w)["next_action"])
        self.assertIn("merge", self.cli("status", self.w)["next_action"])
        self.cli("merge", self.w)
        self.assertNotIn("第二组", read(body))
        body.unlink()
        self.assertEqual("MERGE_REQUIRED", self.cli("assemble", self.w, code=2)["error"]["code"])
        self.cli("merge", self.w)
        write(self.work / "polished/polished-02.md", "已重新修改。")
        self.cli("merge", self.w, code=2)
        self.assertIn("--heading-plan", self.cli("status", self.w)["next_action"])

    def test_audit_paged_and_saved(self):
        self.fetch(rows(96))
        self.cli("chunk", self.w, "--no-outline")
        self.fill(self.prep("polish", "--profile", "inline-raw"), change=True)
        self.prep("headings", "--heading-plan")
        write(self.work / "headings.json", json.dumps(PLAN))
        self.cli("merge", self.w)
        write(self.work / "front.md", FRONT)
        write(self.work / "back.md", BACK)
        self.cli("assemble", self.w)
        response = self.cli("audit", self.w, "--coverage", "--offset", 30, "--limit", 5)
        data = response["data"]
        cov = data["coverage_audit"]
        self.assertEqual(96, cov["total_manual_review"])
        self.assertEqual(35, cov["page"]["next_offset"])
        self.assertEqual([2, 3], [len(c["unmatched"]) for c in cov["items"]])
        report = json.loads(read(data["report_path"]))
        self.assertEqual(report["warnings"], response.get("warnings", []))
        self.assertEqual(report["coverage_audit"], self.cli("audit", self.w, "--coverage", "--full")["data"]["coverage_audit"])

    def test_corrupt_catalog_is_repairable_without_touching_good_blocks(self):
        self.fetch(rows(70))
        self.cli("chunk", self.w, "--no-outline")
        self.fill(self.prep("polish", "--limit", 1))
        write(self.work / "chunks/chunks_manifest.json", "{")
        failure = self.cli("status", self.w, code=2)
        self.assertEqual("INVALID_WORKSPACE_JSON", failure["error"]["code"])
        self.assertIn("chunks_manifest.json", failure["error"]["message"])
        self.cli("chunk", self.w, "--no-outline")
        self.assertEqual([2, 3], self.prep("polish", "--pending")["data"]["progress"]["current_batch"])
        write(self.work / "front.md", FRONT)
        self.assertEqual("INCOMPLETE_POLISHED_CHUNKS", self.cli("assemble", self.w, code=2)["error"]["code"])

    def test_local_source_links_resolve_from_draft_and_stale_audit_is_blocked(self):
        self.src = self.root / "我的 (材料).txt"
        self.fetch(rows(2))
        self.fill(self.prep("polish", "--profile", "inline-raw"))
        for stage in ("front", "back"):
            text = read(packets(self.prep(stage))[0]["prompt_path"])
            self.assertIn("../../" + quote(self.src.name), text)
        write(self.work / "front.md", FRONT)
        write(self.work / "back.md", BACK)
        self.cli("assemble", self.w)
        self.fetch("完全不同的讨论内容。" * 20)
        self.assertEqual("STALE_WORK_FILES", self.cli("audit", self.w, "--coverage", code=2)["error"]["code"])
        self.assertEqual("STALE_WORK_FILES", self.cli("assemble", self.w, code=2)["error"]["code"])

    def test_failure_diagnostics_and_multi_workspace_status(self):
        self.fetch(rows(2))
        bad = self.root / "other"
        bad.mkdir()
        write(bad / "manifest.json", "{")
        all_items = self.cli("status")["data"]["workspaces"]
        self.assertEqual(2, len(all_items))
        self.assertEqual(1, sum("error" in item for item in all_items))
        self.assertEqual("INVALID_WORKSPACE_JSON", self.cli("status", bad, code=2)["error"]["code"])
        write(bad / "manifest.json", '{"stages":{}}')
        (bad / "logs").rename(bad / "previous_logs")
        write(bad / "logs", "blocked")
        failure = self.cli("prepare", bad, "--stages", "unknown", code=2)
        self.assertTrue(failure["error"]["log_write_failed"])
        self.assertNotIn("log_path", failure["error"])
        self.assertNotIn("run.jsonl", failure["next_action"])
        write(self.w / ".learning-notes.yaml", "password: [fake-value-for-tests\n")
        failure = self.cli("status", self.w, code=2)["error"]
        self.assertEqual("INVALID_CONFIG_FORMAT", failure["code"])
        self.assertIn("line", failure["details"])
        self.assertNotIn("fake-value-for-tests", read(failure["log_path"]) + str(failure))

    def test_asr_failure_preserves_advice_and_blocks_previous_draft(self):
        self.fetch(rows(2))
        self.ws.set_config_field("needs_asr", True)
        write(self.ws.draft_path, "旧稿")
        for command in ("publish", "assemble", "merge", "prepare", "chunk"):
            self.assertEqual("ASR_REQUIRED", self.cli(command, self.w, code=2)["error"]["code"])
        media = self.w / "media/test.wav"
        media.touch()
        advice = "Try --device cpu."
        failure = {
            "ok": False, "command": "transcribe",
            "error": {"code": "ALL_ASR_FAILED", "message": "OOM", "fallbackable": True,
                      "suggested_action": advice, "details": {"attempts": [{"suggested_action": advice}]}},
        }
        with patch("ln_core.asr.engines.find_asr_kit", return_value="mock"), \
             patch("ln_core.asr.engines.run_cmd", return_value=SimpleNamespace(
                 returncode=2, stdout=json.dumps(failure), stderr="")):
            result = self.cli("transcribe", self.w, "--media", media, "--engine", "faster-whisper", code=2)
        err = result["error"]
        self.assertEqual("ALL_ASR_FAILED", err["code"])
        self.assertIn("--device cpu", err["suggested_action"])
        self.assertIn("--device cpu", err["details"]["attempts"][0]["suggested_action"])

    def test_post_audit_slot_edit_requires_reassemble_without_blocking_back(self):
        # Short flow: editing polished-01.md makes draft stale for audit, without blocking assemble on back.md
        self.fetch(rows(2))
        self.prep("polish,front", "--profile", "inline-raw")
        write(self.work / "polished/polished-01.md", "## 统计口径\n\n" + rows(2))
        write(self.work / "front.md", FRONT)
        self.prep("back")
        write(self.work / "back.md", BACK)
        self.cli("assemble", self.w)
        self.cli("audit", self.w, "--coverage")

        write(self.work / "polished/polished-01.md", "## 统计口径\n\n" + rows(2) + "\n\n> [!note] 补充口径说明。")
        stale_audit = self.cli("audit", self.w, "--coverage", code=2)["error"]
        self.assertEqual("STALE_WORK_FILES", stale_audit["code"])
        self.assertEqual(["output/draft.md"], stale_audit["details"]["files"])

        reasm = self.cli("assemble", self.w)
        self.assertTrue(any("work/back.md" in w for w in reasm.get("warnings", [])))
        self.cli("audit", self.w, "--coverage")

        # Updating back.md clears the review warning; editing front.md without assemble is also caught by audit
        write(self.work / "back.md", BACK + "\n补充核验结论。\n")
        clean_asm = self.cli("assemble", self.w)
        self.assertFalse(any("work/back.md" in w for w in clean_asm.get("warnings", [])))
        write(self.work / "front.md", FRONT + "\n补充导读。\n")
        self.assertEqual("STALE_WORK_FILES", self.cli("audit", self.w, "--coverage", code=2)["error"]["code"])
        self.cli("assemble", self.w)

        # Long flow: tweaking headings.json + merge routes straight to assemble instead of forcing back rewrite
        w2 = self.root / "长文复核"
        work2 = w2 / "work"
        write(self.src, rows(65))
        self.cli("fetch", self.src, "--workspace", w2)
        self.cli("chunk", w2, "--no-outline")
        self.fill_ws(w2, self.cli("prepare", w2, "--stages", "polish", "--profile", "inline-raw"))
        self.cli("prepare", w2, "--stages", "headings,front", "--heading-plan")
        write(work2 / "headings.json", json.dumps(PLAN))
        write(work2 / "front.md", FRONT)
        self.cli("merge", w2)
        self.cli("prepare", w2, "--stages", "back")
        write(work2 / "back.md", BACK)
        self.cli("assemble", w2)

        renamed = {"headings": [{"before": 1, "level": 2, "title": "统计口径复核"}]}
        write(work2 / "headings.json", json.dumps(renamed))
        merged = self.cli("merge", w2)
        self.assertIn("assemble", merged["next_action"])
        self.assertNotIn("--stages back", merged["next_action"])
        self.assertEqual("STALE_WORK_FILES", self.cli("audit", w2, "--coverage", code=2)["error"]["code"])
        self.cli("assemble", w2)
        self.cli("audit", w2, "--coverage")

    def fill_ws(self, ws_dir, result):
        for packet in packets(result):
            name = packet["task_id"].replace("polish-", "source-") + ".txt"
            segments = parse_chunk_source_lines(read(ws_dir / "work/chunks" / name))
            write(packet["target_path"], "\n\n".join(s.text for s in segments))

    def test_heading_plan_preserves_seams_notes_and_warns_leaked_headings(self):
        self.fetch(rows(65))
        self.cli("chunk", self.w, "--no-outline")
        self.fill(self.prep("polish"))
        p1 = self.work / "polished/polished-01.md"
        p2 = self.work / "polished/polished-02.md"
        write(p1, "<!-- 要点：关键转折 -->\n\n" + read(p1))
        write(p2, "## 意外泄露的标题\n\n" + read(p2))

        head = self.prep("headings", "--heading-plan")
        raw_text = read(self.work / "body.raw.md")
        prompt_text = read(packets(head)[0]["prompt_path"])
        self.assertIn("<!-- === seam before p:", raw_text)
        self.assertIn("<!-- 要点：关键转折 -->", raw_text)
        self.assertIn("分块接缝段号", prompt_text)
        self.assertIn("<!-- 要点：关键转折 -->", prompt_text)
        self.assertTrue(any("polished-02.md" in str(w) for w in head.get("warnings", [])))

        write(p2, read(p2).replace("## 意外泄露的标题\n\n", ""))
        clean_head = self.prep("headings", "--heading-plan")
        self.assertFalse(clean_head.get("warnings"))
        write(self.work / "headings.json", json.dumps(PLAN))
        self.cli("merge", self.w)
        merged_body = read(self.work / "body.md")
        self.assertNotIn("<!-- === seam", merged_body)
        self.assertNotIn("<!-- 要点：", merged_body)
        self.assertNotIn("<!-- p:", merged_body)

    def test_mixins_inheritance_standalone_front_routing_and_legacy_clear(self):
        self.fetch(rows(65))
        # Standalone front before outline/polish must not skip ahead to back
        early_front = self.prep("front")
        self.assertIn("--stages outline", early_front["next_action"])
        self.assertNotIn("--stages back", early_front["next_action"])

        self.cli("chunk", self.w, "--no-outline")
        early_front2 = self.prep("front")
        self.assertIn("--stages polish --pending", early_front2["next_action"])

        # Non-pending polish preserves previous polish mixins unless explicitly cleared with --mixins ""
        batch = self.prep("polish", "--pending", "--limit", 1, "--mixins", "fact-checking")
        self.fill(batch)
        non_pending = self.prep("polish")
        self.assertEqual(["fact-checking"], non_pending["data"]["mixins"])
        self.assertEqual(1, self.cli("status", self.w)["data"]["progress"]["completed"])
        cleared = self.prep("polish", "--mixins", "")
        self.assertEqual([], cleared["data"]["mixins"])
        self.assertEqual([1], self.cli("status", self.w)["data"]["progress"]["stale"])

        # legacy_review clears after assemble completes on a legacy workspace
        legacy = self.root / "legacy"
        write(self.src, rows(2))
        self.cli("fetch", self.src, "--workspace", legacy)
        (legacy / "work/progress.json").unlink()
        write(legacy / "work/front.md", FRONT)
        write(legacy / "work/body.md", "## 统计口径\n\n" + rows(2))
        write(legacy / "work/back.md", BACK)
        self.assertIn("legacy_review", self.cli("status", legacy)["data"]["progress"])
        self.cli("assemble", legacy)
        self.assertNotIn("legacy_review", self.cli("status", legacy)["data"]["progress"])

    def test_shared_polish_context_dedup_resume_and_semantic_consistency_guidance(self):
        # 48,000-char transcript (rows(480)) with full-polish + fact-checking + glossary
        self.fetch(rows(480))
        outline = (
            "# 语义大纲\n\n"
            "- 前段 [1]–[20] 提出“增长 30%”的说法。\n"
            "- 末段 [460]–[480] 更正为“仅样本组增长 30%”。\n"
        )
        write(self.work / "outline.md", outline)
        glossary = self.root / "terms_issue1.json"
        write(glossary, json.dumps({"aliases": {"借越率": "借阅率"}}, ensure_ascii=False))
        self.cli("chunk", self.w)

        batch1 = self.prep("polish", "--profile", "full-polish", "--mixins", "fact-checking",
                           "--glossary", glossary, "--pending")
        stage1 = batch1["data"]["stages"][0]
        shared_path = Path(stage1["shared_prompt_path"])
        rev1 = stage1["shared_prompt_rev"]
        self.assertTrue(shared_path.is_file())
        self.assertIn("shared_prompt_path", batch1["next_action"])
        shared_text = read(shared_path)
        self.assertIn("借越率", shared_text)
        self.assertIn("仅样本组增长 30%", shared_text)
        self.assertIn("六级证据标签", shared_text)
        self.assertIn("如实保留原文推进与更正过程", shared_text)

        # Consecutive 3 blocks share one file without duplicating rules or outline
        self.assertEqual(3, len(packets(batch1)))
        for pkt in packets(batch1):
            self.assertEqual(str(shared_path), pkt["shared_prompt_path"])
            txt = read(pkt["prompt_path"])
            self.assertIn(str(shared_path), txt)
            self.assertIn(f"rev: {rev1}", txt)
            self.assertNotIn("六级证据标签", txt)
            self.assertNotIn("仅样本组增长 30%", txt)
            self.assertNotIn("严禁输出任何 Markdown 标题行", txt)

        # Complete batch 1, simulate session resume with --pending: rev stays identical and packet 4 recovers shared context
        self.fill(batch1)
        batch2 = self.prep("polish", "--pending")
        stage2 = batch2["data"]["stages"][0]
        self.assertEqual(rev1, stage2["shared_prompt_rev"])
        pkt4_txt = read(packets(batch2)[0]["prompt_path"])
        self.assertIn(str(shared_path), pkt4_txt)
        self.assertIn(f"rev: {rev1}", pkt4_txt)

        # Missing blocks still block headings --heading-plan
        self.assertEqual("INCOMPLETE_POLISHED_CHUNKS",
                         self.prep("headings", "--heading-plan", code=2)["error"]["code"])

        # Complete remaining batches and verify headings/front cross-segment guidance + merge + coverage pass
        self.fill(batch2)
        for _ in range(3):
            b = self.prep("polish", "--pending")
            self.assertEqual(rev1, b["data"]["stages"][0]["shared_prompt_rev"])
            self.fill(b)
        self.assertEqual([], packets(self.prep("polish", "--pending")))
        p1 = self.work / "polished/polished-01.md"
        write(p1, read(p1).replace("借阅率", "**借阅率**", 8))

        head_front = self.prep("headings,front", "--heading-plan")
        head_prompt = read(head_front["data"]["stages"][0]["packets"][0]["prompt_path"])
        front_prompt = read(head_front["data"]["stages"][1]["packets"][0]["prompt_path"])
        self.assertIn("仅样本组增长 30%", head_prompt)
        self.assertIn("对照大纲复核跨段语义一致性", head_prompt)
        self.assertIn("回改对应", head_prompt)
        self.assertIn("仅样本组增长 30%", front_prompt)
        self.assertIn("不把前段未修正说法或局部结论推广到全部对象", front_prompt)

        write(self.work / "headings.json", json.dumps(PLAN))
        write(self.work / "front.md", FRONT)
        self.cli("merge", self.w)
        self.prep("back")
        write(self.work / "back.md", BACK)
        self.cli("assemble", self.w)
        cov = self.cli("audit", self.w, "--coverage")["data"]["coverage_audit"]
        self.assertTrue(cov["passed"])
        self.assertEqual(480, cov["covered_segments"])

        # Switching to --no-outline removes old outline from polish.shared.md and changes rev
        self.cli("chunk", self.w, "--no-outline")
        no_out = self.prep("polish")
        stage_no_out = no_out["data"]["stages"][0]
        self.assertNotEqual(rev1, stage_no_out["shared_prompt_rev"])
        shared_no_out = read(stage_no_out["shared_prompt_path"])
        self.assertNotIn("仅样本组增长 30%", shared_no_out)
        self.assertIn("Outline**: `none`", shared_no_out)
        self.assertIn("当前未启用大纲", read(packets(no_out)[0]["prompt_path"]))

        # Switching workspace to short single-chunk source cleans up polish.shared.md
        self.fetch("短文单块测试内容。" * 5)
        short_pol = self.prep("polish")
        self.assertNotIn("shared_prompt_path", short_pol["data"]["stages"][0])
        self.assertFalse(shared_path.exists())

    def test_default_9600_chunk_budget_preserves_3200_long_flow_threshold(self):
        # Use repo default config (long_form_min_chars=3200, chunk_max_chars=9600)
        write(self.config, "{}")

        # 1. Medium-long source (3,200 < chars <= 9,600): enters long flow (outline required),
        # chunks into 1 block, polishes directly with outline & headings, and skips headings/merge.
        fetched_mid = self.fetch(rows(50))  # 5,000 spoken chars
        self.assertEqual("long", fetched_mid["data"]["recommended_flow"])
        self.assertIn("--stages outline", fetched_mid["next_action"])
        self.assertEqual("OUTLINE_BEFORE_POLISH_REQUIRED", self.prep("polish", code=2)["error"]["code"])
        self.assertIn("--stages outline", self.cli("status", self.w)["next_action"])

        write(self.work / "outline.md", "# 语义大纲\n\n最终结论限定在试点样本组。")
        chunk_mid = self.cli("chunk", self.w)
        self.assertEqual(1, chunk_mid["data"]["chunk_count"])

        pol_mid = self.prep("polish", "--pending")
        stage_mid = pol_mid["data"]["stages"][0]
        self.assertFalse(stage_mid["needs_headings"])
        self.assertNotIn("shared_prompt_path", stage_mid)
        self.assertIn("Single-block body", pol_mid["next_action"])
        self.assertIn("--stages front", pol_mid["next_action"])
        self.assertNotIn("headings", pol_mid["next_action"])
        mid_prompt = read(packets(pol_mid)[0]["prompt_path"])
        self.assertIn("最终结论限定在试点样本组", mid_prompt)
        self.assertIn("标题须反映限定条件", mid_prompt)

        src_segs = parse_chunk_source_lines(read(self.work / "chunks/source-01.txt"))
        prose = "\n\n".join(s.text for s in src_segs).replace("借阅率", "**借阅率**", 8)
        mid_body = "## 借阅率口径复核\n\n### 试点样本组边界\n\n" + prose
        write(packets(pol_mid)[0]["target_path"], mid_body)
        self.assertIn("--stages front", self.cli("status", self.w)["next_action"])
        self.prep("front")
        write(self.work / "front.md", FRONT)
        self.assertIn("--stages back", self.cli("status", self.w)["next_action"])
        self.prep("back")
        write(self.work / "back.md", BACK)
        self.cli("assemble", self.w)
        mid_audit = self.cli("audit", self.w, "--coverage")
        self.assertTrue(mid_audit["data"]["coverage_audit"]["passed"])
        self.assertEqual(50, mid_audit["data"]["coverage_audit"]["covered_segments"])

        # 2. Multi-chunk long source (> 9,600 chars): chunks at 9,600 budget, emits polish.shared.md,
        # and routes to headings --heading-plan + merge.
        fetched_long = self.fetch(rows(120))  # 12,000 spoken chars
        self.assertEqual("long", fetched_long["data"]["recommended_flow"])
        write(self.work / "outline.md", "# 长文大纲\n\n跨块核对口径。")
        chunk_long = self.cli("chunk", self.w)
        self.assertEqual(2, chunk_long["data"]["chunk_count"])
        pol_long = self.prep("polish", "--pending")
        stage_long = pol_long["data"]["stages"][0]
        self.assertTrue(stage_long["needs_headings"])
        self.assertTrue(stage_long.get("shared_prompt_path"))
        self.assertIn("headings,front --heading-plan", pol_long["next_action"])

        # 3. Legacy/custom config lowering chunk_max_chars below 3,200 keeps long_form_threshold <= chunk_max_chars
        write(self.config, '{"content": {"chunk_max_chars": 1600, "min_tail_chars": 0}}')
        fetched_custom = self.fetch(rows(20))  # 2,000 spoken chars > 1,600
        self.assertEqual("long", fetched_custom["data"]["recommended_flow"])
        self.assertEqual("OUTLINE_BEFORE_POLISH_REQUIRED", self.prep("polish", code=2)["error"]["code"])


class SegmentTests(unittest.TestCase):
    def test_single_parent_offsets_are_lossless_and_checked(self):
        for text in ("水" * 48000, "试验一。\n试验二。" * 1200 + " " * 3400 + "结论。"):
            with self.subTest(size=len(text)), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                doc = TranscriptDoc("zh", "asr", "test", [TranscriptSegment(7, 1, 9, text, speaker="嘉宾")])
                chunks = chunk_transcript(doc, root)
                self.assertTrue(all(c.text_char_count <= 9600 for c in chunks))
                if len(text) == 48000:
                    self.assertEqual(5, len(chunks))
                self.assertGreaterEqual(len(chunks), 2)
                self.assertEqual(text, "".join(text[p["start"]:p["end"]] for c in chunks for p in c.parts))
                for c in chunks:
                    write(root / f"polished-{c.index:02d}.md", read(root / c.filename))
                ok = audit_chunk_coverage(root, root, transcript=doc)
                self.assertTrue(ok["passed"], ok.get("warnings"))
                self.assertEqual(1, ok["covered_segments"])
                path = root / "chunks_manifest.json"
                catalog = json.loads(read(path))
                catalog[1]["parts"][0]["start"] -= 1
                write(path, json.dumps(catalog))
                broken = audit_chunk_coverage(root, root, transcript=doc)
                self.assertFalse(broken["passed"])
                self.assertIn("INVALID_SEGMENT_PARTS", [w["code"] for w in broken["warnings"]])

    def test_local_edits_do_not_allow_raw_rewrites_or_invalid_anchors(self):
        parts = ["一段，", "另一段。"]
        self.assertIn("一段，另一段。", apply_plan(parts, {**PLAN, "join_before": [2]}, verbatim=True))
        for extra in ({"edits": [{"paragraph": 1, "old": "一段", "new": "修改"}]},
                      {"join_before": [3]}, {"headings": PLAN["headings"] * 2},
                      {"headings": [{"before": 1, "level": 3, "title": "跳级"}]}):
            with self.assertRaises(ValueError):
                apply_plan(parts, {**PLAN, **extra}, verbatim=True)

    def test_merge_inline_triple_backtick_and_join_before_edge_cases(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p1 = root / "polished-01.md"
            p2 = root / "polished-02.md"
            write(p1, "第一段。\n\n```inline code``` 是常见写法。\n\n```python\nx = 1\n\ny = 2\n```")
            parts = paragraphs([p1])
            self.assertEqual(3, len(parts))
            self.assertEqual("```inline code``` 是常见写法。", parts[1])
            self.assertIn("x = 1\n\ny = 2", parts[2])

            unclosed = root / "bad.md"
            write(unclosed, "```python\nx = 1")
            with self.assertRaises(GateFailedError):
                paragraphs([unclosed])

            # Negative number is plain prose; + / 1. / --- are block markers
            self.assertIn(
                "利润同比下降了-10%左右。",
                apply_plan(["利润同比下降了", "-10%左右。"], {**PLAN, "join_before": [2]}, verbatim=False),
            )
            for non_prose in ("+ 列表项", "1. 有序列表", "- 列表项", "---"):
                with self.assertRaises(ValueError):
                    apply_plan(["前一段", non_prose], {**PLAN, "join_before": [2]}, verbatim=False)

            # ASCII alphanumeric word join inserts a single space and stays verbatim-valid in inline-raw
            write(p1, "The concept of")
            write(p2, "progressive disclosure.")
            merged = apply_plan(paragraphs([p1, p2]), {**PLAN, "join_before": [2]}, verbatim=True)
            self.assertIn("The concept of progressive disclosure.", merged)
            note = root / "draft.md"
            write(note, f"{FRONT}\n---\n\n<!-- ln:zone=body -->\n\n{merged}\n---\n\n<!-- ln:zone=analysis -->\n\n{BACK}")
            ok_report = audit_markdown_note(note, AppConfig({}), profile_name="inline-raw", polished_paths=[p1, p2])
            self.assertTrue(ok_report.passed, [e.to_dict() for e in ok_report.errors])
            write(note, read(note).replace("progressive", "gradual"))
            bad_report = audit_markdown_note(note, AppConfig({}), profile_name="inline-raw", polished_paths=[p1, p2])
            self.assertIn("VERBATIM_BODY_CHANGED", [e.code for e in bad_report.errors])


class NotionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ws = Workspace.for_source(Path(tmp.name), "local", "note")
        self.sink = NotionSink(AppConfig({"storage": {"notion": {"parent_page_id": "test"}}}))
        env = patch.dict(os.environ, NOTION_API_KEY="fake-key")
        env.start()
        self.addCleanup(env.stop)

    def test_full_content_and_bounded_requests(self):
        lines = [f"第{i}行" for i in range(120)]
        self.assertEqual(120, len(markdown_to_notion_blocks("\n".join(lines))))
        lines += ["字" * 2050, "书📖" * 105000]
        write(self.ws.draft_path, "\n".join(lines))
        plan = self.sink.plan_publish(self.ws)
        requests = []
        received = []

        def respond(req, timeout):
            requests.append(req.get_method())
            self.assertLess(len(req.data), 500000)
            if req.get_method() == "POST":
                return io.BytesIO(b'{"id":"created"}')
            self.assertTrue(req.full_url.endswith("/blocks/created/children"))
            children = json.loads(req.data)["children"]
            self.assertLessEqual(len(children), 100)
            for block in children:
                rich = block["paragraph"]["rich_text"]
                self.assertLessEqual(len(rich), 100)
                for fragment in rich:
                    text = fragment["text"]["content"]
                    self.assertLessEqual(len(text.encode("utf-16-le")), 4000)
                    received.append(text)
            return io.BytesIO(json.dumps({"results": [{"id": str(i)} for i in range(len(children))]}).encode())

        with patch("urllib.request.urlopen", side_effect=respond):
            result = self.sink.publish(self.ws, plan)
        self.assertTrue(result.verified)
        self.assertEqual("".join(lines), "".join(received))
        self.assertEqual(plan.extra["block_count"], result.extra["confirmed_blocks"])
        self.assertEqual(["POST"] + ["PATCH"] * plan.extra["batch_count"], requests)

    def test_rate_limited_append_retries_only_rejected_request(self):
        write(self.ws.draft_path, "一段内容")
        plan = self.sink.plan_publish(self.ws)
        limit = urllib.error.HTTPError("https://api.notion.com", 429, "Limit", {"Retry-After": "3"}, io.BytesIO())
        responses = [io.BytesIO(b'{"id":"created"}'), limit, io.BytesIO(b'{"results":[{"id":"one"}]}')]
        with patch("urllib.request.urlopen", side_effect=responses) as urlopen, patch("time.sleep") as sleep:
            self.assertTrue(self.sink.publish(self.ws, plan).verified)
        sleep.assert_called_once_with(3)
        self.assertEqual(["POST", "PATCH", "PATCH"], [c.args[0].get_method() for c in urlopen.call_args_list])

    def test_unconfirmed_writes_stop_without_replay(self):
        write(self.ws.draft_path, "\n".join(["测试"] * 220))
        plan = self.sink.plan_publish(self.ws)
        for failure in (io.BytesIO(b'{"results":[]}'), TimeoutError()):
            responses = [io.BytesIO(b'{"id":"created"}'), io.BytesIO(json.dumps({"results": [{}] * 100}).encode()), failure]
            with patch("urllib.request.urlopen", side_effect=responses) as urlopen, self.assertRaises(GateFailedError) as caught:
                self.sink.publish(self.ws, plan)
            self.assertFalse(caught.exception.retryable)
            self.assertEqual(3, urlopen.call_count)
            stage = self.ws.read_manifest()["stages"]["publish"]
            self.assertEqual("failed", stage["status"])
            self.assertEqual("created", stage["details"]["page_id"])
            self.assertEqual(100, stage["details"]["confirmed_blocks"])
