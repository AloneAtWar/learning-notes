"""Unit & E2E tests for Layer 5 (Storage Sinks) and unified ln_cli.py."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ln_cli
from ln_core.config import load_config
from ln_core.errors import ConfigOrAuthError
from ln_core.models import MediaMeta, TranscriptDoc, TranscriptSegment
from ln_core.shell import CmdResult
from ln_core.subtitles.parsers import parse_chunk_source_lines
from ln_core.sinks import (
    LocalMarkdownSink,
    NotionSink,
    ObsidianGitSink,
    check_obsidian_wikilinks,
    detect_vault_root_from_target,
    markdown_to_notion_blocks,
    strip_draft_markers_linewise,
)
from ln_core.workspace import Workspace


class SinksAndCLITests(unittest.TestCase):
    def _cli(self, *args: object, expected: int = 0) -> dict:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = ln_cli.main([str(arg) for arg in args])
        data = json.loads(buf.getvalue())
        self.assertEqual(code, expected, data)
        return data

    def test_outline_warning_survives_chunk_prepare_and_audit_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Workspace.for_source(Path(td), "local", "review")
            ws.save_meta(MediaMeta("review", "local", "语义规划"))
            ws.save_transcript(TranscriptDoc("zh", "asr", "mock", [
                TranscriptSegment(i, i, i + 1, f"第{i}段说明练习的条件，并且提供一个符合条件的实际例子。" * 2)
                for i in range(1, 121)
            ]))
            work = ws.root / "work"
            (work / "outline.md").write_text(
                "先介绍如何练习，再讨论例外。\n" + '```json\n'
                '[{"start_seg_id":1,"end_seg_id":40},{"start_seg_id":42,"end_seg_id":120}]\n'
                + '```', encoding="utf-8")
            result = self._cli("chunk", ws.root, "--max-chars", "3200")
            self.assertEqual(result["warnings"][0]["segments"], [41])
            self.assertEqual(result["warnings"][0]["source"], "outline")
            self.assertEqual(sum(c["segment_count"] for c in result["data"]["chunks"]), 120)
            prep = self._cli("prepare", ws.root, "--stages", "polish", "--focus", "例外与限制")
            self.assertEqual(prep["warnings"], result["warnings"])
            stage_info = prep["data"]["stages"][0]
            shared_text = Path(stage_info["shared_prompt_path"]).read_text(encoding="utf-8")
            self.assertIn("先介绍如何练习，再讨论例外。", shared_text)
            self.assertNotIn("start_seg_id", shared_text)
            packets = stage_info["packets"]
            body = []
            for index, packet in enumerate(packets, 1):
                src = work / "chunks" / f"source-{index:02d}.txt"
                source = parse_chunk_source_lines(src.read_text(encoding="utf-8"))
                text = "\n\n".join(s.text for s in source)
                prompt = Path(packet["prompt_path"]).read_text(encoding="utf-8")
                self.assertEqual("UNCOVERED_SEGMENTS" in prompt, "第41段" in text)
                self.assertIn(stage_info["shared_prompt_path"], prompt)
                self.assertNotIn("先介绍如何练习，再讨论例外。", prompt)
                self.assertNotIn("start_seg_id", prompt)
                Path(packet["target_path"]).write_text(text, encoding="utf-8")
                body.append(text)
            self.assertIn("headings,front", prep["next_action"])
            heads = self._cli("prepare", ws.root, "--stages", "headings,front")
            self.assertIn("--stages back", heads["next_action"])
            self.assertIn("第41段", (work / "body.raw.md").read_text(encoding="utf-8"))
            (work / "body.md").write_text(
                "## 如何练习\n\n### 练习的条件\n\n" + "\n\n".join(body)
                + "\n\n## 哪些情况例外\n\n" + "**核对**。" * 8 + "\n\n> [!note] 例外标记。\n",
                encoding="utf-8",
            )
            (work / "front.md").write_text("# 练习\n\n导读。\n", encoding="utf-8")
            back = self._cli("prepare", ws.root, "--stages", "back", "--inline")
            back_text = back["data"]["stages"][0]["packets"][0]["prompt_text"]
            self.assertIn("例外与限制", back_text)
            self.assertIn("例外标记", back_text)
            self.assertNotIn("--stages back", back["next_action"])
            self.assertIn("assemble", back["next_action"])
            (work / "back.md").write_text("## 深度分析\n\n### 怎样验证\n\n实际检验。\n", encoding="utf-8")
            self.assertIn("--coverage", self._cli("assemble", ws.root)["next_action"])
            audit = self._cli("audit", ws.root, "--coverage")
            coverage = audit["data"]["coverage_audit"]
            self.assertTrue(coverage["passed"])
            self.assertEqual(coverage["source_segments"], 120)
            self.assertEqual(coverage["covered_segments"], 120)
            self.assertEqual(coverage["total_manual_review"], 0)
            self.assertEqual(audit["warnings"], result["warnings"])
            self.assertNotIn("publish", audit["next_action"])

            # Reproduce a legacy workspace with a source line missing before polishing.
            for src in (work / "chunks").glob("source-*.txt"):
                lines = src.read_text(encoding="utf-8").splitlines(keepends=True)
                if any(line.startswith("[41 ") for line in lines):
                    src.write_text("".join(line for line in lines if not line.startswith("[41 ")), encoding="utf-8")
            audit = self._cli("audit", ws.root, "--coverage")
            self.assertEqual(audit["data"]["coverage_audit"]["covered_segments"], 119)
            self.assertEqual([(w["source"], w["segments"]) for w in audit["warnings"]],
                             [("outline", [41]), ("chunks", [41])])
            clear = self._cli("prepare", ws.root, "--stages", "back", "--clear-focus")
            self.assertEqual(clear["data"]["focus"], [])
            self.assertEqual(self._cli("prepare", ws.root, "--stages", "front")["data"]["focus"], [])

    def test_optional_hints_and_direct_prepare_use_same_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Workspace.for_source(Path(td), "local", "hints")
            ws.save_meta(MediaMeta("hints", "local", "自由大纲"))
            ws.save_transcript(TranscriptDoc("zh", "asr", "mock", [
                TranscriptSegment(i, i, i + 1, f"第{i}段。" * 300) for i in range(1, 10)
            ]))
            path = ws.root / "work" / "outline.md"
            path.write_text("如何复习\n" + "```json\n[bad json]\n```", encoding="utf-8")
            prep = self._cli("prepare", ws.root, "--stages", "polish")
            self.assertEqual(prep["warnings"][0]["code"], "INVALID_OUTLINE_FORMAT")
            self.assertTrue(prep["data"]["stages"][0]["needs_headings"])
            self.assertTrue(self._cli("chunk", ws.root, "--no-outline")["ok"])
            self.assertNotIn("warnings", self._cli("prepare", ws.root, "--stages", "polish"))
            external = Path(td) / "读书提纲.md"
            outline = "[案例](#例子) 引出什么问题？之后再回到条件。"
            external.write_text(outline, encoding="utf-8")
            plain = self._cli("chunk", ws.root, "--outline-json", external)
            self.assertFalse(plain["data"]["outline_used"])
            self.assertNotIn("warnings", plain)
            self.assertEqual(sum(c["segment_count"] for c in plain["data"]["chunks"]), 9)
            for stages in ("polish", "headings,front", "back"):
                plans = self._cli("prepare", ws.root, "--stages", stages, "--inline")["data"]["stages"]
                for plan in plans:
                    if plan["stage"] == "polish":
                        self.assertIn(outline, plan["shared_prompt_text"])
                        self.assertNotIn("如何复习", plan["shared_prompt_text"])
                    for packet in plan["packets"]:
                        if plan["stage"] == "polish":
                            self.assertIn(plan["shared_prompt_path"], packet["prompt_text"])
                            self.assertNotIn(outline, packet["prompt_text"])
                        else:
                            self.assertIn(outline, packet["prompt_text"])
                        self.assertNotIn("如何复习", packet["prompt_text"])
                        Path(packet["target_path"]).write_text("测试正文。", encoding="utf-8")

    def test_asr_kit_cli_update_notice_and_coverage_review(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch(
            "ln_core.asr.engines.find_asr_kit", return_value="asr-kit"
        ), mock.patch("ln_core.asr.engines.run_cmd") as run:
            ws = Workspace.for_source(Path(td), "local", "interview")
            ws.save_meta(MediaMeta("interview", "local", "访谈", duration_sec=100))
            media = ws.root / "media" / "访谈.wav"
            media.write_bytes(b"0")
            path = Path(td) / "out.json"
            update = {"current": "0.1.0", "latest": "0.2.0", "upgrade_cmd": "asr-kit update --yes"}
            response = {
                "ok": True, "command": "transcribe", "warnings": ["Check the recording."],
                "update_available": update,
                "data": {
                    "engine": "funasr", "model": "paraformer-zh", "outputs": {"json": str(path)},
                    "runtime_meta": {"actual_device": "cpu", "batch_size": 1, "fallback_reason": "CPU fallback"},
                },
            }
            run.return_value = CmdResult(0, json.dumps(response), "", [])
            segment = {"id": 1, "start_sec": 0, "end_sec": 94, "text": "这是一段足够长的测试访谈。" * 8,
                       "speaker": "嘉宾"}
            transcript = {"schema_version": "1.0", "language": "zh", "segments": [segment]}
            path.write_text(json.dumps(transcript), encoding="utf-8")
            result = self._cli("transcribe", ws.root, "--engine", "funasr", "--model", "paraformer-zh",
                               "--lang", "zh", "--device", "cpu", "--batch-size", "auto")
            self.assertEqual(run.call_count, 1)
            argv = run.call_args.args[0]
            for flag, value in (("--engine", "funasr"), ("--model", "paraformer-zh"),
                                ("--lang", "zh"), ("--device", "cpu"), ("--batch-size", "auto")):
                self.assertEqual(argv[argv.index(flag) + 1], value)
            data = result["data"]
            self.assertEqual(data["asr_update_available"], update)
            self.assertEqual(data["engine"], "funasr")
            self.assertEqual(data["model"], "paraformer-zh")
            self.assertEqual(data["language_gate"]["verdict"], "pass")
            self.assertEqual(data["language_gate"]["coverage_ratio"], 0.94)
            self.assertIn("Check the recording.", result["warnings"])
            self.assertIn("CPU fallback", result["warnings"])
            self.assertTrue(any("0.2.0" in w and "asr-kit update --yes" in w for w in result["warnings"]))
            self.assertIn("prepare", result["next_action"])
            self.assertEqual(ws.load_transcript().segments[0].speaker, "嘉宾")

            original = ws.transcript_path.read_bytes()
            segment["end_sec"] = 30
            path.write_text(json.dumps(transcript), encoding="utf-8")
            failed = self._cli("transcribe", ws.root, "--lang", "zh", "--batch-size", 2, expected=2)
            argv = run.call_args.args[0]
            self.assertEqual(argv[argv.index("--batch-size") + 1], "2")
            self.assertEqual(failed["error"]["code"], "ASR_TRANSCRIPT_REVIEW")
            self.assertEqual(failed["data"]["asr_update_available"], update)
            self.assertIn("asr-kit update --yes", failed["warnings"][-1])
            details = failed["error"]["details"]
            self.assertEqual(details["language_gate"]["coverage_ratio"], 0.3)
            self.assertEqual(details["asr_update_available"], update)
            self.assertEqual(Path(details["candidate"]).name, "transcript.review.json")
            self.assertTrue(Path(details["candidate"]).is_file())
            self.assertEqual(ws.transcript_path.read_bytes(), original)

    def test_asr_invalid_batch_size(self) -> None:
        for value in ("0", "-1", "1.5", "abc"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                ln_cli.build_parser().parse_args(["transcribe", "ws", "--batch-size", value])
            self.assertEqual(ctx.exception.code, 2)

    def test_asr_mismatch_does_not_replace_previous_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Workspace.for_source(Path(td), "local", "test")
            ws.save_meta(MediaMeta("test", "local", "原始材料"))
            ws.save_transcript(TranscriptDoc("zh", "human_sub", "local", [
                TranscriptSegment(1, 0, 60, "保留之前的字幕。")]))
            original = ws.transcript_path.read_bytes()
            media = ws.root / "media" / "a.wav"
            media.write_bytes(b"0")
            wrong = TranscriptDoc("en", "asr", "mock", [
                TranscriptSegment(1, 0, 60, "This is only a test of the language gate. " * 8)])
            with mock.patch.object(ln_cli, "transcribe_with_fallback", return_value=(wrong, "mock", [])):
                result = self._cli("transcribe", ws.root, "--lang", "zh", expected=2)
            self.assertEqual(result["error"]["code"], "ASR_TRANSCRIPT_REVIEW")
            self.assertTrue(Path(result["error"]["details"]["candidate"]).exists())
            self.assertEqual(ws.transcript_path.read_bytes(), original)
            self.assertNotIn("prepare", result["next_action"])

    def test_obsidian_sink_exact_file_draft_strip_assets_wikilinks_and_whitelist_git(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vault = root / "vault"
            author_dir = vault / "学习笔记" / "测试UP"
            author_dir.mkdir(parents=True)

            # Initialize git repo + create .obsidian runtime file + pre-existing old note with status: draft
            subprocess.run(["git", "init"], cwd=vault, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=vault, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=vault, check=True)

            old_note = author_dir / "“旧系列”——前作【万字分析】.md"
            old_note.write_text("---\ntitle: 旧系列\nstatus: draft\n---\n\n旧内容\n", encoding="utf-8")
            obsidian_dir = vault / ".obsidian"
            obsidian_dir.mkdir()
            (obsidian_dir / "workspace.json").write_text('{"dirty": true}', encoding="utf-8")
            subprocess.run(["git", "add", str(old_note)], cwd=vault, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=vault, check=True, capture_output=True)

            # Build workspace with draft + image asset + both curved-quote and straight-quote wikilinks
            ws = Workspace.for_source(root / "ws", "bilibili", "BV1pub12345")
            ws.save_meta(MediaMeta(source_id="BV1pub12345", platform="bilibili", title="新笔记", author="测试UP"))
            img = ws.root / "media" / "shot.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            ws.draft_path.write_text(
                "---\n"
                "title: 新笔记\n"
                "status: draft\n"
                "tags: [测试]\n"
                "---\n\n"
                "> [!note] 知识库外草稿\n"
                "> 经确认后入库。\n\n"
                f"![关键帧]({img})\n\n"
                "关联前作：[[“旧系列”——前作]] 和直引号错误链接：[[\"旧系列\"——前作]]。\n",
                encoding="utf-8",
            )

            cfg = load_config(
                cli_overrides={
                    "storage": {
                        "default_sink": "obsidian-git",
                        "obsidian": {"vault_path": str(vault), "notes_subdir": "学习笔记"},
                    }
                }
            )
            sink = ObsidianGitSink(cfg)
            plan = sink.plan_publish(ws)
            self.assertEqual(len(plan.asset_transfers), 1)
            self.assertIn("“旧系列”——前作【万字分析】", plan.related_notes)

            res = sink.publish(ws, plan, commit=True, push=False)
            self.assertTrue(res.verified)
            self.assertIsNotNone(res.git_commit)

            published = Path(res.target_path).read_text(encoding="utf-8")
            self.assertNotIn("status: draft", published)
            self.assertNotIn("知识库外草稿", published)
            self.assertIn("![[学习笔记/测试UP/assets/新笔记/shot.png]]", published)

            # CRITICAL: old sibling note's status: draft MUST remain untouched!
            self.assertIn("status: draft", old_note.read_text(encoding="utf-8"))

            # Wikilink check: curved-quote prefix matches, straight-quote detected as quote mismatch!
            self.assertIn("“旧系列”——前作", res.wikilink_checks["resolved"])
            self.assertEqual(len(res.wikilink_checks["quote_mismatches"]), 1)

            # Git commit MUST NOT include .obsidian/workspace.json!
            committed = subprocess.run(
                ["git", "show", "--name-only", "--pretty=format:", "HEAD"],
                cwd=vault,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertNotIn(".obsidian", committed)

    def test_local_markdown_and_notion_sinks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = Workspace.for_source(root / "ws", "local", "demo")
            ws.save_meta(MediaMeta(source_id="demo", platform="local", title="便携笔记", author="Alice"))
            img = ws.root / "media" / "pic.jpg"
            img.write_bytes(b"jpg")
            ws.draft_path.write_bytes(
                (
                    f"\ufeff---\r\ntitle: 便携笔记\r\nstatus: draft\r\n---\r\n\r\n# 标题\r\n\r\n<!-- ln:zone=body -->\r\n\r\n"
                    f"## 第一章\r\n\r\n#### 四级展开\r\n\r\n![图]({img})\r\n\r\n> 引用第一段\r\n> \r\n> 引用第二段\r\n"
                ).encode("utf-8")
            )

            cfg = load_config(
                cli_overrides={
                    "storage": {
                        "local_md": {"output_dir": str(root / "out")},
                        "notion": {"parent_page_id": "page_123"},
                    }
                }
            )
            local_sink = LocalMarkdownSink(cfg)
            plan = local_sink.plan_publish(ws)
            res = local_sink.publish(ws, plan)
            self.assertTrue(res.verified)
            out_md = Path(res.target_path).read_text(encoding="utf-8")
            self.assertIn("![图](assets/便携笔记/pic.jpg)", out_md)
            self.assertNotIn("status: draft", out_md)

            notion_sink = NotionSink(cfg)
            nplan = notion_sink.plan_publish(ws)
            self.assertIn("notion://page/page_123", nplan.target_path)
            blocks = markdown_to_notion_blocks(out_md)
            self.assertTrue(any(b["type"] == "heading_1" for b in blocks))
            self.assertTrue(any(b["type"] == "heading_2" for b in blocks))
            self.assertTrue(any(b["type"] == "heading_3" and b["heading_3"]["rich_text"][0]["text"]["content"] == "四级展开" for b in blocks))
            self.assertTrue(any(b["type"] == "quote" for b in blocks))
            self.assertFalse(any("ln:zone" in str(b) for b in blocks))
            self.assertFalse(any(b["type"] == "paragraph" and b["paragraph"]["rich_text"][0]["text"]["content"].strip() == ">" for b in blocks))
            # Also directly verify CRLF frontmatter is NOT leaked into Notion paragraph blocks
            crlf_blocks = markdown_to_notion_blocks("\ufeff---\r\ntitle: CRLF测试\r\ntags: [a]\r\n---\r\n\r\n# 标题\r\n\r\n正文\r\n")
            self.assertFalse(any("CRLF测试" in str(b) for b in crlf_blocks))

    def test_cli_end_to_end_local_subtitle_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            srt = root / "talk.srt"
            srt.write_text(
                "1\n00:00:01,000 --> 00:00:10,000\n今天我们要讲的是软件架构里的分层解耦与契约设计原则。\n\n"
                "2\n00:00:10,000 --> 00:00:25,000\n把确定性操作交给脚本，把语义理解与深度分析交给提示词，就能同时获得高稳定性与高上限。\n",
                encoding="utf-8",
            )
            cfg_file = root / "cfg.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "workspace": {"root": str(root / "workspaces")},
                        "storage": {
                            "default_sink": "local-md",
                            "local_md": {"output_dir": str(root / "published")},
                        },
                    }
                ),
                encoding="utf-8",
            )

            def run_cli(*args: str) -> tuple[int, dict]:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = ln_cli.main(["--config", str(cfg_file), *args])
                return code, json.loads(buf.getvalue())

            code, plugs = run_cli("plugins")
            self.assertEqual(code, 0)
            source_names = [s["name"] for s in plugs["data"]["sources"]]
            self.assertIn("baidu-netdisk", source_names)
            self.assertNotIn("baidupan", source_names)
            self.assertNotIn("quarkpan", source_names)
            self.assertNotIn("llm_backends", plugs["data"])

            code, fetched = run_cli("fetch", str(srt), "--lang", "zh")
            self.assertEqual(code, 0)
            self.assertTrue(fetched["data"]["subtitle_acquired"])
            ws_path = Path(fetched["data"]["workspace"])

            code, prep = run_cli(
                "prepare",
                str(ws_path),
                "--profile",
                "concise",
                "--stages",
                "polish,back",
                "--focus",
                "验证脚本与提示词的分工边界",
                "--inline",
            )
            self.assertEqual(code, 0)
            self.assertEqual(prep["data"]["stages"][0]["stage"], "polish")
            self.assertIn("prompt_text", prep["data"]["stages"][0]["packets"][0])
            self.assertIn("验证脚本与提示词的分工边界", prep["data"]["stages"][1]["packets"][0]["prompt_text"])

            # Simulate Agent fulfilling v4 adaptive slots (clean front, semantic H2 body, free H3 analysis)
            (ws_path / "work" / "front.md").write_text(
                "---\ntitle: 分层架构\ntags: [架构]\n---\n\n# 分层架构\n\n"
                "> [!info]- 来源信息\n> 来源：本地字幕\n\n"
                "**分层解耦**让确定性脚本与语义提示词各司其职。\n",
                encoding="utf-8",
            )
            (ws_path / "work" / "polished" / "polished-01.md").write_text(
                "## 分层解耦的价值\n\n**确定性操作交给脚本**，**语义理解交给提示词**；**统一中间格式**带来**稳定扩展能力**。\n\n"
                "## 落地建议\n\n循序渐进演进，先抽契约，再拆分插件实现。\n",
                encoding="utf-8",
            )
            (ws_path / "work" / "back.md").write_text(
                "## 深度分析\n\n本篇明确了脚本底座与语义提示词的边界。\n\n"
                "### 什么时候不该急着分层抽象？\n\n一次性小脚本强行拆分反而徒增维护成本。\n",
                encoding="utf-8",
            )

            code, asm = run_cli("assemble", str(ws_path))
            self.assertEqual(code, 0)
            code, aud = run_cli("audit", str(ws_path))
            self.assertEqual(code, 0, msg=aud)
            code, pub_dry = run_cli("publish", str(ws_path), "--dry-run")
            self.assertEqual(code, 0)
            self.assertTrue(pub_dry["data"]["dry_run"])
            code, pub_real = run_cli("publish", str(ws_path), "--yes")
            self.assertEqual(code, 0)
            self.assertTrue(Path(pub_real["data"]["result"]["target_path"]).exists())

            code, st = run_cli("status", str(ws_path))
            self.assertEqual(code, 0)
            self.assertEqual(st["data"]["manifest"]["stages"]["publish"]["status"], "done")

    def test_obsidian_auto_detect_vault_and_frontmatter_and_cli_metadata_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Vault with .obsidian + .git, NO vault_path configured anywhere!
            vault = root / "obsidian_vault"
            (vault / ".obsidian").mkdir(parents=True)
            subprocess.run(["git", "init"], cwd=vault, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=vault, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=vault, check=True)

            ws = Workspace.for_source(root / "ws", "baidu-netdisk", "1-1-2_dec")
            # Simulate sourceless Baidu Netdisk metadata (empty author, _dec title)
            ws.save_meta(MediaMeta(source_id="1-1-2_dec", platform="baidu-netdisk", title="1-1-2 架构导论_dec", author=""))
            img = ws.root / "media" / "diagram.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            ws.draft_path.write_text(
                "---\n"
                'title: "1-1-2 架构导论"\n'
                "author: 张教授\n"
                "status: draft\n"
                "---\n\n"
                "# 1-1-2 架构导论\n\n"
                f"![示意图]({img})\n",
                encoding="utf-8",
            )

            cfg_file = root / "empty_cfg.json"
            cfg_file.write_text(
                json.dumps({"storage": {"default_sink": "obsidian-git", "obsidian": {"vault_path": ""}}}),
                encoding="utf-8",
            )
            target_md = vault / "学习笔记" / "张教授" / "1-1-2 架构导论.md"

            def run_cli(*args: str) -> tuple[int, dict]:
                buf = io.StringIO()
                with mock.patch.dict(os.environ, {"LN_OBSIDIAN_VAULT": ""}, clear=False), redirect_stdout(buf):
                    code = ln_cli.main(["--config", str(cfg_file), *args])
                return code, json.loads(buf.getvalue())

            # Publish passing ONLY --target (no --vault, no LN_OBSIDIAN_VAULT, no config vault_path)
            code, pub = run_cli("publish", str(ws.root), "--target", str(target_md), "--yes", "--commit")
            self.assertEqual(code, 0, msg=pub)
            self.assertEqual(pub["data"]["plan"]["extra"]["vault_root"], str(vault.resolve()))
            self.assertEqual(pub["data"]["plan"]["extra"]["vault_source"], "auto_detected:.obsidian")
            self.assertTrue(target_md.exists())
            self.assertIn("![[学习笔记/张教授/assets/1-1-2 架构导论/diagram.png]]", target_md.read_text(encoding="utf-8"))

            # Commit message uses clean Frontmatter title/author (NO _dec, NO 未分类!)
            commit_msg = subprocess.run(
                ["git", "log", "-1", "--pretty=%s"],
                cwd=vault,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
            self.assertEqual(commit_msg, "新增笔记：1-1-2 架构导论（张教授）")

            # 2. Explicit --title and --author CLI overrides beat Frontmatter and media_meta
            target_md_2 = vault / "学习笔记" / "李老师" / "第二讲.md"
            code2, pub2 = run_cli(
                "publish",
                str(ws.root),
                "--target",
                str(target_md_2),
                "--title",
                "第二讲：自定义标题",
                "--author",
                "李老师",
                "--yes",
                "--commit",
            )
            self.assertEqual(code2, 0, msg=pub2)
            commit_msg_2 = subprocess.run(
                ["git", "log", "-1", "--pretty=%s"],
                cwd=vault,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
            self.assertEqual(commit_msg_2, "新增笔记：第二讲：自定义标题（李老师）")

            # 3. No author anywhere -> commit message omits （未分类）
            ws.draft_path.write_text("---\ntitle: 无作者课程\n---\n\n内容\n", encoding="utf-8")
            target_md_3 = vault / "学习笔记" / "无作者课程.md"
            code3, pub3 = run_cli("publish", str(ws.root), "--target", str(target_md_3), "--yes", "--commit")
            self.assertEqual(code3, 0, msg=pub3)
            commit_msg_3 = subprocess.run(
                ["git", "log", "-1", "--pretty=%s"],
                cwd=vault,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
            self.assertEqual(commit_msg_3, "新增笔记：无作者课程")
            self.assertNotIn("未分类", commit_msg_3)

            # 4. .git-only Vault auto-detection (no .obsidian)
            git_only = root / "git_only_vault"
            (git_only / ".git").mkdir(parents=True)
            detected, src = detect_vault_root_from_target(git_only / "notes" / "sub" / "a.md")
            self.assertEqual(detected, git_only.resolve())
            self.assertEqual(src, "auto_detected:.git")

            # 5. Explicit --vault without --target computes default path under vault
            code4, dry4 = run_cli("publish", str(ws.root), "--vault", str(vault), "--dry-run")
            self.assertEqual(code4, 0, msg=dry4)
            self.assertEqual(dry4["data"]["plan"]["extra"]["vault_source"], "cli:--vault")
            self.assertTrue(dry4["data"]["plan"]["target_path"].endswith("无作者课程.md"))

            # 6. --output-dir without --sink automatically selects local-md
            out_dir = root / "portable_out"
            code5, pub5 = run_cli("publish", str(ws.root), "--output-dir", str(out_dir), "--yes")
            self.assertEqual(code5, 0, msg=pub5)
            self.assertEqual(pub5["data"]["result"]["sink"], "local-md")
            self.assertTrue(Path(pub5["data"]["result"]["target_path"]).is_relative_to(out_dir.resolve()))

            # 7. Target outside any .obsidian/.git ancestor fails cleanly with OBSIDIAN_VAULT_NOT_CONFIGURED
            non_vault_target = root / "plain_dir" / "note.md"
            sink = ObsidianGitSink(load_config(cli_overrides={"storage": {"obsidian": {"vault_path": ""}}}))
            with mock.patch.dict(os.environ, {"LN_OBSIDIAN_VAULT": ""}, clear=False):
                with self.assertRaises(ConfigOrAuthError) as err_ctx:
                    sink.plan_publish(ws, target_override=str(non_vault_target))
            self.assertEqual(err_ctx.exception.code, "OBSIDIAN_VAULT_NOT_CONFIGURED")

            # 8. local-md without --output-dir / absolute --target fails cleanly instead of writing ./notes-output
            code6, err6 = run_cli("publish", str(ws.root), "--sink", "local-md", "--dry-run")
            self.assertEqual(code6, 2)
            self.assertEqual(err6["error"]["code"], "LOCAL_MD_OUTPUT_NOT_CONFIGURED")

            # 9. Conflicting --vault + --output-dir fails cleanly
            code7, err7 = run_cli("publish", str(ws.root), "--vault", str(vault), "--output-dir", str(out_dir))
            self.assertEqual(code7, 2)
            self.assertEqual(err7["error"]["code"], "CONFLICTING_PUBLISH_FLAGS")

            # 10. Dry-run next_action preserves --commit --push and quotes workspace path
            code8, dry8 = run_cli(
                "publish",
                str(ws.root),
                "--target",
                str(target_md),
                "--dry-run",
                "--commit",
                "--push",
            )
            self.assertEqual(code8, 0)
            self.assertIn("--commit", dry8["next_action"])
            self.assertIn("--push", dry8["next_action"])
            self.assertIn(f'"{ws.root.resolve()}"', dry8["next_action"])

    def test_audit_error_envelopes_workspace_id_and_short_flow_recommendations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_file = root / "cfg.json"
            cfg_file.write_text(json.dumps({"workspace": {"root": str(root / "workspaces")}}), encoding="utf-8")

            def run_cli(*args: str) -> tuple[int, dict]:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = ln_cli.main(["--config", str(cfg_file), *args])
                return code, json.loads(buf.getvalue())

            # 1. Nonexistent audit target -> structured AUDIT_TARGET_NOT_FOUND (not UNEXPECTED_ERROR!)
            code, missing = run_cli("audit", str(root / "does_not_exist.md"))
            self.assertEqual(code, 2)
            self.assertEqual(missing["error"]["code"], "AUDIT_TARGET_NOT_FOUND")
            self.assertTrue(missing["next_action"])

            # 2. Fetch short SRT (>=50 Chinese letters to pass language gate) -> reports text_chars & recommended_flow="short"
            srt = root / "mini.srt"
            srt.write_text(
                "1\n00:00:01,000 --> 00:00:10,000\n"
                "这是一段用来验证自动短文分流逻辑的完整测试字幕，包含足够的中文字符以确保通过默认语言门禁检查。\n\n"
                "2\n00:00:10,000 --> 00:00:25,000\n"
                "当整篇文字稿纯正文字数不超过单块字符预算时，系统应当直接推荐短内容单块流程，避免多走冗余分块阶段。\n",
                encoding="utf-8",
            )
            code, fetched = run_cli("fetch", str(srt), "--lang", "zh")
            self.assertEqual(code, 0)
            self.assertEqual(fetched["data"]["recommended_flow"], "short")
            self.assertGreater(fetched["data"]["text_chars"], 20)
            self.assertIn("--stages polish,front", fetched["next_action"])
            self.assertNotIn(",back", fetched["next_action"])
            ws_id = Path(fetched["data"]["workspace"]).name

            # 3. Audit by workspace ID before assemble -> structured MISSING_DRAFT (exit 2)
            code, no_draft = run_cli("audit", ws_id)
            self.assertEqual(code, 2)
            self.assertEqual(no_draft["error"]["code"], "MISSING_DRAFT")
            self.assertIn("assemble", no_draft["next_action"])

            # 4. Prepare with invalid glossary -> GLOSSARY_NOT_FOUND & does NOT pollute manifest
            code, bad_g = run_cli("prepare", ws_id, "--glossary", "nonexistent_glossary", "--stages", "polish")
            self.assertEqual(code, 2)
            self.assertEqual(bad_g["error"]["code"], "GLOSSARY_NOT_FOUND")
            manifest = json.loads((Path(fetched["data"]["workspace"]) / "manifest.json").read_text(encoding="utf-8"))
            self.assertIsNone(manifest.get("glossary"))

            # 5. Short prepare next_action clarifies polished-01.md (no body.md needed)
            code, short_prep = run_cli("prepare", ws_id, "--stages", "polish,front,back")
            self.assertEqual(code, 0)
            self.assertIn("polished-01.md", short_prep["next_action"])

            # 6. Status listing exposes has_draft and audit_status
            code, st_all = run_cli("status")
            self.assertEqual(code, 0)
            self.assertEqual(st_all["data"]["count"], 1)
            self.assertFalse(st_all["data"]["workspaces"][0]["has_draft"])
            self.assertIsNone(st_all["data"]["workspaces"][0]["audit_status"])

            # 7. P0-2: Invalid --profile MUST fail cleanly WITHOUT polluting manifest.json;
            #    valid profile persists across subsequent prepare calls even when omitted;
            #    LN_DEFAULT_PROFILE works end-to-end across prepare -> assemble -> audit!
            code_bad_p, bad_p = run_cli("prepare", ws_id, "--profile", "no_such_profile", "--stages", "front")
            self.assertEqual(code_bad_p, 2)
            self.assertEqual(bad_p["error"]["code"], "UNKNOWN_PROFILE")
            manifest_after_bad = json.loads((Path(fetched["data"]["workspace"]) / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotEqual(manifest_after_bad.get("profile"), "no_such_profile")

            # Phase 1 sets concise, Phase 2 omits --profile -> inherits concise from manifest!
            code_p1, p1 = run_cli("prepare", ws_id, "--profile", "concise", "--stages", "front")
            self.assertEqual(code_p1, 0)
            self.assertEqual(p1["data"]["profile"], "concise")
            code_p2, p2 = run_cli("prepare", ws_id, "--stages", "back")
            self.assertEqual(code_p2, 0)
            self.assertEqual(p2["data"]["profile"], "concise")

            # Fresh workspace with LN_DEFAULT_PROFILE=concise (no --profile anywhere) -> assemble & audit honor concise!
            srt2 = root / "mini2.srt"
            srt2.write_text(srt.read_text(encoding="utf-8"), encoding="utf-8")
            with mock.patch.dict(os.environ, {"LN_DEFAULT_PROFILE": "concise"}, clear=False):
                code_f2, f2 = run_cli("fetch", str(srt2), "--lang", "zh")
                self.assertEqual(code_f2, 0)
                ws2_path = Path(f2["data"]["workspace"])
                m2_init = json.loads((ws2_path / "manifest.json").read_text(encoding="utf-8"))
                self.assertIsNone(m2_init.get("profile"))
                code_pr2, pr2 = run_cli("prepare", str(ws2_path), "--stages", "polish,front,back")
                self.assertEqual(code_pr2, 0)
                self.assertEqual(pr2["data"]["profile"], "concise")
                (ws2_path / "work" / "front.md").write_text("---\ntitle: 测试\n---\n\n# 测试\n\n导读。\n", encoding="utf-8")
                long_concise_body = "这是一段精炼正文，包含足够的中文内容和标点符号。" * 25
                (ws2_path / "work" / "polished" / "polished-01.md").write_text(
                    f"## 第一章\n\n**重点一**、**重点二**、**重点三**、**重点四**。{long_concise_body}\n\n"
                    f"## 第二章\n\n{long_concise_body}\n",
                    encoding="utf-8",
                )
                (ws2_path / "work" / "back.md").write_text("## 深度分析\n\n### 焦点\n\n判断。\n", encoding="utf-8")
                self.assertEqual(run_cli("assemble", str(ws2_path))[0], 0)
                code_aud2, aud2 = run_cli("audit", str(ws2_path))
                self.assertEqual(code_aud2, 0, msg=aud2)
                self.assertEqual(aud2["data"]["note_audit"]["profile"], "concise")

    def test_v43_no_outline_flow_prepare_routing_clear_glossary_audit_warnings_and_error_logs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = Workspace.for_source(root, "local", "v43_cli")
            ws.save_meta(MediaMeta("v43_cli", "local", "v4.3 闭环测试", "作者"))
            ws.save_transcript(
                TranscriptDoc(
                    "zh",
                    "asr",
                    "mock",
                    [TranscriptSegment(i, float(i), float(i + 1), f"第{i}段详细论证内容。" * 45) for i in range(1, 25)],
                )
            )

            # 1. status exposes log_path
            st = self._cli("status", ws.root)
            self.assertTrue(st["data"]["log_path"].endswith("run.jsonl"))

            # 2. prepare --stages outline,front still guides next_action to chunk (not back!)
            out_front = self._cli("prepare", ws.root, "--stages", "outline,front")
            self.assertIn("chunk", out_front["next_action"])
            self.assertNotIn("--stages back", out_front["next_action"])

            # 3. chunk --no-outline on long transcript without outline.md lets subsequent `prepare --stages polish` succeed
            ch = self._cli("chunk", ws.root, "--no-outline")
            self.assertTrue(ch["ok"])
            self.assertIn("--stages polish", ch["next_action"])

            # Write front.md beforehand; polish next_action MUST NOT ask to re-prepare front
            demo_glossary = root / "demo_terms.json"
            demo_glossary.write_text(json.dumps({"name": "demo", "aliases": {"微服雾": "微服务"}}, ensure_ascii=False), encoding="utf-8")
            (ws.root / "work" / "front.md").write_text("---\ntitle: 测试\n---\n\n# 测试\n\n导读。\n", encoding="utf-8")
            pol = self._cli("prepare", ws.root, "--stages", "polish", "--glossary", str(demo_glossary), "--inline")
            self.assertTrue(pol["ok"])
            self.assertTrue(pol["data"]["glossary_loaded"])
            self.assertIn("--stages headings", pol["next_action"])
            self.assertNotIn("front", pol["next_action"])

            # 4. --clear-glossary clears persisted glossary cleanly
            cleared = self._cli("prepare", ws.root, "--stages", "front", "--clear-glossary", "--inline")
            self.assertEqual(cleared["data"]["glossary_loaded"], [])
            self.assertNotIn("微服雾", cleared["data"]["stages"][0]["packets"][0]["prompt_text"])
            after_clear = self._cli("prepare", ws.root, "--stages", "front")
            self.assertEqual(after_clear["data"]["glossary_loaded"], [])

            # 5. audit surfaces note_audit warnings in top-level warnings and review next_action
            (ws.root / "work" / "body.md").write_text(
                "## 单一主论点\n\n" + "这是原话，微服雾重复说明原因。" * 80 + "\n",
                encoding="utf-8",
            )
            (ws.root / "work" / "back.md").write_text("## 深度分析\n\n### 条件\n\n检验。\n", encoding="utf-8")
            self._cli("assemble", ws.root, "--profile", "inline-raw")
            aud = self._cli("audit", ws.root, "--profile", "inline-raw", "--glossary", str(demo_glossary))
            self.assertTrue(aud["ok"])
            warn_codes = {w["code"] for w in aud["warnings"]}
            self.assertIn("LOW_MAJOR_HEADINGS", warn_codes)
            self.assertIn("ASR_ALIAS_RESIDUAL", warn_codes)
            self.assertTrue(all(w["source"] == "note_audit" for w in aud["warnings"]))
            self.assertIn("note_audit warnings", aud["next_action"])
            self.assertNotIn("publish", aud["next_action"])

            # 6. Error envelopes attach error.log_path and write structured logs (including traceback for unexpected errors)
            bad = self._cli("prepare", ws.root, "--stages", "nonexistent_stage", expected=2)
            self.assertTrue(bad["error"]["log_path"].endswith("run.jsonl"))
            self.assertTrue(Path(bad["error"]["log_path"]).is_file())

            with mock.patch.object(ln_cli, "_cmd_status", side_effect=RuntimeError("boom-diag")):
                boom = self._cli("status", ws.root, expected=1)
            self.assertEqual(boom["error"]["code"], "UNEXPECTED_ERROR")
            self.assertTrue(boom["error"]["log_path"].endswith("run.jsonl"))
            self.assertIn("run.jsonl", boom["next_action"])
            log_text = Path(boom["error"]["log_path"]).read_text(encoding="utf-8")
            self.assertIn("boom-diag", log_text)
            self.assertIn("RuntimeError", log_text)


if __name__ == "__main__":
    unittest.main()
