---
name: learning-notes
description: 将视频、音频、字幕、文字稿或网页整理成 Markdown 学习笔记，或续做、检查和发布已有学习笔记。仅下载媒体或转录时跳过。
version: 1.0.0
---

# 整理学习笔记

忠实还原材料，围绕问题独立检验，帮助读者迁移所学。区分作者论述、观众评论、外部核验和独立判断。

使用 `python "<本技能目录>/scripts/ln_cli.py" <子命令>`。自定义配置用 `--config "<路径>"`，放在子命令之前。下文省略此前缀，`W` 代表返回的 `data.workspace`。保留用户指定的来源、语言、路径和交付范围。

## 选择起点

- 新材料执行 `fetch "<来源>" --download-on-miss`。需要评论时加 `--comments`。百度网盘目录或小宇宙播客主页先用 `fetch "<目录或播客页>" --list-files` 或 `--find "<关键词>"` 确定范围，逐个处理。
- 仅在 `data.needs_asr` 为真时执行 `transcribe "W"`，由 `asr-kit` 转录。用户要求本地处理时指定 `--engine funasr` 或 `--engine faster-whisper`。语言不符或转录不完整时先核查来源。
- 若 `doctor` 或 `transcribe` 返回 `data.asr_update_available`，先完成当前任务，再告知用户当前版本和新版本，询问是否执行 `asr-kit update --yes`。
- 多篇材料分别建工作区，用 `status` 汇总。续做用 `status "W"` 核对来源和 `data.progress`，按 `next_action` 继续。旧工作区出现 `legacy_review` 时先核对存量稿件。单篇检查可直接用 `audit "<文件.md>"`。

## 按需写作

首次 `prepare` 用 `--profile` 选择模式。默认完整润色 `full-polish`，保留原字词用 `inline-raw`，对谈用 `interview`，仅明确要求精简时用 `concise`。超过 30 分钟且用户未指定详略时先确认，不自行降级。

根据 `data.recommended_flow` 和 `next_action` 推进。每次只读本轮 `data.stages[]` 提供的 `shared_prompt_path`（如有，同一会话连续写作且 `rev` 未变时只读一次）、`packets[].prompt_path` 及包内指定的必要材料，按 `expected_format` 写入对应 `target_path`。跳过空包。不要遍历整个提示词目录或预读模板、Schema。

- 短文先用 `prepare "W" --stages "polish,front"`。有需要且有评论时追加 `,comments`。
- 长文先用 `prepare "W" --stages outline`。超过 36,000 字时可一次读完或分次读取全文文件（开头预览仅用于定位），看完全文至末段后再自由规划 `work/outline.md`，按需记清最终结论、后文对前文的修正（附原文片段编号）、术语与发言人对应关系及待核实项，再用 `chunk "W"`。明确跳过大纲时用 `chunk "W" --no-outline`，后续各阶段均忽略旧大纲，重新执行普通 `chunk` 恢复。
- 用 `prepare "W" --stages polish --pending` 逐批完成正文（单块按提示直接带标题写入 `polished-01.md`，多块写无标题正文）。默认每批 3 块，可加 `--limit 2` 等调整。多块共用 `shared_prompt_path` 中的规则、模式、词表与当前有效大纲，连续写作直接复用，换会话或 `rev` 变化（如更新词表、大纲或规则）时重读一次；各段如实保留推进与更正过程。写完本批再取下一批。遇到遗漏、重叠或顺序告警时回读原文，判断归属、重复或删减。
- 多块写齐后用 `prepare "W" --stages headings --heading-plan`，按提示包并对照大纲复核跨段语义一致性（最终结论、修正边界、术语和说话人归属），给出标题位置和必要的接缝修订；若发现跨块实质性矛盾先回改对应 `work/polished/polished-NN.md` 再重新规划。随后执行 `merge "W"` 按原序生成正文，回读接缝。可按提示同时准备缺失的导读和选评，导读结论以全文最终口径为准。
- 正文和所需选评完成后，单独运行 `prepare "W" --stages back`，结合正文注解和评论做独立分析。

用 `--focus` 指定焦点，`--glossary` 指定词表，后续沿用，分别用 `--clear-focus` 和 `--clear-glossary` 清除。按需给 `back` 加 `--related-dir`。需要核验时在正文首批和分析阶段分别加 `--mixins fact-checking`，后续待办批次沿用正文设置。

## 核对与交付

执行 `assemble "W"` 和 `audit "W" --coverage`。修正 `work/` 中的对应产物后重新拼装、复查。覆盖率反映原文进入分块的情况，原文直编还比对分块正文与成稿。待复核项按提示翻页，完整报告见 `data.report_path`。另行核实成稿有无遗漏论据、结论是否有依据，说明尚存疑点。

默认交付草稿。需要入库时用 `publish "W" --dry-run` 加目标参数预览。仅在明确确认后以相同目标改用 `--yes`。提交、推送和修改其他笔记须在用户授权范围内。

## 按需排错

正常使用直接运行 CLI。参数查 `<子命令> --help`，环境或凭据查 `doctor`，插件和词表查 `plugins`。密钥不进命令行。

失败时先看错误码、`error.suggested_action` 和 `next_action`，需要时再查 `error.log_path` 指向的日志。仅当这些信息不足以解释异常、结果与约定矛盾，或用户要求维护脚本时，才查看相关源码。
