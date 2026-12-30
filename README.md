# learning-notes

将视频、音频、字幕、文字稿或网页整理成高质量、可核查的 Markdown 学习笔记（Agent Skill + 分层 CLI 流水线，v1.0）。

设计核心：**确定性流程交给脚本，语义写作交给按阶段披露的提示词包，出错先看结构化错误码与日志，必要时才读源码。**

## 特性亮点

- **渐进式披露（Progressive Disclosure）**：入口 [SKILL.md](./SKILL.md) 仅 ~40 行；每次 `prepare` 按当前阶段和待办批次生成精简 Prompt Packet，避免一次性预读全部模板与 Schema。
- **插件化五层内核（`scripts/ln_core/`）**：
  - **Sources（来源层）**：Bilibili、YouTube、小宇宙播客（基于 OpenCLI `xiaoyuzhou-web` 插件）、百度网盘（内置零依赖 OpenList WebDAV/REST 客户端）、本地音视频/字幕/文本、网页。
  - **Subtitles（字幕层）**：旁挂字幕 → 平台字幕 → 内嵌字幕责任链 + 语言与时长覆盖率门禁（自动拦截截断或错语字幕并回退 ASR）。
  - **ASR（语音转录层）** 委托独立的 [asr-kit](https://github.com/AloneAtWar/asr-kit) CLI 选择模型、调度 GPU 和处理回退。learning-notes 检查转录语言和时长覆盖率，未通过时保留原稿并另存待复核的转录。
  - **Content Pipeline（写作与审计层）**：自由大纲、按纯文本预算分块、`--pending` 断点分批润色、标题方案保序合并（`heading-plan` + `merge`）、四区确定性拼装（导读 / 正文 / 评论原样渲染 / 独立深度分析）、原文覆盖率与分页审计。
  - **Storage Sinks（发布层）**：Obsidian Vault + 白名单 Git 提交、本地 Markdown 目录、Notion；默认只交付草稿，入库强制 `--dry-run` 预览并需 `--yes` 明确确认。
- **跨会话续做与依赖失效追踪**：`manifest.json` + `work/progress.json` 记录每步产物与哈希，支持断点续做、修改上游自动标脏下游。

## 安装作为 Agent Skill

支持主流 Agent Skills 规范客户端（Claude Code / Codex / OpenCode / Antigravity 等）：

```bash
# 通过 skills CLI 安装
npx skills add AloneAtWar/learning-notes
```

或直接克隆到你的 Agent 技能目录：

```bash
git clone https://github.com/AloneAtWar/learning-notes.git
```

## 运行环境与可选依赖

核心 CLI（`scripts/ln_cli.py`）仅依赖 **Python 3.10+ 标准库**（解析 YAML 配置建议安装 `PyYAML`）。按需开启各项能力：

```bash
# 仅核心 + YAML 解析
pip install pyyaml

# 仅在需要语音转录时安装 asr-kit 并配置本地引擎
uv tool install git+https://github.com/AloneAtWar/asr-kit.git
asr-kit setup --yes
```

转录默认用 `--engine auto`。如果配置了云端密钥，本地引擎不可用或转录失败时，自动路由可能把录音发给 `cloud-asr`。仅允许本地处理时，指定 `--engine funasr` 或 `--engine faster-whisper`。可用 `--model` 指定模型，`--batch-size` 接受 `auto` 或正整数。

CLI 依次查找 `ASR_KIT_BIN`、`asr.executable`（可用 `LN_ASR_EXECUTABLE` 覆盖）和 PATH 中的 `asr-kit`。收到 `data.asr_update_available` 提示时可先完成当前任务，再按需执行 `asr-kit update --yes`。设置 `LN_ASR_NO_UPDATE_CHECK=1` 可关闭更新检查。

其他按需工具：
- **Bilibili / YouTube / 小宇宙抓取**：安装 [opencli](https://github.com/jackwener/opencli)（`npm i -g @jackwener/opencli`）；YouTube 字幕强烈建议额外安装 [youtube-panel](https://github.com/AloneAtWar/opencli-plugins) 插件（`opencli plugin install github:AloneAtWar/opencli-plugins/youtube-panel`），以绕过官方 `/api/timedtext` 的 HTTP 429 限流与浏览器依赖；无字幕下载 YouTube 媒体时需 `yt-dlp`。
- **小宇宙免登录抓取与官方逐字稿**：安装公共插件 [xiaoyuzhou-web](https://github.com/AloneAtWar/opencli-plugins)（`opencli plugin install github:AloneAtWar/opencli-plugins/xiaoyuzhou-web`），免登录、免浏览器支持单集元信息、Shownotes、音频流式下载、前 20 条热评与播客选集；如需官方 AI 逐字稿，只需在桌面浏览器中登录 `xiaoyuzhoufm.com`（插件仅在内存读取浏览器 Cookie，不落盘本地凭据文件），未登录或无逐字稿时 `--download-on-miss` 会自动下载音频并回退 `asr-kit` 转录。
- **内嵌字幕与时长探测**：`ffmpeg` / `ffprobe`。
- **百度网盘来源**：内置 OpenList 客户端，安装与只读挂载见 [references/openlist-setup.md](./references/openlist-setup.md)。

随时运行环境自检：

```bash
python scripts/ln_cli.py doctor
python scripts/ln_cli.py plugins --check
```

## 快速上手（CLI 工作流）

```bash
# 1. 拉取元信息、字幕（失败时按需下载媒体）与可选评论
python scripts/ln_cli.py fetch "<视频链接或本地路径>" --download-on-miss --comments

# 2. 若返回 needs_asr=true，运行本地或云端转录
python scripts/ln_cli.py transcribe "<workspace>"

# 3. 长文分阶段写作（短文可直接 --stages polish,front）
python scripts/ln_cli.py prepare "<workspace>" --stages outline --profile full-polish
python scripts/ln_cli.py chunk "<workspace>"
python scripts/ln_cli.py prepare "<workspace>" --stages polish --pending
python scripts/ln_cli.py prepare "<workspace>" --stages headings --heading-plan
python scripts/ln_cli.py merge "<workspace>"
python scripts/ln_cli.py prepare "<workspace>" --stages front
python scripts/ln_cli.py prepare "<workspace>" --stages back

# 4. 拼装与覆盖率审计
python scripts/ln_cli.py assemble "<workspace>"
python scripts/ln_cli.py audit "<workspace>" --coverage

# 5. 受控发布（先预览，确认后再 --yes）
python scripts/ln_cli.py publish "<workspace>" --target "<目标路径>" --dry-run
python scripts/ln_cli.py publish "<workspace>" --target "<目标路径>" --yes
```

查看所有参数：`python scripts/ln_cli.py <子命令> --help`。
Agent 完整路由规则见 [SKILL.md](./SKILL.md)。

## 配置与自定义词表

配置按优先级合并：`config.default.yaml` < `~/.config/learning-notes/config.yaml` < `<workspace>/.learning-notes.yaml` < `LN_*` 环境变量 < CLI 参数。

个人高频专名词表建议放在 `~/.config/learning-notes/glossaries/<name>.yaml`：

```yaml
name: my-domain
aliases:
  常见错词: 正确专名
ad_keywords: []
preserve_as_is: []
notes: []
```

## 目录结构

```text
learning-notes/
├── SKILL.md                 # Agent 入口（路由、模式、交付与按需排错）
├── config.default.yaml      # 分层默认配置
├── pyproject.toml           # 打包与可选依赖声明（[yaml] / [dev]）
├── references/
│   └── openlist-setup.md    # 百度网盘 OpenList 按需配置指南
├── prompts/
│   ├── base-rules.md        # 通用原则
│   ├── stages/              # 分阶段微型提示词
│   ├── profiles/            # 四种写作模式（full-polish / inline-raw / interview / concise）及 Schema
│   └── mixins/              # 分块衔接、评论精选、事实核验、深度分析
├── glossaries/              # 词表目录（个人词表建议放 ~/.config/learning-notes/glossaries/）
├── scripts/
│   ├── ln_cli.py            # 统一 CLI 入口
│   └── ln_core/             # 分层内核（sources / subtitles / asr / content / sinks）
└── tests/                   # 全链路单元测试
```

## 运行测试

```bash
python -m unittest discover -s tests
```

## License

[MIT](./LICENSE)
