#!/usr/bin/env python3
"""Unified CLI for learning-notes v4 layered adaptive pipeline.

Scripts handle deterministic I/O, adapters, prompt packet preparation, assembly,
quality gates, and publishing — never calling external LLM APIs directly.
Outputs clean JSON envelopes to stdout while logging traces to `logs/run.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

# Ensure sibling ln_core is importable regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ln_core import __version__
from ln_core.asr import ASR_REGISTRY, TranscribeOptions, transcribe_with_fallback
from ln_core.config import AppConfig, load_config
from ln_core.content import (
    PromptComposer,
    PromptPacketBuilder,
    assemble_workspace_draft,
    audit_chunk_coverage,
    audit_markdown_note,
    load_glossaries,
    prepare_chunks,
)
from ln_core.content.assembler import polished_files_for_work
from ln_core.content.coverage import coverage_page
from ln_core.content.progress import WorkState, file_hash, read_selection
from ln_core.doctor import list_glossary_entries, run_doctor
from ln_core.errors import ConfigOrAuthError, GateFailedError, LearningNotesError
from ln_core.logging_utils import cli_config, emit_cli_result, ensure_utf8_stdio, _configured, scrub
from ln_core.sinks import LocalMarkdownSink, ObsidianGitSink, SINK_REGISTRY, create_sink
from ln_core.sources import SOURCE_REGISTRY, resolve_source_adapter
from ln_core.subtitles import (
    SUBTITLE_REGISTRY,
    SubtitleChain,
    SubtitleContext,
    evaluate_transcript_language,
    probe_media_duration,
)
from ln_core.workspace import Workspace


def _resolve_workspace(raw: str, config: AppConfig) -> Workspace:
    p = Path(raw).expanduser()
    if p.exists() and p.is_dir():
        return Workspace(p, log_level=str(config.get("logging", "level", default="info")))
    candidate = config.workspace_root() / raw
    if candidate.exists() and candidate.is_dir():
        return Workspace(candidate, log_level=str(config.get("logging", "level", default="info")))
    raise ConfigOrAuthError(
        f"Workspace directory not found: {raw}",
        code="WORKSPACE_NOT_FOUND",
        suggested_action="Run `ln_cli.py status` to list existing workspaces or `ln_cli.py fetch <ref>` to create one.",
    )


def _asr_update_warnings(update: dict[str, Any] | None) -> list[str]:
    if not isinstance(update, dict) or not update.get("latest"):
        return []
    installed = f" (installed {update['current']})" if update.get("current") else ""
    return [
        f"asr-kit {update['latest']} is available{installed}. "
        "After this task, ask before running `asr-kit update --yes`."
    ]


def _cmd_doctor(args: argparse.Namespace, config: AppConfig) -> int:
    report = run_doctor(config, check_network=not getattr(args, "no_network", False))
    emit_cli_result(
        ok=True,
        command="doctor",
        data=report,
        warnings=_asr_update_warnings(report.get("asr_update_available")),
    )
    return 0


def _cmd_plugins(args: argparse.Namespace, config: AppConfig) -> int:
    if getattr(args, "check", False):
        report = run_doctor(config, check_network=not getattr(args, "no_network", False))
        emit_cli_result(
            ok=True,
            command="plugins",
            data={"checked": True, **report},
            warnings=_asr_update_warnings(report.get("asr_update_available")),
        )
        return 0

    composer = PromptComposer(config)
    emit_cli_result(
        ok=True,
        command="plugins",
        data={
            "version": __version__,
            "sources": SOURCE_REGISTRY.describe(),
            "subtitle_providers": SUBTITLE_REGISTRY.describe(),
            "asr_engines": ASR_REGISTRY.describe(),
            "storage_sinks": SINK_REGISTRY.describe(),
            "profiles": composer.list_profiles(),
            "mixins": composer.list_mixins(),
            "glossaries": list_glossary_entries(config),
        },
        next_action="Run `ln_cli.py doctor` (or `ln_cli.py plugins --check`) for live availability, paths, auth sources, GPU, and lock status.",
    )
    return 0


def _cmd_config(args: argparse.Namespace, config: AppConfig) -> int:
    emit_cli_result(
        ok=True,
        command="config",
        data={
            "sources": config.sources,
            "workspace_root": str(config.workspace_root()),
            "glossary_dirs": [str(p) for p in config.glossary_dirs()],
            "config": config.to_dict(),
        },
    )
    return 0


def _resume(ws: Workspace, config: AppConfig, *, assume_ready: set[str] | None = None) -> tuple[dict, str]:
    assumed = assume_ready or set()
    state = WorkState(ws)
    state.refresh()
    progress = state.progress()
    details = ws.read_manifest()["stages"].get("chunk", {}).get("details", {})
    work = state.work
    slots = {name: ("ready" if state.valid(work / name) else "stale" if state.stale(work / name)
                    else "invalid" if (work / name).exists() else "missing")
             for name in ("outline.md", "front.md", "body.md", "headings.json", "selected_comments.json", "back.md")}
    progress["slots"] = slots
    doc = ws.load_transcript()
    batch_size = state.options.get("limit") or int(config.get("content", "batch_size", default=3))
    long = bool(doc and sum(len(s.text.strip()) for s in doc.segments) > config.long_form_threshold())
    multi = progress["total"] > 1 or bool(state.options.get("needs_headings"))
    missing = []
    if "front" not in assumed and slots["front.md"] != "ready":
        missing.append("front")
    if "comments" not in assumed and ws.load_comments() and slots["selected_comments.json"] != "ready":
        missing.append("comments")
    mode = state.outline_mode(details)
    if not doc or ws.read_manifest().get("needs_asr"):
        action = f'transcribe "{ws.root}"'
    elif (long and mode == "auto" and slots["outline.md"] != "ready"
          and not state.valid(work / "outline.json") and (progress["pending"] or not progress["total"]
              or details.get("transcript_sha256") != file_hash(ws.transcript_path))):
        action = f'prepare "{ws.root}" --stages outline'
    elif long and not progress["total"]:
        action = f'chunk "{ws.root}"' + (" --no-outline" if mode == "off" else "")
    elif progress["total"] and (
        details.get("transcript_sha256") != file_hash(ws.transcript_path)
        or any(k not in details.get("overrides", {}) and details.get(k) != expected
               for k, expected in (("max_chars", config.chunk_max_chars()),
                                   ("min_tail_chars", int(config.get("content", "min_tail_chars", default=200)))))
    ):
        progress["rechunk_required"] = True
        action = f'prepare "{ws.root}" --stages polish --pending --limit {batch_size}'
    elif progress["pending"] or (not progress["total"] and slots["body.md"] != "ready"):
        action = f'prepare "{ws.root}" --stages polish --pending --limit {batch_size}'
    elif state.needs_merge() or (multi and slots["body.md"] != "ready"):
        if state.plan and slots["headings.json"] == "ready":
            action = f'merge "{ws.root}"'
        else:
            action = f'prepare "{ws.root}" --stages {",".join(["headings", *missing])} --heading-plan'
    elif missing:
        action = f'prepare "{ws.root}" --stages {",".join(missing)}'
    elif slots["back.md"] != "ready":
        action = f'prepare "{ws.root}" --stages back'
    elif assumed or not state.valid(ws.draft_path):
        action = f'assemble "{ws.root}"'
    else:
        action = f'audit "{ws.root}" --coverage'
    return progress, "Run ln_cli.py " + action


def _cmd_status(args: argparse.Namespace, config: AppConfig) -> int:
    if args.workspace:
        ws = _resolve_workspace(args.workspace, config)
        progress, action = _resume(ws, config)
        emit_cli_result(
            ok=True,
            command="status",
            data={
                "workspace": str(ws.root),
                "log_path": str(ws.root / "logs" / "run.jsonl"),
                "manifest": ws.read_manifest(),
                "disk_verification": ws.verify_artifacts(),
                "progress": progress,
            },
            next_action=action,
        )
        return 0

    root = config.workspace_root()
    items: list[dict[str, Any]] = []
    if root.exists():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "manifest.json").exists():
                ws = Workspace(child)
                try:
                    m = ws.read_manifest()
                    workspace_config = config
                    if any((child / f".learning-notes.{ext}").is_file() for ext in ("yaml", "yml", "json")):
                        workspace_config = load_config(config_file=args.config, workspace_dir=child)
                    progress, action = _resume(ws, workspace_config)
                except (OSError, ValueError, KeyError, TypeError, AttributeError, LearningNotesError) as exc:
                    items.append({"workspace": str(child), "error": scrub(str(exc))})
                    continue
                stages = {k: v.get("status") for k, v in (m.get("stages") or {}).items()}
                items.append(
                    {
                        "workspace": str(child),
                        "identity": m.get("identity", {}),
                        "progress": {k: progress[k] for k in ("total", "completed", "pending", "rechunk_required", "legacy_review")
                                     if k in progress},
                        "next_action": _configured(action),
                        "stages": stages,
                        "has_draft": ws.draft_path.exists() and ws.draft_path.stat().st_size > 0,
                        "audit_status": stages.get("audit"),
                        "updated_at": m.get("updated_at"),
                    }
                )
    emit_cli_result(
        ok=True,
        command="status",
        data={"workspace_root": str(root), "count": len(items), "workspaces": items},
    )
    return 0


def _flow_recommendation(text_chars: int, config: AppConfig, ws_root: Path, *, has_comments: bool = False) -> tuple[str, str]:
    threshold = config.long_form_threshold()
    if text_chars <= threshold:
        stages = "polish,comments,front" if has_comments else "polish,front"
        return (
            "short",
            f'Transcript ready ({text_chars} chars <= {threshold}, short flow). '
            f'Run `ln_cli.py prepare "{ws_root}" --stages {stages}`.',
        )
    return (
        "long",
        f'Transcript ready ({text_chars} chars > {threshold}, long flow). '
        f'Run `ln_cli.py prepare "{ws_root}" --stages outline` to plan the argument in your own words.',
    )


def _cmd_fetch(args: argparse.Namespace, config: AppConfig) -> int:
    adapter = resolve_source_adapter(args.ref, config, explicit_name=args.source)
    source_id = adapter.extract_source_id(args.ref)

    if args.find and not args.list_files:
        if args.download or args.download_on_miss:
            raise ConfigOrAuthError(
                "`--find` is for listing/searching files and cannot be combined with `--download` without `--list-files`.",
                code="CONFLICTING_FETCH_FLAGS",
                suggested_action=f'First run `ln_cli.py fetch "{args.ref}" --list-files --find "{args.find}"`, then fetch the chosen single file path.',
            )
        args.list_files = True

    if args.list_files:
        if "list_files" not in adapter.capabilities:
            raise ConfigOrAuthError(
                f"Source '{adapter.name}' does not support `--list-files`.",
                code="LIST_FILES_UNSUPPORTED",
                suggested_action="Use `--list-files` with a cloud/directory source such as `baidu-netdisk:/<dir>`, or omit `--list-files` to fetch the target directly.",
            )
        files = adapter.list_files(args.ref, find=args.find, refresh=args.refresh)
        list_warnings: list[str] = []
        extra_list_info: dict[str, Any] = {}
        if adapter.name == "baidu-netdisk":
            eff_depth = int(config.get("sources", "baidu_netdisk", "max_depth", default=4))
            extra_list_info = {"max_depth": eff_depth, "limit": 200}
            if len(files) >= 200:
                list_warnings.append(
                    "结果已达默认上限 200 条（可能被截断），建议缩小目录路径或使用 `--find` 关键词过滤。"
                )
        if files:
            sample_item = files[0] if isinstance(files[0], dict) else {}
            if sample_item.get("url"):
                next_action = (
                    'Confirm desired item(s) with the user, then fetch each chosen URL individually: '
                    '`ln_cli.py fetch "<item_url>" --download-on-miss`.'
                )
            else:
                next_action = (
                    f'Confirm desired file(s) with the user, then fetch each chosen file individually: '
                    f'`ln_cli.py fetch "{adapter.name}:<file_path>" --download-on-miss`.'
                )
        elif args.find:
            depth_hint = (
                f" 当前最大递归深度 `max_depth={extra_list_info['max_depth']}`，如目标在更深层目录请加 `--max-depth <N>` 或先指定更具体子目录。"
                if "max_depth" in extra_list_info
                else ""
            )
            if adapter.name == "baidu-netdisk":
                next_action = (
                    f"No files matched `--find {args.find!r}`.{depth_hint} Try a broader keyword, search from root "
                    f"(`fetch \"{adapter.name}:/\" --list-files --find \"<keyword>\"`), or pass `--refresh`."
                )
            else:
                next_action = f"No items matched `--find {args.find!r}`. Try a broader keyword or list without `--find`."
        else:
            next_action = "No items found (try `--refresh` to bypass cache or verify the source URL/path)."
        emit_cli_result(
            ok=True,
            command="fetch",
            data={
                "platform": adapter.name,
                "source_id": source_id,
                "find": args.find,
                "count": len(files),
                **extra_list_info,
                "files": files,
            },
            warnings=list_warnings,
            next_action=next_action,
        )
        return 0

    # Probe metadata BEFORE creating a workspace directory so failed fetches never leave zombie workspaces
    meta = adapter.fetch_meta(args.ref)
    resolved_source_id = meta.source_id or source_id
    ws = (
        Workspace(Path(args.workspace), log_level=str(config.get("logging", "level", default="info")))
        if args.workspace
        else Workspace.for_source(
            config.workspace_root(),
            adapter.name,
            resolved_source_id,
            log_level=str(config.get("logging", "level", default="info")),
        )
    )
    ws.ensure_layout()
    setattr(args, "_resolved_workspace", ws.root)
    adapter.logger = ws.logger
    prior = ws.read_manifest().get("identity", {})
    if prior.get("source_id") and (prior["source_id"], prior.get("platform")) != (meta.source_id, meta.platform):
        raise ConfigOrAuthError("Workspace belongs to a different source.", code="WORKSPACE_SOURCE_MISMATCH",
                                suggested_action="Use a separate --workspace or omit it for automatic source isolation.")
    state = WorkState(ws)
    if prior:
        state.refresh()
        state.save()
    prior_transcript = file_hash(ws.transcript_path)
    shownotes_text = str(meta.extra.pop("_shownotes_text", "") or "").strip()
    shownotes_path: Path | None = None
    if shownotes_text:
        shownotes_path = ws.save_shownotes(shownotes_text)
    ws.save_meta(meta)

    def _backfill_duration_from_media(paths: list[Path]) -> None:
        if not paths or meta.duration_sec is not None:
            return
        probed = probe_media_duration(paths[0])
        if probed is not None:
            meta.duration_sec = probed
            ws.save_meta(meta)
            ws.logger.info("meta", f"Backfilled duration_sec={probed} via ffprobe", media=str(paths[0]))

    media_paths: list[Path] = []
    if args.download or adapter.name == "local":
        try:
            media_paths = adapter.download_media(
                args.ref,
                ws.root / "media",
                quality=args.quality,
                file_selection=args.files,
                dry_run=args.dry_run,
            )
            if media_paths:
                ws.record_stage("download", "done", artifact_path=media_paths[0], artifact_key="media")
                _backfill_duration_from_media(media_paths)
        except LearningNotesError as exc:
            if adapter.name != "local":
                raise
            ws.logger.info("download", f"Local path is not a media file: {exc}")

    expected_lang = args.lang or str(config.get("asr", "language", default="zh"))
    chain = SubtitleChain(config, logger=ws.logger)
    ctx = SubtitleContext(
        ref=args.ref,
        adapter=adapter,
        meta=meta,
        out_dir=ws.root / "subtitles",
        expected_lang=expected_lang,
        media_paths=media_paths,
    )
    sub_outcome = chain.acquire(ctx)
    if sub_outcome.doc is not None:
        ws.save_transcript(sub_outcome.doc, stage="subtitle")

    comments_count = 0
    if args.comments and "comments" in adapter.capabilities:
        comments = adapter.fetch_comments(args.ref, limit=args.comments_limit)
        ws.save_comments(comments)
        comments_count = len(comments)

    if sub_outcome.needs_asr and not media_paths and args.download_on_miss and not args.dry_run:
        media_paths = adapter.download_media(
            args.ref, ws.root / "media", quality=args.quality, file_selection=args.files
        )
        if media_paths:
            ws.record_stage("download", "done", artifact_path=media_paths[0], artifact_key="media")
            _backfill_duration_from_media(media_paths)
            local_providers = [p for p in chain.provider_names if p in ("sidecar", "embedded")]
            if local_providers:
                post_chain = SubtitleChain(config, provider_names=local_providers, logger=ws.logger)
                post_ctx = SubtitleContext(
                    ref=args.ref,
                    adapter=adapter,
                    meta=meta,
                    out_dir=ws.root / "subtitles",
                    expected_lang=expected_lang,
                    media_paths=media_paths,
                )
                post_outcome = post_chain.acquire(post_ctx)
                merged_attempts = list(sub_outcome.attempts) + [
                    {**att, "after_download": True} for att in post_outcome.attempts
                ]
                prev_aux = sub_outcome.aux_en_sub_path
                sub_outcome = post_outcome
                sub_outcome.attempts = merged_attempts
                if sub_outcome.aux_en_sub_path is None and prev_aux is not None:
                    sub_outcome.aux_en_sub_path = prev_aux
                if sub_outcome.doc is not None:
                    ws.save_transcript(sub_outcome.doc, stage="subtitle")

    if (not args.comments or "comments" not in adapter.capabilities) and ws.comments_path.is_file() and (
        sub_outcome.needs_asr or prior_transcript != file_hash(ws.transcript_path)
    ):
        ws.save_comments([])
    ws.set_config_field("needs_asr", sub_outcome.needs_asr)
    state.refresh()
    state.save()
    fetch_warnings = list(sub_outcome.gate.warnings) if sub_outcome.gate else []
    if len(media_paths) > 1:
        fetch_warnings.append(
            f"本次在同一工作区下载了 {len(media_paths)} 个媒体文件，下游默认仅处理首个文件（{media_paths[0].name}）；"
            "多集课程建议按单文件路径分别执行 `fetch` 获得独立工作区，或在 `transcribe` 时显式指定 `--media <path>`。"
        )

    text_chars: int | None = None
    recommended_flow: str | None = None
    if sub_outcome.needs_asr:
        next_action = f'Run `ln_cli.py transcribe "{ws.root}"` (subtitle missing or failed language gate).'
    elif sub_outcome.doc is not None:
        text_chars = sum(len(s.text.strip()) for s in sub_outcome.doc.segments)
        recommended_flow, next_action = _flow_recommendation(
            text_chars, config, ws.root, has_comments=comments_count > 0
        )
    else:
        next_action = f'Run `ln_cli.py prepare "{ws.root}" --stages outline`.'

    emit_cli_result(
        ok=True,
        command="fetch",
        data={
            "workspace": str(ws.root),
            "platform": adapter.name,
            "source_id": resolved_source_id,
            "title": meta.title,
            "author": meta.author,
            "duration_sec": meta.duration_sec,
            "publish_date": meta.publish_date,
            "series": meta.series,
            "subtitle_acquired": sub_outcome.doc is not None,
            "subtitle_provider": sub_outcome.provider,
            "subtitle_gate": sub_outcome.gate.to_dict() if sub_outcome.gate else None,
            "text_chars": text_chars,
            "recommended_flow": recommended_flow,
            "aux_en_sub_path": str(sub_outcome.aux_en_sub_path) if sub_outcome.aux_en_sub_path else None,
            **({"shownotes_path": str(shownotes_path)} if shownotes_path else {}),
            "needs_asr": sub_outcome.needs_asr,
            "media_files": [str(p) for p in media_paths],
            "comments_count": comments_count,
            "subtitle_attempts": sub_outcome.attempts,
        },
        warnings=fetch_warnings,
        next_action=next_action,
    )
    return 0


def _cmd_transcribe(args: argparse.Namespace, config: AppConfig) -> int:
    ws = _resolve_workspace(args.workspace, config)
    media_path = Path(args.media).expanduser().resolve() if args.media else None
    if media_path is None:
        m = ws.read_manifest()
        recorded = (m.get("artifacts") or {}).get("media")
        if recorded and Path(recorded).exists():
            media_path = Path(recorded)
        else:
            candidates = sorted(
                p
                for p in (ws.root / "media").rglob("*")
                if p.is_file() and p.suffix.lower() in {".mp4", ".mkv", ".webm", ".m4a", ".mp3", ".aac", ".wav", ".flac", ".ogg", ".opus"}
            )
            if candidates:
                media_path = candidates[0]
    if media_path is None or not media_path.exists():
        raise ConfigOrAuthError(
            f"No media file found for workspace {ws.root}.",
            code="MEDIA_NOT_FOUND",
            suggested_action="Pass `--media <path>` or run `fetch --download` first.",
        )

    out_dir = ws.root / "subtitles" / "asr"
    opts = TranscribeOptions.from_config(config, out_dir)
    opts.model = args.model or opts.model
    opts.language = args.lang or opts.language
    opts.device = args.device or opts.device
    if args.batch_size is not None:
        opts.batch_size = args.batch_size
    doc, used_engine, attempts = transcribe_with_fallback(
        media_path,
        out_dir,
        config,
        engine_name=args.engine,
        options=opts,
        logger=ws.logger,
    )
    update = doc.track_meta.get("update_available")
    warnings = list(doc.track_meta.get("asr_kit_warnings") or [])
    fallback = doc.track_meta.get("fallback_reason")
    if fallback and fallback not in warnings:
        warnings.append(str(fallback))
    warnings.extend(_asr_update_warnings(update))
    meta = ws.load_meta()
    gate_cfg = config.get("subtitles", "language_gate", default={}) or {}
    min_coverage = float(gate_cfg.get("min_coverage_ratio", 0.70))
    gate = evaluate_transcript_language(
        doc,
        expected=opts.language or "zh",
        expected_duration_sec=meta.duration_sec if meta else None,
        path=str(ws.transcript_path),
        min_letters=int(gate_cfg.get("min_letters", 50)),
        zh_pass=float(gate_cfg.get("zh_pass", 0.55)),
        zh_fail=float(gate_cfg.get("zh_fail", 0.25)),
        min_coverage_ratio=min_coverage,
    )
    if (not doc.full_text or gate.verdict == "mismatch"
            or (gate.coverage_ratio is not None and gate.coverage_ratio < min_coverage)):
        # Keep a candidate for diagnosis without replacing a previously verified transcript.
        candidate = out_dir / "transcript.review.json"
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text(json.dumps(doc.to_dict(), ensure_ascii=False), encoding="utf-8")
        gate.path = str(candidate)
        ws.record_stage("asr", "failed", details={"candidate": str(candidate), "verdict": gate.verdict})
        raise GateFailedError(
            "ASR result is empty, mismatched or too short for the recording.",
            code="ASR_TRANSCRIPT_REVIEW",
            suggested_action="Check the input, --lang and --engine before retrying transcribe.",
            details={
                "language_gate": gate.to_dict(), "candidate": str(candidate), "attempts": attempts,
                **({"asr_update_available": update} if update else {}),
                **({"warnings": warnings} if warnings else {}),
            },
        )
    if gate.verdict == "uncertain":
        gate.warnings.append("Mixed or short transcript. Verify the language before writing.")
    state = WorkState(ws)
    state.refresh()
    ws.save_transcript(doc, stage="asr")
    ws.set_config_field("needs_asr", False)
    state.refresh()
    state.save()
    text_chars = sum(len(s.text.strip()) for s in doc.segments)
    has_comments = ws.comments_path.exists() and ws.comments_path.stat().st_size > 2
    recommended_flow, next_action = _flow_recommendation(text_chars, config, ws.root, has_comments=has_comments)
    emit_cli_result(
        ok=True,
        command="transcribe",
        data={
            "workspace": str(ws.root),
            "engine": used_engine,
            "model": doc.track_meta.get("asr_kit_model", opts.model),
            "actual_device": doc.track_meta.get("actual_device"),
            "actual_batch_size": doc.track_meta.get("actual_batch_size"),
            "fallback_reason": fallback,
            "routing_reason": doc.track_meta.get("routing_reason"),
            **({"asr_update_available": update} if update else {}),
            "segments": len(doc.segments),
            "text_chars": text_chars,
            "recommended_flow": recommended_flow,
            "duration_sec": round(doc.total_duration_sec, 2),
            "transcript_path": str(ws.transcript_path),
            "language_gate": gate.to_dict(),
            "attempts": attempts,
        },
        warnings=[*gate.warnings, *warnings],
        next_action=next_action,
    )
    return 0


def _cmd_chunk(args: argparse.Namespace, config: AppConfig) -> int:
    ws = _resolve_workspace(args.workspace, config)
    doc = ws.load_transcript()
    if doc is None:
        raise ConfigOrAuthError(
            f"No canonical transcript found in {ws.root}.",
            code="NO_TRANSCRIPT",
            suggested_action=f'Run `ln_cli.py fetch` (and `ln_cli.py transcribe "{ws.root}"` if `needs_asr: true`) first.',
        )
    chunks, details = prepare_chunks(
        ws, doc,
        max_chars=args.max_chars if args.max_chars is not None else config.chunk_max_chars(),
        min_tail_chars=(args.min_tail_chars if args.min_tail_chars is not None
                        else int(config.get("content", "min_tail_chars", default=200))),
        outline_path=Path(args.outline_json).expanduser() if args.outline_json else None,
        no_outline=args.no_outline,
        overrides={k: getattr(args, k) for k in ("max_chars", "min_tail_chars") if getattr(args, k) is not None},
    )
    emit_cli_result(
        ok=True,
        command="chunk",
        data={
            "workspace": str(ws.root),
            "chunks_dir": str(ws.root / "work" / "chunks"),
            "chunk_count": len(chunks),
            "outline_used": details["outline_used"],
            "outline_source": details["outline_source"],
            "chunks": chunks,
        },
        warnings=details["warnings"],
        next_action=("Review flagged segments in context. " if details["warnings"] else "")
        + f'Run `ln_cli.py prepare "{ws.root}" --stages polish --pending --limit {config.get("content", "batch_size", default=3)}`.',
    )
    return 0


def _cmd_prepare(args: argparse.Namespace, config: AppConfig) -> int:
    ws = _resolve_workspace(args.workspace, config)
    manifest = ws.read_manifest()
    eff_glossary_refs = (manifest.get("glossary") or []) if args.glossary is None else args.glossary
    eff_profile = args.profile or manifest.get("profile")
    glossary = load_glossaries(eff_glossary_refs, config)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    state = WorkState(ws)
    state.require_ready()
    if (args.pending or args.limit is not None) and "polish" not in stages:
        raise ConfigOrAuthError("Batch options require polish.", code="INVALID_BATCH",
                                suggested_action="Use prepare --stages polish --pending --limit 3.")
    if args.limit is not None and args.limit <= 0:
        raise ConfigOrAuthError("--limit must be positive.", code="INVALID_BATCH",
                                suggested_action="Use a positive integer for --limit.")
    if args.heading_plan and "headings" not in stages:
        raise ConfigOrAuthError("--heading-plan requires headings.", code="INVALID_STAGE_OPTION",
                                suggested_action="Use prepare --stages headings --heading-plan.")
    pending = args.pending or args.limit is not None
    limit = args.limit or (int(config.get("content", "batch_size", default=3)) if pending else None)
    if limit is not None and limit <= 0:
        raise ConfigOrAuthError("Invalid batch size.", code="INVALID_BATCH", suggested_action="Use --limit 3.")
    mixins = [m.strip() for m in (args.mixins or "").split(",") if m.strip()]
    if "polish" in stages and args.mixins is None:
        mixins = state.options.get("mixins", [])

    builder = PromptPacketBuilder(
        config,
        ws,
        profile_name=eff_profile,
        mixins=mixins,
        glossary=glossary,
        focus=manifest.get("focus", []) if args.focus is None else args.focus,
        related_dir=args.related_dir,
        state=state, pending=pending, limit=limit, heading_plan=args.heading_plan,
    )
    state.options["glossary_paths"] = glossary.source_paths
    state.refresh(settings={"profile": builder.profile_name, "glossary": eff_glossary_refs, "focus": builder.focus})
    if "polish" in stages:
        if state.options.get("mixins", mixins) != mixins:
            state.plan = None
            state.invalidate(*(f"polished/polished-{i:02d}.md" for i in state.indices),
                             "headings.json", "body.md", "back.md", "draft")
        state.options.update(limit=limit, mixins=mixins)
    plans = builder.prepare_stages(
        stages,
        inline_text=args.inline,
        allow_missing_outline=args.allow_no_outline,
    )
    # Persist resolved profile/glossary ONLY after validation & packet preparation succeed
    ws.set_config_field("profile", builder.profile_name)
    if args.glossary is not None:
        ws.set_config_field("glossary", args.glossary)
    if args.focus is not None:
        ws.set_config_field("focus", builder.focus)
    polish = next((p for p in plans if p.stage == "polish"), None)
    if "front" in stages:
        state.options["front_glossary"] = eff_glossary_refs
    if polish:
        state.options["needs_headings"] = polish.needs_headings
    if "headings" in stages and not args.heading_plan:
        state.plan = None
    state.save()
    all_warnings = [w for p in plans for w in p.warnings]
    ws.record_stage(
        "prepare",
        "done",
        details={
            "profile": builder.profile_name,
            "stages": stages,
            "mixins": mixins,
            "focus": builder.focus,
            "related_dir": str(builder.related_dir) if builder.related_dir else None,
        },
    )

    work = ws.root / "work"
    remaining = []
    if "front" not in stages and not state.valid(work / "front.md"):
        remaining.append("front")
    if "comments" not in stages and ws.load_comments() and not state.valid(work / "selected_comments.json"):
        remaining.append("comments")
    if polish and polish.shared_prompt_path:
        instruction = (
            "Use only this response's data.stages[]: read shared_prompt_path once for this round "
            "(reuse across consecutive blocks unless shared_prompt_rev changes or a new session starts), "
            "then read each packet's prompt_path and write target_path. "
        )
    else:
        instruction = "Use only this response's data.stages[].packets[]: read prompt_path and write target_path. "
    if "polish" in stages and not any(p.needs_headings for p in plans):
        instruction += "Single-block body: work/polished/polished-01.md. "
    if any(isinstance(w, dict) and w["code"] == "INCOMPLETE_POLISHED_CHUNKS" for w in all_warnings):
        next_action = "Review the missing files in warnings, then refresh the headings packet before merging."
    elif "outline" in stages and "polish" not in stages:
        next_action = instruction + f'After work/outline.md, run ln_cli.py chunk "{ws.root}".'
    elif pending and polish and not polish.packets and len(plans) == 1:
        _, next_action = _resume(ws, config)
    elif polish and polish.progress and polish.progress["has_more"]:
        next_action = instruction + f'After this batch, run ln_cli.py prepare "{ws.root}" --stages polish --pending --limit {limit}.'
    elif args.heading_plan:
        next_action = instruction + f'After writing the plan, run ln_cli.py merge "{ws.root}".'
    elif any(p.needs_headings for p in plans):
        remaining.insert(0, "headings")
        next_action = instruction + f'After all blocks, run ln_cli.py prepare "{ws.root}" --stages {",".join(remaining)} --heading-plan.'
    elif "back" in stages:
        next_action = instruction + f'After all requested files, run ln_cli.py assemble "{ws.root}".'
    elif "polish" not in stages and "headings" not in stages:
        _, follow_action = _resume(ws, config, assume_ready=set(stages))
        next_action = instruction + f"After writing the requested files, {follow_action}."
    else:
        following = ",".join(remaining) or "back"
        next_action = instruction + f'After the body and requested files, run ln_cli.py prepare "{ws.root}" --stages {following}.'

    emit_cli_result(
        ok=True,
        command="prepare",
        data={
            "workspace": str(ws.root),
            "profile": builder.profile_name,
            "mixins": mixins,
            "glossary_loaded": glossary.source_paths,
            "focus": builder.focus,
            "stages": [p.to_dict() for p in plans],
            **({"progress": polish.progress} if polish else {}),
        },
        warnings=all_warnings,
        next_action=next_action,
    )
    return 0


def _cmd_merge(args: argparse.Namespace, config: AppConfig) -> int:
    from ln_core.content.merge import merge_plan
    ws = _resolve_workspace(args.workspace, config)
    result = merge_plan(ws)
    _, action = _resume(ws, config)
    emit_cli_result(ok=True, command="merge", data=result, next_action=action)
    return 0


def _cmd_assemble(args: argparse.Namespace, config: AppConfig) -> int:
    ws = _resolve_workspace(args.workspace, config)
    m = ws.read_manifest()
    profile_name = args.profile or m.get("profile") or str(config.get("content", "default_profile", default="full-polish"))
    bundle = PromptComposer(config).load_profile(profile_name)
    schema = bundle.schema or {}
    body_heading = str(schema.get("body_heading", "## 视频内容整理"))
    body_heading_aliases = [str(a) for a in (schema.get("body_heading_aliases") or []) if a]
    body_uses_h2 = bool(schema.get("body_uses_h2", False))
    max_comments = int(config.get("content", "comments_max_items", default=20))
    state = WorkState(ws)
    state.require_ready()
    state.refresh()
    state.save()
    work = state.work
    selection = work / "selected_comments.json"
    comments = ws.load_comments()
    use_selection = bool(comments) or not state.stale(selection)
    # A previous long-form body may remain on disk after switching to a short source.
    short = len(state.indices) == 1 and not state.options.get("needs_headings") and state.valid(state.block(1))
    use_body = not (short and state.stale(work / "body.md"))
    if state.needs_merge():
        raise GateFailedError("Heading plan has not been applied.", code="MERGE_REQUIRED",
                              suggested_action=f'Run ln_cli.py merge "{ws.root}".')
    if use_selection and selection.exists():
        read_selection(selection, {c.rpid for c in comments})
        state.check(selection)
    state.check(work / "front.md", work / "back.md", *(state.block(i) for i in state.indices))
    if use_body:
        state.check(work / "body.md")
    if state.indices and not state.valid(work / "body.md") and state.progress()["pending"]:
        raise GateFailedError("Not all polished files are ready.", code="INCOMPLETE_POLISHED_CHUNKS",
                              suggested_action=f'Run ln_cli.py prepare "{ws.root}" --stages polish --pending.')
    info = assemble_workspace_draft(
        ws,
        body_heading=body_heading,
        body_heading_aliases=body_heading_aliases,
        body_uses_h2=body_uses_h2,
        max_comments=max_comments,
        output_path=Path(args.output).resolve() if args.output else None,
        use_body_file=use_body, use_selection=use_selection,
    )
    asm_warnings = list(info.pop("warnings", []))
    if state.options.get("back_review") and (work / "back.md").is_file():
        asm_warnings.append(
            "work/back.md 是在正文或选评修改前生成的；如本次改动涉及核心论点、核验结论或评论立场，请复核或重生成 work/back.md。"
        )
    if not args.output:
        state.clear_stale("draft")
        state.options.pop("legacy_review", None)
        state.save()
    emit_cli_result(
        ok=True,
        command="assemble",
        data={"workspace": str(ws.root), "profile": profile_name, **info},
        warnings=asm_warnings,
        next_action=f'Run `ln_cli.py audit "{ws.root}" --coverage` and review any flagged source passages.',
    )
    return 0


def _cmd_audit(args: argparse.Namespace, config: AppConfig) -> int:
    if args.offset < 0 or args.limit <= 0:
        raise ConfigOrAuthError("Invalid audit page.", code="INVALID_AUDIT_PAGE",
                                suggested_action="Use --offset 0 --limit 8 or --full.")
    target_arg = Path(args.target).expanduser()
    ws: Workspace | None = None
    if target_arg.exists():
        if target_arg.is_dir():
            if not (target_arg / "manifest.json").exists():
                raise ConfigOrAuthError(
                    f"Directory is not a learning-notes workspace (missing manifest.json): {target_arg}",
                    code="INVALID_WORKSPACE",
                    suggested_action='Pass a workspace path/ID from `ln_cli.py status`, or a standalone `.md` file path.',
                )
            ws = Workspace(target_arg)
        else:
            note_path = target_arg.resolve()
    else:
        candidate = config.workspace_root() / args.target
        if candidate.exists() and candidate.is_dir() and (candidate / "manifest.json").exists():
            ws = Workspace(candidate)
        else:
            raise ConfigOrAuthError(
                f"Audit target not found: {args.target}",
                code="AUDIT_TARGET_NOT_FOUND",
                suggested_action='Run `ln_cli.py status` to list existing workspaces, or pass a valid Markdown file path.',
            )

    if ws is not None:
        note_path = ws.draft_path
        if not note_path.exists():
            raise GateFailedError(
                f"Draft not found in workspace: {note_path}",
                code="MISSING_DRAFT",
                suggested_action=f'Run `ln_cli.py assemble "{ws.root}"` first to generate `output/draft.md`.',
            )
        state = WorkState(ws)
        state.require_ready()
        state.check_draft_fresh()
        manifest = ws.read_manifest()
        profile_name = args.profile or manifest.get("profile")
        glossary_refs = args.glossary or manifest.get("glossary") or []
    else:
        profile_name = args.profile
        glossary_refs = args.glossary or []

    glossary = load_glossaries(glossary_refs, config)
    files = polished_files_for_work(ws.root / "work") if args.coverage and ws is not None else None
    report = audit_markdown_note(note_path, config, profile_name=profile_name, glossary=glossary, polished_paths=files)

    coverage_report = None
    if args.coverage and ws is not None:
        coverage_report = audit_chunk_coverage(
            ws.root / "work" / "chunks",
            ws.root / "work" / "polished",
            transcript=ws.load_transcript(),
            glossary=glossary,
        )
        # An uncovered outline hint is distinct from missing source material.
        chunk_details = manifest.get("stages", {}).get("chunk", {}).get("details", {})
        coverage_report["warnings"] = [
            *chunk_details.get("warnings", []), *coverage_report.get("warnings", [])
        ]

    cov_warnings = list(coverage_report["warnings"]) if coverage_report else []
    note_warnings = [{**w.to_dict(), "source": "note_audit"} for w in report.warnings]
    all_warnings = [*cov_warnings, *note_warnings]
    cov_needs_review = bool(cov_warnings or (coverage_report and coverage_report["total_manual_review"]))
    note_needs_review = bool(note_warnings)

    passed = report.passed and (coverage_report["passed"] if coverage_report is not None else True)
    if ws is not None:
        audit_path = ws.root / "output" / "audit_report.json"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(
            json.dumps({"note_audit": report.to_dict(), "coverage_audit": coverage_report, "warnings": all_warnings}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        ws.record_stage("audit", "done" if passed else "failed", artifact_path=audit_path)

    next_action = None
    if not passed:
        next_action = ("Fix the affected slot, then re-run assemble and audit --coverage."
                       if ws else "Fix the note and re-run audit.")
    elif cov_needs_review and note_needs_review:
        next_action = "Review coverage warnings, unmatched source lines, and note_audit warnings before delivery."
    elif cov_needs_review:
        next_action = "Review coverage warnings and unmatched source lines against the original before delivery."
    elif note_needs_review:
        next_action = (
            "Review note_audit warnings against the material; if acceptable, check the draft and proceed."
            if ws
            else "Review note_audit warnings against the material."
        )
    elif ws:
        next_action = f'Check the draft. If publishing was requested, preview with ln_cli.py publish "{ws.root}" --dry-run and the target.'
    if coverage_report and not args.full:
        coverage_report = coverage_page(coverage_report, args.offset, args.limit)
        offset = coverage_report["page"]["next_offset"]
        if offset is not None:
            next_action = (next_action or "") + f' Next page: ln_cli.py audit "{ws.root}" --coverage --offset {offset} --limit {args.limit}.'
    emit_cli_result(
        ok=passed,
        command="audit",
        data={
            "note_audit": report.to_dict(),
            "coverage_audit": coverage_report,
            "report_path": str(audit_path) if ws else None,
        },
        warnings=all_warnings or None,
        next_action=next_action,
    )
    return 0 if passed else 1


def _cmd_publish(args: argparse.Namespace, config: AppConfig) -> int:
    ws = _resolve_workspace(args.workspace, config)
    state = WorkState(ws)
    state.require_ready()
    state.refresh()
    state.check(ws.draft_path)
    if args.vault and args.output_dir:
        raise ConfigOrAuthError(
            "`--vault` and `--output-dir` cannot be passed together.",
            code="CONFLICTING_PUBLISH_FLAGS",
            suggested_action="Use `--vault` for `obsidian-git` OR `--output-dir` for `local-md`.",
        )

    sink_name = args.sink
    if not sink_name:
        if args.output_dir:
            sink_name = "local-md"
        elif args.vault:
            sink_name = "obsidian-git"

    sink = create_sink(config, sink_name=sink_name, logger=ws.logger)
    plan_kwargs: dict[str, Any] = {
        "target_override": args.target,
        "title_override": args.title,
        "author_override": args.author,
    }
    if isinstance(sink, ObsidianGitSink):
        plan_kwargs["vault_override"] = args.vault
    elif isinstance(sink, LocalMarkdownSink):
        plan_kwargs["output_dir_override"] = args.output_dir
    plan = sink.plan_publish(ws, **plan_kwargs)

    if not args.yes or args.dry_run:
        replay_flags: list[str] = []
        if args.sink:
            replay_flags.append(f"--sink {args.sink}")
        if args.vault:
            replay_flags.append(f'--vault "{args.vault}"')
        if args.output_dir:
            replay_flags.append(f'--output-dir "{args.output_dir}"')
        if args.target:
            replay_flags.append(f'--target "{args.target}"')
        if args.title:
            replay_flags.append(f'--title "{args.title}"')
        if args.author:
            replay_flags.append(f'--author "{args.author}"')
        if args.commit:
            replay_flags.append("--commit")
        if args.push:
            replay_flags.append("--push")
        flags_str = (" " + " ".join(replay_flags)) if replay_flags else ""
        emit_cli_result(
            ok=True,
            command="publish",
            data={"dry_run": True, "plan": plan.to_dict()},
            warnings=plan.warnings,
            next_action=f'Confirm target path with user, then rerun `ln_cli.py publish "{ws.root}"{flags_str} --yes`.',
        )
        return 0

    result = sink.publish(ws, plan, commit=args.commit, push=args.push)
    emit_cli_result(
        ok=result.verified,
        command="publish",
        data={"dry_run": False, "plan": plan.to_dict(), "result": result.to_dict()},
        warnings=result.warnings,
    )
    return 0 if result.verified else 1


def _batch_size(value: str) -> int | str:
    if value == "auto":
        return value
    if value.isdecimal() and int(value) > 0:
        return int(value)
    raise argparse.ArgumentTypeError("Choose auto or a positive integer.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ln_cli.py", description="learning-notes v4 layered adaptive pipeline CLI")
    parser.add_argument("--config", type=Path, default=None, help="Explicit config YAML/JSON path")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Run live environment self-check (sources, ASR, sinks, GPU, lock, tools)")
    p_doc.add_argument("--no-network", action="store_true", help="Skip the OpenList health probe and online asr-kit update check")

    p_plug = sub.add_parser("plugins", help="List all registered adapters, engines, profiles, mixins, and sinks")
    p_plug.add_argument("--check", action="store_true", help="Include live availability, paths, auth sources, GPU & lock check (same as `doctor`)")
    p_plug.add_argument("--no-network", action="store_true", help="Skip network probes when used with --check")

    sub.add_parser("config", help="Show resolved layered configuration")

    p_status = sub.add_parser("status", help="Inspect workspace manifest(s) and disk artifact verification")
    p_status.add_argument("workspace", nargs="?", default=None, help="Specific workspace path or ID (omit to list all)")

    p_fetch = sub.add_parser("fetch", help="Fetch metadata, subtitles (+language gate), optional comments/media")
    p_fetch.add_argument("ref", help="Video/podcast URL (Bilibili/YouTube/Xiaoyuzhou), BV id, baidu-netdisk:/path, local file path, or web URL")
    p_fetch.add_argument("--source", default=None, help="Explicit source adapter name")
    p_fetch.add_argument("--workspace", default=None, help="Explicit workspace directory")
    p_fetch.add_argument("--lang", default=None, help="Expected subtitle language (default from config)")
    p_fetch.add_argument("--quality", default=None, help="Download quality override")
    p_fetch.add_argument("--files", default=None, help="Baidu Netdisk directory file selection (e.g. '1,3' or '2-5')")
    p_fetch.add_argument("--list-files", action="store_true", help="List or search files inside a Baidu Netdisk directory (does not create a workspace)")
    p_fetch.add_argument("--find", default=None, help="Filter listed files by substring or glob wildcard (implies --list-files)")
    p_fetch.add_argument("--max-depth", type=int, default=None, help="Recursive depth limit for Baidu Netdisk --list-files (default: 4)")
    p_fetch.add_argument("--refresh", action="store_true", help="Force refresh remote directory cache (e.g. OpenList)")
    p_fetch.add_argument("--download", action="store_true", help="Download media immediately")
    p_fetch.add_argument("--download-on-miss", action="store_true", help="Auto-download media when subtitles fail gate, then backfill duration & retry local subtitles")
    p_fetch.add_argument("--comments", action="store_true", help="Also fetch audience comments when supported")
    p_fetch.add_argument("--comments-limit", type=int, default=50, help="Max number of comments to fetch when --comments is set (default: 50)")
    p_fetch.add_argument("--dry-run", action="store_true", help="Skip actual media download while fetching metadata/subtitles")

    p_tr = sub.add_parser(
        "transcribe",
        help="Transcribe media with asr-kit (writes progress to subtitles/asr/progress.json)",
    )
    p_tr.add_argument("workspace", help="Workspace path or ID")
    p_tr.add_argument("--media", default=None, help="Explicit local media file path")
    p_tr.add_argument("--engine", default=None, help="asr-kit backend (auto, faster-whisper, funasr, cloud-asr) or registered plugin")
    p_tr.add_argument("--model", default=None, help="asr-kit model (auto, model alias or repository ID)")
    p_tr.add_argument("--lang", default=None, help="Spoken language code (e.g. zh, en)")
    p_tr.add_argument("--device", default=None, help="Device override (auto/cuda/cpu)")
    p_tr.add_argument("--batch-size", type=_batch_size, default=None, help="asr-kit batch size (auto or a positive integer)")

    p_chunk = sub.add_parser("chunk", help="Slice canonical transcript into numbered work chunks")
    p_chunk.add_argument("workspace", help="Workspace path or ID")
    p_chunk.add_argument("--max-chars", type=int, default=None, help="Spoken-text char budget per chunk (default: 9600)")
    p_chunk.add_argument(
        "--min-tail-chars",
        type=int,
        default=None,
        help="Merge trailing sub-chunk shorter than this many spoken chars into previous chunk (default: 200; 0 disables)",
    )
    p_chunk.add_argument(
        "--outline-json",
        default=None,
        help="Optional outline (.json list or .md with optional ranges). Hints never filter the transcript.",
    )
    p_chunk.add_argument("--no-outline", action="store_true", help="Ignore outlines in all writing stages until chunk runs without this option")

    p_prep = sub.add_parser("prepare", help="Compose and emit stage prompt packets for the host Agent")
    p_prep.add_argument("workspace", help="Workspace path or ID")
    p_prep.add_argument(
        "--stages",
        default="outline",
        help="Comma-separated stages: outline | polish | headings | comments | front | back (default: outline)",
    )
    p_prep.add_argument("--profile", default=None, help="Content profile (full-polish/inline-raw/concise/interview)")
    p_prep.add_argument("--mixins", default=None, help="Comma-separated mixins. Later polish runs inherit the last polish selection (pass --mixins '' to clear).")
    p_prep.add_argument("--pending", action="store_true", help="Only prepare missing or stale polish blocks.")
    p_prep.add_argument("--limit", type=int, help="Maximum blocks in this pending batch (implies --pending).")
    p_prep.add_argument("--heading-plan", action="store_true", help="Write headings.json instead of rewriting body.md. Then run merge.")
    glossary_options = p_prep.add_mutually_exclusive_group()
    glossary_options.add_argument(
        "--glossary",
        action="append",
        help="Glossary name/path (repeatable; inherited by later prepare and audit calls)",
    )
    glossary_options.add_argument(
        "--clear-glossary",
        dest="glossary",
        action="store_const",
        const=[],
        help="Clear the workspace's saved glossary list",
    )
    focus_options = p_prep.add_mutually_exclusive_group()
    focus_options.add_argument(
        "--focus", action="append",
        help="Reader focus for outline, introduction and analysis (repeatable; inherited by later prepare calls)",
    )
    focus_options.add_argument("--clear-focus", dest="focus", action="store_const", const=[],
                               help="Clear the workspace's saved focus questions")
    p_prep.add_argument(
        "--related-dir",
        default=None,
        help="Optional directory of sibling notes (e.g. same author folder) to inject compact deduplication digest into `back`",
    )
    p_prep.add_argument("--inline", action="store_true", help="Also include rendered prompt text directly in JSON output")
    p_prep.add_argument(
        "--allow-no-outline",
        action="store_true",
        help="Allow running `polish` without an existing `work/outline.md` on long transcripts (falls back to char-budget chunking)",
    )

    p_merge = sub.add_parser("merge", help="Apply a validated heading plan to all polished blocks in order")
    p_merge.add_argument("workspace", help="Workspace path or ID")
    p_asm = sub.add_parser("assemble", help="Deterministically assemble workspace slots into draft.md")
    p_asm.add_argument("workspace", help="Workspace path or ID")
    p_asm.add_argument("--profile", default=None, help="Override content profile (defaults to manifest profile)")
    p_asm.add_argument("--output", default=None, help="Custom output Markdown path (default: <workspace>/output/draft.md)")

    p_aud = sub.add_parser("audit", help="Run schema-driven Markdown audit (+ optional chunk coverage)")
    p_aud.add_argument("target", help="Workspace path, workspace ID, or standalone Markdown file")
    p_aud.add_argument("--profile", default=None, help="Override content profile (defaults to manifest profile)")
    p_aud.add_argument("--glossary", action="append", default=[], help="Glossary name/path for residual checks (repeatable)")
    p_aud.add_argument("--coverage", action="store_true", help="Compare transcript IDs, work chunks and polished text. Coverage hints are advisory.")

    p_aud.add_argument("--offset", type=int, default=0, help="Start at this unmatched line (zero-based)")
    p_aud.add_argument("--limit", type=int, default=8, help="How many unmatched lines to show (default: 8)")
    p_aud.add_argument("--full", action="store_true", help="Include all coverage items in stdout")

    p_pub = sub.add_parser("publish", help="Preview (--dry-run) or publish draft via configured StorageSink")
    p_pub.add_argument("workspace", help="Workspace path or ID")
    p_pub.add_argument("--sink", default=None, help="Sink name (obsidian-git | local-md | notion); inferred from --vault/--output-dir when omitted")
    p_pub.add_argument("--target", default=None, help="Override destination note path (absolute path auto-detects .obsidian/.git Vault root for obsidian-git) or Notion page ID")
    p_pub.add_argument("--vault", default=None, help="Explicit Obsidian Vault root directory (for obsidian-git; mutually exclusive with --output-dir)")
    p_pub.add_argument("--output-dir", default=None, help="Explicit output root directory (for local-md; mutually exclusive with --vault)")
    p_pub.add_argument("--title", default=None, help="Override note title (priority: --title > Frontmatter title > target filename > media_meta)")
    p_pub.add_argument("--author", default=None, help="Override note author (priority: --author > Frontmatter author > media_meta)")
    p_pub.add_argument("--dry-run", action="store_true", help="Preview publish plan only (default when --yes is omitted)")
    p_pub.add_argument("--yes", action="store_true", help="Confirm and execute publish")
    p_pub.add_argument("--commit", action="store_true", help="Git commit published files (obsidian-git; requires .git in Vault)")
    p_pub.add_argument("--push", action="store_true", help="Git push after commit (obsidian-git; requires --commit)")

    return parser


def _detect_workspace_hint(args: argparse.Namespace, base_config: AppConfig) -> Path | None:
    resolved = getattr(args, "_resolved_workspace", None)
    if isinstance(resolved, Path) and resolved.exists():
        return resolved
    raw = getattr(args, "workspace", None)
    if not raw and getattr(args, "command", None) == "audit":
        raw = getattr(args, "target", None)
    if not raw:
        return None
    p = Path(raw).expanduser()
    if p.exists() and p.is_dir():
        return p
    candidate = base_config.workspace_root() / raw
    if candidate.exists() and candidate.is_dir():
        return candidate
    return None


def _record_cli_error(
    ws_hint: Path | None,
    command: str,
    *,
    code: str,
    message: str,
    tb: str | None = None,
) -> str | None:
    if ws_hint is None or not (ws_hint / "manifest.json").exists():
        return None
    log_path = ws_hint / "logs" / "run.jsonl"
    try:
        ws = Workspace(ws_hint)
        fields: dict[str, Any] = {"code": code}
        if tb:
            fields["traceback"] = tb
        ws.logger.error(command, message, **fields)
    except Exception:
        return None
    return str(log_path)


def main(argv: list[str] | None = None) -> int:
    ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    cli_overrides: dict[str, Any] = {}
    bd_overrides: dict[str, Any] = {}
    if getattr(args, "refresh", False):
        bd_overrides["refresh"] = True
    if getattr(args, "max_depth", None) is not None:
        bd_overrides["max_depth"] = args.max_depth
    if bd_overrides:
        cli_overrides.setdefault("sources", {})["baidu_netdisk"] = bd_overrides

    ws_hint: Path | None = None
    token = cli_config.set(args.config.resolve() if args.config else None)
    try:
        config = load_config(
            config_file=args.config,
            cli_overrides=cli_overrides or None,
        )
        ws_hint = _detect_workspace_hint(args, config)
        if ws_hint is not None and any(
            (ws_hint / name).exists() for name in (".learning-notes.yaml", ".learning-notes.yml", ".learning-notes.json")
        ):
            config = load_config(
                config_file=args.config,
                workspace_dir=ws_hint,
                cli_overrides=cli_overrides or None,
            )
        dispatch = {
            "doctor": _cmd_doctor,
            "plugins": _cmd_plugins,
            "config": _cmd_config,
            "status": _cmd_status,
            "fetch": _cmd_fetch,
            "transcribe": _cmd_transcribe,
            "chunk": _cmd_chunk,
            "prepare": _cmd_prepare,
            "assemble": _cmd_assemble,
            "merge": _cmd_merge,
            "audit": _cmd_audit,
            "publish": _cmd_publish,
        }
        return dispatch[args.command](args, config)
    except LearningNotesError as exc:
        cmd = getattr(args, "command", "unknown")
        err_ws = getattr(args, "_resolved_workspace", None) or ws_hint
        err_dict = exc.to_dict()
        log_path = _record_cli_error(err_ws, cmd, code=exc.code, message=str(exc))
        if log_path:
            err_dict["log_path"] = log_path
        elif err_ws and (err_ws / "manifest.json").is_file():
            err_dict["log_write_failed"] = True
        fallback_action = (
            f'Inspect error details and log "{log_path}", or run `ln_cli.py doctor`.'
            if log_path
            else "Run `ln_cli.py doctor` or `<subcommand> --help` to diagnose."
        )
        review = exc.details if exc.code == "ASR_TRANSCRIPT_REVIEW" else {}
        update = review.get("asr_update_available")
        emit_cli_result(
            ok=False,
            command=cmd,
            data={"asr_update_available": update} if update else None,
            warnings=review.get("warnings"),
            error=err_dict,
            next_action=exc.suggested_action or fallback_action,
        )
        return 2
    except Exception as exc:
        cmd = getattr(args, "command", "unknown")
        err_ws = getattr(args, "_resolved_workspace", None) or ws_hint
        tb_text = traceback.format_exc()
        log_path = _record_cli_error(err_ws, cmd, code="UNEXPECTED_ERROR", message=str(exc), tb=tb_text)
        err_dict: dict[str, Any] = {
            "code": "UNEXPECTED_ERROR",
            "type": exc.__class__.__name__,
            "message": str(exc),
        }
        if log_path:
            err_dict["log_path"] = log_path
        elif err_ws and (err_ws / "manifest.json").is_file():
            err_dict["log_write_failed"] = True
        emit_cli_result(
            ok=False,
            command=cmd,
            error=err_dict,
            next_action=(
                f'Inspect traceback in "{log_path}" and run `ln_cli.py doctor` before inspecting scripts.'
                if log_path
                else "Run `ln_cli.py doctor` and retry; inspect the relevant script only if the error persists."
            ),
        )
        return 1
    finally:
        cli_config.reset(token)


if __name__ == "__main__":
    raise SystemExit(main())
