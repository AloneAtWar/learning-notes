"""Pluggable subtitle providers & priority fallback chain (Layer 2)."""

from __future__ import annotations

import json
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..errors import FallbackError
from ..logging_utils import EventLogger
from ..models import MediaMeta, TranscriptDoc
from ..registry import PluginRegistry
from ..shell import run_cmd
from ..sources.base import SourceAdapter
from .language_gate import LanguageGateResult, evaluate_transcript_language
from .parsers import parse_subtitle_file


@dataclass
class SubtitleContext:
    ref: str
    adapter: SourceAdapter
    meta: MediaMeta
    out_dir: Path
    expected_lang: str = "zh"
    media_paths: list[Path] = field(default_factory=list)


class SubtitleProvider(ABC):
    """Plugin interface for one subtitle acquisition source."""

    name: str = "base"

    def __init__(self, config: AppConfig, logger: EventLogger | None = None) -> None:
        self.config = config
        self.logger = logger

    @abstractmethod
    def acquire(self, ctx: SubtitleContext) -> tuple[TranscriptDoc, Path | None]:
        """Try to obtain a subtitle; raise ``FallbackError`` when unavailable."""


class SidecarSubtitleProvider(SubtitleProvider):
    """Finds sidecar `.srt`/`.vtt` files sitting beside local or cloud-downloaded media."""

    name = "sidecar"

    def acquire(self, ctx: SubtitleContext) -> tuple[TranscriptDoc, Path | None]:
        candidates: list[Path] = []
        for media in ctx.media_paths:
            for ext in (".srt", ".vtt", ".zh.srt", ".zh-CN.srt", ".zh-Hans.srt"):
                cand = media.with_suffix(ext)
                if cand.exists():
                    candidates.append(cand)
            # Also look for any matching stem subtitle in same folder
            for sibling in sorted(media.parent.glob(f"{media.stem}*")):
                if sibling.suffix.lower() in (".srt", ".vtt") and sibling not in candidates:
                    candidates.append(sibling)
        if not candidates:
            raise FallbackError("No sidecar subtitle files found.", code="NO_SIDECAR_SUB")
        chosen = candidates[0]
        doc = parse_subtitle_file(
            chosen, language=ctx.expected_lang, origin="human_sub", provider=self.name
        )
        if not doc.segments:
            raise FallbackError(f"Sidecar subtitle {chosen.name} is empty.", code="SUBTITLE_EMPTY")
        return doc, chosen


class PlatformSubtitleProvider(SubtitleProvider):
    """Fetches platform-hosted subtitles or source text (Bilibili, YouTube, Baidu Netdisk sidecar, Local text, Web)."""

    name = "platform"

    def acquire(self, ctx: SubtitleContext) -> tuple[TranscriptDoc, Path | None]:
        if "subtitle" not in ctx.adapter.capabilities:
            raise FallbackError(
                f"Source '{ctx.adapter.name}' does not support platform subtitles.",
                code="NO_PLATFORM_SUBTITLE",
            )
        lang_arg = "zh-CN" if ctx.expected_lang.startswith("zh") else ctx.expected_lang
        if ctx.adapter.name == "youtube" and lang_arg == "zh-CN":
            lang_arg = "zh"
        return ctx.adapter.fetch_subtitle(ctx.ref, lang=lang_arg, out_dir=ctx.out_dir)


def probe_media_duration(media_path: Path) -> float | None:
    """Probe media duration in seconds via `ffprobe` (returns None if unavailable or unreadable)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not media_path.exists():
        return None
    try:
        probe = run_cmd(
            [
                ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(media_path),
            ],
            timeout_sec=30,
        )
    except Exception:
        return None
    if probe.returncode != 0 or not probe.stdout.strip():
        return None
    try:
        info = json.loads(probe.stdout)
    except json.JSONDecodeError:
        return None

    def _to_pos_float(val: Any) -> float | None:
        if val is None or val == "" or str(val).upper() == "N/A":
            return None
        try:
            num = float(val)
            return round(num, 2) if num > 0 else None
        except (TypeError, ValueError):
            return None

    fmt_dur = _to_pos_float((info.get("format") or {}).get("duration"))
    if fmt_dur is not None:
        return fmt_dur

    stream_durs = [
        d
        for d in (_to_pos_float(s.get("duration")) for s in (info.get("streams") or []))
        if d is not None
    ]
    return max(stream_durs) if stream_durs else None


class EmbeddedStreamSubtitleProvider(SubtitleProvider):
    """Extracts soft subtitle streams embedded inside MKV/MP4 files via ffprobe + ffmpeg."""

    name = "embedded"

    def acquire(self, ctx: SubtitleContext) -> tuple[TranscriptDoc, Path | None]:
        if not ctx.media_paths:
            raise FallbackError("No local media file yet for embedded subtitle extraction.", code="NO_LOCAL_MEDIA")
        ffprobe = shutil.which("ffprobe")
        ffmpeg = shutil.which("ffmpeg")
        if not ffprobe or not ffmpeg:
            raise FallbackError("ffprobe/ffmpeg not installed; skipping embedded streams.", code="FFMPEG_MISSING")
        media = ctx.media_paths[0]
        probe = run_cmd(
            [
                ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                "-select_streams",
                "s",
                str(media),
            ],
            timeout_sec=30,
        )
        if probe.returncode != 0 or not probe.stdout.strip():
            raise FallbackError("No embedded subtitle streams detected.", code="NO_EMBEDDED_SUB")
        info = json.loads(probe.stdout)
        streams = info.get("streams") or []
        text_codecs = {"subrip", "ass", "ssa", "webvtt", "mov_text"}
        chosen_idx: int | None = None
        for idx, s in enumerate(streams):
            if str(s.get("codec_name", "")).lower() in text_codecs:
                lang = str((s.get("tags") or {}).get("language", "")).lower()
                if ctx.expected_lang.startswith("zh") and lang in ("chi", "zho", "zh", "chs", "cht"):
                    chosen_idx = idx
                    break
                if chosen_idx is None:
                    chosen_idx = idx
        if chosen_idx is None:
            raise FallbackError("No text-based embedded subtitle stream found.", code="NO_TEXT_SUB_STREAM")
        out_srt = ctx.out_dir / f"embedded-{media.stem}.srt"
        ctx.out_dir.mkdir(parents=True, exist_ok=True)
        res = run_cmd(
            [ffmpeg, "-y", "-i", str(media), "-map", f"0:s:{chosen_idx}", str(out_srt)],
            timeout_sec=120,
        )
        if res.returncode != 0 or not out_srt.exists():
            raise FallbackError("ffmpeg failed to extract embedded subtitle.", code="EMBEDDED_EXTRACT_FAILED")
        doc = parse_subtitle_file(out_srt, language=ctx.expected_lang, origin="human_sub", provider=self.name)
        if not doc.segments:
            raise FallbackError("Extracted embedded subtitle was empty.", code="SUBTITLE_EMPTY")
        return doc, out_srt


SUBTITLE_REGISTRY: PluginRegistry[SubtitleProvider] = PluginRegistry("subtitle_provider")
SUBTITLE_REGISTRY.register("sidecar", SidecarSubtitleProvider, priority=10)
SUBTITLE_REGISTRY.register("platform", PlatformSubtitleProvider, priority=20)
SUBTITLE_REGISTRY.register("embedded", EmbeddedStreamSubtitleProvider, priority=30)


@dataclass
class SubtitleChainOutcome:
    doc: TranscriptDoc | None
    gate: LanguageGateResult | None
    provider: str | None
    needs_asr: bool
    aux_en_sub_path: Path | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)


class SubtitleChain:
    """Runs subtitle providers in configured priority order with mandatory LanguageGate."""

    def __init__(
        self,
        config: AppConfig,
        *,
        provider_names: list[str] | None = None,
        logger: EventLogger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger
        self.provider_names = provider_names or list(
            config.get("subtitles", "provider_order", default=["sidecar", "platform", "embedded"])
        )

    def acquire(self, ctx: SubtitleContext) -> SubtitleChainOutcome:
        attempts: list[dict[str, Any]] = []
        aux_en_path: Path | None = None
        gate_cfg = self.config.get("subtitles", "language_gate", default={}) or {}

        for name in self.provider_names:
            if name not in SUBTITLE_REGISTRY:
                attempts.append({"provider": name, "status": "skipped", "reason": "not registered"})
                continue
            provider = SUBTITLE_REGISTRY.create(name, self.config, self.logger)
            try:
                doc, raw_path = provider.acquire(ctx)
            except FallbackError as exc:
                attempts.append({"provider": name, "status": "miss", "reason": str(exc), "code": exc.code})
                if self.logger:
                    self.logger.info("subtitle", f"Provider '{name}' missed: {exc}")
                continue

            # Web / raw text skip language mismatch fallback to ASR (no audio to transcribe)
            if doc.origin in ("web", "raw_text"):
                gate = evaluate_transcript_language(
                    doc,
                    expected=ctx.expected_lang,
                    min_letters=int(gate_cfg.get("min_letters", 50)),
                    zh_pass=float(gate_cfg.get("zh_pass", 0.55)),
                    zh_fail=float(gate_cfg.get("zh_fail", 0.25)),
                    path=str(raw_path or ""),
                )
                attempts.append({"provider": name, "status": "accepted", "gate": gate.verdict})
                return SubtitleChainOutcome(
                    doc=doc,
                    gate=gate,
                    provider=name,
                    needs_asr=False,
                    attempts=attempts,
                )

            gate = evaluate_transcript_language(
                doc,
                expected=ctx.expected_lang,
                expected_duration_sec=ctx.meta.duration_sec,
                min_letters=int(gate_cfg.get("min_letters", 50)),
                zh_pass=float(gate_cfg.get("zh_pass", 0.55)),
                zh_fail=float(gate_cfg.get("zh_fail", 0.25)),
                min_coverage_ratio=float(gate_cfg.get("min_coverage_ratio", 0.70)),
                path=str(raw_path or ""),
            )
            if gate.verdict == "pass":
                attempts.append({"provider": name, "status": "pass", "han_ratio": gate.han_ratio})
                return SubtitleChainOutcome(
                    doc=doc,
                    gate=gate,
                    provider=name,
                    needs_asr=False,
                    aux_en_sub_path=aux_en_path,
                    attempts=attempts,
                )

            # Save English subtitle as auxiliary disambiguation reference for Chinese videos
            if ctx.expected_lang.startswith("zh") and gate.detected == "en":
                ctx.out_dir.mkdir(parents=True, exist_ok=True)
                aux_en_path = ctx.out_dir / "aux_en_sub.json"
                aux_en_path.write_text(
                    json.dumps(doc.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
                )
            attempts.append(
                {
                    "provider": name,
                    "status": f"gate_{gate.verdict}",
                    "expected": gate.expected,
                    "detected": gate.detected,
                    "han_ratio": gate.han_ratio,
                }
            )
            if self.logger:
                self.logger.warn(
                    "subtitle",
                    f"Provider '{name}' failed language gate: expected={gate.expected} detected={gate.detected}",
                    han_ratio=gate.han_ratio,
                )

        return SubtitleChainOutcome(
            doc=None,
            gate=None,
            provider=None,
            needs_asr=True,
            aux_en_sub_path=aux_en_path,
            attempts=attempts,
        )
