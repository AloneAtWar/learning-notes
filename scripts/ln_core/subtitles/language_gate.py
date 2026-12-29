"""Subtitle language & coverage gate (upgrades validate-subtitle-language.py).

Verifies actual text content (not just track labels) via full-text ratio plus
head/middle/tail sampling and optional video duration coverage check.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..models import TranscriptDoc
from .parsers import parse_subtitle_file

HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z]")
DIGIT_RE = re.compile(r"\d")


@dataclass
class LanguageGateResult:
    expected: str
    detected: str  # zh | en | mixed | uncertain
    verdict: str  # pass | mismatch | uncertain
    exit_code: int  # 0=pass, 2=mismatch, 3=uncertain
    han: int
    latin: int
    digits: int
    letters: int
    han_ratio: float
    latin_ratio: float
    samples: dict[str, str] = field(default_factory=dict)
    coverage_ratio: float | None = None
    warnings: list[str] = field(default_factory=list)
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _classify_text(
    text: str,
    *,
    min_letters: int = 50,
    zh_pass: float = 0.55,
    zh_fail: float = 0.25,
) -> dict[str, Any]:
    han = len(HAN_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    digits = len(DIGIT_RE.findall(text))
    letters = han + latin
    han_ratio = han / letters if letters else 0.0
    latin_ratio = latin / letters if letters else 0.0
    if letters < min_letters:
        detected = "uncertain"
    elif han_ratio >= zh_pass:
        detected = "zh"
    elif han_ratio <= zh_fail:
        detected = "en"
    else:
        detected = "mixed"
    return {
        "detected": detected,
        "han": han,
        "latin": latin,
        "digits": digits,
        "letters": letters,
        "han_ratio": round(han_ratio, 4),
        "latin_ratio": round(latin_ratio, 4),
    }


def _head_mid_tail_samples(text: str, window: int = 120) -> dict[str, str]:
    clean = re.sub(r"\s+", " ", text).strip()
    n = len(clean)
    if n <= window:
        return {"head": clean, "mid": clean, "tail": clean}
    mid_start = max(0, (n - window) // 2)
    return {
        "head": clean[:window],
        "mid": clean[mid_start : mid_start + window],
        "tail": clean[-window:],
    }


def evaluate_transcript_language(
    doc: TranscriptDoc,
    *,
    expected: str = "zh",
    expected_duration_sec: float | None = None,
    min_letters: int = 50,
    zh_pass: float = 0.55,
    zh_fail: float = 0.25,
    min_coverage_ratio: float = 0.70,
    path: str = "",
) -> LanguageGateResult:
    norm_expected = "zh" if expected.lower().startswith("zh") else "en"
    text = doc.full_text
    stats = _classify_text(text, min_letters=min_letters, zh_pass=zh_pass, zh_fail=zh_fail)
    detected = stats["detected"]
    warnings: list[str] = []

    if detected == norm_expected:
        verdict, code = "pass", 0
    elif detected in ("mixed", "uncertain"):
        verdict, code = "uncertain", 3
    else:
        verdict, code = "mismatch", 2

    coverage_ratio: float | None = None
    if expected_duration_sec and expected_duration_sec > 60 and doc.total_duration_sec > 0:
        coverage_ratio = round(doc.total_duration_sec / expected_duration_sec, 3)
        if coverage_ratio < min_coverage_ratio:
            warnings.append(
                f"Subtitle duration ({doc.total_duration_sec:.0f}s) covers only "
                f"{coverage_ratio:.0%} of video duration ({expected_duration_sec:.0f}s); "
                f"failing coverage gate (< {min_coverage_ratio:.0%})."
            )
            if verdict == "pass":
                verdict, code = "uncertain", 3

    if doc.origin == "ai_sub":
        warnings.append("Subtitle is platform AI-generated; ASR alias verification is still required.")

    return LanguageGateResult(
        expected=norm_expected,
        detected=detected,
        verdict=verdict,
        exit_code=code,
        han=stats["han"],
        latin=stats["latin"],
        digits=stats["digits"],
        letters=stats["letters"],
        han_ratio=stats["han_ratio"],
        latin_ratio=stats["latin_ratio"],
        samples=_head_mid_tail_samples(text),
        coverage_ratio=coverage_ratio,
        warnings=warnings,
        path=path,
    )


def evaluate_subtitle_file(
    path: Path,
    *,
    expected: str = "zh",
    min_letters: int = 50,
    zh_pass: float = 0.55,
    zh_fail: float = 0.25,
) -> LanguageGateResult:
    doc = parse_subtitle_file(path, language=expected)
    return evaluate_transcript_language(
        doc,
        expected=expected,
        min_letters=min_letters,
        zh_pass=zh_pass,
        zh_fail=zh_fail,
        path=str(path),
    )
