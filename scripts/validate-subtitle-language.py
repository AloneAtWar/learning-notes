#!/usr/bin/env python3
"""Legacy compatibility wrapper (language gating now runs automatically inside `ln_cli.py fetch` / `transcribe`).

Usage:
  python3 validate-subtitle-language.py subtitle.srt --expected zh
  python3 validate-subtitle-language.py subtitle.json --expected en --json

Exit codes: 0=pass, 2=mismatch, 3=uncertain, 1=read/parse error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ln_core.logging_utils import ensure_utf8_stdio
from ln_core.subtitles.language_gate import evaluate_subtitle_file


def main() -> int:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser(description="核验字幕正文的实际中英文比例")
    parser.add_argument("path", type=Path)
    parser.add_argument("--expected", choices=("zh", "en"), required=True)
    parser.add_argument("--min-letters", type=int, default=50)
    parser.add_argument("--zh-pass", type=float, default=0.55)
    parser.add_argument("--zh-fail", type=float, default=0.25)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    try:
        result = evaluate_subtitle_file(
            args.path,
            expected=args.expected,
            min_letters=args.min_letters,
            zh_pass=args.zh_pass,
            zh_fail=args.zh_fail,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"{result.verdict.upper()}: expected={result.expected} detected={result.detected} "
            f"han={result.han} latin={result.latin} "
            f"han_ratio={result.han_ratio:.4f} path={result.path}"
        )
        for w in result.warnings:
            print(f"WARNING: {w}")
        if result.verdict != "pass":
            print("抽查开头/中间/结尾并核对原音轨；不要仅凭语言标签继续整理。")
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
