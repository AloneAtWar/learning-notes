#!/usr/bin/env python3
"""Legacy compatibility wrapper (prefer `python scripts/ln_cli.py audit <workspace> --coverage`).

Usage:
  python3 audit-mini-polish-coverage.py <chunks_dir> <polished_dir> [start_N] [end_N] [--glossary <name>] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ln_core.config import load_config
from ln_core.content.coverage import audit_chunk_coverage
from ln_core.content.glossary import load_glossaries
from ln_core.logging_utils import ensure_utf8_stdio


def main() -> int:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser(description="微型片段润色覆盖审计（归一化探针法，支持全部时间码格式）")
    parser.add_argument("chunks_dir", type=Path)
    parser.add_argument("polished_dir", type=Path)
    parser.add_argument("start_n", nargs="?", type=int, default=1)
    parser.add_argument("end_n", nargs="?", type=int, default=999)
    parser.add_argument("--glossary", action="append", default=[])
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    config = load_config()
    glossary = load_glossaries(args.glossary, config)
    report = audit_chunk_coverage(
        args.chunks_dir,
        args.polished_dir,
        start_index=args.start_n,
        end_index=args.end_n,
        glossary=glossary,
    )

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for it in report["items"]:
            if it["error"]:
                print(f"source-{it['index']:02d}: ERROR {it['error']}")
            else:
                print(
                    f"source-{it['index']:02d}: 源 {it['source_lines']} 行, 需人工确认 {len(it['unmatched'])} 行"
                )
                for u in it["unmatched"]:
                    print(f"    行{u['line']}: {u['probe']}")
        print(
            f"\n检查片段: {report['chunks_checked']} | 0行/缺失错误: {report['zero_line_or_missing_errors']} "
            f"| 需人工确认总数: {report['total_manual_review']}"
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
