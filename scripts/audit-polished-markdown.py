#!/usr/bin/env python3
"""Legacy compatibility wrapper (prefer `python scripts/ln_cli.py audit <workspace>`).

Usage:
  python3 audit-polished-markdown.py NOTE.md [--profile full-polish] [--glossary <name>] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ln_core.config import load_config
from ln_core.content.auditor import audit_markdown_note
from ln_core.content.glossary import load_glossaries
from ln_core.logging_utils import ensure_utf8_stdio


def main() -> int:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Schema-driven Markdown learning-note auditor")
    parser.add_argument("note", type=Path)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--glossary", action="append", default=[])
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    config = load_config()
    glossary = load_glossaries(args.glossary, config)
    report = audit_markdown_note(args.note, config, profile_name=args.profile, glossary=glossary)

    if args.as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        m = report.metrics
        print(
            f"file={report.target} profile={report.profile} zone_mode={m.get('zone_mode')}\n"
            f"H2={m.get('h2', 0)} H3={m['h3']} H4={m['h4']} H5={m['h5']} punctuation={m['punctuation']} han={m['han']} bold={m['bold']}"
        )
        for item in report.warnings:
            print(f"WARNING [{item.code}]: {item.message}")
        for item in report.errors:
            print(f"ERROR [{item.code}]: {item.message}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
