"""Dual-channel structured logging: JSONL file log + compact CLI stdout envelope."""

from __future__ import annotations

import json
import sys
import os
import re
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


cli_config: ContextVar[Path | None] = ContextVar("cli_config", default=None)


def scrub(text: str) -> str:
    """Remove credentials from diagnostics before writing to disk or stdout."""
    for key in ("OPENLIST_PASS", "OPENAI_API_KEY", "NOTION_API_KEY"):
        value = os.environ.get(key)
        if value and len(value) > 3:
            text = text.replace(value, "[redacted]")
    text = re.sub(r"(?i)(Bearer\s+)[^\s,;]+", r"\1[redacted]", text)
    return re.sub(r"""(?i)((?:api[_-]?key|access_token|password|token|secret)["']?\s*[:=]\s*["']?)[^"'\s&;,]+""",
                  r"\1[redacted]", text)


def _safe_fields(value: Any) -> Any:
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, dict):
        return {k: "[redacted]" if re.fullmatch(r"(?i)(?:api[_-]?key|access_token|password|token|secret|authorization|cookie)", str(k))
                else _safe_fields(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_safe_fields(v) for v in value]
    return value


def _configured(action: str) -> str:
    path = cli_config.get()
    if not path:
        return action
    return action.replace("ln_cli.py ", f'ln_cli.py --config "{path}" ')


def ensure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 on Windows (avoids cp936 UnicodeEncodeError)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _safe_write_line(stream: Any, text: str, *, fallback_text: str | None = None) -> None:
    """Write ``text`` + newline to ``stream``, never crashing on narrow console encodings (e.g. cp936)."""
    try:
        stream.write(text + "\n")
        stream.flush()
    except UnicodeEncodeError:
        buf = getattr(stream, "buffer", None)
        if buf is not None:
            buf.write((text + "\n").encode("utf-8", errors="replace"))
            buf.flush()
        elif fallback_text is not None:
            stream.write(fallback_text + "\n")
            stream.flush()
        else:
            enc = getattr(stream, "encoding", None) or "ascii"
            stream.write(text.encode(enc, errors="replace").decode(enc, errors="replace") + "\n")
            stream.flush()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class EventLogger:
    """Appends structured JSONL events to a workspace log file and optionally stderr."""

    LEVEL_ORDER = {"debug": 10, "info": 20, "warn": 30, "error": 40}

    def __init__(
        self,
        log_path: Path | None = None,
        *,
        level: str = "info",
        mirror_stderr: bool = False,
    ) -> None:
        self.log_path = log_path
        self.level = level.lower()
        self.mirror_stderr = mirror_stderr

    def _enabled(self, level: str) -> bool:
        return self.LEVEL_ORDER.get(level.lower(), 20) >= self.LEVEL_ORDER.get(
            self.level, 20
        )

    def emit(
        self,
        level: str,
        stage: str,
        message: str,
        **fields: Any,
    ) -> None:
        if not self._enabled(level):
            return
        record: dict[str, Any] = {
            "ts": utc_now_iso(),
            "level": level.lower(),
            "stage": stage,
            "message": message,
        }
        if fields:
            record["data"] = fields
        record = _safe_fields(record)
        line = json.dumps(record, ensure_ascii=False)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        if self.mirror_stderr:
            _safe_write_line(sys.stderr, f"[{record['level'].upper()}][{stage}] {record['message']}")

    def info(self, stage: str, message: str, **fields: Any) -> None:
        self.emit("info", stage, message, **fields)

    def warn(self, stage: str, message: str, **fields: Any) -> None:
        self.emit("warn", stage, message, **fields)

    def error(self, stage: str, message: str, **fields: Any) -> None:
        self.emit("error", stage, message, **fields)

    def debug(self, stage: str, message: str, **fields: Any) -> None:
        self.emit("debug", stage, message, **fields)


def emit_cli_result(
    *,
    ok: bool,
    command: str,
    data: dict[str, Any] | None = None,
    warnings: list[str | dict[str, Any]] | None = None,
    error: dict[str, Any] | None = None,
    next_action: str | None = None,
) -> None:
    """Print a clean, machine-readable JSON envelope to stdout."""
    payload: dict[str, Any] = {
        "ok": ok,
        "command": command,
    }
    if data is not None:
        payload["data"] = data
    if warnings:
        payload["warnings"] = warnings
    if error is not None:
        payload["error"] = _safe_fields(error)
        if error.get("suggested_action"):
            payload["error"]["suggested_action"] = _configured(payload["error"]["suggested_action"])
    if next_action:
        payload["next_action"] = _configured(scrub(next_action) if error else next_action)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    fallback = json.dumps(payload, ensure_ascii=True, indent=2)
    _safe_write_line(sys.stdout, text, fallback_text=fallback)
