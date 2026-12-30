"""Shared OpenCLI invocation, JSON envelope parsing, and error mapping helpers."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from ..config import AppConfig
from ..errors import ConfigOrAuthError, FallbackError, TransientError
from ..logging_utils import EventLogger
from ..retry import RetryPolicy, run_with_retry
from ..shell import resolve_opencli_invocation, run_cmd


def extract_json_payload(stdout: str) -> Any:
    """Parse JSON safely from stdout, skipping any leading non-JSON banner lines."""
    text = stdout.strip()
    if not text:
        raise TransientError(
            "opencli returned empty output",
            code="OPENCLI_EMPTY",
            suggested_action="Retry the fetch or run `ln_cli.py doctor` to verify opencli and its browser bridge.",
        )
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(text):
            if ch in "[{":
                try:
                    obj, _ = decoder.raw_decode(text[idx:])
                    return obj
                except json.JSONDecodeError:
                    continue
        raise TransientError(
            f"Failed to decode JSON from opencli output: {text[:160]}",
            code="OPENCLI_BAD_JSON",
            suggested_action="Run `ln_cli.py doctor` to verify opencli version/bridge status, then retry.",
        )


def unwrap_opencli_envelope(payload: Any) -> Any:
    """Unwrap OpenCLI v2 ``{"ok": true, "data": ...}`` envelopes transparently."""
    if isinstance(payload, dict) and payload.get("ok") is True and "data" in payload:
        return payload["data"]
    return payload


def normalize_opencli_meta(payload: Any) -> dict[str, Any]:
    """Unpack a field/value table, a flat object, or a list of metadata objects."""
    raw = unwrap_opencli_envelope(payload)
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, list):
        rows = [row for row in raw if isinstance(row, dict)]
        fields = {
            str(row["field"]): row["value"]
            for row in rows
            if row.get("field") and "value" in row
        }
        if fields:
            return fields
        if rows:
            return dict(rows[0])
    return {}


def check_opencli_errors(stdout: str, stderr: str, returncode: int) -> None:
    combined = f"{stdout}\n{stderr}"
    if returncode == 69 or "BROWSER_CONNECT" in combined or "Failed to start opencli daemon" in combined:
        raise ConfigOrAuthError(
            "opencli browser bridge is not connected.",
            code="OPENCLI_BRIDGE_DISCONNECTED",
            suggested_action="Open your desktop browser with the opencli extension active and retry.",
        )
    if returncode == 77 or "AUTH_REQUIRED" in combined:
        raise ConfigOrAuthError(
            "opencli reported AUTH_REQUIRED (login needed).",
            code="OPENCLI_AUTH_REQUIRED",
            suggested_action="Sign in to the target site in your desktop browser (or via `opencli <site> login`) and retry.",
        )
    if returncode == 78 or '"code":"CONFIG"' in combined or '"code": "CONFIG"' in combined:
        raise ConfigOrAuthError(
            f"opencli reported a configuration error: {(stderr or stdout).strip()[:200]}",
            code="OPENCLI_CONFIG_ERROR",
            suggested_action="Run `ln_cli.py doctor` to inspect opencli plugin and credential readiness.",
        )
    if (
        returncode == 66
        or "EMPTY_RESULT" in combined
        or "NOT_FOUND" in combined
        or "没有发现外挂或智能字幕" in combined
        or "no data" in combined.lower()
        or "no transcript available" in combined.lower()
    ):
        raise FallbackError(
            "opencli returned EMPTY_RESULT (no data available for this endpoint).",
            code="OPENCLI_EMPTY_RESULT",
            suggested_action="Verify the URL/ID is accessible, or use `--download-on-miss` to fall back to ASR when subtitles are absent.",
        )
    if returncode != 0:
        if "412" in combined:
            raise FallbackError(
                "Bilibili anti-bot HTTP 412 triggered; do not retry same path.",
                code="BILIBILI_HTTP_412",
                suggested_action="Open Bilibili in your desktop browser to refresh the session, or pass a local media/subtitle file instead.",
            )
        raise TransientError(
            f"opencli exited with code {returncode}: {(stderr or stdout).strip()[:200]}",
            code="OPENCLI_FAILED",
            suggested_action="Run `ln_cli.py doctor` to inspect opencli and browser connection, then retry.",
        )


def parse_duration_sec(val: Any) -> float | None:
    """Accept positive seconds, a clock string, or display text such as '25m35s (1535s)'."""
    if val is None or val == "" or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) and fval > 0 else None
    s = str(val).strip()
    exact = re.search(r"\((\d+(?:\.\d+)?)s\)$", s)
    if exact:
        s = exact.group(1)
    if re.fullmatch(r"\d+(?:\.\d+)?s?", s):
        seconds = float(s.removesuffix("s"))
        return seconds if math.isfinite(seconds) and seconds > 0 else None
    m = re.match(r"^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?$", s)
    if m and any(m.groups()):
        h, mi, se = (int(x or 0) for x in m.groups())
        total = float(h * 3600 + mi * 60 + se)
        return total if total > 0 else None
    parts = s.split(":")
    if len(parts) in (2, 3) and all(p.isdigit() for p in parts):
        nums = [int(p) for p in parts]
        if len(nums) == 2:
            total = float(nums[0] * 60 + nums[1])
        else:
            total = float(nums[0] * 3600 + nums[1] * 60 + nums[2])
        return total if total > 0 else None
    return None


def run_opencli_command(
    config: AppConfig,
    args: list[str],
    *,
    timeout_sec: float = 120.0,
    logger: EventLogger | None = None,
) -> str:
    """Execute ``opencli`` with WSL -> Windows bridge and exponential retry for transient failures."""
    prefer_win = bool(config.get("sources", "opencli", "prefer_windows_in_wsl", default=True))
    win_cwd = config.get("sources", "opencli", "windows_workdir")
    retry_policy = RetryPolicy.from_dict(config.get("retry"))

    def _invoke() -> str:
        argv, cwd = resolve_opencli_invocation(
            args, prefer_windows_in_wsl=prefer_win, windows_workdir=win_cwd
        )
        res = run_cmd(argv, cwd=cwd, timeout_sec=timeout_sec)
        check_opencli_errors(res.stdout, res.stderr, res.returncode)
        return res.stdout

    return run_with_retry(
        _invoke,
        policy=retry_policy,
        operation=f"opencli {' '.join(args[:3])}",
        logger=logger,
    )
