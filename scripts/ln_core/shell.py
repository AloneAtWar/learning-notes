"""Cross-platform subprocess utilities (including WSL -> Windows opencli bridge)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigOrAuthError, TransientError


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    argv: list[str]


def is_wsl() -> bool:
    if platform.system().lower() != "linux":
        return False
    release = platform.release().lower()
    if "microsoft" in release or "wsl" in release:
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8").lower()
    except OSError:
        return False


def run_cmd(
    argv: list[str],
    *,
    cwd: Path | None = None,
    timeout_sec: float = 120.0,
    env: dict[str, str] | None = None,
) -> CmdResult:
    """Run a command capturing UTF-8 output cleanly without shell redirection pitfalls."""
    merged_env = os.environ.copy()
    merged_env.setdefault("PYTHONIOENCODING", "utf-8")
    if env:
        merged_env.update(env)
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            env=merged_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ConfigOrAuthError(
            f"Executable not found: {argv[0]}",
            code="EXECUTABLE_NOT_FOUND",
            suggested_action=f"Install `{argv[0]}` or ensure it is available on PATH (run `ln_cli.py doctor` to inspect tools).",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise TransientError(
            f"Command timed out after {timeout_sec}s: {' '.join(argv[:4])}",
            code="COMMAND_TIMEOUT",
            suggested_action="Retry the command, inspect `<workspace>/logs/run.jsonl`, or check whether the external tool is stalled (`ln_cli.py doctor`).",
        ) from exc
    return CmdResult(proc.returncode, proc.stdout, proc.stderr, list(argv))


def resolve_opencli_invocation(
    args: list[str],
    *,
    prefer_windows_in_wsl: bool = True,
    windows_workdir: str | None = None,
) -> tuple[list[str], Path | None]:
    """Build an opencli argv list, automatically bridging to Windows opencli.cmd on WSL.

    Replaces the error-prone manual `cmd.exe /d /s /c "opencli.cmd ..."` prose
    instructions and avoids UNC path warnings contaminating stdout.
    """
    if prefer_windows_in_wsl and is_wsl() and shutil.which("cmd.exe"):
        probe = run_cmd(["cmd.exe", "/d", "/s", "/c", "where opencli"], timeout_sec=10)
        if probe.returncode == 0 and "opencli" in probe.stdout.lower():
            # Use a Windows-mounted workdir so cmd.exe emits no UNC warning
            cwd = Path(windows_workdir) if windows_workdir else Path("/mnt/c")
            if not cwd.exists():
                cwd = Path("/mnt/c") if Path("/mnt/c").exists() else None
            # Build safe command string for cmd.exe
            quoted = " ".join(_cmd_quote(a) for a in ["opencli.cmd", *args])
            return ["cmd.exe", "/d", "/s", "/c", quoted], cwd

    exe = shutil.which("opencli") or shutil.which("opencli.cmd")
    if exe:
        return [exe, *args], None
    raise ConfigOrAuthError(
        "opencli is not installed or not in PATH.",
        code="OPENCLI_MISSING",
        suggested_action="Install opencli globally via `npm i -g opencli`.",
    )


def _cmd_quote(arg: str) -> str:
    if not arg or any(ch in arg for ch in ' \t"&|<>^()'):
        escaped = arg.replace('"', '\\"')
        return f'"{escaped}"'
    return arg
