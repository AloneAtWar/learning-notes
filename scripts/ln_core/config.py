"""Layered configuration loader (defaults < user < workspace < env < CLI).

Supports YAML (when PyYAML is installed) and JSON out of the box, with a
lightweight fallback so configurations always parse cleanly.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .errors import ConfigOrAuthError

SKILL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = SKILL_ROOT / "config.default.yaml"
DEFAULT_LONG_FORM_MIN_CHARS = 3200
DEFAULT_CHUNK_MAX_CHARS = 9600
USER_CONFIG_DIR = Path.home() / ".config" / "learning-notes"
USER_CONFIG_CANDIDATES = (
    USER_CONFIG_DIR / "config.yaml",
    USER_CONFIG_DIR / "config.yml",
    USER_CONFIG_DIR / "config.json",
)


def load_structured_file(path: Path) -> dict[str, Any]:
    """Load a YAML or JSON mapping file."""
    if not path.exists():
        raise ConfigOrAuthError(
            f"Config/schema file not found: {path}",
            code="CONFIG_FILE_NOT_FOUND",
            suggested_action="Verify the `--config` path exists or omit `--config` to use defaults (`ln_cli.py config`).",
        )
    text = path.read_text(encoding="utf-8-sig")
    def malformed(line: int, column: int) -> ConfigOrAuthError:
        return ConfigOrAuthError(
            f"Invalid syntax in {path} at line {line}, column {column}.",
            code="INVALID_CONFIG_FORMAT", details={"path": str(path), "line": line, "column": column},
            suggested_action=f"Correct the syntax at {path}:{line}:{column} and retry the command.",
        )

    if path.suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise malformed(exc.lineno, exc.colno) from None
    else:
        try:
            import yaml  # type: ignore
        except ModuleNotFoundError as exc:
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                raise ConfigOrAuthError(
                    f"PyYAML is required to parse {path}. Install via pip or use JSON.",
                    suggested_action="Run pip install pyyaml or provide a .json config file.",
                ) from exc
        else:
            try:
                data = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                mark = getattr(exc, "problem_mark", None)
                raise malformed(getattr(mark, "line", 0) + 1, getattr(mark, "column", 0) + 1) from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigOrAuthError(
            f"Expected mapping at root of {path}, got {type(data).__name__}",
            code="INVALID_CONFIG_FORMAT",
            suggested_action="Ensure the config/schema YAML or JSON file has a top-level mapping/object.",
        )
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def expand_path(raw: str | Path, *, relative_to: Path | None = None) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(raw)))
    p = Path(expanded)
    if not p.is_absolute() and relative_to is not None:
        return (relative_to / p).resolve()
    return p


def _apply_env_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Map well-known ``LN_*`` environment variables into the config tree."""
    mapping: list[tuple[str, tuple[str, ...]]] = [
        ("LN_WORKSPACE_ROOT", ("workspace", "root")),
        ("LN_DEFAULT_PROFILE", ("content", "default_profile")),
        ("LN_ASR_ENGINE", ("asr", "engine")),
        ("LN_ASR_MODEL", ("asr", "model")),
        ("LN_ASR_DEVICE", ("asr", "device")),
        ("LN_ASR_LANGUAGE", ("asr", "language")),
        ("LN_ASR_EXECUTABLE", ("asr", "executable")),
        ("LN_SINK_TYPE", ("storage", "default_sink")),
        ("LN_OBSIDIAN_VAULT", ("storage", "obsidian", "vault_path")),
        ("LN_OBSIDIAN_NOTES_DIR", ("storage", "obsidian", "notes_subdir")),
        ("LN_OPENLIST_URL", ("sources", "baidu_netdisk", "url")),
        ("LN_OPENLIST_USER", ("sources", "baidu_netdisk", "user")),
        ("LN_OPENLIST_MOUNT_PREFIX", ("sources", "baidu_netdisk", "mount_prefix")),
        ("LN_OPENLIST_BIN", ("sources", "baidu_netdisk", "openlist_bin")),
        ("LN_OPENLIST_ENV_FILE", ("sources", "baidu_netdisk", "env_file")),
        ("LN_LOG_LEVEL", ("logging", "level")),
    ]
    out = copy.deepcopy(cfg)
    for env_key, path_keys in mapping:
        val = os.environ.get(env_key)
        if val is None or val == "":
            continue
        cursor = out
        for key in path_keys[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[path_keys[-1]] = val
    no_check = os.environ.get("LN_ASR_NO_UPDATE_CHECK", "").strip().lower()
    if no_check:
        if no_check not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
            raise ConfigOrAuthError(
                "Invalid LN_ASR_NO_UPDATE_CHECK value.",
                code="INVALID_CONFIG_FORMAT",
                suggested_action="Set LN_ASR_NO_UPDATE_CHECK to true or false.",
            )
        out.setdefault("asr", {})["no_update_check"] = no_check in {"1", "true", "yes", "on"}
    return out


class AppConfig:
    """Resolved, immutable-friendly runtime configuration wrapper."""

    def __init__(self, data: dict[str, Any], *, sources: list[str] | None = None) -> None:
        self.data = data
        self.sources = sources or []

    def get(self, *keys: str, default: Any = None) -> Any:
        cursor: Any = self.data
        for k in keys:
            if not isinstance(cursor, dict) or k not in cursor:
                return default
            cursor = cursor[k]
        return cursor

    def chunk_max_chars(self) -> int:
        return int(self.get("content", "chunk_max_chars", default=DEFAULT_CHUNK_MAX_CHARS))

    def long_form_threshold(self) -> int:
        chunk_max = self.chunk_max_chars()
        long_min = int(self.get("content", "long_form_min_chars", default=DEFAULT_LONG_FORM_MIN_CHARS))
        return min(chunk_max, long_min)

    def workspace_root(self) -> Path:
        raw = self.get("workspace", "root")
        if raw and raw != "auto":
            return expand_path(raw)
        # On Windows, prefer persistent %LOCALAPPDATA%\Temp over volatile sandbox/session TEMP
        if os.name == "nt":
            local_app_data = os.environ.get("LOCALAPPDATA")
            if local_app_data:
                win_temp = Path(local_app_data) / "Temp"
                if win_temp.exists() and win_temp.is_dir() and os.access(win_temp, os.W_OK):
                    return win_temp / "learning-notes"
        return Path(tempfile.gettempdir()) / "learning-notes"

    def glossary_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        for raw in self.get("content", "glossary_dirs", default=[]) or []:
            p = expand_path(raw, relative_to=SKILL_ROOT)
            if p.exists():
                dirs.append(p)
        builtin = SKILL_ROOT / "glossaries"
        if builtin.exists() and builtin not in dirs:
            dirs.append(builtin)
        user_g = USER_CONFIG_DIR / "glossaries"
        if user_g.exists() and user_g not in dirs:
            dirs.append(user_g)
        return dirs

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)


def load_config(
    *,
    config_file: Path | None = None,
    workspace_dir: Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load merged config across all layers."""
    merged: dict[str, Any] = {}
    loaded_sources: list[str] = []

    if DEFAULT_CONFIG_PATH.exists():
        merged = deep_merge(merged, load_structured_file(DEFAULT_CONFIG_PATH))
        loaded_sources.append(str(DEFAULT_CONFIG_PATH))

    for candidate in USER_CONFIG_CANDIDATES:
        if candidate.exists():
            merged = deep_merge(merged, load_structured_file(candidate))
            loaded_sources.append(str(candidate))
            break

    if workspace_dir is not None:
        for name in (".learning-notes.yaml", ".learning-notes.yml", ".learning-notes.json"):
            ws_cfg = workspace_dir / name
            if ws_cfg.exists():
                merged = deep_merge(merged, load_structured_file(ws_cfg))
                loaded_sources.append(str(ws_cfg))
                break

    if config_file is not None:
        merged = deep_merge(merged, load_structured_file(config_file))
        loaded_sources.append(str(config_file))

    merged = _apply_env_overrides(merged)
    if cli_overrides:
        merged = deep_merge(merged, cli_overrides)
        loaded_sources.append("<cli>")

    return AppConfig(merged, sources=loaded_sources)
