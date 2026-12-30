"""Runtime environment self-check (`ln_cli.py doctor` & `plugins --check`).

Provides a compact, deterministic JSON diagnostic snapshot so Agents never need
to inspect `scripts/` source code to figure out binary paths, credential
discovery, GPU/lock state, or sink readiness.
"""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path
from typing import Any

from .asr import probe_asr_kit
from .config import AppConfig, expand_path
from .content import PromptComposer, glossary_short_name
from .shell import is_wsl, run_cmd
from .sinks import SINK_REGISTRY
from .sources import SOURCE_REGISTRY
from .sources.baidu_netdisk import BaiduNetdiskAdapter, BaiduNetdiskError
from .sources.xiaoyuzhou import (
    XIAOYUZHOU_PLUGIN_INSTALL_CMD,
    XIAOYUZHOU_PLUGIN_NAME,
)
from .sources.youtube import (
    OPENCLI_INSTALL_CMD,
    YOUTUBE_PANEL_INSTALL_CMD,
    YOUTUBE_PANEL_PLUGIN_NAME,
)
from .subtitles import SUBTITLE_REGISTRY


def probe_gpu() -> dict[str, Any]:
    """Probe NVIDIA GPU availability and free VRAM via `nvidia-smi` (non-blocking, fast)."""
    smi = shutil.which("nvidia-smi")
    if not smi and os.name == "nt":
        win_default = Path("C:/Windows/System32/nvidia-smi.exe")
        if win_default.is_file():
            smi = str(win_default)
    if not smi:
        return {
            "available": False,
            "tool_path": None,
            "devices": [],
            "reason": "nvidia-smi not found in PATH",
        }
    try:
        res = run_cmd(
            [smi, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
            timeout_sec=5.0,
        )
    except Exception as exc:
        return {
            "available": False,
            "tool_path": smi,
            "devices": [],
            "reason": str(exc),
        }
    if res.returncode != 0:
        return {
            "available": False,
            "tool_path": smi,
            "devices": [],
            "reason": (res.stderr or res.stdout).strip()[:160] or f"exit {res.returncode}",
        }
    devices: list[dict[str, str]] = []
    for line in res.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            devices.append(
                {
                    "name": parts[0],
                    "memory_total": parts[1],
                    "memory_free": parts[2],
                }
            )
        elif parts and parts[0]:
            devices.append({"name": parts[0], "memory_total": "", "memory_free": ""})
    return {
        "available": bool(devices),
        "tool_path": smi,
        "devices": devices,
    }


def _probe_opencli(config: AppConfig) -> dict[str, Any]:
    prefer_win = bool(config.get("sources", "opencli", "prefer_windows_in_wsl", default=True))
    if prefer_win and is_wsl() and shutil.which("cmd.exe"):
        try:
            probe = run_cmd(["cmd.exe", "/d", "/s", "/c", "where opencli"], timeout_sec=5.0)
            if probe.returncode == 0 and "opencli" in probe.stdout.lower():
                first_line = next((ln.strip() for ln in probe.stdout.splitlines() if ln.strip()), "opencli.cmd")
                return {
                    "available": True,
                    "resolved_path": first_line,
                    "mode": "wsl_windows_bridge",
                }
        except Exception:
            pass
    exe = shutil.which("opencli") or shutil.which("opencli.cmd")
    return {
        "available": exe is not None,
        "resolved_path": exe,
        "mode": "native" if exe else None,
    }


def _resolve_opencli_home(opencli_info: dict[str, Any]) -> Path:
    """Resolve the active `.opencli` directory (accounting for WSL -> Windows bridge)."""
    if opencli_info.get("mode") == "wsl_windows_bridge" and shutil.which("cmd.exe"):
        try:
            res = run_cmd(["cmd.exe", "/d", "/s", "/c", "echo %USERPROFILE%"], timeout_sec=5.0)
            win_home = next((ln.strip() for ln in res.stdout.splitlines() if ln.strip()), "")
            if win_home and "%" not in win_home and shutil.which("wslpath"):
                wp = run_cmd(["wslpath", "-u", win_home], timeout_sec=5.0)
                wsl_home = next((ln.strip() for ln in wp.stdout.splitlines() if ln.strip()), "")
                if wsl_home:
                    return Path(wsl_home) / ".opencli"
        except Exception:
            pass
    home_str = os.environ.get("HOME") or os.environ.get("USERPROFILE") or str(Path.home())
    return Path(home_str) / ".opencli"


def _probe_opencli_plugin(plugin_name: str, opencli_info: dict[str, Any]) -> dict[str, Any]:
    """Check whether an opencli plugin directory exists (fast filesystem probe)."""
    plugin_dir = _resolve_opencli_home(opencli_info) / "plugins" / plugin_name
    installed = plugin_dir.is_dir()
    return {
        "installed": installed,
        "path": str(plugin_dir) if installed else None,
    }


def list_glossary_entries(config: AppConfig) -> list[dict[str, str]]:
    """List available glossaries with both CLI short name and filename."""
    entries: list[dict[str, str]] = []
    seen_files: set[str] = set()
    for d in config.glossary_dirs():
        for f in sorted(list(d.glob("*.yaml")) + list(d.glob("*.yml")) + list(d.glob("*.json"))):
            key = str(f.resolve())
            if key in seen_files:
                continue
            seen_files.add(key)
            entries.append({"name": glossary_short_name(f), "file": f.name})
    entries.sort(key=lambda e: (e["name"], e["file"]))
    return entries


def _probe_sources(
    config: AppConfig,
    *,
    opencli_info: dict[str, Any],
    yt_dlp_path: str | None,
    check_network: bool = True,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name in SOURCE_REGISTRY.names():
        if name == "bilibili":
            avail = bool(opencli_info["available"])
            results.append(
                {
                    "name": name,
                    "available": avail,
                    "resolved_path": opencli_info["resolved_path"],
                    "auth_source": "browser-extension (opencli)" if avail else None,
                    **({} if avail else {"issues": [f"opencli not found in PATH; install via `{OPENCLI_INSTALL_CMD}`"]}),
                }
            )
        elif name == "youtube":
            avail = bool(opencli_info["available"])
            yt_panel = (
                _probe_opencli_plugin(YOUTUBE_PANEL_PLUGIN_NAME, opencli_info)
                if avail
                else {"installed": False, "path": None}
            )
            issues: list[str] = []
            if not avail:
                issues.append(
                    f"opencli not found in PATH (required for meta & transcript); install via `{OPENCLI_INSTALL_CMD}` "
                    f"and `{YOUTUBE_PANEL_INSTALL_CMD}`"
                )
            elif not yt_panel["installed"]:
                issues.append(
                    f"Recommended opencli plugin `{YOUTUBE_PANEL_PLUGIN_NAME}` is not installed "
                    "(built-in `youtube transcript` often hits HTTP 429 or requires browser extension); "
                    f"install via `{YOUTUBE_PANEL_INSTALL_CMD}`"
                )
            if not yt_dlp_path:
                issues.append("yt-dlp not found in PATH (needed only when downloading YouTube videos for ASR)")
            results.append(
                {
                    "name": name,
                    "available": avail,
                    "resolved_path": opencli_info["resolved_path"],
                    "auth_source": "browser-extension (opencli)" if avail else None,
                    "details": {
                        "yt_dlp_available": bool(yt_dlp_path),
                        "youtube_panel_installed": bool(yt_panel["installed"]),
                    },
                    **({"issues": issues} if issues else {}),
                }
            )
        elif name == "xiaoyuzhou":
            opencli_avail = bool(opencli_info["available"])
            opencli_home = _resolve_opencli_home(opencli_info)
            xyz_plugin = (
                _probe_opencli_plugin(XIAOYUZHOU_PLUGIN_NAME, opencli_info)
                if opencli_avail
                else {"installed": False, "path": None}
            )
            user_override_dir = opencli_home / "clis" / "xiaoyuzhou"
            plugin_installed = bool(xyz_plugin["installed"]) or user_override_dir.is_dir()
            cred_file = opencli_home / "xiaoyuzhou.json"
            has_credentials = cred_file.is_file()
            issues = []
            if not opencli_avail:
                issues.append(
                    f"opencli not found in PATH; install via `{OPENCLI_INSTALL_CMD}` "
                    f"and `{XIAOYUZHOU_PLUGIN_INSTALL_CMD}`"
                )
            elif not plugin_installed and not has_credentials:
                issues.append(
                    f"Recommended opencli plugin `{XIAOYUZHOU_PLUGIN_NAME}` is not installed "
                    "(built-in `opencli xiaoyuzhou` requires local credentials); "
                    f"install via `{XIAOYUZHOU_PLUGIN_INSTALL_CMD}` "
                    "(and optionally run `opencli xiaoyuzhou login` for official AI transcripts)."
                )
            auth_source = (
                f"credentials ({cred_file})"
                if has_credentials
                else (f"public-ssr ({XIAOYUZHOU_PLUGIN_NAME} plugin)" if plugin_installed else None)
            )
            results.append(
                {
                    "name": name,
                    "available": opencli_avail and (plugin_installed or has_credentials),
                    "resolved_path": xyz_plugin["path"] or opencli_info["resolved_path"],
                    "auth_source": auth_source,
                    "details": {
                        "plugin_installed": plugin_installed,
                        "credentials_present": has_credentials,
                        "credentials_path": str(cred_file),
                    },
                    **({"issues": issues} if issues else {}),
                }
            )
        elif name == "baidu-netdisk":
            sec = config.get("sources", "baidu_netdisk", default={}) or {}
            auto_start = bool(sec.get("auto_start", True))
            max_depth = int(sec.get("max_depth", 4))
            try:
                adapter = BaiduNetdiskAdapter(config)
                client = adapter._build_client()
                ol_cfg = client.config
                health = client.check_health(timeout=1.5) if check_network else {"online": None}
                online = bool(health.get("online"))
                has_pass = bool(ol_cfg.password)
                bin_path = str(ol_cfg.openlist_bin) if ol_cfg.openlist_bin else None
                can_auto_start = bool(bin_path) and auto_start
                avail = has_pass and (online or can_auto_start if check_network else (bool(bin_path) or bool(ol_cfg.base_url)))

                issues = []
                if not has_pass:
                    issues.append(
                        "OPENLIST_PASS not found; checked ~/.openlist.env, ~/.config/learning-notes/.env, "
                        "<openlist_dir>/.env, skill/.env, cwd/.env, and process env. See references/openlist-setup.md."
                    )
                if check_network and not online and not can_auto_start:
                    issues.append(
                        "OpenList service is offline and openlist binary was not found (or auto_start=false). "
                        "See references/openlist-setup.md."
                    )

                auth_source = "; ".join(ol_cfg.env_sources) if ol_cfg.env_sources else None
                results.append(
                    {
                        "name": name,
                        "available": avail,
                        "resolved_path": bin_path,
                        "auth_source": auth_source,
                        "details": {
                            "base_url": ol_cfg.base_url,
                            "user": ol_cfg.user,
                            "has_password": has_pass,
                            "mount_prefix": ol_cfg.mount_prefix,
                            "service_online": health.get("online"),
                            "auto_start": auto_start,
                            "default_max_depth": max_depth,
                            "default_list_limit": 200,
                        },
                        **({"issues": issues} if issues else {}),
                    }
                )
            except BaiduNetdiskError as exc:
                results.append(
                    {
                        "name": name,
                        "available": False,
                        "resolved_path": None,
                        "auth_source": None,
                        "issues": [exc.message],
                    }
                )
        else:
            results.append(
                {
                    "name": name,
                    "available": True,
                    "resolved_path": None,
                    "auth_source": None,
                }
            )
    return results


def _probe_subtitle_providers(
    *,
    ffmpeg_path: str | None,
    ffprobe_path: str | None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name in SUBTITLE_REGISTRY.names():
        if name == "embedded":
            avail = bool(ffmpeg_path and ffprobe_path)
            results.append(
                {
                    "name": name,
                    "available": avail,
                    "resolved_path": ffprobe_path,
                    "auth_source": None,
                    **({} if avail else {"issues": ["ffmpeg and ffprobe are both required for embedded subtitle extraction"]}),
                }
            )
        else:
            results.append(
                {
                    "name": name,
                    "available": True,
                    "resolved_path": None,
                    "auth_source": None,
                }
            )
    return results


def _asr_engines(kit: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize asr-kit backend records to the shared plugin report format."""
    if not kit.get("backends"):
        return [{
            "name": "asr-kit",
            "available": kit["available"],
            "resolved_path": kit.get("resolved_path"),
            "auth_source": None,
            "issues": kit.get("issues", []),
        }]

    results = []
    for backend in kit["backends"]:
        env_name = backend.get("api_key_env")
        results.append({
            "name": backend.get("backend") or backend.get("name"),
            "available": bool(backend.get("installed", backend.get("available"))),
            "resolved_path": backend.get("python_path") or backend.get("resolved_path"),
            "auth_source": f"env:{env_name}" if env_name and backend.get("api_key_present") else None,
            "mode": backend.get("mode"),
            "accelerator": backend.get("accelerator"),
        })
    return results


def _probe_storage_sinks(config: AppConfig, *, git_path: str | None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name in SINK_REGISTRY.names():
        if name == "obsidian-git":
            raw_vault = config.get("storage", "obsidian", "vault_path")
            env_vault = os.environ.get("LN_OBSIDIAN_VAULT")
            if raw_vault:
                vp = expand_path(raw_vault)
                exists = vp.exists() and vp.is_dir()
                auth_source = "env:LN_OBSIDIAN_VAULT" if env_vault else "config"
                issues = [] if exists else [f"Configured vault_path does not exist: {vp}"]
                results.append(
                    {
                        "name": name,
                        "available": exists,
                        "resolved_path": str(vp.resolve()) if exists else str(vp),
                        "auth_source": auth_source,
                        "details": {
                            "git_available": bool(git_path),
                            "supports_target_auto_detect": True,
                        },
                        **({"issues": issues} if issues else {}),
                    }
                )
            else:
                results.append(
                    {
                        "name": name,
                        "available": True,
                        "resolved_path": None,
                        "auth_source": "cli-explicit (--target auto-detects .obsidian/.git, or --vault)",
                        "details": {
                            "git_available": bool(git_path),
                            "supports_target_auto_detect": True,
                        },
                    }
                )
        elif name == "local-md":
            raw_out = config.get("storage", "local_md", "output_dir") or ""
            if raw_out:
                results.append(
                    {
                        "name": name,
                        "available": True,
                        "resolved_path": str(expand_path(raw_out).resolve()),
                        "auth_source": "config (override via --output-dir or --target)",
                    }
                )
            else:
                results.append(
                    {
                        "name": name,
                        "available": True,
                        "resolved_path": None,
                        "auth_source": "cli-explicit (--output-dir or absolute --target)",
                    }
                )
        elif name == "notion":
            cfg = config.get("storage", "notion", default={}) or {}
            env_name = str(cfg.get("api_key_env", "NOTION_API_KEY"))
            has_key = bool(os.environ.get(env_name))
            parent_id = str(cfg.get("parent_page_id") or "")
            results.append(
                {
                    "name": name,
                    "available": has_key,
                    "resolved_path": parent_id or None,
                    "auth_source": f"env:{env_name}" if has_key else None,
                    "details": {"api_key_env": env_name, "has_default_parent": bool(parent_id)},
                }
            )
        else:
            results.append(
                {
                    "name": name,
                    "available": True,
                    "resolved_path": None,
                    "auth_source": None,
                }
            )
    return results


def run_doctor(config: AppConfig, *, check_network: bool = True) -> dict[str, Any]:
    """Run live environment diagnostics across all layers and return a compact JSON-serializable report."""
    from . import __version__

    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    git_path = shutil.which("git")
    yt_dlp_path = shutil.which("yt-dlp")
    opencli_info = _probe_opencli(config)
    kit = probe_asr_kit(config, check_network=check_network)
    gpu_info = kit.get("hardware", {}).get("nvidia") or probe_gpu()
    kit_summary = {
        "available": kit["available"],
        "resolved_path": kit.get("resolved_path"),
        "version": kit.get("version"),
        "installed_models": kit.get("models", {}).get("installed_count"),
        "fallback_chain": kit.get("routing", {}).get("fallback_chain", []),
    }

    sources = _probe_sources(
        config,
        opencli_info=opencli_info,
        yt_dlp_path=yt_dlp_path,
        check_network=check_network,
    )
    subtitle_providers = _probe_subtitle_providers(ffmpeg_path=ffmpeg_path, ffprobe_path=ffprobe_path)
    storage_sinks = _probe_storage_sinks(config, git_path=git_path)

    # Aggregate top-level actionable issues so Agents can scan readiness in one glance
    top_issues: list[dict[str, str]] = []
    for group_name, entries in (
        ("source", sources),
        ("subtitle", subtitle_providers),
        ("asr", [{"name": "asr-kit", "issues": kit.get("issues")}]),
        ("sink", storage_sinks),
    ):
        for entry in entries:
            for msg in entry.get("issues") or []:
                top_issues.append({"component": f"{group_name}:{entry['name']}", "message": msg})

    composer = PromptComposer(config)
    raw_ws_root = config.get("workspace", "root")
    ws_root = config.workspace_root()

    return {
        "version": __version__,
        "issues": top_issues,
        "environment": {
            "os": platform.system(),
            "is_wsl": is_wsl(),
            "python_version": platform.python_version(),
            "workspace_root": str(ws_root),
            "workspace_root_mode": "auto" if (not raw_ws_root or raw_ws_root == "auto") else "explicit",
            "config_sources": config.sources,
        },
        "tools": {
            "opencli": opencli_info,
            "ffmpeg": {"available": bool(ffmpeg_path), "resolved_path": ffmpeg_path},
            "ffprobe": {"available": bool(ffprobe_path), "resolved_path": ffprobe_path},
            "git": {"available": bool(git_path), "resolved_path": git_path},
            "yt_dlp": {"available": bool(yt_dlp_path), "resolved_path": yt_dlp_path},
        },
        "gpu": gpu_info,
        "gpu_locks": kit.get("gpu_locks", {}),
        "sources": sources,
        "subtitle_providers": subtitle_providers,
        "asr_kit": kit_summary,
        "asr_engines": _asr_engines(kit),
        "asr_update_available": kit.get("update_available"),
        "storage_sinks": storage_sinks,
        "profiles": composer.list_profiles(),
        "mixins": composer.list_mixins(),
        "glossaries": list_glossary_entries(config),
    }
