"""Runtime environment self-check (`ln_cli.py doctor` & `plugins --check`).

Provides a compact, deterministic JSON diagnostic snapshot so Agents never need
to inspect `scripts/` source code to figure out binary paths, credential
discovery, GPU/lock state, or sink readiness.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from .asr import ASR_REGISTRY
from .asr.engines import CloudASREngine, WhisperGpuEngine, is_pid_alive, probe_faster_whisper_cuda
from .config import AppConfig, SKILL_ROOT, USER_CONFIG_DIR, expand_path
from .content import PromptComposer, glossary_short_name
from .shell import is_wsl, run_cmd
from .sinks import SINK_REGISTRY
from .sources import SOURCE_REGISTRY
from .sources.baidu_netdisk import BaiduNetdiskAdapter, BaiduNetdiskError
from .subtitles import SUBTITLE_REGISTRY


def _is_pid_alive(pid: int) -> bool:
    """Cross-platform check whether a process with ``pid`` is still running."""
    return is_pid_alive(pid)


def probe_whisper_lock() -> dict[str, Any]:
    """Inspect `whisper-gpu.lock` across both process TEMP and Windows persistent Temp."""
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        key = str(p.resolve()).lower() if os.name == "nt" else str(p.resolve())
        if key not in seen:
            seen.add(key)
            candidates.append(p)

    _add(Path(tempfile.gettempdir()) / "whisper-gpu.lock")
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            _add(Path(local_app_data) / "Temp" / "whisper-gpu.lock")

    active_locks: list[dict[str, Any]] = []
    stale_locks: list[dict[str, Any]] = []
    for lock_path in candidates:
        if not lock_path.exists():
            continue
        pid: int | None = None
        alive = False
        try:
            raw_pid = lock_path.read_text(encoding="utf-8", errors="replace").strip()
            pid = int(raw_pid)
            alive = _is_pid_alive(pid)
        except (OSError, ValueError):
            pid = None
            alive = False
        entry = {"path": str(lock_path), "pid": pid, "alive": alive}
        if alive:
            active_locks.append(entry)
        else:
            stale_locks.append(entry)

    return {
        "locked": bool(active_locks),
        "active_locks": active_locks,
        "stale_locks": stale_locks,
        "checked_paths": [str(p) for p in candidates],
    }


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
                    **({} if avail else {"issues": ["opencli not found in PATH; install via `npm i -g opencli`"]}),
                }
            )
        elif name == "youtube":
            avail = bool(opencli_info["available"])
            issues: list[str] = []
            if not avail:
                issues.append("opencli not found in PATH (required for meta & transcript)")
            if not yt_dlp_path:
                issues.append("yt-dlp not found in PATH (needed only when downloading YouTube videos for ASR)")
            results.append(
                {
                    "name": name,
                    "available": avail,
                    "resolved_path": opencli_info["resolved_path"],
                    "auth_source": "browser-extension (opencli)" if avail else None,
                    "details": {"yt_dlp_available": bool(yt_dlp_path)},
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


def _probe_asr_engines(
    config: AppConfig,
    *,
    gpu_info: dict[str, Any],
    lock_info: dict[str, Any],
) -> list[dict[str, Any]]:
    default_model = str(config.get("asr", "model", default="large-v3-turbo-ct2"))
    results: list[dict[str, Any]] = []
    for name in ASR_REGISTRY.names():
        engine = ASR_REGISTRY.create(name, config)
        if isinstance(engine, WhisperGpuEngine):
            exe = engine._find_exe()
            avail = exe is not None
            issues: list[str] = []
            if not avail:
                issues.append("whisper-gpu executable not found in PATH")
            if lock_info.get("locked"):
                pids = [str(item.get("pid")) for item in lock_info.get("active_locks", [])]
                issues.append(f"whisper-gpu GPU lock currently held by active PID(s): {', '.join(pids)}")
            elif lock_info.get("stale_locks"):
                issues.append("stale whisper-gpu.lock detected (process exited; will be cleaned automatically on next run)")
            results.append(
                {
                    "name": name,
                    "available": avail,
                    "resolved_path": exe,
                    "auth_source": None,
                    "gpu_available": bool(gpu_info.get("available")),
                    "locked": bool(lock_info.get("locked")),
                    "details": {
                        "default_model": default_model,
                        "resolved_model": engine.resolve_model_id(default_model),
                        "device": str(config.get("asr", "device", default="auto")),
                    },
                    **({"issues": issues} if issues else {}),
                }
            )
        elif name == "faster-whisper":
            fw_probe = probe_faster_whisper_cuda()
            fw_issues = list(fw_probe.get("issues") or [])
            if lock_info.get("locked"):
                pids = [str(item.get("pid")) for item in lock_info.get("active_locks", [])]
                fw_issues.append(f"GPU lock currently held by active PID(s): {', '.join(pids)}")
            elif lock_info.get("stale_locks"):
                fw_issues.append("stale whisper-gpu.lock detected (process exited; will be cleaned automatically on next run)")
            results.append(
                {
                    "name": name,
                    "available": bool(fw_probe["installed"]),
                    "resolved_path": fw_probe["resolved_path"],
                    "auth_source": None,
                    "gpu_available": bool(gpu_info.get("available")),
                    "cuda_ready": bool(fw_probe["cuda_ready"]),
                    "locked": bool(lock_info.get("locked")),
                    "details": {
                        "default_model": default_model,
                        "resolved_model": engine.resolve_model_id(default_model),
                        "device": str(config.get("asr", "device", default="auto")),
                        "batch_size": int(config.get("asr", "batch_size", default=8)),
                        "ctranslate2_cuda_devices": fw_probe["ctranslate2_cuda_devices"],
                        "has_cublas": fw_probe["has_cublas"],
                        "has_cudnn": fw_probe["has_cudnn"],
                    },
                    **({"issues": fw_issues} if fw_issues else {}),
                }
            )
        elif name == "openai-whisper":
            exe = shutil.which("whisper")
            results.append(
                {
                    "name": name,
                    "available": exe is not None,
                    "resolved_path": exe,
                    "auth_source": None,
                }
            )
        elif isinstance(engine, CloudASREngine):
            cfg = engine._cfg()
            env_name = str(cfg.get("api_key_env", "OPENAI_API_KEY"))
            has_key = bool(os.environ.get(env_name))
            results.append(
                {
                    "name": name,
                    "available": has_key,
                    "resolved_path": str(cfg.get("base_url", "https://api.openai.com/v1")),
                    "auth_source": f"env:{env_name}" if has_key else None,
                    "details": {"api_key_env": env_name, "model": str(cfg.get("model", "whisper-1"))},
                }
            )
        else:
            results.append(
                {
                    "name": name,
                    "available": engine.is_available(),
                    "resolved_path": None,
                    "auth_source": None,
                }
            )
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
    gpu_info = probe_gpu()
    lock_info = probe_whisper_lock()

    sources = _probe_sources(
        config,
        opencli_info=opencli_info,
        yt_dlp_path=yt_dlp_path,
        check_network=check_network,
    )
    subtitle_providers = _probe_subtitle_providers(ffmpeg_path=ffmpeg_path, ffprobe_path=ffprobe_path)
    asr_engines = _probe_asr_engines(config, gpu_info=gpu_info, lock_info=lock_info)
    storage_sinks = _probe_storage_sinks(config, git_path=git_path)

    # Aggregate top-level actionable issues so Agents can scan readiness in one glance
    top_issues: list[dict[str, str]] = []
    for group_name, entries in (
        ("source", sources),
        ("subtitle", subtitle_providers),
        ("asr", asr_engines),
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
        "whisper_lock": lock_info,
        "sources": sources,
        "subtitle_providers": subtitle_providers,
        "asr_engines": asr_engines,
        "storage_sinks": storage_sinks,
        "profiles": composer.list_profiles(),
        "mixins": composer.list_mixins(),
        "glossaries": list_glossary_entries(config),
    }
