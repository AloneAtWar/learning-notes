"""Baidu Netdisk source adapter via local OpenList (WebDAV + REST API).

Self-contained OpenList WebDAV + REST API client with pure Python standard
library and on-demand local service lifecycle management.

Capabilities:
- Pure Python 3.10+ standard library (zero external dependencies)
- On-demand OpenList lifecycle: auto-start when offline, auto-stop only if started by us
- Single-pass URL path encoding (prevents `%E7%AC%AC...` double-encoded filenames)
- Supports remote media files, remote directories (`--list-files` / `--files "1,3"`),
  remote subtitle/text files, and pre-download remote sidecar subtitle probing
"""

from __future__ import annotations

import base64
import fnmatch
import hashlib
import http.client
import json
import os
import posixpath
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from ..config import SKILL_ROOT, USER_CONFIG_DIR, expand_path
from ..errors import ConfigOrAuthError, FallbackError, TransientError
from ..models import MediaMeta, TranscriptDoc
from ..retry import RetryPolicy, run_with_retry
from ..subtitles.parsers import parse_subtitle_file
from .base import SourceAdapter

# =============================================================================
# OpenList WebDAV + REST API Client Core
# =============================================================================

OPENLIST_CLIENT_VERSION = "1.1.0"
USER_AGENT = f"learning-notes-openlist/{OPENLIST_CLIENT_VERSION}"
CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming buffer
DAV_NS = "{DAV:}"
PERCENT_SEQ_RE = re.compile(r"%[0-9A-Fa-f]{2}")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFLICT = 2
EXIT_AUTH = 3
EXIT_NOT_FOUND = 4

MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm", ".mp3", ".m4a", ".wav", ".flac"}
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".flac"}
SUBTITLE_EXTS = {".srt", ".vtt"}
SUBTITLE_OR_TEXT_EXTS = {".srt", ".vtt", ".json", ".txt", ".md"}
SCHEME_PREFIXES = ("baidu-netdisk:", "bdpan:", "baidupan:", "openlist:")


class BaiduNetdiskError(Exception):
    """Structured OpenList / WebDAV error."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "error",
        exit_code: int = EXIT_ERROR,
        http_status: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.exit_code = exit_code
        self.http_status = http_status
        self.details = details or {}


@dataclass
class OpenListConfig:
    """Resolved OpenList connection & binary configuration."""

    base_url: str
    user: str
    password: str
    mount_prefix: str
    openlist_bin: Path | None
    env_sources: list[str]


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 4:
        return "*" * len(value)
    return f"{value[:2]}{'*' * (len(value) - 4)}{value[-2:]}"


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a `.env` file into a key-value dict (from baidu-netdisk v1.1.0)."""
    data: dict[str, str] = {}
    if not path.is_file():
        return data
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key:
            data[key] = val
    return data


def discover_openlist_bin(explicit: str | None = None) -> Path | None:
    """Locate local `openlist` / `openlist.exe` binary (from baidu-netdisk v1.1.0)."""
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_file() else None

    for name in ("openlist", "openlist.exe"):
        found = shutil.which(name)
        if found:
            return Path(found)

    home = Path.home()
    candidates = [
        home / "tools" / "openlist" / "openlist.exe",
        home / "tools" / "openlist" / "openlist",
        home / "openlist" / "openlist.exe",
        home / "openlist" / "openlist",
        Path("C:/tools/openlist/openlist.exe"),
        Path("/usr/local/bin/openlist"),
        Path("/opt/openlist/openlist"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def normalize_mount_prefix(prefix: str) -> str:
    cleaned = prefix.strip().replace("\\", "/")
    cleaned = "/" + cleaned.strip("/") if cleaned.strip("/") else ""
    return cleaned


def normalize_remote_path(remote_path: str) -> str:
    """Normalize a user-provided remote path to canonical POSIX form starting with /."""
    if not remote_path or not remote_path.strip():
        return "/"
    p = remote_path.strip().replace("\\", "/")
    p = re.sub(r"/{2,}", "/", p)
    if not p.startswith("/"):
        p = "/" + p
    norm = posixpath.normpath(p)
    if not norm.startswith("/"):
        norm = "/" + norm
    return norm


def with_mount_prefix(remote_path: str, mount_prefix: str = "") -> str:
    norm = normalize_remote_path(remote_path)
    if not mount_prefix:
        return norm
    return normalize_remote_path(f"{mount_prefix}/{norm.lstrip('/')}")


def has_percent_encoding(text: str) -> bool:
    """Return True if text contains literal %XX escape sequences (e.g. %E7%AC%AC)."""
    return bool(PERCENT_SEQ_RE.search(text))


def encode_dav_path(remote_path: str, mount_prefix: str = "", *, trailing_slash: bool = False) -> str:
    """Encode a remote path into a single-encoded WebDAV URL path under /dav/."""
    full = with_mount_prefix(remote_path, mount_prefix)
    segments = [seg for seg in full.split("/") if seg]
    if not segments:
        return "/dav/"
    encoded = "/dav/" + "/".join(urllib.parse.quote(seg, safe="") for seg in segments)
    if trailing_slash and not encoded.endswith("/"):
        encoded += "/"
    return encoded


def decode_dav_href(href: str, mount_prefix: str = "") -> tuple[str, bool]:
    """Decode a WebDAV PROPFIND <D:href> once and strip /dav and mount_prefix."""
    parsed = urllib.parse.urlsplit(href)
    raw_path = parsed.path or href
    decoded_once = urllib.parse.unquote(raw_path)
    double_encoded = has_percent_encoding(decoded_once)

    if decoded_once == "/dav" or decoded_once == "/dav/":
        rel = "/"
    elif decoded_once.startswith("/dav/"):
        rel = "/" + decoded_once[len("/dav/") :]
    else:
        rel = decoded_once

    if mount_prefix:
        mp = normalize_mount_prefix(mount_prefix)
        if rel == mp or rel == mp + "/":
            rel = "/"
        elif rel.startswith(mp + "/"):
            rel = rel[len(mp) :]

    rel = normalize_remote_path(rel)
    return rel, double_encoded


def parse_propfind_xml(xml_bytes: bytes, mount_prefix: str = "") -> list[dict[str, Any]]:
    """Parse WebDAV PROPFIND multistatus XML into structured entries (from baidu-netdisk v1.1.0)."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise BaiduNetdiskError(
            f"Failed to parse WebDAV PROPFIND XML: {exc}",
            code="xml_parse_error",
        ) from exc

    entries: list[dict[str, Any]] = []
    for resp in root.findall(f".//{DAV_NS}response"):
        href_el = resp.find(f"{DAV_NS}href")
        if href_el is None or not href_el.text:
            continue
        raw_href = href_el.text.strip()
        logical_path, href_double_encoded = decode_dav_href(raw_href, mount_prefix)

        prop_el = None
        for ps in resp.findall(f"{DAV_NS}propstat"):
            status_el = ps.find(f"{DAV_NS}status")
            if status_el is not None and status_el.text and " 200 " in status_el.text:
                prop_el = ps.find(f"{DAV_NS}prop")
                break
        if prop_el is None:
            ps = resp.find(f"{DAV_NS}propstat")
            if ps is not None:
                prop_el = ps.find(f"{DAV_NS}prop")

        displayname = ""
        size: int | None = None
        last_modified = ""
        is_dir = raw_href.endswith("/")

        if prop_el is not None:
            dn_el = prop_el.find(f"{DAV_NS}displayname")
            if dn_el is not None and dn_el.text is not None:
                displayname = dn_el.text

            rt_el = prop_el.find(f"{DAV_NS}resourcetype")
            if rt_el is not None and rt_el.find(f"{DAV_NS}collection") is not None:
                is_dir = True

            len_el = prop_el.find(f"{DAV_NS}getcontentlength")
            if len_el is not None and len_el.text and len_el.text.strip().isdigit():
                size = int(len_el.text.strip())

            lm_el = prop_el.find(f"{DAV_NS}getlastmodified")
            if lm_el is not None and lm_el.text:
                last_modified = lm_el.text.strip()

        name = posixpath.basename(logical_path) if logical_path != "/" else (displayname or "/")
        double_encoded = href_double_encoded or has_percent_encoding(displayname) or has_percent_encoding(name)

        entries.append(
            {
                "name": name,
                "displayname": displayname or name,
                "path": logical_path,
                "is_dir": is_dir,
                "size": None if is_dir else size,
                "last_modified": last_modified,
                "double_encoded": double_encoded,
            }
        )
    return entries


def matches_pattern(name: str, pattern: str) -> bool:
    """Match name against glob wildcard (if *?[ present) or case-insensitive substring."""
    low_name = name.lower()
    low_pat = pattern.lower()
    if any(ch in low_pat for ch in ("*", "?", "[")):
        return fnmatch.fnmatchcase(low_name, low_pat)
    return low_pat in low_name


def human_size(size: int | None) -> str:
    if size is None:
        return "-"
    val = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{int(val)}B" if unit == "B" else f"{val:.1f}{unit}"
        val /= 1024.0
    return f"{size}B"


def resolve_openlist_config(
    *,
    env_file: str | None = None,
    cfg_url: str | None = None,
    cfg_user: str | None = None,
    cfg_pass: str | None = None,
    cfg_mount_prefix: str | None = None,
    cfg_openlist_bin: str | None = None,
    cwd: Path | None = None,
    skill_dir: Path | None = None,
) -> OpenListConfig:
    """Resolve OpenList settings across `.env` files, learning-notes config, and process env.

    Self-contained discovery (no sibling skill relative paths).
    Priority (low -> high):
      defaults < ~/.openlist.env < ~/.config/learning-notes/.env*
      < <openlist_bin_dir>/.env* < <learning-notes>/.env* < <cwd>/.env*
      < explicit env_file < learning-notes config < process OPENLIST_* env vars
    """
    cwd = cwd or Path.cwd()
    skill_dir = skill_dir or SKILL_ROOT

    merged: dict[str, str] = {}
    env_sources: list[str] = []

    pre_bin = discover_openlist_bin(cfg_openlist_bin or os.environ.get("OPENLIST_BIN"))
    candidate_files: list[Path] = [
        Path.home() / ".openlist.env",
        USER_CONFIG_DIR / ".env.local",
        USER_CONFIG_DIR / ".env",
    ]
    if pre_bin is not None:
        candidate_files.append(pre_bin.parent / ".env.local")
        candidate_files.append(pre_bin.parent / ".env")
    candidate_files.extend(
        [
            skill_dir / ".env.local",
            skill_dir / ".env",
            cwd / ".env.local",
            cwd / ".env",
        ]
    )

    explicit_env = env_file or os.environ.get("OPENLIST_ENV_FILE")
    if explicit_env:
        exp_path = expand_path(explicit_env, relative_to=skill_dir)
        if not exp_path.is_file():
            raise BaiduNetdiskError(
                f"Specified OpenList env file not found: {exp_path}",
                code="env_file_not_found",
                exit_code=EXIT_NOT_FOUND,
            )
        candidate_files.append(exp_path)

    seen_files: set[Path] = set()
    for cf in candidate_files:
        try:
            resolved = cf.resolve()
        except OSError:
            resolved = cf
        if resolved in seen_files or not cf.is_file():
            continue
        seen_files.add(resolved)
        parsed = parse_env_file(cf)
        if any(k.startswith("OPENLIST_") for k in parsed):
            env_sources.append(str(cf))
            for k, v in parsed.items():
                if v != "" or k not in merged:
                    merged[k] = v

    # Apply explicit config.yaml values (non-empty overrides .env defaults)
    if cfg_url:
        merged["OPENLIST_URL"] = cfg_url
    if cfg_user:
        merged["OPENLIST_USER"] = cfg_user
    if cfg_pass:
        merged["OPENLIST_PASS"] = cfg_pass
    if cfg_mount_prefix:
        merged["OPENLIST_MOUNT_PREFIX"] = cfg_mount_prefix
    if cfg_openlist_bin:
        merged["OPENLIST_BIN"] = cfg_openlist_bin

    # Process environment variables win over files and config defaults
    for key in (
        "OPENLIST_URL",
        "OPENLIST_USER",
        "OPENLIST_PASS",
        "OPENLIST_MOUNT_PREFIX",
        "OPENLIST_BIN",
    ):
        val = os.environ.get(key)
        if val is not None and val != "":
            merged[key] = val
            if "process_env" not in env_sources:
                env_sources.append("process_env")

    base_url = (merged.get("OPENLIST_URL") or "http://127.0.0.1:5244").rstrip("/")
    user = merged.get("OPENLIST_USER") or "admin"
    password = merged.get("OPENLIST_PASS") or ""
    mount_prefix = normalize_mount_prefix(merged.get("OPENLIST_MOUNT_PREFIX") or "")
    openlist_bin = discover_openlist_bin(merged.get("OPENLIST_BIN"))

    return OpenListConfig(
        base_url=base_url,
        user=user,
        password=password,
        mount_prefix=mount_prefix,
        openlist_bin=openlist_bin,
        env_sources=env_sources,
    )


class OpenListClient:
    """HTTP + WebDAV + REST API client for local OpenList with on-demand lifecycle.

    参考 `baidu-netdisk` skill v1.1.0 (`baidu-netdisk/scripts/baidu_netdisk.py`)。
    """

    def __init__(self, config: OpenListConfig, *, timeout: int = 60) -> None:
        self.config = config
        self.timeout = timeout
        self.parsed_url = urllib.parse.urlsplit(config.base_url)
        if self.parsed_url.scheme not in ("http", "https"):
            raise BaiduNetdiskError(
                f"Unsupported OPENLIST_URL scheme: {config.base_url}",
                code="invalid_url",
            )
        self.started_by_us = False
        self._api_token: str | None = None

    def _auth_header(self) -> str:
        raw = f"{self.config.user}:{self.config.password}".encode("utf-8")
        return "Basic " + base64.b64encode(raw).decode("ascii")

    def _connect(self, timeout: int | None = None) -> http.client.HTTPConnection:
        t = timeout if timeout is not None else self.timeout
        host = self.parsed_url.hostname or "127.0.0.1"
        if self.parsed_url.scheme == "https":
            port = self.parsed_url.port or 443
            return http.client.HTTPSConnection(host, port, timeout=t)
        port = self.parsed_url.port or 80
        return http.client.HTTPConnection(host, port, timeout=t)

    def _require_credentials(self) -> None:
        if not self.config.password:
            raise BaiduNetdiskError(
                "Missing OPENLIST_PASS. Configure ~/.openlist.env (or ~/.config/learning-notes/.env) "
                "or set OPENLIST_PASS in environment. See references/openlist-setup.md for setup steps.",
                code="missing_credentials",
                exit_code=EXIT_AUTH,
            )

    def _api_request(
        self,
        method: str,
        api_path: str,
        *,
        body: dict[str, Any] | None = None,
        auth: bool = True,
        timeout: int = 30,
    ) -> dict[str, Any]:
        headers = {"User-Agent": USER_AGENT}
        raw_body: bytes | None = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if auth:
            headers["Authorization"] = self._ensure_api_token()

        conn = self._connect(timeout=timeout)
        try:
            conn.request(method, api_path, body=raw_body, headers=headers)
            resp = conn.getresponse()
            data = resp.read().decode("utf-8", errors="replace")
            status = resp.status
        except OSError as exc:
            raise BaiduNetdiskError(
                f"Network error during {method} {api_path}: {exc}",
                code="network_error",
            ) from exc
        finally:
            conn.close()

        try:
            payload = json.loads(data)
        except json.JSONDecodeError as exc:
            raise BaiduNetdiskError(
                f"Non-JSON response from OpenList API {api_path} (HTTP {status}): {data[:200]}",
                code="api_parse_error",
                http_status=status,
            ) from exc

        code = payload.get("code", status)
        if code in (401, 403):
            raise BaiduNetdiskError(
                f"OpenList API auth failed ({code}): {payload.get('message', '')}",
                code="auth_failed",
                exit_code=EXIT_AUTH,
                http_status=code,
            )
        return payload

    def _ensure_api_token(self) -> str:
        if self._api_token:
            return self._api_token
        self._require_credentials()
        payload = self._api_request(
            "POST",
            "/api/auth/login",
            body={"username": self.config.user, "password": self.config.password},
            auth=False,
        )
        token = (payload.get("data") or {}).get("token")
        if payload.get("code") != 200 or not token:
            raise BaiduNetdiskError(
                f"OpenList login failed: {payload.get('message', 'unknown error')}",
                code="auth_failed",
                exit_code=EXIT_AUTH,
            )
        self._api_token = token
        return token

    def check_health(self, timeout: float = 3.0) -> dict[str, Any]:
        url = f"{self.config.base_url}/api/public/settings"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
                body = resp.read()
                payload = json.loads(body.decode("utf-8", errors="replace"))
                ok = status == 200 and payload.get("code") == 200
                data = payload.get("data") or {}
                return {
                    "online": ok,
                    "http_status": status,
                    "version": data.get("version", ""),
                    "site_title": data.get("site_title", ""),
                }
        except Exception as exc:
            return {"online": False, "error": str(exc)}

    def start_service(self, wait_timeout: float = 20.0) -> dict[str, Any]:
        health = self.check_health()
        if health.get("online"):
            return {"action": "already_running", "started_by_us": False, **health}

        bin_path = self.config.openlist_bin
        if not bin_path or not bin_path.is_file():
            raise BaiduNetdiskError(
                "OpenList is offline and openlist binary was not found. "
                "Set OPENLIST_BIN in .env / process environment or install OpenList.",
                code="openlist_bin_not_found",
                exit_code=EXIT_NOT_FOUND,
            )

        proc = subprocess.run(
            [str(bin_path), "start"],
            cwd=str(bin_path.parent),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            raise BaiduNetdiskError(
                f"Failed to start OpenList (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()}",
                code="openlist_start_failed",
            )

        deadline = time.monotonic() + wait_timeout
        while time.monotonic() < deadline:
            health = self.check_health(timeout=2.0)
            if health.get("online"):
                self.started_by_us = True
                return {"action": "started", "started_by_us": True, **health}
            time.sleep(0.5)

        raise BaiduNetdiskError(
            f"OpenList did not become ready at {self.config.base_url} within {wait_timeout:.0f}s.",
            code="openlist_start_timeout",
        )

    def stop_service(self) -> dict[str, Any]:
        health = self.check_health(timeout=2.0)
        if not health.get("online"):
            return {"action": "already_stopped", "online": False}

        bin_path = self.config.openlist_bin
        if not bin_path or not bin_path.is_file():
            raise BaiduNetdiskError(
                "Cannot stop OpenList because openlist binary was not found.",
                code="openlist_bin_not_found",
                exit_code=EXIT_NOT_FOUND,
            )

        proc = subprocess.run(
            [str(bin_path), "stop"],
            cwd=str(bin_path.parent),
            capture_output=True,
            text=True,
            timeout=15,
        )
        time.sleep(0.6)
        after = self.check_health(timeout=2.0)
        return {
            "action": "stopped" if not after.get("online") else "stop_sent_still_online",
            "online": bool(after.get("online")),
            "stop_exit_code": proc.returncode,
        }

    def ensure_online(self, *, auto_start: bool = True, wait_timeout: float = 20.0) -> dict[str, Any]:
        health = self.check_health()
        if health.get("online"):
            return {"action": "already_running", "started_by_us": False, **health}
        if not auto_start:
            raise BaiduNetdiskError(
                f"OpenList is offline at {self.config.base_url} (auto_start is disabled).",
                code="openlist_offline",
            )
        return self.start_service(wait_timeout=wait_timeout)

    def refresh_dir(self, remote_dir: str = "/") -> dict[str, Any]:
        """Force OpenList to refresh its directory cache from Baidu Netdisk."""
        norm = normalize_remote_path(remote_dir)
        api_path = with_mount_prefix(norm, self.config.mount_prefix)
        payload = self._api_request(
            "POST",
            "/api/fs/list",
            body={"path": api_path, "refresh": True, "page": 1, "per_page": 1},
            auth=True,
        )
        if payload.get("code") != 200:
            msg = payload.get("message", "refresh failed")
            if "not found" in msg.lower():
                raise BaiduNetdiskError(
                    f"Remote directory not found: {norm}",
                    code="not_found",
                    exit_code=EXIT_NOT_FOUND,
                    details={"remote_path": norm},
                )
            raise BaiduNetdiskError(f"Refresh failed for '{norm}': {msg}", code="refresh_failed")
        data = payload.get("data") or {}
        return {
            "path": norm,
            "refreshed": True,
            "total": data.get("total"),
            "provider": data.get("provider", ""),
        }

    def get_link(self, remote_path: str) -> dict[str, Any]:
        """Fetch file metadata and direct/proxy download links via OpenList /api/fs/get."""
        norm = normalize_remote_path(remote_path)
        api_path = with_mount_prefix(norm, self.config.mount_prefix)
        payload = self._api_request(
            "POST",
            "/api/fs/get",
            body={"path": api_path},
            auth=True,
        )
        if payload.get("code") != 200 or not payload.get("data"):
            msg = payload.get("message", "object not found")
            if "not found" in msg.lower():
                raise BaiduNetdiskError(
                    f"Remote path not found: {norm}",
                    code="not_found",
                    exit_code=EXIT_NOT_FOUND,
                    details={"remote_path": norm},
                )
            raise BaiduNetdiskError(f"Failed to fetch link for '{norm}': {msg}", code="link_failed")

        d = payload["data"]
        if d.get("is_dir"):
            raise BaiduNetdiskError(
                f"Remote path is a directory, not a file: {norm}",
                code="remote_is_dir",
            )
        encoded_path = "/".join(urllib.parse.quote(s, safe="") for s in api_path.split("/") if s)
        sign = d.get("sign", "")
        proxy_url = f"{self.config.base_url}/d/{encoded_path}" + (
            f"?sign={urllib.parse.quote(sign, safe='')}" if sign else ""
        )
        return {
            "path": norm,
            "name": d.get("name", posixpath.basename(norm)),
            "size": d.get("size"),
            "modified": d.get("modified", ""),
            "created": d.get("created", ""),
            "provider": d.get("provider", ""),
            "hash_info": d.get("hash_info") or {},
            "raw_url": d.get("raw_url", ""),
            "openlist_download_url": proxy_url,
            "dav_url": f"{self.config.base_url}{encode_dav_path(norm, self.config.mount_prefix)}",
        }

    def dav_request(
        self,
        method: str,
        dav_path: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        timeout: int | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        self._require_credentials()
        req_headers = {
            "Authorization": self._auth_header(),
            "User-Agent": USER_AGENT,
        }
        if headers:
            req_headers.update(headers)

        conn = self._connect(timeout=timeout)
        try:
            conn.request(method, dav_path, body=body, headers=req_headers)
            resp = conn.getresponse()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            data = resp.read()
            return resp.status, resp_headers, data
        except OSError as exc:
            raise BaiduNetdiskError(
                f"Network error during {method} {dav_path}: {exc}",
                code="network_error",
            ) from exc
        finally:
            conn.close()

    def _check_auth_status(self, status: int, action: str, path: str) -> None:
        if status == 401:
            raise BaiduNetdiskError(
                f"Authentication failed (HTTP 401) during {action} {path}. Check OPENLIST_USER / OPENLIST_PASS.",
                code="auth_failed",
                exit_code=EXIT_AUTH,
                http_status=401,
            )
        if status == 403:
            raise BaiduNetdiskError(
                f"Permission denied (HTTP 403) during {action} {path}. "
                "Verify OpenList user has WebDAV read permissions.",
                code="permission_denied",
                exit_code=EXIT_AUTH,
                http_status=403,
            )

    def stat(self, remote_path: str, *, refresh: bool = False) -> dict[str, Any]:
        norm = normalize_remote_path(remote_path)
        if refresh:
            parent = posixpath.dirname(norm) or "/"
            try:
                self.refresh_dir(parent)
            except BaiduNetdiskError:
                pass
        dav_path = encode_dav_path(norm, self.config.mount_prefix)
        status, _, data = self.dav_request("PROPFIND", dav_path, headers={"Depth": "0"})
        self._check_auth_status(status, "PROPFIND", norm)
        if status == 404:
            return {"exists": False, "path": norm}
        if status not in (200, 207):
            raise BaiduNetdiskError(
                f"PROPFIND failed for {norm} (HTTP {status}): {data.decode('utf-8', errors='replace')[:300]}",
                code="propfind_failed",
                http_status=status,
            )
        entries = parse_propfind_xml(data, self.config.mount_prefix)
        if not entries:
            return {"exists": False, "path": norm}
        entry = entries[0]
        return {"exists": True, **entry}

    def ls(
        self,
        remote_dir: str = "/",
        *,
        find: str | None = None,
        only: str | None = None,
        refresh: bool = False,
    ) -> dict[str, Any]:
        norm = normalize_remote_path(remote_dir)
        if refresh:
            self.refresh_dir(norm)
        dav_path = encode_dav_path(norm, self.config.mount_prefix, trailing_slash=True)
        status, _, data = self.dav_request("PROPFIND", dav_path, headers={"Depth": "1"})
        self._check_auth_status(status, "PROPFIND", norm)
        if status == 404:
            raise BaiduNetdiskError(
                f"Remote path not found: {norm}",
                code="not_found",
                exit_code=EXIT_NOT_FOUND,
                http_status=404,
                details={"remote_path": norm},
            )
        if status not in (200, 207):
            raise BaiduNetdiskError(
                f"PROPFIND failed for {norm} (HTTP {status}): {data.decode('utf-8', errors='replace')[:300]}",
                code="propfind_failed",
                http_status=status,
            )

        all_entries = parse_propfind_xml(data, self.config.mount_prefix)
        items = [e for e in all_entries if e["path"] != norm]
        if only == "dirs":
            items = [e for e in items if e["is_dir"]]
        elif only == "files":
            items = [e for e in items if not e["is_dir"]]
        if find:
            items = [e for e in items if matches_pattern(e["name"], find)]

        items.sort(key=lambda e: (not e["is_dir"], e["name"].lower()))
        return {
            "path": norm,
            "refreshed": refresh,
            "count": len(items),
            "items": items,
            "double_encoded_items": [e["path"] for e in items if e["double_encoded"]],
        }

    def find_items(
        self,
        remote_dir: str = "/",
        *,
        pattern: str | None = None,
        only: str | None = None,
        extensions: list[str] | None = None,
        max_depth: int = 4,
        limit: int = 200,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """Recursively search files/directories under remote_dir."""
        norm = normalize_remote_path(remote_dir)
        max_depth = max(1, max_depth)
        ext_set = {("." + e.lstrip(".").lower()) for e in (extensions or []) if e.strip()}
        matches: list[dict[str, Any]] = []
        visited_dirs = 0
        truncated = False

        def _walk(path: str, depth: int) -> None:
            nonlocal visited_dirs, truncated
            if len(matches) >= limit:
                truncated = True
                return
            visited_dirs += 1
            listing = self.ls(path, refresh=refresh)
            for item in listing["items"]:
                if len(matches) >= limit:
                    truncated = True
                    return
                name_ok = True if not pattern else matches_pattern(item["name"], pattern)
                type_ok = (
                    True
                    if not only
                    else (item["is_dir"] if only == "dirs" else not item["is_dir"])
                )
                ext_ok = True
                if ext_set:
                    if item["is_dir"]:
                        ext_ok = False
                    else:
                        ext_ok = posixpath.splitext(item["name"])[1].lower() in ext_set

                if name_ok and type_ok and ext_ok:
                    matches.append(item)

                if item["is_dir"] and depth < max_depth:
                    _walk(item["path"], depth + 1)

        _walk(norm, 1)
        return {
            "base_path": norm,
            "pattern": pattern,
            "extensions": sorted(ext_set),
            "max_depth": max_depth,
            "visited_dirs": visited_dirs,
            "count": len(matches),
            "truncated": truncated,
            "matches": matches,
        }

    def download_file(
        self,
        remote_path: str,
        local_path: Path,
        *,
        overwrite: bool = False,
        skip_existing: bool = False,
        timeout: int = 1800,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        norm = normalize_remote_path(remote_path)
        st = self.stat(norm)
        if not st.get("exists"):
            raise BaiduNetdiskError(
                f"Remote file not found: {norm}",
                code="not_found",
                exit_code=EXIT_NOT_FOUND,
                details={"remote_path": norm},
            )
        if st.get("is_dir"):
            raise BaiduNetdiskError(
                f"Remote path is a directory: {norm}",
                code="remote_is_dir",
            )

        raw_local_str = str(local_path)
        if local_path.is_dir() or raw_local_str.endswith("/") or raw_local_str.endswith("\\"):
            dest_file = local_path / posixpath.basename(norm)
        else:
            dest_file = local_path

        if dry_run:
            return {
                "status": "dry_run",
                "remote_path": norm,
                "remote_size": st.get("size"),
                "local_path": str(dest_file.resolve()),
                "local_exists": dest_file.exists(),
            }

        if dest_file.exists():
            if skip_existing:
                local_size = dest_file.stat().st_size
                return {
                    "status": "skipped",
                    "remote_path": norm,
                    "local_path": str(dest_file.resolve()),
                    "local_size": local_size,
                    "remote_size": st.get("size"),
                    "size_match": st.get("size") is None or local_size == st.get("size"),
                }
            if not overwrite:
                raise BaiduNetdiskError(
                    f"Local file already exists: {dest_file}.",
                    code="local_exists",
                    exit_code=EXIT_CONFLICT,
                )

        dest_file.parent.mkdir(parents=True, exist_ok=True)
        part_file = dest_file.with_name(dest_file.name + ".part")
        dav_path = encode_dav_path(norm, self.config.mount_prefix)
        url = f"{self.config.base_url}{dav_path}"

        t0 = time.monotonic()
        written = self._stream_download(url, part_file, timeout=timeout)
        elapsed = round(time.monotonic() - t0, 2)
        os.replace(part_file, dest_file)

        return {
            "status": "downloaded",
            "remote_path": norm,
            "local_path": str(dest_file.resolve()),
            "bytes_written": written,
            "expected_size": st.get("size"),
            "elapsed_seconds": elapsed,
        }

    def _stream_download(self, initial_url: str, part_file: Path, *, timeout: int = 1800) -> int:
        self._require_credentials()
        origin_host = (self.parsed_url.scheme, self.parsed_url.hostname, self.parsed_url.port)
        current_url = initial_url

        for _ in range(6):
            parsed = urllib.parse.urlsplit(current_url)
            host = parsed.hostname or "127.0.0.1"
            if parsed.scheme == "https":
                conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                    host, parsed.port or 443, timeout=timeout
                )
            else:
                conn = http.client.HTTPConnection(host, parsed.port or 80, timeout=timeout)

            headers = {"User-Agent": USER_AGENT}
            if (parsed.scheme, parsed.hostname, parsed.port) == origin_host:
                headers["Authorization"] = self._auth_header()

            req_target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
            try:
                conn.request("GET", req_target, headers=headers)
                resp = conn.getresponse()
                if resp.status in (301, 302, 303, 307, 308):
                    loc = resp.getheader("Location")
                    resp.read()
                    conn.close()
                    if not loc:
                        raise BaiduNetdiskError("Redirect response missing Location header.", code="download_failed")
                    current_url = urllib.parse.urljoin(current_url, loc)
                    continue

                self._check_auth_status(resp.status, "GET", current_url)
                if resp.status not in (200, 206):
                    body = resp.read().decode("utf-8", errors="replace")
                    conn.close()
                    raise BaiduNetdiskError(
                        f"Download failed (HTTP {resp.status}): {body[:300]}",
                        code="download_failed",
                        http_status=resp.status,
                    )

                written = 0
                with part_file.open("wb") as fh:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        fh.write(chunk)
                        written += len(chunk)
                conn.close()
                return written
            except BaiduNetdiskError:
                if part_file.exists():
                    part_file.unlink(missing_ok=True)
                raise
            except OSError as exc:
                conn.close()
                if part_file.exists():
                    part_file.unlink(missing_ok=True)
                raise BaiduNetdiskError(f"Network error during download: {exc}", code="network_error") from exc

        raise BaiduNetdiskError("Too many redirects during download.", code="too_many_redirects")


# =============================================================================
# learning-notes Layer 1 SourceAdapter 实现
# =============================================================================


def _parse_file_selection(items: list[dict[str, Any]], selection: str | None) -> list[dict[str, Any]]:
    """Select 1-based items from ``items`` via 'all', '1,3', or '2-5' syntax."""
    if not selection or selection.strip().lower() in ("all", "*"):
        return list(items)
    indices: set[int] = set()
    for part in selection.split(","):
        trimmed = part.strip()
        if not trimmed:
            continue
        m_range = re.match(r"^(\d+)-(\d+)$", trimmed)
        if m_range:
            start, end = int(m_range.group(1)), int(m_range.group(2))
            if end < start or start < 1:
                raise ConfigOrAuthError(
                    f"Invalid file selection range: {trimmed}",
                    code="INVALID_FILE_SELECTION",
                    suggested_action="Use 1-based ascending ranges such as '1,3' or '2-5' (inspect indices via `--list-files`).",
                )
            indices.update(range(start, end + 1))
        elif trimmed.isdigit():
            idx = int(trimmed)
            if idx < 1:
                raise ConfigOrAuthError(
                    f"File selection index must be >= 1: {trimmed}",
                    code="INVALID_FILE_SELECTION",
                    suggested_action="Use 1-based file indices from `fetch <dir> --list-files`.",
                )
            indices.add(idx)
        else:
            raise ConfigOrAuthError(
                f"Invalid file selection token: {trimmed}",
                code="INVALID_FILE_SELECTION",
                suggested_action="Use 'all', '1,3', or '2-5'.",
            )
    selected: list[dict[str, Any]] = []
    for idx in sorted(indices):
        if idx > len(items):
            raise ConfigOrAuthError(
                f"File selection index {idx} out of range (total {len(items)}).",
                code="INVALID_FILE_SELECTION",
                suggested_action=f"Choose indices within 1..{len(items)} (run `fetch <dir> --list-files` to inspect).",
            )
        selected.append(items[idx - 1])
    return selected


def _map_openlist_error(exc: BaiduNetdiskError) -> ConfigOrAuthError | TransientError | FallbackError:
    """Translate OpenList ``BaiduNetdiskError`` into learning-notes categorized errors."""
    if exc.exit_code == EXIT_AUTH or exc.code in (
        "missing_credentials",
        "auth_failed",
        "permission_denied",
        "env_file_not_found",
        "invalid_url",
        "openlist_bin_not_found",
        "openlist_offline",
    ):
        return ConfigOrAuthError(
            exc.message,
            code=f"OPENLIST_{exc.code.upper()}",
            suggested_action=(
                "Run `ln_cli.py doctor` to inspect discovered OpenList binary & `.env` files, "
                "configure OPENLIST_PASS in ~/.openlist.env (or ~/.config/learning-notes/.env / process env), "
                "and see references/openlist-setup.md for OpenList setup."
            ),
            details=exc.details,
        )
    if exc.exit_code == EXIT_NOT_FOUND or exc.code == "not_found":
        remote_path = str((exc.details or {}).get("remote_path") or "").strip()
        if remote_path:
            norm = normalize_remote_path(remote_path)
            parent = posixpath.dirname(norm.rstrip("/")) or "/"
            base = posixpath.basename(norm.rstrip("/"))
            keyword = posixpath.splitext(base)[0] or base
            if parent != "/" and keyword:
                suggested = (
                    f"未找到网盘路径 `{norm}`。可使用以下命令搜索或浏览目录文件："
                    f"`python scripts/ln_cli.py fetch \"baidu-netdisk:{parent}\" --list-files --find \"{keyword}\"`，"
                    f"或列出上级目录 `python scripts/ln_cli.py fetch \"baidu-netdisk:{parent}\" --list-files`，"
                    f"或从根目录搜索 `python scripts/ln_cli.py fetch \"baidu-netdisk:/\" --list-files --find \"{keyword}\"`"
                    f"（如网盘刚更新可加 `--refresh` 刷新 OpenList 缓存，或检查 OPENLIST_MOUNT_PREFIX）。"
                )
            elif keyword:
                suggested = (
                    f"未找到网盘路径 `{norm}`。可使用以下命令搜索或浏览根目录文件："
                    f"`python scripts/ln_cli.py fetch \"baidu-netdisk:/\" --list-files --find \"{keyword}\"`，"
                    f"或列出根目录 `python scripts/ln_cli.py fetch \"baidu-netdisk:/\" --list-files`"
                    f"（如网盘刚更新可加 `--refresh` 刷新 OpenList 缓存，或检查 OPENLIST_MOUNT_PREFIX）。"
                )
            else:
                suggested = (
                    f"未找到网盘路径 `{norm}`。可使用 `python scripts/ln_cli.py fetch \"baidu-netdisk:/\" --list-files --refresh` "
                    f"列出根目录文件，或检查 OPENLIST_MOUNT_PREFIX。"
                )
        else:
            suggested = (
                "未找到指定百度网盘路径。可使用 `python scripts/ln_cli.py fetch \"baidu-netdisk:/\" --list-files --find \"<关键词>\"` "
                "搜索目录文件（可加 `--refresh` 刷新缓存），或核对 OPENLIST_MOUNT_PREFIX。"
            )
        return ConfigOrAuthError(
            exc.message,
            code="OPENLIST_NOT_FOUND",
            suggested_action=suggested,
            details=exc.details,
        )
    if exc.code in ("network_error", "openlist_start_timeout", "download_failed", "propfind_failed"):
        return TransientError(exc.message, code=f"OPENLIST_{exc.code.upper()}", details=exc.details)
    return FallbackError(exc.message, code=f"OPENLIST_{exc.code.upper()}", details=exc.details)


def _find_matching_subtitle_items(video_name: str, sibling_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find companion `.srt`/`.vtt` files matching ``video_name`` inside the same remote folder."""
    stem = posixpath.splitext(video_name)[0]
    preferred_names = [
        f"{stem}.zh-CN.srt",
        f"{stem}.zh-Hans.srt",
        f"{stem}.zh.srt",
        f"{stem}.srt",
        f"{stem}.zh-CN.vtt",
        f"{stem}.zh.vtt",
        f"{stem}.vtt",
    ]
    by_lower = {item["name"].lower(): item for item in sibling_items if not item.get("is_dir")}
    matched: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pref in preferred_names:
        hit = by_lower.get(pref.lower())
        if hit and hit["path"] not in seen:
            matched.append(hit)
            seen.add(hit["path"])
    for item in sibling_items:
        if item.get("is_dir") or item["path"] in seen:
            continue
        ext = posixpath.splitext(item["name"])[1].lower()
        if ext in SUBTITLE_EXTS and item["name"].lower().startswith(stem.lower()):
            matched.append(item)
            seen.add(item["path"])
    return matched


class BaiduNetdiskAdapter(SourceAdapter):
    """Baidu Netdisk source adapter via local OpenList (WebDAV + REST API).

    参考 `baidu-netdisk` skill v1.1.0 (`baidu-netdisk/scripts/baidu_netdisk.py`) 实现。
    支持：
    - `baidu-netdisk:/学习/课程/第1讲.mp4`（及兼容前缀 `bdpan:` / `baidupan:` / `openlist:`）
    - 百度网盘网页目录链接（`https://pan.baidu.com/disk/main#/...&path=...`）
    - 单文件（音视频或字幕/文稿）与目录（`--list-files` + `--download --files "1,3"`）
    - 下载音视频前自动探测同目录远端外挂字幕，命中且过语言门禁可免下载大视频
    """

    name = "baidu-netdisk"
    capabilities = frozenset({"meta", "list_files", "download", "subtitle"})

    @classmethod
    def can_handle(cls, ref: str) -> bool:
        s = ref.strip().lower()
        if s.startswith(SCHEME_PREFIXES):
            return True
        if s.startswith(("http://", "https://")) and ("pan.baidu.com" in s or "yun.baidu.com" in s):
            return True
        return False

    @classmethod
    def extract_remote_path(cls, ref: str) -> str:
        """Extract normalized remote Baidu Netdisk POSIX path from ``ref``."""
        raw = ref.strip()
        lower = raw.lower()
        for prefix in SCHEME_PREFIXES:
            if lower.startswith(prefix):
                return normalize_remote_path(raw[len(prefix) :].strip())

        if lower.startswith(("http://", "https://")):
            parsed = urllib.parse.urlsplit(raw)
            host = (parsed.hostname or "").lower()
            if host.endswith("pan.baidu.com") or host.endswith("yun.baidu.com"):
                if re.search(r"/s/[^/?#]+", parsed.path) or parsed.path.startswith("/share/"):
                    raise ConfigOrAuthError(
                        f"OpenList-based `baidu-netdisk` adapter accesses your own Baidu Netdisk paths, "
                        f"not public share URLs: {raw}",
                        code="BAIDU_SHARE_UNSUPPORTED",
                        suggested_action=(
                            "先将公开分享转存到自己的百度网盘，再传入网盘路径，例如 "
                            "`baidu-netdisk:/学习/课程/第1讲.mp4`。"
                        ),
                    )
                hash_query = parsed.fragment.split("?", 1)[1] if "?" in parsed.fragment else ""
                path_val = (
                    urllib.parse.parse_qs(hash_query).get("path", [""])[0]
                    or urllib.parse.parse_qs(parsed.query).get("path", [""])[0]
                )
                if path_val:
                    return normalize_remote_path(urllib.parse.unquote(path_val))
                raise ConfigOrAuthError(
                    f"Could not extract remote `path` from Baidu Netdisk URL: {raw}",
                    code="BAIDU_URL_MISSING_PATH",
                    suggested_action="Pass a remote path like `baidu-netdisk:/目录/视频.mp4`.",
                )

        return normalize_remote_path(raw)

    @classmethod
    def extract_source_id(cls, ref: str) -> str:
        try:
            clean = cls.extract_remote_path(ref)
        except ConfigOrAuthError:
            clean = ref.strip()
        digest = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:10]
        base_name = posixpath.basename(clean.rstrip("/")) or "root"
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", posixpath.splitext(base_name)[0])[:32].strip("_")
        return f"{stem}_{digest}" if stem else digest

    def _build_client(self) -> OpenListClient:
        sec = self.config.get("sources", "baidu_netdisk", default={}) or {}
        ol_cfg = resolve_openlist_config(
            env_file=sec.get("env_file") or None,
            cfg_url=sec.get("url") or None,
            cfg_user=sec.get("user") or None,
            cfg_pass=sec.get("password") or None,
            cfg_mount_prefix=sec.get("mount_prefix") or None,
            cfg_openlist_bin=sec.get("openlist_bin") or None,
        )
        timeout = int(sec.get("timeout", 60))
        return OpenListClient(ol_cfg, timeout=timeout)

    @contextmanager
    def _open_client(self) -> Iterator[OpenListClient]:
        sec = self.config.get("sources", "baidu_netdisk", default={}) or {}
        auto_start = bool(sec.get("auto_start", True))
        keep_running = bool(sec.get("keep_running", False))
        start_timeout = float(sec.get("start_timeout", 20.0))

        client: OpenListClient | None = None
        auto_stop_needed = False
        try:
            client = self._build_client()
            svc = client.ensure_online(auto_start=auto_start, wait_timeout=start_timeout)
            auto_stop_needed = bool(svc.get("started_by_us")) and not keep_running
            if svc.get("started_by_us") and self.logger:
                self.logger.info("openlist", f"Auto-started OpenList at {client.config.base_url}")
            yield client
        except BaiduNetdiskError as exc:
            raise _map_openlist_error(exc) from exc
        finally:
            if client is not None and auto_stop_needed:
                try:
                    client.stop_service()
                    if self.logger:
                        self.logger.info("openlist", "Auto-stopped OpenList after task completion")
                except Exception:
                    pass

    def _should_refresh(self) -> bool:
        return bool(self.config.get("sources", "baidu_netdisk", "refresh", default=False))

    def _list_entries_with_client(
        self,
        client: OpenListClient,
        remote_path: str,
        *,
        find: str | None = None,
        refresh: bool | None = None,
    ) -> list[dict[str, Any]]:
        effective_refresh = self._should_refresh() if refresh is None else bool(refresh)
        st = client.stat(remote_path, refresh=effective_refresh)
        if not st.get("exists"):
            raise BaiduNetdiskError(
                f"Remote Baidu Netdisk path not found: {remote_path}",
                code="not_found",
                exit_code=EXIT_NOT_FOUND,
                details={"remote_path": remote_path},
            )
        if not st.get("is_dir"):
            raw_items = [st] if (not find or matches_pattern(st["name"], find)) else []
        else:
            max_depth = int(self.config.get("sources", "baidu_netdisk", "max_depth", default=4))
            found = client.find_items(
                remote_path,
                pattern=find or None,
                only="files",
                max_depth=max_depth,
                refresh=effective_refresh,
            )
            raw_items = sorted(found["matches"], key=lambda item: item["path"].lower())

        formatted: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_items, 1):
            ext = posixpath.splitext(item["name"])[1].lower()
            formatted.append(
                {
                    "index": idx,
                    "name": item["name"],
                    "path": item["path"],
                    "size": item.get("size"),
                    "size_label": human_size(item.get("size")),
                    "is_dir": False,
                    "is_media": ext in MEDIA_EXTS,
                    "is_subtitle": ext in SUBTITLE_OR_TEXT_EXTS,
                    "last_modified": item.get("last_modified", ""),
                }
            )
        return formatted

    def list_files(
        self,
        ref: str,
        *,
        find: str | None = None,
        refresh: bool = False,
    ) -> list[dict[str, Any]]:
        remote_path = self.extract_remote_path(ref)
        retry_policy = RetryPolicy.from_dict(self.config.get("retry"))
        effective_refresh = True if refresh else None

        def _do() -> list[dict[str, Any]]:
            with self._open_client() as client:
                return self._list_entries_with_client(
                    client,
                    remote_path,
                    find=find,
                    refresh=effective_refresh,
                )

        return run_with_retry(_do, policy=retry_policy, operation="baidu-netdisk:list_files", logger=self.logger)

    def fetch_meta(self, ref: str) -> MediaMeta:
        remote_path = self.extract_remote_path(ref)
        sid = self.extract_source_id(ref)
        retry_policy = RetryPolicy.from_dict(self.config.get("retry"))

        def _probe() -> tuple[dict[str, Any], list[dict[str, Any]]]:
            with self._open_client() as client:
                st = client.stat(remote_path, refresh=self._should_refresh())
                if not st.get("exists"):
                    raise BaiduNetdiskError(
                        f"Remote Baidu Netdisk path not found: {remote_path}",
                        code="not_found",
                        exit_code=EXIT_NOT_FOUND,
                        details={"remote_path": remote_path},
                    )
                files: list[dict[str, Any]] = []
                if st.get("is_dir"):
                    files = self._list_entries_with_client(client, remote_path)
                return st, files

        st, files = run_with_retry(_probe, policy=retry_policy, operation="baidu-netdisk:fetch_meta", logger=self.logger)
        is_dir = bool(st.get("is_dir"))
        base_name = st.get("name") or posixpath.basename(remote_path.rstrip("/")) or sid
        ext = posixpath.splitext(base_name)[1].lower()
        title = base_name if is_dir else (posixpath.splitext(base_name)[0] or sid)

        if not is_dir and ext in SUBTITLE_OR_TEXT_EXTS:
            source_type = "text"
        elif not is_dir and ext in AUDIO_EXTS:
            source_type = "audio"
        else:
            source_type = "video"

        extra: dict[str, Any] = {
            "remote_path": remote_path,
            "is_dir": is_dir,
            "size": st.get("size"),
            "last_modified": st.get("last_modified", ""),
            "double_encoded": bool(st.get("double_encoded", False)),
            "backend": f"openlist (builtin v{OPENLIST_CLIENT_VERSION})",
        }
        if is_dir:
            extra["file_count"] = len(files)
            extra["files_preview"] = files[:50]

        return MediaMeta(
            source_id=sid,
            platform=self.name,
            title=title,
            url=f"baidu-netdisk:{remote_path}",
            source_type=source_type,
            capabilities=sorted(self.capabilities),
            extra=extra,
        )

    def fetch_subtitle(
        self,
        ref: str,
        *,
        lang: str = "zh-CN",
        out_dir: Path | None = None,
    ) -> tuple[TranscriptDoc, Path | None]:
        remote_path = self.extract_remote_path(ref)
        target_dir = out_dir or (Path.cwd() / "subtitles")
        download_timeout = int(self.config.get("sources", "baidu_netdisk", "download_timeout", default=1800))

        with self._open_client() as client:
            st = client.stat(remote_path, refresh=self._should_refresh())
            if not st.get("exists"):
                raise BaiduNetdiskError(
                    f"Remote Baidu Netdisk path not found: {remote_path}",
                    code="not_found",
                    exit_code=EXIT_NOT_FOUND,
                    details={"remote_path": remote_path},
                )
            if st.get("is_dir"):
                raise FallbackError(
                    "Remote path is a directory; download selected media file(s) to resolve subtitles.",
                    code="NO_REMOTE_SUBTITLE",
                )

            name = st.get("name") or posixpath.basename(remote_path)
            ext = posixpath.splitext(name)[1].lower()

            # Case 1: Remote file itself is a subtitle or text transcript
            if ext in SUBTITLE_OR_TEXT_EXTS:
                target_dir.mkdir(parents=True, exist_ok=True)
                local_file = target_dir / name
                client.download_file(remote_path, local_file, overwrite=True, timeout=download_timeout)
                doc = parse_subtitle_file(local_file, language=lang, provider="baidu-netdisk-openlist")
                if not doc.segments:
                    raise FallbackError(f"Remote subtitle/text file {name} is empty.", code="SUBTITLE_EMPTY")
                return doc, local_file

            # Case 2: Remote file is media -> probe sibling .srt/.vtt in same remote folder before downloading big video
            parent_dir = posixpath.dirname(remote_path) or "/"
            try:
                listing = client.ls(parent_dir, only="files")
            except BaiduNetdiskError:
                listing = {"items": []}

            sub_matches = _find_matching_subtitle_items(name, listing.get("items", []))
            if not sub_matches:
                raise FallbackError(
                    f"No remote sidecar subtitle found beside {remote_path}.",
                    code="NO_REMOTE_SUBTITLE",
                )

            chosen = sub_matches[0]
            target_dir.mkdir(parents=True, exist_ok=True)
            local_sub = target_dir / chosen["name"]
            client.download_file(chosen["path"], local_sub, overwrite=True, timeout=download_timeout)
            doc = parse_subtitle_file(
                local_sub,
                language=lang,
                origin="human_sub",
                provider="baidu-netdisk-sidecar",
            )
            if not doc.segments:
                raise FallbackError(f"Remote sidecar subtitle {chosen['name']} is empty.", code="SUBTITLE_EMPTY")
            return doc, local_sub

    def download_media(
        self,
        ref: str,
        out_dir: Path,
        *,
        quality: str | None = None,
        file_selection: str | None = None,
        dry_run: bool = False,
    ) -> list[Path]:
        remote_path = self.extract_remote_path(ref)
        download_timeout = int(self.config.get("sources", "baidu_netdisk", "download_timeout", default=1800))
        retry_policy = RetryPolicy.from_dict(self.config.get("retry"))
        out_dir.mkdir(parents=True, exist_ok=True)

        def _do_download() -> list[Path]:
            with self._open_client() as client:
                st = client.stat(remote_path, refresh=self._should_refresh())
                if not st.get("exists"):
                    raise BaiduNetdiskError(
                        f"Remote Baidu Netdisk path not found: {remote_path}",
                        code="not_found",
                        exit_code=EXIT_NOT_FOUND,
                        details={"remote_path": remote_path},
                    )

                if not st.get("is_dir"):
                    name = st.get("name") or posixpath.basename(remote_path)
                    ext = posixpath.splitext(name)[1].lower()
                    if ext not in MEDIA_EXTS:
                        raise FallbackError(
                            f"Remote file {name} is not a supported media file.",
                            code="CLOUD_MEDIA_MISSING",
                        )
                    dest = out_dir / name
                    client.download_file(
                        remote_path,
                        dest,
                        overwrite=True,
                        timeout=download_timeout,
                        dry_run=dry_run,
                    )
                    if dry_run:
                        return []
                    # Best-effort: also fetch matching sidecar subtitle from the same remote folder
                    parent_dir = posixpath.dirname(remote_path) or "/"
                    try:
                        siblings = client.ls(parent_dir, only="files").get("items", [])
                        for sub in _find_matching_subtitle_items(name, siblings):
                            client.download_file(
                                sub["path"],
                                out_dir / sub["name"],
                                overwrite=True,
                                timeout=download_timeout,
                            )
                    except BaiduNetdiskError:
                        pass
                    return [dest]

                # Directory download: select files (1-based indices matching list_files)
                entries = self._list_entries_with_client(client, remote_path)
                selected = _parse_file_selection(entries, file_selection)
                if not file_selection:
                    selected = [e for e in selected if e["is_media"] or e["is_subtitle"]]

                downloaded_media: list[Path] = []
                all_by_parent: dict[str, list[dict[str, Any]]] = {}
                for e in entries:
                    pdir = posixpath.dirname(e["path"]) or "/"
                    all_by_parent.setdefault(pdir, []).append(e)

                downloaded_paths: set[str] = set()
                for item in selected:
                    rel = posixpath.relpath(item["path"], remote_path)
                    dest = out_dir / Path(*[seg for seg in rel.split("/") if seg and seg != "."])
                    client.download_file(
                        item["path"],
                        dest,
                        overwrite=True,
                        timeout=download_timeout,
                        dry_run=dry_run,
                    )
                    downloaded_paths.add(item["path"])
                    if not dry_run and item["is_media"]:
                        downloaded_media.append(dest)
                        # Pull companion remote sidecar subtitles next to selected media
                        pdir = posixpath.dirname(item["path"]) or "/"
                        for sub in _find_matching_subtitle_items(item["name"], all_by_parent.get(pdir, [])):
                            if sub["path"] not in downloaded_paths:
                                sub_rel = posixpath.relpath(sub["path"], remote_path)
                                sub_dest = out_dir / Path(*[seg for seg in sub_rel.split("/") if seg and seg != "."])
                                client.download_file(
                                    sub["path"],
                                    sub_dest,
                                    overwrite=True,
                                    timeout=download_timeout,
                                )
                                downloaded_paths.add(sub["path"])

                if dry_run:
                    return []
                if not downloaded_media:
                    raise FallbackError(
                        f"baidu-netdisk download completed but no media files were found in {out_dir}",
                        code="CLOUD_MEDIA_MISSING",
                        suggested_action="Run `fetch <dir> --list-files` to verify the directory contains supported media files and fetch a single file path.",
                    )
                return sorted(downloaded_media)

        return run_with_retry(
            _do_download,
            policy=retry_policy,
            operation="baidu-netdisk:download_media",
            logger=self.logger,
        )
