"""Alternative storage sinks: Portable LocalMarkdownSink and NotionSink."""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..config import expand_path
from ..errors import ConfigOrAuthError, GateFailedError, LearningNotesError
from ..workspace import Workspace
from .base import PublishPlan, PublishResult, StorageSink, resolve_publish_metadata
from .obsidian_git import _collect_local_assets, sanitize_filename, strip_draft_markers_linewise


class LocalMarkdownSink(StorageSink):
    """Portable standard Markdown sink using relative `./assets/` paths (no Obsidian lock-in)."""

    name = "local-md"

    def _output_dir(self, output_dir_override: str | None = None) -> Path | None:
        raw = output_dir_override or self.config.get("storage", "local_md", "output_dir") or ""
        if not str(raw).strip():
            return None
        return expand_path(raw).resolve()

    def plan_publish(
        self,
        workspace: Workspace,
        *,
        target_override: str | None = None,
        title_override: str | None = None,
        author_override: str | None = None,
        output_dir_override: str | None = None,
    ) -> PublishPlan:
        draft = workspace.draft_path
        if not draft.exists():
            raise GateFailedError(
                f"Draft does not exist: {draft}",
                code="MISSING_DRAFT",
                suggested_action=f'Run `ln_cli.py assemble "{workspace.root}"` first to generate `output/draft.md`.',
            )
        base_dir = self._output_dir(output_dir_override=output_dir_override)
        meta = workspace.load_meta()
        draft_text = draft.read_text(encoding="utf-8")
        resolved_title, resolved_author = resolve_publish_metadata(
            draft_text,
            meta,
            title_override=title_override,
            author_override=author_override,
            target_override=target_override,
            fallback_title=workspace.root.name,
        )
        author_dir = sanitize_filename(resolved_author or "general")
        title_stem = sanitize_filename(resolved_title)
        if target_override:
            tp = expand_path(target_override)
            if tp.is_absolute():
                target_path = tp.resolve()
            elif base_dir is not None:
                target_path = (base_dir / tp).resolve()
            else:
                raise ConfigOrAuthError(
                    "Relative `--target` requires `--output-dir <dir>` (or pass an absolute `--target <path>`).",
                    code="LOCAL_MD_OUTPUT_NOT_CONFIGURED",
                    suggested_action='Pass `--output-dir "<dir>"` or an absolute `--target "<abs_path>/note.md"`.',
                )
            if target_path.is_dir():
                target_path = (target_path / f"{title_stem}.md").resolve()
        elif base_dir is not None:
            target_path = (base_dir / author_dir / f"{title_stem}.md").resolve()
        else:
            raise ConfigOrAuthError(
                "Local Markdown sink requires `--output-dir <dir>` or an absolute `--target <path>`.",
                code="LOCAL_MD_OUTPUT_NOT_CONFIGURED",
                suggested_action='Pass `--output-dir "<dir>"` or an absolute `--target "<abs_path>/note.md"`.',
            )

        asset_stem = sanitize_filename(target_path.stem)
        assets_dir = (target_path.parent / "assets" / asset_stem).resolve()
        transfers = [
            {
                "raw_ref": raw_ref,
                "src": str(src),
                "dest": str(assets_dir / src.name),
                "rel_ref": f"assets/{asset_stem}/{src.name}",
            }
            for raw_ref, src in _collect_local_assets(draft_text, workspace.root)
        ]
        return PublishPlan(
            sink=self.name,
            target_path=str(target_path),
            assets_dir=str(assets_dir),
            asset_transfers=transfers,
            existing_target=target_path.exists(),
            extra={
                "output_dir": str(base_dir or target_path.parent),
                "author": resolved_author,
                "title": resolved_title,
            },
        )

    def publish(
        self,
        workspace: Workspace,
        plan: PublishPlan,
        *,
        commit: bool = False,
        push: bool = False,
    ) -> PublishResult:
        target_path = Path(plan.target_path)
        text = workspace.draft_path.read_text(encoding="utf-8")
        copied: list[str] = []
        for item in plan.asset_transfers:
            src = Path(item["src"])
            dest = Path(item["dest"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            copied.append(str(dest))
            raw_ref = item["raw_ref"]
            rel_ref = item["rel_ref"]
            text = re.sub(rf"!\[([^\]]*)\]\({re.escape(raw_ref)}\)", rf"![\1]({rel_ref})", text)
            text = text.replace(f"![[{raw_ref}]]", f"![]({rel_ref})")
        text = strip_draft_markers_linewise(text)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(text, encoding="utf-8")
        workspace.record_stage("publish", "done", artifact_path=target_path, artifact_key="published_note")
        return PublishResult(
            sink=self.name,
            target_path=str(target_path),
            copied_assets=copied,
            verified=target_path.exists() and target_path.stat().st_size > 0,
        )


def _rich_text(text: str) -> list[dict[str, Any]]:
    # 1000 code points fit in 2000 UTF-16 units even when every character is an emoji.
    return [{"type": "text", "text": {"content": text[i:i + 1000]}} for i in range(0, len(text), 1000)]


def markdown_to_notion_blocks(md_text: str, *, max_blocks: int | None = None) -> list[dict[str, Any]]:
    """Convert the whole draft. An explicit caller limit must never truncate a note."""
    normalized = md_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"^---\n[\s\S]*?\n---\n?", "", normalized, count=1)
    blocks = []
    prefixes = {"#### ": "heading_3", "### ": "heading_3", "## ": "heading_2", "# ": "heading_1",
                "> ": "quote", "- ": "bulleted_list_item", "* ": "bulleted_list_item"}
    for raw in cleaned.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not line or stripped in ("---", ">") or (stripped.startswith("<!--") and stripped.endswith("-->")):
            continue
        kind = "paragraph"
        for prefix, key in prefixes.items():
            if line.startswith(prefix):
                kind, line = key, line[len(prefix):]
                break
        rich = _rich_text(line)
        # Leave enough space even for JSON-escaped control characters (six bytes each).
        for i in range(0, len(rich), 64):
            blocks.append({"object": "block", "type": kind, kind: {"rich_text": rich[i:i + 64]}})
    if max_blocks is not None and len(blocks) > max_blocks:
        raise ValueError(f"{len(blocks)} blocks exceed the explicit limit of {max_blocks}")
    return blocks


def _encode(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _notion_batches(text: str) -> list[list[dict]]:
    batches: list[list[dict]] = []
    batch: list[dict] = []
    size = len(_encode({"children": []}))
    for block in markdown_to_notion_blocks(strip_draft_markers_linewise(text)):
        added = len(_encode(block)) + 1
        if len(batch) == 100 or size + added > 490_000:
            batches.append(batch)
            batch, size = [], len(_encode({"children": []}))
        batch.append(block)
        size += added
    if not batch:
        raise GateFailedError("No content for Notion.", code="EMPTY_NOTION_PAGE",
                              suggested_action="Check output/draft.md and preview again.")
    batches.append(batch)
    return batches


class NotionSink(StorageSink):
    """Publishes notes as Notion pages via Notion REST API (pure stdlib urllib)."""

    name = "notion"

    def _cfg(self) -> dict[str, Any]:
        return self.config.get("storage", "notion", default={}) or {}

    def plan_publish(
        self,
        workspace: Workspace,
        *,
        target_override: str | None = None,
        title_override: str | None = None,
        author_override: str | None = None,
    ) -> PublishPlan:
        draft = workspace.draft_path
        if not draft.exists():
            raise GateFailedError(
                f"Draft does not exist: {draft}",
                code="MISSING_DRAFT",
                suggested_action=f'Run `ln_cli.py assemble "{workspace.root}"` first to generate `output/draft.md`.',
            )
        cfg = self._cfg()
        api_key_env = str(cfg.get("api_key_env", "NOTION_API_KEY"))
        parent_id = target_override or str(cfg.get("parent_page_id") or "")
        meta = workspace.load_meta()
        draft_text = draft.read_text(encoding="utf-8")
        title, author = resolve_publish_metadata(
            draft_text,
            meta,
            title_override=title_override,
            author_override=author_override,
            fallback_title=workspace.root.name,
        )
        batches = _notion_batches(draft_text)
        warnings: list[str] = []
        if not os.environ.get(api_key_env):
            warnings.append(f"Environment variable `{api_key_env}` is not set; export it before running `publish --yes`.")
        if not parent_id:
            warnings.append("Missing Notion parent page ID; pass `--target <notion_page_id>`.")
        return PublishPlan(
            sink=self.name,
            target_path=f"notion://page/{parent_id or 'UNSET'}/{title}",
            warnings=warnings,
            extra={"parent_page_id": parent_id, "title": title, "author": author,
                   "block_count": sum(map(len, batches)), "batch_count": len(batches)},
        )

    def publish(
        self,
        workspace: Workspace,
        plan: PublishPlan,
        *,
        commit: bool = False,
        push: bool = False,
    ) -> PublishResult:
        cfg = self._cfg()
        api_key_env = str(cfg.get("api_key_env", "NOTION_API_KEY"))
        token = os.environ.get(api_key_env, "")
        parent_id = str(plan.extra.get("parent_page_id") or "")
        if not token or not parent_id:
            raise ConfigOrAuthError(
                f"Notion sink requires env `{api_key_env}` and `--target <notion_page_id>`.",
                code="NOTION_CONFIG_MISSING",
                suggested_action=f'Export `{api_key_env}` and rerun with `--sink notion --target "<notion_page_id>" --yes`.',
            )
        batches = _notion_batches(workspace.draft_path.read_text(encoding="utf-8"))
        title = _rich_text(str(plan.extra.get("title") or "Note"))
        if len(title) > 64:
            raise GateFailedError("Notion title too long.", code="INVALID_NOTION_TITLE",
                                  suggested_action="Provide a shorter --title.")
        payload = {"parent": {"page_id": parent_id}, "properties": {"title": {"title": title}}}
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                   "Notion-Version": str(cfg.get("notion_version", "2022-06-28"))}

        def send(method: str, path: str, data: dict, *, retry_limit: bool = True) -> dict:
            # A timeout can mean the write succeeded. Never blindly replay POST or PATCH.
            req = urllib.request.Request("https://api.notion.com/v1/" + path, data=_encode(data),
                                         headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    result = json.loads(resp.read())
                if not isinstance(result, dict):
                    raise ValueError("Expected a JSON object")
                return result
            except urllib.error.HTTPError as exc:
                delay = exc.headers.get("Retry-After", "") if exc.headers else ""
                # Retry only a confirmed rate-limit rejection, once for this request.
                if exc.code == 429 and retry_limit and re.fullmatch(r"[0-9]{1,2}", delay):
                    exc.close()
                    time.sleep(int(delay))
                    return send(method, path, data, retry_limit=False)
                if exc.code in (401, 403):
                    raise ConfigOrAuthError(
                        f"Notion access denied ({exc.code}).", code="NOTION_AUTH_ERROR",
                        suggested_action=f"Verify {api_key_env}, page access and workspace limits.",
                    ) from exc
                raise GateFailedError(
                    f"Notion HTTP {exc.code}.", code="NOTION_HTTP_ERROR",
                    details={"retry_after": delay or None},
                ) from exc
            except (OSError, ValueError, http.client.HTTPException) as exc:
                raise GateFailedError("Unconfirmed Notion response.", code="NOTION_WRITE_UNCONFIRMED") from exc

        page_id = None
        confirmed = 0
        try:
            created = send("POST", "pages", payload)
            page_id = created.get("id")
            if not isinstance(page_id, str) or not page_id.strip():
                raise GateFailedError("Missing Notion page ID.", code="NOTION_WRITE_UNCONFIRMED")
            for batch in batches:
                response = send("PATCH", f"blocks/{page_id}/children", {"children": batch})
                results = response.get("results")
                if not isinstance(results, list) or len(results) != len(batch) or response.get("has_more"):
                    raise GateFailedError("Notion block count mismatch.", code="NOTION_WRITE_UNCONFIRMED")
                confirmed += len(batch)
        except LearningNotesError as exc:
            exc.details.update(sink=self.name, page_id=page_id, confirmed_blocks=confirmed,
                               total_blocks=sum(map(len, batches)))
            exc.suggested_action = ((exc.suggested_action or "") +
                                    " Inspect the existing page and last batch before retrying. "
                                    "A new publish creates another page.").strip()
            workspace.record_stage("publish", "failed", details=exc.details)
            raise
        page_url = str(created.get("url") or page_id)
        details = {"page_id": page_id, "confirmed_blocks": confirmed, "batch_count": len(batches)}
        workspace.record_stage("publish", "done", details={"sink": self.name, "notion_url": page_url, **details})
        return PublishResult(sink=self.name, target_path=page_url, verified=True, extra=details)
