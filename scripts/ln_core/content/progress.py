"""Track the inputs of work files without claiming ownership of the user's edits."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from ..errors import GateFailedError
from ..workspace import Workspace, sha256_file, workspace_json


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_hash(path: Path) -> str | None:
    return sha256_file(path) if path.is_file() else None


def read_selection(path: Path, ids: set[str] | None = None) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or not isinstance(data.get("selected"), list):
            raise ValueError("expected an object with a selected array")
        if not isinstance(data.get("synthesis", ""), str):
            raise ValueError("expected synthesis to be text")
        for item in data["selected"]:
            if not isinstance(item, dict) or not str(item.get("rpid") or "").strip():
                raise ValueError("missing rpid")
            if ids is not None and str(item["rpid"]) not in ids:
                raise ValueError(f"rpid {item['rpid']!r} is absent from the current comments")
        return data
    except (ValueError, OSError) as exc:
        raise GateFailedError(
            f"Invalid comment selection at {path}: {exc}", code="INVALID_COMMENT_SELECTION",
            suggested_action='Re-run prepare --stages comments and correct work/selected_comments.json.',
        ) from exc


def read_catalog(path: Path) -> list[dict]:
    repair = f'Check the transcript and run ln_cli.py chunk "{path.resolve().parents[2]}" to rebuild the catalog.'
    rows = workspace_json(path, list, repair=repair)
    for i, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or row.get("index") != i or row.get("filename") != f"source-{i:02d}.txt"
                or not isinstance(row.get("parts", []), list)
                or any(not isinstance(p, dict) or type(p.get("id")) is not int for p in row.get("parts", []))):
            raise GateFailedError(f"Invalid chunk {i} in {path}.", code="INVALID_CHUNK_CATALOG",
                                  suggested_action=repair)
    return rows


def _stamp(path: Path) -> str:
    return f"{path.stat().st_mtime_ns}:{sha256_file(path)}"


class WorkState:
    """Snapshot dependency changes. Reissuing a packet never clears a stale output."""

    def __init__(self, workspace: Workspace):
        self.ws = workspace
        self.work = workspace.root / "work"
        self.path = self.work / "progress.json"
        repair = "Restore work/progress.json from a backup or use a separate workspace."
        self.saved = workspace_json(self.path, dict, repair=repair) if self.path.is_file() else {}
        if (any(not isinstance(self.saved.get(k, {}), dict) for k in ("invalid", "inputs", "options"))
                or (self.saved.get("plan") is not None and not isinstance(self.saved["plan"], dict))
                or (self.saved.get("inputs") and not {"source", "metadata", "comments", "chunks"} <= self.saved["inputs"].keys())):
            raise GateFailedError(f"Invalid progress fields in {self.path}.", code="INVALID_PROGRESS",
                                  suggested_action=repair)
        self.invalid = dict(self.saved.get("invalid", {}))
        self.inputs = dict(self.saved.get("inputs", {}))
        self.plan = dict(self.saved["plan"]) if self.saved.get("plan") else None
        self.options = dict(self.saved.get("options", {}))
        self.indices: list[int] = []

    def require_ready(self) -> None:
        if self.ws.read_manifest().get("needs_asr"):
            raise GateFailedError("The current source still needs ASR.", code="ASR_REQUIRED",
                                  suggested_action=f'Run ln_cli.py transcribe "{self.ws.root}".')

    def needs_merge(self) -> bool:
        return bool(self.plan and (not self.plan.get("merged") or not self.valid(self.work / "body.md")
                                   or self.plan.get("plan_hash") != file_hash(self.work / "headings.json")))

    def outline_mode(self, details: dict) -> str:
        """An explicitly selected external outline belongs to the transcript it was chosen for."""
        mode = details.get("outline_mode", "auto")
        if mode == "explicit" and (details.get("transcript_sha256") != file_hash(self.ws.transcript_path)
                                   or not Path(details.get("outline_source") or "").is_file()):
            return "auto"
        return mode

    def _key(self, path: Path) -> str:
        return path.relative_to(self.ws.root).as_posix()

    def stale(self, path: Path) -> bool:
        key = self._key(path)
        if key not in self.invalid:
            return False
        if path.is_file() and self.invalid[key] == _stamp(path):
            return True
        self.invalid.pop(key, None)
        return False

    def valid(self, path: Path) -> bool:
        if not path.is_file() or self.stale(path):
            return False
        if path.name == "selected_comments.json":
            try:
                read_selection(path, {c.rpid for c in self.ws.load_comments()})
                return True
            except GateFailedError:
                return False
        return bool(path.read_text(encoding="utf-8-sig", errors="replace").strip())

    def invalidate(self, *names: str) -> None:
        for name in names:
            path = self.work / name if name != "draft" else self.ws.draft_path
            if path.is_file():
                self.invalid[self._key(path)] = _stamp(path)

    def clear_stale(self, *names: str) -> None:
        for name in names:
            path = self.work / name if name != "draft" else self.ws.draft_path
            self.invalid.pop(self._key(path), None)

    def block(self, index: int) -> Path:
        return self.work / "polished" / f"polished-{index:02d}.md"

    def refresh(self, *, settings: dict | None = None, rebuilding: bool = False) -> None:
        m = self.ws.read_manifest()
        identity = m.get("identity", {})
        opts = {"profile": m.get("profile"), "focus": m.get("focus", []),
                "glossary": m.get("glossary") or [], **(settings or {})}
        chunks = self.work / "chunks"
        catalog = chunks / "chunks_manifest.json"
        # Explicit chunk must also work as the repair command for a damaged catalog.
        if rebuilding:
            self.indices = sorted(map(int, self.inputs.get("chunks", {})))
        else:
            rows = read_catalog(catalog) if catalog.is_file() else []
            self.indices = [row["index"] for row in rows]
        sources = {str(i): file_hash(chunks / f"source-{i:02d}.txt") for i in self.indices}
        old = self.inputs
        current = {
            "source": digest([identity.get("platform"), identity.get("source_id"), file_hash(self.ws.transcript_path)]),
            "metadata": digest(identity), "comments": file_hash(self.ws.comments_path),
            "glossary_files": {path: file_hash(Path(path)) for path in self.options.get("glossary_paths", [])},
            "chunks": sources, **opts,
        }
        # A changed source invalidates even old files outside the current chunk range.
        if old and current["source"] != old["source"]:
            for path in (self.work / "polished").glob("polished-*.md"):
                self.invalidate(self._key(path).removeprefix("work/"))
            self.invalidate("outline.md", "outline.json", "front.md", "selected_comments.json",
                            "headings.json", "body.md", "back.md", "draft")
            self.plan = None
            self.options.pop("needs_headings", None)
            self.options.pop("legacy_review", None)
            self.options.pop("back_review", None)
        if old and current["metadata"] != old["metadata"]:
            self.invalidate("front.md", "back.md", "draft")
        if old and current["comments"] != old["comments"]:
            self.invalidate("selected_comments.json", "back.md", "draft")
        if old and opts["focus"] != old.get("focus"):
            self.invalidate("front.md", "back.md", "draft")
        style_change = old and (old.get("profile") not in (None, opts["profile"])
                                or opts["glossary"] != old.get("glossary")
                                or current["glossary_files"] != old.get("glossary_files", {}))
        if style_change:
            self.invalidate("back.md", "draft")
            if old.get("profile") != opts["profile"] or self.options.get("front_glossary"):
                self.invalidate("front.md")
        changed = {key for key in set(old.get("chunks", {})) | set(sources)
                   if old.get("chunks", {}).get(key) != sources.get(key)}
        if style_change:
            changed.update(sources)
        if old and changed:
            self.plan = None
            self.options.pop("needs_headings", None)
            for key in changed:
                self.invalidate(f"polished/polished-{int(key):02d}.md")
            self.invalidate("headings.json", "body.md", "back.md", "draft")
        # If a dependent file was edited together with its input, respect that edit.
        polished = [self.block(i) for i in self.indices]
        current["polished"] = digest([file_hash(p) for p in polished])
        for name in ("front.md", "body.md", "back.md", "selected_comments.json", "headings.json"):
            current[name] = file_hash(self.work / name)
        if old:
            if current["back.md"] != old.get("back.md"):
                self.options.pop("back_review", None)
            if old.get("polished") != current["polished"]:
                self.plan = None
                for name in ("headings.json", "body.md"):
                    if current[name] and current[name] == old.get(name):
                        self.invalidate(name)
                if current["back.md"] and current["back.md"] == old.get("back.md"):
                    self.options["back_review"] = True
                self.invalidate("draft")
            if any(current[k] != old.get(k) for k in ("body.md", "selected_comments.json", "headings.json")):
                if (current["back.md"] and current["back.md"] == old.get("back.md")
                        and any(current[k] != old.get(k) for k in ("body.md", "selected_comments.json"))):
                    self.options["back_review"] = True
                self.invalidate("draft")
            if any(current[k] != old.get(k) for k in ("front.md", "back.md")):
                self.invalidate("draft")
        if not old and (any(current[name] for name in ("front.md", "body.md", "back.md", "selected_comments.json"))
                        or any(p.is_file() for p in polished) or self.ws.draft_path.is_file()):
            self.options["legacy_review"] = True
        self.inputs = current

    def save(self) -> None:
        for key in list(self.invalid):
            self.stale(self.ws.root / key)
        payload = {"inputs": self.inputs, "invalid": self.invalid, "plan": self.plan, "options": self.options}
        if payload == self.saved:
            return
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        self.saved = copy.deepcopy(payload)

    def progress(self) -> dict:
        missing, stale = [], []
        for i in self.indices:
            path = self.block(i)
            if self.stale(path):
                stale.append(i)
            elif not self.valid(path):
                missing.append(i)
        total = len(self.indices)
        pending = len(missing) + len(stale)
        result = {"total": total, "completed": total - pending, "pending": pending,
                  "missing_count": len(missing), "stale_count": len(stale), "missing": missing, "stale": stale}
        if self.options.get("legacy_review"):
            result["legacy_review"] = "Work predates progress tracking. Check the source and existing outputs before reuse."
        return result

    def check(self, *paths: Path) -> None:
        stale = [self._key(p) for p in paths if self.stale(p)]
        if stale:
            raise GateFailedError(
                "Stale work files cannot be reused automatically.", code="STALE_WORK_FILES",
                details={"files": stale},
                suggested_action=f'Run ln_cli.py status "{self.ws.root}" and refresh the affected files.',
            )

    def check_draft_fresh(self) -> None:
        self.check(self.ws.draft_path)
        if not self.inputs:
            return
        catalog = self.work / "chunks" / "chunks_manifest.json"
        indices = [row["index"] for row in read_catalog(catalog)] if catalog.is_file() else []
        polished = digest([file_hash(self.block(i)) for i in indices])
        slots_changed = polished != self.inputs.get("polished") or any(
            file_hash(self.work / name) != self.inputs.get(name)
            for name in ("front.md", "body.md", "back.md", "selected_comments.json", "headings.json")
        )
        if slots_changed:
            raise GateFailedError(
                "Stale work files cannot be reused automatically.",
                code="STALE_WORK_FILES",
                details={"files": [self._key(self.ws.draft_path)]},
                suggested_action=f'Run ln_cli.py assemble "{self.ws.root}" and re-run audit.',
            )
