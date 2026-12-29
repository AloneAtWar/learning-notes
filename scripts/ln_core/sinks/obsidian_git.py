"""Obsidian Vault + Git storage sink (handles Vault-root assets, exact-file draft strip, wikilinks, whitelist git)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from ..config import expand_path
from ..errors import ConfigOrAuthError, GateFailedError
from ..shell import run_cmd
from ..workspace import Workspace
from .base import PublishPlan, PublishResult, StorageSink, resolve_publish_metadata

MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
WIKI_IMAGE_RE = re.compile(r"!\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
WIKILINK_RE = re.compile(r"(?<!!)\[\[([^\]|#]+)(?:[#|][^\]]*)?\]\]")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}
INVALID_FS_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_filename(name: str, fallback: str = "untitled") -> str:
    cleaned = INVALID_FS_CHARS.sub(" ", name).strip().rstrip(".")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:120] or fallback


def strip_draft_markers_linewise(text: str) -> str:
    """Safely remove `status: draft` in frontmatter and draft callout blocks line-by-line.

    Avoids brittle multiline regexes and operates ONLY on the single target note text.
    """
    lines = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").splitlines()
    out: list[str] = []
    in_frontmatter = False
    fm_seen = False
    skip_callout = False

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if idx == 0 and stripped == "---":
            in_frontmatter = True
            fm_seen = True
            out.append(line)
            continue
        if in_frontmatter:
            if stripped == "---":
                in_frontmatter = False
                out.append(line)
                continue
            if re.match(r"^status\s*:\s*draft\s*$", stripped, re.IGNORECASE):
                continue
            out.append(line)
            continue

        if skip_callout:
            if line.lstrip().startswith(">"):
                continue
            skip_callout = False

        if line.lstrip().startswith("> [!") and any(
            kw in line for kw in ("知识库外草稿", "等待确认", "草稿状态", "经确认后入库")
        ):
            skip_callout = True
            continue
        out.append(line)

    _ = fm_seen
    # Collapse excessive blank lines caused by removed callout
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"
    return result


def normalize_quotes(s: str) -> str:
    return s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")


def check_obsidian_wikilinks(text: str, vault_root: Path) -> dict[str, Any]:
    """Verify `[[wikilinks]]` using Obsidian prefix semantics + curved/straight quote parity."""
    links = list(dict.fromkeys(m.group(1).strip() for m in WIKILINK_RE.finditer(text)))
    if not links:
        return {"total": 0, "resolved": [], "quote_mismatches": [], "missing": []}

    all_stems = [p.stem for p in vault_root.rglob("*.md") if ".obsidian" not in p.parts]
    resolved: list[str] = []
    quote_mismatches: list[dict[str, str]] = []
    missing: list[str] = []

    for link in links:
        target = link.split("/")[-1]
        if any(stem == target or stem.startswith(target) for stem in all_stems):
            resolved.append(link)
            continue
        # Check if only straight vs curved quotes differ
        norm_target = normalize_quotes(target)
        matched_stem = next(
            (stem for stem in all_stems if normalize_quotes(stem) == norm_target or normalize_quotes(stem).startswith(norm_target)),
            None,
        )
        if matched_stem:
            quote_mismatches.append({"link": link, "actual_stem": matched_stem})
        else:
            missing.append(link)

    return {
        "total": len(links),
        "resolved": resolved,
        "quote_mismatches": quote_mismatches,
        "missing": missing,
    }


def _collect_local_assets(draft_text: str, workspace_root: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for m in MD_IMAGE_RE.finditer(draft_text):
        raw_ref = m.group(2).strip()
        if raw_ref.startswith(("http://", "https://")) or raw_ref in seen:
            continue
        cand = Path(raw_ref)
        if not cand.is_absolute():
            cand = (workspace_root / raw_ref).resolve()
        if cand.exists() and cand.is_file():
            found.append((raw_ref, cand))
            seen.add(raw_ref)
    for m in WIKI_IMAGE_RE.finditer(draft_text):
        raw_ref = m.group(1).strip()
        if raw_ref in seen or Path(raw_ref).suffix.lower() not in IMAGE_EXTS:
            continue
        for base in (workspace_root, workspace_root / "output", workspace_root / "media"):
            cand = (base / raw_ref).resolve()
            if cand.exists() and cand.is_file():
                found.append((raw_ref, cand))
                seen.add(raw_ref)
                break
    return found


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def detect_vault_root_from_target(target_path: Path) -> tuple[Path | None, str | None]:
    """Walk upward from ``target_path`` to detect nearest Obsidian Vault (`.obsidian/` first, then `.git`)."""
    resolved = target_path.expanduser().resolve()
    start = resolved if resolved.is_dir() else resolved.parent
    ancestors = [start, *start.parents]
    for cand in ancestors:
        if (cand / ".obsidian").is_dir():
            return cand, "auto_detected:.obsidian"
    for cand in ancestors:
        if (cand / ".git").exists():
            return cand, "auto_detected:.git"
    return None, None


class ObsidianGitSink(StorageSink):
    """Publishes notes into an Obsidian Vault with Vault-root assets, wikilink checks, and safe Git staging."""

    name = "obsidian-git"

    def _resolve_vault_root(
        self,
        *,
        target_override: str | None = None,
        vault_override: str | None = None,
    ) -> tuple[Path, str]:
        if vault_override:
            p = expand_path(vault_override)
            if not p.exists():
                raise ConfigOrAuthError(
                    f"Specified Obsidian vault path does not exist: {p}",
                    code="OBSIDIAN_VAULT_MISSING",
                    suggested_action="Verify the directory exists or pass a valid `--vault <path>` / `--target <abs_path>`.",
                )
            return p.resolve(), "cli:--vault"

        cfg_raw = self.config.get("storage", "obsidian", "vault_path")
        cfg_vault: Path | None = None
        if cfg_raw:
            p = expand_path(cfg_raw)
            if p.exists():
                cfg_vault = p.resolve()

        if target_override:
            tpath = expand_path(target_override)
            if tpath.is_absolute():
                tresolved = tpath.resolve()
                if cfg_vault is not None and _is_subpath(tresolved, cfg_vault):
                    return cfg_vault, "config"
                detected, source = detect_vault_root_from_target(tresolved)
                if detected is not None and source is not None:
                    return detected, source
                if cfg_vault is not None:
                    raise ConfigOrAuthError(
                        f"Target path {tresolved} is outside configured vault {cfg_vault}, "
                        "and no `.obsidian/` or `.git/` ancestor was found.",
                        code="TARGET_OUTSIDE_VAULT",
                        suggested_action="Pass `--vault <vault_root>`, move `--target` inside a Vault, or use `--sink local-md`.",
                    )
                raise ConfigOrAuthError(
                    f"Could not detect an Obsidian Vault (`.obsidian/` or `.git/`) above target path: {tresolved}",
                    code="OBSIDIAN_VAULT_NOT_CONFIGURED",
                    suggested_action="Pass `--vault <vault_root>`, ensure an ancestor contains `.obsidian/` or `.git/`, or use `--sink local-md`.",
                )

        if cfg_raw:
            p = expand_path(cfg_raw)
            if not p.exists():
                raise ConfigOrAuthError(
                    f"Configured Obsidian vault path does not exist: {p}",
                    code="OBSIDIAN_VAULT_MISSING",
                    suggested_action="Check `LN_OBSIDIAN_VAULT` or pass `--vault <path>` / `--target <abs_path>` explicitly.",
                )
            return p.resolve(), "config"

        raise ConfigOrAuthError(
            "Obsidian sink needs a Vault root: pass an absolute `--target` inside a Vault, pass `--vault <path>`, or set `LN_OBSIDIAN_VAULT`.",
            code="OBSIDIAN_VAULT_NOT_CONFIGURED",
            suggested_action=(
                "Pass `--target <abs_path>` (auto-detects `.obsidian/` or `.git/`), pass `--vault <vault_root>`, "
                "or switch to `--sink local-md --output-dir <dir>`."
            ),
        )

    def plan_publish(
        self,
        workspace: Workspace,
        *,
        target_override: str | None = None,
        title_override: str | None = None,
        author_override: str | None = None,
        vault_override: str | None = None,
    ) -> PublishPlan:
        draft = workspace.draft_path
        if not draft.exists():
            raise GateFailedError(
                f"Draft does not exist: {draft}",
                code="MISSING_DRAFT",
                suggested_action=f'Run `ln_cli.py assemble "{workspace.root}"` first to generate `output/draft.md`.',
            )

        vault, vault_source = self._resolve_vault_root(
            target_override=target_override,
            vault_override=vault_override,
        )
        notes_subdir = str(self.config.get("storage", "obsidian", "notes_subdir", default="学习笔记"))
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
        author_dir = sanitize_filename(resolved_author or "未分类")
        title_stem = sanitize_filename(resolved_title)

        if target_override:
            target_path = expand_path(target_override)
            if not target_path.is_absolute():
                target_path = (vault / target_path).resolve()
            else:
                target_path = target_path.resolve()
            if target_path.is_dir():
                target_path = (target_path / f"{title_stem}.md").resolve()
        else:
            target_path = (vault / notes_subdir / author_dir / f"{title_stem}.md").resolve()

        if not _is_subpath(target_path, vault):
            raise ConfigOrAuthError(
                f"Target path {target_path} is outside Obsidian vault {vault}.",
                code="TARGET_OUTSIDE_VAULT",
                suggested_action="Pass a matching `--vault <path>` containing `--target`, or use `--sink local-md`.",
            )

        asset_stem = sanitize_filename(target_path.stem)
        assets_dir = (target_path.parent / "assets" / asset_stem).resolve()
        asset_pairs = _collect_local_assets(draft_text, workspace.root)

        transfers: list[dict[str, str]] = []
        for raw_ref, src_path in asset_pairs:
            dest = assets_dir / src_path.name
            vault_rel = dest.relative_to(vault).as_posix()
            transfers.append(
                {
                    "raw_ref": raw_ref,
                    "src": str(src_path),
                    "dest": str(dest),
                    "vault_rel": vault_rel,
                }
            )

        # Discover sibling notes in author directory via direct filesystem scan (never basename-only glob)
        related: list[str] = []
        if target_path.parent.exists():
            related = sorted(
                p.stem for p in target_path.parent.glob("*.md") if p.resolve() != target_path
            )

        warnings: list[str] = []
        if target_path.exists():
            warnings.append(f"Target note already exists and will be overwritten: {target_path}")

        return PublishPlan(
            sink=self.name,
            target_path=str(target_path),
            assets_dir=str(assets_dir),
            asset_transfers=transfers,
            existing_target=target_path.exists(),
            related_notes=related,
            warnings=warnings,
            extra={
                "vault_root": str(vault),
                "vault_source": vault_source,
                "author": resolved_author,
                "author_dir": author_dir,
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
        vault = Path(plan.extra["vault_root"])
        target_path = Path(plan.target_path)
        text = workspace.draft_path.read_text(encoding="utf-8")

        # 1. Copy assets and rewrite to Vault-root wiki embeds
        copied_assets: list[str] = []
        for item in plan.asset_transfers:
            src = Path(item["src"])
            dest = Path(item["dest"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            copied_assets.append(str(dest))
            raw_ref = item["raw_ref"]
            vault_rel = item["vault_rel"]
            # Rewrite both Markdown image links and relative wiki embeds
            text = re.sub(
                rf"!\[[^\]]*\]\({re.escape(raw_ref)}\)",
                f"![[{vault_rel}]]",
                text,
            )
            text = text.replace(f"![[{raw_ref}]]", f"![[{vault_rel}]]")

        # 2. Strip draft markers strictly on this published copy (never touch existing notes!)
        text = strip_draft_markers_linewise(text)

        # 3. Write atomically
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = target_path.with_suffix(".md.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target_path)

        # 4. Readback & post-publish verification
        readback = target_path.read_text(encoding="utf-8")
        warnings = list(plan.warnings)
        if "/tmp/" in readback:
            warnings.append("Published note still contains `/tmp/` substring; inspect image links.")
        wikilink_checks = check_obsidian_wikilinks(readback, vault)
        if wikilink_checks["quote_mismatches"]:
            warnings.append(
                f"Found {len(wikilink_checks['quote_mismatches'])} wikilink quote-style mismatch(es) (straight vs curved quotes)."
            )
        if wikilink_checks["missing"]:
            warnings.append(f"Unresolved wikilinks: {', '.join(wikilink_checks['missing'][:5])}")

        # 5. Optional whitelist-only Git commit & push (strictly excludes .obsidian/)
        commit_hash: str | None = None
        pushed = False
        if push and not commit:
            warnings.append("`--push` requires `--commit`; skipped git push.")
        if commit and not (vault / ".git").exists():
            warnings.append(f"Vault `{vault}` is not a Git repository (missing `.git`); skipped git commit.")
        elif commit and (vault / ".git").exists():
            rel_paths = [str(target_path.relative_to(vault))] + [
                str(Path(a).relative_to(vault)) for a in copied_assets
            ]
            run_cmd(["git", "add", "--", *rel_paths], cwd=vault)
            author = plan.extra.get("author", "")
            title = plan.extra.get("title", target_path.stem)
            msg = f"新增笔记：{title}（{author}）" if author else f"新增笔记：{title}"
            c_res = run_cmd(["git", "commit", "-m", msg, "--", *rel_paths], cwd=vault)
            if c_res.returncode == 0:
                rev = run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=vault)
                commit_hash = rev.stdout.strip() or None
                if push:
                    p_res = run_cmd(["git", "push"], cwd=vault, timeout_sec=120)
                    pushed = p_res.returncode == 0
                    if not pushed:
                        warnings.append(f"git push failed: {p_res.stderr.strip()[:160]}")
            else:
                warnings.append(f"git commit skipped/failed: {(c_res.stderr or c_res.stdout).strip()[:160]}")

        workspace.record_stage(
            "publish",
            "done",
            artifact_path=target_path,
            artifact_key="published_note",
            details={"sink": self.name, "assets": len(copied_assets), "commit": commit_hash},
        )
        return PublishResult(
            sink=self.name,
            target_path=str(target_path),
            copied_assets=copied_assets,
            wikilink_checks=wikilink_checks,
            git_commit=commit_hash,
            git_pushed=pushed,
            verified=target_path.exists() and len(readback) > 0,
            warnings=warnings,
        )
