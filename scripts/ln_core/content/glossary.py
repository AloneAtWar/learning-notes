"""External ASR glossary & ad-keyword loader (Single Source of Truth for Prompts & Auditor)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import AppConfig, load_structured_file
from ..errors import ConfigOrAuthError


@dataclass
class Glossary:
    name: str = "empty"
    aliases: dict[str, str] = field(default_factory=dict)
    ad_keywords: list[str] = field(default_factory=list)
    preserve_as_is: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    source_paths: list[str] = field(default_factory=list)

    def merge(self, other: "Glossary") -> "Glossary":
        return Glossary(
            name=f"{self.name}+{other.name}" if self.name != "empty" else other.name,
            aliases={**self.aliases, **other.aliases},
            ad_keywords=list(dict.fromkeys([*self.ad_keywords, *other.ad_keywords])),
            preserve_as_is=list(dict.fromkeys([*self.preserve_as_is, *other.preserve_as_is])),
            notes=list(dict.fromkeys([*self.notes, *other.notes])),
            source_paths=[*self.source_paths, *other.source_paths],
        )

    def render_prompt_block(self) -> str:
        if not (self.aliases or self.ad_keywords or self.preserve_as_is or self.notes):
            return ""
        lines = [f"### 领域词表与已核专名（{self.name}）"]
        if self.aliases:
            pairs = "、".join(f"`{k}`→**{v}**" for k, v in self.aliases.items())
            lines.append(f"- **ASR 纠错映射**：{pairs}")
        if self.preserve_as_is:
            lines.append("- **已确认原样保留（不要误改）**：" + "、".join(self.preserve_as_is))
        if self.ad_keywords:
            lines.append("- **已知广告关键词（确认属商务推广区间后一并删除）**：" + "、".join(self.ad_keywords))
        for note in self.notes:
            lines.append(f"- {note}")
        return "\n".join(lines)


def _from_dict(data: dict[str, Any], *, name: str, path: Path) -> Glossary:
    raw_aliases = data.get("aliases") or {}
    aliases = {str(k): str(v) for k, v in raw_aliases.items()} if isinstance(raw_aliases, dict) else {}
    return Glossary(
        name=str(data.get("name") or name),
        aliases=aliases,
        ad_keywords=[str(x) for x in (data.get("ad_keywords") or [])],
        preserve_as_is=[str(x) for x in (data.get("preserve_as_is") or [])],
        notes=[str(x) for x in (data.get("notes") or [])],
        source_paths=[str(path)],
    )


def glossary_short_name(path: Path) -> str:
    """Derive CLI-friendly short glossary name (e.g. `domain.example.yaml` -> `domain`)."""
    name = path.name
    for suffix in (".example.yaml", ".example.yml", ".example.json", ".yaml", ".yml", ".json"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def resolve_glossary_path(ref: str, config: AppConfig) -> Path | None:
    p = Path(ref).expanduser()
    if p.exists() and p.is_file():
        return p.resolve()
    for directory in config.glossary_dirs():
        for candidate in (
            directory / ref,
            directory / f"{ref}.yaml",
            directory / f"{ref}.yml",
            directory / f"{ref}.json",
            directory / f"{ref}.example.yaml",
            directory / f"{ref}.example.yml",
            directory / f"{ref}.example.json",
        ):
            if candidate.exists() and candidate.is_file():
                return candidate.resolve()
    return None


def load_glossaries(refs: list[str] | None, config: AppConfig, *, strict: bool = True) -> Glossary:
    combined = Glossary()
    for ref in refs or []:
        if not ref:
            continue
        path = resolve_glossary_path(ref, config)
        if path is None:
            if strict:
                raise ConfigOrAuthError(
                    f"Glossary not found: '{ref}'.",
                    code="GLOSSARY_NOT_FOUND",
                    suggested_action="Run `ln_cli.py plugins` to list available glossary names, or pass a valid .yaml/.json file path.",
                )
            continue
        data = load_structured_file(path)
        combined = combined.merge(_from_dict(data, name=glossary_short_name(path), path=path))
    return combined
