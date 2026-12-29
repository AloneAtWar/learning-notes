"""Content processing layer exports (prompt composition, chunking, assembly, audit)."""

from .assembler import assemble_workspace_draft, normalize_standalone_callouts, render_comments_section
from .auditor import audit_markdown_note, split_prose_and_callout_lines
from .chunker import ChunkMeta, chunk_transcript, discover_outline_ranges, parse_outline_ranges, prepare_chunks
from .coverage import audit_chunk_coverage, normalize_for_probe
from .glossary import Glossary, glossary_short_name, load_glossaries, resolve_glossary_path
from .profiles import ProfileBundle, PromptComposer
from .prompt_packets import PromptPacket, PromptPacketBuilder, StagePromptPlan, extract_related_notes_digest

__all__ = [
    "Glossary",
    "glossary_short_name",
    "load_glossaries",
    "resolve_glossary_path",
    "ProfileBundle",
    "PromptComposer",
    "ChunkMeta",
    "chunk_transcript",
    "discover_outline_ranges",
    "parse_outline_ranges",
    "prepare_chunks",
    "PromptPacket",
    "PromptPacketBuilder",
    "StagePromptPlan",
    "extract_related_notes_digest",
    "assemble_workspace_draft",
    "normalize_standalone_callouts",
    "render_comments_section",
    "audit_markdown_note",
    "split_prose_and_callout_lines",
    "audit_chunk_coverage",
    "normalize_for_probe",
]
