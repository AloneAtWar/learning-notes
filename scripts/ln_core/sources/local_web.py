"""Local file and Web page source adapters."""

from __future__ import annotations

import hashlib
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

from ..errors import ConfigOrAuthError, FallbackError, TransientError
from ..models import MediaMeta, TranscriptDoc, TranscriptSegment
from ..retry import RetryPolicy, run_with_retry
from ..subtitles.parsers import parse_subtitle_file
from .base import SourceAdapter

SUBTITLE_OR_TEXT_EXTS = {".srt", ".vtt", ".json", ".txt", ".md"}
LOCAL_MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm", ".mp3", ".m4a", ".wav", ".flac"}


class LocalFileAdapter(SourceAdapter):
    """Local media, subtitle, or plain-text transcript adapter."""

    name = "local"
    capabilities = frozenset({"meta", "subtitle", "local_media"})

    @classmethod
    def can_handle(cls, ref: str) -> bool:
        s = ref.strip()
        if s.lower().startswith(("http://", "https://", "baidu-netdisk:", "bdpan:", "baidupan:", "openlist:")):
            return False
        p = Path(s).expanduser()
        return p.exists()

    @classmethod
    def extract_source_id(cls, ref: str) -> str:
        p = Path(ref.strip()).expanduser().resolve()
        digest = hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:8]
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem)[:40].strip("_")
        return f"{stem}_{digest}" if stem else digest

    def fetch_meta(self, ref: str) -> MediaMeta:
        p = Path(ref.strip()).expanduser().resolve()
        if not p.exists():
            raise ConfigOrAuthError(
                f"Local path does not exist: {p}",
                code="LOCAL_NOT_FOUND",
                suggested_action="Verify that the local file or directory path exists and is readable.",
            )
        ext = p.suffix.lower()
        source_type = "video" if ext in LOCAL_MEDIA_EXTS else "text"
        return MediaMeta(
            source_id=self.extract_source_id(ref),
            platform=self.name,
            title=p.stem,
            url=str(p),
            source_type=source_type,
            capabilities=sorted(self.capabilities),
            extra={"local_path": str(p), "suffix": ext},
        )

    def fetch_subtitle(
        self,
        ref: str,
        *,
        lang: str = "zh",
        out_dir: Path | None = None,
    ) -> tuple[TranscriptDoc, Path | None]:
        p = Path(ref.strip()).expanduser().resolve()
        if p.suffix.lower() in SUBTITLE_OR_TEXT_EXTS:
            doc = parse_subtitle_file(p, language=lang, provider="local-file")
            return doc, p
        raise FallbackError(
            f"Local file {p.name} is a media file; use subtitle chain or ASR.",
            code="LOCAL_MEDIA_NO_INLINE_TEXT",
        )

    def download_media(self, ref: str, out_dir: Path, **kwargs) -> list[Path]:
        p = Path(ref.strip()).expanduser().resolve()
        if p.is_file() and p.suffix.lower() in LOCAL_MEDIA_EXTS:
            return [p]
        if p.is_dir():
            files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in LOCAL_MEDIA_EXTS)
            if files:
                return files
        raise FallbackError(f"No local media file at {p}", code="LOCAL_MEDIA_MISSING")


class _SimpleHTMLTextExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header"}
    BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "li", "blockquote", "div", "article", "section", "br"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self._buf: list[str] = []
        self.blocks: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in self.BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in self.BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth == 0:
            self._buf.append(data)

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf.clear()
        if text:
            self.blocks.append(text)

    @property
    def title(self) -> str:
        return re.sub(r"\s+", " ", "".join(self.title_parts)).strip()


class WebPageAdapter(SourceAdapter):
    """Generic HTTP/HTTPS web article adapter."""

    name = "web"
    capabilities = frozenset({"meta", "subtitle"})

    @classmethod
    def can_handle(cls, ref: str) -> bool:
        s = ref.strip().lower()
        return s.startswith("http://") or s.startswith("https://")

    @classmethod
    def extract_source_id(cls, ref: str) -> str:
        parsed = urlparse(ref.strip())
        host = re.sub(r"[^A-Za-z0-9]+", "_", parsed.netloc)[:24]
        digest = hashlib.sha1(ref.strip().encode("utf-8")).hexdigest()[:10]
        return f"{host}_{digest}"

    def _fetch_html(self, url: str) -> str:
        retry_policy = RetryPolicy.from_dict(self.config.get("retry"))

        def _get() -> str:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; learning-notes/1.0)"},
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    charset = resp.headers.get_content_charset() or "utf-8"
                    return resp.read().decode(charset, errors="replace")
            except Exception as exc:
                raise TransientError(
                    f"Failed to fetch web page {url}: {exc}",
                    code="WEB_FETCH_FAILED",
                    suggested_action="Verify the URL is reachable without login/anti-bot walls, or save the page text locally and pass the local file path.",
                ) from exc

        return run_with_retry(_get, policy=retry_policy, operation="web:fetch", logger=self.logger)

    def fetch_meta(self, ref: str) -> MediaMeta:
        html = self._fetch_html(ref.strip())
        parser = _SimpleHTMLTextExtractor()
        parser.feed(html)
        parser._flush()
        title = parser.title or self.extract_source_id(ref)
        return MediaMeta(
            source_id=self.extract_source_id(ref),
            platform=self.name,
            title=title,
            url=ref.strip(),
            source_type="web",
            capabilities=sorted(self.capabilities),
        )

    def fetch_subtitle(
        self,
        ref: str,
        *,
        lang: str = "zh",
        out_dir: Path | None = None,
    ) -> tuple[TranscriptDoc, Path | None]:
        html = self._fetch_html(ref.strip())
        parser = _SimpleHTMLTextExtractor()
        parser.feed(html)
        parser._flush()
        raw_path: Path | None = None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            raw_path = out_dir / "raw-web.txt"
            raw_path.write_text("\n\n".join(parser.blocks), encoding="utf-8")
        segments = [
            TranscriptSegment(id=idx, start_sec=0.0, end_sec=0.0, text=block)
            for idx, block in enumerate(parser.blocks, 1)
        ]
        if not segments:
            raise FallbackError(
                f"Web page {ref} yielded no readable text.",
                code="WEB_EMPTY",
                suggested_action="The page may require JS rendering or login; export the article as Markdown/text locally and pass that file path.",
            )
        return (
            TranscriptDoc(
                language=lang,
                origin="web",
                provider="web-html",
                segments=segments,
                needs_asr_review=False,
            ),
            raw_path,
        )
