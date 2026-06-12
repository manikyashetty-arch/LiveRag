"""
Pluggable document parsing for LiveRAG ingestion.

Converts files into plain text ready for ``LiveRAG.ingest()``:
    .txt / .md     — read as utf-8 (errors replaced)
    .html / .htm   — tags stripped via the stdlib html.parser
    .pdf           — via pypdf          (optional: pip install liverag[parse])
    .docx          — via python-docx    (optional: pip install liverag[parse])

The module itself imports with stdlib only; optional backends are imported
lazily so a missing dependency degrades to a clear, per-file error.
"""
from __future__ import annotations

import importlib.util
import logging
from html.parser import HTMLParser
from pathlib import Path

logger = logging.getLogger(__name__)


# ─── HTML TEXT EXTRACTION (stdlib) ───────────────────────────────────────────


class _HTMLTextExtractor(HTMLParser):
    """Collects visible text, skipping <script>/<style> contents."""

    _SKIP_TAGS = {"script", "style"}
    _BLOCK_TAGS = {
        "p", "div", "br", "li", "tr", "table",
        "h1", "h2", "h3", "h4", "h5", "h6",
        "section", "article", "header", "footer",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs):
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str):
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str):
        if self._skip_depth == 0 and data.strip():
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        # Collapse the block-tag newlines into clean paragraphs.
        lines = [line.strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


# ─── PER-FORMAT PARSERS ──────────────────────────────────────────────────────


def _parse_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _parse_html(path: Path) -> str:
    extractor = _HTMLTextExtractor()
    extractor.feed(_parse_text(path))
    return extractor.get_text()


def _parse_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # lazy optional import
    except ImportError as exc:
        raise ImportError(
            "PDF parsing requires the 'pypdf' package — "
            "install it with: pip install liverag[parse]"
        ) from exc
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    text = "\n\n".join(p for p in pages if p)
    if not text:
        logger.warning("No extractable text in %s (scanned/image-only PDF?)", path)
    return text


def _parse_docx(path: Path) -> str:
    try:
        import docx  # lazy optional import (package name: python-docx)
    except ImportError as exc:
        raise ImportError(
            "DOCX parsing requires the 'python-docx' package — "
            "install it with: pip install liverag[parse]"
        ) from exc
    document = docx.Document(str(path))
    parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    # Include table cell text so tabular facts survive ingestion.
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


# ─── REGISTRY ────────────────────────────────────────────────────────────────

# extension -> (parser function, optional module needed at runtime or None)
_PARSERS: dict[str, tuple] = {
    ".txt": (_parse_text, None),
    ".md": (_parse_text, None),
    ".html": (_parse_html, None),
    ".htm": (_parse_html, None),
    ".pdf": (_parse_pdf, "pypdf"),
    ".docx": (_parse_docx, "docx"),
}


# ─── PUBLIC API ──────────────────────────────────────────────────────────────


def supported_extensions() -> list[str]:
    """Extensions parseable right now, given which optional deps import."""
    available = []
    for ext, (_fn, module_name) in _PARSERS.items():
        if module_name is None or importlib.util.find_spec(module_name) is not None:
            available.append(ext)
    return available


def parse_file(path: str | Path) -> str:
    """
    Parse a file into plain text ready for ingest.

    Raises:
        ValueError:  unsupported extension (message lists supported types).
        ImportError: a known type whose optional parser dependency is missing.
        OSError:     the file does not exist or cannot be read.
    """
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in _PARSERS:
        raise ValueError(
            f"Unsupported file type {ext or '(no extension)'!r} for {path.name} — "
            f"supported types: {', '.join(sorted(_PARSERS))}"
        )
    parser_fn, _module_name = _PARSERS[ext]
    logger.debug("Parsing %s with %s", path, parser_fn.__name__)
    return parser_fn(path)
