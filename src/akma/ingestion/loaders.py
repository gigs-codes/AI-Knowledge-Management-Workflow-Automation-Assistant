"""Load source files into LangChain ``Document`` objects with rich metadata.

Supports Markdown/text natively and PDF via ``pypdf``. Metadata captures the
source path, file type and (for Markdown) the nearest heading, which later
powers citations and content organisation.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from langchain_core.documents import Document

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".pdf"}


def load_file(path: str | Path) -> List[Document]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix in SUPPORTED_SUFFIXES:
        return _load_text(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def load_directory(directory: str | Path) -> List[Document]:
    directory = Path(directory)
    docs: List[Document] = []
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES:
            docs.extend(load_file(p))
    return docs


def _title_from_markdown(text: str, fallback: str) -> str:
    for line in text.splitlines():
        m = re.match(r"^#\s+(.*)", line.strip())
        if m:
            return m.group(1).strip()
    return fallback


def _load_text(path: Path) -> List[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    title = _title_from_markdown(text, path.stem) if path.suffix.lower() in {
        ".md", ".markdown"
    } else path.stem
    metadata = {
        "source": str(path),
        "file_name": path.name,
        "file_type": path.suffix.lower().lstrip("."),
        "title": title,
    }
    return [Document(page_content=text, metadata=metadata)]


def _load_pdf(path: Path) -> List[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs: List[Document] = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path),
                    "file_name": path.name,
                    "file_type": "pdf",
                    "title": path.stem,
                    "page": page_num + 1,
                },
            )
        )
    return docs
