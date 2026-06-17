"""Document processing service.

Handles extracting text from uploaded files (txt, md, pdf, docx) and
storing them in the knowledge base via the DocumentStore.
"""

from pathlib import Path
from typing import Optional, List

from app.core.store import store


def extract_text(file_path: Path) -> str:
    """Extract plain text from a supported file type."""
    suffix = file_path.suffix.lower()

    if suffix in (".txt", ".md"):
        return file_path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(file_path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if suffix == ".docx":
        import docx
        d = docx.Document(str(file_path))
        return "\n".join(p.text for p in d.paragraphs)

    raise ValueError(f"Unsupported file type: {suffix}")


def ingest_file(file_path: Path, title: Optional[str] = None, tags: Optional[List[str]] = None) -> dict:
    text = extract_text(file_path)
    doc_title = title or file_path.stem
    doc = store.add_document(title=doc_title, source=file_path.name, text=text, tags=tags)
    return doc


def ingest_raw_text(title: str, text: str, tags: Optional[List[str]] = None) -> dict:
    doc = store.add_document(title=title, source="manual_entry", text=text, tags=tags)
    return doc
