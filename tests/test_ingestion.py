"""Loaders and chunking."""

from pathlib import Path

from akma.ingestion import chunk_documents, load_directory, load_file
from langchain_core.documents import Document


def test_load_markdown(tmp_path):
    p = tmp_path / "doc.md"
    p.write_text("# My Title\n\nSome body text about retrieval.", encoding="utf-8")
    docs = load_file(p)
    assert len(docs) == 1
    assert docs[0].metadata["title"] == "My Title"
    assert docs[0].metadata["file_type"] == "md"


def test_chunking_preserves_metadata_and_ids():
    doc = Document(page_content="para one. " * 200, metadata={"source": "s.md", "title": "T"})
    chunks = chunk_documents([doc], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.metadata["title"] == "T" for c in chunks)
    assert all("chunk_id" in c.metadata for c in chunks)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_load_directory(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nalpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta text", encoding="utf-8")
    (tmp_path / "ignore.bin").write_bytes(b"\x00\x01")
    docs = load_directory(tmp_path)
    assert len(docs) == 2
