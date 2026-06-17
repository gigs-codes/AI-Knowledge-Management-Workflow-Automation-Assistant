"""Split documents into retrieval chunks, preserving source metadata.

Uses LangChain's ``RecursiveCharacterTextSplitter`` (paragraph -> sentence ->
word boundaries) and stamps each chunk with a stable id and its ordinal within
the source document, so retrieved chunks can be cited precisely.
"""

from __future__ import annotations

import hashlib
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks: List[Document] = []
    per_source_counter: dict[str, int] = {}
    for doc in documents:
        for piece in splitter.split_text(doc.page_content):
            source = doc.metadata.get("source", "unknown")
            ordinal = per_source_counter.get(source, 0)
            per_source_counter[source] = ordinal + 1
            meta = dict(doc.metadata)
            meta["chunk_index"] = ordinal
            uid = hashlib.md5(f"{source}:{ordinal}:{piece[:64]}".encode()).hexdigest()[:16]
            meta["chunk_id"] = uid
            chunks.append(Document(page_content=piece, metadata=meta))
    return chunks
