"""Embedding backend protocol (mirrors the LangChain Embeddings interface)."""

from __future__ import annotations

from typing import List, Protocol, runtime_checkable


@runtime_checkable
class Embeddings(Protocol):
    """Minimal embeddings interface: embed documents and queries to vectors."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        ...

    def embed_query(self, text: str) -> List[float]:
        ...
