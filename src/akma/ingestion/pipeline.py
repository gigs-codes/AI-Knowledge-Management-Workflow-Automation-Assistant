"""End-to-end ingestion: load -> chunk -> embed -> index, with persistence."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document

from ..config import Settings, get_settings
from ..embeddings import build_embeddings
from ..embeddings.base import Embeddings
from ..vectorstore import VectorStore
from .chunking import chunk_documents
from .loaders import load_directory, load_file


class IngestionPipeline:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        embeddings: Optional[Embeddings] = None,
        store: Optional[VectorStore] = None,
    ):
        self.settings = settings or get_settings()
        self.embeddings = embeddings or build_embeddings(self.settings)
        self.store = store or VectorStore()

    def _index(self, chunks: List[Document]) -> int:
        if not chunks:
            return 0
        vectors = self.embeddings.embed_documents([c.page_content for c in chunks])
        ids = [c.metadata["chunk_id"] for c in chunks]
        texts = [c.page_content for c in chunks]
        metas = [c.metadata for c in chunks]
        self.store.add(ids, vectors, texts, metas)
        return len(chunks)

    def ingest_documents(self, documents: List[Document]) -> int:
        chunks = chunk_documents(
            documents, self.settings.chunk_size, self.settings.chunk_overlap
        )
        return self._index(chunks)

    def ingest_file(self, path: str | Path) -> int:
        return self.ingest_documents(load_file(path))

    def ingest_directory(self, directory: str | Path) -> int:
        return self.ingest_documents(load_directory(directory))

    def persist(self, directory: Optional[str | Path] = None) -> Path:
        directory = Path(directory or self.settings.index_dir)
        self.store.save(directory)
        return directory

    @classmethod
    def load(
        cls,
        directory: str | Path,
        settings: Optional[Settings] = None,
    ) -> "IngestionPipeline":
        settings = settings or get_settings()
        store = VectorStore.load(directory)
        return cls(settings=settings, store=store)
