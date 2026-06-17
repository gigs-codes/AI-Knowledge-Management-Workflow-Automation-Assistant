"""A LangChain ``BaseRetriever`` over the in-memory vector store.

Wrapping the store in the standard retriever interface means it composes with
any LangChain chain and can be swapped for a FAISS/Chroma retriever without
touching the RAG pipeline. Supports plain similarity and MMR (diversified)
retrieval, and stamps a 1-based ``citation`` index onto each returned document.
"""

from __future__ import annotations

from typing import Any, List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from ..embeddings.base import Embeddings
from ..vectorstore import VectorStore


class VectorStoreRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: VectorStore
    embeddings: Embeddings
    k: int = 4
    search_type: str = "similarity"  # or "mmr"
    fetch_k: int = 20
    lambda_mult: float = 0.5

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        qv = self.embeddings.embed_query(query)
        if self.search_type == "mmr":
            hits = self.store.max_marginal_relevance(
                qv, k=self.k, fetch_k=self.fetch_k, lambda_mult=self.lambda_mult
            )
        else:
            hits = self.store.search(qv, k=self.k)

        docs: List[Document] = []
        for i, (record, score) in enumerate(hits, start=1):
            meta = dict(record.metadata)
            meta["score"] = round(score, 4)
            meta["citation"] = i
            docs.append(Document(page_content=record.text, metadata=meta))
        return docs
