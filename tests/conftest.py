"""Shared fixtures: a small in-memory knowledge base and RAG pipeline."""

import pytest
from langchain_core.documents import Document

from akma.embeddings import LocalHashingEmbeddings
from akma.ingestion import IngestionPipeline
from akma.rag import RAGPipeline
from akma.vectorstore import VectorStore


SAMPLE_DOCS = [
    Document(page_content=(
        "# RAG Overview\n\nRetrieval augmented generation retrieves relevant "
        "passages from a knowledge base and passes them to a language model "
        "which then generates a grounded answer with citations."),
        metadata={"source": "rag.md", "title": "RAG Overview", "file_type": "md"}),
    Document(page_content=(
        "# Prompt Engineering\n\nTo reduce hallucination, instruct the model to "
        "answer only from supplied context and to say when the answer is absent. "
        "Lower temperature for factual tasks."),
        metadata={"source": "prompt.md", "title": "Prompt Engineering", "file_type": "md"}),
    Document(page_content=(
        "# LangChain\n\nLangChain provides loaders, splitters, retrievers and "
        "prompt templates. LCEL composes components with the pipe operator into "
        "chains that share a Runnable interface."),
        metadata={"source": "lc.md", "title": "LangChain", "file_type": "md"}),
]


@pytest.fixture
def ingestion():
    ing = IngestionPipeline(embeddings=LocalHashingEmbeddings(dim=512),
                            store=VectorStore())
    ing.ingest_documents(SAMPLE_DOCS)
    return ing


@pytest.fixture
def rag(ingestion):
    return RAGPipeline(store=ingestion.store,
                       embeddings=LocalHashingEmbeddings(dim=512))
