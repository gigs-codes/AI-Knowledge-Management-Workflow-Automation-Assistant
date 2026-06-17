"""FastAPI serving layer for the AI Knowledge Management Assistant.

Exposes the RAG pipeline and the AI-assisted workflows over HTTP:

* ``GET  /health``          - status + active providers + index size.
* ``POST /ingest``          - index a directory or a raw text blob.
* ``POST /query``           - grounded RAG answer with cited sources.
* ``POST /summarize``       - summarise arbitrary content.
* ``POST /generate-doc``    - draft a standardised document from notes.
* ``GET  /organize``        - categorise + tag the current knowledge base.

State (the vector store) is held in a small app-level singleton that is loaded
from ``AKMA_INDEX_DIR`` on startup if a persisted index exists, and is seeded
from the sample knowledge base otherwise - so the API is useful immediately.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document

from ..config import get_settings
from ..ingestion import IngestionPipeline
from ..rag import RAGPipeline
from ..vectorstore import VectorStore
from ..workflows import ContentOrganizer, DocumentGenerator, Summarizer
from .schemas import (
    GenerateDocRequest,
    GenerateDocResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SummarizeRequest,
    SummarizeResponse,
)

app = FastAPI(
    title="AI Knowledge Management & Workflow Automation Assistant",
    description="RAG + LangChain assistant for knowledge retrieval and AI workflows.",
    version="0.1.0",
)


class AppState:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.ingestion = self._init_ingestion()
        self.rag = RAGPipeline(store=self.ingestion.store, settings=self.settings)

    def _init_ingestion(self) -> IngestionPipeline:
        index_dir = Path(self.settings.index_dir)
        if (index_dir / "records.jsonl").exists():
            return IngestionPipeline.load(index_dir, settings=self.settings)
        ing = IngestionPipeline(settings=self.settings)
        kb = Path(self.settings.knowledge_base_dir)
        if kb.exists():
            ing.ingest_directory(kb)
        return ing

    def refresh_rag(self) -> None:
        self.rag = RAGPipeline(store=self.ingestion.store, settings=self.settings)


state: Optional[AppState] = None


def get_state() -> AppState:
    global state
    if state is None:
        state = AppState()
    return state


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    st = get_state()
    return HealthResponse(
        status="ok",
        llm_provider=st.settings.llm_provider,
        embedding_provider=st.settings.embedding_provider,
        documents_indexed=len(st.ingestion.store),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    st = get_state()
    if req.directory:
        if not Path(req.directory).exists():
            raise HTTPException(404, f"Directory not found: {req.directory}")
        n = st.ingestion.ingest_directory(req.directory)
    elif req.text:
        doc = Document(
            page_content=req.text,
            metadata={"source": "api-upload", "title": req.title or "api-upload",
                      "file_type": "txt"},
        )
        n = st.ingestion.ingest_documents([doc])
    else:
        raise HTTPException(400, "Provide either 'directory' or 'text'.")
    st.refresh_rag()
    return IngestResponse(chunks_indexed=n, total_chunks=len(st.ingestion.store))


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    st = get_state()
    if req.top_k:
        st.rag.retriever.k = req.top_k
    ans = st.rag.answer(req.question)
    return QueryResponse(**ans.to_dict())


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest) -> SummarizeResponse:
    summary = Summarizer().summarize(req.content, style=req.style)
    return SummarizeResponse(summary=summary)


@app.post("/generate-doc", response_model=GenerateDocResponse)
def generate_doc(req: GenerateDocRequest) -> GenerateDocResponse:
    try:
        document = DocumentGenerator().generate(req.template, req.notes)
    except KeyError as exc:
        raise HTTPException(400, str(exc))
    return GenerateDocResponse(template=req.template, document=document)


@app.get("/organize")
def organize():
    st = get_state()
    docs = [
        Document(page_content=r.text, metadata=r.metadata)
        for r in st.ingestion.store.records
    ]
    # de-duplicate by source so we organise documents, not chunks
    seen, unique = set(), []
    for d in docs:
        src = d.metadata.get("source")
        if src not in seen:
            seen.add(src)
            unique.append(d)
    organized = ContentOrganizer().organize_collection(unique)
    return {"documents": organized, "index_markdown": ContentOrganizer.build_index(organized)}
