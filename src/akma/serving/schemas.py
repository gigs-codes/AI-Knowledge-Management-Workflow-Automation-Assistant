"""Pydantic request/response schemas for the assistant API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    directory: Optional[str] = Field(None, description="Directory of docs to ingest.")
    text: Optional[str] = Field(None, description="Raw text to ingest directly.")
    title: Optional[str] = Field(None, description="Title for raw-text ingestion.")


class IngestResponse(BaseModel):
    chunks_indexed: int
    total_chunks: int


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = Field(None, ge=1, le=20)


class SourceItem(BaseModel):
    citation: int
    title: Optional[str] = None
    source: Optional[str] = None
    score: Optional[float] = None
    preview: Optional[str] = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceItem]
    retrieved: int


class SummarizeRequest(BaseModel):
    content: str
    style: str = "a 3-bullet TL;DR"


class SummarizeResponse(BaseModel):
    summary: str


class GenerateDocRequest(BaseModel):
    template: str = Field(..., description="design_doc | runbook | decision_record | meeting_notes")
    notes: str


class GenerateDocResponse(BaseModel):
    template: str
    document: str


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    embedding_provider: str
    documents_indexed: int
