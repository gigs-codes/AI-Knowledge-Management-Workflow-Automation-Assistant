"""Pydantic schemas shared across the API layer."""

from typing import List, Optional
from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    title: str
    source: str
    num_chunks: int
    created_at: str


class IngestResponse(BaseModel):
    document: DocumentOut
    message: str


class SearchQuery(BaseModel):
    query: str = Field(..., description="Natural language question or search query")
    top_k: int = Field(5, description="Number of chunks to retrieve")


class RetrievedChunk(BaseModel):
    document_id: str
    document_title: str
    chunk_id: str
    text: str
    score: float


class SearchResponse(BaseModel):
    query: str
    answer: str
    sources: List[RetrievedChunk]


class ReportRequest(BaseModel):
    topic: Optional[str] = Field(
        None, description="Optional topic/query to scope the report. If omitted, summarizes the whole knowledge base."
    )


class ReportResponse(BaseModel):
    title: str
    generated_at: str
    summary: str
    key_documents: List[str]
    stats: dict


class RecommendationResponse(BaseModel):
    document_id: str
    recommended: List[DocumentOut]


class WorkflowRunRequest(BaseModel):
    workflow: str = Field(..., description="Name of workflow to run, e.g. 'auto_tag', 'digest'")
    params: Optional[dict] = None


class WorkflowRunResponse(BaseModel):
    workflow: str
    status: str
    result: dict
