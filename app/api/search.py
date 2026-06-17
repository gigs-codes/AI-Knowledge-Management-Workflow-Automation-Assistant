"""API routes for search and RAG-based question answering."""

from fastapi import APIRouter

from app.models.schemas import SearchQuery, SearchResponse, RetrievedChunk
from app.services.rag_service import answer_query

router = APIRouter()


@router.post("/", response_model=SearchResponse)
def search(query: SearchQuery):
    """Run a retrieval-augmented query against the knowledge base."""
    result = answer_query(query.query, top_k=query.top_k)
    sources = [
        RetrievedChunk(
            document_id=c["document_id"],
            document_title=c["document_title"],
            chunk_id=c["chunk_id"],
            text=c["text"],
            score=c["score"],
        )
        for c in result["sources"]
    ]
    return SearchResponse(query=result["query"], answer=result["answer"], sources=sources)
