"""API routes for content recommendations."""

from fastapi import APIRouter, HTTPException

from app.models.schemas import RecommendationResponse, DocumentOut
from app.services.recommendation_service import recommend_related

router = APIRouter()


@router.get("/{doc_id}", response_model=RecommendationResponse)
def get_recommendations(doc_id: str, top_k: int = 3):
    """Recommend documents related to the given document."""
    try:
        related = recommend_related(doc_id, top_k=top_k)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    docs_out = [
        DocumentOut(
            id=r["id"], title=r["title"], source=r["source"],
            num_chunks=r["num_chunks"], created_at=r["created_at"],
        )
        for r in related
    ]
    return RecommendationResponse(document_id=doc_id, recommended=docs_out)
