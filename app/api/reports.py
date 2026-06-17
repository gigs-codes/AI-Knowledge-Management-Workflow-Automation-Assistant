"""API routes for report generation."""

from fastapi import APIRouter

from app.models.schemas import ReportRequest, ReportResponse
from app.services.report_service import generate_report

router = APIRouter()


@router.post("/generate", response_model=ReportResponse)
def generate(request: ReportRequest):
    """Generate a knowledge base report, optionally scoped to a topic."""
    report = generate_report(topic=request.topic)
    return ReportResponse(**report)
