"""
AI Knowledge Management & Workflow Automation Assistant
---------------------------------------------------------
Entry point for the FastAPI backend. Wires together the modular
services (ingestion, retrieval/RAG, reporting, recommendations)
behind a clean REST API.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import documents, search, reports, recommendations, workflows

app = FastAPI(
    title="AI Knowledge Management & Workflow Automation Assistant",
    description=(
        "An AI-powered system for ingesting documents, retrieving knowledge "
        "with RAG, generating reports, recommending related content, and "
        "automating simple knowledge workflows."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router, prefix="/api/documents", tags=["Documents"])
app.include_router(search.router, prefix="/api/search", tags=["Search & RAG"])
app.include_router(reports.router, prefix="/api/reports", tags=["Reporting"])
app.include_router(recommendations.router, prefix="/api/recommendations", tags=["Recommendations"])
app.include_router(workflows.router, prefix="/api/workflows", tags=["Workflow Automation"])


@app.get("/", tags=["Health"])
def root():
    return {
        "status": "ok",
        "service": "AI Knowledge Management & Workflow Automation Assistant",
        "docs": "/docs",
    }
