"""API routes for document ingestion and management."""

from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from app.core.store import store
from app.core.config import UPLOAD_DIR
from app.services.document_service import ingest_file, ingest_raw_text
from app.models.schemas import DocumentOut, IngestResponse

router = APIRouter()


def _to_out(doc: dict) -> DocumentOut:
    return DocumentOut(
        id=doc["id"],
        title=doc["title"],
        source=doc["source"],
        num_chunks=len(doc["chunks"]),
        created_at=doc["created_at"],
    )


@router.post("/upload", response_model=IngestResponse)
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
):
    """Upload a file (.txt, .md, .pdf, .docx) to be processed and indexed."""
    dest = UPLOAD_DIR / file.filename
    content = await file.read()
    dest.write_bytes(content)

    tag_list = [t.strip() for t in tags.split(",")] if tags else None
    try:
        doc = ingest_file(dest, title=title, tags=tag_list)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return IngestResponse(document=_to_out(doc), message="Document ingested and indexed successfully.")


@router.post("/text", response_model=IngestResponse)
async def add_text(title: str = Form(...), text: str = Form(...), tags: Optional[str] = Form(None)):
    """Add raw text content directly (no file) to the knowledge base."""
    tag_list = [t.strip() for t in tags.split(",")] if tags else None
    doc = ingest_raw_text(title=title, text=text, tags=tag_list)
    return IngestResponse(document=_to_out(doc), message="Text content ingested and indexed successfully.")


@router.get("/", response_model=List[DocumentOut])
def list_documents():
    return [_to_out(d) for d in store.list_documents()]


@router.get("/{doc_id}")
def get_document(doc_id: str):
    doc = store.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@router.delete("/{doc_id}")
def delete_document(doc_id: str):
    if not store.delete(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": f"Document {doc_id} deleted."}
