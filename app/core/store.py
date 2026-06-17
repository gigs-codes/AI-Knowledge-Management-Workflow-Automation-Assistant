"""Lightweight document store.

Keeps document + chunk metadata in memory and persists it to a JSON
file so the knowledge base survives restarts, without requiring a
database server for this small project.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from app.core.config import INDEX_DIR, CHUNK_SIZE, CHUNK_OVERLAP

STORE_FILE = INDEX_DIR / "store.json"


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks for retrieval granularity."""
    text = " ".join(text.split())  # normalize whitespace
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start <= 0:
            break
    return chunks


class DocumentStore:
    """Simple persisted store: documents -> list of chunks."""

    def __init__(self):
        self.documents: Dict[str, dict] = {}
        self._load()

    def _load(self):
        if STORE_FILE.exists():
            with open(STORE_FILE, "r", encoding="utf-8") as f:
                self.documents = json.load(f)

    def _save(self):
        with open(STORE_FILE, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, indent=2)

    def add_document(self, title: str, source: str, text: str, tags: Optional[List[str]] = None) -> dict:
        doc_id = str(uuid.uuid4())[:8]
        chunks = chunk_text(text)
        doc = {
            "id": doc_id,
            "title": title,
            "source": source,
            "tags": tags or [],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "chunks": [
                {"chunk_id": f"{doc_id}-{i}", "text": c} for i, c in enumerate(chunks)
            ],
            "full_text": text,
        }
        self.documents[doc_id] = doc
        self._save()
        return doc

    def get(self, doc_id: str) -> Optional[dict]:
        return self.documents.get(doc_id)

    def list_documents(self) -> List[dict]:
        return list(self.documents.values())

    def all_chunks(self) -> List[dict]:
        """Flatten all chunks across documents, each tagged with its parent doc."""
        result = []
        for doc in self.documents.values():
            for chunk in doc["chunks"]:
                result.append({
                    "document_id": doc["id"],
                    "document_title": doc["title"],
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                })
        return result

    def delete(self, doc_id: str) -> bool:
        if doc_id in self.documents:
            del self.documents[doc_id]
            self._save()
            return True
        return False


# Singleton store instance shared across the app
store = DocumentStore()
