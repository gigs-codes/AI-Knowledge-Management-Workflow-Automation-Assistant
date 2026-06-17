"""Reporting service.

Generates a lightweight summary report either over the whole
knowledge base or scoped to a topic/query, plus simple usage stats.
"""

from datetime import datetime, timezone
from collections import Counter

from app.core.store import store
from app.services.rag_service import retrieve, answer_query


def _basic_stats() -> dict:
    docs = store.list_documents()
    total_chunks = sum(len(d["chunks"]) for d in docs)
    tag_counter = Counter(tag for d in docs for tag in d.get("tags", []))
    return {
        "total_documents": len(docs),
        "total_chunks": total_chunks,
        "top_tags": dict(tag_counter.most_common(5)),
    }


def generate_report(topic: str = None) -> dict:
    stats = _basic_stats()
    generated_at = datetime.now(timezone.utc).isoformat()

    if topic:
        rag_result = answer_query(topic, top_k=8)
        key_docs = sorted({c["document_title"] for c in rag_result["sources"]})
        summary = (
            f"Report scoped to topic: '{topic}'.\n\n{rag_result['answer']}"
        )
        title = f"Knowledge Report: {topic}"
    else:
        docs = store.list_documents()
        key_docs = [d["title"] for d in docs]
        if docs:
            preview = "\n".join(f"- {d['title']} ({len(d['chunks'])} chunks)" for d in docs[:10])
            summary = (
                f"The knowledge base currently contains {stats['total_documents']} document(s) "
                f"and {stats['total_chunks']} indexed chunk(s). Recent/known documents include:\n{preview}"
            )
        else:
            summary = "The knowledge base is currently empty. Ingest documents to generate insights."
        title = "Knowledge Base Overview Report"

    return {
        "title": title,
        "generated_at": generated_at,
        "summary": summary,
        "key_documents": key_docs,
        "stats": stats,
    }
