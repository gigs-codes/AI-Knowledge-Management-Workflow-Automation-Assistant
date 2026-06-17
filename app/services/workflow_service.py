"""Workflow automation service.

Provides a small set of automated, multi-step "workflows" that chain
together the document, search, report, and recommendation services
to automate common knowledge-management tasks.
"""

from collections import Counter
from typing import Optional

from app.core.store import store
from app.services.report_service import generate_report
from app.services.recommendation_service import recommend_related


STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "this", "that", "it", "as", "by", "be",
    "at", "from", "into", "their", "its", "has", "have", "had", "but",
}


def workflow_auto_tag(params: Optional[dict] = None) -> dict:
    """Automatically derive simple keyword tags for every document
    that doesn't have tags yet, based on word frequency."""
    updated = []
    for doc in store.list_documents():
        if doc.get("tags"):
            continue
        words = [w.lower().strip(".,!?;:()\"'") for w in doc["full_text"].split()]
        words = [w for w in words if w.isalpha() and len(w) > 3 and w not in STOPWORDS]
        top_words = [w for w, _ in Counter(words).most_common(5)]
        doc["tags"] = top_words
        updated.append({"document_id": doc["id"], "title": doc["title"], "tags": top_words})
    store._save()
    return {"documents_tagged": len(updated), "details": updated}


def workflow_digest(params: Optional[dict] = None) -> dict:
    """Generate a digest report summarizing the current state of the
    knowledge base — useful for a scheduled daily/weekly automation."""
    topic = (params or {}).get("topic")
    report = generate_report(topic=topic)
    return report


def workflow_related_links(params: Optional[dict] = None) -> dict:
    """For every document, automatically attach related-document
    recommendations — simulating an automated cross-linking workflow."""
    links = {}
    for doc in store.list_documents():
        related = recommend_related(doc["id"], top_k=3)
        links[doc["id"]] = {
            "title": doc["title"],
            "related": related,
        }
    return {"documents_processed": len(links), "links": links}


WORKFLOWS = {
    "auto_tag": workflow_auto_tag,
    "digest": workflow_digest,
    "related_links": workflow_related_links,
}


def run_workflow(name: str, params: Optional[dict] = None) -> dict:
    if name not in WORKFLOWS:
        raise ValueError(f"Unknown workflow '{name}'. Available: {list(WORKFLOWS.keys())}")
    return WORKFLOWS[name](params)
