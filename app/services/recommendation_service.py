"""Recommendation service.

Recommends related documents for a given document using TF-IDF
cosine similarity between full document texts (a simple but
effective content-based recommender for a small knowledge base).
"""

from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.core.store import store


def recommend_related(document_id: str, top_k: int = 3) -> List[dict]:
    target = store.get(document_id)
    if not target:
        raise ValueError(f"Document '{document_id}' not found")

    docs = store.list_documents()
    if len(docs) < 2:
        return []

    ids = [d["id"] for d in docs]
    texts = [d["full_text"] for d in docs]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)

    target_idx = ids.index(document_id)
    sims = cosine_similarity(tfidf_matrix[target_idx], tfidf_matrix).flatten()

    ranked = sorted(
        [(score, doc) for score, doc, doc_id in zip(sims, docs, ids) if doc_id != document_id],
        key=lambda x: x[0],
        reverse=True,
    )

    recommendations = []
    for score, doc in ranked[:top_k]:
        if score <= 0:
            continue
        recommendations.append({
            "id": doc["id"],
            "title": doc["title"],
            "source": doc["source"],
            "num_chunks": len(doc["chunks"]),
            "created_at": doc["created_at"],
            "similarity": round(float(score), 4),
        })
    return recommendations
