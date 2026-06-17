"""Retrieval-Augmented Generation (RAG) service.

Retrieval uses TF-IDF + cosine similarity (scikit-learn) so the
project runs fully offline with no external API key. If
ANTHROPIC_API_KEY is set, the generation step calls Claude to produce
a grounded natural-language answer from the retrieved chunks;
otherwise it falls back to extractive summarization of the top
chunks.
"""

from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.core.store import store
from app.core.config import ANTHROPIC_API_KEY, LLM_MODEL, DEFAULT_TOP_K


def retrieve(query: str, top_k: int = DEFAULT_TOP_K) -> List[dict]:
    """Return the top_k most relevant chunks for a query using TF-IDF similarity."""
    chunks = store.all_chunks()
    if not chunks:
        return []

    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus + [query])
    except ValueError:
        # Empty vocabulary (e.g. query/corpus only stop words)
        return []

    query_vec = tfidf_matrix[-1]
    doc_vecs = tfidf_matrix[:-1]
    scores = cosine_similarity(query_vec, doc_vecs).flatten()

    ranked: List[Tuple[float, dict]] = sorted(
        zip(scores, chunks), key=lambda x: x[0], reverse=True
    )
    results = []
    for score, chunk in ranked[:top_k]:
        if score <= 0:
            continue
        results.append({**chunk, "score": round(float(score), 4)})
    return results


def _extractive_answer(query: str, chunks: List[dict]) -> str:
    """Fallback answer generation: stitches together the most relevant snippets."""
    if not chunks:
        return (
            "No relevant information was found in the knowledge base for this query. "
            "Try ingesting more documents or rephrasing your question."
        )
    snippets = [f"- ({c['document_title']}) {c['text'][:280].strip()}..." for c in chunks[:3]]
    return (
        f"Based on the knowledge base, here is what's relevant to \"{query}\":\n\n"
        + "\n".join(snippets)
    )


def _llm_answer(query: str, chunks: List[dict]) -> str:
    """Optional: call Anthropic Claude to generate a grounded answer."""
    import anthropic

    context = "\n\n".join(
        f"[Source: {c['document_title']}]\n{c['text']}" for c in chunks
    )
    prompt = (
        "You are a knowledge management assistant. Answer the user's question "
        "using ONLY the context below. If the answer isn't in the context, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=LLM_MODEL,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def answer_query(query: str, top_k: int = DEFAULT_TOP_K) -> dict:
    chunks = retrieve(query, top_k=top_k)
    if ANTHROPIC_API_KEY:
        try:
            answer = _llm_answer(query, chunks)
        except Exception as e:  # graceful fallback if the API call fails
            answer = _extractive_answer(query, chunks) + f"\n\n(LLM call failed: {e})"
    else:
        answer = _extractive_answer(query, chunks)

    return {
        "query": query,
        "answer": answer,
        "sources": chunks,
    }
