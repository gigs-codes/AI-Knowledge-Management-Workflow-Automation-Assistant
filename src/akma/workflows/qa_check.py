"""Quality-assurance workflow: document checks + RAG evaluation.

Two kinds of QA, supporting the "quality assurance and continuous improvement"
goal:

* :func:`check_document` - lints a Markdown document for completeness (title,
  required sections), unresolved ``TODO`` markers and obviously broken links.
* :class:`RAGEvaluator` - measures retrieval quality (hit-rate@k) against a
  small labelled set and answer **groundedness** (every ``[n]`` citation in an
  answer must point to a passage that was actually retrieved).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..rag import RAGPipeline

_TODO_RE = re.compile(r"\b(TODO|FIXME|TBD|XXX)\b")
_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_CITATION_RE = re.compile(r"\[(\d+)\]")


def check_document(
    text: str, required_sections: Optional[List[str]] = None
) -> Dict[str, Any]:
    issues: List[str] = []

    if not re.search(r"^#\s+.+", text, flags=re.M):
        issues.append("Missing a top-level title (# Heading).")

    first_para = text.strip().split("\n\n")[1:2]
    if not first_para:
        issues.append("Missing a summary paragraph after the title.")

    headings = set(re.findall(r"^#{1,6}\s+(.*)", text, flags=re.M))
    headings_lower = {h.lower().strip() for h in headings}
    for section in required_sections or []:
        if section.lower() not in headings_lower:
            issues.append(f"Missing required section: '{section}'.")

    todos = _TODO_RE.findall(text)
    if todos:
        issues.append(f"Contains {len(todos)} unresolved marker(s): {set(todos)}.")

    for url in _MD_LINK_RE.findall(text):
        if url.strip() in ("", "#") or url.strip().startswith("TODO"):
            issues.append(f"Broken or placeholder link: '{url}'.")

    words = len(re.findall(r"\w+", text))
    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "word_count": words,
        "heading_count": len(headings),
    }


@dataclass
class RAGEvaluator:
    """Evaluate a RAG pipeline on labelled (question -> expected source) pairs."""

    pipeline: RAGPipeline

    def hit_rate_at_k(self, eval_set: List[Dict[str, str]], k: int = 4) -> Dict[str, Any]:
        """Fraction of questions whose expected source appears in top-k retrieval."""
        hits = 0
        details = []
        for item in eval_set:
            docs = self.pipeline.retriever.invoke(item["question"])[:k]
            sources = [d.metadata.get("source", "") for d in docs]
            titles = [d.metadata.get("title", "") for d in docs]
            expected = item["expected_source"].lower()
            hit = any(expected in (s or "").lower() or expected in (t or "").lower()
                      for s, t in zip(sources, titles))
            hits += int(hit)
            details.append({"question": item["question"], "hit": hit, "retrieved": titles})
        return {
            "hit_rate_at_k": hits / max(1, len(eval_set)),
            "k": k,
            "n": len(eval_set),
            "details": details,
        }

    def groundedness(self, question: str) -> Dict[str, Any]:
        """Check that every citation in the answer maps to a retrieved passage."""
        ans = self.pipeline.answer(question)
        cited = {int(n) for n in _CITATION_RE.findall(ans.answer)}
        valid = {s["citation"] for s in ans.sources}
        invalid = sorted(cited - valid)
        return {
            "question": question,
            "answer": ans.answer,
            "cited": sorted(cited),
            "valid_citations": sorted(valid),
            "invalid_citations": invalid,
            "grounded": len(invalid) == 0 and len(cited) > 0,
        }
