"""Content-organisation workflow: auto-categorise and tag documents.

Uses the LLM when available; otherwise falls back to a transparent
keyword-rule classifier so the workflow still produces a useful taxonomy
offline. Builds a knowledge-base index (table of contents) for accessibility.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel

from ..llm import build_llm
from ..llm.fallback import ExtractiveFallbackLLM
from ..prompts import ORGANIZE_PROMPT

_CATEGORY_KEYWORDS = {
    "Architecture": ["architecture", "design", "system", "component", "pipeline"],
    "How-To": ["how to", "guideline", "steps", "tutorial", "procedure", "technique"],
    "Reference": ["reference", "api", "notes", "specification", "glossary"],
    "Process": ["process", "workflow", "standard", "quality", "review"],
    "Decision-Record": ["decision", "rationale", "alternatives", "chosen"],
}
_STOP = {"the", "and", "for", "with", "that", "this", "from", "are", "can",
         "you", "your", "into", "such", "when", "what", "which", "how"}


def _keyword_classify(text: str) -> Dict[str, Any]:
    low = text.lower()
    scores = {
        cat: sum(low.count(kw) for kw in kws)
        for cat, kws in _CATEGORY_KEYWORDS.items()
    }
    category = max(scores, key=scores.get) if any(scores.values()) else "Other"
    words = [w for w in re.findall(r"[a-z]{4,}", low) if w not in _STOP]
    tags = [w for w, _ in Counter(words).most_common(5)]
    # first non-header sentence as a one-line summary
    body = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", body.strip()) if s.strip()]
    summary = (sentences[0] if sentences else text.strip())[:160]
    return {"category": category, "tags": tags, "one_line_summary": summary}


class ContentOrganizer:
    def __init__(self, llm: Optional[BaseChatModel] = None):
        self.llm = llm or build_llm()
        self._is_fallback = isinstance(self.llm, ExtractiveFallbackLLM)

    def organize_document(self, title: str, content: str) -> Dict[str, Any]:
        if self._is_fallback:
            return _keyword_classify(content)
        prompt = ORGANIZE_PROMPT.invoke({"title": title, "content": content})
        resp = self.llm.invoke(prompt)
        text = resp.content if hasattr(resp, "content") else str(resp)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return _keyword_classify(content)

    def organize_collection(self, documents: List[Document]) -> List[Dict[str, Any]]:
        out = []
        for d in documents:
            meta = self.organize_document(
                d.metadata.get("title", d.metadata.get("file_name", "")), d.page_content
            )
            out.append(
                {
                    "title": d.metadata.get("title", d.metadata.get("file_name")),
                    "source": d.metadata.get("source"),
                    **meta,
                }
            )
        return out

    @staticmethod
    def build_index(organized: List[Dict[str, Any]]) -> str:
        """Render a Markdown table-of-contents grouped by category."""
        by_cat: Dict[str, List[Dict[str, Any]]] = {}
        for item in organized:
            by_cat.setdefault(item.get("category", "Other"), []).append(item)
        lines = ["# Knowledge Base Index", ""]
        for cat in sorted(by_cat):
            lines.append(f"## {cat}")
            for item in by_cat[cat]:
                tags = ", ".join(item.get("tags", []))
                lines.append(f"- **{item['title']}** - {item.get('one_line_summary','')}"
                             f"  _(tags: {tags})_")
            lines.append("")
        return "\n".join(lines)
