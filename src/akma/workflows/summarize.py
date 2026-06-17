"""Summarisation workflow: condense a document or the whole knowledge base."""

from __future__ import annotations

import re
from typing import List, Optional

from langchain_core.language_models.chat_models import BaseChatModel

from ..llm import build_llm
from ..llm.fallback import ExtractiveFallbackLLM
from ..prompts import SUMMARIZE_PROMPT


def _sentences(text: str) -> List[str]:
    # drop markdown headers / list markers, then split into sentences
    cleaned = "\n".join(
        ln for ln in text.splitlines() if not ln.lstrip().startswith("#")
    )
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", cleaned)
    return [p.strip() for p in parts if len(p.strip()) > 20]


def _extractive_summary(content: str, style: str) -> str:
    sents = _sentences(content)
    if not sents:
        return content.strip()[:300]
    m = re.search(r"(\d+)", style)
    n = int(m.group(1)) if m else (3 if "bullet" in style.lower() else 2)
    n = max(1, min(n, len(sents)))
    picked = sents[:n]
    if "bullet" in style.lower():
        return "\n".join(f"- {s}" for s in picked)
    return " ".join(picked)


class Summarizer:
    def __init__(self, llm: Optional[BaseChatModel] = None):
        self.llm = llm or build_llm()
        self._is_fallback = isinstance(self.llm, ExtractiveFallbackLLM)

    def summarize(self, content: str, style: str = "a 3-bullet TL;DR") -> str:
        if self._is_fallback:
            return _extractive_summary(content, style)
        prompt = SUMMARIZE_PROMPT.invoke({"content": content, "style": style})
        resp = self.llm.invoke(prompt)
        return (resp.content if hasattr(resp, "content") else str(resp)).strip()

    def summarize_many(self, contents: List[str], style: str = "an executive paragraph") -> str:
        combined = "\n\n---\n\n".join(contents)
        return self.summarize(combined, style=style)
