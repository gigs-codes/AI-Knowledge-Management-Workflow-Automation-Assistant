"""A deterministic, offline "LLM" that composes answers extractively.

This is a drop-in stand-in for ChatGPT so the RAG pipeline produces sensible,
grounded output with no API key and no network - essential for tests, CI and
local demos. It subclasses LangChain's ``BaseChatModel`` so it plugs straight
into LCEL chains exactly where ``ChatOpenAI`` would.

Behaviour: it reads the already-formatted prompt, extracts the question and the
numbered context passages, scores context sentences against the question by
lexical overlap, and returns the top sentences with ``[n]`` citations - or the
configured "I don't know" message when nothing is relevant.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_WORD_RE = re.compile(r"[a-z0-9]+")
_IDK = "I don't have enough information in the knowledge base to answer that."

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "to", "in", "on",
    "for", "with", "as", "by", "at", "from", "is", "are", "was", "were", "be",
    "been", "being", "it", "its", "this", "that", "these", "those", "i", "you",
    "we", "they", "he", "she", "them", "their", "our", "your", "can", "could",
    "should", "would", "will", "shall", "may", "might", "must", "do", "does",
    "did", "have", "has", "had", "not", "no", "so", "such", "into", "than",
    "when", "what", "which", "who", "how", "why", "where", "about", "there",
}


def _tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower())
            if t not in _STOPWORDS and len(t) > 2}


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 0]


class ExtractiveFallbackLLM(BaseChatModel):
    """Offline chat model that answers by extracting the most relevant sentences."""

    max_sentences: int = 4
    min_overlap: int = 1

    @property
    def _llm_type(self) -> str:
        return "extractive_fallback"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(m.content for m in messages if isinstance(m.content, str))
        answer = self._answer(prompt_text)
        message = AIMessage(content=answer)
        return ChatResult(generations=[ChatGeneration(message=message)])

    # -- core extraction logic -----------------------------------------
    def _answer(self, prompt_text: str) -> str:
        question = self._extract_question(prompt_text)
        passages = self._extract_passages(prompt_text)

        # Summarisation / generation prompts have no numbered passages: fall back
        # to compressing whatever content block is present.
        if not passages:
            return self._compress(prompt_text)

        q_tokens = _content_tokens(question)
        scored = []
        for idx, passage in passages:
            for sentence in _split_sentences(passage):
                clean = sentence.strip()
                # drop the leading "(Source Title)" prefix the context adds
                clean = re.sub(r"^\([^)]*\)\s*", "", clean)
                # skip markdown headers and very short fragments
                if "#" in clean or len(clean) < 25:
                    continue
                overlap = len(q_tokens & _content_tokens(clean))
                if overlap >= self.min_overlap:
                    scored.append((overlap, idx, clean))
        if not scored:
            return _IDK

        scored.sort(key=lambda x: (-x[0], len(x[2])))
        seen, picked = set(), []
        for _, idx, sentence in scored:
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            picked.append((idx, sentence))
            if len(picked) >= self.max_sentences:
                break

        return " ".join(
            f"{s}{'' if s.endswith(('.', '!', '?')) else '.'} [{idx}]"
            for idx, s in picked
        )

    @staticmethod
    def _extract_question(prompt_text: str) -> str:
        m = re.search(r"Question:\s*(.+)", prompt_text)
        return m.group(1).strip() if m else prompt_text

    @staticmethod
    def _extract_passages(prompt_text: str) -> List[tuple[int, str]]:
        # Passages are formatted as "[1] text..." on their own lines.
        passages: List[tuple[int, str]] = []
        for m in re.finditer(r"\[(\d+)\]\s*(.+?)(?=\n\[\d+\]|\nQuestion:|\Z)",
                             prompt_text, flags=re.S):
            passages.append((int(m.group(1)), m.group(2).strip()))
        return passages

    def _compress(self, prompt_text: str) -> str:
        # Grab the content after the last "content:"-style marker, else whole text.
        m = re.search(r"(?:content|material|notes)\s*:\s*(.+)", prompt_text,
                     flags=re.S | re.I)
        body = m.group(1) if m else prompt_text
        sentences = _split_sentences(body)
        return " ".join(sentences[: self.max_sentences]) or body[:500]
