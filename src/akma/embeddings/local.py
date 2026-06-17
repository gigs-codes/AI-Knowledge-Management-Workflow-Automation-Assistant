"""Deterministic, dependency-light local embeddings.

Maps text to a fixed-dimension L2-normalised vector using hashed character
n-grams and word tokens (the "hashing trick"). This needs no model download and
no network, yet captures enough lexical overlap that keyword-relevant chunks are
retrieved reliably - which makes the whole RAG pipeline runnable and testable
offline. Swap in OpenAI or sentence-transformers embeddings via the factory for
semantic-quality retrieval in production.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import List

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _hash(token: str, dim: int) -> int:
    h = hashlib.md5(token.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % dim


class LocalHashingEmbeddings:
    """Hashed bag-of-(words + char n-grams) embedding."""

    def __init__(self, dim: int = 512, ngram_range: tuple[int, int] = (3, 5)):
        self.dim = dim
        self.ngram_range = ngram_range

    # -- public API (matches LangChain Embeddings) ----------------------
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    # -- internals ------------------------------------------------------
    def _features(self, text: str) -> List[str]:
        text = text.lower()
        words = _TOKEN_RE.findall(text)
        feats: List[str] = list(words)
        # word bigrams capture short phrases
        feats += [f"{a}_{b}" for a, b in zip(words, words[1:])]
        # character n-grams add robustness to morphology / typos
        lo, hi = self.ngram_range
        compact = " ".join(words)
        for n in range(lo, hi + 1):
            if len(compact) >= n:
                feats += [f"#{compact[i:i + n]}" for i in range(len(compact) - n + 1)]
        return feats

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for feat in self._features(text):
            idx = _hash(feat, self.dim)
            # signed hashing reduces collisions cancelling out signal
            sign = 1.0 if _hash("sign:" + feat, 2) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec
