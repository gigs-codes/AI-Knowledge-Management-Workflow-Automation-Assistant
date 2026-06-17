"""A lightweight in-memory vector store with cosine search and persistence.

Stores embedding vectors alongside the source text and metadata, supports
top-k cosine retrieval and Maximal Marginal Relevance (MMR) for diversity, and
serialises to disk (``.npy`` for vectors + ``.jsonl`` for records). This keeps
the project dependency-light and fully testable; swap in FAISS/Chroma behind the
same ``add`` / ``search`` surface for large corpora.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Record:
    id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class VectorStore:
    def __init__(self) -> None:
        self._vectors: Optional[np.ndarray] = None  # (N, D), L2-normalised
        self.records: List[Record] = []

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.records)

    @property
    def dim(self) -> Optional[int]:
        return None if self._vectors is None else int(self._vectors.shape[1])

    def add(
        self,
        ids: List[str],
        vectors: List[List[float]],
        texts: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        arr = _normalize(np.asarray(vectors, dtype=np.float32))
        self._vectors = arr if self._vectors is None else np.vstack([self._vectors, arr])
        for i, t, m in zip(ids, texts, metadatas):
            self.records.append(Record(id=i, text=t, metadata=m))

    # ------------------------------------------------------------------
    def search(
        self, query_vector: List[float], k: int = 4
    ) -> List[Tuple[Record, float]]:
        if self._vectors is None or len(self.records) == 0:
            return []
        q = _normalize(np.asarray([query_vector], dtype=np.float32))[0]
        scores = self._vectors @ q
        k = min(k, len(self.records))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self.records[i], float(scores[i])) for i in idx]

    def max_marginal_relevance(
        self, query_vector: List[float], k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5
    ) -> List[Tuple[Record, float]]:
        """Diversified retrieval: trade off query relevance vs. redundancy."""
        if self._vectors is None or len(self.records) == 0:
            return []
        q = _normalize(np.asarray([query_vector], dtype=np.float32))[0]
        sims = self._vectors @ q
        fetch_k = min(fetch_k, len(self.records))
        cand = list(np.argsort(-sims)[:fetch_k])

        selected: List[int] = []
        while cand and len(selected) < min(k, fetch_k):
            best_i, best_score = None, -np.inf
            for i in cand:
                redundancy = 0.0
                if selected:
                    redundancy = max(
                        float(self._vectors[i] @ self._vectors[j]) for j in selected
                    )
                mmr = lambda_mult * float(sims[i]) - (1 - lambda_mult) * redundancy
                if mmr > best_score:
                    best_score, best_i = mmr, i
            selected.append(best_i)
            cand.remove(best_i)
        return [(self.records[i], float(sims[i])) for i in selected]

    # ------------------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self._vectors is not None:
            np.save(directory / "vectors.npy", self._vectors)
        with open(directory / "records.jsonl", "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(asdict(r)) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        directory = Path(directory)
        store = cls()
        vec_path = directory / "vectors.npy"
        rec_path = directory / "records.jsonl"
        if vec_path.exists():
            store._vectors = np.load(vec_path)
        if rec_path.exists():
            with open(rec_path, "r", encoding="utf-8") as f:
                store.records = [Record(**json.loads(line)) for line in f if line.strip()]
        return store


def _normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms
