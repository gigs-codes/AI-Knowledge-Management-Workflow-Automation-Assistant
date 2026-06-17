"""Central configuration for the AI Knowledge Management Assistant.

All settings are environment-driven so the same code runs in three modes
without edits:

* **offline (default)** - deterministic local embeddings + an extractive
  fallback LLM, so the whole RAG pipeline runs and is testable with no API key
  and no network.
* **OpenAI / ChatGPT** - set ``AKMA_LLM_PROVIDER=openai`` and ``OPENAI_API_KEY``
  to route generation through ``langchain-openai``.
* **HuggingFace embeddings** - set ``AKMA_EMBEDDING_PROVIDER=huggingface`` to use
  sentence-transformers locally.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # Providers --------------------------------------------------------
    llm_provider: str = field(default_factory=lambda: _env("AKMA_LLM_PROVIDER", "fallback"))
    embedding_provider: str = field(
        default_factory=lambda: _env("AKMA_EMBEDDING_PROVIDER", "local")
    )

    # Model names (used when the provider is openai / huggingface) ------
    llm_model: str = field(default_factory=lambda: _env("AKMA_LLM_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(
        default_factory=lambda: _env("AKMA_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    hf_embedding_model: str = field(
        default_factory=lambda: _env(
            "AKMA_HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )

    # Generation params ------------------------------------------------
    temperature: float = field(default_factory=lambda: float(_env("AKMA_TEMPERATURE", "0.0")))
    max_tokens: int = field(default_factory=lambda: int(_env("AKMA_MAX_TOKENS", "800")))

    # Chunking ---------------------------------------------------------
    chunk_size: int = field(default_factory=lambda: int(_env("AKMA_CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("AKMA_CHUNK_OVERLAP", "120")))

    # Retrieval --------------------------------------------------------
    top_k: int = field(default_factory=lambda: int(_env("AKMA_TOP_K", "4")))
    local_embedding_dim: int = field(
        default_factory=lambda: int(_env("AKMA_LOCAL_EMBED_DIM", "512"))
    )

    # Storage ----------------------------------------------------------
    index_dir: Path = field(
        default_factory=lambda: Path(_env("AKMA_INDEX_DIR", "outputs/index"))
    )
    knowledge_base_dir: Path = field(
        default_factory=lambda: Path(_env("AKMA_KB_DIR", "data/knowledge_base"))
    )

    def openai_available(self) -> bool:
        return bool(os.environ.get("OPENAI_API_KEY")) and self.llm_provider == "openai"


def get_settings() -> Settings:
    return Settings()
