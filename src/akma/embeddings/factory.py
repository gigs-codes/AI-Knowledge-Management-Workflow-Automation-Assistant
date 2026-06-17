"""Select an embeddings backend from settings (local / openai / huggingface)."""

from __future__ import annotations

from ..config import Settings, get_settings
from .base import Embeddings
from .local import LocalHashingEmbeddings


def build_embeddings(settings: Settings | None = None) -> Embeddings:
    settings = settings or get_settings()
    provider = settings.embedding_provider.lower()

    if provider == "openai":
        # Requires `pip install langchain-openai` and OPENAI_API_KEY.
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.embedding_model)

    if provider == "huggingface":
        # Requires `pip install langchain-huggingface sentence-transformers`.
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=settings.hf_embedding_model)

    # Default: offline deterministic embeddings.
    return LocalHashingEmbeddings(dim=settings.local_embedding_dim)
