"""Embedding backends."""
from .base import Embeddings  # noqa: F401
from .local import LocalHashingEmbeddings  # noqa: F401
from .factory import build_embeddings  # noqa: F401
