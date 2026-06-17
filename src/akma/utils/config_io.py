"""Small helpers for loading YAML config and mapping it onto env settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml

# Map config.yaml keys to the environment variables read by Settings.
_ENV_MAP = {
    "llm_provider": "AKMA_LLM_PROVIDER",
    "embedding_provider": "AKMA_EMBEDDING_PROVIDER",
    "llm_model": "AKMA_LLM_MODEL",
    "embedding_model": "AKMA_EMBEDDING_MODEL",
    "temperature": "AKMA_TEMPERATURE",
    "chunk_size": "AKMA_CHUNK_SIZE",
    "chunk_overlap": "AKMA_CHUNK_OVERLAP",
    "top_k": "AKMA_TOP_K",
    "index_dir": "AKMA_INDEX_DIR",
    "knowledge_base_dir": "AKMA_KB_DIR",
}


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def apply_config_to_env(config: Dict[str, Any]) -> None:
    """Set environment variables from a config dict (does not overwrite existing)."""
    for key, env_name in _ENV_MAP.items():
        if key in config and env_name not in os.environ:
            os.environ[env_name] = str(config[key])
