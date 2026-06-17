"""Application configuration.

Reads optional environment variables so the system can run fully
offline (default, TF-IDF based retrieval) or be upgraded to call a
real LLM provider (e.g. Anthropic Claude) when an API key is set.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# Optional: set ANTHROPIC_API_KEY to enable real LLM-generated answers.
# Without it, the system falls back to extractive summarization so the
# whole project runs out of the box with zero external dependencies/keys.
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-4-6")

CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 100        # overlap between consecutive chunks
DEFAULT_TOP_K = 5
