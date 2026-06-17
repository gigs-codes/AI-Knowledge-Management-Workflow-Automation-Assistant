#!/usr/bin/env python
"""Ingest a directory of documents into a persisted vector index.

Example:
    python scripts/ingest.py --kb data/knowledge_base --index outputs/index
"""

import argparse
from pathlib import Path

from akma.config import get_settings
from akma.ingestion import IngestionPipeline


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest documents into the knowledge base")
    p.add_argument("--kb", default=None, help="Directory of documents to ingest.")
    p.add_argument("--index", default=None, help="Where to persist the index.")
    args = p.parse_args()

    settings = get_settings()
    kb = Path(args.kb or settings.knowledge_base_dir)
    index_dir = Path(args.index or settings.index_dir)

    ing = IngestionPipeline(settings=settings)
    n = ing.ingest_directory(kb)
    out = ing.persist(index_dir)
    print(f"Ingested {n} chunks from {kb} -> index at {out} "
          f"({len(ing.store)} total chunks).")


if __name__ == "__main__":
    main()
