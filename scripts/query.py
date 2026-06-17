#!/usr/bin/env python
"""Ask the knowledge base a question (loads a persisted index, or seeds the KB).

Example:
    python scripts/query.py "How does the RAG pipeline work?"
    python scripts/query.py --interactive
"""

import argparse
from pathlib import Path

from akma.config import get_settings
from akma.ingestion import IngestionPipeline
from akma.rag import RAGPipeline


def _load_pipeline() -> RAGPipeline:
    settings = get_settings()
    index_dir = Path(settings.index_dir)
    if (index_dir / "records.jsonl").exists():
        ing = IngestionPipeline.load(index_dir, settings=settings)
    else:
        ing = IngestionPipeline(settings=settings)
        ing.ingest_directory(settings.knowledge_base_dir)
    return RAGPipeline(store=ing.store, settings=settings)


def _show(ans) -> None:
    print("\n" + ans.answer + "\n")
    print("Sources:")
    for s in ans.sources:
        print(f"  [{s['citation']}] {s['title']} (score={s['score']})")


def main() -> None:
    p = argparse.ArgumentParser(description="Query the knowledge base")
    p.add_argument("question", nargs="*", help="The question to ask.")
    p.add_argument("--interactive", action="store_true")
    args = p.parse_args()

    rag = _load_pipeline()
    if args.interactive:
        print("Ask questions (blank line to quit).")
        while True:
            try:
                q = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            _show(rag.answer(q))
    else:
        question = " ".join(args.question) or "How does the RAG pipeline work?"
        _show(rag.answer(question))


if __name__ == "__main__":
    main()
