#!/usr/bin/env python
"""End-to-end demo: ingest the sample KB, run queries and every workflow.

A single command that exercises ingestion, RAG Q&A with citations,
summarisation, content organisation, structured doc generation and QA
evaluation - all offline, no API key needed.

Example:
    python scripts/build_demo_kb.py
"""

from pathlib import Path

from akma.config import get_settings
from akma.ingestion import IngestionPipeline
from akma.ingestion.loaders import load_directory
from akma.rag import RAGPipeline
from akma.workflows import (
    ContentOrganizer,
    DocumentGenerator,
    RAGEvaluator,
    Summarizer,
    check_document,
)


def banner(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def main() -> None:
    settings = get_settings()
    kb = Path(settings.knowledge_base_dir)

    banner("1. INGEST")
    ing = IngestionPipeline(settings=settings)
    n = ing.ingest_directory(kb)
    ing.persist()
    print(f"Indexed {n} chunks from {kb} into {settings.index_dir}.")

    banner("2. RAG Q&A (grounded, with citations)")
    rag = RAGPipeline(store=ing.store, settings=settings)
    for q in [
        "How does the RAG pipeline work?",
        "How can I reduce hallucination?",
        "What goes into a runbook?",
    ]:
        ans = rag.answer(q)
        print(f"\nQ: {q}\nA: {ans.answer}")
        print("   sources: " + ", ".join(f"[{s['citation']}] {s['title']}"
                                          for s in ans.sources[:3]))

    banner("3. SUMMARISE")
    docs = load_directory(kb)
    print(Summarizer().summarize(docs[0].page_content, style="a 3-bullet TL;DR"))

    banner("4. ORGANISE (auto category + tags) -> index")
    organized = ContentOrganizer().organize_collection(docs)
    for o in organized:
        print(f"  {o['title'][:40]:40s} | {o['category']:14s} | {', '.join(o['tags'][:4])}")

    banner("5. GENERATE STRUCTURED DOC")
    doc = DocumentGenerator().generate(
        "design_doc",
        "build a rag assistant\nuse langchain\noffline fallback for tests\nfastapi serving",
    )
    print(doc[:400])

    banner("6. QA / CONTINUOUS IMPROVEMENT")
    ev = RAGEvaluator(pipeline=rag)
    eval_set = [
        {"question": "How does RAG work?", "expected_source": "rag_overview"},
        {"question": "How to reduce hallucination?", "expected_source": "prompt_engineering"},
        {"question": "What is LCEL?", "expected_source": "langchain_notes"},
        {"question": "What are documentation standards?", "expected_source": "documentation_standards"},
    ]
    hr = ev.hit_rate_at_k(eval_set, k=settings.top_k)
    print(f"Retrieval hit-rate@{hr['k']}: {hr['hit_rate_at_k']:.0%} over {hr['n']} questions")
    g = ev.groundedness("How does the RAG pipeline work?")
    print(f"Answer groundedness: {g['grounded']} (cited {g['cited']})")
    chk = check_document(docs[3].page_content, required_sections=["Required sections"])
    print(f"Doc QA on '{docs[3].metadata['title']}': passed={chk['passed']} "
          f"issues={chk['issues']}")


if __name__ == "__main__":
    main()
