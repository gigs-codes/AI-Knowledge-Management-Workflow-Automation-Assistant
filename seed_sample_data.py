"""Seed the knowledge base with a few sample documents so the API has
something to search/report/recommend on immediately after setup.

Usage:
    python seed_sample_data.py
"""

from app.services.document_service import ingest_raw_text

SAMPLES = [
    (
        "Onboarding Guide: New Employees",
        [
            "automation", "hr"
        ],
        """
        Welcome to the company. This onboarding guide explains the steps every
        new employee must complete in their first week. First, set up your
        accounts: email, internal chat, and the knowledge base portal. Second,
        complete mandatory compliance training modules on security and data
        privacy. Third, schedule a meeting with your manager to review your
        30-60-90 day plan. IT support can be reached for any account or
        hardware issues. HR handles benefits enrollment and payroll setup.
        """,
    ),
    (
        "Knowledge Base Best Practices",
        ["knowledge-management", "documentation"],
        """
        A well-maintained knowledge base improves team efficiency by reducing
        repeated questions and centralizing institutional knowledge. Best
        practices include: keeping articles short and focused on one topic,
        tagging content consistently, reviewing and archiving outdated
        documents quarterly, and using clear titles that match how people
        search. Search and retrieval quality depends heavily on how well
        content is structured and chunked for indexing.
        """,
    ),
    (
        "Introduction to Retrieval-Augmented Generation",
        ["ai", "rag", "llm"],
        """
        Retrieval-Augmented Generation, or RAG, combines a retrieval system
        with a language model to produce grounded, factual answers. Instead
        of relying purely on what a model memorized during training, RAG
        retrieves relevant chunks of text from a knowledge base and passes
        them as context to the model when generating an answer. This reduces
        hallucination and allows the system to answer questions about private
        or rapidly changing information without retraining the model.
        """,
    ),
    (
        "Workflow Automation Overview",
        ["automation", "workflow"],
        """
        Workflow automation refers to using software to perform repetitive
        knowledge-work tasks automatically, such as tagging new documents,
        generating periodic digest reports, or linking related content.
        Automating these tasks frees up employee time, reduces manual error,
        and ensures consistency. Common automation triggers include new
        document uploads, scheduled time intervals, and explicit user
        requests through an API.
        """,
    ),
]


def main():
    for title, tags, text in SAMPLES:
        doc = ingest_raw_text(title=title, text=text, tags=tags)
        print(f"Ingested: {doc['title']} ({doc['id']}) - {len(doc['chunks'])} chunks")


if __name__ == "__main__":
    main()
