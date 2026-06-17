"""Prompt-engineering templates.

These encode the project's prompt-engineering practice: a strict
grounded-QA prompt that forces citations and an explicit "I don't know" path to
curb hallucination, plus task prompts for summarisation, content organisation
and structured document generation. All are LangChain ``ChatPromptTemplate`` /
``PromptTemplate`` objects so they compose directly into LCEL chains.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

# --------------------------------------------------------------------------
# Grounded question answering (RAG)
# --------------------------------------------------------------------------
QA_SYSTEM = (
    "You are a precise knowledge-management assistant for an engineering team. "
    "Answer the question using ONLY the numbered context passages provided. "
    "Every factual sentence must cite its supporting passage(s) with bracketed "
    "indices like [1] or [2][3]. If the context does not contain the answer, "
    "reply exactly: 'I don't have enough information in the knowledge base to "
    "answer that.' Be concise, accurate and neutral; never invent sources."
)

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", QA_SYSTEM),
        (
            "human",
            "Context passages:\n{context}\n\n"
            "Question: {question}\n\n"
            "Grounded answer with citations:",
        ),
    ]
)

# --------------------------------------------------------------------------
# Summarisation
# --------------------------------------------------------------------------
SUMMARIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You summarise technical documentation for busy engineers. Produce a "
            "faithful summary at the requested level of detail. Do not add facts "
            "that are not present in the source.",
        ),
        (
            "human",
            "Summarise the following content as {style} (e.g. 'a 3-bullet TL;DR', "
            "'an executive paragraph', 'release notes'):\n\n{content}",
        ),
    ]
)

# --------------------------------------------------------------------------
# Content organisation (tagging / categorisation)
# --------------------------------------------------------------------------
ORGANIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You organise a knowledge base. Given a document, return a JSON object "
            "with keys: 'category' (one of: Architecture, How-To, Reference, "
            "Process, Decision-Record, Other), 'tags' (3-6 short lowercase tags), "
            "and 'one_line_summary'. Return ONLY valid JSON.",
        ),
        ("human", "Document title: {title}\n\nContent:\n{content}"),
    ]
)

# --------------------------------------------------------------------------
# Structured document generation (documentation workflow)
# --------------------------------------------------------------------------
DOC_TEMPLATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You draft standardised internal documentation. Fill the requested "
            "template completely and professionally, using the provided notes and "
            "context. Keep headings exactly as given; mark unknowns as 'TBD'.",
        ),
        (
            "human",
            "Template: {template_name}\nRequired sections:\n{sections}\n\n"
            "Notes / source material:\n{notes}",
        ),
    ]
)

# Plain prompt used by the extractive fallback to render a query (no LLM call).
CITATION_INSTRUCTION = PromptTemplate.from_template(
    "Question: {question}\nAnswer using the context and cite with [n]."
)

# Reusable document-template definitions for the documentation workflow.
DOC_TEMPLATES = {
    "design_doc": [
        "Summary",
        "Context and Problem",
        "Goals and Non-Goals",
        "Proposed Design",
        "Alternatives Considered",
        "Risks and Mitigations",
        "Rollout Plan",
    ],
    "runbook": [
        "Purpose",
        "Prerequisites",
        "Procedure",
        "Verification",
        "Rollback",
        "Escalation Contacts",
    ],
    "decision_record": [
        "Title",
        "Status",
        "Context",
        "Decision",
        "Consequences",
    ],
    "meeting_notes": [
        "Attendees",
        "Agenda",
        "Discussion",
        "Decisions",
        "Action Items",
    ],
}
