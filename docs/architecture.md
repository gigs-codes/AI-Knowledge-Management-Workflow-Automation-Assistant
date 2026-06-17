# Architecture

## Overview

```
              +-------------------------------------------+
              |              FastAPI (serving)            |
              |  /ingest /query /summarize /generate-doc  |
              |  /organize /health                        |
              +----+--------------------------+-----------+
                   |                          |
            ingest |                          | query / workflows
                   v                          v
        +----------+---------+      +---------+-----------------+
        | Ingestion pipeline |      |  RAG pipeline             |
        | load -> chunk ->   |      |  retrieve -> prompt ->    |
        | embed -> index     |      |  LLM -> answer + cites    |
        +----+----------+----+      +----+----------------+-----+
             |          |                |                |
             v          v                v                v
    +--------+--+  +----+------+   +------+-----+   +------+--------+
    | Loaders   |  | Embeddings|   | Retriever  |   | LLM           |
    | md/txt/pdf|  | local /   |   | (LangChain |   | fallback /    |
    |           |  | openai /  |   | BaseRetr.) |   | ChatOpenAI    |
    +-----------+  | hf        |   +------+-----+   +---------------+
                   +-----+-----+          |
                         v                v
                   +-----+----------------+-----+
                   |   Vector store (numpy)     |
                   |   cosine + MMR + persist   |
                   +----------------------------+

   Workflows: Summarizer | ContentOrganizer | DocumentGenerator | QA (lint + RAG eval)
   Prompts:   grounded-QA | summarize | organize | doc-template  (LangChain templates)
```

## Design principles

**Runs offline, scales to ChatGPT.** Every external dependency has a
deterministic local fallback selected by environment variables, so the entire
pipeline runs and is testable with no API key and no network:

| Concern | Offline default | Production option |
|---|---|---|
| Embeddings | `LocalHashingEmbeddings` (hashed n-grams) | OpenAI / HuggingFace |
| LLM | `ExtractiveFallbackLLM` (LangChain `BaseChatModel`) | `ChatOpenAI` |
| Vector store | in-memory numpy cosine + MMR | swap for FAISS/Chroma |

**Real LangChain components.** Documents, `RecursiveCharacterTextSplitter`,
`ChatPromptTemplate`, `BaseRetriever` and `BaseChatModel` are the actual
LangChain types, so the offline fallback is a true drop-in for `ChatOpenAI` and
the chain also runs as an LCEL pipeline (`as_lcel_chain`).

## Modules

- `akma.ingestion` - loaders (md/txt/pdf), chunking, and a persistable pipeline.
- `akma.embeddings` - the `Embeddings` protocol, local hashing embedding, factory.
- `akma.vectorstore` - numpy store with cosine search, MMR and disk persistence.
- `akma.retrieval` - `VectorStoreRetriever` (LangChain `BaseRetriever`).
- `akma.llm` - extractive fallback chat model + provider factory.
- `akma.prompts` - prompt-engineering templates and document-template definitions.
- `akma.rag` - the RAG pipeline producing answers with citations and sources.
- `akma.workflows` - summarise, organise, generate-doc, QA (lint + RAG eval).
- `akma.serving` - FastAPI app + pydantic schemas.

## RAG flow

1. Embed the question with the active embedding backend.
2. Retrieve top-k chunks (similarity or MMR) via the LangChain retriever; each
   carries a 1-based `citation` index.
3. Format the chunks as numbered passages and render the grounded-QA prompt,
   which forbids ungrounded claims and mandates `[n]` citations.
4. Invoke the LLM (ChatGPT or fallback) and return the answer plus the source
   list, so every citation is traceable.

## Quality assurance

`akma.workflows.qa_check` provides document linting (title/section/TODO/link
checks) and RAG evaluation: retrieval **hit-rate@k** against labelled
questions and answer **groundedness** (every `[n]` in an answer must map to a
retrieved passage). This is the measurable, continuous-improvement loop.
