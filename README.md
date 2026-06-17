# AI Knowledge Management & Workflow Automation Assistant

An **LLM-powered assistant** that makes project knowledge accessible: ingest
your documentation, ask questions in natural language and get **grounded,
cited answers** via Retrieval-Augmented Generation (RAG), and run AI-assisted
workflows — summarisation, content organisation, structured document generation
and quality assurance. Built with **LangChain** and served over **FastAPI**.

> **Stack:** Python · LangChain · LLMs · RAG · FastAPI · Prompt Engineering · ChatGPT/OpenAI (optional)

A defining feature: the whole system **runs offline by default** — a
deterministic local embedding plus an extractive fallback model (a real
LangChain `BaseChatModel`) mean the RAG pipeline, workflows, API and tests all
work with **no API key and no network**. Set two environment variables to swap
in **ChatGPT** for production-grade answers, with no code changes.

---

## How the résumé maps to the code

| Capability | Where it lives |
|---|---|
| LLM assistant for knowledge management & information retrieval | `src/akma/rag/` (RAG pipeline) + `src/akma/serving/` (API) |
| ChatGPT, Prompt Engineering, LangChain, RAG | `src/akma/prompts/`, `src/akma/llm/`, `src/akma/retrieval/`, `src/akma/ingestion/` |
| Automate information processing | `src/akma/ingestion/` (load→chunk→embed→index) + `src/akma/workflows/` |
| Structured documentation workflows & content organisation | `src/akma/workflows/doc_generator.py`, `organize.py` |
| Improve accessibility of project knowledge & doc standards | `/query` grounded answers + auto-built KB index + doc linting |
| AI-first methods, QA & continuous improvement | `src/akma/workflows/qa_check.py` (doc lint + RAG hit-rate@k + groundedness) |

## Project layout

```
ai-knowledge-assistant/
├── src/akma/
│   ├── ingestion/      # loaders (md/txt/pdf), chunking, pipeline
│   ├── embeddings/     # local hashing embedding + openai/hf factory
│   ├── vectorstore/    # numpy cosine + MMR + persistence
│   ├── retrieval/      # LangChain BaseRetriever over the store
│   ├── llm/            # extractive fallback (BaseChatModel) + factory
│   ├── prompts/        # prompt-engineering templates
│   ├── rag/            # RAG pipeline: retrieve -> prompt -> answer + cites
│   ├── workflows/      # summarise, organise, generate-doc, QA
│   ├── serving/        # FastAPI app + schemas
│   └── utils/          # config IO
├── scripts/            # ingest, query, serve, build_demo_kb (CLI)
├── data/knowledge_base/# sample docs (runnable out of the box)
├── configs/            # config.yaml
├── tests/              # 27 pytest tests
├── docs/               # architecture + prompt-engineering notes
├── Dockerfile, docker-compose.yml
└── pyproject.toml, requirements.txt
```

## Quickstart

```bash
# 1. Install (offline-capable core)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. See everything work end-to-end (ingest + Q&A + all workflows, no API key)
PYTHONPATH=src python scripts/build_demo_kb.py

# 3. Build a persistent index from your own docs
PYTHONPATH=src python scripts/ingest.py --kb data/knowledge_base

# 4. Ask questions
PYTHONPATH=src python scripts/query.py "How does the RAG pipeline work?"
PYTHONPATH=src python scripts/query.py --interactive

# 5. Serve the API
PYTHONPATH=src python scripts/serve.py        # http://localhost:8000/docs
```

> Installing the package (`pip install -e .`) puts `src/` on the path, so you
> can drop the `PYTHONPATH=src` prefix and use the `akma-*` console commands.

## Using ChatGPT / OpenAI

The assistant is built around LangChain interfaces, so switching to ChatGPT is
purely configuration:

```bash
pip install langchain-openai
export AKMA_LLM_PROVIDER=openai
export AKMA_LLM_MODEL=gpt-4o-mini
export OPENAI_API_KEY=sk-...
# optional real embeddings:
export AKMA_EMBEDDING_PROVIDER=openai
```

The same prompts and chains now route through `ChatOpenAI`; answers become
abstractive and the organise workflow returns real structured JSON.

## Retrieval-Augmented Generation

1. **Ingest** — documents are loaded, split with LangChain's
   `RecursiveCharacterTextSplitter`, embedded and indexed (each chunk keeps its
   source + a stable id for citation).
2. **Retrieve** — the question is embedded and the top-k chunks are fetched
   (cosine similarity or MMR for diversity) through a LangChain `BaseRetriever`.
3. **Generate** — chunks become numbered context passages in a strict
   grounded-QA prompt; the LLM answers using only that context and **cites every
   claim** as `[n]`, or abstains when the answer isn't present.

Example (offline):

```
Q: How can I reduce hallucination?
A: To reduce hallucination, instruct the model to answer only from supplied
   context. [1] ... which reduces hallucination. [3]
   sources: [1] Prompt Engineering Guidelines  [3] RAG Overview
```

## AI-assisted workflows

- **Summarise** (`/summarize`) — condense a document or the whole KB at a chosen
  level of detail.
- **Organise** (`/organize`) — auto-categorise and tag every document, then emit
  a Markdown knowledge-base index (improving accessibility and standards).
- **Generate doc** (`/generate-doc`) — draft a standardised document (design
  doc, runbook, decision record, meeting notes) from rough notes.
- **Quality assurance** (`akma.workflows.qa_check`) — lint documents for missing
  titles/sections/TODOs/broken links, and evaluate the RAG system with retrieval
  **hit-rate@k** and answer **groundedness**.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status, active providers, index size |
| POST | `/ingest` | Index a directory or a raw text blob |
| POST | `/query` | Grounded RAG answer with cited sources |
| POST | `/summarize` | Summarise arbitrary content |
| POST | `/generate-doc` | Draft a standardised document from notes |
| GET | `/organize` | Categorise + tag the KB, return an index |

### Docker

```bash
docker compose up --build      # API on http://localhost:8000  (docs at /docs)
```

The image seeds the sample knowledge base on first run, so `/query` works
immediately. See [`docs/deployment`](docs/architecture.md) and
[`docs/prompt_engineering.md`](docs/prompt_engineering.md).

## Tests

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -q        # 27 tests: embeddings, store, ingestion, RAG, workflows, API
```

## Notes & limitations

- The **offline** model is extractive — it composes answers from retrieved
  sentences and cites them, which is ideal for tests, demos and CI but is not a
  substitute for a real LLM's fluency. Configure OpenAI for production answers.
- The **local embedding** captures lexical overlap (hashed n-grams), not deep
  semantics; for semantic retrieval over large corpora use the OpenAI or
  sentence-transformer embedding backend and swap the in-memory store for
  FAISS/Chroma behind the same interface.

## License

MIT — see [LICENSE](LICENSE).
