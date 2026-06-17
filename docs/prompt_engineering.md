# Prompt Engineering Notes

The prompts live in `src/akma/prompts/templates.py` as LangChain
`ChatPromptTemplate` objects so they compose directly into chains.

## Grounded QA (anti-hallucination)

The QA system prompt enforces three rules that materially improve factuality:

1. **Answer only from context** - the model may use only the numbered passages
   supplied by the retriever, not its parametric memory.
2. **Mandatory citations** - every factual sentence must cite its supporting
   passage(s) as `[1]`, `[2][3]`, etc., making answers auditable.
3. **Explicit abstention** - if the context lacks the answer, the model must
   reply with a fixed "I don't have enough information" sentence rather than
   guessing.

Combined with a low temperature (0.0 by default), these give stable, verifiable
answers. The offline `ExtractiveFallbackLLM` honours the same contract: it only
emits sentences drawn from the retrieved passages, cites them, and abstains when
nothing is relevant - so behaviour is consistent across backends.

## Task prompts

- **Summarise** - faithful summary at a requested level of detail ("3-bullet
  TL;DR", "executive paragraph", "release notes") with no added facts.
- **Organise** - returns strict JSON (`category`, `tags`, `one_line_summary`)
  for content classification; parsed downstream, with a keyword fallback.
- **Document template** - fills a named template (design doc, runbook, decision
  record, meeting notes), keeping headings fixed and marking unknowns `TBD`.

## Working with ChatGPT

Set `AKMA_LLM_PROVIDER=openai` and `OPENAI_API_KEY`. The same templates are sent
to `ChatOpenAI`; structured-output prompts (organise) then return real JSON, and
summaries/documents become abstractive rather than extractive. No code changes
are required - only environment variables.
