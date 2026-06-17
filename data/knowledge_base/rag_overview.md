# Retrieval-Augmented Generation (RAG) Overview

Retrieval-Augmented Generation grounds a language model's answers in your own
documents. Instead of relying only on what the model memorised during training,
a RAG system retrieves the most relevant passages from a knowledge base and
passes them to the model as context.

## How the pipeline works

The pipeline has four stages. First, documents are ingested and split into
chunks. Second, each chunk is embedded into a vector and stored in a vector
store. Third, at query time the question is embedded and the most similar chunks
are retrieved. Fourth, the retrieved passages are inserted into a prompt and the
language model generates an answer that cites those passages.

## Why citations matter

Grounded answers must cite their sources so readers can verify claims. A good
RAG prompt instructs the model to answer only from the provided context and to
say when the context does not contain the answer, which reduces hallucination.
