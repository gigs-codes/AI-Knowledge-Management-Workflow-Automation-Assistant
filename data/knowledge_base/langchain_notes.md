# LangChain Notes

LangChain is a framework for building applications with language models. It
provides composable components such as document loaders, text splitters, vector
store integrations, retrievers, prompt templates and chat model wrappers.

## LCEL

The LangChain Expression Language (LCEL) lets you compose components into chains
using the pipe operator. A typical RAG chain pipes a retriever into a prompt
template and then into a chat model. Each component implements a common Runnable
interface with invoke, batch and stream methods.

## Swappable backends

Because components share interfaces, you can swap an in-memory vector store for
FAISS or Chroma, or swap the offline model for ChatGPT, without rewriting the
chain.
