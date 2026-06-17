"""Retrieval-Augmented Generation pipeline.

Ties the pieces together: embed the question, retrieve the top chunks, format
them as numbered context passages, render the grounded-QA prompt, call the LLM
(ChatGPT or the offline fallback) and return the answer together with the
structured source list it can cite. Built on LangChain components (Documents,
ChatPromptTemplate, BaseChatModel) so the same object works offline and online.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel

from ..config import Settings, get_settings
from ..embeddings import build_embeddings
from ..embeddings.base import Embeddings
from ..llm import build_llm
from ..prompts import QA_PROMPT
from ..retrieval import VectorStoreRetriever
from ..vectorstore import VectorStore


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    retrieved: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "retrieved": self.retrieved,
        }


def format_context(docs: List[Document]) -> str:
    """Render retrieved docs as numbered passages the prompt/LLM can cite."""
    blocks = []
    for i, d in enumerate(docs, start=1):
        title = d.metadata.get("title", d.metadata.get("file_name", "source"))
        blocks.append(f"[{i}] ({title}) {d.page_content.strip()}")
    return "\n".join(blocks)


class RAGPipeline:
    def __init__(
        self,
        store: VectorStore,
        settings: Optional[Settings] = None,
        embeddings: Optional[Embeddings] = None,
        llm: Optional[BaseChatModel] = None,
        search_type: str = "similarity",
    ):
        self.settings = settings or get_settings()
        self.embeddings = embeddings or build_embeddings(self.settings)
        self.llm = llm or build_llm(self.settings)
        self.retriever = VectorStoreRetriever(
            store=store,
            embeddings=self.embeddings,
            k=self.settings.top_k,
            search_type=search_type,
        )

    def retrieve(self, question: str) -> List[Document]:
        return self.retriever.invoke(question)

    def answer(self, question: str) -> RAGAnswer:
        docs = self.retrieve(question)
        if not docs:
            return RAGAnswer(
                question=question,
                answer="The knowledge base is empty. Please ingest documents first.",
                sources=[],
                retrieved=0,
            )

        context = format_context(docs)
        prompt_value = QA_PROMPT.invoke({"context": context, "question": question})
        response = self.llm.invoke(prompt_value)
        answer_text = response.content if hasattr(response, "content") else str(response)

        sources = [
            {
                "citation": i,
                "title": d.metadata.get("title", d.metadata.get("file_name")),
                "source": d.metadata.get("source"),
                "chunk_id": d.metadata.get("chunk_id"),
                "score": d.metadata.get("score"),
                "preview": d.page_content[:200].strip(),
            }
            for i, d in enumerate(docs, start=1)
        ]
        return RAGAnswer(
            question=question,
            answer=answer_text.strip(),
            sources=sources,
            retrieved=len(docs),
        )

    def as_lcel_chain(self):
        """Expose an LCEL chain (retriever | prompt | llm) for OpenAI usage."""
        from langchain_core.runnables import RunnableLambda, RunnablePassthrough

        return (
            {
                "context": self.retriever | RunnableLambda(format_context),
                "question": RunnablePassthrough(),
            }
            | QA_PROMPT
            | self.llm
        )
