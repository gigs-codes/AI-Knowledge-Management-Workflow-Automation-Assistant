"""RAG pipeline: retrieval relevance, citations, IDK path, groundedness."""

from akma.workflows import RAGEvaluator


def test_retrieval_relevance(rag):
    docs = rag.retrieve("how to reduce hallucination in a language model")
    assert docs
    assert docs[0].metadata["title"] == "Prompt Engineering"


def test_answer_has_citations_and_sources(rag):
    ans = rag.answer("How does retrieval augmented generation work?")
    assert ans.retrieved > 0
    assert "[1]" in ans.answer
    assert len(ans.sources) == ans.retrieved
    assert ans.sources[0]["citation"] == 1


def test_out_of_kb_returns_idk(rag):
    ans = rag.answer("What is the boiling point of mercury on Jupiter?")
    assert "don't have enough information" in ans.answer.lower()


def test_groundedness_all_citations_valid(rag):
    ev = RAGEvaluator(pipeline=rag)
    result = ev.groundedness("How does retrieval augmented generation work?")
    assert result["grounded"]
    assert not result["invalid_citations"]


def test_hit_rate(rag):
    ev = RAGEvaluator(pipeline=rag)
    eval_set = [
        {"question": "how does RAG work", "expected_source": "RAG Overview"},
        {"question": "reduce hallucination", "expected_source": "Prompt Engineering"},
        {"question": "what is LCEL", "expected_source": "LangChain"},
    ]
    res = ev.hit_rate_at_k(eval_set, k=3)
    assert res["hit_rate_at_k"] >= 2 / 3
