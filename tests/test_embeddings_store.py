"""Embeddings determinism + vector store search/persistence."""

from akma.embeddings import LocalHashingEmbeddings
from akma.vectorstore import VectorStore


def test_embeddings_deterministic():
    emb = LocalHashingEmbeddings(dim=256)
    assert emb.embed_query("hello world") == emb.embed_query("hello world")


def test_embeddings_dim_and_norm():
    emb = LocalHashingEmbeddings(dim=128)
    v = emb.embed_query("a test sentence about retrieval")
    assert len(v) == 128
    assert abs(sum(x * x for x in v) ** 0.5 - 1.0) < 1e-6


def test_similar_text_scores_higher():
    emb = LocalHashingEmbeddings(dim=512)
    store = VectorStore()
    docs = ["retrieval augmented generation grounds answers in documents",
            "bananas are a yellow tropical fruit"]
    store.add(["0", "1"], emb.embed_documents(docs), docs, [{}, {}])
    hits = store.search(emb.embed_query("how does retrieval augmented generation work"), k=2)
    assert hits[0][0].text == docs[0]
    assert hits[0][1] > hits[1][1]


def test_store_save_load(tmp_path):
    emb = LocalHashingEmbeddings(dim=128)
    store = VectorStore()
    store.add(["0"], emb.embed_documents(["hello"]), ["hello"], [{"k": "v"}])
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == 1
    assert loaded.records[0].metadata["k"] == "v"


def test_mmr_returns_k():
    emb = LocalHashingEmbeddings(dim=256)
    store = VectorStore()
    docs = [f"document number {i} about retrieval and ranking" for i in range(6)]
    store.add([str(i) for i in range(6)], emb.embed_documents(docs), docs, [{}] * 6)
    hits = store.max_marginal_relevance(emb.embed_query("retrieval ranking"), k=3, fetch_k=6)
    assert len(hits) == 3
