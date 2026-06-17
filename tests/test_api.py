"""FastAPI endpoints (offline fallback mode)."""

from fastapi.testclient import TestClient

from akma.serving.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_query():
    r = client.post("/query", json={"question": "How does RAG work?", "top_k": 4})
    assert r.status_code == 200
    body = r.json()
    assert body["retrieved"] > 0
    assert len(body["sources"]) == body["retrieved"]


def test_ingest_text():
    r = client.post("/ingest", json={"text": "FAISS is a vector index library.",
                                     "title": "FAISS"})
    assert r.status_code == 200
    assert r.json()["chunks_indexed"] == 1


def test_ingest_requires_input():
    r = client.post("/ingest", json={})
    assert r.status_code == 400


def test_summarize():
    r = client.post("/summarize", json={
        "content": "One sentence here. Two sentence here. Three sentence here.",
        "style": "a 2-bullet TL;DR"})
    assert r.status_code == 200
    assert len(r.json()["summary"]) > 0


def test_generate_doc():
    r = client.post("/generate-doc", json={"template": "runbook", "notes": "restart"})
    assert r.status_code == 200
    assert "Purpose" in r.json()["document"]


def test_organize():
    r = client.get("/organize")
    assert r.status_code == 200
    assert "documents" in r.json()
