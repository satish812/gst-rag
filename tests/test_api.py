"""The HTTP API end to end, offline: tiny FAQ set, hash embedder, fake model. Guards the 422 bug where FastAPI
could not see the request model and every POST /ask failed."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from gst_rag.answer import REFUSAL  # noqa: E402
from gst_rag.api import create_app  # noqa: E402
from gst_rag.graph import KnowledgeGraph  # noqa: E402
from gst_rag.llm import HashEmbedder  # noqa: E402
from gst_rag.retrieve import Index, Retriever  # noqa: E402

from test_retrieval import FAQS, FakeLLM  # noqa: E402


def client(reply, min_score=0.0):
    graph = KnowledgeGraph(FAQS)
    index = Index(FAQS, HashEmbedder())
    retriever = Retriever(index, graph=graph)
    components = (FAQS, None, FakeLLM(reply), graph, index, retriever)
    return TestClient(create_app(components=components, settings={"mode": "hybrid", "min_score": min_score}))


def test_ask_returns_answer_with_cited_source():
    c = client("Apply online on the GST portal in FORM REG-01 [t-002].")
    r = c.post("/ask", json={"question": "How do I register for GST online?"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert not d["refused"] and [s["id"] for s in d["citations"]] == ["t-002"]
    assert d["citations"][0]["url"].endswith("#page=1")


def test_ask_refuses_when_the_model_cites_nothing_retrieved():
    d = client("Made up [not-an-id].").post("/ask", json={"question": "How do I register for GST online?"}).json()
    assert d["refused"] and d["answer"] == REFUSAL and d["citations"] == []


def test_validation_errors_are_reported_not_crashed():
    c = client("unused")
    assert c.post("/ask", json={"question": "hi"}).status_code == 422  # shorter than 3 characters
    assert c.post("/ask", json={"question": "valid question", "mode": "nonsense"}).status_code == 400


def test_page_health_and_search():
    c = client("unused")
    assert "GST FAQ Assistant" in c.get("/").text
    assert c.get("/health").json()["faqs"] == len(FAQS)
    hits = c.get("/search", params={"q": "provisional refund timeline", "mode": "bm25", "k": 1}).json()
    assert hits[0]["id"] == "t-001"
