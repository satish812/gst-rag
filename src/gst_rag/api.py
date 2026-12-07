"""JSON API and a one-page web UI.

  GET  /                 the page
  POST /ask              {"question": "...", "mode": optional} -> answer, citations with source links, retrieved FAQs
  GET  /search?q=...     retrieved FAQs only (no model call)
  GET  /health           index size, embedder, tuned settings
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from pydantic import BaseModel, Field

from .env import load_env

PAGE = Path(__file__).with_name("static") / "index.html"


# Module level on purpose: with `from __future__ import annotations` FastAPI resolves the `body: AskIn` hint
# against module globals. A model defined inside create_app() is not found there, and FastAPI silently treats
# `body` as a required query parameter, so every POST /ask fails with 422 (caught by tests/test_api.py).
class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: str | None = None


def create_app(embedder: str = "gemini", components=None, settings: dict | None = None):
    """`components` and `settings` can be passed in (tests use an offline embedder and a fake model)."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse

    from .answer import Answerer

    if components is None:
        from .cli import _components

        load_env()
        components = _components(embedder, rerank=True)
    faqs, cache, llm, graph, index, retriever = components
    if settings is None:
        settings_path = Path("eval/settings.json")
        settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    for k in ("rrf_k", "bm25_weight", "graph_weight", "graph_seeds"):
        if k in settings:
            setattr(retriever, k, settings[k])
    min_score = float(settings.get("min_score", 0.0))
    mode_default = settings.get("mode", "hybrid")
    by_id = {f.id: f for f in faqs}

    app = FastAPI(title="GST RAG", version="0.1.0")

    def faq_json(f, score=None):
        out = {"id": f.id, "section": f.section, "question": f.question, "answer": f.answer, "page": f.page,
               "url": f"{f.url}#page={f.page}"}
        if score is not None:
            out["score"] = round(score, 4)
        return out

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE.read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        return {"faqs": len(faqs), "embedder": index.embedder.name, "graph": graph.stats(), "settings": settings}

    @app.get("/search")
    def search(q: str, mode: str = "hybrid", k: int = 5):
        if mode.endswith("rerank") or mode.split("-")[0] not in ("bm25", "dense", "hybrid"):
            raise HTTPException(400, "search modes: bm25, dense, dense-doc, hybrid, with optional -graph (no re-ranking here)")
        return [faq_json(h.faq, h.score) for h in retriever.search(q, mode=mode, k=min(max(k, 1), 10))]

    @app.post("/ask")
    def ask(body: AskIn):
        mode = body.mode or mode_default
        if mode.split("-")[0] not in ("dense", "hybrid", "bm25"):
            raise HTTPException(400, "mode must be a retrieval mode, e.g. dense-rerank")
        t0 = time.perf_counter()
        ans = Answerer(retriever, llm, mode=mode, k=5, min_score=min_score).ask(body.question)
        return {"answer": ans.text, "refused": ans.refused, "reason": ans.reason,
                "citations": [faq_json(by_id[c]) for c in ans.citations],
                "retrieved": [faq_json(h.faq, h.score) for h in ans.hits],
                "ms": round(1000 * (time.perf_counter() - t0), 1)}

    return app
