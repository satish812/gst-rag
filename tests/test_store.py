"""Postgres store: loads the same toy corpus into pgvector + graph tables and checks it agrees with the in-memory index.

Skipped when no database is reachable (set DATABASE_URL, or run `docker compose up -d`).
"""

import os
import uuid

import numpy as np
import pytest

from gst_rag.graph import KnowledgeGraph
from gst_rag.ingest import FAQ
from gst_rag.llm import HashEmbedder
from gst_rag.retrieve import Index


def _db():
    """Connect and switch to a throwaway schema, so the test never touches the real index in the public schema."""
    try:
        from gst_rag import store

        conn = store.connect(os.environ.get("DATABASE_URL", "postgresql://gst:gst@localhost:5433/gst_rag"))
    except Exception as e:  # no driver or no server
        pytest.skip(f"no Postgres available: {e}")
    schema = f"test_{uuid.uuid4().hex[:8]}"
    conn.execute(f"CREATE SCHEMA {schema}")
    conn.execute(f"SET search_path TO {schema}, public")
    return store, conn, schema


def faq(i, section, q, a):
    return FAQ(f"t-{i:03d}", "t", section, i, q, a, 1, "https://example.org")


FAQS = [
    faq(1, "ECO sellers", "Can I register under rule 14B in another State?", "Withdraw first in FORM GST REG-32."),
    faq(2, "ECO sellers", "How do I withdraw from the scheme?", "File FORM GST REG-32 to withdraw from rule 14B."),
    faq(3, "Refunds", "When is the provisional refund issued?", "Within three days under section 54(6)."),
    faq(4, "Refunds", "Is there a refund threshold?", "See section 54(14) for the minimum amount."),
    faq(5, "Rates", "What is the rate on tea?", "5%."),
]


def test_load_and_query_match_memory():
    store, conn, schema = _db()
    try:
        _check(store, conn)
    finally:
        conn.execute(f"DROP SCHEMA {schema} CASCADE")
        conn.close()


def _check(store, conn):
    emb = HashEmbedder()
    graph = KnowledgeGraph(FAQS)
    index = Index(FAQS, emb)
    counts = store.load(conn, FAQS, emb, graph)
    assert counts["faqs"] == 5 and counts["faq_vectors"] == 10 and counts["entities"] == len(graph.by_entity)

    for q in ("withdraw from the ECO scheme", "provisional refund timeline", "rate on tea"):
        mem = index.dense_scores(q)
        mem_top = index.faqs[int(np.argmax(mem))].id
        pg_top = store.dense_search(conn, emb.embed_queries([q])[0], emb.name, 1)[0][0]
        assert mem_top == pg_top, q

    pg_n = [fid for fid, _ in store.graph_neighbours(conn, "t-001", 1, common_cutoff=8)]
    assert pg_n == ["t-002"]
    assert store.keyword_search(conn, "refund threshold", 1)[0][0] == "t-004"
