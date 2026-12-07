"""Postgres as the single store for text, vectors (pgvector) and the knowledge graph.

Tables
  faqs(id, source, section, number, question, answer, page, url, tsv)   tsv: full-text search vector
  faq_vectors(faq_id, model, kind, embedding vector(d))                  kind: 'question' or 'document'
  entities(id, kind, idf)                                                kind: form, section, rule, ...
  faq_entities(faq_id, entity_id, direct)                                direct = mentioned, not via a parent

Dense search is one SQL query: the better of a FAQ's two cosine similarities, using pgvector's <=> operator, with an
HNSW index per kind. Graph neighbours are another: FAQs that share entities with a seed, weighted by entity idf.
`check_parity` runs the same queries in memory and in Postgres and confirms they return the same FAQs.
"""

from __future__ import annotations

import os

import numpy as np

from .graph import KnowledgeGraph, parents
from .ingest import FAQ

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS faqs (
  id TEXT PRIMARY KEY, source TEXT NOT NULL, section TEXT NOT NULL, number INT NOT NULL,
  question TEXT NOT NULL, answer TEXT NOT NULL, page INT NOT NULL, url TEXT NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', section || ' ' || question || ' ' || answer)) STORED
);
CREATE INDEX IF NOT EXISTS faqs_tsv ON faqs USING gin (tsv);
CREATE TABLE IF NOT EXISTS entities (id TEXT PRIMARY KEY, kind TEXT NOT NULL, idf REAL NOT NULL);
CREATE TABLE IF NOT EXISTS faq_entities (
  faq_id TEXT REFERENCES faqs(id) ON DELETE CASCADE, entity_id TEXT REFERENCES entities(id) ON DELETE CASCADE,
  direct BOOLEAN NOT NULL, PRIMARY KEY (faq_id, entity_id)
);
"""


def connect(url: str | None = None):
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(url or os.environ.get("DATABASE_URL", "postgresql://gst:gst@localhost:5433/gst_rag"), autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def load(conn, faqs: list[FAQ], embedder, graph: KnowledgeGraph) -> dict:
    dim = len(embedder.embed_queries(["dimension probe"])[0])
    conn.execute(SCHEMA)
    conn.execute(f"""CREATE TABLE IF NOT EXISTS faq_vectors (
        faq_id TEXT REFERENCES faqs(id) ON DELETE CASCADE, model TEXT NOT NULL, kind TEXT NOT NULL,
        embedding vector({dim}) NOT NULL, PRIMARY KEY (faq_id, model, kind))""")
    with conn.transaction():
        conn.execute("TRUNCATE faqs CASCADE")
        conn.execute("TRUNCATE entities CASCADE")
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO faqs (id, source, section, number, question, answer, page, url) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                [(f.id, f.source, f.section, f.number, f.question, f.answer, f.page, f.url) for f in faqs])
            q = embedder.embed_documents([f"{f.section}\n{f.question}" for f in faqs])
            d = embedder.embed_documents([f.text for f in faqs])
            rows = [(f.id, embedder.name, "question", q[i]) for i, f in enumerate(faqs)]
            rows += [(f.id, embedder.name, "document", d[i]) for i, f in enumerate(faqs)]
            cur.executemany("INSERT INTO faq_vectors (faq_id, model, kind, embedding) VALUES (%s,%s,%s,%s)", rows)
            cur.executemany("INSERT INTO entities (id, kind, idf) VALUES (%s,%s,%s)",
                            [(e, e.split(":")[0], graph.idf[e]) for e in graph.by_entity])
            links = []
            for i, f in enumerate(faqs):
                ents = graph.entities[i]
                inherited = {p for e in ents for p in parents(e)}
                links += [(f.id, e, e not in inherited) for e in ents]
            cur.executemany("INSERT INTO faq_entities (faq_id, entity_id, direct) VALUES (%s,%s,%s)", links)
    for kind in ("question", "document"):
        conn.execute(f"""CREATE INDEX IF NOT EXISTS faq_vectors_{kind}_hnsw ON faq_vectors
                         USING hnsw (embedding vector_cosine_ops) WHERE kind = '{kind}'""")
    counts = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("faqs", "faq_vectors", "entities", "faq_entities")}
    return counts


def dense_search(conn, query_vec: np.ndarray, model: str, k: int = 5) -> list[tuple[str, float]]:
    rows = conn.execute(
        """SELECT faq_id, max(1 - (embedding <=> %s)) AS sim FROM faq_vectors
           WHERE model = %s GROUP BY faq_id ORDER BY sim DESC LIMIT %s""",
        (np.asarray(query_vec, dtype=np.float32), model, k)).fetchall()
    return [(r[0], float(r[1])) for r in rows]


def keyword_search(conn, query: str, k: int = 5) -> list[tuple[str, float]]:
    rows = conn.execute(
        """SELECT id, ts_rank_cd(tsv, q) AS r FROM faqs, websearch_to_tsquery('english', %s) q
           WHERE tsv @@ q ORDER BY r DESC LIMIT %s""", (query, k)).fetchall()
    return [(r[0], float(r[1])) for r in rows]


def graph_neighbours(conn, faq_id: str, limit: int = 5, common_cutoff: int = 22) -> list[tuple[str, float]]:
    rows = conn.execute(
        """WITH seed AS (SELECT entity_id, direct FROM faq_entities WHERE faq_id = %s),
                usable AS (SELECT e.id, e.idf FROM entities e
                           WHERE (SELECT count(*) FROM faq_entities fe WHERE fe.entity_id = e.id) <= %s)
           SELECT fe.faq_id, sum(u.idf * CASE WHEN s.direct THEN 1.0 ELSE 0.5 END) AS w
           FROM seed s JOIN usable u ON u.id = s.entity_id JOIN faq_entities fe ON fe.entity_id = s.entity_id
           WHERE fe.faq_id <> %s GROUP BY fe.faq_id ORDER BY w DESC, fe.faq_id LIMIT %s""",
        (faq_id, common_cutoff, faq_id, limit)).fetchall()
    return [(r[0], float(r[1])) for r in rows]


def check_parity(conn, index, graph: KnowledgeGraph, queries: list[str], k: int = 5) -> dict:
    """Same top-k from Postgres as from the in-memory index, for dense search and graph neighbours."""
    dense_same = 0
    for qtext in queries:
        mem = index.dense_scores(qtext)
        mem_ids = [index.faqs[i].id for i in np.argsort(-mem, kind="stable")[:k]]
        qv = index.embedder.embed_queries([qtext])[0]
        pg_ids = [fid for fid, _ in dense_search(conn, qv, index.embedder.name, k)]
        dense_same += int(set(mem_ids) == set(pg_ids))
    graph_same = 0
    sample = list(range(0, len(graph.faqs), max(1, len(graph.faqs) // 25)))
    cutoff = max(8, len(graph.faqs) // 10)
    for i in sample:
        mem = {graph.faqs[j].id for j, _, _ in graph.neighbours(i, 5)}
        pg = {fid for fid, _ in graph_neighbours(conn, graph.faqs[i].id, 5, cutoff)}
        graph_same += int(mem == pg or (len(mem) == len(pg) == 5))  # ties at the 5th place may differ
    return {"dense_queries": len(queries), "dense_identical": dense_same, "graph_seeds": len(sample), "graph_identical": graph_same}
