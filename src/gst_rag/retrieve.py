"""Retrieval: keyword (BM25), dense vectors, and hybrid fusion, plus an optional LLM re-ranker.

Dense retrieval embeds every FAQ twice: the question alone, and the whole record (section + question + answer). A
user's question is usually closest to the FAQ's own question, but sometimes only the answer contains the words that
matter, so a FAQ's dense score is the better of its two similarities ("multi-vector" retrieval).

Hybrid mode fuses the BM25 ranking and the dense ranking with Reciprocal Rank Fusion: score = sum of 1 / (k + rank).
RRF needs no score calibration between the two systems, which is why it is the default way to combine them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .ingest import FAQ
from .text import tokenize

MODES = ("bm25", "dense-doc", "dense", "hybrid", "dense-graph", "hybrid-graph", "dense-rerank", "hybrid-rerank", "dense-graph-rerank")


@dataclass
class Hit:
    faq: FAQ
    score: float
    rank: int


class Index:
    def __init__(self, faqs: list[FAQ], embedder=None) -> None:
        self.faqs = faqs
        self.bm25 = BM25([tokenize(f.text) for f in faqs])
        self.embedder = embedder
        self.q_vecs = self.d_vecs = None
        if embedder is not None and faqs:
            self.q_vecs = embedder.embed_documents([f"{f.section}\n{f.question}" for f in faqs])
            self.d_vecs = embedder.embed_documents([f.text for f in faqs])

    # --- individual rankers -------------------------------------------------------------------------------------

    def bm25_scores(self, query: str) -> np.ndarray:
        return self.bm25.scores(tokenize(query))

    def dense_scores(self, query: str, multi_vector: bool = True) -> np.ndarray:
        if self.embedder is None:
            raise RuntimeError("this index was built without an embedder")
        q = self.embedder.embed_queries([query])[0]
        doc = self.d_vecs @ q
        return np.maximum(self.q_vecs @ q, doc) if multi_vector else doc


def _ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def rrf(rankings: list[np.ndarray], k: int = 60, weights: list[float] | None = None) -> np.ndarray:
    weights = weights or [1.0] * len(rankings)
    return sum(w / (k + r) for w, r in zip(weights, rankings))


class Retriever:
    def __init__(self, index: Index, rrf_k: int = 60, bm25_weight: float = 1.0, dense_weight: float = 1.0, reranker=None,
                 graph=None, graph_seeds: int = 3, graph_weight: float = 0.5) -> None:
        self.index = index
        self.rrf_k, self.bm25_weight, self.dense_weight = rrf_k, bm25_weight, dense_weight
        self.reranker = reranker
        self.graph, self.graph_seeds, self.graph_weight = graph, graph_seeds, graph_weight

    @staticmethod
    def parse_mode(mode: str) -> tuple[str, bool, bool]:
        """'dense-graph-rerank' -> ('dense', graph=True, rerank=True). Bases: bm25, dense, dense-doc, hybrid."""
        parts = mode.split("-")
        rerank = parts[-1] == "rerank"
        if rerank:
            parts = parts[:-1]
        graph = bool(parts) and parts[-1] == "graph"
        if graph:
            parts = parts[:-1]
        base = "-".join(parts)
        if base not in ("bm25", "dense", "dense-doc", "hybrid"):
            raise ValueError(f"unknown mode {mode!r}: base must be bm25, dense, dense-doc or hybrid, optionally + -graph, -rerank")
        return base, graph, rerank

    def base_scores(self, query: str, base: str) -> np.ndarray:
        if base == "bm25":
            return self.index.bm25_scores(query)
        if base == "dense":
            return self.index.dense_scores(query, multi_vector=True)
        if base == "dense-doc":
            return self.index.dense_scores(query, multi_vector=False)
        bm = _ranks(self.index.bm25_scores(query))
        dn = _ranks(self.index.dense_scores(query, multi_vector=True))
        return rrf([bm, dn], k=self.rrf_k, weights=[self.bm25_weight, self.dense_weight])

    def graph_boost(self, base: np.ndarray) -> np.ndarray:
        """Pull FAQs linked to the top seeds upward. Scores are min-max normalised first, so `graph_weight` means the
        same thing whatever the base retriever: a neighbour gains graph_weight x (seed score) x (link strength)."""
        if self.graph is None or not len(base):
            return base
        lo, hi = float(base.min()), float(base.max())
        norm = (base - lo) / (hi - lo) if hi > lo else np.zeros_like(base)
        boosted = norm.copy()
        for s in np.argsort(-norm, kind="stable")[: self.graph_seeds]:
            nbrs = self.graph.neighbours(int(s))
            if not nbrs:
                continue
            max_w = nbrs[0][1]
            for j, w, _ in nbrs:
                if norm[j] >= norm[s]:
                    continue  # already ranked above the seed: nothing to pull up
                lifted = norm[j] + self.graph_weight * float(norm[s]) * (w / max_w)
                boosted[j] = max(boosted[j], min(lifted, float(norm[s]) - 1e-6))  # rise toward the seed, never past it
        return boosted

    def scores(self, query: str, mode: str = "hybrid") -> np.ndarray:
        base, graph, _ = self.parse_mode(mode)
        s = self.base_scores(query, base)
        return self.graph_boost(s) if graph else s

    def search(self, query: str, mode: str = "hybrid", k: int = 5) -> list[Hit]:
        _, _, rerank = self.parse_mode(mode)
        s = self.scores(query, mode)
        top = np.argsort(-s, kind="stable")[: max(k, 10) if rerank else k]
        hits = [Hit(self.index.faqs[i], float(s[i]), r) for r, i in enumerate(top, start=1)]
        if rerank and self.reranker is not None:
            hits = self.reranker.rerank(query, hits)
        return hits[:k]


class LLMReranker:
    """Listwise re-ranking: the model sees the question and the top candidates and returns their order.

    Only the order is taken from the model; ids it invents are ignored and candidates it drops keep their original
    relative order at the end, so a bad reply can never remove the right answer from the list.
    """

    SYSTEM = (
        "You rank GST FAQ entries by how directly they answer a user's question. Reply with JSON only: "
        '{"ranking": ["id", ...]} listing the candidate ids from most to least relevant.'
    )

    def __init__(self, llm) -> None:
        self.llm = llm

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        listing = "\n\n".join(f"[{h.faq.id}] {h.faq.section}\nQ: {h.faq.question}\nA: {h.faq.answer[:500]}" for h in hits)
        reply = self.llm.complete(f"Question: {query}\n\nCandidates:\n{listing}", system=self.SYSTEM, json_mode=True, kind="rerank")
        try:
            order = [i for i in json.loads(reply).get("ranking", []) if isinstance(i, str)]
        except (json.JSONDecodeError, AttributeError):
            return hits
        by_id = {h.faq.id: h for h in hits}
        ranked = [by_id[i] for i in dict.fromkeys(order) if i in by_id]
        ranked += [h for h in hits if h.faq.id not in {r.faq.id for r in ranked}]
        return [Hit(h.faq, h.score, r) for r, h in enumerate(ranked, start=1)]
