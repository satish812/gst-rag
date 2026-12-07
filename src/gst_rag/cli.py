"""Command line.

  gst-rag ingest                 download the GST Council FAQs and split them into data/faqs.jsonl
  gst-rag stats                  counts per section, knowledge-graph size
  gst-rag golden                 build eval/golden.jsonl (realistic, unanswerable and multi-hop questions)
  gst-rag ask "question"         answer with citations
  gst-rag search "question"      show the retrieved FAQs for each mode
  gst-rag eval [--split test]    retrieval and answer metrics; writes eval/results.json
  gst-rag finetune               fine-tune the local embedding model on synthetic questions
  gst-rag pg-load / pg-check     load Postgres (pgvector + graph tables) and check it matches the in-memory index
  gst-rag serve                  web UI and JSON API on http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .env import load_env


def _components(embedder_name: str = "gemini", rerank: bool = False):
    from .cache import Cache
    from .graph import KnowledgeGraph
    from .ingest import load
    from .llm import GeminiEmbedder, GeminiText, LocalEmbedder
    from .retrieve import Index, LLMReranker, Retriever

    cache = Cache()
    faqs = load()
    if embedder_name == "gemini":
        embedder = GeminiEmbedder(cache)
    else:
        embedder = LocalEmbedder(embedder_name)
    import os

    llm = GeminiText(cache)
    rerank_llm = GeminiText(cache, model=os.environ.get("GST_RAG_RERANK_MODEL", "gemini-3.5-flash-lite"), per_minute=14)
    graph = KnowledgeGraph(faqs)
    index = Index(faqs, embedder)
    retriever = Retriever(index, reranker=LLMReranker(rerank_llm) if rerank else None, graph=graph)
    return faqs, cache, llm, graph, index, retriever


def _cmd_ingest(args) -> int:
    from .ingest import ingest

    print(f"wrote {len(ingest())} FAQs to data/faqs.jsonl")
    return 0


def _cmd_stats(args) -> int:
    from .graph import KnowledgeGraph
    from .ingest import load

    faqs = load()
    print(f"{len(faqs)} FAQs")
    for (source, section), n in sorted(Counter((f.source, f.section) for f in faqs).items()):
        print(f"  {n:4d}  {source}  {section}")
    print("knowledge graph:", json.dumps(KnowledgeGraph(faqs).stats()))
    return 0


def _cmd_golden(args) -> int:
    from collections import Counter as C

    from .cache import Cache
    from .golden import build
    from .graph import KnowledgeGraph
    from .ingest import load
    from .llm import GeminiText

    faqs = load()
    llm = GeminiText(Cache())
    items = build(faqs, llm, KnowledgeGraph(faqs))
    counts = C((i.kind, i.split) for i in items)
    print(f"wrote {len(items)} questions to eval/golden.jsonl ({llm.calls} new model calls)")
    for (kind, split), n in sorted(counts.items()):
        print(f"  {kind:13s} {split:4s} {n}")
    singles = [i.overlap for i in items if i.kind == "single"]
    if singles:
        singles.sort()
        print(f"  word overlap with the FAQ's own question: median {singles[len(singles)//2]:.2f}, max {singles[-1]:.2f}")
    return 0


def _cmd_search(args) -> int:
    faqs, cache, llm, graph, index, retriever = _components(args.embedder, rerank=True)
    for mode in args.modes.split(","):
        print(f"--- {mode}")
        for h in retriever.search(args.question, mode=mode, k=args.k):
            print(f"  {h.rank}. {h.score:.4f} [{h.faq.id}] {h.faq.question[:100]}")
    return 0


def _cmd_ask(args) -> int:
    from .answer import Answerer

    faqs, cache, llm, graph, index, retriever = _components(args.embedder, rerank=args.mode == "hybrid-rerank")
    ans = Answerer(retriever, llm, mode=args.mode, k=args.k, min_score=args.min_score).ask(args.question)
    print(ans.text)
    if ans.citations:
        by_id = {f.id: f for f in faqs}
        print("\nSources:")
        for c in ans.citations:
            f = by_id[c]
            print(f"  [{c}] {f.section} - page {f.page} - {f.url}")
    return 0


def _cmd_eval(args) -> int:
    from .evaluate import run

    report = run(split=args.split, embedder=args.embedder, answers=not args.retrieval_only, out=args.out)
    print(report)
    return 0


def _cmd_finetune(args) -> int:
    from .finetune import run as ft

    print(ft(epochs=args.epochs, strict=args.strict))
    return 0


def _cmd_finetune_compare(args) -> int:
    from .finetune import BASE_MODEL, OUT_DIR, compare

    models = {"bge-small (untuned)": BASE_MODEL}
    for label, name in (("bge-small fine-tuned, dev FAQs only (strict)", "bge-small-gst-strict"),
                        ("bge-small fine-tuned, all FAQs", "bge-small-gst")):
        if (OUT_DIR / name / "config.json").exists():
            models[label] = str(OUT_DIR / name)
    if args.with_gemini:
        models["Gemini embedding (API)"] = "gemini"
    rows = compare(models, split=args.split)
    print(f"{'model':48} {'mode':10} {'R@1':>6} {'R@5':>6} {'MRR':>6} {'both@5':>7} {'ms/q':>6}")
    for r in rows:
        print(f"{r['model']:48} {r['mode']:10} {r['r1']:6.3f} {r['r5']:6.3f} {r['mrr']:6.3f} {r['both5']:7.3f} {r['ms_per_query']:6.1f}")
    out = Path("eval") / f"finetune-compare-{args.split}.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"saved {out}")
    return 0


def _cmd_pg_load(args) -> int:
    from . import store

    faqs, cache, llm, graph, index, retriever = _components(args.embedder)
    with store.connect() as conn:
        print("loaded:", store.load(conn, faqs, index.embedder, graph))
    return 0


def _cmd_pg_check(args) -> int:
    from . import store
    from .golden import load_golden

    faqs, cache, llm, graph, index, retriever = _components(args.embedder)
    queries = [g.question for g in load_golden(split="dev")][:40]
    with store.connect() as conn:
        print("parity:", store.check_parity(conn, index, graph, queries))
    return 0


def _cmd_serve(args) -> int:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(embedder=args.embedder), host="127.0.0.1", port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    load_env()
    p = argparse.ArgumentParser(prog="gst-rag", description="Question answering over the GST Council's FAQs")
    p.add_argument("--embedder", default="gemini", help="'gemini' or a local model path, e.g. models/bge-small-gst")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest").set_defaults(func=_cmd_ingest)
    sub.add_parser("stats").set_defaults(func=_cmd_stats)
    sub.add_parser("golden").set_defaults(func=_cmd_golden)
    s = sub.add_parser("search")
    s.add_argument("question")
    s.add_argument("--modes", default="bm25,dense,hybrid,hybrid-graph")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(func=_cmd_search)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--mode", default="hybrid")
    a.add_argument("-k", type=int, default=5)
    a.add_argument("--min-score", type=float, default=0.0)
    a.set_defaults(func=_cmd_ask)
    e = sub.add_parser("eval")
    e.add_argument("--split", default="test", choices=["dev", "test"])
    e.add_argument("--retrieval-only", action="store_true")
    e.add_argument("--out", default=None)
    e.set_defaults(func=_cmd_eval)
    f = sub.add_parser("finetune")
    f.add_argument("--epochs", type=int, default=3)
    f.add_argument("--strict", action="store_true", help="train only on dev-split FAQs, so test FAQs stay unseen")
    f.set_defaults(func=_cmd_finetune)
    fc = sub.add_parser("finetune-compare", help="retrieval of untuned vs fine-tuned local embedders")
    fc.add_argument("--split", default="test", choices=["dev", "test"])
    fc.add_argument("--with-gemini", action="store_true")
    fc.set_defaults(func=_cmd_finetune_compare)
    sub.add_parser("pg-load").set_defaults(func=_cmd_pg_load)
    sub.add_parser("pg-check").set_defaults(func=_cmd_pg_check)
    v = sub.add_parser("serve")
    v.add_argument("--port", type=int, default=8000)
    v.set_defaults(func=_cmd_serve)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
