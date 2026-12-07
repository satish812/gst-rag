"""Evaluation: retrieval for every mode, tuning on dev only, then answer quality on test.

Retrieval (no model calls beyond cached query embeddings)
  single questions   recall@1, recall@3, recall@5, MRR@10
  multi-hop          both@5 (both gold FAQs in the top 5), any@5
Tuning on the dev split
  RRF k, BM25 vs dense weight, graph weight and seeds: grid search, best dev MRR (multi both@5 breaks ties)
  abstain threshold: the hybrid top score that best separates answerable from unanswerable dev questions
Answers on the test split (model calls, cached)
  correctness and faithfulness by an LLM judge (5 items per call), citation accuracy, refusal accuracy
"""

from __future__ import annotations

import itertools
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .answer import Answerer
from .golden import GoldItem, load_golden

RERANK_SAMPLE = 40
ANSWER_SAMPLE = 40


@dataclass
class RetrievalScore:
    mode: str
    n_single: int = 0
    r1: float = 0.0
    r3: float = 0.0
    r5: float = 0.0
    mrr: float = 0.0
    n_multi: int = 0
    both5: float = 0.0
    any5: float = 0.0
    ms_per_query: float = 0.0
    misses: list[str] = field(default_factory=list)


def score_retrieval(retriever, items: list[GoldItem], mode: str) -> RetrievalScore:
    s = RetrievalScore(mode)
    singles = [i for i in items if i.kind == "single"]
    multis = [i for i in items if i.kind == "multi"]
    t0 = time.perf_counter()
    for it in singles:
        ids = [h.faq.id for h in retriever.search(it.question, mode=mode, k=10)]
        rank = ids.index(it.gold[0]) + 1 if it.gold[0] in ids else None
        s.r1 += rank == 1
        s.r3 += bool(rank and rank <= 3)
        s.r5 += bool(rank and rank <= 5)
        s.mrr += 1 / rank if rank else 0.0
        if not rank or rank > 5:
            s.misses.append(it.id)
    for it in multis:
        ids = [h.faq.id for h in retriever.search(it.question, mode=mode, k=5)]
        hit = [g in ids for g in it.gold]
        s.both5 += all(hit)
        s.any5 += any(hit)
    n_q = len(singles) + len(multis)
    s.ms_per_query = 1000 * (time.perf_counter() - t0) / max(n_q, 1)
    s.n_single, s.n_multi = len(singles), len(multis)
    for attr in ("r1", "r3", "r5", "mrr"):
        setattr(s, attr, round(getattr(s, attr) / max(len(singles), 1), 4))
    for attr in ("both5", "any5"):
        setattr(s, attr, round(getattr(s, attr) / max(len(multis), 1), 4))
    return s


def tune(retriever, dev: list[GoldItem]) -> dict:
    """Grid search on dev only. Returns the chosen settings and their dev scores.

    The BM25 weight grid includes 0 (pure dense ranks) so the search can conclude that keywords do not help.
    The graph is tuned on top of whichever base (dense or hybrid) scored higher on dev.
    """
    best, best_key = None, (-1.0, -1.0)
    for k, bw in itertools.product((10, 30, 60), (0.0, 0.25, 0.5, 1.0)):
        retriever.rrf_k, retriever.bm25_weight = k, bw
        sc = score_retrieval(retriever, dev, "hybrid")
        key = (sc.mrr, sc.both5)
        if key > best_key:
            best_key, best = key, {"rrf_k": k, "bm25_weight": bw, "dev_hybrid_mrr": sc.mrr}
    retriever.rrf_k, retriever.bm25_weight = best["rrf_k"], best["bm25_weight"]
    dense_dev = score_retrieval(retriever, dev, "dense")
    base = "dense" if (dense_dev.mrr, dense_dev.both5) >= best_key else "hybrid"
    gbest, gkey = None, (-1.0, -1.0)
    for gw, seeds in itertools.product((0.0, 0.1, 0.2, 0.35, 0.5), (1, 2, 3)):
        retriever.graph_weight, retriever.graph_seeds = gw, seeds
        sc = score_retrieval(retriever, dev, f"{base}-graph")
        key = (sc.both5, sc.mrr)
        if key > gkey:
            gkey, gbest = key, {"graph_weight": gw, "graph_seeds": seeds, "dev_graph_both5": sc.both5, "dev_graph_mrr": sc.mrr}
    retriever.graph_weight, retriever.graph_seeds = gbest["graph_weight"], gbest["graph_seeds"]
    return {**best, "dev_dense_mrr": dense_dev.mrr, "best_base": base, **gbest}


def tune_abstain(retriever, dev: list[GoldItem], mode: str = "hybrid") -> dict:
    """Pick the top-score threshold that best separates answerable from unanswerable dev questions."""
    pos = [retriever.search(i.question, mode=mode, k=1)[0].score for i in dev if i.kind != "unanswerable"]
    neg = [retriever.search(i.question, mode=mode, k=1)[0].score for i in dev if i.kind == "unanswerable"]
    if not neg:
        return {"min_score": 0.0}
    cands = sorted(set(pos + neg))
    accs = {t: 0.5 * (np.mean([p >= t for p in pos]) + np.mean([n < t for n in neg])) for t in cands}
    # balanced accuracy, so 9 answerable questions per unanswerable one do not swamp the refusals
    best_acc = max(accs.values())
    best = [t for t, a in accs.items() if a == best_acc]
    # among equally good thresholds take the middle of the gap (largest margin), not its edge
    lo = max([n for n in neg if n < min(best)], default=min(best))
    t = (lo + min(best)) / 2 if lo < min(best) else min(best)
    return {"min_score": float(t), "dev_balanced_accuracy": round(float(best_acc), 4), "dev_answerable": len(pos),
            "dev_unanswerable": len(neg), "dev_gap": [round(float(lo), 4), round(float(min(best)), 4)]}


JUDGE_SYSTEM = """You grade answers from a GST question-answering system. For EACH item you get the user's question, the reference FAQ entries that contain the correct answer, the FAQ entries the system cited, and the system's answer.
Return JSON only: {"grades": [{"item": <n>, "correct": "yes"|"partial"|"no", "faithful": "yes"|"no", "why": "<max 15 words>"}]}
- correct: does the answer give the right information for the question according to the reference entries? "partial" if it is right but misses something important.
- faithful: is every factual claim in the answer supported by the CITED entries (not outside knowledge)?"""


def judge(llm, rows: list[dict]) -> list[dict]:
    grades: dict[int, dict] = {}
    for s in range(0, len(rows), 5):
        chunk = rows[s : s + 5]
        parts = []
        for n, r in enumerate(chunk, start=s + 1):
            parts.append(f"Item {n}\nQuestion: {r['question']}\nReference entries:\n{r['reference']}\nCited entries:\n{r['cited']}\nAnswer: {r['answer']}")
        reply = llm.complete("\n\n=====\n\n".join(parts), system=JUDGE_SYSTEM, json_mode=True, kind="judge")
        try:
            for g in json.loads(reply).get("grades", []):
                grades[int(g["item"])] = g
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError):
            pass
    return [grades.get(i + 1, {"correct": "ungraded", "faithful": "ungraded", "why": "judge reply unreadable"}) for i in range(len(rows))]


def _entries(faqs) -> str:
    return "\n".join(f"[{f.id}] Q: {f.question} A: {f.answer[:700]}" for f in faqs)


def evaluate_answers(answerer: Answerer, llm, items: list[GoldItem], by_id: dict) -> dict:
    rows, results = [], []
    for it in items:
        t0 = time.perf_counter()
        ans = answerer.ask(it.question)
        ms = 1000 * (time.perf_counter() - t0)
        results.append((it, ans, ms))
        if it.kind != "unanswerable" and not ans.refused:
            rows.append({"question": it.question, "reference": _entries([by_id[g] for g in it.gold]),
                         "cited": _entries([by_id[c] for c in ans.citations]), "answer": ans.text})
    grades = iter(judge(llm, rows))
    out = {"n": len(items), "answerable": 0, "answered": 0, "correct": 0, "partial": 0, "faithful": 0, "graded": 0,
           "citation_hit": 0, "unanswerable": 0, "refused_unanswerable": 0, "refused_answerable": 0, "examples": []}
    lat = []
    for it, ans, ms in results:
        lat.append(ms)
        if it.kind == "unanswerable":
            out["unanswerable"] += 1
            out["refused_unanswerable"] += ans.refused
            continue
        out["answerable"] += 1
        if ans.refused:
            out["refused_answerable"] += 1
            continue
        out["answered"] += 1
        out["citation_hit"] += bool(set(ans.citations) & set(it.gold))
        g = next(grades)
        if g["correct"] != "ungraded":
            out["graded"] += 1
            out["correct"] += g["correct"] == "yes"
            out["partial"] += g["correct"] == "partial"
            out["faithful"] += g["faithful"] == "yes"
        if len(out["examples"]) < 4 and g.get("correct") == "yes":
            out["examples"].append({"question": it.question, "answer": ans.text})
    out["median_ms"] = round(float(np.median(lat)), 1) if lat else 0.0
    return out


def run(split: str = "test", embedder: str = "gemini", answers: bool = True, out: str | None = None) -> str:
    from .cli import _components

    faqs, cache, llm, graph, index, retriever = _components(embedder, rerank=True)
    by_id = {f.id: f for f in faqs}
    dev, test = load_golden(split="dev"), load_golden(split=split)
    index.embedder.embed_queries([i.question for i in dev + test])  # one batched pass; every later search hits the cache

    settings = tune(retriever, dev)
    base = settings["best_base"]
    use_graph = settings["graph_weight"] > 0
    pipeline = f"{base}-graph" if use_graph else base
    abstain = tune_abstain(retriever, dev, mode=pipeline)

    modes = ["bm25", "dense-doc", "dense", "hybrid", "dense-graph", "hybrid-graph"]
    table = {m: score_retrieval(retriever, test, m) for m in modes}
    rng = random.Random(11)
    sample = [i for i in test if i.kind == "single"]
    rng.shuffle(sample)
    rr_items = sample[:RERANK_SAMPLE] + [i for i in test if i.kind == "multi"]
    rerank_cmp = {m: score_retrieval(retriever, rr_items, m) for m in (pipeline, f"{pipeline}-rerank")}

    report = {"split": split, "embedder": index.embedder.name, "faqs": len(faqs),
              "questions": {"single": sum(i.kind == "single" for i in test), "multi": sum(i.kind == "multi" for i in test),
                            "unanswerable": sum(i.kind == "unanswerable" for i in test)},
              "tuned_on_dev": settings, "abstain": abstain,
              "retrieval": {m: s.__dict__ for m, s in table.items()},
              "rerank_sample": {m: s.__dict__ for m, s in rerank_cmp.items()}}

    rr = rerank_cmp[f"{pipeline}-rerank"]
    best_mode = f"{pipeline}-rerank" if (rr.mrr, rr.both5) > (rerank_cmp[pipeline].mrr, rerank_cmp[pipeline].both5) else pipeline
    report["pipeline"] = best_mode
    Path("eval/settings.json").write_text(json.dumps({**{k: settings[k] for k in ("rrf_k", "bm25_weight", "graph_weight", "graph_seeds")},
                                                      "min_score": abstain["min_score"], "mode": best_mode}, indent=2), encoding="utf-8")
    if answers:
        answerer = Answerer(retriever, llm, mode=best_mode, k=5, min_score=abstain["min_score"])
        ans_items = sample[:ANSWER_SAMPLE] + [i for i in test if i.kind in ("multi", "unanswerable")]
        report["answers"] = {"mode": best_mode, **evaluate_answers(answerer, llm, ans_items, by_id)}

    path = Path(out or f"eval/results-{split}-{index.embedder.name.replace('/', '_').replace(':', '_').replace('@', '_')}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return format_report(report) + f"\n\nsaved {path}"


def format_report(r: dict) -> str:
    lines = [f"split={r['split']} embedder={r['embedder']} faqs={r['faqs']} questions={r['questions']}",
             f"tuned on dev: {r['tuned_on_dev']}", f"abstain: {r['abstain']}", "",
             "mode            R@1    R@3    R@5    MRR    multi both@5  any@5   ms/q"]
    for m, s in r["retrieval"].items():
        lines.append(f"{m:14s} {s['r1']:.3f}  {s['r3']:.3f}  {s['r5']:.3f}  {s['mrr']:.3f}    {s['both5']:.3f}      {s['any5']:.3f}  {s['ms_per_query']:6.1f}")
    lines += ["", f"re-ranker comparison on a fixed sample ({next(iter(r['rerank_sample'].values()))['n_single']} single + multi):"]
    for m, s in r["rerank_sample"].items():
        lines.append(f"{m:14s} {s['r1']:.3f}  {s['r3']:.3f}  {s['r5']:.3f}  {s['mrr']:.3f}    {s['both5']:.3f}      {s['any5']:.3f}")
    if "answers" in r:
        a = r["answers"]
        lines += ["", f"answers ({a['mode']}): answerable={a['answerable']} answered={a['answered']} graded={a['graded']}",
                  f"  correct {a['correct']}/{a['graded']}  partial {a['partial']}  faithful {a['faithful']}/{a['graded']}  citation hit {a['citation_hit']}/{a['answered']}",
                  f"  refused unanswerable {a['refused_unanswerable']}/{a['unanswerable']}  wrongly refused answerable {a['refused_answerable']}/{a['answerable']}  median {a['median_ms']} ms"]
    return "\n".join(lines)
