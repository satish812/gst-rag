"""Fine-tune a small open embedding model (BAAI/bge-small-en-v1.5) for GST retrieval, on the CPU.

Training data is synthetic and separate from the evaluation set:
  * Gemini writes three new questions per FAQ with a different prompt from the one that wrote the test questions
    (different user types: an accountant, a first-time seller, a short search query). Test questions are never used.
  * Each (question, FAQ) pair gets a hard negative: a FAQ that BM25 ranks highly for the question but is the wrong
    answer, so the model learns fine distinctions (refund timeline vs refund threshold) rather than topic matching.
Loss: MultipleNegativesRankingLoss (the other FAQs in the batch also act as negatives).

Two settings are reported:
  default  trained on questions for all FAQs: what a deployed system would do (it knows its own corpus)
  --strict trained only on FAQs whose questions are in the dev split: every test FAQ is unseen during training
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

BASE_MODEL = "BAAI/bge-small-en-v1.5"
OUT_DIR = Path("models")
TRAIN_FILE = Path("eval/train_queries.jsonl")

TRAIN_SYSTEM = """You create training questions for a GST search engine. For EACH FAQ given, write THREE different questions that the FAQ answers:
1. how an accountant or tax consultant would ask it (precise, may use correct GST terms),
2. how a first-time online seller with little tax knowledge would ask it (simple words, describes their situation),
3. a short search-box query of 3 to 7 words.
Do not copy the FAQ's wording. Reply with JSON only: {"items": [{"id": "<faq id>", "questions": ["...", "...", "..."]}]}"""


def generate_training_queries(faqs, llm, path: Path = TRAIN_FILE) -> dict[str, list[str]]:
    if path.exists():
        return {r["id"]: r["questions"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}
    out: dict[str, list[str]] = {}
    for s in range(0, len(faqs), 8):
        batch = faqs[s : s + 8]
        prompt = "\n\n".join(f"[{f.id}] ({f.section})\nQ: {f.question}\nA: {f.answer[:500]}" for f in batch)
        reply = llm.complete(prompt, system=TRAIN_SYSTEM, json_mode=True, kind="train-queries")
        try:
            for item in json.loads(reply).get("items", []):
                qs = [q.strip() for q in item.get("questions", []) if isinstance(q, str) and len(q.strip()) > 3]
                if item.get("id") in {f.id for f in batch} and qs:
                    out[item["id"]] = qs[:3]
        except (json.JSONDecodeError, AttributeError):
            continue
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps({"id": k, "questions": v}, ensure_ascii=False) for k, v in out.items()) + "\n", encoding="utf-8")
    return out


def build_triplets(faqs, queries: dict[str, list[str]], allowed: set[str], test_questions: set[str], seed: int = 3):
    from .bm25 import BM25
    from .text import tokenize

    bm = BM25([tokenize(f.text) for f in faqs])
    rng = random.Random(seed)
    triplets = []
    for i, f in enumerate(faqs):
        if f.id not in allowed:
            continue
        for q in queries.get(f.id, []):
            if q in test_questions:
                continue  # belt and braces: never train on an evaluation question
            scores = bm.scores(tokenize(q))
            order = [j for j in np.argsort(-scores) if j != i][:5]
            neg = faqs[rng.choice(order)] if order else faqs[(i + 1) % len(faqs)]
            triplets.append((q, f.text, neg.text))
    rng.shuffle(triplets)
    return triplets


def train(triplets, out: Path, epochs: int = 3, batch_size: int = 16, lr: float = 2e-5, max_seq_length: int = 256) -> Path:
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss

    from .llm import LocalEmbedder

    model = SentenceTransformer(BASE_MODEL, device="cpu")
    model.max_seq_length = max_seq_length
    ds = Dataset.from_dict({"anchor": [LocalEmbedder.QUERY_PREFIX + a for a, _, _ in triplets],
                            "positive": [p for _, p, _ in triplets], "negative": [n for _, _, n in triplets]})
    args = SentenceTransformerTrainingArguments(output_dir=str(out / "_checkpoints"), num_train_epochs=epochs,
                                                per_device_train_batch_size=batch_size, learning_rate=lr, warmup_ratio=0.1,
                                                seed=42, save_strategy="no", logging_steps=20, report_to=[], use_cpu=True)
    # In-batch negatives: every other FAQ in the batch is a negative, so the batch size matters for quality.
    # The cached (GradCache) version computes the same loss as the plain one at this batch size, but encodes
    # mini-batches of 4 and caches gradients, so training fits in about 1 GB of RAM on a laptop CPU.
    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=4)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss)
    trainer.train()
    model.save(str(out))
    return out


def compare(models: dict[str, str], split: str = "test") -> list[dict]:
    """Retrieval on the held-out split for each embedder: no API calls for local models (Gemini's are cached)."""
    from .cache import Cache
    from .evaluate import score_retrieval
    from .golden import load_golden
    from .ingest import load
    from .llm import GeminiEmbedder, LocalEmbedder
    from .retrieve import Index, Retriever

    faqs = load()
    items = load_golden(split=split)
    rows = []
    for label, path in models.items():
        emb = GeminiEmbedder(Cache()) if path == "gemini" else LocalEmbedder(path)
        r = Retriever(Index(faqs, emb))
        for mode in ("dense-doc", "dense"):
            s = score_retrieval(r, items, mode)
            rows.append({"model": label, "mode": mode, "r1": s.r1, "r3": s.r3, "r5": s.r5, "mrr": s.mrr, "both5": s.both5, "ms_per_query": round(s.ms_per_query, 1)})
    return rows


def run(epochs: int = 3, strict: bool = False) -> str:
    from .cache import Cache
    from .golden import load_golden, split_faqs
    from .ingest import load
    from .llm import GeminiText

    faqs = load()
    queries = generate_training_queries(faqs, GeminiText(Cache()))
    splits = split_faqs(faqs)
    allowed = {fid for fid, s in splits.items() if s == "dev"} if strict else {f.id for f in faqs}
    test_questions = {g.question for g in load_golden()}
    triplets = build_triplets(faqs, queries, allowed, test_questions)
    out = OUT_DIR / ("bge-small-gst-strict" if strict else "bge-small-gst")
    train(triplets, out, epochs=epochs)
    return f"trained {out} on {len(triplets)} triplets from {len(allowed)} FAQs ({sum(len(v) for v in queries.values())} synthetic questions available)"
