"""Building the evaluation set: realistic questions with known answers, kept honest.

Three kinds of question, all stored in eval/golden.jsonl (our own wording plus FAQ ids, no GST Council text):

single        one per FAQ, written by Gemini in a user's everyday words. A question whose content words overlap the
              FAQ's own question by more than MAX_OVERLAP is rewritten, so keyword search cannot win by copying.
multi         needs two FAQs that the knowledge graph links (a shared form, section or rule). Gold = both.
unanswerable  hand-written questions that the FAQs do not answer (income tax, PF, company law ...). The right result
              is a refusal.

Every FAQ's question lands in "dev" (30%, used for tuning) or "test" (70%, used only for the final report), split
evenly within each section with a fixed seed.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .graph import KnowledgeGraph
from .ingest import FAQ
from .text import overlap

GOLDEN = Path("eval/golden.jsonl")
MAX_OVERLAP = 0.6
BATCH = 8
SEED = 7

UNANSWERABLE = [
    "What is the last date to file my income tax return this year?",
    "How much TDS should my company deduct on salary payments?",
    "How do I withdraw money from my EPF account before retirement?",
    "What are the income tax slabs under the new regime?",
    "How do I register a private limited company in India?",
    "What stamp duty do I pay when buying a flat in Hyderabad?",
    "How do I apply for a trademark for my brand name?",
    "What is the ESI contribution rate for my employees?",
    "How do I link my PAN card with Aadhaar for income tax?",
    "Can I claim deduction under section 80C for my children's school fees?",
    "What is the minimum wage for shop workers in Telangana?",
    "How much customs duty do I pay on a laptop bought abroad in my baggage?",
    "How do I get an Import Export Code from DGFT?",
    "What is the penalty for filing ROC annual returns late?",
    "How do I open a current account for my proprietorship?",
    "What is the capital gains tax on selling mutual funds after two years?",
    "How do I apply for a Udyam MSME registration certificate?",
    "What is the professional tax amount in Karnataka for salaried staff?",
    "How do I get a FSSAI food licence for my home bakery?",
    "Does my LLP need a statutory audit if turnover is below forty lakh?",
    "What is the advance tax due date for the third instalment?",
    "How do I claim HRA exemption if I pay rent to my parents?",
    "Can a startup get income tax exemption under section 80-IAC?",
    "How do I file a complaint against a builder under RERA?",
    "What is the gratuity amount after five years of service?",
]


@dataclass
class GoldItem:
    id: str
    question: str
    gold: list[str]
    kind: str  # single | multi | unanswerable
    split: str  # dev | test
    overlap: float = 0.0
    notes: dict = field(default_factory=dict)


def split_faqs(faqs: list[FAQ], dev_share: float = 0.3, seed: int = SEED) -> dict[str, str]:
    """FAQ id -> 'dev' or 'test', stratified by section so both halves cover every topic."""
    rng = random.Random(seed)
    by_section: dict[str, list[str]] = defaultdict(list)
    for f in faqs:
        by_section[f.section].append(f.id)
    out = {}
    for ids in by_section.values():
        ids = sorted(ids)
        rng.shuffle(ids)
        n_dev = round(len(ids) * dev_share)
        for i, fid in enumerate(ids):
            out[fid] = "dev" if i < n_dev else "test"
    return out


SINGLE_SYSTEM = """You write realistic questions that Indian small business owners, accountants and online sellers type into a GST help box.
For EACH FAQ given, write ONE question that the FAQ answers.
Rules:
- Use your own everyday words. Do not copy phrases from the FAQ's question; describe the user's situation instead.
- 8 to 25 words. Plain English, as a real person would type it. Do not mention "FAQ" or "GST Council".
- Do not include form or section numbers unless a typical user would already know them.
Reply with JSON only: {"items": [{"id": "<faq id>", "question": "<question>"}]}"""

STRICT_NOTE = "\nThe previous attempt copied too much of the FAQ's wording. Paraphrase much more freely this time."

MULTI_SYSTEM = """You write realistic GST questions that need TWO FAQ entries to answer fully.
For EACH pair given, write ONE question from a business owner's point of view whose complete answer needs facts from BOTH entries.
Use everyday words, 12 to 35 words, and do not copy phrases from the entries.
Reply with JSON only: {"items": [{"pair": <pair number>, "question": "<question>"}]}"""


def _faq_block(f: FAQ) -> str:
    return f"[{f.id}] ({f.section})\nQ: {f.question}\nA: {f.answer[:600]}"


def _parse_items(reply: str) -> list[dict]:
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        return []
    items = data.get("items", []) if isinstance(data, dict) else data
    return [i for i in items if isinstance(i, dict)]


def generate_single(faqs: list[FAQ], llm, splits: dict[str, str]) -> list[GoldItem]:
    by_id = {f.id: f for f in faqs}
    questions: dict[str, str] = {}
    for strict in (False, True):
        todo = [f for f in faqs if f.id not in questions or overlap(questions[f.id], f.question) > MAX_OVERLAP]
        if strict:
            todo = [f for f in todo if f.id in questions]  # second pass only rewrites copies
        for s in range(0, len(todo), BATCH):
            batch = todo[s : s + BATCH]
            reply = llm.complete("\n\n".join(_faq_block(f) for f in batch), system=SINGLE_SYSTEM + (STRICT_NOTE if strict else ""),
                                 json_mode=True, kind="golden-single-strict" if strict else "golden-single")
            for item in _parse_items(reply):
                fid, q = item.get("id"), str(item.get("question", "")).strip()
                if fid in by_id and len(q) > 10:
                    questions[fid] = q
    out = []
    for f in faqs:
        q = questions.get(f.id)
        if not q:
            continue
        ov = overlap(q, f.question)
        if ov > MAX_OVERLAP:
            continue  # still a copy after the rewrite: leave it out rather than inflate keyword scores
        out.append(GoldItem(f"s-{f.id}", q, [f.id], "single", splits[f.id], round(ov, 3)))
    return out


def pick_pairs(graph: KnowledgeGraph, splits: dict[str, str], n: int = 24, seed: int = SEED) -> list[tuple[int, int, list[str]]]:
    """Strongly linked FAQ pairs from different sections or with a shared legal reference (not just a concept)."""
    candidates = []
    seen = set()
    for i in range(len(graph.faqs)):
        for j, w, shared in graph.neighbours(i, 3):
            key = tuple(sorted((i, j)))
            if key in seen:
                continue
            seen.add(key)
            legal = [e for e in shared if not e.startswith("concept:")]
            if legal:
                candidates.append((w, i, j, shared))
    candidates.sort(key=lambda c: -c[0])
    rng = random.Random(seed)
    top = candidates[: n * 2]
    rng.shuffle(top)
    return [(i, j, shared) for _, i, j, shared in top[:n]]


def generate_multi(graph: KnowledgeGraph, llm, splits: dict[str, str], n: int = 24) -> list[GoldItem]:
    pairs = pick_pairs(graph, splits, n)
    out = []
    for s in range(0, len(pairs), 4):
        chunk = pairs[s : s + 4]
        prompt = "\n\n".join(f"Pair {s + k + 1}:\n{_faq_block(graph.faqs[i])}\n---\n{_faq_block(graph.faqs[j])}" for k, (i, j, _) in enumerate(chunk))
        reply = llm.complete(prompt, system=MULTI_SYSTEM, json_mode=True, kind="golden-multi")
        for item in _parse_items(reply):
            try:
                p = int(item.get("pair")) - 1
            except (TypeError, ValueError):
                continue
            if not 0 <= p - s < len(chunk) or not str(item.get("question", "")).strip():
                continue
            i, j, shared = pairs[p]
            fi, fj = graph.faqs[i], graph.faqs[j]
            # multi-hop questions get their own 30/70 split: tying it to the FAQ split left only 3 in dev, too few to
            # tune the graph on. The FAQs also appear in single questions, but with different wording, so no leakage.
            split = "dev" if p % 10 in (0, 3, 6) else "test"
            out.append(GoldItem(f"m-{p + 1:02d}", str(item["question"]).strip(), [fi.id, fj.id], "multi", split,
                                round(max(overlap(item["question"], fi.question), overlap(item["question"], fj.question)), 3),
                                {"shared": shared}))
    return out


def unanswerable_items(seed: int = SEED) -> list[GoldItem]:
    rng = random.Random(seed)
    idx = list(range(len(UNANSWERABLE)))
    rng.shuffle(idx)
    dev = set(idx[: round(len(idx) * 0.3)])
    return [GoldItem(f"u-{k + 1:02d}", q, [], "unanswerable", "dev" if k in dev else "test") for k, q in enumerate(UNANSWERABLE)]


def build(faqs: list[FAQ], llm, graph: KnowledgeGraph, path: Path = GOLDEN) -> list[GoldItem]:
    splits = split_faqs(faqs)
    items = generate_single(faqs, llm, splits) + generate_multi(graph, llm, splits) + unanswerable_items()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
    return items


def load_golden(path: Path = GOLDEN, split: str | None = None, kind: str | None = None) -> list[GoldItem]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `gst-rag golden` first.")
    items = [GoldItem(**json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [i for i in items if (split is None or i.split == split) and (kind is None or i.kind == kind)]
