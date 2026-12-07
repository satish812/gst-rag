"""A small GST knowledge graph: FAQs linked to the legal references and concepts they mention.

Nodes are FAQs and entities. Entities are found with exact patterns, so building the graph costs no model calls:

  form          FORM GST REG-32, RFD-01, GSTR-3B ...
  section       section 54(3), 9(5), 132(1) ...           with parent edges 54(3) -> 54
  rule          rule 14B, 89(4)(c) ...                    with parent edges 89(4)(c) -> 89(4) -> 89
  notification  Notification No. 9/2025-Central Tax ...   (leading zeros removed so 09/2025 == 9/2025)
  circular      Circular No. 135/05/2020-GST ...
  concept       a curated list of GST terms (provisional refund, inverted duty, time of supply ...)

Graph expansion ("hybrid-graph" retrieval): start from the top hybrid results, then add FAQs that share an entity with
them. Each shared entity counts by its rarity (an IDF weight), so a form mentioned in 3 FAQs links them strongly and a
word mentioned in 40 links them hardly at all. Parent entities count at half weight.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from .ingest import FAQ
from .text import normalise

CONCEPTS = [
    "provisional refund", "inverted duty", "time of supply", "place of supply", "electronic commerce operator",
    "goods transport agency", "show cause notice", "pre-deposit", "input tax credit", "zero rated", "export of services",
    "letter of undertaking", "margin scheme", "aggregate turnover", "composition", "eway bill", "reverse charge",
    "principal place of business", "additional place of business", "cancellation", "revocation", "amendment",
    "suo moto", "prosecution", "arrest", "compounding", "detention", "seizure", "confiscation", "penalty",
    "interest", "appeal", "deficiency memo", "physical verification", "biometric", "aadhaar authentication",
    "compensation cess", "job work", "passenger transport", "electric vehicle", "warehousing", "intermediary",
]

_PATTERNS = {
    "form": re.compile(r"\b(?:form\s+)?(?:gst\s+)?((?:reg|rfd|pmt|drc|cmp|mov|gstr|itc|tran|apl|asmt)[\s-]?\d{1,2}[a-z]?)\b", re.I),
    "section": re.compile(r"\bsections?\s+(\d{1,3}[a-z]?(?:\s*\(\s*\w{1,4}\s*\))*)", re.I),
    "rule": re.compile(r"\brules?\s+(\d{1,3}[a-z]{0,2}(?:\s*\(\s*\w{1,4}\s*\))*)", re.I),
    "notification": re.compile(r"\bnotification\s+no\.?\s*(\d+/\d{4})\s*-\s*([a-z]+)", re.I),
    "circular": re.compile(r"\bcircular\s+no\.?\s*([\d/]+)\s*-?\s*gst", re.I),
}


def _norm_ref(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def parents(entity: str) -> list[str]:
    """section:54(3) -> [section:54]; rule:89(4)(c) -> [rule:89(4), rule:89]."""
    kind, ref = entity.split(":", 1)
    if kind not in ("section", "rule"):
        return []
    out = []
    while "(" in ref:
        ref = ref[: ref.rfind("(")]
        out.append(f"{kind}:{ref}")
    return out


def extract_entities(text: str) -> set[str]:
    found: set[str] = set()
    for kind, pattern in _PATTERNS.items():
        for m in pattern.finditer(text):
            if kind == "form":
                found.add("form:" + re.sub(r"(\D)\s*-?\s*(\d)", r"\1-\2", _norm_ref(m.group(1)), count=1))
            elif kind == "notification":
                num, year = m.group(1).split("/")
                found.add(f"notification:{int(num)}/{year}-{m.group(2).lower()}")
            else:
                found.add(f"{kind}:{_norm_ref(m.group(1))}")
    norm = " " + re.sub(r"[^a-z0-9 ]+", " ", normalise(text)) + " "
    for concept in CONCEPTS:
        if f" {concept} " in norm:
            found.add("concept:" + concept)
    return found


class KnowledgeGraph:
    def __init__(self, faqs: list[FAQ]) -> None:
        self.faqs = faqs
        self.entities: list[set[str]] = []
        self.by_entity: dict[str, set[int]] = defaultdict(set)
        for i, f in enumerate(faqs):
            ents = extract_entities(f.question + " " + f.answer)
            for e in list(ents):
                ents.update(parents(e))
            self.entities.append(ents)
            for e in ents:
                self.by_entity[e].add(i)
        n = len(faqs)
        self.idf = {e: math.log(1 + n / len(ix)) for e, ix in self.by_entity.items()}

    def neighbours(self, i: int, limit: int = 5) -> list[tuple[int, float, list[str]]]:
        """FAQs sharing entities with FAQ i, strongest first: (index, weight, shared entities)."""
        weights: dict[int, float] = defaultdict(float)
        shared: dict[int, list[str]] = defaultdict(list)
        direct = {e for e in self.entities[i] if not any(e in parents(x) for x in self.entities[i])}
        for e in self.entities[i]:
            if len(self.by_entity[e]) > max(8, len(self.faqs) // 10):
                continue  # too common to mean anything
            w = self.idf[e] * (1.0 if e in direct else 0.5)
            for j in self.by_entity[e]:
                if j != i:
                    weights[j] += w
                    shared[j].append(e)
        ranked = sorted(weights.items(), key=lambda kv: -kv[1])[:limit]
        return [(j, w, shared[j]) for j, w in ranked]

    def stats(self) -> dict:
        edges = sum(len(ix) for ix in self.by_entity.values())
        linked = sum(1 for i in range(len(self.faqs)) if self.neighbours(i, 1))
        kinds = defaultdict(int)
        for e in self.by_entity:
            kinds[e.split(":")[0]] += 1
        return {"faqs": len(self.faqs), "entities": len(self.by_entity), "mentions": edges, "faqs_with_neighbours": linked, "by_kind": dict(kinds)}
