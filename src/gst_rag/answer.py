"""Answering: the model may only use the retrieved FAQs, must cite them, and must say so when they do not answer.

Three guards sit around the model:
1. Abstain before calling it when retrieval is weak (the top fused score is below a threshold tuned on the dev set).
2. Parse the [ids] it cites and drop any id that was not in the retrieved set: a citation can never point outside.
3. If no valid citation remains, the answer is replaced by the refusal text, so an uncited claim is never shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retrieve import Hit, Retriever

REFUSAL = "I could not find this in the GST Council FAQs I have. Please check the CBIC website or a tax professional."

SYSTEM = """You answer questions about Indian GST using ONLY the FAQ entries provided.
Rules:
- Use only facts stated in the entries. Do not add outside knowledge, dates, rates or section numbers.
- After each sentence that states a fact, cite the entry id(s) in square brackets, e.g. [gc57-refunds-008].
- If an entry addresses the question even partly, answer with what the entries do say, and if something the user
  asked is not covered, say so in one short sentence. The user's wording may differ from the entry's: match on meaning.
- Reply exactly NOT_FOUND only when none of the entries is about the user's question.
- Be brief: at most four sentences, plain English, no headings."""


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    refused: bool = False
    reason: str = ""


_CITE = re.compile(r"\[([a-z0-9][a-z0-9-]+(?:\s*,\s*[a-z0-9][a-z0-9-]+)*)\]")


def parse_citations(text: str) -> list[str]:
    ids: list[str] = []
    for group in _CITE.findall(text):
        ids.extend(x.strip() for x in group.split(","))
    return list(dict.fromkeys(ids))


class Answerer:
    def __init__(self, retriever: Retriever, llm, mode: str = "hybrid", k: int = 5, min_score: float = 0.0) -> None:
        self.retriever, self.llm, self.mode, self.k, self.min_score = retriever, llm, mode, k, min_score

    def ask(self, question: str) -> Answer:
        base, graph, rerank = self.retriever.parse_mode(self.mode)
        first_pass = base + ("-graph" if graph else "")
        hits = self.retriever.search(question, mode=first_pass, k=max(self.k, 10) if rerank else self.k)
        # gate on the retrieval score BEFORE re-ranking: an off-topic question costs no re-rank call
        if not hits or hits[0].score < self.min_score:
            return Answer(question, REFUSAL, hits=hits[: self.k], refused=True, reason="weak retrieval")
        if rerank and self.retriever.reranker is not None:
            hits = self.retriever.reranker.rerank(question, hits)
        hits = hits[: self.k]
        context = "\n\n".join(f"[{h.faq.id}] ({h.faq.section})\nQ: {h.faq.question}\nA: {h.faq.answer}" for h in hits)
        reply = self.llm.complete(f"FAQ entries:\n{context}\n\nQuestion: {question}", system=SYSTEM, kind="answer").strip()
        if "NOT_FOUND" in reply:
            return Answer(question, REFUSAL, hits=hits, refused=True, reason="model found no answer")
        allowed = {h.faq.id for h in hits}
        cited = parse_citations(reply)
        valid = [c for c in cited if c in allowed]
        if not valid:
            return Answer(question, REFUSAL, hits=hits, refused=True, reason="answer had no valid citation")
        cleaned = _CITE.sub(lambda m: "[" + ", ".join(i for i in parse_citations(m.group(0)) if i in allowed) + "]", reply)
        cleaned = re.sub(r"\s*\[\]", "", cleaned)
        return Answer(question, cleaned, citations=valid, hits=hits)
