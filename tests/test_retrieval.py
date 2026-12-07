import json

import numpy as np

from gst_rag.answer import REFUSAL, Answerer, parse_citations
from gst_rag.bm25 import BM25
from gst_rag.ingest import FAQ
from gst_rag.llm import HashEmbedder
from gst_rag.retrieve import Index, LLMReranker, Retriever, rrf
from gst_rag.text import overlap, tokenize


def faq(i, section, q, a):
    return FAQ(f"t-{i:03d}", "t", section, i, q, a, 1, "https://example.org")


FAQS = [
    faq(1, "Refunds", "What is the timeline for the provisional refund order?", "Issued in FORM GST RFD-04 within three working days."),
    faq(2, "Registration", "How can I apply for GST registration?", "Apply online on the GST portal in FORM REG-01."),
    faq(3, "Services", "Is the ECO liable to pay GST for GTA services?", "No. The e-commerce operator is not liable under section 9(5)."),
    faq(4, "Rates", "What is the GST rate on food preparations?", "The rate is 5% for such preparations."),
]


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, prompt, system="", json_mode=False, kind="gen"):
        return self.reply(prompt) if callable(self.reply) else self.reply


def test_tokenizer_keeps_gst_tokens_and_expands_acronyms():
    toks = tokenize("Can I claim ITC under section 16(4) after filing GSTR-3B and REG 01 at 18%? Rs. 10,000")
    for t in ("itc", "input", "tax", "credit", "16(4)", "gstr-3b", "reg-01", "18%", "10000"):
        assert t in toks, t
    assert "itc" in tokenize("input tax credit was reversed")  # phrase -> acronym too


def test_bm25_prefers_exact_form_names():
    idx = BM25([tokenize(f.text) for f in FAQS])
    assert int(np.argmax(idx.scores(tokenize("which form is RFD-04")))) == 0
    assert int(np.argmax(idx.scores(tokenize("is the electronic commerce operator liable")))) == 2  # via ECO expansion


def test_rrf_rewards_agreement():
    a = np.array([1, 2, 3])
    b = np.array([2, 1, 3])
    fused = rrf([a, b], k=60)
    assert fused[2] < fused[0] and abs(fused[0] - fused[1]) < 1e-12


def test_hybrid_search_finds_the_right_faq():
    r = Retriever(Index(FAQS, HashEmbedder()))
    for mode in ("bm25", "dense", "dense-doc", "hybrid"):
        assert r.search("how do I register for GST online", mode=mode, k=1)[0].faq.id == "t-002", mode


def test_reranker_only_reorders_and_never_loses_candidates():
    r = Retriever(Index(FAQS, HashEmbedder()), reranker=LLMReranker(FakeLLM(json.dumps({"ranking": ["t-004", "made-up-id"]}))))
    hits = r.search("gst rate on food", mode="hybrid-rerank", k=4)
    assert hits[0].faq.id == "t-004" and len({h.faq.id for h in hits}) == 4


def test_answer_keeps_only_citations_from_retrieved_faqs():
    r = Retriever(Index(FAQS, HashEmbedder()))
    llm = FakeLLM("Apply online in FORM REG-01 [t-002]. It is free [t-999].")
    ans = Answerer(r, llm, k=3).ask("how do I apply for registration")
    assert ans.citations == ["t-002"] and "[t-999]" not in ans.text and not ans.refused


def test_answer_refuses_without_valid_citation_or_when_model_says_not_found():
    r = Retriever(Index(FAQS, HashEmbedder()))
    assert Answerer(r, FakeLLM("Registration is free.")).ask("is registration free").refused
    assert Answerer(r, FakeLLM("NOT_FOUND")).ask("what is the income tax slab").text == REFUSAL


def test_parse_citations_handles_groups():
    assert parse_citations("A [gc57-a-001, gc56-002]. B [gc57-a-001].") == ["gc57-a-001", "gc56-002"]


def test_overlap_measures_copied_wording():
    assert overlap("What is the timeline for provisional refund order", FAQS[0].question) > 0.8
    assert overlap("how fast does the department release part of my refund", FAQS[0].question) < 0.35
