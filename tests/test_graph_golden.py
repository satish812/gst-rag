import json

from gst_rag.golden import GoldItem, generate_single, split_faqs, unanswerable_items
from gst_rag.graph import KnowledgeGraph, extract_entities, parents
from gst_rag.ingest import FAQ
from gst_rag.llm import HashEmbedder
from gst_rag.retrieve import Index, Retriever


def faq(i, section, q, a):
    return FAQ(f"t-{i:03d}", "t", section, i, q, a, 1, "https://example.org")


FAQS = [
    faq(1, "ECO sellers", "Can I register under rule 14B in another State?", "Withdraw first in FORM GST REG-32."),
    faq(2, "ECO sellers", "How do I withdraw from the scheme?", "File FORM GST REG-32 to withdraw from rule 14B."),
    faq(3, "Refunds", "When is the provisional refund issued?", "Within three days under section 54(6)."),
    faq(4, "Refunds", "Is there a refund threshold?", "See section 54(14) for the minimum amount."),
    faq(5, "Rates", "What is the rate on tea?", "5%."),
]


def test_entities_normalise_forms_notifications_and_parents():
    e = extract_entities("File FORM GST REG 32 per Notification No. 09/2025-Central Tax under section 54(3) and rule 89(4)(c).")
    assert {"form:reg-32", "notification:9/2025-central", "section:54(3)", "rule:89(4)(c)"} <= e
    assert parents("rule:89(4)(c)") == ["rule:89(4)", "rule:89"]


def test_graph_links_faqs_through_shared_and_parent_references():
    g = KnowledgeGraph(FAQS)
    assert [FAQS[j].id for j, _, _ in g.neighbours(0, 1)] == ["t-002"]  # REG-32 + rule 14B
    n = {FAQS[j].id for j, _, _ in g.neighbours(2, 3)}
    assert "t-004" in n  # 54(6) and 54(14) meet at section 54
    assert g.neighbours(4) == []  # nothing shared


def test_graph_mode_pulls_in_a_linked_faq():
    r = Retriever(Index(FAQS, HashEmbedder()), graph=KnowledgeGraph(FAQS), graph_seeds=1, graph_weight=0.9)
    plain = [h.faq.id for h in r.search("register in another state under rule 14B", mode="hybrid", k=2)]
    graph = [h.faq.id for h in r.search("register in another state under rule 14B", mode="hybrid-graph", k=2)]
    assert graph[0] == "t-001" and "t-002" in graph
    assert plain[0] == "t-001"


def test_split_is_stratified_and_deterministic():
    many = [faq(i, "A" if i % 2 else "B", f"q{i}?", "a") for i in range(1, 21)]
    s1, s2 = split_faqs(many), split_faqs(many)
    assert s1 == s2
    assert sum(v == "dev" for k, v in s1.items()) == 6  # 3 of 10 in each section


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt, system="", json_mode=False, kind="gen"):
        self.calls += 1
        ids = [line[1:line.index("]")] for line in prompt.splitlines() if line.startswith("[t-")]
        if kind == "golden-single":
            # first pass copies the FAQ wording for t-001, paraphrases the rest
            return json.dumps({"items": [{"id": i, "question": ("Can I register under rule 14B in another State?" if i == "t-001" else f"my own words for {i} please?")} for i in ids]})
        return json.dumps({"items": [{"id": i, "question": "Seller in Telangana wants to sign up through a marketplace elsewhere, possible?"} for i in ids]})


def test_copied_questions_are_rewritten_and_overlap_is_recorded():
    llm = FakeLLM()
    items = generate_single(FAQS, llm, split_faqs(FAQS))
    q1 = next(i for i in items if i.gold == ["t-001"])
    assert "rule 14B" not in q1.question and q1.overlap <= 0.6
    assert llm.calls == 2  # one batch, then one rewrite batch containing only the copy


def test_unanswerable_items_have_no_gold_and_both_splits():
    items = unanswerable_items()
    assert all(i.gold == [] and i.kind == "unanswerable" for i in items)
    assert {i.split for i in items} == {"dev", "test"}
