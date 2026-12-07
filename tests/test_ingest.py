from gst_rag.ingest import merge_table_rows, parse_numbered
from gst_rag.sources import Source

SRC = Source("t", "test", "https://example.org/t.pdf", "numbered", "2026")

PRINTOUT = """Ministry of Finance
Frequently Asked Questions
1. When will the new rates apply?
From 22nd September, 2025.
2. What happens to the applicable rate of tax, if I supplied goods before the
change but the invoices were issued later?
As per section 14, the time of supply decides it, see sub-section
(3) of section 54 for refunds.
9/9/25, 12:53 PM
Press Release:Press Information Bureau
https://www.pib.gov.in/PressReleasePage.aspx?PRID=1
1/10
th
3. Is ITC affected?
No.
"""


def test_numbered_splits_questions_and_strips_print_noise():
    faqs = parse_numbered(PRINTOUT.splitlines(), SRC, section="Rates")
    assert [f.number for f in faqs] == [1, 2, 3]
    assert faqs[1].question.startswith("What happens to the applicable rate") and faqs[1].question.endswith("issued later?")
    assert "(3) of section 54" in faqs[1].answer  # a number inside an answer does not start a new question
    assert "Press Release" not in faqs[1].answer and "pib.gov.in" not in faqs[1].answer and "12:53" not in faqs[1].answer
    assert faqs[2].answer == "No."
    assert faqs[0].id == "t-rates-001"


def test_numbered_splits_answer_on_the_question_line_and_q_prefix():
    lines = [
        "Q1.",
        "Whether the same option is available for air travel? No such option is available.",
        "Q2. Who pays GST on transport booked through an e-commerce operator?",
        "Ans. The supplier, not the operator.",
        "1. This is a list item, not question 3",
        "Q3. Why lower the rate instead of exempting it?",
        "Ans. Exempting would block input tax credit.",
    ]
    faqs = parse_numbered(lines, SRC, section="Services")
    assert [f.number for f in faqs] == [1, 2, 3]
    assert faqs[0].question == "Whether the same option is available for air travel?"
    assert faqs[0].answer == "No such option is available."
    assert faqs[1].answer.startswith("The supplier, not the operator.")  # "Ans." removed
    assert "list item" in faqs[1].answer  # "1." with no question mark stays inside the answer


def test_numbered_accepts_q_dot_form_and_small_number_jumps():
    lines = ["Q8.", "Was the treatment different?", "Ans. Yes.", "Q.9", "Was the disparity removed?", "Ans. It was.",
             "Q11. What about rentals?", "Ans. Same rate.", "2. a list item that is not a question"]
    faqs = parse_numbered(lines, SRC, section="Services")
    assert [f.number for f in faqs] == [8, 9, 11]
    assert faqs[1].question == "Was the disparity removed?"
    assert "list item" in faqs[2].answer  # a lower number never starts a question


def test_question_without_question_mark_ends_at_ans():
    lines = ["Q13. Is the operator liable?", "Ans. No.", "Q14. Whether the change affects other transport.",
             "Ans. No, it does not.", "Q15. What is the rate?", "Ans. 5%."]
    faqs = parse_numbered(lines, SRC, section="Services")
    assert [f.number for f in faqs] == [13, 14, 15]
    assert faqs[1].question == "Whether the change affects other transport."
    assert faqs[1].answer == "No, it does not." and faqs[0].answer == "No."


def test_table_sub_headings_restart_numbering_without_gluing_text():
    rows = [
        (25, "FAQs on Litigation", "Minimum threshold for show cause notices", "", ""),
        (25, "FAQs on Litigation", "1.", "Is Rs 10,000 enough?", "Yes."),
        (26, "FAQs on Litigation", "Penalty renamed as charge", "", ""),
        (26, "FAQs on Litigation", "1.", "Does the amount change?", "No."),
        (26, "FAQs on Litigation", "2.", "Which offences are omitted? Questions", "Several."),
    ]
    faqs = merge_table_rows(rows, SRC)
    assert [f.section for f in faqs] == ["FAQs on Litigation: Minimum threshold for show cause notices", "FAQs on Litigation: Penalty renamed as charge", "FAQs on Litigation: Penalty renamed as charge"]
    assert faqs[0].answer == "Yes." and len({f.id for f in faqs}) == 3
    assert faqs[2].question == "Which offences are omitted?"


def test_table_rows_merge_page_continuations_and_skip_headers():
    rows = [
        (1, "FAQ on GST registration application", "S. No.", "Question", "Answer"),
        (1, "FAQ on GST registration application", "1.", "How do I apply?", "Online on the GST portal."),
        (1, "FAQ on GST registration application", "2.", "What documents prove the place of", "A list is given in"),
        (2, "FAQ on GST registration application", "", "business?", "the circular."),
        (3, "FAQ on cancellation of GST registration", "1.", "Can I cancel?", "Yes, in REG-16."),
    ]
    faqs = merge_table_rows(rows, SRC)
    assert len(faqs) == 3
    assert faqs[1].question == "What documents prove the place of business?"
    assert faqs[1].answer == "A list is given in the circular."
    assert faqs[0].id != faqs[2].id  # same number in two sections still gets distinct ids
    assert faqs[2].section == "FAQ on cancellation of GST registration"
