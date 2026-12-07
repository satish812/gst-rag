"""Tokenising GST text for keyword search.

Generic tokenisers break the things GST questions hinge on: "REG-01" becomes "reg" and "01", "54(3)" becomes "54" and
"3", "5%" loses the percent. Here those stay single tokens. GST acronyms are also expanded, so a question about "ITC"
matches an answer that says "input tax credit" and the other way round.
"""

from __future__ import annotations

import re

# Expansions are added next to the original token, never instead of it.
GLOSSARY: dict[str, str] = {
    "itc": "input tax credit",
    "eco": "electronic commerce operator",
    "ecos": "electronic commerce operator",
    "gta": "goods transport agency",
    "ppob": "principal place of business",
    "apob": "additional place of business",
    "scn": "show cause notice",
    "rcm": "reverse charge mechanism",
    "hsn": "harmonized system nomenclature",
    "sac": "services accounting code",
    "igst": "integrated goods and services tax",
    "cgst": "central goods and services tax",
    "sgst": "state goods and services tax",
    "utgst": "union territory goods and services tax",
    "gstin": "goods and services tax identification number",
    "lut": "letter of undertaking",
    "sez": "special economic zone",
    "ev": "electric vehicle",
    "evs": "electric vehicle",
    "pan": "permanent account number",
    "b2b": "business to business",
    "b2c": "business to consumer",
}
_PHRASES = {v: k for k, v in GLOSSARY.items()}  # "input tax credit" -> "itc"

STOPWORDS = set(
    """a an the of to in on for and or by with is are was were be been being it its this that these those as at from
    into under over any all can will would shall should may might do does did done has have had not no yes if then than
    so such what which who whom whose when where why how i we you he she they me my our your their there here per via
    also only other same about after before between up down out more most less very just""".split()
)

_TOKEN = re.compile(
    r"""
    (?:gstr|reg|rfd|pmt|drc|cmp|itc|mov|gst)-?\d{1,2}[a-z]?   # forms: REG-01, RFD-04, GSTR-3B, DRC-03, ITC-04
    | \d+\([0-9a-z]+\)(?:\([0-9a-z]+\))?                     # section references: 54(3), 9(5), 16(4)(a)
    | \d+(?:\.\d+)?%                                         # rates: 5%, 18%, 0.25%
    | [a-z][a-z0-9]*(?:-[a-z0-9]+)*                          # words, e-commerce, e-way
    | \d+(?:\.\d+)?                                          # other numbers
    """,
    re.X,
)


def _stem(token: str) -> str:
    """A deliberately light stemmer: plural and common verb endings only, so "refunds" meets "refund"."""
    if len(token) <= 4 or not token.isalpha():
        return token
    for suffix, keep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + keep
    return token


def normalise(text: str) -> str:
    text = text.lower().replace("’", "'").replace("–", "-").replace("—", "-")
    text = re.sub(r"rs\.?\s*(\d)", r"\1", text)  # "Rs. 10,000" -> "10,000"
    text = re.sub(r"(\d),(\d)", r"\1\2", text)  # "10,000" -> "10000"
    text = re.sub(r"\b(gstr|reg|rfd|pmt|drc|cmp|mov)\s+(\d)", r"\1-\2", text)  # "REG 01" -> "reg-01"
    text = re.sub(r"\be[\s-]?commerce\b", "ecommerce", text)
    text = re.sub(r"\be[\s-]?way\b", "eway", text)
    return text


def tokenize(text: str, expand: bool = True) -> list[str]:
    text = normalise(text)
    raw = _TOKEN.findall(text)
    out: list[str] = []
    for tok in raw:
        tok = re.sub(r"^(gstr|reg|rfd|pmt|drc|cmp|itc|mov)(\d)", r"\1-\2", tok)  # "reg01" -> "reg-01"
        if tok in STOPWORDS:
            continue
        out.append(_stem(tok) if tok.isalpha() else tok)
        if expand and tok in GLOSSARY:
            out.extend(_stem(w) for w in GLOSSARY[tok].split() if w not in STOPWORDS)
    if expand:
        joined = " " + " ".join(raw) + " "
        for phrase, acronym in _PHRASES.items():
            if f" {phrase} " in joined:
                out.append(acronym)
    return out


def overlap(a: str, b: str) -> float:
    """Share of the content words of `a` that also appear in `b` (used to keep test questions from copying FAQs)."""
    ta, tb = set(tokenize(a, expand=False)), set(tokenize(b, expand=False))
    return len(ta & tb) / len(ta) if ta else 0.0
