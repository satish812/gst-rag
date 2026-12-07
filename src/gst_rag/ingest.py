"""Download the FAQ documents and split them into question/answer records.

Two layouts are handled:

table     "S. No. | Question | Answer" tables (the 57th Council FAQs). A row with an empty S. No. continues the
          previous question across a page break. Section titles ("FAQ on GST registration application") sit above
          the tables; each row takes the last title above it on the page or on an earlier page.
numbered  "1. Question?" lines followed by answer text (the 56th Council FAQs, saved as a browser printout). Browser
          headers and footers are removed, and a number only starts a new question when it is the next number in
          sequence, so "(3) of section 54" inside an answer is not mistaken for question 3.

Records are written to data/faqs.jsonl. The documents are not committed to git: they belong to the GST Council.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from .sources import SOURCES, Source

DATA = Path("data")
RAW = DATA / "raw"
USER_AGENT = "gst-rag study project (+https://github.com/satish812)"


@dataclass
class FAQ:
    id: str  # e.g. "gc57-012"
    source: str
    section: str
    number: int
    question: str
    answer: str
    page: int
    url: str

    @property
    def text(self) -> str:
        return f"{self.section}\nQ: {self.question}\nA: {self.answer}"


def clean(text: str) -> str:
    text = text.replace("\xa0", " ").replace("→", "->")
    return re.sub(r"\s+", " ", text).strip()


# --- download -----------------------------------------------------------------------------------------------------


def download(source: Source, raw_dir: Path = RAW, timeout: float = 60.0) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{source.key}.pdf"
    if path.exists() and path.stat().st_size > 0:
        return path
    resp = requests.get(source.url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    if not resp.content.startswith(b"%PDF"):
        raise ValueError(f"{source.url} did not return a PDF")
    path.write_bytes(resp.content)
    return path


# --- "numbered" layout --------------------------------------------------------------------------------------------

_PRINT_NOISE = [
    re.compile(r"^\d{1,2}/\d{1,2}/\d{2},\s+\d{1,2}:\d{2}\s*[AP]M$"),  # 9/9/25, 12:53 PM
    re.compile(r"^Press Release:Press Information Bureau$"),
    re.compile(r"^https?://\S+$"),
    re.compile(r"^\d+/\d+$"),  # 1/10
    re.compile(r"^Page \d+ of \d+$"),
    re.compile(r"^\(?Disclaimer:.*", re.I),
    re.compile(r"^(st|nd|rd|th)$"),  # superscript ordinals split onto their own line
    re.compile(r"^\*+$"),
    re.compile(r"^$"),
]
# "1. Question", "Q1. Question", "Q1." or "Q.9" alone on a line
_NUMBERED_START = re.compile(r"^(?:Q\.?\s*(\d{1,3})[.)]?|(\d{1,3})[.)])\s*(.*)$")
_MAX_NUMBER_JUMP = 3  # sources sometimes skip a number (no Q16 in one section); allow small jumps, never backwards


def _start(line: str) -> tuple[int, str] | None:
    m = _NUMBERED_START.match(line)
    if not m:
        return None
    return int(m.group(1) or m.group(2)), m.group(3)
_ANSWER_PREFIX = re.compile(r"^(?:Ans(?:wer)?\.?|A\.)\s*", re.I)
_MAX_QUESTION_LINES = 6


def _is_noise(line: str) -> bool:
    return any(p.match(line) for p in _PRINT_NOISE)


def _question_end(lines: list[str], start: int, first: str) -> tuple[int, str, str] | None:
    """From a candidate start line, find where the question ends: returns (last line index, question, answer
    text left on that line), or None when no '?' appears within a few lines (then it is a list item, not a question)."""
    parts = [first]
    for k in range(start, min(start + _MAX_QUESTION_LINES, len(lines))):
        text = first if k == start else lines[k]
        if k != start:
            if _start(text):
                return None
            if _ANSWER_PREFIX.match(text) and text[:3].lower() == "ans":
                return k - 1, " ".join(parts), ""  # question ended without '?' (a typo in the source); "Ans." starts the answer
            parts.append(text)
        if "?" in text:
            q_so_far = " ".join(parts)
            cut = q_so_far.rfind("?", 0, len(q_so_far) - len(text) + text.rfind("?") + 1) + 1
            return k, q_so_far[:cut], q_so_far[cut:].strip()
    return None


def parse_numbered(lines: list[str], source: Source, section: str, page_of_line: list[int] | None = None) -> list[FAQ]:
    """Split numbered Q&A text into FAQs.

    A line starting with the next expected number ("7." or "Q7.") starts a question only if a '?' follows within a few
    lines; otherwise it is a numbered list item inside an answer. The question ends at that '?', and any text after it
    on the same line is the start of the answer. A leading "Ans." is removed from answers.
    """
    kept = [(i, l.strip().replace("\xa0", " ").strip()) for i, l in enumerate(lines)]
    kept = [(i, l) for i, l in kept if not _is_noise(l)]
    texts = [l for _, l in kept]
    faqs: list[FAQ] = []
    expected = 1
    cur: dict | None = None
    j = 0
    while j < len(texts):
        line = texts[j]
        start = _start(line)
        if start and (cur is None or expected <= start[0] <= expected + _MAX_NUMBER_JUMP):
            end = _question_end(texts, j, start[1])
            if end is not None:
                last, question, rest = end
                if cur:
                    faqs.append(_finish(cur, source, section))
                page = page_of_line[kept[j][0]] if page_of_line else 1
                cur = {"number": start[0], "q": [question], "a": [rest] if rest else [], "page": page}
                expected = start[0] + 1
                j = last + 1
                continue
        if cur is not None:
            cur["a"].append(line)
        j += 1
    if cur:
        faqs.append(_finish(cur, source, section))
    return faqs


def _finish(cur: dict, source: Source, section: str) -> FAQ:
    answer = _ANSWER_PREFIX.sub("", clean(" ".join(cur["a"])), count=1)
    return FAQ(
        id=f"{source.key}-{_slug(section)}-{cur['number']:03d}",
        source=source.key,
        section=section,
        number=cur["number"],
        question=clean(" ".join(cur["q"])),
        answer=answer,
        page=cur["page"],
        url=source.url,
    )


def parse_numbered_pdf(path: Path, source: Source) -> list[FAQ]:
    import pymupdf

    lines: list[str] = []
    pages: list[int] = []
    with pymupdf.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            for line in page.get_text().splitlines():
                lines.append(line)
                pages.append(pno)
    return parse_numbered(lines, source, section="GST rate changes (56th GST Council)", page_of_line=pages)


# --- "table" layout -----------------------------------------------------------------------------------------------

_SECTION_TITLE = re.compile(r"^\s*FAQs?\s+(?:on|in respect of)\s+(.+?)\s*$", re.I)
_FREE_TEXT_TITLE = re.compile(r"^\s*Frequently Asked Questions \(FAQs\) on (.+?)\s*$", re.I)
_HEADER_CELL = re.compile(r"^(s\.?\s*no\.?|sl\.?\s*no\.?|questions?|answers?)$", re.I)


def merge_table_rows(rows: list[tuple[int, str, str, str, str]], source: Source) -> list[FAQ]:
    """rows: (page, section, s_no, question, answer).

    A header row ("S. No. | Question | Answer") is skipped. A row with text only in the first cell is a sub-heading
    inside the section (e.g. "Minimum threshold for issuance of show cause notices"); numbering restarts under it.
    A row with an empty s_no and text in the other cells continues the previous question across a page break.
    """
    faqs: list[FAQ] = []
    seen_ids: dict[str, int] = {}
    sub = ""
    last_section = None
    for page, section, s_no, question, answer in rows:
        s_no, question, answer = clean(s_no), clean(question), clean(answer)
        if section != last_section:
            sub, last_section = "", section
        if _HEADER_CELL.match(s_no) or _HEADER_CELL.match(question):
            continue
        number = re.match(r"^(\d{1,3})\.?$", s_no)
        if not number and s_no and not question and not answer:
            sub = s_no  # sub-heading spanning the row
            continue
        if not number:
            if faqs:
                prev = faqs[-1]
                prev.question = clean(prev.question + " " + question) if question else prev.question
                prev.answer = clean(prev.answer + " " + answer) if answer else prev.answer
            continue
        n = int(number.group(1))
        full_section = f"{section}: {sub}" if sub else section
        base = f"{source.key}-{_slug(full_section)}-{n:03d}"
        seen_ids[base] = seen_ids.get(base, 0) + 1
        fid = base if seen_ids[base] == 1 else f"{base}-{seen_ids[base]}"
        faqs.append(FAQ(fid, source.key, full_section, n, question, answer, page, source.url))
    for f in faqs:
        f.question = re.sub(r"\?\s+(?:Questions?|Answers?)\s*$", "?", f.question)  # header word caught at a page break
    return faqs


def _slug(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    stop = {"faq", "faqs", "on", "of", "the", "and", "to", "related", "for", "in", "a", "an", "account"}
    return "-".join(w for w in words if w not in stop)[:24].strip("-") or "general"


def parse_table_pdf(path: Path, source: Source) -> list[FAQ]:
    """Tables where the page has them; pages without tables are parsed as numbered free text, in blocks that start
    at a "Frequently Asked Questions (FAQs) on ..." title."""
    import pymupdf

    rows: list[tuple[int, str, str, str, str]] = []
    section = "General"
    free_blocks: list[tuple[str, list[str], list[int]]] = []  # (title, lines, page of each line)
    with pymupdf.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            tables = page.find_tables().tables
            if not tables:
                for line in page.get_text().splitlines():
                    m = _FREE_TEXT_TITLE.match(line)
                    if m:
                        free_blocks.append((f"FAQs on {clean(m.group(1))}", [], []))
                    elif free_blocks:
                        free_blocks[-1][1].append(line)
                        free_blocks[-1][2].append(pno)
                continue
            titles = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(span["text"] for span in line["spans"])
                    if _SECTION_TITLE.match(text) and len(text) < 140:
                        titles.append((line["bbox"][1], clean(text)))
            titles.sort()
            for table in tables:
                for row_cells, row in zip(table.extract(), table.rows):
                    for ty, title in titles:
                        if ty <= row.bbox[1]:
                            section = title
                    padded = (list(row_cells) + ["", "", ""])[:3]
                    rows.append((pno, section, padded[0] or "", padded[1] or "", padded[2] or ""))
            if titles and titles[-1][0] > max((r.bbox[1] for t in tables for r in t.rows), default=0):
                section = titles[-1][1]  # a title at the bottom of a page applies to the next page's table
    faqs = merge_table_rows(rows, source)
    for title, lines, pages in free_blocks:
        faqs.extend(parse_numbered(lines, source, section=title, page_of_line=pages))
    return faqs


# --- driver -------------------------------------------------------------------------------------------------------


def ingest(out: Path = DATA / "faqs.jsonl", raw_dir: Path = RAW) -> list[FAQ]:
    faqs: list[FAQ] = []
    for source in SOURCES:
        path = download(source, raw_dir)
        parsed = parse_table_pdf(path, source) if source.layout == "table" else parse_numbered_pdf(path, source)
        faqs.extend(parsed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for faq in faqs:
            f.write(json.dumps(asdict(faq), ensure_ascii=False) + "\n")
    return faqs


def load(path: Path = DATA / "faqs.jsonl") -> list[FAQ]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `gst-rag ingest` first.")
    with path.open(encoding="utf-8") as f:
        return [FAQ(**json.loads(line)) for line in f if line.strip()]
