"""The documents the assistant answers from. Each is downloaded from the GST Council's website at ingest time."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    key: str  # short id used in record ids and citations
    title: str
    url: str
    layout: str  # "table": S.No / Question / Answer table; "numbered": "1. Question?" followed by the answer text
    published: str


SOURCES: list[Source] = [
    Source(
        key="gc57",
        title="FAQs on GST Law and procedures (recommendations of the 57th GST Council meeting)",
        url="https://gstcouncil.gov.in/sites/default/files/2026-10/faqs_on_recommendations_made_in_57th_gst_council_meeting.pdf",
        layout="table",
        published="October 2026",
    ),
    Source(
        key="gc56",
        title="FAQs on the decisions of the 56th GST Council meeting (GST rate changes)",
        url="https://gstcouncil.gov.in/sites/default/files/2025-09/faq_0.pdf",
        layout="numbered",
        published="September 2025",
    ),
]
