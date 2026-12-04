"""Turn a model's raw answer into (answer, sources) and run AUTOMATIC checks.

These automatic flags help you find problems quickly. They are NOT the scores:
accuracy and source-groundedness are scored by you, manually.
"""
from __future__ import annotations

import re

from src.documents import Page
from src.prompts import ABSTAIN_PHRASE

_SOURCE_RE = re.compile(
    r"\[\s*([^\],]+?)\s*,\s*p(?:p)?\.?\s*(\d+)(?:\s*[-–]\s*(\d+))?\s*\]\s*[:\-–]?\s*[\"“”'‘’]?(.*?)[\"“”'‘’]?\s*$"
)


def _norm(text: str) -> str:
    """Lower-case letters and digits only, so line breaks, hyphenation and quote styles do not matter."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def parse_response(text: str) -> dict:
    """Split 'ANSWER: ... SOURCES: - [doc, p. N] "quote"' into parts."""
    text = (text or "").strip()
    m = re.search(r"ANSWER\s*:\s*(.*?)(?:\n\s*SOURCES\s*:|\Z)", text, re.S | re.I)
    answer = m.group(1).strip() if m else text
    sources_block = ""
    ms = re.search(r"SOURCES\s*:\s*(.*)\Z", text, re.S | re.I)
    if ms:
        sources_block = ms.group(1).strip()

    sources = []
    for line in sources_block.splitlines():
        line = line.strip().lstrip("-•*").strip()
        sm = _SOURCE_RE.match(line)
        if sm:
            doc, p1, p2, quote = sm.groups()
            sources.append({"doc": doc, "page": int(p1), "page_end": int(p2) if p2 else None, "quote": quote.strip()})
    return {
        "answer": answer,
        "sources_raw": sources_block,
        "sources": sources,
        "format_ok": bool(m and ms),
        "says_none": sources_block.lower().strip(" .") == "none",
    }


def check_response(text: str, context_pages: list[Page]) -> dict:
    """Automatic checks against the pages that were actually provided."""
    parsed = parse_response(text)
    by_key = {(p.doc_id, p.page): p for p in context_pages}
    whole = _norm(" ".join(p.text for p in context_pages))

    checks = []
    for s in parsed["sources"]:
        page_provided = (s["doc"], s["page"]) in by_key
        quote = s["quote"]
        fragments = [f for f in re.split(r"\.\.\.|…", quote) if len(_norm(f)) >= 12]
        if page_provided:
            page_text = _norm(by_key[(s["doc"], s["page"])].text)
            quote_on_page = bool(fragments) and all(_norm(f) in page_text for f in fragments)
        else:
            quote_on_page = False
        quote_anywhere = bool(fragments) and all(_norm(f) in whole for f in fragments)
        checks.append({**s, "page_provided": page_provided,
                       "quote_on_cited_page": quote_on_page, "quote_in_context": quote_anywhere})

    abstained = ABSTAIN_PHRASE.lower().rstrip(".") in (text or "").lower()
    return {
        "parsed": parsed,
        "source_checks": checks,
        "auto_abstained": abstained,
        "auto_all_quotes_verified": bool(checks) and all(c["quote_on_cited_page"] for c in checks),
        "auto_n_sources": len(checks),
    }
