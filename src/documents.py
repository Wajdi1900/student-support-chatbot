"""Loading official documents (PDF / text), cleaning them, and building the context text.

Design choice ("simple document-context approach", NO retrieval / RAG):
  * every PDF is split into pages;
  * each page is labelled [doc_id, p. N] so models can cite it and we can check the citation;
  * the researcher chooses the pages by hand: in the chat app through the sidebar, in the
    experiment through the column context_pages of questions.csv, so all three models
    receive exactly the same excerpts. Nothing is searched or ranked automatically.

EXCEPTION (chat demo only): rank_pages() below can pick pages automatically from the question.
It is used ONLY by the optional "Automatic" mode in app.py. The controlled experiment never calls it.
"""
from __future__ import annotations

import hashlib
import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import config


@dataclass
class Page:
    doc_id: str
    page: int          # 1-based PDF page number (the number a PDF viewer shows)
    text: str

    @property
    def label(self) -> str:
        return f"[{self.doc_id}, p. {self.page}]"


@dataclass
class LoadedDocument:
    doc_id: str
    filename: str
    pages: list[Page]
    warnings: list[str]

    @property
    def n_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


# ------------------------------------------------------------------ helpers
def make_doc_id(filename: str) -> str:
    """'DSSB handbook (1).pdf' -> 'DSSB_handbook'. Used in citations, so keep it short and clean."""
    stem = Path(filename).stem
    stem = re.sub(r"\s*\(\d+\)\s*$", "", stem)          # drop browser duplicate suffix " (1)"
    stem = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")
    return stem or "document"


def clean_text(text: str) -> str:
    """Remove layout noise but keep the wording untouched."""
    text = text.replace(" ", " ").replace("​", "")
    text = re.sub(r"[ \t]+", " ", text)                  # collapse runs of spaces
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)               # at most one blank line
    return text.strip()


def estimate_tokens(n_chars: int) -> int:
    return int(n_chars / config.CHARS_PER_TOKEN)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ loading
def extract_document(filename: str, data: bytes) -> LoadedDocument:
    """Extract text from PDF / TXT / MD bytes. Never raises for a bad page - it records a warning."""
    doc_id = make_doc_id(filename)
    suffix = Path(filename).suffix.lower()
    warnings: list[str] = []
    pages: list[Page] = []

    if suffix == ".pdf":
        from pypdf import PdfReader  # imported here so the rest of the module works without it

        reader = PdfReader(io.BytesIO(data))
        for number, pdf_page in enumerate(reader.pages, start=1):
            try:
                raw = pdf_page.extract_text() or ""
            except Exception as exc:  # a damaged page should not stop the whole load
                warnings.append(f"{filename}: page {number} could not be read ({exc})")
                raw = ""
            text = clean_text(raw)
            if text:
                pages.append(Page(doc_id, number, text))
        if not pages:
            warnings.append(f"{filename}: no text found - it may be a scanned PDF (OCR needed).")
    elif suffix in {".txt", ".md"}:
        raw = data.decode("utf-8-sig", errors="replace")
        parts = re.split(r"^=== Page (\d+) ===[ \t]*$", raw, flags=re.M)
        if len(parts) > 1:
            # cleaned handbook: "=== Page N ===" markers keep the ORIGINAL PDF page numbers
            for number, body in zip(parts[1::2], parts[2::2]):
                text = clean_text(body)
                if text:
                    pages.append(Page(doc_id, int(number), text))
        else:
            # plain text without markers: split into ~3000-character blocks so citations still work
            text = clean_text(raw)
            for i, start in enumerate(range(0, len(text), 3000), start=1):
                pages.append(Page(doc_id, i, text[start:start + 3000]))
    else:
        warnings.append(f"{filename}: unsupported file type '{suffix}' (use PDF, TXT or MD).")
    return LoadedDocument(doc_id, filename, pages, warnings)


def load_folder(folder: Path) -> list[LoadedDocument]:
    docs = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() in {".pdf", ".txt", ".md"} and path.name.lower() != "readme.txt":
            docs.append(extract_document(path.name, path.read_bytes()))
    return docs


# ------------------------------------------------------------------ choosing pages
def all_pages(docs: list[LoadedDocument]) -> list[Page]:
    return [p for d in docs for p in d.pages]


def parse_page_spec(spec: str) -> list[int]:
    """'13,16-17' -> [13, 16, 17]."""
    numbers: list[int] = []
    for part in re.split(r"[;,]", spec or ""):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            numbers.extend(range(int(a), int(b) + 1))
        else:
            numbers.append(int(part))
    return sorted(set(numbers))


def select_pages(docs: list[LoadedDocument], doc_id: str, spec: str) -> list[Page]:
    """Fixed, researcher-chosen pages (used by the experiment)."""
    wanted = set(parse_page_spec(spec))
    pages = [p for d in docs for p in d.pages if (not doc_id or p.doc_id == doc_id) and p.page in wanted]
    missing = wanted - {p.page for p in pages}
    if missing:
        raise ValueError(f"Pages {sorted(missing)} of '{doc_id}' were not found or have no text.")
    return pages


# ------------------------------------------------------------------ automatic page choice (chat demo ONLY)
_STOPWORDS = set("""a about after all also am an and any are as at be been before but by can could did do does for from
had has have how i if in into is it its may me more my no not of on or our should so some than that the their them then
there these they this to up us was we were what when where which who why will with would you your""".split())


def _terms(text: str) -> list[str]:
    """Lower-case words without stop words; a trailing plural 's' is removed ('modules' -> 'module')."""
    out = []
    for w in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if len(w) < 3 or w in _STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def rank_pages(doc: LoadedDocument, question: str, max_pages: int = 5, max_chars: int = 9000,
               relative_cutoff: float = 0.4) -> list[Page]:
    """Pick the pages of ONE document that best match the question (simple keyword scoring, no AI).

    Score of a page = sum over the question's words of  idf(word) * (1 + ln(count of the word on the page)).
    Rare words count more than common ones. Keeps at most `max_pages` pages, only pages scoring at least
    `relative_cutoff` of the best page, and never more than `max_chars` characters in total.
    Returns the chosen pages in page order, or [] when no page contains any word of the question.
    CHAT DEMO ONLY - the experiment uses the fixed pages from questions.csv.
    """
    q_terms = set(_terms(question))
    if not q_terms or not doc.pages:
        return []
    page_counts = [Counter(_terms(p.text)) for p in doc.pages]
    n = len(doc.pages)
    scored = []
    for page, counts in zip(doc.pages, page_counts):
        score = 0.0
        for t in q_terms:
            tf = counts.get(t, 0)
            if tf:
                df = sum(1 for c in page_counts if t in c)
                score += math.log(1 + n / df) * (1 + math.log(tf))
        if score > 0:
            scored.append((score, page))
    if not scored:
        return []
    scored.sort(key=lambda x: (-x[0], x[1].page))
    best = scored[0][0]
    chosen: list[Page] = []
    total = 0
    for score, page in scored:
        if len(chosen) >= max_pages or score < relative_cutoff * best:
            break
        if total + len(page.text) > max_chars:
            continue                      # this page would not fit; a shorter, lower-ranked one may
        chosen.append(page)
        total += len(page.text)
    return sorted(chosen, key=lambda p: p.page)


def format_context(pages: list[Page]) -> str:
    """Each page is introduced by its citation label."""
    return "\n\n".join(f"=== {p.label} ===\n{p.text}" for p in pages)
