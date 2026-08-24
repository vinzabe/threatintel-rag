"""Grounded answering: extract citable spans, gate on freshness, and abstain when
evidence is thin. This engine does NOT synthesize free-form prose — it returns the
supporting spans with citations, which is what an analyst can actually verify.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import re

from .corpus import Corpus
from .retrieval import BM25, tokenize


@dataclasses.dataclass(frozen=True, slots=True)
class Citation:
    document_id: str
    span: str
    published: dt.date
    age_days: int
    stale: bool


@dataclasses.dataclass(frozen=True, slots=True)
class Answer:
    query: str
    corpus_version: str
    abstained: bool
    citations: tuple[Citation, ...]
    note: str

    @property
    def fresh_citations(self) -> tuple[Citation, ...]:
        return tuple(c for c in self.citations if not c.stale)


def _best_span(text: str, query_terms: set[str]) -> str:
    """Pick the sentence with the most query-term overlap — the citable span."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    best, best_overlap = sentences[0] if sentences else text, -1
    for s in sentences:
        overlap = len(set(tokenize(s)) & query_terms)
        if overlap > best_overlap:
            best, best_overlap = s, overlap
    return best.strip()


def answer(corpus: Corpus, query: str, *, now: dt.date,
           k: int = 3, staleness_days: int = 365,
           min_score: float = 0.5) -> Answer:
    hits = BM25(corpus).search(query, k=k)
    qterms = set(tokenize(query))
    version = corpus.version

    strong = [h for h in hits if h.score >= min_score]
    if not strong:
        return Answer(query, version, abstained=True, citations=(),
                      note="no document met the evidence threshold; abstaining "
                           "rather than answer without support")

    citations = []
    for h in strong:
        age = (now - h.document.published).days
        citations.append(Citation(
            document_id=h.document.id,
            span=_best_span(h.document.text, qterms),
            published=h.document.published, age_days=age,
            stale=age > staleness_days))

    fresh = [c for c in citations if not c.stale]
    if not fresh:
        note = ("all supporting intel is stale (older than "
                f"{staleness_days}d); treat as historical, not current")
    else:
        note = f"answer grounded in {len(fresh)} fresh citation(s)"
    return Answer(query, version, abstained=False,
                  citations=tuple(citations), note=note)
