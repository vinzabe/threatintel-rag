"""BM25-style lexical retrieval — dependency-free and deterministic. Good enough to
demonstrate grounding; swap in embeddings behind the same interface for production.
"""
from __future__ import annotations

import dataclasses
import math
import re
from collections import Counter

from .corpus import Corpus, Document

_TOKEN = re.compile(r"[a-z0-9][a-z0-9._-]*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclasses.dataclass(frozen=True, slots=True)
class Hit:
    document: Document
    score: float


class BM25:
    def __init__(self, corpus: Corpus, k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = corpus.documents
        self.k1, self.b = k1, b
        self._toks = [tokenize(d.text) for d in self.docs]
        self._len = [len(t) for t in self._toks]
        self._avg = sum(self._len) / len(self._len) if self._len else 0.0
        self._tf = [Counter(t) for t in self._toks]
        self._df: Counter[str] = Counter()
        for t in self._toks:
            self._df.update(set(t))
        self._n = len(self.docs)

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = tokenize(query)
        scores: list[Hit] = []
        for i, doc in enumerate(self.docs):
            s = 0.0
            for term in q:
                tf = self._tf[i].get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self._len[i] /
                                        (self._avg or 1))
                s += self._idf(term) * (tf * (self.k1 + 1)) / denom
            if s > 0:
                scores.append(Hit(doc, round(s, 4)))
        scores.sort(key=lambda h: h.score, reverse=True)
        return scores[:k]
