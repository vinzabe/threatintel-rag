"""Hybrid index: BM25 + dense (hashing) + MMR diversification.

The index is built once over a :class:`Corpus`. ``search(query, k)``
returns the top-k :class:`RetrievalResult` items, fusing the BM25 and
dense scores with reciprocal-rank fusion and finally optionally
re-ranking via Maximal Marginal Relevance to improve diversity.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .corpus import Corpus, Document, tokenize
from .embeddings import HashingEmbedder, compute_idf, cosine


@dataclass
class RetrievalResult:
    document: Document
    score: float
    bm25: float = 0.0
    dense: float = 0.0
    rank: int = 0

    def to_dict(self) -> dict:
        return {"doc_id": self.document.doc_id,
                "source": self.document.source,
                "title": self.document.title,
                "score": self.score, "bm25": self.bm25,
                "dense": self.dense, "rank": self.rank}


@dataclass
class HybridIndex:
    corpus: Corpus
    embedder: HashingEmbedder = field(default_factory=HashingEmbedder)
    k1: float = 1.5
    b: float = 0.75
    rrf_k: int = 60

    def __post_init__(self):
        self._docs: list[Document] = list(self.corpus.documents)
        self._tokens: list[list[str]] = [
            tokenize(d.text) for d in self._docs]
        self._lengths = np.array(
            [len(t) for t in self._tokens], dtype=np.float32)
        self._avgdl = float(self._lengths.mean()) if len(
            self._lengths) else 0.0
        self._df: dict[str, int] = {}
        for toks in self._tokens:
            for t in set(toks):
                self._df[t] = self._df.get(t, 0) + 1
        self._n = len(self._docs)
        # IDF: BM25 form.
        self._idf: dict[str, float] = {}
        for t, df in self._df.items():
            self._idf[t] = math.log(
                1 + (self._n - df + 0.5) / (df + 0.5))
        # Embedding-side IDF (the dense embedder uses raw IDF, not BM25).
        plain_idf = compute_idf((d.text for d in self._docs))
        self._dense_idf = plain_idf
        self._dense_matrix = self.embedder.embed_many(
            (d.text for d in self._docs), idf=plain_idf)
        self._tf: list[Counter] = [Counter(t) for t in self._tokens]

    # ---- public API ------------------------------------------------
    def __len__(self) -> int:
        return self._n

    def bm25(self, query: str) -> np.ndarray:
        q = tokenize(query)
        scores = np.zeros(self._n, dtype=np.float32)
        for term in q:
            idf = self._idf.get(term)
            if not idf:
                continue
            for i, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (
                    1 - self.b + self.b * self._lengths[i] / max(
                        1.0, self._avgdl))
                scores[i] += idf * (f * (self.k1 + 1) / denom)
        return scores

    def dense(self, query: str) -> np.ndarray:
        if self._n == 0:
            return np.zeros(0, dtype=np.float32)
        q = self.embedder.embed(query, idf=self._dense_idf)
        # Vectors are L2-normalised already.
        return self._dense_matrix @ q

    @staticmethod
    def _rrf_ranks(scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        return rank

    def search(self, query: str, k: int = 5,
               source_filter: Iterable[str] | None = None,
               use_mmr: bool = True,
               mmr_lambda: float = 0.7) -> list[RetrievalResult]:
        if self._n == 0:
            return []
        bm25 = self.bm25(query)
        dense = self.dense(query)
        # Reciprocal rank fusion.
        bm25_rank = self._rrf_ranks(bm25)
        dense_rank = self._rrf_ranks(dense)
        rrf = 1.0 / (self.rrf_k + bm25_rank + 1) + 1.0 / (
            self.rrf_k + dense_rank + 1)
        # Optional source filter.
        mask = np.ones(self._n, dtype=bool)
        if source_filter is not None:
            sf = set(source_filter)
            for i, d in enumerate(self._docs):
                if d.source not in sf:
                    mask[i] = False
        rrf = np.where(mask, rrf, -np.inf)
        # Pick a candidate pool 3x larger than k for MMR re-ranking.
        pool_n = min(self._n, max(k * 3, k))
        candidates = np.argsort(-rrf, kind="stable")[:pool_n]
        candidates = [int(i) for i in candidates if rrf[i] > -np.inf]
        if not use_mmr:
            picked = candidates[:k]
        else:
            picked = self._mmr(candidates, k, mmr_lambda, rrf)
        out = []
        for rank, i in enumerate(picked):
            out.append(RetrievalResult(
                document=self._docs[i],
                score=float(rrf[i]),
                bm25=float(bm25[i]),
                dense=float(dense[i]),
                rank=rank,
            ))
        return out

    def _mmr(self, candidates: list[int], k: int,
             lam: float, rrf: np.ndarray) -> list[int]:
        if not candidates:
            return []
        chosen: list[int] = []
        remaining = list(candidates)
        while remaining and len(chosen) < k:
            if not chosen:
                pick = remaining.pop(0)
                chosen.append(pick)
                continue
            best_i, best_score = None, -np.inf
            for i in remaining:
                rel = rrf[i]
                div = max(cosine(self._dense_matrix[i],
                                 self._dense_matrix[j])
                          for j in chosen)
                mmr = lam * rel - (1 - lam) * div
                if mmr > best_score:
                    best_score = mmr
                    best_i = i
            chosen.append(best_i)
            remaining.remove(best_i)
        return chosen
