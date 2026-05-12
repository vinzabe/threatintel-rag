"""Deterministic dense embeddings via the hashing trick.

We avoid pulling in `sentence-transformers` (large, optional). Instead
each token hashes into one of ``dim`` buckets (default 256) with a
per-token sign. The resulting vector is L2-normalised so cosine reduces
to a dot product. Empirically this gives reasonable retrieval for the
small fixture set and runs anywhere with no model download.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .corpus import tokenize


@dataclass
class HashingEmbedder:
    dim: int = 256
    use_idf: bool = True

    def _idx_sign(self, token: str) -> tuple[int, float]:
        h = hashlib.blake2b(token.encode("utf-8"),
                            digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % self.dim
        sign = 1.0 if (h[4] & 1) else -1.0
        return idx, sign

    def embed(self, text: str,
              idf: dict[str, float] | None = None) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            idx, sign = self._idx_sign(tok)
            weight = 1.0
            if self.use_idf and idf is not None:
                weight = idf.get(tok, 1.0)
            v[idx] += sign * weight
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v /= norm
        return v

    def embed_many(self, texts: Iterable[str],
                   idf: dict[str, float] | None = None
                   ) -> np.ndarray:
        rows = [self.embed(t, idf=idf) for t in texts]
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack(rows)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_idf(docs: Iterable[str]) -> dict[str, float]:
    docs = list(docs)
    n = len(docs)
    df: dict[str, int] = {}
    for d in docs:
        for t in set(tokenize(d)):
            df[t] = df.get(t, 0) + 1
    return {t: math.log((n + 1) / (c + 1)) + 1.0
            for t, c in df.items()}
