"""Embedding & utility tests."""
from __future__ import annotations

import numpy as np

from threatintel_rag.embeddings import (
    HashingEmbedder,
    compute_idf,
    cosine,
)


def test_embed_returns_unit_vector():
    e = HashingEmbedder(dim=64)
    v = e.embed("hello world")
    assert v.shape == (64,)
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5


def test_embed_empty_text_zero_vector():
    e = HashingEmbedder(dim=32)
    v = e.embed("")
    assert v.shape == (32,)
    assert float(np.linalg.norm(v)) == 0.0


def test_embed_deterministic():
    e = HashingEmbedder(dim=64)
    v1 = e.embed("Apache Log4j JNDI exploit")
    v2 = e.embed("Apache Log4j JNDI exploit")
    assert np.array_equal(v1, v2)


def test_embed_similar_texts_similar_vectors():
    e = HashingEmbedder(dim=256)
    v1 = e.embed("openssl heartbeat tls memory disclosure")
    v2 = e.embed("openssl heartbleed tls memory disclosure")
    v3 = e.embed("ransomware encrypts files for impact")
    assert cosine(v1, v2) > cosine(v1, v3)


def test_embed_many_returns_matrix():
    e = HashingEmbedder(dim=8)
    m = e.embed_many(["a b c", "d e f", "g h i"])
    assert m.shape == (3, 8)


def test_embed_many_empty_input():
    e = HashingEmbedder(dim=8)
    m = e.embed_many([])
    assert m.shape == (0, 8)


def test_compute_idf_assigns_higher_to_rare():
    docs = ["the quick brown fox", "the brown dog",
            "the cat sat", "the rare term once"]
    idf = compute_idf(docs)
    assert idf["rare"] > idf["the"]


def test_cosine_orthogonal():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert abs(cosine(a, b)) < 1e-9


def test_cosine_identical():
    a = np.array([1.0, 2.0, 3.0])
    assert abs(cosine(a, a) - 1.0) < 1e-9


def test_cosine_zero_vector():
    assert cosine(np.zeros(3), np.array([1.0, 2.0, 3.0])) == 0.0


def test_idf_with_idf_dict_changes_embedding():
    e = HashingEmbedder(dim=64, use_idf=True)
    base = e.embed("the the the rare", idf=None)
    weighted = e.embed("the the the rare",
                       idf={"rare": 5.0, "the": 0.1})
    assert not np.allclose(base, weighted)
