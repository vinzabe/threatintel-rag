"""HybridIndex tests."""
from __future__ import annotations

import numpy as np

from threatintel_rag.corpus import Corpus, Document
from threatintel_rag.index import HybridIndex


def test_index_size_matches_corpus(index, corpus):
    assert len(index) == len(corpus)


def test_bm25_returns_per_doc_array(index, corpus):
    s = index.bm25("Log4j JNDI")
    assert s.shape == (len(corpus),)
    assert s.dtype == np.float32


def test_bm25_log4j_top_match_is_log4shell(index):
    s = index.bm25("Log4j JNDI deserialization remote code execution")
    top_idx = int(np.argmax(s))
    assert index._docs[top_idx].doc_id == "CVE-2021-44228"


def test_dense_returns_per_doc_array(index, corpus):
    s = index.dense("openssl heartbleed")
    assert s.shape == (len(corpus),)


def test_search_returns_topk(index):
    res = index.search("heartbleed openssl tls", k=3)
    assert len(res) == 3
    assert res[0].rank == 0


def test_search_top_includes_heartbleed(index):
    res = index.search("openssl heartbeat memory disclosure private key",
                       k=5)
    ids = [r.document.doc_id for r in res]
    assert "CVE-2014-0160" in ids


def test_search_source_filter(index):
    res = index.search("vulnerability", k=3, source_filter=["mitre"])
    assert all(r.document.source == "mitre" for r in res)


def test_search_invalid_source_filter_returns_only_matching(index):
    res = index.search("anything", k=2, source_filter=["censys"])
    for r in res:
        assert r.document.source == "censys"


def test_search_empty_corpus_returns_empty():
    idx = HybridIndex(corpus=Corpus())
    assert idx.search("anything", k=3) == []


def test_search_no_mmr_keeps_rrf_order(index):
    res = index.search("ransomware impact encryption", k=3,
                       use_mmr=False)
    assert len(res) == 3


def test_search_returns_unique_docs(index):
    res = index.search("microsoft windows", k=4)
    ids = [r.document.doc_id for r in res]
    assert len(ids) == len(set(ids))


def test_retrieval_result_to_dict(index):
    r = index.search("log4j", k=1)[0]
    d = r.to_dict()
    assert "doc_id" in d and "score" in d and "bm25" in d


def test_search_handles_unknown_terms(index):
    """Unknown query terms should not crash; result list may be small."""
    res = index.search("zzz_nonsense_term_xyz", k=3)
    assert isinstance(res, list)


def test_bm25_score_zero_for_unknown_term(index, corpus):
    s = index.bm25("zzz_nonsense_term_xyz")
    assert float(s.sum()) == 0.0


def test_search_bluekeep_query_finds_cve(index):
    res = index.search("BlueKeep RDP Windows pre-auth RCE", k=3)
    ids = [r.document.doc_id for r in res]
    assert "CVE-2019-0708" in ids


def test_search_mitre_query_finds_technique(index):
    res = index.search("brute force credentials password attack", k=3)
    ids = [r.document.doc_id for r in res]
    assert "T1110" in ids


def test_mmr_diversifies_results(index):
    """MMR should not always pick from the same source."""
    res = index.search("vulnerability remote code execution", k=5,
                       use_mmr=True, mmr_lambda=0.4)
    sources = {r.document.source for r in res}
    assert len(sources) >= 2


def test_search_k_larger_than_corpus_clipped():
    c = Corpus()
    c.add(Document("a", "cve", "t", "x"))
    c.add(Document("b", "cve", "t", "y"))
    idx = HybridIndex(corpus=c)
    res = idx.search("x", k=10)
    assert len(res) <= 2
