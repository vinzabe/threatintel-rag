import datetime as dt

from tirag.corpus import Corpus, Document
from tirag.retrieval import BM25, tokenize


def _corpus():
    return Corpus((
        Document("d1", "HTTPS beaconing command and control CDN", dt.date(2026, 1, 1)),
        Document("d2", "ransomware encrypts files with ChaCha20", dt.date(2026, 1, 1)),
    ))


def test_tokenize_handles_iocs():
    assert "203.0.113.10" in tokenize("beacon to 203.0.113.10 now")


def test_bm25_ranks_relevant_first():
    hits = BM25(_corpus()).search("command and control beaconing")
    assert hits[0].document.id == "d1"


def test_bm25_no_match_empty():
    assert BM25(_corpus()).search("quantum teapot") == []


def test_corpus_version_changes_with_content():
    c1 = _corpus()
    c2 = Corpus((Document("d1", "different text", dt.date(2026, 1, 1)),
                 c1.documents[1]))
    assert c1.version != c2.version
