import datetime as dt

from tirag.answer import answer
from tirag.corpus import Corpus, Document

NOW = dt.date(2026, 8, 1)


def _corpus():
    return Corpus((
        Document("fresh", "Volt uses HTTPS beaconing to 203.0.113.10 port 8443.",
                 dt.date(2026, 6, 1)),
        Document("old", "Volt legacy IRC C2 on 198.51.100.5, now sinkholed.",
                 dt.date(2019, 3, 15)),
    ))


def test_answer_cites_source_span():
    ans = answer(_corpus(), "Volt HTTPS beaconing", now=NOW)
    assert not ans.abstained
    assert any(c.document_id == "fresh" for c in ans.citations)
    assert "203.0.113.10" in ans.citations[0].span


def test_stale_intel_is_flagged():
    ans = answer(_corpus(), "Volt IRC legacy infrastructure", now=NOW,
                 staleness_days=365)
    stale = [c for c in ans.citations if c.stale]
    assert stale and stale[0].document_id == "old"


def test_abstains_when_no_evidence():
    ans = answer(_corpus(), "quantum teapot exfiltration", now=NOW)
    assert ans.abstained
    assert "abstain" in ans.note.lower()


def test_all_stale_notes_historical():
    corpus = Corpus((Document("old", "Volt IRC C2 sinkholed 198.51.100.5",
                              dt.date(2019, 1, 1)),))
    ans = answer(corpus, "Volt IRC C2", now=NOW, staleness_days=365)
    assert not ans.fresh_citations
    assert "historical" in ans.note


def test_corpus_version_in_answer():
    c = _corpus()
    ans = answer(c, "beaconing", now=NOW)
    assert ans.corpus_version == c.version
