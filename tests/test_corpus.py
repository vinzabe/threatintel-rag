"""Corpus loading tests."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from threatintel_rag.corpus import (
    Corpus,
    Document,
    load_default_corpus,
    tokenize,
)


def test_load_default_corpus_has_all_sources():
    c = load_default_corpus()
    sources = {d.source for d in c}
    assert {"cve", "shodan", "censys", "mitre"} <= sources


def test_corpus_total_count(corpus):
    assert len(corpus) >= 20


def test_corpus_by_id_lookup(corpus):
    d = corpus.by_id("CVE-2021-44228")
    assert d is not None
    assert d.source == "cve"
    assert "Log4j" in d.text or "log4j" in d.text.lower()


def test_corpus_by_id_missing(corpus):
    assert corpus.by_id("DOES-NOT-EXIST") is None


def test_corpus_by_source(corpus):
    cves = corpus.by_source("cve")
    assert len(cves) >= 5
    assert all(d.source == "cve" for d in cves)


def test_corpus_add_rejects_duplicates():
    c = Corpus()
    c.add(Document("d1", "x", "t", "text"))
    with pytest.raises(ValueError):
        c.add(Document("d1", "x", "t", "text"))


def test_corpus_iteration():
    c = Corpus()
    c.add(Document("a", "s", "t", "x"))
    c.add(Document("b", "s", "t", "y"))
    ids = [d.doc_id for d in c]
    assert ids == ["a", "b"]


def test_document_to_dict_round_trip():
    d = Document("id1", "cve", "t", "text", metadata={"k": "v"})
    obj = d.to_dict()
    assert obj["doc_id"] == "id1"
    assert obj["metadata"]["k"] == "v"


def test_tokenize_lowercases():
    assert tokenize("Foo BAR baz") == ["foo", "bar", "baz"]


def test_tokenize_preserves_cve_ids():
    assert "cve-2021-44228" in tokenize("CVE-2021-44228 affects Log4j.")


def test_tokenize_preserves_dotted_ids():
    assert "t1059.001" in tokenize("ATT&CK T1059.001 PowerShell")


def test_tokenize_handles_empty():
    assert tokenize("") == []


def test_load_default_corpus_handles_missing_dir():
    with tempfile.TemporaryDirectory() as td:
        c = load_default_corpus(fixtures_dir=td)
        assert len(c) == 0


def test_load_default_corpus_partial(tmp_path):
    only = tmp_path / "cves.json"
    only.write_text(json.dumps([{
        "id": "CVE-XX-1", "summary": "test", "cvss": 5.0,
        "vendor": "v", "product": "p"}]))
    c = load_default_corpus(fixtures_dir=str(tmp_path))
    assert len(c) == 1
    assert c.by_id("CVE-XX-1").source == "cve"


def test_shodan_doc_text_has_ports(corpus):
    d = corpus.by_id("shodan-203.0.113.10")
    assert "ports=" in d.text
    assert "22" in d.text
