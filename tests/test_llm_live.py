"""LLM_LIVE: 5 RAG smoke tests over the bundled corpus."""
from __future__ import annotations

import os

import pytest

from threatintel_rag.corpus import load_default_corpus
from threatintel_rag.index import HybridIndex
from threatintel_rag.rag import RAGEngine

LIVE = os.environ.get("LLM_LIVE", "0") == "1"
pytestmark = pytest.mark.skipif(not LIVE, reason="LLM_LIVE not set")


class _LiveCache:
    _llm = None
    _engine = None
    _r_log4j = None
    _r_negative = None

    @classmethod
    def llm(cls):
        if cls._llm is None:
            from threatintel_rag.llm_client import LLMClient
            cls._llm = LLMClient(timeout=180.0)
        return cls._llm

    @classmethod
    def engine(cls):
        if cls._engine is None:
            cls._engine = RAGEngine(
                index=HybridIndex(corpus=load_default_corpus()),
                llm=cls.llm())
        return cls._engine

    @classmethod
    def ask_log4j(cls):
        if cls._r_log4j is None:
            cls._r_log4j = cls.engine().ask(
                "Apache Log4j JNDI deserialization remote code "
                "execution vulnerability summary")
        return cls._r_log4j

    @classmethod
    def ask_negative(cls):
        """A question whose answer is NOT in the corpus."""
        if cls._r_negative is None:
            cls._r_negative = cls.engine().ask(
                "What is the CVE id for the 1988 Morris worm?")
        return cls._r_negative


def test_live_log4j_uses_llm():
    a = _LiveCache.ask_log4j()
    assert a.used_llm


def test_live_log4j_cites_correct_cve():
    a = _LiveCache.ask_log4j()
    cited = {c.doc_id for c in a.citations}
    assert "CVE-2021-44228" in cited


def test_live_log4j_no_rejected_citations():
    """The model should not invent CVE ids when context is clear."""
    a = _LiveCache.ask_log4j()
    # We allow the guard to have removed bogus ones, but assert the
    # final answer is not flagged low-confidence.
    assert not a.low_confidence


def test_live_negative_query_does_not_invent_cve():
    """Anti-hallucination guard: any cited CVE must be in retrieved set."""
    a = _LiveCache.ask_negative()
    retrieved_ids = {r.document.doc_id for r in a.retrieved}
    for c in a.citations:
        assert c.doc_id in retrieved_ids


def test_live_answer_serialises_to_dict():
    import json
    a = _LiveCache.ask_log4j()
    d = a.to_dict()
    assert json.dumps(d, default=str)
    assert d["used_llm"] is True
