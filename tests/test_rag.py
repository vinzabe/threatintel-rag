"""RAGEngine tests using stub LLMs."""
from __future__ import annotations

import json

from threatintel_rag.corpus import Corpus, Document
from threatintel_rag.index import HybridIndex
from threatintel_rag.rag import RAGEngine


class _StubLLM:
    def __init__(self, payload):
        self.payload = payload
        self.last_prompt = None

    def chat_simple(self, prompt, **kw):
        self.last_prompt = prompt
        return self.payload


class _StreamLLM:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def chat_stream(self, prompt, **kw):
        for c in self.chunks:
            yield c

    def chat_simple(self, prompt, **kw):
        return "".join(self.chunks)


def test_extractive_fallback_when_no_llm(engine):
    a = engine.ask("Tell me about Log4j")
    assert not a.used_llm
    assert "[CVE-2021-44228]" in a.answer or a.citations
    assert a.citations  # at least one valid citation


def test_extractive_returns_low_conf_when_no_results():
    idx = HybridIndex(corpus=Corpus())
    e = RAGEngine(index=idx)
    a = e.ask("anything")
    assert a.low_confidence
    assert "cannot answer" in a.answer.lower() \
        or "no relevant" in a.answer.lower()


def test_llm_response_with_valid_citation(index):
    payload = ("Log4Shell is a JNDI deserialization RCE in Apache "
               "Log4j2 [CVE-2021-44228].")
    e = RAGEngine(index=index, llm=_StubLLM(payload))
    a = e.ask("What is Log4Shell?")
    assert a.used_llm
    assert a.citations
    assert a.citations[0].doc_id == "CVE-2021-44228"
    assert not a.low_confidence


def test_llm_hallucinated_citation_rejected(index):
    payload = "I think this is related to [CVE-9999-9999]."
    e = RAGEngine(index=index, llm=_StubLLM(payload))
    a = e.ask("What is foo?")
    assert "CVE-9999-9999" in a.rejected_citations
    assert "[CVE-9999-9999]" not in a.answer
    assert a.low_confidence
    assert a.answer.startswith("[low confidence]")


def test_llm_mixed_citations_only_valid_kept(index):
    payload = ("It's [CVE-2021-44228] but also [CVE-FAKE-1] here.")
    e = RAGEngine(index=index, llm=_StubLLM(payload))
    a = e.ask("Log4j JNDI deserialization exploit")
    valid = [c.doc_id for c in a.citations]
    assert "CVE-2021-44228" in valid
    assert "CVE-FAKE-1" in a.rejected_citations
    assert "[CVE-FAKE-1]" not in a.answer
    assert "[CVE-2021-44228]" in a.answer


def test_llm_dedupes_citations(index):
    payload = ("Repeated [CVE-2021-44228] citation [CVE-2021-44228] "
               "appears twice.")
    e = RAGEngine(index=index, llm=_StubLLM(payload))
    a = e.ask("Log4j JNDI deserialization exploit")
    assert len(a.citations) == 1
    assert a.citations[0].doc_id == "CVE-2021-44228"


def test_llm_error_falls_back_to_extractive(index):
    class _Boom:
        def chat_simple(self, *a, **kw):
            raise RuntimeError("net down")
    e = RAGEngine(index=index, llm=_Boom())
    a = e.ask("fortinet ssl vpn path traversal")
    assert "llm error" in a.answer
    # extractive citations may still be present
    assert any(c.doc_id == "CVE-2018-13379" for c in a.citations)


def test_streaming_llm_collects_full_response(index):
    chunks = ["Heartbleed is ", "a TLS heartbeat memory ",
              "leak [CVE-2014-0160]."]
    e = RAGEngine(index=index, llm=_StreamLLM(chunks))
    a = e.ask("what is heartbleed?", stream=True)
    assert a.used_llm
    assert "[CVE-2014-0160]" in a.answer
    assert any(c.doc_id == "CVE-2014-0160" for c in a.citations)


def test_source_filter_propagated(index):
    e = RAGEngine(index=index)
    a = e.ask("vulnerability", source_filter=["mitre"])
    for r in a.retrieved:
        assert r.document.source == "mitre"


def test_answer_to_dict_serialisable(engine):
    a = engine.ask("Log4j RCE")
    d = a.to_dict()
    assert json.dumps(d, default=str)
    assert "citations" in d and "retrieved" in d


def test_prompt_includes_doc_ids(index):
    stub = _StubLLM("ok [CVE-2021-44228]")
    e = RAGEngine(index=index, llm=stub)
    e.ask("what is log4shell?")
    assert "[CVE-2021-44228]" in stub.last_prompt
    assert "Cite every claim" in stub.last_prompt or \
        "cite every claim" in stub.last_prompt.lower()


def test_citation_to_dict():
    from threatintel_rag.rag import Citation
    c = Citation(doc_id="X", source="cve", title="t")
    d = c.to_dict()
    assert d == {"doc_id": "X", "source": "cve", "title": "t"}


def test_callable_llm(index):
    e = RAGEngine(index=index,
                  llm=lambda p: "answer [T1190] here")
    a = e.ask("Exploit Public-Facing Application initial access technique")
    assert a.used_llm
    assert any(c.doc_id == "T1190" for c in a.citations)


def test_retrieval_results_attached_to_answer(engine):
    a = engine.ask("openssl heartbleed")
    assert len(a.retrieved) >= 1
    assert a.retrieved[0].rank == 0
