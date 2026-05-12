"""RAG generator with citation enforcement.

The engine retrieves :math:`k` documents and asks the LLM to answer
**only** from those documents and to cite them by their ``doc_id`` in
square brackets, e.g. ``"... using JNDI [CVE-2021-44228]."``. After
generation we:

1. Extract every ``[doc_id]`` from the answer.
2. Drop any citation whose id is not in the retrieved context (this is
   the anti-hallucination guard).
3. If the cleaned answer has zero valid citations, mark the answer
   ``low_confidence=True`` and prepend a disclaimer.

If no LLM is provided we fall back to an extractive concatenation of
the retrieved documents — useful for offline runs and the test suite.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .corpus import Document
from .index import HybridIndex, RetrievalResult


_CITE_RE = re.compile(r"\[([A-Za-z0-9._:\-]+)\]")


@dataclass
class Citation:
    doc_id: str
    source: str
    title: str

    def to_dict(self) -> dict:
        return {"doc_id": self.doc_id, "source": self.source,
                "title": self.title}


@dataclass
class RAGAnswer:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[RetrievalResult] = field(default_factory=list)
    used_llm: bool = False
    low_confidence: bool = False
    rejected_citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "retrieved": [r.to_dict() for r in self.retrieved],
            "used_llm": self.used_llm,
            "low_confidence": self.low_confidence,
            "rejected_citations": list(self.rejected_citations),
        }


@dataclass
class RAGEngine:
    index: HybridIndex
    llm: Any = None
    k: int = 5
    max_context_chars: int = 4000

    SYSTEM = (
        "You are a SOC analyst. Answer the user's question using ONLY "
        "the provided context. Cite every claim with a bracketed "
        "document id like [DOC_ID]. If the context is insufficient, "
        "say so explicitly. Never invent CVE ids, IPs, or technique "
        "ids — they MUST be present in the context."
    )

    def _build_prompt(self, question: str,
                      docs: list[RetrievalResult]) -> str:
        ctx_parts = []
        budget = self.max_context_chars
        for r in docs:
            chunk = (f"[{r.document.doc_id}] ({r.document.source}) "
                     f"{r.document.title}\n{r.document.text}")
            if len(chunk) > budget:
                chunk = chunk[:budget]
            ctx_parts.append(chunk)
            budget -= len(chunk)
            if budget <= 0:
                break
        ctx = "\n\n".join(ctx_parts)
        return (f"{self.SYSTEM}\n\n=== Context ===\n{ctx}\n\n"
                f"=== Question ===\n{question}\n\n=== Answer ===\n")

    def ask(self, question: str,
            source_filter: Iterable[str] | None = None,
            stream: bool = False) -> RAGAnswer:
        retrieved = self.index.search(
            question, k=self.k, source_filter=source_filter)
        ans = RAGAnswer(question=question, answer="",
                        retrieved=retrieved)
        if not retrieved:
            ans.answer = ("No relevant documents were retrieved. "
                          "I cannot answer this question.")
            ans.low_confidence = True
            return ans
        retrieved_ids = {r.document.doc_id for r in retrieved}
        if self.llm is None:
            self._extractive_fallback(ans, retrieved)
            self._validate_citations(ans, retrieved_ids, retrieved)
            return ans
        prompt = self._build_prompt(question, retrieved)
        try:
            if stream and hasattr(self.llm, "chat_stream"):
                chunks = []
                for c in self.llm.chat_stream(
                        prompt, max_tokens=512, temperature=0.0):
                    chunks.append(c)
                raw = "".join(chunks)
            elif hasattr(self.llm, "chat_simple"):
                raw = self.llm.chat_simple(
                    prompt, max_tokens=512, temperature=0.0)
            else:
                raw = str(self.llm(prompt))
            ans.used_llm = True
            ans.answer = raw.strip()
        except Exception as exc:
            self._extractive_fallback(
                ans, retrieved,
                preface=f"[llm error: {exc!r}; extractive fallback] ")
        self._validate_citations(ans, retrieved_ids, retrieved)
        return ans

    # ----- helpers --------------------------------------------------
    def _extractive_fallback(self, ans: RAGAnswer,
                             retrieved: list[RetrievalResult],
                             preface: str = "") -> None:
        bullets = []
        for r in retrieved[:3]:
            snippet = r.document.text.strip()
            if len(snippet) > 280:
                snippet = snippet[:280].rstrip() + "…"
            bullets.append(f"- [{r.document.doc_id}] {snippet}")
        ans.answer = (preface + "Top matching documents:\n"
                      + "\n".join(bullets))

    def _validate_citations(self, ans: RAGAnswer,
                            retrieved_ids: set[str],
                            retrieved: list[RetrievalResult]
                            ) -> None:
        cited = _CITE_RE.findall(ans.answer)
        valid_ids: list[str] = []
        rejected: list[str] = []
        for c in cited:
            if c in retrieved_ids:
                if c not in valid_ids:
                    valid_ids.append(c)
            else:
                rejected.append(c)
        if rejected:
            # Strip the rejected bracketed ids from the answer text so
            # downstream consumers do not see fabricated citations.
            for r in rejected:
                ans.answer = ans.answer.replace(f"[{r}]", "")
            ans.rejected_citations = sorted(set(rejected))
        ans.citations = []
        for vid in valid_ids:
            doc = next((r.document for r in retrieved
                        if r.document.doc_id == vid), None)
            if doc is None:
                continue
            ans.citations.append(Citation(
                doc_id=doc.doc_id, source=doc.source, title=doc.title))
        if not ans.citations:
            ans.low_confidence = True
            if not ans.answer.startswith("[low confidence]"):
                ans.answer = "[low confidence] " + ans.answer
