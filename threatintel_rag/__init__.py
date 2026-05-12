"""threatintel-rag — RAG over CVE/Shodan/Censys/MITRE threat intel.

A retrieval-augmented Q&A system tailored for SOC analysts. Documents
come from four canonical sources (CVE, Shodan-style host scans, Censys
certificate transparency, MITRE ATT&CK techniques). Retrieval is a
**hybrid** of BM25 + a deterministic hashing-trick dense vector. The
RAG generator forces the LLM to cite document IDs and **drops** any
answer with citations that don't exist in the retrieved set
(anti-hallucination guard).

Modules:

- :mod:`threatintel_rag.corpus` — load and normalise fixture sources.
- :mod:`threatintel_rag.embeddings` — deterministic dense vectors.
- :mod:`threatintel_rag.index` — `HybridIndex` (BM25 + dense + MMR).
- :mod:`threatintel_rag.rag` — `RAGEngine` with streaming + citation
  validation.
- :mod:`threatintel_rag.cli` — `python -m threatintel_rag.cli ask "..."`.
"""
from __future__ import annotations

from .corpus import Corpus, Document, load_default_corpus
from .embeddings import HashingEmbedder
from .index import HybridIndex, RetrievalResult
from .rag import Citation, RAGAnswer, RAGEngine

__all__ = [
    "Citation",
    "Corpus",
    "Document",
    "HashingEmbedder",
    "HybridIndex",
    "RAGAnswer",
    "RAGEngine",
    "RetrievalResult",
    "load_default_corpus",
]
