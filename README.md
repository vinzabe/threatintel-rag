# threatintel-rag

Retrieval-augmented Q&A over four canonical threat-intel sources:
**CVE**, **Shodan**-style host scans, **Censys** certificate
transparency, and **MITRE ATT&CK** techniques.

A SOC-style RAG engine you can run on a laptop with no API keys other
than the LLM endpoint. The retriever is a hybrid of BM25 and a
deterministic hashing-trick dense vector (`HashingEmbedder`); fusion
is reciprocal rank with optional MMR diversification. The generator
forces the LLM to cite documents by `[doc_id]` and **strips** any
citation whose id is not in the retrieved context — an
anti-hallucination guard that prevents the model from inventing CVE
ids.

## Install

```sh
pip install -r requirements.txt
```

## Quick start

```sh
python -m threatintel_rag.cli list-sources
python -m threatintel_rag.cli ask "What is Log4Shell?"
python -m threatintel_rag.cli ask "Fortinet SSL VPN path traversal" \
    --source cve --format json
python -m threatintel_rag.cli ask "lateral movement RDP" --no-llm
```

When `LLM_API_KEY` and `LLM_BASE_URL` are set the CLI uses the
configured LLM; otherwise it returns an extractive top-3 answer.

## Architecture

```
threatintel_rag/
  corpus.py      # Document, Corpus, fixture loaders
  embeddings.py  # HashingEmbedder + cosine + idf helpers
  index.py       # HybridIndex (BM25 + dense + MMR)
  rag.py         # RAGEngine with citation enforcement
  cli.py         # argparse front-end
fixtures/
  cves.json
  shodan.json
  censys_certs.json
  mitre.json
```

## Anti-hallucination citation guard

After generation we extract every `[ID]` in the answer:

1. Citations whose id is in the retrieved context are kept.
2. Citations whose id is NOT in the context are stripped from the
   answer text **and** recorded under
   `RAGAnswer.rejected_citations`.
3. If zero valid citations remain we mark the answer
   `low_confidence=True` and prepend `[low confidence]`.

This makes it impossible for the LLM to fabricate a plausible-sounding
CVE id and have it shown to the user.

## Programmatic use

```python
from threatintel_rag import (
    RAGEngine, HybridIndex, load_default_corpus,
)

idx = HybridIndex(corpus=load_default_corpus())
ans = RAGEngine(index=idx).ask("Heartbleed OpenSSL")
print(ans.answer)
for c in ans.citations:
    print(" -", c.doc_id, c.title)
```

## Testing

```sh
pytest -q                          # mocked tests (no network)
LLM_LIVE=1 pytest tests/test_llm_live.py  # 5 live LLM smoke tests
```

## License

MIT — see [LICENSE](LICENSE).
