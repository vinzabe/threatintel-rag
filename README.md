# threatintel-rag

**Threat-intel Q&A with grounded, span-cited answers — and freshness gating, because a 2019 C2 IP isn't wrong, it's expired.**

Two things ruin an intel Q&A system. **Ungrounded answers**: a fluent paragraph with no traceable source is worse than useless in security, where being confidently wrong gets someone breached. And **stale confidence**: treating a sinkholed 2019 indicator as current is its own kind of error.

`tirag` retrieves over a *versioned* corpus, answers with **span-level citations** you can verify, **abstains** when evidence is thin, and **gates every citation on freshness**.

```
$ tirag ask intel.json "Volt HTTPS beaconing C2" --now 2026-08-01
Q: Volt HTTPS beaconing C2
corpus @ 3f9a1c2e... — answer grounded in 1 fresh citation(s)

  [fresh 61d] APT-A-2026: The Volt group uses HTTPS beaconing to 203.0.113.10 on port 8443.
  [STALE 2696d] APT-A-2019: Legacy Volt infrastructure used IRC command and control on 198.51.100.5.
```

Same query surfaces both the current and the sinkholed infrastructure — but the 2019 one is clearly marked `STALE`, so an analyst doesn't chase a dead IP.

## What it does differently

- **Cites spans, doesn't hallucinate prose.** The answer is the supporting sentence(s) with document ids and dates — what an analyst can actually verify — not a synthesized paragraph that might invent details.
- **Abstains on thin evidence.** If no document clears the retrieval-score threshold, it says so and returns nothing, rather than dressing up a weak match as an answer.
- **Freshness is first-class.** Every citation carries its age and a `stale` flag; the CLI exits non-zero when the only support is stale, so a pipeline can flag "we only have historical intel on this".
- **Corpus is versioned.** The content-addressed corpus version is in every answer, so a cached answer can be invalidated exactly when its sources change.

## Quickstart (60 seconds)

```bash
git clone https://github.com/vinzabe/threatintel-rag && cd threatintel-rag
python -m pip install -e ".[dev]"

tirag ask intel.json "Volt HTTPS beaconing C2"
tirag ask intel.json "ransomware ChaCha20" --json
tirag ask intel.json "old IRC infrastructure" --staleness 365   # flags stale intel
```

Corpus is a JSON array of `{id, text, published, source, version}`. Exit codes: `0` fresh grounded answer, `2` abstained or only-stale support, `1` error.

Retrieval is BM25 (dependency-free, deterministic) to demonstrate grounding; swap in embeddings behind the same `search` interface for production semantics.

## Development

```bash
python -m pip install -e ".[dev]"
pytest --cov=tirag       # 14 tests, ~95% coverage
mypy --strict src/tirag  # clean
ruff check src tests     # clean
```

## License

MIT © vinzabe
