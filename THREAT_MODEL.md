# Threat model & scope

## What this is
A grounded question-answering aid over a curated threat-intel corpus. It returns
cited source spans with freshness metadata, abstaining when unsupported.

## Trust boundaries & limits
- **The corpus is trusted, curated intel.** Garbage or poisoned documents produce
  garbage citations; provenance/curation is upstream.
- **It does not synthesize across sources.** It surfaces the best-matching existing
  spans. This is deliberate (verifiability over fluency); complex analytical
  questions needing synthesis are a non-goal here.
- **Retrieval is lexical (BM25).** It matches terms/IOCs well but misses pure
  semantic paraphrase; swap in embeddings for that. Documented.
- **Freshness is heuristic on publish date**, not on whether an indicator is
  *actually* still live — a fresh document can contain a dead IOC. It flags likely
  staleness; it does not verify liveness (that would need active probing, out of
  scope).

## Non-goals
- Free-form generation / cross-document synthesis.
- Verifying an indicator is currently live.
- Being an intel source — it answers over the corpus you give it.

## Reporting
An answer that cites a span not in the corpus, or fails to flag clearly stale
intel, is a bug — report to **gabejar@usa.com**.
