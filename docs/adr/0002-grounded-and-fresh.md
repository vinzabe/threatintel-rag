# 2. Cite spans and gate on freshness; abstain rather than hallucinate

Date: 2026-08-24
Status: Accepted

## Context
In threat intel, a confidently-wrong or out-of-date answer causes real harm
(chasing a sinkholed IP, ignoring live infrastructure). Fluent free-form
generation optimizes for plausibility, which is exactly the wrong objective here.

## Decision
- The answer IS the citable source span(s) with document id and date — not a
  synthesized paragraph. An analyst verifies against the source, not the model.
- Abstain when no document clears the retrieval-score threshold.
- Every citation carries age and a `stale` flag (configurable staleness window);
  when the only support is stale, the answer is marked historical and the CLI
  exits non-zero.
- The corpus is content-addressed/versioned, so answers can be cache-invalidated
  precisely when their sources change.

## Consequences
- No hallucinated details: the system can only surface text that exists in the
  corpus. Its weakness is the inverse — it does not synthesize across documents;
  that is a deliberate trade for verifiability, stated as a non-goal.
- Freshness is a first-class output, tested (`test_stale_intel_is_flagged`,
  `test_all_stale_notes_historical`).
- Retrieval is BM25 for determinism and zero deps; the interface allows embeddings.
