# Security Policy

## Reporting a Vulnerability

Please report security issues privately to **g@abejar.net**. Do not
open a public GitHub issue.

We acknowledge reports within 72 hours and aim to ship a fix or
mitigation within 30 days for high-severity issues.

## Scope

`threatintel-rag` is a retrieval-augmented Q&A engine over local
threat-intel fixtures. It does not call any remote network service
other than the LLM endpoint configured via `LLM_BASE_URL`.

The RAG generator uses an **anti-hallucination guard** that strips any
citation whose document id is not in the retrieved context and marks
the answer `low_confidence` if zero valid citations remain. Reports
that demonstrate a way to bypass this guard (e.g., through prompt
injection, citation-style mimicry, or an unusual unicode bracket form)
are in scope and welcomed.

## Out of Scope

- Findings that require modifying bundled fixture data (the project
  is read-only).
- Generic LLM-jailbreak topics that do not relate to citation
  validation.
