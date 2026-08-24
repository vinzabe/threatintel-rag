"""tirag — threat-intel question answering that cites its sources and knows when
its knowledge is stale.

Two failure modes ruin an intel Q&A system:
  * **Ungrounded answers** — a fluent paragraph with no traceable source is worse
    than useless in security, where being wrong gets someone breached.
  * **Stale confidence** — a 2019 C2 IP is not "wrong", it is *expired*; treating
    it as current is its own kind of error.

This engine retrieves over a versioned corpus, answers with span-level citations,
abstains when the evidence is thin, and gates every indicator on freshness.
"""
__version__ = "1.0.0"
