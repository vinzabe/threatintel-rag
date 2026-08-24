"""CLI: ask a question against an intel corpus JSON.

Exit codes: 0 answered with fresh citations, 2 abstained OR only stale intel,
1 error.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .answer import answer
from .corpus import Corpus, Document

EXIT_OK, EXIT_ERROR, EXIT_WEAK = 0, 1, 2


def _load(path: str) -> Corpus:
    data: list[dict[str, Any]] = json.loads(Path(path).read_text())
    docs = tuple(Document(
        id=d["id"], text=d["text"],
        published=dt.date.fromisoformat(d["published"]),
        source=d.get("source", ""), version=int(d.get("version", 1)))
        for d in data)
    return Corpus(docs)


def _today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


def cmd_ask(a: argparse.Namespace) -> int:
    corpus = _load(a.corpus)
    now = dt.date.fromisoformat(a.now) if a.now else _today()
    ans = answer(corpus, a.query, now=now, staleness_days=a.staleness,
                 min_score=a.min_score)
    if a.json:
        print(json.dumps({
            "query": ans.query, "corpus_version": ans.corpus_version,
            "abstained": ans.abstained, "note": ans.note,
            "citations": [{"document_id": c.document_id, "span": c.span,
                           "published": c.published.isoformat(),
                           "age_days": c.age_days, "stale": c.stale}
                          for c in ans.citations]}, indent=2))
    else:
        print(f"Q: {ans.query}")
        print(f"corpus @ {ans.corpus_version} — {ans.note}\n")
        for c in ans.citations:
            tag = "STALE" if c.stale else "fresh"
            print(f"  [{tag} {c.age_days}d] {c.document_id}: {c.span}")
        if ans.abstained:
            print("  (abstained — no grounded answer)")
    return EXIT_OK if ans.fresh_citations else EXIT_WEAK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tirag", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="ask a question against an intel corpus")
    a.add_argument("corpus")
    a.add_argument("query")
    a.add_argument("--staleness", type=int, default=365,
                   help="days after which an indicator is stale")
    a.add_argument("--min-score", type=float, default=0.5)
    a.add_argument("--now", help="reference date YYYY-MM-DD (default: today)")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_ask)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rc: int = args.func(args)
        return rc
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
