"""``python -m threatintel_rag.cli`` — ask the RAG engine."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

from .corpus import load_default_corpus
from .index import HybridIndex
from .rag import RAGEngine


def _maybe_llm():
    if not (os.environ.get("LLM_API_KEY")
            and os.environ.get("LLM_BASE_URL")):
        return None
    try:
        from .llm_client import LLMClient
        return LLMClient(timeout=180.0)
    except Exception:
        return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="threatintel-rag",
        description="RAG over CVE/Shodan/Censys/MITRE intel.")
    sub = p.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question", help="natural language question")
    ask.add_argument("-k", type=int, default=5,
                     help="number of documents to retrieve")
    ask.add_argument("--source", action="append", default=None,
                     choices=["cve", "shodan", "censys", "mitre"])
    ask.add_argument("--no-llm", action="store_true",
                     help="force extractive (offline) mode")
    ask.add_argument("--format", choices=("text", "json"),
                     default="text")
    ls = sub.add_parser("list-sources", help="show corpus stats")
    ls.set_defaults  # type: ignore[attr-defined]
    return p


def cmd_ask(args, *, engine: Optional[RAGEngine] = None) -> int:
    if engine is None:
        corpus = load_default_corpus()
        idx = HybridIndex(corpus=corpus)
        llm = None if args.no_llm else _maybe_llm()
        engine = RAGEngine(index=idx, llm=llm, k=args.k)
    answer = engine.ask(args.question, source_filter=args.source)
    if args.format == "json":
        sys.stdout.write(
            json.dumps(answer.to_dict(), indent=2, default=str)
            + "\n")
    else:
        sys.stdout.write(answer.answer.rstrip() + "\n\n")
        if answer.citations:
            sys.stdout.write("Citations:\n")
            for c in answer.citations:
                sys.stdout.write(
                    f"  - [{c.doc_id}] {c.source}: {c.title}\n")
        if answer.rejected_citations:
            sys.stdout.write(
                "\nRejected (hallucinated) citations: "
                + ", ".join(answer.rejected_citations) + "\n")
    return 0


def cmd_list_sources(args) -> int:
    corpus = load_default_corpus()
    counts = {}
    for d in corpus:
        counts[d.source] = counts.get(d.source, 0) + 1
    for src, n in sorted(counts.items()):
        sys.stdout.write(f"{src}\t{n}\n")
    sys.stdout.write(f"TOTAL\t{len(corpus)}\n")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "ask":
        return cmd_ask(args)
    if args.cmd == "list-sources":
        return cmd_list_sources(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
