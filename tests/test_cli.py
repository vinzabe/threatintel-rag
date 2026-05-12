"""CLI tests."""
from __future__ import annotations

import json

import pytest

from threatintel_rag.cli import build_parser, cmd_ask, cmd_list_sources, main
from threatintel_rag.rag import RAGEngine


def test_list_sources_prints_counts(capsys):
    rc = main(["list-sources"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "cve" in out
    assert "TOTAL" in out


def test_ask_text_format(capsys, engine):
    args = build_parser().parse_args(["ask", "Log4j RCE"])
    rc = cmd_ask(args, engine=engine)
    out = capsys.readouterr().out
    assert rc == 0
    assert "Citations:" in out


def test_ask_json_format(capsys, engine):
    args = build_parser().parse_args([
        "ask", "Log4j RCE", "--format", "json"])
    rc = cmd_ask(args, engine=engine)
    out = capsys.readouterr().out
    obj = json.loads(out)
    assert "answer" in obj
    assert "citations" in obj
    assert rc == 0


def test_ask_with_source_filter(capsys, engine):
    args = build_parser().parse_args([
        "ask", "remote desktop", "--source", "mitre",
        "--format", "json"])
    cmd_ask(args, engine=engine)
    obj = json.loads(capsys.readouterr().out)
    for r in obj["retrieved"]:
        assert r["source"] == "mitre"


def test_ask_no_llm_flag(capsys, index):
    args = build_parser().parse_args([
        "ask", "Heartbleed", "--no-llm", "--format", "json"])
    e = RAGEngine(index=index)
    cmd_ask(args, engine=e)
    obj = json.loads(capsys.readouterr().out)
    assert obj["used_llm"] is False


def test_ask_k_argument(capsys, engine):
    args = build_parser().parse_args([
        "ask", "vulnerability", "-k", "2", "--format", "json"])
    e = RAGEngine(index=engine.index, k=args.k)
    cmd_ask(args, engine=e)
    obj = json.loads(capsys.readouterr().out)
    assert len(obj["retrieved"]) == 2


def test_main_requires_subcommand():
    with pytest.raises(SystemExit):
        main([])


def test_main_unknown_subcommand():
    with pytest.raises(SystemExit):
        main(["nonexistent"])


def test_list_sources_function_direct(capsys):
    cmd_list_sources(None)
    out = capsys.readouterr().out
    lines = [l for l in out.strip().split("\n") if l]
    assert any(l.startswith("TOTAL") for l in lines)


def test_ask_text_output_includes_answer_body(capsys, engine):
    args = build_parser().parse_args(["ask", "ransomware impact"])
    cmd_ask(args, engine=engine)
    out = capsys.readouterr().out
    assert len(out) > 50
