import json
from pathlib import Path

import pytest

from tirag.cli import EXIT_OK, EXIT_WEAK, main

FIX = Path(__file__).parent / "fixtures"
C = str(FIX / "intel.json")


def test_fresh_answer_exit_ok(capsys):
    rc = main(["ask", C, "Volt HTTPS beaconing C2", "--now", "2026-08-01"])
    assert rc == EXIT_OK
    assert "203.0.113.10" in capsys.readouterr().out


def test_only_stale_exit_weak(capsys):
    rc = main(["ask", C, "Volt IRC legacy sinkholed", "--now", "2026-08-01",
               "--staleness", "365"])
    assert rc == EXIT_WEAK   # only the 2019 doc matches -> stale


def test_abstain_exit_weak(capsys):
    rc = main(["ask", C, "nonexistent quantum teapot", "--now", "2026-08-01"])
    assert rc == EXIT_WEAK


def test_json_output(capsys):
    main(["ask", C, "ransomware ChaCha20", "--now", "2026-08-01", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert "corpus_version" in d and d["citations"]


def test_version():
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
