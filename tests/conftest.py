"""Shared fixtures."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from threatintel_rag.corpus import load_default_corpus  # noqa: E402
from threatintel_rag.index import HybridIndex  # noqa: E402
from threatintel_rag.rag import RAGEngine  # noqa: E402


@pytest.fixture(scope="session")
def corpus():
    return load_default_corpus()


@pytest.fixture(scope="session")
def index(corpus):
    return HybridIndex(corpus=corpus)


@pytest.fixture
def engine(index):
    return RAGEngine(index=index, llm=None)
