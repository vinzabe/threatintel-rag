"""Corpus loading + normalisation.

A :class:`Document` is the unit of retrieval. Every fixture row is
converted into one document with: ``doc_id``, ``source``
(cve/shodan/censys/mitre), ``title``, ``text`` (the searchable body),
and an arbitrary ``metadata`` dict (kept for citation rendering).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Iterable

_DEFAULT_FIXTURES = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "fixtures")


@dataclass
class Document:
    doc_id: str
    source: str
    title: str
    text: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"doc_id": self.doc_id, "source": self.source,
                "title": self.title, "text": self.text,
                "metadata": dict(self.metadata)}


@dataclass
class Corpus:
    documents: list[Document] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.documents)

    def __iter__(self):
        return iter(self.documents)

    def by_id(self, doc_id: str) -> Document | None:
        for d in self.documents:
            if d.doc_id == doc_id:
                return d
        return None

    def by_source(self, source: str) -> list[Document]:
        return [d for d in self.documents if d.source == source]

    def add(self, doc: Document) -> None:
        if any(d.doc_id == doc.doc_id for d in self.documents):
            raise ValueError(f"duplicate doc_id: {doc.doc_id}")
        self.documents.append(doc)


# ----- normalisers --------------------------------------------------
def _from_cve(rows: Iterable[dict]) -> list[Document]:
    out = []
    for r in rows:
        text = (
            f"{r['id']}: {r['summary']} CVSS={r.get('cvss','?')} "
            f"vendor={r.get('vendor','')} product={r.get('product','')} "
            f"cwe={r.get('cwe','')}")
        out.append(Document(
            doc_id=r["id"], source="cve",
            title=f"{r['id']} ({r.get('vendor','')}/"
                  f"{r.get('product','')})",
            text=text, metadata=dict(r)))
    return out


def _from_shodan(rows: Iterable[dict]) -> list[Document]:
    out = []
    for r in rows:
        ports = ",".join(str(p) for p in r.get("ports", []))
        vulns = ",".join(r.get("vulns", []))
        text = (
            f"Shodan host {r['ip']} hostnames="
            f"{','.join(r.get('hostnames', []))} ports={ports} "
            f"banner={r.get('banner','')} vulns={vulns} "
            f"country={r.get('country','')} org={r.get('org','')}")
        out.append(Document(
            doc_id=r["id"], source="shodan",
            title=f"Shodan {r['ip']}",
            text=text, metadata=dict(r)))
    return out


def _from_censys(rows: Iterable[dict]) -> list[Document]:
    out = []
    for r in rows:
        text = (
            f"Cert subject={r.get('subject_cn','')} "
            f"issuer={r.get('issuer_cn','')} "
            f"san={','.join(r.get('san', []))} "
            f"self_signed={r.get('self_signed', False)} "
            f"wildcard={r.get('wildcard', False)} "
            f"validity={r.get('not_before','')}..{r.get('not_after','')}")
        if r.get("lookalike_target"):
            text += f" lookalike_target={r['lookalike_target']}"
        out.append(Document(
            doc_id=r["id"], source="censys",
            title=f"Cert {r.get('subject_cn','?')}",
            text=text, metadata=dict(r)))
    return out


def _from_mitre(rows: Iterable[dict]) -> list[Document]:
    out = []
    for r in rows:
        text = (
            f"ATT&CK {r['id']} {r['name']} ({r.get('tactic','')}): "
            f"{r['description']}")
        out.append(Document(
            doc_id=r["id"], source="mitre",
            title=f"{r['id']} {r['name']}",
            text=text, metadata=dict(r)))
    return out


_LOADERS = {
    "cve": _from_cve, "shodan": _from_shodan,
    "censys": _from_censys, "mitre": _from_mitre,
}


def load_default_corpus(fixtures_dir: str = _DEFAULT_FIXTURES) -> Corpus:
    """Load the bundled fixtures into a :class:`Corpus`."""
    files = {
        "cve": "cves.json", "shodan": "shodan.json",
        "censys": "censys_certs.json", "mitre": "mitre.json",
    }
    corpus = Corpus()
    for source, fname in files.items():
        path = os.path.join(fixtures_dir, fname)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            rows = json.load(fh)
        for doc in _LOADERS[source](rows):
            corpus.add(doc)
    return corpus


# ---- tokeniser used by index --------------------------------------
_WORD = re.compile(r"[A-Za-z0-9_.-]+")


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]
