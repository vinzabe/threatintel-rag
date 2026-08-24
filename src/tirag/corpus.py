"""Versioned intel documents with dated indicators."""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib


@dataclasses.dataclass(frozen=True, slots=True)
class Document:
    id: str
    text: str
    published: dt.date
    source: str = ""
    version: int = 1

    def content_hash(self) -> str:
        return hashlib.sha256(
            f"{self.id}:{self.version}:{self.text}".encode()).hexdigest()[:16]


@dataclasses.dataclass(frozen=True, slots=True)
class Corpus:
    documents: tuple[Document, ...]

    @property
    def version(self) -> str:
        """Content-addressed corpus version: changes iff any document changes."""
        h = hashlib.sha256()
        for d in sorted(self.documents, key=lambda x: x.id):
            h.update(d.content_hash().encode())
        return h.hexdigest()[:16]

    def by_id(self) -> dict[str, Document]:
        return {d.id: d for d in self.documents}
