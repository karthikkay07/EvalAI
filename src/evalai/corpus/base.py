from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CorpusDoc:
    """A source document before chunking."""

    doc_id: str
    title: str
    text: str
    source: str
    metadata: dict = field(default_factory=dict)
