"""Golden evaluation dataset and pinned corpus snapshot I/O."""

from __future__ import annotations

import gzip
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from evalai.corpus.base import CorpusDoc

CATEGORIES = ("answerable", "unanswerable", "false_premise")


@dataclass
class GoldenItem:
    id: str
    question: str
    category: str  # answerable | unanswerable | false_premise
    reference_docs: list[str] = field(default_factory=list)  # titles of relevant documents
    key_facts: list = field(default_factory=list)  # str or list of alternatives

    @property
    def should_refuse(self) -> bool:
        return self.category != "answerable"

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.id}: unknown category {self.category!r}")


def load_golden(path: str | Path) -> list[GoldenItem]:
    items = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            items.append(GoldenItem(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in golden dataset")
    return items


def save_corpus_snapshot(docs: list[CorpusDoc], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(asdict(doc), ensure_ascii=False) + "\n")


def load_corpus_snapshot(path: str | Path) -> list[CorpusDoc]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [CorpusDoc(**json.loads(line)) for line in fh if line.strip()]
