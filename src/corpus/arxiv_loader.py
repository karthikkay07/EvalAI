from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterable, Iterator

import arxiv


@dataclass
class CorpusDoc:
    doc_id: str
    title: str
    text: str
    source: str
    metadata: dict


def _default_delay_seconds() -> float:
    raw = os.getenv("ARXIV_DELAY_SECONDS", "3.0")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 3.0


def _arxiv_client(delay_seconds: float) -> "arxiv.Client | None":
    if not hasattr(arxiv, "Client"):
        return None
    try:
        return arxiv.Client(delay_seconds=delay_seconds, num_retries=5)
    except TypeError:
        return arxiv.Client()


def _iter_results(search: arxiv.Search, delay_seconds: float) -> Iterable:
    client = _arxiv_client(delay_seconds)
    if client is not None:
        return client.results(search)

    def _legacy_with_sleep() -> Iterator:
        for i, paper in enumerate(search.results()):
            if i > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)
            yield paper

    return _legacy_with_sleep()


def load_arxiv(
    query: str,
    max_papers: int = 5,
    *,
    delay_seconds: float | None = None,
) -> list[CorpusDoc]:
    """Fetch ArXiv papers. Rate limiting: use ``delay_seconds`` or env ``ARXIV_DELAY_SECONDS`` (default 3s)."""
    if not query.strip():
        return []
    wait = delay_seconds if delay_seconds is not None else _default_delay_seconds()
    search = arxiv.Search(query=query, max_results=max_papers, sort_by=arxiv.SortCriterion.Relevance)
    docs: list[CorpusDoc] = []
    for paper in _iter_results(search, wait):
        summary = (paper.summary or "").strip()
        title = (paper.title or "Untitled").strip()
        docs.append(
            CorpusDoc(
                doc_id=str(getattr(paper, "entry_id", "")) or title,
                title=title,
                text=f"{title}\n\n{summary}",
                source="arxiv",
                metadata={
                    "url": str(getattr(paper, "entry_id", "")),
                    "published": str(getattr(paper, "published", "")),
                },
            )
        )
    return docs
