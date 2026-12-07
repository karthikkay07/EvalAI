"""Shared text normalisation for the lexical metrics."""

from __future__ import annotations

import re

_CITATION_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-']*[a-z0-9]|[a-z0-9]")

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers herself him himself his how i if in into is it
    its itself just me more most my myself no nor not now of off on once only or other our ours
    ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours yourself yourselves
    based context provided according passage passages source sources
    """.split()
)


def strip_citations(text: str) -> str:
    return _CITATION_RE.sub(" ", text or "")


def tokenize(text: str, *, min_len: int = 1, drop_stopwords: bool = True) -> list[str]:
    """Lower-case word tokens with punctuation and [n] citations removed."""
    words = _WORD_RE.findall(strip_citations(text).lower())
    return [w for w in words if len(w) >= min_len and not (drop_stopwords and w in STOPWORDS)]


def content_terms(text: str, min_len: int = 4) -> set[str]:
    return set(tokenize(text, min_len=min_len))
