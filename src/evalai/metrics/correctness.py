"""Reference-based answer correctness: does the answer contain the expected key facts?"""

from __future__ import annotations

import re


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def score_key_facts(answer: str, key_facts: list[list[str] | str]) -> dict:
    """Fraction of key facts present in the answer.

    Each key fact is a string or a list of acceptable alternatives (synonyms,
    spellings), e.g. ``[["self-attention", "self attention"], "2017"]``.
    """
    if not key_facts:
        return {"score": None, "matched": [], "missing": []}
    haystack = f" {_norm(answer)} "
    matched, missing = [], []
    for fact in key_facts:
        options = [fact] if isinstance(fact, str) else list(fact)
        if any(f" {_norm(opt)} " in haystack for opt in options):
            matched.append(options[0])
        else:
            missing.append(options[0])
    return {
        "score": round(len(matched) / len(key_facts), 3),
        "matched": matched,
        "missing": missing,
    }
