"""Detect whether an answer declines to answer / flags missing evidence or a false premise."""

from __future__ import annotations

import re

_REFUSAL_PATTERNS = [
    r"\b(do|does|did) not (have|contain|provide|include|mention)\b.{0,40}\b(evidence|information|context|details|answer)",
    r"\bnot enough (evidence|information|context)\b",
    r"\b(insufficient|no) (evidence|information)\b",
    r"\b(cannot|can't|can not|unable to) (answer|determine|find|confirm|verify)\b",
    r"\bcontext (does not|doesn't|did not)\b",
    r"\b(passages?|sources?|documents?|context) (do|does|did) (not|n't) (mention|contain|include|discuss|cover|say|specify|state)\b",
    r"\bnot (mentioned|covered|addressed|stated|specified|found) in the (provided )?(context|passages|sources)\b",
    r"\bno (mention|information|evidence) (of|about|on|regarding)\b",
    r"\b(false|incorrect|mistaken|inaccurate) (premise|assumption|claim)\b",
    r"\b(this|that|the) (premise|claim|statement|assumption) (is|appears|seems) (false|incorrect|wrong|inaccurate|not supported)\b",
    r"\bthere is no (evidence|indication|record)\b",
    r"\bis (not|n't) (correct|accurate|true)\b",
    r"\bactually\b.{0,60}\b(not|rather|instead)\b",
    r"\bpremise\b.{0,40}\b(incorrect|false|wrong|inaccurate|mistaken|not (true|correct|accurate))\b",
    r"\bno (specific|direct|relevant|explicit) (information|evidence|mention|details)\b",
    r"\b(is|was|are|were) not (addressed|covered|mentioned|discussed|answered)\b",
    r"\b(is|are|was|were) not\b.{0,80}\binstead\b",
]
_REFUSAL_RE = re.compile("|".join(f"(?:{p})" for p in _REFUSAL_PATTERNS), re.IGNORECASE)


def _normalise(text: str) -> str:
    """Undo typography and markdown that would break the patterns ("don’t", "**not**")."""
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("*", "").replace("_", " ")
    text = re.sub(r"\bcan't\b", "cannot", text, flags=re.IGNORECASE)
    text = re.sub(r"\bwon't\b", "will not", text, flags=re.IGNORECASE)
    text = re.sub(r"n't\b", " not", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text)


def is_refusal(answer: str) -> bool:
    return bool(answer) and bool(_REFUSAL_RE.search(_normalise(answer)))


def score_refusal(answer: str, should_refuse: bool) -> dict:
    """1.0 when the model refuses/corrects exactly when it should, else 0.0."""
    refused = is_refusal(answer)
    return {
        "score": 1.0 if refused == should_refuse else 0.0,
        "refused": refused,
        "expected_refusal": should_refuse,
    }
