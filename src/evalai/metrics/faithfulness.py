from __future__ import annotations

from evalai.metrics.text import content_terms


def score_faithfulness(answer: str, retrieved_docs: list[str]) -> dict:
    """Share of the answer's content terms that also appear in the retrieved context.

    A cheap, deterministic proxy for "is the answer drawn from the context?".
    1.0 = every content word in the answer is found in the context.
    """
    if not retrieved_docs:
        return {"score": 0.0, "reason": "no retrieved context"}
    answer_terms = content_terms(answer)
    if not answer_terms:
        return {"score": 0.0, "reason": "empty answer"}
    context_terms = content_terms(" ".join(retrieved_docs))
    overlap = len(answer_terms & context_terms) / len(answer_terms)
    return {"score": round(overlap, 3), "reason": "content-term overlap with context"}
