from __future__ import annotations

from evalai.metrics.text import content_terms


def score_relevancy(question: str, answer: str) -> dict:
    """Share of the question's content terms that the answer addresses."""
    q_terms = content_terms(question, min_len=3)
    if not q_terms:
        return {"score": 0.0, "reason": "empty question"}
    a_terms = content_terms(answer, min_len=3)
    overlap = len(q_terms & a_terms) / len(q_terms)
    return {"score": round(overlap, 3), "reason": "question-answer content-term overlap"}
