from __future__ import annotations


def score_relevancy(question: str, answer: str) -> dict:
    q_terms = {w.lower() for w in question.split() if len(w) > 3}
    a_terms = {w.lower() for w in answer.split() if len(w) > 3}
    if not q_terms:
        return {"score": 0.0, "reason": "empty question"}
    overlap = len(q_terms & a_terms) / len(q_terms)
    return {"score": round(overlap, 3), "reason": "question-answer term overlap"}
