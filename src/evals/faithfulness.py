from __future__ import annotations


def score_faithfulness(answer: str, retrieved_docs: list[str]) -> dict:
    if not retrieved_docs:
        return {"score": 0.0, "reason": "no retrieved context"}
    answer_terms = {w.lower() for w in answer.split() if len(w) > 4}
    context_terms = {w.lower() for d in retrieved_docs for w in d.split() if len(w) > 4}
    if not answer_terms:
        return {"score": 0.0, "reason": "empty answer"}
    overlap = len(answer_terms & context_terms) / max(1, len(answer_terms))
    return {"score": round(overlap, 3), "reason": "term overlap proxy"}
