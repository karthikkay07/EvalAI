from __future__ import annotations


def score_hallucination(answer: str, retrieved_docs: list[str]) -> dict:
    if not answer.strip():
        return {"score": 1.0, "reason": "empty answer"}
    if not retrieved_docs:
        return {"score": 0.0, "reason": "no context to validate against"}
    answer_tokens = set(answer.lower().split())
    context_tokens = set(" ".join(retrieved_docs).lower().split())
    unsupported = len([t for t in answer_tokens if len(t) > 5 and t not in context_tokens])
    ratio = 1.0 - (unsupported / max(1, len(answer_tokens)))
    return {"score": round(max(0.0, ratio), 3), "reason": "unsupported-token heuristic"}
