from __future__ import annotations

from evalai.metrics.text import content_terms, tokenize


def score_hallucination(answer: str, retrieved_docs: list[str]) -> dict:
    """Groundedness score: ``1 - (unsupported long tokens / content tokens)``.

    Higher is better (fewer tokens that never occur in the context). Long tokens
    (>= 6 chars) are used because they are mostly names, numbers and technical terms,
    which is where fabricated facts tend to show up.
    """
    if not answer or not answer.strip():
        return {"score": 0.0, "unsupported": [], "reason": "empty answer"}
    if not retrieved_docs:
        return {"score": 0.0, "unsupported": [], "reason": "no context to validate against"}
    answer_tokens = set(tokenize(answer, min_len=2))
    if not answer_tokens:
        return {"score": 0.0, "unsupported": [], "reason": "no content tokens"}
    context_tokens = content_terms(" ".join(retrieved_docs), min_len=2)
    unsupported = sorted(t for t in answer_tokens if len(t) >= 6 and t not in context_tokens)
    ratio = 1.0 - len(unsupported) / len(answer_tokens)
    return {
        "score": round(max(0.0, ratio), 3),
        "unsupported": unsupported[:20],
        "reason": "unsupported-token heuristic (higher = more grounded)",
    }
