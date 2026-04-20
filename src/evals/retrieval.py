from __future__ import annotations


def retrieval_metrics(retrieved: list[str], reference_ids: list[str], k: int) -> dict:
    if not reference_ids:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0}
    topk = retrieved[:k]
    hit = len(set(topk) & set(reference_ids))
    return {
        "precision_at_k": round(hit / max(1, k), 3),
        "recall_at_k": round(hit / max(1, len(reference_ids)), 3),
    }
