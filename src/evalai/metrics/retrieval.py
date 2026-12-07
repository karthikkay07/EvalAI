from __future__ import annotations


def retrieval_metrics(retrieved: list[str], reference_ids: list[str], k: int) -> dict:
    """Rank metrics over a list of retrieved document ids (one entry per retrieved chunk).

    - ``precision_at_k``: share of the top-k chunks that come from a relevant document
    - ``recall_at_k``: share of relevant documents with at least one chunk in the top-k
    - ``hit_at_k``: 1.0 if any relevant document appears in the top-k
    - ``mrr``: reciprocal rank of the first relevant chunk
    """
    empty = {"precision_at_k": 0.0, "recall_at_k": 0.0, "hit_at_k": 0.0, "mrr": 0.0}
    if not reference_ids or k <= 0:
        return empty
    refs = set(reference_ids)
    topk = retrieved[:k]
    relevant_flags = [doc_id in refs for doc_id in topk]
    first = next((i for i, flag in enumerate(relevant_flags, start=1) if flag), None)
    return {
        "precision_at_k": round(sum(relevant_flags) / k, 3),
        "recall_at_k": round(len(set(topk) & refs) / len(refs), 3),
        "hit_at_k": 1.0 if first else 0.0,
        "mrr": round(1.0 / first, 3) if first else 0.0,
    }
