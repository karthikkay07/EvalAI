"""Score a single (question, answer, retrieved context) triple and persist the result."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from evalai.metrics import (
    is_refusal,
    retrieval_metrics,
    score_faithfulness,
    score_hallucination,
    score_relevancy,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def score_answer(
    question: str,
    answer: str,
    retrieved: dict,
    reference_ids: list[str] | None = None,
    k: int = 5,
) -> dict:
    docs = retrieved.get("documents", [])
    retrieved_ids = [m.get("doc_id", "") for m in retrieved.get("metadatas", [])]
    return {
        "faithfulness": score_faithfulness(answer, docs),
        "hallucination": score_hallucination(answer, docs),
        "relevancy": score_relevancy(question, answer),
        "retrieval": retrieval_metrics(retrieved_ids, reference_ids or [], k),
        "refused": is_refusal(answer),
    }


def run_eval_suite(
    question: str,
    answer: str,
    retrieved: dict,
    output_dir: str,
    reference_ids: list[str] | None = None,
    k: int = 5,
) -> dict:
    now = utc_now()
    results = {
        "timestamp": now.isoformat(),
        "question": question,
        "answer": answer,
        "metrics": score_answer(question, answer, retrieved, reference_ids, k),
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    file_path = out / f"eval_{now.strftime('%Y%m%d_%H%M%S_%f')}.json"
    file_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    results["saved_to"] = str(file_path)
    return results
