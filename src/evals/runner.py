from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from evals.faithfulness import score_faithfulness
from evals.hallucination import score_hallucination
from evals.relevancy import score_relevancy
from evals.retrieval import retrieval_metrics


def run_eval_suite(
    question: str,
    answer: str,
    retrieved: dict,
    output_dir: str,
    reference_ids: list[str] | None = None,
    k: int = 5,
) -> dict:
    reference_ids = reference_ids or []
    docs = retrieved.get("documents", [])
    metas = retrieved.get("metadatas", [])
    retrieved_ids = [m.get("doc_id", "") for m in metas]

    results = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "question": question,
        "answer": answer,
        "metrics": {
            "faithfulness": score_faithfulness(answer, docs),
            "hallucination": score_hallucination(answer, docs),
            "relevancy": score_relevancy(question, answer),
            "retrieval": retrieval_metrics(retrieved_ids, reference_ids, k),
        },
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    file_path = out / f"eval_{stamp}.json"
    file_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    results["saved_to"] = str(file_path)
    return results
