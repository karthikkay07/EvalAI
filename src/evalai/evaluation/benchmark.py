"""Compare several models on one question (used by the dashboard's Model Eval tab)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from time import perf_counter
from typing import Any

from evalai.evaluation.runner import utc_now
from evalai.llm.base import LLMClient
from evalai.metrics import (
    retrieval_metrics,
    score_faithfulness,
    score_hallucination,
    score_relevancy,
)
from evalai.metrics.judge import judge_answer
from evalai.rag.generator import generate
from evalai.rag.retriever import retrieve

DEFAULT_WEIGHTS = {
    "faithfulness": 0.30,
    "hallucination": 0.25,
    "relevancy": 0.20,
    "retrieval": 0.10,
    "judge_score": 0.15,
}


def parse_model_list(raw: str) -> list[str]:
    models = [part.strip() for part in raw.split(",")]
    return [m for m in models if m]


def _score_retrieval(retrieved: dict, reference_ids: list[str], k: int) -> float:
    retrieved_ids = [m.get("doc_id", "") for m in retrieved.get("metadatas", [])]
    rt = retrieval_metrics(retrieved_ids, reference_ids, k)
    return float(rt.get("precision_at_k", 0.0))


def _composite_score(metrics: dict[str, float], weights: dict[str, float]) -> float:
    total_w = sum(weights.values()) or 1.0
    score = 0.0
    for key, weight in weights.items():
        score += float(metrics.get(key, 0.0)) * float(weight)
    return round(score / total_w, 4)


def _run_single_model(
    *,
    model: str,
    question: str,
    retrieved: dict,
    client: LLMClient,
    judge_model: str,
    weights: dict[str, float],
    reference_ids: list[str],
    k: int,
) -> dict[str, Any]:
    started = perf_counter()
    answer = generate(question, retrieved, client, model).text
    latency_ms = round((perf_counter() - started) * 1000, 1)

    faithfulness = score_faithfulness(answer, retrieved.get("documents", []))
    hallucination = score_hallucination(answer, retrieved.get("documents", []))
    relevancy = score_relevancy(question, answer)
    retrieval_score = _score_retrieval(retrieved, reference_ids, k)
    judge = judge_answer(question, retrieved, answer, client=client, judge_model=judge_model)

    numeric_metrics = {
        "faithfulness": float(faithfulness.get("score", 0.0)),
        "hallucination": float(hallucination.get("score", 0.0)),
        "relevancy": float(relevancy.get("score", 0.0)),
        "retrieval": float(retrieval_score),
        "judge_score": float(judge.get("judge_score", 0.0)),
    }
    total_score = _composite_score(numeric_metrics, weights)

    return {
        "model": model,
        "answer": answer,
        "latency_ms": latency_ms,
        "metrics": {
            "faithfulness": faithfulness,
            "hallucination": hallucination,
            "relevancy": relevancy,
            "retrieval": {
                "score": retrieval_score,
                "reason": "precision_at_k proxy in benchmark mode",
            },
            "judge": judge,
        },
        "numeric_metrics": numeric_metrics,
        "total_score": total_score,
        "status": "ok",
    }


def run_model_benchmark(
    *,
    collection,
    question: str,
    model_names: list[str],
    client: LLMClient,
    judge_model: str,
    k: int,
    output_dir: str,
    weights: dict[str, float] | None = None,
    reference_ids: list[str] | None = None,
    per_model_timeout_s: float = 120.0,
) -> dict[str, Any]:
    weights = weights or DEFAULT_WEIGHTS.copy()
    reference_ids = reference_ids or []

    retrieved = retrieve(collection, question, k)
    runs: list[dict[str, Any]] = []

    for model in model_names:
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(
                    _run_single_model,
                    model=model,
                    question=question,
                    retrieved=retrieved,
                    client=client,
                    judge_model=judge_model,
                    weights=weights,
                    reference_ids=reference_ids,
                    k=k,
                )
                result = fut.result(timeout=per_model_timeout_s)
                runs.append(result)
        except FuturesTimeoutError:
            runs.append(
                {
                    "model": model,
                    "status": "timeout",
                    "error": f"Timed out after {per_model_timeout_s}s",
                    "total_score": 0.0,
                    "latency_ms": None,
                }
            )
        except Exception as exc:  # pragma: no cover - runtime network/model errors
            runs.append(
                {
                    "model": model,
                    "status": "error",
                    "error": str(exc),
                    "total_score": 0.0,
                    "latency_ms": None,
                }
            )

    ranked = sorted(
        runs,
        key=lambda r: (
            float(r.get("total_score", 0.0)),
            float((r.get("numeric_metrics") or {}).get("faithfulness", 0.0)),
            float((r.get("numeric_metrics") or {}).get("judge_score", 0.0)),
            -float(r.get("latency_ms") or 1e12),
        ),
        reverse=True,
    )

    winner = next((r for r in ranked if r.get("status") == "ok"), ranked[0] if ranked else None)
    now = utc_now()
    payload = {
        "timestamp": now.isoformat(),
        "question": question,
        "provider": getattr(client, "provider", "?"),
        "models": model_names,
        "judge_model": judge_model,
        "weights": weights,
        "top_k": k,
        "retrieved": retrieved,
        "ranked_results": ranked,
        "winner_model": winner.get("model") if winner else None,
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    file_path = out / f"benchmark_{stamp}.json"
    file_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["saved_to"] = str(file_path)
    return payload
