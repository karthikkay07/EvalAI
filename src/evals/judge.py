from __future__ import annotations

import json
from typing import Any

import ollama


def _extract_json(text: str) -> dict[str, Any]:
    payload = text.strip()
    if payload.startswith("```"):
        payload = payload.strip("`")
        payload = payload.replace("json\n", "", 1).strip()
    try:
        data = json.loads(payload)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    return {}


def judge_answer(
    question: str,
    retrieved: dict,
    candidate_answer: str,
    *,
    judge_model: str,
    host: str,
) -> dict[str, Any]:
    docs = retrieved.get("documents", [])
    metas = retrieved.get("metadatas", [])
    context_blocks: list[str] = []
    for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
        context_blocks.append(f"[{i}] {meta.get('source', '?')} | {meta.get('title', '')}\n{doc}")
    context = "\n\n".join(context_blocks) if context_blocks else "No retrieved context."

    prompt = (
        "You are an evaluator for grounded QA.\n"
        "Score the candidate answer using the provided context only.\n"
        "Return STRICT JSON only with keys:\n"
        '  "judge_score" (float 0 to 1),\n'
        '  "why" (string, <=40 words),\n'
        '  "grounded" (boolean),\n'
        '  "hallucination_risk" (string: low|medium|high).\n\n'
        f"Question:\n{question}\n\n"
        f"Context:\n{context}\n\n"
        f"Candidate answer:\n{candidate_answer}\n"
    )

    client = ollama.Client(host=host)
    response = client.chat(model=judge_model, messages=[{"role": "user", "content": prompt}])
    raw = response["message"]["content"]
    parsed = _extract_json(raw)

    score = parsed.get("judge_score", 0.0)
    try:
        score = float(score)
    except (TypeError, ValueError):
        score = 0.0
    score = min(1.0, max(0.0, score))

    return {
        "judge_score": score,
        "why": str(parsed.get("why", "Judge output could not be parsed; defaulted to 0.")),
        "grounded": bool(parsed.get("grounded", False)),
        "hallucination_risk": str(parsed.get("hallucination_risk", "high")),
        "raw_judge_output": raw,
    }
