"""LLM-as-a-judge scoring of a candidate answer against the retrieved context."""

from __future__ import annotations

import json
import re
from typing import Any

from evalai.llm.base import LLMClient
from evalai.rag.generator import format_context

JUDGE_PROMPT = """You are a strict evaluator for retrieval-augmented question answering.
Judge the candidate answer using ONLY the context passages below.

Rubric for judge_score (0.0 to 1.0):
- 1.0: correct, complete, every claim supported by the context. If the context does not
       contain the answer (or the question has a false premise), the answer clearly says so.
- 0.7: mostly correct and supported, minor omissions.
- 0.4: partially correct, or includes some unsupported claims.
- 0.0: wrong, off-topic, or confidently answers with facts not in the context.

Return STRICT JSON only, no prose, with keys:
  "judge_score": float 0-1,
  "grounded": boolean (all claims supported by context),
  "hallucination_risk": "low" | "medium" | "high",
  "why": string (<= 40 words)

Question:
{question}

Context:
{context}

Candidate answer:
{answer}
"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object in ``text`` (tolerates code fences and surrounding prose)."""
    payload = (text or "").strip()
    candidates = [payload]
    match = _JSON_RE.search(payload)
    if match:
        candidates.append(match.group(0))
    for cand in candidates:
        cand = cand.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return {}


def parse_judgement(raw: str) -> dict[str, Any]:
    parsed = extract_json(raw)
    try:
        score = float(parsed.get("judge_score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    risk = str(parsed.get("hallucination_risk", "high")).lower()
    if risk not in {"low", "medium", "high"}:
        risk = "high"
    return {
        "judge_score": min(1.0, max(0.0, score)),
        "grounded": bool(parsed.get("grounded", False)),
        "hallucination_risk": risk,
        "why": str(parsed.get("why", "Judge output could not be parsed; defaulted to 0.")),
        "parsed": bool(parsed),
    }


def judge_answer(
    question: str,
    retrieved: dict,
    candidate_answer: str,
    *,
    client: LLMClient,
    judge_model: str,
) -> dict[str, Any]:
    prompt = JUDGE_PROMPT.format(
        question=question, context=format_context(retrieved), answer=candidate_answer
    )
    result = client.chat(
        judge_model, [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=800
    )
    out = parse_judgement(result.text)
    out["raw_judge_output"] = result.text
    out["judge_model"] = judge_model
    return out
