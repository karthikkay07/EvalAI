"""Golden-dataset benchmark: run many models over a labelled question set and score everything."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from evalai.evaluation.dataset import GoldenItem
from evalai.llm.base import ChatResult, LLMClient
from evalai.metrics import (
    retrieval_metrics,
    score_faithfulness,
    score_hallucination,
    score_key_facts,
    score_refusal,
    score_relevancy,
)
from evalai.metrics.judge import judge_answer
from evalai.rag.generator import generate
from evalai.rag.indexer import build_collection, index_documents
from evalai.rag.retriever import retrieve


class CachedClient:
    """Wraps an LLMClient and memoises responses in a JSONL file.

    Makes long benchmark runs resumable and lets reports be regenerated without
    re-calling the API. The key covers model, messages, temperature and max_tokens.
    """

    def __init__(self, inner: LLMClient, cache_path: str | Path) -> None:
        self.inner = inner
        self.provider = getattr(inner, "provider", "?")
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec["result"]

    @staticmethod
    def _key(model, messages, temperature, max_tokens) -> str:
        blob = json.dumps([model, messages, temperature, max_tokens], sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def chat(self, model, messages, *, temperature=0.0, max_tokens=None) -> ChatResult:
        key = self._key(model, messages, temperature, max_tokens)
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            return ChatResult(**hit)
        result = self.inner.chat(model, messages, temperature=temperature, max_tokens=max_tokens)
        record = asdict(result)
        with self._lock:
            self._cache[key] = record
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "result": record}) + "\n")
        return result

    def list_models(self) -> list[str]:
        return self.inner.list_models()


def build_index(docs, *, chunk_size: int, overlap: int, embedding_model: str, name: str = "bench"):
    collection = build_collection(None, f"{name}_{chunk_size}_{overlap}", embedding_model)
    stats = index_documents(collection, docs, chunk_size=chunk_size, overlap=overlap)
    return collection, stats


def retrieved_titles(retrieved: dict) -> list[str]:
    return [m.get("title", "") for m in retrieved.get("metadatas", [])]


def evaluate_retrieval(collection, items: list[GoldenItem], ks: list[int]) -> list[dict]:
    """Retrieval metrics at several cut-offs for every item that has reference documents.

    Document-level metrics (hit/MRR/recall/precision) treat a chunk as relevant when it comes
    from a reference article. ``context_recall`` is stricter: the share of the item's key facts
    that literally appear in the retrieved chunks.
    """
    rows = []
    kmax = max(ks)
    for item in items:
        if not item.reference_docs:
            continue
        retrieved = retrieve(collection, item.question, kmax)
        titles = retrieved_titles(retrieved)
        for k in ks:
            row = {"id": item.id, "k": k, **retrieval_metrics(titles, item.reference_docs, k)}
            if item.category == "answerable":
                # context recall: share of the expected key facts present in the top-k chunks
                context = " ".join(retrieved["documents"][:k])
                row["context_recall"] = score_key_facts(context, item.key_facts)["score"]
            rows.append(row)
    return rows


def _score_item(
    item: GoldenItem,
    retrieved: dict,
    result: ChatResult,
    judge: dict | None,
    k: int,
) -> dict:
    answer = result.text
    docs = retrieved.get("documents", [])
    refusal = score_refusal(answer, item.should_refuse)
    row = {
        "id": item.id,
        "category": item.category,
        "model": result.model,
        "question": item.question,
        "answer": answer,
        "latency_ms": result.latency_ms,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "faithfulness": score_faithfulness(answer, docs)["score"],
        "groundedness": score_hallucination(answer, docs)["score"],
        "relevancy": score_relevancy(item.question, answer)["score"],
        "key_fact_recall": score_key_facts(answer, item.key_facts)["score"],
        "refused": refusal["refused"],
        "refusal_correct": refusal["score"],
        **{
            f"retrieval_{key}": value
            for key, value in retrieval_metrics(
                retrieved_titles(retrieved), item.reference_docs, k
            ).items()
        },
    }
    if judge is not None:
        row.update(
            judge_score=judge["judge_score"],
            judge_grounded=judge["grounded"],
            judge_risk=judge["hallucination_risk"],
            judge_why=judge["why"],
            judge_parsed=judge["parsed"],
        )
    return row


def judge_rows(
    rows: list[dict],
    *,
    items: list[GoldenItem],
    retrieved_by_id: dict[str, dict],
    client: LLMClient,
    judge_model: str,
    prefix: str = "judge",
    on_progress: Callable[[str, int, int], None] | None = None,
) -> None:
    """Score answers with an LLM judge, in place. Runs sequentially to respect rate limits.

    A failed judge call is recorded in ``<prefix>_error`` instead of discarding the row.
    """
    by_id = {it.id: it for it in items}
    todo = [r for r in rows if not r.get("error")]
    for n, row in enumerate(todo, start=1):
        item = by_id[row["id"]]
        try:
            judge = judge_answer(
                item.question,
                retrieved_by_id[item.id],
                row["answer"],
                client=client,
                judge_model=judge_model,
            )
            row.update(
                {
                    f"{prefix}_score": judge["judge_score"],
                    f"{prefix}_grounded": judge["grounded"],
                    f"{prefix}_risk": judge["hallucination_risk"],
                    f"{prefix}_why": judge["why"],
                    f"{prefix}_parsed": judge["parsed"],
                }
            )
        except Exception as exc:
            row[f"{prefix}_score"] = None
            row[f"{prefix}_error"] = str(exc)
        if on_progress:
            on_progress(f"{prefix}:{judge_model}", n, len(todo))


def run_golden_benchmark(
    *,
    items: list[GoldenItem],
    collection,
    client: LLMClient,
    models: list[str],
    judge_model: str | None,
    top_k: int = 5,
    max_tokens: int = 1024,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> list[dict]:
    """Generate + score every (model, item) pair.

    Phase 1 generates answers, one thread per model (providers rate-limit per model, so
    this keeps each model's latency clean). Phase 2 runs the judge sequentially.
    """
    retrieved_by_id = {it.id: retrieve(collection, it.question, top_k) for it in items}

    def run_model(model: str) -> list[dict]:
        rows = []
        for n, item in enumerate(items, start=1):
            retrieved = retrieved_by_id[item.id]
            try:
                result = generate(
                    item.question, retrieved, client, model, temperature=0.0, max_tokens=max_tokens
                )
                rows.append(_score_item(item, retrieved, result, None, top_k))
            except Exception as exc:  # keep going; failures are reported in the summary
                rows.append(
                    {"id": item.id, "category": item.category, "model": model, "error": str(exc)}
                )
            if on_progress:
                on_progress(model, n, len(items))
        return rows

    with ThreadPoolExecutor(max_workers=max(1, len(models))) as pool:
        results = list(pool.map(run_model, models))
    rows = [row for model_rows in results for row in model_rows]
    if judge_model:
        judge_rows(
            rows,
            items=items,
            retrieved_by_id=retrieved_by_id,
            client=client,
            judge_model=judge_model,
            on_progress=on_progress,
        )
    return rows
