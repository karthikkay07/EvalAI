import json

import pandas as pd
import pytest

from evalai.evaluation.dataset import GoldenItem, load_golden
from evalai.evaluation.golden import CachedClient, run_golden_benchmark
from evalai.evaluation.report import bootstrap_ci, leaderboard, metric_validation

JUDGE_OK = '{"judge_score": 1.0, "grounded": true, "hallucination_risk": "low", "why": "fine"}'


class StaticCollection:
    """Mimics the subset of the Chroma API that retrieve() uses."""

    def __init__(self, retrieved):
        self.r = retrieved

    def count(self):
        return len(self.r["documents"])

    def query(self, query_texts, n_results):
        return {k: [v[:n_results]] for k, v in self.r.items()}


def test_golden_item_validation():
    with pytest.raises(ValueError):
        GoldenItem(id="x", question="q", category="bogus")
    assert GoldenItem(id="x", question="q", category="unanswerable").should_refuse


def test_load_golden_rejects_duplicates(tmp_path):
    p = tmp_path / "g.jsonl"
    row = {"id": "a", "question": "q", "category": "answerable"}
    p.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        load_golden(p)


def test_shipped_golden_dataset_loads():
    items = load_golden("benchmarks/datasets/golden_v1.jsonl")
    assert len(items) == 50
    assert {i.category for i in items} == {"answerable", "unanswerable", "false_premise"}


def test_cached_client_avoids_repeat_calls(tmp_path, fake_client):
    inner = fake_client({"m": "hi"})
    cache = tmp_path / "c.jsonl"
    c1 = CachedClient(inner, cache)
    msgs = [{"role": "user", "content": "x"}]
    assert c1.chat("m", msgs).text == "hi"
    assert c1.chat("m", msgs).text == "hi"
    assert len(inner.calls) == 1
    c2 = CachedClient(fake_client({"m": "different"}), cache)  # reloads from disk
    assert c2.chat("m", msgs).text == "hi"


def test_run_golden_benchmark_end_to_end(fake_client, retrieved):
    items = [
        GoldenItem(
            id="a1",
            question="When was the Transformer introduced?",
            category="answerable",
            reference_docs=["Transformer (deep learning)"],
            key_facts=["2017"],
        ),
        GoldenItem(id="u1", question="Who won the 2010 World Cup?", category="unanswerable"),
    ]
    client = fake_client(
        {
            "good": "The Transformer was introduced in 2017 [1].",
            "judge": JUDGE_OK,
        }
    )
    rows = run_golden_benchmark(
        items=items,
        collection=StaticCollection(retrieved),
        client=client,
        models=["good"],
        judge_model="judge",
        top_k=2,
    )
    by_id = {r["id"]: r for r in rows}
    assert by_id["a1"]["key_fact_recall"] == 1.0
    assert by_id["a1"]["refusal_correct"] == 1.0
    assert by_id["a1"]["retrieval_hit_at_k"] == 1.0
    assert by_id["u1"]["refusal_correct"] == 0.0  # answered instead of refusing
    board = leaderboard(pd.DataFrame(rows).assign(error=None))
    assert board.loc[0, "model"] == "good"
    assert board.loc[0, "refusal_accuracy"] == 0.0


def test_errors_are_captured_not_raised(retrieved):
    class Boom:
        provider = "x"

        def chat(self, *a, **k):
            raise RuntimeError("rate limited")

    items = [GoldenItem(id="a", question="q", category="answerable")]
    rows = run_golden_benchmark(
        items=items,
        collection=StaticCollection(retrieved),
        client=Boom(),
        models=["m"],
        judge_model=None,
    )
    assert rows == [{"id": "a", "category": "answerable", "model": "m", "error": "rate limited"}]


def test_bootstrap_ci_brackets_mean():
    lo, hi = bootstrap_ci([0, 1] * 20)
    assert lo < 0.5 < hi


def test_metric_validation_detects_swaps():
    df = pd.DataFrame(
        [
            {
                "id": "a",
                "category": "answerable",
                "refused": False,
                "error": None,
                "answer": "The Transformer relies on multi-head self-attention.",
                "faithfulness": 1.0,
                "groundedness": 1.0,
                "relevancy": 1.0,
                "key_fact_recall": 1.0,
                "judge_score": 1.0,
            }
        ]
    )
    contexts = {
        "a": ["The Transformer relies on multi-head self-attention."],
        "b": ["Bananas are an edible fruit grown in tropical regions."],
    }
    v = metric_validation(df, contexts)
    assert v["context_swap_pairwise_accuracy"] == 1.0
    assert v["fabrication_pairwise_accuracy"] == 1.0
