from pathlib import Path

from validate_dataset import validate

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def test_golden_dataset_is_consistent_with_corpus():
    errors = validate(
        BENCH / "datasets" / "golden_v1.jsonl", BENCH / "corpus" / "wikipedia_snapshot.jsonl.gz"
    )
    assert errors == []
