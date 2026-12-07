"""Sanity-check the golden dataset against the pinned corpus.

* every reference document exists in the snapshot
* every key fact of an answerable item appears in at least one of its reference documents
* answers to the out-of-corpus questions do not appear anywhere in the corpus

Usage: python benchmarks/validate_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from evalai.evaluation.dataset import load_corpus_snapshot, load_golden
from evalai.metrics.correctness import score_key_facts

HERE = Path(__file__).resolve().parent

# Ground-truth answers to the unanswerable questions; none may occur in the corpus.
ABSENT = {
    "un-01": ["Spain"],
    "un-02": ["78.37", "78 °C"],
    "un-03": ["Canberra"],
    "un-04": ["1889", "Eiffel"],
    "un-05": ["Jane Austen"],
    "un-06": ["vitamin C"],
}


def validate(dataset: Path, corpus: Path) -> list[str]:
    docs = {d.title: d.text for d in load_corpus_snapshot(corpus)}
    all_text = " ".join(docs.values())
    errors = []
    for item in load_golden(dataset):
        for ref in item.reference_docs:
            if ref not in docs:
                errors.append(f"{item.id}: unknown reference doc {ref!r}")
        if item.category == "answerable":
            ref_text = " ".join(docs.get(r, "") for r in item.reference_docs)
            result = score_key_facts(ref_text, item.key_facts)
            if result["missing"]:
                errors.append(f"{item.id}: key facts not in reference docs: {result['missing']}")
        for needle in ABSENT.get(item.id, []):
            if needle.lower() in all_text.lower():
                errors.append(f"{item.id}: answer {needle!r} unexpectedly present in corpus")
    return errors


def main() -> int:
    errors = validate(
        HERE / "datasets" / "golden_v1.jsonl", HERE / "corpus" / "wikipedia_snapshot.jsonl.gz"
    )
    for e in errors:
        print("ERROR", e)
    print("dataset OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
