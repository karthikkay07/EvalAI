"""Fetch the benchmark corpus from Wikipedia and pin it as a compressed snapshot.

Usage:
    python benchmarks/build_corpus.py

The snapshot is committed so every benchmark run uses identical text, even when
the live Wikipedia articles change. Article text is CC BY-SA 4.0 (see benchmarks/corpus/NOTICE.md).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from evalai.corpus.wikipedia import load_wikipedia
from evalai.evaluation.dataset import save_corpus_snapshot

HERE = Path(__file__).resolve().parent
TITLES = [
    "Transformer (deep learning)",
    "Retrieval-augmented generation",
    "Reinforcement learning",
    "Convolutional neural network",
    "Large language model",
    "Generative adversarial network",
    "Long short-term memory",
    "Backpropagation",
    "BERT (language model)",
    "Word2Vec",
]


def main() -> None:
    docs = []
    for title in TITLES:
        found = load_wikipedia(title)
        if not found:
            raise SystemExit(f"Wikipedia page not found: {title}")
        docs.extend(found)
        print(f"fetched {title!r}: {len(found[0].text):,} chars")
    out = HERE / "corpus" / "wikipedia_snapshot.jsonl.gz"
    save_corpus_snapshot(docs, out)
    manifest = {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "documents": [{"title": d.title, "url": d.doc_id, "chars": len(d.text)} for d in docs],
    }
    (HERE / "corpus" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out.relative_to(HERE.parent)} ({out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
