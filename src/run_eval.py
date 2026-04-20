from __future__ import annotations

import argparse
from pathlib import Path

from corpus.arxiv_loader import load_arxiv
from corpus.wikipedia_loader import load_wikipedia
from evals.runner import run_eval_suite
from rag.generator import generate_answer
from rag.indexer import build_collection, index_documents
from rag.retriever import retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one end-to-end eval cycle")
    parser.add_argument("--question", required=True)
    parser.add_argument("--arxiv-query", default="")
    parser.add_argument("--wiki-title", default="")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", default="llama3.2")
    parser.add_argument("--host", default="http://127.0.0.1:12434")
    parser.add_argument("--chroma-dir", default="data/chroma")
    parser.add_argument("--results-dir", default="data/results")
    parser.add_argument("--collection", default="eval_ai")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument(
        "--arxiv-delay-seconds",
        type=float,
        default=None,
        help="Seconds between ArXiv API requests (default: env ARXIV_DELAY_SECONDS or 3.0)",
    )
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    chroma_dir = str((base / args.chroma_dir).resolve())
    results_dir = str((base / args.results_dir).resolve())

    collection = build_collection(chroma_dir, args.collection, args.embedding_model)
    docs = load_arxiv(args.arxiv_query, delay_seconds=args.arxiv_delay_seconds) + load_wikipedia(
        args.wiki_title
    )
    if docs:
        stats = index_documents(collection, docs)
        print(
        "Ingestion stats:",
        f"prepared={stats['total_chunks_prepared']}, "
        f"added={stats['new_chunks_added']}, "
        f"skipped_existing={stats['already_present']}",
        )

    retrieved = retrieve(collection, args.question, args.top_k)
    answer = generate_answer(args.question, retrieved, args.model, args.host)
    result = run_eval_suite(args.question, answer, retrieved, results_dir, k=args.top_k)

    print("Answer:\n")
    print(answer)
    print("\nSaved:", result["saved_to"])

if __name__ == "__main__":
    main()
