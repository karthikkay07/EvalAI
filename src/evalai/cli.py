"""Command-line interface: ``evalai ingest | ask | models | dashboard``."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from evalai.config import Settings


def _add_common(p: argparse.ArgumentParser, s: Settings) -> None:
    p.add_argument("--provider", default=s.provider, choices=["ollama", "openai"])
    p.add_argument("--model", default=s.model)
    p.add_argument("--ollama-host", default=s.ollama_host)
    p.add_argument("--base-url", default=s.openai_base_url, help="OpenAI-compatible endpoint")
    p.add_argument("--chroma-dir", default=s.chroma_dir)
    p.add_argument("--collection", default=s.collection)
    p.add_argument("--embedding-model", default=s.embedding_model)
    p.add_argument("--chunk-size", type=int, default=s.chunk_size)
    p.add_argument("--chunk-overlap", type=int, default=s.chunk_overlap)


def _collection(args):
    from evalai.rag.indexer import build_collection

    Path(args.chroma_dir).mkdir(parents=True, exist_ok=True)
    return build_collection(args.chroma_dir, args.collection, args.embedding_model)


def cmd_ingest(args) -> int:
    from evalai.corpus.arxiv import load_arxiv
    from evalai.corpus.wikipedia import load_wikipedia
    from evalai.rag.indexer import index_documents

    docs = []
    for title in args.wiki_title:
        docs += load_wikipedia(title)
    if args.arxiv_query:
        docs += load_arxiv(args.arxiv_query, args.max_papers, delay_seconds=args.arxiv_delay)
    if not docs:
        print("nothing to ingest (pass --wiki-title and/or --arxiv-query)")
        return 1
    stats = index_documents(
        _collection(args), docs, chunk_size=args.chunk_size, overlap=args.chunk_overlap
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_ask(args) -> int:
    from evalai.evaluation.runner import run_eval_suite
    from evalai.llm import get_client
    from evalai.metrics.judge import judge_answer
    from evalai.rag.generator import generate
    from evalai.rag.retriever import retrieve

    collection = _collection(args)
    retrieved = retrieve(collection, args.question, args.top_k)
    if not retrieved["documents"]:
        print("No indexed passages found. Run `evalai ingest` first.")
        return 1
    client = get_client(args.provider, host=args.ollama_host, base_url=args.base_url)
    result = generate(args.question, retrieved, client, args.model)
    report = run_eval_suite(args.question, result.text, retrieved, args.results_dir, k=args.top_k)
    print(result.text, "\n")
    metrics = report["metrics"]
    if args.judge_model:
        judge = judge_answer(
            args.question, retrieved, result.text, client=client, judge_model=args.judge_model
        )
        metrics["judge"] = {k: judge[k] for k in ("judge_score", "grounded", "why")}
    print(json.dumps({"latency_ms": result.latency_ms, **metrics}, indent=2))
    print("\nsaved:", report["saved_to"])
    return 0


def cmd_models(args) -> int:
    from evalai.llm import get_client

    client = get_client(args.provider, host=args.ollama_host, base_url=args.base_url)
    for name in client.list_models():
        print(name)
    return 0


def cmd_dashboard(args) -> int:
    app = Path(__file__).with_name("dashboard") / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])


def build_parser() -> argparse.ArgumentParser:
    s = Settings()
    parser = argparse.ArgumentParser(prog="evalai", description="Build and evaluate RAG pipelines")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index Wikipedia pages / arXiv abstracts into ChromaDB")
    _add_common(p, s)
    p.add_argument("--wiki-title", action="append", default=[], help="repeatable")
    p.add_argument("--arxiv-query", default="")
    p.add_argument("--max-papers", type=int, default=5)
    p.add_argument("--arxiv-delay", type=float, default=s.arxiv_delay_seconds)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="retrieve, answer, and score one question")
    _add_common(p, s)
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=s.top_k)
    p.add_argument("--judge-model", default=s.judge_model)
    p.add_argument("--results-dir", default=s.results_dir)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("models", help="list models available from the provider")
    _add_common(p, s)
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("dashboard", help="launch the Streamlit dashboard")
    p.set_defaults(func=cmd_dashboard)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
