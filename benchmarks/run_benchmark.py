"""Reproducible benchmark: retrieval sweep + multi-model golden-set evaluation + report.

Examples:
    # retrieval-only (no LLM needed)
    python benchmarks/run_benchmark.py --retrieval-only

    # full run against Groq (needs GROQ_API_KEY)
    python benchmarks/run_benchmark.py --provider openai \
        --models llama-3.1-8b-instant,llama-3.3-70b-versatile \
        --judge-model openai/gpt-oss-120b

    # full run against a local Ollama server
    python benchmarks/run_benchmark.py --provider ollama --models llama3.2,qwen2.5:3b \
        --judge-model llama3.1:8b
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from evalai import __version__
from evalai.evaluation import report as rpt
from evalai.evaluation.dataset import load_corpus_snapshot, load_golden
from evalai.evaluation.golden import (
    CachedClient,
    build_index,
    evaluate_retrieval,
    judge_rows,
    run_golden_benchmark,
)
from evalai.llm import get_client
from evalai.rag.retriever import retrieve

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dataset", default=str(BENCH / "datasets" / "golden_v1.jsonl"))
    p.add_argument("--corpus", default=str(BENCH / "corpus" / "wikipedia_snapshot.jsonl.gz"))
    p.add_argument("--out", default=str(ROOT / "results" / "golden_v1"))
    p.add_argument("--provider", default="openai", choices=["openai", "ollama"])
    p.add_argument("--base-url", default="https://api.groq.com/openai/v1")
    p.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    p.add_argument("--models", default="", help="comma-separated model ids")
    p.add_argument("--judge-model", default="")
    p.add_argument("--second-judge", default="", help="re-judge a sample to measure agreement")
    p.add_argument("--second-judge-sample", type=int, default=40)
    p.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--overlap", type=int, default=150)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--sweep-chunks", default="400,800,1200")
    p.add_argument("--sweep-k", default="1,3,5,10")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--cache", default=str(ROOT / "data" / "cache" / "llm_cache.jsonl"))
    return p.parse_args(argv)


def run_retrieval_sweep(docs, items, args, out: Path) -> pd.DataFrame:
    ks = [int(k) for k in args.sweep_k.split(",")]
    rows = []
    for chunk in [int(c) for c in args.sweep_chunks.split(",")]:
        overlap = min(args.overlap, chunk // 4)
        col, stats = build_index(
            docs,
            chunk_size=chunk,
            overlap=overlap,
            embedding_model=args.embedding_model,
            name="sweep",
        )
        per_item = pd.DataFrame(evaluate_retrieval(col, items, ks))
        agg = per_item.groupby("k")[
            ["hit_at_k", "mrr", "recall_at_k", "precision_at_k", "context_recall"]
        ].mean()
        for k, r in agg.iterrows():
            rows.append(
                {
                    "chunk_size": chunk,
                    "overlap": overlap,
                    "chunks": stats["new_chunks_added"],
                    "k": k,
                    **r.to_dict(),
                }
            )
        print(f"retrieval sweep chunk={chunk}: {stats['new_chunks_added']} chunks indexed")
    sweep = pd.DataFrame(rows).astype({"chunk_size": int, "overlap": int, "chunks": int, "k": int})
    sweep.to_csv(out / "retrieval_sweep.csv", index=False)
    rpt.chart_retrieval(sweep, out / "retrieval_sweep.png")
    return sweep


def write_report(
    out: Path,
    meta: dict,
    sweep: pd.DataFrame,
    df: pd.DataFrame | None,
    board: pd.DataFrame | None,
    validation: dict | None,
) -> None:
    lines = [
        "# Benchmark report: golden_v1",
        "",
        f"_Generated {meta['generated_at']} by `benchmarks/run_benchmark.py` (evalai {__version__})._",
        "",
        "## Setup",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Corpus | {meta['corpus_docs']} pinned Wikipedia articles ({meta['corpus_chars']:,} chars) |",
        f"| Questions | {meta['n_items']} ({meta['composition']}) |",
        f"| Provider | {meta.get('provider', '–')} |",
        f"| Models | {', '.join(f'`{m}`' for m in meta.get('models', [])) or '–'} |",
        f"| Judge | `{meta.get('judge_model') or '–'}` (not a candidate, to avoid self-preference)"
        f"{'; second judge `' + meta['second_judge'] + '` on a sample' if meta.get('second_judge') else ''} |",
        f"| Embeddings | `{meta['embedding_model']}` (cosine, ChromaDB) |",
        f"| Chunking | {meta['chunk_size']} chars, {meta['overlap']} overlap → {meta['chunks']} chunks |",
        f"| Retrieval | top-{meta['top_k']} |",
        "| Decoding | temperature 0, max 1024 new tokens (judge: 800) |",
        "",
    ]
    if board is not None and len(board):
        lines += [
            "## Leaderboard",
            "",
            "Sorted by mean LLM-judge score (95% bootstrap CI). Key-fact recall, faithfulness and "
            "groundedness are computed on answerable questions; refusal accuracy on "
            "unanswerable + false-premise questions; false-refusal rate on answerable questions.",
            "",
            rpt.md_table(
                board.assign(
                    judge=board.apply(
                        lambda r: (
                            f"{r.judge_score:.3f} [{r.judge_ci_low:.2f}, {r.judge_ci_high:.2f}]"
                        ),
                        axis=1,
                    )
                    if "judge_score" in board
                    else "–",
                    latency=board.latency_p50_ms.map(lambda v: f"{v:,.0f}"),
                ),
                [
                    ("model", "Model"),
                    ("judge", "Judge score"),
                    ("key_fact_recall", "Key-fact recall"),
                    ("refusal_accuracy", "Refusal acc."),
                    ("false_refusal_rate", "False refusals"),
                    ("faithfulness", "Faithfulness"),
                    ("groundedness", "Groundedness"),
                    ("latency", "p50 latency (ms)"),
                    ("errors", "Errors"),
                ],
            ),
            "",
            "Latency is wall-clock time per answer as seen by the client. On a rate-limited "
            "free tier it can include time spent queued behind other requests, so compare it "
            "only within one run.",
            "",
            "![Leaderboard](leaderboard.png)",
            "",
        ]
        cat = rpt.per_category(df, "judge_score" if "judge_score" in df else "key_fact_recall")
        lines += [
            "### Judge score by question category",
            "",
            rpt.md_table(
                cat.reset_index(),
                [("model", "Model")] + [(c, c.replace("_", " ")) for c in cat.columns],
            ),
            "",
            "![By category](by_category.png)",
            "",
            "![Quality vs latency](quality_vs_latency.png)",
            "",
        ]
    lines += [
        "## Retrieval quality",
        "",
        "Document-level relevance: a retrieved chunk counts as relevant if it comes from one of "
        "the question's reference articles (answerable + false-premise questions). "
        "**Context recall** is stricter: the share of an answerable question's key facts that "
        "literally appear in the top-k chunks, which is an upper bound on what the generator "
        "can cite.",
        "",
        rpt.md_table(
            sweep,
            [
                ("chunk_size", "Chunk size"),
                ("chunks", "Chunks"),
                ("k", "k"),
                ("hit_at_k", "Hit@k"),
                ("mrr", "MRR"),
                ("recall_at_k", "Recall@k"),
                ("precision_at_k", "Precision@k"),
                ("context_recall", "Context recall"),
            ],
        ),
        "",
        "![Retrieval sweep](retrieval_sweep.png)",
        "",
    ]
    if validation:
        v = validation
        lines += [
            "## Do the metrics measure what they claim? (metric validation)",
            "",
            f"Run on {v['pairs']} non-refusal answers to answerable questions.",
            "",
            "| Check | Result |",
            "|---|---:|",
            f"| Faithfulness ranks answer-vs-own-context above answer-vs-unrelated-context "
            f"| {v['context_swap_pairwise_accuracy']:.1%} of pairs (mean drop "
            f"{v['context_swap_mean_drop']:.3f}) |",
            f"| Groundedness drops after injecting one fabricated sentence "
            f"| {v['fabrication_pairwise_accuracy']:.1%} of pairs (mean drop "
            f"{v['fabrication_mean_drop']:.3f}) |",
        ]
        for key in ["faithfulness", "groundedness", "relevancy", "key_fact_recall"]:
            val = v.get(f"spearman_{key}_vs_judge")
            if val is not None:
                lines.append(f"| Spearman ρ, {key.replace('_', ' ')} vs judge | {val:.3f} |")
        if v.get("judge_agreement_n"):
            lines += [
                f"| Inter-judge agreement, `{meta.get('judge_model')}` vs "
                f"`{meta.get('second_judge')}` on {v['judge_agreement_n']} sampled answers: "
                f"Spearman ρ | {v['judge_agreement_spearman']:.3f} |",
                f"| Inter-judge: same pass/fail verdict (score ≥ 0.5) | "
                f"{v['judge_agreement_pass_fail']:.1%} |",
                f"| Inter-judge: scores within 0.3 | {v['judge_agreement_within_0_3']:.1%} "
                f"(mean abs. diff {v['judge_agreement_mean_abs_diff']:.3f}) |",
            ]
        if v.get("judge_mean_when_correctly_refused") is not None:
            lines += [
                f"| Judge score when model correctly refused/corrected | "
                f"{rpt.fmt(v['judge_mean_when_correctly_refused'])} |",
                f"| Judge score when model answered an unanswerable/false-premise question | "
                f"{rpt.fmt(v['judge_mean_when_wrongly_answered'])} |",
            ]
        lines.append("")
    if df is not None and "judge_score" in df:
        worst = rpt.successful(df).nsmallest(6, "judge_score")
        lines += ["## Lowest-scoring answers (error analysis)", ""]
        for _, r in worst.iterrows():
            answer = " ".join(str(r.answer).split())
            answer = answer[:350] + ("…" if len(answer) > 350 else "")
            lines += [
                f"**{r.id}** · `{r.model}` · {r.category.replace('_', ' ')} · judge "
                f"{r.judge_score:.2f}",
                f"> **Q:** {r.question}",
                f"> **A:** {answer}",
                f"> **Judge:** {r.judge_why}",
                "",
            ]
    lines += [
        "## Files",
        "",
        "- `items.jsonl`: every (model, question) row with the answer and all metric values",
        "- `leaderboard.csv`, `retrieval_sweep.csv`, `summary.json`: aggregated numbers",
        "",
        "## Caveats",
        "",
        "- 50 questions is a small set; read the confidence intervals before ranking close models.",
        "- The judge is itself an LLM and may favour answers written in its own style.",
        "- Lexical metrics (faithfulness, groundedness, relevancy) are cheap proxies; see the "
        "metric-validation section for how well they track the judge.",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    docs = load_corpus_snapshot(args.corpus)
    items = load_golden(args.dataset)
    if args.limit:
        items = items[: args.limit]

    sweep = run_retrieval_sweep(docs, items, args, out)
    collection, stats = build_index(
        docs,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        embedding_model=args.embedding_model,
        name="main",
    )
    comp = pd.Series([i.category for i in items]).value_counts().to_dict()
    meta = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "evalai_version": __version__,
        "python": platform.python_version(),
        "corpus_docs": len(docs),
        "corpus_chars": sum(len(d.text) for d in docs),
        "n_items": len(items),
        "composition": ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in comp.items()),
        "embedding_model": args.embedding_model,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "chunks": stats["new_chunks_added"],
        "top_k": args.top_k,
    }

    df = board = validation = None
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not args.retrieval_only and models:
        base = get_client(args.provider, host=args.ollama_host, base_url=args.base_url)
        client = CachedClient(base, args.cache)
        meta.update(
            provider=args.provider if args.provider == "ollama" else args.base_url,
            models=models,
            judge_model=args.judge_model,
        )

        def progress(model, n, total):
            if n % 25 == 0 or n == total:
                print(f"  {model}: {n}/{total}", flush=True)

        rows = run_golden_benchmark(
            items=items,
            collection=collection,
            client=client,
            models=models,
            judge_model=args.judge_model or None,
            top_k=args.top_k,
            on_progress=progress,
        )
        if args.second_judge:
            import random

            ok_rows = [r for r in rows if not r.get("error")]
            sample = random.Random(11).sample(ok_rows, min(args.second_judge_sample, len(ok_rows)))
            retrieved_by_id = {it.id: retrieve(collection, it.question, args.top_k) for it in items}
            judge_rows(
                sample,
                items=items,
                retrieved_by_id=retrieved_by_id,
                client=client,
                judge_model=args.second_judge,
                prefix="judge2",
                on_progress=progress,
            )
            meta["second_judge"] = args.second_judge
        df = pd.DataFrame(rows)
        if "error" not in df:
            df["error"] = None
        with (out / "items.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        errors = df[df.error.notna()]
        if len(errors):
            print(f"WARNING: {len(errors)} failed rows, e.g. {errors.iloc[0].error[:200]}")
        board = rpt.leaderboard(df)
        board.to_csv(out / "leaderboard.csv", index=False)
        rpt.chart_leaderboard(board, out / "leaderboard.png")
        metric = "judge_score" if "judge_score" in df else "key_fact_recall"
        rpt.chart_categories(
            rpt.per_category(df, metric), out / "by_category.png", metric.replace("_", " ")
        )
        rpt.chart_latency_quality(board, out / "quality_vs_latency.png")
        contexts = {
            it.id: retrieve(collection, it.question, args.top_k)["documents"]
            for it in items
            if it.category == "answerable"
        }
        validation = rpt.metric_validation(df, contexts)

    summary = {
        "meta": meta,
        "leaderboard": board.to_dict(orient="records") if board is not None else None,
        "metric_validation": validation,
        "retrieval_sweep": sweep.to_dict(orient="records"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    write_report(out, meta, sweep, df, board, validation)
    print(f"report written to {out / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
