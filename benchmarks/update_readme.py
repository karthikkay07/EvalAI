"""Copy headline numbers from results/golden_v1/summary.json into README.md.

Usage: python benchmarks/update_readme.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "golden_v1"


def pct(v) -> str:
    return "–" if v is None or v != v else f"{v:.0%}"


def num(v, digits=2) -> str:
    return "–" if v is None or v != v else f"{v:.{digits}f}"


def render(summary: dict) -> str:
    meta = summary["meta"]
    board = summary.get("leaderboard") or []
    val = summary.get("metric_validation") or {}
    sweep = summary["retrieval_sweep"]
    best = next(
        r for r in sweep if r["chunk_size"] == meta["chunk_size"] and r["k"] == meta["top_k"]
    )
    lines = [
        f"Reference run on **{meta['n_items']} golden questions** ({meta['composition']}) "
        f"over a pinned {meta['corpus_docs']}-article Wikipedia corpus. Answers are judged by "
        f"`{meta.get('judge_model', '–')}`, which is not one of the candidates. "
        f"Full report: **[results/golden_v1/REPORT.md](results/golden_v1/REPORT.md)**.",
        "",
        "| Model | LLM judge (95% CI) | Key-fact recall | Refusal accuracy | False refusals "
        "| Groundedness |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in board:
        lines.append(
            f"| `{r['model']}` | **{num(r.get('judge_score'))}** "
            f"({num(r.get('judge_ci_low'))}–{num(r.get('judge_ci_high'))}) "
            f"| {pct(r.get('key_fact_recall'))} | {pct(r.get('refusal_accuracy'))} "
            f"| {pct(r.get('false_refusal_rate'))} | {num(r.get('groundedness'))} |"
        )
    lines += [
        "",
        '<p align="center"><img src="results/golden_v1/leaderboard.png" width="49%"> '
        '<img src="results/golden_v1/by_category.png" width="49%"></p>',
        "",
        "**Retrieval** (`all-MiniLM-L6-v2`, "
        f"{meta['chunk_size']}-char chunks, top-{meta['top_k']}): "
        f"Hit@{meta['top_k']} {pct(best['hit_at_k'])}, MRR {num(best['mrr'])}, "
        f"context recall {pct(best['context_recall'])} of expected key facts present in the "
        "retrieved chunks. The chunk size was picked from a sweep over 400/800/1200 chars.",
        "",
        "**Are the metrics trustworthy?** Each metric was checked against a known failure:",
        "",
        f"- Faithfulness preferred an answer's real context over an unrelated one in "
        f"{pct(val.get('context_swap_pairwise_accuracy'))} of pairs.",
        f"- Groundedness dropped after injecting one fabricated sentence in "
        f"{pct(val.get('fabrication_pairwise_accuracy'))} of answers.",
    ]
    if val.get("spearman_key_fact_recall_vs_judge") is not None:
        lines.append(
            "- Spearman correlation with the judge: key-fact recall "
            f"{num(val.get('spearman_key_fact_recall_vs_judge'))}, faithfulness "
            f"{num(val.get('spearman_faithfulness_vs_judge'))}, groundedness "
            f"{num(val.get('spearman_groundedness_vs_judge'))}, relevancy "
            f"{num(val.get('spearman_relevancy_vs_judge'))}."
        )
    if val.get("judge_agreement_n"):
        lines.append(
            f"- A second judge (`{meta.get('second_judge')}`) re-scored "
            f"{val['judge_agreement_n']} answers: same pass/fail verdict in "
            f"{pct(val['judge_agreement_pass_fail'])}, Spearman "
            f"{num(val['judge_agreement_spearman'])}."
        )
    return "\n".join(lines)


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text())
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    block = f"<!-- RESULTS:START -->\n{render(summary)}\n<!-- RESULTS:END -->"
    text = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", block, text, flags=re.S)
    readme.write_text(text, encoding="utf-8")
    print("README results section updated")


if __name__ == "__main__":
    main()
