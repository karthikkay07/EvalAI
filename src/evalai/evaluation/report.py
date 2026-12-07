"""Aggregate benchmark rows into tables, charts and a Markdown report."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from evalai.metrics import score_faithfulness, score_hallucination

FABRICATED_SENTENCE = (
    " It was first proposed by Dr. Helmut Vranken at the Zurich Quantum Institute in 1971, "
    "running on a cryogenic lattice processor called Halcyon-7."
)


def bootstrap_ci(values, n: int = 2000, seed: int = 7) -> tuple[float, float]:
    vals = [float(v) for v in values if v is not None and not pd.isna(v)]
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def successful(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose generation succeeded, with ``refused`` as a real boolean."""
    ok = df[df["error"].isna()] if "error" in df else df
    ok = ok.copy()
    if "refused" in ok:
        ok["refused"] = ok["refused"].astype(bool)
    return ok


def leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    """One row per model with the headline metrics."""
    ok = successful(df)
    out = []
    for model, g in ok.groupby("model"):
        ans = g[g.category == "answerable"]
        neg = g[g.category != "answerable"]
        row = {
            "model": model,
            "n": len(g),
            "errors": int(df[(df.model == model)].get("error", pd.Series(dtype=str)).notna().sum()),
            "key_fact_recall": ans.key_fact_recall.mean(),
            "refusal_accuracy": neg.refused.mean() if len(neg) else float("nan"),
            "false_refusal_rate": ans.refused.mean() if len(ans) else float("nan"),
            "faithfulness": ans.faithfulness.mean(),
            "groundedness": ans.groundedness.mean(),
            "relevancy": ans.relevancy.mean(),
            "latency_p50_ms": g.latency_ms.median(),
            "latency_p95_ms": g.latency_ms.quantile(0.95),
            "avg_completion_tokens": g.completion_tokens.mean(),
        }
        if "judge_score" in g:
            lo, hi = bootstrap_ci(g.judge_score)
            row.update(
                judge_score=g.judge_score.mean(),
                judge_ci_low=lo,
                judge_ci_high=hi,
                judge_missing=int(g.judge_score.isna().sum()),
            )
        out.append(row)
    board = pd.DataFrame(out)
    sort_key = "judge_score" if "judge_score" in board else "key_fact_recall"
    return board.sort_values(sort_key, ascending=False).reset_index(drop=True)


def per_category(df: pd.DataFrame, metric: str = "judge_score") -> pd.DataFrame:
    ok = successful(df)
    return ok.pivot_table(index="model", columns="category", values=metric, aggfunc="mean")


def metric_validation(df: pd.DataFrame, contexts: dict[str, list[str]], seed: int = 7) -> dict:
    """Check that the cheap lexical metrics respond to the failure modes they claim to detect.

    * context swap: score each answer against an unrelated item's context -> faithfulness should drop
    * fabrication: append an invented sentence -> groundedness should drop
    * agreement: Spearman correlation of each lexical metric with the LLM judge score
    """
    ok = successful(df)
    ok = ok[(ok.category == "answerable") & ~ok.refused]
    rng = random.Random(seed)
    ids = sorted(contexts)
    swap_wins = fab_wins = total = 0
    swap_drop, fab_drop = [], []
    for _, row in ok.iterrows():
        own = contexts[row.id]
        other_id = rng.choice([i for i in ids if i != row.id and contexts[i] != own])
        f_own = score_faithfulness(row.answer, own)["score"]
        f_swap = score_faithfulness(row.answer, contexts[other_id])["score"]
        g_own = score_hallucination(row.answer, own)["score"]
        g_fab = score_hallucination(row.answer + FABRICATED_SENTENCE, own)["score"]
        swap_wins += f_own > f_swap
        fab_wins += g_own > g_fab
        swap_drop.append(f_own - f_swap)
        fab_drop.append(g_own - g_fab)
        total += 1
    result = {
        "pairs": total,
        "context_swap_pairwise_accuracy": swap_wins / total if total else float("nan"),
        "context_swap_mean_drop": sum(swap_drop) / total if total else float("nan"),
        "fabrication_pairwise_accuracy": fab_wins / total if total else float("nan"),
        "fabrication_mean_drop": sum(fab_drop) / total if total else float("nan"),
    }
    if "judge_score" in df:
        scored = successful(df)
        scored = scored[scored.judge_score.notna()]
        for metric in ["faithfulness", "groundedness", "relevancy", "key_fact_recall"]:
            sub = scored[[metric, "judge_score"]].dropna()
            result[f"spearman_{metric}_vs_judge"] = (
                sub[metric].corr(sub.judge_score, method="spearman") if len(sub) > 2 else None
            )
        ref = scored[["refused", "judge_score", "category"]]
        # Judge agreement on refusals: a correct refusal should get a high judge score.
        neg = ref[ref.category != "answerable"]
        result["judge_mean_when_correctly_refused"] = neg[neg.refused].judge_score.mean()
        result["judge_mean_when_wrongly_answered"] = neg[~neg.refused].judge_score.mean()
    if "judge2_score" in df:
        pair = successful(df)[["judge_score", "judge2_score"]].dropna().astype(float)
        if len(pair) > 2:
            diff = (pair.judge_score - pair.judge2_score).abs()
            result.update(
                judge_agreement_n=len(pair),
                judge_agreement_spearman=pair.judge_score.corr(pair.judge2_score, "spearman"),
                judge_agreement_mean_abs_diff=diff.mean(),
                judge_agreement_within_0_3=(diff <= 0.3).mean(),
                judge_agreement_pass_fail=(
                    (pair.judge_score >= 0.5) == (pair.judge2_score >= 0.5)
                ).mean(),
            )
    return result


# ----------------------------------------------------------------------------- charts


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )
    return plt


PALETTE = ["#3b6fd8", "#e0803a", "#3aa07a", "#c2455a", "#8a63c9", "#7a7a7a"]


def model_colors(models) -> dict[str, str]:
    """Stable model -> colour mapping so a model has the same colour in every chart."""
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(sorted(set(models)))}


def chart_leaderboard(board: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    metrics = [
        ("judge_score", "LLM judge"),
        ("key_fact_recall", "Key-fact recall"),
        ("refusal_accuracy", "Refusal accuracy"),
        ("faithfulness", "Faithfulness"),
    ]
    metrics = [(m, label) for m, label in metrics if m in board]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    width = 0.8 / len(board)
    colors = model_colors(board.model)
    for i, (_, row) in enumerate(board.iterrows()):
        xs = [j + i * width for j in range(len(metrics))]
        ax.bar(xs, [row[m] for m, _ in metrics], width, label=row.model, color=colors[row.model])
    ax.set_xticks([j + width * (len(board) - 1) / 2 for j in range(len(metrics))])
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (higher is better)")
    ax.set_title("Model leaderboard on golden_v1")
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=len(board),
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_categories(cat: pd.DataFrame, path: Path, metric_label: str) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    cols = list(cat.columns)
    width = 0.8 / len(cat)
    colors = model_colors(cat.index)
    for i, (model, row) in enumerate(cat.iterrows()):
        ax.bar(
            [j + i * width for j in range(len(cols))],
            row.values,
            width,
            label=model,
            color=colors[model],
        )
    ax.set_xticks([j + width * (len(cat) - 1) / 2 for j in range(len(cols))])
    ax.set_xticklabels([c.replace("_", " ") for c in cols])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric_label)
    ax.set_title(f"{metric_label} by question category")
    ax.legend(
        frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(cat)
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_latency_quality(board: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    y = "judge_score" if "judge_score" in board else "key_fact_recall"
    fig, ax = plt.subplots(figsize=(6.5, 4))
    colors = model_colors(board.model)
    for _, row in board.iterrows():
        ax.scatter(row.latency_p50_ms, row[y], s=90, color=colors[row.model], zorder=3)
        ax.annotate(
            row.model,
            (row.latency_p50_ms, row[y]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
        )
    ax.set_xlabel("median latency per answer (ms)")
    ax.set_ylabel(y.replace("_", " "))
    ax.set_title("Quality vs latency")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_retrieval(sweep: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    panels = [("mrr", "MRR @ k (document level)"), ("context_recall", "Context recall @ k")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for i, (chunk, g) in enumerate(sweep.groupby("chunk_size")):
        g = g.sort_values("k")
        for ax, (col, _) in zip(axes, panels):
            ax.plot(g.k, g[col], marker="o", label=f"chunk={chunk}", color=PALETTE[i % 6])
    for ax, (_, title) in zip(axes, panels):
        ax.set_title(title)
    for ax in axes:
        ax.set_xlabel("k (retrieved chunks)")
        ax.set_ylim(0, 1.05)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- markdown


def fmt(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def md_table(df: pd.DataFrame, columns: list[tuple[str, str]], digits: int = 3) -> str:
    head = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(columns))) + "|"
    lines = [head, sep]
    for row in df.to_dict("records"):  # records keep per-column dtypes (iterrows upcasts)
        lines.append("| " + " | ".join(fmt(row[c], digits) for c, _ in columns) + " |")
    return "\n".join(lines)
