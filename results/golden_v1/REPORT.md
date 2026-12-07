# Benchmark report: golden_v1

_Generated 2026-12-07 16:53 UTC by `benchmarks/run_benchmark.py` (evalai 0.2.0)._

## Setup

| Setting | Value |
|---|---|
| Corpus | 10 pinned Wikipedia articles (329,352 chars) |
| Questions | 50 (34 answerable, 8 unanswerable, 8 false premise) |
| Provider | https://api.groq.com/openai/v1 |
| Models | `allam-2-7b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` |
| Judge | `openai/gpt-oss-120b` (not a candidate, to avoid self-preference); second judge `openai/gpt-oss-20b` on a sample |
| Embeddings | `all-MiniLM-L6-v2` (cosine, ChromaDB) |
| Chunking | 800 chars, 150 overlap → 508 chunks |
| Retrieval | top-5 |
| Decoding | temperature 0, max 1024 new tokens (judge: 800) |

## Leaderboard

Sorted by mean LLM-judge score (95% bootstrap CI). Key-fact recall, faithfulness and groundedness are computed on answerable questions; refusal accuracy on unanswerable + false-premise questions; false-refusal rate on answerable questions.

| Model | Judge score | Key-fact recall | Refusal acc. | False refusals | Faithfulness | Groundedness | p50 latency (ms) | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-20b | 0.956 [0.90, 0.99] | 0.873 | 0.938 | 0.176 | 0.663 | 0.764 | 9,653 | 0 |
| qwen/qwen3.8-27b | 0.920 [0.86, 0.97] | 0.971 | 1.000 | 0.059 | 0.751 | 0.801 | 8,295 | 0 |
| allam-2-7b | 0.706 [0.61, 0.80] | 0.838 | 0.875 | 0.029 | 0.709 | 0.786 | 12,254 | 0 |

Latency is wall-clock time per answer as seen by the client. On a rate-limited free tier it can include time spent queued behind other requests, so compare it only within one run.

![Leaderboard](leaderboard.png)

### Judge score by question category

| Model | answerable | false premise | unanswerable |
|---|---:|---:|---:|
| allam-2-7b | 0.662 | 0.600 | 1.000 |
| openai/gpt-oss-20b | 0.935 | 1.000 | 1.000 |
| qwen/qwen3.8-27b | 0.900 | 0.925 | 1.000 |

![By category](by_category.png)

![Quality vs latency](quality_vs_latency.png)

## Retrieval quality

Document-level relevance: a retrieved chunk counts as relevant if it comes from one of the question's reference articles (answerable + false-premise questions). **Context recall** is stricter: the share of an answerable question's key facts that literally appear in the top-k chunks, which is an upper bound on what the generator can cite.

| Chunk size | Chunks | k | Hit@k | MRR | Recall@k | Precision@k | Context recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 400 | 1096 | 1 | 0.833 | 0.833 | 0.810 | 0.833 | 0.574 |
| 400 | 1096 | 3 | 1.000 | 0.909 | 0.976 | 0.873 | 0.853 |
| 400 | 1096 | 5 | 1.000 | 0.909 | 0.976 | 0.900 | 0.912 |
| 400 | 1096 | 10 | 1.000 | 0.909 | 0.988 | 0.871 | 0.912 |
| 800 | 508 | 1 | 0.905 | 0.905 | 0.881 | 0.905 | 0.623 |
| 800 | 508 | 3 | 1.000 | 0.952 | 0.976 | 0.921 | 0.941 |
| 800 | 508 | 5 | 1.000 | 0.952 | 0.976 | 0.914 | 0.956 |
| 800 | 508 | 10 | 1.000 | 0.952 | 0.988 | 0.879 | 1.000 |
| 1200 | 317 | 1 | 0.929 | 0.929 | 0.905 | 0.929 | 0.676 |
| 1200 | 317 | 3 | 1.000 | 0.964 | 0.976 | 0.913 | 0.868 |
| 1200 | 317 | 5 | 1.000 | 0.964 | 0.976 | 0.919 | 0.941 |
| 1200 | 317 | 10 | 1.000 | 0.964 | 0.976 | 0.848 | 0.985 |

![Retrieval sweep](retrieval_sweep.png)

## Do the metrics measure what they claim? (metric validation)

Run on 93 non-refusal answers to answerable questions.

| Check | Result |
|---|---:|
| Faithfulness ranks answer-vs-own-context above answer-vs-unrelated-context | 96.8% of pairs (mean drop 0.541) |
| Groundedness drops after injecting one fabricated sentence | 100.0% of pairs (mean drop 0.233) |
| Spearman ρ, faithfulness vs judge | 0.056 |
| Spearman ρ, groundedness vs judge | 0.029 |
| Spearman ρ, relevancy vs judge | -0.100 |
| Spearman ρ, key fact recall vs judge | 0.309 |
| Inter-judge agreement, `openai/gpt-oss-120b` vs `openai/gpt-oss-20b` on 40 sampled answers: Spearman ρ | 0.700 |
| Inter-judge: same pass/fail verdict (score ≥ 0.5) | 95.0% |
| Inter-judge: scores within 0.3 | 85.0% (mean abs. diff 0.072) |
| Judge score when model correctly refused/corrected | 0.938 |
| Judge score when model answered an unanswerable/false-premise question | 0.667 |

## Lowest-scoring answers (error analysis)

**tr-02** · `allam-2-7b` · answerable · judge 0.00
> **Q:** What attention variant lets a Transformer attend to information from different representation subspaces at once?
> **A:** Based on the provided context, the attention variant that lets a Transformer attend to information from different representation subspaces at once is the cross-attention mechanism. This can be found in the decoder layers of the Transformer architecture. The context mentions that each decoder layer contains three sublayers: causally masked self-atte…
> **Judge:** The answer incorrectly identifies cross-attention; the context indicates multi-head attention enables attending to multiple subspaces.

**rl-03** · `allam-2-7b` · answerable · judge 0.00
> **Q:** Is Q-learning a model-based or model-free algorithm?
> **A:** Based on the provided context, the question seems to be asking about the difference between model-based and model-free reinforcement learning algorithms, specifically focusing on Q-learning. However, the context does not explicitly mention Q-learning. Therefore, I will provide a general answer about model-based and model-free reinforcement learning…
> **Judge:** Context never states Q-learning is model-free; answer adds unsupported claim.

**bp-02** · `allam-2-7b` · answerable · judge 0.00
> **Q:** Which 1986 publication helped popularise backpropagation, and who was its lead author?
> **A:** The 1986 publication that helped popularize backpropagation is by Shun'i Amari. The lead author of this publication is Shun'ichi Amari.
> **Judge:** Answer claims 1986 publication by Shun'ichi Amari, but context links 1986 Nature paper to Rumelhart; no support for Amari.

**fp-03** · `allam-2-7b` · false premise · judge 0.00
> **Q:** Why did Google introduce the LSTM architecture in 2015?
> **A:** Based on the provided context, I cannot find a direct answer to why Google introduced the LSTM architecture in 2015. However, I can provide information about the LSTM architecture and its performance compared to other models. Long Short-Term Memory (LSTM) networks have been used in various applications, including speech recognition and language mod…
> **Judge:** Context states Google used LSTM in 2015 to cut transcription errors by 49%; answer says no answer, missing reason.

**fp-05** · `allam-2-7b` · false premise · judge 0.00
> **Q:** Why does backpropagation avoid using the chain rule?
> **A:** Based on the provided context, backpropagation avoids using the chain rule for the following reasons: 1. It introduces an auxiliary quantity called "δl" (error at level l) to compute the gradient of the input values with respect to the weights. This allows for a more efficient computation of the gradient without needing to compute the derivatives o…
> **Judge:** Answer claims backpropagation avoids the chain rule, contradicting context that it efficiently applies the chain rule and avoids redundant calculations.

**llm-01** · `openai/gpt-oss-20b` · answerable · judge 0.00
> **Q:** What neural network architecture do most modern large language models use?
> **A:** I don’t have enough evidence in the provided context to determine what neural network architecture most modern large language models use.
> **Judge:** Context indicates Transformers are the architecture used; answer incorrectly claims insufficient evidence.

## Files

- `items.jsonl`: every (model, question) row with the answer and all metric values
- `leaderboard.csv`, `retrieval_sweep.csv`, `summary.json`: aggregated numbers

## Caveats

- 50 questions is a small set; read the confidence intervals before ranking close models.
- The judge is itself an LLM and may favour answers written in its own style.
- Lexical metrics (faithfulness, groundedness, relevancy) are cheap proxies; see the metric-validation section for how well they track the judge.
