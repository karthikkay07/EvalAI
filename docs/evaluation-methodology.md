# Evaluation methodology

This document explains how EvalAI evaluates a RAG pipeline and why each piece exists.
The reference run lives in [`results/golden_v1/REPORT.md`](../results/golden_v1/REPORT.md).

## 1. Goals

A RAG system can fail in four distinct places, and each needs its own measurement:

| Failure | Example | Measured by |
|---|---|---|
| Retrieval misses the evidence | the right article never reaches the prompt | Hit@k, MRR, recall@k, **context recall** |
| Generator ignores or distorts the evidence | answer contradicts the passage | key-fact recall, LLM judge |
| Generator invents facts | names, dates, numbers not in the context | groundedness, faithfulness, judge `grounded` |
| Generator answers what it should refuse | out-of-scope or false-premise questions | refusal accuracy, false-refusal rate |

## 2. Fixed, reproducible inputs

* **Pinned corpus.** Ten Wikipedia articles about ML topics are fetched once by
  `benchmarks/build_corpus.py` and committed as `benchmarks/corpus/wikipedia_snapshot.jsonl.gz`.
  Live Wikipedia edits therefore never change results.
* **Golden dataset.** `benchmarks/datasets/golden_v1.jsonl` contains 50 labelled questions:

  | Category | n | What a good system does |
  |---|---:|---|
  | `answerable` | 34 | answers correctly from the context (32 single-article, 2 needing two articles) |
  | `unanswerable` | 8 | says the context does not contain the answer (6 off-topic, 2 in-domain but absent) |
  | `false_premise` | 8 | rejects the wrong premise (e.g. "Why did Hinton invent the Transformer in 2012?") |

  Each item has `reference_docs` (relevant article titles) and `key_facts`: short strings, each
  with optional synonyms, that a correct answer must contain.
* **Dataset validation.** `benchmarks/validate_dataset.py` (also run in CI) checks that every key
  fact literally occurs in its reference article, and that the true answers to the out-of-corpus
  questions (e.g. "Canberra") do **not** occur anywhere in the corpus. Labels are therefore
  consistent with the evidence the model is given.
* **Deterministic decoding.** Temperature 0, fixed prompts, and a response cache keyed on
  (model, messages, temperature, max_tokens). Re-running the report costs no API calls.

## 3. Retrieval evaluation (no LLM needed)

For chunk sizes {400, 800, 1200} and k ∈ {1, 3, 5, 10}:

* **Document-level:** a retrieved chunk is relevant if it comes from a reference article.
  We report Hit@k, MRR, recall@k and precision@k.
* **Context recall:** the share of an answerable question's key facts that literally appear in
  the top-k chunks. This is stricter, because being in the right article is not the same as
  retrieving the paragraph with the answer. It is also the ceiling for key-fact recall.

The sweep picks the default configuration (800-char chunks, 150 overlap, k = 5).

## 4. Generation evaluation

Every candidate model answers every question from the **same** retrieved context, so
differences come from the generator, not retrieval. Each answer is scored on:

| Metric | Type | Definition |
|---|---|---|
| `key_fact_recall` | reference-based | share of the item's key facts present in the answer (whole-word, synonyms allowed) |
| `refused` / refusal accuracy | rule-based | regex detector for "not enough evidence" and premise corrections; correct when it fires on unanswerable/false-premise items and not on answerable ones |
| `faithfulness` | reference-free, lexical | share of the answer's content words (stop-words and `[n]` citations removed) found in the context |
| `groundedness` | reference-free, lexical | 1 − (long tokens ≥ 6 chars absent from the context ÷ content tokens); targets invented names and terms |
| `relevancy` | reference-free, lexical | share of the question's content words addressed by the answer |
| `judge_score` | LLM-as-a-judge | 0–1 from a rubric (1.0 = correct and fully supported, *or* a correct refusal) |

Aggregation: means per model, per category, with a **95% bootstrap confidence interval** for the
judge score (2,000 resamples). Latency p50/p95 and token usage are reported alongside quality.

### Judge design

* The judge (`openai/gpt-oss-120b`) is **not one of the candidates**, which avoids
  self-preference bias.
* Rubric anchors (1.0 / 0.7 / 0.4 / 0.0) and strict-JSON output; unparseable output defaults to 0
  and is counted.
* Judging runs after all generation, sequentially, so the judge's rate limit cannot distort
  candidate latency.

## 5. Validating the metrics themselves

Cheap lexical metrics are only useful if they track real quality. The benchmark therefore tests
them:

1. **Context-swap test:** each answer is scored against its own context and against an unrelated
   question's context. A faithfulness metric that works must prefer the true context.
2. **Fabrication-injection test:** one invented sentence (fake person, institute, year) is appended
   to each answer. Groundedness must drop.
3. **Agreement with the judge:** Spearman ρ between each lexical metric and the judge score.
4. **Inter-judge agreement:** a second judge (`openai/gpt-oss-20b`) re-scores a random sample of
   40 answers. We report rank correlation, pass/fail agreement and mean absolute difference.
   This shows how much a single judge's number can be trusted. (The second judge is also a
   candidate, so this sample is used only to measure agreement, never for ranking.)
5. **Unit tests:** every metric has tests for known inputs, including a regression test for the
   original bug where an empty answer scored a perfect 1.0 on hallucination.

## 6. Known limitations

* 50 questions give wide confidence intervals; close models should not be ranked on this alone.
* The refusal detector is a regex: high precision on the phrasings it knows, but it can miss
  unusual refusals. Compare it with the judge's scores on the same items.
* Lexical metrics reward copying the context's wording, so a correct paraphrase can score lower.
* One false-premise item (`fp-03`, "Why did Google introduce LSTM in 2015?") turned out to be
  ambiguous: the context says Google *deployed* LSTM in 2015, and the judge accepted an answer
  that went along with the premise. It is kept as-is so results stay comparable, and it is
  flagged here instead.
* Latency in the reference run was measured on Groq's free tier, so it includes queueing.
  Compare models within a run, not against other providers.
* The corpus has 10 clearly separated topics, so document-level retrieval is easy. Context
  recall is the more informative retrieval number.
