# Changelog

## 0.2.0 (2026-12-06)

### Added
- Installable `evalai` package (`src/` layout) with an `evalai` CLI: `ingest`, `ask`, `models`, `dashboard`.
- Provider layer: Ollama **and** any OpenAI-compatible API (Groq, OpenAI, Together, vLLM).
- Metrics: key-fact correctness, refusal detection, MRR / hit@k, context recall.
- Golden dataset `golden_v1` (50 questions: answerable, unanswerable, false-premise) over a pinned
  10-article Wikipedia snapshot, plus a validator that checks labels against the corpus.
- Benchmark harness with response caching, retrieval sweep, LLM judge, second-judge agreement,
  metric-validation experiments, bootstrap CIs, charts and a generated Markdown report.
- Published reference results in `results/golden_v1/`.
- Unit tests (offline, fake LLM client), GitHub Actions CI, ruff, Makefile, MIT license.

### Fixed
- Hallucination score returned 1.0 (perfect) for an empty answer.
- Lexical metrics counted punctuation and `[n]` citation markers as words.
- Retrieval precision de-duplicated chunks, under-counting relevant results.
- Retrieval crashed on an empty collection.
- `CorpusDoc` was defined twice (once per loader).
- Deprecated `datetime.utcnow()`; result files written in the same second overwrote each other.

### Changed
- Default chunking 1200/200 → 800/150, chosen from the retrieval sweep (higher context recall).
- Generator uses a system prompt that also asks the model to correct false premises.

## 0.1.0
- Initial Streamlit RAG workspace with Ollama, ChromaDB, and heuristic metrics.
