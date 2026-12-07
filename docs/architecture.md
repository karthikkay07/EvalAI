# Architecture

```mermaid
flowchart LR
    subgraph Ingest
        W[Wikipedia loader] --> C[chunk_text<br/>fixed window + overlap]
        A[arXiv loader<br/>rate-limited] --> C
        C --> I[(ChromaDB<br/>MiniLM embeddings, cosine)]
    end
    subgraph Answer
        Q[Question] --> R[retrieve top-k]
        I --> R
        R --> P[Grounded prompt<br/>numbered passages + citation rules]
        P --> L{{LLM client}}
        L -->|Ollama| O[local models]
        L -->|OpenAI-compatible| G[Groq / OpenAI / vLLM]
    end
    subgraph Evaluate
        L --> M[Lexical metrics<br/>faithfulness, groundedness, relevancy]
        L --> K[Reference metrics<br/>key facts, refusal]
        L --> J[LLM judge]
        R --> RM[Retrieval metrics<br/>hit, MRR, context recall]
        M & K & J & RM --> REP[Report<br/>JSONL, CSV, charts, Markdown]
    end
```

## Package layout

| Module | Responsibility |
|---|---|
| `evalai.config` | `Settings` dataclass populated from env vars / `.env` |
| `evalai.corpus` | `CorpusDoc` plus Wikipedia and arXiv loaders (arXiv is throttled to avoid HTTP 429) |
| `evalai.rag.indexer` | whitespace-normalised chunking; deterministic chunk IDs (`source:slug:idx:sha1`) make re-ingestion idempotent |
| `evalai.rag.retriever` | top-k query; returns empty results on an empty index instead of raising |
| `evalai.rag.generator` | system prompt (answer only from context, cite `[n]`, refuse or correct false premises) |
| `evalai.llm` | `LLMClient` protocol with `OllamaClient` and `OpenAICompatibleClient`; strips `<think>` blocks from reasoning models |
| `evalai.metrics` | deterministic metrics and the LLM judge |
| `evalai.evaluation.runner` | score one question and persist JSON (used by CLI and dashboard) |
| `evalai.evaluation.benchmark` | multi-model comparison on one question with weighted composite score (dashboard) |
| `evalai.evaluation.golden` | dataset benchmark: cached client, retrieval sweep, two-phase generate-then-judge |
| `evalai.evaluation.report` | aggregation, bootstrap CIs, metric validation, matplotlib charts |
| `evalai.dashboard.app` | Streamlit UI: ingest, ask + evaluate, model comparison |
| `evalai.cli` | `evalai ingest / ask / models / dashboard` |

## Design decisions

* **Provider-agnostic client.** Everything takes an `LLMClient`, so swapping Ollama for Groq (or a
  fake client in tests) is a constructor change. Tests run fully offline.
* **Response cache.** `CachedClient` makes benchmark runs resumable after rate-limit failures and
  makes report regeneration free.
* **Generate first, then judge.** Hosted providers rate-limit per model, so candidates run in
  parallel while the judge runs alone afterwards. Candidate latency is never inflated by
  waiting on the judge.
* **Failures are data.** A failed generation or judge call becomes an `error` / `judge_error`
  field and is counted in the report instead of aborting a long run.
