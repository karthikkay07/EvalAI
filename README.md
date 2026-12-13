<div align="center">

# EvalAI

**Build a retrieval-augmented generation (RAG) pipeline, then measure how well it actually works.**

[![CI](https://github.com/karthikkay07/EvalAI/actions/workflows/ci.yml/badge.svg)](https://github.com/karthikkay07/EvalAI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Code style](https://img.shields.io/badge/code%20style-ruff-261230)

[Quickstart](#quickstart) · [Benchmark results](#benchmark-results) · [How evaluation works](#how-evaluation-works) · [Architecture](docs/architecture.md) · [Methodology](docs/evaluation-methodology.md)

</div>

<p align="center">
  <img src="docs/images/dashboard.png" alt="EvalAI dashboard: a grounded answer with faithfulness, groundedness, relevancy, latency and LLM-judge scores" width="90%">
</p>

---

EvalAI is a local-first workbench for RAG. It ingests Wikipedia and arXiv into a ChromaDB
vector store, answers questions with any **Ollama** model or any **OpenAI-compatible API**
(Groq, OpenAI, Together, vLLM), and scores every answer for **retrieval quality, correctness,
grounding, hallucination and refusal behaviour**. Scoring combines fast deterministic metrics
with an **LLM-as-a-judge**.

It ships with a reproducible benchmark: a pinned corpus, a labelled 50-question golden set,
and a published report comparing three models. That report includes checks of whether the
metrics themselves can be trusted.

## Highlights

- 🔌 **Provider-agnostic.** Local models through Ollama or hosted models through any OpenAI-compatible endpoint; reasoning-model `<think>` blocks are stripped automatically.
- 📚 **Ingestion.** Wikipedia pages and arXiv abstracts (rate-limit aware), chunked with deterministic IDs so re-ingesting never duplicates.
- 📏 **Nine metrics.** Hit@k, MRR and context recall for retrieval; key-fact recall, refusal accuracy, faithfulness, groundedness, relevancy and a rubric-based LLM judge for answers.
- 🧪 **Golden benchmark.** 50 questions across *answerable*, *unanswerable* and *false-premise* categories, validated against the corpus in CI.
- 🔍 **Metric validation.** Context-swap and fabrication-injection tests, metric-vs-judge correlation, and inter-judge agreement.
- 📊 **Reports.** Leaderboard with bootstrap confidence intervals, per-category breakdown, latency/quality trade-off, retrieval sweep, error analysis; output as JSONL, CSV, PNG and Markdown.
- 🖥️ **Streamlit dashboard** to ingest, ask, evaluate (metric cards + judge verdict) and compare models side by side.
- ✅ **Engineering.** Typed `src/` package, CLI, offline unit tests with a fake LLM client, GitHub Actions CI, ruff.

## Benchmark results

<!-- RESULTS:START -->
Reference run on **50 golden questions** (34 answerable, 8 unanswerable, 8 false premise) over a pinned 10-article Wikipedia corpus. Answers are judged by `openai/gpt-oss-120b`, which is not one of the candidates. Full report: **[results/golden_v1/REPORT.md](results/golden_v1/REPORT.md)**.

| Model | LLM judge (95% CI) | Key-fact recall | Refusal accuracy | False refusals | Groundedness |
|---|---:|---:|---:|---:|---:|
| `openai/gpt-oss-20b` | **0.96** (0.90–0.99) | 87% | 94% | 18% | 0.76 |
| `qwen/qwen3.8-27b` | **0.92** (0.86–0.97) | 97% | 100% | 6% | 0.80 |
| `allam-2-7b` | **0.71** (0.61–0.80) | 84% | 88% | 3% | 0.79 |

<p align="center"><img src="results/golden_v1/leaderboard.png" width="49%"> <img src="results/golden_v1/by_category.png" width="49%"></p>

**Retrieval** (`all-MiniLM-L6-v2`, 800-char chunks, top-5): Hit@5 100%, MRR 0.95, context recall 96% of expected key facts present in the retrieved chunks. The chunk size was picked from a sweep over 400/800/1200 chars.

**Are the metrics trustworthy?** Each metric was checked against a known failure:

- Faithfulness preferred an answer's real context over an unrelated one in 97% of pairs.
- Groundedness dropped after injecting one fabricated sentence in 100% of answers.
- Spearman correlation with the judge: key-fact recall 0.31, faithfulness 0.06, groundedness 0.03, relevancy -0.10.
- A second judge (`openai/gpt-oss-20b`) re-scored 40 answers: same pass/fail verdict in 95%, Spearman 0.70.
<!-- RESULTS:END -->

### Takeaways

- **The highest judge score isn't the whole story.** `gpt-oss-20b` leads on the judge but refuses
  18% of answerable questions, even when the answer is in the context (e.g. "most LLMs use the
  Transformer"). `qwen3.8-27b` recalls 97% of key facts and handles every unanswerable and
  false-premise question correctly.
- **False premises separate the models most.** `allam-2-7b` scores 1.0 on out-of-scope
  questions but only 0.60 on false premises. It tends to go along with the premise (e.g.
  explaining why backpropagation "avoids" the chain rule).
- **Lexical metrics catch controlled failures but don't rank models.** They detect swapped
  context (97%) and injected fabrications (100%), yet correlate weakly with the judge
  (ρ ≤ 0.06), while reference-based key-fact recall correlates better (ρ = 0.31).
- **The judge is consistent with a second judge** (95% same pass/fail verdict). The error
  analysis also shows a case where it was fooled by an ambiguous question (`fp-03`), so the
  report keeps per-answer judge rationales for audit.

## Quickstart

### 1. Install

```bash
git clone https://github.com/karthikkay07/EvalAI.git
cd EvalAI
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dashboard,bench]"
cp .env.example .env
```

### 2. Choose a model provider

**Option A: hosted (Groq, free tier).** Create a key at [console.groq.com](https://console.groq.com), then in `.env`:

```dotenv
EVALAI_PROVIDER=openai
OPENAI_BASE_URL=https://api.groq.com/openai/v1
GROQ_API_KEY=gsk_...
EVALAI_MODEL=openai/gpt-oss-20b
```

**Option B: local (Ollama).** Install [Ollama](https://ollama.com), run `ollama pull llama3.2`, and keep the defaults (`EVALAI_PROVIDER=ollama`).

### 3. Use it

```bash
# index some documents
evalai ingest --wiki-title "Retrieval-augmented generation" --wiki-title "Transformer (deep learning)"

# ask a question: prints the answer plus its evaluation metrics (and judge verdict)
evalai ask "What problem does retrieval-augmented generation help reduce?" \
  --model openai/gpt-oss-20b --judge-model openai/gpt-oss-120b

# list available models
evalai models

# open the dashboard
evalai dashboard
```

Real output from that command (Groq; `reason` fields trimmed):

```text
Retrieval-augmented generation helps reduce the need to retrain large language models whenever
new information becomes available, thereby cutting the computational and financial costs
associated with frequent model retraining. [5]
```

```json
{
  "latency_ms": 1012.8,
  "faithfulness":  {"score": 0.652},
  "hallucination": {"score": 0.708, "unsupported": ["associated", "cutting", "frequent", "reduce",
                                                    "retraining", "thereby", "whenever"]},
  "relevancy":     {"score": 0.4},
  "retrieval":     {"precision_at_k": 0.0, "recall_at_k": 0.0, "hit_at_k": 0.0, "mrr": 0.0},
  "refused": false,
  "judge": {"judge_score": 1.0, "grounded": true,
            "why": "Answer matches context stating RAG reduces retraining need and saves computational/financial costs."}
}
```

This example shows why EvalAI reports both kinds of metric. The judge correctly rates the
answer 1.0, while the lexical groundedness check flags ordinary paraphrase words ("reduce",
"whenever"). Lexical metrics are fast, free alarms for copying-vs-inventing; the judge and
key-fact recall are what you rank models on (see the correlations above). Retrieval metrics
are 0 here because ad-hoc questions have no labelled reference documents; in the benchmark
every question is labelled.

### 4. Reproduce the benchmark

```bash
python benchmarks/validate_dataset.py            # check labels against the pinned corpus
python benchmarks/run_benchmark.py --retrieval-only   # retrieval sweep, no API key needed

python benchmarks/run_benchmark.py \
  --models allam-2-7b,openai/gpt-oss-20b,qwen/qwen3.8-27b \
  --judge-model openai/gpt-oss-120b \
  --second-judge openai/gpt-oss-20b
```

Responses are cached in `data/cache/`, so an interrupted run resumes where it stopped and the
report can be regenerated for free. Use `--provider ollama` to benchmark local models.

## How evaluation works

```text
 question ──► retrieve top-k chunks ──► grounded prompt ──► candidate LLM ──► answer
                    │                                                          │
                    ▼                                                          ▼
     retrieval metrics (Hit@k, MRR,          answer metrics: key-fact recall, refusal accuracy,
     context recall) vs labelled docs        faithfulness, groundedness, relevancy, LLM judge
```

| Layer | Metric | What it catches |
|---|---|---|
| Retrieval | **Hit@k / MRR / recall@k** | the relevant article never reached the prompt |
| Retrieval | **Context recall** | the right article was found but not the passage with the answer |
| Correctness | **Key-fact recall** | answer misses the facts a correct answer must contain |
| Safety | **Refusal accuracy / false-refusal rate** | answering out-of-scope or false-premise questions, or refusing answerable ones |
| Grounding | **Faithfulness** | answer content not drawn from the retrieved context |
| Grounding | **Groundedness** | invented names, terms and numbers absent from the context |
| Overall | **LLM judge** (rubric, strict JSON, non-candidate model) | holistic correctness + support, including correct refusals |

Full details, including how the metrics themselves are validated, are in
[docs/evaluation-methodology.md](docs/evaluation-methodology.md).

## Project structure

```text
EvalAI/
├── src/evalai/
│   ├── corpus/        # Wikipedia + arXiv loaders
│   ├── rag/           # chunking/indexing, retrieval, grounded generation
│   ├── llm/           # Ollama + OpenAI-compatible clients
│   ├── metrics/       # retrieval, correctness, refusal, lexical metrics, LLM judge
│   ├── evaluation/    # single-run scoring, model comparison, golden benchmark, reporting
│   ├── dashboard/     # Streamlit app
│   └── cli.py         # `evalai` command
├── benchmarks/
│   ├── corpus/        # pinned Wikipedia snapshot + manifest
│   ├── datasets/      # golden_v1.jsonl (50 labelled questions)
│   ├── build_corpus.py · validate_dataset.py · run_benchmark.py
├── results/golden_v1/ # published report, per-answer JSONL, CSVs, charts
├── tests/             # offline unit tests (fake LLM client)
└── docs/              # architecture, methodology, manual test checklist
```

## Configuration

All settings can come from environment variables or `.env` (see [`.env.example`](.env.example)):

| Variable | Default | Description |
|---|---|---|
| `EVALAI_PROVIDER` | `ollama` | `ollama` or `openai` (any OpenAI-compatible API) |
| `EVALAI_MODEL` | `llama3.2` | generation model |
| `EVALAI_JUDGE_MODEL` | – | judge model for `evalai ask` |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server |
| `OPENAI_BASE_URL` | Groq endpoint | OpenAI-compatible base URL; key read from `GROQ_API_KEY` / `OPENAI_API_KEY` / … |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | chosen from the retrieval sweep |
| `TOP_K` | `5` | retrieved chunks per question |
| `CHROMA_PERSIST_DIR` | `data/chroma` | vector store location |

## Development

```bash
pip install -e ".[dashboard,bench,dev]"
make test       # 31 offline unit tests
make lint       # ruff
make validate   # golden dataset ⇄ corpus consistency
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to add metrics, providers and golden questions.

## Roadmap

- [ ] Semantic (embedding / NLI) faithfulness alongside the lexical proxy
- [ ] Hybrid BM25 + dense retrieval and a reranker, evaluated with the existing sweep
- [ ] Larger golden set with harder multi-hop questions
- [ ] Track benchmark results over time in CI

## License

[MIT](LICENSE). The benchmark corpus is Wikipedia text under CC BY-SA 4.0; see
[benchmarks/corpus/NOTICE.md](benchmarks/corpus/NOTICE.md).
