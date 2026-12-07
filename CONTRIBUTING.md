# Contributing

Thanks for your interest in EvalAI! Issues and pull requests are welcome.

## Development setup

```bash
git clone https://github.com/karthikkay07/EvalAI.git
cd EvalAI
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dashboard,bench,dev]"
```

## Before opening a PR

```bash
make format     # ruff format + autofix
make lint       # must pass
make test       # pytest, fully offline (LLM calls use a fake client)
make validate   # if you touched the golden dataset or corpus
```

## Adding things

* **A metric:** add a module under `src/evalai/metrics/` that returns `{"score": float, ...}`,
  export it from `metrics/__init__.py`, add unit tests with hand-checked inputs, and, if it is
  reference-free, add it to `metric_validation()` so its agreement with the judge is reported.
* **A provider:** implement the `LLMClient` protocol (`chat`, `list_models`) in `src/evalai/llm/`
  and register it in `get_client()`.
* **Golden questions:** append JSON lines to `benchmarks/datasets/golden_v1.jsonl` (or start a
  `golden_v2`). Every key fact must appear in a reference article; `make validate` enforces it.

## Commit style

Short imperative subject (`Add context-recall metric`), with a body explaining *why* when it
isn't obvious.
