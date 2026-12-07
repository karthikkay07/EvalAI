PY ?= python

.PHONY: install dev test lint format dashboard corpus validate bench-retrieval bench

install:
	$(PY) -m pip install -e ".[dashboard,bench]"

dev:
	$(PY) -m pip install -e ".[dashboard,bench,dev]"

test:
	$(PY) -m pytest

lint:
	ruff check src tests benchmarks
	ruff format --check src tests benchmarks

format:
	ruff format src tests benchmarks
	ruff check --fix src tests benchmarks

dashboard:
	streamlit run src/evalai/dashboard/app.py

corpus:
	$(PY) benchmarks/build_corpus.py

validate:
	$(PY) benchmarks/validate_dataset.py

bench-retrieval:
	$(PY) benchmarks/run_benchmark.py --retrieval-only

# Example: make bench MODELS=llama-3.1-8b-instant,llama-3.3-70b-versatile JUDGE=openai/gpt-oss-120b
bench:
	$(PY) benchmarks/run_benchmark.py --provider openai --models $(MODELS) --judge-model $(JUDGE)
