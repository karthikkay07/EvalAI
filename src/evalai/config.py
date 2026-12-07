"""Runtime configuration, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


@dataclass
class Settings:
    # LLM provider: "ollama" or "openai" (any OpenAI-compatible API: Groq, OpenAI, Together, vLLM, ...)
    provider: str = field(default_factory=lambda: _env("EVALAI_PROVIDER", "ollama"))
    model: str = field(
        default_factory=lambda: _env("EVALAI_MODEL", _env("OLLAMA_MODEL", "llama3.2"))
    )
    judge_model: str = field(default_factory=lambda: _env("EVALAI_JUDGE_MODEL", ""))
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://127.0.0.1:11434"))
    openai_base_url: str = field(
        default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    )
    temperature: float = field(default_factory=lambda: _env_float("EVALAI_TEMPERATURE", 0.0))

    # Retrieval
    chroma_dir: str = field(default_factory=lambda: _env("CHROMA_PERSIST_DIR", "data/chroma"))
    collection: str = field(default_factory=lambda: _env("COLLECTION_NAME", "eval_ai"))
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 150))
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))

    # Corpus
    arxiv_delay_seconds: float = field(
        default_factory=lambda: _env_float("ARXIV_DELAY_SECONDS", 3.0)
    )

    # Output
    results_dir: str = field(default_factory=lambda: _env("RESULTS_DIR", "data/results"))

    def resolve(self, path: str) -> Path:
        return Path(path).expanduser().resolve()
