from __future__ import annotations

import pytest

from evalai.llm.base import ChatResult


class FakeClient:
    """Deterministic stand-in for an LLM provider."""

    provider = "fake"

    def __init__(self, replies: dict[str, str] | None = None, default: str = "ok") -> None:
        self.replies = replies or {}
        self.default = default
        self.calls: list[tuple[str, list[dict]]] = []

    def chat(self, model, messages, *, temperature=0.0, max_tokens=None) -> ChatResult:
        self.calls.append((model, messages))
        text = self.replies.get(model, self.default)
        return ChatResult(
            text=text, model=model, latency_ms=1.0, prompt_tokens=10, completion_tokens=5
        )

    def list_models(self) -> list[str]:
        return sorted(self.replies)


@pytest.fixture
def fake_client():
    return FakeClient


@pytest.fixture
def retrieved():
    return {
        "documents": [
            "The Transformer architecture was introduced in the 2017 paper Attention Is All "
            "You Need. It relies on multi-head self-attention instead of recurrence.",
            "Long short-term memory networks were proposed by Hochreiter and Schmidhuber in "
            "1997 to address the vanishing gradient problem.",
        ],
        "metadatas": [
            {"source": "wikipedia", "title": "Transformer (deep learning)", "doc_id": "tr"},
            {"source": "wikipedia", "title": "Long short-term memory", "doc_id": "lstm"},
        ],
        "distances": [0.1, 0.4],
    }
