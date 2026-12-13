"""Provider-agnostic chat interface used by the generator and the LLM judge."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models (e.g. Qwen3, DeepSeek-R1)."""
    return _THINK_RE.sub("", text or "").strip()


@dataclass
class ChatResult:
    text: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    raw: dict = field(default_factory=dict)


class LLMClient(Protocol):
    provider: str

    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ChatResult: ...

    def list_models(self) -> list[str]: ...
