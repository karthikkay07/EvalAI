from __future__ import annotations

import os
import random
import time
from time import perf_counter

from evalai.llm.base import ChatResult, strip_reasoning

# Well-known OpenAI-compatible endpoints and the env var that holds each one's key.
KNOWN_ENDPOINTS = {
    "api.groq.com": "GROQ_API_KEY",
    "api.openai.com": "OPENAI_API_KEY",
    "api.together.xyz": "TOGETHER_API_KEY",
    "openrouter.ai": "OPENROUTER_API_KEY",
}


def _resolve_api_key(base_url: str, api_key: str | None) -> str:
    if api_key:
        return api_key
    for host, env_name in KNOWN_ENDPOINTS.items():
        if host in base_url and os.getenv(env_name):
            return os.environ[env_name]
    # Local servers (vLLM, LM Studio, Docker Model Runner) usually accept any key.
    return os.getenv("OPENAI_API_KEY", "not-needed")


def _retry_delay(exc, attempt: int) -> float:
    """Honour the server's retry-after header when present, else exponential back-off."""
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    try:
        if header is not None:
            return min(float(header), 120.0) + random.uniform(0, 0.5)
    except ValueError:
        pass
    return min(2**attempt, 60) + random.uniform(0, 1)


class OpenAICompatibleClient:
    """Chat client for any OpenAI-compatible API (Groq, OpenAI, Together, vLLM, LM Studio...)."""

    provider = "openai"

    def __init__(
        self,
        base_url: str = "https://api.groq.com/openai/v1",
        api_key: str | None = None,
        max_retries: int = 8,
        timeout: float = 120.0,
    ) -> None:
        from openai import OpenAI

        self.base_url = base_url
        self._client = OpenAI(
            base_url=base_url,
            api_key=_resolve_api_key(base_url, api_key),
            max_retries=0,  # retries are handled in chat() so latency excludes back-off waits
            timeout=timeout,
        )
        self.max_retries = max_retries

    # Reasoning models (gpt-oss, Qwen3, ...) can spend the whole token budget on hidden
    # reasoning and return no text. Such calls are retried with a larger budget, up to this cap.
    MAX_TOKEN_CAP = 4096

    def chat(self, model, messages, *, temperature=0.0, max_tokens=None) -> ChatResult:
        kwargs: dict = {"model": model, "messages": messages, "temperature": temperature}
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        from openai import APIConnectionError, APIStatusError, RateLimitError

        for attempt in range(self.max_retries + 1):
            started = perf_counter()
            try:
                resp = self._client.chat.completions.create(**kwargs)
                break
            except (RateLimitError, APIConnectionError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                retryable = isinstance(exc, (RateLimitError, APIConnectionError)) or (
                    status is not None and status >= 500
                )
                if not retryable or attempt == self.max_retries:
                    raise
                time.sleep(_retry_delay(exc, attempt))
        # Only the successful attempt is timed, so rate-limit waits never count as latency.
        latency = (perf_counter() - started) * 1000
        usage = getattr(resp, "usage", None)
        choice = resp.choices[0]
        text = strip_reasoning(choice.message.content or "")
        if (
            not text
            and choice.finish_reason == "length"
            and max_tokens
            and max_tokens < self.MAX_TOKEN_CAP
        ):
            return self.chat(
                model,
                messages,
                temperature=temperature,
                max_tokens=min(max_tokens * 2, self.MAX_TOKEN_CAP),
            )
        return ChatResult(
            text=text,
            model=model,
            latency_ms=round(latency, 1),
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            finish_reason=choice.finish_reason,
        )

    def list_models(self) -> list[str]:
        return sorted(m.id for m in self._client.models.list().data)
