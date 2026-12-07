"""LLM provider layer. Use :func:`get_client` to build a client from settings."""

from __future__ import annotations

from evalai.llm.base import ChatResult, LLMClient, strip_reasoning


def get_client(provider: str, *, host: str | None = None, base_url: str | None = None) -> LLMClient:
    provider = (provider or "ollama").lower()
    if provider == "ollama":
        from evalai.llm.ollama_client import OllamaClient

        return OllamaClient(host or "http://127.0.0.1:11434")
    if provider in {"openai", "groq", "openai-compatible"}:
        from evalai.llm.openai_client import OpenAICompatibleClient

        return OpenAICompatibleClient(base_url or "https://api.groq.com/openai/v1")
    raise ValueError(f"Unknown provider {provider!r}; expected 'ollama' or 'openai'")


def client_from_settings(settings) -> LLMClient:
    return get_client(
        settings.provider, host=settings.ollama_host, base_url=settings.openai_base_url
    )


__all__ = ["ChatResult", "LLMClient", "client_from_settings", "get_client", "strip_reasoning"]
