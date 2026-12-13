from __future__ import annotations

from time import perf_counter

from evalai.llm.base import ChatResult, strip_reasoning


class OllamaClient:
    """Chat client for a local Ollama server."""

    provider = "ollama"

    def __init__(self, host: str = "http://127.0.0.1:11434") -> None:
        import ollama  # imported lazily so the package works without Ollama installed

        self.host = host
        self._client = ollama.Client(host=host)

    def chat(self, model, messages, *, temperature=0.0, max_tokens=None) -> ChatResult:
        options: dict = {"temperature": temperature}
        if max_tokens:
            options["num_predict"] = max_tokens
        started = perf_counter()
        resp = self._client.chat(model=model, messages=messages, options=options)
        latency = (perf_counter() - started) * 1000
        return ChatResult(
            text=strip_reasoning(resp["message"]["content"]),
            model=model,
            latency_ms=round(latency, 1),
            prompt_tokens=resp.get("prompt_eval_count"),
            completion_tokens=resp.get("eval_count"),
            finish_reason=resp.get("done_reason"),
        )

    def list_models(self) -> list[str]:
        payload = self._client.list()
        models = payload.get("models", []) if isinstance(payload, dict) else payload.models
        names = []
        for m in models:
            name = m.get("model") or m.get("name") if isinstance(m, dict) else m.model
            if name:
                names.append(str(name))
        return sorted(dict.fromkeys(names))
