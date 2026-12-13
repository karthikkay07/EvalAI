from __future__ import annotations

from evalai.llm.base import ChatResult, LLMClient

SYSTEM_PROMPT = (
    "You are a careful research assistant. Answer the question using ONLY the numbered "
    "context passages. Cite the passages you use like [1], [2]. If the context does not "
    "contain the answer, reply that you do not have enough evidence in the provided context. "
    "If the question contains a false premise, point out the error instead of accepting it."
)


def format_context(retrieved: dict) -> str:
    blocks = []
    for i, (doc, meta) in enumerate(
        zip(retrieved.get("documents", []), retrieved.get("metadatas", [])), start=1
    ):
        blocks.append(f"[{i}] {meta.get('source', '?')} | {meta.get('title', '')}\n{doc}")
    return "\n\n".join(blocks) if blocks else "No context retrieved."


def build_prompt(question: str, retrieved: dict) -> str:
    return f"Context:\n{format_context(retrieved)}\n\nQuestion: {question}"


def build_messages(question: str, retrieved: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, retrieved)},
    ]


def generate(
    question: str,
    retrieved: dict,
    client: LLMClient,
    model: str,
    *,
    temperature: float = 0.0,
    max_tokens: int | None = 1024,  # reasoning models spend part of this on hidden reasoning
) -> ChatResult:
    """Generate a grounded answer and return text plus latency/token usage."""
    return client.chat(
        model,
        build_messages(question, retrieved),
        temperature=temperature,
        max_tokens=max_tokens,
    )


def generate_answer(question: str, retrieved: dict, client: LLMClient, model: str, **kw) -> str:
    return generate(question, retrieved, client, model, **kw).text
