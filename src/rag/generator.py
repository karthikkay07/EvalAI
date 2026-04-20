from __future__ import annotations

import ollama


def build_prompt(question: str, retrieved: dict) -> str:
    blocks = []
    for i, (doc, meta) in enumerate(zip(retrieved["documents"], retrieved["metadatas"]), start=1):
        blocks.append(f"[{i}] {meta.get('source', '?')} | {meta.get('title', '')}\n{doc}")
    context = "\n\n".join(blocks) if blocks else "No context retrieved."
    return (
        "Answer the question using only the context. "
        "If missing context, say you do not have enough evidence. Cite sources like [1], [2].\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )


def generate_answer(question: str, retrieved: dict, model: str, host: str) -> str:
    prompt = build_prompt(question, retrieved)
    client = ollama.Client(host=host)
    resp = client.chat(model=model, messages=[{"role": "user", "content": prompt}])
    return resp["message"]["content"]
