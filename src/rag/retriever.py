from __future__ import annotations


def retrieve(collection, query: str, k: int = 5) -> dict:
    result = collection.query(query_texts=[query], n_results=k)
    return {
        "documents": (result.get("documents") or [[]])[0],
        "metadatas": (result.get("metadatas") or [[]])[0],
        "distances": (result.get("distances") or [[]])[0],
    }
