from __future__ import annotations


def retrieve(collection, query: str, k: int = 5) -> dict:
    """Return the top-k chunks as ``{"documents", "metadatas", "distances"}`` lists."""
    if collection.count() == 0:
        return {"documents": [], "metadatas": [], "distances": []}
    result = collection.query(query_texts=[query], n_results=min(k, collection.count()))
    return {
        "documents": (result.get("documents") or [[]])[0],
        "metadatas": (result.get("metadatas") or [[]])[0],
        "distances": (result.get("distances") or [[]])[0],
    }
