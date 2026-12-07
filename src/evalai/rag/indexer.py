from __future__ import annotations

import hashlib
import re

import chromadb
from chromadb.utils import embedding_functions


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    """Split text into fixed-size character windows with overlap (whitespace-normalised)."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def build_collection(
    persist_dir: str | None,
    collection_name: str,
    embedding_model: str = "all-MiniLM-L6-v2",
):
    """Open (or create) a Chroma collection. ``persist_dir=None`` gives an in-memory store."""
    client = (
        chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()
    )
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    return client.get_or_create_collection(
        name=collection_name, embedding_function=ef, metadata={"hnsw:space": "cosine"}
    )


def _slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-")[:120] or "unknown"


def make_chunk_id(source: str, doc_id: str, chunk_idx: int, chunk_text: str) -> str:
    base = f"{source}:{_slug(doc_id)}:{chunk_idx}"
    content_hash = hashlib.sha1(chunk_text.encode("utf-8")).hexdigest()[:8]
    return f"{base}:{content_hash}"


def index_documents(collection, docs: list, *, chunk_size: int = 1200, overlap: int = 200) -> dict:
    """Chunk and add documents. Chunk IDs are deterministic, so re-indexing is idempotent."""
    ids: list[str] = []
    texts: list[str] = []
    metas: list[dict] = []

    for doc in docs:
        for idx, part in enumerate(chunk_text(doc.text, chunk_size, overlap)):
            chunk_id = make_chunk_id(doc.source, doc.doc_id, idx, part)
            ids.append(chunk_id)
            texts.append(part)
            metas.append(
                {
                    "source": doc.source,
                    "title": doc.title,
                    "doc_id": doc.doc_id,
                    "chunk_idx": idx,
                    **{k: str(v) for k, v in doc.metadata.items() if v is not None},
                }
            )

    prepared = len(ids)
    if prepared == 0:
        return {
            "total_chunks_prepared": 0,
            "already_present": 0,
            "new_chunks_added": 0,
        }

    existing = collection.get(ids=ids, include=[])
    existing_ids = set(existing.get("ids", [])) if existing else set()

    new_ids: list[str] = []
    new_docs: list[str] = []
    new_metas: list[dict] = []
    for cid, txt, meta in zip(ids, texts, metas):
        if cid in existing_ids:
            continue
        new_ids.append(cid)
        new_docs.append(txt)
        new_metas.append(meta)

    batch = 256
    for i in range(0, len(new_ids), batch):
        collection.add(
            ids=new_ids[i : i + batch],
            documents=new_docs[i : i + batch],
            metadatas=new_metas[i : i + batch],
        )

    return {
        "total_chunks_prepared": prepared,
        "already_present": prepared - len(new_ids),
        "new_chunks_added": len(new_ids),
    }
