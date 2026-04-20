from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from corpus.arxiv_loader import load_arxiv
from corpus.wikipedia_loader import load_wikipedia
from rag.generator import generate_answer
from rag.indexer import build_collection, index_documents
from rag.retriever import retrieve
from evals.runner import run_eval_suite

st.set_page_config(page_title="LLM Eval Framework", layout="wide")
st.title("LLM Eval Framework")

base_dir = Path(__file__).resolve().parents[1]
default_data = base_dir / "data"
default_results = default_data / "results"

with st.sidebar:
    st.header("Settings")
    ollama_host = st.text_input("LLM Host", "http://127.0.0.1:12434")
    ollama_model = st.text_input("LLM Model", "llama3.2")
    chroma_dir = st.text_input("Chroma Persist Dir", str(default_data / "chroma"))
    collection_name = st.text_input("Collection Name", "eval_ai")
    embedding_model = st.text_input("Embedding Model", "all-MiniLM-L6-v2")
    _arxiv_delay_default = float(os.getenv("ARXIV_DELAY_SECONDS", "3.0"))
    arxiv_delay = st.number_input(
        "ArXiv delay (seconds between requests)",
        min_value=0.0,
        max_value=60.0,
        value=_arxiv_delay_default,
        step=0.5,
        help="ArXiv throttles aggressive clients. Increase if you see 429 errors.",
    )

collection = build_collection(chroma_dir, collection_name, embedding_model)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Ingest Corpus")
    arxiv_q = st.text_input("ArXiv Query")
    max_papers = st.number_input("Max ArXiv papers", min_value=1, max_value=20, value=5)
    wiki_title = st.text_input("Wikipedia Title")
    wiki_lang = st.text_input("Wikipedia Language", "en")
    if st.button("Index documents"):
        docs = []
        docs.extend(load_arxiv(arxiv_q, int(max_papers), delay_seconds=float(arxiv_delay)))
        docs.extend(load_wikipedia(wiki_title, wiki_lang))

        stats = index_documents(collection, docs)
        st.success(
            "Ingestion complete: "
            f"prepared={stats['total_chunks_prepared']}, "
            f"added={stats['new_chunks_added']}, "
            f"skipped_existing={stats['already_present']}"
        )
        st.caption("Duplicate chunks are skipped using deterministic chunk IDs.")

with col2:
    st.subheader("Ask + Evaluate")
    question = st.text_area("Question")
    top_k = st.slider("Top K", min_value=1, max_value=10, value=5)
    if st.button("Run"):
        retrieved = retrieve(collection, question, top_k)
        answer = generate_answer(question, retrieved, ollama_model, ollama_host)
        st.markdown("### Answer")
        st.write(answer)
        eval_result = run_eval_suite(
            question=question,
            answer=answer,
            retrieved=retrieved,
            output_dir=str(default_results),
            reference_ids=[],
            k=top_k,
        )
        st.markdown("### Eval Metrics")
        st.json(eval_result["metrics"])
        with st.expander("Retrieved Context"):
            for i, (doc, meta) in enumerate(zip(retrieved["documents"], retrieved["metadatas"]), start=1):
                st.markdown(f"**[{i}] {meta.get('source','?')} - {meta.get('title','')}**")
                st.write(doc[:700] + ("..." if len(doc) > 700 else ""))

st.markdown("---")
st.subheader("Latest saved eval")
files = sorted(default_results.glob("eval_*.json"), reverse=True)
if files:
    st.code(files[0].name)
    st.json(json.loads(files[0].read_text(encoding="utf-8")))
else:
    st.info("No eval result files yet.")
