from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from evalai.config import Settings
from evalai.corpus.arxiv import load_arxiv
from evalai.corpus.wikipedia import load_wikipedia
from evalai.evaluation.benchmark import DEFAULT_WEIGHTS, run_model_benchmark
from evalai.evaluation.runner import run_eval_suite
from evalai.llm import get_client
from evalai.metrics.judge import judge_answer
from evalai.rag.generator import generate
from evalai.rag.indexer import build_collection, index_documents
from evalai.rag.retriever import retrieve

SETTINGS = Settings()


def discover_available_models(client) -> tuple[list[str], str | None]:
    try:
        return client.list_models(), None
    except Exception as exc:  # network / auth errors are shown in the UI
        return [], str(exc)


def _ensure_selected_models_state(default_model: str) -> None:
    if "benchmark_selected_models" not in st.session_state:
        st.session_state.benchmark_selected_models = [default_model]


def sidebar_settings(default_data: Path) -> dict:
    with st.sidebar:
        st.header("Settings")
        page_mode = st.radio(
            "Section",
            ["RAG Workspace", "Model Eval Framework"],
            index=0,
        )
        providers = ["ollama", "openai"]
        provider = st.selectbox(
            "Provider",
            providers,
            index=providers.index(SETTINGS.provider) if SETTINGS.provider in providers else 0,
            help="'openai' = any OpenAI-compatible API (Groq, OpenAI, Together, vLLM...)",
        )
        if provider == "ollama":
            llm_host = st.text_input("Ollama host", SETTINGS.ollama_host)
        else:
            llm_host = st.text_input("Base URL", SETTINGS.openai_base_url)
        llm_model = st.text_input("LLM Model", SETTINGS.model)
        chroma_dir = st.text_input("Chroma Persist Dir", SETTINGS.chroma_dir)
        collection_name = st.text_input("Collection Name", SETTINGS.collection)
        embedding_model = st.text_input("Embedding Model", SETTINGS.embedding_model)
        _arxiv_delay_default = SETTINGS.arxiv_delay_seconds
        arxiv_delay = st.number_input(
            "ArXiv delay (seconds between requests)",
            min_value=0.0,
            max_value=60.0,
            value=_arxiv_delay_default,
            step=0.5,
            help="ArXiv throttles aggressive clients. Increase if you see 429 errors.",
        )
        return {
            "page_mode": page_mode,
            "provider": provider,
            "llm_host": llm_host,
            "llm_model": llm_model,
            "chroma_dir": chroma_dir,
            "collection_name": collection_name,
            "embedding_model": embedding_model,
            "arxiv_delay": float(arxiv_delay),
        }


def render_ingest_panel(collection, *, arxiv_delay: float) -> None:
    st.subheader("Ingest Corpus")
    arxiv_q = st.text_input("ArXiv Query")
    max_papers = st.number_input("Max ArXiv papers", min_value=1, max_value=20, value=5)
    wiki_title = st.text_input("Wikipedia Title")
    wiki_lang = st.text_input("Wikipedia Language", "en")
    if st.button("Index documents"):
        docs = []
        docs.extend(load_arxiv(arxiv_q, int(max_papers), delay_seconds=arxiv_delay))
        docs.extend(load_wikipedia(wiki_title, wiki_lang))
        stats = index_documents(collection, docs)
        st.success(
            "Ingestion complete: "
            f"prepared={stats['total_chunks_prepared']}, "
            f"added={stats['new_chunks_added']}, "
            f"skipped_existing={stats['already_present']}"
        )
        st.caption("Duplicate chunks are skipped using deterministic chunk IDs.")


def render_metric_cards(metrics: dict, latency_ms: float, judge: dict | None) -> None:
    cols = st.columns(5 if judge else 4)
    cols[0].metric(
        "Faithfulness",
        f"{metrics['faithfulness']['score']:.2f}",
        help="Share of the answer's content words found in the retrieved context",
    )
    cols[1].metric(
        "Groundedness",
        f"{metrics['hallucination']['score']:.2f}",
        help="1 - share of long tokens (names, terms) absent from the context",
    )
    cols[2].metric(
        "Relevancy",
        f"{metrics['relevancy']['score']:.2f}",
        help="Share of the question's content words the answer addresses",
    )
    cols[3].metric("Latency", f"{latency_ms / 1000:.1f} s")
    if judge:
        cols[4].metric(
            "LLM judge",
            f"{judge['judge_score']:.2f}",
            help=f"{judge['judge_model']} · rubric score 0-1",
        )
    if metrics.get("refused"):
        st.info("The model declined to answer or flagged a false premise.")
    if judge:
        verdict = "grounded" if judge["grounded"] else "not fully grounded"
        st.caption(
            f"**Judge ({verdict}, hallucination risk {judge['hallucination_risk']}):** "
            f"{judge['why']}"
        )


def render_rag_workspace(collection, cfg: dict, default_results: Path) -> None:
    col1, col2 = st.columns([2, 3])
    with col1:
        render_ingest_panel(collection, arxiv_delay=cfg["arxiv_delay"])
    with col2:
        st.subheader("Ask + Evaluate")
        question = st.text_area("Question")
        c_k, c_j = st.columns([1, 1])
        top_k = c_k.slider("Top K", min_value=1, max_value=10, value=5)
        judge_model = c_j.text_input(
            "Judge model (optional)",
            SETTINGS.judge_model,
            help="Leave empty to skip LLM-as-a-judge scoring",
        )
        if st.button("Run", type="primary"):
            retrieved = retrieve(collection, question, top_k)
            if not retrieved["documents"]:
                st.warning("No indexed passages found. Ingest some documents first.")
                return
            with st.spinner("Retrieving, answering and evaluating..."):
                result = generate(question, retrieved, cfg["client"], cfg["llm_model"])
                judge = (
                    judge_answer(
                        question,
                        retrieved,
                        result.text,
                        client=cfg["client"],
                        judge_model=judge_model.strip(),
                    )
                    if judge_model.strip()
                    else None
                )
            answer = result.text
            st.markdown("### Answer")
            if answer:
                st.markdown(answer)
            else:
                st.error(f"The model returned no text (finish reason: {result.finish_reason}).")
            eval_result = run_eval_suite(
                question=question,
                answer=answer,
                retrieved=retrieved,
                output_dir=str(default_results),
                reference_ids=[],
                k=top_k,
            )
            st.markdown("### Evaluation")
            render_metric_cards(eval_result["metrics"], result.latency_ms, judge)
            with st.expander("Raw metric JSON"):
                st.json(eval_result["metrics"])
            with st.expander("Retrieved Context"):
                for i, (doc, meta) in enumerate(
                    zip(retrieved["documents"], retrieved["metadatas"]), start=1
                ):
                    st.markdown(f"**[{i}] {meta.get('source', '?')} - {meta.get('title', '')}**")
                    st.write(doc[:700] + ("..." if len(doc) > 700 else ""))


def render_model_eval_framework(collection, cfg: dict, default_results: Path) -> None:
    st.subheader("Model Eval Framework")
    st.caption(
        "Run the same question against multiple models and rank responses by metrics + judge."
    )
    _ensure_selected_models_state(cfg["llm_model"])
    eval_question = st.text_area("Benchmark Question", key="benchmark_question")
    bench_top_k = st.slider("Benchmark Top K", min_value=1, max_value=10, value=5)

    c_discover, c_refresh = st.columns([4, 1])
    with c_discover:
        st.markdown("#### Available Models")
    with c_refresh:
        refresh = st.button("Refresh")

    models, discover_error = discover_available_models(cfg["client"])
    if refresh:
        models, discover_error = discover_available_models(cfg["client"])
    if discover_error:
        st.warning(f"Could not auto-discover models: {discover_error}")

    available_for_pick = models or st.session_state.benchmark_selected_models or [cfg["llm_model"]]
    picked = st.multiselect(
        "Select models to add",
        options=available_for_pick,
        default=[],
        key="benchmark_models_pick",
    )
    if st.button("Add selected models"):
        existing = list(st.session_state.benchmark_selected_models)
        for m in picked:
            if m not in existing:
                existing.append(m)
        st.session_state.benchmark_selected_models = existing

    manual_model = st.text_input("Add model manually")
    if st.button("Add manual model"):
        value = manual_model.strip()
        if value and value not in st.session_state.benchmark_selected_models:
            st.session_state.benchmark_selected_models.append(value)

    selected = st.session_state.benchmark_selected_models
    if selected:
        to_remove = st.selectbox("Remove selected model", options=[""] + selected)
        if st.button("Remove model") and to_remove:
            st.session_state.benchmark_selected_models = [m for m in selected if m != to_remove]
            selected = st.session_state.benchmark_selected_models

    st.markdown("**Selected models for benchmark**")
    if selected:
        st.code(", ".join(selected))
    else:
        st.info("No models selected yet.")

    judge_options = selected or available_for_pick
    judge_model = st.selectbox(
        "Judge Model",
        options=judge_options,
        index=0,
        help="Use a fixed judge model for fair comparisons across runs.",
    )

    st.markdown("#### Score Weights")
    c1, c2, c3, c4, c5 = st.columns(5)
    w_f = c1.number_input(
        "Faithful", min_value=0.0, value=DEFAULT_WEIGHTS["faithfulness"], step=0.05
    )
    w_h = c2.number_input(
        "Hallucination", min_value=0.0, value=DEFAULT_WEIGHTS["hallucination"], step=0.05
    )
    w_rel = c3.number_input(
        "Relevant", min_value=0.0, value=DEFAULT_WEIGHTS["relevancy"], step=0.05
    )
    w_ret = c4.number_input(
        "Retrieval", min_value=0.0, value=DEFAULT_WEIGHTS["retrieval"], step=0.05
    )
    w_j = c5.number_input("Judge", min_value=0.0, value=DEFAULT_WEIGHTS["judge_score"], step=0.05)
    weights = {
        "faithfulness": float(w_f),
        "hallucination": float(w_h),
        "relevancy": float(w_rel),
        "retrieval": float(w_ret),
        "judge_score": float(w_j),
    }

    if st.button("Run Model Benchmark"):
        model_names = list(st.session_state.benchmark_selected_models)
        if len(model_names) < 2:
            st.error("Please select at least two models for comparison.")
            return
        if not eval_question.strip():
            st.error("Benchmark question cannot be empty.")
            return

        with st.spinner("Running benchmark across models..."):
            benchmark = run_model_benchmark(
                collection=collection,
                question=eval_question,
                model_names=model_names,
                client=cfg["client"],
                judge_model=judge_model,
                k=bench_top_k,
                output_dir=str(default_results),
                weights=weights,
                reference_ids=[],
                per_model_timeout_s=120.0,
            )

        st.success(f"Benchmark saved to {benchmark['saved_to']}")
        ranked = benchmark["ranked_results"]
        if not ranked:
            st.warning("No benchmark results were produced.")
            return

        winner = ranked[0]
        st.info(f"Winner: {winner.get('model', '?')} (score={winner.get('total_score', 0.0):.4f})")

        for idx, row in enumerate(ranked, start=1):
            header = f"#{idx} {row.get('model', '?')} | score={row.get('total_score', 0.0):.4f}"
            with st.expander(header, expanded=(idx == 1)):
                if row.get("status") != "ok":
                    st.error(f"{row.get('status')}: {row.get('error', 'unknown error')}")
                    continue
                st.caption(f"Latency: {row.get('latency_ms', 'n/a')} ms")
                st.markdown("**Judge explanation**")
                st.write(row["metrics"]["judge"].get("why", ""))
                st.markdown("**Metric breakdown**")
                st.json(row["metrics"])
                st.markdown("**Answer**")
                st.write(row.get("answer", ""))


def render_latest_saved_results(default_results: Path) -> None:
    files = sorted(default_results.glob("*.json"), reverse=True)
    with st.expander(f"Saved results ({len(files)} files in {SETTINGS.results_dir})"):
        if files:
            st.code(files[0].name)
            st.json(json.loads(files[0].read_text(encoding="utf-8")), expanded=False)
        else:
            st.info("No saved result files yet.")


def main() -> None:
    st.set_page_config(page_title="EvalAI", layout="wide")
    st.title("EvalAI")
    st.caption(
        "Build a RAG pipeline, then measure retrieval, grounding, hallucination and refusals."
    )
    default_data = Path.cwd() / "data"
    default_results = Path(SETTINGS.results_dir)

    cfg = sidebar_settings(default_data)
    if cfg["provider"] == "ollama":
        cfg["client"] = get_client("ollama", host=cfg["llm_host"])
    else:
        cfg["client"] = get_client("openai", base_url=cfg["llm_host"])
    collection = build_collection(cfg["chroma_dir"], cfg["collection_name"], cfg["embedding_model"])

    if cfg["page_mode"] == "RAG Workspace":
        render_rag_workspace(collection, cfg, default_results)
    else:
        render_model_eval_framework(collection, cfg, default_results)

    render_latest_saved_results(default_results)


if __name__ == "__main__":
    main()
