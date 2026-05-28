"""
BME TVSZ – Web UI (Streamlit)

Streamlit alapú chat felület a lokális RAG pipeline-hoz.

Indítás:
    streamlit run app.py
"""

import os
import sys
import time
import warnings

def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "warning")
if _env_flag("RAG_OFFLINE_MODE"):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
warnings.filterwarnings("ignore", message=".*unauthenticated.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*HF_TOKEN.*", category=UserWarning)

import streamlit as st
import ollama
import chromadb

from local_rag import (
    CHUNKS_PATH,
    CHROMA_DB_PATH,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    LLM_MODEL,
    TOP_K,
    SYSTEM_PROMPT,
    clean_contradictory_fallback,
    ensure_ollama,
    retrieve,
    build_context,
)


class LocalEmbeddingFunction(chromadb.EmbeddingFunction):
    """ChromaDB-kompatibilis embedding függvény offline módban."""

    _MODEL_NAME: str = ""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        LocalEmbeddingFunction._MODEL_NAME = model_name
        self._model = SentenceTransformer(
            model_name,
            local_files_only=_env_flag("RAG_OFFLINE_MODE"),
        )

    @staticmethod
    def name() -> str:
        return "sentence_transformer"

    def __call__(self, input: list[str]) -> list[list[float]]:
        embeddings = self._model.encode(input, normalize_embeddings=True)
        return embeddings.tolist()


def init_collection() -> chromadb.Collection:
    """Inicializálja a ChromaDB kollekciót (cached)."""
    embedding_fn = LocalEmbeddingFunction(EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


@st.cache_resource(show_spinner="Vektoradatbázis betöltése...")
def get_collection() -> chromadb.Collection:
    """Cached collection getter."""
    return init_collection()


def generate_response_stream(query: str, context: str):
    """Streaming válasz generálás Ollama-val, végén metrikákkal."""
    user_message = f"Kontextus:\n{context}\n\nKérdés: {query}"

    stream = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        stream=True,
    )

    for chunk in stream:
        content = ""
        if "message" in chunk and "content" in chunk["message"]:
            content = chunk["message"]["content"]

        metrics = {}
        if chunk.get("done"):
            metrics = {
                "eval_count": chunk.get("eval_count", 0),
                "eval_duration": chunk.get("eval_duration", 0),
                "prompt_eval_count": chunk.get("prompt_eval_count", 0),
                "total_duration": chunk.get("total_duration", 0),
            }

        if content or metrics:
            yield content, metrics


def format_performance_markdown(metrics: dict, elapsed_seconds: float) -> str:
    """Generálási teljesítmény rövid megjelenítése."""
    parts = [f"Válaszidő: {elapsed_seconds:.1f} mp"]

    eval_count = metrics.get("eval_count", 0)
    eval_duration = metrics.get("eval_duration", 0)
    if eval_count and eval_duration:
        eval_seconds = eval_duration / 1_000_000_000
        if eval_seconds > 0:
            parts.append(f"Generálás: {eval_count / eval_seconds:.2f} tok/sec")
            parts.append(f"Tokenek: {eval_count}")

    prompt_eval_count = metrics.get("prompt_eval_count", 0)
    if prompt_eval_count:
        parts.append(f"Prompt tokenek: {prompt_eval_count}")

    return " · ".join(parts)


def format_sources_markdown(hits: list[dict]) -> str:
    """Források formázása markdown-ban."""
    if not hits:
        return ""

    grouped_sources: dict[str, dict] = {}
    for rank, hit in enumerate(hits, start=1):
        source = hit["section_id"] if hit["section_id"] else hit["chapter_id"]
        if source not in grouped_sources:
            grouped_sources[source] = {
                "first_rank": rank,
                "best_distance": hit.get("distance"),
                "chunk_indexes": set(),
            }
        else:
            current_best = grouped_sources[source]["best_distance"]
            distance = hit.get("distance")
            if distance is not None and (current_best is None or distance < current_best):
                grouped_sources[source]["best_distance"] = distance

        chunk_index = hit.get("chunk_index")
        if chunk_index is not None:
            grouped_sources[source]["chunk_indexes"].add(int(chunk_index) + 1)

    lines = [
        "**Felhasznált források (retrieval sorrendben):**",
        "",
        "_Kisebb cosine távolság = szorosabb szemantikus egyezés._",
        "",
    ]
    sorted_sources = sorted(
        grouped_sources.items(),
        key=lambda item: item[1]["first_rank"],
    )
    for i, (source, source_data) in enumerate(sorted_sources, start=1):
        best_distance = source_data["best_distance"]
        distance_text = (
            f"{best_distance:.4f}"
            if isinstance(best_distance, int | float)
            else "n/a"
        )
        chunk_indexes = sorted(source_data["chunk_indexes"])
        chunk_text = (
            f", részlet: {chunk_indexes[0]}"
            if len(chunk_indexes) == 1
            else f", részletek: {', '.join(str(idx) for idx in chunk_indexes)}"
        )
        lines.append(
            f"{i}. **{source}** "
            f"(találat #{source_data['first_rank']}, cosine távolság: {distance_text}{chunk_text})"
        )

    return "\n".join(lines)


def main():
    st.set_page_config(
        page_title="BME TVSZ Asszisztens",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
        .stChatMessage {
            padding: 1rem;
        }
        .source-box {
            background-color: #f0f2f6;
            border-radius: 0.5rem;
            padding: 1rem;
            margin-top: 0.5rem;
            font-size: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("BME TVSZ Asszisztens")
    st.caption("Kérdezz bármit a Tanulmányi és Vizsgaszabályzatról!")

    with st.sidebar:
        st.header("Beállítások")
        top_k = st.slider("Források száma", min_value=1, max_value=10, value=TOP_K)
        show_sources = st.checkbox("Források megjelenítése", value=True)
        st.divider()
        st.markdown(
            f"""
            **Modell:** `{LLM_MODEL}`  
            **Embedding:** `{EMBEDDING_MODEL}`  
            **Kollekció:** `{COLLECTION_NAME}`
            """
        )
        if st.button("Chat törlése"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "collection" not in st.session_state:
        with st.spinner("Vektoradatbázis betöltése..."):
            try:
                st.session_state.collection = get_collection()
            except Exception as e:
                st.error(f"Hiba a vektoradatbázis betöltése során: {e}")
                st.info("Ellenőrizd, hogy a `data/chroma_db` mappa létezik és tartalmaz adatot.")
                st.stop()

    if "ollama_checked" not in st.session_state:
        try:
            with st.spinner("Ollama modell ellenőrzése..."):
                ensure_ollama(model=LLM_MODEL)
            st.session_state.ollama_checked = True
        except Exception as e:
            st.error(f"Ollama szerver nem elérhető: {e}")
            st.info("Indítsd el az Ollama szervert: `ollama serve`")
            st.stop()

    collection = st.session_state.collection

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("performance"):
                st.caption(message["performance"])
            if message["role"] == "assistant" and "sources" in message and show_sources:
                with st.expander("Források", expanded=False):
                    st.markdown(message["sources"])

    if prompt := st.chat_input("Írd be a kérdésed..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Keresés a TVSZ-ben..."):
                hits = retrieve(collection, prompt, top_k=top_k)
                context = build_context(hits)
                sources_md = format_sources_markdown(hits)

            response_placeholder = st.empty()
            full_response = ""
            metrics = {}
            generation_start = time.perf_counter()

            try:
                for token, chunk_metrics in generate_response_stream(prompt, context):
                    if token:
                        full_response += token
                        response_placeholder.markdown(full_response + "▌")
                    if chunk_metrics:
                        metrics.update(chunk_metrics)

                full_response = clean_contradictory_fallback(full_response)
                response_placeholder.markdown(full_response)
                elapsed = time.perf_counter() - generation_start
                performance_md = format_performance_markdown(metrics, elapsed)
                st.caption(performance_md)

                if show_sources and hits:
                    with st.expander("Források", expanded=False):
                        st.markdown(sources_md)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources_md,
                    "performance": performance_md,
                })

            except Exception as e:
                st.error(f"Hiba a válasz generálása során: {e}")


if __name__ == "__main__":
    main()
