"""Streamlit web interface for the Indian Constitution Local RAG Chatbot."""

import html
from urllib.parse import quote_plus
import streamlit as st

from config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    OLLAMA_MODEL,
    TOP_K_RESULTS,
)
from rag_pipeline import (
    check_ollama_status,
    connect_chromadb,
    is_constitution_related,
    load_embedding_function,
    retrieve_chunks,
    stream_general_answer,
    stream_rag_answer,
)
from trending_queue import get_trending_queries, record_search

st.set_page_config(
    page_title="Indian Constitution AI Assistant",
    page_icon="🇮🇳",
    layout="wide",
)

# Indian National Flag Theme CSS + Right-to-Left Trending Marquee
st.markdown(
    """
    <style>
    /* Tricolor top accent bar */
    .tricolor-bar {
        height: 6px;
        width: 100%;
        background: linear-gradient(90deg, #FF9933 0%, #FF9933 33.3%, #FFFFFF 33.3%, #FFFFFF 66.6%, #138808 66.6%, #138808 100%);
        border-radius: 3px;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }

    /* National theme header (Dark) */
    .national-header {
        background: linear-gradient(135deg, rgba(255,153,51,0.18) 0%, rgba(22,27,34,0.95) 50%, rgba(19,136,8,0.18) 100%);
        border-left: 5px solid #FF9933;
        border-right: 5px solid #138808;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .national-header h1 {
        color: #FF9933;
        margin: 0 0 0.25rem 0;
        font-size: 1.85rem;
    }
    .national-header p {
        color: #D0D7DE;
        margin: 0;
        font-size: 0.98rem;
    }

    /* Sidebar tricolor accent (Dark) */
    section[data-testid="stSidebar"] {
        border-right: 3px solid #FF9933;
        background: linear-gradient(180deg, #161B22 0%, #0E1117 60%, #0D1A12 100%);
    }

    /* Trending Searches Marquee (Right to Left, Dark) */
    .trending-wrapper {
        background: linear-gradient(90deg, rgba(255,153,51,0.12) 0%, #161B22 50%, rgba(19,136,8,0.12) 100%);
        border: 1px solid #FF9933;
        border-left: 4px solid #3B82F6;
        border-radius: 10px;
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.75rem;
        overflow: hidden;
    }
    .trending-label {
        font-size: 0.78rem;
        font-weight: 700;
        color: #FF9933;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
    }
    .marquee-viewport {
        width: 100%;
        overflow: hidden;
        white-space: nowrap;
        position: relative;
    }
    .marquee-track {
        display: inline-flex;
        gap: 0.6rem;
        animation: slide-rtl 38s linear infinite;
    }
    .marquee-viewport:hover .marquee-track {
        animation-play-state: paused;
    }
    @keyframes slide-rtl {
        0% {
            transform: translateX(0%);
        }
        100% {
            transform: translateX(-50%);
        }
    }
    .trending-pill {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        background: #21262D;
        border: 1px solid #138808;
        color: #F0F6FC !important;
        font-size: 0.84rem;
        font-weight: 500;
        text-decoration: none !important;
        transition: all 0.2s ease;
        box-shadow: 0 1px 2px rgba(0,0,0,0.3);
    }
    .trending-pill:hover {
        background: #FF9933;
        border-color: #FF9933;
        color: #0E1117 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="tricolor-bar"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="national-header">
        <h1>🇮🇳 Indian Constitution AI Assistant</h1>
        <p>Ask questions about the Constitution of India with Hybrid Search (Semantic + BM25), Re-ranking &amp; Local AI.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def init_resources():
    """Cache ChromaDB collection and ONNX embedding function across reruns."""
    _, collection = connect_chromadb()
    embedding_fn = load_embedding_function()
    return collection, embedding_fn


# Initialize database and embedding model
db_status = "Connected"
indexed_count = 0
collection = None
embedding_fn = None
init_error = None

try:
    collection, embedding_fn = init_resources()
    indexed_count = collection.count()
except Exception as exc:
    db_status = f"Error: {exc}"
    init_error = str(exc)

# Check LLM (Ollama) connection status
llm_ok, llm_status_msg = check_ollama_status()

# Sidebar configuration & status
with st.sidebar:
    st.markdown("### 🇮🇳 System Status")
    st.markdown(f"**Ollama Model:** `{OLLAMA_MODEL or 'Not configured'}`")
    st.markdown(f"**Embedding Model:** `{EMBEDDING_MODEL_NAME}`")
    st.markdown(f"**Vector DB Collection:** `{COLLECTION_NAME}`")
    st.markdown(f"**Indexed Chunks:** `{indexed_count}`")
    st.markdown(f"**Retrieved Chunks (k):** `{TOP_K_RESULTS}`")
    st.markdown("**Search Mode:** `Hybrid (Semantic + BM25) + Re-rank`")

    if init_error:
        st.error(f"DB Status: {db_status}")
    else:
        st.success(f"DB Status: {db_status}")

    if llm_ok:
        st.success(f"LLM Status: {llm_status_msg}")
    else:
        st.error(f"LLM Status: {llm_status_msg}")


def render_debug_expander(debug_info: dict):
    """Render expandable binary routing & retrieval debug details."""
    with st.expander("Routing & Debug Info"):
        relevance = "YES" if debug_info.get("constitution_related") else "NO"
        st.markdown(f"**Constitution Relevance:** `{relevance}`")
        st.markdown(f"**Classification Reason:** {debug_info.get('reason', 'N/A')}")
        st.markdown(f"**Selected Pipeline:** `{debug_info.get('pipeline', 'N/A')}`")
        st.markdown(f"**ChromaDB Queried:** `{debug_info.get('chromadb_queried', False)}`")
        st.markdown(f"**Retrieved Chunks:** `{debug_info.get('chunk_count', 0)}`")


def render_retrieved_context(chunks: list):
    """Render expandable top-k retrieved chunks with hybrid & re-rank scores."""
    with st.expander(f"Retrieved Context (Top {len(chunks)} Re-ranked Chunks)"):
        for chunk in chunks:
            st.markdown(
                f"**Chunk ID:** `{chunk['chunk_id']}` | "
                f"**Page:** `{chunk['page']}` | "
                f"**Re-rank:** `{chunk.get('rerank_score', 0.0):.4f}` | "
                f"**RRF:** `{chunk.get('rrf_score', 0.0):.4f}` | "
                f"**BM25:** `{chunk.get('bm25_score', 0.0):.2f}` | "
                f"**Similarity:** `{chunk['similarity']:.4f}`"
            )
            st.text(chunk["text"])
            st.divider()


def render_trending_marquee(queries: list):
    """Render top-10 trending searches sliding right-to-left above the chat box."""
    pills_html = "".join(
        f'<a class="trending-pill" href="?q={quote_plus(q)}" target="_self">🔍 {html.escape(q)}</a>'
        for q in queries
    )
    # Duplicate track for seamless continuous right-to-left loop
    st.markdown(
        f"""
        <div class="trending-wrapper">
            <div class="trending-label">🔥 Top 10 Trending Searches (Click to Ask)</div>
            <div class="marquee-viewport">
                <div class="marquee-track">
                    {pills_html}
                    {pills_html}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            pages = sorted({str(c["page"]) for c in msg["sources"]})
            st.caption(f"Source pages: {', '.join(pages)}")
        if msg.get("chunks"):
            render_retrieved_context(msg["chunks"])
        if msg.get("debug"):
            render_debug_expander(msg["debug"])

# Check if user clicked a trending query pill
clicked_query = st.query_params.get("q")
if clicked_query:
    st.query_params.clear()

# Chat input
typed_question = st.chat_input("Ask a question about the Indian Constitution or anything else...")
user_question = clicked_query if clicked_query else typed_question

# Render Top-10 Trending Searches only before the user starts chatting
if not st.session_state.messages and not user_question:
    trending_queries = get_trending_queries()
    render_trending_marquee(trending_queries)

if user_question is not None:
    cleaned_question = user_question.strip()
    if not cleaned_question:
        st.warning("Please enter a non-empty question.")
    else:
        record_search(cleaned_question)
        prior_history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": cleaned_question})
        with st.chat_message("user"):
            st.markdown(cleaned_question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Checking Constitution relevance..."):
                    route_info = is_constitution_related(cleaned_question, prior_history)

                related = route_info["constitution_related"]
                reason = route_info["reason"]
                chunks = []

                if related:
                    if init_error or collection is None or embedding_fn is None:
                        raise RuntimeError(
                            f"Database/embeddings failed to load: {init_error}"
                        )
                    with st.spinner("Running Hybrid Search & Re-ranking..."):
                        chunks = retrieve_chunks(
                            cleaned_question, collection, embedding_fn, TOP_K_RESULTS
                        )
                    if not chunks:
                        answer = "No relevant documents were found in the database for your question."
                        st.warning(answer)
                    else:
                        answer = st.write_stream(
                            stream_rag_answer(cleaned_question, chunks, prior_history)
                        )
                        pages = sorted({str(c["page"]) for c in chunks})
                        st.caption(f"Source pages: {', '.join(pages)}")
                        render_retrieved_context(chunks)

                    debug_info = {
                        "constitution_related": True,
                        "reason": reason,
                        "pipeline": "Hybrid Search (Semantic + BM25 + RRF) + Re-ranking -> Ollama",
                        "chromadb_queried": True,
                        "chunk_count": len(chunks),
                    }
                else:
                    answer = st.write_stream(
                        stream_general_answer(cleaned_question, prior_history)
                    )
                    debug_info = {
                        "constitution_related": False,
                        "reason": reason,
                        "pipeline": "Direct Ollama (No RAG)",
                        "chromadb_queried": False,
                        "chunk_count": 0,
                    }

                render_debug_expander(debug_info)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": chunks if related else [],
                        "chunks": chunks if related else [],
                        "debug": debug_info,
                    }
                )
            except Exception as exc:
                st.error(f"Error: {exc}")
