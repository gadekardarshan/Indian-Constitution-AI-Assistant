# 🇮🇳 Indian Constitution AI Assistant

A local Retrieval-Augmented Generation (RAG) chatbot for exploring the **Constitution of India**, built with **Streamlit**, **ChromaDB**, **ONNX Embeddings (`all-MiniLM-L6-v2`)**, and **Ollama**.

## ✨ Features

- **Hybrid Search + Re-ranking**:
  - Combines **Semantic Search** (ChromaDB vector similarity) and **BM25 Keyword Search** using **Reciprocal Rank Fusion (RRF)**.
  - Applies a **Multi-Signal Re-ranker** (RRF, semantic similarity, BM25 score, query term coverage, exact phrase match, and Article number boosts).
- **Binary Relevance Routing**:
  - Automatically routes Constitution-related questions through the Hybrid RAG pipeline and general questions directly to the local Ollama model.
- **Top-10 Trending Searches Queue**:
  - Displays a right-to-left sliding marquee of the **top 10 trending searches** above the chat box for one-click querying.
  - Dynamically updates based on user searches while strictly maintaining 10 items, and hides automatically once you start chatting.
- **Live System Status Sidebar**:
  - Displays both **DB Status** (ChromaDB connection & indexed chunk count) and **LLM Status** (Ollama connectivity & model availability).
- **Dark Indian National Flag Theme**:
  - Styled with a dark UI accented by Saffron (`#FF9933`), White (`#FFFFFF`), and India Green (`#138808`).

## 📁 Project Structure

```text
indian_constitution_rag/
├── .streamlit/
│   └── config.toml         # Dark theme configuration
├── app.py                  # Streamlit UI, sidebar status, trending marquee & chat
├── config.py               # Environment & model configuration
├── phase1_indexing.py      # PDF chunking & ChromaDB indexing script
├── rag_pipeline.py         # Relevance routing, Hybrid Search, RRF, Re-ranking & Ollama streaming
├── trending_queue.py       # Persistent Top-10 trending searches queue
├── requirements.txt        # Python dependencies
└── indian_constitution.pdf # Source Constitution of India PDF
```

## 🚀 Setup & Run

1. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure `.env`**:
   ```env
   OLLAMA_MODEL=llama3.2
   OLLAMA_BASE_URL=http://localhost:11434
   ```

4. **Index the PDF** (if `output/chroma_db` is not already built):
   ```powershell
   python phase1_indexing.py
   ```

5. **Run the Streamlit app**:
   ```powershell
   streamlit run app.py
   ```
