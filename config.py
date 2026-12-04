"""Application configuration loaded from environment variables."""

import os
from dotenv import load_dotenv

# Load variables from .env in the project root
load_dotenv()

# Local Ollama configuration
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "").strip()
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

# Vector database & embedding configuration (must match Phase 1)
CHROMA_DB_PATH: str = os.path.join("output", "chroma_db")
COLLECTION_NAME: str = "indian_constitution"
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2 (ONNX)"
EMBEDDING_DIMENSIONS: int = 384
TOP_K_RESULTS: int = 5
