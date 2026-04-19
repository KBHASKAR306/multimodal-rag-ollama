import os
from dotenv import load_dotenv

load_dotenv()

# ── Ollama local models ───────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"

EMBEDDING_MODEL = "nomic-embed-text:latest"
EMBEDDING_DIM   = 768                     # nomic-embed-text native dim

VISION_MODEL    = "gemma4:e2b"            # vision + completion (image captioning, multimodal answers)
CHAT_MODEL      = "gemma4:e2b"            # alias — used for final answer generation
MINI_MODEL      = "llama3.1:8b"           # text tasks: entity extraction, reranking, guardrails

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 400
CHUNK_OVERLAP = 60

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K_DENSE   = 6
TOP_K_SPARSE  = 6
TOP_K_RERANK  = 4
GRAPH_DEPTH   = 2

# ── App ───────────────────────────────────────────────────────────────────────
METRICS_PORT      = 8000
PERSIST_DIR       = "./rag_index"
MAX_IMAGES_IN_ANSWER = 3
CAPTION_IMAGES    = True
