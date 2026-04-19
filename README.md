# 🧠 Multimodal RAG with Ollama

A **fully local**, production-grade Retrieval-Augmented Generation (RAG) application that understands both **text and images** from PDF documents — no cloud API required.

Built with [Ollama](https://ollama.com), [Streamlit](https://streamlit.io), FAISS, BM25, NetworkX, Prometheus, and Grafana.

---

## 🎯 What It Does

Upload any technical PDF and ask questions in plain English. The system:

- **Extracts** text (including code blocks) and images from the PDF
- **Retrieves** the most relevant chunks using multiple strategies
- **Understands images** — diagrams, charts, architecture figures are captioned and included in answers
- **Streams answers** token-by-token so you see results immediately
- **Monitors itself** with live Prometheus metrics and a Grafana dashboard

Everything runs locally on your machine — your documents never leave your device.

---

## 🏗️ Architecture

```
PDF Document
     │
     ▼
┌─────────────────────────────────────────────────────┐
│                   INGESTION PIPELINE                │
│  PyMuPDF → Text (code-aware) + Images (captioned)  │
│  nomic-embed-text → FAISS vector index             │
│  BM25Okapi → keyword index                         │
│  llama3.1:8b → entity extraction → NetworkX graph  │
└─────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────┐
│                   QUERY PIPELINE                    │
│  1. Guardrails  → regex safety check               │
│  2. Dense       → nomic-embed-text + FAISS          │
│  3. Sparse      → BM25 keyword search              │
│  4. Hybrid      → Reciprocal Rank Fusion (RRF)     │
│  5. Graph RAG   → entity neighborhood expansion    │
│  6. Reranker    → TF-weighted term overlap         │
│  7. Answer      → gemma4:e2b (vision + streaming)  │
└─────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────┐
│               OBSERVABILITY STACK                   │
│  Prometheus (metrics) → Grafana (dashboards)       │
└─────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

| Feature | Details |
|---|---|
| **Hybrid Retrieval** | Dense (FAISS cosine) + Sparse (BM25) fused with Reciprocal Rank Fusion |
| **Graph RAG** | Knowledge graph built from entity co-occurrence; BFS expansion at query time |
| **Multimodal Answers** | PDF images extracted, captioned with vision model, passed into answers |
| **Code-Aware Extraction** | Detects monospace fonts (Courier/Mono) → wraps in ` ``` ` code fences |
| **Streaming Responses** | Tokens stream live via native Ollama `/api/chat` endpoint |
| **Fast Guardrails** | Regex-based input/output safety — zero LLM overhead |
| **Fast Reranking** | TF-weighted term overlap scoring — no extra model calls |
| **Prometheus Metrics** | Query count, latency histogram, retrieved chunks/images, guardrail blocks |
| **Grafana Dashboard** | Auto-provisioned — latency percentiles, mode breakdown, guardrail stats |
| **Fully Local** | Zero cloud calls — all models run via Ollama |

---

## 🦙 Models Used

| Role | Model | Used For |
|---|---|---|
| **Embeddings** | `nomic-embed-text:latest` | Chunk embeddings + query embeddings (768d, FAISS) |
| **Vision / Answers** | `gemma4:e2b` | Image captioning, multimodal answer generation |
| **Text / Graph** | `llama3.1:8b` | Entity extraction (Graph RAG) |

---

## 🚀 Getting Started

### Prerequisites

- [Ollama](https://ollama.com/download) installed and running
- Python 3.11+
- Docker + Docker Compose (for Prometheus/Grafana — optional)

### 1. Pull Ollama Models

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
ollama pull gemma4:e2b
```

### 2. Clone & Install

```bash
git clone https://github.com/KBHASKAR306/multimodal-rag-ollama.git
cd multimodal-rag-ollama

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the App

```bash
streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 4. (Optional) Start Monitoring Stack

```bash
docker compose up -d
```

- **Prometheus** → [http://localhost:9090](http://localhost:9090)
- **Grafana** → [http://localhost:3000](http://localhost:3000) · login: `admin / admin`

---

## 📖 How to Use

### Step 1 — Build the Index

In the sidebar:
- Enable **"Use bundled PDF"** or upload your own PDF
- Toggle **"Caption images with vision model"** (richer answers, slower build)
- Click **🚀 Build / Load Index**

The app will:
1. Extract text (with code block detection) and images per page
2. Caption each image using `gemma4:e2b`
3. Embed all chunks with `nomic-embed-text` → FAISS
4. Build BM25 keyword index
5. Extract entities with `llama3.1:8b` → build knowledge graph

Index is cached to `./rag_index/` — subsequent loads are instant.

### Step 2 — Ask Questions

Type any question in the chat input. The pipeline:

1. **Safety check** — blocks harmful queries instantly (regex, 0ms)
2. **Retrieval** — finds relevant chunks using selected mode
3. **Reranking** — scores by term overlap + RRF score
4. **Answer** — `gemma4:e2b` streams a grounded answer with page citations
5. **Context** — expandable panel shows retrieved chunks with scores
6. **Images** — relevant page images shown below the answer

### Step 3 — Switch Retrieval Modes

| Mode | Best For |
|---|---|
| `hybrid` | Best overall — RRF fusion of dense + sparse |
| `graph+hybrid` | Interconnected topics, concept relationships |
| `dense` | Semantic similarity questions |
| `sparse` | Exact keyword / terminology lookup |

---

## 📁 Project Structure

```
multimodal-rag-ollama/
├── streamlit_app.py          # Main Streamlit UI
├── common.py                 # Ollama clients (OpenAI-compat + native /api/chat)
├── config.py                 # All model names, paths, and hyperparameters
│
├── ingestion/
│   └── pdf_parser.py         # PyMuPDF extraction, code detection, image resize
│
├── retrieval/
│   ├── dense_store.py        # FAISS cosine similarity store
│   ├── sparse_store.py       # BM25Okapi keyword store
│   ├── hybrid_retriever.py   # Reciprocal Rank Fusion (RRF)
│   ├── graph_rag.py          # NetworkX knowledge graph + BFS expansion
│   └── reranker.py           # Fast term-overlap reranker
│
├── llm/
│   ├── reasoning.py          # Streaming answer generation (gemma4:e2b)
│   └── guardrails.py         # Regex-based input/output safety
│
├── observability/
│   └── metrics.py            # Prometheus counters, histograms, gauges
│
├── grafana/
│   ├── dashboard.json        # Pre-built Grafana dashboard
│   └── provisioning/         # Auto-provisioned datasource + dashboard
│
├── docker-compose.yml        # Prometheus + Grafana stack
├── prometheus.yml            # Scrape config (port 8000)
└── requirements.txt
```

---

## 📊 Prometheus Metrics

| Metric | Type | Description |
|---|---|---|
| `rag_query_total` | Counter | Total queries, labelled by retrieval mode |
| `rag_query_latency_seconds` | Histogram | End-to-end query latency |
| `rag_retrieval_latency_seconds` | Histogram | Retrieval-only latency |
| `rag_retrieved_chunks_total` | Counter | Total chunks retrieved |
| `rag_retrieved_images_total` | Counter | Total images included in answers |
| `rag_guardrail_blocked_total` | Counter | Blocked queries/responses |
| `rag_graph_entities_total` | Gauge | Entities in knowledge graph |
| `rag_index_chunks_total` | Gauge | Chunks in vector index |

Metrics exposed at `http://localhost:8000/metrics`

---

## ⚙️ Configuration

Edit `config.py` to tune the system:

```python
EMBEDDING_MODEL      = "nomic-embed-text:latest"  # embeddings
VISION_MODEL         = "gemma4:e2b"               # vision + answers
MINI_MODEL           = "llama3.1:8b"              # text tasks

CHUNK_SIZE           = 400   # tokens per chunk
CHUNK_OVERLAP        = 60    # overlap between chunks
TOP_K_DENSE          = 6     # dense retrieval candidates
TOP_K_SPARSE         = 6     # sparse retrieval candidates
TOP_K_RERANK         = 4     # final chunks after reranking
GRAPH_DEPTH          = 2     # BFS depth for graph expansion
MAX_IMAGES_IN_ANSWER = 2     # max images passed to vision model
```

---

## 🔧 Known Ollama Quirks (documented)

`gemma4:e2b` has two silent failure modes in Ollama:

1. **OpenAI-compat endpoint** (`/v1/chat/completions`) returns empty strings — fixed by using native `/api/chat` directly
2. **`think: true` (default)** spends all `num_predict` tokens on internal reasoning before outputting — fixed with `think: false`

Both are handled automatically in `common.py`.

---

## 🙋 FAQ

**Q: How long does indexing take?**
Depends on PDF size and whether image captioning is enabled. A 1-page PDF with 3 images takes ~3 minutes (captioning is the bottleneck).

**Q: How long does a query take?**
~45–75 seconds end-to-end on a mid-range machine. Responses stream token-by-token so you see output within ~5 seconds.

**Q: Can I use different Ollama models?**
Yes — update `VISION_MODEL`, `MINI_MODEL`, and `EMBEDDING_MODEL` in `config.py`. Delete `./rag_index/` if you change the embedding model (dimension may differ).

**Q: Does it work on Windows?**
Yes — tested on WSL2 (Ubuntu 24.04).

---

## 📄 License

MIT License — free to use, modify, and distribute.
