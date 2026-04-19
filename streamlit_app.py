"""
Multimodal RAG — Streamlit UI
Fully local: nomic-embed-text + llama3.1:8b + gemma4:e2b (streaming)
"""
import os, sys, time, base64, pickle, tempfile, traceback, io
import requests as _req
import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    PERSIST_DIR, METRICS_PORT, TOP_K_DENSE, TOP_K_SPARSE, TOP_K_RERANK,
    OLLAMA_BASE_URL, EMBEDDING_MODEL, VISION_MODEL, MINI_MODEL, EMBEDDING_DIM,
)
from common import client
from ingestion.pdf_parser import extract_pdf_content, build_chunks
from retrieval.dense_store import DenseStore
from retrieval.sparse_store import SparseStore
from retrieval.hybrid_retriever import hybrid_retrieve
from retrieval.graph_rag import KnowledgeGraph
from retrieval.reranker import rerank
from llm.reasoning import stream_answer
from llm.guardrails import check_input, check_output
from observability.metrics import (
    start_metrics_server,
    query_total, query_latency,
    guardrail_blocked_total, retrieved_chunks_total, retrieved_images_total,
    retrieval_latency, graph_entities, graph_nodes, index_chunks,
)

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multimodal RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.chunk-card {
    background:#1e1e2e; border-radius:8px; padding:14px; margin-bottom:8px;
    border-left:3px solid #7c5cbf; font-size:0.83rem; color:#cdd6f4;
    font-family: monospace; white-space: pre-wrap;
}
.score-pill {
    display:inline-block; background:#313244; color:#cba6f7;
    border-radius:12px; padding:2px 8px; font-size:0.72rem; margin-right:4px;
}
.blocked-banner {
    background:#3d1a1a; border-left:3px solid #f38ba8;
    padding:10px 14px; border-radius:6px; color:#f38ba8;
}
</style>
""", unsafe_allow_html=True)

# ── metrics server (once) ─────────────────────────────────────────────────────
if "metrics_started" not in st.session_state:
    start_metrics_server()
    st.session_state.metrics_started = True

# ── paths ─────────────────────────────────────────────────────────────────────
os.makedirs(PERSIST_DIR, exist_ok=True)
DENSE_PATH  = os.path.join(PERSIST_DIR, "dense")
SPARSE_PATH = os.path.join(PERSIST_DIR, "sparse.pkl")
GRAPH_PATH  = os.path.join(PERSIST_DIR, "graph.pkl")
CHUNKS_PATH = os.path.join(PERSIST_DIR, "chunks.pkl")
BUNDLED_PDF = os.path.join(os.path.dirname(__file__),
    "Lesson 8_Distributed _ Parallel Computing for Deep Learning Models.pdf")


# ── helpers ───────────────────────────────────────────────────────────────────

def _ollama_ok() -> bool:
    try:
        return _req.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2).ok
    except Exception:
        return False


def _index_exists() -> bool:
    if not all(os.path.exists(p) for p in [
        f"{DENSE_PATH}.faiss", SPARSE_PATH, GRAPH_PATH, CHUNKS_PATH
    ]):
        return False
    try:
        import faiss
        idx = faiss.read_index(f"{DENSE_PATH}.faiss")
        if idx.d != EMBEDDING_DIM:          # stale index from old model
            import shutil; shutil.rmtree(PERSIST_DIR, ignore_errors=True)
            os.makedirs(PERSIST_DIR, exist_ok=True)
            return False
    except Exception:
        return False
    return True


def _load_index():
    dense = DenseStore.load(DENSE_PATH)
    sparse = SparseStore.load(SPARSE_PATH)
    kg = KnowledgeGraph.load(GRAPH_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    return dense, sparse, kg, chunks


def _b64_to_pil(b64: str) -> Image.Image | None:
    try:
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception:
        return None


def _collect_images(chunks: list[dict]) -> list[dict]:
    """Unique images across retrieved chunks, deduped by page."""
    seen, imgs = set(), []
    for c in chunks:
        for img in c.get("images", []):
            p = img.get("page")
            if p not in seen:
                seen.add(p)
                imgs.append(img)
    return imgs


def _show_chunks(chunks: list[dict]):
    for i, c in enumerate(chunks, 1):
        pills = ""
        for key, label in [("rerank_score","rerank"), ("rrf_score","rrf"), ("graph_score","graph")]:
            if key in c:
                pills += f'<span class="score-pill">{label}: {c[key]}</span>'
        st.markdown(
            f'<div class="chunk-card">'
            f'<b>Chunk {i} · Page {c.get("page","?")} </b>{pills}<br><br>'
            f'{c["text"][:500]}{"…" if len(c["text"])>500 else ""}'
            f'</div>',
            unsafe_allow_html=True,
        )


def _show_images(images: list[dict]):
    if not images:
        st.caption("No images found in retrieved chunks.")
        return
    cols = st.columns(min(len(images), 3))
    for i, img in enumerate(images):
        pil = _b64_to_pil(img["data"])
        if pil:
            cols[i % 3].image(
                pil,
                caption=f"Page {img.get('page','?')} — {img.get('caption','')[:100]}",
                use_container_width=True,
            )
        else:
            cols[i % 3].warning(f"Could not render image (page {img.get('page','?')})")


# ── ingestion pipeline ────────────────────────────────────────────────────────

def _ingest_pdf(pdf_path: str, caption: bool, bar: st.delta_generator.DeltaGenerator):
    bar.progress(0.05, "Extracting text and images from PDF…")
    pages = extract_pdf_content(pdf_path, caption=caption)

    bar.progress(0.18, "Chunking text…")
    chunks = build_chunks(pages)
    if not chunks:
        st.error("No text extracted from PDF.")
        return None

    bar.progress(0.22, f"Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}…")
    dense = DenseStore()
    embeddings = []
    for i, ch in enumerate(chunks):
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=ch["text"])
        embeddings.append(resp.data[0].embedding)
        if i % 3 == 0:
            frac = 0.22 + 0.38 * (i / max(len(chunks), 1))
            bar.progress(frac, f"Embedding {i+1}/{len(chunks)}…")
    dense.add_chunks(chunks, embeddings)
    index_chunks.set(len(chunks))

    bar.progress(0.62, "Building BM25 index…")
    sparse = SparseStore()
    sparse.build(chunks)

    bar.progress(0.65, "Building knowledge graph…")
    kg = KnowledgeGraph()

    def _gp(i, total):
        bar.progress(0.65 + 0.28 * (i / max(total, 1)),
                     f"Graph RAG: chunk {i+1}/{total}…")

    kg.build(chunks, progress_cb=_gp)
    stats = kg.stats()
    graph_entities.set(stats["entities"])
    graph_nodes.set(stats["nodes"])

    bar.progress(0.95, "Persisting indexes…")
    dense.save(DENSE_PATH)
    sparse.save(SPARSE_PATH)
    kg.save(GRAPH_PATH)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    bar.progress(1.0, "Done!")
    return dense, sparse, kg, chunks


# ── session state ─────────────────────────────────────────────────────────────
for k, v in [("history", []), ("dense", None), ("sparse", None),
              ("kg", None), ("chunks", None), ("ready", False),
              ("n_queries", 0), ("n_blocked", 0), ("total_lat", 0.0)]:
    if k not in st.session_state:
        st.session_state[k] = v


# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 Multimodal RAG")
    st.caption("Local · Ollama · Hybrid · Graph RAG · Streaming")
    st.divider()

    # Ollama status
    with st.expander("🦙 Ollama Status", expanded=False):
        if _ollama_ok():
            st.success("Ollama running", icon="🟢")
        else:
            st.error("Ollama not reachable", icon="🔴")
        for model, role in [(EMBEDDING_MODEL,"Embed"), (MINI_MODEL,"Text"), (VISION_MODEL,"Vision")]:
            st.caption(f"`{model}` — {role}")
    st.divider()

    # PDF section
    st.subheader("📄 Document")
    use_bundled = st.checkbox("Use bundled PDF", value=True)
    uploaded = None
    if not use_bundled:
        uploaded = st.file_uploader("Upload PDF", type=["pdf"])
    caption_imgs = st.checkbox("Caption images with vision model", value=True)

    if st.button("🚀 Build / Load Index", use_container_width=True):
        pdf_path = None
        if use_bundled:
            pdf_path = BUNDLED_PDF if os.path.exists(BUNDLED_PDF) else None
            if not pdf_path:
                st.error("Bundled PDF not found.")
        elif uploaded:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            tmp.write(uploaded.read()); tmp.close()
            pdf_path = tmp.name
        else:
            st.warning("Please upload a PDF or enable the bundled option.")

        if pdf_path:
            if _index_exists() and pdf_path == BUNDLED_PDF:
                with st.spinner("Loading cached index…"):
                    d, s, kg, ch = _load_index()
                    st.session_state.update(dense=d, sparse=s, kg=kg, chunks=ch, ready=True)
                stats = kg.stats()
                st.success(f"{len(ch)} chunks · {stats['nodes']} graph nodes")
            else:
                bar = st.progress(0, "Starting…")
                try:
                    result = _ingest_pdf(pdf_path, caption_imgs, bar)
                    if result:
                        d, s, kg, ch = result
                        st.session_state.update(dense=d, sparse=s, kg=kg, chunks=ch, ready=True)
                        stats = kg.stats()
                        st.success(f"{len(ch)} chunks · {stats['nodes']} graph nodes")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")
                    st.code(traceback.format_exc())
    st.divider()

    # Settings
    st.subheader("⚙️ Retrieval")
    mode = st.selectbox("Mode", ["hybrid", "graph+hybrid", "dense", "sparse"],
                        help="hybrid=RRF(dense+sparse) | graph+hybrid adds KG expansion")
    top_k      = st.slider("Top-K final chunks", 2, 8, TOP_K_RERANK)
    use_rerank = st.checkbox("Score-based reranking", value=True,
                             help="Fast term-overlap reranking, no LLM call")
    use_guards = st.checkbox("Guardrails", value=True,
                             help="Regex-based safety check, no LLM call")
    show_imgs  = st.checkbox("Show images in answer", value=True,
                             help="Uncheck to skip vision model — faster responses")
    st.divider()

    # Session metrics
    st.subheader("📊 Metrics")
    c1, c2 = st.columns(2)
    c1.metric("Queries",  st.session_state.n_queries)
    c2.metric("Blocked",  st.session_state.n_blocked)
    if st.session_state.n_queries:
        st.metric("Avg latency", f"{st.session_state.total_lat/st.session_state.n_queries:.1f}s")
    if st.session_state.ready and st.session_state.kg:
        s = st.session_state.kg.stats()
        st.caption(f"Graph: {s['nodes']} nodes · {s['edges']} edges")
    st.caption(f"Prometheus → `localhost:{METRICS_PORT}/metrics`")
    st.caption("Grafana → `localhost:3000`")

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()


# ── main ──────────────────────────────────────────────────────────────────────
st.title("Multimodal RAG — Distributed & Parallel Deep Learning")
st.caption(
    f"Vision `{VISION_MODEL}` · Text `{MINI_MODEL}` · "
    f"Embed `{EMBEDDING_MODEL}` ({EMBEDDING_DIM}d) · fully local"
)

if not st.session_state.ready:
    st.info("👈 Click **Build / Load Index** in the sidebar to start.")
    st.stop()

# ── render chat history ───────────────────────────────────────────────────────
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("chunks"):
                with st.expander(f"📚 Retrieved context ({len(msg['chunks'])} chunks)"):
                    _show_chunks(msg["chunks"])
            if show_imgs and msg.get("images"):
                with st.expander(f"🖼️ Images ({len(msg['images'])})", expanded=True):
                    _show_images(msg["images"])
            if msg.get("info"):
                nfo = msg["info"]
                st.caption(
                    f"mode:`{nfo['mode']}` · latency:`{nfo['lat']:.1f}s` · "
                    f"chunks:`{nfo['chunks']}` · images:`{nfo['imgs']}`"
                )

# ── query input ───────────────────────────────────────────────────────────────
query = st.chat_input("Ask a question about the document…")
if not query:
    st.stop()

st.session_state.history.append({"role": "user", "content": query})
with st.chat_message("user"):
    st.markdown(query)

final_chunks: list[dict] = []
final_images: list[dict] = []
answer        = ""
blocked       = False
t_start       = time.perf_counter()

with st.chat_message("assistant"):
    try:
        # ── input guardrail (instant regex check) ────────────────────────────
        if use_guards:
            safe, reason = check_input(query)
            if not safe:
                blocked = True
                guardrail_blocked_total.labels(direction="input").inc()
                st.session_state.n_blocked += 1
                answer = f"⚠️ **Blocked:** {reason}"
                st.warning(answer)

        if not blocked:
            # ── retrieval ─────────────────────────────────────────────────────
            t_ret = time.perf_counter()
            with st.status("🔍 Retrieving relevant chunks…", expanded=False):
                if mode == "dense":
                    raw = [c for c, _ in st.session_state.dense.search(query, k=top_k * 2)]
                elif mode == "sparse":
                    raw = [c for c, _ in st.session_state.sparse.search(query, k=top_k * 2)]
                else:
                    raw = hybrid_retrieve(
                        query, st.session_state.dense, st.session_state.sparse,
                        k_dense=TOP_K_DENSE, k_sparse=TOP_K_SPARSE, top_k=top_k * 2,
                    )
                if mode == "graph+hybrid" and st.session_state.kg:
                    graph_chunks = st.session_state.kg.expand_query(
                        query, st.session_state.chunks, top_k=top_k,
                    )
                    existing = {c["chunk_id"] for c in raw}
                    for gc in graph_chunks:
                        if gc["chunk_id"] not in existing:
                            raw.append(gc); existing.add(gc["chunk_id"])
                st.write(f"Found {len(raw)} candidates")

            retrieval_latency.observe(time.perf_counter() - t_ret)

            # ── reranking (fast, no LLM) ──────────────────────────────────────
            final_chunks = rerank(query, raw, top_k=top_k) if use_rerank else raw[:top_k]
            retrieved_chunks_total.inc(len(final_chunks))

            # ── collect & limit images (max 2 to keep vision fast) ────────────
            all_images = _collect_images(final_chunks)
            final_images = all_images[:2] if show_imgs else []
            retrieved_images_total.inc(len(final_images))

            if not final_chunks:
                answer = "No relevant content found in the document for this query."
                st.markdown(answer)
            else:
                # ── streaming answer ──────────────────────────────────────────
                imgs_for_model = final_images if show_imgs else None
                gen = stream_answer(query, final_chunks, imgs_for_model)
                answer = st.write_stream(gen)

                if not answer:
                    answer = "⚠️ Model returned an empty response. Try rephrasing your question."
                    st.warning(answer)

                # ── output guardrail (instant regex, runs after stream) ───────
                if use_guards and answer:
                    out_safe, out_reason = check_output(answer)
                    if not out_safe:
                        guardrail_blocked_total.labels(direction="output").inc()
                        st.warning(f"⚠️ Response filtered: {out_reason}")
                        answer = f"⚠️ Response filtered: {out_reason}"

    except Exception as e:
        answer = f"❌ Pipeline error: {e}"
        st.error(answer)
        st.code(traceback.format_exc())

    elapsed = time.perf_counter() - t_start
    st.session_state.n_queries += 1
    st.session_state.total_lat += elapsed

    # ── context expander ──────────────────────────────────────────────────────
    if final_chunks:
        with st.expander(f"📚 Retrieved context ({len(final_chunks)} chunks)", expanded=False):
            _show_chunks(final_chunks)

    # ── images expander ───────────────────────────────────────────────────────
    if show_imgs and final_images:
        with st.expander(f"🖼️ Images ({len(final_images)})", expanded=True):
            _show_images(final_images)

    st.caption(
        f"mode:`{mode}` · {elapsed:.1f}s · "
        f"chunks:`{len(final_chunks)}` · images:`{len(final_images)}`"
    )

# ── Prometheus metrics ────────────────────────────────────────────────────────
try:
    query_total.labels(retrieval_mode=mode).inc()
    query_latency.observe(elapsed)
except Exception:
    pass

st.session_state.history.append({
    "role":    "assistant",
    "content": answer,
    "chunks":  final_chunks,
    "images":  final_images,
    "info":    {"mode": mode, "lat": elapsed,
                "chunks": len(final_chunks), "imgs": len(final_images)},
})
