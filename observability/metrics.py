"""
Prometheus metrics for the RAG pipeline.
Starts a background HTTP server on METRICS_PORT.
"""
import threading
import time
from prometheus_client import (
    Counter, Histogram, Gauge, start_http_server, REGISTRY
)
from config import METRICS_PORT

# ── Counters ────────────────────────────────────────────────────────────────
query_total = Counter(
    "rag_query_total",
    "Total number of RAG queries",
    ["retrieval_mode"]
)
guardrail_blocked_total = Counter(
    "rag_guardrail_blocked_total",
    "Queries / responses blocked by guardrails",
    ["direction"]   # input | output
)
retrieved_chunks_total = Counter(
    "rag_retrieved_chunks_total",
    "Total chunks retrieved across all queries"
)
retrieved_images_total = Counter(
    "rag_retrieved_images_total",
    "Total images included in answers"
)

# ── Histograms ───────────────────────────────────────────────────────────────
query_latency = Histogram(
    "rag_query_latency_seconds",
    "End-to-end query latency in seconds",
    buckets=[0.5, 1, 2, 5, 10, 20, 30, 60]
)
retrieval_latency = Histogram(
    "rag_retrieval_latency_seconds",
    "Retrieval-only latency in seconds",
    buckets=[0.1, 0.5, 1, 2, 5]
)

# ── Gauges ───────────────────────────────────────────────────────────────────
graph_entities = Gauge("rag_graph_entities_total", "Entities in knowledge graph")
graph_nodes = Gauge("rag_graph_nodes_total", "Nodes in knowledge graph")
index_chunks = Gauge("rag_index_chunks_total", "Chunks indexed in vector store")


_server_started = False
_lock = threading.Lock()


def start_metrics_server():
    """Start Prometheus HTTP server (idempotent)."""
    global _server_started
    with _lock:
        if not _server_started:
            try:
                start_http_server(METRICS_PORT)
                _server_started = True
            except OSError:
                pass  # port already in use


class QueryTimer:
    """Context manager to time a query and record metrics."""
    def __init__(self, mode: str):
        self.mode = mode
        self._start = None

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        elapsed = time.perf_counter() - self._start
        query_latency.observe(elapsed)
        query_total.labels(retrieval_mode=self.mode).inc()
