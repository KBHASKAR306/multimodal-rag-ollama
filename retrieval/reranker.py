"""
Fast score-based reranker — no LLM calls.
Combines RRF score (from hybrid retrieval) with BM25 keyword overlap.
LLM reranking (llama3.1:8b) added ~26s per query with negligible quality gain
over a simple score sort on 8 chunks.
"""
import re
import math
from config import TOP_K_RERANK


def _term_overlap(query: str, text: str) -> float:
    """Simple TF-weighted term overlap score."""
    q_terms = set(re.findall(r"\w+", query.lower()))
    words = re.findall(r"\w+", text.lower())
    if not words or not q_terms:
        return 0.0
    tf = {w: words.count(w) / len(words) for w in q_terms if w in words}
    return sum(1 + math.log(v + 1) for v in tf.values())


def rerank(query: str, chunks: list[dict], top_k: int = TOP_K_RERANK) -> list[dict]:
    """
    Sort chunks by a combined score:
      0.6 × rrf_score (hybrid retrieval) + 0.4 × normalised term overlap
    Returns top_k chunks with a 'rerank_score' field added.
    """
    if not chunks:
        return []

    overlaps = [_term_overlap(query, c["text"]) for c in chunks]
    max_overlap = max(overlaps) or 1.0

    scored = []
    for chunk, overlap in zip(chunks, overlaps):
        rrf = chunk.get("rrf_score", 0.0)
        graph = chunk.get("graph_score", 0) / 10.0   # normalise graph score
        combined = 0.5 * rrf + 0.3 * (overlap / max_overlap) + 0.2 * graph
        scored.append((combined, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    result = []
    for score, chunk in scored[:top_k]:
        c = dict(chunk)
        c["rerank_score"] = round(score, 4)
        result.append(c)
    return result
