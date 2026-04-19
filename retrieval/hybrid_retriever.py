"""Hybrid retriever: dense + sparse fused with Reciprocal Rank Fusion (RRF)."""
from retrieval.dense_store import DenseStore
from retrieval.sparse_store import SparseStore
from config import TOP_K_DENSE, TOP_K_SPARSE

RRF_K = 60  # RRF constant


def _rrf_score(rank: int) -> float:
    return 1.0 / (RRF_K + rank + 1)


def hybrid_retrieve(
    query: str,
    dense: DenseStore,
    sparse: SparseStore,
    k_dense: int = TOP_K_DENSE,
    k_sparse: int = TOP_K_SPARSE,
    top_k: int = 5,
    alpha: float = 0.6,  # weight toward dense; 1-alpha for sparse
) -> list[dict]:
    """
    Retrieve using RRF fusion of dense and sparse results.
    Returns top_k chunks sorted by fused score (descending).
    Each chunk dict gets a 'rrf_score' field added.
    """
    dense_results = dense.search(query, k=k_dense)
    sparse_results = sparse.search(query, k=k_sparse)

    scores: dict[int, float] = {}

    for rank, (chunk, _) in enumerate(dense_results):
        cid = chunk["chunk_id"]
        scores[cid] = scores.get(cid, 0) + alpha * _rrf_score(rank)

    for rank, (chunk, _) in enumerate(sparse_results):
        cid = chunk["chunk_id"]
        scores[cid] = scores.get(cid, 0) + (1 - alpha) * _rrf_score(rank)

    # Build id -> chunk lookup from both result sets
    chunk_map: dict[int, dict] = {}
    for chunk, _ in dense_results + sparse_results:
        chunk_map[chunk["chunk_id"]] = chunk

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    result = []
    for cid, score in ranked:
        c = dict(chunk_map[cid])
        c["rrf_score"] = round(score, 4)
        result.append(c)
    return result
