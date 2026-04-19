"""FAISS-based dense vector store with cosine similarity (nomic-embed-text, dim=768)."""
import faiss
import numpy as np
import pickle
from common import client
from config import EMBEDDING_MODEL, EMBEDDING_DIM


def embed(text: str) -> list[float]:
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


class DenseStore:
    def __init__(self, dim: int = EMBEDDING_DIM):
        self.index = faiss.IndexFlatIP(dim)  # inner product = cosine after L2 norm
        self.chunks: list[dict] = []

    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]]):
        vecs = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(vecs)
        self.index.add(vecs)
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 5) -> list[tuple[dict, float]]:
        vec = np.array([embed(query)], dtype="float32")
        faiss.normalize_L2(vec)
        scores, indices = self.index.search(vec, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.chunks[idx], float(score)))
        return results

    def save(self, path: str):
        faiss.write_index(self.index, f"{path}.faiss")
        with open(f"{path}_chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    @classmethod
    def load(cls, path: str) -> "DenseStore":
        store = cls()
        store.index = faiss.read_index(f"{path}.faiss")
        with open(f"{path}_chunks.pkl", "rb") as f:
            store.chunks = pickle.load(f)
        return store
