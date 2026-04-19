"""BM25-based sparse retrieval store."""
import pickle
import re
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class SparseStore:
    def __init__(self):
        self.bm25: BM25Okapi | None = None
        self.chunks: list[dict] = []

    def build(self, chunks: list[dict]):
        self.chunks = chunks
        corpus = [_tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 5) -> list[tuple[dict, float]]:
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_k = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        return [(self.chunks[i], float(s)) for i, s in top_k if s > 0]

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunks": self.chunks}, f)

    @classmethod
    def load(cls, path: str) -> "SparseStore":
        store = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        store.bm25 = data["bm25"]
        store.chunks = data["chunks"]
        return store
