"""
Graph RAG: build a knowledge graph from chunk entities, then
expand retrieval context by traversing entity neighborhoods.
"""
import json
import pickle
import networkx as nx
from common import client
from config import MINI_MODEL, GRAPH_DEPTH


_EXTRACT_PROMPT = """Extract the key technical entities (concepts, algorithms, systems,
abbreviations, proper nouns) from the text below. Return ONLY a JSON array of strings.
Keep each entity concise (1-4 words). Limit to 8 entities maximum.

Text:
{text}

JSON array:"""


def _extract_entities(text: str) -> list[str]:
    try:
        resp = client.chat.completions.create(
            model=MINI_MODEL,
            messages=[{"role": "user", "content": _EXTRACT_PROMPT.format(text=text[:800])}],
            max_tokens=150,
            temperature=0
        )
        raw = resp.choices[0].message.content.strip()
        # Parse JSON array robustly
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end == 0:
            return []
        entities = json.loads(raw[start:end])
        return [str(e).strip().lower() for e in entities if e]
    except Exception:
        return []


class KnowledgeGraph:
    def __init__(self):
        self.graph = nx.Graph()
        # entity -> list of chunk_ids that mention it
        self.entity_chunks: dict[str, list[int]] = {}

    def build(self, chunks: list[dict], progress_cb=None):
        """Build graph by extracting entities per chunk and linking co-occurring ones."""
        for i, chunk in enumerate(chunks):
            if progress_cb:
                progress_cb(i, len(chunks))
            entities = _extract_entities(chunk["text"])
            cid = chunk["chunk_id"]

            for ent in entities:
                if ent not in self.entity_chunks:
                    self.entity_chunks[ent] = []
                self.entity_chunks[ent].append(cid)

                if not self.graph.has_node(ent):
                    self.graph.add_node(ent, degree=0)

            # Connect entities that co-occur in same chunk
            for j in range(len(entities)):
                for k in range(j + 1, len(entities)):
                    e1, e2 = entities[j], entities[k]
                    if self.graph.has_edge(e1, e2):
                        self.graph[e1][e2]["weight"] += 1
                    else:
                        self.graph.add_edge(e1, e2, weight=1)

    def expand_query(self, query: str, chunks: list[dict], top_k: int = 4) -> list[dict]:
        """
        Extract query entities, traverse graph neighbors up to GRAPH_DEPTH,
        collect associated chunks, return top_k by entity co-occurrence count.
        """
        query_entities = _extract_entities(query)
        if not query_entities:
            return []

        visited_entities: set[str] = set()
        frontier = set(e for e in query_entities if e in self.graph)
        for _ in range(GRAPH_DEPTH):
            next_frontier: set[str] = set()
            for ent in frontier:
                if ent in visited_entities:
                    continue
                visited_entities.add(ent)
                for neighbor in self.graph.neighbors(ent):
                    if neighbor not in visited_entities:
                        next_frontier.add(neighbor)
            frontier = next_frontier

        all_entities = visited_entities | set(
            e for e in query_entities if e in self.entity_chunks
        )

        # Score each chunk by how many matched entities it contains
        chunk_score: dict[int, int] = {}
        for ent in all_entities:
            for cid in self.entity_chunks.get(ent, []):
                chunk_score[cid] = chunk_score.get(cid, 0) + 1

        chunk_map = {c["chunk_id"]: c for c in chunks}
        ranked = sorted(chunk_score.items(), key=lambda x: x[1], reverse=True)[:top_k]
        result = []
        for cid, score in ranked:
            if cid in chunk_map:
                c = dict(chunk_map[cid])
                c["graph_score"] = score
                result.append(c)
        return result

    def stats(self) -> dict:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "entities": len(self.entity_chunks)
        }

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"graph": self.graph, "entity_chunks": self.entity_chunks}, f)

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        kg = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        kg.graph = data["graph"]
        kg.entity_chunks = data["entity_chunks"]
        return kg
