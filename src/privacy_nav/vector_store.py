"""Persistent vector store for clause embeddings. Owner: Member 2.

ChromaStore wraps a persistent Chroma collection (cosine space). Embeddings are
computed by our own embedder and passed in explicitly, so Chroma never tries
to download its default model. NumpyStore is a dependency-free fallback with
the same interface, used if chromadb is not installed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COLLECTION = "privacy_clauses"


class NumpyStore:
    name = "numpy"

    def __init__(self, path: Path):
        self.path = path
        self.ids: list[str] = []
        self.meta: list[dict] = []
        self.vecs: np.ndarray | None = None

    def reset(self):
        self.ids, self.meta, self.vecs = [], [], None

    def add(self, ids, embeddings, metadatas, documents):
        self.ids = list(ids)
        self.meta = [dict(m, document=d) for m, d in zip(metadatas, documents)]
        self.vecs = np.asarray(embeddings, dtype=np.float32)
        np.save(self.path / "vectors.npy", self.vecs)
        (self.path / "vectors_meta.json").write_text(json.dumps({"ids": self.ids, "meta": self.meta}))

    def load(self):
        self.vecs = np.load(self.path / "vectors.npy")
        blob = json.loads((self.path / "vectors_meta.json").read_text())
        self.ids, self.meta = blob["ids"], blob["meta"]
        return self

    def query(self, embedding, n: int, doc_ids: list[str] | None = None):
        sims = self.vecs @ np.asarray(embedding, dtype=np.float32)
        order = np.argsort(-sims)
        out = []
        for i in order:
            if doc_ids and self.meta[i]["doc_id"] not in doc_ids:
                continue
            out.append((self.ids[i], float(sims[i])))
            if len(out) >= n:
                break
        return out

    def count(self):
        return len(self.ids)


class ChromaStore:
    name = "chroma"

    def __init__(self, path: Path):
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        self.client = chromadb.PersistentClient(path=str(path / "chroma"),
                                                settings=ChromaSettings(anonymized_telemetry=False))
        self.col = None

    def reset(self):
        try:
            self.client.delete_collection(COLLECTION)
        except Exception:
            pass
        self.col = self.client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"},
                                                 embedding_function=None)

    def add(self, ids, embeddings, metadatas, documents):
        self.col.add(ids=list(ids), embeddings=[list(map(float, e)) for e in embeddings],
                     metadatas=list(metadatas), documents=list(documents))

    def load(self):
        self.col = self.client.get_collection(COLLECTION, embedding_function=None)
        return self

    def query(self, embedding, n: int, doc_ids: list[str] | None = None):
        where = None
        if doc_ids:
            where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": list(doc_ids)}}
        res = self.col.query(query_embeddings=[list(map(float, embedding))],
                             n_results=min(n, self.col.count()), where=where)
        # Chroma returns cosine *distance*; convert to similarity.
        return [(i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0])]

    def count(self):
        return self.col.count()


def make_store(kind: str, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    if kind == "chroma":
        try:
            return ChromaStore(path)
        except ImportError:
            pass  # fall back silently; the store name is logged on every turn
    return NumpyStore(path)
