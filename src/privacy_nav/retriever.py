"""Index building and hybrid semantic retrieval (L6). Owner: Member 2.

score = alpha * dense_cosine + (1 - alpha) * lexical_bm25_saturated

The dense part (LSA or MiniLM in Chroma) finds paraphrases; the BM25 part
keeps exact policy terms ("CCTV", "payroll") from being washed out. Both the
weighting and the grounding threshold were tuned on data/eval/gold_questions.jsonl
(see scripts/evaluate_retrieval.py).
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import Settings, get_settings
from .embeddings import TOKEN, load_embedder, make_embedder, normalise
from .ingest import Clause, load_corpus
from .vector_store import make_store

STOP = {"the", "a", "an", "of", "to", "and", "or", "for", "is", "are", "be", "we", "you", "your",
        "our", "in", "on", "it", "do", "does", "how", "what", "can", "i", "my", "with", "by", "as",
        "at", "this", "that", "if", "any", "about", "lumora", "data", "personal", "long", "will", "there"}


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(normalise(text)) if t not in STOP]


META_SECTIONS = {"About this notice", "Purpose and principles", "Introduction", "Scope"}


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.avgdl = sum(map(len, docs)) / max(1, len(docs))
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def score(self, q: list[str], i: int) -> float:
        tf, dl, s = self.tf[i], len(self.docs[i]), 0.0
        for t in set(q):
            if t in tf:
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


@dataclass
class Hit:
    clause: Clause
    score: float
    dense: float
    lexical: float

    def to_dict(self) -> dict:
        return {"clause_id": self.clause.clause_id, "citation": self.clause.citation,
                "score": round(self.score, 3), "dense": round(self.dense, 3),
                "lexical": round(self.lexical, 3)}


def build_index(settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    t0 = time.perf_counter()
    clauses = load_corpus(s.policy_dir)
    texts = [c.embed_text() for c in clauses]
    embedder = make_embedder(s.embedder, s.lsa_dims).fit(texts)
    vecs = embedder.encode(texts)
    s.index_dir.mkdir(parents=True, exist_ok=True)
    store = make_store(s.vector_store, s.index_dir)
    store.reset()
    store.add(ids=[c.clause_id for c in clauses], embeddings=vecs,
              metadatas=[{"doc_id": c.doc_id, "section": c.section, "title": c.section_title} for c in clauses],
              documents=[c.text for c in clauses])
    embedder.save(s.index_dir / "embedder.pkl")
    (s.index_dir / "clauses.json").write_text(json.dumps([c.to_dict() for c in clauses], indent=1))
    manifest = {"clauses": len(clauses), "documents": len({c.doc_id for c in clauses}),
                "embedder": embedder.name, "store": store.name, "dims": int(vecs.shape[1]),
                "build_seconds": round(time.perf_counter() - t0, 3)}
    (s.index_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


class IndexNotBuilt(RuntimeError):
    pass


class Retriever:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        man = self.s.index_dir / "manifest.json"
        if not man.exists():
            raise IndexNotBuilt(f"No index at {self.s.index_dir}. Run: python -m privacy_nav.cli --build-index")
        self.manifest = json.loads(man.read_text())
        self.clauses = [Clause(**d) for d in json.loads((self.s.index_dir / "clauses.json").read_text())]
        self.by_id = {c.clause_id: c for c in self.clauses}
        self.embedder = load_embedder(self.manifest["embedder"], self.s.index_dir / "embedder.pkl")
        self.store = make_store(self.manifest["store"], self.s.index_dir).load()
        self.bm25 = BM25([tokens(c.embed_text()) for c in self.clauses])
        self.idx = {c.clause_id: i for i, c in enumerate(self.clauses)}
        self.vocab = {t for d in self.bm25.docs for t in d}

    def coverage(self, query: str) -> float:
        """Share of the query's content words that occur anywhere in the corpus. A query
        like "weather in Pune tomorrow" matches one word (Pune, in the DPO address), which
        LSA alone would turn into a confident match; scaling by coverage prevents that."""
        qt = set(tokens(query))
        return len(qt & self.vocab) / len(qt) if qt else 0.0

    @property
    def doc_ids(self) -> list[str]:
        return sorted({c.doc_id for c in self.clauses})

    def support(self, query: str, hits: list["Hit"], n: int = 2) -> float:
        """Best share of the query's content words found in one of the top-n clauses.
        Catches answers that match on a single incidental word (e.g. "decision")."""
        qt = set(tokens(query))
        if not qt or not hits:
            return 0.0
        return max(len(qt & set(tokens(h.clause.embed_text()))) / len(qt) for h in hits[:n])

    @staticmethod
    def is_retention_clause(c: Clause) -> bool:
        return c.doc_id == "DRS" or "retention" in c.parent_title.lower()

    def search(self, query: str, doc_scope: list[str] | None = None, k: int | None = None,
               alpha: float | None = None, aspect: str | None = None) -> list[Hit]:
        """aspect (from the orchestrator) enables a light re-rank: retention clauses are
        preferred for "how long" questions and de-prioritised for consent/sharing/rights ones."""
        k = k or self.s.top_k
        alpha = self.s.hybrid_alpha if alpha is None else alpha
        qv = self.embedder.encode([query])[0]
        dense = dict(self.store.query(qv, n=len(self.clauses), doc_ids=doc_scope))
        qt = tokens(query)
        cov = self.coverage(query)
        hits = []
        for cid, d in dense.items():
            raw = self.bm25.score(qt, self.idx[cid]) if qt else 0.0
            lex = raw / (raw + 6.0)  # saturate to [0,1) so scores are comparable across queries
            score = (alpha * max(d, 0.0) + (1 - alpha) * lex) * cov ** 0.5
            if self.by_id[cid].parent_title in META_SECTIONS:
                score *= 0.9  # mild prior against generic "about/scope" clauses
            if aspect:
                ret = self.is_retention_clause(self.by_id[cid])
                if aspect == "retention" and ret:
                    score *= 1.05
                elif aspect != "retention" and ret:
                    score *= 0.85
            hits.append(Hit(self.by_id[cid], score, d, lex))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]
