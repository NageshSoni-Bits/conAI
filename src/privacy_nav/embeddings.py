"""Text embedders for semantic retrieval (L6). Owner: Member 2.

Default: LSA (TF-IDF over word 1-2 grams + truncated SVD), which projects
queries and clauses into a dense latent space where related wording
("keep" / "retained" / "stored for") lands close together. It runs fully
offline and deterministically, so evaluators can reproduce results without
downloading a model.

Optional: sentence-transformers all-MiniLM-L6-v2 (PN_EMBEDDER=minilm) when the
package and model weights are available locally.
"""
from __future__ import annotations

import pickle
import re
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

# Small domain synonym map applied to both documents and queries so that
# everyday wording maps onto policy vocabulary.
SYNONYMS = {
    r"\bkeep(s|ing)?\b": "keep retain retention",
    r"\bkept\b": "kept retained retention",
    r"\bstore(d|s)?\b": "store retain retention",
    r"\bhow long\b": "retention",
    r"\bdelete(d|s)?\b": "delete erase erasure",
    r"\bremove(d)?\b": "remove delete erase",
    r"\bwithdraw(al|n)?\b": "withdraw withdrawal consent",
    r"\bunsubscribe\b": "unsubscribe withdraw consent",
    r"\bopt[- ]?out\b": "opt out withdraw consent",
    r"\bopt[- ]?in\b": "opt in consent",
    r"\bshare(d|s)?\b": "share sharing disclose",
    r"\bsell(s|ing)?\b": "sell sale",
    r"\babroad\b": "abroad international transfer outside India",
    r"\bcomplain(t)?\b": "complaint grievance",
    r"\bcamera(s)?\b": "camera CCTV",
    r"\bsecurity footage\b": "CCTV footage",
    r"\bstaff\b": "staff employee",
    r"\bcandidate(s)?\b": "candidate applicant recruitment",
    r"\bapplicant(s)?\b": "applicant recruitment",
    r"\bsalary\b": "salary payroll",
    r"\bkids?\b": "child children",
    r"\b(fingerprints?|face scans?|facial recognition|iris)\b": "biometric",
    r"\b(location|gps)\b": "location gps",
    r"\b(medical|health)\b": "health",
    r"\bhack(ed)?\b": "breach security",
    r"\btrack(ing)?\b": "tracking cookies analytics",
}

warnings.filterwarnings("ignore", message="Your stop_words may be inconsistent")

TOKEN = re.compile(r"[a-z0-9]+")


def normalise(text: str) -> str:
    t = text.lower()
    for pat, rep in SYNONYMS.items():
        t = re.sub(pat, rep, t)
    return t


class LSAEmbedder:
    name = "lsa"

    def __init__(self, dims: int = 96, random_state: int = 7):
        self.dims = dims
        self.vectorizer = TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2),
                                          sublinear_tf=True, stop_words="english", min_df=1)
        self.svd: TruncatedSVD | None = None
        self.random_state = random_state

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        tfidf = self.vectorizer.fit_transform(texts)
        k = max(2, min(self.dims, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.random_state).fit(tfidf)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.svd is None:
            raise RuntimeError("embedder is not fitted; build the index first")
        vecs = self.svd.transform(self.vectorizer.transform(texts))
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(norms, 1e-9, None)

    def save(self, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump({"dims": self.dims, "vectorizer": self.vectorizer, "svd": self.svd}, fh)

    @classmethod
    def load(cls, path: Path) -> "LSAEmbedder":
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        obj = cls(blob["dims"])
        obj.vectorizer, obj.svd = blob["vectorizer"], blob["svd"]
        return obj


class MiniLMEmbedder:
    """Optional neural embedder; requires `pip install sentence-transformers`
    and a cached all-MiniLM-L6-v2 model."""
    name = "minilm"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.model = SentenceTransformer(model_name)

    def fit(self, texts):  # no fitting needed
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))

    def save(self, path: Path) -> None:
        path.write_text("minilm")

    @classmethod
    def load(cls, path: Path) -> "MiniLMEmbedder":
        return cls()


def make_embedder(kind: str, dims: int):
    if kind == "minilm":
        return MiniLMEmbedder()
    return LSAEmbedder(dims=dims)


def load_embedder(kind: str, path: Path):
    return MiniLMEmbedder.load(path) if kind == "minilm" else LSAEmbedder.load(path)
