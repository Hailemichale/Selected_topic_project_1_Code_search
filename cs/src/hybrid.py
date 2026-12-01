"""Hybrid search (BM25 + Transformer) and query-confidence context features."""
import numpy as np

from src.baseline import BM25Search, tokenize
from src.embed import EmbeddingSearch

FEATURE_NAMES = [
    "bias",
    "bm25_top1",
    "bm25_margin",
    "embed_top1",
    "embed_margin",
    "hybrid_margin",
    "embed_spread",
]


def _minmax_norm(scores):
    lo = float(np.min(scores))
    hi = float(np.max(scores))
    return (scores - lo) / (hi - lo + 1e-8)


def extract_context(bm25_scores, embed_scores, hybrid_scores):
    """Build a 7-D context vector from unlabeled retrieval score distributions."""
    b_s = np.sort(bm25_scores)[::-1]
    e_s = np.sort(embed_scores)[::-1]
    h_s = np.sort(hybrid_scores)[::-1]

    b1 = float(b_s[0]) if len(b_s) > 0 else 0.0
    b2 = float(b_s[1]) if len(b_s) > 1 else 0.0
    e1 = float(e_s[0]) if len(e_s) > 0 else 0.0
    e2 = float(e_s[1]) if len(e_s) > 1 else 0.0
    e5 = float(e_s[4]) if len(e_s) > 4 else (float(e_s[-1]) if len(e_s) > 0 else 0.0)
    h1 = float(h_s[0]) if len(h_s) > 0 else 0.0
    h2 = float(h_s[1]) if len(h_s) > 1 else 0.0

    return np.array([
        1.0,
        min(b1 / 25.0, 1.5),
        (b1 - b2) / (b1 + 1e-6),
        e1,
        min((e1 - e2) * 10.0, 2.0),
        min((h1 - h2) * 10.0, 2.0),
        e1 - e5,
    ], dtype=float)


class FeatureScaler:
    """Standardizes non-bias context features using training split statistics."""

    def __init__(self, mean=None, std=None):
        self.mean = None if mean is None else np.asarray(mean, dtype=float)
        self.std = None if std is None else np.asarray(std, dtype=float)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean = X[:, 1:].mean(axis=0)
        self.std = X[:, 1:].std(axis=0) + 1e-6
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.mean is None or self.std is None:
            return X.copy()
        out = X.copy()
        if out.ndim == 1:
            out[1:] = (out[1:] - self.mean) / self.std
        else:
            out[:, 1:] = (out[:, 1:] - self.mean) / self.std
        return out

    def to_dict(self):
        return {
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist(),
        }

    @classmethod
    def from_dict(cls, data):
        if not data or data.get("mean") is None:
            return cls()
        return cls(mean=data["mean"], std=data["std"])


class HybridSearch:
    """Combines BM25 lexical scores with MiniLM semantic cosine similarity."""

    def __init__(self, records, bm25_search=None, embed_search=None,
                 model_name="all-MiniLM-L6-v2", bm25_weight=0.15):
        self.records = records
        self.bm25 = bm25_search if bm25_search is not None else BM25Search(records)
        self.embed = embed_search if embed_search is not None else EmbeddingSearch(records, model_name=model_name)
        self.bm25_weight = bm25_weight

    def score_all(self, query):
        b_scores = np.asarray(self.bm25.bm25.get_scores(tokenize(query)), dtype=float)
        q_vec = self.embed.model.encode([query], normalize_embeddings=True)[0]
        e_scores = np.asarray(self.embed.vecs @ q_vec, dtype=float)
        h_scores = self.bm25_weight * _minmax_norm(b_scores) + (1.0 - self.bm25_weight) * _minmax_norm(e_scores)
        return b_scores, e_scores, h_scores

    def rank_with_context(self, query, k=10):
        b_scores, e_scores, h_scores = self.score_all(query)
        context = extract_context(b_scores, e_scores, h_scores)
        b_ids = [self.records[i]["id"] for i in np.argsort(-b_scores)[:k]]
        h_ids = [self.records[i]["id"] for i in np.argsort(-h_scores)[:k]]
        return context, {"bm25": b_ids, "hybrid": h_ids}

    def search(self, query, k=10):
        _, ranked = self.rank_with_context(query, k=k)
        return ranked["hybrid"]
