"""Step 6: keyword search (BM25) and hybrid search (dense + BM25).

BM25 scores a chunk by how often the question's words appear in it, weighted so rare words
count more. It catches exact terms ("Regulation 16", "Declined Cases Committee") that
embeddings can blur. Hybrid merges the dense and BM25 rankings with reciprocal rank fusion.

Use from code:  Hybrid().search("question", k=5, mode="hybrid")   # or "dense" / "bm25"
Use from shell: python src/hybrid.py "question" --mode hybrid
"""
import argparse
import re

import numpy as np
from rank_bm25 import BM25Okapi

from embeddings import embed_query
from search import Store, show

# very common words carry no signal for BM25
STOPWORDS = set("a an and are as at be by can do does for from has have how i if in is it its of on or "
                "shall that the their them they this to was what when where which who with within".split())
RRF_K = 60   # standard constant: damps the gap between rank 1 and rank 2


def tokenise(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[dict]):
        # same text the embeddings saw: context header + body
        self.bm25 = BM25Okapi([tokenise(c["text"]) for c in chunks])

    def scores(self, question: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenise(question)), dtype=np.float32)


def rrf(score_rows: list[np.ndarray], k: int = RRF_K) -> np.ndarray:
    """Reciprocal rank fusion: each ranking gives a chunk 1/(k + rank); the points are added.

    Only ranks, not raw scores, are used, so cosine and BM25 scores (different scales) mix safely.
    Chunks with a score of 0 or less (no BM25 word match) get no points from that ranking.
    """
    fused = np.zeros_like(score_rows[0], dtype=np.float64)
    for s in score_rows:
        ranks = np.empty(len(s), dtype=np.int64)
        ranks[np.argsort(-s)] = np.arange(1, len(s) + 1)
        fused += np.where(s > 0, 1.0 / (k + ranks), 0.0)
    return fused


def combine(dense: np.ndarray, bm25: np.ndarray, mode: str) -> np.ndarray:
    """Score row per chunk for one question, for the chosen mode."""
    if mode == "dense":
        return dense
    if mode == "bm25":
        return bm25
    if mode == "hybrid":
        return rrf([dense, bm25])
    raise ValueError(f"unknown mode {mode!r}")


class Hybrid:
    def __init__(self):
        self.store = Store()
        self.bm25 = BM25Index(self.store.chunks)

    def search(self, question: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
        dense = self.store.vectors @ embed_query(question)
        scores = combine(dense, self.bm25.scores(question), mode)
        return [{**self.store.chunks[i], "score": float(scores[i])} for i in np.argsort(-scores)[:k]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dense / BM25 / hybrid search")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    args = ap.parse_args()
    show(Hybrid().search(args.question, args.k, args.mode))
