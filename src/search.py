"""Step 5: search the store (NumPy, cosine similarity).

The store is three files that must agree:
  data/embeddings/vectors.npy   one row per chunk
  data/embeddings/meta.json     chunk id + text hash for each row
  data/chunks/chunks.jsonl      the chunk text and metadata

Use from code:   from search import Store;  Store().search("question", k=5)
Use from shell:  python src/search.py "When must a statement of suitability be provided?"
"""
import argparse
import hashlib
import json

import numpy as np

from embeddings import QUERY_TASK, ROOT, embed_query

CHUNKS = ROOT / "data" / "chunks" / "chunks.jsonl"
VECTORS = ROOT / "data" / "embeddings" / "vectors.npy"
META = ROOT / "data" / "embeddings" / "meta.json"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Store:
    def __init__(self):
        meta = json.loads(META.read_text(encoding="utf-8"))
        self.vectors = np.load(VECTORS)
        with open(CHUNKS, encoding="utf-8") as f:
            by_id = {c["chunk_id"]: c for c in (json.loads(line) for line in f)}

        # Row i of the vectors belongs to chunk_ids[i]. Match by id, never by position,
        # and refuse to start if a chunk changed after its vector was made.
        self.chunks = []
        for cid, h in zip(meta["chunk_ids"], meta["text_sha256"]):
            c = by_id.get(cid)
            if c is None or _sha(c["text"]) != h:
                raise RuntimeError(f"vectors are stale for {cid}: run python src/embed_chunks.py")
            self.chunks.append(c)
        if len(by_id) != len(self.chunks):
            raise RuntimeError("some chunks have no vector: run python src/embed_chunks.py")
        if meta.get("query_task_type") != QUERY_TASK:
            raise RuntimeError("query task type differs from the one saved with the vectors")
        self.model = meta["model"]

    def search(self, question: str, k: int = 5, **filters) -> list[dict]:
        """Top-k chunks for a question. Optional filters match chunk fields exactly,
        e.g. search(q, doc_id="si81_p4_insurance", section_type="regulation")."""
        q = embed_query(question)
        # vectors are length 1, so the dot product IS the cosine similarity
        scores = self.vectors @ q
        order = np.argsort(-scores)
        hits = []
        for i in order:
            c = self.chunks[i]
            if all(c.get(f) == v for f, v in filters.items()):
                hits.append({**c, "score": float(scores[i])})
                if len(hits) == k:
                    break
        return hits


def show(hits: list[dict], width: int = 300) -> None:
    for rank, h in enumerate(hits, 1):
        pages = f"p{h['page_start']}" if h["page_start"] == h["page_end"] else f"p{h['page_start']}-{h['page_end']}"
        print(f"{rank}. {h['score']:.3f}  {h['chunk_id']}  ({pages})")
        print(f"   {h['header']}")
        body = " ".join(h["body"].split())
        print(f"   {body[:width]}{'...' if len(body) > width else ''}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Search the regulation chunks")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5, help="how many chunks to return")
    ap.add_argument("--doc", help="only this doc_id, e.g. si81_p4_insurance")
    args = ap.parse_args()
    filters = {"doc_id": args.doc} if args.doc else {}
    show(Store().search(args.question, args.k, **filters))
