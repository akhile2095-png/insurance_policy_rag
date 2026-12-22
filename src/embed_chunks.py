"""Step 4: embed every chunk and save the vectors.

Reads  data/chunks/chunks.jsonl
Writes data/embeddings/vectors.npy   (one row per chunk, same order as meta.json)
       data/embeddings/meta.json     (model, dimension, chunk ids, text hashes)

Run:  python src/embed_chunks.py
Re-running only embeds chunks that are new or whose text changed, so a rebuild after
a small chunking change costs few API calls. Changing the model re-embeds everything.
"""
import hashlib
import json
import time
from datetime import datetime, timezone

import numpy as np

from embeddings import DOC_TASK, MODEL, QUERY_TASK, ROOT, embed_texts

CHUNKS = ROOT / "data" / "chunks" / "chunks.jsonl"
OUT_DIR = ROOT / "data" / "embeddings"
VECTORS = OUT_DIR / "vectors.npy"
META = OUT_DIR / "meta.json"

SAVE_EVERY = 100        # chunks per checkpoint, so a failure does not lose finished work
WARN_TOKENS = 1600      # model limit is 2048 (tiktoken counts differ a little from the model's)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_chunks() -> list[dict]:
    with open(CHUNKS, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_cache() -> dict:
    """Vectors from an earlier run, keyed by (chunk_id, text hash). Empty if the model changed."""
    if not (VECTORS.exists() and META.exists()):
        return {}
    meta = json.loads(META.read_text(encoding="utf-8"))
    if meta.get("model") != MODEL or meta.get("doc_task_type") != DOC_TASK:
        print("model or task type changed: re-embedding everything")
        return {}
    vectors = np.load(VECTORS)
    return {(cid, h): vectors[i] for i, (cid, h) in enumerate(zip(meta["chunk_ids"], meta["text_sha256"]))}


def save(chunks: list[dict], done: dict) -> None:
    """Write the vectors that exist so far, in chunk order."""
    kept = [c for c in chunks if (c["chunk_id"], sha(c["text"])) in done]
    vectors = np.stack([done[(c["chunk_id"], sha(c["text"]))] for c in kept])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(VECTORS, vectors)
    META.write_text(json.dumps({
        "model": MODEL,
        "doc_task_type": DOC_TASK,
        "query_task_type": QUERY_TASK,  # questions must be embedded with this one
        "dimension": int(vectors.shape[1]),
        "normalised": True,
        "n_chunks": len(kept),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunk_ids": [c["chunk_id"] for c in kept],
        "text_sha256": [sha(c["text"]) for c in kept],
    }, indent=1), encoding="utf-8")


def main():
    chunks = load_chunks()
    for c in chunks:
        if c["tokens"] > WARN_TOKENS:
            print(f"warning: {c['chunk_id']} has {c['tokens']} tokens, near the model's input limit")

    done = load_cache()
    # what gets embedded is the header + body, so the chunk carries its location
    todo = [c for c in chunks if (c["chunk_id"], sha(c["text"])) not in done]
    print(f"{len(chunks)} chunks: {len(chunks) - len(todo)} reused from the earlier run, {len(todo)} to embed")

    start = time.time()
    try:
        for i in range(0, len(todo), SAVE_EVERY):
            part = todo[i:i + SAVE_EVERY]
            vectors = embed_texts([c["text"] for c in part], DOC_TASK)
            for c, v in zip(part, vectors):
                done[(c["chunk_id"], sha(c["text"]))] = v
            save(chunks, done)  # checkpoint
            print(f"  embedded {min(i + SAVE_EVERY, len(todo))}/{len(todo)}", flush=True)
    finally:
        # also runs on Ctrl+C or an error, so finished vectors are kept
        if done and any((c["chunk_id"], sha(c["text"])) in done for c in chunks):
            save(chunks, done)

    meta = json.loads(META.read_text(encoding="utf-8"))
    assert meta["n_chunks"] == len(chunks), "some chunks have no vector (run failed part-way): run again"
    shape = np.load(VECTORS).shape
    print(f"done in {time.time() - start:.0f}s: {shape[0]} vectors x {shape[1]} numbers -> {VECTORS}")


if __name__ == "__main__":
    main()
