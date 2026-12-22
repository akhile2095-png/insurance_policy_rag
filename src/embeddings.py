"""Embedding helpers shared by the index build (documents) and the app (queries).

The same model must embed both sides, so the model name lives here, in one place.
"""
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

ROOT = Path(__file__).resolve().parent.parent

# gemini-embedding-001: 2048-token input (our longest chunk is ~630) and it returns one
# vector per text in a batch. gemini-embedding-2 was NOT used: given a list of texts it
# returned a single merged vector, which would silently break batching.
MODEL = "gemini-embedding-001"

# The task type tells the model which side of the search an input is on.
DOC_TASK = "RETRIEVAL_DOCUMENT"    # chunks, when the index is built
QUERY_TASK = "RETRIEVAL_QUERY"     # user questions, at search time

BATCH_SIZE = 20           # texts per API request
MAX_RETRIES = 6
PAUSE_BETWEEN_BATCHES = 1.0  # seconds; keeps us under the free tier's per-minute limits

_client = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        load_dotenv(ROOT / ".env")  # reads GEMINI_API_KEY from the .env file
        key = os.getenv("GEMINI_API_KEY")
        if not key or key == "PASTE_YOUR_KEY_HERE":
            raise RuntimeError("GEMINI_API_KEY is missing: put your key in the .env file")
        _client = genai.Client(api_key=key)
    return _client


def _embed_batch(texts: list[str], task_type: str) -> list[list[float]]:
    """One API request, retried with growing waits on rate-limit / server errors."""
    for attempt in range(MAX_RETRIES):
        try:
            result = get_client().models.embed_content(
                model=MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            vectors = [e.values for e in result.embeddings]
            # guard: one vector per text, or the chunk-to-vector pairing would be wrong
            if len(vectors) != len(texts):
                raise RuntimeError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
            return vectors
        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == MAX_RETRIES - 1:
                raise
            wait = min(15 * 2 ** attempt, 90)
            print(f"  API error {e.code}, waiting {wait}s (retry {attempt + 1}/{MAX_RETRIES - 1})", flush=True)
            time.sleep(wait)


def embed_texts(texts: list[str], task_type: str) -> np.ndarray:
    """Embed many texts. Returns a (n, dimension) float32 array, each row length 1.

    Rows are normalised to length 1, so cosine similarity is just a dot product.
    """
    rows = []
    for i in range(0, len(texts), BATCH_SIZE):
        if i:
            time.sleep(PAUSE_BETWEEN_BATCHES)
        rows += _embed_batch(texts[i:i + BATCH_SIZE], task_type)
    vectors = np.array(rows, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def embed_query(question: str) -> np.ndarray:
    """Embed one user question (query side). Returns a vector of length `dimension`."""
    return embed_texts([question], QUERY_TASK)[0]
