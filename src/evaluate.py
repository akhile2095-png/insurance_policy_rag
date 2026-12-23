"""Step 8: measure retrieval quality on the test questions.

Reads  data/eval/questions.jsonl   (question + gold chunk ids + type)
Writes data/eval/results_<label>.json   (per-question ranks, so runs can be compared)

Run:  python src/evaluate.py                 # baseline
      python src/evaluate.py --label hybrid  # after a change, to compare
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from embeddings import QUERY_TASK, ROOT, embed_texts
from hybrid import BM25Index, combine
from search import Store

QUESTIONS = ROOT / "data" / "eval" / "questions.jsonl"
KS = (1, 3, 5, 10)


def load_questions() -> list[dict]:
    with open(QUESTIONS, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def evaluate(store: Store, questions: list[dict], mode: str = "dense") -> list[dict]:
    ids = [c["chunk_id"] for c in store.chunks]
    known = set(ids)
    for q in questions:
        missing = [g for g in q["gold"] if g not in known]
        assert not missing, f"{q['id']}: gold chunk not in the index: {missing}"

    # one batched call for all questions, then one matrix multiply for all scores
    qvecs = embed_texts([q["question"] for q in questions], QUERY_TASK)
    dense = qvecs @ store.vectors.T
    if mode == "dense":
        scores = dense
    else:
        bm25 = BM25Index(store.chunks)
        scores = np.stack([combine(d, bm25.scores(q["question"]), mode) for d, q in zip(dense, questions)])

    rows = []
    for q, s in zip(questions, scores):
        order = np.argsort(-s)
        ranked = [ids[i] for i in order]
        # 1-based rank of every gold chunk (rank 1 = top result); empty for unanswerable questions
        ranks = sorted(ranked.index(g) + 1 for g in q["gold"])
        rows.append({**q, "gold_ranks": ranks, "top5": ranked[:5], "top_score": float(s[order[0]])})
    return rows


def metrics(rows: list[dict]) -> dict:
    out = {}
    for k in KS:
        # Hit@k: at least one gold chunk is in the top k
        out[f"hit@{k}"] = np.mean([min(r["gold_ranks"]) <= k for r in rows])
    for k in (5, 10):
        # Recall@k: share of the gold chunks found in the top k
        out[f"recall@{k}"] = np.mean([sum(x <= k for x in r["gold_ranks"]) / len(r["gold_ranks"]) for r in rows])
    # MRR: 1 / rank of the first gold chunk (0 if not in the top 10)
    out["mrr@10"] = np.mean([1 / min(r["gold_ranks"]) if min(r["gold_ranks"]) <= 10 else 0 for r in rows])
    return out


def print_table(title: str, m: dict) -> None:
    print(f"{title:<12}" + "  ".join(f"{k}={v:.2f}" for k, v in m.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="dense")
    ap.add_argument("--label", default=None, help="name for the results file (default: the mode)")
    args = ap.parse_args()
    label = args.label or args.mode

    all_rows = evaluate(Store(), load_questions(), args.mode)
    print(f"mode: {args.mode}")
    # questions with no answer in the documents have no gold chunk: they are left out of the metrics
    rows = [r for r in all_rows if r["gold"]]
    nogold = [r for r in all_rows if not r["gold"]]
    print(f"{len(rows)} answerable questions ({len(nogold)} unanswerable, scored separately)\n")
    print_table("ALL", metrics(rows))

    print("\nby question type")
    groups = defaultdict(list)
    for r in rows:
        groups[r["type"]].append(r)
    for t, g in sorted(groups.items()):
        print_table(f"{t} ({len(g)})", metrics(g))

    if nogold:
        # a similarity cut-off could only refuse these if their top score is clearly lower
        good = [r["top_score"] for r in rows if min(r["gold_ranks"]) == 1]
        print(f"\ntop-1 score: answerable questions (gold at rank 1) median {np.median(good):.3f}, min {min(good):.3f}")
        for r in nogold:
            print(f"  unanswerable {r['id']} top score {r['top_score']:.3f}  {r['question']}")

    print("\nquestions where the best gold chunk is not in the top 3:")
    for r in rows:
        if min(r["gold_ranks"]) > 3:
            print(f"  {r['id']} gold rank {r['gold_ranks']}  {r['question']}")
            print(f"       gold {r['gold']}")
            print(f"       got  {r['top5'][:3]}")

    out = ROOT / "data" / "eval" / f"results_{label}.json"
    out.write_text(json.dumps({"metrics": {k: float(v) for k, v in metrics(rows).items()}, "rows": all_rows}, indent=1), encoding="utf-8")
    print(f"\nsaved {out}")
