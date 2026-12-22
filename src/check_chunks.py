"""Step 2 checks for the regulation chunks.

Run:  python src/check_chunks.py
Prints: size table, coverage checks, shortest/longest chunks.
Writes: data/chunks/sample_20.md (20 random chunks to read by hand), data/chunks/token_hist.png
"""
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt

from chunk_regulations import IN_DIR, KEEP_WHOLE_TOKENS, OUT_DIR, PAGE_RE, load_rows, normalise

EMBED_LIMIT = 512  # max input of bge-small / bge-base; longer text is silently truncated
MIN_TOKENS = 40    # chunks below this are listed for a look (short regulations can be fine)


def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def load_chunks():
    with open(OUT_DIR / "chunks.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def size_table(chunks):
    print("\n1. SIZE (tokens of header + body)")
    print(f"{'document':36}{'n':>4}{'min':>6}{'median':>8}{'p95':>6}{'max':>6}{'>%d' % KEEP_WHOLE_TOKENS:>6}{'>%d' % EMBED_LIMIT:>6}{'<%d' % MIN_TOKENS:>5}")
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c["tokens"])
    for doc, t in by_doc.items():
        t.sort()
        p95 = t[int(0.95 * (len(t) - 1))]
        print(f"{doc:36}{len(t):>4}{t[0]:>6}{int(statistics.median(t)):>8}{p95:>6}{t[-1]:>6}"
              f"{sum(x > KEEP_WHOLE_TOKENS for x in t):>6}{sum(x > EMBED_LIMIT for x in t):>6}{sum(x < MIN_TOKENS for x in t):>5}")
    return by_doc


def regulation_coverage(chunks):
    """Every regulation heading in the source must exist as a chunk (nothing lost).
    Matches '### **N.' and the bold-only '**N.' form some regulations use."""
    print("\n2. REGULATION COVERAGE (source headings vs chunks)")
    ok = True
    for row in load_rows():
        stem = row["file"][:-4]
        text = (IN_DIR / f"{stem}.md").read_text(encoding="utf-8")
        in_source = {int(n) for n in re.findall(r"^(?:### )?\*\*(\d+)\.", text, flags=re.M)}
        in_chunks = {c["regulation_number"] for c in chunks if c["doc_id"] == stem and c["regulation_number"] is not None}
        missing, extra = sorted(in_source - in_chunks), sorted(in_chunks - in_source)
        status = "ok" if not missing and not extra else "PROBLEM"
        ok &= status == "ok"
        print(f"  {stem:36}{len(in_source):>4} in source, {len(in_chunks):>4} in chunks  {status}"
              + (f"  missing={missing} extra={extra}" if status != "ok" else ""))
    return ok


def text_coverage(chunks):
    """Every source paragraph must appear in the chunks of its document (no text dropped)."""
    print("\n3. TEXT COVERAGE (start of every source paragraph found in its chunks)")
    for row in load_rows():
        stem = row["file"][:-4]
        source = PAGE_RE.sub("", normalise((IN_DIR / f"{stem}.md").read_text(encoding="utf-8")))
        paragraphs = [squash(p) for p in re.split(r"\n\s*\n", source)]
        paragraphs = [p for p in paragraphs if p and not p.startswith("#")]  # headings live in metadata
        haystack = squash(" ".join(c["body"] for c in chunks if c["doc_id"] == stem))
        lost = [p for p in paragraphs if p[:60] not in haystack]
        print(f"  {stem:36}{len(paragraphs):>4} paragraphs, {len(lost)} not found")
        for p in lost[:3]:
            print(f"      e.g. {p[:100]!r}")


def extremes(chunks):
    print("\n4. SHORTEST AND LONGEST CHUNKS")
    ranked = sorted(chunks, key=lambda c: c["tokens"])
    for label, group in (("shortest", ranked[:5]), ("longest", ranked[-5:])):
        for c in group:
            print(f"  {label:9}{c['tokens']:>5}  {c['chunk_id']}")
    other = [c["chunk_id"] for c in chunks if c["section_type"] != "regulation"]
    print(f"  non-regulation chunks (preamble, notes): {other}")


def write_sample(chunks, n=20, seed=42):
    """A fixed random sample, written out so you can read it in the editor."""
    random.seed(seed)
    lines = []
    for c in random.sample(chunks, n):
        lines.append(f"## {c['chunk_id']}  ({c['tokens']} tokens, pages {c['page_start']}-{c['page_end']})\n")
        lines.append(f"**Header:** {c['header']}\n\n{c['body']}\n\n---\n")
    (OUT_DIR / "sample_20.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n5. wrote {OUT_DIR / 'sample_20.md'}  <- read these 20 by hand")


def histogram(by_doc):
    all_tokens = [t for ts in by_doc.values() for t in ts]
    plt.figure(figsize=(8, 4))
    plt.hist(all_tokens, bins=30)
    plt.axvline(KEEP_WHOLE_TOKENS, color="red", linestyle="--", label=f"{KEEP_WHOLE_TOKENS} tokens")
    plt.axvline(EMBED_LIMIT, color="orange", linestyle="--", label=f"{EMBED_LIMIT} (bge limit)")
    plt.xlabel("tokens per chunk"); plt.ylabel("chunks"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT_DIR / "token_hist.png", dpi=120)
    print(f"   wrote {OUT_DIR / 'token_hist.png'}")


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"{len(chunks)} chunks")
    by_doc = size_table(chunks)
    regulation_coverage(chunks)
    text_coverage(chunks)
    extremes(chunks)
    write_sample(chunks)
    histogram(by_doc)
