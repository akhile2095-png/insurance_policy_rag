"""Rebuild the whole index from the manifest and raw files.

Runs, in order: extract -> chunk -> embed -> check.
Embedding reuses vectors for unchanged chunks, so a rebuild with no changes makes no API calls.

Run:  python src/rebuild_index.py            (everything)
      python src/rebuild_index.py --skip-extract   (reuse data/extracted/)
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["extract.py", "chunk_regulations.py", "check_chunks.py", "embed_chunks.py"]

skip = "--skip-extract" in sys.argv
for script in STEPS:
    if skip and script == "extract.py":
        continue
    print(f"\n=== {script} ===", flush=True)
    result = subprocess.run([sys.executable, str(SRC / script)])
    if result.returncode != 0:
        sys.exit(f"{script} failed: fix it before continuing")
print("\nindex rebuilt")
