"""Print one page extracted by pymupdf4llm and by pdfplumber, for a by-eye comparison.

Run:  python src/compare_pdfplumber.py cpc_guidance_general.pdf 10
"""
import sys
from pathlib import Path

import pdfplumber
import pymupdf4llm

sys.stdout.reconfigure(encoding="utf-8")
pdf, page = str(Path(__file__).resolve().parent.parent / "data" / "raw" / sys.argv[1]), int(sys.argv[2])  # page is 1-based

md = pymupdf4llm.to_markdown(pdf, pages=[page - 1])
with pdfplumber.open(pdf) as doc:
    plain = doc.pages[page - 1].extract_text()

print("=== pymupdf4llm (keeps headings, bullets, tables as markdown) ===")
print(md[:2500])
print("\n=== pdfplumber (plain text, no structure) ===")
print((plain or "")[:2500])
