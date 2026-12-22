"""Step 1: PDF -> cleaned markdown (one file per PDF) + extraction report.

Run:  python src/extract.py            (all included files in manifest.csv)
      python src/extract.py si81_p4_insurance.pdf   (one file)
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf4llm

ROOT = Path(__file__).resolve().parent.parent  # project root (src/ is one level down)
DATA = ROOT / "data"
PDF_DIR = DATA / "raw"                  # all source PDFs
OUT = DATA / "extracted"
MANIFEST = DATA / "manifest.csv"
REPORT = DATA / "reports" / "extraction_report.csv"
WEB_FAMILIES = {"si80", "si81"}  # Central Bank web printouts (need junk stripping)

# Pages with no citable content (cover, table of contents, blank, back cover).
# Checked by eye; page numbers are PDF page numbers (1-based).
DROP_PAGES = {
    "cpc_guidance_general.pdf": {1, 2, 3, 66},
    "cpc_guidance_securing_interests.pdf": {1, 32},
    "cgr_insurance_2015.pdf": {1, 2, 48, 49},
}

# Running headers the repeated-line detector misses (only on some pages)
NATIVE_JUNK = [re.compile(p, re.I) for p in (
    r"Page \d+",
    r"Guidance on Securing Customers.? Interests Central Bank of Ireland",
)]

# ---------- junk patterns (matched against a line with markdown removed) ----------
WEB_JUNK = [
    r"\d{1,2}/\d{1,2}/\d{2,4},? \d{1,2}:\d{2}(:\d{2})? ?[AP]M",  # print timestamp
    r".+\| Central Bank of Ireland",                              # browser tab title
    r"https?://\S+",                                              # page URL footer
    r"\d+ ?/ ?\d+",                                               # "3/16" page counter
    r".*cookie.*",                                                # cookie banner text
]
WEB_JUNK = [re.compile(p, re.I) for p in WEB_JUNK]

# "G: GEN (PDF 1.07MB)" link labels in the web printouts: web clutter, deleted
GUIDANCE_LABEL = re.compile(r"G: ?([A-Z]+) \(PDF [\d.]+ ?[KM]B\),? ?")


def plain(line: str) -> str:
    """Strip markdown/HTML decoration so patterns see only the words."""
    return re.sub(r"[*_#>`]|</?mark>|<br>", "", line).strip()


def extract_pages(pdf: Path):
    """Return [(page_no, markdown)], page_no is 1-based."""
    chunks = pymupdf4llm.to_markdown(str(pdf), page_chunks=True)
    return [(i + 1, c["text"]) for i, c in enumerate(chunks)]


def repeated_lines(pages, edge=4, share=0.4):
    """Find header/footer lines: same text (digits ignored) near the page
    edges on at least `share` of the pages."""
    if len(pages) < 5:
        return set()
    count = Counter()
    for _, text in pages:
        lines = [plain(l) for l in text.splitlines() if plain(l)]
        for l in set(lines[:edge] + lines[-edge:]):
            count[re.sub(r"\d+", "#", l.lower())] += 1
    return {k for k, n in count.items() if n >= share * len(pages)}


def clean_page(text, family, repeated, stats):
    out = []
    lines = [l for l in text.splitlines()]
    nonblank = [i for i, l in enumerate(lines) if plain(l)]
    edges = set(nonblank[:4] + nonblank[-4:])  # only edge lines can be headers/footers
    for i, line in enumerate(lines):
        p = plain(line)
        if family in WEB_FAMILIES and p and any(r.fullmatch(p) for r in WEB_JUNK):
            stats["web_junk"] += 1
            continue
        if family not in WEB_FAMILIES and p and any(r.fullmatch(p) for r in NATIVE_JUNK):
            stats["header_footer"] += 1
            continue
        if i in edges and re.sub(r"\d+", "#", p.lower()) in repeated:
            stats["header_footer"] += 1
            continue
        line = re.sub(r"</?mark>", "", line)
        line = re.sub(r"\.{4,}", " ", line)  # table-of-contents dot leaders
        out.append(line)
    return "\n".join(out)


def clean_text(text, stats):
    # rejoin words split by a line-break hyphen ("insur-\nance")
    text, n = re.subn(r"([a-z])-\n([a-z])", r"\1\2", text)
    stats["hyphen_joins"] += n
    # bullet marker alone on a line -> attach to the text that follows
    text, n = re.subn(r"^([ \t]*)[-•●▪][ \t]*\n+[ \t]*(?=\S)", r"\1- ", text, flags=re.M)
    stats["bullet_fixes"] += n
    # web printouts: drop the "Navigating the Regulations" block before Part 1
    text = re.sub(r"^#+ \*\*Navigating the Regulations\*\*.*?(?=^#+ \*\*Part )", "", text, flags=re.S | re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def process(row):
    pdf = PDF_DIR / row["file"]
    family = row["source_family"]
    stats = Counter()
    pages = extract_pages(pdf)
    repeated = repeated_lines(pages)

    parts, page_chars = [], []
    dropped = DROP_PAGES.get(row["file"], set())
    for no, text in pages:
        if no in dropped:
            continue
        text = GUIDANCE_LABEL.sub("", text)
        text = clean_page(text, family, repeated, stats)
        page_chars.append((no, len(text.strip())))
        parts.append(f"<!-- page {no} -->\n{text}")  # page marker survives into chunking

    body = clean_text("\n\n".join(parts), stats)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{pdf.stem}.md").write_text(body, encoding="utf-8")

    return {
        "file": row["file"], "pages": len(pages), "dropped_pages": sorted(dropped), "chars": len(body),
        "avg_chars_per_page": len(body) // max(len(pages), 1),
        # pages with almost no text suggest a scanned or failed page
        "low_text_pages": [no for no, c in page_chars if c < 200],
        "replacement_chars": body.count("�"),  # garble check
        "removed_web_junk": stats["web_junk"], "removed_header_footer": stats["header_footer"],
        "hyphen_joins": stats["hyphen_joins"], "bullet_fixes": stats["bullet_fixes"],
    }


def main():
    with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["include"].strip().lower() == "true"]
    if len(sys.argv) > 1:
        rows = [r for r in rows if r["file"] in sys.argv[1:]]

    report = []
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    for row in rows:
        print("extracting", row["file"], flush=True)
        report.append(process(row))

    with open(REPORT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=report[0].keys())
        w.writeheader()
        w.writerows(report)
    for r in report:
        print(r)


if __name__ == "__main__":
    main()
