"""Step 2 (regulations only): structure-aware chunking of S.I. 80/2025 and S.I. 81/2025.

Reads  data/extracted/<file>.md  (output of extract.py) and data/manifest.csv
Writes data/chunks/chunks.jsonl  (one chunk per line: header, body, text, metadata)

Run:  python src/chunk_regulations.py
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import tiktoken
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IN_DIR = DATA / "extracted"
OUT_DIR = DATA / "chunks"
MANIFEST = DATA / "manifest.csv"

INSTRUMENT = {"si80": "S.I. 80/2025", "si81": "S.I. 81/2025"}

# ---- size settings (tokens, counted with tiktoken) ----
KEEP_WHOLE_TOKENS = 600   # a regulation up to this size stays one chunk
SPLIT_TARGET_TOKENS = 400  # longer ones are cut into pieces of about this size
OVERLAP_TOKENS = 50        # overlap between pieces of the SAME regulation only
MIN_TAIL_TOKENS = 60       # a shorter last piece is folded into the previous one

ENC = tiktoken.get_encoding("cl100k_base")


def n_tokens(text: str) -> int:
    return len(ENC.encode(text))


PAGE_RE = re.compile(r"<!-- page (\d+) -->")
REG_RE = re.compile(r"(\d+)\.\s*(.*)")  # "311. Permitted payments ..." -> number, title
FOOTNOTE_RE = re.compile(r"\d+\. .*↑\s*")

# Stage A splitter: cuts at headings and records the heading path as metadata.
# Part is mapped to level 1 and Chapter to level 2 (see normalise) so that a
# Chapter heading does not overwrite its Part in the metadata.
MD_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "part"), ("##", "chapter"), ("###", "regulation")],
    strip_headers=True,
)

# Stage B splitter: only used for regulations longer than KEEP_WHOLE_TOKENS.
# Separators go from coarse to fine; the first one keeps a numbered
# sub-regulation "(3) ..." together with its own (a), (b) list items.
SIZE_SPLITTER = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=SPLIT_TARGET_TOKENS,
    chunk_overlap=OVERLAP_TOKENS,
    separators=[r"\n\n(?=\(\d+\))", r"\n\n", r"\n", r"(?<=[.;:]) ", " ", ""],
    is_separator_regex=True,
)


def normalise(text: str) -> str:
    """Remove web-page leftovers and make the heading levels usable."""
    out, prev_was_footnote = [], False
    for line in text.splitlines():
        # '####' lines in these files are empty or link labels ("G: VC (PDF ...)"): drop them
        if re.fullmatch(r"#{4,}\s*(G: ?[A-Z]+ \(PDF .*\))?\s*", line):
            continue
        line = re.sub(r"^#{4,}\s+", "", line)  # any other '####' line is plain text
        # constant title lines at the top of every file add nothing
        if line.startswith("# **Consumer Protection Code") or re.fullmatch(r"\*\*Central Bank .*Regulations 2025\*\*\s*", line):
            continue
        if line.strip() and re.fullmatch(r"[\s,.;]+", line):
            continue  # stray punctuation left behind by a removed link label
        line = re.sub(r"^## (\*\*Part )", r"# \1", line)
        # a few regulations (16, 32, 125) are bold text instead of '###' headings in the source
        if re.fullmatch(r"\*\*\d+\..*\*\*\s*", line):
            line = "### " + line
        # footnotes ("1. OJ L 337 ... ↑") sit at the end of a file: give them their own section
        # so they are not glued onto the last regulation
        if FOOTNOTE_RE.fullmatch(line) and not prev_was_footnote:
            out += ["### **Footnotes**", ""]
        if line.strip():
            prev_was_footnote = bool(FOOTNOTE_RE.fullmatch(line))
        out.append(line)
    return "\n".join(out)


def clean_heading(h: str) -> str:
    return re.sub(r"\s+", " ", (h or "").replace("*", "")).strip()


def strip_pages(content: str, current_page: int):
    """Remove <!-- page N --> markers. Returns (text, breaks, page_now).

    `breaks` is a list of (character offset in text, page) so that any position
    in the text can be mapped back to its page. A marker only counts if text
    follows it inside this section; a marker at the very end belongs to the
    next section (page_now carries it forward). A sentence that runs over a
    page break is joined back together.
    """
    parts = PAGE_RE.split(content)  # [text, page, text, page, text ...]
    segments = [(current_page, parts[0])]
    for i in range(1, len(parts), 2):
        current_page = int(parts[i])
        segments.append((current_page, parts[i + 1]))

    text, breaks = "", []
    for page, seg in segments:
        seg = re.sub(r"\n{3,}", "\n\n", seg.strip())
        if not seg:
            continue
        if text:
            text += " " if re.search(r"[a-z,]$", text) and re.match(r"[a-z]", seg) else "\n\n"
        breaks.append((len(text), page))
        text += seg
    return text, breaks, current_page


def page_at(breaks, offset: int):
    page = breaks[0][1]
    for start, p in breaks:
        if start <= offset:
            page = p
    return page


def piece_pages(body: str, piece: str, breaks):
    """First and last page of one piece, found by locating it inside the full body."""
    start = body.find(piece[:60])
    end = body.find(piece[-60:], max(start, 0))
    if start < 0 or end < 0:  # should not happen; fall back to the whole section's range
        return page_at(breaks, 0), page_at(breaks, len(body))
    return page_at(breaks, start), page_at(breaks, end + len(piece[-60:]) - 1)


def split_body(body: str) -> list[str]:
    """Stage B: keep a regulation whole if it fits, otherwise cut it into pieces."""
    if n_tokens(body) <= KEEP_WHOLE_TOKENS:
        return [body]
    pieces = SIZE_SPLITTER.split_text(body)
    # a tiny last piece is mostly overlap text: fold it back into the previous piece
    if len(pieces) > 1 and n_tokens(pieces[-1]) < MIN_TAIL_TOKENS:
        pieces[-2] = pieces[-2] + "\n\n" + pieces.pop()
    return pieces


def chunk_file(row: dict) -> list[dict]:
    stem = Path(row["file"]).stem
    family = row["source_family"]
    text = normalise((IN_DIR / f"{stem}.md").read_text(encoding="utf-8"))

    chunks, page = [], 1
    for sec in MD_SPLITTER.split_text(text):
        # the splitter joins paragraphs with "  \n"; turn that back into a blank line
        content = sec.page_content.replace("  \n", "\n\n")
        body, breaks, page = strip_pages(content, page)
        if not body:
            continue  # e.g. a section that only held a page marker

        meta = sec.metadata
        part = clean_heading(meta.get("part"))
        chapter = clean_heading(meta.get("chapter"))
        heading = clean_heading(meta.get("regulation"))

        reg_no = reg_title = None
        if heading and (m := REG_RE.match(heading)):
            reg_no, reg_title = int(m.group(1)), m.group(2)
        has_guidance = bool(reg_title and reg_title.endswith("(G)"))  # "(G)" = guidance exists
        if reg_title:
            reg_title = re.sub(r"\s*\(G\)$", "", reg_title)

        if reg_no is not None:
            section_type, section_id = "regulation", f"reg-{reg_no}"
        elif heading == "Footnotes":
            section_type, section_id = "footnotes", "footnotes"
        elif chapter == "Explanatory Note":
            section_type, section_id = "explanatory_note", "explanatory-note"
        elif chapter:
            section_type, section_id = "chapter_intro", re.sub(r"\W+", "-", chapter.lower()).strip("-")
        else:
            section_type, section_id = "preamble", "preamble"

        pieces = split_body(body)
        for i, piece in enumerate(pieces, start=1):
            # context header: embedded together with the body, so the chunk carries its location
            crumbs = [INSTRUMENT[family], part, chapter,
                      f"Regulation {reg_no}. {reg_title}" if reg_no is not None else
                      "Footnotes" if section_type == "footnotes" else ""]
            header = " > ".join(c for c in crumbs if c)
            if len(pieces) > 1:
                header += f" (part {i}/{len(pieces)})"
            full_text = f"{header}\n\n{piece}"
            p_first, p_last = piece_pages(body, piece, breaks)
            chunks.append({
                "chunk_id": f"{stem}:{section_id}:{i:02d}",
                "doc_id": stem,
                "source_family": family,
                "instrument": INSTRUMENT[family],
                "section_type": section_type,
                "part": part,
                "chapter": chapter,
                "regulation_number": reg_no,
                "regulation_title": reg_title,
                "has_guidance": has_guidance,
                "piece": i,
                "n_pieces": len(pieces),
                "page_start": p_first,
                "page_end": p_last,
                "effective_date": row["effective_date"],
                "version_note": row["version_note"],
                "applies_to": row["applies_to"],
                "status": row["status"],
                "source_url": row["source_url"],
                "header": header,
                "body": piece,
                "text": full_text,
                "tokens": n_tokens(full_text),
            })
    return chunks


def load_rows() -> list[dict]:
    with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f)
                if r["include"].strip().lower() == "true" and r["source_family"] in INSTRUMENT]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = []
    for row in load_rows():
        file_chunks = chunk_file(row)
        all_chunks += file_chunks
        print(f"{row['file']}: {len(file_chunks)} chunks")

    ids = Counter(c["chunk_id"] for c in all_chunks)
    dupes = [i for i, n in ids.items() if n > 1]
    assert not dupes, f"duplicate chunk ids: {dupes[:5]}"  # IDs must be unique: evaluation relies on them

    with open(OUT_DIR / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"total {len(all_chunks)} chunks -> {OUT_DIR / 'chunks.jsonl'}")


if __name__ == "__main__":
    main()
