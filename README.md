# RAG: Irish insurance compliance assistant

```
RAG/
├── data/
│   ├── raw/          source PDFs (input to extract.py)
│   ├── manifest.csv  metadata for every PDF
│   ├── extracted/    cleaned markdown, one per PDF   (extract.py output)
│   ├── chunks/       chunks.jsonl, sample_20.md, token_hist.png (chunk_regulations.py / check_chunks.py output)
│   └── reports/      extraction_report.csv
├── src/              extract.py, chunk_regulations.py, check_chunks.py, compare_pdfplumber.py
├── docs/             pipeline notes; chunking/ has the chunking basics and strategy
├── requirements.txt
└── .venv/
```

Run from the project root:
```
python src/extract.py
python src/chunk_regulations.py
python src/check_chunks.py
```
