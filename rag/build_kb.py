"""
ChainWise AI - knowledge base builder (RAG part, Apolline).

Turns the PDFs listed in metadata/documents.csv into:
    metadata/chunks.csv        one row per passage, with title / page / url
    vector_index/index.faiss   FAISS index of the passage embeddings
    vector_index/config.json   settings that rag.py needs to read the index

The functions are called step by step from build_knowledge_base.ipynb.
Every path is relative to the rag/ folder.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

RAG_DIR = Path(__file__).resolve().parent
DOCS_CSV = RAG_DIR / "metadata" / "documents.csv"
DOCS_DIR = RAG_DIR / "documents"
CHUNKS_CSV = RAG_DIR / "metadata" / "chunks.csv"
INDEX_DIR = RAG_DIR / "vector_index"
INDEX_FILE = INDEX_DIR / "index.faiss"
CONFIG_FILE = INDEX_DIR / "config.json"

# bge-small accepts 512 tokens (all-MiniLM-L6-v2 stops at 256, which would
# silently cut our passages in half). 384-dimensional vectors, small enough
# for a free Hugging Face Space.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# bge v1.5 recommends this prefix for short search queries (not for passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CHUNK_WORDS = 300      # about 400 tokens, below the 512-token limit
OVERLAP_WORDS = 60     # 20 % overlap so an idea cut in two is still found
MIN_CHUNK_WORDS = 40   # smaller pieces are mostly titles or captions

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*",
}


# --------------------------------------------------------------------------
# Step 1 - download
# --------------------------------------------------------------------------
def load_documents() -> pd.DataFrame:
    return pd.read_csv(DOCS_CSV, dtype=str).fillna("")


def is_pdf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def download_all(timeout: int = 90) -> pd.DataFrame:
    """Try to download every PDF that has a pdf_url. Never overwrites a good file.

    Returns a table with one status per document so you can see what is
    missing and download it by hand.
    """
    import requests

    DOCS_DIR.mkdir(exist_ok=True)
    rows = []
    for _, d in load_documents().iterrows():
        target = DOCS_DIR / d.filename
        if is_pdf(target):
            rows.append((d.doc_id, d.filename, "already there"))
            continue
        if not d.pdf_url:
            rows.append((d.doc_id, d.filename, "MANUAL: no direct link, use source_page"))
            continue
        try:
            r = requests.get(d.pdf_url, headers=BROWSER_HEADERS, timeout=timeout)
            if r.status_code == 200 and r.content[:5] == b"%PDF-":
                target.write_bytes(r.content)
                rows.append((d.doc_id, d.filename, f"ok ({len(r.content) / 1e6:.1f} MB)"))
            else:
                rows.append((d.doc_id, d.filename, f"MANUAL: HTTP {r.status_code}, not a PDF"))
        except Exception as e:  # network errors, timeouts
            rows.append((d.doc_id, d.filename, f"MANUAL: {type(e).__name__}"))
    return pd.DataFrame(rows, columns=["doc_id", "filename", "status"])


def missing_documents() -> pd.DataFrame:
    docs = load_documents()
    mask = [not is_pdf(DOCS_DIR / f) for f in docs.filename]
    return docs.loc[mask, ["doc_id", "filename", "source_page"]]


# --------------------------------------------------------------------------
# Step 2 - extract and clean the text, page by page
# --------------------------------------------------------------------------
_YEAR = re.compile(r"\b(19|20)\d{2}\b")
_DOT_LEADERS = re.compile(r"\.{6,}|(\. ){5,}")
_REF_HEADING = re.compile(r"^\s*(references|bibliography|endnotes|works cited|notes)\s*$", re.I | re.M)


def _norm_line(line: str) -> str:
    """Line used to spot running headers/footers: digits removed, lower case."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _looks_like_references(text: str) -> bool:
    head = text[:300]
    return bool(_REF_HEADING.search(head)) and len(_YEAR.findall(text)) > 15


def _looks_like_toc(text: str) -> bool:
    return len(_DOT_LEADERS.findall(text)) >= 5


def extract_pages(verbose: bool = True) -> pd.DataFrame:
    """Return one row per useful page: doc_id, page (1-based), text."""
    import pymupdf

    rows = []
    for _, d in load_documents().iterrows():
        path = DOCS_DIR / d.filename
        if not is_pdf(path):
            if verbose:
                print(f"  skipped {d.doc_id}: PDF missing")
            continue
        pdf = pymupdf.open(path)
        page_lines = [p.get_text().splitlines() for p in pdf]
        n_pages = len(page_lines)

        # Lines repeated on many pages are running headers / footers.
        counts = Counter()
        for lines in page_lines:
            counts.update({_norm_line(l) for l in lines if l.strip()})
        threshold = max(3, int(0.3 * n_pages))
        repeated = {l for l, c in counts.items() if c >= threshold and len(l) < 120}

        kept = dropped = 0
        for i, lines in enumerate(page_lines):
            clean = [l for l in lines if l.strip() and _norm_line(l) not in repeated]
            text = "\n".join(clean)
            if _looks_like_toc(text) or _looks_like_references(text):
                dropped += 1
                continue
            text = re.sub(r"-\n(?=[a-z])", "", text)   # words cut by a hyphen
            text = re.sub(r"\s+", " ", text).strip()
            if len(text.split()) < MIN_CHUNK_WORDS:
                dropped += 1
                continue
            rows.append({"doc_id": d.doc_id, "page": i + 1, "text": text})
            kept += 1
        if verbose:
            print(f"  {d.doc_id}: {n_pages} pages, {kept} kept, {dropped} dropped "
                  f"(cover, contents, references, blank)")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Step 3 - chunks
# --------------------------------------------------------------------------
def split_words(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS):
    words = text.split()
    if len(words) <= size:
        yield " ".join(words)
        return
    step = size - overlap
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if len(piece) >= MIN_CHUNK_WORDS:
            yield " ".join(piece)
        if start + size >= len(words):
            break


def make_chunks(pages: pd.DataFrame) -> pd.DataFrame:
    """Chunks never cross a page, so every citation can give an exact page."""
    docs = load_documents()[["doc_id", "title", "organisation", "year", "source_page", "licence"]]
    rows = []
    for _, p in pages.iterrows():
        for piece in split_words(p.text):
            rows.append({"doc_id": p.doc_id, "page": int(p.page), "text": piece})
    chunks = pd.DataFrame(rows).merge(docs, on="doc_id", how="left")
    chunks = chunks.rename(columns={"source_page": "url"})
    chunks.insert(0, "chunk_id", range(len(chunks)))
    return chunks


# --------------------------------------------------------------------------
# Step 4 - embeddings and FAISS index
# --------------------------------------------------------------------------
def get_embedder(model_name: str = EMBEDDING_MODEL):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def build_index(chunks: pd.DataFrame, embedder=None, batch_size: int = 64):
    import faiss
    import numpy as np

    embedder = embedder or get_embedder()
    vectors = embedder.encode(
        chunks["text"].tolist(),
        batch_size=batch_size,
        normalize_embeddings=True,   # cosine similarity = inner product
        show_progress_bar=True,
    )
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_all(chunks: pd.DataFrame, index, threshold: float | None = None, extra: dict | None = None):
    import faiss

    INDEX_DIR.mkdir(exist_ok=True)
    chunks.to_csv(CHUNKS_CSV, index=False)
    faiss.write_index(index, str(INDEX_FILE))
    config = {
        "embedding_model": EMBEDDING_MODEL,
        "query_prefix": QUERY_PREFIX,
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "n_chunks": int(len(chunks)),
        "n_documents": int(chunks["doc_id"].nunique()),
        "similarity_threshold": threshold,
    }
    if extra:
        config.update(extra)
    CONFIG_FILE.write_text(json.dumps(config, indent=2))
    return config


# --------------------------------------------------------------------------
# Step 6 - choose the refusal threshold
# --------------------------------------------------------------------------
def choose_threshold(answerable_scores, unanswerable_scores):
    """Threshold that best separates the two groups of calibration questions.

    Tries every midpoint between observed scores and keeps the one with the
    fewest mistakes. On a tie, keeps the lower threshold (refusing a question
    the documents can answer costs less trust than a wrong answer, but we do
    not want the assistant to refuse everything either).
    """
    a = sorted(answerable_scores)
    u = sorted(unanswerable_scores)
    if u[-1] < a[0]:
        # The two groups do not overlap: take the middle of the gap.
        return round((u[-1] + a[0]) / 2, 3), 0
    values = sorted(set(a + u))
    candidates = [(x + y) / 2 for x, y in zip(values, values[1:])] or values
    best = None
    for t in candidates:
        errors = sum(s < t for s in a) + sum(s >= t for s in u)
        if best is None or errors < best[1]:
            best = (t, errors)
    return round(best[0], 3), best[1]
