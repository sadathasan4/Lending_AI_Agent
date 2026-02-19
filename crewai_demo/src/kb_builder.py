"""KB Builder utilities (used by make_kb.py and Streamlit).

Builds a FAISS index from PDFs/images in data/kb_docs/.
- Text PDFs: PyPDF extraction
- Scanned PDFs: auto-render to images (PyMuPDF) + optional Vision extraction
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .doc_extractor import load_documents


def chunk_text(text: str, chunk_chars: int = 1200, overlap: int = 150) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    chunks: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = min(i + chunk_chars, n)
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(chunk)
        if j == n:
            break
        i = max(0, j - overlap)
    return chunks


def embed_texts(texts: List[str], model: str) -> np.ndarray:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    if not client.api_key:
        raise RuntimeError("OPENAI_API_KEY missing. Set it in .env or environment variables.")

    vecs = []
    batch = 64
    for i in range(0, len(texts), batch):
        sub = texts[i:i+batch]
        resp = client.embeddings.create(model=model, input=sub)
        vecs.extend([d.embedding for d in resp.data])
    return np.array(vecs, dtype="float32")


def build_kb_index(
    docs_dir: str | Path = "data/kb_docs",
    out_dir: str | Path = "data/kb_index",
    max_files: int = 200,
    max_pages_per_pdf: int = 20,
    chunk_chars: int = 1200,
    overlap: int = 150,
    embedding_model: str = "text-embedding-3-small",
) -> Dict[str, Any]:
    """Build FAISS index and write to out_dir.

    Returns summary dict.
    """
    docs_dir = Path(docs_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = load_documents(docs_dir, max_files=max_files, max_pages_per_pdf=max_pages_per_pdf)
    if not docs:
        return {"ok": False, "error": "No documents found in data/kb_docs/."}

    texts: List[str] = []
    metas: List[Dict[str, Any]] = []

    for d in docs:
        chunks = chunk_text(d.text, chunk_chars=chunk_chars, overlap=overlap)
        for k, c in enumerate(chunks):
            texts.append(c)
            metas.append({"source_file": d.filename, "kind": d.kind, "chunk": k})

    if not texts:
        return {"ok": False, "error": "No extractable text found. If PDFs are scanned, set OPENAI_VISION_MODEL and re-run."}

    X = embed_texts(texts, model=embedding_model)

    import faiss  # faiss-cpu

    dim = X.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(X)
    index.add(X)

    faiss.write_index(index, str(out_dir / "faiss.index"))
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"metas": metas, "texts": texts, "embedding_model": embedding_model}, f, ensure_ascii=False, indent=2)

    return {
        "ok": True,
        "chunks": len(texts),
        "files": sorted({m["source_file"] for m in metas}),
        "embedding_model": embedding_model,
        "out_dir": str(out_dir),
    }
