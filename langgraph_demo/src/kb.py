"""Minimal RAG utilities.

Behavior:
- If `data/kb_index/faiss.index` exists -> use it
- Else fallback to `data/policy_snippets.txt`

This keeps the classroom demo working out-of-the-box, while enabling
end-to-end: drop PDFs -> `python make_kb.py` -> agentic RAG.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np


def _load_fallback_snippets(path: Path) -> List[str]:
    if not path.exists():
        return []
    txt = path.read_text(encoding="utf-8")
    # split on blank lines
    parts = [p.strip() for p in txt.split("\n\n") if p.strip()]
    return parts


def _embed_query(text: str, model: str) -> np.ndarray:
    from openai import OpenAI
    import os

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    if not client.api_key:
        raise RuntimeError("OPENAI_API_KEY missing. Set it in .env or environment variables.")

    resp = client.embeddings.create(model=model, input=[text])
    v = np.array(resp.data[0].embedding, dtype="float32")
    return v


def retrieve(query: str, k: int = 5) -> List[Dict[str, Any]]:
    """Return list of {text, source_file, score, kind} items."""
    idx_path = Path("data/kb_index/faiss.index")
    meta_path = Path("data/kb_index/meta.json")

    if idx_path.exists() and meta_path.exists():
        import faiss

        index = faiss.read_index(str(idx_path))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        texts: List[str] = meta["texts"]
        metas: List[Dict[str, Any]] = meta["metas"]
        emb_model = meta.get("embedding_model", "text-embedding-3-small")

        q = _embed_query(query, model=emb_model).reshape(1, -1)
        faiss.normalize_L2(q)
        scores, ids = index.search(q, k)
        out = []
        for score, i in zip(scores[0].tolist(), ids[0].tolist()):
            if i < 0:
                continue
            m = metas[i]
            out.append({
                "text": texts[i],
                "score": float(score),
                "source_file": m.get("source_file", ""),
                "kind": m.get("kind", ""),
            })
        return out

    # fallback: simple keyword-ish retrieval from snippets
    snippets = _load_fallback_snippets(Path("data/policy_snippets.txt"))
    if not snippets:
        return []
    q = query.lower()
    scored = []
    for s in snippets:
        score = 0
        for token in set(q.split()):
            if token and token in s.lower():
                score += 1
        scored.append((score, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"text": s, "score": float(sc), "source_file": "policy_snippets.txt", "kind": "fallback"} for sc, s in scored[:k]]


def format_retrieval(items: List[Dict[str, Any]], max_chars: int = 2500) -> str:
    if not items:
        return ""
    parts = []
    for it in items:
        src = it.get("source_file", "kb")
        kind = it.get("kind", "")
        score = it.get("score", 0.0)
        parts.append(f"[{src} | {kind} | score={score:.3f}]\n{it.get('text','')}\n")
    txt = "\n".join(parts).strip()
    return txt[:max_chars]
