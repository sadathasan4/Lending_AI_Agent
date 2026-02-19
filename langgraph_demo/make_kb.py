from __future__ import annotations

import os
from dotenv import load_dotenv

from src.kb_builder import build_kb_index


def main():
    load_dotenv()

    chunk_chars = int(os.environ.get("KB_CHUNK_CHARS", "1200"))
    overlap = int(os.environ.get("KB_CHUNK_OVERLAP", "150"))
    emb_model = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()

    result = build_kb_index(
        docs_dir="data/kb_docs",
        out_dir="data/kb_index",
        chunk_chars=chunk_chars,
        overlap=overlap,
        embedding_model=emb_model,
    )

    if not result.get("ok"):
        print("❌ KB build failed:", result.get("error"))
        return

    print("✅ KB index built!")
    print(" - data/kb_index/faiss.index")
    print(" - data/kb_index/meta.json")
    print(f" - chunks: {result.get('chunks')} | files: {len(result.get('files', []))}")


if __name__ == "__main__":
    main()
