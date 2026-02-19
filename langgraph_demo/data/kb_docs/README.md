# Knowledge Base Documents (RAG)

Drop **PDFs** (policies, circulars, FAQs) into this folder, then rebuild the vector index:

```bash
python make_kb.py
```

Output index will be created at:
- `data/kb_index/faiss.index`
- `data/kb_index/meta.json`

Notes:
- Text-based PDFs work best.
- Scanned PDFs are supported via the **auto-render + vision** pipeline if you set:
  `OPENAI_VISION_MODEL` in `.env` (see `src/doc_extractor.py`).
