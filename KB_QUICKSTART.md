# KB Quickstart (End-to-End RAG for Class)

## 1) Drop PDFs
Put your PDFs here:
- `langgraph_demo/data/kb_docs/`
- `crewai_demo/data/kb_docs/`

Example files:
- `BB_circular.pdf`
- `product_policy.pdf`
- `faq.pdf`

## 2) Build index
Inside each project folder:
```bash
python make_kb.py
```

This creates:
- `data/kb_index/faiss.index`
- `data/kb_index/meta.json`

## 3) Run the demo (Agentic RAG)
The Policy RAG agent will now retrieve from the index automatically.
