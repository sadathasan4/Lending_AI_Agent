# Streamlit App (KB Builder + Loan Application)

Run:
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Tabs:
- **KB Builder (RAG)**: upload PDFs → build FAISS index → test retrieval
- **Loan Application**: fill form, upload docs, run multi-agent workflow (LangGraph or CrewAI)

Notes:
- For scanned PDFs/images, set `OPENAI_VISION_MODEL` in `.env`.


## Teacher Tool: Reset Classroom
Use the **Reset Classroom** button in the sidebar to clear:
- `data/documents/`
- `data/kb_docs/`
- `data/kb_index/`
- and `data/documents/.cache_rendered/`


## Explainable JSON Decision Output
The Manager Agent returns strict JSON (decision, confidence, reasons, evidence, calculations, policy checks).
Streamlit renders these sections and provides download buttons.
