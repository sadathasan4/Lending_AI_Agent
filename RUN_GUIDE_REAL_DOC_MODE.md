# Real Document Mode (Add-on)

This add-on enables the demo to read **real sample documents** from:
- `langgraph_demo/data/documents/`
- `crewai_demo/data/documents/`

## 1) Put sample files
Place a few small files (best for classroom):
- `payslip.pdf` (text-based PDF preferred)
- `bank_statement.pdf` (text-based PDF preferred)
- `bureau_report.pdf` (text-based PDF preferred)
- or images: `payslip.jpg`, `statement.png`

## 2) Set environment variables
Create `.env` (copy from `.env.example`) and set:

```
OPENAI_API_KEY=sk-...
DOC_MODE=real
# Optional (needed for image extraction):
OPENAI_VISION_MODEL=gpt-4o-mini
```

## 3) Run LangGraph
```
cd langgraph_demo
pip install -r requirements.txt
python -m src.run --input "Income 80000 in Dhaka, want 5 lac loan" --doc-mode real
```

## 4) Run CrewAI
```
cd crewai_demo
pip install -r requirements.txt
python -m src.run --input "Shop owner in Gazipur, need 3 lac inventory loan" --doc-mode real
```

## Notes
- **Text PDFs** are extracted locally via PyPDF.
- **Scanned PDFs** often have no embedded text; for this demo, convert key pages to PNG/JPG.
- **Images** require `OPENAI_VISION_MODEL`.


## Scanned PDF Auto-Render (Optional Enhancement)
If you drop a **scanned PDF** (no embedded text), the demo will:
1) Detect empty text extraction
2) Render the first N pages to PNG using **PyMuPDF**
3) If `OPENAI_VISION_MODEL` is set, extract text from those rendered images via OpenAI Vision

Defaults:
- `PDF_RENDER_MAX_PAGES=3`
- `PDF_RENDER_DPI=150`

You can override in `.env`:
```
PDF_RENDER_MAX_PAGES=4
PDF_RENDER_DPI=180
```
Rendered images are saved to:
- `data/documents/.cache_rendered/`
