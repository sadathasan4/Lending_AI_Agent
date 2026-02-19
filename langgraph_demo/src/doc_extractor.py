"""Real Document Mode (optional) — with scanned PDF auto-render.

Classroom-friendly approach:
- Text PDFs: extract locally using PyPDF (fast, zero OCR dependencies)
- Scanned PDFs (no embedded text): auto-render first N pages to images using PyMuPDF,
  then optionally extract via OpenAI Vision.
- Images: optional OpenAI Vision extraction.

Enable:
1) Put files in: data/documents/
2) Set DOC_MODE=real in .env (or pass --doc-mode real)
3) (Optional, needed for images/scanned PDFs) Set OPENAI_VISION_MODEL (e.g., gpt-4o-mini)

Optional env knobs:
- PDF_RENDER_MAX_PAGES=3   (default 3)
- PDF_RENDER_DPI=150       (default 150)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

from pypdf import PdfReader


@dataclass
class ExtractedDoc:
    filename: str
    text: str
    kind: str  # 'pdf-text', 'pdf-scanned-rendered', 'image-vision', 'unknown'


def _read_text_pdf(path: Path, max_pages: int = 6) -> str:
    reader = PdfReader(str(path))
    pages = reader.pages[:max_pages]
    parts = []
    for p in pages:
        parts.append(p.extract_text() or "")
    return "\n".join(parts).strip()


def _render_pdf_to_images(path: Path, out_dir: Path, max_pages: int, dpi: int) -> List[Path]:
    """Render first N pages of a PDF to PNG images using PyMuPDF (no external poppler)."""
    try:
        import fitz  # PyMuPDF
    except Exception as e:
        raise RuntimeError(
            "PyMuPDF (pymupdf) is not installed. Install it to enable scanned PDF rendering: pip install pymupdf"
        ) from e

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(path))
    img_paths: List[Path] = []

    # Convert DPI to scale. MuPDF default is 72 DPI.
    scale = dpi / 72.0
    mat = fitz.Matrix(scale, scale)

    for i in range(min(max_pages, doc.page_count)):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img_path = out_dir / f"{path.stem}_page_{i+1}.png"
        pix.save(str(img_path))
        img_paths.append(img_path)

    doc.close()
    return img_paths


def _openai_vision_extract_image(path: Path, model: str) -> str:
    """Extract text from an image using OpenAI Vision."""
    from openai import OpenAI
    import base64

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    if not client.api_key:
        raise RuntimeError("OPENAI_API_KEY missing. Set it in .env or environment variables.")

    mime = "image/png"
    if path.suffix.lower() in [".jpg", ".jpeg"]:
        mime = "image/jpeg"

    data_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    image_url = f"data:{mime};base64,{data_b64}"

    prompt = (
        "You are an OCR assistant. Extract all readable text from this document image. "
        "Preserve numbers, headings, and tabular content as plain text."
    )

    resp = client.responses.create(
        model=model,
        input=[{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": image_url},
            ],
        }],
    )
    return (resp.output_text or "").strip()


def _openai_vision_extract_pdf_pages(img_paths: List[Path], model: str) -> str:
    parts = []
    for p in img_paths:
        txt = _openai_vision_extract_image(p, model=model)
        if txt:
            parts.append(f"[PAGE {p.name}]\n{txt}")
    return "\n\n".join(parts).strip()


def load_documents(
    docs_dir: str | Path = "data/documents",
    max_files: int = 5,
    max_pages_per_pdf: int = 6,
) -> List[ExtractedDoc]:
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        return []

    files = sorted([p for p in docs_path.iterdir() if p.is_file()])[:max_files]
    out: List[ExtractedDoc] = []

    vision_model = os.environ.get("OPENAI_VISION_MODEL", "").strip()
    render_max_pages = int(os.environ.get("PDF_RENDER_MAX_PAGES", "3"))
    render_dpi = int(os.environ.get("PDF_RENDER_DPI", "150"))

    cache_dir = docs_path / ".cache_rendered"

    for f in files:
        suf = f.suffix.lower()
        if suf == ".pdf":
            text = _read_text_pdf(f, max_pages=max_pages_per_pdf)
            if text:
                out.append(ExtractedDoc(filename=f.name, text=text, kind="pdf-text"))
            else:
                # scanned PDF: render pages -> optionally vision extract
                try:
                    img_paths = _render_pdf_to_images(
                        f,
                        out_dir=cache_dir,
                        max_pages=render_max_pages,
                        dpi=render_dpi,
                    )
                except Exception as e:
                    out.append(ExtractedDoc(
                        filename=f.name,
                        text=f"(Scanned PDF detected, but could not render pages: {e})",
                        kind="unknown",
                    ))
                    continue

                if not vision_model:
                    out.append(ExtractedDoc(
                        filename=f.name,
                        text=(
                            f"(Scanned PDF detected. Rendered {len(img_paths)} page(s) to {cache_dir}. "
                            "Set OPENAI_VISION_MODEL to extract text from the rendered images.)"
                        ),
                        kind="pdf-scanned-rendered",
                    ))
                else:
                    extracted = _openai_vision_extract_pdf_pages(img_paths, model=vision_model)
                    out.append(ExtractedDoc(
                        filename=f.name,
                        text=extracted or "(Vision extraction returned empty text.)",
                        kind="pdf-scanned-rendered",
                    ))

        elif suf in [".png", ".jpg", ".jpeg"]:
            if not vision_model:
                out.append(ExtractedDoc(
                    filename=f.name,
                    text="(Image provided but OPENAI_VISION_MODEL not set. Set it to enable vision extraction.)",
                    kind="unknown",
                ))
            else:
                out.append(ExtractedDoc(
                    filename=f.name,
                    text=_openai_vision_extract_image(f, model=vision_model),
                    kind="image-vision",
                ))
        else:
            out.append(ExtractedDoc(filename=f.name, text="(Unsupported file type for demo.)", kind="unknown"))

    return out


def format_docs_for_prompt(docs: List[ExtractedDoc], max_chars: int = 6000) -> str:
    if not docs:
        return ""
    chunks = []
    for d in docs:
        chunks.append(f"### FILE: {d.filename} (kind={d.kind})\n{d.text}\n")
    txt = "\n".join(chunks).strip()
    return txt[:max_chars]
