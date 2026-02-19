from __future__ import annotations

import os
from pathlib import Path
import json
from typing import Dict, Any, List

import streamlit as st
from dotenv import load_dotenv

from src.kb_builder import build_kb_index
from src.doc_extractor import load_documents, format_docs_for_prompt
from src.kb import retrieve, format_retrieval

# Runners (LangGraph vs CrewAI)
# We import lazily to avoid import errors if dependencies differ.

load_dotenv()

# ---------- Teacher Utilities ----------
def _safe_clear_folder(folder: Path, keep_readmes: bool = True) -> int:
    """Delete files within a folder. Returns count deleted."""
    if not folder.exists():
        return 0
    deleted = 0
    for p in folder.rglob("*"):
        if p.is_file():
            if keep_readmes and p.name.lower() in {"readme.md", "readme.txt"}:
                continue
            # Don't delete python/hidden cache in src; this is only called on data folders
            try:
                p.unlink()
                deleted += 1
            except Exception:
                pass
    # remove empty subdirs
    for d in sorted([d for d in folder.rglob("*") if d.is_dir()], key=lambda x: len(str(x)), reverse=True):
        try:
            if not any(d.iterdir()):
                d.rmdir()
        except Exception:
            pass
    return deleted


def reset_classroom() -> dict:
    """Clear data/documents, data/kb_docs, data/kb_index."""
    base = Path("data")
    documents = base / "documents"
    kb_docs = base / "kb_docs"
    kb_index = base / "kb_index"

    # ensure folders exist
    documents.mkdir(parents=True, exist_ok=True)
    kb_docs.mkdir(parents=True, exist_ok=True)
    kb_index.mkdir(parents=True, exist_ok=True)

    deleted_docs = _safe_clear_folder(documents, keep_readmes=True)
    deleted_kb_docs = _safe_clear_folder(kb_docs, keep_readmes=True)
    deleted_kb_index = _safe_clear_folder(kb_index, keep_readmes=False)  # delete index files always

    # also clear rendered cache under documents if present
    cache_rendered = documents / ".cache_rendered"
    deleted_cache = _safe_clear_folder(cache_rendered, keep_readmes=False)

    return {
        "deleted_documents_files": deleted_docs,
        "deleted_kb_docs_files": deleted_kb_docs,
        "deleted_kb_index_files": deleted_kb_index,
        "deleted_render_cache_files": deleted_cache,
    }


st.set_page_config(page_title="Agentic AI Demo — KB Builder + Loan App", layout="wide")

st.title("Agentic AI Classroom Demo")
st.caption("KB Builder (RAG) + Loan Application Interface (Multi-Agent workflow)")

# ---------- Sidebar: Environment status ----------
with st.sidebar:
    st.header("Settings")
    api_ok = bool(os.environ.get("OPENAI_API_KEY"))
    st.write("OPENAI_API_KEY:", "✅ Set" if api_ok else "❌ Missing")
    st.write("DOC_MODE:", os.environ.get("DOC_MODE", "mock"))
    st.write("OPENAI_VISION_MODEL:", os.environ.get("OPENAI_VISION_MODEL", "(not set)"))
    st.write("OPENAI_EMBEDDING_MODEL:", os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))

    st.divider()
    st.subheader("Scanned PDF render knobs")
    st.write("PDF_RENDER_MAX_PAGES:", os.environ.get("PDF_RENDER_MAX_PAGES", "3"))
    st.write("PDF_RENDER_DPI:", os.environ.get("PDF_RENDER_DPI", "150"))

st.divider()
st.subheader("Teacher Tools")
st.caption("Clears: data/documents/, data/kb_docs/, data/kb_index/ (and rendered cache).")
if st.button("🧹 Reset Classroom", use_container_width=True):
    summary = reset_classroom()
    st.success("Classroom data cleared!")
    st.json(summary)


def _parse_json_maybe(obj):
    """Try to parse model output into dict. Returns (dict_or_none, raw_string)."""
    if isinstance(obj, dict):
        return obj, json.dumps(obj, ensure_ascii=False, indent=2)
    if obj is None:
        return None, ""
    raw = str(obj).strip()
    # strip code fences
    if raw.startswith("```"):
        raw = raw.strip("`").strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    try:
        return json.loads(raw), raw
    except Exception:
        return None, raw


def _render_decision(dec: dict):
    st.markdown("### Decision")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.metric("Decision", dec.get("decision", dec.get("final_decision", "N/A")))
    with c2:
        conf = dec.get("confidence")
        st.metric("Confidence", f"{conf:.2f}" if isinstance(conf, (int, float)) else "N/A")

    st.markdown("### Primary reasons")
    st.write(dec.get("primary_reasons", []) or dec.get("rationale_bullets", []))

    st.markdown("### Calculations")
    st.json(dec.get("calculations", {}))

    st.markdown("### Policy checks")
    st.json(dec.get("policy_checks", []))

    st.markdown("### Conditions")
    st.write(dec.get("conditions", []))

    st.markdown("### Recommended actions")
    st.write(dec.get("recommended_actions", []))

    st.markdown("### Evidence")
    st.json(dec.get("evidence", {}))

    st.markdown("### Underwriting memo")
    st.write(dec.get("memo", ""))


tab1, tab2 = st.tabs(["🧠 KB Builder (RAG)", "🏦 Loan Application (Multi-Agent)"])

# ---------- KB Builder ----------
with tab1:
    st.subheader("Build / Rebuild Knowledge Base Index")
    st.write("Drop PDFs into `data/kb_docs/` OR upload here, then click **Build Index**.")

    kb_docs_dir = Path("data/kb_docs")
    kb_docs_dir.mkdir(parents=True, exist_ok=True)

    uploads = st.file_uploader("Upload KB PDFs (policies, circulars, FAQs)", type=["pdf"], accept_multiple_files=True)
    if uploads:
        saved = 0
        for uf in uploads:
            out = kb_docs_dir / uf.name
            out.write_bytes(uf.getbuffer())
            saved += 1
        st.success(f"Saved {saved} file(s) to data/kb_docs/")

    colA, colB = st.columns(2)
    with colA:
        chunk_chars = st.number_input("Chunk size (chars)", min_value=300, max_value=4000, value=int(os.environ.get("KB_CHUNK_CHARS", "1200")), step=50)
        overlap = st.number_input("Chunk overlap (chars)", min_value=0, max_value=800, value=int(os.environ.get("KB_CHUNK_OVERLAP", "150")), step=25)
    with colB:
        emb_model = st.text_input("Embedding model", value=os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
        max_pages = st.number_input("Max pages per PDF (text extraction)", min_value=1, max_value=100, value=20, step=1)

    if st.button("🚀 Build Index"):
        with st.spinner("Building KB index (embedding + FAISS)..."):
            result = build_kb_index(
                docs_dir="data/kb_docs",
                out_dir="data/kb_index",
                max_files=500,
                max_pages_per_pdf=int(max_pages),
                chunk_chars=int(chunk_chars),
                overlap=int(overlap),
                embedding_model=emb_model.strip(),
            )
        if result.get("ok"):
            st.success(f"Index built! chunks={result['chunks']} files={len(result.get('files', []))}")
            st.write("Output:", result.get("out_dir"))
            st.json(result)
        else:
            st.error(result.get("error", "Unknown error"))

    st.divider()
    st.subheader("Test Retrieval (RAG)")
    q = st.text_input("Ask a policy question", value="What is the maximum tenor for personal loan?")
    k = st.slider("Top-k", 1, 10, 5)
    if st.button("🔎 Retrieve"):
        items = retrieve(q, k=int(k))
        st.text_area("Retrieved context", value=format_retrieval(items), height=250)
        st.write(items)

# ---------- Loan Application Interface ----------
with tab2:
    st.subheader("Loan Application — Multi-Agent Workflow")
    st.write("This runs the multi-agent pipeline with optional real documents from `data/documents/`.")

    # Form
    with st.form("loan_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            applicant_type = st.selectbox("Applicant Type", ["Salaried", "Business"])
            monthly_income = st.number_input("Monthly Income (BDT)", min_value=0, value=80000, step=1000)
            requested_amount = st.number_input("Requested Amount (BDT)", min_value=0, value=500000, step=10000)
        with c2:
            location = st.text_input("Location", value="Dhaka")
            tenor_months = st.number_input("Tenor (months)", min_value=1, max_value=120, value=24, step=1)
            obligations = st.number_input("Existing monthly obligations (BDT)", min_value=0, value=15000, step=500)
        with c3:
            purpose = st.text_input("Purpose", value="Personal consumption")
            notes = st.text_area("Additional notes", value="Has stable job for 3 years, wants quick approval.", height=110)

        uploaded_docs = st.file_uploader(
            "Upload supporting documents (PDF/PNG/JPG). Saved to data/documents/",
            type=["pdf", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )

        engine = st.radio("Run Engine", ["LangGraph", "CrewAI"], horizontal=True)
        doc_mode = st.radio("Document Mode", ["mock", "real"], horizontal=True, index=1)
        run_btn = st.form_submit_button("✅ Run Underwriting Agents")

    # Save docs if uploaded
    docs_dir = Path("data/documents")
    docs_dir.mkdir(parents=True, exist_ok=True)
    if uploaded_docs:
        saved = 0
        for uf in uploaded_docs:
            (docs_dir / uf.name).write_bytes(uf.getbuffer())
            saved += 1
        st.info(f"Saved {saved} doc(s) to data/documents/")

    if run_btn:
        user_input = (
            f"ApplicantType={applicant_type}; IncomeBDT={monthly_income}; RequestedBDT={requested_amount}; "
            f"TenorMonths={tenor_months}; ObligationsBDT={obligations}; Location={location}; "
            f"Purpose={purpose}; Notes={notes}"
        )

        docs_txt = ""
        if doc_mode == "real":
            docs = load_documents("data/documents")
            docs_txt = format_docs_for_prompt(docs)
            if docs_txt:
                user_input = user_input + "\n\n[ATTACHED_DOCUMENTS]\n" + docs_txt

        # Run the chosen engine
        try:
            if engine == "LangGraph":
                from src.graph import build_graph
                graph = build_graph()
                with st.spinner("Running LangGraph multi-agent workflow..."):
                    result = graph.invoke({"user_input": user_input})
                final = result.get("final", result)
            else:
                from src.crew import build_crew
                crew = build_crew()
                with st.spinner("Running CrewAI multi-agent workflow..."):
                    final = crew.kickoff(inputs={"user_input": user_input})

            st.success("Done!")
            st.subheader("Final Decision (Explainable)")
            show_trace = st.checkbox("Show detailed reasoning / decision trace", value=True)
            dec_dict, raw = _parse_json_maybe(final)
            if dec_dict and show_trace:
                _render_decision(dec_dict)
            elif dec_dict:
                st.write(dec_dict.get("decision", dec_dict.get("final_decision", dec_dict)))
            else:
                st.write(final)

            # Downloads
            st.download_button(
                "⬇️ Download decision JSON",
                data=(json.dumps(dec_dict, ensure_ascii=False, indent=2) if dec_dict else raw),
                file_name="underwriting_decision.json",
                mime="application/json",
            )
            st.download_button(
                "⬇️ Download decision report (txt)",
                data=(raw if raw else str(final)),
                file_name="underwriting_decision.txt",
                mime="text/plain",
            )

        except Exception as e:
            st.error(f"Run failed: {e}")

    st.divider()
    st.subheader("Tip for Class")
    st.markdown("""
    - **Text PDFs** work out-of-the-box (PyPDF).
    - **Scanned PDFs**: enable `OPENAI_VISION_MODEL` so the app can render pages → run Vision extraction.
    - Build KB first using **KB Builder** tab, then ask policy questions or run the workflow.
    """)
