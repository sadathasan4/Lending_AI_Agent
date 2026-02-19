from __future__ import annotations

import argparse
import os
from dotenv import load_dotenv

from .graph import build_graph
from .doc_extractor import load_documents, format_docs_for_prompt


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="LangGraph Multi-Agent Demo (with optional Real Document Mode)")
    parser.add_argument("--input", required=True, help="User application text / scenario")
    parser.add_argument("--doc-mode", default=os.environ.get("DOC_MODE", "mock"), choices=["mock", "real"],
                        help="Use 'real' to read documents from data/documents/")
    args = parser.parse_args()

    docs_txt = ""
    if args.doc_mode == "real":
        docs = load_documents("data/documents")
        docs_txt = format_docs_for_prompt(docs)

    user_input = args.input
    if docs_txt:
        user_input = user_input + "\n\n[ATTACHED_DOCUMENTS]\n" + docs_txt

    graph = build_graph()
    result = graph.invoke({"user_input": user_input})

    print("\n=== FINAL OUTPUT ===\n")
    print(result.get("final", result))


if __name__ == "__main__":
    main()
