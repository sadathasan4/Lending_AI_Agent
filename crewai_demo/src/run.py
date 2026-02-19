from __future__ import annotations

import argparse
import os
from dotenv import load_dotenv

from .crew import build_crew
from .doc_extractor import load_documents, format_docs_for_prompt


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="CrewAI Multi-Agent Demo (with optional Real Document Mode)")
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

    crew = build_crew()
    result = crew.kickoff(inputs={"user_input": user_input})

    print("\n=== FINAL OUTPUT ===\n")
    print(result)


if __name__ == "__main__":
    main()
