from __future__ import annotations

from typing import Optional

from .kb import retrieve, format_retrieval


class PolicyRetrieveTool:
    """CrewAI tool: policy_retrieve(query) -> retrieved context text.
    Uses the shared kb.py:
    - If data/kb_index exists -> FAISS retrieval
    - else fallback to data/policy_snippets.txt
    """

    name: str = "policy_retrieve"
    description: str = "Retrieve policy context from local KB index (FAISS) or fallback snippets."

    def __call__(self, query: str, k: int = 5) -> str:
        items = retrieve(query, k=k)
        return format_retrieval(items)
