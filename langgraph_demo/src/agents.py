from __future__ import annotations

from .kb import retrieve, format_retrieval
import json
from typing import Any, Dict, List

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from .config import OPENAI_MODEL

def _clean_json(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`").strip()
        if t.lower().startswith("json"):
            t = t[4:].strip()
    return t

def _call_json(system: str, user_payload: Any) -> Dict[str, Any]:
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.2)
    msgs = [SystemMessage(content=system)]
    if isinstance(user_payload, str):
        msgs.append(HumanMessage(content=user_payload))
    else:
        msgs.append(HumanMessage(content=json.dumps(user_payload, ensure_ascii=False)))
    out = llm.invoke(msgs).content
    return json.loads(_clean_json(out))

def intake_agent(application_text: str) -> Dict[str, Any]:
    from .prompts import INTAKE_SYSTEM
    return _call_json(INTAKE_SYSTEM, application_text)

def policy_agent(intake: Dict[str, Any], retrieved_snippets: List[Dict[str, Any]]) -> Dict[str, Any]:
    from .prompts import POLICY_SYSTEM
    return _call_json(POLICY_SYSTEM, {"intake": intake, "retrieved_policy_snippets": retrieved_snippets})

def risk_agent(intake: Dict[str, Any], policy_summary: Dict[str, Any]) -> Dict[str, Any]:
    from .prompts import RISK_SYSTEM
    return _call_json(RISK_SYSTEM, {"intake": intake, "policy_summary": policy_summary})

def compliance_agent(intake: Dict[str, Any], policy_summary: Dict[str, Any]) -> Dict[str, Any]:
    from .prompts import COMPLIANCE_SYSTEM
    return _call_json(COMPLIANCE_SYSTEM, {"intake": intake, "policy_summary": policy_summary})

def manager_agent(intake: Dict[str, Any], policy_summary: Dict[str, Any], risk: Dict[str, Any], compliance: Dict[str, Any]) -> Dict[str, Any]:
    from .prompts import MANAGER_SYSTEM
    return _call_json(MANAGER_SYSTEM, {"intake": intake, "policy_summary": policy_summary, "risk": risk, "compliance": compliance})