from __future__ import annotations

from typing import Any, Dict, List, TypedDict

from langgraph.graph import StateGraph, END

from .agents import intake_agent, policy_agent, risk_agent, compliance_agent, manager_agent
from .kb import retrieve


class UWState(TypedDict, total=False):
    user_input: str
    intake: Dict[str, Any]
    retrieved: List[Dict[str, Any]]
    policy: Dict[str, Any]
    risk: Dict[str, Any]
    compliance: Dict[str, Any]
    final: Dict[str, Any]


def build_graph():
    """Simple sequential LangGraph for classroom demo.
    - Intake -> Retrieve -> Policy -> Risk -> Compliance -> Manager -> END
    """

    def node_intake(state: UWState) -> UWState:
        return {"intake": intake_agent(state["user_input"])}

    def node_retrieve(state: UWState) -> UWState:
        q = (
            f"Bangladesh retail loan policy. "
            f"profile={state['intake'].get('applicant_profile')} "
            f"purpose={state['intake'].get('purpose')} "
            f"requested_amount={state['intake'].get('requested_amount_bdt')} "
            f"income={state['intake'].get('monthly_income_bdt')} "
            f"obligations={state['intake'].get('monthly_obligations_bdt')} "
            f"keywords: DSR affordability KYC AML bureau score tenor limit."
        )
        return {"retrieved": retrieve(q, k=5)}

    def node_policy(state: UWState) -> UWState:
        return {"policy": policy_agent(state["intake"], state["retrieved"])}

    def node_risk(state: UWState) -> UWState:
        return {"risk": risk_agent(state["intake"], state["policy"])}

    def node_compliance(state: UWState) -> UWState:
        return {"compliance": compliance_agent(state["intake"], state["policy"])}

    def node_manager(state: UWState) -> UWState:
        return {"final": manager_agent(state["intake"], state["policy"], state["risk"], state["compliance"])}

    g = StateGraph(UWState)
    g.add_node("intake", node_intake)
    g.add_node("retrieve", node_retrieve)
    g.add_node("policy", node_policy)
    g.add_node("risk", node_risk)
    g.add_node("compliance", node_compliance)
    g.add_node("manager", node_manager)

    g.set_entry_point("intake")
    g.add_edge("intake", "retrieve")
    g.add_edge("retrieve", "policy")
    g.add_edge("policy", "risk")
    g.add_edge("risk", "compliance")
    g.add_edge("compliance", "manager")
    g.add_edge("manager", END)
    return g.compile()
