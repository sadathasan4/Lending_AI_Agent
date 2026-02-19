from __future__ import annotations
import os
from pathlib import Path

from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

from .tools import PolicyRetrieveTool


def build_crew() -> Crew:
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    llm = ChatOpenAI(model=model, temperature=0.2)

    policy_tool = PolicyRetrieveTool()

    intake = Agent(
        role="IntakeAgent",
        goal="Extract key facts from applicant text into strict JSON.",
        backstory="Loan intake analyst (Bangladesh).",
        llm=llm,
        verbose=True,
    )
    policy = Agent(
        role="PolicyRAGAgent",
        goal="Use retrieved policy context to produce applicable policy summary in strict JSON.",
        backstory="Retail lending policy expert.",
        llm=llm,
        verbose=True,
    )
    risk = Agent(
        role="RiskAnalystAgent",
        goal="Assess risk and produce risk JSON.",
        backstory="Credit risk analyst.",
        llm=llm,
        verbose=True,
    )
    compliance = Agent(
        role="ComplianceAgent",
        goal="KYC/AML checks and action in strict JSON.",
        backstory="AML/KYC officer.",
        llm=llm,
        verbose=True,
    )
    manager = Agent(
        role="UnderwritingManagerAgent",
        goal="Produce explainable final decision JSON with evidence, calculations, and policy checks.",
        backstory="Underwriting manager (Bangladesh bank).",
        llm=llm,
        verbose=True,
    )

    t1 = Task(
        description=(
            "Applicant text: {user_input}\n\n"
            "Return STRICT JSON ONLY (no markdown) with keys:\n"
            "- applicant_profile (salaried/self-employed/other)\n"
            "- requested_amount_bdt (number or null)\n"
            "- monthly_income_bdt (number or null)\n"
            "- monthly_obligations_bdt (number or null)\n"
            "- purpose (string or null)\n"
            "- red_flags (list of strings)\n"
            "- missing_info (list of strings)\n"
        ),
        expected_output="A single JSON object.",
        agent=intake,
    )

    t2 = Task(
        description=(
            "Using the intake JSON, call policy_retrieve(query) to get relevant policy context.\n"
            "Then return STRICT JSON ONLY with keys:\n"
            "- applicable_policies (list of strings)\n"
            "- required_documents (list of strings)\n"
            "- questions_to_ask (list of strings)\n"
        ),
        expected_output="A single JSON object.",
        agent=policy,
        tools=[policy_tool],
        context=[t1],
    )

    t3 = Task(
        description=(
            "Using intake + policy summary, return STRICT JSON ONLY with keys:\n"
            "- risk_score (1 to 5)\n"
            "- decision (APPROVE|REVIEW|DECLINE)\n"
            "- rationale_bullets (list of strings, 3-6)\n"
        ),
        expected_output="A single JSON object.",
        agent=risk,
        context=[t1, t2],
    )

    t4 = Task(
        description=(
            "Using intake + policy summary, return STRICT JSON ONLY with keys:\n"
            "- kyc_checks (list of strings)\n"
            "- aml_red_flags (list of strings)\n"
            "- compliance_action (CLEAR|REVIEW|ESCALATE)\n"
        ),
        expected_output="A single JSON object.",
        agent=compliance,
        context=[t1, t2],
    )

    t5 = Task(
        description=(
            "You are UnderwritingManagerAgent. You will receive intake, policy_summary, risk, compliance (JSONs).\n"
            "Return STRICT JSON ONLY with EXACT keys:\n"
            "- decision (APPROVE|REVIEW|DECLINE)\n"
            "- confidence (number 0 to 1)\n"
            "- primary_reasons (list of 3-7 short strings)\n"
            "- evidence (object with keys: payslip, bank_statement, bureau, other)\n"
            "- calculations (object): dti, estimated_surplus_bdt, affordability_comment\n"
            "- policy_checks (list of objects): {rule, threshold, value, pass}\n"
            "- conditions (list of strings; empty if DECLINE)\n"
            "- recommended_actions (list of strings)\n"
            "- memo (string 8-12 lines, professional Bangladesh banking tone)\n"
            "Rules: If missing info, mark as 'not_provided' and prefer REVIEW.\n"
        ),
        expected_output="A single JSON object.",
        agent=manager,
        context=[t1, t2, t3, t4],
    )

    return Crew(
        agents=[intake, policy, risk, compliance, manager],
        tasks=[t1, t2, t3, t4, t5],
        process=Process.sequential,
        verbose=True,
    )
