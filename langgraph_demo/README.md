# LangGraph Demo — Multi-Agent Underwriting Workflow

Agents: Intake → Policy(RAG) → Risk → Compliance → Manager

## Run
```bash
cd langgraph_demo
pip install -r requirements.txt
cp ../.env.example .env  # set OPENAI_API_KEY
python -m src.run --input "I want a 5 lac BDT personal loan..."
```

Notebook: `notebooks/01_langgraph_multi_agent_workflow.ipynb`
