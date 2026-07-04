# Financial Intelligence MCP Agent

A local LangGraph ReAct agent that answers natural-language financial questions
(fraud, pricing, analytics) by reasoning over three MCP servers: market data
(yfinance), transactions (SQLite), and a sandboxed Python calculator.

> Status: scaffold in progress. This README is filled in fully at the end of
> the build (Phase 5) with architecture diagram, setup, usage, and benchmark
> results.

## Setup (preview)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # then set OPENAI_API_KEY
python src/data/seed_transactions.py
python main.py
python main.py --benchmark
```
