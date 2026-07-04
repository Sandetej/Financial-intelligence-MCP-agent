# Financial Intelligence MCP Agent

A local LangGraph ReAct agent (default model: GPT-4o) that answers natural-language
financial questions — **fraud, pricing, and analytics** — by reasoning over three
independent MCP (Model Context Protocol) servers.

## Architecture

```mermaid
flowchart LR
    U[User / Benchmark runner] --> A[LangGraph ReAct Agent\nGPT-4o]
    A -- MultiServerMCPClient stdio --> M[Market Data MCP Server\nyfinance]
    A -- MultiServerMCPClient stdio --> T[Transactions MCP Server\nSQLite]
    A -- MultiServerMCPClient stdio --> C[Calculator MCP Server\nsandboxed Python]
    T --- DB[(transactions.db)]
```

Each MCP server is a standalone Python process, launched over **stdio** by
`MultiServerMCPClient` (from `langchain-mcp-adapters`). The client loads each
server's tools and hands them to `langgraph.prebuilt.create_react_agent`, which
runs the ReAct tool-calling loop. The three servers map directly onto the three
question categories:

| Server | Tools | Backs category |
|---|---|---|
| `src/servers/market_data_server.py` | `get_quote`, `get_historical`, `get_company_info` (via `yfinance`, no API key) | **pricing** |
| `src/servers/transactions_server.py` | `list_accounts`, `get_account_summary`, `search_transactions`, `get_holdings`, `flag_anomalies` (read-only SQLite) | **fraud** |
| `src/servers/calculator_server.py` | `run_python` (sandboxed) | **analytics** (and exact arithmetic for the other two) |

The model is swappable purely via environment variables (`LLM_PROVIDER` /
`LLM_MODEL` in `.env`) — `src/agent/graph.py` builds either `ChatOpenAI` or
`ChatAnthropic` behind the same interface, so switching providers is a config
change, not a code change.

## Setup

Requires Python 3.11+. Only secret you must provide is `OPENAI_API_KEY`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...

python src/data/seed_transactions.py   # builds src/data/transactions.db deterministically
python -m pytest                       # all tests should pass (one is skipped without a real API key)
```

## Usage

**Interactive chat:**

```bash
python main.py
```

```
Financial Intelligence MCP Agent — ask a question (Ctrl-D or 'exit' to quit).

> What is AAPL's current price, and is it above its 50-day moving average?
...
Tool calls:
  - get_quote({'symbol': 'AAPL'})
  - get_company_info({'symbol': 'AAPL'})
[2.14s]
```

**Benchmark (40 questions, ~13/13/14 across fraud/pricing/analytics):**

```bash
python main.py --benchmark
```

Writes `benchmark/reports/report_<timestamp>.{json,md}` and
`benchmark/reports/latest.{json,md}` with per-category accuracy, overall
accuracy, and latency. Grading:
- **numeric** — the question asks for a final `ANSWER: <number>` line; graded
  against a ground truth that's either a fixed value (for questions grounded in
  the deterministic seed data) or resolved fresh at grading time via an
  independent `yfinance` call (for live-market questions), within a tolerance.
- **set** — checks which expected items (merchants, cities, categories) are
  mentioned in the answer; scored by recall.
- **open** — graded by an LLM-as-judge call against a rubric (with independently
  computed reference data included for grounding where relevant).

## Benchmark results

Not yet run in this environment (no `OPENAI_API_KEY` configured here). Run
`python main.py --benchmark` after setting your key in `.env`; it will populate
`benchmark/reports/latest.md` with a table like:

| Category | N | Accuracy | Avg Latency (s) |
|---|---|---|---|
| analytics | 14 | — | — |
| fraud | 13 | — | — |
| pricing | 13 | — | — |

Paste the contents of `benchmark/reports/latest.md` here once you've run it.

## Project structure

```
financial-intelligence-mcp-agent/
├── README.md
├── requirements.txt
├── pyproject.toml            # ruff + black config
├── .env.example
├── main.py                   # CLI: interactive chat + --benchmark
├── src/
│   ├── agent/                # graph.py (MCP wiring + ReAct agent), prompts.py
│   ├── servers/               # the three FastMCP servers
│   ├── data/                  # seed_transactions.py, transactions.db (generated)
│   └── common/                 # config.py, logging.py
├── benchmark/                 # questions.json (40 Qs), runner.py, reports/
└── tests/                      # per-server unit tests + agent + benchmark tests
```

## Notable design decisions

- **Read-only transactions server**: no raw SQL is ever accepted from the
  model — every tool builds a fixed, parameterized query, and the SQLite
  connection itself is opened `mode=ro`.
- **Calculator sandbox threat model** (see the docstring in
  `calculator_server.py`): AST validation rejects imports, dunder attribute
  access, and a deny-list of dangerous builtins; execution runs in a freshly
  spawned subprocess with a wall-clock timeout and (on Linux) a memory cap.
  macOS does not support shrinking `RLIMIT_AS` at runtime, so on macOS the
  timeout is the only hard bound on a runaway allocation — documented as a
  known gap, not silently accepted.
- **Synthetic data is deterministic**: `seed_transactions.py` uses a fixed
  random seed, so re-running it rebuilds an identical `transactions.db`, and
  the fraud benchmark questions have fixed, checkable ground truth.
- **New MCP session per tool call**: per `MultiServerMCPClient`'s own
  contract, each tool call gets a fresh subprocess. Simple and robust for a
  local, read-mostly agent; the tradeoff is per-call subprocess-startup
  latency, visible in the benchmark's latency column.
