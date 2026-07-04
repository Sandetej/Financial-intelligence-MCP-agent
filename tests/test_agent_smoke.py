"""Smoke tests for the agent host.

`test_mcp_tools_load_from_all_three_servers` needs no LLM: it exercises the
real MultiServerMCPClient wiring against the three live MCP subprocesses and
requires no API key, so it always runs.

`test_agent_calls_all_three_servers` is the full ReAct-loop acceptance test
(agent + real GPT-4o tool calling) and requires a real `OPENAI_API_KEY`. It is
skipped automatically when one isn't configured.
"""

from __future__ import annotations

import os

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient

from src.agent.graph import FinancialAgent, _server_connections
from src.common.config import REPO_ROOT

pytestmark = pytest.mark.asyncio

_HAS_REAL_OPENAI_KEY = bool(os.getenv("OPENAI_API_KEY")) and not os.getenv(
    "OPENAI_API_KEY", ""
).startswith("sk-...")


async def test_mcp_tools_load_from_all_three_servers():
    client = MultiServerMCPClient(_server_connections(str(REPO_ROOT)))
    tools = await client.get_tools()
    tool_names = {t.name for t in tools}

    assert {"get_quote", "get_historical", "get_company_info"} <= tool_names
    assert {
        "list_accounts",
        "get_account_summary",
        "search_transactions",
        "get_holdings",
        "flag_anomalies",
    } <= tool_names
    assert "run_python" in tool_names


@pytest.mark.skipif(not _HAS_REAL_OPENAI_KEY, reason="requires a real OPENAI_API_KEY")
async def test_agent_calls_all_three_servers():
    agent = FinancialAgent()
    result = await agent.ask(
        "What is AAPL's current price? Also, what's the total spend for account A-1001, "
        "and what is 12345 * 6789 (use the calculator)?"
    )
    called_tools = {tc.name for tc in result.tool_calls}
    assert any(name in called_tools for name in ("get_quote", "get_historical", "get_company_info"))
    assert any(name in called_tools for name in ("get_account_summary", "search_transactions"))
    assert "run_python" in called_tools
    assert result.answer
