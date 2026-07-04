"""Builds the LangGraph ReAct agent wired to the three MCP servers.

Each MCP server is launched as a stdio subprocess by `MultiServerMCPClient`.
Per the adapter's own contract, a fresh session (and therefore a fresh
subprocess) is spawned for every individual tool call — simple and robust for
a local, read-mostly agent like this one, at the cost of some per-call
subprocess-startup latency.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent

from src.agent.prompts import SYSTEM_PROMPT
from src.common.config import REPO_ROOT, Settings, get_settings
from src.common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ToolCall:
    """One tool invocation the agent made while answering a question."""

    name: str
    args: dict[str, Any]
    result: Any


@dataclass
class AgentResult:
    """The agent's final answer plus its tool-call trace, for demos and benchmarking."""

    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_seconds: float = 0.0


def _server_connections(repo_root: str) -> dict[str, dict]:
    python = sys.executable
    return {
        "market_data": {
            "transport": "stdio",
            "command": python,
            "args": ["-m", "src.servers.market_data_server"],
            "cwd": repo_root,
        },
        "transactions": {
            "transport": "stdio",
            "command": python,
            "args": ["-m", "src.servers.transactions_server"],
            "cwd": repo_root,
        },
        "calculator": {
            "transport": "stdio",
            "command": python,
            "args": ["-m", "src.servers.calculator_server"],
            "cwd": repo_root,
        },
    }


def _build_model(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if not settings.anthropic_api_key:
            raise RuntimeError("LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY to be set.")
        return ChatAnthropic(model=settings.llm_model, api_key=settings.anthropic_api_key)

    if settings.llm_provider != "openai":
        logger.warning("Unknown LLM_PROVIDER=%r, falling back to openai.", settings.llm_provider)

    from langchain_openai import ChatOpenAI

    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required (LLM_PROVIDER=openai).")
    return ChatOpenAI(model=settings.llm_model, api_key=settings.openai_api_key)


class FinancialAgent:
    """Thin wrapper around a compiled LangGraph ReAct agent + its MCP tool client."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = MultiServerMCPClient(_server_connections(str(REPO_ROOT)))
        self._model = _build_model(self.settings)
        self._agent = None

    async def _ensure_agent(self):
        if self._agent is None:
            tools = await self.client.get_tools()
            logger.info("Loaded %d tools from MCP servers: %s", len(tools), [t.name for t in tools])
            self._agent = create_react_agent(self._model, tools, prompt=SYSTEM_PROMPT)
        return self._agent

    async def ask(self, question: str) -> AgentResult:
        agent = await self._ensure_agent()
        start = time.monotonic()
        state = await agent.ainvoke({"messages": [("user", question)]})
        elapsed = time.monotonic() - start

        messages = state["messages"]
        tool_calls_by_id: dict[str, ToolCall] = {}
        for msg in messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls_by_id[tc["id"]] = ToolCall(
                        name=tc["name"], args=tc["args"], result=None
                    )
            if isinstance(msg, ToolMessage) and msg.tool_call_id in tool_calls_by_id:
                tool_calls_by_id[msg.tool_call_id].result = msg.content

        final_answer = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                final_answer = msg.content if isinstance(msg.content, str) else str(msg.content)
                break

        return AgentResult(
            answer=final_answer,
            tool_calls=list(tool_calls_by_id.values()),
            latency_seconds=elapsed,
        )


async def ask(question: str, settings: Settings | None = None) -> AgentResult:
    """Convenience one-shot entry point: builds an agent and answers a single question."""
    agent = FinancialAgent(settings)
    return await agent.ask(question)
