"""CLI entry point: interactive chat by default, or `--benchmark` to run the benchmark suite."""

from __future__ import annotations

import argparse
import asyncio

from src.agent.graph import FinancialAgent
from src.common.logging import get_logger

logger = get_logger(__name__)


async def _interactive_session() -> None:
    agent = FinancialAgent()
    print("Financial Intelligence MCP Agent — ask a question (Ctrl-D or 'exit' to quit).\n")
    while True:
        try:
            question = input("> ").strip()
        except EOFError:
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        result = await agent.ask(question)
        print(f"\n{result.answer}\n")
        if result.tool_calls:
            print("Tool calls:")
            for tc in result.tool_calls:
                print(f"  - {tc.name}({tc.args})")
        print(f"[{result.latency_seconds:.2f}s]\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Financial Intelligence MCP Agent")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run the 40-question benchmark suite and write a report.",
    )
    args = parser.parse_args()

    if args.benchmark:
        from benchmark.runner import run_benchmark

        asyncio.run(run_benchmark())
        return

    asyncio.run(_interactive_session())


if __name__ == "__main__":
    main()
