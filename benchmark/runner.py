"""Benchmark runner: sends the 40 questions through the agent, grades the answers,
and writes a JSON + Markdown report to benchmark/reports/.

Grading strategy per `answer_type`:
  - "numeric": the question is sent with a suffix asking for a final
    `ANSWER: <number>` line. Ground truth is either a fixed number or a
    `{"resolver": ..., ...}` spec resolved *independently* at grading time
    (fresh yfinance calls, not reusing the agent's own tool results), then
    compared within `tolerance` (relative) or `tolerance_abs` (absolute).
  - "set": similar `ANSWER: item1, item2` suffix; graded by checking which
    expected items appear (case-insensitively) in the answer — a recall score.
  - "open": no suffix; graded by an LLM-as-judge call against the question's
    `rubric` (and any `reference` data, resolved the same way as ground truth,
    given to the judge for grounding).
"""

from __future__ import annotations

import asyncio
import json
import re
import statistics
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yfinance as yf

from src.agent.graph import FinancialAgent, _build_model
from src.common.config import get_settings
from src.common.logging import get_logger

logger = get_logger(__name__)

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"

NUMERIC_SUFFIX = (
    "\n\nGive your reasoning, then end your reply with the final line in exactly "
    "this format:\nANSWER: <number>"
)
SET_SUFFIX = (
    "\n\nGive your reasoning, then end your reply with the final line in exactly "
    "this format:\nANSWER: <comma-separated items>"
)

JUDGE_PROMPT_TEMPLATE = """You are grading an AI financial assistant's answer to a question.

Question: {question}
Grading rubric: {rubric}
{reference_block}
Assistant's answer:
{answer}

Score the answer from 0.0 (wrong or fabricated) to 1.0 (fully correct per the rubric).
Respond with ONLY a JSON object, no markdown fences: {{"score": <0.0-1.0>, "justification": "<one sentence>"}}
"""


# --- Ground-truth resolvers (independent oracle: fresh yfinance calls) ---


def _latest_close(symbol: str) -> float:
    hist = yf.Ticker(symbol).history(period="5d", interval="1d")
    if hist.empty:
        raise ValueError(f"no price history for {symbol}")
    return float(hist.iloc[-1]["Close"])


def _resolve_quote_price(symbol: str, **_: Any) -> float:
    return _latest_close(symbol)


def _resolve_trailing_pe(symbol: str, **_: Any) -> float:
    info = yf.Ticker(symbol).info
    value = info.get("trailingPE")
    if value is None:
        raise ValueError(f"no trailingPE for {symbol}")
    return float(value)


def _resolve_market_cap_billions(symbol: str, **_: Any) -> float:
    info = yf.Ticker(symbol).info
    value = info.get("marketCap")
    if value is None:
        raise ValueError(f"no marketCap for {symbol}")
    return float(value) / 1e9


def _resolve_unrealized_pl(symbol: str, quantity: float, avg_cost: float, **_: Any) -> float:
    price = _latest_close(symbol)
    return (price - avg_cost) * quantity


def _resolve_portfolio_value(holdings: list[dict], **_: Any) -> float:
    return sum(_latest_close(h["symbol"]) * h["quantity"] for h in holdings)


def _resolve_historical_return_pct(symbol: str, days: int, **_: Any) -> float:
    hist = yf.Ticker(symbol).history(period=f"{days + 15}d", interval="1d")
    if len(hist) < 2:
        raise ValueError(f"not enough history for {symbol}")
    cutoff = hist.index[-1] - timedelta(days=days)
    past_rows = hist[hist.index <= cutoff]
    past_close = (
        float(past_rows.iloc[-1]["Close"]) if len(past_rows) else float(hist.iloc[0]["Close"])
    )
    recent_close = float(hist.iloc[-1]["Close"])
    return (recent_close - past_close) / past_close * 100


def _resolve_day_change_pct(symbol: str, **_: Any) -> float:
    hist = yf.Ticker(symbol).history(period="5d", interval="1d")
    if hist.empty:
        raise ValueError(f"no price history for {symbol}")
    last = float(hist.iloc[-1]["Close"])
    prev = float(hist.iloc[-2]["Close"]) if len(hist) >= 2 else last
    return (last - prev) / prev * 100 if prev else 0.0


def _resolve_top_trailing_pe(symbols: list[str], **_: Any) -> str:
    pe_by_symbol = {}
    for symbol in symbols:
        info = yf.Ticker(symbol).info
        value = info.get("trailingPE")
        if value is not None:
            pe_by_symbol[symbol] = value
    if not pe_by_symbol:
        raise ValueError("no trailingPE available for any symbol")
    return max(pe_by_symbol, key=pe_by_symbol.get)


def _resolve_pct_vs_50day(symbol: str, **_: Any) -> dict:
    info = yf.Ticker(symbol).info
    price = _latest_close(symbol)
    fifty_day_avg = info.get("fiftyDayAverage")
    if not fifty_day_avg:
        raise ValueError(f"no fiftyDayAverage for {symbol}")
    pct = (price - fifty_day_avg) / fifty_day_avg * 100
    return {
        "price": round(price, 2),
        "fifty_day_avg": round(fifty_day_avg, 2),
        "pct_vs_50day": round(pct, 2),
    }


def _resolve_volatility_pct(symbol: str, days: int, **_: Any) -> float:
    hist = yf.Ticker(symbol).history(period=f"{days + 15}d", interval="1d")
    closes = hist["Close"].tolist()[-(days + 1) :]
    if len(closes) < 2:
        raise ValueError(f"not enough history for {symbol}")
    returns = [(closes[i] - closes[i - 1]) / closes[i - 1] for i in range(1, len(closes))]
    return statistics.pstdev(returns) * 100


def _resolve_hypothetical_pl(symbol: str, quantity: float, days: int, **_: Any) -> float:
    hist = yf.Ticker(symbol).history(period=f"{days + 20}d", interval="1d")
    if len(hist) <= days:
        past_open = float(hist.iloc[0]["Open"])
    else:
        past_open = float(hist.iloc[-(days + 1)]["Open"])
    current_close = float(hist.iloc[-1]["Close"])
    return (current_close - past_open) * quantity


_RESOLVERS = {
    "quote_price": _resolve_quote_price,
    "trailing_pe": _resolve_trailing_pe,
    "market_cap_billions": _resolve_market_cap_billions,
    "unrealized_pl": _resolve_unrealized_pl,
    "portfolio_value": _resolve_portfolio_value,
    "historical_return_pct": _resolve_historical_return_pct,
    "day_change_pct": _resolve_day_change_pct,
    "top_trailing_pe": _resolve_top_trailing_pe,
    "pct_vs_50day": _resolve_pct_vs_50day,
    "volatility_pct": _resolve_volatility_pct,
    "hypothetical_pl": _resolve_hypothetical_pl,
}


def resolve_ground_truth(spec: Any) -> Any:
    """Static values pass through; `{"resolver": name, **kwargs}` specs are computed fresh."""
    if isinstance(spec, dict) and "resolver" in spec:
        kwargs = {k: v for k, v in spec.items() if k != "resolver"}
        return _RESOLVERS[spec["resolver"]](**kwargs)
    return spec


# --- Answer parsing + grading ---

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _answer_line(text: str) -> str:
    for line in reversed(text.strip().splitlines()):
        if line.strip().upper().startswith("ANSWER:"):
            return line.split(":", 1)[1].strip()
    return text.strip()


def _extract_number(text: str) -> float | None:
    cleaned = text.replace(",", "").replace("$", "").replace("%", "")
    match = _NUMBER_RE.search(cleaned)
    return float(match.group()) if match else None


def _extract_json_object(text: str) -> str:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def grade_numeric(entry: dict, agent_answer: str) -> dict:
    try:
        expected = resolve_ground_truth(entry["ground_truth"])
    except Exception as e:
        logger.warning("Ground truth resolution failed for %s: %s", entry["id"], e)
        return {
            "correct": False,
            "score": 0.0,
            "expected": None,
            "extracted": None,
            "grading_error": str(e),
        }

    extracted = _extract_number(_answer_line(agent_answer))
    if extracted is None:
        return {"correct": False, "score": 0.0, "expected": expected, "extracted": None}

    if "tolerance_abs" in entry:
        ok = abs(extracted - expected) <= entry["tolerance_abs"]
    else:
        tolerance = entry.get("tolerance", 0.05)
        ok = abs(extracted - expected) <= tolerance * max(abs(expected), 1e-9)

    return {
        "correct": ok,
        "score": 1.0 if ok else 0.0,
        "expected": expected,
        "extracted": extracted,
    }


def grade_set(entry: dict, agent_answer: str) -> dict:
    try:
        expected = resolve_ground_truth(entry["ground_truth"])
    except Exception as e:
        logger.warning("Ground truth resolution failed for %s: %s", entry["id"], e)
        return {
            "correct": False,
            "score": 0.0,
            "expected": None,
            "found": [],
            "grading_error": str(e),
        }

    expected_items = [expected] if isinstance(expected, str) else list(expected)
    haystack = agent_answer.lower()
    found = [item for item in expected_items if str(item).lower() in haystack]
    recall = len(found) / len(expected_items) if expected_items else 0.0
    return {"correct": recall == 1.0, "score": recall, "expected": expected_items, "found": found}


async def grade_open(entry: dict, agent_answer: str, judge_model) -> dict:
    reference_block = ""
    if "reference" in entry:
        try:
            reference_value = resolve_ground_truth(entry["reference"])
            reference_block = (
                f"Reference data (computed independently, for grounding): {reference_value}\n"
            )
        except Exception as e:
            logger.warning("Reference resolution failed for %s: %s", entry["id"], e)

    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=entry["question"],
        rubric=entry.get("rubric", ""),
        reference_block=reference_block,
        answer=agent_answer,
    )
    response = await judge_model.ainvoke(prompt)
    content = response.content if isinstance(response.content, str) else str(response.content)
    try:
        data = json.loads(_extract_json_object(content))
        score = float(data.get("score", 0.0))
        justification = data.get("justification", "")
    except Exception as e:
        score, justification = 0.0, f"failed to parse judge output ({e}): {content[:200]}"

    return {"correct": score >= 0.6, "score": score, "justification": justification}


# --- Orchestration ---


def load_questions(path: Path | None = None) -> list[dict]:
    with open(path or QUESTIONS_PATH) as f:
        return json.load(f)


async def run_benchmark(questions_path: Path | None = None, report_dir: Path | None = None) -> dict:
    settings = get_settings()
    questions = load_questions(questions_path)
    agent = FinancialAgent(settings)
    judge_model = _build_model(settings)

    results = []
    for q in questions:
        suffix = {"numeric": NUMERIC_SUFFIX, "set": SET_SUFFIX}.get(q["answer_type"], "")
        logger.info("Running %s [%s]: %s", q["id"], q["category"], q["question"][:80])

        try:
            outcome = await agent.ask(q["question"] + suffix)
        except Exception as e:
            logger.exception("Agent failed on %s", q["id"])
            results.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "answer_type": q["answer_type"],
                    "question": q["question"],
                    "agent_answer": "",
                    "tool_calls": [],
                    "latency_seconds": 0.0,
                    "correct": False,
                    "score": 0.0,
                    "grading_error": f"agent call failed: {e}",
                }
            )
            continue

        if q["answer_type"] == "numeric":
            grade = grade_numeric(q, outcome.answer)
        elif q["answer_type"] == "set":
            grade = grade_set(q, outcome.answer)
        else:
            grade = await grade_open(q, outcome.answer, judge_model)

        results.append(
            {
                "id": q["id"],
                "category": q["category"],
                "answer_type": q["answer_type"],
                "question": q["question"],
                "agent_answer": outcome.answer,
                "tool_calls": [tc.name for tc in outcome.tool_calls],
                "latency_seconds": round(outcome.latency_seconds, 2),
                **grade,
            }
        )

    report = _build_report(results)
    _write_reports(report, report_dir or REPORTS_DIR)
    return report


def _build_report(results: list[dict]) -> dict:
    categories = sorted({r["category"] for r in results})
    by_category = {}
    for cat in categories:
        cat_results = [r for r in results if r["category"] == cat]
        by_category[cat] = {
            "n": len(cat_results),
            "accuracy": (
                round(statistics.mean(r["score"] for r in cat_results), 3) if cat_results else 0.0
            ),
            "avg_latency_seconds": (
                round(statistics.mean(r["latency_seconds"] for r in cat_results), 2)
                if cat_results
                else 0.0
            ),
        }

    overall_accuracy = round(statistics.mean(r["score"] for r in results), 3) if results else 0.0
    overall_latency = (
        round(statistics.mean(r["latency_seconds"] for r in results), 2) if results else 0.0
    )

    return {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "n_questions": len(results),
        "overall_accuracy": overall_accuracy,
        "overall_avg_latency_seconds": overall_latency,
        "by_category": by_category,
        "results": results,
    }


def _write_reports(report: dict, report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    json_path = report_dir / f"report_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    with open(report_dir / "latest.json", "w") as f:
        json.dump(report, f, indent=2)

    md = _render_markdown(report)
    md_path = report_dir / f"report_{timestamp}.md"
    md_path.write_text(md)
    (report_dir / "latest.md").write_text(md)

    logger.info("Wrote benchmark reports to %s and %s", json_path, md_path)


def _render_markdown(report: dict) -> str:
    lines = [
        "# Benchmark Report",
        "",
        f"Generated: {report['generated_at']}",
        f"Questions: {report['n_questions']}",
        f"**Overall accuracy: {report['overall_accuracy']:.1%}**",
        f"Overall avg latency: {report['overall_avg_latency_seconds']:.2f}s",
        "",
        "| Category | N | Accuracy | Avg Latency (s) |",
        "|---|---|---|---|",
    ]
    for cat, stats in report["by_category"].items():
        lines.append(
            f"| {cat} | {stats['n']} | {stats['accuracy']:.1%} | {stats['avg_latency_seconds']:.2f} |"
        )

    lines += [
        "",
        "## Per-question results",
        "",
        "| ID | Category | Score | Correct | Latency (s) |",
        "|---|---|---|---|---|",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['id']} | {r['category']} | {r['score']:.2f} | {'✓' if r['correct'] else '✗'} | {r['latency_seconds']:.2f} |"
        )

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    asyncio.run(run_benchmark())
