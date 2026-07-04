"""MCP server exposing read-only access to the local transactions SQLite DB.

No raw SQL is ever accepted from the model — every tool below builds a fixed,
parameterized query. The SQLite connection itself is also opened in
``mode=ro`` so even a bug in this file cannot mutate the database.
"""

from __future__ import annotations

import sqlite3
import statistics
from collections import defaultdict
from datetime import datetime

from mcp.server.fastmcp import FastMCP

from src.common.config import get_settings
from src.common.logging import get_logger

settings = get_settings()
logger = get_logger(__name__, settings.log_level)

mcp = FastMCP("transactions")

MAX_SEARCH_LIMIT = 500


def _connect() -> sqlite3.Connection:
    uri = f"file:{settings.transactions_db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@mcp.tool()
def list_accounts() -> dict:
    """List all known accounts with their id, owner, type, and home city."""
    try:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT account_id, owner_name, account_type, home_city FROM accounts ORDER BY account_id"
            ).fetchall()
            return {"accounts": [dict(r) for r in rows]}
    except sqlite3.Error as e:
        logger.exception("list_accounts failed")
        return {"error": str(e)}


@mcp.tool()
def get_account_summary(account_id: str) -> dict:
    """Get totals, transaction count, date range, and spend-by-category for an account."""
    try:
        with _connect() as conn:
            acct = conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            if acct is None:
                return {"error": f"Unknown account_id: {account_id}"}

            totals = conn.execute(
                """
                SELECT COUNT(*) AS cnt, SUM(amount) AS total, MIN(ts) AS start_date, MAX(ts) AS end_date
                FROM transactions WHERE account_id = ?
                """,
                (account_id,),
            ).fetchone()

            by_category = conn.execute(
                """
                SELECT category, SUM(amount) AS total, COUNT(*) AS cnt
                FROM transactions WHERE account_id = ?
                GROUP BY category ORDER BY total DESC
                """,
                (account_id,),
            ).fetchall()

            return {
                "account_id": account_id,
                "owner_name": acct["owner_name"],
                "account_type": acct["account_type"],
                "home_city": acct["home_city"],
                "transaction_count": totals["cnt"],
                "total_spend": round(totals["total"] or 0.0, 2),
                "date_range": {"start": totals["start_date"], "end": totals["end_date"]},
                "spend_by_category": [
                    {"category": r["category"], "total": round(r["total"], 2), "count": r["cnt"]}
                    for r in by_category
                ],
            }
    except sqlite3.Error as e:
        logger.exception("get_account_summary failed")
        return {"error": str(e)}


@mcp.tool()
def search_transactions(
    account_id: str | None = None,
    category: str | None = None,
    min_amount: float | None = None,
    max_amount: float | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 100,
) -> dict:
    """Search transactions with optional filters. Dates are ISO 8601 strings (YYYY-MM-DD).

    All filters are optional and combined with AND. `limit` is capped at 500.
    """
    try:
        clauses = []
        params: list[object] = []

        if account_id is not None:
            clauses.append("account_id = ?")
            params.append(account_id)
        if category is not None:
            clauses.append("category = ?")
            params.append(category)
        if min_amount is not None:
            clauses.append("amount >= ?")
            params.append(min_amount)
        if max_amount is not None:
            clauses.append("amount <= ?")
            params.append(max_amount)
        if start_date is not None:
            clauses.append("ts >= ?")
            params.append(start_date)
        if end_date is not None:
            clauses.append("ts <= ?")
            params.append(end_date)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_limit = max(1, min(int(limit), MAX_SEARCH_LIMIT))

        query = f"""
            SELECT id, account_id, ts, amount, category, merchant, city, description, is_fraud, fraud_type
            FROM transactions
            {where}
            ORDER BY ts DESC
            LIMIT ?
        """
        params.append(safe_limit)

        with _connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return {"count": len(rows), "transactions": [dict(r) for r in rows]}
    except (sqlite3.Error, ValueError) as e:
        logger.exception("search_transactions failed")
        return {"error": str(e)}


@mcp.tool()
def get_holdings(account_id: str) -> dict:
    """Get equity holdings (symbol, quantity, average cost basis) for an account."""
    try:
        with _connect() as conn:
            acct = conn.execute(
                "SELECT account_id FROM accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            if acct is None:
                return {"error": f"Unknown account_id: {account_id}"}
            rows = conn.execute(
                "SELECT symbol, quantity, avg_cost FROM holdings WHERE account_id = ? ORDER BY symbol",
                (account_id,),
            ).fetchall()
            return {"account_id": account_id, "holdings": [dict(r) for r in rows]}
    except sqlite3.Error as e:
        logger.exception("get_holdings failed")
        return {"error": str(e)}


@mcp.tool()
def flag_anomalies(account_id: str) -> dict:
    """Surface rule-based candidate fraud signals for an account: amount outliers
    (z-score > 3), duplicate charges within 5 minutes, and rapid repeated charges
    (4+ transactions within 3 minutes at the same merchant). These are candidate
    signals only — the agent should still reason about whether they're actually fraud.
    """
    try:
        with _connect() as conn:
            acct = conn.execute(
                "SELECT account_id FROM accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            if acct is None:
                return {"error": f"Unknown account_id: {account_id}"}

            rows = conn.execute(
                """
                SELECT id, ts, amount, category, merchant, city
                FROM transactions WHERE account_id = ? ORDER BY ts
                """,
                (account_id,),
            ).fetchall()

        signals = []

        amounts = [r["amount"] for r in rows]
        if len(amounts) >= 2:
            mean = statistics.mean(amounts)
            stdev = statistics.pstdev(amounts) or 1e-9
            for r in rows:
                z = (r["amount"] - mean) / stdev
                if z > 3:
                    signals.append(
                        {
                            "type": "amount_outlier",
                            "transaction_id": r["id"],
                            "ts": r["ts"],
                            "amount": r["amount"],
                            "z_score": round(z, 2),
                        }
                    )

        parsed = [(r, datetime.fromisoformat(r["ts"])) for r in rows]
        for i in range(len(parsed)):
            r_i, ts_i = parsed[i]
            for j in range(i + 1, len(parsed)):
                r_j, ts_j = parsed[j]
                delta = (ts_j - ts_i).total_seconds()
                if delta > 300:
                    break
                if r_i["merchant"] == r_j["merchant"] and abs(r_i["amount"] - r_j["amount"]) < 0.01:
                    signals.append(
                        {
                            "type": "duplicate_charge",
                            "transaction_ids": [r_i["id"], r_j["id"]],
                            "merchant": r_i["merchant"],
                            "amount": r_i["amount"],
                            "seconds_apart": delta,
                        }
                    )

        merchant_windows: dict[str, list[datetime]] = defaultdict(list)
        for r, ts in parsed:
            merchant_windows[r["merchant"]].append(ts)
        for merchant, timestamps in merchant_windows.items():
            timestamps.sort()
            for i in range(len(timestamps)):
                window = [t for t in timestamps if 0 <= (t - timestamps[i]).total_seconds() <= 180]
                if len(window) >= 4:
                    signals.append(
                        {
                            "type": "rapid_repeated_charges",
                            "merchant": merchant,
                            "count_in_window": len(window),
                            "window_start": window[0].isoformat(),
                        }
                    )
                    break

        cities = {r["city"] for r in rows}
        if len(cities) > 1:
            for i in range(len(parsed)):
                r_i, ts_i = parsed[i]
                for j in range(i + 1, len(parsed)):
                    r_j, ts_j = parsed[j]
                    delta = (ts_j - ts_i).total_seconds()
                    if delta > 7200:
                        break
                    if r_i["city"] != r_j["city"]:
                        signals.append(
                            {
                                "type": "impossible_travel",
                                "transaction_ids": [r_i["id"], r_j["id"]],
                                "cities": [r_i["city"], r_j["city"]],
                                "seconds_apart": delta,
                            }
                        )

        return {"account_id": account_id, "signal_count": len(signals), "signals": signals}
    except sqlite3.Error as e:
        logger.exception("flag_anomalies failed")
        return {"error": str(e)}


if __name__ == "__main__":
    mcp.run(transport="stdio")
