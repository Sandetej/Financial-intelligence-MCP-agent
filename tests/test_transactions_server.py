"""Tests for the transactions MCP server, run against a temporary seeded DB."""

from __future__ import annotations

import importlib

import pytest

from src.data.seed_transactions import ACCOUNTS, build_database


@pytest.fixture()
def txn_server(tmp_path, monkeypatch):
    db_path = tmp_path / "test_transactions.db"
    build_database(db_path)
    monkeypatch.setenv("TRANSACTIONS_DB_PATH", str(db_path))

    import src.servers.transactions_server as module

    importlib.reload(module)  # re-reads settings/db path from the patched env var
    return module


def test_list_accounts(txn_server):
    out = txn_server.list_accounts()
    assert "error" not in out
    assert len(out["accounts"]) == len(ACCOUNTS)
    ids = {a["account_id"] for a in out["accounts"]}
    assert ids == {a["account_id"] for a in ACCOUNTS}


def test_get_account_summary_known_account(txn_server):
    out = txn_server.get_account_summary("A-1001")
    assert "error" not in out
    assert out["account_id"] == "A-1001"
    assert out["transaction_count"] > 0
    assert out["total_spend"] > 0
    assert len(out["spend_by_category"]) > 0


def test_get_account_summary_unknown_account(txn_server):
    out = txn_server.get_account_summary("A-9999")
    assert "error" in out


def test_search_transactions_filters_by_account_and_category(txn_server):
    out = txn_server.search_transactions(account_id="A-1001", category="groceries", limit=10)
    assert "error" not in out
    assert out["count"] <= 10
    for t in out["transactions"]:
        assert t["account_id"] == "A-1001"
        assert t["category"] == "groceries"


def test_search_transactions_limit_is_capped(txn_server):
    out = txn_server.search_transactions(limit=100000)
    assert out["count"] <= txn_server.MAX_SEARCH_LIMIT


def test_search_transactions_amount_range(txn_server):
    out = txn_server.search_transactions(min_amount=1000, limit=50)
    assert "error" not in out
    for t in out["transactions"]:
        assert t["amount"] >= 1000


def test_get_holdings(txn_server):
    out = txn_server.get_holdings("A-1002")
    assert "error" not in out
    assert out["account_id"] == "A-1002"
    assert isinstance(out["holdings"], list)


def test_get_holdings_unknown_account(txn_server):
    out = txn_server.get_holdings("A-9999")
    assert "error" in out


def test_flag_anomalies_finds_injected_patterns(txn_server):
    out = txn_server.flag_anomalies("A-1001")
    assert "error" not in out
    assert out["signal_count"] > 0
    types = {s["type"] for s in out["signals"]}
    assert types & {
        "amount_outlier",
        "duplicate_charge",
        "rapid_repeated_charges",
        "impossible_travel",
    }


def test_no_write_statements_in_module_source():
    """Static guard: the server must never issue INSERT/UPDATE/DELETE."""
    import inspect

    import src.servers.transactions_server as module

    source = inspect.getsource(module).upper()
    for keyword in ("INSERT INTO", "UPDATE ", "DELETE FROM", "DROP ", "ALTER "):
        assert keyword not in source
