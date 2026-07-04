"""Tests for the synthetic data generator: determinism and shape of the seed data."""

from __future__ import annotations

import sqlite3

from src.data.seed_transactions import ACCOUNTS, build_database


def test_build_database_is_deterministic(tmp_path):
    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"
    build_database(db_a)
    build_database(db_b)

    def dump(path):
        conn = sqlite3.connect(path)
        rows = conn.execute(
            "SELECT account_id, ts, amount, category, merchant, city, is_fraud, fraud_type FROM transactions ORDER BY id"
        ).fetchall()
        conn.close()
        return rows

    assert dump(db_a) == dump(db_b)


def test_build_database_shape(tmp_path):
    db_path = tmp_path / "t.db"
    build_database(db_path)
    conn = sqlite3.connect(db_path)
    try:
        n_accounts = conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
        assert n_accounts == len(ACCOUNTS)

        n_txns = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        assert n_txns > 2000

        n_fraud = conn.execute("SELECT COUNT(*) FROM transactions WHERE is_fraud = 1").fetchone()[0]
        assert n_fraud > 0

        fraud_types = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT fraud_type FROM transactions WHERE is_fraud = 1"
            ).fetchall()
        }
        assert fraud_types == {
            "duplicate_charge",
            "large_outlier",
            "impossible_travel",
            "rapid_repeated_charges",
        }

        min_amount = conn.execute("SELECT MIN(amount) FROM transactions").fetchone()[0]
        assert min_amount > 0

        n_holdings = conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0]
        assert n_holdings > 0
    finally:
        conn.close()
