"""Deterministically generate a synthetic multi-account transactions dataset.

Builds `transactions.db` (SQLite) with three tables:
  - accounts: account metadata (owner, type, home city).
  - transactions: individual spend transactions, each labeled with a
    ground-truth `is_fraud` flag and `fraud_type` so the fraud benchmark
    questions have checkable answers.
  - holdings: a few equity positions per account, used by pricing/analytics
    benchmark questions (portfolio value, unrealized P/L).

Four fraud patterns are deliberately injected on top of normal spend:
  duplicate_charge        - same merchant/amount charged twice within minutes.
  large_outlier            - a single transaction far above the account's norm.
  impossible_travel        - two transactions in distant cities too close in time.
  rapid_repeated_charges   - a burst of many small charges in a short window.

Re-running this script is idempotent: it uses a fixed random seed and always
rebuilds the DB from scratch, so the output rows are identical every time.
"""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

SEED = 42
DB_PATH = Path(__file__).resolve().parent / "transactions.db"

ACCOUNTS = [
    {
        "account_id": "A-1001",
        "owner_name": "Alice Chen",
        "account_type": "checking",
        "home_city": "New York",
    },
    {
        "account_id": "A-1002",
        "owner_name": "Bilal Rahman",
        "account_type": "credit",
        "home_city": "San Francisco",
    },
    {
        "account_id": "A-1003",
        "owner_name": "Carla Nunes",
        "account_type": "checking",
        "home_city": "Chicago",
    },
    {
        "account_id": "A-1004",
        "owner_name": "Derek Osei",
        "account_type": "credit",
        "home_city": "Austin",
    },
    {
        "account_id": "A-1005",
        "owner_name": "Elena Petrova",
        "account_type": "checking",
        "home_city": "Seattle",
    },
    {
        "account_id": "A-1006",
        "owner_name": "Farhan Iqbal",
        "account_type": "credit",
        "home_city": "Boston",
    },
]

CITIES = [
    "New York",
    "San Francisco",
    "Chicago",
    "Austin",
    "Seattle",
    "Boston",
    "Miami",
    "Denver",
    "London",
    "Tokyo",
]

CATEGORY_MERCHANTS = {
    "groceries": ["Wholefoods Market", "Trader Joe's", "Safeway", "Kroger"],
    "dining": ["Chipotle", "Local Bistro", "Sushi House", "Starbucks"],
    "travel": ["Delta Airlines", "United Airlines", "Marriott Hotels", "Airbnb"],
    "entertainment": ["Netflix", "AMC Theatres", "Spotify", "Steam"],
    "utilities": ["ConEd Electric", "City Water Dept", "Comcast Internet", "Verizon Wireless"],
    "shopping": ["Amazon", "Target", "Best Buy", "Nike"],
    "healthcare": ["CVS Pharmacy", "Walgreens", "City Medical Group"],
    "transportation": ["Uber", "Lyft", "Shell Gas", "MTA Transit"],
    "subscription": ["Netflix", "Spotify", "NYT Digital", "iCloud Storage"],
    "cash_withdrawal": ["ATM Withdrawal"],
}

CATEGORY_AMOUNT_RANGE = {
    "groceries": (15, 180),
    "dining": (8, 90),
    "travel": (120, 1200),
    "entertainment": (8, 60),
    "utilities": (30, 220),
    "shopping": (10, 400),
    "healthcare": (10, 250),
    "transportation": (5, 80),
    "subscription": (5, 25),
    "cash_withdrawal": (20, 300),
}

CATEGORIES = list(CATEGORY_MERCHANTS.keys())

HOLDINGS_UNIVERSE = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA"]

START_DATE = datetime(2026, 1, 1)
END_DATE = datetime(2026, 6, 30)
TXNS_PER_ACCOUNT = 500


@dataclass
class Txn:
    account_id: str
    ts: datetime
    amount: float
    category: str
    merchant: str
    city: str
    description: str
    is_fraud: int = 0
    fraud_type: str | None = None


def _random_timestamp(rng: random.Random) -> datetime:
    span_seconds = int((END_DATE - START_DATE).total_seconds())
    return START_DATE + timedelta(seconds=rng.randint(0, span_seconds))


def _normal_txn(rng: random.Random, account_id: str, home_city: str) -> Txn:
    category = rng.choice(CATEGORIES)
    merchant = rng.choice(CATEGORY_MERCHANTS[category])
    lo, hi = CATEGORY_AMOUNT_RANGE[category]
    amount = round(rng.uniform(lo, hi), 2)
    # Transactions happen mostly in the account's home city, occasionally elsewhere (legit travel).
    city = home_city if rng.random() < 0.9 else rng.choice(CITIES)
    ts = _random_timestamp(rng)
    return Txn(
        account_id=account_id,
        ts=ts,
        amount=amount,
        category=category,
        merchant=merchant,
        city=city,
        description=f"{merchant} purchase",
    )


def _inject_duplicate_charge(rng: random.Random, account_id: str, home_city: str) -> list[Txn]:
    category = rng.choice(["shopping", "dining", "entertainment"])
    merchant = rng.choice(CATEGORY_MERCHANTS[category])
    lo, hi = CATEGORY_AMOUNT_RANGE[category]
    amount = round(rng.uniform(lo, hi), 2)
    base_ts = _random_timestamp(rng)
    gap = timedelta(minutes=rng.randint(1, 4), seconds=rng.randint(0, 59))
    txns = []
    for ts in (base_ts, base_ts + gap):
        txns.append(
            Txn(
                account_id=account_id,
                ts=ts,
                amount=amount,
                category=category,
                merchant=merchant,
                city=home_city,
                description=f"{merchant} purchase",
                is_fraud=1,
                fraud_type="duplicate_charge",
            )
        )
    return txns


def _inject_large_outlier(rng: random.Random, account_id: str, home_city: str) -> Txn:
    category = rng.choice(["shopping", "travel", "cash_withdrawal"])
    merchant = rng.choice(CATEGORY_MERCHANTS[category])
    lo, hi = CATEGORY_AMOUNT_RANGE[category]
    # 12-20x the normal high end for this category.
    amount = round(hi * rng.uniform(12, 20), 2)
    ts = _random_timestamp(rng)
    return Txn(
        account_id=account_id,
        ts=ts,
        amount=amount,
        category=category,
        merchant=merchant,
        city=home_city,
        description=f"{merchant} purchase",
        is_fraud=1,
        fraud_type="large_outlier",
    )


def _inject_impossible_travel(rng: random.Random, account_id: str, home_city: str) -> list[Txn]:
    other_city = rng.choice([c for c in CITIES if c != home_city])
    base_ts = _random_timestamp(rng)
    # Two distant-city charges less than 2 hours apart is physically implausible.
    gap = timedelta(minutes=rng.randint(20, 100))
    category = "dining"
    merchant_a = rng.choice(CATEGORY_MERCHANTS[category])
    merchant_b = rng.choice(CATEGORY_MERCHANTS[category])
    lo, hi = CATEGORY_AMOUNT_RANGE[category]
    txns = [
        Txn(
            account_id=account_id,
            ts=base_ts,
            amount=round(rng.uniform(lo, hi), 2),
            category=category,
            merchant=merchant_a,
            city=home_city,
            description=f"{merchant_a} purchase",
            is_fraud=1,
            fraud_type="impossible_travel",
        ),
        Txn(
            account_id=account_id,
            ts=base_ts + gap,
            amount=round(rng.uniform(lo, hi), 2),
            category=category,
            merchant=merchant_b,
            city=other_city,
            description=f"{merchant_b} purchase",
            is_fraud=1,
            fraud_type="impossible_travel",
        ),
    ]
    return txns


def _inject_rapid_repeated_charges(
    rng: random.Random, account_id: str, home_city: str
) -> list[Txn]:
    category = "transportation"
    merchant = rng.choice(CATEGORY_MERCHANTS[category])
    lo, hi = CATEGORY_AMOUNT_RANGE[category]
    base_ts = _random_timestamp(rng)
    txns = []
    for i in range(rng.randint(5, 7)):
        ts = base_ts + timedelta(seconds=20 * i + rng.randint(0, 10))
        txns.append(
            Txn(
                account_id=account_id,
                ts=ts,
                amount=round(rng.uniform(lo, hi), 2),
                category=category,
                merchant=merchant,
                city=home_city,
                description=f"{merchant} charge",
                is_fraud=1,
                fraud_type="rapid_repeated_charges",
            )
        )
    return txns


def generate_transactions() -> list[Txn]:
    rng = random.Random(SEED)
    all_txns: list[Txn] = []
    for account in ACCOUNTS:
        account_id = account["account_id"]
        home_city = account["home_city"]
        normal = [_normal_txn(rng, account_id, home_city) for _ in range(TXNS_PER_ACCOUNT)]
        all_txns.extend(normal)
        all_txns.extend(_inject_duplicate_charge(rng, account_id, home_city))
        all_txns.append(_inject_large_outlier(rng, account_id, home_city))
        all_txns.extend(_inject_impossible_travel(rng, account_id, home_city))
        all_txns.extend(_inject_rapid_repeated_charges(rng, account_id, home_city))
    all_txns.sort(key=lambda t: (t.account_id, t.ts))
    return all_txns


def generate_holdings() -> list[tuple[str, str, float, float]]:
    rng = random.Random(SEED + 1)
    rows = []
    for account in ACCOUNTS:
        account_id = account["account_id"]
        symbols = rng.sample(HOLDINGS_UNIVERSE, k=rng.randint(1, 3))
        for symbol in symbols:
            quantity = round(rng.uniform(5, 150), 2)
            avg_cost = round(rng.uniform(50, 450), 2)
            rows.append((account_id, symbol, quantity, avg_cost))
    return rows


def build_database(db_path: Path = DB_PATH) -> None:
    """Rebuild the SQLite database from scratch, deterministically."""
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE accounts (
                account_id TEXT PRIMARY KEY,
                owner_name TEXT NOT NULL,
                account_type TEXT NOT NULL,
                home_city TEXT NOT NULL
            )
            """)
        cur.execute("""
            CREATE TABLE transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id TEXT NOT NULL REFERENCES accounts(account_id),
                ts TEXT NOT NULL,
                amount REAL NOT NULL,
                category TEXT NOT NULL,
                merchant TEXT NOT NULL,
                city TEXT NOT NULL,
                description TEXT NOT NULL,
                is_fraud INTEGER NOT NULL DEFAULT 0,
                fraud_type TEXT
            )
            """)
        cur.execute("""
            CREATE TABLE holdings (
                account_id TEXT NOT NULL REFERENCES accounts(account_id),
                symbol TEXT NOT NULL,
                quantity REAL NOT NULL,
                avg_cost REAL NOT NULL,
                PRIMARY KEY (account_id, symbol)
            )
            """)
        cur.execute("CREATE INDEX idx_transactions_account ON transactions(account_id)")
        cur.execute("CREATE INDEX idx_transactions_ts ON transactions(ts)")

        cur.executemany(
            "INSERT INTO accounts (account_id, owner_name, account_type, home_city) VALUES (?, ?, ?, ?)",
            [
                (a["account_id"], a["owner_name"], a["account_type"], a["home_city"])
                for a in ACCOUNTS
            ],
        )

        txns = generate_transactions()
        cur.executemany(
            """
            INSERT INTO transactions
                (account_id, ts, amount, category, merchant, city, description, is_fraud, fraud_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    t.account_id,
                    t.ts.isoformat(),
                    t.amount,
                    t.category,
                    t.merchant,
                    t.city,
                    t.description,
                    t.is_fraud,
                    t.fraud_type,
                )
                for t in txns
            ],
        )

        holdings = generate_holdings()
        cur.executemany(
            "INSERT INTO holdings (account_id, symbol, quantity, avg_cost) VALUES (?, ?, ?, ?)",
            holdings,
        )

        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    build_database()
    conn = sqlite3.connect(DB_PATH)
    try:
        n_txns = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        n_fraud = conn.execute("SELECT COUNT(*) FROM transactions WHERE is_fraud = 1").fetchone()[0]
        n_accounts = conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
        n_holdings = conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0]
        print(
            f"Built {DB_PATH} — accounts={n_accounts} transactions={n_txns} "
            f"(fraud-labeled={n_fraud}) holdings={n_holdings}"
        )
    finally:
        conn.close()
