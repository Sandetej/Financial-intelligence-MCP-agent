"""Central configuration, loaded from environment variables / .env.

Keeps the model provider swappable (openai <-> anthropic) via env vars only,
so no code changes are needed to change providers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    openai_api_key: str | None
    anthropic_api_key: str | None
    transactions_db_path: Path
    log_level: str


def get_settings() -> Settings:
    """Read settings fresh from the environment on each call."""
    db_path_raw = os.getenv("TRANSACTIONS_DB_PATH", "src/data/transactions.db")
    db_path = Path(db_path_raw)
    if not db_path.is_absolute():
        db_path = REPO_ROOT / db_path

    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "openai").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        transactions_db_path=db_path,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )
