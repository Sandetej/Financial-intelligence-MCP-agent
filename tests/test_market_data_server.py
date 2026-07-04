"""Tests for the market data MCP server, with yfinance mocked so no network calls happen."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd

from src.servers import market_data_server as module


def _history_df(rows):
    index = pd.to_datetime([r["date"] for r in rows])
    df = pd.DataFrame(
        {
            "Open": [r["open"] for r in rows],
            "High": [r["high"] for r in rows],
            "Low": [r["low"] for r in rows],
            "Close": [r["close"] for r in rows],
            "Volume": [r["volume"] for r in rows],
        },
        index=index,
    )
    return df


def test_get_quote_happy_path():
    rows = [
        {"date": "2026-06-01", "open": 100, "high": 102, "low": 99, "close": 100.0, "volume": 1000},
        {
            "date": "2026-06-02",
            "open": 100,
            "high": 106,
            "low": 100,
            "close": 105.0,
            "volume": 2000,
        },
    ]
    fake_ticker = MagicMock()
    fake_ticker.history.return_value = _history_df(rows)

    with patch.object(module.yf, "Ticker", return_value=fake_ticker):
        out = module.get_quote("aapl")

    assert out["symbol"] == "AAPL"
    assert out["price"] == 105.0
    assert out["volume"] == 2000
    assert out["day_change_pct"] == 5.0


def test_get_quote_bad_symbol_returns_structured_error_not_crash():
    fake_ticker = MagicMock()
    fake_ticker.history.return_value = pd.DataFrame()

    with patch.object(module.yf, "Ticker", return_value=fake_ticker):
        out = module.get_quote("NOTASYMBOL")

    assert "error" in out


def test_get_quote_provider_exception_is_caught():
    fake_ticker = MagicMock()
    fake_ticker.history.side_effect = RuntimeError("network down")

    with patch.object(module.yf, "Ticker", return_value=fake_ticker):
        out = module.get_quote("AAPL")

    assert "error" in out


def test_get_historical_caps_row_count():
    n = module.MAX_HISTORICAL_ROWS + 50
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    rows = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "open": 100,
            "high": 101,
            "low": 99,
            "close": 100 + i * 0.1,
            "volume": 1000 + i,
        }
        for i, d in enumerate(dates)
    ]
    fake_ticker = MagicMock()
    fake_ticker.history.return_value = _history_df(rows)

    with patch.object(module.yf, "Ticker", return_value=fake_ticker):
        out = module.get_historical("AAPL", period="1y", interval="1d")

    assert len(out["rows"]) == module.MAX_HISTORICAL_ROWS


def test_get_historical_empty_returns_error():
    fake_ticker = MagicMock()
    fake_ticker.history.return_value = pd.DataFrame()

    with patch.object(module.yf, "Ticker", return_value=fake_ticker):
        out = module.get_historical("NOTASYMBOL")

    assert "error" in out


def test_get_company_info_happy_path():
    fake_ticker = MagicMock()
    fake_ticker.info = {
        "longName": "Apple Inc.",
        "sector": "Technology",
        "marketCap": 3_000_000_000_000,
        "trailingPE": 30.5,
        "fiftyDayAverage": 190.0,
        "twoHundredDayAverage": 180.0,
        "regularMarketPrice": 195.0,
    }

    with patch.object(module.yf, "Ticker", return_value=fake_ticker):
        out = module.get_company_info("AAPL")

    assert out["name"] == "Apple Inc."
    assert out["sector"] == "Technology"
    assert out["trailing_pe"] == 30.5


def test_get_company_info_empty_returns_error():
    fake_ticker = MagicMock()
    fake_ticker.info = {}

    with patch.object(module.yf, "Ticker", return_value=fake_ticker):
        out = module.get_company_info("NOTASYMBOL")

    assert "error" in out
