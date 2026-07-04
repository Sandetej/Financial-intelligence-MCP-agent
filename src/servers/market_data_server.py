"""MCP server exposing market data tools backed by yfinance (no API key needed).

The yfinance calls are isolated behind the three functions below so the
provider can be swapped later (e.g. Alpha Vantage, Finnhub) by rewriting only
this module — callers and the MCP tool signatures stay the same.
"""

from __future__ import annotations

import yfinance as yf
from mcp.server.fastmcp import FastMCP

from src.common.config import get_settings
from src.common.logging import get_logger

settings = get_settings()
logger = get_logger(__name__, settings.log_level)

mcp = FastMCP("market_data")

MAX_HISTORICAL_ROWS = 200


@mcp.tool()
def get_quote(symbol: str) -> dict:
    """Get the latest price, day change percent, and volume for a ticker symbol."""
    symbol = symbol.strip().upper()
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5d", interval="1d")
        if hist.empty:
            return {"error": f"No price data found for symbol: {symbol}"}

        last = hist.iloc[-1]
        prev_close = float(hist.iloc[-2]["Close"]) if len(hist) >= 2 else float(last["Close"])
        price = float(last["Close"])
        change_pct = ((price - prev_close) / prev_close) * 100 if prev_close else 0.0

        return {
            "symbol": symbol,
            "price": round(price, 2),
            "day_change_pct": round(change_pct, 2),
            "volume": int(last["Volume"]),
            "as_of": str(hist.index[-1].date()),
        }
    except Exception as e:  # yfinance/network errors vary widely; never crash the server.
        logger.exception("get_quote failed for %s", symbol)
        return {"error": f"Failed to fetch quote for {symbol}: {e}"}


@mcp.tool()
def get_historical(symbol: str, period: str = "1mo", interval: str = "1d") -> dict:
    """Get historical OHLCV rows for a ticker. `period` e.g. '1mo','3mo','1y';
    `interval` e.g. '1d','1wk'. Row count is capped to keep responses compact."""
    symbol = symbol.strip().upper()
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period=period, interval=interval)
        if hist.empty:
            return {"error": f"No historical data found for symbol: {symbol}"}

        if len(hist) > MAX_HISTORICAL_ROWS:
            hist = hist.iloc[-MAX_HISTORICAL_ROWS:]

        rows = [
            {
                "date": str(idx.date()),
                "open": round(float(r["Open"]), 2),
                "high": round(float(r["High"]), 2),
                "low": round(float(r["Low"]), 2),
                "close": round(float(r["Close"]), 2),
                "volume": int(r["Volume"]),
            }
            for idx, r in hist.iterrows()
        ]
        return {"symbol": symbol, "period": period, "interval": interval, "rows": rows}
    except Exception as e:
        logger.exception("get_historical failed for %s", symbol)
        return {"error": f"Failed to fetch historical data for {symbol}: {e}"}


@mcp.tool()
def get_company_info(symbol: str) -> dict:
    """Get company name, sector, market cap, P/E, and 50-/200-day moving averages."""
    symbol = symbol.strip().upper()
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        if not info or info.get("regularMarketPrice") is None and info.get("previousClose") is None:
            return {"error": f"No company info found for symbol: {symbol}"}

        return {
            "symbol": symbol,
            "name": info.get("longName") or info.get("shortName"),
            "sector": info.get("sector"),
            "market_cap": info.get("marketCap"),
            "trailing_pe": info.get("trailingPE"),
            "fifty_day_avg": info.get("fiftyDayAverage"),
            "two_hundred_day_avg": info.get("twoHundredDayAverage"),
        }
    except Exception as e:
        logger.exception("get_company_info failed for %s", symbol)
        return {"error": f"Failed to fetch company info for {symbol}: {e}"}


if __name__ == "__main__":
    mcp.run(transport="stdio")
