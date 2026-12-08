"""Alpha Vantage daily prices: backup only, used when Tiingo fails for a ticker.

The free key allows about 25 calls a day and returns the last 100 trading days, unadjusted
(adjusted series are a premium endpoint). Gold uses Tiingo's adjusted close whenever it has it.
"""

from __future__ import annotations

from datetime import date, datetime

from ..http import Client, SourceError

SOURCE = "alphavantage"
RANK = 2
URL = "https://www.alphavantage.co/query"
ERROR_KEYS = ("Error Message", "Note", "Information")


def client() -> Client:
    return Client(min_interval=15.0)


def fetch_prices(http: Client, ticker: str, api_key: str) -> tuple[dict, dict]:
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": ticker.replace("-", "."),
        "outputsize": "compact",
        "apikey": api_key,
    }
    payload = http.get(URL, params).json()
    for key in ERROR_KEYS:
        if key in payload:
            raise SourceError(f"alphavantage {ticker}: {payload[key]:.200}")
    if "Time Series (Daily)" not in payload:
        raise SourceError(f"alphavantage {ticker}: unexpected payload keys {list(payload)}")
    return payload, params


def parse(payload: dict, entity: str, fetched_at: datetime) -> list[dict]:
    rows = []
    for day, v in (payload.get("Time Series (Daily)") or {}).items():
        rows.append({
            "ticker": entity.upper(),
            "trade_date": date.fromisoformat(day),
            "open": float(v["1. open"]),
            "high": float(v["2. high"]),
            "low": float(v["3. low"]),
            "close": float(v["4. close"]),
            "adj_close": None,
            "volume": int(float(v["5. volume"])),
            "dividend": None,
            "split_factor": None,
            "source": SOURCE,
            "source_rank": RANK,
            "fetched_at": fetched_at,
        })
    return rows
