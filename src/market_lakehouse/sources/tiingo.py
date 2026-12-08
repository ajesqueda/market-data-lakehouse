"""Tiingo end-of-day prices (primary price source, adjusted for splits and dividends)."""

from __future__ import annotations

from datetime import date, datetime

from ..http import Client, SourceError

SOURCE = "tiingo"
RANK = 1  # lower wins when two sources report the same ticker/day
URL = "https://api.tiingo.com/tiingo/daily/{ticker}/prices"


def client(api_key: str) -> Client:
    # Token in a header, not the URL, so it can't leak into logs or landing files.
    return Client(min_interval=1.0, headers={"Authorization": f"Token {api_key}"})


def fetch_prices(http: Client, ticker: str, start: date, end: date) -> tuple[list, dict]:
    params = {"startDate": start.isoformat(), "endDate": end.isoformat(), "format": "json"}
    payload = http.get(URL.format(ticker=ticker.lower()), params).json()
    if not isinstance(payload, list):
        raise SourceError(f"tiingo {ticker}: {payload!r:.200}")
    return payload, params


def _f(row: dict, key: str) -> float | None:
    value = row.get(key)
    return None if value is None else float(value)


def parse(payload: list, entity: str, fetched_at: datetime) -> list[dict]:
    rows = []
    for r in payload:
        rows.append({
            "ticker": entity.upper(),
            "trade_date": date.fromisoformat(r["date"][:10]),
            "open": _f(r, "open"),
            "high": _f(r, "high"),
            "low": _f(r, "low"),
            "close": _f(r, "close"),
            "adj_close": _f(r, "adjClose"),
            "volume": None if r.get("volume") is None else int(r["volume"]),
            "dividend": _f(r, "divCash"),
            "split_factor": _f(r, "splitFactor"),
            "source": SOURCE,
            "source_rank": RANK,
            "fetched_at": fetched_at,
        })
    return rows
