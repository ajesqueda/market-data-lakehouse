"""Alpaca daily bars (read-only market data, history from 2016), for the fair test.

Why not Tiingo here: its free plan allows 500 symbols a month and 50 calls an hour, and
the nightly run shares that quota. Alpaca allows 200 calls a minute, and `asof` resolves
a symbol to the company that used it on that day, which matters for reused tickers.
Prices are adjusted for splits, dividends and spin-offs.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date

from ..http import Client

URL = "https://data.alpaca.markets/v2/stocks/bars"
FIRST_DAY = date(2016, 1, 4)


def client(key_id: str, secret: str) -> Client:
    return Client(min_interval=0.35, headers={"APCA-API-KEY-ID": key_id,
                                              "APCA-API-SECRET-KEY": secret})


def fetch_closes(http: Client, symbols: list[str], start: date, end: date,
                 asof: date) -> dict[str, dict[date, float]]:
    """symbol -> day -> adjusted close. Symbols without data are left out."""
    params = {"symbols": ",".join(symbols), "timeframe": "1Day", "start": start.isoformat(),
              "end": end.isoformat(), "limit": 10_000, "adjustment": "all",
              "asof": asof.isoformat(), "feed": "sip"}
    out: dict[str, dict[date, float]] = defaultdict(dict)
    while True:
        page = http.get(URL, params).json()
        for symbol, bars in (page.get("bars") or {}).items():
            for bar in bars:
                out[symbol][date.fromisoformat(bar["t"][:10])] = float(bar["c"])
        token = page.get("next_page_token")
        if not token:
            return dict(out)
        params["page_token"] = token
