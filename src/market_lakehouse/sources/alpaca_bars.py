"""Alpaca daily bars (read-only market data, history from 2016): fair test and whole market.

Why not Tiingo here: its free plan allows 500 symbols a month and 50 calls an hour, and
the nightly run shares that quota. Alpaca allows 200 calls a minute, and `asof` resolves
a symbol to the company that used it on that day, which matters for reused tickers.
Prices are adjusted for splits, dividends and spin-offs.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterator
from datetime import date

import requests

from ..http import Client

log = logging.getLogger(__name__)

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


def fetch_bars(http: Client, symbols: list[str], start: date, end: date) -> Iterator[list[dict]]:
    """Pages of adjusted daily bars for many symbols. A symbol Alpaca refuses is dropped,
    not the whole batch: the batch is split until the bad one is alone."""
    params = {"symbols": ",".join(symbols), "timeframe": "1Day", "start": start.isoformat(),
              "end": end.isoformat(), "limit": 10_000, "adjustment": "all", "feed": "sip"}
    while True:
        try:
            page = http.get(URL, params).json()
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code != 400 or "page_token" in params:
                raise
            if len(symbols) == 1:
                log.warning("alpaca does not know %s", symbols[0])
                return
            half = len(symbols) // 2
            yield from fetch_bars(http, symbols[:half], start, end)
            yield from fetch_bars(http, symbols[half:], start, end)
            return
        yield [{"symbol": s, "trade_date": date.fromisoformat(b["t"][:10]), "open": float(b["o"]),
                "high": float(b["h"]), "low": float(b["l"]), "close": float(b["c"]),
                "volume": int(b["v"])}
               for s, bars in (page.get("bars") or {}).items() for b in bars]
        if not page.get("next_page_token"):
            return
        params["page_token"] = page["next_page_token"]
