"""Alpaca PAPER trading client: account, positions, orders. Refuses any live endpoint.

Only https://paper-api.alpaca.markets is accepted. Live trading would need a different
host, and this module raises before sending a single request to one, so a copied live
key or a typo in .env can never place a real order.
"""

from __future__ import annotations

from dataclasses import dataclass

import requests

PAPER_URL = "https://paper-api.alpaca.markets"


class NotPaperError(RuntimeError):
    """The configured Alpaca endpoint is not the paper endpoint."""


def check_paper(base_url: str) -> str:
    url = (base_url or "").rstrip("/")
    if url != PAPER_URL:
        raise NotPaperError(f"refusing Alpaca endpoint {url!r}: only {PAPER_URL} is allowed")
    return url


@dataclass(frozen=True)
class Position:
    ticker: str
    qty: float
    market_value: float


class PaperBroker:
    def __init__(self, key_id: str, secret: str, base_url: str = PAPER_URL,
                 session: requests.Session | None = None, timeout: float = 30.0) -> None:
        if not (key_id and secret):
            raise ValueError("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are required")
        self.base = check_paper(base_url)
        self.http = session or requests.Session()
        self.headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
        self.timeout = timeout

    def _call(self, method: str, path: str, **kw):
        resp = self.http.request(method, f"{self.base}{path}", headers=self.headers,
                                 timeout=self.timeout, **kw)
        if resp.status_code >= 400:
            # Alpaca's error body never echoes the key; the request headers are not logged.
            raise RuntimeError(f"Alpaca {method} {path}: HTTP {resp.status_code} "
                               f"{resp.text[:300]}")
        return resp.json() if resp.text else None

    def account(self) -> dict:
        return self._call("GET", "/v2/account")

    def positions(self) -> list[Position]:
        return [Position(p["symbol"], float(p["qty"]), float(p["market_value"]))
                for p in self._call("GET", "/v2/positions")]

    def submit_notional(self, ticker: str, side: str, notional: float,
                        client_order_id: str) -> dict:
        """Market order for a dollar amount (fractional shares), good for the day."""
        if side not in ("buy", "sell"):
            raise ValueError(side)
        return self._call("POST", "/v2/orders", json={
            "symbol": ticker, "side": side, "type": "market", "time_in_force": "day",
            "notional": f"{notional:.2f}", "client_order_id": client_order_id})

    def close_position(self, ticker: str) -> dict:
        return self._call("DELETE", f"/v2/positions/{ticker}")

    def orders(self, status: str = "all", limit: int = 100) -> list[dict]:
        return self._call("GET", "/v2/orders", params={"status": status, "limit": limit})
