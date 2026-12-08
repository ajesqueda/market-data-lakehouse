from __future__ import annotations

from pathlib import Path

import pytest

from market_lakehouse.config import Settings, Watchlist


class FakeResponse:
    def __init__(self, status: int = 200, json_data=None, text: str = "", headers=None):
        self.status_code = status
        self._json = json_data
        self.text = text
        self.headers = headers or {}

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"{self.status_code}", response=self)


class FakeSession:
    """Answers GETs from a list of (url substring, response) pairs, records every call."""

    def __init__(self, routes):
        self.routes = routes
        self.calls: list[tuple[str, dict]] = []
        self.headers: dict = {}

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        for needle, resp in self.routes:
            if needle in url:
                return resp(url, params) if callable(resp) else resp
        return FakeResponse(404, {"detail": "not found"})


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        lake_uri=str(tmp_path / "lake"),
        landing_dir=tmp_path / "landing",
        state_dir=tmp_path / "state",
        warehouse_path=tmp_path / "warehouse.duckdb",
        tiingo_key="tiingo-secret-123",
        alphavantage_key="av-secret-456",
        fred_key="fred-secret-789",
        sec_user_agent="market-data-lakehouse test@example.com",
    )


@pytest.fixture
def watchlist() -> Watchlist:
    return Watchlist(
        tickers=["SPY", "AAPL", "MSFT"],
        fred_series={"DGS10": "10y", "CPIAUCSL": "cpi"},
        news_feeds={"fed_press": "https://example.com/fed.xml"},
        edgar_concepts=["Revenues", "NetIncomeLoss"],
        backfill_start="2024-01-01",
        refetch_days=5,
        benchmark="SPY",
    )
