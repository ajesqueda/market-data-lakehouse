"""Settings from the environment (.env) and the watchlist (config/watchlist.yml)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader: KEY=value lines, existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Watchlist:
    tickers: list[str]
    fred_series: dict[str, str]
    news_feeds: dict[str, str]
    edgar_concepts: list[str]
    edgar_refresh_days: int = 7
    backfill_start: str = "2015-01-01"
    refetch_days: int = 5
    benchmark: str = "SPY"

    @classmethod
    def load(cls, path: Path | None = None) -> Watchlist:
        path = path or Path(os.environ.get("WATCHLIST", ROOT / "config" / "watchlist.yml"))
        raw = yaml.safe_load(Path(path).read_text())
        edgar = raw.get("edgar") or {}
        tickers = [str(t).upper() for t in raw.get("tickers", [])]
        if len(set(tickers)) != len(tickers):
            raise ValueError("watchlist has a duplicate ticker")
        return cls(
            tickers=tickers,
            fred_series=dict(raw.get("fred_series") or {}),
            news_feeds=dict(raw.get("news_feeds") or {}),
            edgar_concepts=list(edgar.get("concepts") or []),
            edgar_refresh_days=int(edgar.get("refresh_days", 7)),
            backfill_start=str(raw.get("backfill_start", "2015-01-01")),
            refetch_days=int(raw.get("refetch_days", 5)),
            benchmark=str(raw.get("benchmark", "SPY")).upper(),
        )


@dataclass(frozen=True)
class Settings:
    lake_uri: str
    landing_dir: Path
    state_dir: Path
    warehouse_path: Path
    tiingo_key: str = field(repr=False, default="")
    alphavantage_key: str = field(repr=False, default="")
    fred_key: str = field(repr=False, default="")
    sec_user_agent: str = ""
    databricks_host: str = ""
    databricks_token: str = field(repr=False, default="")
    databricks_volume: str = "/Volumes/workspace/markets/from_airlab"
    alpaca_key_id: str = field(repr=False, default="")
    alpaca_secret: str = field(repr=False, default="")
    alpaca_base_url: str = "https://paper-api.alpaca.markets"
    paper_github_token: str = field(repr=False, default="")

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        landing = Path(os.environ.get("LANDING_DIR", ROOT / "data" / "landing"))
        lake = os.environ.get("LAKE_URI", str(ROOT / "data" / "lake"))
        if "://" not in lake:
            lake = str(Path(lake).resolve())
        return cls(
            lake_uri=lake.rstrip("/"),
            landing_dir=landing,
            state_dir=Path(os.environ.get("STATE_DIR", landing.parent / "state")),
            warehouse_path=Path(
                os.environ.get("WAREHOUSE_PATH", ROOT / "data" / "warehouse.duckdb")
            ),
            tiingo_key=os.environ.get("TIINGO_API_KEY", ""),
            alphavantage_key=os.environ.get("ALPHAVANTAGE_API_KEY", ""),
            fred_key=os.environ.get("FRED_API_KEY", ""),
            sec_user_agent=os.environ.get("SEC_USER_AGENT", ""),
            databricks_host=os.environ.get("DATABRICKS_HOST", ""),
            databricks_token=os.environ.get("DATABRICKS_TOKEN", ""),
            databricks_volume=os.environ.get(
                "DATABRICKS_VOLUME", "/Volumes/workspace/markets/from_airlab"),
            alpaca_key_id=os.environ.get("ALPACA_API_KEY_ID", ""),
            alpaca_secret=os.environ.get("ALPACA_API_SECRET_KEY", ""),
            alpaca_base_url=os.environ.get("ALPACA_BASE_URL",
                                           "https://paper-api.alpaca.markets"),
            paper_github_token=os.environ.get("PAPER_GITHUB_TOKEN", ""),
        )

    def table_uri(self, layer: str, name: str) -> str:
        return f"{self.lake_uri}/{layer}/{name}"
