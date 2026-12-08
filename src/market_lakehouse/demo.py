"""Synthetic landing files in each vendor's real payload shape: run the whole pipeline
with no API keys (and in CI). Numbers are random walks, not market data.

    market-lakehouse demo-data --days 400
"""

from __future__ import annotations

import math
import random
from datetime import UTC, date, datetime, timedelta
from email.utils import format_datetime

from .config import Settings, Watchlist
from .landing import write_landing


def trading_days(end: date, n: int) -> list[date]:
    days, d = [], end
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    return days[::-1]


def tiingo_payload(rng: random.Random, days: list[date], start_px: float) -> list[dict]:
    px, out = start_px, []
    drift, vol = rng.uniform(0.0001, 0.0006), rng.uniform(0.008, 0.025)
    for d in days:
        px *= math.exp(rng.gauss(drift, vol))
        o = px * (1 + rng.gauss(0, 0.003))
        out.append({
            "date": f"{d.isoformat()}T00:00:00.000Z", "open": round(o, 2),
            "high": round(max(o, px) * 1.004, 2), "low": round(min(o, px) * 0.996, 2),
            "close": round(px, 2), "volume": rng.randint(1_000_000, 50_000_000),
            "adjClose": round(px, 4), "adjHigh": None, "adjLow": None, "adjOpen": None,
            "adjVolume": None, "divCash": 0.0, "splitFactor": 1.0,
        })
    return out


def fred_payload(rng: random.Random, series_id: str, end: date, months: int) -> dict:
    level = {"CPIAUCSL": 300.0, "UNRATE": 4.0, "FEDFUNDS": 4.5, "DGS10": 4.2, "DGS2": 4.0,
             "DGS3MO": 4.3, "T10Y2Y": 0.2, "VIXCLS": 16.0, "UMCSENT": 70.0}.get(series_id, 1.0)
    obs = []
    for i in range(months):
        y, m = divmod(end.year * 12 + end.month - 1 - (months - 1 - i), 12)
        level = level * 1.0025 if series_id == "CPIAUCSL" else level + rng.gauss(0, 0.05)
        obs.append({"realtime_start": end.isoformat(), "realtime_end": end.isoformat(),
                    "date": date(y, m + 1, 1).isoformat(), "value": f"{level:.3f}"})
    obs.append({"realtime_start": end.isoformat(), "realtime_end": end.isoformat(),
                "date": end.isoformat(), "value": "."})
    return {"units": "lin", "count": len(obs), "observations": obs}


def edgar_payload(ticker: str, concept: str, end: date, rng: random.Random) -> dict:
    unit = "USD/shares" if concept.startswith("EarningsPerShare") else "USD"
    base = {"Revenues": 80e9, "NetIncomeLoss": 15e9, "EarningsPerShareDiluted": 4.0,
            "StockholdersEquity": 60e9}.get(concept, 1e9)
    facts = []
    for k, year in enumerate(range(end.year - 5, end.year)):
        filed = date(year + 1, 2, 15).isoformat()
        fact = {"end": date(year, 12, 31).isoformat(), "val": round(base * 1.08**k, 2),
                "accn": f"0000000000-{year % 100:02d}-000001", "fy": year, "fp": "FY",
                "form": "10-K", "filed": filed}
        if concept != "StockholdersEquity":
            fact["start"] = date(year, 1, 1).isoformat()
        facts.append(fact)
        # The same filing repeats a quarter; parse must drop it.
        facts.append({**fact, "start": date(year, 10, 1).isoformat(), "val": fact["val"] / 4,
                      "fp": "FY"} if "start" in fact else fact)
    return {"cik": 1000 + rng.randint(0, 9999), "taxonomy": "us-gaap", "tag": concept,
            "label": concept, "entityName": f"{ticker} (demo)", "units": {unit: facts}}


def rss_payload(feed: str, now: datetime, n: int = 5) -> str:
    items = "".join(
        f"<item><title>Demo {feed} release {i + 1}</title>"
        f"<link>https://example.com/{feed}/{i + 1}</link>"
        f"<description>&lt;p&gt;Synthetic summary {i + 1}.&lt;/p&gt;</description>"
        f"<pubDate>{format_datetime(now - timedelta(days=i))}</pubDate>"
        f"<guid>{feed}-{i + 1}</guid></item>"
        for i in range(n)
    )
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>{feed}</title>' \
           f"{items}</channel></rss>"


def write_demo(settings: Settings, wl: Watchlist, days: int = 400, seed: int = 7,
               end: date | None = None) -> int:
    rng = random.Random(seed)
    now = datetime.now(UTC)
    end = end or now.date()
    tdays = trading_days(end, days)
    n = 0
    for ticker in wl.tickers:
        payload = tiingo_payload(rng, tdays, rng.uniform(40, 500))
        write_landing(settings.landing_dir, "tiingo", ticker, payload, {"demo": True})
        n += 1
    for series_id in wl.fred_series:
        write_landing(settings.landing_dir, "fred", series_id,
                      fred_payload(rng, series_id, end, max(days // 21, 14)), {"demo": True})
        n += 1
    for ticker in wl.tickers[-3:]:
        for concept in wl.edgar_concepts:
            if concept.startswith("RevenueFromContract"):
                continue
            write_landing(settings.landing_dir, "edgar", f"{ticker}:{concept}",
                          edgar_payload(ticker, concept, end, rng), {"demo": True})
            n += 1
    for feed in wl.news_feeds:
        write_landing(settings.landing_dir, "news", feed, rss_payload(feed, now), {"demo": True})
        n += 1
    return n
