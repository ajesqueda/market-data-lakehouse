"""Pull each source into the landing zone. One failing ticker or feed never stops the rest."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .config import Settings, Watchlist
from .http import Client
from .http import redact as _redact
from .landing import utc_now, write_landing
from .sources import alphavantage, edgar, fred, news, tiingo
from .state import State

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    written: int = 0
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)

    def merge(self, other: IngestResult) -> IngestResult:
        self.written += other.written
        self.skipped += other.skipped
        self.failed.update(other.failed)
        return self


def _start(state: State, key: str, backfill: str, refetch_days: int) -> date:
    last = state.get(key)
    if last is None:
        return date.fromisoformat(backfill)
    return date.fromisoformat(last) - timedelta(days=refetch_days)


def ingest_prices(
    settings: Settings, wl: Watchlist, state: State, today: date | None = None,
    tiingo_http: Client | None = None, av_http: Client | None = None,
) -> IngestResult:
    today = today or utc_now().date()
    result = IngestResult()
    if not settings.tiingo_key and not settings.alphavantage_key:
        result.skipped.append("prices: no TIINGO_API_KEY or ALPHAVANTAGE_API_KEY")
        return result
    for ticker in wl.tickers:
        key = f"prices:{ticker}"
        start = _start(state, key, wl.backfill_start, wl.refetch_days)
        error = "no TIINGO_API_KEY"
        if settings.tiingo_key:
            try:
                tiingo_http = tiingo_http or tiingo.client(settings.tiingo_key)
                payload, params = tiingo.fetch_prices(tiingo_http, ticker, start, today)
                write_landing(settings.landing_dir, tiingo.SOURCE, ticker, payload, params)
                result.written += 1
                if payload:
                    state.set(key, max(r["date"][:10] for r in payload))
                continue
            except Exception as exc:  # logged, then the backup is tried
                error = f"{type(exc).__name__}: {exc}"
                log.warning("tiingo %s failed: %s", ticker, error)
        if settings.alphavantage_key:
            try:
                av_http = av_http or alphavantage.client()
                payload, params = alphavantage.fetch_prices(
                    av_http, ticker, settings.alphavantage_key)
                write_landing(settings.landing_dir, alphavantage.SOURCE, ticker, payload,
                              _redact(params))
                result.written += 1
                continue
            except Exception as exc:
                error += f"; alphavantage {type(exc).__name__}: {exc}"
        result.failed[key] = error
    return result


def ingest_macro(
    settings: Settings, wl: Watchlist, state: State, http: Client | None = None,
) -> IngestResult:
    result = IngestResult()
    if not settings.fred_key:
        result.skipped.append("macro: no FRED_API_KEY")
        return result
    http = http or fred.client()
    for series_id in wl.fred_series:
        key = f"fred:{series_id}"
        # Monthly series get revised, so re-pull a little over a year back.
        start = _start(state, key, wl.backfill_start, 400)
        try:
            payload, params = fred.fetch_series(http, series_id, start, settings.fred_key)
            write_landing(settings.landing_dir, fred.SOURCE, series_id, payload, _redact(params))
            result.written += 1
            dates = [o["date"] for o in payload["observations"] if o.get("value") != "."]
            if dates:
                state.set(key, max(dates))
        except Exception as exc:
            result.failed[key] = f"{type(exc).__name__}: {exc}"
    return result


def ingest_fundamentals(
    settings: Settings, wl: Watchlist, state: State, now: datetime | None = None,
    http: Client | None = None,
) -> IngestResult:
    result = IngestResult()
    now = now or utc_now()
    last = state.get("edgar:last_run")
    if last and now - datetime.fromisoformat(last) < timedelta(days=wl.edgar_refresh_days):
        result.skipped.append(f"edgar: refreshed less than {wl.edgar_refresh_days} days ago")
        return result
    if not settings.sec_user_agent:
        result.skipped.append("edgar: no SEC_USER_AGENT")
        return result
    http = http or edgar.client(settings.sec_user_agent)
    try:
        ciks = edgar.ticker_to_cik(http)
    except Exception as exc:
        result.failed["edgar:tickers"] = f"{type(exc).__name__}: {exc}"
        return result
    for ticker in wl.tickers:
        cik = ciks.get(ticker) or ciks.get(ticker.replace("-", "."))
        if cik is None:
            result.skipped.append(f"edgar: {ticker} has no CIK")
            continue
        for concept in wl.edgar_concepts:
            try:
                payload = edgar.fetch_concept(http, cik, concept)
            except Exception as exc:
                result.failed[f"edgar:{ticker}:{concept}"] = f"{type(exc).__name__}: {exc}"
                continue
            if payload is None:  # funds and some companies don't report every concept
                continue
            write_landing(settings.landing_dir, edgar.SOURCE, f"{ticker}:{concept}", payload,
                          {"cik": cik, "concept": concept})
            result.written += 1
    if not result.failed:
        state.set("edgar:last_run", now.isoformat())
    return result


def ingest_news(
    settings: Settings, wl: Watchlist, http: Client | None = None,
) -> IngestResult:
    result = IngestResult()
    http = http or news.client(settings.sec_user_agent)
    for name, url in wl.news_feeds.items():
        try:
            payload, params = news.fetch_feed(http, url)
            write_landing(settings.landing_dir, news.SOURCE, name, payload, params)
            result.written += 1
        except Exception as exc:
            result.failed[f"news:{name}"] = f"{type(exc).__name__}: {exc}"
    return result


SOURCES = ("prices", "macro", "fundamentals", "news")


def ingest(settings: Settings, wl: Watchlist, only: tuple[str, ...] = SOURCES) -> IngestResult:
    state = State(settings.state_dir / "ingest.json")
    result = IngestResult()
    if "prices" in only:
        result.merge(ingest_prices(settings, wl, state))
    if "macro" in only:
        result.merge(ingest_macro(settings, wl, state))
    if "fundamentals" in only:
        result.merge(ingest_fundamentals(settings, wl, state))
    if "news" in only:
        result.merge(ingest_news(settings, wl))
    for reason in result.skipped:
        log.info("skipped %s", reason)
    for key, error in result.failed.items():
        log.error("failed %s: %s", key, error)
    return result
