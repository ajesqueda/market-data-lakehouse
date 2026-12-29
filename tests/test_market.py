"""Whole-market tables: symbol filter, adjustments, resume after a failure, snapshot."""

from datetime import UTC, date, datetime, timedelta

import duckdb
import pytest

from market_lakehouse import lake, market
from market_lakehouse.http import Client
from market_lakehouse.sources import alpaca_bars
from tests.conftest import FakeResponse, FakeSession

HEADER = ("Nasdaq Traded|Symbol|Security Name|Listing Exchange|Market Category|ETF|"
          "Round Lot Size|Test Issue|Financial Status|CQS Symbol|NASDAQ Symbol|NextShares")
LISTING = "\n".join([
    HEADER,
    "Y|AAPL|Apple Inc. - Common Stock|Q|Q|N|100|N|N||AAPL|N",
    "Y|BRK.B|Berkshire Hathaway Inc. Class B|N| |N|1|N||BRK.B|BRK.B|N",
    "Y|EPD|Enterprise Products Partners L.P. Common Units|N| |N|100|N||EPD|EPD|N",
    "Y|SPY|SPDR S&P 500|P| |Y|100|N||SPY|SPY|N",
    "Y|ABR$D|Arbor Realty Trust 6.375% Preferred|N| |N|100|N||ABRpD|ABR-D|N",
    "Y|XYZW|Xyz Corp. - Warrant|Q|Q|N|100|N|N||XYZW|N",
    "Y|ZTEST|Test Stock|Q|Q|N|100|Y|N||ZTEST|N",
    "File Creation Time: 1228202618:00|||||||||||",
])


def moment(end):
    """How Alpaca reads `end`: a bare date means the last second of that day."""
    if "T" in end:
        return datetime.fromisoformat(end)
    return datetime.fromisoformat(end).replace(hour=23, minute=59, second=59,
                                               tzinfo=alpaca_bars.NEW_YORK)


class Market:
    """A fake Alpaca: adjusted closes come from a dict the test can change."""

    def __init__(self, prices):
        self.prices, self.bad, self.requests = prices, set(), []

    def __call__(self, url, params):
        symbols = params["symbols"].split(",")
        self.requests.append((symbols, params["start"]))
        if self.bad & set(symbols):
            return FakeResponse(400, {"message": "invalid symbol"})
        start, end = date.fromisoformat(params["start"]), moment(params["end"])
        if end > alpaca_bars.utc_now() - timedelta(minutes=15):
            return FakeResponse(403, {"message": "subscription does not permit querying "
                                                 "recent SIP data"})
        bars = {s: [{"t": f"{d}T05:00:00Z", "o": c, "h": c, "l": c, "c": c, "v": 1000}
                    for d, c in self.prices.get(s, {}).items()
                    if start <= d and datetime(d.year, d.month, d.day, 5, tzinfo=UTC) <= end]
                for s in symbols}
        return FakeResponse(200, {"bars": bars, "next_page_token": None})

    def client(self):
        return Client(session=FakeSession([("/bars", self)]), retries=0, sleep=lambda s: None)


def weekdays(start, n):
    days = (start + timedelta(days=k) for k in range(n * 2))
    return [d for d in days if d.weekday() < 5][:n]


def evening(d):
    return datetime(d.year, d.month, d.day, 23, 30, tzinfo=UTC)


def closes(settings, symbol):
    t = lake.read(settings.table_uri("silver", "market_prices"))
    rows = [(r["trade_date"], r["close"]) for r in t.to_pylist() if r["symbol"] == symbol]
    assert len(rows) == len(dict(rows)), "one row per day"
    return dict(rows)


def test_only_common_stocks_and_funds_are_kept():
    rows = {r["symbol"]: r["kind"] for r in market.parse_symbols(LISTING)}
    assert rows == {"AAPL": "stock", "BRK.B": "stock", "EPD": "stock", "SPY": "fund"}


def test_a_day_counts_only_after_the_close():
    assert market.last_complete_day(datetime(2026, 1, 6, 18, tzinfo=UTC)) == date(2026, 1, 5)
    assert market.last_complete_day(datetime(2026, 1, 6, 23, tzinfo=UTC)) == date(2026, 1, 6)
    # 7:30 PM Central is already tomorrow in UTC.
    assert market.last_complete_day(datetime(2026, 1, 7, 1, 30, tzinfo=UTC)) == date(2026, 1, 6)


def test_the_scheduled_evening_run_gets_the_day_that_just_closed(settings, monkeypatch):
    now = datetime(2026, 12, 29, 1, 30, tzinfo=UTC)            # 7:30 PM Central, Dec 28
    monkeypatch.setattr(alpaca_bars, "utc_now", lambda: now)
    days = [date(2026, 12, 24), date(2026, 12, 28)]
    fake = Market({"A": dict.fromkeys(days, 10.0)})
    out = market.load_prices(settings, ["A"], fake.client(), now)
    assert (out["failed_symbols"], out["through"]) == (0, "2026-12-28")
    assert set(closes(settings, "A")) == set(days)


def test_a_past_day_ends_at_new_york_midnight_and_today_stops_20_minutes_ago(monkeypatch):
    now = datetime(2026, 12, 29, 1, 30, tzinfo=UTC)
    monkeypatch.setattr(alpaca_bars, "utc_now", lambda: now)
    assert alpaca_bars.end_time(date(2026, 12, 24)) == "2026-12-25T04:59:59Z"
    assert alpaca_bars.end_time(date(2026, 7, 1)) == "2026-07-02T03:59:59Z"
    assert alpaca_bars.end_time(date(2026, 12, 28)) == "2026-12-29T01:10:00Z"


def test_total_failure_says_what_alpaca_answered(settings):
    refused = FakeResponse(403, text='{"message":"subscription does not permit"}')
    client = Client(retries=0, session=FakeSession([("/bars", refused)]))
    with pytest.raises(RuntimeError, match="HTTP 403.*subscription does not permit"):
        market.load_prices(settings, ["A"], client, evening(date(2026, 1, 6)))


def test_one_bad_symbol_does_not_lose_the_batch():
    fake = Market({"A": {date(2026, 1, 5): 1.0}, "B": {date(2026, 1, 5): 2.0}})
    fake.bad = {"BAD"}
    pages = alpaca_bars.fetch_bars(fake.client(), ["A", "BAD", "B"], date(2026, 1, 1),
                                   date(2026, 1, 6))
    assert {r["symbol"] for p in pages for r in p} == {"A", "B"}


def test_backfill_append_split_and_dividend(settings):
    days = weekdays(date(2026, 1, 5), 30)
    full = {s: dict.fromkeys(days, 100.0) for s in ("PLAIN", "SPLIT", "DIV")}
    fake = Market(full)

    def load(day):
        return market.load_prices(settings, sorted(full), fake.client(), evening(day))

    assert load(days[9])["rows_added"] == 30
    assert load(days[9])["rows_added"] == 0, "running twice changes nothing"

    ex = days[10]
    fake.prices = {"PLAIN": full["PLAIN"],
                   "SPLIT": {d: 50.0 if d < ex else 51.0 for d in days},
                   "DIV": {d: 99.0 if d < ex else 100.0 for d in days}}
    out = load(ex)
    assert out["reloaded"] == 1
    assert closes(settings, "SPLIT")[days[0]] == 50.0
    assert closes(settings, "DIV")[days[0]] == 100.0       # small: left for the weekly check
    out = load(days[15])
    assert out["reloaded"] == 1
    assert closes(settings, "DIV")[days[0]] == 99.0
    assert all(len(closes(settings, s)) == 16 for s in full)


def test_failed_batch_is_filled_in_later_and_total_failure_is_an_error(settings, monkeypatch):
    monkeypatch.setattr(market, "BATCH", 1)
    days = weekdays(date(2026, 1, 5), 5)
    fake = Market({s: dict.fromkeys(days, 10.0) for s in ("A", "B")})
    down = {"B"}
    client = Client(retries=0, session=FakeSession([("/bars", lambda u, p: FakeResponse(500)
                    if p["symbols"] in down else fake(u, p))]))
    assert market.load_prices(settings, ["A", "B"], client, evening(days[2]))["failed_symbols"] == 1
    down.clear()
    market.load_prices(settings, ["A", "B"], client, evening(days[3]))
    assert len(closes(settings, "B")) == len(closes(settings, "A")) == 4
    down |= {"A", "B"}
    with pytest.raises(RuntimeError, match="no market prices"):
        market.load_prices(settings, ["A", "B"], client, evening(days[4]))


def test_snapshot_numbers(settings):
    days = weekdays(date(2025, 1, 1), 260)
    aapl = {d: 100.0 + n for n, d in enumerate(days)}
    new = {d: 10.0 for d in days[-30:]}
    listing = Client(session=FakeSession([("nasdaqtraded", FakeResponse(text=LISTING))]))
    assert "AAPL" in market.load_symbols(settings, listing)
    market.load_prices(settings, ["AAPL", "SPY"], Market({"AAPL": aapl, "SPY": new}).client(),
                       evening(days[-1]))
    assert market.snapshot(settings) == {"stocks": 1, "funds": 1}
    con = duckdb.connect(str(settings.warehouse_path))
    momentum, year, dollars = con.execute(
        "select momentum_12_1, return_1y, dollars_traded from gold.gold_market_snapshot "
        "where symbol = 'AAPL'").fetchone()
    assert momentum == pytest.approx(aapl[days[-22]] / aapl[days[-253]] - 1)
    assert year == pytest.approx(aapl[days[-1]] / aapl[days[-253]] - 1)
    assert dollars == pytest.approx(aapl[days[-11]] * 1000)
    short = con.execute("select momentum_12_1, volatility_1y from gold.gold_market_snapshot "
                        "where symbol = 'SPY'").fetchone()
    assert short == (None, None)


def test_snapshot_skips_impossible_prices(settings):
    days = weekdays(date(2026, 1, 5), 5)
    prices = {"AAPL": dict(zip(days, (-1.0, 0.0, 5.0, 6.0, 0.0), strict=True)),
              "SPY": dict.fromkeys(days, 10.0)}
    market.load_symbols(settings, Client(session=FakeSession(
        [("nasdaqtraded", FakeResponse(text=LISTING))])))
    market.load_prices(settings, ["AAPL", "SPY"], Market(prices).client(), evening(days[-1]))
    market.snapshot(settings)
    con = duckdb.connect(str(settings.warehouse_path))
    assert con.execute("select close, as_of from gold.gold_market_snapshot "
                       "where symbol = 'AAPL'").fetchone() == (6.0, days[3])


def test_fundamentals_weekly(settings):
    def frame(url, params):
        if "NetIncomeLoss/USD/CY2024" not in url:
            return FakeResponse(404)
        return FakeResponse(200, {"data": [{"cik": 7, "end": "2024-12-31", "val": 5}]})
    http = Client(session=FakeSession([("/frames/", frame)]))
    now = datetime(2026, 1, 5, tzinfo=UTC)
    assert market.load_fundamentals(settings, http, now) == {"rows": 1, "companies": 1}
    assert "skipped" in market.load_fundamentals(settings, http, now + timedelta(days=6))
