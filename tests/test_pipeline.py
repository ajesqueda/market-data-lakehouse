"""End to end on a local lake: landing -> bronze -> silver -> dbt gold, with known numbers."""

from datetime import UTC, date, datetime, timedelta

import duckdb
import pytest

from market_lakehouse import bronze, demo, gold, lake, silver
from market_lakehouse.landing import write_landing

T0 = datetime(2026, 12, 1, tzinfo=UTC)


def _tiingo(days: list[date], closes: list[float]) -> list[dict]:
    return [{"date": f"{d}T00:00:00.000Z", "open": c, "high": c, "low": c, "close": c,
             "volume": 1, "adjClose": c, "divCash": 0.0, "splitFactor": 1.0}
            for d, c in zip(days, closes, strict=True)]


def _silver(settings, name):
    return lake.read(settings.table_uri("silver", name)).to_pylist()


def test_bronze_and_silver_are_idempotent(settings, watchlist):
    demo.write_demo(settings, watchlist, days=30)
    assert bronze.load_bronze(settings) > 0
    first = silver.load_silver(settings)
    rows = len(_silver(settings, "prices_daily"))
    assert rows == 30 * len(watchlist.tickers)
    assert bronze.load_bronze(settings) == 0                     # nothing new
    assert silver.load_silver(settings) == {t.name: 0 for t in silver.TABLES}
    again = silver.load_silver(settings, full_refresh=True)     # re-merge everything
    assert again["prices_daily"] == 0 and first["prices_daily"] == rows
    assert len(_silver(settings, "prices_daily")) == rows


def test_tiingo_wins_over_alpha_vantage_whatever_the_order(settings):
    d = date(2026, 12, 4)
    av = {"Time Series (Daily)": {d.isoformat(): {"1. open": "1", "2. high": "1", "3. low": "1",
                                                  "4. close": "99", "5. volume": "1"}}}
    write_landing(settings.landing_dir, "alphavantage", "SPY", av, fetched_at=T0)
    write_landing(settings.landing_dir, "tiingo", "SPY", _tiingo([d], [50.0]),
                  fetched_at=T0 + timedelta(hours=1))
    bronze.load_bronze(settings)
    silver.load_silver(settings)
    # A later backup fetch must not replace the primary source's row.
    write_landing(settings.landing_dir, "alphavantage", "SPY", av,
                  fetched_at=T0 + timedelta(days=1))
    bronze.load_bronze(settings)
    silver.load_silver(settings)
    [row] = _silver(settings, "prices_daily")
    assert row["source"] == "tiingo" and row["close"] == 50.0


def test_a_later_fred_fetch_revises_the_value(settings):
    for i, value in enumerate(["300.0", "301.5"]):
        write_landing(settings.landing_dir, "fred", "CPIAUCSL",
                      {"observations": [{"date": "2026-10-01", "value": value}]},
                      fetched_at=T0 + timedelta(days=i))
        bronze.load_bronze(settings)
        silver.load_silver(settings)
    [row] = _silver(settings, "macro_observations")
    assert row["value"] == 301.5


def test_a_bad_payload_is_skipped_not_fatal(settings):
    write_landing(settings.landing_dir, "tiingo", "BAD", [{"no": "date"}], fetched_at=T0)
    write_landing(settings.landing_dir, "tiingo", "SPY",
                  _tiingo([date(2026, 12, 4)], [1.0]), fetched_at=T0)
    bronze.load_bronze(settings)
    silver.load_silver(settings)
    assert [r["ticker"] for r in _silver(settings, "prices_daily")] == ["SPY"]


@pytest.fixture
def gold_db(settings, watchlist, monkeypatch):
    """A 260-day price history with known shape for SPY and AAPL, plus demo extras."""
    days = demo.trading_days(date(2026, 12, 4), 260)
    # SPY: up 1 a day from 100, then a 10% dip on the last day.
    spy = [100.0 + i for i in range(259)] + [358.0 * 0.9]
    aapl = [50.0 * (1.001 ** i) for i in range(260)]
    write_landing(settings.landing_dir, "tiingo", "SPY", _tiingo(days, spy), fetched_at=T0)
    write_landing(settings.landing_dir, "tiingo", "AAPL", _tiingo(days, aapl), fetched_at=T0)
    write_landing(settings.landing_dir, "fred", "CPIAUCSL", {"observations": [
        {"date": f"{y}-{m:02d}-01", "value": str(100 + (y - 2025) * 12 + m)}
        for y in (2025, 2026) for m in range(1, 13)]}, fetched_at=T0)
    write_landing(settings.landing_dir, "edgar", "AAPL:Revenues",
                  demo.edgar_payload("AAPL", "Revenues", date(2026, 12, 4), demo.random.Random(1)),
                  fetched_at=T0)
    write_landing(settings.landing_dir, "news", "fed_press",
                  demo.rss_payload("fed_press", datetime.now(UTC)), fetched_at=T0)
    bronze.load_bronze(settings)
    silver.load_silver(settings)
    gold.run_dbt(settings)
    con = duckdb.connect(str(settings.warehouse_path), read_only=True)
    yield con
    con.close()


def _one(con, sql):
    return con.execute(sql).fetchall()[0]


def test_gold_features_match_hand_math(gold_db):
    sma50, dd, ret = _one(gold_db, """
        select sma_50, drawdown, daily_return from gold.gold_price_features
        where ticker = 'SPY' order by trade_date desc limit 1""")
    expected_sma = (sum(100.0 + i for i in range(210, 259)) + 358.0 * 0.9) / 50
    assert sma50 == pytest.approx(expected_sma)
    assert dd == pytest.approx(-0.1)
    assert ret == pytest.approx(358.0 * 0.9 / 358.0 - 1)
    # Features stay empty until a full window exists.
    assert _one(gold_db, """select count(*) from gold.gold_price_features
                            where ticker = 'SPY' and sma_200 is not null""")[0] == 61


def test_gold_snapshot_trend_and_excess_return(gold_db):
    rows = dict(gold_db.execute("""select ticker, excess_return_1y from
                                   gold.gold_ticker_snapshot""").fetchall())
    assert rows["SPY"] == pytest.approx(0.0)
    aapl_1y = 1.001 ** 252 - 1
    spy_1y = 358.0 * 0.9 / (100.0 + 7) - 1
    assert rows["AAPL"] == pytest.approx(aapl_1y - spy_1y)
    assert _one(gold_db, "select trend from gold.gold_ticker_snapshot where ticker='AAPL'")[0] \
        == "uptrend"


def test_gold_macro_yoy_needs_the_month_a_year_earlier(gold_db):
    rows = gold_db.execute("""select month, cpi_yoy from gold.gold_macro_monthly
                              order by month""").fetchall()
    assert rows[0][1] is None and rows[11][1] is None
    assert rows[12][1] == pytest.approx(113 / 101 - 1)


def test_gold_fundamentals_growth_and_no_leftover_source_views(gold_db):
    growth = [g for (g,) in gold_db.execute("""select revenue_growth from
              gold.gold_fundamentals_annual order by fiscal_year""").fetchall()]
    assert growth[0] is None and growth[1] == pytest.approx(0.08)
    schemas = {s for (s,) in gold_db.execute(
        "select schema_name from information_schema.schemata").fetchall()}
    assert "lake" not in schemas


def test_gold_builds_when_only_prices_have_a_key(settings):
    # No FRED key and no SEC user agent: macro and fundamentals land nothing. Silver must
    # still create those tables (empty) so the dbt sources resolve and gold builds.
    days = [date(2026, 12, 1) + timedelta(days=i) for i in range(5)]
    write_landing(settings.landing_dir, "tiingo", "SPY",
                  _tiingo(days, [100.0, 101.0, 102.0, 103.0, 104.0]), fetched_at=T0)
    bronze.load_bronze(settings)
    silver.load_silver(settings)
    for table in silver.TABLES:
        assert lake.exists(settings.table_uri("silver", table.name)), table.name
    assert _silver(settings, "macro_observations") == []
    gold.run_dbt(settings)
    con = duckdb.connect(str(settings.warehouse_path), read_only=True)
    try:
        assert _one(con, "select count(*) from gold.gold_macro_monthly") == (0,)
        assert _one(con, "select count(*) from gold.gold_ticker_snapshot") == (1,)
    finally:
        con.close()


def test_publish_finds_the_real_dbt_gold_tables(settings, monkeypatch):
    # dbt writes gold models to the `gold` schema, not `main`: publish must qualify them.
    from dataclasses import replace

    from market_lakehouse import publish

    days = [date(2026, 12, 1) + timedelta(days=i) for i in range(5)]
    write_landing(settings.landing_dir, "tiingo", "SPY",
                  _tiingo(days, [100.0, 101.0, 102.0, 103.0, 104.0]), fetched_at=T0)
    bronze.load_bronze(settings)
    silver.load_silver(settings)
    gold.run_dbt(settings)

    class Session:
        def __init__(self):
            self.urls = []

        def put(self, url, params=None, data=None, timeout=None, headers=None):
            self.urls.append(url)
            return type("R", (), {"status_code": 200, "text": ""})()

    http = Session()
    s = replace(settings, databricks_host="https://h", databricks_token="t")
    result = publish.publish_gold(s, session=http)
    names = sorted(u.rsplit("/", 1)[1] for u in http.urls)
    assert "gold_ticker_snapshot.parquet" in names
    assert result["uploaded"] == len(names) >= 5
