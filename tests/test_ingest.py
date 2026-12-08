from datetime import UTC, date, datetime, timedelta

from market_lakehouse import ingest
from market_lakehouse.http import Client
from market_lakehouse.landing import list_landing
from market_lakehouse.state import State
from tests.conftest import FakeResponse, FakeSession

TIINGO_ROW = {"date": "2026-12-04T00:00:00.000Z", "close": 10.0, "adjClose": 10.0}
AV_OK = {"Time Series (Daily)": {"2026-12-04": {"1. open": "1", "2. high": "1",
                                                 "3. low": "1", "4. close": "1",
                                                 "5. volume": "1"}}}


def _client(routes):
    return Client(session=FakeSession(routes), sleep=lambda s: None, retries=0)


def test_prices_fall_back_to_alpha_vantage_and_no_secret_reaches_landing(settings, watchlist):
    tiingo = _client([("/spy/", FakeResponse(200, [TIINGO_ROW])),
                      ("/aapl/", FakeResponse(200, [TIINGO_ROW])),
                      ("/msft/", FakeResponse(500))])
    av = _client([("alphavantage", FakeResponse(200, AV_OK))])
    state = State(settings.state_dir / "ingest.json")
    result = ingest.ingest_prices(settings, watchlist, state, date(2026, 12, 7), tiingo, av)
    assert result.written == 3 and not result.failed
    sources = sorted(p.parts[-3] for p in list_landing(settings.landing_dir))
    assert sources == ["alphavantage", "tiingo", "tiingo"]
    for path in list_landing(settings.landing_dir):
        text = path.read_text()
        assert "secret" not in text
    assert state.get("prices:SPY") == "2026-12-04"


def test_prices_start_from_backfill_then_refetch_recent_days(settings, watchlist):
    session = FakeSession([("tiingo", FakeResponse(200, [TIINGO_ROW]))])
    tiingo = Client(session=session, sleep=lambda s: None)
    state = State(settings.state_dir / "ingest.json")
    ingest.ingest_prices(settings, watchlist, state, date(2026, 12, 7), tiingo)
    assert session.calls[0][1]["startDate"] == "2024-01-01"
    session.calls.clear()
    ingest.ingest_prices(settings, watchlist, state, date(2026, 12, 8), tiingo)
    assert session.calls[0][1]["startDate"] == "2026-11-29"  # last date minus 5 days


def test_one_failing_series_does_not_stop_the_rest(settings, watchlist):
    # Answer by series_id: DGS10 returns an error body, CPI returns data.
    def answer(url, params):
        if params["series_id"] == "DGS10":
            return FakeResponse(200, {"error_message": "bad"})
        return FakeResponse(200, {"observations": [{"date": "2026-11-01", "value": "300"}]})

    fred = _client([("stlouisfed", answer)])
    state = State(settings.state_dir / "ingest.json")
    result = ingest.ingest_macro(settings, watchlist, state, fred)
    assert result.written == 1 and list(result.failed) == ["fred:DGS10"]
    assert state.get("fred:CPIAUCSL") == "2026-11-01"


def test_missing_keys_skip_instead_of_failing(settings, watchlist):
    from dataclasses import replace

    bare = replace(settings, tiingo_key="", alphavantage_key="", fred_key="", sec_user_agent="")
    state = State(bare.state_dir / "ingest.json")
    r = ingest.ingest_prices(bare, watchlist, state).merge(
        ingest.ingest_macro(bare, watchlist, state)).merge(
        ingest.ingest_fundamentals(bare, watchlist, state))
    assert r.written == 0 and not r.failed and len(r.skipped) == 3


def test_edgar_runs_weekly_and_skips_tickers_without_a_cik(settings, watchlist):
    tickers = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"},
               "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft"}}
    http = _client([("company_tickers", FakeResponse(200, tickers)),
                    ("CIK0000320193/us-gaap/Revenues", FakeResponse(200, {"units": {}})),
                    ("CIK0000789019/us-gaap/NetIncomeLoss", FakeResponse(200, {"units": {}}))])
    state = State(settings.state_dir / "ingest.json")
    now = datetime(2026, 12, 8, tzinfo=UTC)
    r = ingest.ingest_fundamentals(settings, watchlist, state, now, http)
    assert r.written == 2 and not r.failed  # 404s mean "never reported", not failures
    assert "edgar: SPY has no CIK" in r.skipped
    again = ingest.ingest_fundamentals(settings, watchlist, state, now + timedelta(days=2), http)
    assert again.written == 0 and "refreshed less than" in again.skipped[0]
