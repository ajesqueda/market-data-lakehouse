"""Fair test: point-in-time membership, failed companies, and the whole study on fake data."""

import math
import random
from datetime import date, timedelta

import pytest
from conftest import FakeResponse, FakeSession

from market_lakehouse import fairtest, universe
from market_lakehouse.backtest import BacktestConfig
from market_lakehouse.http import Client
from market_lakehouse.sources import alpaca_bars
from market_lakehouse.universe import Member, build_members

CFG = BacktestConfig(benchmark="SPY", safe_asset="BND", max_weight=0.25, cost_bps=5)


def _change(day, action, ticker, reason, related=""):
    return {"date": day, "action": action, "ticker": ticker, "reason": reason,
            "related": related}


def weekdays(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def test_membership_follows_renames_swaps_and_returns():
    start = [{"date": "1996-01-02", "ticker": t} for t in ("FB", "UA", "UA.C", "PCG")]
    members = {m.id: m for m in build_members(start, [
        _change("2016-12-07", "add", "UAA", "rename", "UA"),
        _change("2016-12-07", "remove", "UA", "rename", "UAA"),
        _change("2016-12-07", "add", "UA", "rename", "UA.C"),
        _change("2016-12-07", "remove", "UA.C", "rename", "UA"),
        _change("2019-01-18", "remove", "PCG", "bankruptcy"),
        _change("2022-06-09", "remove", "FB", "rename", "META"),
        _change("2022-06-09", "add", "META", "rename", "FB"),
        _change("2022-10-03", "add", "PCG", "replacement"),
    ])}
    assert set(members) == {"META", "UA", "UAA", "PCG@201901", "PCG"}
    assert members["META"].start == date(1996, 1, 2)       # still the same company
    assert not members["PCG"].active(date(2020, 1, 2))
    assert members["PCG@201901"].active(date(2019, 1, 17))
    assert not members["PCG@201901"].active(date(2019, 1, 18))


def test_failed_company_is_a_loss_not_a_frozen_price():
    cal = weekdays(date(2022, 1, 3), 400)
    bank = Member("SIVB@202303", "SIVB", date(2018, 3, 19), date(2023, 3, 15), "bankruptcy")
    series = {d: 106.0 for d in cal if d <= date(2023, 3, 9)}
    out = fairtest.clean_series(series, bank, cal[-1], cal)
    assert out[date(2023, 3, 10)] == pytest.approx(0, abs=1e-6)
    bought = Member("X@202303", "X", date(2018, 3, 19), date(2023, 3, 15), "acquired")
    assert min(fairtest.clean_series(series, bought, cal[-1], cal).values()) == 106.0


def test_reused_ticker_keeps_only_the_right_company():
    cal = weekdays(date(2016, 1, 4), 1500)
    old = Member("DOW@201709", "DOW", date(1996, 1, 2), date(2017, 9, 1), "acquired")
    series = {d: 60.0 for d in cal if d < date(2017, 9, 1)}
    series |= {d: 50.0 for d in cal if d >= date(2019, 4, 2)}
    assert set(fairtest.clean_series(series, old, cal[-1], cal).values()) == {60.0}


def test_repair_fixes_known_breaks_and_reused_symbols():
    cal = weekdays(date(2017, 1, 2), 1200)
    spin, gone = date(2020, 4, 3), date(2021, 2, 10)
    prices = {"RTX": {d: 100.0 if d < spin else 30.0 for d in cal},
              "CHK@201803": {d: 5.0 if d < gone else 40.0 for d in cal},
              "XL@201809": {d: 50.0 for d in cal}}
    members = [Member("XL@201809", "XL", date(2010, 1, 1), date(2018, 9, 12), "acquired")]
    out = fairtest.repair(prices, members)
    assert set(out["RTX"].values()) == {30.0}
    assert max(out["CHK@201803"]) == gone and out["CHK@201803"][gone] < 1e-6
    assert max(out["XL@201809"]) <= date(2018, 10, 12)


def test_alpaca_bars_follow_pages_and_pin_the_company():
    def answer(url, params):
        second = params.get("page_token") == "p2"
        return FakeResponse(json_data={
            "bars": {"SIVB": [{"t": f"2023-03-0{9 if second else 8}T05:00:00Z", "c": 100}]},
            "next_page_token": None if second else "p2"})
    session = FakeSession([("/v2/stocks/bars", answer)])
    got = alpaca_bars.fetch_closes(Client(session=session), ["SIVB"], date(2016, 1, 4),
                                   date(2023, 3, 10), asof=date(2023, 3, 14))
    assert set(got["SIVB"]) == {date(2023, 3, 8), date(2023, 3, 9)}
    assert session.calls[0][1]["asof"] == "2023-03-14"
    assert session.calls[0][1]["adjustment"] == "all"


@pytest.fixture
def world():
    """Eighteen stocks (three leave) and the funds on random walks, 2016 to 2020."""
    rng = random.Random(3)
    cal = weekdays(date(2016, 1, 4), 1200)

    def walk(days):
        px, out = 100.0, {}
        for d in days:
            px *= math.exp(rng.gauss(0.0003, 0.015))
            out[d] = px
        return out
    members = [Member(f"S{i}", f"S{i}", date(2010, 1, 1), None) for i in range(15)]
    members += [Member(f"G{i}@201806", f"G{i}", date(2010, 1, 1), date(2018, 6, 1), "acquired")
                for i in range(3)]
    prices = {m.id: walk([d for d in cal if m.end is None or d < m.end]) for m in members}
    prices |= {t: walk(cal) for t in ("SPY", "BND", "RSP", "QQQ")}
    sector = {t: walk(cal) for t in [*fairtest.SECTORS, "SPY", "BND"]}
    macro = [{"series_id": s, "obs_date": d, "value": 3.0, "fetched_at": fairtest.utc_now()}
             for s in fairtest.MACRO for d in cal[::20]]
    return members, prices, sector, macro


def test_whole_study_stays_in_its_folder(world, settings, watchlist, tmp_path, monkeypatch):
    members, prices, sector, macro = world
    monkeypatch.setattr(universe, "fetch_members", lambda: members)
    monkeypatch.setattr(fairtest, "download", lambda *a, **k: (prices, sector))
    monkeypatch.setattr(fairtest, "download_macro", lambda *a: macro)
    wl = fairtest.replace(watchlist, tickers=["SPY", "QQQ", "BND", "S1", "S2"])
    out = tmp_path / "fair"
    result = fairtest.run(settings, out, wl, CFG, draws=5)
    assert set(result["sp500"]) == {"rules", "equal_weight", "SPY", "RSP"}
    assert {"ml_ensemble_top4", "ml_ensemble_top50"} <= set(result["sp500_ml_years"])
    assert result["lists"]["picked"] == ["S1", "S2"]
    assert result["lists"]["funds"] == ["SPY", "QQQ"]
    assert result["coverage"]["covered"] == 1.0
    # Buying SPY and holding it earns exactly SPY's price change from the first trade.
    spy = result["sp500"]["SPY"]
    days = [d for d in sorted(prices["SPY"]) if d > spy["start_date"]]
    assert spy["total_return"] == pytest.approx(
        prices["SPY"][days[-1]] / prices["SPY"][days[0]] - 1, abs=0.002)
    assert not settings.warehouse_path.exists(), "the live warehouse must not be touched"


def test_former_members_are_sold_at_the_next_rebalance(world):
    members, prices, _, _ = world
    signals = {t: dict.fromkeys(s, "buy") for t, s in prices.items()}
    cal = sorted(prices["SPY"])
    choose = fairtest.rules_strategy(cal, fairtest.member_signals(signals, members), CFG)
    before, after = cal.index(date(2018, 5, 31)), cal.index(date(2018, 6, 29))
    assert "G0@201806" in choose(before)
    assert "G0@201806" not in choose(after)
