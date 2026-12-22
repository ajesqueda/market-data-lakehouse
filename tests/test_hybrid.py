"""Hybrid mixes: yearly rebalancing, exits, no look-ahead, and the whole study end to end."""

import json
import pickle
from datetime import date, timedelta

import numpy as np
import pytest

from market_lakehouse import hybrid
from market_lakehouse.hybrid import (
    Panel,
    fill,
    member_pools,
    momentum_picks,
    play,
    random_picker,
)
from market_lakehouse.universe import Member


def weekdays(start: date, end: date) -> list[date]:
    days = (start + timedelta(days=n) for n in range((end - start).days + 1))
    return [d for d in days if d.weekday() < 5]


def walk(days, seed, drift=0.0004):
    rng = np.random.default_rng(seed)
    return dict(zip(days, np.exp(np.cumsum(rng.normal(drift, 0.01, len(days)))), strict=True))


def test_one_fund_matches_its_own_price():
    days = weekdays(date(2020, 1, 1), date(2023, 6, 30))
    spy = walk(days, 1)
    run = play(Panel(days, {"SPY": spy}), 0, lambda i: {"SPY": 1.0})
    assert run.dates == days[1:]
    assert run.values[-1] / run.values[0] == pytest.approx(spy[days[-1]] / spy[days[1]])


def test_mix_drifts_within_the_year_and_resets_after_it():
    days = weekdays(date(2020, 1, 1), date(2022, 12, 30))
    jump = date(2020, 6, 1)
    a = {d: 2.0 if d >= jump else 1.0 for d in days}
    b = {d: 2.0 if d.year == 2022 else 1.0 for d in days}
    run = play(Panel(days, {"A": a, "B": b}), 0, lambda i: {"A": 0.5, "B": 0.5})
    # +50% in 2020, then back to half and half, so B doubling adds 50% again.
    assert run.values[-1] / run.values[0] == pytest.approx(1.5 * 1.5, rel=1e-3)


def test_exit_is_frozen_then_replaced_and_failure_is_a_loss():
    days = weekdays(date(2020, 1, 1), date(2021, 12, 31))
    gone = date(2020, 7, 1)
    px = {"OLD": {d: 1.0 for d in days if d < gone},
          "BAD": {d: 1.0 for d in days if d < gone} | {gone: 1e-9},
          **{f"S{n}": {d: 1.0 for d in days} for n in range(6)}}
    members = [Member(t, t, date(2000, 1, 1), None) for t in px]
    panel = Panel(days, px)
    i = next(n for n, d in enumerate(days) if d.year != days[n + 1].year)
    pick = random_picker(panel, member_pools(panel, members, 0), np.random.default_rng(0))
    pick(0)
    later = pick(i)
    assert len(set(later)) == 5 and not {"OLD", "BAD"} & set(later)
    run = play(panel, 0, lambda n: {"BAD": 0.5, "S0": 0.5} if n == 0 else {"S0": 1.0})
    assert run.values[-1] == pytest.approx(0.5, abs=1e-2)


def test_momentum_ignores_the_latest_month():
    days = weekdays(date(2020, 1, 1), date(2021, 3, 1))
    i = 260
    late = {d: 5.0 if n > i - 10 else 1.0 for n, d in enumerate(days)}
    steady = {d: 1 + n / 1000 for n, d in enumerate(days)}
    members = [Member(t, t, date(2000, 1, 1), None) for t in ("LATE", "STEADY")]
    assert momentum_picks(Panel(days, {"LATE": late, "STEADY": steady}), members, i)[0] == "STEADY"


def test_fill_keeps_weights_at_one():
    out = fill({"SPY": 0.8, "stocks": 0.2}, "stocks", list("ABCDE"))
    assert sum(out.values()) == pytest.approx(1) and out["A"] == pytest.approx(0.04)


def test_whole_study(settings, tmp_path):
    days = weekdays(date(2016, 1, 4), date(2019, 6, 28))
    long = weekdays(date(1999, 3, 10), days[-1])
    members = [Member(f"S{n}", f"S{n}", date(2000, 1, 1), None) for n in range(15)]
    prices = {m.id: walk(days, n) for n, m in enumerate(members)}
    prices |= {"SPY": walk(days, 90), "QQQ": walk(days, 91)}
    (tmp_path / "download.pkl").write_bytes(pickle.dumps((members, prices, {}, [])))
    out = tmp_path / "hybrid"
    out.mkdir()
    (out / "funds.pkl").write_bytes(pickle.dumps(
        {t: walk(long, n) for n, t in enumerate(("SPY", "QQQ", "IJS"))}))
    hybrid.run(settings, tmp_path / "download.pkl", out, draws=5)
    r = json.loads((out / "result.json").read_text())
    assert set(r["stocks"]["random"]) == {*hybrid.STOCK_MIXES, *hybrid.REFERENCE}
    assert r["funds"]["since QQQ began"]["QQQ"]["rolling"]["windows"] > 100
    assert r["stocks"]["mixes"]["SPY"]["final_of_1000"] > 0
