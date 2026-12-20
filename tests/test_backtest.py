"""Signals and backtest: hand-checked rules, no look-ahead, costs, and the full pipeline."""

from datetime import date, timedelta

import duckdb
import pytest

from market_lakehouse import backtest, bronze, demo, gold, silver
from market_lakehouse.backtest import BacktestConfig, Run, simulate

CFG = BacktestConfig(benchmark="SPY", safe_asset="BND", max_weight=0.25, cost_bps=0.0)


def _days(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def test_month_ends_are_the_last_trading_day_before_a_new_month():
    cal = [date(2026, 1, 29), date(2026, 1, 30), date(2026, 2, 2), date(2026, 2, 27)]
    assert backtest.month_ends(cal) == [1]          # the final day: no next day to trade on


def test_buy_adds_trim_drops_hold_keeps():
    held = backtest.next_held({"AAPL", "MSFT"},
                              {"AAPL": "hold", "MSFT": "trim", "NVDA": "buy", "JPM": "hold"})
    assert held == {"AAPL", "NVDA"}                  # JPM on hold is not bought
    assert backtest.next_held({"AAPL"}, {"AAPL": "no signal"}) == set()


def test_weights_are_capped_and_the_rest_goes_to_the_safe_asset():
    assert backtest.target_weights({"A", "B"}, CFG) == {"A": 0.25, "B": 0.25}
    assert backtest.target_weights({"A", "B", "C", "D", "E"}, CFG)["A"] == pytest.approx(0.2)


def test_trades_happen_at_the_next_close_so_no_peeking():
    cal = _days(date(2026, 1, 26), 8)              # Jan 26..30, Feb 2..4
    jan30 = cal.index(date(2026, 1, 30))
    # X jumps 10% on Feb 2, the day the Jan 30 decision is traded: the strategy pays
    # the new price and must not earn the jump.
    x = {d: (100.0 if d <= date(2026, 1, 30) else 110.0) for d in cal}
    prices = {"X": x, "BND": {d: 50.0 for d in cal}}
    cfg = BacktestConfig("X", "BND", max_weight=1.0, cost_bps=0.0)
    run = simulate(cal, prices, lambda i: {"X": 1.0} if i == jan30 else {}, cfg, start=0)
    feb2 = run.dates.index(date(2026, 2, 2))
    assert run.values[feb2] == pytest.approx(1.0)
    assert run.invested[feb2] == pytest.approx(1.0)
    assert run.invested[feb2 - 1] == 0.0


def test_costs_come_out_of_the_portfolio():
    cal = _days(date(2026, 3, 2), 5)
    prices = {"X": {d: 10.0 for d in cal}}
    cfg = BacktestConfig("X", "", max_weight=1.0, cost_bps=10.0)
    run = simulate(cal, prices, lambda i: {"X": 1.0} if i == 0 else None, cfg, start=0)
    assert run.values[-1] == pytest.approx(1.0 - 0.001)    # 10 bps of 1.0 traded
    assert run.traded == pytest.approx(1.0, rel=1e-3)


def test_summary_hand_math():
    dates = [date(2025, 1, 1), date(2025, 7, 2), date(2026, 1, 1)]
    s = backtest.summarize(Run(dates, [1.0, 0.8, 1.2], [1.0, 1.0, 1.0], traded=2.0))
    assert s["total_return"] == pytest.approx(0.2)
    assert s["max_drawdown"] == pytest.approx(-0.2)
    assert s["cagr"] == pytest.approx(1.2 ** (365.25 / 365) - 1)
    assert s["traded_per_year"] == pytest.approx(2.0 * 365.25 / 365)


@pytest.fixture
def warehouse(settings, watchlist):
    demo.write_demo(settings, watchlist, days=400)
    bronze.load_bronze(settings)
    silver.load_silver(settings)
    gold.run_dbt(settings)
    return settings


def test_signal_rules_on_real_gold_rows(warehouse):
    con = duckdb.connect(str(warehouse.warehouse_path), read_only=True)
    try:
        rows = con.execute("""select adj_close, sma_50, sma_200, return_3m, drawdown_1y, signal
                              from gold.gold_signals_daily""").fetchall()
    finally:
        con.close()
    for px, s50, s200, r3m, dd, signal in rows:
        if s200 is None or r3m is None:
            assert signal == "no signal"
        elif px < s200 or dd < -0.20:
            assert signal == "trim"
        elif s50 > s200 and r3m > 0:
            assert signal == "buy"
        else:
            assert signal == "hold"
    assert {r[-1] for r in rows} - {"no signal"}, "400 days must give real signals"


def test_backtest_writes_gold_tables(warehouse):
    cfg = BacktestConfig(benchmark="SPY", safe_asset="BND", max_weight=0.25, cost_bps=5)
    meta = backtest.run(warehouse, cfg)
    assert "signals_cagr" in meta and "benchmark_max_drawdown" in meta
    con = duckdb.connect(str(warehouse.warehouse_path), read_only=True)
    try:
        strategies = {r[0] for r in con.execute(
            "select strategy from gold.gold_backtest_summary").fetchall()}
        assert strategies == {"signals", "benchmark", "equal_weight"}
        targets = con.execute("select ticker, weight from gold.gold_strategy_targets").fetchall()
        assert sum(w for _, w in targets) == pytest.approx(1.0)
        assert all(w <= 0.25 + 1e-9 for t, w in targets if t != "BND")
        # The benchmark is bought once and held: its curve is just SPY's price path.
        first, last = con.execute("""select min_by(value, trade_date), max_by(value, trade_date)
            from gold.gold_backtest_equity where strategy = 'benchmark'""").fetchone()
        assert first == pytest.approx(1.0)
        assert last > 0
    finally:
        con.close()
