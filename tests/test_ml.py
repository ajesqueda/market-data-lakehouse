"""Walk-forward ML: no training on the future, learns a real pattern, plugs into the backtest."""

from dataclasses import replace
from datetime import date, timedelta

import duckdb
import numpy as np
import pytest

from market_lakehouse import backtest, bronze, demo, gold, ml, silver
from market_lakehouse.ml import Dataset, MLConfig

CFG = MLConfig(horizon=21, embargo=5, min_train_years=2)


def _calendar(start: date, years: int) -> list[date]:
    out, d = [], start
    while d.year < start.year + years:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _dataset(signal_strength: float, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    cal = _calendar(date(2018, 1, 1), 5)
    tickers = ["A", "B", "C", "D"]
    dates = np.array([d for d in cal for _ in tickers], dtype=object)
    names = np.array([t for _ in cal for t in tickers], dtype=object)
    X = rng.normal(size=(len(dates), len(ml.FEATURES)))
    excess = signal_strength * X[:, 0] + rng.normal(scale=1.0, size=len(dates))
    return Dataset(names, dates, X, (excess > 0).astype(float), excess)


def test_cutoff_leaves_room_for_the_label_and_the_embargo():
    cal = _calendar(date(2020, 1, 1), 2)
    cutoff = ml.train_cutoff(cal, date(2021, 1, 1), CFG)
    first_test = cal.index(next(d for d in cal if d.year == 2021))
    # A label at the cutoff needs 21 more trading days, then 5 days of gap, all before 2021.
    assert cal.index(cutoff) + CFG.horizon + CFG.embargo < first_test


def test_every_model_is_trained_only_on_the_past():
    preds, metrics = ml.walk_forward(_dataset(1.0), CFG)
    assert preds and metrics
    for p in preds:
        assert p["train_end"] < date(p["trade_date"].year, 1, 1)
    assert {m["test_year"] for m in metrics} == {2020, 2021, 2022}


def test_it_finds_a_real_pattern_and_not_a_fake_one():
    _, real = ml.walk_forward(_dataset(1.0), CFG)
    _, noise = ml.walk_forward(_dataset(0.0, seed=1), CFG)
    real_auc = np.mean([m["auc"] for m in real if m["model"] == "logistic"])
    noise_auc = np.mean([m["auc"] for m in noise if m["model"] == "gbm"])
    assert real_auc > 0.65
    assert 0.45 < noise_auc < 0.55
    assert all(m["top_minus_bottom"] > 0 for m in real if m["model"] == "ensemble")


def test_score_handles_unknown_labels():
    s = ml.score(np.array([0.9, 0.1, 0.6]), np.array([1.0, 0.0, np.nan]),
                 np.array([0.02, -0.01, np.nan]))
    assert s["n"] == 2 and s["accuracy"] == 1.0 and s["auc"] == 1.0


def test_ml_picks_need_better_than_even_odds_and_skip_spy_and_bnd():
    cfg = backtest.BacktestConfig(ml_top_n=2)
    picks = backtest.ml_picks({"A": 0.7, "B": 0.6, "C": 0.65, "D": 0.4, "SPY": 0.9,
                               "BND": 0.95}, cfg)
    assert picks == {"A", "C"}
    assert backtest.ml_picks({"A": 0.49}, cfg) == set()


@pytest.fixture
def warehouse(settings, watchlist):
    wl = replace(watchlist, tickers=["SPY", "AAPL", "MSFT", "NVDA", "BND"])
    demo.write_demo(settings, wl, days=1300)
    bronze.load_bronze(settings)
    silver.load_silver(settings)
    gold.run_dbt(settings)
    return settings


def test_ml_and_backtest_end_to_end(warehouse):
    meta = ml.run(warehouse, MLConfig(min_train_years=2), safe_asset="BND")
    assert meta["predictions"] > 0
    bt = backtest.run(warehouse, backtest.BacktestConfig(benchmark="SPY", safe_asset="BND"))
    assert "ml_ensemble_cagr" in bt
    con = duckdb.connect(str(warehouse.warehouse_path), read_only=True)
    try:
        starts = con.execute("select strategy, start_date from gold.gold_backtest_summary"
                             ).fetchall()
        assert {s for s, _ in starts} >= {"signals", "benchmark", "equal_weight",
                                          "ml_logistic", "ml_gbm", "ml_ensemble"}
        assert len({d for _, d in starts}) == 1, "all strategies cover the same period"
        # SPY is the yardstick, never a feature row or a pick.
        assert con.execute("select count(*) from gold.gold_ml_features where ticker = 'SPY'"
                           ).fetchone()[0] == 0
        ranks = con.execute("select model, count(*) from gold.gold_ml_latest group by 1"
                            ).fetchall()
        assert {m for m, _ in ranks} == set(ml.MODELS)
        # BND is where idle money goes, not a pick, so it isn't ranked.
        assert con.execute("select count(*) from gold.gold_ml_latest where ticker = 'BND'"
                           ).fetchone()[0] == 0
    finally:
        con.close()
