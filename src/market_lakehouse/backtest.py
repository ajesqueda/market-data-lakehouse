"""Backtest: replay the Buy / Hold / Trim signals month by month and compare with SPY.

Rules of the replay (all set in config/watchlist.yml under `backtest:`):
- Decide on the last trading day of each month from that day's signals, trade at the
  next trading day's close, so the strategy never sees a price before it acts on it.
- Buy adds a ticker, Trim (or no signal) drops it, Hold keeps whatever is already held.
- Held tickers get equal weights, capped at `max_weight` each; the rest sits in the
  `safe_asset` (BND), or in cash if that has no price yet.
- Every trade pays `cost_bps` of the amount traded.

It writes three gold tables next to the dbt ones, so `publish` uploads them too:
  gold_backtest_equity    daily value of 1.0 invested, per strategy
  gold_backtest_summary   CAGR, volatility, Sharpe, max drawdown, turnover per strategy
  gold_strategy_targets   what the rules would hold today, with each ticker's reason

This is a study tool, not advice: the watchlist was picked with hindsight, so the
past results flatter the rules.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import pyarrow as pa
import yaml

from .config import ROOT, Settings

log = logging.getLogger(__name__)

STRATEGY = "signals"
BENCHMARK = "benchmark"
EQUAL_WEIGHT = "equal_weight"


@dataclass(frozen=True)
class BacktestConfig:
    benchmark: str = "SPY"
    safe_asset: str = "BND"
    max_weight: float = 0.25
    cost_bps: float = 5.0
    ml_top_n: int = 4          # ML strategies hold the best-scored tickers, at most this many

    @classmethod
    def load(cls, path: Path | None = None) -> BacktestConfig:
        raw = yaml.safe_load((path or ROOT / "config" / "watchlist.yml").read_text())
        bt = raw.get("backtest") or {}
        return cls(
            benchmark=str(raw.get("benchmark", "SPY")).upper(),
            safe_asset=str(bt.get("safe_asset", "BND")).upper(),
            max_weight=float(bt.get("max_weight", 0.25)),
            cost_bps=float(bt.get("cost_bps", 5.0)),
            ml_top_n=int(bt.get("ml_top_n", 4)),
        )


@dataclass
class Run:
    """One strategy's daily values and the one-way turnover of each rebalance."""
    dates: list[date]
    values: list[float]
    invested: list[float]      # share of the portfolio in stocks (not safe asset / cash)
    traded: float = 0.0        # sum of (bought + sold) / portfolio value over all trades
    held: frozenset[str] = frozenset()


Prices = dict[str, dict[date, float]]
Signals = dict[str, dict[date, str]]
Scores = dict[str, dict[date, dict[str, float]]]   # model -> date -> ticker -> prob_beat


def month_ends(calendar: list[date]) -> list[int]:
    """Indexes of the last trading day of each month (the final day only if a month ends)."""
    return [i for i in range(len(calendar) - 1)
            if (calendar[i].year, calendar[i].month)
            != (calendar[i + 1].year, calendar[i + 1].month)]


def target_weights(held: set[str], cfg: BacktestConfig) -> dict[str, float]:
    if not held:
        return {}
    w = min(1.0 / len(held), cfg.max_weight)
    return {t: w for t in sorted(held)}


def next_held(held: set[str], signals: dict[str, str]) -> set[str]:
    out = set(held)
    for ticker, signal in signals.items():
        if signal == "buy":
            out.add(ticker)
        elif signal in ("trim", "no signal"):
            out.discard(ticker)
    return out


def simulate(calendar: list[date], prices: Prices, choose, cfg: BacktestConfig,
             start: int) -> Run:
    """Daily simulation from calendar[start]. `choose(i)` returns target stock weights
    decided on day i; they are traded at the close of day i + 1."""
    ffill: dict[str, float] = {}
    units: dict[str, float] = {}
    cash = 1.0
    run = Run([], [], [])
    decisions = set(month_ends(calendar))
    pending: dict[str, float] | None = None
    for i in range(start, len(calendar)):
        d = calendar[i]
        for t, series in prices.items():
            if d in series:
                ffill[t] = series[d]
        value = cash + sum(u * ffill[t] for t, u in units.items())
        if pending is not None:
            stock_w = {t: w for t, w in pending.items() if t in ffill}
            target = dict(stock_w)
            rest = 1.0 - sum(stock_w.values())
            if cfg.safe_asset in ffill:
                target[cfg.safe_asset] = target.get(cfg.safe_asset, 0.0) + rest
            current = {t: u * ffill[t] for t, u in units.items()}
            traded = sum(abs(target.get(t, 0.0) * value - current.get(t, 0.0))
                         for t in set(target) | set(current))
            run.traded += traded / value if value else 0.0
            value -= traded * cfg.cost_bps / 10_000
            units = {t: w * value / ffill[t] for t, w in target.items() if w > 0}
            cash = value - sum(u * ffill[t] for t, u in units.items())
            pending = None
        run.dates.append(d)
        run.values.append(value)
        stocks = sum(u * ffill[t] for t, u in units.items() if t != cfg.safe_asset)
        run.invested.append(stocks / value if value else 0.0)
        if i == start or i in decisions:
            pending = choose(i)
    return run


def ml_picks(scores: dict[str, float], cfg: BacktestConfig) -> set[str]:
    """The top `ml_top_n` tickers the model gives better-than-even odds of beating SPY."""
    ranked = sorted(((p, t) for t, p in scores.items()
                     if p > 0.5 and t not in (cfg.safe_asset, cfg.benchmark)), reverse=True)
    return {t for _, t in ranked[:cfg.ml_top_n]}


def run_backtest(calendar: list[date], prices: Prices, signals: Signals,
                 cfg: BacktestConfig, scores: Scores | None = None) -> dict[str, Run]:
    universe = sorted(t for t in signals if t != cfg.safe_asset)
    bench = signals.get(cfg.benchmark, {})
    start = next((i for i, d in enumerate(calendar)
                  if bench.get(d, "no signal") != "no signal"), None)
    if start is None:
        raise ValueError(f"benchmark {cfg.benchmark} has no signal yet: need ~200 days")

    # With ML scores, every strategy starts on the first out-of-sample ML day, so all
    # curves cover the same period and compare fairly.
    firsts = [min(by_day) for by_day in (scores or {}).values() if by_day]
    if firsts:
        ml_start = max(firsts)
        start = max(start, next((i for i, d in enumerate(calendar) if d >= ml_start),
                                len(calendar) - 1))

    held: set[str] = set()

    def rules(i: int) -> dict[str, float]:
        nonlocal held
        d = calendar[i]
        held = next_held(held, {t: signals[t].get(d, "no signal") for t in universe})
        return target_weights(held, cfg)

    def equal(i: int) -> dict[str, float]:
        live = [t for t in universe if calendar[i] in prices.get(t, {})]
        return {t: 1.0 / len(live) for t in live} if live else {}

    no_safe = BacktestConfig(cfg.benchmark, safe_asset="", max_weight=1.0,
                             cost_bps=cfg.cost_bps)
    signals_run = simulate(calendar, prices, rules, cfg, start)
    signals_run.held = frozenset(held)
    ml_runs = {}
    for model, by_day in (scores or {}).items():
        def pick(i: int, by_day=by_day) -> dict[str, float]:
            return target_weights(ml_picks(by_day.get(calendar[i], {}), cfg), cfg)
        ml_runs[f"ml_{model}"] = simulate(calendar, prices, pick, cfg, start)
    return {
        STRATEGY: signals_run,
        **ml_runs,
        EQUAL_WEIGHT: simulate(calendar, prices, equal, no_safe, start),
        # Buy once on day one and never trade again.
        BENCHMARK: simulate(calendar, prices,
                            lambda i: {cfg.benchmark: 1.0} if i == start else None,
                            no_safe, start),
    }


def summarize(run: Run) -> dict:
    values = run.values
    rets = [b / a - 1 for a, b in zip(values, values[1:], strict=False) if a]
    years = max((run.dates[-1] - run.dates[0]).days / 365.25, 1e-9)
    mean = sum(rets) / len(rets) if rets else 0.0
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1) if len(rets) > 1 else 0.0
    vol = math.sqrt(var) * math.sqrt(252)
    peak, max_dd = values[0], 0.0
    for v in values:
        peak = max(peak, v)
        max_dd = min(max_dd, v / peak - 1)
    return {
        "start_date": run.dates[0],
        "end_date": run.dates[-1],
        "total_return": values[-1] / values[0] - 1,
        "cagr": (values[-1] / values[0]) ** (1 / years) - 1,
        "volatility": vol,
        "sharpe": mean * 252 / vol if vol else None,     # risk-free rate taken as 0
        "max_drawdown": max_dd,
        "traded_per_year": run.traded / years,   # 2.0 = the whole portfolio swapped once
        "avg_invested": sum(run.invested) / len(run.invested),
    }


def latest_targets(calendar: list[date], signals: Signals, reasons: dict[str, dict],
                   cfg: BacktestConfig, held: set[str]) -> list[dict]:
    """What the rules would hold if today were a decision day, from the current holdings."""
    d = calendar[-1]
    universe = sorted(t for t in signals if t != cfg.safe_asset)
    today = {t: signals[t].get(d, "no signal") for t in universe}
    weights = target_weights(next_held(held, today), cfg)
    rows = [{"ticker": t, "signal": today[t], "reason": reasons[t].get(d, ""),
             "weight": weights.get(t, 0.0), "as_of": d} for t in universe]
    rows.append({"ticker": cfg.safe_asset, "signal": "safe asset", "reason": "the rest",
                 "weight": 1.0 - sum(weights.values()), "as_of": d})
    return rows


def load_signals(con: duckdb.DuckDBPyConnection):
    rows = con.execute("select ticker, trade_date, adj_close, signal, reason "
                       "from gold.gold_signals_daily order by trade_date").fetchall()
    prices: Prices = defaultdict(dict)
    signals: Signals = defaultdict(dict)
    reasons: dict[str, dict] = defaultdict(dict)
    for ticker, d, px, signal, reason in rows:
        if px is not None:
            prices[ticker][d] = px
        signals[ticker][d] = signal
        reasons[ticker][d] = reason
    return dict(prices), dict(signals), dict(reasons)


def load_scores(con: duckdb.DuckDBPyConnection) -> Scores:
    """Out-of-sample ML probabilities, if the ML step has run; empty otherwise."""
    exists = con.execute("select count(*) from information_schema.tables where "
                         "table_schema = 'gold' and table_name = 'gold_ml_predictions'"
                         ).fetchone()[0]
    if not exists:
        return {}
    scores: Scores = defaultdict(lambda: defaultdict(dict))
    for model, d, ticker, p in con.execute(
            "select model, trade_date, ticker, prob_beat from gold.gold_ml_predictions"
    ).fetchall():
        scores[model][d][ticker] = p
    return {m: dict(v) for m, v in scores.items()}


def _write(con: duckdb.DuckDBPyConnection, name: str, rows: list[dict]) -> None:
    con.register("_rows", pa.Table.from_pylist(rows))
    con.execute(f"create or replace table gold.{name} as select * from _rows")
    con.unregister("_rows")


def run(settings: Settings, cfg: BacktestConfig | None = None) -> dict:
    cfg = cfg or BacktestConfig.load()
    con = duckdb.connect(str(settings.warehouse_path))
    try:
        prices, signals, reasons = load_signals(con)
        if cfg.benchmark not in prices:
            raise ValueError(f"no prices for benchmark {cfg.benchmark}")
        calendar = sorted(prices[cfg.benchmark])
        runs = run_backtest(calendar, prices, signals, cfg, load_scores(con))
        summary = [{"strategy": name, **summarize(r)} for name, r in runs.items()]
        equity = []
        for name, r in runs.items():
            peak = 0.0
            for d, v in zip(r.dates, r.values, strict=True):
                peak = max(peak, v)
                equity.append({"strategy": name, "trade_date": d, "value": v,
                               "drawdown": v / peak - 1})
        targets = latest_targets(calendar, signals, reasons, cfg,
                                 set(runs[STRATEGY].held))
        con.execute("create schema if not exists gold")
        _write(con, "gold_backtest_equity", equity)
        _write(con, "gold_backtest_summary", summary)
        _write(con, "gold_strategy_targets", targets)
    finally:
        con.close()
    by_name = {s["strategy"]: s for s in summary}
    for s in summary:
        log.info("%s: CAGR %.1f%%, max drawdown %.1f%%", s["strategy"],
                 s["cagr"] * 100, s["max_drawdown"] * 100)
    return {f"{k}_{m}": round(by_name[k][m], 4)
            for k in by_name for m in ("cagr", "max_drawdown")}
