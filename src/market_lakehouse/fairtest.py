"""Fair test: do the rules and the ML still win when nobody picked the stocks in hindsight?

The live backtest runs on a watchlist chosen today. This one asks the same question on
lists that could have been chosen at the time:

  sp500     every S&P 500 member as of each decision day, including companies that were
            later acquired, dropped or failed. Rules, ML, equal weight, SPY and RSP (a real
            equal-weight S&P 500 fund, which also checks our equal-weight numbers).
  lists     your watchlist's funds plus random stocks in place of the hand-picked ones,
            drawn from the members on day one, many times over.
  sectors   the nine original sector funds since 1999, so 2000-02 and 2008 are included.

Signals and features come from the same dbt models as the live pipeline, and trades from
the same simulator. Everything is written under its own folder: no live table, the
watchlist or the paper portfolio is touched.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
import random
from collections import defaultdict
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
from deltalake import write_deltalake

from . import backtest, gold, ml, silver, universe
from .backtest import BacktestConfig, Prices, Run, Signals, simulate, summarize
from .config import Settings, Watchlist
from .landing import utc_now
from .sources import alpaca_bars, fred, tiingo
from .universe import Member

log = logging.getLogger(__name__)

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
EQUAL_WEIGHT_FUND = "RSP"
MACRO = ("T10Y2Y", "VIXCLS", "FEDFUNDS")
MODELS_NEEDED = ["stg_prices", "stg_macro", "gold_price_features", "gold_signals_daily",
                 "gold_macro_monthly", "gold_ml_features"]
MAX_GAP = timedelta(days=20)       # a longer hole means another company or a relisting
FAILED_BELOW = 0.2                 # last price under 20% of its 1-year high: assume a wipeout
# Vendor price breaks found by reading every one-day move above +100% or below -60%.
# Spin-off days adjusted wrongly: treat that day's return as zero.
BAD_ADJUSTMENTS = {"APTV": date(2017, 12, 5), "RTX": date(2020, 4, 3),
                   "TGNA@201706": date(2017, 6, 1)}
# Bankruptcy exits: the old shares were cancelled and the symbol went to new ones.
CANCELLED = {"CHK@201803": date(2021, 2, 10), "MNK@201707": date(2022, 10, 27)}
BROAD_TOP_N = 50                   # ML picks when a 4-stock portfolio is too narrow


# ---------------------------------------------------------------- prices

def clean_series(series: dict[date, float], member: Member, last_day: date,
                 calendar: list[date]) -> dict[date, float]:
    """Keep the unbroken stretch around the membership, and book a wipeout as a loss.

    A symbol can carry another company's prices before or after a long gap. And when a
    company fails, exchange prices simply stop at the last trade, which would hide the
    loss: SVB last traded at $106 on the exchange and was worth nearly nothing after.
    """
    days = sorted(d for d, px in series.items() if px > 0)
    if not days:
        return {}
    anchor_end = member.end or last_day
    runs: list[list[date]] = [[days[0]]]
    for a, b in zip(days, days[1:], strict=False):
        if b - a > MAX_GAP:
            runs.append([])
        runs[-1].append(b)
    # The stretch with the most days inside the membership is the right company.
    best = max(runs, key=lambda r: sum(member.start <= d < anchor_end for d in r))
    if not any(member.start <= d < anchor_end for d in best):
        return {}
    out = {d: series[d] for d in best}
    end = best[-1]
    if last_day - end > MAX_GAP:
        high = max(out[d] for d in best[-252:])
        seized = member.reason == "bankruptcy" and (end - anchor_end) < timedelta(days=30)
        if seized or out[end] < FAILED_BELOW * high:
            after = next((d for d in calendar if d > end), None)
            if after:
                out[after] = 1e-9
    return out


def repair(prices: Prices, members: list[Member]) -> Prices:
    """Undo known vendor breaks, and stop acquired companies soon after they left."""
    out = dict(prices)
    for m in members:
        if m.reason == "acquired" and m.id in out:
            stop = m.end + timedelta(days=30)      # later prices are a reused symbol
            out[m.id] = {d: px for d, px in out[m.id].items() if d <= stop}
    for key, day in BAD_ADJUSTMENTS.items():
        series = out.get(key, {})
        before = max((d for d in series if d < day), default=None)
        if day in series and before:
            scale = series[day] / series[before]
            out[key] = {d: px * scale if d < day else px for d, px in series.items()}
    for key, day in CANCELLED.items():
        if day in out.get(key, {}):
            out[key] = {d: px for d, px in out[key].items() if d < day} | {day: 1e-9}
    return {k: s for k, s in out.items() if s}


def download(settings: Settings, wl: Watchlist, members: list[Member], safe_asset: str,
             today: date, bars=None, tiingo_http=None) -> tuple[Prices, Prices]:
    """(stock-era prices by member id or fund ticker, sector-fund prices since 1998)."""
    bars = bars or alpaca_bars.client(settings.alpaca_key_id, settings.alpaca_secret)
    first = alpaca_bars.FIRST_DAY
    end = today - timedelta(days=1)
    funds = sorted({*wl.tickers, safe_asset, wl.benchmark, EQUAL_WEIGHT_FUND})
    wanted = [m for m in members if m.end is None or m.end > first]
    by_asof: dict[date, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for m in wanted:
        asof = end if m.end is None else m.end - timedelta(days=1)
        by_asof[asof][m.ticker].append(m.id)
    raw: Prices = {}
    current = sorted({*by_asof.pop(end, {}), *funds})
    for i in range(0, len(current), 100):
        raw.update(alpaca_bars.fetch_closes(bars, current[i:i + 100], first, end, end))
    for n, (asof, tickers) in enumerate(sorted(by_asof.items())):
        got = alpaca_bars.fetch_closes(bars, sorted(tickers), first, end, asof)
        for ticker, series in got.items():
            for member_id in tickers[ticker]:
                raw[member_id] = series
        if n % 50 == 0:
            log.info("former members: %d of %d dates", n, len(by_asof))
    calendar = sorted(raw[wl.benchmark])
    by_id = {m.id: m for m in wanted}
    prices = {k: s if k not in by_id else clean_series(s, by_id[k], calendar[-1], calendar)
              for k, s in raw.items()}
    prices = {k: s for k, s in prices.items() if s}

    tiingo_http = tiingo_http or tiingo.client(settings.tiingo_key)
    sector: Prices = {}
    for ticker in [*SECTORS, wl.benchmark, safe_asset]:
        payload, _ = tiingo.fetch_prices(tiingo_http, ticker, date(1998, 12, 1), end)
        sector[ticker] = {r["trade_date"]: r["adj_close"]
                          for r in tiingo.parse(payload, ticker, utc_now())}
    return prices, sector


def download_macro(settings: Settings, http=None) -> list[dict]:
    http = http or fred.client()
    rows = []
    for series_id in MACRO:
        payload, _ = fred.fetch_series(http, series_id, date(2015, 1, 1), settings.fred_key)
        rows += fred.parse(payload, series_id, utc_now())
    return rows


# ---------------------------------------------------------------- signals and features

def build_gold(settings: Settings, prices: Prices, macro: list[dict]) -> None:
    """Run the live dbt models, unchanged, on these prices in this folder's warehouse."""
    fetched = utc_now()
    schema = silver.PRICES.schema
    empty = {f.name: None for f in schema}

    def batches():
        for ticker, series in sorted(prices.items()):
            yield pa.RecordBatch.from_pylist(
                [{**empty, "ticker": ticker, "trade_date": d, "close": px, "adj_close": px,
                  "source": "fair_test", "source_rank": 1, "fetched_at": fetched}
                 for d, px in sorted(series.items())], schema=schema)

    write_deltalake(settings.table_uri("silver", "prices_daily"),
                    pa.RecordBatchReader.from_batches(schema, batches()), mode="overwrite")
    write_deltalake(settings.table_uri("silver", "macro_observations"),
                    pa.Table.from_pylist(macro, schema=silver.MACRO.schema), mode="overwrite")
    gold.run_dbt(settings, "run", ["--select", *MODELS_NEEDED])


def load_signals(settings: Settings) -> Signals:
    con = duckdb.connect(str(settings.warehouse_path), read_only=True)
    try:
        cur = con.execute("select ticker, trade_date, signal from gold.gold_signals_daily")
        signals: Signals = defaultdict(dict)
        while rows := cur.fetchmany(100_000):
            for ticker, d, signal in rows:
                signals[ticker][d] = signal
        return dict(signals)
    finally:
        con.close()


def member_signals(signals: Signals, members: list[Member]) -> Signals:
    """Signals only while in the index, so leaving it forces a sale at the next rebalance."""
    return {m.id: {d: s for d, s in signals[m.id].items() if m.active(d)}
            for m in members if m.id in signals}


# ---------------------------------------------------------------- strategies

def rules_strategy(calendar: list[date], signals: Signals, cfg: BacktestConfig):
    held: set[str] = set()

    def choose(i: int) -> dict[str, float]:
        nonlocal held
        held = backtest.next_held(
            held, {t: s.get(calendar[i], "no signal") for t, s in signals.items()})
        return backtest.target_weights(held, cfg)
    return choose


def equal_strategy(calendar: list[date], prices: Prices, eligible):
    def choose(i: int) -> dict[str, float]:
        live = [t for t in eligible(calendar[i]) if prices[t].get(calendar[i], 0) > 1e-6]
        return {t: 1 / len(live) for t in live}
    return choose


def hold_strategy(ticker: str, start: int):
    return lambda i: {ticker: 1.0} if i == start else None


def monthly_returns(run: Run) -> dict[tuple[int, int], float]:
    last: dict[tuple[int, int], float] = {}
    for d, v in zip(run.dates, run.values, strict=True):
        last[(d.year, d.month)] = v
    months = sorted(last)
    return {b: last[b] / last[a] - 1 for a, b in zip(months, months[1:], strict=False)}


def edge(run: Run, against: Run) -> dict:
    """Average yearly gap between two strategies, with a 95% range and t-statistic."""
    a, b = monthly_returns(run), monthly_returns(against)
    gaps = np.array([a[m] - b[m] for m in sorted(a) if m in b])
    mean, se = gaps.mean(), gaps.std(ddof=1) / math.sqrt(len(gaps))
    return {"per_year": mean * 12, "low": (mean - 1.96 * se) * 12,
            "high": (mean + 1.96 * se) * 12, "t": mean / se if se else None,
            "months": len(gaps)}


def report(runs: dict[str, Run], against: tuple[str, ...]) -> dict:
    return {name: {**summarize(run),
                   "edge": {b: edge(run, runs[b]) for b in against if b != name}}
            for name, run in runs.items()}


# ---------------------------------------------------------------- the tests

def sp500_test(calendar, prices, signals, members, cfg, start, picks=None) -> dict[str, Run]:
    member_sig = member_signals(signals, members)
    traded = {**{t: prices[t] for t in member_sig},
              **{t: prices[t] for t in (cfg.safe_asset, cfg.benchmark, EQUAL_WEIGHT_FUND)}}
    plain = replace(cfg, safe_asset="")
    priced = [m for m in members if m.id in member_sig]

    runs = {
        "rules": simulate(calendar, traded, rules_strategy(calendar, member_sig, cfg), cfg, start),
        "equal_weight": simulate(calendar, traded, equal_strategy(
            calendar, traded, lambda d: [m.id for m in priced if m.active(d)]), plain, start),
        "SPY": simulate(calendar, traded, hold_strategy(cfg.benchmark, start), plain, start),
        "RSP": simulate(calendar, traded, hold_strategy(EQUAL_WEIGHT_FUND, start), plain, start),
    }
    for name, (scores, top_n) in (picks or {}).items():
        ml_cfg = replace(cfg, ml_top_n=top_n)

        def choose(i: int, scores=scores, ml_cfg=ml_cfg) -> dict[str, float]:
            chosen = backtest.ml_picks(scores.get(calendar[i], {}), ml_cfg)
            return backtest.target_weights(chosen, ml_cfg)
        runs[name] = simulate(calendar, traded, choose, cfg, start)
    return runs


def lists_test(calendar, prices, signals, members, wl: Watchlist, cfg, start,
               draws: int = 500, seed: int = 7) -> dict:
    """The live list's funds plus random day-one members instead of the picked stocks.

    Each list is fixed for the whole period, like a real watchlist. "Picked stocks" are
    the live tickers that are index members; the others are funds and stay.
    """
    day = calendar[start]
    pool = sorted(m.id for m in members if m.active(day) and m.id in signals
                  and signals[m.id].get(day, "no signal") != "no signal")
    symbols = {m.ticker for m in members}
    tickers = [t for t in wl.tickers if t != cfg.safe_asset and t in prices]
    picked = [t for t in tickers if t in symbols]
    funds = [t for t in tickers if t not in symbols]
    plain = replace(cfg, safe_asset="", max_weight=1.0)

    def play(names: list[str]) -> dict:
        sig = {t: signals[t] for t in names}
        px = {t: prices[t] for t in [*names, cfg.safe_asset]}
        r = summarize(simulate(calendar, px, rules_strategy(calendar, sig, cfg), cfg, start))
        e = summarize(simulate(calendar, px, equal_strategy(calendar, px, lambda d: names),
                               plain, start))
        return {"rules_cagr": r["cagr"], "equal_cagr": e["cagr"],
                "rules_max_drawdown": r["max_drawdown"], "equal_max_drawdown": e["max_drawdown"],
                "rules_sharpe": r["sharpe"], "equal_sharpe": e["sharpe"]}

    rng = random.Random(seed)
    results = [play(funds + rng.sample(pool, len(picked))) for _ in range(draws)]
    spy = summarize(simulate(calendar, {cfg.benchmark: prices[cfg.benchmark]},
                             hold_strategy(cfg.benchmark, start), plain, start))
    yours = play(tickers)

    def share(test) -> float:
        return sum(test(r) for r in results) / len(results)

    out = {
        "draws": draws, "picked": picked, "funds": funds, "yours": yours,
        "spy_cagr": spy["cagr"], "spy_max_drawdown": spy["max_drawdown"],
        "rules_beat_equal": share(lambda r: r["rules_cagr"] > r["equal_cagr"]),
        "rules_beat_spy": share(lambda r: r["rules_cagr"] > spy["cagr"]),
        "equal_beat_spy": share(lambda r: r["equal_cagr"] > spy["cagr"]),
        "rules_smaller_drawdown": share(
            lambda r: r["rules_max_drawdown"] > r["equal_max_drawdown"]),
        "rules_better_sharpe": share(lambda r: r["rules_sharpe"] > r["equal_sharpe"]),
        "lists_below_yours_rules": share(lambda r: r["rules_cagr"] < yours["rules_cagr"]),
        "lists_below_yours_equal": share(lambda r: r["equal_cagr"] < yours["equal_cagr"]),
    }
    for key in yours:
        q = np.quantile([r[key] for r in results], [0.05, 0.5, 0.95])
        out[key] = dict(zip(("p5", "median", "p95"), map(float, q), strict=True))
    return out


def sector_test(settings: Settings, sector: Prices, cfg: BacktestConfig) -> dict:
    build_gold(settings, sector, [])
    signals = load_signals(settings)
    calendar = sorted(sector[cfg.benchmark])
    universe_ = {t: signals[t] for t in SECTORS}
    start = next(i for i, d in enumerate(calendar)
                 if all(s.get(d, "no signal") != "no signal" for s in universe_.values()))
    plain = replace(cfg, safe_asset="")
    runs = {
        "rules": simulate(calendar, sector, rules_strategy(calendar, universe_, cfg), cfg, start),
        "equal_weight": simulate(calendar, sector, equal_strategy(
            calendar, sector, lambda d: SECTORS), plain, start),
        "SPY": simulate(calendar, sector, hold_strategy(cfg.benchmark, start), plain, start),
    }
    return report(runs, ("equal_weight", "SPY"))


# ---------------------------------------------------------------- ML on index members

def member_dataset(settings: Settings, members: list[Member]) -> ml.Dataset:
    """gold_ml_features rows for stocks that were in the index that day (train and test)."""
    con = duckdb.connect(str(settings.warehouse_path), read_only=True)
    try:
        con.register("members", pa.table({
            "id": [m.id for m in members],
            "start_date": pa.array([m.start for m in members], pa.date32()),
            "end_date": pa.array([m.end or date.max for m in members], pa.date32())}))
        cols = ", ".join(f"f.{c}::double as {c}" for c in ml.FEATURES)
        t = con.sql(f"""
            select f.ticker, f.trade_date, {cols}, f.beat_benchmark::int::double as y,
                   f.fwd_excess_log_ret::double as excess
            from gold.gold_ml_features f join members m
              on m.id = f.ticker and f.trade_date >= m.start_date and f.trade_date < m.end_date
            order by f.trade_date, f.ticker""").to_arrow_table()
    finally:
        con.close()

    def num(name: str) -> np.ndarray:
        return t[name].to_numpy(zero_copy_only=False).astype(float)
    return ml.Dataset(
        tickers=np.array(t["ticker"].to_pylist(), dtype=object),
        dates=t["trade_date"].to_numpy(zero_copy_only=False).astype("datetime64[D]"),
        X=np.column_stack([num(c) for c in ml.FEATURES]), y=num("y"), excess=num("excess"))


def walk_forward(ds: ml.Dataset, decision_days: set[date],
                 cfg: ml.MLConfig) -> tuple[dict, list[dict]]:
    """Same yearly walk-forward as the live ML step; keeps scores for decision days only.

    Returns ({model: {day: {ticker: prob}}}, metrics). About 40 times the live rows, so
    it works on arrays instead of one dict per prediction.
    """
    calendar = [d.astype(date) for d in np.unique(ds.dates)]
    row_year = ds.dates.astype("datetime64[Y]").astype(int) + 1970
    keep_day = np.isin(ds.dates, np.array(sorted(decision_days), dtype="datetime64[D]"))
    scores: dict = {m: defaultdict(dict) for m in ml.MODELS}
    metrics = []
    for year in sorted(set(row_year))[cfg.min_train_years:]:
        cutoff = ml.train_cutoff(calendar, date(int(year), 1, 1), cfg)
        train = (ds.dates <= np.datetime64(cutoff)) & ~np.isnan(ds.y)
        test = row_year == year
        probs = {}
        for name in ("logistic", "gbm"):
            model = ml.make_model(name, cfg.seed).fit(ds.X[train], ds.y[train].astype(int))
            probs[name] = model.predict_proba(ds.X[test])[:, 1]
        probs["ensemble"] = (probs["logistic"] + probs["gbm"]) / 2
        keep = keep_day[test]
        for name, p in probs.items():
            for t, d, pr in zip(ds.tickers[test][keep], ds.dates[test][keep], p[keep],
                                strict=True):
                scores[name][d.astype(date)][t] = float(pr)
            metrics.append({"model": name, "test_year": int(year), "train_end": cutoff,
                            **ml.score(p, ds.y[test], ds.excess[test])})
        log.info("ml %s: trained to %s on %d rows", year, cutoff, int(train.sum()))
    return {m: dict(v) for m, v in scores.items()}, metrics


# ---------------------------------------------------------------- run everything

def coverage(calendar, prices, members, start) -> dict:
    """How much of the real index we have prices for: what is missing can still bias us."""
    days = [calendar[i] for i in backtest.month_ends(calendar) if i >= start]
    have = total = 0
    missing: dict[str, int] = defaultdict(int)
    for d in days:
        for m in members:
            if m.active(d):
                total += 1
                if d in prices.get(m.id, {}):
                    have += 1
                else:
                    missing[m.id] += 1
    worst = sorted(missing.items(), key=lambda kv: -kv[1])
    jumps = [(k, d.isoformat(), round(s[d] / s[p] - 1, 2)) for k, s in prices.items()
             for p, d in zip(sorted(s), sorted(s)[1:], strict=False)
             if s[d] > 1e-6 and not 0.4 < s[d] / s[p] < 2.0]
    return {"member_months": total, "covered": have / total,
            "missing": worst, "big_jumps": jumps,
            "wiped_out": sorted(k for k, s in prices.items() if min(s.values()) <= 1e-9)}


def run(settings: Settings, out_dir: Path, wl: Watchlist | None = None,
        cfg: BacktestConfig | None = None, draws: int = 500) -> dict:
    wl, cfg = wl or Watchlist.load(), cfg or BacktestConfig.load()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "download.pkl"      # our own file; delete it to download again
    if cache.exists():
        members, prices, sector, macro = pickle.loads(cache.read_bytes())
        log.info("using prices already downloaded in %s", cache)
    else:
        members = universe.fetch_members()
        prices, sector = download(settings, wl, members, cfg.safe_asset, utc_now().date())
        macro = download_macro(settings)
        cache.write_bytes(pickle.dumps((members, prices, sector, macro)))

    prices = repair(prices, members)

    def own(name: str) -> Settings:
        return replace(settings, lake_uri=str((out_dir / name).resolve()),
                       warehouse_path=out_dir / f"{name}.duckdb")

    result: dict = {"sectors": sector_test(own("sectors"), sector, cfg)}
    stocks = own("stocks")
    build_gold(stocks, prices, macro)
    signals = load_signals(stocks)
    calendar = sorted(prices[cfg.benchmark])
    start = next(i for i, d in enumerate(calendar)
                 if signals[cfg.benchmark].get(d, "no signal") != "no signal")
    result["coverage"] = coverage(calendar, prices, members, start)
    result["sp500"] = report(sp500_test(calendar, prices, signals, members, cfg, start),
                             ("equal_weight", "SPY", "RSP"))
    result["lists"] = lists_test(calendar, prices, signals, members, wl, cfg, start, draws)
    log.info("rules done, starting ML")

    ds = member_dataset(stocks, members)
    days = {calendar[i] for i in backtest.month_ends(calendar)}
    years = sorted({d.year for d in calendar})
    ml_cfg = ml.MLConfig()
    ml_start = next(i for i, d in enumerate(calendar) if d.year == years[ml_cfg.min_train_years])
    scores, metrics = walk_forward(ds, days | {calendar[ml_start]}, ml_cfg)
    picks = {f"ml_ensemble_top{n}": (scores["ensemble"], n)
             for n in (cfg.ml_top_n, BROAD_TOP_N)}
    result["sp500_ml_years"] = report(
        sp500_test(calendar, prices, signals, members, cfg, ml_start, picks),
        ("equal_weight", "SPY", "RSP"))
    result["ml_metrics"] = metrics
    (out_dir / "result.json").write_text(json.dumps(result, indent=1, default=str))
    return result
