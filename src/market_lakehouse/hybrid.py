"""Hybrid test: an index core plus a more aggressive slice, compared with SPY alone.

The mixes below were fixed before any result was seen, so the best one was not simply the
luckiest of many tries. Each is rebalanced once a year: decide on the last trading day of
the year, trade at the next close.

  stocks    ten years on the S&P 500 as it was (prices cached by `fair-test`). The stock
            slice is 5 random members, drawn many times over, because nobody can know today
            which picks will win. One mix uses a mechanical pick instead: the 10 members
            with the best 12-month return, skipping the latest month.
  funds     fund-only mixes over their full history, so 2000-02 and 2008 are included.
"""

from __future__ import annotations

import json
import logging
import pickle
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .backtest import Prices, Run, summarize
from .config import Settings
from .fairtest import edge, repair
from .landing import utc_now
from .sources import tiingo
from .universe import Member

log = logging.getLogger(__name__)

CORE, GROWTH, SMALL_VALUE = "SPY", "QQQ", "IJS"
STOCKS, MOMENTUM = "stocks", "momentum"       # placeholders filled in at each rebalance
FUND_MIXES = {
    "SPY": {CORE: 1.0},
    "QQQ": {GROWTH: 1.0},
    "70 SPY / 30 QQQ": {CORE: 0.7, GROWTH: 0.3},
    "70 SPY / 30 small value": {CORE: 0.7, SMALL_VALUE: 0.3},
}
STOCK_MIXES = {
    "80 SPY / 20 stocks": {CORE: 0.8, STOCKS: 0.2},
    "60 SPY / 40 stocks": {CORE: 0.6, STOCKS: 0.4},
    "60 SPY / 20 QQQ / 20 stocks": {CORE: 0.6, GROWTH: 0.2, STOCKS: 0.2},
}
MOMENTUM_MIXES = {"80 SPY / 20 momentum": {CORE: 0.8, MOMENTUM: 0.2}}
REFERENCE = {"stocks only": {STOCKS: 1.0}}    # not a candidate: shows the slice by itself
N_STOCKS = 5
N_MOMENTUM = 10
COST_BPS = 5.0
WINDOW_YEARS = 10


class Panel:
    """Prices as one array (days x names), carrying the last price forward after an exit:
    an acquired company turns into cash, a failed one stays at nearly zero."""

    def __init__(self, calendar: list[date], prices: Prices):
        self.calendar = calendar
        self.names = sorted(prices)
        self.col = {n: j for j, n in enumerate(self.names)}
        self.px = np.full((len(calendar), len(self.names)), np.nan)
        for j, name in enumerate(self.names):
            series, last = prices[name], np.nan
            for i, d in enumerate(calendar):
                last = series.get(d, last)
                self.px[i, j] = last
        self.trading = np.array([[d in prices[n] for n in self.names] for d in calendar])

    def buyable(self, name: str, i: int) -> bool:
        """It has a live price on the decision day and on the trade day."""
        j = self.col.get(name)
        return (j is not None and self.trading[i, j] and self.trading[i + 1, j]
                and self.px[i + 1, j] > 1e-6)


def year_ends(calendar: list[date], start: int) -> list[int]:
    return [i for i in range(start, len(calendar) - 1)
            if i == start or calendar[i].year != calendar[i + 1].year]


def play(panel: Panel, start: int, choose, decisions: list[int] | None = None) -> Run:
    """Value of 1.0 from the first trade. `choose(i)` gives target weights decided on day i.
    Decides at every year end unless `decisions` (day numbers, the first is `start`) is given."""
    decisions = decisions or year_ends(panel.calendar, start)
    value, held, values, traded = 1.0, {}, [], 0.0
    for n, i in enumerate(decisions):
        first = i + 1
        last = decisions[n + 1] + 1 if n + 1 < len(decisions) else len(panel.calendar) - 1
        target = choose(i)
        moved = sum(abs(target.get(t, 0) - held.get(t, 0)) for t in {*target, *held})
        traded += moved
        value *= 1 - moved * COST_BPS / 10_000
        cols = [panel.col[t] for t in target]
        growth = panel.px[first:last + 1][:, cols] / panel.px[first, cols]
        parts = growth * np.array(list(target.values()))
        total = parts.sum(axis=1)
        values += list(value * (total[:-1] if n + 1 < len(decisions) else total))
        value *= total[-1]
        held = dict(zip(target, parts[-1] / total[-1], strict=True))
    dates = panel.calendar[start + 1:start + 1 + len(values)]
    return Run(dates, [float(v) for v in values], [1.0] * len(values), traded)


def fill(mix: dict[str, float], slot: str, picks: list[str]) -> dict[str, float]:
    out = {t: w for t, w in mix.items() if t != slot}
    for p in picks if slot in mix else []:
        out[p] = out.get(p, 0) + mix[slot] / len(picks)
    return out


def member_pools(panel: Panel, members: list[Member], start: int) -> dict[int, list[str]]:
    return {i: [m.id for m in members if m.active(panel.calendar[i]) and panel.buyable(m.id, i)]
            for i in year_ends(panel.calendar, start)}


def random_picker(panel: Panel, pools: dict[int, list[str]], rng: np.random.Generator):
    """Five random members, kept for as long as they trade; an exit is replaced at the
    next yearly rebalance by another random member of that day."""
    held: list[str] = []

    def picks(i: int) -> list[str]:
        nonlocal held
        held = [t for t in held if panel.buyable(t, i)]
        pool = [t for t in pools[i] if t not in held]
        held += [str(t) for t in rng.choice(pool, N_STOCKS - len(held), replace=False)]
        return list(held)
    return picks


def momentum_picks(panel: Panel, members: list[Member], i: int) -> list[str]:
    past, recent = max(i - 252, 0), i - 21
    scored = [(panel.px[recent, panel.col[m.id]] / panel.px[past, panel.col[m.id]], m.id)
              for m in members if m.active(panel.calendar[i]) and panel.buyable(m.id, i)
              and not np.isnan(panel.px[past, panel.col[m.id]])]
    return [t for _, t in sorted(scored, reverse=True)[:N_MOMENTUM]]


def stats(run: Run, spy: Run) -> dict:
    s = summarize(run)
    out = {k: s[k] for k in ("start_date", "end_date", "cagr", "volatility", "sharpe",
                             "max_drawdown", "traded_per_year")}
    peak, peak_day, longest = 0.0, run.dates[0], 0
    for d, v in zip(run.dates, run.values, strict=True):
        if v >= peak:
            peak, peak_day = v, d
        longest = max(longest, (d - peak_day).days)
    by_year: dict[int, float] = {}
    for d, v in zip(run.dates, run.values, strict=True):
        by_year[d.year] = v
    years = sorted(by_year)
    out |= {"final_of_1000": 1000 * run.values[-1] / run.values[0],
            "longest_underwater_years": longest / 365.25,
            "by_year": {b: by_year[b] / by_year[a] - 1
                        for a, b in zip(years, years[1:], strict=False)}}
    if run is not spy:
        out["edge_vs_spy"] = edge(run, spy)
    return out


def rolling(run: Run, spy: Run) -> dict:
    """Every ten-year stretch, starting each month: how often did it beat SPY?"""
    month = {(d.year, d.month): (v, s) for d, v, s in
             zip(run.dates, run.values, spy.values, strict=True)}
    keys = sorted(month)
    n = WINDOW_YEARS * 12
    a = np.array([month[k] for k in keys])
    cagr = (a[n:] / a[:-n]) ** (1 / WINDOW_YEARS) - 1
    return {"windows": len(cagr), "beat_spy": float((cagr[:, 0] > cagr[:, 1]).mean()),
            "worst": float(cagr[:, 0].min()), "median": float(np.median(cagr[:, 0])),
            "spy_worst": float(cagr[:, 1].min())}


def funds_test(funds: Prices) -> dict:
    out = {}
    for label, names in (("since QQQ began", (CORE, GROWTH)),
                         ("since small value began", (CORE, GROWTH, SMALL_VALUE))):
        first = max(min(funds[n]) for n in names)
        calendar = [d for d in sorted(funds[CORE]) if d >= first]
        panel = Panel(calendar, {n: funds[n] for n in names})
        runs = {k: play(panel, 0, lambda i, m=m: m) for k, m in FUND_MIXES.items()
                if set(m) <= set(names)}
        out[label] = {k: {**stats(r, runs[CORE]), "rolling": rolling(r, runs[CORE])}
                      for k, r in runs.items()}
    return out


def stocks_test(panel: Panel, members: list[Member], start: int, draws: int,
                seed: int = 11) -> dict:
    runs = {k: play(panel, start, lambda i, m=m: m) for k, m in FUND_MIXES.items()}
    for k, m in MOMENTUM_MIXES.items():
        runs[k] = play(panel, start, lambda i, m=m: fill(
            m, MOMENTUM, momentum_picks(panel, members, i)))
    spy = runs[CORE]
    out: dict = {"mixes": {k: stats(r, spy) for k, r in runs.items()}, "random": {}}
    base = summarize(spy)
    pools = member_pools(panel, members, start)
    for name, mix in {**STOCK_MIXES, **REFERENCE}.items():
        rows = []
        for n in range(draws):           # the same picks for every mix
            pick = random_picker(panel, pools, np.random.default_rng([seed, n]))
            r = play(panel, start, lambda i, m=mix, p=pick: fill(m, STOCKS, p(i)))
            s = summarize(r)
            rows.append((s["cagr"], s["max_drawdown"], 1000 * r.values[-1] / r.values[0]))
        a = np.array(rows)
        out["random"][name] = {
            "draws": draws, "beat_spy": float((a[:, 0] > base["cagr"]).mean()),
            "deeper_drop_than_spy": float((a[:, 1] < base["max_drawdown"]).mean()),
            **{k: dict(zip(("p5", "p25", "median", "p75", "p95"),
                           np.quantile(a[:, c], [.05, .25, .5, .75, .95]).tolist(),
                           strict=True))
               for c, k in enumerate(("cagr", "max_drawdown", "final_of_1000"))}}
    # Every day-one member, bought once and kept: how many beat SPY?
    day = start + 1
    ids = pools[start]
    grew = np.array([panel.px[-1, panel.col[t]] / panel.px[day, panel.col[t]] for t in ids])
    spy_grew = panel.px[-1, panel.col[CORE]] / panel.px[day, panel.col[CORE]]
    out["single_stocks"] = {
        "count": len(ids), "beat_spy": float((grew > spy_grew).mean()),
        "lost_money": float((grew < 1).mean()), "lost_half": float((grew < .5).mean()),
        "median_growth": float(np.median(grew)), "spy_growth": float(spy_grew)}
    return out


def fetch_funds(settings: Settings, end: date, http=None) -> Prices:
    http = http or tiingo.client(settings.tiingo_key)
    out: Prices = {}
    for ticker in (CORE, GROWTH, SMALL_VALUE):
        payload, _ = tiingo.fetch_prices(http, ticker, date(1998, 12, 1), end)
        out[ticker] = {r["trade_date"]: r["adj_close"]
                       for r in tiingo.parse(payload, ticker, utc_now())}
    return out


def run(settings: Settings, prices_file: Path, out_dir: Path, draws: int = 1000) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    members, prices, _, _ = pickle.loads(prices_file.read_bytes())   # written by fair-test
    prices = repair(prices, members)
    calendar = sorted(prices[CORE])
    cache = out_dir / "funds.pkl"
    if cache.exists():
        funds = pickle.loads(cache.read_bytes())
    else:
        funds = fetch_funds(settings, calendar[-1] + timedelta(days=1))
        cache.write_bytes(pickle.dumps(funds))
    funds = {t: {d: px for d, px in s.items() if d <= calendar[-1]} for t, s in funds.items()}
    result: dict = {"funds": funds_test(funds)}
    log.info("funds done, starting stocks")
    # Start on the last trading day of the first year, so a 12-month return exists.
    start = next(i for i in range(len(calendar) - 1)
                 if calendar[i].year != calendar[i + 1].year)
    wanted = {m.id for m in members} | {CORE, GROWTH}
    panel = Panel(calendar, {**{k: s for k, s in prices.items() if k in wanted},
                             SMALL_VALUE: funds[SMALL_VALUE]})
    result["stocks"] = stocks_test(panel, members, start, draws)
    (out_dir / "result.json").write_text(json.dumps(result, indent=1, default=str))
    return result
