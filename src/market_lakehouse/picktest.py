"""Would the stock-picking rule have helped? Replayed on the S&P 500 as it was.

Prices are the ones cached by `fair-test`, with companies that later failed or left. The
rule in picks.py runs unchanged, only with what was public that day. Three questions:

  mixes      60 SPY / 20 QQQ / 20 picks, against SPY and against the same mix with five
             random stocks from the same shortlist
  slice      the five picks alone, where a difference is easiest to see
  every month  do higher scores lead to higher returns next month, across all candidates?

Once a year is only nine or ten decisions, so each test is repeated with the yearly date in
each of the twelve months: a good result that depends on the month is luck.

Known gaps, which `price only` (momentum alone) does not have: companies that left the index
by merger or failure have no filings match, so their profit numbers count as average; and
the SEC frames hold the latest version of each number, so later corrections are included.
"""

from __future__ import annotations

import json
import logging
import pickle
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np

from . import market, picks
from .backtest import month_ends, summarize
from .config import Settings
from .fairtest import repair
from .hybrid import CORE, GROWTH, Panel, play
from .picks import Candidate
from .sources import edgar
from .universe import Member

log = logging.getLogger(__name__)
MIX = {CORE: 0.6, GROWTH: 0.2}
RULES = {"rule": picks.WEIGHTS, "price only": {"momentum": 1.0}}
YEAR, MONTH = 252, 21


def with_picks(tickers: list[str]) -> dict[str, float]:
    return MIX | {t: (1 - sum(MIX.values())) / len(tickers) for t in tickers}


def alone(tickers: list[str]) -> dict[str, float]:
    return {t: 1 / len(tickers) for t in tickers}


def shortlist(panel: Panel, members: list[Member], i: int, facts_on: Callable[[str, date], dict],
              industries: dict[str, str | None]) -> list[Candidate]:
    day, out = panel.calendar[i], []
    for m in members:
        if not (m.active(day) and panel.buyable(m.id, i)):
            continue
        px = panel.px[i - YEAR:i + 1, panel.col[m.id]]
        if np.isnan(px[0]):
            continue
        swings = np.std(px[1:] / px[:-1] - 1, ddof=1) * np.sqrt(YEAR)
        out.append(Candidate(m.id, px[-1 - MONTH] / px[0] - 1, float(swings),
                             industry=industries.get(m.id), **facts_on(m.id, day)))
    return picks.eligible(out)


def chosen_by(pool: list[Candidate], weights: dict[str, float]) -> list[str]:
    return [c.ticker for c in picks.choose(pool, picks.scores(pool, weights))]


def yearly_test(panel: Panel, pools: dict[int, list[Candidate]], draws: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    rows: dict[str, list[dict]] = {}
    for month in range(1, 13):
        days = [i for i in pools if panel.calendar[i].month == month]

        def result(choose, days=days) -> tuple[float, float]:
            s = summarize(play(panel, days[0], choose, days))
            return s["cagr"], s["max_drawdown"]

        spy = result(lambda i: {CORE: 1.0})
        for shape, weights in (("mix", with_picks), ("slice", alone)):
            random_ = []
            for _ in range(draws):
                chosen = {i: [pools[i][k].ticker for k in rng.choice(len(pools[i]), picks.N_PICKS,
                                                                    replace=False)] for i in days}
                random_.append(result(lambda i, c=chosen, w=weights: w(c[i])))
            rand = np.array(random_)
            for name, score_weights in RULES.items():
                got = result(lambda i, s=score_weights, w=weights: w(chosen_by(pools[i], s)))
                rows.setdefault(f"{shape}: {name}", []).append({
                    "month": month, "decisions": len(days), "cagr": got[0], "max_drawdown": got[1],
                    "spy_cagr": spy[0], "spy_max_drawdown": spy[1],
                    "random_median_cagr": float(np.median(rand[:, 0])),
                    "random_median_drawdown": float(np.median(rand[:, 1])),
                    "beats_random": float((got[0] > rand[:, 0]).mean())})
        log.info("yearly test: month %d of 12", month)

    def average(r: list[dict]) -> dict:
        return {k: float(np.mean([x[k] for x in r])) for k in r[0] if k != "month"} | {
            "months_beating_spy": sum(x["cagr"] > x["spy_cagr"] for x in r)}
    return {name: {"average": average(r), "by_month": r} for name, r in rows.items()}


def ranks(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values)).astype(float)


def monthly_test(panel: Panel, pools: dict[int, list[Candidate]]) -> dict:
    """Next month's return of the top fifth minus the average candidate, and the rank
    correlation between score and return (0 = the score says nothing)."""
    out = {}
    for name, weights in RULES.items():
        gaps, corr = [], []
        days = sorted(pools)
        for i, j in zip(days, days[1:], strict=False):
            score = picks.scores(pools[i], weights)
            cols = [panel.col[c.ticker] for c in pools[i]]
            ret = panel.px[j + 1, cols] / panel.px[i + 1, cols] - 1
            s = np.array([score[c.ticker] for c in pools[i]])
            top = s >= np.quantile(s, 0.8)
            gaps.append(ret[top].mean() - ret.mean())
            corr.append(np.corrcoef(ranks(s), ranks(ret))[0, 1])

        def stat(x: list[float]) -> dict:
            a = np.array(x)
            se = a.std(ddof=1) / np.sqrt(len(a))
            return {"mean": float(a.mean()), "t": float(a.mean() / se) if se else None}
        out[name] = {"months": len(gaps), "top_fifth_gap": stat(gaps), "rank_correlation":
                     stat(corr)}
    return out


def run(settings: Settings, prices_file: Path, out_dir: Path, draws: int = 200,
        seed: int = 7) -> dict:
    """`settings` should point at a side folder; it only needs the SEC user agent."""
    out_dir.mkdir(parents=True, exist_ok=True)
    members, prices, _, _ = pickle.loads(prices_file.read_bytes())    # written by fair-test
    prices = repair(prices, members)
    wanted = {m.id for m in members} | {CORE, GROWTH}
    panel = Panel(sorted(prices[CORE]), {k: s for k, s in prices.items() if k in wanted})

    market.load_fundamentals(settings)
    http = edgar.client(settings.sec_user_agent)
    tickers = edgar.ticker_to_cik(http)
    # After a merger or failure the symbol may belong to another company: no match then.
    cik_of = {m.id: picks.find_cik(tickers, m.ticker) for m in members
              if m.id in prices and (m.end is None or m.reason == "market cap")}
    by_cik = picks.load_industries(settings, http, {c for c in cik_of.values() if c})
    industries = {t: by_cik.get(c) for t, c in cik_of.items()}
    facts = picks.load_facts(settings)

    days = [i for i in month_ends(panel.calendar) if YEAR <= i < len(panel.calendar) - 1]
    pools = {i: shortlist(panel, members, i,
                          lambda t, d: picks.company_facts(facts, cik_of.get(t), d), industries)
             for i in days}
    everyone = [c for pool in pools.values() for c in pool]
    result = {
        "from": panel.calendar[days[0]], "to": panel.calendar[-1], "draws": draws,
        "shortlist_size": len(everyone) / len(days),
        "with_filings": sum(c.profitable is not None for c in everyone) / len(everyone),
        "yearly": yearly_test(panel, pools, draws, seed), "monthly": monthly_test(panel, pools),
        "picks_each_december": {
            panel.calendar[i].isoformat(): chosen_by(pools[i], picks.WEIGHTS)
            for i in days if panel.calendar[i].month == 12},
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1, default=str))
    return result
