"""Choose the five stocks of the stock slice, from the pipeline's own data.

The rule was written down before any result was seen:

1. Start from the S&P 500 members of that day, so every pick is a large, established company.
2. Leave out companies that lost money last year and the fifth with the wildest prices.
3. Score the rest from 0 to 1 against each other: half momentum (the last year without the
   latest month), a quarter profit margin, a quarter sales growth. A missing number counts
   as average.
4. Take the best five, at most one per industry.

`picks-test` replays this rule on the index as it was. The result is a proposal: `open_pr`
writes the new mix.yml as a pull request in the private paper-portfolio repo, and even once
merged, the orders come as their own proposal to review.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

import duckdb
import yaml

from . import lake, universe
from .config import Settings
from .http import Client
from .sources import edgar
from .state import State

log = logging.getLogger(__name__)

N_PICKS = 5
WILDEST = 0.2                          # this share of the most volatile stocks is left out
WEIGHTS = {"momentum": 0.5, "margin": 0.25, "growth": 0.25}
REPORT_LAG = timedelta(days=120)       # a yearly report counts as public this long after year end
STALE = timedelta(days=730)
REVENUE = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax")

# First match wins, so narrow codes come before the wide ranges around them.
INDUSTRIES = [
    ("health", [(2833, 2836), (3840, 3851), (5122, 5122), (5912, 5912), (6324, 6324),
                (8000, 8099), (8731, 8734)]),
    ("technology", [(3570, 3579), (3660, 3679), (3810, 3829), (7370, 7379), (3559, 3559)]),
    ("energy", [(1300, 1389), (2900, 2999)]),
    ("staples", [(2000, 2199), (2840, 2844), (5140, 5149), (5331, 5331), (5400, 5499)]),
    ("real estate", [(6500, 6599), (6798, 6798)]),
    ("financials", [(6000, 6799)]),
    ("utilities", [(4900, 4999)]),
    ("media and telecom", [(2710, 2749), (4800, 4899), (7800, 7999)]),
    ("materials", [(1000, 1499), (2600, 2699), (2800, 2899), (3200, 3399)]),
    ("consumer", [(2200, 2599), (3000, 3199), (3630, 3659), (3710, 3716), (3750, 3751),
                  (3940, 3949), (5000, 5999), (7000, 7299)]),
    ("industrials", [(1500, 1799), (3400, 3999), (4000, 4799), (7300, 7699), (8700, 8799)]),
]


@dataclass(frozen=True)
class Candidate:
    ticker: str
    momentum: float
    volatility: float
    margin: float | None = None
    growth: float | None = None
    profitable: bool | None = None
    industry: str | None = None


def industry(sic: str | int | None) -> str | None:
    code = int(sic) if str(sic or "").isdigit() else 0
    return next((name for name, spans in INDUSTRIES
                 if any(a <= code <= b for a, b in spans)), None)


def percentiles(values: dict[str, float | None]) -> dict[str, float]:
    """Place of each value among the known ones, 0 to 1 (ties share); unknown is 0.5."""
    known = sorted(v for v in values.values() if v is not None)
    if len(known) < 2:
        return dict.fromkeys(values, 0.5)
    first: dict[float, int] = {}
    count: dict[float, int] = defaultdict(int)
    for i, v in enumerate(known):
        first.setdefault(v, i)
        count[v] += 1
    return {t: 0.5 if v is None else (first[v] + (count[v] - 1) / 2) / (len(known) - 1)
            for t, v in values.items()}


def eligible(candidates: list[Candidate]) -> list[Candidate]:
    calm = percentiles({c.ticker: c.volatility for c in candidates})
    return [c for c in candidates if calm[c.ticker] <= 1 - WILDEST and c.profitable is not False]


def scores(pool: list[Candidate], weights: dict[str, float] = WEIGHTS) -> dict[str, float]:
    ranks = {name: percentiles({c.ticker: getattr(c, name) for c in pool}) for name in weights}
    return {c.ticker: sum(w * ranks[n][c.ticker] for n, w in weights.items()) for c in pool}


def choose(pool: list[Candidate], score: dict[str, float], n: int = N_PICKS) -> list[Candidate]:
    """Best first, one per industry. A company with no known industry is never blocked."""
    out: list[Candidate] = []
    for c in sorted(pool, key=lambda c: (-score[c.ticker], c.ticker)):
        if len(out) < n and (c.industry is None or c.industry not in {p.industry for p in out}):
            out.append(c)
    return out


# ---------------------------------------------------------------- company facts

Facts = dict[int, dict[str, dict[int, tuple[date, float]]]]    # cik -> concept -> year -> value


def load_facts(settings: Settings) -> Facts:
    facts: Facts = defaultdict(lambda: defaultdict(dict))
    for r in lake.read(settings.table_uri("silver", "market_fundamentals")).to_pylist():
        facts[r["cik"]][r["concept"]][r["year"]] = (r["period_end"], r["value"])
    return facts


def company_facts(facts: Facts, cik: int | None, day: date) -> dict:
    """Margin, growth and profit from the latest yearly report public on `day`."""
    concepts = facts.get(cik) or {}

    def latest(concept: str) -> int | None:
        return max((y for y, (end, _) in concepts.get(concept, {}).items()
                    if end + REPORT_LAG <= day and day - end <= STALE), default=None)

    year = latest("NetIncomeLoss")
    out: dict = {}
    if year is not None:
        out["profitable"] = concepts["NetIncomeLoss"][year][1] > 0
    # A company can switch revenue tags; use one tag for both years, whichever is newer.
    tags = [(y, -i, tag) for i, tag in enumerate(REVENUE) if (y := latest(tag)) is not None]
    if tags:
        rev_year, _, tag = max(tags)
        revenue = concepts[tag][rev_year][1]
        before = concepts[tag].get(rev_year - 1, (None, 0.0))[1]
        if revenue > 0 and rev_year == year:
            out["margin"] = concepts["NetIncomeLoss"][year][1] / revenue
        if revenue > 0 and before > 0:
            out["growth"] = revenue / before - 1
    return out


def find_cik(ciks: dict[str, int], ticker: str) -> int | None:
    return ciks.get(ticker) or ciks.get(ticker.replace(".", "-"))


def load_industries(settings: Settings, http: Client, wanted: set[int]) -> dict[int, str | None]:
    """Industry per company, asked once and remembered (a company rarely changes it)."""
    state = State(settings.state_dir / "sic.json")
    for cik in sorted(wanted):
        if state.get(str(cik)) is None:
            try:
                state.set(str(cik), edgar.fetch_sic(http, cik))
            except Exception as exc:
                log.warning("industry of %s: %s", cik, exc)
    return {cik: industry(state.get(str(cik))) for cik in wanted}


# ---------------------------------------------------------------- live picks

def run(settings: Settings, sec_http: Client | None = None,
        index_http: Client | None = None) -> dict:
    """Score today's members and write gold.gold_stock_picks (all scored, picks marked)."""
    if not settings.sec_user_agent:
        return {"skipped": "no SEC_USER_AGENT"}
    sec_http = sec_http or edgar.client(settings.sec_user_agent)
    con = duckdb.connect(str(settings.warehouse_path))
    try:
        market = {r[0]: r[1:] for r in con.execute(
            "select symbol, as_of, momentum_12_1, volatility_1y, name from "
            "gold.gold_market_snapshot where momentum_12_1 is not null "
            "and volatility_1y is not null").fetchall()}
        as_of = max(v[0] for v in market.values())
        members = [m.ticker for m in universe.fetch_members(index_http, universe.LATEST)
                   if m.active(as_of) and m.ticker in market]
        ciks = edgar.ticker_to_cik(sec_http)
        cik_of = {t: find_cik(ciks, t) for t in members}
        industries = load_industries(settings, sec_http, {c for c in cik_of.values() if c})
        facts = load_facts(settings)
        pool = eligible([
            Candidate(t, market[t][1], market[t][2], industry=industries.get(cik_of[t]),
                      **company_facts(facts, cik_of[t], as_of)) for t in members])
        score = scores(pool)
        picked = [c.ticker for c in choose(pool, score)]
        con.execute("""create or replace table gold.gold_stock_picks (as_of date, rank integer,
            ticker varchar, name varchar, industry varchar, score double, momentum_12_1 double,
            volatility_1y double, net_margin double, sales_growth double, picked boolean)""")
        ranked = sorted(pool, key=lambda c: (-score[c.ticker], c.ticker))
        con.executemany("insert into gold.gold_stock_picks values (?,?,?,?,?,?,?,?,?,?,?)", [
            (as_of, n, c.ticker, market[c.ticker][3], c.industry, score[c.ticker], c.momentum,
             c.volatility, c.margin, c.growth, c.ticker in picked)
            for n, c in enumerate(ranked, 1)])
    finally:
        con.close()
    return {"as_of": as_of.isoformat(), "members": len(members), "scored": len(pool),
            "picks": ", ".join(picked)}


# ---------------------------------------------------------------- the proposal

def new_mix(current: dict[str, float], funds: set[str], picked: list[str]) -> dict[str, float]:
    """Keep every fund at its weight and split the rest evenly between the picks."""
    kept = {t: w for t, w in current.items() if t in funds}
    share = (1 - sum(kept.values())) / len(picked)
    if share <= 0:
        raise ValueError("the current mix has no stock slice to fill")
    return kept | {t: round(share, 6) for t in picked}


def render_pr_body(rows: list[dict], mix: dict[str, float], old: dict[str, float]) -> str:
    def pct(v: float | None) -> str:
        return "unknown" if v is None else f"{v:.0%}"

    lines = [f"## New stocks for the stock slice, prices as of {rows[0]['as_of']}", "",
             "**Merge** to use this mix. No order is sent by merging: the next weekly run opens "
             "the orders as their own pull request. **Close** to keep the current stocks.", "",
             "| Stock | Industry | Score | Last year* | Price swings | Profit margin "
             "| Sales growth |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['ticker']} ({r['name']}) | {r['industry'] or 'unknown'} | {r['score']:.2f} "
              f"| {pct(r['momentum_12_1'])} | {pct(r['volatility_1y'])} | {pct(r['net_margin'])} "
              f"| {pct(r['sales_growth'])} |" for r in rows]
    lines += ["", "*Return over the last 12 months, leaving out the latest one.", "",
              "**Leaving:** " + (", ".join(sorted(set(old) - set(mix))) or "nothing"),
              "**New mix:** " + ", ".join(f"{t} {w:.0%}" for t, w in mix.items()), "",
              "**Know before merging:** replayed on 2017-2026, this rule did no better than five "
              "random stocks from the same shortlist, and the picks alone trailed SPY "
              "(8.9% against 13.9% a year). Treat it as a paper experiment.", "",
              "_Research output from the home lab pipeline, not investment advice._"]
    return "\n".join(lines)


def open_pr(settings: Settings, repo=None) -> dict:
    from .github_repo import Repo
    from .paper import PaperConfig, parse_mix

    repo = repo or Repo(PaperConfig.load().repo, settings.paper_github_token)
    con = duckdb.connect(str(settings.warehouse_path), read_only=True)
    try:
        rows = con.execute("select * from gold.gold_stock_picks where picked order by rank"
                           ).to_arrow_table().to_pylist()
        funds = {r[0] for r in con.execute(
            "select symbol from gold.gold_market_snapshot where kind = 'fund'").fetchall()}
    finally:
        con.close()
    main = repo.default_branch()
    waiting = [p["html_url"] for p in repo.pulls("open") if p["head"]["ref"].startswith("mix/")]
    if waiting:
        return {"pull_request": "none", "skipped": f"still waiting on {waiting[0]}"}
    old = parse_mix(repo.read("mix.yml", main))
    mix = new_mix(old, funds, [r["ticker"] for r in rows])
    text = yaml.safe_dump({"weights": mix}, sort_keys=False)
    parse_mix(text)                    # the same check the weekly run makes
    branch = f"mix/{rows[0]['as_of']}"
    repo.branch_from(branch, main)
    repo.write("mix.yml", text, f"mix: stocks picked from data as of {rows[0]['as_of']}", branch)
    joining = ", ".join(sorted(set(mix) - set(old))) or "no change"
    pr = repo.open_pr(branch, main, f"New stocks for the mix: {joining}",
                      render_pr_body(rows, mix, old))
    return {"pull_request": pr["html_url"], "mix": mix}
