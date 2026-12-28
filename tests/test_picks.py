"""The picking rule, what it may know on a day, the proposal, and the replay end to end."""

import json
import pickle
from datetime import date

import duckdb
import numpy as np
import pyarrow as pa
import pytest
import yaml
from deltalake import write_deltalake

from market_lakehouse import market, picks, picktest, universe
from market_lakehouse.http import Client
from market_lakehouse.picks import Candidate
from market_lakehouse.sources import edgar
from market_lakehouse.universe import Member
from tests.conftest import FakeResponse, FakeSession
from tests.test_hybrid import walk, weekdays

REV, OLD_REV = picks.REVENUE[1], picks.REVENUE[0]


def test_percentiles_ties_and_unknowns():
    p = picks.percentiles({"a": 1.0, "b": 2.0, "c": 2.0, "d": 3.0, "e": None})
    assert p == pytest.approx({"a": 0, "b": 0.5, "c": 0.5, "d": 1, "e": 0.5})


def test_wild_and_losing_companies_are_left_out():
    pool = [Candidate(f"S{n}", 0.1, 0.2 + n / 100, profitable=n != 0) for n in range(11)]
    kept = {c.ticker for c in picks.eligible(pool)}
    assert kept == {f"S{n}" for n in range(1, 9)}


def test_best_five_one_per_industry():
    pool = [Candidate("A", 0.9, 0.2, industry="technology"),
            Candidate("B", 0.8, 0.2, industry="technology"),
            *(Candidate(f"X{n}", 0.5 - n / 10, 0.2) for n in range(6))]
    got = [c.ticker for c in picks.choose(pool, picks.scores(pool, {"momentum": 1.0}))]
    assert got == ["A", "X0", "X1", "X2", "X3"]


@pytest.mark.parametrize(("sic", "name"), [
    ("3571", "technology"), ("2834", "health"), ("2911", "energy"), ("6798", "real estate"),
    ("6021", "financials"), ("5331", "staples"), ("3711", "consumer"), ("3721", "industrials"),
    ("", None), (None, None), ("9999", None)])
def test_industry(sic, name):
    assert picks.industry(sic) == name


def test_a_report_is_unknown_until_it_was_public():
    facts = {1: {"NetIncomeLoss": {2023: (date(2023, 12, 31), 10.0),
                                   2024: (date(2024, 12, 31), -5.0)},
                 REV: {2022: (date(2022, 12, 31), 80.0), 2023: (date(2023, 12, 31), 100.0),
                       2024: (date(2024, 12, 31), 90.0)}}}
    before = picks.company_facts(facts, 1, date(2025, 3, 1))
    assert before == {"profitable": True, "margin": pytest.approx(0.1),
                      "growth": pytest.approx(0.25)}
    assert picks.company_facts(facts, 1, date(2025, 6, 1))["profitable"] is False
    assert picks.company_facts(facts, 1, date(2028, 1, 1)) == {}, "too old to use"
    assert picks.company_facts(facts, None, date(2025, 6, 1)) == {}


def test_growth_never_mixes_two_revenue_tags():
    facts = {1: {OLD_REV: {2022: (date(2022, 12, 31), 50.0)},
                 REV: {2023: (date(2023, 12, 31), 100.0)}}}
    assert picks.company_facts(facts, 1, date(2024, 6, 1)) == {}


def sec_client(names):
    listing = {str(n): {"ticker": t, "cik_str": n + 1} for n, t in enumerate(names)}
    sics = ["3571", "2834", "2911", "6021", "4911", "2080", "3711"]

    def company(url, params):
        return FakeResponse(200, {"sic": sics[int(url[-15:-5]) % len(sics)]})

    def frame(url, params):
        year = int(url.split("CY")[1][:4])
        scale = 10 if "NetIncome" in url else 100
        return FakeResponse(200, {"data": [
            {"cik": n + 1, "end": f"{year}-12-31", "val": scale * (1 + n / 50) ** (year - 2013)}
            for n in range(len(names))]})
    return Client(session=FakeSession([("company_tickers", FakeResponse(200, listing)),
                                       ("/submissions/", company), ("/frames/", frame)]))


def test_live_picks_and_the_proposal(settings, monkeypatch):
    names = [f"S{n}" for n in range(12)]
    monkeypatch.setattr(universe, "fetch_members",
                        lambda http, ref: [Member(t, t, date(2000, 1, 1), None) for t in names])
    write_deltalake(settings.table_uri("silver", "market_fundamentals"), pa.Table.from_pylist(
        [{"cik": n + 1, "concept": c, "year": 2024, "period_end": date(2024, 12, 31),
          "value": 10.0} for n in range(12) for c in ("NetIncomeLoss", REV)],
        schema=market.FUNDAMENTALS))
    con = duckdb.connect(str(settings.warehouse_path))
    con.execute("create schema gold")
    con.execute("create table gold.gold_market_snapshot (symbol varchar, name varchar, "
                "kind varchar, as_of date, momentum_12_1 double, volatility_1y double)")
    for n, t in enumerate([*names, "SPY", "QQQ"]):
        con.execute("insert into gold.gold_market_snapshot values (?,?,?,'2025-12-26',?,?)",
                    [t, f"{t} Inc", "fund" if t in ("SPY", "QQQ") else "stock", n / 10,
                     0.2 + n / 100])
    con.close()
    out = picks.run(settings, sec_client(names))
    chosen = out["picks"].split(", ")
    assert len(chosen) == 5 and out["members"] == 12 and out["scored"] < 12
    assert not {"SPY", "QQQ", "S11"} & set(chosen)

    class Repo:
        files = {"mix.yml": yaml.safe_dump({"weights": {"SPY": 0.6, "QQQ": 0.2, "OLD": 0.2}})}
        written, open_prs = {}, []

        def default_branch(self):
            return "main"

        def pulls(self, state):
            return self.open_prs

        def read(self, path, ref):
            return self.files[path]

        def branch_from(self, new, base):
            self.branch = new

        def write(self, path, text, message, branch):
            assert branch != "main"
            self.written[path] = text

        def open_pr(self, head, base, title, body):
            self.open_prs = [{"html_url": "pr", "head": {"ref": head}}]
            self.body = body
            return self.open_prs[0]

    repo = Repo()
    mix = picks.open_pr(settings, repo)["mix"]
    assert mix == {"SPY": 0.6, "QQQ": 0.2, **{t: pytest.approx(0.04) for t in chosen}}
    assert list(repo.written) == ["mix.yml"] and "OLD" in repo.body
    assert "still waiting" in picks.open_pr(settings, repo)["skipped"]


def test_replay_end_to_end(settings, tmp_path, monkeypatch):
    days = weekdays(date(2016, 1, 4), date(2019, 6, 28))
    names = [f"S{n}" for n in range(30)]
    members = [Member(t, t, date(2000, 1, 1), None) for t in names]
    # Later stocks drift faster, so past winners keep winning and the rule must find them.
    prices = {t: walk(days, n, drift=n * 1e-4) for n, t in enumerate(names)}
    prices |= {"SPY": walk(days, 90), "QQQ": walk(days, 91)}
    (tmp_path / "download.pkl").write_bytes(pickle.dumps((members, prices, {}, [])))
    http = sec_client(names)
    monkeypatch.setattr(edgar, "client", lambda agent: http)
    picktest.run(settings, tmp_path / "download.pkl", tmp_path / "out", draws=5)
    r = json.loads((tmp_path / "out" / "result.json").read_text())
    assert r["monthly"]["price only"]["rank_correlation"]["mean"] > 0.1
    assert r["yearly"]["slice: price only"]["average"]["beats_random"] > 0.5
    assert len(r["yearly"]["mix: rule"]["by_month"]) == 12
    assert all(len(v) == 5 for v in r["picks_each_december"].values())


def test_shortlist_uses_nothing_after_the_decision_day():
    days = weekdays(date(2016, 1, 4), date(2017, 12, 29))
    members = [Member(f"S{n}", f"S{n}", date(2000, 1, 1), None) for n in range(10)]
    prices = {m.id: walk(days, n) for n, m in enumerate(members)}
    i = 300
    changed = {t: {d: p * (3 if k > i + 1 else 1) for k, (d, p) in enumerate(s.items())}
               for t, s in prices.items()}
    a, b = (picktest.shortlist(picktest.Panel(days, p), members, i, lambda t, d: {}, {})
            for p in (prices, changed))
    assert [c.ticker for c in a] == [c.ticker for c in b]
    assert np.allclose([c.momentum for c in a], [c.momentum for c in b])
