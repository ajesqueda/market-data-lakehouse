"""Paper portfolio: planning, guardrails, the paper-only broker, and the propose/apply loop."""

from datetime import date

import duckdb
import pytest
import yaml

from market_lakehouse import alpaca, paper
from market_lakehouse.alpaca import Position
from market_lakehouse.backtest import BacktestConfig

BT = BacktestConfig(benchmark="SPY", safe_asset="BND", max_weight=0.25, cost_bps=5)
CFG = paper.PaperConfig(repo="me/paper", min_trade_usd=50, bt=BT)


def test_live_endpoint_is_refused_before_any_request():
    with pytest.raises(alpaca.NotPaperError):
        alpaca.PaperBroker("k", "s", base_url="https://api.alpaca.markets")
    with pytest.raises(alpaca.NotPaperError):
        alpaca.check_paper("https://paper-api.alpaca.markets.evil.example")
    assert alpaca.check_paper("https://paper-api.alpaca.markets/") == alpaca.PAPER_URL


def test_rules_targets_match_the_backtest_rules():
    targets = paper.rules_targets({"AAPL", "JPM"},
                                  {"AAPL": "hold", "JPM": "trim", "COST": "buy", "BND": "buy"},
                                  BT)
    assert targets == {"AAPL": 0.25, "COST": 0.25, "BND": 0.5}


def test_plan_orders_sells_first_closes_exits_and_skips_dust():
    positions = [Position("JPM", 10, 5_000.0), Position("AAPL", 5, 24_990.0)]
    orders = paper.plan_orders({"AAPL": 0.25, "COST": 0.25, "BND": 0.5}, positions,
                               equity=100_000, min_trade=50)
    assert orders[0] == {"ticker": "JPM", "side": "sell", "notional": 5_000.0, "close": True}
    assert {o["ticker"] for o in orders} == {"JPM", "COST", "BND"}     # AAPL diff is $10
    assert [o["side"] for o in orders] == ["sell", "buy", "buy"]


def test_rebalance_once_a_month_or_when_empty():
    pos = [Position("AAPL", 1, 1.0)]
    assert paper.needs_rebalance(date(2027, 1, 3), date(2026, 12, 20), pos)
    assert not paper.needs_rebalance(date(2026, 12, 27), date(2026, 12, 20), pos)
    assert paper.needs_rebalance(date(2026, 12, 27), date(2026, 12, 20), [])


def _proposal(**kw):
    p = {"created": "2026-12-20", "orders": [
        {"ticker": "COST", "side": "buy", "notional": 25_000},
        {"ticker": "BND", "side": "buy", "notional": 50_000}]}
    return p | kw


def test_guardrails_pass_a_normal_proposal():
    assert paper.validate(_proposal(), {"COST", "BND"}, 100_000, 100_000, BT,
                          date(2026, 12, 21)) == []


@pytest.mark.parametrize("change, expected", [
    ({"created": "2026-12-01"}, "older than 7 days"),
    ({"orders": [{"ticker": "GME", "side": "buy", "notional": 10}]}, "not on the watchlist"),
    ({"orders": [{"ticker": "COST", "side": "buy", "notional": 40_000}]}, "above the 25% cap"),
    ({"orders": [{"ticker": "BND", "side": "buy", "notional": 150_000}]}, "no margin"),
    ({"orders": [{"ticker": "COST", "side": "short", "notional": 10}]}, "buy or sell"),
    ({"orders": [{"ticker": "COST", "side": "buy", "notional": -5}]}, "positive number"),
])
def test_guardrails_block_edits_that_break_the_rules(change, expected):
    problems = paper.validate(_proposal(**change), {"COST", "BND"}, 100_000, 100_000, BT,
                              date(2026, 12, 21))
    assert any(expected in p for p in problems), problems


class FakeBroker:
    def __init__(self, positions=None, equity=100_000.0, cash=100_000.0):
        self._positions = positions or []
        self.acct = {"equity": str(equity), "cash": str(cash)}
        self.sent = []

    def account(self):
        return self.acct

    def positions(self):
        return self._positions

    def submit_notional(self, ticker, side, notional, client_order_id):
        self.sent.append((ticker, side, notional, client_order_id))
        return {"id": f"oid-{len(self.sent)}"}

    def close_position(self, ticker):
        self.sent.append((ticker, "close"))
        return {"id": "close-1"}


class FakeRepo:
    def __init__(self):
        self.files = {}       # (branch, path) -> text
        self.prs = []

    def default_branch(self):
        return "main"

    def read(self, path, ref=None):
        return self.files.get((ref or "main", path))

    def write(self, path, text, message, branch):
        self.files[(branch, path)] = text

    def branch_from(self, new, base):
        for (b, p), t in list(self.files.items()):
            if b == base:
                self.files[(new, p)] = t

    def open_pr(self, head, base, title, body):
        pr = {"head": {"ref": head}, "html_url": f"https://gh/pr/{len(self.prs) + 1}",
              "merged_at": None, "title": title, "body": body}
        self.prs.append(pr)
        return pr

    def pulls(self, state="closed", per_page=30):
        merged = state == "closed"
        return [p for p in self.prs if bool(p["merged_at"]) == merged]

    def merge(self, pr):
        head = pr["head"]["ref"]
        for (b, p), t in list(self.files.items()):
            if b == head:
                self.files[("main", p)] = t
        pr["merged_at"] = "2026-12-20T20:00:00Z"


@pytest.fixture
def warehouse(settings):
    con = duckdb.connect(str(settings.warehouse_path))
    con.execute("create schema gold")
    con.execute("""create table gold.gold_signals_daily as select * from (values
        ('AAPL', date '2026-12-18', 'buy', 'uptrend with 3-month momentum'),
        ('JPM',  date '2026-12-18', 'trim', 'price below 200-day average'),
        ('BND',  date '2026-12-18', 'hold', '3-month return not positive'))
        t(ticker, trade_date, signal, reason)""")
    con.execute("""create table gold.gold_ml_latest as select * from (values
        ('ensemble', 1, 'AAPL', 0.56, date '2026-12-18'))
        t(model, rank, ticker, prob_beat, as_of)""")
    con.close()
    return settings


class WL:
    tickers = ["SPY", "AAPL", "JPM", "BND"]


def test_propose_then_merge_then_apply_sends_paper_orders_once(warehouse):
    broker, repo = FakeBroker(), FakeRepo()
    out = paper.propose(warehouse, CFG, date(2026, 12, 20), broker, repo)
    assert out["orders"] == 2 and out["pull_request"].endswith("/1")
    proposal = yaml.safe_load(repo.files[("proposal/2026-12-20", "proposals/2026-12-20.yml")])
    assert proposal["targets"] == {"AAPL": 0.25, "BND": 0.75}
    assert proposal["shadow_ml"] == {"AAPL": 0.56}
    assert "Alpaca *paper*" in repo.prs[0]["body"]
    assert proposal["reasons"]["BND"].startswith("safe asset")
    # A second run while the first proposal waits for review opens nothing new.
    again = paper.propose(warehouse, CFG, date(2026, 12, 21), broker, repo)
    assert again["skipped"].startswith("still waiting") and len(repo.prs) == 1

    # Nothing is sent before the owner merges.
    assert paper.apply(warehouse, CFG, date(2026, 12, 20), broker, repo, WL())["applied"] \
        == "none"
    assert broker.sent == []

    repo.merge(repo.prs[0])
    assert paper.apply(warehouse, CFG, date(2026, 12, 21), broker, repo, WL())["applied"] \
        == "2026-12-20"
    assert [(t, s) for t, s, *_ in broker.sent] == [("AAPL", "buy"), ("BND", "buy")]
    assert yaml.safe_load(repo.files[("main", "state.yml")]) == {"last_rebalance": "2026-12-20"}
    # Applying again is a no-op: applied/<date>.yml is the record.
    paper.apply(warehouse, CFG, date(2026, 12, 21), broker, repo, WL())
    assert len(broker.sent) == 2


def test_an_edited_proposal_that_breaks_a_guardrail_is_not_sent(warehouse):
    broker, repo = FakeBroker(), FakeRepo()
    paper.propose(warehouse, CFG, date(2026, 12, 20), broker, repo)
    edited = yaml.safe_load(repo.files[("proposal/2026-12-20", "proposals/2026-12-20.yml")])
    edited["orders"].append({"ticker": "GME", "side": "buy", "notional": 100})
    repo.files[("proposal/2026-12-20", "proposals/2026-12-20.yml")] = yaml.safe_dump(edited)
    repo.merge(repo.prs[0])
    out = paper.apply(warehouse, CFG, date(2026, 12, 21), broker, repo, WL())
    assert out["rejected"] == "2026-12-20" and broker.sent == []
    record = yaml.safe_load(repo.files[("main", "applied/2026-12-20.yml")])
    assert record["status"] == "rejected by guardrails"


def test_mid_month_week_writes_a_report_and_no_pull_request(warehouse):
    broker = FakeBroker(positions=[Position("AAPL", 1, 25_000.0), Position("BND", 1, 75_000.0)])
    repo = FakeRepo()
    repo.files[("main", "state.yml")] = "last_rebalance: '2026-12-06'\n"
    out = paper.propose(warehouse, CFG, date(2026, 12, 20), broker, repo)
    assert out == {"pull_request": "none", "orders": 0, "rebalance": False}
    assert ("main", "reports/2026-12-20.md") in repo.files and repo.prs == []


def test_snapshot_appends_account_and_positions(warehouse):
    from dataclasses import replace

    s = replace(warehouse, alpaca_key_id="k", alpaca_secret="s")
    broker = FakeBroker(positions=[Position("AAPL", 2, 500.0)], equity=100_100, cash=99_600)
    assert paper.snapshot(s, broker) == {"equity": 100_100.0, "positions": 1}
    paper.snapshot(s, broker)                        # same day twice: one row
    con = duckdb.connect(str(s.warehouse_path), read_only=True)
    try:
        assert con.execute("select count(*) from gold.gold_paper_account").fetchone() == (1,)
        assert con.execute("select ticker from gold.gold_paper_positions").fetchall() \
            == [("AAPL",)]
    finally:
        con.close()
    assert paper.snapshot(warehouse) == {"skipped": "no Alpaca paper keys"}


def test_a_second_proposal_on_the_same_day_gets_its_own_name(warehouse):
    broker, repo = FakeBroker(), FakeRepo()
    paper.propose(warehouse, CFG, date(2026, 12, 20), broker, repo)
    repo.merge(repo.prs[0])
    paper.apply(warehouse, CFG, date(2026, 12, 20), broker, repo, WL())
    broker._positions = []                    # the paper account was reset
    out = paper.propose(warehouse, CFG, date(2026, 12, 20), broker, repo)
    assert out["orders"] == 2
    assert repo.prs[-1]["head"]["ref"] == "proposal/2026-12-20-2"
    repo.merge(repo.prs[-1])
    assert paper.apply(warehouse, CFG, date(2026, 12, 20), broker, repo, WL())["applied"] \
        == "2026-12-20-2"
