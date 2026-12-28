"""Paper portfolio: weekly proposal as a pull request, applied to Alpaca PAPER after merge.

The loop, with a person in charge of every step that trades:

1. `propose` (Sunday): reads today's signals and the paper account, writes
   proposals/<date>.yml and opens a pull request in the private paper-portfolio repo.
   The strategy rebalances once a month, like the backtest, so on other weeks it only
   commits a short report and opens no pull request.
   With `strategy: mix` it holds the fixed weights in mix.yml (in that private repo)
   instead, and rebalances once a year or when mix.yml changes.
2. The owner reviews it: merge to accept (editing the orders first is fine), or close it.
3. `apply` (every few minutes): finds merged, not yet applied proposals, checks them
   against the guardrails below, sends the orders to Alpaca paper, and records the order
   ids in applied/<date>.yml. Buys that need the money from the sells wait for the sells
   to fill, because a small account can't borrow in between.
4. `snapshot` (each pipeline run): account equity and positions -> gold tables, so they
   reach Databricks and the phone widget.

Guardrails, checked again at apply time because the merged file may have been edited:
paper endpoint only (alpaca.py), watchlist or mix tickers only (plus selling what is
held), no margin (buys covered by cash plus sells), no single order above the weight cap
(or its own weight in a fixed mix), at most 30 orders, and a proposal older than 7 days is
never applied. Nothing here can reach a real brokerage account.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import yaml

from . import backtest
from .alpaca import PaperBroker, Position
from .config import ROOT, Settings, Watchlist
from .github_repo import Repo

log = logging.getLogger(__name__)
MAX_ORDERS = 30
MAX_AGE_DAYS = 7
YEAR_DAYS = 365
CASH_BUFFER = 0.995                # keep a little back: prices move before a buy fills
MIN_FUNDED = 0.9                   # below this, a sell must have failed: stop and say so
WAITING = "sells sent, buys waiting"
TZ = ZoneInfo("America/Chicago")   # the owner's clock, not the container's UTC


def local_today() -> date:
    return datetime.now(TZ).date()


@dataclass(frozen=True)
class PaperConfig:
    repo: str = "ajesqueda/paper-portfolio"
    strategy: str = "rules"
    min_trade_usd: float = 50.0
    bt: backtest.BacktestConfig = field(default_factory=backtest.BacktestConfig)

    @classmethod
    def load(cls, path: Path | None = None) -> PaperConfig:
        path = path or ROOT / "config" / "watchlist.yml"
        raw = (yaml.safe_load(path.read_text()) or {}).get("paper") or {}
        return cls(repo=str(raw.get("repo", cls.repo)),
                   strategy=str(raw.get("strategy", cls.strategy)),
                   min_trade_usd=float(raw.get("min_trade_usd", cls.min_trade_usd)),
                   bt=backtest.BacktestConfig.load(path))


# ---------- pure logic (tested without network) ----------

def rules_targets(held: set[str], signals: dict[str, str], cfg: backtest.BacktestConfig
                  ) -> dict[str, float]:
    """Same rule as the backtest: buy adds, trim drops, hold keeps; cap; rest in safe asset."""
    universe = {t: s for t, s in signals.items() if t != cfg.safe_asset}
    weights = backtest.target_weights(backtest.next_held(held, universe), cfg)
    rest = round(1.0 - sum(weights.values()), 10)
    if rest > 0:
        weights[cfg.safe_asset] = rest
    return weights


def plan_orders(targets: dict[str, float], positions: list[Position], equity: float,
                min_trade: float) -> list[dict]:
    """Orders that move the account to the target weights. Sells come first."""
    have = {p.ticker: p.market_value for p in positions}
    orders = []
    for t in sorted(set(targets) | set(have)):
        want = targets.get(t, 0.0) * equity
        diff = want - have.get(t, 0.0)
        if want == 0 and have.get(t, 0.0) > 0:
            orders.append({"ticker": t, "side": "sell", "notional": round(have[t], 2),
                           "close": True})
        elif abs(diff) >= min_trade:
            orders.append({"ticker": t, "side": "buy" if diff > 0 else "sell",
                           "notional": round(abs(diff), 2)})
    return sorted(orders, key=lambda o: o["side"] != "sell")


def needs_rebalance(today: date, last_rebalance: date | None, positions: list[Position]) -> bool:
    """First proposal of each month, or an empty account."""
    if not positions or last_rebalance is None:
        return True
    return (today.year, today.month) != (last_rebalance.year, last_rebalance.month)


def day_of(proposal_id) -> date:
    """'2026-12-20-2' (second proposal that day) -> 2026-12-20."""
    return date.fromisoformat(str(proposal_id)[:10])


def parse_mix(text: str | None) -> dict[str, float]:
    """mix.yml: {weights: {SPY: 0.6, ...}}. The weights must add up to 1."""
    raw = (yaml.safe_load(text or "") or {}).get("weights") or {}
    weights = {str(t).upper(): float(w) for t, w in raw.items()}
    if not weights or min(weights.values()) <= 0 or abs(sum(weights.values()) - 1) > 1e-6:
        raise ValueError("mix.yml needs positive `weights` that add up to 1")
    return weights


def mix_is_due(today: date, state: dict, mix: dict[str, float],
               positions: list[Position]) -> bool:
    """Once a year, when the mix was edited or just chosen, or an empty account."""
    last = state.get("last_rebalance")
    if not positions or not last or state.get("mix") != mix:
        return True
    return (today - day_of(last)).days >= YEAR_DAYS


def validate(proposal: dict, allowed: set[str], equity: float, cash: float,
             cfg: backtest.BacktestConfig, today: date,
             mix: dict[str, float] | None = None,
             held: set[str] | None = None) -> list[str]:
    """Problems that block applying a (possibly hand-edited) proposal; empty = OK.

    With a fixed `mix`, each ticker is capped at its own weight there. Selling what the account
    `held` is always allowed: a stock that just left the mix is on no list any more."""
    problems = []
    allowed = allowed | set(mix or {})
    created = proposal.get("created")
    created = date.fromisoformat(str(created)) if created else None
    if created is None or (today - created).days > MAX_AGE_DAYS:
        problems.append(f"proposal is older than {MAX_AGE_DAYS} days or undated")
    orders = proposal.get("orders") or []
    if len(orders) > MAX_ORDERS:
        problems.append(f"{len(orders)} orders, the limit is {MAX_ORDERS}")
    buys = sells = 0.0
    for o in orders:
        t, side, amount = str(o.get("ticker", "")).upper(), o.get("side"), o.get("notional")
        if t not in allowed and not (side == "sell" and t in (held or set())):
            problems.append(f"{t or '?'} is not on the watchlist")
        if side not in ("buy", "sell"):
            problems.append(f"{t}: side must be buy or sell")
        if not isinstance(amount, int | float) or amount <= 0:
            problems.append(f"{t}: notional must be a positive number")
            continue
        if side == "buy":
            buys += amount
            cap = mix.get(t, 0.0) if mix else cfg.max_weight
            if (mix or t != cfg.safe_asset) and amount > cap * equity * 1.05:
                problems.append(f"{t}: buy of ${amount:,.0f} is above the {cap:.0%} cap")
        else:
            sells += amount
    if buys > cash + sells + 1.0:
        problems.append(f"buys ${buys:,.0f} exceed cash ${cash:,.0f} plus sells "
                        f"${sells:,.0f}: no margin")
    return problems


def render_pr_body(p: dict) -> str:
    acct = p["account"]
    basis = ("fixed weights from mix.yml, rebalanced once a year" if p["strategy"] == "mix"
             else f"signals as of {p['as_of']}")
    lines = [
        f"## Paper proposal for the week of {p['created']}",
        "",
        f"Strategy **{p['strategy']}**, {basis}. "
        f"Paper account: equity ${acct['equity']:,.2f}, cash ${acct['cash']:,.2f}.",
        "",
        "**Merge** to send these orders to the Alpaca *paper* account, edit the "
        "proposal file in this pull request first to change them, or **close** to skip.",
        "",
        "| Ticker | Order | Amount | Target | Why |",
        "|---|---|---|---|---|",
    ]
    for o in p["orders"]:
        lines.append(f"| {o['ticker']} | {o['side']}{' (close)' if o.get('close') else ''} "
                     f"| ${o['notional']:,.2f} | {p['targets'].get(o['ticker'], 0):.0%} "
                     f"| {p['reasons'].get(o['ticker'], '')} |")
    if not p["orders"]:
        lines.append("| - | no trades needed | | | |")
    lines += ["", "**Target weights:** " + ", ".join(
        f"{t} {w:.0%}" for t, w in sorted(p["targets"].items(), key=lambda kv: -kv[1]))]
    if p.get("shadow_ml"):
        lines += ["", "**ML shadow (not traded), odds of beating SPY next month:** " + ", ".join(
            f"{t} {v:.0%}" for t, v in p["shadow_ml"].items())]
    lines += ["", "Guardrails at apply time: paper endpoint only, watchlist or mix tickers only, "
              "no margin, weight cap, at most 30 orders, ignored if older than 7 days.",
              "", "_Research output from the home lab pipeline, not investment advice._"]
    return "\n".join(lines)


# ---------- I/O ----------

def latest_signals(warehouse: Path) -> tuple[date, dict[str, str], dict[str, str],
                                             dict[str, float]]:
    con = duckdb.connect(str(warehouse), read_only=True)
    try:
        rows = con.execute("""
            select ticker, trade_date, signal, reason from gold.gold_signals_daily
            qualify row_number() over (partition by ticker order by trade_date desc) = 1
        """).fetchall()
        ml = con.execute("""select ticker, prob_beat from gold.gold_ml_latest
                            where model = 'ensemble' order by rank""").fetchall() \
            if con.execute("select count(*) from information_schema.tables where "
                           "table_name = 'gold_ml_latest'").fetchone()[0] else []
    finally:
        con.close()
    as_of = max(r[1] for r in rows)
    return (as_of, {r[0]: r[2] for r in rows}, {r[0]: r[3] for r in rows},
            {t: round(float(p), 3) for t, p in ml})


def _broker(settings: Settings) -> PaperBroker:
    return PaperBroker(settings.alpaca_key_id, settings.alpaca_secret, settings.alpaca_base_url)


def _state(repo: Repo, branch: str) -> dict:
    return yaml.safe_load(repo.read("state.yml", branch) or "") or {}


def propose(settings: Settings, cfg: PaperConfig | None = None, today: date | None = None,
            broker: PaperBroker | None = None, repo: Repo | None = None) -> dict:
    cfg = cfg or PaperConfig.load()
    today = today or local_today()
    broker = broker or _broker(settings)
    repo = repo or Repo(cfg.repo, settings.paper_github_token)
    main = repo.default_branch()
    waiting = [p["html_url"] for p in repo.pulls("open")
               if p["head"]["ref"].startswith("proposal/")]
    if waiting:
        # One proposal at a time: never stack a second one on an unreviewed one.
        return {"pull_request": "none", "orders": 0, "rebalance": False,
                "skipped": f"still waiting on {waiting[0]}"}
    acct = broker.account()
    equity, cash = float(acct["equity"]), float(acct["cash"])
    positions = broker.positions()
    as_of, signals, reasons, shadow = latest_signals(settings.warehouse_path)
    state = _state(repo, main)
    if cfg.strategy == "mix":
        targets = parse_mix(repo.read("mix.yml", main))
        rebalance = mix_is_due(today, state, targets, positions)
        reasons = {t: f"{w:.0%} of the fixed mix" for t, w in targets.items()} \
            | {p.ticker: "not in the fixed mix" for p in positions if p.ticker not in targets}
    else:
        held = {p.ticker for p in positions if p.ticker != cfg.bt.safe_asset}
        targets = rules_targets(held, signals, cfg.bt)
        last = state.get("last_rebalance")
        rebalance = needs_rebalance(today, day_of(last) if last else None, positions)
        reasons = {t: reasons.get(t, "") for t in signals} \
            | {cfg.bt.safe_asset: "safe asset: holds what isn't in a Buy/Hold name"}
    orders = plan_orders(targets, positions, equity, cfg.min_trade_usd) if rebalance else []
    proposal = {
        "created": today.isoformat(), "as_of": as_of.isoformat(), "strategy": cfg.strategy,
        "rebalance": rebalance, "account": {"equity": round(equity, 2), "cash": round(cash, 2)},
        "targets": {t: round(w, 4) for t, w in targets.items()},
        "orders": [dict(o, reason=reasons.get(o["ticker"], "")) for o in orders],
        "reasons": reasons,
        "shadow_ml": shadow,
    }
    body = render_pr_body(proposal)
    if not orders:
        repo.write(f"reports/{today}.md", body, f"report: week of {today}", main)
        return {"pull_request": "none", "orders": 0, "rebalance": rebalance}
    # A second proposal on the same day (say, after a paper account reset) gets a suffix,
    # so it never collides with an earlier branch or applied record.
    pid, n = str(today), 1
    while repo.read(f"proposals/{pid}.yml", main) is not None \
            or repo.read(f"applied/{pid}.yml", main) is not None:
        n += 1
        pid = f"{today}-{n}"
    branch = f"proposal/{pid}"
    repo.branch_from(branch, main)
    repo.write(f"proposals/{pid}.yml", yaml.safe_dump(proposal, sort_keys=False),
               f"proposal: week of {today}", branch)
    pr = repo.open_pr(branch, main, f"Paper proposal {today}: {len(orders)} orders", body)
    return {"pull_request": pr["html_url"], "orders": len(orders), "rebalance": rebalance}


def pending(repo: Repo, main: str, per_page: int = 30) -> list[tuple[str, dict, dict]]:
    """Merged proposals with something left to send: (id, pull request, record so far)."""
    out = []
    for pr in repo.pulls("closed", per_page):
        ref = pr["head"]["ref"]
        if not (pr.get("merged_at") and ref.startswith("proposal/")):
            continue
        pid = ref.split("/", 1)[1]
        text = repo.read(f"applied/{pid}.yml", main)
        record = yaml.safe_load(text) if text is not None else {}
        if text is None or (record or {}).get("status") == WAITING:
            out.append((pid, pr, record))
    return sorted(out, key=lambda item: item[1]["merged_at"])


def _send(broker: PaperBroker, pid: str, numbered: list[tuple[int, dict]],
          scale: float = 1.0) -> list[dict]:
    sent = []
    for i, o in numbered:
        t, amount = str(o["ticker"]).upper(), round(float(o["notional"]) * scale, 2)
        if o.get("close"):
            resp = broker.close_position(t)
        else:
            resp = broker.submit_notional(t, o["side"], amount, client_order_id=f"paper-{pid}-{i}")
        sent.append({"ticker": t, "side": o["side"], "notional": amount,
                     "order_id": (resp or {}).get("id")})
    return sent


def apply(settings: Settings, cfg: PaperConfig | None = None, today: date | None = None,
          broker: PaperBroker | None = None, repo: Repo | None = None,
          watchlist: Watchlist | None = None) -> dict:
    cfg = cfg or PaperConfig.load()
    today = today or local_today()
    repo = repo or Repo(cfg.repo, settings.paper_github_token)
    main = repo.default_branch()
    applied, waiting, skipped = [], [], []
    for pid, pr, record in pending(repo, main):
        proposal = yaml.safe_load(repo.read(f"proposals/{pid}.yml", main) or "") or {}
        broker = broker or _broker(settings)
        acct = broker.account()
        numbered = list(enumerate(proposal.get("orders") or []))
        buys = [(i, o) for i, o in numbered if o.get("side") == "buy"]
        cash = float(acct["cash"])
        if record:
            # The sells went out earlier, after every check passed. Buy once they filled.
            open_ids = {o["id"] for o in broker.orders("open")}
            if any(o["order_id"] in open_ids for o in record["orders"]):
                waiting.append(pid)
                continue
            need = sum(float(o["notional"]) for _, o in buys)
            scale = min(1.0, max(cash, 0.0) * CASH_BUFFER / need)
            problem = ""
            if (today - day_of(pid)).days > MAX_AGE_DAYS:
                problem = f"sells took more than {MAX_AGE_DAYS} days"
            elif scale < MIN_FUNDED:      # a sell was rejected or cancelled
                problem = f"cash ${cash:,.0f} covers only {scale:.0%} of the ${need:,.0f} to buy"
            if problem:
                record |= {"status": "buys dropped", "problems": [problem]}
                skipped.append(pid)
            else:
                record["orders"] += _send(broker, pid, buys, scale)
                record["status"] = "sent to Alpaca paper"
                applied.append(pid)
            repo.write(f"applied/{pid}.yml", yaml.safe_dump(record, sort_keys=False),
                       f"applied: {pid} ({record['status']})", main)
            continue

        mix = parse_mix(repo.read("mix.yml", main)) if proposal.get("strategy") == "mix" else None
        allowed = set((watchlist or Watchlist.load()).tickers)
        problems = validate(proposal, allowed, float(acct["equity"]), cash, cfg.bt, today, mix,
                            {p.ticker for p in broker.positions()})
        record = {"proposal": pid, "pull_request": pr["html_url"],
                  "checked_at": datetime.now().isoformat(timespec="seconds")}
        if problems:
            record |= {"status": "rejected by guardrails", "problems": problems}
            skipped.append(pid)
        else:
            sells = [(i, o) for i, o in numbered if o["side"] == "sell"]
            hold_buys = bool(sells) and sum(float(o["notional"]) for _, o in buys) > cash
            record["orders"] = _send(broker, pid, sells if hold_buys else numbered)
            record["status"] = WAITING if hold_buys else "sent to Alpaca paper"
            (waiting if hold_buys else applied).append(pid)
            if proposal.get("rebalance"):
                state = _state(repo, main) | {"last_rebalance": pid}
                state.pop("mix", None)
                if mix:
                    state["mix"] = mix
                repo.write("state.yml", yaml.safe_dump(state), f"state: rebalanced {pid}", main)
        repo.write(f"applied/{pid}.yml", yaml.safe_dump(record, sort_keys=False),
                   f"applied: {pid} ({record['status']})", main)
    return {"applied": ", ".join(applied) or "none", "waiting": ", ".join(waiting) or "none",
            "rejected": ", ".join(skipped) or "none"}


def snapshot(settings: Settings, broker: PaperBroker | None = None) -> dict:
    """Append today's paper account value; replace the positions table."""
    if not (settings.alpaca_key_id and settings.alpaca_secret):
        return {"skipped": "no Alpaca paper keys"}
    broker = broker or _broker(settings)
    acct = broker.account()
    positions = broker.positions()
    con = duckdb.connect(str(settings.warehouse_path))
    try:
        con.execute("create schema if not exists gold")
        con.execute("""create table if not exists gold.gold_paper_account
                       (snapshot_date date primary key, equity double, cash double)""")
        con.execute("insert or replace into gold.gold_paper_account values (?, ?, ?)",
                    [local_today(), float(acct["equity"]), float(acct["cash"])])
        con.execute("""create or replace table gold.gold_paper_positions
                       (ticker varchar, qty double, market_value double)""")
        for p in positions:
            con.execute("insert into gold.gold_paper_positions values (?, ?, ?)",
                        [p.ticker, p.qty, p.market_value])
    finally:
        con.close()
    return {"equity": float(acct["equity"]), "positions": len(positions)}
