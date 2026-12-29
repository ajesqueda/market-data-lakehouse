"""The whole US market: every listed stock and exchange-traded fund, one row per day.

This sits next to the watchlist pipeline and never feeds its signals, ML or backtest.

  silver/market_symbols       what is listed today: name, exchange, stock or fund
  silver/market_prices        adjusted daily bars since 2016 (Alpaca free data)
  silver/market_fundamentals  yearly revenue and net income of every company (SEC frames)
  gold.gold_market_snapshot   the latest day of each symbol: returns, risk, dollars traded

Prices are adjusted, so a split or dividend rewrites a symbol's whole past. Each run
re-reads a short window and compares it with what is stored: a big gap (a split) reloads
that symbol at once, a small one (a dividend) waits for the weekly check. Raw responses
are not kept in landing: the backfill is millions of rows, and it can be downloaded again.
"""

from __future__ import annotations

import csv
import logging
import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
from deltalake import DeltaTable, write_deltalake

from . import lake
from .config import Settings
from .http import Client
from .landing import utc_now
from .sources import alpaca_bars, edgar
from .state import State

log = logging.getLogger(__name__)

SYMBOLS_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt"
EXCHANGES = {"N": "NYSE", "A": "NYSE American", "P": "NYSE Arca", "Q": "Nasdaq", "Z": "Cboe BZX",
             "V": "IEX"}
# Listed things that are neither a common stock nor a fund.
NOT_COMMON = re.compile(r"\b(warrants?|rights?|(?<!common )units?|preferred|preference|notes?|"
                        r"debentures?|subordinated|bonds?)\b|%", re.I)
BATCH = 200                        # symbols per request
WINDOW = timedelta(days=7)         # how far back each run re-reads to spot adjustments
CHECK_DAYS = 7                     # small adjustments (dividends) are fixed this often
SPLIT_GAP, DIVIDEND_GAP = 0.02, 1e-4
FIRST_FISCAL_YEAR = 2014
FUNDAMENTAL_CONCEPTS = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                        "NetIncomeLoss")
NEW_YORK = ZoneInfo("America/New_York")

PRICES = pa.schema([("symbol", pa.string()), ("trade_date", pa.date32()),
                    ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
                    ("close", pa.float64()), ("volume", pa.int64())])
SYMBOLS = pa.schema([("symbol", pa.string()), ("name", pa.string()), ("exchange", pa.string()),
                     ("kind", pa.string())])
FUNDAMENTALS = pa.schema([("cik", pa.int64()), ("concept", pa.string()), ("year", pa.int32()),
                          ("period_end", pa.date32()), ("value", pa.float64())])


# ---------------------------------------------------------------- what is listed

def parse_symbols(text: str) -> list[dict]:
    rows = []
    for r in csv.DictReader(text.splitlines(), delimiter="|", quoting=csv.QUOTE_NONE):
        symbol, name = r["Symbol"] or "", r["Security Name"] or ""
        if r["Nasdaq Traded"] != "Y" or r["Test Issue"] != "N" or not symbol:
            continue                                   # also skips the footer line
        fund = r["ETF"] == "Y"
        if not re.fullmatch(r"[A-Z]+(\.[A-Z])?", symbol):
            continue
        if not fund and NOT_COMMON.search(name):
            continue
        rows.append({"symbol": symbol, "name": name, "kind": "fund" if fund else "stock",
                     "exchange": EXCHANGES.get(r["Listing Exchange"], r["Listing Exchange"])})
    return rows


def load_symbols(settings: Settings, http: Client | None = None) -> list[str]:
    rows = parse_symbols((http or Client()).get(SYMBOLS_URL).text)
    if not rows:
        raise RuntimeError("the symbol list came back empty")
    write_deltalake(settings.table_uri("silver", "market_symbols"),
                    pa.Table.from_pylist(rows, schema=SYMBOLS), mode="overwrite")
    return sorted(r["symbol"] for r in rows)


# ---------------------------------------------------------------- prices

def last_complete_day(now: datetime) -> date:
    """Today only once US trading is over, so half a day is never stored as a full one."""
    local = now.astimezone(NEW_YORK)
    return local.date() if local.hour >= 17 else local.date() - timedelta(days=1)


def last_days(uri: str) -> dict[str, date]:
    if not lake.exists(uri):
        return {}
    con = duckdb.connect()
    con.register("px", DeltaTable(uri).to_pyarrow_dataset())
    return dict(con.execute("select symbol, max(trade_date) from px group by 1").fetchall())


def is_readjusted(old: dict[date, float], new: dict[date, float], tolerance: float) -> bool:
    return any(abs(new[d] / old[d] - 1) > tolerance for d in old.keys() & new.keys() if old[d] > 0)


def load_prices(settings: Settings, symbols: list[str], http: Client | None = None,
                now: datetime | None = None) -> dict:
    now = now or utc_now()
    http = http or alpaca_bars.client(settings.alpaca_key_id, settings.alpaca_secret)
    uri = settings.table_uri("silver", "market_prices")
    state = State(settings.state_dir / "market.json")
    end = last_complete_day(now)
    last = last_days(uri)
    failed: list[str] = []
    why = ""
    added = 0

    checked = state.get("adjusted_through")
    checked = date.fromisoformat(checked) if checked else end
    full_check = (end - checked).days >= CHECK_DAYS
    newest = max(last.values(), default=end)
    # The weekly check reaches back past the previous one, so no dividend slips between.
    start = min(newest, checked if full_check else newest) - WINDOW
    known = [s for s in symbols if last.get(s, date.min) > start]
    reload = [s for s in symbols if last.get(s, date.min) <= start]

    stored: dict[str, dict[date, float]] = {}
    if known:
        recent = lake.read(uri, ["symbol", "trade_date", "close"], pc.field("trade_date") >= start)
        for s, d, c in zip(*(recent[n].to_pylist() for n in ("symbol", "trade_date", "close")),
                           strict=True):
            stored.setdefault(s, {})[d] = c
    tolerance = DIVIDEND_GAP if full_check else SPLIT_GAP
    fresh: list[dict] = []
    for i in range(0, len(known), BATCH):
        batch = known[i:i + BATCH]
        got: dict[str, list[dict]] = {}
        try:
            for page in alpaca_bars.fetch_bars(http, batch, start, end):
                for row in page:
                    got.setdefault(row["symbol"], []).append(row)
        except Exception as exc:
            why = alpaca_bars.reason(exc)
            log.warning("market prices %s..%s failed: %s", batch[0], batch[-1], why)
            failed += batch
            continue
        for s, rows in got.items():
            if is_readjusted(stored.get(s, {}), {r["trade_date"]: r["close"] for r in rows},
                             tolerance):
                reload.append(s)
            else:
                fresh += [r for r in rows if r["trade_date"] > last[s]]
    lake.append(uri, pa.Table.from_pylist(fresh, schema=PRICES))
    added += len(fresh)

    for i in range(0, len(reload), BATCH):
        batch = reload[i:i + BATCH]
        try:
            pages = [pa.Table.from_pylist(p, schema=PRICES) for p in
                     alpaca_bars.fetch_bars(http, batch, alpaca_bars.FIRST_DAY, end)]
        except Exception as exc:
            why = alpaca_bars.reason(exc)
            log.warning("market history %s..%s failed: %s", batch[0], batch[-1], why)
            failed += batch
            continue
        history = pa.concat_tables(pages) if pages else PRICES.empty_table()
        old = [s for s in pc.unique(history["symbol"]).to_pylist() if s in last]
        if old:
            # Two commits: if the second never lands, the next run sees the symbols as new.
            names = ", ".join(f"'{s}'" for s in old)
            DeltaTable(uri).delete(f"symbol in ({names})")
        lake.append(uri, history)
        added += history.num_rows
        log.info("market history: %d of %d symbols", min(i + BATCH, len(reload)), len(reload))

    if full_check and lake.exists(uri):
        table = DeltaTable(uri)
        table.optimize.compact(max_concurrent_tasks=1)
        table.vacuum(dry_run=False)          # keeps the default week of old versions
    if not failed and (full_check or state.get("adjusted_through") is None):
        state.set("adjusted_through", end.isoformat())
    if symbols and len(failed) == len(symbols):
        raise RuntimeError(f"no market prices could be downloaded ({why})")
    return {"symbols": len(symbols), "rows_added": added, "reloaded": len(reload),
            "failed_symbols": len(failed), "through": end.isoformat()}


# ---------------------------------------------------------------- company financials

def load_fundamentals(settings: Settings, http: Client | None = None,
                      now: datetime | None = None, refresh_days: int = 7) -> dict:
    """Revenue and net income for every filer: one request per concept and year."""
    now = now or utc_now()
    uri = settings.table_uri("silver", "market_fundamentals")
    state = State(settings.state_dir / "market.json")
    last = state.get("fundamentals")
    if last and now - datetime.fromisoformat(last) < timedelta(days=refresh_days):
        return {"skipped": f"refreshed less than {refresh_days} days ago"}
    if not settings.sec_user_agent:
        return {"skipped": "no SEC_USER_AGENT"}
    http = http or edgar.client(settings.sec_user_agent)
    rows = [{"cik": int(f["cik"]), "concept": concept, "year": year,
             "period_end": date.fromisoformat(f["end"]), "value": float(f["val"])}
            for concept in FUNDAMENTAL_CONCEPTS
            for year in range(FIRST_FISCAL_YEAR, now.year + 1)
            for f in edgar.fetch_frame(http, concept, year)]
    if not rows:
        raise RuntimeError("the SEC returned no company financials")
    write_deltalake(uri, pa.Table.from_pylist(rows, schema=FUNDAMENTALS), mode="overwrite")
    state.set("fundamentals", now.isoformat())
    return {"rows": len(rows), "companies": len({r["cik"] for r in rows})}


# ---------------------------------------------------------------- gold

SNAPSHOT_SQL = """
create or replace table gold.gold_market_snapshot as
with recent as (
    -- After huge reverse splits the vendor's adjusted price can round to zero or below.
    select symbol, trade_date, close, volume from px
    where trade_date >= (select max(trade_date) from px) - 420 and close > 0
),
daily as (
    select *, close / lag(close) over w - 1 as daily_return,
        lag(close, 21) over w as close_1m, lag(close, 63) over w as close_3m,
        lag(close, 252) over w as close_1y,
        row_number() over (partition by symbol order by trade_date desc) as recency
    from recent window w as (partition by symbol order by trade_date)
),
risk as (
    select symbol, stddev_samp(daily_return) * sqrt(252) as volatility_1y, max(close) as high_1y,
        median(close * volume) filter (where recency <= 21) as dollars_traded
    from daily where recency <= 252 group by symbol
)
select s.symbol, s.name, s.kind, s.exchange, d.trade_date as as_of, d.close,
    d.close / d.close_1m - 1 as return_1m, d.close / d.close_3m - 1 as return_3m,
    d.close / d.close_1y - 1 as return_1y,
    -- The year before the latest month: the usual momentum measure.
    d.close_1m / d.close_1y - 1 as momentum_12_1,
    case when d.close_1y is not null then r.volatility_1y end as volatility_1y,
    d.close / r.high_1y - 1 as below_1y_high, r.dollars_traded
from daily d join risk r using (symbol) join symbols s using (symbol)
where d.recency = 1 and d.trade_date >= (select max(trade_date) from px) - 7
order by r.dollars_traded desc
"""


def snapshot(settings: Settings) -> dict:
    settings.warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(settings.warehouse_path))
    try:
        # The nightly container has 2 GB in all; DuckDB spills to disk past this.
        con.execute("set memory_limit = '700MB'")
        for view, table in (("px", "market_prices"), ("symbols", "market_symbols")):
            con.register(view, DeltaTable(settings.table_uri("silver", table)
                                          ).to_pyarrow_dataset())
        con.execute("create schema if not exists gold")
        con.execute(SNAPSHOT_SQL)
        counts = dict(con.execute("select kind, count(*) from gold.gold_market_snapshot "
                                  "group by 1").fetchall())
    finally:
        con.close()
    return {"stocks": counts.get("stock", 0), "funds": counts.get("fund", 0)}


def run(settings: Settings) -> dict:
    if not (settings.alpaca_key_id and settings.alpaca_secret):
        return {"skipped": "no Alpaca keys"}
    return load_prices(settings, load_symbols(settings)) | snapshot(settings)
