"""Silver: typed, de-duplicated tables parsed from bronze, upserted with Delta MERGE.

- prices_daily      one row per (ticker, trade_date); Tiingo beats Alpha Vantage
- macro_observations one row per (series_id, obs_date); a later fetch wins (revisions)
- fundamentals      one row per (ticker, concept, unit, period_end) from 10-K filings
- news_headlines    one row per headline_id

Silver reads only bronze rows newer than its watermark. The watermark is a speed-up;
correctness comes from MERGE, so re-processing old bronze rows is harmless.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import pyarrow as pa
import pyarrow.compute as pc

from . import bronze, lake
from .config import Settings
from .sources import alphavantage, edgar, fred, news, tiingo
from .state import State

log = logging.getLogger(__name__)
TS = pa.timestamp("us", tz="UTC")


@dataclass(frozen=True)
class SilverTable:
    name: str
    sources: dict[str, Callable]
    schema: pa.Schema
    keys: list[str]
    # Which of two rows for the same key to keep: higher sort tuple wins.
    rank: Callable[[dict], tuple]
    # When MERGE may overwrite an existing row (SQL over target t and source s).
    update_when: str


PRICES = SilverTable(
    name="prices_daily",
    sources={tiingo.SOURCE: tiingo.parse, alphavantage.SOURCE: alphavantage.parse},
    schema=pa.schema([
        ("ticker", pa.string()), ("trade_date", pa.date32()),
        ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
        ("close", pa.float64()), ("adj_close", pa.float64()), ("volume", pa.int64()),
        ("dividend", pa.float64()), ("split_factor", pa.float64()),
        ("source", pa.string()), ("source_rank", pa.int32()), ("fetched_at", TS),
    ]),
    keys=["ticker", "trade_date"],
    rank=lambda r: (-r["source_rank"], r["fetched_at"]),
    update_when=("s.source_rank < t.source_rank OR "
                 "(s.source_rank = t.source_rank AND s.fetched_at > t.fetched_at)"),
)
MACRO = SilverTable(
    name="macro_observations",
    sources={fred.SOURCE: fred.parse},
    schema=pa.schema([
        ("series_id", pa.string()), ("obs_date", pa.date32()), ("value", pa.float64()),
        ("fetched_at", TS),
    ]),
    keys=["series_id", "obs_date"],
    rank=lambda r: (r["fetched_at"],),
    update_when="s.fetched_at > t.fetched_at",
)
FUNDAMENTALS = SilverTable(
    name="fundamentals",
    sources={edgar.SOURCE: edgar.parse},
    schema=pa.schema([
        ("ticker", pa.string()), ("cik", pa.int64()), ("concept", pa.string()),
        ("unit", pa.string()), ("period_start", pa.date32()), ("period_end", pa.date32()),
        ("value", pa.float64()), ("form", pa.string()), ("filed", pa.date32()),
        ("accession", pa.string()), ("fetched_at", TS),
    ]),
    keys=["ticker", "concept", "unit", "period_end"],
    rank=lambda r: (r["filed"], r["fetched_at"]),
    update_when="s.filed > t.filed OR (s.filed = t.filed AND s.fetched_at > t.fetched_at)",
)
NEWS = SilverTable(
    name="news_headlines",
    sources={news.SOURCE: news.parse},
    schema=pa.schema([
        ("headline_id", pa.string()), ("feed", pa.string()), ("title", pa.string()),
        ("link", pa.string()), ("published_at", TS), ("summary", pa.string()),
        ("fetched_at", TS),
    ]),
    keys=["headline_id"],
    rank=lambda r: (r["fetched_at"],),
    update_when="s.fetched_at > t.fetched_at",
)
TABLES = [PRICES, MACRO, FUNDAMENTALS, NEWS]


def dedupe(rows: list[dict], table: SilverTable) -> list[dict]:
    """Keep one row per key (MERGE rejects a batch with duplicate keys)."""
    best: dict[tuple, dict] = {}
    for row in rows:
        key = tuple(row[k] for k in table.keys)
        if key not in best or table.rank(row) > table.rank(best[key]):
            best[key] = row
    return list(best.values())


def parse_bronze_rows(bronze_rows: list[dict], table: SilverTable) -> list[dict]:
    rows: list[dict] = []
    for b in bronze_rows:
        parser = table.sources.get(b["source"])
        if parser is None:
            continue
        try:
            rows.extend(parser(json.loads(b["payload"]), b["entity"], b["fetched_at"]))
        except Exception:
            # One malformed file shouldn't block the rest; it stays in bronze for a fix.
            log.exception("silver %s: could not parse %s", table.name, b["landing_file"])
    return dedupe(rows, table)


def load_silver(settings: Settings, full_refresh: bool = False) -> dict[str, int]:
    state = State(settings.state_dir / "silver.json")
    bronze_uri = settings.table_uri("bronze", bronze.TABLE)
    watermark = None if full_refresh else state.get("watermark")
    flt = None
    if watermark:
        flt = pc.field("ingested_at") > pa.scalar(datetime.fromisoformat(watermark), TS)
    batch = lake.read(bronze_uri, filter=flt)
    counts: dict[str, int] = {}
    if not batch.num_rows:
        log.info("silver: nothing new in bronze")
        return {t.name: 0 for t in TABLES}
    bronze_rows = batch.to_pylist()
    for table in TABLES:
        rows = parse_bronze_rows(bronze_rows, table)
        data = pa.Table.from_pylist(rows, schema=table.schema)
        metrics = lake.upsert(settings.table_uri("silver", table.name), data, table.keys,
                              table.update_when)
        counts[table.name] = (metrics.get("num_target_rows_inserted", 0)
                              + metrics.get("num_target_rows_updated", 0))
        log.info("silver %s: %d parsed, %s", table.name, len(rows), counts[table.name])
    state.set("watermark", max(r["ingested_at"] for r in bronze_rows).isoformat())
    return counts
