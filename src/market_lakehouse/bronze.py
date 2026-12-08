"""Bronze: every landing file becomes one row, payload kept as raw JSON text.

Bronze never parses the payload, so a vendor renaming a field can't break ingestion;
only silver's parser needs a change, and silver can then be rebuilt from bronze.
"""

from __future__ import annotations

import json
import logging

import pyarrow as pa

from . import lake
from .config import Settings
from .landing import LandingFile, list_landing, utc_now

log = logging.getLogger(__name__)
TABLE = "raw_events"
SCHEMA = pa.schema([
    ("landing_file", pa.string()),
    ("source", pa.string()),
    ("entity", pa.string()),
    ("fetched_at", pa.timestamp("us", tz="UTC")),
    ("ingested_at", pa.timestamp("us", tz="UTC")),
    ("request", pa.string()),
    ("payload", pa.string()),
])


def load_bronze(settings: Settings) -> int:
    """Append landing files bronze hasn't seen yet. Returns the number of new rows."""
    uri = settings.table_uri("bronze", TABLE)
    seen = set(lake.read(uri, columns=["landing_file"]).column("landing_file").to_pylist()
               ) if lake.exists(uri) else set()
    now = utc_now()
    rows = []
    for path in list_landing(settings.landing_dir):
        rel = path.relative_to(settings.landing_dir).as_posix()
        if rel in seen:
            continue
        lf = LandingFile.read(path)
        rows.append({
            "landing_file": rel,
            "source": lf.source,
            "entity": lf.entity,
            "fetched_at": lf.fetched_at,
            "ingested_at": now,
            "request": json.dumps(lf.request, sort_keys=True),
            "payload": json.dumps(lf.payload, separators=(",", ":")),
        })
    lake.append(uri, pa.Table.from_pylist(rows, schema=SCHEMA), partition_by=["source"])
    log.info("bronze: %d new landing files", len(rows))
    return len(rows)
