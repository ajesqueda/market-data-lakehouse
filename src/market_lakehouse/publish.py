"""Publish: copy the gold tables to a Databricks Unity Catalog volume as Parquet.

Each run overwrites `<volume>/gold/<table>.parquet`, so Databricks always sees the latest
build. Only market data leaves the server: tickers, prices, features, macro and filings.
The step is skipped while DATABRICKS_HOST or DATABRICKS_TOKEN is empty.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from urllib.parse import quote

import duckdb
import requests

from .config import Settings

log = logging.getLogger(__name__)


def gold_tables(warehouse: Path) -> list[tuple[str, str]]:
    """(schema, table) for every gold_* table; dbt writes them to the `gold` schema."""
    con = duckdb.connect(str(warehouse), read_only=True)
    try:
        rows = con.execute(
            "select table_schema, table_name from information_schema.tables "
            "where table_name like 'gold\\_%' escape '\\' order by table_name"
        ).fetchall()
    finally:
        con.close()
    return [(r[0], r[1]) for r in rows]


def export_parquet(warehouse: Path, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    con = duckdb.connect(str(warehouse), read_only=True)
    try:
        for schema, table in gold_tables(warehouse):
            path = out_dir / f"{table}.parquet"
            con.execute(f'copy (select * from "{schema}"."{table}") to \'{path}\' (format parquet)')
            files[table] = path
    finally:
        con.close()
    return files


def upload(path: Path, dest: str, host: str, token: str,
           session: requests.Session | None = None, timeout: float = 120.0) -> None:
    """PUT one file to the Databricks Files API (dest starts with /Volumes/...)."""
    http = session or requests.Session()
    url = f"{host.rstrip('/')}/api/2.0/fs/files{quote(dest)}"
    with path.open("rb") as body:
        resp = http.put(url, params={"overwrite": "true"}, data=body, timeout=timeout,
                        headers={"Authorization": f"Bearer {token}",
                                 "Content-Type": "application/octet-stream"})
    if resp.status_code >= 400:
        # Never echo the request (it carries the token); the body is Databricks' error.
        raise RuntimeError(f"upload {dest} failed: HTTP {resp.status_code} {resp.text[:300]}")


def publish_gold(settings: Settings, session: requests.Session | None = None) -> dict:
    if not (settings.databricks_host and settings.databricks_token):
        return {"uploaded": 0, "skipped": "no DATABRICKS_HOST/DATABRICKS_TOKEN"}
    volume = settings.databricks_volume.rstrip("/")
    with tempfile.TemporaryDirectory() as tmp:
        files = export_parquet(settings.warehouse_path, Path(tmp))
        for table, path in files.items():
            dest = f"{volume}/gold/{table}.parquet"
            upload(path, dest, settings.databricks_host, settings.databricks_token, session)
            log.info("uploaded %s", dest)
    return {"uploaded": len(files), "tables": ", ".join(files) or "none", "skipped": "none"}
