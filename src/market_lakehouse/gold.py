"""Gold: dbt-duckdb models over the silver Delta tables, written to a DuckDB file.

dbt's delta plugin reads silver through the `deltalake` package, so DuckDB needs no
extension download and the same project works on a laptop, in CI and on the server.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

from .config import ROOT, Settings

log = logging.getLogger(__name__)
DBT_DIR = ROOT / "dbt"


def dbt_env(settings: Settings) -> dict[str, str]:
    env = dict(os.environ)
    env["LAKE_URI"] = settings.lake_uri
    env["WAREHOUSE_PATH"] = str(Path(settings.warehouse_path).resolve())
    env.setdefault("DBT_SEND_ANONYMOUS_USAGE_STATS", "false")
    return env


def run_dbt(settings: Settings, command: str = "build", extra: list[str] | None = None) -> None:
    settings.warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    dbt = Path(sys.executable).with_name("dbt")
    cmd = [str(dbt) if dbt.exists() else "dbt", command,
           "--project-dir", str(DBT_DIR), "--profiles-dir", str(DBT_DIR), *(extra or [])]
    log.info("running %s", " ".join(cmd))
    subprocess.run(cmd, check=True, env=dbt_env(settings), cwd=DBT_DIR)
