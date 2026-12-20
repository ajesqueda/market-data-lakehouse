"""Command line entry point: run one layer or the whole pipeline without Dagster.

    market-lakehouse run                 ingest -> bronze -> silver -> gold -> ml -> backtest
    market-lakehouse ingest --only prices,macro
    market-lakehouse demo-data           synthetic landing files, no API keys needed
    market-lakehouse bronze | silver [--full-refresh] | gold | ml | backtest
"""

from __future__ import annotations

import argparse
import logging
import sys

from . import backtest, bronze, demo, gold, ingest, ml, silver
from .config import Settings, Watchlist


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="market-lakehouse")
    sub = parser.add_subparsers(dest="command", required=True)
    p_ingest = sub.add_parser("ingest", help="pull APIs into the landing zone")
    p_ingest.add_argument("--only", default=",".join(ingest.SOURCES))
    p_demo = sub.add_parser("demo-data", help="write synthetic landing files")
    p_demo.add_argument("--days", type=int, default=400)
    sub.add_parser("bronze", help="landing -> bronze")
    p_silver = sub.add_parser("silver", help="bronze -> silver")
    p_silver.add_argument("--full-refresh", action="store_true")
    sub.add_parser("gold", help="dbt build: silver -> gold")
    sub.add_parser("ml", help="walk-forward ML scores (beat the benchmark?)")
    sub.add_parser("backtest", help="replay the signals vs the benchmark")
    p_run = sub.add_parser("run", help="the whole pipeline")
    p_run.add_argument("--demo", action="store_true", help="use synthetic data, not APIs")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings, wl = Settings.from_env(), Watchlist.load()

    if args.command in ("ingest", "run") and not getattr(args, "demo", False):
        only = tuple(s.strip() for s in getattr(args, "only", ",".join(ingest.SOURCES)).split(","))
        result = ingest.ingest(settings, wl, only)
        print(f"landing: {result.written} files, {len(result.failed)} failed, "
              f"{len(result.skipped)} skipped")
        if result.failed and not result.written:
            return 1
    if args.command == "demo-data" or getattr(args, "demo", False):
        print(f"demo: {demo.write_demo(settings, wl, getattr(args, 'days', 400))} landing files")
    if args.command in ("bronze", "run"):
        print(f"bronze: {bronze.load_bronze(settings)} new rows")
    if args.command in ("silver", "run"):
        print(f"silver: {silver.load_silver(settings, getattr(args, 'full_refresh', False))}")
    if args.command in ("gold", "run"):
        gold.run_dbt(settings)
    if args.command in ("ml", "run"):
        print(f"ml: {ml.run(settings)}")
    if args.command in ("backtest", "run"):
        print(f"backtest: {backtest.run(settings)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
