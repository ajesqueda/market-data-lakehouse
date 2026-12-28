"""Command line entry point: run one layer or the whole pipeline without Dagster.

    market-lakehouse run                 ingest -> bronze -> silver -> gold -> ml -> backtest
    market-lakehouse ingest --only prices,macro
    market-lakehouse demo-data           synthetic landing files, no API keys needed
    market-lakehouse fair-test --out DIR rules and ML on the S&P 500 as it was (side study)
    market-lakehouse hybrid-test --prices FILE --out DIR   index core plus a stock slice
    market-lakehouse market              every US stock and fund (prices, financials, snapshot)
    market-lakehouse picks [--open-pr]   five stocks for the stock slice, from that data
    market-lakehouse picks-test --prices FILE --out DIR    that rule on the index as it was
    market-lakehouse bronze | silver [--full-refresh] | gold | ml | backtest
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import (
    backtest,
    bronze,
    demo,
    fairtest,
    gold,
    hybrid,
    ingest,
    market,
    ml,
    picks,
    picktest,
    silver,
)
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
    p_fair = sub.add_parser("fair-test", help="rules and ML without hindsight stock picks")
    p_fair.add_argument("--out", type=Path, required=True, help="its own folder, not the live one")
    p_fair.add_argument("--draws", type=int, default=500, help="random watchlists to try")
    p_hybrid = sub.add_parser("hybrid-test", help="index core plus a stock slice, vs SPY")
    p_hybrid.add_argument("--prices", type=Path, required=True,
                          help="download.pkl written by fair-test")
    p_hybrid.add_argument("--out", type=Path, required=True)
    p_hybrid.add_argument("--draws", type=int, default=1000, help="random stock picks to try")
    sub.add_parser("market", help="prices and financials for the whole US market")
    p_picks = sub.add_parser("picks", help="score the S&P 500 and choose five stocks")
    p_picks.add_argument("--open-pr", action="store_true",
                         help="propose them as the new mix.yml in the paper-portfolio repo")
    p_ptest = sub.add_parser("picks-test", help="the picking rule vs SPY and random picks")
    p_ptest.add_argument("--prices", type=Path, required=True,
                         help="download.pkl written by fair-test")
    p_ptest.add_argument("--out", type=Path, required=True)
    p_ptest.add_argument("--draws", type=int, default=200, help="random picks per month")
    p_run = sub.add_parser("run", help="the whole pipeline")
    p_run.add_argument("--demo", action="store_true", help="use synthetic data, not APIs")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings, wl = Settings.from_env(), Watchlist.load()

    if args.command == "fair-test":
        fairtest.run(settings, args.out, wl, draws=args.draws)
        print(f"fair test: {args.out / 'result.json'}")
        return 0
    if args.command == "hybrid-test":
        hybrid.run(settings, args.prices, args.out, draws=args.draws)
        print(f"hybrid test: {args.out / 'result.json'}")
        return 0
    if args.command == "picks-test":
        picktest.run(settings, args.prices, args.out, draws=args.draws)
        print(f"picks test: {args.out / 'result.json'}")
        return 0
    if args.command == "market":
        print(f"market prices: {market.run(settings)}")
        print(f"market fundamentals: {market.load_fundamentals(settings)}")
        return 0
    if args.command == "picks":
        print(f"picks: {picks.run(settings)}")
        if args.open_pr:
            print(f"proposal: {picks.open_pr(settings)}")
        return 0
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
