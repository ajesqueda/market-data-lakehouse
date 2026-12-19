"""Dagster: the same four layers as assets, on a weekday evening schedule.

    dagster dev -m orchestration.definitions      (laptop)
    docker compose up -d                          (server; UI on port 3000)

Each asset calls the plain Python function the CLI uses, so Dagster adds scheduling,
retries, history and a lineage graph without owning any pipeline logic.
"""

# No `from __future__ import annotations` here: Dagster inspects the real type of
# the `context` parameter.
from dagster import (
    AssetExecutionContext,
    Definitions,
    MaterializeResult,
    RetryPolicy,
    ScheduleDefinition,
    asset,
    define_asset_job,
)

from market_lakehouse import backtest, bronze, gold, ingest, ml, publish, silver
from market_lakehouse.config import Settings, Watchlist
from market_lakehouse.state import State

RETRY = RetryPolicy(max_retries=2, delay=60)


def _landing(context: AssetExecutionContext, result: ingest.IngestResult) -> MaterializeResult:
    for key, error in result.failed.items():
        context.log.warning(f"{key}: {error}")
    if result.failed and not result.written:
        raise RuntimeError(f"every request failed: {sorted(result.failed)}")
    return MaterializeResult(metadata={
        "files_written": result.written,
        "failed": len(result.failed),
        "skipped": "; ".join(result.skipped) or "none",
    })


def _ctx():
    settings = Settings.from_env()
    return settings, Watchlist.load(), State(settings.state_dir / "ingest.json")


@asset(group_name="landing", retry_policy=RETRY,
       description="Tiingo daily prices (Alpha Vantage as backup) -> landing JSON")
def landing_prices(context: AssetExecutionContext) -> MaterializeResult:
    return _landing(context, ingest.ingest_prices(*_ctx()))


@asset(group_name="landing", retry_policy=RETRY,
       description="FRED macro series and Treasury yields -> landing JSON")
def landing_macro(context: AssetExecutionContext) -> MaterializeResult:
    return _landing(context, ingest.ingest_macro(*_ctx()))


@asset(group_name="landing", retry_policy=RETRY,
       description="SEC EDGAR 10-K facts, refreshed weekly -> landing JSON")
def landing_fundamentals(context: AssetExecutionContext) -> MaterializeResult:
    return _landing(context, ingest.ingest_fundamentals(*_ctx()))


@asset(group_name="landing", retry_policy=RETRY,
       description="Fed, SEC, BLS and BEA press-release feeds -> landing XML")
def landing_news(context: AssetExecutionContext) -> MaterializeResult:
    settings, wl, _ = _ctx()
    return _landing(context, ingest.ingest_news(settings, wl))


@asset(group_name="bronze",
       deps=[landing_prices, landing_macro, landing_fundamentals, landing_news],
       description="Delta table bronze/raw_events: one row per landing file, raw payload")
def bronze_raw_events() -> MaterializeResult:
    return MaterializeResult(metadata={"new_rows": bronze.load_bronze(Settings.from_env())})


@asset(group_name="silver", deps=[bronze_raw_events],
       description="Typed, de-duplicated Delta tables, upserted with MERGE")
def silver_tables() -> MaterializeResult:
    counts = silver.load_silver(Settings.from_env())
    return MaterializeResult(metadata={f"{k}_changed": v for k, v in counts.items()})


@asset(group_name="gold", deps=[silver_tables],
       description="dbt build: gold tables in DuckDB, with data tests")
def gold_dbt_build() -> None:
    gold.run_dbt(Settings.from_env())


@asset(group_name="gold", deps=[gold_dbt_build],
       description="Walk-forward ML: yearly retrain, out-of-sample odds of beating SPY")
def ml_walk_forward() -> MaterializeResult:
    return MaterializeResult(metadata=ml.run(Settings.from_env()))


@asset(group_name="gold", deps=[ml_walk_forward],
       description="Replay the Buy/Hold/Trim signals monthly vs SPY -> gold backtest tables")
def signals_backtest() -> MaterializeResult:
    return MaterializeResult(metadata=backtest.run(Settings.from_env()))


@asset(group_name="publish", deps=[signals_backtest], retry_policy=RETRY,
       description="Gold tables as Parquet -> Databricks Unity Catalog volume")
def databricks_gold() -> MaterializeResult:
    return MaterializeResult(metadata=publish.publish_gold(Settings.from_env()))


daily_job = define_asset_job("market_daily", selection="*")

defs = Definitions(
    assets=[landing_prices, landing_macro, landing_fundamentals, landing_news,
            bronze_raw_events, silver_tables, gold_dbt_build, ml_walk_forward, signals_backtest,
            databricks_gold],
    jobs=[daily_job],
    schedules=[ScheduleDefinition(
        job=daily_job,
        # Weekdays at 6:30 PM Central, after the close and the vendors' end-of-day update.
        cron_schedule="30 18 * * 1-5",
        execution_timezone="America/Chicago",
    )],
)
