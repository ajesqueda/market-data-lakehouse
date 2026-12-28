"""Dagster: the same four layers as assets, on a weekday evening schedule.

    dagster dev -m orchestration.definitions      (laptop)
    docker compose up -d                          (server; UI on port 3000)

Each asset calls the plain Python function the CLI uses, so Dagster adds scheduling,
retries, history and a lineage graph without owning any pipeline logic.
"""

# No `from __future__ import annotations` here: Dagster inspects the real type of
# the `context` parameter.
from datetime import datetime, time

from dagster import (
    AssetExecutionContext,
    AssetSelection,
    DefaultScheduleStatus,
    DefaultSensorStatus,
    Definitions,
    MaterializeResult,
    RetryPolicy,
    RunRequest,
    ScheduleDefinition,
    SensorEvaluationContext,
    SkipReason,
    asset,
    define_asset_job,
    sensor,
)

from market_lakehouse import (
    backtest,
    bronze,
    gold,
    ingest,
    market,
    ml,
    paper,
    picks,
    publish,
    silver,
)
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


@asset(group_name="paper", deps=[signals_backtest],
       description="Alpaca PAPER account value and positions -> gold tables")
def paper_snapshot() -> MaterializeResult:
    return MaterializeResult(metadata=paper.snapshot(Settings.from_env()))


@asset(group_name="paper", deps=[signals_backtest],
       description="Weekly proposal: a pull request in the private paper-portfolio repo")
def paper_proposal() -> MaterializeResult:
    return MaterializeResult(metadata=paper.propose(Settings.from_env()))


@asset(group_name="paper",
       description="Send merged proposals to Alpaca PAPER after the guardrail checks")
def paper_apply() -> MaterializeResult:
    return MaterializeResult(metadata=paper.apply(Settings.from_env()))


@asset(group_name="publish", deps=[signals_backtest, paper_snapshot], retry_policy=RETRY,
       description="Gold tables as Parquet -> Databricks Unity Catalog volume")
def databricks_gold() -> MaterializeResult:
    return MaterializeResult(metadata=publish.publish_gold(Settings.from_env()))


@asset(group_name="market", retry_policy=RETRY,
       description="Every US stock and fund: Alpaca daily bars -> Delta, latest day -> gold")
def market_prices() -> MaterializeResult:
    return MaterializeResult(metadata=market.run(Settings.from_env()))


# After prices, not beside them: both save to state/market.json, and memory is tight.
@asset(group_name="market", deps=[market_prices], retry_policy=RETRY,
       description="Yearly revenue and net income of every SEC filer, refreshed weekly")
def market_fundamentals() -> MaterializeResult:
    return MaterializeResult(metadata=market.load_fundamentals(Settings.from_env()))


@asset(group_name="market", deps=[market_prices, market_fundamentals],
       description="Score the S&P 500 and mark five stocks. Proposes and trades nothing")
def stock_picks() -> MaterializeResult:
    return MaterializeResult(metadata=picks.run(Settings.from_env()))


# The daily job never proposes or trades; those two run on their own triggers.
daily_job = define_asset_job(
    "market_daily",
    selection=AssetSelection.all() - AssetSelection.assets(
        paper_proposal, paper_apply, market_prices, market_fundamentals, stock_picks))
# On its own, so a slow or failed market download never holds up the daily run.
market_job = define_asset_job("market_wide", selection=AssetSelection.assets(
    market_prices, market_fundamentals, stock_picks))
proposal_job = define_asset_job("paper_weekly_proposal",
                                selection=AssetSelection.assets(paper_proposal))
apply_job = define_asset_job("paper_apply_merged", selection=AssetSelection.assets(paper_apply))


@sensor(job=apply_job, minimum_interval_seconds=600,
        default_status=DefaultSensorStatus.RUNNING)
def merged_proposals(context: SensorEvaluationContext):
    """Every 10 minutes: has a proposal been merged that isn't applied yet?

    One whose buys wait for its sells is tried again every 30 minutes, in market hours."""
    settings = Settings.from_env()
    if not settings.paper_github_token:
        return SkipReason("no PAPER_GITHUB_TOKEN")
    from market_lakehouse.github_repo import Repo

    repo = Repo(paper.PaperConfig.load().repo, settings.paper_github_token)
    now = datetime.now(paper.TZ)
    for pid, _, record in paper.pending(repo, repo.default_branch(), per_page=10):
        if not record:
            return RunRequest(run_key=f"apply-proposal/{pid}")
        if now.weekday() < 5 and time(8, 35) <= now.time() <= time(15, 0):
            return RunRequest(run_key=f"apply-proposal/{pid}-{now:%Y%m%d%H}-{now.minute // 30}")
    return SkipReason("no newly merged proposal")


defs = Definitions(
    assets=[landing_prices, landing_macro, landing_fundamentals, landing_news,
            bronze_raw_events, silver_tables, gold_dbt_build, ml_walk_forward, signals_backtest,
            paper_snapshot, paper_proposal, paper_apply, databricks_gold, market_prices,
            market_fundamentals, stock_picks],
    jobs=[daily_job, proposal_job, apply_job, market_job],
    sensors=[merged_proposals],
    schedules=[ScheduleDefinition(
        job=daily_job,
        # Weekdays at 6:30 PM Central, after the close and the vendors' end-of-day update.
        cron_schedule="30 18 * * 1-5",
        execution_timezone="America/Chicago",
    ), ScheduleDefinition(
        job=proposal_job,
        # Sundays 6 PM Central: Friday's signals, reviewed before Monday's open.
        cron_schedule="0 18 * * 0",
        execution_timezone="America/Chicago",
        default_status=DefaultScheduleStatus.RUNNING,
    ), ScheduleDefinition(
        job=market_job,
        # After the daily run; the first one downloads ten years and takes about an hour.
        cron_schedule="30 19 * * 1-5",
        execution_timezone="America/Chicago",
        default_status=DefaultScheduleStatus.RUNNING,
    )],
)
