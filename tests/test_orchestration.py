import pytest

dagster = pytest.importorskip("dagster")


def test_definitions_load_with_schedule_and_lineage():
    from orchestration.definitions import defs

    job = defs.resolve_job_def("market_daily")
    assert job is not None
    daily, weekly, market = defs.schedules
    assert daily.cron_schedule == "30 18 * * 1-5"
    assert daily.execution_timezone == "America/Chicago"
    assert weekly.cron_schedule == "0 18 * * 0"
    assert market.cron_schedule == "30 19 * * 1-5"
    # The daily job never proposes or trades.
    daily_assets = {k.to_user_string() for k in job.asset_layer.executable_asset_keys}
    assert "paper_snapshot" in daily_assets
    assert not {"paper_proposal", "paper_apply", "market_prices", "stock_picks"} & daily_assets


def test_market_steps_share_a_state_file_so_they_never_overlap():
    from orchestration.definitions import market_fundamentals, market_prices

    assert market_prices.key in market_fundamentals.dependency_keys
