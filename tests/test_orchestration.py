import pytest

dagster = pytest.importorskip("dagster")


def test_definitions_load_with_schedule_and_lineage():
    from orchestration.definitions import defs

    job = defs.resolve_job_def("market_daily")
    assert job is not None
    [schedule] = defs.schedules
    assert schedule.cron_schedule == "30 18 * * 1-5"
    assert schedule.execution_timezone == "America/Chicago"
