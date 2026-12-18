from __future__ import annotations

from dataclasses import replace

import duckdb
import pyarrow.parquet as pq

from market_lakehouse import publish


class RecordingSession:
    def __init__(self, status: int = 200):
        self.status = status
        self.puts: list[dict] = []

    def put(self, url, params=None, data=None, timeout=None, headers=None):
        self.puts.append({"url": url, "params": params, "headers": headers,
                          "body": data.read()})

        class R:
            status_code = self.status
            text = '{"error_code":"PERMISSION_DENIED"}'

        return R()


def _warehouse(settings):
    con = duckdb.connect(str(settings.warehouse_path))
    con.execute("create table gold_ticker_snapshot as select 'SPY' ticker, 1.5 ret")
    con.execute("create table gold_macro_monthly as select 'CPI' series, 3.0 yoy")
    con.execute("create table stg_prices as select 1 x")  # not gold: stays home
    con.close()


def test_skipped_without_credentials(settings):
    assert publish.publish_gold(settings)["uploaded"] == 0


def test_uploads_every_gold_table_as_parquet(settings, tmp_path):
    _warehouse(settings)
    s = replace(settings, databricks_host="https://dbc-x.cloud.databricks.com/",
                databricks_token="dapi-secret")
    http = RecordingSession()
    result = publish.publish_gold(s, session=http)
    assert result["uploaded"] == 2
    urls = sorted(p["url"] for p in http.puts)
    assert urls == [
        "https://dbc-x.cloud.databricks.com/api/2.0/fs/files"
        "/Volumes/workspace/markets/from_airlab/gold/gold_macro_monthly.parquet",
        "https://dbc-x.cloud.databricks.com/api/2.0/fs/files"
        "/Volumes/workspace/markets/from_airlab/gold/gold_ticker_snapshot.parquet",
    ]
    put = http.puts[0]
    assert put["params"] == {"overwrite": "true"}
    assert put["headers"]["Authorization"] == "Bearer dapi-secret"
    out = tmp_path / "check.parquet"
    out.write_bytes(next(p["body"] for p in http.puts if "snapshot" in p["url"]))
    assert pq.read_table(out).to_pylist() == [{"ticker": "SPY", "ret": 1.5}]


def test_error_does_not_leak_the_token(settings):
    _warehouse(settings)
    s = replace(settings, databricks_host="https://h", databricks_token="dapi-secret")
    try:
        publish.publish_gold(s, session=RecordingSession(status=403))
    except RuntimeError as err:
        assert "403" in str(err) and "dapi-secret" not in str(err)
    else:
        raise AssertionError("expected RuntimeError")
