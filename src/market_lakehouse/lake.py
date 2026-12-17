"""Delta Lake helpers: same code for a local folder and for the S3 bucket on the server.

S3 settings come from the standard AWS_* environment variables (endpoint, keys,
AWS_ALLOW_HTTP, AWS_S3_ALLOW_UNSAFE_RENAME for a single writer), so nothing here
changes between laptop and server.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc
from deltalake import DeltaTable, write_deltalake


def exists(uri: str) -> bool:
    return DeltaTable.is_deltatable(uri)


def read(uri: str, columns: list[str] | None = None, filter=None) -> pa.Table:
    if not exists(uri):
        return pa.table({})
    return DeltaTable(uri).to_pyarrow_dataset().to_table(columns=columns, filter=filter)


def append(uri: str, data: pa.Table, partition_by: list[str] | None = None) -> None:
    if data.num_rows:
        write_deltalake(uri, data, mode="append", partition_by=partition_by)


def upsert(
    uri: str, data: pa.Table, keys: list[str], update_when: str | None = None,
    partition_by: list[str] | None = None,
) -> dict:
    """MERGE on `keys`: insert new rows, update matched rows when `update_when` holds.

    Running it twice with the same data changes nothing, which is what makes every
    layer safe to re-run.
    """
    if not exists(uri):
        # Create the table even when there is nothing to write yet, so a source with no
        # key (or a quiet day) still leaves a readable, empty table for dbt.
        write_deltalake(uri, data, mode="append", partition_by=partition_by)
        return {"num_target_rows_inserted": data.num_rows, "num_target_rows_updated": 0}
    if not data.num_rows:
        return {"num_target_rows_inserted": 0, "num_target_rows_updated": 0}
    predicate = " AND ".join(f"t.{k} = s.{k}" for k in keys)
    return (
        DeltaTable(uri)
        .merge(source=data, predicate=predicate, source_alias="s", target_alias="t")
        .when_matched_update_all(predicate=update_when)
        .when_not_matched_insert_all()
        .execute()
    )


def max_value(uri: str, column: str):
    table = read(uri, columns=[column])
    if not table.num_rows:
        return None
    return pc.max(table[column]).as_py()
