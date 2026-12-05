"""Additional feature/build and explainability coverage on tiny Spark data."""

from __future__ import annotations

from datetime import date

import pytest
from pyspark.sql import functions as F

from churn.features import build_feature_table, load_events

pytestmark = pytest.mark.spark

SCHEMA = (
    "event_time timestamp, event_type string, product_id long, category_id long, "
    "category_code string, brand string, price double, user_id long, user_session string"
)


def test_build_feature_table_assigns_temporal_splits(spark, event_rows):
    events = spark.createDataFrame(event_rows, schema=SCHEMA)
    table = build_feature_table(
        events,
        [date(2019, 12, 15), date(2020, 1, 1)],
        horizon_days=30,
        valid_snapshots=[date(2020, 1, 1)],
    )
    rows = table.collect()
    assert rows
    splits = {(row["snapshot_date"], row["split"]) for row in rows}
    assert (date(2019, 12, 15), "train") in splits
    assert (date(2020, 1, 1), "valid") in splits
    assert table.count() == len(rows)


def test_build_feature_table_requires_a_snapshot(spark, event_rows):
    events = spark.createDataFrame(event_rows, schema=SCHEMA)
    with pytest.raises(ValueError, match="No snapshots"):
        build_feature_table(events, [])


def test_load_events_adds_derived_columns(spark, event_rows, tmp_path):
    events = spark.createDataFrame(event_rows, schema=SCHEMA)
    events.write.mode("overwrite").parquet(str(tmp_path / "events"))
    loaded = load_events(spark, str(tmp_path / "events"))
    assert "event_date" in loaded.columns
    assert loaded.filter(F.col("event_type") != F.lower(F.col("event_type"))).count() == 0
    assert loaded.count() == len(event_rows)
