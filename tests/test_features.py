"""Point-in-time feature correctness and leakage guards for the Spark job."""

from __future__ import annotations

from datetime import date

import pytest

from churn.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_snapshot_features,
    feature_schema,
)

pytestmark = pytest.mark.spark

COLUMNS = [
    "event_time",
    "event_type",
    "product_id",
    "category_id",
    "category_code",
    "brand",
    "price",
    "user_id",
    "user_session",
]


def _events(spark, rows, schema_columns=COLUMNS):
    from pyspark.sql.types import (
        DoubleType,
        LongType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    schema = StructType(
        [
            StructField("event_time", TimestampType(), True),
            StructField("event_type", StringType(), True),
            StructField("product_id", LongType(), True),
            StructField("category_id", LongType(), True),
            StructField("category_code", StringType(), True),
            StructField("brand", StringType(), True),
            StructField("price", DoubleType(), True),
            StructField("user_id", LongType(), True),
            StructField("user_session", StringType(), True),
        ]
    )
    return spark.createDataFrame(rows, schema=schema)


def test_snapshot_labels_and_filtering(spark, event_rows):
    events = _events(spark, event_rows)
    features = build_snapshot_features(events, date(2020, 1, 1), horizon_days=30)
    rows = {row["user_id"]: row for row in features.collect()}

    # Only users with a purchase in the prior 60 days are eligible.
    assert set(rows) == {1, 2, 4}

    # user 1 bought before the snapshot and not during the label window.
    assert rows[1]["label_churn"] == 1
    assert rows[1]["n_purchases_30"] == 1
    assert rows[1]["monetary_30"] == 40.0

    # user 2 repurchased inside the horizon.
    assert rows[2]["label_churn"] == 0
    assert rows[2]["n_purchases_30"] == 1
    assert rows[2]["days_since_last_purchase"] > 10

    # user 4 is older than 30 days but inside 60 days.
    assert rows[4]["label_churn"] == 1
    assert rows[4]["n_purchases_30"] == 0
    assert rows[4]["n_purchases_60"] == 1

    # A user whose first purchase happens after the snapshot is never scored.
    assert 5 not in rows


def test_feature_table_has_documented_schema(spark, event_rows):
    events = _events(spark, event_rows)
    features = build_snapshot_features(events, date(2020, 1, 1), horizon_days=30)
    columns = set(features.columns)
    assert set(NUMERIC_FEATURES) <= columns
    assert set(CATEGORICAL_FEATURES) <= columns
    assert {"snapshot_date", "user_id", "label_churn", "split"} <= columns
    schema = feature_schema(features)
    assert len(schema) == len(features.columns)
    assert all({"name", "dtype"} == set(item) for item in schema)


def test_future_events_do_not_change_features(spark, event_rows):
    """The core leakage test: rewriting the label window must not move features."""

    from datetime import datetime

    baseline = build_snapshot_features(
        _events(spark, event_rows), date(2020, 1, 1), horizon_days=30
    )
    assert baseline is not None

    # Replace every future purchase with a very different outcome; historical
    # events are untouched.  Features must be identical, labels may differ.
    mutated_rows = [row for row in event_rows if row[0] >= datetime(2020, 1, 1)]
    historical = [row for row in event_rows if row[0] < datetime(2020, 1, 1)]
    extra_future = [
        (
            datetime(2020, 1, 20, 10, 0),
            "purchase",
            999,
            10,
            "care.cosmetics",
            "brand_a",
            1234.0,
            1,
            "future-session",
        )
    ]
    mutated = build_snapshot_features(
        _events(spark, historical + mutated_rows + extra_future),
        date(2020, 1, 1),
        horizon_days=30,
    )

    feature_columns = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
    left = (
        baseline.select(["user_id", "snapshot_date", *feature_columns]).orderBy("user_id").collect()
    )
    right = (
        mutated.select(["user_id", "snapshot_date", *feature_columns]).orderBy("user_id").collect()
    )
    assert len(left) == len(right)
    for lhs, rhs in zip(left, right, strict=True):
        assert lhs["user_id"] == rhs["user_id"]
        for column in feature_columns:
            assert lhs[column] == rhs[column], f"{column} changed when future events changed"

    # The injected future purchase flips user 1 from churned to retained.
    labels = {row["user_id"]: row["label_churn"] for row in mutated.collect()}
    assert labels[1] == 0
    baseline_labels = {row["user_id"]: row["label_churn"] for row in baseline.collect()}
    assert baseline_labels[1] == 1


def test_min_purchases_threshold(spark, event_rows):
    events = _events(spark, event_rows)
    none = build_snapshot_features(
        events, date(2020, 1, 1), horizon_days=30, min_purchases_in_window=5
    )
    assert none.count() == 0
