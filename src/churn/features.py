"""Point-in-time feature engineering for churn.

All history filters use ``event_time < snapshot_cutoff`` and the label uses
``snapshot_cutoff <= event_time < snapshot_cutoff + horizon``.  The two windows
never overlap, which is the core leakage guard tested in ``tests/test_leakage.py``.

The module is intentionally Spark-native: no ``collect()`` is used for feature
values, and every aggregation happens inside the cluster (local mode in Docker).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import date, datetime, time, timedelta

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

LOGGER = logging.getLogger(__name__)

NUMERIC_FEATURES: tuple[str, ...] = (
    "n_events_7",
    "n_events_14",
    "n_events_30",
    "n_events_60",
    "n_views_7",
    "n_views_30",
    "n_views_60",
    "n_carts_7",
    "n_carts_30",
    "n_carts_60",
    "n_purchases_7",
    "n_purchases_30",
    "n_purchases_60",
    "n_removes_30",
    "monetary_7",
    "monetary_30",
    "monetary_60",
    "avg_purchase_value_30",
    "max_purchase_value_60",
    "n_sessions_7",
    "n_sessions_30",
    "n_sessions_60",
    "avg_events_per_session_30",
    "max_events_per_session_60",
    "avg_session_duration_min_30",
    "max_session_duration_min_60",
    "unique_products_30",
    "unique_products_60",
    "unique_categories_30",
    "unique_brands_60",
    "n_active_days_7",
    "n_active_days_30",
    "n_active_days_60",
    "n_purchase_days_30",
    "n_purchase_days_60",
    "days_since_last_event",
    "days_since_last_purchase",
    "days_since_first_event",
    "days_since_first_purchase",
    "avg_daily_events_7",
    "avg_daily_events_30",
    "events_trend_7_30",
    "purchases_trend_7_30",
    "cart_view_ratio_30",
    "purchase_cart_ratio_30",
    "purchase_share_30",
    "weekend_event_share_30",
    "monetary_per_active_day_30",
    "avg_price_30",
    "max_price_30",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("preferred_category", "preferred_brand")
FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
KEY_COLUMNS: tuple[str, ...] = ("snapshot_date", "user_id")


def get_spark(
    app_name: str = "churn-platform",
    *,
    driver_memory: str = "4g",
    shuffle_partitions: int = 8,
) -> SparkSession:
    """Create (or reuse) a local Spark session suitable for Docker and Databricks CE."""

    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.sql.files.maxPartitionBytes", "64m")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_events(spark: SparkSession, events_dir: str) -> DataFrame:
    """Load the ingested Parquet event table and add derived date columns."""

    events = spark.read.parquet(events_dir)
    return (
        events.withColumn("event_time", F.to_timestamp("event_time"))
        .withColumn("event_date", F.to_date("event_time"))
        .withColumn("event_type", F.lower(F.trim("event_type")))
    )


def _midnight(value: date) -> datetime:
    return datetime.combine(value, time.min)


def _ts(value: date) -> F.Column:
    return F.lit(_midnight(value)).cast("timestamp")


def _days_ago(value: date, days: int) -> F.Column:
    return F.lit(_midnight(value) - timedelta(days=days)).cast("timestamp")


def _in_window(days: int, cutoff: date) -> F.Column:
    return (F.col("event_time") >= _days_ago(cutoff, days)) & (F.col("event_time") < _ts(cutoff))


def _count(cutoff: date, days: int, *, event_type: str | None = None, alias: str) -> F.Column:
    condition = _in_window(days, cutoff)
    if event_type is not None:
        condition = condition & (F.col("event_type") == event_type)
    return F.sum(F.when(condition, F.lit(1)).otherwise(F.lit(0))).cast("int").alias(alias)


def _sum_price(cutoff: date, days: int, *, alias: str) -> F.Column:
    condition = _in_window(days, cutoff) & (F.col("event_type") == "purchase")
    return (
        F.sum(F.when(condition, F.coalesce(F.col("price"), F.lit(0.0))).otherwise(F.lit(0.0)))
        .cast("double")
        .alias(alias)
    )


def _distinct_days(cutoff: date, days: int, *, purchases_only: bool, alias: str) -> F.Column:
    condition = _in_window(days, cutoff)
    if purchases_only:
        condition = condition & (F.col("event_type") == "purchase")
    return F.countDistinct(F.when(condition, F.col("event_date"))).cast("int").alias(alias)


def _distinct(col: str, cutoff: date, days: int, *, alias: str) -> F.Column:
    condition = _in_window(days, cutoff)
    # Approximate cardinality keeps the shuffle bounded on the ~20M-row table.
    return F.approx_count_distinct(F.when(condition, F.col(col)), 0.02).cast("int").alias(alias)


def _ensure_columns(events: DataFrame) -> DataFrame:
    """Derive the helper columns the aggregations rely on."""

    return (
        events.withColumn("event_time", F.to_timestamp("event_time"))
        .withColumn("event_date", F.to_date("event_time"))
        .withColumn("event_type", F.lower(F.trim("event_type")))
    )


def user_lifetime(events: DataFrame) -> DataFrame:
    """Per-user first event and first purchase over the whole dataset.

    This is computed **once** and reused for every snapshot. It is leakage-free
    for eligible users: eligibility requires a purchase before the snapshot, so
    the earliest event and purchase necessarily precede that snapshot. Later
    events can only raise a ``min``, never lower it.

    Computing this over all events avoids re-shuffling the full history for each
    snapshot, which previously exhausted the Spark driver heap.
    """

    events = _ensure_columns(events)
    return events.groupBy("user_id").agg(
        F.min("event_time").alias("first_event_time"),
        F.min(F.when(F.col("event_type") == "purchase", F.col("event_time"))).alias(
            "first_purchase_time"
        ),
    )


def _session_features(history: DataFrame, cutoff: date) -> DataFrame:
    sessions = (
        history.filter(F.col("user_session").isNotNull())
        .groupBy("user_id", "user_session")
        .agg(
            F.count("*").alias("session_events"),
            F.min("event_time").alias("session_start"),
            F.max("event_time").alias("session_end"),
        )
        .withColumn(
            "session_duration_min",
            (F.unix_timestamp("session_end") - F.unix_timestamp("session_start")) / F.lit(60.0),
        )
    )
    start_7 = _days_ago(cutoff, 7)
    start_30 = _days_ago(cutoff, 30)
    start_60 = _days_ago(cutoff, 60)
    return sessions.groupBy("user_id").agg(
        F.sum(F.when(F.col("session_start") >= start_7, 1).otherwise(0))
        .cast("int")
        .alias("n_sessions_7"),
        F.sum(F.when(F.col("session_start") >= start_30, 1).otherwise(0))
        .cast("int")
        .alias("n_sessions_30"),
        F.sum(F.when(F.col("session_start") >= start_60, 1).otherwise(0))
        .cast("int")
        .alias("n_sessions_60"),
        F.avg(F.when(F.col("session_start") >= start_30, F.col("session_events")))
        .cast("double")
        .alias("avg_events_per_session_30"),
        F.max(F.when(F.col("session_start") >= start_60, F.col("session_events")))
        .cast("double")
        .alias("max_events_per_session_60"),
        F.avg(F.when(F.col("session_start") >= start_30, F.col("session_duration_min")))
        .cast("double")
        .alias("avg_session_duration_min_30"),
        F.max(F.when(F.col("session_start") >= start_60, F.col("session_duration_min")))
        .cast("double")
        .alias("max_session_duration_min_60"),
    )


def build_snapshot_features(
    events: DataFrame,
    cutoff: date,
    *,
    horizon_days: int = 30,
    min_purchases_in_window: int = 1,
    split: str = "train",
    lifetime: DataFrame | None = None,
) -> DataFrame:
    """Build one point-in-time snapshot of customer features and the churn label.

    ``lifetime`` is the frame returned by :func:`user_lifetime`. Pass the same
    cached frame for every snapshot to avoid a full-history shuffle per snapshot;
    when omitted it is derived from ``events``.
    """

    # Accept both the raw ingested frame and the ``load_events`` frame by
    # deriving the helper columns this function relies on.
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    if min_purchases_in_window < 1:
        raise ValueError("min_purchases_in_window must be >= 1 to preserve point-in-time tenure")
    events = _ensure_columns(events)

    cutoff_ts = _ts(cutoff)
    horizon_end = F.lit(_midnight(cutoff) + timedelta(days=horizon_days)).cast("timestamp")
    # Every rolling feature is at most 60 days, so only the recent window has to
    # be shuffled. Tenure comes from the reused, cached full-history aggregate.
    history = events.filter(
        (F.col("event_time") >= _days_ago(cutoff, 60)) & (F.col("event_time") < cutoff_ts)
    )

    aggregates = [
        _count(cutoff, 7, alias="n_events_7"),
        _count(cutoff, 14, alias="n_events_14"),
        _count(cutoff, 30, alias="n_events_30"),
        _count(cutoff, 60, alias="n_events_60"),
        _count(cutoff, 7, event_type="view", alias="n_views_7"),
        _count(cutoff, 30, event_type="view", alias="n_views_30"),
        _count(cutoff, 60, event_type="view", alias="n_views_60"),
        _count(cutoff, 7, event_type="cart", alias="n_carts_7"),
        _count(cutoff, 30, event_type="cart", alias="n_carts_30"),
        _count(cutoff, 60, event_type="cart", alias="n_carts_60"),
        _count(cutoff, 7, event_type="purchase", alias="n_purchases_7"),
        _count(cutoff, 30, event_type="purchase", alias="n_purchases_30"),
        _count(cutoff, 60, event_type="purchase", alias="n_purchases_60"),
        _count(cutoff, 30, event_type="remove_from_cart", alias="n_removes_30"),
        _sum_price(cutoff, 7, alias="monetary_7"),
        _sum_price(cutoff, 30, alias="monetary_30"),
        _sum_price(cutoff, 60, alias="monetary_60"),
        F.avg(
            F.when((_in_window(30, cutoff)) & (F.col("event_type") == "purchase"), F.col("price"))
        )
        .cast("double")
        .alias("avg_purchase_value_30"),
        F.max(
            F.when((_in_window(60, cutoff)) & (F.col("event_type") == "purchase"), F.col("price"))
        )
        .cast("double")
        .alias("max_purchase_value_60"),
        _distinct_days(cutoff, 7, purchases_only=False, alias="n_active_days_7"),
        _distinct_days(cutoff, 30, purchases_only=False, alias="n_active_days_30"),
        _distinct_days(cutoff, 60, purchases_only=False, alias="n_active_days_60"),
        _distinct_days(cutoff, 30, purchases_only=True, alias="n_purchase_days_30"),
        _distinct_days(cutoff, 60, purchases_only=True, alias="n_purchase_days_60"),
        _distinct("product_id", cutoff, 30, alias="unique_products_30"),
        _distinct("product_id", cutoff, 60, alias="unique_products_60"),
        _distinct("category_id", cutoff, 30, alias="unique_categories_30"),
        _distinct("brand", cutoff, 60, alias="unique_brands_60"),
        F.max_by(F.col("category_code"), F.col("event_time")).alias("preferred_category"),
        F.max_by(F.col("brand"), F.col("event_time")).alias("preferred_brand"),
        F.max("event_time").alias("last_event_time"),
        F.max(F.when(F.col("event_type") == "purchase", F.col("event_time"))).alias(
            "last_purchase_time"
        ),
        F.avg(F.when(_in_window(30, cutoff), F.col("price"))).cast("double").alias("avg_price_30"),
        F.max(F.when(_in_window(30, cutoff), F.col("price"))).cast("double").alias("max_price_30"),
        F.sum(
            F.when(
                _in_window(30, cutoff) & (F.dayofweek("event_time").isin(1, 7)),
                1,
            ).otherwise(0)
        )
        .cast("int")
        .alias("_weekend_events_30"),
    ]

    features = history.groupBy("user_id").agg(*aggregates)

    session_features = _session_features(history, cutoff)
    features = features.join(session_features, on="user_id", how="left")

    features = features.filter(F.col("n_purchases_60") >= F.lit(min_purchases_in_window))

    # Tenure only needs two ``min`` aggregations and is computed once over the
    # whole dataset (see :func:`user_lifetime`) instead of re-shuffling all
    # history for every snapshot.
    lifetime = lifetime if lifetime is not None else user_lifetime(events)
    features = features.join(lifetime, on="user_id", how="left")

    features = (
        features.withColumn(
            "days_since_last_event",
            (F.unix_timestamp(cutoff_ts) - F.unix_timestamp("last_event_time")) / F.lit(86400.0),
        )
        .withColumn(
            "days_since_last_purchase",
            (F.unix_timestamp(cutoff_ts) - F.unix_timestamp("last_purchase_time")) / F.lit(86400.0),
        )
        .withColumn(
            "days_since_first_event",
            (F.unix_timestamp(cutoff_ts) - F.unix_timestamp("first_event_time")) / F.lit(86400.0),
        )
        .withColumn(
            "days_since_first_purchase",
            (F.unix_timestamp(cutoff_ts) - F.unix_timestamp("first_purchase_time"))
            / F.lit(86400.0),
        )
        .withColumn("avg_daily_events_7", F.col("n_events_7") / F.lit(7.0))
        .withColumn("avg_daily_events_30", F.col("n_events_30") / F.lit(30.0))
        .withColumn(
            "events_trend_7_30",
            F.when(
                F.col("n_events_30") > 0,
                (F.col("n_events_7") / F.lit(7.0)) / (F.col("n_events_30") / F.lit(30.0)),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "purchases_trend_7_30",
            F.when(
                F.col("n_purchases_30") > 0,
                (F.col("n_purchases_7") / F.lit(7.0)) / (F.col("n_purchases_30") / F.lit(30.0)),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn("cart_view_ratio_30", F.col("n_carts_30") / (F.col("n_views_30") + F.lit(1)))
        .withColumn(
            "purchase_cart_ratio_30",
            F.col("n_purchases_30") / (F.col("n_carts_30") + F.lit(1)),
        )
        .withColumn(
            "purchase_share_30",
            F.col("n_purchases_30") / (F.col("n_events_30") + F.lit(1)),
        )
        .withColumn(
            "weekend_event_share_30",
            F.col("_weekend_events_30") / (F.col("n_events_30") + F.lit(1)),
        )
        .withColumn(
            "monetary_per_active_day_30",
            F.col("monetary_30") / (F.col("n_active_days_30") + F.lit(1)),
        )
        .drop(
            "_weekend_events_30",
            "last_event_time",
            "first_event_time",
            "last_purchase_time",
            "first_purchase_time",
        )
        .withColumn("preferred_category", F.coalesce(F.col("preferred_category"), F.lit("unknown")))
        .withColumn("preferred_brand", F.coalesce(F.col("preferred_brand"), F.lit("unknown")))
    )

    future_purchases = (
        events.filter(
            (F.col("event_time") >= cutoff_ts)
            & (F.col("event_time") < horizon_end)
            & (F.col("event_type") == "purchase")
        )
        .groupBy("user_id")
        .agg(F.count("*").alias("_future_purchases"))
    )

    features = (
        features.join(future_purchases, on="user_id", how="left")
        .fillna({"_future_purchases": 0})
        .withColumn(
            "label_churn", F.when(F.col("_future_purchases") > 0, 0).otherwise(1).cast("int")
        )
        .drop("_future_purchases")
        .withColumn("snapshot_date", F.lit(cutoff).cast("date"))
        .withColumn("split", F.lit(split))
    )

    return features.select(
        "snapshot_date",
        "user_id",
        *NUMERIC_FEATURES,
        *CATEGORICAL_FEATURES,
        "label_churn",
        "split",
    )


def build_feature_table(
    events: DataFrame,
    snapshot_dates: Iterable[date],
    *,
    horizon_days: int = 30,
    min_purchases_in_window: int = 1,
    valid_snapshots: Iterable[date] = (),
    test_snapshots: Iterable[date] = (),
) -> DataFrame:
    """Union multiple point-in-time snapshots labelled train / valid / test."""

    valid = set(valid_snapshots)
    test = set(test_snapshots)
    # Compute the expensive full-history aggregate once and reuse it.
    lifetime = user_lifetime(events).cache()
    frames: list[DataFrame] = []
    for cutoff in snapshot_dates:
        if cutoff in test:
            split = "test"
        elif cutoff in valid:
            split = "valid"
        else:
            split = "train"
        LOGGER.info("Building features for snapshot %s (%s)", cutoff, split)
        frames.append(
            build_snapshot_features(
                events,
                cutoff,
                horizon_days=horizon_days,
                min_purchases_in_window=min_purchases_in_window,
                split=split,
                lifetime=lifetime,
            )
        )
    if not frames:
        raise ValueError("No snapshots requested")

    table = frames[0]
    for frame in frames[1:]:
        table = table.unionByName(frame)
    return table


def feature_schema(frame: DataFrame) -> list[dict[str, str]]:
    """Return a JSON-serialisable schema without collecting data rows."""

    return [{"name": name, "dtype": dtype} for name, dtype in frame.dtypes]
