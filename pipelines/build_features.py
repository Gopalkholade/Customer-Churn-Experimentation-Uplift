"""Phase 2 — build the point-in-time churn feature table with PySpark.

Input : ``data/processed/events`` (partitioned Parquet)
Output: ``data/processed/features/features.parquet`` + schema/manifest

Run inside Docker:
    python pipelines/build_features.py
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from datetime import date, timedelta

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from churn.config import get_settings
from churn.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_snapshot_features,
    feature_schema,
    get_spark,
    load_events,
    user_lifetime,
)
from churn.io import configure_logging, ensure_dir, write_json

LOGGER = logging.getLogger("build_features")


def _audit_row(table: DataFrame) -> dict[str, object]:
    row = (
        table.groupBy("snapshot_date", "split")
        .agg(
            F.count("*").alias("rows"),
            F.countDistinct("user_id").alias("users"),
            F.sum("label_churn").alias("churned"),
            F.avg("label_churn").alias("churn_rate"),
            F.avg("n_purchases_60").alias("avg_purchases_60"),
            F.avg("monetary_60").alias("avg_monetary_60"),
        )
        .first()
    )
    assert row is not None
    return row.asDict(recursive=True)


def _null_audit(table: DataFrame) -> dict[str, int]:
    columns = [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in NUMERIC_FEATURES]
    row = table.agg(*columns).first()
    assert row is not None
    return {name: int(row[name]) for name in NUMERIC_FEATURES if int(row[name]) > 0}


def run(
    *,
    spark: SparkSession | None = None,
    snapshots: list[date] | None = None,
    horizon_days: int | None = None,
) -> dict[str, object]:
    settings = get_settings()
    snapshots = snapshots or settings.snapshot_dates
    horizon_days = horizon_days or settings.horizon_days

    owns_spark = spark is None
    spark = spark or get_spark("churn-build-features", driver_memory="3g", shuffle_partitions=48)
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    try:
        events = load_events(spark, str(settings.events_dir))
        bounds = events.agg(
            F.min("event_time").alias("min_t"), F.max("event_time").alias("max_t")
        ).first()
        assert bounds is not None
        max_event_time = bounds["max_t"]
        min_event_time = bounds["min_t"]
        if max_event_time is None or min_event_time is None:
            raise ValueError("Events table is empty")
        LOGGER.info("Events available: %s -> %s", min_event_time, max_event_time)

        usable = []
        for cutoff in snapshots:
            label_end = cutoff + timedelta(days=horizon_days)
            if label_end > max_event_time.date():
                LOGGER.warning(
                    "Skipping snapshot %s: label window ends %s after data ends %s",
                    cutoff,
                    label_end,
                    max_event_time.date(),
                )
                continue
            usable.append(cutoff)
        if not usable:
            raise ValueError("No snapshot has a complete label window")

        output = settings.features_path
        ensure_dir(output.parent)
        if output.exists():
            shutil.rmtree(output)

        # Full-history tenure is computed once and reused for every snapshot.
        # For eligible users the earliest event/purchase always precedes the
        # snapshot, so this cannot leak future information.
        lifetime = user_lifetime(events).cache()
        lifetime.count()

        # Build and write one snapshot at a time so peak memory stays bounded by
        # a single snapshot rather than the union of all of them.
        audit: list[dict[str, object]] = []
        written = False
        for cutoff in usable:
            split = (
                "test"
                if cutoff in set(settings.test_snapshot_dates)
                else "valid"
                if cutoff in set(settings.valid_snapshot_dates)
                else "train"
            )
            LOGGER.info("Building features for snapshot %s (%s)", cutoff, split)
            frame = build_snapshot_features(
                events,
                cutoff,
                horizon_days=horizon_days,
                min_purchases_in_window=settings.min_purchases_in_window,
                split=split,
                lifetime=lifetime,
            ).cache()
            audit.append(_audit_row(frame))
            frame.write.mode("append" if written else "overwrite").parquet(str(output))
            frame.unpersist()
            written = True

        lifetime.unpersist()
        table = spark.read.parquet(str(output)).cache()
        total_rows = table.count()
        nulls = _null_audit(table)
        schema = feature_schema(table)
        manifest = {
            "dataset": "REES46 cosmetics events",
            "feature_rows": total_rows,
            "snapshots": [str(d) for d in usable],
            "horizon_days": horizon_days,
            "min_purchases_in_window": settings.min_purchases_in_window,
            "leakage_guard": "history event_time < snapshot_date; label snapshot_date <= event_time < snapshot_date + horizon",
            "event_bounds": {"min": str(min_event_time), "max": str(max_event_time)},
            "snapshot_audit": audit,
            "null_feature_counts": nulls,
            "numeric_features": list(NUMERIC_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "schema": schema,
            "output": str(output),
        }
        write_json(output.parent / "manifest.json", manifest)
        write_json(output.parent / "schema.json", schema)
        LOGGER.info("Feature table: %s rows -> %s", total_rows, output)
        for item in audit:
            LOGGER.info(
                "  %s [%s] rows=%s churn_rate=%.4f",
                item["snapshot_date"],
                item["split"],
                item["rows"],
                float(item["churn_rate"]),
            )
        return manifest
    finally:
        if owns_spark:
            spark.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon-days", type=int, default=None)
    parser.add_argument(
        "--snapshots",
        type=str,
        default=None,
        help="comma separated ISO dates, e.g. 2020-01-01,2020-01-15",
    )
    args = parser.parse_args(argv)
    snapshots = None
    if args.snapshots:
        snapshots = [date.fromisoformat(part.strip()) for part in args.snapshots.split(",")]
    configure_logging("build_features", level=get_settings().log_level)
    run(snapshots=snapshots, horizon_days=args.horizon_days)
    return 0


if __name__ == "__main__":
    sys.exit(main())
