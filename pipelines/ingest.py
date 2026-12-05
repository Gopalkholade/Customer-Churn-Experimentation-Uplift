"""Phase 1 — download and validate the REES46 cosmetics event dataset.

The five monthly gzip files are downloaded from the official REES46 open-data
site, checksum-verified, typed, filtered and written as a partitioned Parquet
event table.  Raw files stay in ``data/raw`` (gitignored).

Run inside Docker:
    python pipelines/ingest.py
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from churn.config import get_settings
from churn.features import get_spark
from churn.io import (
    EVENT_COLUMNS,
    EVENT_TYPES,
    SchemaError,
    download_file,
    ensure_dir,
    file_manifest,
    write_json,
)

LOGGER = logging.getLogger("ingest")

BASE_URL = "https://data.rees46.com/datasets/cosmetics"

# Size and SHA-256 were recorded on 2026-12-05 from the official REES46 files.
DATASETS: tuple[dict[str, object], ...] = (
    {
        "month": "2019-10",
        "filename": "2019-Oct.csv.gz",
        "bytes": 87_330_634,
        "sha256": "C6B2C2871F8B800157E173CFEEDD146483305C7D8A4E6D3395FB88AEFF767D16",
    },
    {
        "month": "2019-11",
        "filename": "2019-Nov.csv.gz",
        "bytes": 101_852_773,
        "sha256": "05DC46BF7DA6E3BACBA66F406A80AD538A7304A38159EC126C29EA78387A3137",
    },
    {
        "month": "2019-12",
        "filename": "2019-Dec.csv.gz",
        "bytes": 77_445_641,
        "sha256": "F1BE98B6D204C6500A873C0889EFC05A063D8804E3E096309305F1B609AA2665",
    },
    {
        "month": "2020-01",
        "filename": "2020-Jan.csv.gz",
        "bytes": 94_262_251,
        "sha256": "21C81F5405CC9A8B5B07A35E14640BD799107832076216DCC835D18B057DE055",
    },
    {
        "month": "2020-02",
        "filename": "2020-Feb.csv.gz",
        "bytes": 90_699_786,
        "sha256": "C87FB67BBA9A4FE9937267D1D9FEA83696C1106954A47EFC684C866ACEC10B67",
    },
)


def _parse_time(column: str = "event_time") -> F.Column:
    cleaned = F.regexp_replace(F.trim(F.col(column)), r"\s+UTC$", "")
    return F.to_timestamp(cleaned, "yyyy-MM-dd HH:mm:ss")


def read_and_clean_csv(spark: SparkSession, path: Path) -> DataFrame:
    """Read one monthly CSV, apply the typed schema and drop invalid rows."""

    raw = (
        spark.read.option("header", True)
        .option("inferSchema", False)
        .option("mode", "PERMISSIVE")
        .csv(str(path))
    )
    missing = [c for c in EVENT_COLUMNS if c not in raw.columns]
    if missing:
        raise SchemaError(f"{path.name}: missing columns {missing}")

    cleaned = (
        raw.select(*EVENT_COLUMNS)
        .withColumn("event_time", _parse_time())
        .withColumn("event_type", F.lower(F.trim("event_type")))
        .withColumn("product_id", F.col("product_id").cast("long"))
        .withColumn("category_id", F.col("category_id").cast("long"))
        .withColumn("category_code", F.nullif(F.trim("category_code"), F.lit("")))
        .withColumn("brand", F.nullif(F.lower(F.trim("brand")), F.lit("")))
        .withColumn("price", F.col("price").cast("double"))
        .withColumn("user_id", F.col("user_id").cast("long"))
        .withColumn("user_session", F.nullif(F.trim("user_session"), F.lit("")))
    )

    valid_types = F.col("event_type").isin(sorted(EVENT_TYPES))
    return cleaned.filter(
        F.col("event_time").isNotNull()
        & F.col("user_id").isNotNull()
        & valid_types
        & (F.col("price").isNull() | (F.col("price") >= 0))
    )


def ingest_month(
    spark: SparkSession, path: Path, month: str, output_root: Path
) -> dict[str, object]:
    frame = read_and_clean_csv(spark, path)
    destination = output_root / f"event_month={month}"
    if destination.exists():
        shutil.rmtree(destination)
    ensure_dir(destination)
    frame.coalesce(4).write.mode("overwrite").parquet(str(destination))
    written = spark.read.parquet(str(destination))
    stats = written.agg(
        F.count("*").alias("rows"),
        F.countDistinct("user_id").alias("users"),
        F.min("event_time").alias("min_time"),
        F.max("event_time").alias("max_time"),
    ).first()
    assert stats is not None
    result = {
        "month": month,
        "source": path.name,
        "rows": int(stats["rows"]),
        "users": int(stats["users"]),
        "min_time": str(stats["min_time"]),
        "max_time": str(stats["max_time"]),
    }
    LOGGER.info("Ingested %s: %s rows, %s users", month, result["rows"], result["users"])
    return result


def validate_ingested(spark: SparkSession, output_root: Path) -> dict[str, object]:
    events = spark.read.parquet(str(output_root))
    stats = events.agg(
        F.count("*").alias("rows"),
        F.countDistinct("user_id").alias("users"),
        F.countDistinct("product_id").alias("products"),
        F.min("event_time").alias("min_time"),
        F.max("event_time").alias("max_time"),
    ).first()
    assert stats is not None
    null_users = events.filter(F.col("user_id").isNull()).count()
    bad_types = (
        events.filter(~F.col("event_type").isin(sorted(EVENT_TYPES)))
        .select("event_type")
        .distinct()
        .count()
    )
    if null_users or bad_types:
        raise SchemaError(
            f"Post-ingest validation failed: null_users={null_users}, bad_types={bad_types}"
        )
    return {
        "rows": int(stats["rows"]),
        "users": int(stats["users"]),
        "products": int(stats["products"]),
        "min_time": str(stats["min_time"]),
        "max_time": str(stats["max_time"]),
        "null_users": null_users,
        "bad_event_types": bad_types,
        "columns": [c for c in events.columns if c != "event_month"],
    }


def run(
    *, force: bool = False, skip_download: bool = False, spark: SparkSession | None = None
) -> dict[str, object]:
    settings = get_settings()
    raw_dir = settings.raw_dir
    assert raw_dir is not None
    out_dir = settings.events_dir
    ensure_dir(raw_dir)
    ensure_dir(out_dir)

    downloaded: list[Path] = []
    for spec in DATASETS:
        destination = raw_dir / f"cosmetics-{spec['filename']}"
        if force:
            destination.unlink(missing_ok=True)
        if not skip_download:
            download_file(
                f"{BASE_URL}/{spec['filename']}",
                destination,
                expected_sha256=str(spec["sha256"]),
            )
        elif not destination.exists():
            raise FileNotFoundError(f"{destination} is missing; run without --skip-download")
        downloaded.append(destination)

    owns_spark = spark is None
    spark = spark or get_spark("churn-ingest", driver_memory="3g", shuffle_partitions=8)
    months: list[dict[str, object]] = []
    try:
        for spec, path in zip(DATASETS, downloaded, strict=True):
            months.append(ingest_month(spark, path, str(spec["month"]), out_dir))
        validation = validate_ingested(spark, out_dir)
    finally:
        if owns_spark:
            spark.stop()

    manifest = {
        "dataset": "REES46 eCommerce events history in cosmetics shop",
        "source_url": "https://data.rees46.com/datasets/cosmetics",
        "license": "REES46 open data, free use with attribution (Kaggle listing: CC BY-NC-SA 4.0)",
        "months": months,
        "validation": validation,
        "raw_files": file_manifest(downloaded),
    }
    write_json(out_dir / "_manifest.json", manifest)
    write_json(
        out_dir / "_schema.json",
        {
            "columns": validation["columns"],
            "event_types": sorted(EVENT_TYPES),
            "partition": "event_month=YYYY-MM",
        },
    )
    LOGGER.info("Ingest complete: %s rows", validation["rows"])
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if checksum matches")
    parser.add_argument("--skip-download", action="store_true", help="use existing raw files")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(force=args.force, skip_download=args.skip_download)
    return 0


if __name__ == "__main__":
    sys.exit(main())
