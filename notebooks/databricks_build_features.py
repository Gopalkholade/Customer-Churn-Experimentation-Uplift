# Databricks notebook source
# MAGIC %md
# MAGIC # Churn feature engineering on Databricks Community Edition
# MAGIC
# MAGIC This notebook runs the same point-in-time feature logic as
# MAGIC `pipelines/build_features.py`, but on a Databricks cluster.
# MAGIC
# MAGIC ## Setup
# MAGIC 1. Clone/upload this repository to DBFS or Repos
# MAGIC    (e.g. `/Repos/<user>/Customer-Churn-Experimentation-Uplift`).
# MAGIC 2. Upload the five REES46 `.csv.gz` files to
# MAGIC    `/dbfs/FileStore/churn/raw/` or run `pipelines/ingest.py` on a cluster.
# MAGIC 3. Attach a cluster with a Spark runtime that has the pinned libraries,
# MAGIC    or `%pip install -r requirements.txt` at the top of the notebook.
# MAGIC 4. Set the widgets below and **Run all**.

# COMMAND ----------

# MAGIC %pip install -q pandas==2.2.3 numpy==1.26.4 pyarrow==17.0.0

# COMMAND ----------

dbutils.widgets.text("repo_path", "/Repos/<user>/Customer-Churn-Experimentation-Uplift")
dbutils.widgets.text("events_path", "dbfs:/FileStore/churn/processed/events")
dbutils.widgets.text("output_path", "dbfs:/FileStore/churn/processed/features")
dbutils.widgets.text("snapshots", "2019-12-01,2019-12-15,2020-01-01,2020-01-15")
dbutils.widgets.text("valid_snapshots", "2020-01-01")
dbutils.widgets.text("test_snapshots", "2020-01-15")
dbutils.widgets.text("horizon_days", "30")

# COMMAND ----------

import sys
from datetime import date

repo_path = dbutils.widgets.get("repo_path")
if repo_path not in sys.path:
    sys.path.insert(0, repo_path)
if f"{repo_path}/src" not in sys.path:
    sys.path.insert(0, f"{repo_path}/src")

from churn.features import build_feature_table, load_events

# COMMAND ----------

events = load_events(spark, dbutils.widgets.get("events_path"))
events.printSchema()
display(events.limit(5))

# COMMAND ----------

snapshots = [
    date.fromisoformat(value.strip())
    for value in dbutils.widgets.get("snapshots").split(",")
    if value.strip()
]
valid_snapshots = [
    date.fromisoformat(value.strip())
    for value in dbutils.widgets.get("valid_snapshots").split(",")
    if value.strip()
]
test_snapshots = [
    date.fromisoformat(value.strip())
    for value in dbutils.widgets.get("test_snapshots").split(",")
    if value.strip()
]
horizon_days = int(dbutils.widgets.get("horizon_days"))

# COMMAND ----------

features = build_feature_table(
    events,
    snapshots,
    horizon_days=horizon_days,
    valid_snapshots=valid_snapshots,
    test_snapshots=test_snapshots,
)
features.cache()

print(f"feature rows: {features.count():,}")
print(f"feature columns: {len(features.columns)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Evidence and schema
# MAGIC Delta output is written below. The row counts and per-snapshot churn rates are
# MAGIC the evidence that the multi-million-row pipeline ran on this cluster.

# COMMAND ----------

display(
    features.groupBy("snapshot_date", "split")
    .agg({"*": "count", "label_churn": "avg"})
    .orderBy("snapshot_date")
)

# COMMAND ----------

output_path = dbutils.widgets.get("output_path")
(features.write.format("delta").mode("overwrite").partitionBy("snapshot_date").save(output_path))
print(f"wrote Delta table to {output_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Leakage check
# MAGIC
# MAGIC Features are built from `event_time < snapshot_date`; labels use
# MAGIC `snapshot_date <= event_time < snapshot_date + horizon`. The local pytest suite
# MAGIC (`tests/test_features.py`) proves that changing future events does not change any
# MAGIC feature value. Run `pytest -q tests/test_features.py` locally before publishing
# MAGIC cluster results.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train on Databricks (optional)
# MAGIC Export the Delta table to Parquet/pandas and run `pipelines/train_models.py`
# MAGIC on a driver with CatBoost/LightGBM/MLflow installed, or point MLflow at the
# MAGIC Databricks tracking server:
# MAGIC
# MAGIC ```python
# MAGIC import mlflow
# MAGIC mlflow.set_tracking_uri("databricks")
# MAGIC ```
