"""Light end-to-end smoke test used by CI (no dataset download required).

Creates a tiny in-memory event log, builds one point-in-time snapshot, and exercises
the statistics module. Fails loudly if the core pipeline is broken.
"""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

# When executed as `python pipelines/smoke.py`, sys.path[0] is the pipelines folder,
# so expose the repo root (top-level analytics/) and src/ (churn) explicitly. This makes
# the CI smoke step work both with the Docker image and a plain editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
for _candidate in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from analytics.ab_testing import sample_size_two_proportions, two_proportion_ztest  # noqa: E402
from analytics.cuped import cuped_adjust  # noqa: E402
from churn.features import build_snapshot_features, get_spark  # noqa: E402
from churn.io import configure_logging, write_json  # noqa: E402

ROWS = [
    (datetime(2019, 12, 20, 9, 0), "purchase", 1, 10, "care", "a", 40.0, 1, "s1"),
    (datetime(2019, 12, 20, 10, 0), "purchase", 2, 10, "care", "a", 50.0, 2, "s2"),
    (datetime(2020, 1, 5, 10, 0), "purchase", 3, 10, "care", "a", 60.0, 2, "s3"),
    (datetime(2019, 12, 22, 10, 0), "view", 1, 10, "care", "a", 10.0, 1, "s1"),
]


def main() -> int:
    configure_logging("smoke")
    spark = get_spark("churn-smoke", driver_memory="1g", shuffle_partitions=2)
    try:
        events = spark.createDataFrame(
            ROWS,
            schema="event_time timestamp, event_type string, product_id long, "
            "category_id long, category_code string, brand string, price double, "
            "user_id long, user_session string",
        )
        features = build_snapshot_features(events, date(2020, 1, 1), horizon_days=30)
        rows = {row["user_id"]: row for row in features.collect()}
        assert set(rows) == {1, 2}, rows.keys()
        assert rows[1]["label_churn"] == 1
        assert rows[2]["label_churn"] == 0

        sizing = sample_size_two_proportions(0.1, 0.02)
        assert 3000 < sizing["n_control"] < 5000
        test = two_proportion_ztest(100, 1000, 130, 1000)
        assert test["p_value"] < 0.05
        cuped = cuped_adjust([1, 2, 3, 4], [1, 2, 3, 4], [0, 1, 0, 1])
        assert cuped["variance_reduction"] > 0

        payload = {
            "status": "ok",
            "feature_rows": len(rows),
            "sizing_n_control": sizing["n_control"],
            "ztest_p_value": test["p_value"],
            "cuped_variance_reduction": cuped["variance_reduction"],
        }
        write_json(Path("artifacts/smoke/smoke.json"), payload)
        print(f"smoke ok: {payload}")
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    sys.exit(main())
