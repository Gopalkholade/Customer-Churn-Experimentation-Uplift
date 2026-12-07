"""Offline evaluation of the trained CatBoost/LightGBM models on the test snapshots.

Reads the committed test predictions and recomputes every metric independently, so the
README and dashboard can be checked against a second implementation.

Run inside Docker:
    python -m evals.evaluate
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from churn.config import get_settings
from churn.io import configure_logging, ensure_dir, read_json, write_json
from churn.modeling import binary_metrics, calibration_frame, expected_calibration_error


def _metrics_for(column: str, frame: pd.DataFrame, threshold: float) -> dict[str, Any]:
    y = frame["label_churn"].to_numpy()
    p = frame[column].to_numpy()
    metrics = binary_metrics(y, p, threshold=threshold)
    metrics["ece_quantile"] = expected_calibration_error(y, p, n_bins=10)
    return metrics


def run(artifact_dir: Path | None = None) -> dict[str, Any]:
    settings = get_settings()
    artifact_dir = artifact_dir or settings.artifact_dir
    predictions_path = artifact_dir / "metrics" / "test_predictions.parquet"
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"{predictions_path} not found. Run python pipelines/train_models.py first."
        )

    frame = pd.read_parquet(predictions_path)
    required = {"label_churn", "prob_catboost", "prob_lightgbm"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction file missing columns: {sorted(missing)}")

    # Reproduce the headline metrics: reuse the thresholds selected on validation
    # instead of silently scoring at 0.5.
    thresholds_path = artifact_dir / "metrics" / "thresholds.json"
    thresholds: dict[str, float] = {}
    if thresholds_path.exists():
        raw_thresholds = read_json(thresholds_path)
        thresholds = {
            name: float(value)
            for name, value in raw_thresholds.items()
            if isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and 0.0 < float(value) < 1.0
        }

    summary: dict[str, Any] = {
        "rows": int(len(frame)),
        "churn_rate": float(frame["label_churn"].mean()),
        "snapshots": sorted(str(value) for value in frame["snapshot_date"].unique()),
        "models": {},
    }
    for model_name in ("catboost", "lightgbm"):
        column = f"prob_{model_name}"
        metrics = _metrics_for(column, frame, thresholds.get(model_name, 0.5))
        summary["models"][model_name] = metrics
        calibration = calibration_frame(frame["label_churn"].to_numpy(), frame[column].to_numpy())
        calibration.to_csv(
            artifact_dir / "metrics" / f"eval_calibration_{model_name}.csv", index=False
        )

    # Ranking agreement between the two models.
    summary["model_rank_correlation"] = float(
        frame["prob_catboost"].corr(frame["prob_lightgbm"], method="spearman")
    )

    # Realised churn rate inside risk deciles (top decile should be highest risk).
    frame = frame.copy()
    frame["risk_decile"] = (
        pd.qcut(frame["prob_catboost"].rank(method="first"), 10, labels=False) + 1
    )
    deciles = (
        frame.groupby("risk_decile")
        .agg(
            customers=("label_churn", "size"),
            mean_predicted=("prob_catboost", "mean"),
            observed_churn=("label_churn", "mean"),
        )
        .reset_index()
    )
    deciles.to_csv(artifact_dir / "metrics" / "eval_risk_deciles.csv", index=False)
    summary["risk_deciles"] = deciles.to_dict(orient="records")

    ensure_dir(artifact_dir / "evals")
    write_json(artifact_dir / "evals" / "evaluation.json", summary)
    print(
        f"Evaluated {len(frame):,} test rows; "
        f"CatBoost ROC-AUC={summary['models']['catboost']['roc_auc']:.4f}, "
        f"PR-AUC={summary['models']['catboost']['pr_auc']:.4f}"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    configure_logging("evaluate", level=get_settings().log_level)
    run(args.artifact_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
