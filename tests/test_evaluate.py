"""The independent evaluation must reuse the tuned decision thresholds."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from churn.modeling import binary_metrics
from evals.evaluate import run


def test_evaluation_uses_saved_thresholds(tmp_path):
    rng = np.random.default_rng(7)
    label = rng.integers(0, 2, size=40)
    frame = pd.DataFrame(
        {
            "snapshot_date": ["2020-01-15"] * 40,
            "label_churn": label,
            "prob_catboost": rng.random(40),
            "prob_lightgbm": rng.random(40),
        }
    )
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    frame.to_parquet(metrics_dir / "test_predictions.parquet", index=False)
    thresholds = {"catboost": 0.2, "lightgbm": 0.7, "ignored_bool": True, "ignored_oob": 2.0}
    (metrics_dir / "thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")

    summary = run(tmp_path)

    for name in ("catboost", "lightgbm"):
        threshold = thresholds[name]
        expected = binary_metrics(
            frame["label_churn"].to_numpy(),
            frame[f"prob_{name}"].to_numpy(),
            threshold=threshold,
        )
        assert summary["models"][name]["threshold"] == threshold
        assert summary["models"][name]["f1"] == expected["f1"]
    assert (tmp_path / "evals" / "evaluation.json").exists()
