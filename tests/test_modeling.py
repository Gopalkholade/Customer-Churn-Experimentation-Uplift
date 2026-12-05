"""Model training, metrics, leakage-safe split and SHAP smoke tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from churn.modeling import (
    FEATURE_NAMES,
    TARGET,
    Preprocessor,
    best_threshold,
    binary_metrics,
    expected_calibration_error,
    feature_importance_frame,
    load_feature_frame,
    predict_proba,
    split_frames,
    train_catboost,
    train_lightgbm,
)


def _synthetic_frame(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({name: rng.normal(5, 2, n) for name in NUMERIC_FEATURES})
    for name in NUMERIC_FEATURES:
        frame[name] = frame[name].clip(lower=0)
    frame["preferred_category"] = rng.choice(["care.cosmetics", "makeup", "unknown"], n)
    frame["preferred_brand"] = rng.choice(["brand_a", "brand_b", "unknown"], n)
    signal = frame["n_events_7"] * 0.35 + frame["days_since_last_purchase"] * 0.08
    probability = 1 / (1 + np.exp(-(signal - 4.0)))
    frame[TARGET] = rng.binomial(1, probability)
    frame["user_id"] = np.arange(n, dtype=np.int64)
    frame["snapshot_date"] = date(2020, 1, 1)
    frame["split"] = "train"
    return frame


def _train_valid_test() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = _synthetic_frame(500, seed=1)
    valid = _synthetic_frame(180, seed=2)
    test = _synthetic_frame(180, seed=3)
    valid["split"] = "valid"
    test["split"] = "test"
    return train, valid, test


def test_preprocessor_imputes_and_encodes():
    train = _synthetic_frame(120, seed=4)
    train.loc[0, "n_events_7"] = np.nan
    pre = Preprocessor.fit(train)
    transformed = pre.transform(train)
    assert list(transformed.columns) == pre.feature_names
    assert transformed["n_events_7"].isna().sum() == 0
    assert transformed["preferred_category"].dtype.kind in "iu"
    assert pre.categorical_indices == [pre.feature_names.index(c) for c in CATEGORICAL_FEATURES]

    restored = Preprocessor.from_dict(pre.to_dict())
    pd.testing.assert_frame_equal(restored.transform(train), transformed)


def test_feature_frame_validation(tmp_path):
    train, valid, test = _train_valid_test()
    frame = pd.concat([train, valid, test], ignore_index=True)
    path = tmp_path / "features.parquet"
    frame.to_parquet(path, index=False)

    loaded = load_feature_frame(path)
    assert len(loaded) == len(frame)
    tr, va, te = split_frames(loaded)
    assert (len(tr), len(va), len(te)) == (500, 180, 180)

    broken = frame.drop(columns=["snapshot_date"])
    broken.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_feature_frame(path)

    empty = frame[frame["split"] == "train"].copy()
    empty["split"] = "train"
    empty.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="non-empty"):
        split_frames(load_feature_frame(path))


def test_metrics_are_correct_for_perfect_predictions():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.01, 0.02, 0.97, 0.98, 0.99, 0.03])
    metrics = binary_metrics(y, p)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["ece"] < 0.1
    assert 0 <= best_threshold(y, p) <= 1


def test_expected_calibration_error_is_zero_for_calibrated_pairs():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.0, 1.0, 0.0, 1.0])
    assert expected_calibration_error(y, p) < 1e-9


@pytest.mark.slow
def test_catboost_training_and_shap_drivers(tmp_path):
    from churn.explain import ChurnExplainer

    train, valid, test = _train_valid_test()
    pre = Preprocessor.fit(train)
    model = train_catboost(train, valid, pre, seed=13, iterations=40)
    probabilities = predict_proba(model, test, pre)
    assert probabilities.shape == (len(test),)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    metrics = binary_metrics(test[TARGET], probabilities, threshold=0.5)
    assert 0.5 <= metrics["roc_auc"] <= 1.0
    assert metrics["log_loss"] > 0

    importance = feature_importance_frame(model, FEATURE_NAMES)
    assert len(importance) == len(FEATURE_NAMES)
    assert importance["importance_share"].sum() == pytest.approx(1.0)

    explainer = ChurnExplainer(
        model=model,
        preprocessor=pre,
        metadata={"decision_threshold": 0.5, "model_name": "catboost"},
    )
    raw = test.iloc[0].to_dict()
    drivers = explainer.top_drivers(raw, top_k=5)
    assert len(drivers) == 5
    assert {d["direction"] for d in drivers} <= {"increases_churn", "decreases_churn"}
    assert all(np.isfinite(d["shap_value"]) for d in drivers)

    probability = explainer.predict_proba(raw)
    assert 0.0 <= probability <= 1.0

    global_importance = explainer.global_importance(test, sample_size=60, seed=1)
    assert len(global_importance) == len(FEATURE_NAMES)
    assert global_importance["share"].sum() == pytest.approx(1.0)

    waterfall = explainer.plot_waterfall(raw, tmp_path / "waterfall.png")
    assert waterfall.exists() and waterfall.stat().st_size > 0
    plots = explainer.plot_global(test, tmp_path, sample_size=60, seed=1)
    assert all(Path(path).exists() for path in plots.values())


@pytest.mark.slow
def test_lightgbm_training():
    train, valid, test = _train_valid_test()
    pre = Preprocessor.fit(train)
    model = train_lightgbm(train, valid, pre, seed=13, n_estimators=60)
    probabilities = predict_proba(model, test, pre)
    assert probabilities.shape == (len(test),)
    importance = feature_importance_frame(model, FEATURE_NAMES)
    assert importance["importance"].sum() > 0


def test_curve_plots_and_metadata_artifacts(tmp_path):
    import json

    train, valid, test = _train_valid_test()
    pre = Preprocessor.fit(train)
    y = test[TARGET].to_numpy()
    rng = np.random.default_rng(3)
    p = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.1, len(y)), 0, 1)

    from churn.modeling import build_model_metadata, save_curve_plots

    paths = save_curve_plots(y, p, tmp_path, prefix="unit")
    for name in (
        "roc_csv",
        "roc_png",
        "pr_csv",
        "pr_png",
        "calibration_csv",
        "calibration_png",
    ):
        assert Path(paths[name]).exists(), name

    metadata = build_model_metadata(
        preprocessor=pre,
        metrics={"test": binary_metrics(y, p)},
        params={"depth": 6},
        threshold=0.5,
        feature_importance=feature_importance_frame(
            type("M", (), {"feature_importances_": np.ones(len(FEATURE_NAMES))})(),
            FEATURE_NAMES,
        ),
        mlflow_run_id=None,
        model_name="catboost",
    )
    assert metadata["feature_names"] == FEATURE_NAMES
    assert metadata["target"] == TARGET
    assert metadata["categorical_indices"] == pre.categorical_indices
    json.dumps(metadata)  # must be JSON serialisable
