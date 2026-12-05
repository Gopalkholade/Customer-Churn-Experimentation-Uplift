"""Reusable modeling utilities: preprocessing, metrics, training and artifacts."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from churn.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from churn.io import ensure_dir, write_json

LOGGER = logging.getLogger(__name__)

TARGET = "label_churn"
SPLIT = "split"
ID_COLUMNS: tuple[str, ...] = ("snapshot_date", "user_id")
FEATURE_NAMES: list[str] = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)


@dataclass
class Preprocessor:
    """Median imputation + stable integer encoding for categorical features."""

    numeric_features: list[str] = field(default_factory=lambda: list(NUMERIC_FEATURES))
    categorical_features: list[str] = field(default_factory=lambda: list(CATEGORICAL_FEATURES))
    medians: dict[str, float] = field(default_factory=dict)
    category_maps: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def feature_names(self) -> list[str]:
        return self.numeric_features + self.categorical_features

    @property
    def categorical_indices(self) -> list[int]:
        return [self.feature_names.index(c) for c in self.categorical_features]

    @classmethod
    def fit(cls, train: pd.DataFrame) -> Preprocessor:
        numeric = [c for c in NUMERIC_FEATURES if c in train.columns]
        categorical = [c for c in CATEGORICAL_FEATURES if c in train.columns]
        medians: dict[str, float] = {}
        for col in numeric:
            series = pd.to_numeric(train[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            median = series.median()
            medians[col] = float(median) if pd.notna(median) else 0.0
        maps: dict[str, dict[str, int]] = {}
        for col in categorical:
            values = train[col].astype("string").fillna("unknown").astype(str)
            uniques = sorted(v for v in values.unique() if v != "unknown")
            maps[col] = {"unknown": 0, **{value: idx for idx, value in enumerate(uniques, start=1)}}
        return cls(
            numeric_features=numeric,
            categorical_features=categorical,
            medians=medians,
            category_maps=maps,
        )

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        for col in self.numeric_features:
            series = pd.to_numeric(frame[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            out[col] = series.fillna(self.medians.get(col, 0.0)).astype("float64")
        for col in self.categorical_features:
            values = frame[col].astype("string").fillna("unknown").astype(str)
            mapping = self.category_maps.get(col, {"unknown": 0})
            out[col] = values.map(mapping).fillna(0).astype("int32")
        return out[self.feature_names]

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "medians": self.medians,
            "category_maps": self.category_maps,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Preprocessor:
        return cls(
            numeric_features=list(payload["numeric_features"]),
            categorical_features=list(payload["categorical_features"]),
            medians={k: float(v) for k, v in payload["medians"].items()},
            category_maps={
                k: {str(label): int(code) for label, code in mapping.items()}
                for k, mapping in payload["category_maps"].items()
            },
        )


def load_feature_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Feature table not found: {path}. Run pipelines/build_features.py")
    frame = pd.read_parquet(path)
    required = {TARGET, SPLIT, *ID_COLUMNS, *FEATURE_NAMES}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Feature table is missing columns: {sorted(missing)}")
    if frame[TARGET].isna().any():
        raise ValueError("Target contains nulls")
    if not set(frame[SPLIT].unique()).issubset({"train", "valid", "test"}):
        raise ValueError("Unexpected split labels")
    return frame


def split_frames(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = frame[frame[SPLIT] == "train"].copy()
    valid = frame[frame[SPLIT] == "valid"].copy()
    test = frame[frame[SPLIT] == "test"].copy()
    if train.empty or valid.empty or test.empty:
        raise ValueError(
            f"Need non-empty train/valid/test; got {len(train)}/{len(valid)}/{len(test)}"
        )
    return train, valid, test


def best_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.nanargmax(f1))])


def expected_calibration_error(
    y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10
) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.clip(np.digitize(probabilities, bins[1:-1]), 0, n_bins - 1)
    total = len(y_true)
    error = 0.0
    for index in range(n_bins):
        mask = indices == index
        if not np.any(mask):
            continue
        gap = abs(float(probabilities[mask].mean()) - float(y_true[mask].mean()))
        error += gap * (int(mask.sum()) / total)
    return float(error)


def binary_metrics(
    y_true: np.ndarray | pd.Series,
    probabilities: np.ndarray | pd.Series,
    *,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    predictions = (p >= threshold).astype(int)
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "base_rate": float(y.mean()),
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9))),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


def calibration_frame(
    y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    fraction_positive, mean_predicted = calibration_curve(
        y_true, probabilities, n_bins=n_bins, strategy="quantile"
    )
    return pd.DataFrame(
        {"mean_predicted_probability": mean_predicted, "observed_rate": fraction_positive}
    )


def roc_frame(y_true: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds})


def pr_frame(y_true: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    return pd.DataFrame(
        {
            "precision": precision[:-1],
            "recall": recall[:-1],
            "threshold": thresholds,
        }
    )


def train_catboost(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    preprocessor: Preprocessor,
    *,
    seed: int = 42,
    iterations: int = 700,
) -> Any:
    from catboost import CatBoostClassifier

    model = CatBoostClassifier(
        iterations=iterations,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=6.0,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=seed,
        auto_class_weights="Balanced",
        od_type="Iter",
        od_wait=60,
        verbose=False,
        thread_count=-1,
        allow_writing_files=False,
    )
    model.fit(
        preprocessor.transform(train),
        train[TARGET].to_numpy(),
        cat_features=preprocessor.categorical_indices,
        eval_set=(preprocessor.transform(valid), valid[TARGET].to_numpy()),
        use_best_model=True,
    )
    return model


def train_lightgbm(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    preprocessor: Preprocessor,
    *,
    seed: int = 42,
    n_estimators: int = 900,
) -> Any:
    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        preprocessor.transform(train),
        train[TARGET].to_numpy(),
        eval_set=[(preprocessor.transform(valid), valid[TARGET].to_numpy())],
        eval_metric="auc",
        categorical_feature=preprocessor.categorical_indices,
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    return model


def predict_proba(model: Any, frame: pd.DataFrame, preprocessor: Preprocessor) -> np.ndarray:
    probabilities = model.predict_proba(preprocessor.transform(frame))
    return np.asarray(probabilities)[:, 1]


def feature_importance_frame(model: Any, feature_names: list[str]) -> pd.DataFrame:
    if hasattr(model, "get_feature_importance"):
        values = model.get_feature_importance()
    else:
        values = model.feature_importances_
    frame = pd.DataFrame({"feature": feature_names, "importance": np.asarray(values, dtype=float)})
    total = frame["importance"].sum()
    if total > 0:
        frame["importance_share"] = frame["importance"] / total
    else:
        frame["importance_share"] = 0.0
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def save_curve_plots(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    output_dir: Path,
    *,
    prefix: str,
) -> dict[str, str]:
    ensure_dir(output_dir)
    paths: dict[str, str] = {}

    roc = roc_frame(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(roc["fpr"], roc["tpr"], label=f"AUC={roc_auc_score(y_true, probabilities):.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve — test snapshot")
    ax.legend(loc="lower right")
    roc_path = output_dir / f"{prefix}_roc.csv"
    roc.to_csv(roc_path, index=False)
    png = output_dir / f"{prefix}_roc.png"
    fig.tight_layout()
    fig.savefig(png, dpi=140)
    plt.close(fig)
    paths["roc_csv"] = str(roc_path)
    paths["roc_png"] = str(png)

    pr = pr_frame(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        pr["recall"],
        pr["precision"],
        label=f"AP={average_precision_score(y_true, probabilities):.3f}",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–recall curve — test snapshot")
    ax.legend(loc="upper right")
    pr_path = output_dir / f"{prefix}_pr.csv"
    pr.to_csv(pr_path, index=False)
    png = output_dir / f"{prefix}_pr.png"
    fig.tight_layout()
    fig.savefig(png, dpi=140)
    plt.close(fig)
    paths["pr_csv"] = str(pr_path)
    paths["pr_png"] = str(png)

    calibration = calibration_frame(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.plot(
        calibration["mean_predicted_probability"],
        calibration["observed_rate"],
        marker="o",
        label=f"ECE={expected_calibration_error(y_true, probabilities):.3f}",
    )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration — test snapshot")
    ax.legend(loc="upper left")
    cal_path = output_dir / f"{prefix}_calibration.csv"
    calibration.to_csv(cal_path, index=False)
    png = output_dir / f"{prefix}_calibration.png"
    fig.tight_layout()
    fig.savefig(png, dpi=140)
    plt.close(fig)
    paths["calibration_csv"] = str(cal_path)
    paths["calibration_png"] = str(png)
    return paths


def build_model_metadata(
    *,
    preprocessor: Preprocessor,
    metrics: dict[str, Any],
    params: dict[str, Any],
    threshold: float,
    feature_importance: pd.DataFrame,
    mlflow_run_id: str | None,
    model_name: str,
) -> dict[str, Any]:
    return {
        "model_name": model_name,
        "model_version": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "target": TARGET,
        "feature_names": preprocessor.feature_names,
        "numeric_features": preprocessor.numeric_features,
        "categorical_features": preprocessor.categorical_features,
        "categorical_indices": preprocessor.categorical_indices,
        "medians": preprocessor.medians,
        "category_maps": preprocessor.category_maps,
        "decision_threshold": threshold,
        "metrics": metrics,
        "params": params,
        "mlflow_run_id": mlflow_run_id,
        "feature_importance": feature_importance.to_dict(orient="records"),
    }


def save_metadata(path: Path, metadata: dict[str, Any]) -> None:
    write_json(path, metadata)


def read_metadata(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload  # type: ignore[no-any-return]
