"""SHAP-based global and individual churn explanations."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from churn.io import ensure_dir
from churn.modeling import Preprocessor, predict_proba, read_metadata

LOGGER = logging.getLogger(__name__)


def _positive_class_values(values: Any) -> np.ndarray:
    if isinstance(values, list):
        values = values[1]
    array = np.asarray(values)
    if array.ndim == 3:
        array = array[:, :, 1]
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return array


class ChurnExplainer:
    """Load a persisted CatBoost model and produce SHAP drivers for a customer."""

    def __init__(
        self,
        model: Any,
        preprocessor: Preprocessor,
        metadata: dict[str, Any],
    ) -> None:
        self.model = model
        self.preprocessor = preprocessor
        self.metadata = metadata
        self.explainer = shap.TreeExplainer(model)
        self.feature_names = preprocessor.feature_names

    @classmethod
    def load(cls, model_path: Path, metadata_path: Path) -> ChurnExplainer:
        from catboost import CatBoostClassifier

        metadata = read_metadata(metadata_path)
        model = CatBoostClassifier()
        model.load_model(str(model_path))
        preprocessor = Preprocessor.from_dict(metadata)
        return cls(model=model, preprocessor=preprocessor, metadata=metadata)

    def default_features(self) -> dict[str, Any]:
        features: dict[str, Any] = {
            name: self.preprocessor.medians.get(name, 0.0)
            for name in self.preprocessor.numeric_features
        }
        for name in self.preprocessor.categorical_features:
            features[name] = "unknown"
        return features

    def _prepared(self, raw_features: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
        merged = self.default_features()
        merged.update({k: v for k, v in raw_features.items() if k in self.feature_names})
        raw = pd.DataFrame([merged])
        return raw, self.preprocessor.transform(raw)

    def predict_proba(self, raw_features: dict[str, Any]) -> float:
        _, prepared = self._prepared(raw_features)
        probabilities = self.model.predict_proba(prepared)
        return float(np.asarray(probabilities)[0, 1])

    def shap_values(self, raw_features: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray, float]:
        raw, prepared = self._prepared(raw_features)
        values = _positive_class_values(self.explainer.shap_values(prepared))[0]
        base = self.explainer.expected_value
        if isinstance(base, list | np.ndarray):
            base = float(np.asarray(base).ravel()[-1])
        return raw, values, float(base)

    def top_drivers(self, raw_features: dict[str, Any], top_k: int = 8) -> list[dict[str, Any]]:
        raw, values, _ = self.shap_values(raw_features)
        rows = []
        for feature, value, contribution in zip(
            self.feature_names, raw.iloc[0], values, strict=True
        ):
            rows.append(
                {
                    "feature": feature,
                    "value": value.item() if hasattr(value, "item") else value,
                    "shap_value": float(contribution),
                    "direction": "increases_churn" if contribution > 0 else "decreases_churn",
                }
            )
        rows.sort(key=lambda row: abs(float(row["shap_value"])), reverse=True)
        return rows[:top_k]

    def global_importance(
        self, frame: pd.DataFrame, *, sample_size: int = 5000, seed: int = 42
    ) -> pd.DataFrame:
        sample = frame.sample(n=min(sample_size, len(frame)), random_state=seed)
        prepared = self.preprocessor.transform(sample)
        values = _positive_class_values(self.explainer.shap_values(prepared))
        importance = np.abs(values).mean(axis=0)
        result = pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": importance})
        total = result["mean_abs_shap"].sum()
        result["share"] = result["mean_abs_shap"] / total if total > 0 else 0.0
        return result.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    def plot_global(
        self,
        frame: pd.DataFrame,
        output_dir: Path,
        *,
        sample_size: int = 5000,
        seed: int = 42,
    ) -> dict[str, str]:
        ensure_dir(output_dir)
        sample = frame.sample(n=min(sample_size, len(frame)), random_state=seed)
        prepared = self.preprocessor.transform(sample)
        values = _positive_class_values(self.explainer.shap_values(prepared))

        paths: dict[str, str] = {}
        shap.summary_plot(
            values, prepared, feature_names=self.feature_names, show=False, plot_type="bar"
        )
        bar_path = output_dir / "shap_global_bar.png"
        plt.gcf().tight_layout()
        plt.savefig(bar_path, dpi=140, bbox_inches="tight")
        plt.close("all")
        paths["bar"] = str(bar_path)

        shap.summary_plot(values, prepared, feature_names=self.feature_names, show=False)
        beeswarm_path = output_dir / "shap_global_beeswarm.png"
        plt.gcf().tight_layout()
        plt.savefig(beeswarm_path, dpi=140, bbox_inches="tight")
        plt.close("all")
        paths["beeswarm"] = str(beeswarm_path)

        importance = self.global_importance(frame, sample_size=sample_size, seed=seed)
        csv_path = output_dir / "shap_global_importance.csv"
        importance.to_csv(csv_path, index=False)
        paths["importance_csv"] = str(csv_path)
        return paths

    def plot_waterfall(self, raw_features: dict[str, Any], output_path: Path) -> Path:
        ensure_dir(output_path.parent)
        _, prepared = self._prepared(raw_features)
        values = _positive_class_values(self.explainer.shap_values(prepared))[0]
        base = self.explainer.expected_value
        if isinstance(base, list | np.ndarray):
            base = float(np.asarray(base).ravel()[-1])
        explanation = shap.Explanation(
            values=values,
            base_values=float(base),
            data=prepared.iloc[0].to_numpy(),
            feature_names=self.feature_names,
        )
        shap.plots.waterfall(explanation, show=False, max_display=12)
        plt.gcf().tight_layout()
        plt.savefig(output_path, dpi=140, bbox_inches="tight")
        plt.close("all")
        return output_path


def explain_customer(
    model_path: Path,
    metadata_path: Path,
    raw_features: dict[str, Any],
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    """Convenience function used by notebooks, evals and the API."""

    explainer = ChurnExplainer.load(model_path, metadata_path)
    probability = explainer.predict_proba(raw_features)
    threshold = float(explainer.metadata.get("decision_threshold", 0.5))
    return {
        "churn_probability": probability,
        "predicted_churn": probability >= threshold,
        "threshold": threshold,
        "drivers": explainer.top_drivers(raw_features, top_k=top_k),
    }


def explain_frame(
    explainer: ChurnExplainer, frame: pd.DataFrame, *, top_k: int = 8
) -> list[dict[str, Any]]:
    results = []
    for _, row in frame.iterrows():
        raw = row.to_dict()
        results.append(
            {
                "user_id": raw.get("user_id"),
                "churn_probability": explainer.predict_proba(raw),
                "drivers": explainer.top_drivers(raw, top_k=top_k),
            }
        )
    return results


def predict_frame(model: Any, preprocessor: Preprocessor, frame: pd.DataFrame) -> np.ndarray:
    return predict_proba(model, frame, preprocessor)
