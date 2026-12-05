"""Phase 3 — train CatBoost + LightGBM, track with MLflow and explain with SHAP.

Run inside Docker:
    python pipelines/train_models.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from churn.config import get_settings
from churn.explain import ChurnExplainer
from churn.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from churn.io import ensure_dir, write_json
from churn.modeling import (
    FEATURE_NAMES,
    TARGET,
    Preprocessor,
    best_threshold,
    binary_metrics,
    build_model_metadata,
    feature_importance_frame,
    load_feature_frame,
    predict_proba,
    save_curve_plots,
    split_frames,
    train_catboost,
    train_lightgbm,
)

LOGGER = logging.getLogger("train_models")


def _metrics_table(results: dict[str, dict[str, dict[str, float | int]]]) -> pd.DataFrame:
    rows = []
    for model_name, splits in results.items():
        for split_name, metrics in splits.items():
            row = {"model": model_name, "split": split_name}
            row.update(metrics)
            rows.append(row)
    return pd.DataFrame(rows)


def _save_test_predictions(
    test: pd.DataFrame,
    probabilities: dict[str, np.ndarray],
    thresholds: dict[str, float],
    path: Path,
) -> None:
    frame = test[["snapshot_date", "user_id", TARGET]].copy().reset_index(drop=True)
    for model_name, values in probabilities.items():
        frame[f"prob_{model_name}"] = values
        frame[f"pred_{model_name}"] = (values >= thresholds[model_name]).astype(int)
    ensure_dir(path.parent)
    frame.to_parquet(path, index=False)


def _example_customers(
    test: pd.DataFrame,
    probabilities: np.ndarray,
    explainer: ChurnExplainer,
    output_dir: Path,
) -> list[dict[str, Any]]:
    ensure_dir(output_dir)
    opened = test.reset_index(drop=True).copy()
    opened["_probability"] = probabilities
    selected: list[tuple[str, pd.Series]] = []
    selected.append(("highest_risk", opened.sort_values("_probability", ascending=False).iloc[0]))
    selected.append(("lowest_risk", opened.sort_values("_probability", ascending=True).iloc[0]))
    churned = opened[opened[TARGET] == 1].sort_values("_probability", ascending=False)
    if not churned.empty:
        selected.append(("actual_churn_high_risk", churned.iloc[0]))

    payload: list[dict[str, Any]] = []
    for label, row in selected:
        raw = row.to_dict()
        drivers = explainer.top_drivers(raw, top_k=8)
        probability = explainer.predict_proba(raw)
        waterfall = output_dir / f"shap_waterfall_{label}.png"
        explainer.plot_waterfall(raw, waterfall)
        payload.append(
            {
                "case": label,
                "user_id": int(row["user_id"]),
                "snapshot_date": str(row["snapshot_date"]),
                "actual_churn": int(row[TARGET]),
                "churn_probability": probability,
                "drivers": drivers,
                "waterfall_png": str(waterfall),
            }
        )
    return payload


def _log_mlflow(
    *,
    tracking_uri: str,
    experiment: str,
    registered_model_name: str,
    model_name: str,
    model: Any,
    params: dict[str, Any],
    valid_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    artifacts: list[Path],
    schema: dict[str, Any],
) -> str:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"{model_name}-churn") as run:
        mlflow.log_params(params)
        mlflow.log_metrics({f"valid_{k}": float(v) for k, v in valid_metrics.items()})
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in test_metrics.items()})
        mlflow.set_tags(
            {
                "dataset": "REES46 cosmetics events",
                "target": "no purchase in next 30 days",
                "model_family": model_name,
                "leakage_guard": "point-in-time snapshots",
            }
        )
        for path in artifacts:
            if path.exists():
                mlflow.log_artifact(str(path))
        mlflow.log_dict(schema, "feature_schema.json")
        model_path = "model"
        if model_name == "catboost":
            import mlflow.catboost

            mlflow.catboost.log_model(
                model,
                artifact_path=model_path,
                registered_model_name=registered_model_name,
            )
        else:
            import mlflow.lightgbm

            mlflow.lightgbm.log_model(model, artifact_path=model_path)
        return run.info.run_id


def run(*, use_mlflow: bool = True, shap_sample: int = 2000) -> dict[str, Any]:
    settings = get_settings()
    artifact_dir = settings.artifact_dir
    model_dir = artifact_dir / "models"
    metrics_dir = artifact_dir / "metrics"
    shap_dir = artifact_dir / "shap"
    for directory in (model_dir, metrics_dir, shap_dir):
        ensure_dir(directory)

    frame = load_feature_frame(settings.features_path)
    train, valid, test = split_frames(frame)
    LOGGER.info("Rows train/valid/test = %s/%s/%s", len(train), len(valid), len(test))
    LOGGER.info(
        "Churn rate train/valid/test = %.4f/%.4f/%.4f",
        train[TARGET].mean(),
        valid[TARGET].mean(),
        test[TARGET].mean(),
    )

    preprocessor = Preprocessor.fit(train)
    valid_target = valid[TARGET].to_numpy()
    test_target = test[TARGET].to_numpy()

    models: dict[str, Any] = {}
    params: dict[str, dict[str, Any]] = {}
    valid_probabilities: dict[str, np.ndarray] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    results: dict[str, dict[str, dict[str, float | int]]] = {}

    LOGGER.info("Training CatBoost")
    catboost_model = train_catboost(train, valid, preprocessor, seed=settings.seed)
    models["catboost"] = catboost_model
    params["catboost"] = {
        "iterations": int(catboost_model.get_best_iteration()) + 1,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 6.0,
        "auto_class_weights": "Balanced",
        "seed": settings.seed,
    }
    valid_probabilities["catboost"] = predict_proba(catboost_model, valid, preprocessor)
    test_probabilities["catboost"] = predict_proba(catboost_model, test, preprocessor)
    thresholds["catboost"] = best_threshold(valid_target, valid_probabilities["catboost"])
    results["catboost"] = {
        "valid": binary_metrics(valid_target, valid_probabilities["catboost"], threshold=0.5),
        "valid_tuned": binary_metrics(
            valid_target, valid_probabilities["catboost"], threshold=thresholds["catboost"]
        ),
        "test": binary_metrics(test_target, test_probabilities["catboost"], threshold=0.5),
        "test_tuned": binary_metrics(
            test_target, test_probabilities["catboost"], threshold=thresholds["catboost"]
        ),
    }
    catboost_model.save_model(str(model_dir / "catboost_churn.cbm"))

    LOGGER.info("Training LightGBM")
    lightgbm_model = train_lightgbm(train, valid, preprocessor, seed=settings.seed)
    models["lightgbm"] = lightgbm_model
    params["lightgbm"] = {
        "n_estimators": int(lightgbm_model.best_iteration_ or lightgbm_model.n_estimators),
        "learning_rate": 0.05,
        "num_leaves": 63,
        "class_weight": "balanced",
        "seed": settings.seed,
    }
    valid_probabilities["lightgbm"] = predict_proba(lightgbm_model, valid, preprocessor)
    test_probabilities["lightgbm"] = predict_proba(lightgbm_model, test, preprocessor)
    thresholds["lightgbm"] = best_threshold(valid_target, valid_probabilities["lightgbm"])
    results["lightgbm"] = {
        "valid": binary_metrics(valid_target, valid_probabilities["lightgbm"], threshold=0.5),
        "valid_tuned": binary_metrics(
            valid_target, valid_probabilities["lightgbm"], threshold=thresholds["lightgbm"]
        ),
        "test": binary_metrics(test_target, test_probabilities["lightgbm"], threshold=0.5),
        "test_tuned": binary_metrics(
            test_target, test_probabilities["lightgbm"], threshold=thresholds["lightgbm"]
        ),
    }
    lightgbm_model.booster_.save_model(str(model_dir / "lightgbm_churn.txt"))

    table = _metrics_table(results)
    table.to_csv(metrics_dir / "metrics_table.csv", index=False)
    write_json(metrics_dir / "model_metrics.json", results)
    write_json(
        metrics_dir / "thresholds.json",
        {
            "catboost": thresholds["catboost"],
            "lightgbm": thresholds["lightgbm"],
            "selection": "max F1 on the validation snapshot (2020-01-01)",
        },
    )

    curve_artifacts: list[Path] = []
    for model_name, probabilities in test_probabilities.items():
        paths = save_curve_plots(test_target, probabilities, metrics_dir, prefix=model_name)
        curve_artifacts.extend(Path(p) for p in paths.values())

    _save_test_predictions(
        test,
        test_probabilities,
        thresholds,
        metrics_dir / "test_predictions.parquet",
    )

    importance = {
        model_name: feature_importance_frame(model, FEATURE_NAMES)
        for model_name, model in models.items()
    }
    for model_name, frame_importance in importance.items():
        frame_importance.to_csv(metrics_dir / f"feature_importance_{model_name}.csv", index=False)

    run_ids: dict[str, str] = {}
    if use_mlflow:
        for model_name, model in models.items():
            try:
                run_ids[model_name] = _log_mlflow(
                    tracking_uri=settings.mlflow_tracking_uri,
                    experiment=settings.mlflow_experiment,
                    registered_model_name=settings.mlflow_registered_model,
                    model_name=model_name,
                    model=model,
                    params=params[model_name],
                    valid_metrics=results[model_name]["valid_tuned"],
                    test_metrics=results[model_name]["test_tuned"],
                    artifacts=curve_artifacts,
                    schema={"features": FEATURE_NAMES, "categorical": list(CATEGORICAL_FEATURES)},
                )
            except Exception as exc:  # pragma: no cover - depends on MLflow backend availability
                LOGGER.warning("MLflow logging failed for %s: %s", model_name, exc)
                run_ids[model_name] = ""
        write_json(metrics_dir / "mlflow_run_ids.json", run_ids)

    metadata = build_model_metadata(
        preprocessor=preprocessor,
        metrics={"catboost": results["catboost"], "lightgbm": results["lightgbm"]},
        params={"catboost": params["catboost"], "lightgbm": params["lightgbm"]},
        threshold=thresholds["catboost"],
        feature_importance=importance["catboost"],
        mlflow_run_id=run_ids.get("catboost") or None,
        model_name="catboost",
    )
    metadata["feature_list"] = FEATURE_NAMES
    metadata["numeric_features"] = list(NUMERIC_FEATURES)
    metadata["categorical_features"] = list(CATEGORICAL_FEATURES)
    metadata["dataset"] = "REES46 cosmetics events (5 months, Oct 2019–Feb 2020)"
    metadata["label_definition"] = (
        "churn=1 when a customer active in the prior 60 days has no purchase event "
        "during the 30-day label horizon"
    )
    write_json(model_dir / "feature_metadata.json", metadata)

    # SHAP on the CatBoost model: global drivers + individual customers.
    explainer = ChurnExplainer.load(
        model_dir / "catboost_churn.cbm", model_dir / "feature_metadata.json"
    )
    shap_paths = explainer.plot_global(test, shap_dir, sample_size=shap_sample, seed=settings.seed)
    examples = _example_customers(test, test_probabilities["catboost"], explainer, shap_dir)
    write_json(shap_dir / "example_customers.json", examples)
    metadata["shap_artifacts"] = shap_paths
    metadata["example_customers"] = examples
    write_json(model_dir / "feature_metadata.json", metadata)
    write_json(
        model_dir / "lightgbm_metadata.json",
        {
            "model_name": "lightgbm",
            "metrics": results["lightgbm"],
            "threshold": thresholds["lightgbm"],
            "mlflow_run_id": run_ids.get("lightgbm"),
            "feature_importance": importance["lightgbm"].to_dict(orient="records"),
            "feature_names": FEATURE_NAMES,
        },
    )
    write_json(
        model_dir / "catboost_metadata.json",
        {
            "model_name": "catboost",
            "metrics": results["catboost"],
            "threshold": thresholds["catboost"],
            "mlflow_run_id": run_ids.get("catboost"),
            "feature_importance": importance["catboost"].to_dict(orient="records"),
            "feature_names": FEATURE_NAMES,
        },
    )

    summary = {
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "churn_rate": {
            "train": float(train[TARGET].mean()),
            "valid": float(valid[TARGET].mean()),
            "test": float(test[TARGET].mean()),
        },
        "thresholds": thresholds,
        "mlflow_run_ids": run_ids,
        "best_model": "catboost",
        "test_metrics": {name: results[name]["test_tuned"] for name in results},
        "shap": shap_paths,
        "examples": examples,
    }
    write_json(artifact_dir / "training_summary.json", summary)
    LOGGER.info("Training complete. Test metrics: %s", summary["test_metrics"])
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--shap-sample", type=int, default=2000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(use_mlflow=not args.no_mlflow, shap_sample=args.shap_sample)
    return 0


if __name__ == "__main__":
    sys.exit(main())
