"""Persisted-model explainability: load, global SHAP and per-customer drivers."""

from __future__ import annotations

import numpy as np
import pytest

from churn.explain import ChurnExplainer, explain_customer, explain_frame, predict_frame
from churn.io import write_json
from churn.modeling import (
    FEATURE_NAMES,
    TARGET,
    Preprocessor,
    build_model_metadata,
    feature_importance_frame,
    train_catboost,
)
from tests.test_modeling import _synthetic_frame  # type: ignore[import-not-found]

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def persisted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("explain")
    train = _synthetic_frame(300, seed=21)
    valid = _synthetic_frame(120, seed=22)
    test = _synthetic_frame(120, seed=23)
    pre = Preprocessor.fit(train)
    model = train_catboost(train, valid, pre, seed=5, iterations=35)
    model_path = tmp / "catboost_churn.cbm"
    metadata_path = tmp / "feature_metadata.json"
    model.save_model(str(model_path))
    metadata = build_model_metadata(
        preprocessor=pre,
        metrics={"test": {"roc_auc": 0.7}},
        params={"iterations": 35},
        threshold=0.5,
        feature_importance=feature_importance_frame(model, FEATURE_NAMES),
        mlflow_run_id=None,
        model_name="catboost",
    )
    write_json(metadata_path, metadata)
    return model_path, metadata_path, test, model, pre


def test_load_and_explain_customer(persisted):
    model_path, metadata_path, test, _, _ = persisted
    raw = test.iloc[0].drop(labels=[TARGET]).to_dict()
    result = explain_customer(model_path, metadata_path, raw, top_k=6)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["predicted_churn"] in (True, False)
    assert len(result["drivers"]) == 6
    assert len({d["feature"] for d in result["drivers"]}) == 6


def test_explainer_helpers(persisted):
    model_path, metadata_path, test, model, pre = persisted
    explainer = ChurnExplainer.load(model_path, metadata_path)
    assert explainer.feature_names == FEATURE_NAMES
    defaults = explainer.default_features()
    assert set(defaults) == set(FEATURE_NAMES)

    explanation = explain_frame(explainer, test.head(2), top_k=3)
    assert len(explanation) == 2
    assert all(len(item["drivers"]) == 3 for item in explanation)

    probabilities = predict_frame(model, pre, test)
    assert probabilities.shape == (len(test),)
    assert np.isfinite(probabilities).all()


def test_explainer_sanitises_non_finite_values_and_matches_batch(persisted):
    import json

    model_path, metadata_path, test, _, _ = persisted
    explainer = ChurnExplainer.load(model_path, metadata_path)

    row_with_nan = test.iloc[0].drop(labels=[TARGET]).to_dict()
    row_with_nan["avg_purchase_value_30"] = float("nan")
    row_with_nan["avg_price_30"] = float("inf")
    row_with_nan["preferred_brand"] = None

    prob_single, drivers_single = explainer.predict_and_explain(row_with_nan, top_k=52)
    json.dumps({"p": prob_single, "drivers": drivers_single}, allow_nan=False)

    other = test.iloc[1].drop(labels=[TARGET]).to_dict()
    batch = explainer.predict_and_explain_batch([row_with_nan, other], top_k=8)
    assert len(batch) == 2
    assert batch[0][0] == pytest.approx(prob_single)
    assert [d["feature"] for d in batch[0][1]] == [d["feature"] for d in drivers_single[:8]]
