"""API contract tests with an injected deterministic model service."""

from __future__ import annotations

from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from churn.serving.api import ModelService, _risk_band, create_app


class DummyExplainer:
    metadata: ClassVar[dict] = {
        "decision_threshold": 0.4,
        "model_name": "dummy",
        "model_version": "test-1",
    }
    feature_names: ClassVar[list[str]] = ["n_events_7", "monetary_30", "preferred_brand"]

    def predict_proba(self, raw_features):
        base = float(raw_features.get("n_events_7") or 0.0)
        return min(1.0, max(0.0, 0.1 + base / 100.0))

    def top_drivers(self, raw_features, top_k=8):
        return [
            {
                "feature": "n_events_7",
                "value": float(raw_features.get("n_events_7") or 0.0),
                "shap_value": 0.25,
                "direction": "increases_churn",
            },
            {
                "feature": "monetary_30",
                "value": float(raw_features.get("monetary_30") or 0.0),
                "shap_value": -0.1,
                "direction": "decreases_churn",
            },
        ][:top_k]


@pytest.fixture()
def client() -> TestClient:
    app = create_app()
    app.state.service = ModelService(DummyExplainer())  # type: ignore[arg-type]
    return TestClient(app)


def test_health_reports_loaded_model(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["model_name"] == "dummy"
    assert payload["feature_count"] == 3


def test_predict_returns_probability_and_drivers(client: TestClient):
    response = client.post(
        "/predict",
        json={"user_id": "u1", "n_events_7": 20, "monetary_30": 120.0},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["user_id"] == "u1"
    assert payload["churn_probability"] == pytest.approx(0.3)
    assert payload["predicted_churn"] is False
    assert payload["risk_band"] == "low"
    assert payload["threshold"] == pytest.approx(0.4)
    assert len(payload["drivers"]) == 2
    assert payload["drivers"][0]["direction"] == "increases_churn"


def test_predict_high_risk(client: TestClient):
    response = client.post("/predict", json={"n_events_7": 95})
    payload = response.json()
    assert payload["churn_probability"] >= 0.9
    assert payload["predicted_churn"] is True
    assert payload["risk_band"] == "high"


def test_batch_prediction(client: TestClient):
    response = client.post(
        "/predict/batch",
        json={"customers": [{"n_events_7": 1}, {"n_events_7": 90}]},
    )
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == 2
    assert predictions[0]["churn_probability"] < predictions[1]["churn_probability"]


def test_unknown_fields_are_rejected(client: TestClient):
    response = client.post("/predict", json={"n_events_7": 1, "made_up_feature": 5})
    assert response.status_code == 422


def test_invalid_batch_is_rejected(client: TestClient):
    response = client.post("/predict/batch", json={"customers": []})
    assert response.status_code == 422


def test_risk_bands():
    assert _risk_band(0.1) == "low"
    assert _risk_band(0.5) == "medium"
    assert _risk_band(0.9) == "high"
