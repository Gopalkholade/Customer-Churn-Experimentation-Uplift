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


class FailingExplainer(DummyExplainer):
    def predict_proba(self, raw_features):
        raise ValueError("internal path /srv/secret/model.cbm")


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


def test_non_finite_features_are_rejected(client: TestClient):
    # httpx refuses to serialise NaN/Infinity itself, so post the raw JSON body
    # that a hostile client could send (Python's json parser accepts these tokens).
    for literal in ("NaN", "Infinity", "-Infinity"):
        response = client.post(
            "/predict",
            content=f'{{"n_events_7": {literal}}}',
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422, literal


def test_invalid_batch_is_rejected(client: TestClient):
    response = client.post("/predict/batch", json={"customers": []})
    assert response.status_code == 422


def test_batch_size_is_capped(client: TestClient):
    response = client.post("/predict/batch", json={"customers": [{"n_events_7": 1}] * 1001})
    assert response.status_code == 422


def test_oversized_identifiers_are_rejected(client: TestClient):
    response = client.post("/predict", json={"user_id": "x" * 129})
    assert response.status_code == 422


def test_negative_numeric_features_are_rejected(client: TestClient):
    response = client.post("/predict", json={"n_events_7": -1})
    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"user_id": "u1\nADMIN"},
        {"user_id": "u1\x00"},
        {"preferred_brand": "brand\r\nfake"},
        {"preferred_category": "cat\x7f"},
    ],
)
def test_control_chars_in_identifiers_are_rejected(client: TestClient, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_security_headers_are_present(client: TestClient):
    response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"


def test_model_service_validates_threshold():
    with pytest.raises(ValueError, match="decision_threshold"):
        ModelService(DummyExplainer(), threshold=1.5)  # type: ignore[arg-type]


def test_batch_prediction_uses_vectorised_explainer_when_available():
    class BatchExplainer(DummyExplainer):
        def __init__(self) -> None:
            self.batch_called = False

        def predict_and_explain_batch(self, raw_rows, *, top_k=8):
            self.batch_called = True
            return [
                (self.predict_proba(row), self.top_drivers(row, top_k=top_k)) for row in raw_rows
            ]

    explainer = BatchExplainer()
    app = create_app()
    app.state.service = ModelService(explainer)  # type: ignore[arg-type]
    response = TestClient(app).post(
        "/predict/batch",
        json={"customers": [{"user_id": "a", "n_events_7": 5}, {"user_id": "b", "n_events_7": 80}]},
    )
    assert response.status_code == 200
    assert explainer.batch_called is True
    assert len(response.json()["predictions"]) == 2


def test_risk_bands():
    assert _risk_band(0.1) == "low"
    assert _risk_band(0.5) == "medium"
    assert _risk_band(0.9) == "high"


def test_model_service_threshold_comes_from_metadata_or_override():
    assert ModelService(DummyExplainer()).threshold == pytest.approx(0.4)  # type: ignore[arg-type]
    overridden = ModelService(DummyExplainer(), threshold=0.2)  # type: ignore[arg-type]
    assert overridden.threshold == pytest.approx(0.2)


def test_risk_bands_align_with_model_threshold():
    # A customer cannot be "low" risk and predicted churn at the same time.
    assert _risk_band(0.10, 0.131) == "low"
    assert _risk_band(0.20, 0.131) == "medium"
    assert _risk_band(0.60, 0.131) == "high"
    assert _risk_band(0.35, 0.4) == "low"
    assert _risk_band(0.50, 0.4) == "medium"
    assert _risk_band(0.90, 0.4) == "high"


def test_model_unavailable_does_not_leak_paths(monkeypatch):
    app = create_app()

    def unavailable():
        raise FileNotFoundError("/srv/secret/model.cbm")

    monkeypatch.setattr("churn.serving.api._load_default_service", unavailable)
    with TestClient(app) as test_client:
        response = test_client.post("/predict", json={"n_events_7": 1})

    assert response.status_code == 503
    assert response.json() == {"detail": "Model unavailable"}
    assert "secret" not in response.text


def test_prediction_errors_do_not_leak_details():
    app = create_app()
    app.state.service = ModelService(FailingExplainer())  # type: ignore[arg-type]
    response = TestClient(app).post("/predict", json={"n_events_7": 1})

    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed"}
    assert "secret" not in response.text
