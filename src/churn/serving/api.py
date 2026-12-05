"""Containerised churn scoring API with SHAP drivers."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from churn import __version__
from churn.config import get_settings
from churn.explain import ChurnExplainer

LOGGER = logging.getLogger(__name__)


class CustomerFeatures(BaseModel):
    """Partial customer feature payload; omitted values are imputed from training medians."""

    model_config = ConfigDict(extra="forbid")

    user_id: str | None = Field(default=None, description="Optional customer identifier")

    n_events_7: float | None = None
    n_events_14: float | None = None
    n_events_30: float | None = None
    n_events_60: float | None = None
    n_views_7: float | None = None
    n_views_30: float | None = None
    n_views_60: float | None = None
    n_carts_7: float | None = None
    n_carts_30: float | None = None
    n_carts_60: float | None = None
    n_purchases_7: float | None = None
    n_purchases_30: float | None = None
    n_purchases_60: float | None = None
    n_removes_30: float | None = None
    monetary_7: float | None = None
    monetary_30: float | None = None
    monetary_60: float | None = None
    avg_purchase_value_30: float | None = None
    max_purchase_value_60: float | None = None
    n_sessions_7: float | None = None
    n_sessions_30: float | None = None
    n_sessions_60: float | None = None
    avg_events_per_session_30: float | None = None
    max_events_per_session_60: float | None = None
    avg_session_duration_min_30: float | None = None
    max_session_duration_min_60: float | None = None
    unique_products_30: float | None = None
    unique_products_60: float | None = None
    unique_categories_30: float | None = None
    unique_brands_60: float | None = None
    n_active_days_7: float | None = None
    n_active_days_30: float | None = None
    n_active_days_60: float | None = None
    n_purchase_days_30: float | None = None
    n_purchase_days_60: float | None = None
    days_since_last_event: float | None = None
    days_since_last_purchase: float | None = None
    days_since_first_event: float | None = None
    days_since_first_purchase: float | None = None
    avg_daily_events_7: float | None = None
    avg_daily_events_30: float | None = None
    events_trend_7_30: float | None = None
    purchases_trend_7_30: float | None = None
    cart_view_ratio_30: float | None = None
    purchase_cart_ratio_30: float | None = None
    purchase_share_30: float | None = None
    weekend_event_share_30: float | None = None
    monetary_per_active_day_30: float | None = None
    avg_price_30: float | None = None
    max_price_30: float | None = None
    preferred_category: str | None = None
    preferred_brand: str | None = None


class Driver(BaseModel):
    feature: str
    value: float | int | str | None
    shap_value: float
    direction: Literal["increases_churn", "decreases_churn"]


class PredictionResponse(BaseModel):
    user_id: str | None
    churn_probability: float = Field(ge=0.0, le=1.0)
    predicted_churn: bool
    risk_band: Literal["low", "medium", "high"]
    threshold: float
    model_name: str
    model_version: str
    drivers: list[Driver]


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
    feature_count: int | None = None
    api_version: str


class ModelService:
    """Thin wrapper so tests can inject a deterministic fake."""

    def __init__(self, explainer: ChurnExplainer) -> None:
        self.explainer = explainer
        self.threshold = float(explainer.metadata.get("decision_threshold", 0.5))
        self.model_name = str(explainer.metadata.get("model_name", "catboost"))
        self.model_version = str(explainer.metadata.get("model_version", "unknown"))

    def predict(self, payload: CustomerFeatures) -> PredictionResponse:
        raw = payload.model_dump(exclude_none=True)
        probability = self.explainer.predict_proba(raw)
        drivers = [Driver(**driver) for driver in self.explainer.top_drivers(raw, top_k=8)]
        return PredictionResponse(
            user_id=payload.user_id,
            churn_probability=probability,
            predicted_churn=probability >= self.threshold,
            risk_band=_risk_band(probability),
            threshold=self.threshold,
            model_name=self.model_name,
            model_version=self.model_version,
            drivers=drivers,
        )


def _risk_band(probability: float) -> Literal["low", "medium", "high"]:
    if probability < 1 / 3:
        return "low"
    if probability < 2 / 3:
        return "medium"
    return "high"


@lru_cache(maxsize=1)
def _load_default_service() -> ModelService:
    settings = get_settings()
    assert settings.model_path is not None and settings.metadata_path is not None
    if not settings.model_path.exists() or not settings.metadata_path.exists():
        raise FileNotFoundError(
            f"Model artifacts missing: {settings.model_path} / {settings.metadata_path}"
        )
    explainer = ChurnExplainer.load(settings.model_path, settings.metadata_path)
    return ModelService(explainer)


def get_service(request: Request) -> ModelService:
    service = getattr(request.app.state, "service", None)
    if service is not None:
        return service  # type: ignore[no-any-return]
    try:
        service = _load_default_service()
    except Exception as exc:  # pragma: no cover - depends on artifacts
        raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}") from exc
    request.app.state.service = service
    return service


def create_app() -> FastAPI:
    app = FastAPI(
        title="Customer Churn Uplift API",
        version=__version__,
        description="Churn probability plus SHAP drivers for the REES46 cosmetics model.",
    )
    app.state.service = None

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {"docs": "/docs", "health": "/health", "predict": "/predict"}

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        service = getattr(request.app.state, "service", None)
        if service is None:
            try:
                service = _load_default_service()
                request.app.state.service = service
            except Exception:
                return HealthResponse(
                    status="degraded",
                    model_loaded=False,
                    api_version=__version__,
                )
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=service.model_name,
            model_version=service.model_version,
            feature_count=len(service.explainer.feature_names),
            api_version=__version__,
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: CustomerFeatures, request: Request) -> PredictionResponse:
        service = get_service(request)
        try:
            return service.predict(payload)
        except Exception as exc:
            LOGGER.exception("Prediction failed")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(payload: BatchRequest, request: Request) -> BatchResponse:
        service = get_service(request)
        try:
            return BatchResponse(predictions=[service.predict(item) for item in payload.customers])
        except Exception as exc:
            LOGGER.exception("Batch prediction failed")
            raise HTTPException(status_code=500, detail=f"Batch prediction failed: {exc}") from exc

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    settings = get_settings()
    uvicorn.run("churn.serving.api:app", host="0.0.0.0", port=8000)
