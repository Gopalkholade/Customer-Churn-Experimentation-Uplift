"""Containerised churn scoring API with SHAP drivers."""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from churn import __version__
from churn.config import get_settings
from churn.explain import ChurnExplainer

LOGGER = logging.getLogger(__name__)


def _reject_control_chars(value: str | None) -> str | None:
    if value is not None and any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("control characters are not permitted")
    return value


NonNegativeFloat = Annotated[float, Field(ge=0.0)]
SafeIdentifier = Annotated[
    str | None, Field(default=None, max_length=128), AfterValidator(_reject_control_chars)
]


class CustomerFeatures(BaseModel):
    """Partial customer feature payload; omitted values are imputed from training medians."""

    # Reject unknown keys and non-finite values (NaN/Infinity) before they reach the model.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    user_id: SafeIdentifier = Field(default=None, description="Optional customer ID")

    n_events_7: NonNegativeFloat | None = None
    n_events_14: NonNegativeFloat | None = None
    n_events_30: NonNegativeFloat | None = None
    n_events_60: NonNegativeFloat | None = None
    n_views_7: NonNegativeFloat | None = None
    n_views_30: NonNegativeFloat | None = None
    n_views_60: NonNegativeFloat | None = None
    n_carts_7: NonNegativeFloat | None = None
    n_carts_30: NonNegativeFloat | None = None
    n_carts_60: NonNegativeFloat | None = None
    n_purchases_7: NonNegativeFloat | None = None
    n_purchases_30: NonNegativeFloat | None = None
    n_purchases_60: NonNegativeFloat | None = None
    n_removes_30: NonNegativeFloat | None = None
    monetary_7: NonNegativeFloat | None = None
    monetary_30: NonNegativeFloat | None = None
    monetary_60: NonNegativeFloat | None = None
    avg_purchase_value_30: NonNegativeFloat | None = None
    max_purchase_value_60: NonNegativeFloat | None = None
    n_sessions_7: NonNegativeFloat | None = None
    n_sessions_30: NonNegativeFloat | None = None
    n_sessions_60: NonNegativeFloat | None = None
    avg_events_per_session_30: NonNegativeFloat | None = None
    max_events_per_session_60: NonNegativeFloat | None = None
    avg_session_duration_min_30: NonNegativeFloat | None = None
    max_session_duration_min_60: NonNegativeFloat | None = None
    unique_products_30: NonNegativeFloat | None = None
    unique_products_60: NonNegativeFloat | None = None
    unique_categories_30: NonNegativeFloat | None = None
    unique_brands_60: NonNegativeFloat | None = None
    n_active_days_7: NonNegativeFloat | None = None
    n_active_days_30: NonNegativeFloat | None = None
    n_active_days_60: NonNegativeFloat | None = None
    n_purchase_days_30: NonNegativeFloat | None = None
    n_purchase_days_60: NonNegativeFloat | None = None
    days_since_last_event: NonNegativeFloat | None = None
    days_since_last_purchase: NonNegativeFloat | None = None
    days_since_first_event: NonNegativeFloat | None = None
    days_since_first_purchase: NonNegativeFloat | None = None
    avg_daily_events_7: NonNegativeFloat | None = None
    avg_daily_events_30: NonNegativeFloat | None = None
    events_trend_7_30: NonNegativeFloat | None = None
    purchases_trend_7_30: NonNegativeFloat | None = None
    cart_view_ratio_30: NonNegativeFloat | None = None
    purchase_cart_ratio_30: NonNegativeFloat | None = None
    purchase_share_30: NonNegativeFloat | None = None
    weekend_event_share_30: NonNegativeFloat | None = None
    monetary_per_active_day_30: NonNegativeFloat | None = None
    avg_price_30: NonNegativeFloat | None = None
    max_price_30: NonNegativeFloat | None = None
    preferred_category: SafeIdentifier = None
    preferred_brand: SafeIdentifier = None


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

    def __init__(self, explainer: ChurnExplainer, threshold: float | None = None) -> None:
        self.explainer = explainer
        metadata_threshold = float(explainer.metadata.get("decision_threshold", 0.5))
        resolved = float(threshold) if threshold is not None else metadata_threshold
        if not math.isfinite(resolved) or not 0.0 < resolved < 1.0:
            raise ValueError("decision_threshold must be finite and in (0, 1)")
        self.threshold = resolved
        self.model_name = str(explainer.metadata.get("model_name", "catboost"))
        self.model_version = str(explainer.metadata.get("model_version", "unknown"))

    def _build_response(
        self,
        user_id: str | None,
        probability: float,
        raw_drivers: list[dict[str, Any]],
    ) -> PredictionResponse:
        bounded = min(1.0, max(0.0, float(probability)))
        drivers = [Driver(**driver) for driver in raw_drivers]
        return PredictionResponse(
            user_id=user_id,
            churn_probability=bounded,
            predicted_churn=bounded >= self.threshold,
            risk_band=_risk_band(bounded, self.threshold),
            threshold=self.threshold,
            model_name=self.model_name,
            model_version=self.model_version,
            drivers=drivers,
        )

    def predict(self, payload: CustomerFeatures) -> PredictionResponse:
        raw = payload.model_dump(exclude_none=True)
        if hasattr(self.explainer, "predict_and_explain"):
            probability, raw_drivers = self.explainer.predict_and_explain(raw, top_k=8)
        else:
            probability = self.explainer.predict_proba(raw)
            raw_drivers = self.explainer.top_drivers(raw, top_k=8)
        return self._build_response(payload.user_id, probability, raw_drivers)

    def predict_batch(self, payloads: list[CustomerFeatures]) -> list[PredictionResponse]:
        if hasattr(self.explainer, "predict_and_explain_batch"):
            raw_rows = [item.model_dump(exclude_none=True) for item in payloads]
            results = self.explainer.predict_and_explain_batch(raw_rows, top_k=8)
            return [
                self._build_response(item.user_id, probability, raw_drivers)
                for item, (probability, raw_drivers) in zip(payloads, results, strict=True)
            ]
        return [self.predict(item) for item in payloads]


def _risk_band(probability: float, threshold: float = 1 / 3) -> Literal["low", "medium", "high"]:
    """Risk bands aligned with the model threshold.

    ``low`` is always strictly below the churn threshold, so a customer shown as
    ``low`` can never also have ``predicted_churn=True``. ``high`` starts at the
    mid-point (or twice the threshold when that is larger).
    """

    if probability < threshold:
        return "low"
    if probability < max(2.0 * threshold, 0.5):
        return "medium"
    return "high"


@lru_cache(maxsize=1)
def _load_default_service() -> ModelService:
    settings = get_settings()
    if settings.model_path is None or settings.metadata_path is None:
        raise RuntimeError("Model paths are not configured")
    if not settings.model_path.exists() or not settings.metadata_path.exists():
        raise FileNotFoundError("Model artifacts are missing")
    explainer = ChurnExplainer.load(settings.model_path, settings.metadata_path)
    return ModelService(explainer, threshold=settings.decision_threshold)


def get_service(request: Request) -> ModelService:
    service = getattr(request.app.state, "service", None)
    if service is not None:
        return service  # type: ignore[no-any-return]
    try:
        service = _load_default_service()
    except Exception:
        LOGGER.exception("Model could not be loaded")
        raise HTTPException(status_code=503, detail="Model unavailable") from None
    request.app.state.service = service
    return service


def create_app() -> FastAPI:
    app = FastAPI(
        title="Customer Churn Uplift API",
        version=__version__,
        description="Churn probability plus SHAP drivers for the REES46 cosmetics model.",
    )
    app.state.service = None

    @app.middleware("http")
    async def _security_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(RequestValidationError)
    async def _sanitise_validation_errors(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # FastAPI's default handler echoes the offending input back. Python's JSON
        # parser accepts NaN/Infinity, but the response encoder rejects them and
        # would turn a 422 into a 500. Keep only safe metadata.
        errors = [
            {
                "loc": list(error.get("loc", ())),
                "msg": str(error.get("msg", "invalid value")),
                "type": str(error.get("type", "value_error")),
            }
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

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
                LOGGER.warning("Health check: model unavailable")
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
        except Exception:
            # Keep internal paths/stack details out of the HTTP response.
            LOGGER.exception("Prediction failed")
            raise HTTPException(status_code=500, detail="Prediction failed") from None

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(payload: BatchRequest, request: Request) -> BatchResponse:
        service = get_service(request)
        try:
            return BatchResponse(predictions=service.predict_batch(payload.customers))
        except Exception:
            LOGGER.exception("Batch prediction failed")
            raise HTTPException(status_code=500, detail="Batch prediction failed") from None

    return app


app = create_app()

if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("churn.serving.api:app", host="127.0.0.1", port=8000)
