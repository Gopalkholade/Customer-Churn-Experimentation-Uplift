"""Typed application settings shared by every pipeline."""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration, overridable with ``CHURN_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="CHURN_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    seed: int = 42
    data_dir: Path = PROJECT_ROOT / "data"
    artifact_dir: Path = PROJECT_ROOT / "artifacts"
    log_dir: Path = PROJECT_ROOT / "logs"
    log_level: str = "INFO"
    raw_dir: Path | None = None
    processed_dir: Path | None = None

    mlflow_tracking_uri: str = ""
    mlflow_experiment: str = "churn-cosmetics"
    mlflow_registered_model: str = "churn-catboost"

    horizon_days: int = 30
    snapshots: str = "2019-12-01,2019-12-15,2020-01-01,2020-01-15"
    valid_snapshots: str = "2020-01-01"
    test_snapshots: str = "2020-01-15"
    min_purchases_in_window: int = 1

    model_path: Path | None = None
    metadata_path: Path | None = None
    # Optional override; when unset the tuned threshold stored in the model
    # metadata is used. Set CHURN_DECISION_THRESHOLD only to force a value.
    decision_threshold: float | None = None

    @field_validator("decision_threshold", mode="after")
    @classmethod
    def _validate_threshold(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 < value < 1.0:
            raise ValueError("decision_threshold must be in (0, 1)")
        return value

    @field_validator("horizon_days", "min_purchases_in_window", mode="after")
    @classmethod
    def _validate_positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value

    @field_validator("data_dir", "artifact_dir", "log_dir", mode="after")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @field_validator("raw_dir", "processed_dir", "model_path", "metadata_path", mode="after")
    @classmethod
    def _resolve_optional_path(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    def model_post_init(self, __context: object) -> None:
        if self.raw_dir is None:
            object.__setattr__(self, "raw_dir", self.data_dir / "raw")
        if self.processed_dir is None:
            object.__setattr__(self, "processed_dir", self.data_dir / "processed")
        if self.model_path is None:
            object.__setattr__(
                self, "model_path", self.artifact_dir / "models" / "catboost_churn.cbm"
            )
        if self.metadata_path is None:
            object.__setattr__(
                self, "metadata_path", self.artifact_dir / "models" / "feature_metadata.json"
            )
        if not self.mlflow_tracking_uri:
            object.__setattr__(
                self,
                "mlflow_tracking_uri",
                f"sqlite:///{(self.artifact_dir / 'mlflow.db').as_posix()}",
            )

    @property
    def events_dir(self) -> Path:
        assert self.processed_dir is not None
        return self.processed_dir / "events"

    @property
    def features_path(self) -> Path:
        assert self.processed_dir is not None
        return self.processed_dir / "features" / "features.parquet"

    @property
    def snapshot_dates(self) -> list[date]:
        return _parse_dates(self.snapshots)

    @property
    def valid_snapshot_dates(self) -> list[date]:
        return _parse_dates(self.valid_snapshots)

    @property
    def test_snapshot_dates(self) -> list[date]:
        return _parse_dates(self.test_snapshots)

    @property
    def train_snapshot_dates(self) -> list[date]:
        valid = set(self.valid_snapshot_dates) | set(self.test_snapshot_dates)
        return [d for d in self.snapshot_dates if d not in valid]


def _parse_dates(raw: str) -> list[date]:
    return [date.fromisoformat(part.strip()) for part in raw.split(",") if part.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings so every module sees the same resolved paths."""

    return Settings()
