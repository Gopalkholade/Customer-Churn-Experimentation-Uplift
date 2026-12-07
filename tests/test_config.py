"""Settings resolution and derived paths."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from churn.config import PROJECT_ROOT, Settings, get_settings


def test_defaults_resolve_paths_and_dates():
    settings = Settings()
    assert settings.data_dir.is_absolute()
    assert settings.artifact_dir.is_absolute()
    assert settings.raw_dir == settings.data_dir / "raw"
    assert settings.processed_dir == settings.data_dir / "processed"
    assert settings.events_dir == settings.data_dir / "processed" / "events"
    assert settings.features_path.name == "features.parquet"
    assert settings.horizon_days == 30
    assert settings.seed == 42
    assert settings.snapshot_dates == [
        date(2019, 12, 1),
        date(2019, 12, 15),
        date(2020, 1, 1),
        date(2020, 1, 15),
    ]
    assert settings.valid_snapshot_dates == [date(2020, 1, 1)]
    assert settings.test_snapshot_dates == [date(2020, 1, 15)]
    assert settings.train_snapshot_dates == [date(2019, 12, 1), date(2019, 12, 15)]
    assert settings.mlflow_tracking_uri.startswith("sqlite:///")
    assert settings.model_path == settings.artifact_dir / "models" / "catboost_churn.cbm"
    assert settings.metadata_path == settings.artifact_dir / "models" / "feature_metadata.json"


def test_relative_paths_are_anchored_at_project_root():
    settings = Settings(data_dir=Path("custom-data"), artifact_dir=Path("custom-artifacts"))
    assert settings.data_dir == (PROJECT_ROOT / "custom-data").resolve()
    assert settings.artifact_dir == (PROJECT_ROOT / "custom-artifacts").resolve()


def test_explicit_raw_and_processed_dirs_and_mlflow_uri():
    settings = Settings(
        data_dir=Path("data"),
        raw_dir=Path("/tmp/raw"),
        processed_dir=Path("/tmp/processed"),
        mlflow_tracking_uri="http://localhost:5000",
    )
    assert settings.raw_dir == Path("/tmp/raw")
    assert settings.processed_dir == Path("/tmp/processed")
    assert settings.events_dir == Path("/tmp/processed/events")
    assert settings.mlflow_tracking_uri == "http://localhost:5000"


def test_get_settings_is_cached():
    assert get_settings() is get_settings()


def test_decision_threshold_is_optional():
    assert Settings().decision_threshold is None
    assert Settings(decision_threshold=0.25).decision_threshold == pytest.approx(0.25)


@pytest.mark.parametrize("value", [0.0, 1.0, -0.1, 1.5])
def test_decision_threshold_must_be_a_probability(value):
    with pytest.raises(ValueError, match="decision_threshold"):
        Settings(decision_threshold=value)


def test_relative_optional_paths_resolve_to_project_root():
    settings = Settings(
        raw_dir=Path("custom-raw"),
        processed_dir=Path("custom-proc"),
        log_dir=Path("custom-logs"),
    )
    assert settings.raw_dir == (PROJECT_ROOT / "custom-raw").resolve()
    assert settings.processed_dir == (PROJECT_ROOT / "custom-proc").resolve()
    assert settings.log_dir == (PROJECT_ROOT / "custom-logs").resolve()
    assert settings.log_level == "INFO"


def test_horizon_and_min_purchases_must_be_positive():
    with pytest.raises(ValueError):
        Settings(horizon_days=0)
    with pytest.raises(ValueError):
        Settings(min_purchases_in_window=0)
