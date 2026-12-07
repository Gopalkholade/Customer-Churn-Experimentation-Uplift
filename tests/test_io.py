"""I/O helpers: schema validation, checksums and manifests."""

from __future__ import annotations

import hashlib
import io

import pandas as pd
import pytest

from churn.io import (
    EVENT_COLUMNS,
    SchemaError,
    configure_logging,
    download_file,
    file_manifest,
    read_json,
    sha256_file,
    validate_event_csv,
    validate_event_frame,
    write_json,
)


def _valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_time": "2019-12-01 10:00:00 UTC",
                "event_type": "view",
                "product_id": 1,
                "category_id": 10,
                "category_code": "care.cosmetics",
                "brand": "brand_a",
                "price": 9.99,
                "user_id": 100,
                "user_session": "abc",
            },
            {
                "event_time": "2019-12-01 10:05:00 UTC",
                "event_type": "purchase",
                "product_id": 1,
                "category_id": 10,
                "category_code": "care.cosmetics",
                "brand": "brand_a",
                "price": 9.99,
                "user_id": 100,
                "user_session": "abc",
            },
        ]
    )


def test_validate_event_frame_accepts_documented_schema():
    audit = validate_event_frame(_valid_frame())
    assert audit["rows"] == 2
    assert audit["event_types"] == ["purchase", "view"]
    assert audit["null_user_rows"] == 0


def test_validate_event_frame_rejects_missing_columns():
    frame = _valid_frame().drop(columns=["user_session"])
    with pytest.raises(SchemaError, match="missing columns"):
        validate_event_frame(frame)


def test_validate_event_frame_rejects_bad_event_type():
    frame = _valid_frame()
    frame.loc[0, "event_type"] = "checkout"
    with pytest.raises(SchemaError, match="unexpected event types"):
        validate_event_frame(frame)


def test_validate_event_frame_rejects_null_users_and_bad_price():
    frame = _valid_frame()
    frame.loc[0, "user_id"] = None
    with pytest.raises(SchemaError, match="without user_id"):
        validate_event_frame(frame)

    frame = _valid_frame()
    frame.loc[0, "price"] = -1.0
    with pytest.raises(SchemaError, match="negative prices"):
        validate_event_frame(frame)


def test_validate_event_csv_reads_sample(tmp_path):
    path = tmp_path / "events.csv"
    _valid_frame().to_csv(path, index=False)
    assert validate_event_csv(path)["rows"] == 2


def test_sha256_and_manifest(tmp_path):
    path = tmp_path / "payload.bin"
    path.write_bytes(b"churn-platform")
    expected = hashlib.sha256(b"churn-platform").hexdigest()
    assert sha256_file(path) == expected

    manifest = file_manifest([path, tmp_path / "missing.bin"])
    assert manifest == [{"name": "payload.bin", "bytes": 14, "sha256": expected}]


def test_json_roundtrip(tmp_path):
    path = tmp_path / "nested" / "payload.json"
    write_json(path, {"b": 2, "a": [1, 2]})
    assert read_json(path) == {"b": 2, "a": [1, 2]}
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_download_file_verifies_checksum(tmp_path, monkeypatch):
    payload = b"churn-platform"
    monkeypatch.setattr(
        "churn.io.urllib.request.urlopen", lambda *args, **kwargs: io.BytesIO(payload)
    )
    destination = tmp_path / "payload.bin"

    result = download_file(
        "https://example.invalid/payload.bin",
        destination,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )

    assert result == destination
    assert destination.read_bytes() == payload


def test_download_file_rejects_bad_checksum_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "churn.io.urllib.request.urlopen", lambda *args, **kwargs: io.BytesIO(b"tampered")
    )
    destination = tmp_path / "payload.bin"

    with pytest.raises(SchemaError, match="SHA-256 mismatch"):
        download_file(
            "https://example.invalid/payload.bin",
            destination,
            expected_sha256="0" * 64,
        )

    assert not destination.exists()
    assert not destination.with_suffix(destination.suffix + ".part").exists()


def test_download_file_accepts_uppercase_sha256(tmp_path, monkeypatch):
    payload = b"rees46-cosmetics"
    monkeypatch.setattr(
        "churn.io.urllib.request.urlopen", lambda *args, **kwargs: io.BytesIO(payload)
    )
    destination = tmp_path / "payload.bin"

    result = download_file(
        "https://example.invalid/payload.bin",
        destination,
        expected_sha256=hashlib.sha256(payload).hexdigest().upper(),
    )

    assert result == destination
    assert destination.read_bytes() == payload


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "http://example.invalid/payload.bin",
        "ftp://example.invalid/payload.bin",
        "https:///missing-host.bin",
    ],
)
def test_download_file_rejects_non_https_urls(tmp_path, bad_url):
    with pytest.raises(ValueError, match="https://"):
        download_file(bad_url, tmp_path / "payload.bin")


def test_download_file_rejects_invalid_sha256_format(tmp_path):
    with pytest.raises(ValueError, match="SHA-256"):
        download_file(
            "https://example.invalid/payload.bin",
            tmp_path / "payload.bin",
            expected_sha256="not-a-digest",
        )


def test_configure_logging_writes_to_log_dir(tmp_path):
    import logging

    root = logging.getLogger()
    previous_handlers = list(root.handlers)
    previous_level = root.level
    try:
        log_path = configure_logging("unit_check", log_dir=tmp_path)
        logging.getLogger("unit_check").info("logged to logs dir")
        for handler in root.handlers:
            handler.flush()
    finally:
        for handler in list(root.handlers):
            if handler not in previous_handlers:
                handler.close()
        root.handlers = previous_handlers
        root.setLevel(previous_level)

    assert log_path == tmp_path / "unit_check.log"
    assert "logged to logs dir" in log_path.read_text(encoding="utf-8")


def test_event_columns_are_stable():
    assert EVENT_COLUMNS == (
        "event_time",
        "event_type",
        "product_id",
        "category_id",
        "category_code",
        "brand",
        "price",
        "user_id",
        "user_session",
    )
