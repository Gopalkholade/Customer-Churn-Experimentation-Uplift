"""I/O helpers: schema validation, checksums, downloads and JSON artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)

EVENT_COLUMNS: tuple[str, ...] = (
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

EVENT_TYPES: frozenset[str] = frozenset({"view", "cart", "remove_from_cart", "purchase"})


class SchemaError(ValueError):
    """Raised when an input file violates the documented event schema."""


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, *, expected_sha256: str | None = None) -> Path:
    """Download ``url`` atomically and optionally verify a SHA-256 checksum."""

    ensure_dir(destination.parent)
    if destination.exists():
        if expected_sha256 is None or sha256_file(destination) == expected_sha256:
            return destination
        LOGGER.warning("Checksum mismatch for existing %s; re-downloading", destination.name)

    tmp = destination.with_suffix(destination.suffix + ".part")
    LOGGER.info("Downloading %s -> %s", url, destination)
    urllib.request.urlretrieve(url, tmp)
    if expected_sha256 is not None:
        actual = sha256_file(tmp)
        if actual != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise SchemaError(
                f"SHA-256 mismatch for {destination.name}: expected {expected_sha256}, got {actual}"
            )
    tmp.replace(destination)
    return destination


def validate_event_frame(
    frame: pd.DataFrame, *, require_user: bool = True, sample_name: str = "events"
) -> dict[str, Any]:
    """Validate the documented REES46 event schema and return a small audit dict."""

    missing = [c for c in EVENT_COLUMNS if c not in frame.columns]
    if missing:
        raise SchemaError(f"{sample_name}: missing columns {missing}")

    frame = frame[list(EVENT_COLUMNS)]
    if frame.empty:
        raise SchemaError(f"{sample_name}: no rows")

    parsed = pd.to_datetime(frame["event_time"], errors="coerce", utc=True)
    if parsed.isna().any():
        raise SchemaError(f"{sample_name}: unparseable event_time values")

    bad_types = set(frame["event_type"].dropna().unique()) - EVENT_TYPES
    if bad_types:
        raise SchemaError(f"{sample_name}: unexpected event types {sorted(bad_types)}")

    if require_user:
        null_users = int(frame["user_id"].isna().sum())
        if null_users:
            raise SchemaError(f"{sample_name}: {null_users} rows without user_id")

    numeric_price = pd.to_numeric(frame["price"], errors="coerce")
    if (numeric_price < 0).any():
        raise SchemaError(f"{sample_name}: negative prices found")

    return {
        "rows": int(len(frame)),
        "min_event_time": parsed.min().isoformat(),
        "max_event_time": parsed.max().isoformat(),
        "event_types": sorted(frame["event_type"].dropna().unique().tolist()),
        "null_user_rows": int(frame["user_id"].isna().sum()),
    }


def validate_event_csv(path: Path, *, nrows: int = 100_000) -> dict[str, Any]:
    frame = pd.read_csv(path, nrows=nrows)
    return validate_event_frame(frame, sample_name=path.name)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)  # type: ignore[no-any-return]


def write_json(path: Path, payload: dict[str, Any] | list[Any]) -> Path:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    tmp.replace(path)
    return path


def write_text(path: Path, content: str) -> Path:
    ensure_dir(path.parent)
    path.write_text(content, encoding="utf-8")
    return path


def file_manifest(paths: Iterable[Path]) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for path in paths:
        if path.exists():
            manifest.append(
                {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    return manifest
