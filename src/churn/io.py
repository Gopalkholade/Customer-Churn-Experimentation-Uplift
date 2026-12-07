"""I/O helpers: schema validation, checksums, downloads and JSON artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import urllib.parse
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


def _normalise_sha256(digest: str) -> str:
    cleaned = digest.strip().lower()
    if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
        raise ValueError(f"Expected a 64-character hex SHA-256 digest, got {digest!r}")
    return cleaned


def _validate_https_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"Only https:// URLs with a host are permitted, got {url!r}")


def download_file(
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    timeout: float = 60.0,
) -> Path:
    """Download ``url`` atomically over HTTPS, with a socket timeout and optional checksum."""

    _validate_https_url(url)
    expected = _normalise_sha256(expected_sha256) if expected_sha256 is not None else None

    ensure_dir(destination.parent)
    if destination.exists():
        if expected is None or sha256_file(destination) == expected:
            return destination
        LOGGER.warning("Checksum mismatch for existing %s; re-downloading", destination.name)

    tmp = destination.with_suffix(destination.suffix + ".part")
    LOGGER.info("Downloading %s -> %s", url, destination)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, tmp.open("wb") as fh:
            shutil.copyfileobj(response, fh, length=1024 * 1024)
        if expected is not None:
            actual = sha256_file(tmp)
            if actual != expected:
                raise SchemaError(
                    f"SHA-256 mismatch for {destination.name}: expected {expected}, got {actual}"
                )
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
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


def configure_logging(name: str, *, log_dir: Path | None = None, level: str = "INFO") -> Path:
    """Configure console + file logging inside ``logs/`` (never in repository root)."""

    if log_dir is None:
        from churn.config import get_settings

        log_dir = get_settings().log_dir
    ensure_dir(log_dir)
    safe_name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name).strip("._")
    log_path = log_dir / f"{safe_name or 'run'}.log"
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
        force=True,
    )
    return log_path
