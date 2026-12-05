"""Shared pytest fixtures. Spark is created once per session to keep tests fast."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest


@pytest.fixture(scope="session")
def spark() -> Any:
    """Local Spark session for feature-engineering tests."""

    from churn.features import get_spark

    session = get_spark("churn-tests", driver_memory="2g", shuffle_partitions=2)
    yield session
    session.stop()


def _row(
    user_id: int,
    event_time: datetime,
    event_type: str,
    *,
    price: float = 0.0,
    product_id: int = 1,
    category_id: int = 10,
    category_code: str = "care.cosmetics",
    brand: str = "brand_a",
    session: str | None = None,
) -> tuple[Any, ...]:
    return (
        event_time,
        event_type,
        product_id,
        category_id,
        category_code,
        brand,
        price,
        user_id,
        session or f"session-{user_id}-{event_time:%Y%m%d%H%M}",
    )


@pytest.fixture(scope="session")
def event_rows() -> list[tuple[Any, ...]]:
    """Small hand-built event history with known future outcomes.

    Snapshot = 2020-01-01, horizon = 30 days.

    * user 1: bought 2019-12-20, nothing in the horizon  -> churn 1
    * user 2: bought 2019-12-20 and again 2020-01-05     -> churn 0
    * user 3: views only (never purchased in 60 days)    -> filtered out
    * user 4: bought 2019-11-15, nothing in the horizon  -> churn 1
    * user 5: first purchase inside the label window     -> must never appear
    """

    rows = [
        _row(1, datetime(2019, 10, 10, 10, 0), "view", price=12.0),
        _row(1, datetime(2019, 12, 20, 9, 0), "purchase", price=40.0),
        _row(2, datetime(2019, 11, 1, 8, 0), "view", price=15.0),
        _row(2, datetime(2019, 12, 20, 11, 0), "purchase", price=55.0),
        _row(2, datetime(2020, 1, 5, 12, 0), "purchase", price=60.0, product_id=2),
        _row(3, datetime(2019, 12, 28, 12, 0), "view", price=5.0),
        _row(3, datetime(2019, 12, 28, 12, 5), "cart", price=5.0),
        _row(4, datetime(2019, 11, 15, 7, 0), "purchase", price=25.0),
        _row(4, datetime(2019, 12, 30, 18, 0), "view", price=30.0),
        _row(5, datetime(2020, 1, 10, 9, 0), "purchase", price=70.0),
    ]
    return rows
