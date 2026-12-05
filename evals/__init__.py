"""Evaluation helpers for the churn models."""

from __future__ import annotations

import numpy as np


def top_k_capture(y_true: np.ndarray, scores: np.ndarray, fraction: float = 0.1) -> float:
    """Share of all churners captured by alerting on the top ``fraction`` of scores."""

    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(y) != len(s):
        raise ValueError("y_true and scores must have equal length")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    k = max(1, int(len(y) * fraction))
    order = np.argsort(-s, kind="mergesort")[:k]
    total_positives = int(y.sum())
    if total_positives == 0:
        return float("nan")
    return float(y[order].sum() / total_positives)
