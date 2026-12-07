"""Optional uplift modelling hook (T-learner + Qini evaluation).

The repository has no real treatment/control assignment, so this module is
demonstrated on a clearly labelled synthetic experiment in ``analytics/report.py``.
It is deliberately separate from the observational churn model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass
class UpliftTLearner:
    """Two outcome models; uplift is P(outcome | treatment) - P(outcome | control)."""

    control_model: Any = None
    treatment_model: Any = None
    random_state: int = 42

    def fit(self, features: Any, treatment: np.ndarray, outcome: np.ndarray) -> UpliftTLearner:
        x = np.asarray(features, dtype=float)
        t = np.asarray(treatment, dtype=int)
        y = np.asarray(outcome, dtype=int)
        if not (len(x) == len(t) == len(y)):
            raise ValueError("features, treatment and outcome must have equal length")
        if set(np.unique(t)) != {0, 1}:
            raise ValueError("treatment must contain both 0 and 1")
        self.control_model = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=31, random_state=self.random_state
        )
        self.treatment_model = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=31, random_state=self.random_state
        )
        self.control_model.fit(x[t == 0], y[t == 0])
        self.treatment_model.fit(x[t == 1], y[t == 1])
        return self

    def predict_uplift(self, features: Any) -> np.ndarray:
        if self.control_model is None or self.treatment_model is None:
            raise RuntimeError("fit the uplift model first")
        x = np.asarray(features, dtype=float)
        p_control = self.control_model.predict_proba(x)[:, 1]
        p_treatment = self.treatment_model.predict_proba(x)[:, 1]
        return np.asarray(p_treatment - p_control, dtype=float)


def qini_curve(
    outcome: np.ndarray, treatment: np.ndarray, uplift: np.ndarray
) -> dict[str, np.ndarray]:
    """Cumulative incremental conversions when targeting by descending uplift."""

    y = np.asarray(outcome, dtype=float)
    t = np.asarray(treatment, dtype=int)
    u = np.asarray(uplift, dtype=float)
    if len(y) == 0:
        raise ValueError("outcome, treatment and uplift cannot be empty")
    if not (len(y) == len(t) == len(u)):
        raise ValueError("outcome, treatment and uplift must have equal length")
    order = np.argsort(-u, kind="mergesort")
    y_sorted = y[order]
    t_sorted = t[order]

    cumulative_treated = np.cumsum(y_sorted * t_sorted)
    cumulative_control = np.cumsum(y_sorted * (1 - t_sorted))
    n_treated = np.cumsum(t_sorted)
    n_control = np.cumsum(1 - t_sorted)
    incremental = cumulative_treated - cumulative_control * np.divide(
        n_treated,
        np.maximum(n_control, 1),
        out=np.zeros_like(n_treated, dtype=float),
        where=n_control > 0,
    )
    population = np.arange(1, len(y) + 1) / len(y)
    # A random targeting policy follows the straight line from (0, 0) to the
    # total incremental conversions observed at 100% coverage.
    random_line = population * incremental[-1]
    return {
        "population_fraction": population,
        "incremental_conversions": incremental,
        "random_line": random_line,
    }


def qini_coefficient(outcome: np.ndarray, treatment: np.ndarray, uplift: np.ndarray) -> float:
    curve = qini_curve(outcome, treatment, uplift)
    area_model = float(np.trapz(curve["incremental_conversions"], curve["population_fraction"]))
    area_random = float(np.trapz(curve["random_line"], curve["population_fraction"]))
    scale = float(curve["incremental_conversions"][-1])
    if abs(scale) < 1e-12:
        return 0.0
    return (area_model - area_random) / abs(scale)


def uplift_at_fraction(
    outcome: np.ndarray,
    treatment: np.ndarray,
    uplift: np.ndarray,
    *,
    fraction: float = 0.2,
) -> dict[str, float]:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    y = np.asarray(outcome, dtype=float)
    t = np.asarray(treatment, dtype=int)
    u = np.asarray(uplift, dtype=float)
    if len(y) == 0:
        raise ValueError("outcome, treatment and uplift cannot be empty")
    if not (len(y) == len(t) == len(u)):
        raise ValueError("outcome, treatment and uplift must have equal length")
    order = np.argsort(-u, kind="mergesort")
    k = max(1, int(len(u) * fraction))
    selected = order[:k]
    y_sel, t_sel = y[selected], t[selected]
    n_t = int(t_sel.sum())
    n_c = int((1 - t_sel).sum())
    if n_t == 0 or n_c == 0:
        raise ValueError("selected segment must contain both arms")
    treatment_rate = float(y_sel[t_sel == 1].mean())
    control_rate = float(y_sel[t_sel == 0].mean())
    return {
        "fraction": fraction,
        "n_selected": int(k),
        "treatment_rate": treatment_rate,
        "control_rate": control_rate,
        "incremental_lift": treatment_rate - control_rate,
        "overall_incremental_lift": float(y[t == 1].mean() - y[t == 0].mean()),
    }
