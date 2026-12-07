"""CUPED variance reduction for experiment analysis."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from scipy import stats


def cuped_adjust(
    outcome: Iterable[float],
    pre_covariate: Iterable[float],
    treatment: Iterable[int],
    *,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Apply CUPED with a pre-experiment covariate and report the adjusted lift.

    ``theta = Cov(Y, X) / Var(X)`` and ``Y_adj = Y - theta * (X - mean(X))``.
    Treatment must be a 0/1 vector with both arms present.
    """

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    y = np.asarray(list(outcome), dtype=float)
    x = np.asarray(list(pre_covariate), dtype=float)
    t = np.asarray(list(treatment), dtype=int)
    if not (len(y) == len(x) == len(t)):
        raise ValueError("outcome, pre_covariate and treatment must have equal length")
    if len(y) < 4:
        raise ValueError("need at least four observations")
    if not np.isin(t, [0, 1]).all():
        raise ValueError("treatment must be 0/1")
    if t.sum() < 2 or (len(t) - t.sum()) < 2:
        raise ValueError("both treatment and control arms need at least two observations")
    if not (np.isfinite(y).all() and np.isfinite(x).all()):
        raise ValueError("non-finite values (NaN/inf) are not supported; clean before CUPED")

    x_var = float(np.var(x, ddof=1))
    if x_var == 0:
        raise ValueError("pre_covariate has zero variance")
    theta = float(np.cov(y, x, ddof=1)[0, 1] / x_var)
    y_adjusted = y - theta * (x - x.mean())

    control = t == 0
    treated = t == 1
    raw_effect = float(y[treated].mean() - y[control].mean())
    adjusted_effect = float(y_adjusted[treated].mean() - y_adjusted[control].mean())

    raw_variance = float(np.var(y, ddof=1))
    adjusted_variance = float(np.var(y_adjusted, ddof=1))
    variance_reduction = 1.0 - adjusted_variance / raw_variance if raw_variance > 0 else 0.0

    raw_se = math.sqrt(
        np.var(y[treated], ddof=1) / treated.sum() + np.var(y[control], ddof=1) / control.sum()
    )
    adjusted_se = math.sqrt(
        np.var(y_adjusted[treated], ddof=1) / treated.sum()
        + np.var(y_adjusted[control], ddof=1) / control.sum()
    )
    z = float(stats.norm.ppf(1 - alpha / 2))
    return {
        "n": int(len(y)),
        "n_control": int(control.sum()),
        "n_treatment": int(treated.sum()),
        "theta": theta,
        "raw_effect": raw_effect,
        "adjusted_effect": adjusted_effect,
        "raw_variance": raw_variance,
        "adjusted_variance": adjusted_variance,
        "variance_reduction": variance_reduction,
        "raw_se": float(raw_se),
        "adjusted_se": float(adjusted_se),
        "adjusted_ci_low": adjusted_effect - z * adjusted_se,
        "adjusted_ci_high": adjusted_effect + z * adjusted_se,
        "confidence_gain": float(math.sqrt(raw_variance / adjusted_variance))
        if adjusted_variance > 0
        else float("nan"),
        "alpha": alpha,
    }


def cuped_required_sample_factor(variance_reduction: float) -> float:
    """Multiplier on the required sample size after CUPED (1 - reduction)."""

    if not 0.0 <= variance_reduction < 1.0:
        raise ValueError("variance_reduction must be in [0, 1)")
    return 1.0 - variance_reduction
