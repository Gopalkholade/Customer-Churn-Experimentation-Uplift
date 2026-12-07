"""A/B testing utilities: sizing, power, hypothesis tests and multiple comparisons."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Literal

import numpy as np
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


def _validate_rate(name: str, value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be in (0, 1); got {value}")


def sample_size_two_proportions(
    baseline_rate: float,
    mde_absolute: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
) -> dict[str, float | int]:
    """Required sample size per variant for a two-proportion z-test.

    ``mde_absolute`` is the absolute change, e.g. 0.02 for 10% -> 12%.
    ``ratio`` is treatment/control allocation (1.0 = equal split).
    """

    _validate_rate("baseline_rate", baseline_rate)
    if mde_absolute <= 0:
        raise ValueError("mde_absolute must be positive")
    treatment_rate = baseline_rate + mde_absolute
    _validate_rate("baseline_rate + mde_absolute", treatment_rate)
    if not 0.0 < alpha < 1.0 or not 0.0 < power < 1.0:
        raise ValueError("alpha and power must be in (0, 1)")

    effect_size = proportion_effectsize(treatment_rate, baseline_rate)
    analysis = NormalIndPower()
    n_control = analysis.solve_power(
        effect_size=abs(float(effect_size)),
        alpha=alpha,
        power=power,
        ratio=ratio,
        alternative="two-sided",
    )
    n_control_int = int(math.ceil(float(n_control)))
    n_treatment = int(math.ceil(n_control_int * ratio))
    return {
        "baseline_rate": baseline_rate,
        "treatment_rate": treatment_rate,
        "mde_absolute": mde_absolute,
        "mde_relative": mde_absolute / baseline_rate,
        "alpha": alpha,
        "power": power,
        "ratio": ratio,
        "n_control": n_control_int,
        "n_treatment": n_treatment,
        "n_total": n_control_int + n_treatment,
    }


def runtime_days(
    total_sample: int, daily_traffic: float, *, allocation: float = 1.0
) -> dict[str, float]:
    if daily_traffic <= 0:
        raise ValueError("daily_traffic must be positive")
    if not 0.0 < allocation <= 1.0:
        raise ValueError("allocation must be in (0, 1]")
    eligible_daily = daily_traffic * allocation
    return {
        "total_sample": float(total_sample),
        "daily_traffic": daily_traffic,
        "allocation": allocation,
        "eligible_daily_traffic": eligible_daily,
        "expected_runtime_days": float(total_sample) / eligible_daily,
    }


def two_proportion_ztest(
    control_conversions: int,
    control_n: int,
    treatment_conversions: int,
    treatment_n: int,
    *,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Two-sided pooled z-test plus an unpooled confidence interval for the lift."""

    if min(control_n, treatment_n) <= 0:
        raise ValueError("sample sizes must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not 0 <= control_conversions <= control_n:
        raise ValueError("control conversions outside [0, control_n]")
    if not 0 <= treatment_conversions <= treatment_n:
        raise ValueError("treatment conversions outside [0, treatment_n]")

    control_rate = control_conversions / control_n
    treatment_rate = treatment_conversions / treatment_n
    difference = treatment_rate - control_rate
    pooled = (control_conversions + treatment_conversions) / (control_n + treatment_n)
    pooled_se = math.sqrt(pooled * (1 - pooled) * (1 / control_n + 1 / treatment_n))
    z_stat = difference / pooled_se if pooled_se > 0 else 0.0
    p_value = float(2 * stats.norm.sf(abs(z_stat)))

    unpooled_se = math.sqrt(
        control_rate * (1 - control_rate) / control_n
        + treatment_rate * (1 - treatment_rate) / treatment_n
    )
    z_critical = float(stats.norm.ppf(1 - alpha / 2))
    ci_low = difference - z_critical * unpooled_se
    ci_high = difference + z_critical * unpooled_se

    return {
        "control_rate": control_rate,
        "treatment_rate": treatment_rate,
        "absolute_lift": difference,
        "relative_lift": difference / control_rate if control_rate > 0 else float("nan"),
        "z_stat": float(z_stat),
        "p_value": p_value,
        "alpha": alpha,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "pooled_se": float(pooled_se),
        "unpooled_se": float(unpooled_se),
        "n_control": int(control_n),
        "n_treatment": int(treatment_n),
    }


def welch_t_test(
    control_values: Iterable[float],
    treatment_values: Iterable[float],
    *,
    alpha: float = 0.05,
) -> dict[str, float]:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    raw_control = np.asarray(list(control_values), dtype=float)
    raw_treatment = np.asarray(list(treatment_values), dtype=float)
    if np.isinf(raw_control).any() or np.isinf(raw_treatment).any():
        raise ValueError("infinite values are not supported")
    control = raw_control[~np.isnan(raw_control)]
    treatment = raw_treatment[~np.isnan(raw_treatment)]
    if len(control) < 2 or len(treatment) < 2:
        raise ValueError("each group needs at least two non-NaN observations")

    difference = float(treatment.mean() - control.mean())
    var_t = float(treatment.var(ddof=1))
    var_c = float(control.var(ddof=1))
    se_sq = var_t / len(treatment) + var_c / len(control)
    if se_sq == 0.0:
        if difference != 0.0:
            raise ValueError("cannot compute Welch t-test when both groups have zero variance")
        return {
            "control_mean": float(control.mean()),
            "treatment_mean": float(treatment.mean()),
            "difference": 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
            "dof": float(len(control) + len(treatment) - 2),
            "ci_low": 0.0,
            "ci_high": 0.0,
        }

    result = stats.ttest_ind(treatment, control, equal_var=False)
    se = math.sqrt(se_sq)
    dof = se_sq**2 / (
        (var_t / len(treatment)) ** 2 / (len(treatment) - 1)
        + (var_c / len(control)) ** 2 / (len(control) - 1)
    )
    critical = float(stats.t.ppf(1 - alpha / 2, dof))
    return {
        "control_mean": float(control.mean()),
        "treatment_mean": float(treatment.mean()),
        "difference": difference,
        "t_stat": float(result.statistic),
        "p_value": float(result.pvalue),
        "dof": float(dof),
        "ci_low": difference - critical * se,
        "ci_high": difference + critical * se,
    }


def chi_square_test(
    contingency_table: Iterable[Iterable[float]],
    *,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    table = np.asarray(list(contingency_table), dtype=float)
    if table.ndim != 2 or table.shape[0] < 2 or table.shape[1] < 2:
        raise ValueError("contingency table must be at least 2x2")
    if (table < 0).any() or table.sum() == 0:
        raise ValueError("contingency table must be non-negative and non-empty")
    result = stats.chi2_contingency(table, correction=False)
    chi2, p_value, dof, expected = result
    n = table.sum()
    cramers_v = math.sqrt(float(chi2) / (n * (min(table.shape) - 1)))
    return {
        "chi2": float(chi2),
        "p_value": float(p_value),
        "dof": int(dof),
        "cramers_v": float(cramers_v),
        "alpha": alpha,
        "min_expected": float(expected.min()),
    }


def wilson_interval(successes: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("invalid successes/n")
    z = float(stats.norm.ppf(1 - alpha / 2))
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def multiple_testing(
    p_values: Iterable[float], *, method: Literal["holm", "bonferroni", "fdr_bh"] = "holm"
) -> dict[str, list[float]]:
    from statsmodels.stats.multitest import multipletests

    values = np.asarray(list(p_values), dtype=float)
    if values.size == 0:
        raise ValueError("p_values cannot be empty")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("p-values must be in [0, 1]")
    reject, adjusted, _, _ = multipletests(values, alpha=0.05, method=method)
    return {
        "p_values": values.tolist(),
        "adjusted_p_values": np.asarray(adjusted, dtype=float).tolist(),
        "reject": np.asarray(reject, dtype=bool).tolist(),
    }


def mde_for_sample(
    baseline_rate: float,
    n_per_variant: int,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
) -> dict[str, float]:
    """Invert the sizing calculation approximately for a fixed sample size."""

    _validate_rate("baseline_rate", baseline_rate)
    if n_per_variant <= 0:
        raise ValueError("n_per_variant must be positive")
    if not 0.0 < alpha < 1.0 or not 0.0 < power < 1.0:
        raise ValueError("alpha and power must be in (0, 1)")
    analysis = NormalIndPower()
    effect_size = float(
        analysis.solve_power(
            nobs1=n_per_variant, alpha=alpha, power=power, ratio=1.0, alternative="two-sided"
        )
    )
    # Convert Cohen's h back to an absolute rate change around the baseline.
    low, high = baseline_rate, 1.0 - 1e-9
    for _ in range(60):
        mid = (low + high) / 2
        if abs(float(proportion_effectsize(mid, baseline_rate))) < effect_size:
            low = mid
        else:
            high = mid
    return {
        "n_per_variant": n_per_variant,
        "mde_absolute": (low + high) / 2 - baseline_rate,
        "baseline_rate": baseline_rate,
    }


def required_sample_for_mde(
    baseline_rate: float, mde_absolute: float, *, alpha: float = 0.05, power: float = 0.8
) -> int:
    return int(
        sample_size_two_proportions(baseline_rate, mde_absolute, alpha=alpha, power=power)[
            "n_total"
        ]
    )
