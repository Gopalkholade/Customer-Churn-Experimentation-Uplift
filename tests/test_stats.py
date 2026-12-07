"""Numeric checks for the experimentation statistics module."""

from __future__ import annotations

import math

import pytest

from analytics.ab_testing import (
    chi_square_test,
    mde_for_sample,
    multiple_testing,
    runtime_days,
    sample_size_two_proportions,
    two_proportion_ztest,
    welch_t_test,
    wilson_interval,
)
from analytics.cuped import cuped_adjust, cuped_required_sample_factor


def test_sample_size_matches_textbook_approximation():
    result = sample_size_two_proportions(0.10, 0.02, alpha=0.05, power=0.8)
    # Approximate two-proportion formula gives ~3,837 per arm.
    assert 3500 <= result["n_control"] <= 4200
    assert result["n_control"] == result["n_treatment"]
    assert result["n_total"] == result["n_control"] + result["n_treatment"]
    assert result["treatment_rate"] == pytest.approx(0.12)
    assert result["mde_relative"] == pytest.approx(0.2)


def test_sample_size_shrinks_for_larger_mde():
    small = sample_size_two_proportions(0.10, 0.01)["n_total"]
    large = sample_size_two_proportions(0.10, 0.05)["n_total"]
    assert large < small


def test_sample_size_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        sample_size_two_proportions(1.5, 0.02)
    with pytest.raises(ValueError):
        sample_size_two_proportions(0.5, 0.0)
    with pytest.raises(ValueError):
        sample_size_two_proportions(0.5, 0.6)


def test_runtime_estimate_uses_eligible_traffic():
    result = runtime_days(7672, 80_000, allocation=0.5)
    assert result["eligible_daily_traffic"] == 40_000
    assert result["expected_runtime_days"] == pytest.approx(7672 / 40_000)
    with pytest.raises(ValueError):
        runtime_days(100, 0)
    with pytest.raises(ValueError):
        runtime_days(100, 1000, allocation=0.0)


def test_two_proportion_ztest_matches_hand_calculation():
    result = two_proportion_ztest(100, 1000, 130, 1000)
    assert result["control_rate"] == pytest.approx(0.10)
    assert result["treatment_rate"] == pytest.approx(0.13)
    assert result["absolute_lift"] == pytest.approx(0.03)
    assert result["relative_lift"] == pytest.approx(0.3)
    # pooled z = 0.03 / sqrt(0.115 * 0.885 * 0.002) ~= 2.102
    assert result["z_stat"] == pytest.approx(2.102, rel=1e-3)
    assert result["p_value"] == pytest.approx(0.0356, abs=1e-3)
    assert result["ci_low"] < result["absolute_lift"] < result["ci_high"]
    assert result["ci_low"] > 0


def test_two_proportion_ztest_equal_arms_is_not_significant():
    result = two_proportion_ztest(120, 1000, 120, 1000)
    assert result["absolute_lift"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0, abs=1e-9)


def test_two_proportion_ztest_validates_ranges():
    with pytest.raises(ValueError):
        two_proportion_ztest(0, 0, 1, 10)
    with pytest.raises(ValueError):
        two_proportion_ztest(11, 10, 1, 10)


def test_welch_t_test_detects_mean_shift():
    control = [10.0, 11.0, 9.0, 10.5, 9.5, 10.2]
    treatment = [12.0, 13.0, 11.5, 12.5, 12.8, 11.9]
    result = welch_t_test(control, treatment)
    assert result["difference"] == pytest.approx(2.1, abs=0.2)
    assert result["p_value"] < 0.01
    assert result["ci_low"] > 0
    assert result["ci_low"] < result["difference"] < result["ci_high"]


def test_chi_square_test_and_effect_size():
    result = chi_square_test([[100, 900], [130, 870]])
    assert result["p_value"] == pytest.approx(0.0356, abs=1e-3)
    assert result["dof"] == 1
    assert 0 < result["cramers_v"] < 1
    assert result["min_expected"] > 5


def test_wilson_interval_contains_sample_rate():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3)
    assert high == pytest.approx(0.5962, abs=1e-3)
    assert low < 0.5 < high


def test_holm_multiple_testing():
    result = multiple_testing([0.01, 0.04, 0.03], method="holm")
    assert result["adjusted_p_values"] == pytest.approx([0.03, 0.06, 0.06])
    assert result["reject"] == [True, False, False]


def test_mde_for_sample_inverts_sizing():
    baseline = 0.10
    n = int(sample_size_two_proportions(baseline, 0.02)["n_control"])
    result = mde_for_sample(baseline, n)
    assert result["mde_absolute"] == pytest.approx(0.02, abs=0.003)


def test_cuped_recovers_effect_and_reduces_variance():
    import numpy as np

    rng = np.random.default_rng(7)
    n = 5000
    x = rng.normal(50.0, 10.0, n)
    treatment = rng.binomial(1, 0.5, n)
    y = 2.0 * x + 5.0 * treatment + rng.normal(0.0, 1.0, n)
    result = cuped_adjust(y, x, treatment)
    assert result["theta"] == pytest.approx(2.0, abs=0.05)
    assert result["raw_effect"] == pytest.approx(5.0, abs=0.2)
    assert result["adjusted_effect"] == pytest.approx(5.0, abs=0.15)
    assert result["variance_reduction"] > 0.8
    assert result["adjusted_se"] < result["raw_se"]
    assert result["confidence_gain"] > 1.0
    assert result["adjusted_ci_low"] < result["adjusted_effect"] < result["adjusted_ci_high"]


def test_cuped_validates_inputs():
    with pytest.raises(ValueError):
        cuped_adjust([1, 2, 3, 4], [1, 2, 3], [0, 1, 0, 1])
    with pytest.raises(ValueError):
        cuped_adjust([1, 2, 3, 4], [1, 2, 3, 4], [0, 0, 0, 0])
    with pytest.raises(ValueError):
        cuped_adjust([1, 2, 3, 4], [5, 5, 5, 5], [0, 1, 0, 1])
    assert cuped_required_sample_factor(0.25) == pytest.approx(0.75)


def test_cuped_with_known_constant_covariate_is_rejected():
    import numpy as np

    y = np.array([1.0, 2.0, 3.0, 4.0])
    x = np.zeros(4)
    with pytest.raises(ValueError):
        cuped_adjust(y, x, [0, 1, 0, 1])


def test_normal_quantile_reference():
    # Guards against silently swapping z and t quantiles.
    from scipy import stats

    assert math.isclose(float(stats.norm.ppf(0.975)), 1.959964, rel_tol=1e-5)


def test_welch_t_test_handles_constant_and_nan_inputs():
    equal = welch_t_test([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert equal["difference"] == 0.0
    assert equal["p_value"] == 1.0
    assert math.isfinite(equal["ci_low"]) and math.isfinite(equal["ci_high"])

    with pytest.raises(ValueError, match="zero variance"):
        welch_t_test([5.0, 5.0], [6.0, 6.0])

    with_nan = welch_t_test([10.0, 11.0, float("nan"), 9.0], [12.0, 13.0, 12.5])
    assert math.isfinite(with_nan["difference"])
    assert math.isfinite(with_nan["ci_low"]) and math.isfinite(with_nan["ci_high"])

    with pytest.raises(ValueError, match="infinite"):
        welch_t_test([1.0, float("inf")], [2.0, 3.0])


def test_mde_for_small_sample_can_exceed_half():
    result = mde_for_sample(0.10, 5)
    assert result["mde_absolute"] > 0.55


def test_cuped_rejects_single_observation_arm_and_inf():
    with pytest.raises(ValueError, match="at least two"):
        cuped_adjust([1, 2, 3, 4], [1, 2, 3, 4], [1, 0, 0, 0])
    with pytest.raises(ValueError, match="non-finite"):
        cuped_adjust([1, 2, 3, float("inf")], [1, 2, 3, 4], [0, 1, 0, 1])
