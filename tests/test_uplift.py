"""Optional uplift module: T-learner recovers a known heterogeneous effect."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from churn.uplift import UpliftTLearner, qini_coefficient, qini_curve, uplift_at_fraction


def _synthetic_uplift(n: int = 6000, seed: int = 11):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, 2))
    treatment = rng.binomial(1, 0.5, n)
    baseline = expit(-1.0 + 0.5 * x[:, 0])
    true_uplift = np.where(x[:, 1] > 0.5, 0.25, 0.0)
    outcome = rng.binomial(1, np.clip(baseline + true_uplift * treatment, 0.0, 1.0))
    return x, treatment, outcome, true_uplift


def test_t_learner_recovers_heterogeneous_effect():
    x, treatment, outcome, _ = _synthetic_uplift()
    learner = UpliftTLearner(random_state=3).fit(x, treatment, outcome)
    uplift = learner.predict_uplift(x)
    assert uplift.shape == (len(x),)
    # Customers with x2 > 0.5 should be ranked above the rest on average.
    assert uplift[x[:, 1] > 0.5].mean() > uplift[x[:, 1] <= 0.5].mean()


def test_qini_and_targeting():
    x, treatment, outcome, _ = _synthetic_uplift()
    learner = UpliftTLearner(random_state=3).fit(x, treatment, outcome)
    uplift = learner.predict_uplift(x)

    curve = qini_curve(outcome, treatment, uplift)
    assert len(curve["population_fraction"]) == len(outcome)
    assert curve["population_fraction"][-1] == pytest.approx(1.0)
    assert qini_coefficient(outcome, treatment, uplift) > 0

    policy = uplift_at_fraction(outcome, treatment, uplift, fraction=0.25)
    assert policy["n_selected"] == int(len(outcome) * 0.25)
    assert policy["incremental_lift"] > policy["overall_incremental_lift"]


def test_uplift_validates_inputs():
    learner = UpliftTLearner()
    with pytest.raises(RuntimeError):
        learner.predict_uplift(np.zeros((2, 2)))

    x, treatment, outcome, _ = _synthetic_uplift(200)
    with pytest.raises(ValueError):
        UpliftTLearner().fit(x, np.zeros(len(x)), outcome)

    with pytest.raises(ValueError):
        qini_curve(outcome[:10], treatment, np.zeros(len(outcome)))

    learner = UpliftTLearner().fit(x, treatment, outcome)
    with pytest.raises(ValueError):
        uplift_at_fraction(outcome, treatment, learner.predict_uplift(x), fraction=0.0)
    with pytest.raises(ValueError, match="empty"):
        qini_curve([], [], [])
    with pytest.raises(ValueError, match="equal length"):
        uplift_at_fraction([0, 1, 0, 1], [0, 1, 0, 1], [0.5, 0.2], fraction=0.5)
