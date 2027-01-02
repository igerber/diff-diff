"""Zero-weight rows must not change a weighted logistic fit (issue #1196)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, SurveyDesign
from diff_diff.linalg import solve_logit


@pytest.mark.parametrize("far", [-999.0, 1e10, 1e15])
def test_zero_weight_row_does_not_change_the_fit(far):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    y = (rng.random(400) < 1 / (1 + np.exp(-X @ [1.0, -0.5]))).astype(float)
    beta, probs = solve_logit(X, y, weights=np.ones(400))

    diagnostics: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        beta_far, probs_far = solve_logit(
            np.vstack([X, [far, far]]),
            np.r_[y, 0.0],
            weights=np.r_[np.ones(400), 0.0],
            diagnostics_out=diagnostics,
        )

    np.testing.assert_allclose(beta_far, beta, rtol=1e-8)
    np.testing.assert_allclose(probs_far[:400], probs, rtol=1e-8)
    # The column scales ignore the row too: the normal equations stay well conditioned.
    assert diagnostics["irls_chol_fallback_iters"] == 0


@pytest.mark.filterwarnings("ignore:pweight weights normalized")
@pytest.mark.parametrize("method", ["ipw", "dr"])
def test_zero_weight_unit_does_not_change_the_att_or_se(method):
    a, b = np.repeat([-1, -1, 1, 1.0], 130), np.repeat([-1, 1, -1, 1.0], 130)
    treated = np.concatenate([np.arange(130) < k for k in (40, 65, 65, 90)]).astype(int)
    y = a + b + treated + 0.1 * (-1.0) ** np.arange(520)

    def fit(far):
        unit = {
            "unit": np.arange(521),
            "cohort": np.r_[2 * treated, 0],
            "a": np.r_[a, far],
            "b": np.r_[b, far],
            "w": np.r_[np.ones(520), 0.0],
        }
        data = pd.concat(
            [
                pd.DataFrame({**unit, "time": 1, "y": np.zeros(521)}),
                pd.DataFrame({**unit, "time": 2, "y": np.r_[y, 0.0]}),
            ]
        )
        return CallawaySantAnna(estimation_method=method).fit(
            data,
            "y",
            "unit",
            "time",
            "cohort",
            covariates=["a", "b"],
            survey_design=SurveyDesign(weights="w"),
        )

    near, far = fit(0.0), fit(1e10)
    assert np.isfinite([near.att, near.se]).all()
    assert (far.att, far.se) == pytest.approx((near.att, near.se), rel=1e-8)


def test_as_many_positive_weight_rows_as_parameters_are_enough_for_shares():
    X, y = np.array([[0.0], [1.0], [2.0]]), np.array([0.2, 0.7, 0.5])
    weights = np.array([1.0, 1.0, 0.0])
    beta, _ = solve_logit(X[:2], y[:2], weights=weights[:2], outcome_model=True)
    beta_zero, _ = solve_logit(X, y, weights=weights, outcome_model=True)
    np.testing.assert_allclose(beta_zero, beta, rtol=1e-8)
