"""Zero-weight rows must not change a weighted logistic fit (issue #1196)."""

import warnings

import numpy as np
import pytest

from diff_diff.linalg import solve_logit


@pytest.mark.parametrize("far", [-999.0, 1e10, 1e15])
def test_zero_weight_row_does_not_change_the_fit(far):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    y = (rng.random(400) < 1 / (1 + np.exp(-X @ [1.0, -0.5]))).astype(float)
    beta, probs = solve_logit(X, y, weights=np.ones(400))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        beta_far, probs_far = solve_logit(
            np.vstack([X, [far, far]]), np.r_[y, 0.0], weights=np.r_[np.ones(400), 0.0]
        )

    np.testing.assert_allclose(beta_far, beta, rtol=1e-8)
    np.testing.assert_allclose(probs_far[:400], probs, rtol=1e-8)
