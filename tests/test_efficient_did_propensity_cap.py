import warnings

import numpy as np

from diff_diff.efficient_did_covariates import estimate_inverse_propensity_sieve


def test_zero_weight_units_do_not_raise_the_inverse_propensity_cap():
    X = np.random.default_rng(0).normal(size=(100, 1))
    group = X[:, 0] > 1.2  # no overlap: 1/p explodes away from the group
    w = np.ones(100)
    w[40:] = 0.0  # only 40 units carry weight

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s_hat = estimate_inverse_propensity_sieve(X, group, unit_weights=w)

    assert s_hat.max() <= 40
