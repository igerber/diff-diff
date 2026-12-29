import warnings

import numpy as np

from diff_diff.efficient_did_covariates import estimate_inverse_propensity_sieve


def test_zero_weight_units_do_not_raise_the_inverse_propensity_cap():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 1))
    group = np.zeros(100, dtype=bool)
    group[:2] = True  # rare group: the estimate of 1/p is near 50
    w = np.ones(100)
    w[40:] = 0.0  # only 40 units carry weight

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s_hat = estimate_inverse_propensity_sieve(X, group, unit_weights=w)

    assert s_hat.max() <= 40
