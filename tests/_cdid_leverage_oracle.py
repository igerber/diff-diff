"""Treated-side variance of a ContinuousDiD dose fit, in plain matrix algebra.

Independent of the library (REGISTRY ContinuousDiD Note #18). With leverage
``h_i``, residual ``r_i`` and loading ``l_i`` of a target, a unit's error adds
``l_i^2 (r_i^2 / (1 - h_i) + h_i s^2)``: the first part is the score of the
influence function, the second a separate term with the pooled variance ``s^2``.
"""

import numpy as np


def dose_fit(X, y, w=None):
    """``(loading map A, residuals, leverages, s^2)`` of the weighted fit of y on X.

    ``A`` maps outcomes to coefficients, so a target ``v' beta`` has loadings
    ``v @ A``. ``s^2`` is the residual sum of squares over its expectation at
    unit error variance.
    """
    w = np.ones(len(y)) if w is None else w
    A = np.linalg.solve(X.T @ (w[:, None] * X), X.T * w)
    H = X @ A
    M = np.eye(len(y)) - H
    r = M @ y
    return A, r, np.diag(H), (r**2).sum() / (M**2).sum()


def hc2(r, h):
    """Residuals as the influence function uses them."""
    return r / np.sqrt(1 - h)


def absorbed(cells):
    """Variance of the separate terms of one cohort, per target.

    ``cells`` holds ``(loadings (n, K) times the cell's weight, r, h, s2)`` per
    post-treatment cell; the units' errors correlate across the cells as the
    residuals do.
    """
    out = 0.0
    for la, ra, ha, sa in cells:
        for lb, rb, hb, sb in cells:
            corr = ra @ rb / np.sqrt((ra @ ra) * (rb @ rb))
            out = out + corr * np.sqrt(sa * sb) * ((la * lb) * np.sqrt(ha * hb)[:, None]).sum(0)
    return out
