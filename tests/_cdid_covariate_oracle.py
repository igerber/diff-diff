"""ContinuousDiD with covariates in plain NumPy (REGISTRY ContinuousDiD Note #19).

Independent of the library: explicit interactions of the dose terms with the raw
covariates, predictions averaged over the treated units, and influence functions
as numerical derivatives of the whole estimator with respect to unit weights.
"""

import numpy as np


def _wls(X, y, w):
    r = np.sqrt(w)[:, None]
    return np.linalg.lstsq(X * r, y * r[:, 0], rcond=None)[0]


def _logit(X, d, w):
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        b = b + np.linalg.solve(X.T @ (X * (w * p * (1 - p))[:, None]), X.T @ (w * (d - p)))
    return 1 / (1 + np.exp(-X @ b))


class Terms:
    """Dose terms: indicators of ``levels``, or a polynomial of ``degree`` (a spline without knots)."""

    def __init__(self, levels=None, degree=3):
        self.levels, self.degree = levels, degree

    def value(self, d):
        if self.levels is not None:
            return (np.asarray(d)[:, None] == self.levels).astype(float)
        return (np.asarray(d)[:, None] - 2.0) ** np.arange(self.degree + 1)

    def slope(self, d):
        k = np.arange(self.degree + 1)
        return k * (np.asarray(d)[:, None] - 2.0) ** np.maximum(k - 1, 0)


def overall_att(dy, X, treated, w, method):
    """Regression-adjusted, or doubly robust, ATT of one cell."""
    one = np.column_stack([np.ones(len(dy)), X])
    c = ~treated
    resid = dy - one @ _wls(one[c], dy[c], w[c])
    att = np.average(resid[treated], weights=w[treated])
    if method == "dr":
        p = _logit(one, treated.astype(float), w)
        att -= np.average(resid[c], weights=(w * p / (1 - p))[c])
    return att


def cell(dy, X, dose, treated, w, terms, grid, method):
    """``[overall ATT, overall ACRT, ATT(grid), ACRT(grid)]`` of one cell."""
    att = overall_att(dy, X, treated, w, method)
    d, Xt, y, wt = dose[treated], X[treated], dy[treated], w[treated]
    B = terms.value(d)
    inter = [B * Xt[:, [j]] for j in range(X.shape[1])]
    coef = _wls(np.hstack([B] + inter), y, wt).reshape(X.shape[1] + 1, -1)
    # The prediction averaged over the treated units' covariates.
    term = coef[0] + np.average(Xt, axis=0, weights=wt) @ coef[1:]
    level = att - np.average(y, weights=wt)
    if terms.levels is not None:
        curve = np.r_[0.0, term + level]  # ATT(0) = 0
        steps = np.diff(curve) / np.diff(np.r_[0.0, terms.levels])
        at = lambda x: steps[np.searchsorted(terms.levels, x)]  # noqa: E731
    else:
        at = lambda x: terms.slope(x) @ term  # noqa: E731
    acrt = np.average(at(d), weights=wt)
    return np.r_[att, acrt, terms.value(grid) @ term + level, at(grid)]


def estimate(Y, X, dose, cohort, w, terms, grid, method="reg"):
    """Aggregate over cohorts; ``Y`` has one column per period 1, 2, ..."""
    total, mass = 0.0, 0.0
    for g in np.unique(cohort[cohort > 0]):
        use = (cohort == g) | (cohort == 0)
        cells = [
            cell(
                (Y[:, t - 1] - Y[:, g - 2])[use],
                X[use],
                dose[use],
                cohort[use] == g,
                w[use],
                terms,
                grid,
                method,
            )
            for t in range(g, Y.shape[1] + 1)
        ]
        share = w[cohort == g].sum()
        total, mass = total + share * np.mean(cells, axis=0), mass + share
    return total / mass


def influence(*args, method="reg", step=1e-4):
    """Units x targets: the derivative of ``estimate`` in each unit's weight, at weights 1."""
    Y, X, dose, cohort, terms, grid = args
    rows = []
    for i in range(len(dose)):
        ends = []
        for sign in (1, -1):
            w = np.ones(len(dose))
            w[i] += sign * step
            ends.append(estimate(Y, X, dose, cohort, w, terms, grid, method))
        rows.append((ends[0] - ends[1]) / (2 * step))
    return np.array(rows)


def panel(cohorts, n_control=60, seed=0, discrete=False, p=2, periods=3, n_per=60):
    """Arrays of a panel where the first covariate drives trend, dose and effect."""
    rng = np.random.default_rng(seed)
    cohort = np.r_[np.repeat(cohorts, n_per), np.zeros(n_control, dtype=int)]
    n = len(cohort)
    X = rng.normal(size=(n, p))
    u = 0.7 * X[:, 0] + rng.normal(size=n)
    dose = np.zeros(n)
    for g in cohorts:
        at = np.flatnonzero(cohort == g)
        q = (np.argsort(np.argsort(u[at])) + 0.5) / len(at)
        dose[at] = np.array([1.0, 2.0, 3.5])[(3 * q).astype(int)] if discrete else 1 + 2 * q
    t = np.arange(1, periods + 1)
    on = (cohort[:, None] > 0) & (t >= cohort[:, None])
    effect = (dose * (1 + 0.5 * X[:, 0]))[:, None] * on
    Y = rng.normal(size=(n, 1)) + (0.5 + 0.5 * X[:, [0]]) * t + effect + rng.normal(size=on.shape)
    return Y, X, dose, cohort


def frame(Y, X, dose, cohort):
    import pandas as pd

    n, periods = Y.shape
    data = pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n), periods),
            "period": np.tile(np.arange(1, periods + 1), n),
            "first_treat": np.repeat(cohort, periods),
            "dose": np.repeat(dose, periods),
            "outcome": Y.ravel(),
        }
    )
    for j in range(X.shape[1]):
        data[f"x{j + 1}"] = np.repeat(X[:, j], periods)
    return data
