#!/usr/bin/env python3
"""ContinuousDiD survey variance when treated units share one PSU.

Under a survey design the treated scores of a (g, t) cell are centered within
its treated units (and, on the saturated path, within each dose level). When
all of them lie in one PSU, that PSU's score total is zero and a shock it
shares never reaches the variance. This script measures the sampling SD of
the estimates against the mean reported SE (REGISTRY, ContinuousDiD, Note on
unidentified treated-side variance).

Design: PSU-period shocks N(0, 1), unit noise N(0, 0.3^2) in each period,
``y = d * 1{treated and t >= g} + shocks + noise``, ``SurveyDesign(psu=...)``
with unit weights, 20 never-treated units in five PSUs of 4 (eight PSUs in
the two-cohort arm). Seeds ``0..n-1`` (default 200), ``default_rng(seed)``.

- ``one_psu``: two periods, one cohort of 20 (doses U(0.5, 2)) in one PSU,
  ``degree=1``; overall ATT.
- ``two_cohorts``: periods 1 to 3, cohorts 2 and 3 of 16, each in its own
  PSU, ``degree=1``; overall ATT.
- ``discrete_level``: two periods, one cohort of 30 at doses 1, 2, 3 over ten
  PSUs, except that every unit at dose 2 is in one PSU,
  ``treatment_type="discrete"``; ``ATT(2)``.
- ``spread`` (reference): two periods, one cohort of 20 over ten PSUs of 2,
  ``degree=1``; overall ATT, identified.

``--without-guard`` replaces the rule with a no-op and leaves out the missing design
variance (Note #20) and the jackknife of the means (Note #21), which reproduces the library's output before them (the rule
only marks which targets to withhold):
the first three arms then report a finite, too-small SE with no warning.
With the rule they report NaN with a warning; the reference arm is unchanged.

Run: ``python benchmarks/python/cdid_treated_psu_variance_repro.py [--without-guard] [n]``.
"""

import sys
import warnings

import numpy as np
import pandas as pd

import diff_diff.continuous_did as cdid
from diff_diff import ContinuousDiD, SurveyDesign


def panel(seed, arm):
    """One replication of ``arm`` as a long panel with a ``psu`` column."""
    rng = np.random.default_rng(seed)
    n_ctrl_psu = 8 if arm == "two_cohorts" else 5
    units = [(0, 0.0, 100 + i % n_ctrl_psu) for i in range(4 * n_ctrl_psu)]
    if arm == "one_psu":
        units += [(2, rng.uniform(0.5, 2.0), 0) for _ in range(20)]
    elif arm == "spread":
        units += [(2, rng.uniform(0.5, 2.0), i // 2) for i in range(20)]
    elif arm == "two_cohorts":
        units += [(2, rng.uniform(0.5, 2.0), 0) for _ in range(16)]
        units += [(3, rng.uniform(0.5, 2.0), 1) for _ in range(16)]
    elif arm == "discrete_level":
        for i in range(30):
            d = float(1 + i % 3)
            units.append((2, d, 0 if d == 2.0 else 1 + i % 10))
    else:
        raise ValueError(arm)
    periods = (1, 2, 3) if arm == "two_cohorts" else (1, 2)
    psus = sorted({p for _, _, p in units})
    shock = {(p, t): rng.normal() for p in psus for t in periods}
    rows = []
    for u, (g, d, p) in enumerate(units):
        alpha = rng.normal()
        for t in periods:
            on = g > 0 and t >= g
            y = alpha + (d if on else 0.0) + shock[(p, t)] + rng.normal(0.0, 0.3)
            rows.append((u, t, g, d, y, p))
    return pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "psu"])


ARMS = {
    # arm: (estimator kwargs, target, true value)
    # The overall ATT targets E[D | treated] = 1.25 for doses U(0.5, 2).
    "one_psu": (dict(degree=1), "att", 1.25),
    "two_cohorts": (dict(degree=1), "att", 1.25),
    "discrete_level": (dict(treatment_type="discrete"), "att_d2", 2.0),
    "spread": (dict(degree=1), "att", 1.25),
}


def run_arm(arm, n=200):
    """Monte Carlo summary of one arm: SD, mean SE, NaN count, coverage.

    Coverage uses the reported 95% intervals (survey t critical values).
    """
    kw, target, truth = ARMS[arm]
    est, se, true_vals, lo, hi = [], [], [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for seed in range(n):
            df = panel(seed, arm)
            r = ContinuousDiD(**kw).fit(
                df,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=SurveyDesign(psu="psu"),
            )
            if target == "att":
                est.append(r.att)
                se.append(r.se)
                lo.append(r.conf_int[0])
                hi.append(r.conf_int[1])
                true_vals.append(truth)
            else:
                curve = r.dose_response_att
                j = int(np.flatnonzero(np.isclose(curve.dose_grid, 2.0))[0])
                est.append(curve.effects[j])
                se.append(curve.se[j])
                lo.append(curve.conf_int_lower[j])
                hi.append(curve.conf_int_upper[j])
                true_vals.append(truth)
    est, se, true_vals = np.asarray(est), np.asarray(se), np.asarray(true_vals)
    sd = float(np.std(est, ddof=1))
    finite = np.isfinite(se)
    mean_se = float(np.mean(se[finite])) if finite.any() else float("nan")
    covered = (np.asarray(lo) <= true_vals) & (true_vals <= np.asarray(hi))
    coverage = float(np.mean(covered[finite])) if finite.any() else float("nan")
    return {
        "sd": sd,
        "mean_se": mean_se,
        "ratio": mean_se / sd,
        "n_nan": int(np.sum(~finite)),
        "coverage": coverage,
        "n": n,
    }


def main(n=200):
    for arm in ARMS:
        s = run_arm(arm, n)
        print(
            f"{arm:15s} SD={s['sd']:.3f} meanSE={s['mean_se']:.3f} "
            f"ratio={s['ratio']:.2f} coverage={s['coverage']:.3f} NaN={s['n_nan']}/{s['n']}"
        )


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--without-guard" in args:
        ContinuousDiD._treated_variance_rule = lambda self, *a, **k: (False, None, [])
        original = cdid._design_missing_variance

        def _no_design_term(*a):
            out = original(*a)
            return {**out, "rows": out["rows"][:0], "withheld": False}

        cdid._design_missing_variance = _no_design_term
        cdid._rests_on_one_unit = lambda *a: False
        cdid._jackknife_means = lambda *a: None
    numbers = [a for a in args if a.isdigit()]
    main(int(numbers[0]) if numbers else 200)
