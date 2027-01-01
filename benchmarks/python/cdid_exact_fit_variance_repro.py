#!/usr/bin/env python3
"""ContinuousDiD standard errors when the dose regression fits a treated unit exactly.

A treated unit at leverage 1 in a cell's dose-response regression (the only
unit of its cohort at a discrete dose level, or the only one that pins part of
the spline) has a zero residual, so the influence function carries none of its
error; a cohort's only treated unit also has a zero binarized-ATT score. The
library adds a model-based plug-in variance for that error (REGISTRY,
ContinuousDiD, Note #14). This script measures the reported SEs against the
sampling SD of the estimates, and the coverage of the analytical and the
bootstrap-percentile 95% intervals.

Outcome ``y_it = a_i + 0.5 t + 1{t >= g} tau(D_i) + e_it``, ``a_i ~ N(0, 1)``,
``e_it ~ N(0, s^2)`` i.i.d.; periods 1 to 4, never-treated controls; seeds
``0..n-1`` (default 200), ``default_rng(seed)``; ``n_bootstrap=199``.

- ``discrete``: cohort 2 has 20 units at dose 1, 19 at dose 3 and one at dose
  2; cohort 3 has 13, 14 and 13 at doses 1, 2, 3; 60 never-treated;
  ``tau(d) = 2 d``, ``s = 1``; target ATT(2) = 4.
- ``spline``: one cohort (g = 2) of 14, 14 and 13 units at doses 1, 2, 3 and
  one at dose 4, 60 never-treated; default cubic, ``tau(d) = 1 + d^2 / 2``,
  ``s = 0.3``, ``dvals = [2, 3, 4]``; target ATT(4) = 9.
- ``lone``: discrete, every treated unit at dose 1; cohort 2 has 40 units,
  cohort 3 one; 60 never-treated; ``tau = 2``, ``s = 1``; targets the overall
  ATT and the e = 0 event-study bin (both 2).
- ``reg`` / ``dr``: the discrete arm plus ``x ~ N(0, 1)`` entering as
  ``0.5 x t``, ``covariates=["x"]``, and two units at dose 2 in cohort 2 (18 at
  dose 3): together they fit the level and the slope in ``x`` there exactly
  (one unit does not identify them, Note #19). How far ``x`` is extrapolated
  differs between draws, so read the coverage, not the mean SE.
- ``weights``: the discrete arm with survey weights ``U(0.5, 2)``.
- ``strata``: the discrete arm in two strata (no FPC).
- ``hetero``: the discrete arm with ``s = 2`` for the dose-2 unit (the
  homoskedasticity assumption fails).

With several post-treatment cells the unit's term is bounded across them
(Note #14), so the arms with three post cells over-cover by design.

``--without-guard`` removes the term, and for the ``strata`` arm the missing design
variance (Note #20) and the jackknife of the means (Note #21), which reproduces the library's output before them.

Run: ``python benchmarks/python/cdid_exact_fit_variance_repro.py [--without-guard] [n]``.
"""

import sys
import warnings

import numpy as np
import pandas as pd

import diff_diff.continuous_did as cdid
from diff_diff import ContinuousDiD, SurveyDesign

PERIODS = (1, 2, 3, 4)
DISCRETE = {2: [1.0] * 20 + [3.0] * 19 + [2.0], 3: [1.0] * 13 + [2.0] * 14 + [3.0] * 13}
DISCRETE_X = {2: [1.0] * 20 + [3.0] * 18 + [2.0] * 2, 3: DISCRETE[3]}
SPLINE = {2: [1.0] * 14 + [2.0] * 14 + [3.0] * 13 + [4.0]}
LONE = {2: [1.0] * 40, 3: [1.0]}


def panel(seed, spec, tau, s=1.0, x=False, s_unit=None):
    rng = np.random.default_rng(seed)
    rows, uid = [], 0
    for g, doses in list(spec.items()) + [(0, [0.0] * 60)]:
        for d in doses:
            a, xi = rng.normal(), rng.normal()
            sd = s_unit if (s_unit is not None and g == 2 and d == 2.0) else s
            for t in PERIODS:
                y = a + 0.5 * t + (tau(d) if g and t >= g else 0.0) + rng.normal(0, sd)
                if x:
                    y += 0.5 * xi * t
                rows.append((uid, t, g, d, y, xi))
            uid += 1
    df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x"])
    w = pd.Series(rng.uniform(0.5, 2.0, uid))
    df["w"] = df["unit"].map(w)
    df["stratum"] = df["unit"] % 2
    return df


def fit(df, n_boot, est_kw, fit_kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = ContinuousDiD(n_bootstrap=n_boot, seed=1, **est_kw)
        return est.fit(df, "outcome", "unit", "period", "first_treat", "dose", **fit_kw)


def targets(res, which, n_boot):
    """(estimate, se, ci) of the arm's target."""
    if which == "att_d":
        c = res.dose_response_att
        j = -1 if len(c.dose_grid) == 3 and c.dose_grid[-1] == 4.0 else 1
        return c.effects[j], c.se[j], (c.conf_int_lower[j], c.conf_int_upper[j])
    if which == "overall":
        return res.att, res.se, res.conf_int
    if n_boot:
        row = res.event_study_effects[0]
        return row["effect"], row["se"], row["conf_int"]
    es = res.aggregate("event_study").to_dataframe().set_index("event_time")
    ci = (es.loc[0, "conf_int_lower"], es.loc[0, "conf_int_upper"])
    return es.loc[0, "att"], es.loc[0, "se"], ci


def run(name, spec, tau, truth, which, n, est_kw=None, fit_kw=None, **panel_kw):
    est_kw, fit_kw = est_kw or {}, fit_kw or {}
    out = {0: [], 199: []}
    for seed in range(n):
        df = panel(seed, spec, tau, **panel_kw)
        for n_boot in (0, 199):
            est, se, ci = targets(fit(df, n_boot, est_kw, fit_kw), which, n_boot)
            out[n_boot].append((est, se, ci[0] <= truth <= ci[1]))
    a = np.array([r[:2] for r in out[0]], dtype=float)
    b = np.array([r[:2] for r in out[199]], dtype=float)
    print(
        f"{name:10s} {which:8s} mean {a[:, 0].mean():7.3f}  SD {a[:, 0].std(ddof=1):6.3f}  "
        f"SE {np.nanmean(a[:, 1]):6.3f}  cov {np.mean([r[2] for r in out[0]]):.3f}  |  "
        f"boot SE {np.nanmean(b[:, 1]):6.3f}  cov {np.mean([r[2] for r in out[199]]):.3f}"
    )


def main():
    args = sys.argv[1:]
    if "--without-guard" in args:
        args.remove("--without-guard")

        def _empty(self, precomp, cell):
            k = 2 + 2 * cell["Psi_eval"].shape[0]
            return np.zeros(0, dtype=int), np.zeros((0, k)), np.zeros(k, dtype=bool)

        ContinuousDiD._missing_error_terms = _empty
        original = cdid._design_missing_variance

        def _no_design_term(*a):
            out = original(*a)
            return {**out, "rows": out["rows"][:0], "withheld": False}

        cdid._design_missing_variance = _no_design_term
        cdid._jackknife_means = lambda *a: None
        print("rule: OFF (term removed)")
    else:
        print("rule: on")
    n = int(args[0]) if args else 200
    disc = dict(est_kw=dict(treatment_type="discrete", dvals=np.array([1.0, 2.0, 3.0])))
    lin = lambda d: 2.0 * d  # noqa: E731
    run("discrete", DISCRETE, lin, 4.0, "att_d", n, **disc)
    run(
        "spline",
        SPLINE,
        lambda d: 1 + d**2 / 2,
        9.0,
        "att_d",
        n,
        est_kw=dict(dvals=np.array([2.0, 3.0, 4.0])),
        s=0.3,
    )
    lone = dict(est_kw=dict(treatment_type="discrete"))
    run("lone", LONE, lambda d: 2.0, 2.0, "overall", n, **lone)
    run("lone", LONE, lambda d: 2.0, 2.0, "es0", n, **lone)
    for method in ("reg", "dr"):
        kw = dict(
            est_kw=dict(disc["est_kw"], estimation_method=method),
            fit_kw=dict(covariates=["x"]),
        )
        run(method, DISCRETE_X, lin, 4.0, "att_d", n, x=True, **kw)
    run(
        "weights",
        DISCRETE,
        lin,
        4.0,
        "att_d",
        n,
        fit_kw=dict(survey_design=SurveyDesign(weights="w")),
        **disc,
    )
    run(
        "strata",
        DISCRETE,
        lin,
        4.0,
        "att_d",
        n,
        fit_kw=dict(survey_design=SurveyDesign(weights="w", strata="stratum")),
        **disc,
    )
    run("hetero", DISCRETE, lin, 4.0, "att_d", n, s_unit=2.0, **disc)


if __name__ == "__main__":
    main()
