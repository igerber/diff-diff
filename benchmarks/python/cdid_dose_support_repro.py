#!/usr/bin/env python3
"""ContinuousDiD dose curves outside a cohort's own dose range.

The library's ATT(d) averages each cohort's cell curves with fixed cohort
shares, ``ATT(d) = sum_g P(G=g | treated) mean_t ATT_gt(d)``. At a dose that a
cohort never received, that cohort's curve is extrapolated (clamped to the
boundary knots, or the fitted polynomial continued), so the average is not
identified there (REGISTRY, ContinuousDiD, Deviation #16). This script
measures the bias and coverage of the reported curve at such doses.

Design: cohorts 2 and 3 of 60 units each, 60 never-treated, periods 1 to 3,
``y = a_i + 0.5 t + effect + N(0, 0.3^2)`` with ``a_i ~ N(0, 1)``; cohort 2's
effect is ``d^2``, cohort 3's is ``1 + 3 d``, so the fixed-share truth is
``0.5 d^2 + 0.5 (1 + 3 d)``. Seeds ``0..n-1`` (default 200),
``default_rng(seed)``.

- ``disjoint``: doses U(1, 2.4) and U(2.6, 4), ``dvals=[1.5, 3.5]``; each dose
  lies outside one cohort's range. Run at ``degree=1`` and ``degree=3``.
- ``overlap`` (reference): doses U(1, 3) and U(2, 4), ``dvals=[2.5]``, inside
  both ranges, ``degree=1``.

``--without-guard`` replaces the rule (the dose-support mask and the clip of
the default grid) with a no-op, which reproduces the library's output before
it: the ``disjoint`` arms then report biased values with finite SEs and no
warning. With the rule they report NaN with a warning; the reference arm is
unchanged.

Run: ``python benchmarks/python/cdid_dose_support_repro.py [--without-guard] [n]``.
"""

import sys
import warnings

import numpy as np
import pandas as pd

from diff_diff import ContinuousDiD


def truth(d):
    return 0.5 * d**2 + 0.5 * (1.0 + 3.0 * d)


def panel(seed, ranges):
    rng = np.random.default_rng(seed)
    rows = []
    uid = 0
    effects = {2: lambda d: d**2, 3: lambda d: 1.0 + 3.0 * d}
    for g in (2, 3, 0):
        for _ in range(60):
            d = rng.uniform(*ranges[g]) if g else 0.0
            a = rng.normal()
            for t in (1, 2, 3):
                eff = effects[g](d) if g and t >= g else 0.0
                rows.append((uid, t, g, d, a + 0.5 * t + eff + rng.normal(0, 0.3)))
            uid += 1
    return pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])


def run_arm(ranges, dvals, degree, n):
    est, se, warned = [], [], 0
    for seed in range(n):
        df = panel(seed, ranges)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = ContinuousDiD(degree=degree, num_knots=0, dvals=np.asarray(dvals)).fit(
                df, "outcome", "unit", "period", "first_treat", "dose"
            )
        warned += any("not identified at doses outside" in str(x.message) for x in w)
        est.append(r.dose_response_att.effects)
        se.append(r.dose_response_att.se)
    return np.array(est), np.array(se), warned


def report(name, dvals, est, se, warned, n):
    print(f"{name}: warned in {warned}/{n} fits")
    for j, d in enumerate(dvals):
        e, s = est[:, j], se[:, j]
        if np.all(np.isnan(e)):
            print(f"  ATT({d}): NaN in all fits (truth {truth(d):.2f})")
            continue
        cover = np.mean(np.abs(e - truth(d)) < 1.96 * s)
        print(
            f"  ATT({d}): mean {e.mean():.2f} truth {truth(d):.2f}, SD {e.std():.2f}, "
            f"mean SE {s.mean():.2f}, 95% coverage {cover:.2f}"
        )


def main():
    args = [a for a in sys.argv[1:] if a != "--without-guard"]
    n = int(args[0]) if args else 200
    if "--without-guard" in sys.argv:
        ContinuousDiD._dose_support = lambda self, precomp, cw, dvals, ld: (
            np.zeros(len(dvals), dtype=bool),
            {"cohorts": {}, "common": None},
        )
        ContinuousDiD._clip_default_grid = lambda self, precomp, grid, *a: grid
    disjoint = {2: (1.0, 2.4), 3: (2.6, 4.0)}
    overlap = {2: (1.0, 3.0), 3: (2.0, 4.0)}
    for degree in (1, 3):
        dv = [1.5, 3.5]
        est, se, warned = run_arm(disjoint, dv, degree, n)
        report(f"disjoint, degree={degree}", dv, est, se, warned, n)
    est, se, warned = run_arm(overlap, [2.5], 1, n)
    report("overlap (reference), degree=1", [2.5], est, se, warned, n)


if __name__ == "__main__":
    main()
