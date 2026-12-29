"""ContinuousDiD with ``covariates=``: bias and coverage of the dose curve (issue #1307).

Dose assignment and the effect both depend on a covariate, so a curve that keeps each
dose group's own covariate mix is not ``ATT(d)``. The process:

- ``x ~ N(0, 1)``; treated with probability 0.5;
- ``u = 0.7 x + N(0, 1)``, ``q = Phi(u / sqrt(1.49))``; dose ``1 + floor(3 q)``
  (discrete) or ``1 + 1.5 q`` (default cubic spline);
- ``dY = 1 + 0.5 x + D (1 + 0.5 x) + N(0, 1)``, so that ``ATT(d) = d`` and every slope is 1.

Reports, per arm, the bias, the sampling SD, the mean SE and the coverage of the 95%
interval (analytical) of the overall ACRT and of ``ATT(2)``. ``--full`` adds 400 draws,
n = 1000, and the cost arms: no effect heterogeneity with 1 and with 4 covariates, and
how often a rare category withholds a dose level.

Overall ACRT with ``--full`` (true value 1; ``reg`` and ``dr`` agree), and the same
script at commit 734991126, before the curve was averaged over all treated units:

==================================  =====================  =====================
arm                                 bias / SD / coverage   before
==================================  =====================  =====================
discrete, n = 300                   +0.003 / 0.075 / 0.96  +0.315 / 0.094 / 0.09
spline, n = 300                     +0.011 / 0.522 / 0.96  +1.449 / 0.458 / 0.12
discrete, n = 1000                  +0.004 / 0.040 / 0.96  +0.315 / 0.053 / 0.00
spline, n = 1000                    +0.007 / 0.290 / 0.95  +1.452 / 0.264 / 0.00
discrete, homogeneous, 1 covariate  +0.000 / 0.064 / 0.97  -0.001 / 0.058 / 0.97
discrete, homogeneous, 4            -0.000 / 0.065 / 0.97  -0.001 / 0.058 / 0.97
spline, homogeneous, 1              +0.008 / 0.526 / 0.96  +0.011 / 0.385 / 0.95
spline, homogeneous, 4              +0.001 / 0.573 / 0.97  +0.008 / 0.389 / 0.95
==================================  =====================  =====================

Share of draws that lack a category among equally likely ones, 20 units at the dose:
0.010 with 4 categories, 0.160 with 6, 0.778 with 10.

Run: ``python benchmarks/python/cdid_covariate_curve_repro.py [--full]``
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from diff_diff import ContinuousDiD


def panel(seed, n, discrete, slope=0.5, extra=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    treated = rng.random(n) < 0.5
    q = norm.cdf((0.7 * x + rng.normal(size=n)) / np.sqrt(1.49))
    dose = np.where(treated, 1 + np.floor(3 * q) if discrete else 1 + 1.5 * q, 0.0)
    change = 1 + 0.5 * x + dose * (1 + slope * x) + rng.normal(size=n)
    columns = {"x": x, **{f"z{k}": rng.normal(size=n) for k in range(extra)}}
    base = pd.DataFrame(
        {"unit": np.arange(n), "first_treat": np.where(treated, 2, 0), "dose": dose, **columns}
    )
    data = pd.concat(
        [base.assign(period=1, outcome=0.0), base.assign(period=2, outcome=change)],
        ignore_index=True,
    )
    return data, list(columns)


def arm(reps, n, discrete, method="reg", slope=0.5, extra=0):
    kw = dict(treatment_type="discrete") if discrete else dict(dvals=np.array([1.5, 2.0]))
    rows = []
    for seed in range(reps):
        data, names = panel(seed, n, discrete, slope, extra)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ContinuousDiD(estimation_method=method, **kw).fit(
                data, "outcome", "unit", "period", "first_treat", "dose", covariates=names
            )
        att = res.dose_response_att
        lo, hi = np.asarray(att.conf_int_lower)[1], np.asarray(att.conf_int_upper)[1]
        rows.append(
            [
                [res.overall_acrt, res.overall_acrt_se, *res.overall_acrt_conf_int],
                [att.effects[1], att.se[1], lo, hi],
            ]
        )
    return np.array(rows, dtype=float)


def report(label, draws):
    for k, (name, truth) in enumerate((("overall ACRT", 1.0), ("ATT(2)", 2.0))):
        est, se, lo, hi = draws[:, k].T
        ok = np.isfinite(se)
        cover = np.mean((lo[ok] <= truth) & (truth <= hi[ok]))
        print(
            f"{label:42s} {name:13s} bias {est[ok].mean() - truth:+.3f}  "
            f"SD {est[ok].std(ddof=1):.3f}  mean SE {se[ok].mean():.3f}  "
            f"coverage {cover:.3f}  withheld {np.mean(~ok):.2f}",
            flush=True,
        )


def rare_categories(draws=1000):
    """Share of draws in which a dose level cannot identify a category dummy's slope."""
    rng = np.random.default_rng(0)
    for units in (20, 50, 100):
        shares = []
        for categories in (2, 4, 6, 10):
            draw = rng.integers(categories, size=(draws, units))
            seen = np.array([len(np.unique(row)) for row in draw])
            shares.append(f"{categories}: {np.mean(seen < categories):.3f}")
        print(f"{units} units at the dose, categories: share withheld  " + "  ".join(shares))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    full = parser.parse_args().full
    reps = 400 if full else 100
    for n in (300, 1000) if full else (300,):
        for discrete in (True, False):
            for method in ("reg", "dr"):
                label = f"{'discrete' if discrete else 'spline'}, {method}, n = {n}"
                report(label, arm(reps, n, discrete, method))
    if full:
        for discrete in (True, False):
            for extra in (0, 3):
                label = (
                    f"{'discrete' if discrete else 'spline'}, homogeneous, {1 + extra} covariates"
                )
                report(label, arm(reps, 300, discrete, slope=0.0, extra=extra))
        rare_categories()


if __name__ == "__main__":
    main()
