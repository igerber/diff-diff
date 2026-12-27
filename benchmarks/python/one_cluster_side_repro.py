#!/usr/bin/env python3
"""Standard errors when one side of a comparison is a single unit.

REGISTRY.md, "Numerical conventions (all estimators)", Note "one cluster or unit on a
side". Each unit gets a N(0, 1) level shift at treatment on top of N(0, 1) noise, and there
is no effect. For every fit the script prints the mean reported standard error, the true
spread of the estimate, the share of panels with p < 0.05 and the share with no inference.

Run on a version from before the rule (``PYTHONPATH=<old checkout>``, from another
directory) to see the standard errors that the rule withholds.

Run: ``python benchmarks/python/one_cluster_side_repro.py`` (about a minute).
"""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import diff_diff
from diff_diff import (
    DifferenceInDifferences,
    LPDiD,
    StackedDiD,
    SunAbraham,
    TwoWayFixedEffects,
)

PERIODS, START, PANELS = 7, 4, 100
SIDES = {"1 treated, 20 comparison": (1, 20), "20 treated, 1 comparison": (20, 1)}
SIDES["10 treated, 10 comparison"] = (10, 10)


def panel(n_treated, n_comparison, seed):
    rng = np.random.default_rng(seed)
    n = n_treated + n_comparison
    unit, t = np.repeat(np.arange(n), PERIODS), np.tile(np.arange(PERIODS), n)
    d, post = (unit < n_treated).astype(int), (t >= START).astype(int)
    y = rng.normal(size=n * PERIODS) + rng.normal(size=n)[unit] * post
    return pd.DataFrame(
        dict(
            unit=unit,
            t=t,
            d=d,
            post=post,
            on=d * post,
            g=START * d,
            y=y,
            lat=unit / 2,
            lon=unit / 3,
        )
    )


def _twfe(df, fit=None, **kw):
    return TwoWayFixedEffects(**kw).fit(df, "y", "d", post="post", unit="unit", **(fit or {}))


CONLEY = dict(
    vcov_type="conley", conley_coords=("lat", "lon"), conley_cutoff_km=100.0, conley_lag_cutoff=1
)
FITS = {
    "DifferenceInDifferences(cluster=unit)": lambda df: DifferenceInDifferences(cluster="unit").fit(
        df, "y", "d", "post"
    ),
    "TwoWayFixedEffects": _twfe,
    "TwoWayFixedEffects(cluster=False)": lambda df: _twfe(df, cluster=False),
    "TwoWayFixedEffects(classical)": lambda df: _twfe(df, vcov_type="classical"),
    "TwoWayFixedEffects(conley)": lambda df: _twfe(df, {"time": "t"}, **CONLEY),
    "StackedDiD": lambda df: StackedDiD(kappa_pre=2, kappa_post=2).fit(df, "y", "unit", "t", "g"),
    "LPDiD": lambda df: LPDiD(pre_window=2, post_window=2).fit(df, "y", "unit", "t", "on"),
    "SunAbraham": lambda df: SunAbraham().fit(df, "y", "unit", "t", "g"),
    "SunAbraham(cluster=False)": lambda df: SunAbraham(cluster=False).fit(
        df, "y", "unit", "t", "g"
    ),
}


def cell(task):
    sizes, name = task
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(PANELS):
            r = FITS[name](panel(*SIDES[sizes], seed))
            out.append((r.att, r.se, r.p_value))
    att, se, p = np.array(out, dtype=float).T
    none = np.isnan(se)
    if none.all():
        return f"  {name:40s}    -   {att.std(ddof=1):5.2f}     -    {none.mean():4.0%}"
    return (
        f"  {name:40s} {np.nanmean(se):5.2f}  {att.std(ddof=1):5.2f}  "
        f"{(p[~none] < 0.05).mean():5.0%}   {none.mean():4.0%}"
    )


if __name__ == "__main__":
    print(diff_diff.__file__)
    tasks = [(sizes, name) for sizes in SIDES for name in FITS]
    with ProcessPoolExecutor() as pool:
        for (sizes, name), line in zip(tasks, pool.map(cell, tasks)):
            if name == next(iter(FITS)):
                print(f"{sizes}\n  {'':40s} mean SE spread p<.05  withheld")
            print(line)
