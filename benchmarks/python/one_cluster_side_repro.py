#!/usr/bin/env python3
"""Standard errors when one side of a comparison is a single unit.

REGISTRY.md, "Numerical conventions (all estimators)", Note "one cluster or unit on a
side". Each unit gets a N(0, 1) level shift at treatment on top of N(0, 1) noise, and there
is no effect. In the last two designs there are two cohorts: one has a single unit, or a single
unit is never treated. The shifts come with the cohort's own start (never treated: period 4 or 5). For every fit the script prints the mean reported standard error, the true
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
    EfficientDiD,
    ImputationDiD,
    LPDiD,
    LWDiD,
    StackedDiD,
    SunAbraham,
    TwoStageDiD,
    TwoWayFixedEffects,
    WooldridgeDiD,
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


def cohorts(sizes, seed):
    """Cohorts that start at 4 and 5, and never-treated units."""
    rng = np.random.default_rng(seed)
    g = np.repeat([4, 5, 0], sizes)
    shift = np.where(g > 0, g, rng.choice([4, 5], size=len(g)))
    unit, t = np.repeat(np.arange(len(g)), PERIODS), np.tile(np.arange(PERIODS), len(g))
    y = rng.normal(size=len(unit)) + rng.normal(size=len(g))[unit] * (t >= shift[unit])
    return pd.DataFrame(
        dict(unit=unit, t=t, g=g[unit], on=((g[unit] > 0) & (t >= g[unit])).astype(int), y=y)
    )


def _twfe(df, fit=None, **kw):
    return TwoWayFixedEffects(**kw).fit(df, "y", "d", post="post", unit="unit", **(fit or {}))


def _etwfe(df, **kw):
    return WooldridgeDiD(**kw).fit(df, "y", "unit", "t", first_treat="g")


def _imputed(cls, df, **kw):
    return cls(**kw).fit(df, "y", "unit", "t", "g")


def _lwdid(df, common=False, **kw):
    timing = {} if common else dict(first_treat="g")
    return LWDiD(**kw).fit(df, "y", "unit", "t", treatment="on", **timing)


def _edid(df, **kw):
    return EfficientDiD(**kw).fit(df, "y", "unit", "t", "g")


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
    "WooldridgeDiD": lambda df: _etwfe(df),
    "WooldridgeDiD(n_bootstrap=100)": lambda df: _etwfe(df, n_bootstrap=100, seed=1),
    "LWDiD(hc1)": lambda df: _lwdid(df),
    "LWDiD(hc1, common, bootstrap)": lambda df: _lwdid(df, True, n_bootstrap=100, seed=1),
    "LWDiD(classical, common)": lambda df: _lwdid(df, True, vcov_type="classical"),
    "LWDiD(classical, common, bootstrap)": lambda df: _lwdid(
        df, True, vcov_type="classical", n_bootstrap=100, seed=1
    ),
    "EfficientDiD": lambda df: _edid(df),
    "EfficientDiD(pt_assumption='post')": lambda df: _edid(df, pt_assumption="post"),
    "EfficientDiD(n_bootstrap=100)": lambda df: _edid(df, n_bootstrap=100, seed=1),
    "ImputationDiD": lambda df: _imputed(ImputationDiD, df),
    "ImputationDiD(n_bootstrap=100)": lambda df: _imputed(
        ImputationDiD, df, n_bootstrap=100, seed=1
    ),
    "ImputationDiD, joint pre-trend test": lambda df: _pretrends(df),
    "TwoStageDiD": lambda df: _imputed(TwoStageDiD, df),
}


def _pretrends(df):
    """The p-value; there is no single estimate or standard error."""
    test = _imputed(ImputationDiD, df).pretrend_test()
    return dict(att=np.nan, se=np.nan, p_value=test["p_value"])


def _staggered_cell(cells):
    return cells[(START, START)]


def _cohort(cls, df, g):
    table = _imputed(cls, df).aggregate("group")
    i = list(table.label).index(g)
    return dict(att=table.att[i], se=table.se[i], p_value=table.p_value[i])


COHORTS = {
    "cohorts of 1 and 10, 20 never treated": (1, 10, 20),
    "cohorts of 10 and 10, 1 never treated": (10, 10, 1),
}
STAGGERED = {
    "WooldridgeDiD, first cohort's cell": lambda df: _staggered_cell(_etwfe(df).group_time_effects),
    "WooldridgeDiD, overall": lambda df: _etwfe(df),
    "LWDiD(hc1), first cohort's cell": lambda df: _staggered_cell(_lwdid(df).cohort_time_effects),
    "LWDiD(hc1), overall": lambda df: _lwdid(df),
    "EfficientDiD, overall": lambda df: _edid(df),
    "EfficientDiD('post'), overall": lambda df: _edid(df, pt_assumption="post"),
    "EfficientDiD('post'), first cohort's cell": lambda df: _staggered_cell(
        _edid(df, pt_assumption="post").group_time_effects
    ),
    "ImputationDiD, first cohort": lambda df: _cohort(ImputationDiD, df, 4),
    "ImputationDiD, second cohort": lambda df: _cohort(ImputationDiD, df, 5),
    "ImputationDiD, overall": lambda df: _imputed(ImputationDiD, df),
    "TwoStageDiD, first cohort": lambda df: _cohort(TwoStageDiD, df, 4),
    "TwoStageDiD, overall": lambda df: _imputed(TwoStageDiD, df),
}


def cell(task):
    sizes, name = task
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(PANELS):
            if sizes in COHORTS:
                r = STAGGERED[name](cohorts(COHORTS[sizes], seed))
            else:
                r = FITS[name](panel(*SIDES[sizes], seed))
            if isinstance(r, dict):
                out.append((r.get("att", r.get("effect")), r["se"], r["p_value"]))
            else:
                out.append((r.att, r.se, r.p_value))
    att, se, p = np.array(out, dtype=float).T
    none = np.isnan(p)
    mean_se = "    -" if np.isnan(se).all() else f"{np.nanmean(se):5.2f}"
    spread = "    -" if np.isnan(att).all() else f"{att.std(ddof=1):5.2f}"
    rejected = "    -" if none.all() else f"{(p[~none] < 0.05).mean():5.0%}"
    return f"  {name:40s} {mean_se}  {spread}  {rejected}   {none.mean():4.0%}"


if __name__ == "__main__":
    print(diff_diff.__file__)
    tasks = [(sizes, name) for sizes in SIDES for name in FITS]
    tasks += [(sizes, name) for sizes in COHORTS for name in STAGGERED]
    with ProcessPoolExecutor() as pool:
        for (sizes, name), line in zip(tasks, pool.map(cell, tasks)):
            if name in (next(iter(FITS)), next(iter(STAGGERED))):
                print(f"{sizes}\n  {'':40s} mean SE spread p<.05  withheld")
            print(line)
