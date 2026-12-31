#!/usr/bin/env python3
"""Panel CallawaySantAnna cells whose sampling variance the influence function misses.

Each group's influence-function component is centered within the group, so
outcome variation confined to one sampling unit (a unit, or a cluster under
``cluster=``) that the group's fit absorbs never reaches a score. The
analytical SE then misses that unit's variance. This script measures the
sampling SD of the ATT against the mean reported SE in the cases the panel
variance rule covers (REGISTRY, CallawaySantAnna, panel cells whose variance
is not identified).

Design: two periods, cohort 2 against never-treated units, unit noise
N(0, 1) in each period, and independent N(0, 1) cluster shocks at period 2 for
clusters 100, 101 (controls) and 0 (a treated cohort in one cluster). 120
replications, seeds 0..119.

``--without-guard`` replaces the rule with a no-op, which reproduces the
library's output before it (the rule only post-processes the fitted cells):
every case then reports a finite, too-small SE with no warning. With the
rule, the single-control, one-cluster and absorbed-cluster cases report NaN
with a warning, and so does the single-treated-unit case, with its own warning
that it is understated. The two-cluster control case without covariates is
the reference: finite SE (few clusters, but identified).

Run: ``python benchmarks/python/cs_panel_variance_guard_repro.py [--without-guard]``.
"""

import sys
import warnings

import numpy as np
import pandas as pd

from diff_diff import CallawaySantAnna


def panel(seed, n_t=100, n_c=1, ctrl_cluster=None, xcl=False, treat_one_cluster=False):
    rng = np.random.default_rng(seed)
    rows = []
    # Independent period-2 shocks for the shared clusters: 100 and 101 hold the
    # controls, 0 a treated cohort placed in one cluster.
    shocks = {c: rng.normal() for c in (0, 100, 101)}
    for u in range(n_t + n_c):
        g = 2 if u < n_t else 0
        if g == 0:
            cl = 100 + ((u % 2) if ctrl_cluster is None else ctrl_cluster)
        else:
            cl = 0 if treat_one_cluster else u + 1000
        x = (-1.0 if cl == 100 else 1.0) if (g == 0 and xcl) else rng.normal()
        e = rng.normal(size=2)
        for t in (1, 2):
            shock = shocks.get(cl, 0.0) if t == 2 else 0.0
            y = x + 2.0 * (g == 2 and t == 2) + e[t - 1] + shock
            rows.append(dict(unit=u, period=t, first_treat=g, y=y, cl=cl, x=x))
    return pd.DataFrame(rows)


def mc(name, make, est, n=120, **fit_kw):
    atts, ses = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for seed in range(n):
            r = est().fit(make(seed), "y", "unit", "period", "first_treat", **fit_kw)
            atts.append(r.att)
            ses.append(r.se)
    ses = np.asarray(ses)
    se_txt = "NaN" if np.all(np.isnan(ses)) else f"{np.nanmean(ses):.3f}"
    print(f"{name:46s} SD={np.std(atts):.3f} meanSE={se_txt}")


def main():
    cs = CallawaySantAnna
    mc("single control (reg)", panel, lambda: cs(estimation_method="reg"))
    mc("single control (ipw)", panel, lambda: cs(estimation_method="ipw"))
    mc(
        "single treated unit (reg)",
        lambda s: panel(s, n_t=1, n_c=100),
        lambda: cs(estimation_method="reg"),
    )
    mc(
        "controls in one cluster (reg)",
        lambda s: panel(s, n_c=100, ctrl_cluster=0),
        lambda: cs(estimation_method="reg", cluster="cl"),
    )
    mc(
        "treated cohort in one cluster (reg)",
        lambda s: panel(s, n_c=100, treat_one_cluster=True),
        lambda: cs(estimation_method="reg", cluster="cl"),
    )
    mc(
        "absorbed cluster covariate (reg)",
        lambda s: panel(s, n_c=100, xcl=True),
        lambda: cs(estimation_method="reg", cluster="cl"),
        covariates=["x"],
    )
    mc(
        "absorbed cluster covariate (dr)",
        lambda s: panel(s, n_c=100, xcl=True),
        lambda: cs(estimation_method="dr", cluster="cl"),
        covariates=["x"],
    )
    mc(
        "absorbed cluster covariate (ipw)",
        lambda s: panel(s, n_c=100, xcl=True),
        lambda: cs(estimation_method="ipw", cluster="cl"),
        covariates=["x"],
    )
    mc(
        "two control clusters, no covariate (reference)",
        lambda s: panel(s, n_c=100),
        lambda: cs(estimation_method="reg", cluster="cl"),
    )


if __name__ == "__main__":
    if "--without-guard" in sys.argv[1:]:
        CallawaySantAnna._check_panel_variance = lambda self, *a, **k: ([], [])
    main()
