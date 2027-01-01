#!/usr/bin/env python3
"""ContinuousDiD intervals where a few treated units determine the dose curve.

The dose regression follows a treated unit of high leverage, so its residual is
smaller than its error, and a standard error built from raw residuals is too
small there (issue #1211). The library corrects for it (REGISTRY, ContinuousDiD,
Note #18). For each design this script reports, per target, the coverage of the
95% interval and the mean standard error over the sampling SD of the estimate:
first with raw residuals (the library before the correction), then with HC3
(``residual / (1 - leverage)``, the alternative considered), then as reported.

Outcome change ``0.5 + 1 + 2 d + e`` for treated and ``0.5 + e`` for
never-treated units, ``e ~ N(0, 2)`` independent over units and periods. Doses
are lognormal(0.5, 0.5) unless the design says otherwise. Targets: ATT(d) at the
middle and the last point of the grid, ACRT(d) at the last, and overall ACRT.

Run: ``python benchmarks/python/cdid_leverage_coverage.py [draws]`` (default
1000, about two minutes on eight cores).
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import diff_diff.continuous_did as cdid
from diff_diff import ContinuousDiD, SurveyDesign


def _isolated(rng):
    return np.r_[np.full(60, 8.1), rng.uniform(5.5, 7.9, 39), 1.1]


def _skewed(n):
    return lambda rng: rng.lognormal(0.5, 0.5, n)


# name: (treated doses, controls, constructor arguments, options)
DESIGNS = {
    "75 skewed doses, default grid": (_skewed(75), 38, {}, {}),
    "75 skewed doses, to the largest": (_skewed(75), 38, {}, {"top": True}),
    "400 skewed doses, to the largest": (_skewed(400), 200, {}, {"top": True}),
    "same with 6 post periods": (_skewed(400), 200, {}, {"top": True, "posts": 6}),
    "60 evenly spread doses": (lambda rng: rng.uniform(1, 4, 60), 60, {}, {}),
    "one isolated dose, no knots": (_isolated, 60, {"num_knots": 0}, {"at": 1.1}),
    "same, bootstrap": (_isolated, 60, {"num_knots": 0, "n_bootstrap": 199}, {"at": 1.1}),
    "covariate (dr)": (_skewed(75), 75, {"estimation_method": "dr"}, {"x": True}),
    "sampling weights": (_skewed(75), 75, {}, {"weights": True}),
    # Corrected per cohort instead (Note #20): raw residuals and HC3 agree here.
    "40 PSUs": (_skewed(100), 100, {}, {"psu": True}),
    "15 treated, 15 controls (HC3)": (lambda rng: rng.uniform(1, 4, 15), 15, {}, {}),
    "5 units at each of 3 doses": (
        lambda rng: np.repeat([1.0, 2.0, 3.0], 5),
        30,
        {"treatment_type": "discrete"},
        {},
    ),
    "noise grows with dose": (_skewed(200), 100, {}, {"hetero": True}),
}
TARGETS = ("ATT mid", "ATT last", "ACRT last", "overall ACRT")
VERSIONS = ("raw", "HC3", "reported")
_REAL = (cdid._leverage_corrected, cdid._absorbed_error_rows, cdid._design_missing_variance)
_JACKKNIFE = cdid._jackknife_means


def _no_design_term(*args):
    out = _REAL[2](*args)
    return {**out, "rows": out["rows"][:0], "withheld": False}


def _use(version):
    # The control mean's variance under PSUs (Note #21).
    cdid._jackknife_means = _JACKKNIFE if version == "reported" else lambda *args: None
    if version == "reported":
        cdid._leverage_corrected, cdid._absorbed_error_rows, cdid._design_missing_variance = _REAL
        return
    cdid._design_missing_variance = _no_design_term
    power = 0 if version == "raw" else 1
    cdid._leverage_corrected = lambda resid, h, sd, scale: resid / (
        np.where(h < cdid._EXACT_FIT_LEVERAGE, 1 - h, 1.0) ** power
    )
    cdid._absorbed_error_rows = lambda infos, weights: np.zeros((0, 0))


def one_draw(job):
    name, seed = job
    make, n_control, kwargs, opt = DESIGNS[name]
    rng = np.random.default_rng(seed)
    treated = make(rng)
    dose = np.r_[treated, np.zeros(n_control)]
    n, on = len(dose), dose > 0
    x = rng.normal(size=n) + 0.3 * on
    psu = np.r_[np.arange(len(treated)) % 20, 20 + np.arange(n_control) % 20]
    shared = 0.7 * rng.normal(size=40)[psu] if opt.get("psu") else 0.0
    scale = np.where(on, dose / treated.mean(), 1.0) if opt.get("hetero") else 1.0
    y0 = rng.normal(size=n)
    frames = [pd.DataFrame({"t": 1, "y": y0})]
    for t in range(2, 2 + opt.get("posts", 1)):
        e = rng.normal(size=n) * np.sqrt(2) * scale + shared
        trend = 0.8 * x if opt.get("x") else 0.0
        frames.append(pd.DataFrame({"t": t, "y": y0 + 0.5 + on * (1 + 2 * dose) + trend + e}))
    data = pd.concat(
        f.assign(
            u=np.arange(n), g=np.where(on, 2, 0), d=dose, x=x, psu=psu, w=0.5 + 2.5 * (x > 0.2)
        )
        for f in frames
    )
    kwargs = dict(kwargs, seed=1)
    if opt.get("top"):
        kwargs["dvals"] = [np.median(treated), treated.max()]
    if "at" in opt:
        kwargs["dvals"] = [7.0, opt["at"]]
    fit = {"covariates": ["x"]} if opt.get("x") else {}
    if opt.get("weights"):
        fit["survey_design"] = SurveyDesign(weights="w")
    if opt.get("psu"):
        fit["survey_design"] = SurveyDesign(psu="psu")
    # The saturated fit's slope at the lowest dose is ATT(d) / d = 3.
    overall = 7 / 3 if kwargs.get("treatment_type") == "discrete" else 2.0
    out = []
    for version in VERSIONS:
        _use(version)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ContinuousDiD(**kwargs).fit(data, "y", "u", "t", "g", "d", **fit)
        att, acrt, grid = r.dose_response_att, r.dose_response_acrt, r.dose_grid
        mid = 0 if len(grid) == 2 else len(grid) // 2
        rows = [
            (att.effects[mid], att.se[mid], att.conf_int_lower[mid], att.conf_int_upper[mid]),
            (att.effects[-1], att.se[-1], att.conf_int_lower[-1], att.conf_int_upper[-1]),
            (acrt.effects[-1], acrt.se[-1], acrt.conf_int_lower[-1], acrt.conf_int_upper[-1]),
            (r.overall_acrt, r.overall_acrt_se, *r.overall_acrt_conf_int),
        ]
        truth = (1 + 2 * grid[mid], 1 + 2 * grid[-1], 2.0, overall)
        out.append([(est - v, se, lo <= v <= hi) for (est, se, lo, hi), v in zip(rows, truth)])
    return out


def main():
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    print("coverage / mean SE over sampling SD: " + ", ".join(VERSIONS))
    with ProcessPoolExecutor(8) as pool:
        for name in DESIGNS:
            z = np.array(list(pool.map(one_draw, [(name, s) for s in range(draws)], chunksize=20)))
            print(name)
            for k, target in enumerate(TARGETS):
                sd = z[:, 0, k, 0].std()
                cells = (
                    f"{z[:, v, k, 2].mean():.2f} / {z[:, v, k, 1].mean() / sd:5.2f}"
                    for v in range(3)
                )
                print(f"  {target:13s}" + "   ".join(cells), flush=True)


if __name__ == "__main__":
    main()
