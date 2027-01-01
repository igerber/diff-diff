#!/usr/bin/env python3
"""ContinuousDiD intervals of the dose curve under survey designs.

With strata, a finite-population correction, PSUs or replicate weights the design
variance is computed from the dose regression's residuals, which are smaller than
the errors where few units or PSUs determine the curve (issue #1290). The library
adds the part they miss (REGISTRY, ContinuousDiD, Note #20). For each design this
script reports, per target, the coverage of the 95% interval and the mean standard
error over the sampling SD of the estimate: first without that part and with
the linear variance of the control mean (the library before both corrections; the jackknife
of the means is Note #21), then as reported.

Unless the design says otherwise: 100 treated units in 20 PSUs of 5 and as many
never-treated units in 20 others, doses ``exp(0.5 + 0.5 z)``, outcome change
``1 + 2 d`` for treated units plus a PSU shock (variance 0.6) and unit noise
(variance 1.4), a cubic without knots. Targets: ATT(d) at the median, the 90%
quantile and the largest of the drawn doses, ACRT(d) at the largest, and overall
ACRT.

Run: ``python benchmarks/python/cdid_design_variance_coverage.py [draws [design ...]]`` (default
300, about a minute on eight cores; the documentation quotes 2000).
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.linalg import hadamard

import diff_diff.continuous_did as cdid
from diff_diff import ContinuousDiD, SurveyDesign

DESIGNS = {
    "20 PSUs of 5 (#1290)": {},
    "same, JK1": {"design": "JK1"},
    "same, bootstrap": {"fit": {"n_bootstrap": 199}},
    "same, default knots": {"fit": {"num_knots": 1}},
    "one dose per PSU (#1290)": {"shared": 1.0},
    "JK1, two PSUs per replicate": {"design": "JK1", "per": 2},
    "BRR, strata of 2 PSUs": {"design": "BRR"},
    "unequal weights, one dose per PSU": {"shared": 1.0, "weight_sd": 0.5},
    "PSUs with treated and controls": {"mixed": True},
    "same, doses alike within a PSU": {"mixed": True, "shared": 0.7},
    "4 correlated post periods": {"posts": 4, "rho": 0.8},
    "3 cohorts in the same PSUs": {"cohorts": 3, "mixed": True, "shared": 0.7, "rho": 0.5},
    "6 treated PSUs of 10, one dose each": {"psus": 6, "size": 10, "shared": 1.0},
    "one unit per PSU, 75 units (#1290)": {"psus": 75, "size": 1, "tau2": 0.0},
    "5 strata with trends (#1290)": {"design": "strata", "tau2": 0.0, "trend": 1.0},
    "fpc, 5% sampled (#1290)": {"design": "fpc", "tau2": 0.0},
    "one PSU holds the doses above 3 (#1011)": {"case_1011": True},
    # Limits.
    "noise grows with dose": {"hetero": True},
    "5 strata, trends to +-3, doses fixed": {
        "design": "strata",
        "tau2": 0.0,
        "trend": 3.0,
        "fixed": True,
    },
    "JK1 raked per replicate, one dose per PSU": {"design": "JK1", "shared": 1.0, "rake": True},
    "20 treated, 4 control PSUs": {"control_psus": 4},
}
TARGETS = ("ATT median", "ATT 90%", "ATT largest", "ACRT largest", "overall ACRT")
_REAL = cdid._design_missing_variance
_JACKKNIFE = cdid._jackknife_means


def _raw(*args):
    out = _REAL(*args)
    return {**out, "rows": out["rows"][:0], "withheld": False}


def _replicates(opt, psu, w, rng):
    """Replicate weights by unit, from the PSUs."""
    n_psu = psu.max() + 1
    if opt["design"] == "BRR":
        size = 2 ** int(np.ceil(np.log2(n_psu // 2 + 1)))
        ratio = 1 + hadamard(size)[:, 1 + psu // 2].T * np.where(psu % 2, -1, 1)[:, None]
        return ratio * w[:, None]
    group = psu // opt.get("per", 1)
    n_rep = group.max() + 1
    rep = np.where(group[:, None] == np.arange(n_rep), 0, n_rep / (n_rep - 1)) * w[:, None]
    if opt.get("rake"):  # to the full-sample totals of three two-way classifications
        margins = rng.random((3, len(w))) < 0.5
        cells = [side for m in margins for side in (m, ~m)]
        for _ in range(50):
            for rows in cells:
                rep[rows] *= w[rows].sum() / rep[rows].sum(axis=0)
        for rows in cells:
            assert np.allclose(rep[rows].sum(axis=0), w[rows].sum(), rtol=1e-6)
    return rep


def one_draw(job):
    name, seed = job
    opt = DESIGNS[name]
    rng = np.random.default_rng([seed, 5])
    cohorts, size = opt.get("cohorts", 1), opt.get("size", 5)
    posts, rho = opt.get("posts", cohorts), opt.get("rho", 0.0)
    psus = opt.get("psus", 20)
    if opt.get("case_1011"):
        group = np.repeat([1, 0], [40, 20])
        psu = np.r_[np.arange(30) % 5, np.full(10, 5), 6 + np.arange(20) // 4]
    elif opt.get("mixed"):
        group = np.repeat(np.arange(cohorts, -1, -1), psus * size)
        psu = np.tile(np.repeat(np.arange(psus), size), cohorts + 1)
    else:
        group = np.repeat([1, 0], [psus * size, opt.get("control_psus", psus) * size])
        psu = np.arange(len(group)) // size
    n, on, n_psu = len(group), group > 0, psu.max() + 1

    draw = np.random.default_rng(0) if opt.get("fixed") else rng
    share = opt.get("shared", 0.0)
    z = np.sqrt(share) * draw.normal(size=n_psu)[psu] + np.sqrt(1 - share) * draw.normal(size=n)
    dose = np.where(on, np.exp(0.5 + 0.5 * z), 0.0)
    sig, tau = np.sqrt(1.4), np.sqrt(opt.get("tau2", 0.6))
    if opt.get("case_1011"):
        dose = np.r_[rng.uniform(1, 3, 30), rng.uniform(3, 4, 10), np.zeros(20)]
        sig, tau = 0.3, 1.0
    w = np.exp(opt.get("weight_sd", 0.0) * rng.normal(size=n))
    stratum = np.arange(n) % 5

    corr = rho ** np.abs(np.subtract.outer(np.arange(posts), np.arange(posts)))
    root = np.linalg.cholesky(corr).T
    noise = sig * rng.normal(size=(n, posts)) @ root
    if opt.get("hetero"):
        noise *= np.where(on, dose / dose[on].mean(), 1.0)[:, None]
    noise += tau * (rng.normal(size=(n_psu, posts)) @ root)[psu]
    noise += np.linspace(-1, 1, 5)[stratum][:, None] * opt.get("trend", 0.0)
    columns = {"u": np.arange(n), "g": np.where(on, group + 1, 0), "d": dose, "w": w}
    columns.update(psu=psu, s=stratum, N=np.full(n, 20.0 * n))
    kind = opt.get("design", "psu")
    if kind in ("JK1", "BRR"):
        rep = _replicates(opt, psu, w, rng)
        names = [f"r{j}" for j in range(rep.shape[1])]
        columns.update(zip(names, rep.T))
        design = SurveyDesign(weights="w", replicate_weights=names, replicate_method=kind)
    else:
        args = {"psu": {"psu": "psu"}, "strata": {"strata": "s"}, "fpc": {"fpc": "N"}}[kind]
        design = SurveyDesign(weights="w", **args)
    frames = [pd.DataFrame({**columns, "t": 1, "y": 0.0})]
    for p in range(posts):
        effect = np.where(on & (p + 2 >= group + 1), 1 + 2 * dose, 0.0)
        frames.append(pd.DataFrame({**columns, "t": p + 2, "y": effect + noise[:, p]}))
    data = pd.concat(frames)

    # Doses that every cohort covers.
    top = min(dose[group == g].max() for g in range(1, cohorts + 1))
    at = [np.median(dose[on]), min(np.quantile(dose[on], 0.9), top), top]
    kwargs = {"num_knots": 0, "seed": 1, **opt.get("fit", {})}
    truth = [1 + 2 * at[0], 1 + 2 * at[1], 1 + 2 * at[2], 2.0, 2.0]
    if opt.get("case_1011"):
        kwargs["num_knots"] = 3
        at = [2.0, 3.0, 3.5]
        truth = [5.0, 7.0, 8.0, 2.0, 2.0]
    out = []
    for version in (_raw, _REAL):
        cdid._design_missing_variance = version
        cdid._jackknife_means = _JACKKNIFE if version is _REAL else lambda *args: None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ContinuousDiD(dvals=at, **kwargs).fit(
                data, "y", "u", "t", "g", "d", survey_design=design
            )
        att, acrt = r.dose_response_att, r.dose_response_acrt
        rows = [
            (att.effects[k], att.se[k], att.conf_int_lower[k], att.conf_int_upper[k])
            for k in range(3)
        ]
        rows.append((acrt.effects[2], acrt.se[2], acrt.conf_int_lower[2], acrt.conf_int_upper[2]))
        rows.append((r.overall_acrt, r.overall_acrt_se, *r.overall_acrt_conf_int))
        out.append([(est - v, se, lo - v, hi - v) for (est, se, lo, hi), v in zip(rows, truth)])
    return out


def main():
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    print("coverage / mean SE over sampling SD: raw residuals, reported")
    with ProcessPoolExecutor(8) as pool:
        for name in sys.argv[2:] or DESIGNS:
            jobs = [(name, s) for s in range(draws)]
            z = np.array(list(pool.map(one_draw, jobs, chunksize=10)))
            print(name)
            for k, target in enumerate(TARGETS):
                # A draw without doses up to 3.5 has no ATT(3.5) (#1011).
                z_k = z[np.isfinite(z[:, 0, k, 0]), :, k]
                est, se = z_k[:, 0, 0], z_k[:, :, 1]
                # With fixed doses the strata's trends are part of the target.
                centre = est.mean() if DESIGNS[name].get("fixed") else 0.0
                cover = (z_k[:, :, 2] <= centre) & (centre <= z_k[:, :, 3])
                cells = (
                    f"{cover[:, v].mean():.2f} / {se[:, v].mean() / est.std():5.2f}" for v in (0, 1)
                )
                print(f"  {target:13s}" + "   ".join(cells), flush=True)


if __name__ == "__main__":
    main()
