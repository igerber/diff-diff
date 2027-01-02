#!/usr/bin/env python3
"""False alarms and power of the pre-trend check with few units behind a pre-period.

Question: when 2 to 11 units (or clusters) stand behind a pre-period, how often does
the check of ``DiagnosticReport`` find a violation (``clear_violation``, nominal 5%)
when there is none, and how often when there is one?

Outcome ``y_it = a_i + e_it``, ``a_i`` and ``e_it`` standard normal, no effect.
``layout`` is ``{adoption period: units}``, never-treated units, periods. Noise:
``iid``; ``ar`` (AR(1), 0.5); ``het`` (the noise of treated units has twice the
standard deviation). Fits: ``plain``; ``cluster`` (4 units per cluster); ``survey``
(the same clusters as PSUs, unequal weights); ``strata`` (two strata on top);
``bootstrap`` (199 draws, 200 panels); ``gaps`` (15% of the rows missing);
``jackknife`` and ``hc2_bm`` (other variances).
A violation is a linear pre-trend of 0.2 per period in the treated cohorts (``all``),
or of 0.5 in the cohorts of at most 3 units (``small``).

Both rates leave out the event times that rest on one unit:
  reported  Bonferroni over the p-values that the estimator reports.
  few_t     the same with the larger of the reported p-value and the one of
            ``t(units - 1)`` at event times with fewer than 12 units.
``report`` is the verdict of ``DiagnosticReport`` itself, which uses the joint Wald
test where every event time has enough units, and the reported p-values for ``hc2_bm``
and ``TripleDifference``.

Usage:
    python benchmarks/python/pretrend_few_units.py \\
        --output benchmarks/data/pretrend_few_units.json
"""

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import diff_diff as dd  # noqa: E402
from diff_diff._treated_support import FEW_UNITS  # noqa: E402

SEED = 20270101
ALPHA = 0.05
REPS = 500
PER_CLUSTER = 4
LAYOUTS = {
    "one_late": ({6: 1, 7: 13, 8: 4, 9: 2, 10: 1}, 29, 11),  # cohorts of Castle Doctrine
    "two_late": ({7: 13, 8: 4, 9: 2, 10: 2}, 29, 11),
    "three_late": ({5: 40, 6: 40, 9: 3}, 117, 10),
    "small_cohorts": ({4: 3, 5: 3, 6: 3}, 21, 7),
    "one_cohort_5": ({6: 5}, 25, 7),
    "one_cohort_8": ({6: 8}, 42, 7),
    "four_controls": ({5: 20, 6: 26}, 4, 7),
    "large": ({5: 20, 7: 15}, 65, 9),
}
ONLY_PRETRENDS = {
    f"run_{check}": False
    for check in ("pretrends_power", "sensitivity", "bacon", "design_effect", "heterogeneity")
}
KW = {"outcome": "y", "unit": "unit", "time": "t", "first_treat": "g"}


def panel(rng, layout, noise, design, violation):
    cohorts, never, periods = LAYOUTS[layout]
    g = np.repeat([*cohorts, 0], [*cohorts.values(), never])
    z = rng.standard_normal((g.size, periods))
    if noise == "ar":
        for t in range(1, periods):
            z[:, t] = 0.5 * z[:, t - 1] + np.sqrt(0.75) * z[:, t]
    if noise == "het":
        z[g > 0] *= 2.0
    m = PER_CLUSTER if design in ("cluster", "survey", "strata") else 1
    cluster = np.repeat(np.arange(g.size), m)
    y = rng.standard_normal(cluster.size)[:, None] + z[cluster]
    if m > 1:
        y = y + rng.standard_normal(y.shape)
    g = g[cluster]
    event_time = np.arange(1, periods + 1)[None, :] - g[:, None]
    if violation:
        few = [c for c, n in cohorts.items() if n <= 3]
        hit, slope = (g > 0, 0.2) if violation == "all" else (np.isin(g, few), 0.5)
        y = y + np.where(hit[:, None] & (event_time < 0), slope * (event_time + 1), 0.0)
    unit = np.arange(cluster.size)
    data = pd.DataFrame(
        {
            "unit": np.repeat(unit, periods),
            "cluster": np.repeat(cluster, periods),
            "stratum": np.repeat(cluster % 2, periods),
            "half": np.repeat(unit % 2, periods),
            "x": np.repeat(rng.standard_normal(unit.size), periods),
            "w": np.repeat(rng.uniform(0.5, 1.5, unit.size), periods),
            "t": np.tile(np.arange(1, periods + 1), unit.size),
            "g": np.repeat(g, periods),
            "y": y.ravel(),
        }
    )
    if design == "gaps":  # each unit keeps its last period before adoption, the base of its effects
        data = data[(rng.uniform(size=len(data)) > 0.15) | (data["t"] == data["g"] - 1)]
    return data


def fit(name, design, data, seed):
    kw, extra = {}, {}
    if design == "cluster":
        kw["cluster"] = "cluster"
    if design in ("survey", "strata"):
        strata = "stratum" if design == "strata" else None
        extra["survey_design"] = dd.SurveyDesign(weights="w", psu="cluster", strata=strata)
    if design == "bootstrap":
        kw.update(n_bootstrap=199, seed=seed)
    if design in ("jackknife", "hc2_bm"):
        kw["vcov_type"] = design
    if name in ("CallawaySantAnna", "DMLDiD"):
        kw["base_period"] = "universal"
    if name in ("TwoStageDiD", "ImputationDiD"):
        kw["pretrends"] = True
    if name == "WooldridgeDiD":
        kw["control_group"] = "never_treated"
    if name == "StackedDiD":
        cohorts = [g for g in data["g"].unique() if g > 0]
        kw.update(kappa_pre=int(min(cohorts)) - 1, kappa_post=int(data["t"].max() - max(cohorts)))
    if name == "DMLDiD":
        kw["seed"], extra["covariates"] = seed, ["x"]
    if name == "TripleDifference":
        extra["partition"] = "half"
    results = getattr(dd, name)(**kw).fit(data, **KW, **extra)
    return results.aggregate("event_study") if name == "WooldridgeDiD" else results


def cell(job):
    index, (name, layout, noise, design, violation, reps) = job
    rng = np.random.default_rng([SEED, index])
    warnings.simplefilter("ignore")
    found = {"reported": 0, "few_t": 0, "report": 0}
    passed = tested = no_verdict = 0
    for draw in range(reps):
        results = fit(name, design, panel(rng, layout, noise, design, violation), draw)
        section = dd.DiagnosticReport(results, **ONLY_PRETRENDS).to_dict()["parallel_trends"]
        found["report"] += section["verdict"] == "clear_violation"
        passed += section["verdict"] == "no_detected_violation"
        no_verdict += section["verdict"] == "inconclusive"
        if section["verdict"] == "inconclusive":
            continue
        tested += 1
        rows = [r for r in section["per_period"] if r["n_smallest_group"] > 1]
        if not rows:
            continue
        p = np.array([row["p_value"] for row in rows])
        n = np.array([row["n_smallest_group"] for row in rows])
        t = np.abs([row["coef"] / row["se"] for row in rows])
        adjusted = np.where(n < FEW_UNITS, np.maximum(p, 2 * stats.t.sf(t, n - 1)), p)
        found["reported"] += len(p) * p.min() < ALPHA
        found["few_t"] += len(p) * adjusted.min() < ALPHA
    return {
        "estimator": name,
        "layout": layout,
        "noise": noise,
        "design": design,
        "violation": violation,
        "n_replications": reps,
        "n_without_verdict": no_verdict,
        "no_detected_violation_rate": round(passed / reps, 4),
        **{f"{k}_rate": round(v / reps, 4) for k, v in found.items()},
    }


def jobs():
    names = ["CallawaySantAnna", "SunAbraham", "TwoStageDiD", "ImputationDiD", "WooldridgeDiD"]
    names += ["StackedDiD", "DMLDiD", "TripleDifference"]
    plain = ["one_late", "two_late", "three_late", "one_cohort_5", "one_cohort_8", "large"]
    out = [(n, c, "iid", "plain", "", REPS) for n in names for c in plain]
    out += [
        (n, c, noise, "plain", "", REPS)
        for n in names[:2]
        for c in (*plain, "small_cohorts", "four_controls")
        for noise in ("ar", "het")
    ]
    few = ("one_late", "two_late", "one_cohort_5", "one_cohort_8")
    for design, who in (
        ("cluster", names[:5]),
        ("survey", names[:6]),
        ("strata", names[:2]),
        ("bootstrap", ["CallawaySantAnna", "SunAbraham", "TwoStageDiD", "ImputationDiD"]),
        ("gaps", names[:5]),
        ("hc2_bm", ["SunAbraham", "WooldridgeDiD", "StackedDiD"]),
    ):
        reps = 200 if design == "bootstrap" else REPS
        out += [(n, c, "ar", design, "", reps) for n in who for c in few]
    jackknife = ("two_late", "three_late", "small_cohorts", "one_cohort_5", "one_cohort_8", "large")
    out += [
        ("CallawaySantAnna", c, noise, "jackknife", "", REPS)
        for c in jackknife
        for noise in ("iid", "ar", "het")
    ]
    out += [
        (n, c, "iid", "plain", kind, REPS)
        for n in names[:2]
        for kind, where in (
            ("all", (*plain, "small_cohorts")),
            ("small", ("two_late", "three_late")),
        )
        for c in where
    ]
    return list(enumerate(out))


def checks(cells):
    """Rates without a violation, over the fits that the rule adjusts."""
    ours = [
        c
        for c in cells
        if not c["violation"] and c["design"] != "hc2_bm" and c["estimator"] != "TripleDifference"
    ]

    def summary(key):
        rates = np.array([c[key] for c in ours])
        n = np.array([c["n_replications"] for c in ours])
        above = rates - 1.96 * np.sqrt(rates * (1 - rates) / n) > 0.10
        return {
            "mean": round(float(rates.mean()), 4),
            "largest": float(rates.max()),
            "cells_with_rate_above_10_percent": int((rates > 0.10).sum()),
            "cells_with_lower_bound_above_10_percent": int(above.sum()),
        }

    return {"n_cells": len(ours), **{k: summary(f"{k}_rate") for k in ("reported", "report")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cells = list(pool.map(cell, jobs()))
    payload = {
        "meta": {
            "seed": SEED,
            "alpha": ALPHA,
            "few_units_rule": FEW_UNITS,
            "diff_diff_version": dd.__version__,
        },
        "checks": checks(cells),
        "cells": cells,
    }
    for c in cells:
        print(" ".join(f"{k}={v}" for k, v in c.items()))
    print(payload["checks"], f"{time.perf_counter() - started:.0f} s")
    if args.output:
        rows = ",\n".join(json.dumps(c) for c in payload.pop("cells"))
        head = json.dumps(payload, indent=1)[:-2]
        Path(args.output).write_text(f'{head},\n "cells": [\n{rows}\n ]\n}}\n')


if __name__ == "__main__":
    main()
