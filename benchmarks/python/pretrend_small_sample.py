#!/usr/bin/env python3
"""False alarms of joint pre-trend tests and smoothness intervals in small samples.

Two library procedures use the inverse of an estimated event-study covariance:
the joint Wald pre-trend test of ``DiagnosticReport`` and the ``HonestDiD``
smoothness interval at ``M = 0``. Question: with no effect and no violation of
parallel trends, how often does each reject at a nominal 5%, by the number of
treated (or comparison) units per pre-period?

Outcome: ``y_it = a_i + e_it``, ``a_i ~ N(0, 1)``, ``e`` a stationary Gaussian
AR(1) with coefficient 0.5 and unit variance, no effect. One cohort unless the
design says ``staggered`` (two equal cohorts, adopting two periods apart; the
first has ``K - 2`` pre-periods).

Pre-trend part. Each fit's event study gives the Wald statistic over its ``K``
estimated pre-period coefficients, compared with
  chi2        ``chi-square(K)``
  f           ``F(K, G - 1)``, with ``G`` independent units or clusters
and, over the per-row p-values the estimator reports,
  bonferroni  ``K * min(p)``.
``units_per_pre_period`` is the smallest group behind any coefficient divided
by ``K``. Designs: ``units``; ``clusters`` (5 units per cluster, clustered);
``survey`` (the same clusters as PSUs of a survey design); ``few_controls``
(``n_small`` never-treated units, three times as many treated); ``staggered``;
``trend`` (a linear pre-trend, so the rates are power).

Smoothness part. Share of ``HonestDiD(method="smoothness", M=0)`` intervals
that exclude zero on the same kind of panel with 3 post periods.

Checks (the rule ``UNITS_PER_PRE_PERIOD = 10`` must satisfy both):
  large_sample_check  every no-violation cell at 10 or more per pre-period has a
                      chi2 rate and a smoothness rate of at most 10%.
  bonferroni_check    in every no-violation cell below 10 per pre-period the
                      Bonferroni rate does not exceed the chi2 rate by more than
                      1.96 Monte Carlo standard errors.

Usage:
    python benchmarks/python/pretrend_small_sample.py \\
        --output benchmarks/data/pretrend_small_sample.json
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
from diff_diff._treated_support import SUPPORT_ATTR, UNITS_PER_PRE_PERIOD  # noqa: E402

SEED = 20261219
ALPHA = 0.05
REPS = 2000
RHO = 0.5
PER_CLUSTER = 5
FIT_KW = {"outcome": "y", "unit": "unit", "time": "t", "first_treat": "g"}


def panel(rng, design, n_small, n_pre, n_post, trend):
    """One panel; ``n_pre`` estimated pre-periods plus the reference period."""
    n_periods = n_pre + 1 + n_post
    adopt = n_pre + 2
    if design == "few_controls":
        n_treated, n_control = 3 * n_small, n_small
    else:
        n_treated, n_control = n_small, 3 * n_small
    cohort = np.zeros(n_treated + n_control, dtype=int)
    cohort[:n_treated] = adopt
    if design == "staggered":
        cohort[n_treated : 2 * n_treated] = adopt - 2
    group = cohort.size
    shock = np.empty((group, n_periods))
    shock[:, 0] = rng.normal(size=group)
    for t in range(1, n_periods):
        shock[:, t] = RHO * shock[:, t - 1] + np.sqrt(1 - RHO**2) * rng.normal(size=group)
    m = PER_CLUSTER if design in ("clusters", "survey") else 1
    cluster = np.repeat(np.arange(group), m)
    y = rng.normal(size=group)[cluster][:, None] + shock[cluster]
    if m > 1:
        y = y + rng.normal(size=y.shape)
    periods = np.arange(1, n_periods + 1)
    y = y + trend * (cohort[cluster] > 0)[:, None] * periods[None, :]
    n_units = cluster.size
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n_units), n_periods),
            "cluster": np.repeat(cluster, n_periods),
            "t": np.tile(periods, n_units),
            "g": np.repeat(cohort[cluster], n_periods),
            "half": np.repeat(np.arange(n_units) % 2, n_periods),
            "x": np.repeat(rng.normal(size=n_units), n_periods),
            "w": 1.0,
            "y": y.ravel(),
        }
    )


def fit(name, design, frame, n_pre, n_post, seed):
    cluster = "cluster" if design == "clusters" else None
    extra = {}
    if design == "survey":
        extra["survey_design"] = dd.SurveyDesign(weights="w", psu="cluster")
    if name == "CallawaySantAnna":
        return dd.CallawaySantAnna(cluster=cluster, base_period="universal").fit(
            frame, **FIT_KW, **extra
        )
    if name == "SunAbraham":
        return dd.SunAbraham(cluster=cluster).fit(frame, **FIT_KW, **extra)
    if name == "StackedDiD":
        return dd.StackedDiD(kappa_pre=n_pre + 1, kappa_post=n_post - 1).fit(
            frame, **FIT_KW, **extra
        )
    if name == "TwoStageDiD":
        return dd.TwoStageDiD(cluster=cluster, pretrends=True).fit(frame, **FIT_KW, **extra)
    if name == "DMLDiD":
        return dd.DMLDiD(cluster=cluster, base_period="universal", seed=seed).fit(
            frame, **FIT_KW, covariates=["x"], **extra
        )
    return dd.TripleDifference().fit(frame, **FIT_KW, partition="half", **extra)


def surface(results):
    """``(event times, att, p, covariance, counts)`` of the estimated pre-periods.

    None when the draw cannot be scored: no estimated pre-period, or one without a
    p-value or a covariance entry.
    """
    source = results
    if getattr(results, "event_study_effects", None) is not None and hasattr(
        results, "event_study_vcov_index"
    ):
        effects = results.event_study_effects
        vcov, index = results.event_study_vcov, results.event_study_vcov_index
        reference = set(getattr(results, "reference_event_times", None) or ())
        # One cohort's reference can be another cohort's estimate (a finite p-value).
        every = {e: row["p_value"] for e, row in effects.items() if e < 0}
        times = [e for e, value in every.items() if e not in reference or np.isfinite(value)]
        att = np.array([effects[e]["effect"] for e in times])
        p = np.array([every[e] for e in times])
    else:
        source = es = results.aggregate("event_study")
        vcov, index = es.vcov, es.vcov_index
        rows = [i for i, e in enumerate(es.event_time) if e < 0 and not es.is_reference[i]]
        times = [int(es.event_time[i]) for i in rows]
        att, p = np.asarray(es.att)[rows], np.asarray(es.p_value)[rows]
    index = [] if vcov is None or index is None else [int(e) for e in index]
    if not times or not np.isfinite(p).all() or not set(times) <= set(index):
        return None
    at = [index.index(e) for e in times]
    counts = getattr(source, SUPPORT_ATTR).counts
    return times, att, p, np.asarray(vcov)[np.ix_(at, at)], counts


def rate(count, scored):
    """Share of the scored draws; None when no draw could be scored."""
    return round(float(count / scored), 4) if scored else None


def excludes_zero(interval):
    """Whether the interval excludes zero; None when an endpoint is undefined."""
    if np.isnan([interval.ci_lb, interval.ci_ub]).any():
        return None
    return bool(interval.ci_lb > 0 or interval.ci_ub < 0)


def pretrend_cell(job):
    index, (name, design, n_small, n_pre, trend, reps) = job
    rng = np.random.default_rng([SEED, 1, index])
    count = {"chi2": 0, "f": 0, "bonferroni": 0}
    scored, inconclusive, ratio, tested = 0, 0, np.nan, 0
    warnings.simplefilter("ignore")
    for draw in range(reps):
        frame = panel(rng, design, n_small, n_pre, 2, trend)
        results = fit(name, design, frame, n_pre, 2, seed=draw)
        drawn = surface(results)
        if drawn is None:
            inconclusive += 1
            continue
        times, att, p, vcov, counts = drawn
        tested = len(times)
        groups = frame["cluster" if design in ("clusters", "survey") else "unit"].nunique()
        ratio = min(counts[e] for e in times) / tested
        low = min(1.0, tested * p.min())
        scored += 1
        count["bonferroni"] += low < ALPHA
        if np.linalg.matrix_rank(vcov) < tested:  # the report falls back to Bonferroni
            count["chi2"] += low < ALPHA
            count["f"] += low < ALPHA
            continue
        wald = float(att @ np.linalg.solve(vcov, att))
        count["chi2"] += stats.chi2.sf(wald, tested) < ALPHA
        count["f"] += stats.f.sf(wald / tested, tested, groups - 1) < ALPHA
    return {
        "estimator": name,
        "design": design,
        "n_small": n_small,
        "n_pre": tested,
        "trend": trend,
        "units_per_pre_period": round(ratio, 2),
        "n_replications": scored,
        "n_inconclusive": inconclusive,
        **{f"{k}_rate": rate(v, scored) for k, v in count.items()},
    }


def smoothness_cell(job):
    index, (name, design, n_small, n_pre, reps) = job
    rng = np.random.default_rng([SEED, 2, index])
    warnings.simplefilter("ignore")
    excluded, inconclusive, ratio = 0, 0, np.nan
    for draw in range(reps):
        frame = panel(rng, design, n_small, n_pre, 3, 0.0)
        es = fit(name, design, frame, n_pre, 3, seed=draw).aggregate("event_study")
        out = dd.HonestDiD(method="smoothness", M=0.0).fit(es)
        verdict = excludes_zero(out)
        inconclusive += verdict is None
        excluded += bool(verdict)
        used = [e for e, ref in zip(es.event_time, es.is_reference) if not ref]
        counts = getattr(es, SUPPORT_ATTR).counts
        ratio = min(counts[e] for e in used) / sum(e < 0 for e in used)
    return {
        "estimator": name,
        "design": design,
        "n_small": n_small,
        "n_pre": int(sum(e < 0 for e in used)),
        "units_per_pre_period": round(ratio, 2),
        "n_replications": reps - inconclusive,
        "n_inconclusive": inconclusive,
        "excludes_zero_rate": rate(excluded, reps - inconclusive),
    }


def pretrend_jobs():
    cs = "CallawaySantAnna"
    jobs = [
        (cs, "units", n, k, 0.0, REPS)
        for k in (2, 4, 6)
        for n in (6, 12, 20, 25, 40, 60)
        if not (k == 2 and n > 40)
    ]
    for name in ("SunAbraham", "StackedDiD", "TwoStageDiD", "DMLDiD", "TripleDifference"):
        jobs += [(name, "units", n, 4, 0.0, REPS) for n in (6, 12, 25, 40)]
    jobs += [("TripleDifference", "units", 80, 4, 0.0, REPS)]
    for design in ("clusters", "survey", "few_controls", "staggered"):
        jobs += [(cs, design, n, 4, 0.0, REPS) for n in (6, 12, 25, 40)]
    jobs += [(cs, "units", n, 4, s, REPS) for n, s in ((12, 0.15), (25, 0.1), (40, 0.08))]
    return list(enumerate(jobs))


def smoothness_jobs():
    cs = "CallawaySantAnna"
    jobs = [(cs, "units", n, k, REPS) for k in (2, 4, 8) for n in (5, 10, 20, 40, 80)]
    jobs += [("StackedDiD", "units", n, 4, REPS) for n in (5, 10, 20, 40)]
    jobs += [(cs, d, n, 4, REPS) for d in ("few_controls", "staggered") for n in (5, 10, 20, 40)]
    return list(enumerate(jobs))


def checks(pre, smooth):
    pre, smooth = ([c for c in cells if c["n_replications"]] for cells in (pre, smooth))
    null = [c for c in pre if c["trend"] == 0.0]
    large = [c for c in null if c["units_per_pre_period"] >= UNITS_PER_PRE_PERIOD]
    small = [c for c in null if c["units_per_pre_period"] < UNITS_PER_PRE_PERIOD]
    s_large = [c for c in smooth if c["units_per_pre_period"] >= UNITS_PER_PRE_PERIOD]

    largest_chi2 = max((c["chi2_rate"] for c in large), default=None)
    largest_smooth = max((c["excludes_zero_rate"] for c in s_large), default=None)

    def slack(c):
        p = c["chi2_rate"]
        return 1.96 * np.sqrt(max(p * (1 - p), 1e-4) / c["n_replications"])

    return {
        "large_sample_check": bool(
            large and s_large and largest_chi2 <= 0.10 and largest_smooth <= 0.10
        ),
        "bonferroni_check": bool(
            small and all(c["bonferroni_rate"] <= c["chi2_rate"] + slack(c) for c in small)
        ),
        "largest_chi2_rate_at_or_above_rule": largest_chi2,
        "largest_smoothness_rate_at_or_above_rule": largest_smooth,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    args = parser.parse_args()
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        smooth_future = [pool.submit(smoothness_cell, job) for job in smoothness_jobs()]
        pre_future = [pool.submit(pretrend_cell, job) for job in pretrend_jobs()]
        pre = [f.result() for f in pre_future]
        smooth = [f.result() for f in smooth_future]
    payload = {
        "meta": {
            "seed": SEED,
            "alpha": ALPHA,
            "ar1_coefficient": RHO,
            "units_per_cluster": PER_CLUSTER,
            "units_per_pre_period_rule": UNITS_PER_PRE_PERIOD,
            "diff_diff_version": dd.__version__,
        },
        "checks": checks(pre, smooth),
        "pretrend": pre,
        "smoothness": smooth,
    }
    for cell in pre + smooth:
        print(" ".join(f"{k}={v}" for k, v in cell.items()))
    print(payload["checks"], f"{time.perf_counter() - started:.0f} s")
    if args.output:
        Path(args.output).write_text(json.dumps(payload, indent=1) + "\n")


if __name__ == "__main__":
    main()
