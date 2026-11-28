"""EfficientDiD numerical diagnostics: Omega* conditioning, ridge sensitivity,
the paper anchor, and the calibration of its inference.

Seeded and self-contained; prints the tables that the EfficientDiD notes in
``docs/methodology/REGISTRY.md`` and ``docs/performance-plan.md`` quote. Run once
per backend to compare the two::

    DIFF_DIFF_BACKEND=rust   python benchmarks/python/edid_omega_conditioning.py
    DIFF_DIFF_BACKEND=python python benchmarks/python/edid_omega_conditioning.py

``--quick`` cuts the simulation sizes (a smoke run; its numbers are noisier).

Sections
--------
1. No-covariate ``Omega*`` condition numbers per (g, t) cell.
2. Covariate-path ``Omega*(X)`` condition numbers per unit (recorded by wrapping
   the batched ridge solve; the estimator itself computes none).
3. One-ulp stability: perturb every outcome by one unit in the last place and
   report how far per-cell and overall estimates move, by ``omega_ridge``.
4. HRS Table 6 (Chen, Sant'Anna & Xie 2025): worst deviation, by ``omega_ridge``.
5. Covariate-path standard errors: calibration against the simulated sampling
   spread, and invariance to the size of the effect.
6. Hausman pretest under the null: mean statistic and rejection rate.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from typing import Any, Dict, List

import numpy as np
import pandas as pd

import diff_diff.efficient_did_covariates as cov_mod
from diff_diff import EfficientDiD, generate_staggered_data
from diff_diff._backend import HAS_RUST_BACKEND

HERE = os.path.dirname(os.path.abspath(__file__))
HRS = os.path.join(HERE, "..", "..", "tests", "data", "hrs_edid_validation.csv")
RIDGES = (0.0, 1e-8, 1e-6, 1e-4)
KW = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _summary(values) -> str:
    raw = np.asarray(list(values), dtype=float)
    raw = raw[~np.isnan(raw)]
    v = raw[np.isfinite(raw)]
    singular = int(np.isposinf(raw).sum())
    over = int((raw > 1e12).sum())  # an exactly singular matrix counts
    tail = f"(> 1e12: {over} of {raw.size}; exactly singular: {singular})"
    if v.size == 0:
        return f"no finite condition number  {tail}"
    return (
        f"min {v.min():.3g}  median {np.median(v):.3g}  p99 {np.quantile(v, 0.99):.3g}  "
        f"max {v.max():.3g}  {tail}"
    )


# --------------------------------------------------------------------------- #
# panels
# --------------------------------------------------------------------------- #
def tutorial_panel() -> pd.DataFrame:
    return generate_staggered_data(
        n_units=300, n_periods=10, treatment_effect=2.0, dynamic_effects=False, seed=42
    )


def hrs_panel() -> pd.DataFrame:
    df = pd.read_csv(HRS)
    df["first_treat"] = df["first_treat"].astype(float)
    return df.rename(columns={"time": "period"})


def covariate_panel(n_units: int = 500, n_periods: int = 20, seed: int = 0) -> pd.DataFrame:
    """Five cohorts (periods 5, 8, 11, 14, 17) plus never-treated; five unit-level
    covariates that shift the outcome trend; AR(1) errors; effect 2."""
    rng = np.random.default_rng(seed)
    cohorts = np.array([5, 8, 11, 14, 17, 0])
    g = cohorts[rng.integers(0, len(cohorts), n_units)]
    x = rng.standard_normal((n_units, 5))
    level = rng.standard_normal(n_units)
    slope = x @ np.array([0.3, -0.2, 0.1, 0.0, 0.15])
    eps = np.zeros((n_units, n_periods))
    eps[:, 0] = rng.standard_normal(n_units)
    for t in range(1, n_periods):
        eps[:, t] = 0.5 * eps[:, t - 1] + rng.standard_normal(n_units) * np.sqrt(0.75)
    rows: List[Dict[str, Any]] = []
    for i in range(n_units):
        for t in range(n_periods):
            y = level[i] + 0.1 * (t + 1) + slope[i] * (t + 1) / n_periods + eps[i, t]
            if g[i] > 0 and (t + 1) >= g[i]:
                y += 2.0
            row = {"unit": i, "period": t + 1, "first_treat": int(g[i]), "outcome": y}
            row.update({f"x{k}": x[i, k] for k in range(5)})
            rows.append(row)
    return pd.DataFrame(rows)


def three_period_panel(rng, n_per_group: int, effect: float = 1.0) -> pd.DataFrame:
    n = 2 * n_per_group
    y = rng.standard_normal((n, 3))
    y[:n_per_group, 2] += effect
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n), 3),
            "period": np.tile(np.arange(3), n),
            "first_treat": np.repeat(np.where(np.arange(n) < n_per_group, 2, 0), 3),
            "outcome": y.ravel(),
        }
    )


def small_covariate_panel(rng, n_per_group: int, effect: float) -> pd.DataFrame:
    n = 2 * n_per_group
    x = rng.standard_normal(n)
    level = rng.standard_normal(n)
    rows = []
    for i in range(n):
        treated = i < n_per_group
        for t in range(3):
            y = level[i] + 0.3 * t + 0.5 * x[i] * t + rng.standard_normal()
            if treated and t == 2:
                y += effect
            rows.append(
                {
                    "unit": i,
                    "period": t,
                    "first_treat": 2 if treated else 0,
                    "outcome": y,
                    "x": x[i],
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
def section_nocov_conditioning() -> None:
    print("\n1. No-covariate Omega* condition numbers per (g, t) cell (PT-All)")
    for name, df in (("staggered n=300 T=10 seed=42", tutorial_panel()), ("HRS", hrs_panel())):
        for ridge in (None, 0.0):
            kwargs = {} if ridge is None else {"omega_ridge": ridge}
            res = _quiet(EfficientDiD(pt_assumption="all", **kwargs).fit, df, **KW)
            lengths = sorted({len(w) for w in res.efficient_weights.values()})
            label = "default ridge" if ridge is None else "omega_ridge=0"
            print(
                f"   {name:<30} {label:<14} moments per cell {lengths[0]}-{lengths[-1]}  "
                + _summary((res.omega_condition_numbers or {}).values())
            )


def _recorded_conditions(df: pd.DataFrame, covariates: List[str]) -> List[float]:
    conds: List[float] = []
    original = cov_mod._ridge_solve_weights

    def spy(omega_stack, omega_ridge):
        conds.extend(np.linalg.cond(omega_stack).tolist())
        return original(omega_stack, omega_ridge)

    cov_mod._ridge_solve_weights = spy
    try:
        _quiet(EfficientDiD(pt_assumption="all").fit, df, covariates=covariates, **KW)
    finally:
        cov_mod._ridge_solve_weights = original
    return conds


def section_covariate_conditioning(sizes) -> None:
    print("\n2. Covariate-path Omega*(X) condition numbers per unit and cell (PT-All)")
    covs = [f"x{k}" for k in range(5)]
    for n in sizes:
        t0 = time.time()
        conds = _recorded_conditions(covariate_panel(n_units=n), covs)
        print(
            f"   n={n:<5} T=20, 5 cohorts, 5 covariates: {_summary(conds)}  [{time.time() - t0:.0f}s]"
        )


def _one_ulp(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["outcome"] = np.nextafter(out["outcome"].to_numpy(), np.inf)
    return out


def section_one_ulp(n_units: int) -> None:
    print(f"\n3. One-ulp stability on the covariate panel (n={n_units}, PT-All)")
    covs = [f"x{k}" for k in range(5)]
    df = covariate_panel(n_units=n_units)
    bumped = _one_ulp(df)
    for ridge in RIDGES:
        t0 = time.time()
        a = _quiet(
            EfficientDiD(pt_assumption="all", omega_ridge=ridge).fit, df, covariates=covs, **KW
        )
        b = _quiet(
            EfficientDiD(pt_assumption="all", omega_ridge=ridge).fit, bumped, covariates=covs, **KW
        )
        cell = max(
            abs(b.group_time_effects[k]["effect"] - v["effect"]) / max(abs(v["effect"]), 1e-12)
            for k, v in a.group_time_effects.items()
            if k[1] >= k[0] and np.isfinite(v["effect"])
        )
        print(
            f"   omega_ridge={ridge:<6g} worst post-treatment cell {cell:.2e} rel   "
            f"overall ATT {abs(b.att - a.att) / abs(a.att):.2e} rel   SE {abs(b.se - a.se) / a.se:.2e} rel"
            f"   [{time.time() - t0:.0f}s]"
        )


TABLE6 = {
    (8, 8): (3072, 806),
    (8, 9): (1112, 637),
    (8, 10): (1038, 817),
    (9, 9): (3063, 690),
    (9, 10): (90, 641),
    (10, 10): (2908, 894),
}
TABLE6_ES = {0: (3024, 486), 1: (692, 471), 2: (1038, 816)}
TABLE6_ES_AVG = (1585, 521)


def section_hrs() -> None:
    print("\n4. HRS Table 6: worst deviation in units of the published SE (PT-All)")
    df = hrs_panel()
    for ridge in RIDGES + (None,):
        kwargs = {} if ridge is None else {"omega_ridge": ridge}
        res = _quiet(EfficientDiD(pt_assumption="all", **kwargs).fit, df, **KW)
        gt = {(int(g), int(t)): v for (g, t), v in res.group_time_effects.items()}
        es = res.aggregate("event_study").to_dataframe().set_index("event_time")
        cells = max(abs(gt[k]["effect"] - e) / se for k, (e, se) in TABLE6.items())
        horizons = max(abs(es.loc[e, "att"] - v) / se for e, (v, se) in TABLE6_ES.items())
        avg = abs(es.loc[[0, 1, 2], "att"].mean() - TABLE6_ES_AVG[0]) / TABLE6_ES_AVG[1]
        se_ratio = [gt[k]["se"] / se for k, (_, se) in TABLE6.items()]
        label = "default" if ridge is None else f"{ridge:g}"
        print(
            f"   omega_ridge={label:<8} ATT(g,t) {cells:.4f}   ES(e) {horizons:.4f}   ES_avg {avg:.4f}"
            f"   analytical / published SE {min(se_ratio):.3f}-{max(se_ratio):.3f}"
        )


def section_covariate_se(reps: int) -> None:
    print(f"\n5. Covariate-path standard errors ({reps} panels of 100 + 100 units, PT-All)")
    for effect in (0.0, 2.0, 10.0):
        atts, ses, covered = [], [], 0
        for r in range(reps):
            df = small_covariate_panel(np.random.default_rng(5000 + r), 100, effect)
            res = _quiet(EfficientDiD(pt_assumption="all").fit, df, covariates=["x"], **KW)
            atts.append(res.att)
            ses.append(res.se)
            covered += res.conf_int[0] <= effect <= res.conf_int[1]
        print(
            f"   true ATT {effect:<5g} mean SE {np.mean(ses):.4f}   sampling SD {np.std(atts, ddof=1):.4f}"
            f"   ratio {np.mean(ses) / np.std(atts, ddof=1):.3f}   95% coverage {covered / reps:.3f}"
        )


def _staggered_null_panel(rng, n_per_group: int = 80) -> pd.DataFrame:
    cohorts = [3, 5, 0]
    rows = []
    unit = 0
    for g in cohorts:
        for _ in range(n_per_group):
            level = rng.standard_normal()
            for t in range(1, 8):
                y = level + 0.2 * t + rng.standard_normal() + (1.0 if g and t >= g else 0.0)
                rows.append({"unit": unit, "period": t, "first_treat": g, "outcome": y})
            unit += 1
    return pd.DataFrame(rows)


def _collinear_panel(rng, n_per_group: int = 100, eps: float = 1e-3) -> pd.DataFrame:
    """Three periods with period 1 within ``eps`` of period 0, so the long and the
    short difference-in-differences are nearly one moment and the ridge binds."""
    df = three_period_panel(rng, n_per_group, effect=0.0)
    y = df["outcome"].to_numpy().reshape(-1, 3)
    y0 = y[:, 0]
    y1 = y0 + eps * y[:, 1]
    df["outcome"] = np.column_stack([y0, y1, y1 + y[:, 2]]).ravel()
    return df


def _clustered_panel(rng, n_clusters: int = 40, size: int = 6) -> pd.DataFrame:
    """Three periods; treatment assigned by cluster; a shock shared within cluster."""
    n = n_clusters * size
    cluster = np.arange(n) // size
    y = np.repeat(rng.standard_normal((n_clusters, 3)), size, axis=0) + rng.standard_normal((n, 3))
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n), 3),
            "period": np.tile(np.arange(3), n),
            "first_treat": np.repeat(np.where(cluster % 2 == 0, 2, 0), 3),
            "outcome": y.ravel(),
            "cl": np.repeat(cluster, 3),
        }
    )


def _difference_of_variances_statistic(df: pd.DataFrame) -> float:
    """Theorem A.1 as printed, for a single-cell design: ``delta^2 / (Var_post - Var_all)``
    from the two fits' unit-level scores. NaN when the difference is not positive."""
    fits = {
        a: _quiet(EfficientDiD(pt_assumption=a).fit, df, store_eif=True, **KW)
        for a in ("all", "post")
    }
    (cell,) = [k for k in fits["post"].group_time_effects if k[1] - k[0] >= 0]
    delta = fits["post"].group_time_effects[cell]["effect"] - (
        fits["all"].group_time_effects[cell]["effect"]
    )
    e_all = fits["all"].influence_functions[cell]
    e_post = fits["post"].influence_functions[cell]
    v = (np.sum(e_post**2) - np.sum(e_all**2)) / len(e_all) ** 2
    return float(delta**2 / v) if v > 1e-15 else float("nan")


def section_hausman(reps_simple: int, reps_staggered: int) -> None:
    from scipy.stats import chi2

    print("\n6. Hausman pretest under the null (PT-All holds)")
    print("   pretest = covariance of paired score differences (what hausman_pretest uses);")
    print("   printed = Theorem A.1's difference of variances, unit level, single-cell designs")
    designs = (
        ("three periods, one cohort, 100 + 100 units", reps_simple, three_period_panel, {}, True),
        ("same, period 1 within 1e-3 of period 0", reps_simple // 2, _collinear_panel, {}, True),
        (
            "seven periods, cohorts 3 and 5, 80 per group",
            reps_staggered,
            _staggered_null_panel,
            {},
            False,
        ),
        (
            "same design, 300 per group",
            reps_staggered // 2,
            lambda rng: _staggered_null_panel(rng, 300),
            {},
            False,
        ),
        (
            "three periods, 40 clusters of 6, cluster='cl'",
            reps_staggered,
            _clustered_panel,
            {"cluster": "cl"},
            False,
        ),
    )
    for name, reps, make, extra, single_cell in designs:
        ratios, dfs, rejections = [], [], 0
        printed = []
        for r in range(reps):
            rng = np.random.default_rng(20260 + r)
            df = make(rng, 100) if make is three_period_panel else make(rng)
            test = _quiet(EfficientDiD.hausman_pretest, df, **KW, **extra)
            if single_cell:
                printed.append(_difference_of_variances_statistic(df))
            if not np.isfinite(test.statistic):
                continue
            ratios.append(test.statistic / test.df)
            dfs.append(test.df)
            rejections += test.p_value < 0.05
        line = (
            f"   {name}: pretest {len(ratios)} of {reps} defined   mean H/df {np.mean(ratios):.3f}"
            f"   5% rejection {rejections / len(ratios):.3f}   mean df {np.mean(dfs):.2f}"
        )
        if single_cell:
            h = np.asarray(printed)
            ok = np.isfinite(h)
            line += (
                f"   | printed {int(ok.sum())} of {reps} defined   mean H {h[ok].mean():.3f}"
                f"   5% rejection {np.mean(chi2.sf(h[ok], 1) < 0.05):.3f}"
            )
        print(line)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--quick", action="store_true", help="smaller simulations")
    args = parser.parse_args(argv)
    backend = "rust" if HAS_RUST_BACKEND else "python"
    print(f"EfficientDiD numerical diagnostics (backend: {backend}, quick={args.quick})")
    section_nocov_conditioning()
    section_covariate_conditioning((300,) if args.quick else (500, 1000))
    section_one_ulp(200 if args.quick else 500)
    section_hrs()
    section_covariate_se(100 if args.quick else 500)
    section_hausman(300 if args.quick else 2000, 100 if args.quick else 500)
    return 0


if __name__ == "__main__":
    sys.exit(main())
