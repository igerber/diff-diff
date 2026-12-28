"""Error rates and power of the pre-treatment trend checks.

Simulates panels with shared period shocks, unit levels, persistent errors, a real trend gap
and units that leave early, and counts how often each check rejects (or confirms
equivalence) at 5%. The last table repeats the four panels of issue #1323.

    python benchmarks/python/simulate_trend_checks.py            # all tables
    python benchmarks/python/simulate_trend_checks.py --runs 50  # quick look

It also runs on versions whose ``check_parallel_trends`` has no ``unit``; that column is then
empty. ``--runs`` replaces the number of runs of every table.
"""

import argparse
import inspect
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from diff_diff import (
    check_parallel_trends,
    check_parallel_trends_robust,
    equivalence_test_trends,
)
from diff_diff.utils import safe_inference

HAS_UNIT = "unit" in inspect.signature(check_parallel_trends).parameters
HAS_CLUSTER = "cluster" in inspect.signature(check_parallel_trends).parameters
SHUFFLES = 199


def panel(
    seed,
    n=100,
    n_treated=50,
    periods=10,
    shock=1.0,
    rho=0.0,
    gap=0.0,
    leave=False,
    grow=False,
    ends=1.0,
):
    """Unit levels with SD 2, errors with SD 1 (up to 3 if they grow), shared shocks.

    ``ends`` multiplies the errors of the first and last period.
    """
    rng = np.random.default_rng(seed)
    treated = np.arange(n) < n_treated
    errors = np.zeros((n, periods))
    errors[:, 0] = rng.normal(size=n)
    for t in range(1, periods):
        errors[:, t] = rho * errors[:, t - 1] + np.sqrt(1 - rho**2) * rng.normal(size=n)
    if grow:
        errors *= np.linspace(1, 3, periods)
    errors[:, [0, -1]] *= ends
    y = errors + shock * rng.normal(size=periods) + 2 * rng.normal(size=n)[:, None]
    y += gap * treated[:, None] * np.arange(periods)
    unit, t = np.divmod(np.arange(n * periods), periods)
    data = pd.DataFrame({"unit": unit, "t": t, "treated": treated[unit].astype(int)})
    data["y"] = y.ravel()
    if leave:  # half of the treated and 10% of the others leave half way
        leaves = rng.random(n) < np.where(treated, 0.5, 0.1)
        data = data[~(leaves[unit] & (t >= periods // 2))]
    return data


def issue_panel(seed, n_treated=60, leave=False, own=0.0):
    """The panels of #1323: a common curved trend, 60 comparison units, 8 periods."""
    rng = np.random.default_rng(seed)
    unit, t = np.divmod(np.arange((n_treated + 60) * 8), 8)
    data = pd.DataFrame({"unit": unit, "t": t, "treated": (unit < n_treated).astype(int)})
    slope = own * rng.normal(size=n_treated + 60)
    data["y"] = 0.1 * t**2 + slope[unit] * t + rng.normal(0, 0.3, len(data))
    return data[(data["treated"] == 0) | (t < 4) | (unit % 3 == 0)] if leave else data


def run_checks(task):
    """One simulated panel: rejections, confirmations and the mean difference."""
    make, seed, options, margin, with_units_only = task
    warnings.simplefilter("ignore")
    data = make(seed, **options)
    kw = dict(outcome="y", time="t", treatment_group="treated")
    kw["pre_periods"] = sorted(data["t"].unique())
    out = {}
    for label, extra in (("", {}), (", unit=", {"unit": "unit"})):
        if not extra and with_units_only:
            continue
        if not extra or HAS_UNIT:
            out[f"slope{label}"] = check_parallel_trends(data, **kw, **extra)["p_value"]
        out[f"equiv.{label}"] = equivalence_test_trends(
            data, **kw, **extra, equivalence_margin=margin
        )["tost_p_value"]
        robust = check_parallel_trends_robust(data, **kw, **extra, n_permutations=SHUFFLES, seed=1)
        out[f"Wass.{label}"] = robust["wasserstein_p_value"]
        out[f"KS{label}"] = robust["ks_p_value"]
    # no p-value counts as neither a rejection nor a confirmation
    row = {name: float(p <= 0.05) for name, p in out.items()}
    row["mean diff."] = robust["mean_difference"]
    row["no p"] = float(np.isnan(out["KS, unit="]))
    return row


def state_panel(seed, states, trend, gap=0.0):
    """States of 10 counties, 6 periods, half of the states treated.

    Counties share state-period shocks (SD 0.3) and a state trend (SD ``trend``).
    """
    rng = np.random.default_rng(seed)
    state, unit, t = (i.ravel() for i in np.indices((states, 10, 6)))
    treated = (state < states // 2).astype(int)
    y = rng.normal(size=len(t)) + 0.3 * rng.normal(size=(states, 6))[state, t]
    y += (trend * rng.normal(size=states)[state] + gap * treated) * t
    return pd.DataFrame(
        {"unit": 10 * state + unit, "state": state, "t": t, "treated": treated, "y": y}
    )


def rejects_by_cluster(task):
    seed, kw = task
    d = state_panel(seed, **kw)
    p = []
    for cluster in (None, "state"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = check_parallel_trends(
                d, "y", "t", "treated", list(range(6)), unit="unit", cluster=cluster
            )
        p.append(res["p_value"])
    return np.array(p) <= 0.05


def slope_without_units(task):
    """Whether the slope check without ``unit`` rejects."""
    seed, options = task
    warnings.simplefilter("ignore")
    data = panel(seed, **options)
    pre = sorted(data["t"].unique())
    return check_parallel_trends(data, "y", "t", "treated", pre_periods=pre)["p_value"] <= 0.05


def cr1_rejects(seed, n=60, n_treated=2, periods=10):
    """CR1 clustered by unit with G - 1 df, for the slope difference of a balanced panel."""
    data = panel(seed, n=n, n_treated=n_treated, periods=periods)
    t = np.arange(periods) - (periods - 1) / 2
    slopes = data["y"].to_numpy().reshape(n, periods) @ t / (t @ t)
    groups = slopes[:n_treated], slopes[n_treated:]
    variance = sum(((g - g.mean()) ** 2).sum() / len(g) ** 2 for g in groups)
    rows = n * periods
    variance *= n / (n - 1) * (rows - 1) / (rows - periods - 1)
    difference = groups[0].mean() - groups[1].mean()
    return safe_inference(difference, np.sqrt(variance), df=n - 1)[1] <= 0.05


def table(pool, title, cases, make=panel, runs=300, margin=0.15, with_units_only=False):
    print(f"\n{title} ({runs} runs per row, margin {margin})")
    rows = {}
    for name, options in cases.items():
        tasks = [(make, seed, options, margin, with_units_only) for seed in range(runs)]
        rows[name] = pd.DataFrame(pool.map(run_checks, tasks, chunksize=5)).mean()
    print(pd.DataFrame(rows).T.round(2).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, help="runs per row in every table")
    parser.add_argument("--processes", type=int, default=6)
    args = parser.parse_args()
    with Pool(args.processes) as pool:
        table(
            pool,
            "50 + 50 units, 10 periods",
            {
                "equal trends": {},
                "equal trends, no shared shock": {"shock": 0.0},
                "trend gap 0.06": {"gap": 0.06},
                "trend gap 0.1": {"gap": 0.1},
                "true gap equals the margin": {"gap": 0.15},
                "errors persist (AR 0.7)": {"rho": 0.7},
            },
            runs=args.runs or 300,
        )
        few = dict(n=60, periods=6, rho=0.7)
        table(
            pool,
            "Few treated units, and units that leave early",
            {
                "12 treated of 60, 6 periods, errors persist": dict(few, n_treated=12),
                "2 treated of 60, 10 periods": dict(n=60, n_treated=2),
                "uneven exits, 8 periods": dict(periods=8, leave=True),
                "uneven exits, noise grows": dict(periods=8, leave=True, grow=True),
                "uneven exits, trend gap 0.15": dict(periods=8, leave=True, gap=0.15),
            },
            runs=args.runs or 400,
            with_units_only=True,
        )
        table(
            pool,
            "Panels of #1323, equal expected trends",
            {
                "complete": {},
                "two thirds of the treated leave": {"leave": True},
                "own trends": {"own": 0.5},
                "own trends, one treated unit": {"own": 0.5, "n_treated": 1},
            },
            make=issue_panel,
            runs=args.runs or 200,
            margin=0.5,
            with_units_only=True,
        )
        runs = args.runs or 4000
        print(f"\nEqual trends rejected at 5% ({runs} runs per row)")
        for ends in (1.0, 1.5, 2.0, 3.0):
            tasks = [(seed, {"ends": ends}) for seed in range(runs)]
            rate = np.mean(pool.map(slope_without_units, tasks, chunksize=50))
            print(f"slope without unit=, SD of the end periods x {ends}: {rate:.1%}")
        if HAS_CLUSTER:
            runs = args.runs or 1000
            print(f"\nCounties in states, slope check rejects at 5% ({runs} runs per row)")
            for name, kw in (
                ("shared shocks", dict(trend=0.0)),
                ("shocks and state trends", dict(trend=0.2)),
                ("shocks and state trends, gap 0.3", dict(trend=0.2, gap=0.3)),
            ):
                for states in (6, 10, 20, 40):
                    tasks = [(seed, dict(kw, states=states)) for seed in range(runs)]
                    unit, state = np.mean(pool.map(rejects_by_cluster, tasks, chunksize=20), axis=0)
                    print(f"{name}, {states} states: by county {unit:.1%}, by state {state:.1%}")
        runs = args.runs or 4000
        rate = np.mean(pool.map(cr1_rejects, range(runs), chunksize=50))
        print(f"CR1 with G - 1 df, 2 treated of 60 units: {rate:.1%}", flush=True)


if __name__ == "__main__":
    main()
