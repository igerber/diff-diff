#!/usr/bin/env python3
"""What does the way the treated markets were chosen do to a design that passes?

Markets are often named by a rule of thumb: the weak ones, the growing ones, a
whole region. This study runs ``diagnose_design(treated_units=...)`` and the
campaign for such lists and reports what happens. It is a description of
simulated markets, with no pass or fail limits: it shows how a rule can go
wrong, not how often it will for a given company.

Design. The process of ``declared_units_process.py``: 50 markets, 104 weeks,
``n_pre = 12``, ``n_post = 4``, ``DifferenceInDifferences(cluster="unit")``,
AR(1) noise (0.5) of unit variance, with seasonality that differs by market
(``season``, SD 0.5) or without it (``noseason``). 20 or 10 markets are named:

  random        at random
  lowgrowth, highgrowth   by the mean of the last ``w`` weeks minus the mean of
                the ``w`` weeks before (``w`` of 12 and 52)
  lowlevel, highlevel     by the raw mean of the last ``w`` weeks (12 and 52)
  halfgrowth, halflevel   half by lowgrowth or lowlevel, the rest at random
  trend         at random, with a trend of their own of 0.01 a week
  regions       all markets of 4 (or 2) of ten regions of five markets, when a
                share of 0.25 or 0.5 of the noise variance is common to a region
                (no season)
  spread        as many markets at random, under the same regional shocks

Per history: both size checks with 500 random-units draws and the library's
rules, the minimum detectable effect, and 40 campaigns without an effect, all
in closed form and compared with ``diagnose_design`` on 20 histories.

  recent gap    ``recent_gap`` of the library: the named markets' average minus
                the others', in the last 12 weeks minus the weeks before

Usage:
    python benchmarks/python/declared_units_choice.py \\
        --output benchmarks/data/declared_units_choice.json
"""

import argparse
import json
import os
import sys
import time
import warnings
from functools import lru_cache
from pathlib import Path

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[_var] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

import diff_diff  # noqa: E402
from benchmarks.python.declared_units_process import (  # noqa: E402
    ALPHA,
    DRAWS,
    ESTIMATORS,
    N_PERIODS,
    N_POST,
    N_PRE,
    N_UNITS,
    POWER,
    RHO,
    SEASON_SD,
    _ar1,
    _mean,
    _share,
    continue_history,
    critical_value,
    date_changes,
    did_estimates,
    long_frame,
    simulate,
)
from diff_diff import diagnose_design  # noqa: E402
from diff_diff.design import (  # noqa: E402
    _MDE_CHECK_MARGIN,
    _UNITS_BOUND_FACTOR,
    _effective_dates,
    _planned_mde,
    _recent_gap,
    _size_controlled,
)

BASE_SEED = 20261231
CAMPAIGNS, HISTORIES, N_COMPARED = 40, 1000, 20
SEASONS = {"season": SEASON_SD, "noseason": 0.0}
RULES = (
    ("random", None),
    ("lowgrowth", 12),
    ("highgrowth", 12),
    ("lowgrowth", 52),
    ("highgrowth", 52),
    ("lowlevel", 12),
    ("highlevel", 12),
    ("lowlevel", 52),
    ("highlevel", 52),
    ("halfgrowth", 12),
    ("halflevel", 12),
    ("trend", None),
)
TREND = 0.01


def build_cells():
    cells = {}
    for k in (20, 10):
        for season in SEASONS:
            for rule, w in RULES:
                name = rule if w is None else f"{rule}{w}"
                cells[f"{season}_{name}_K{k}"] = dict(season=season, rule=rule, w=w, k=k)
        for share in (0.25, 0.5):
            for rule in ("regions", "spread"):
                cells[f"shared{share}_{rule}_K{k}"] = dict(region_share=share, rule=rule, k=k)
    return cells


CELLS = build_cells()


def name_markets(rng, config):
    """The history, the named markets and a function that continues the history."""
    k, rule, w = config["k"], config["rule"], config.get("w")
    if rule in ("regions", "spread"):
        share = config["region_share"]
        region = _ar1(rng, (N_UNITS // 5,), N_PERIODS, RHO)
        own = _ar1(rng, (N_UNITS,), N_PERIODS, RHO)

        def outcome(region, own):
            return np.sqrt(share) * np.repeat(region, 5, axis=1) + np.sqrt(1 - share) * own

        def campaign(rng):
            return outcome(
                _continue(rng, (N_UNITS // 5,), region[-1]), _continue(rng, (N_UNITS,), own[-1])
            )

        treated = np.arange(k) if rule == "regions" else rng.choice(N_UNITS, k, replace=False)
        return outcome(region, own), np.sort(treated), campaign
    slopes, treated = np.zeros(N_UNITS), None
    if rule in ("random", "trend"):
        treated = rng.choice(N_UNITS, k, replace=False)
        slopes[treated] = TREND if rule == "trend" else 0.0
    history, state = simulate(rng, np.ones(N_UNITS), N_PERIODS, SEASONS[config["season"]], slopes)
    if treated is None:
        score = history[-w:].mean(axis=0)
        if rule.endswith("growth"):
            score = score - history[-2 * w : -w].mean(axis=0)
        order = np.argsort(-score if rule.startswith("high") else score)
        n_ranked = k // 2 if rule.startswith("half") else k
        treated = np.concatenate(
            [order[:n_ranked], rng.choice(order[n_ranked:], k - n_ranked, replace=False)]
        )
    return history, np.sort(treated), lambda rng: continue_history(rng, state)


def _continue(rng, shape, last):
    return _ar1(rng, shape, N_POST, RHO, start=last)


@lru_cache(maxsize=None)
def critical(n_pre):
    """It depends on the layout of the window only."""
    history, _ = simulate(np.random.default_rng(0), np.ones(N_UNITS))
    return critical_value(history, n_pre)


def scored_estimates(changes, treated, level, n_pre=N_PRE):
    """``did_estimates``, refusing a fit whose p-value the library might withhold.

    The library withholds inference for a standard error at rounding level, 1e-12
    of the largest outcome of the window. This stops far earlier, at 1e-9 of
    ``level``, the largest outcome of the whole history.
    """
    estimate, se = did_estimates(changes, treated, n_pre)
    if not np.all(se > 1e-9 * level):
        raise ValueError("a standard error near rounding level: the library may lose this fit")
    return estimate, se


def diagnosis(history, treated, seed, n_pre=N_PRE):
    """The two size checks and the MDE, as diagnose_design computes them."""
    changes = date_changes(history, n_pre)[::-1]  # most recent date first
    crit, level = critical(n_pre), np.abs(history).max()
    estimate, se = scored_estimates(changes, treated, level, n_pre)
    dates_rate = float(np.mean(np.abs(estimate) > crit * se))
    # The library's random-units draws: a generator per draw; the date, then the units.
    seeds, rejects = np.random.default_rng(seed), 0
    for _ in range(DRAWS):
        rng = np.random.default_rng(seeds.integers(0, 2**31))
        row = changes[[rng.integers(len(changes))]]
        drawn = rng.choice(N_UNITS, size=len(treated), replace=False)
        one, one_se = scored_estimates(row, drawn, level, n_pre)
        rejects += bool(abs(one[0]) > crit * one_se[0])
    units_rate = rejects / DRAWS
    effective = _effective_dates(len(changes), n_pre + N_POST)
    passes = _size_controlled(
        dates_rate, len(changes), 0, ALPHA, n_effective=effective
    ) and _size_controlled(units_rate, DRAWS, 0, ALPHA, max_bound=_UNITS_BOUND_FACTOR * ALPHA)
    mde = _planned_mde(estimate - crit * se, estimate + crit * se, POWER)
    return dict(
        dates_rate=dates_rate,
        units_rate=units_rate,
        passes=passes,
        # As in the library: none for a design that fails a size check.
        mde=mde * (1.0 + _MDE_CHECK_MARGIN) if passes and mde > 0 else None,
    )


def one_history(cell, index):
    seeds = np.random.SeedSequence([BASE_SEED, list(CELLS).index(cell), index]).spawn(3)
    history, treated, campaign = name_markets(np.random.default_rng(seeds[0]), CELLS[cell])
    record = diagnosis(history, treated, int(seeds[1].generate_state(1)[0]))
    gap = _recent_gap(history, treated, N_PRE)
    record["gap"] = gap["recent"] - gap["earlier"]
    rng = np.random.default_rng(seeds[2])
    later = np.array([campaign(rng).mean(axis=0) for _ in range(CAMPAIGNS)])
    estimate, se = scored_estimates(
        later - history[-N_PRE:].mean(axis=0), treated, np.abs(history).max()
    )
    half = critical(N_PRE) * se
    record["realized_fpr"] = float(np.mean(np.abs(estimate) > half))
    if record["mde"] is not None:
        record["power_positive"] = float(np.mean(estimate + record["mde"] - half > 0))
        record["power_negative"] = float(np.mean(estimate - record["mde"] + half < 0))
    return record


def chunk(task):
    cell, first, last = task
    return [one_history(cell, index) for index in range(first, last)]


def compare_with_library(index):
    """Largest difference between this script and ``diagnose_design`` on one history."""
    cell = ("season_random_K20", "season_lowgrowth12_K20", "shared0.25_spread_K20")[index % 3]
    rng = np.random.default_rng([BASE_SEED, 10**6, index])
    history, treated, _ = name_markets(rng, CELLS[cell])
    label = "DifferenceInDifferences"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = diagnose_design(
            long_frame(history, 1),
            "y",
            "unit",
            "period",
            {label: ESTIMATORS[label]()},
            cohort_periods=[N_PERIODS - N_POST + 1],
            treated_units=treated.tolist(),
            n_pre=N_PRE,
            power=POWER,
            n_simulations=DRAWS,
            seed=index,
            progress=False,
        )
    mine, gap = diagnosis(history, treated, index), _recent_gap(history, treated, N_PRE)
    differences = [
        abs(mine["dates_rate"] - float(result.power_results[label][0].rejection_rate)),
        abs(mine["units_rate"] - float(result._units_cells[label].rejection_rate)),
        *(abs(gap[name] - result.recent_gap[name]) for name in gap),
    ]
    mde = float(result.mde[label])
    with_mde = bool(np.isfinite(mde))
    same = mine["passes"] == result.size_controlled[label]
    same = same and with_mde == (mine["mde"] is not None)
    if with_mde and same:
        differences.append(abs(mine["mde"] - mde))
    return dict(difference=max(differences), same=bool(same), with_mde=with_mde)


def summarize(cell, records):
    passing = [r for r in records if r["passes"]]
    powered = [r for r in passing if r["mde"] is not None]
    return dict(
        CELLS[cell],
        n_histories=len(records),
        passes=_share([r["passes"] for r in records]),
        false_positive_rate=_mean([r["realized_fpr"] for r in records]),
        false_positive_rate_when_passing=_mean([r["realized_fpr"] for r in passing]),
        power_positive_when_passing=_mean([r["power_positive"] for r in powered]),
        power_negative_when_passing=_mean([r["power_negative"] for r in powered]),
        mde_when_passing=_mean([r["mde"] for r in powered]),
        gap=_mean([r["gap"] for r in records]),
        gap_when_passing=_mean([r["gap"] for r in passing]),
        gap_size_when_passing=_mean([abs(r["gap"]) for r in passing]),
    )


def main():
    from multiprocessing import Pool

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, help="Path of the summary JSON to write.")
    parser.add_argument("--n-histories", type=int, default=None, help="Override every count.")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()

    cells, started = {}, time.time()
    counts = {cell: args.n_histories or HISTORIES for cell in CELLS}
    with Pool(args.processes) as pool:
        compared = pool.map(compare_with_library, range(N_COMPARED), chunksize=1)
        comparison = dict(
            histories=N_COMPARED,
            with_mde=sum(c["with_mde"] for c in compared),
            largest_difference=max(c["difference"] for c in compared),
            same_verdicts=all(c["same"] for c in compared),
        )
        print(f"compared with diagnose_design: {comparison}", flush=True)
        if comparison["largest_difference"] > 1e-9 or not comparison["same_verdicts"]:
            raise SystemExit("The closed form does not reproduce diagnose_design.")
        pending = {
            cell: pool.map_async(
                chunk, [(cell, i, min(i + 50, n)) for i in range(0, n, 50)], chunksize=1
            )
            for cell, n in counts.items()
        }
        for cell in CELLS:
            cells[cell] = summarize(cell, [r for part in pending[cell].get() for r in part])
            if len(cells) % 14 == 0:
                print(f"{len(cells)}/{len(CELLS)} cells, {time.time() - started:.0f} s", flush=True)
    payload = dict(
        meta=dict(
            script="benchmarks/python/declared_units_choice.py",
            diff_diff_version=diff_diff.__version__,
            n_units=N_UNITS,
            n_periods=N_PERIODS,
            n_pre=N_PRE,
            n_post=N_POST,
            alpha=ALPHA,
            power=POWER,
            draws=DRAWS,
            campaigns=CAMPAIGNS,
            seeding=f"SeedSequence([{BASE_SEED}, cell index, m]).spawn(3)",
            compared_with_diagnose_design=comparison,
            complete=all(cells[c]["n_histories"] == HISTORIES for c in CELLS),
        ),
        cells=cells,
    )
    Path(args.output).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
