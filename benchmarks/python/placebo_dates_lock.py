#!/usr/bin/env python3
"""Simulation study for the design lock of declared treated units.

When several estimators are compared, ``DesignDiagnosisResults.lock()``
reruns the chosen one alone, so that its reported numbers are not the ones it
was chosen on. With declared treated units only the random-units check is
drawn: the placebo dates are the panel's own history, so the rerun repeats
them exactly. Questions:

  A  How much does choosing among estimators on the same placebo dates
     overstate the chosen estimator's power at its minimum detectable effect?
  B  Does the lock's rerun reproduce the placebo-date results exactly?

Design. The data-generating process of ``placebo_dates_size_check.py``
(scenarios S1, S2 and S4): 50 units, 104 periods, 20 units declared at random
per history, ``n_pre = 12``, ``n_post = 4``. Per history:
``diagnose_design(treated_units=..., power=0.8, n_simulations=200)`` over the
cell's estimators. The choice is the smallest reported MDE among the
estimators whose size check passes (ties go to the earlier estimator); a
history with no reported MDE is a "no pick". Then the process is continued
200 times for ``n_post`` periods, and every estimator with a reported MDE is
fitted on the last ``n_pre`` periods plus each continuation with its MDE
injected with each sign. Its realized power is the detection rate (p < alpha
with the injected sign) in the weaker sign; it is used when at most 10% of
the continuation fits of each sign are lost. Picked histories are locked
(``lock(chosen, data=panel)``).

Cells (100 histories each): S1, S2 and S4 with four estimators (DiD clustered
on the unit, CallawaySantAnna, ImputationDiD, SunAbraham); and the full menu
(every estimator the mode supports: DiD and TWFE clustered on the unit,
CallawaySantAnna, SunAbraham, ImputationDiD, TwoStageDiD,
StackedDiD(kappa_pre=3, kappa_post=3), EfficientDiD) in S1 and S4.

Selection effect. For each estimator, its mean realized power over the
histories where it was chosen minus its mean realized power over all
histories, averaged over estimators with weights equal to their usable picks.
A negative value means that the chosen estimator detects its MDE less often
than the same estimator does without a choice: the choice overstates its
power. A pick whose continuations lose more than 10% is excluded from the
effect and counted. The standard error is a bootstrap over histories (2,000
resamples, the whole computation redone; in a resample an estimator with no
usable pick contributes no term).

Checks (the PR that adds the lock requires both to pass):

  Selection effect check  In every cell, the selection effect minus 1.96
          bootstrap standard errors is at least -3 percentage points.
  Rerun reproduces the dates  Every picked history is rerun, and the lock's
          rerun row equals the comparison row of the chosen estimator on every
          field but ``size_controlled`` and ``mde`` (NaN equal to NaN), which
          change when the redrawn random-units check changes its verdict;
          the rerun's placebo-date check passes as the comparison's did, every
          verdict is recorded as a boolean, the lock's verdict is the
          conjunction of its two checks and equals its row's, and a rerun that passes reports the comparison's
          MDE (on the lock and in its row) and one that fails reports none.

``_DATES_SELECTION_PP`` in ``diff_diff/design.py`` is
``max(1, ceil(100 * max over cells of -(effect - 1.96 SE)))``: the largest
overstatement the cells allow, in whole points. The output JSON underwrites
the *lock rerun with declared units* Note in ``docs/methodology/REGISTRY.md``
section ``DesignDiagnosis``, and ``tests/test_methodology_design.py`` reads it.

Usage:
    # Full run (about 35 minutes on 8 cores)
    python benchmarks/python/placebo_dates_lock.py \\
        --output benchmarks/data/placebo_dates_lock.json

    # One cell, fewer histories (the JSON records the number actually run)
    python benchmarks/python/placebo_dates_lock.py --cells S1_core --n-histories 5 \\
        --output /tmp/lock.json
"""

import argparse
import json
import math
import os
import sys
import time
import warnings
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
from benchmarks.python.placebo_dates_size_check import (  # noqa: E402
    N_POST,
    N_PRE,
    N_UNITS,
    continue_history,
    long_frame,
    simulate_history,
)
from diff_diff import (  # noqa: E402
    CallawaySantAnna,
    DifferenceInDifferences,
    EfficientDiD,
    ImputationDiD,
    StackedDiD,
    SunAbraham,
    TwoStageDiD,
    TwoWayFixedEffects,
    diagnose_design,
)
from diff_diff.design import _fit_kwargs  # noqa: E402

N_PERIODS = 104
N_DECLARED = 20
ALPHA, POWER = 0.05, 0.80
DRAWS = 200
CONTINUATIONS = 200
HISTORIES = 100
MAX_LOST = 0.10
BOOTSTRAP = 2000
SELECTION_FLOOR = -0.03
BASE_SEED = 20261214

CORE = {
    "DifferenceInDifferences": lambda: DifferenceInDifferences(cluster="unit"),
    "CallawaySantAnna": lambda: CallawaySantAnna(),
    "ImputationDiD": lambda: ImputationDiD(),
    "SunAbraham": lambda: SunAbraham(),
}
FULL = {
    "DifferenceInDifferences": lambda: DifferenceInDifferences(cluster="unit"),
    "TwoWayFixedEffects": lambda: TwoWayFixedEffects(cluster="unit"),
    "CallawaySantAnna": lambda: CallawaySantAnna(),
    "SunAbraham": lambda: SunAbraham(),
    "ImputationDiD": lambda: ImputationDiD(),
    "TwoStageDiD": lambda: TwoStageDiD(),
    "StackedDiD": lambda: StackedDiD(kappa_pre=3, kappa_post=3),
    "EfficientDiD": lambda: EfficientDiD(),
}
# cell -> (scenario, menu). The order is part of the seeding (cell index).
CELLS = {
    "S1_core": ("S1", "core"),
    "S2_core": ("S2", "core"),
    "S4_core": ("S4", "core"),
    "S1_full": ("S1", "full"),
    "S4_full": ("S4", "full"),
}
MENUS = {"core": CORE, "full": FULL}
# Fields of a reported row that a lock rerun may change (the random-units
# check is redrawn).
RERUN_MAY_CHANGE = ("size_controlled", "mde")


def fit_continuation(name, menu, values, first_period, treated, adoption, effect):
    """(estimate, p-value) of one estimator on one window; ``None`` when the fit fails."""
    frame = long_frame(values, first_period)
    is_treated = frame["unit"].isin(treated).to_numpy()
    is_post = (frame["period"] >= adoption).to_numpy()
    frame.loc[is_treated & is_post, "y"] += effect
    frame["_treated"] = is_treated.astype(int)
    frame["_post"] = is_post.astype(int)
    frame["_first_treat"] = np.where(is_treated, adoption, 0)
    estimator = MENUS[menu][name]()
    keywords = _fit_kwargs(
        estimator, "y", "unit", "period", {}, "_treated", "_post", "_first_treat"
    )
    try:
        result = estimator.fit(frame, **keywords)
    except (ValueError, np.linalg.LinAlgError, KeyError, RuntimeError, ZeroDivisionError):
        return None
    att, p_value = float(result.att), float(result.p_value)
    if not (np.isfinite(att) and np.isfinite(p_value)):
        return None
    return att, p_value


def same_value(a, b):
    """Equality with NaN (or JSON null) equal to itself."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def rerun_consistent(lock, comparison_mde):
    """Whether a lock's rerun output is what a rerun on the same dates must give.

    The chosen candidate passed the comparison's size check, so its
    placebo-date check passed and it reported ``comparison_mde``. The rerun
    repeats the placebo dates, so its placebo-date check must pass again; only
    the random-units check may change. Every verdict must be recorded as a
    boolean, the lock's verdict must be the conjunction of its two checks and
    equal its rerun row's, and the MDE (on the lock and in its row) must be
    ``comparison_mde`` when the rerun passes and absent when it fails.
    """
    checks = lock.size_checks or {}
    dates = (checks.get("placebo_dates") or {}).get("passed")
    units = (checks.get("random_units") or {}).get("passed")
    verdict = lock.size_controlled
    if not lock.rerun_results:
        return False
    row = lock.rerun_results[0]
    row_verdict = row.get("size_controlled")
    if not all(isinstance(v, (bool, np.bool_)) for v in (dates, units, verdict, row_verdict)):
        return False
    if not dates or bool(verdict) != (bool(dates) and bool(units)):
        return False
    expected = comparison_mde if verdict else None
    return (
        bool(row_verdict) == bool(verdict) and lock.mde == expected and row.get("mde") == expected
    )


def one_history(task):
    """Everything recorded for one simulated history."""
    cell, index = task
    scenario, menu_name = CELLS[cell]
    menu = MENUS[menu_name]
    names = list(menu)
    sequence = np.random.SeedSequence([BASE_SEED, list(CELLS).index(cell), index])
    history_seed, diagnosis_seed, continuation_seed = sequence.spawn(3)
    rng = np.random.default_rng(history_seed)
    history, state = simulate_history(rng, scenario, N_PERIODS)
    treated = sorted(rng.choice(N_UNITS, N_DECLARED, replace=False).tolist())
    panel = long_frame(history, 1)
    adoption = N_PERIODS - N_POST + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diagnosis = diagnose_design(
            panel,
            outcome="y",
            unit="unit",
            time="period",
            estimators={name: factory() for name, factory in menu.items()},
            cohort_periods=[adoption],
            treated_units=treated,
            n_pre=N_PRE,
            power=POWER,
            n_simulations=DRAWS,
            seed=int(diagnosis_seed.generate_state(1)[0]),
            progress=False,
        )
    mde = {name: float(diagnosis.mde[name]) for name in names}
    reported = [
        name for name in names if diagnosis.size_controlled[name] and np.isfinite(mde[name])
    ]
    chosen = min(reported, key=lambda name: (mde[name], names.index(name)), default=None)
    record = dict(
        mde={name: (mde[name] if np.isfinite(mde[name]) else None) for name in names},
        size_controlled={name: bool(diagnosis.size_controlled[name]) for name in names},
        chosen=chosen,
        exact_tie=bool(
            chosen is not None and sum(mde[name] == mde[chosen] for name in reported) > 1
        ),
    )

    # Realized power of every estimator with a reported MDE, on the same
    # continuations.
    continuation_rng = np.random.default_rng(continuation_seed)
    baseline = history[-N_PRE:]
    first = N_PERIODS - N_PRE + 1
    launch = N_PERIODS + 1
    windows = [
        np.vstack([baseline, continue_history(continuation_rng, state)])
        for _ in range(CONTINUATIONS)
    ]
    realized = {}
    lost_share = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in reported:
            detected = {1: 0, -1: 0}
            kept = {1: 0, -1: 0}
            for values in windows:
                for sign in (1, -1):
                    fit = fit_continuation(
                        name, menu_name, values, first, treated, launch, sign * mde[name]
                    )
                    if fit is None:
                        continue
                    kept[sign] += 1
                    detected[sign] += bool(fit[1] < ALPHA and sign * fit[0] > 0)
            lost = max(1.0 - kept[sign] / CONTINUATIONS for sign in (1, -1))
            lost_share[name] = lost
            if lost <= MAX_LOST:
                realized[name] = min(detected[sign] / kept[sign] for sign in (1, -1))
    record.update(realized=realized, continuations_lost_share=lost_share)

    if chosen is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lock = diagnosis.lock(chosen, data=panel, progress=False)
        compared = [row for row in lock.comparison_results if row["label"] == chosen][0]
        rerun = lock.rerun_results[0] if lock.rerun_results else None
        differing = (
            sorted(
                key
                for key in compared
                if key not in RERUN_MAY_CHANGE and not same_value(compared[key], rerun.get(key))
            )
            if rerun is not None
            else ["no rerun"]
        )
        both_mde = lock.mde is not None and np.isfinite(mde[chosen])
        record.update(
            rerun_made=rerun is not None,
            rerun_reproduces_dates=not differing,
            rerun_differing_fields=differing,
            mde_reported_by_both=bool(both_mde),
            mde_repeated=bool(both_mde and lock.mde == mde[chosen]),
            mde_consistent=rerun_consistent(lock, mde[chosen]),
            units_verdict_comparison=bool(diagnosis._size_checks[chosen]["units"]),
            units_verdict_rerun=bool(lock.size_checks["random_units"]["passed"]),
            lock_mde=lock.mde,
        )
    return record


def selection_effect(records, names):
    """Pick-weighted mean over estimators of (power when chosen - power overall)."""
    terms, weights = [], []
    for name in names:
        overall = [r["realized"][name] for r in records if name in r["realized"]]
        picked = [
            r["realized"][name] for r in records if r["chosen"] == name and name in r["realized"]
        ]
        if not picked:
            continue
        terms.append(np.mean(picked) - np.mean(overall))
        weights.append(len(picked))
    if not weights:
        return float("nan")
    return float(np.average(terms, weights=weights))


def summarize(cell, records):
    names = list(MENUS[CELLS[cell][1]])
    picked = [r for r in records if r["chosen"] is not None]
    usable = [r for r in picked if r["chosen"] in r["realized"]]
    effect = selection_effect(records, names)
    rng = np.random.default_rng([BASE_SEED, list(CELLS).index(cell), 999])
    draws = []
    for _ in range(BOOTSTRAP):
        sample = [records[i] for i in rng.integers(0, len(records), len(records))]
        value = selection_effect(sample, names)
        if np.isfinite(value):
            draws.append(value)
    se = float(np.std(draws, ddof=1)) if len(draws) > 1 else float("nan")
    lower = effect - 1.96 * se
    # Pairs of estimators whose MDEs are within 1% of each other on every
    # history where both are reported (near-duplicates, as DiD and TWFE).
    near = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            both = [
                (r["mde"][a], r["mde"][b])
                for r in records
                if r["mde"][a] is not None and r["mde"][b] is not None
            ]
            if both and all(abs(x - y) <= 0.01 * max(abs(x), abs(y)) for x, y in both):
                near.append([a, b])
    flips = sum(r["units_verdict_comparison"] != r["units_verdict_rerun"] for r in picked)
    reproduced = sum(r["rerun_reproduces_dates"] for r in picked)
    mde_both = sum(r["mde_reported_by_both"] for r in picked)
    mde_repeated = sum(r["mde_repeated"] for r in picked)
    mde_consistent = sum(r["mde_consistent"] for r in picked)
    return dict(
        scenario=CELLS[cell][0],
        estimators=names,
        n_histories=len(records),
        n_no_pick=len(records) - len(picked),
        n_picks=len(picked),
        n_picks_lost=len(picked) - len(usable),
        n_exact_ties=sum(r["exact_tie"] for r in picked),
        near_duplicates=near,
        picks={name: sum(r["chosen"] == name for r in picked) for name in names},
        selection_effect=effect,
        selection_effect_se=se,
        selection_effect_lower=lower,
        chosen_realized_power=(
            float(np.mean([r["realized"][r["chosen"]] for r in usable])) if usable else None
        ),
        realized_power_overall={
            name: (
                float(np.mean(values))
                if (values := [r["realized"][name] for r in records if name in r["realized"]])
                else None
            )
            for name in names
        },
        n_reruns=sum(r["rerun_made"] for r in picked),
        n_rerun_reproduces_dates=reproduced,
        n_units_verdict_flips=flips,
        n_mde_reported_by_both=mde_both,
        n_mde_repeated=mde_repeated,
        n_mde_consistent=mde_consistent,
        selection_effect_check=bool(np.isfinite(lower) and lower >= SELECTION_FLOOR),
        rerun_reproduces_dates_check=reproduced == len(picked) and mde_consistent == len(picked),
    )


def main():
    from multiprocessing import Pool

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, help="Path of the summary JSON to write.")
    parser.add_argument("--n-histories", type=int, default=None, help="Override the count.")
    parser.add_argument("--cells", nargs="+", default=list(CELLS), choices=list(CELLS))
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()

    cells = {}
    with Pool(args.processes) as pool:
        for cell in args.cells:
            started = time.time()
            count = args.n_histories or HISTORIES
            records = pool.map(one_history, [(cell, m) for m in range(count)], chunksize=1)
            cells[cell] = summarize(cell, records)
            print(
                f"{cell}: {time.time() - started:.0f} s, selection effect "
                f"{cells[cell]['selection_effect']:+.4f} (SE {cells[cell]['selection_effect_se']:.4f})",
                flush=True,
            )
            lowers = [c["selection_effect_lower"] for c in cells.values()]
            payload = dict(
                meta=dict(
                    script="benchmarks/python/placebo_dates_lock.py",
                    diff_diff_version=diff_diff.__version__,
                    n_units=N_UNITS,
                    n_periods=N_PERIODS,
                    n_declared=N_DECLARED,
                    n_pre=N_PRE,
                    n_post=N_POST,
                    alpha=ALPHA,
                    power=POWER,
                    draws=DRAWS,
                    continuations=CONTINUATIONS,
                    bootstrap=BOOTSTRAP,
                    selection_floor=SELECTION_FLOOR,
                    seeding=(
                        "SeedSequence([20261214, cell index, m]).spawn(3): history, "
                        "diagnosis, continuations"
                    ),
                    configured_cells={c: list(v) for c, v in CELLS.items()},
                    complete=set(cells) == set(CELLS)
                    and all(c["n_histories"] == HISTORIES for c in cells.values()),
                    dates_selection_pp=(
                        max(1, math.ceil(100 * max(-low for low in lowers) - 1e-9))
                        if all(np.isfinite(lowers))
                        else None
                    ),
                ),
                cells=cells,
            )
            # Written after every cell so a stopped run keeps what finished.
            Path(args.output).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
