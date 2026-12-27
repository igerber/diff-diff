#!/usr/bin/env python3
"""Simulation study for declared treated units with several adoption periods.

``diagnose_design(treated_units={period: [units], ...})`` moves the whole
declared rollout through the history, with the gaps between the waves fixed,
and assigns random units to waves of the declared sizes. This study asks the
questions of the three one-period studies again for a rollout in two waves:

  size      Do the size checks and the minimum detectable effect hold up?
            (``placebo_dates_size_check.py``)
  choice    How much does choosing among estimators on the same placebo dates
            overstate the chosen one's power, and does the lock's rerun repeat
            the dates? (``placebo_dates_lock.py``)
  planning  Is planned pre-trend and sensitivity power, counted over the
            dates, realized? (``placebo_dates_event_study.py``)

Design. 50 units, 104 periods, ``n_pre = 12`` periods before the first wave
and 8 from it on (window 20, 85 placebo dates); the second wave adopts 4
periods after the first. The units of each wave are drawn at random per
history. The histories, the scenarios (S1, S2, S4), the summaries, the checks
and their thresholds are those of the three studies, whose docstrings define
them: this script calls their ``summarize`` functions with the window and the
cells below. ``K20`` is 10 + 10 units and ``K5`` is 3 + 2.

  size      The campaign is the process continued for 8 periods after the
            history. The MDE is injected as a constant effect from each
            wave's own adoption on. The ImputationDiD cell with 20 units is
            reported, not checked: its rejection rate lies near the limit of
            the random-units check, so it passes or fails by chance. So is
            the jackknife cell. The comparison of the larger direction with
            the average of the two is not repeated.
  choice    The estimators are CallawaySantAnna, SunAbraham, ImputationDiD
            and StackedDiD (DiD and TWFE take one adoption period).
  planning  CallawaySantAnna(base_period="universal"), S1 only. The planned
            violation is added at each unit's own relative time.

``StackedDiD`` uses ``kappa_pre=3, kappa_post=3``, which fits around both
waves. TwoStageDiD and EfficientDiD are not in the study, SunAbraham is in the
choice cells only, and planning for StackedDiD and in S2 is not covered.

The output JSON underwrites the Note on several adoption periods in
``docs/methodology/REGISTRY.md`` section ``DesignDiagnosis``, and
``tests/test_methodology_design.py`` reads it.

Usage:
    # Full run (about 2 hours with 10 processes)
    python benchmarks/python/placebo_dates_rollout.py \\
        --output benchmarks/data/placebo_dates_rollout.json
    python benchmarks/python/placebo_dates_rollout.py --parts choice \\
        --n-histories 5 --output /tmp/rollout.json
"""

import argparse
import json
import math
import os
import sys
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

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
from benchmarks.python import placebo_dates_event_study as event_study  # noqa: E402
from benchmarks.python import placebo_dates_lock as lock_study  # noqa: E402
from benchmarks.python import placebo_dates_size_check as size_study  # noqa: E402
from benchmarks.python.placebo_dates_size_check import (  # noqa: E402
    N_UNITS,
    long_frame,
    simulate_history,
)
from diff_diff import (  # noqa: E402
    CallawaySantAnna,
    HonestDiD,
    ImputationDiD,
    PreTrendsPower,
    StackedDiD,
    SunAbraham,
    diagnose_design,
)
from diff_diff.design import (  # noqa: E402
    _DATA_DEPENDENT_ERRORS,
    _PLACEBO_SIZE,
    _PRETEST_RECORD,
    _effective_dates,
    _size_bound,
)

N_PERIODS = 104
N_PRE, N_POST, GAP = 12, 8, 4
WINDOW = N_PRE + N_POST
FIRST_WAVE = N_PERIODS - N_POST + 1
ALPHA, POWER, MAX_LOST = 0.05, 0.80, 0.10
BASE_SEED = 20261226
WAVES = {20: (10, 10), 5: (3, 2)}

ESTIMATORS = {
    "CallawaySantAnna": lambda: CallawaySantAnna(),
    "CallawaySantAnnaUniversal": lambda: CallawaySantAnna(base_period="universal"),
    "CallawaySantAnnaJackknife": lambda: CallawaySantAnna(vcov_type="jackknife"),
    "SunAbraham": lambda: SunAbraham(),
    "ImputationDiD": lambda: ImputationDiD(),
    "StackedDiD": lambda: StackedDiD(kappa_pre=3, kappa_post=3),
}

SIZE_CELLS = {}
for _s in ("S1", "S2"):
    for _name in ("CallawaySantAnna", "StackedDiD"):
        SIZE_CELLS[f"{_s}_T104_K20_{_name}"] = size_study._cell(200)
    SIZE_CELLS[f"{_s}_T104_K20_ImputationDiD"] = size_study._cell(200, checked=False)
    for _name in ("CallawaySantAnna", "ImputationDiD"):
        SIZE_CELLS[f"{_s}_T104_K5_{_name}"] = size_study._cell(200)
SIZE_CELLS["S1_T104_K5_CallawaySantAnnaJackknife"] = size_study._cell(
    40, draws=200, continuations=25, checked=False
)
CHOICE_MENU = {
    name: ESTIMATORS[name]
    for name in ("CallawaySantAnna", "SunAbraham", "ImputationDiD", "StackedDiD")
}
CHOICE_CELLS = {"S1_rollout": ("S1", "rollout"), "S4_rollout": ("S4", "rollout")}
PLANNING_CELLS = {
    "S1_T104_K20_CallawaySantAnnaUniversal": event_study._cell(100, 100, event_study._ALL)
}


@contextmanager
def rollout_settings():
    """The three studies with this design's window and cells."""
    with patch.multiple(size_study, N_POST=N_POST, WINDOW=WINDOW, CELLS=SIZE_CELLS):
        with patch.multiple(lock_study, CELLS=CHOICE_CELLS, MENUS={"rollout": CHOICE_MENU}):
            with patch.multiple(event_study, WINDOW=WINDOW, CELLS=PLANNING_CELLS):
                yield


def draw_waves(rng, n_treated):
    """The declared units of each wave, drawn at random."""
    first, _second = WAVES[n_treated]
    units = rng.choice(N_UNITS, n_treated, replace=False).tolist()
    return sorted(units[:first]), sorted(units[first:])


def adoption_dates(waves, launch):
    """Unit -> adoption period when the first wave adopts at ``launch``."""
    return {unit: launch + GAP * k for k, units in enumerate(waves) for unit in units}


def diagnose(panel, waves, estimators, seed, n_simulations, **keywords):
    return diagnose_design(
        panel,
        outcome="y",
        unit="unit",
        time="period",
        estimators=estimators,
        cohort_periods=[FIRST_WAVE, FIRST_WAVE + GAP],
        treated_units={FIRST_WAVE + GAP * k: units for k, units in enumerate(waves)},
        n_pre=N_PRE,
        n_simulations=n_simulations,
        seed=int(seed.generate_state(1)[0]),
        progress=False,
        **keywords,
    )


def fit_rollout(estimator_name, values, first_period, waves, launch, effect=0.0, pre_shift=None):
    """Fit one estimator on one window of the rollout; ``None`` when the fit fails.

    ``effect`` is added from each unit's own adoption on; ``pre_shift`` maps a
    relative time to a shift of the treated units' outcomes there.
    """
    frame = long_frame(values, first_period)
    adoption = frame["unit"].map(adoption_dates(waves, launch)).to_numpy(dtype=float)
    relative = frame["period"].to_numpy() - adoption  # NaN for untreated units
    y = frame["y"].to_numpy(copy=True)
    y[relative >= 0] += effect
    for e, shift in (pre_shift or {}).items():
        y[relative == e] += shift
    frame["y"] = y
    frame["g"] = np.nan_to_num(adoption, nan=0.0).astype(int)
    try:
        return ESTIMATORS[estimator_name]().fit(
            frame, outcome="y", unit="unit", time="period", first_treat="g"
        )
    except _DATA_DEPENDENT_ERRORS:
        return None


def headline(result):
    """(estimate, SE, p-value, interval) of a fit; ``None`` when not finite."""
    if result is None:
        return None
    values = (result.att, result.se, result.p_value, result.conf_int[0], result.conf_int[1])
    return tuple(float(v) for v in values) if np.all(np.isfinite(values)) else None


def campaign_windows(rng, history, state, count):
    """The last ``N_PRE`` periods of the history plus each of its continuations."""
    baseline = history[-N_PRE:]
    return [np.vstack([baseline, size_study.continue_history(rng, state)]) for _ in range(count)]


def size_history(cell, index):
    """One history of a size cell (the record of ``placebo_dates_size_check``)."""
    scenario, _, n_treated, name = size_study.parse_cell(cell)
    config = SIZE_CELLS[cell]
    seeds = np.random.SeedSequence([BASE_SEED, 0, list(SIZE_CELLS).index(cell), index]).spawn(2)
    rng = np.random.default_rng(seeds[0])
    history, state = simulate_history(rng, scenario, N_PERIODS)
    waves = draw_waves(rng, n_treated)
    diagnosis = diagnose(
        long_frame(history, 1),
        waves,
        {name: ESTIMATORS[name]()},
        seeds[1],
        config["draws"],
        power=POWER,
    )
    null = diagnosis.power_results[name][0]
    checks = diagnosis._size_checks[name]
    n_scored, n_lost = int(null.n_simulations), int(null.n_simulation_failures)
    rate, mde = float(null.rejection_rate), float(diagnosis.mde[name])
    record = dict(
        rate=rate,
        n_scored=n_scored,
        n_lost=n_lost,
        lean=float(null.mean_estimate),
        units_rate=float(diagnosis._units_cells[name].rejection_rate),
        passes_dates=bool(checks["dates"]),
        passes_units=bool(checks["units"]),
        passes=bool(diagnosis.size_controlled[name]),
        passes_dates_counted_singly=bool(
            n_scored > 0
            and n_lost / (n_scored + n_lost) <= MAX_LOST
            and rate <= _size_bound(ALPHA, n_scored)
        ),
        mde=mde,
    )
    effects = [0.0, mde, -mde] if np.isfinite(mde) else [0.0]
    windows = campaign_windows(rng, history, state, config["continuations"])
    kept, lost = {}, {}
    for effect in effects:
        fits = [
            headline(
                fit_rollout(name, w, N_PERIODS - N_PRE + 1, waves, N_PERIODS + 1, effect=effect)
            )
            for w in windows
        ]
        kept[effect] = np.asarray([f for f in fits if f is not None])
        lost[effect] = 1.0 - len(kept[effect]) / len(windows)
    record["null_continuations_lost_share"] = lost[0.0]
    if lost[0.0] <= MAX_LOST:
        record["realized_fpr"] = float(np.mean(kept[0.0][:, 2] < ALPHA))
        if np.isfinite(mde) and max(lost.values()) <= MAX_LOST:
            for key, sign in (("power_positive", 1), ("power_negative", -1)):
                fits = kept[sign * mde]
                record[key] = float(np.mean((fits[:, 2] < ALPHA) & (sign * fits[:, 0] > 0)))
    return record


def choice_history(cell, index):
    """One history of a choice cell (the record of ``placebo_dates_lock``)."""
    scenario = CHOICE_CELLS[cell][0]
    names = list(CHOICE_MENU)
    seeds = np.random.SeedSequence([BASE_SEED, 1, list(CHOICE_CELLS).index(cell), index]).spawn(3)
    rng = np.random.default_rng(seeds[0])
    history, state = simulate_history(rng, scenario, N_PERIODS)
    waves = draw_waves(rng, 20)
    panel = long_frame(history, 1)
    diagnosis = diagnose(
        panel,
        waves,
        {name: factory() for name, factory in CHOICE_MENU.items()},
        seeds[1],
        lock_study.DRAWS,
        power=POWER,
    )
    mde = {name: float(diagnosis.mde[name]) for name in names}
    reported = [n for n in names if diagnosis.size_controlled[n] and np.isfinite(mde[n])]
    chosen = min(reported, key=lambda name: (mde[name], names.index(name)), default=None)
    record = dict(
        mde={name: (mde[name] if np.isfinite(mde[name]) else None) for name in names},
        size_controlled={name: bool(diagnosis.size_controlled[name]) for name in names},
        chosen=chosen,
        exact_tie=chosen is not None and sum(mde[n] == mde[chosen] for n in reported) > 1,
    )
    windows = campaign_windows(
        np.random.default_rng(seeds[2]), history, state, lock_study.CONTINUATIONS
    )
    realized, lost_share = {}, {}
    for name in reported:
        shares, losses = [], []
        for sign in (1, -1):
            fits = [
                headline(
                    fit_rollout(
                        name,
                        w,
                        N_PERIODS - N_PRE + 1,
                        waves,
                        N_PERIODS + 1,
                        effect=sign * mde[name],
                    )
                )
                for w in windows
            ]
            detected = [f[2] < ALPHA and sign * f[0] > 0 for f in fits if f is not None]
            losses.append(1.0 - len(detected) / len(windows))
            shares.append(float(np.mean(detected)) if detected else float("nan"))
        lost_share[name] = max(losses)
        if max(losses) <= MAX_LOST:
            realized[name] = min(shares)
    record.update(realized=realized, continuations_lost_share=lost_share)
    if chosen is None:
        return record
    lock = diagnosis.lock(chosen, data=panel, progress=False)
    compared = [row for row in lock.comparison_results if row["label"] == chosen][0]
    rerun = lock.rerun_results[0] if lock.rerun_results else {}
    differing = [
        key
        for key in compared
        if key not in lock_study.RERUN_MAY_CHANGE
        and not lock_study.same_value(compared[key], rerun.get(key, "absent"))
    ]
    record.update(
        rerun_made=bool(rerun),
        rerun_reproduces_dates=not differing,
        mde_reported_by_both=lock.mde is not None,
        mde_repeated=lock.mde == mde[chosen],
        mde_consistent=lock_study.rerun_consistent(lock, mde[chosen]),
        units_verdict_comparison=bool(diagnosis._size_checks[chosen]["units"]),
        units_verdict_rerun=bool(lock.size_checks["random_units"]["passed"]),
    )
    return record


def rejects_pretest(result, labels):
    """(pre-period coefficients, whether any interval excludes 0), or ``None``."""
    if result is None:
        return None
    try:
        rows = event_study._pre_rows(result.aggregate("event_study"), labels)
    except _DATA_DEPENDENT_ERRORS:
        return None
    return None if rows is None else (rows[0], bool(np.any((rows[1] > 0) | (rows[2] < 0))))


def robust_rejection(result, row, sign):
    """Whether the robust interval excludes 0 (``sign`` 0) or lies on the effect's side."""
    if result is None:
        return None
    try:
        fitted = HonestDiD(method=row["method"]).fit(result.aggregate("event_study"), M=row["M"])
    except _DATA_DEPENDENT_ERRORS:
        return None
    lower, upper = float(fitted.ci_lb), float(fitted.ci_ub)
    if not (np.isfinite(lower) and np.isfinite(upper)):
        return None
    return bool({0: lower > 0 or upper < 0, 1: lower > 0, -1: upper < 0}[sign])


def plan(surface, record):
    """Planned pre-trend and sensitivity power of one surface, into ``record``."""
    labels = [int(v) for v in getattr(surface, _PRETEST_RECORD)["labels"]]
    planner = PreTrendsPower(violation_type="linear")
    planned = planner.fit(surface)
    weights = np.asarray(planned.violation_weights, dtype=float)
    record["mdv"] = float(planned.mdv)
    record["power_no_violation"] = float(planned.power_at(0.0))
    if np.isfinite(planned.mdv):
        record["planned_plus"], record["planned_minus"] = event_study._directional_power_above(
            *planned.planned_intervals, planned.mdv
        )
    record["formula_mdv"], error = event_study._formula_mdv(planner, surface, weights)
    if error is not None:
        record["formula_error"] = error
    rows = []
    for method, m in event_study.SENSITIVITY_ROWS:
        try:
            table = HonestDiD(method=method).power_by_M(
                surface, M_grid=[m], power=POWER, progress=False
            )
        except _DATA_DEPENDENT_ERRORS as exc:
            rows.append(event_study._failed_row(method, m, exc))
            continue
        row = table.iloc[0]
        rows.append(
            dict(
                method=method,
                M=m,
                rate=float(row["placebo_rejection_rate"]),
                n_scored=int(row["n_simulations"]),
                n_lost=int(row["n_simulation_failures"]),
                size_controlled=bool(row["size_controlled"]),
                mde=float(row["mde"]),
            )
        )
    record["sensitivity"] = rows
    return labels, weights


def planning_history(cell, index):
    """One history of the planning cell (the record of ``placebo_dates_event_study``)."""
    scenario, _, n_treated, name = event_study.parse_cell(cell)
    n_continuations = PLANNING_CELLS[cell]["continuations"]
    seeds = np.random.SeedSequence([BASE_SEED, 2, list(PLANNING_CELLS).index(cell), index]).spawn(3)
    rng = np.random.default_rng(seeds[0])
    history, state = simulate_history(rng, scenario, N_PERIODS)
    waves = draw_waves(rng, n_treated)
    diagnosis = diagnose(
        long_frame(history, 1), waves, {name: ESTIMATORS[name]()}, seeds[1], 100, event_study=True
    )
    surface = diagnosis.event_study_results.get(name)
    record = dict(
        size_controlled=bool(diagnosis.size_controlled[name]), has_surface=surface is not None
    )
    if surface is None:
        return record
    checks = diagnosis._event_study_checks[name]
    size = dict(getattr(surface, _PLACEBO_SIZE))
    record.update(
        n_dates=int(checks["n_draws"]),
        n_excluded=int(checks["n_excluded"]),
        n_effective=float(checks["n_effective"]),
        lean=float(checks["lean"]),
        pretest_rate=float(checks["pretest_rejection_rate"]),
        passes_units=bool(size["units"]),
        passes_dates=bool(size["dates"]),
        withheld=not (size["units"] and size["dates"]),
        withheld_cause=size["cause"],
    )
    # Withheld histories are planned too, for the reports that need all of them.
    setattr(surface, _PLACEBO_SIZE, {**size, "units": True, "dates": True})
    try:
        labels, weights = plan(surface, record)
    except _DATA_DEPENDENT_ERRORS as exc:
        record["planning_error"] = f"{type(exc).__name__}: {exc}"
        return record
    finally:
        setattr(surface, _PLACEBO_SIZE, size)

    first = N_PERIODS + 1
    launch = first + N_PRE
    shifts = {}
    for prefix, mdv in (("realized", record["mdv"]), ("formula_realized", record["formula_mdv"])):
        if mdv is not None and np.isfinite(mdv) and mdv > 0:
            for suffix, sign in (("plus", 1.0), ("minus", -1.0)):
                shifts[f"{prefix}_{suffix}"] = {
                    e: sign * mdv * w for e, w in zip(labels, weights) if e < -1
                }
    continuation_rng = np.random.default_rng(seeds[2])
    coefficients, null_rejects = [], []
    shifted = {key: [] for key in shifts}
    robust = [dict(null=[], plus=[], minus=[]) for _ in record["sensitivity"]]
    for _ in range(n_continuations):
        values = event_study.continue_window(continuation_rng, state, WINDOW)
        fitted = fit_rollout(name, values, first, waves, launch)
        pre = rejects_pretest(fitted, labels)
        null_rejects.append(None if pre is None else pre[1])
        if pre is not None:
            coefficients.append(pre[0])
        for key, shift in shifts.items():
            run = fit_rollout(name, values, first, waves, launch, pre_shift=shift)
            pre = rejects_pretest(run, labels)
            shifted[key].append(None if pre is None else pre[1])
        for row, outcomes in zip(record["sensitivity"], robust):
            if "error" in row:
                continue
            outcomes["null"].append(robust_rejection(fitted, row, 0))
            if row["size_controlled"] and np.isfinite(row["mde"]):
                for key, sign in (("plus", 1), ("minus", -1)):
                    run = fit_rollout(name, values, first, waves, launch, effect=sign * row["mde"])
                    outcomes[key].append(robust_rejection(run, row, sign))
    if len(coefficients) >= max(10, (1.0 - MAX_LOST) * n_continuations):
        truth = np.vstack(coefficients)
        at = {int(t): i for i, t in enumerate(np.asarray(surface.event_time).tolist())}
        ratios = np.asarray(surface.se, dtype=float)[[at[e] for e in labels]] / truth.std(
            axis=0, ddof=1
        )
        record["sd_ratio"] = float(np.median(ratios))
        at = {int(t): i for i, t in enumerate(np.asarray(surface.vcov_index).tolist())}
        rows = [at[e] for e in labels]
        block = np.asarray(surface.vcov, dtype=float)[np.ix_(rows, rows)]
        sd = np.sqrt(np.diag(block))
        record["max_corr_difference"] = float(
            np.max(np.abs(block / np.outer(sd, sd) - np.corrcoef(truth, rowvar=False)))
        )
    record["realized_no_violation"] = event_study._rate(null_rejects, n_continuations)
    for key, outcomes in shifted.items():
        record[key] = event_study._rate(outcomes, n_continuations)
    event_study._zero_mdv_rates(record)
    for row, outcomes in zip(record["sensitivity"], robust):
        if "error" in row:
            continue
        row["realized_null"] = event_study._rate(outcomes["null"], n_continuations)
        if outcomes["plus"]:
            row["realized_plus"] = event_study._rate(outcomes["plus"], n_continuations)
            row["realized_minus"] = event_study._rate(outcomes["minus"], n_continuations)
        row["bound"] = (
            _size_bound(ALPHA, _effective_dates(row["n_scored"], WINDOW))
            if row["n_scored"] > 0
            else None
        )
    return record


# part -> (history function, cells)
PARTS = {
    "size": (size_history, SIZE_CELLS),
    "choice": (choice_history, CHOICE_CELLS),
    "planning": (planning_history, PLANNING_CELLS),
}


def configured_histories(part, cell):
    return lock_study.HISTORIES if part == "choice" else PARTS[part][1][cell]["histories"]


def one_history(task):
    part, cell, index = task
    with rollout_settings(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PARTS[part][0](cell, index)


def summarize(part, cell, records):
    """The cell's summary and checks, by the study that defines them."""
    with rollout_settings():
        if part == "size":
            out = size_study.summarize(cell, records, SIZE_CELLS[cell])
            del out["larger_direction_against_average"]
            return out
        if part == "choice":
            return lock_study.summarize(cell, records)
        return event_study.summarize(cell, records, PLANNING_CELLS[cell])


def verdicts(results):
    """Whether each check passed in every cell it applies to."""
    size, choice = list(results["size"].values()), list(results["choice"].values())
    planning = list(results["planning"].values())
    over = [c["over_rejection_check"] for c in size if c["checked"]]
    out = dict(
        effective_count=all(c["effective_count_check"]["holds"] for c in size if c["checked"]),
        mde=all(c["mde_check"]["holds"] for c in size if c["mde_check"]["applies"]),
        over_rejection=all(c["holds"] is not False for c in over)
        and any(c["over_rejects"] for c in over),
        sound_design=all(
            c["sound_design_check"]["holds"] for c in size if c["sound_design_check"]["applies"]
        )
        and any(c["sound_design_check"]["applies"] for c in size),
        selection_effect=all(c["selection_effect_check"] for c in choice),
        rerun_reproduces_dates=all(c["rerun_reproduces_dates_check"] for c in choice),
    )
    for name in ("covariance", "pretrend_power", "sensitivity_power", "effective_count"):
        out[f"planning_{name}"] = all(c[f"{name}_check"]["holds"] for c in planning)
    return {name: bool(value) for name, value in out.items()}


def selection_pp(cells):
    """Largest overstatement the choice cells allow, in whole points (as in the lock study)."""
    lowers = [c["selection_effect_lower"] for c in cells.values()]
    if not lowers or not np.all(np.isfinite(lowers)):
        return None
    return max(1, math.ceil(100 * max(-low for low in lowers) - 1e-9))


def main():
    from multiprocessing import Pool

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, help="Path of the summary JSON to write.")
    parser.add_argument("--n-histories", type=int, default=None, help="Override every count.")
    parser.add_argument("--parts", nargs="+", default=list(PARTS), choices=list(PARTS))
    parser.add_argument("--processes", type=int, default=10)
    args = parser.parse_args()

    results = {part: {} for part in PARTS}
    started = time.time()
    with Pool(args.processes) as pool:
        # Every cell is queued at once, so no worker idles at the end of a cell.
        pending = {}
        for part in args.parts:
            for cell in PARTS[part][1]:
                count = args.n_histories or configured_histories(part, cell)
                tasks = [(part, cell, index) for index in range(count)]
                pending[part, cell] = pool.map_async(one_history, tasks, chunksize=1)
        for part in args.parts:
            for cell in PARTS[part][1]:
                results[part][cell] = summarize(part, cell, pending[part, cell].get())
                print(f"{part} {cell}: done at {time.time() - started:.0f} s", flush=True)
                complete = all(
                    cell_ in results[part_]
                    and results[part_][cell_]["n_histories"] == configured_histories(part_, cell_)
                    for part_ in PARTS
                    for cell_ in PARTS[part_][1]
                )
                payload = dict(
                    meta=dict(
                        script="benchmarks/python/placebo_dates_rollout.py",
                        diff_diff_version=diff_diff.__version__,
                        n_units=N_UNITS,
                        n_periods=N_PERIODS,
                        n_pre=N_PRE,
                        n_post=N_POST,
                        gap=GAP,
                        waves={str(k): list(v) for k, v in WAVES.items()},
                        alpha=ALPHA,
                        power=POWER,
                        seeding=(
                            f"SeedSequence([{BASE_SEED}, part index, cell index, m]): "
                            "history, diagnosis and, for choice and planning, continuations"
                        ),
                        complete=complete,
                        dates_selection_pp=selection_pp(results["choice"]),
                    ),
                    checks=verdicts(results) if complete else None,
                    **results,
                )
                # Written after every cell so a stopped run keeps what finished.
                Path(args.output).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
