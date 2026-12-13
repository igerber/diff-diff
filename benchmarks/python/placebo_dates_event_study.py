#!/usr/bin/env python3
"""Simulation study for the placebo event study of declared treated units.

``diagnose_design(treated_units=..., event_study=True)`` records, for a
declared set of treated units, the event study of the no-effect fit at every
placebo date. ``PreTrendsPower`` counts planned pre-trend power over those
dates (each date's own reported intervals, weaker direction) and
``HonestDiD.power_by_M`` scores the robust interval of each date. Questions:

  Covariance: does the spread of the pre-period coefficients across the
     placebo dates match their true spread for this declared set?
  Pre-trend power: is the counted minimum detectable violation (MDV)
     detected at the target power when the campaign is really run, in both
     directions? And at Roth's formula MDV on the same histories?
  Sensitivity power: does each ``power_by_M`` row that passes its size rule
     hold that rule's bound, and is its MDE detected at the target power?
  Effective count: does the effective count (dates over the window) bound
     the variance of the new indicators?
  Withholding (reported): how often is planned power withheld when a size
     check fails, and how does the realized no-violation rejection compare
     with the planned one among the histories that are not withheld?

Design. 50 units, ``K`` declared at random per history (the first ``K`` in
S5), ``n_pre = 8`` and ``n_post = 4`` periods per fit (window 12). The
history is simulated by ``placebo_dates_size_check.simulate_history``
(scenarios S1, S2, S4 and S5 of that study). The truth for a history is the
process run again on fresh windows: same units and unit parameters (effects,
``sd_i``, slopes), new time effects, and noise started from a fresh
stationary draw. ``CallawaySantAnna(base_period="universal")`` (reference
period -1) and ``StackedDiD(kappa_pre=8, kappa_post=3)``.

Per history: ``diagnose_design(..., event_study=True, n_simulations=100)``,
``PreTrendsPower(violation_type="linear").fit`` (the counted MDV at 80%, or
the reason it is withheld), the centred formula's MDV on the same covariance
(Roth 2022; compared, not checked), and ``HonestDiD.power_by_M`` with
``relative_magnitude`` at ``M`` 0.5 and 1 and ``smoothness`` at ``M`` 0. On
each continuation window the estimator is fitted with no effect, with the
linear violation ``s * MDV * w_e`` added to the declared units' outcomes at
relative times ``e < -1`` (``s = +-1``; under the universal base each
coefficient moves by exactly that), with the same violation at the formula's
MDV, and with each row's ``mde`` injected as
a treatment effect with each sign. A continuation fit that fails, or whose
needed quantities are not finite, is lost; a history's rate for a run is used
only when at most 10% of that run is lost.

Checks (the PR requires the first four to pass; at least 10 qualifying
histories for the covariance, pre-trend power and effective-count checks, else
the cell fails that check):

  Covariance check (cells marked ``covariance``): per history ``r`` = median
          over the tested pre-periods of (placebo-date SD / that history's
          true SD). Median ``r`` in [0.90, 1.10], at least 90% of histories
          within [0.75, 1.33].
  Pre-trend power check (S1 and S2 with 20 declared, and S4): the smaller of
          the two per-sign cell means of the realized NIS rejection rate at
          the counted MDV is not below 0.75 by more than 1.96 Monte Carlo
          errors; the cell mean of each history's realized power in its own
          weaker sign is not below 0.70 by more than 1.96 Monte Carlo errors;
          at least half the histories have a reported MDV with realized
          power. The realized power at the formula's MDV is reported beside
          it on the same histories.
  Sensitivity power check (S1 and S2 with 20 declared), per row (method x M)
          over the histories where the row passes its size rule: the mean
          realized no-effect rejection of the robust interval is not above
          the mean of those histories' bounds by more than 1.96 Monte Carlo
          errors; the smaller of the per-sign mean realized powers at the
          row's MDE (the interval entirely on the effect's side) is not below
          0.75 by more than 1.96 Monte Carlo errors. Fewer than 10 such
          histories: "too few to judge". At least half the histories have a
          size-passing relative_magnitude row with realized power.
  Effective-count check (S1 and S2 with 20 declared), over the histories that
          lose no date (at least 10): for the counted pre-test rate and each
          power_by_M row's rate, ``var / (p (1 - p) / n_effective)`` is not
          above 1 by more than 1.96 bootstrap standard errors (2,000
          resamples). A mean rate of 0 or 1 is exempt.
  Withholding report (every cell; reported, not checked): the share of
          histories withheld and the causes, and, among histories not
          withheld, the planned against the realized no-violation rejection.

The output JSON underwrites the Registry Notes on declared treated units
(``DesignDiagnosis``, ``PreTrendsPower``, ``HonestDiD``), and
``tests/test_methodology_design.py`` reads it.

Usage:
    python benchmarks/python/placebo_dates_event_study.py \\
        --output benchmarks/data/placebo_dates_event_study.json
    python benchmarks/python/placebo_dates_event_study.py \\
        --cells S1_T104_K20_CallawaySantAnna --n-histories 4 --output /tmp/es.json
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    N_UNITS,
    SCENARIOS,
    _ar1,
    long_frame,
    simulate_history,
)
from diff_diff import (  # noqa: E402
    CallawaySantAnna,
    HonestDiD,
    PreTrendsPower,
    StackedDiD,
    diagnose_design,
)
from diff_diff.design import (  # noqa: E402
    _DATA_DEPENDENT_ERRORS,
    _PLACEBO_SIZE,
    _PRETEST_RECORD,
    _effective_dates,
    _size_bound,
)
from diff_diff.pretrends import _counted_breakpoints  # noqa: E402

N_PRE, N_POST = 8, 4
WINDOW = N_PRE + N_POST
ALPHA, POWER = 0.05, 0.80
MAX_LOST = 0.10
MIN_HISTORIES = 10
BASE_SEED = 20261213
RHO_FACTOR = 0.7

ESTIMATORS = {
    "CallawaySantAnna": lambda: CallawaySantAnna(base_period="universal"),
    "StackedDiD": lambda: StackedDiD(kappa_pre=8, kappa_post=3),
}
SENSITIVITY_ROWS = [("relative_magnitude", 0.5), ("relative_magnitude", 1.0), ("smoothness", 0.0)]


COVARIANCE = "covariance"
PRETREND_POWER = "pretrend_power"
SENSITIVITY_POWER = "sensitivity_power"
EFFECTIVE_COUNT = "effective_count"


def _cell(histories, continuations, checks=()):
    return dict(histories=histories, continuations=continuations, checks=list(checks))


_ALL = (COVARIANCE, PRETREND_POWER, SENSITIVITY_POWER, EFFECTIVE_COUNT)


# cell -> configuration. The order is part of the seeding (cell index).
CELLS = {
    "S1_T104_K20_CallawaySantAnna": _cell(100, 200, _ALL),
    "S2_T104_K20_CallawaySantAnna": _cell(100, 200, _ALL),
    "S1_T104_K5_CallawaySantAnna": _cell(100, 200, (COVARIANCE,)),
    "S2_T104_K5_CallawaySantAnna": _cell(100, 200, (COVARIANCE,)),
    "S4_T104_K20_CallawaySantAnna": _cell(100, 200, (COVARIANCE, PRETREND_POWER)),
    "S1_T35_K20_CallawaySantAnna": _cell(100, 200, (COVARIANCE,)),
    "S5_T104_K5_CallawaySantAnna": _cell(100, 200),
    "S1_T104_K20_StackedDiD": _cell(50, 100),
}


def parse_cell(cell):
    scenario, length, declared, estimator_name = cell.split("_")
    return scenario, int(length[1:]), int(declared[1:]), estimator_name


def continue_window(rng, state, n_periods):
    """A fresh window of ``n_periods`` for the same units, shape (n_periods, N_UNITS).

    The units keep their parameters (effects, ``sd_i``, factor loadings,
    slopes, with the period index continuing after the history for trends);
    the time effects are new and the AR(1) noise and factors start from a
    fresh stationary draw, independent of the history's last state.
    """
    cfg = state["cfg"]
    noise = _ar1(rng, (N_UNITS,), n_periods, cfg["rho"], start=None)
    y = (
        state["unit_effect"][None, :]
        + rng.normal(size=n_periods)[:, None]
        + state["sd"][None, :] * noise
    )
    if cfg["factors"]:
        factors = _ar1(rng, (2,), n_periods, RHO_FACTOR, start=None)
        y = y + factors @ state["loadings"]
    if cfg["trends"]:
        periods = state["n_periods"] + np.arange(1, n_periods + 1)
        y = y + periods[:, None] * state["slope"][None, :]
    return y


def fit_event_study(
    estimator_key, values, first_period, treated, adoption, effect=0.0, pre_shift=None
):
    """Fit one estimator on a window and aggregate its event study.

    ``effect`` is added to the declared units' outcomes from ``adoption`` on;
    ``pre_shift`` maps a relative time ``e`` to a shift added to their
    outcome at period ``adoption + e``. Returns ``(container, result)`` or
    ``None`` when the fit or the aggregation fails.
    """
    frame = long_frame(values, first_period)
    is_treated = frame["unit"].isin(treated).to_numpy()
    relative = (frame["period"] - adoption).to_numpy()
    if effect:
        frame.loc[is_treated & (relative >= 0), "y"] += effect
    if pre_shift:
        for e, shift in pre_shift.items():
            frame.loc[is_treated & (relative == e), "y"] += shift
    frame["g"] = np.where(is_treated, adoption, 0)
    estimator = ESTIMATORS[estimator_key]()
    try:
        result = estimator.fit(frame, outcome="y", unit="unit", time="period", first_treat="g")
        container = result.aggregate("event_study")
    except _DATA_DEPENDENT_ERRORS:
        return None
    return container, result


def _pre_rows(container, labels):
    """Coefficients and pointwise intervals of ``labels``; None if any is not finite."""
    index = {int(t): i for i, t in enumerate(np.asarray(container.event_time).tolist())}
    if any(label not in index for label in labels):
        return None
    rows = [index[label] for label in labels]
    att = np.asarray(container.att, dtype=float)[rows]
    lower = np.asarray(container.conf_int_lower, dtype=float)[rows]
    upper = np.asarray(container.conf_int_upper, dtype=float)[rows]
    if not (np.all(np.isfinite(att)) and np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        return None
    return att, lower, upper


def _directional_power_above(lo, hi, empty, mdv):
    """Counted power just above the MDV in each direction (plus, minus)."""
    points = _counted_breakpoints(lo, hi, empty)
    larger = points[points > mdv]
    right = float(larger[0]) if larger.size else np.inf
    plus = float(np.mean(empty | (right <= lo) | (mdv >= hi)))
    minus = float(np.mean(empty | (right <= -hi) | (mdv >= -lo)))
    return plus, minus


def _rate(values: List[Optional[bool]], n_total: int) -> Optional[float]:
    kept = [v for v in values if v is not None]
    if n_total == 0 or 1.0 - len(kept) / n_total > MAX_LOST:
        return None
    return float(np.mean(kept))


def one_history(task):
    """Everything recorded for one simulated history."""
    cell, index = task
    scenario, n_periods, n_treated, estimator_key = parse_cell(cell)
    config = CELLS[cell]
    cell_index = list(CELLS).index(cell)
    sequence = np.random.SeedSequence([BASE_SEED, cell_index, index])
    history_seed, diagnosis_seed, continuation_seed = sequence.spawn(3)
    rng = np.random.default_rng(history_seed)
    if SCENARIOS[scenario].get("declared_sd") is not None:
        treated = list(range(n_treated))
        history, state = simulate_history(rng, scenario, n_periods, declared=treated)
    else:
        history, state = simulate_history(rng, scenario, n_periods)
        treated = sorted(rng.choice(N_UNITS, n_treated, replace=False).tolist())
    panel = long_frame(history, 1)
    adoption = n_periods - N_POST + 1
    record: Dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diagnosis = diagnose_design(
            panel,
            outcome="y",
            unit="unit",
            time="period",
            estimators={estimator_key: ESTIMATORS[estimator_key]()},
            cohort_periods=[adoption],
            treated_units=treated,
            n_pre=N_PRE,
            n_simulations=100,
            seed=int(diagnosis_seed.generate_state(1)[0]),
            progress=False,
            event_study=True,
        )
        surface = diagnosis.event_study_results.get(estimator_key)
        record["size_controlled"] = bool(diagnosis.size_controlled[estimator_key])
        record["has_surface"] = surface is not None
        if surface is None:
            return record
        checks = diagnosis._event_study_checks[estimator_key]
        size = getattr(surface, _PLACEBO_SIZE)
        record.update(
            n_dates=int(checks["n_draws"]),
            n_excluded=int(checks["n_excluded"]),
            n_effective=float(checks["n_effective"]),
            lean=float(checks["lean"]),
            pretest_rate=float(checks["pretest_rejection_rate"]),
            passes_units=bool(size["units"]),
            passes_dates=bool(size["dates"]),
        )
        record["withheld"] = not (size["units"] and size["dates"])
        record["withheld_cause"] = size["cause"]
        labels = [int(v) for v in getattr(surface, _PRETEST_RECORD)["labels"]]
        index = {int(t): i for i, t in enumerate(np.asarray(surface.event_time).tolist())}
        surface_sd = np.asarray(surface.se, dtype=float)[[index[e] for e in labels]]

        # Planned pre-trend power. Withheld histories are planned too (with
        # the size record set to passing on a copy of the attribute), so that
        # the effective-count check and the withholding report see every
        # history; the power checks use the histories that are not withheld.
        original_size = dict(size)
        setattr(surface, _PLACEBO_SIZE, {**size, "units": True, "dates": True})
        try:
            planner = PreTrendsPower(violation_type="linear")
            planned = planner.fit(surface)
            assert planned.planned_intervals is not None
            lo, hi, empty = planned.planned_intervals
            weights = np.asarray(planned.violation_weights, dtype=float)
            record["mdv"] = float(planned.mdv)
            record["power_no_violation"] = float(planned.power_at(0.0))
            if np.isfinite(planned.mdv):
                plus, minus = _directional_power_above(lo, hi, empty, planned.mdv)
                record["planned_plus"], record["planned_minus"] = plus, minus
            record["formula_mdv"], formula_error = _formula_mdv(planner, surface, weights)
            if formula_error is not None:
                record["formula_error"] = formula_error
            rows = []
            for method, m in SENSITIVITY_ROWS:
                # A row that raises is recorded as such; the others still count.
                try:
                    table = HonestDiD(method=method).power_by_M(  # type: ignore[arg-type]
                        surface, M_grid=[m], power=POWER, progress=False
                    )
                except _DATA_DEPENDENT_ERRORS as exc:
                    rows.append(_failed_row(method, m, exc))
                    continue
                row = table.iloc[0].to_dict()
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
        except _DATA_DEPENDENT_ERRORS as exc:
            record["planning_error"] = f"{type(exc).__name__}: {exc}"
            return record
        finally:
            setattr(surface, _PLACEBO_SIZE, original_size)

        # The campaign run on fresh windows.
        crng = np.random.default_rng(continuation_seed)
        first = n_periods + 1
        launch = first + N_PRE
        shift_runs = {}
        for source, mdv in (("counted", record["mdv"]), ("formula", record["formula_mdv"])):
            if mdv is not None and np.isfinite(mdv) and mdv > 0:
                for sign in (1.0, -1.0):
                    shift_runs[(source, sign)] = {
                        e: sign * mdv * w for e, w in zip(labels, weights) if e < -1
                    }
        n_cont = int(config["continuations"])
        coefs = []
        null_rejects: List[Optional[bool]] = []
        shifted: Dict[Any, List[Optional[bool]]] = {key: [] for key in shift_runs}
        honest = [dict(null=[], plus=[], minus=[]) for _ in rows]
        for _ in range(n_cont):
            values = continue_window(crng, state, WINDOW)
            fitted = fit_event_study(estimator_key, values, first, treated, launch)
            pre = None if fitted is None else _pre_rows(fitted[0], labels)
            if pre is None:
                null_rejects.append(None)
            else:
                coefs.append(pre[0])
                null_rejects.append(bool(np.any((pre[1] > 0) | (pre[2] < 0))))
            for key, shift in shift_runs.items():
                run = fit_event_study(
                    estimator_key, values, first, treated, launch, pre_shift=shift
                )
                pre_s = None if run is None else _pre_rows(run[0], labels)
                shifted[key].append(
                    None if pre_s is None else bool(np.any((pre_s[1] > 0) | (pre_s[2] < 0)))
                )
            for j, row in enumerate(rows):
                if "error" in row:
                    continue
                for key, effect in (("null", 0.0), ("plus", row["mde"]), ("minus", -row["mde"])):
                    if key != "null" and not (row["size_controlled"] and np.isfinite(row["mde"])):
                        continue
                    run = (
                        fitted
                        if key == "null"
                        else fit_event_study(estimator_key, values, first, treated, launch, effect)
                    )
                    outcome: Optional[bool] = None
                    if run is not None:
                        try:
                            honest_did = HonestDiD(method=row["method"])  # type: ignore[arg-type]
                            interval = honest_did.fit(run[0], M=row["M"])
                            a, b = float(interval.ci_lb), float(interval.ci_ub)
                            if np.isfinite(a) and np.isfinite(b):
                                if key == "null":
                                    outcome = bool(a > 0 or b < 0)
                                elif key == "plus":
                                    outcome = bool(a > 0)
                                else:
                                    outcome = bool(b < 0)
                        except _DATA_DEPENDENT_ERRORS:
                            outcome = None
                    honest[j][key].append(outcome)
    if len(coefs) >= max(10, (1.0 - MAX_LOST) * n_cont):
        truth_sd = np.std(np.vstack(coefs), axis=0, ddof=1)
        ratios = surface_sd / truth_sd
        record["sd_ratio"] = float(np.median(ratios))
        record["sd_ratio_by_period"] = {str(e): float(r) for e, r in zip(labels, ratios)}
        truth_corr = np.corrcoef(np.vstack(coefs), rowvar=False)
        surface_vcov = np.asarray(surface.vcov, dtype=float)
        vindex = {int(t): i for i, t in enumerate(np.asarray(surface.vcov_index).tolist())}
        sub = surface_vcov[np.ix_([vindex[e] for e in labels], [vindex[e] for e in labels])]
        d = np.sqrt(np.diag(sub))
        record["max_corr_difference"] = float(np.max(np.abs(sub / np.outer(d, d) - truth_corr)))
    record["realized_no_violation"] = _rate(null_rejects, n_cont)
    for source, prefix in (("counted", "realized"), ("formula", "formula_realized")):
        for sign, suffix in ((1.0, "plus"), (-1.0, "minus")):
            if (source, sign) in shift_runs:
                record[f"{prefix}_{suffix}"] = _rate(shifted[(source, sign)], n_cont)
    _zero_mdv_rates(record)
    for j, row in enumerate(rows):
        if "error" in row:
            continue
        row["realized_null"] = _rate(honest[j]["null"], n_cont)
        if honest[j]["plus"]:
            row["realized_plus"] = _rate(honest[j]["plus"], n_cont)
            row["realized_minus"] = _rate(honest[j]["minus"], n_cont)
        row["bound"] = (
            _size_bound(ALPHA, _effective_dates(row["n_scored"], WINDOW))
            if row["n_scored"] > 0
            else None
        )
    return record


def _mean(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if values.size == 0:
        return dict(mean=None, mc_error=None, n=0)
    error = float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else None
    return dict(mean=float(values.mean()), mc_error=error, n=int(values.size))


def _not_below(stat, floor):
    """Whether a mean is not below ``floor`` by more than 1.96 Monte Carlo errors."""
    if stat["n"] < MIN_HISTORIES or stat["mc_error"] is None:
        return False
    return bool(stat["mean"] >= floor - 1.96 * stat["mc_error"])


def _variance_ratio(rates, n_effective, seed):
    rates = np.asarray(rates, dtype=float)
    p = float(rates.mean())
    out: Dict[str, Any] = dict(n=int(rates.size), mean_rate=p, n_effective=n_effective)
    if p <= 0.0 or p >= 1.0:
        out.update(exempt=True, holds=True)
        return out

    def ratio(values):
        q = values.mean()
        return values.var(ddof=1) / (q * (1 - q) / n_effective) if 0 < q < 1 else np.nan

    boot_rng = np.random.default_rng(seed)
    boot = np.array(
        [ratio(rates[boot_rng.integers(0, rates.size, rates.size)]) for _ in range(2000)]
    )
    value = float(ratio(rates))
    error = float(np.nanstd(boot, ddof=1))
    out.update(
        exempt=False,
        ratio=value,
        bootstrap_se=error,
        holds=bool(np.isfinite(value) and value <= 1.0 + 1.96 * error),
    )
    return out


def _formula_comparison(records):
    """Realized power at Roth's formula MDV on the same histories (reported)."""
    keys = ("formula_realized_plus", "formula_realized_minus", "realized_plus", "realized_minus")
    both = [r for r in records if all(r.get(key) is not None for key in keys)]
    return dict(
        formula_n_with_realized_power=len(both),
        formula_realized_plus=_mean([r["formula_realized_plus"] for r in both]),
        formula_realized_minus=_mean([r["formula_realized_minus"] for r in both]),
        formula_realized_weaker=_mean(
            [min(r["formula_realized_plus"], r["formula_realized_minus"]) for r in both]
        ),
        counted_realized_weaker=_mean([min(r["realized_plus"], r["realized_minus"]) for r in both]),
    )


def summarize(cell, records, config):
    scenario, n_periods, n_treated, estimator_key = parse_cell(cell)
    checks = config["checks"]
    n = len(records)
    with_surface = [r for r in records if r.get("has_surface")]
    planned = [r for r in with_surface if "mdv" in r]
    out: Dict[str, Any] = dict(
        n_histories=n,
        n_declared=n_treated,
        n_periods=n_periods,
        n_continuations=config["continuations"],
        checks=checks,
        histories_with_surface=len(with_surface),
        histories_planned=len(planned),
        planning_errors=_planning_errors(records),
        n_dates=_mean([r["n_dates"] for r in with_surface]),
        n_effective=_mean([r["n_effective"] for r in with_surface]),
        lean=_mean([r["lean"] for r in with_surface]),
        withheld_share=_mean([float(r["withheld"]) for r in with_surface]),
        withheld_by_units_check=_mean([float(not r["passes_units"]) for r in with_surface]),
        withheld_by_dates_check=_mean([float(not r["passes_dates"]) for r in with_surface]),
    )

    # Covariance check.
    ratios = [r["sd_ratio"] for r in with_surface if "sd_ratio" in r]
    covariance: Dict[str, Any] = dict(applies=COVARIANCE in checks, n=len(ratios), holds=None)
    if ratios:
        arr = np.asarray(ratios)
        covariance.update(
            median=float(np.median(arr)),
            share_within=float(np.mean((arr >= 0.75) & (arr <= 1.33))),
            min=float(arr.min()),
            max=float(arr.max()),
            median_max_corr_difference=float(
                np.median([r["max_corr_difference"] for r in with_surface if "sd_ratio" in r])
            ),
        )
    if covariance["applies"]:
        covariance["holds"] = bool(
            len(ratios) >= MIN_HISTORIES
            and 0.90 <= covariance["median"] <= 1.10
            and covariance["share_within"] >= 0.90
        )
    out["covariance_check"] = covariance

    # Pre-trend power check: counted MDV, both signs, histories not withheld.
    usable = [r for r in planned if not r["withheld"] and np.isfinite(r["mdv"])]
    realized = [
        r
        for r in usable
        if r.get("realized_plus") is not None and r.get("realized_minus") is not None
    ]
    plus = _mean([r["realized_plus"] for r in realized])
    minus = _mean([r["realized_minus"] for r in realized])
    weaker = _mean(
        [
            r["realized_plus"] if r["planned_plus"] <= r["planned_minus"] else r["realized_minus"]
            for r in realized
        ]
    )
    pretrend: Dict[str, Any] = dict(
        applies=PRETREND_POWER in checks,
        n_not_withheld=len([r for r in planned if not r["withheld"]]),
        n_reported_mdv=len(usable),
        n_with_realized_power=len(realized),
        mdv=_mean([r["mdv"] for r in usable]),
        formula_mdv=_mean([r.get("formula_mdv") for r in usable]),
        realized_plus=plus,
        realized_minus=minus,
        realized_in_own_weaker_sign=weaker,
        holds=None,
        **_formula_comparison(realized),
    )
    if pretrend["applies"]:
        smaller = min((plus, minus), key=lambda s: s["mean"] if s["mean"] is not None else -1)
        pretrend["holds"] = bool(
            len(realized) >= n / 2 and _not_below(smaller, 0.75) and _not_below(weaker, 0.70)
        )
    out["pretrend_power_check"] = pretrend
    # Reported: the same comparison on the histories whose planning is withheld.
    out["withheld_formula_comparison"] = _formula_comparison(
        [r for r in planned if r["withheld"] and np.isfinite(r["mdv"])]
    )

    # Withholding report: withholding and calibration of the planned rate.
    kept = [r for r in planned if not r["withheld"] and r.get("realized_no_violation") is not None]
    out["withholding_report"] = dict(
        n_withheld=len([r for r in with_surface if r["withheld"]]),
        causes=sorted({str(r["withheld_cause"])[:80] for r in with_surface if r["withheld"]}),
        realized_no_violation_not_withheld=_mean([r["realized_no_violation"] for r in kept]),
        planned_no_violation_not_withheld=_mean([r["power_no_violation"] for r in kept]),
        realized_no_violation_withheld=_mean(
            [
                r["realized_no_violation"]
                for r in planned
                if r["withheld"] and r.get("realized_no_violation") is not None
            ]
        ),
    )

    # Sensitivity power check: power_by_M rows.
    sensitivity: Dict[str, Any] = dict(applies=SENSITIVITY_POWER in checks, rows={}, holds=None)
    powered_ids: Dict[str, set] = {}
    for j, (method, m) in enumerate(SENSITIVITY_ROWS):
        indexed = [
            (i, r["sensitivity"][j])
            for i, r in enumerate(planned)
            if not r["withheld"] and "sensitivity" in r and r["sensitivity"][j]["size_controlled"]
        ]
        rows = [row for _, row in indexed]
        sized = [row for row in rows if row.get("realized_null") is not None]
        powered_ids[f"{method}_M{m:g}"] = {
            i
            for i, row in indexed
            if row.get("realized_plus") is not None and row.get("realized_minus") is not None
        }
        powered = [
            row
            for row in rows
            if row.get("realized_plus") is not None and row.get("realized_minus") is not None
        ]
        size = _mean([row["realized_null"] for row in sized])
        bound = _mean([row["bound"] for row in sized])
        p_plus = _mean([row["realized_plus"] for row in powered])
        p_minus = _mean([row["realized_minus"] for row in powered])
        entry: Dict[str, Any] = dict(
            n_size_passing=len(rows),
            realized_null=size,
            mean_bound=bound,
            realized_plus=p_plus,
            realized_minus=p_minus,
            mde=_mean([row["mde"] for row in rows]),
            planned_rate=_mean([row["rate"] for row in rows]),
            null_above_1_5_alpha=bool(size["mean"] is not None and size["mean"] > 1.5 * ALPHA),
        )
        excess = _null_excess(sized)
        entry["null_excess"] = excess
        entry["verdict"] = _sensitivity_row_verdict(excess, p_plus, p_minus)
        entry["n_powered"] = len(powered)
        sensitivity["rows"][f"{method}_M{m:g}"] = entry
    if sensitivity["applies"]:
        holds, coverage = _sensitivity_cell(sensitivity["rows"], powered_ids, n)
        sensitivity["coverage"] = coverage
        sensitivity["holds"] = holds
    out["sensitivity_power_check"] = sensitivity

    # Effective-count check: per indicator, histories losing none of its dates.
    effective: Dict[str, Any] = dict(applies=EFFECTIVE_COUNT in checks, indicators={}, holds=None)
    seed_base = [BASE_SEED, 99, list(CELLS).index(cell)]
    complete_counts = []
    for k, (name, rates, n_eff) in enumerate(_effective_count_samples(with_surface)):
        complete_counts.append(len(rates))
        if len(rates) >= 2:
            effective["indicators"][name] = _variance_ratio(
                rates, n_eff, np.random.SeedSequence(seed_base + [k])
            )
    if effective["applies"]:
        effective["holds"] = bool(
            min(complete_counts) >= MIN_HISTORIES
            and len(effective["indicators"]) == len(complete_counts)
            and all(v["holds"] for v in effective["indicators"].values())
        )
    out["effective_count_check"] = effective
    return out


def _null_excess(sized):
    """Mean and Monte Carlo error of each history's null rate minus its bound.

    Paired per history: histories scoring different numbers of dates have
    different bounds, and the uncertainty of the excess includes theirs.
    """
    return _mean([row["realized_null"] - row["bound"] for row in sized])


def _sensitivity_row_verdict(excess, p_plus, p_minus) -> str:
    """Verdict of one ``power_by_M`` row: size, then power in its weaker sign.

    Size holds when the mean excess of the null rejection rate over each
    history's own bound is not above 0 by more than 1.96 Monte Carlo errors.
    "too few to judge" when fewer than ``MIN_HISTORIES`` histories measured
    the row's size, or (size holding) its power in both signs; such a row
    neither passes nor fails the cell.
    """
    if excess["n"] < MIN_HISTORIES:
        return "too few to judge"
    if excess["mean"] > 1.96 * (excess["mc_error"] or 0.0):
        return "fails"
    if min(p_plus["n"], p_minus["n"]) < MIN_HISTORIES:
        return "too few to judge"
    smaller = min((p_plus, p_minus), key=lambda s: s["mean"])
    return "holds" if _not_below(smaller, 0.75) else "fails"


def _sensitivity_cell(rows, powered_ids, n_histories):
    """Whether the sensitivity power check holds for a cell, and its coverage.

    Coverage is the number of distinct histories with realized power in both
    signs on at least one ``relative_magnitude`` row whose verdict is
    "holds" (an inconclusive row supplies none). The check holds when no row
    fails and coverage is at least half the histories and at least
    ``MIN_HISTORIES``.
    """
    covered: set = set()
    for name, entry in rows.items():
        if name.startswith("relative_magnitude") and entry["verdict"] == "holds":
            covered |= powered_ids[name]
    coverage = len(covered)
    no_failure = not any(entry["verdict"] == "fails" for entry in rows.values())
    enough = coverage >= max(n_histories / 2, MIN_HISTORIES)
    return bool(no_failure and enough), coverage


def _zero_mdv_rates(record):
    """Realized power at an MDV of 0 is the no-violation rejection rate.

    No shifted run is needed (the shift is 0), so both signs reuse the
    no-violation continuations and the history keeps its realized power.
    """
    for mdv_key, prefix in (("mdv", "realized"), ("formula_mdv", "formula_realized")):
        if record.get(mdv_key) == 0.0:
            record[f"{prefix}_plus"] = record["realized_no_violation"]
            record[f"{prefix}_minus"] = record["realized_no_violation"]


def _formula_mdv(planner, surface, weights):
    """Roth's formula MDV on the surface's covariance (comparison only).

    Returns ``(value, None)``, or ``(None, message)`` when it raises: the
    counted planning and the sensitivity rows of the history still count.
    """
    try:
        _, _, vcov, _, _, _ = planner._extract_pre_period_params(surface, None)
        return float(planner._compute_mdv(weights, vcov)), None
    except _DATA_DEPENDENT_ERRORS as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _planning_errors(records):
    """Every planning exception of a cell: a whole history's, or one row's."""
    errors = []
    for i, r in enumerate(records):
        if "planning_error" in r:
            errors.append(dict(history=i, error=r["planning_error"]))
        if "formula_error" in r:
            errors.append(dict(history=i, formula=True, error=r["formula_error"]))
        for row in r.get("sensitivity", []):
            if "error" in row:
                errors.append(dict(history=i, method=row["method"], M=row["M"], error=row["error"]))
    return errors


def _failed_row(method, m, exc):
    """Record of a ``power_by_M`` row that raised: excluded from every check."""
    return dict(
        method=method,
        M=m,
        error=f"{type(exc).__name__}: {exc}",
        rate=None,
        n_scored=0,
        n_lost=None,
        size_controlled=False,
        mde=float("nan"),
    )


def _effective_count_samples(histories):
    """Per indicator: (name, rates, effective count) over complete histories.

    A history is complete for an indicator when none of its placebo dates was
    lost for it: no date excluded from the event study for the pre-test rate
    (whether or not its planning succeeded), and in addition none lost by
    that ``power_by_M`` row for a sensitivity rate, so every rate is computed
    over the same number of dates.
    """
    complete = [r for r in histories if r["n_excluded"] == 0]
    samples = []
    n_eff = complete[0]["n_effective"] if complete else float("nan")
    assert all(r["n_effective"] == n_eff for r in complete)
    samples.append(("pretest", [r["pretest_rate"] for r in complete], n_eff))
    base = [r for r in complete if "sensitivity" in r]
    for j, (method, m) in enumerate(SENSITIVITY_ROWS):
        rows = [
            r["sensitivity"][j]
            for r in base
            if "error" not in r["sensitivity"][j] and r["sensitivity"][j]["n_lost"] == 0
        ]
        counts = {row["n_scored"] for row in rows}
        assert len(counts) <= 1, counts
        row_eff = _effective_dates(counts.pop(), WINDOW) if rows else float("nan")
        samples.append((f"{method}_M{m:g}", [row["rate"] for row in rows], row_eff))
    return samples


def main():
    from multiprocessing import Pool

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, help="Path of the summary JSON to write.")
    parser.add_argument(
        "--n-histories", type=int, default=None, help="Override every cell's count."
    )
    parser.add_argument("--cells", nargs="+", default=list(CELLS), choices=list(CELLS))
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()

    cells = {}
    with Pool(args.processes) as pool:
        for cell in args.cells:
            started = time.time()
            count = args.n_histories or CELLS[cell]["histories"]
            records = pool.map(one_history, [(cell, m) for m in range(count)], chunksize=1)
            cells[cell] = summarize(cell, records, CELLS[cell])
            print(f"{cell}: {time.time() - started:.0f} s", flush=True)
            payload = dict(
                meta=dict(
                    script="benchmarks/python/placebo_dates_event_study.py",
                    diff_diff_version=diff_diff.__version__,
                    n_units=N_UNITS,
                    n_pre=N_PRE,
                    n_post=N_POST,
                    alpha=ALPHA,
                    power=POWER,
                    seeding=(
                        f"SeedSequence([{BASE_SEED}, cell index, m]).spawn(3): history, "
                        "diagnosis, continuations"
                    ),
                    configured_cells=dict(CELLS),
                    complete=set(cells) == set(CELLS)
                    and all(cells[c]["n_histories"] == CELLS[c]["histories"] for c in CELLS),
                ),
                cells=cells,
            )
            # Written after every cell so a stopped run keeps what finished.
            Path(args.output).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
