#!/usr/bin/env python3
"""Simulation study for ``diagnose_design(treated_units=...)`` (declared units).

For a declared set of treated units the diagnosis moves a placebo adoption
date through the history (the placebo-date check) and also assigns the same
number of units at random (the random-units check); ``size_controlled`` and
the minimum detectable effect need both. Questions:

  A  Does the effective count behind the placebo-date check (dates over the
     window length) bound the variance of its rejection rate, also when the
     outcomes are strongly persistent?
  B  Is the reported minimum detectable effect (the larger of the two
     directions) detected at the target power when the campaign is really
     run after the history?
  C  When the estimator's standard errors are too small for the number of
     treated units, does the verdict withhold?
  D  When they are not, does the verdict pass?
  E  How does the larger direction compare with the average of the two
     directions (Doudchenko, Gilinson, Taylor and Wernerfelt 2019)?

Design. 50 units, ``K`` of them declared at random per history, ``n_pre =
12``, ``n_post = 4``. Outcome ``y_it = a_i + c_t + sd_i * e_it [+ lambda_i'
f_t] [+ slope_i * t]`` with ``a_i, c_t ~ N(0, 1)`` and ``e`` a stationary
Gaussian AR(1) of unit variance.

  S1  rho = 0.3, sd_i = 1
  S2  rho = 0.8, sd_i = 1                 (stresses the independence assumption)
  S3  rho = 0.3, sd_i = exp(N(0, 0.4^2)), two AR(0.7) factors, loadings N(1, 0.5^2)
  S4  rho = 0.3, sd_i = exp(N(0, 0.4^2)), unit trends with slope N(0, 0.07^2)
  S5  rho = 0.3, sd_i = 2.5 for the declared units and 1 for the others
      (a declared set that differs from the units the random-units check draws)

In S1 and S2 the units are exchangeable, so every set has the same true
rejection rate (which need not be ``alpha``: few treated units over-reject).

A cell is ``<scenario>_T<periods>_K<declared>_<estimator key>``; ``CELLS``
gives each its histories, random-units draws and continuations, and whether it
is checked (otherwise only reported). Per history: ``diagnose_design(treated_units=..., power=0.8,
n_simulations=<draws>, seed=<from the history's seed sequence>)``; then the
process is continued for ``n_post`` periods and the same estimator is fitted
on the last ``n_pre`` periods plus each continuation, with no effect and, when
an MDE is reported, with it really injected with each sign. Continuation fits
that fail are excluded and counted. The realized false-positive rate of a
history uses its no-effect continuation fits alone (kept when at most 10% of
them are lost); its realized power also needs at most 10% lost in each
injected run.

Checks (the PR that adds the mode requires all four to pass):

  Effective-count check  Every checked cell, over the histories that lose no placebo date:
          with ``v`` the sample variance of the placebo-date rejection rate,
          ``p`` its mean and ``n_effective`` the dates over the window length,
          ``v / (p (1 - p) / n_effective)`` must not exceed 1 by more than
          1.96 bootstrap standard errors (2,000 resamples of histories).
  MDE check  Checked cells with 20 declared: at least half the histories report an
          MDE, at least half have realized power for it, and the smaller of
          the two per-direction mean realized powers must not fall below 0.75
          by more than 1.96 of its Monte Carlo standard errors.
  Over-rejection check  Checked cells with 5 declared whose mean realized false-positive rate
          exceeds ``1.5 * alpha``: the share of histories with
          ``size_controlled`` true must not exceed 0.10 by more than 1.96
          Monte Carlo standard errors. The check fails if fewer than half the
          histories of such a cell have a realized false-positive rate, or if
          no checked 5-declared cell exceeds ``1.5 * alpha``.
  Sound-design check  Checked cells with 20 declared whose estimator is near nominal there
          (mean random-units rate at most ``alpha + 0.01``): the share of
          histories with ``size_controlled`` true must not fall below 0.80 by
          more than 1.96 Monte Carlo standard errors. An estimator whose rate
          is further above ``alpha`` is borderline for a rule that fails
          anything above ``1.5 * alpha`` (``alpha`` plus 1.96 Monte Carlo
          standard errors where that is higher): it passes or fails by
          chance, and its cell is reported, not checked.

The S3, S4 and S5 cells and the jackknife cell are reported only. S5 records a
limit of the two checks: the random-units check draws typical sets, so a
declared set that is more variable than the rest, analysed with standard
errors that are not robust to that, can pass both.

The output JSON underwrites the evidence tables of the *Declared treated
units* Notes in ``docs/methodology/REGISTRY.md`` section ``DesignDiagnosis``,
and ``tests/test_methodology_design.py`` reads it.

Usage:
    # Full run (about 40 minutes on 8 cores)
    python benchmarks/python/placebo_dates_size_check.py \\
        --output benchmarks/data/placebo_dates_size_check.json

    # One cell, fewer histories (the JSON records the number actually run)
    python benchmarks/python/placebo_dates_size_check.py \\
        --cells S1_T52_K5_DifferenceInDifferences --n-histories 20 --output /tmp/s1.json
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[_var] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import diff_diff  # noqa: E402
from diff_diff import CallawaySantAnna, DifferenceInDifferences, diagnose_design  # noqa: E402
from diff_diff.design import _size_bound  # noqa: E402

N_UNITS = 50
N_PRE, N_POST = 12, 4
WINDOW = N_PRE + N_POST
ALPHA, POWER = 0.05, 0.80
MAX_LOST = 0.10
# The sound-design check counts an estimator as near nominal when its mean random-units
# rejection rate is within this distance above alpha.
NEAR_NOMINAL = 0.01
BASE_SEED = 20261127

SCENARIOS = {
    "S1": dict(rho=0.3, hetero=False, factors=False, trends=False),
    "S2": dict(rho=0.8, hetero=False, factors=False, trends=False),
    "S3": dict(rho=0.3, hetero=True, factors=True, trends=False),
    "S4": dict(rho=0.3, hetero=True, factors=False, trends=True),
    "S5": dict(rho=0.3, hetero=False, factors=False, trends=False, declared_sd=2.5),
}
RHO_FACTOR = 0.7
ESTIMATORS = {
    "DifferenceInDifferences": lambda: DifferenceInDifferences(cluster="unit"),
    "CallawaySantAnna": lambda: CallawaySantAnna(),
    "CallawaySantAnnaJackknife": lambda: CallawaySantAnna(vcov_type="jackknife"),
    # The estimator's default standard errors (not clustered on the unit).
    "DifferenceInDifferencesDefault": lambda: DifferenceInDifferences(),
}


def _cell(histories, draws=500, continuations=100, checked=True):
    return dict(histories=histories, draws=draws, continuations=continuations, checked=checked)


# cell -> its configuration. The order is part of the seeding (cell index).
CELLS = {}
for _s in ("S1", "S2"):
    for _t in (52, 104):
        for _k in (5, 20):
            CELLS[f"{_s}_T{_t}_K{_k}_DifferenceInDifferences"] = _cell(200)
for _s in ("S3", "S4"):
    for _t in (52, 104):
        CELLS[f"{_s}_T{_t}_K20_DifferenceInDifferences"] = _cell(200, checked=False)
for _s in ("S1", "S2"):
    for _k in (5, 20):
        CELLS[f"{_s}_T104_K{_k}_CallawaySantAnna"] = _cell(100)
CELLS["S1_T104_K5_CallawaySantAnnaJackknife"] = _cell(
    40, draws=200, continuations=25, checked=False
)
# Appended last, so that the seeds of the cells above do not depend on it.
CELLS["S5_T104_K5_DifferenceInDifferencesDefault"] = _cell(200, checked=False)


def parse_cell(cell):
    scenario, length, declared, estimator_name = cell.split("_")
    return scenario, int(length[1:]), int(declared[1:]), estimator_name


def _ar1(rng, shape_units, n_periods, rho, start=None):
    """Stationary unit-variance AR(1) paths, optionally continued from ``start``."""
    out = np.empty((n_periods,) + shape_units)
    scale = np.sqrt(1.0 - rho**2)
    previous = rng.normal(size=shape_units) if start is None else start
    for t in range(n_periods):
        if start is None and t == 0:
            out[t] = previous
        else:
            out[t] = rho * previous + scale * rng.normal(size=shape_units)
        previous = out[t]
    return out


def simulate_history(rng, scenario, n_periods, declared=None):
    """The untreated history and what is needed to continue it."""
    cfg = SCENARIOS[scenario]
    sd = np.exp(rng.normal(0.0, 0.4, N_UNITS)) if cfg["hetero"] else np.ones(N_UNITS)
    if cfg.get("declared_sd") is not None:
        sd[declared] = cfg["declared_sd"]
    unit_effect = rng.normal(size=N_UNITS)
    noise = _ar1(rng, (N_UNITS,), n_periods, cfg["rho"])
    y = unit_effect[None, :] + rng.normal(size=n_periods)[:, None] + sd[None, :] * noise
    state = dict(cfg=cfg, sd=sd, unit_effect=unit_effect, noise_last=noise[-1], n_periods=n_periods)
    if cfg["factors"]:
        loadings = rng.normal(1.0, 0.5, (2, N_UNITS))
        factors = _ar1(rng, (2,), n_periods, RHO_FACTOR)
        y = y + factors @ loadings
        state.update(loadings=loadings, factor_last=factors[-1])
    if cfg["trends"]:
        slope = rng.normal(0.0, 0.07, N_UNITS)
        y = y + np.arange(1, n_periods + 1)[:, None] * slope[None, :]
        state.update(slope=slope)
    return y, state


def continue_history(rng, state):
    """One continuation of ``N_POST`` periods, shape (N_POST, N_UNITS)."""
    cfg = state["cfg"]
    noise = _ar1(rng, (N_UNITS,), N_POST, cfg["rho"], start=state["noise_last"])
    y = (
        state["unit_effect"][None, :]
        + rng.normal(size=N_POST)[:, None]
        + state["sd"][None, :] * noise
    )
    if cfg["factors"]:
        factors = _ar1(rng, (2,), N_POST, RHO_FACTOR, start=state["factor_last"])
        y = y + factors @ state["loadings"]
    if cfg["trends"]:
        periods = state["n_periods"] + np.arange(1, N_POST + 1)
        y = y + periods[:, None] * state["slope"][None, :]
    return y


def long_frame(values, first_period):
    """A (periods x units) array as a long frame with columns unit, period, y."""
    n_periods, n_units = values.shape
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n_units), n_periods),
            "period": np.tile(np.arange(first_period, first_period + n_periods), n_units),
            "y": values.T.ravel(),
        }
    )


def fit_window(estimator_name, values, first_period, treated, adoption, effect=0.0):
    """Fit one estimator on a window; ``None`` when the fit fails."""
    frame = long_frame(values, first_period)
    is_treated = frame["unit"].isin(treated).to_numpy()
    is_post = (frame["period"] >= adoption).to_numpy()
    if effect:
        frame.loc[is_treated & is_post, "y"] += effect
    estimator = ESTIMATORS[estimator_name]()
    try:
        if estimator_name.startswith("DifferenceInDifferences"):
            frame["d"] = is_treated.astype(int)
            frame["post"] = is_post.astype(int)
            result = estimator.fit(frame, outcome="y", treatment="d", post="post", unit="unit")
        else:
            frame["g"] = np.where(is_treated, adoption, 0)
            result = estimator.fit(frame, outcome="y", unit="unit", time="period", first_treat="g")
    except (ValueError, np.linalg.LinAlgError, KeyError, RuntimeError, ZeroDivisionError):
        return None
    values_ = (result.att, result.se, result.p_value, result.conf_int[0], result.conf_int[1])
    if not np.all(np.isfinite(values_)):
        return None
    return tuple(float(v) for v in values_)


def one_history(task):
    """Everything recorded for one simulated history."""
    cell, index = task
    scenario, n_periods, n_treated, estimator_name = parse_cell(cell)
    config = CELLS[cell]
    cell_index = list(CELLS).index(cell)
    sequence = np.random.SeedSequence([BASE_SEED, cell_index, index])
    history_seed, diagnosis_seed = sequence.spawn(2)
    rng = np.random.default_rng(history_seed)
    if SCENARIOS[scenario].get("declared_sd") is not None:
        # The units are exchangeable but for the declared ones' variance, so
        # the first units are declared and nothing is drawn for the choice.
        treated = list(range(n_treated))
        history, state = simulate_history(rng, scenario, n_periods, declared=treated)
    else:
        history, state = simulate_history(rng, scenario, n_periods)
        treated = sorted(rng.choice(N_UNITS, n_treated, replace=False).tolist())
    panel = long_frame(history, 1)
    adoption = n_periods - N_POST + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diagnosis = diagnose_design(
            panel,
            outcome="y",
            unit="unit",
            time="period",
            estimators={estimator_name: ESTIMATORS[estimator_name]()},
            cohort_periods=[adoption],
            treated_units=treated,
            n_pre=N_PRE,
            power=POWER,
            n_simulations=config["draws"],
            seed=int(diagnosis_seed.generate_state(1)[0]),
            progress=False,
        )
        null = diagnosis.power_results[estimator_name][0]
        units = diagnosis._units_cells[estimator_name]
        checks = diagnosis._size_checks[estimator_name]
        n_scored = int(null.n_simulations)
        n_lost = int(null.n_simulation_failures)
        rate = float(null.rejection_rate)
        mde = float(diagnosis.mde[estimator_name])
        record = dict(
            rate=rate,
            n_scored=n_scored,
            n_lost=n_lost,
            lean=float(null.mean_estimate),
            units_rate=float(units.rejection_rate),
            passes_dates=bool(checks["dates"]),
            passes_units=bool(checks["units"]),
            passes=bool(diagnosis.size_controlled[estimator_name]),
            # The rule of random assignment: every placebo date its own draw.
            passes_dates_counted_singly=bool(
                n_scored > 0
                and n_lost / (n_scored + n_lost) <= MAX_LOST
                and rate <= _size_bound(ALPHA, n_scored)
            ),
            mde=mde,
        )

        # The two one-sided values behind the MDE, from a hand loop over the dates.
        if np.isfinite(mde):
            lower, upper = [], []
            for date in range(N_PRE + 1, adoption + 1):
                window = history[date - 1 - N_PRE : date - 1 + N_POST]
                fit = fit_window(estimator_name, window, date - N_PRE, treated, date)
                if fit is not None:
                    lower.append(fit[3])
                    upper.append(fit[4])
            if lower:
                k = max(int(np.ceil(POWER * len(lower) - 1e-9)), 1)
                record.update(
                    mde_positive=float(np.sort(-np.asarray(lower))[k - 1]),
                    mde_negative=float(np.sort(np.asarray(upper))[k - 1]),
                )

        # The campaign itself, run after the history.
        baseline = history[-N_PRE:]
        first = n_periods - N_PRE + 1
        launch = n_periods + 1
        effects = [0.0] if not np.isfinite(mde) else [0.0, mde, -mde]
        fits = {effect: [] for effect in effects}
        for _ in range(config["continuations"]):
            values = np.vstack([baseline, continue_history(rng, state)])
            for effect in effects:
                fits[effect].append(
                    fit_window(estimator_name, values, first, treated, launch, effect)
                )
    kept = {effect: [f for f in rows if f is not None] for effect, rows in fits.items()}
    lost = {effect: 1.0 - len(rows) / config["continuations"] for effect, rows in kept.items()}
    record["null_continuations_lost_share"] = lost[0.0]
    if lost[0.0] <= MAX_LOST:
        null_fits = np.asarray(kept[0.0])
        record["realized_fpr"] = float(np.mean(null_fits[:, 2] < ALPHA))
        if np.isfinite(mde) and lost[mde] <= MAX_LOST and lost[-mde] <= MAX_LOST:
            up = np.asarray(kept[mde])
            down = np.asarray(kept[-mde])
            record["power_positive"] = float(np.mean((up[:, 2] < ALPHA) & (up[:, 0] > 0)))
            record["power_negative"] = float(np.mean((down[:, 2] < ALPHA) & (down[:, 0] < 0)))
            if "mde_positive" in record:
                # The average of the two directions, scored on the no-effect
                # continuation fits by the shift of their intervals.
                average = 0.5 * (record["mde_positive"] + record["mde_negative"])
                record["power_positive_at_average"] = float(np.mean(null_fits[:, 3] + average > 0))
                record["power_negative_at_average"] = float(np.mean(null_fits[:, 4] - average < 0))
    return record


def _mean(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return dict(mean=None, mc_error=None, n=0)
    error = float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else None
    return dict(mean=float(values.mean()), mc_error=error, n=int(values.size))


def _share(flags):
    flags = np.asarray(flags, dtype=bool)
    if flags.size == 0:
        return dict(share=None, mc_error=None, n=0)
    share = float(flags.mean())
    return dict(
        share=share, mc_error=float(np.sqrt(share * (1 - share) / flags.size)), n=int(flags.size)
    )


def summarize(cell, records, config):
    scenario, _n_periods, n_treated, _estimator = parse_cell(cell)
    n = len(records)
    checked = bool(config["checked"])
    out: Dict[str, Any] = dict(
        n_histories=n,
        n_declared=n_treated,
        n_draws=config["draws"],
        n_continuations=config["continuations"],
        checked=checked,
    )
    rates = np.array([r["rate"] for r in records])
    out["placebo_date_rate"] = _mean(rates[np.isfinite(rates)])
    units_rates = np.array([r["units_rate"] for r in records])
    out["random_units_rate"] = _mean(units_rates[np.isfinite(units_rates)])
    scored = [r for r in records if "realized_fpr" in r]
    out["histories_with_realized_rate"] = len(scored)
    out["realized_false_positive_rate"] = _mean([r["realized_fpr"] for r in scored])
    out["fails_placebo_date_check"] = _share([not r["passes_dates"] for r in records])
    out["fails_random_units_check"] = _share([not r["passes_units"] for r in records])
    out["size_controlled"] = _share([r["passes"] for r in records])
    out["fails_with_dates_counted_singly"] = _share(
        [not r["passes_dates_counted_singly"] for r in records]
    )
    out["realized_false_positive_rate_when_size_controlled"] = _mean(
        [r["realized_fpr"] for r in scored if r["passes"]]
    )
    out["realized_false_positive_rate_when_not"] = _mean(
        [r["realized_fpr"] for r in scored if not r["passes"]]
    )
    out["realized_false_positive_rate_failing_dates_check"] = _mean(
        [r["realized_fpr"] for r in scored if not r["passes_dates"]]
    )

    # Effective-count check: the variance bound, on histories that lose no placebo date.
    complete = [r for r in records if r["n_lost"] == 0]
    out["histories_losing_a_date"] = n - len(complete)
    effective_count: Dict[str, Any] = dict(n=len(complete), holds=None)
    if len(complete) > 1:
        complete_rates = np.array([r["rate"] for r in complete])
        n_effective = complete[0]["n_scored"] / WINDOW
        assert all(r["n_scored"] == complete[0]["n_scored"] for r in complete)

        def ratio(values):
            p = values.mean()
            return values.var(ddof=1) / (p * (1 - p) / n_effective) if 0 < p < 1 else np.nan

        boot_rng = np.random.default_rng(
            np.random.SeedSequence([BASE_SEED, 99, list(CELLS).index(cell)])
        )
        boot = np.array(
            [
                ratio(complete_rates[boot_rng.integers(0, len(complete), len(complete))])
                for _ in range(2000)
            ]
        )
        value = float(ratio(complete_rates))
        error = float(np.nanstd(boot, ddof=1))
        effective_count.update(
            n_effective=float(n_effective),
            variance=float(complete_rates.var(ddof=1)),
            mean_rate=float(complete_rates.mean()),
            ratio=value,
            bootstrap_se=error,
            holds=bool(np.isfinite(value) and value <= 1.0 + 1.96 * error),
        )
    out["effective_count_check"] = effective_count

    # MDE check: the reported MDE against the campaign really run.
    reported = [r for r in records if np.isfinite(r["mde"])]
    powered = [r for r in reported if "power_positive" in r]
    positive = _mean([r["power_positive"] for r in powered])
    negative = _mean([r["power_negative"] for r in powered])
    mde: Dict[str, Any] = dict(
        applies=checked and n_treated == 20,
        n_reported=len(reported),
        n_with_realized_power=len(powered),
        mde=_mean([r["mde"] for r in reported]),
        realized_power_positive=positive,
        realized_power_negative=negative,
        holds=None,
    )
    if mde["applies"]:
        holds = len(reported) >= n / 2 and len(powered) >= n / 2
        if holds and positive["mc_error"] is not None and negative["mc_error"] is not None:
            smaller = min((positive, negative), key=lambda item: item["mean"])
            holds = smaller["mean"] >= 0.75 - 1.96 * smaller["mc_error"]
        else:
            holds = False
        mde["holds"] = bool(holds)
    out["mde_check"] = mde

    # Over-rejection check: an over-rejecting test is not passed.
    realized = out["realized_false_positive_rate"]
    controlled = out["size_controlled"]
    over_rejection: Dict[str, Any] = dict(
        applies=checked and n_treated == 5, over_rejects=None, holds=None
    )
    if over_rejection["applies"]:
        enough = len(scored) >= n / 2
        over = bool(enough and realized["mean"] is not None and realized["mean"] > 1.5 * ALPHA)
        over_rejection["over_rejects"] = over
        if not enough:
            over_rejection["holds"] = False
        elif over:
            over_rejection["holds"] = bool(
                controlled["share"] <= 0.10 + 1.96 * controlled["mc_error"]
            )
    out["over_rejection_check"] = over_rejection

    # Sound-design check: a sound design is not refused.
    units_mean = out["random_units_rate"]["mean"]
    near_nominal = bool(units_mean is not None and units_mean <= ALPHA + NEAR_NOMINAL)
    sound_design: Dict[str, Any] = dict(
        applies=checked and n_treated == 20 and near_nominal,
        near_nominal=near_nominal if checked and n_treated == 20 else None,
        holds=None,
    )
    if sound_design["applies"]:
        sound_design["holds"] = bool(controlled["share"] >= 0.80 - 1.96 * controlled["mc_error"])
    out["sound_design_check"] = sound_design

    # Larger direction against the average of the two (Doudchenko et al.).
    compared = [r for r in powered if "power_positive_at_average" in r and r["lean"] != 0.0]

    def directions(rows):
        against, with_ = [], []
        against_average, with_average = [], []
        for r in rows:
            up = r["lean"] > 0  # an upward lean makes negative effects harder
            against.append(r["power_negative"] if up else r["power_positive"])
            with_.append(r["power_positive"] if up else r["power_negative"])
            against_average.append(
                r["power_negative_at_average"] if up else r["power_positive_at_average"]
            )
            with_average.append(
                r["power_positive_at_average"] if up else r["power_negative_at_average"]
            )
        return dict(
            n=len(rows),
            larger_over_average=_mean(
                [r["mde"] / (0.5 * (r["mde_positive"] + r["mde_negative"])) for r in rows]
            ),
            larger_against_the_lean=_mean(against),
            larger_with_the_lean=_mean(with_),
            average_against_the_lean=_mean(against_average),
            average_with_the_lean=_mean(with_average),
        )

    out["larger_direction_against_average"] = dict(all=directions(compared))
    if len(compared) >= 8:
        relative = np.array([abs(r["lean"]) / r["mde"] for r in compared])
        cut = np.quantile(relative, 0.75)
        out["larger_direction_against_average"]["most_leaning_quarter"] = directions(
            [r for r, value in zip(compared, relative) if value >= cut]
        )
    return out


def over_rejection_check_has_a_cell(cells):
    """The over-rejection check needs at least one checked 5-declared cell that over-rejects."""
    return any(c["over_rejection_check"]["over_rejects"] for c in cells.values())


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
                    script="benchmarks/python/placebo_dates_size_check.py",
                    diff_diff_version=diff_diff.__version__,
                    n_units=N_UNITS,
                    n_pre=N_PRE,
                    n_post=N_POST,
                    alpha=ALPHA,
                    power=POWER,
                    seeding="SeedSequence([20261127, cell index, m]).spawn(2): history, diagnosis",
                    configured_cells=dict(CELLS),
                    complete=set(cells) == set(CELLS)
                    and all(cells[c]["n_histories"] == CELLS[c]["histories"] for c in CELLS),
                    over_rejection_check_has_a_cell=over_rejection_check_has_a_cell(cells),
                    sound_design_check_has_a_cell=any(
                        c["sound_design_check"]["applies"] for c in cells.values()
                    ),
                ),
                cells=cells,
            )
            # Written after every cell so a stopped run keeps what finished.
            Path(args.output).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
