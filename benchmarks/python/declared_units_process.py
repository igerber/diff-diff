#!/usr/bin/env python3
"""Can the final fit be trusted when a design with named markets passes?

``placebo_dates_size_check.py`` declares units at random. In practice the
treated markets are named by someone, often because they are large, weak or
promising. This study runs the whole documented process for such sets:
``diagnose_design(treated_units=...)``, both size checks, ``lock``, and the
campaign fitted after the history. It asks whether the inference holds
*among the designs that pass*.

Design. 50 units ("markets"), 104 weekly periods, ``n_pre = 12``, ``n_post =
4``, one adoption period right after the history. Outcome ``y_it = a_i + c_t +
m_i * sin(2 pi (t + h) / 52) + sd_i * e_it`` with ``a_i, c_t ~ N(0, 1)``,
``m_i ~ N(0, 0.5^2)`` (the seasonality differs by market), one phase ``h`` per
history, uniform on the year, and ``e`` a stationary Gaussian AR(1) of unit
variance with ``rho = 0.5``.

How the ``K`` markets (20, 10 or 5) are named:

  random    at random, ``sd_i = 1``
  noisy     at random, ``sd_i = 2.5`` for the named markets and 1 for the rest
  weak      the ``K`` markets with the lowest growth: mean of the last 12
            weeks of the history minus mean of the 12 weeks before
  smallest  the set with the smallest minimum detectable effect on the
            placebo dates among 200 random sets of ``K`` markets

A cell is ``<how named>_K<markets>_<estimator>``. ``DifferenceInDifferences(
cluster="unit")`` runs in all twelve, ``CallawaySantAnna()`` in three.

Per history: the diagnosis (500 random-units draws, power 0.8), then 100
continuations of the process for 4 weeks. The estimator is fitted on the last
12 weeks plus each continuation, with no effect. The realized false-positive
rate is the share that rejects at 5%. A constant effect shifts the estimate
and its interval by exactly that effect, so the realized power at the reported
minimum detectable effect is read from the same fits, and coverage is one
minus the false-positive rate. When a design passes, it is locked, and the
first campaign is also fitted with ``DesignLock.fit``; the study fails if that
differs from the direct fit or if the lock reports a deviation.

Limits, set before the run. Each allows 1.96 Monte Carlo standard errors.

  false_positives   mean realized false-positive rate of the histories that
                    pass: at most 7.5%
  bad_designs_pass  in a cell whose mean realized rate over all histories is
                    above 7.5%: share of histories that pass at most 10%
  power             smaller of the two directions' mean realized power at the
                    reported minimum detectable effect: at least 75%

The first and the third need at least 20 passing histories in the cell;
otherwise the cell is reported and not judged (``holds`` is null).

Usage:
    python benchmarks/python/declared_units_process.py \\
        --output benchmarks/data/declared_units_process.json
    python benchmarks/python/declared_units_process.py --n-histories 4 \\
        --output /tmp/process.json
"""

import argparse
import json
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
    ALPHA,
    ESTIMATORS,
    MAX_LOST,
    N_POST,
    N_PRE,
    N_UNITS,
    POWER,
    _ar1,
    _mean,
    _share,
    fit_window,
    long_frame,
)
from diff_diff import diagnose_design  # noqa: E402

N_PERIODS = 104
RHO, SEASON_SD, YEAR, NOISY_SD = 0.5, 0.5, 52, 2.5
DRAWS, CONTINUATIONS, CANDIDATE_SETS = 500, 100, 200
MAX_FALSE_POSITIVES, MAX_BAD_PASS, MIN_POWER, MIN_PASSING = 0.075, 0.10, 0.75, 20
BASE_SEED = 20261228

CELLS = {
    f"{_named}_K{_k}_DifferenceInDifferences": 400
    for _named in ("random", "noisy", "weak", "smallest")
    for _k in (20, 10, 5)
}
CELLS.update(
    {f"{_cell}_CallawaySantAnna": 200 for _cell in ("random_K20", "random_K10", "noisy_K10")}
)


def parse_cell(cell):
    named, count, estimator_name = cell.split("_")
    return named, int(count[1:]), estimator_name


def simulate(rng, sd, n_periods=N_PERIODS, season_sd=SEASON_SD, slopes=0.0):
    """A history (periods x units) and what its continuations need."""
    state = dict(
        sd=sd,
        n_periods=n_periods,
        slopes=slopes,
        unit_effect=rng.normal(size=N_UNITS),
        season=rng.normal(0.0, season_sd, N_UNITS),
        phase=rng.uniform(0.0, YEAR),
    )
    noise = _ar1(rng, (N_UNITS,), n_periods, RHO)
    state["noise_last"] = noise[-1]
    return outcomes(rng, state, 1, noise), state


def outcomes(rng, state, first_period, noise):
    periods = first_period + np.arange(len(noise))
    wave = np.sin(2 * np.pi * (periods + state["phase"]) / YEAR)
    common = rng.normal(size=len(noise))
    y = state["unit_effect"] + common[:, None] + wave[:, None] * state["season"]
    return y + state["sd"] * noise + periods[:, None] * state["slopes"]


def continue_history(rng, state):
    noise = _ar1(rng, (N_UNITS,), N_POST, RHO, start=state["noise_last"])
    return outcomes(rng, state, state["n_periods"] + 1, noise)


def date_changes(history, n_pre=N_PRE):
    """Per placebo date and unit: mean of the post periods minus mean of the pre periods."""
    launches = range(n_pre, len(history) - N_POST + 1)
    return np.array(
        [
            history[s : s + N_POST].mean(axis=0) - history[s - n_pre : s].mean(axis=0)
            for s in launches
        ]
    )


def did_estimates(changes, treated, n_pre=N_PRE):
    """Clustered 2x2 estimates and standard errors at every date, in closed form."""
    mask = np.zeros(N_UNITS, dtype=bool)
    mask[treated] = True
    estimate, variance = 0.0, 0.0
    for group, sign in ((mask, 1.0), (~mask, -1.0)):
        x = changes[:, group]
        estimate = estimate + sign * x.mean(axis=1)
        variance = variance + ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=1) / (
            group.sum() ** 2
        )
    n_obs = N_UNITS * (n_pre + N_POST)
    correction = N_UNITS / (N_UNITS - 1) * (n_obs - 1) / (n_obs - 4)
    return estimate, np.sqrt(correction * variance)


def smallest_mde_set(rng, history, count, critical):
    """The random set with the smallest minimum detectable effect on the placebo dates."""
    changes = date_changes(history)
    k = max(int(np.ceil(POWER * len(changes) - 1e-9)), 1)
    best, best_mde = None, np.inf
    for _ in range(CANDIDATE_SETS):
        treated = np.sort(rng.choice(N_UNITS, count, replace=False))
        estimate, se = did_estimates(changes, treated)
        half = critical * se
        # Smallest shift that puts 80% of the intervals on the effect's side, per direction.
        mde = max(np.sort(half - estimate)[k - 1], np.sort(half + estimate)[k - 1])
        if mde < best_mde:
            best, best_mde = treated.tolist(), float(mde)
    return best, best_mde


def critical_value(history, n_pre=N_PRE):
    """The critical value DifferenceInDifferences uses for this layout."""
    window = history[: n_pre + N_POST]
    fit = fit_window("DifferenceInDifferences", window, 1, list(range(5)), n_pre + 1)
    return (fit[4] - fit[0]) / fit[1]


def name_markets(rng, named, count):
    """The history, its state and the named markets."""
    sd = np.ones(N_UNITS)
    if named in ("random", "noisy"):
        treated = sorted(rng.choice(N_UNITS, count, replace=False).tolist())
        if named == "noisy":
            sd[treated] = NOISY_SD
        return (*simulate(rng, sd), treated, None)
    history, state = simulate(rng, sd)
    if named == "weak":
        growth = history[-12:].mean(axis=0) - history[-24:-12].mean(axis=0)
        return history, state, sorted(np.argsort(growth)[:count].tolist()), None
    treated, mde = smallest_mde_set(rng, history, count, critical_value(history))
    return history, state, treated, mde


def one_history(task):
    cell, index = task
    named, count, name = parse_cell(cell)
    seeds = np.random.SeedSequence([BASE_SEED, list(CELLS).index(cell), index]).spawn(3)
    history, state, treated, set_mde = name_markets(np.random.default_rng(seeds[0]), named, count)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diagnosis = diagnose_design(
            long_frame(history, 1),
            outcome="y",
            unit="unit",
            time="period",
            estimators={name: ESTIMATORS[name]()},
            cohort_periods=[N_PERIODS - N_POST + 1],
            treated_units=treated,
            n_pre=N_PRE,
            power=POWER,
            n_simulations=DRAWS,
            seed=int(seeds[1].generate_state(1)[0]),
            progress=False,
        )
        checks = diagnosis._size_checks[name]
        mde = float(diagnosis.mde[name])
        record = dict(
            dates_rate=float(diagnosis.power_results[name][0].rejection_rate),
            units_rate=float(diagnosis._units_cells[name].rejection_rate),
            passes_dates=bool(checks["dates"]),
            passes_units=bool(checks["units"]),
            passes=bool(diagnosis.size_controlled[name]),
            mde=mde if np.isfinite(mde) else None,
            set_mde=set_mde,
        )
        rng = np.random.default_rng(seeds[2])
        first, launch = N_PERIODS - N_PRE + 1, N_PERIODS + 1
        windows = [
            np.vstack([history[-N_PRE:], continue_history(rng, state)])
            for _ in range(CONTINUATIONS)
        ]
        all_fits = [fit_window(name, w, first, treated, launch) for w in windows]
        fits = np.asarray([f for f in all_fits if f is not None])
        if record["passes"]:
            # As a user would: the whole panel; the lock keeps its own window.
            panel = long_frame(np.vstack([history, windows[0][N_PRE:]]), 1)
            named_unit = panel["unit"].isin(treated)
            if name == "DifferenceInDifferences":
                panel["d"] = named_unit.astype(int)
                panel["post"] = (panel["period"] >= launch).astype(int)
                columns = dict(treatment="d", post="post")
            else:
                panel["g"] = np.where(named_unit, launch, 0)
                columns = dict(first_treat="g")
            locked = diagnosis.lock(name, progress=False).fit(panel, **columns)
            record["lock_status"] = locked.status
            record["lock_deviations"] = [
                c["item"] for c in locked.checks if c["status"] == "deviates"
            ]
            mine = all_fits[0] or (np.nan,) * 5
            res = locked.results
            theirs = (res.att, res.se, res.p_value, *res.conf_int)
            # NaN when the direct fit failed, which counts as a difference.
            record["lock_difference"] = float(np.max(np.abs(np.subtract(theirs, mine))))
        if len(fits) < (1.0 - MAX_LOST) * CONTINUATIONS:
            return record
        record["realized_fpr"] = float(np.mean(fits[:, 2] < ALPHA))
        record["bias"] = float(np.mean(fits[:, 0]))
        if record["mde"] is not None:
            record["power_positive"] = float(np.mean(fits[:, 3] + mde > 0))
            record["power_negative"] = float(np.mean(fits[:, 4] - mde < 0))
    return record


def summarize(cell, records):
    named, count, name = parse_cell(cell)
    scored = [r for r in records if "realized_fpr" in r]
    passing = [r for r in scored if r["passes"]]
    powered = [r for r in passing if "power_positive" in r]
    out = dict(
        named=named,
        n_named=count,
        estimator=name,
        n_histories=len(records),
        n_scored=len(scored),
        passes=_share([r["passes"] for r in records]),
        fails_placebo_date_check=_share([not r["passes_dates"] for r in records]),
        fails_random_units_check=_share([not r["passes_units"] for r in records]),
        placebo_date_rate=_mean([r["dates_rate"] for r in records]),
        random_units_rate=_mean([r["units_rate"] for r in records]),
        realized_false_positive_rate=_mean([r["realized_fpr"] for r in scored]),
        realized_false_positive_rate_when_passing=_mean([r["realized_fpr"] for r in passing]),
        bias_when_passing=_mean([r["bias"] for r in passing]),
        mde=_mean([r["mde"] for r in powered]),
        realized_power_positive=_mean([r["power_positive"] for r in powered]),
        realized_power_negative=_mean([r["power_negative"] for r in powered]),
        locked_fits=sum("lock_status" in r for r in records),
        locked_fits_matching=sum(
            r.get("lock_status") == "match" and r["lock_difference"] < 1e-9 for r in records
        ),
    )
    if out["locked_fits_matching"] != sum(r["passes"] for r in records):
        raise SystemExit(f"{cell}: a locked fit is missing or differs from the direct fit.")
    checks = dict(false_positives=None, bad_designs_pass=None, power=None)
    if len(passing) >= MIN_PASSING:
        rate = out["realized_false_positive_rate_when_passing"]
        checks["false_positives"] = bool(
            rate["mean"] <= MAX_FALSE_POSITIVES + 1.96 * rate["mc_error"]
        )
    if len(scored) > 1 and out["realized_false_positive_rate"]["mean"] > MAX_FALSE_POSITIVES:
        share = out["passes"]
        checks["bad_designs_pass"] = bool(share["share"] <= MAX_BAD_PASS + 1.96 * share["mc_error"])
    if len(powered) >= MIN_PASSING:
        smaller = min(
            (out["realized_power_positive"], out["realized_power_negative"]),
            key=lambda item: item["mean"],
        )
        checks["power"] = bool(smaller["mean"] >= MIN_POWER - 1.96 * smaller["mc_error"])
    out["holds"] = checks
    return out


def main():
    from multiprocessing import Pool

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, help="Path of the summary JSON to write.")
    parser.add_argument("--n-histories", type=int, default=None, help="Override every count.")
    parser.add_argument("--cells", nargs="+", default=list(CELLS), choices=list(CELLS))
    parser.add_argument("--processes", type=int, default=6)
    args = parser.parse_args()

    cells, started = {}, time.time()
    with Pool(args.processes) as pool:
        # Every cell is queued at once, so no worker idles at the end of a cell.
        pending = {
            cell: pool.map_async(
                one_history,
                [(cell, m) for m in range(args.n_histories or CELLS[cell])],
                chunksize=1,
            )
            for cell in args.cells
        }
        for cell in args.cells:
            cells[cell] = summarize(cell, pending[cell].get())
            print(f"{cell}: done at {time.time() - started:.0f} s", flush=True)
            payload = dict(
                meta=dict(
                    script="benchmarks/python/declared_units_process.py",
                    diff_diff_version=diff_diff.__version__,
                    n_units=N_UNITS,
                    n_periods=N_PERIODS,
                    n_pre=N_PRE,
                    n_post=N_POST,
                    alpha=ALPHA,
                    power=POWER,
                    draws=DRAWS,
                    continuations=CONTINUATIONS,
                    limits=dict(
                        false_positives=MAX_FALSE_POSITIVES,
                        bad_designs_pass=MAX_BAD_PASS,
                        power=MIN_POWER,
                        min_passing=MIN_PASSING,
                    ),
                    seeding=(
                        f"SeedSequence([{BASE_SEED}, cell index, m]).spawn(3): "
                        "history and markets, diagnosis, continuations"
                    ),
                    complete=set(cells) == set(CELLS)
                    and all(cells[c]["n_histories"] == CELLS[c] for c in CELLS),
                ),
                cells=cells,
            )
            # Written after every cell so a stopped run keeps what finished.
            Path(args.output).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
