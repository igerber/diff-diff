#!/usr/bin/env python3
"""Rules of thumb for choosing markets, replayed on two real panels.

No campaign happened, so every effect found is false. At many past dates the
script names markets by a rule, as if a campaign started then, runs both size
checks of ``diagnose_design(treated_units=...)`` on the 104 weeks before, and
fits the "campaign" on the last 12 weeks before and the 4 weeks after with
``DifferenceInDifferences(cluster="unit")``.

Panels (logs of weekly totals, 50 markets, before 2020):

  iowa_sales    Iowa Liquor Sales, State of Iowa (CC BY 4.0,
                https://data.iowa.gov/catalog/dataset/1051): dollars of spirits
                ordered by stores from the state, 2014-2019, for the 50 counties
                with the largest totals in the first 104 weeks, which every
                launch date has behind it. Every week is a launch date.
  state_claims  Initial claims for unemployment insurance (ETA 539), U.S.
                Department of Labor (public domain,
                https://oui.doleta.gov/unemploy/DataDownloads.asp), 50 states,
                1990-2019. Every fourth week is a launch date.

Rules, 20 or 10 markets named, all fixed before any result was seen:

  random                    at random (20 lists per date)
  lowgrowth, highgrowth     by the last 12 weeks against the 12 before
  lowyoy, highyoy           by the last 12 weeks against the 12 that end 52 weeks earlier
  halfgrowth                half by lowgrowth, half at random (5 lists per date)
  largest                   the largest by the 104 weeks before
  twolargest                the two largest, the rest at random (5 lists per date)
  region                    state_claims only: all states of one of the four
                            Census regions (9, 12, 16 and 13 states)

Neighbouring dates share most of their data, so the rates describe these two
panels and come without standard errors. Two panels are examples, not a survey.

The replay is retrospective: it uses the series as downloaded today, including
figures and revisions that were not available yet at the launch date.

The raw data are downloaded (about 3 GB for Iowa) and are not in the repository.

Usage:
    python benchmarks/python/declared_units_real_panels.py --data-dir <folder> \\
        --output benchmarks/data/declared_units_real_panels.json
"""

import argparse
import json
import os
import sys
import time
import urllib.request
import warnings
import zipfile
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
import pandas as pd  # noqa: E402

import diff_diff  # noqa: E402
from benchmarks.python.declared_units_choice import (  # noqa: E402
    DRAWS,
    ESTIMATORS,
    N_POST,
    N_PRE,
    N_UNITS,
    POWER,
    _recent_gap,
    critical,
    diagnosis,
    long_frame,
    scored_estimates,
)
from diff_diff import diagnose_design  # noqa: E402

BASE_SEED = 20261232
HISTORY, YEAR = 104, 52
IOWA_FILES = {year: 1251 + year - 2014 for year in range(2014, 2020)}
IOWA_URL = "https://idh-be.iowa.gov/api/v1/datasets/{}/rows.csv"
CLAIMS_URL = "https://oui.doleta.gov/unemploy/csv/ar539.csv"
REGIONS = {
    "northeast": "CT ME MA NH RI VT NJ NY PA",
    "midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "south": "DE FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "west": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
}
STATES = sorted(" ".join(REGIONS.values()).split())
STEPS = {"iowa_sales": 1, "state_claims": 4}
LISTS = {"random": 20, "halfgrowth": 5, "twolargest": 5}
RULES = (
    "random",
    "lowgrowth",
    "highgrowth",
    "lowyoy",
    "highyoy",
    "halfgrowth",
    "largest",
    "twolargest",
)


def download(url, path):
    if not path.exists():
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    return path


def iowa_year(args):
    """Dollars by county and week (Monday) of one year's orders."""
    folder, year = args
    path = download(IOWA_URL.format(IOWA_FILES[year]), folder / f"{IOWA_FILES[year]}.zip")
    parts = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as handle:
                rows = pd.read_csv(
                    handle, usecols=["ordered_on", "county_fips_code", "sales_dollars"]
                )
            day = pd.to_datetime(rows["ordered_on"])
            rows["week"] = day - pd.to_timedelta(day.dt.weekday, unit="D")
            parts.append(rows.groupby(["county_fips_code", "week"])["sales_dollars"].sum())
    return pd.concat(parts).groupby(level=[0, 1]).sum()


def load_panels(folder, pool):
    """Each panel as (log values of weeks by markets, names, facts)."""
    totals = pd.concat(pool.map(iowa_year, [(folder, year) for year in IOWA_FILES]))
    wide = totals.groupby(level=[0, 1]).sum().unstack(level=0)
    # Whole weeks only: the first and the last week reach into another year.
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="7D")).iloc[1:-1]
    names = wide.iloc[:HISTORY].sum().nlargest(N_UNITS).index.sort_values()
    panels = {"iowa_sales": wide[names]}
    claims = pd.read_csv(download(CLAIMS_URL, folder / "ar539.csv"), usecols=["st", "c2", "c3"])
    claims["week"] = pd.to_datetime(claims["c2"])
    claims = claims[claims["st"].isin(STATES) & claims["week"].dt.year.between(1990, 2019)]
    panels["state_claims"] = claims.pivot(index="week", columns="st", values="c3")[STATES]
    out = {}
    for name, panel in panels.items():
        steps = np.diff(panel.index.values).astype("timedelta64[D]").astype(int)
        assert (steps == 7).all(), f"{name}: weeks are missing"
        bad = ~(panel.to_numpy(dtype=float) > 0)
        # A gap or a zero has no logarithm: it takes the market's previous week.
        filled = panel.where(~bad).ffill().bfill()
        facts = dict(
            markets=panel.shape[1],
            weeks=panel.shape[0],
            first_week=str(panel.index[0].date()),
            last_week=str(panel.index[-1].date()),
            values_filled=int(bad.sum()),
        )
        out[name] = (np.log(filled.to_numpy(dtype=float)), list(panel.columns), facts)
    return out


def name_markets(rng, rule, k, history, names):
    if rule == "random":
        return rng.choice(N_UNITS, k, replace=False)
    if rule.startswith("region_"):
        return np.flatnonzero(np.isin(names, REGIONS[rule[7:]].split()))
    recent = history[-N_PRE:].mean(axis=0)
    if rule in ("largest", "twolargest"):
        order = np.argsort(-np.exp(history).sum(axis=0))
        ranked = k if rule == "largest" else 2
    else:
        before = history[-2 * N_PRE : -N_PRE]
        if rule.endswith("yoy"):
            before = history[-N_PRE - YEAR : -YEAR]
        score = recent - before.mean(axis=0)
        order = np.argsort(-score if rule.startswith("high") else score)
        ranked = k // 2 if rule.startswith("half") else k
    rest = rng.choice(order[ranked:], k - ranked, replace=False)
    return np.concatenate([order[:ranked], rest])


def one_date(task):
    """Every rule at one launch date: ``values`` ends with the campaign weeks."""
    panel, launch, values, names = task
    history, later = values[:HISTORY], values[HISTORY:]
    change = later.mean(axis=0) - history[-N_PRE:].mean(axis=0)
    jobs = [(rule, k) for rule in RULES for k in (20, 10)]
    if panel == "state_claims":
        jobs += [(f"region_{name}", len(REGIONS[name].split())) for name in REGIONS]
    records = []
    for job, (rule, k) in enumerate(jobs):
        for repeat in range(LISTS.get(rule, 1)):
            sequence = [BASE_SEED, list(STEPS).index(panel), launch, job, repeat]
            rng = np.random.default_rng(sequence)
            treated = np.sort(name_markets(rng, rule, k, history, names))
            record = diagnosis(history, treated, int(rng.integers(2**31)))
            estimate, se = scored_estimates(change[None, :], treated, np.abs(values).max())
            gap = _recent_gap(history, treated, N_PRE)
            records.append(
                dict(
                    cell=f"{panel}_{rule.split('_')[0]}" + ("" if "_" in rule else f"_K{k}"),
                    launch=launch,
                    passes=record["passes"],
                    mde=record["mde"],
                    rejects=bool(abs(estimate[0]) > critical(N_PRE) * se[0]),
                    estimate=float(estimate[0]),
                    gap=gap["recent"] - gap["earlier"],
                )
            )
    return records


def compare_with_library(task):
    """Largest difference from ``diagnose_design`` and the real fit at one date."""
    _panel, launch, values, _names = task
    history = values[:HISTORY]
    treated = np.sort(np.random.default_rng(launch).choice(N_UNITS, 20, replace=False))
    label = "DifferenceInDifferences"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = diagnose_design(
            long_frame(history, 1),
            "y",
            "unit",
            "period",
            {label: ESTIMATORS[label]()},
            cohort_periods=[HISTORY - N_POST + 1],
            treated_units=treated.tolist(),
            n_pre=N_PRE,
            power=POWER,
            n_simulations=DRAWS,
            seed=launch,
            progress=False,
        )
        window = long_frame(values[HISTORY - N_PRE :], 1)
        window["d"] = window["unit"].isin(treated).astype(int)
        window["post"] = (window["period"] > N_PRE).astype(int)
        fit = ESTIMATORS[label]().fit(window, outcome="y", treatment="d", post="post", unit="unit")
    assert np.isfinite([fit.att, fit.se, fit.p_value]).all()
    mine = diagnosis(history, treated, launch)
    change = values[HISTORY:].mean(axis=0) - history[-N_PRE:].mean(axis=0)
    estimate, se = scored_estimates(change[None, :], treated, np.abs(values).max())
    assert mine["passes"] == result.size_controlled[label]
    mde = float(result.mde[label])
    assert np.isfinite(mde) == (mine["mde"] is not None)
    return max(
        abs(mine["mde"] - mde) if np.isfinite(mde) else 0.0,
        abs(mine["dates_rate"] - float(result.power_results[label][0].rejection_rate)),
        abs(mine["units_rate"] - float(result._units_cells[label].rejection_rate)),
        abs(estimate[0] - fit.att),
        abs(se[0] - fit.se),
        float((abs(estimate[0]) > critical(N_PRE) * se[0]) != (fit.p_value < 0.05)),
    )


def rate(rows, value):
    return dict(mean=float(rows[value].mean()) if len(rows) else None, n=int(len(rows)))


def main():
    from multiprocessing import Pool

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, help="Path of the summary JSON to write.")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with Pool(args.processes) as pool:
        panels = load_panels(args.data_dir, pool)
        tasks = []
        for name, (values, names, facts) in panels.items():
            print(name, facts, f"{time.time() - started:.0f} s", flush=True)
            launches = range(HISTORY, len(values) - N_POST + 1, STEPS[name])
            facts["launch_dates"] = len(launches)
            tasks += [(name, t, values[t - HISTORY : t + N_POST], names) for t in launches]
        largest = max(pool.map(compare_with_library, tasks[:: len(tasks) // 11], chunksize=1))
        print(f"largest difference from the library: {largest:.1e}", flush=True)
        if largest > 1e-9:
            raise SystemExit("The closed form does not reproduce the library.")
        records = [r for rows in pool.imap(one_date, tasks, chunksize=4) for r in rows]
    table = pd.DataFrame(records)
    cells = {}
    for cell, rows in table.groupby("cell", sort=False):
        passing = rows[rows["passes"]]
        cells[cell] = dict(
            passes=rate(rows.assign(passes=rows["passes"].astype(float)), "passes"),
            false_effects=rate(rows, "rejects"),
            false_effects_when_passing=rate(passing, "rejects"),
            mean_estimate=rate(rows, "estimate"),
            mean_gap=rate(rows, "gap"),
            mean_mde_when_passing=float(passing["mde"].mean()) if len(passing) else None,
        )
    payload = dict(
        meta=dict(
            script="benchmarks/python/declared_units_real_panels.py",
            diff_diff_version=diff_diff.__version__,
            panels={name: facts for name, (_v, _n, facts) in panels.items()},
            history=HISTORY,
            n_pre=N_PRE,
            n_post=N_POST,
            draws=DRAWS,
            largest_difference_from_library=largest,
        ),
        cells=cells,
    )
    Path(args.output).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
