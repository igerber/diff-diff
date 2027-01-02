#!/usr/bin/env python3
"""When to draw test markets from the steadier half: four real panels, mostly unseen before.

Research code; nothing here is part of the package. No campaign happened in any
panel, so every effect found is false, and a known effect can be added: a
constant effect shifts the estimate and its interval by exactly that effect.

Deciding panels (logs of weekly totals)

  claims        Initial claims for unemployment insurance (ETA 539), U.S.
                Department of Labor, 50 states, 2022 to November 2026.
  applications  Weekly business applications, not seasonally adjusted
                (Business Formation Statistics, U.S. Census Bureau), 50
                states, 2006 to week 47 of 2026. The one period of 14 days
                (December 20, 2020 to January 2, 2021) is split into two
                equal weeks; no launch date lies between the two, because
                the week before it would hold part of the campaign.
  groceries     Weekly Retail Food Sales (USDA Economic Research Service, from
                Circana data), dollars of all categories, the 43 states in the
                file, October 2019 to May 2023.
  iowa          Iowa Liquor Sales (State of Iowa, CC BY 4.0), dollars of
                spirits ordered, 2022 to November 2026: 50 random sets of 50
                counties among those with an order in the first week and at
                most 3 gaps in the first 57 weeks.

``claims_old`` (1990-2019) and ``iowa_old`` (2014-2019) cover the years of
``market_search_comparison.py``. They are reported and do not decide.

The figures are those published today, and every week before the launch counts as
known. A planner would have had the last weeks later (business applications and Iowa
sales come out monthly), and some were revised since.

Campaigns. 104 weeks of history, 12 weeks before and 4 after the launch, 5, 10
or 20 treated markets, ``TwoWayFixedEffects`` clustered by market
(``vcov_type="hc2_bm"`` for 5 and 10). Always treated: California and New York,
or the two largest counties of the set by the history.

Two draws for the open spots, 200 lists each per launch date: from all other
markets, and from the steadier half of them (``unsteadiness`` of
``market_search_comparison.py`` on the history).

Measures. Lists count when both size checks of ``diagnose_design`` pass, dates
when both draws have such a list; each date has equal weight.

  needed         smallest effect (log points) found in 80% of the campaigns,
                 the larger of the two directions
  cut            1 - needed (steadier half) / needed (all markets)
  false_effects  share of campaigns without an effect that a 5% test calls real
  power          share of campaigns that find the promised effect

``cut_resampled`` holds the middle 95% of cuts when 26-week blocks of launch dates
are redrawn, separately per panel. It shows how much the cut depends on single
periods. It is not a confidence interval: panels share states and calendar weeks,
and launch dates in different blocks share history.

For ``iowa`` they are computed per set of counties and averaged over the sets.

Sudden local events. A launch date is flagged when a market's change (4 weeks
against the 12 before) minus the median market's change is more than 5 robust
standard deviations (1.4826 x median absolute deviation) from that market's
median over all launch weeks. A market whose scale is zero cannot be flagged; the
list of events names it, and the panels here have none. Everything is scored on all dates and without the
flagged ones. Slow changes are not caught.

Reporting errors (panels of states). A week below a tenth, or above ten times, both neighbouring
weeks after removing the median market's move. Launch dates whose 16 weeks hold
one are left out. In a history it takes the value of the week before, and only
if the week after it also lies before the launch. Not applied to the Iowa
panels: there such weeks are mostly skipped or shifted deliveries, often around
a holiday, and the rule would leave out about three quarters of the dates.
This was settled from the list of cases, before any method was scored on the
deciding panels.

Decision, fixed before the run, per number of treated markets. Drawing from the
steadier half is advised if, with and without the flagged dates, it

  1. cuts the effect needed by at least 10% on average over the four panels,
  2. has at most 7.5% false effects on average, and
  3. does not raise the effect needed in any panel.

A panel counts with at least 20 launch dates (``iowa``: in at least 25 sets).
With fewer than three panels the question is not settled, and nothing is advised.

Usage:
    python benchmarks/python/treated_unit_choice.py --data-dir <folder> --list
    python benchmarks/python/treated_unit_choice.py --data-dir <folder> \\
        --output benchmarks/data/treated_unit_choice.json
"""

import argparse
import hashlib
import json
import sys
import time
import warnings
import zipfile
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Imported first: it limits the linear algebra to one thread per process.
import benchmarks.python.market_search_comparison as study  # noqa: E402  isort: skip

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import diff_diff  # noqa: E402
from benchmarks.python.declared_units_real_panels import (  # noqa: E402
    CLAIMS_URL,
    IOWA_URL,
    STATES,
    download,
)
from benchmarks.python.placebo_dates_size_check import long_frame  # noqa: E402
from diff_diff import diagnose_design  # noqa: E402

APPLICATIONS_URL = "https://www.census.gov/econ/bfs/csv/bfs_state_apps_weekly_nsa.csv"
GROCERIES_URL = (
    "https://www.ers.usda.gov/media/6556/"
    "weekly-retail-food-sales-by-state-and-product-category.csv?v=87121"
)
LAST_DAY = pd.Timestamp("2026-11-30")

SEED = 20270102
N_PRE, N_POST, HISTORY, LISTS = study.N_PRE, study.N_POST, 104, 200
COUNTS, SETS, SET_SIZE, FIRST_WEEKS, MAX_GAPS = (5, 10, 20), 50, 50, 57, 3
JUMP, ERROR = 5.0, np.log(10.0)
MIN_CUT, MAX_FALSE, MIN_DATES, MIN_SETS, MIN_PANELS = 0.10, 0.075, 20, 25, 3
BLOCK_WEEKS, RESAMPLES = 26, 500
NEW = ("claims", "applications", "groceries", "iowa")
OLD = ("claims_old", "iowa_old")
STEPS = dict(claims=2, applications=6, groceries=2, iowa=2, claims_old=9, iowa_old=2)
SECOND_HALF = (2020, 53)  # of the 14-day period of the business applications
DRAWS = ("all", "steadier_half")
SCORINGS = ("all_dates", "without_flagged")


# --- Data ---------------------------------------------------------------------


def iowa_year(folder, year):
    """Dollars by county (columns) and week (Monday) of one year's orders, kept as a small file."""
    kept = folder / f"iowa_{year}.csv"
    if not kept.exists():
        number = 1251 + year - 2014
        path, parts = download(IOWA_URL.format(number), folder / f"{number}.zip"), []
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                with archive.open(name) as handle:
                    rows = pd.read_csv(
                        handle, usecols=["ordered_on", "county_fips_code", "sales_dollars"]
                    )
                day = pd.to_datetime(rows["ordered_on"])
                rows["week"] = day - pd.to_timedelta(day.dt.weekday, unit="D")
                parts.append(rows.groupby(["week", "county_fips_code"])["sales_dollars"].sum())
        pd.concat(parts).groupby(level=[0, 1]).sum().unstack().to_csv(kept)
    return pd.read_csv(kept, index_col=0, parse_dates=True)


def iowa_panel(folder, years, pool):
    table = pd.concat(pool.map(partial(iowa_year, folder), years, chunksize=1))
    table = table.groupby(level=0).sum(min_count=1)
    weeks = pd.date_range(table.index.min(), table.index.max(), freq="7D")[1:-1]
    table = table.reindex(weeks)
    first = table.iloc[:FIRST_WEEKS] > 0
    return table.loc[:, first.iloc[0] & ((~first).sum() <= MAX_GAPS)]


def split_long_week(table):
    """Week 52 of 2020 covers 14 days (December 20 to January 2): half of it in each week.

    It is the only such period in https://www.census.gov/econ/bfs/csv/date_table.csv.
    """
    if (2020, 52) not in table.index:
        return table
    if SECOND_HALF in table.index:
        raise ValueError("the source now has a week 53 of 2020: check its calendar")
    half = table.loc[[(2020, 52)]] / 2
    second = half.set_axis(pd.MultiIndex.from_tuples([SECOND_HALF], names=table.index.names))
    return pd.concat([table.drop(index=(2020, 52)), half, second]).sort_index()


def load_tables(folder, names, pool):
    """Weekly totals, weeks x markets, per panel."""
    out = {}
    if {"claims", "claims_old"} & set(names):
        raw = pd.read_csv(download(CLAIMS_URL, folder / "ar539.csv"), usecols=["st", "c2", "c3"])
        raw["week"] = pd.to_datetime(raw["c2"])
        wide = raw[raw["st"].isin(STATES)].pivot(index="week", columns="st", values="c3")
        out["claims"], out["claims_old"] = wide["2022":LAST_DAY], wide["1990":"2019"]
    if "applications" in names:
        raw = pd.read_csv(download(APPLICATIONS_URL, folder / "applications.csv"))
        raw = raw[raw["State"].isin(STATES) & (raw["Year"] * 100 + raw["Week"] <= 202647)]
        raw["BA_NSA"] = pd.to_numeric(raw["BA_NSA"], errors="coerce")
        wide = raw.pivot(index=["Year", "Week"], columns="State", values="BA_NSA")
        out["applications"] = split_long_week(wide)
    if "groceries" in names:
        path = download(GROCERIES_URL, folder / "groceries.csv")
        raw = pd.read_csv(path, encoding="latin1")
        raw = raw[raw["Variable"] == "Dollars"]
        raw["Value"] = pd.to_numeric(raw["Value"])
        raw["Date"] = pd.to_datetime(raw["Date"])
        out["groceries"] = raw.groupby(["Date", "State"])["Value"].sum().unstack()
    if "iowa" in names:
        out["iowa"] = iowa_panel(folder, range(2022, 2027), pool)[: LAST_DAY - pd.Timedelta("7D")]
    if "iowa_old" in names:
        out["iowa_old"] = iowa_panel(folder, range(2014, 2020), pool)
    return {name: out[name] for name in names}


def checksum(table):
    """SHA-256 of one table of weekly totals, to tell a later release from the scored one."""
    return hashlib.sha256(table.round(2).to_csv().encode()).hexdigest()


def filled_logs(table):
    """Logs; a gap or a zero takes the previous week, never a later one."""
    if isinstance(table.index, pd.DatetimeIndex):
        assert (np.diff(table.index.values).astype("timedelta64[D]").astype(int) == 7).all()
    good = table.to_numpy(dtype=float) > 0
    if not good[0].all():
        raise ValueError("a market has no value in the first week, and no earlier week to take")
    return np.log(table.where(good).ffill().to_numpy(dtype=float)), int((~good).sum())


# --- Events and errors --------------------------------------------------------


def reporting_errors(values):
    """Weeks x markets: below a tenth of both neighbouring weeks, or above ten times both."""
    steps = np.diff(values, axis=0)
    steps = steps - np.median(steps, axis=1, keepdims=True)
    into, out_of = steps[:-1], steps[1:]
    found = np.zeros(values.shape, dtype=bool)
    found[1:-1] = ((into < -ERROR) & (out_of > ERROR)) | ((into > ERROR) & (out_of < -ERROR))
    return found


def without_errors(values, errors, launch=None):
    """The weeks before ``launch`` with errors replaced by the week before.

    An error in the last week shows only in the week after it, which is not
    known at the launch, so that week stays as it is.
    """
    launch = len(values) if launch is None else launch
    out = values[:launch].copy()
    for week, market in np.argwhere(errors[: max(launch - 1, 0)]):
        out[week, market] = out[week - 1, market]
    return out


def jumps(values):
    """Launch weeks x markets: distance from the market's usual relative change, in scales."""
    if len(values) < N_PRE + N_POST:
        return np.full(values.shape, np.nan)
    launches = np.arange(N_PRE, len(values) - N_POST + 1)
    change = np.array(
        [values[t : t + N_POST].mean(axis=0) - values[t - N_PRE : t].mean(axis=0) for t in launches]
    )
    change = change - np.median(change, axis=1, keepdims=True)
    away = np.abs(change - np.median(change, axis=0))
    scale = 1.4826 * np.median(away, axis=0)
    out = np.full(values.shape, np.nan)
    out[launches] = np.divide(away, scale, out=np.zeros_like(away), where=scale > 0)
    return out


# --- Campaigns ----------------------------------------------------------------


def prepare(name, table):
    """Everything about one panel that does not depend on a method."""
    values, filled = filled_logs(table)
    errors = reporting_errors(values)
    n = values.shape[1]
    if name.startswith("iowa"):
        errors[:] = False
        rng = np.random.default_rng([SEED, n])
        sets = [np.sort(rng.choice(n, SET_SIZE, replace=False)) for _ in range(SETS)]
        always = None
    else:
        sets = [np.arange(n)]
        names = list(table.columns)
        always = [
            names.index(next(s for s in pair if s in names))
            for pair in (("CA", "California"), ("NY", "New York"))
        ]
    launches = range(HISTORY, len(values) - N_POST + 1, STEPS[name])
    return dict(
        values=values,
        errors=errors,
        jumps=jumps(without_errors(values, errors)),
        sets=sets,
        always=always,
        filled=filled,
        launches=[t for t in launches if table.index[t] != SECOND_HALF],
    )


def date_facts(panel, members, launch):
    """Whether a launch date is left out (reporting error) or flagged (jump)."""
    error = panel["errors"][launch - N_PRE : launch + N_POST][:, members].any()
    return bool(error), bool((panel["jumps"][launch, members] > JUMP).any())


def history_of(panel, members, launch):
    known = without_errors(panel["values"], panel["errors"], launch)
    return known[launch - HISTORY :, members]


def draw_lists(history, k, always, rng):
    """The two draws at one launch date. They see the history only."""
    kind = study.main_kind(k)
    changes = study.placebo_changes(kind, history)
    if always is None:
        always = np.argsort(-np.exp(history).sum(axis=0), kind="stable")[:2]
    always = np.asarray(always)
    others = np.setdiff1d(np.arange(history.shape[1]), always)
    ranked = others[np.argsort(study.unsteadiness(changes)[others], kind="stable")]
    lists = {}
    for draw, source in zip(DRAWS, (others, ranked[: len(ranked) // 2])):
        if len(source) < k - 2:
            raise ValueError(f"{len(source)} markets cannot fill {k - 2} open places ({draw})")
        free = rng.permuted(np.tile(source, (LISTS, 1)), axis=1)[:, : k - 2]
        lists[draw] = np.hstack([np.tile(always, (LISTS, 1)), free]).astype(int)
    return lists, changes


PANELS = {}


def set_panels(panels):
    PANELS.update(panels)


def one_case(task):
    """Both draws at one launch date: promise, estimate and half width per list."""
    name, number, k, launch, check = task
    panel = PANELS[name]
    members, kind = panel["sets"][number], study.main_kind(k)
    key = [SEED, [*NEW, *OLD].index(name), number, k, launch]
    rng = np.random.default_rng(key)
    history = history_of(panel, members, launch)
    lists, changes = draw_lists(history, k, panel["always"], rng)
    units_pass, _ = study.units_check(kind, changes, k, int(rng.integers(2**31)))
    later = panel["values"][launch : launch + N_POST, members]
    real = study.changes_of(kind, history[-N_PRE:], later)[None]
    out, gap = {}, 0.0
    for draw, mine in lists.items():
        passes, mde, _ = study.score(kind, changes, mine)
        estimate, half = (found[0] for found in study.intervals(kind, real, mine))
        out[draw] = np.array([np.where(passes & units_pass, mde, np.nan), estimate, half])
        if check:
            window = np.vstack([history[-N_PRE:], later])
            att, _se, low, high = study.library_fit(kind, window, mine[0])
            gap = max(gap, abs(att - estimate[0]), abs((high - low) / 2 - half[0]))
    return task, out, gap


def compare_with_library(task):
    """Largest difference of the promise from ``diagnose_design`` for one list of the draws."""
    name, number, k, launch, _ = task
    panel, kind = PANELS[name], study.main_kind(k)
    history = history_of(panel, panel["sets"][number], launch)
    lists, changes = draw_lists(history, k, panel["always"], np.random.default_rng(launch))
    mine = lists["steadier_half"][:1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = diagnose_design(
            long_frame(history, 1),
            "y",
            "unit",
            "period",
            {kind: study.ESTIMATORS[kind]()},
            cohort_periods=[HISTORY - N_POST + 1],
            treated_units=np.sort(mine[0]).tolist(),
            n_pre=N_PRE,
            power=study.POWER,
            n_simulations=study.DRAWS,
            seed=launch,
            progress=False,
        )
    passes, mde, rate = (found[0] for found in study.score(kind, changes, mine))
    units_pass, units_rate = study.units_check(kind, changes, k, launch)
    theirs = float(result.mde[kind])
    if np.isfinite(theirs) != (passes and units_pass):
        return np.inf
    return max(
        abs(rate - float(result.power_results[kind][0].rejection_rate)),
        abs(units_rate - float(result._units_cells[kind].rejection_rate)),
        abs(theirs - mde) if np.isfinite(theirs) else 0.0,
    )


# --- Summary ------------------------------------------------------------------


def rows_of(dates, draw, promised):
    """(promise, estimate, half width, weight) per date, as ``study.measures`` reads them."""
    rows = []
    for found in dates:
        promise, estimate, half = found[draw]
        keep = np.isfinite(promise) if promised else np.ones(len(promise), dtype=bool)
        rows.append(
            (promise[keep], estimate[keep], half[keep], np.full(keep.sum(), 1 / keep.sum()))
        )
    return rows


def score_set(dates, promised=True):
    """Cut, false effects and power of one set of markets, over the given launch dates."""
    found = {draw: study.measures(rows_of(dates, draw, promised), promised) for draw in DRAWS}
    out = dict(
        cut=1.0 - found["steadier_half"]["detectable"] / found["all"]["detectable"],
        needed=found["steadier_half"]["detectable"],
        needed_all=found["all"]["detectable"],
        false_effects=found["steadier_half"]["false_effects"],
        false_effects_all=found["all"]["false_effects"],
    )
    if promised:
        out.update(power=found["steadier_half"]["power"], power_all=found["all"]["power"])
    return out


def resampled_cuts(sets, launches, rng):
    """Cuts with blocks of launch dates resampled, the same blocks for every set."""
    block = {t: (t - launches[0]) // BLOCK_WEEKS for t in launches}
    n_blocks = max(block.values()) + 1
    prepared = []
    for dates in sets:
        for draw in DRAWS:
            rows = rows_of([found for _, found in dates], draw, True)
            where = np.concatenate([np.full(len(r[0]), block[t]) for (t, _), r in zip(dates, rows)])
            estimate, half, weight = (np.concatenate([r[i] for r in rows]) for i in (1, 2, 3))
            for need in (half - estimate, half + estimate):
                order = np.argsort(need)
                prepared.append((need[order], weight[order], where[order]))
    out = np.empty(RESAMPLES)
    for i in range(RESAMPLES):
        times = np.bincount(rng.integers(n_blocks, size=n_blocks), minlength=n_blocks)
        needs = []
        for need, weight, where in prepared:
            share = np.cumsum(weight * times[where])
            if share[-1] == 0:
                needs.append(np.nan)
                continue
            needs.append(need[np.searchsorted(share, (study.POWER - 1e-9) * share[-1])])
        needs = np.array(needs).reshape(len(sets), 2, 2).max(axis=2)
        out[i] = np.nanmean(1.0 - needs[:, 1] / needs[:, 0])
    return out


def summarize(name, k, cases):
    """One panel and number of treated markets: both scorings."""
    panel, out, cuts = PANELS[name], {}, {}
    for scoring in SCORINGS:
        scored, everything, dropped, flagged = [], [], 0, 0
        for number, members in enumerate(panel["sets"]):
            dates = []
            for launch in panel["launches"]:
                error, jump = date_facts(panel, members, launch)
                dropped, flagged = dropped + error, flagged + (jump and not error)
                if error or (jump and scoring == "without_flagged"):
                    continue
                dates.append((launch, cases[name, number, k, launch]))
            everything.append(dates)
            both = [
                (t, found)
                for t, found in dates
                if all(np.isfinite(found[draw][0]).any() for draw in DRAWS)
            ]
            if len(both) >= MIN_DATES:
                scored.append(both)
        n_sets = len(panel["sets"])
        cell = dict(
            launch_dates=len(panel["launches"]) * n_sets,
            dates_with_error=dropped,
            dates_flagged=flagged,
            sets=n_sets,
            sets_scored=len(scored),
            counts=len(scored) >= (MIN_SETS if n_sets > 1 else 1),
        )
        if scored:
            found = [score_set([f for _, f in dates]) for dates in scored]
            cell.update({key: float(np.mean([f[key] for f in found])) for key in found[0]})
            cell["dates_scored"] = float(np.mean([len(dates) for dates in scored]))
            lists = [score_set([f for _, f in dates], False) for dates in everything if dates]
            for key in ("cut", "false_effects"):
                cell[f"{key}_all_lists"] = float(np.mean([f[key] for f in lists]))
            if n_sets > 1:
                spread = np.quantile([f["cut"] for f in found], [0.1, 0.9])
                cell["cut_10th_90th_set"] = spread.tolist()
            rng = np.random.default_rng([SEED, [*NEW, *OLD].index(name), k])
            cuts[scoring] = resampled_cuts(scored, list(panel["launches"]), rng)
            cell["cut_resampled"] = np.nanquantile(cuts[scoring], [0.025, 0.975]).tolist()
        out[scoring] = cell
    return out, cuts


def verdict(cells):
    """The decision rules for one number of treated markets.

    ``cells``: per scoring, per deciding panel, a dict with ``counts``, ``cut`` and
    ``false_effects``.
    """
    out = {}
    for scoring in SCORINGS:
        used = [cell for cell in cells[scoring].values() if cell["counts"]]
        if len(used) < MIN_PANELS:
            out[scoring] = dict(panels=len(used), met=None)
            continue
        cut = float(np.mean([cell["cut"] for cell in used]))
        false = float(np.mean([cell["false_effects"] for cell in used]))
        worst = float(min(cell["cut"] for cell in used))
        met = [cut >= MIN_CUT - 1e-12, false <= MAX_FALSE + 1e-12, worst >= 0]
        out[scoring] = dict(
            panels=len(used), cut=cut, false_effects=false, smallest_cut=worst, met=met
        )
    settled = all(out[scoring]["met"] is not None for scoring in SCORINGS)
    advised = settled and all(all(out[scoring]["met"]) for scoring in SCORINGS)
    out["advice"] = "steadier half" if advised else "none" if settled else "not settled"
    return out


# --- Running ------------------------------------------------------------------


def build_tasks(panels):
    tasks = [
        (name, number, k, launch)
        for name, panel in panels.items()
        for number in range(len(panel["sets"]))
        for k in COUNTS
        for launch in panel["launches"]
    ]
    return [(*task, i % 50 == 0) for i, task in enumerate(tasks)]


def validation_sample(tasks):
    """About 24 campaigns, and every panel and size that has any at least once."""
    first = {}
    for task in tasks:
        first.setdefault((task[0], task[2]), task)
    return tasks[:: max(1, len(tasks) // 24)] + list(first.values())


def print_events(tables, panels):
    """Errors and flagged dates, before any method is scored."""
    for name, panel in panels.items():
        weeks, markets = tables[name].index, tables[name].columns
        launches = panel["launches"]
        print(
            f"\n{name}: {len(weeks)} weeks ({week_name(weeks[0])} to {week_name(weeks[-1])}), {len(markets)} markets, "
            f"{len(launches)} launch dates, {panel['filled']} values filled"
        )
        if not len(launches):
            continue
        for week, market in np.argwhere(panel["errors"]):
            now = tables[name].iloc[week - 1 : week + 2, market].tolist()
            print(f"  reporting error: {markets[market]} {week_name(weeks[week])}: {now}")
        still = markets[np.nanmax(panel["jumps"], axis=0) == 0]
        if len(still):
            print(f"  markets without a scale: {list(still)}")
        facts = np.array([[date_facts(panel, m, t) for t in launches] for m in panel["sets"]])
        print(
            f"  launch dates left out {facts[:, :, 0].mean():.0%}, flagged "
            f"{(facts[:, :, 1] & ~facts[:, :, 0]).mean():.0%}"
            + (" (mean over the sets)" if len(facts) > 1 else "")
        )
        for t in launches:
            hit = np.flatnonzero(panel["jumps"][t] > JUMP)
            if len(hit) and name not in OLD:
                print(f"    {week_name(weeks[t])}: {', '.join(str(markets[m]) for m in hit)}")


def week_name(label):
    if isinstance(label, tuple):
        return f"{label[0]} week {label[1]}"
    return str(label.date())


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    return round(value, 4) if isinstance(value, float) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", help="Path of the summary JSON to write.")
    parser.add_argument("--list", action="store_true", help="Only list events and errors.")
    parser.add_argument("--old-only", action="store_true", help="A trial on the old panels.")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    if not args.list and not args.output:
        parser.error("--output is required without --list")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    started, names = time.time(), OLD if args.old_only else (*NEW, *OLD)
    with Pool(min(args.processes, 5)) as pool:
        tables = load_tables(args.data_dir, names, pool)
    panels = {name: prepare(name, table) for name, table in tables.items()}
    print_events(tables, panels)
    if args.list:
        return
    tasks = build_tasks(panels)
    cases, gap = {}, 0.0
    with Pool(args.processes, initializer=set_panels, initargs=(panels,)) as pool:
        sample = validation_sample(tasks)
        difference = max(pool.map(compare_with_library, sample, chunksize=1), default=0.0)
        print(f"\ndiagnose_design: {len(sample)} runs, largest difference {difference:.1e}")
        if difference > 1e-9:
            raise SystemExit("The closed form does not reproduce diagnose_design.")
        for task, found, largest in pool.imap_unordered(one_case, tasks, chunksize=8):
            cases[task[:4]] = found
            gap = max(gap, largest)
    print(f"{len(tasks)} cases, {time.time() - started:.0f} s", flush=True)
    if gap > 1e-9:
        raise SystemExit(f"The closed form differs from the library's fits by {gap:.1e}.")
    parts = [
        (name, k, {key: v for key, v in cases.items() if (key[0], key[2]) == (name, k)})
        for k in COUNTS
        for name in names
    ]
    with Pool(min(args.processes, 6), initializer=set_panels, initargs=(panels,)) as pool:
        summaries = pool.starmap(summarize, parts, chunksize=1)
    summaries = {part[:2]: summary for part, summary in zip(parts, summaries)}
    cells, decision = {}, {}
    for k in COUNTS:
        found = {name: summaries[name, k] for name in names}
        cells.update({f"{name}_K{k}": cell for name, (cell, _) in found.items()})
        if args.old_only:
            continue
        decision[f"K{k}"] = verdict(
            {scoring: {name: found[name][0][scoring] for name in NEW} for scoring in SCORINGS}
        )
        for scoring in SCORINGS:
            used = [found[n][1][scoring] for n in NEW if found[n][0][scoring]["counts"]]
            if used:
                mean = np.mean(used, axis=0)
                decision[f"K{k}"][scoring]["cut_resampled"] = np.nanquantile(
                    mean, [0.025, 0.975]
                ).tolist()
    meta = dict(
        script="benchmarks/python/treated_unit_choice.py",
        diff_diff_version=diff_diff.__version__,
        seed=SEED,
        lists_per_draw=LISTS,
        library_fits=2 * sum(task[4] for task in tasks),
        largest_difference_from_library_fits=gap,
        diagnose_design_runs=len(sample),
        largest_difference_from_diagnose_design=difference,
        panels={
            name: dict(
                weeks=len(table),
                first_week=week_name(table.index[0]),
                last_week=week_name(table.index[-1]),
                markets=table.shape[1],
                launch_dates=len(panels[name]["launches"]),
                values_filled=panels[name]["filled"],
                reporting_errors=int(panels[name]["errors"].sum()),
                sha256=checksum(table),
            )
            for name, table in tables.items()
        },
    )
    head = json.dumps(dict(meta=meta, decision=rounded(decision)), indent=1)
    lines = [
        f"  {json.dumps(name)}: {{\n"
        + ",\n".join(f"   {json.dumps(s)}: {json.dumps(rounded(c))}" for s, c in cell.items())
        + "\n  }"
        for name, cell in cells.items()
    ]
    text = head[:-2] + ',\n "cells": {\n' + ",\n".join(lines) + "\n }\n}\n"
    Path(args.output).write_text(text, encoding="utf-8")
    print(f"done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
