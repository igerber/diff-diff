#!/usr/bin/env python3
"""Does searching for good test markets pay, and can its promised numbers be trusted?

Research code; nothing here is part of the package. No campaign happened in the real panels, so every effect found is
false, and a known effect can be added: a constant effect shifts the estimate
and its interval by exactly that effect.

Real panels (logs of weekly totals, 50 markets, before 2020)

  state_claims   Initial claims for unemployment insurance (ETA 539), U.S.
                 Department of Labor (public domain), 1990-2019. Every ninth
                 week is a launch date, from the first with 208 weeks before it.
  iowa_sales     Iowa Liquor Sales, State of Iowa (CC BY 4.0,
                 https://data.iowa.gov/catalog/dataset/1051): dollars of spirits
                 ordered by stores, 2014-2019, 50 largest counties by the first
                 57 weeks: no launch date holds any of them back from a search.
                 Every second week is a launch date, from the first with 104
                 weeks before it.
  iowa_category  The same counties, one category: the category code with the
                 largest sales in those 57 weeks. Reported, not judged.

Simulated panels (truth known, 50 markets): ``stable`` (equal noise, seasons
that differ by market), ``mixed`` (noise and exposure to two common shocks
differ by market), ``drifting`` (mixed, and each market also wanders and its
noise level changes from year to year).

Analysis. ``TwoWayFixedEffects`` clustered by market on the last 12 weeks before
and the 4 weeks after the launch, with ``vcov_type="hc2_bm"`` for 5 and 10 treated
markets. ``CallawaySantAnna(base_period="universal")`` repeats the main case
with 20 markets. The search scores lists with a closed form of the same estimate
and standard error. Every campaign estimate on a real panel is a library fit;
the promised numbers are compared with ``diagnose_design`` on a sample.

Methods. Each sees only the weeks before the launch.

  random            20 lists at random
  pairs             similar markets paired by their past changes, the tightest
                    pairs kept, a coin flip in each; 20 sets of flips
  search_M          of M random lists, the smallest minimum detectable effect
                    (MDE) among those that pass the placebo-date check; the
                    promise is that MDE
  holdout_M         the same search without the last third of the history, or 47
                    weeks if that is more: ``diagnose_design`` refuses a shorter
                    panel. The promise is computed on that last part. Not
                    possible with 52 weeks of history
  steadiest         no search: the markets whose past changes varied least around
                    the average change of their date
  steady_half       20 lists at random from the steadier half of the markets
  corrected_M       the list of search_M; its MDE is multiplied by how much the
                    winner of a search on one half of the history flattered
                    itself on the other half (geometric mean of both
                    directions, at least 1). The halves are used for this ratio only:
                    with 52 weeks they are shorter than ``diagnose_design`` accepts

``M`` is 100 or 10000. A promise exists only where ``diagnose_design`` would give
one: both size checks pass on the weeks the promise is computed from.

Setups: ``free``; ``must`` (two largest markets always treated; California and
New York for the claims); ``both`` (also the next three largest never treated).
Which markets are largest is decided before any list is scored, on up to 104 weeks
that end where the weeks of ``holdout_M`` begin.

Measures, over the launch dates where the method and at least one random list
have a promise, each date with equal weight:

  false_effects   share of campaigns without an effect that a 5% test calls real
  detectable      smallest effect found in 80% of the campaigns, the larger of
                  the two directions
  gain            1 - detectable / detectable of the random lists with a promise
  power           share of campaigns that find the promised effect, the smaller
                  of the two directions
  volatility, size  mean percentile of the markets a method was free to choose
                  (size on real panels only)

Decision rules, set before the first run. They apply to ``must``, per number of
treated markets and history length; the main case is 104 weeks.

  build     a search has gain >= 10% and false_effects <= 7.5% on both
            state_claims and iowa_sales
  promise   of search, holdout and corrected, in this order, the first that also
            has power >= 75% on both panels

The two steady rules and the lists of 10 markets were added after a first run
with 5 and 20 markets, because that search picked steady markets. For them, set
before the second run:

  steady    ``steadiest`` or ``steady_half`` meets the limits of ``build`` and
            has power >= 75% on both panels
  as_good   its detectable effect is at most 5% above that of search_10000 on
            both panels

Neighbouring launch dates share data, so results are also given for three equal
parts of each panel and come without standard errors. Two sources are examples.

Usage:
    python benchmarks/python/market_search_comparison.py --data-dir <folder> \\
        --output benchmarks/data/market_search_comparison.json
"""

import argparse
import json
import os
import sys
import time
import warnings
import zipfile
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
import pandas as pd  # noqa: E402

import diff_diff  # noqa: E402
from benchmarks.python.declared_units_real_panels import (  # noqa: E402
    CLAIMS_URL,
    IOWA_FILES,
    IOWA_URL,
    STATES,
    download,
)
from benchmarks.python.placebo_dates_size_check import long_frame  # noqa: E402
from diff_diff import CallawaySantAnna, TwoWayFixedEffects, diagnose_design  # noqa: E402
from diff_diff.design import (  # noqa: E402
    _MDE_CHECK_MARGIN,
    _UNITS_BOUND_FACTOR,
    _effective_dates,
    _size_controlled,
)

BASE_SEED = 20261233
N, N_PRE, N_POST, ALPHA, POWER, DRAWS = 50, 12, 4, 0.05, 0.8, 500
POOL, SMALL, REPEATS = 10000, 100, 20
MIN_WEEKS = 47  # 32 placebo dates, the least diagnose_design accepts
FIRST_WEEKS = 104 - MIN_WEEKS  # what the earliest search on the Iowa panels may see
HISTORIES, COUNTS = (52, 104, 208), (5, 10, 20)
SETUPS = ("free", "must", "both")
REAL_STEPS = {"state_claims": 9, "iowa_sales": 2, "iowa_category": 2}
PROCESSES = ("stable", "mixed", "drifting")
SIM_HISTORIES, CONTINUATIONS = 100, 100
MIN_GAIN, MAX_FALSE, MIN_POWER, AS_GOOD = 0.10, 0.075, 0.75, 1.05
JUDGED = ("state_claims", "iowa_sales")

ESTIMATORS = {
    "twfe": lambda: TwoWayFixedEffects(cluster="unit"),
    "twfe_bm": lambda: TwoWayFixedEffects(cluster="unit", vcov_type="hc2_bm"),
    "cs": lambda: CallawaySantAnna(base_period="universal"),
}


# --- Library fits and their closed form -------------------------------------


def library_fit(kind, window, treated):
    """Estimate, standard error and interval of one campaign (16 weeks x markets)."""
    frame = long_frame(window, 1)
    named = frame["unit"].isin(treated).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "cs":
            frame["g"] = np.where(named, N_PRE + 1, 0)
            fit = ESTIMATORS[kind]().fit(
                frame, outcome="y", unit="unit", time="period", first_treat="g"
            )
        else:
            frame["d"] = named.astype(int)
            frame["post"] = (frame["period"] > N_PRE).astype(int)
            fit = ESTIMATORS[kind]().fit(
                frame, outcome="y", treatment="d", post="post", unit="unit"
            )
    out = np.array([fit.att, fit.se, *fit.conf_int], dtype=float)
    assert np.isfinite(out).all()
    return out


def changes_of(kind, before, after):
    """Per market: mean of the campaign weeks minus the baseline of the estimator."""
    base = before[-1] if kind == "cs" else before.mean(axis=0)
    return after.mean(axis=-2) - base


def placebo_changes(kind, history):
    """``changes_of`` at every placebo date, most recent first as in the library."""
    dates = range(len(history) - N_POST, N_PRE - 1, -1)
    return np.array(
        [changes_of(kind, history[s - N_PRE : s], history[s : s + N_POST]) for s in dates]
    )


def raw_statistics(kind, changes, lists):
    """Estimate and unscaled standard error, dates x lists."""
    k, n = lists.shape[1], changes.shape[1]
    x = changes - changes.mean(axis=1, keepdims=True)
    member = np.zeros((len(lists), n))
    np.put_along_axis(member, lists, 1.0, axis=1)
    total, squares = x.sum(axis=1)[:, None], (x**2).sum(axis=1)[:, None]
    mine, mine2 = x @ member.T, (x**2) @ member.T
    rest = n - k
    within = mine2 - mine**2 / k
    within_rest = (squares - mine2) - (total - mine) ** 2 / rest
    a, b = (k * (k - 1), rest * (rest - 1)) if kind == "twfe_bm" else (k**2, rest**2)
    variance = within / a + within_rest / b
    if not (variance > 1e-12).all():  # the library would count such a fit as lost
        raise ValueError("a comparison without a valid test")
    return mine / k - (total - mine) / rest, np.sqrt(variance)


@lru_cache(maxsize=None)
def constants(kind, k, n=N):
    """Scale of the standard error and critical value: they depend on the layout only."""
    found = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        window = rng.normal(size=(N_PRE + N_POST, n)) * rng.uniform(0.5, 2.0, n)
        treated = np.sort(rng.choice(n, k, replace=False))
        att, se, low, high = library_fit(kind, window, treated)
        row = changes_of(kind, window[:N_PRE], window[N_PRE:])[None]
        estimate, raw = raw_statistics(kind, row, treated[None])
        assert abs(estimate[0, 0] - att) < 1e-10
        found.append((se / raw[0, 0], (high - low) / 2 / se))
    found = np.array(found)
    assert np.ptp(found, axis=0).max() < 1e-7, (kind, k, found)
    return tuple(found.mean(axis=0))


def intervals(kind, changes, lists):
    """Estimate and half width of the 95% interval, dates x lists."""
    scale, critical = constants(kind, lists.shape[1], changes.shape[1])
    estimate, raw = raw_statistics(kind, changes, lists)
    return estimate, critical * scale * raw


def score(kind, changes, lists):
    """Per list: the placebo-date check and the MDE, as ``diagnose_design`` has them."""
    estimate, half = intervals(kind, changes, lists)
    n = len(changes)
    rejects = (np.abs(estimate) > half).sum(axis=0)
    effective = _effective_dates(n, N_PRE + N_POST)
    allowed = np.array(
        [_size_controlled(r / n, n, 0, ALPHA, n_effective=effective) for r in range(n + 1)]
    )
    k = max(int(np.ceil(POWER * n - 1e-9)), 1) - 1
    up = np.partition(half - estimate, k, axis=0)[k]
    down = np.partition(half + estimate, k, axis=0)[k]
    mde = np.maximum(np.maximum(up, down), 0.0) * (1.0 + _MDE_CHECK_MARGIN)
    return allowed[rejects], mde, rejects / n


def units_check(kind, changes, k, seed):
    """The library's random-units check. It depends on ``k`` and the weeks, not the list."""
    seeds = np.random.default_rng(seed)
    dates, lists = np.empty(DRAWS, dtype=int), np.empty((DRAWS, k), dtype=int)
    for i in range(DRAWS):
        rng = np.random.default_rng(seeds.integers(0, 2**31))
        dates[i] = rng.integers(len(changes))
        lists[i] = rng.choice(changes.shape[1], size=k, replace=False)
    rejects = 0
    for date in np.unique(dates):
        estimate, half = intervals(kind, changes[[date]], lists[dates == date])
        rejects += int((np.abs(estimate) > half).sum())
    return (
        _size_controlled(rejects / DRAWS, DRAWS, 0, ALPHA, max_bound=_UNITS_BOUND_FACTOR * ALPHA),
        rejects / DRAWS,
    )


# --- The methods --------------------------------------------------------------


def best(kind, changes, lists):
    """Index and MDE of the search's winner.

    Without a passing list: the least bad one, and NaN, so that nothing is promised for it.
    """
    passes, mde, rate = score(kind, changes, lists)
    eligible = passes if passes.any() else rate == rate.min()
    winner = int(np.flatnonzero(eligible)[np.argmin(mde[eligible])])
    return winner, float(mde[winner]) if passes.any() else np.nan


def pair_up(changes, markets):
    """Pairs of similar markets, tightest first: greedy, then swaps while they help."""
    x = changes[:, markets] - changes.mean(axis=1, keepdims=True)
    distance = ((x[:, :, None] - x[:, None, :]) ** 2).mean(axis=0)
    left, pairs = list(range(len(markets))), []
    while len(left) > 1:
        sub = distance[np.ix_(left, left)] + np.diag(np.full(len(left), np.inf))
        i, j = np.unravel_index(np.argmin(sub), sub.shape)
        pairs.append((left[i], left[j]))
        left = [m for position, m in enumerate(left) if position not in (i, j)]
    improved = True
    while improved:
        improved = False
        for p in range(len(pairs)):
            for q in range(p + 1, len(pairs)):
                (a, b), (c, d) = pairs[p], pairs[q]
                now = distance[a, b] + distance[c, d]
                for one, two in (((a, c), (b, d)), ((a, d), (b, c))):
                    if distance[one] + distance[two] < now - 1e-12:
                        pairs[p], pairs[q], improved = one, two, True
                        break
    pairs.sort(key=lambda pair: distance[pair])
    return markets[np.array(pairs)]


def late_weeks(weeks):
    """Length of the part a holdout keeps from the search; 0 when it does not fit."""
    late = max(MIN_WEEKS, round(weeks / 3))
    return late if weeks - late >= MIN_WEEKS else 0


def before_holdout(history):
    """The weeks that decide which markets are largest: a holdout keeps none of them back."""
    return history[: len(history) - late_weeks(len(history))][-104:]


def choose(kind, history, k, always, never, rng, seed):
    """Every method's lists and promised effects at one launch date."""
    open_markets = np.setdiff1d(np.arange(N), np.concatenate([always, never]))
    picks = k - len(always)
    order = rng.permuted(np.tile(open_markets, (POOL, 1)), axis=1)[:, :picks]
    pool = np.hstack([np.tile(always, (POOL, 1)), order]).astype(int)
    changes = placebo_changes(kind, history)
    units_pass, _ = units_check(kind, changes, k, seed)

    def promise(lists):
        passes, mde, _ = score(kind, changes, lists)
        return np.where(passes & units_pass, mde, np.nan)

    pairs = pair_up(changes, open_markets)[:picks]
    flips = rng.integers(0, 2, (REPEATS, picks))
    flipped = np.hstack([np.tile(always, (REPEATS, 1)), pairs[np.arange(picks), flips]]).astype(int)
    out = {
        "random": (pool[:REPEATS], promise(pool[:REPEATS])),
        "pairs": (flipped, promise(flipped)),
    }
    weeks, late = len(history), late_weeks(len(history))
    if late:
        early_changes = placebo_changes(kind, history[: weeks - late])
        late_changes = placebo_changes(kind, history[weeks - late :])
        late_units, _ = units_check(kind, late_changes, k, seed)
    halves = [
        placebo_changes(kind, part) for part in (history[: weeks // 2], history[weeks // 2 :])
    ]
    for size in (SMALL, POOL):
        lists = pool[:size]
        winner, _ = best(kind, changes, lists)
        own = promise(lists[[winner]])
        out[f"search_{size}"] = (lists[[winner]], own)
        ratios = []
        for here, there in (halves, halves[::-1]):
            candidate, flattering = best(kind, here, lists)
            honest = score(kind, there, lists[[candidate]])[1][0]
            ratios.append(honest / flattering)
        factor = np.maximum(1.0, np.sqrt(ratios[0] * ratios[1]))  # NaN if a search had no winner
        out[f"corrected_{size}"] = (lists[[winner]], own * factor)
        if not late:
            continue
        kept, searched = best(kind, early_changes, lists)
        passes, mde, _ = score(kind, late_changes, lists[[kept]])
        value = np.where(passes & late_units & np.isfinite(searched), mde, np.nan)
        out[f"holdout_{size}"] = (lists[[kept]], value)
    # Drawn last, so that the methods above keep the lists of the first run.
    ranked = open_markets[np.argsort(unsteadiness(changes)[open_markets], kind="stable")]
    half = np.tile(ranked[: len(ranked) // 2], (REPEATS, 1))
    drawn = rng.permuted(half, axis=1)[:, :picks]
    for name, free in (("steadiest", ranked[None, :picks]), ("steady_half", drawn)):
        lists = np.hstack([np.tile(always, (len(free), 1)), free]).astype(int)
        out[name] = (lists, promise(lists))
    return out, changes


def unsteadiness(changes):
    """Per market: spread of its past changes around the average change of the date."""
    return (changes - changes.mean(axis=1, keepdims=True)).std(axis=0)


def percentiles(values):
    return np.argsort(np.argsort(values)) / (N - 1)


def one_case(task):
    """All methods at one launch date (or one simulated history)."""
    source, weeks, k, setup, index, kind = task
    key = [BASE_SEED, SOURCES.index(source), weeks, k, SETUPS.index(setup), index]
    rng = np.random.default_rng(key + [list(ESTIMATORS).index(kind)])
    if source in PROCESSES:
        # The same history whatever the setup.
        world = np.random.default_rng(key[:3] + [index])
        history, later = simulated(source, weeks, world)
        largest = np.arange(5)
    else:
        values, largest_first = PANELS[source]
        history, later = values[index - weeks : index], values[index : index + N_POST][None]
        largest = largest_first(before_holdout(history))
    always = largest[:2] if setup != "free" else largest[:0]
    never = largest[2:5] if setup == "both" else largest[:0]
    seed = int(rng.integers(2**31))
    methods, changes = choose(kind, history, k, always, never, rng, seed)
    real = changes_of(kind, history[-N_PRE:], later)
    noise = percentiles(unsteadiness(changes))
    level = percentiles(np.exp(history).sum(axis=0) if source in REAL_STEPS else rng.random(N))
    records, fits, largest_gap = [], {}, 0.0
    for method, (lists, promised) in methods.items():
        estimate, half = intervals(kind, real, lists)
        for i, treated in enumerate(lists):
            mine = np.array([estimate[:, i], half[:, i]])
            if source in REAL_STEPS:
                name = tuple(sorted(treated.tolist()))
                if name not in fits:
                    window = np.vstack([history[-N_PRE:], later[0]])
                    att, _se, low, high = library_fit(kind, window, name)
                    fits[name] = np.array([[att], [(high - low) / 2]])
                largest_gap = max(largest_gap, float(np.abs(fits[name] - mine).max()))
                mine = fits[name]
            free = np.setdiff1d(treated, always)
            records.append(
                (method, index, float(promised[i]), noise[free].mean(), level[free].mean(), mine)
            )
    return task, records, largest_gap


def compare_with_library(task):
    """Differences of our MDE and size verdicts from ``diagnose_design``, on lists of the searches.

    Both look at the weeks a promise comes from. ``choose`` makes no promise when the
    search behind it had no winner; every promise it makes has to be the library's MDE.
    """
    source, weeks, k, setup, index, kind = task
    values, largest_first = PANELS[source]
    history = values[index - weeks : index]
    always = largest_first(before_holdout(history))[:2]
    methods, _ = choose(kind, history, k, always, always[:0], np.random.default_rng(index), index)
    late, gaps, promises = late_weeks(weeks), [], 0
    parts = [(f"search_{POOL}", history)]
    if late:
        parts.append((f"holdout_{POOL}", history[-late:]))
    for method, part in parts:
        lists, promised = methods[method]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = diagnose_design(
                long_frame(part, 1),
                "y",
                "unit",
                "period",
                {kind: ESTIMATORS[kind]()},
                cohort_periods=[len(part) - N_POST + 1],
                treated_units=np.sort(lists[0]).tolist(),
                n_pre=N_PRE,
                power=POWER,
                n_simulations=DRAWS,
                seed=index,
                progress=False,
            )
        part_changes = placebo_changes(kind, part)
        passes, own_mde, rate = (found[0] for found in score(kind, part_changes, lists))
        units_pass, units_rate = units_check(kind, part_changes, k, index)
        mde = float(result.mde[kind])
        promises += int(np.isfinite(mde))
        same = np.isfinite(mde) == (passes and units_pass)
        if np.isfinite(promised[0]):
            same = same and abs(mde - promised[0]) < 1e-9
        gaps.append(
            max(
                abs(rate - float(result.power_results[kind][0].rejection_rate)),
                abs(units_rate - float(result._units_cells[kind].rejection_rate)),
                0.0 if not np.isfinite(mde) else abs(mde - own_mde),
                0.0 if same else np.inf,
            )
        )
    return max(gaps), len(parts), promises


# --- Data ---------------------------------------------------------------------


def iowa_year(args):
    """Dollars by county, category and week (Monday) of one year's orders."""
    folder, year = args
    path = download(IOWA_URL.format(IOWA_FILES[year]), folder / f"{IOWA_FILES[year]}.zip")
    columns = ["ordered_on", "county_fips_code", "category_code", "sales_dollars"]
    parts = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as handle:
                rows = pd.read_csv(handle, usecols=columns, dtype={"category_code": str})
            day = pd.to_datetime(rows["ordered_on"])
            rows["week"] = day - pd.to_timedelta(day.dt.weekday, unit="D")
            rows["category_code"] = rows["category_code"].fillna("none")
            keys = ["county_fips_code", "category_code", "week"]
            parts.append(rows.groupby(keys)["sales_dollars"].sum())
    return pd.concat(parts).groupby(level=[0, 1, 2]).sum()


def logs(panel):
    """Logs of a weeks x markets table; a gap or a zero takes the previous week.

    Never a later one: that could show a search the weeks it is not meant to see.
    """
    steps = np.diff(panel.index.values).astype("timedelta64[D]").astype(int)
    assert panel.shape[1] == N and (steps == 7).all()
    bad = ~(panel.to_numpy(dtype=float) > 0)
    facts = dict(
        weeks=len(panel),
        first_week=str(panel.index[0].date()),
        last_week=str(panel.index[-1].date()),
        values_filled=int(bad.sum()),
    )
    if bad[0].any():
        raise ValueError("a market has no value in the first week, and no earlier week to take")
    return np.log(panel.where(~bad).ffill().to_numpy(dtype=float)), facts


def by_size(first=()):
    """Markets from the largest down, with ``first`` ahead of the others."""

    def order(history):
        ranked = np.argsort(-np.exp(history).sum(axis=0), kind="stable")
        return np.concatenate([np.array(first, dtype=int), ranked[~np.isin(ranked, first)]])

    return order


def load_panels(folder, pool):
    totals = pd.concat(pool.map(iowa_year, [(folder, year) for year in IOWA_FILES], chunksize=1))
    totals = totals.groupby(level=[0, 1, 2]).sum()
    wide = totals.groupby(level=[0, 2]).sum().unstack(level=0)
    weeks = pd.date_range(wide.index.min(), wide.index.max(), freq="7D")[1:-1]
    wide = wide.reindex(weeks)
    names = wide.iloc[:FIRST_WEEKS].sum().nlargest(N).index.sort_values()
    first = totals[totals.index.get_level_values(2).isin(weeks[:FIRST_WEEKS])]
    category = first.groupby(level=1).sum().idxmax()
    one = totals.xs(category, level=1).unstack(level=0).reindex(weeks)[names]
    claims = pd.read_csv(download(CLAIMS_URL, folder / "ar539.csv"), usecols=["st", "c2", "c3"])
    claims["week"] = pd.to_datetime(claims["c2"])
    claims = claims[claims["st"].isin(STATES) & claims["week"].dt.year.between(1990, 2019)]
    claims = claims.pivot(index="week", columns="st", values="c3")[STATES]
    panels, facts = {}, {}
    must = (STATES.index("CA"), STATES.index("NY"))
    for name, table, first_markets in (
        ("state_claims", claims, must),
        ("iowa_sales", wide[names], ()),
        ("iowa_category", one, ()),
    ):
        values, facts[name] = logs(table)
        panels[name] = (values, first_markets)
    facts["iowa_category"]["category_code"] = category
    return panels, facts


def ar1(rng, shape, n, rho, start=None):
    out = np.empty((n, *shape))
    now = rng.normal(size=shape) if start is None else start
    for t in range(n):
        if t or start is not None:
            now = rho * now + np.sqrt(1 - rho**2) * rng.normal(size=shape)
        out[t] = now
    return out


def simulated(process, weeks, rng):
    """A history (weeks x markets) and its continuations (runs x 4 x markets)."""
    runs, uneven = CONTINUATIONS, process != "stable"
    sd = np.exp(rng.normal(0.0, 0.4, N)) if uneven else np.ones(N)
    load = rng.normal(1.0, 0.5, (2, N)) if uneven else np.zeros((2, N))
    season = np.zeros(N) if uneven else rng.normal(0.0, 0.5, N)
    phase, level = rng.uniform(0, 52), rng.normal(size=N)
    years = weeks // 52
    if process == "drifting":
        path = np.cumsum(rng.normal(0.0, 0.3, (years, N)), axis=0)
        sd = sd * np.exp(np.repeat(path, 52, axis=0))
        walk = np.cumsum(rng.normal(0.0, 0.1, (weeks, N)), axis=0)
    else:
        sd, walk = np.tile(sd, (weeks, 1)), np.zeros((weeks, N))
    shocks, noise = ar1(rng, (2,), weeks, 0.7), ar1(rng, (N,), weeks, 0.5)

    def wave(first, n):
        return np.sin(2 * np.pi * (first + np.arange(n) + phase) / 52)[:, None] * season

    history = level + wave(0, weeks) + shocks @ load + sd * noise + walk
    more_shocks = ar1(rng, (runs, 2), N_POST, 0.7, start=np.tile(shocks[-1], (runs, 1)))
    more_noise = ar1(rng, (runs, N), N_POST, 0.5, start=np.tile(noise[-1], (runs, 1)))
    step = 0.1 if process == "drifting" else 0.0
    more_walk = walk[-1] + np.cumsum(rng.normal(0.0, step, (N_POST, runs, N)), axis=0)
    later = level + wave(weeks, N_POST)[:, None] + more_shocks @ load + sd[-1] * more_noise
    return history, (later + more_walk).transpose(1, 0, 2)


# --- Summary ------------------------------------------------------------------


def weighted_quantile(values, weights):
    order = np.argsort(values)
    share = np.cumsum(weights[order]) / weights.sum()
    return float(values[order][np.searchsorted(share, POWER - 1e-9)])


def measures(rows, promised=True):
    """``rows``: (promise, estimate, half width, weight), one entry per campaign."""
    promise, estimate, half, weight = (np.concatenate(part) for part in zip(*rows))
    total = weight.sum()
    out = dict(
        false_effects=float(weight[np.abs(estimate) > half].sum() / total),
        detectable=max(
            weighted_quantile(half - estimate, weight), weighted_quantile(half + estimate, weight)
        ),
    )
    if promised:
        up = weight[estimate + promise - half > 0].sum() / total
        down = weight[estimate - promise + half < 0].sum() / total
        out.update(power=float(min(up, down)), promised=float(np.average(promise, weights=weight)))
    return out


def rows_of(records, only_promised):
    """Equal weight per launch date."""
    dates = {}
    for record in records:
        if not only_promised or np.isfinite(record[2]):
            dates.setdefault(record[1], []).append(record)
    out = {}
    for date, found in dates.items():
        out[date] = [
            (
                np.full(r[5].shape[1], r[2]),
                r[5][0],
                r[5][1],
                np.full(r[5].shape[1], 1.0 / len(found) / r[5].shape[1]),
            )
            for r in found
        ]
    return out


def compare(mine, base, dates, promised):
    a = measures([row for d in dates for row in mine[d]], promised)
    b = measures([row for d in dates for row in base[d]], promised)
    a["gain"] = 1.0 - a["detectable"] / b["detectable"]
    a["random_detectable"] = b["detectable"]
    return a


def summarize(records):
    """Every method's measures in one cell."""
    by_method = {}
    for record in records:
        by_method.setdefault(record[0], []).append(record)
    promised = {m: rows_of(r, True) for m, r in by_method.items()}
    everything = {m: rows_of(r, False) for m, r in by_method.items()}
    all_dates = sorted(everything["random"])
    out = {}
    for method, found in by_method.items():
        dates = [d for d in all_dates if d in promised[method] and d in promised["random"]]
        cell = dict(
            launch_dates=len(all_dates),
            compared_dates=len(dates),
            lists_with_promise=float(np.mean([np.isfinite(r[2]) for r in found])),
            volatility=float(np.mean([r[3] for r in found])),
            size=float(np.mean([r[4] for r in found])),
            all_lists=compare(everything[method], everything["random"], all_dates, False),
        )
        if len(dates) >= 10:
            cell.update(compare(promised[method], promised["random"], dates, True))
            edges = np.quantile(all_dates, [1 / 3, 2 / 3])
            parts = np.digitize(dates, edges, right=True)
            cell["parts"] = [
                (
                    compare(
                        promised[method],
                        promised["random"],
                        [d for d, p in zip(dates, parts) if p == part],
                        True,
                    )
                    if (parts == part).sum() >= 10
                    else None
                )
                for part in range(3)
            ]
        out[method] = cell
    return out


def decide(cells):
    """The decision rules of the module docstring."""
    out = {}
    for k in COUNTS:
        for weeks in HISTORIES:
            panels = [cells[f"{p}_{weeks}w_K{k}_must_{main_kind(k)}"] for p in JUDGED]
            for size in (SMALL, POOL):
                builds, promises = [], []
                for method in ("search", "holdout", "corrected"):
                    found = [panel.get(f"{method}_{size}", {}) for panel in panels]
                    if any("gain" not in f for f in found):
                        continue
                    if all(
                        f["gain"] >= MIN_GAIN and f["false_effects"] <= MAX_FALSE for f in found
                    ):
                        builds.append(method)
                        if all(f["power"] >= MIN_POWER for f in found):
                            promises.append(method)
                out[f"{weeks}w_K{k}_M{size}"] = dict(
                    build=builds, promise=promises[0] if promises else None
                )
            searched = [panel[f"search_{POOL}"].get("detectable") for panel in panels]
            steady = {}
            for method in ("steadiest", "steady_half"):
                found = [panel[method] for panel in panels]
                if any("gain" not in f for f in found):
                    steady[method] = None  # too few comparable launch dates for a verdict
                    continue
                steady[method] = dict(
                    steady=all(
                        f["gain"] >= MIN_GAIN
                        and f["false_effects"] <= MAX_FALSE
                        and f["power"] >= MIN_POWER
                        for f in found
                    ),
                    as_good=(
                        None
                        if None in searched
                        else all(f["detectable"] <= AS_GOOD * s for f, s in zip(found, searched))
                    ),
                )
            out[f"{weeks}w_K{k}_steady"] = steady
    return out


def published(cells):
    """What the summary file keeps of every cell, rounded to four decimals."""

    def rounded(value):
        if isinstance(value, dict):
            return {key: rounded(v) for key, v in value.items()}
        if isinstance(value, list):
            return [rounded(v) for v in value]
        return round(value, 4) if isinstance(value, float) else value

    out = {}
    for name, methods in cells.items():
        real = name.startswith(tuple(REAL_STEPS))
        out[name] = {}
        for method, found in methods.items():
            kept = {k: v for k, v in found.items() if k not in ("all_lists", "parts")}
            kept.pop("random_detectable", None)
            kept["false_effects_all_lists"] = found["all_lists"]["false_effects"]
            if not real:
                del kept["size"]  # the simulated markets have none
            elif "_must_" in name and "parts" in found:
                kept["parts"] = [
                    part and {k: part[k] for k in ("gain", "false_effects", "power")}
                    for part in found["parts"]
                ]
            out[name][method] = rounded(kept)
    return out


def write_summary(path, meta, decision, cells):
    """One line per method, so that the file stays readable and small."""
    blocks = []
    for name, methods in cells.items():
        lines = [f"   {json.dumps(m)}: {json.dumps(v, sort_keys=True)}" for m, v in methods.items()]
        blocks.append(f"  {json.dumps(name)}: {{\n" + ",\n".join(lines) + "\n  }")
    head = json.dumps(dict(meta=meta, decision=decision), indent=1)
    text = head[:-2] + ',\n "cells": {\n' + ",\n".join(blocks) + "\n }\n}\n"
    Path(path).write_text(text)


def main_kind(k):
    return "twfe" if k == 20 else "twfe_bm"


SOURCES = [*REAL_STEPS, *PROCESSES]
PANELS = {}


def set_panels(panels):
    for name, (values, first) in panels.items():
        PANELS[name] = (values, by_size(first))
    for kind, k in (("twfe_bm", 5), ("twfe_bm", 10), ("twfe", 20), ("cs", 20)):
        constants(kind, k)


def build_tasks(panels):
    tasks = []
    for weeks in HISTORIES:
        for k in COUNTS:
            for name, step in REAL_STEPS.items():
                n_weeks = len(panels[name][0])
                first = 208 if name == "state_claims" else max(weeks, 104)
                launches = range(first, n_weeks - N_POST + 1, step)
                for setup in SETUPS:
                    tasks += [(name, weeks, k, setup, t, main_kind(k)) for t in launches]
                if weeks == 104 and k == 20:
                    tasks += [(name, weeks, k, "must", t, "cs") for t in launches]
            for name in PROCESSES:
                for setup in ("free", "must"):
                    tasks += [
                        (name, weeks, k, setup, i, main_kind(k)) for i in range(SIM_HISTORIES)
                    ]
    return tasks


def cell_name(task):
    return f"{task[0]}_{task[1]}w_K{task[2]}_{task[3]}_{task[5]}"


def main():
    from multiprocessing import Pool

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, help="Path of the summary JSON to write.")
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--every", type=int, default=1, help="Run every n-th task only (a trial).")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with Pool(min(args.processes, 3)) as pool:
        panels, facts = load_panels(args.data_dir, pool)
    print(facts, f"{time.time() - started:.0f} s", flush=True)
    tasks = build_tasks(panels)[:: args.every]
    records, fitted, gap = {}, 0, 0.0
    with Pool(args.processes, initializer=set_panels, initargs=(panels,)) as pool:
        judged = [t for t in tasks if t[0] in REAL_STEPS and t[3] == "must"]
        sample = judged[:: max(1, len(judged) // 24)]
        compared = pool.map(compare_with_library, sample, chunksize=1)
        difference = max((c[0] for c in compared), default=0.0)  # none in a sparse trial
        print(
            f"diagnose_design: {sum(c[1] for c in compared)} runs, {sum(c[2] for c in compared)} "
            f"with a promise, largest difference {difference:.1e}, "
            f"{time.time() - started:.0f} s",
            flush=True,
        )
        if difference > 1e-9:
            raise SystemExit("The closed form does not reproduce diagnose_design.")
        done = pool.imap_unordered(one_case, tasks, chunksize=4)
        for i, (task, found, largest) in enumerate(done, 1):
            records.setdefault(cell_name(task), []).extend(found)
            gap = max(gap, largest)
            fitted += len(found) if task[0] in REAL_STEPS else 0
            if i % 1000 == 0:
                print(f"{i}/{len(tasks)}, {time.time() - started:.0f} s", flush=True)
    if gap > 1e-9:
        raise SystemExit(f"The closed form differs from the library's fits by {gap:.1e}.")
    cells = {name: summarize(found) for name, found in sorted(records.items())}
    meta = dict(
        script="benchmarks/python/market_search_comparison.py",
        diff_diff_version=diff_diff.__version__,
        panels=facts,
        campaigns_on_real_panels=fitted,
        largest_difference_from_library_fits=gap,
        diagnose_design_runs=sum(c[1] for c in compared),
        diagnose_design_runs_with_a_promise=sum(c[2] for c in compared),
        largest_difference_from_diagnose_design=difference,
        simulated_histories=SIM_HISTORIES,
        continuations=CONTINUATIONS,
        complete=args.every == 1,
    )
    decision = decide(cells) if args.every == 1 else None
    write_summary(args.output, meta, decision, published(cells))
    print(f"done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
