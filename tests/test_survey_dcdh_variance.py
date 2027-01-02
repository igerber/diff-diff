"""Survey variance of ``ChaisemartinDHaultfoeuille``: factors, degrees of
freedom and withheld inference per effect.

``_reference`` writes the rule out with dense matrices, from the design alone:
one equally variable shock per PSU and period, whose effect on the PSU totals of
the centered scores gives the factor of each cohort; together with independent
noise of the same variance per group and period, it gives the Satterthwaite
degrees of freedom.
"""

import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.linalg import hadamard

from diff_diff import (
    BusinessReport,
    ChaisemartinDHaultfoeuille,
    DiagnosticReport,
    HonestDiD,
    SurveyDesign,
    chaisemartin_dhaultfoeuille,
    compute_honest_did,
)
from diff_diff.chaisemartin_dhaultfoeuille import _replicate_group_psus, _replicate_units
from diff_diff.survey import _replicate_scale_of_weights
from tests.conftest import assert_nan_inference

NEVER = 99


def _panel(rows, n_periods=6, seed=0):
    """``rows``: (first treated period, state set, PSU, last observed period)
    of each group. PSU-by-period shocks and group noise."""
    first, state, psu, last = np.array(rows).T
    g, t = (x.ravel() for x in np.indices((len(rows), n_periods)))
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=(psu.max() + 1, n_periods))
    data = pd.DataFrame({"group": g, "period": t, "state": state[g], "psu": psu[g], "pw": 1.0})
    data["treatment"] = (t >= first[g]).astype(int)
    data["outcome"] = data["treatment"] + 0.7 * shocks[psu[g], t] + rng.normal(size=len(g))
    return data[t <= last[g]].reset_index(drop=True)


def _groups(first, sizes, psu, state=0, last=5):
    """Groups of one adoption date, ``sizes[i]`` of them in PSU ``psu + i``;
    ``last`` may differ by PSU."""
    last = np.broadcast_to(last, len(sizes))
    return [(first, state, psu + i, last[i]) for i, n in enumerate(sizes) for _ in range(n)]


def _fit(data, L_max=2, design=None, sets=False, est=None, **kwargs):
    design = design or SurveyDesign(weights="pw", psu="psu")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = ChaisemartinDHaultfoeuille(**{"twfe_diagnostic": False, **(est or {})}).fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=L_max,
            survey_design=design,
            trends_nonparam="state" if sets else None,
            **kwargs,
        )
    return r, [str(w.message) for w in caught]


def _pools(seen, first, state, f, horizon):
    """Outcome period, reference period, and per set the switchers of period
    ``f`` and their controls; ``seen`` marks the observed cells. A placebo lag
    compares period ``f - 1 - lag`` with ``f - 1``, for the groups of horizon
    ``lag``: observed there too, controls not switched by then."""
    ref, out, forward = f - 1, f - 1 + horizon, f - 1 + abs(horizon)
    if out < 0 or forward >= seen.shape[1]:
        return
    observed = seen[:, [ref, out, forward]].all(axis=1)
    for s in set(state):
        switchers = (first == f) & (state == s) & observed
        controls = (first > forward) & (state == s) & observed
        if switchers.any() and controls.any():
            yield out, ref, switchers, controls


def _coefficients(data, horizon, sets):
    """Coefficient of each group-period outcome in ``N * DID_horizon``."""
    seen = data.pivot(index="group", columns="period", values="outcome").notna().to_numpy()
    by_group = data.groupby("group")
    first = by_group.apply(lambda d: d.loc[d["treatment"] == 1, "period"].min()).fillna(NEVER)
    first = first.to_numpy().astype(int)
    state = by_group["state"].first().to_numpy() * sets
    coef, n = np.zeros(seen.shape), 0
    for f in set(first) - {NEVER}:
        for out, ref, switchers, controls in _pools(seen, first, state, f, horizon):
            n += switchers.sum()
            for rows, w in ((switchers, 1.0), (controls, -switchers.sum() / controls.sum())):
                coef[rows, out] += w
                coef[rows, ref] -= w
    return coef, n, first, state


def _design_form(strata, fpc=None, lonely="remove"):
    """The matrix of the Taylor variance as a quadratic form in PSU totals.
    ``strata`` and ``fpc`` have one entry per PSU."""
    strata = np.asarray(strata)
    n_psu = len(strata)
    form = np.zeros((n_psu, n_psu))
    for h in set(strata):
        i = np.flatnonzero(strata == h)
        if len(i) > 1:
            sampled = 1.0 if fpc is None else 1 - len(i) / fpc[i[0]]
            centered = np.eye(len(i)) - 1 / len(i)
            form[np.ix_(i, i)] += sampled * len(i) / (len(i) - 1) * centered
        elif lonely == "adjust":
            from_mean = np.full(n_psu, -1 / n_psu)
            from_mean[i] += 1
            form += np.outer(from_mean, from_mean)
    return form


def _reference(data, horizons, weights=(1.0,), sets=False, strata=None, form=None):
    """SE and degrees of freedom of ``sum_k weights[k] * DID_horizons[k]``.
    ``form``: matrix of the variance as a quadratic form in the PSU totals."""
    y = data.pivot(index="group", columns="period", values="outcome").fillna(0.0).to_numpy()
    psu = data.groupby("group")["psu"].first().to_numpy()
    n_psu = psu.max() + 1
    in_psu = (psu[:, None] == np.arange(n_psu)).astype(float)
    total, spread = 0.0, []
    for horizon, weight in zip(horizons, weights):
        coef, n, first, state = _coefficients(data, horizon, sets)
        enters = np.abs(coef).sum(axis=1) > 0
        center = np.eye(len(psu))
        for key in set(zip(first, state)):
            cohort = np.flatnonzero((first == key[0]) & (state == key[1]))
            shares = in_psu[cohort[enters[cohort]]].sum(axis=0)
            mean_over = cohort
            if sets and (shares > 0).sum() == 1:
                mean_over = np.flatnonzero(first == key[0])
            center[np.ix_(cohort, mean_over)] -= 1 / len(mean_over)
            # Squared PSU totals of this cohort under shocks to all groups, one
            # PSU at a time, before and after centering. A pooled mean brings
            # in the shocks to the other sets.
            before = after = 0.0
            for j in range(n_psu):
                shocked = coef * in_psu[:, [j]]
                before += ((in_psu[cohort].T @ shocked[cohort]) ** 2).sum()
                after += ((in_psu[cohort].T @ center[cohort] @ shocked) ** 2).sum()
            if before > 0:
                center[cohort] *= np.sqrt(before / after)
        scale = weight / n
        total = total + scale * in_psu.T @ center @ (coef * y).sum(axis=1)
        blocks = [
            scale * in_psu.T @ center @ (coef[:, t][:, None] * in_psu) for t in range(coef.shape[1])
        ]
        # Independent noise of the same variance per group and period.
        blocks += [scale * in_psu.T @ center * coef[:, t] for t in range(coef.shape[1])]
        spread = [a + b for a, b in zip(spread, blocks)] if spread else blocks
    strata = np.zeros(n_psu, dtype=int) if strata is None else np.asarray(strata)
    form = _design_form(strata) if form is None else form
    q = sum(form @ a @ a.T for a in spread)
    df = np.trace(q) ** 2 / np.trace(q @ q)
    return np.sqrt(total @ form @ total), min(df, n_psu - len(set(strata)))


def _dense_reference(data, horizon, sets, form=None):
    """``DID_horizon``'s SE, degrees of freedom and omitted share, for PSUs
    that may change within groups. Centering is one matrix over all
    group-period cells; the columns it is applied to are the shocks."""
    coef, n, first, state = _coefficients(data, horizon, sets)
    y, psu = (
        data.pivot(index="group", columns="period", values=v).to_numpy() for v in ("outcome", "psu")
    )
    # A group's cells after its exit have no coefficients: any PSU will do.
    psu = np.where(np.isnan(psu), psu[:, [0]], psu).astype(int)
    n_groups, n_periods = y.shape
    # The score of a contrast: in the cell of its outcome.
    scores, at_outcome = np.zeros(y.shape), np.zeros(y.shape)
    for f in set(first) - {NEVER}:
        for out, ref, treated, controls in _pools(~np.isnan(y), first, state, f, horizon):
            w = treated - controls * treated.sum() / controls.sum()
            scores[treated | controls, out] += (w * (y[:, out] - y[:, ref]))[treated | controls]
            at_outcome[:, out] += w
    varies = (psu != psu[:, [0]]).any()
    coef = at_outcome if varies else coef

    g, t = (x.ravel() for x in np.indices(y.shape))
    cell_psu = psu.ravel()
    n_psu = cell_psu.max() + 1
    in_psu = (cell_psu[:, None] == np.arange(n_psu)).astype(float)
    shocks = np.stack(
        [
            np.where((cell_psu == j) & (t == s), coef.ravel(), 0.0)
            for j in range(n_psu)
            for s in range(n_periods)
        ],
        axis=1,
    )
    noise = np.diag(coef.ravel())
    center = np.eye(g.size)
    omitted = np.zeros(g.size, dtype=bool)

    def in_one_psu(cells):
        entering = cells & (coef[g, t] != 0 if varies else (coef != 0).any(axis=1)[g])
        return all(len(set(cell_psu[entering & (t == s)])) <= 1 for s in range(n_periods))

    for key in set(zip(first, state)):
        cells = (first[g] == key[0]) & (state[g] == key[1])
        if not coef[g, t][cells].any():
            continue  # not part of the effect
        mean_over = cells
        if in_one_psu(cells):
            pooled = first[g] == key[0]
            if sets and not in_one_psu(pooled):
                mean_over = pooled
            else:
                omitted |= cells
        same = cells[:, None] & mean_over & (t[:, None] == t)
        center -= same / (mean_over.sum() / n_periods)
        totals = in_psu.T * cells
        raw = ((totals @ shocks) ** 2).sum()
        if raw > 0 and not omitted[cells].any():
            center[cells] *= np.sqrt(raw / ((totals @ center @ shocks) ** 2).sum())
    form = _design_form(np.zeros(n_psu)) if form is None else form
    model = np.hstack([shocks, noise])
    weights = np.diag(form)
    lost, kept = (
        (weights @ ((in_psu.T * part) @ model) ** 2).sum() for part in (omitted, ~omitted)
    )
    spread = in_psu.T @ center @ model
    q = form @ spread @ spread.T
    total = in_psu.T @ center @ scores.ravel() / n
    df = np.trace(q) ** 2 / np.trace(q @ q)
    return np.sqrt(total @ form @ total), min(df, n_psu - 1), lost / (lost + kept)


def _leave_one_out_reference(data, horizon, sets, form):
    """``DID_horizon``'s SE and degrees of freedom when a PSU is alone in its
    cohort: the variance of the estimate minus the estimate without each PSU,
    both linear in the outcomes. NaN when nothing is left without one."""
    psu = data.groupby("group")["psu"].first().to_numpy()
    n_psu, n_groups = data["psu"].max() + 1, len(psu)
    coef, n = _coefficients(data, horizon, sets)[:2]
    y = data.pivot(index="group", columns="period", values="outcome").to_numpy()
    rows = np.zeros((n_psu, *y.shape))
    for j in range(n_psu):
        left, n_left = _coefficients(data[data["psu"] != j], horizon, sets)[:2]
        if not n_left:
            return np.nan, np.nan
        rows[j] = coef / n
        rows[j, psu != j] -= left / n_left
    form = _design_form(np.zeros(n_psu)) if form is None else form
    scores = np.nansum(rows * y, axis=(1, 2))
    # A shock per PSU and period, and one per group and period.
    of_psus = np.einsum("jgt,gk->jkt", rows, (psu[:, None] == np.arange(n_psu)).astype(float))
    shocks = np.hstack([rows.reshape(n_psu, -1), of_psus.reshape(n_psu, -1)])
    assert shocks.shape[1] == (n_groups + n_psu) * y.shape[1]
    q = form @ shocks @ shocks.T
    df = np.trace(q) ** 2 / np.trace(q @ q)
    return np.sqrt(scores @ form @ scores), min(df, n_psu - 1)


def _one_group_changes_psu(data):
    """The last group is in another PSU in period 0, which no effect of these
    panels uses. Standard errors then come from the PSUs of each cohort alone."""
    data = data.copy()
    data.loc[(data["group"] == data["group"].max()) & (data["period"] == 0), "psu"] -= 1
    return data


# 8:2:2 adopters and 16 controls in PSUs of 1 to 4, one adoption date.
ONE_DATE = _groups(3, (8, 2, 2), 0) + _groups(NEVER, (4, 4, 3, 2, 2, 1), 3)
# The adopters of the two small PSUs leave before horizon 2.
EXIT = _groups(3, (8, 2, 2, 5), 0, last=(5, 3, 3, 5)) + _groups(NEVER, (4, 4, 3, 2, 2, 1), 4)
# PSUs that hold groups of several cohorts.
TWO_DATES = (
    _groups(2, (4, 2, 1), 0)
    + _groups(4, (3, 3, 2), 2)
    + _groups(NEVER, (2, 3, 2, 1), 1)
    + _groups(NEVER, (3, 2), 5)
)
SETS = [
    group
    for s in range(3)
    for group in _groups(3, (5, 3, 1), 7 * s, s) + _groups(NEVER, (3, 2, 2, 1), 7 * s + 3, s)
]
# The adopters of set 0 keep their own mean, although one PSU has 9 of 10. Those
# of set 1 are left with one PSU at horizon 2, and use the mean over all sets.
SET_FALLBACK = (
    _groups(3, (9, 1), 0, 0)
    + _groups(3, (4, 4), 2, 1, last=(5, 3))
    + _groups(3, (3, 3, 3), 4, 2)
    + [group for s in range(3) for group in _groups(NEVER, (2, 2, 1), 7 + 3 * s, s)]
)
LAYOUTS = {
    "one_date": (ONE_DATE, False),
    "exit": (EXIT, False),
    "two_dates": (TWO_DATES, False),
    "sets": (SETS, True),
    "set_fallback": (SET_FALLBACK, True),
}


@pytest.mark.parametrize("name", LAYOUTS)
def test_standard_errors_and_degrees_of_freedom(name):
    """Horizons, a placebo lag and the delta."""
    rows, sets = LAYOUTS[name]
    data = _panel(rows)
    r, messages = _fit(data, sets=sets)
    assert not any("No standard error" in m for m in messages)
    results = {**r.event_study_effects, **r.placebo_event_study}
    for horizon in (1, 2, -1):
        se, df = _reference(data, [horizon], sets=sets)
        row = results[horizon]
        assert row["se"] == pytest.approx(se, rel=1e-8), horizon
        assert r.event_study_df[horizon] == pytest.approx(df, rel=1e-6), horizon
        half = stats.t.ppf(0.975, df) * se
        assert row["conf_int"][1] - row["effect"] == pytest.approx(half, rel=1e-6)
        assert row["p_value"] == pytest.approx(2 * stats.t.sf(abs(row["effect"] / se), df))
    weights = [r.cost_benefit_delta["weights"][h] for h in (1, 2)]
    se, df = _reference(data, [1, 2], weights, sets)
    assert r.se == pytest.approx(se, rel=1e-8)
    assert r.conf_int[1] - r.att == pytest.approx(stats.t.ppf(0.975, df) * se, rel=1e-6)


def _random_panel(seed):
    """Sets, adoption dates and PSUs at random; most PSUs hold one set, and
    PSUs change within groups in three of four panels."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(12, 25))
    state = rng.integers(0, 3, n)
    first = rng.choice([2, 3, 4, NEVER, NEVER], n)
    n_psu = int(rng.integers(5, 9))
    psu = np.where(rng.random(n) < 0.6, state, rng.integers(0, n_psu, n))
    data = _panel(list(zip(first, state, psu, np.full(n, 5))), seed=seed)
    moves = rng.random(len(data)) < rng.choice([0.0, 0.1, 0.3, 0.3])
    psu = np.where(moves, rng.integers(0, n_psu, len(data)), data["psu"])
    data["psu"] = pd.factorize(psu)[0]
    return data


@pytest.mark.parametrize("n_bootstrap", [0, 99])
@pytest.mark.parametrize("block", range(4))
def test_random_layouts_against_dense_centering(block, n_bootstrap):
    """The means over all sets reach periods in which a set has no score of
    its own, and the factor counts the shocks they bring in there. With a PSU
    alone in its cohort: from leaving out one PSU at a time, unless PSUs change
    within groups."""
    compared = withheld = left_out = 0
    for seed in range(100 * block, 100 * block + 15):
        data = _random_panel(seed)
        est = {"n_bootstrap": n_bootstrap, "seed": 1}
        r, _ = _fit(data, sets=True, est=est)
        for horizon in (1, 2, -1):
            row = {**r.event_study_effects, **r.placebo_event_study}[horizon]
            if not _coefficients(data, horizon, True)[1]:
                assert np.isnan(row["effect"])
                continue
            form = np.eye(data["psu"].max() + 1) if n_bootstrap else None
            se, df, share = _dense_reference(data, horizon, True, form)
            if share > 0 and (data.groupby("group")["psu"].nunique() == 1).all():
                se, df = _leave_one_out_reference(data, horizon, True, form)
                left_out += np.isfinite(se)
            elif share > 0.2:
                se = np.nan
            if np.isnan(se):
                assert np.isnan(row["se"])
                withheld += 1
                continue
            # The bootstrap has simulation error, but its interval has the df.
            assert row["se"] == pytest.approx(se, rel=0.35 if n_bootstrap else 1e-8), seed
            assert r.event_study_df[horizon] == pytest.approx(df, rel=1e-6), seed
            compared += 1
    assert compared >= 20 and withheld >= 1 and left_out >= (3 if block < 3 else 0)


@pytest.mark.parametrize("moves", [False, True])
def test_second_placebo_lag_uses_the_groups_of_the_second_horizon(moves):
    """Lag 2 of the adopters of period 3: groups that adopt at 4 are no
    controls, and an adopter and controls that leave after period 3 do not
    enter, although all are observed in the periods compared. All stay where
    PSUs change within groups, which needs a balanced panel."""
    leaves = 5 if moves else 3
    rows = _groups(3, (3, 2, 2, 2), 0, last=(5, 5, 5, leaves)) + _groups(4, (2, 2, 1), 4)
    rows += _groups(NEVER, (3, 2, 2, 2, 2), 6, last=(5, 5, 5, 5, leaves))
    data = _panel(rows)
    if moves:
        data.loc[(data["group"] == 0) & (data["period"] == 0), "psu"] = 6
    coef = _coefficients(data, -2, False)[0]
    first = data[data["treatment"] == 1].groupby("group")["period"].min()
    late = first.index[first == 4]
    last = data.groupby("group")["period"].max()
    assert not coef[late, 0].any() and not coef[last.index[last == 3]].any()
    r, messages = _fit(data)
    assert not any("No standard error" in m for m in messages)
    y = data.pivot(index="group", columns="period", values="outcome").fillna(0.0).to_numpy()
    for lag in (1, 2):
        coef, n, _, _ = _coefficients(data, -lag, False)
        se, df, share = _dense_reference(data, -lag, False)
        if not moves:
            assert (se, df) == pytest.approx(_reference(data, [-lag]), rel=1e-9)
        row = r.placebo_event_study[-lag]
        assert share == 0
        assert row["effect"] == pytest.approx((coef * y).sum() / n, rel=1e-9)
        assert row["se"] == pytest.approx(se, rel=1e-8)
        assert r.event_study_df[-lag] == pytest.approx(df, rel=1e-6)


def test_mean_over_all_sets_in_periods_without_a_score():
    """Set 1 adopts one period after set 0. Its controls lie in one PSU and use
    the mean over both sets, which has a score one period before their own."""
    rows = _groups(2, (2, 2), 0) + _groups(NEVER, (2, 2), 2)
    rows += _groups(3, (2, 2), 4, 1) + _groups(NEVER, (3,), 6, 1)
    data = _panel(rows)
    data.loc[(data["group"] == 0) & (data["period"] == 0), "psu"] = 1
    for n_bootstrap in (0, 999):
        r, _ = _fit(data, sets=True, est={"n_bootstrap": n_bootstrap, "seed": 1})
        form = np.eye(7) if n_bootstrap else None
        for horizon in (1, 2):
            se, df, share = _dense_reference(data, horizon, True, form)
            row = r.event_study_effects[horizon]
            assert share == 0
            assert row["se"] == pytest.approx(se, rel=0.08 if n_bootstrap else 1e-8)
            assert r.event_study_df[horizon] == pytest.approx(df, rel=1e-6)


@pytest.mark.parametrize("route", ["taylor", "jkn"])
def test_observed_stratum_with_large_scores(route):
    """Four sampled PSUs of one control each, beside a fully observed stratum
    of 18000 controls: that stratum is not in the variance, so its scores do
    not make the rest look like rounding error."""
    rows = _groups(NEVER, [1] * 4, 0) + _groups(3, [6, 6], 4) + _groups(NEVER, [9000, 9000], 6)
    data = _panel(rows, n_periods=4)
    data["stratum"] = (data["psu"] >= 4).astype(int)
    data["fpc"] = np.where(data["stratum"] == 0, 1e6, 4.0)
    design = SurveyDesign(weights="pw", strata="stratum", psu="psu", fpc="fpc")
    if route == "jkn":
        strata = np.repeat([0, 1], 4)
        same = strata[:, None] == strata
        data, design = _replicates(
            data,
            np.where(np.eye(8) > 0, 0.0, np.where(same, 4 / 3, 1.0)),
            replicate_method="JKn",
            replicate_strata=list(strata),
            replicate_rscales=list(np.where(strata == 0, 0.75 * (1 - 4e-6), 0.0)),
        )
    r, _ = _fit(data, L_max=1, design=design, est={"placebo": False})
    row = r.event_study_effects[1]
    assert r.survey_metadata.df_survey > 3
    assert r.event_study_df[1] == pytest.approx(3.0)
    assert row["p_value"] == pytest.approx(2 * stats.t.sf(row["effect"] / row["se"], 3))
    # Taking a multiple of the standard error as effect: 2.6 is not significant.
    assert stats.t.isf(0.025, r.event_study_df[1]) > 2.6


def test_bootstrap_delta_without_analytical_variance():
    """All PSUs observed: the analytical variance is zero, but the draws ignore
    the correction. The delta keeps its own degrees of freedom."""
    data = _panel(TWO_DATES)
    data["fpc"] = float(data["psu"].nunique())
    half = []
    for fpc in (None, "fpc"):
        design = SurveyDesign(weights="pw", psu="psu", fpc=fpc)
        r, _ = _fit(data, design=design, est={"n_bootstrap": 99, "seed": 1})
        half.append((r.conf_int[1] - r.att) / r.se)
    assert half[1] == pytest.approx(half[0])
    assert half[1] > stats.t.isf(0.025, r.survey_metadata.df_survey) + 0.1


def test_effects_outside_the_variance_have_no_inference():
    """Strata of one PSU that the variance leaves out."""
    data = _panel(TWO_DATES)
    data["stratum"] = data["psu"]
    r, _ = _fit(data, design=SurveyDesign(weights="pw", strata="stratum", psu="psu"))
    for row in (*r.event_study_effects.values(), *r.placebo_event_study.values()):
        assert np.isfinite(row["effect"]) and np.isnan(row["p_value"])


def test_strata():
    data = _panel(TWO_DATES)
    n = data["psu"].max() + 1
    strata = np.arange(n) % 2
    data["stratum"] = strata[data["psu"]]
    r, _ = _fit(data, design=SurveyDesign(weights="pw", strata="stratum", psu="psu"))
    for horizon in (1, 2):
        se, df = _reference(data, [horizon], strata=strata)
        assert r.event_study_effects[horizon]["se"] == pytest.approx(se, rel=1e-8)
        assert r.event_study_df[horizon] == pytest.approx(df, rel=1e-6)


def _replicates(data, factors, **design):
    names = [f"r{i}" for i in range(factors.shape[1])]
    data = pd.concat([data, pd.DataFrame(factors[data["psu"]], columns=names)], axis=1)
    return data, SurveyDesign(
        weights="pw", replicate_weights=names, combined_weights=False, **design
    )


# A stratum of 4 sampled PSUs beside one of 12, of which all were observed or
# 12 of 20.
@pytest.mark.parametrize("population", [12.0, 20.0])
@pytest.mark.parametrize("route", ["taylor", "jkn", "bootstrap"])
def test_finite_population_correction(route, population):
    """The degrees of freedom belong to the variance that is reported: with
    the correction for linearization and replicates, without it (and without
    strata) for the bootstrap, whose draws ignore both."""
    rows = [group for j in range(16) for group in _groups(3 if j % 2 else NEVER, [2 + j % 3], j)]
    data = _panel(rows)
    strata = np.r_[np.zeros(4, dtype=int), np.ones(12, dtype=int)]
    fpc = np.where(strata == 0, 1000.0, population)
    data["stratum"], data["fpc"] = strata[data["psu"]], fpc[data["psu"]]
    design = SurveyDesign(weights="pw", strata="stratum", psu="psu", fpc="fpc")
    form, est = _design_form(strata, fpc), None
    if route == "jkn":
        size = np.where(strata == 0, 4, 12)
        same = strata[:, None] == strata
        factors = np.where(np.eye(16) > 0, 0.0, np.where(same, size / (size - 1), 1.0))
        data, design = _replicates(
            data,
            factors,
            replicate_method="JKn",
            replicate_strata=list(strata),
            replicate_rscales=list((size - 1) / size * (1 - size / fpc)),
        )
    elif route == "bootstrap":
        form, est = np.eye(16), {"n_bootstrap": 199, "seed": 1}
    r, _ = _fit(data, design=design, est=est)
    for horizon in (1, 2, -1):
        row = {**r.event_study_effects, **r.placebo_event_study}[horizon]
        se, df = _reference(data, [horizon], strata=strata, form=form)
        if route != "bootstrap":
            assert row["se"] == pytest.approx(se, rel=1e-8)
        assert r.event_study_df[horizon] == pytest.approx(df, rel=1e-6)
        half = stats.t.ppf(0.975, df) * row["se"]
        assert row["conf_int"][1] - row["effect"] == pytest.approx(half, rel=1e-6)
    if route == "taylor" and population == 12:
        # The four sampled PSUs carry the whole variance.
        assert r.event_study_df[1] < 3.0


@pytest.mark.parametrize("lonely", ["remove", "certainty", "adjust"])
def test_strata_with_one_psu(lonely):
    data = _panel(TWO_DATES)
    strata = np.r_[0, 1, np.full(data["psu"].max() - 1, 2)]
    data["stratum"] = strata[data["psu"]]
    design = SurveyDesign(weights="pw", strata="stratum", psu="psu", lonely_psu=lonely)
    r, _ = _fit(data, design=design)
    form = _design_form(strata, lonely=lonely)
    for horizon in (1, 2, -1):
        row = {**r.event_study_effects, **r.placebo_event_study}[horizon]
        se, df = _reference(data, [horizon], strata=strata, form=form)
        assert row["se"] == pytest.approx(se, rel=1e-8)
        assert r.event_study_df[horizon] == pytest.approx(df, rel=1e-6)


def _dense(form):
    product = form.left @ form.right.T
    return np.diag(form.diagonal) + (
        product if isinstance(product, np.ndarray) else product.toarray()
    )


@pytest.mark.parametrize("lonely", ["remove", "certainty", "adjust"])
def test_quadratic_form_is_the_taylor_variance(lonely):
    """Also with PSUs of the design that hold no group of the fit."""
    from diff_diff.chaisemartin_dhaultfoeuille import _VarianceForm
    from diff_diff.survey import compute_survey_if_variance

    strata = np.repeat([0, 0, 0, 1, 1, 1, 1, 2, 3, 4], 2)
    data = pd.DataFrame({"h": strata, "psu": np.arange(20) // 2, "pw": 1.0})
    data["fpc"] = np.array([30.0, 4.0, 9.0, 9.0, 9.0])[strata]
    design = SurveyDesign(weights="pw", strata="h", psu="psu", fpc="fpc", lonely_psu=lonely)
    resolved = design.resolve(data)
    rows = np.flatnonzero(~np.isin(data["psu"], [1, 8]))
    codes = pd.factorize(data["psu"].to_numpy()[rows])[0]
    form = _dense(_VarianceForm.taylor(resolved, codes, rows))
    for seed in range(5):
        score = np.zeros(20)
        score[rows] = np.random.default_rng(seed).normal(size=len(rows))
        total = np.bincount(codes, weights=score[rows])
        assert total @ form @ total == pytest.approx(compute_survey_if_variance(score, resolved))


@pytest.mark.parametrize("mse", [True, False])
@pytest.mark.parametrize("method", ["JK1", "JKn", "BRR", "Fay", "SDR"])
def test_quadratic_form_is_the_replicate_variance(method, mse):
    """Up to a constant, for replicates with scales of their own, one of which
    is zero, and one replicate without weight."""
    from diff_diff.chaisemartin_dhaultfoeuille import _replicate_units
    from diff_diff.survey import compute_replicate_if_variance

    rng = np.random.default_rng(3)
    factors = rng.uniform(0.2, 1.8, size=(7, 9))
    factors[:, 4] = 0.0
    factors[3] = factors[2]
    options = {"JKn": {"replicate_strata": [0, 0, 0, 1, 1, 1, 2, 2, 2]}, "Fay": {"fay_rho": 0.3}}
    if method in ("JK1", "JKn"):
        options.setdefault(method, {})["replicate_rscales"] = [0.5, 1, 0, 2, 1, 3, 1, 0.1, 1]
    data = pd.DataFrame({"psu": np.repeat(np.arange(7), 3), "pw": rng.uniform(1, 2, size=21)})
    data, design = _replicates(
        data, factors, replicate_method=method, mse=mse, **options.get(method, {})
    )
    resolved = design.resolve(data)
    cell = data["psu"].to_numpy()
    unit, terms, _ = _replicate_units(
        resolved, np.arange(21), cell, np.asarray(resolved.weights, dtype=float)
    )
    assert unit[2] == unit[3] and len(set(unit)) == 6
    ratios = []
    for seed in range(4):
        score = np.random.default_rng(seed).normal(size=7)[cell] * resolved.weights
        total = np.bincount(unit[cell], weights=score)
        ratios.append(
            ((total @ terms) ** 2).sum() / compute_replicate_if_variance(score, resolved)[0]
        )
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-10)


def _rounded(x, digits):
    if digits == "float32":
        return x.astype(np.float32).astype(float)
    return np.array([float(f"%.{digits}g" % v) for v in x.ravel()]).reshape(x.shape)


@pytest.mark.parametrize("method", ["JK1", "Fay"])
def test_rounded_replicate_weights_keep_the_psus(method):
    """Replicate weights are published with few digits: rounding does not turn
    the groups of a PSU, whose weights differ, into PSUs of their own."""
    data = _panel(_groups(3, (6, 3, 4, 2, 5, 4), 0) + _groups(NEVER, (5, 4, 3, 6, 2, 4), 6))
    if method == "JK1":
        factors, options = np.where(np.eye(12) > 0, 0, 12 / 11), {}
    else:
        half = [[(-1) ** bin(i & j).count("1") for j in range(16)] for i in range(1, 13)]
        factors, options = 1 + 0.7 * np.array(half), {"fay_rho": 0.3}
    names = [f"r{i}" for i in range(factors.shape[1])]
    weights = np.random.default_rng(1).uniform(0.5, 20, data["group"].max() + 1)[data["group"]]
    replicates = weights[:, None] * factors[data["psu"]]
    design = SurveyDesign(weights="pw", replicate_weights=names, replicate_method=method, **options)

    def fit(full, columns):
        columns = pd.DataFrame(columns, columns=names)
        r, _ = _fit(pd.concat([data.assign(pw=full), columns], axis=1), design=design)
        return r

    exact = fit(weights, replicates)
    if method == "JK1":
        assert exact.event_study_effects[1]["se"] == pytest.approx(
            _fit(data.assign(pw=weights))[0].event_study_effects[1]["se"], rel=1e-8
        )
    for digits in (4, 5, 6, 8, "float32"):
        r = fit(_rounded(weights, digits), _rounded(replicates, digits))
        error = 1e-3 if digits == 4 else 1e-4
        assert r.event_study_df == pytest.approx(exact.event_study_df, rel=error)
        for h in (1, 2):
            se = exact.event_study_effects[h]["se"]
            assert r.event_study_effects[h]["se"] == pytest.approx(se, rel=error), (digits, h)


def _units(factors):
    from diff_diff.chaisemartin_dhaultfoeuille import _replicate_units

    n = len(factors)
    data, design = _replicates(
        pd.DataFrame({"psu": np.arange(n), "pw": 1.0}), np.asarray(factors), replicate_method="JK1"
    )
    unit, terms, _ = _replicate_units(design.resolve(data), np.arange(n), np.arange(n), np.ones(n))
    return unit, terms[unit]


def test_replicate_units_agree_in_every_replicate():
    """A difference above 0.1% in one replicate separates two groups, also when
    a third one, which differs elsewhere, lies between them there. A third one
    that agrees with both in every replicate links them."""
    same = [1.0, 0.5, 2.0]
    apart = [same, [1.0015, 0.5, 2.0]]
    assert len(set(_units(apart)[0])) == 2
    assert len(set(_units(apart + [[1.0008, 0.6, 2.0]])[0])) == 3
    assert len(set(_units(apart + [[1.0008, 0.5, 2.0]])[0])) == 1
    assert len(set(_units([same, [1.0009, 0.5, 2.0]])[0])) == 1


@pytest.mark.parametrize("factor", [0.999, 1 / 0.999])
def test_a_difference_of_exactly_the_tolerance_does_not_depend_on_row_order(factor):
    """The rounding of a cell's weighted sums, which depends on the order of its
    rows, does not decide whether 0.999 and 1 agree."""
    from itertools import permutations

    from diff_diff.chaisemartin_dhaultfoeuille import _replicate_units

    cell = np.repeat([0, 1], 4)
    for order in permutations([0.1, 0.2, 0.3, 1.0]):
        w = np.tile(order, 2)
        reps = np.array([[factor, 2.0], [1.0, 2.0]])
        data, design = _replicates(
            pd.DataFrame({"psu": cell, "pw": w}), reps, replicate_method="JK1"
        )
        unit, _, _ = _replicate_units(design.resolve(data), np.arange(8), cell, w)
        assert unit[0] == unit[1], order


@pytest.mark.parametrize("seed", range(5))
def test_replicate_units_do_not_depend_on_the_order(seed):
    """Close factors with many links; the units are the connected components
    of the groups that agree."""
    from scipy.sparse.csgraph import connected_components

    rng = np.random.default_rng(seed)
    factors = rng.choice([0.5, 1.0], (60, 3)) * (1 + 6e-3 * rng.random((60, 3)))
    larger = np.maximum(factors[:, None], factors)
    agree = (np.abs(factors[:, None] - factors) <= 1e-3 * larger).all(axis=2)
    n_units, expected = connected_components(agree)
    assert 5 < n_units < 60
    unit, terms = _units(factors)
    assert len(set(zip(unit, expected))) == n_units == len(set(unit))
    order = rng.permutation(60)
    shuffled, shuffled_terms = _units(factors[order])
    assert len(set(zip(shuffled, expected[order]))) == n_units == len(set(shuffled))
    np.testing.assert_allclose(shuffled_terms, terms[order], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("power, last", [(0, 0), (48, 0), (60, 0), (600, 0), (400, 34), (400, 292)])
def test_scale_of_a_replicate_outside_the_effect(power, last):
    """The last replicate moves only two always-treated groups, so its scale
    and factors are irrelevant to every effect. Four comparison PSUs share one replicate and
    differ by 1/256 in others: they stay four PSUs."""
    data = _panel(_groups(2, [1] * 5, 0) + _groups(NEVER, [1] * 5, 5), n_periods=4)
    always = data[data["group"] < 2].assign(treatment=1)
    always[["group", "psu"]] += 10
    always["pw"] = 2.0**-last
    data = pd.concat([data, always], ignore_index=True)
    # Balanced 24-column deviation (mean total weight equals full weight):
    # cols 0..10 (+d) and 11..21 (-d) with scale 0.45 each give 0.9 * d @ d.T;
    # col 22 (-0.2 on PSUs 0..9, scale 0.9) cancels col 23's +2.0 excess weight
    # while lying in the null space of centered contrast scores; col 23 moves
    # only the always-treated PSUs 10..11 with scale 2**power.
    d = np.zeros((10, 11))
    d[:6, :6] = np.eye(6)
    d[6:10, 6] = 1.0
    d[6:10, 7:11] = np.eye(4) / 256
    deviation = np.zeros((12, 24))
    deviation[:10, :11] = d
    deviation[:10, 11:22] = -d
    deviation[:10, 22] = -0.2
    deviation[10:, 23] = 2.0**last
    scales = np.r_[np.full(22, 0.45), 0.9, 2.0**power]
    with_factors, design = _replicates(
        data,
        1 + deviation,
        replicate_method="JK1",
        replicate_rscales=list(scales),
        mse=True,
    )
    r, messages = _fit(with_factors, L_max=1, design=design)
    assert not any("No standard error" in m for m in messages)
    form = 0.9 * d @ d.T
    se, df = _reference(data[data["psu"] < 10], [1], form=form)
    row = r.event_study_effects[1]
    half = stats.t.ppf(0.975, df) * se
    assert row["se"] == pytest.approx(se, rel=1e-8)
    assert r.event_study_df[1] == pytest.approx(df, rel=1e-6)
    assert row["conf_int"][1] - row["effect"] == pytest.approx(half, rel=1e-6)
    assert row["p_value"] == pytest.approx(2 * stats.t.sf(abs(row["effect"] / se), df))


@pytest.mark.parametrize("mse", [True, False])
@pytest.mark.parametrize("common", [1.0, 3.0])
@pytest.mark.parametrize("method", ["SDR", "JK1"])
def test_a_unit_drawn_with_certainty_with_unbalanced_replicates(method, common, mse):
    """Unit 0 has the same factor in every replicate; the replicates' total weight is
    not that of the full weights on average, so the factor is not 1 on their scale."""
    options = {"replicate_method": method, "mse": mse}
    if method == "SDR":
        row = hadamard(16)[:12]
        factors = np.vstack([np.ones(16), 1 + 2**-1.5 * (row[:11] - row[1:])])
        weights = np.r_[5.0, 1.0, 2.0, np.tile([5.0, 1.0, 2.0], 3)]
    else:  # the replicate without the largest sampled unit does not count
        factors = np.vstack([np.ones(3), 1.5 * (1 - np.eye(3))])
        weights = np.array([2.0, 1.0, 1.0, 3.0])
        options["replicate_rscales"] = [2 / 3, 2 / 3, 0]
    n, columns = len(weights), [f"r{j}" for j in range(factors.shape[1])]
    data = pd.DataFrame(common * factors * weights[:, None], columns=columns).assign(pw=weights)
    design = SurveyDesign(weights="pw", replicate_weights=columns, **options).resolve(data)
    assert _replicate_scale_of_weights(design) != pytest.approx(common, abs=1e-2)
    codes = _replicate_group_psus(design, np.arange(n), np.arange(n), weights, n)
    assert codes[0] == -1
    assert (codes[1:3] >= 0).all() and codes[1] != codes[2]


@pytest.mark.parametrize("common", [1.0, 3.0])
@pytest.mark.parametrize("own", ["deleted", "empty", "none"])
def test_a_sampled_unit_with_the_same_factor_in_the_replicates_that_count(own, common):
    """Its own replicate has scale zero, with or without weights, or is missing. The
    replicates have equal totals, so the full sample's factor is 1. By hand: the scores
    without one PSU are -0.5, -0.5, 0.25 and 0.25."""
    data = _panel([(1, 0, 0, 5), (2, 0, 1, 5), (NEVER, 0, 2, 5), (NEVER, 0, 3, 5)], n_periods=4)
    data["outcome"] = np.where((data["group"] == 1) & (data["period"] >= 1), 3.0, 0.0)
    factors, scales, expected = 4 / 3 * (1 - np.eye(4)), [0.75, 0.75, 0.75, 0], 0.75
    if own == "empty":
        factors[:, 3] = 0.0
    elif own == "none":
        factors = np.vstack([1.75 * (1 - np.eye(3)), np.full(3, 0.5)])
        scales = [2 / 3] * 3
        expected = np.sqrt(2 / 3 * (((factors - 1).T @ [-0.5, -0.5, 0.25, 0.25]) ** 2).sum())
    columns = [f"r{j}" for j in range(factors.shape[1])]
    values = common * factors[data["psu"]]
    data = pd.concat([data, pd.DataFrame(values, columns=columns)], axis=1)
    design = SurveyDesign(
        weights="pw",
        replicate_weights=columns,
        replicate_method="JK1",
        replicate_rscales=scales,
        mse=True,
    )
    r, _ = _fit(data, L_max=1, design=design)
    assert r.event_study_effects[1]["se"] == pytest.approx(expected, rel=1e-8)
    groups, ones = np.arange(4), np.ones(4)
    resolved = design.resolve(data.groupby("group", as_index=False).first())
    codes = _replicate_group_psus(resolved, groups, groups, ones, 4)
    assert (codes >= 0).all() and len(set(codes)) == 4


@pytest.mark.parametrize("combined", [True, False])
def test_a_replicate_without_analysis_weight_does_not_choose_the_center(combined):
    """The last replicate has a positive factor only where the full weight is zero. As
    combined weights it is empty; as factors it has to count as empty too."""
    factors = np.array([[0, 1.5, 1.75], [2, 0, 1.75], [1.75, 1.75, 0], [0.5] * 3, [0, 0, 0]])
    factors = np.column_stack([factors, [0, 0, 0, 0, 1.0]])
    weights = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    columns = [f"r{j}" for j in range(4)]
    values = factors * weights[:, None] if combined else factors
    data = pd.DataFrame(values, columns=columns).assign(pw=weights)
    design = SurveyDesign(
        weights="pw",
        replicate_weights=columns,
        replicate_method="JK1",
        replicate_rscales=[2 / 3, 2 / 3, 2 / 3, 0],
        combined_weights=combined,
        mse=True,
    ).resolve(data)
    rows = np.arange(4)
    codes = _replicate_group_psus(design, rows, rows, weights, 4)
    assert codes[3] == -1 and len(set(codes[:3])) == 3 and (codes[:3] >= 0).all()
    unit, deviations, _ = _replicate_units(design, rows, rows, weights[rows])
    moved = np.abs(deviations).max(axis=1)[unit]
    assert moved[3] == 0 and (moved[:3] > 0).all()


@pytest.mark.parametrize("method, last", [("SDR", None), ("JK1", 1.5), ("JK1", 4.0)])
def test_all_switchers_in_a_unit_drawn_with_certainty(method, last):
    """Like a PSU drawn with certainty under Taylor linearization, the unit does not
    count as the only one behind the effect, whatever the scale of the replicates."""
    options = {"replicate_method": method}
    if method == "SDR":
        row = hadamard(64)[:41]
        factors = np.vstack([np.ones(64), 1 + 2**-1.5 * (row[:-1] - row[1:])])
        weights = np.r_[3.0, np.tile([5.0, 1.0, 2.0, 1.0], 10)]
    else:
        factors = np.vstack([np.ones(3), 1.5 * (1 - np.eye(3))])
        weights = np.array([1.0, 0.5, 0.5, last])
        options["replicate_rscales"] = [2 / 3, 2 / 3, 0]
    psus = len(weights)
    data = _panel(_groups(2, [2], 0) + _groups(NEVER, [2] * (psus - 1), 1), n_periods=4)
    data["pw"] = weights[data["psu"]]

    def horizon(common, mse):
        columns = [f"r{j}" for j in range(factors.shape[1])]
        values = common * factors[data["psu"]] * data["pw"].to_numpy()[:, None]
        with_replicates = pd.concat([data, pd.DataFrame(values, columns=columns)], axis=1)
        design = SurveyDesign(weights="pw", replicate_weights=columns, mse=mse, **options)
        r, messages = _fit(with_replicates, L_max=1, design=design)
        assert not any("No standard error" in m for m in messages)
        return r.event_study_effects[1]["se"], r.event_study_df[1]

    se, df = horizon(1.0, True)
    assert np.isfinite([se, df]).all() and se > 0
    assert horizon(3.0, True) == pytest.approx((se, df), rel=1e-8)
    if method == "SDR":  # the two centers are close with many replicates
        assert horizon(1.0, False) == pytest.approx((se, df), rel=0.1)


def test_differences_below_the_tolerance_count_as_rounding():
    """The documented limit: four comparison PSUs that differ by 2^-12 only, in
    replicates with scales of 2^24, count as one. The degrees of freedom are
    those of one PSU and the standard error is off, without a warning."""
    data = _panel(_groups(2, [1] * 5, 0) + _groups(NEVER, [1] * 5, 5), n_periods=4)
    deviation = np.zeros((10, 11))
    deviation[:6, :6] = np.eye(6)
    deviation[6:, 6] = 1.0
    deviation[6:, 7:] = np.eye(4) * 2.0**-12
    scales = 0.9 * np.r_[np.ones(7), np.full(4, 2.0**24)]
    with_factors, design = _replicates(
        data, 1 + deviation, replicate_method="JK1", replicate_rscales=list(scales), mse=True
    )
    r, messages = _fit(with_factors, L_max=1, design=design)
    assert not any("No standard error" in m for m in messages)
    distinct, _ = _reference(data, [1], form=(deviation * scales) @ deviation.T)
    # One PSU, with the midpoint of the factors.
    merged = np.vstack([deviation[:6], np.r_[np.zeros(6), 1.0, np.full(4, 2.0**-13)]])
    _, df = _reference(
        data.assign(psu=data["psu"].clip(upper=6)), [1], form=(merged * scales) @ merged.T
    )
    assert r.event_study_df[1] == pytest.approx(df, rel=1e-6)
    assert abs(r.se / distinct - 1) > 0.1


@pytest.mark.parametrize("scale", [1e-150, 1e-80, 1.0, 1e80, 1e150])
def test_common_scale_of_the_replicate_factors(scale):
    """Eight PSUs of one group, four per arm: 6 degrees of freedom and the same
    SE whatever the common scale of the replicate factors, although the traces
    take their fourth power."""
    data = _panel(_groups(3, [1] * 4, 0) + _groups(NEVER, [1] * 4, 4))
    jackknife = np.where(np.eye(8) > 0, 0, 8 / 7)
    plain, _ = _fit(data, L_max=1, design=SurveyDesign(weights="pw", psu="psu"))
    scaled, design = _replicates(data, scale * jackknife, replicate_method="JK1", mse=False)
    r, messages = _fit(scaled, L_max=1, design=design)
    assert not any("No standard error" in m for m in messages)
    assert r.event_study_df == pytest.approx({1: 6, -1: 6}, rel=1e-9)
    assert r.se == pytest.approx(plain.se, rel=1e-10)


def test_traces_of_a_replicate_form():
    """One replicate per PSU: the traces from the replicate deviations are
    those of the explicit matrix, here ``I - 1/n`` with either storage."""
    from scipy import sparse

    module = chaisemartin_dhaultfoeuille
    rng = np.random.default_rng(0)
    n = 40
    unit = rng.integers(0, n, size=(120, 1))
    unit[:n, 0] = np.arange(n)
    ids = np.arange(120) % 5
    coef = rng.normal(size=(120, 6))
    parts = [(coef, module._VarianceCohorts(ids, np.zeros(120, dtype=int)))]
    centering = np.eye(n) - 1 / n
    zero = np.zeros(n)
    dense, thin = (
        module._satterthwaite_df(parts, unit, module._VarianceForm(zero, x, x))
        for x in (centering, sparse.csr_matrix(centering))
    )
    assert 5 < dense < n
    assert dense == pytest.approx(thin, rel=1e-10)


def test_unknown_degrees_of_freedom_give_no_interval():
    """The comparison PSUs differ by 2^-20 only, with scales of 2^40, and count
    as one PSU: the variance of that arm is lost. The design's degrees of
    freedom must not stand in for the effect's, neither in the rows nor in
    HonestDiD, at fit time or afterwards."""
    data = _panel(_groups(3, [2] * 6, 0) + _groups(NEVER, [2] * 6, 6))
    data["outcome"] += 3 * data["treatment"]
    small = np.arange(12) >= 6
    data, design = _replicates(
        data,
        1 + np.where(np.eye(12) > 0, -1.0, 1 / 11) * np.where(small, 2.0**-20, 1.0),
        replicate_method="JK1",
        replicate_rscales=list(11 / 12 * np.where(small, 2.0**40, 1.0)),
    )
    r, messages = _fit(data, design=design, honest_did=True)
    assert np.isfinite(r.att) and r.survey_metadata.df_survey > 0
    for row in [*r.event_study_effects.values(), *r.placebo_event_study.values()]:
        assert np.isfinite(row["effect"])
        assert_nan_inference(row)
    assert_nan_inference(dict(se=r.se, t_stat=r.t_stat, p_value=r.p_value, conf_int=r.conf_int))
    assert r.event_study_df == {}
    (hit,) = [m for m in messages if m.startswith("No standard error")]
    assert "horizon 1" in hit and "placebo lag 1" in hit
    assert r.honest_did_results is None
    with pytest.raises(ValueError, match="finite SEs"):
        compute_honest_did(r)


def _finite_intervals(value, path=""):
    """Paths of the rows in a nested dict with a finite interval, pointwise or
    simultaneous."""
    if not isinstance(value, dict):
        return set()
    hits = {
        path
        for key in ("conf_int", "cband_conf_int")
        if value.get(key) is not None and np.isfinite(value[key]).any()
    }
    return hits.union(*(_finite_intervals(v, f"{path}/{k}") for k, v in value.items()))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("route", ["taylor", "replicate", "bootstrap"])
@pytest.mark.parametrize("unknown", [1, 2, -1, "all"])
def test_unknown_degrees_of_freedom_reach_every_consumer(monkeypatch, route, unknown):
    """An effect with unknown degrees of freedom has no finite interval in any
    result that uses it, on every variance route. The other effects keep
    theirs."""
    set_df = chaisemartin_dhaultfoeuille._SurveyEffects._set_df

    def forget(self, name, *parts):
        set_df(self, name, *parts)
        if unknown == "all" or unknown in (name, name[1] if isinstance(name, tuple) else None):
            self.df[name] = np.nan

    monkeypatch.setattr(chaisemartin_dhaultfoeuille._SurveyEffects, "_set_df", forget)
    data = _panel(
        [(first, j % 2, j, 5) for j in range(12) for first in (3, 3, 4, NEVER, NEVER, NEVER)]
    )
    data["outcome"] += 2 * data["treatment"]
    design, est = None, {}
    if route == "replicate":
        data, design = _replicates(
            data, np.where(np.eye(12) > 0, 0, 12 / 11), replicate_method="JK1"
        )
    elif route == "bootstrap":
        est = {"n_bootstrap": 99, "seed": 1}
    lost = {1, 2, -1, -2} if unknown == "all" else {unknown}

    r, messages = _fit(data, design=design, est=est, honest_did=True)
    assert any(m.startswith("No standard error") for m in messages)
    assert set(r.event_study_df) == {1, 2, -1, -2} - lost
    rows = {**r.event_study_effects, **r.placebo_event_study}
    assert _finite_intervals(rows) == {f"/{h}" for h in rows if h not in lost}
    assert _finite_intervals(r.normalized_effects) == {f"/{h}" for h in (1, 2) if h not in lost}
    # A band needs two horizons.
    banded = {h for h in (1, 2) if "cband_conf_int" in rows[h]}
    assert banded == ({1, 2} if route == "bootstrap" and unknown == -1 else set())
    assert np.isnan(r.conf_int).all() == (unknown == "all")
    if route == "bootstrap":
        b = r.bootstrap_results
        for h, ci in b.event_study_cis.items():
            assert np.isnan(ci).all() == (h in lost)
        for lag, ci in b.placebo_horizon_cis.items():
            assert np.isnan(ci).all() == (-lag in lost)
        for ci in (b.overall_ci, b.joiners_ci):
            assert np.isnan(ci).all() == (unknown == "all")

    container = r.aggregate("event_study")
    for h, df, low in zip(container.event_time, container.df, container.conf_int_lower):
        if h != 0:
            assert np.isfinite(df) == np.isfinite(low) == (h not in lost)
    assert np.isfinite(r.aggregate("simple").df[0]) == (unknown != "all")
    headline = BusinessReport(r, alpha=0.05).to_dict()["headline"]
    assert np.isfinite(headline["ci_lower"]) == (unknown != "all")
    report = DiagnosticReport(r).to_dict()
    assert (report["parallel_trends"]["verdict"] == "inconclusive") == (unknown in (-1, "all"))
    # HonestDiD needs horizon 1 and lag 1; without horizon 2 it averages one.
    if unknown == 2:
        assert r.honest_did_results.post_periods_used == [1]
        assert np.isfinite(compute_honest_did(r).ci_lb)
    else:
        assert r.honest_did_results is None
        assert report["sensitivity"]["status"] == "error"
        for entry in (compute_honest_did, HonestDiD().sensitivity_analysis):
            with pytest.raises(ValueError, match="finite.SE"):
                entry(r)

    # Cumulated effects need every horizon up to theirs.
    kept = {f"/{h}" for h in (1, 2) if not lost & set(range(1, h + 1))}
    linear, _ = _fit(data, design=design, est=est, trends_linear=True)
    assert _finite_intervals(linear.linear_trends_effects) == kept
    if route != "bootstrap":
        paths, _ = _fit(data, design=design, est={"by_path": 1}, trends_linear=True)
        (path,) = paths.path_effects
        horizons = paths.path_effects[path]["horizons"]
        assert _finite_intervals(horizons) == {f"/{h}" for h in (1, 2) if h not in lost}
        assert _finite_intervals(paths.path_cumulated_event_study[path]) == kept


def test_results_without_degrees_of_freedom_per_row_use_the_design():
    """``None`` (no map: results of earlier versions) is not an empty map."""
    data = _panel(_groups(3, [2] * 6, 0) + _groups(NEVER, [2] * 6, 6))
    r, _ = _fit(data)
    r.event_study_df = None
    legacy = compute_honest_did(r)
    assert legacy.df_survey == r.survey_metadata.df_survey
    assert np.isfinite(legacy.ci_lb)
    r.event_study_df = {}
    unknown = compute_honest_did(r)
    assert np.isnan(unknown.ci_lb) and np.isnan(unknown.ci_ub)


@pytest.mark.parametrize("alpha", [0.05, 0.1])
@pytest.mark.parametrize("cell_psus", [False, True])
def test_band_is_bonferroni_over_the_horizons_with_inference(cell_psus, alpha):
    """Horizons 1 and 2 have different degrees of freedom. Horizon 3 is reached
    by two groups in one PSU and withheld, so the band counts two horizons:
    the t quantile at ``1 - alpha / 4`` with the smaller degrees of freedom."""
    rows = _groups(3, [4] * 10, 0, last=4) + _groups(4, [2], 10, last=6)
    data = _panel(rows + _groups(NEVER, [2] * 8, 11, last=6), n_periods=7)
    if cell_psus:
        # One group of the first PSU moves to the second in the last period.
        data.loc[(data["group"] == 0) & (data["period"] == 4), "psu"] = 1
    est = {"n_bootstrap": 199, "seed": 1, "alpha": alpha}
    r, messages = _fit(data, L_max=3, est=est)
    assert any(m.startswith("No standard error for") and "horizon 3" in m for m in messages)
    rows = r.event_study_effects
    assert np.isnan(rows[3]["se"]) and "cband_conf_int" not in rows[3]
    dfs = [r.event_study_df[h] for h in (1, 2)]
    assert abs(dfs[0] - dfs[1]) > 0.5
    crit = stats.t.ppf(1 - alpha / 4, min(dfs))
    assert r.sup_t_bands == {
        "crit_value": pytest.approx(crit, rel=1e-12),
        "alpha": alpha,
        "n_bootstrap": 199,
        "method": "bonferroni",
    }
    assert r.bootstrap_results.cband_crit_value == r.sup_t_bands["crit_value"]
    assert r.aggregate("event_study").cband_crit_value == r.sup_t_bands["crit_value"]
    assert f"Bonferroni critical value: {crit:.4f}" in r.summary()
    assert "Sup-t" not in r.summary()
    for h in (1, 2):
        low, high = rows[h]["cband_conf_int"]
        np.testing.assert_allclose(
            [low, high], rows[h]["effect"] + np.array([-crit, crit]) * rows[h]["se"]
        )
        assert low < rows[h]["conf_int"][0] and high > rows[h]["conf_int"][1]


@pytest.mark.parametrize("method", ["smoothness", "relative_magnitude", "combined"])
def test_honest_bounds_per_horizon_skip_a_withheld_horizon(method):
    """The design of the test above, without the bootstrap: horizon 3 has no standard error."""
    rows = _groups(3, [4] * 10, 0, last=4) + _groups(4, [2], 10, last=6)
    data = _panel(rows + _groups(NEVER, [2] * 8, 11, last=6), n_periods=7)
    data.loc[(data["group"] == 0) & (data["period"] == 4), "psu"] = 1
    r, _ = _fit(data, L_max=3)
    assert np.isnan(r.event_study_effects[3]["se"])
    assert r.event_study_df[1] != r.event_study_df[2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = HonestDiD(method=method, M=0.5).fit(r, event_study=True)
        alone = [HonestDiD(method=method, M=0.5, l_vec=row).fit(r) for row in np.eye(2)]
    assert got.post_periods_used == [1, 2] and list(got.event_study_bounds) == [1, 2]
    for horizon, expected in zip((1, 2), alone):
        bounds = got.event_study_bounds[horizon]
        values = [bounds[k] for k in ("lb", "ub", "ci_lb", "ci_ub")]
        assert np.isfinite(values).all()
        np.testing.assert_allclose(
            values, [expected.lb, expected.ub, expected.ci_lb, expected.ci_ub], rtol=1e-12
        )


def test_band_counts_all_horizons_with_inference():
    """Four horizons: ``alpha / 8``. Without an explicit PSU the groups are the
    PSUs, and the band is Bonferroni's as well."""
    data = _panel(_groups(3, [2] * 5, 0, last=6) + _groups(NEVER, [2] * 5, 5, last=6), n_periods=7)
    for design in (None, SurveyDesign(weights="pw")):
        r, _ = _fit(data, L_max=4, design=design, est={"n_bootstrap": 99, "seed": 1})
        df = min(r.event_study_df[h] for h in (1, 2, 3, 4))
        assert r.sup_t_bands["crit_value"] == pytest.approx(stats.t.isf(0.05 / 8, df))
        assert r.sup_t_bands["method"] == "bonferroni"


@pytest.mark.slow
def test_band_covers_all_horizons_with_three_comparison_psus():
    """200 adopters that differ in noise only and three comparison PSUs, which
    carry nearly all of the variance: two degrees of freedom. The quantile of
    the bootstrap maximum covered all four horizons in about 83% of draws."""
    data = _panel(
        [(3, 0, g, 6) for g in range(200)] + [(NEVER, 0, 200 + j, 6) for j in range(3)], n_periods=7
    )
    rng = np.random.default_rng(0)
    pointwise, joint = [], []
    for seed in range(300):
        data["outcome"] = rng.normal(size=len(data)) * np.where(data["psu"] < 200, 0.2, 1.0)
        est = {"n_bootstrap": 199, "seed": seed, "placebo": False}
        r, _ = _fit(data, L_max=4, est=est)
        rows = r.event_study_effects.values()
        pointwise.append([row["conf_int"][0] < 0 < row["conf_int"][1] for row in rows])
        joint.append(all(row["cband_conf_int"][0] < 0 < row["cband_conf_int"][1] for row in rows))
    assert np.mean(pointwise) > 0.93
    assert np.mean(joint) > 0.92


def test_recorded_degrees_of_freedom_without_inference():
    """Replicate weights of rank one: standard errors, but no degrees of
    freedom and no entry. A census: no variance, and an entry."""
    data = _panel(_groups(3, [2] * 6, 0) + _groups(NEVER, [2] * 6, 6))
    column = np.where(np.arange(12) % 3 == 0, 1.5, 0.75)
    replicates, design = _replicates(
        data, np.outer(column, np.linspace(0.2, 1, 12)), replicate_method="JK1"
    )
    rank_one, _ = _fit(replicates, design=design)
    census, _ = _fit(data.assign(fpc=12.0), design=SurveyDesign(weights="pw", psu="psu", fpc="fpc"))
    assert rank_one.event_study_df == {}
    assert census.event_study_df == pytest.approx({1: 11, 2: 11, -1: 11, -2: 11})
    for r, has_se in ((rank_one, True), (census, False)):
        for row in [*r.event_study_effects.values(), *r.placebo_event_study.values()]:
            assert np.isfinite(row["se"]) and (row["se"] > 0) == has_se
            assert np.isnan([row["t_stat"], row["p_value"], *row["conf_int"]]).all()


def test_no_recorded_degrees_of_freedom_without_an_estimate():
    """Adoption in the third of four periods: no group supports lag 2."""
    data = _panel(_groups(2, [2] * 4, 0) + _groups(NEVER, [2] * 4, 4), n_periods=4)
    r, _ = _fit(data)
    assert np.isnan(r.placebo_event_study[-2]["effect"])
    assert r.event_study_df == pytest.approx({1: 6, 2: 6, -1: 6})


def test_census_without_design_degrees_of_freedom():
    """Each PSU a stratum of its own, observed with certainty: SE zero, and
    neither the design nor a row has degrees of freedom."""
    data = _panel(_groups(3, [2] * 4, 0) + _groups(NEVER, [2] * 4, 4))
    design = SurveyDesign(weights="pw", psu="psu", strata="psu", lonely_psu="certainty")
    r, _ = _fit(data, design=design)
    assert r.event_study_effects[1]["se"] == 0
    assert_nan_inference({**r.event_study_effects[1], "se": np.nan})
    assert r.event_study_df == {}


def test_band_with_a_dominating_comparison_psu():
    """Ten PSUs of adopters against PSUs of 350,000 groups and one: nearly one
    degree of freedom, which the band uses as well."""
    data = _panel(_groups(3, [2] * 10, 0) + _groups(NEVER, [350_000, 1], 10), n_periods=5)
    r, messages = _fit(data, est={"n_bootstrap": 199, "seed": 1, "placebo": False})
    assert not [m for m in messages if m.startswith("No standard error")]
    for h, row in r.event_study_effects.items():
        assert 1 <= r.event_study_df[h] < 1.5
        low, high = row["conf_int"]
        assert high - low > 2 * stats.t.ppf(0.975, 1.5) * row["se"]
        assert row["cband_conf_int"][0] <= low and row["cband_conf_int"][1] >= high


@pytest.mark.parametrize("route", ["taylor", "replicate", "bootstrap"])
@pytest.mark.parametrize("dose", [-3, -4])
def test_no_horizon_with_positive_weight(route, dose):
    """Joiners 0 -> 1 -> dose and leavers 1 -> 0: the increments sum to 0 or
    -20, so there is no pooled delta. The horizons and the leavers' delta,
    (2 + 4) / 2, remain."""
    paths = [
        ([0, 0, 1] + [dose] * 3, [0, 0, 3, 1, 1, 1]),
        ([1, 1, 0, 0, 0, 0], [0, 0, -2] + [-4] * 3),
    ]
    paths += [([0] * 6, [0] * 6), ([1] * 6, [0] * 6)]
    noise = np.random.default_rng(0).normal(0, 0.001, (80, 6))
    data = pd.DataFrame(
        [
            dict(group=g, period=t, treatment=d[t], outcome=y[t] + noise[g, t], psu=g % 20, pw=1.0)
            for g in range(80)
            for d, y in [paths[g // 20]]
            for t in range(6)
        ]
    )
    design, n_bootstrap = SurveyDesign(weights="pw", psu="psu"), 0
    if route == "replicate":
        data, design = _replicates(
            data, np.where(np.eye(20) > 0, 0, 20 / 19), replicate_method="JK1"
        )
    elif route == "bootstrap":
        n_bootstrap = 49
    est = dict(placebo=False, drop_larger_lower=False, n_bootstrap=n_bootstrap, seed=1)
    r, _ = _fit(data, design=design, est=est)
    assert np.isnan(r.att)
    assert_nan_inference(dict(se=r.se, t_stat=r.t_stat, p_value=r.p_value, conf_int=r.conf_int))
    assert r.cost_benefit_delta["weights"] == {}
    assert r.cost_benefit_delta["delta_leavers"] == pytest.approx(3.0, abs=0.01)
    for h in (1, 2):
        assert r.event_study_effects[h]["effect"] == pytest.approx(2.5, abs=0.01)
        assert np.isfinite(r.event_study_effects[h]["conf_int"]).all()
        assert r.event_study_df[h] == pytest.approx(19)


def test_pooled_means_need_no_row_per_set_and_psu():
    """800 sets of one PSU: the sum of squares of their pooled mean is built
    once, not once per set."""
    n = 800
    ids = np.arange(2 * n) // 2
    cohorts = chaisemartin_dhaultfoeuille._VarianceCohorts(ids, np.zeros(2 * n, dtype=int))
    tracemalloc.start()
    try:
        factor = chaisemartin_dhaultfoeuille._psu_corrected_cohorts(
            np.ones((2 * n, 1)), cohorts, ids[:, None]
        ).factor
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # One PSU of n: 1 - 2 / n + 1 / n of the sum of squares is kept.
    np.testing.assert_allclose(factor, 1 / np.sqrt(1 - 1 / n), rtol=1e-12)
    assert peak < 10e6


@pytest.mark.parametrize("arms_share_psu", [True, False])
def test_equal_sets_of_one_psu_match_the_fit_without_sets(arms_share_psu):
    """Two sets with the same shares and one PSU per set, or per set and arm:
    the pooled mean gives the scores of the fit without sets, and so the same
    standard errors and degrees of freedom."""
    rows = [
        (first, s, 2 * s + (0 if arms_share_psu else first == NEVER), 5)
        for s in range(2)
        for first in [3] * 4 + [NEVER] * 4
    ]
    data = _panel(rows)
    data["psu"] = pd.factorize(data["psu"])[0]
    with_sets, _ = _fit(data, sets=True)
    without, _ = _fit(data)
    assert with_sets.att == pytest.approx(without.att)
    assert with_sets.se == pytest.approx(without.se, rel=1e-10)
    for horizon in (1, 2, -1):
        a, b = (
            {**r.event_study_effects, **r.placebo_event_study}[horizon]
            for r in (with_sets, without)
        )
        assert a["se"] == pytest.approx(b["se"], rel=1e-10)
        np.testing.assert_allclose(a["conf_int"], b["conf_int"], rtol=1e-8)


def test_equal_psus_give_the_usual_factor():
    """Five equal PSUs per arm: sqrt(5 / 4), and 8 degrees of freedom."""
    r, _ = _fit(_panel(_groups(3, [4] * 5, 0) + _groups(NEVER, [4] * 5, 5)), L_max=1)
    data = _panel(_groups(3, [4] * 5, 0) + _groups(NEVER, [4] * 5, 5))
    wide = data.pivot(index="group", columns="period", values="outcome")
    change = (wide[3] - wide[2]).groupby(data.groupby("group")["psu"].first()).mean()
    arms = change.to_numpy().reshape(2, 5)
    welch = np.sqrt((arms.var(axis=1, ddof=1) / 5).sum())
    # The Taylor variance adds 10 / 9 for the ten PSUs of the design.
    assert r.se == pytest.approx(np.sqrt(10 / 9) * welch, rel=1e-10)
    assert r.event_study_df[1] == pytest.approx(8.0)


@pytest.mark.parametrize("name", ["two_dates", "sets"])
def test_replicate_weights_and_bootstrap(name, ci_params):
    """JK1 equals linearization. The bootstrap changes the standard error only:
    same degrees of freedom, and intervals from them, not percentiles."""
    rows, sets = LAYOUTS[name]
    data = _panel(rows)
    taylor, _ = _fit(data, sets=sets)
    n = data["psu"].max() + 1
    names = [f"r{i}" for i in range(n)]
    factors = np.where(data["psu"].to_numpy()[:, None] == np.arange(n), 0.0, n / (n - 1))
    replicated = pd.concat([data, pd.DataFrame(factors, columns=names)], axis=1)
    design = SurveyDesign(weights="pw", replicate_weights=names, replicate_method="JK1")
    jk1, _ = _fit(replicated, design=design, sets=sets)
    n_boot = ci_params.bootstrap(999, min_n=199)
    boot, _ = _fit(data, sets=sets, est={"n_bootstrap": n_boot, "seed": 1})
    for h in (1, 2, -1):
        a, b, c = (
            {**r.event_study_effects, **r.placebo_event_study}[h] for r in (taylor, jk1, boot)
        )
        np.testing.assert_allclose([b["se"], *b["conf_int"]], [a["se"], *a["conf_int"]], rtol=1e-8)
        df = taylor.event_study_df[h]
        assert boot.event_study_df[h] == pytest.approx(df, rel=1e-10)
        assert c["se"] == pytest.approx(a["se"], rel=0.25)
        half = stats.t.ppf(0.975, df) * c["se"]
        np.testing.assert_allclose(c["conf_int"], [c["effect"] - half, c["effect"] + half])
    nested = boot.bootstrap_results
    assert "p-value and CI from the t distribution" in boot.summary()
    assert nested.event_study_cis[1] == boot.event_study_effects[1]["conf_int"]
    assert nested.overall_ci == boot.conf_int
    df = min(boot.event_study_df[h] for h in (1, 2))
    assert nested.cband_crit_value == pytest.approx(stats.t.ppf(1 - 0.05 / 4, df))
    row = boot.event_study_effects[2]
    width = nested.cband_crit_value * row["se"]
    np.testing.assert_allclose(
        row["cband_conf_int"], [row["effect"] - width, row["effect"] + width]
    )


def test_shocks_that_cancel_within_psus():
    """Three switchers and three comparison groups in each PSU: only the noise
    of the groups reaches the PSU totals, equally in all of them, and the
    design's degrees of freedom apply."""
    rows = [g for j in range(20) for g in _groups(3, [3], j) + _groups(NEVER, [3], j)]
    data = _panel(rows)
    data["stratum"] = data["psu"] // 2
    for strata, df in ((None, 19.0), ("stratum", 10.0)):
        r, _ = _fit(data, design=SurveyDesign(weights="pw", psu="psu", strata=strata))
        assert r.event_study_df == pytest.approx({1: df, 2: df, -1: df, -2: df})


def test_shocks_that_nearly_cancel_within_psus():
    """The same with one group moved to the other arm. Without group noise,
    the shock to its PSU alone would decide the degrees of freedom (1.1)."""
    rows = _groups(3, [4] + [3] * 19, 0) + _groups(NEVER, [2] + [3] * 19, 0)
    data = _panel(rows)
    r, _ = _fit(data)
    for horizon in (1, 2):
        se, df = _reference(data, [horizon])
        assert r.event_study_effects[horizon]["se"] == pytest.approx(se, rel=1e-8)
        assert r.event_study_df[horizon] == pytest.approx(df, rel=1e-6)
        assert 18.5 < df < 19


@pytest.mark.parametrize("late, withheld", [(2, False), (5, True)])
def test_small_cohort_in_one_psu_among_balanced_psus(late, withheld):
    """Three adopters at period 2 and three controls in each of 20 PSUs, and
    ``late`` adopters at period 4 in one PSU. The other shocks nearly cancel,
    so the share of the late cohort depends on the noise of the groups."""
    rows = _groups(2, [3] * 20, 0) + _groups(NEVER, [3] * 20, 0) + _groups(4, [late], 0)
    data, est = _panel(rows), {"placebo": False}
    r, messages = _fit(data, L_max=1, est=est)
    assert not any(m.startswith("No standard error for") for m in messages)
    se, df = _leave_one_out_reference(data, 1, False, None)
    assert r.event_study_effects[1]["se"] == pytest.approx(se, rel=1e-8)
    assert r.event_study_df[1] == pytest.approx(df, rel=1e-6)

    r, messages = _fit(_one_group_changes_psu(data), L_max=1, est=est)
    w, v = 60 / (60 + late), late / 60
    lost = (late**2 + late) * (w**2 + 1)
    kept = 20 * ((3 - 3 * w) ** 2 + (3 * v) ** 2) + 60 * (1 + w**2 + v**2)
    share = lost / (lost + kept)
    assert (share > 0.2) == withheld
    hits = [m for m in messages if m.startswith("No standard error for")]
    assert len(hits) == withheld and np.isnan(r.p_value) == withheld
    if withheld:
        assert f"horizon 1 ({share:.0%})" in hits[0]
    else:
        assert r.event_study_df[1] == pytest.approx(19.0, abs=0.1)


def test_paths_and_did_m():
    """With one adoption date, the only path, DID_M and DID_+ are DID_1."""
    data = _panel(ONE_DATE)
    r, _ = _fit(data, L_max=1, est={"by_path": 1})
    se, df = _reference(data, [1])
    half = stats.t.ppf(0.975, df) * se
    path = r.path_effects[(0, 1)]["horizons"][1]
    m, _ = _fit(data, L_max=None)
    rows = [path, {"se": m.se, "conf_int": m.conf_int, "effect": m.att}]
    rows.append({"se": m.joiners_se, "conf_int": m.joiners_conf_int, "effect": m.joiners_att})
    for row in rows:
        assert row["se"] == pytest.approx(se, rel=1e-8)
        assert row["conf_int"][1] - row["effect"] == pytest.approx(half, rel=1e-6)
    lag = r.path_placebo_event_study[(0, 1)][-1]
    assert lag["se"] == pytest.approx(_reference(data, [-1])[0], rel=1e-8)


@pytest.mark.parametrize("n_large, withheld", [(4, False), (5, True)])
def test_withheld_above_twenty_percent(n_large, withheld):
    """Two adoption dates; the ``n_large`` adopters of the later one share a
    PSU. Horizon 1 weighs each by 1 / N, so the shock to their PSU counts
    ``n_large ** 2`` and their own noise ``n_large``. The 40 adopters and 40
    controls in PSUs of their own count twice, for shock and noise. The rule
    holds where PSUs change within groups; elsewhere the SE comes from leaving
    out one PSU at a time."""
    early, late, never = 40, n_large, 40
    rows = _groups(2, [1] * early, 0) + _groups(4, [late], early)
    data = _panel(rows + _groups(NEVER, [1] * never, early + 1))
    r, messages = _fit(data, L_max=1, est={"placebo": False})
    assert r.se > 0 and not any(m.startswith("No standard error for") for m in messages)
    r, messages = _fit(_one_group_changes_psu(data), L_max=1, est={"placebo": False})
    # Later adopters: controls at period 2, adopters at period 4.
    w = early / (late + never)
    lost = (late**2 + late) * (w**2 + 1)
    kept = 2 * (early + never * w**2 + never * (late / never) ** 2)
    share = lost / (lost + kept)
    assert (share > 0.2) == withheld
    hits = [m for m in messages if m.startswith("No standard error for")]
    assert len(hits) == withheld and np.isnan(r.se) == withheld
    if withheld:
        assert f"horizon 1 ({share:.0%})" in hits[0]
        assert np.isfinite(r.att) and np.isnan(r.p_value) and np.isnan(r.conf_int).all()


@pytest.mark.parametrize("census", ["late", "early"])
def test_omitted_share_follows_the_reported_variance(census):
    """The late cohort lies in one PSU, in the first of two strata. When all
    PSUs of a stratum are observed, it has no sampling variance: the late
    cohort's PSU then omits nothing, or the other cohorts of the second
    stratum keep nothing. The share counts where PSUs change within groups."""
    rows = _groups(4, [4], 0)
    for j in range(20):
        rows += _groups(2 if j % 2 else NEVER, [3], j + 1)
    data = _one_group_changes_psu(_panel(rows))
    stratum = np.r_[0, np.repeat([0, 1], [2, 18])]
    size = np.bincount(stratum).astype(float)
    population = np.where(np.arange(2) == (0 if census == "late" else 1), size, 1e9)
    data["stratum"], data["fpc"] = stratum[data["psu"]], population[stratum[data["psu"]]]
    est = {"placebo": False}
    _, plain = _fit(data, L_max=1, est=est)
    design = SurveyDesign(weights="pw", strata="stratum", psu="psu", fpc="fpc")
    r, messages = _fit(data, L_max=1, design=design, est=est)
    hits = [m for m in messages if m.startswith("No standard error for")]
    w, v = 30 / 34, 4 / 30
    lost = (4**2 + 4) * (w**2 + 1)
    adopters, controls = (3**2 + 3) * 2, (3**2 + 3) * 2 * (w**2 + v**2)
    share = lost / (lost + 10 * adopters / 2 + 10 * controls / 2)
    if census == "late":
        assert share < 0.2 or any(m.startswith("No standard error for") for m in plain)
        assert hits == [] and r.se > 0
    else:
        share = lost / (lost + adopters / 2 + controls / 2)
        assert len(hits) == 1 and f"horizon 1 ({share:.0%})" in hits[0]


def test_withheld_rows_are_named_by_honest_did():
    """Horizon 2 and placebo lag 2 exist only for two adopters in one PSU. The
    bounds are then for horizon 1 alone, which must not go unnoticed."""
    from diff_diff import compute_honest_did

    rows = _groups(2, [4] * 10, 0, last=2) + _groups(4, [2], 10) + _groups(NEVER, [2] * 8, 11)
    r, messages = _fit(_panel(rows), honest_did=True)
    assert np.isnan(r.event_study_effects[2]["se"]) and np.isfinite(
        r.event_study_effects[2]["effect"]
    )
    assert np.isfinite(r.event_study_effects[1]["se"])
    with pytest.warns(UserWarning, match="HonestDiD leaves out") as caught:
        post_hoc = compute_honest_did(r)
    assert post_hoc.original_estimate == pytest.approx(r.event_study_effects[1]["effect"])
    for warned in (messages, [str(w.message) for w in caught]):
        (hit,) = [m for m in warned if "HonestDiD leaves out" in m]
        assert "horizon 2, placebo lag 2" in hit
        assert "at horizons [1] only" in hit and "pre-periods [-1]" in hit


def test_no_honest_did_warning_when_all_rows_have_standard_errors():
    _, messages = _fit(_panel(ONE_DATE), honest_did=True)
    assert not any("leaves out" in m for m in messages)


def test_memory_follows_the_cells():
    """With one PSU per cell, memory must not grow with PSUs x periods."""
    import tracemalloc

    from diff_diff.chaisemartin_dhaultfoeuille import (
        _psu_corrected_cohorts,
        _satterthwaite_df,
        _SurveyEffects,
        _VarianceCohorts,
        _VarianceForm,
    )

    n_groups, n_periods = 1_000, 100
    coef = np.random.default_rng(0).normal(size=(n_groups, n_periods))
    psu = np.arange(coef.size).reshape(coef.shape)
    form = _VarianceForm.identity(coef.size)
    effects = _SurveyEffects(psu, np.ones(n_groups, dtype=bool), form)
    tracemalloc.start()
    try:
        cohorts = _psu_corrected_cohorts(coef, _VarianceCohorts(np.arange(n_groups) % 50), psu)
        df = _satterthwaite_df([(coef, cohorts)], psu, form)
        total = effects._uncentered_variance([(coef, np.ones(n_groups))])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert 0.3 * coef.size < df < coef.size
    assert total == pytest.approx(2 * (coef**2).sum())
    assert peak < 80 * coef.nbytes


def test_only_the_horizons_of_delta_are_summed(monkeypatch):
    """The coefficients are as large as the panel: ``delta`` keeps the sum of
    those of its horizons until it is computed, and none of a single effect.
    Those of paths and placebo lags never enter."""
    effects = chaisemartin_dhaultfoeuille._SurveyEffects
    set_df, summed = effects._set_df, {}

    def spy(self, name, *parts):
        set_df(self, name, *parts)
        summed[name] = set() if self._kept is None else set(self._kept.names)
        assert self._kept is None or not self._kept.pooled

    monkeypatch.setattr(effects, "_set_df", spy)
    r, _ = _fit(_panel(TWO_DATES), est={"by_path": 2})
    paths = [name for name in summed if isinstance(name, tuple)]
    assert {"delta", 1, 2, -1, -2} <= set(summed) and len(paths) >= 4
    assert all(names <= {1, 2} for names in summed.values())
    assert summed["delta"] == {1, 2}
    assert np.isfinite(r.se)
    # Without delta, no horizon is summed.
    summed.clear()
    _fit(_panel(TWO_DATES), trends_linear=True)
    assert {1, 2} <= set(summed) and "delta" not in summed
    assert not any(summed.values())


def test_replicate_memory_follows_one_column():
    """Repeated profiles: no copy of the cells x replicates matrix."""
    import tracemalloc

    from diff_diff.chaisemartin_dhaultfoeuille import _replicate_units

    n, n_rep = 20_000, 80
    names = [f"r{i}" for i in range(n_rep)]
    cells = np.arange(n)
    factors = np.where((cells % n_rep)[:, None] == np.arange(n_rep), 0.0, n_rep / (n_rep - 1))
    data = pd.DataFrame(factors, columns=names).assign(pw=1.0)
    resolved = SurveyDesign(
        weights="pw", replicate_weights=names, replicate_method="JK1", combined_weights=False
    ).resolve(data)
    tracemalloc.start()
    try:
        unit, terms, _ = _replicate_units(resolved, cells, cells, np.ones(n))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert terms.shape == (n_rep, n_rep)
    assert len(set(zip(unit, cells % n_rep))) == n_rep
    assert peak < 0.4 * factors.nbytes


@pytest.mark.parametrize("n", [10, 1_000, 20_000])
def test_degrees_of_freedom_with_one_large_psu(n):
    """A cohort of ``n`` groups in one PSU and one in another, against 30
    groups in PSUs of their own. The rounding error of ``n ** 4`` must not
    reach the degrees of freedom. The two PSU totals of the cohort are
    opposite: ``f * n * (1 - p)`` and ``-f * p`` times the two shocks, and
    ``f * (1 - p)`` and ``-f * p`` times the noise of a group in either PSU."""
    from diff_diff.chaisemartin_dhaultfoeuille import (
        _psu_corrected_cohorts,
        _satterthwaite_df,
        _VarianceCohorts,
    )

    unit = np.r_[np.zeros(n, dtype=int), 1, 2 + np.arange(30)][:, None]
    coef = np.r_[np.ones(n + 1), np.full(30, -(n + 1) / 30)][:, None]
    ids = np.r_[np.zeros(n + 1, dtype=int), np.ones(30, dtype=int)]
    cohorts = _psu_corrected_cohorts(coef, _VarianceCohorts(ids, None), unit)
    p = n / (n + 1)
    f2 = (n**2 + 1) / (2 * (n * (1 - p)) ** 2 + 2 * p**2)
    assert cohorts.factor[0] ** 2 == pytest.approx(f2, rel=1e-6)
    large = 2 * f2 * ((n**2 + n) * (1 - p) ** 2 + 2 * p**2)
    small = 2 * ((n + 1) / 30) ** 2 * 30 / 29
    expected = (large + 29 * small) ** 2 / (large**2 + 29 * small**2)
    assert _satterthwaite_df([(coef, cohorts)], unit) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("method", ["taylor", "JK1", "BRR", "JK1 of extreme scale"])
def test_spread_of_errors_is_in_the_units_of_the_variance(method):
    """For a score in one PSU, ``_SurveyEffects.spread`` gives the SE."""
    from diff_diff import chaisemartin_dhaultfoeuille as module

    data = pd.DataFrame({"g": np.repeat(np.arange(8), 3), "t": np.tile(np.arange(3), 8), "w": 2.0})
    if method == "taylor":
        data["h"], data["n"] = data["g"] // 4, 10
        design = SurveyDesign(weights="w", psu="g", strata="h", fpc="n")
    else:
        g = data["g"].to_numpy()[:, None]
        factors = (
            np.where(g == np.arange(8), 0.0, 8 / 7)
            if method != "BRR"
            else np.random.default_rng(0).choice([0.0, 2.0], (8, 12))[g[:, 0]]
        )
        names = [f"r{k}" for k in range(factors.shape[1])]
        size, scales = 2.0, {}
        if "extreme" in method:  # the square of the scale overflows, the SE does not
            size = 2.0**441
            scales = {"replicate_scale": 2.0**80, "replicate_rscales": [2.0**80] * 8, "mse": False}
        data = pd.concat([data, pd.DataFrame(size * factors, columns=names)], axis=1)
        design = SurveyDesign(
            weights="w", replicate_weights=names, replicate_method=method[:3], **scales
        )
    info = {
        "resolved": design.resolve(data),
        "group_ids": data["g"].to_numpy(),
        "time_ids": data["t"].to_numpy(),
        "weights": data["w"].to_numpy(),
        "periods": np.arange(3),
    }
    groups, eligible = list(range(8)), np.ones(8, dtype=bool)
    effects = module._SurveyEffects.from_design(info, groups, [0, 1, 2], eligible, False)
    cells = np.zeros((8, 3))
    cells[5, 1] = -0.7e-20 if "extreme" in method else -0.7
    score = cells.sum(axis=1)
    se, _ = module._compute_se(score, 1, info, groups, cells)
    assert se > 0
    assert effects.spread(score, cells, eligible, error=True) == pytest.approx(se, rel=1e-9)
