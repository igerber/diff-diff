"""The multiplier bootstrap of ``ChaisemartinDHaultfoeuille`` under a survey
design has the variance of Taylor linearization: strata, ``fpc``,
``n_h / (n_h - 1)`` and the ``lonely_psu`` rule, for every target.
"""

import numpy as np
import pandas as pd
import pytest

from diff_diff import SurveyDesign
from diff_diff.chaisemartin_dhaultfoeuille import _VarianceForm
from tests.conftest import assert_nan_inference
from tests.test_dcdh_few_groups import _fit, _panel
from tests.test_dcdh_lone_groups import LATE, _effects

# The SE of 4000 draws has a relative simulation error of about
# 1 / sqrt(2 * 4000) = 1.1% (less than that with Rademacher multipliers).
# Five times that; the designs below move the SE by more.
DRAWS, TOLERANCE = 4000, 0.056

PATHS = {"00001111": 9, "00000011": 9, "11110000": 6, "00000000": 12, "11111111": 6}
EARLIER = {"0" + path: n for path, n in LATE.items()}
# The targets: paths, estimator and fit arguments.
TARGETS = {
    "DID_M, joiners, leavers": (PATHS, None, {}),
    "horizons, placebos, normalized, delta": (PATHS, 2, {}),
    "cumulated": (PATHS, 2, {"trends_linear": True}),
    "lone group": (LATE, 2, {}),
    "lone group, DID_M": (LATE, None, {}),
    "lone group, cumulated": (EARLIER, 2, {"trends_linear": True}),
}
DESIGNS = [
    "psu",
    "fpc",
    "strata",
    "strata and fpc",
    "census stratum",
    "zero weights",
    "remove",
    "certainty",
    "adjust",
]


def _design(data, name, by_period=False):
    """``data`` with the columns of a survey design, and the design. Strata have
    trends of their own, which only draws within strata leave out."""
    g, late = data["group"].to_numpy(), (data["period"] >= data["period"].max() // 2).to_numpy()
    stratum = g % 3
    args = {"strata": "stratum"}
    if name in ("remove", "certainty", "adjust"):
        stratum, args["lonely_psu"] = np.where(g == g.max(), 3, stratum), name
    elif name in ("psu", "fpc", "zero weights"):
        args = {}
    psu = 2 * g + late if by_period else g
    data = data.assign(pw=1.0, stratum=stratum, psu=psu)
    data["outcome"] += 2.0 * (stratum - 1) * late
    if name == "zero weights":  # PSUs outside the domain; they count in n
        other = data[data["group"] < 4].assign(pw=0.0)
        other[["group", "psu"]] += 1000
        data = pd.concat([data, other], ignore_index=True)
    size = data.groupby("stratum" if args else "pw")["psu"].transform("nunique")
    if name in ("fpc", "strata and fpc"):
        data["fpc"], args["fpc"] = 1.25 * size, "fpc"
    if name == "census stratum":
        data["fpc"], args["fpc"] = np.where(data["stratum"] == 0, 1.0, 20.0) * size, "fpc"
    return data, SurveyDesign(weights="pw", psu="psu", **args)


def _fits(target, design, by_period=False, draws=DRAWS):
    paths, L_max, kwargs = TARGETS[target]
    data, survey = _design(_panel(paths, seed=2), design, by_period)
    kwargs = {"survey_design": survey, **kwargs}
    est = {"placebo": L_max is not None, "drop_larger_lower": False}
    return [
        _fit(data, L_max, {**est, "n_bootstrap": n, "seed": 1}, **kwargs)[0] for n in (0, draws)
    ]


@pytest.mark.parametrize("by_period", [False, True], ids=["by group", "by cell"])
@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("target", TARGETS)
def test_standard_errors_are_those_of_linearization(target, design, by_period):
    if by_period and target.startswith("lone"):
        pytest.skip("no PSU can be left out when PSUs change within groups")
    analytical, bootstrap = _fits(target, design, by_period)
    expected, found = _effects(analytical), _effects(bootstrap)
    assert expected.keys() == found.keys() and len(expected) >= (2 if "DID_M" in target else 5)
    for name, (effect, se) in expected.items():
        assert found[name][0] == effect
        if name == "headline" and np.isnan(se):  # no delta with trends_linear
            assert np.isnan(found[name][1])
            continue
        assert se > 0
        assert found[name][1] == pytest.approx(se, rel=TOLERANCE), name
    # The same degrees of freedom, so that intervals differ by the SEs only.
    assert bootstrap.event_study_df == analytical.event_study_df
    if target.startswith("horizons"):
        low, high = bootstrap.event_study_effects[1]["cband_conf_int"]
        crit = bootstrap.bootstrap_results.cband_crit_value
        assert high - low == pytest.approx(2 * crit * bootstrap.event_study_effects[1]["se"])


@pytest.mark.parametrize("by_period", [False, True], ids=["by group", "by cell"])
@pytest.mark.parametrize("weights", ["rademacher", "mammen", "webb"])
def test_finite_population_correction_by_hand(weights, by_period):
    """Eight PSUs out of ten: every draw is ``sqrt(1 - 8 / 10)`` times that
    without ``fpc``."""
    data = _panel({"00111": 4, "00000": 4})
    data["psu"] = data["group"]
    if by_period:  # the first and the last two groups swap PSUs in the last period
        data["psu"] = np.where(data["period"] == 4, 7 - data["group"], data["group"])
    est = {"n_bootstrap": 50, "seed": 1, "bootstrap_weights": weights}
    draws, ses = [], []
    for population in (None, 10.0):
        design = SurveyDesign(weights="pw", psu="psu", fpc=population and "fpc")
        r, messages = _fit(data.assign(pw=1.0, fpc=10.0), 2, est, survey_design=design)
        assert not any("finite-population" in m for m in messages)
        draws.append(r.bootstrap_results.bootstrap_distribution - r.att)
        ses.append([se for _, se in _effects(r).values()])
    np.testing.assert_allclose(draws[1], np.sqrt(0.2) * draws[0], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(ses[1], np.sqrt(0.2) * np.array(ses[0]), rtol=1e-9)


@pytest.mark.parametrize("by_period", [False, True], ids=["by group", "by cell"])
@pytest.mark.parametrize("target", TARGETS)
def test_census_has_no_inference(target, by_period):
    """All PSUs of one stratum observed: no draw differs from the estimate. As in the other
    estimators the bootstrap SE is then NaN, where linearization reports 0."""
    paths, L_max, kwargs = TARGETS[target]
    data, _ = _design(_panel(paths), "psu", by_period)
    data["fpc"] = float(data["psu"].nunique())
    design = SurveyDesign(weights="pw", psu="psu", fpc="fpc")
    est = {"n_bootstrap": 50, "seed": 1, "drop_larger_lower": False}
    r, _ = _fit(data, L_max, est, survey_design=design, **kwargs)
    assert all(np.isfinite(effect) and np.isnan(se) for effect, se in _effects(r).values())
    for table in (r.event_study_effects, r.placebo_event_study, r.linear_trends_effects):
        for row in (table or {}).values():
            assert_nan_inference(row)
            assert "cband_conf_int" not in row
    assert np.isnan([r.p_value, *r.conf_int]).all()
    assert r.bootstrap_results.cband_crit_value is None


def test_equal_scores_within_strata_have_no_variance():
    """Only the strata differ. The draws sum to zero within each up to rounding
    error, which is no standard error, however small the effect."""
    data = _panel({"00111": 12, "00000": 12})
    data["stratum"] = data["group"] % 4 + 4 * (data["group"] >= 12)
    data["outcome"] = (0.1 * (data["group"] % 4) + 0.3) * (data["period"] >= 2)
    data["outcome"] += 1e-3 * data["treatment"] + 0.7 * data["period"]
    design = SurveyDesign(weights="pw", psu="group", strata="stratum")
    est = {"n_bootstrap": 200, "seed": 1}
    r, _ = _fit(data.assign(pw=1.0), 2, est, survey_design=design)
    for row in r.event_study_effects.values():
        assert row["effect"] == pytest.approx(1e-3)
        assert_nan_inference(row)
    assert np.isnan(r.se)


def _rows(paths_of_outcomes, switch):
    """A panel from ``(group, treated, outcomes)``, treated from ``switch`` on."""
    rows = [
        (g, t, int(treated and t >= switch), y, 1.0)
        for g, treated, outcomes in paths_of_outcomes
        for t, y in enumerate(outcomes)
    ]
    return pd.DataFrame(rows, columns=["group", "period", "treatment", "outcome", "pw"])


@pytest.mark.parametrize("by_period", [False, True], ids=["by group", "by cell"])
def test_horizon_without_variance_adds_zero_to_delta(by_period):
    """Two groups per PSU, whose scores at horizon 3 cancel."""
    panel = []
    for i, u in enumerate([0.0, 1.0, 2.0, 3.0, 4.0, 6.0]):
        v = 1.0 if i % 2 else -1.0
        panel += [(i, True, (0.0, 2 + u, 3 + u, 5 + v)), (10 + i, False, (0.0, u, u / 2, v))]
    data = _rows(panel, switch=1)
    data["psu"] = data["group"] // 2
    if by_period:  # other PSUs, of the same pairs, in the last period
        data["psu"] += 100 * (data["period"] == 3)
    fits = [
        _fit(data, 3, {"n_bootstrap": n, "seed": 1}, survey_design=SurveyDesign("pw", psu="psu"))[0]
        for n in (0, DRAWS)
    ]
    assert fits[0].event_study_effects[3]["se"] == pytest.approx(0.0, abs=1e-12)
    assert_nan_inference(fits[1].event_study_effects[3])
    assert fits[1].att == fits[0].att and fits[0].se > 0
    assert fits[1].se == pytest.approx(fits[0].se, rel=TOLERANCE)
    assert np.isfinite([fits[1].p_value, *fits[1].conf_int]).all()
    for horizon in (1, 2):
        row, expected = (r.event_study_effects[horizon]["se"] for r in fits[::-1])
        assert row == pytest.approx(expected, rel=TOLERANCE)


def test_horizon_without_variance_adds_zero_to_cumulated_effects():
    """Scores at horizon 1 that are equal within each stratum."""
    data = _rows(
        [
            (10 * s + i, s >= 2, (0.0, 0.0, s, 3 * s + u * (1 + s // 2)))
            for s in range(4)
            for i, u in enumerate([0.0, 1.0, 2.0, 4.0])
        ],
        switch=2,
    )
    data["stratum"] = data["group"] // 10
    design = SurveyDesign("pw", psu="group", strata="stratum")
    analytical, bootstrap = (
        _fit(data, 2, {"n_bootstrap": n, "seed": 1}, survey_design=design, trends_linear=True)[0]
        for n in (0, DRAWS)
    )
    assert analytical.event_study_effects[1]["se"] == 0
    assert_nan_inference(bootstrap.event_study_effects[1])
    assert_nan_inference(bootstrap.linear_trends_effects[1])
    row, expected = (r.linear_trends_effects[2] for r in (bootstrap, analytical))
    assert expected["se"] > 0 and np.isfinite(row["p_value"])
    assert row["se"] == pytest.approx(expected["se"], rel=TOLERANCE)
    assert bootstrap.bootstrap_results.cumulated_ses[2] == row["se"]


@pytest.mark.parametrize("by_period", [False, True], ids=["by group", "by cell"])
@pytest.mark.parametrize("census_outcome", [10.0, 1e14])
@pytest.mark.parametrize("L_max", [None, 1])
def test_fully_observed_strata_do_not_hide_the_variance_of_others(L_max, census_outcome, by_period):
    """Eight PSUs of a census stratum, with multipliers of zero, and eight sampled ones."""
    panel = [
        (100 * treated + 10 * s + i, treated, (0.0, 0.0, y + treated))
        for treated in (False, True)
        for i, u in enumerate([0.0, 1.0, 2.0, 4.0])
        for s, y in enumerate([census_outcome * (-1) ** i, u * (1 + treated)])
    ]
    data = _rows(panel, switch=2)
    data["stratum"] = data["group"] // 10 % 10
    data["psu"] = data["group"]
    if by_period:  # the first two groups of each four swap PSUs in the last period
        swap = (data["period"] == 2) & (data["group"] % 10 < 2)
        data["psu"] += np.where(swap, 1 - 2 * (data["group"] % 10), 0)
    data["fpc"] = np.where(data["stratum"] == 0, 8.0, 80.0)
    design = SurveyDesign("pw", psu="psu", strata="stratum", fpc="fpc")
    analytical, bootstrap = (
        _fit(data, L_max, {"n_bootstrap": n, "seed": 1}, survey_design=design)[0]
        for n in (0, DRAWS)
    )
    assert analytical.se > 0
    assert bootstrap.se == pytest.approx(analytical.se, rel=TOLERANCE)


@pytest.mark.parametrize("scale", [1.0, 1e154, 1e-170])
def test_zero_variance_check_does_not_depend_on_the_scale(scale):
    """The check uses totals before the division by the number of switchers, whose squares
    can overflow although the effect is in the range of the inputs."""
    form = _VarianceForm.identity(3)
    totals = scale * np.array([1.0, -3.0, 2.0])
    assert not form.vanishes(totals, np.abs(totals))
    assert form.vanishes(1e-15 * totals, np.abs(totals))


def test_lonely_psus_keep_their_variance_in_a_census():
    """``adjust`` measures the PSU of a stratum with one PSU from the mean of all PSUs, fully
    observed or not, on both routes."""
    data, _ = _design(_panel(PATHS), "adjust")
    data["fpc"] = data.groupby("stratum")["psu"].transform("nunique").astype(float)
    design = SurveyDesign("pw", psu="psu", strata="stratum", fpc="fpc", lonely_psu="adjust")
    analytical, bootstrap = (
        _fit(data, 2, {"n_bootstrap": n, "seed": 1}, survey_design=design)[0] for n in (0, DRAWS)
    )
    assert analytical.se > 0
    assert bootstrap.se == pytest.approx(analytical.se, rel=TOLERANCE)


@pytest.mark.parametrize("strata", [False, True])
def test_draws_of_some_psus_are_those_columns_of_all(strata, monkeypatch):
    """Blocks of draws change nothing."""
    from types import SimpleNamespace

    import diff_diff.chaisemartin_dhaultfoeuille as module
    from diff_diff.bootstrap_utils import generate_survey_multiplier_weights_batch

    psu = np.repeat(np.arange(30) * 2, 2)
    design = SimpleNamespace(
        psu=psu, weights=np.ones(60), strata=psu % 3 if strata else None, fpc=None
    )
    design.lonely_psu, design.psu_copies = "remove", None
    monkeypatch.setattr(module, "compute_block_size", lambda *args: 7)
    found = module.ChaisemartinDHaultfoeuille(n_bootstrap=50)._draw_psus(
        design, np.array([8, 2, 40]), np.random.default_rng(3)
    )
    every, ids = generate_survey_multiplier_weights_batch(
        50, design, "rademacher", np.random.default_rng(3)
    )
    assert ids[[4, 1, 20]].tolist() == [8, 2, 40]
    np.testing.assert_allclose(found, every[:, [4, 1, 20]], rtol=1e-12)
