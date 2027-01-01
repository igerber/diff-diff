"""Inference of ``ChaisemartinDHaultfoeuille`` with few groups per cohort
(issue #1155): the correction for estimated cohort means, t intervals, and
standard errors that are withheld and explained when nothing is left to
estimate without one group, or when PSUs change within groups and those alone in
their cohort carry too much of the variance. Standard errors of the other effects
with a lone group: ``test_dcdh_lone_groups.py``.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import diff_diff.chaisemartin_dhaultfoeuille as dcdh
from diff_diff import (
    BusinessReport,
    ChaisemartinDHaultfoeuille,
    DiagnosticReport,
    SurveyDesign,
    compute_honest_did,
    generate_reversible_did_data,
)
from diff_diff.results_base import build_event_study_surface
from tests.conftest import assert_nan_inference

REASON = "without one of its groups nothing or too little is left to estimate"
PSU_REASON = "without one of its survey PSUs nothing or too little is left to estimate"
SHARE_REASON = "of its variance comes from cohorts that lie in a single survey PSU"


def _panel(paths, seed=0):
    """``paths``: {"00111": number of groups}. Normal outcomes, effect 2."""
    treatment = np.array(
        [[int(c) for c in path.strip()] for path, n in paths.items() for _ in range(n)]
    )
    g, t = (x.ravel() for x in np.indices(treatment.shape))
    data = pd.DataFrame({"group": g, "period": t, "treatment": treatment.ravel(), "pw": 1.0})
    noise = np.random.default_rng(seed).normal(size=len(g))
    return data.assign(outcome=2.0 * data["treatment"] + noise, state=0)


def _fit(data, L_max=2, est=None, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = ChaisemartinDHaultfoeuille(**{"twfe_diagnostic": False, **(est or {})}).fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=L_max,
            **kwargs,
        )
    return r, [str(w.message) for w in caught]


def _psus_change(data):
    """Two PSUs per group, for the periods up to 2 and for the later ones. Such
    a design has no standard errors from leaving out one PSU at a time."""
    data = data.assign(pw=1.0, psu=2 * data["group"] + (data["period"] > 2))
    return data, {"survey_design": SurveyDesign(weights="pw", psu="psu")}


def _withheld(messages):
    return [m for m in messages if m.startswith("No standard error for")]


def _changes(data, horizon, first=3):
    wide = data.pivot(index="group", columns="period", values="outcome").to_numpy()
    adopts = data.groupby("group")["treatment"].max().to_numpy() == 1
    change = wide[:, first - 1 + horizon] - wide[:, first - 1]
    return change[adopts], change[~adopts]


# --- standard error, degrees of freedom, interval ----------------------------


@pytest.mark.parametrize("n_adopt, n_control", [(100, 2), (100, 3), (12, 5), (3, 40)])
def test_one_adoption_date_is_the_unequal_variances_t_interval(n_adopt, n_control):
    """With one adoption date each effect is a difference of two means: the
    variance is ``s1^2 / n1 + s0^2 / n0`` with the usual ``n - 1``, and the
    degrees of freedom are Welch's formula at equal variances."""
    data = _panel({"0001111": n_adopt, "0000000": n_control})
    r, messages = _fit(data, L_max=3)
    assert not _withheld(messages)
    n = np.array([n_adopt, n_control])
    df = (1 / n).sum() ** 2 / (1 / (n**2 * (n - 1))).sum()
    for horizon in (1, 2, 3, -1, -2):
        rows = r.event_study_effects if horizon > 0 else r.placebo_event_study
        row, sides = rows[horizon], _changes(data, horizon)
        se = np.sqrt(sum(x.var(ddof=1) / len(x) for x in sides))
        assert row["effect"] == pytest.approx(sides[0].mean() - sides[1].mean(), rel=1e-9)
        assert row["se"] == pytest.approx(se, rel=1e-9)
        assert r.event_study_df[horizon] == pytest.approx(df, rel=1e-9)
        half = stats.t.ppf(0.975, df) * se
        np.testing.assert_allclose(row["conf_int"], [row["effect"] - half, row["effect"] + half])
        assert row["p_value"] == pytest.approx(2 * stats.t.sf(abs(row["effect"] / se), df))


def test_two_controls_have_one_degree_of_freedom_and_a_very_wide_interval():
    """Reported, not withheld: the data do show how much two controls differ."""
    r, _ = _fit(_panel({"0001111": 100, "0000000": 2}), L_max=1)
    row = r.event_study_effects[1]
    assert 1.0 < r.event_study_df[1] < 1.1
    assert (row["conf_int"][1] - row["effect"]) / row["se"] > 11


PANELS = {
    "staggered": {"0011111": 5, "0001111": 3, "0000111": 4, "0000000": 6},
    "joiners and leavers": {"0011111": 6, "1100000": 5, "0000000": 4, "1111111": 5},
    "consecutive dates": {"0111111": 2, "0011111": 2, "0001111": 2, "0000000": 8},
}


@pytest.mark.parametrize("name", PANELS)
@pytest.mark.parametrize("L_max", [None, 1, 3])
@pytest.mark.parametrize("est", [{}, {"by_path": 2}])
def test_equals_a_survey_fit_with_one_psu_per_group(name, L_max, est):
    """Same rule with and without a survey design: a design with the groups as
    PSUs only adds ``G / (G - 1)`` to the variance."""
    if est and L_max is None:
        pytest.skip("by_path needs L_max")
    data = _panel(PANELS[name])
    est = {"drop_larger_lower": False, **est}
    plain, _ = _fit(data, L_max, est)
    survey, _ = _fit(data, L_max, est, survey_design=SurveyDesign(weights="pw", psu="group"))
    scale = np.sqrt((len(plain.units) - 1) / len(plain.units))

    def rows(r):
        out = {"headline": (r.att, r.se)}
        for table in (r.event_study_effects, r.placebo_event_study):
            out.update({h: (x["effect"], x["se"]) for h, x in (table or {}).items()})
        for path, x in (r.path_effects or {}).items():
            out.update({(path, h): (y["effect"], y["se"]) for h, y in x["horizons"].items()})
        return out

    a, b = rows(plain), rows(survey)
    assert a.keys() == b.keys()
    assert sum(np.isfinite(se) for _, se in a.values()) >= 1
    for key in a:
        np.testing.assert_allclose(a[key][0], b[key][0], rtol=1e-12, err_msg=str(key))
        np.testing.assert_allclose(a[key][1], b[key][1] * scale, rtol=1e-9, err_msg=str(key))


@pytest.mark.parametrize("by_path", [None, 1])
def test_bootstrap_uses_t_intervals_and_a_bonferroni_band(by_path):
    data = _panel({"0001111": 40, "0000000": 4})
    est = {"n_bootstrap": 199, "seed": 1, "by_path": by_path}
    r, _ = _fit(data, L_max=3, est=est)
    analytical, _ = _fit(data, L_max=3)
    rows = r.path_effects[(0, 1, 1, 1)]["horizons"] if by_path else r.event_study_effects
    df = analytical.event_study_df[1]
    assert r.event_study_df[1] == pytest.approx(df)
    crit = stats.t.isf(0.05 / 6, df)
    for horizon in (1, 2, 3):
        row = rows[horizon]
        assert row["se"] == pytest.approx(analytical.event_study_effects[horizon]["se"], rel=0.3)
        assert row["se"] != analytical.event_study_effects[horizon]["se"]
        for interval, value in (
            ("conf_int", stats.t.ppf(0.975, df)),
            ("cband_conf_int", crit),
        ):
            expected = row["effect"] + np.array([-1, 1]) * value * row["se"]
            np.testing.assert_allclose(row[interval], expected, rtol=1e-9)
    band = r.path_sup_t_bands[(0, 1, 1, 1)] if by_path else r.sup_t_bands
    assert band["method"] == "bonferroni"
    assert band["crit_value"] == pytest.approx(crit)
    assert "Bonferroni" in r.summary() and "Sup-t" not in r.summary()


# --- withheld ----------------------------------------------------------------

LONE = {"0001111": 30, "0000000": 1}


@pytest.mark.parametrize("n_bootstrap", [0, 49])
@pytest.mark.parametrize(
    "case, fit",
    [
        ("DID_M", {"L_max": None}),
        ("delta", {"L_max": 2}),
        ("paths", {"L_max": 2, "est": {"by_path": 1}}),
        ("cumulated", {"L_max": 2, "trends_linear": True}),
        ("cumulated paths", {"L_max": 2, "trends_linear": True, "est": {"by_path": 1}}),
        ("leavers", {"L_max": None}),
    ],
)
def test_lone_comparison_group_leaves_no_inference_anywhere(case, fit, n_bootstrap):
    """The variation of a lone comparison group cannot be seen. All estimates
    stay, no standard error, test, interval or band is reported, and one
    warning names every effect."""
    paths = {"1110000": 30, "1111111": 1} if case == "leavers" else LONE
    data = _panel(paths)
    est = {**fit.get("est", {}), "n_bootstrap": n_bootstrap, "seed": 1}
    kwargs = {k: v for k, v in fit.items() if k not in ("est", "L_max")}
    r, messages = _fit(data, fit["L_max"], est, **kwargs)
    enough, _ = _fit(_panel({**paths, list(paths)[1]: 5}), fit["L_max"], est, **kwargs)

    def tables(res):
        out = {}
        fields = ("se", "t_stat", "p_value", "conf_int")
        out["headline"] = {"effect": res.att, **{f: getattr(res, f) for f in fields}}
        if fit["L_max"] is None:
            side = "leavers" if case == "leavers" else "joiners"
            out[side] = {"effect": getattr(res, f"{side}_att")}
            out[side].update({f: getattr(res, f"{side}_{f}") for f in fields})
        for name in (
            "event_study_effects",
            "placebo_event_study",
            "normalized_effects",
            "linear_trends_effects",
        ):
            for h, row in (getattr(res, name) or {}).items():
                if fit["L_max"] is not None:
                    out[name, h] = row
        for name in ("path_cumulated_event_study", "path_placebo_event_study"):
            for path, rows in (getattr(res, name) or {}).items():
                out.update({(name, path, h): row for h, row in rows.items()})
        for path, info in (res.path_effects or {}).items():
            out.update({("path", path, h): row for h, row in info["horizons"].items()})
        # Lag 2 has no estimate under trends_linear.
        return {key: row for key, row in out.items() if np.isfinite(row["effect"])}

    checked, reference = tables(r), tables(enough)
    assert checked.keys() == reference.keys() and len(checked) >= 2
    for key, row in checked.items():
        assert_nan_inference(row)
        assert "cband_conf_int" not in row, key
        # The table is not empty by construction: five controls fill it.
        assert reference[key]["se"] > 0, key
    assert r.sup_t_bands is None and not r.path_sup_t_bands
    boot = r.bootstrap_results
    if n_bootstrap:
        assert np.isnan(boot.overall_se) and np.isnan(boot.overall_p_value)
        assert np.isnan(boot.overall_ci).all()
        for se in {**(boot.event_study_ses or {}), **(boot.placebo_horizon_ses or {})}.values():
            assert np.isnan(se)
        assert boot.cband_crit_value is None
        # The draws did not fail.
        assert "standard errors are withheld for the reasons above" in _flat(r.summary())
        assert "non-finite" not in r.summary()
    hits = _withheld(messages)
    assert len(hits) == 1
    if fit["L_max"] is None:
        names = ["DID_M", "DID_-" if case == "leavers" else "DID_+"]
    else:
        names = ["horizon 1", "horizon 2", "placebo lag 1"]
        names += ["delta"] * (not kwargs) + ["path (0, 1, 1) horizon 2"] * ("by_path" in est)
    for name in names:
        assert name in hits[0], name


def test_warning_says_why_and_what_helps():
    _, messages = _fit(_panel(LONE))
    (message,) = _withheld(messages)
    for text in (
        "No standard error for the cost-benefit delta, horizon 1, horizon 2, placebo lag 1",
        "A group is the only one of its cohort there",
        "same first-period treatment, same date and direction of the first change",
        "Without one of them nothing or too little is left to estimate",
        "The estimates are unaffected",
        "What helps: more switchers or more comparison groups",
    ):
        assert text in message
    for internal in ("PSU", "Satterthwaite", "recenter", "score", "S_g"):
        assert internal not in message


@pytest.mark.parametrize(
    "paths, withheld",
    [
        ({"00111": 8, "01111": 1, "00000": 20}, False),  # 11%
        ({"00111": 3, "01111": 1, "00000": 20}, True),  # 22%
        ({"01111": 1, "00111": 1, "00011": 1, "00000": 30}, True),  # nearly all
    ],
)
def test_cohorts_of_one_switcher(paths, withheld):
    """Reported, unless PSUs change within groups: inference is then withheld when
    these cohorts carry more than 20% of the variance, and the warning and the
    row say why leaving out one PSU at a time does not help."""
    data = _panel(paths)
    r, messages = _fit(data, L_max=1)
    row = r.event_study_effects[1]
    assert not _withheld(messages)
    assert row["se"] > 0 and np.isfinite(row["conf_int"]).all()

    data, design = _psus_change(data)
    r, messages = _fit(data, 1, **design)
    row = r.event_study_effects[1]
    assert np.isfinite(row["effect"])
    assert len(_withheld(messages)) == withheld
    if withheld:
        assert_nan_inference(row)
        assert SHARE_REASON in row["inference_note"]
        assert "PSUs change within groups in this design" in row["inference_note"]
        assert "In this design PSUs change within groups" in _withheld(messages)[0]
        assert "When each group stays in one PSU" in _withheld(messages)[0]
    else:
        assert row["se"] > 0 and np.isfinite(row["conf_int"]).all()


@pytest.mark.parametrize("case", ["other path", "left the panel"])
@pytest.mark.parametrize("bump", [0.0, 10.0])
def test_only_contributing_group_of_a_larger_cohort(case, bump):
    """The other group of the late cohort does not contribute to horizon 2. The
    cohort mean would then hold half of the late switcher's score, so its variance
    comes from leaving out one group at a time."""
    other = "000101" if case == "other path" else "000111"
    data = _panel({"001111": 8, "000111": 1, other + " ": 1, "000000": 20})
    data.loc[(data["group"] == 8) & (data["period"] == 4), "outcome"] += bump
    est = {"placebo": False}
    if case == "other path":
        est["paths_of_interest"] = [(0, 1, 1)]
    else:
        data = data[(data["group"] != 9) | (data["period"] < 4)]
    r, messages = _fit(data, 2, est)
    assert not _withheld(messages)
    rows = r.path_effects[(0, 1, 1)]["horizons"] if "paths_of_interest" in est else None
    row = (rows or r.event_study_effects)[2]

    y = data.pivot(index="group", columns="period", values="outcome").to_numpy()
    early, late = y[:, 3] - y[:, 1], y[:, 4] - y[:, 2]

    def estimate(kept):
        switch, controls = kept[kept < 9], kept[kept > 9]
        adopters = [early[i] - early[controls].mean() for i in switch if i < 8]
        adopters += [late[i] - late[controls].mean() for i in switch if i == 8]
        return np.mean(adopters)

    everyone = np.arange(len(y))
    assert row["effect"] == pytest.approx(estimate(everyone))
    scores = [row["effect"] - estimate(np.delete(everyone, k)) for k in everyone]
    assert row["se"] == pytest.approx(np.sqrt(np.sum(np.square(scores))), rel=1e-9)

    boot, _ = _fit(data, 2, {**est, "n_bootstrap": 1999, "seed": 1})
    rows = boot.path_effects[(0, 1, 1)]["horizons"] if "paths_of_interest" in est else None
    assert (rows or boot.event_study_effects)[2]["se"] == pytest.approx(row["se"], rel=0.08)


def test_only_the_affected_effects_are_withheld():
    """Nine of ten comparison groups leave before horizon 3."""
    data = _panel({"0001111": 12, "0000000": 10})
    data = data[(data["group"] < 13) | (data["period"] < 5)]
    r, messages = _fit(data, L_max=3, est={"n_bootstrap": 99, "seed": 1})
    rows = r.event_study_effects
    assert rows[1]["se"] > 0 and rows[2]["se"] > 0
    assert_nan_inference(rows[3])
    assert "cband_conf_int" in rows[1] and "cband_conf_int" not in rows[3]
    df = min(r.event_study_df[1], r.event_study_df[2])
    assert r.sup_t_bands["crit_value"] == pytest.approx(stats.t.isf(0.05 / 4, df))
    (message,) = _withheld(messages)
    assert "for horizon 3" in message and "horizon 1" not in message
    table = r.to_dataframe(level="event_study")
    assert set(table.attrs["inference_notes"]) == {3}


@pytest.mark.parametrize("n_bootstrap", [0, 99])
def test_delta_keeps_its_standard_error_when_a_late_horizon_has_none(n_bootstrap):
    """PSUs change within groups. ``delta`` is judged on its own variance: horizon 3 has 9% of its weight,
    and groups alone in their cohort carry 80% of that horizon's variance but
    less than 20% of that of ``delta``."""
    data = generate_reversible_did_data(n_groups=30, n_periods=6, seed=2)
    data, kwargs = _psus_change(data)
    r, messages = _fit(data, 3, {"n_bootstrap": n_bootstrap, "seed": 1}, **kwargs)
    rows = r.event_study_effects
    assert r.att == pytest.approx(
        sum(w * rows[k]["effect"] for k, w in r.cost_benefit_delta["weights"].items())
    )
    assert r.se > 0 and np.isfinite([r.p_value, *r.conf_int]).all()
    assert rows[1]["se"] > 0 and rows[2]["se"] > 0
    assert np.isfinite(rows[3]["effect"]) and SHARE_REASON in rows[3]["inference_note"]
    assert_nan_inference(rows[3])
    assert_nan_inference(r.normalized_effects[3])
    assert r.normalized_effects[1]["se"] > 0
    assert "horizon 3" in r.inference_notes
    assert "the cost-benefit delta" not in r.inference_notes
    assert r._inference_withheld_reason is None

    (message,) = _withheld(messages)
    named = message.split(". In parentheses")[0]
    assert "horizon 3 (80%)" in named and "delta" not in named
    rule = (
        "A normalized effect has no standard error when its horizon has none, a cumulated "
        "trends_linear effect when any of its components has none, unless its own comes from "
        "leaving out one sampling unit at a time. The cost-benefit delta and "
        "the effects by path are judged on their own variance."
    )
    text = _flat(r.summary())
    assert rule in message and rule in text
    assert (
        "The cost-benefit delta has a standard error although it includes horizon 3 "
        "(8.5% of the weights) without one. It passed the 20% check on the part that comes from "
        "cohorts that lie in a single survey PSU. The check takes all groups as equally variable and does not count the covariance of "
        "this part with the rest, so the share of the full variance can be above 20%."
    ) in text


def _lone_late_horizon(n_early, seed=0):
    """``n_early`` groups that adopt and are seen for one more period only, and
    20 comparison groups. Horizon 2 rests on one late switcher from dose 1 to 2
    and its one comparison group, each alone in its cohort."""
    data = _panel({"00111": n_early, "00000": 20, "11122": 1, "11111": 1}, seed)
    return data[(data["group"] >= n_early) | (data["period"] < 3)]


@pytest.mark.parametrize("n_bootstrap", [0, 99])
def test_delta_keeps_its_standard_error_next_to_a_horizon_of_lone_groups(n_bootstrap):
    """PSUs change within groups. The centered scores of horizon 2 are zero: it adds nothing to the score
    of ``delta`` and counts in its share, 13% with 20 early switchers."""
    data, kwargs = _psus_change(_lone_late_horizon(20))
    est = {"n_bootstrap": n_bootstrap, "seed": 1}
    r, messages = _fit(data, 2, est, **kwargs)
    rows = r.event_study_effects
    assert_nan_inference(rows[2])
    assert "horizon 2 (100%)" in _withheld(messages)[0] and "delta" not in r.inference_notes
    assert r.se == pytest.approx(rows[1]["se"] * 21 / 22, rel=1e-9)
    assert np.isfinite([r.p_value, *r.conf_int]).all()
    assert "it includes horizon 2 (4.5% of the weights) without one" in _flat(r.summary())

    # With 3 early switchers the lone groups carry more than 20% of delta.
    r, messages = _fit(_psus_change(_lone_late_horizon(3))[0], 2, est, **kwargs)
    assert np.isfinite(r.att) and np.isnan([r.se, r.p_value, *r.conf_int]).all()
    assert "the cost-benefit delta" in r.inference_notes
    assert not any("combined influence function is zero" in m for m in messages)


@pytest.mark.parametrize("n_bootstrap", [0, 99])
@pytest.mark.parametrize("design", ["census", "certainty", "remove", "adjust"])
@pytest.mark.parametrize("placebo", [True, False])
def test_delta_next_to_lone_groups_without_design_variance(design, n_bootstrap, placebo):
    """PSUs change within groups. The PSUs of the two groups of horizon 2 in strata
    of their own: a full census, or one PSU each. Its scores are zero whatever
    variance the design gives them."""
    data, _ = _psus_change(_lone_late_horizon(20))
    late = data["group"] >= 40
    if design == "census":
        data = data.assign(stratum=late.astype(int), fpc=np.where(late, 4.0, 1e6))
        kwargs = {"strata": "stratum", "fpc": "fpc"}
    else:
        data = data.assign(stratum=np.where(late, data["psu"] - 79, 0))
        kwargs = {"strata": "stratum", "lonely_psu": design}
    survey = SurveyDesign(weights="pw", psu="psu", **kwargs)
    est = {"n_bootstrap": n_bootstrap, "seed": 1, "placebo": placebo}
    r, _ = _fit(data, 2, est, survey_design=survey)
    assert_nan_inference(r.event_study_effects[2])
    assert r.se == pytest.approx(r.event_study_effects[1]["se"] * 21 / 22, rel=1e-9)
    assert np.isfinite([r.p_value, *r.conf_int]).all()
    # Said also when no other effect has a reason to list.
    assert "it includes horizon 2 (4.5% of the weights) without one" in _flat(r.summary())


@pytest.mark.parametrize("n_bootstrap", [0, 99])
def test_delta_of_lone_groups_only_is_withheld_with_the_reason(n_bootstrap):
    """All horizons rest on groups alone in their cohort."""
    r, messages = _fit(_panel({"00111": 1, "00000": 1}), 2, {"n_bootstrap": n_bootstrap})
    assert np.isfinite(r.att) and np.isnan([r.se, r.p_value, *r.conf_int]).all()
    assert REASON in r.inference_notes["the cost-benefit delta"]
    assert not any("combined influence function is zero" in m for m in messages)


@pytest.mark.parametrize("survey", [False, True])
@pytest.mark.parametrize("trends_nonparam", [None, "state"])
def test_delta_from_running_sums_equals_the_sum_over_horizons(monkeypatch, trends_nonparam, survey):
    """The coefficients of the horizons are summed as they come, not kept. Only
    horizons with groups centered on the mean over all state sets stay separate."""
    seen = []

    class Recorded(dcdh._KeptEffects):
        def __init__(self, shape):
            super().__init__(shape)
            self.every = []
            seen.append(self)

        def add(self, name, coef, cohorts):
            self.every.append((coef.copy(), cohorts))
            super().add(name, coef, cohorts)

    monkeypatch.setattr(dcdh, "_KeptEffects", Recorded)
    # No cohort of one group with 400 groups; with 60, some state sets are small.
    data = _reversible(60 if trends_nonparam else 400, 6, 5)
    kwargs = {"survey_design": SurveyDesign(weights="pw", psu="psu")} if survey else {}
    r, _ = _fit(data, 3, trends_nonparam=trends_nonparam, **kwargs)
    (kept,) = seen
    assert len(kept.every) == 3 and r.se > 0
    assert len(kept.pooled) == (3 if trends_nonparam else 0)
    n_groups = len(r.units)
    unit = (np.arange(n_groups) // 2 if survey else np.arange(n_groups))[:, None]
    df = dcdh._satterthwaite_df(kept.every, unit)
    assert dcdh._satterthwaite_df(kept.layers(), unit) == pytest.approx(df, rel=1e-9)
    if not (survey or trends_nonparam):
        assert r._overall_df == pytest.approx(df, rel=1e-9)
    for total, omitted in ((kept.lost, True), (kept.rest, False)):
        expected = sum(c * (m.omitted == omitted)[:, None] for c, m in kept.every)
        np.testing.assert_allclose(total, expected, atol=1e-12)


def test_share_of_a_horizon_in_delta_does_not_depend_on_the_dose_unit():
    data = generate_reversible_did_data(n_groups=30, n_periods=6, seed=2)
    data, design = _psus_change(data)
    r, _ = _fit(data, 3, **design)
    in_cents, _ = _fit(data.assign(treatment=data["treatment"] / 100), 3, **design)
    weights = [x.cost_benefit_delta["weights"][3] for x in (r, in_cents)]
    assert weights[1] == pytest.approx(100 * weights[0])
    for x in (r, in_cents):
        assert "includes horizon 3 (8.5% of the weights) without one" in _flat(x.summary())


def test_no_note_when_nothing_is_withheld():
    r, messages = _fit(_panel({"0001111": 20, "0000000": 20}))
    assert not _withheld(messages) and r.inference_notes is None
    assert "not available" not in r.summary()
    for level in ("overall", "event_study", "normalized", "joiners_leavers"):
        table = r.to_dataframe(level=level)
        assert "inference_note" not in table and "inference_notes" not in table.attrs


# --- where a withheld standard error is shown --------------------------------

DESIGNS = {
    "plain": (LONE, None, REASON),
    # All comparison groups in one PSU.
    "survey": ({"0001111": 30, "0000000": 10}, "psu", PSU_REASON),
}


@pytest.fixture(params=[(d, b) for d in DESIGNS for b in (0, 49)], ids=str)
def withheld_fit(request):
    name, n_bootstrap = request.param
    paths, psu, reason = DESIGNS[name]
    data = _panel(paths)
    data["psu"] = np.minimum(data["group"], 30)
    kwargs = {"survey_design": SurveyDesign(weights="pw", psu=psu)} if psu else {}
    est = {"n_bootstrap": n_bootstrap, "seed": 1}
    if not (psu and n_bootstrap):  # not supported together with paths
        est["by_path"] = 1
    r, messages = _fit(data, 2, est, **kwargs)
    assert np.isfinite(r.att) and np.isnan(r.se)
    assert len(_withheld(messages)) == 1
    return r, reason


def _flat(text):
    return " ".join(text.split())


def test_summary_shows_the_reason(withheld_fit):
    r, reason = withheld_fit
    text = _flat(r.summary())
    assert "Standard errors not available (NaN):" in text
    assert reason in text and "What helps:" in text
    assert "the cost-benefit delta, horizon 1, horizon 2, placebo lag 1" in text
    assert "delta has a standard error" not in text
    assert _flat(r.aggregate("event_study").summary()).count(reason) >= 4


def test_dataframes_show_the_reason(withheld_fit):
    r, reason = withheld_fit
    for level in ("overall", "normalized", "by_path"):
        if level == "by_path" and r.path_effects is None:
            continue
        table = r.to_dataframe(level=level)
        assert table["se"].isna().all() and len(table)
        assert table["inference_note"].str.contains(reason).all(), level
    for table in (r.to_dataframe("event_study"), r.aggregate("event_study").to_dataframe()):
        notes = table.attrs["inference_notes"]
        assert set(notes) == {-2, -1, 1, 2}
        assert all(reason in note for note in notes.values())


def test_both_event_study_tables_carry_the_reasons(withheld_fit):
    r, reason = withheld_fit
    for surface in (build_event_study_surface(r), r.aggregate("event_study")):
        assert set(surface._inference_notes) == {-2, -1, 1, 2}
        assert all(reason in note for note in surface._inference_notes.values())


def test_reports_show_the_reason(withheld_fit):
    """Neither report reads the missing test as a zero effect or a pass."""
    r, reason = withheld_fit
    dr = DiagnosticReport(r)
    report = dr.to_dict()
    assert reason in report["headline_metric"]["inference_withheld_reason"]
    assert report["headline_metric"]["value"] == pytest.approx(r.att)
    trends = report["parallel_trends"]
    assert trends["verdict"] == "inconclusive" and reason in trends["withheld_reason"]
    assert reason in dr.summary() and reason in dr.full_report()

    br = BusinessReport(r, auto_diagnostics=True)
    schema = br.to_dict()
    assert reason in schema["headline"]["inference_withheld_reason"]
    assert schema["headline"]["is_significant"] is False
    assert "inference_withheld" in {c["topic"] for c in schema["caveats"]}
    for text in (br.summary(), br.full_report()):
        assert reason in text
        assert "consistent with no effect" not in text
        assert "do not reject parallel trends" not in text


def test_honest_did_says_why_it_cannot_run(withheld_fit):
    r, reason = withheld_fit
    with pytest.raises(ValueError, match=reason):
        compute_honest_did(r)


def test_honest_did_says_why_a_horizon_that_it_needs_is_missing():
    """Horizon 2 has a standard error, but HonestDiD needs horizon 1."""
    data = generate_reversible_did_data(n_groups=20, n_periods=8, seed=2)
    data, design = _psus_change(data)
    r, _ = _fit(data, 3, **design)
    assert r.event_study_effects[2]["se"] > 0
    reason = r.event_study_effects[1]["inference_note"]
    with pytest.raises(ValueError, match="requires horizon 1") as error:
        compute_honest_did(r)
    assert f"At horizon 1: {reason}." in str(error.value)


def test_honest_did_names_the_horizons_behind_one_without_a_standard_error():
    """Horizons 2 and 4 and lag 2 have none, so horizon 3 and lag 3 go as well."""
    data = generate_reversible_did_data(n_groups=20, n_periods=8, seed=1)
    data, design = _psus_change(data)
    r, _ = _fit(data, 4, **design)
    kept = {h for h, row in r.event_study_effects.items() if np.isfinite(row["se"])}
    assert kept == {1, 3}
    with pytest.warns(UserWarning) as caught:
        honest = compute_honest_did(r)
    messages = [str(w.message) for w in caught]
    (gap,) = [m for m in messages if "Dropping non-consecutive horizons" in m]
    assert "[-3, 3]" in gap and "in between has no standard error" in gap
    (left_out,) = [m for m in messages if "HonestDiD leaves out" in m]
    assert "horizon 2, horizon 4, placebo lag 2:" in left_out
    assert honest.post_periods_used == [1] and honest.post_periods_left_out == [2, 3, 4]


@pytest.mark.parametrize("L_max", [None, 1, 2])
def test_summary_names_the_distribution_of_the_stored_interval(L_max):
    """Results pickled by 3.x have no degrees of freedom: their intervals are
    normal, and the summary must not call them t intervals."""
    r, _ = _fit(_panel({"0001111": 20, "0000000": 20}), L_max=L_max)
    assert "(t distribution)" in r.summary()
    half = stats.norm.ppf(0.975) * r.se
    state = dict(r.__dict__)
    for name in ("att", "se", "t_stat", "p_value"):
        state[f"overall_{name}"] = state.pop(name)
    del state["conf_int"], state["_overall_df"], state["inference_notes"]
    state["overall_conf_int"] = (r.att - half, r.att + half)
    state["event_study_df"] = None
    old = object.__new__(type(r))
    old.__setstate__(state)
    assert old.conf_int == (r.att - half, r.att + half)
    assert "(normal distribution)" in old.summary()
    assert "(t distribution)" not in old.summary()


def test_factor_uses_the_size_of_the_cohort_mean():
    """Two of four switchers are observed at horizon 2. All four are in the
    cohort mean, so the factor is ``sqrt(4 / 3)``, not ``sqrt(2)``."""
    data = _panel({"00111": 4, "00000": 20})
    data = data[(data["group"] > 1) | (data["period"] < 3)]
    r, _ = _fit(data, L_max=2)
    adopters, controls = _changes(data, 2, first=2)
    score = np.nan_to_num(adopters)
    variance = score.var(ddof=1) * 4 / 2**2 + controls.var(ddof=1) / 20
    assert r.event_study_effects[2]["se"] == pytest.approx(np.sqrt(variance), rel=1e-9)


def test_honest_did_uses_the_smallest_degrees_of_freedom():
    r, _ = _fit(_panel({"0001111": 40, "0000000": 4}))
    honest = compute_honest_did(r)
    assert honest.df_survey == pytest.approx(min(r.event_study_df.values()))
    r.event_study_df = None  # as in results of earlier versions: normal
    normal = compute_honest_did(r)
    assert (honest.lb, honest.ub) == (normal.lb, normal.ub)
    assert honest.ci_ub - honest.ub > 1.2 * (normal.ci_ub - normal.ub)


def _reversible(n_groups, n_periods, seed):
    data = generate_reversible_did_data(n_groups=n_groups, n_periods=n_periods, seed=seed)
    return data.assign(pw=1.0 + data["group"] % 3, psu=data["group"] // 2, state=data["group"] % 2)


def test_cumulated_effect_names_the_component_that_is_withheld():
    """The components of a cumulated effect average over the switchers of its
    last horizon. One of them can be withheld there although the same horizon
    over all its switchers has a standard error; the row says so."""
    data, design = _psus_change(_reversible(20, 8, seed=4))
    r, messages = _fit(data, L_max=3, trends_linear=True, **design)
    assert all(row["se"] > 0 for row in r.event_study_effects.values())
    row = r.linear_trends_effects[3]
    assert np.isfinite(row["effect"])
    assert_nan_inference(row)
    part = "horizon 2 over the switchers of horizon 3"
    assert f"{part}: " in row["inference_note"] and SHARE_REASON in row["inference_note"]
    assert part in r.inference_notes and part in _withheld(messages)[0]
    table = r.to_dataframe("linear_trends").set_index("horizon")
    assert table.loc[3, "inference_note"] == row["inference_note"]
    assert part in _flat(r.summary())


OPTIONS = {
    "none": {},
    "trends_linear": {"trends_linear": True},
    "trends_nonparam": {"trends_nonparam": "state"},
    "both trends": {"trends_linear": True, "trends_nonparam": "state"},
    "covariate": {"covariates": ["x"]},
    "heterogeneity": {"heterogeneity": "h"},
}


@pytest.mark.parametrize("option", OPTIONS)
def test_every_missing_standard_error_is_explained(option):
    """Small random panels, with and without paths, bootstrap and survey design:
    an estimate without a standard error has its reason in the result row, in
    the tables and in the warning, and a row with one has no such note."""
    n_missing = 0
    for seed, by_path, n_bootstrap, survey in itertools.product(
        (3, 12, 23), (None, 3), (0, 19), (None, "stay", "change")
    ):
        if by_path and n_bootstrap and survey:
            continue  # not supported
        data = _reversible(30, 8, seed)
        rng = np.random.default_rng(seed)
        data["x"], data["h"] = rng.normal(size=len(data)), rng.normal(size=30)[data["group"]]
        kwargs = dict(OPTIONS[option])
        if survey == "stay":
            kwargs["survey_design"] = SurveyDesign(weights="pw", psu="psu")
        elif survey:
            data, design = _psus_change(data)
            kwargs.update(design)
        est = {
            "by_path": by_path,
            "n_bootstrap": n_bootstrap,
            "seed": 1,
            "drop_larger_lower": False,
        }
        r, messages = _fit(data, 3, est, **kwargs)
        surfaces = [
            r.event_study_effects,
            r.placebo_event_study,
            r.normalized_effects,
            r.linear_trends_effects,
            *(path["horizons"] for path in (r.path_effects or {}).values()),
            *(r.path_placebo_event_study or {}).values(),
            *(r.path_cumulated_event_study or {}).values(),
        ]
        rows = [row for surface in surfaces for row in (surface or {}).values()]
        rows.append({"effect": r.att, "se": r.se})
        if r._inference_withheld_reason is not None:
            rows[-1]["inference_note"] = r._inference_withheld_reason
        missing = [row for row in rows if np.isfinite(row["effect"]) and np.isnan(row["se"])]
        n_missing += len(missing)
        assert all("inference_note" in row for row in missing)
        assert sum("inference_note" in row for row in rows) == len(missing)
        assert bool(missing) <= bool(_withheld(messages))
        for level in ("overall", "normalized", "linear_trends", "by_path"):
            if {
                "normalized": r.normalized_effects,
                "linear_trends": r.linear_trends_effects,
                "by_path": r.path_effects,
            }.get(level, True):
                table = r.to_dataframe(level)
                lost = np.isfinite(table["effect"]) & table["se"].isna()
                assert not lost.any() or table.loc[lost, "inference_note"].notna().all()
        table = r.to_dataframe("event_study")
        lost = np.isfinite(table["att"]) & table["se"].isna() & ~table["is_reference"]
        assert set(table.loc[lost, "event_time"]) <= set(table.attrs.get("inference_notes", {}))
    assert n_missing > 20


# --- coverage ----------------------------------------------------------------


def _coverage(paths, n_draws, L_max=1, est=None):
    """Share of draws whose 95% intervals contain the truth, over the headline
    and the horizons, and of bands that contain all horizons. Every interval
    and band must exist."""
    data = _panel(paths)
    rng = np.random.default_rng(1155)
    pointwise, band = [], []
    for _ in range(n_draws):
        data["outcome"] = rng.normal(size=len(data))
        r, _ = _fit(data, L_max, {"placebo": False, **(est or {})})
        rows = list(r.event_study_effects.values())
        intervals = [row["conf_int"] for row in rows] + [r.conf_int]
        assert np.isfinite(intervals).all()
        pointwise.append([low < 0 < high for low, high in intervals])
        if (est or {}).get("n_bootstrap"):
            bands = np.array([row["cband_conf_int"] for row in rows])
            assert bands.shape == (L_max, 2) and np.isfinite(bands).all()
            band.append(((bands[:, 0] < 0) & (0 < bands[:, 1])).all())
    return np.mean(pointwise, axis=0).min(), np.mean(band) if band else np.nan


@pytest.mark.slow
@pytest.mark.parametrize(
    "paths",
    [
        # Coverage before the correction, at horizon 1: 0.61, 0.77, 0.83, 0.82.
        {"00111": 100, "00000": 2},
        {"00111": 100, "00000": 3},
        {"00111": 100, "00000": 4},
        {**{"0" * f + "1" * (13 - f): 2 for f in range(2, 12)}, "0" * 13: 10},
    ],
    ids=["2 controls", "3 controls", "4 controls", "10 cohorts of 2"],
)
def test_intervals_cover_with_few_groups(paths):
    """600 draws: the simulation error of 0.95 is 0.009."""
    pointwise, _ = _coverage(paths, 600, L_max=2)
    assert pointwise > 0.925


@pytest.mark.slow
def test_bootstrap_intervals_and_band_cover_with_few_controls():
    """Before: 0.84 (percentile interval) and 0.67 (sup-t band)."""
    est = {"n_bootstrap": 99, "seed": 1}
    pointwise, band = _coverage({"0001111": 100, "0000000": 4}, 300, 3, est)
    assert pointwise > 0.91 and band > 0.91
