"""SunAbraham(control_group="last_cohort"): the last-treated cohort as control (Eq. 27).

The contract: every number equals that of a default fit on a panel prepared by hand, cut
before the last cohort's treatment (less anticipation), with that cohort never treated.
"""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    CallawaySantAnna,
    SunAbraham,
    SurveyDesign,
    compute_pretrends_power,
    simulate_power,
)

COLUMNS = dict(outcome="y", unit="unit", time="time", first_treat="g")
REPLICATES = [f"r{k}" for k in range(10)]
LAST = "last_cohort"


def make_panel(cohorts=(3, 5, 7, 8), n_units=96, n_periods=9, missing=0.0, seed=0):
    """Units of the cohorts in turn (0: never treated); two units of each cohort a cluster."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), n_periods)
    time = np.tile(np.arange(1, n_periods + 1), n_units)
    g = np.asarray(cohorts)[unit % len(cohorts)]
    effect = np.where((g > 0) & (time >= g), 1 + 0.2 * (time - g) + 0.4 * (g == 3), 0.0)
    data = pd.DataFrame(
        {
            "unit": unit,
            "time": time,
            "g": g,
            "x": rng.normal(size=len(unit)),
            "c": unit // (2 * len(cohorts)),
            "s": (unit // (2 * len(cohorts))) % 2,
            "w": 1.0 + unit % 3,
            "fpc": 400.0,
            "lat": 30 + (unit % 12) * 0.1,
            "lon": -90 + (unit // 12) * 0.1,
        }
    )
    noise = rng.normal(scale=0.5, size=len(unit))
    data["y"] = rng.normal(size=n_units)[unit] + 0.2 * time + effect + 0.3 * data["x"] + noise
    for k, name in enumerate(REPLICATES):
        data[name] = np.where(data["c"] % len(REPLICATES) == k, 0.0, data["w"] * 10 / 9)
    return data[rng.random(len(data)) >= missing].reset_index(drop=True)


def by_hand(data, anticipation=0):
    last = data["g"].max()
    cut = data[data["time"] < last - anticipation].copy()
    cut["cohort"] = cut["g"].where(cut["g"] < last, 0)
    return cut


def quiet_fit(estimator, data, **fit):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data, **{**COLUMNS, **fit})


def both(data, settings=None, **fit):
    settings = settings or {}
    cut = by_hand(data, settings.get("anticipation", 0))
    return (
        quiet_fit(SunAbraham(control_group=LAST, **settings), data, **fit),
        quiet_fit(SunAbraham(**settings), cut, **{**fit, "first_treat": "cohort"}),
    )


def assert_same(a, b):
    """Every number the two fits report is the same, to the last digit."""
    left, right = a.to_dict(), b.to_dict()
    assert left.pop("control_group") == LAST and right.pop("control_group") == "never_treated"
    left.pop("control_cohort")
    assert left.keys() == right.keys()
    for key, value in left.items():
        assert value == right[key] or (value != value and right[key] != right[key]), key
    pd.testing.assert_frame_equal(a.to_dataframe(), b.to_dataframe(), check_exact=True)
    assert a.cohort_effects.keys() == b.cohort_effects.keys()
    for cell, row in a.cohort_effects.items():
        np.testing.assert_array_equal(
            [row["effect"], row["se"]],
            [b.cohort_effects[cell]["effect"], b.cohort_effects[cell]["se"]],
        )
    assert a.cohort_weights == b.cohort_weights
    assert list(a.groups) == list(b.groups) and list(a.time_periods) == list(b.time_periods)
    assert a.reference_event_times == b.reference_event_times
    if b.event_study_vcov is None:
        assert a.event_study_vcov is None
    else:
        np.testing.assert_array_equal(a.event_study_vcov, b.event_study_vcov)
    if b.survey_metadata is None:
        assert a.survey_metadata is None
    else:
        assert vars(a.survey_metadata) == vars(b.survey_metadata)


CONLEY = dict(
    vcov_type="conley",
    conley_coords=("lat", "lon"),
    conley_cutoff_km=40,
    conley_lag_cutoff=1,
)
SETTINGS = {
    "default": {},
    "hc2": dict(vcov_type="hc2"),
    "hc2_bm": dict(vcov_type="hc2_bm"),
    "classical": dict(vcov_type="classical"),
    "conley": CONLEY,
    "cluster": dict(cluster="c"),
    "unclustered": dict(cluster=False),
    "fixed shares": dict(cohort_shares="fixed"),
    "anticipation": dict(anticipation=1),
    "bootstrap": dict(n_bootstrap=25, seed=1),
}
DESIGNS = {
    "weights": (dict(weights="w"), {}),
    "frequency weights": (dict(weights="w", weight_type="fweight"), {}),
    "frequency weights, rao-wu": (
        dict(weights="w", weight_type="fweight"),
        dict(n_bootstrap=25, seed=1),
    ),
    "strata, psu, fpc": (dict(weights="w", strata="s", psu="c", fpc="fpc"), {}),
    "clusters as psu": (dict(weights="w", strata="s"), dict(cluster="c")),
    "rao-wu": (dict(weights="w", strata="s", psu="c"), dict(n_bootstrap=25, seed=1)),
    "replicates": (
        dict(weights="w", replicate_weights=REPLICATES, replicate_method="JK1"),
        {},
    ),
    "replicates, unclustered": (
        dict(weights="w", replicate_weights=REPLICATES, replicate_method="JK1"),
        dict(cluster=False),
    ),
}
WITHOUT, WITH = (3, 5, 7, 8), (0, 3, 5, 8)


class TestEqualsThePanelPreparedByHand:
    @pytest.mark.parametrize("cohorts", [WITHOUT, WITH], ids=["no never", "never"])
    @pytest.mark.parametrize("missing", [0.0, 0.15])
    @pytest.mark.parametrize("name", list(SETTINGS))
    def test_settings(self, name, missing, cohorts):
        a, b = both(make_panel(cohorts, missing=missing), SETTINGS[name])
        assert np.isfinite([a.att, a.se, a.p_value]).all()
        assert_same(a, b)

    @pytest.mark.parametrize("cohorts", [WITHOUT, WITH], ids=["no never", "never"])
    @pytest.mark.parametrize("name", list(DESIGNS))
    def test_survey_designs(self, name, cohorts):
        design, settings = DESIGNS[name]
        a, b = both(make_panel(cohorts), settings, survey_design=SurveyDesign(**design))
        assert np.isfinite([a.att, a.se]).all()
        assert_same(a, b)

    def test_covariates(self):
        assert_same(*both(make_panel(missing=0.1), covariates=["x"]))

    def test_cohort_column_as_clusters_or_strata(self):
        """The last cohort and the never-treated units stay two clusters, or two strata."""
        data = make_panel((0, 3, 5, 7, 8), n_units=100)
        a, b = both(data, dict(cluster="g"))
        assert a.n_clusters == 5
        assert_same(a, b)
        a, b = both(data, survey_design=SurveyDesign(weights="w", strata="g"))
        assert a.survey_metadata.n_strata == 5
        assert_same(a, b)

    def test_last_cohort_missing_in_one_period(self):
        data = make_panel()
        data = data[~((data["g"] == 8) & (data["time"] == 5))]
        with pytest.warns(UserWarning, match="no control observation at that calendar period"):
            a = SunAbraham(control_group=LAST).fit(data, **COLUMNS)
        assert_same(*both(data))
        rows = a.to_dataframe().set_index("event_time")
        assert rows[["att", "se"]].isna().all(axis=1).any()
        assert rows["se"].notna().any()

    def test_last_cohort_of_one_unit(self):
        """Its outcomes cannot show how the control side varies, unless others are controls."""
        data = make_panel()
        alone = data[(data["g"] != 8) | (data["unit"] == 3)]
        a, b = both(alone)
        assert np.isfinite(a.att) and np.isnan([a.se, a.p_value, *a.conf_int]).all()
        assert_same(a, b)
        data = make_panel(WITH)
        a, b = both(data[(data["g"] != 8) | (data["unit"] == 3)])
        assert np.isfinite([a.att, a.se]).all()
        assert_same(a, b)

    def test_last_cohort_in_one_sampling_unit(self):
        data = make_panel()
        data.loc[data["g"] == 8, "c"] = 99
        design = SurveyDesign(weights="w", psu="c")
        a, b = both(data, survey_design=design)
        assert np.isfinite(a.att) and np.isnan([a.se, a.p_value, *a.conf_int]).all()
        assert_same(a, b)


class TestTheEstimate:
    def test_cells_and_averages_follow_the_paper(self):
        """Equation 29 from cell means, and averages by the cohorts' numbers of units."""
        data = make_panel((3, 3, 5, 7, 8), n_units=100)
        fit = SunAbraham(control_group=LAST).fit(data, **COLUMNS)
        mean = data.groupby(["g", "time"])["y"].mean()
        cells = {
            (g, t - g): (mean[g, t] - mean[g, g - 1]) - (mean[8, t] - mean[8, g - 1])
            for g in (3, 5, 7)
            for t in range(1, 8)
            if t != g - 1
        }
        assert fit.cohort_effects.keys() == cells.keys()
        for cell, value in cells.items():
            assert fit.cohort_effects[cell]["effect"] == pytest.approx(value, abs=1e-10)
        units = {3: 40, 5: 20, 7: 20}
        rows = fit.to_dataframe().query("not is_reference").set_index("event_time")["att"]
        for e, att in rows.items():
            at = {g: n for g, n in units.items() if (g, e) in cells}
            pooled = sum(n * cells[g, e] for g, n in at.items()) / sum(at.values())
            assert att == pytest.approx(pooled, abs=1e-10)
        after = {(g, e): units[g] for g, e in cells if e >= 0}
        overall = sum(n * cells[c] for c, n in after.items()) / sum(after.values())
        assert fit.att == pytest.approx(overall, abs=1e-10)
        assert (fit.control_cohort, fit.n_control_units, fit.n_treated_units) == (8, 20, 80)
        assert list(fit.groups) == [3, 5, 7] and max(fit.time_periods) == 7

    @pytest.mark.parametrize("cohorts", [WITHOUT, WITH], ids=["no never", "never"])
    def test_same_cells_as_callaway_santanna(self, cohorts):
        data = make_panel(cohorts)
        fit = SunAbraham(control_group=LAST).fit(data, **COLUMNS)
        other = CallawaySantAnna().fit(by_hand(data), **{**COLUMNS, "first_treat": "cohort"})
        cells = {(g, t): row["effect"] for (g, t), row in other.group_time_effects.items()}
        compared = 0
        for (g, e), row in fit.cohort_effects.items():
            if e >= 0:
                assert row["effect"] == pytest.approx(cells[g, g + e], abs=1e-9)
                compared += 1
        assert compared > 5

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "shares, missing",
        [((0, 0.35, 0.25, 0.2, 0.2), 0), ((0, 0.35, 0.25, 0.2, 0.2), 0.2)]
        + [((0.2, 0.3, 0.2, 0.15, 0.15), 0)],
        ids=["no never", "no never, missing rows", "never"],
    )
    def test_recovers_the_effect(self, shares, missing):
        """Bias, standard errors and coverage over 300 panels with effects that differ."""
        cohorts = np.array([0, 3, 5, 7, 8])

        def effect(g, t):
            return (g > 0) * (t >= g) * (1 + 0.3 * (t - g) + 0.4 * (g == 3))

        cells = [(p, effect(g, t)) for p, g in zip(shares, cohorts) for t in range(g, 8) if g > 0]
        truth = sum(p * value for p, value in cells) / sum(p for p, _ in cells)
        estimates, errors, covered = [], [], []
        for seed in range(300):
            rng = np.random.default_rng(seed)
            g = np.repeat(rng.choice(cohorts, 200, p=shares), 9)
            time = np.tile(np.arange(1, 10), 200)
            data = pd.DataFrame({"unit": np.repeat(np.arange(200), 9), "time": time, "g": g})
            level = np.repeat(rng.normal(size=200), 9) + 0.2 * time
            data["y"] = level + effect(g, time) + rng.normal(scale=0.5, size=len(data))
            data = data[rng.random(len(data)) >= missing]
            fit = SunAbraham(control_group=LAST).fit(data, **COLUMNS)
            estimates.append(fit.att)
            errors.append(fit.se)
            covered.append(fit.conf_int[0] <= truth <= fit.conf_int[1])
        spread = np.std(estimates, ddof=1)
        assert abs(np.mean(estimates) - truth) < 3 * spread / np.sqrt(300)
        assert 0.9 < np.mean(errors) / spread < 1.1
        assert 0.91 <= np.mean(covered) <= 0.98


class TestRefusedAndReported:
    @pytest.mark.parametrize("cohorts, found", [((0, 5), 1), ((5,), 1), ((0,), 0)])
    def test_needs_two_treated_cohorts(self, cohorts, found):
        with pytest.raises(ValueError, match=f"at least two treated cohorts.*data have {found}"):
            SunAbraham(control_group=LAST).fit(make_panel(cohorts), **COLUMNS)

    def test_needs_two_periods(self):
        with pytest.raises(ValueError, match="before period 2, .*Fewer than two periods"):
            SunAbraham(control_group=LAST).fit(make_panel((1, 2)), **COLUMNS)

    @pytest.mark.parametrize("cohorts", [WITHOUT, WITH], ids=["no never", "never"])
    def test_last_cohort_must_be_seen_before_its_treatment(self, cohorts):
        data = make_panel(cohorts)
        data = data[(data["g"] != 8) | (data["time"] >= 8)]
        with pytest.raises(ValueError, match=r"last-treated cohort \(8\) is not observed before"):
            SunAbraham(control_group=LAST).fit(data, **COLUMNS)

    @pytest.mark.parametrize("cohorts", [(7, 8), (1, 7, 8)], ids=["plain", "one is excluded"])
    def test_needs_a_period_after_treatment(self, cohorts):
        """Cohort 1 has such periods, but it is excluded: it has none before treatment."""
        with pytest.raises(ValueError, match="'last_cohort'.*before 7, and no other cohort"):
            quiet_fit(SunAbraham(control_group=LAST, anticipation=1), make_panel(cohorts))

    def test_periods_after_treatment_must_have_weight(self):
        data = make_panel((5, 8))
        late = data["unit"] % 4 == 0
        data.loc[late, "w"] = 0.0
        data = data[late | (data["g"] == 8) | (data["time"] < 5)]
        with pytest.raises(ValueError, match="no effect can be estimated"):
            quiet_fit(SunAbraham(control_group=LAST), data, survey_design=SurveyDesign(weights="w"))

    def test_a_cohort_inside_the_anticipation_gap_keeps_its_leads(self):
        fit = quiet_fit(SunAbraham(control_group=LAST, anticipation=1), make_panel())
        assert max(e for g, e in fit.cohort_effects if g == 7) == -1
        assert max(e for g, e in fit.cohort_effects if g == 3) == 3

    def test_units_without_a_used_row(self):
        data = make_panel()
        late = data["unit"].isin([0, 1])
        data = data[~late | (data["time"] >= 8)]
        with pytest.warns(UserWarning, match=r"before period 8\. 2 unit\(s\) have no row there"):
            fit = SunAbraham(control_group=LAST).fit(data, **COLUMNS)
        assert fit.n_treated_units + fit.n_control_units == data["unit"].nunique() - 2
        for design in (
            dict(weights="w"),
            dict(weights="w", replicate_weights=REPLICATES, replicate_method="JK1"),
        ):
            with pytest.raises(NotImplementedError, match=r"2 unit\(s\) have no row there"):
                quiet_fit(
                    SunAbraham(control_group=LAST), data, survey_design=SurveyDesign(**design)
                )

    @pytest.mark.parametrize("vcov_type", ["hc1", "classical", "hc2", "hc2_bm"])
    @pytest.mark.parametrize("group", [LAST, "never_treated"])
    def test_categorical_units_without_a_used_row(self, group, vcov_type):
        """Their labels are no columns of the regression."""
        data = make_panel((3, 5, 7, 8) if group == LAST else (0, 3, 5))
        late = data["unit"].isin([0, 1])
        labelled = data.assign(unit=data["unit"].astype("category"))
        keep = ~late | (data["time"] >= 8) if group == LAST else ~late
        settings = dict(control_group=group, vcov_type=vcov_type, rank_deficient_action="error")
        a, b = (quiet_fit(SunAbraham(**settings), frame[keep]) for frame in (data, labelled))
        assert (a.att, a.n_treated_units, a.n_control_units) == (
            b.att,
            b.n_treated_units,
            b.n_control_units,
        )
        assert a.se == pytest.approx(b.se, rel=1e-12)

    @pytest.mark.parametrize("cluster", [False, "unit_half", "labels"])
    def test_sampling_units_that_lose_all_rows(self, cluster):
        data = make_panel()
        data["unit_half"] = 2 * data["unit"] + (data["time"] >= 8)
        # Before pandas 3, groupby counts the categories without a row too
        data["labels"] = data["unit_half"].astype("category")
        design = SurveyDesign(weights="w")
        with pytest.raises(NotImplementedError, match="some sampling units"):
            quiet_fit(SunAbraham(control_group=LAST, cluster=cluster), data, survey_design=design)

    def test_nothing_is_dropped_when_the_last_cohort_adopts_after_the_panel(self):
        data = make_panel((3, 5, 12))
        fit = quiet_fit(
            SunAbraham(control_group=LAST, cluster=False),
            data,
            survey_design=SurveyDesign(weights="w"),
        )
        assert fit.n_obs == len(data) and fit.control_cohort == 12 and np.isfinite(fit.se)


class TestInput:
    def test_bad_values_that_the_entry_checks_see(self):
        data = make_panel()
        data.loc[data["time"] == 9, "w"] = -1.0
        with pytest.raises(ValueError, match="non-negative"):
            quiet_fit(SunAbraham(control_group=LAST), data, survey_design=SurveyDesign(weights="w"))
        data = make_panel()
        data["c"] = data["c"].where(data["time"] < 9)
        with pytest.raises(ValueError, match="NA/NaN"):
            quiet_fit(SunAbraham(control_group=LAST, cluster="c"), data)

    def test_other_values_in_unused_rows_do_not_matter(self):
        data = make_panel()
        clean = quiet_fit(SunAbraham(control_group=LAST, **CONLEY), data)
        data.loc[data["time"] == 9, "lat"] = np.nan
        fit = quiet_fit(SunAbraham(control_group=LAST, **CONLEY), data)
        assert (fit.att, fit.se) == (clean.att, clean.se)
        settings = dict(control_group=LAST, cluster="c", n_bootstrap=25, seed=1)
        clean = quiet_fit(SunAbraham(**settings), data)
        data.loc[data["time"] == 9, "c"] = 0
        fit = quiet_fit(SunAbraham(**settings), data)
        assert (fit.att, fit.se) == (clean.att, clean.se)

    def test_survey_argument_errors_are_the_usual_ones(self):
        data = make_panel()
        for design, error, text in (
            (SurveyDesign(weights="absent"), ValueError, "absent"),
            ({"weights": "w"}, TypeError, "SurveyDesign instance"),
        ):
            with pytest.raises(error, match=text):
                quiet_fit(SunAbraham(control_group=LAST), data, survey_design=design)

    def test_inf_marks_never_treated_too(self):
        zero = make_panel(WITH)
        inf = zero.assign(g=zero["g"].astype(float).replace(0, np.inf))
        a, b = (quiet_fit(SunAbraham(control_group=LAST), d) for d in (zero, inf))
        assert (a.att, a.se, a.n_control_units) == (b.att, b.se, b.n_control_units)
        assert a.control_cohort == b.control_cohort == 8

    def test_a_last_cohort_without_weight_is_not_the_control(self):
        data = make_panel((3, 5, 7, 8))
        data.loc[data["g"] == 8, "w"] = 0.0
        design = SurveyDesign(weights="w")
        fit = quiet_fit(SunAbraham(control_group=LAST), data, survey_design=design)
        assert fit.control_cohort == 7 and list(fit.groups) == [3, 5]
        other = quiet_fit(SunAbraham(control_group=LAST), data[data["g"] < 8], survey_design=design)
        assert fit.att == pytest.approx(other.att, abs=1e-10)
        # The units of cohort 8 stay in the design, but they are not among the controls
        assert fit.n_control_units == other.n_control_units == 24
        assert fit.survey_metadata.n_psu == 96 and other.survey_metadata.n_psu == 72

    def test_the_data_are_not_changed(self):
        data = make_panel()
        data["_cohort"] = 1
        before = data.copy()
        quiet_fit(SunAbraham(control_group=LAST), data, covariates=["x"])
        pd.testing.assert_frame_equal(data, before)

    def test_the_setting_is_checked_everywhere(self):
        estimator = SunAbraham(control_group=LAST)
        assert estimator.get_params()["control_group"] == LAST
        assert SunAbraham().set_params(control_group=LAST).control_group == LAST
        for value, text in (
            ("last", "'never_treated' or 'last_cohort', got 'last'"),
            (None, "got"),
        ):
            with pytest.raises(ValueError, match=text):
                SunAbraham(control_group=value)
        # Assigned on the object, or from a pickle of an earlier version
        estimator.control_group = "not_yet_treated"
        estimator = pickle.loads(pickle.dumps(estimator))
        with pytest.raises(ValueError, match="control_group='last_cohort'"):
            estimator.fit(make_panel(), **COLUMNS)

    def test_default_names_the_option_when_no_unit_is_never_treated(self):
        with pytest.raises(ValueError, match="No never-treated units.*control_group='last_cohort'"):
            SunAbraham().fit(make_panel(), **COLUMNS)


class TestCovariateTiedToTheTreatment:
    """A covariate that the rows used cannot separate from a cohort's treatment (#1452)."""

    MATCH = "SunAbraham cannot tell"

    def texts(self, data, covariates=("program",), fit=None, **settings):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = SunAbraham(**settings).fit(
                data, **COLUMNS, covariates=list(covariates), **(fit or {})
            )
        return results, [str(w.message) for w in caught if self.MATCH in str(w.message)]

    def test_varies_separately_only_in_the_dropped_periods(self):
        data = make_panel(cohorts=(3, 6), n_periods=8)
        program = (data["g"] == 3) & (data["time"] == 3)
        data["program"] = np.where(program, 1.0, (data["g"] == 6) & (data["time"] >= 6))
        data["y"] += 5 * data["program"]
        results, texts = self.texts(data, control_group=LAST)
        assert len(texts) == 1
        assert "effect(s) (3, 0) (cohort" in texts[0] and "covariate(s) 'program'," in texts[0]
        # The treatment adds 1.4 in that cell, the program 5
        assert results.event_study_effects[0]["effect"] == pytest.approx(6.4, abs=0.5)

    @pytest.mark.parametrize("scale", [0.1, 10.0])
    @pytest.mark.parametrize("name", ["default", "hc2_bm", "classical", "conley", "bootstrap"])
    def test_every_variance_type(self, name, scale):
        """Whichever of the two columns the fit leaves out."""
        data = make_panel(cohorts=(0, 3, 5), missing=0.1)
        data["program"] = scale * ((data["g"] == 3) & (data["time"] == 4))
        results, texts = self.texts(data, ("x", "program"), **SETTINGS[name])
        assert len(texts) == 1
        assert "effect(s) (3, 1) (cohort" in texts[0] and "covariate(s) 'program'," in texts[0]
        assert np.isfinite(results.cohort_effects[3, 0]["effect"])
        assert not self.texts(data, rank_deficient_action="silent", **SETTINGS[name])[1]

    def test_only_rows_with_weight_separate(self):
        data = make_panel(cohorts=(0, 3, 5))
        data["program"] = 1.0 * ((data["g"] == 3) & (data["time"] >= 3))
        data.loc[data["unit"] == 0, "program"] = 1.0 * (data["time"] >= 5)
        assert not self.texts(data)[1]
        data.loc[data["unit"] == 0, "w"] = 0.0
        text = self.texts(data, fit=dict(survey_design=SurveyDesign(weights="w")))[1]
        assert len(text) == 1 and "(3, 6)" in text[0] and "(5, " not in text[0]

    @pytest.mark.parametrize("name", ["default", "hc2_bm"])
    @pytest.mark.parametrize("missing", [0.0, 0.15])
    def test_silent_for_other_collinear_covariates(self, name, missing):
        data = make_panel(cohorts=(0, 3, 5), missing=missing)
        data = data.assign(twice=2 * data["x"], of_unit=data["unit"] % 7.0, of_time=data["time"])
        covariates = ("x", "twice", "of_unit", "of_time")
        results, texts = self.texts(data, covariates, **SETTINGS[name])
        assert not texts and np.isfinite(results.p_value)


class TestResults:
    def test_control_cohort_is_reported(self):
        fit = quiet_fit(SunAbraham(control_group=LAST, anticipation=1), make_panel())
        assert type(fit.control_cohort) is int
        assert json.loads(json.dumps(fit.to_dict()["control_cohort"])) == 8
        assert "Control cohort:" in fit.summary() and "only periods before 7" in fit.summary()
        default = quiet_fit(SunAbraham(), make_panel(WITH))
        assert default.control_cohort is None and "control_cohort" not in default.to_dict()
        assert "Control cohort" not in default.summary()
        state = {k: v for k, v in vars(default).items() if k != "control_cohort"}
        old = type(default).__new__(type(default))
        old.__setstate__(state)
        assert old.control_cohort is None and "Control cohort" not in old.summary()

    def test_fallback_reference_names_control_units(self):
        data = make_panel()
        data = data[~((data["g"] == 8) & (data["time"] == 4))]
        with pytest.warns(UserWarning, match="no control unit is observed at that"):
            SunAbraham(control_group=LAST).fit(data, **COLUMNS)
        with pytest.raises(ValueError, match="no control observation at that"):
            data = make_panel()
            data = data[~((data["g"] == 8) & (data["time"] == 5))]
            quiet_fit(SunAbraham(control_group=LAST, rank_deficient_action="error"), data)

    def test_pretrends_power(self):
        a, b = both(make_panel())
        assert compute_pretrends_power(a).mdv == compute_pretrends_power(b).mdv

    def test_power_simulation_says_why_it_fails(self):
        """The built-in data have one cohort, unless cohort_periods names more."""
        with pytest.raises(RuntimeError, match="at least two treated cohorts"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                simulate_power(
                    SunAbraham(control_group=LAST), n_simulations=3, seed=1, progress=False
                )
