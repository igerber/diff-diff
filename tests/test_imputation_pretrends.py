"""Pre-trend surfaces of ImputationDiD: the reference period and result isolation.

- The reference period is the last pre-treatment event time that occurs in the
  data (#1204), so results without balance_e do not depend on the unit of the
  time labels.
- ``pretrend_test()`` of a result uses that result's own fit (#1203).

``TwoStageDiD`` labels its reference row by the same rule and is covered here.
"""

import copy
import gc
import pickle
import warnings
import weakref

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    ImputationDiD,
    SurveyDesign,
    TwoStageDiD,
    event_study,
)
from diff_diff.imputation_results import ImputationDiDResults
from diff_diff.results_base import build_event_study_surface
from diff_diff.utils import last_pre_event_time

COLS = ("y", "unit", "year", "cohort")


def _panel(step=1, cohorts=(4, 6, 0), n=120, n_waves=9, drop=0.0, slope=0.2, seed=3):
    """Waves 2000, 2000 + step, ...; ``cohorts`` are wave numbers (0: never treated)."""
    rng = np.random.default_rng(seed)
    unit, wave = np.repeat(np.arange(n), n_waves), np.tile(np.arange(n_waves), n)
    cohort = np.array(cohorts)[unit % len(cohorts)]
    x = rng.normal(size=len(unit))
    y = rng.normal(size=n)[unit] + 0.1 * wave + 0.4 * x + 0.3 * rng.normal(size=len(unit))
    y += (cohort > 0) * np.where(wave >= cohort, 1.0, slope * (wave - cohort + 1))
    keep = rng.random(len(unit)) >= drop
    psu = unit // 3
    return pd.DataFrame(
        {
            "unit": unit,
            "year": 2000 + step * wave,
            "cohort": np.where(cohort > 0, 2000 + step * cohort, 0),
            "y": y,
            "x": x,
            "wt": 1 + (unit % 5) / 3,
            "psu": psu,
            "stratum": psu % 3,
        }
    )[keep].reset_index(drop=True)


def _rows(surface, step=1):
    table = surface.to_dataframe()
    table["event_time"] = table["event_time"] / step
    columns = ["event_time", "att", "se", "p_value", "conf_int_lower", "conf_int_upper", "n"]
    return table[columns + ["is_reference"]].reset_index(drop=True)


SETTINGS = {
    "plain": ({}, {}, {}),
    "no never-treated": ({}, {}, {"cohorts": (4, 6, 8)}),
    "one cohort": ({}, {}, {"cohorts": (5, 0)}),
    "unbalanced": ({}, {}, {"drop": 0.15}),
    "covariate": ({}, {"covariates": ["x"]}, {}),
    "survey": ({}, {"survey_design": ("wt", "stratum", "psu")}, {}),
    "bootstrap": ({"n_bootstrap": 40, "seed": 7}, {}, {}),
    "anticipation": ({"anticipation": 1}, {}, {}),
    "horizon_max": ({"horizon_max": 3}, {}, {}),
    "no leads": ({"pretrends": False}, {}, {}),
}


def _fit(cls, step, name):
    init, fit_kwargs, data = SETTINGS[name]
    # anticipation and horizon_max are in the units of the time labels
    init = {k: v * step if k in ("anticipation", "horizon_max") else v for k, v in init.items()}
    if "survey_design" in fit_kwargs:
        weights, strata, psu = fit_kwargs["survey_design"]
        design = SurveyDesign(weights=weights, strata=strata, psu=psu)
        fit_kwargs = {"survey_design": design}
    return cls(**{"pretrends": True, **init}).fit(_panel(step, **data), *COLS, **fit_kwargs)


class TestReferencePeriodFromTheData:
    @pytest.mark.parametrize("cls", [ImputationDiD, TwoStageDiD])
    @pytest.mark.parametrize("name", list(SETTINGS))
    def test_yearly_and_two_year_labels_agree(self, cls, name):
        yearly, biennial = _fit(cls, 1, name), _fit(cls, 2, name)
        a, b = _rows(yearly.aggregate("event_study")), _rows(biennial.aggregate("event_study"), 2)
        pd.testing.assert_frame_equal(a, b, rtol=1e-9, atol=1e-11)

        reference = biennial.aggregate("event_study").reference_period
        assert reference == (-4 if name == "anticipation" else -2)
        if name != "no leads":
            leads = a[(a.event_time < 0) & ~a.is_reference]
            assert len(leads) >= 2
            # Without never-treated units a linear trend in the leads is not identified
            # (Proposition 1), so some rows are NaN - the same ones for both labels.
            if name != "no never-treated":
                assert np.isfinite(leads[["att", "se"]].to_numpy()).all()

    @pytest.mark.parametrize("name", list(SETTINGS))
    @pytest.mark.parametrize("n_leads", [None, 2])
    def test_pretrend_test_agrees_across_labels(self, name, n_leads):
        yearly = _fit(ImputationDiD, 1, name).pretrend_test(n_leads)
        biennial = _fit(ImputationDiD, 2, name).pretrend_test(n_leads)
        identified = name != "no never-treated" or n_leads == 2
        assert np.isfinite(yearly["f_stat"]) == np.isfinite(yearly["p_value"]) == identified
        for key in ("f_stat", "p_value", "df", "n_leads"):
            assert biennial[key] == pytest.approx(yearly[key], rel=1e-8, nan_ok=True), key
        assert {h // 2: v for h, v in biennial["lead_coefficients"].items()} == pytest.approx(
            yearly["lead_coefficients"], rel=1e-8, nan_ok=True
        )
        if n_leads == 2 and name != "anticipation":
            assert sorted(biennial["lead_coefficients"]) == [-6, -4]

    def test_leads_have_the_sign_of_the_trend(self):
        """Treated units rise by 0.3 a wave before treatment; there is no noise."""
        data = _panel(2, cohorts=(5, 0), slope=0.3)
        wave = (data.year - 2000) / 2
        cohort = (data.cohort - 2000) / 2
        data["y"] = data.unit + 0.1 * wave + np.where(cohort > 0, 0.3 * (wave - 4), 0.0)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Rank-deficient")
            result = ImputationDiD(pretrends=True).fit(data, *COLS)
            table = result.aggregate("event_study").to_dataframe().set_index("event_time")
        assert table.att[[-10, -8, -6, -4, -2]].tolist() == pytest.approx(
            [-1.2, -0.9, -0.6, -0.3, 0.0], abs=1e-8
        )

    def test_irregular_gaps(self):
        """Waves 2000, 2001, 2003, 2004, 2006, 2010: the cohort of 2010 is last seen at -4."""
        plain = _panel(1, cohorts=(5, 0))
        years = dict(enumerate([2000, 2001, 2003, 2004, 2006, 2010, 2011, 2015, 2016]))
        gaps = plain.assign(
            year=(plain.year - 2000).map(years), cohort=np.where(plain.cohort > 0, 2010, 0)
        )
        a = ImputationDiD(pretrends=True).fit(plain, *COLS)
        b = ImputationDiD(pretrends=True).fit(gaps, *COLS)
        table = b.aggregate("event_study").to_dataframe()
        assert table.event_time[table.is_reference].tolist() == [-4]
        assert table.event_time[table.event_time < 0].tolist() == [-10, -9, -7, -6, -4]
        np.testing.assert_allclose(table.att, a.aggregate("event_study").att, atol=1e-9)
        assert b.pretrend_test()["f_stat"] == pytest.approx(a.pretrend_test()["f_stat"])

    def test_anticipation_window_that_starts_between_waves(self):
        """anticipation=1 on two-year waves: -2 is before the window and occurs.
        anticipation=2: -2 is inside the window, so the reference is -4."""
        for anticipation, reference in ((0, -2), (1, -2), (2, -4), (3, -4)):
            est = ImputationDiD(pretrends=True, anticipation=anticipation)
            result = est.fit(_panel(2), *COLS)
            assert result.aggregate("event_study").reference_period == reference
            test = result.pretrend_test()
            assert reference not in test["lead_coefficients"]
            assert max(test["lead_coefficients"]) == reference - 2
            assert np.isfinite(test["f_stat"])

    def test_reference_label_on_every_surface(self):
        result = ImputationDiD(pretrends=True, n_bootstrap=20, seed=1).fit(_panel(2), *COLS)
        assert result.event_study_effects[-2]["is_reference"] is True
        assert -1 not in result.event_study_effects
        assert "[ref: -2]" in result.summary()
        assert build_event_study_surface(result).reference_periods == [-2]
        table = event_study(_panel(2), *COLS, estimator="BJS")
        assert table.reference_period == -2

    def test_one_unit_observed_at_minus_one_keeps_it_on_unit_spaced_data(self):
        """A cohort with a gap at -1 does not move the reference of the others."""
        data = _panel(1)
        data = data[~((data.cohort == 2004) & (data.year == 2003))]
        result = ImputationDiD(pretrends=True).fit(data, *COLS)
        assert result.aggregate("event_study").reference_period == -1

    def test_balance_e_takes_the_reference_from_the_balanced_cohorts(self):
        """Only cohort 2004 covers [0, 4]; it is not observed in 2003."""
        data = _panel(1)
        data = data[~((data.cohort == 2004) & (data.year == 2003))]
        result = ImputationDiD(pretrends=True).fit(data, *COLS)
        table = result.aggregate("event_study", balance_e=0).to_dataframe()
        leads = table[table.event_time < 0]
        assert leads.event_time.tolist() == [-4, -3, -2]
        assert leads.is_reference.tolist() == [False, False, True]
        assert np.isfinite(leads.se[:2]).all()
        # No cohort is balanced: only the reference row, at the data's own reference.
        with pytest.warns(UserWarning, match="only the reference period|only.*reference"):
            alone = result.aggregate("event_study", balance_e=2)
        assert alone.event_time.tolist() == [-1]

    def test_event_times_of_weight_zero_rows_only_are_no_leads(self):
        """Cohort 2006, alone at -5 and -6, is outside the domain (weight zero)."""
        data = _panel(1)
        data.loc[data.cohort == 2006, "wt"] = 0.0
        design = SurveyDesign(weights="wt", strata="stratum", psu="unit", nest=True)
        result = ImputationDiD(pretrends=True).fit(data, *COLS, survey_design=design)
        assert result.aggregate("event_study").event_time.min() == -4
        test = result.pretrend_test()
        assert sorted(test["lead_coefficients"]) == [-4, -3, -2]
        assert np.isfinite(test["f_stat"]) and np.isfinite(test["p_value"])

    def test_last_pre_event_time(self):
        assert last_pre_event_time([np.nan, -3, -2, -1, 0], 0) == -1
        assert last_pre_event_time([-6, -4, -2, 0], 2) == -4
        # Nothing before the window: the conventional label
        assert last_pre_event_time([0, 1], 0) == -1
        assert last_pre_event_time([-1, 0, 1], 1) == -2


class TestResultKeepsItsOwnFit:
    @staticmethod
    def _same(a, b):
        assert a.keys() == b.keys()
        assert a["f_stat"] == b["f_stat"] and a["p_value"] == b["p_value"]
        assert a["lead_coefficients"] == b["lead_coefficients"]

    @pytest.mark.parametrize("init", [{}, {"n_bootstrap": 20, "seed": 1}])
    def test_refit_does_not_change_an_earlier_result(self, init):
        est = ImputationDiD(**init)
        first = est.fit(_panel(1, slope=0.4), *COLS)
        before = first.pretrend_test()
        assert before["p_value"] < 1e-6
        other = _panel(1, slope=0.0, seed=8)
        second = est.fit(other, *COLS)
        self._same(first.pretrend_test(), before)
        self._same(second.pretrend_test(), ImputationDiD().fit(other, *COLS).pretrend_test())
        assert second.pretrend_test()["f_stat"] < before["f_stat"] / 5

    def test_set_params_does_not_change_an_earlier_result(self):
        est = ImputationDiD()
        first = est.fit(_panel(1), *COLS)
        before = first.pretrend_test()
        est.set_params(anticipation=2, rank_deficient_action="error", horizon_max=1)
        self._same(first.pretrend_test(), before)

    def test_replicate_refusal_follows_the_result(self):
        """A later replicate-weight fit must not make an earlier result refuse."""
        data = _panel(1)
        rng = np.random.default_rng(0)
        names = [f"r{i}" for i in range(8)]
        for name in names:
            data[name] = data.wt * rng.choice([0.5, 1.5], size=120)[data.unit]
        est = ImputationDiD()
        first = est.fit(data, *COLS)
        design = SurveyDesign(weights="wt", replicate_weights=names, replicate_method="BRR")
        second = est.fit(data, *COLS, survey_design=design)
        assert np.isfinite(first.pretrend_test()["f_stat"])
        with pytest.raises(NotImplementedError, match="replicate"):
            second.pretrend_test()

    def test_copies_and_pickles_are_independent_of_the_estimator(self):
        est = ImputationDiD()
        first = est.fit(_panel(1), *COLS)
        size = len(pickle.dumps(first))
        copies = [copy.deepcopy(first), copy.copy(first), pickle.loads(pickle.dumps(first))]
        est.fit(
            pd.concat([_panel(1), _panel(1, seed=9).assign(unit=lambda d: d.unit + 500)]), *COLS
        )
        # The second, larger panel is not carried along
        assert len(pickle.dumps(first)) == size
        before = first.pretrend_test()
        for other in copies:
            self._same(other.pretrend_test(), before)

    def test_result_does_not_keep_the_estimator_alive(self):
        est = ImputationDiD()
        result = est.fit(_panel(1), *COLS)
        ref = weakref.ref(est)
        del est
        gc.collect()
        assert ref() is None
        assert np.isfinite(result.pretrend_test()["f_stat"])

    def test_result_without_fit_data_asks_for_a_refit(self):
        fitted = ImputationDiD().fit(_panel(1), *COLS)
        bare = copy.copy(fitted)
        bare._aggregation_kit = None
        assert isinstance(bare, ImputationDiDResults)
        with pytest.raises(RuntimeError, match="Re-fit"):
            bare.pretrend_test()


def _mixed(cohorts=(2011, 2008, 0), step=2, n_waves=9, n=150, seed=3, slope=0.2):
    """Waves 2000, 2000 + step, ...; ``cohorts`` are calendar years, also between waves.

    Treated units rise by ``slope`` a wave before their treatment.
    """
    rng = np.random.default_rng(seed)
    unit, wave = np.repeat(np.arange(n), n_waves), np.tile(np.arange(n_waves), n)
    year, cohort = 2000 + step * wave, np.array(cohorts)[unit % len(cohorts)]
    since = (year - cohort) / step
    x = rng.normal(size=len(unit))
    y = rng.normal(size=n)[unit] + 0.1 * wave + 0.4 * x + 0.3 * rng.normal(size=len(unit))
    y += np.where(cohort > 0, np.where(since >= 0, 1.0, slope * since), 0.0)
    psu = unit // 3
    return pd.DataFrame(
        {
            "unit": unit,
            "year": year,
            "cohort": cohort,
            "y": y,
            "x": x,
            "wt": 1 + (unit % 5) / 3,
            "psu": psu,
            "stratum": psu % 3,
        }
    )


def _table(result, **kwargs):
    return result.aggregate("event_study", **kwargs).to_dataframe().set_index("event_time")


GROUPS = pytest.mark.filterwarnings("ignore:ImputationDiD. the treated cohorts form")


class TestGroupsOfCohortsWithoutACommonEventTime:
    """Each group of cohorts linked by common event times has its own reference."""

    def test_warning_names_groups_and_references(self):
        result = ImputationDiD(pretrends=True).fit(_mixed((2011, 2008, 2012, 0)), *COLS)
        pattern = (
            r"form 2 groups .*\(cohort 2011: event time -1; cohorts 2008, 2012: event time -2\)"
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Rank-deficient")
            with pytest.warns(UserWarning, match=pattern):
                table = _table(result)
            with pytest.warns(UserWarning, match=pattern):
                test = result.pretrend_test()
        assert table.index[table.is_reference].tolist() == [-2, -1]
        leads = table[(table.index < 0) & ~table.is_reference]
        assert np.isfinite(leads[["att", "se", "p_value"]].to_numpy()).all()
        assert test["lead_coefficients"] == pytest.approx(leads.att.to_dict())
        assert test["df"] == test["n_leads"] == len(leads)
        assert np.isfinite(test["f_stat"])

    def test_one_group_has_one_reference_and_no_warning(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="ImputationDiD: the treated cohorts form")
            result = ImputationDiD(pretrends=True).fit(_mixed((2012, 2008, 0)), *COLS)
            assert result.aggregate("event_study").reference_period == -2
            result.pretrend_test()

    @GROUPS
    @pytest.mark.parametrize("covariates", [None, ["x"]])
    def test_single_cohort_groups_equal_separate_fits(self, covariates):
        """The leads of a one-cohort group saturate its untreated rows, so without a
        covariate the group's leads are those of its cohort and the never-treated alone."""
        data = _mixed()
        both = _table(ImputationDiD(pretrends=True).fit(data, *COLS, covariates=covariates))
        for cohort in (2011, 2008):
            alone = data[data.cohort.isin([cohort, 0])]
            fit = ImputationDiD(pretrends=True).fit(alone, *COLS, covariates=covariates)
            leads = _table(fit).query("event_time < 0")
            assert len(leads) >= 4
            tolerance = 1e-8 if covariates is None else 0.05
            np.testing.assert_allclose(both.att[leads.index], leads.att, atol=tolerance)
            assert (both.is_reference[leads.index] == leads.is_reference).all()

    @GROUPS
    @pytest.mark.parametrize("drop", [0.0, 0.1])
    def test_leads_equal_a_direct_regression(self, drop):
        """Three groups on waves three apart, two cohorts in one of them."""
        data = _mixed((2011, 2013, 2018, 2015, 0), step=3, n=200)
        data = data[np.random.default_rng(0).random(len(data)) >= drop]
        table = _table(ImputationDiD(pretrends=True).fit(data, *COLS, covariates=["x"]))
        assert table.index[table.is_reference].tolist() == [-3, -2, -1]

        untreated = data[(data.cohort == 0) | (data.year < data.cohort)]
        since = np.where(untreated.cohort > 0, untreated.year - untreated.cohort, 99)
        leads = [h for h in sorted(set(since)) if h < -3]
        design = np.column_stack(
            [since == h for h in leads]
            + [untreated.x]
            + [untreated.unit == u for u in untreated.unit.unique()]
            + [untreated.year == t for t in sorted(untreated.year.unique())[1:]]
        ).astype(float)
        assert np.linalg.matrix_rank(design) == design.shape[1]
        coef = np.linalg.lstsq(design, untreated.y.to_numpy(), rcond=None)[0]
        reported = table.att[(table.index < 0) & ~table.is_reference]
        assert reported.index.tolist() == leads
        np.testing.assert_allclose(reported, coef[: len(leads)], atol=1e-7)

    @GROUPS
    def test_joint_test_does_not_depend_on_the_reference(self, monkeypatch):
        """Leaving out another lead of each group gives the same F over all leads."""
        result = ImputationDiD().fit(_mixed((2011, 2013, 2008, 0)), *COLS)
        expected = result.pretrend_test()
        original = ImputationDiD._reference_and_leads
        for omitted in ({-3, -2}, {-1, -8}, {-7, -6}):

            def other(self, *args, _omitted=omitted, **kwargs):
                references, leads = original(self, *args, **kwargs)
                groups = zip(sorted(_omitted), references.values())
                return dict(groups), sorted({*leads, *references} - _omitted)

            from diff_diff.imputation_aggregation import _ImputationAggregationMixin

            with monkeypatch.context() as patch:
                patch.setattr(_ImputationAggregationMixin, "_reference_and_leads", other)
                test = result.pretrend_test()
            assert omitted.isdisjoint(test["lead_coefficients"])
            assert test["df"] == expected["df"]
            assert test["f_stat"] == pytest.approx(expected["f_stat"], rel=1e-7)

    @GROUPS
    def test_windows(self):
        data = _mixed()  # leads of 2011: -3 ... -11, of 2008: -4, -6, -8
        full = ImputationDiD(pretrends=True).fit(data, *COLS)
        assert sorted(full.pretrend_test(1)["lead_coefficients"]) == [-3]
        two = full.pretrend_test(2)
        assert sorted(two["lead_coefficients"]) == [-4, -3] and np.isfinite(two["f_stat"])
        # A reference outside the window is still shown; no lead is left.
        narrow = _table(ImputationDiD(pretrends=True, horizon_max=1).fit(data, *COLS))
        assert narrow.index[narrow.index < 0].tolist() == [-2, -1]
        assert narrow.is_reference[[-2, -1]].all()
        # Only one group has a lead in the window.
        three = _table(ImputationDiD(pretrends=True, horizon_max=3).fit(data, *COLS))
        assert three.index[three.index < 0].tolist() == [-3, -2, -1]
        assert np.isfinite(three.se[-3])

    @GROUPS
    def test_group_whose_only_pre_period_is_its_reference(self):
        """Cohort 2002 is untreated in 2000 only."""
        data = _mixed((2011, 2002, 0))
        result = ImputationDiD(pretrends=True).fit(data, *COLS)
        table = _table(result)
        assert table.index[table.is_reference].tolist() == [-2, -1]
        alone = ImputationDiD(pretrends=True).fit(data[data.cohort != 2002], *COLS)
        leads = _table(alone).query("event_time < 0")
        np.testing.assert_allclose(table.att[leads.index], leads.att, atol=1e-8)
        assert np.isfinite(result.pretrend_test()["f_stat"])

    @GROUPS
    def test_anticipation(self):
        """The window [-2, -1] moves the references to -3 and -4."""
        table = _table(ImputationDiD(pretrends=True, anticipation=2).fit(_mixed(), *COLS))
        assert table.index[table.is_reference].tolist() == [-4, -3]
        assert table.n[[-2, -1]].tolist() == [50, 50]  # effects in the window, not leads

    @GROUPS
    def test_balance_e_groups_only_the_balanced_cohorts(self):
        """Yearly waves. 2005 and 2004 cover [0, 3]; they share no earlier event time."""
        data = _mixed((2005, 2004, 0), step=1, n_waves=8)
        data = data[~((data.cohort == 2005) & ~data.year.isin([2002, 2004, 2005, 2006, 2007]))]
        data = data[~((data.cohort == 2004) & data.year.isin([2001, 2003]))]
        result = ImputationDiD(pretrends=True, horizon_max=2).fit(data, *COLS)
        table = _table(result, balance_e=0)
        assert table.index[table.index < 0].tolist() == [-2, -1]
        assert table.is_reference[[-2, -1]].all()
        # Nobody covers [-3, 2]: no leads, the references of all cohorts.
        with pytest.warns(UserWarning, match="only the reference period|only the\\s+reference"):
            alone = _table(result, balance_e=3)
        assert alone.index.tolist() == [-2, -1] and alone.is_reference.all()

    @GROUPS
    def test_survey_groups_come_from_rows_with_positive_weight(self):
        data = _mixed((2011, 2008, 2012, 0), n=240)
        design = SurveyDesign(weights="wt", strata="stratum", psu="psu")
        result = ImputationDiD(pretrends=True).fit(data, *COLS, survey_design=design)
        table = _table(result)
        assert table.index[table.is_reference].tolist() == [-2, -1]
        leads = table[(table.index < 0) & ~table.is_reference]
        assert np.isfinite(leads[["att", "se"]].to_numpy()).all()
        assert np.isfinite(result.pretrend_test()["p_value"])

        data.loc[data.cohort == 2011, "wt"] = 0.0
        domain = ImputationDiD(pretrends=True).fit(data, *COLS, survey_design=design)
        assert domain.aggregate("event_study").reference_period == -2
        assert all(h % 2 == 0 for h in domain.pretrend_test()["lead_coefficients"])

    @GROUPS
    def test_without_never_treated_units_the_test_stays_undefined(self):
        """A linear trend in the leads is not identified (Proposition 1)."""
        result = ImputationDiD(pretrends=True).fit(_mixed((2011, 2008, 2014, 2013)), *COLS)
        with pytest.warns(UserWarning, match="Rank-deficient"):
            test = result.pretrend_test()
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])

    @GROUPS
    def test_label_free_of_leads_with_pretrends_false(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="ImputationDiD: the treated cohorts form")
            table = _table(ImputationDiD().fit(_mixed(), *COLS))
        assert table.index[table.is_reference].tolist() == [-2, -1]
        with_leads = _table(ImputationDiD(pretrends=True).fit(_mixed(), *COLS))
        post = table.index[table.index >= 0]
        pd.testing.assert_frame_equal(table.loc[post], with_leads.loc[post])

    @GROUPS
    def test_every_surface_marks_both_references(self):
        init = {"pretrends": True, "n_bootstrap": 20, "seed": 1}
        result = ImputationDiD(**init).fit(_mixed(), *COLS)
        marked = [h for h, row in result.event_study_effects.items() if row.get("is_reference")]
        assert sorted(marked) == [-2, -1]
        assert "[ref: -2]" in result.summary() and "[ref: -1]" in result.summary()
        for surface in (
            build_event_study_surface(result),
            result.aggregate("event_study"),
            event_study(_mixed(), *COLS, estimator="BJS"),
        ):
            assert surface.reference_periods == [-2, -1]
            assert surface.reference_period is None
            assert surface.to_dict()["reference_periods"] == [-2, -1]
        analytical = _table(ImputationDiD(pretrends=True).fit(_mixed(), *COLS))
        leads = [h for h in analytical.index if h < 0]
        np.testing.assert_allclose(_table(result).att[leads], analytical.att[leads])
        np.testing.assert_allclose(_table(result).se[leads], analytical.se[leads])

    @GROUPS
    @pytest.mark.parametrize("route", ["result", "container"])
    def test_plot_marks_both_references(self, route):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from diff_diff import plot_event_study

        result = ImputationDiD(pretrends=True, n_bootstrap=20, seed=1).fit(_mixed(), *COLS)
        source = result if route == "result" else result.aggregate("event_study")
        ax = plot_event_study(source, show=False)
        hollow = sorted(
            float(np.asarray(line.get_xdata())[0])
            for line in ax.get_lines()
            if len(line.get_xdata()) == 1 and line.get_markerfacecolor() in ("white", "none")
        )
        ticks = dict(zip(ax.get_xticks(), (t.get_text() for t in ax.get_xticklabels())))
        assert [ticks[x] for x in hollow] == ["-2", "-1"]
        plt.close("all")
        with pytest.raises(ValueError, match="multiple reference rows"):
            plot_event_study(source, reference_period=-4, show=False)

    @GROUPS
    @pytest.mark.parametrize("reference", [None, -2, -1])
    @pytest.mark.parametrize("route", ["result", "container"])
    @pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
    def test_no_interval_at_any_reference(self, backend, route, reference):
        library = pytest.importorskip(backend)
        from diff_diff import plot_event_study

        result = ImputationDiD(pretrends=True, n_bootstrap=20, seed=1).fit(_mixed(), *COLS)
        source = result if route == "result" else result.aggregate("event_study")
        labels = sorted(result.event_study_effects)
        if backend == "matplotlib":
            library.use("Agg")
            import matplotlib.pyplot as plt

            ax = plot_event_study(source, reference_period=reference, show=False)
            ticks = dict(zip(ax.get_xticks(), (t.get_text() for t in ax.get_xticklabels())))
            segments = [s for c in ax.collections for s in getattr(c, "get_segments", list)()]
            with_interval = {ticks[s[0][0]] for s in segments if np.isfinite(s).all()}
            plt.close("all")
        else:
            fig = plot_event_study(source, reference_period=reference, backend=backend, show=False)
            with_interval = {
                str(labels[int(x)])
                for trace in fig.data
                if trace.name not in ("Effect", "Reference")
                for x, y in zip(trace.x, trace.y)
                if x is not None and y is not None and np.isfinite(y)
            }
        assert with_interval == {str(h) for h in labels if h not in (-2, -1)}

    @pytest.mark.parametrize("route", ["result", "container"])
    def test_naming_a_marked_reference_changes_nothing(self, route):
        library = pytest.importorskip("plotly")
        assert library
        from diff_diff import plot_event_study

        result = ImputationDiD(pretrends=True, n_bootstrap=20, seed=1).fit(_mixed(), *COLS)
        source = result if route == "result" else result.aggregate("event_study")
        figures = [
            plot_event_study(source, reference_period=r, backend="plotly", show=False).to_dict()
            for r in (None, -2, -1)
        ]
        assert figures[0] == figures[1] == figures[2]

    @pytest.mark.parametrize("route", ["result", "container"])
    def test_naming_a_marked_reference_changes_nothing_in_matplotlib(self, route):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from diff_diff import plot_event_study

        result = ImputationDiD(pretrends=True, n_bootstrap=20, seed=1).fit(_mixed(), *COLS)
        source = result if route == "result" else result.aggregate("event_study")
        drawn = []
        for reference in (None, -2, -1):
            ax = plot_event_study(source, reference_period=reference, show=False)
            lines = [np.asarray(line.get_xydata(), dtype=float) for line in ax.get_lines()]
            assert not any(len(p) == 2 and p[0, 0] == p[1, 0] for p in lines)  # no vertical line
            segments = [s for c in ax.collections for s in getattr(c, "get_segments", list)()]
            assert segments
            drawn.append([*lines, *segments])
            plt.close("all")
        for other in drawn[1:]:
            assert len(other) == len(drawn[0])
            for a, b in zip(drawn[0], other):
                np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
    def test_chained_did_accepts_its_own_references(self, backend):
        pytest.importorskip(backend)
        from diff_diff import ChainedDiD, plot_event_study

        rng = np.random.default_rng(2)
        data = pd.DataFrame(
            [(u, t, (0, 4, 10)[u % 3]) for u in range(90) for t in (1, 4, 9, 10)],
            columns=["unit", "year", "cohort"],
        )
        data["y"] = rng.normal(size=len(data))
        surface = ChainedDiD().fit(data, *COLS).aggregate("event_study")
        assert sorted(surface.reference_periods) == [-3, -1]

        def draw(reference):
            return plot_event_study(
                surface, reference_period=reference, backend=backend, show=False
            )

        if backend == "plotly":
            assert draw(None).to_dict() == draw(-3).to_dict() == draw(-1).to_dict()
        else:
            import matplotlib.pyplot as plt

            lines = [
                [line.get_xydata().tolist() for line in draw(r).get_lines()] for r in (None, -3, -1)
            ]
            plt.close("all")
            np.testing.assert_equal(lines[1:], [lines[0], lines[0]])
        with pytest.raises(ValueError, match="reference"):
            draw(0)

    def test_two_stage_rows_are_not_measured_from_a_reference(self):
        """TwoStageDiD leads are Stage-1 residual means: no group needs a reference,
        and the row at -2 stays an estimate."""
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Rank-deficient")
            table = _table(TwoStageDiD(pretrends=True).fit(_mixed(), *COLS))
        assert table.index[table.is_reference].tolist() == [-1]
        assert np.isfinite(table.loc[table.index != -1, ["att", "se"]].to_numpy()).all()


class TestJointTestNeedsAFullRankCovariance:
    """With G clusters the covariance of the leads has rank G - 1 at most."""

    @staticmethod
    def _fit(level, n_groups, scale=1.0, cohorts=(2008, 2009, 2012, 0)):
        data = _mixed(cohorts, step=1, n_waves=13, seed=1)
        data["state"] = data.unit // len(cohorts) % n_groups
        data["one"] = 1.0
        data["y"] *= scale
        if level == "cluster":
            return ImputationDiD(cluster="state", pretrends=True).fit(data, *COLS)
        design = SurveyDesign(weights="one", psu="state")
        return ImputationDiD(pretrends=True).fit(data, *COLS, survey_design=design)

    @pytest.mark.parametrize("cohorts", [(2008, 2009, 2012, 0), (2008, 0)])
    @pytest.mark.parametrize(
        "level, count", [("cluster", "3 clusters in 'state'"), ("survey", "3 PSUs")]
    )
    def test_more_leads_than_rank(self, level, count, cohorts):
        result = self._fit(level, 3, cohorts=cohorts)
        with pytest.warns(UserWarning, match=rf"rank 2 of \d+ .*{count}.*n_leads="):
            test = result.pretrend_test()
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        assert test["n_leads"] == len(test["lead_coefficients"]) > 2
        assert np.isfinite(list(test["lead_coefficients"].values())).all()
        leads = _table(result).query("event_time < 0 and not is_reference")
        assert np.isfinite(leads[["att", "se", "p_value"]].to_numpy()).all()

    @pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
    @pytest.mark.parametrize("level", ["cluster", "survey"])
    @pytest.mark.parametrize("n_groups", [3, 6, 9])
    def test_as_many_leads_as_rank(self, n_groups, level, scale):
        result = self._fit(level, n_groups, scale)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="ImputationDiD: the joint pre-trend test")
            test = result.pretrend_test(n_groups - 1)
        assert test["df"] == n_groups - 1 and test["f_stat"] > 0
        assert 0 <= test["p_value"] <= 1

    def test_leads_of_very_different_scale(self, monkeypatch):
        """F is the same when single leads (and their SEs) are in units 1e8 apart."""
        from diff_diff.imputation_aggregation import _ImputationAggregationMixin

        result = self._fit("cluster", 6)
        expected = result.pretrend_test(5)
        original = _ImputationAggregationMixin._compute_lead_coefficients
        scale = np.array([1e-8, 1.0, 1e4, 1e8, 1.0])

        def rescaled(self, *args, **kwargs):
            effects, gamma, vcov = original(self, *args, **kwargs)
            return effects, gamma * scale, vcov * np.outer(scale, scale)

        monkeypatch.setattr(_ImputationAggregationMixin, "_compute_lead_coefficients", rescaled)
        assert result.pretrend_test(5)["f_stat"] == pytest.approx(expected["f_stat"], rel=1e-6)

    def test_clusters_that_are_whole_cohorts(self):
        """One cluster per cohort: no lead has a variance, so there is no joint test."""
        data = _mixed((2008, 0), step=1, seed=1)
        data["whole"] = data.cohort
        result = ImputationDiD(cluster="whole").fit(data, *COLS)
        for n_leads in (1, 2, 3, None):
            with pytest.warns(UserWarning, match="rests on a single 'whole' cluster"):
                test = result.pretrend_test(n_leads)
            assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])

    @pytest.mark.parametrize("survey", [False, True])
    @pytest.mark.parametrize("step", [1, 2])
    def test_one_cluster_per_arm_on_an_unbalanced_panel(self, step, survey):
        """Both cluster scores are exactly zero; one missing row slows the demeaning."""
        d = pd.DataFrame([(u, w) for u in range(8) for w in range(3)], columns=["unit", "wave"])
        arm = d.unit % 2
        d["y"] = (d.unit + 4 * d.wave) % 7 + 0.5 * arm * (d.wave == 0)
        d["year"], d["cohort"] = 2000 + step * d.wave, (2000 + 2 * step) * arm
        d["arm"], d["wt"] = arm, 1.0
        d = d[(d.unit != 0) | (d.wave != 1)]
        design = {"survey_design": SurveyDesign(weights="wt", psu="arm")} if survey else {}
        est = ImputationDiD(cluster=None if survey else "arm", pretrends=True)
        result = est.fit(d, *COLS, **design)
        with pytest.warns(UserWarning, match="rests on a single") as caught:
            test = result.pretrend_test()
        assert not [w for w in caught if "rounding level" in str(w.message)]
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        assert test["lead_coefficients"] == pytest.approx({-2 * step: -0.375})
        lead = _table(result).loc[-2 * step]
        assert lead.att == pytest.approx(-0.375)
        assert np.isnan(lead[["se", "p_value", "conf_int_lower"]].astype(float)).all()

    @pytest.mark.parametrize("step", [1, 2])
    @pytest.mark.parametrize("psu", ["arm", "block"])
    def test_survey_design_without_degrees_of_freedom(self, step, psu):
        """No variance (one PSU per arm) or a real one: no joint test either way."""
        d = pd.DataFrame([(u, w) for u in range(8) for w in range(3)], columns=["unit", "wave"])
        d["arm"], d["block"], d["wt"] = d.unit % 2, d.unit // 2, 1.0
        d["y"] = (d.unit + 4 * d.wave) % 7 + 0.5 * d.arm * (d.wave == 0)
        d["year"], d["cohort"] = 2000 + step * d.wave, (2000 + 2 * step) * d.arm
        d = d[(d.unit != 0) | (d.wave != 1)]
        design = SurveyDesign(weights="wt", psu=psu, strata=psu, lonely_psu="adjust")
        result = ImputationDiD(pretrends=True).fit(d, *COLS, survey_design=design)
        with pytest.warns(UserWarning, match="no degrees of freedom") as caught:
            test = result.pretrend_test()
        assert not [w for w in caught if "rests on" in str(w.message)]
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        assert test["lead_coefficients"] == pytest.approx({-2 * step: -0.375})
        lead = _table(result).loc[-2 * step]
        assert lead.att == pytest.approx(-0.375)
        assert lead.se > 0.01 if psu == "block" else np.isnan(lead.se)
        inference = lead[["t_stat", "p_value", "conf_int_lower", "conf_int_upper"]]
        assert np.isnan(inference.astype(float)).all()

        # Without the first wave of the never-treated units, the only lead is a period dummy.
        dropped = d[(d.arm == 1) | (d.wave > 0)]
        est = ImputationDiD(pretrends=True, rank_deficient_action="silent")
        result = est.fit(dropped, *COLS, survey_design=design)
        with pytest.warns(UserWarning, match="no degrees of freedom"):
            test = result.pretrend_test()
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        assert np.isnan(test["lead_coefficients"][-2 * step])

    @pytest.mark.parametrize("step", [1, 2])
    def test_one_cluster_per_arm_on_three_waves(self, step):
        rng = np.random.default_rng(1)
        data = pd.DataFrame(
            [
                (u, 2000 + step * t, (2000 + 2 * step) * (u % 2))
                for u in range(60)
                for t in range(3)
            ],
            columns=["unit", "year", "cohort"],
        )
        data["arm"] = data.unit % 2
        data["y"] = rng.normal(size=len(data))
        result = ImputationDiD(cluster="arm", pretrends=True).fit(data, *COLS)
        with pytest.warns(UserWarning) as caught:
            test = result.pretrend_test()
        told = [str(w.message) for w in caught if "NaN" in str(w.message)]
        assert len(told) == 1
        assert f"treated side of event time {-2 * step} rests on a single 'arm' cluster" in told[0]
        assert "The joint test is undefined" in told[0] and "n_leads" not in told[0]
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        assert np.isfinite(test["lead_coefficients"][-2 * step])
        with pytest.warns(UserWarning, match="rests on a single 'arm' cluster"):
            lead = _table(result).loc[-2 * step]
        assert np.isfinite(lead.att) and np.isnan(lead[["se", "p_value"]].astype(float)).all()

    @pytest.mark.parametrize(
        "case, rank",
        [
            ("no strata", 5),
            ("strata", 3),
            ("strata, one fully sampled", 2),
            ("strata, one of weight zero", 2),
            ("two PSUs of positive weight", 1),
            ("single PSUs removed", 2),
            ("single PSUs adjusted", 5),
            ("no PSUs", 8),
        ],
    )
    def test_rank_of_the_survey_variance(self, case, rank):
        """Six PSUs: the design decides how many leads can be tested together."""
        from diff_diff.imputation_aggregation import _ImputationAggregationMixin

        data = _mixed((2008, 0), step=1, n_waves=13, seed=1)
        data["psu"] = data.unit // 2 % 6
        data["stratum"] = data.psu // 2
        if case.startswith("single"):
            data["stratum"] = np.array([0, 0, 0, 1, 2, 3])[data.psu]
        data["n_pop"] = np.where(data.stratum == 0, 2, 100)
        zero = {"strata, one of weight zero": [0, 1], "two PSUs of positive weight": [2, 3, 4, 5]}
        data["w"] = np.where(data.psu.isin(zero.get(case, [])), 0.0, 1.0)
        design = {"weights": "w"}
        if case != "no PSUs":
            design["psu"] = "psu"
        if case.startswith(("strata", "single")):
            design["strata"] = "stratum"
        if case.endswith("fully sampled"):
            design["fpc"] = "n_pop"
        if case.startswith("single"):
            design["lonely_psu"] = "adjust" if rank == 5 else "remove"
        result = ImputationDiD().fit(data, *COLS, survey_design=SurveyDesign(**design))

        # The bound itself: variances that are rounding error can look like full rank.
        bookkeeping = result._aggregation_kit.bookkeeping
        untreated = bookkeeping["omega_0_mask"].to_numpy()
        design_rows = (
            bookkeeping["survey_weights"][untreated],
            bookkeeping["resolved_survey"],
            np.flatnonzero(untreated),
        )
        check = _ImputationAggregationMixin._require_full_rank_leads
        check(np.eye(rank), "unit", None, *design_rows)
        if case != "no PSUs":
            with pytest.warns(UserWarning, match=f"rank {rank} at most.* 6 PSUs"):
                with pytest.raises(np.linalg.LinAlgError):
                    check(np.eye(rank + 1), "unit", None, *design_rows)
            with pytest.warns(UserWarning, match="joint pre-trend test is undefined"):
                test = result.pretrend_test(rank + 1)
            assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        assert 0 < result.pretrend_test(rank if rank < 5 else 2)["f_stat"] < 1e6

    def test_rank_formula_against_the_design_variance(self):
        """The rank equals that of the variance of every contrast between two PSUs."""
        from diff_diff.survey import _compute_stratified_psu_meat, _design_variance_rank

        rng = np.random.default_rng(0)
        seen = set()
        for _ in range(400):
            n = int(rng.integers(3, 25))
            data = pd.DataFrame({"psu": rng.integers(0, rng.integers(2, 9), n), "w": 1.0})
            data["stratum"] = rng.integers(0, rng.integers(1, 5), 9)[data.psu]
            sizes = data.groupby("stratum").psu.nunique()
            design = {"weights": "w", "lonely_psu": rng.choice(["remove", "certainty", "adjust"])}
            by_row = rng.random() < 0.2
            if not by_row:
                design["psu"] = "psu"
            if rng.random() < 0.7:
                design["strata"] = "stratum"
                sizes = data.groupby("stratum").size() if by_row else sizes
                population = sizes + rng.choice([0, 5], len(sizes))
                data["n_pop"] = data.stratum.map(population)
            else:
                data["n_pop"] = (n if by_row else data.psu.nunique()) + rng.choice([0, 5])
            if rng.random() < 0.5:
                design["fpc"] = "n_pop"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                resolved = SurveyDesign(**design).resolve(data)
            supported = rng.random(len(data)) < rng.choice([0.4, 1.0])
            rows = np.flatnonzero(supported)
            first = data.iloc[rows].drop_duplicates(None if by_row else "psu").index.to_numpy()
            if by_row:
                first = rows
            if len(first) < 2:
                continue
            contrasts = np.zeros((n, len(first) - 1))
            contrasts[first[0]] = -1.0
            contrasts[first[1:], np.arange(len(first) - 1)] = 1.0
            meat, _, _ = _compute_stratified_psu_meat(contrasts, resolved)
            expected = np.linalg.matrix_rank(meat, tol=1e-9, hermitian=True)
            assert _design_variance_rank(resolved, rows) == expected, (design, data, rows)
            seen.add(int(expected))
        assert len(seen) > 5

    @GROUPS
    def test_unidentified_leads_give_the_rank_warning_only(self):
        result = ImputationDiD().fit(_mixed((2011, 2008, 2014, 2013)), *COLS)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="ImputationDiD: the joint pre-trend test")
            warnings.filterwarnings("error", message="pretrend_test: no variance")
            with pytest.warns(UserWarning, match="Rank-deficient"):
                assert np.isnan(result.pretrend_test()["f_stat"])


class TestBalanceUsesRowsOfPositiveWeight:
    """``balance_e`` in a survey fit: units of weight zero do not balance a cohort."""

    DESIGN = SurveyDesign(weights="wt", strata="stratum", psu="psu")

    @staticmethod
    def _data(case):
        data = _mixed((2006, 2004, 0), step=1)
        zero = data.unit % 5 == 0
        if case == "cohort":  # 2006 has event time 1 on weight zero only; 2004 lacks -1
            zero &= data.cohort == 2006
            drop = (data.cohort == 2006) & (data.year == 2007) & ~zero
            drop |= (data.cohort == 2004) & (data.year == 2003)
        else:  # the last horizon, 4, occurs on weight zero only
            drop = (data.cohort == 2004) & (data.year == 2008) & ~zero
        data["wt"] = np.where(zero, 0.0, data.wt)
        return data[~drop]

    @pytest.mark.parametrize("case, horizon_max", [("cohort", 2), ("window", None)])
    @pytest.mark.parametrize("cls", [ImputationDiD, TwoStageDiD])
    def test_equal_to_the_fit_without_these_rows(self, cls, case, horizon_max):
        data = self._data(case)
        est = cls(pretrends=True, horizon_max=horizon_max)
        tables = [
            _table(est.fit(d, *COLS, survey_design=self.DESIGN), balance_e=0)
            for d in (data, data[data.wt > 0])
        ]
        full, domain = tables
        # A horizon without an estimate is NaN or left out.
        full, domain = (t[t.is_reference | t.att.notna()] for t in (full, domain))
        columns = ["att", "se", "is_reference"]
        pd.testing.assert_frame_equal(full[columns], domain[columns], rtol=1e-8)
        assert full.index.max() == (2 if case == "cohort" else 3)

    @pytest.mark.parametrize("survey", [False, True])
    @pytest.mark.parametrize("cls", [ImputationDiD, TwoStageDiD])
    def test_the_reference_comes_from_the_balanced_cohorts(self, cls, survey):
        data = _mixed((2006, 2004, 0), step=1)
        drop = (data.cohort == 2006) & (data.year == 2007)  # not balanced
        data = data[~(drop | ((data.cohort == 2004) & (data.year == 2003)))]
        kwargs = {"survey_design": self.DESIGN} if survey else {}
        est = cls(pretrends=True, horizon_max=2)
        table = _table(est.fit(data, *COLS, **kwargs), balance_e=0)
        assert table.index[table.is_reference].tolist() == [-2]
        assert -1 not in table.index
        assert (table.att[-2], table.att.notna().all()) == (0.0, True)

    @pytest.mark.parametrize("pretrends", [False, True])
    @pytest.mark.parametrize("cls", [ImputationDiD, TwoStageDiD])
    def test_a_window_of_weight_zero_only_balances_no_cohort(self, cls, pretrends):
        """Only treated units of weight zero are seen from -1 to the last horizon, 2."""
        data = _mixed((2006, 0), step=1, n_waves=10)
        zero = (data.cohort > 0) & (data.unit % 5 == 0)
        gap = (data.cohort > 0) & (data.year - data.cohort).between(-1, 2)
        data["wt"] = np.where(zero, 0.0, data.wt)
        data = data[zero | ~gap]
        est = cls(pretrends=pretrends, horizon_max=2)
        fit = est.fit(data, *COLS, survey_design=self.DESIGN)
        with pytest.warns(UserWarning, match="balance_e=1"):
            table = _table(fit, balance_e=1)
        assert table.is_reference.tolist() == [True]

    @pytest.mark.parametrize("survey", [None, "JK1"])
    @pytest.mark.parametrize("cls", [ImputationDiD, TwoStageDiD])
    def test_a_window_that_ends_before_balance_e_balances_no_cohort(self, cls, survey):
        """The treated are seen at -2 (anticipation) and long after, but not from -1 to 5."""
        data = _mixed((2006, 2005, 0), step=1, n_waves=13)
        rel = data.year - data.cohort
        gone = rel.between(-1, 5) | ((data.cohort == 2005) & (rel == -2))
        data = data[~((data.cohort > 0) & gone)].reset_index(drop=True)
        kwargs = {}
        if survey:
            names = [f"rep{r}" for r in range(10)]
            for r, name in enumerate(names):
                data[name] = np.where(data.unit // 3 % 10 == r, 0.0, data.wt * 10 / 9)
            kwargs["survey_design"] = SurveyDesign(
                weights="wt", replicate_weights=names, replicate_method="JK1"
            )
        fit = cls(anticipation=2, horizon_max=5).fit(data, *COLS, **kwargs)
        with pytest.warns(UserWarning, match="balance_e=1"):
            table = _table(fit, balance_e=1)
        assert table.is_reference.tolist() == [True]

    def test_an_empty_event_time_of_the_window_keeps_its_row(self):
        data = _mixed((2006, 2004, 0), step=1)
        drop = (data.cohort == 2006) & (data.year == 2007)
        data = data[~(drop | ((data.cohort == 2004) & (data.year == 2003)))]
        est = TwoStageDiD(pretrends=True, horizon_max=2, anticipation=1)
        rows = est.fit(data, *COLS).aggregate("event_study", balance_e=0).to_dataframe()
        row = rows.set_index("event_time").loc[-1]
        assert np.isnan(row["att"]) and row["n"] == 0

    def test_one_cluster_raises(self):
        data = _mixed((2006, 0), step=1).assign(one=1)
        result = ImputationDiD(cluster="one").fit(data, *COLS)
        with pytest.raises(ValueError, match="at least 2 clusters"):
            result.pretrend_test(1)

    @pytest.mark.parametrize("n_bootstrap", [0, 25])
    @pytest.mark.parametrize("cls", [ImputationDiD, TwoStageDiD])
    def test_a_lead_on_weight_zero_only_is_left_out(self, cls, n_bootstrap):
        data = _mixed((2006, 0), step=1)
        zero = data.unit % 5 == 0
        data = data[~((data.cohort == 2006) & (data.year == 2005) & ~zero)]
        data["wt"] = np.where(data.unit % 5 == 0, 0.0, data.wt)
        est = cls(pretrends=True, n_bootstrap=n_bootstrap, seed=1)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*[Rr]ank.deficient")
            full = _table(est.fit(data, *COLS, survey_design=self.DESIGN))
        domain = _table(est.fit(data[data.wt > 0], *COLS, survey_design=self.DESIGN))
        assert -1 not in full.index and full.is_reference[-2]
        pd.testing.assert_series_equal(full.att, domain.att, rtol=1e-8)

    @pytest.mark.parametrize("cls", [ImputationDiD, TwoStageDiD])
    def test_replicates_keep_the_balance_of_the_full_sample(self, cls):
        """Only replicate group 0 has cohort 2006 at event time 1. Its jackknife
        replicate still averages both cohorts at the other event times."""
        data = _mixed((2006, 2004, 0), step=1, n=120).reset_index(drop=True)
        group = data.unit // 3 % 10
        data = data[(data.cohort != 2006) | (data.year != 2007) | (group == 0)]
        group = data.unit // 3 % 10
        names = [f"rep{r}" for r in range(10)]
        for r, name in enumerate(names):
            data[name] = np.where(group == r, 0.0, data.wt * 10 / 9)
        design = SurveyDesign(weights="wt", replicate_weights=names, replicate_method="JK1")
        fit = cls(horizon_max=2).fit(data, *COLS, survey_design=design)
        balanced, every = _table(fit, balance_e=0), _table(fit)
        # Both cohorts are balanced, so nothing changes against the plain table.
        np.testing.assert_allclose(balanced.att[[0, 2]], every.att[[0, 2]], rtol=1e-10)
        np.testing.assert_allclose(balanced.se[[0, 2]], every.se[[0, 2]], rtol=1e-10)

    def test_bootstrap_uses_the_same_cohorts(self):
        """The bootstrap's cluster sums per horizon use the balanced cohorts as well."""
        data = self._data("cohort")
        sums = []
        for d in (data, data[data.wt > 0]):
            est = ImputationDiD(horizon_max=2)
            result = est.fit(d, *COLS, survey_design=self.DESIGN)
            bk = dict(result._aggregation_kit.bookkeeping)
            weights, omega_1 = bk["survey_weights"], bk["omega_1_mask"].values
            names = "df outcome unit time first_treat covariates omega_0_mask omega_1_mask unit_fe "
            names += "time_fe grand_mean delta_hat cluster_var kept_cov_mask treatment_groups"
            psi = est._precompute_bootstrap_psi(
                **{name: bk[name] for name in names.split()},
                working_cols=bk["working_cols"],
                overall_weights=weights[omega_1] / weights[omega_1].sum(),
                event_study_effects={0: {"effect": 1.0, "n_obs": 1}},
                group_effects=None,
                tau_hat=bk["df"][bk["working_cols"]["tau_hat"]].values[omega_1],
                balance_e=0,
                survey_weights_0=weights[bk["omega_0_mask"].values],
                survey_weights_1=weights[omega_1],
            )
            by_cluster = pd.Series(psi["event_study"][0], index=psi["overall"][1])
            sums.append(by_cluster[by_cluster.abs() > 1e-12])
        pd.testing.assert_series_equal(sums[0], sums[1], rtol=1e-6)


class TestLeadsWithoutInference:
    def _single_psu_strata(self):
        data = _panel(cohorts=(4, 6, 0))
        return data.assign(stratum=data.psu)

    def test_zero_degrees_of_freedom_keep_the_standard_errors(self):
        """No inference is possible anyway, so a small SE is not judged as rounding."""
        design = SurveyDesign(weights="wt", strata="stratum", psu="psu", lonely_psu="adjust")
        data = self._single_psu_strata()
        est = ImputationDiD(pretrends=True)
        plain = _table(est.fit(data, *COLS, survey_design=design))
        small = data.assign(y=1 + 1e-12 * data.y)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*rounding")
            table = _table(est.fit(small, *COLS, survey_design=design))
        leads = (table.index < 0) & ~table.is_reference
        assert leads.sum() >= 3
        assert (table.se[leads] > 0).all() and table.p_value[leads].isna().all()
        np.testing.assert_allclose(table.se[leads], 1e-12 * plain.se[leads], rtol=0.01)

    def test_single_psu_warns_in_the_joint_test(self):
        data = _panel(cohorts=(4, 6, 0)).assign(one=1)
        result = ImputationDiD().fit(
            data, *COLS, survey_design=SurveyDesign(weights="wt", psu="one")
        )
        with pytest.warns(UserWarning, match="no variance is available for the lead"):
            test = result.pretrend_test()
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        assert np.isfinite(list(test["lead_coefficients"].values())).all()


@pytest.mark.parametrize("drop", [0.0, 0.3])
def test_event_times_without_a_lead_join_the_baseline(drop):
    """A lead is measured from the omitted event times, pooled by the regression."""
    data = _panel(cohorts=(5, 0), slope=0.4, drop=drop)
    result = ImputationDiD(pretrends=True, horizon_max=2).fit(data, *COLS)
    before = data[(data.cohort == 0) | (data.year < data.cohort)]
    event = np.where(before.cohort > 0, before.year - before.cohort, 0)

    def regression(leads):
        dummies = [pd.get_dummies(before[c], dtype=float).to_numpy() for c in ("unit", "year")]
        X = np.column_stack([*[(event == h).astype(float) for h in leads], *dummies])
        beta = np.linalg.lstsq(X, before.y.to_numpy(), rcond=None)[0]
        return dict(zip(leads, beta))

    every = result.pretrend_test()["lead_coefficients"]  # horizon_max does not apply
    assert every == pytest.approx(regression([-5, -4, -3, -2]), rel=1e-8)
    one = result.pretrend_test(n_leads=1)["lead_coefficients"]
    assert one == pytest.approx(regression([-2]), rel=1e-8)
    assert _table(result).att[-2] == pytest.approx(one[-2], rel=1e-8)
    assert every[-2] < 0 < one[-2]
