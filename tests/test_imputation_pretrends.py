"""Pre-trend surfaces of ImputationDiD: the reference period and result isolation.

- The reference period is the last pre-treatment event time that occurs in the
  data (#1204), so results without balance_e do not depend on the unit of the
  time labels.
- ``pretrend_test()`` of a result uses that result's own fit (#1203).

``TwoStageDiD`` labels its reference row by the same rule and is covered here.
"""

import copy
import gc
import itertools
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
            # Without never-treated units not every lead is identified (Proposition 1),
            # so some rows are NaN - the same ones for both labels.
            if name != "no never-treated":
                assert np.isfinite(leads[["att", "se"]].to_numpy()).all()

    @pytest.mark.parametrize("name", list(SETTINGS))
    @pytest.mark.parametrize("n_leads", [None, 2])
    def test_pretrend_test_agrees_across_labels(self, name, n_leads):
        yearly = _fit(ImputationDiD, 1, name).pretrend_test(n_leads)
        biennial = _fit(ImputationDiD, 2, name).pretrend_test(n_leads)
        assert np.isfinite(yearly["f_stat"]) and np.isfinite(yearly["p_value"])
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


def _adopted_by_all(cohorts=(4, 6, 8), seed=1, n_waves=8, n_each=40):
    """The panel of #1228: periods 1 to 8, no pre-trend; without a 0 in ``cohorts``
    every unit is treated at some point."""
    rng = np.random.default_rng(seed)
    cohort, n = np.repeat(cohorts, n_each), n_each * len(cohorts)
    data = pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n), n_waves),
            "year": np.tile(np.arange(1, n_waves + 1), n),
            "cohort": np.repeat(cohort, n_waves),
        }
    )
    treated = (data.cohort > 0) & (data.year >= data.cohort)
    data["y"] = np.repeat(rng.normal(size=n), n_waves) + 0.2 * data.year + treated
    data["y"] += rng.normal(size=len(data))
    data["x"] = np.random.default_rng(0).normal(size=len(data))
    data["state"] = data.unit % 12
    data["wt"] = 1.0 + data.unit % 3
    data["stratum"] = data.state % 2
    return data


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
    def test_without_never_treated_units_the_identified_leads_are_tested(self):
        """A linear trend in the leads is not identified (Proposition 1)."""
        result = ImputationDiD(pretrends=True).fit(_mixed((2011, 2008, 2014, 2013)), *COLS)
        with pytest.warns(UserWarning, match="are left out"):
            test = result.pretrend_test()
        kept = [h for h, c in test["lead_coefficients"].items() if np.isfinite(c)]
        assert test["df"] == test["n_leads"] == len(kept) < len(test["lead_coefficients"])
        assert np.isfinite(test["f_stat"]) and np.isfinite(test["p_value"])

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
        """F is the same when the variances of the single directions are far apart."""
        from diff_diff.imputation_aggregation import _ImputationAggregationMixin

        result = self._fit("cluster", 6)
        expected = result.pretrend_test(5)
        original = _ImputationAggregationMixin._compute_lead_coefficients
        scale = np.array([1e-3, 1.0, 1e2, 1e3, 1.0])

        def rescaled(self, *args, **kwargs):
            # The test uses the coefficients in the orthonormal basis, the last ones.
            *rows, (beta, vcov, noise) = original(self, *args, **kwargs)
            return *rows, (beta * scale, vcov * np.outer(scale, scale), noise)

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
        check(np.eye(rank), np.zeros((rank, rank)), "unit", None, *design_rows)
        if case != "no PSUs":
            with pytest.warns(UserWarning, match=f"rank {rank} of {rank + 1} at most.* 6 PSUs"):
                with pytest.raises(np.linalg.LinAlgError):
                    check(
                        np.eye(rank + 1), np.zeros((rank + 1, rank + 1)), "unit", None, *design_rows
                    )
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

    def test_rank_counts_the_identified_leads_only(self):
        """No never-treated units: 4 of 6 leads are identified, so 5 clusters are enough."""
        data = _adopted_by_all()
        for n_groups, defined in ((4, False), (5, True)):
            data["state"] = data.unit % n_groups
            result = ImputationDiD(cluster="state").fit(data, *COLS)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                test = result.pretrend_test()
            assert test["n_leads"] == 4
            assert np.isfinite(test["f_stat"]) == np.isfinite(test["p_value"]) == defined
            singular = [w for w in caught if "is singular" in str(w.message)]
            assert len(singular) == (0 if defined else 1)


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


def _recorded(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = call()
    return value, [str(w.message) for w in caught if "inplace" not in str(w.message)]


class TestLeadsThatTheDataDoNotIdentify:
    """``pretrend_test()`` tests the leads that the regression can identify (#1228)."""

    DESIGNS = {
        "plain": ({}, {}),
        "covariate": ({}, {"covariates": ["x"]}),
        "cluster": ({"cluster": "state"}, {}),
        "survey": (
            {},
            {"survey_design": SurveyDesign(weights="wt", psu="state", strata="stratum")},
        ),
    }

    def test_default_without_never_treated_units(self):
        """The two leads left out add nothing: the test equals the one of the other four."""
        result = ImputationDiD().fit(_adopted_by_all(), *COLS)
        for n_leads, requested in ((None, 6), (5, 5)):
            test, messages = _recorded(lambda: result.pretrend_test(n_leads))
            latest, none = _recorded(lambda: result.pretrend_test(4))
            assert none == []
            assert latest["p_value"] == pytest.approx(0.6404210886, abs=1e-9)
            for key in ("f_stat", "p_value"):
                assert test[key] == pytest.approx(latest[key], rel=1e-9)
            assert test["df"] == test["n_leads"] == 4
            assert len(test["lead_coefficients"]) == requested
            left_out = [h for h, c in test["lead_coefficients"].items() if np.isnan(c)]
            assert left_out == [-7, -6][6 - requested :]  # the earliest
            assert len(messages) == 1
            assert f"event times {left_out} are left out" in messages[0]
            assert "uses the other 4 lead(s)" in messages[0]
            assert "relative to the leads left out" in messages[0]
            assert "same linear function of event time in every cohort" in messages[0]
            assert "_lead_" not in messages[0]

    def test_unchanged_with_never_treated_units(self):
        result = ImputationDiD().fit(_adopted_by_all((4, 6, 8, 0)), *COLS)
        test, messages = _recorded(result.pretrend_test)
        assert messages == [] and test["n_leads"] == test["df"] == 6
        assert test["p_value"] == pytest.approx(0.3340840615, abs=1e-9)

    @pytest.mark.parametrize("drop", [0.0, 0.1])
    @pytest.mark.parametrize("name", list(DESIGNS))
    def test_same_result_whichever_lead_is_left_out(self, name, drop, monkeypatch):
        import diff_diff.imputation_aggregation as module

        data = _adopted_by_all()
        if name == "survey":
            data["wt"] = 1.0 + data.unit // 5 % 3
        data = data[np.random.default_rng(5).random(len(data)) >= drop]
        init, fit = self.DESIGNS[name]
        result = ImputationDiD(**init).fit(data, *COLS, **fit)
        expected = result.pretrend_test()
        select, seen = module._independent_leads, set()
        for pair in itertools.combinations(range(6), 2):

            def pair_last(r, basis, order, _pair=pair):
                return select(r, basis, [j for j in order if j not in _pair] + list(_pair))

            # The rule goes back from the treatment; here the pair comes last instead.
            monkeypatch.setattr(module, "_independent_leads", pair_last)
            test = result.pretrend_test()
            assert test["n_leads"] == 4
            assert test["f_stat"] == pytest.approx(expected["f_stat"], rel=1e-8)
            assert test["p_value"] == pytest.approx(expected["p_value"], rel=1e-8)
            seen.add(tuple(h for h, c in test["lead_coefficients"].items() if np.isnan(c)))
        assert len(seen) >= 10

    @pytest.mark.parametrize("scale", [1e-8, 1e8])
    def test_scale_and_row_order(self, scale):
        data = _adopted_by_all()
        expected = ImputationDiD().fit(data, *COLS).pretrend_test()
        other = data.assign(y=data.y * scale).sample(frac=1, random_state=1)
        test = ImputationDiD().fit(other, *COLS).pretrend_test()
        assert test["n_leads"] == 4
        assert test["f_stat"] == pytest.approx(expected["f_stat"], rel=1e-7)

    def test_a_common_linear_trend_is_invisible_and_other_patterns_are_not(self):
        """The same line in event time for every cohort is a time trend plus unit effects:
        if it goes on after treatment, the ATT does not change either."""
        data = _adopted_by_all()
        since = data.year - data.cohort
        plain = ImputationDiD().fit(data, *COLS)
        expected = plain.pretrend_test()
        for line, bias in ((since + 1, 0.0), ((since + 1) * (since < 0), -0.65)):
            result = ImputationDiD().fit(data.assign(y=data.y + 0.3 * line), *COLS)
            test = result.pretrend_test()
            assert test["f_stat"] == pytest.approx(expected["f_stat"], rel=1e-8)
            assert result.att - plain.att == pytest.approx(bias, abs=1e-7)
        slope = data.cohort.map({4: 0.0, 6: 0.0, 8: 1.0})
        by_cohort = data.assign(y=data.y + slope * since * (since < 0))
        assert ImputationDiD().fit(by_cohort, *COLS).pretrend_test()["p_value"] < 1e-4
        jump = data.assign(y=data.y + (since == -2))
        assert ImputationDiD().fit(jump, *COLS).pretrend_test()["p_value"] < 1e-4

    def test_comparison_units_that_enter_late(self):
        """Period 1 holds the treated cohort only, so its lead is a period effect."""
        data = _adopted_by_all((5, 0))
        data = data[(data.cohort > 0) | (data.year > 1)]
        result = ImputationDiD(pretrends=True).fit(data, *COLS)
        test, messages = _recorded(result.pretrend_test)
        latest = result.pretrend_test(2)
        assert test["n_leads"] == test["df"] == 2
        assert test["f_stat"] == pytest.approx(latest["f_stat"], rel=1e-9)
        assert np.isnan(test["lead_coefficients"].pop(-4))
        assert test["lead_coefficients"] == pytest.approx(latest["lead_coefficients"])
        assert len(messages) == 1
        assert "event times [-4] are left out: unit and period effects explain" in messages[0]
        assert "relative" not in messages[0] and "linear" not in messages[0]

    @pytest.mark.parametrize("scale", [1e-3, 1.0, 1e6])
    def test_leads_are_left_out_before_covariates(self, scale):
        """A covariate that is a function of event time ties up one more lead. It is in
        the model of the untreated outcome, so the test is about the leads given it."""
        data = _adopted_by_all()
        data["z"] = scale * np.log1p(np.maximum(data.cohort - data.year, 0))
        test = ImputationDiD().fit(data, *COLS, covariates=["z", "x"]).pretrend_test()
        assert test["n_leads"] == 3
        assert test["f_stat"] == pytest.approx(0.7534339619, rel=1e-6)
        shifted = data.assign(y=data.y + 2.0 * data.z / scale * (data.year < data.cohort))
        again = ImputationDiD().fit(shifted, *COLS, covariates=["z", "x"]).pretrend_test()
        assert again["f_stat"] == pytest.approx(test["f_stat"], rel=1e-6)

    @pytest.mark.parametrize("name", ["plain", "cluster", "survey", "bootstrap"])
    @pytest.mark.parametrize("cohorts", [(4, 6, 8, 0), (4, 6, 8)])
    def test_a_covariate_that_duplicates_a_lead_stays(self, name, cohorts):
        """The lead gives way in the test and the event study, whatever the units."""
        data = _adopted_by_all(cohorts)
        lead = ((data.cohort > 0) & (data.year - data.cohort == -2)).astype(float)
        data["y"] += 2 * lead
        init, fit = self.DESIGNS.get(name, ({"n_bootstrap": 20, "seed": 1}, {}))
        n_tested, tests = 5 if 0 in cohorts else 3, []
        for scale in (1e-3, 1.0, 1e3):
            data["z"] = scale * lead
            estimator = ImputationDiD(pretrends=True, **init)
            result = estimator.fit(data, *COLS, covariates=["z"], **fit)
            test, messages = _recorded(result.pretrend_test)
            tests.append(test)
            assert test["n_leads"] == test["df"] == n_tested
            assert np.isnan(test["lead_coefficients"][-2])
            assert len(messages) == 1
            assert "event times [-2] are left out: they are collinear with" in messages[0]
            assert "covariate(s) ['z']" in messages[0]
            latest, messages = _recorded(lambda: result.pretrend_test(1))
            assert latest["n_leads"] == latest["df"] == 0
            assert np.isnan(latest["f_stat"]) and np.isnan(latest["p_value"])
            assert len(messages) == 1 and "covariate(s) ['z']" in messages[0]
            table = _table(result)
            assert table.loc[-2, ["att", "se", "p_value"]].isna().all()
            leads = table[(table.index < -1) & table.att.notna()]
            assert len(leads) == n_tested and np.isfinite(leads.se.astype(float)).all()
        for test in tests:
            assert test["f_stat"] == pytest.approx(tests[0]["f_stat"], rel=1e-8)
            assert test["p_value"] == pytest.approx(tests[0]["p_value"], rel=1e-8)
        if name == "plain" and 0 in cohorts:  # the regression with explicit dummies
            rows = data[(data.cohort == 0) | (data.year < data.cohort)]
            since = (rows.year - rows.cohort).where(rows.cohort > 0)
            columns = [since == h for h in range(-7, -2)] + [rows.z]
            columns += [rows.unit == u for u in rows.unit.unique()]
            columns += [rows.year == t for t in range(2, 9)]
            X = np.column_stack(columns).astype(float)
            expected = np.linalg.lstsq(X, rows.y.to_numpy(), rcond=None)[0][:5]
            kept = [tests[-1]["lead_coefficients"][h] for h in range(-7, -2)]
            assert kept == pytest.approx(expected, abs=1e-8)

    @staticmethod
    def _close_to_a_lead(gap, scale=1.0, cohorts=(4, 6, 8, 0), two_covariates=False):
        """``z`` equals the lead at -2 up to ``gap * x``, and x matters for the outcome."""
        data = _adopted_by_all(cohorts)
        since = (data.year - data.cohort).where(data.cohort > 0)
        data["z"] = scale * ((since == -2) + gap * data.x)
        if two_covariates:  # z - v equals the lead at -2 up to gap * x
            data["z"] = scale * since.isin([-2, -3])
            data["v"] = (since == -3) + gap * data.x
        data["y"] += 6 * data.x
        return data, ["z", "v"] if two_covariates else ["z"]

    @staticmethod
    def _f_from_an_orthonormal_basis(data, covariates, leads):
        """Wald F of the leads, clustered by unit, without the library's fit."""
        rows = data[(data.cohort == 0) | (data.year < data.cohort)]
        since = (rows.year - rows.cohort).where(rows.cohort > 0)
        fixed = [rows.unit == u for u in rows.unit.unique()]
        fixed += [rows.year == t for t in np.sort(rows.year.unique())[1:]]
        columns = [*fixed, *(rows[c] for c in covariates), *(since == h for h in leads)]
        X = np.column_stack(columns).astype(float)
        basis = np.linalg.qr(X / np.linalg.norm(X, axis=0))[0]
        y, k, n = rows.y.to_numpy(), len(leads), len(rows)
        beta = basis.T @ y
        scores = pd.DataFrame(basis[:, -k:] * (y - basis @ beta)[:, None])
        scores = scores.groupby(rows.unit.to_numpy()).sum().to_numpy()
        n_units = len(scores)
        # Unit effects are nested in the clusters; the other columns count.
        n_columns = X.shape[1] - n_units + 1
        factor = n_units / (n_units - 1) * (n - 1) / (n - n_columns)
        V = factor * scores.T @ scores
        return beta[-k:] @ np.linalg.solve(V, beta[-k:]) / k

    @pytest.mark.parametrize("name", ["plain", "cluster", "survey", "bootstrap"])
    @pytest.mark.parametrize("cohorts", [(4, 6, 8, 0), (4, 6, 8)])
    @pytest.mark.parametrize("gap, two_covariates", [(1e-4, False), (2e-7, False), (2e-7, True)])
    def test_covariates_close_to_a_lead(self, gap, two_covariates, cohorts, name):
        """The leads stand for x here, so the test must reject, whatever the units of z.

        At 2e-7 the design is just clear of the solver's cutoff. The fit uses an
        orthonormal basis, so the solver drops no direction of it.
        """
        init, fit = self.DESIGNS.get(name, ({"n_bootstrap": 20, "seed": 1}, {}))
        tests = []
        for scale in (1e-3, 1.0, 1e3):
            data, covariates = self._close_to_a_lead(gap, scale, cohorts, two_covariates)
            result = ImputationDiD(pretrends=True, **init).fit(
                data, *COLS, covariates=covariates, **fit
            )
            test = result.pretrend_test()
            tests.append(test)
            # With two covariates and the lead at -2 the one at -3 adds nothing.
            assert test["n_leads"] == (6 if 0 in cohorts else 4) - two_covariates
            assert np.isnan(test["lead_coefficients"][-3]) == two_covariates
            assert test["p_value"] < 1e-14
            assert test["f_stat"] == pytest.approx(tests[0]["f_stat"], rel=1e-3)
            table = _table(result)
            kept = [h for h, c in test["lead_coefficients"].items() if np.isfinite(c)]
            assert np.isfinite(table.loc[kept, ["att", "se"]].to_numpy(dtype=float)).all()
        if name == "plain":
            expected = self._f_from_an_orthonormal_basis(data, covariates, kept)
            assert tests[-1]["f_stat"] == pytest.approx(expected, rel=2e-2)

    @pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
    @pytest.mark.parametrize("name", ["plain", "cluster", "survey", "bootstrap"])
    @pytest.mark.parametrize("cohorts", [(4, 6, 8, 0), (4, 6, 8)])
    @pytest.mark.parametrize("gap", [1e-8, 4e-8])
    def test_no_inference_if_a_lead_cannot_be_told_apart(self, gap, cohorts, name, scale):
        """The lead at -2 adds more than rounding and the design is below the cutoff.

        At 4e-8 the lead adds slightly more than 1e-7 of its size, but the smallest
        singular value of the whole design is below that.
        """
        data, covariates = self._close_to_a_lead(gap, scale, cohorts)
        init, fit = self.DESIGNS.get(name, ({"n_bootstrap": 20, "seed": 1}, {}))

        def rows_and_test():
            result = ImputationDiD(pretrends=True, **init).fit(
                data, *COLS, covariates=covariates, **fit
            )
            return result, _table(result), result.pretrend_test()

        (result, table, test), messages = _recorded(rows_and_test)
        told = [m for m in messages if "too close to collinear to be told apart" in m]
        assert len(told) == 2  # the event study and the test
        assert all("event times [-2] and covariate(s) ['z'] are" in m for m in told)
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        assert test["n_leads"] == test["df"] == 0
        assert sorted(test["lead_coefficients"]) == list(range(-7, -1))
        assert np.isnan(list(test["lead_coefficients"].values())).all()
        numbers = ["att", "se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"]
        assert table.loc[range(-7, -1), numbers].isna().all(axis=None)
        plain = ImputationDiD(pretrends=True, **init).fit(data, *COLS, covariates=["x"], **fit)
        after = np.isfinite(_table(plain)["se"].astype(float)) & (table.index >= 0)
        assert after.any() and np.isfinite(result.att) and np.isfinite(result.se)
        assert np.isfinite(table.loc[after, ["att", "se"]].to_numpy(dtype=float)).all()
        assert "Leads without a coefficient: -7, -6" in result.summary()

    @pytest.mark.parametrize("noise", [0.0, 1.0])
    def test_a_combination_of_leads_and_a_covariate_that_nearly_vanishes(self, noise):
        """Each lead adds more than the limit on its own, all columns together do not."""
        d = pd.DataFrame([(u, t) for u in range(80) for t in range(1, 6)], columns=["unit", "year"])
        d["cohort"] = 4 * (d.unit < 40)
        x = (-1.0) ** (d.unit + 1) * d.year.map({1: 1, 2: 0, 3: -1, 4: 0, 5: 0})
        treated = d.cohort > 0
        d["z"] = 1e8 * (treated & (d.year == 2)) + 1e4 * (treated & (d.year == 1)) + x
        d["y"] = x + noise * np.random.default_rng(0).normal(size=len(d))
        result = ImputationDiD(pretrends=True).fit(d, *COLS, covariates=["z"])
        for surface in (result.pretrend_test, lambda: _table(result)):
            with pytest.warns(UserWarning, match=r"event times \[-2\] and covariate.*told apart"):
                surface()
        test = result.pretrend_test()
        assert np.isnan(
            [test["f_stat"], test["p_value"], *test["lead_coefficients"].values()]
        ).all()
        assert _table(result).loc[[-3, -2], ["att", "se", "p_value"]].isna().all(axis=None)

    @pytest.mark.parametrize("contrast", [3e6, 3e5, 1e9])
    def test_order_of_the_covariates(self, contrast):
        """a and b span the lead at -2. The contrast 3e6 is at the solver's cutoff, where
        the first covariate taken decided whether the others added anything."""
        d = pd.DataFrame([(u, t) for u in range(80) for t in range(1, 7)], columns=["unit", "year"])
        d["cohort"] = 5 * (d.unit < 40)
        x = (-1.0) ** d.unit * d.year.map({1: 1, 2: 1, 3: -1, 4: -1, 5: 0, 6: 0})
        lead = 1.0 * ((d.cohort > 0) & (d.year == 3))
        d["a"], d["b"], d["c"] = contrast * x + lead, contrast * x - lead, contrast / 2 * x
        d["y"] = lead + 0.25 * np.random.default_rng(0).normal(size=len(d))
        for n_leads in (1, None):
            tests = [
                ImputationDiD().fit(d, *COLS, covariates=list(order)).pretrend_test(n_leads)
                for order in itertools.permutations("abc")
            ]
            for test in tests:
                assert test["n_leads"] == tests[0]["n_leads"]
                assert test["f_stat"] == pytest.approx(tests[0]["f_stat"], rel=1e-6, nan_ok=True)
            if contrast < 1e9:  # above it the lead is lost in the covariates, as documented
                assert np.isnan(tests[0]["lead_coefficients"][-2])

    @pytest.mark.parametrize("order", [("near", "other"), ("other", "near")])
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_the_warning_names_the_covariate_that_is_close(self, sign, order):
        """``other`` shares variation with the lead too, but does not nearly equal it."""
        data, _ = self._close_to_a_lead(1e-8)
        data["near"] = sign * data["z"]
        lead = (data.year - data.cohort).where(data.cohort > 0) == -2
        data["other"] = lead + np.random.default_rng(3).normal(size=len(data))
        result = ImputationDiD().fit(data, *COLS, covariates=list(order))
        with pytest.warns(UserWarning, match=r"times \[-2\] and covariate\(s\) \['near'\] are"):
            assert np.isnan(result.pretrend_test()["p_value"])

    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("covariates", [None, ["x"]])
    def test_tied_leads_in_a_rotating_panel(self, covariates, weighted):
        """236 units in two consecutive periods each. Demeaning by turns converges slowly
        there, and what it left of a tied lead made the whole design look nearly singular."""
        rows = [
            (100 * start + 10000 * cohort + i, start + later, cohort)
            for cohort, starts in ((11, 10), (21, 20), (31, 29))
            for start in range(1, starts + 1)
            for i in range(4)
            for later in (0, 1)
        ]
        d = pd.DataFrame(rows, columns=["unit", "year", "cohort"])
        rng = np.random.default_rng(0)
        d["y"], d["x"] = rng.normal(size=len(d)), rng.normal(size=len(d))
        d["w"] = rng.uniform(0.5, 2.0, d.unit.nunique())[pd.factorize(d.unit)[0]]
        survey = {"survey_design": SurveyDesign(weights="w", psu="unit")} if weighted else {}
        result = ImputationDiD(pretrends=True).fit(d, *COLS, covariates=covariates, **survey)
        test = result.pretrend_test()
        kept = [h for h, c in test["lead_coefficients"].items() if np.isfinite(c)]
        assert kept == list(range(-20, -1)) and test["n_leads"] == 19
        assert np.isfinite(_table(result).loc[kept, ["att", "se"]].astype(float)).all(None)

        # The same regression with a dummy for every unit and period
        rows_0 = d[d.year < d.cohort]
        since = rows_0.year - rows_0.cohort
        root_w = np.sqrt(rows_0.w.to_numpy()) if weighted else np.ones(len(rows_0))
        fixed = [pd.get_dummies(rows_0[c], dtype=float) for c in ("unit", "year")]
        fixed += [rows_0[covariates or []]]
        fixed = np.column_stack(fixed) * root_w[:, None]
        u, s, _ = np.linalg.svd(fixed, full_matrices=False)
        u = u[:, s > 1e-10 * s[0]]
        leads = np.column_stack([since == h for h in kept]) * root_w[:, None]
        q = np.linalg.qr(leads - u @ (u.T @ leads))[0]
        y = rows_0.y.to_numpy() * root_w
        beta = q.T @ y
        e = y - u @ (u.T @ y) - q @ beta
        scores = pd.DataFrame(q * e[:, None]).groupby(rows_0.unit.to_numpy()).sum().to_numpy()
        n, n_units = len(rows_0), len(scores)
        factor = d.unit.nunique() / (d.unit.nunique() - 1)
        if not weighted:  # unit effects are nested in the clusters
            n_columns = u.shape[1] - n_units + 1 + len(kept)
            factor = n_units / (n_units - 1) * (n - 1) / (n - n_columns)
        expected = beta @ np.linalg.solve(factor * scores.T @ scores, beta) / len(kept)
        assert test["f_stat"] == pytest.approx(expected, rel=1e-8)

    @pytest.mark.parametrize(
        "noise, scale, jump",
        [(1e-2, 1, 0), (1e-5, 1, 0), (1e-6, 1, 0), (2e-12, 1e-7, 1), (0, 1, 0)],
    )
    def test_variance_check_whichever_lead_is_left_out(self, noise, scale, jump, monkeypatch):
        """Shocks of one cohort move one direction of the leads far more than the others.

        With noise 2e-12 the smallest SE is just above the rounding level of the outcome.
        """
        import diff_diff.imputation_aggregation as module

        rng = np.random.default_rng(0)
        d = pd.DataFrame(
            [(u, t, (4, 6, 8)[u % 3]) for u in range(120) for t in range(1, 9)],
            columns=["unit", "year", "cohort"],
        )
        shock = scale * rng.normal(size=120)[d.unit] * (d.cohort == 8)
        d["y"] = shock * d.year.map({1: 1.0, 3: -1.0}).fillna(0) + noise * rng.normal(size=len(d))
        d["y"] += jump * (d.year - d.cohort == -2)
        result = ImputationDiD().fit(d, *COLS)
        select, leads, tests = module._independent_leads, list(range(-7, -1)), []
        for pair in itertools.combinations(leads, 2):
            if pair in ((-7, -5), (-7, -3), (-5, -3)):
                continue  # the others are not identified then
            last = [leads.index(h) for h in pair]

            def pair_last(r, basis, order, _last=last):
                return select(r, basis, [j for j in order if j not in _last] + _last)

            monkeypatch.setattr(module, "_independent_leads", pair_last)
            test, messages = _recorded(result.pretrend_test)
            assert [h for h, c in test["lead_coefficients"].items() if np.isnan(c)] == list(pair)
            assert any("is singular" in m for m in messages) == (noise == 0)
            tests.append(test["f_stat"])
        assert np.isnan(tests).all() if noise == 0 else np.isfinite(tests).all()
        assert tests == pytest.approx([tests[0]] * 12, rel=1e-3, nan_ok=True)

    @pytest.mark.parametrize("cohorts, n_tested", [((4, 6, 8, 0), 5), ((4, 6, 8), 3)])
    def test_the_two_limits(self, cohorts, n_tested):
        """At rounding level a lead is tied to the covariate, as if they were equal."""

        def test_at(gap):
            data, covariates = self._close_to_a_lead(gap, cohorts=cohorts)
            result = ImputationDiD().fit(data, *COLS, covariates=covariates)
            return _recorded(result.pretrend_test)

        equal, _ = test_at(0.0)
        assert equal["n_leads"] == n_tested
        for gap in (1e-10, 1e-12):
            tied, messages = test_at(gap)
            assert tied["n_leads"] == n_tested and np.isnan(tied["lead_coefficients"][-2])
            assert tied["f_stat"] == pytest.approx(equal["f_stat"], rel=1e-6)
            assert len(messages) == 1
            assert "event times [-2] are left out: they are collinear with" in messages[0]
        between, messages = test_at(1e-8)
        assert np.isnan(between["f_stat"]) and "told apart" in messages[0]
        above, messages = test_at(1e-6)
        assert above["n_leads"] == n_tested + 1 and above["p_value"] < 1e-100

    @pytest.mark.parametrize("action", ["warn", "silent"])
    @pytest.mark.parametrize("levels", [True, False])
    def test_exact_fit_by_a_covariate_with_large_unit_levels(self, levels, action):
        """Unit levels of 4 to 34 million do not change the test: the unit effects absorb them."""
        unit, year = np.repeat(np.arange(120), 8), np.tile(np.arange(1, 9), 120)
        cohort = 4 + 2 * (unit // 40)
        y = (unit * year + (unit % 3) * year**2) % 7 - 3.0
        z = (year == cohort - 2) + 2.0**-18 * y  # y = 2**18 * (z - lead -2)
        if levels:
            z = z + (-1.0) ** unit * 2.0 ** (22 + (unit // 2) % 4)
        data = pd.DataFrame({"y": y, "unit": unit, "year": year, "cohort": cohort, "z": z})
        estimator = ImputationDiD(rank_deficient_action=action)
        with pytest.warns(RuntimeWarning, match="rounding level"):
            test = estimator.fit(data, *COLS, covariates=["z"]).pretrend_test()
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"]) and test["n_leads"] == 4
        estimator = ImputationDiD(pretrends=True, rank_deficient_action=action)
        with pytest.warns(RuntimeWarning, match="rounding level"):
            surface = estimator.fit(data, *COLS, covariates=["z"]).aggregate("event_study")
        table = surface.to_dataframe().set_index("event_time")
        assert table.loc[-7:-2, ["se", "t_stat", "p_value", "conf_int_lower"]].isna().all(None)

    @pytest.mark.parametrize("action", ["warn", "silent"])
    @pytest.mark.parametrize("trend", [2.0**27, 0.0])
    def test_exact_fit_by_a_covariate_with_a_large_trend(self, trend, action):
        """Units enter in years 1 to 3, so removing the fixed effects rounds the trend."""
        unit, year = np.repeat(np.arange(120), 8), np.tile(np.arange(1, 9), 120)
        cohort = 4 + 2 * (unit // 40)
        y = (unit * year + (unit % 3) * year**2) % 7 - 3.0
        z = trend * year + (year == cohort - 2) + 2.0**-18 * y
        data = pd.DataFrame({"y": y, "unit": unit, "year": year, "cohort": cohort, "z": z})
        data = data[year > unit % 3]
        estimator = ImputationDiD(pretrends=True, rank_deficient_action=action)
        result = estimator.fit(data, *COLS, covariates=["z"])
        reason = r"rounding level of covariate\(s\) \['z'\]" if trend else "level of the outcome"
        with pytest.warns(RuntimeWarning, match=reason):
            test = result.pretrend_test()
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"]) and test["n_leads"] == 4
        assert np.isfinite([test["lead_coefficients"][h] for h in (-5, -4, -3, -2)]).all()
        with pytest.warns(RuntimeWarning, match=reason):
            surface = result.aggregate("event_study")
        table = surface.to_dataframe().set_index("event_time")
        assert table.loc[-7:-2, ["se", "t_stat", "p_value", "conf_int_lower"]].isna().all(None)
        # With noise the trend changes nothing
        data["y"] += np.random.default_rng(0).normal(size=len(data))
        data["small"] = data.z - trend * data.year
        noisy = [
            ImputationDiD().fit(data, *COLS, covariates=[c]).pretrend_test()["f_stat"]
            for c in ("z", "small")
        ]
        assert noisy[0] == pytest.approx(noisy[1], rel=0.05)

    @pytest.mark.parametrize("variant", ["cluster", "survey", "no df", "bootstrap"])
    @pytest.mark.parametrize("seed", [0, 2])
    def test_lead_without_variance_next_to_a_noisy_one(self, seed, variant):
        """The outcome has noise in period 1 only, so lead -2 has none and lead -3 has some."""
        unit, year = np.repeat(np.arange(80), 4), np.tile([1, 2, 3, 4], 80)
        cohort = np.where(unit < 40, 4, 0)
        y = np.where(year == 1, np.random.default_rng(seed).normal(size=80)[unit], 0.0)
        y = y + ((cohort > 0) & (year % 2 == 0))
        data = pd.DataFrame({"y": y, "unit": unit, "year": year, "cohort": cohort, "w": 1.0})
        design = SurveyDesign(weights="w", psu="unit") if variant == "survey" else None
        if variant == "no df":  # one PSU in every stratum
            design = SurveyDesign("w", strata="unit", psu="unit", lonely_psu="adjust")
        draws = dict(n_bootstrap=20, seed=1) if variant == "bootstrap" else {}
        with pytest.warns(RuntimeWarning, match="level of the outcome"):
            result = ImputationDiD(pretrends=True, **draws).fit(data, *COLS, survey_design=design)
            surface = result.aggregate("event_study")
        table = surface.to_dataframe().set_index("event_time")
        assert table.loc[-2, ["se", "t_stat", "p_value", "conf_int_lower"]].isna().all()
        assert table.loc[-3, "se"] > 0.01
        assert np.isfinite(table.loc[-3, "p_value"]) == (variant != "no df")
        test = result.pretrend_test()
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        # No untreated variation at all, and a scale at which squares are near underflow
        flat = np.where((cohort > 0) & (year == 4), 1.0, 0.0)
        for other, se in ((flat, 0.0), (1e-144 * y, np.nan)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ImputationDiD(pretrends=True, **draws).fit(
                    data.assign(y=other), *COLS, survey_design=design
                )
                table = fit.aggregate("event_study").to_dataframe().set_index("event_time")
            assert table.loc[-2, ["t_stat", "p_value", "conf_int_lower"]].isna().all()
            assert table.loc[-2, "se"] == pytest.approx(se, abs=0, nan_ok=True)

    @pytest.mark.parametrize(
        "cohorts, n_waves, level", [((4, 6, 8, 0, 1), 8, 1e10), ((2, 4, 0), 5, 0)]
    )
    def test_weights_that_say_nothing_about_the_leads(self, cohorts, n_waves, level):
        """Always-treated units have no untreated row; one per unit goes into the unit effect."""
        data = _adopted_by_all(cohorts, n_waves=n_waves)
        data["y"] += level
        idle = data.cohort == min(c for c in cohorts if c)
        tests = []
        for weight in (1.0, 1e8, 1e24):
            fit = ImputationDiD().fit(
                data.assign(w=np.where(idle, weight, 1.0)),
                *COLS,
                survey_design=SurveyDesign(weights="w", psu="unit"),
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message=".*singular")
                tests.append(fit.pretrend_test())
        assert tests[0]["n_leads"] == n_waves - 2 - (n_waves == 5)
        assert np.isfinite(tests[0]["f_stat"])
        for test in tests[1:]:
            assert test["f_stat"] == pytest.approx(tests[0]["f_stat"], rel=1e-4)

    def test_rounding_level_of_covariates_with_weights_and_with_many(self):
        unit, year = np.repeat(np.arange(120), 8), np.tile(np.arange(1, 9), 120)
        cohort = 4 + 2 * (unit // 40)
        y = (unit * year + (unit % 3) * year**2) % 7 - 3.0
        z = 2.0**27 * year + (year == cohort - 2) + 2.0**-18 * y
        data = pd.DataFrame({"y": y, "unit": unit, "year": year, "cohort": cohort, "z": z})
        data = data.assign(w=np.array([1.0, 100.0, 1.0])[unit % 3])[year > unit % 3]
        # Residuals of 0.00394: above the limit with the weighted period means of the regression
        # (0.00391), below it with unweighted ones (0.00400)
        noisy = data.assign(y=data.y + 0.0045 * np.random.default_rng(19).normal(size=len(data)))
        result = ImputationDiD(pretrends=True).fit(
            noisy, *COLS, covariates=["z"], survey_design=SurveyDesign(weights="w", psu="unit")
        )
        assert np.isfinite(result.pretrend_test()["f_stat"])
        table = result.aggregate("event_study").to_dataframe().set_index("event_time")
        assert table.loc[-2, "se"] == pytest.approx(46.6, rel=0.01)
        # Twelve covariates that share the error: the warning names them
        rng = np.random.default_rng(0)
        names = [f"z{i}" for i in range(12)]
        parts = rng.integers(-3, 4, size=(len(data), 12)).astype(float)
        many = data.assign(y=parts.sum(axis=1))
        for name, part in zip(names, parts.T):
            lead = many.year == many.cohort - 2
            many[name] = 2.0**27 * many.year + lead + 2.0**-18 * part
        result = ImputationDiD().fit(many, *COLS, covariates=names)
        with pytest.warns(RuntimeWarning, match=r"rounding level of covariate\(s\) \['z\d+', "):
            assert np.isnan(result.pretrend_test()["f_stat"])

    @pytest.mark.parametrize("zero_year", [3, None])
    @pytest.mark.parametrize("slope", [0.05, 0.6])
    def test_covariate_with_a_huge_value_in_one_year(self, slope, zero_year):
        """The year effects absorb 2**31 in year 1; it must not round the rest of the column."""
        data = _adopted_by_all((4, 6, 8, 0))
        x = (-1.0) ** (data.unit + data.year)
        if zero_year is None:  # no row equals 0, and units differ in their smallest value
            x = np.random.default_rng(7).integers(-16, 16, len(data)) / 8 + 1 / 16
        x = np.where(data.year.isin([1, zero_year]), 0.0, x)
        small = 1.0 * ((data.cohort > 0) & (data.year == data.cohort - 2)) + 2.0**-22 * x
        data["z"] = small + 2.0**31 * (data.year == 1)
        data["y"] += slope * x

        # Explicit dummies. Leads and z span the same as leads and x, which is far from
        # collinear: b * lead + c * z = (b + c) * lead + c * 2**-22 * x.
        rows = data[(data.cohort == 0) | (data.year < data.cohort)]
        event_time = np.where(rows.cohort > 0, rows.year - rows.cohort, 0)
        columns = [1.0 * (event_time == h) for h in range(-7, -1)] + [x[rows.index]]
        dummies = [pd.get_dummies(rows[c], dtype=float).to_numpy() for c in ("unit", "year")]
        X = np.column_stack([*columns, *dummies])
        back = np.eye(6, X.shape[1])
        back[-1, 6] = -(2.0**22)
        inverse = np.linalg.pinv(X, rcond=1e-10)  # the dummies are collinear by one column
        residual = rows.y.to_numpy() - X @ (inverse @ rows.y.to_numpy())
        scores = np.zeros((160, 6))
        np.add.at(scores, rows.unit.to_numpy(), (back @ inverse).T * residual[:, None])
        beta, shape = back @ inverse @ rows.y.to_numpy(), scores.T @ scores
        n, n_columns = len(rows), 7 + rows.year.nunique()  # units are nested in the clusters
        factor = 160 / 159 * (n - 1) / (n - n_columns)

        found = []
        for first in (1, 3):
            by_order = data.assign(later=data.year != first).sort_values(["unit", "later", "year"])
            result = ImputationDiD(pretrends=True).fit(by_order, *COLS, covariates=["z"])
            test = result.pretrend_test()
            table = result.aggregate("event_study").to_dataframe().set_index("event_time")
            assert test["lead_coefficients"][-2] == pytest.approx(beta[-1], rel=1e-6)
            assert table.se[-2] == pytest.approx(np.sqrt(factor * shape[-1, -1]), rel=1e-6)
            expected = beta @ np.linalg.solve(factor * shape, beta) / 6
            assert test["f_stat"] == pytest.approx(expected, rel=1e-6)
            found.append((test["f_stat"], test["p_value"], table.att[-2], table.se[-2]))
        assert found[0] == pytest.approx(found[1], rel=1e-7)

    @pytest.mark.parametrize("how", ["analytical", "survey", "bootstrap"])
    def test_unit_labels_of_any_type(self, how):
        """Covariate levels that differ by unit work with every type of unit label."""
        data = _adopted_by_all((4, 6, 8, 0))
        data["z"] = 10.0 * data.unit + data.x
        survey = {"survey_design": SurveyDesign(weights="wt")} if how == "survey" else {}
        n_bootstrap = 50 if how == "bootstrap" else 0
        padded = data.unit.map("{:03d}".format)
        found = []
        for labels in (data.unit, data.unit.astype("category"), padded, padded.astype("category")):
            estimator = ImputationDiD(pretrends=True, n_bootstrap=n_bootstrap, seed=3)
            result = estimator.fit(data.assign(unit=labels), *COLS, covariates=["z"], **survey)
            tables = [result.aggregate(a).to_dataframe() for a in ("event_study", "group")]
            numbers = [t.select_dtypes("number").to_numpy(float).ravel() for t in tables]
            test = result.pretrend_test()
            found.append(np.r_[test["f_stat"], test["p_value"], np.concatenate(numbers)])
        assert np.isfinite(found[0][:2]).all()
        for other in found[1:]:
            np.testing.assert_allclose(other, found[0], rtol=1e-9)

    @pytest.mark.parametrize("weighted", [False, True])
    def test_covariates_absorbed_by_the_fixed_effects(self, weighted):
        """They change nothing and are named, in any row order."""
        data = _adopted_by_all((4, 6, 8, 0))
        data["level"] = 1e6 * np.sin(data.unit) + 0.1
        data["both"] = data.level + np.cos(data.year)
        data["wt"] *= data.unit % 11 != 5
        survey = {"survey_design": SurveyDesign(weights="wt")} if weighted else {}

        def test_of(rows, *names):
            result = ImputationDiD().fit(rows, *COLS, covariates=["x", *names], **survey)
            return _recorded(result.pretrend_test)

        expected, _ = test_of(data)
        for rows in (data, data.sample(frac=1, random_state=0)):
            test, messages = test_of(rows, "level", "both")
            assert test["f_stat"] == pytest.approx(expected["f_stat"], rel=1e-8)
            assert test["n_leads"] == expected["n_leads"]
            assert any("['level', 'both'] are collinear with the absorbed" in m for m in messages)

    def test_rank_deficient_action_if_a_lead_cannot_be_told_apart(self):
        data, covariates = self._close_to_a_lead(1e-8)

        def test_with(action):
            estimator = ImputationDiD(rank_deficient_action=action)
            return estimator.fit(data, *COLS, covariates=covariates).pretrend_test()

        silent, messages = _recorded(lambda: test_with("silent"))
        assert np.isnan(silent["f_stat"]) and messages == []
        with pytest.raises(ValueError, match="rank-deficient.*told apart"):
            test_with("error")

    @pytest.mark.parametrize("name", ["plain", "cluster", "bootstrap"])
    @pytest.mark.parametrize("drop", [0.0, 0.1])
    def test_row_order_does_not_choose_the_leads(self, name, drop):
        """Several leads are tied in several ways here, with equal norms: the order of
        the rows decided which ones the pivoted QR left out."""
        data = _adopted_by_all()
        data["y"] += 5.0 * (data.year - data.cohort == -2)
        data = data[np.random.default_rng(5).random(len(data)) >= drop]
        init = self.DESIGNS.get(name, ({"n_bootstrap": 20, "seed": 1}, {}))[0]
        numbers = ["att", "se", "p_value", "conf_int_lower", "conf_int_upper"]

        def leads_of(frame):
            result = ImputationDiD(pretrends=True, **init).fit(frame, *COLS)
            return _table(result).loc[range(-7, -1), numbers].astype(float), result

        expected, _ = leads_of(data)
        assert list(expected.index[expected.att.isna()]) == [-7, -6]
        for seed in range(15):
            leads, result = leads_of(data.sample(frac=1, random_state=seed))
            pd.testing.assert_frame_equal(leads, expected, rtol=1e-7, atol=1e-9)
        coefficients = pd.Series(result.pretrend_test()["lead_coefficients"])
        assert coefficients.to_numpy() == pytest.approx(expected.att, abs=1e-8, nan_ok=True)

    def test_row_order_does_not_change_the_plot(self):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from diff_diff import plot_event_study

        data = _adopted_by_all()
        data["y"] += 5.0 * (data.year - data.cohort == -2)

        def drawn(frame):
            result = ImputationDiD(pretrends=True).fit(frame, *COLS)
            ax = plot_event_study(result.aggregate("event_study"), show=False)
            values = np.concatenate([np.ravel(line.get_xydata()) for line in ax.lines])
            plt.close(ax.figure)
            return values

        expected = drawn(data)
        for seed in range(12):
            values = drawn(data.sample(frac=1, random_state=seed))
            assert values == pytest.approx(expected, abs=1e-8, nan_ok=True)

    def test_which_event_time_shows_a_jump(self):
        """A jump at a lead that stays appears where it is. One at a lead that is left out
        moves the others, here with the opposite sign: lead -6 is minus leads -4 and -2."""
        data = _adopted_by_all()
        since = data.year - data.cohort

        def leads_with(jump):
            result = ImputationDiD(pretrends=True).fit(data.assign(y=data.y + jump), *COLS)
            return _table(result).att.astype(float).loc[range(-7, -1)]

        plain = leads_with(0.0)
        for event_time, expected in (
            (-2, [np.nan, np.nan, 0, 0, 0, 1]),
            (-3, [np.nan, np.nan, 0, 0, 1, 0]),
            (-6, [np.nan, np.nan, 0, -1, 0, -1]),
        ):
            change = leads_with(1.0 * (since == event_time)) - plain
            assert change.to_numpy() == pytest.approx(expected, abs=1e-8, nan_ok=True)

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_the_sign_depends_on_how_the_lead_left_out_is_tied(self, sign):
        """z = W[-2] - W[-3] ties lead -3 to W[-2] - z: a jump there raises lead -2."""
        data = _adopted_by_all((4, 6, 8, 0))
        since = (data.year - data.cohort).where(data.cohort > 0)
        jump = (since == -3).astype(float)
        data["z"] = (since == -2) - sign * jump
        coefficients = []
        for outcome in (data.y, data.y + jump):
            fit = ImputationDiD(pretrends=True).fit(data.assign(y=outcome), *COLS, covariates=["z"])
            test = fit.pretrend_test()["lead_coefficients"]
            assert np.isnan(test[-3])
            assert _table(fit).att[-2] == pytest.approx(test[-2])
            coefficients.append(test[-2])
        assert coefficients[1] - coefficients[0] == pytest.approx(sign, abs=1e-8)

    @pytest.mark.parametrize("missing", [False, True])
    def test_scores_of_lower_rank_than_the_leads(self, missing):
        """The shocks move both leads together, so the test is undefined. In the basis one
        coordinate has a variance of rounding error only, which its correlation hides."""
        data = pd.DataFrame(
            [(u, t, 4 * (u < 20)) for u in range(40) for t in range(1, 5)],
            columns=["unit", "year", "cohort"],
        )
        shock = (data.unit - 9.5) * data.year.map({1: 1, 2: 0, 3: -1, 4: 0})
        data["y"] = 2.0 * data.year + data.unit % 3 + (data.cohort > 0) * (shock + (data.year == 2))
        if missing:
            data = data[(data.unit != 30) | (data.year != 2)]
        for seed in (None, 0, 1):
            rows = data if seed is None else data.sample(frac=1, random_state=seed)
            result = ImputationDiD(pretrends=True).fit(rows, *COLS)
            with pytest.warns(UserWarning, match=r"singular .rank 1 of \d+ at most"):
                test = result.pretrend_test()
            assert test["n_leads"] == 2
            assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
            assert np.isfinite(_table(result).loc[[-3, -2], ["att", "se"]].astype(float)).all(None)

    @pytest.mark.parametrize("name", ["plain", "cluster", "survey"])
    def test_exact_fit_with_a_covariate_close_to_a_lead(self, name):
        """The way back from the basis magnifies rounding error over 1e6 times; it stays that."""
        data, covariates = self._close_to_a_lead(2e-7, cohorts=(4, 6, 8, 0))
        since = (data.year - data.cohort).where(data.cohort > 0)
        data["y"] = data.unit % 3 + 2.0 * data.year + (since >= 0) + (since == -2)
        init, fit = self.DESIGNS.get(name, ({}, {}))
        result = ImputationDiD(pretrends=True, **init).fit(
            data, *COLS, covariates=covariates, **fit
        )
        with pytest.warns(RuntimeWarning, match="rounding level"):
            lead = _table(result).loc[-2]
        assert lead.att == pytest.approx(1.0, abs=1e-6)
        fields = ["se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"]
        assert lead[fields].astype(float).isna().all()
        for n_leads in (1, None):
            with pytest.warns(RuntimeWarning, match="rounding level"):
                test = result.pretrend_test(n_leads)
            assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])

    @pytest.mark.parametrize("level", [0.0, 1e6])
    @pytest.mark.parametrize("noise", [0.0, 0.3])
    def test_exact_fit_with_covariates_close_to_each_other(self, noise, level):
        """Two covariates differ by 2**-18 of x, and x explains the outcome, whatever its level."""
        for seed in range(12):
            rng = np.random.default_rng(seed)
            data = pd.DataFrame(
                [(f"{g}_{i}", t, g) for g in (5, 0) for i in range(40) for t in range(1, 9)],
                columns=["unit", "time", "first"],
            )
            v, x = rng.integers(-50, 50, len(data)), rng.integers(-5, 6, len(data))
            data["z1"], data["z2"], data["x"] = 1.0 * v, v + 2.0**-18 * x, 1.0 * x
            data["y"] = level + data["time"] / 4 + x + noise * rng.normal(size=len(data))

            def joint(covariates):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = ImputationDiD().fit(data, "y", "unit", "time", "first", covariates)
                    p = fit.pretrend_test()["p_value"]
                return p, any("rounding" in str(w.message) for w in caught)

            p, warned = joint(["z1", "z2"])
            if noise:
                assert not warned and p == pytest.approx(joint(["z1", "x"])[0], rel=1e-4)
            else:
                assert np.isnan(p) and warned

    @pytest.mark.parametrize("gap", [None, 0.0, 1e-8, 4e-8, 1e-4])
    def test_both_backends_choose_the_same_leads(self, gap, monkeypatch):
        import diff_diff.linalg as linalg
        import diff_diff.utils as utils

        if not linalg.HAS_RUST_BACKEND:
            pytest.skip("needs the Rust backend")
        data, covariates = self._close_to_a_lead(gap or 0.0, cohorts=(4, 6, 8))
        fit = {"covariates": covariates} if gap is not None else {}
        rust = ImputationDiD().fit(data, *COLS, **fit).pretrend_test()
        monkeypatch.setattr(linalg, "HAS_RUST_BACKEND", False)
        monkeypatch.setattr(utils, "HAS_RUST_BACKEND", False)
        python = ImputationDiD().fit(data, *COLS, **fit).pretrend_test()
        for key in ("n_leads", "f_stat"):
            assert rust[key] == pytest.approx(python[key], rel=1e-4, nan_ok=True)
        left_out = [np.isnan(list(t["lead_coefficients"].values())) for t in (rust, python)]
        assert (left_out[0] == left_out[1]).all()

    def test_redundant_covariates_do_not_cost_a_lead(self):
        data = _adopted_by_all((4, 6, 8, 0))
        data["twice"] = 2000.0 * data.x
        single = ImputationDiD().fit(data, *COLS, covariates=["x"]).pretrend_test()
        double = ImputationDiD().fit(data, *COLS, covariates=["x", "twice"]).pretrend_test()
        assert double["n_leads"] == single["n_leads"] == 6
        assert double["f_stat"] == pytest.approx(single["f_stat"], rel=1e-8)

    def test_no_lead_left(self):
        """One cohort and nobody to compare it with: every lead is a period effect."""
        result = ImputationDiD(rank_deficient_action="warn").fit(_adopted_by_all((4,)), *COLS)
        test, messages = _recorded(result.pretrend_test)
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        assert test["n_leads"] == test["df"] == 0
        assert set(test["lead_coefficients"]) == {-3, -2}
        assert np.isnan(list(test["lead_coefficients"].values())).all()
        assert len(messages) == 1
        assert "No lead is left to test, so f_stat and p_value are NaN" in messages[0]

    def test_one_unit_cohort(self):
        """The rule on one cluster or unit on a side also holds for the leads kept."""
        data = _adopted_by_all()
        data = data[(data.cohort < 8) | (data.unit == 100)]
        result = ImputationDiD().fit(data, *COLS)
        test, messages = _recorded(result.pretrend_test)
        assert test["n_leads"] == 4 and np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
        assert any(
            "rests on a single unit" in m and "fewer leads (n_leads=)" in m for m in messages
        )
        assert np.isfinite(result.pretrend_test(2)["f_stat"])

    def test_rank_deficient_action(self):
        data = _adopted_by_all(n_waves=7)  # the last cohort is never seen treated
        expected = ImputationDiD().fit(data, *COLS).pretrend_test()
        silent = ImputationDiD(rank_deficient_action="silent").fit(data, *COLS)
        test, messages = _recorded(silent.pretrend_test)
        assert messages == [] and test["f_stat"] == expected["f_stat"]
        error = ImputationDiD(rank_deficient_action="error").fit(data, *COLS)
        # The message names event times, not columns of the solver, which sees a basis.
        with pytest.raises(ValueError, match=r"rank-deficient.*event times \[-7, -6\]"):
            error.pretrend_test()
        assert np.isfinite(error.pretrend_test(4)["f_stat"])

    def test_event_study_names_the_leads_left_out(self):
        result = ImputationDiD(pretrends=True).fit(_adopted_by_all(), *COLS)
        surface, messages = _recorded(lambda: result.aggregate("event_study"))
        table = surface.to_dataframe().set_index("event_time")
        left_out = [int(h) for h in table.index[table.att.isna()] if h < 0]
        assert len(left_out) == 2
        named = [m for m in messages if "left out" in m]
        assert len(named) == 1 and f"event times {left_out} are left out" in named[0]
        assert "relative to the leads left out" in named[0] and "joint" not in named[0]
        assert not any("_lead_" in m or "Rank-deficient" in m for m in messages)

    def test_summary_lists_the_leads_left_out(self):
        result = ImputationDiD().fit(_adopted_by_all(), *COLS)
        coefficients = result.pretrend_test()["lead_coefficients"]
        left_out = ", ".join(str(h) for h, c in coefficients.items() if np.isnan(c))
        assert f"Leads without a coefficient: {left_out}" in result.summary()
        result.pretrend_test(4)
        assert "Leads without" not in result.summary()
