"""Small-sample rules for joint pre-trend tests and smoothness intervals.

The counts come from ``diff_diff._treated_support``; ``DiagnosticReport`` uses
them to pick the pre-trend check and ``HonestDiD`` to warn at ``M = 0``.
"""

import importlib.util
import json
import pickle
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from diff_diff import BusinessReport, DiagnosticReport, HonestDiD
from diff_diff._treated_support import (
    SUPPORT_ATTR,
    UNITS_PER_PRE_PERIOD,
    EventSupport,
    too_few_for,
)

KW = dict(outcome="y", unit="unit", time="t", first_treat="g")
WARNING = "HonestDiD smoothness interval at M=0"


def make_panel(n_by_cohort, n_periods=8, seed=0, per_cluster=1):
    """Noise around unit effects; ``n_by_cohort`` maps cohort to clusters."""
    rng = np.random.default_rng(seed)
    cohort = np.concatenate([np.full(n * per_cluster, g) for g, n in n_by_cohort.items()])
    n = cohort.size
    cluster = np.repeat(np.arange(n // per_cluster), per_cluster)
    y = rng.normal(size=(n, 1)) + rng.normal(size=(n, n_periods))
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n), n_periods),
            "cluster": np.repeat(cluster, n_periods),
            "t": np.tile(np.arange(1, n_periods + 1), n),
            "g": np.repeat(cohort, n_periods),
            "x": np.repeat(rng.normal(size=n), n_periods),
            "half": np.repeat(np.arange(n) % 2, n_periods),
            "w": 1.0,
            "y": y.ravel(),
        }
    )


def support_of(results, **kwargs):
    """The counts of the event study ``results`` reports."""
    if not hasattr(results, "aggregate"):  # SunAbraham reports it on the results
        return getattr(results, SUPPORT_ATTR)
    return getattr(quiet(results.aggregate, "event_study", **kwargs), SUPPORT_ATTR)


def quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def pretrend_section(results):
    return quiet(lambda: DiagnosticReport(results).to_dict())["parallel_trends"]


def _fit(name, data):
    if name == "DMLDiD":
        return quiet(dd.DMLDiD(base_period="universal").fit, data, **KW, covariates=["x"])
    if name == "StackedDiD":
        return quiet(dd.StackedDiD(kappa_pre=3, kappa_post=2).fit, data, **KW)
    if name == "TwoStageDiD":
        return quiet(dd.TwoStageDiD(pretrends=True).fit, data, **KW)
    if name == "TripleDifference":
        return quiet(dd.TripleDifference().fit, data, **KW, partition="half")
    if name == "SunAbraham":
        return quiet(dd.SunAbraham().fit, data, **KW)
    return quiet(dd.CallawaySantAnna(base_period="universal").fit, data, **KW)


ESTIMATORS = [
    "CallawaySantAnna",
    "SunAbraham",
    "StackedDiD",
    "TwoStageDiD",
    "DMLDiD",
    "TripleDifference",
]


class TestCounts:
    @pytest.mark.parametrize("name", ["CallawaySantAnna", "SunAbraham", "TwoStageDiD", "DMLDiD"])
    def test_counts_by_event_time(self, name):
        support = support_of(_fit(name, make_panel({4: 10, 6: 14, 0: 20})))
        assert support.kind == "units"
        # Cohort 4 is observed at -3..4 and cohort 6 at -5..2; 20 comparison units.
        expected = {-5: 14, -4: 14, -3: 20, 0: 20, 2: 20, 3: 10, 4: 10}
        if name == "TwoStageDiD":  # cohort 6 before adoption also estimates the time effects
            expected.update({-3: 24, 0: 24})
        assert {e: support.counts[e] for e in expected} == expected

    def test_triple_difference_counts_its_smallest_group(self):
        data = make_panel({5: 24, 0: 40})
        data["half"] = (data["unit"] % 4 == 0).astype(int)
        support = support_of(_fit("TripleDifference", data))
        assert support.counts[-2] == 6  # 6 and 18 treated, 10 and 30 comparison

    def test_not_yet_treated_units_are_comparison_units(self):
        data = make_panel({5: 20, 8: 30, 0: 4})
        never = quiet(dd.CallawaySantAnna().fit, data, **KW)
        later = quiet(dd.CallawaySantAnna(control_group="not_yet_treated").fit, data, **KW)
        # Event time -4 is cohort 5 at t=1 (no base) and cohort 8 at t=4 for a varying base.
        assert support_of(never).counts[0] == 4
        assert support_of(later).counts[-2] > 4

    def test_a_cluster_that_spans_cohorts_counts_once(self):
        data = make_panel({4: 6, 6: 6, 0: 12})
        data["cluster"] = data["unit"] % 6  # every cluster holds both cohorts
        for estimator in (
            dd.CallawaySantAnna(cluster="cluster"),
            dd.SunAbraham(cluster="cluster"),
            dd.TwoStageDiD(cluster="cluster", pretrends=True),
        ):
            support = support_of(quiet(estimator.fit, data, **KW))
            assert support.kind == "clusters" and support.counts[1] == 6

    def test_survey_psu_is_counted_within_stratum_and_zero_weights_are_not(self):
        data = make_panel({5: 12, 0: 12})
        data["psu"], data["stratum"] = data["unit"] % 3, data["unit"] % 2
        design = dd.SurveyDesign(weights="w", psu="psu", strata="stratum", nest=True)
        for estimator in (dd.CallawaySantAnna(), dd.StackedDiD(kappa_pre=3, kappa_post=2)):
            fit = quiet(estimator.fit, data, **KW, survey_design=design)
            assert support_of(fit).counts[-2] == 6
        data.loc[data["unit"] < 5, "w"] = 0.0
        fit = quiet(
            dd.CallawaySantAnna().fit, data, **KW, survey_design=dd.SurveyDesign(weights="w")
        )
        assert support_of(fit).counts[-2] == 7

    def test_a_panel_contrast_counts_units_observed_in_both_periods(self):
        data = make_panel({5: 70, 0: 90})
        first = (data["t"] == 1) & (data["g"] == 5)
        data = data[~(first & (data["unit"] >= 8))]  # 8 treated units seen at t=1
        counts = support_of(_fit("CallawaySantAnna", data)).counts
        assert counts[-4] == 8 and counts[-3] == 70

    def test_clusters_count_only_with_a_complete_pair(self):
        # Every treated cluster has rows at t=1, but 32 of 40 through another unit.
        data = make_panel({5: 40, 0: 60}, per_cluster=2)
        treated, odd = data["g"] == 5, data["unit"] % 2 == 1
        ragged = treated & (data["cluster"] >= 8)
        data = data[~(ragged & (odd == (data["t"] != 1)))]
        fit = quiet(dd.CallawaySantAnna(cluster="cluster", base_period="universal").fit, data, **KW)
        support = support_of(fit)
        assert support.kind == "clusters"
        assert support.counts[-4] == 8 and support.counts[-3] == 40

    def test_dml_counts_its_complete_cases(self):
        data = make_panel({5: 40, 0: 60})
        data.loc[(data["t"] == 2) & (data["unit"] < 30), "x"] = np.nan
        fit = quiet(dd.DMLDiD().fit, data, **KW, covariates=["x"])
        counts = support_of(fit).counts  # t=2 is the base of t=3 alone, event time -2
        assert counts[-2] == 10 and counts[-1] == 40

    def test_units_with_no_influence_still_count(self):
        # Constant outcomes in a comparison group give its units zero influence.
        data = make_panel({5: 100, 0: 100})
        for name in ("DMLDiD", "TripleDifference"):
            for cell in _fit(name, data)._aggregation_kit.influence.values():
                assert "no_influence_idx" not in cell  # stored only where it adds units
        data.loc[data["g"] == 0, "y"] = 1.0
        assert support_of(_fit("DMLDiD", data)).counts[-2] == 100
        data = make_panel({5: 100, 0: 100})
        data.loc[(data["g"] == 0) & (data["half"] == 1), "y"] = 1.0
        assert support_of(_fit("TripleDifference", data)).counts[-2] == 50

    @pytest.mark.parametrize("name", ["SunAbraham", "TwoStageDiD"])
    @pytest.mark.parametrize("waves", [[8], [7, 8]])
    def test_controls_absent_from_the_period_do_not_count(self, name, waves):
        data = make_panel({5: 50, 0: 60})
        data = data[(data["unit"] < 58) | data["t"].isin(waves)]  # 8 complete controls
        fit = _fit(name, data)
        assert support_of(fit).counts[-2] == 8
        section = pretrend_section(fit)
        assert section["method"] == "bonferroni" and section["n_smallest_group"] == 8

    @pytest.mark.parametrize("name", ["SunAbraham", "TwoStageDiD", "CallawaySantAnna"])
    def test_a_reference_row_counts_as_the_second_row_of_a_treated_unit(self, name):
        # Six treated units seen at each lead and at the reference period alone.
        data = make_panel({4: 18, 0: 40}, n_periods=4)
        waves = {0: (1, 3), 1: (2, 3), 2: (3, 4)}
        seen = [t in waves[u % 3] for u, t in zip(data["unit"], data["t"])]
        data = data[(data["g"] == 0) | np.array(seen)]
        fit = _fit(name, data)
        counts = support_of(fit).counts
        assert counts[-3] == counts[-2] == 6
        section = pretrend_section(fit)
        assert section["method"] == "bonferroni" and section["n_smallest_group"] == 6
        p = [row["p_value"] for row in section["per_period"]]
        assert section["joint_p_value"] == pytest.approx(min(1.0, 2 * min(p)), rel=1e-12)
        assert section["warnings"][0].startswith("Only 6 ")

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    def test_two_stage_needs_a_second_untreated_row_behind_a_lead(self, n_bootstrap):
        # 60 treated units seen at one lead and at period 8, which horizon_max
        # leaves out: the first-stage unit effect absorbs their only lead.
        data = make_panel({4: 66, 0: 90}, seed=20)
        one_lead = {0: (1, 8), 1: (2, 8)}
        seen = [u < 6 or t in one_lead[u % 2] for u, t in zip(data["unit"], data["t"])]
        data = data[(data["g"] == 0) | np.array(seen)]
        estimator = dd.TwoStageDiD(pretrends=True, horizon_max=3, n_bootstrap=n_bootstrap, seed=1)
        fit = quiet(estimator.fit, data, **KW)
        counts = support_of(fit).counts
        assert counts[-3] == counts[-2] == 6
        section = pretrend_section(fit)
        assert section["method"] == "bonferroni" and section["n_smallest_group"] == 6
        assert section["warnings"][0].startswith("Only 6 ")

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    def test_named_clusters_count_on_a_bootstrapped_sun_abraham_fit(self, n_bootstrap):
        data = make_panel({5: 8, 0: 16}, per_cluster=5)
        estimator = dd.SunAbraham(cluster="cluster", n_bootstrap=n_bootstrap, seed=1)
        fit = quiet(estimator.fit, data, **KW)
        support = support_of(fit)
        assert support.kind == "clusters" and support.counts[-2] == 8
        assert pretrend_section(fit)["warnings"][0].startswith("Only 8 ")

        design = dd.SurveyDesign(weights="w", psu="cluster")  # Rao-Wu bootstrap
        estimator = dd.SunAbraham(n_bootstrap=n_bootstrap, seed=1)
        support = support_of(quiet(estimator.fit, data, **KW, survey_design=design))
        assert support.kind == "clusters" and support.counts[-2] == 8

    def test_a_blank_cluster_column_name_still_counts_clusters(self):
        data = make_panel({5: 8, 0: 16}, per_cluster=5).rename(columns={"cluster": ""})
        fit = quiet(dd.SunAbraham(cluster="").fit, data, **KW)
        support = support_of(fit)
        assert support.kind == "clusters" and support.counts[-2] == 8
        section = pretrend_section(fit)
        assert section["method"] == "bonferroni" and section["n_smallest_group"] == 8
        assert section["warnings"][0].startswith("Only 8 ")

    @pytest.mark.parametrize("n_treated, few", [(9, True), (10, False), (11, False)])
    def test_the_caution_needs_the_small_sample_rule(self, n_treated, few):
        # One tested lead: the rule stops at 10 units, below the caution's limit of 12.
        fit = quiet(dd.SunAbraham().fit, make_panel({3: n_treated, 0: 60}), **KW)
        section = pretrend_section(fit)
        assert section["n_pre_periods"] == 1
        assert (section["method"] == "bonferroni") is few
        assert bool(section.get("warnings")) is few

    def test_cohorts_that_are_each_others_comparison(self):
        data = make_panel({5: 50, 8: 8})
        two_stage = dd.TwoStageDiD(pretrends=True, horizon_max=3)
        counts = support_of(quiet(two_stage.fit, data, **KW)).counts
        assert counts[-2] == 8  # cohort 5 against cohort 8, which has no comparison itself
        callaway = dd.CallawaySantAnna(control_group="not_yet_treated", base_period="universal")
        assert support_of(quiet(callaway.fit, data, **KW)).counts[-2] == 8

    @pytest.mark.parametrize("name", ["CallawaySantAnna", "SunAbraham", "TwoStageDiD"])
    def test_counts_follow_the_weights_of_the_coefficients(self, name):
        # Each coefficient is linear in the outcome. With equal weights in groups of
        # n and m units, the effective number of units is 4nm / (n + m): 2 to 4 times
        # the smaller group. The panel has gaps and controls seen only at the end.
        data = make_panel({4: 8, 6: 10, 0: 20})
        late = (data["g"] == 0) & (data["unit"] % 2 == 0) & (data["t"] < 7)
        gaps = np.random.default_rng(3).uniform(size=len(data)) < 0.1
        data = data[~late & ~gaps].reset_index(drop=True)

        def effects(frame):
            fit = _fit(name, frame)
            if not hasattr(fit, "aggregate"):
                return {e: row["effect"] for e, row in fit.event_study_effects.items()}
            es = quiet(fit.aggregate, "event_study")
            return dict(zip(es.event_time, es.att))

        base, counts = effects(data), support_of(_fit(name, data)).counts
        weights = {e: np.zeros(len(data)) for e in counts}
        for row in range(len(data)):
            moved = data.copy()
            moved.loc[row, "y"] += 1.0
            moved = effects(moved)
            for e in weights:
                weights[e][row] = moved[e] - base[e]
        assert len(counts) >= 7
        for e, w in weights.items():
            per_unit = np.sqrt(np.bincount(data["unit"], weights=w**2))
            effective = per_unit.sum() ** 2 / (per_unit**2).sum()
            assert 0.15 * effective < counts[e] < 0.8 * effective, e

    def test_bootstrapped_two_stage_keeps_its_counts(self):
        data = make_panel({5: 6, 0: 30})
        fit = quiet(dd.TwoStageDiD(pretrends=True, n_bootstrap=20, seed=1).fit, data, **KW)
        assert support_of(fit).counts[-2] == 6
        section = pretrend_section(fit)
        assert section["n_smallest_group"] == 6
        assert any(w.startswith("Only 6 ") for w in section["warnings"])

    def test_stacked_counts_the_union_of_its_control_sets(self):
        # Two windows with 12 never-treated units each, none observed in both.
        data = make_panel({4: 40, 11: 40, 0: 24}, n_periods=14)
        early = (data["g"] == 0) & (data["unit"] % 2 == 0)
        late = (data["g"] == 0) & (data["unit"] % 2 == 1)
        data = data[~(early & (data["t"] > 7)) & ~(late & (data["t"] <= 7))]
        estimator = dd.StackedDiD(kappa_pre=3, kappa_post=2, control_group="never_treated")
        assert support_of(quiet(estimator.fit, data, **KW)).counts[-2] == 24

    @pytest.mark.parametrize("cluster", ["unit", "unit_subexp"])
    def test_stacked_counts_a_reused_control_once(self, cluster):
        data = make_panel({4: 26, 6: 26, 8: 26, 0: 12}, n_periods=12)
        estimator = dd.StackedDiD(
            kappa_pre=3, kappa_post=2, cluster=cluster, control_group="never_treated"
        )
        support = support_of(quiet(estimator.fit, data, **KW))
        assert support.kind == "units" and support.counts[-2] == 12  # not 36

    def test_a_cohort_that_adopts_after_the_last_period_counts(self):
        data = make_panel({9: 8, 5: 60, 0: 80})
        counts = support_of(_fit("CallawaySantAnna", data)).counts
        assert counts[-7] == 8  # cohort 9 alone

    def test_a_reference_cell_does_not_count(self):
        # Period 4 is missing: cohort 5's base is event time -2, where cohort 7
        # has an estimate.
        data = make_panel({5: 60, 7: 8, 0: 80})
        counts = support_of(_fit("CallawaySantAnna", data[data["t"] != 4])).counts
        assert counts[-2] == 8

    def test_the_threshold_is_per_pre_period(self):
        support = EventSupport({-4: 30, -3: 50}, "units")
        assert too_few_for(support, [-4, -3], 3) is None
        assert too_few_for(support, [-4, -3], 4) == 30
        assert too_few_for(None, [-4], 4) is None
        assert too_few_for(support, [-4, 7], 1) == 0  # an event time with no unit on record


class TestPretrendPolicy:
    @pytest.mark.parametrize("name", ESTIMATORS)
    def test_small_fits_use_bonferroni_and_large_fits_the_joint_wald(self, name):
        small = pretrend_section(_fit(name, make_panel({5: 14, 0: 30})))
        assert small["method"] == "bonferroni"
        assert small["n_smallest_group"] == (7 if name == "TripleDifference" else 14)
        assert small["smallest_group_kind"] == "units"
        p = [row["p_value"] for row in small["per_period"]]
        assert small["joint_p_value"] == pytest.approx(min(1.0, len(p) * min(p)), rel=1e-12)

        large = pretrend_section(_fit(name, make_panel({5: 100, 0: 120})))
        assert large["method"].startswith("joint_wald")
        assert "n_smallest_group" not in large

    def test_stacked_counts_only_the_rows_with_weight(self):
        fit = _fit("StackedDiD", make_panel({2: 50, 5: 14, 0: 60}))
        assert fit.trimmed_groups == [2]
        assert pretrend_section(fit)["n_smallest_group"] == 14

        data = make_panel({4: 62, 6: 8, 0: 80}, n_periods=9)
        data["people"] = np.where(data["g"] == 6, 1.0, 0.0)
        fit = quiet(
            dd.StackedDiD(kappa_pre=3, kappa_post=2, weighting="population").fit,
            data,
            **KW,
            population="people",
        )
        section = pretrend_section(fit)
        assert section["method"] == "bonferroni" and section["n_smallest_group"] == 8

    @pytest.mark.parametrize("pre, post, method", [(40, 2, "joint_wald"), (2, 40, "bonferroni")])
    def test_cross_sections_use_each_wave_behind_the_coefficient(self, pre, post, method):
        # Three tested leads need 30 treated rows in every pre-treatment wave.
        rng = np.random.default_rng(18)
        waves = [
            (t, g)
            for t in range(1, 9)
            for g, scale in ((5, 1), (0, 2))
            for _ in range(scale * (pre if t < 5 else post))
        ]
        data = pd.DataFrame(waves, columns=["t", "g"])
        data["unit"], data["y"] = np.arange(len(data)), rng.normal(size=len(data))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = dd.CallawaySantAnna(panel=False, base_period="universal").fit(data, **KW)
        section = pretrend_section(fit)
        assert section["method"].startswith(method)
        if pre == 2:
            assert section["n_smallest_group"] == 2

    @pytest.mark.parametrize(
        "few, rate, advice",
        [
            (2, "about half the time or more with 1 or 2", "is not evidence of one."),
            (3, "12% to 33% of the time with 3 to 5", "is weak evidence."),
            (5, "12% to 33% of the time with 3 to 5", "is weak evidence."),
            (6, "7% to 13% of the time with 6", "needs caution."),
        ],
    )
    def test_caution_is_graded_by_the_smallest_group(self, few, rate, advice):
        fit = _fit("CallawaySantAnna", make_panel({4: 40, 6: few, 0: 60}))
        (caution,) = pretrend_section(fit)["warnings"]
        assert caution.startswith(f"Only {few} treated or comparison units stand")
        assert rate in caution and caution.endswith(advice)

    def test_event_times_of_one_treated_unit_make_the_test_inconclusive(self):
        fit = _fit("CallawaySantAnna", make_panel({4: 40, 6: 1, 0: 60}))
        section = pretrend_section(fit)
        assert section["verdict"] == "inconclusive"
        assert section["n_dropped_undefined"] == 2  # event times -5 and -4: cohort 6 alone

    def test_balanced_container_counts_the_balanced_cohorts(self):
        fit = _fit("CallawaySantAnna", make_panel({4: 12, 6: 90, 0: 150}))
        assert support_of(fit).counts[-2] == 102
        assert support_of(fit, balance_e=4).counts[-2] == 12

    def test_balanced_container_drops_a_cohort_whose_anchor_is_undefined(self):
        data = make_panel({4: 55, 5: 8, 0: 90})
        # No unit of cohort 4 is observed at its event time 3, though others are.
        data = data[~((data["g"] == 4) & (data["t"] == 7))]
        fit = _fit("CallawaySantAnna", data)
        balanced = quiet(fit.aggregate, "event_study", balance_e=3)
        assert getattr(balanced, SUPPORT_ATTR).counts[-2] == 8
        _, messages = TestSmoothnessWarning.caught(HonestDiD(method="smoothness").fit, balanced)
        assert len(messages) == 1 and "only 8 " in messages[0]

    def test_two_stage_balance_needs_the_whole_window(self):
        data = make_panel({4: 12, 6: 90, 0: 150})
        fit = _fit("TwoStageDiD", data)
        # Only cohort 4 is observed at every event time from -2 to the last, 4.
        assert support_of(fit, balance_e=2).counts[-2] == 12
        capped = quiet(dd.TwoStageDiD(pretrends=True, horizon_max=2).fit, data, **KW)
        assert support_of(capped, balance_e=2).counts[-2] == 102

    def test_clusters_replace_units_and_the_survey_f_reference(self):
        data = make_panel({5: 8, 0: 24}, per_cluster=6)
        clustered = quiet(dd.CallawaySantAnna(cluster="cluster").fit, data, **KW)
        survey = quiet(
            dd.CallawaySantAnna().fit,
            data,
            **KW,
            survey_design=dd.SurveyDesign(weights="w", psu="cluster"),
        )
        for fit in (clustered, survey):
            section = pretrend_section(fit)
            assert section["method"] == "bonferroni"
            assert section["n_smallest_group"] == 8
            assert section["smallest_group_kind"] == "clusters"
            assert "df_denom" not in section

    def test_reports_name_the_reason_and_warn_when_very_few(self):
        fit = _fit("CallawaySantAnna", make_panel({5: 14, 0: 30}))
        clause = "Bonferroni over the pre-periods because the smallest group has 14 units"
        report = quiet(DiagnosticReport, fit)
        assert clause in quiet(report.summary)
        assert clause in quiet(BusinessReport(fit).summary)
        assert "warnings" not in pretrend_section(fit)

        few = _fit("CallawaySantAnna", make_panel({5: 6, 0: 30}))
        (message,) = pretrend_section(few)["warnings"]
        assert message.startswith("Only 6 treated or comparison units")
        assert any(message in w for w in quiet(lambda: DiagnosticReport(few).to_dict())["warnings"])
        business = BusinessReport(few)
        assert message in quiet(business.summary) and message in quiet(business.full_report)
        topics = [c["topic"] for c in quiet(business.caveats)]
        assert topics.count("pretrends_small_sample") == 1
        # The summary keeps the first other warning (here: no HonestDiD run).
        varying = quiet(
            dd.CallawaySantAnna(base_period="varying").fit, make_panel({5: 6, 0: 30}), **KW
        )
        business = BusinessReport(varying)
        shown = {c["topic"]: c["message"] for c in quiet(business.caveats)}
        summary = quiet(business.summary)
        assert shown["pretrends_small_sample"] in summary
        assert shown["sensitivity_skipped"] in summary
        assert "pretrends_small_sample" not in [
            c["topic"] for c in quiet(BusinessReport(fit).caveats)
        ]

    def test_a_replayed_section_keeps_the_reason(self):
        fit = _fit("CallawaySantAnna", make_panel({5: 14, 0: 30}))
        section = pretrend_section(fit)
        replay = quiet(
            lambda: DiagnosticReport(fit, precomputed={"parallel_trends": section}).to_dict()
        )["parallel_trends"]
        assert replay["n_smallest_group"] == 14
        assert replay["smallest_group_kind"] == "units" and "warnings" not in replay

        few = _fit("CallawaySantAnna", make_panel({5: 6, 0: 30}))
        section = pretrend_section(few)
        given = {"precomputed": {"parallel_trends": section}}
        report = quiet(lambda: DiagnosticReport(few, **given).to_dict())
        assert report["parallel_trends"]["warnings"] == section["warnings"]
        assert any(section["warnings"][0] in w for w in report["warnings"])
        business = BusinessReport(few, **given)
        assert section["warnings"][0] in quiet(business.summary)
        assert section["warnings"][0] in quiet(business.full_report)

    @pytest.mark.parametrize("count", [np.nan, np.inf, 5.5, -0.5, -3])
    def test_a_replayed_section_drops_a_value_that_is_not_a_count(self, count):
        fit = _fit("CallawaySantAnna", make_panel({5: 6, 0: 30}))
        section = {**pretrend_section(fit), "n_smallest_group": count}
        given = {"precomputed": {"parallel_trends": section}}
        replay = quiet(lambda: DiagnosticReport(fit, **given).to_dict())["parallel_trends"]
        assert replay["joint_p_value"] == section["joint_p_value"]
        assert replay["verdict"] == section["verdict"] and "n_smallest_group" not in replay
        section.pop("warnings")
        business = BusinessReport(fit, **given)
        assert quiet(business.to_dict)["pre_trends"]["verdict"] == section["verdict"]
        assert "pretrends_small_sample" not in [c["topic"] for c in quiet(business.caveats)]

    def test_a_fit_without_counts_keeps_the_joint_wald(self):
        fit = _fit("CallawaySantAnna", make_panel({5: 14, 0: 30}))
        assert pretrend_section(pickle.loads(pickle.dumps(fit)))["method"] == "bonferroni"
        fit = _fit("SunAbraham", make_panel({5: 14, 0: 30}))
        assert pretrend_section(fit)["method"] == "bonferroni"
        delattr(fit, SUPPORT_ATTR)
        assert pretrend_section(fit)["method"].startswith("joint_wald")


class TestSmoothnessWarning:
    @pytest.fixture(scope="class")
    def small(self):
        return quiet(_fit("CallawaySantAnna", make_panel({5: 8, 0: 30})).aggregate, "event_study")

    @staticmethod
    def caught(call, *args, **kwargs):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            out = call(*args, **kwargs)
        return out, [str(w.message) for w in seen if str(w.message).startswith(WARNING)]

    def test_fit_warns_at_zero_and_keeps_the_interval(self, small):
        out, messages = self.caught(HonestDiD(method="smoothness").fit, small)
        assert len(messages) == 1
        assert "only 8 treated or comparison units" in messages[0]
        assert "for 3 pre-period(s)" in messages[0]
        bare = pickle.loads(pickle.dumps(small))
        delattr(bare, SUPPORT_ATTR)
        unwarned, none = self.caught(HonestDiD(method="smoothness").fit, bare)
        assert none == []
        assert (out.ci_lb, out.ci_ub) == (unwarned.ci_lb, unwarned.ci_ub)

    @pytest.mark.parametrize(
        "honest", [HonestDiD(method="smoothness", M=0.1), HonestDiD(method="relative_magnitude")]
    )
    def test_no_warning_elsewhere(self, small, honest):
        assert self.caught(honest.fit, small)[1] == []

    def test_no_warning_with_enough_units(self):
        es = quiet(_fit("CallawaySantAnna", make_panel({5: 40, 0: 60})).aggregate, "event_study")
        assert self.caught(HonestDiD(method="smoothness").fit, es)[1] == []

    def test_grid_and_breakdown_warn_once(self, small):
        honest = HonestDiD(method="smoothness")
        assert len(self.caught(honest.sensitivity_analysis, small, M_grid=[0, 0.1])[1]) == 1
        # The M=0 interval decides the breakdown value of a grid without 0 too.
        assert len(self.caught(honest.sensitivity_analysis, small, M_grid=[0.1, 0.2])[1]) == 1
        assert len(self.caught(honest.sensitivity_analysis, small, M_grid=[0])[1]) == 1
        relative = HonestDiD(method="relative_magnitude")
        assert self.caught(relative.sensitivity_analysis, small, M_grid=[3, 4])[1] == []
        assert len(self.caught(honest.breakdown_value, small)[1]) == 1

    def test_only_the_weighted_post_periods_count(self):
        # Event times 2 and 3 rest on the 8 units of cohort 3 alone.
        data = make_panel({3: 8, 5: 60, 0: 80}, n_periods=6)
        es = quiet(_fit("CallawaySantAnna", data).aggregate, "event_study")
        average = HonestDiD(method="smoothness")
        first = HonestDiD(method="smoothness", l_vec=np.array([1.0, 0.0, 0.0, 0.0]))
        (message,) = self.caught(average.fit, es)[1]
        assert "only 8 treated or comparison units" in message
        assert self.caught(first.fit, es)[1] == []


class TestBenchmark:
    def test_undefined_draws_are_inconclusive_not_non_rejections(self):
        path = Path(__file__).parents[1] / "benchmarks" / "python" / "pretrend_small_sample.py"
        if not path.exists():
            pytest.skip("benchmark script not shipped with this checkout")
        spec = importlib.util.spec_from_file_location("pretrend_small_sample", path)
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        fit = _fit("SunAbraham", make_panel({5: 14, 0: 30}))
        assert len(bench.surface(fit)[0]) == 3
        fit.event_study_effects[-3]["p_value"] = np.nan
        assert bench.surface(fit) is None
        assert pretrend_section(fit)["verdict"] == "inconclusive"

        # One treated respondent in the first wave: that lead has no inference and
        # no covariance entry.
        rows = [(t, g) for t in range(1, 7) for g in (5, 0) for _ in range(12)]
        waves = pd.DataFrame(rows, columns=["t", "g"])
        waves["unit"] = np.arange(len(waves))
        waves["y"] = np.random.default_rng(4).normal(size=len(waves))
        first = waves.index[(waves["t"] == 1) & (waves["g"] == 5)]
        single = quiet(
            dd.CallawaySantAnna(panel=False, base_period="universal").fit,
            waves.drop(first[1:]),
            **KW,
        )
        assert bench.surface(single) is None
        assert pretrend_section(single)["verdict"] == "inconclusive"

        # Only the reference before adoption, and a fit without a joint covariance.
        early = quiet(dd.SunAbraham().fit, make_panel({2: 14, 0: 30}), **KW)
        assert bench.surface(early) is None
        replay = quiet(dd.SunAbraham(n_bootstrap=20, seed=1).fit, make_panel({5: 14, 0: 30}), **KW)
        assert replay.event_study_vcov_index is None and bench.surface(replay) is None
        # Event time -2 is the reference of cohort 4 and an estimate of cohort 6.
        data = make_panel({4: 35, 6: 35, 0: 105})
        shared = quiet(dd.SunAbraham().fit, data[~((data["g"] == 4) & (data["t"] == 3))], **KW)
        assert -2 in shared.reference_event_times
        assert len(bench.surface(shared)[0]) == len(pretrend_section(shared)["per_period"])
        shared.event_study_effects[-2]["p_value"] = np.nan
        assert pretrend_section(shared)["verdict"] == "inconclusive"
        assert bench.surface(shared) is None

        triple = _fit("TripleDifference", make_panel({5: 14, 0: 30}))
        times, _, p, _, counts = bench.surface(triple)
        rows = pretrend_section(triple)["per_period"]
        assert len(times) > 1 and max(times) < 0 and set(times) <= set(counts)
        assert dict(zip(times, p)) == {row["period"]: row["p_value"] for row in rows}

        assert bench.checks([], [])["largest_chi2_rate_at_or_above_rule"] is None
        assert bench.rate(3, 4) == 0.75 and bench.rate(0, 0) is None
        assert bench.excludes_zero(SimpleNamespace(ci_lb=0.1, ci_ub=0.2)) is True
        assert bench.excludes_zero(SimpleNamespace(ci_lb=-0.1, ci_ub=0.2)) is False
        assert bench.excludes_zero(SimpleNamespace(ci_lb=np.nan, ci_ub=0.2)) is None

    def test_committed_numbers_support_the_rule(self):
        path = Path(__file__).parents[1] / "benchmarks" / "data" / "pretrend_small_sample.json"
        if not path.exists():
            pytest.skip("benchmark data not shipped with this checkout")
        payload = json.loads(path.read_text())
        assert payload["meta"]["units_per_pre_period_rule"] == UNITS_PER_PRE_PERIOD
        null = [c for c in payload["pretrend"] if c["trend"] == 0.0]
        large = [c for c in null if c["units_per_pre_period"] >= UNITS_PER_PRE_PERIOD]
        small = [c for c in null if c["units_per_pre_period"] < UNITS_PER_PRE_PERIOD]
        smooth = [
            c for c in payload["smoothness"] if c["units_per_pre_period"] >= UNITS_PER_PRE_PERIOD
        ]
        assert large and small and smooth
        assert max(c["chi2_rate"] for c in large) <= 0.10
        assert max(c["excludes_zero_rate"] for c in smooth) <= 0.10
        for c in small:
            p = c["chi2_rate"]
            noise = 1.96 * np.sqrt(max(p * (1 - p), 1e-4) / c["n_replications"])
            assert c["bonferroni_rate"] <= p + noise
        assert {c["estimator"] for c in payload["pretrend"]} == set(ESTIMATORS)
