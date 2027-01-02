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
from scipy import stats

import diff_diff as dd
from diff_diff import BusinessReport, DiagnosticReport, HonestDiD
from diff_diff._treated_support import (
    FEW_UNITS,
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


def expected_p(section):
    """The p-value of each tested event time, by hand from its estimate and count."""
    out = []
    for row in section["per_period"]:
        p, n = row["p_value"], row["n_smallest_group"]
        if n < 12:
            p = max(p, 2 * stats.t.sf(abs(row["coef"] / row["se"]), n - 1))
        out.append(p)
    return out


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
        assert section["joint_p_value"] == pytest.approx(
            min(1.0, 2 * min(expected_p(section))), rel=1e-12
        )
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

    @pytest.mark.parametrize("n_treated, few", [(2, True), (10, True), (11, True), (12, False)])
    def test_one_tested_lead_uses_t_below_twelve_units(self, n_treated, few):
        # The joint Wald of one lead needs 10 units; 10 and 11 still get the t version.
        fit = quiet(dd.SunAbraham().fit, make_panel({3: n_treated, 0: 60}), **KW)
        section = pretrend_section(fit)
        (row,) = section["per_period"]
        assert section["n_pre_periods"] == 1 and row["n_smallest_group"] == n_treated
        assert (section["method"] == "bonferroni") is few
        assert bool(section.get("warnings")) is few
        assert section.get("few_unit_periods") == ([row["period"]] if few else None)
        wald = stats.chi2.sf((row["coef"] / row["se"]) ** 2, 1)
        expected = expected_p(section)[0] if few else wald
        assert section["joint_p_value"] == pytest.approx(expected, rel=1e-9)
        assert ("p_value_few_units" in row) is few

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
        p = [row["p_value"] for row in small["per_period"]]  # 7 units change nothing here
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

    @pytest.mark.parametrize("few", [2, 3, 11])
    def test_the_caution_names_the_event_times_it_can_hardly_test(self, few):
        fit = _fit("CallawaySantAnna", make_panel({4: 40, 6: few, 0: 60}))
        (caution,) = pretrend_section(fit)["warnings"]
        assert caution.startswith(f"Only {few} treated or comparison units stand")
        assert (
            "At event times -5 and -4 (fewer than 12 units) the check can hardly detect" in caution
        )
        assert caution.endswith("is not evidence of parallel trends.")

    def test_a_section_of_an_older_release_gets_a_general_caution(self):
        fit = _fit("CallawaySantAnna", make_panel({5: 6, 0: 30}))
        old = {"joint_p_value": 0.4, "method": "bonferroni", "n_smallest_group": 6}
        old["smallest_group_kind"] = "units"
        report = BusinessReport(fit, precomputed={"parallel_trends": old})
        assert "the pre-trend check can find a violation when there is none" in quiet(
            report.summary
        )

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
        section = pretrend_section(fit)
        assert section["method"].startswith("joint_wald")
        assert section["unit_counts_recorded"] is False
        (note,) = section["warnings"]
        assert note.startswith("This fit does not record how many units")
        caveats = quiet(BusinessReport(fit).caveats)
        assert any(note in c["message"] and c["severity"] == "info" for c in caveats)


class TestFewUnits:
    """Event times of one unit are left out; 2 to 11 units are compared with a t."""

    NAMES = ["CallawaySantAnna", "SunAbraham", "TwoStageDiD", "ImputationDiD", "WooldridgeDiD"]

    @staticmethod
    def fit(name, data, **kwargs):
        if name == "ImputationDiD":
            return quiet(dd.ImputationDiD(pretrends=True, **kwargs).fit, data, **KW)
        if name == "WooldridgeDiD":
            estimator = dd.WooldridgeDiD(control_group="never_treated", **kwargs)
            return quiet(quiet(estimator.fit, data, **KW).aggregate, "event_study")
        return _fit(name, data)

    @pytest.mark.parametrize("name", NAMES)
    def test_one_unit_is_left_out_and_named(self, name):
        fit = self.fit(name, make_panel({4: 40, 6: 1, 0: 60}))
        section = pretrend_section(fit)
        left_out = [{"period": e, "n_smallest_group": 1} for e in (-5, -4)]
        assert section["periods_left_out"] == left_out  # cohort 6 alone
        assert section["verdict"] != "inconclusive"
        assert {row["period"] for row in section["per_period"]} <= {-3, -2, -1}
        assert section["n_pre_periods"] == len(section["per_period"]) > 0
        assert "few_unit_periods" not in section

        sentence = section["warnings"][0]
        assert sentence.startswith("The pre-trend check leaves out event times -5 and -4, which")
        report, business = DiagnosticReport(fit), BusinessReport(fit)
        assert sentence in quiet(report.summary) and sentence in quiet(report.full_report)
        assert sentence in quiet(business.summary) and sentence in quiet(business.full_report)
        lifted = quiet(business.to_dict)["pre_trends"]
        assert lifted["periods_left_out"] == left_out and lifted["unit_counts_recorded"] is True
        assert lifted["verdict"] == section["verdict"]

    @pytest.mark.parametrize("name", NAMES)
    @pytest.mark.parametrize("few", [2, 11, 12])
    def test_two_to_eleven_units_use_t(self, name, few):
        fit = self.fit(name, make_panel({4: 40, 6: few, 0: 60}, seed=few))
        section = pretrend_section(fit)
        counts = {row["period"]: row["n_smallest_group"] for row in section["per_period"]}
        assert counts[-5] == counts[-4] == few and "periods_left_out" not in section
        assert section["method"] == "bonferroni"
        p = expected_p(section)
        assert section["joint_p_value"] == pytest.approx(min(1.0, len(p) * min(p)), rel=1e-9)
        t_periods = [-5, -4] if few < 12 else None
        assert section.get("few_unit_periods") == t_periods
        rows = [row for row in section["per_period"] if row["period"] in (t_periods or [])]
        assert all(row["df_few_units"] == few - 1 for row in rows)
        text = quiet(DiagnosticReport(fit).summary)
        assert ("with t(units - 1) p-values at event times -5 and -4" in text) is (few < 12)
        lifted = quiet(BusinessReport(fit).to_dict)["pre_trends"]
        assert lifted["few_unit_periods"] == t_periods

    @pytest.mark.parametrize("name", NAMES)
    def test_no_period_left_is_inconclusive(self, name):
        fit = self.fit(name, make_panel({5: 1, 0: 60}))
        section = pretrend_section(fit)
        assert (section["verdict"], section["method"]) == ("inconclusive", "inconclusive")
        assert section["joint_p_value"] is None and section["n_pre_periods"] == 0
        assert section["periods_left_out"]
        assert section["reason"].startswith("No pre-period has enough units to be tested")
        for report in (DiagnosticReport(fit), BusinessReport(fit)):
            text = quiet(report.summary)
            assert section["reason"] in text and "unassessed" in text
            assert "consistent with parallel trends" not in text
            assert "No pre-period has enough units" in quiet(report.full_report)

    def test_cohorts_of_one_unit_each_explain_a_missing_standard_error(self):
        # Two one-unit cohorts reach event times -5 and -4 together or alone.
        data = make_panel({4: 40, 6: 1, 7: 1, 0: 60})
        fit = _fit("CallawaySantAnna", data)
        section = pretrend_section(fit)
        assert section["periods_left_out"] == [
            {"period": -6, "n_smallest_group": 1},
            {"period": -5, "n_smallest_group": 2},
            {"period": -4, "n_smallest_group": 2},
        ]
        assert section["verdict"] != "inconclusive"

    def test_another_missing_standard_error_stays_inconclusive(self):
        # With and without an event time that is left out; also with few units.
        for cohorts in ({5: 40, 0: 60}, {5: 6, 0: 60}, {4: 40, 6: 1, 0: 60}):
            fit = _fit("SunAbraham", make_panel(cohorts))
            fit.event_study_effects[-3]["se"] = np.nan
            section = pretrend_section(fit)
            assert section["verdict"] == "inconclusive" and section["n_dropped_undefined"] == 1
            assert section["joint_p_value"] is None
            assert ("periods_left_out" in section) is (6 in cohorts)
            for report in (DiagnosticReport(fit), BusinessReport(fit)):
                for text in (quiet(report.summary), quiet(report.full_report)):
                    assert "No pre-period has enough units" not in text
                    assert ("leaves out event times -5 and -4" in text) is (6 in cohorts)

    def test_hc2_bm_keeps_its_p_values(self):
        fit = quiet(dd.SunAbraham(vcov_type="hc2_bm").fit, make_panel({5: 6, 0: 30}), **KW)
        section = pretrend_section(fit)
        p = [row["p_value"] for row in section["per_period"]]
        assert section["joint_p_value"] == pytest.approx(min(1.0, len(p) * min(p)), rel=1e-12)
        assert all(row["n_smallest_group"] == 6 for row in section["per_period"])
        assert "few_unit_periods" not in section and "n_smallest_group" not in section

    def test_a_bootstrap_replaces_the_hc2_bm_p_values(self):
        estimator = dd.SunAbraham(vcov_type="hc2_bm", n_bootstrap=39, seed=1)
        section = pretrend_section(quiet(estimator.fit, make_panel({5: 3, 0: 30}, seed=2), **KW))
        p = expected_p(section)
        assert section["joint_p_value"] == pytest.approx(min(1.0, len(p) * min(p)), rel=1e-12)
        assert len(section["few_unit_periods"]) == len(p) == 3

    def test_jackknife_uses_t_of_the_smaller_side(self):
        # Its own p-values use t(all clusters - 1), here t(35), with 6 treated units.
        fit = quiet(dd.CallawaySantAnna(vcov_type="jackknife").fit, make_panel({5: 6, 0: 30}), **KW)
        section = pretrend_section(fit)
        p = expected_p(section)
        assert section["joint_p_value"] == pytest.approx(min(1.0, len(p) * min(p)), rel=1e-12)
        assert section["few_unit_periods"] == [row["period"] for row in section["per_period"]]

    def test_triple_difference_is_not_adjusted(self):
        fit = _fit("TripleDifference", make_panel({5: 40, 7: 3, 0: 60}))
        section = pretrend_section(fit)
        assert min(row["n_smallest_group"] for row in section["per_period"]) < 12
        p = [row["p_value"] for row in section["per_period"]]
        assert section["joint_p_value"] == pytest.approx(min(1.0, len(p) * min(p)), rel=1e-12)
        assert not {"few_unit_periods", "periods_left_out"} & set(section)
        assert "can find a violation when there is none" in section["warnings"][0]

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    def test_imputation_counts(self, n_bootstrap):
        data = make_panel({4: 10, 6: 14, 0: 20})
        fit = self.fit("ImputationDiD", data, n_bootstrap=n_bootstrap, seed=1)
        counts = support_of(fit).counts
        # Cohort 6 before adoption also estimates the time effects of cohort 4.
        assert {e: counts[e] for e in (-5, -4, -3, -2)} == {-5: 14, -4: 14, -3: 24, -2: 24}
        assert pretrend_section(fit)["unit_counts_recorded"] is True
        balanced = quiet(dd.ImputationDiD(pretrends=True).fit, data, **KW)
        assert not hasattr(quiet(balanced.aggregate, "event_study", balance_e=2), SUPPORT_ATTR)

    def test_wooldridge_counts(self):
        data = make_panel({4: 10, 6: 14, 0: 20})
        counts = getattr(self.fit("WooldridgeDiD", data), SUPPORT_ATTR).counts
        assert {e: counts[e] for e in (-5, -4, -3, -2)} == {-5: 14, -4: 14, -3: 20, -2: 20}
        data = make_panel({5: 8, 0: 16}, per_cluster=4)
        design = dd.SurveyDesign(weights="w", psu="cluster")
        for estimator, extra in (
            (dd.WooldridgeDiD(control_group="never_treated", cluster="cluster"), {}),
            (dd.WooldridgeDiD(control_group="never_treated"), {"survey_design": design}),
            (dd.ImputationDiD(pretrends=True, cluster="cluster"), {}),
            (dd.ImputationDiD(pretrends=True), {"survey_design": design}),
        ):
            fit = quiet(estimator.fit, data, **KW, **extra)
            support = getattr(quiet(fit.aggregate, "event_study"), SUPPORT_ATTR)
            assert support.kind == "clusters" and support.counts[-3] == 8

    def test_wooldridge_nonlinear_counts_units_seen_once(self):
        """Logit and Poisson have cohort effects, which do not absorb a unit seen once."""
        rng = np.random.default_rng(3)
        waves = [(100 * t + k, t, 5) for t in range(1, 8) for k in range(21)]
        panel = [(i, t, 0) for i in range(30) for t in range(1, 8)]
        panel += [(900 + i, t, 5) for i in range(2) for t in range(1, 8)]
        data = pd.DataFrame(waves + panel, columns=["unit", "t", "g"])
        data["y"] = rng.poisson(3.0, len(data)).astype(float)
        counts = {}
        for method in ("ols", "poisson", "logit"):
            frame = data.assign(y=(data["y"] > 3).astype(float)) if method == "logit" else data
            fit = quiet(dd.WooldridgeDiD(method=method, anticipation=2).fit, frame, **KW)
            counts[method] = support_of(fit).counts
        assert counts["poisson"] == counts["logit"]
        assert {e: counts["poisson"][e] for e in (-2, -1, 0)} == {-2: 23, -1: 23, 0: 23}
        assert counts["ols"][-1] == 2  # unit effects absorb the units seen once

    def test_wooldridge_anticipation_placebos_follow_the_rule(self):
        data = make_panel({4: 2, 6: 2, 0: 40})
        fit = quiet(dd.WooldridgeDiD(anticipation=1).fit, data, **KW)
        assert fit.control_group == "not_yet_treated"
        assert support_of(fit).counts[-1] == 4
        section = pretrend_section(fit)
        (row,) = section["per_period"]
        assert row["n_smallest_group"] == 4
        assert section["joint_p_value"] == pytest.approx(expected_p(section)[0])

    @pytest.mark.parametrize("n_bootstrap", [0, 19])
    def test_frequency_weights_count_every_copy(self, n_bootstrap):
        """As in the variance. A named PSU or cluster holds all copies of its rows."""
        data = make_panel({5: 2, 7: 3, 0: 20})
        data["f"] = np.where(data["g"] == 5, 15, 2)
        written = data.loc[data.index.repeat(data["f"])].copy()
        written["unit"] = written["unit"] * 100 + written.groupby(["unit", "t"]).cumcount()
        frequency = dd.SurveyDesign(weights="f", weight_type="fweight")
        named = dd.SurveyDesign(weights="f", weight_type="fweight", psu="unit")

        def counts(frame, design=None, **options):
            estimator = dd.SunAbraham(n_bootstrap=n_bootstrap, seed=1, **options)
            return support_of(quiet(estimator.fit, frame, **KW, survey_design=design)).counts

        stored = counts(data, frequency)
        assert stored == counts(written) and stored[-2] == 36 and stored[-6] == 6
        assert counts(data, named)[-2] == counts(data, frequency, cluster="unit")[-2] == 5

    def test_a_replayed_section_keeps_the_rule(self):
        fit = _fit("CallawaySantAnna", make_panel({4: 40, 6: 3, 7: 1, 0: 60}))
        section = pretrend_section(fit)
        assert section["few_unit_periods"] and section["periods_left_out"]
        given = {"precomputed": {"parallel_trends": section}}
        report = quiet(lambda: DiagnosticReport(fit, **given).to_dict())["parallel_trends"]
        names = ("few_unit_periods", "periods_left_out", "unit_counts_recorded", "verdict")
        names += ("per_period", "n_pre_periods")
        assert all(report[name] == section[name] for name in names)
        business = BusinessReport(fit, **given)
        assert all(note in quiet(business.summary) for note in section["warnings"][:2])
        lifted = quiet(business.to_dict)["pre_trends"]
        assert lifted["n_pre_periods"] == section["n_pre_periods"] > 0

    @staticmethod
    def survey_panel(side, sampled, removed):
        """Leads whose treated side is cohort 7, or whose comparison side in wave 1, has
        ``sampled`` PSUs of a common stratum and ``removed`` ones alone in theirs."""
        few = sampled + removed
        treated = side == "treated"
        data = make_panel({4: 40, 7: few, 0: 60} if treated else {5: 40, 0: 60})
        rank = data["unit"] - 40
        data["psu"] = data["unit"]
        data["stratum"] = np.where((rank >= sampled) & (rank < few), 1 + rank, 0)
        if not treated:  # the other comparison units join in wave 2
            data = data[(data["t"] > 1) | (rank < few)].reset_index(drop=True)
        return data

    DESIGN = dict(weights="w", psu="psu", strata="stratum", lonely_psu="remove")

    @pytest.mark.parametrize("side", ["treated", "comparison"])
    @pytest.mark.parametrize("panel", [True, False])
    @pytest.mark.parametrize("sampled, removed", [(0, 1), (0, 2), (1, 0), (1, 2)])
    def test_no_psu_in_the_variance_is_not_one(self, side, panel, sampled, removed):
        data = self.survey_panel(side, sampled, removed)
        if not panel:
            data["unit"] = np.arange(len(data))
        estimator = dd.CallawaySantAnna(base_period="universal", panel=panel)
        fit = quiet(estimator.fit, data, **KW, survey_design=dd.SurveyDesign(**self.DESIGN))
        section = pretrend_section(fit)
        few = [-6, -5, -4] if side == "treated" else [-4]
        if sampled:
            assert [row["period"] for row in section["periods_left_out"]] == few
            assert section["verdict"] != "inconclusive" and section["n_pre_periods"] == 2
            return
        assert section["verdict"] == "inconclusive" and section["joint_p_value"] is None
        assert section["n_dropped_undefined"] == len(few) and section["n_pre_periods"] == 2
        assert "periods_left_out" not in section
        assert "the variance uses no PSU" in section["withheld_reason"]
        for report in (DiagnosticReport(fit), BusinessReport(fit)):
            assert section["withheld_reason"] in quiet(report.summary)
            assert section["withheld_reason"] in quiet(report.full_report)
        given = {"precomputed": {"parallel_trends": section}}
        replay = quiet(lambda: DiagnosticReport(fit, **given).to_dict())["parallel_trends"]
        for key in ("status", "verdict", "withheld_reason", "n_dropped_undefined", "reason"):
            assert replay[key] == section[key]

    @staticmethod
    def se_of(fit, event_time):
        if fit.event_study_effects is not None:
            return fit.event_study_effects[event_time]["se"]
        rows = quiet(fit.aggregate, "event_study").to_dataframe().set_index("event_time")
        return rows.loc[event_time, "se"]

    @pytest.mark.parametrize("side", ["treated", "comparison"])
    @pytest.mark.parametrize("name", NAMES[1:])
    def test_one_psu_that_the_variance_leaves_out(self, name, side):
        kwargs = {"pretrends": True} if name in ("TwoStageDiD", "ImputationDiD") else {}
        if name == "WooldridgeDiD":
            kwargs = {"control_group": "never_treated"}
        for sampled, removed in ((0, 1), (1, 0), (0, 2), (1, 2)):
            data = self.survey_panel(side, sampled, removed)
            design = dd.SurveyDesign(**self.DESIGN)
            fit = quiet(getattr(dd, name)(**kwargs).fit, data, **KW, survey_design=design)
            if name == "WooldridgeDiD":
                fit = quiet(fit.aggregate, "event_study")
            assert np.isnan(self.se_of(fit, -4))
            section = pretrend_section(fit)
            assert (section["verdict"] == "inconclusive") is (sampled == 0)
            assert ("periods_left_out" in section) is (sampled == 1)

    @pytest.mark.parametrize("fixed", ["treated", "comparison"])
    @pytest.mark.parametrize("name", NAMES + ["repeated cross-sections", "StackedDiD", "draws"])
    def test_a_side_that_the_design_fixes_sets_no_count(self, name, fixed):
        # One side is one PSU, all of its stratum. The other has 60, whose change after
        # wave 1 is -1 or 1: the lead of 5 has a standard error of sqrt(60 / 59 / 60).
        treated = np.arange(61) < (1 if fixed == "treated" else 60)
        few = treated == (fixed == "treated")
        data = pd.DataFrame({"unit": np.repeat(np.arange(61), 4), "t": [1, 2, 3, 4] * 61})
        few, later = few[data["unit"]], data["t"] > 1
        data["g"], data["w"] = np.where(treated[data["unit"]], 3, 0), 1.0
        data["y"] = later * (np.where(few, 0, 2 * (data["unit"] % 2) - 1) - 5 * (data["g"] == 3))
        data["stratum"], data["psu"] = few.astype(int), data["unit"]
        data["fpc"] = np.where(few, 1, 1_000_000)
        estimator = {
            "CallawaySantAnna": lambda: dd.CallawaySantAnna(base_period="universal"),
            "repeated cross-sections": lambda: dd.CallawaySantAnna(
                base_period="universal", panel=False
            ),
            "SunAbraham": dd.SunAbraham,
            "draws": lambda: dd.SunAbraham(n_bootstrap=20, seed=1),
            "TwoStageDiD": lambda: dd.TwoStageDiD(pretrends=True),
            "ImputationDiD": lambda: dd.ImputationDiD(pretrends=True),
            "WooldridgeDiD": lambda: dd.WooldridgeDiD(control_group="never_treated"),
            "StackedDiD": lambda: dd.StackedDiD(kappa_pre=2, kappa_post=1),
        }[name]()
        if name == "repeated cross-sections":
            data["unit"] = np.arange(len(data))
        design = dd.SurveyDesign(weights="w", psu="psu", strata="stratum", fpc="fpc")
        fit = quiet(estimator.fit, data, **KW, survey_design=design)
        if name == "WooldridgeDiD":
            fit = quiet(fit.aggregate, "event_study")
        section = pretrend_section(fit)
        (row,) = section["per_period"]
        assert (row["period"], row["n_smallest_group"]) == (-2, 60)
        if name not in ("TwoStageDiD", "repeated cross-sections", "draws"):
            assert row["se"] == pytest.approx(59**-0.5, rel=1e-4)
        assert "periods_left_out" not in section and "few_unit_periods" not in section
        assert quiet(BusinessReport(fit).to_dict)["pre_trends"]["verdict"] == section["verdict"]
        if name == "draws":  # 20 draws give p-values of at least 1 / 21
            return
        assert section["verdict"] == "clear_violation"

    @pytest.mark.parametrize("name", NAMES)
    def test_only_psus_that_the_variance_uses_count(self, name):
        # Cohort 6: 12 PSUs of a census and 3 sampled ones, or also 12 alone in their strata.
        kwargs = {"pretrends": True} if name in ("TwoStageDiD", "ImputationDiD") else {}
        if name == "WooldridgeDiD":
            kwargs = {"control_group": "never_treated"}
        data = make_panel({4: 40, 6: 27, 0: 60})
        rank = data["unit"] - 40
        census, alone = (rank >= 0) & (rank < 12), (rank >= 12) & (rank < 24)
        data["stratum"] = np.select([census, alone], [1, 2 + rank], 0)
        data["fpc"] = np.where(census, 12, 10_000)
        design = dd.SurveyDesign(
            weights="w", psu="unit", strata="stratum", fpc="fpc", lonely_psu="remove"
        )
        fit = quiet(getattr(dd, name)(**kwargs).fit, data, **KW, survey_design=design)
        support = support_of(fit)
        assert support.counts[-4] == 3 and support.counts[-2] == 43
        assert not support.lone and not support.no_variance

    @pytest.mark.parametrize(
        "name, n_bootstrap",
        [(name, n) for name in ("SunAbraham", "ImputationDiD") for n in (0, 20)]
        + [("WooldridgeDiD", 0)],  # its bootstrap takes no survey design
    )
    @pytest.mark.parametrize("in_variance", [5, 1])
    def test_a_lead_that_needs_psus_left_out_of_the_variance(self, name, n_bootstrap, in_variance):
        # The comparison side of waves 1 and 2 has five PSUs in the variance (or one: the others
        # are alone in their strata too), but only the two seen in all waves, which it leaves
        # out, link waves 1 and 2 with the later ones: not the case of one unit. (TwoStageDiD
        # links them through its treated units.)
        data = make_panel({5: 40, 0: 12})
        rank = data["unit"] - 40
        early, late = (rank >= 0) & (rank < 5), (rank >= 5) & (rank < 10)
        data = data[~(early & (data["t"] > 2)) & ~(late & (data["t"] < 3))]
        rank = rank[data.index]
        alone = (rank >= 10) | ((rank >= in_variance) & (rank < 5))
        data["stratum"] = np.where(alone, rank, 0)
        kwargs = {
            "SunAbraham": {},
            "ImputationDiD": {"pretrends": True},
            "WooldridgeDiD": {"control_group": "never_treated"},
        }[name]
        design = dd.SurveyDesign(weights="w", psu="unit", strata="stratum", lonely_psu="remove")
        estimator = getattr(dd, name)(n_bootstrap=n_bootstrap, seed=1, **kwargs)
        fit = quiet(estimator.fit, data, **KW, survey_design=design)
        support = support_of(fit)
        assert support.counts[-4] == in_variance and not support.no_variance and not support.lone
        if name == "WooldridgeDiD":
            fit = quiet(fit.aggregate, "event_study")
        assert np.isnan(self.se_of(fit, -4))
        section = pretrend_section(fit)
        assert section["verdict"] == "inconclusive" and "periods_left_out" not in section

    @pytest.mark.parametrize("name", ["SunAbraham", "TwoStageDiD", "ImputationDiD"])
    def test_a_side_that_could_not_be_counted_is_not_one(self, name, monkeypatch):
        from diff_diff import _lone_clusters

        monkeypatch.setattr(_lone_clusters, "_moves", lambda *args, **kwargs: None)
        # Only the census unit is seen both in wave 1 and in the reference wave 4; the sampled
        # comparison units link the two in a chain, and that takes the solve.
        data = make_panel({5: 20, 0: 11})
        rank, t = data["unit"] - 20, data["t"]
        early, late = (rank >= 0) & (rank < 5), (rank >= 5) & (rank < 10)
        data = data[~(early & (t > 3)) & ~(late & (t < 3))].reset_index(drop=True)
        census = data["unit"] == 30
        data["stratum"], data["fpc"] = census.astype(int), np.where(census, 1, 10_000)
        design = dd.SurveyDesign(weights="w", psu="unit", strata="stratum", fpc="fpc")
        kwargs = {} if name == "SunAbraham" else {"pretrends": True}
        fit = quiet(getattr(dd, name)(**kwargs).fit, data, **KW, survey_design=design)
        section = pretrend_section(fit)
        assert section["verdict"] == "inconclusive" and section["n_dropped_undefined"] >= 1
        assert "periods_left_out" not in section and not support_of(fit).lone

    def test_draws_that_never_vary_the_only_psu_of_a_side(self):
        # "adjust" gives a single lone PSU an analytical variance, but the draws keep it.
        data = self.survey_panel("treated", 0, 1)
        design = dd.SurveyDesign(**{**self.DESIGN, "lonely_psu": "adjust"})
        for n_bootstrap in (0, 20):
            estimator = dd.SunAbraham(n_bootstrap=n_bootstrap, seed=1)
            fit = quiet(estimator.fit, data, **KW, survey_design=design)
            support = support_of(fit)
            few = {-6, -5, -4}
            assert support.lone == (set() if n_bootstrap else few)
            assert support.no_variance >= few if n_bootstrap else not support.no_variance
            if n_bootstrap:
                reason = pretrend_section(fit)["withheld_reason"]
                assert "the variance uses no PSU" in reason and "remove" not in reason
                assert reason in quiet(BusinessReport(fit).full_report)

    @pytest.mark.parametrize("name", ["CallawaySantAnna", "WooldridgeDiD", "TwoStageDiD"])
    def test_one_psu_for_all_rows_is_reported_as_one(self, name):
        data = make_panel({5: 30, 0: 60}).assign(psu=1)
        design = dd.SurveyDesign(weights="w", psu="psu")
        extra = {
            "TwoStageDiD": {"pretrends": True},
            "WooldridgeDiD": {"control_group": "never_treated"},
        }.get(name, {})
        fit = quiet(getattr(dd, name)(**extra).fit, data, **KW, survey_design=design)
        if name == "WooldridgeDiD":
            fit = quiet(fit.aggregate, "event_study")
        assert pretrend_section(fit)["verdict"] == "inconclusive"
        assert {support_of(fit).counts[k] for k in (-3, -2)} == {1}

    def test_a_replayed_section_with_numpy_values_exports_to_json(self):
        fit = _fit("CallawaySantAnna", make_panel({4: 5, 7: 1, 0: 60}))
        section = dict(pretrend_section(fit))
        assert section["few_unit_periods"] and section["periods_left_out"]
        section["few_unit_periods"] = [np.int64(k) for k in section["few_unit_periods"]]
        section["per_period"] = [
            {k: np.int64(v) if isinstance(v, int) else v for k, v in row.items()}
            for row in section["per_period"]
        ]
        section["periods_left_out"] = [
            {name: np.int64(value) for name, value in row.items()}
            for row in section["periods_left_out"]
        ]
        given = {"precomputed": {"parallel_trends": section}}
        for report in (DiagnosticReport, BusinessReport):
            json.dumps(quiet(report(fit, **given).to_dict))

    def test_a_cohort_without_a_psu_in_the_variance_beside_a_large_one(self):
        # Documented limit (REPORTING.md): the event time has a standard error and is tested.
        data = make_panel({3: 1, 4: 40, 0: 60})
        data["psu"], data["stratum"] = data["unit"], (data["g"] == 3).astype(int)
        design = dd.SurveyDesign(**self.DESIGN)
        fit = quiet(
            dd.CallawaySantAnna(base_period="universal").fit, data, **KW, survey_design=design
        )
        support = support_of(fit)
        assert -2 in support.no_variance and support.counts[-2] == 40
        section = pretrend_section(fit)
        assert section["joint_p_value"] is not None and "withheld_reason" not in section

    def test_an_always_treated_unit_does_not_shift_the_psu_status(self):
        # The fit drops cohort 1, whose rows come first in the design.
        data = make_panel({1: 1, 4: 40, 7: 2, 0: 60})
        rank = data["unit"] - 41
        data["stratum"] = np.where((rank >= 0) & (rank < 2), 1 + rank, 0)
        design = dd.SurveyDesign(weights="w", psu="unit", strata="stratum", lonely_psu="remove")
        for name in ("TwoStageDiD", "ImputationDiD"):
            fit = quiet(getattr(dd, name)(pretrends=True).fit, data, **KW, survey_design=design)
            support = support_of(fit)
            assert support.no_variance >= {-6, -5, -4}
            assert (support.counts[-4], support.counts[-3]) == (0, 40)

    def test_a_stacked_fit_without_a_psu_in_the_variance(self):
        for sampled in (0, 1):
            data = self.survey_panel("treated", sampled, 1 - sampled)
            data = data[data["g"] != 4]
            design = dd.SurveyDesign(**self.DESIGN)
            fit = quiet(
                dd.StackedDiD(kappa_pre=3, kappa_post=1).fit, data, **KW, survey_design=design
            )
            section = pretrend_section(fit)
            assert ("withheld_reason" in section) is (sampled == 0)
            assert ("periods_left_out" in section) is (sampled == 1)

    def test_cohorts_with_one_psu_and_with_none(self):
        # Event time -5: cohort 6 has one PSU in the variance, cohort 7 none.
        data = make_panel({4: 40, 6: 1, 7: 1, 0: 60})
        data["psu"], data["stratum"] = data["unit"], (data["g"] == 7).astype(int)
        design = dd.SurveyDesign(**self.DESIGN)
        fit = quiet(
            dd.CallawaySantAnna(base_period="universal").fit, data, **KW, survey_design=design
        )
        support = support_of(fit)
        assert support.no_variance >= {-6, -5, -4} and not support.lone & support.no_variance
        section = pretrend_section(fit)
        assert section["verdict"] == "inconclusive" and "periods_left_out" not in section

    @pytest.mark.parametrize("cohorts", [{5: 2, 0: 60}, {4: 40, 6: 1, 0: 60}, {5: 40, 0: 60}])
    def test_a_well_powered_benchmark_does_not_speak_for_few_units(self, cohorts):
        fit = _fit("CallawaySantAnna", make_panel(cohorts, seed=0))
        assert pretrend_section(fit)["verdict"] == "no_detected_violation"
        schema = quiet(DiagnosticReport(fit).to_dict)
        schema["pretrends_power"] = {**schema["pretrends_power"], "tier": "well_powered"}
        lifted = quiet(BusinessReport(fit).to_dict)
        lifted["pre_trends"] = {**lifted["pre_trends"], "power_tier": "well_powered"}
        from diff_diff.business_report import _render_summary
        from diff_diff.diagnostic_report import _render_overall_interpretation

        plain = cohorts == {5: 40, 0: 60}
        for text in (
            _render_summary(lifted),
            _render_overall_interpretation(schema, schema.get("context_labels", {})),
        ):
            assert ("consistent with parallel trends" in text) is plain
            assert ("do not reject parallel trends" in text) is not plain

    def test_a_section_with_no_period_left_can_be_replayed(self):
        fit = _fit("SunAbraham", make_panel({5: 1, 0: 60}))
        section = pretrend_section(fit)
        given = {"precomputed": {"parallel_trends": section}}
        replay = quiet(lambda: DiagnosticReport(fit, **given).to_dict())["parallel_trends"]
        for name in ("status", "verdict", "joint_p_value", "periods_left_out", "reason"):
            assert replay[name] == section[name]
        business = BusinessReport(fit, **given)
        lifted = quiet(business.to_dict)["pre_trends"]
        assert (lifted["verdict"], lifted["n_pre_periods"]) == ("inconclusive", 0)
        assert section["reason"] in quiet(business.summary)
        assert replay["n_pre_periods"] == 0
        section.pop("joint_p_value")
        bare = {"precomputed": {"parallel_trends": section}}
        replay = quiet(lambda: DiagnosticReport(fit, **bare).to_dict())["parallel_trends"]
        assert replay["status"] == "error"

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    def test_a_lead_that_unit_effects_absorb_stays_inconclusive(self, n_bootstrap):
        # Ten units reach event time -5, each with that one untreated row: no count at all.
        data = make_panel({4: 40, 6: 20, 0: 60})
        first = (data["unit"] - 40) < 10
        late = (data["g"] == 6) & (data["t"] < 6)
        data = data[~(late & (first != (data["t"] == 1)))]
        # Or the only row of wave 1 among the units: its period effect absorbs the lead.
        wave = make_panel({4: 40, 6: 20, 0: 60})
        wave = wave[(wave["t"] > 1) | (wave["unit"] == 45)]
        for panel in (data, wave):
            fit = self.fit("ImputationDiD", panel, n_bootstrap=n_bootstrap, seed=1)
            section = pretrend_section(fit)
            assert section["verdict"] == "inconclusive" and section["n_dropped_undefined"] == 1
            assert section["joint_p_value"] is None and "periods_left_out" not in section

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    def test_a_lead_that_a_covariate_absorbs_stays_inconclusive(self, n_bootstrap):
        data = make_panel({4: 40, 6: 1, 0: 60})
        data["z"] = ((data["g"] == 6) & (data["t"] == 1)).astype(float)
        estimator = dd.ImputationDiD(pretrends=True, n_bootstrap=n_bootstrap, seed=1)
        fit = quiet(estimator.fit, data, **KW, covariates=["z"])
        section = pretrend_section(fit)
        assert section["verdict"] == "inconclusive" and section["n_dropped_undefined"] == 1

    def test_one_conley_label_for_all_rows_changes_nothing(self):
        data = make_panel({5: 30, 0: 60})
        rng = np.random.default_rng(1).uniform(0, 50, size=(90, 2))
        data["lat"], data["lon"], data["one"] = *rng[data["unit"]].T, 1
        kwargs = dict(
            control_group="never_treated",
            vcov_type="conley",
            conley_coords=("lat", "lon"),
            conley_cutoff_km=100.0,
            conley_lag_cutoff=0,
        )
        plain, labelled = (
            pretrend_section(
                quiet(
                    quiet(dd.WooldridgeDiD(**kwargs, **extra).fit, data, **KW).aggregate,
                    "event_study",
                )
            )
            for extra in ({}, {"cluster": "one"})
        )
        assert plain["joint_p_value"] == pytest.approx(labelled["joint_p_value"], rel=1e-9)
        assert "periods_left_out" not in labelled

    def test_a_census_stratum_beside_one_sampled_psu(self):
        # Twelve of 13 late adopters are a census: one sampled unit shows no variance.
        data = make_panel({4: 40, 6: 13, 0: 60})
        census = (data["g"] == 6) & (data["unit"] != 40)
        data["stratum"], data["fpc"] = census.astype(int), np.where(census, 12, 10_000)
        design = dd.SurveyDesign(weights="w", strata="stratum", fpc="fpc", psu="unit")
        fit = quiet(dd.CallawaySantAnna().fit, data, **KW, survey_design=design)
        section = pretrend_section(fit)
        assert [row["period"] for row in section["periods_left_out"]] == [-4, -3]
        assert section["verdict"] != "inconclusive" and section["per_period"]

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    def test_a_two_stage_lead_that_the_effects_absorb_stays_inconclusive(self, n_bootstrap):
        # One late adopter in wave 1, which no comparison unit links to waves 2 to 7.
        data = make_panel({4: 40, 6: 20, 0: 60})
        never, ends = data["g"] == 0, data["t"].isin([1, 8])
        keep = np.where(never, ends == (data["unit"] < 80), (data["t"] > 1) | (data["unit"] == 45))
        estimator = dd.TwoStageDiD(pretrends=True, n_bootstrap=n_bootstrap, seed=1)
        fit = quiet(estimator.fit, data[keep], **KW)
        section = pretrend_section(fit)
        assert section["verdict"] == "inconclusive" and section["joint_p_value"] is None
        assert "periods_left_out" not in section

    def test_a_census_of_one_treated_unit_stays_inconclusive(self):
        # The design fixes the late adopter and its comparison units: no sampling variance.
        data = make_panel({4: 40, 6: 1, 0: 60})
        census = data["g"] != 4
        data["stratum"], data["fpc"] = census.astype(int), np.where(census, 61, 10_000)
        design = dd.SurveyDesign(weights="w", strata="stratum", fpc="fpc", psu="unit")
        estimator = dd.CallawaySantAnna(base_period="universal")
        section = pretrend_section(quiet(estimator.fit, data, **KW, survey_design=design))
        assert section["verdict"] == "inconclusive" and section["n_dropped_undefined"] == 2
        assert "periods_left_out" not in section

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    def test_one_sampled_comparison_psu_beside_a_leverage_failure(self, n_bootstrap):
        # Wave 4 has a census and one sampled comparison PSU; in wave 5 one comparison
        # row alone has the covariate, which withholds cell (6, 5) as well.
        data = make_panel({6: 40, 0: 60})
        never = data["g"] == 0
        data = data[~never | (data["t"] != 4) | (data["unit"] < 53)]
        census = (data["g"] == 0) & (data["unit"] < 52)
        data["stratum"], data["fpc"] = census.astype(int), np.where(census, 12, 10_000)
        data["z"] = ((data["t"] == 5) & (data["unit"] == 70)).astype(float)
        data["psu"], data["unit"] = data["unit"], np.arange(len(data))
        design = dd.SurveyDesign(weights="w", strata="stratum", fpc="fpc", psu="psu")
        estimator = dd.CallawaySantAnna(
            panel=False,
            estimation_method="reg",
            base_period="varying",
            n_bootstrap=n_bootstrap,
            seed=1,
        )
        fit = quiet(estimator.fit, data, **KW, covariates=["z"], survey_design=design)
        section = pretrend_section(fit)
        assert [row["period"] for row in section["periods_left_out"]] == [-2, -1]
        assert [row["period"] for row in section["per_period"]] == [-4, -3]
        assert section["verdict"] != "inconclusive"

    def test_one_comparison_unit_in_a_stacked_fit(self):
        estimator = dd.StackedDiD(kappa_pre=3, kappa_post=1)
        fit = quiet(estimator.fit, make_panel({5: 30, 0: 1}), **KW)
        section = pretrend_section(fit)
        assert [row["period"] for row in section["periods_left_out"]] == [-3, -2]
        assert section["verdict"] == "inconclusive" and section["n_pre_periods"] == 0
        given = {"precomputed": {"parallel_trends": section}}
        replay = quiet(lambda: DiagnosticReport(fit, **given).to_dict())["parallel_trends"]
        assert replay["verdict"] == "inconclusive"
        assert replay["periods_left_out"] == section["periods_left_out"]

    def test_the_jackknife_leaves_out_one_treated_unit(self):
        estimator = dd.CallawaySantAnna(vcov_type="jackknife")
        fit = quiet(estimator.fit, make_panel({4: 40, 6: 1, 0: 60}), **KW)
        section = pretrend_section(fit)
        assert section["verdict"] != "inconclusive"
        assert {row["n_smallest_group"] for row in section["periods_left_out"]} == {1}

    @pytest.mark.parametrize("panel", [True, False])
    def test_a_census_stratum_beside_one_sampled_comparison_psu(self, panel):
        # In wave 1, 12 comparison units of a census and one sampled unit.
        data = make_panel({4: 40, 6: 13, 0: 60})
        data = data[(data["g"] > 0) | (data["t"] > 1) | (data["unit"] < 66)]
        census = (data["g"] == 0) & (data["unit"] < 65)
        data["stratum"], data["fpc"] = census.astype(int), np.where(census, 12, 10_000)
        data["psu"] = data["unit"]
        if not panel:
            data["unit"] = np.arange(len(data))
        design = dd.SurveyDesign(weights="w", strata="stratum", fpc="fpc", psu="psu")
        estimator = dd.CallawaySantAnna(panel=panel, base_period="varying")
        section = pretrend_section(quiet(estimator.fit, data, **KW, survey_design=design))
        assert [row["period"] for row in section["periods_left_out"]] == [-4, -2]
        assert [row["period"] for row in section["per_period"]] == [-3, -1]
        assert section["verdict"] != "inconclusive"

    @pytest.mark.slow
    @pytest.mark.parametrize("cohorts", [{4: 20, 6: 1}, {4: 20, 6: 2}, {5: 5}])
    def test_few_violations_are_found_when_there_is_none(self, cohorts):
        # Nominal 5%; 400 panels. Before: 40% with 2 units and 15% with 5, and no
        # verdict at all with a cohort of one.
        found = 0
        for seed in range(400):
            fit = _fit("SunAbraham", make_panel({**cohorts, 0: 40}, seed=seed))
            verdict = pretrend_section(fit)["verdict"]
            assert verdict != "inconclusive"
            found += verdict == "clear_violation"
        assert found / 400 < 0.10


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
        section = pretrend_section(single)  # the report leaves that lead out
        assert section["periods_left_out"] == [{"period": -4, "n_smallest_group": 1}]
        assert section["verdict"] != "inconclusive"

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

    def test_committed_few_unit_rates_support_the_rule(self):
        path = Path(__file__).parents[1] / "benchmarks" / "data" / "pretrend_few_units.json"
        if not path.exists():
            pytest.skip("benchmark data not shipped with this checkout")
        payload = json.loads(path.read_text())
        assert payload["meta"]["few_units_rule"] == FEW_UNITS
        null = [
            c
            for c in payload["cells"]
            if not c["violation"]
            and c["design"] != "hc2_bm"
            and c["estimator"] != "TripleDifference"
        ]
        above = [sum(c[f"{k}_rate"] > 0.10 for c in null) for k in ("reported", "report")]
        assert above == [
            payload["checks"][k]["cells_with_rate_above_10_percent"] for k in ("reported", "report")
        ]
        assert np.mean([c["report_rate"] for c in null]) < 0.06
        assert np.mean([c["reported_rate"] for c in null]) > 0.10
        assert all(c["report_rate"] <= c["reported_rate"] + 0.03 for c in null)
