"""Tests for the staggered-DDD engine behind TripleDifference's staggered mode
(``fit(..., first_treat=, partition=)``; formerly the ``StaggeredTripleDifference``
class, removed at the 4.0 cut, PR 4a).

Since PR 6 of the 4.0 cut the staggered fit returns the unified
``TripleDifferenceResults`` (``design == "staggered"``); the event-study, cohort and
Eq. 4.14 surfaces are post-fit ``results.aggregate(...)`` calls, not fit-time fields.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    AggregationResult,
    EventStudyResults,
    SurveyDesign,
    TripleDifference,
    TripleDifferenceResults,
    generate_staggered_ddd_data,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def simple_data():
    """Staggered DDD data with known treatment effect, no covariates."""
    return generate_staggered_ddd_data(n_units=300, treatment_effect=3.0, seed=42)


@pytest.fixture(scope="module")
def data_with_covariates():
    """Staggered DDD data with covariates."""
    return generate_staggered_ddd_data(
        n_units=300, treatment_effect=3.0, add_covariates=True, seed=123
    )


@pytest.fixture(scope="module")
def null_effect_data():
    """Staggered DDD data with zero treatment effect."""
    return generate_staggered_ddd_data(n_units=300, treatment_effect=0.0, seed=99)


@pytest.fixture(scope="module")
def dynamic_data():
    """Staggered DDD data with dynamic treatment effects."""
    return generate_staggered_ddd_data(
        n_units=300,
        treatment_effect=3.0,
        dynamic_effects=True,
        effect_growth=0.2,
        seed=55,
    )


# ---------------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------------


class TestStaggeredTripleDiffInit:
    def test_default_params(self):
        est = TripleDifference()
        params = est.get_params()
        assert params["estimation_method"] == "dr"
        assert params["alpha"] == 0.05
        assert params["anticipation"] == 0
        assert params["base_period"] == "varying"
        assert params["n_bootstrap"] == 0
        assert params["pscore_trim"] == 0.01

    def test_set_params(self):
        est = TripleDifference()
        est.set_params(estimation_method="ipw", alpha=0.10)
        assert est.estimation_method == "ipw"
        assert est.alpha == 0.10

    def test_set_params_updates_bootstrap_weights(self):
        est = TripleDifference()
        est.set_params(bootstrap_weights="mammen")
        assert est.bootstrap_weights == "mammen"

    def test_invalid_estimation_method(self):
        with pytest.raises(ValueError, match="estimation_method"):
            TripleDifference(estimation_method="ols")

    def test_invalid_pscore_trim(self):
        with pytest.raises(ValueError, match="pscore_trim"):
            TripleDifference(pscore_trim=0.6)

    def test_invalid_base_period(self):
        with pytest.raises(ValueError, match="base_period"):
            TripleDifference(base_period="fixed")

    def test_set_params_unknown(self):
        est = TripleDifference()
        with pytest.raises(ValueError, match="Unknown parameter"):
            est.set_params(nonexistent_param=42)


# ---------------------------------------------------------------------------
# Basic fit tests
# ---------------------------------------------------------------------------


class TestStaggeredTripleDiffBasic:
    def test_fit_returns_results(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert isinstance(res, TripleDifferenceResults)
        assert res.design == "staggered"
        assert est.is_fitted_

    def test_results_structure(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert isinstance(res.att, float)
        assert isinstance(res.se, float)
        assert res.se > 0
        assert isinstance(res.conf_int, tuple)
        assert len(res.conf_int) == 2
        assert res.conf_int[0] < res.att < res.conf_int[1]
        assert res.t_stat == pytest.approx(res.att / res.se)
        # The 3.x fit-time surfaces are not stored on 4.0 fits (post-fit aggregate()).
        assert res.event_study_effects is None
        assert res.group_effects is None
        assert res.cband_crit_value is None
        assert len(res.groups) > 0
        assert len(res.time_periods) > 0
        assert res.n_obs > 0
        assert res.n_treated_units > 0
        assert res.n_control_units > 0
        assert res.n_eligible > 0
        assert res.n_ineligible > 0

    def test_group_time_effects_populated(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert len(res.group_time_effects) > 0
        for (g, t), eff in res.group_time_effects.items():
            assert "effect" in eff
            assert "se" in eff
            assert "t_stat" in eff
            assert "p_value" in eff
            assert "conf_int" in eff
            assert "n_treated" in eff
            assert "n_control" in eff

    def test_summary_runs(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        summary = res.summary()
        assert "Staggered Triple Difference" in summary
        assert "ATT" in summary
        # 4.0: no fit-time event-study / cohort / Eq. 4.14 blocks; a pointer line instead.
        assert "results.aggregate('event_study')" in summary
        assert "results.aggregate('group')" in summary
        assert "Eq. 4.14" not in summary

    def test_event_time_overall_aggregate_surface(self, simple_data):
        """The paper's Eq. 4.14 overall (the 3.x fit-time ``overall_att_es`` field) is
        a post-fit surface: ``aggregate("simple", weights="event_time")`` returns a
        one-row AggregationResult that is the unweighted mean of the post-treatment
        event-study effects. The fit-time fields are gone from the attribute, summary()
        and to_dict() surfaces."""
        res = TripleDifference().fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        o = res.aggregate("simple", weights="event_time")
        assert isinstance(o, AggregationResult)
        assert len(o.att) == 1
        assert np.isfinite(o.att[0]) and np.isfinite(o.se[0]) and o.se[0] > 0
        assert o.t_stat[0] == pytest.approx(o.att[0] / o.se[0])
        assert 0.0 <= o.p_value[0] <= 1.0
        assert o.conf_int_lower[0] < o.att[0] < o.conf_int_upper[0]
        # Eq. 4.14: the unweighted mean of the finite post-treatment ES(e) effects.
        es = res.aggregate("event_study")
        post = es.att[(es.event_time >= 0) & ~es.is_reference & np.isfinite(es.att)]
        assert len(post) > 0
        assert o.att[0] == pytest.approx(post.mean(), abs=1e-10)
        # The Eq. 4.14 overall differs from the stored cohort-size-weighted headline.
        assert o.att[0] != res.att
        # The 3.x fit-time fields and their summary()/to_dict() entries are gone.
        for f in (
            "overall_att_es",
            "overall_se_es",
            "overall_t_stat_es",
            "overall_p_value_es",
            "overall_conf_int_es",
        ):
            assert not hasattr(res, f)
        assert not any(k.startswith("overall_") for k in res.to_dict())
        assert "Eq. 4.14" not in res.summary()

    def test_event_time_overall_unperturbed_by_other_aggregations(self, simple_data):
        """The Eq. 4.14 overall is deterministic and independent of which other
        post-fit aggregations ran on the same result (the 4.0 form of the 3.x
        guard that aggregate='all' matched aggregate='event_study' bit-for-bit).

        aggregate('event_study') / aggregate('group') memoize into a scratch copy of
        the kit and must neither drop nor perturb the event-study-average overall.
        """
        res = TripleDifference().fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        o_first = res.aggregate("simple", weights="event_time")
        # Run the other recompute surfaces in between (the former aggregate='all').
        res.aggregate("group")
        res.aggregate("event_study")
        o_again = res.aggregate("simple", weights="event_time")
        assert np.isfinite(o_first.att[0]) and np.isfinite(o_first.se[0])
        # Identical point estimate AND inference: same data, same analytical
        # influence-function SE (no bootstrap), so bit-for-bit close.
        assert o_again.att[0] == pytest.approx(o_first.att[0], abs=1e-10)
        assert o_again.se[0] == pytest.approx(o_first.se[0], abs=1e-10)
        assert o_again.t_stat[0] == pytest.approx(o_first.t_stat[0], abs=1e-10)
        assert o_again.p_value[0] == pytest.approx(o_first.p_value[0], abs=1e-10)
        assert o_again.conf_int_lower[0] == pytest.approx(o_first.conf_int_lower[0], abs=1e-10)
        assert o_again.conf_int_upper[0] == pytest.approx(o_first.conf_int_upper[0], abs=1e-10)
        # The stored headline is a relay, untouched by the recomputes.
        assert res.aggregate("simple").att[0] == res.att
        assert res.aggregate("simple").se[0] == res.se

    def test_to_dataframe_group_time(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        df = res.to_dataframe("group_time")
        assert "group" in df.columns
        assert "effect" in df.columns
        assert len(df) == len(res.group_time_effects)

    def test_repr(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        r = repr(res)
        assert "TripleDifferenceResults" in r
        assert "design='staggered'" in r

    def test_significance_properties(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert isinstance(res.is_significant, bool)
        assert isinstance(res.significance_stars, str)


# ---------------------------------------------------------------------------
# Recovery tests (known DGP)
# ---------------------------------------------------------------------------


class TestStaggeredTripleDiffRecovery:
    def test_att_recovery(self, simple_data):
        """ATT should be within 2 SE of true effect."""
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert abs(res.att - 3.0) < 2 * res.se

    def test_null_effect(self, null_effect_data):
        """ATT should not be significant when true effect is 0."""
        est = TripleDifference()
        res = est.fit(
            null_effect_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert abs(res.att) < 2 * res.se

    def test_att_with_covariates(self, data_with_covariates):
        """ATT recovery with covariates."""
        est = TripleDifference(estimation_method="dr")
        res = est.fit(
            data_with_covariates,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            covariates=["x1", "x2"],
        )
        assert abs(res.att - 3.0) < 2 * res.se


# ---------------------------------------------------------------------------
# Estimation method tests
# ---------------------------------------------------------------------------


class TestStaggeredTripleDiffMethods:
    @pytest.mark.parametrize("method", ["dr", "ipw", "reg"])
    def test_method_produces_finite_results(self, simple_data, method):
        est = TripleDifference(estimation_method=method)
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        assert res.se > 0


# ---------------------------------------------------------------------------
# Event study tests
# ---------------------------------------------------------------------------


class TestStaggeredTripleDiffEventStudy:
    def test_event_study_aggregation(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        # Not stored at fit time; produced post-fit by aggregate().
        assert res.event_study_effects is None
        es = res.aggregate("event_study")
        assert isinstance(es, EventStudyResults)
        n_horizons = len(es.event_time)
        assert n_horizons > 0
        for arr in (es.att, es.se, es.t_stat, es.p_value, es.conf_int_lower, es.conf_int_upper):
            assert len(arr) == n_horizons
        estimated = ~es.is_reference
        assert np.all(np.isfinite(es.att[estimated]))
        assert np.all(es.se[estimated] > 0)
        assert es.cband_crit_value is None  # analytical fit: no simultaneous band

    def test_pretreatment_near_zero(self, simple_data):
        """Pre-treatment event study effects should be near zero."""
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        es = res.aggregate("event_study")
        pre = (es.event_time < 0) & ~es.is_reference
        assert pre.any()
        for e, att, se in zip(es.event_time[pre], es.att[pre], es.se[pre]):
            # Pre-treatment effects within 3 SE of zero
            assert abs(att) < 3 * se, f"Pre-treatment effect at e={e} is {att:.3f} (SE={se:.3f})"

    def test_posttreatment_positive(self, simple_data):
        """Post-treatment event study effects should be positive."""
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        es = res.aggregate("event_study")
        post = (es.event_time >= 0) & ~es.is_reference
        assert post.any()
        assert np.all(es.att[post] > 0)

    def test_event_study_dataframe(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        es = res.aggregate("event_study")
        df = es.to_dataframe()
        for col in ("event_time", "att", "se", "conf_int_lower", "conf_int_upper", "is_reference"):
            assert col in df.columns
        assert len(df) == len(es.event_time)
        np.testing.assert_allclose(df["att"].to_numpy(), es.att, rtol=0, atol=0)
        # 4.0 (M-093 8b): the results-level frame relays the container.
        pd.testing.assert_frame_equal(res.to_dataframe("event_study"), df)

    def test_event_study_and_group_both_available(self, simple_data):
        # The former aggregate='all' fit: both surfaces come from the same result.
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        es = res.aggregate("event_study")
        g = res.aggregate("group")
        assert len(es.event_time) > 0
        assert len(g.att) == len(res.groups)
        # Neither recompute populates the (None) fit-time carrier fields.
        assert res.event_study_effects is None
        assert res.group_effects is None

    def test_aggregate_group(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert res.group_effects is None  # not stored at fit time
        g = res.aggregate("group")
        assert isinstance(g, AggregationResult)
        assert len(g.att) > 0
        assert set(g.label) == set(res.groups)
        assert np.all(np.isfinite(g.att))
        assert np.all(g.se > 0)
        assert np.all(g.conf_int_lower < g.att) and np.all(g.att < g.conf_int_upper)
        df = g.to_dataframe()
        assert "label" in df.columns and "att" in df.columns
        assert len(df) == len(res.groups)
        with pytest.raises(ValueError, match="not stored on 4.0 fits"):
            res.to_dataframe("group")


# ---------------------------------------------------------------------------
# GMM combination tests
# ---------------------------------------------------------------------------


class TestStaggeredTripleDiffGMM:
    def test_gmm_weights_sum_to_one(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        for (g, t), weights in res.gmm_weights.items():
            w_sum = sum(weights.values())
            assert abs(w_sum - 1.0) < 1e-10, f"GMM weights for (g={g}, t={t}) sum to {w_sum}"

    def test_comparison_group_counts(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        for (g, t), k in res.comparison_group_counts.items():
            assert k >= 1

    def test_single_comparison_group_weight_is_one(self):
        """With only one valid comparison group, GMM weight should be 1."""
        data = generate_staggered_ddd_data(
            n_units=100,
            cohort_periods=[3],
            never_enabled_frac=0.3,
            seed=77,
        )
        est = TripleDifference()
        res = est.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        for (g, t), weights in res.gmm_weights.items():
            if len(weights) == 1:
                w = list(weights.values())[0]
                assert abs(w - 1.0) < 1e-10


def _cohort_panel(cohorts, seed=0, periods=9, units_per_psu=1):
    """``cohorts``: first treated period (0: never) -> units with (eligible, ineligible)."""
    rng = np.random.default_rng(seed)
    sizes = [(g, q, n) for g, pair in cohorts.items() for q, n in zip((1, 0), pair)]
    unit_g = np.concatenate([np.repeat(g, n) for g, _, n in sizes])
    unit_q = np.concatenate([np.repeat(q, n) for _, q, n in sizes])
    place = np.concatenate([np.arange(n) for _, _, n in sizes])
    unit = np.repeat(np.arange(len(unit_g)), periods)
    time = np.tile(np.arange(1, periods + 1), len(unit_g))
    g, q = unit_g[unit], unit_q[unit]
    y = rng.normal(size=len(unit_g))[unit] + 0.1 * time + rng.normal(size=len(unit))
    y = y + 1.0 * ((g > 0) & (time >= g) & (q == 1))
    data = pd.DataFrame({"unit": unit, "time": time, "y": y, "cohort": g, "eligible": q})
    data["psu"] = 1000 * g + place[unit] // units_per_psu
    for name in ("x1", "x2"):
        data[name] = rng.normal(size=len(unit_g))[unit]
    return data.assign(w=1.0)


def _fit_cohorts(data, covariates=None, survey_design=None, match="cohorts have", **kwargs):
    """The fit and its warnings that contain ``match`` (default: small comparison cohorts)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = TripleDifference(**kwargs).fit(
            data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            partition="eligible",
            covariates=covariates,
            survey_design=survey_design,
        )
    return res, [str(w.message) for w in caught if match in str(w.message)]


def _by_hand(data, g, t, comparisons):
    """Estimates against each cohort, the variance they share, and the variance of each.

    Means and sums of squares of the outcome change, without influence functions.
    """
    wide = data.pivot(index="unit", columns="time", values="y")
    change = (wide[t] - wide[g - 1]).groupby(
        [data.groupby("unit")["cohort"].first(), data.groupby("unit")["eligible"].first()]
    )
    mean, count = change.mean(), change.count()
    var = change.apply(lambda c: np.sum((c - c.mean()) ** 2)) / count**2
    own = mean[g, 1] - mean[g, 0]
    atts = np.array([own - (mean[c, 1] - mean[c, 0]) for c in comparisons])
    sizes = np.array([count[c, 1] * count[c, 0] / (count[c, 1] + count[c, 0]) for c in comparisons])
    each = np.array([var[c, 1] + var[c, 0] for c in comparisons])
    return atts, var[g, 1] + var[g, 0], each, sizes


class TestSmallComparisonCohorts:
    """Cohorts below 5 units in an eligibility group do not enter the GMM weights (#1503)."""

    def test_one_unit_cohort_is_left_out(self):
        """The other cohorts get the inverse of their own variance, and the SE follows."""
        data = _cohort_panel({5: (12, 15), 7: (9, 14), 0: (20, 11), 9: (1, 1)})
        res, messages = _fit_cohorts(data)
        atts, shared, each, _ = _by_hand(data, 5, 6, [0, 7])
        weights = (1 / each) / np.sum(1 / each)
        got = res.gmm_weights[(5, 6)]
        np.testing.assert_allclose([got[0], got[7]], weights, rtol=1e-9)
        assert got[9] == 0.0 and res.comparison_group_counts[(5, 6)] == 2
        cell = res.group_time_effects[(5, 6)]
        n = data["unit"].nunique()
        assert cell["effect"] == pytest.approx(weights @ atts, rel=1e-9)
        assert cell["se"] == pytest.approx(
            np.sqrt((shared + 1 / np.sum(1 / each)) * n / (n - 1)), rel=1e-9
        )
        assert cell["n_control"] == 15 + 9 + 14 + 20 + 11
        assert len(messages) == 1 and "9 (1)." in messages[0]
        assert "fewer than 5 units" in messages[0] and "Left out" in messages[0]
        assert "every comparison cohort" not in messages[0]

    def test_fifty_states(self):
        sizes = {6: 1, 7: 13, 8: 4, 9: 2, 10: 1, 0: 29}
        data = _cohort_panel({g: (n, n) for g, n in sizes.items()}, periods=11)
        res, messages = _fit_cohorts(data)
        assert res.gmm_weights[(7, 8)] == {0: 1.0, 9: 0.0, 10: 0.0}
        (att,), shared, (each,), _ = _by_hand(data, 7, 8, [0])
        cell = res.group_time_effects[(7, 8)]
        assert cell["effect"] == pytest.approx(att, rel=1e-9)
        assert cell["se"] == pytest.approx(np.sqrt(shared + each), rel=1e-9)
        assert res.gmm_weights[(6, 6)].keys() == {0, 7, 8, 9, 10}
        assert [c for c, w in res.gmm_weights[(6, 6)].items() if w] == [0, 7]
        assert len(messages) == 1 and "6 (1), 8 (4), 9 (2), 10 (1)." in messages[0]

    def test_all_small_weights_by_size(self):
        data = _cohort_panel({5: (8, 4), 7: (4, 2), 9: (1, 6), 0: (3, 30)})
        res, messages = _fit_cohorts(data)
        atts, shared, each, sizes = _by_hand(data, 5, 6, [0, 7, 9])
        np.testing.assert_allclose(sizes, [90 / 33, 8 / 6, 6 / 7])
        weights = sizes / sizes.sum()
        got = res.gmm_weights[(5, 6)]
        np.testing.assert_allclose([got[0], got[7], got[9]], weights, rtol=1e-12)
        cell = res.group_time_effects[(5, 6)]
        assert cell["effect"] == pytest.approx(weights @ atts, rel=1e-9)
        assert cell["se"] == pytest.approx(np.sqrt(shared + weights**2 @ each), rel=1e-9)
        assert len(messages) == 1 and "never-treated (3), 5 (4), 7 (2), 9 (1)." in messages[0]
        assert "every comparison cohort is that small" in messages[0]
        assert "Left out" not in messages[0]

    @pytest.mark.parametrize("covariates, minimum", [(None, 5), (["x1"], 6), (["x1", "x2"], 7)])
    @pytest.mark.parametrize("group", [0, 1])
    def test_minimum_size(self, covariates, minimum, group):
        for n, kept in ((minimum - 1, False), (minimum, True)):
            pair = (n, 15) if group else (15, n)
            data = _cohort_panel({5: (20, 20), 7: pair, 0: (25, 25)})
            res, messages = _fit_cohorts(data, covariates, estimation_method="reg")
            assert (res.gmm_weights[(5, 5)][7] != 0.0) is kept
            assert len(messages) == (0 if kept else 1)
            if not kept:
                assert f"fewer than {minimum} units" in messages[0]

    def test_psus_count_instead_of_units(self):
        """Cohort 7 has 20 units per eligibility group, on 4 or on 5 PSUs."""
        for units_per_psu, kept in ((5, False), (4, True)):
            data = _cohort_panel({5: (20, 20), 7: (20, 20), 0: (25, 25)})
            place = data["psu"] - 1000 * data["cohort"]
            crowded = data["cohort"] == 7
            data.loc[crowded, "psu"] = 7000 + place[crowded] // units_per_psu
            res, messages = _fit_cohorts(data, survey_design=SurveyDesign(weights="w", psu="psu"))
            assert (res.gmm_weights[(5, 5)][7] != 0.0) is kept
            assert len(messages) == (0 if kept else 1)
            if not kept:
                assert "fewer than 5 PSUs" in messages[0] and "7 (4)." in messages[0]
            assert not _fit_cohorts(data, survey_design=SurveyDesign(weights="w"))[1]

    @pytest.mark.parametrize("psu", [None, "psu"])
    def test_units_without_weight_do_not_count(self, psu):
        data = _cohort_panel({5: (20, 20), 7: (6, 6), 0: (25, 25)})
        design = SurveyDesign(weights="w", psu=psu)
        assert _fit_cohorts(data, survey_design=design)[0].gmm_weights[(5, 5)][7] != 0.0
        dropped = data.loc[(data["cohort"] == 7) & (data["eligible"] == 1), "unit"].unique()[:2]
        data.loc[data["unit"].isin(dropped), "w"] = 0.0
        res, messages = _fit_cohorts(data, survey_design=design)
        assert res.gmm_weights[(5, 5)][7] == 0.0 and "7 (4)." in messages[0]

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    def test_aggregates_inherit_the_weights(self, n_bootstrap):
        """Without cohort 7 the cells rest on the never-treated cohort alone, except those
        of cohort 7 before period 5, which also use cohort 5."""
        data = _cohort_panel({5: (12, 15), 7: (4, 30), 0: (20, 11)})
        kwargs = {"n_bootstrap": n_bootstrap, "seed": 1}
        res, messages = _fit_cohorts(data, **kwargs)
        never, silent = _fit_cohorts(data, control_group="never_treated", **kwargs)
        assert len(messages) == 1 and not silent
        np.testing.assert_allclose([res.att, res.se], [never.att, never.se], rtol=1e-12)
        for level in ("event_study", "group"):
            got, expected = (r.aggregate(level).to_dataframe() for r in (res, never))
            if level == "event_study":
                got, expected = (f[f["event_time"] >= -2] for f in (got, expected))
            assert len(got) > 1
            pd.testing.assert_frame_equal(got, expected)

    def test_failed_comparison_does_not_displace_a_small_cohort(self):
        """The never-treated units do not cover x1, so cohort 7 is the only comparison."""
        data = _cohort_panel({5: (20, 20), 7: (4, 4), 0: (25, 25)})
        data["x1"] = np.where(data["cohort"] == 0, 0.0, data["unit"] % 2)
        res, messages = _fit_cohorts(data, ["x1"], estimation_method="reg")
        assert res.gmm_weights[(5, 5)] == {7: 1.0}
        assert not messages

    def test_small_cohorts_step_in_when_all_large_ones_fail(self):
        data = _cohort_panel({5: (20, 20), 7: (4, 2), 9: (3, 3), 0: (25, 25)})
        data["x1"] = np.where(data["cohort"] == 0, 0.0, data["unit"] % 2)
        res, messages = _fit_cohorts(data, ["x1"], estimation_method="reg")
        weights = np.array([8 / 6, 9 / 6])
        got = res.gmm_weights[(5, 5)]
        assert got.keys() == {7, 9}
        np.testing.assert_allclose([got[7], got[9]], weights / weights.sum(), rtol=1e-12)
        assert len(messages) == 1 and "every comparison cohort is that small" in messages[0]

    @pytest.mark.parametrize("method", ["dr", "ipw"])
    def test_left_out_cohort_cannot_stop_the_fit(self, method):
        """Four never-treated units per group are too few for the strict EPV check."""
        data = _cohort_panel({3: (20, 20), 6: (20, 20), 7: (20, 20), 0: (4, 4)})
        data = data[data["time"] < 7]
        kwargs = {"estimation_method": method, "rank_deficient_action": "error"}
        # Cells that have only the never-treated comparison still need it
        with pytest.raises(ValueError, match="Low Events Per Variable"):
            _fit_cohorts(data, ["x1"], **kwargs)
        data = data[data["time"] < 6]
        res, messages = _fit_cohorts(data, ["x1"], **kwargs)
        without, silent = _fit_cohorts(data[data["cohort"] > 0], ["x1"], **kwargs)
        assert len(messages) == 1 and "never-treated (4)." in messages[0] and not silent
        assert "otherwise these cells extrapolate" in messages[0]
        assert res.gmm_weights[(3, 3)][0] == 0.0
        np.testing.assert_allclose([res.att, res.se], [without.att, without.se], rtol=1e-12)

    def test_rounding_screen_covers_a_cohort_with_weight_zero(self):
        """Cohort 0 has no noise, so cohort 7 gets 0 or 1e-16, depending on the unit order
        and the platform. The result must not depend on which."""
        data = _cohort_panel({5: (20, 20), 7: (20, 20), 0: (20, 20)}, periods=6)
        is_7 = data["cohort"] == 7
        # Cohort 7 has no cells of its own: x1 is not covered by its ineligible units
        data["x1"] = 1.0 * (is_7 & (data["eligible"] == 1) & (data["unit"] % 4 == 0))
        data.loc[is_7, "y"] = 2.0**42 + np.round(data["y"] * 64) / 64
        data.loc[data["cohort"] == 0, "y"] = 0.5 * data["time"]
        units, weights = data["unit"].unique(), set()
        for seed in range(12):
            labels = dict(zip(units, np.random.default_rng(seed).permutation(len(units))))
            relabeled = data.assign(unit=data["unit"].map(labels))
            res, _ = _fit_cohorts(relabeled, ["x1"], estimation_method="reg")
            weights.update(cell[7] for cell in res.gmm_weights.values() if 7 in cell)
            assert np.isnan(res.se) and np.isnan(res.group_time_effects[(5, 6)]["se"])
        assert weights and max(map(abs, weights)) < 1e-9

    def test_epv_of_a_left_out_cohort_is_not_reported(self):
        data = _cohort_panel({5: (20, 20), 7: (4, 4), 0: (25, 25)})
        res, _ = _fit_cohorts(data, ["x1"])
        assert res.epv_diagnostics[(5, 5)]["epv"] == 20

    def test_single_small_comparison_keeps_its_warning(self):
        """Nothing to choose: same weight and same warning per cell as before."""
        data = _cohort_panel({5: (20, 20), 0: (25, 3)})
        res, messages = _fit_cohorts(data, match="Small cell size")
        assert res.gmm_weights[(5, 5)] == {0: 1.0} and not _fit_cohorts(data)[1]
        assert len(messages) == len(res.group_time_effects)

    @pytest.mark.parametrize("psu", [None, "psu"])
    @pytest.mark.parametrize("control_group", ["not_yet_treated", "never_treated"])
    def test_zero_weight_units_do_not_hide_a_small_single_comparison(self, psu, control_group):
        """One of 8 eligible never-treated units is left in the subpopulation."""
        data = _cohort_panel({5: (20, 20), 0: (8, 8)})
        never = (data["cohort"] == 0) & (data["eligible"] == 1)
        keep = ~never | (data["unit"] == data.loc[never, "unit"].min())
        data["psu"] = data["psu"] * 2 + data["eligible"]
        design, data = SurveyDesign(weights="w", psu=psu).subpopulation(data, keep)
        kwargs = {"survey_design": design, "control_group": control_group}
        res, messages = _fit_cohorts(data, match="Small cell size", **kwargs)
        assert res.gmm_weights[(5, 5)] == {0: 1.0}
        assert len(messages) == len(res.group_time_effects)

    @pytest.mark.slow
    def test_coverage_in_the_fifty_state_design(self):
        """Before, the intervals of ATT(7, 8) covered the effect in about 40% of panels."""
        sizes = {6: 1, 7: 13, 8: 4, 9: 2, 10: 1, 0: 29}
        pairs = {g: (n, n) for g, n in sizes.items()}
        covered = []
        for seed in range(200):
            res, _ = _fit_cohorts(_cohort_panel(pairs, seed=seed, periods=11))
            low, high = res.group_time_effects[(7, 8)]["conf_int"]
            covered.append((low <= 1 <= high, res.conf_int[0] <= 1 <= res.conf_int[1]))
        cell, overall = np.mean(covered, axis=0)
        assert 0.86 < cell < 0.99 and 0.86 < overall < 0.99


# ---------------------------------------------------------------------------
# Bootstrap tests
# ---------------------------------------------------------------------------


class TestStaggeredTripleDiffBootstrap:
    def test_bootstrap_runs(self, simple_data, ci_params):
        n_boot = ci_params.bootstrap(199)
        est = TripleDifference(n_bootstrap=n_boot, seed=42)
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert res.bootstrap_results is not None
        assert res.bootstrap_results.n_bootstrap == n_boot
        assert res.inference_method == "bootstrap"
        assert res.n_bootstrap == n_boot
        assert res.to_dict()["n_bootstrap"] == n_boot

    def test_bootstrap_with_event_study(self, simple_data, ci_params):
        n_boot = ci_params.bootstrap(199)
        est = TripleDifference(n_bootstrap=n_boot, seed=42)
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert res.bootstrap_results is not None
        assert res.cband_crit_value is None  # no fit-time event-study surface
        # aggregate('event_study') replays the fit-time multiplier bootstrap.
        es = res.aggregate("event_study")
        assert es.cband_crit_value is not None
        assert es.cband_crit_value > 0
        assert es.cband_lower is not None and es.cband_upper is not None
        estimated = ~es.is_reference
        assert np.all(np.isfinite(es.cband_lower[estimated]))
        assert np.all(es.cband_lower[estimated] <= es.cband_upper[estimated])
        # The replay is deterministic from the retained RNG state.
        es_again = res.aggregate("event_study")
        assert es_again.cband_crit_value == es.cband_crit_value
        np.testing.assert_allclose(es_again.se, es.se, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestStaggeredTripleDiffEdgeCases:
    def test_nonbinary_eligibility_raises(self, simple_data):
        bad_data = simple_data.copy()
        bad_data.loc[0, "eligibility"] = 2
        est = TripleDifference()
        with pytest.raises(ValueError, match="binary"):
            est.fit(
                bad_data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
            )

    def test_varying_eligibility_raises(self):
        data = generate_staggered_ddd_data(n_units=50, seed=1)
        # Make eligibility vary within a unit
        data.loc[data["unit"] == 0, "eligibility"] = [0, 1, 0, 1, 0, 1, 0, 1]
        est = TripleDifference()
        with pytest.raises(ValueError, match="time-invariant"):
            est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
            )

    def test_missing_column_raises(self, simple_data):
        est = TripleDifference()
        with pytest.raises(ValueError, match="Missing columns"):
            est.fit(
                simple_data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="nonexistent",
                partition="eligibility",
            )

    def test_inf_first_treat_works(self):
        """Never-enabled units encoded as inf should be recoded to 0, and the
        recoding must surface a UserWarning with the affected row count
        (axis-E silent coercion, mirroring the StaggeredDiD behavior)."""
        data = generate_staggered_ddd_data(n_units=100, seed=33)
        data["first_treat"] = data["first_treat"].astype(float)
        inf_mask = data["first_treat"] == 0
        n_inf_rows = int(inf_mask.sum())
        data.loc[inf_mask, "first_treat"] = np.inf
        est = TripleDifference()

        with pytest.warns(
            UserWarning,
            match=rf"{n_inf_rows} row\(s\) have first_treat=inf; recoding to 0",
        ):
            res = est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
            )
        assert np.isfinite(res.att)

    def test_survey_design_invalid_type_raises(self, simple_data):
        est = TripleDifference()
        with pytest.raises(TypeError, match="SurveyDesign"):
            est.fit(
                simple_data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                survey_design="something",
            )

    def test_invalid_aggregate_raises(self, simple_data):
        est = TripleDifference()
        # 4.0: fit() no longer takes aggregate= (or balance_e=) at all.
        with pytest.raises(TypeError, match="aggregate"):
            est.fit(
                simple_data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                aggregate="invalid",
            )
        with pytest.raises(TypeError, match="balance_e"):
            est.fit(
                simple_data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                balance_e=1,
            )
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        with pytest.raises(ValueError, match="Unsupported aggregation type"):
            res.aggregate("invalid")

    def test_base_period_universal(self, simple_data):
        est = TripleDifference(base_period="universal")
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        assert np.isfinite(res.att)
        assert abs(res.att - 3.0) < 2 * res.se

    def test_to_dict(self, simple_data):
        est = TripleDifference()
        res = est.fit(
            simple_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        d = res.to_dict()
        for key in (
            "att",
            "se",
            "t_stat",
            "p_value",
            "conf_int_lower",
            "conf_int_upper",
            "n_obs",
            "estimation_method",
            "design",
            "n_groups",
            "n_periods",
            "groups",
            "time_periods",
        ):
            assert key in d
        assert d["att"] == res.att
        assert d["se"] == res.se
        assert d["design"] == "staggered"
        assert d["n_groups"] == len(res.groups)
        # Canonical names only: no 3.x overall_* keys, no fit-time surface keys.
        assert not any(k.startswith("overall_") for k in d)
        assert "event_study_effects" not in d
        assert "group_effects" not in d
        assert "n_bootstrap" not in d  # analytical fit


# ---------------------------------------------------------------------------
# Regression tests for specific bug fixes
# ---------------------------------------------------------------------------


class TestStaggeredTripleDiffRegressions:
    def test_cohort_without_base_period_warns(self):
        """A cohort with no observed period before g - anticipation is left out, by name."""
        # Cohort g=2 with anticipation=1 needs a period before 1; the panel starts at 1.
        data = generate_staggered_ddd_data(
            n_units=100,
            n_periods=4,
            cohort_periods=[2, 4],
            seed=77,
        )
        est = TripleDifference(anticipation=1)
        import warnings as _w

        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            res = est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
            )
        left_out = [str(w.message) for w in caught if "has no base period" in str(w.message)]
        assert len(left_out) == 1
        assert "cohort g=2" in left_out[0] and "left out of the ATT" in left_out[0]
        assert res.groups == [4]
        assert np.isfinite(res.att)

    def test_empty_subgroup_warns(self):
        """Data where one (S,Q) cell is empty should warn, not crash."""
        data = generate_staggered_ddd_data(
            n_units=100,
            cohort_periods=[4, 6],
            seed=88,
        )
        # Remove all ineligible units from cohort 6 to make (S=6,Q=0) empty
        mask = ~((data["first_treat"] == 6) & (data["eligibility"] == 0))
        data = data[mask].reset_index(drop=True)
        est = TripleDifference()
        import warnings as _w

        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            res = est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
            )
        subgroup_warnings = [w for w in caught if "Empty subgroup" in str(w.message)]
        assert len(subgroup_warnings) > 0, "Expected warning about empty subgroup"
        assert np.isfinite(res.att)

    def test_collinear_covariates_cached_ps_finite(self):
        """Collinear covariates with PS cache reuse should produce finite results."""
        data = generate_staggered_ddd_data(
            n_units=200,
            treatment_effect=3.0,
            add_covariates=True,
            seed=55,
        )
        # Add a perfectly collinear covariate (x3 = 2*x1)
        data["x3"] = 2.0 * data["x1"]
        est = TripleDifference(
            estimation_method="dr",
            rank_deficient_action="warn",
        )
        import warnings as _w

        with _w.catch_warnings(record=True):
            _w.simplefilter("always")
            res = est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                covariates=["x1", "x2", "x3"],
            )
        # All group-time effects should be finite despite collinearity
        for (g, t), eff in res.group_time_effects.items():
            assert np.isfinite(eff["effect"]), f"Non-finite ATT at (g={g},t={t})"
            assert np.isfinite(eff["se"]), f"Non-finite SE at (g={g},t={t})"


# ---------------------------------------------------------------------------
# A first-stage fit that drops a covariate direction gives one fit-level warning
# for the outcome regressions and one for the propensity scores.
# ---------------------------------------------------------------------------


class TestStaggeredTripleDiffRankDeficientFirstStage:
    def test_collinear_covariates_emit_outcome_fit_warning(self):
        """Perfectly collinear covariates should trigger the aggregate
        outcome-regression warning (default rank_deficient_action='warn'; suppressed
        under 'silent')."""
        data = generate_staggered_ddd_data(
            n_units=200,
            treatment_effect=3.0,
            add_covariates=True,
            seed=55,
        )
        # x3 ≡ 2·x1 makes covX = [intercept, x1, x2, x3] rank-deficient
        # per pair, so XpX in _compute_did_panel() is near-singular.
        data["x3"] = 2.0 * data["x1"]
        est = TripleDifference(estimation_method="dr")  # default "warn"
        import warnings as _w

        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            res = est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                covariates=["x1", "x2", "x3"],
            )
        or_warnings = [
            w for w in caught if "outcome-regression influence-function step" in str(w.message)
        ]
        assert len(or_warnings) == 1, (
            f"Expected exactly one aggregate outcome-regression warning, "
            f"got {len(or_warnings)}."
        )
        msg = str(or_warnings[0].message)
        assert "(g, g_c, t) pair(s)" in msg
        assert "rank-deficient first-stage fit" in msg
        # Point estimates should still be finite.
        assert np.isfinite(res.att)

    def test_collinear_covariates_emit_ps_hessian_warning(self):
        """Collinear propensity-score covariates should trigger the aggregate
        propensity-score warning under IPW/DR inference (default
        rank_deficient_action='warn'; suppressed under 'silent'). Sibling of the
        OR-side finding; surfaced by PR #334 CI review."""
        data = generate_staggered_ddd_data(
            n_units=200,
            treatment_effect=3.0,
            add_covariates=True,
            seed=55,
        )
        data["x3"] = 2.0 * data["x1"]
        est = TripleDifference(
            estimation_method="ipw",  # exercises PS path, skips OR projection
        )
        import warnings as _w

        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                covariates=["x1", "x2", "x3"],
            )
        ps_warnings = [w for w in caught if "propensity-score Hessian" in str(w.message)]
        assert len(ps_warnings) == 1, (
            f"Expected exactly one aggregate propensity-score "
            f"warning under IPW, got {len(ps_warnings)}: "
            f"{[str(w.message) for w in ps_warnings]}"
        )
        msg = str(ps_warnings[0].message)
        assert "(g, g_c, t) pair(s)" in msg
        assert "rank-deficient first-stage fit" in msg
        assert "IPW/DR" in msg

    def test_well_conditioned_covariates_emit_no_warning(self):
        """Clean, well-conditioned covariates should NOT trigger either
        OR or PS-Hessian aggregate warning — regression-safety for the
        happy path."""
        data = generate_staggered_ddd_data(
            n_units=300,
            treatment_effect=3.0,
            add_covariates=True,
            seed=42,
        )
        est = TripleDifference(estimation_method="dr")
        import warnings as _w

        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                covariates=["x1", "x2"],
            )
        rank_warnings = [w for w in caught if "rank-deficient first-stage fit" in str(w.message)]
        assert rank_warnings == [], (
            f"Unexpected first-stage warning on clean covariates: "
            f"{[str(w.message) for w in rank_warnings]}"
        )

    def test_no_covariates_no_warning(self, simple_data):
        """Without covariates both OR and PS paths are skipped, so no
        aggregate warning should be emitted."""
        est = TripleDifference(estimation_method="reg")
        import warnings as _w

        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            est.fit(
                simple_data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
            )
        rank_warnings = [w for w in caught if "rank-deficient first-stage fit" in str(w.message)]
        assert rank_warnings == []


@pytest.fixture(scope="module")
def alpha_fitted():
    data = generate_staggered_ddd_data(n_units=300, treatment_effect=3.0, seed=42)
    return TripleDifference().fit(
        data,
        outcome="outcome",
        unit="unit",
        time="period",
        first_treat="first_treat",
        partition="eligibility",
    )


class TestSummaryAlphaContract:
    """summary(alpha=...) never recomputes stored inference.

    Family-wide guard (results_base._require_fit_alpha) on the unified
    TripleDifferenceResults container's staggered summary.
    """

    @pytest.mark.parametrize("bad_alpha", [0.10, 0.0])
    def test_summary_rejects_non_fit_alpha(self, alpha_fitted, bad_alpha):
        with pytest.raises(ValueError, match="never recomputes"):
            alpha_fitted.summary(alpha=bad_alpha)

    def test_summary_accepts_fit_alpha(self, alpha_fitted):
        assert alpha_fitted.summary(alpha=alpha_fitted.alpha) == alpha_fitted.summary()


class TestStaggeredGmmCellSEScaling:
    """Single-cell GMM SE must not shrink when unrelated cohorts are present (#1256)."""

    def test_non_participating_cohort_preserves_cell_se(self):
        r = np.random.default_rng(0)
        m, periods = 50, 6
        cohort = np.repeat([3, 5, 0, 1], 2 * m)
        n = len(cohort)
        unit = np.repeat(np.arange(n), periods)
        time = np.tile(np.arange(periods), n)
        eligible = np.tile(np.repeat([0, 1], m), 4)
        df = pd.DataFrame(
            {
                "unit": unit,
                "time": time,
                "cohort": cohort[unit],
                "eligible": eligible[unit],
                "y": r.normal(size=n)[unit] + r.normal(size=n * periods),
            }
        )

        # Cell (3, 3) compares cohort 3 against never-treated (0) and cohort 5.
        # Cohort 1 is treated before the cell's base period and does not participate.
        res_without = TripleDifference().fit(
            df[df["cohort"] != 1],
            outcome="y",
            partition="eligible",
            time="time",
            unit="unit",
            first_treat="cohort",
        )
        res_with = TripleDifference().fit(
            df,
            outcome="y",
            partition="eligible",
            time="time",
            unit="unit",
            first_treat="cohort",
        )

        cell_without = res_without.group_time_effects[(3, 3)]
        cell_with = res_with.group_time_effects[(3, 3)]

        assert np.isclose(cell_with["effect"], cell_without["effect"], rtol=1e-12)
        # Previously shrunk by size_gt / n_units = 300 / 400 = 0.75.
        # Only the ddof=1 sample-covariance factor sqrt((299/300) / (399/400)) differs.
        factor = np.sqrt((299 / 300) / (399 / 400))
        assert np.isclose(cell_with["se"], cell_without["se"] * factor, rtol=1e-10)
        assert cell_with["se"] > 0.99 * cell_without["se"]

    @pytest.mark.parametrize(
        "changes", [[1, 1, 8, 5, 6, 6, 7, 0, 5, 1], [8, 2, 9, 2, 4, 6, 1, 5, 5, 7]]
    )
    def test_comparisons_that_agree_exactly_take_the_warned_fallback(self, changes):
        """No comparison unit moves, so both comparisons are the same and the covariance is
        singular: equal weights, and the SE of a difference of two means."""
        cohort = np.repeat([3, 5, 0, 1], 10)
        unit, time = np.repeat(np.arange(40), 6), np.tile(np.arange(6), 40)
        y = np.zeros(240)
        treated = (cohort[unit] == 3) & (time >= 3)
        y[treated] = np.asarray(changes, dtype=float)[unit[treated]]
        df = pd.DataFrame(
            {
                "unit": unit,
                "time": time,
                "cohort": cohort[unit],
                "eligible": np.tile(np.repeat([0, 1], 5), 4)[unit],
                "y": y,
            }
        )
        with pytest.warns(UserWarning, match="Singular covariance matrix in GMM"):
            res = TripleDifference().fit(
                df,
                outcome="y",
                partition="eligible",
                time="time",
                unit="unit",
                first_treat="cohort",
            )
        halves = np.split(np.asarray(changes, dtype=float), 2)
        variance = sum(np.sum((h - h.mean()) ** 2) / 25 for h in halves)
        cell = res.group_time_effects[(3, 3)]
        assert cell["effect"] == pytest.approx(halves[1].mean() - halves[0].mean())
        assert cell["se"] == pytest.approx(np.sqrt(variance * 40 / 39), rel=1e-9)


# ---------------------------------------------------------------------------
# Base period on panels with gaps (#1215)
# ---------------------------------------------------------------------------


def _wave_panel(n=300):
    """8 waves 0-7; a third of the units each first treated in wave 4, in wave 6, never."""
    rng = np.random.default_rng(1)
    unit, wave = np.repeat(np.arange(n), 8), np.tile(np.arange(8), n)
    first = np.array([4, 6, 0])[unit % 3]
    dose = np.where(first > 0, 1 + (unit // 3 % 5) / 4, 0.0)
    on = (first > 0) & (wave >= first)
    y = rng.normal(size=n)[unit] + 0.1 * wave + 0.5 * rng.normal(size=8 * n) + on * dose
    return pd.DataFrame(
        {"unit": unit, "time": wave, "y": y, "cohort": first, "eligible": unit // 3 % 2}
    )


def _relabel(data, labels):
    """The same rows with wave w called labels[w]; never-treated units keep cohort 0."""
    cohort = [labels[c] if c > 0 else 0 for c in data["cohort"]]
    return data.assign(time=data["time"].map(labels), cohort=cohort)


def _fit_waves(data, **kwargs):
    return TripleDifference(**kwargs).fit(
        data, "y", partition="eligible", time="time", unit="unit", first_treat="cohort"
    )


def _cells(res, labels=None):
    """(g, t) -> [effect, se], with the labels mapped back to wave numbers."""
    back = {v: k for k, v in labels.items()} if labels else None
    return {
        (back[g], back[t]) if back else (g, t): [c["effect"], c["se"]]
        for (g, t), c in res.group_time_effects.items()
    }


def _assert_same_fit(res, labels, expected):
    np.testing.assert_allclose(
        [res.att, res.se, *res.conf_int], [expected.att, expected.se, *expected.conf_int]
    )
    cells, wanted = _cells(res, labels), _cells(expected)
    assert cells.keys() == wanted.keys()
    for key in wanted:
        np.testing.assert_allclose(cells[key], wanted[key], err_msg=str(key))


TWO_YEARLY = {w: 2000 + 2 * w for w in range(8)}


@pytest.mark.filterwarnings("ignore:.*not evenly spaced")
class TestBasePeriodOnPanelsWithGaps:
    """The base period is the last OBSERVED period before g - anticipation."""

    @pytest.mark.parametrize("kwargs", [{}, {"n_bootstrap": 50, "seed": 1}])
    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    def test_two_yearly_labels_equal_wave_numbers(self, base_period, kwargs):
        data = _wave_panel()
        res = _fit_waves(_relabel(data, TWO_YEARLY), base_period=base_period, **kwargs)
        assert res.groups == [2008, 2012]
        _assert_same_fit(res, TWO_YEARLY, _fit_waves(data, base_period=base_period, **kwargs))

    @pytest.mark.parametrize("kwargs", [{}, {"n_bootstrap": 50, "seed": 1}])
    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    def test_skipped_year_equals_consecutive_numbering(self, base_period, kwargs):
        """Without wave 5, the cohort of wave 6 is measured from wave 4."""
        data = _wave_panel()
        data = data[data["time"] != 5]
        numbers = {w: i + 1 for i, w in enumerate([0, 1, 2, 3, 4, 6, 7])}
        res = _fit_waves(data, base_period=base_period, **kwargs)
        renumbered = _fit_waves(_relabel(data, numbers), base_period=base_period, **kwargs)
        assert res.groups == [4, 6]
        np.testing.assert_allclose([res.att, res.se], [renumbered.att, renumbered.se])
        back = {(numbers[g], numbers[t]): v for (g, t), v in _cells(res).items()}
        assert back.keys() == _cells(renumbered).keys()
        for key, value in _cells(renumbered).items():
            np.testing.assert_allclose(back[key], value, err_msg=str(key))

    def test_skipped_year_cell_is_the_long_difference_from_the_last_observed_period(self):
        data = _wave_panel()
        data = data[data["time"] != 5]
        res = _fit_waves(data, control_group="never_treated", estimation_method="reg")
        wide = data.pivot(index="unit", columns="time", values="y")
        units = data.groupby("unit")[["cohort", "eligible"]].first()
        change = (wide[7] - wide[4]).groupby([units["cohort"], units["eligible"]]).mean()
        ddd = (change[6, 1] - change[6, 0]) - (change[0, 1] - change[0, 0])
        assert res.group_time_effects[(6, 7)]["effect"] == pytest.approx(ddd)

    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    def test_anticipation_counts_in_label_units(self, base_period):
        """Two label years of anticipation on two-yearly data are one wave."""
        data = _wave_panel()
        res = _fit_waves(_relabel(data, TWO_YEARLY), base_period=base_period, anticipation=2)
        _assert_same_fit(res, TWO_YEARLY, _fit_waves(data, base_period=base_period, anticipation=1))

    def test_anticipation_with_a_skipped_year(self):
        """Cohort 6 with anticipation=1 needs a period before 5: wave 3, as wave 4 is missing."""
        data = _wave_panel()
        data = data[data["time"] != 4]
        res = _fit_waves(
            data, anticipation=1, control_group="never_treated", estimation_method="reg"
        )
        wide = data.pivot(index="unit", columns="time", values="y")
        units = data.groupby("unit")[["cohort", "eligible"]].first()
        for t in (5, 6, 7):  # 5 lies in the anticipation window
            change = (wide[t] - wide[3]).groupby([units["cohort"], units["eligible"]]).mean()
            ddd = (change[6, 1] - change[6, 0]) - (change[0, 1] - change[0, 0])
            assert res.group_time_effects[(6, t)]["effect"] == pytest.approx(ddd)

    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    def test_cohort_without_an_earlier_period_is_left_out_by_name(self, base_period):
        data = _wave_panel()
        early = data["unit"] % 9 == 0
        with_early = _relabel(data.assign(cohort=data["cohort"].mask(early, 1)), TWO_YEARLY)
        with_early = with_early[with_early["time"] >= 2002]  # now treated from the first period
        with pytest.warns(UserWarning, match=r"g=2002\.0 .*left out of the ATT") as caught:
            res = _fit_waves(with_early, base_period=base_period)
        assert sum("has no base period" in str(w.message) for w in caught) == 1
        assert res.groups == [2008, 2012]
        assert {g for g, _ in res.group_time_effects} == {2008, 2012}
        without = _fit_waves(with_early[with_early["cohort"] != 2002], base_period=base_period)
        assert res.att == pytest.approx(without.att)

    def test_no_cohort_with_an_earlier_period_raises(self):
        data = _wave_panel()
        data = data[(data["time"] >= 6) & (data["cohort"] != 4)]
        with pytest.warns(UserWarning, match="has no base period"):
            with pytest.raises(ValueError, match="No valid group-time effects"):
                _fit_waves(data)


@pytest.mark.filterwarnings("ignore:.*not evenly spaced")
class TestUniversalReferenceCells:
    """Universal base periods are zero reference cells, as in CallawaySantAnna."""

    @staticmethod
    def _event_study(res, **kwargs):
        surface = res.aggregate("event_study", **kwargs)
        return surface, surface.to_dataframe().set_index("event_time")

    @pytest.mark.parametrize("kwargs", [{}, {"n_bootstrap": 50, "seed": 1}])
    @pytest.mark.parametrize("anticipation", [0, 2])
    def test_reference_row_on_two_yearly_labels(self, anticipation, kwargs):
        data = _relabel(_wave_panel(), TWO_YEARLY)
        res = _fit_waves(data, base_period="universal", anticipation=anticipation, **kwargs)
        ref = -2 - anticipation
        assert {gt for gt, c in res.group_time_effects.items() if c.get("is_reference")} == {
            (2008, 2008 + ref),
            (2012, 2012 + ref),
        }
        assert res.reference_event_times == (ref,)
        surface, es = self._event_study(res)
        assert surface.reference_event_times == (ref,)
        assert es.index[es["is_reference"]].tolist() == [ref]
        assert es.loc[ref, "att"] == 0.0
        assert es.loc[ref, ["se", "t_stat", "p_value", "conf_int_lower"]].isna().all()
        assert np.isfinite(es.loc[~es["is_reference"], ["att", "se"]].to_numpy(dtype=float)).all()

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    def test_base_shared_with_an_estimate_of_another_cohort(self, n_bootstrap):
        """Without wave 5 the bases are at e=-1 (cohort 4) and e=-2 (cohort 6).

        At e=-2 the zero of cohort 6 is averaged with the estimate of cohort 4, which
        has the same number of eligible units."""
        data = _wave_panel()
        res = _fit_waves(
            data[data["time"] != 5], base_period="universal", n_bootstrap=n_bootstrap, seed=1
        )
        assert res.reference_event_times == (-2, -1)
        _, es = self._event_study(res)
        assert es.index[es["is_reference"]].tolist() == [-1]
        assert es.loc[-2, "att"] == pytest.approx(res.group_time_effects[(4, 2)]["effect"] / 2)
        assert np.isfinite(es.loc[-2, "se"]) and es.loc[-2, "n"] == 1

    def test_balance_e_keeps_the_bases_of_the_retained_cohorts(self):
        data = _wave_panel()
        res = _fit_waves(data[data["time"] != 5], base_period="universal")
        surface, es = self._event_study(res, balance_e=3)  # only cohort 4 has e=3
        assert surface.reference_event_times == (-1,)
        assert es.loc[-2, "att"] == pytest.approx(res.group_time_effects[(4, 2)]["effect"])

    def test_reference_cells_are_the_ones_of_callaway_santanna(self):
        from diff_diff import CallawaySantAnna

        data = _wave_panel()
        data = data[data["time"] != 5]
        res = _fit_waves(data, base_period="universal")
        cs = CallawaySantAnna(base_period="universal").fit(
            data[data["eligible"] == 1], "y", "unit", "time", "cohort"
        )
        cells, cs_cells = res.group_time_effects, cs.group_time_effects
        assert cells.keys() == cs_cells.keys()
        for key, cell in cs_cells.items():
            assert cells[key].get("is_reference", False) == cell.get("is_reference", False)
        assert res.reference_event_times == cs.reference_event_times

    def test_references_do_not_enter_the_att(self):
        """Post-treatment cells are the same under both bases, so the ATT is too."""
        data = _wave_panel()
        universal = _fit_waves(data, base_period="universal")
        varying = _fit_waves(data)
        assert universal.att == varying.att and universal.se == varying.se
        assert varying.reference_event_times is None
        assert not any(c.get("is_reference") for c in varying.group_time_effects.values())

    def test_cohort_that_starts_after_the_panel_ends(self):
        """Its base is the last observed period; it has no post cells, so the ATT stays."""
        data = _wave_panel()
        data = data[data["time"] < 6]  # cohort 6 is not treated yet
        data = data.assign(cohort=data["cohort"].replace(6, 8))
        kwargs = dict(base_period="universal", control_group="never_treated")
        res = _fit_waves(data, **kwargs)
        late = {t: cell for (g, t), cell in res.group_time_effects.items() if g == 8}
        assert set(late) == set(range(6))
        assert [t for t, cell in late.items() if cell.get("is_reference")] == [5]
        without = _fit_waves(data[data["cohort"] != 8], **kwargs)
        assert res.att == pytest.approx(without.att, abs=1e-12)

    @pytest.mark.parametrize("n_bootstrap", [0, 49])
    def test_survey_weights_move_the_average_and_not_the_unit_count(self, n_bootstrap):
        """Cohort 4 has a fifth of the survey mass; both cohorts have 50 eligible units."""
        data = _wave_panel()
        data = data[data["time"] != 5]
        data = data.assign(w=np.where(data["cohort"] == 4, 0.5, 2.0))
        design = SurveyDesign(weights="w")
        res = TripleDifference(base_period="universal", n_bootstrap=n_bootstrap, seed=1).fit(
            data,
            "y",
            partition="eligible",
            time="time",
            unit="unit",
            first_treat="cohort",
            survey_design=design,
        )
        cells = res.group_time_effects
        assert cells[(4, 3)]["is_reference"] and cells[(6, 4)]["is_reference"]
        assert {cell["n_treated"] for cell in cells.values()} == {50}
        rows = res.aggregate("event_study").to_dataframe().set_index("event_time")
        assert rows.loc[-2, "att"] == pytest.approx(0.2 * cells[(4, 2)]["effect"], abs=1e-12)
