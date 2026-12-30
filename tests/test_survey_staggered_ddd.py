"""Survey support tests for TripleDifference's staggered mode (the staggered-DDD
engine; formerly the ``StaggeredTripleDifference`` class, removed at the 4.0 cut, PR 4a).

Tests follow the patterns from test_survey_phase4.py and test_survey_phase7a.py:
uniform weight equivalence, scale invariance, nontrivial weight effects,
full design (strata/PSU/FPC), replicate weights, and bootstrap + survey.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import TripleDifference
from diff_diff.survey import SurveyDesign
from tests.conftest import derivative_se

# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------


def _make_staggered_ddd_data(n_units=200, n_periods=5, seed=42):
    """Generate balanced panel for staggered DDD with survey columns.

    Creates 3 cohorts:
      - g=3 (treated at period 3), ~40% of units
      - g=4 (treated at period 4), ~30% of units
      - g=0 (never-treated), ~30% of units

    Each unit is either eligible (Q=1, ~50%) or ineligible (Q=0).
    Treatment effect = 2.0 for eligible units in post-treatment periods.
    """
    rng = np.random.default_rng(seed)

    # Assign cohorts
    cohort_probs = [0.4, 0.3, 0.3]
    cohorts = rng.choice([3, 4, 0], size=n_units, p=cohort_probs)

    # Assign eligibility (binary, time-invariant)
    eligibility = rng.binomial(1, 0.5, size=n_units)

    # Survey design columns (unit-level, constant within unit)
    # Variable weights: higher for some units
    weights = 1.0 + rng.exponential(0.5, size=n_units)
    # Strata: 4 strata
    strata = rng.choice(4, size=n_units)
    # PSU: 2 PSUs per stratum = 8 PSUs total
    psu = strata * 2 + rng.choice(2, size=n_units)
    # Unit-level covariate (time-invariant)
    x1 = rng.normal(0, 1, size=n_units)

    rows = []
    for i in range(n_units):
        for t in range(1, n_periods + 1):
            # Outcome: unit FE + time FE + treatment effect + noise
            unit_fe = rng.normal(0, 1)
            time_fe = 0.5 * t
            # Treatment effect for eligible treated units in post period
            g = cohorts[i]
            q = eligibility[i]
            te = 2.0 if (g > 0 and t >= g and q == 1) else 0.0
            y = unit_fe + time_fe + te + rng.normal(0, 0.5)

            rows.append(
                {
                    "unit": i,
                    "period": t,
                    "outcome": y,
                    "first_treat": cohorts[i],
                    "eligibility": eligibility[i],
                    "weight": weights[i],
                    "stratum": strata[i],
                    "psu": psu[i],
                    "x1": x1[i],
                }
            )

    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def sddd_data():
    return _make_staggered_ddd_data()


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------


class TestSmokeSDDDSurvey:
    """Basic smoke tests: survey-weighted estimation produces finite results."""

    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    def test_finite_results(self, sddd_data, method):
        sd = SurveyDesign(weights="weight")
        est = TripleDifference(estimation_method=method)
        res = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        assert res.se > 0

    # The fit-time ``aggregate="all"`` option is gone at 4.0: both of its surfaces
    # are the post-fit ``event_study`` / ``group`` levels parametrized here.
    @pytest.mark.parametrize("agg", ["simple", "event_study", "group"])
    def test_aggregation(self, sddd_data, agg):
        sd = SurveyDesign(weights="weight")
        est = TripleDifference(estimation_method="reg")
        res = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        assert res.design == "staggered"
        assert np.isfinite(res.att)
        # Surfaces are post-fit: nothing is stored on the fit itself.
        assert res.event_study_effects is None
        assert res.group_effects is None
        assert res.cband_crit_value is None
        if agg == "simple":
            simple = res.aggregate("simple")
            assert len(simple.att) == 1
            np.testing.assert_allclose(simple.att[0], res.att, rtol=0, atol=0)
            np.testing.assert_allclose(simple.se[0], res.se, rtol=0, atol=0)
        elif agg == "event_study":
            es = res.aggregate("event_study")
            assert len(es.event_time) > 0
            assert len(es.att) == len(es.event_time)
            assert np.all(np.isfinite(es.att))
        else:
            g = res.aggregate("group")
            assert len(g.label) > 0
            assert len(g.att) == len(g.label)
            assert np.all(np.isfinite(g.att))


# ---------------------------------------------------------------------------
# Uniform weight equivalence
# ---------------------------------------------------------------------------


class TestUniformWeightEquivalence:
    """Uniform weights should reproduce unweighted results exactly."""

    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    def test_uniform_weights_match_unweighted(self, sddd_data, method):
        data = sddd_data.copy()
        data["uniform_w"] = 1.0

        est = TripleDifference(estimation_method=method)

        # Unweighted
        res_uw = est.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )

        # Uniform weights
        sd = SurveyDesign(weights="uniform_w")
        res_w = est.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )

        np.testing.assert_allclose(
            res_w.att,
            res_uw.att,
            atol=1e-10,
            err_msg=f"ATT mismatch for {method}",
        )
        np.testing.assert_allclose(
            res_w.se,
            res_uw.se,
            rtol=1e-6,
            err_msg=f"SE mismatch for {method}",
        )


# ---------------------------------------------------------------------------
# Scale invariance
# ---------------------------------------------------------------------------


class TestScaleInvariance:
    """Multiplying all weights by a constant should not change results."""

    def test_scale_invariance(self, sddd_data):
        data = sddd_data.copy()
        data["weight_2x"] = data["weight"] * 2.0

        est = TripleDifference(estimation_method="dr")

        sd1 = SurveyDesign(weights="weight")
        res1 = est.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd1,
        )

        sd2 = SurveyDesign(weights="weight_2x")
        res2 = est.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd2,
        )

        np.testing.assert_allclose(
            res2.att,
            res1.att,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            res2.se,
            res1.se,
            rtol=1e-6,
        )


# ---------------------------------------------------------------------------
# Nontrivial weights change SE
# ---------------------------------------------------------------------------


class TestNontrivialWeightsChangeSE:
    """Variable survey weights should produce different SEs than unweighted."""

    def test_weighted_se_differs(self, sddd_data):
        est = TripleDifference(estimation_method="reg")

        res_uw = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )

        sd = SurveyDesign(weights="weight")
        res_w = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )

        assert (
            abs(res_w.se - res_uw.se) > 1e-6
        ), f"Expected SEs to differ: weighted={res_w.se}, unweighted={res_uw.se}"


# ---------------------------------------------------------------------------
# Full survey design (strata/PSU/FPC)
# ---------------------------------------------------------------------------


class TestFullDesign:
    """Strata/PSU/FPC survey design produces finite results with metadata."""

    def test_strata_psu(self, sddd_data):
        sd = SurveyDesign(
            weights="weight",
            strata="stratum",
            psu="psu",
        )
        est = TripleDifference(estimation_method="reg")
        res = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        assert res.survey_metadata is not None
        assert res.survey_metadata.df_survey is not None
        assert res.survey_metadata.df_survey > 0

    def test_metadata_populated(self, sddd_data):
        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        est = TripleDifference(estimation_method="dr")
        res = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        sm = res.survey_metadata
        assert sm is not None
        assert sm.effective_n > 0
        assert sm.n_strata > 0
        assert sm.n_psu > 0


# ---------------------------------------------------------------------------
# Design-based aggregation SEs
# ---------------------------------------------------------------------------


class TestDesignBasedAggSE:
    """Aggregated SEs with strata/PSU differ from pweight-only SEs."""

    def test_design_se_differs_from_pweight_only(self, sddd_data):
        est = TripleDifference(estimation_method="reg")

        # pweight only
        sd_pw = SurveyDesign(weights="weight")
        res_pw = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd_pw,
        )

        # Full design
        sd_full = SurveyDesign(
            weights="weight",
            strata="stratum",
            psu="psu",
        )
        res_full = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd_full,
        )

        # Point estimates should be identical (same weights)
        np.testing.assert_allclose(
            res_full.att,
            res_pw.att,
            atol=1e-10,
        )

        # Aggregated SEs should differ (design-based variance)
        assert (
            abs(res_full.se - res_pw.se) > 1e-6
        ), f"Expected aggregated SEs to differ: full={res_full.se}, pweight-only={res_pw.se}"


# ---------------------------------------------------------------------------
# Replicate weights
# ---------------------------------------------------------------------------


class TestReplicateWeights:
    """Replicate weight methods produce finite results."""

    def test_brr_replicate(self, sddd_data):
        data = sddd_data.copy()
        rng = np.random.default_rng(99)
        n_units = data["unit"].nunique()
        R = 20
        # Generate combined replicate weights: rep_r = weight * factor_r
        # (combined_weights=True means each column includes full-sample weight)
        unit_ids = sorted(data["unit"].unique())
        base_w = data.groupby("unit")["weight"].first().reindex(unit_ids).values
        for r in range(R):
            factor = np.abs(1.0 + rng.standard_normal(n_units) * 0.1)
            unit_w = dict(zip(unit_ids, base_w * factor))
            data[f"rep_{r}"] = data["unit"].map(unit_w)

        rep_cols = [f"rep_{r}" for r in range(R)]
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="BRR",
        )
        est = TripleDifference(estimation_method="reg")
        res = est.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        assert res.se > 0


# ---------------------------------------------------------------------------
# Replicate + bootstrap rejection
# ---------------------------------------------------------------------------


class TestReplicateBootstrapRejection:
    """Replicate weights + n_bootstrap>0 raises NotImplementedError."""

    def test_brr_with_bootstrap_rejected(self, sddd_data):
        data = sddd_data.copy()
        rng = np.random.default_rng(99)
        n_units = data["unit"].nunique()
        unit_ids = sorted(data["unit"].unique())
        R = 10
        base_w = data.groupby("unit")["weight"].first().reindex(unit_ids).values
        for r in range(R):
            factor = np.abs(1.0 + rng.standard_normal(n_units) * 0.1)
            unit_w = dict(zip(unit_ids, base_w * factor))
            data[f"rep_{r}"] = data["unit"].map(unit_w)

        rep_cols = [f"rep_{r}" for r in range(R)]
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="BRR",
        )
        est = TripleDifference(
            estimation_method="reg",
            n_bootstrap=49,
        )
        with pytest.raises(NotImplementedError, match="replicate"):
            est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                survey_design=sd,
            )


# ---------------------------------------------------------------------------
# Replicate-weight scale invariance
# ---------------------------------------------------------------------------


def _make_brr_data(sddd_data, rng_seed=99, R=20):
    """Helper: build combined BRR replicate weights for sddd_data."""
    data = sddd_data.copy()
    rng = np.random.default_rng(rng_seed)
    unit_ids = sorted(data["unit"].unique())
    n_units = len(unit_ids)
    base_w = data.groupby("unit")["weight"].first().reindex(unit_ids).values
    for r in range(R):
        factor = np.abs(1.0 + rng.standard_normal(n_units) * 0.1)
        unit_w = dict(zip(unit_ids, base_w * factor))
        data[f"rep_{r}"] = data["unit"].map(unit_w)
    rep_cols = [f"rep_{r}" for r in range(R)]
    return data, rep_cols


class TestReplicateScaleInvariance:
    """Rescaling all weights + replicates by constant k must not change results."""

    @pytest.mark.parametrize("agg", ["simple", "event_study", "group"])
    def test_scale_invariance(self, sddd_data, agg):
        data, rep_cols = _make_brr_data(sddd_data)
        k = 5.0

        sd1 = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="BRR",
        )
        est = TripleDifference(estimation_method="reg")
        res1 = est.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd1,
        )

        # Scale all weights and replicate columns by k
        data_k = data.copy()
        data_k["weight"] = data_k["weight"] * k
        for col in rep_cols:
            data_k[col] = data_k[col] * k

        sd2 = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="BRR",
        )
        res2 = est.fit(
            data_k,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd2,
        )

        np.testing.assert_allclose(
            res2.att,
            res1.att,
            atol=1e-12,
            err_msg=f"ATT changed with weight rescaling (agg={agg})",
        )
        np.testing.assert_allclose(
            res2.se,
            res1.se,
            rtol=1e-6,
            err_msg=f"SE changed with weight rescaling (agg={agg})",
        )

        # Assert the post-fit aggregation surfaces are also scale-invariant
        if agg == "simple":
            s1 = res1.aggregate("simple")
            s2 = res2.aggregate("simple")
            np.testing.assert_allclose(s2.att, s1.att, atol=1e-12)
            np.testing.assert_allclose(s2.se, s1.se, rtol=1e-6)
        if agg == "event_study":
            es1 = res1.aggregate("event_study")
            es2 = res2.aggregate("event_study")
            assert len(es1.event_time) > 0
            np.testing.assert_array_equal(es2.event_time, es1.event_time)
            np.testing.assert_allclose(
                es2.att,
                es1.att,
                atol=1e-12,
                err_msg="Event study effects changed",
            )
            np.testing.assert_allclose(
                es2.se,
                es1.se,
                rtol=1e-6,
                err_msg="Event study SEs changed",
            )
        if agg == "group":
            g1 = res1.aggregate("group")
            g2 = res2.aggregate("group")
            assert len(g1.label) > 0
            np.testing.assert_array_equal(g2.label, g1.label)
            np.testing.assert_allclose(
                g2.att,
                g1.att,
                atol=1e-12,
                err_msg="Group effects changed",
            )
            np.testing.assert_allclose(
                g2.se,
                g1.se,
                rtol=1e-6,
                err_msg="Group SEs changed",
            )


# ---------------------------------------------------------------------------
# Survey-weighted aggregation point estimates
# ---------------------------------------------------------------------------


class TestSurveyWeightedAggregation:
    """Survey weights change aggregation point estimates (not just SEs)."""

    def test_unequal_cohort_weights_change_aggregate(self):
        """Cohorts with very different survey weights produce different
        aggregated ATT from unweighted."""
        # Create data where cohort g=3 units have weight=10 and g=4 have weight=1
        data = _make_staggered_ddd_data(n_units=200, seed=123)
        rng = np.random.default_rng(123)
        unit_df = data.groupby("unit")["first_treat"].first()
        # Assign extreme weights: g=3 units 10x heavier than g=4
        w_map = {}
        for uid, g in unit_df.items():
            if g == 3:
                w_map[uid] = 10.0 + rng.uniform(0, 1)
            elif g == 4:
                w_map[uid] = 1.0 + rng.uniform(0, 0.1)
            else:
                w_map[uid] = 3.0 + rng.uniform(0, 0.5)
        data["skewed_w"] = data["unit"].map(w_map)

        est = TripleDifference(estimation_method="reg")

        # Unweighted
        res_uw = est.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )

        # Skewed survey weights
        sd = SurveyDesign(weights="skewed_w")
        res_w = est.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )

        # Both should be finite
        assert np.isfinite(res_uw.att)
        assert np.isfinite(res_w.att)

        # Aggregated ATT should differ due to different cohort weighting
        assert abs(res_w.att - res_uw.att) > 1e-6, (
            f"Expected aggregate ATTs to differ with skewed weights: "
            f"weighted={res_w.att}, unweighted={res_uw.att}"
        )


# ---------------------------------------------------------------------------
# pweight-only validation
# ---------------------------------------------------------------------------


class TestPweightOnlyValidation:
    """fweight/aweight rejected with ValueError."""

    def test_fweight_rejected(self, sddd_data):
        data = sddd_data.copy()
        data["fweight"] = 1
        sd = SurveyDesign(weights="fweight", weight_type="fweight")
        est = TripleDifference(estimation_method="reg")
        with pytest.raises(ValueError, match="pweight"):
            est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                survey_design=sd,
            )

    def test_aweight_rejected(self, sddd_data):
        data = sddd_data.copy()
        data["aweight"] = 1.0
        sd = SurveyDesign(weights="aweight", weight_type="aweight")
        est = TripleDifference(estimation_method="reg")
        with pytest.raises(ValueError, match="pweight"):
            est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                survey_design=sd,
            )


# ---------------------------------------------------------------------------
# Bootstrap + survey
# ---------------------------------------------------------------------------


class TestBootstrapSurvey:
    """Bootstrap with survey design produces bootstrap results."""

    def test_bootstrap_with_survey(self, sddd_data):
        sd = SurveyDesign(weights="weight")
        est = TripleDifference(
            estimation_method="reg",
            n_bootstrap=49,
            seed=42,
        )
        res = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        assert res.bootstrap_results is not None
        assert np.isfinite(res.se)
        assert res.se > 0


# ---------------------------------------------------------------------------
# Control group variants
# ---------------------------------------------------------------------------


class TestControlGroupSurvey:
    """Both control_group settings work with survey."""

    @pytest.mark.parametrize("cg", ["never_treated", "not_yet_treated"])
    def test_control_group(self, sddd_data, cg):
        sd = SurveyDesign(weights="weight")
        est = TripleDifference(
            estimation_method="reg",
            control_group=cg,
        )
        res = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)


# ---------------------------------------------------------------------------
# Base period variants
# ---------------------------------------------------------------------------


class TestBasePeriodSurvey:
    """Both base_period settings work with survey."""

    @pytest.mark.parametrize("bp", ["varying", "universal"])
    def test_base_period(self, sddd_data, bp):
        sd = SurveyDesign(weights="weight")
        est = TripleDifference(
            estimation_method="reg",
            base_period=bp,
        )
        res = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)


# ---------------------------------------------------------------------------
# Covariate-adjusted survey paths
# ---------------------------------------------------------------------------


class TestCovariateAdjustedSurvey:
    """Covariate-adjusted survey estimation produces finite results."""

    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    def test_covariate_survey(self, sddd_data, method):
        sd = SurveyDesign(weights="weight")
        est = TripleDifference(estimation_method=method)
        res = est.fit(
            sddd_data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            covariates=["x1"],
            survey_design=sd,
        )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        assert res.se > 0


# ---------------------------------------------------------------------------
# combined_weights=False replicate path
# ---------------------------------------------------------------------------


class TestReplicateCombinedWeightsFalse:
    """Replicate weights with combined_weights=False produce finite results."""

    def test_non_combined_replicate(self, sddd_data):
        data = sddd_data.copy()
        rng = np.random.default_rng(77)
        unit_ids = sorted(data["unit"].unique())
        n_units = len(unit_ids)
        R = 20
        # Non-combined: replicate columns are perturbation factors only
        for r in range(R):
            factor = np.abs(1.0 + rng.standard_normal(n_units) * 0.1)
            unit_w = dict(zip(unit_ids, factor))
            data[f"rep_{r}"] = data["unit"].map(unit_w)

        rep_cols = [f"rep_{r}" for r in range(R)]
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="BRR",
            combined_weights=False,
        )
        est = TripleDifference(estimation_method="reg")
        res = est.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        assert res.se > 0


# ---------------------------------------------------------------------------
# Regression: weighted pscore fallback
# ---------------------------------------------------------------------------


class TestWeightedPscoreFallback:
    """Force pscore fallback and verify it uses survey-weighted treated share."""

    def test_fallback_uses_weighted_mean(self, sddd_data, monkeypatch):
        """When the logit fails, the unconditional propensity is the survey-weighted
        treated share, so the fit equals the one without covariates."""

        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("no solution")

        monkeypatch.setattr("diff_diff._staggered_triple_diff_engine.solve_logit", fail)
        data = sddd_data.copy()
        data["x"] = np.random.default_rng(0).normal(size=data["unit"].nunique())[
            pd.factorize(data["unit"])[0]
        ]
        sd = SurveyDesign(weights="weight")
        est = TripleDifference(estimation_method="ipw", pscore_fallback="unconditional")
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                covariates=["x"],
                survey_design=sd,
            )
            plain = est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                survey_design=sd,
            )
        assert np.isfinite(res.att)
        assert res.att == pytest.approx(plain.att, rel=1e-10)


# ---------------------------------------------------------------------------
# Regression: zero-mass subgroup warning/skip
# ---------------------------------------------------------------------------


class TestZeroMassSubgroupSkip:
    """Zero survey-weight mass subgroups are warned and skipped."""

    def test_zero_mass_subgroup_warns(self):
        """When a subgroup has rows but zero survey weight, the comparison
        should be skipped with a warning (not produce NaN silently)."""
        data = _make_staggered_ddd_data(n_units=200, seed=55)
        # Zero out weights for all eligible units in cohort g=3
        # This makes the (S=3, Q=1) subgroup have zero mass
        mask = (data["first_treat"] == 3) & (data["eligibility"] == 1)
        data.loc[mask, "weight"] = 0.0

        sd = SurveyDesign(weights="weight")
        est = TripleDifference(estimation_method="reg")
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = est.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                survey_design=sd,
            )
        # Should have produced at least one empty/zero-mass subgroup warning
        mass_warnings = [x for x in w if "mass=0" in str(x.message)]
        assert len(mass_warnings) > 0, "Expected zero-mass subgroup warning"
        # Result should still be finite (other cohorts contribute)
        assert np.isfinite(res.att)


# ---------------------------------------------------------------------------
# Paper Eq. 4.14 overall (event-study average) under survey weighting
# ---------------------------------------------------------------------------


def _eq414_overall(res):
    """The paper's Eq. 4.14 overall (the 3.x fit-time ``overall_att_es``), now the
    post-fit ``aggregate("simple", weights="event_time")`` one-row table."""
    return res.aggregate("simple", weights="event_time")


class TestSurveyOverallAttEs:
    """The Eq. 4.14 overall (``aggregate("simple", weights="event_time")``, the
    former fit-time ``overall_att_es``) honours survey weights: its analytical SE
    routes through the same survey-aware variance estimator as the per-event-time
    effects, so uniform weights reproduce the unweighted result, nontrivial
    weights move the SE, and a full strata/PSU design stays finite.
    """

    def test_uniform_weight_equivalence(self):
        data = _make_staggered_ddd_data(n_units=200, seed=42)
        data["weight"] = 1.0
        sd = SurveyDesign(weights="weight")
        res_w = TripleDifference(estimation_method="reg").fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        res_u = TripleDifference(estimation_method="reg").fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        o_w = _eq414_overall(res_w)
        o_u = _eq414_overall(res_u)
        assert len(o_w.att) == 1 and len(o_u.att) == 1
        assert np.isfinite(o_w.att[0]) and np.isfinite(o_u.att[0])
        assert np.isclose(o_w.att[0], o_u.att[0], atol=1e-8)
        assert np.isfinite(o_w.se[0]) and np.isfinite(o_u.se[0])
        assert np.isclose(o_w.se[0], o_u.se[0], atol=1e-8)

    def test_nontrivial_weights_change_se(self):
        data = _make_staggered_ddd_data(n_units=200, seed=42)  # variable weights
        sd = SurveyDesign(weights="weight")
        res_w = TripleDifference(estimation_method="reg").fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        res_u = TripleDifference(estimation_method="reg").fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
        )
        o_w = _eq414_overall(res_w)
        o_u = _eq414_overall(res_u)
        assert np.isfinite(o_w.se[0]) and np.isfinite(o_u.se[0])
        # Variable survey weights change the Eq-4.14 overall SE
        assert not np.isclose(o_w.se[0], o_u.se[0], atol=1e-6)

    def test_full_design_overall_es_finite(self):
        data = _make_staggered_ddd_data(n_units=200, seed=42)
        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        res = TripleDifference(estimation_method="reg").fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        o = _eq414_overall(res)
        assert np.isfinite(o.att[0])
        assert np.isfinite(o.se[0])
        assert o.se[0] > 0

    def test_replicate_weight_overall_es_finite(self):
        """The Eq. 4.14 overall (``aggregate("simple", weights="event_time")``) is
        computed and finite under a replicate-weight (BRR) survey design, routing
        its SE through the replicate variance path. Regression for the P1 fix that
        the Eq. 4.14 overall uses its OWN per-statistic effective df
        (compute_replicate_if_variance), not the simple overall's mutated df.
        """
        data = _make_staggered_ddd_data(n_units=200, seed=42)
        rng = np.random.default_rng(99)
        unit_ids = sorted(data["unit"].unique())
        base_w = data.groupby("unit")["weight"].first().reindex(unit_ids).values
        n_rep = 20
        for r in range(n_rep):
            factor = np.abs(1.0 + rng.standard_normal(len(unit_ids)) * 0.1)
            data[f"rep_{r}"] = data["unit"].map(dict(zip(unit_ids, base_w * factor)))
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=[f"rep_{r}" for r in range(n_rep)],
            replicate_method="BRR",
        )
        res = TripleDifference(estimation_method="reg").fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            partition="eligibility",
            survey_design=sd,
        )
        o = _eq414_overall(res)
        assert np.isfinite(o.att[0])
        assert np.isfinite(o.se[0])
        assert o.se[0] > 0
        # the per-statistic replicate df governs the Eq. 4.14 inference row
        assert np.isfinite(o.df[0]) and o.df[0] > 0
        # default headline ATT (simple) also computed under the replicate design
        assert np.isfinite(res.att) and np.isfinite(res.se)

    def test_single_psu_bootstrap_cluster_unidentified(self):
        """Under a single-PSU survey design with n_bootstrap>0, the Eq. 4.14 overall
        keeps its (analytical) point estimate but its SE is unidentified -> NaN, and
        the inference fields are NaN-consistent.

        Regression for the P2 warning-misdiagnosis fix: when the Eq. 4.14 SE is NaN
        the terminal warning must not attribute it *solely* to a non-finite influence
        function -- a single-PSU/cluster design is the actual cause here, and the
        authoritative "variance unidentified" warning is raised by the bootstrap at
        fit. The Eq. 4.14 warning is emitted by the
        ``aggregate("simple", weights="event_time")`` call (which replays the
        fit-time bootstrap) and, when emitted, must name the unidentified-variance
        cause - so the recording block spans both the fit and the aggregate call.
        """
        data = _make_staggered_ddd_data(n_units=120, seed=42).copy()
        data["psu"] = 0  # collapse to a single PSU -> variance/cluster unidentified
        data["fpc_col"] = 10**6  # design-based variance so the PSU is retained
        sd = SurveyDesign(weights="weight", psu="psu", fpc="fpc_col")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = TripleDifference(estimation_method="reg", n_bootstrap=50, seed=7).fit(
                data,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                survey_design=sd,
            )
            o = _eq414_overall(res)
        # Point estimate survives; SE + inference are NaN-consistent (never a stale value).
        assert len(o.att) == 1
        assert np.isfinite(o.att[0])
        assert np.isnan(o.se[0])
        assert np.isnan(o.t_stat[0])
        assert np.isnan(o.p_value[0])
        assert np.isnan(o.conf_int_lower[0]) and np.isnan(o.conf_int_upper[0])
        msgs = [str(w.message) for w in caught]
        # The bootstrap raises the authoritative "variance unidentified" warning.
        assert any("unidentified" in m for m in msgs)
        # The Eq. 4.14 overall warning is cause-accurate (would fail on the old wording
        # that attributed the NaN solely to a non-finite influence function).
        es_warns = [m for m in msgs if "weights='event_time'))" in m]
        assert es_warns, "expected the Eq. 4.14 overall warning under single-PSU bootstrap"
        assert all("unidentified" in m for m in es_warns)


@pytest.mark.parametrize("covariates", [None, ["x1"]])
@pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
def test_unequal_weights_match_derivatives(method, covariates):
    """#1248: one cohort weighs three times as much. Overall effect and cells, each with
    one comparison cohort, so that no GMM weights move with the survey weights."""
    n = 60
    data = _make_staggered_ddd_data(n_units=n, n_periods=4, seed=3)
    units = data["unit"].to_numpy()
    first = data.drop_duplicates("unit")
    weights = first["weight"].to_numpy() * np.where(first["first_treat"] == 3, 3.0, 1.0)

    def fit(k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return TripleDifference(estimation_method=method, control_group="never_treated").fit(
                data.assign(w=(weights * k)[units]),
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                covariates=covariates,
                survey_design=SurveyDesign(weights="w"),
            )

    result = fit(np.ones(n))
    for cell in [(3, 3), (4, 2)]:
        expected = derivative_se(lambda k: fit(k).group_time_effects[cell]["effect"], n)
        assert result.group_time_effects[cell]["se"] == pytest.approx(expected, rel=1e-4)
    assert result.se == pytest.approx(derivative_se(lambda k: fit(k).att, n), rel=0.01)


def test_gmm_combination_does_not_depend_on_the_scale_of_cohort_weights():
    """Weights that differ between cohorts only: with several comparison cohorts the
    effect is the one without weights, because each comparison is unchanged."""
    data = _make_staggered_ddd_data(seed=5)
    data["w"] = np.where(data["first_treat"] == 0, 3.0, 1.0)
    kwargs = dict(
        outcome="outcome",
        unit="unit",
        time="period",
        first_treat="first_treat",
        partition="eligibility",
    )
    plain = TripleDifference().fit(data, **kwargs).group_time_effects[(3, 3)]
    weighted = TripleDifference().fit(data, survey_design=SurveyDesign(weights="w"), **kwargs)
    weighted = weighted.group_time_effects[(3, 3)]
    assert weighted["effect"] == pytest.approx(plain["effect"], rel=1e-10)
    assert weighted["se"] == pytest.approx(plain["se"], rel=1e-10)


@pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
def test_cells_with_units_outside_keep_their_se_at_any_outcome_scale(control_group):
    """Cohort 1 takes part in no cell of cohort 3. Its size and weight must not move them,
    and influence functions of a large outcome must not overflow."""
    data = _make_staggered_ddd_data(n_units=80, seed=5)
    first = data["unit"].max() + 1
    extra = [data.assign(unit=data["unit"] + first * k, first_treat=1) for k in (1, 2, 3)]
    padded = pd.concat([data.assign(w=1.0), pd.concat(extra).assign(w=2.0)], ignore_index=True)

    def cell(frame, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fit = TripleDifference(control_group=control_group).fit(
                frame,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
                **kwargs,
            )
        return fit.group_time_effects[(3, 3)]

    alone, inside = cell(data), cell(padded, survey_design=SurveyDesign(weights="w"))
    assert inside["effect"] == pytest.approx(alone["effect"], rel=1e-10)
    assert inside["se"] == pytest.approx(alone["se"], rel=0.01)  # n - 1 in the covariance
    plain = cell(padded)
    for scale in (1e149, 1e-148):
        scaled = cell(padded.assign(outcome=padded["outcome"] * scale))
        assert scaled["effect"] / scale == pytest.approx(plain["effect"], rel=1e-9)
        assert scaled["se"] / scale == pytest.approx(plain["se"], rel=1e-9)


@pytest.mark.parametrize("scale", [1.0, 1e149, 1e-148])
def test_gmm_weights_do_not_depend_on_the_outcome_scale(scale):
    """Two nearly collinear comparisons: the covariance is small next to its entries."""
    from diff_diff._staggered_triple_diff_engine import _StaggeredTripleDiffEngineMixin

    rng = np.random.default_rng(0)
    one = rng.normal(size=60)
    psi = np.vstack([one, one * 1.02 + 0.01 * rng.normal(size=60)]) / 60
    combine = _StaggeredTripleDiffEngineMixin._combine_gmm
    att = np.array([1.0, 1.5])
    omega_inv = np.linalg.inv(np.cov(psi))
    expected = omega_inv.sum(axis=1) / omega_inv.sum()
    effect, inf, weights, se = combine(None, att * scale, psi * scale, 60)
    np.testing.assert_allclose(weights, expected, rtol=1e-9)
    assert effect / scale == pytest.approx(expected @ att, rel=1e-9)
    assert se / scale == pytest.approx(np.sqrt(60 / omega_inv.sum()), rel=1e-9)
    np.testing.assert_allclose(inf / scale, expected @ psi, atol=1e-12)
