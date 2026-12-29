"""Tests for Phase 3 survey support: OLS-based standalone estimators.

Covers: StackedDiD, SunAbraham, BaconDecomposition, TripleDifference,
ContinuousDiD, EfficientDiD.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import DMLDiD, EfficientDiD, SurveyDesign, TripleDifference

# =============================================================================
# Shared Fixtures
# =============================================================================


@pytest.fixture
def staggered_survey_data():
    """Staggered treatment panel with survey design columns.

    60 units, 8 periods, 2 treatment cohorts (t=4, t=6), 20 never-treated.
    5 strata, 12 PSUs, FPC, and sampling weights included.
    """
    np.random.seed(42)
    n_units = 60
    n_periods = 8
    rows = []
    for unit in range(n_units):
        if unit < 20:
            ft = 4  # Early cohort
        elif unit < 40:
            ft = 6  # Late cohort
        else:
            ft = 0  # Never treated

        stratum = unit // 12  # 5 strata
        psu = unit // 5  # 12 PSUs
        fpc_val = 120.0  # Population per stratum
        wt = 1.0 + 0.3 * stratum

        for t in range(1, n_periods + 1):
            y = 10.0 + unit * 0.05 + t * 0.2
            if ft > 0 and t >= ft:
                y += 2.0  # Treatment effect
            y += np.random.normal(0, 0.5)

            rows.append(
                {
                    "unit": unit,
                    "time": t,
                    "first_treat": ft,
                    "outcome": y,
                    "weight": wt,
                    "stratum": stratum,
                    "psu": psu,
                    "fpc": fpc_val,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def ddd_survey_data():
    """Cross-sectional DDD data with survey columns."""
    np.random.seed(42)
    n = 400
    data = pd.DataFrame(
        {
            "outcome": np.random.randn(n) + 0.5,
            "group": np.random.choice([0, 1], n),
            "partition": np.random.choice([0, 1], n),
            "time": np.random.choice([0, 1], n),
            "weight": np.random.uniform(0.5, 2.0, n),
            "stratum": np.random.choice([1, 2, 3], n),
        }
    )
    # Add treatment effect for treated+eligible+post
    mask = (data["group"] == 1) & (data["partition"] == 1) & (data["time"] == 1)
    data.loc[mask, "outcome"] += 1.5
    return data


@pytest.fixture
def continuous_survey_data():
    """Panel data for continuous DiD with survey columns."""
    np.random.seed(42)
    n_u, n_t = 80, 4
    units = np.repeat(range(n_u), n_t)
    times = np.tile(range(1, n_t + 1), n_u)
    ft = np.repeat(np.where(np.arange(n_u) < 40, 3, 0), n_t)
    dose_per_unit = np.where(np.arange(n_u) < 40, np.random.uniform(0.5, 2.0, n_u), 0.0)
    dose = np.repeat(dose_per_unit, n_t)
    y = np.random.randn(len(units)) + 0.5 * dose * (times >= ft) * (ft > 0)
    w = np.repeat(np.random.uniform(0.5, 2.0, n_u), n_t)  # constant within unit
    strata = np.repeat(np.where(np.arange(n_u) < 40, 1, 2), n_t)

    return pd.DataFrame(
        {
            "unit": units,
            "time": times,
            "first_treat": ft,
            "dose": dose,
            "outcome": y,
            "weight": w,
            "stratum": strata,
        }
    )


# =============================================================================
# SunAbraham
# =============================================================================


class TestSunAbrahamSurvey:
    """Survey design support for SunAbraham."""

    def test_smoke_weights_only(self, staggered_survey_data):
        """SunAbraham runs with weights-only survey design."""
        from diff_diff import SunAbraham

        sd = SurveyDesign(weights="weight")
        est = SunAbraham()
        result = est.fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None

    def test_uniform_weights_match_unweighted(self, staggered_survey_data):
        """Uniform survey weights should match unweighted result."""
        from diff_diff import SunAbraham

        staggered_survey_data["uniform_w"] = 1.0
        sd = SurveyDesign(weights="uniform_w")

        r_unw = SunAbraham().fit(staggered_survey_data, "outcome", "unit", "time", "first_treat")
        r_w = SunAbraham().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert abs(r_unw.att - r_w.att) < 1e-10

    def test_survey_metadata_fields(self, staggered_survey_data):
        """survey_metadata has correct fields with full design."""
        from diff_diff import SunAbraham

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu", fpc="fpc", nest=True)
        result = SunAbraham().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        sm = result.survey_metadata
        assert sm is not None
        assert sm.weight_type == "pweight"
        assert sm.effective_n > 0
        assert sm.design_effect > 0
        assert sm.n_strata is not None
        assert sm.n_psu is not None

    def test_se_differs_with_design(self, staggered_survey_data):
        """SEs should differ between weights-only and full design."""
        from diff_diff import SunAbraham

        sd_w = SurveyDesign(weights="weight")
        sd_full = SurveyDesign(weights="weight", strata="stratum", psu="psu", fpc="fpc", nest=True)
        r_w = SunAbraham().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd_w,
        )
        r_full = SunAbraham().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd_full,
        )
        # ATTs should be the same (same weights)
        assert abs(r_w.att - r_full.att) < 1e-10
        # SEs should differ due to different variance estimators
        assert r_w.se != r_full.se

    def test_bootstrap_weights_only_uses_pairs(self, staggered_survey_data):
        """Bootstrap + weights-only survey uses pairs bootstrap (no Rao-Wu)."""
        from diff_diff import SunAbraham

        sd = SurveyDesign(weights="weight")
        result = SunAbraham(n_bootstrap=99, seed=42).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert result.bootstrap_results is not None
        assert result.bootstrap_results.weight_type == "pairs"
        assert result.bootstrap_results.n_bootstrap == 99
        assert np.isfinite(result.se)
        assert np.isfinite(result.att)

    def test_bootstrap_survey_strata_uses_rao_wu(self, staggered_survey_data):
        """Bootstrap + survey with strata/PSU uses Rao-Wu rescaled bootstrap."""
        from diff_diff import SunAbraham

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu", nest=True)
        result = SunAbraham(n_bootstrap=99, seed=42).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert result.bootstrap_results is not None
        assert result.bootstrap_results.weight_type == "rao_wu"
        assert result.bootstrap_results.n_bootstrap == 99
        assert np.isfinite(result.se)
        assert np.isfinite(result.att)
        # Event study effects should also have finite bootstrap SEs
        for e, eff in result.event_study_effects.items():
            assert np.isfinite(eff["se"]), f"Event study e={e} has non-finite SE"

    def test_summary_includes_survey(self, staggered_survey_data):
        """Summary output should include survey design section."""
        from diff_diff import SunAbraham

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = SunAbraham().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        summary = result.summary()
        assert "Survey Design" in summary
        assert "pweight" in summary

    def test_no_survey_metadata_is_none(self, staggered_survey_data):
        """Without survey, survey_metadata should be None."""
        from diff_diff import SunAbraham

        result = SunAbraham().fit(staggered_survey_data, "outcome", "unit", "time", "first_treat")
        assert result.survey_metadata is None


# =============================================================================
# StackedDiD
# =============================================================================


class TestStackedDiDSurvey:
    """Survey design support for StackedDiD."""

    def test_smoke_weights_only(self, staggered_survey_data):
        """StackedDiD runs with weights-only survey design."""
        from diff_diff import StackedDiD

        sd = SurveyDesign(weights="weight")
        result = StackedDiD().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None

    def test_survey_metadata_present(self, staggered_survey_data):
        """survey_metadata populated with full design."""
        from diff_diff import StackedDiD

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = StackedDiD().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert result.survey_metadata is not None
        assert result.survey_metadata.weight_type == "pweight"

    def test_q_weight_composition(self, staggered_survey_data):
        """Survey weights should change results vs unweighted."""
        from diff_diff import StackedDiD

        r_unw = StackedDiD().fit(staggered_survey_data, "outcome", "unit", "time", "first_treat")
        sd = SurveyDesign(weights="weight")
        r_w = StackedDiD().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        # ATT should differ (non-uniform weights)
        assert r_unw.att != r_w.att

    def test_summary_includes_survey(self, staggered_survey_data):
        """Summary includes survey design section."""
        from diff_diff import StackedDiD

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = StackedDiD().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert "Survey Design" in result.summary()

    def test_fweight_rejected(self, staggered_survey_data):
        """StackedDiD should reject fweight since Q-weight composition breaks it."""
        from diff_diff import StackedDiD

        sd = SurveyDesign(weights="weight", weight_type="fweight")
        with pytest.raises(ValueError, match="fweight"):
            StackedDiD().fit(
                staggered_survey_data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                survey_design=sd,
            )

    def test_aweight_rejected(self, staggered_survey_data):
        """StackedDiD should reject aweight since Q-weight composition breaks it."""
        from diff_diff import StackedDiD

        sd = SurveyDesign(weights="weight", weight_type="aweight")
        with pytest.raises(ValueError, match="aweight"):
            StackedDiD().fit(
                staggered_survey_data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                survey_design=sd,
            )


# =============================================================================
# BaconDecomposition
# =============================================================================


class TestBaconDecompositionSurvey:
    """Survey design support for BaconDecomposition."""

    def test_smoke_weights_only(self, staggered_survey_data):
        """BaconDecomposition runs with weights-only survey design."""
        from diff_diff import BaconDecomposition

        sd = SurveyDesign(weights="weight")
        result = BaconDecomposition().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.twfe_estimate)
        assert len(result.comparisons) > 0
        assert result.survey_metadata is not None

    def test_weighted_changes_twfe(self, staggered_survey_data):
        """Survey weights should change TWFE estimate."""
        from diff_diff import BaconDecomposition

        r_unw = BaconDecomposition().fit(
            staggered_survey_data, "outcome", "unit", "time", "first_treat"
        )
        sd = SurveyDesign(weights="weight")
        r_w = BaconDecomposition().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert r_unw.twfe_estimate != r_w.twfe_estimate

    def test_summary_includes_survey(self, staggered_survey_data):
        """Summary includes survey design section."""
        from diff_diff import BaconDecomposition

        sd = SurveyDesign(weights="weight")
        result = BaconDecomposition().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert "Survey Design" in result.summary()

    def test_exact_weights_survey_weighted(self, staggered_survey_data):
        """BaconDecomposition exact weights should use survey-weighted shares."""
        from diff_diff import BaconDecomposition

        sd = SurveyDesign(weights="weight")
        r = BaconDecomposition(weights="exact").fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(r.twfe_estimate)
        # Exact weights should still produce valid comparisons
        assert len(r.comparisons) > 0
        for comp in r.comparisons:
            assert np.isfinite(comp.weight)
        # With non-uniform weights, exact weights should differ from
        # approximate weights (approximate uses n_k*(1-n_k)*Var(D))
        r_approx = BaconDecomposition(weights="approximate").fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        # At least one comparison weight should differ
        exact_weights = {(c.treated_group, c.control_group): c.weight for c in r.comparisons}
        approx_weights = {
            (c.treated_group, c.control_group): c.weight for c in r_approx.comparisons
        }
        common_keys = set(exact_weights) & set(approx_weights)
        assert len(common_keys) > 0
        diffs = [abs(exact_weights[k] - approx_weights[k]) for k in common_keys]
        assert max(diffs) > 1e-10, "Exact and approximate weights should differ"


# =============================================================================
# TripleDifference
# =============================================================================


class TestTripleDifferenceSurvey:
    """Survey design support for TripleDifference (reg method only)."""

    def test_smoke_reg_method(self, ddd_survey_data):
        """TripleDifference reg method runs with survey design."""
        from diff_diff import TripleDifference

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = TripleDifference(estimation_method="reg").fit(
            ddd_survey_data,
            "outcome",
            "group",
            "partition",
            "time",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None

    def test_ipw_survey_works(self, ddd_survey_data):
        """IPW + survey now works (unblocked by weighted solve_logit in Phase 4)."""
        from diff_diff import TripleDifference

        sd = SurveyDesign(weights="weight")
        result = TripleDifference(estimation_method="ipw").fit(
            ddd_survey_data,
            "outcome",
            "group",
            "partition",
            "time",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)

    def test_dr_survey_works(self, ddd_survey_data):
        """DR + survey now works (unblocked by weighted solve_logit in Phase 4)."""
        from diff_diff import TripleDifference

        sd = SurveyDesign(weights="weight")
        result = TripleDifference(estimation_method="dr").fit(
            ddd_survey_data,
            "outcome",
            "group",
            "partition",
            "time",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)

    def test_weighted_changes_att(self, ddd_survey_data):
        """Survey weights should change ATT."""
        from diff_diff import TripleDifference

        r_unw = TripleDifference(estimation_method="reg").fit(
            ddd_survey_data, "outcome", "group", "partition", "time"
        )
        sd = SurveyDesign(weights="weight")
        r_w = TripleDifference(estimation_method="reg").fit(
            ddd_survey_data,
            "outcome",
            "group",
            "partition",
            "time",
            survey_design=sd,
        )
        assert r_unw.att != r_w.att

    def test_survey_metadata_in_to_dict(self, ddd_survey_data):
        """to_dict() includes survey metadata fields."""
        from diff_diff import TripleDifference

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = TripleDifference(estimation_method="reg").fit(
            ddd_survey_data,
            "outcome",
            "group",
            "partition",
            "time",
            survey_design=sd,
        )
        d = result.to_dict()
        assert "weight_type" in d
        assert "effective_n" in d
        assert "design_effect" in d

    def test_summary_includes_survey(self, ddd_survey_data):
        """Summary includes survey design section."""
        from diff_diff import TripleDifference

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = TripleDifference(estimation_method="reg").fit(
            ddd_survey_data,
            "outcome",
            "group",
            "partition",
            "time",
            survey_design=sd,
        )
        assert "Survey Design" in result.summary()

    def test_reg_with_covariates_survey(self, ddd_survey_data):
        """TripleDifference reg method works with covariates + survey."""
        from diff_diff import TripleDifference

        # Add a covariate that affects the outcome
        ddd_survey_data["x1"] = np.random.randn(len(ddd_survey_data)) * 0.5
        ddd_survey_data["outcome"] += 0.3 * ddd_survey_data["x1"]
        sd = SurveyDesign(weights="weight", strata="stratum")
        result = TripleDifference(estimation_method="reg").fit(
            ddd_survey_data,
            "outcome",
            "group",
            "partition",
            "time",
            covariates=["x1"],
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None
        # Survey df should be used for inference
        assert result.survey_metadata.df_survey is not None


# =============================================================================
# ContinuousDiD
# =============================================================================


class TestContinuousDiDSurvey:
    """Survey design support for ContinuousDiD."""

    def test_smoke_weights_only(self, continuous_survey_data):
        """ContinuousDiD runs with survey design (analytical SEs)."""
        from diff_diff import ContinuousDiD

        sd = SurveyDesign(weights="weight")
        result = ContinuousDiD(n_bootstrap=0).fit(
            continuous_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            "dose",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert result.survey_metadata is not None

    def test_bootstrap_survey_supported(self, continuous_survey_data):
        """Bootstrap + survey now works via PSU-level multiplier bootstrap."""
        from diff_diff import ContinuousDiD

        sd = SurveyDesign(weights="weight")
        result = ContinuousDiD(n_bootstrap=30, seed=42).fit(
            continuous_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            "dose",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)

    def test_summary_includes_survey(self, continuous_survey_data):
        """Summary includes survey design section."""
        from diff_diff import ContinuousDiD

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = ContinuousDiD(n_bootstrap=0).fit(
            continuous_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            "dose",
            survey_design=sd,
        )
        assert "Survey Design" in result.summary()


# =============================================================================
# EfficientDiD
# =============================================================================


class TestEfficientDiDSurvey:
    """Survey design support for EfficientDiD."""

    def test_smoke_weights_only(self, staggered_survey_data):
        """EfficientDiD runs with weights-only survey design."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        result = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None

    def test_bootstrap_survey_supported(self, staggered_survey_data):
        """Bootstrap + survey now works via PSU-level multiplier bootstrap."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        result = EfficientDiD(n_bootstrap=30, seed=42).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)

    def test_covariates_survey_works(self, staggered_survey_data):
        """Covariates + survey should produce finite results via DR path."""
        from diff_diff import EfficientDiD

        # Add a time-invariant covariate
        np.random.seed(123)
        unit_vals = {u: np.random.randn() for u in staggered_survey_data["unit"].unique()}
        staggered_survey_data["x1"] = staggered_survey_data["unit"].map(unit_vals)
        sd = SurveyDesign(weights="weight")
        result = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.se > 0
        assert result.estimation_path == "dr"
        assert result.survey_metadata is not None

    def test_survey_metadata_fields(self, staggered_survey_data):
        """survey_metadata has correct fields."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        sm = result.survey_metadata
        assert sm is not None
        assert sm.weight_type == "pweight"
        assert sm.effective_n > 0

    def test_summary_includes_survey(self, staggered_survey_data):
        """Summary includes survey design section."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert "Survey Design" in result.summary()

    def test_no_survey_metadata_is_none(self, staggered_survey_data):
        """Without survey, survey_metadata should be None."""
        from diff_diff import EfficientDiD

        result = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data, "outcome", "unit", "time", "first_treat"
        )
        assert result.survey_metadata is None

    def test_survey_event_study_aggregation(self, staggered_survey_data):
        """EfficientDiD survey with aggregate='event_study' produces finite results."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        result = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        es = result.aggregate("event_study")
        assert es is not None
        for att, se in zip(es.att, es.se):
            assert np.isfinite(att)
            assert np.isfinite(se)
            assert se > 0

    def test_survey_group_aggregation(self, staggered_survey_data):
        """EfficientDiD survey with aggregate='group' produces finite results."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        result = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        grp = result.aggregate("group")
        assert grp is not None
        for att, se in zip(grp.att, grp.se):
            assert np.isfinite(att)
            assert np.isfinite(se)

    def test_survey_all_aggregation(self, staggered_survey_data):
        """EfficientDiD survey with aggregate='all' produces finite results."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        result = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert result.aggregate("event_study") is not None
        assert result.aggregate("group") is not None
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)


# =============================================================================
# EfficientDiD Covariates + Survey
# =============================================================================


class TestEfficientDiDCovSurvey:
    """Survey design support for EfficientDiD covariates (DR) path."""

    @pytest.fixture
    def cov_survey_data(self):
        """Staggered panel with time-invariant covariates and survey columns."""
        np.random.seed(42)
        n_units = 60
        n_periods = 8
        rows = []
        # Assign a time-invariant covariate per unit
        unit_x1 = {u: np.random.randn() for u in range(n_units)}
        for unit in range(n_units):
            if unit < 20:
                ft = 4
            elif unit < 40:
                ft = 6
            else:
                ft = 0

            stratum = unit // 12
            psu = unit // 5
            fpc_val = 120.0
            wt = 1.0 + 0.3 * stratum

            for t in range(1, n_periods + 1):
                y = 10.0 + unit * 0.05 + t * 0.2 + 0.5 * unit_x1[unit]
                if ft > 0 and t >= ft:
                    y += 2.0
                y += np.random.normal(0, 0.5)

                rows.append(
                    {
                        "unit": unit,
                        "time": t,
                        "first_treat": ft,
                        "outcome": y,
                        "weight": wt,
                        "stratum": stratum,
                        "psu": psu,
                        "fpc": fpc_val,
                        "x1": unit_x1[unit],
                    }
                )
        return pd.DataFrame(rows)

    def test_uniform_weight_equivalence(self, cov_survey_data):
        """Covariates + uniform survey weights ≈ covariates without survey."""
        from diff_diff import EfficientDiD

        # Set all weights to 1.0
        cov_survey_data["weight"] = 1.0
        sd = SurveyDesign(weights="weight")

        result_survey = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        result_nosurv = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
        )
        assert result_survey.estimation_path == "dr"
        assert result_nosurv.estimation_path == "dr"
        np.testing.assert_allclose(result_survey.att, result_nosurv.att, atol=1e-8)

    def test_scale_invariance(self, cov_survey_data):
        """Multiplying all weights by a constant doesn't change ATT."""
        from diff_diff import EfficientDiD

        sd1 = SurveyDesign(weights="weight")
        result1 = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd1,
        )

        cov_survey_data["weight_scaled"] = cov_survey_data["weight"] * 5.0
        sd2 = SurveyDesign(weights="weight_scaled")
        result2 = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd2,
        )
        np.testing.assert_allclose(result1.att, result2.att, atol=1e-8)

    def test_nontrivial_weight_effect(self, cov_survey_data):
        """Heterogeneous weights produce different ATT from unweighted."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        result_survey = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        result_nosurv = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
        )
        # Non-uniform weights (1.0 + 0.3*stratum) should produce different ATT
        assert abs(result_survey.att - result_nosurv.att) > 1e-6

    def test_full_design_smoke(self, cov_survey_data):
        """Strata + PSU + FPC + covariates produces finite results."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(
            weights="weight",
            strata="stratum",
            psu="psu",
            fpc="fpc",
            nest=True,
        )
        result = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.se > 0
        assert result.estimation_path == "dr"

    def test_aggregation_with_survey(self, cov_survey_data):
        """Event study and group aggregation work with covariates + survey."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        result = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        es = result.aggregate("event_study")
        grp = result.aggregate("group")
        assert es is not None
        assert grp is not None
        for att, se in zip(es.att, es.se):
            assert np.isfinite(att)
            assert np.isfinite(se)
        for att, se in zip(grp.att, grp.se):
            assert np.isfinite(att)
            assert np.isfinite(se)

    def test_bootstrap_covariates_survey(self, cov_survey_data):
        """Bootstrap + covariates + survey produces finite results."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        result = EfficientDiD(n_bootstrap=30, seed=42).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.se > 0

    def test_analytical_se_differs_from_unweighted(self, cov_survey_data):
        """Survey analytical SE should differ from unweighted SE."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        result_survey = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        result_nosurv = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
        )
        # Non-uniform weights (1.0 + 0.3*stratum) should produce different SEs
        assert result_survey.se != result_nosurv.se
        assert np.isfinite(result_survey.se)
        assert result_survey.se > 0

    def test_bootstrap_se_in_ballpark_of_analytical(self, cov_survey_data):
        """Bootstrap SE should be in same ballpark as analytical SE."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        result_analytical = EfficientDiD(n_bootstrap=0).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        result_boot = EfficientDiD(n_bootstrap=199, seed=42).fit(
            cov_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        ratio = result_boot.se / result_analytical.se
        assert 0.3 < ratio < 3.0, f"Bootstrap/analytical SE ratio {ratio:.2f} outside [0.3, 3.0]"

    def test_zero_weight_cohort_skipped(self, cov_survey_data):
        """Zero-weight treated cohort should be skipped with a warning."""
        from diff_diff import EfficientDiD

        # Set early cohort (first_treat=4) weights to exactly zero
        cov_survey_data = cov_survey_data.copy()
        cov_survey_data.loc[cov_survey_data["first_treat"] == 4, "weight"] = 0.0
        sd = SurveyDesign(weights="weight")
        with pytest.warns(UserWarning, match="zero survey weight"):
            result = EfficientDiD(n_bootstrap=0).fit(
                cov_survey_data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                covariates=["x1"],
                survey_design=sd,
            )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)

    def test_zero_weight_never_treated_raises(self, cov_survey_data):
        """Zero-weight never-treated group should raise ValueError (DR path)."""
        from diff_diff import EfficientDiD

        cov_survey_data = cov_survey_data.copy()
        cov_survey_data.loc[cov_survey_data["first_treat"] == 0, "weight"] = 0.0
        sd = SurveyDesign(weights="weight")
        with pytest.raises(ValueError, match="zero survey weight"):
            EfficientDiD(n_bootstrap=0).fit(
                cov_survey_data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                covariates=["x1"],
                survey_design=sd,
            )

    def test_zero_weight_never_treated_nocov_raises(self, cov_survey_data):
        """Zero-weight never-treated group should raise ValueError (nocov path)."""
        from diff_diff import EfficientDiD

        cov_survey_data = cov_survey_data.copy()
        cov_survey_data.loc[cov_survey_data["first_treat"] == 0, "weight"] = 0.0
        sd = SurveyDesign(weights="weight")
        with pytest.raises(ValueError, match="zero survey weight"):
            EfficientDiD(n_bootstrap=0).fit(
                cov_survey_data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                survey_design=sd,
            )

    def test_replicate_weight_aggregation(self):
        """Replicate-weight aggregation SEs use compute_replicate_if_variance."""
        from diff_diff import EfficientDiD

        # Reuse the fixture from test_survey_phase6
        np.random.seed(42)
        n_units, n_periods, n_rep = 60, 6, 15
        # Generate per-unit replicate weights (constant within unit across time)
        unit_repwts = {}
        for unit in range(n_units):
            wt = 1.0 + 0.3 * (unit % 5)
            unit_repwts[unit] = {
                f"repwt_{r}": wt * (0.5 + np.random.random()) for r in range(n_rep)
            }
        rows = []
        for unit in range(n_units):
            ft = 3 if unit < 20 else (5 if unit < 40 else 0)
            wt = 1.0 + 0.3 * (unit % 5)
            x1 = np.random.randn()
            for t in range(1, n_periods + 1):
                y = 10.0 + unit * 0.05 + t * 0.2 + 0.5 * x1
                if ft > 0 and t >= ft:
                    y += 2.0
                y += np.random.normal(0, 0.5)
                row = {
                    "unit": unit,
                    "time": t,
                    "first_treat": ft,
                    "outcome": y,
                    "weight": wt,
                    "x1": x1,
                }
                row.update(unit_repwts[unit])
                rows.append(row)
        import pandas as pd

        data = pd.DataFrame(rows)
        rep_cols = [f"repwt_{r}" for r in range(n_rep)]

        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        result = EfficientDiD(n_bootstrap=0).fit(
            data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.se > 0
        es = result.aggregate("event_study")
        assert es is not None
        for att, se in zip(es.att, es.se):
            assert np.isfinite(att)
            assert np.isfinite(se)
            assert se > 0


# =============================================================================
# Scale Invariance (applies to all estimators)
# =============================================================================


class TestScaleInvariance:
    """Multiplying all survey weights by a constant should not change ATT or SE."""

    def test_sun_abraham_scale_invariance(self, staggered_survey_data):
        from diff_diff import SunAbraham

        sd1 = SurveyDesign(weights="weight")
        r1 = SunAbraham().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd1,
        )

        staggered_survey_data["weight_x10"] = staggered_survey_data["weight"] * 10.0
        sd2 = SurveyDesign(weights="weight_x10")
        r2 = SunAbraham().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd2,
        )

        assert abs(r1.att - r2.att) < 1e-10
        assert abs(r1.se - r2.se) < 1e-8

    def test_efficient_did_scale_invariance(self, staggered_survey_data):
        from diff_diff import EfficientDiD

        sd1 = SurveyDesign(weights="weight")
        r1 = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd1,
        )

        staggered_survey_data["weight_x10"] = staggered_survey_data["weight"] * 10.0
        sd2 = SurveyDesign(weights="weight_x10")
        r2 = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd2,
        )

        assert abs(r1.att - r2.att) < 1e-10
        assert abs(r1.se - r2.se) < 1e-8

    def test_triple_diff_scale_invariance(self, ddd_survey_data):
        from diff_diff import TripleDifference

        sd1 = SurveyDesign(weights="weight")
        r1 = TripleDifference(estimation_method="reg").fit(
            ddd_survey_data,
            "outcome",
            "group",
            "partition",
            "time",
            survey_design=sd1,
        )
        ddd_survey_data["weight_x10"] = ddd_survey_data["weight"] * 10.0
        sd2 = SurveyDesign(weights="weight_x10")
        r2 = TripleDifference(estimation_method="reg").fit(
            ddd_survey_data,
            "outcome",
            "group",
            "partition",
            "time",
            survey_design=sd2,
        )
        assert abs(r1.att - r2.att) < 1e-10
        assert abs(r1.se - r2.se) < 1e-8

    def test_sun_abraham_sub_unit_weight_scale_invariance(self, staggered_survey_data):
        """SunAbraham overall ATT should be invariant to sub-1 weight rescaling."""
        from diff_diff import SunAbraham

        sd1 = SurveyDesign(weights="weight")
        r1 = SunAbraham().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd1,
        )

        # Scale weights to be < 1 (e.g., 0.01x)
        staggered_survey_data["weight_tiny"] = staggered_survey_data["weight"] * 0.01
        sd2 = SurveyDesign(weights="weight_tiny")
        r2 = SunAbraham().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd2,
        )

        assert abs(r1.att - r2.att) < 1e-10
        assert abs(r1.se - r2.se) < 1e-8


# =============================================================================
# Regression Tests (PR #226 review feedback)
# =============================================================================


class TestReviewRegressions:
    """Targeted tests for issues found in PR #226 review."""

    def test_stacked_did_no_weight_survey(self, staggered_survey_data):
        """StackedDiD should handle SurveyDesign without weights column."""
        from diff_diff import StackedDiD

        sd = SurveyDesign(strata="stratum")  # No weights
        result = StackedDiD().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert result.survey_metadata is not None

    def test_triple_diff_survey_df(self, ddd_survey_data):
        """TripleDifference should use survey df for p-values when survey active."""
        from diff_diff import TripleDifference

        sd = SurveyDesign(weights="weight", strata="stratum")
        r_survey = TripleDifference(estimation_method="reg").fit(
            ddd_survey_data,
            "outcome",
            "group",
            "partition",
            "time",
            survey_design=sd,
        )
        r_nosurv = TripleDifference(estimation_method="reg").fit(
            ddd_survey_data, "outcome", "group", "partition", "time"
        )
        # P-values should differ (different df)
        if np.isfinite(r_survey.p_value) and np.isfinite(r_nosurv.p_value):
            assert r_survey.p_value != r_nosurv.p_value

    def test_efficient_did_weights_only_se(self, staggered_survey_data):
        """EfficientDiD weights-only survey SE should be reasonable (not tiny)."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight")
        r = EfficientDiD(n_bootstrap=0).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(r.se)
        assert r.se > 0
        assert r.se > 0.01  # Not artificially tiny

    def test_continuous_did_eventstudy_survey(self, continuous_survey_data):
        """The post-fit event-study aggregation works with a survey design
        (the survey arms are pinned in tests/test_aggregate_contract.py)."""
        from diff_diff import ContinuousDiD

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = ContinuousDiD(n_bootstrap=0).fit(
            continuous_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            "dose",
            survey_design=sd,
        )
        assert result.event_study_effects is None  # analytic fit: post-fit route only
        assert result.survey_metadata is not None
        es = result.aggregate("event_study")
        assert len(es.event_time) > 0
        for e, att, se, ref in zip(es.event_time, es.att, es.se, es.is_reference):
            if not ref and np.isfinite(att):
                assert np.isfinite(se), f"Non-finite SE for e={e}"

    def test_within_unit_varying_weights_rejected(self):
        """Time-varying survey weights within units should be rejected."""
        from diff_diff import ContinuousDiD

        np.random.seed(42)
        n_u, n_t = 20, 4
        data = pd.DataFrame(
            {
                "unit": np.repeat(range(n_u), n_t),
                "time": np.tile(range(1, n_t + 1), n_u),
                "first_treat": np.repeat(np.where(np.arange(n_u) < 10, 3, 0), n_t),
                "dose": np.repeat(np.where(np.arange(n_u) < 10, 1.0, 0.0), n_t),
                "outcome": np.random.randn(n_u * n_t),
                "w": np.random.uniform(0.5, 2.0, n_u * n_t),
            }
        )
        sd = SurveyDesign(weights="w")
        with pytest.raises(ValueError, match="varies within units"):
            ContinuousDiD(n_bootstrap=0).fit(
                data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                "dose",
                survey_design=sd,
            )

    def test_within_unit_varying_strata_rejected(self):
        """Time-varying strata within units should be rejected."""
        from diff_diff import EfficientDiD

        np.random.seed(42)
        n_u, n_t = 20, 4
        data = pd.DataFrame(
            {
                "unit": np.repeat(range(n_u), n_t),
                "time": np.tile(range(1, n_t + 1), n_u),
                "first_treat": np.repeat(np.where(np.arange(n_u) < 10, 3, 0), n_t),
                "outcome": np.random.randn(n_u * n_t),
                "w": np.repeat(np.ones(n_u), n_t),
                "strat": np.tile([1, 2, 1, 2], n_u),
            }
        )
        sd = SurveyDesign(weights="w", strata="strat")
        with pytest.raises(ValueError, match="varies within units"):
            EfficientDiD(n_bootstrap=0).fit(
                data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                survey_design=sd,
            )

    def test_bacon_exact_varying_weights_rejected(self):
        """BaconDecomposition exact weights should reject time-varying survey weights."""
        from diff_diff import BaconDecomposition

        np.random.seed(42)
        n_u, n_t = 20, 4
        data = pd.DataFrame(
            {
                "unit": np.repeat(range(n_u), n_t),
                "time": np.tile(range(1, n_t + 1), n_u),
                "first_treat": np.repeat(np.where(np.arange(n_u) < 10, 3, 0), n_t),
                "outcome": np.random.randn(n_u * n_t),
                # Time-varying weights (different per period)
                "w": np.random.uniform(0.5, 2.0, n_u * n_t),
            }
        )
        sd = SurveyDesign(weights="w")
        with pytest.raises(ValueError, match="varies within units"):
            BaconDecomposition(weights="exact").fit(
                data, "outcome", "unit", "time", "first_treat", survey_design=sd
            )

    def test_sun_abraham_survey_df_regression(self, staggered_survey_data):
        """SunAbraham survey inference should use survey df, not normal approx."""
        from diff_diff import SunAbraham

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu", fpc="fpc", nest=True)
        result = SunAbraham().fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        sm = result.survey_metadata
        assert sm is not None
        assert sm.df_survey is not None
        # Overall p-value should use t-distribution (survey df), not normal
        # Recompute with normal approx and verify they differ
        from diff_diff.utils import safe_inference

        _, p_normal, _ = safe_inference(result.att, result.se, alpha=0.05, df=None)
        _, p_survey, _ = safe_inference(result.att, result.se, alpha=0.05, df=sm.df_survey)
        # With small survey df, t-dist p-value > normal p-value
        if np.isfinite(result.p_value) and np.isfinite(p_normal):
            assert result.p_value == pytest.approx(p_survey, rel=1e-10)

    def test_continuous_did_dose_response_survey_pvalue(self, continuous_survey_data):
        """DoseResponseCurve.to_dataframe() p-values should use survey df."""
        from diff_diff import ContinuousDiD
        from diff_diff.utils import safe_inference

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = ContinuousDiD(n_bootstrap=0).fit(
            continuous_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            "dose",
            survey_design=sd,
        )
        sm = result.survey_metadata
        assert sm is not None
        assert sm.df_survey is not None
        # Check that dose-response curve carries survey df
        assert result.dose_response_att.df_survey == sm.df_survey
        # Check exported p-values use survey df, not normal approx
        att_df = result.dose_response_att.to_dataframe()
        for i in range(min(3, len(att_df))):
            row = att_df.iloc[i]
            if np.isfinite(row["effect"]) and np.isfinite(row["se"]) and row["se"] > 0:
                _, expected_p, _ = safe_inference(row["effect"], row["se"], df=sm.df_survey)
                assert row["p_value"] == pytest.approx(expected_p, rel=1e-10)


# =============================================================================
# Survey Edge Case Coverage Gaps
# =============================================================================


class TestSurveyEdgeCases:
    """Tests for FPC census, single-PSU NaN, and full-design bootstrap."""

    def test_fpc_census_zero_variance_stacked(self, staggered_survey_data):
        """When FPC == n_PSU (full census), sampling variance should be ~0."""
        from diff_diff import StackedDiD

        data = staggered_survey_data.copy()
        # Set FPC = n_PSU per stratum (census)
        for h in data["stratum"].unique():
            mask = data["stratum"] == h
            n_psu_h = data.loc[mask, "psu"].nunique()
            data.loc[mask, "fpc"] = float(n_psu_h)

        sd = SurveyDesign(
            weights="weight",
            strata="stratum",
            psu="psu",
            fpc="fpc",
            nest=True,
        )
        result = StackedDiD().fit(
            data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert result.se == pytest.approx(0.0, abs=1e-10)

    def test_single_psu_lonely_remove_nan_se(self, staggered_survey_data):
        """All strata with 1 PSU + lonely_psu='remove' -> NaN SE."""
        from diff_diff import SunAbraham

        data = staggered_survey_data.copy()
        # Force all units into a single PSU per stratum
        data["single_psu"] = data["stratum"]

        sd = SurveyDesign(
            weights="weight",
            strata="stratum",
            psu="single_psu",
            lonely_psu="remove",
        )
        with pytest.warns(UserWarning, match="only 1 PSU"):
            result = SunAbraham().fit(
                data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                survey_design=sd,
            )
        # All strata removed -> NaN SE
        assert np.isnan(result.se)

    def test_full_design_bootstrap_continuous_did(self, staggered_survey_data):
        """Bootstrap with strata survey design works for ContinuousDiD."""
        from diff_diff import ContinuousDiD

        data = staggered_survey_data.copy()
        # Add dose column
        data["dose"] = np.where(data["first_treat"] > 0, 1.0 + 0.5 * data["unit"] % 3, 0.0)

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = ContinuousDiD(n_bootstrap=30, seed=42).fit(
            data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            "dose",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None

    def test_full_design_bootstrap_efficient_did(self, staggered_survey_data):
        """Bootstrap with strata survey design works for EfficientDiD."""
        from diff_diff import EfficientDiD

        sd = SurveyDesign(weights="weight", strata="stratum")
        result = EfficientDiD(n_bootstrap=30, seed=42).fit(
            staggered_survey_data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None


# =============================================================================
# Overlap Warnings and Rows of Weight Zero
# =============================================================================


class TestOverlapWarningsIgnoreZeroWeights:
    """Rows of weight zero do not count in the propensity score warnings (#1306)."""

    @staticmethod
    def _messages(fit):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fit()
        text = [str(c.message) for c in caught]
        return result, [m for m in text if "overlap" in m or "will be trimmed" in m]

    @staticmethod
    def _cross_section():
        rng = np.random.default_rng(0)
        n = 1500
        g, p, t = (rng.integers(0, 2, n) for _ in range(3))
        x = 0.3 * rng.normal(size=n)
        y = x + g * p * t + 0.3 * rng.normal(size=n)
        w = np.r_[np.zeros(200), np.ones(n - 200)]
        return pd.DataFrame({"y": y, "g": g, "p": p, "t": t, "x": x, "w": w})

    @staticmethod
    def _panel():
        rng = np.random.default_rng(0)
        n = 400
        unit = np.arange(n)
        d = pd.DataFrame(
            {
                "unit": unit,
                "first": np.where(unit % 2 == 1, 3, 0),
                "part": (unit // 2) % 2,
                "x": 0.3 * rng.normal(size=n),
                "w": (unit >= 80).astype(float),
            }
        )
        d = d.merge(pd.DataFrame({"time": [1, 2, 3]}), how="cross")
        effect = (d["first"] == 3) & (d["time"] == 3) & (d["part"] == 1)
        d["y"] = d["x"] * d["time"] + effect + 0.3 * rng.normal(size=len(d))
        return d

    @staticmethod
    def _fit_ddd(d, method="ipw"):
        return TripleDifference(estimation_method=method).fit(
            d, "y", "g", "p", "t", covariates=["x"], survey_design=SurveyDesign(weights="w")
        )

    @classmethod
    def _fit_panel(cls, name, d):
        kwargs = {
            "outcome": "y",
            "unit": "unit",
            "time": "time",
            "first_treat": "first",
            "covariates": ["x"],
            "survey_design": SurveyDesign(weights="w"),
        }
        if name == "TripleDifference":
            return TripleDifference(estimation_method="ipw").fit(d, partition="part", **kwargs)
        if name == "EfficientDiD":
            return EfficientDiD().fit(d, **kwargs)
        if name == "DMLDiD-rcs":
            d = d.assign(unit=np.arange(len(d)))
        return DMLDiD(n_folds=2, seed=1, panel=name == "DMLDiD").fit(d, **kwargs)

    @pytest.mark.parametrize("method", ["ipw", "dr"])
    def test_ddd_missing_value_code_outside_subpopulation(self, method):
        d = self._cross_section()
        expected, clean = self._messages(lambda: self._fit_ddd(d, method))
        d.loc[d["w"] == 0, "x"] = -999.0
        result, coded = self._messages(lambda: self._fit_ddd(d, method))
        assert clean == coded == []
        np.testing.assert_allclose([result.att, result.se], [expected.att, expected.se])

    def test_ddd_zero_weight_rows_do_not_hide_poor_overlap(self):
        """The share is taken among the rows of positive weight, denominator included."""
        d = self._cross_section().query("w > 0")
        both = (d["g"] == 1) & (d["p"] == 1)
        d.loc[both & (np.arange(len(d)) % 3 == 0), "x"] += 20.0
        _, expected = self._messages(lambda: self._fit_ddd(d))
        assert len(expected) == 1 and "Poor propensity score overlap" in expected[0]
        padding = pd.concat([d[~both]] * 20).assign(w=0.0, x=0.0)
        padded = pd.concat([d, padding], ignore_index=True)
        _, messages = self._messages(lambda: self._fit_ddd(padded))
        assert messages == expected

    @pytest.mark.parametrize("method", ["ipw", "dr"])
    @pytest.mark.parametrize("n_treated, padded, poor", [(50, False, False), (10, True, True)])
    def test_ddd_without_covariates(self, method, n_treated, padded, poor):
        """Rows of weight zero decide neither the warning nor the estimate."""
        rng = np.random.default_rng(0)
        cells = pd.DataFrame(np.indices((2, 2, 2)).reshape(3, -1).T, columns=["g", "p", "t"])
        both = (cells["g"] == 1) & (cells["p"] == 1)
        d = cells.loc[cells.index.repeat(np.where(both, n_treated, 1500 if poor else 50))]
        d = d.assign(w=1.0, y=lambda x: x["g"] * x["p"] * x["t"] + rng.normal(size=len(x)))
        # In a balanced sample pad the comparisons, in a poor one the treated subgroup
        padding = cells.loc[cells.index.repeat(np.where(both == padded, 5000, 0))]
        full = pd.concat([d, padding.assign(w=0.0, y=9.0)], ignore_index=True)

        def fit(data):
            return TripleDifference(estimation_method=method).fit(
                data, "y", "g", "p", "t", survey_design=SurveyDesign(weights="w")
            )

        expected, clean = self._messages(lambda: fit(d))
        result, messages = self._messages(lambda: fit(full))
        assert len(clean) == poor and messages == clean
        np.testing.assert_allclose(result.att, expected.att)

    @pytest.mark.parametrize("name", ["TripleDifference", "EfficientDiD", "DMLDiD", "DMLDiD-rcs"])
    def test_panel_estimators(self, name):
        d = self._panel()
        expected, clean = self._messages(lambda: self._fit_panel(name, d))
        d.loc[d["w"] == 0, "x"] = -999.0
        result, coded = self._messages(lambda: self._fit_panel(name, d))
        assert clean == coded == []
        np.testing.assert_allclose([result.att, result.se], [expected.att, expected.se])
        if name.startswith("DMLDiD"):
            counts = [c["n_clipped_ps"] for c in result.cross_fit_diagnostics.values()]
            assert counts and set(counts) == {0}

    @pytest.mark.parametrize("name", ["TripleDifference", "EfficientDiD", "DMLDiD", "DMLDiD-rcs"])
    def test_positive_weight_rows_still_warn(self, name):
        d = self._panel()
        extreme = (d["w"] > 0) & (d["unit"] % 8 == 7)  # treated units far from every control
        d.loc[extreme, "x"] = 50.0
        _, messages = self._messages(lambda: self._fit_panel(name, d))
        assert messages
        assert all(" of 400 " not in m for m in messages)  # the 80 units of weight 0
