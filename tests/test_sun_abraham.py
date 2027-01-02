"""
Tests for Sun-Abraham interaction-weighted estimator.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from legacy_surface import es_dict
from scipy import stats

from diff_diff.results_base import EVENT_STUDY_SCHEMA
from diff_diff.sun_abraham import SunAbraham, SunAbrahamResults
from tests.conftest import assert_nan_inference
from tests.helpers.ragged_panel import ragged


def generate_staggered_data(
    n_units: int = 100,
    n_periods: int = 10,
    n_cohorts: int = 3,
    treatment_effect: float = 2.0,
    never_treated_frac: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic staggered adoption data."""
    np.random.seed(seed)

    # Generate unit and time identifiers
    units = np.repeat(np.arange(n_units), n_periods)
    times = np.tile(np.arange(n_periods), n_units)

    # Assign treatment cohorts
    n_never = int(n_units * never_treated_frac)
    n_treated = n_units - n_never

    # Treatment periods start from period 3 onwards
    cohort_periods = np.linspace(3, n_periods - 2, n_cohorts).astype(int)

    first_treat = np.zeros(n_units)
    if n_treated > 0:
        cohort_assignments = np.random.choice(len(cohort_periods), size=n_treated)
        first_treat[n_never:] = cohort_periods[cohort_assignments]

    first_treat_expanded = np.repeat(first_treat, n_periods)

    # Generate outcomes
    unit_fe = np.random.randn(n_units) * 2
    time_fe = np.linspace(0, 1, n_periods)

    unit_fe_expanded = np.repeat(unit_fe, n_periods)
    time_fe_expanded = np.tile(time_fe, n_units)

    # Treatment indicator
    post = (times >= first_treat_expanded) & (first_treat_expanded > 0)

    # Dynamic treatment effects
    relative_time = times - first_treat_expanded
    dynamic_effect = treatment_effect * (1 + 0.1 * np.maximum(relative_time, 0))

    outcomes = (
        unit_fe_expanded
        + time_fe_expanded
        + dynamic_effect * post
        + np.random.randn(len(units)) * 0.5
    )

    df = pd.DataFrame(
        {
            "unit": units,
            "time": times,
            "outcome": outcomes,
            "first_treat": first_treat_expanded.astype(int),
        }
    )

    return df


class TestSunAbraham:
    """Tests for SunAbraham estimator."""

    def test_basic_fit(self):
        """Test basic model fitting."""
        data = generate_staggered_data()

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        assert sa.is_fitted_
        assert isinstance(results, SunAbrahamResults)
        assert results.att is not None
        assert results.se > 0
        assert len(results.event_study_effects) > 0

    def test_positive_treatment_effect(self):
        """Test that estimator recovers positive treatment effect."""
        data = generate_staggered_data(treatment_effect=3.0, seed=123)

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Should detect positive effect
        assert results.att > 0
        # Effect should be roughly correct (within reasonable bounds)
        assert abs(results.att - 3.0) < 2 * results.se + 1.5

    def test_zero_treatment_effect(self):
        """Test with no treatment effect."""
        data = generate_staggered_data(treatment_effect=0.0, seed=456)

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Effect should be close to zero
        assert abs(results.att) < 3 * results.se + 0.5

    def test_event_study_effects(self):
        """Test event study effects structure."""
        data = generate_staggered_data()

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        assert results.event_study_effects is not None
        assert len(results.event_study_effects) > 0

        # Check structure of effect dictionary
        for e, eff in results.event_study_effects.items():
            assert "effect" in eff
            assert "se" in eff
            assert "t_stat" in eff
            assert "p_value" in eff
            assert "conf_int" in eff
            assert isinstance(eff["conf_int"], tuple)
            assert len(eff["conf_int"]) == 2

    def test_cohort_weights(self):
        """Test that cohort weights are computed."""
        data = generate_staggered_data()

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        assert results.cohort_weights is not None
        assert len(results.cohort_weights) > 0

        # Weights should sum to 1 for each relative period
        for e, weights in results.cohort_weights.items():
            total = sum(weights.values())
            assert abs(total - 1.0) < 1e-10, f"Weights for e={e} sum to {total}"

    def test_not_yet_treated_is_refused(self):
        """It gave the never-treated estimates; the message names what does the comparison."""
        with pytest.raises(ValueError, match=r"CallawaySantAnna.*WooldridgeDiD"):
            SunAbraham(control_group="not_yet_treated")
        with pytest.raises(ValueError, match="must be 'never_treated' or 'last_cohort', got 'nev"):
            SunAbraham(control_group="nevertreated")
        sa = SunAbraham(alpha=0.1)
        with pytest.raises(ValueError, match="not_yet_treated"):
            sa.set_params(alpha=0.2, control_group="not_yet_treated")
        assert sa.get_params()["control_group"] == "never_treated" and sa.alpha == 0.1

    def test_summary_output(self):
        """Test summary output formatting."""
        data = generate_staggered_data()

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        summary = results.summary()

        assert "Sun-Abraham" in summary
        assert "ATT" in summary
        assert "Std. Err." in summary
        assert "Event Study" in summary

    def test_to_dataframe(self):
        """Test conversion to DataFrame."""
        data = generate_staggered_data()

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Event study DataFrame
        df_es = results.to_dataframe(level="event_study")
        # 4.0 (M-093 8b): the unified EVENT_STUDY_SCHEMA frame; the omitted
        # reference period appears as the single is_reference row.
        assert list(df_es.columns) == list(EVENT_STUDY_SCHEMA)
        assert int(df_es["is_reference"].sum()) == 1

    def test_get_set_params(self):
        """Test sklearn-compatible parameter access."""
        sa = SunAbraham(alpha=0.10, control_group="never_treated")

        params = sa.get_params()
        assert params["alpha"] == 0.10
        assert params["control_group"] == "never_treated"

        sa.set_params(alpha=0.05)
        assert sa.alpha == 0.05

    def test_missing_column_error(self):
        """Test error on missing columns."""
        data = generate_staggered_data()

        sa = SunAbraham()

        with pytest.raises(ValueError, match="Missing columns"):
            sa.fit(
                data,
                outcome="nonexistent",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )

    def test_no_control_units_error(self):
        """Test error when no control units exist."""
        data = generate_staggered_data(never_treated_frac=0.0)

        sa = SunAbraham()

        with pytest.raises(ValueError, match="No never-treated units"):
            sa.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )

    def test_significance_properties(self):
        """Test significance-related properties."""
        data = generate_staggered_data(treatment_effect=5.0)

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # With strong effect, should be significant
        assert results.is_significant
        assert results.significance_stars in ["*", "**", "***"]


class TestSunAbrahamResults:
    """Tests for SunAbrahamResults class."""

    def test_repr(self):
        """Test string representation."""
        data = generate_staggered_data()
        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        repr_str = repr(results)
        assert "SunAbrahamResults" in repr_str
        assert "ATT=" in repr_str

    def test_invalid_level_error(self):
        """Test error on invalid DataFrame level."""
        data = generate_staggered_data()
        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        with pytest.raises(ValueError, match="Unknown level"):
            results.to_dataframe(level="invalid")


@pytest.mark.slow
class TestSunAbrahamBootstrap:
    """Tests for Sun-Abraham bootstrap inference."""

    def test_bootstrap_basic(self, ci_params):
        """Test basic bootstrap functionality."""
        data = generate_staggered_data(n_units=50, seed=42)

        n_boot = ci_params.bootstrap(99)
        sa = SunAbraham(n_bootstrap=n_boot, seed=42)
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        assert results.bootstrap_results is not None
        assert results.bootstrap_results.n_bootstrap == n_boot
        assert results.bootstrap_results.weight_type == "pairs"
        assert results.se > 0
        assert results.conf_int[0] < results.att < results.conf_int[1]

    def test_bootstrap_reproducibility(self, ci_params):
        """Test that bootstrap is reproducible with same seed."""
        data = generate_staggered_data(n_units=50, seed=42)

        n_boot = ci_params.bootstrap(99)
        sa1 = SunAbraham(n_bootstrap=n_boot, seed=123)
        results1 = sa1.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        sa2 = SunAbraham(n_bootstrap=n_boot, seed=123)
        results2 = sa2.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Results should be identical with same seed
        assert results1.se == results2.se
        assert results1.conf_int == results2.conf_int

    def test_bootstrap_different_seeds(self, ci_params):
        """Test that different seeds give different results."""
        data = generate_staggered_data(n_units=50, seed=42)

        n_boot = ci_params.bootstrap(99)
        sa1 = SunAbraham(n_bootstrap=n_boot, seed=123)
        results1 = sa1.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        sa2 = SunAbraham(n_bootstrap=n_boot, seed=456)
        results2 = sa2.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Results should differ with different seeds
        assert results1.se != results2.se

    def test_bootstrap_p_value_significance(self, ci_params):
        """Test that strong effect has significant p-value with bootstrap."""
        data = generate_staggered_data(n_units=100, treatment_effect=5.0, seed=42)

        n_boot = ci_params.bootstrap(199)
        sa = SunAbraham(n_bootstrap=n_boot, seed=42)
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Strong effect should be significant
        assert results.p_value < 0.05
        assert results.is_significant

    def test_bootstrap_distribution_stored(self, ci_params):
        """Test that bootstrap distribution is stored in results."""
        data = generate_staggered_data(n_units=50, seed=42)

        n_boot = ci_params.bootstrap(99)
        sa = SunAbraham(n_bootstrap=n_boot, seed=42)
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        assert results.bootstrap_results.bootstrap_distribution is not None
        assert len(results.bootstrap_results.bootstrap_distribution) == n_boot

    def test_bootstrap_event_study_effects(self, ci_params):
        """Test that bootstrap updates event study effect SEs."""
        data = generate_staggered_data(n_units=50, seed=42)

        n_boot = ci_params.bootstrap(99)
        sa = SunAbraham(n_bootstrap=n_boot, seed=42)
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        assert results.bootstrap_results is not None
        assert results.bootstrap_results.event_study_ses is not None
        assert results.bootstrap_results.event_study_cis is not None
        assert results.bootstrap_results.event_study_p_values is not None

        # Check event study effects have bootstrap SEs
        for e, effect in results.event_study_effects.items():
            assert effect["se"] > 0
            assert effect["conf_int"][0] < effect["conf_int"][1]

    def test_bootstrap_low_iterations_warning(self):
        """Test that low n_bootstrap triggers a warning."""
        data = generate_staggered_data(n_units=50, seed=42)

        sa = SunAbraham(n_bootstrap=30, seed=42)

        with pytest.warns(UserWarning, match="n_bootstrap=30 is low"):
            sa.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )


class TestSunAbrahamVsCallawaySantAnna:
    """Tests comparing Sun-Abraham to Callaway-Sant'Anna."""

    def test_both_recover_treatment_effect(self):
        """Test that both estimators recover the treatment effect."""
        from diff_diff import CallawaySantAnna

        data = generate_staggered_data(n_units=200, treatment_effect=3.0, seed=42)

        # Sun-Abraham
        sa = SunAbraham()
        sa_results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Callaway-Sant'Anna
        cs = CallawaySantAnna()
        cs_results = cs.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Both should detect positive effect
        assert sa_results.att > 0
        assert cs_results.att > 0

        # Both should be reasonably close to true effect
        assert abs(sa_results.att - 3.0) < 2.0
        assert abs(cs_results.att - 3.0) < 2.0

    def test_pre_period_difference_expected_between_cs_sa(self):
        """Pre-periods differ between CS (varying) and SA; post-periods match.

        This is expected: CS uses consecutive comparisons, SA uses fixed reference.
        CS with base_period="universal" should be closer to SA for pre-periods.
        """
        from diff_diff import CallawaySantAnna

        data = generate_staggered_data(n_units=200, treatment_effect=3.0, seed=42)

        # Sun-Abraham (uses fixed reference period e=-1)
        sa = SunAbraham()
        sa_results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Callaway-Sant'Anna with varying base (default: consecutive comparisons)
        cs_varying = CallawaySantAnna(base_period="varying")
        cs_varying_results = cs_varying.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )
        cs_varying_es = es_dict(cs_varying_results)

        # Callaway-Sant'Anna with universal base (all compare to g-1)
        cs_universal = CallawaySantAnna(base_period="universal")
        cs_universal_results = cs_universal.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )
        cs_universal_es = es_dict(cs_universal_results)

        # Find common event times
        sa_times = set(sa_results.event_study_effects.keys())
        cs_varying_times = set(cs_varying_es.keys())
        cs_universal_times = set(cs_universal_es.keys())
        common_times = sa_times & cs_varying_times & cs_universal_times

        # Separate pre and post periods
        pre_times = [t for t in common_times if t < 0]
        post_times = [t for t in common_times if t > 0]

        # Post-treatment effects should match across all methods
        for t in post_times:
            sa_eff = sa_results.event_study_effects[t]["effect"]
            cs_vary_eff = cs_varying_es[t]["effect"]
            cs_univ_eff = cs_universal_es[t]["effect"]

            # All three should be similar for post-treatment
            max_se = max(
                sa_results.event_study_effects[t]["se"],
                cs_varying_es[t]["se"],
                cs_universal_es[t]["se"],
            )
            assert abs(sa_eff - cs_vary_eff) < 3 * max_se, (
                f"Post-period t={t}: SA and CS(varying) differ too much: "
                f"SA={sa_eff:.4f}, CS(vary)={cs_vary_eff:.4f}"
            )
            assert abs(sa_eff - cs_univ_eff) < 3 * max_se, (
                f"Post-period t={t}: SA and CS(universal) differ too much: "
                f"SA={sa_eff:.4f}, CS(univ)={cs_univ_eff:.4f}"
            )

        # Require pre-periods exist for this test to be meaningful
        assert len(pre_times) > 0, (
            "Test requires pre-treatment periods to validate methodology difference. "
            "Increase n_periods or adjust cohort timing in test data."
        )

        # Compute total absolute differences
        total_diff_varying = 0.0
        total_diff_universal = 0.0
        for t in pre_times:
            sa_eff = sa_results.event_study_effects[t]["effect"]
            cs_vary_eff = cs_varying_es[t]["effect"]
            cs_univ_eff = cs_universal_es[t]["effect"]

            total_diff_varying += abs(sa_eff - cs_vary_eff)
            total_diff_universal += abs(sa_eff - cs_univ_eff)

        # CS(universal) should generally be closer to SA than CS(varying)
        # for pre-treatment periods (due to similar reference period approach)
        # Allow some tolerance since weighting schemes still differ
        assert total_diff_universal <= total_diff_varying + 0.5, (
            f"Expected CS(universal) to be closer to SA than CS(varying) for pre-periods. "
            f"Got: CS(univ)-SA diff={total_diff_universal:.4f}, "
            f"CS(vary)-SA diff={total_diff_varying:.4f}"
        )

    def test_agreement_under_homogeneous_effects(self):
        """Test that SA and CS agree under homogeneous treatment effects."""
        from diff_diff import CallawaySantAnna

        # Generate data with constant treatment effect (no dynamics)
        np.random.seed(42)
        n_units = 200
        n_periods = 8
        treatment_effect = 2.0

        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(n_periods), n_units)

        # 30% never treated, 70% treated at period 4
        first_treat = np.zeros(n_units)
        first_treat[60:] = 4
        first_treat_expanded = np.repeat(first_treat, n_periods)

        unit_fe = np.repeat(np.random.randn(n_units) * 2, n_periods)
        time_fe = np.tile(np.linspace(0, 1, n_periods), n_units)

        post = (times >= first_treat_expanded) & (first_treat_expanded > 0)

        # Constant effect (no heterogeneity)
        outcomes = unit_fe + time_fe + treatment_effect * post
        outcomes += np.random.randn(len(units)) * 0.3

        data = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "outcome": outcomes,
                "first_treat": first_treat_expanded.astype(int),
            }
        )

        # Sun-Abraham
        sa = SunAbraham()
        sa_results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Callaway-Sant'Anna
        cs = CallawaySantAnna()
        cs_results = cs.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Under homogeneous effects, SA and CS should give similar results
        # Allow for some sampling variation
        diff = abs(sa_results.att - cs_results.att)
        max_se = max(sa_results.se, cs_results.se)
        assert diff < 3 * max_se, (
            f"SA ATT={sa_results.att:.3f}, " f"CS ATT={cs_results.att:.3f}, diff={diff:.3f}"
        )


class TestSunAbrahamEdgeCases:
    """Tests for edge cases and robustness."""

    def test_single_cohort(self):
        """Test with a single treatment cohort."""
        np.random.seed(42)
        n_units = 100
        n_periods = 8

        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(n_periods), n_units)

        # 30% never treated, 70% treated at period 4
        first_treat = np.zeros(n_units)
        first_treat[30:] = 4
        first_treat_expanded = np.repeat(first_treat, n_periods)

        unit_fe = np.repeat(np.random.randn(n_units), n_periods)
        time_fe = np.tile(np.arange(n_periods) * 0.1, n_units)
        post = (times >= first_treat_expanded) & (first_treat_expanded > 0)
        outcomes = unit_fe + time_fe + 2.0 * post + np.random.randn(len(units)) * 0.3

        data = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "outcome": outcomes,
                "first_treat": first_treat_expanded.astype(int),
            }
        )

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        assert results.att is not None
        assert len(results.groups) == 1

    def test_many_cohorts(self):
        """Test with many treatment cohorts."""
        data = generate_staggered_data(n_units=200, n_periods=15, n_cohorts=8, seed=42)

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        assert results.att is not None
        assert len(results.groups) > 1

    def test_unbalanced_panel(self):
        """Test with unbalanced panel (missing observations)."""
        data = generate_staggered_data(seed=42)

        # Remove some observations randomly
        np.random.seed(123)
        keep_mask = np.random.random(len(data)) > 0.1
        data_unbalanced = data[keep_mask].copy()

        sa = SunAbraham()
        results = sa.fit(
            data_unbalanced,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        assert results.att is not None

    def test_anticipation_periods(self):
        """Test with anticipation periods."""
        data = generate_staggered_data(seed=42)

        sa = SunAbraham(anticipation=1)
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        assert results.att is not None
        assert sa.anticipation == 1

    def test_with_covariates(self):
        """Test that covariates are properly handled in the regression."""
        data = generate_staggered_data(seed=42)

        # Add some covariates
        np.random.seed(42)
        data["covariate1"] = np.random.randn(len(data))
        data["covariate2"] = np.random.randn(len(data))

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
            covariates=["covariate1", "covariate2"],
        )

        assert results.att is not None
        assert results.se > 0

    def test_cohort_level_dataframe(self):
        """Test cohort-level DataFrame output."""
        data = generate_staggered_data(seed=42)

        sa = SunAbraham()
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Cohort effects should be available
        df_cohort = results.to_dataframe(level="cohort")
        assert "cohort" in df_cohort.columns
        assert "relative_period" in df_cohort.columns
        assert "effect" in df_cohort.columns
        assert "weight" in df_cohort.columns

    def test_rank_deficient_action_error_raises(self):
        """Test that rank_deficient_action='error' raises ValueError on collinear data."""
        data = generate_staggered_data(seed=42)

        # Add covariates that are perfectly collinear
        np.random.seed(42)
        data["cov1"] = np.random.randn(len(data))
        data["cov1_dup"] = data["cov1"].copy()

        sa = SunAbraham(rank_deficient_action="error")
        with pytest.raises(ValueError, match="rank-deficient"):
            sa.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
                covariates=["cov1", "cov1_dup"],
            )

    def test_rank_deficient_action_silent_no_warning(self):
        """Test that rank_deficient_action='silent' produces no warning."""
        import warnings

        data = generate_staggered_data(seed=42)

        # Add covariates that are perfectly collinear
        np.random.seed(42)
        data["cov1"] = np.random.randn(len(data))
        data["cov1_dup"] = data["cov1"].copy()

        sa = SunAbraham(rank_deficient_action="silent")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = sa.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
                covariates=["cov1", "cov1_dup"],
            )

            # No warnings about rank deficiency should be emitted
            rank_warnings = [
                x
                for x in w
                if "Rank-deficient" in str(x.message) or "rank-deficient" in str(x.message).lower()
            ]
            assert len(rank_warnings) == 0, f"Expected no rank warnings, got {rank_warnings}"

        # Should still get valid results
        assert results is not None
        assert results.att is not None


class TestSunAbrahamTStatNaN:
    """Tests for NaN t_stat when SE is invalid."""

    def test_per_effect_tstat_consistency(self):
        """Per-effect t_stat uses NaN (not 0.0) when SE is non-finite or zero."""
        data = generate_staggered_data(
            n_units=60,
            n_periods=8,
            n_cohorts=2,
            treatment_effect=2.0,
            seed=456,
        )

        sa = SunAbraham(n_bootstrap=0)
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        for e, effect_data in results.event_study_effects.items():
            se = effect_data["se"]
            t_stat = effect_data["t_stat"]

            if not np.isfinite(se) or se == 0:
                assert np.isnan(t_stat), (
                    f"t_stat for e={e} should be NaN when SE={se}, " f"got t_stat={t_stat}"
                )
            else:
                expected = effect_data["effect"] / se
                assert np.isclose(t_stat, expected), (
                    f"t_stat for e={e} should be effect/SE, " f"expected {expected}, got {t_stat}"
                )

    def test_overall_tstat_nan_when_se_invalid(self):
        """Overall t_stat is NaN when SE is non-finite or zero."""
        data = generate_staggered_data(
            n_units=60,
            n_periods=8,
            n_cohorts=2,
            treatment_effect=2.0,
            seed=456,
        )

        sa = SunAbraham(n_bootstrap=0)
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        se = results.se
        t_stat = results.t_stat

        if not np.isfinite(se) or se == 0:
            assert np.isnan(t_stat), f"overall_t_stat should be NaN when SE={se}, got {t_stat}"
            assert np.isnan(results.p_value), (
                f"overall_p_value should be NaN when SE={se} (analytical inference), "
                f"got {results.p_value}"
            )
            ci = results.conf_int
            assert np.isnan(ci[0]) and np.isnan(
                ci[1]
            ), f"overall_conf_int should be (NaN, NaN) when SE={se}, got {ci}"
        else:
            expected = results.att / se
            assert np.isclose(
                t_stat, expected
            ), f"overall_t_stat should be ATT/SE, expected {expected}, got {t_stat}"

    def test_bootstrap_tstat_nan_when_se_invalid(self, ci_params):
        """Bootstrap t_stat uses NaN (not 0.0) when SE is non-finite or zero."""
        data = generate_staggered_data(
            n_units=60,
            n_periods=8,
            n_cohorts=2,
            treatment_effect=2.0,
            seed=456,
        )

        n_boot = ci_params.bootstrap(50)
        sa = SunAbraham(n_bootstrap=n_boot, seed=42)
        results = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Check overall
        se = results.se
        t_stat = results.t_stat

        if not np.isfinite(se) or se == 0:
            assert np.isnan(
                t_stat
            ), f"bootstrap overall_t_stat should be NaN when SE={se}, got {t_stat}"

        # Check event study effects
        for e, effect_data in results.event_study_effects.items():
            se = effect_data["se"]
            t_stat = effect_data["t_stat"]

            if not np.isfinite(se) or se == 0:
                assert np.isnan(t_stat), (
                    f"bootstrap t_stat for e={e} should be NaN when SE={se}, "
                    f"got t_stat={t_stat}"
                )
            else:
                expected = effect_data["effect"] / se
                assert np.isclose(t_stat, expected), (
                    f"bootstrap t_stat for e={e} should be effect/SE, "
                    f"expected {expected}, got {t_stat}"
                )

    def test_aggregated_event_study_tstat_nan(self):
        """Aggregated event study t_stat is NaN when SE is zero or non-finite."""
        n_units = 20
        n_periods = 5
        np.random.seed(123)

        data = []
        for unit in range(n_units):
            first_treat = 3 if unit < n_units // 2 else 0
            for t in range(1, n_periods + 1):
                outcome = np.random.randn()
                data.append(
                    {
                        "unit": unit,
                        "time": t,
                        "outcome": outcome,
                        "first_treat": first_treat,
                    }
                )

        df = pd.DataFrame(data)

        sa = SunAbraham(n_bootstrap=0)
        results = sa.fit(
            df,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        for e, effect_data in results.event_study_effects.items():
            se = effect_data["se"]
            t_stat = effect_data["t_stat"]
            effect = effect_data["effect"]

            if not np.isfinite(se) or se <= 0:
                assert np.isnan(t_stat), (
                    f"Aggregated t_stat for e={e} should be NaN when SE={se}, "
                    f"got t_stat={t_stat}"
                )
                ci = effect_data["conf_int"]
                assert np.isnan(ci[0]) and np.isnan(
                    ci[1]
                ), f"Aggregated CI for e={e} should be (NaN, NaN) when SE={se}, got {ci}"
            else:
                expected_t = effect / se
                assert np.isclose(t_stat, expected_t, rtol=1e-10), (
                    f"Aggregated t_stat for e={e} should be effect/SE={expected_t}, "
                    f"got {t_stat}"
                )


class TestSunAbrahamMethodology:
    """Tests for methodology review fixes (Steps 5a-5e)."""

    def test_no_post_effects_returns_nan(self):
        """Test that no post-treatment effects returns NaN for overall ATT/SE (Step 5b).

        When there are no post-treatment periods, overall_att and overall_se should be NaN,
        and all downstream inference fields should propagate NaN correctly.
        """
        # Create data where all periods are pre-treatment
        np.random.seed(42)
        n_units = 40
        n_periods = 6

        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(n_periods), n_units)

        # All treated units have first_treat at period 100 (well beyond data range)
        first_treat = np.zeros(n_units)
        first_treat[12:] = 100  # treated at period 100, but data only goes to period 5
        first_treat_expanded = np.repeat(first_treat, n_periods)

        unit_fe = np.repeat(np.random.randn(n_units), n_periods)
        time_fe = np.tile(np.arange(n_periods) * 0.1, n_units)
        outcomes = unit_fe + time_fe + np.random.randn(len(units)) * 0.3

        data = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "outcome": outcomes,
                "first_treat": first_treat_expanded.astype(int),
            }
        )

        sa = SunAbraham(n_bootstrap=0)
        results = sa.fit(
            data, outcome="outcome", unit="unit", time="time", first_treat="first_treat"
        )

        # Overall ATT and SE should be NaN
        assert np.isnan(results.att), f"Expected NaN overall_att, got {results.att}"
        assert np.isnan(results.se), f"Expected NaN overall_se, got {results.se}"
        # Downstream inference should propagate NaN
        assert np.isnan(results.t_stat), f"Expected NaN overall_t_stat, got {results.t_stat}"
        assert np.isnan(results.p_value), f"Expected NaN overall_p_value, got {results.p_value}"
        assert np.isnan(results.conf_int[0]) and np.isnan(
            results.conf_int[1]
        ), f"Expected (NaN, NaN) overall_conf_int, got {results.conf_int}"

    def test_no_post_effects_bootstrap_returns_nan(self, ci_params):
        """Test that no post-treatment effects returns NaN even with bootstrap.

        When there are no post-treatment periods, overall_att/se/t_stat/p_value/ci
        should all be NaN. The bootstrap path must not overwrite NaN with non-NaN
        values (regression test for P0 bug where _compute_bootstrap_pvalue returned
        1/(B+1) instead of NaN when original_effect was NaN).
        """
        # Create data where all periods are pre-treatment
        np.random.seed(42)
        n_units = 40
        n_periods = 6

        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(n_periods), n_units)

        # All treated units have first_treat at period 100 (well beyond data range)
        first_treat = np.zeros(n_units)
        first_treat[12:] = 100  # treated at period 100, but data only goes to period 5
        first_treat_expanded = np.repeat(first_treat, n_periods)

        unit_fe = np.repeat(np.random.randn(n_units), n_periods)
        time_fe = np.tile(np.arange(n_periods) * 0.1, n_units)
        outcomes = unit_fe + time_fe + np.random.randn(len(units)) * 0.3

        data = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "outcome": outcomes,
                "first_treat": first_treat_expanded.astype(int),
            }
        )

        n_boot = ci_params.bootstrap(50)
        sa = SunAbraham(n_bootstrap=n_boot, seed=42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            results = sa.fit(
                data, outcome="outcome", unit="unit", time="time", first_treat="first_treat"
            )

        # All overall inference fields should be NaN
        assert np.isnan(results.att), f"Expected NaN overall_att, got {results.att}"
        assert np.isnan(results.se), f"Expected NaN overall_se, got {results.se}"
        assert np.isnan(results.t_stat), f"Expected NaN overall_t_stat, got {results.t_stat}"
        assert np.isnan(
            results.p_value
        ), f"Expected NaN overall_p_value with bootstrap, got {results.p_value}"
        assert np.isnan(results.conf_int[0]) and np.isnan(
            results.conf_int[1]
        ), f"Expected (NaN, NaN) overall_conf_int, got {results.conf_int}"

    def test_event_time_no_truncation(self):
        """Test that event times beyond ±20 are estimated (Step 5d).

        Creates data with event times spanning beyond ±20 and verifies
        that effects are estimated for all available relative times.
        """
        np.random.seed(42)
        n_units = 60
        n_periods = 50  # 50 periods to get event times beyond ±20

        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(1, n_periods + 1), n_units)

        # 30% never treated, rest treated at period 25 (giving rel times from -24 to +25)
        first_treat = np.zeros(n_units)
        first_treat[18:] = 25
        first_treat_expanded = np.repeat(first_treat, n_periods)

        unit_fe = np.repeat(np.random.randn(n_units) * 2, n_periods)
        time_fe = np.tile(np.arange(1, n_periods + 1) * 0.1, n_units)
        post = (times >= first_treat_expanded) & (first_treat_expanded > 0)
        outcomes = unit_fe + time_fe + 2.0 * post + np.random.randn(len(units)) * 0.3

        data = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "outcome": outcomes,
                "first_treat": first_treat_expanded.astype(int),
            }
        )

        sa = SunAbraham(n_bootstrap=0)
        results = sa.fit(
            data, outcome="outcome", unit="unit", time="time", first_treat="first_treat"
        )

        # Verify that event times beyond ±20 are present
        event_times = sorted(results.event_study_effects.keys())
        assert min(event_times) < -20, f"Expected event times < -20, got min={min(event_times)}"
        assert max(event_times) > 20, f"Expected event times > 20, got max={max(event_times)}"

    def test_df_adjustment_sets_regression_df(self):
        """Test that df_adjustment for absorbed FE is applied correctly (Step 5a).

        After fitting, the internal LinearRegression's df_ should account for
        absorbed unit and time fixed effects.
        """
        from unittest.mock import patch

        from diff_diff.linalg import LinearRegression

        data = generate_staggered_data(n_units=100, n_periods=8, seed=42)
        captured_df = {}

        original_fit = LinearRegression.fit

        # Wraps LinearRegression.fit as an unbound method replacement.
        # self_reg is the LinearRegression instance (not the test class self).
        # SunAbraham currently calls LinearRegression.fit exactly once in
        # _fit_saturated_regression(); if that changes, this test captures only
        # the last call's state.
        def capturing_fit(self_reg, X, y, **kwargs):
            result = original_fit(self_reg, X, y, **kwargs)
            captured_df["df"] = self_reg.df_
            captured_df["n_obs"] = self_reg.n_obs_
            captured_df["n_params_effective"] = self_reg.n_params_effective_
            captured_df["df_adjustment"] = kwargs.get("df_adjustment", 0)
            return result

        sa = SunAbraham(n_bootstrap=0)
        with patch.object(LinearRegression, "fit", capturing_fit):
            sa.fit(data, outcome="outcome", unit="unit", time="time", first_treat="first_treat")

        # Verify df_adjustment was passed and applied
        n_units = data["unit"].nunique()
        n_times = data["time"].nunique()
        expected_df_adj = n_units + n_times - 1

        assert (
            captured_df["df_adjustment"] == expected_df_adj
        ), f"Expected df_adjustment={expected_df_adj}, got {captured_df['df_adjustment']}"
        expected_df = captured_df["n_obs"] - captured_df["n_params_effective"] - expected_df_adj
        assert (
            captured_df["df"] == expected_df
        ), f"Expected df={expected_df}, got {captured_df['df']}"
        assert captured_df["df"] > 0, "Regression df must be positive"

    def test_variance_fallback_warning(self):
        """Test that the variance fallback path emits a warning (Step 5e).

        Mocks the overall_weights_by_coef to be empty to trigger the fallback.
        """
        import warnings
        from unittest.mock import patch

        data = generate_staggered_data(seed=42)

        sa = SunAbraham(n_bootstrap=0)

        # Patch _compute_overall_att to simulate the fallback path
        original_method = sa._compute_overall_att

        def patched_compute_overall_att(
            df,
            first_treat,
            event_study_effects,
            cohort_effects,
            cohort_weights,
            vcov_cohort,
            coef_index_map,
            survey_weight_col=None,
            return_overall_weights=False,
            *,
            rel_col="_rel_time",
        ):
            # Pass an empty coef_index_map to trigger the fallback
            return original_method(
                df,
                first_treat,
                event_study_effects,
                cohort_effects,
                cohort_weights,
                vcov_cohort,
                {},  # Empty coef_index_map forces fallback
                survey_weight_col=survey_weight_col,
                return_overall_weights=return_overall_weights,
                rel_col=rel_col,
            )

        with patch.object(sa, "_compute_overall_att", side_effect=patched_compute_overall_att):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                results = sa.fit(
                    data,
                    outcome="outcome",
                    unit="unit",
                    time="time",
                    first_treat="first_treat",
                )

                fallback_warnings = [
                    x for x in w if "simplified variance" in str(x.message).lower()
                ]
                assert (
                    len(fallback_warnings) > 0
                ), "Expected warning about simplified variance fallback"

        # The result should still have a positive SE (simplified variance)
        assert results.se > 0, f"Expected positive SE from fallback, got {results.se}"

    def test_iw_weights_match_cohort_shares(self):
        """Test that IW weights match event-time sample shares.

        For each relative period, Σ_g w_{g,e} = 1.0 and individual weights
        match n_{g,e} / Σ_g n_{g,e} (sample share of cohort g at event-time e).
        """
        data = generate_staggered_data(n_units=200, n_periods=10, n_cohorts=3, seed=42)

        sa = SunAbraham(n_bootstrap=0)
        results = sa.fit(
            data, outcome="outcome", unit="unit", time="time", first_treat="first_treat"
        )

        for e, weights in results.cohort_weights.items():
            # Weights should sum to 1
            total = sum(weights.values())
            assert abs(total - 1.0) < 1e-10, f"Weights for e={e} sum to {total}, expected 1.0"

            # Individual weights should match event-time sample shares
            cohort_counts = {}
            for g in weights.keys():
                cohort_counts[g] = len(
                    data[(data["first_treat"] == g) & (data["time"] - data["first_treat"] == e)]
                )
            total_count = sum(cohort_counts.values())
            for g, w in weights.items():
                expected_w = cohort_counts[g] / total_count
                assert (
                    abs(w - expected_w) < 1e-10
                ), f"Weight for cohort {g} at e={e}: got {w}, expected {expected_w}"

    def test_iw_weights_unbalanced_panel(self):
        """Test that IW weights use event-time counts, not cohort sizes, for unbalanced panels."""
        data = generate_staggered_data(n_units=200, n_periods=10, n_cohorts=3, seed=42)

        # Make panel unbalanced by dropping some observations from one cohort
        # at specific time periods
        cohorts = data.groupby("unit")["first_treat"].first()
        first_cohort = sorted(cohorts[cohorts > 0].unique())[0]
        units_in_first_cohort = cohorts[cohorts == first_cohort].index.tolist()

        # Drop ~half the units from first cohort at the last time period
        units_to_drop = units_in_first_cohort[: len(units_in_first_cohort) // 2]
        max_time = data["time"].max()
        drop_mask = data["unit"].isin(units_to_drop) & (data["time"] == max_time)
        data_unbal = data[~drop_mask].copy()

        sa = SunAbraham(n_bootstrap=0)
        results = sa.fit(
            data_unbal,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )

        # Find an event-time where the dropped observations cause n_{g,e} != n_g
        # The dropped units are from the first cohort at max_time
        affected_e = max_time - first_cohort

        assert (
            affected_e in results.cohort_weights
        ), f"Expected event-time {affected_e} in cohort_weights but not found"

        weights = results.cohort_weights[affected_e]
        # Verify weights use actual observation counts, not total cohort sizes
        cohort_counts = {}
        for g in weights.keys():
            cohort_counts[g] = len(
                data_unbal[
                    (data_unbal["first_treat"] == g)
                    & (data_unbal["time"] - data_unbal["first_treat"] == affected_e)
                ]
            )
        total_count = sum(cohort_counts.values())
        for g, w in weights.items():
            expected_w = cohort_counts[g] / total_count
            assert (
                abs(w - expected_w) < 1e-10
            ), f"Weight for cohort {g} at e={affected_e}: got {w}, expected {expected_w}"

    def test_never_treated_inf_encoding(self):
        """Test that first_treat=np.inf is handled as never-treated, not as a cohort."""
        data = generate_staggered_data(n_units=200, n_periods=10, n_cohorts=3, seed=42)

        # Run with first_treat=0 as baseline
        sa = SunAbraham(n_bootstrap=0)
        results_zero = sa.fit(
            data.copy(), outcome="outcome", unit="unit", time="time", first_treat="first_treat"
        )

        # Re-encode never-treated from 0 to np.inf (cast to float first for pandas compat)
        data_inf = data.copy()
        data_inf["first_treat"] = data_inf["first_treat"].astype(float)
        data_inf.loc[data_inf["first_treat"] == 0, "first_treat"] = np.inf

        results_inf = sa.fit(
            data_inf, outcome="outcome", unit="unit", time="time", first_treat="first_treat"
        )

        # np.inf must not appear as a cohort in weights
        for e, weights in results_inf.cohort_weights.items():
            assert np.inf not in weights, f"np.inf found as cohort key in weights at e={e}"

        # No ±inf in event study periods
        for e in results_inf.event_study_effects.keys():
            assert np.isfinite(e), f"Non-finite event time {e} in event study"

        # np.inf must not appear in results.groups
        assert (
            np.inf not in results_inf.groups
        ), f"np.inf found in results.groups: {results_inf.groups}"

        # Results should be identical to first_treat=0 encoding
        assert np.isclose(
            results_inf.att, results_zero.att
        ), f"ATT differs: inf={results_inf.att}, zero={results_zero.att}"
        assert np.isclose(
            results_inf.se, results_zero.se
        ), f"SE differs: inf={results_inf.se}, zero={results_zero.se}"

    def test_removed_params_raise_typeerror(self):
        """Removed min_pre_periods/min_post_periods raise TypeError."""
        data = generate_staggered_data(n_units=30, n_periods=6, seed=42)
        sa = SunAbraham(n_bootstrap=0)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            sa.fit(data, "outcome", "unit", "time", "first_treat", min_pre_periods=2)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            sa.fit(data, "outcome", "unit", "time", "first_treat", min_post_periods=2)

    def test_all_never_treated_inf_raises(self):
        """Test that all-never-treated data with np.inf encoding raises ValueError."""
        data = generate_staggered_data(n_units=100, n_periods=10, n_cohorts=3, seed=42)
        # Set ALL units to never-treated via np.inf (cast to float first for pandas compat)
        data["first_treat"] = data["first_treat"].astype(float)
        data["first_treat"] = np.inf

        sa = SunAbraham(n_bootstrap=0)
        with pytest.raises(ValueError, match="No treated units found"):
            sa.fit(
                data,
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )


class TestSunAbrahamVcovType:
    """Tests for SunAbraham `vcov_type` parameter (Phase 1b PR 1/8).

    Threads `vcov_type ∈ {"classical","hc1","hc2","hc2_bm"}` through SA.
    `vcov_type="hc1"` is the default and preserves prior behavior bit-equally.
    `hc2`/`hc2_bm` route through a full-dummy saturated design (FWL preserves
    coefficients but not the hat matrix). `classical` also uses full-dummy to
    match R's `lm()` interpretation. `conley` (spatial-HAC) threads through the
    within-transform path; its coverage lives in test_conley_vcov.py.
    """

    @staticmethod
    def _panel():
        return generate_staggered_data(n_units=40, n_periods=8, n_cohorts=3, seed=42)

    def test_default_matches_hc1_explicit(self):
        """SA() (default) and SA(vcov_type='hc1') produce identical ATT/SE
        (modulo floating-point representation noise at the last bit)."""
        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        res_default = SunAbraham().fit(data, **kwargs)
        res_explicit = SunAbraham(vcov_type="hc1").fit(data, **kwargs)
        # Both paths execute the same code under the hood (default vcov_type
        # is "hc1"); any divergence is float64 representation noise.
        assert np.isclose(res_default.att, res_explicit.att, atol=1e-14)
        assert np.isclose(res_default.se, res_explicit.se, atol=1e-14)
        assert np.isclose(res_default.p_value, res_explicit.p_value, atol=1e-12)

    def test_classical_finite(self):
        """SA(vcov_type='classical') produces finite ATT/SE; drops auto-cluster."""
        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        res = SunAbraham(vcov_type="classical").fit(data, **kwargs)
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        assert np.isfinite(res.p_value)
        # Classical differs from HC1 cluster-at-unit in heteroscedastic / panel data
        res_hc1 = SunAbraham(vcov_type="hc1").fit(data, **kwargs)
        assert res.se != res_hc1.se

    def test_hc2_finite_no_auto_cluster(self):
        """SA(vcov_type='hc2') runs without explicit cluster (linalg validator
        would reject hc2 + cluster_ids; SA drops the auto-cluster)."""
        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        res = SunAbraham(vcov_type="hc2").fit(data, **kwargs)
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        # HC2 differs from cluster-at-unit HC1 on this panel
        res_hc1 = SunAbraham(vcov_type="hc1").fit(data, **kwargs)
        assert res.se != res_hc1.se

    def test_hc2_bm_finite_with_auto_cluster(self):
        """SA(vcov_type='hc2_bm') auto-clusters at unit by default; routes to CR2-BM."""
        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        res = SunAbraham(vcov_type="hc2_bm").fit(data, **kwargs)
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        # HC2-BM applies BM Satterthwaite DOF; should differ from cluster-at-unit HC1
        res_hc1 = SunAbraham(vcov_type="hc1").fit(data, **kwargs)
        assert res.se != res_hc1.se

    @pytest.mark.parametrize("scale", [1.0, 0.01], ids=["drops-a-dummy", "drops-age"])
    def test_hc2_bm_covariate_absorbed_by_the_fixed_effects(self, scale):
        """A redundant column that the fit leaves out does not cost the p-values (#1422)."""
        rng = np.random.default_rng(0)
        n = 60
        data = pd.DataFrame(
            {"unit": np.repeat(np.arange(n), 6), "time": np.tile(np.arange(1, 7), n)}
        )
        data["first_treat"] = np.repeat([3, 5, 0], [15, 15, 30])[data["unit"]]
        data["age"] = scale * (rng.integers(20, 60, n)[data["unit"]] + data["time"])
        treated = (data["first_treat"] > 0) & (data["time"] >= data["first_treat"])
        data["outcome"] = rng.normal(size=n)[data["unit"]] + treated + rng.normal(size=len(data))
        args = (data, "outcome", "unit", "time", "first_treat")

        without = SunAbraham(vcov_type="hc2_bm").fit(*args)
        with pytest.warns(UserWarning, match="Rank-deficient design matrix: dropping 1"):
            res = SunAbraham(vcov_type="hc2_bm").fit(*args, covariates=["age"])

        assert np.isfinite(without.p_value)
        np.testing.assert_allclose(res.p_value, without.p_value, rtol=1e-6)
        np.testing.assert_allclose(res.conf_int, without.conf_int, rtol=1e-6)
        assert res.event_study_effects.keys() == without.event_study_effects.keys()
        for e, expected in without.event_study_effects.items():
            row = res.event_study_effects[e]
            np.testing.assert_allclose(row["p_value"], expected["p_value"], rtol=1e-6)
            np.testing.assert_allclose(row["conf_int"], expected["conf_int"], rtol=1e-6)
            np.testing.assert_allclose(res.event_study_df[e], without.event_study_df[e], rtol=1e-6)

    @pytest.mark.parametrize("action", ["warn", "silent"])
    def test_hc2_bm_covariate_that_coincides_with_a_treated_cell(self, action):
        """The fit leaves the covariate out, but the cell's effect is not identified."""
        rng = np.random.default_rng(0)
        n = 60
        data = pd.DataFrame(
            {"unit": np.repeat(np.arange(n), 6), "time": np.tile(np.arange(1, 7), n)}
        )
        data["first_treat"] = np.repeat([3, 5, 0], [15, 15, 30])[data["unit"]]
        cell = (data["first_treat"] == 3) & (data["time"] == 3)
        data["other_program"] = 0.1 * cell
        data["outcome"] = rng.normal(size=n)[data["unit"]] + 5 * cell + rng.normal(size=len(data))
        sa = SunAbraham(vcov_type="hc2_bm", rank_deficient_action=action)
        with pytest.warns(UserWarning, match="cannot be told apart from a column"):
            res = sa.fit(
                data, "outcome", "unit", "time", "first_treat", covariates=["other_program"]
            )
        assert np.isnan([res.p_value, *res.conf_int]).all()
        for e, row in res.event_study_effects.items():
            assert np.isnan(row["p_value"]) == np.isnan(res.event_study_df[e]) == (e == 0)

    def test_hc2_bm_nan_contrast_dof_regression_pin(self, monkeypatch):
        """NaN BM contrast DOF -> all-NaN row inference + NaN df provenance.

        Regression PIN of existing behavior (no fix in this change):
        ``safe_inference`` has guarded non-finite / <= 0 df since PR #620, so
        a noise-floor NaN Bell-McCaffrey DOF already yields NaN t/p/CI rather
        than a finite t-stat. What is NEW here is the provenance record: the
        row's ``event_study_df`` entry must be NaN, honestly documenting that
        no usable df governed its (undefined) stored inference.
        """
        import diff_diff.linalg as _linalg

        real_helper = _linalg._compute_cr2_bm_contrast_dof

        def _nan_dofs(*args, **kwargs):
            out = real_helper(*args, **kwargs)
            return np.full_like(np.asarray(out, dtype=float), np.nan)

        monkeypatch.setattr(_linalg, "_compute_cr2_bm_contrast_dof", _nan_dofs)
        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        res = SunAbraham(vcov_type="hc2_bm").fit(data, **kwargs)

        assert res.event_study_df is not None
        nan_df_rows = [e for e, v in res.event_study_df.items() if not np.isfinite(v)]
        assert nan_df_rows, "monkeypatched NaN DOFs must produce NaN df provenance"
        for e in nan_df_rows:
            row = res.event_study_effects[e]
            # SE stays FINITE here (the NaN comes from the df, not the SE),
            # so assert the inference triple directly rather than via
            # assert_nan_inference (which requires a non-finite SE).
            assert np.isnan(row["t_stat"])
            assert np.isnan(row["p_value"])
            assert np.isnan(row["conf_int"][0]) and np.isnan(row["conf_int"][1])

    def test_hc2_bm_contrast_dof_helper_failure_falls_back(self):
        """Helper-level BM failure warns and falls back to the resolved df.

        Distinct from the per-row NaN-DOF case above: when the helper RAISES,
        SA leaves the ``_compute_iw_effects`` output in place after warning.
        Since 3.9 (M-127) that output carries the df_convention-resolved
        analytical df - FINITE t(G-1) under the 4.0 default, recorded as
        genuine provenance (previously normal theory with NaN provenance).
        """
        import diff_diff.linalg as _linalg

        def _boom(*args, **kwargs):
            raise ValueError("forced BM helper failure")

        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(_linalg, "_compute_cr2_bm_contrast_dof", _boom)
            with pytest.warns(UserWarning):
                res = SunAbraham(vcov_type="hc2_bm").fit(data, **kwargs)

        finite_p = [e for e, row in res.event_study_effects.items() if np.isfinite(row["p_value"])]
        assert finite_p, "helper failure must fall back to finite t(residual) inference"
        assert res.event_study_df is not None
        for e in finite_p:
            assert (
                np.isfinite(res.event_study_df[e]) and res.event_study_df[e] > 0
            ), "the fallback df is the knob-resolved residual df - genuine provenance"

    def test_hc2_bm_explicit_cluster_works(self):
        """Explicit cluster= overrides the auto-cluster default; CR2-BM at named cluster."""
        data = self._panel()
        # Add a second cluster column
        data["firm"] = (data["unit"] // 5).astype(int)
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        res = SunAbraham(cluster="firm", vcov_type="hc2_bm").fit(data, **kwargs)
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        # Differs from cluster-at-unit (different cluster grouping)
        res_unit = SunAbraham(vcov_type="hc2_bm").fit(data, **kwargs)
        assert res.se != res_unit.se

    def test_hc2_rejects_explicit_cluster(self):
        """SA(cluster=..., vcov_type='hc2') is rejected by the linalg validator."""
        data = self._panel()
        data["firm"] = (data["unit"] // 5).astype(int)
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        sa = SunAbraham(cluster="firm", vcov_type="hc2")
        with pytest.raises(ValueError, match="hc2 is one-way only"):
            sa.fit(data, **kwargs)

    def test_hc2_bm_replicate_weights_rejected(self):
        """SA(vcov_type='hc2_bm' or 'hc2') + replicate-weight survey raises NotImplementedError."""
        from diff_diff.survey import SurveyDesign

        data = self._panel()
        # Build a minimal BRR replicate-weight design (unit-constant weights)
        data["w"] = 1.0
        rep_cols = []
        for j in range(4):
            colname = f"r{j}"
            data[colname] = 1.0
            rep_cols.append(colname)
        sd = SurveyDesign(
            weights="w",
            replicate_weights=rep_cols,
            replicate_method="BRR",
        )
        kwargs = dict(
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=sd,
        )
        for vt in ("hc2", "hc2_bm"):
            sa = SunAbraham(vcov_type=vt)
            with pytest.raises(NotImplementedError, match="replicate-weight"):
                sa.fit(data, **kwargs)

    def test_hc1_replicate_weights_path_unchanged(self):
        """SA(vcov_type='hc1') + replicate-weight survey still works (regression
        test that the Part C reject didn't broaden to non-hc2 paths)."""
        from diff_diff.survey import SurveyDesign

        data = self._panel()
        # Unit-constant weights and replicate cols.
        data["w"] = 1.0
        units_sorted = sorted(data["unit"].unique())
        rep_cols = []
        for j, u_drop in enumerate(units_sorted[:5]):
            colname = f"r{j}"
            data[colname] = data["unit"].apply(lambda u: 0.0 if u == u_drop else 1.0).astype(float)
            rep_cols.append(colname)
        sd = SurveyDesign(
            weights="w",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        sa = SunAbraham(vcov_type="hc1")
        res = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=sd,
        )
        assert np.isfinite(res.att)
        # Replicate path → bootstrap-style SE; should be finite
        assert np.isfinite(res.se)

    def test_get_params_includes_vcov_type(self):
        """get_params() returns dict with the new 'vcov_type' key."""
        sa = SunAbraham(vcov_type="hc2_bm")
        params = sa.get_params()
        assert "vcov_type" in params
        assert params["vcov_type"] == "hc2_bm"

    def test_set_params_updates_vcov_type_and_explicit_flag(self):
        """set_params(vcov_type=...) updates both self.vcov_type and _vcov_type_explicit."""
        sa = SunAbraham()  # default hc1; _vcov_type_explicit=False
        assert sa.vcov_type == "hc1"
        assert sa._vcov_type_explicit is False

        sa.set_params(vcov_type="hc2")
        assert sa.vcov_type == "hc2"
        assert sa._vcov_type_explicit is True  # opted out of default

        sa.set_params(vcov_type="hc1")
        assert sa.vcov_type == "hc1"
        assert sa._vcov_type_explicit is False  # back to default

    def test_clone_repeat_fit_idempotent(self):
        """fit() → clone (via get_params/set_params) → re-fit produces identical results.
        Validates per feedback_fit_does_not_mutate_config: fit() doesn't mutate
        configuration; vcov_type and _vcov_type_explicit survive a clone."""
        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        sa1 = SunAbraham(vcov_type="hc2_bm")
        res1 = sa1.fit(data, **kwargs)
        # Clone via get_params → new SunAbraham → set_params
        sa2 = SunAbraham()
        sa2.set_params(**sa1.get_params())
        res2 = sa2.fit(data, **kwargs)
        assert res1.att == res2.att
        assert res1.se == res2.se
        assert sa2.vcov_type == "hc2_bm"
        assert sa2._vcov_type_explicit is True

    def test_invalid_vcov_type_value_rejects(self):
        """Unknown vcov_type raises ValueError; conley is accepted at __init__.

        As of the conley-threading PR, ``vcov_type="conley"`` is a valid
        constructor value (coords/cutoff/unit/lag validation is deferred to
        ``fit()`` via ``_validate_conley_estimator_inputs``).
        """
        with pytest.raises(ValueError, match="vcov_type must be one of"):
            SunAbraham(vcov_type="foo")
        est = SunAbraham(vcov_type="conley")
        assert est.vcov_type == "conley"

    def test_survey_design_rejects_non_hc1_vcov_type(self):
        """SA(vcov_type ∈ {classical, hc2, hc2_bm}) + survey_design= raises.

        Survey-design TSL (or replicate-weight refit) variance overrides
        the analytical sandwich family, so requesting a non-HC1 analytical
        family under a survey design would either silently discard the
        request OR downgrade unit-level PSUs to per-observation PSUs
        (the auto-cluster guard for one-way families drops cluster_var=None
        before survey-PSU injection). Explicit reject preserves the
        contract.
        """
        from diff_diff.survey import SurveyDesign

        data = self._panel()
        data["w"] = 1.0
        sd = SurveyDesign(weights="w")
        for vt in ("classical", "hc2", "hc2_bm"):
            sa = SunAbraham(vcov_type=vt)
            with pytest.raises(NotImplementedError, match="survey_design"):
                sa.fit(
                    data,
                    outcome="outcome",
                    unit="unit",
                    time="time",
                    first_treat="first_treat",
                    survey_design=sd,
                )

    def test_hc1_survey_design_preserves_unit_psu_injection(self):
        """SA(vcov_type='hc1') + survey_design= (no explicit PSU/cluster)
        injects unit as PSU; verifies n_psu == n_units and df_survey > 0.

        Regression test for the P1-A cascade bug: prior to the survey-
        reject contract, non-HC1 fits would drop the auto-cluster
        BEFORE PSU injection, downgrading n_psu from n_units to n_obs.
        HC1 must still inject unit-as-PSU correctly.
        """
        from diff_diff.survey import SurveyDesign

        data = self._panel()
        data["w"] = 1.0
        sd = SurveyDesign(weights="w")
        sa = SunAbraham(vcov_type="hc1")  # default; auto-cluster fires
        res = sa.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=sd,
        )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        # Survey metadata should record unit-level PSUs (n_psu == n_units),
        # NOT per-observation PSUs (n_psu == n_obs). On the panel: 40
        # units × 8 periods = 320 obs.
        assert res.survey_metadata is not None
        n_units = data["unit"].nunique()
        assert res.survey_metadata.n_psu == n_units, (
            f"Expected n_psu == n_units ({n_units}); "
            f"got {res.survey_metadata.n_psu}. If this is n_obs ({len(data)}), "
            "the unit-as-PSU injection regressed."
        )
        # df_survey should be n_psu - n_strata. No explicit strata → n_strata
        # defaults to 1 → df_survey == n_psu - 1 == n_units - 1. Asserting
        # both n_psu and df_survey guards against a regression where one is
        # computed correctly but the other is downgraded (e.g. n_psu=40 but
        # df_survey=319 would suggest df was computed against n_obs).
        assert res.survey_metadata.df_survey == n_units - 1, (
            f"Expected df_survey == n_psu - 1 == {n_units - 1}; "
            f"got {res.survey_metadata.df_survey}."
        )

    def test_vcov_type_propagated_to_results(self):
        """SunAbrahamResults.vcov_type reflects the fit-time configuration.

        Per the P1-B fix: downstream consumers need to know which
        variance family generated the SEs (matters for survey
        precedence claims, bootstrap-vs-analytical distinctions, etc.).
        """
        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        for vt in ("hc1", "classical", "hc2", "hc2_bm"):
            sa = SunAbraham(vcov_type=vt)
            res = sa.fit(data, **kwargs)
            assert hasattr(
                res, "vcov_type"
            ), "SunAbrahamResults must expose vcov_type for downstream consumers"
            assert res.vcov_type == vt, f"Expected res.vcov_type == {vt!r}; got {res.vcov_type!r}"

    def test_hc2_bm_routes_through_full_dummy_path(self):
        """Sanity: hc2_bm coefficient on cohort effect matches the hc2 path
        coefficient (FWL preserves the cohort coefficient; only the SE differs
        across vcov families). Verifies the full-dummy auto-route preserves
        cohort_effects extraction (intercept-offset indexing)."""
        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        res_hc1 = SunAbraham(vcov_type="hc1").fit(data, **kwargs)
        res_hc2 = SunAbraham(vcov_type="hc2").fit(data, **kwargs)
        res_hc2_bm = SunAbraham(vcov_type="hc2_bm").fit(data, **kwargs)
        # ATT should match across all vcov families (FWL)
        assert np.isclose(res_hc1.att, res_hc2.att, atol=1e-12)
        assert np.isclose(res_hc1.att, res_hc2_bm.att, atol=1e-12)

    def test_hc2_robustness_value_differs_from_within_transform(self):
        """Confirms hc2 routes through full-dummy: the SE differs from a manual
        within-transform HC2 (sanity check that the auto-route is active, not
        silently using within-transform)."""
        from diff_diff.linalg import solve_ols
        from diff_diff.utils import within_transform as _within_transform_util

        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        res_hc2 = SunAbraham(vcov_type="hc2").fit(data, **kwargs)

        # Manually construct the within-transform HC2 for comparison:
        # this is what SA WOULD compute if Part G didn't auto-route.
        df = data.copy()
        df["_rel_time"] = np.where(df["first_treat"] > 0, df["time"] - df["first_treat"], -999)
        treatment_groups = sorted(g for g in df["first_treat"].unique() if g > 0)
        all_rel = sorted(e for e in df.loc[df["first_treat"] > 0, "_rel_time"].unique() if e != -1)
        interaction_cols = []
        for g in treatment_groups:
            for e in all_rel:
                name = f"_D_{g}_{e}"
                ind = ((df["first_treat"] == g) & (df["_rel_time"] == e)).astype(float)
                if ind.sum() > 0:
                    df[name] = ind
                    interaction_cols.append(name)
        df_dm = _within_transform_util(
            df, ["outcome"] + interaction_cols, "unit", "time", suffix="_dm"
        )
        X_dm = df_dm[[f"{c}_dm" for c in interaction_cols]].values
        y_dm = df_dm["outcome_dm"].values
        _, _, vcov_within = solve_ols(X_dm, y_dm, vcov_type="hc2")
        # Within-transform HC2 SE for first interaction column
        within_se = float(np.sqrt(vcov_within[0, 0]))

        # SA's full-dummy HC2 SE for the same target should differ from
        # within_se (different hat matrix → different leverage correction).
        # Pick any present cohort × event-time interaction.
        target_key = next(iter(res_hc2.cohort_effects))
        sa_se = res_hc2.cohort_effects[target_key]["se"]
        assert not np.isclose(sa_se, within_se, atol=1e-6), (
            f"SA hc2 SE ({sa_se}) too close to within-transform HC2 ({within_se}); "
            "Part G full-dummy auto-route may not be active."
        )

    def test_point_estimates_invariant_across_vcov_type_with_covariates(self):
        """FWL invariance: cohort effects + overall ATT identical across all
        vcov_type values when a covariate is present.

        The new full-dummy branch is a manual second implementation of SA's
        regression design. FWL preserves coefficients/residuals across the
        within-transform vs full-dummy choice, so vcov_type must not change
        the point estimates — only the SEs. This guards against a
        regression in the new design-builder that would silently change
        the estimator (not just the SEs) when covariates are passed.
        """
        data = self._panel()
        # Add a time-varying covariate uncorrelated with the treatment
        rng = np.random.default_rng(7)
        data["x"] = rng.normal(0, 1, size=len(data))
        kwargs = dict(
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
            covariates=["x"],
        )
        results = {}
        for vt in ("hc1", "classical", "hc2", "hc2_bm"):
            results[vt] = SunAbraham(vcov_type=vt).fit(data, **kwargs)
        # Overall ATT and event_study effects should match across vcov_type
        for vt in ("classical", "hc2", "hc2_bm"):
            assert np.isclose(results["hc1"].att, results[vt].att, atol=1e-10), (
                f"overall_att diverges between hc1 ({results['hc1'].att}) "
                f"and {vt} ({results[vt].att}); covariate threading "
                "regression in the full-dummy design-builder."
            )
            for e in results["hc1"].event_study_effects:
                hc1_eff = results["hc1"].event_study_effects[e]["effect"]
                vt_eff = results[vt].event_study_effects[e]["effect"]
                assert np.isclose(
                    hc1_eff, vt_eff, atol=1e-10
                ), f"event_study[{e}] effect diverges: hc1={hc1_eff}, {vt}={vt_eff}"

    def test_cluster_missing_column_raises_across_vcov_types(self):
        """Explicit cluster= referencing a missing column must raise, not
        silently downgrade clustered inference to one-way.

        Regression test for the cluster-resolution cascade: the survey-
        path fix that tolerates `cluster_var=None` for explicit one-way
        families (hc2, classical) would, without this guard, also treat
        a missing user-supplied cluster as cluster_var=None, silently
        producing HC1-no-cluster / HC2-singleton / classical SEs
        instead of the requested cluster-robust inference. Must error
        upfront for at least hc1, classical, hc2, hc2_bm.
        """
        data = self._panel()
        for vt in ("hc1", "classical", "hc2", "hc2_bm"):
            sa = SunAbraham(cluster="nonexistent_col", vcov_type=vt)
            with pytest.raises(ValueError, match="cluster column"):
                sa.fit(
                    data,
                    outcome="outcome",
                    unit="unit",
                    time="time",
                    first_treat="first_treat",
                )

    def test_cluster_na_values_raise_across_vcov_types(self):
        """Cluster columns with NA/NaN values must raise — otherwise
        the meat-side `groupby(cluster_ids)` drops NA rows while
        `np.unique(cluster_ids)` still counts the NA group, producing
        silently-malformed cluster-robust SEs.

        Per codex CI R4: column-existence validation is insufficient
        — must also validate non-NA values upfront.
        """
        data = self._panel()
        # Add a cluster column with NA values in some rows
        data["my_cluster"] = data["unit"].astype("Int64")
        data.loc[data.index[:5], "my_cluster"] = pd.NA
        for vt in ("hc1", "hc2_bm"):
            sa = SunAbraham(cluster="my_cluster", vcov_type=vt)
            with pytest.raises(ValueError, match="NA/NaN values"):
                sa.fit(
                    data,
                    outcome="outcome",
                    unit="unit",
                    time="time",
                    first_treat="first_treat",
                )

    def test_bootstrap_finite_and_point_estimates_invariant(self, ci_params):
        """Bootstrap (n_bootstrap > 0) coverage for the new vcov_type paths.

        Both `_run_bootstrap` and `_run_rao_wu_bootstrap` re-enter
        `_fit_saturated_regression(..., vcov_type=self.vcov_type)`, so
        bootstrap fits with the new families execute the new full-dummy
        plumbing on every refit. This test asserts:
          1. Bootstrap output is finite for each vcov_type
          2. Point estimates (overall ATT, event-study effects) are
             invariant across vcov_type at the same seed (FWL)
        The bootstrap SE may legitimately differ across vcov_type because
        the multiplier-bootstrap inputs depend on the per-fit residuals,
        but the per-fit residuals are FWL-invariant; the SE divergence
        comes from numerical precision in the iterated refits.
        """
        n_boot = ci_params.bootstrap(50)
        data = self._panel()
        kwargs = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        results = {}
        for vt in ("hc1", "classical", "hc2", "hc2_bm"):
            results[vt] = SunAbraham(vcov_type=vt, n_bootstrap=n_boot, seed=42).fit(data, **kwargs)
            # Bootstrap outputs must be finite for each family
            assert np.isfinite(
                results[vt].att
            ), f"overall_att non-finite for vcov_type={vt} under bootstrap"
            assert np.isfinite(results[vt].se), f"bootstrap SE non-finite for vcov_type={vt}"
        # Point estimates must match across vcov_type (FWL preserves them
        # across within-transform vs full-dummy refits).
        for vt in ("classical", "hc2", "hc2_bm"):
            assert np.isclose(results["hc1"].att, results[vt].att, atol=1e-10), (
                f"Bootstrap overall_att diverges: hc1={results['hc1'].att}, "
                f"{vt}={results[vt].att}. Bootstrap refits in the new "
                "full-dummy branch are not FWL-invariant."
            )


class TestAbsorbedCovariateSnap:
    """A unit-constant covariate is spanned by the unit FE: it must snap to
    zero (deterministic drop + cause warning) instead of leaving a junk
    column that perturbs the IW estimates (REGISTRY 'Absorbed FE')."""

    @staticmethod
    def _panel(seed=0, with_cov=False):
        rng = np.random.default_rng(seed)
        n_units, n_periods = 90, 8
        unit = np.repeat(np.arange(n_units), n_periods)
        time = np.tile(np.arange(n_periods), n_units)
        first = np.repeat(rng.choice([0, 4, 5], n_units), n_periods)
        d = (first > 0) & (time >= first)
        y = 0.3 * d + rng.normal(size=unit.size)
        df = pd.DataFrame({"y": y, "unit": unit, "time": time, "first_treat": first})
        if with_cov:
            df["xc"] = np.repeat(rng.normal(size=n_units), n_periods)
        return df

    def test_unit_constant_covariate_snaps_att_unaffected(self):
        base_df = self._panel(seed=42)
        cov_df = self._panel(seed=42, with_cov=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = SunAbraham().fit(
                base_df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )
        with pytest.warns(UserWarning, match="collinear with the absorbed"):
            res = SunAbraham().fit(
                cov_df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="first_treat",
                covariates=["xc"],
            )
        # snapped covariate -> dropped -> identical to the no-covariate design
        assert res.att == pytest.approx(base.att, abs=1e-10)


class TestSunAbrahamDfConvention:
    """The three-value df_convention knob on SunAbraham (3.9 / M-127, the D4 fix).

    Modeled on tests/test_estimators_vcov_type.py::TestDfConvention. Cells and
    aggregates share ONE df source per fit; att/se/t never move across values.
    """

    @staticmethod
    def _panel(seed=3):
        rng = np.random.default_rng(seed)
        rows = []
        for u in range(60):
            ft = [0, 4, 6][u % 3]
            for t in range(1, 9):
                eff = 0.7 if (ft and t >= ft) else 0.0
                rows.append(
                    dict(
                        unit=u,
                        time=t,
                        first_treat=ft,
                        outcome=0.3 * u / 60 + 0.1 * t + eff + rng.standard_normal() * 0.6,
                    )
                )
        return pd.DataFrame(rows)

    _kw = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")

    def test_default_is_t_g_minus_1_not_z(self):
        """The 4.0 default: aggregates use t(G-1) (M-128), not z and not the
        residual df; explicit "residual" keeps the D4-fix t(saturated
        residual df)."""
        data = self._panel()
        res = SunAbraham().fit(data, **self._kw)
        p_z = 2 * stats.norm.sf(abs(res.t_stat))
        assert res.p_value != p_z
        G = data["unit"].nunique()
        assert res.inference_df == G - 1
        assert res.p_value == pytest.approx(2 * stats.t.sf(abs(res.t_stat), G - 1), rel=1e-12)
        # every ES row shares the same G-1 df (one df source)
        assert set(res.event_study_df.values()) == {float(G - 1)}
        rr = SunAbraham(df_convention="residual").fit(data, **self._kw)
        dfres = rr.inference_df
        assert dfres is not None and dfres > G - 1
        assert rr.p_value == pytest.approx(2 * stats.t.sf(abs(rr.t_stat), dfres), rel=1e-12)
        assert set(rr.event_study_df.values()) == {dfres}

    def test_cluster_matches_hand_reconstructed_g_minus_1(self):
        data = self._panel()
        r0 = SunAbraham(df_convention="residual").fit(data, **self._kw)
        r1 = SunAbraham(df_convention="cluster").fit(data, **self._kw)
        G = data["unit"].nunique()
        assert r1.att == r0.att and r1.se == r0.se
        assert r1.t_stat == r0.t_stat
        assert r1.p_value == pytest.approx(2 * stats.t.sf(abs(r1.t_stat), G - 1), rel=1e-12)
        lo, hi = r1.conf_int
        crit = stats.t.ppf(0.975, G - 1)
        assert lo == pytest.approx(r1.att - crit * r1.se, rel=1e-12)
        assert hi == pytest.approx(r1.att + crit * r1.se, rel=1e-12)
        assert r1.inference_df == G - 1
        assert set(r1.event_study_df.values()) == {float(G - 1)}

    def test_normal_reproduces_z_on_aggregates(self):
        """'normal' = deliberate z at the fallback level (the pre-3.9 numbers)."""
        data = self._panel()
        r0 = SunAbraham().fit(data, **self._kw)
        rn = SunAbraham(df_convention="normal").fit(data, **self._kw)
        assert rn.att == r0.att and rn.se == r0.se
        assert rn.p_value == pytest.approx(2 * stats.norm.sf(abs(rn.t_stat)), rel=1e-14)
        assert rn.inference_df is None
        # provenance: z rows record NaN
        assert all(np.isnan(v) for v in rn.event_study_df.values())

    def test_bm_dof_precedence_over_knob(self):
        """hc2_bm BM contrast DOF wins under every knob value."""
        data = self._panel()
        r_res = SunAbraham(vcov_type="hc2_bm", df_convention="residual").fit(data, **self._kw)
        r_clu = SunAbraham(vcov_type="hc2_bm", df_convention="cluster").fit(data, **self._kw)
        assert r_res.p_value == r_clu.p_value
        assert r_res.conf_int == r_clu.conf_int

    def test_survey_df_precedence_over_knob(self):
        """Survey design df wins under EVERY knob value: the three fits are
        bit-identical on inference and share the finite survey-df provenance
        (the knob is never consulted on surveyed fits)."""
        from diff_diff.survey import SurveyDesign

        data = self._panel()
        data["w"] = 1.0 + (data["unit"] % 5) * 0.2
        data["stratum"] = data["unit"] % 4
        sd = SurveyDesign(weights="w", strata="stratum", psu="unit")
        fits = {
            conv: SunAbraham(df_convention=conv).fit(data, survey_design=sd, **self._kw)
            for conv in ("residual", "cluster", "normal")
        }
        base = fits["residual"]
        assert base.inference_df is not None and np.isfinite(base.inference_df)
        for conv in ("cluster", "normal"):
            r = fits[conv]
            assert r.p_value == base.p_value
            assert r.conf_int == base.conf_int
            assert r.inference_df == base.inference_df
            assert r.event_study_df == base.event_study_df

    def test_bootstrap_clears_inference_df(self):
        """Percentile bootstrap p/CI never used a df: the scalar clears."""
        res = SunAbraham(n_bootstrap=20, seed=1).fit(self._panel(), **self._kw)
        assert res.inference_df is None
        assert res.event_study_df is None  # existing channel-clearing convention

    def test_validation_and_transactional_set_params(self):
        with pytest.raises(ValueError, match="df_convention"):
            SunAbraham(df_convention="bogus")
        est = SunAbraham()
        with pytest.raises(ValueError, match="df_convention"):
            est.set_params(df_convention="bogus", alpha=0.10)
        assert est.df_convention == "cluster" and est.alpha == 0.05
        # Valid value + unknown key: the unknown-key rejection must also
        # leave the estimator fully unchanged (no partial application).
        before = est.get_params()
        with pytest.raises(ValueError, match="Unknown parameter"):
            est.set_params(df_convention="normal", nonexistent_param=1)
        assert est.get_params() == before

    def test_get_params_roundtrip_and_repeat_fit(self):
        est = SunAbraham(df_convention="residual")
        assert est.get_params()["df_convention"] == "residual"
        clone = SunAbraham(**est.get_params())
        data = self._panel()
        r1 = clone.fit(data, **self._kw)
        p1, d1 = r1.p_value, r1.inference_df
        r2 = clone.fit(data, **self._kw)
        assert r2.p_value == p1 and r2.inference_df == d1
        assert clone.df_convention == "residual"


@pytest.fixture(scope="module")
def alpha_fitted():
    data = generate_staggered_data()
    return SunAbraham().fit(
        data, outcome="outcome", unit="unit", time="time", first_treat="first_treat"
    )


class TestSummaryAlphaContract:
    """summary(alpha=...) never recomputes stored inference.

    Family-wide guard (results_base._require_fit_alpha): a non-fit alpha
    raises instead of silently relabeling the confidence-interval header
    over fit-time stored intervals; alpha=0.0 (previously swallowed by the
    falsy `alpha or self.alpha` idiom) now raises too.
    """

    @pytest.mark.parametrize("bad_alpha", [0.10, 0.0])
    def test_summary_rejects_non_fit_alpha(self, alpha_fitted, bad_alpha):
        with pytest.raises(ValueError, match="never recomputes"):
            alpha_fitted.summary(alpha=bad_alpha)

    def test_summary_accepts_fit_alpha(self, alpha_fitted):
        assert alpha_fitted.summary(alpha=alpha_fitted.alpha) == alpha_fitted.summary()


# ---------------------------------------------------------------------------
# Per-cohort reference, cohorts without a pre-period, identification guard
# ---------------------------------------------------------------------------

_ID_KW = dict(outcome="y", unit="unit", time="time", first_treat="g")


def _tau(e):
    """True effect at relative period ``e`` (zero before treatment)."""
    return 2.0 + 0.5 * e if e >= 0 else 0.0


def _ident_panel(noise=0.0, seed=0, n_units=90, cohorts=(0, 3, 5), n_periods=8):
    """Unit effect + linear time trend + effect ``2 + 0.5 e``; noise sd ``noise``."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        g = cohorts[i % len(cohorts)]
        alpha = rng.normal()
        for t in range(1, n_periods + 1):
            y = alpha + 0.3 * t + rng.normal(scale=noise) if noise else alpha + 0.3 * t
            rows.append((i, t, g, y + (_tau(t - g) if g and t >= g else 0.0)))
    return pd.DataFrame(rows, columns=["unit", "time", "g", "y"])


def _fit_id(data, est=None, **fit_kwargs):
    """Fit and return (results, list of UserWarning texts)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = SunAbraham(**(est or {})).fit(data, **_ID_KW, **fit_kwargs)
    texts = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    return res, texts


def _oracle_refs(data, anticipation=0):
    """Independent re-derivation of the per-cohort reference rule."""
    comparison = set(data.loc[data["g"] == 0, "time"])
    e_ref = -1 - anticipation
    refs = {}
    for g in sorted(x for x in data["g"].unique() if x > 0):
        rel = set((data.loc[data["g"] == g, "time"] - g).tolist())
        pre = sorted((e for e in rel if e < -anticipation), reverse=True)
        candidates = ([e_ref] if e_ref in rel else []) + [e for e in pre if e != e_ref]
        usable = [e for e in candidates if g + e in comparison]
        refs[g] = (usable or candidates or [None])[0]
    return refs


def _oracle_unidentified(data, refs):
    """Cells with a nonzero entry in the null space of the explicit-dummy design."""
    d = data.reset_index(drop=True)
    rel = d["time"] - d["g"]
    # A cell is a (cohort, relative period) other than the cohort's reference
    # and other than e = -1, which is never an estimated period.
    cells = sorted(
        {(int(g), int(e)) for g, e in zip(d["g"], rel) if g > 0 and e != refs[g] and e != -1}
    )
    cell_cols = [((d["g"] == g) & (rel == e)).astype(float).values for g, e in cells]
    X = np.column_stack(
        cell_cols
        + [pd.get_dummies(d["unit"], dtype=float).values]
        + [pd.get_dummies(d["time"], dtype=float).values]
    )
    # full_matrices=True: a sparse panel has fewer rows than columns, and the
    # economy SVD would silently omit null directions.
    _, s, vt = np.linalg.svd(X, full_matrices=True)
    rank = int((s > 1e-9 * s.max()).sum())
    null = vt[rank:].T
    return {c for c, row in zip(cells, null[: len(cells)]) if np.abs(row).max() > 1e-7}, cells


def _nan_cells(res):
    return {
        (int(g), int(e)) for (g, e), v in res.cohort_effects.items() if not np.isfinite(v["effect"])
    }


def _true_att(data, res):
    """Truth for the overall ATT: post rows weighted by treated observations."""
    rel = (data["time"] - data["g"])[data["g"] > 0]
    post = [e for e in res.event_study_effects if e >= 0]
    n = np.array([(rel == e).sum() for e in post], dtype=float)
    return float(np.sum(n * np.array([_tau(e) for e in post])) / n.sum())


def _gap_panel(noise=0.0, seed=0):
    d = _ident_panel(noise=noise, seed=seed)
    return d[~((d["g"] == 5) & (d["time"] == 4))]  # cohort 5 unobserved at e = -1


def _nt_absent_panel(noise=0.0, seed=0, period=6):
    d = _ident_panel(noise=noise, seed=seed)
    return d[~((d["g"] == 0) & (d["time"] == period))]


def _split_cohort_panel(noise=0.0):
    """Cohort 5's units are observed at two disjoint sets of periods."""
    d = _ident_panel(noise=noise)
    even = d["unit"] % 2 == 0
    drop = (d["g"] == 5) & ((even & ~d["time"].isin([1, 3])) | (~even & d["time"].isin([1, 3, 4])))
    return d[~drop]


class TestSunAbrahamCohortReference:
    """A cohort not observed at e = -1 - anticipation; cohorts with no pre-period."""

    @pytest.mark.parametrize(
        "case",
        [
            "gap",
            "treated_at_first_period",
            "first_observed_at_zero",
            "anticipation",
            "no_comparison_at_reference",
        ],
    )
    def test_exact_recovery_noiseless(self, case):
        d = _ident_panel()
        est = {}
        if case == "gap":
            data, fitted = _gap_panel(), _gap_panel()
        elif case == "treated_at_first_period":
            data = pd.concat([d[d["g"] != 3], d[d["g"] == 3].assign(g=1)])
            # recompute outcomes for the relabelled cohort so the truth holds
            data = data.assign(
                y=lambda x: x["y"]
                - np.where((x["g"] == 1) & (x["time"] >= 3), [_tau(t - 3) for t in x["time"]], 0.0)
                + np.where(x["g"] == 1, [_tau(t - 1) for t in x["time"]], 0.0)
            )
            fitted = data[data["g"] != 1]
        elif case == "first_observed_at_zero":
            data = d[~((d["g"] == 3) & (d["time"] < 3))]
            fitted = data[data["g"] != 3]
        elif case == "no_comparison_at_reference":
            # Never-treated units are absent at t = 4, cohort 5's e = -1: the
            # cohort is normalized at e = -2 (t = 3) instead, and everything
            # stays identified.
            data = fitted = _nt_absent_panel(period=4)
        else:
            est = {"anticipation": 1}
            data = d[~((d["g"] == 3) & (d["time"] == 1))]  # no row at e <= -2
            fitted = data[data["g"] != 3]
        res, texts = _fit_id(data, est=est)
        assert not any("rank" in t.lower() or "not identified by" in t for t in texts)
        if case == "no_comparison_at_reference":
            assert any("cohort 5: -2" in t for t in texts)
            assert res.reference_event_times == (-2, -1)
        assert np.isfinite(res.att)
        for (g, e), v in res.cohort_effects.items():
            assert abs(v["effect"] - _tau(e)) < 1e-9, (g, e, v["effect"])
        for e, v in res.event_study_effects.items():
            assert abs(v["effect"] - _tau(e)) < 1e-9, (e, v["effect"])
        assert abs(res.att - _true_att(fitted, res)) < 1e-9

    @pytest.mark.parametrize("n_bootstrap", [0, 40])
    def test_exclusion_equals_the_reduced_fit(self, n_bootstrap):
        d = _ident_panel(noise=0.5)
        full = d[~((d["g"] == 3) & (d["time"] < 3))]  # cohort 3 has no pre-period
        est = {"n_bootstrap": n_bootstrap, "seed": 11}
        res, texts = _fit_id(full, est=est)
        ref, ref_texts = _fit_id(full[full["g"] != 3], est=est)
        assert any("EXCLUDED" in t and "Cohort(s) 3" in t for t in texts)
        assert not any("EXCLUDED" in t for t in ref_texts)
        assert res.groups == ref.groups == [5]
        assert res.n_obs == ref.n_obs and res.n_treated_units == ref.n_treated_units
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-12)
        assert set(res.event_study_effects) == set(ref.event_study_effects)
        for e, v in res.event_study_effects.items():
            w = ref.event_study_effects[e]
            np.testing.assert_allclose([v["effect"], v["se"]], [w["effect"], w["se"]], rtol=1e-12)
        assert set(res.cohort_effects) == set(ref.cohort_effects)
        for k, v in res.cohort_effects.items():
            np.testing.assert_allclose(v["effect"], ref.cohort_effects[k]["effect"], rtol=1e-12)

    def test_fallback_reference_matches_an_independent_regression(self):
        data = _gap_panel(noise=0.5)
        res, texts = _fit_id(data)
        assert any("cohort 5: -2" in t and "mix normalization bases" in t for t in texts)
        refs = {3: -1, 5: -2}
        d = data.reset_index(drop=True)
        rel = d["time"] - d["g"]
        cells = sorted({(int(g), int(e)) for g, e in zip(d["g"], rel) if g > 0 and e != refs[g]})
        X = np.column_stack(
            [((d["g"] == g) & (rel == e)).astype(float).values for g, e in cells]
            + [pd.get_dummies(d["unit"], dtype=float).values]
            + [pd.get_dummies(d["time"], dtype=float).values[:, 1:]]
        )
        beta = np.linalg.lstsq(X, d["y"].values, rcond=None)[0][: len(cells)]
        assert {(int(g), int(e)) for g, e in res.cohort_effects} == set(cells)
        for (g, e), b in zip(cells, beta):
            np.testing.assert_allclose(
                res.cohort_effects[(g, e)]["effect"], b, rtol=1e-8, atol=1e-10
            )
        # the pooled e = -2 row holds cohort 3 only: cohort 5's cell is its reference
        assert set(res.cohort_weights[-2]) == {3}

    def test_late_pre_period_off_the_common_grid_is_a_pre_period(self):
        # Cohort treated at 12 on a step-4 calendar, observed at 10 but not at 8:
        # e = -2 is before treatment, so the cohort is kept and normalized there.
        d = _ident_panel(n_units=60, cohorts=(0, 3))
        d[["time", "g"]] = d[["time", "g"]] * 4
        extra = d[d["time"] == 8].assign(time=10)
        extra = extra.assign(y=extra["y"] + 0.3 * 0.5)
        # never-treated units need the extra period too, or its cells are unidentified
        data = pd.concat([d[~((d["g"] == 12) & (d["time"] == 8))], extra])
        res, texts = _fit_id(data.sort_values(["unit", "time"]))
        assert any("cohort 12: -2" in t for t in texts)
        assert res.reference_event_times == (-2,)
        assert res.reference_period == -2 and res.reference_observed
        for (g, e), v in res.cohort_effects.items():
            assert abs(v["effect"] - _tau(e / 4)) < 1e-9

    def test_every_cohort_without_a_pre_period_raises(self):
        d = _ident_panel()
        data = d[~((d["g"] > 0) & (d["time"] < d["g"]))]
        with pytest.raises(ValueError, match="only\\s+treated cohorts"):
            SunAbraham().fit(data, **_ID_KW)

    def test_no_never_treated_error_keeps_precedence(self):
        d = _ident_panel()
        data = d[(d["g"] > 0) & (d["time"] >= d["g"])]  # no controls AND no pre-period
        with pytest.raises(ValueError, match="No never-treated units"):
            SunAbraham().fit(data, **_ID_KW)

    @pytest.mark.parametrize("vcov_type", ["hc1", "hc2_bm", "classical"])
    def test_variance_families_agree_on_point_estimates(self, vcov_type):
        base, _ = _fit_id(_gap_panel(noise=0.5))
        res, _ = _fit_id(_gap_panel(noise=0.5), est={"vcov_type": vcov_type})
        np.testing.assert_allclose(res.att, base.att, rtol=1e-9)
        assert np.isfinite(res.se) and res.se > 0
        for e, v in res.event_study_effects.items():
            np.testing.assert_allclose(
                v["effect"], base.event_study_effects[e]["effect"], atol=1e-8
            )
            assert np.isfinite(v["se"]) and v["se"] > 0

    def test_conley_reads_coordinates_from_the_reduced_frame(self):
        d = _ident_panel(noise=0.5)
        rng = np.random.default_rng(4)
        loc = {u: (rng.uniform(30, 45), rng.uniform(-100, -80)) for u in d["unit"].unique()}
        d = d.assign(lat=d["unit"].map(lambda u: loc[u][0]), lon=d["unit"].map(lambda u: loc[u][1]))
        full = d[~((d["g"] == 3) & (d["time"] < 3))]
        est = dict(
            vcov_type="conley",
            conley_coords=("lat", "lon"),
            conley_cutoff_km=500.0,
            conley_lag_cutoff=1,
        )
        res, texts = _fit_id(full, est=est)
        ref, _ = _fit_id(full[full["g"] != 3], est=est)
        assert any("EXCLUDED" in t for t in texts)
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-12)


class TestSunAbrahamReferenceFields:
    """reference_event_times / reference_period and the pre-trends consumer."""

    def test_balanced_fit_records_the_single_reference(self):
        res, texts = _fit_id(_ident_panel(noise=0.5))
        assert res.reference_event_times == (-1,)
        assert res.reference_period == -1 and res.reference_observed
        assert not any("normalized at their latest" in t for t in texts)
        frame = res.to_dataframe()
        ref_rows = frame[frame["is_reference"]]
        assert ref_rows["event_time"].tolist() == [-1] and ref_rows["att"].tolist() == [0.0]

    def test_mixed_references_are_recorded_and_refused_by_pretrends(self):
        from diff_diff import DiagnosticReport, compute_pretrends_power

        res, _ = _fit_id(_gap_panel(noise=0.5))
        assert res.reference_event_times == (-2, -1)
        assert res.reference_period == -1 and res.reference_observed
        # e = -2 is an ESTIMATED row here (cohort 3), not a reference row
        frame = res.to_dataframe()
        assert frame.loc[frame["is_reference"], "event_time"].tolist() == [-1]
        with pytest.raises(ValueError, match="DISTINCT normalization\\s+bases"):
            compute_pretrends_power(res)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            section = DiagnosticReport(res).to_dict()["pretrends_power"]
        assert section["status"] == "error"
        assert "DISTINCT normalization" in section["reason"]

    def test_balanced_pretrends_is_unchanged_by_the_new_field(self):
        import dataclasses

        from diff_diff import compute_pretrends_power

        res, _ = _fit_id(_ident_panel(noise=0.5))
        legacy = dataclasses.replace(res, reference_event_times=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new, old = compute_pretrends_power(res), compute_pretrends_power(legacy)
        # The deterministic inputs are identical; the MDV itself comes from a
        # simulated box probability and is compared to its Monte Carlo noise.
        np.testing.assert_array_equal(new.violation_weights, old.violation_weights)
        np.testing.assert_array_equal(new.vcov, old.vcov)
        np.testing.assert_array_equal(new.pre_period_effects, old.pre_period_effects)
        assert new.covariance_source == old.covariance_source == "full_pre_period_vcov"
        assert new.mdv == pytest.approx(old.mdv, rel=1e-3)

    @pytest.mark.parametrize("layout", ["single_cohort_gap", "biennial"])
    def test_shared_fallback_reference_becomes_the_anchor(self, layout):
        from diff_diff import compute_pretrends_power

        if layout == "single_cohort_gap":
            d = _ident_panel(noise=0.5, n_units=60, cohorts=(0, 5))
            data = d[~((d["g"] == 5) & (d["time"] == 4))]
        else:  # odd periods only: no cohort is observed at e = -1
            d = _ident_panel(noise=0.5, n_units=90, cohorts=(0, 5, 7), n_periods=11)
            data = d[d["time"] % 2 == 1]
        res, texts = _fit_id(data)
        assert res.reference_event_times == (-2,)
        assert res.reference_period == -2 and res.reference_observed
        assert any("normalized at their latest" in t for t in texts)
        assert not any("mix normalization bases" in t for t in texts)
        assert -2 not in res.event_study_effects and -1 not in res.event_study_effects
        frame = res.to_dataframe()
        assert frame.loc[frame["is_reference"], "event_time"].tolist() == [-2]
        # Roth's linear violation is anchored at the true base, -2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pp = compute_pretrends_power(res)
        pre = sorted(e for e in res.event_study_effects if e < 0)
        np.testing.assert_allclose(np.abs(pp.violation_weights), [abs(e + 2) for e in pre])


class TestSunAbrahamIdentificationGuard:
    """Coefficients the observed rows do not identify are NaN, never a wrong number."""

    @pytest.mark.parametrize("builder", [_nt_absent_panel, _split_cohort_panel])
    def test_structured_unidentified_cells_are_nan(self, builder):
        data = builder()
        res, texts = _fit_id(data)
        expected, cells = _oracle_unidentified(data, _oracle_refs(data))
        assert expected  # the panel does exercise the guard
        assert _nan_cells(res) == expected
        assert {(int(g), int(e)) for g, e in res.cohort_effects} == set(cells)
        warning = [t for t in texts if "not identified by the observed rows" in t]
        assert len(warning) == 1
        g, e = sorted(expected)[0]
        assert f"({g}, {e})" in warning[0]
        for (g, e), v in res.cohort_effects.items():
            if (int(g), int(e)) in expected:
                assert np.isnan(v["effect"]) and np.isnan(v["se"])
            else:
                assert abs(v["effect"] - _tau(e)) < 1e-9
        pooled_nan = {e for (_, e) in expected}
        for e, v in res.event_study_effects.items():
            if e in pooled_nan:
                assert np.isnan(v["effect"]) and np.isnan(v["se"])
                assert np.isnan(v["p_value"]) and np.all(np.isnan(v["conf_int"]))
            else:
                assert abs(v["effect"] - _tau(e)) < 1e-9
        if any(e >= 0 for e in pooled_nan):
            assert np.isnan(res.att) and np.isnan(res.se)

    @staticmethod
    def _random_panels():
        base = _ident_panel()
        for seed in range(40):
            rng = np.random.default_rng(seed)
            yield base[rng.random(len(base)) > rng.choice([0.3, 0.6, 0.85])]
        for seed in range(10):  # every unit observed at two adjacent periods
            rng = np.random.default_rng(100 + seed)
            start = rng.integers(1, 8, size=42)
            rows = []
            for i in range(42):
                g = (0, 3, 4)[i % 3]
                alpha = rng.normal()
                for t in (start[i], start[i] + 1):
                    rows.append((i, t, g, alpha + 0.3 * t + (_tau(t - g) if g and t >= g else 0.0)))
            yield pd.DataFrame(rows, columns=["unit", "time", "g", "y"])

    def test_no_wrong_finite_number_on_random_missingness(self):
        n_checked = n_flagged = 0
        for data in self._random_panels():
            refs = _oracle_refs(data)
            data = data[~data["g"].isin([g for g, r in refs.items() if r is None])]
            refs = {g: r for g, r in refs.items() if r is not None}
            if not refs or not (data["g"] == 0).any():
                continue
            res, _ = _fit_id(data)
            expected, cells = _oracle_unidentified(data, refs)
            assert _nan_cells(res) == expected
            for (g, e), v in res.cohort_effects.items():
                if (int(g), int(e)) not in expected:
                    assert abs(v["effect"] - _tau(e)) < 1e-6, (g, e, v["effect"])
            for e, v in res.event_study_effects.items():
                if np.isfinite(v["effect"]):
                    assert abs(v["effect"] - _tau(e)) < 1e-6
            n_checked += 1
            n_flagged += bool(expected)
        assert n_checked >= 40 and n_flagged >= 10

    def test_full_dummy_path_flags_the_same_cells(self):
        for period in (1, 6):
            data = _nt_absent_panel(period=period)
            within, _ = _fit_id(data)
            for vcov_type in ("hc2_bm", "classical"):
                res, _ = _fit_id(data, est={"vcov_type": vcov_type})
                assert _nan_cells(res) == _nan_cells(within) != set()
                for k, v in res.cohort_effects.items():
                    if np.isfinite(v["effect"]):
                        assert abs(v["effect"] - _tau(k[1])) < 1e-9

    def test_rank_deficient_action(self):
        data = _nt_absent_panel()
        with pytest.raises(ValueError, match="rank-deficient.*\\(3, 3\\)"):
            SunAbraham(rank_deficient_action="error").fit(data, **_ID_KW)
        silent, texts = _fit_id(data, est={"rank_deficient_action": "silent"})
        assert not any("not identified" in t or "ank-deficient" in t for t in texts)
        warned, texts = _fit_id(data)
        assert sum("not identified by the observed rows" in t for t in texts) == 1
        assert _nan_cells(silent) == _nan_cells(warned) != set()

    def test_resampling_drops_draws_that_lose_the_reference(self):
        # Cohort 5's reference cell is held by TWO units: a draw without them
        # cannot normalize the cohort. Such draws must be dropped, not
        # entered into the distribution under an arbitrary baseline (which
        # gives SEs of 0.5-0.8 on this nearly noiseless panel).
        d = _ident_panel(noise=1e-6)
        keepers = d.loc[d["g"] == 5, "unit"].unique()[:2]
        data = d[~((d["g"] == 5) & (d["time"] < 5) & ~d["unit"].isin(keepers))]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = SunAbraham(n_bootstrap=199, seed=7).fit(data, **_ID_KW)
        assert any("non-finite bootstrap samples" in str(w.message) for w in caught)
        assert np.isfinite(res.se)
        for e, v in res.event_study_effects.items():
            assert np.isfinite(v["se"]) and v["se"] < 1e-4, (e, v["se"])

    def test_resampling_never_substitutes_the_original_estimate(self):
        # `rank_deficient_action` governs the FULL-SAMPLE fit. A draw that
        # cannot identify a cell must come back NaN and be dropped under every
        # setting. A draw that raises would be dropped whole; before 2026-12 it
        # was replaced by the original estimate, which shrank the SE (0.0751
        # instead of 0.0959 on this panel).
        d = _ident_panel(noise=0.5)
        keepers = d.loc[d["g"] == 5, "unit"].unique()[:2]
        data = d[~((d["g"] == 5) & (d["time"] < 5) & ~d["unit"].isin(keepers))]
        ses = {}
        for action in ("warn", "silent", "error"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = SunAbraham(n_bootstrap=199, seed=7, rank_deficient_action=action).fit(
                    data, **_ID_KW
                )
            texts = [str(w.message) for w in caught]
            assert not any("Bootstrap iteration" in t for t in texts), action
            assert any("non-finite bootstrap samples" in t for t in texts), action
            ses[action] = (res.se, tuple(v["se"] for v in res.event_study_effects.values()))
        assert ses["warn"] == ses["silent"] == ses["error"]
        assert np.isfinite(ses["warn"][0]) and ses["warn"][0] > 0

    @pytest.mark.parametrize("vcov_type", ["hc1", "hc2_bm"])
    def test_every_cell_unidentified_reports_nan(self, vcov_type):
        # One treated cohort (g = 2) and never-treated units observed only at
        # t = 1: the single cell (2, 0) has no comparison row, so no design
        # column is left. That is reported, not raised as "no interactions".
        data = pd.DataFrame(
            {
                "unit": [0, 1, 1, 2, 2],
                "time": [1, 1, 2, 1, 2],
                "g": [0, 2, 2, 2, 2],
                "y": [0.0, 0.5, 3.0, 0.2, 2.9],
            }
        )
        res, texts = _fit_id(data, est={"vcov_type": vcov_type})
        assert sum("not identified by the observed rows" in t and "(2, 0)" in t for t in texts) == 1
        assert _nan_cells(res) == {(2, 0)}
        assert np.isnan(res.cohort_effects[(2, 0)]["se"])
        row = res.event_study_effects[0]
        assert np.isnan(row["effect"]) and np.isnan(row["se"]) and np.isnan(row["p_value"])
        assert np.isnan(res.att) and np.isnan(res.se) and np.isnan(res.p_value)
        assert np.all(np.isnan(res.event_study_vcov))
        silent, texts = _fit_id(
            data, est={"vcov_type": vcov_type, "rank_deficient_action": "silent"}
        )
        assert not any("not identified" in t for t in texts) and np.isnan(silent.att)
        # every inference field is undefined together, under both settings
        from tests.conftest import assert_nan_inference

        for fitted in (res, silent):
            assert_nan_inference(fitted.event_study_effects[0])
            assert_nan_inference(
                {
                    "se": fitted.se,
                    "t_stat": fitted.t_stat,
                    "p_value": fitted.p_value,
                    "conf_int": fitted.conf_int,
                }
            )
        with pytest.raises(ValueError, match="rank-deficient.*\\(2, 0\\)"):
            SunAbraham(vcov_type=vcov_type, rank_deficient_action="error").fit(data, **_ID_KW)

    def test_event_study_covariance_keeps_the_identified_block(self):
        from diff_diff import compute_pretrends_power

        data = _nt_absent_panel(noise=0.5, period=1)  # flags (3, -2) and (5, -4)
        res, _ = _fit_id(data)
        nan_rows = {e for e, v in res.event_study_effects.items() if np.isnan(v["effect"])}
        assert nan_rows == {-4, -2}
        index = list(res.event_study_vcov_index)
        bad = [index.index(e) for e in sorted(nan_rows)]
        good = [i for i in range(len(index)) if i not in bad]
        vcov = res.event_study_vcov
        assert np.all(np.isnan(vcov[bad, :])) and np.all(np.isnan(vcov[:, bad]))
        block = vcov[np.ix_(good, good)]
        assert np.all(np.isfinite(block))
        ses = np.array([res.event_study_effects[index[i]]["se"] for i in good])
        np.testing.assert_allclose(np.sqrt(np.diag(block)), ses, rtol=1e-10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pp = compute_pretrends_power(res, pre_periods=[-3])
        assert pp.covariance_source == "full_pre_period_vcov"
        assert np.isfinite(pp.mdv)

    def test_undefined_variance_is_not_reported_as_zero(self):
        # Full rank, zero residual df: the covariance is undefined (NaN) with
        # no unidentified cell, and must stay NaN in the event-study block.
        data = pd.DataFrame(
            {
                "unit": [0, 0, 1, 1],
                "time": [1, 2, 1, 2],
                "g": [0, 0, 2, 2],
                "y": [0.0, 1.0, 0.5, 3.0],
            }
        )
        res, _ = _fit_id(data, est={"cluster": False})
        assert res.att == pytest.approx(1.5)
        assert np.all(np.isnan(res.event_study_vcov))


class TestStructuralIdentificationHelper:
    """`_structural_identification` against the null space of the design."""

    @staticmethod
    def _call(data, refs, weights=None):
        from diff_diff.sun_abraham import _structural_identification

        rel = sorted({e for g, e in zip(data["g"], data["time"] - data["g"]) if g > 0} - {-1})
        return _structural_identification(
            data["unit"].values, data["time"].values, data["g"].values, rel, refs, -1, weights
        )

    def test_identified_design(self):
        assert self._call(_ident_panel(), {3: -1, 5: -1}) == ([], [])
        assert self._call(_gap_panel(), {3: -1, 5: -2}) == ([], [])

    @pytest.mark.parametrize("builder", [_nt_absent_panel, _split_cohort_panel])
    def test_unidentified_cells_and_minimal_omission(self, builder):
        data = builder()
        refs = _oracle_refs(data)
        omit, unidentified = self._call(data, refs)
        expected, cells = _oracle_unidentified(data, refs)
        assert {(int(g), int(e)) for g, e in unidentified} == expected
        assert len(omit) == 1 and set(omit) <= set(unidentified)
        # leaving `omit` out makes the cell block full rank given the fixed effects
        d = data.reset_index(drop=True)
        rel = d["time"] - d["g"]
        kept = [c for c in cells if c not in {(int(g), int(e)) for g, e in omit}]
        fe = np.column_stack(
            [
                pd.get_dummies(d["unit"], dtype=float).values,
                pd.get_dummies(d["time"], dtype=float).values,
            ]
        )
        X = np.column_stack(
            [((d["g"] == g) & (rel == e)).astype(float).values for g, e in kept] + [fe]
        )
        assert np.linalg.matrix_rank(X) == np.linalg.matrix_rank(fe) + len(kept)

    def test_zero_weight_rows_are_not_observed(self):
        data = _ident_panel()
        weights = np.where(data["g"] == 0, np.where(data["time"] == 4, 0.0, 1.0), 1.0)
        dropped = data[weights > 0]
        refs = {3: -1, 5: -1}
        assert self._call(data, refs, weights) == self._call(dropped, refs)
        assert self._call(data, refs, weights)[1] != []

    def test_matches_the_null_space_on_random_panels(self):
        n_flagged = 0
        for seed in range(200):
            rng = np.random.default_rng(seed)
            cohorts = [(0, 3, 5), (0, 2, 4, 6), (0, 5)][seed % 3]
            base = _ident_panel(n_units=60, cohorts=cohorts)
            data = base[rng.random(len(base)) > rng.choice([0.2, 0.5, 0.8, 0.9, 0.95])]
            refs = _oracle_refs(data)
            data = data[~data["g"].isin([g for g, r in refs.items() if r is None])]
            refs = {g: r for g, r in refs.items() if r is not None}
            if not refs or not (data["g"] == 0).any():
                continue
            _, unidentified = self._call(data, refs)
            expected, _ = _oracle_unidentified(data, refs)
            assert {(int(g), int(e)) for g, e in unidentified} == expected, seed
            n_flagged += bool(expected)
        assert n_flagged >= 40


class TestSunAbrahamIdentificationSurvey:
    """Survey designs: refusal, zero weights, replicate weights."""

    @staticmethod
    def _with_design(data):
        data = data.copy()
        data["w"] = 1.0 + (data["unit"] % 5) * 0.2
        data["stratum"] = data["unit"] % 4
        return data

    @staticmethod
    def _add_replicates(data, n_rep=12, seed=3):
        rng = np.random.default_rng(seed)
        data = data.copy()
        cols = []
        for j in range(n_rep):
            jitter = {u: rng.uniform(0.5, 1.5) for u in data["unit"].unique()}
            data[f"rw{j}"] = data["unit"].map(jitter) * data["w"]
            cols.append(f"rw{j}")
        return data, cols

    def test_cohort_without_a_pre_period_is_refused(self):
        from diff_diff.survey import SurveyDesign

        d = self._with_design(_ident_panel(noise=0.5))
        data = d[~((d["g"] == 3) & (d["time"] < 3))]
        with pytest.raises(NotImplementedError, match="Cohort\\(s\\) 3 .*domain estimation"):
            SunAbraham().fit(data, survey_design=SurveyDesign(weights="w"), **_ID_KW)

    def test_zero_weight_pre_periods_count_as_unobserved(self):
        from diff_diff.survey import SurveyDesign

        # Cohort 3's units observed before treatment all have weight 0; the
        # positive-weight units of the cohort are observed from e = 0 only.
        d = self._with_design(_ident_panel(noise=0.5))
        late = (d["g"] == 3) & (d["unit"] % 2 == 0)
        data = d[~(late & (d["time"] < 3))].copy()
        data.loc[(data["g"] == 3) & (data["unit"] % 2 == 1), "w"] = 0.0
        with pytest.raises(NotImplementedError, match="Cohort\\(s\\) 3 "):
            SunAbraham().fit(data, survey_design=SurveyDesign(weights="w"), **_ID_KW)

    def test_fallback_reference_under_tsl_and_replicate_designs(self):
        from diff_diff.survey import SurveyDesign

        data = self._with_design(_gap_panel(noise=0.5))
        tsl, texts = _fit_id(
            data, survey_design=SurveyDesign(weights="w", strata="stratum", psu="unit")
        )
        assert any("cohort 5: -2" in t for t in texts)
        assert np.isfinite(tsl.se) and tsl.se > 0
        data, cols = self._add_replicates(data)
        rep, _ = _fit_id(
            data,
            survey_design=SurveyDesign(weights="w", replicate_weights=cols, replicate_method="JK1"),
        )
        np.testing.assert_allclose(rep.att, tsl.att, rtol=1e-10)
        assert np.isfinite(rep.se) and rep.se > 0
        assert all(np.isfinite(v["se"]) and v["se"] > 0 for v in rep.event_study_effects.values())

    def test_single_cohort_fallback_under_replicate_weights(self):
        from diff_diff.survey import SurveyDesign

        # The reference period (-2) holds no estimated cell: it must not sit in
        # the replicate vector as a structural NaN.
        d = self._with_design(_ident_panel(noise=0.5, n_units=60, cohorts=(0, 5)))
        data, cols = self._add_replicates(d[~((d["g"] == 5) & (d["time"] == 4))])
        res, _ = _fit_id(
            data,
            survey_design=SurveyDesign(weights="w", replicate_weights=cols, replicate_method="JK1"),
        )
        assert -2 not in res.event_study_effects
        assert np.isfinite(res.se) and res.se > 0
        assert all(np.isfinite(v["se"]) and v["se"] > 0 for v in res.event_study_effects.values())

    def test_zero_weight_cohort_does_not_poison_pooled_rows(self):
        from diff_diff.survey import SurveyDesign

        d = self._with_design(_ident_panel(noise=0.5))
        zeroed = d.copy()
        zeroed.loc[zeroed["g"] == 5, "w"] = 0.0
        res, _ = _fit_id(zeroed, survey_design=SurveyDesign(weights="w"))
        ref, _ = _fit_id(d[d["g"] != 5], survey_design=SurveyDesign(weights="w"))
        np.testing.assert_allclose(res.att, ref.att, rtol=1e-10)
        assert set(res.event_study_effects) == set(ref.event_study_effects)
        for e, v in res.event_study_effects.items():
            np.testing.assert_allclose(v["effect"], ref.event_study_effects[e]["effect"], rtol=1e-9)
            # SEs are not compared: the zero-weight units stay in the design.
            assert np.isfinite(v["se"]) and v["se"] > 0
        assert all(g == 3 for g, _ in res.cohort_effects)

    def test_zero_weight_cell_beside_an_observed_cohort(self):
        from diff_diff.survey import SurveyDesign

        # The only cohort-5 units observed at t = 8 (e = 3) are zero-weight
        # units; cohort 3 is observed there (e = 5 for cohort 3, so e = 3 is
        # pooled from cohort 3's t = 6 cell alone).
        d = self._with_design(_ident_panel(noise=0.5))
        odd5 = (d["g"] == 5) & (d["unit"] % 2 == 1)
        data = d[~((d["g"] == 5) & ~odd5 & (d["time"] == 8))].copy()
        data.loc[(data["g"] == 5) & (data["unit"] % 2 == 1), "w"] = 0.0
        res, _ = _fit_id(data, survey_design=SurveyDesign(weights="w"))
        assert (5, 3) not in res.cohort_effects
        row = res.event_study_effects[3]
        assert np.isfinite(row["effect"]) and np.isfinite(row["se"])
        np.testing.assert_allclose(row["effect"], res.cohort_effects[(3, 3)]["effect"], rtol=1e-12)
        assert np.isfinite(res.att)

    def test_guard_under_replicate_weights_keeps_identified_inference(self):
        from diff_diff.survey import SurveyDesign

        d = self._with_design(_nt_absent_panel(noise=0.5, period=1))
        data, cols = self._add_replicates(d)
        res, _ = _fit_id(
            data,
            survey_design=SurveyDesign(weights="w", replicate_weights=cols, replicate_method="JK1"),
        )
        assert _nan_cells(res) == {(3, -2), (5, -4)}
        for e, v in res.event_study_effects.items():
            if e in (-4, -2):
                assert np.isnan(v["effect"]) and np.isnan(v["se"])
            else:
                assert np.isfinite(v["se"]) and v["se"] > 0, e
        assert np.isfinite(res.att) and np.isfinite(res.se) and res.se > 0
        for k, v in res.cohort_effects.items():
            assert np.isfinite(v["se"]) == np.isfinite(v["effect"])


class TestSunAbrahamBootstrapRowPositions:
    """Both bootstrap paths index rows by POSITION, whatever the frame's index."""

    def _relabelled(self, data):
        shifted = data.copy()
        shifted.index = shifted.index + 1000
        reversed_ = data.copy()
        reversed_.index = np.arange(len(data))[::-1].copy()
        return shifted, reversed_

    def test_pairs_bootstrap_ignores_index_labels(self):
        data = _ident_panel(noise=0.5)
        base, _ = _fit_id(data, est={"n_bootstrap": 40, "seed": 3})
        for other in self._relabelled(data):
            res, _ = _fit_id(other, est={"n_bootstrap": 40, "seed": 3})
            assert res.se == base.se
            for e, v in res.event_study_effects.items():
                assert v["se"] == base.event_study_effects[e]["se"]

    def test_rao_wu_bootstrap_ignores_index_labels(self):
        from diff_diff.survey import SurveyDesign

        data = _ident_panel(noise=0.5)
        data["w"] = 1.0 + (data["unit"] % 5) * 0.2
        data["stratum"] = data["unit"] % 4
        sd = SurveyDesign(weights="w", strata="stratum", psu="unit")
        base, _ = _fit_id(data, est={"n_bootstrap": 40, "seed": 3}, survey_design=sd)
        for other in self._relabelled(data):
            res, _ = _fit_id(other, est={"n_bootstrap": 40, "seed": 3}, survey_design=sd)
            assert res.se == base.se

    def test_bootstrap_with_a_filtered_out_unit(self):
        # A unit treated from the first period has no pre-period, so its rows are
        # filtered out, leaving a frame whose index is no longer 0..n-1.
        data = _ident_panel(noise=0.5)
        data.loc[data["unit"] == 4, "g"] = 1
        res, _ = _fit_id(data, est={"n_bootstrap": 40, "seed": 3})
        assert np.isfinite(res.se) and res.se > 0


_CL_KW = dict(outcome="y", unit="unit", time="t", first_treat="g")


def _cluster_panel(clusters, per_cluster=5, seed=0, shock=1.0):
    """``clusters`` maps cohort to its number of clusters; errors shared in a cluster."""
    rng = np.random.default_rng(seed)
    cohort = np.repeat(list(clusters), list(clusters.values()))
    g = np.repeat(cohort, per_cluster)
    cluster = np.repeat(np.arange(cohort.size), per_cluster)
    y = rng.normal(size=(g.size, 1)) + rng.normal(size=(g.size, 8))
    y = y + shock * rng.normal(size=(cohort.size, 8))[cluster]
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(g.size), 8),
            "cluster": np.repeat(cluster, 8),
            "t": np.tile(np.arange(1, 9), g.size),
            "g": np.repeat(g, 8),
            "w": np.repeat(1.0 + np.arange(g.size) % 3 * 0.5, 8),
            "y": y.ravel(),
        }
    )


def _cluster_fit(data, survey_design=None, covariates=None, **est):
    """The fit and the text of its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = SunAbraham(**est).fit(
            data, **_CL_KW, covariates=covariates, survey_design=survey_design
        )
    return res, [str(w.message) for w in caught]


def _inference(res):
    rows = [res.event_study_effects[e] for e in sorted(res.event_study_effects)]
    cells = [(r["effect"], r["se"], r["p_value"], *r["conf_int"]) for r in rows]
    return np.array([(res.att, res.se, res.p_value, *res.conf_int), *cells], dtype=float)


def _all_nan(res):
    rows = [vars(res), *res.event_study_effects.values()]
    for row in rows:
        assert_nan_inference({k: row[k] for k in ("se", "t_stat", "p_value", "conf_int")})
    assert np.isfinite(res.att)


class TestClusterBootstrap:
    """The pairs bootstrap resamples the clusters that ``cluster`` names."""

    @pytest.mark.parametrize("design", ["plain", "weights", "psu"])
    def test_se_matches_the_analytical_clustered_se(self, design, ci_params):
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({5: 20, 0: 40}, seed=3)
        survey = {
            "plain": None,
            "weights": SurveyDesign(weights="w"),
            "psu": SurveyDesign(weights="w", psu="cluster"),
        }[design]
        cluster = None if design == "psu" else "cluster"
        n_boot = ci_params.bootstrap(199, min_n=199)
        exact, _ = _cluster_fit(data, survey, cluster=cluster)
        boot, _ = _cluster_fit(data, survey, cluster=cluster, n_bootstrap=n_boot, seed=1)
        assert boot.att == pytest.approx(exact.att, rel=1e-10)
        assert boot.se == pytest.approx(exact.se, rel=0.25)  # drawing units: 40% less

    def test_a_draw_holds_whole_clusters(self, monkeypatch):
        # Clusters of 2, 3, 4 and 5 units; the draw takes 0, 0, 3, 2 in label order.
        sizes = {"b": 2, "a": 3, "d": 4, "c": 5}
        data = pd.concat(
            [
                pd.DataFrame(
                    {
                        "unit": f"{name}{i}",
                        "cluster": name,
                        "t": np.arange(1, 9),
                        "g": 5 if name in "ab" else 0,
                        "w": 1.0 + i + 10 * k,
                    }
                )
                for k, (name, size) in enumerate(sizes.items())
                for i in range(size)
            ],
            ignore_index=True,
        )
        data["y"] = np.random.default_rng(0).normal(size=len(data))
        frames = []
        original = SunAbraham._fit_saturated_regression

        def spy(self, df, *args, **kwargs):
            frames.append((df.assign(unit=df[args[1]]), kwargs["survey_weights"]))
            return original(self, df, *args, **kwargs)

        class FixedDraw:
            def choice(self, n, size, replace):
                assert n == 4 and size == 4 and replace
                return np.array([0, 0, 3, 2])

        from diff_diff.survey import SurveyDesign

        monkeypatch.setattr(SunAbraham, "_fit_saturated_regression", spy)
        monkeypatch.setattr(np.random, "default_rng", lambda seed=None: FixedDraw())
        _cluster_fit(data, SurveyDesign(weights="w"), cluster="cluster", n_bootstrap=2)
        (full, _), (draw, weights) = frames[:2]  # then the other draw and the check
        expected = [full[full["cluster"] == name] for name in ("a", "a", "d", "c")]
        for column in ("cluster", "t", "g", "y"):
            assert draw[column].tolist() == pd.concat(expected)[column].tolist()
        np.testing.assert_array_equal(weights, draw["w"])
        # 3 + 3 + 4 + 5 separate units, each with its own eight periods
        assert draw["unit"].nunique() == 15
        assert (draw.groupby("unit")["t"].nunique() == 8).all()
        assert (draw.groupby("unit")["y"].size() == 8).all()

    def test_unit_draws_are_unchanged(self):
        data = _cluster_panel({4: 4, 6: 4, 0: 8}, per_cluster=3, seed=2)
        runs = [
            _cluster_fit(data, cluster=c, n_bootstrap=60, seed=3)[0] for c in (None, False, "unit")
        ]
        np.testing.assert_array_equal(_inference(runs[0]), _inference(runs[1]))
        np.testing.assert_array_equal(_inference(runs[0]), _inference(runs[2]))
        # From the code before clusters were resampled.
        assert runs[0].se == pytest.approx(0.31534382372697384, rel=1e-10)

    def test_labels_and_row_order_do_not_matter(self):
        data = _cluster_panel({4: 6, 6: 6, 0: 12}, per_cluster=3, seed=4)
        est = dict(n_bootstrap=60, seed=5)
        base = _inference(_cluster_fit(data, cluster="cluster", **est)[0])
        assert (base[:, 1] > 0.01).all()
        shuffled = data.sample(frac=1, random_state=0)
        text = data.assign(cluster=data["cluster"].map("c{:03d}".format))
        blank = data.rename(columns={"cluster": ""})
        for frame, name in ((shuffled, "cluster"), (text, "cluster"), (blank, "")):
            other = _inference(_cluster_fit(frame, cluster=name, **est)[0])
            np.testing.assert_allclose(other, base, rtol=1e-8, atol=1e-12)

    @pytest.mark.parametrize("column", ["g", "w"])
    def test_the_cluster_column_may_have_another_role(self, column):
        from diff_diff.survey import SurveyDesign

        cohorts = {4: 3, 5: 3, 6: 3, 0: 6}
        data = _cluster_panel(cohorts, seed=6)
        if column == "w":
            data["w"] = 1.0 + data["cluster"] / 100
        survey = SurveyDesign(weights="w")
        est = dict(n_bootstrap=60, seed=7)
        same, _ = _cluster_fit(data, survey, cluster=column, **est)
        copied, _ = _cluster_fit(data.assign(k=data[column]), survey, cluster="k", **est)
        if column == "g":  # one never-treated cluster
            _all_nan(same)
            _all_nan(copied)
        else:
            assert same.se > 0.01
            np.testing.assert_array_equal(_inference(same), _inference(copied))

    def test_refits_do_not_depend_on_the_cluster_column(self):
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({5: 4, 0: 8}, per_cluster=3, seed=8).assign(one=1)
        est = dict(n_bootstrap=50, seed=9)
        base, _ = _cluster_fit(data, cluster="cluster", **est)
        bm, texts = _cluster_fit(data, cluster="cluster", vcov_type="hc2_bm", **est)
        assert not any("Bootstrap iteration" in t for t in texts)
        assert bm.se == pytest.approx(base.se, rel=1e-8)
        # A design with its own PSU ignores the named cluster.
        survey = SurveyDesign(weights="w", psu="cluster")
        alone, _ = _cluster_fit(data, survey, **est)
        named, texts = _cluster_fit(data, survey, cluster="one", **est)
        assert not any("Bootstrap iteration" in t for t in texts)
        np.testing.assert_array_equal(_inference(named), _inference(alone))

    @pytest.mark.parametrize("strata", [False, True])
    @pytest.mark.parametrize("clusters", [{5: 1, 0: 8}, {5: 8, 0: 1}])
    def test_one_cluster_on_a_side_withholds_inference(self, clusters, strata):
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel(clusters, seed=10).assign(s=1)
        survey = SurveyDesign(weights="w", strata="s") if strata else None
        res, texts = _cluster_fit(data, survey, cluster="cluster", n_bootstrap=50, seed=1)
        _all_nan(res)
        (text,) = [t for t in texts if t.startswith("Without one of the 'cluster' clusters")]
        assert "and the overall ATT cannot be estimated" in text
        two = {k: max(v, 2) for k, v in clusters.items()}
        res, texts = _cluster_fit(
            _cluster_panel(two, seed=10).assign(s=1),
            survey,
            cluster="cluster",
            n_bootstrap=50,
            seed=1,
        )
        assert res.se > 0 and not any("Without one of the" in t for t in texts)

    @pytest.mark.parametrize("n_bootstrap", [0, 30])
    def test_all_never_treated_units_in_one_cluster(self, n_bootstrap):
        # The never-treated cluster has one period, so the regression keeps its coefficients
        # without it (from the later cohort), but there is no fit without never-treated units.
        for n_never, withheld in ((1, True), (2, False)):
            rows = [(u, t, 3 + u // 8, u) for u in range(16) for t in (2, 3)]
            rows += [(u, 2, 0, 16 + u % n_never) for u in range(16, 20)]
            data = pd.DataFrame(rows, columns=["unit", "time", "g", "c"])
            data["y"] = np.random.default_rng(0).normal(size=len(data))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = SunAbraham(cluster="c", n_bootstrap=n_bootstrap, seed=1).fit(
                    data, outcome="y", unit="unit", time="time", first_treat="g"
                )
            told = [str(w.message) for w in caught if "Without one of the 'c'" in str(w.message)]
            assert len(told) == withheld
            assert np.isfinite(res.att) and np.isnan(res.se) == withheld
            assert np.isnan(res.event_study_effects[0]["se"]) == withheld
            if withheld:
                _all_nan(res)

    @pytest.mark.parametrize("design", ["plain", "weights", "strata"])
    def test_an_event_time_on_one_cluster_has_no_inference(self, design):
        from diff_diff.survey import SurveyDesign

        survey = {
            "plain": None,
            "weights": SurveyDesign(weights="w"),
            "strata": SurveyDesign(weights="w", strata="s"),
        }[design]
        est = dict(cluster="cluster", n_bootstrap=60, seed=2)
        # Only the cohort that adopts in period 4 reaches event time 4.
        for early, withheld in ((1, {4}), (2, set())):
            data = _cluster_panel({4: early, 5: 8, 0: 16}, per_cluster=2, seed=16).assign(s=1)
            res, texts = _cluster_fit(data, survey, **est)
            rows = res.event_study_effects
            assert {e for e, row in rows.items() if np.isnan(row["se"])} == withheld
            for e in withheld:
                assert np.isfinite(rows[e]["effect"])
                assert_nan_inference(
                    {k: rows[e][k] for k in ("se", "t_stat", "p_value", "conf_int")}
                )
            told = [t for t in texts if "Without one of the 'cluster' clusters" in t]
            assert len(told) == len(withheld)
            assert all("event time(s) 4 cannot be estimated" in t for t in told)
            assert res.se > 0 and np.isfinite(res.p_value)

    @pytest.mark.parametrize("cohort", [0, 5])
    @pytest.mark.parametrize("strata", [False, True])
    def test_one_cluster_in_the_reference_period_withholds_inference(self, cohort, strata):
        from diff_diff.survey import SurveyDesign

        survey = SurveyDesign(weights="w", strata="s") if strata else None
        data = _cluster_panel({5: 8, 0: 16}, per_cluster=2, seed=18).assign(s=1)
        ids = data.loc[data["g"] == cohort, "cluster"].unique()
        for n_kept in (1, 3):
            gone = (data["t"] == 4) & data["cluster"].isin(ids[n_kept:])
            res, texts = _cluster_fit(
                data[~gone], survey, cluster="cluster", n_bootstrap=99, seed=2
            )
            told = [t for t in texts if "Without one of the 'cluster' clusters" in t]
            if n_kept == 1:
                _all_nan(res)
                assert len(told) == 1
            else:
                assert not told and np.isfinite(_inference(res)).all()

    @pytest.mark.parametrize("design", ["plain", "weights", "strata"])
    def test_the_check_looks_at_each_cohort_behind_an_estimate(self, design):
        from diff_diff.survey import SurveyDesign

        survey = {
            "plain": None,
            "weights": SurveyDesign(weights="w"),
            "strata": SurveyDesign(weights="w", strata="s"),
        }[design]
        # In period 8 only the cohort of period 5 and one comparison cluster are left,
        # so event time 3 needs that cluster. A draw without it still has an estimate
        # when it leaves out the two clusters of that cohort as well.
        data = _cluster_panel({4: 4, 5: 2, 0: 12}, per_cluster=2, seed=19).assign(s=1)
        last = data["t"] == 8
        data = data[~(last & ((data["g"] == 4) | ((data["g"] == 0) & (data["cluster"] > 6))))]
        for seed in range(3):
            res, texts = _cluster_fit(data, survey, cluster="cluster", n_bootstrap=99, seed=seed)
            assert any("event time(s) 3 and the overall ATT cannot" in t for t in texts)
            lost = np.isnan(res.bootstrap_results.bootstrap_distribution)
            rows = res.event_study_effects
            assert {e for e, row in rows.items() if np.isnan(row["se"])} == {3}
            assert np.isnan(res.se) and 0 < lost.sum() < 50
        # A cohort of one cluster matters only where no other cohort remains.
        data = _cluster_panel({4: 8, 5: 1, 0: 16}, per_cluster=2, seed=19).assign(s=1)
        res, _ = _cluster_fit(data, survey, cluster="cluster", n_bootstrap=99, seed=1)
        rows = res.event_study_effects
        assert {e for e, row in rows.items() if np.isnan(row["se"])} == {-4}
        assert res.se > 0

    def test_a_fully_enumerated_psu_withholds_nothing(self):
        from diff_diff.survey import SurveyDesign

        # The only early cluster is a stratum of its own, with or without a census.
        data = _cluster_panel({4: 1, 5: 8, 0: 16}, per_cluster=2, seed=16)
        data["s"] = (data["cluster"] > 0).astype(int)
        data["N"] = np.where(data["cluster"] == 0, 1, 500)
        est = dict(n_bootstrap=60, seed=2)
        design = dict(weights="w", strata="s", fpc="N")
        named, texts = _cluster_fit(data, SurveyDesign(**design), cluster="cluster", **est)
        own, _ = _cluster_fit(data, SurveyDesign(**design, psu="cluster"), **est)
        assert not any("Without one of the" in t for t in texts)
        assert np.isfinite(_inference(named)).all()
        np.testing.assert_array_equal(_inference(named), _inference(own))

    @pytest.mark.parametrize("design", ["plain", "weights", "strata"])
    def test_a_cluster_in_every_draw_by_chance_is_still_checked(self, design):
        from diff_diff.survey import SurveyDesign

        survey = {
            "plain": None,
            "weights": SurveyDesign(weights="w"),
            "strata": SurveyDesign(weights="w", strata="s"),
        }[design]
        # With three draws the only early cluster is often in all of them.
        data = _cluster_panel({4: 1, 5: 8, 0: 16}, per_cluster=2, seed=16).assign(s=1)
        in_all = 0
        for seed in range(12):
            res, texts = _cluster_fit(data, survey, cluster="cluster", n_bootstrap=3, seed=seed)
            assert np.isnan(res.event_study_effects[4]["se"])
            in_all += not any("samples in event study e=4" in t for t in texts) and any(
                "event time(s) 4" in t for t in texts
            )
        assert in_all

    def test_few_draws_do_not_withhold_by_chance(self):
        # Two early clusters: of the draws with event time 4, some cluster is in all.
        data = _cluster_panel({4: 2, 5: 8, 0: 16}, per_cluster=2, seed=16)
        chance = 0
        for seed in range(20):
            res, texts = _cluster_fit(data, cluster="cluster", n_bootstrap=5, seed=seed)
            assert not any("Without one of the" in t for t in texts)
            chance += any("non-finite bootstrap samples" in t for t in texts)
            assert np.isfinite(res.event_study_effects[4]["effect"])
        assert chance  # draws without event time 4 did occur

    def test_labels_that_repeat_across_strata_are_separate_clusters(self):
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({5: 6, 0: 18}, per_cluster=3, seed=17)
        data["s"] = data["cluster"] % 6  # each stratum: one treated, three comparison
        data["local"] = data["cluster"] // 6
        survey = SurveyDesign(weights="w", strata="s", nest=True)
        est = dict(n_bootstrap=60, seed=3)
        own, _ = _cluster_fit(data, survey, cluster="cluster", **est)
        local, texts = _cluster_fit(data, survey, cluster="local", **est)
        assert own.se > 0 and not any("Without one of the" in t for t in texts)
        np.testing.assert_array_equal(_inference(local), _inference(own))

    def test_a_unit_in_two_clusters_is_refused(self):
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({5: 4, 0: 8}, seed=11).assign(s=1)
        data["psu"] = data["cluster"]
        data.loc[(data["unit"] == 0) & (data["t"] > 4), "cluster"] = 3
        est = dict(cluster="cluster", n_bootstrap=50, seed=1)
        for survey in (None, SurveyDesign(weights="w"), SurveyDesign(weights="w", strata="s")):
            with pytest.raises(ValueError, match=r"1 unit\(s\) have rows in more than one"):
                _cluster_fit(data, survey, **est)
        assert _cluster_fit(data, cluster="cluster")[0].se > 0
        own = SurveyDesign(weights="w", psu="psu")
        assert _cluster_fit(data, own, **est)[0].se > 0

    def test_metadata_names_the_resampled_clusters(self):
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({5: 4, 0: 8}, seed=12)
        est = dict(n_bootstrap=50, seed=1)
        for cluster, expected in (("cluster", 12), ("unit", 60)):
            res, _ = _cluster_fit(data, cluster=cluster, **est)
            assert (res.cluster_name, res.n_clusters) == (cluster, expected)
            assert res.to_dict()["n_clusters"] == expected
        for kwargs in ({}, {"cluster": False}, {"cluster": "cluster", "weights": True}):
            survey = SurveyDesign(weights="w") if kwargs.pop("weights", False) else None
            res, _ = _cluster_fit(data, survey, **kwargs, **est)
            assert res.cluster_name is None and res.n_clusters is None


def _withheld(res):
    """Event times (None: the overall ATT) with an estimate and no standard error."""
    rows = {None: vars(res), **res.event_study_effects}
    out = set()
    for e, row in rows.items():
        effect = row["att" if e is None else "effect"]
        if np.isfinite(effect) and np.isnan(row["se"]):
            assert_nan_inference({k: row[k] for k in ("se", "t_stat", "p_value", "conf_int")})
            out.add(e)
    return out


def _named(text):
    """The estimates that the warnings about one cluster name."""
    import re

    periods = re.findall(r"event time\(s\) ([-\d, ]+)", text)
    out = {int(e) for some in periods for e in some.split(",") if e.strip()}
    return out | ({None} if "the overall ATT" in text else set())


def _random_design(rng):
    """A balanced panel of PSUs in census, sampled and single-PSU strata."""
    cohorts = [0, 0, 4, *rng.choice([0, 3, 4, 5], size=rng.integers(3, 8), p=[0.4, 0.2, 0.2, 0.2])]
    cohorts = rng.permutation(cohorts)
    n, strata = len(cohorts), []
    while len(strata) < n:
        size = min(int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2])), n - len(strata))
        strata += [(len(set(strata)), size)] * size
    data = pd.DataFrame(
        [(u, u // 2, t) for u in range(2 * n) for t in range(1, 7)],
        columns=["unit", "cluster", "t"],
    )
    data["g"] = cohorts[data["cluster"]]
    data["s"] = np.array([s for s, _ in strata])[data["cluster"]]
    census = rng.random(n) < 0.5  # by stratum number
    size = np.array([m for _, m in strata])[data["cluster"]]
    data["N"] = np.where(census[data["s"]], size, 50)
    return data.assign(w=1.0, y=rng.normal(size=len(data)))


def _withheld_by_the_rule(data, kind):
    """The event times (None: the overall ATT) without a standard error under ``kind``, which
    says for each PSU whether it "counts", is "fixed" or is "left out"."""

    def estimates(frame):
        try:
            res, _ = _cluster_fit(frame)
        except ValueError:  # no treated or no never-treated unit is left
            return set()
        rows = {None: res.att, **{e: r["effect"] for e, r in res.event_study_effects.items()}}
        return {e for e, effect in rows.items() if np.isfinite(effect)}

    def too_few(psus):
        kinds = [kind[k] for k in psus]
        return set(kinds) != {"fixed"} and kinds.count("counts") < 2

    full, lost = estimates(data), set()
    out = [k for k in kind if kind[k] == "left out"]
    for k in [None, *(k for k in kind if kind[k] == "counts")]:
        lost |= full - estimates(data[~data["cluster"].isin([*out, k])])
    event = data["t"] - data["g"]
    for e in full:
        cells = (data["g"] > 0) & ((event >= 0) if e is None else (event == e))
        if any(too_few(data["cluster"][side].unique()) for side in (cells, data["g"] == 0)):
            lost.add(e)
    return lost


def _sparse_panel(rng, covariate=False):
    """A small panel in which many units miss many periods."""
    g = np.array([0, 0, *rng.choice([0, 3, 4], size=rng.integers(3, 7), p=[0.4, 0.4, 0.2])])
    n_times = int(rng.integers(4, 8))
    seen = rng.random((len(g), n_times)) < rng.uniform(0.35, 0.95)
    if rng.random() < 0.5:  # one unit connects periods that single rows hold
        g = np.append(g, np.zeros(5, dtype=int))
        seen = np.hstack([seen, np.zeros((len(seen), 4), dtype=bool)])
        seen = np.vstack([seen, np.eye(5, n_times + 4, k=n_times - 1, dtype=bool)])
        seen[-5, n_times:] = seen[-5, 0] = True
    unit, t = np.nonzero(seen)
    data = pd.DataFrame({"unit": unit, "t": t + 1, "g": g[unit]})
    data["x"] = rng.integers(0, 2, len(data)).astype(float) if covariate else 0.0
    return data.assign(y=rng.normal(size=len(data)))


def _every_dummy(data, references, covariate):
    """The cells in the data, and the design with a dummy per cell, unit and period."""
    e = data["t"] - data["g"]
    cells = sorted({(g, k) for g, k in zip(data["g"], e) if g and k != references[g]})
    columns = [(data["g"] == g) & (e == k) for g, k in cells]
    columns += [data["x"]] if covariate else []
    dummies = [pd.get_dummies(data[c]).to_numpy() for c in ("unit", "t")]
    return cells, np.column_stack([*columns, *dummies]).astype(float)


def _rank_identified(data, references, covariate=False):
    """Estimates the rows determine, from ranks of the regression with every dummy.

    A cell is determined if its unit vector is in the row space, an event time if all
    its cells in the data are, and the overall ATT (None) if all event times >= 0 are.
    """
    cells, X = _every_dummy(data, references, covariate)
    rank = np.linalg.matrix_rank(X)
    fixed = [
        np.linalg.matrix_rank(np.vstack([X, np.eye(X.shape[1])[j]])) == rank
        for j in range(len(cells))
    ]
    lost = {e for (_, e), ok in zip(cells, fixed) if not ok}
    post = {e for _, e in cells if e >= 0}
    return {e for _, e in cells} - lost | ({None} if post and not post & lost else set())


@pytest.mark.parametrize("scale", [1.0, 1e-13])
@pytest.mark.parametrize("vcov_type", ["classical", "hc2", "hc2_bm"])
def test_dummy_regression_draws_do_not_depend_on_outcome_units(vcov_type, scale):
    """Controls seen in two adjacent periods link periods 1 and 30 through 28 others.

    Removing the fixed effects iteratively converges slowly here and can stop early for a
    small outcome. By hand, the ATT of a draw is the mean change of the treated units less
    the sum of the mean changes between adjacent periods.
    """
    rng = np.random.default_rng(0)
    first = np.r_[np.repeat(np.arange(1, 30), 12), np.ones(20, dtype=int)]
    treated = np.arange(len(first)) >= 29 * 12
    start = rng.normal(size=len(first))
    change = rng.normal(size=len(first)) + 5.0 * treated
    unit = np.arange(len(first))
    data = pd.DataFrame(
        {
            "unit": np.r_[unit, unit],
            "t": np.r_[first, np.where(treated, 30, first + 1)],
            "g": np.tile(np.where(treated, 30, 0), 2),
            "y": np.r_[start, start + change] * scale,
        }
    )
    n_draws, by_hand = 30, []
    draws = np.random.default_rng(7)
    for _ in range(n_draws):
        k = draws.choice(len(unit), size=len(unit), replace=True)
        steps = [change[k][~treated[k] & (first[k] == t)].mean() for t in range(1, 30)]
        by_hand.append(change[k][treated[k]].mean() - sum(steps))
    res, _ = _cluster_fit(data, vcov_type=vcov_type, n_bootstrap=n_draws, seed=7)
    drawn = res.bootstrap_results.bootstrap_distribution / scale
    np.testing.assert_allclose(drawn, by_hand, rtol=1e-8)
    assert res.se / scale == pytest.approx(np.std(by_hand, ddof=1))
    interval = np.percentile(by_hand, [2.5, 97.5])
    np.testing.assert_allclose(np.array(res.conf_int) / scale, interval, rtol=1e-8)
    below = np.mean(np.array(by_hand) <= 0)
    assert res.p_value == pytest.approx(max(2 * min(below, 1 - below), 1 / (n_draws + 1)))


class TestEstimatesOnOneCluster:
    """NaN inference where one side of an estimate rests on a single cluster."""

    ROUTES = ["cluster", "psu", "hc2_bm", "conley", "unit", "unit_named", "weights"]

    @staticmethod
    def _fit(cohorts, route, **est):
        from diff_diff.survey import SurveyDesign

        per_unit = route in ("unit", "unit_named", "weights")
        data = _cluster_panel(cohorts, per_cluster=1 if per_unit else 3, seed=16)
        survey = None
        if route == "psu":
            survey = SurveyDesign(weights="w", psu="cluster")
        elif route == "weights":
            survey = SurveyDesign(weights="w")
        elif route == "unit_named":
            est["cluster"] = "unit"
        elif route != "unit":
            est["cluster"] = "cluster"
        if route == "hc2_bm":
            est["vcov_type"] = "hc2_bm"
        elif route == "conley":
            data = data.assign(lat=data["unit"] % 7, lon=data["unit"] % 5)
            est.update(vcov_type="conley", conley_coords=("lat", "lon"), conley_cutoff_km=1e4)
            est["conley_lag_cutoff"] = 7
        label = "cluster" if route in ("psu", "cluster", "hc2_bm", "conley") else "unit"
        return *_cluster_fit(data, survey, **est), f"Without one of the {label!r} clusters"

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    @pytest.mark.parametrize("route", ROUTES)
    def test_a_side_on_one_cluster(self, route, n_bootstrap):
        if route == "conley" and n_bootstrap:
            pytest.skip("Conley has no bootstrap")
        est = dict(n_bootstrap=n_bootstrap, seed=1)
        for cohorts in ({5: 1, 0: 10}, {5: 10, 0: 1}):
            res, texts, start = self._fit(cohorts, route, **est)
            _all_nan(res)
            (text,) = [t for t in texts if t.startswith(start)]
            assert "and the overall ATT cannot be estimated" in text
            two = {g: max(n, 2) for g, n in cohorts.items()}
            res, texts, start = self._fit(two, route, **est)
            assert _withheld(res) == set() and res.se > 0
            assert not any("Without one of the" in t for t in texts)

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    @pytest.mark.parametrize("route", ROUTES)
    def test_only_the_event_time_on_one_cluster(self, route, n_bootstrap, monkeypatch):
        if route == "conley" and n_bootstrap:
            pytest.skip("Conley has no bootstrap")
        # Only the cohort of period 4 reaches event time 4, only that of period 5 -4
        cohorts = {4: 1, 5: 9, 0: 20}
        est = dict(n_bootstrap=n_bootstrap, seed=1)
        res, texts, start = self._fit(cohorts, route, **est)
        assert _withheld(res) == {4}
        (text,) = [t for t in texts if t.startswith(start)]
        assert "event time(s) 4 cannot be estimated" in text
        # Every other number is that of a fit without the check
        monkeypatch.setattr(SunAbraham, "_rest_on_one_cluster", lambda *a, **k: (set(),) * 5)
        plain, _, _ = self._fit(cohorts, route, **est)
        assert plain.event_study_effects[4]["se"] > 0
        kept = [e for e in sorted(res.event_study_effects) if e != 4]
        assert res.event_study_effects[4]["effect"] == plain.event_study_effects[4]["effect"]
        for e in kept:
            assert res.event_study_effects[e] == plain.event_study_effects[e]
        assert (res.att, res.se, res.p_value) == (plain.att, plain.se, plain.p_value)
        assert res.inference_df == plain.inference_df
        if n_bootstrap:
            assert np.isnan(res.bootstrap_results.event_study_ses[4])
            return
        index = list(res.event_study_vcov_index)
        gone = index.index(4)
        assert np.isnan(res.event_study_vcov[gone]).all()
        assert np.isnan(res.event_study_vcov[:, gone]).all()
        rest = np.ix_(*[[i for i in range(len(index)) if i != gone]] * 2)
        np.testing.assert_array_equal(res.event_study_vcov[rest], plain.event_study_vcov[rest])
        assert np.isnan(res.event_study_df[4])

    @pytest.mark.parametrize(
        "est", [{"cluster": False}, {"vcov_type": "hc2"}, {"vcov_type": "classical"}]
    )
    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    def test_a_fit_without_clusters_is_checked_over_the_units(self, est, n_bootstrap):
        """The variance option does not show how one unit varies (#1133)."""
        data = _cluster_panel({4: 1, 5: 9, 0: 20}, per_cluster=1, seed=16)
        res, texts = _cluster_fit(data, **est, n_bootstrap=n_bootstrap, seed=1)
        if est.get("vcov_type") == "hc2" and not n_bootstrap:
            assert 4 in _withheld(res)  # leverage 1 leaves no HC2 variance at all
        else:
            assert _withheld(res) == {4}
        (text,) = [t for t in texts if t.startswith("Without one of the 'unit' clusters")]
        assert "event time(s) 4 cannot be estimated" in text

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    def test_a_psu_that_the_design_fixes_withholds_nothing(self, n_bootstrap):
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({4: 1, 5: 8, 0: 16}, per_cluster=2, seed=16)
        data["s"] = (data["cluster"] > 0).astype(int)
        data["N"] = np.where(data["cluster"] == 0, 1, 500)
        est = dict(n_bootstrap=n_bootstrap, seed=2)
        design = dict(weights="w", strata="s", psu="cluster")
        for extra in ({"fpc": "N"}, {"lonely_psu": "certainty"}):
            res, _ = _cluster_fit(data, SurveyDesign(**design, **extra), **est)
            assert _withheld(res) == set(), extra
        # "adjust" lets a lone PSU vary, which a bootstrap cannot show for a single one, and
        # "remove" leaves it out of the variance although it varies (#1133)
        for lonely_psu in ("adjust", "remove"):
            res, texts = _cluster_fit(data, SurveyDesign(**design, lonely_psu=lonely_psu), **est)
            assert _withheld(res) == {4}
            assert sum("standard errors, p-values" in t for t in texts) == 1

    @pytest.mark.parametrize("n_bootstrap", [0, 100])
    def test_an_adjusted_single_psu_varies_whatever_its_fpc(self, n_bootstrap):
        """``lonely_psu="adjust"`` comes before the FPC: a single PSU with FPC 1 varies."""
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({4: 1, 5: 8, 0: 17}, per_cluster=2, seed=16)
        # Cluster 0 alone reaches event time 4; the last cluster is the second stratum
        # with one PSU, which gives the bootstrap something to pool.
        last = data["cluster"].max()
        data["s"] = np.select([data["cluster"] == 0, data["cluster"] == last], [0, 2], 1)
        data["N"] = np.where(data["s"] == 1, 500, 1)
        design = dict(weights="w", strata="s", psu="cluster", fpc="N")
        # Under "remove" a population of one PSU is a census
        for lonely_psu, expected in (("adjust", {4}), ("remove", set())):
            survey = SurveyDesign(**design, lonely_psu=lonely_psu)
            res, texts = _cluster_fit(data, survey, n_bootstrap=n_bootstrap, seed=2)
            assert np.isfinite(res.event_study_effects[4]["effect"])
            assert _withheld(res) == expected
            told = [t for t in texts if "event time(s) 4 cannot be estimated" in t]
            assert len(told) == len(expected)
            assert np.isfinite(res.se) and res.se > 0

    @pytest.mark.parametrize("n_bootstrap", [0, 100])
    def test_an_adjusted_single_psu_elsewhere_leaves_a_census_exempt(self, n_bootstrap):
        """The PSU's own stratum decides, not a score that another stratum adjusts."""
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({4: 1, 5: 8, 0: 17}, per_cluster=2, seed=16)
        # Cluster 0, alone at event time 4, and cluster 1 are a census of two PSUs; the
        # last two clusters are strata of their own, and the other clusters are sampled.
        cluster, last = data["cluster"], data["cluster"].max()
        data["s"] = np.select([cluster <= 1, cluster == last, cluster == last - 1], [0, 2, 3], 1)
        design = dict(weights="w", strata="s", psu="cluster", fpc="N", lonely_psu="adjust")
        for census_size, expected in ((2, set()), (3, {4})):
            data["N"] = data["s"].map({0: census_size, 1: 500, 2: 1, 3: 1})
            res, texts = _cluster_fit(data, SurveyDesign(**design), n_bootstrap=n_bootstrap, seed=2)
            assert _withheld(res) == expected
            assert any("Without one of the" in t for t in texts) == bool(expected)
            if not n_bootstrap:
                row = list(res.event_study_vcov_index).index(4)
                kept = np.isfinite(res.event_study_vcov[row])
                assert kept.all() if not expected else not kept.any()

    @pytest.mark.parametrize(
        "vcov_type, n_bootstrap",
        [("hc1", 0), ("hc2_bm", 0), ("hc1", 60), ("hc2_bm", 60), ("hc2", 60), ("classical", 60)],
    )
    def test_redundant_dummies_withhold_nothing(self, vcov_type, n_bootstrap):
        """Without unit 4 there are 12 rows for 14 dummy columns, and still an ATT of 2."""
        rows = [(0, 2, 1, 0), (0, 2, 2, 2), (1, 2, 1, 1), (1, 2, 2, 5)]
        rows += [(2, 0, 1, 0), (2, 0, 2, 0), (3, 0, 1, 1), (3, 0, 2, 3)]
        rows += [(4, 0, t, t / 2) for t in (1, 3, 4, 5, 6)]
        rows += [(2 + t, 0, t, 1 - t / 3) for t in (3, 4, 5, 6)]
        data = pd.DataFrame(rows, columns=["unit", "g", "t", "y"])
        res, texts = _cluster_fit(data, vcov_type=vcov_type, n_bootstrap=n_bootstrap, seed=1)
        assert res.att == pytest.approx(2.0)
        assert res.se > 0 and res.event_study_effects[0]["se"] > 0
        assert not any("Without one of the" in t for t in texts)
        # A draw is missing only if it has no treated or no never-treated unit
        failed = [t for t in texts if "Bootstrap iteration" in t]
        assert all("no treated or no control observation" in t for t in failed)
        assert bool(failed) == bool(n_bootstrap)

    @pytest.mark.parametrize("covariates", [None, ["x"]])
    @pytest.mark.parametrize("vcov_type, n_bootstrap", [("hc2_bm", 0), ("hc2", 2), ("hc1", 0)])
    def test_random_sparse_panels_against_ranks(self, vcov_type, n_bootstrap, covariates):
        """Withheld: what the rows determine with every unit, but not without some unit."""
        outcomes = []
        for seed in [*range(40), 94]:  # 94 has fewer rows than dummies without one unit
            data = _sparse_panel(np.random.default_rng(seed), covariate=bool(covariates))
            est = SunAbraham(vcov_type=vcov_type, n_bootstrap=n_bootstrap, seed=1)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    res = est.fit(data, **_CL_KW, covariates=covariates)
                except ValueError:  # the panel itself cannot be fitted
                    continue
            references = est._cohort_references
            data = data[data["g"].isin([0, *references])]  # the others are excluded
            before = data.loc[data["t"] == data["g"] - 1, "g"]
            if any(references[g] != -1 for g in before):
                continue  # rows at -1 have no cell of their own in the fit
            # A covariate that the other regressors determine can stand in for a cell
            ranks = [
                np.linalg.matrix_rank(_every_dummy(data, references, x)[1]) for x in (False, True)
            ]
            if covariates and ranks[1] == ranks[0]:
                continue
            full = _rank_identified(data, references, bool(covariates))
            estimated = {e for e, r in res.event_study_effects.items() if np.isfinite(r["effect"])}
            assert estimated == full - {None}
            expected = set()
            for unit in data["unit"].unique():
                rest = data[data["unit"] != unit]
                expected |= full - _rank_identified(rest, references, bool(covariates))
            told = " ".join(str(w.message) for w in caught if "Without one" in str(w.message))
            assert _named(told) == expected, seed
            outcomes.append(bool(expected))
        assert len(outcomes) >= 15 and any(outcomes)

    def test_random_designs_against_the_stated_rule(self):
        """Census, sampled and single-PSU strata under every ``lonely_psu`` setting.

        A PSU is fixed in a census and, alone in its stratum, under "certainty"; alone in
        its stratum it is left out under "remove"; the others count. Withheld: what a fit
        without the PSUs left out and some other one that counts cannot estimate, and what
        has fewer than two that count on a side with others than fixed ones. The bootstrap
        draws treat a PSU under "adjust" as under "remove" if no other is alone in its stratum.
        """
        from diff_diff.survey import SurveyDesign

        outcomes = set()
        for seed in range(12):
            rng = np.random.default_rng(seed)
            data = _random_design(rng)
            sizes = data.groupby("s")["cluster"].nunique()
            for lonely_psu in ("adjust", "remove", "certainty"):
                survey = SurveyDesign(
                    weights="w", strata="s", psu="cluster", fpc="N", lonely_psu=lonely_psu
                )
                for n_bootstrap in (0, 5):
                    kind = {}
                    rule = lonely_psu
                    if n_bootstrap and rule == "adjust" and (sizes == 1).sum() == 1:
                        rule = "remove"
                    for k, (s, N) in data.groupby("cluster")[["s", "N"]].first().iterrows():
                        alone = {"adjust": "counts", "remove": "left out", "certainty": "fixed"}
                        kind[k] = "fixed" if N == sizes[s] else "counts"
                        if sizes[s] == 1 and (rule == "adjust" or N > 1):
                            kind[k] = alone[rule]
                    expected = _withheld_by_the_rule(data, kind)
                    res, texts = _cluster_fit(data, survey, n_bootstrap=n_bootstrap, seed=1)
                    told = [t for t in texts if "the estimates are unaffected" in t]
                    assert _named(" ".join(told)) == expected, (seed, lonely_psu, n_bootstrap)
                    assert expected <= _withheld(res) and len(told) <= 1
                    outcomes.add((lonely_psu, n_bootstrap, bool(expected)))
        assert len(outcomes) == 12  # every setting both withholds and does not

    def test_a_psu_that_no_draw_varies_does_not_count(self):
        """Two treated PSUs, one alone in its stratum: the Taylor variance adjusts it, but the
        draws have no other such PSU to pool it with (#1133)."""
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({4: 2, 0: 12}, per_cluster=2, seed=16)
        design = dict(weights="w", strata="s", psu="cluster", lonely_psu="adjust")
        data["s"] = (data["cluster"] == 0).astype(int)
        res, texts = _cluster_fit(data, SurveyDesign(**design))
        assert _withheld(res) == set() and not any("One side of" in t for t in texts)
        res, texts = _cluster_fit(data, SurveyDesign(**design), n_bootstrap=20, seed=1)
        assert _withheld(res) == {None, *res.event_study_effects} - {-1}
        assert sum("One side of" in t for t in texts) == 1
        # The cells keep their analytical standard errors
        assert all(np.isfinite(row["se"]) for row in res.cohort_effects.values())
        # A second PSU alone in its stratum, on the other side, gives the draws a pool
        data["s"] = np.select([data["cluster"] == 0, data["cluster"] == 13], [1, 2], 0)
        res, _ = _cluster_fit(data, SurveyDesign(**design), n_bootstrap=20, seed=1)
        assert _withheld(res) == set()

    @pytest.mark.parametrize("left_out_elsewhere", [False, True])
    def test_the_warning_about_cells_gives_the_right_reason(self, left_out_elsewhere):
        from diff_diff.survey import SurveyDesign

        # Cohort 4: one sampled and one census PSU. Cohort 5: one sampled PSU.
        data = _cluster_panel({4: 2, 5: 1, 0: 12}, per_cluster=2, seed=16)
        data["s"] = (data["cluster"] == 0).astype(int)
        data["N"] = np.where(data["cluster"] == 0, 1, 500)
        if left_out_elsewhere:  # a PSU of weight zero, alone in its stratum, changes nothing
            extra = data[data["cluster"] == data["cluster"].max()].copy()
            extra["unit"] += data["unit"].max() + 1
            data = pd.concat([data, extra.assign(cluster=99, s=2, w=0.0)], ignore_index=True)
        survey = SurveyDesign(weights="w", strata="s", psu="cluster", fpc="N", lonely_psu="remove")
        res, texts = _cluster_fit(data, survey)
        n = {g: sum(key[0] == g for key in res.cohort_effects) for g in (4, 5)}
        (text,) = [t for t in texts if "cohort_effects cell(s)" in t]
        assert f"{n[5]} cohort_effects cell(s) are NaN because the cell cannot be" in text
        assert f"{n[4]} cohort_effects cell(s) are NaN because one side of the cell rests" in text
        # Event time 2 exists for cohort 4 only
        assert "Without one of the 'cluster' clusters" in text and "One side of" in text

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    def test_the_cluster_column_may_be_an_empty_string(self, n_bootstrap):
        data = _cluster_panel({4: 1, 5: 9, 0: 20}, per_cluster=2, seed=16)
        res, texts = _cluster_fit(
            data.rename(columns={"cluster": ""}), cluster="", n_bootstrap=n_bootstrap, seed=2
        )
        assert _withheld(res) == {4}
        assert any(t.startswith("Without one of the '' clusters") for t in texts)

    @pytest.mark.parametrize("covariates", [None, ["x"], ["z", "x"]])
    @pytest.mark.parametrize("split_units", [False, True])
    def test_the_check_equals_a_refit_without_each_cluster(
        self, covariates, split_units, monkeypatch
    ):
        """Unbalanced panels: refitting without every cluster in turn is the reference."""
        import diff_diff.sun_abraham as sa_module

        found, compared = 0, 0
        for seed in range(15):
            rng = np.random.default_rng(seed)
            cohorts = np.array([0, 3, *rng.choice([0, 2, 3, 4], size=rng.integers(4, 9))])
            data = pd.DataFrame(
                [(u, u // 2, t) for u in range(2 * len(cohorts)) for t in range(1, 6)],
                columns=["unit", "cluster", "t"],
            )
            data["g"] = cohorts[data["cluster"]]
            data = data[rng.random(len(data)) > rng.choice([0.0, 0.1, 0.4])]
            on_one = data["cluster"] == rng.integers(len(cohorts))
            if split_units:  # some units change cluster over time
                moved = (data["unit"] % 4 == 0) & (data["t"] > 2)
                data["cluster"] = np.where(
                    moved, (data["cluster"] + 1) % len(cohorts), data["cluster"]
                )
            noise = rng.normal(size=(3, len(data)))
            treated = (data["g"] > 0) & (data["t"] >= data["g"])
            data = data.assign(y=noise[0], z=noise[1], x=treated + on_one * noise[2])
            with monkeypatch.context() as patch:
                try:
                    res, _ = _cluster_fit(data, covariates=covariates, cluster="cluster")
                except ValueError:
                    continue
                patch.setattr(
                    sa_module,
                    "_clusters_an_estimate_may_need",
                    lambda unit, time, cell, cluster, x: list(range(cluster.max() + 1)),
                )
                every, _ = _cluster_fit(data, covariates=covariates, cluster="cluster")
            assert _withheld(res) == _withheld(every), seed
            compared += 1
            found += bool(_withheld(res))
        assert compared >= 10 and 0 < found

    def test_a_balanced_panel_needs_few_refits(self, monkeypatch):
        """One refit per cohort that is a single unit, none for the others."""
        calls = []
        refit = SunAbraham._refit_draw
        monkeypatch.setattr(
            SunAbraham, "_refit_draw", lambda *a, **k: calls.append(1) or refit(*a, **k)
        )
        for single, expected in (({}, 0), ({6: 1}, 1), ({6: 1, 7: 1}, 2)):
            calls.clear()
            data = _cluster_panel({4: 20, 5: 20, **single, 0: 40}, per_cluster=1, seed=1)
            _cluster_fit(data)
            assert len(calls) == expected


class TestMissingDraws:
    """A draw that cannot be estimated is dropped, never replaced by the estimate."""

    @staticmethod
    def _confounded_panel(per_cluster, adopt):
        """Only cluster 6 (never treated) separates ``x`` from being treated."""
        data = _cluster_panel({adopt: 6, 0: 12}, per_cluster=per_cluster, seed=17, shock=0.1)
        x = ((data["g"] == adopt) | (data["cluster"] == 6)) & (data["t"] >= adopt)
        return data.assign(x=0.5 * x, y=data["y"] + 40.0 * x, s=1)

    @pytest.mark.parametrize("vcov_type", ["hc1", "hc2_bm"])
    def test_a_draw_that_confounds_a_covariate_is_missing(self, vcov_type):
        # Without that unit the effect and x are one: leaving x out gives 40, not 0.
        data = self._confounded_panel(per_cluster=1, adopt=8)
        est = dict(n_bootstrap=80, seed=1, vcov_type=vcov_type)
        res, _ = _cluster_fit(data, covariates=["x"], **est)
        draws = res.bootstrap_results.bootstrap_distribution
        rng = np.random.default_rng(1)
        held = [6 in rng.choice(18, size=18, replace=True) for _ in range(80)]
        assert 0 < sum(held) < 80
        np.testing.assert_array_equal(np.isfinite(draws), held)
        assert np.nanmax(np.abs(draws)) < 10
        # The pre-period effects do not depend on x
        assert np.isfinite(res.event_study_effects[-3]["se"])

    @pytest.mark.parametrize("strata", [False, True])
    def test_a_cluster_that_identifies_a_covariate_withholds_inference(self, strata):
        from diff_diff.survey import SurveyDesign

        survey = SurveyDesign(weights="w", strata="s") if strata else None
        data = self._confounded_panel(per_cluster=2, adopt=5)
        est = dict(cluster="cluster", n_bootstrap=60, seed=1)
        res, texts = _cluster_fit(data, survey, covariates=["x"], **est)
        exact, _ = _cluster_fit(data, survey, covariates=["x"], cluster="cluster")
        assert res.att == pytest.approx(exact.att, rel=1e-10) and abs(res.att) < 10
        assert_nan_inference({k: getattr(res, k) for k in ("se", "t_stat", "p_value", "conf_int")})
        withheld = {e for e, row in res.event_study_effects.items() if np.isnan(row["se"])}
        assert withheld == {0, 1, 2, 3}
        (text,) = [t for t in texts if t.startswith("Without one of the 'cluster' clusters")]
        assert "event time(s) 0, 1, 2, 3 and the overall ATT cannot be estimated" in text

    @pytest.mark.parametrize("path", ["pairs", "weights", "strata"])
    @pytest.mark.parametrize(
        "tie, separate, level, level_other, near, balanced",
        [
            (2.0**-22, 2.0**-12, 0.0, 0.0, None, True),
            (2.0**-32, 2.0**-8, 0.0, 0.0, None, True),
            (2.0**-17, 2.0**-6, 0.0, 2.0**30, None, True),
            (2.0**-18, 2.0**-9, 2.0**27, 0.0, None, True),
            (2.0**-19, 2.0**-16, 0.0, 0.0, 2.0**-19, True),
            (2.0**-21, 2.0**-18, 0.0, 0.0, 2.0**-21, True),
            (2.0**-18, 2.0**-8, 0.0, 0.0, 2.0**-14, False),
        ],
    )
    def test_a_faint_tie_to_the_treatment_is_not_rounding(
        self, path, tie, separate, level, level_other, near, balanced
    ):
        from diff_diff.survey import SurveyDesign

        # x2 is x1 / 2 plus `tie` for the treated; only cluster 59 separates the three
        d = pd.DataFrame(
            [(c, j, t) for c in range(60) for j in (0, 1) for t in (0, 1, 2)],
            columns=["c", "j", "t"],
        )
        # Period 0 is there for some clusters only, or for none
        d = d[(d["t"] > 0) | ((not balanced) & (d["c"] % 3 != 1))].reset_index(drop=True)
        treated, post = d["c"] < 20, d["t"] == 2
        sign = post * (2.0 * d["j"] - 1)
        faint = post * (tie * treated + separate * (d["c"] == 59))
        d = d.assign(unit=2 * d["c"] + d["j"], g=2 * treated, w=1.0, s=1, x1=sign)
        d["x2"] = 0.5 * sign + faint + level
        d["x3"] = sign * (d["c"] % 3 - 1) + level_other
        if near is not None:  # x3 is the treatment but for a faint part of its own
            d["x3"] = post * treated + near * d["x3"]
        d["y"] = 4 / tie * faint + 0.01 * post * np.sin(d["c"])
        survey = {
            "pairs": None,
            "weights": SurveyDesign(weights="w"),
            "strata": SurveyDesign(weights="w", strata="s"),
        }[path]
        est = dict(cluster="c", n_bootstrap=60, seed=1)
        res, texts = _cluster_fit(d, survey, ["x1", "x2", "x3"], **est)
        draws = res.bootstrap_results.bootstrap_distribution
        # Without cluster 59 the fit leaves a covariate out and would give 4
        assert 0 < np.isnan(draws).sum() < 60 and np.nanmax(np.abs(draws)) < 0.1
        if path != "strata":
            rng = np.random.default_rng(1)
            held = [59 in rng.choice(60, size=60, replace=True) for _ in range(60)]
            np.testing.assert_array_equal(np.isfinite(draws), held)
        assert abs(res.att) < 0.1 and np.isnan(res.event_study_effects[0]["se"])
        assert_nan_inference({k: getattr(res, k) for k in ("se", "t_stat", "p_value", "conf_int")})
        assert any(t.startswith("Without one of the 'c' clusters") for t in texts)

    @staticmethod
    def _ragged_panel(unit_of_x, level, separate):
        """Per cluster 2 units seen in both periods and 16 more in each period only.

        Removing the fixed effects converges slowly here. Only the clusters in
        ``separate`` tell ``x`` from the treatment minus the period effect.
        """
        return ragged(60, separate=separate, unit_of_x=unit_of_x, level=level)

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_the_units_of_a_covariate_do_not_change_the_fit(self, n_bootstrap, weighted):
        from diff_diff.survey import SurveyDesign

        survey = SurveyDesign(weights="w") if weighted else None
        fits = []
        for unit_of_x, level in ((1.0, 0.0), (1e-6, 0.0), (1e-5, 1.0), (1e6, 0.0)):
            d = self._ragged_panel(unit_of_x, level, separate=range(55, 60))
            d["w"] = 1.0 + d["c"] % 3 if weighted else 1.0
            est = dict(cluster="c", n_bootstrap=n_bootstrap, seed=1)
            res, _ = _cluster_fit(d, survey, ["x"], **est)
            fits.append([res.att, res.se, *res.conf_int])
        # The units seen once carry nothing: compare with the changes of the others
        change = d[(d["kind"] == "both") & (d["t"] == 2)]
        treated = 1.0 * (change["g"] > 0)
        x = treated + 0.5 * (change["c"] >= 55)
        X = np.column_stack([np.ones(len(change)), treated, x])
        root = np.sqrt(change["w"].to_numpy())
        exact = np.linalg.lstsq(X * root[:, None], change["y"] * root, rcond=None)[0][1]
        assert fits[0][0] == pytest.approx(exact, abs=1e-8)
        assert fits[0][1] > 0
        for other in fits[1:]:
            np.testing.assert_allclose(other, fits[0], atol=1e-7, rtol=0)

    @pytest.mark.parametrize("path", ["pairs", "weights", "strata"])
    def test_a_large_level_of_a_covariate_does_not_hide_a_tie(self, path):
        from diff_diff.survey import SurveyDesign

        d = pd.DataFrame(
            [(c, f"{c}-{j}", t) for c in range(60) for j in (0, 1) for t in (1, 2)],
            columns=["c", "unit", "t"],
        )
        post, own = 1.0 * (d["t"] == 2), 1.0 * ((d["c"] == 59) & (d["t"] == 2))
        # Without cluster 59, x is a constant plus a share of the treatment
        moves = (d["c"] < 20) * post / 256 + own
        d["y"] = 1024 * moves + 0.01 * post * np.sin(d["c"])
        d = d.assign(g=2 * (d["c"] < 20), w=1.0, s=1)
        survey = {
            "pairs": None,
            "weights": SurveyDesign(weights="w"),
            "strata": SurveyDesign(weights="w", strata="s"),
        }[path]
        draws = []
        for level in (0.0, 1e8):
            d["x"] = level + moves
            res, texts = _cluster_fit(d, survey, ["x"], cluster="c", n_bootstrap=40, seed=1)
            draws.append(res.bootstrap_results.bootstrap_distribution)
            assert abs(res.att) < 0.1
            assert_nan_inference(
                {k: getattr(res, k) for k in ("se", "t_stat", "p_value", "conf_int")}
            )
            assert any(t.startswith("Without one of the 'c' clusters") for t in texts)
        assert 0 < np.isnan(draws[0]).sum() < 40
        np.testing.assert_allclose(draws[1], draws[0], atol=1e-5)

    @pytest.mark.parametrize("path", ["pairs", "weights", "strata"])
    def test_a_draw_keeps_a_covariate_with_a_large_level(self, path):
        from diff_diff.survey import SurveyDesign

        d = pd.DataFrame(
            [(c, 2 * c + j, t, j) for c in range(60) for j in (0, 1) for t in (1, 2)],
            columns=["c", "unit", "t", "j"],
        )
        post = 1.0 * (d["t"] == 2)
        # x separates from the treatment in every cluster; cluster 59 moves most
        z = ((d["c"] < 20) + 2.0 * d["j"] - 1) / 32 + (d["c"] == 59)
        d["y"] = post * (128 * z + 0.01 * np.sin(d["c"]))
        d = d.assign(g=2 * (d["c"] < 20), w=1.0, s=1)
        survey = {
            "pairs": None,
            "weights": SurveyDesign(weights="w"),
            "strata": SurveyDesign(weights="w", strata="s"),
        }[path]
        fits = []
        for level in (0.0, 4e8):
            d["x"] = level + post * z
            res, texts = _cluster_fit(d, survey, ["x"], cluster="c", n_bootstrap=60, seed=1)
            assert not any("collinear" in t or "dropping" in t for t in texts)
            fits.append(res)
        draws = [f.bootstrap_results.bootstrap_distribution for f in fits]
        assert np.abs(draws[0]).max() < 0.1
        np.testing.assert_allclose(draws[1], draws[0], atol=1e-5)
        assert fits[1].se == pytest.approx(fits[0].se, abs=1e-5)
        if path != "strata":
            # The first draw, from the two-period changes of its units
            change = d[d["t"] == 2]
            picked = np.random.default_rng(1).choice(60, size=60, replace=True)
            root = np.sqrt(np.bincount(picked, minlength=60)[change["c"]])
            X = np.column_stack([np.ones(len(change)), change["g"] > 0, z[change.index]])
            exact = np.linalg.lstsq(X * root[:, None], change["y"] * root, rcond=None)[0][1]
            assert draws[1][0] == pytest.approx(exact, abs=1e-5)

    @staticmethod
    def _level_panel(step, level):
        """60 clusters of two units, two periods; x is a level plus a change.

        The change is ``z / step`` apart from cluster 59, which moves by 4096 more:
        without cluster 59 only the ``1 / step`` variation separates x from the
        treatment.
        """
        d = pd.DataFrame(
            [(c, 2 * c + j, t, j) for c in range(60) for j in (0, 1) for t in (1, 2)],
            columns=["c", "unit", "t", "j"],
        )
        post = 1.0 * (d["t"] == 2)
        z = ((d["c"] < 20) + 2.0 * d["j"] - 1) / step + 4096.0 * (d["c"] == 59)
        d["y"] = post * (128 * z + 0.01 * np.sin(d["c"]))
        return d.assign(g=2 * (d["c"] < 20), w=1.0, s=1, x=level + post * z)

    @staticmethod
    def _draw_snaps(monkeypatch):
        """Record, per refit, whether it snapped ``x``.

        First the refit without cluster 59 (most of the variation in ``x`` is there, so
        the fit checks what rests on it), then the draws.
        """
        import diff_diff.sun_abraham as sa_module

        snapped = []
        original = sa_module.snap_absorbed_regressors

        def spy(*args, **kwargs):
            out = original(*args, **kwargs)
            if kwargs["rel_tol"] == 1e-13:  # not the full sample
                snapped.append("x" in out)
            return out

        monkeypatch.setattr(sa_module, "snap_absorbed_regressors", spy)
        return snapped

    @pytest.mark.parametrize("path", ["pairs", "weights", "strata"])
    def test_a_draw_keeps_a_covariate_at_a_level_of_2_to_the_40(self, path, monkeypatch):
        from diff_diff.survey import SurveyDesign

        survey = {
            "pairs": None,
            "weights": SurveyDesign(weights="w"),
            "strata": SurveyDesign(weights="w", strata="s"),
        }[path]
        snapped = self._draw_snaps(monkeypatch)
        fits = []
        for level in (0.0, 2.0**40):
            d = self._level_panel(32, level)
            res, texts = _cluster_fit(d, survey, ["x"], cluster="c", n_bootstrap=60, seed=1)
            assert not any("collinear" in t or "dropping" in t for t in texts)
            fits.append(res)
        # The 1/32 variation is above the rounding floor: no draw loses x
        assert len(snapped) == 122 and not any(snapped)
        draws = [f.bootstrap_results.bootstrap_distribution for f in fits]
        np.testing.assert_allclose(draws[1], draws[0], atol=1e-8)
        assert fits[1].se == pytest.approx(fits[0].se, rel=1e-6)
        if path != "strata":
            assert fits[1].se == pytest.approx(0.001747, abs=1e-6)

    def test_variation_below_the_rounding_floor_is_dropped_in_a_draw(self, monkeypatch):
        # The documented limit: at a level of 2**40, a change of 1/512 is within
        # 16 machine epsilons of the raw norm, so a draw without cluster 59 drops x
        snapped = self._draw_snaps(monkeypatch)
        level0, _ = _cluster_fit(
            self._level_panel(512, 0.0), None, ["x"], cluster="c", n_bootstrap=60, seed=1
        )
        assert not any(snapped)
        snapped.clear()
        res, _ = _cluster_fit(
            self._level_panel(512, 2.0**40), None, ["x"], cluster="c", n_bootstrap=60, seed=1
        )
        rng = np.random.default_rng(1)
        without_59 = [59 not in rng.choice(60, size=60, replace=True) for _ in range(60)]
        assert snapped == [True, *without_59] and 0 < sum(snapped) < 60
        assert res.att == pytest.approx(level0.att, abs=1e-8)
        assert res.se > 10 * level0.se

    @pytest.mark.parametrize("path", ["pairs", "weights", "strata"])
    @pytest.mark.parametrize("missing", [0.0, 0.2])
    def test_a_covariate_inside_the_fixed_effects_loses_no_draw(self, path, missing):
        from diff_diff.survey import SurveyDesign

        rng = np.random.default_rng(42)
        d = pd.DataFrame(
            [(c, 2 * c + j, t) for c in range(60) for j in (0, 1) for t in (1, 2, 3)],
            columns=["c", "unit", "t"],
        )
        d["y"] = rng.normal(size=len(d))
        d = d[rng.random(len(d)) >= missing].assign(g=2 * (d["c"] < 20), w=1.0, s=1)
        # One level per arm plus period effects: without cluster 59 the fixed effects
        # leave only rounding, which has the shape of the treatment
        d["x"] = np.where(d["c"] < 20, -3614, 370) + d["t"].map({1: -1633, 2: 517, 3: 3925})
        own = (d["c"] == 59) & (d["t"] == 3)
        assert own.any()
        d["x"] += own
        survey = {
            "pairs": None,
            "weights": SurveyDesign(weights="w"),
            "strata": SurveyDesign(weights="w", strata="s"),
        }[path]
        res, _ = _cluster_fit(d, survey, ["x"], cluster="c", n_bootstrap=40, seed=1)
        draws = res.bootstrap_results.bootstrap_distribution
        assert np.isfinite(draws).all() and np.isfinite(res.se)
        # A draw without cluster 59 is the same fit without the covariate
        plain, _ = _cluster_fit(d, survey, None, cluster="c", n_bootstrap=40, seed=1)
        same = np.isclose(draws, plain.bootstrap_results.bootstrap_distribution, atol=1e-8)
        assert 0 < same.sum() < 40

    @pytest.mark.parametrize("design", [{"psu": "cluster"}, {"cluster": "cluster"}])
    def test_frequency_weights_in_a_survey_bootstrap(self, design):
        """A named PSU holds all copies of its rows: frequencies are weights within it."""
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({5: 10, 0: 20}, seed=3)
        data = data.assign(f=1 + data["unit"] % 3, s=data["cluster"] % 2)
        design = {"strata": "s", **design}
        cluster = design.pop("cluster", None)
        fits = {}
        for weight_type in ("fweight", "pweight"):
            survey = SurveyDesign(weights="f", weight_type=weight_type, **design)
            fits[weight_type], texts = _cluster_fit(
                data, survey, cluster=cluster, n_bootstrap=60, seed=1
            )
            assert not any("Bootstrap iteration" in t for t in texts)
        exact, _ = _cluster_fit(data, survey, cluster=cluster)
        draws = [fits[k].bootstrap_results.bootstrap_distribution for k in fits]
        np.testing.assert_allclose(draws[0], draws[1], rtol=1e-10)
        np.testing.assert_allclose(
            _inference(fits["fweight"]), _inference(fits["pweight"]), rtol=1e-8
        )
        assert fits["fweight"].se == pytest.approx(exact.se, rel=0.4)

    def test_many_cells_and_a_covariate_give_no_performance_warning(self):
        rng = np.random.default_rng(0)
        d = pd.DataFrame([(u, t) for u in range(60) for t in range(1, 21)], columns=["unit", "t"])
        d["g"] = np.array([0, 4, 6, 8, 10, 12, 14, 16])[d["unit"] % 8]
        d["x"], d["y"] = rng.normal(size=len(d)), rng.normal(size=len(d))
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.PerformanceWarning)
            res = SunAbraham().fit(d, "y", "unit", "t", "g", covariates=["x"])
        assert len(res.cohort_effects) > 100 and np.isfinite(res.att)

    @pytest.mark.parametrize("n_bootstrap", [0, 30])
    def test_column_names_do_not_change_the_fit(self, n_bootstrap):
        rng = np.random.default_rng(1)
        d = pd.DataFrame([(u, t) for u in range(26) for t in (1, 2)], columns=["unit", "t"])
        d = d.assign(g=2 * (d["unit"] < 10), x=rng.normal(size=52), y=rng.normal(size=52))

        def fit(y="y", unit="unit", t="t", g="g", x="x", index=None):
            est = SunAbraham(n_bootstrap=n_bootstrap, seed=1)
            named = d.rename(columns={"y": y, "unit": unit, "t": t, "g": g, "x": x})
            named = named.rename_axis(index=index)
            res = est.fit(named, y, unit=unit, time=t, first_treat=g, covariates=[x])
            return [res.att, res.se, *res.conf_int]

        base = fit()
        assert np.isfinite(base).all()
        for name in ("y_dm", "x_dm"):  # names the fit could use for its own columns
            np.testing.assert_array_equal(fit(unit=name), base)
            np.testing.assert_array_equal(fit(t=name), base)
        for name in ("_rel_time", "_never_treated"):  # the fit's own columns
            for key in ("y", "unit", "t", "g", "x"):
                np.testing.assert_array_equal(fit(**{key: name}), base)
            # An index level name is taken as well, also by the name tried second
            np.testing.assert_array_equal(fit(index=name), base)
            np.testing.assert_array_equal(fit(x=name, index=f"{name}_"), base)

    @pytest.mark.parametrize("name", ["_rel_time", "_never_treated"])
    @pytest.mark.parametrize("n_bootstrap", [0, 30])
    def test_design_columns_may_have_the_names_of_working_columns(self, n_bootstrap, name):
        """#1088: weight, stratum, PSU and cluster columns, which the fit reads by name."""
        from diff_diff.survey import SurveyDesign

        rng = np.random.default_rng(2)
        d = pd.DataFrame([(u, t) for u in range(48) for t in range(1, 6)], columns=["u", "t"])
        d = d.assign(c=d["u"] // 2, s=d["u"] // 2 % 2, w=1.0 + d["u"] % 3)
        d["g"] = (d["u"] // 4).map(lambda k: [0, 3, 4][k % 3])
        d["y"] = 1.0 * (d["g"] > 0) * (d["t"] >= d["g"]) + rng.normal(size=len(d))

        def fit(survey=True, **renamed):
            names = {**dict(w="w", s="s", c="c"), **renamed}
            design = SurveyDesign(weights=names["w"], strata=names["s"], psu=names["c"])
            est = SunAbraham(
                n_bootstrap=n_bootstrap, seed=4, cluster=None if survey else names["c"]
            )
            res = est.fit(
                d.rename(columns=names),
                "y",
                "u",
                "t",
                "g",
                survey_design=design if survey else None,
            )
            effects = res.event_study_effects
            by_time = [effects[e][k] for e in sorted(effects) for k in ("effect", "se")]
            return [res.att, res.se, *res.conf_int, *by_time]

        base = fit()
        assert np.isfinite(base).all() and base[1] > 0
        for key in ("w", "s", "c"):
            np.testing.assert_array_equal(fit(**{key: name}), base)
        np.testing.assert_array_equal(fit(survey=False, c=name), fit(survey=False))

    @pytest.mark.parametrize("path", ["pairs", "weights", "strata", "psu"])
    def test_the_name_of_a_covariate_does_not_change_the_draws(self, path):
        from diff_diff.survey import SurveyDesign

        rng = np.random.default_rng(0)
        d = pd.DataFrame([(u, t) for u in range(48) for t in range(1, 6)], columns=["u", "t"])
        d = d.assign(c=d["u"] // 2, s=d["u"] // 2 % 2, w=1 + d["u"] % 3)
        d["g"] = (d["u"] // 4).map(lambda k: [0, 3, 4][k % 3])
        d["x"] = rng.normal(size=len(d)) + 1.5 * (d["g"] > 0) * (d["t"] >= d["g"])
        d["y"] = 3 * d["x"] + 0.3 * rng.normal(size=len(d))
        survey = {
            "pairs": None,
            "weights": SurveyDesign(weights="w"),
            "strata": SurveyDesign(weights="w", strata="s"),
            "psu": SurveyDesign(weights="w", strata="s", psu="c"),
        }[path]

        def fit(name):
            est = SunAbraham(n_bootstrap=60, seed=4, cluster=None if path == "psu" else "c")
            named = d.rename(columns={"x": name})
            res = est.fit(named, "y", "u", "t", "g", covariates=[name], survey_design=survey)
            return res.bootstrap_results.bootstrap_distribution, res.att, res.se, res.conf_int

        base = fit("x")
        assert np.isfinite(base[0]).all() and abs(base[1]) < 0.3
        # columns the fit adds
        for name in ("__rw_boot_weight", "_unit_copy", "_D_3_0", "_rel_time", "_never_treated"):
            for value, expected in zip(fit(name), base):
                np.testing.assert_array_equal(value, expected)

    @pytest.mark.parametrize("cluster", [None, "c"])
    def test_the_unit_column_may_hold_the_weights(self, cluster):
        from diff_diff.survey import SurveyDesign

        rng = np.random.default_rng(3)
        d = pd.DataFrame([(u, t) for u in range(1, 61) for t in range(1, 6)], columns=["u", "t"])
        d = d.assign(c=d["u"] % 20, w=d["u"])
        d["g"] = d["c"].map(lambda c: [0, 3, 4][c % 3])
        d["y"] = (d["g"] > 0) * (d["t"] >= d["g"]) * d["u"] / 20 + rng.normal(size=len(d))

        def fit(weights):
            est = SunAbraham(n_bootstrap=60, seed=4, cluster=cluster)
            survey = SurveyDesign(weights=weights)
            return est.fit(d, "y", unit="u", time="t", first_treat="g", survey_design=survey)

        res, base = fit("u"), fit("w")
        assert np.isfinite(base.se) and base.se > 0
        assert res.att == base.att and res.se == base.se and res.conf_int == base.conf_int
        for e, row in base.event_study_effects.items():
            np.testing.assert_array_equal(res.event_study_effects[e]["se"], row["se"])

    @pytest.mark.parametrize("path", ["pairs", "weights", "strata"])
    @pytest.mark.parametrize("unit_of_x, level", [(1.0, 0.0), (2.0**-16, 0.0), (1e-5, 1.0)])
    def test_inexact_fixed_effects_do_not_hide_a_tie(self, path, unit_of_x, level):
        from diff_diff.survey import SurveyDesign

        d = self._ragged_panel(unit_of_x, level, separate=(59,))
        survey = {
            "pairs": None,
            "weights": SurveyDesign(weights="w"),
            "strata": SurveyDesign(weights="w", strata="s"),
        }[path]
        res, texts = _cluster_fit(d, survey, ["x"], cluster="c", n_bootstrap=60, seed=1)
        draws = res.bootstrap_results.bootstrap_distribution
        assert 0 < np.isnan(draws).sum() < 60 and np.nanmax(np.abs(draws)) < 0.1
        if path != "strata":
            rng = np.random.default_rng(1)
            held = [59 in rng.choice(60, size=60, replace=True) for _ in range(60)]
            np.testing.assert_array_equal(np.isfinite(draws), held)
        assert abs(res.att) < 0.1 and np.isnan(res.event_study_effects[0]["se"])
        assert_nan_inference({k: getattr(res, k) for k in ("se", "t_stat", "p_value", "conf_int")})
        assert any(t.startswith("Without one of the 'c' clusters") for t in texts)

    @pytest.mark.parametrize("vcov_type", ["hc1", "classical", "hc2", "hc2_bm"])
    def test_copies_of_a_covariate_close_to_the_treatment_are_not_a_tie(self, vcov_type):
        rng = np.random.default_rng(0)
        d = pd.DataFrame([(u, t) for u in range(80) for t in (1, 2)], columns=["unit", "t"])
        treated, post = d["unit"] < 30, d["t"] == 2
        d = d.assign(g=2 * treated, y=post * rng.normal(size=len(d)))
        d["x"] = post * (treated + 2.0**-18 * rng.normal(size=80)[d["unit"]])
        copies = [f"x{k}" for k in range(4)]
        for k, name in enumerate(copies):
            d[name] = d["x"] + post * (d["unit"] == 79 - k)  # a copy of x without that unit
        est = dict(vcov_type=vcov_type, n_bootstrap=60, seed=1)
        res, _ = _cluster_fit(d, covariates=["x", *copies], **est)
        draws = res.bootstrap_results.bootstrap_distribution
        change = d[post].reset_index(drop=True)
        rng = np.random.default_rng(1)
        for b in range(60):
            sample = change.iloc[rng.choice(80, size=80, replace=True)]
            X = np.column_stack(
                [np.ones(80), sample["unit"] < 30, sample["x"]]
                + [1.0 * (sample["unit"] == 79 - k) for k in range(4)]
            )
            exact = np.linalg.lstsq(X, sample["y"], rcond=1e-12)[0][1]
            assert draws[b] == pytest.approx(exact, rel=1e-4)
        assert res.se > 0

    def test_rounding_from_large_fixed_effects_is_not_a_tie(self):
        data = _cluster_panel({5: 6, 0: 12}, per_cluster=2, seed=18)
        rng = np.random.default_rng(3)
        own = np.where(data["cluster"] == 6, rng.normal(size=len(data)), 0.0)
        data["x1"] = rng.normal(size=len(data))
        fits = []
        for size in (0.0, 1e7):
            # Without cluster 6, x2 is x1 / 3 plus unit and period effects
            data["x2"] = data["x1"] / 3 + own + size * (np.sin(data["unit"]) + data["t"])
            est = dict(cluster="cluster", n_bootstrap=60, seed=1)
            fits.append(_cluster_fit(data, covariates=["x1", "x2"], **est)[0])
            assert np.isfinite(fits[-1].bootstrap_results.bootstrap_distribution).all()
        np.testing.assert_allclose(_inference(fits[1]), _inference(fits[0]), rtol=1e-6)
        # Nor is the rounding from storing the combination in single precision
        data["x2"] = (data["x1"] / 3).astype("float32").astype(float) + own
        rounded, _ = _cluster_fit(data, covariates=["x1", "x2"], **est)
        np.testing.assert_allclose(_inference(rounded), _inference(fits[0]), rtol=1e-4)

    def test_rows_without_weight_do_not_count(self):
        from diff_diff.survey import SurveyDesign

        def fit(x_treated, x_last_control, x_no_weight):
            # Each cluster: a treated unit, a control and a control without weight
            cells = pd.MultiIndex.from_product(
                [range(16), ["treated", "control", "no weight"], [1, 2]], names=["c", "kind", "t"]
            )
            d = cells.to_frame(index=False)
            treated = d["kind"] == "treated"
            d["unit"] = np.repeat(np.arange(48), 2)
            change = np.select(
                [treated, d["kind"] == "no weight", d["c"] == 15],
                [x_treated, x_no_weight, x_last_control],
                0.0,
            )
            d["x"] = change * (d["t"] == 2)
            d = d.assign(g=2 * treated, w=1.0 * (d["kind"] != "no weight"))
            d["y"] = 40 * d["x"] + np.random.default_rng(1).normal(size=len(d))
            design = SurveyDesign(weights="w")
            res, _ = _cluster_fit(d, design, ["x"], cluster="c", n_bootstrap=60, seed=1)
            return res, res.bootstrap_results.bootstrap_distribution

        # Without cluster 15 the rows with weight confound x and the treatment
        res, draws = fit(x_treated=0.5, x_last_control=1.0, x_no_weight=0.75)
        assert np.isnan(res.se) and np.isnan(draws).any() and np.nanmax(np.abs(draws)) < 10
        # Without cluster 15 x is zero on the rows with weight: nothing to confound
        res, draws = fit(x_treated=0.0, x_last_control=1.0, x_no_weight=2.0)
        assert res.se > 0 and np.isfinite(draws).all()

    @pytest.mark.parametrize("strata", [False, True])
    def test_a_draw_without_a_covariate_is_kept_when_the_effect_is_identified(self, strata):
        data = _cluster_panel({5: 6, 0: 12}, per_cluster=2, seed=18)
        noise = np.random.default_rng(3).normal(size=len(data))
        data["x"] = np.where(data["cluster"] == 6, noise, 0.0)  # all zero without cluster 6
        from diff_diff.survey import SurveyDesign

        survey = SurveyDesign(weights="w", strata="s") if strata else None
        est = dict(cluster="cluster", n_bootstrap=60, seed=1)
        for action in ("warn", "silent", "error"):
            res, _ = _cluster_fit(
                data.assign(s=1), survey, ["x"], rank_deficient_action=action, **est
            )
            assert res.se > 0
            assert np.isfinite(res.bootstrap_results.bootstrap_distribution).all()

    def test_a_covariate_that_the_fit_leaves_out_changes_nothing(self):
        data = _cluster_panel({4: 6, 6: 6, 0: 12}, per_cluster=2, seed=19)
        data["x"] = np.random.default_rng(4).normal(size=len(data))
        data = data.assign(twice=2 * data["x"], post=((data["g"] == 4) & (data["t"] >= 4)) * 1e-3)
        est = dict(cluster="cluster", n_bootstrap=40, seed=1)
        base, _ = _cluster_fit(data, covariates=["x"], **est)
        # `twice` is collinear with x, `post` with the treatment: the fit drops both
        for extra in ("twice", "post"):
            res, _ = _cluster_fit(data, covariates=["x", extra], **est)
            np.testing.assert_allclose(_inference(res), _inference(base), rtol=1e-7)

    @staticmethod
    def _fit(data, path, fail=(), **est):
        """Fit with the refits of the draws in ``fail`` raising."""
        from diff_diff.survey import SurveyDesign

        survey = SurveyDesign(weights="w", psu="cluster") if path == "rao_wu" else None
        original = SunAbraham._fit_saturated_regression
        calls = iter(range(-1, 10**6))  # -1: the full-sample fit

        def flaky(self, *args, **kwargs):
            if next(calls) in fail:
                raise ValueError("forced")
            return original(self, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SunAbraham, "_fit_saturated_regression", flaky)
            return _cluster_fit(data, survey, n_bootstrap=50, seed=1, **est)

    @pytest.mark.parametrize("path", ["pairs", "rao_wu"])
    def test_failed_draws_are_dropped(self, path):
        data = _cluster_panel({5: 8, 0: 16}, per_cluster=2, seed=13)
        full, _ = self._fit(data, path)
        res, texts = self._fit(data, path, fail={3, 4, 10})
        assert sum("Storing NaN" in t for t in texts) == 3
        draws = res.bootstrap_results.bootstrap_distribution
        assert np.flatnonzero(np.isnan(draws)).tolist() == [3, 4, 10]
        kept = np.delete(full.bootstrap_results.bootstrap_distribution, [3, 4, 10])
        np.testing.assert_array_equal(draws[np.isfinite(draws)], kept)
        assert res.se == pytest.approx(np.std(kept, ddof=1), rel=1e-12)
        assert res.conf_int == pytest.approx(tuple(np.percentile(kept, [2.5, 97.5])), rel=1e-12)
        assert 0 < res.p_value <= 1 and res.t_stat == pytest.approx(res.att / res.se)

        res, texts = self._fit(data, path, fail=set(range(26)))
        assert any("Too few valid bootstrap samples (24/50)" in t for t in texts)
        _all_nan(res)

    def test_an_absent_event_time_is_missing_for_that_row_only(self):
        # Two units alone reach event time 3 (no other row has t=8 and g=5).
        data = _cluster_panel({5: 8, 0: 16}, per_cluster=1, seed=14)
        data = data[~((data["g"] == 5) & (data["t"] == 8) & (data["unit"] > 1))]
        for path in ("pairs", "rao_wu"):
            res, texts = self._fit(data, path)
            assert np.isfinite(res.bootstrap_results.bootstrap_distribution).all()
            dropped = [t for t in texts if "non-finite bootstrap samples" in t]
            assert dropped and all("event study e=3" in t for t in dropped), dropped

    @pytest.mark.parametrize("zero_weight", [False, True])
    def test_a_draw_without_never_treated_observations_is_missing(self, zero_weight):
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({4: 8, 6: 8, 0: 2}, per_cluster=1, seed=15)
        # Nobody untreated in the last period, so the treated alone identify cells.
        data = data[~((data["g"] == 0) & (data["t"] == 8))]
        survey = None
        if zero_weight:  # never-treated units that are present but do not count
            extra = data[data["g"] == 0].assign(w=0.0)
            extra["unit"] += 1000
            data = pd.concat([data, extra], ignore_index=True)
            survey = SurveyDesign(weights="w")
        res, texts = _cluster_fit(data, survey, n_bootstrap=100, seed=1)
        lost = sum("no treated or no control observation" in t for t in texts)
        assert lost > 0
        assert np.isnan(res.bootstrap_results.bootstrap_distribution).sum() >= lost


class TestRaoWuFinitepopulation:
    """Rao-Wu draws with a finite population correction, and rescaled frequency weights."""

    def test_fpc_bootstrap_se_matches_the_analytical_survey_se(self, ci_params):
        """19 of 38 PSUs sampled per stratum; one treated cohort, so no shares move."""
        from diff_diff.survey import SurveyDesign

        data = _cluster_panel({5: 19, 0: 19}, seed=5).assign(N=38)
        data["s"] = data["cluster"] % 2
        survey = SurveyDesign(weights="w", strata="s", psu="cluster", fpc="N")
        n_boot = ci_params.bootstrap(199, min_n=199)
        boot, texts = _cluster_fit(data, survey, n_bootstrap=n_boot, seed=2)
        analytic, _ = _cluster_fit(data, survey)
        assert not any("Bootstrap iteration" in t for t in texts)
        threshold = 0.40 if n_boot < 100 else 0.15
        assert boot.se == pytest.approx(analytic.se, rel=threshold)
        no_fpc, _ = _cluster_fit(
            data,
            SurveyDesign(weights="w", strata="s", psu="cluster"),
            n_bootstrap=n_boot,
            seed=2,
        )
        assert boot.se < no_fpc.se

    @pytest.mark.parametrize("clusters", [{5: 1, 0: 8}, {5: 8, 0: 1}])
    def test_one_cluster_on_a_side_withholds_inference_with_fpc(self, clusters):
        """With an FPC every PSU is in every draw; the leave-one-out refits decide."""
        from diff_diff.survey import SurveyDesign

        survey = SurveyDesign(weights="w", strata="s", fpc="N")
        data = _cluster_panel(clusters, seed=10).assign(s=1, N=40)
        res, texts = _cluster_fit(data, survey, cluster="cluster", n_bootstrap=50, seed=1)
        _all_nan(res)
        assert any(t.startswith("Without one of the 'cluster' clusters") for t in texts)
        two = {k: max(v, 2) for k, v in clusters.items()}
        data = _cluster_panel(two, seed=10).assign(s=1, N=40)
        res, texts = _cluster_fit(data, survey, cluster="cluster", n_bootstrap=50, seed=1)
        assert res.se > 0 and not any("Without one of the" in t for t in texts)


def test_replicate_weights_leave_a_cohort_column_named_like_the_temporary_column():
    """The replicate refits write their weights to a column the data does not use."""
    from diff_diff.survey import SurveyDesign

    data = _cluster_panel({5: 5, 0: 5}, seed=6)
    n = data["cluster"].nunique()
    cols = []
    for j in range(n):
        data[f"r{j}"] = np.where(data["cluster"] == j, 0.0, n / (n - 1))
        cols.append(f"r{j}")
    survey = SurveyDesign(weights="w", replicate_weights=cols, replicate_method="JK1")
    kw = dict(outcome="y", unit="unit", time="t", survey_design=survey)
    data["x"] = np.random.default_rng(7).normal(size=len(data))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = SunAbraham().fit(data, first_treat="g", covariates=["x"], **kw)
        assert np.isfinite(plain.se)
        for name in ("_rep_wt", "_rel_time", "_never_treated"):
            renamed = SunAbraham().fit(
                data.rename(columns={"g": name}), first_treat=name, covariates=["x"], **kw
            )
            np.testing.assert_allclose(_inference(renamed), _inference(plain), rtol=1e-12)
            if name != "_rep_wt":
                as_covariate = SunAbraham().fit(
                    data.rename(columns={"x": name}), first_treat="g", covariates=[name], **kw
                )
                np.testing.assert_allclose(_inference(as_covariate), _inference(plain), rtol=1e-12)


class TestFPCSinglePSUSupport:
    """With an FPC every PSU is in every draw; an estimate resting on one PSU is withheld."""

    @staticmethod
    def _panel(n_treated):
        # Two periods, one unit per PSU: treated changes alternate +3 / -3
        changes = [3.0 if i % 2 == 0 else -3.0 for i in range(n_treated)]
        changes += list(np.linspace(-0.35, 0.35, 8))
        rows = []
        for u, c in enumerate(changes):
            g = 2 if u < n_treated else 0
            x = (0.1 * u, 0.3 * u + 0.2 * (u % 3))
            rows += [dict(unit=u, t=1, g=g, y=0.0, x=x[0]), dict(unit=u, t=2, g=g, y=c, x=x[1])]
        return pd.DataFrame(rows).assign(w=1.0, N=float(len(changes) + 1), psu=lambda d: d["unit"])

    @pytest.mark.parametrize("route", ["explicit_psu", "implicit_unit", "cluster_unit"])
    @pytest.mark.parametrize("covariate", [False, True])
    def test_one_treated_psu_withholds_and_two_keep_inference(self, route, covariate):
        from diff_diff.survey import SurveyDesign

        def fit(n_treated):
            data = self._panel(n_treated)
            survey = SurveyDesign(
                weights="w", fpc="N", psu="psu" if route == "explicit_psu" else None
            )
            est = dict(n_bootstrap=60, seed=1)
            if route == "cluster_unit":
                est["cluster"] = "unit"
            return _cluster_fit(data, survey, covariates=["x"] if covariate else None, **est)

        res, texts = fit(1)
        _all_nan(res)
        assert any(t.startswith("Without one of the") for t in texts)
        res, texts = fit(2)
        assert np.isfinite(res.se) and res.se > 0
        assert not any(t.startswith("Without one of the") for t in texts)

    @staticmethod
    def _fit(data, route, **est):
        from diff_diff.survey import SurveyDesign

        survey = SurveyDesign(weights="w", fpc="N", psu="psu" if route == "explicit_psu" else None)
        if route == "cluster_unit":
            est["cluster"] = "unit"
        return _cluster_fit(data, survey, n_bootstrap=60, seed=1, **est)

    @pytest.mark.parametrize("route", ["explicit_psu", "implicit_unit", "cluster_unit"])
    def test_one_comparison_psu_linking_the_periods_withholds(self, route):
        """Unbalanced: only one comparison PSU spans the reference and event periods."""
        spans = [(2, 3), (2, 3), (2, 3)] + [(3, 4)] * 3 + [(1, 2)] * 3
        cohort = [3, 3, 0, 0, 0, 0, 0, 0, 0]
        rows = []
        for u, (ts, g) in enumerate(zip(spans, cohort)):
            for t in ts:
                rows.append(dict(unit=u, t=t, g=g, y=0.1 * u + 0.2 * t + 3.0 * (g and t >= g)))
        data = pd.DataFrame(rows).assign(w=1.0, N=10.0, psu=lambda d: d["unit"])
        res, texts = self._fit(data, route)
        assert np.isfinite(res.att)
        _all_nan(res)
        assert any(t.startswith("Without one of the") for t in texts)

    @pytest.mark.parametrize("route", ["explicit_psu", "implicit_unit"])
    def test_zero_weight_comparison_psus_do_not_count(self, route):
        data = self._panel(2)
        controls = data["g"] == 0
        # Keep one comparison unit; the others get weight zero
        first = data.loc[controls, "unit"].min()
        data.loc[controls & (data["unit"] != first), "w"] = 0.0
        res, texts = self._fit(data, route)
        _all_nan(res)
        assert any(t.startswith("Without one of the") for t in texts)

    def test_several_cohorts_with_one_never_treated_psu_withhold(self):
        """Never-treated comparisons: one never-treated PSU carries every estimate."""
        from diff_diff.survey import SurveyDesign

        spec = [(2, 3.0), (2, -3.0), (0, 0.1), (4, 0.0), (4, 0.2)]
        rows = []
        for u, (g, eff) in enumerate(spec):
            for t in range(1, 5):
                y = 0.1 * u + 0.2 * t + (eff if g and t >= g else 0.0) + 0.01 * t * u
                rows.append(dict(unit=u, t=t, g=g, y=y))
        data = pd.DataFrame(rows).assign(w=1.0, N=8.0)
        survey = SurveyDesign(weights="w", fpc="N")
        est = dict(n_bootstrap=60, seed=1)
        res, texts = _cluster_fit(data, survey, **est)
        _all_nan(res)
        assert np.isfinite(res.event_study_effects[1]["effect"])
        assert any(t.startswith("Without one of the") for t in texts)
        second = data[data["unit"] == 2].assign(unit=9, y=lambda d: d["y"] + 0.05)
        res, texts = _cluster_fit(pd.concat([data, second]), survey, **est)
        assert np.isfinite(res.se) and res.se > 0
        row = res.event_study_effects[1]
        assert np.isfinite(row["effect"]) and np.isfinite(row["se"]) and row["se"] > 0
        assert not any(t.startswith("Without one of the") for t in texts)


@pytest.mark.parametrize("fpc", [64.0, 640.0])
def test_frequency_weights_with_an_fpc_count_the_copies(fpc):
    """Four stored units stand for 64: a census of a population of 64, a sample of one of 640."""
    from diff_diff.survey import SurveyDesign

    rows = []
    changes = {0: 2.0, 1: 4.0, 2: 0.0, 3: 2.0}
    for u in range(15):
        g = 2 if u in (0, 1) else 0
        w = 16 if u < 4 else 0
        rows += [
            dict(unit=u, t=1, g=g, y=0.0, w=w),
            dict(unit=u, t=2, g=g, y=changes.get(u, 0.5 * u), w=w),
        ]
    data = pd.DataFrame(rows).assign(N=fpc)
    survey = SurveyDesign(weights="w", weight_type="fweight", fpc="N")
    res, texts = _cluster_fit(data, survey, n_bootstrap=200, seed=1)
    assert res.att == pytest.approx(2.0)
    assert not any("does not support frequency weights" in t for t in texts)
    if fpc == 64:
        _all_nan(res)
    else:
        exact, _ = _cluster_fit(data, survey)
        assert res.se == pytest.approx(exact.se, rel=0.25)


def test_frequency_weights_with_an_fpc_and_a_named_psu():
    """Each named PSU counts once, whatever its frequency."""
    from diff_diff.survey import SurveyDesign

    data = _cluster_panel({5: 10, 0: 20}, seed=3)
    data = data.assign(f=1 + data["unit"] % 3, N=2.0 * data["cluster"].nunique())
    survey = SurveyDesign(weights="f", weight_type="fweight", psu="cluster", fpc="N")
    exact, _ = _cluster_fit(data, survey)
    res, _ = _cluster_fit(data, survey, n_bootstrap=200, seed=1)
    assert res.se == pytest.approx(exact.se, rel=0.35)


@pytest.mark.parametrize("weight_type", ["fweight", "pweight"])
@pytest.mark.parametrize("strata", [None, "s"])
def test_fpc_of_rows_in_the_unit_bootstrap(weight_type, strata):
    """``cluster=False``: the FPC counts rows, and the bootstrap draws units."""
    from diff_diff.survey import SurveyDesign

    data = _cluster_panel({5: 10, 0: 20}, seed=3)
    data = data.assign(f=1 + data["unit"] % 3, s=data["cluster"] % 2)
    size = data["f"] if weight_type == "fweight" else 1
    groups = data["s"] if strata else np.zeros(len(data))
    rows = data.assign(n=size).groupby(groups)["n"].transform("sum")

    def fit(times, **kw):
        design = SurveyDesign(
            weights="f", weight_type=weight_type, strata=strata, fpc=None if times is None else "N"
        )
        frame = data if times is None else data.assign(N=times * rows * 1.0)
        return _cluster_fit(frame, design, cluster=False, **kw)[0]

    census = fit(1, n_bootstrap=30, seed=1)
    assert np.isfinite(census.att)
    _all_nan(census)
    half, full = (fit(times, n_bootstrap=150, seed=1).se for times in (2, 10**9))
    assert half / full == pytest.approx(np.sqrt(0.5), rel=0.05)


@pytest.mark.parametrize("weight_type", ["fweight", "pweight"])
@pytest.mark.parametrize("n_treated", [1, 2])
def test_a_census_stratum_of_treated_units_keeps_bootstrap_inference(weight_type, n_treated):
    """The support check reads the same sampling fraction as the draws: rows, not units."""
    from diff_diff.survey import SurveyDesign

    data = pd.DataFrame([(u, t) for u in range(12) for t in (1, 2)], columns=["unit", "time"])
    data["treated"] = data["unit"] < n_treated
    data["first_treat"] = np.where(data["treated"], 2, 0)
    data["f"] = np.where(data["treated"], 3, 2)
    data["outcome"] = np.random.default_rng(4).normal(size=len(data))
    size = data["f"] if weight_type == "fweight" else pd.Series(1, index=data.index)
    rows = size.groupby(data["treated"]).transform("sum")
    design = SurveyDesign(weights="f", weight_type=weight_type, strata="treated", fpc="N")

    def fit(treated_times):
        times = np.where(data["treated"], treated_times, 10)
        return SunAbraham(cluster=False, n_bootstrap=60, seed=1).fit(
            data.assign(N=times * rows * 1.0),
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=design,
        )

    census = fit(1)
    assert np.isfinite([census.se, census.p_value, *census.conf_int]).all()
    assert np.isfinite(census.event_study_effects[0]["se"])
    if weight_type == "fweight" and n_treated == 1:
        # Sampled, the one treated unit does not show how treated units vary.
        _all_nan(fit(10))


@pytest.mark.parametrize("weight_type", ["fweight", "pweight"])
def test_census_units_are_not_drawn_under_adjust(weight_type):
    """A stratum with all its rows sampled is fixed, also when it holds a single unit."""
    from diff_diff.survey import SurveyDesign

    data = pd.DataFrame([(u, t) for u in range(14) for t in (1, 2)], columns=["unit", "time"])
    data["first_treat"] = np.where(data["unit"] < 2, 2, 0)
    data["s"] = data["unit"].clip(upper=3)  # units 0, 1 and 2 are alone in their strata
    data["f"] = 2
    data["outcome"] = np.random.default_rng(1).normal(scale=0.1, size=len(data))
    data["outcome"] += (data["time"] == 2) * data["unit"].map({0: -3.0, 1: 5.0}).fillna(0)
    size = data["f"] if weight_type == "fweight" else pd.Series(1, index=data.index)
    rows = size.groupby(data["s"]).transform("sum")
    columns = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")

    def fit(frame, lonely_psu, n_bootstrap=199):
        design = SurveyDesign(
            weights="f", weight_type=weight_type, strata="s", fpc="N", lonely_psu=lonely_psu
        )
        estimator = SunAbraham(cluster=False, n_bootstrap=n_bootstrap, seed=1)
        return estimator.fit(frame, **columns, survey_design=design)

    # Strata 0 to 2 are a census: only the other controls vary, whatever the rule.
    census = data.assign(N=rows * np.where(data["s"] < 3, 1.0, 50.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        adjusted, removed = (fit(census, rule) for rule in ("adjust", "remove"))
    assert adjusted.se == removed.se
    assert adjusted.se == pytest.approx(fit(census, "adjust", 0).se * np.sqrt(2), rel=0.25)

    # One treated census unit, and a sampled lone control that could be pooled with it.
    one = census[census["unit"] != 1].copy()
    one.loc[one["unit"] == 2, "N"] *= 50
    result = fit(one, "adjust")
    assert np.isfinite([result.se, result.p_value, result.event_study_effects[0]["se"]]).all()

    if weight_type == "fweight":
        # A stratum whose frequencies are all zero has no units to draw.
        empty = census[census["unit"] == 5].assign(unit=99, s=9, f=0, N=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert fit(pd.concat([census, empty]), "adjust").se == adjusted.se


@pytest.mark.parametrize("weight_type", ["fweight", "pweight"])
def test_pooled_units_keep_the_sampling_fraction_of_their_rows(weight_type):
    """``adjust`` pools lone units; each stands for two sampled rows with their own FPC."""
    from diff_diff.survey import SurveyDesign

    data = pd.DataFrame([(u, t) for u in range(12) for t in (1, 2)], columns=["unit", "time"])
    data["first_treat"] = np.where(data["unit"] < 2, 2, 0)
    data["s"] = data["unit"].clip(upper=2)
    data["f"] = np.where(data["unit"] < 2, 1, 2)
    data["outcome"] = np.random.default_rng(1).normal(scale=0.1, size=len(data))
    data["outcome"] += (data["time"] == 2) * data["unit"].map({0: -3.0, 1: 5.0}).fillna(0)
    design = SurveyDesign(
        weights="f", weight_type=weight_type, strata="s", fpc="N", lonely_psu="adjust"
    )

    def se(population):
        # The controls are a census: only the two treated units vary.
        controls = 40.0 if weight_type == "fweight" else 20.0
        frame = data.assign(N=np.where(data["s"] < 2, population, controls))
        columns = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        estimator = SunAbraham(cluster=False, n_bootstrap=199, seed=1)
        return estimator.fit(frame, **columns, survey_design=design).se

    large = se(1e12)
    assert se(2.0001) < 0.02 * large
    assert se(200) == pytest.approx(large * np.sqrt(1 - 2 / 200), rel=1e-2)
    assert se(8 / 3) == pytest.approx(large * np.sqrt(1 - 3 / 4), rel=1e-2)


@pytest.mark.parametrize("cluster", [None, False])
@pytest.mark.parametrize("design", [None, "pweight", "fweight", "fweight with fpc"])
def test_bootstrap_withholds_rounding_level_standard_errors(cluster, design):
    """Without noise every standard error is rounding residue, and so is its p-value."""
    from diff_diff.survey import SurveyDesign

    data = pd.DataFrame([(u, t) for u in range(30) for t in range(1, 5)], columns=["unit", "time"])
    data["first_treat"] = np.where(data["unit"] < 15, 3, 0)
    data["outcome"] = 0.1 * data["unit"] + 0.3 * data["time"]
    data = data.assign(w=2, N=600)
    survey = None
    if design is not None:
        survey = SurveyDesign(
            weights="w", weight_type=design.split()[0], fpc="N" if "fpc" in design else None
        )

    def fit(frame):
        return SunAbraham(cluster=cluster, n_bootstrap=60, seed=3).fit(
            frame,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=survey,
        )

    with pytest.warns(RuntimeWarning, match="SunAbraham: .*rounding level") as caught:
        result = fit(data)
    assert sum("rounding level" in str(w.message) for w in caught) == 1
    assert abs(result.att) < 1e-12
    _all_nan(result)
    for row in result.event_study_effects.values():
        assert np.isfinite(row["effect"])
        assert np.isnan([row["se"], row["t_stat"], row["p_value"], *row["conf_int"]]).all()

    noisy = data.assign(outcome=data["outcome"] + np.random.default_rng(0).normal(size=len(data)))
    assert np.isfinite([fit(noisy).se, fit(noisy).p_value]).all()
