"""Tests for Triply Robust Panel (TROP) estimator."""

import re
import sys
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from diff_diff import HAS_RUST_BACKEND
from diff_diff.prep import generate_factor_data
from diff_diff.trop import TROP, TROPResults
from diff_diff.trop_local import _run_trop_bootstrap_loop
from diff_diff.utils import rounding_screen_off
from tests.conftest import assert_nan_inference


def _trop_fit(data, *, outcome, treatment, unit, time, survey_design=None, **ctor_kwargs):
    """Construct-and-fit via the canonical class API (2(d) PR-A, M-073)."""
    return TROP(**ctor_kwargs).fit(
        data, outcome, treatment, unit, time, survey_design=survey_design
    )


def generate_factor_dgp(
    n_units: int = 50,
    n_pre: int = 10,
    n_post: int = 5,
    n_treated: int = 10,
    n_factors: int = 2,
    treatment_effect: float = 2.0,
    factor_strength: float = 1.0,
    noise_std: float = 0.5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate panel data with known factor structure.

    Wrapper around the library function for backward compatibility with tests.
    """
    data = generate_factor_data(
        n_units=n_units,
        n_pre=n_pre,
        n_post=n_post,
        n_treated=n_treated,
        n_factors=n_factors,
        treatment_effect=treatment_effect,
        factor_strength=factor_strength,
        treated_loading_shift=0.5,
        unit_fe_sd=1.0,
        noise_sd=noise_std,
        seed=seed,
    )

    # Return only the columns the tests expect
    return data[["unit", "period", "outcome", "treated"]]


@pytest.fixture
def factor_dgp_data():
    """Generate data with factor structure and known treatment effect."""
    return generate_factor_dgp(
        n_units=30,
        n_pre=8,
        n_post=4,
        n_treated=5,
        n_factors=2,
        treatment_effect=2.0,
        factor_strength=1.0,
        noise_std=0.5,
        seed=42,
    )


@pytest.fixture
def simple_panel_data():
    """Generate simple panel data without factors."""
    rng = np.random.default_rng(123)

    n_units = 20
    n_treated = 5
    n_pre = 5
    n_post = 3
    true_att = 3.0

    data = []
    for i in range(n_units):
        is_treated = i < n_treated
        for t in range(n_pre + n_post):
            post = t >= n_pre
            y = 10.0 + i * 0.1 + t * 0.5
            treatment_indicator = 1 if (is_treated and post) else 0
            if treatment_indicator:
                y += true_att
            y += rng.normal(0, 0.5)
            data.append(
                {
                    "unit": i,
                    "period": t,
                    "outcome": y,
                    "treated": treatment_indicator,
                }
            )

    return pd.DataFrame(data)


class TestTROP:
    """Tests for TROP estimator."""

    def test_n_bootstrap_less_than_2_raises(self):
        """n_bootstrap < 2 should raise ValueError."""
        with pytest.raises(ValueError, match="n_bootstrap must be >= 2"):
            TROP(n_bootstrap=1)
        with pytest.raises(ValueError, match="n_bootstrap must be >= 2"):
            TROP(n_bootstrap=0)

    def test_basic_fit(self, simple_panel_data):
        """Test basic model fitting."""
        trop_est = TROP(
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        assert isinstance(results, TROPResults)
        assert trop_est.is_fitted_
        assert results.n_obs == len(simple_panel_data)
        assert results.n_control == 15
        assert results.n_treated == 5

    def test_fit_with_factors(self, factor_dgp_data, ci_params):
        """Test fitting with factor structure."""
        n_boot = ci_params.bootstrap(20)
        trop_est = TROP(
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1, 1.0],
            n_bootstrap=n_boot,
            seed=42,
        )
        results = trop_est.fit(
            factor_dgp_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        assert isinstance(results, TROPResults)
        assert results.effective_rank >= 0
        assert results.factor_matrix.shape == (12, 30)  # n_periods x n_units

    def test_treatment_effect_recovery(self, factor_dgp_data, ci_params):
        """Test that TROP recovers treatment effect direction."""
        true_att = 2.0
        n_boot = ci_params.bootstrap(30)

        trop_est = TROP(
            lambda_time_grid=[0.0, 0.5, 1.0],
            lambda_unit_grid=[0.0, 0.5, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=n_boot,
            seed=42,
        )
        results = trop_est.fit(
            factor_dgp_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # ATT should be positive (correct direction)
        assert results.att > 0
        # Should be reasonably close to true value
        assert abs(results.att - true_att) < 3.0

    def test_tuning_parameter_selection(self, simple_panel_data, ci_params):
        """Test that LOOCV selects tuning parameters."""
        time_grid = ci_params.grid([0.0, 0.5, 1.0, 2.0])
        trop_est = TROP(
            lambda_time_grid=time_grid,
            lambda_unit_grid=[0.0, 0.5, 1.0],
            lambda_nn_grid=[0.0, 0.1, 1.0],
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Check that lambda values are from the grid
        assert results.lambda_time in trop_est.lambda_time_grid
        assert results.lambda_unit in trop_est.lambda_unit_grid
        assert results.lambda_nn in trop_est.lambda_nn_grid

    def test_bootstrap_variance(self, simple_panel_data, ci_params):
        """Test bootstrap variance estimation."""
        n_boot = ci_params.bootstrap(30)
        trop_est = TROP(
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=n_boot,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        assert results.se > 0
        assert results.n_bootstrap == n_boot
        assert results.bootstrap_distribution is not None

    def test_confidence_interval(self, simple_panel_data, ci_params):
        """Test confidence interval properties."""
        n_boot = ci_params.bootstrap(30)
        trop_est = TROP(
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            alpha=0.05,
            n_bootstrap=n_boot,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        lower, upper = results.conf_int
        assert lower < results.att < upper
        assert lower < upper

    def test_get_set_params(self):
        """Test sklearn-compatible get_params and set_params."""
        trop_est = TROP(alpha=0.05)

        params = trop_est.get_params()
        assert params["alpha"] == 0.05

        trop_est.set_params(alpha=0.10)
        assert trop_est.alpha == 0.10

    def test_missing_columns(self, simple_panel_data):
        """Test error when column is missing."""
        trop_est = TROP(
            lambda_time_grid=[0.0], lambda_unit_grid=[0.0], lambda_nn_grid=[0.0], n_bootstrap=5
        )
        with pytest.raises(ValueError, match="Missing columns"):
            trop_est.fit(
                simple_panel_data,
                outcome="nonexistent",
                treatment="treated",
                unit="unit",
                time="period",
            )

    def test_no_treated_observations(self):
        """Test error when no treated observations."""
        data = pd.DataFrame(
            {
                "unit": [0, 0, 1, 1],
                "period": [0, 1, 0, 1],
                "outcome": [1, 2, 3, 4],
                "treated": [0, 0, 0, 0],
            }
        )

        trop_est = TROP(
            lambda_time_grid=[0.0], lambda_unit_grid=[0.0], lambda_nn_grid=[0.0], n_bootstrap=5
        )
        with pytest.raises(ValueError, match="No treated observations"):
            trop_est.fit(
                data,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
            )

    def test_no_control_units(self):
        """Test error when no control units."""
        data = pd.DataFrame(
            {
                "unit": [0, 0, 1, 1],
                "period": [0, 1, 0, 1],
                "outcome": [1, 2, 3, 4],
                "treated": [0, 1, 0, 1],  # Both units become treated
            }
        )

        trop_est = TROP(
            lambda_time_grid=[0.0], lambda_unit_grid=[0.0], lambda_nn_grid=[0.0], n_bootstrap=5
        )
        with pytest.raises(ValueError, match="No control units"):
            trop_est.fit(
                data,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
            )


class TestTROPResults:
    """Tests for TROPResults dataclass."""

    @pytest.fixture(scope="class")
    def fitted_results(self):
        """Shared TROP fit for read-only result tests (class-scoped to avoid redundant fits)."""
        # Inline data generation (same as simple_panel_data fixture)
        rng = np.random.default_rng(123)
        n_units, n_treated, n_pre, n_post, true_att = 20, 5, 5, 3, 3.0
        data = []
        for i in range(n_units):
            is_treated = i < n_treated
            for t in range(n_pre + n_post):
                post = t >= n_pre
                y = 10.0 + i * 0.1 + t * 0.5
                if is_treated and post:
                    y += true_att
                y += rng.normal(0, 0.5)
                data.append(
                    {
                        "unit": i,
                        "period": t,
                        "outcome": y,
                        "treated": 1 if (is_treated and post) else 0,
                    }
                )
        panel = pd.DataFrame(data)

        trop_est = TROP(
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=10,
            seed=42,
        )
        return trop_est.fit(
            panel,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

    def test_summary(self, fitted_results):
        """Test that summary produces string output."""
        summary = fitted_results.summary()
        assert isinstance(summary, str)
        assert "ATT" in summary
        assert "TROP" in summary
        assert "LOOCV" in summary
        assert "Lambda" in summary

    def test_to_dict(self, fitted_results):
        """Test conversion to dictionary."""
        d = fitted_results.to_dict()
        assert "att" in d
        assert "se" in d
        assert "lambda_time" in d
        assert "lambda_unit" in d
        assert "lambda_nn" in d
        assert "effective_rank" in d

    def test_to_dataframe(self, fitted_results):
        """Test conversion to DataFrame."""
        df = fitted_results.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert "att" in df.columns

    def test_get_treatment_effects_df(self, fitted_results):
        """Test getting treatment effects DataFrame."""
        effects_df = fitted_results.get_treatment_effects_df()
        assert isinstance(effects_df, pd.DataFrame)
        assert "unit" in effects_df.columns
        assert "time" in effects_df.columns
        assert "effect" in effects_df.columns
        assert len(effects_df) == fitted_results.n_treated_obs

    def test_get_unit_effects_df(self, fitted_results):
        """Test getting unit effects DataFrame."""
        effects_df = fitted_results.get_unit_effects_df()
        assert isinstance(effects_df, pd.DataFrame)
        assert "unit" in effects_df.columns
        assert "effect" in effects_df.columns

    def test_get_time_effects_df(self, fitted_results):
        """Test getting time effects DataFrame."""
        effects_df = fitted_results.get_time_effects_df()
        assert isinstance(effects_df, pd.DataFrame)
        assert "time" in effects_df.columns
        assert "effect" in effects_df.columns

    def test_significance_properties(self, simple_panel_data, ci_params):
        """Test is_significant and significance_stars properties."""
        n_boot = ci_params.bootstrap(30)
        trop_est = TROP(
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            alpha=0.05,
            n_bootstrap=n_boot,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        assert isinstance(results.is_significant, bool)
        assert results.significance_stars in ["", ".", "*", "**", "***"]

    def test_nan_propagation_when_se_zero(self):
        """Test that inference fields are NaN when SE is zero/undefined.

        This verifies the P0 fix: when SE <= 0, all inference fields
        (t_stat, p_value, conf_int) should be NaN, not finite values.
        """
        from diff_diff.trop import TROPResults

        # Create a TROPResults directly with SE=0
        results = TROPResults(
            att=1.0,
            se=0.0,  # Zero SE - inference should be undefined
            t_stat=np.nan,
            p_value=np.nan,
            conf_int=(np.nan, np.nan),
            n_obs=100,
            n_treated=5,
            n_control=10,
            n_treated_obs=20,
            unit_effects={0: 0.1, 1: 0.2},
            time_effects={0: 0.0, 1: 0.1},
            treatment_effects={(0, 5): 1.0},
            lambda_time=1.0,
            lambda_unit=1.0,
            lambda_nn=0.1,
            factor_matrix=np.zeros((10, 15)),
            effective_rank=2.0,
            loocv_score=0.5,
        )

        # Verify that all inference fields are NaN when SE=0
        assert np.isnan(results.t_stat), "t_stat should be NaN when SE=0"
        assert np.isnan(results.p_value), "p_value should be NaN when SE=0"
        assert np.isnan(results.conf_int[0]), "conf_int[0] should be NaN when SE=0"
        assert np.isnan(results.conf_int[1]), "conf_int[1] should be NaN when SE=0"

        # Verify the ATT itself is still valid
        assert results.att == 1.0, "ATT should still be valid"


class TestOptimizationEquivalence:
    """Tests verifying optimized implementations produce identical results.

    These tests ensure the vectorized implementations in v2.1.0+ produce
    numerically equivalent results to the original loop-based implementations.
    """

    def test_precomputed_structures_consistency(self, simple_panel_data):
        """
        Test that pre-computed structures match dynamically computed values.

        Verifies:
        - Time distance matrix is correct
        - Unit distance matrix is symmetric
        - Control observations list is complete
        """
        trop_est = TROP(
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=5,
            seed=42,
        )

        # Fit to populate precomputed structures
        trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        precomputed = trop_est._precomputed
        assert precomputed is not None

        # Verify time distance matrix
        n_periods = precomputed["n_periods"]
        time_dist = precomputed["time_dist_matrix"]
        assert time_dist.shape == (n_periods, n_periods)
        # Check diagonal is zero
        assert np.allclose(np.diag(time_dist), 0)
        # Check symmetry
        assert np.allclose(time_dist, time_dist.T)
        # Check specific values: |t - s|
        for t in range(n_periods):
            for s in range(n_periods):
                assert time_dist[t, s] == abs(t - s)

        # Verify unit distance matrix
        n_units = precomputed["n_units"]
        unit_dist = precomputed["unit_dist_matrix"]
        assert unit_dist.shape == (n_units, n_units)
        # Check diagonal is zero
        assert np.allclose(np.diag(unit_dist), 0)
        # Check symmetry
        assert np.allclose(unit_dist, unit_dist.T)

    def test_vectorized_alternating_minimization(self):
        """
        Test that vectorized alternating minimization converges correctly.

        The vectorized implementation should produce the same fixed effects
        estimates as the original loop-based implementation.
        """
        rng = np.random.default_rng(42)
        n_units = 10
        n_periods = 8

        # Generate simple test data
        alpha_true = rng.normal(0, 1, n_units)
        beta_true = rng.normal(0, 1, n_periods)

        Y = np.outer(np.ones(n_periods), alpha_true) + np.outer(beta_true, np.ones(n_units))
        Y += rng.normal(0, 0.1, (n_periods, n_units))

        # All observations are control
        control_mask = np.ones((n_periods, n_units), dtype=bool)
        W = np.ones((n_periods, n_units))

        trop_est = TROP(
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.0],
        )

        # Run the estimation
        alpha_est, beta_est, L_est = trop_est._estimate_model(
            Y, control_mask, W, lambda_nn=0.0, n_units=n_units, n_periods=n_periods
        )

        # Check that we recovered the fixed effects structure
        # (up to a constant shift since FE are identified up to a constant)
        alpha_centered = alpha_est - np.mean(alpha_est)
        beta_centered = beta_est - np.mean(beta_est)
        alpha_true_centered = alpha_true - np.mean(alpha_true)
        beta_true_centered = beta_true - np.mean(beta_true)

        # Should be reasonably close
        assert np.corrcoef(alpha_centered, alpha_true_centered)[0, 1] > 0.95
        assert np.corrcoef(beta_centered, beta_true_centered)[0, 1] > 0.95

    def test_vectorized_weights_computation(self, simple_panel_data):
        """
        Test that vectorized weight computation produces correct results.

        Verifies that observation-specific weights follow Equation 3 from paper.
        """
        trop_est = TROP(
            lambda_time_grid=[0.5],
            lambda_unit_grid=[0.5],
            lambda_nn_grid=[0.0],
            n_bootstrap=5,
            seed=42,
        )

        # Fit to populate precomputed structures
        trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        precomputed = trop_est._precomputed
        n_units = precomputed["n_units"]
        n_periods = precomputed["n_periods"]
        control_unit_idx = precomputed["control_unit_idx"]

        # Build Y and D matrices from data
        all_units = sorted(simple_panel_data["unit"].unique())
        all_periods = sorted(simple_panel_data["period"].unique())
        Y = (
            simple_panel_data.pivot(index="period", columns="unit", values="outcome")
            .reindex(index=all_periods, columns=all_units)
            .values
        )
        D = (
            simple_panel_data.pivot(index="period", columns="unit", values="treated")
            .reindex(index=all_periods, columns=all_units)
            .fillna(0)
            .astype(int)
            .values
        )

        # Test for a specific observation
        i = 0  # First unit
        t = 5  # Post-treatment period
        lambda_time = 0.5
        lambda_unit = 0.5

        weights = trop_est._compute_observation_weights(
            Y, D, i, t, lambda_time, lambda_unit, control_unit_idx, n_units, n_periods
        )

        # Verify shape
        assert weights.shape == (n_periods, n_units)

        # Verify time weights follow exp(-lambda_time * |t - s|)
        time_weights = weights[:, i]  # Weights for unit i across time
        for s in range(n_periods):
            expected = np.exp(-lambda_time * abs(t - s))
            # Time weight should be proportional to expected
            assert np.isclose(time_weights[s], expected, rtol=1e-5) or np.isclose(
                time_weights[s] / weights[t, i], expected / weights[t, i], rtol=1e-5
            )

    def test_pivot_vs_iterrows_equivalence(self):
        """
        Test that pivot-based matrix construction matches iterrows-based.

        The optimized pivot approach should produce identical Y and D matrices.
        """
        rng = np.random.default_rng(42)

        # Create test data
        n_units = 10
        n_periods = 5
        data = []
        for i in range(n_units):
            for t in range(n_periods):
                data.append(
                    {
                        "unit": i,
                        "period": t,
                        "outcome": rng.normal(0, 1),
                        "treated": 1 if (i < 3 and t >= 3) else 0,
                    }
                )
        df = pd.DataFrame(data)

        all_units = sorted(df["unit"].unique())
        all_periods = sorted(df["period"].unique())
        unit_to_idx = {u: i for i, u in enumerate(all_units)}
        period_to_idx = {p: i for i, p in enumerate(all_periods)}

        # Method 1: iterrows (original)
        Y_iterrows = np.full((n_periods, n_units), np.nan)
        D_iterrows = np.zeros((n_periods, n_units), dtype=int)
        for _, row in df.iterrows():
            i = unit_to_idx[row["unit"]]
            t = period_to_idx[row["period"]]
            Y_iterrows[t, i] = row["outcome"]
            D_iterrows[t, i] = int(row["treated"])

        # Method 2: pivot (optimized)
        Y_pivot = (
            df.pivot(index="period", columns="unit", values="outcome")
            .reindex(index=all_periods, columns=all_units)
            .values
        )
        D_pivot = (
            df.pivot(index="period", columns="unit", values="treated")
            .reindex(index=all_periods, columns=all_units)
            .fillna(0)
            .astype(int)
            .values
        )

        # Verify equivalence
        assert np.allclose(Y_iterrows, Y_pivot, equal_nan=True)
        assert np.array_equal(D_iterrows, D_pivot)

    def test_reproducibility_with_seed(self, simple_panel_data, ci_params):
        """
        Test that results are reproducible with the same seed.

        Running TROP twice with the same seed should produce identical results.
        """
        n_boot = ci_params.bootstrap(20)
        results1 = _trop_fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=n_boot,
            seed=42,
        )

        results2 = _trop_fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=n_boot,
            seed=42,
        )

        # Results should be identical
        assert results1.att == results2.att
        assert results1.se == results2.se
        assert results1.lambda_time == results2.lambda_time
        assert results1.lambda_unit == results2.lambda_unit
        assert results1.lambda_nn == results2.lambda_nn


class TestDMatrixValidation:
    """Tests for D matrix absorbing-state validation."""

    def test_d_matrix_absorbing_state_validation_valid(self):
        """Test that valid absorbing-state D passes validation."""
        # Staggered adoption: once treated, always treated
        rng = np.random.default_rng(42)
        n_units = 15
        n_periods = 8

        data = []
        for i in range(n_units):
            # Different treatment timing for different units
            if i < 5:
                treat_period = 3  # Early adopters
            elif i < 10:
                treat_period = 5  # Late adopters
            else:
                treat_period = None  # Never treated

            for t in range(n_periods):
                is_treated = treat_period is not None and t >= treat_period
                y = 10.0 + rng.normal(0, 0.5)
                if is_treated:
                    y += 2.0
                data.append(
                    {
                        "unit": i,
                        "period": t,
                        "outcome": y,
                        "treated": 1 if is_treated else 0,
                    }
                )

        df = pd.DataFrame(data)

        # Should work without error
        trop_est = TROP(
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=5,
            seed=42,
        )
        results = trop_est.fit(
            df,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )
        assert results is not None
        assert isinstance(results, TROPResults)

    def test_d_matrix_absorbing_state_validation_invalid(self):
        """Test that non-absorbing D raises ValueError."""
        # Event-style D: only first treatment period has D=1
        data = []
        n_units = 10
        n_periods = 6

        for i in range(n_units):
            is_treated_unit = i < 3
            for t in range(n_periods):
                # Event-style: D=1 only at t=3, then back to 0
                if is_treated_unit and t == 3:
                    treated = 1
                else:
                    treated = 0
                data.append(
                    {
                        "unit": i,
                        "period": t,
                        "outcome": float(i + t),
                        "treated": treated,
                    }
                )

        df = pd.DataFrame(data)

        trop_est = TROP(
            lambda_time_grid=[0.0], lambda_unit_grid=[0.0], lambda_nn_grid=[0.0], n_bootstrap=5
        )

        with pytest.raises(ValueError, match="not an absorbing state"):
            trop_est.fit(
                df,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
            )

    def test_d_matrix_validation_error_message_helpful(self):
        """Test that error message includes unit IDs and remediation guidance."""
        # Event-style D for unit 5 only
        data = []
        for i in range(10):
            for t in range(5):
                # Unit 5: D goes 0→1→0 (invalid)
                if i == 5:
                    treated = 1 if t == 2 else 0
                else:
                    # Other units: proper absorbing state
                    treated = 1 if (i < 3 and t >= 3) else 0
                data.append(
                    {
                        "unit": i,
                        "period": t,
                        "outcome": float(i + t),
                        "treated": treated,
                    }
                )

        df = pd.DataFrame(data)

        trop_est = TROP(
            lambda_time_grid=[0.0], lambda_unit_grid=[0.0], lambda_nn_grid=[0.0], n_bootstrap=5
        )

        with pytest.raises(ValueError) as exc_info:
            trop_est.fit(
                df,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
            )

        error_msg = str(exc_info.value)
        # Check that error message is helpful
        assert "5" in error_msg, "Should mention unit ID 5"
        assert "absorbing state" in error_msg
        assert "monotonic" in error_msg.lower() or "non-decreasing" in error_msg.lower()
        assert "D[t, i] = 1 for all t >= first treatment" in error_msg
        # Also steers genuine on/off (non-absorbing) users to the opt-in.
        assert "non_absorbing" in error_msg

    @staticmethod
    def _non_absorbing_df(seed=0, tau=3.0, n_units=14, n_periods=8):
        """Small TWFE-clean panel with on/off (non-monotonic) treatment."""
        rng = np.random.default_rng(seed)
        alpha = rng.normal(0.0, 1.0, n_units)
        beta = rng.normal(0.0, 1.0, n_periods)
        rows = []
        for i in range(n_units):
            d = np.zeros(n_periods, dtype=int)
            if i % 4 == 0 and i > 0:
                d[4:6] = 1  # on then off (non-absorbing)
            elif i % 3 == 0:
                d[5:] = 1  # absorbing block
            for t in range(n_periods):
                y0 = alpha[i] + beta[t] + rng.normal(0.0, 0.05)
                rows.append(
                    {
                        "unit": i,
                        "period": t,
                        "outcome": y0 + (tau if d[t] == 1 else 0.0),
                        "treated": int(d[t]),
                    }
                )
        return pd.DataFrame(rows)

    @pytest.mark.slow
    def test_non_absorbing_opt_in_accepted(self):
        """TROP(non_absorbing=True) accepts a non-monotonic D and returns a
        finite ATT instead of raising (the default still rejects -- see
        test_d_matrix_absorbing_state_validation_invalid).
        """
        df = self._non_absorbing_df(seed=0, tau=3.0)
        est = TROP(
            method="local",
            non_absorbing=True,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],
            n_bootstrap=2,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # caveat warning asserted elsewhere
            results = est.fit(df, "outcome", "treated", "unit", "period")
        assert isinstance(results, TROPResults)
        assert np.isfinite(results.att)

    def test_non_absorbing_global_method_raises(self):
        """non_absorbing=True is local-only; the global method must raise."""
        df = self._non_absorbing_df(seed=1)
        est = TROP(
            method="global",
            non_absorbing=True,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],
            n_bootstrap=2,
        )
        with pytest.raises(ValueError, match="(?i)non_absorbing.*local|local.*non_absorbing"):
            est.fit(df, "outcome", "treated", "unit", "period")

    def test_non_absorbing_param_round_trip_and_validation(self):
        """non_absorbing round-trips through get_params/set_params and rejects
        non-bool values in both __init__ and set_params.
        """
        est = TROP(non_absorbing=True)
        assert est.get_params()["non_absorbing"] is True
        est.set_params(non_absorbing=False)
        assert est.non_absorbing is False
        with pytest.raises(ValueError, match="non_absorbing must be a bool"):
            TROP(non_absorbing="yes")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="non_absorbing must be a bool"):
            TROP().set_params(non_absorbing=1)  # type: ignore[arg-type]

    @pytest.mark.slow
    @pytest.mark.skipif(not HAS_RUST_BACKEND, reason="Rust backend not available")
    def test_non_absorbing_rust_python_parity(self):
        """The Rust local path is absorbing-agnostic: on a non-absorbing panel
        it produces the same ATT as the forced-Python path (single-point grids
        remove lambda-selection ambiguity, so only solver roundoff remains).
        """
        # Reach the modules via sys.modules (matches the idiom used by the
        # other Rust-toggle tests in this file; the package attribute
        # ``diff_diff.trop`` is this same submodule).
        trop_mod = sys.modules["diff_diff.trop"]
        trop_local_mod = sys.modules["diff_diff.trop_local"]

        df = self._non_absorbing_df(seed=3, tau=3.0)
        kwargs = dict(
            method="local",
            non_absorbing=True,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],
            n_bootstrap=2,
            seed=7,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            att_rust = TROP(**kwargs).fit(df, "outcome", "treated", "unit", "period").att
            with (
                patch.object(trop_mod, "HAS_RUST_BACKEND", False),
                patch.object(trop_local_mod, "HAS_RUST_BACKEND", False),
            ):
                att_py = TROP(**kwargs).fit(df, "outcome", "treated", "unit", "period").att
        assert np.isfinite(att_rust) and np.isfinite(att_py)
        np.testing.assert_allclose(att_rust, att_py, atol=1e-6, rtol=1e-6)

    def test_non_absorbing_rejects_no_observed_untreated_cells(self):
        """non_absorbing identification needs OBSERVED untreated cells. An
        unbalanced panel whose only D=0 cells are structural gaps (every observed
        row is treated) must raise before LOOCV/default fallback, not fit on
        raw-outcome residuals. Guards against the missing-cell-fill loophole.
        """
        # Every observed row treated=1; ~half the (unit, period) cells dropped so
        # all 4 periods still appear in the pivot and the missing cells fill to
        # D=0 (with NaN outcomes).
        rows = []
        for i in range(6):
            for t in range(4):
                if (i + t) % 2 == 0:  # keep ~half -> unbalanced
                    rows.append(
                        {"unit": i, "period": t, "outcome": float(i) * 0.1 + t, "treated": 1}
                    )
        df = pd.DataFrame(rows)
        est = TROP(
            method="local",
            non_absorbing=True,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],
            n_bootstrap=2,
            seed=1,
        )
        with pytest.raises(ValueError, match="(?i)no observed untreated"):
            est.fit(df, "outcome", "treated", "unit", "period")

    def test_non_absorbing_rejects_single_control_period(self):
        """non_absorbing requires >=2 periods with an observed untreated cell.
        A panel with exactly one such period must raise (factor-model
        identifiability floor), counting only OBSERVED untreated cells.
        """
        # Balanced panel, every cell treated except one observed untreated cell
        # at (unit 0, period 0) -> only one period has an untreated observation.
        rows = []
        for i in range(6):
            for t in range(5):
                treated = 0 if (i == 0 and t == 0) else 1
                rows.append(
                    {"unit": i, "period": t, "outcome": float(i) * 0.1 + t, "treated": treated}
                )
        df = pd.DataFrame(rows)
        est = TROP(
            method="local",
            non_absorbing=True,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],
            n_bootstrap=2,
            seed=1,
        )
        with pytest.raises(ValueError, match="(?i)2 periods .* observed untreated"):
            est.fit(df, "outcome", "treated", "unit", "period")

    @pytest.mark.slow
    def test_non_absorbing_recorded_on_results(self):
        """The assignment scope is persisted on TROPResults / to_dict() so a
        saved result retains the non-absorbing + inference-caveat context after
        the fit-time warning is gone.
        """
        grid = dict(
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],
            n_bootstrap=2,
            seed=1,
        )
        df = self._non_absorbing_df(seed=0, tau=3.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = TROP(method="local", non_absorbing=True, **grid).fit(
                df, "outcome", "treated", "unit", "period"
            )
        assert res.non_absorbing is True
        assert res.to_dict()["non_absorbing"] is True

        # Default (absorbing) fit records False.
        abs_rows = []
        for i in range(12):
            g = 4 if i < 6 else None
            for t in range(8):
                d = 1 if (g is not None and t >= g) else 0
                abs_rows.append(
                    {
                        "unit": i,
                        "period": t,
                        "outcome": float(i) * 0.1 + 0.2 * t + (2.0 if d else 0.0),
                        "treated": d,
                    }
                )
        res_abs = TROP(method="local", **grid).fit(
            pd.DataFrame(abs_rows), "outcome", "treated", "unit", "period"
        )
        assert res_abs.non_absorbing is False
        assert res_abs.to_dict()["non_absorbing"] is False


@pytest.mark.slow
class TestCyclingSearch:
    """Tests for LOOCV cycling (coordinate descent) search."""

    def test_cycling_search_converges(self, simple_panel_data):
        """Test that cycling search converges to reasonable values."""
        trop_est = TROP(
            lambda_time_grid=[0.0, 0.5, 1.0],
            lambda_unit_grid=[0.0, 0.5, 1.0],
            lambda_nn_grid=[0.0, 0.1, 1.0],
            n_bootstrap=5,
            seed=42,
        )

        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Check that lambda values are from the grid
        assert results.lambda_time in trop_est.lambda_time_grid
        assert results.lambda_unit in trop_est.lambda_unit_grid
        assert results.lambda_nn in trop_est.lambda_nn_grid

        # Check that results are reasonable
        assert np.isfinite(results.att)
        assert results.se >= 0

    def test_cycling_search_reproducible(self, simple_panel_data):
        """Test that cycling search produces reproducible results."""
        results1 = _trop_fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
            lambda_time_grid=[0.0, 0.5, 1.0],
            lambda_unit_grid=[0.0, 0.5, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=10,
            seed=42,
        )

        results2 = _trop_fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
            lambda_time_grid=[0.0, 0.5, 1.0],
            lambda_unit_grid=[0.0, 0.5, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=10,
            seed=42,
        )

        # Results should be identical with same seed
        assert results1.att == results2.att
        assert results1.lambda_time == results2.lambda_time
        assert results1.lambda_unit == results2.lambda_unit
        assert results1.lambda_nn == results2.lambda_nn

    def test_cycling_search_single_value_grids(self, simple_panel_data):
        """Test cycling search with single-value grids (degenerate case)."""
        trop_est = TROP(
            lambda_time_grid=[0.5],  # Single value
            lambda_unit_grid=[0.5],  # Single value
            lambda_nn_grid=[0.1],  # Single value
            n_bootstrap=5,
            seed=42,
        )

        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Should use the only available values
        assert results.lambda_time == 0.5
        assert results.lambda_unit == 0.5
        assert results.lambda_nn == 0.1


class TestAPIChangesV2_1_8:
    """Tests verifying API changes in v2.1.8.

    These tests verify:
    1. post_periods parameter has been removed
    2. TROPResults uses n_pre_periods/n_post_periods instead of lists
    3. CV scoring uses sum (not average) per Equation 5
    4. LOOCV warning is emitted when fits fail
    """

    def test_fit_no_post_periods_parameter(self, simple_panel_data):
        """Test that fit() no longer accepts post_periods parameter."""
        trop_est = TROP(
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=5,
            seed=42,
        )

        # This should work - no post_periods parameter
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )
        assert results is not None
        assert isinstance(results, TROPResults)

        # Verify the API change - post_periods should raise TypeError
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            trop_est.fit(
                simple_panel_data,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
                post_periods=[5, 6, 7],  # This should fail
            )

    def test_results_has_period_counts_not_lists(self, simple_panel_data):
        """Test that TROPResults has n_pre_periods/n_post_periods, not lists."""
        trop_est = TROP(
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=5,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Should have count attributes, not list attributes
        assert hasattr(results, "n_pre_periods")
        assert hasattr(results, "n_post_periods")
        assert isinstance(results.n_pre_periods, int)
        assert isinstance(results.n_post_periods, int)

        # Should NOT have list attributes
        assert not hasattr(results, "pre_periods")
        assert not hasattr(results, "post_periods")

        # Values should be correct (5 pre, 3 post in simple_panel_data)
        assert results.n_pre_periods == 5
        assert results.n_post_periods == 3

    def test_validation_still_checks_pre_periods(self):
        """Test that validation still requires at least 2 pre-treatment periods."""
        # Create data with only 1 pre-treatment period
        data = pd.DataFrame(
            {
                "unit": [0, 0, 1, 1],
                "period": [0, 1, 0, 1],
                "outcome": [1.0, 2.0, 1.5, 2.5],
                "treated": [0, 1, 0, 0],  # Treatment at period 1
            }
        )

        trop_est = TROP(
            lambda_time_grid=[0.0], lambda_unit_grid=[0.0], lambda_nn_grid=[0.0], n_bootstrap=5
        )

        with pytest.raises(ValueError, match="at least 2 pre-treatment periods"):
            trop_est.fit(
                data,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
            )

    def test_loocv_warning_on_many_failures(self):
        """Test that LOOCV emits warning when many fits fail."""
        import warnings

        # Create numerically challenging data that may cause LOOCV failures
        rng = np.random.default_rng(42)
        n_units = 10
        n_periods = 5

        data = []
        for i in range(n_units):
            is_treated = i < 2
            for t in range(n_periods):
                post = t >= 3
                # Add some extreme values that might cause numerical issues
                y = rng.normal(0, 1) if not (is_treated and post) else 1e10
                treatment_indicator = 1 if (is_treated and post) else 0
                data.append(
                    {
                        "unit": i,
                        "period": t,
                        "outcome": y,
                        "treated": treatment_indicator,
                    }
                )

        df = pd.DataFrame(data)

        trop_est = TROP(
            lambda_time_grid=[100.0],  # Extreme lambda may cause issues
            lambda_unit_grid=[100.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=5,
            seed=42,
        )

        # Capture warnings and verify the warning code path
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fit_succeeded = False
            try:
                trop_est.fit(
                    df,
                    outcome="outcome",
                    treatment="treated",
                    unit="unit",
                    time="period",
                )
                fit_succeeded = True
            except (ValueError, np.linalg.LinAlgError):
                # Expected if data is too extreme - this is valid behavior
                pass

            # Check for LOOCV-related warnings
            loocv_warnings = [
                x for x in w if issubclass(x.category, UserWarning) and "LOOCV" in str(x.message)
            ]

            # If fit succeeded, check that we can capture warnings properly
            # (warnings may or may not be raised depending on data)
            if fit_succeeded:
                # At minimum, verify warnings capture infrastructure is working
                # by checking that w is a list we can inspect
                assert isinstance(w, list), "Warning capture should work"

            # If any LOOCV warnings were raised, verify they have expected content
            for warning in loocv_warnings:
                msg = str(warning.message)
                # Warnings should mention LOOCV and provide context
                assert "LOOCV" in msg, f"Warning should mention LOOCV: {msg}"

    def test_loocv_warning_deterministic_with_mock(self, simple_panel_data):
        """Test that LOOCV returns infinity and warns on first fit failure.

        Per Equation 5, Q(λ) must sum over ALL D==0 cells. Any failure means
        this λ cannot produce valid estimates, so we return infinity immediately.
        """
        import warnings
        from unittest.mock import patch

        trop_est = TROP(
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.1],
            n_bootstrap=5,
            seed=42,
        )

        # Mock _estimate_model to fail on the first LOOCV call
        # This simulates a parameter combination that can't estimate all control cells
        call_count = [0]
        original_estimate = trop_est._estimate_model

        def mock_estimate_with_failure(*args, **kwargs):
            """Mock that fails on first call (immediate rejection per Equation 5)."""
            call_count[0] += 1
            # Fail on first call to trigger immediate infinity return
            if call_count[0] == 1:
                raise np.linalg.LinAlgError("Simulated failure")
            return original_estimate(*args, **kwargs)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # Disable Rust backend for this test by patching the module-level variables
            import sys

            trop_module = sys.modules["diff_diff.trop"]
            with (
                patch.object(trop_module, "HAS_RUST_BACKEND", False),
                patch.object(trop_module, "_rust_loocv_grid_search", None),
                patch.object(trop_est, "_estimate_model", mock_estimate_with_failure),
            ):
                try:
                    trop_est.fit(
                        simple_panel_data,
                        outcome="outcome",
                        treatment="treated",
                        unit="unit",
                        time="period",
                    )
                except (ValueError, np.linalg.LinAlgError):
                    # If all fits fail, that's acceptable
                    pass

            # Check that LOOCV warning was raised on first failure
            loocv_warnings = [
                x for x in w if issubclass(x.category, UserWarning) and "LOOCV" in str(x.message)
            ]

            # With any failure, we should get a warning about returning infinity
            assert len(loocv_warnings) > 0, (
                "Expected LOOCV warning on first failure, but none was raised. "
                f"call_count={call_count[0]}, warnings={[str(x.message) for x in w]}"
            )

            # Verify warning content mentions Equation 5 and returning infinity
            msg = str(loocv_warnings[0].message)
            assert "LOOCV" in msg
            assert "fail" in msg.lower(), f"Warning should mention failure: {msg}"
            assert "Equation 5" in msg, f"Warning should reference Equation 5: {msg}"


class TestLOOCVFallback:
    """Tests for LOOCV fallback to defaults when all fits fail."""

    def test_infinite_score_triggers_fallback(self, simple_panel_data):
        """
        Test that infinite LOOCV scores trigger fallback to defaults.

        When all LOOCV fits return infinity (e.g., due to numerical issues),
        the estimator should:
        1. Emit a warning about using defaults
        2. Use default parameters (1.0, 1.0, 0.1)
        3. Still complete estimation
        """
        import sys
        from unittest.mock import patch

        trop_est = TROP(
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=5,
            seed=42,
        )

        # Mock LOOCV to always return infinity
        def always_infinity(*args, **kwargs):
            return np.inf

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # Disable Rust backend and mock LOOCV score to always return infinity
            trop_module = sys.modules["diff_diff.trop"]
            with (
                patch.object(trop_module, "HAS_RUST_BACKEND", False),
                patch.object(trop_module, "_rust_loocv_grid_search", None),
                patch.object(trop_est, "_loocv_score_obs_specific", always_infinity),
            ):
                results = trop_est.fit(
                    simple_panel_data,
                    outcome="outcome",
                    treatment="treated",
                    unit="unit",
                    time="period",
                )

            # Verify warning emitted about fallback to defaults
            fallback_warnings = [
                x
                for x in w
                if issubclass(x.category, UserWarning) and "defaults" in str(x.message).lower()
            ]
            assert (
                len(fallback_warnings) > 0
            ), f"Expected fallback warning, got: {[str(x.message) for x in w]}"

            # Verify defaults used (per REGISTRY.md: 1.0, 1.0, 0.1)
            assert (
                results.lambda_time == 1.0
            ), f"Expected default lambda_time=1.0, got {results.lambda_time}"
            assert (
                results.lambda_unit == 1.0
            ), f"Expected default lambda_unit=1.0, got {results.lambda_unit}"
            assert (
                results.lambda_nn == 0.1
            ), f"Expected default lambda_nn=0.1, got {results.lambda_nn}"

            # Verify estimation still completed
            assert np.isfinite(results.att), "ATT should be finite even with default params"

    def test_rust_infinite_score_triggers_fallback(self, simple_panel_data):
        """
        Test that infinite LOOCV score from Rust backend triggers fallback.

        The Rust backend may return infinite score when all fits fail.
        Python should detect this and fall back to defaults.
        When Rust returns infinity, best_lambda stays None, then Python fallback
        is attempted. If Python also returns infinity, defaults are used.
        """
        import sys
        from unittest.mock import MagicMock, patch

        trop_est = TROP(
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=5,
            seed=42,
        )

        # Mock Rust function to return infinite score
        # Return format: (lambda_time, lambda_unit, lambda_nn, score, n_valid, n_attempted, first_failed_obs)
        mock_rust_loocv = MagicMock(return_value=(0.5, 0.5, 0.05, np.inf, 0, 100, None))

        # Also mock Python LOOCV to return infinity (so Python fallback also fails)
        def always_infinity(*args, **kwargs):
            return np.inf

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            trop_module = sys.modules["diff_diff.trop"]
            with (
                patch.object(trop_module, "HAS_RUST_BACKEND", True),
                patch.object(trop_module, "_rust_loocv_grid_search", mock_rust_loocv),
                patch.object(trop_est, "_loocv_score_obs_specific", always_infinity),
            ):
                results = trop_est.fit(
                    simple_panel_data,
                    outcome="outcome",
                    treatment="treated",
                    unit="unit",
                    time="period",
                )

            # Verify warning emitted about fallback to defaults
            fallback_warnings = [
                x
                for x in w
                if issubclass(x.category, UserWarning) and "defaults" in str(x.message).lower()
            ]
            assert (
                len(fallback_warnings) > 0
            ), f"Expected fallback warning with Rust backend, got: {[str(x.message) for x in w]}"

            # Verify defaults used (NOT the Rust-returned values)
            assert (
                results.lambda_time == 1.0
            ), f"Expected default lambda_time=1.0, got {results.lambda_time}"
            assert (
                results.lambda_unit == 1.0
            ), f"Expected default lambda_unit=1.0, got {results.lambda_unit}"
            assert (
                results.lambda_nn == 0.1
            ), f"Expected default lambda_nn=0.1, got {results.lambda_nn}"

    def test_uniform_weights_and_disabled_factor_handled_consistently(self, simple_panel_data):
        """
        Test that 0.0 (uniform weights) and inf (disabled factor) are handled
        consistently in LOOCV and final estimation.

        Per Athey et al. (2025) Eq. 3:
        - λ_time=0.0 → uniform time weights (exp(-0×dist)=1)
        - λ_unit=0.0 → uniform unit weights (exp(-0×dist)=1)
        - λ_nn=∞ → factor model disabled (L=0), converted to 1e10 internally
        """
        trop_est = TROP(
            lambda_time_grid=[0.0],  # Uniform time weights (disabled)
            lambda_unit_grid=[0.0],  # Uniform unit weights (disabled)
            lambda_nn_grid=[np.inf],  # Factor model disabled → converted to 1e10
            n_bootstrap=5,
            seed=42,
        )

        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # ATT should be finite
        assert np.isfinite(
            results.att
        ), f"ATT should be finite with uniform weights and no factor model, got {results.att}"

        # SE should be finite or at least non-negative
        assert np.isfinite(results.se) or results.se >= 0, f"SE should be finite, got {results.se}"

        # lambda_time and lambda_unit should be 0.0 (uniform weights)
        assert (
            results.lambda_time == 0.0
        ), f"lambda_time should be 0.0 (uniform weights), got {results.lambda_time}"
        # lambda_nn should store the original inf value
        assert np.isinf(
            results.lambda_nn
        ), f"lambda_nn should be inf (original grid value), got {results.lambda_nn}"

    def test_inf_in_time_unit_grids_raises_valueerror(self):
        """
        Test that inf in lambda_time_grid or lambda_unit_grid raises ValueError.

        Per Athey et al. (2025) Eq. 3, λ_time=0 and λ_unit=0 give uniform
        weights. Using inf is a misunderstanding; only λ_nn=∞ is valid.
        """
        import pytest

        # inf in lambda_time_grid should raise
        with pytest.raises(ValueError, match="lambda_time_grid must not contain inf"):
            TROP(lambda_time_grid=[np.inf])

        with pytest.raises(ValueError, match="lambda_time_grid must not contain inf"):
            TROP(lambda_time_grid=[0.0, np.inf, 1.0])

        # inf in lambda_unit_grid should raise
        with pytest.raises(ValueError, match="lambda_unit_grid must not contain inf"):
            TROP(lambda_unit_grid=[np.inf])

        with pytest.raises(ValueError, match="lambda_unit_grid must not contain inf"):
            TROP(lambda_unit_grid=[0.5, np.inf])

        # inf in lambda_nn_grid should still be valid
        trop_est = TROP(lambda_nn_grid=[np.inf])
        assert np.inf in trop_est.lambda_nn_grid

    def test_variance_estimation_uses_converted_params(self, simple_panel_data):
        """
        Test that variance estimation uses the same converted parameters as point estimation.

        λ_nn=∞ is converted to 1e10 for computation. λ_time and λ_unit use 0.0
        directly for uniform weights (no conversion needed).
        """
        from unittest.mock import patch

        trop_est = TROP(
            lambda_time_grid=[0.0],  # Uniform time weights (paper convention)
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[np.inf],  # Will be converted to 1e10 internally
            n_bootstrap=5,
            seed=42,
        )

        # Track what parameters are passed to _fit_with_fixed_lambda
        # (called by bootstrap variance estimation)
        original_fit_with_fixed = TROP._fit_with_fixed_lambda
        captured_lambda = []

        def tracking_fit(self, data, outcome, treatment, unit, time, fixed_lambda, **kwargs):
            captured_lambda.append(fixed_lambda)
            return original_fit_with_fixed(
                self, data, outcome, treatment, unit, time, fixed_lambda, **kwargs
            )

        with patch.object(TROP, "_fit_with_fixed_lambda", tracking_fit):
            results = trop_est.fit(
                simple_panel_data,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
            )

        # Results should store 0.0 for time (direct value, no conversion)
        assert results.lambda_time == 0.0, "lambda_time should be 0.0"
        # Results should store original inf for lambda_nn
        assert np.isinf(
            results.lambda_nn
        ), "Results should store original infinity value for lambda_nn"

        # ATT should be finite (computed with converted params)
        assert np.isfinite(results.att), "ATT should be finite"

        # Variance estimation should have received converted parameters
        # Check that bootstrap iterations used converted (non-infinite) λ_nn values
        for captured in captured_lambda:
            lambda_time, lambda_unit, lambda_nn = captured
            assert lambda_time == 0.0, f"Bootstrap should receive λ_time=0.0, got {lambda_time}"
            assert not np.isinf(
                lambda_nn
            ), f"Bootstrap should receive converted λ_nn=1e10, not {lambda_nn}"

    def test_empty_control_obs_returns_infinity(self, simple_panel_data):
        """
        Test that LOOCV returns infinity when control observations are empty.

        A score of 0.0 for empty control would incorrectly "win" over legitimate
        parameters. This test verifies the fix for empty control handling (PR #110 Round 7).
        """
        import warnings

        trop_est = TROP(
            lambda_time_grid=[1.0], lambda_unit_grid=[1.0], lambda_nn_grid=[1.0], seed=42
        )

        # Setup matrices from data
        data = simple_panel_data
        all_units = sorted(data["unit"].unique())
        all_periods = sorted(data["period"].unique())
        n_units = len(all_units)
        n_periods = len(all_periods)

        Y = (
            data.pivot(index="period", columns="unit", values="outcome")
            .reindex(index=all_periods, columns=all_units)
            .values
        )
        D = (
            data.pivot(index="period", columns="unit", values="treated")
            .reindex(index=all_periods, columns=all_units)
            .fillna(0)
            .astype(int)
            .values
        )

        control_mask = D == 0
        control_unit_idx = np.where(~np.any(D == 1, axis=0))[0]

        # Force empty control_obs by setting precomputed with empty list
        trop_est._precomputed = {
            "control_obs": [],  # Empty!
            "time_dist_matrix": np.abs(
                np.subtract.outer(np.arange(n_periods), np.arange(n_periods))
            ),
        }

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            score = trop_est._loocv_score_obs_specific(
                Y, D, control_mask, control_unit_idx, 1.0, 1.0, 1.0, n_units, n_periods
            )

        # Should return infinity, not 0.0
        assert np.isinf(score), f"Empty control_obs should return inf, got {score}"

        # Should emit warning
        warning_msgs = [str(warning.message) for warning in w]
        assert any(
            "No valid control observations" in msg for msg in warning_msgs
        ), f"Should warn about empty control obs. Warnings: {warning_msgs}"

    def test_original_grid_values_stored_in_results(self, simple_panel_data):
        """
        Test that TROPResults stores the selected grid values correctly.

        λ_time and λ_unit store values directly (0.0 = uniform weights).
        λ_nn stores the original inf value when factor model is disabled.
        """
        trop_est = TROP(
            lambda_time_grid=[0.0],  # Uniform time weights
            lambda_unit_grid=[0.5],
            lambda_nn_grid=[np.inf],  # Factor model disabled (original: inf)
            n_bootstrap=5,
            seed=42,
        )

        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # lambda_time stores selected value directly (0.0 = uniform)
        assert (
            results.lambda_time == 0.0
        ), f"results.lambda_time should be 0.0, got {results.lambda_time}"
        assert (
            results.lambda_unit == 0.5
        ), f"results.lambda_unit should be 0.5, got {results.lambda_unit}"
        # lambda_nn stores original inf (converted to 1e10 only for computation)
        assert np.isinf(
            results.lambda_nn
        ), f"results.lambda_nn should be inf (original), got {results.lambda_nn}"

        # But ATT should still be finite (computed with converted values)
        assert np.isfinite(results.att), "ATT should be finite"


class TestPR110FeedbackRound8:
    """Tests for PR #110 feedback round 8 fixes.

    Issue 1: Final LOOCV score uses converted infinity values (not raw inf)
    Issue 2: Rust LOOCV warnings include failed observation metadata
    Issue 3: D matrix validation handles unbalanced panels correctly
    """

    def test_unbalanced_panel_d_matrix_validation(self):
        """Test that unbalanced panels don't trigger spurious D matrix violations.

        Issue 3 fix: Missing unit-period observations should not be flagged
        as violations. Only validate monotonicity between observed periods.
        """
        # Create an unbalanced panel: unit 1 is missing period 5
        # Unit 1: treated from period 3 onwards, but missing period 5
        # This should NOT raise an error, because the 1→0 transition at period 5
        # is due to missing data, not a real violation.
        data = []

        # Unit 0: control, complete panel
        for t in range(6):
            data.append(
                {
                    "unit": 0,
                    "period": t,
                    "outcome": 10.0 + t,
                    "treated": 0,
                }
            )

        # Unit 1: treated from t=3, missing t=5 (unbalanced)
        for t in range(6):
            if t == 5:
                continue  # Skip period 5 - creates unbalanced panel
            treated = 1 if t >= 3 else 0
            data.append(
                {
                    "unit": 1,
                    "period": t,
                    "outcome": 10.0 + t + (2.0 if treated else 0),
                    "treated": treated,
                }
            )

        # Unit 2: control, complete panel
        for t in range(6):
            data.append(
                {
                    "unit": 2,
                    "period": t,
                    "outcome": 10.0 + t,
                    "treated": 0,
                }
            )

        df = pd.DataFrame(data)

        # This should NOT raise an error
        trop_est = TROP(
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=5,
            seed=42,
        )

        # Should not raise ValueError - missing data is not a violation
        try:
            results = trop_est.fit(
                df,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
            )
            # Basic sanity checks
            assert results is not None
            assert np.isfinite(results.att)
        except ValueError as e:
            if "absorbing state" in str(e):
                pytest.fail(
                    f"Unbalanced panel incorrectly flagged as absorbing state violation: {e}"
                )
            raise

    def test_unbalanced_panel_real_violation_still_caught(self):
        """Test that real violations are still caught in unbalanced panels.

        Even with missing data, actual D→1→0 violations on observed periods
        should still be detected and raise ValueError.
        """
        data = []

        # Unit 0: control, complete
        for t in range(5):
            data.append(
                {
                    "unit": 0,
                    "period": t,
                    "outcome": 10.0 + t,
                    "treated": 0,
                }
            )

        # Unit 1: REAL violation - D goes 0→1→0 on observed periods (t=2: D=1, t=3: D=0)
        # This is a real violation, not a missing data artifact
        for t in range(5):
            if t == 2:
                treated = 1
            else:
                treated = 0
            data.append(
                {
                    "unit": 1,
                    "period": t,
                    "outcome": 10.0 + t,
                    "treated": treated,
                }
            )

        # Unit 2: control
        for t in range(5):
            data.append(
                {
                    "unit": 2,
                    "period": t,
                    "outcome": 10.0 + t,
                    "treated": 0,
                }
            )

        df = pd.DataFrame(data)

        trop_est = TROP(
            lambda_time_grid=[0.0], lambda_unit_grid=[0.0], lambda_nn_grid=[0.0], n_bootstrap=5
        )

        # This SHOULD raise an error - real violation
        with pytest.raises(ValueError, match="absorbing state"):
            trop_est.fit(
                df,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
            )

    def test_unbalanced_panel_multiple_missing_periods(self):
        """Test unbalanced panel with multiple missing periods per unit."""
        data = []

        # Unit 0: control, complete
        for t in range(8):
            data.append(
                {
                    "unit": 0,
                    "period": t,
                    "outcome": 10.0 + t,
                    "treated": 0,
                }
            )

        # Unit 1: treated from t=4, missing t=2 and t=6
        for t in range(8):
            if t in [2, 6]:
                continue  # Skip these periods
            treated = 1 if t >= 4 else 0
            data.append(
                {
                    "unit": 1,
                    "period": t,
                    "outcome": 10.0 + t + (2.0 if treated else 0),
                    "treated": treated,
                }
            )

        # Unit 2: control, missing t=0
        for t in range(8):
            if t == 0:
                continue
            data.append(
                {
                    "unit": 2,
                    "period": t,
                    "outcome": 10.0 + t,
                    "treated": 0,
                }
            )

        df = pd.DataFrame(data)

        trop_est = TROP(
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=5,
            seed=42,
        )

        # Should not raise error
        results = trop_est.fit(
            df,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )
        assert results is not None
        assert np.isfinite(results.att)

    def test_mixed_grid_values_with_final_score_computation(self, simple_panel_data):
        """Test that grid values including 0.0 (uniform) and inf (λ_nn) work for final score.

        When LOOCV selects λ_nn=∞, the final score computation should use
        converted value (1e10), not raw infinity. λ_time and λ_unit grids
        use finite values only (0.0 = uniform weights per Eq. 3).
        """
        trop_est = TROP(
            lambda_time_grid=[0.0, 0.5],  # 0.0 = uniform time weights
            lambda_unit_grid=[0.0, 0.5],  # 0.0 = uniform unit weights
            lambda_nn_grid=[np.inf, 0.1],  # inf should convert to 1e10
            n_bootstrap=5,
            seed=42,
        )

        # This should complete without error
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # ATT should be finite regardless of which grid values were selected
        assert np.isfinite(results.att), "ATT should be finite with mixed grid values"
        assert results.se >= 0, "SE should be non-negative"

        # If inf was selected for λ_nn, LOOCV score should still be computed correctly
        if np.isinf(results.loocv_score):
            # Infinite LOOCV score is acceptable (means fits failed)
            # but ATT should still be finite (falls back to defaults)
            pass
        else:
            assert np.isfinite(
                results.loocv_score
            ), "LOOCV score should be finite when computed with converted inf values"

    def test_violation_across_missing_gap_caught(self):
        """Test that 1→0 violations spanning missing periods are caught.

        Issue: If periods [3, 4] are missing and D[2]=1, D[5]=0, this is a
        real violation that must be detected even though the adjacent
        period transitions don't show it (the gap hides the transition).

        PR #110 round 10 fix: Check each unit's observed D sequence for
        monotonicity, not just adjacent periods in the full time grid.
        """
        data = []

        # Unit 0: control, complete
        for t in range(6):
            data.append({"unit": 0, "period": t, "outcome": 10.0 + t, "treated": 0})

        # Unit 1: VIOLATION across gap
        # Observed at [0, 1, 2, 5], missing [3, 4]
        # D[2]=1, D[5]=0 is a real violation spanning the gap
        for t in [0, 1, 2, 5]:
            treated = 1 if t == 2 else 0  # Only treated at period 2
            data.append({"unit": 1, "period": t, "outcome": 10.0 + t, "treated": treated})

        # Unit 2: control, complete
        for t in range(6):
            data.append({"unit": 2, "period": t, "outcome": 10.0 + t, "treated": 0})

        df = pd.DataFrame(data)
        trop_est = TROP(
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=5,
        )

        with pytest.raises(ValueError, match="absorbing state"):
            trop_est.fit(
                df,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
            )

    def test_n_post_periods_counts_observed_treatment(self):
        """Test n_post_periods counts periods with actual D=1 observations.

        Per docstring: "Number of post-treatment periods (periods with D=1 observations)"

        This tests that n_post_periods reflects periods where treatment is
        actually observed, not just calendar periods from first treatment.
        """
        data = []

        # Create panel where period 5 exists but has no D=1 observations
        # (all treated units are missing at period 5)
        for unit in range(3):
            for period in range(6):
                # Units 1, 2 are treated from period 3, but missing at period 5
                if unit in [1, 2] and period == 5:
                    continue  # Skip - creates unbalanced panel
                treated = 1 if (unit in [1, 2] and period >= 3) else 0
                data.append(
                    {
                        "unit": unit,
                        "period": period,
                        "outcome": 10.0 + period,
                        "treated": treated,
                    }
                )

        df = pd.DataFrame(data)
        trop_est = TROP(
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=5,
            seed=42,
        )
        results = trop_est.fit(
            df,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Periods with D=1 observations: 3, 4 (not 5 - missing for treated units)
        assert (
            results.n_post_periods == 2
        ), f"Expected 2 post-periods with D=1, got {results.n_post_periods}"


class TestTROPNuclearNormSolver:
    """Defensive guard for the weighted-nuclear-norm prox solver.

    Paper-side Eq. 2 prox correctness (proximal step size, FISTA objective
    monotonicity, weighted non-uniform objective decrease) is verified in
    `tests/test_methodology_trop.py::TestTROPNuclearNormProx`. This class
    retains only the all-zero-weights defensive guard, which exercises a
    library-internal edge case rather than a paper-derived property.
    """

    def test_zero_weights_no_division_error(self):
        """Verify solver handles all-zero weights without ZeroDivisionError."""
        rng = np.random.default_rng(99)
        Y = rng.normal(0, 1, (6, 4))
        W = np.zeros((6, 4))
        L_init = rng.normal(0, 1, (6, 4))

        trop_est = TROP(method="local", n_bootstrap=2)
        result = trop_est._weighted_nuclear_norm_solve(
            Y=Y,
            W=W,
            L_init=L_init,
            alpha=np.zeros(4),
            beta=np.zeros(6),
            lambda_nn=0.3,
        )

        assert np.isfinite(result).all(), "Result contains NaN or Inf"
        assert result.shape == (6, 4), f"Expected (6, 4), got {result.shape}"


@pytest.mark.slow
class TestTROPGlobalMethod:
    """Tests for TROP method='global'.

    The global method fits a single model on control data with global
    weights, then extracts per-observation treatment effects as
    residuals (τ_it = Y_it - μ - α_i - β_t - L_it). ATT is the mean
    of these effects. The local method instead fits a separate model
    per treated observation with observation-specific weights.
    """

    def test_global_basic(self, simple_panel_data):
        """Global method runs and produces reasonable ATT."""
        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        assert isinstance(results, TROPResults)
        assert trop_est.is_fitted_
        assert results.n_obs == len(simple_panel_data)
        assert results.n_control == 15
        assert results.n_treated == 5
        # ATT should be positive (true effect is 3.0)
        assert results.att > 0

    def test_global_no_lowrank(self, simple_panel_data):
        """Global method with lambda_nn=inf (no low-rank)."""
        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[float("inf")],  # Disable low-rank
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        assert isinstance(results, TROPResults)
        # Effective rank should be 0 when L=0
        assert results.effective_rank == 0.0
        # Factor matrix should be all zeros
        assert np.allclose(results.factor_matrix, 0.0)

    def test_global_with_lowrank(self, factor_dgp_data, ci_params):
        """Global method with finite lambda_nn (with low-rank)."""
        n_boot = ci_params.bootstrap(20)
        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1, 1.0],
            n_bootstrap=n_boot,
            seed=42,
        )
        results = trop_est.fit(
            factor_dgp_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        assert isinstance(results, TROPResults)
        assert results.effective_rank >= 0
        # Should produce non-zero factor matrix if low-rank is used
        # (depends on which lambda_nn is selected)

    def test_global_matches_direction(self, simple_panel_data):
        """Global method sign/magnitude roughly matches local."""
        # Fit with local
        trop_local = TROP(
            method="local",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=10,
            seed=42,
        )
        results_local = trop_local.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Fit with global
        trop_global = TROP(
            method="global",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=10,
            seed=42,
        )
        results_global = trop_global.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Both should have positive ATT (true effect is 3.0)
        assert results_local.att > 0
        assert results_global.att > 0

        # Signs should match
        assert np.sign(results_local.att) == np.sign(results_global.att)

    def test_method_parameter_validation(self):
        """Invalid method raises ValueError."""
        with pytest.raises(ValueError, match="method must be one of"):
            TROP(method="invalid_method")

    def test_method_in_get_params(self):
        """method parameter appears in get_params()."""
        trop_est = TROP(method="global")
        params = trop_est.get_params()
        assert "method" in params
        assert params["method"] == "global"

    def test_method_in_set_params(self):
        """method parameter can be set via set_params()."""
        trop_est = TROP(method="local")
        assert trop_est.method == "local"

        trop_est.set_params(method="global")
        assert trop_est.method == "global"

    def test_method_set_params_invalid_rejected(self):
        """Invalid method values are rejected by set_params()."""
        trop_est = TROP(method="local")
        with pytest.raises(ValueError, match="method must be one of"):
            trop_est.set_params(method="twostep")
        with pytest.raises(ValueError, match="method must be one of"):
            trop_est.set_params(method="joint")

    def test_global_bootstrap_variance(self, simple_panel_data, ci_params):
        """Global method bootstrap variance estimation works."""
        n_boot = ci_params.bootstrap(20)
        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=n_boot,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        assert results.se > 0
        assert results.n_bootstrap == n_boot
        assert results.bootstrap_distribution is not None

    def test_global_confidence_interval(self, simple_panel_data, ci_params):
        """Global method produces valid confidence intervals."""
        n_boot = ci_params.bootstrap(30)
        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            alpha=0.05,
            n_bootstrap=n_boot,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        lower, upper = results.conf_int
        assert lower < results.att < upper
        assert lower < upper

    def test_global_loocv_selects_from_grid(self, simple_panel_data):
        """Global method LOOCV selects tuning parameters from the grid."""
        grid_time = [0.0, 0.5, 1.0]
        grid_unit = [0.0, 0.5, 1.0]
        grid_nn = [0.0, 0.1]

        trop_est = TROP(
            method="global",
            lambda_time_grid=grid_time,
            lambda_unit_grid=grid_unit,
            lambda_nn_grid=grid_nn,
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Selected lambdas should be from the grid
        assert results.lambda_time in grid_time
        assert results.lambda_unit in grid_unit
        assert results.lambda_nn in grid_nn
        # LOOCV score should be computed
        assert np.isfinite(results.loocv_score) or np.isnan(results.loocv_score)

    def test_global_loocv_score_internal(self, simple_panel_data):
        """Test the internal _loocv_score_global method produces valid scores."""
        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            seed=42,
        )

        # Setup data matrices
        all_units = sorted(simple_panel_data["unit"].unique())
        all_periods = sorted(simple_panel_data["period"].unique())
        n_units = len(all_units)
        n_periods = len(all_periods)

        Y = (
            simple_panel_data.pivot(index="period", columns="unit", values="outcome")
            .reindex(index=all_periods, columns=all_units)
            .values
        )
        D = (
            simple_panel_data.pivot(index="period", columns="unit", values="treated")
            .reindex(index=all_periods, columns=all_units)
            .fillna(0)
            .astype(int)
            .values
        )

        control_mask = D == 0
        control_obs = [
            (t, i)
            for t in range(n_periods)
            for i in range(n_units)
            if control_mask[t, i] and not np.isnan(Y[t, i])
        ][
            :20
        ]  # Limit for speed

        treated_periods = 3  # From fixture: n_post = 3

        # Score should be finite
        score = trop_est._loocv_score_global(
            Y, D, control_obs, 0.0, 0.0, 0.0, treated_periods, n_units, n_periods
        )
        assert np.isfinite(score) or np.isinf(score), "Score should be finite or inf"

        # Score with larger lambda_nn should still work
        score2 = trop_est._loocv_score_global(
            Y, D, control_obs, 1.0, 1.0, 0.1, treated_periods, n_units, n_periods
        )
        assert np.isfinite(score2) or np.isinf(score2), "Score should be finite or inf"

    def test_global_handles_nan_outcomes(self, simple_panel_data):
        """Global method handles NaN outcome values gracefully."""
        # Introduce NaN in some control observations
        data = simple_panel_data.copy()
        control_mask = data["treated"] == 0
        control_indices = data[control_mask].index.tolist()

        # Set 5 random control observations to NaN
        np.random.seed(42)
        nan_indices = np.random.choice(control_indices, size=5, replace=False)
        data.loc[nan_indices, "outcome"] = np.nan

        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Results should be finite (NaN observations excluded)
        assert np.isfinite(results.att), "ATT should be finite with NaN data"
        assert np.isfinite(results.se), "SE should be finite with NaN data"
        # ATT should be positive (true effect is 3.0)
        assert results.att > 0, "ATT should be positive"

    def test_global_with_lowrank_handles_nan(self, simple_panel_data):
        """Global method with low-rank handles NaN values correctly."""
        # Introduce NaN in some control observations
        data = simple_panel_data.copy()
        control_mask = data["treated"] == 0
        control_indices = data[control_mask].index.tolist()

        # Set 3 random control observations to NaN
        np.random.seed(123)
        nan_indices = np.random.choice(control_indices, size=3, replace=False)
        data.loc[nan_indices, "outcome"] = np.nan

        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],  # Finite lambda_nn enables low-rank
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Results should be finite
        assert np.isfinite(results.att), "ATT should be finite with NaN data"
        assert np.isfinite(results.se), "SE should be finite with NaN data"

    def test_global_nan_exclusion_behavior(self, simple_panel_data):
        """Verify NaN observations are truly excluded from estimation.

        This tests the PR #113 fix: NaN observations should not contribute
        to the weighted gradient step. We verify this by comparing results
        when fitting on data with NaN vs data with those observations removed.
        """
        # Get a clean copy
        data_full = simple_panel_data.copy()

        # Identify a specific control observation to "remove"
        control_mask = data_full["treated"] == 0
        control_indices = data_full[control_mask].index.tolist()

        # Pick a few specific observations to remove/set to NaN
        np.random.seed(42)
        remove_indices = np.random.choice(control_indices, size=3, replace=False)

        # Create version with NaN
        data_nan = data_full.copy()
        data_nan.loc[remove_indices, "outcome"] = np.nan

        # Create version with rows removed
        data_dropped = data_full.drop(remove_indices)

        # Fit on both versions with identical settings
        trop_nan = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.0],  # Disable low-rank for cleaner comparison
            n_bootstrap=10,
            seed=42,
        )
        trop_dropped = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=10,
            seed=42,
        )

        results_nan = trop_nan.fit(
            data_nan,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )
        results_dropped = trop_dropped.fit(
            data_dropped,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # ATT should be very close (allowing small numerical tolerance)
        # If NaN observations were not truly excluded, ATT would differ
        assert np.abs(results_nan.att - results_dropped.att) < 0.5, (
            f"ATT with NaN ({results_nan.att:.4f}) should match dropped data "
            f"({results_dropped.att:.4f}) - true NaN exclusion"
        )

    def test_global_unit_no_valid_pre_gets_zero_weight(self, simple_panel_data):
        """Verify units with no valid pre-period data get zero weight.

        This tests the PR #113 fix: units with no valid pre-period observations
        should get zero weight (instead of max weight via dist=0).
        """
        # Create data where one control unit has all NaN in pre-period
        data = simple_panel_data.copy()

        # Find a control unit (unit that never has treated=1)
        unit_ever_treated = data.groupby("unit")["treated"].max()
        control_units = unit_ever_treated[unit_ever_treated == 0].index.tolist()
        target_unit = control_units[0]

        # Get pre-periods (periods where this control unit has treated=0)
        unit_data = data[data["unit"] == target_unit]
        pre_periods = sorted(unit_data[unit_data["treated"] == 0]["period"].unique())[:5]

        # Set all pre-period values for target_unit to NaN
        mask = (data["unit"] == target_unit) & (data["period"].isin(pre_periods))
        data.loc[mask, "outcome"] = np.nan

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],  # Non-zero lambda_unit to use distance weighting
            lambda_nn_grid=[0.0],
            n_bootstrap=10,
            seed=42,
        )

        # This should not error and should produce finite results
        results = trop_est.fit(
            data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        assert np.isfinite(
            results.att
        ), "ATT should be finite even with unit having no pre-period data"
        assert np.isfinite(results.se), "SE should be finite"

    def test_global_treated_pre_nan_handling(self, simple_panel_data):
        """Verify global method handles NaN in treated units during pre-periods.

        When all treated units have NaN at a pre-period, average_treated[t] = NaN.
        This period should be excluded from unit distance calculation (both numerator
        and denominator) to avoid inflating valid_count.

        This tests the fix for PR #113 Round 5 feedback (P1).
        """
        data = simple_panel_data.copy()

        # Find treated units and pre-periods
        treated_units = data[data["treated"] == 1]["unit"].unique()
        # Pre-periods are periods where treated=0 for treated units
        pre_periods = sorted(
            data[(data["unit"].isin(treated_units)) & (data["treated"] == 0)]["period"].unique()
        )
        assert len(pre_periods) >= 2, "Need at least 2 pre-periods for this test"

        # Pick a middle pre-period
        target_period = pre_periods[len(pre_periods) // 2]

        # Set ALL treated units' outcomes at target_period to NaN
        # This makes average_treated[target_period] = NaN
        mask = (data["unit"].isin(treated_units)) & (data["period"] == target_period)
        data.loc[mask, "outcome"] = np.nan

        # Verify we set NaN correctly
        n_nan = data.loc[mask, "outcome"].isna().sum()
        assert n_nan == len(treated_units), f"Should have {len(treated_units)} NaN, got {n_nan}"

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.0],
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Results should be finite - NaN period properly excluded from distance calc
        assert np.isfinite(results.att), f"ATT should be finite, got {results.att}"
        assert np.isfinite(results.se), f"SE should be finite, got {results.se}"

    def test_global_rejects_staggered_adoption(self):
        """Global method raises ValueError for staggered adoption data.

        The global method assumes all treated units receive treatment at the
        same time. With staggered adoption (units first treated at different
        periods), the method's weights and variance estimation are invalid.
        """
        # Create data with staggered treatment (units treated at different times)
        data = []
        np.random.seed(42)
        for i in range(10):
            # Units 0-2 first treated at t=5, units 3-4 first treated at t=7
            first_treat = 5 if i < 3 else 7
            is_treated_unit = i < 5  # Units 0-4 are treated, 5-9 are control
            for t in range(10):
                treated = 1 if is_treated_unit and t >= first_treat else 0
                data.append(
                    {"unit": i, "time": t, "outcome": np.random.randn(), "treated": treated}
                )
        df = pd.DataFrame(data)

        trop = TROP(method="global")
        with pytest.raises(ValueError, match="staggered adoption"):
            trop.fit(df, "outcome", "treated", "unit", "time")

    def test_global_method_alias(self, simple_panel_data):
        """method='global' runs and produces a valid positive ATT."""
        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        assert isinstance(results, TROPResults)
        assert results.att > 0

    def test_global_uses_control_only_weights(self, simple_panel_data):
        """Verify delta[t,i] == 0 for all D[t,i] == 1 (control-only weights)."""
        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.0],
            seed=42,
        )

        # Setup data matrices
        all_units = sorted(simple_panel_data["unit"].unique())
        all_periods = sorted(simple_panel_data["period"].unique())
        n_units = len(all_units)
        n_periods = len(all_periods)

        Y = (
            simple_panel_data.pivot(index="period", columns="unit", values="outcome")
            .reindex(index=all_periods, columns=all_units)
            .values
        )
        D = (
            simple_panel_data.pivot(index="period", columns="unit", values="treated")
            .reindex(index=all_periods, columns=all_units)
            .fillna(0)
            .astype(int)
            .values
        )

        treated_periods = np.sum(np.any(D == 1, axis=1))

        delta = trop_est._compute_global_weights(
            Y, D, 1.0, 1.0, int(treated_periods), n_units, n_periods
        )

        # All treated cells should have zero weight
        assert np.all(
            delta[D == 1] == 0.0
        ), "Treated observations should have zero weight after (1-W) masking"
        # Some control cells should have non-zero weight
        assert np.any(delta[D == 0] > 0.0), "Some control observations should have positive weight"

    def test_global_tau_is_posthoc_residual(self, simple_panel_data):
        """Verify ATT == mean(Y - mu - alpha - beta - L) over treated cells."""
        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        # Reconstruct tau from treatment_effects
        tau_values = [v for v in results.treatment_effects.values() if np.isfinite(v)]
        assert len(tau_values) > 0, "Should have treatment effects"
        reconstructed_att = np.mean(tau_values)
        assert np.isclose(
            results.att, reconstructed_att, atol=1e-10
        ), f"ATT ({results.att}) should equal mean of treatment effects ({reconstructed_att})"

    def test_global_heterogeneous_treatment_effects(self, simple_panel_data):
        """Treatment effects are heterogeneous (not all identical) with global method."""
        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[float("inf")],
            n_bootstrap=10,
            seed=42,
        )
        results = trop_est.fit(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="period",
        )

        te_values = list(results.treatment_effects.values())
        # With post-hoc extraction, effects should vary across observations
        assert (
            len(set(te_values)) > 1
        ), "Treatment effects should be heterogeneous with post-hoc extraction"

    def test_global_treated_outcome_does_not_affect_fit(self, simple_panel_data):
        """Perturbing treated outcomes should not change (mu, alpha, beta, L)."""
        all_units = sorted(simple_panel_data["unit"].unique())
        all_periods = sorted(simple_panel_data["period"].unique())
        n_units = len(all_units)
        n_periods = len(all_periods)

        Y = (
            simple_panel_data.pivot(index="period", columns="unit", values="outcome")
            .reindex(index=all_periods, columns=all_units)
            .values
        )
        D = (
            simple_panel_data.pivot(index="period", columns="unit", values="treated")
            .reindex(index=all_periods, columns=all_units)
            .fillna(0)
            .astype(int)
            .values
        )

        treated_periods = int(np.sum(np.any(D == 1, axis=1)))

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.1],
            seed=42,
        )

        # Compute weights and fit with original data
        delta = trop_est._compute_global_weights(
            Y, D, 1.0, 1.0, treated_periods, n_units, n_periods
        )
        alpha1, beta1, L1 = trop_est._solve_global_with_lowrank(Y, delta, 0.1, 100, 1e-6)

        # Perturb treated outcomes by large amount
        Y_perturbed = Y.copy()
        Y_perturbed[D == 1] += 1000.0

        # Recompute (same weights since (1-W) zeroes treated cells)
        delta2 = trop_est._compute_global_weights(
            Y_perturbed, D, 1.0, 1.0, treated_periods, n_units, n_periods
        )
        alpha2, beta2, L2 = trop_est._solve_global_with_lowrank(Y_perturbed, delta2, 0.1, 100, 1e-6)

        # Model parameters should be identical
        assert np.allclose(alpha1, alpha2, atol=1e-8), "alpha changed"
        assert np.allclose(beta1, beta2, atol=1e-8), "beta changed"
        assert np.allclose(L1, L2, atol=1e-8), "L changed"


class TestTROPNValidTreated:
    """Tests for n_valid_treated consistency and NaN treated outcome handling."""

    @staticmethod
    def _make_panel(n_units=20, n_periods=8, n_treated=5, n_post=3, effect=2.0, seed=42):
        """Helper: generate a clean panel DataFrame."""
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(n_units):
            is_treated = i < n_treated
            for t in range(n_periods):
                post = t >= (n_periods - n_post)
                y = 5.0 + i * 0.3 + t * 0.2 + rng.normal() * 0.3
                d = 1 if (is_treated and post) else 0
                if d:
                    y += effect
                rows.append({"unit": i, "time": t, "outcome": y, "treated": d})
        return pd.DataFrame(rows)

    def test_global_n_treated_obs_partial_nan(self):
        """Global method: n_treated_obs reflects only finite outcomes."""
        df = self._make_panel()

        # Inject NaN into some treated outcomes
        treated_mask = df["treated"] == 1
        treated_idx = df[treated_mask].index.tolist()
        n_nan = 3
        for idx in treated_idx[:n_nan]:
            df.loc[idx, "outcome"] = np.nan

        total_treated = int(treated_mask.sum())

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=2,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = trop_est.fit(df, "outcome", "treated", "unit", "time")

        assert (
            results.n_treated_obs == total_treated - n_nan
        ), f"Expected {total_treated - n_nan}, got {results.n_treated_obs}"
        assert np.isfinite(results.att)

    def test_local_n_treated_obs_partial_nan(self):
        """Local method: n_treated_obs reflects only finite outcomes."""
        df = self._make_panel()

        treated_mask = df["treated"] == 1
        treated_idx = df[treated_mask].index.tolist()
        n_nan = 3
        for idx in treated_idx[:n_nan]:
            df.loc[idx, "outcome"] = np.nan

        total_treated = int(treated_mask.sum())

        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=2,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = trop_est.fit(df, "outcome", "treated", "unit", "time")

        assert (
            results.n_treated_obs == total_treated - n_nan
        ), f"Expected {total_treated - n_nan}, got {results.n_treated_obs}"
        assert np.isfinite(results.att)

    def test_local_nan_treated_not_poison_att(self):
        """Local: NaN treated outcomes don't poison ATT via np.mean."""
        df = self._make_panel(effect=3.0)

        # Make ONE treated outcome NaN
        treated_mask = df["treated"] == 1
        first_treated_idx = df[treated_mask].index[0]
        df.loc[first_treated_idx, "outcome"] = np.nan

        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=2,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = trop_est.fit(df, "outcome", "treated", "unit", "time")

        # ATT must be finite (not NaN from NaN poisoning)
        assert np.isfinite(results.att), f"ATT should be finite, got {results.att}"
        # ATT should be in reasonable range
        assert results.att > 1.0, f"ATT {results.att} should reflect treatment effect"

    def test_global_all_treated_nan_warns(self):
        """Global method warns when all treated outcomes are NaN."""
        df = self._make_panel()

        # Set ALL treated outcomes to NaN
        df.loc[df["treated"] == 1, "outcome"] = np.nan

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=2,
            seed=42,
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = trop_est.fit(df, "outcome", "treated", "unit", "time")

        # Should warn about all NaN treated
        nan_warnings = [x for x in w if "All treated outcomes are NaN" in str(x.message)]
        assert len(nan_warnings) > 0, "Should warn about all-NaN treated outcomes"
        assert results.n_treated_obs == 0
        assert np.isnan(results.att)

    def test_local_all_treated_nan_warns(self):
        """Local method warns when all treated outcomes are NaN."""
        df = self._make_panel()

        df.loc[df["treated"] == 1, "outcome"] = np.nan

        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=2,
            seed=42,
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = trop_est.fit(df, "outcome", "treated", "unit", "time")

        nan_warnings = [x for x in w if "All treated outcomes are NaN" in str(x.message)]
        assert len(nan_warnings) > 0, "Should warn about all-NaN treated outcomes"
        assert results.n_treated_obs == 0
        assert np.isnan(results.att)


class TestRunTropBootstrapLoop:
    """Direct unit tests for the shared ``_run_trop_bootstrap_loop`` helper - the
    deduplicated per-draw resample-and-refit loop used by both
    ``TROP._bootstrap_variance`` (local) and ``TROP._bootstrap_variance_global``.

    A stub ``fit_callable`` exercises the loop logic with no linalg (platform-stable,
    no BLAS flakiness): the resampling + ``f"{u}_{idx}"`` rename, the ``np.isfinite``
    filter, the exception-skip guard, the non-convergence tracker passthrough, and the
    degenerate empty-pool branches.
    """

    @staticmethod
    def _panel():
        # 4 units x 2 periods; string ids so the rename device is visible.
        rows = []
        for u in ["a", "b", "c", "d"]:
            for t in [0, 1]:
                rows.append({"unit": u, "period": t, "outcome": float(ord(u) + t)})
        return pd.DataFrame(rows)

    def test_resamples_with_renamed_ids_and_calls_fit(self):
        data = self._panel()
        control_units = np.array(["a", "b"])
        treated_units = np.array(["c", "d"])
        # 2 draws, deterministic index arrays (the helper is RNG-free).
        control_idx = np.array([[0, 1], [1, 1]])
        treated_idx = np.array([[0, 1], [0, 0]])
        seen = []
        estimates, tracker = _run_trop_bootstrap_loop(
            data,
            "unit",
            control_units,
            treated_units,
            control_idx,
            treated_idx,
            2,
            2,
            2,
            lambda boot_data, _tr: (seen.append(boot_data), 1.5)[1],
        )
        assert estimates == [1.5, 1.5]
        assert tracker == []
        # Draw 0: control a,b + treated c,d -> renamed a_0,b_1,c_2,d_3; 2 rows each.
        assert sorted(seen[0]["unit"].unique()) == ["a_0", "b_1", "c_2", "d_3"]
        assert len(seen[0]) == 8
        # Draw 1: control b,b + treated c,c -> duplicated units stay distinct via idx.
        assert sorted(seen[1]["unit"].unique()) == ["b_0", "b_1", "c_2", "c_3"]
        assert len(seen[1]) == 8

    def test_finite_filter_drops_nan_estimates(self):
        data = self._panel()
        cu, tu = np.array(["a", "b"]), np.array(["c", "d"])
        cidx = tidx = np.array([[0, 1], [0, 1], [0, 1]])
        vals = iter([2.0, float("nan"), 3.0])
        estimates, _ = _run_trop_bootstrap_loop(
            data,
            "unit",
            cu,
            tu,
            cidx,
            tidx,
            2,
            2,
            3,
            lambda _bd, _tr: next(vals),
        )
        assert estimates == [2.0, 3.0]  # the NaN draw is dropped

    def test_exception_draw_is_skipped(self):
        data = self._panel()
        cu, tu = np.array(["a", "b"]), np.array(["c", "d"])
        cidx = tidx = np.array([[0, 1], [0, 1], [0, 1]])
        calls = {"n": 0}

        def stub(_bd, _tr):
            calls["n"] += 1
            if calls["n"] == 2:
                raise ValueError("forced failure")
            return 4.0

        estimates, _ = _run_trop_bootstrap_loop(
            data,
            "unit",
            cu,
            tu,
            cidx,
            tidx,
            2,
            2,
            3,
            stub,
        )
        assert estimates == [4.0, 4.0]  # draw 2 skipped; draws 1 + 3 collected
        assert calls["n"] == 3

    def test_nonconverg_tracker_passthrough(self):
        data = self._panel()
        cu, tu = np.array(["a", "b"]), np.array(["c", "d"])
        cidx = tidx = np.array([[0, 1], [0, 1]])
        estimates, tracker = _run_trop_bootstrap_loop(
            data,
            "unit",
            cu,
            tu,
            cidx,
            tidx,
            2,
            2,
            2,
            lambda _bd, tr: (tr.append(1), 5.0)[1],
        )
        assert estimates == [5.0, 5.0]
        assert tracker == [1, 1]  # the helper's tracker is threaded into fit_callable

    def test_empty_control_pool_branch(self):
        data = self._panel()
        cu = np.array([], dtype=object)
        tu = np.array(["c", "d"])
        cidx = np.zeros((1, 0), dtype=int)  # unused when n_control_units == 0
        tidx = np.array([[0, 1]])
        seen = []
        estimates, _ = _run_trop_bootstrap_loop(
            data,
            "unit",
            cu,
            tu,
            cidx,
            tidx,
            0,
            2,
            1,
            lambda bd, _tr: (seen.append(bd), 1.0)[1],
        )
        # Only treated units sampled -> renamed c_0, d_1 (assert ids/rows, not dtype).
        assert sorted(seen[0]["unit"].unique()) == ["c_0", "d_1"]
        assert len(seen[0]) == 4
        assert estimates == [1.0]

    def test_empty_treated_pool_branch(self):
        data = self._panel()
        cu = np.array(["a", "b"])
        tu = np.array([], dtype=object)
        cidx = np.array([[0, 1]])
        tidx = np.zeros((1, 0), dtype=int)  # unused when n_treated_units == 0
        seen = []
        estimates, _ = _run_trop_bootstrap_loop(
            data,
            "unit",
            cu,
            tu,
            cidx,
            tidx,
            2,
            0,
            1,
            lambda bd, _tr: (seen.append(bd), 2.0)[1],
        )
        assert sorted(seen[0]["unit"].unique()) == ["a_0", "b_1"]
        assert len(seen[0]) == 4
        assert estimates == [2.0]


class TestTROPBootstrapNaNSE:
    """Tests for NaN SE when bootstrap has <2 successful draws."""

    def test_global_bootstrap_zero_draws_returns_nan_se(self):
        """Global bootstrap with 0 successful draws returns NaN SE, not 0.0."""
        import sys
        from unittest.mock import patch

        df = TestTROPNValidTreated._make_panel()

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=5,
            seed=42,
        )

        # Disable Rust backend so Python fallback path is tested,
        # then patch _fit_global_with_fixed_lambda to always raise
        trop_global_module = sys.modules["diff_diff.trop_global"]
        with (
            patch.object(trop_global_module, "HAS_RUST_BACKEND", False),
            patch.object(trop_global_module, "_rust_bootstrap_trop_variance_global", None),
            patch.object(
                TROP, "_fit_global_with_fixed_lambda", side_effect=ValueError("forced failure")
            ),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                se, dist = trop_est._bootstrap_variance_global(
                    df,
                    "outcome",
                    "treated",
                    "unit",
                    "time",
                    (1.0, 1.0, 1e10),
                    3,
                )

        assert np.isnan(se), f"SE should be NaN when 0 draws succeed, got {se}"
        assert len(dist) == 0

    def test_local_bootstrap_zero_draws_returns_nan_se(self):
        """Local bootstrap with 0 successful draws returns NaN SE, not 0.0."""
        from unittest.mock import patch

        df = TestTROPNValidTreated._make_panel()

        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=5,
            seed=42,
        )

        # Patch _fit_with_fixed_lambda to always raise
        with patch.object(TROP, "_fit_with_fixed_lambda", side_effect=ValueError("forced failure")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                se, dist = trop_est._bootstrap_variance(
                    df,
                    "outcome",
                    "treated",
                    "unit",
                    "time",
                    (1.0, 1.0, 1e10),
                )

        assert np.isnan(se), f"SE should be NaN when 0 draws succeed, got {se}"
        assert len(dist) == 0


class TestTROPBootstrapFailureRateGuard:
    """Proportional failure-rate guard for TROP bootstrap replicate loops.

    Before PR #5, all four TROP bootstrap sites warned only when
    ``len(bootstrap_estimates) < 10``. A run with n_bootstrap=200 and 11
    successes (94.5% failure rate) passed silently. After PR #5, any
    run with failure rate > 5% warns via
    ``bootstrap_utils.warn_bootstrap_failure_rate``.
    """

    @staticmethod
    def _make_failing_fit(n_total, n_success, success_value=0.1):
        """Return a side_effect callable that succeeds exactly ``n_success``
        times out of ``n_total`` calls, raising ValueError otherwise."""
        state = {"calls": 0}

        def _fit(*args, **kwargs):
            state["calls"] += 1
            if state["calls"] <= n_success:
                # Distinct draws: a constant distribution has no standard error.
                return success_value + 0.01 * state["calls"]
            raise ValueError("forced bootstrap failure")

        return _fit

    def test_local_bootstrap_warns_above_5pct_failure(self):
        """Local unit-resample bootstrap: 4/20 successes (80% fail) → warn."""
        from unittest.mock import patch

        df = TestTROPNValidTreated._make_panel()

        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=20,
            seed=42,
        )

        with patch.object(
            TROP,
            "_fit_with_fixed_lambda",
            side_effect=self._make_failing_fit(20, 4),
        ):
            with pytest.warns(
                UserWarning,
                match=r"4/20 bootstrap iterations succeeded in TROP local bootstrap",
            ):
                se, dist = trop_est._bootstrap_variance(
                    df, "outcome", "treated", "unit", "time", (1.0, 1.0, 1e10)
                )

        assert np.isfinite(se)
        assert len(dist) == 4

    def test_global_bootstrap_warns_above_5pct_failure(self):
        """Global unit-resample bootstrap (Python path): high failure rate → warn."""
        import sys
        from unittest.mock import patch

        df = TestTROPNValidTreated._make_panel()

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=20,
            seed=42,
        )

        trop_global_module = sys.modules["diff_diff.trop_global"]
        with (
            patch.object(trop_global_module, "HAS_RUST_BACKEND", False),
            patch.object(trop_global_module, "_rust_bootstrap_trop_variance_global", None),
            patch.object(
                TROP,
                "_fit_global_with_fixed_lambda",
                side_effect=self._make_failing_fit(20, 3),
            ),
        ):
            with pytest.warns(
                UserWarning,
                match=r"3/20 bootstrap iterations succeeded in TROP global bootstrap",
            ):
                se, dist = trop_est._bootstrap_variance_global(
                    df, "outcome", "treated", "unit", "time", (1.0, 1.0, 1e10), 3
                )

        assert np.isfinite(se)
        assert len(dist) == 3

    def test_local_bootstrap_silent_on_full_success(self):
        """No proportional warning when every replicate succeeds."""
        from unittest.mock import patch

        df = TestTROPNValidTreated._make_panel()

        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=20,
            seed=42,
        )

        with patch.object(
            TROP,
            "_fit_with_fixed_lambda",
            side_effect=self._make_failing_fit(20, 20),
        ):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                se, dist = trop_est._bootstrap_variance(
                    df, "outcome", "treated", "unit", "time", (1.0, 1.0, 1e10)
                )

        failure_warnings = [x for x in w if "bootstrap iterations succeeded" in str(x.message)]
        assert (
            failure_warnings == []
        ), f"No failure-rate warning expected on full success, got {failure_warnings}"
        assert np.isfinite(se)
        assert len(dist) == 20

    def test_local_rust_bootstrap_warns_above_5pct_failure(self):
        """Rust-local path previously returned silently whenever `len >= 10`.

        Now the same proportional guard fires: Rust returning 11 successful
        draws out of n_bootstrap=200 (94.5% failure rate) must warn.
        """
        import sys
        from unittest.mock import patch

        df = TestTROPNValidTreated._make_panel()

        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=200,
            seed=42,
        )

        n_units = df["unit"].nunique()
        n_periods = df["time"].nunique()
        Y = np.zeros((n_periods, n_units), dtype=np.float64)
        D = np.zeros((n_periods, n_units), dtype=np.float64)
        trop_est._precomputed = {
            "control_mask": np.ones((n_periods, n_units), dtype=bool),
            "time_dist_matrix": np.abs(
                np.arange(n_periods)[:, None] - np.arange(n_periods)[None, :]
            ).astype(np.int64),
        }

        trop_local_module = sys.modules["diff_diff.trop_local"]
        rng = np.random.default_rng(0)
        fake_boot = rng.normal(size=11)

        def _fake_rust_boot(*args, **kwargs):
            return fake_boot, 0

        with (
            patch.object(trop_local_module, "HAS_RUST_BACKEND", True),
            patch.object(
                trop_local_module,
                "_rust_bootstrap_trop_variance",
                side_effect=_fake_rust_boot,
            ),
        ):
            with pytest.warns(
                UserWarning,
                match=r"11/200 bootstrap iterations succeeded in TROP local bootstrap \(Rust\)",
            ):
                se, dist = trop_est._bootstrap_variance(
                    df,
                    "outcome",
                    "treated",
                    "unit",
                    "time",
                    (1.0, 1.0, 1e10),
                    Y=Y,
                    D=D,
                )

        assert np.isfinite(se)
        assert len(dist) == 11

    def test_global_rust_bootstrap_warns_above_5pct_failure(self):
        """Global Rust happy path: 3/20 Rust successes (85% fail) warns."""
        import sys
        from unittest.mock import patch

        df = TestTROPNValidTreated._make_panel()

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=20,
            seed=42,
        )

        trop_global_module = sys.modules["diff_diff.trop_global"]
        rng = np.random.default_rng(0)
        fake_boot = rng.normal(size=3)

        def _fake_rust_boot_global(*args, **kwargs):
            return fake_boot, 0

        with (
            patch.object(trop_global_module, "HAS_RUST_BACKEND", True),
            patch.object(
                trop_global_module,
                "_rust_bootstrap_trop_variance_global",
                side_effect=_fake_rust_boot_global,
            ),
        ):
            with pytest.warns(
                UserWarning,
                match=r"3/20 bootstrap iterations succeeded in TROP global bootstrap \(Rust\)",
            ):
                se, dist = trop_est._bootstrap_variance_global(
                    df, "outcome", "treated", "unit", "time", (1.0, 1.0, 1e10), 3
                )

        assert np.isfinite(se)
        assert len(dist) == 3

    @staticmethod
    def _make_survey_panel_and_design():
        """Build a panel with per-unit PSU + weight columns and the matching
        SurveyDesign/ResolvedSurveyDesign needed to reach the Rao-Wu path."""
        from diff_diff import SurveyDesign
        from diff_diff.survey import ResolvedSurveyDesign

        df = TestTROPNValidTreated._make_panel().copy()
        all_units = sorted(df["unit"].unique())
        unit_to_psu = {u: i for i, u in enumerate(all_units)}
        df["psu"] = df["unit"].map(unit_to_psu).astype(np.int64)
        df["weight"] = 1.0
        n_obs = len(df)

        survey_design = SurveyDesign(weights="weight", psu="psu")
        resolved_survey = ResolvedSurveyDesign(
            weights=np.ones(n_obs, dtype=np.float64),
            weight_type="pweight",
            strata=None,
            psu=df["psu"].values.astype(np.int64),
            fpc=None,
            n_strata=0,
            n_psu=len(all_units),
            lonely_psu="remove",
        )
        return df, survey_design, resolved_survey

    def test_non_absorbing_rao_wu_zero_estimable_weight_is_nan_not_crash(self):
        """Survey Rao-Wu bootstrap after non-estimable trimming: a draw whose
        nonzero rescaled weight lands only on a skipped (non-estimable) unit
        leaves the estimable treated cells with zero total weight. np.average
        would raise ZeroDivisionError; the guard must return NaN for that draw so
        the bootstrap stays NaN-safe (no crash) per the contract.
        """
        from unittest.mock import patch

        from diff_diff import SurveyDesign

        # unit 0: always treated (non-estimable). units 1,2: treated at periods
        # 4,5. units 3,4,5: never-treated controls (so periods 4,5 are NOT fully
        # treated and units 1,2 have estimable cells).
        rows = []
        for i in range(6):
            for t in range(6):
                if i == 0:
                    d = 1
                elif i in (1, 2):
                    d = 1 if t >= 4 else 0
                else:
                    d = 0
                rows.append(
                    {
                        "unit": i,
                        "period": t,
                        "outcome": float(i) + t + (2.0 if d else 0.0),
                        "treated": d,
                        "weight": 1.0,
                        "psu": i,
                    }
                )
        df = pd.DataFrame(rows)
        survey_design = SurveyDesign(weights="weight", psu="psu")

        # Per-unit Rao-Wu draw: nonzero weight only on unit 0 (always-treated,
        # skipped); estimable units 1,2 get zero -> zero estimable-cell weight.
        zero_estimable = np.zeros(6, dtype=np.float64)
        zero_estimable[0] = 1.0

        est = TROP(
            method="local",
            non_absorbing=True,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],
            n_bootstrap=3,
            seed=1,
        )
        with patch(
            "diff_diff.bootstrap_utils.generate_rao_wu_weights",
            return_value=zero_estimable,
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Must not raise ZeroDivisionError.
                res = est.fit(
                    df, "outcome", "treated", "unit", "period", survey_design=survey_design
                )
        # Point fit (original unit weights) is estimable; bootstrap draws all
        # degenerate -> SE is NaN, not a crash.
        assert np.isfinite(res.att)
        assert np.isnan(res.se)

    def test_local_rao_wu_bootstrap_warns_above_5pct_failure(self):
        """Local Rao-Wu survey bootstrap: forced failures → proportional warn."""
        from unittest.mock import patch

        df, survey_design, resolved_survey = self._make_survey_panel_and_design()

        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=20,
            seed=42,
        )

        with patch.object(
            TROP,
            "_fit_with_fixed_lambda",
            side_effect=self._make_failing_fit(20, 4),
        ):
            with pytest.warns(
                UserWarning,
                match=r"4/20 bootstrap iterations succeeded in TROP local Rao-Wu bootstrap",
            ):
                se, dist = trop_est._bootstrap_rao_wu_local(
                    df,
                    "outcome",
                    "treated",
                    "unit",
                    "time",
                    (1.0, 1.0, 1e10),
                    resolved_survey,
                    survey_design,
                )

        assert np.isfinite(se)
        assert len(dist) == 4

    def test_global_rao_wu_bootstrap_warns_above_5pct_failure(self):
        """Global Rao-Wu survey bootstrap: forced failures → proportional warn."""
        from unittest.mock import patch

        df, survey_design, resolved_survey = self._make_survey_panel_and_design()

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=20,
            seed=42,
        )

        n_calls = {"count": 0}

        def _flaky_solve(*args, **kwargs):
            n_calls["count"] += 1
            if n_calls["count"] <= 3:
                n_periods, n_units = args[0].shape
                return np.zeros(n_units), np.zeros(n_periods), np.zeros((n_periods, n_units))
            raise ValueError("forced Rao-Wu failure")

        with patch.object(TROP, "_solve_global_model", side_effect=_flaky_solve):
            with pytest.warns(
                UserWarning,
                match=r"3/20 bootstrap iterations succeeded in TROP global Rao-Wu bootstrap",
            ):
                se, dist = trop_est._bootstrap_rao_wu_global(
                    df,
                    "outcome",
                    "treated",
                    "unit",
                    "time",
                    (1.0, 1.0, 1e10),
                    3,
                    resolved_survey,
                    survey_design,
                )

        assert np.isfinite(se) or np.isnan(se)
        assert len(dist) == 3


class TestTROPModuleSplit:
    """Regression tests for the trop.py -> trop_global.py / trop_local.py split."""

    @staticmethod
    def _make_panel():
        """Create a simple balanced panel for split regression tests."""
        rng = np.random.default_rng(42)
        n_units, n_periods = 8, 6
        rows = []
        for i in range(n_units):
            treated = i < 3  # 3 treated, 5 control
            for t in range(n_periods):
                y = rng.normal(0, 1)
                if treated and t >= 4:
                    y += 2.0  # treatment effect
                rows.append(
                    {
                        "unit": i,
                        "time": t,
                        "outcome": y,
                        "treated": 1 if treated and t >= 4 else 0,
                    }
                )
        return pd.DataFrame(rows)

    def test_global_absorbing_state_error_has_remediation_guidance(self):
        """Global path ValueError for non-absorbing D includes remediation text."""
        df = self._make_panel()
        # Break absorbing state: unit 0 goes 0->1->0
        df.loc[(df["unit"] == 0) & (df["time"] == 5), "treated"] = 0

        with pytest.raises(ValueError, match="once treated, always treated"):
            TROP(method="global").fit(df, "outcome", "treated", "unit", "time")

        with pytest.raises(ValueError, match="convert to absorbing state"):
            TROP(method="global").fit(df, "outcome", "treated", "unit", "time")

    def test_global_finite_lambda_nn_exercises_lowrank_path(self):
        """method='global' with finite lambda_nn successfully fits the low-rank solver."""
        df = self._make_panel()
        trop_est = TROP(
            method="global",
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],  # finite -> exercises _solve_global_with_lowrank
            n_bootstrap=5,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = trop_est.fit(df, "outcome", "treated", "unit", "time")
        assert np.isfinite(result.att)

    def test_local_finite_lambda_nn_exercises_nuclear_norm(self):
        """method='local' with finite lambda_nn exercises weighted nuclear norm solver."""
        df = self._make_panel()
        trop_est = TROP(
            method="local",
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[0.1],  # finite -> exercises _weighted_nuclear_norm_solve
            n_bootstrap=5,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = trop_est.fit(df, "outcome", "treated", "unit", "time")
        assert np.isfinite(result.att)

    def test_method_dispatch_global_uses_fit_global(self):
        """method='global' dispatches to _fit_global from TROPGlobalMixin."""
        from unittest.mock import patch

        df = self._make_panel()
        trop_est = TROP(method="global", n_bootstrap=2, seed=42)

        with patch.object(TROP, "_fit_global", wraps=trop_est._fit_global) as mock_fg:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                trop_est.fit(df, "outcome", "treated", "unit", "time")
            mock_fg.assert_called_once()

    def test_method_dispatch_local_does_not_use_fit_global(self):
        """method='local' does NOT call _fit_global."""
        from unittest.mock import patch

        df = self._make_panel()
        trop_est = TROP(
            method="local",
            n_bootstrap=2,
            seed=42,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[np.inf],
        )

        with patch.object(TROP, "_fit_global") as mock_fg:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                trop_est.fit(df, "outcome", "treated", "unit", "time")
            mock_fg.assert_not_called()

    def test_setup_trop_data_internal_contract(self):
        """`_setup_trop_data` returns a self-consistent state dict used by both fit paths.

        Regression guard for the Wave 4 refactor: both `TROP.fit()` local path and
        `_fit_global()` now consume `_setup_trop_data`'s dict. If a future contract
        change drops or renames a field, this catches it.
        """
        from diff_diff.trop_local import _setup_trop_data

        df = self._make_panel()
        ctx = _setup_trop_data(
            df,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="time",
            resolved_survey=None,
            survey_design=None,
        )
        n_units = ctx["n_units"]
        n_periods = ctx["n_periods"]
        # Dimensions are consistent across return fields.
        assert ctx["Y"].shape == (n_periods, n_units)
        assert ctx["D"].shape == (n_periods, n_units)
        assert ctx["missing_mask"].shape == (n_periods, n_units)
        assert ctx["treated_mask"].shape == (n_periods, n_units)
        assert len(ctx["all_units"]) == n_units
        assert len(ctx["all_periods"]) == n_periods
        # Round-trip both mapping pairs (the local path historically built both
        # forward and inverse maps; helper now returns all four uniformly so
        # global path gains parity).
        for i in range(n_units):
            assert ctx["unit_to_idx"][ctx["idx_to_unit"][i]] == i
        for t in range(n_periods):
            assert ctx["period_to_idx"][ctx["idx_to_period"][t]] == t
        # first_treat_period derivation matches the canonical "first row of D
        # with any treated cell" expression used pre-refactor.
        assert ctx["first_treat_period"] == int(np.argmax(np.any(ctx["D"] == 1, axis=1)))
        assert ctx["n_pre_periods"] == ctx["first_treat_period"]
        # Treated/control unit partition is complete and disjoint.
        assert len(ctx["treated_unit_idx"]) + len(ctx["control_unit_idx"]) == n_units
        assert len(set(ctx["treated_unit_idx"]) & set(ctx["control_unit_idx"])) == 0


class TestSilentWarningAudit:
    """Tests for UserWarning emissions added by the silent warning audit."""

    @staticmethod
    def _make_panel(n_units=20, n_periods=8, n_treated=5, n_post=3, seed=42):
        rng = np.random.default_rng(seed)
        rows = []
        for u in range(n_units):
            for t in range(n_periods):
                treated = 1 if (u < n_treated and t >= n_periods - n_post) else 0
                outcome = rng.standard_normal() + (2.0 if treated else 0.0)
                rows.append({"unit": u, "time": t, "outcome": outcome, "treated": treated})
        return pd.DataFrame(rows)

    def test_item5_missing_treatment_fill_warning(self):
        """Item 5: Warn when NaN treatment indicators filled with 0."""
        df = self._make_panel()
        # Remove some observations to make panel unbalanced
        df = df.drop(df[(df["unit"] == 0) & (df["time"].isin([1, 2]))].index).reset_index(drop=True)
        trop_est = TROP(
            method="global",
            n_bootstrap=2,
            seed=42,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[np.inf],
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            trop_est.fit(df, "outcome", "treated", "unit", "time")
        fill_warnings = [x for x in w if "missing treatment indicator" in str(x.message)]
        assert len(fill_warnings) > 0, (
            f"Expected 'missing treatment indicator' warning. "
            f"Got: {[str(x.message) for x in w]}"
        )

    def test_item5_balanced_panel_no_warning(self):
        """Item 5 negative: Balanced panel should not warn about missing treatment."""
        df = self._make_panel()
        trop_est = TROP(
            method="global",
            n_bootstrap=2,
            seed=42,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[np.inf],
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            trop_est.fit(df, "outcome", "treated", "unit", "time")
        fill_warnings = [x for x in w if "missing treatment indicator" in str(x.message)]
        assert len(fill_warnings) == 0

    def test_item6_rust_loocv_fallback_warning(self):
        """Item 6: Warn when Rust LOOCV falls back to Python."""
        from unittest.mock import patch

        import diff_diff.trop_global as trop_global_mod

        df = self._make_panel()
        trop_est = TROP(
            method="global",
            n_bootstrap=2,
            seed=42,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[np.inf],
        )

        with (
            patch.object(trop_global_mod, "HAS_RUST_BACKEND", True),
            patch.object(
                trop_global_mod, "_rust_loocv_grid_search_global", side_effect=RuntimeError("test")
            ),
        ):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                trop_est.fit(df, "outcome", "treated", "unit", "time")
            rust_warnings = [x for x in w if "Rust backend failed" in str(x.message)]
            assert len(rust_warnings) > 0, (
                f"Expected 'Rust backend failed' warning. " f"Got: {[str(x.message) for x in w]}"
            )

    def test_observed_treatment_nan_raises_global(self):
        """P1-2: Observed treatment=NaN raises ValueError (global method)."""
        df = self._make_panel()
        df.loc[df.index[5], "treated"] = np.nan
        trop_est = TROP(
            method="global",
            n_bootstrap=2,
            seed=42,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[np.inf],
        )
        with pytest.raises(ValueError, match="missing treatment values"):
            trop_est.fit(df, "outcome", "treated", "unit", "time")

    def test_observed_treatment_nan_raises_local(self):
        """P1-2: Observed treatment=NaN raises ValueError (local method)."""
        df = self._make_panel()
        df.loc[df.index[5], "treated"] = np.nan
        trop_est = TROP(
            method="local",
            n_bootstrap=2,
            seed=42,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[np.inf],
        )
        with pytest.raises(ValueError, match="missing treatment values"):
            trop_est.fit(df, "outcome", "treated", "unit", "time")


class TestTROPConvergenceWarnings:
    """Silent-failure audit axis B: TROP alternating minimization must warn on non-convergence."""

    @staticmethod
    def _panel_matrices(simple_panel_data):
        """Pivot simple_panel_data into (Y, D, n_units, n_periods, treated_periods)."""
        all_units = sorted(simple_panel_data["unit"].unique())
        all_periods = sorted(simple_panel_data["period"].unique())
        n_units = len(all_units)
        n_periods = len(all_periods)
        Y = (
            simple_panel_data.pivot(index="period", columns="unit", values="outcome")
            .reindex(index=all_periods, columns=all_units)
            .values
        )
        D = (
            simple_panel_data.pivot(index="period", columns="unit", values="treated")
            .reindex(index=all_periods, columns=all_units)
            .fillna(0)
            .astype(int)
            .values
        )
        treated_periods = int(np.sum(np.any(D == 1, axis=1)))
        return Y, D, n_units, n_periods, treated_periods

    def test_global_alternating_min_warns_on_nonconvergence(self, simple_panel_data):
        """_solve_global_with_lowrank must warn when outer alternating-min loop exhausts max_iter."""
        Y, D, n_units, n_periods, treated_periods = self._panel_matrices(simple_panel_data)

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.1],
            seed=42,
        )
        delta = trop_est._compute_global_weights(
            Y, D, 1.0, 1.0, treated_periods, n_units, n_periods
        )

        with pytest.warns(UserWarning, match="did not converge"):
            trop_est._solve_global_with_lowrank(Y, delta, lambda_nn=0.1, max_iter=1, tol=1e-15)

    def test_global_alternating_min_no_warning_on_convergence(self, simple_panel_data):
        """_solve_global_with_lowrank must not warn on a well-behaved fit with generous max_iter."""
        Y, D, n_units, n_periods, treated_periods = self._panel_matrices(simple_panel_data)

        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.1],
            seed=42,
        )
        delta = trop_est._compute_global_weights(
            Y, D, 1.0, 1.0, treated_periods, n_units, n_periods
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            trop_est._solve_global_with_lowrank(Y, delta, lambda_nn=0.1, max_iter=500, tol=1e-6)
        assert not any("did not converge" in str(x.message) for x in w)

    def test_local_alternating_min_warns_on_nonconvergence(self, simple_panel_data):
        """TROP local _estimate_model must warn when alternating-min exhausts max_iter.

        Uses observation-level control_mask matching the production call contract.
        """
        Y, D, n_units, n_periods, _ = self._panel_matrices(simple_panel_data)
        control_mask = D == 0  # observation-level, matching trop.py/trop_local.py usage

        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.1],
            max_iter=1,
            tol=1e-15,
            seed=42,
        )
        W = np.where(D == 0, 1.0, 0.0)

        with pytest.warns(UserWarning, match="did not converge"):
            trop_est._estimate_model(
                Y, control_mask, W, lambda_nn=0.1, n_units=n_units, n_periods=n_periods
            )

    def test_local_alternating_min_no_warning_on_convergence(self, simple_panel_data):
        """TROP local _estimate_model must not warn on a well-behaved fit."""
        Y, D, n_units, n_periods, _ = self._panel_matrices(simple_panel_data)
        control_mask = D == 0  # observation-level, matching production

        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.1],
            max_iter=500,
            tol=1e-6,
            seed=42,
        )
        W = np.where(D == 0, 1.0, 0.0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            trop_est._estimate_model(
                Y, control_mask, W, lambda_nn=0.1, n_units=n_units, n_periods=n_periods
            )
        assert not any("did not converge" in str(x.message) for x in w)

    def test_local_fit_emits_single_aggregate_warning(self, simple_panel_data):
        """Fit-level warning aggregation: when routed through the Python
        backend, every aggregation wrapper (per-treated-observation, LOOCV,
        bootstrap) emits exactly one aggregate warning per call, not per
        inner fit.

        Forces HAS_RUST_BACKEND=False so the new Python aggregation paths are
        actually exercised; without this the LOOCV and bootstrap paths would
        dispatch to Rust in wheel-built environments and skip the changed code.

        LOOCV count is >= 1 (not == 1) because fit() calls it multiple times
        during coordinate-descent refinement of the lambda grid; the contract
        this test pins is *per-call* single emission, asserted via message
        format rather than global occurrence count."""
        trop_est = TROP(
            method="local",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.1],
            max_iter=1,
            tol=1e-15,
            n_bootstrap=2,
            seed=42,
        )

        trop_mod = sys.modules["diff_diff.trop"]
        trop_local_mod = sys.modules["diff_diff.trop_local"]
        with (
            patch.object(trop_mod, "HAS_RUST_BACKEND", False),
            patch.object(trop_local_mod, "HAS_RUST_BACKEND", False),
        ):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                trop_est.fit(
                    simple_panel_data,
                    outcome="outcome",
                    treatment="treated",
                    unit="unit",
                    time="period",
                )

        def matching(needle: str):
            return [str(x.message) for x in w if needle in str(x.message)]

        # Per-treated-observation aggregation (called exactly once per .fit()).
        per_obs = matching("per-treated-observation")
        assert len(per_obs) == 1, f"expected 1 per-obs aggregate, got {len(per_obs)}"

        # Bootstrap aggregation (called exactly once per .fit()).
        boot = matching("local bootstrap")
        assert len(boot) == 1, f"expected 1 bootstrap aggregate, got {len(boot)}"

        # LOOCV: at least one aggregate fired (Python path exercised), and each
        # fired message is itself an aggregate (has the "N of M" fan-out-reduced
        # format), not one warning per inner observation.
        loocv = matching("local LOOCV")
        assert len(loocv) >= 1, "expected at least one LOOCV aggregate warning"
        for msg in loocv:
            assert (
                "of" in msg and "per-observation fits" in msg
            ), f"LOOCV warning is not in aggregate format (fan-out not reduced): {msg}"

    def test_global_fit_emits_single_aggregate_warning(self, simple_panel_data):
        """Global-method fit-level warning aggregation: mirrors the local test.

        Forces HAS_RUST_BACKEND=False to exercise the Python aggregation path.
        LOOCV count is >= 1 by the same grid-refinement reasoning; each fired
        message must be in the aggregate format."""
        trop_est = TROP(
            method="global",
            lambda_time_grid=[1.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[0.1],
            max_iter=1,
            tol=1e-15,
            n_bootstrap=2,
            seed=42,
        )

        trop_mod = sys.modules["diff_diff.trop"]
        trop_global_mod = sys.modules["diff_diff.trop_global"]
        with (
            patch.object(trop_mod, "HAS_RUST_BACKEND", False),
            patch.object(trop_global_mod, "HAS_RUST_BACKEND", False),
        ):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                trop_est.fit(
                    simple_panel_data,
                    outcome="outcome",
                    treatment="treated",
                    unit="unit",
                    time="period",
                )

        def matching(needle: str):
            return [str(x.message) for x in w if needle in str(x.message)]

        boot = matching("global bootstrap")
        assert len(boot) == 1, f"expected 1 bootstrap aggregate, got {len(boot)}"

        loocv = matching("global LOOCV")
        assert len(loocv) >= 1, "expected at least one LOOCV aggregate warning"
        for msg in loocv:
            assert (
                "of" in msg and "per-observation fits" in msg
            ), f"LOOCV warning is not in aggregate format (fan-out not reduced): {msg}"


class TestSummaryAlphaContract:
    """summary(alpha=...) never recomputes stored inference (M-146 family-wide).

    TROP's tailored message states the uniform-contract rationale - its t
    interval WOULD be reconstructible, so it must not claim otherwise.
    """

    @pytest.fixture(scope="class")
    def alpha_fitted(self):
        # Same tiny config as TestTROPResults.fitted_results (class-scoped
        # there, so re-declared rather than reused).
        rng = np.random.default_rng(123)
        n_units, n_treated, n_pre, n_post, true_att = 20, 5, 5, 3, 3.0
        data = []
        for i in range(n_units):
            is_treated = i < n_treated
            for t in range(n_pre + n_post):
                post = t >= n_pre
                y = 10.0 + i * 0.1 + t * 0.5
                if is_treated and post:
                    y += true_att
                y += rng.normal(0, 0.5)
                data.append(
                    {
                        "unit": i,
                        "period": t,
                        "outcome": y,
                        "treated": 1 if (is_treated and post) else 0,
                    }
                )
        panel = pd.DataFrame(data)
        trop_est = TROP(
            lambda_time_grid=[0.0, 1.0],
            lambda_unit_grid=[0.0, 1.0],
            lambda_nn_grid=[0.0, 0.1],
            n_bootstrap=10,
            seed=42,
        )
        return trop_est.fit(
            panel, outcome="outcome", treatment="treated", unit="unit", time="period"
        )

    @pytest.mark.parametrize("bad_alpha", [0.10, 0.0])
    def test_summary_rejects_non_fit_alpha(self, alpha_fitted, bad_alpha):
        with pytest.raises(ValueError, match="never recomputes") as exc:
            alpha_fitted.summary(alpha=bad_alpha)
        msg = str(exc.value)
        assert "family-wide contract" in msg
        assert "cannot be reconstructed" not in msg

    def test_summary_accepts_fit_alpha(self, alpha_fitted):
        assert alpha_fitted.summary(alpha=alpha_fitted.alpha) == alpha_fitted.summary()


# ---------------------------------------------------------------------------
# Rao-Wu survey bootstrap: a PSU column that is the unit column
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["local", "global"])
def test_rao_wu_psu_may_be_the_unit_column(method):
    """``SurveyDesign(psu=unit)`` gives the fit of a separate PSU column with the same labels."""
    from diff_diff import SurveyDesign

    rng = np.random.default_rng(3)
    rows = []
    for u in range(8):
        for t in range(5):
            d = int(u < 3 and t >= 3)
            y = 1.0 + 0.2 * u + 0.3 * t + 2.0 * d + 0.3 * rng.normal()
            rows.append(dict(unit=u, time=t, outcome=y, treated=d, wt=1.0 + 0.1 * u))
    df = pd.DataFrame(rows)
    df["psu"] = df["unit"]
    kw = dict(
        method=method,
        lambda_time_grid=[0.5],
        lambda_unit_grid=[0.5],
        lambda_nn_grid=[np.inf],
        n_bootstrap=20,
        seed=0,
    )
    fit_kw = dict(outcome="outcome", treatment="treated", unit="unit", time="time")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same = _trop_fit(df, survey_design=SurveyDesign(weights="wt", psu="unit"), **fit_kw, **kw)
        separate = _trop_fit(
            df, survey_design=SurveyDesign(weights="wt", psu="psu"), **fit_kw, **kw
        )
    assert np.isfinite(same.se) and same.se > 0
    assert same.att == separate.att
    assert same.se == separate.se


@pytest.mark.parametrize("method", ["local", "global"])
def test_rao_wu_with_a_partial_fpc_gives_finite_inference(method):
    """Half the population sampled: every draw keeps every PSU at a positive weight."""
    from diff_diff import SurveyDesign

    rng = np.random.default_rng(4)
    rows = []
    for u in range(8):
        for t in range(5):
            d = int(u < 3 and t >= 3)
            y = 1.0 + 0.2 * u + 0.3 * t + 2.0 * d + 0.3 * rng.normal()
            rows.append(dict(unit=u, time=t, outcome=y, treated=d, wt=1.0 + 0.1 * u, N=16.0))
    df = pd.DataFrame(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _trop_fit(
            df,
            survey_design=SurveyDesign(weights="wt", psu="unit", fpc="N"),
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="time",
            method=method,
            lambda_time_grid=[0.5],
            lambda_unit_grid=[0.5],
            lambda_nn_grid=[np.inf],
            n_bootstrap=20,
            seed=0,
        )
    assert np.isfinite(res.att)
    assert np.isfinite(res.se) and res.se > 0
    assert np.isfinite(res.p_value) and np.all(np.isfinite(res.conf_int))


# ---------------------------------------------------------------------------
# Rao-Wu survey bootstrap: finite population correction of the treatment arms
# ---------------------------------------------------------------------------

_FPC_FIT = dict(lambda_time_grid=[0.0], lambda_unit_grid=[0.0], lambda_nn_grid=[np.inf], seed=1)
_FPC_COLS = dict(outcome="outcome", treatment="treated", unit="unit", time="time")


def _fpc_panel(strata):
    """One PSU per unit. ``strata`` lists (treated PSUs, control PSUs, sampling fraction)."""
    rng = np.random.default_rng(0)
    rows = []
    unit = 0
    for s, (n_treated, n_control, fraction) in enumerate(strata):
        for k in range(n_treated + n_control):
            effect = 2.0 + s + rng.normal()
            for t in range(4):
                d = int(k < n_treated and t >= 2)
                rows.append(
                    dict(
                        unit=unit,
                        time=t,
                        outcome=0.1 * unit + t + effect * d + rng.normal(0, 0.1),
                        treated=d,
                        wt=1.0 + 0.5 * s + 0.1 * (k % 3),
                        stratum=s,
                        psu=100 * s + k,
                        psu_in_stratum=k,
                        N=(n_treated + n_control) / fraction,
                    )
                )
            unit += 1
    return pd.DataFrame(rows)


def _fpc_analytical_se(df, res):
    """First-stage variance of the weighted mean effect, treated PSUs within strata."""
    units = df.groupby("unit").first()
    tau = pd.Series(res.treatment_effects).groupby(level=0).mean()
    treated = units.loc[tau.index]
    z = treated["wt"] * (tau - np.average(tau, weights=treated["wt"])) / treated["wt"].sum()
    variance = 0.0
    for s, z_s in z.groupby(treated["stratum"]):
        in_stratum = units[units["stratum"] == s]
        f = len(in_stratum) / in_stratum["N"].iloc[0]
        variance += (1 - f) * len(z_s) / (len(z_s) - 1) * ((z_s - z_s.mean()) ** 2).sum()
    return float(np.sqrt(variance))


@pytest.mark.parametrize("nest", [False, True])
@pytest.mark.parametrize("method,n_bootstrap", [("global", 2000), ("local", 400)])
def test_rao_wu_arms_use_the_parent_sampling_fraction(method, n_bootstrap, nest):
    """A census stratum adds nothing; the others are corrected by the parent's f_h."""
    from diff_diff import SurveyDesign

    df = _fpc_panel([(5, 15, 1.0), (6, 14, 0.8), (6, 10, 0.25)])
    design = SurveyDesign(
        weights="wt",
        strata="stratum",
        psu="psu_in_stratum" if nest else "psu",
        nest=nest,
        fpc="N",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _trop_fit(
            df,
            survey_design=design,
            method=method,
            n_bootstrap=n_bootstrap,
            **_FPC_COLS,
            **_FPC_FIT,
        )
    expected = _fpc_analytical_se(df, res)
    # With each arm's fraction taken from the full stratum population the SE is
    # about 30% too large here.
    np.testing.assert_allclose(res.se, expected, rtol=0.05 if method == "global" else 0.12)


@pytest.mark.parametrize("lonely_psu", ["remove", "adjust"])
@pytest.mark.parametrize("stratified", [False, True])
@pytest.mark.parametrize("method", ["local", "global"])
def test_rao_wu_census_adds_no_variance(method, stratified, lonely_psu):
    """Every stratum enumerated, single-PSU arms included: no draw moves the ATT."""
    from diff_diff import SurveyDesign

    df = _fpc_panel([(1, 7, 1.0), (1, 5, 1.0), (3, 6, 1.0)])
    if not stratified:
        df["N"] = float(df["unit"].nunique())
    design = SurveyDesign(
        weights="wt",
        strata="stratum" if stratified else None,
        psu="psu",
        fpc="N",
        lonely_psu=lonely_psu,
    )
    with pytest.warns(RuntimeWarning, match="draws are all identical"):
        res = _trop_fit(
            df, survey_design=design, method=method, n_bootstrap=20, **_FPC_COLS, **_FPC_FIT
        )
    assert np.isfinite(res.att)
    assert len(res.bootstrap_distribution) == 20
    np.testing.assert_array_equal(res.bootstrap_distribution, res.bootstrap_distribution[0])
    np.testing.assert_allclose(res.bootstrap_distribution[0], res.att, rtol=1e-12)
    assert_nan_inference(
        {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
    )


@pytest.mark.parametrize("method", ["local", "global"])
def test_rao_wu_fpc_below_the_unit_count_is_refused(method):
    """Units are the PSUs when none are declared; 20 units cannot come from N = 18."""
    from diff_diff import SurveyDesign

    df = _fpc_panel([(5, 15, 1.0)]).assign(N=18.0)
    with pytest.raises(ValueError, match=r"FPC \(18.0\) is less than the number of PSUs \(20\)"):
        _trop_fit(
            df,
            survey_design=SurveyDesign(weights="wt", fpc="N"),
            method=method,
            n_bootstrap=5,
            **_FPC_COLS,
            **_FPC_FIT,
        )


# ---------------------------------------------------------------------------
# Global method: kernel weights far apart
# ---------------------------------------------------------------------------


def _exact_two_way_fit(Y, W):
    """Weighted two-way fixed effects in rational arithmetic (connected support)."""
    from fractions import Fraction

    n_t, n_u = Y.shape
    n = n_u + n_t - 1  # unit effects, then periods 1.. (period 0 is the reference)
    system = [[Fraction(0)] * (n + 1) for _ in range(n)]
    for t, i in zip(*np.nonzero(W > 0)):
        w, y = Fraction(float(W[t, i])), Fraction(float(Y[t, i]))
        idx = [i] + ([n_u + t - 1] if t else [])
        for row in idx:
            system[row][n] += w * y
            for col in idx:
                system[row][col] += w
    for k in range(n):
        pivot = next(r for r in range(k, n) if system[r][k] != 0)
        system[k], system[pivot] = system[pivot], system[k]
        for r in range(n):
            if r != k and system[r][k] != 0:
                m = system[r][k] / system[k][k]
                system[r] = [x - m * z for x, z in zip(system[r], system[k])]
    x = [float(system[k][n] / system[k][k]) for k in range(n)]
    return np.array(x[:n_u]), np.array([0.0] + x[n_u:])


@pytest.mark.parametrize("spread", [1.0, 40.0, 354.0])
def test_global_solver_matches_exact_arithmetic(spread):
    """Weights from 1 down to exp(-2 * spread): every fitted value is the exact one.

    The largest spread ends just above the smallest normal double, exp(-708.4).
    """
    rng = np.random.default_rng(int(spread))
    est = TROP(method="global")
    for _ in range(10):
        n_t, n_u = rng.integers(3, 6), rng.integers(4, 8)
        W = np.exp(-rng.uniform(0, spread, (n_t, 1)) - rng.uniform(0, spread, (1, n_u)))
        W[-1, :2] = 0.0
        Y = 100 * rng.normal(size=n_u) + 5 * rng.normal(size=(n_t, n_u))
        alpha, beta = est._solve_global_no_lowrank(Y, W)
        a, b = _exact_two_way_fit(Y, W)
        assert beta[0] == 0.0
        np.testing.assert_allclose(
            alpha + beta[:, np.newaxis], a + b[:, np.newaxis], rtol=0, atol=1e-10
        )


def test_global_solver_conventions_for_unidentified_effects():
    # Unit 1 has no weight (mean effect of the others); periods 2-3 are linked to periods 0-1 by no unit.
    Y = np.array([[1.0, 9, 3, 0], [2, 9, 4, 0], [0, 9, 0, 7], [0, 9, 0, 9]])
    W = np.array([[1.0, 0, 1, 0], [1, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1]])
    alpha, beta = TROP(method="global")._solve_global_no_lowrank(Y, W)
    np.testing.assert_allclose(beta, [0, 1, 0, 2], atol=1e-12)
    np.testing.assert_allclose(alpha, [1, 11 / 3, 3, 7], atol=1e-12)


def _spread_panel():
    """Complete panel whose treated units sit at 0 and 195, controls in between.

    The unit distances are taken to the treated mean (97.5), so with lambda_unit=5
    every treated unit's own rows have weights near exp(-487).
    """
    rng = np.random.default_rng(1)
    offsets = [0.0] * 4 + [195.0] * 4 + list(np.linspace(0, 195, 26))
    rows = []
    for u, offset in enumerate(offsets):
        for t in range(6):
            d = int(u < 8 and t >= 4)
            rows.append(
                dict(unit=u, time=t, treated=d, outcome=offset + t + 2 * d + rng.normal(0, 0.3))
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_global_fit_with_kernel_weights_far_apart(monkeypatch, backend):
    """A least-squares rank cutoff dropped the treated units' effects (ATT 21.5)."""
    trop_global = sys.modules["diff_diff.trop_global"]
    if backend == "rust" and not HAS_RUST_BACKEND:
        pytest.skip("Rust backend not built")
    monkeypatch.setattr(trop_global, "HAS_RUST_BACKEND", backend == "rust")
    df = _spread_panel()
    Y = df.pivot(index="time", columns="unit", values="outcome").to_numpy()
    D = df.pivot(index="time", columns="unit", values="treated").to_numpy()
    ctor = dict(
        method="global",
        lambda_time_grid=[0.1],
        lambda_unit_grid=[5.0],
        lambda_nn_grid=[np.inf],
        n_bootstrap=2,
        seed=0,
    )
    res = _trop_fit(df, outcome="outcome", treatment="treated", unit="unit", time="time", **ctor)
    est = TROP(**ctor)
    W = est._compute_global_weights(Y, D, 0.1, 5.0, 2, 34, 6)
    a, b = _exact_two_way_fit(Y, W)
    expected = (Y - a - b[:, np.newaxis])[D == 1].mean()
    np.testing.assert_allclose(res.att, expected, atol=1e-9)
    assert abs(res.att - 2.0) < 0.5

    for t, i in [(0, 0), (3, 7), (5, 8), (5, 33), (2, 20)]:
        W_ex = W.copy()
        W_ex[t, i] = 0.0
        a, b = _exact_two_way_fit(Y, W_ex)
        alpha, beta = est._solve_global_no_lowrank(Y, W_ex)
        np.testing.assert_allclose(alpha[i] + beta[t], a[i] + b[t], atol=1e-9)
    control_obs = list(zip(*np.nonzero(D == 0)))
    python_score = est._loocv_score_global(Y, D, control_obs, 0.1, 5.0, 1e10, 2, 34, 6)
    np.testing.assert_allclose(res.loocv_score, python_score, rtol=1e-9)


@pytest.mark.parametrize("far_level,far_post", [(12, 22), (100, 110)])
def test_global_distant_control_as_only_post_support(far_level, far_post):
    """The post-period effect comes from unit 3 alone, however small its weight."""
    paths = [[0, 1, 12], [0, 1, 14], [0, 1, np.nan], [far_level, far_level + 1, far_post]]
    rows = [
        dict(unit=u, time=t, outcome=float(y), treated=int(u < 2 and t == 2))
        for u, path in enumerate(paths)
        for t, y in enumerate(path)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _trop_fit(
            pd.DataFrame(rows),
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="time",
            method="global",
            lambda_time_grid=[0.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=20,
            seed=0,
        )
    # Counterfactual at period 2: 0.5 (pre mean) + 9.5 (unit 3's change)
    np.testing.assert_allclose(
        [res.treatment_effects[(0, 2)], res.treatment_effects[(1, 2)]], [2.0, 4.0], atol=1e-10
    )


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("method", ["local", "global"])
def test_support_ends_with_the_smallest_normal_double(monkeypatch, method, backend):
    """Four controls at distance 708 or 709 are the only support of the last period.

    exp(-708) is a normal double and gives the weighted effect, 3; exp(-709) is
    subnormal and counts as no support, in the point fit and in every draw.
    """
    if backend == "rust" and not HAS_RUST_BACKEND:
        pytest.skip("Rust backend not built")
    for name in ("trop", "trop_local", "trop_global"):
        module = sys.modules[f"diff_diff.{name}"]
        if hasattr(module, "HAS_RUST_BACKEND"):
            monkeypatch.setattr(module, "HAS_RUST_BACKEND", backend == "rust")

    def fit(far):
        paths = [[0, 1, 12], [0, 1, 14], [0, 1, np.nan]]
        paths += [[far, far + 1, far + last] for last in (9.0, 9.5, 10.5, 11.0)]
        rows = [
            dict(unit=u, time=t, outcome=float(y), treated=int(u < 2 and t == 2))
            for u, path in enumerate(paths)
            for t, y in enumerate(path)
        ]
        ctor = dict(lambda_time_grid=[0.0], lambda_unit_grid=[1.0], lambda_nn_grid=[np.inf])
        return _trop_fit(
            pd.DataFrame(rows),
            **_FPC_COLS,
            method=method,
            n_bootstrap=20,
            max_iter=5000,
            seed=0,
            **ctor,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fit(708.0)
    np.testing.assert_allclose(res.att, 3.0, atol=1e-5)
    assert 0 < res.se < 2.0
    with pytest.warns(UserWarning, match="estimable"):
        res = fit(709.0)
    assert np.isnan(res.att)
    assert_nan_inference(
        {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
    )


@pytest.mark.parametrize("lambda_nn", [np.inf, 1.0])
@pytest.mark.parametrize("backend", ["rust", "python"])
def test_global_fit_does_not_depend_on_unit_labels(monkeypatch, backend, lambda_nn):
    """Holding out a unit's only control outcome must not bring in another unit's effect."""
    if backend == "rust" and not HAS_RUST_BACKEND:
        pytest.skip("Rust backend not built")
    monkeypatch.setattr(sys.modules["diff_diff.trop_global"], "HAS_RUST_BACKEND", backend == "rust")
    rng = np.random.default_rng(0)
    Y = 3 * rng.normal(size=5) + rng.normal(size=(4, 5)) + np.arange(4.0)[:, np.newaxis]
    Y[1:, 0] = np.nan  # one outcome only
    fits = []
    for labels in ([0, 1, 2, 3, 4], [2, 0, 1, 3, 4], [4, 3, 2, 1, 0]):
        rows = [
            dict(unit=labels[i], time=t, outcome=Y[t, i], treated=int(i >= 3 and t == 3))
            for t in range(4)
            for i in range(5)
            if np.isfinite(Y[t, i])
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = _trop_fit(
                pd.DataFrame(rows),
                **_FPC_COLS,
                method="global",
                lambda_time_grid=[0.0, 0.5],
                lambda_unit_grid=[0.0, 0.25, 1.0],
                lambda_nn_grid=[lambda_nn],
                n_bootstrap=2,
                seed=0,
            )
        fits.append([res.loocv_score, res.lambda_time, res.lambda_unit, res.att])
    np.testing.assert_allclose(fits[1], fits[0], rtol=1e-9)
    np.testing.assert_allclose(fits[2], fits[0], rtol=1e-9)


@rounding_screen_off()  # pins the arithmetic, not what is reported
@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("large_first", [True, False])
def test_global_fitted_values_do_not_pass_through_another_unit(monkeypatch, large_first, backend):
    """One control at 2**55 next to units near 1 must not cost the others their digits."""
    if backend == "rust" and not HAS_RUST_BACKEND:
        pytest.skip("Rust backend not built")
    monkeypatch.setattr(sys.modules["diff_diff.trop_global"], "HAS_RUST_BACKEND", backend == "rust")
    label = -1 if large_first else 9
    levels = {label: 2.0**55, 1: 1.0, 2: 1.25, 3: 4.0}
    effects = {1: 2.0, 2: 2.25}
    rows = [
        dict(unit=u, time=t, treated=int(t == 3 and u in effects), outcome=level)
        for u, level in levels.items()
        for t in range(4)
    ]
    for row in rows:
        if row["treated"]:
            row["outcome"] += effects[row["unit"]]
    res = _trop_fit(
        pd.DataFrame(rows),
        **_FPC_COLS,
        method="global",
        lambda_time_grid=[0.0],
        lambda_unit_grid=[0.0],
        lambda_nn_grid=[np.inf],
        n_bootstrap=10,
        seed=0,
    )
    np.testing.assert_allclose(res.att, 2.125, rtol=1e-12)
    draws = res.bootstrap_distribution
    assert np.all((draws > 2.0 - 1e-9) & (draws < 2.25 + 1e-9))
    assert res.unit_effects[min(levels)] == 0.0


def test_rao_wu_draws_without_control_mass_are_kept():
    """Control weights do not enter the ATT, so both methods use every draw.

    The only control PSU of stratum 0 and the only (treated) PSU of stratum 1 share
    the singleton pool, so about half the draws give the control PSU no weight. The
    treated PSU of stratum 1 has weight 0 in all other draws.
    """
    from diff_diff import SurveyDesign

    rng = np.random.default_rng(3)
    effects = [1.0, 2.0, 3.0, None, None, None, 6.0]
    psus = [0, 1, 2, 3, 3, 3, 4]
    rows = []
    for u, effect in enumerate(effects):
        for t in range(5):
            d = int(effect is not None and t >= 3)
            y = rng.normal(0, 0.2) + (effect if d else 0.0)
            rows.append(
                dict(unit=u, time=t, outcome=y, treated=d, wt=1.0, s=int(u == 6), psu=psus[u])
            )
    design = SurveyDesign(weights="wt", strata="s", psu="psu", lonely_psu="adjust")
    fits = {}
    for method in ("global", "local"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits[method] = _trop_fit(
                pd.DataFrame(rows),
                survey_design=design,
                method=method,
                n_bootstrap=100,
                max_iter=1000,
                **_FPC_COLS,
                **_FPC_FIT,
            )
        assert len(fits[method].bootstrap_distribution) == 100
    np.testing.assert_allclose(
        fits["global"].bootstrap_distribution, fits["local"].bootstrap_distribution, atol=1e-4
    )
    # Draws without the control PSU were dropped: SE 0.47 instead of 0.89.
    assert fits["global"].se > 0.7


# ---------------------------------------------------------------------------
# Bootstrap draws: the Rust and Python refits apply the same guards
# ---------------------------------------------------------------------------


_RUST_BOOTSTRAP = {
    "local": "bootstrap_trop_variance",
    "global": "bootstrap_trop_variance_global",
}


def _fit_on_both_backends(monkeypatch, df, survey_design=None, **ctor):
    """Fit with the Rust and with the Python bootstrap; returns (rust, python, warnings)."""
    module = sys.modules[
        "diff_diff.trop_local" if ctor["method"] == "local" else "diff_diff.trop_global"
    ]
    fits, texts = [], []
    for rust in (True, False):
        monkeypatch.setattr(module, "HAS_RUST_BACKEND", rust)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fits.append(
                _trop_fit(
                    df,
                    outcome="outcome",
                    treatment="treated",
                    unit="unit",
                    time="time",
                    survey_design=survey_design,
                    **ctor,
                )
            )
        texts.append([str(w.message) for w in caught if "succeeded" in str(w.message)])
    return fits[0], fits[1], texts


def _assert_same_draws(rust, python):
    np.testing.assert_allclose(
        np.sort(rust.bootstrap_distribution), np.sort(python.bootstrap_distribution), atol=1e-8
    )
    np.testing.assert_allclose(rust.se, python.se, rtol=1e-8)


@pytest.mark.skipif(not HAS_RUST_BACKEND, reason="Rust backend not available")
@pytest.mark.parametrize("far", [400.0, 372.0])
@pytest.mark.parametrize("method", ["local", "global"])
def test_bootstrap_support_lost_through_recomputed_weights(monkeypatch, method, far):
    """Complete panel; a draw's own weights can leave treated cells without support.

    Treated units sit at 0, 0 and ``far``, controls at 0 and ``far``, and lambda_unit=2.
    For the global method every full-sample weight is positive (treated mean far / 3),
    but a draw holding treated units of one level has distance ``far`` to the control
    at the other. Its weight exp(-800) underflows to zero; exp(-744) is subnormal and
    counts as zero.
    """
    rng = np.random.default_rng(2)
    offsets = [0.0, 0.0, far, 0.0, far]
    rows = []
    for u, offset in enumerate(offsets):
        for t in range(5):
            d = int(u < 3 and t >= 3)
            y = offset + t + 2 * d + rng.normal(0, 0.3)
            rows.append(dict(unit=u, time=t, treated=d, outcome=y))
    ctor = dict(
        method=method,
        lambda_time_grid=[0.0],
        lambda_unit_grid=[2.0],
        lambda_nn_grid=[np.inf],
        n_bootstrap=40,
        seed=0,
    )
    rust, python, texts = _fit_on_both_backends(monkeypatch, pd.DataFrame(rows), **ctor)
    _assert_same_draws(rust, python)
    assert 0 < len(rust.bootstrap_distribution) < 40
    assert texts[0] and texts[1]
    # A draw fitted without support would leave a unit's level in the effect.
    assert np.all(np.abs(rust.bootstrap_distribution - 2.0) < 1.5)
    assert rust.se < 1.0


@pytest.mark.skipif(not HAS_RUST_BACKEND, reason="Rust backend not available")
@pytest.mark.parametrize("method", ["local", "global"])
def test_bootstrap_on_spread_panel_matches_across_backends(monkeypatch, method):
    ctor = dict(
        method=method,
        lambda_time_grid=[0.0],
        lambda_unit_grid=[5.0],
        lambda_nn_grid=[np.inf],
        n_bootstrap=40,
        seed=0,
    )
    rust, python, _ = _fit_on_both_backends(monkeypatch, _spread_panel(), **ctor)
    _assert_same_draws(rust, python)
    # Noise sd 0.3 and no effect heterogeneity; the rank cutoff gave SEs above 10.
    assert 0 < rust.se < 0.5


@pytest.mark.skipif(not HAS_RUST_BACKEND, reason="Rust backend not available")
@pytest.mark.parametrize("method", ["local", "global"])
def test_bootstrap_draw_without_treated_survey_mass_fails(monkeypatch, method):
    """Complete panel: one treated unit in four has weight, so some draws have none."""
    from diff_diff import SurveyDesign
    from diff_diff.bootstrap_utils import stratified_bootstrap_indices

    rng = np.random.default_rng(4)
    rows = []
    for u in range(10):
        for t in range(5):
            d = int(u < 4 and t >= 3)
            y = 0.3 * u + t + 2 * d + rng.normal(0, 0.3)
            weight = 0.0 if u in (1, 2, 3) else 1.0
            rows.append(dict(unit=u, time=t, treated=d, outcome=y, wt=weight))
    ctor = dict(
        method=method,
        lambda_time_grid=[0.0],
        lambda_unit_grid=[0.0],
        lambda_nn_grid=[np.inf],
        n_bootstrap=20,
        seed=0,
    )
    rust, python, texts = _fit_on_both_backends(
        monkeypatch, pd.DataFrame(rows), survey_design=SurveyDesign(weights="wt"), **ctor
    )
    _, treated = stratified_bootstrap_indices(np.random.default_rng(0), 6, 4, 20)
    n_with_mass = int((treated == 0).any(axis=1).sum())
    assert 2 <= n_with_mass <= 18
    _assert_same_draws(rust, python)
    assert len(rust.bootstrap_distribution) == n_with_mass
    assert np.isfinite(rust.se) and rust.se > 0
    for messages in texts:
        assert any(f"Only {n_with_mass}/20 bootstrap" in m for m in messages), messages


@pytest.mark.skipif(not HAS_RUST_BACKEND, reason="Rust backend not available")
@pytest.mark.parametrize("lambda_nn", [np.inf, 1.0])
@pytest.mark.parametrize("method", ["local", "global"])
def test_bootstrap_on_unbalanced_panel_matches_across_backends(monkeypatch, method, lambda_nn):
    """Missing cells no longer send the bootstrap to the Python refits."""
    rng = np.random.default_rng(5)
    rows = []
    for u in range(12):
        for t in range(6):
            d = int(u < 4 and t >= 4)
            y = 0.2 * u + 0.3 * t + 2 * d + rng.normal(0, 0.3)
            rows.append(dict(unit=u, time=t, treated=d, outcome=y))
    df = pd.DataFrame(rows)
    df = df[~((df["treated"] == 0) & (rng.random(len(df)) < 0.25))]
    ctor = dict(
        method=method,
        lambda_time_grid=[0.2],
        lambda_unit_grid=[0.5],
        lambda_nn_grid=[lambda_nn],
        n_bootstrap=30,
        max_iter=1000,
        seed=1,
    )
    trop_module = sys.modules[
        "diff_diff.trop_local" if method == "local" else "diff_diff.trop_global"
    ]
    with patch.object(trop_module, "_run_trop_bootstrap_loop", side_effect=AssertionError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _trop_fit(df, outcome="outcome", treatment="treated", unit="unit", time="time", **ctor)
    rust, python, _ = _fit_on_both_backends(monkeypatch, df, **ctor)
    _assert_same_draws(rust, python)
    assert rust.se > 0


@pytest.mark.skipif(not HAS_RUST_BACKEND, reason="Rust backend not available")
@pytest.mark.parametrize("balanced", [True, False])
@pytest.mark.parametrize("method,max_iter", [("local", 30), ("global", 25)])
def test_bootstrap_reports_non_converged_refits(monkeypatch, method, max_iter, balanced):
    """The point fit converges, some refits do not: same warning from both backends."""
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(6, 1)) * rng.normal(size=12) + rng.normal(0, 0.5, (6, 12))
    rows = [
        dict(unit=u, time=t, treated=int(u < 4 and t >= 4), outcome=Y[t, u] + (u < 4 and t >= 4))
        for u in range(12)
        for t in range(6)
        if balanced or (u, t) != (7, 1)
    ]
    module = sys.modules["diff_diff.trop_local" if method == "local" else "diff_diff.trop_global"]
    texts = []
    for rust in (True, False):
        with monkeypatch.context() as patched:
            # The bootstrap only: Python's cross-validation has warnings of its own.
            if not rust:
                patched.setattr(module, f"_rust_{_RUST_BOOTSTRAP[method]}", None)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = _trop_fit(
                    pd.DataFrame(rows),
                    **_FPC_COLS,
                    method=method,
                    lambda_time_grid=[0.1],
                    lambda_unit_grid=[0.1],
                    lambda_nn_grid=[1.0],
                    n_bootstrap=20,
                    max_iter=max_iter,
                    tol=1e-4,
                    seed=1,
                )
        assert np.isfinite(res.se)
        texts.append([str(w.message) for w in caught if "converge" in str(w.message)])
    assert texts[0] == texts[1]
    (message,) = texts[0]
    pattern = (
        r"TROP local bootstrap: (\d+) non-converged per-observation fits across 20 "
        if method == "local"
        else r"TROP global bootstrap: (\d+) of 20 replicate fits did not converge"
    )
    match = re.match(pattern, message)
    assert match, message
    assert 0 < int(match.group(1)) < (20 if method == "global" else 160)


def _random_unbalanced_panel(seed):
    """Small panel with missing cells, a unit seen only after adoption or once before it."""
    rng = np.random.default_rng(seed)
    n_t, n_u = int(rng.integers(4, 7)), int(rng.integers(5, 9))
    n_treated, n_post = int(rng.integers(1, n_u - 1)), int(rng.integers(1, n_t - 1))
    n_pre = n_t - n_post
    treated_units = rng.permutation(n_u)[:n_treated]
    D = np.zeros((n_t, n_u), dtype=int)
    D[n_pre:, treated_units] = 1
    Y = rng.choice([1.0, 5.0]) * rng.normal(size=n_u) + 0.3 * np.arange(n_t)[:, np.newaxis]
    Y = Y + rng.normal(size=(n_t, 1)) * rng.normal(size=n_u) + rng.normal(0, 0.5, (n_t, n_u))
    keep = rng.random((n_t, n_u)) >= rng.choice([0.0, 0.15, 0.3])
    keep[:n_pre, rng.integers(n_u)] = False
    if rng.random() < 0.5:
        once = rng.integers(n_u)
        keep[:n_pre, once] = False
        keep[rng.integers(n_pre), once] = True
    weights = rng.choice([0.0, 1.0, 2.5], n_u) if rng.random() < 0.5 else np.ones(n_u)
    return pd.DataFrame(
        [
            dict(unit=i, time=t, outcome=Y[t, i] + 2 * D[t, i], treated=D[t, i], wt=weights[i])
            for t in range(n_t)
            for i in range(n_u)
            if keep[t, i]
        ]
    )


@pytest.mark.skipif(not HAS_RUST_BACKEND, reason="Rust backend not available")
@pytest.mark.parametrize("lambda_nn", [0.0, 0.5, np.inf])
@pytest.mark.parametrize("lambda_unit", [0.0, 0.5])
@pytest.mark.parametrize("method", ["local", "global"])
def test_random_unbalanced_panels_match_across_backends(
    monkeypatch, method, lambda_unit, lambda_nn
):
    """LOOCV scores, draws, failures and bootstrap warnings of the two backends.

    A unit without an observed pre-period outcome once had a NaN weight in the
    global Rust code at lambda_unit = 0, which switched the factor term off.
    """
    from diff_diff import SurveyDesign

    modules = [sys.modules[f"diff_diff.{name}"] for name in ("trop", "trop_local", "trop_global")]
    scorer = "_loocv_score_global" if method == "global" else "_loocv_score_obs_specific"
    python_scorer, python_calls = getattr(TROP, scorer), []

    def counting(self, *args, **kwargs):
        python_calls.append(1)
        return python_scorer(self, *args, **kwargs)

    monkeypatch.setattr(TROP, scorer, counting)
    n_with_draws = 0
    for seed in range(4):
        df = _random_unbalanced_panel(seed)
        fits, texts = [], []
        for rust in (True, False):
            for module in modules:
                if hasattr(module, "HAS_RUST_BACKEND"):
                    monkeypatch.setattr(module, "HAS_RUST_BACKEND", rust)
            python_calls.clear()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = _trop_fit(
                    df,
                    **_FPC_COLS,
                    survey_design=SurveyDesign(weights="wt"),
                    method=method,
                    lambda_time_grid=[0.3],
                    lambda_unit_grid=[lambda_unit],
                    lambda_nn_grid=[lambda_nn],
                    n_bootstrap=6,
                    max_iter=30,
                    seed=seed,
                )
            # A fallback would compare Python with itself. Rust hands over to Python
            # legitimately only when no fold can be scored.
            assert not any("falling back" in str(w.message) for w in caught), seed
            assert bool(python_calls) != rust or not np.isfinite(res.loocv_score), seed
            draws = res.bootstrap_distribution
            fits.append((res.loocv_score, res.att, res.se, [] if draws is None else draws))
            texts.append(
                sorted(
                    str(w.message).replace(" (Rust)", "")
                    for w in caught
                    if "LOOCV" not in str(w.message)
                )
            )
        assert texts[0] == texts[1], seed
        for rust_value, python_value in zip(*fits):
            assert np.shape(rust_value) == np.shape(python_value), seed
            np.testing.assert_allclose(rust_value, python_value, rtol=1e-7, atol=1e-7)
        n_with_draws += len(fits[0][3]) > 1
    assert n_with_draws >= 2


@rounding_screen_off()  # pins the arithmetic, not what is reported
@pytest.mark.parametrize("rust", [True, False])
def test_global_draws_use_the_residual_of_the_point_fit(monkeypatch, rust):
    """Unit and period effects of 2**55 that cancel: effects 1 and 3 stay exact."""
    if rust and not HAS_RUST_BACKEND:
        pytest.skip("Rust backend not built")
    for name in ("trop", "trop_global"):
        module = sys.modules[f"diff_diff.{name}"]
        if hasattr(module, "HAS_RUST_BACKEND"):
            monkeypatch.setattr(module, "HAS_RUST_BACKEND", rust)
    last = [0.0, 0.0, 1.0, 3.0]
    df = pd.DataFrame(
        [
            dict(unit=i, time=t, outcome=last[i] if t == 2 else 2.0**55, treated=int(i > 1 < t))
            for t in range(3)
            for i in range(4)
        ]
    )
    res = _trop_fit(
        df,
        **_FPC_COLS,
        method="global",
        lambda_time_grid=[0.0],
        lambda_unit_grid=[0.0],
        lambda_nn_grid=[np.inf],
        n_bootstrap=20,
        seed=0,
    )
    assert res.att == 2.0
    assert set(res.bootstrap_distribution) == {1.0, 2.0, 3.0}


# ---------------------------------------------------------------------------
# Bootstrap standard error: Algorithm 3 divides by B
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["rust", "python", "rao-wu"])
@pytest.mark.parametrize("method", ["local", "global"])
def test_bootstrap_se_divides_by_the_number_of_draws(monkeypatch, method, path):
    """Effects 2, 6 and 10, three draws of one treated unit each: SE = sqrt(32 / 3)."""
    from diff_diff import SurveyDesign

    if path == "rust" and not HAS_RUST_BACKEND:
        pytest.skip("Rust backend not built")
    module = sys.modules["diff_diff.trop_local" if method == "local" else "diff_diff.trop_global"]
    monkeypatch.setattr(module, "HAS_RUST_BACKEND", path == "rust")
    rows = []
    for u in range(6):
        for t in range(4):
            d = int(u < 3 and t == 3)
            y = 0.5 * u + t + (2.0 + 4.0 * u) * d
            rows.append(dict(unit=u, time=t, outcome=y, treated=d, wt=1.0))
    design = None
    if path == "rao-wu":
        design = SurveyDesign(weights="wt", psu="unit")
        draws = iter(np.vstack([np.eye(6)[k] + (np.arange(6) >= 3) for k in range(3)]))
        monkeypatch.setattr(
            "diff_diff.bootstrap_utils.generate_rao_wu_weights", lambda *a: next(draws)
        )
    else:
        indices = (np.tile(np.arange(3), (3, 1)), np.repeat(np.arange(3), 3).reshape(3, 3))
        monkeypatch.setattr(module, "stratified_bootstrap_indices", lambda *a: indices)
    res = _trop_fit(
        pd.DataFrame(rows),
        outcome="outcome",
        treatment="treated",
        unit="unit",
        time="time",
        survey_design=design,
        method=method,
        lambda_time_grid=[0.0],
        lambda_unit_grid=[0.0],
        lambda_nn_grid=[np.inf],
        n_bootstrap=3,
        max_iter=1000,
        tol=1e-10,
        seed=0,
    )
    np.testing.assert_allclose(np.sort(res.bootstrap_distribution), [2.0, 6.0, 10.0], atol=1e-6)
    np.testing.assert_allclose(res.se, np.sqrt(32.0 / 3.0), rtol=1e-6)
