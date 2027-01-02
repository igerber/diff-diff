"""Tests for power analysis module."""

import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff.power as power_module
from diff_diff import (
    TROP,
    CallawaySantAnna,
    DifferenceInDifferences,
    EfficientDiD,
    ImputationDiD,
    PowerAnalysis,
    PowerResults,
    SimulationMDEResults,
    SimulationPowerResults,
    SimulationSampleSizeResults,
    StackedDiD,
    SunAbraham,
    SurveyPowerConfig,
    SyntheticDiD,
    TripleDifference,
    TwoStageDiD,
    TwoWayFixedEffects,
    WooldridgeDiD,
    compute_mde,
    compute_power,
    compute_sample_size,
    simulate_mde,
    simulate_power,
    simulate_sample_size,
)
from diff_diff.power import (
    MAX_SAMPLE_SIZE,
    _basic_dgp_kwargs,
    _basic_fit_kwargs,
    _ddd_dgp_kwargs,
    _ddd_fit_kwargs,
    _ddd_panel_viable_min_n,
    _extract_simple,
    _factor_dgp_kwargs,
    _get_registry,
    _staggered_dgp_kwargs,
    _staggered_fit_kwargs,
    _trop_fit_kwargs,
)
from diff_diff.prep import generate_did_data


class TestPowerAnalysis:
    """Tests for PowerAnalysis class."""

    def test_init_defaults(self):
        """Test default initialization."""
        pa = PowerAnalysis()
        assert pa.alpha == 0.05
        assert pa.target_power == 0.80
        assert pa.alternative == "two-sided"

    def test_init_custom(self):
        """Test custom initialization."""
        pa = PowerAnalysis(alpha=0.10, power=0.90, alternative="greater")
        assert pa.alpha == 0.10
        assert pa.target_power == 0.90
        assert pa.alternative == "greater"

    def test_init_validation(self):
        """Test parameter validation."""
        with pytest.raises(ValueError):
            PowerAnalysis(alpha=0)
        with pytest.raises(ValueError):
            PowerAnalysis(alpha=1.5)
        with pytest.raises(ValueError):
            PowerAnalysis(power=0)
        with pytest.raises(ValueError):
            PowerAnalysis(power=1.1)
        with pytest.raises(ValueError):
            PowerAnalysis(alternative="invalid")

    def test_mde_basic(self):
        """Test minimum detectable effect calculation."""
        pa = PowerAnalysis(power=0.80, alpha=0.05)
        result = pa.mde(n_treated=50, n_control=50, sigma=1.0)

        assert isinstance(result, PowerResults)
        assert result.mde > 0
        assert result.power == 0.80
        assert result.n_treated == 50
        assert result.n_control == 50
        assert result.sigma == 1.0

    def test_mde_increases_with_noise(self):
        """Test that MDE increases with noise level."""
        pa = PowerAnalysis(power=0.80)

        result_low = pa.mde(n_treated=50, n_control=50, sigma=1.0)
        result_high = pa.mde(n_treated=50, n_control=50, sigma=2.0)

        assert result_high.mde > result_low.mde

    def test_mde_decreases_with_sample_size(self):
        """Test that MDE decreases with sample size."""
        pa = PowerAnalysis(power=0.80)

        result_small = pa.mde(n_treated=25, n_control=25, sigma=1.0)
        result_large = pa.mde(n_treated=100, n_control=100, sigma=1.0)

        assert result_large.mde < result_small.mde

    def test_power_calculation(self):
        """Test power calculation."""
        pa = PowerAnalysis(alpha=0.05)
        result = pa.power(effect_size=0.5, n_treated=50, n_control=50, sigma=1.0)

        assert isinstance(result, PowerResults)
        assert 0 < result.power < 1
        assert result.effect_size == 0.5

    def test_power_increases_with_effect_size(self):
        """Test that power increases with effect size."""
        pa = PowerAnalysis()

        result_small = pa.power(effect_size=0.2, n_treated=50, n_control=50, sigma=1.0)
        result_large = pa.power(effect_size=0.8, n_treated=50, n_control=50, sigma=1.0)

        assert result_large.power > result_small.power

    def test_power_increases_with_sample_size(self):
        """Test that power increases with sample size."""
        pa = PowerAnalysis()

        result_small = pa.power(effect_size=0.5, n_treated=25, n_control=25, sigma=1.0)
        result_large = pa.power(effect_size=0.5, n_treated=100, n_control=100, sigma=1.0)

        assert result_large.power > result_small.power

    def test_sample_size_calculation(self):
        """Test sample size calculation."""
        pa = PowerAnalysis(power=0.80, alpha=0.05)
        result = pa.sample_size(effect_size=0.5, sigma=1.0)

        assert isinstance(result, PowerResults)
        assert result.required_n > 0
        assert result.n_treated + result.n_control == result.required_n

    def test_sample_size_increases_with_smaller_effect(self):
        """Test that required N increases for smaller effects."""
        pa = PowerAnalysis(power=0.80)

        result_large_effect = pa.sample_size(effect_size=1.0, sigma=1.0)
        result_small_effect = pa.sample_size(effect_size=0.2, sigma=1.0)

        assert result_small_effect.required_n > result_large_effect.required_n

    def test_panel_design(self):
        """Test panel DiD power calculations."""
        pa = PowerAnalysis(power=0.80)

        # Panel with multiple periods should have smaller MDE
        result_2period = pa.mde(n_treated=50, n_control=50, sigma=1.0, n_pre=1, n_post=1)
        result_6period = pa.mde(n_treated=50, n_control=50, sigma=1.0, n_pre=3, n_post=3)

        # More periods should reduce MDE (more data)
        assert result_6period.mde < result_2period.mde
        assert result_6period.design == "panel"

    def test_icc_effect(self):
        """Within-unit (serial) equicorrelation lowers the panel-DiD MDE.

        Burlig, Preonas & Woerman (2020), Eq. 2 (equicorrelated case) gives a
        panel variance with a ``(1 - rho)`` factor, so higher within-unit
        correlation makes the DiD *easier* to detect (differencing cancels the
        shared within-unit component) -- the opposite of a cross-sectional ICC
        penalty.
        """
        pa = PowerAnalysis(power=0.80)

        result_no_icc = pa.mde(n_treated=50, n_control=50, sigma=1.0, n_pre=3, n_post=3, rho=0.0)
        result_with_icc = pa.mde(n_treated=50, n_control=50, sigma=1.0, n_pre=3, n_post=3, rho=0.5)

        # Higher rho LOWERS the MDE (Burlig 2020 Eq. 2 equicorrelated (1 - rho) factor)
        assert result_with_icc.mde < result_no_icc.mde

    def test_power_curve(self):
        """Test power curve generation."""
        pa = PowerAnalysis()
        curve = pa.power_curve(
            n_treated=50, n_control=50, sigma=1.0, effect_sizes=[0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
        )

        assert isinstance(curve, pd.DataFrame)
        assert "effect_size" in curve.columns
        assert "power" in curve.columns
        assert len(curve) == 6
        # Power should be monotonically increasing
        assert curve["power"].is_monotonic_increasing

    def test_power_curve_default_range(self):
        """Test power curve with default effect size range."""
        pa = PowerAnalysis()
        curve = pa.power_curve(n_treated=50, n_control=50, sigma=1.0)

        assert isinstance(curve, pd.DataFrame)
        assert len(curve) > 10  # Should have many points

    def test_sample_size_curve(self):
        """Test sample size curve generation."""
        pa = PowerAnalysis()
        curve = pa.sample_size_curve(
            effect_size=0.5, sigma=1.0, sample_sizes=[20, 50, 100, 150, 200]
        )

        assert isinstance(curve, pd.DataFrame)
        assert "sample_size" in curve.columns
        assert "power" in curve.columns
        assert len(curve) == 5
        # Power should increase with sample size
        assert curve["power"].is_monotonic_increasing

    def test_results_summary(self):
        """Test PowerResults summary method."""
        pa = PowerAnalysis()
        result = pa.mde(n_treated=50, n_control=50, sigma=1.0)

        summary = result.summary()
        assert isinstance(summary, str)
        assert "Power Analysis" in summary
        assert "MDE" in summary or "Minimum detectable effect" in summary

    def test_results_to_dict(self):
        """Test PowerResults to_dict method."""
        pa = PowerAnalysis()
        result = pa.mde(n_treated=50, n_control=50, sigma=1.0)

        d = result.to_dict()
        assert isinstance(d, dict)
        assert "power" in d
        assert "mde" in d
        assert "n_treated" in d

    def test_results_to_dataframe(self):
        """Test PowerResults to_dataframe method."""
        pa = PowerAnalysis()
        result = pa.mde(n_treated=50, n_control=50, sigma=1.0)

        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_one_sided_alternative(self):
        """Test one-sided hypothesis tests."""
        pa_greater = PowerAnalysis(alternative="greater")
        pa_less = PowerAnalysis(alternative="less")
        pa_two = PowerAnalysis(alternative="two-sided")

        result_greater = pa_greater.mde(n_treated=50, n_control=50, sigma=1.0)
        result_less = pa_less.mde(n_treated=50, n_control=50, sigma=1.0)
        result_two = pa_two.mde(n_treated=50, n_control=50, sigma=1.0)

        # One-sided tests should have smaller MDE than two-sided
        assert result_greater.mde < result_two.mde
        assert result_less.mde < result_two.mde

    @pytest.mark.parametrize("alternative, sign", [("two-sided", 1), ("greater", 1), ("less", -1)])
    @pytest.mark.parametrize("periods", [(1, 1), (3, 4)])
    def test_mde_effect_size_has_the_stated_power(self, alternative, sign, periods):
        """``mde`` is a size; ``effect_size`` carries the direction of the test."""
        pa = PowerAnalysis(power=0.8, alternative=alternative)
        design = dict(n_treated=50, n_control=60, sigma=10, n_pre=periods[0], n_post=periods[1])
        result = pa.mde(**design)
        assert result.mde > 0
        assert result.effect_size == sign * result.mde
        assert result.to_dict()["effect_size"] == result.effect_size
        assert f"{result.effect_size:>10.4f}" in result.summary()
        again = pa.power(effect_size=result.effect_size, **design)
        assert again.power == pytest.approx(0.8, abs=1e-4)
        assert again.mde == result.mde

    def test_default_curve_for_a_decrease_mirrors_the_one_for_an_increase(self):
        design = dict(n_treated=50, n_control=50, sigma=10)
        less = PowerAnalysis(alternative="less").power_curve(**design)
        greater = PowerAnalysis(alternative="greater").power_curve(**design)
        np.testing.assert_array_equal(less["effect_size"], -greater["effect_size"])
        np.testing.assert_allclose(less["power"], greater["power"], rtol=1e-12)
        assert less["power"].is_monotonic_increasing
        assert less["power"].iloc[0] == pytest.approx(0.05)
        assert less["power"].iloc[-1] > 0.99

    def test_a_target_below_alpha_keeps_the_direction(self):
        """No effect meets such a target already; the curve must still show decreases."""
        pa = PowerAnalysis(alpha=0.10, power=0.08, alternative="less")
        curve = pa.power_curve(n_treated=50, n_control=50, sigma=1)
        assert (curve["effect_size"].iloc[1:] < 0).all()
        assert curve["power"].is_monotonic_increasing

    def test_explicit_effect_sizes_keep_their_sign(self):
        effects = [-5.0, 0.0, 5.0]
        curve = PowerAnalysis(alternative="less").power_curve(50, 50, 10, effect_sizes=effects)
        assert curve["effect_size"].tolist() == effects
        assert curve["power"].is_monotonic_decreasing

    def test_one_sided_power_calculation(self):
        """Test power calculation for one-sided alternatives."""
        pa_greater = PowerAnalysis(alternative="greater")
        pa_less = PowerAnalysis(alternative="less")
        pa_two = PowerAnalysis(alternative="two-sided")

        # For positive effect, 'greater' should have higher power than two-sided
        result_greater = pa_greater.power(effect_size=0.5, n_treated=50, n_control=50, sigma=1.0)
        result_two = pa_two.power(effect_size=0.5, n_treated=50, n_control=50, sigma=1.0)

        assert result_greater.power > result_two.power

        # For negative effect, 'less' should have higher power
        result_less = pa_less.power(effect_size=-0.5, n_treated=50, n_control=50, sigma=1.0)
        result_two_neg = pa_two.power(effect_size=-0.5, n_treated=50, n_control=50, sigma=1.0)

        assert result_less.power > result_two_neg.power

    @pytest.mark.parametrize(
        "alternative, effect_size, expected",
        [("less", 5.0, "negative"), ("greater", -5.0, "positive")],
    )
    def test_sample_size_warns_against_test_direction(self, alternative, effect_size, expected):
        """A one-sided test has no required N for an effect of the other sign (#1335)."""
        pa = PowerAnalysis(alternative=alternative)
        message = rf"alternative='{alternative}'.*for a {expected} effect"

        with pytest.warns(UserWarning, match=message):
            result = pa.sample_size(effect_size=effect_size, sigma=10.0)
        for call in (
            lambda: pa.sample_size_curve(effect_size=effect_size, sigma=10.0),
            lambda: pa.power(effect_size, n_treated=50, n_control=50, sigma=10.0),
        ):
            with pytest.warns(UserWarning, match=message) as caught:
                call()
            assert [w.filename for w in caught] == [__file__]

        # The reported N is the one for the same size in the direction of the test.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            aligned = pa.sample_size(effect_size=-effect_size, sigma=10.0)
            pa.power_curve(50, 50, sigma=10.0, effect_sizes=[-5.0, 5.0])
        assert result.required_n == aligned.required_n

    @pytest.mark.parametrize("effect_size", [5.0, -5.0])
    def test_two_sided_sample_size_does_not_warn(self, effect_size):
        """Both signs are in the direction of a two-sided test."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            PowerAnalysis().sample_size(effect_size=effect_size, sigma=10.0)

    def test_negative_effect_size(self):
        """Test power calculation with negative effect sizes."""
        pa = PowerAnalysis()

        # Power should work the same for negative effects (symmetric)
        result_pos = pa.power(effect_size=0.5, n_treated=50, n_control=50, sigma=1.0)
        result_neg = pa.power(effect_size=-0.5, n_treated=50, n_control=50, sigma=1.0)

        # Two-sided test should have same power for positive and negative effects
        assert abs(result_pos.power - result_neg.power) < 0.01

    def test_extreme_icc(self):
        """Extreme within-unit equicorrelation drives the panel MDE toward zero.

        Per Burlig (2020) Eq. 2 (equicorrelated), the panel variance carries a
        ``(1 - rho)`` factor; as ``rho -> 1`` the shared within-unit component is
        almost fully differenced out, so the MDE *shrinks* (not grows) while
        staying finite and strictly positive.
        """
        pa = PowerAnalysis(power=0.80)

        # Test with very high within-unit correlation (0.99)
        result_extreme = pa.mde(n_treated=50, n_control=50, sigma=1.0, n_pre=5, n_post=5, rho=0.99)

        result_moderate = pa.mde(n_treated=50, n_control=50, sigma=1.0, n_pre=5, n_post=5, rho=0.5)

        # Higher rho LOWERS the MDE (Burlig 2020 Eq. 2); rho=0.99 -> smaller than rho=0.5
        assert result_extreme.mde < result_moderate.mde
        # MDE should still be finite and strictly positive
        assert result_extreme.mde < float("inf")
        assert result_extreme.mde > 0


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_compute_mde(self):
        """Test compute_mde convenience function."""
        mde = compute_mde(n_treated=50, n_control=50, sigma=1.0)

        assert isinstance(mde, float)
        assert mde > 0

    def test_compute_power(self):
        """Test compute_power convenience function."""
        power = compute_power(effect_size=0.5, n_treated=50, n_control=50, sigma=1.0)

        assert isinstance(power, float)
        assert 0 < power < 1

    def test_compute_sample_size(self):
        """Test compute_sample_size convenience function."""
        n = compute_sample_size(effect_size=0.5, sigma=1.0)

        assert isinstance(n, int)
        assert n > 0

    def test_convenience_functions_consistency(self):
        """Test that convenience functions are consistent with class."""
        pa = PowerAnalysis(power=0.80, alpha=0.05)

        # MDE
        mde_class = pa.mde(n_treated=50, n_control=50, sigma=1.0).mde
        mde_func = compute_mde(n_treated=50, n_control=50, sigma=1.0, power=0.80)
        assert mde_class == mde_func

        # Power
        power_class = pa.power(effect_size=0.5, n_treated=50, n_control=50, sigma=1.0).power
        power_func = compute_power(effect_size=0.5, n_treated=50, n_control=50, sigma=1.0)
        assert power_class == power_func

        # Sample size
        n_class = pa.sample_size(effect_size=0.5, sigma=1.0).required_n
        n_func = compute_sample_size(effect_size=0.5, sigma=1.0, power=0.80)
        assert n_class == n_func


class TestSimulatePower:
    """Tests for simulate_power function."""

    def test_basic_simulation(self):
        """Test basic power simulation."""
        did = DifferenceInDifferences()
        results = simulate_power(
            estimator=did,
            n_units=50,
            n_periods=4,
            treatment_effect=5.0,
            sigma=2.0,
            n_simulations=20,  # Small for speed
            seed=42,
            progress=False,
        )

        assert isinstance(results, SimulationPowerResults)
        assert 0 <= results.power <= 1
        assert results.n_simulations == 20
        assert results.true_effect == 5.0
        assert results.estimator_name == "DifferenceInDifferences"

    def test_simulation_with_large_effect(self):
        """Test that simulation correctly identifies high power for large effects."""
        did = DifferenceInDifferences()
        results = simulate_power(
            estimator=did,
            n_units=100,
            n_periods=4,
            treatment_effect=10.0,  # Very large effect
            sigma=1.0,  # Low noise
            n_simulations=30,
            seed=42,
            progress=False,
        )

        # Should have very high power
        assert results.power > 0.80

    def test_simulation_with_zero_effect(self):
        """Test that simulation has low power for zero effect."""
        did = DifferenceInDifferences()
        results = simulate_power(
            estimator=did,
            n_units=50,
            n_periods=4,
            treatment_effect=0.0,  # No effect
            sigma=1.0,
            n_simulations=30,
            seed=42,
            progress=False,
        )

        # Power should be close to alpha (false positive rate)
        assert results.power < 0.20  # Should be around 5%

    def test_simulation_results_methods(self):
        """Test SimulationPowerResults methods."""
        did = DifferenceInDifferences()
        results = simulate_power(
            estimator=did,
            n_simulations=20,
            seed=42,
            progress=False,
        )

        # Test summary
        summary = results.summary()
        assert isinstance(summary, str)
        assert "Power" in summary

        # Test to_dict
        d = results.to_dict()
        assert isinstance(d, dict)
        assert "power" in d
        assert "coverage" in d

        # Test to_dataframe
        df = results.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_simulation_coverage(self):
        """Test that confidence interval coverage is reasonable."""
        did = DifferenceInDifferences()
        results = simulate_power(
            estimator=did,
            n_units=100,
            n_periods=4,
            treatment_effect=5.0,
            sigma=2.0,
            n_simulations=50,
            seed=42,
            progress=False,
        )

        # Coverage should be close to 95% for 95% CIs
        assert 0.80 <= results.coverage <= 1.0  # Allow exact 1.0

    def test_simulation_bias(self):
        """Test that estimator is approximately unbiased."""
        did = DifferenceInDifferences()
        results = simulate_power(
            estimator=did,
            n_units=200,
            n_periods=4,
            treatment_effect=5.0,
            sigma=1.0,
            n_simulations=50,
            seed=42,
            progress=False,
        )

        # Bias should be small relative to effect size
        assert abs(results.bias) < 0.5  # Less than 10% of true effect

    def test_simulation_multiple_effects(self):
        """Test simulation with multiple effect sizes."""
        did = DifferenceInDifferences()
        results = simulate_power(
            estimator=did,
            n_units=50,
            effect_sizes=[1.0, 3.0, 5.0],
            sigma=2.0,
            n_simulations=30,
            seed=42,
            progress=False,
        )

        assert len(results.effect_sizes) == 3
        assert len(results.powers) == 3
        # Power should increase with effect size
        assert results.powers[0] < results.powers[2]

    def test_simulation_power_curve_df(self):
        """Test power curve DataFrame from simulation."""
        did = DifferenceInDifferences()
        results = simulate_power(
            estimator=did,
            effect_sizes=[1.0, 2.0, 3.0],
            n_simulations=20,
            seed=42,
            progress=False,
        )

        curve = results.power_curve_df()
        assert isinstance(curve, pd.DataFrame)
        assert "effect_size" in curve.columns
        assert "power" in curve.columns
        assert len(curve) == 3

    def test_simulation_confidence_interval(self):
        """Test power confidence interval."""
        did = DifferenceInDifferences()
        results = simulate_power(
            estimator=did,
            n_simulations=50,
            seed=42,
            progress=False,
        )

        # CI should contain the point estimate
        assert results.power_ci[0] <= results.power <= results.power_ci[1]
        # CI should be reasonable width (0 is valid when power is exactly 0 or 1)
        ci_width = results.power_ci[1] - results.power_ci[0]
        assert 0 <= ci_width < 0.5

    def test_simulation_handles_failures(self):
        """Test that simulation handles and reports failures."""
        import warnings

        # Create a mock estimator that sometimes fails
        class FailingEstimator:
            """Estimator that fails on specific simulations."""

            def __init__(self, fail_rate=0.0):
                self.fail_rate = fail_rate
                self.call_count = 0

            def fit(self, data, **kwargs):
                self.call_count += 1
                # Fail on every other call if fail_rate > 0
                if self.fail_rate > 0 and self.call_count % 2 == 0:
                    raise ValueError("Simulated failure")

                # Return a simple result
                class Result:
                    att = 5.0
                    se = 1.0
                    p_value = 0.01
                    conf_int = (3.0, 7.0)

                return Result()

        # Test with low failure rate (should not warn)
        from diff_diff.prep import generate_did_data

        estimator = FailingEstimator(fail_rate=0.0)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            simulate_power(
                estimator=estimator,
                n_simulations=10,
                progress=False,
                data_generator=generate_did_data,
            )
            # Should have completed successfully without warning
            assert len([x for x in w if "simulations" in str(x.message)]) == 0

    def test_simulation_failure_counter_on_result(self):
        """`n_simulation_failures` on the result object surfaces the internal counter."""
        from diff_diff.prep import generate_did_data

        class AlternatingFailingEstimator:
            """Raises ValueError on every other call — ~50% failure rate."""

            def __init__(self):
                self.call_count = 0

            def fit(self, data, **kwargs):
                self.call_count += 1
                if self.call_count % 2 == 0:
                    raise ValueError("forced simulated failure")

                class Result:
                    att = 5.0
                    se = 1.0
                    p_value = 0.01
                    conf_int = (3.0, 7.0)

                return Result()

        estimator = AlternatingFailingEstimator()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            results = simulate_power(
                estimator=estimator,
                n_simulations=20,
                progress=False,
                data_generator=generate_did_data,
            )

        assert results.n_simulation_failures == 10
        assert results.n_simulations == 10
        assert results.n_simulation_failures + results.n_simulations == 20

    def test_simulation_failure_counter_zero_on_clean_run(self):
        """Clean run: counter is exactly 0, not omitted or None."""
        did = DifferenceInDifferences()
        results = simulate_power(
            estimator=did,
            n_units=50,
            n_periods=4,
            treatment_effect=5.0,
            sigma=2.0,
            n_simulations=15,
            seed=42,
            progress=False,
        )
        assert results.n_simulation_failures == 0

    def test_simulation_does_not_swallow_programming_errors(self):
        """`TypeError` (programming error) must propagate, not be absorbed as a failure."""
        from diff_diff.prep import generate_did_data

        class TypeErrorEstimator:
            """Raises TypeError — a programming bug signal, not a DGP failure."""

            def fit(self, data, **kwargs):
                raise TypeError("programming bug — must propagate")

        with pytest.raises(TypeError, match="programming bug"):
            simulate_power(
                estimator=TypeErrorEstimator(),
                n_simulations=5,
                progress=False,
                data_generator=generate_did_data,
            )

    def test_simulation_all_failed_raises_runtime_error(self):
        """All simulations failing: narrow-except path still raises RuntimeError."""
        from diff_diff.prep import generate_did_data

        class AlwaysFailingEstimator:
            def fit(self, data, **kwargs):
                raise ValueError("every replicate fails")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(RuntimeError, match="All simulations failed"):
                simulate_power(
                    estimator=AlwaysFailingEstimator(),
                    n_simulations=5,
                    progress=False,
                    data_generator=generate_did_data,
                )

    def test_simulation_failure_counter_survives_serialization(self):
        """`n_simulation_failures` round-trips through to_dict/to_dataframe."""
        from diff_diff.prep import generate_did_data

        class AlternatingFailingEstimator:
            def __init__(self):
                self.call_count = 0

            def fit(self, data, **kwargs):
                self.call_count += 1
                if self.call_count % 2 == 0:
                    raise ValueError("forced simulated failure")

                class Result:
                    att = 5.0
                    se = 1.0
                    p_value = 0.01
                    conf_int = (3.0, 7.0)

                return Result()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            results = simulate_power(
                estimator=AlternatingFailingEstimator(),
                n_simulations=20,
                progress=False,
                data_generator=generate_did_data,
            )

        serialized = results.to_dict()
        assert "n_simulation_failures" in serialized
        assert serialized["n_simulation_failures"] == results.n_simulation_failures == 10

    def test_simulation_failure_rate_warning_above_threshold(self):
        """10% threshold: >10% failure still warns with the per-effect-size message."""
        from diff_diff.prep import generate_did_data

        class MostlyFailingEstimator:
            """Fails 16/20 calls (80% failure rate) — triggers warning."""

            def __init__(self):
                self.call_count = 0

            def fit(self, data, **kwargs):
                self.call_count += 1
                if self.call_count % 5 != 0:
                    raise ValueError("forced failure")

                class Result:
                    att = 5.0
                    se = 1.0
                    p_value = 0.01
                    conf_int = (3.0, 7.0)

                return Result()

        with pytest.warns(UserWarning, match=r"simulations .* failed for effect_size="):
            results = simulate_power(
                estimator=MostlyFailingEstimator(),
                n_simulations=20,
                progress=False,
                data_generator=generate_did_data,
            )

        assert results.n_simulation_failures == 16
        assert results.n_simulations == 4


class TestVisualization:
    """Tests for power curve visualization."""

    def test_plot_power_curve_dataframe(self):
        """Test plotting from DataFrame."""
        pytest.importorskip("matplotlib")
        from diff_diff.visualization import plot_power_curve

        df = pd.DataFrame(
            {
                "effect_size": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
                "power": [0.1, 0.2, 0.4, 0.7, 0.9, 0.99],
            }
        )

        ax = plot_power_curve(df, show=False)
        assert ax is not None

    @pytest.mark.parametrize("alternative, sign", [("two-sided", 1), ("greater", 1), ("less", -1)])
    def test_mde_marker_lies_on_the_default_curve(self, alternative, sign):
        plt = pytest.importorskip("matplotlib.pyplot")
        from diff_diff.visualization import plot_power_curve

        pa = PowerAnalysis(alternative=alternative)
        design = dict(n_treated=50, n_control=50, sigma=10)
        mde = pa.mde(**design)
        ax = plot_power_curve(pa.power_curve(**design), mde=mde.effect_size, show=False)
        ((x, y),) = ax.collections[0].get_offsets()
        assert x == pytest.approx(sign * mde.mde)
        assert y == pytest.approx(0.8, abs=0.01)
        assert f"MDE = {sign * mde.mde:.3f}" in ax.get_legend_handles_labels()[1]
        plt.close(ax.figure)

    def test_plot_power_curve_manual_data(self):
        """Test plotting with manual effect sizes and powers."""
        pytest.importorskip("matplotlib")
        from diff_diff.visualization import plot_power_curve

        ax = plot_power_curve(
            effect_sizes=[0.1, 0.2, 0.3, 0.5], powers=[0.1, 0.3, 0.6, 0.9], mde=0.25, show=False
        )
        assert ax is not None

    def test_plot_power_curve_sample_size(self):
        """Test plotting power vs sample size."""
        pytest.importorskip("matplotlib")
        from diff_diff.visualization import plot_power_curve

        df = pd.DataFrame(
            {"sample_size": [20, 50, 100, 150, 200], "power": [0.2, 0.5, 0.8, 0.9, 0.95]}
        )

        ax = plot_power_curve(df, show=False)
        assert ax is not None

    def test_plot_validates_input(self):
        """Test that plot validates input."""
        pytest.importorskip("matplotlib")
        from diff_diff.visualization import plot_power_curve

        with pytest.raises(ValueError):
            plot_power_curve(show=False)  # No data provided

        with pytest.raises(ValueError):
            plot_power_curve(effect_sizes=[1, 2, 3], show=False)  # Missing powers


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_minimum_sample_size(self):
        """Test that minimum sample size is enforced."""
        pa = PowerAnalysis()
        result = pa.sample_size(effect_size=100.0, sigma=1.0)  # Huge effect

        # Should have at least 4 units
        assert result.required_n >= 4

    def test_extreme_power_values(self):
        """Test power calculation at extremes."""
        pa = PowerAnalysis()

        # Zero effect should give ~alpha power
        result_zero = pa.power(effect_size=0.0, n_treated=50, n_control=50, sigma=1.0)
        assert result_zero.power < 0.10

        # Huge effect should give ~1.0 power
        result_huge = pa.power(effect_size=100.0, n_treated=50, n_control=50, sigma=1.0)
        assert result_huge.power > 0.99

    def test_unbalanced_design(self):
        """Test with unbalanced treatment/control."""
        pa = PowerAnalysis()

        result_balanced = pa.mde(n_treated=50, n_control=50, sigma=1.0)
        result_unbalanced = pa.mde(n_treated=25, n_control=75, sigma=1.0)

        # Balanced design should be more efficient
        assert result_balanced.mde < result_unbalanced.mde

    def test_treat_frac_sample_size(self):
        """Test treatment fraction in sample size calculation."""
        pa = PowerAnalysis()

        result_50 = pa.sample_size(effect_size=0.5, sigma=1.0, treat_frac=0.5)
        result_25 = pa.sample_size(effect_size=0.5, sigma=1.0, treat_frac=0.25)

        # 50-50 split should be most efficient
        assert result_50.required_n <= result_25.required_n

    def test_max_sample_size_constant(self):
        """Test that MAX_SAMPLE_SIZE is used for undetectable effects."""
        pa = PowerAnalysis()

        # Zero effect should return MAX_SAMPLE_SIZE
        result = pa.sample_size(effect_size=0.0, sigma=1.0)
        assert result.required_n == MAX_SAMPLE_SIZE

        # Verify constant is the expected value
        assert MAX_SAMPLE_SIZE == 2**31 - 1


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------


class TestEstimatorRegistry:
    """Tests for the estimator registry."""

    EXPECTED_ESTIMATORS = [
        "DifferenceInDifferences",
        "CallawaySantAnna",
        "SunAbraham",
        "ImputationDiD",
        "TwoStageDiD",
        "StackedDiD",
        "EfficientDiD",
        "TROP",
        "SyntheticDiD",
        "TripleDifference",
    ]

    def test_all_estimators_registered(self):
        """Every supported estimator has a registry entry."""
        registry = _get_registry()
        for name in self.EXPECTED_ESTIMATORS:
            assert name in registry, f"{name} missing from registry"

    def test_bacon_excluded(self):
        """BaconDecomposition is diagnostic-only and should not be in registry."""
        registry = _get_registry()
        assert "BaconDecomposition" not in registry

    def test_dgp_kwargs_builders_return_dicts(self):
        """Each DGP kwargs builder returns a non-empty dict."""
        params = dict(
            n_units=50,
            n_periods=4,
            treatment_effect=5.0,
            treatment_fraction=0.5,
            treatment_period=2,
            sigma=1.0,
        )
        for builder in [
            _basic_dgp_kwargs,
            _staggered_dgp_kwargs,
            _factor_dgp_kwargs,
            _ddd_dgp_kwargs,
        ]:
            result = builder(**params)
            assert isinstance(result, dict)
            assert len(result) > 0

    def test_fit_kwargs_builders_return_dicts(self):
        """Each fit kwargs builder returns a dict with 'outcome'."""
        dummy_df = pd.DataFrame({"period": [0, 1, 2, 3]})
        for builder in [
            _basic_fit_kwargs,
            _staggered_fit_kwargs,
            _ddd_fit_kwargs,
            _trop_fit_kwargs,
        ]:
            result = builder(dummy_df, 50, 4, 2)
            assert isinstance(result, dict)
            assert "outcome" in result

    def test_extract_simple(self):
        """_extract_simple extracts from .att/.se/.p_value/.conf_int."""

        class MockResult:
            att = 3.0
            se = 0.5
            p_value = 0.01
            conf_int = (2.0, 4.0)

        att, se, p, ci = _extract_simple(MockResult())
        assert att == 3.0
        assert se == 0.5
        assert p == 0.01
        assert ci == (2.0, 4.0)

    def test_continuous_did_not_in_registry(self):
        """ContinuousDiD is not in registry and raises without custom data_generator."""
        from diff_diff import ContinuousDiD

        registry = _get_registry()
        assert "ContinuousDiD" not in registry

        with pytest.raises(ValueError, match="not in registry"):
            simulate_power(
                ContinuousDiD(),
                n_simulations=5,
                progress=False,
            )

    def test_twfe_in_registry(self):
        """TwoWayFixedEffects is in the registry."""
        registry = _get_registry()
        assert "TwoWayFixedEffects" in registry

    def test_unknown_estimator_raises_without_data_generator(self):
        """Unknown estimator without data_generator raises ValueError."""

        class UnknownEstimator:
            pass

        with pytest.raises(ValueError, match="not in registry"):
            simulate_power(
                UnknownEstimator(),
                n_simulations=5,
                progress=False,
            )


# ---------------------------------------------------------------------------
# Estimator coverage tests for simulate_power
# ---------------------------------------------------------------------------


class TestEstimatorCoverage:
    """Verify simulate_power works for each registered estimator."""

    def _assert_valid_result(self, result, expected_name):
        assert 0 <= result.power <= 1
        assert result.estimator_name == expected_name
        assert np.isfinite(result.mean_estimate)
        assert result.n_simulations > 0
        assert result.coverage >= 0

    def test_did(self):
        result = simulate_power(
            DifferenceInDifferences(),
            n_simulations=10,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "DifferenceInDifferences")

    def test_callaway_santanna(self):
        result = simulate_power(
            CallawaySantAnna(),
            n_units=60,
            n_periods=6,
            treatment_period=3,
            n_simulations=10,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "CallawaySantAnna")

    def test_sun_abraham(self):
        result = simulate_power(
            SunAbraham(),
            n_units=60,
            n_periods=6,
            treatment_period=3,
            n_simulations=10,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "SunAbraham")

    def test_imputation_did(self):
        result = simulate_power(
            ImputationDiD(),
            n_units=60,
            n_periods=6,
            treatment_period=3,
            n_simulations=10,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "ImputationDiD")

    def test_two_stage_did(self):
        result = simulate_power(
            TwoStageDiD(),
            n_units=60,
            n_periods=6,
            treatment_period=3,
            n_simulations=10,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "TwoStageDiD")

    def test_stacked_did(self):
        result = simulate_power(
            StackedDiD(),
            n_units=60,
            n_periods=6,
            treatment_period=3,
            n_simulations=10,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "StackedDiD")

    def test_efficient_did(self):
        result = simulate_power(
            EfficientDiD(),
            n_units=60,
            n_periods=6,
            treatment_period=3,
            n_simulations=10,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "EfficientDiD")

    def test_triple_difference(self):
        result = simulate_power(
            TripleDifference(),
            n_units=80,
            n_periods=2,
            treatment_period=1,
            n_simulations=10,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "TripleDifference")

    def test_ddd_warns_ignored_params(self):
        """Cross-sectional DDD (n_periods<=2) warns when params don't match the design."""
        with pytest.warns(UserWarning, match="treatment_fraction=0.3 is ignored"):
            simulate_power(
                TripleDifference(),
                n_units=80,
                n_periods=2,
                treatment_period=1,
                treatment_fraction=0.3,
                n_simulations=2,
                seed=42,
                progress=False,
            )

    def test_ddd_warns_nonaligned_n_units(self):
        """TripleDifference warns when n_units doesn't map cleanly to 8 cells."""
        with pytest.warns(UserWarning, match="effective sample size is 64"):
            simulate_power(
                TripleDifference(),
                n_units=65,
                n_periods=2,
                treatment_period=1,
                n_simulations=2,
                seed=42,
                progress=False,
            )

    def test_ddd_small_n_units_warns(self):
        """TripleDifference warns when n_units < 16 (clamped to 16)."""
        with pytest.warns(UserWarning, match="effective sample size is 16"):
            simulate_power(
                TripleDifference(),
                n_units=10,
                n_periods=2,
                treatment_period=1,
                n_simulations=2,
                seed=42,
                progress=False,
            )

    def test_ddd_no_warn_aligned(self):
        """No warning when n_units is a multiple of 8 and defaults match DDD."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            simulate_power(
                TripleDifference(),
                n_units=80,
                n_periods=2,
                treatment_period=1,
                treatment_fraction=0.5,
                n_simulations=2,
                seed=42,
                progress=False,
            )

    def test_ddd_no_warn_custom_dgp(self):
        """Custom data_generator bypasses the DDD compat check."""

        def custom_dgp(**kwargs):
            from diff_diff.prep_dgp import generate_ddd_data

            return generate_ddd_data(n_per_cell=10, seed=kwargs.get("seed"))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            simulate_power(
                TripleDifference(),
                n_units=65,
                n_periods=6,
                data_generator=custom_dgp,
                estimator_kwargs=dict(
                    outcome="outcome",
                    group="group",
                    partition="partition",
                    post="time",
                ),
                n_simulations=2,
                seed=42,
                progress=False,
            )

    def test_ddd_no_warn_n_per_cell_override(self):
        """Cross-sectional: n_per_cell suppresses the rounding warning but not ignored-param warnings."""
        with pytest.warns(UserWarning, match="treatment_fraction=0.3 is ignored"):
            simulate_power(
                TripleDifference(),
                n_units=80,
                n_periods=2,
                treatment_period=1,
                treatment_fraction=0.3,
                data_generator_kwargs=dict(n_per_cell=10),
                n_simulations=2,
                seed=42,
                progress=False,
            )

    def test_ddd_n_per_cell_suppresses_rounding(self):
        """n_per_cell override suppresses effective-N rounding warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            simulate_power(
                TripleDifference(),
                n_units=80,
                n_periods=2,
                treatment_period=1,
                data_generator_kwargs=dict(n_per_cell=10),
                n_simulations=2,
                seed=42,
                progress=False,
            )

    def test_ddd_power_effective_n_nonaligned(self):
        """simulate_power reports effective_n_units when n_units isn't grid-aligned."""
        with pytest.warns(UserWarning, match="effective sample size is 64"):
            result = simulate_power(
                TripleDifference(),
                n_units=65,
                n_periods=2,
                treatment_period=1,
                n_simulations=2,
                seed=42,
                progress=False,
            )
        assert result.effective_n_units == 64
        assert result.to_dict()["effective_n_units"] == 64
        assert "Effective sample size" in result.summary()

    def test_ddd_power_effective_n_aligned(self):
        """simulate_power sets effective_n_units=None when n_units is grid-aligned."""
        result = simulate_power(
            TripleDifference(),
            n_units=80,
            n_periods=2,
            treatment_period=1,
            n_simulations=2,
            seed=42,
            progress=False,
        )
        assert result.effective_n_units is None
        assert result.to_dict()["effective_n_units"] is None
        assert "Effective sample size" not in result.summary()

    # --- Panel DDD routing (n_periods > 2 → generate_ddd_panel_data) ---

    def test_ddd_panel_routing(self):
        """n_periods>2 routes DDD power to the panel DGP and honors n_periods."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = simulate_power(
                TripleDifference(cluster="unit"),
                n_units=80,
                n_periods=6,
                treatment_period=3,
                treatment_fraction=0.5,
                n_simulations=10,
                seed=42,
                progress=False,
            )
        self._assert_valid_result(result, "TripleDifference")
        # Panel path honors n_periods/treatment_period (no "ignored" warning),
        # and cluster="unit" suppresses the clustering caveat.
        msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert not any("ignored" in m for m in msgs), msgs
        assert not any("overstate power" in m for m in msgs), msgs

    def test_ddd_panel_warns_without_cluster(self):
        """Panel DDD power warns when the estimator lacks cluster='unit'."""
        with pytest.warns(UserWarning, match="overstate power"):
            simulate_power(
                TripleDifference(),
                n_units=80,
                n_periods=6,
                treatment_period=3,
                treatment_fraction=0.5,
                n_simulations=5,
                seed=42,
                progress=False,
            )

    def test_ddd_panel_no_warn_with_cluster(self):
        """No warning on the panel path with cluster='unit' and a balanced split."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            simulate_power(
                TripleDifference(cluster="unit"),
                n_units=80,
                n_periods=6,
                treatment_period=3,
                treatment_fraction=0.5,
                n_simulations=2,
                seed=42,
                progress=False,
            )

    def test_ddd_panel_rejects_n_per_cell(self):
        """n_per_cell is cross-sectional-only; the panel path rejects it clearly."""
        with pytest.raises(ValueError, match="n_per_cell"):
            simulate_power(
                TripleDifference(cluster="unit"),
                n_units=80,
                n_periods=6,
                treatment_period=3,
                data_generator_kwargs=dict(n_per_cell=10),
                n_simulations=2,
                seed=42,
                progress=False,
            )

    @pytest.mark.slow
    def test_ddd_panel_mde(self):
        """simulate_mde routes to the panel DGP for n_periods>2 (effective_n_units=None)."""
        result = simulate_mde(
            TripleDifference(cluster="unit"),
            n_units=80,
            n_periods=6,
            treatment_period=3,
            n_simulations=5,
            effect_range=(0.5, 5.0),
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationMDEResults)
        assert result.mde > 0
        assert result.effective_n_units is None

    @pytest.mark.slow
    def test_ddd_panel_sample_size(self):
        """simulate_sample_size uses a continuous (step-1) search on the panel path."""
        result = simulate_sample_size(
            TripleDifference(cluster="unit"),
            n_periods=6,
            treatment_period=3,
            treatment_effect=1.0,
            n_simulations=10,
            n_range=(20, 160),
            seed=3,
            progress=False,
        )
        assert isinstance(result, SimulationSampleSizeResults)
        assert result.required_n > 0
        # Panel path is NOT snapped to the cross-sectional multiple-of-8 grid:
        # the bisection must be able to explore non-multiples of 8.
        assert result.search_path
        assert any(
            int(step["n_units"]) % 8 != 0 for step in result.search_path
        ), "panel sample-size search should explore non-multiples of 8 (step-1 grid)"

    @pytest.mark.slow
    def test_ddd_panel_sample_size_unbalanced_split(self):
        """Unbalanced group_frac/partition_frac override raises the panel floor so
        the search never probes an infeasible (empty-cell) n."""
        result = simulate_sample_size(
            TripleDifference(cluster="unit"),
            n_periods=6,
            treatment_period=3,
            treatment_effect=2.0,
            n_simulations=8,
            seed=1,
            progress=False,
            data_generator_kwargs={"group_frac": 0.1, "partition_frac": 0.1},
        )
        assert isinstance(result, SimulationSampleSizeResults)
        assert result.required_n > 0
        # Every probed n must populate all 4 (group, partition) cells (>= the
        # split-aware viable floor); none should hit the infeasible n=16 default.
        viable_floor = _ddd_panel_viable_min_n(0.1, 0.1)
        assert viable_floor > 16  # skewed split needs more than the balanced floor
        assert all(int(step["n_units"]) >= viable_floor for step in result.search_path)

    def test_ddd_panel_sample_size_low_n_range_raises(self):
        """An n_range whose upper bound is below the split-aware viable floor raises clearly."""
        with pytest.raises(ValueError, match="below the minimum panel-DDD"):
            simulate_sample_size(
                TripleDifference(cluster="unit"),
                n_periods=6,
                treatment_period=3,
                n_range=(8, 20),
                n_simulations=2,
                seed=1,
                progress=False,
                data_generator_kwargs={"group_frac": 0.1, "partition_frac": 0.1},
            )

    def test_ddd_panel_viable_min_n_validates_split(self):
        """The viable-floor helper rejects out-of-range fractions with the DGP's
        clear message (not a misleading n_range/bracketing error)."""
        with pytest.raises(ValueError, match=r"group_frac must be in \(0, 1\)"):
            _ddd_panel_viable_min_n(0.0, 0.5)
        with pytest.raises(ValueError, match=r"partition_frac must be in \(0, 1\)"):
            _ddd_panel_viable_min_n(0.5, 1.0)

    @pytest.mark.slow
    def test_ddd_mde(self):
        """simulate_mde works for TripleDifference."""
        result = simulate_mde(
            TripleDifference(),
            n_units=80,
            n_periods=2,
            treatment_period=1,
            n_simulations=5,
            effect_range=(0.5, 5.0),
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationMDEResults)
        assert result.mde > 0
        assert result.effective_n_units is None

    @pytest.mark.slow
    def test_ddd_mde_effective_n(self):
        """simulate_mde reports effective_n_units for non-aligned n_units."""
        with pytest.warns(UserWarning, match="effective sample size is 64"):
            result = simulate_mde(
                TripleDifference(),
                n_units=65,
                n_periods=2,
                treatment_period=1,
                n_simulations=5,
                effect_range=(0.5, 5.0),
                seed=42,
                progress=False,
            )
        assert result.effective_n_units == 64
        assert result.to_dict()["effective_n_units"] == 64

    @pytest.mark.slow
    def test_ddd_sample_size(self):
        """simulate_sample_size works for TripleDifference."""
        result = simulate_sample_size(
            TripleDifference(),
            n_periods=2,
            treatment_period=1,
            n_simulations=5,
            n_range=(64, 200),
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationSampleSizeResults)
        assert result.required_n > 0

    @pytest.mark.slow
    def test_ddd_sample_size_grid_aligned(self):
        """simulate_sample_size returns grid-aligned required_n for DDD."""
        result = simulate_sample_size(
            TripleDifference(),
            n_periods=2,
            treatment_period=1,
            n_simulations=5,
            n_range=(64, 200),
            seed=42,
            progress=False,
        )
        assert (
            result.required_n % 8 == 0
        ), f"DDD required_n={result.required_n} is not a multiple of 8"

    @pytest.mark.slow
    def test_ddd_sample_size_low_range(self):
        """DDD sample-size search with low n_range stays within bracket."""
        result = simulate_sample_size(
            TripleDifference(),
            n_periods=2,
            treatment_period=1,
            treatment_effect=0.5,
            sigma=5.0,
            n_simulations=5,
            n_range=(16, 56),
            seed=42,
            progress=False,
        )
        assert (
            result.required_n % 8 == 0
        ), f"DDD required_n={result.required_n} is not a multiple of 8"
        assert (
            16 <= result.required_n <= 56
        ), f"DDD required_n={result.required_n} outside requested bracket [16, 56]"
        assert (
            len(result.search_path) > 2
        ), f"Bisection should explore >2 points, got {len(result.search_path)}"

    @pytest.mark.slow
    def test_trop(self):
        result = simulate_power(
            TROP(),
            n_units=50,
            n_periods=6,
            treatment_period=3,
            treatment_fraction=0.3,
            n_simulations=10,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "TROP")

    @pytest.mark.slow
    def test_synthetic_did(self):
        result = simulate_power(
            SyntheticDiD(),
            n_units=50,
            n_periods=6,
            treatment_period=3,
            treatment_fraction=0.3,
            n_simulations=10,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "SyntheticDiD")

    def test_sdid_placebo_rejects_high_fraction(self):
        """SyntheticDiD placebo variance raises when n_control <= n_treated."""
        with pytest.raises(ValueError, match="placebo variance requires more control"):
            simulate_power(
                SyntheticDiD(),
                treatment_fraction=0.5,
                n_simulations=5,
                seed=42,
                progress=False,
            )

    @pytest.mark.slow
    def test_sdid_placebo_boundary_fraction(self):
        """treatment_fraction=0.49 with 50 units gives n_control=26 > n_treated=24."""
        result = simulate_power(
            SyntheticDiD(),
            treatment_fraction=0.49,
            n_units=50,
            n_periods=6,
            treatment_period=3,
            n_simulations=5,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "SyntheticDiD")

    @pytest.mark.slow
    def test_sdid_bootstrap_allows_high_fraction(self):
        """Bootstrap variance method bypasses the placebo constraint."""
        result = simulate_power(
            SyntheticDiD(variance_method="bootstrap"),
            treatment_fraction=0.5,
            n_units=50,
            n_periods=6,
            treatment_period=3,
            n_simulations=5,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "SyntheticDiD")
        assert result.power >= 0

    def test_sdid_mde_rejects_high_fraction(self):
        """simulate_mde raises for SyntheticDiD placebo with high treatment_fraction."""
        with pytest.raises(ValueError, match="placebo variance requires more control"):
            simulate_mde(
                SyntheticDiD(),
                treatment_fraction=0.5,
                n_simulations=5,
                seed=42,
                progress=False,
            )

    def test_sdid_sample_size_rejects_high_fraction(self):
        """simulate_sample_size raises for SyntheticDiD placebo with high fraction."""
        with pytest.raises(ValueError, match="placebo variance requires more control"):
            simulate_sample_size(
                SyntheticDiD(),
                treatment_fraction=0.5,
                n_simulations=5,
                seed=42,
                progress=False,
            )

    def test_sdid_placebo_rejects_n_treated_override(self):
        """SDID placebo raises when data_generator_kwargs overrides n_treated."""
        with pytest.raises(ValueError, match="placebo variance requires more control"):
            simulate_power(
                SyntheticDiD(),
                n_units=50,
                treatment_fraction=0.3,
                data_generator_kwargs=dict(n_treated=30),
                n_simulations=5,
                seed=42,
                progress=False,
            )

    def test_sdid_mde_rejects_n_treated_override(self):
        """simulate_mde raises when kwargs override makes n_control <= n_treated."""
        with pytest.raises(ValueError, match="placebo variance requires more control"):
            simulate_mde(
                SyntheticDiD(),
                n_units=50,
                treatment_fraction=0.3,
                data_generator_kwargs=dict(n_treated=30),
                n_simulations=5,
                seed=42,
                progress=False,
            )

    def test_sdid_sample_size_rejects_n_treated_override(self):
        """simulate_sample_size raises when kwargs override is infeasible."""
        with pytest.raises(ValueError, match="placebo variance requires more control"):
            simulate_sample_size(
                SyntheticDiD(),
                treatment_fraction=0.3,
                data_generator_kwargs=dict(n_treated=30),
                n_range=(50, 100),
                n_simulations=5,
                seed=42,
                progress=False,
            )

    @pytest.mark.slow
    def test_sdid_mde(self):
        """simulate_mde works for SyntheticDiD with valid treatment_fraction."""
        result = simulate_mde(
            SyntheticDiD(),
            treatment_fraction=0.3,
            n_units=50,
            n_periods=6,
            treatment_period=3,
            n_simulations=5,
            effect_range=(0.5, 3.0),
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationMDEResults)
        assert result.mde > 0

    @pytest.mark.slow
    def test_sdid_sample_size(self):
        """simulate_sample_size works for SyntheticDiD with valid fraction."""
        result = simulate_sample_size(
            SyntheticDiD(),
            treatment_fraction=0.3,
            n_periods=6,
            treatment_period=3,
            n_simulations=5,
            n_range=(30, 80),
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationSampleSizeResults)
        assert result.required_n > 0

    @pytest.mark.slow
    def test_twfe(self):
        result = simulate_power(
            TwoWayFixedEffects(),
            n_simulations=5,
            seed=42,
            progress=False,
        )
        self._assert_valid_result(result, "TwoWayFixedEffects")

    @pytest.mark.slow
    def test_twfe_mde(self):
        result = simulate_mde(
            TwoWayFixedEffects(),
            n_simulations=5,
            effect_range=(0.5, 5.0),
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationMDEResults)
        assert result.mde > 0

    @pytest.mark.slow
    def test_twfe_sample_size(self):
        result = simulate_sample_size(
            TwoWayFixedEffects(),
            n_simulations=5,
            n_range=(20, 100),
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationSampleSizeResults)
        assert result.required_n > 0

    @pytest.mark.slow
    def test_custom_fallback_unregistered_estimator(self):
        """Unregistered estimator works with custom data_generator and estimator_kwargs."""

        class _UnregisteredEstimator:
            """Unregistered wrapper for testing custom fallback."""

            def __init__(self):
                self._inner = DifferenceInDifferences()

            def fit(self, data, **kwargs):
                return self._inner.fit(data, **kwargs)

        result = simulate_power(
            _UnregisteredEstimator(),
            data_generator=generate_did_data,
            estimator_kwargs=dict(outcome="outcome", treatment="treated", post="post"),
            n_simulations=5,
            seed=42,
            progress=False,
        )
        assert 0 <= result.power <= 1
        assert result.n_simulations > 0

    def test_custom_fallback_missing_kwargs_raises(self):
        """Unregistered estimator with no estimator_kwargs fails on fit."""

        class _UnregisteredEstimator:
            def __init__(self):
                self._inner = DifferenceInDifferences()

            def fit(self, data, **kwargs):
                return self._inner.fit(data, **kwargs)

        with pytest.raises((ValueError, TypeError, RuntimeError)):
            simulate_power(
                _UnregisteredEstimator(),
                data_generator=generate_did_data,
                n_simulations=5,
                seed=42,
                progress=False,
            )

    @pytest.mark.slow
    def test_custom_result_extractor(self):
        """Custom result_extractor works for unregistered estimator."""

        class _UnregisteredEstimator:
            def __init__(self):
                self._inner = DifferenceInDifferences()

            def fit(self, data, **kwargs):
                return self._inner.fit(data, **kwargs)

        def _custom_extractor(result):
            return (result.att, result.se, result.p_value, result.conf_int)

        result = simulate_power(
            _UnregisteredEstimator(),
            data_generator=generate_did_data,
            estimator_kwargs=dict(outcome="outcome", treatment="treated", post="post"),
            result_extractor=_custom_extractor,
            n_simulations=5,
            seed=42,
            progress=False,
        )
        assert 0 <= result.power <= 1
        assert result.n_simulations > 0

    def test_custom_fallback_avg_only_result_raises_naming_profile(self):
        """4.0 cut: the generic fallback reads the canonical flat
        ``att/se/p_value/conf_int`` names. A custom result exposing only
        the removed ``avg_*`` names must raise ``TypeError`` that names
        ``_EstimatorProfile`` (and the ``result_extractor=`` escape hatch)
        rather than being silently skipped as a failed simulation."""
        from types import SimpleNamespace

        class _AvgOnlyEstimator:
            def __init__(self):
                self._inner = DifferenceInDifferences()

            def fit(self, data, **kwargs):
                r = self._inner.fit(data, **kwargs)
                return SimpleNamespace(
                    avg_att=r.att, avg_se=r.se, avg_p_value=r.p_value, avg_conf_int=r.conf_int
                )

        with pytest.raises(TypeError, match="_EstimatorProfile") as excinfo:
            simulate_power(
                _AvgOnlyEstimator(),
                data_generator=generate_did_data,
                estimator_kwargs=dict(outcome="outcome", treatment="treated", post="post"),
                n_simulations=2,
                seed=42,
                progress=False,
            )
        msg = str(excinfo.value)
        assert "result_extractor" in msg
        for name in ("att", "se", "p_value", "conf_int"):
            assert name in msg

    def test_custom_fallback_flat_result_still_works(self):
        """A custom result exposing the flat ``att/se/p_value/conf_int``
        names goes through the generic fallback without a profile."""
        from types import SimpleNamespace

        class _FlatEstimator:
            def __init__(self):
                self._inner = DifferenceInDifferences()

            def fit(self, data, **kwargs):
                r = self._inner.fit(data, **kwargs)
                return SimpleNamespace(att=r.att, se=r.se, p_value=r.p_value, conf_int=r.conf_int)

        result = simulate_power(
            _FlatEstimator(),
            data_generator=generate_did_data,
            estimator_kwargs=dict(outcome="outcome", treatment="treated", post="post"),
            n_simulations=3,
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationPowerResults)
        assert 0 <= result.power <= 1
        assert result.n_simulations == 3
        assert np.isfinite(result.mean_estimate)

    def test_custom_fallback_avg_only_result_with_explicit_extractor(self):
        """The ``result_extractor=`` escape hatch reads any result shape,
        including the removed ``avg_*`` names, bypassing the TypeError."""
        from types import SimpleNamespace

        class _AvgOnlyEstimator:
            def __init__(self):
                self._inner = DifferenceInDifferences()

            def fit(self, data, **kwargs):
                r = self._inner.fit(data, **kwargs)
                return SimpleNamespace(
                    avg_att=r.att, avg_se=r.se, avg_p_value=r.p_value, avg_conf_int=r.conf_int
                )

        def _avg_extractor(result):
            return (result.avg_att, result.avg_se, result.avg_p_value, result.avg_conf_int)

        result = simulate_power(
            _AvgOnlyEstimator(),
            data_generator=generate_did_data,
            estimator_kwargs=dict(outcome="outcome", treatment="treated", post="post"),
            result_extractor=_avg_extractor,
            n_simulations=3,
            seed=42,
            progress=False,
        )
        assert 0 <= result.power <= 1
        assert result.n_simulations == 3
        assert np.isfinite(result.mean_estimate)

    @pytest.mark.slow
    def test_custom_result_extractor_mde_forwarding(self):
        """result_extractor forwards correctly through simulate_mde."""

        class _UnregisteredEstimator:
            def __init__(self):
                self._inner = DifferenceInDifferences()

            def fit(self, data, **kwargs):
                return self._inner.fit(data, **kwargs)

        def _custom_extractor(result):
            return (result.att, result.se, result.p_value, result.conf_int)

        result = simulate_mde(
            _UnregisteredEstimator(),
            data_generator=generate_did_data,
            estimator_kwargs=dict(outcome="outcome", treatment="treated", post="post"),
            result_extractor=_custom_extractor,
            n_simulations=5,
            effect_range=(0.5, 5.0),
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationMDEResults)
        assert result.mde > 0

    # -- Staggered DGP compatibility warnings --

    def test_staggered_dgp_warns_not_yet_treated(self):
        """Auto DGP warns when CS has control_group='not_yet_treated'."""
        with pytest.warns(UserWarning, match="not_yet_treated"):
            simulate_power(
                CallawaySantAnna(control_group="not_yet_treated"),
                n_simulations=3,
                seed=42,
                progress=False,
            )

    def test_staggered_dgp_warns_anticipation(self):
        """Auto DGP warns when staggered estimator has anticipation > 0."""
        with pytest.warns(UserWarning, match="anticipation=1"):
            simulate_power(
                CallawaySantAnna(anticipation=1),
                n_simulations=3,
                seed=42,
                progress=False,
            )

    def test_staggered_dgp_warns_strict_clean_control(self):
        """Auto DGP warns when StackedDiD has clean_control='strict'."""
        with pytest.warns(UserWarning, match="strict"):
            simulate_power(
                StackedDiD(control_group="strict"),
                n_simulations=3,
                seed=42,
                progress=False,
            )

    def test_staggered_dgp_no_warn_custom_dgp_bypasses_check(self):
        """Custom data_generator bypasses DGP compat check entirely."""
        from diff_diff.prep import generate_staggered_data

        def _custom_staggered(**kwargs):
            # Adapt simulate_power's standard kwargs to generate_staggered_data
            return generate_staggered_data(
                n_units=kwargs["n_units"],
                n_periods=kwargs["n_periods"],
                treatment_effect=kwargs["treatment_effect"],
                cohort_periods=[2, 4],
                never_treated_frac=0.0,
                noise_sd=kwargs["noise_sd"],
                seed=kwargs["seed"],
            )

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            # Skip warning is expected for not_yet_treated (some cells non-estimable)
            warnings.filterwarnings("ignore", message=".*could not be estimated.*")
            simulate_power(
                CallawaySantAnna(control_group="not_yet_treated"),
                data_generator=_custom_staggered,
                n_periods=6,
                treatment_period=3,
                estimator_kwargs=dict(
                    outcome="outcome",
                    unit="unit",
                    time="period",
                    first_treat="first_treat",
                ),
                n_simulations=3,
                seed=42,
                progress=False,
            )

    def test_staggered_dgp_no_warn_with_dgp_kwargs_override(self):
        """data_generator_kwargs with cohort_periods suppresses warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            # Skip warning is expected for not_yet_treated (some cells non-estimable)
            warnings.filterwarnings("ignore", message=".*could not be estimated.*")
            result = simulate_power(
                CallawaySantAnna(control_group="not_yet_treated"),
                n_periods=6,
                treatment_period=3,
                data_generator_kwargs=dict(cohort_periods=[2, 4], never_treated_frac=0.0),
                n_simulations=3,
                seed=42,
                progress=False,
            )
        assert 0 <= result.power <= 1

    @pytest.mark.slow
    def test_cs_not_yet_treated_with_matching_dgp(self):
        """CS with control_group='not_yet_treated' and multi-cohort DGP."""
        result = simulate_power(
            CallawaySantAnna(control_group="not_yet_treated"),
            n_units=60,
            n_periods=6,
            treatment_period=3,
            data_generator_kwargs=dict(cohort_periods=[2, 4], never_treated_frac=0.0),
            n_simulations=10,
            seed=42,
            progress=False,
        )
        assert 0 <= result.power <= 1
        assert result.n_simulations > 0

    @pytest.mark.slow
    def test_stacked_did_strict_with_matching_dgp(self):
        """StackedDiD with clean_control='strict' and multi-cohort DGP."""
        result = simulate_power(
            StackedDiD(control_group="strict", kappa_pre=1, kappa_post=1),
            n_units=80,
            n_periods=8,
            treatment_period=4,
            data_generator_kwargs=dict(cohort_periods=[3, 5]),
            n_simulations=10,
            seed=42,
            progress=False,
        )
        assert 0 <= result.power <= 1
        assert result.n_simulations > 0


# ---------------------------------------------------------------------------
# simulate_mde tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["DifferenceInDifferences", "TwoWayFixedEffects"])
class TestStaticConleyCalendar:
    """A static Conley fit needs the generator's calendar in ``estimator_kwargs``."""

    KW = dict(n_simulations=4, progress=False, seed=1)

    @staticmethod
    def _generator(rename=None):
        from diff_diff.prep import generate_did_data

        def generate(**kwargs):
            df = generate_did_data(**kwargs)
            xy = np.random.default_rng(0).uniform(0, 100, (int(df["unit"].max()) + 1, 2))
            df["a"], df["b"] = xy[df["unit"], 0], xy[df["unit"], 1]
            return df.rename(columns=rename or {})

        return generate

    @staticmethod
    def _est(name):
        import diff_diff

        return getattr(diff_diff, name)(
            vcov_type="conley",
            conley_coords=("a", "b"),
            conley_cutoff_km=40.0,
            conley_metric="euclidean",
            conley_lag_cutoff=1,
        )

    def test_calendar_in_estimator_kwargs_reaches_the_fit(self, name):
        kw = dict(data_generator=self._generator(), n_units=40, n_periods=4, **self.KW)
        kw["treatment_period"] = 2
        by_period, by_post = (
            simulate_power(self._est(name), estimator_kwargs={"unit": "unit", "time": time}, **kw)
            for time in ("period", "post")
        )
        assert by_period.n_simulation_failures == 0
        # The post column as calendar pools the periods, so its SE differs.
        assert by_post.mean_se != pytest.approx(by_period.mean_se, rel=1e-3)

    def test_two_periods_need_no_calendar(self, name):
        """A column of the generator called ``period`` is not taken for the calendar."""

        def generate(**kwargs):
            df = self._generator({"period": "wave"})(**kwargs)
            return df.assign(period=df["wave"] + 2 * (df["unit"] % 2))

        kw = dict(data_generator=generate, n_units=40, n_periods=2, treatment_period=1, **self.KW)
        run = simulate_power(self._est(name), estimator_kwargs={"unit": "unit"}, **kw)
        by_wave = simulate_power(
            self._est(name), estimator_kwargs={"unit": "unit", "time": "wave"}, **kw
        )
        assert run.mean_se == by_wave.mean_se

    def test_without_a_calendar_the_error_says_what_is_missing(self, name):
        with pytest.warns(UserWarning, match="simulations"):
            with pytest.raises(RuntimeError, match="Last error: ValueError: .*needs the calendar"):
                simulate_power(
                    self._est(name),
                    data_generator=self._generator(),
                    estimator_kwargs={"unit": "unit"},
                    n_units=40,
                    **self.KW,
                )

    def test_mde_and_sample_size(self, name):
        kw = dict(
            data_generator=self._generator(),
            estimator_kwargs={"unit": "unit", "time": "period"},
            **self.KW,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mde = simulate_mde(self._est(name), n_units=40, max_steps=3, **kw)
            size = simulate_sample_size(
                self._est(name), treatment_effect=5.0, n_range=(20, 60), max_steps=3, **kw
            )
        assert mde.mde > 0
        assert 20 <= size.required_n <= 60


class TestSimulateMDE:
    """Tests for simulate_mde function."""

    def test_basic_mde(self):
        """MDE found for DiD, power at MDE close to target."""
        result = simulate_mde(
            DifferenceInDifferences(),
            n_units=100,
            sigma=1.0,
            n_simulations=50,
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationMDEResults)
        assert result.mde > 0
        assert result.power_at_mde >= result.target_power - 0.10

    def test_result_methods(self):
        """summary(), to_dict(), to_dataframe() work."""
        result = simulate_mde(
            DifferenceInDifferences(),
            n_simulations=30,
            seed=42,
            progress=False,
        )
        summary = result.summary()
        assert "MDE" in summary or "Minimum" in summary

        d = result.to_dict()
        assert "mde" in d
        assert "estimator_name" in d

        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_monotonicity_in_search_path(self):
        """The search path records plausible effect_size / power pairs."""
        result = simulate_mde(
            DifferenceInDifferences(),
            n_simulations=50,
            seed=42,
            progress=False,
        )
        assert len(result.search_path) > 0
        for step in result.search_path:
            assert "effect_size" in step
            assert "power" in step
            assert 0 <= step["power"] <= 1

    def test_convergence_within_max_steps(self):
        """Search terminates within max_steps."""
        result = simulate_mde(
            DifferenceInDifferences(),
            n_simulations=30,
            max_steps=10,
            seed=42,
            progress=False,
        )
        # n_steps includes bracketing steps + bisection
        assert result.n_steps <= 25  # generous bound

    def test_custom_data_generator(self):
        """Works with user-provided DGP."""
        from diff_diff.prep import generate_did_data

        result = simulate_mde(
            DifferenceInDifferences(),
            n_simulations=30,
            seed=42,
            progress=False,
            data_generator=generate_did_data,
        )
        assert result.mde > 0

    def test_small_sigma_gives_small_mde(self):
        """Small noise → small MDE."""
        result = simulate_mde(
            DifferenceInDifferences(),
            n_units=100,
            sigma=0.1,
            n_simulations=50,
            seed=42,
            progress=False,
        )
        assert result.mde < 1.0

    def test_large_sigma_gives_large_mde(self):
        """Large noise → large MDE."""
        result = simulate_mde(
            DifferenceInDifferences(),
            n_units=50,
            sigma=10.0,
            n_simulations=50,
            seed=42,
            progress=False,
        )
        assert result.mde > 1.0

    def test_explicit_effect_range(self):
        """Explicit effect_range evaluates endpoints and populates search_path."""
        result = simulate_mde(
            DifferenceInDifferences(),
            n_units=100,
            sigma=1.0,
            n_simulations=30,
            effect_range=(0.5, 5.0),
            seed=42,
            progress=False,
        )
        assert result.mde > 0
        assert result.power_at_mde > 0
        assert len(result.search_path) > 0

    def test_power_never_reaches_target(self):
        """Without an upper bound, mde is the largest tested effect, with its own power."""

        def no_effect(n_units=40, seed=0, **_):
            rng = np.random.default_rng(seed)
            unit, post = np.repeat(np.arange(n_units), 2), np.tile([0, 1], n_units)
            return pd.DataFrame(
                {"y": rng.normal(size=2 * n_units), "treated": unit % 2, "post": post}
            )

        with pytest.warns(UserWarning, match=r"power at effect=512\.0 still below 0\.8"):
            result = simulate_mde(
                DifferenceInDifferences(),
                data_generator=no_effect,
                estimator_kwargs={"outcome": "y", "treatment": "treated", "post": "post"},
                n_simulations=10,
                n_units=40,
                seed=1,
                progress=False,
            )

        assert result.search_path[-1] == {"effect_size": result.mde, "power": result.power_at_mde}
        assert result.mde == 512.0
        assert [s["effect_size"] for s in result.search_path] == [0.0] + [2.0**i for i in range(10)]
        assert result.n_steps == 11

    def test_unbracketed_effect_range_warns(self):
        """Tiny effect_range that cannot bracket target power warns."""
        with pytest.warns(UserWarning, match="not bracketed"):
            simulate_mde(
                DifferenceInDifferences(),
                n_units=50,
                sigma=10.0,
                n_simulations=30,
                effect_range=(0.0, 0.001),
                seed=42,
                progress=False,
            )


# ---------------------------------------------------------------------------
# simulate_sample_size tests
# ---------------------------------------------------------------------------


class TestSimulateSampleSize:
    """Tests for simulate_sample_size function."""

    def test_basic_sample_size(self):
        """Required N found for DiD, power at N close to target."""
        result = simulate_sample_size(
            DifferenceInDifferences(),
            treatment_effect=5.0,
            sigma=1.0,
            n_simulations=50,
            seed=42,
            progress=False,
        )
        assert isinstance(result, SimulationSampleSizeResults)
        assert result.required_n > 0
        assert result.power_at_n >= result.target_power - 0.10

    def test_result_methods(self):
        """summary(), to_dict(), to_dataframe() work."""
        result = simulate_sample_size(
            DifferenceInDifferences(),
            treatment_effect=5.0,
            n_simulations=30,
            seed=42,
            progress=False,
        )
        summary = result.summary()
        assert "Sample Size" in summary or "Required" in summary

        d = result.to_dict()
        assert "required_n" in d
        assert "estimator_name" in d

        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_monotonicity_in_search_path(self):
        """The search path records plausible n_units / power pairs."""
        result = simulate_sample_size(
            DifferenceInDifferences(),
            treatment_effect=5.0,
            n_simulations=50,
            seed=42,
            progress=False,
        )
        assert len(result.search_path) > 0
        for step in result.search_path:
            assert "n_units" in step
            assert "power" in step
            assert 0 <= step["power"] <= 1

    def test_custom_data_generator(self):
        """Works with user-provided DGP."""
        from diff_diff.prep import generate_did_data

        result = simulate_sample_size(
            DifferenceInDifferences(),
            treatment_effect=5.0,
            n_simulations=30,
            seed=42,
            progress=False,
            data_generator=generate_did_data,
        )
        assert result.required_n > 0

    def test_large_effect_gives_small_n(self):
        """Large effect → small N."""
        result = simulate_sample_size(
            DifferenceInDifferences(),
            treatment_effect=20.0,
            sigma=1.0,
            n_simulations=50,
            seed=42,
            progress=False,
        )
        assert result.required_n <= 100

    def test_small_effect_gives_large_n(self):
        """Small effect → large N."""
        result = simulate_sample_size(
            DifferenceInDifferences(),
            treatment_effect=0.5,
            sigma=5.0,
            n_simulations=50,
            seed=42,
            progress=False,
        )
        assert result.required_n >= 50

    def test_explicit_n_range(self):
        """Explicit n_range evaluates endpoints and populates search_path."""
        result = simulate_sample_size(
            DifferenceInDifferences(),
            treatment_effect=5.0,
            sigma=1.0,
            n_simulations=30,
            n_range=(20, 200),
            seed=42,
            progress=False,
        )
        assert result.required_n > 0
        assert result.power_at_n > 0
        assert len(result.search_path) > 0

    def test_unbracketed_n_range_warns(self):
        """Tiny n_range that cannot bracket target power warns."""
        with pytest.warns(UserWarning, match="not bracketed"):
            simulate_sample_size(
                DifferenceInDifferences(),
                treatment_effect=0.01,
                sigma=10.0,
                n_simulations=30,
                n_range=(20, 22),
                seed=42,
                progress=False,
            )

    def test_lo_already_sufficient_explicit(self):
        """When lo already meets power, return lo immediately with warning."""
        with pytest.warns(UserWarning, match="Lower bound already achieves"):
            result = simulate_sample_size(
                DifferenceInDifferences(),
                treatment_effect=50.0,
                sigma=0.1,
                n_simulations=50,
                n_range=(20, 200),
                seed=42,
                progress=False,
            )
        assert result.required_n == 20
        assert result.power_at_n >= 0.80

    def test_lo_already_sufficient_auto(self):
        """Auto-bracket searches downward when floor already achieves power."""
        with pytest.warns(UserWarning, match="Could not find a smaller N"):
            result = simulate_sample_size(
                DifferenceInDifferences(),
                treatment_effect=50.0,
                sigma=0.1,
                n_simulations=50,
                seed=42,
                progress=False,
            )
        # Effect is so large even abs_min=4 achieves power
        assert result.required_n <= 20
        assert result.power_at_n >= 0.80

    @pytest.mark.slow
    def test_sample_size_searches_below_floor(self):
        """Large effect → downward search finds required_n below registry floor."""
        result = simulate_sample_size(
            DifferenceInDifferences(),
            treatment_effect=50.0,
            sigma=1.0,
            n_simulations=5,
            seed=42,
            progress=False,
        )
        # min_n for DiD is 20; huge effect should find smaller N
        assert result.required_n < 20

    def test_reject_n_per_cell_in_ddd_sample_size(self):
        """n_per_cell override in simulate_sample_size raises for DDD."""
        with pytest.raises(ValueError, match="n_per_cell"):
            simulate_sample_size(
                TripleDifference(),
                treatment_effect=5.0,
                n_simulations=2,
                seed=42,
                progress=False,
                data_generator_kwargs={"n_per_cell": 10},
            )


class TestDGPKeyCollisions:
    """Verify registry-path DGP key collision detection."""

    def test_reject_treatment_effect_collision(self):
        """treatment_effect in data_generator_kwargs raises ValueError."""
        with pytest.raises(ValueError, match="conflict"):
            simulate_power(
                DifferenceInDifferences(),
                n_simulations=2,
                seed=42,
                progress=False,
                data_generator_kwargs={"treatment_effect": 99},
            )

    def test_reject_noise_sd_collision(self):
        """noise_sd in data_generator_kwargs raises ValueError."""
        with pytest.raises(ValueError, match="conflict"):
            simulate_power(
                DifferenceInDifferences(),
                n_simulations=2,
                seed=42,
                progress=False,
                data_generator_kwargs={"noise_sd": 5.0},
            )

    def test_allow_cohort_periods_override(self):
        """cohort_periods is not a protected key — no collision."""
        # Should not raise
        simulate_power(
            CallawaySantAnna(),
            n_units=60,
            n_periods=6,
            treatment_period=3,
            n_simulations=2,
            seed=42,
            progress=False,
            data_generator_kwargs={"cohort_periods": [2, 4]},
        )

    def test_allow_n_per_cell_override(self):
        """n_per_cell is not a protected key — no collision for cross-sectional DDD."""
        # Should not raise (n_per_cell is in the cross-sectional DDD builder
        # output but not in _PROTECTED_DGP_KEYS, so 3-way intersection is empty).
        # n_periods=2 pins the cross-sectional path; on the panel path
        # (n_periods > 2) n_per_cell is rejected (see test_ddd_panel_rejects_n_per_cell).
        simulate_power(
            TripleDifference(),
            n_periods=2,
            treatment_period=1,
            n_simulations=2,
            seed=42,
            progress=False,
            data_generator_kwargs={"n_per_cell": 15},
        )

    def test_reject_n_pre_collision_sdid(self):
        """n_pre in data_generator_kwargs raises for SyntheticDiD (factor DGP)."""
        with pytest.raises(ValueError, match="conflict"):
            simulate_power(
                SyntheticDiD(variance_method="bootstrap"),
                n_simulations=2,
                seed=42,
                progress=False,
                data_generator_kwargs={"n_pre": 1},
            )

    def test_reject_n_post_collision_trop(self):
        """n_post in data_generator_kwargs raises for TROP (factor DGP)."""
        with pytest.raises(ValueError, match="conflict"):
            simulate_power(
                TROP(),
                n_simulations=2,
                seed=42,
                progress=False,
                data_generator_kwargs={"n_post": 5},
            )

    def test_n_pre_not_rejected_for_basic_did(self):
        """n_pre passes collision guard for basic DiD (not a derived key there).

        Basic DGP doesn't return n_pre, so 3-way intersection is empty.
        generate_did_data rejects n_pre (not a valid param), proving the
        collision guard did NOT fire (would have raised ValueError("conflict")).
        """
        with pytest.raises(TypeError, match="n_pre"):
            simulate_power(
                DifferenceInDifferences(),
                n_simulations=2,
                seed=42,
                progress=False,
                data_generator_kwargs={"n_pre": 1},
            )

    def test_collision_skipped_for_custom_dgp(self):
        """Custom data_generator bypasses collision check entirely."""
        # unit_fe_sd is accepted by generate_did_data; collision check is
        # skipped because a custom data_generator is provided.
        simulate_power(
            DifferenceInDifferences(),
            n_simulations=2,
            seed=42,
            progress=False,
            data_generator=generate_did_data,
            data_generator_kwargs={"unit_fe_sd": 3.0},
        )


class TestStaggeredSingleCohort:
    """Verify staggered DGP compat check handles single-cohort overrides."""

    def test_staggered_single_cohort_still_warns(self):
        """CS with cohort_periods=[2] still warns — single cohort."""
        with pytest.warns(UserWarning, match="DGP mismatch"):
            simulate_power(
                CallawaySantAnna(control_group="not_yet_treated"),
                n_units=60,
                n_periods=6,
                treatment_period=3,
                n_simulations=2,
                seed=42,
                progress=False,
                data_generator_kwargs={"cohort_periods": [2]},
            )

    def test_staggered_multi_cohort_no_warn(self):
        """CS with cohort_periods=[2, 4] does NOT warn."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # Skip warning is expected for not_yet_treated (some cells non-estimable)
            warnings.filterwarnings("ignore", message=".*could not be estimated.*")
            simulate_power(
                CallawaySantAnna(control_group="not_yet_treated"),
                n_units=60,
                n_periods=6,
                treatment_period=3,
                n_simulations=2,
                seed=42,
                progress=False,
                data_generator_kwargs={
                    "cohort_periods": [2, 4],
                    "never_treated_frac": 0.0,
                },
            )

    def test_stacked_strict_single_cohort_warns(self):
        """StackedDiD clean_control='strict' with cohort_periods=[2] warns."""
        with pytest.warns(UserWarning, match="DGP mismatch"):
            simulate_power(
                StackedDiD(control_group="strict"),
                n_units=60,
                n_periods=6,
                treatment_period=3,
                n_simulations=2,
                seed=42,
                progress=False,
                data_generator_kwargs={"cohort_periods": [2]},
            )


class TestSDIDPlaceboCustomDGP:
    """Verify SyntheticDiD placebo feasibility check on custom-DGP path."""

    @staticmethod
    def _factor_dgp_wrapper(
        n_units=100,
        n_periods=4,
        treatment_effect=5.0,
        treatment_fraction=0.5,
        treatment_period=2,
        noise_sd=1.0,
        seed=None,
        **kwargs,
    ):
        from diff_diff.prep_dgp import generate_factor_data

        n_treated = max(1, int(n_units * treatment_fraction))
        n_pre = treatment_period
        n_post = n_periods - treatment_period
        return generate_factor_data(
            n_units=n_units,
            n_treated=n_treated,
            n_pre=n_pre,
            n_post=n_post,
            treatment_effect=treatment_effect,
            noise_sd=noise_sd,
            seed=seed,
        )

    def test_sdid_placebo_custom_dgp_power_raises(self):
        """simulate_power raises ValueError for infeasible placebo design."""
        with pytest.raises(ValueError, match="placebo"):
            simulate_power(
                SyntheticDiD(),
                data_generator=self._factor_dgp_wrapper,
                n_units=100,
                n_periods=4,
                treatment_fraction=0.6,
                treatment_period=2,
                n_simulations=2,
                seed=42,
                progress=False,
            )

    def test_sdid_placebo_custom_dgp_mde_raises(self):
        """simulate_mde raises ValueError for infeasible placebo design."""
        with pytest.raises(ValueError, match="placebo"):
            simulate_mde(
                SyntheticDiD(),
                data_generator=self._factor_dgp_wrapper,
                n_units=100,
                n_periods=4,
                treatment_fraction=0.6,
                treatment_period=2,
                n_simulations=2,
                seed=42,
                progress=False,
            )

    def test_sdid_placebo_custom_dgp_sample_size_raises(self):
        """simulate_sample_size raises ValueError for infeasible placebo design."""
        with pytest.raises(ValueError, match="placebo"):
            simulate_sample_size(
                SyntheticDiD(),
                data_generator=self._factor_dgp_wrapper,
                n_periods=4,
                treatment_fraction=0.6,
                treatment_period=2,
                n_simulations=2,
                seed=42,
                progress=False,
            )


# ---------------------------------------------------------------------------
# Survey-aware power tests
# ---------------------------------------------------------------------------

# Small survey config for fast tests
_SURVEY_CFG = SurveyPowerConfig(n_strata=3, psu_per_stratum=4, icc=0.05)
_SIM_KW = dict(n_units=100, n_periods=4, treatment_period=2, sigma=1.0, progress=False)


class TestSurveyPower:
    """Tests for survey-aware power analysis (SurveyPowerConfig + deff)."""

    # -- Simulation path: smoke tests for each estimator group --

    def test_survey_simulate_power_cs(self):
        """CallawaySantAnna with survey_config runs and returns valid power."""
        result = simulate_power(
            CallawaySantAnna(),
            treatment_effect=3.0,
            n_simulations=20,
            seed=42,
            survey_config=_SURVEY_CFG,
            **_SIM_KW,
        )
        assert 0 <= result.power <= 1
        assert result.survey_config is not None
        assert isinstance(result, SimulationPowerResults)

    def test_survey_simulate_power_basic_did(self):
        """DifferenceInDifferences with survey_config produces finite estimates."""
        result = simulate_power(
            DifferenceInDifferences(),
            treatment_effect=3.0,
            n_simulations=20,
            seed=42,
            survey_config=_SURVEY_CFG,
            **_SIM_KW,
        )
        assert 0 <= result.power <= 1
        # Verify non-degenerate: finite mean estimate and SE (not rank-deficient)
        assert np.isfinite(result.mean_estimate)
        assert np.isfinite(result.mean_se)
        assert result.mean_se > 0

    def test_survey_simulate_power_twfe(self):
        """TwoWayFixedEffects with survey_config produces finite estimates."""
        result = simulate_power(
            TwoWayFixedEffects(),
            treatment_effect=3.0,
            n_simulations=20,
            seed=42,
            survey_config=_SURVEY_CFG,
            **_SIM_KW,
        )
        assert 0 <= result.power <= 1
        assert np.isfinite(result.mean_estimate)
        assert np.isfinite(result.mean_se)
        assert result.mean_se > 0

    @pytest.mark.parametrize(
        "estimator_cls",
        [SunAbraham, ImputationDiD, TwoStageDiD, StackedDiD, EfficientDiD],
    )
    def test_survey_staggered_estimators(self, estimator_cls):
        """All staggered estimators work with survey_config."""
        result = simulate_power(
            estimator_cls(),
            treatment_effect=3.0,
            n_simulations=10,
            seed=42,
            survey_config=_SURVEY_CFG,
            **_SIM_KW,
        )
        assert 0 <= result.power <= 1

    # -- Validation: unsupported estimators --

    def test_survey_rejects_trop(self):
        with pytest.raises(ValueError, match="not supported with TROP"):
            simulate_power(TROP(), n_simulations=1, seed=42, survey_config=_SURVEY_CFG, **_SIM_KW)

    def test_survey_rejects_sdid(self):
        with pytest.raises(ValueError, match="not supported with SyntheticDiD"):
            simulate_power(
                SyntheticDiD(),
                n_simulations=1,
                seed=42,
                survey_config=_SURVEY_CFG,
                **_SIM_KW,
            )

    def test_survey_rejects_ddd(self):
        with pytest.raises(ValueError, match="not supported with TripleDifference"):
            simulate_power(
                TripleDifference(),
                n_simulations=1,
                seed=42,
                survey_config=_SURVEY_CFG,
                **_SIM_KW,
            )

    def test_survey_rejects_custom_dgp(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            simulate_power(
                CallawaySantAnna(),
                data_generator=lambda **kw: None,
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                **_SIM_KW,
            )

    # -- Metadata --

    def test_survey_metadata(self):
        """mean_deff and mean_icc_realized populated in results."""
        result = simulate_power(
            CallawaySantAnna(),
            treatment_effect=3.0,
            n_simulations=10,
            seed=42,
            survey_config=_SURVEY_CFG,
            **_SIM_KW,
        )
        assert result.mean_deff is not None
        assert result.mean_deff > 1.0
        assert result.mean_icc_realized is not None
        assert result.mean_icc_realized > 0

    def test_survey_power_curve(self):
        """survey_config works with effect_sizes (power curve)."""
        result = simulate_power(
            CallawaySantAnna(),
            effect_sizes=[1.0, 3.0],
            n_simulations=10,
            seed=42,
            survey_config=_SURVEY_CFG,
            **_SIM_KW,
        )
        assert len(result.powers) == 2
        assert result.powers[1] >= result.powers[0]

    # -- Validation: data_generator_kwargs conflicts --

    def test_survey_data_gen_kwargs_blocked(self):
        """Survey-config-managed keys in data_generator_kwargs raise ValueError."""
        with pytest.raises(ValueError, match="managed by survey_config"):
            simulate_power(
                CallawaySantAnna(),
                data_generator_kwargs={"n_strata": 10},
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                **_SIM_KW,
            )

    def test_survey_data_gen_kwargs_passthrough(self):
        """Allowed keys (unit_fe_sd) pass through."""
        result = simulate_power(
            CallawaySantAnna(),
            treatment_effect=3.0,
            data_generator_kwargs={"unit_fe_sd": 0.5},
            survey_config=_SURVEY_CFG,
            n_simulations=10,
            seed=42,
            **_SIM_KW,
        )
        assert 0 <= result.power <= 1

    def test_survey_treatment_period_validation(self):
        """treatment_period=0 raises with survey_config."""
        with pytest.raises(ValueError, match="treatment_period must be >= 1"):
            simulate_power(
                CallawaySantAnna(),
                treatment_period=0,
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                n_units=100,
                n_periods=4,
                sigma=1.0,
                progress=False,
            )

    # -- simulate_mde and simulate_sample_size --

    def test_survey_mde(self):
        """simulate_mde with survey_config."""
        result = simulate_mde(
            CallawaySantAnna(),
            n_simulations=10,
            max_steps=3,
            seed=42,
            survey_config=_SURVEY_CFG,
            **_SIM_KW,
        )
        assert isinstance(result, SimulationMDEResults)
        assert result.mde > 0
        assert result.survey_config is not None

    def test_survey_sample_size_min_n_floor(self):
        """simulate_sample_size with survey_config respects min_viable_n."""
        cfg = SurveyPowerConfig(n_strata=5, psu_per_stratum=8)
        # Use small effect so bisection needs larger N
        result = simulate_sample_size(
            CallawaySantAnna(),
            treatment_effect=0.5,
            sigma=3.0,
            n_simulations=10,
            max_steps=3,
            seed=42,
            survey_config=cfg,
            n_periods=4,
            treatment_period=2,
            progress=False,
        )
        assert isinstance(result, SimulationSampleSizeResults)
        assert result.required_n >= cfg.min_viable_n
        assert result.survey_config is not None

    def test_survey_sample_size_large_effect_floor(self):
        """Large effect early-return still respects min_viable_n."""
        cfg = SurveyPowerConfig(n_strata=5, psu_per_stratum=8)
        # Large effect - first probe likely achieves target power immediately
        result = simulate_sample_size(
            CallawaySantAnna(),
            treatment_effect=10.0,
            sigma=1.0,
            n_simulations=10,
            max_steps=3,
            seed=42,
            survey_config=cfg,
            n_periods=4,
            treatment_period=2,
            progress=False,
        )
        assert result.required_n >= cfg.min_viable_n  # must be >= 80

    def test_survey_sample_size_large_floor_auto_bracket(self):
        """Auto-bracketing hi respects min_viable_n > 100."""
        cfg = SurveyPowerConfig(n_strata=10, psu_per_stratum=10)
        # min_viable_n = 10 * 10 * 2 = 200, which exceeds default hi=100
        result = simulate_sample_size(
            CallawaySantAnna(),
            treatment_effect=0.5,
            sigma=3.0,
            n_simulations=10,
            max_steps=3,
            seed=42,
            survey_config=cfg,
            n_periods=4,
            treatment_period=2,
            progress=False,
        )
        assert result.required_n >= cfg.min_viable_n  # must be >= 200

    def test_survey_sample_size_explicit_n_range_clamped(self):
        """Explicit n_range below survey floor is clamped to min_viable_n."""
        cfg = SurveyPowerConfig(n_strata=5, psu_per_stratum=8)
        # n_range=(10, 200) but min_viable_n=80, so lo should be clamped to 80
        result = simulate_sample_size(
            CallawaySantAnna(),
            treatment_effect=3.0,
            sigma=1.0,
            n_range=(10, 200),
            n_simulations=10,
            max_steps=3,
            seed=42,
            survey_config=cfg,
            n_periods=4,
            treatment_period=2,
            progress=False,
        )
        assert result.required_n >= cfg.min_viable_n  # must be >= 80

    def test_survey_rejects_heterogeneous_te(self):
        """heterogeneous_te_by_strata=True rejected with simulation power."""
        cfg = SurveyPowerConfig(heterogeneous_te_by_strata=True)
        with pytest.raises(ValueError, match="heterogeneous_te_by_strata"):
            simulate_power(
                CallawaySantAnna(),
                n_simulations=1,
                seed=42,
                survey_config=cfg,
                **_SIM_KW,
            )

    def test_survey_rejects_te_covariate_interaction(self):
        """te_covariate_interaction != 0 rejected (diverges population ATT)."""
        with pytest.raises(ValueError, match="te_covariate_interaction"):
            simulate_power(
                CallawaySantAnna(),
                data_generator_kwargs={
                    "add_covariates": True,
                    "te_covariate_interaction": 1.0,
                },
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                **_SIM_KW,
            )

    def test_survey_rejects_panel_false_for_panel_only(self):
        """panel=False rejected for panel-only estimators (e.g., TWFE)."""
        with pytest.raises(ValueError, match="panel=False.*not supported"):
            simulate_power(
                TwoWayFixedEffects(),
                data_generator_kwargs={"panel": False},
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                **_SIM_KW,
            )

    def test_survey_allows_panel_false_for_cs(self):
        """panel=False allowed for CallawaySantAnna(panel=False) (supports RCS)."""
        result = simulate_power(
            CallawaySantAnna(panel=False),
            treatment_effect=3.0,
            data_generator_kwargs={"panel": False},
            survey_config=_SURVEY_CFG,
            n_simulations=10,
            seed=42,
            **_SIM_KW,
        )
        assert 0 <= result.power <= 1

    def test_survey_rejects_cs_panel_mismatch_dgp_rcs(self):
        """CS(panel=True) + DGP panel=False rejected."""
        with pytest.raises(ValueError, match="CallawaySantAnna.panel=True"):
            simulate_power(
                CallawaySantAnna(),  # panel=True by default
                data_generator_kwargs={"panel": False},
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                **_SIM_KW,
            )

    def test_survey_rejects_cs_panel_mismatch_est_rcs(self):
        """CS(panel=False) + default DGP (panel=True) rejected."""
        with pytest.raises(ValueError, match="panel=False.*requires"):
            simulate_power(
                CallawaySantAnna(panel=False),
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                **_SIM_KW,
            )

    # -- Closed-form deff tests --

    def test_closed_form_deff_default(self):
        """deff=1.0 preserves existing behavior exactly."""
        p1 = compute_power(effect_size=5.0, n_treated=50, n_control=50, sigma=10.0)
        p2 = compute_power(effect_size=5.0, n_treated=50, n_control=50, sigma=10.0, deff=1.0)
        assert p1 == p2

    def test_closed_form_deff_increases_mde(self):
        """deff > 1 increases MDE."""
        mde1 = compute_mde(n_treated=50, n_control=50, sigma=10.0)
        mde2 = compute_mde(n_treated=50, n_control=50, sigma=10.0, deff=2.0)
        assert mde2 > mde1

    def test_closed_form_deff_increases_required_n(self):
        """deff > 1 increases required N."""
        n1 = compute_sample_size(effect_size=5.0, sigma=10.0)
        n2 = compute_sample_size(effect_size=5.0, sigma=10.0, deff=2.0)
        assert n2 > n1

    def test_closed_form_deff_and_rho(self):
        """Both deff and rho can be set simultaneously."""
        pa = PowerAnalysis()
        result = pa.power(
            effect_size=5.0,
            n_treated=50,
            n_control=50,
            sigma=10.0,
            n_pre=2,
            n_post=2,
            rho=0.3,
            deff=2.0,
        )
        assert 0 < result.power < 1
        assert result.deff == 2.0
        assert result.rho == 0.3

    def test_closed_form_deff_in_results(self):
        """deff appears in PowerResults.to_dict()."""
        pa = PowerAnalysis()
        result = pa.power(effect_size=5.0, n_treated=50, n_control=50, sigma=10.0, deff=1.5)
        d = result.to_dict()
        assert "deff" in d
        assert d["deff"] == 1.5

    def test_closed_form_deff_warning(self):
        """deff < 1.0 emits warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            compute_power(effect_size=5.0, n_treated=50, n_control=50, sigma=10.0, deff=0.8)
            assert any("deff=0.8000 < 1.0" in str(x.message) for x in w)

    def test_closed_form_deff_nan(self):
        """deff=NaN raises ValueError."""
        with pytest.raises(ValueError, match="deff must be finite"):
            compute_power(effect_size=5.0, n_treated=50, n_control=50, sigma=10.0, deff=np.nan)

    def test_closed_form_deff_inf(self):
        """deff=inf raises ValueError."""
        with pytest.raises(ValueError, match="deff must be finite"):
            compute_power(effect_size=5.0, n_treated=50, n_control=50, sigma=10.0, deff=np.inf)

    def test_closed_form_deff_invalid(self):
        """deff <= 0 raises ValueError."""
        with pytest.raises(ValueError, match="deff must be finite"):
            compute_power(effect_size=5.0, n_treated=50, n_control=50, sigma=10.0, deff=0.0)

    # -- SurveyPowerConfig validation --

    def test_survey_config_validation_psu(self):
        with pytest.raises(ValueError, match="psu_per_stratum"):
            SurveyPowerConfig(psu_per_stratum=1)

    def test_survey_config_validation_strata(self):
        with pytest.raises(ValueError, match="n_strata"):
            SurveyPowerConfig(n_strata=0)

    def test_survey_config_validation_weight_variation(self):
        with pytest.raises(ValueError, match="weight_variation"):
            SurveyPowerConfig(weight_variation="extreme")

    def test_survey_config_validation_icc(self):
        with pytest.raises(ValueError, match="icc"):
            SurveyPowerConfig(icc=1.5)

    def test_survey_config_validation_fpc(self):
        with pytest.raises(ValueError, match="fpc_per_stratum"):
            SurveyPowerConfig(fpc_per_stratum=3, psu_per_stratum=8)

    def test_survey_config_validation_icc_psu_re_sd_conflict(self):
        with pytest.raises(ValueError, match="icc.*psu_re_sd"):
            SurveyPowerConfig(icc=0.05, psu_re_sd=3.0)

    def test_survey_config_validation_weight_cv_variation_conflict(self):
        with pytest.raises(ValueError, match="weight_cv.*weight_variation"):
            SurveyPowerConfig(weight_cv=0.5, weight_variation="high")

    def test_survey_config_validation_weight_cv_nonfinite(self):
        with pytest.raises(ValueError, match="weight_cv must be finite"):
            SurveyPowerConfig(weight_cv=np.inf)

    def test_survey_config_validation_psu_period_factor_nonfinite(self):
        with pytest.raises(ValueError, match="psu_period_factor must be finite"):
            SurveyPowerConfig(psu_period_factor=np.nan)

    def test_survey_config_validation_psu_period_factor_negative(self):
        with pytest.raises(ValueError, match="psu_period_factor must be finite"):
            SurveyPowerConfig(psu_period_factor=-1.0)

    def test_survey_rejects_estimator_kwargs_survey_design(self):
        """estimator_kwargs cannot contain survey_design when survey_config set."""
        with pytest.raises(ValueError, match="estimator_kwargs.*survey_design"):
            simulate_power(
                CallawaySantAnna(),
                estimator_kwargs={"survey_design": None},
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                **_SIM_KW,
            )

    def test_survey_rejects_not_yet_treated(self):
        """control_group='not_yet_treated' rejected (needs multi-cohort DGP)."""
        with pytest.raises(ValueError, match="not_yet_treated"):
            simulate_power(
                CallawaySantAnna(control_group="not_yet_treated"),
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                **_SIM_KW,
            )

    def test_survey_rejects_last_cohort(self):
        """control_group='last_cohort' rejected (needs multi-cohort DGP)."""
        with pytest.raises(ValueError, match="last_cohort"):
            simulate_power(
                EfficientDiD(control_group="last_cohort"),
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                **_SIM_KW,
            )

    def test_survey_rejects_clean_control_strict(self):
        """control_group='strict' rejected (needs multi-cohort DGP)."""
        with pytest.raises(ValueError, match="control_group='strict'"):
            simulate_power(
                StackedDiD(control_group="strict"),
                survey_config=_SURVEY_CFG,
                n_simulations=1,
                seed=42,
                **_SIM_KW,
            )

    def test_survey_sample_size_rejects_strata_sizes(self):
        """strata_sizes in data_generator_kwargs rejected for sample_size search."""
        with pytest.raises(ValueError, match="strata_sizes.*not supported"):
            simulate_sample_size(
                CallawaySantAnna(),
                treatment_effect=3.0,
                data_generator_kwargs={"strata_sizes": [20, 20, 20]},
                survey_config=SurveyPowerConfig(n_strata=3, psu_per_stratum=4),
                n_simulations=10,
                max_steps=3,
                seed=42,
                n_periods=4,
                treatment_period=2,
                sigma=1.0,
                progress=False,
            )

    def test_survey_config_validation_psu_re_sd_negative(self):
        with pytest.raises(ValueError, match="psu_re_sd"):
            SurveyPowerConfig(psu_re_sd=-1.0)

    def test_survey_config_validation_psu_re_sd_nan(self):
        with pytest.raises(ValueError, match="psu_re_sd"):
            SurveyPowerConfig(psu_re_sd=np.nan)

    def test_survey_config_validation_fpc_nan(self):
        with pytest.raises(ValueError, match="fpc_per_stratum must be finite"):
            SurveyPowerConfig(fpc_per_stratum=np.inf)


# ---------------------------------------------------------------------------
# Finding #28 (axis J, silent-failures audit). `_build_survey_design`
# previously cached the resolved design in ``self._cached_survey_design``
# on first call and never invalidated; mutating ``config.survey_design``
# after ``__init__`` silently returned the stale cache. The fix drops the
# cache — construction is microseconds — so every call reflects live
# state.
# ---------------------------------------------------------------------------


class TestSurveyPowerConfigDesignStaleness:
    def test_mutating_survey_design_after_first_call_picks_up_new(self):
        """Reassigning config.survey_design after initial _build_survey_design
        must be reflected on the next call."""
        from diff_diff.survey import SurveyDesign

        cfg = SurveyPowerConfig()
        first = cfg._build_survey_design()
        # Sanity: default is the expected column-name convention.
        assert first.weights == "weight"
        assert first.strata == "stratum"

        replacement = SurveyDesign(
            weights="my_weight", strata="my_stratum", psu="my_psu", fpc="my_fpc"
        )
        cfg.survey_design = replacement

        second = cfg._build_survey_design()
        assert second is replacement, (
            "After mutating config.survey_design, _build_survey_design must "
            "return the new design, not the cached default."
        )
        assert second.weights == "my_weight"

    def test_clearing_survey_design_falls_back_to_default(self):
        """Reassigning config.survey_design back to None after a non-None
        initialization must fall back to the default construction."""
        from diff_diff.survey import SurveyDesign

        initial = SurveyDesign(weights="w0", strata="s0", psu="p0", fpc="f0")
        cfg = SurveyPowerConfig(survey_design=initial)
        first = cfg._build_survey_design()
        assert first is initial

        cfg.survey_design = None
        second = cfg._build_survey_design()
        assert second is not initial
        assert second.weights == "weight"
        assert second.strata == "stratum"

    def test_repeat_calls_produce_equivalent_output(self):
        """Regression guard: no-mutation case must still work — two
        consecutive calls on an untouched config return consistent
        SurveyDesign column names (identity equality is not guaranteed
        since we dropped the cache; equivalence is what matters)."""
        cfg = SurveyPowerConfig()
        first = cfg._build_survey_design()
        second = cfg._build_survey_design()
        assert first.weights == second.weights
        assert first.strata == second.strata
        assert first.psu == second.psu
        assert first.fpc == second.fpc


def test_custom_result_extractor_warns_about_truth_based_fields():
    """bias, rmse and coverage assume the extracted statistic is the simulated effect (#1122)."""

    def extractor(result):
        return (result.att, result.se, result.p_value, result.conf_int)

    with pytest.warns(UserWarning, match="bias, rmse and coverage"):
        simulate_power(
            DifferenceInDifferences(),
            result_extractor=extractor,
            n_simulations=3,
            seed=1,
            progress=False,
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulate_power(DifferenceInDifferences(), n_simulations=3, seed=1, progress=False)
    assert not [w for w in caught if "bias, rmse and coverage" in str(w.message)]


@pytest.mark.parametrize("search", [simulate_mde, simulate_sample_size])
def test_searches_do_not_repeat_the_extractor_warning(search):
    """They return no bias, rmse or coverage, and run simulate_power many times."""

    def extractor(result):
        return (result.att, result.se, result.p_value, result.conf_int)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search(
            DifferenceInDifferences(),
            result_extractor=extractor,
            n_simulations=5,
            max_steps=2,
            seed=1,
            progress=False,
        )
    assert not [w for w in caught if "bias, rmse and coverage" in str(w.message)]


def test_extractor_warning_names_the_effect_of_the_comparison():
    """Without treatment_effect among effect_sizes, the last effect size is the reference."""

    def extractor(result):
        return (result.att, result.se, result.p_value, result.conf_int)

    with pytest.warns(UserWarning, match=r"simulated effect of 2 \(true_effect\)"):
        result = simulate_power(
            DifferenceInDifferences(),
            result_extractor=extractor,
            treatment_effect=5.0,
            effect_sizes=[1.0, 2.0],
            n_simulations=3,
            seed=1,
            progress=False,
        )
    assert result.true_effect == 2.0


class TestWithheldForAnotherReason:
    """The error names the reason, and the search goes on where a larger sample can help.

    That is where the covariate slopes are not identified, as on a side with one unit. A negative
    variance ends the search.
    """

    KW = dict(outcome="y", unit="unit", time="t", first_treat="g")

    @staticmethod
    def _slopes(n_units=20, seed=0, every=None, **_):
        """x averages 0 over the treated units. It is 0 in all comparison units but one in ``every``."""
        rng = np.random.default_rng(seed)
        unit, t = np.repeat(np.arange(n_units), 2), np.tile([1, 2], n_units)
        d = pd.DataFrame(dict(unit=unit, t=t, g=2 * (unit % 2), x=0.0))
        cell = (d["g"] == 2) & (d["t"] == 2)
        x = rng.normal(size=cell.sum())
        d.loc[d["g"] == 2, "x"] = np.repeat(x - x.mean(), 2)
        if every is not None:
            d.loc[(d["g"] == 0) & (unit // 2 % every == every - 1), "x"] = 1.0
        d["y"] = rng.normal(size=n_units)[unit] + cell + rng.normal(size=len(d))
        return d

    @staticmethod
    def _negative(n_units=60, seed=0, **_):
        """A uniform Conley kernel over units on a line, which gives a negative variance."""
        rng = np.random.default_rng(5)
        n = 60
        unit, t = np.repeat(np.arange(n), 5), np.tile(np.arange(1, 6), n)
        g = np.array([0, 3, 4])[unit % 3]
        x, level = rng.normal(size=n)[unit], rng.normal(size=n)[unit]
        z, post = 0.6 * x + rng.normal(size=len(unit)), (g > 0) & (t >= g)
        rng.uniform(size=n)
        d = pd.DataFrame(dict(unit=unit, t=t, g=g, lat=0.0, lon=(unit % 10) / 10))
        d["y"] = level + 0.3 * x * t + post * (1 + x + z) + rng.normal(size=len(unit))
        return d

    @pytest.mark.parametrize("case", ["slopes", "negative"])
    @pytest.mark.parametrize("search", [False, True])
    def test_reason_is_named(self, case, search):
        if case == "slopes":
            estimator = WooldridgeDiD()
            generator, extra = self._slopes, dict(xtvar=["x"])
            reason = "do not show how the effect varies"
        else:
            estimator = WooldridgeDiD(
                cohort_trends=True,
                vcov_type="conley",
                conley_coords=("lat", "lon"),
                conley_cutoff_km=0.22,
                conley_metric="euclidean",
                conley_kernel="uniform",
                conley_lag_cutoff=2,
            )
            generator, extra, reason = self._negative, {}, "estimated variance is negative"
        run = simulate_sample_size if search else simulate_power
        size = dict(n_range=(20, 80)) if search else dict(n_units=60)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(RuntimeError, match=reason) as error:
                run(
                    estimator,
                    data_generator=generator,
                    estimator_kwargs={**self.KW, **extra},
                    n_simulations=3,
                    seed=1,
                    progress=False,
                    **size,
                )
        assert "too small" not in str(error.value) and "too few" not in str(error.value)

    def test_search_goes_on_to_a_size_with_support(self):
        """One comparison unit in 100 has the covariate, so there is none among 20 units."""
        kwargs = dict(
            data_generator=lambda **kw: self._slopes(every=100, **kw),
            estimator_kwargs={**self.KW, "xtvar": ["x"]},
            n_simulations=5,
            seed=1,
            progress=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(RuntimeError, match="do not show how the effect varies"):
                simulate_power(WooldridgeDiD(), n_units=20, **kwargs)
            found = simulate_sample_size(WooldridgeDiD(), n_range=(20, 1000), **kwargs)
        assert [step["n_units"] for step in found.search_path[:2]] == [20, 1000]
        assert [step["power"] for step in found.search_path[:2]] == [0.0, 1.0]
        # The 100th comparison unit is unit 198
        assert 199 <= found.required_n < 1000 and found.power_at_n >= 0.8

    @pytest.mark.parametrize("case, sizes", [("slopes", [20, 80]), ("negative", [20])])
    def test_only_slopes_are_tried_again_with_more_units(self, case, sizes, monkeypatch):
        """Without support anywhere the largest size raises; other failures end the search."""
        tried = []
        original = power_module.simulate_power

        def recording(*args, **kwargs):
            tried.append(kwargs["n_units"])
            return original(*args, **kwargs)

        monkeypatch.setattr(power_module, "simulate_power", recording)
        self.test_reason_is_named(case, True)
        assert tried == sizes

    @pytest.mark.parametrize("case", ["slopes", "one treated unit"])
    def test_search_counts_withheld_fits_as_non_rejections(self, case):
        """Eight of ten fits give no inference and two reject: the power is 20%, not 100%."""
        drawn = []

        def generator(n_units=20, seed=0, **_):
            d = self._slopes(n_units, seed)
            d["y"] += 20 * ((d["g"] == 2) & (d["t"] == 2))
            drawn.append(seed)
            if len(drawn) % 5 == 0:
                d["x"] = np.random.default_rng(seed).normal(size=n_units)[d["unit"]]
            elif case != "slopes":
                d["g"] = np.where(d["unit"] == 1, 2, 0)
            return d

        kwargs = dict(
            data_generator=generator,
            estimator_kwargs={**self.KW, **(dict(xtvar=["x"]) if case == "slopes" else {})},
            n_simulations=10,
            seed=1,
            progress=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alone = simulate_power(WooldridgeDiD(), n_units=60, **kwargs)
            found = simulate_sample_size(WooldridgeDiD(), n_range=(60, 200), **kwargs)
        assert alone.power == 1.0 and alone.n_simulation_failures == 8
        assert alone.n_simulations == 2
        assert [step["power"] for step in found.search_path[:2]] == [0.2, 0.2]

    def test_search_stops_at_a_size_that_meets_the_target_exactly(self, monkeypatch):
        """116 rejections in 134 fits and 11 withheld ones: 116 / 145 is 0.8."""
        simulate = power_module.simulate_power

        def counts(*args, **kwargs):
            result = simulate(*args, **kwargs)
            result.power, result.n_simulations, result._n_withheld = 116 / 134, 134, 11
            return result

        monkeypatch.setattr(power_module, "simulate_power", counts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = simulate_sample_size(
                DifferenceInDifferences(), power=0.8, n_range=(20, 24), n_simulations=2, seed=1
            )
        assert found.required_n == 20 and found.search_path[0]["power"] == 0.8

    def test_mde_search_counts_withheld_fits_as_non_rejections(self):
        """Conley fits of the 2x2 design: a negative variance is no reason to find more power."""

        def generator(n_units=40, treatment_effect=1.0, seed=0, **_):
            rng = np.random.default_rng(seed)
            unit, post = np.repeat(np.arange(n_units), 2), np.tile([0, 1], n_units)
            d = pd.DataFrame(dict(unit=unit, post=post, treated=(unit % 2)))
            d["lat"] = rng.uniform(35, 45, n_units)[unit]
            d["lon"] = rng.uniform(-100, -80, n_units)[unit]
            d["y"] = treatment_effect * d["treated"] * post + rng.normal(size=len(d))
            return d

        estimator = DifferenceInDifferences(
            vcov_type="conley",
            conley_coords=("lat", "lon"),
            conley_cutoff_km=1000.0,
            conley_kernel="uniform",
            conley_lag_cutoff=0,
        )
        kwargs = dict(
            data_generator=generator,
            estimator_kwargs=dict(outcome="y", treatment="treated", time="post", unit="unit"),
            n_units=40,
            n_simulations=40,
            progress=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = simulate_mde(estimator, effect_range=(50.0, 60.0), seed=1, **kwargs)
            step_seed = int(np.random.default_rng(1).integers(0, 2**31))
            alone = simulate_power(estimator, treatment_effect=50.0, seed=step_seed, **kwargs)
        assert alone.power == 1.0 and alone.n_simulation_failures > 0
        assert found.search_path[0]["power"] == alone.n_simulations / 40

    def test_search_counts_negative_variances_as_non_rejections(self):
        """Nine of ten Conley fits reject and one has a negative variance: 90%, not 100%."""
        drawn = []

        def generator(**_):
            d = self._negative()
            drawn.append(0)
            if len(drawn) % 10:
                d["lon"] = 1.0 * d["unit"]  # no neighbours
                d["y"] += 20 * ((d["g"] > 0) & (d["t"] >= d["g"]))
            return d

        estimator = WooldridgeDiD(
            cohort_trends=True,
            vcov_type="conley",
            conley_coords=("lat", "lon"),
            conley_cutoff_km=0.22,
            conley_metric="euclidean",
            conley_kernel="uniform",
            conley_lag_cutoff=2,
        )
        kwargs = dict(
            data_generator=generator,
            estimator_kwargs=self.KW,
            n_simulations=10,
            seed=1,
            progress=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alone = simulate_power(estimator, n_units=60, **kwargs)
            found = simulate_sample_size(estimator, n_range=(60, 90), power=0.95, **kwargs)
        assert alone.power == 1.0 and alone.n_simulation_failures == 1
        assert [step["power"] for step in found.search_path[:2]] == [0.9, 0.9]
        assert found.power_at_n == 0.9

    def test_one_treated_unit_is_still_a_small_sample(self):
        def one_treated(**kwargs):
            d = self._slopes(**kwargs)
            d["g"] = np.where(d["unit"] == 1, 2, 0)
            return d

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(RuntimeError, match="too small.*rests on a single unit"):
                simulate_power(
                    WooldridgeDiD(),
                    data_generator=one_treated,
                    estimator_kwargs=self.KW,
                    n_units=20,
                    n_simulations=3,
                    seed=1,
                    progress=False,
                )


class TestSimulateMDEConvergence:
    """Regression tests for the simulate_mde stopping rules (#1493)."""

    def test_power_stop_checks_returned_effect(self):
        """A below-target trial must not stop the search while best is far above MDE."""
        result = simulate_mde(DifferenceInDifferences(), n_units=100, seed=3, progress=False)
        assert 1.0 < result.mde < 1.15
        assert abs(result.power_at_mde - result.target_power) < 0.05

    def test_width_convergence_is_scale_relative(self):
        """Small outcome units must not stop on the absolute 1e-6 width floor."""
        from diff_diff.prep_dgp import generate_did_data

        scale = 1e-7

        def tiny_generator(*, treatment_effect, noise_sd, **kwargs):
            return generate_did_data(
                treatment_effect=treatment_effect,
                noise_sd=noise_sd,
                unit_fe_sd=2.0 * scale,
                time_trend=0.5 * scale,
                **kwargs,
            )

        result = simulate_mde(
            DifferenceInDifferences(),
            n_units=100,
            sigma=scale,
            effect_range=(0.0, 3 * scale),
            data_generator=tiny_generator,
            seed=7,
            progress=False,
        )
        assert 0.9 * scale < result.mde < 1.3 * scale
        assert abs(result.power_at_mde - result.target_power) <= 0.05

    def test_width_convergence_does_not_depend_on_sigma(self):
        """A generator with its own noise ignores sigma, which is then far above the effect."""
        from diff_diff.prep_dgp import generate_did_data

        def rate_generator(*, treatment_effect, noise_sd, **kwargs):
            return generate_did_data(
                treatment_effect=treatment_effect,
                noise_sd=0.01,
                unit_fe_sd=0.02,
                time_trend=0.005,
                **kwargs,
            )

        result = simulate_mde(
            DifferenceInDifferences(),
            n_units=100,
            effect_range=(0.0, 0.05),
            data_generator=rate_generator,
            n_simulations=100,
            seed=0,
            progress=False,
        )
        assert 0.0100 < result.mde < 0.0115  # 0.0125 (power 0.95) with a width relative to sigma

    @pytest.mark.parametrize(
        "seed, effect_range, largest", [(3, None, 1.35), (9, (0.0, 1.5), 1.3125)]
    )
    def test_power_close_to_the_target_does_not_stop_a_wide_search(
        self, seed, effect_range, largest
    ):
        """Power 0.99 to 1.00 is close to 0.99, also for effects far above the minimum."""
        result = simulate_mde(
            DifferenceInDifferences(),
            n_units=100,
            power=0.99,
            effect_range=effect_range,
            seed=seed,
            progress=False,
        )
        assert result.power_at_mde >= 0.99
        assert result.mde <= largest  # 2.0 and 1.5 when the power can stop the search
        tested = [step["effect_size"] for step in result.search_path]
        below = max(effect for effect in tested if effect < result.mde)
        assert result.mde - below < 0.02 * result.mde

    @pytest.mark.parametrize("max_steps, mde", [(0, 1000.0), (3, 125.0)])
    def test_warns_when_the_steps_run_out(self, max_steps, mde):
        with pytest.warns(UserWarning, match=f"stopped after max_steps={max_steps} steps"):
            result = simulate_mde(
                DifferenceInDifferences(),
                effect_range=(0.0, 1000.0),
                max_steps=max_steps,
                n_simulations=20,
                seed=3,
                progress=False,
            )
        assert result.mde == mde

    def test_target_out_of_range_gives_only_its_own_warning(self):
        with pytest.warns(UserWarning, match="not bracketed") as caught:
            simulate_mde(
                DifferenceInDifferences(),
                effect_range=(0.0, 0.1),
                max_steps=1,
                n_simulations=20,
                seed=3,
                progress=False,
            )
        assert not any("max_steps" in str(w.message) for w in caught)
