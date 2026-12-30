"""
Tests for pre-trends power analysis module.

Tests the implementation of Roth (2022) methods for assessing
the informativeness of pre-trends tests.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from event_study_surface_builders import calendar_surface
from scipy import optimize, stats

from diff_diff import TwoWayFixedEffects, generate_did_data
from diff_diff.pretrends import (
    _ADEQUACY_BAND,
    _MVN_CDF_SUPPORTS_RNG,
    PreTrendsPower,
    PreTrendsPowerCurve,
    PreTrendsPowerResults,
    compute_mdv,
    compute_pretrends_power,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def simple_panel_data():
    """Generate simple panel data for testing."""
    np.random.seed(42)
    n_units = 100
    n_periods = 8
    treatment_time = 4
    true_att = 5.0

    data = []
    for unit in range(n_units):
        is_treated = unit < n_units // 2
        unit_effect = np.random.normal(0, 2)

        for period in range(n_periods):
            time_effect = period * 1.0
            y = 10.0 + unit_effect + time_effect

            post = period >= treatment_time
            if is_treated and post:
                y += true_att

            y += np.random.normal(0, 0.5)

            data.append(
                {
                    "unit": unit,
                    "period": period,
                    "treated": int(is_treated),
                    "post": int(post),
                    "outcome": y,
                }
            )

    return pd.DataFrame(data)


@pytest.fixture
def mock_event_study_results():
    """Hand-built calendar ``EventStudyResults`` for unit testing (4.0 cut, PR 4c-i:
    what ``TwoWayFixedEffects().fit(..., event_study=True)`` emits).

    Simulates a full event study: pre-periods 0, 1, 2 (period 3 is the
    reference, the ``is_reference`` row) and post-periods 4, 5, 6, 7; the
    event-study vcov is the 7x7 diagonal of the squared SEs. With a declared
    reference the calendar route uses the Roth relative-time weights
    (``reference - period``), unlike the legacy MPD mock that carried no
    reference.
    """
    rows = {
        0: (0.1, 0.5, 0.2, 0.84, (-0.88, 1.08)),
        1: (-0.05, 0.5, -0.1, 0.92, (-1.03, 0.93)),
        2: (0.08, 0.5, 0.16, 0.87, (-0.90, 1.06)),
        4: (5.0, 0.5, 10.0, 0.0001, (4.02, 5.98)),
        5: (5.2, 0.5, 10.4, 0.0001, (4.22, 6.18)),
        6: (4.8, 0.5, 9.6, 0.0001, (3.82, 5.78)),
        7: (5.0, 0.5, 10.0, 0.0001, (4.02, 5.98)),
    }
    return calendar_surface(rows, reference=3, post_periods=[4, 5, 6, 7], vcov=np.diag([0.25] * 7))


# =============================================================================
# Tests for PreTrendsPower class initialization
# =============================================================================


class TestPreTrendsPowerInit:
    """Tests for PreTrendsPower initialization."""

    def test_default_init(self):
        """Test default initialization."""
        pt = PreTrendsPower()
        assert pt.alpha == 0.05
        assert pt.target_power == 0.80
        assert pt.violation_type == "linear"
        assert pt.violation_weights is None

    def test_custom_alpha(self):
        """Test initialization with custom alpha."""
        pt = PreTrendsPower(alpha=0.10)
        assert pt.alpha == 0.10

    def test_custom_power(self):
        """Test initialization with custom target power."""
        pt = PreTrendsPower(power=0.90)
        assert pt.target_power == 0.90

    def test_violation_type_constant(self):
        """Test initialization with constant violation type."""
        pt = PreTrendsPower(violation_type="constant")
        assert pt.violation_type == "constant"

    def test_violation_type_last_period(self):
        """Test initialization with last_period violation type."""
        pt = PreTrendsPower(violation_type="last_period")
        assert pt.violation_type == "last_period"

    def test_violation_type_custom(self):
        """Test initialization with custom violation type."""
        weights = np.array([0.5, 0.3, 0.2])
        pt = PreTrendsPower(violation_type="custom", violation_weights=weights)
        assert pt.violation_type == "custom"
        np.testing.assert_array_equal(pt.violation_weights, weights)

    def test_invalid_alpha_raises(self):
        """Test that invalid alpha raises ValueError."""
        with pytest.raises(ValueError, match="between 0 and 1"):
            PreTrendsPower(alpha=1.5)

    def test_invalid_power_raises(self):
        """Test that invalid power raises ValueError."""
        with pytest.raises(ValueError, match="between 0 and 1"):
            PreTrendsPower(power=0.0)

    def test_invalid_violation_type_raises(self):
        """Test that invalid violation type raises ValueError."""
        with pytest.raises(ValueError, match="violation_type must be"):
            PreTrendsPower(violation_type="invalid")

    def test_custom_without_weights_raises(self):
        """Test that custom type without weights raises ValueError."""
        with pytest.raises(ValueError, match="violation_weights must be provided"):
            PreTrendsPower(violation_type="custom")


# =============================================================================
# Tests for violation weight computation
# =============================================================================


class TestViolationWeights:
    """Tests for violation weight computation."""

    def test_linear_weights(self):
        """Test linear violation weights."""
        pt = PreTrendsPower(violation_type="linear")
        weights = pt._get_violation_weights(4)

        # Should be normalized to unit norm
        assert np.isclose(np.linalg.norm(weights), 1.0)
        # Should increase (in absolute value) as we go back in time
        # For linear: [3, 2, 1, 0] normalized
        assert len(weights) == 4

    def test_constant_weights(self):
        """Constant violation weights are ``[1, 1, ..., 1]`` (no L2 norm).

        REGISTRY ``## PreTrendsPower`` documents ``δ_t = c`` (per-period
        level shift) for the constant violation pattern; PR-B R13 fix
        flipped ``_get_violation_weights('constant')`` to return the
        unnormalized direction so ``δ_t = M`` exactly. The previous
        L2-normalized ``[1/√K, ..., 1/√K]`` direction silently re-scaled
        the reported MDV by ``1/√K`` relative to the documented contract.
        """
        pt = PreTrendsPower(violation_type="constant")
        weights = pt._get_violation_weights(4)

        # PR-B R13: unnormalized [1, 1, 1, 1] (NOT L2-normalized) so
        # δ_t = M reflects a per-period level shift of magnitude M.
        np.testing.assert_allclose(weights, [1.0, 1.0, 1.0, 1.0])
        # L2 norm should be √K, not 1.
        assert np.isclose(np.linalg.norm(weights), 2.0)

    def test_last_period_weights(self):
        """Test last_period violation weights."""
        pt = PreTrendsPower(violation_type="last_period")
        weights = pt._get_violation_weights(4)

        # Only last period should have weight
        assert weights[-1] == 1.0
        assert np.allclose(weights[:-1], 0.0)

    def test_custom_weights(self):
        """Test custom violation weights."""
        custom = np.array([0.6, 0.8])
        pt = PreTrendsPower(violation_type="custom", violation_weights=custom)
        weights = pt._get_violation_weights(2)

        # Should be normalized
        assert np.isclose(np.linalg.norm(weights), 1.0)


# =============================================================================
# Tests for power computation
# =============================================================================


class TestPowerComputation:
    """Tests for power computation."""

    @pytest.mark.parametrize("pretest_form", ["nis", "wald"])
    @pytest.mark.parametrize("magnitude", [float("nan"), float("inf")])
    def test_non_finite_magnitude_is_refused(
        self, mock_event_study_results, pretest_form, magnitude
    ):
        """A NaN ``M`` was reported as power 1.0 (NIS) or alpha (Wald)."""
        pt = PreTrendsPower(pretest_form=pretest_form)
        with pytest.raises(ValueError, match="must be finite"):
            pt.fit(mock_event_study_results, M=magnitude)
        with pytest.raises(ValueError, match="must be finite"):
            pt.power_at(mock_event_study_results, magnitude)
        with pytest.raises(ValueError, match="must be finite"):
            pt.power_curve(mock_event_study_results, M_grid=[0.5, magnitude])
        fitted = pt.fit(mock_event_study_results, M=0.5)
        with pytest.raises(ValueError, match="must be finite"):
            fitted.power_at(magnitude)
        with pytest.raises(ValueError, match="must be finite"):
            compute_pretrends_power(
                mock_event_study_results, M=magnitude, pretest_form=pretest_form
            )
        assert 0.0 <= fitted.power_at(0.5) <= 1.0

    def test_power_at_zero_equals_alpha(self):
        """Test that power at M=0 equals alpha (size of test).

        This is a Wald-form property: under H0, the noncentrality is 0 and
        the rejection probability equals alpha exactly. Under NIS the joint
        rejection probability at H0 is 1 - (1 - alpha)^K ≈ K*alpha for
        small alpha (~0.14 for K=3 at alpha=0.05). Pin Wald to test the
        Wald-specific size property.
        """
        pt = PreTrendsPower(alpha=0.05, pretest_form="wald")

        # Create simple vcov
        n_pre = 3
        vcov = np.eye(n_pre) * 0.25
        weights = pt._get_violation_weights(n_pre)

        power, _, _, _ = pt._compute_power(0.0, weights, vcov)
        assert np.isclose(power, 0.05, atol=0.01)

    def test_power_increases_with_M(self):
        """Test that power increases with M."""
        pt = PreTrendsPower()

        n_pre = 3
        vcov = np.eye(n_pre) * 0.25
        weights = pt._get_violation_weights(n_pre)

        power_small, _, _, _ = pt._compute_power(0.5, weights, vcov)
        power_large, _, _, _ = pt._compute_power(2.0, weights, vcov)

        assert power_large > power_small

    def test_power_at_mdv_equals_target(self):
        """Test that power at MDV equals target power."""
        pt = PreTrendsPower(power=0.80)

        n_pre = 3
        vcov = np.eye(n_pre) * 0.25
        weights = pt._get_violation_weights(n_pre)

        mdv = pt._compute_mdv(weights, vcov)
        power, _, _, _ = pt._compute_power(mdv, weights, vcov)

        assert np.isclose(power, 0.80, atol=0.02)


# =============================================================================
# Tests for MDV computation
# =============================================================================


class TestMDVComputation:
    """Tests for minimum detectable violation computation."""

    def test_mdv_positive(self):
        """Test that MDV is positive."""
        pt = PreTrendsPower()

        n_pre = 3
        vcov = np.eye(n_pre) * 0.25
        weights = pt._get_violation_weights(n_pre)

        mdv = pt._compute_mdv(weights, vcov)
        assert mdv > 0

    def test_mdv_decreases_with_precision(self):
        """Test that MDV decreases with smaller variance."""
        pt = PreTrendsPower()

        n_pre = 3
        weights = pt._get_violation_weights(n_pre)

        # Large variance
        vcov_large = np.eye(n_pre) * 1.0
        mdv_large = pt._compute_mdv(weights, vcov_large)

        # Small variance
        vcov_small = np.eye(n_pre) * 0.1
        mdv_small = pt._compute_mdv(weights, vcov_small)

        assert mdv_small < mdv_large

    def test_mdv_increases_with_target_power(self):
        """Test that MDV increases with higher target power."""
        n_pre = 3
        vcov = np.eye(n_pre) * 0.25

        pt_low = PreTrendsPower(power=0.50)
        pt_high = PreTrendsPower(power=0.90)

        weights = pt_low._get_violation_weights(n_pre)

        mdv_low = pt_low._compute_mdv(weights, vcov)
        mdv_high = pt_high._compute_mdv(weights, vcov)

        assert mdv_high > mdv_low


# =============================================================================
# Tests for fit method
# =============================================================================


class TestPreTrendsPowerFit:
    """Tests for PreTrendsPower.fit() method."""

    def test_fit_returns_results(self, mock_event_study_results):
        """Test that fit returns PreTrendsPowerResults."""
        pt = PreTrendsPower()
        results = pt.fit(mock_event_study_results)

        assert isinstance(results, PreTrendsPowerResults)

    def test_fit_custom_M(self, mock_event_study_results):
        """Test fit with custom M value."""
        pt = PreTrendsPower()
        results = pt.fit(mock_event_study_results, M=1.0)

        assert results.violation_magnitude == 1.0

    def test_results_has_expected_attributes(self, mock_event_study_results):
        """Test that results have all expected attributes."""
        pt = PreTrendsPower()
        results = pt.fit(mock_event_study_results)

        assert hasattr(results, "power")
        assert hasattr(results, "mdv")
        assert hasattr(results, "violation_magnitude")
        assert hasattr(results, "violation_type")
        assert hasattr(results, "alpha")
        assert hasattr(results, "target_power")
        assert hasattr(results, "n_pre_periods")
        assert hasattr(results, "test_statistic")
        assert hasattr(results, "critical_value")
        assert hasattr(results, "noncentrality")

    def test_results_n_pre_periods(self, mock_event_study_results):
        """Test that n_pre_periods matches estimated pre-periods (excluding reference)."""
        pt = PreTrendsPower()
        results = pt.fit(mock_event_study_results)

        # n_pre_periods should be the number of estimated pre coefficients (3):
        # the non-reference rows outside the declared post partition.
        es = mock_event_study_results
        expected_n_pre = int(
            np.sum(~es.is_reference & ~np.isin(es.event_time, list(es.post_periods)))
        )
        assert results.n_pre_periods == expected_n_pre
        assert results.n_pre_periods == 3  # 4 pre-periods minus 1 reference


class TestPowerCurve:
    """Tests for power_curve method."""

    def test_power_curve_returns_curve(self, mock_event_study_results):
        """Test that power_curve returns PreTrendsPowerCurve."""
        pt = PreTrendsPower()
        curve = pt.power_curve(mock_event_study_results)

        assert isinstance(curve, PreTrendsPowerCurve)

    def test_power_curve_custom_grid(self, mock_event_study_results):
        """Test power_curve with custom M grid."""
        pt = PreTrendsPower()
        M_grid = [0, 0.5, 1.0, 1.5, 2.0]
        curve = pt.power_curve(mock_event_study_results, M_grid=M_grid)

        assert len(curve.M_values) == len(M_grid)
        np.testing.assert_array_equal(curve.M_values, M_grid)

    def test_power_curve_n_points(self, mock_event_study_results):
        """Test power_curve with custom n_points."""
        pt = PreTrendsPower()
        curve = pt.power_curve(mock_event_study_results, n_points=20)

        assert len(curve.M_values) == 20

    def test_power_curve_monotonic(self, mock_event_study_results):
        """Test that power curve is monotonically increasing."""
        pt = PreTrendsPower()
        curve = pt.power_curve(mock_event_study_results)

        # Power should be non-decreasing
        diffs = np.diff(curve.powers)
        assert np.all(diffs >= -0.01)  # Allow small numerical noise

    def test_power_curve_to_dataframe(self, mock_event_study_results):
        """Test power_curve to_dataframe method."""
        pt = PreTrendsPower()
        curve = pt.power_curve(mock_event_study_results)
        df = curve.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert "M" in df.columns
        assert "power" in df.columns


# =============================================================================
# Tests for PreTrendsPowerResults
# =============================================================================


class TestPreTrendsPowerResults:
    """Tests for PreTrendsPowerResults dataclass."""

    def test_results_summary(self, mock_event_study_results):
        """Test summary method produces string."""
        pt = PreTrendsPower()
        results = pt.fit(mock_event_study_results)

        summary = results.summary()
        assert isinstance(summary, str)
        assert "Pre-Trends Power Analysis" in summary
        assert "Roth 2022" in summary

    def test_results_to_dict(self, mock_event_study_results):
        """Test to_dict method."""
        pt = PreTrendsPower()
        results = pt.fit(mock_event_study_results)

        d = results.to_dict()
        assert isinstance(d, dict)
        assert "power" in d
        assert "mdv" in d
        assert "violation_type" in d

    def test_results_to_dataframe(self, mock_event_study_results):
        """Test to_dataframe method."""
        pt = PreTrendsPower()
        results = pt.fit(mock_event_study_results)

        df = results.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_is_informative_property(self, mock_event_study_results):
        """Test is_informative property."""
        pt = PreTrendsPower()
        results = pt.fit(mock_event_study_results)

        assert isinstance(results.is_informative, bool)

    def test_power_adequate_property(self, mock_event_study_results):
        """Test power_adequate property."""
        pt = PreTrendsPower()
        results = pt.fit(mock_event_study_results)

        assert isinstance(results.power_adequate, bool)

    def test_power_at_works_for_custom_violation_type(self, mock_event_study_results):
        """power_at(M) now works for custom violation type (PR-B Step 5).

        PR-A R18 added a NotImplementedError guard because
        PreTrendsPowerResults did not persist fitted violation_weights.
        PR-B persisted them on the result dataclass and refactored
        power_at() to read them directly. This test confirms the guard
        is lifted for fresh fits: a custom-weights PreTrendsPower fit
        produces a result whose power_at(M) returns a finite, in-[0,1]
        power value.
        """
        weights = np.array([0.1, 0.3, 0.6])
        pt = PreTrendsPower(violation_type="custom", violation_weights=weights)
        results = pt.fit(mock_event_study_results)

        # No longer raises; returns a finite power value in [0, 1].
        power = results.power_at(0.5)
        assert np.isfinite(power)
        assert 0.0 <= power <= 1.0

    def test_power_at_raises_on_legacy_custom_result_without_weights(
        self, mock_event_study_results
    ):
        """power_at(M) still raises for old serialized results lacking
        violation_weights (backwards-compat guard).

        The dataclass default for violation_weights is None; old serialized
        PreTrendsPowerResults objects from before PR-B's field addition will
        have None there. For custom fits, power_at() cannot reconstruct
        custom weights from violation_type + n_pre_periods alone, so the
        PR-A R18 guard is retained for that specific backwards-compat path.
        """
        weights = np.array([0.1, 0.3, 0.6])
        pt = PreTrendsPower(violation_type="custom", violation_weights=weights)
        results = pt.fit(mock_event_study_results)
        # Simulate a legacy-result scenario by clearing the persisted weights.
        results.violation_weights = None

        with pytest.raises(NotImplementedError, match="custom violation weights"):
            results.power_at(0.5)


# =============================================================================
# Tests for convenience functions
# =============================================================================


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_compute_pretrends_power(self, mock_event_study_results):
        """Test compute_pretrends_power function."""
        results = compute_pretrends_power(mock_event_study_results)

        assert isinstance(results, PreTrendsPowerResults)

    def test_compute_pretrends_power_custom_params(self, mock_event_study_results):
        """Test compute_pretrends_power with custom parameters."""
        results = compute_pretrends_power(
            mock_event_study_results, alpha=0.10, target_power=0.90, violation_type="constant"
        )

        assert results.alpha == 0.10
        assert results.target_power == 0.90
        assert results.violation_type == "constant"

    def test_compute_mdv(self, mock_event_study_results):
        """Test compute_mdv function."""
        mdv = compute_mdv(mock_event_study_results)

        assert isinstance(mdv, float)
        assert mdv > 0

    def test_compute_pretrends_power_rejects_custom_violation_type(self, mock_event_study_results):
        """compute_pretrends_power(..., violation_type='custom') without explicit
        ``violation_weights`` must raise ValueError.

        PR-B Step 6 added the ``violation_weights`` kwarg to both helpers, so
        ``violation_type='custom'`` is now usable from the helper API when the
        weights vector is supplied. This regression locks the loud-fail
        contract for the unsupplied-weights case: silently coercing a custom
        request into a degenerate (zero / equal-weights) fit was the PR-A
        R18 silent-failure that the loud guard prevents. See REGISTRY.md
        PreTrendsPower section + docs/methodology/papers/roth-2022-review.md.
        """
        with pytest.raises(ValueError, match="violation_weights"):
            compute_pretrends_power(mock_event_study_results, violation_type="custom")

    def test_compute_mdv_rejects_custom_violation_type(self, mock_event_study_results):
        """compute_mdv(..., violation_type='custom') without ``violation_weights``
        must raise ValueError.

        Same contract as ``compute_pretrends_power``: PR-B Step 6 made the
        helper accept ``violation_weights``, so the rejection is now scoped
        to the unsupplied-weights case rather than the entire custom path.
        """
        with pytest.raises(ValueError, match="violation_weights"):
            compute_mdv(mock_event_study_results, violation_type="custom")


# =============================================================================
# Tests for get_params and set_params
# =============================================================================


class TestGetSetParams:
    """Tests for sklearn-like parameter interface."""

    def test_get_params(self):
        """Test get_params method."""
        pt = PreTrendsPower(alpha=0.10, power=0.90, violation_type="constant")
        params = pt.get_params()

        assert params["alpha"] == 0.10
        assert params["power"] == 0.90
        assert params["violation_type"] == "constant"

    def test_set_params(self):
        """Test set_params method."""
        pt = PreTrendsPower()
        pt.set_params(alpha=0.10, power=0.90)

        assert pt.alpha == 0.10
        assert pt.target_power == 0.90


# =============================================================================
# Tests for integration with real estimators
# =============================================================================


class TestIntegration:
    """Integration tests with event study results.

    Note: These tests use a hand-built calendar surface with pre-period
    coefficients (the reference period is the marked row), as the TWFE
    event-study mode emits.
    """

    def test_with_event_study_results(self, mock_event_study_results):
        """Test full pipeline with the calendar event-study surface."""
        # Run pre-trends power analysis
        pt = PreTrendsPower()
        power_results = pt.fit(mock_event_study_results)

        # Check results are reasonable
        assert power_results.power >= 0
        assert power_results.power <= 1
        assert power_results.mdv > 0 or np.isinf(power_results.mdv)

    def test_power_curve_with_results(self, mock_event_study_results):
        """Test power curve with event study results."""
        pt = PreTrendsPower()
        curve = pt.power_curve(mock_event_study_results, n_points=10)

        # Check curve properties
        assert len(curve.M_values) == 10
        assert len(curve.powers) == 10
        assert np.all((curve.powers >= 0) & (curve.powers <= 1))

    def test_sensitivity_to_honest_did(self, mock_event_study_results):
        """Test sensitivity_to_honest_did method."""
        pt = PreTrendsPower()
        sensitivity = pt.sensitivity_to_honest_did(mock_event_study_results)

        assert "mdv" in sensitivity
        assert "interpretation" in sensitivity
        assert isinstance(sensitivity["interpretation"], str)


# =============================================================================
# Tests for different violation types
# =============================================================================


class TestViolationTypes:
    """Tests for different violation types."""

    def test_linear_violation(self, mock_event_study_results):
        """Test power analysis with linear violation."""
        pt = PreTrendsPower(violation_type="linear")
        results = pt.fit(mock_event_study_results)

        assert results.violation_type == "linear"

    def test_constant_violation(self, mock_event_study_results):
        """Test power analysis with constant violation."""
        pt = PreTrendsPower(violation_type="constant")
        results = pt.fit(mock_event_study_results)

        assert results.violation_type == "constant"

    def test_last_period_violation(self, mock_event_study_results):
        """Test power analysis with last_period violation."""
        pt = PreTrendsPower(violation_type="last_period")
        results = pt.fit(mock_event_study_results)

        assert results.violation_type == "last_period"

    def test_different_types_give_different_results(self, mock_event_study_results):
        """Test that different violation types can give different MDV."""
        pt_linear = PreTrendsPower(violation_type="linear")
        pt_constant = PreTrendsPower(violation_type="constant")
        pt_last = PreTrendsPower(violation_type="last_period")

        mdv_linear = pt_linear.fit(mock_event_study_results).mdv
        mdv_constant = pt_constant.fit(mock_event_study_results).mdv
        mdv_last = pt_last.fit(mock_event_study_results).mdv

        # All MDVs should be positive (or inf for degenerate cases)
        assert mdv_linear > 0 or np.isinf(mdv_linear)
        assert mdv_constant > 0 or np.isinf(mdv_constant)
        assert mdv_last > 0 or np.isinf(mdv_last)

        # Just verify we can compute all three types without error
        # (with diagonal vcov, they may be the same due to normalization)


# =============================================================================
# Tests for edge cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_single_pre_period(self):
        """Test with only one estimated pre-period.

        The reference period is excluded from estimation, so it has no
        coefficient: pre labels [2, 3] where period 3 is the reference leave
        exactly one estimated pre-period coefficient.
        """
        results = calendar_surface(
            {
                2: (0.1, 0.5, 0.2, 0.84, (-0.88, 1.08)),
                4: (5.0, 0.5, 10.0, 0.0001, (4.02, 5.98)),
            },
            reference=3,
            post_periods=[4],
            vcov=np.array([[0.25, 0], [0, 0.25]]),
        )

        pt = PreTrendsPower()
        power_results = pt.fit(results)

        assert power_results.n_pre_periods == 1  # Only period 2 is estimated

    def test_many_pre_periods(self):
        """Test with many pre-periods.

        This tests the case with 10 pre-periods where period 9 is the
        reference (excluded), leaving 9 estimated pre-period coefficients.
        """
        n_pre_total = 10
        n_pre_estimated = 9  # Excluding reference period

        rows = {
            i: (0.05 * (i - 4), 0.5, 0.1 * (i - 4), 0.92, (-0.88, 1.08))
            for i in range(n_pre_estimated)
        }
        for i in range(4):
            rows[n_pre_total + i] = (5.0, 0.5, 10.0, 0.0001, (4.02, 5.98))

        results = calendar_surface(
            rows,
            reference=n_pre_total - 1,
            post_periods=list(range(n_pre_total, n_pre_total + 4)),
            vcov=np.diag([0.25] * (n_pre_estimated + 4)),
        )

        pt = PreTrendsPower()
        power_results = pt.fit(results)

        assert power_results.n_pre_periods == n_pre_estimated

    def test_unsupported_results_type_raises(self):
        """Test that unsupported results type raises TypeError."""
        pt = PreTrendsPower()

        with pytest.raises(TypeError, match="Unsupported results type") as exc_info:
            pt.fit("not a results object")
        # The expected-types list names the post-fit container route too.
        assert "EventStudyResults" in str(exc_info.value)

    def test_callaway_santanna_universal_base_period(self):
        """Test that reference period (e=-1) is correctly filtered out with universal base period.

        The reference period has n_groups=0 and se=NaN, so it should be excluded
        from pre-trends power analysis to avoid contaminating the vcov matrix.
        """
        from diff_diff import CallawaySantAnna, generate_staggered_data

        # Generate data and fit with universal base period
        data = generate_staggered_data(n_units=200, n_periods=10, seed=42)
        cs = CallawaySantAnna(base_period="universal")
        results = cs.fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        )

        # Verify the reference period exists with NaN SE on the post-fit container
        es = results.aggregate("event_study")
        es_times = list(es.event_time)
        assert -1 in es_times
        assert np.isnan(es.se[es_times.index(-1)])

        # PreTrendsPower should work without errors (reference period filtered out)
        pt = PreTrendsPower()
        power_results = pt.fit(es)

        # Should have valid (non-NaN) results
        assert np.isfinite(power_results.power)
        assert power_results.n_pre_periods >= 1


# =============================================================================
# Tests for visualization (without rendering)
# =============================================================================


class TestVisualization:
    """Tests for visualization methods (without rendering)."""

    def test_power_curve_has_plot_method(self, mock_event_study_results):
        """Test that PreTrendsPowerCurve has plot method."""
        pt = PreTrendsPower()
        curve = pt.power_curve(mock_event_study_results)

        assert hasattr(curve, "plot")
        assert callable(curve.plot)


# =============================================================================
# Tests for PreTrendsPowerResults.power_at() method
# =============================================================================


class TestPreTrendsPowerResultsPowerAt:
    """Tests for the power_at method on PreTrendsPowerResults."""

    def test_power_at_basic(self, mock_event_study_results):
        """Test basic power_at functionality."""
        pt = PreTrendsPower()
        results = pt.fit(mock_event_study_results)

        # Compute power at different M values. With the declared reference the
        # calendar route uses the Roth relative-time weights [3, 2, 1], so the
        # legacy grid (1/2/5) saturates at 1.0 from M=2; use interior values.
        power_1 = results.power_at(0.1)
        power_2 = results.power_at(0.25)
        power_5 = results.power_at(0.5)

        # Power should increase with M
        assert power_1 < power_2 < power_5 < 1

        # Power should be between 0 and 1
        assert 0 <= power_1 <= 1
        assert 0 <= power_2 <= 1
        assert 0 <= power_5 <= 1

    def test_power_at_zero(self, mock_event_study_results):
        """Test power_at with M=0 (should equal alpha under Wald form).

        See note on TestPowerComputation.test_power_at_zero_equals_alpha:
        the exact-equals-alpha property is Wald-specific. Pin Wald.
        """
        pt = PreTrendsPower(alpha=0.05, pretest_form="wald")
        results = pt.fit(mock_event_study_results)

        power_0 = results.power_at(0.0)

        # At M=0, power should equal size (alpha) under Wald.
        assert np.isclose(power_0, 0.05, atol=0.01)

    def test_power_at_matches_fit(self, mock_event_study_results):
        """Test that power_at gives same result as fitting with that M."""
        pt = PreTrendsPower()

        # Get results from fit
        results1 = pt.fit(mock_event_study_results, M=2.0)

        # Get power from power_at method
        results_base = pt.fit(mock_event_study_results)
        power_from_method = results_base.power_at(2.0)

        # Should be the same (or very close)
        assert np.isclose(results1.power, power_from_method, rtol=0.01)

    def test_power_at_linear_weights(self, mock_event_study_results):
        """Test power_at uses correct linear weights."""
        pt = PreTrendsPower(violation_type="linear")
        results = pt.fit(mock_event_study_results)

        # Power_at should work without error
        power = results.power_at(1.0)
        assert 0 <= power <= 1

    def test_power_at_constant_weights(self, mock_event_study_results):
        """Test power_at uses correct constant weights."""
        pt = PreTrendsPower(violation_type="constant")
        results = pt.fit(mock_event_study_results)

        power = results.power_at(1.0)
        assert 0 <= power <= 1

    def test_power_at_last_period_weights(self, mock_event_study_results):
        """Test power_at uses correct last_period weights."""
        pt = PreTrendsPower(violation_type="last_period")
        results = pt.fit(mock_event_study_results)

        power = results.power_at(1.0)
        assert 0 <= power <= 1


# =============================================================================
# Tests for pre_periods parameter
# =============================================================================


def _one_period_nis_shift(alpha, power):
    # Shift, in standard errors, at which one-period NIS power equals ``power``.
    z = stats.norm.ppf(1 - alpha / 2)

    def gap(d):
        return 1.0 - (stats.norm.cdf(z - d) - stats.norm.cdf(-z - d)) - power

    return optimize.brentq(gap, 0.0, 50.0, xtol=1e-15)


@pytest.fixture(scope="module")
def twfe_long_pre_results():
    """TWFE pooled event study with a long pre window (declared pre 0-4, reference
    5, post 6-7) for the calendar route's ``pre_periods=`` override tests."""
    df = generate_did_data(
        n_units=50, n_periods=8, treatment_period=6, treatment_effect=2.0, seed=20261024
    )
    return TwoWayFixedEffects().fit(
        df,
        outcome="outcome",
        treatment="treated",
        time="period",
        event_study=True,
        spec="pooled",
        post_periods=[6, 7],
        reference_period=5,
    )


class TestPrePeriodsParameterTWFE:
    """``pre_periods=`` on the TWFE event-study surface: the override selects a
    SUBSET of the eligible declared-pre labels (here 0-4; the reference 5 and
    the declared post labels 6-7 are not eligible)."""

    def test_fit_with_explicit_pre_periods(self, twfe_long_pre_results):
        pt = PreTrendsPower()
        results = pt.fit(twfe_long_pre_results, pre_periods=[2, 3, 4])
        assert results.n_pre_periods == 3
        assert results.power >= 0
        assert results.mdv > 0

    def test_pre_periods_overrides_results(self, twfe_long_pre_results):
        pt = PreTrendsPower()
        full = pt.fit(twfe_long_pre_results)
        assert full.n_pre_periods == 5  # all declared pre labels 0-4
        results = pt.fit(twfe_long_pre_results, pre_periods=[3, 4])
        assert results.n_pre_periods == 2

    def test_power_at_with_pre_periods(self, twfe_long_pre_results):
        pt = PreTrendsPower()
        power = pt.power_at(twfe_long_pre_results, M=1.0, pre_periods=[2, 3, 4])
        assert 0 <= power <= 1

    def test_power_curve_with_pre_periods(self, twfe_long_pre_results):
        pt = PreTrendsPower()
        curve = pt.power_curve(twfe_long_pre_results, n_points=10, pre_periods=[2, 3, 4])
        assert len(curve.M_values) == 10
        assert len(curve.powers) == 10

    def test_sensitivity_to_honest_did_with_pre_periods(self, twfe_long_pre_results):
        pt = PreTrendsPower()
        sensitivity = pt.sensitivity_to_honest_did(twfe_long_pre_results, pre_periods=[2, 3, 4])
        assert "mdv" in sensitivity
        assert sensitivity["mdv"] > 0

    def test_convenience_functions_with_pre_periods(self, twfe_long_pre_results):
        mdv = compute_mdv(twfe_long_pre_results, pre_periods=[2, 3, 4])
        assert mdv > 0
        results = compute_pretrends_power(twfe_long_pre_results, M=1.0, pre_periods=[2, 3, 4])
        assert results.n_pre_periods == 3

    def test_declared_post_label_is_rejected_as_pre(self, twfe_long_pre_results):
        """The calendar route never promotes a declared post label to pre."""
        pt = PreTrendsPower()
        with pytest.raises(ValueError):
            pt.fit(twfe_long_pre_results, pre_periods=[4, 6])


class TestNISDeterminismAndPowerAdequate:
    """NIS box integration is deterministic and at-MDV fits report adequate power."""

    @pytest.mark.skipif(
        not _MVN_CDF_SUPPORTS_RNG,
        reason="SciPy < 1.16 cannot seed multivariate_normal.cdf",
    )
    def test_nis_fit_and_power_at_are_deterministic(self, twfe_long_pre_results):
        pt = PreTrendsPower(alpha=0.05, power=0.80, pretest_form="nis")
        runs = [pt.fit(twfe_long_pre_results) for _ in range(5)]

        mdvs = [r.mdv for r in runs]
        powers = [r.power for r in runs]
        probs = [r.nis_box_probability for r in runs]
        assert len(set(mdvs)) == 1
        assert len(set(powers)) == 1
        assert len(set(probs)) == 1

        at_vals = [runs[0].power_at(0.2) for _ in range(5)]
        assert len(set(at_vals)) == 1

    def test_default_fit_at_mdv_is_consistently_adequate(self, twfe_long_pre_results):
        pt = PreTrendsPower(alpha=0.05, power=0.80, pretest_form="nis")
        for _ in range(10):
            res = pt.fit(twfe_long_pre_results)
            assert res.power_adequate is True
            assert "meets target" in res.summary()
            assert "below target" not in res.summary()

        # Explicit underpowered M stays inadequate
        under = pt.fit(twfe_long_pre_results, M=0.5 * res.mdv)
        assert under.power_adequate is False
        assert "below target" in under.summary()

    @staticmethod
    def _stored(power, mdv, M, pretest_form="nis"):
        return PreTrendsPowerResults(
            power=power,
            mdv=mdv,
            violation_magnitude=M,
            violation_type="linear",
            alpha=0.05,
            target_power=0.80,
            n_pre_periods=2,
            test_statistic=float("nan"),
            critical_value=1.96,
            noncentrality=float("nan"),
            pre_period_effects=np.zeros(2),
            pre_period_ses=np.ones(2),
            vcov=np.eye(2),
            pretest_form=pretest_form,
        )

    def test_power_adequate_rule(self):
        # Power meets the target: adequate, whatever the MDV says.
        assert self._stored(0.9063, float("inf"), 50_000.0).power_adequate is True
        assert self._stored(0.80, 0.5, 0.4).power_adequate is True
        # Just below the target at or beyond the MDV: integration error.
        assert self._stored(0.80 - 2e-5, 0.5, 0.5).power_adequate is True
        assert self._stored(0.80 - 2e-5, 0.5, -0.5).power_adequate is True
        # The band includes its lower endpoint.
        edge = 0.80 - _ADEQUACY_BAND
        assert self._stored(edge, 0.5, 0.5).power_adequate is True
        assert self._stored(np.nextafter(edge, 0.0), 0.5, 0.5).power_adequate is False
        # Just below the target short of the MDV, or clearly below: not adequate.
        assert self._stored(0.80 - 2e-5, 0.5, 0.4999).power_adequate is False
        assert self._stored(0.79, 0.5, 0.6).power_adequate is False
        assert self._stored(0.80 - 2e-5, float("inf"), 3.0).power_adequate is False
        assert self._stored(0.80 - 2e-5, float("nan"), 1.0).power_adequate is False
        assert self._stored(float("nan"), 0.5, 1.0).power_adequate is False
        # Wald power has no integration error: the band does not apply, so a
        # rank-deficient covariance's near-zero MDV cannot be certified.
        assert self._stored(0.80 - 2e-5, 0.5, 0.5, "wald").power_adequate is False
        assert self._stored(0.80 - 2.5e-15, 1.5e-8, 1.5e-8, "wald").power_adequate is False
        assert self._stored(0.80, 0.5, 0.5, "wald").power_adequate is True

    def test_rescaled_outcome_keeps_the_power_verdict(self, twfe_long_pre_results):
        # Multiplying the outcome by 1e5 multiplies the MDV by 1e5 and keeps
        # the power verdict at a proportionally scaled magnitude.
        df = generate_did_data(
            n_units=50, n_periods=8, treatment_period=6, treatment_effect=2.0, seed=20261024
        )
        df["outcome"] = df["outcome"] * 1e5
        scaled = TwoWayFixedEffects().fit(
            df,
            outcome="outcome",
            treatment="treated",
            time="period",
            event_study=True,
            spec="pooled",
            post_periods=[6, 7],
            reference_period=5,
        )
        pt = PreTrendsPower(alpha=0.05, power=0.80, pretest_form="nis")
        unscaled_mdv = pt.fit(twfe_long_pre_results).mdv
        # rel=1e-4: SciPy < 1.16 cannot seed the integration (about 5e-6 here).
        assert pt.fit(scaled).mdv == pytest.approx(1e5 * unscaled_mdv, rel=1e-4)
        res = pt.fit(scaled, M=2e5 * unscaled_mdv)
        assert res.power > 0.80
        assert res.power_adequate is True
        assert "meets target" in res.summary()

    @pytest.mark.parametrize("pretest_form", ["nis", "wald"])
    def test_power_curve_rescales_with_the_outcome(self, twfe_long_pre_results, pretest_form):
        df = generate_did_data(
            n_units=50, n_periods=8, treatment_period=6, treatment_effect=2.0, seed=20261024
        )
        df["outcome"] = df["outcome"] * 1e5
        scaled = TwoWayFixedEffects().fit(
            df,
            outcome="outcome",
            treatment="treated",
            time="period",
            event_study=True,
            spec="pooled",
            post_periods=[6, 7],
            reference_period=5,
        )
        pt = PreTrendsPower(alpha=0.05, power=0.80, pretest_form=pretest_form)
        base = pt.power_curve(twfe_long_pre_results)
        big = pt.power_curve(scaled)
        # rel / abs 1e-4: SciPy < 1.16 cannot seed the NIS integration.
        assert big.M_values[-1] == pytest.approx(2.5 * big.mdv, rel=1e-12)
        np.testing.assert_allclose(big.M_values, 1e5 * base.M_values, rtol=1e-4)
        np.testing.assert_allclose(big.powers, base.powers, atol=1e-4)

    @staticmethod
    def _flipping_power(monkeypatch, power_at):
        # Repeated evaluations of the same magnitude return ``power_at(M, k)``
        # for the k-th call, mimicking unseeded integration noise.
        calls = {}

        def fake(self, M, weights, vcov):
            k = calls.get(M, 0)
            calls[M] = k + 1
            return power_at(M, k), float("nan"), float("nan"), 1.96

        monkeypatch.setattr(PreTrendsPower, "_compute_power_nis", fake)

    def test_infinite_mdv_falls_back_to_the_largest_standard_error(
        self, twfe_long_pre_results, monkeypatch
    ):
        # An infinite MDV is not trusted by the band: the default fit evaluates
        # one standard error and the computed power (about 17%) decides.
        monkeypatch.setattr(
            PreTrendsPower, "_compute_mdv_nis", lambda self, weights, vcov: float("inf")
        )
        pt = PreTrendsPower(alpha=0.05, power=0.80, pretest_form="nis", violation_type="constant")
        res = pt.fit(twfe_long_pre_results, pre_periods=[4])
        se = float(np.sqrt(res.vcov[0, 0]))
        z = stats.norm.ppf(0.975)
        expected = 1.0 - (stats.norm.cdf(z - 1.0) - stats.norm.cdf(-z - 1.0))
        assert np.isinf(res.mdv)
        assert res.violation_magnitude == pytest.approx(se, rel=1e-12)
        assert res.power == pytest.approx(expected, abs=1e-6)
        assert res.power_adequate is False

    def test_mdv_search_evaluates_a_doubling_endpoint_once(self, monkeypatch):
        # Power reaches the target exactly at M = 1 (a doubling endpoint): the
        # first evaluation there is just above the target, later ones just
        # below. Evaluating it twice used to return inf.
        def power_at(M, k):
            if M < 1.0:
                return 0.5
            return 0.8 + 1e-6 if k == 0 else 0.8 - 1e-6

        self._flipping_power(monkeypatch, power_at)
        pt = PreTrendsPower(alpha=0.05, power=0.80, pretest_form="nis")
        mdv = pt._compute_mdv_nis(np.array([1.0]), np.array([[1.0]]))
        assert mdv == pytest.approx(1.0, abs=1e-9)

    def test_mdv_search_evaluates_the_null_endpoint_once(self, monkeypatch):
        # Power at M = 0 is just below the target on the first evaluation and
        # just above on later ones. Evaluating it twice used to return the
        # upper bracket end (1.0) instead of a root near 0.
        def power_at(M, k):
            if M == 0.0:
                return 0.2 - 1e-6 if k == 0 else 0.2 + 1e-6
            return 0.9

        self._flipping_power(monkeypatch, power_at)
        pt = PreTrendsPower(alpha=0.05, power=0.20, pretest_form="nis")
        mdv = pt._compute_mdv_nis(np.array([1.0]), np.array([[1.0]]))
        assert 0.0 <= mdv < 1e-9

    def test_wald_power_above_a_target_below_alpha_is_adequate(self, twfe_long_pre_results):
        pt = PreTrendsPower(alpha=0.10, power=0.05, pretest_form="wald")
        res = pt.fit(twfe_long_pre_results, M=0.0)
        assert res.power == res.alpha
        assert res.power_adequate is True
        # MDV 0: the summary says the target is met with no violation.
        assert res.mdv == 0.0
        assert "met with no violation" in res.summary()

    @pytest.mark.parametrize("pretest_form", ["nis", "wald"])
    @pytest.mark.parametrize("violation_type", ["linear", "constant", "last_period"])
    def test_power_adequate_agrees_with_power_away_from_target(
        self, twfe_long_pre_results, pretest_form, violation_type
    ):
        pt = PreTrendsPower(
            alpha=0.05, power=0.80, pretest_form=pretest_form, violation_type=violation_type
        )
        mdv = pt.fit(twfe_long_pre_results).mdv
        assert np.isfinite(mdv) and mdv > 0
        for factor in (0.25, 0.5, 0.9, 1.1, 2.0, 4.0):
            res = pt.fit(twfe_long_pre_results, M=factor * mdv)
            assert res.power_adequate is (factor >= 1.0)
            assert res.power_adequate is bool(res.power >= 0.80)

    def test_huge_standard_error_gets_its_mdv(self):
        # One pre-period with standard error 1e4: the search runs in
        # standard-error units, so the MDV is found (it used to stop at an
        # absolute cap of 1000 and report inf) and the default fit is adequate.
        rows = {
            0: (0.0, 1e4, 0.0, 1.0, (-2e4, 2e4)),
            2: (1.0, 1.0, 1.0, 0.3, (-1.0, 3.0)),
        }
        surface = calendar_surface(rows, reference=1, post_periods=[2], vcov=np.diag([1e8, 1.0]))
        res = PreTrendsPower(alpha=0.05, power=0.99, pretest_form="nis").fit(surface)
        assert res.mdv == pytest.approx(1e4 * _one_period_nis_shift(0.05, 0.99), rel=1e-9)
        assert res.power == pytest.approx(0.99, abs=1e-9)
        assert res.power_adequate is True

    @pytest.mark.parametrize("scale", [1.0, 9e-11, 1e-11, 1e5, 1e8])
    def test_one_period_mdv_matches_closed_form_at_any_outcome_scale(self, scale):
        # One tested pre-period: NIS power is 1 - [Phi(z - M/se) - Phi(-z - M/se)],
        # so the MDV is se times a unit-free shift, whatever the outcome units.
        df = generate_did_data(
            n_units=50, n_periods=8, treatment_period=6, treatment_effect=2.0, seed=20261024
        )
        df["outcome"] = df["outcome"] * scale
        fitted = TwoWayFixedEffects().fit(
            df,
            outcome="outcome",
            treatment="treated",
            time="period",
            event_study=True,
            spec="pooled",
            post_periods=[6, 7],
            reference_period=5,
        )
        pt = PreTrendsPower(alpha=0.05, power=0.80, pretest_form="nis", violation_type="constant")
        res = pt.fit(fitted, pre_periods=[4])
        se = float(np.sqrt(res.vcov[0, 0]))
        assert res.mdv == pytest.approx(se * _one_period_nis_shift(0.05, 0.80), rel=1e-9)
        assert res.power == pytest.approx(0.80, abs=1e-9)
        assert res.power_adequate is True
        # A magnitude with exact power 0.7991 is reported below the target.
        short = se * _one_period_nis_shift(0.05, 0.7991)
        below = pt.fit(fitted, M=short, pre_periods=[4])
        assert below.power == pytest.approx(0.7991, abs=1e-9)
        assert below.power_adequate is False


class TestUndefinedSurveyDf:
    """An event study whose survey design supports no inference (issue #1086)."""

    @staticmethod
    def _panel(noise, distinct=False):
        rng = np.random.default_rng(0)
        rows = []
        for u in range(60):
            g = (0, 4, 6)[u % 3]
            fe = rng.normal()
            for t in range(1, 9):
                y = fe + 0.3 * t + 2.0 * (g > 0 and t >= g) + noise * rng.normal()
                rows.append((u, t, g, y))
        df = pd.DataFrame(rows, columns=["unit", "time", "g", "y"])
        df["w"] = 1.0
        for r in range(6):
            df[f"r{r}"] = np.where(df["unit"] % 6 == r, 0.0, 1.2) if distinct else 1.1
        return df

    @staticmethod
    def _fit(df, estimator="cs"):
        from diff_diff import CallawaySantAnna, SunAbraham, SurveyDesign

        design = SurveyDesign(
            weights="w",
            replicate_weights=[f"r{r}" for r in range(6)],
            replicate_method="JK1",
            mse=True,
        )
        est = SunAbraham() if estimator == "sa" else CallawaySantAnna(base_period="universal")
        return est.fit(
            df, outcome="y", unit="unit", time="time", first_treat="g", survey_design=design
        )

    @pytest.mark.parametrize("noise", [0.0, 1.0])
    def test_container_is_refused(self, noise):
        surface = self._fit(self._panel(noise)).aggregate("event_study")
        assert np.isnan(surface.p_value[~surface.is_reference]).all()
        with pytest.raises(ValueError, match="degrees of freedom .* undefined"):
            PreTrendsPower().fit(surface)

    def test_sun_abraham_results_are_refused(self):
        with pytest.raises(ValueError, match="degrees of freedom .* undefined"):
            PreTrendsPower().fit(self._fit(self._panel(1.0), "sa"))

    def test_distinct_replicates_are_admitted(self):
        surface = self._fit(self._panel(1.0, distinct=True)).aggregate("event_study")
        assert PreTrendsPower().fit(surface).mdv > 1e-6

    def test_twfe_event_study_is_refused(self):
        from diff_diff import SurveyDesign, TwoWayFixedEffects

        df = self._panel(1.0)
        df = df[df["g"] != 6].assign(d=lambda x: (x["g"] > 0).astype(int))
        for r in range(6):  # identical columns, not proportional to the weights
            df[f"r{r}"] = np.where(df["unit"] % 6 == 0, 2.0, 1.0)
        design = SurveyDesign(
            weights="w",
            replicate_weights=[f"r{r}" for r in range(6)],
            replicate_method="JK1",
            mse=True,
        )
        surface = TwoWayFixedEffects().fit(
            df,
            outcome="y",
            treatment="d",
            time="time",
            unit="unit",
            event_study=True,
            post_periods=[4, 5, 6, 7, 8],
            reference_period=3,
            survey_design=design,
        )
        assert surface.df_survey == 0 and np.nanmax(surface.se) > 1e-3
        with pytest.raises(ValueError, match="degrees of freedom .* undefined"):
            PreTrendsPower().fit(surface)

    @pytest.mark.parametrize("estimator", ["cs", "sa"])
    def test_bootstrap_with_one_psu_per_stratum_is_read(self, estimator):
        from diff_diff import CallawaySantAnna, SunAbraham, SurveyDesign

        design = SurveyDesign(weights="w", strata="unit", psu="unit", lonely_psu="adjust")
        cs = CallawaySantAnna(base_period="universal", n_bootstrap=60, seed=1)
        est = SunAbraham(n_bootstrap=30, seed=1) if estimator == "sa" else cs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = est.fit(
                self._panel(1.0),
                outcome="y",
                unit="unit",
                time="time",
                first_treat="g",
                survey_design=design,
            )
            fitted = fitted if estimator == "sa" else fitted.aggregate("event_study")
            assert np.isfinite(PreTrendsPower().fit(fitted).mdv)
