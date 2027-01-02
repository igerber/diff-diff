"""
Unit and integration tests for ContinuousDiD estimator.
"""

import contextlib
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from diff_diff.continuous_did import ContinuousDiD
from diff_diff.continuous_did_bspline import (
    bspline_derivative_design_matrix,
    bspline_design_matrix,
    build_bspline_basis,
    default_dose_grid,
)
from diff_diff.continuous_did_results import ContinuousDiDResults
from diff_diff.prep_dgp import generate_continuous_did_data
from diff_diff.utils import rounding_screen_off
from tests._cdid_leverage_oracle import absorbed, dose_fit, hc2
from tests.conftest import assert_nan_inference

# =============================================================================
# B-Spline Basis Tests
# =============================================================================


class TestBSplineBasis:
    """Test B-spline utility functions."""

    def test_knot_construction_no_interior(self):
        dose = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        knots, deg = build_bspline_basis(dose, degree=3, num_knots=0)
        assert deg == 3
        # Boundary knots repeated degree+1 times
        assert knots[0] == 1.0
        assert knots[-1] == 5.0
        assert len(knots) == 3 + 1 + 3 + 1  # (degree+1)*2

    def test_knot_construction_with_interior(self):
        dose = np.linspace(1, 10, 100)
        knots, deg = build_bspline_basis(dose, degree=3, num_knots=2)
        # Interior knots at 1/3 and 2/3 quantiles
        n_expected = 2 * (3 + 1) + 2  # boundary + interior
        assert len(knots) == n_expected

    def test_design_matrix_shape(self):
        dose = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        knots, deg = build_bspline_basis(dose, degree=3, num_knots=0)
        B = bspline_design_matrix(dose, knots, deg, include_intercept=True)
        n_basis = len(knots) - deg - 1  # Total basis functions
        assert B.shape == (5, n_basis)  # Same columns (intercept replaces first)

    def test_design_matrix_intercept_column(self):
        dose = np.linspace(1, 5, 20)
        knots, deg = build_bspline_basis(dose, degree=3, num_knots=0)
        B = bspline_design_matrix(dose, knots, deg, include_intercept=True)
        # First column should be all ones
        np.testing.assert_array_equal(B[:, 0], np.ones(20))

    def test_design_matrix_no_intercept(self):
        dose = np.linspace(1, 5, 20)
        knots, deg = build_bspline_basis(dose, degree=3, num_knots=0)
        B_no = bspline_design_matrix(dose, knots, deg, include_intercept=False)
        n_basis = len(knots) - deg - 1
        assert B_no.shape == (20, n_basis)
        # First column should NOT be all ones
        assert not np.allclose(B_no[:, 0], 1.0)

    def test_derivative_numerical_check(self):
        """Verify B-spline derivatives match finite differences."""
        dose = np.linspace(1, 5, 50)
        knots, deg = build_bspline_basis(dose, degree=3, num_knots=1)

        # Evaluate at interior points (avoid boundaries)
        x = np.linspace(1.5, 4.5, 30)
        dB = bspline_derivative_design_matrix(x, knots, deg, include_intercept=True)

        # Finite difference check
        h = 1e-6
        x_plus = x + h
        x_minus = x - h
        B_plus = bspline_design_matrix(x_plus, knots, deg, include_intercept=True)
        B_minus = bspline_design_matrix(x_minus, knots, deg, include_intercept=True)
        fd = (B_plus - B_minus) / (2 * h)

        # Intercept derivative should be 0
        np.testing.assert_allclose(dB[:, 0], 0.0, atol=1e-10)
        # Other columns should match finite differences
        np.testing.assert_allclose(dB[:, 1:], fd[:, 1:], atol=1e-4)

    def test_partition_of_unity(self):
        """B-spline basis without intercept should sum to ~1 at interior points."""
        dose = np.linspace(1, 5, 50)
        knots, deg = build_bspline_basis(dose, degree=3, num_knots=2)
        x = np.linspace(1.1, 4.9, 30)
        B = bspline_design_matrix(x, knots, deg, include_intercept=False)
        row_sums = B.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)

    def test_linear_basis(self):
        """Degree 1 with 0 knots: 2 basis functions (intercept + linear)."""
        dose = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        knots, deg = build_bspline_basis(dose, degree=1, num_knots=0)
        B = bspline_design_matrix(dose, knots, deg, include_intercept=True)
        assert B.shape[1] == 2  # intercept + 1 basis fn


# ---------------------------------------------------------------------------
# Finding #12 (axis C, silent-failures audit). Previously
# `bspline_derivative_design_matrix` silently swallowed ValueError in the
# per-basis derivative loop, leaving affected columns of the derivative
# design matrix as zero with no user-visible signal. ContinuousDiD's
# analytical inference then fed a biased dPsi into downstream SE
# computation. The fix aggregates failed-basis indices and emits ONE
# UserWarning naming them.
# ---------------------------------------------------------------------------


class TestBSplineDerivativeDegenerateBasis:
    def test_single_dose_is_silent(self):
        """All-identical knots (single dose value) is a well-defined
        degenerate case — derivatives are mathematically zero and the
        function returns silently. Regression-guard the existing contract."""
        x = np.array([3.0, 3.0, 3.0, 3.0])
        knots = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0])  # all identical
        import warnings as _w

        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            dB = bspline_derivative_design_matrix(x, knots, degree=3, include_intercept=True)
        deriv_warnings = [
            w for w in caught if "B-spline derivative construction failed" in str(w.message)
        ]
        assert deriv_warnings == [], (
            "All-identical knots should be handled silently (mathematically "
            "well-defined zero-derivative case); warning fired unexpectedly: "
            f"{[str(w.message) for w in deriv_warnings]}"
        )
        np.testing.assert_array_equal(dB, np.zeros_like(dB))

    def test_valueerror_from_bspline_emits_aggregate_warning(self):
        """When BSpline construction raises ValueError for some basis
        functions (malformed knot vector, etc.), the new aggregate
        UserWarning must fire naming the affected indices."""
        from unittest.mock import patch

        import diff_diff.continuous_did_bspline as bspline_mod

        dose = np.linspace(1, 5, 30)
        knots, deg = build_bspline_basis(dose, degree=3, num_knots=1)
        x = np.linspace(1.5, 4.5, 20)

        # Force ValueError on basis indices 1 and 3 only; the rest run
        # through normally. This is the partial-failure mode the audit
        # called out.
        real_bspline = bspline_mod.BSpline
        call_counter = {"n": 0}

        def flaky_bspline(knots, c, degree):
            # c is a one-hot vector; the index set to 1 is the basis j
            j = int(np.argmax(c))
            call_counter["n"] += 1
            if j in (1, 3):
                raise ValueError(f"forced test failure for basis j={j}")
            return real_bspline(knots, c, degree)

        import warnings as _w

        with patch.object(bspline_mod, "BSpline", side_effect=flaky_bspline):
            with _w.catch_warnings(record=True) as caught:
                _w.simplefilter("always")
                dB = bspline_derivative_design_matrix(x, knots, degree=deg, include_intercept=True)

        deriv_warnings = [
            w for w in caught if "B-spline derivative construction failed" in str(w.message)
        ]
        assert len(deriv_warnings) == 1, (
            f"Expected exactly one aggregate warning, got {len(deriv_warnings)}: "
            f"{[str(w.message) for w in deriv_warnings]}"
        )
        msg = str(deriv_warnings[0].message)
        # Message must name the failed basis indices so the user can debug.
        assert "[1, 3]" in msg, f"Expected indices [1, 3] in warning; got: {msg}"
        assert "2 of" in msg, f"Expected failure count '2 of ...' in warning; got: {msg}"
        # Affected columns should be zero.
        # With include_intercept=True, column 0 is always zero (intercept
        # derivative) and basis index j is at dB column j (the drop-first
        # then prepend-zeros logic keeps the same per-j mapping for j>=1).
        np.testing.assert_array_equal(dB[:, 1], np.zeros(len(x)))  # failed basis j=1
        np.testing.assert_array_equal(dB[:, 3], np.zeros(len(x)))  # failed basis j=3

        # Unaffected columns must match the un-patched baseline exactly
        # (except columns 1 and 3 which were forced to zero). This guards
        # a regression that would zero or corrupt the entire derivative
        # matrix on any ValueError.
        dB_baseline = bspline_derivative_design_matrix(x, knots, degree=deg, include_intercept=True)
        for col in range(dB.shape[1]):
            if col in (1, 3):
                continue
            np.testing.assert_array_equal(
                dB[:, col],
                dB_baseline[:, col],
                err_msg=f"Unaffected column {col} diverges from baseline",
            )
        # At least one non-intercept, non-failed column must be non-zero,
        # confirming the function still produces meaningful derivatives.
        non_failed_cols = [c for c in range(1, dB.shape[1]) if c not in (1, 3)]
        assert any(np.any(dB[:, c] != 0) for c in non_failed_cols), (
            "Expected at least one unaffected non-intercept column to have "
            "non-zero derivatives; got all-zero dB outside failed cols."
        )

    def test_clean_knots_emit_no_warning(self):
        """Well-formed knot vector → no ValueError path taken → no
        warning. Regression-guard the happy path."""
        dose = np.linspace(1, 5, 50)
        knots, deg = build_bspline_basis(dose, degree=3, num_knots=2)
        x = np.linspace(1.5, 4.5, 30)
        import warnings as _w

        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            bspline_derivative_design_matrix(x, knots, deg, include_intercept=True)
        deriv_warnings = [
            w for w in caught if "B-spline derivative construction failed" in str(w.message)
        ]
        assert deriv_warnings == []


class TestDoseGrid:
    """Test dose grid computation."""

    def test_default_grid_size(self):
        dose = np.random.default_rng(42).lognormal(0.5, 0.5, size=100)
        grid = default_dose_grid(dose)
        assert len(grid) == 90  # quantiles 0.10 to 0.99

    def test_default_grid_sorted(self):
        dose = np.random.default_rng(42).lognormal(0.5, 0.5, size=100)
        grid = default_dose_grid(dose)
        assert np.all(np.diff(grid) >= 0)

    def test_custom_grid_passthrough(self):
        custom = np.array([1.0, 2.0, 3.0])
        est = ContinuousDiD(dvals=custom)
        np.testing.assert_array_equal(est.dvals, custom)

    def test_empty_dose(self):
        grid = default_dose_grid(np.array([0.0, 0.0]))
        assert len(grid) == 0


# =============================================================================
# ContinuousDiD Estimator Tests
# =============================================================================


class TestContinuousDiDInit:
    """Test constructor, get_params, set_params."""

    def test_default_params(self):
        est = ContinuousDiD()
        params = est.get_params()
        assert params["degree"] == 3
        assert params["num_knots"] == 0
        assert params["control_group"] == "never_treated"
        assert params["alpha"] == 0.05
        assert params["n_bootstrap"] == 0

    def test_set_params(self):
        est = ContinuousDiD()
        est.set_params(degree=1, num_knots=2)
        assert est.degree == 1
        assert est.num_knots == 2

    def test_set_invalid_param(self):
        est = ContinuousDiD()
        with pytest.raises(ValueError, match="Unknown parameter"):
            est.set_params(nonexistent_param=42)


class TestContinuousDiDDataValidation:
    """Test data validation in fit()."""

    def test_missing_column(self):
        data = pd.DataFrame({"unit": [1], "period": [1], "outcome": [1.0]})
        est = ContinuousDiD()
        with pytest.raises(ValueError, match="Column.*not found"):
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")

    def test_non_time_invariant_dose(self):
        data = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "period": [1, 2, 1, 2],
                "outcome": [1.0, 2.0, 1.0, 2.0],
                "first_treat": [2, 2, 0, 0],
                "dose": [1.0, 2.0, 0.0, 0.0],  # Dose changes over time!
            }
        )
        est = ContinuousDiD()
        with pytest.raises(ValueError, match="time-invariant"):
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")

    def test_drop_zero_dose_treated(self):
        """Units with positive first_treat but zero dose should be dropped."""
        # Need enough treated units for OLS: degree=1 → 2 basis fns → need >2 treated
        rows = []
        uid = 0
        # 1 treated unit with zero dose (should be dropped)
        rows += [
            {"unit": uid, "period": 1, "outcome": 1.0, "first_treat": 2, "dose": 0.0},
            {"unit": uid, "period": 2, "outcome": 3.0, "first_treat": 2, "dose": 0.0},
        ]
        uid += 1
        # 4 treated units with positive dose (should remain)
        for d in [1.0, 2.0, 3.0, 4.0]:
            rows += [
                {"unit": uid, "period": 1, "outcome": 0.0, "first_treat": 2, "dose": d},
                {"unit": uid, "period": 2, "outcome": 2 * d, "first_treat": 2, "dose": d},
            ]
            uid += 1
        # 3 control units
        for _ in range(3):
            rows += [
                {"unit": uid, "period": 1, "outcome": 0.0, "first_treat": 0, "dose": 0.0},
                {"unit": uid, "period": 2, "outcome": 0.0, "first_treat": 0, "dose": 0.0},
            ]
            uid += 1

        data = pd.DataFrame(rows)
        est = ContinuousDiD(degree=1, num_knots=0)
        with pytest.warns(UserWarning, match="Dropping.*units"):
            results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        # Unit 0 dropped (zero dose but treated), 4 treated remain
        assert results.n_treated_units == 4

    def test_unbalanced_panel_error(self):
        data = pd.DataFrame(
            {
                "unit": [1, 1, 2],
                "period": [1, 2, 1],
                "outcome": [1.0, 2.0, 1.0],
                "first_treat": [2, 2, 0],
                "dose": [1.0, 1.0, 0.0],
            }
        )
        est = ContinuousDiD()
        with pytest.raises(ValueError, match="[Uu]nbalanced"):
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")

    def test_unbalanced_panel_same_count_different_periods(self):
        """Units with same period count but different periods should be caught."""
        data = pd.DataFrame(
            {
                "unit": [1, 1, 1, 2, 2, 2],
                "period": [1, 2, 3, 1, 2, 4],  # Same count (3) but unit 2 has {1,2,4} vs {1,2,3}
                "outcome": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
                "first_treat": [2, 2, 2, 0, 0, 0],
                "dose": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            }
        )
        est = ContinuousDiD()
        with pytest.raises(ValueError, match="[Uu]nbalanced"):
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")

    def test_fit_time_aggregate_kwarg_removed(self):
        """4.0: the fit-time ``aggregate=`` keyword is gone (native TypeError);
        the event study is a post-fit ``results.aggregate("event_study")``."""
        data = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "period": [1, 2, 1, 2],
                "outcome": [1.0, 2.0, 1.0, 2.0],
                "first_treat": [2, 2, 0, 0],
                "dose": [1.0, 1.0, 0.0, 0.0],
            }
        )
        est = ContinuousDiD()
        with pytest.raises(TypeError, match="unexpected keyword argument 'aggregate'"):
            est.fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                aggregate="event_study",
            )

    def test_no_never_treated_error(self):
        data = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "period": [1, 2, 1, 2],
                "outcome": [1.0, 3.0, 1.0, 4.0],
                "first_treat": [2, 2, 2, 2],
                "dose": [1.0, 1.0, 2.0, 2.0],
            }
        )
        est = ContinuousDiD(control_group="never_treated")
        with pytest.raises(ValueError, match="[Nn]ever-treated"):
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")


class TestContinuousDiDFit:
    """Test basic fit returns correct types and shapes."""

    @pytest.fixture
    def basic_data(self):
        return generate_continuous_did_data(n_units=100, n_periods=3, seed=42, noise_sd=0.5)

    def test_fit_returns_results(self, basic_data):
        est = ContinuousDiD()
        results = est.fit(basic_data, "outcome", "unit", "period", "first_treat", "dose")
        assert isinstance(results, ContinuousDiDResults)

    def test_dose_response_shapes(self, basic_data):
        est = ContinuousDiD()
        results = est.fit(basic_data, "outcome", "unit", "period", "first_treat", "dose")
        n_grid = len(results.dose_grid)
        assert results.dose_response_att.effects.shape == (n_grid,)
        assert results.dose_response_acrt.effects.shape == (n_grid,)
        assert results.dose_response_att.se.shape == (n_grid,)
        assert results.dose_response_acrt.se.shape == (n_grid,)

    def test_overall_parameters(self, basic_data):
        est = ContinuousDiD()
        results = est.fit(basic_data, "outcome", "unit", "period", "first_treat", "dose")
        assert np.isfinite(results.att)
        assert np.isfinite(results.overall_acrt)

    def test_group_time_effects_populated(self, basic_data):
        est = ContinuousDiD()
        results = est.fit(basic_data, "outcome", "unit", "period", "first_treat", "dose")
        assert len(results.group_time_effects) > 0

    def test_results_contain_init_params(self, basic_data):
        est = ContinuousDiD(
            base_period="universal",
            anticipation=0,
            n_bootstrap=49,
            bootstrap_weights="mammen",
            seed=123,
            rank_deficient_action="error",
        )
        results = est.fit(basic_data, "outcome", "unit", "period", "first_treat", "dose")
        assert results.base_period == "universal"
        assert results.anticipation == 0
        assert results.n_bootstrap == 49
        assert results.bootstrap_weights == "mammen"
        assert results.seed == 123
        assert results.rank_deficient_action == "error"

    def test_not_yet_treated_control(self):
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=4,
            cohort_periods=[2, 3],
            seed=42,
        )
        est = ContinuousDiD(control_group="not_yet_treated")
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        assert isinstance(results, ContinuousDiDResults)


class TestContinuousDiDResults:
    """Test results object methods."""

    @pytest.fixture
    def results(self):
        data = generate_continuous_did_data(n_units=100, n_periods=3, seed=42, noise_sd=0.1)
        est = ContinuousDiD(n_bootstrap=49, seed=42)
        return est.fit(data, "outcome", "unit", "period", "first_treat", "dose")

    def test_summary(self, results):
        s = results.summary()
        assert "ATT_loc" in s
        assert "ACRT_glob" in s
        assert "Continuous" in s

    def test_print_summary(self, results, capsys):
        results.print_summary()
        captured = capsys.readouterr()
        assert "ATT_loc" in captured.out

    def test_to_dataframe_dose_response(self, results):
        df = results.to_dataframe(level="dose_response")
        assert "dose" in df.columns
        assert "att" in df.columns
        assert "acrt" in df.columns
        assert len(df) == len(results.dose_grid)

    def test_to_dataframe_group_time(self, results):
        df = results.to_dataframe(level="group_time")
        assert "group" in df.columns
        assert "time" in df.columns
        assert "att_glob" in df.columns

    def test_to_dataframe_event_study_bootstrapped_populated(self, results):
        """A bootstrapped fit materializes the event-study surface at fit
        time (4.0: always, no fit-time kwarg); since 8b (M-093) the level
        frame IS the relayed container's unified frame, bit-equal."""
        assert results.event_study_effects is not None
        df = results.to_dataframe(level="event_study")
        es = results.aggregate("event_study")
        pd.testing.assert_frame_equal(df, es.to_dataframe())

    def test_to_dataframe_invalid_level(self, results):
        with pytest.raises(ValueError, match="Unknown level"):
            results.to_dataframe(level="invalid")

    def test_is_significant(self, results):
        assert isinstance(results.is_significant, bool)

    def test_significance_stars(self, results):
        stars = results.significance_stars
        assert stars in ("", ".", "*", "**", "***")

    def test_repr(self, results):
        r = repr(results)
        assert "ContinuousDiDResults" in r


class TestDoseAggregation:
    """Test dose-response aggregation across (g,t) cells."""

    def test_multi_period_aggregation(self):
        data = generate_continuous_did_data(
            n_units=200,
            n_periods=5,
            cohort_periods=[2, 4],
            seed=42,
            noise_sd=0.1,
        )
        est = ContinuousDiD(degree=1, num_knots=0)
        results = est.fit(
            data,
            "outcome",
            "unit",
            "period",
            "first_treat",
            "dose",
        )
        # With linear DGP (ATT(d) = 1 + 2d) and degree=1, should recover well
        # ACRT should be close to 2.0
        assert abs(results.overall_acrt - 2.0) < 0.3

    def test_single_cohort_aggregation(self):
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=3,
            seed=42,
            noise_sd=0.1,
        )
        est = ContinuousDiD(degree=1, num_knots=0)
        results = est.fit(
            data,
            "outcome",
            "unit",
            "period",
            "first_treat",
            "dose",
        )
        assert len(results.groups) == 1
        assert np.isfinite(results.att)


class TestEventStudyAggregation:
    """Test event-study aggregation path."""

    def test_event_study_computed(self):
        data = generate_continuous_did_data(
            n_units=200,
            n_periods=5,
            cohort_periods=[2, 4],
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(n_bootstrap=49, seed=42)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        # bootstrapped fits materialize the event-study surface at fit time
        # and the post-fit container relays it
        assert results.event_study_effects is not None
        es = results.aggregate("event_study")
        # Should have pre and post relative periods
        rel_periods = sorted(results.event_study_effects.keys())
        assert min(rel_periods) < 0  # Pre-treatment
        assert max(rel_periods) >= 0  # Post-treatment
        assert sorted(int(e) for e in es.event_time) == rel_periods

    def test_event_study_to_dataframe(self):
        data = generate_continuous_did_data(
            n_units=200,
            n_periods=4,
            cohort_periods=[2, 3],
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD()
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        # analytic fits leave the legacy fit-time field None; the surface is
        # the post-fit container, which to_dataframe(level="event_study")
        # now relays (M-093 8b) instead of raising.
        assert results.event_study_effects is None
        df = results.aggregate("event_study").to_dataframe()
        assert "event_time" in df.columns
        assert "att" in df.columns
        pd.testing.assert_frame_equal(results.to_dataframe(level="event_study"), df)

    def test_event_study_not_yet_treated(self):
        """Event study with control_group='not_yet_treated' and analytic SE."""
        data = generate_continuous_did_data(
            n_units=200,
            n_periods=5,
            cohort_periods=[2, 4],
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(control_group="not_yet_treated", n_bootstrap=0)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        es = results.aggregate("event_study").to_dataframe()
        rel_periods = sorted(es["event_time"])
        assert min(rel_periods) < 0  # Pre-treatment
        assert max(rel_periods) >= 0  # Post-treatment
        assert np.isfinite(es["att"]).all(), "effect is NaN for some bin"
        assert np.isfinite(es["se"]).all(), "SE is NaN for some bin"

    def test_event_study_universal_base_period(self):
        """Event study with base_period='universal' and analytic SE."""
        data = generate_continuous_did_data(
            n_units=200,
            n_periods=5,
            cohort_periods=[2, 4],
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(base_period="universal", n_bootstrap=0)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        es = results.aggregate("event_study").to_dataframe()
        rel_periods = sorted(es["event_time"])
        assert min(rel_periods) < 0  # Pre-treatment
        assert max(rel_periods) >= 0  # Post-treatment
        assert np.isfinite(es["att"]).all(), "effect is NaN for some bin"
        assert np.isfinite(es.loc[~es["is_reference"], "se"]).all(), "SE is NaN for some bin"

    def test_event_study_not_yet_treated_bootstrap(self, ci_params):
        """Event study with not_yet_treated control group and bootstrap SE."""
        n_boot = ci_params.bootstrap(99)
        data = generate_continuous_did_data(
            n_units=200,
            n_periods=5,
            cohort_periods=[2, 4],
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(
            control_group="not_yet_treated",
            n_bootstrap=n_boot,
            seed=42,
        )
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        # bootstrapped fits populate the surface at fit time
        assert results.event_study_effects is not None
        rel_periods = sorted(results.event_study_effects.keys())
        assert min(rel_periods) < 0  # Pre-treatment
        assert max(rel_periods) >= 0  # Post-treatment
        for e, info in results.event_study_effects.items():
            if e >= 0:  # Post-treatment: SE and p-value should be finite
                assert np.isfinite(info["se"]), f"SE is NaN for post e={e}"
                assert np.isfinite(info["p_value"]), f"p_value is NaN for post e={e}"


class TestBootstrap:
    """Test bootstrap inference."""

    def test_bootstrap_ses_positive(self, ci_params):
        n_boot = ci_params.bootstrap(99)
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=3,
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(n_bootstrap=n_boot, seed=42)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        assert results.se > 0
        assert results.overall_acrt_se > 0
        # Dose-response SEs should be positive
        assert np.all(results.dose_response_att.se > 0)

    def test_bootstrap_ci_contains_estimate(self, ci_params):
        n_boot = ci_params.bootstrap(99)
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=3,
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(n_bootstrap=n_boot, seed=42)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        lo, hi = results.conf_int
        assert lo <= results.att <= hi

    def test_bootstrap_acrt_ci_centered(self, ci_params):
        """Bootstrap ACRT CI should bracket the point estimate, not zero."""
        n_boot = ci_params.bootstrap(99)
        data = generate_continuous_did_data(
            n_units=200,
            n_periods=3,
            seed=42,
            noise_sd=0.5,
            att_function="linear",
            att_slope=2.0,
            att_intercept=1.0,
        )
        est = ContinuousDiD(n_bootstrap=n_boot, seed=42)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        lo, hi = results.overall_acrt_conf_int
        assert lo <= results.overall_acrt <= hi, (
            f"ACRT CI [{lo:.4f}, {hi:.4f}] does not bracket "
            f"point estimate {results.overall_acrt:.4f}"
        )
        # CI midpoint should be closer to estimate than to 0
        midpoint = (lo + hi) / 2
        assert abs(midpoint - results.overall_acrt) < abs(midpoint), (
            f"CI midpoint {midpoint:.4f} is closer to 0 than to "
            f"estimate {results.overall_acrt:.4f} — bootstrap distribution "
            f"may still be mis-centered"
        )

    def test_bootstrap_p_values_valid(self, ci_params):
        n_boot = ci_params.bootstrap(99)
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=3,
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(n_bootstrap=n_boot, seed=42)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        assert 0 <= results.p_value <= 1
        assert 0 <= results.overall_acrt_p_value <= 1

    def test_bootstrap_dose_response_p_values(self, ci_params):
        """Bootstrap dose-response should use bootstrap p-values, not normal approx."""
        n_boot = ci_params.bootstrap(99)
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=3,
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(n_bootstrap=n_boot, seed=42)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        for curve in [results.dose_response_att, results.dose_response_acrt]:
            df = curve.to_dataframe()
            # Bootstrap mode: t-stat is undefined
            assert all(
                np.isnan(df["t_stat"])
            ), f"t_stat should be NaN in bootstrap mode for {curve.target}"
            # Bootstrap p-values should be present and valid
            assert all(
                np.isfinite(df["p_value"])
            ), f"p_value should be finite in bootstrap mode for {curve.target}"
            assert all(
                (df["p_value"] >= 0) & (df["p_value"] <= 1)
            ), f"p_value out of [0,1] range for {curve.target}"


class TestAnalyticalSE:
    """Test analytical standard errors (n_bootstrap=0)."""

    def test_analytical_se_positive(self):
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=3,
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(n_bootstrap=0)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        assert results.se > 0
        assert results.overall_acrt_se > 0

    def test_analytical_ci(self):
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=3,
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(n_bootstrap=0)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        lo, hi = results.conf_int
        assert lo < results.att < hi


class TestEdgeCases:
    """Test edge cases."""

    def test_few_treated_units(self):
        """Estimator should handle very few treated units."""
        data = generate_continuous_did_data(
            n_units=30,
            n_periods=3,
            seed=42,
            never_treated_frac=0.8,  # Only ~6 treated
        )
        est = ContinuousDiD(degree=1, num_knots=0)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        assert isinstance(results, ContinuousDiDResults)

    def test_inf_first_treat_normalization(self):
        """first_treat=inf should be treated as never-treated, and the caller
        must receive a UserWarning reporting the affected row count so the
        recategorization is not silent (axis-E counter)."""
        data = generate_continuous_did_data(n_units=50, n_periods=3, seed=42)
        data["first_treat"] = data["first_treat"].astype(float)
        inf_mask = data["first_treat"] == 0
        n_inf_rows = int(inf_mask.sum())
        data.loc[inf_mask, "first_treat"] = np.inf
        est = ContinuousDiD()

        with pytest.warns(
            UserWarning,
            match=rf"{n_inf_rows} row\(s\) have inf in 'first_treat'",
        ):
            results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        assert results.n_control_units > 0

    def test_no_inf_first_treat_no_warning(self):
        """No inf rows in first_treat — no recategorization warning."""
        import warnings

        data = generate_continuous_did_data(n_units=50, n_periods=3, seed=42)
        data["first_treat"] = data["first_treat"].astype(float)
        est = ContinuousDiD()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")

        inf_warnings = [x for x in w if "inf in 'first_treat'" in str(x.message)]
        assert inf_warnings == []

    def test_nonzero_dose_on_never_treated_warns(self):
        """first_treat=0 (never-treated) rows with nonzero dose must now surface
        a UserWarning with the affected row count before the zeroing coercion.
        Before PR #331's CI-review follow-up this was silent."""
        # 4 units x 3 periods (12 rows). 2 units are never-treated (first_treat=0)
        # but carry dose=1.5 on every row — 6 rows should be reported.
        rows = []
        for unit in range(4):
            if unit < 2:
                ft, dose_val = 0.0, 1.5  # never-treated with nonzero dose
            else:
                ft, dose_val = 2.0, 1.0  # treated
            for t in range(1, 4):
                rows.append(
                    {
                        "unit": unit,
                        "period": t,
                        "outcome": float(unit + t),
                        "first_treat": ft,
                        "dose": dose_val,
                    }
                )
        data = pd.DataFrame(rows)
        est = ContinuousDiD()

        with pytest.warns(
            UserWarning,
            match=r"6 row\(s\) have 'first_treat'=0 \(never-treated\) but nonzero 'dose'",
        ):
            try:
                est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
            except Exception:
                # Downstream validation may reject this minimal panel (too few
                # treated for OLS); we only care about the dose-coercion warning.
                pass

    def test_negative_dose_on_never_treated_coerces_not_rejects(self):
        """Force-zero coercion applies to ANY nonzero dose on `first_treat=0`
        rows, including negative values. The negative-dose rejection at
        line 287-294 of continuous_did.py applies only to treated units
        (`first_treat > 0`); never-treated rows are coerced to dose=0
        with a `UserWarning` regardless of sign. This is observed
        implementation behavior for inconsistent inputs (an
        accidentally-nonzero dose on a never-treated row), NOT a
        documented routing option for manufacturing never-treated
        controls — REGISTRY does not list relabeling as a fallback.
        The test locks in the coercion contract; the autonomous guide
        §5.2 counter-example #5 explicitly tells agents not to use this
        path methodologically."""
        rows = []
        for unit in range(4):
            if unit < 2:
                ft, dose_val = 0.0, -1.5  # never-treated with NEGATIVE dose
            else:
                ft, dose_val = 2.0, 1.0  # treated, positive dose
            for t in range(1, 4):
                rows.append(
                    {
                        "unit": unit,
                        "period": t,
                        "outcome": float(unit + t),
                        "first_treat": ft,
                        "dose": dose_val,
                    }
                )
        data = pd.DataFrame(rows)
        est = ContinuousDiD()
        with pytest.warns(
            UserWarning,
            match=r"6 row\(s\) have 'first_treat'=0 \(never-treated\) but nonzero 'dose'",
        ):
            try:
                est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
            except ValueError as e:
                # Downstream may reject the minimal panel for other reasons,
                # but the rejection MUST NOT be the "negative dose" message
                # (which only applies to treated units).
                assert "negative dose" not in str(e).lower(), (
                    "Negative dose on never-treated rows must coerce, not "
                    "raise the treated-unit negative-dose error."
                )
            except Exception:
                # Other downstream errors (small-panel OLS) are acceptable;
                # the warning emission is what we are guarding here.
                pass

    def test_clean_never_treated_doses_silent(self):
        """Never-treated rows with dose=0 must not trigger the coercion warning."""
        import warnings

        data = generate_continuous_did_data(n_units=50, n_periods=3, seed=42)
        # generate_continuous_did_data already sets dose=0 for never-treated.
        est = ContinuousDiD()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")

        coerce_warnings = [
            x for x in w if "never-treated" in str(x.message) and "nonzero 'dose'" in str(x.message)
        ]
        assert coerce_warnings == []

    @pytest.mark.parametrize(
        "cohort, message", [(-np.inf, "has 3 missing or -inf value"), (-2.0, "negative label -2.0")]
    )
    def test_negative_first_treat_raises(self, cohort, message):
        """Negative `first_treat` (including -inf) must raise ValueError. Without
        this guard the affected units fall out of both the treated (g > 0) and
        never-treated (g == 0) masks and are silently excluded from the estimator."""
        data = pd.DataFrame(
            [
                dict(
                    unit=unit,
                    period=t,
                    outcome=float(unit + t),
                    first_treat=cohort if unit == 0 else 0.0,
                    dose=0.0,
                )
                for unit in range(4)
                for t in range(1, 4)
            ]
        )
        with pytest.raises(ValueError, match=f"'first_treat' .*{message}.*IC-15"):
            ContinuousDiD().fit(data, "outcome", "unit", "period", "first_treat", "dose")

    def test_nan_first_treat_raises_with_row_count(self):
        """NaN `first_treat` must raise ValueError with the row count. Without
        this guard, NaN rows survive preprocessing but match neither the
        treated (g > 0) nor never-treated (g == 0) mask, so the affected
        units would be silently excluded."""
        rows = []
        for unit in range(4):
            # Unit 0 has NaN first_treat across all 3 periods (3 NaN rows).
            ft = np.nan if unit == 0 else 0.0
            for t in range(1, 4):
                rows.append(
                    {
                        "unit": unit,
                        "period": t,
                        "outcome": float(unit + t),
                        "first_treat": ft,
                        "dose": 0.0,
                    }
                )
        data = pd.DataFrame(rows)
        est = ContinuousDiD()

        with pytest.raises(
            ValueError,
            match=r"cohort column 'first_treat' has 3 missing or -inf value",
        ):
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")

    def test_positive_inf_warning_silent_when_no_inf(self):
        """+inf warning is gated on +inf rows only; panels with only valid
        non-negative values (including just 0 and positive periods) must
        never trigger the recategorization warning."""
        import warnings

        rows = []
        for unit in range(4):
            ft = 0.0 if unit < 2 else 2.0
            for t in range(1, 4):
                rows.append(
                    {
                        "unit": unit,
                        "period": t,
                        "outcome": float(unit + t),
                        "first_treat": ft,
                        "dose": 0.0 if unit < 2 else 1.0,
                    }
                )
        data = pd.DataFrame(rows)
        est = ContinuousDiD()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
            except Exception:
                pass

        inf_warnings = [x for x in w if "inf in 'first_treat'" in str(x.message)]
        assert inf_warnings == []

    def test_inf_first_treat_warning_counts_rows_not_units(self):
        """The warning counts affected rows (not units). On a panel with
        multiple periods per unit, each inf row must count separately so the
        message surface matches the per-row semantics of `.replace(inf, 0)`."""
        # Build a 4-unit, 3-period panel (12 rows). 2 units have inf across
        # all 3 periods → 6 inf rows, 2 units, so row-count != unit-count.
        rows = []
        for unit in range(4):
            ft = np.inf if unit < 2 else 2.0
            dose = 0.0 if unit < 2 else 1.0
            for t in range(1, 4):
                rows.append(
                    {
                        "unit": unit,
                        "period": t,
                        "outcome": float(unit + t),
                        "first_treat": ft,
                        "dose": dose,
                    }
                )
        data = pd.DataFrame(rows)
        est = ContinuousDiD()

        with pytest.warns(
            UserWarning,
            match=r"6 row\(s\) have inf in 'first_treat'",
        ):
            try:
                est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
            except Exception:
                # Downstream validation may reject this minimal panel (too few
                # treated for OLS). We only care that the inf-row warning fires
                # with the correct row count.
                pass

    def test_custom_dvals(self):
        data = generate_continuous_did_data(n_units=100, n_periods=3, seed=42)
        custom_grid = np.array([1.0, 2.0, 3.0])
        est = ContinuousDiD(dvals=custom_grid)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        np.testing.assert_array_equal(results.dose_grid, custom_grid)
        assert len(results.dose_response_att.effects) == 3

    def test_negative_dose_raises(self):
        """Negative doses among treated units should raise ValueError."""
        data = generate_continuous_did_data(n_units=50, n_periods=3, seed=42)
        # Set one treated unit's dose to negative
        treated_units = data.loc[data["first_treat"] > 0, "unit"].unique()
        data.loc[data["unit"] == treated_units[0], "dose"] = -1.0
        est = ContinuousDiD()
        with pytest.raises(ValueError, match="negative dose"):
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")

    def test_not_yet_treated_excludes_own_cohort(self):
        """not_yet_treated control group must not include the treated cohort itself.

        Construct a panel where contamination from including cohort g=2 in its own
        control set would produce a biased pre-treatment effect. With the fix,
        the pre-treatment ATT(g=2,t=1) should be near zero.
        """
        rng = np.random.RandomState(99)
        n_per_group = 20
        periods = [1, 2, 3, 4]

        rows = []
        # Group 1: never-treated (first_treat=0, dose=0)
        for i in range(n_per_group):
            uid = i
            for t in periods:
                rows.append(
                    {
                        "unit": uid,
                        "period": t,
                        "first_treat": 0,
                        "dose": 0.0,
                        "outcome": rng.normal(0, 0.5),
                    }
                )
        # Group 2: treated at period 2 (g=2), moderate dose
        for i in range(n_per_group):
            uid = n_per_group + i
            dose_i = rng.uniform(1, 3)
            for t in periods:
                y = rng.normal(0, 0.5)
                if t >= 2:
                    y += 5.0 * dose_i  # strong treatment effect
                rows.append(
                    {
                        "unit": uid,
                        "period": t,
                        "first_treat": 2,
                        "dose": dose_i,
                        "outcome": y,
                    }
                )
        # Group 3: treated at period 3 (g=3), high dose
        for i in range(n_per_group):
            uid = 2 * n_per_group + i
            dose_i = rng.uniform(1, 3)
            for t in periods:
                y = rng.normal(0, 0.5)
                if t >= 3:
                    y += 5.0 * dose_i
                rows.append(
                    {
                        "unit": uid,
                        "period": t,
                        "first_treat": 3,
                        "dose": dose_i,
                        "outcome": y,
                    }
                )

        data = pd.DataFrame(rows)
        est = ContinuousDiD(
            control_group="not_yet_treated",
            degree=1,
            num_knots=0,
            n_bootstrap=0,
        )
        results = est.fit(
            data,
            "outcome",
            "unit",
            "period",
            "first_treat",
            "dose",
        )

        # Pre-treatment cells for g=2 should be near zero (t=1 is pre-treatment)
        # If cohort g=2 were included in its own control set, the pre-treatment
        # difference would be contaminated by the cohort's own outcomes
        pre_treatment_effects = {
            (g, t): v for (g, t), v in results.group_time_effects.items() if t < g
        }
        for (g, t), cell in pre_treatment_effects.items():
            att_glob = cell.get("att_glob", 0)
            assert abs(att_glob) < 2.0, (
                f"Pre-treatment ATT(g={g},t={t}) = {att_glob:.4f} is too large; "
                f"cohort may be contaminating its own control group"
            )


class TestAnalyticalSEParity:
    """Test analytical SE vs bootstrap SE agreement."""

    def test_analytical_se_matches_bootstrap(self, ci_params):
        """Analytical SEs should be within ~50% of bootstrap SEs."""
        n_boot = ci_params.bootstrap(999, min_n=199)
        data = generate_continuous_did_data(
            n_units=200,
            n_periods=3,
            seed=42,
            noise_sd=1.0,
        )
        est_boot = ContinuousDiD(n_bootstrap=n_boot, seed=42)
        results_boot = est_boot.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        est_analytic = ContinuousDiD(n_bootstrap=0)
        results_analytic = est_analytic.fit(
            data, "outcome", "unit", "period", "first_treat", "dose"
        )
        threshold = 0.50 if n_boot < 100 else 0.30
        ratio = results_analytic.se / results_boot.se
        assert (1 - threshold) < ratio < (1 + threshold) / (1 - threshold), (
            f"Analytical/bootstrap SE ratio = {ratio:.3f}, "
            f"expected within [{1 - threshold:.2f}, {(1 + threshold) / (1 - threshold):.2f}]"
        )


class TestDiscreteDoseWarning:
    """Test discrete dose detection warning."""

    def test_discrete_dose_warning(self):
        """Integer-valued doses should trigger a discrete dose warning."""
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=3,
            seed=42,
        )
        data["dose"] = data["dose"].round().astype(float)
        data.loc[data["first_treat"] == 0, "dose"] = 0.0
        est = ContinuousDiD()
        with pytest.warns(UserWarning, match="[Dd]iscrete"):
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")


class TestAnticipationEventStudy:
    """Test event study with anticipation > 0."""

    def test_anticipation_event_study(self):
        """Event study with anticipation > 0 should include anticipation periods."""
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=5,
            cohort_periods=[3],
            seed=42,
        )
        est = ContinuousDiD(anticipation=1, n_bootstrap=0)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        es = results.aggregate("event_study").to_dataframe()
        # With anticipation=1 and g=3, post-treatment starts at t=2 (g - anticipation).
        # Relative times e = t - g, so t=2 → e=-1 (the anticipation period).
        rel_times = sorted(es["event_time"])
        assert (
            -1 in rel_times
        ), f"Anticipation period e=-1 missing from event study; got {rel_times}"
        assert np.isfinite(es.loc[es["event_time"] == -1, "att"]).all()

    def test_anticipation_event_study_excludes_contaminated_periods(self):
        """With anticipation=2, event study should not contain e < -2."""
        rng = np.random.default_rng(42)
        n_per_group = 30
        periods = list(range(1, 9))  # 8 periods

        rows = []
        # Never-treated
        for i in range(n_per_group):
            for t in periods:
                rows.append(
                    {
                        "unit": i,
                        "period": t,
                        "first_treat": 0,
                        "dose": 0.0,
                        "outcome": rng.normal(0, 0.5),
                    }
                )
        # Cohort g=5 — treatment at t=5, anticipation=2 means post at t>=3
        for i in range(n_per_group):
            uid = n_per_group + i
            d = rng.uniform(0.5, 2.0)
            for t in periods:
                y = rng.normal(0, 0.5) + (2.0 * d if t >= 5 else 0)
                rows.append(
                    {
                        "unit": uid,
                        "period": t,
                        "first_treat": 5,
                        "dose": d,
                        "outcome": y,
                    }
                )

        data = pd.DataFrame(rows)
        est = ContinuousDiD(anticipation=2, n_bootstrap=0)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        es = results.aggregate("event_study").to_dataframe()
        for e in es["event_time"]:
            assert e >= -2, f"Found relative period e={e} with anticipation=2; " f"expected e >= -2"

    def test_anticipation_not_yet_treated_excludes_anticipation_window(self):
        """Not-yet-treated controls must exclude cohorts in the anticipation window.

        With anticipation=1 and cohort g=3, computing ATT(g=3, t=4) should use
        threshold t + anticipation = 5, so cohort g=5 (unit_cohorts == 5) fails
        > 5 and is correctly excluded. Without the fix, threshold is t=4 and
        cohort g=5 passes > 4, contaminating controls with treated units.
        """
        rng = np.random.default_rng(42)
        n_per_group = 20
        periods = [1, 2, 3, 4, 5, 6]

        rows = []
        # Never-treated group
        for i in range(n_per_group):
            uid = i
            for t in periods:
                rows.append(
                    {
                        "unit": uid,
                        "period": t,
                        "first_treat": 0,
                        "dose": 0.0,
                        "outcome": rng.normal(0, 0.5),
                    }
                )

        # Early cohort: g=3, treatment effect = +5*dose at t>=3
        for i in range(n_per_group):
            uid = n_per_group + i
            d = rng.uniform(1, 3)
            for t in periods:
                y = rng.normal(0, 0.5) + (5.0 * d if t >= 3 else 0)
                rows.append(
                    {
                        "unit": uid,
                        "period": t,
                        "first_treat": 3,
                        "dose": d,
                        "outcome": y,
                    }
                )

        # Late cohort: g=5, treatment effect = +5*dose at t>=5
        for i in range(n_per_group):
            uid = 2 * n_per_group + i
            d = rng.uniform(1, 3)
            for t in periods:
                y = rng.normal(0, 0.5) + (5.0 * d if t >= 5 else 0)
                rows.append(
                    {
                        "unit": uid,
                        "period": t,
                        "first_treat": 5,
                        "dose": d,
                        "outcome": y,
                    }
                )

        data = pd.DataFrame(rows)

        est = ContinuousDiD(
            anticipation=1,
            control_group="not_yet_treated",
            n_bootstrap=0,
        )
        results = est.fit(
            data,
            "outcome",
            "unit",
            "period",
            "first_treat",
            "dose",
        )

        assert np.isfinite(
            results.att
        ), "overall_att should be finite with anticipation + not_yet_treated"
        assert results.dose_response_att is not None, "dose-response curve should exist"


_UNIVERSAL_NYT_FIT: dict = {
    "outcome": "outcome",
    "unit": "unit",
    "time": "period",
    "first_treat": "first_treat",
    "dose": "dose",
}


def _universal_nyt_panel(seed=0, periods=(1, 2, 3, 4, 5, 6, 7), cohorts=(0, 3, 5, 6, 7), n_per=20):
    """Noiseless staggered panel with continuous doses.

    Untreated outcomes share one path up to a unit level, so every correct
    pre-period comparison is exactly zero. ``x`` is a covariate that does not
    enter the outcome; ``w`` is a unit-constant survey weight.
    """
    rng = np.random.default_rng(seed)
    rows = []
    uid = 0
    for g in cohorts:
        for _ in range(n_per):
            dose = 0.0 if g == 0 else rng.uniform(0.5, 2.0)
            x = rng.normal()
            w = rng.uniform(0.5, 1.5)
            for t in periods:
                effect = 10.0 * dose if (g > 0 and t >= g) else 0.0
                rows.append((uid, t, g, dose, 0.3 * uid + 2.0 * t + effect, x, w))
            uid += 1
    return pd.DataFrame(
        rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x", "w"]
    )


def _gap_panel(periods, cohorts, n=60):
    """Effect ``k * dose`` in the k-th cohort, a common trend, small noise."""
    rng = np.random.default_rng(7)
    rows = []
    for u in range(n * (len(cohorts) + 1)):
        k = u % (len(cohorts) + 1)
        g = (0, *cohorts)[k]
        dose, level = (rng.uniform(1, 4) if g else 0.0), rng.normal()
        for t in periods:
            y = level + 0.3 * t + k * dose * (g > 0 and t >= g) + rng.normal(0, 0.1)
            rows.append((u, t, g, dose, y))
    return pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])


def _gap_fit(df, survey_design=None, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = ContinuousDiD(degree=1, **kw).fit(
            df, "outcome", "unit", "period", "first_treat", "dose", survey_design=survey_design
        )
    return res, [str(w.message) for w in rec]


class TestBasePeriodOnPanelsWithGaps:
    """#1210: the base is the last observed period before g - anticipation."""

    @pytest.mark.parametrize("n_bootstrap", [0, 49])
    @pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    @pytest.mark.parametrize(
        "periods, cohorts",
        [
            ([2010, 2011, 2012, 2014, 2015, 2016], (2012, 2014)),
            ([2010, 2012, 2014, 2016, 2018], (2014, 2016)),
        ],
    )
    def test_equals_the_fit_on_numbered_periods(
        self, periods, cohorts, base_period, control_group, n_bootstrap
    ):
        df = _gap_panel(periods, cohorts)
        number = {t: i + 1 for i, t in enumerate(periods)} | {0: 0}
        waves = df.assign(
            period=df["period"].map(number), first_treat=df["first_treat"].map(number)
        )
        kw = dict(
            base_period=base_period, control_group=control_group, n_bootstrap=n_bootstrap, seed=3
        )
        res, _ = _gap_fit(df, **kw)
        ref, _ = _gap_fit(waves, **kw)
        # Mean dose 2.5; the later cohort's effect is twice the dose.
        assert 2.5 < res.att < 5.0
        assert {g for g, t in res.group_time_effects if t >= g} == set(cohorts)
        assert {(number[g], number[t]) for g, t in res.group_time_effects} == set(
            ref.group_time_effects
        )
        for (g, t), cell in res.group_time_effects.items():
            np.testing.assert_allclose(
                cell["att_glob"],
                ref.group_time_effects[number[g], number[t]]["att_glob"],
                atol=1e-12,
            )
        for a, b in (
            (
                [res.att, res.se, res.overall_acrt, res.overall_acrt_se],
                [ref.att, ref.se, ref.overall_acrt, ref.overall_acrt_se],
            ),
            (res.dose_grid, ref.dose_grid),
            (res.dose_response_att.effects, ref.dose_response_att.effects),
            (res.dose_response_att.se, ref.dose_response_att.se),
            (res.dose_response_acrt.se, ref.dose_response_acrt.se),
        ):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)

    def test_event_times_count_calendar_steps(self):
        df = _gap_panel([2010, 2012, 2014, 2016, 2018], (2014, 2016))
        es = _es(_gap_fit(df, base_period="universal")[0])
        assert list(es.index) == [-6, -4, -2, 0, 2, 4]
        assert es.loc[-2, "is_reference"] and np.isnan(es.loc[-2, "se"])

    def test_base_is_before_the_anticipation_window(self):
        """Periods 1, 2, 4, 5 and cohort 5 with one anticipated period: period 4
        is inside the window and 3 is missing, so the base is period 2."""
        df = _gap_panel([1, 2, 4, 5], (5,))
        df.loc[(df["first_treat"] == 5) & (df["period"] == 4), "outcome"] += 10.0
        res, _ = _gap_fit(df, anticipation=1)
        wide = df.pivot(index="unit", columns="period", values="outcome")
        treated = df.groupby("unit")["first_treat"].first() > 0
        change = wide[5] - wide[2]
        np.testing.assert_allclose(
            res.group_time_effects[5, 5]["att_glob"],
            change[treated].mean() - change[~treated].mean(),
            atol=1e-10,
        )
        assert res.group_time_effects[5, 4]["att_glob"] > 9.0

    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    def test_cohort_without_a_base_period_is_named(self, base_period):
        df = _gap_panel([1, 2, 3, 4], (1, 3))
        res, msgs = _gap_fit(df, base_period=base_period)
        named = [m for m in msgs if "have no observed period before treatment" in m]
        assert len(named) == 1 and "cohort(s) 1 have" in named[0]
        assert {g for g, _ in res.group_time_effects} == {3}
        only, msgs = _gap_fit(df[df["first_treat"] != 1], base_period=base_period)
        assert not any("no observed period" in m for m in msgs)
        np.testing.assert_allclose([res.att, res.se], [only.att, only.se], rtol=1e-10)

    def test_cohort_treated_after_the_panel(self):
        """Both bases give it pre-treatment cells only; the ATT is unaffected."""
        df = _gap_panel([1, 2, 3], (3, 6))
        uni, _ = _gap_fit(df, base_period="universal")
        var, _ = _gap_fit(df)
        assert {t for g, t in uni.group_time_effects if g == 6} == {1, 2, 3}
        assert uni.group_time_effects[6, 3]["att_glob"] == 0.0  # its base period
        only, _ = _gap_fit(df[df["first_treat"] != 6], base_period="universal", dvals=uni.dose_grid)
        np.testing.assert_allclose([uni.att, uni.att], [var.att, only.att], rtol=1e-10)

    def test_doses_of_a_cohort_without_a_base_still_place_knots(self):
        """Documented: the pooled doses place the knot, and the warning says so."""
        df = _gap_panel([1, 2, 4, 5], (1, 4))
        early = df["first_treat"] == 1
        df.loc[early, "dose"] = 3 + (df.loc[early, "dose"] - 1) / 3
        res, msgs = _gap_fit(df, num_knots=1, dvals=np.array([2.5]))
        only, _ = _gap_fit(df[~early], num_knots=1, dvals=np.array([2.5]))
        assert any("doses still help place the spline knots" in m for m in msgs)
        np.testing.assert_allclose([res.att, res.se], [only.att, only.se], rtol=1e-10)
        assert abs(res.dose_response_att.effects[0] - only.dose_response_att.effects[0]) > 1e-6

    @pytest.mark.parametrize("anticipation", [0, 1])
    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    def test_later_cohort_with_an_emptied_dose_level(self, base_period, anticipation):
        """Its unsupported pre-treatment cells do not stop the fit; a cohort
        with post-treatment cells still raises."""
        from diff_diff import SurveyDesign

        df = _gap_panel([1, 2, 3], (3, 6)).assign(w=1.0)
        df["dose"] = np.where(df["dose"] > 2.5, 2.0, np.where(df["dose"] > 0, 1.0, 0.0))

        def fit(data, emptied):
            sd, sub = SurveyDesign(weights="w").subpopulation(
                data, ~((data["first_treat"] == emptied) & (data["dose"] == 2.0))
            )
            return _gap_fit(
                sub,
                survey_design=sd,
                treatment_type="discrete",
                base_period=base_period,
                anticipation=anticipation,
            )

        res, msgs = fit(df, 6)
        named = [m for m in msgs if "treated after the panel ends" in m]
        assert len(named) == 1 and "cohort 6" in named[0] and "[2.0]" in named[0]
        assert {g for g, _ in res.group_time_effects} == {3}
        only, _ = fit(df[df["first_treat"] != 6], 6)
        np.testing.assert_allclose([res.att, res.overall_acrt], [only.att, only.overall_acrt])
        assert np.isfinite(res.se)
        with pytest.raises(ValueError, match="zero effective treated mass"):
            fit(df, 3)

    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    def test_later_cohort_with_a_lowest_dose_comparison(self, base_period):
        """The d_L group is the comparison, not a dose level without units."""
        from diff_diff import SurveyDesign

        df = _gap_panel([1, 2, 3], (4,)).query("first_treat > 0").assign(w=1.0)
        df["dose"] = 1.0 + df["unit"] // 2 % 3
        kw = dict(treatment_type="discrete", control_group="lowest_dose", base_period=base_period)
        res, msgs = _gap_fit(df, survey_design=SurveyDesign(weights="w"), **kw)
        plain, _ = _gap_fit(df, **kw)
        assert not any("treated after the panel ends and" in m for m in msgs)
        assert set(res.group_time_effects) == set(plain.group_time_effects) != set()
        for gt, cell in res.group_time_effects.items():
            np.testing.assert_allclose(
                cell["att_glob"], plain.group_time_effects[gt]["att_glob"], atol=1e-12
            )

    def test_no_cohort_with_a_base_period_raises(self):
        with pytest.raises(ValueError, match=r"No valid.*cohort\(s\) 1, 2 have no observed period"):
            _gap_fit(_gap_panel([2, 3], (1, 2)))
        # Cohort 2 has a base until one anticipated period moves it before the panel.
        df = _gap_panel([1, 2, 3], (2,))
        assert np.isfinite(_gap_fit(df)[0].att)
        with pytest.raises(ValueError, match=r"anticipation=1"):
            _gap_fit(df, anticipation=1)


@pytest.mark.parametrize("n_bootstrap", [0, 49])
@pytest.mark.parametrize(
    "periods, cohorts",
    [
        ((1, 2, 3, 4, 5), (4,)),
        # Gap at period 4: event time -2 pools cohort 5's base cell with an
        # estimated placebo cell of cohort 7, so it is not a reference row.
        ((1, 2, 3, 5, 6, 7, 8), (5, 7)),
    ],
)
def test_universal_base_marks_the_reference_row(periods, cohorts, n_bootstrap):
    """#1276: event times made only of base-period cells are reference rows."""
    df = _gap_panel(periods, cohorts)
    res, _ = _gap_fit(df, base_period="universal", n_bootstrap=n_bootstrap, seed=3)
    es = res.aggregate("event_study")
    assert list(es.event_time[es.is_reference]) == [-1]
    assert -2 in es.event_time


class TestUniversalBaseNotYetTreatedControls:
    """Not-yet-treated controls must be untreated at both dates of a comparison.

    Under ``base_period="universal"`` a pre-period cell (g, t) compares t with the
    base g - 1 - anticipation, which is later than t. A cohort treated (or inside
    its anticipation window) at the base is not a valid control there, even
    though it is untreated at t. The rule is the CallawaySantAnna one:
    G > max(t, base) + anticipation.
    """

    @staticmethod
    def _fit(data, **kwargs):
        params: dict = {"base_period": "universal", "control_group": "not_yet_treated"}
        params.update(kwargs)
        return ContinuousDiD(**params).fit(data, **_UNIVERSAL_NYT_FIT)

    def test_pre_cell_excludes_cohort_treated_at_base(self):
        res = self._fit(_universal_nyt_panel())
        cell = res.group_time_effects[(5, 2)]
        # base 4: cohort 3 is treated at the base and is excluded; 6 and 7 stay.
        assert cell["n_control"] == 60
        assert abs(cell["att_glob"]) < 1e-8
        # Post cell (3, 4): threshold 4 keeps cohorts 5, 6, 7.
        assert res.group_time_effects[(3, 4)]["n_control"] == 80

    def test_pre_cells_match_never_treated(self):
        data = _universal_nyt_panel()
        nyt = self._fit(data)
        nt = self._fit(data, control_group="never_treated")
        pre = [gt for gt in nyt.group_time_effects if gt[1] < gt[0]]
        assert pre
        for gt in pre:
            np.testing.assert_allclose(
                nyt.group_time_effects[gt]["att_glob"],
                nt.group_time_effects[gt]["att_glob"],
                atol=1e-8,
            )
        for res in (nyt, nt):
            es = res.aggregate("event_study").to_dataframe()
            leads = es[es["event_time"] < 0]
            assert len(leads) > 0
            np.testing.assert_allclose(leads["att"], 0.0, atol=1e-8)

    def test_anticipation_threshold(self):
        res = self._fit(_universal_nyt_panel(), anticipation=1)
        cell = res.group_time_effects[(6, 1)]
        # base 4, threshold 5: cohort 5 (at base + anticipation) is excluded,
        # cohort 7 beyond it is kept.
        assert cell["n_control"] == 40
        assert abs(cell["att_glob"]) < 1e-8

    def test_covariate_path_uses_corrected_mask(self):
        est = ContinuousDiD(
            base_period="universal", control_group="not_yet_treated", estimation_method="reg"
        )
        res = est.fit(_universal_nyt_panel(), covariates=["x"], **_UNIVERSAL_NYT_FIT)
        cell = res.group_time_effects[(5, 2)]
        assert cell["n_control"] == 60
        assert abs(cell["att_glob"]) < 1e-6

    def test_survey_path_uses_corrected_mask(self):
        from diff_diff import SurveyDesign

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="pweight weights normalized")
            est = ContinuousDiD(base_period="universal", control_group="not_yet_treated")
            res = est.fit(
                _universal_nyt_panel(),
                survey_design=SurveyDesign(weights="w"),
                **_UNIVERSAL_NYT_FIT,
            )
        cell = res.group_time_effects[(5, 2)]
        assert cell["n_control"] == 60
        assert abs(cell["att_glob"]) < 1e-8

    def test_zero_survey_mass_pre_cell_is_dropped(self):
        from diff_diff import SurveyDesign

        data = _universal_nyt_panel()
        sd, sub = SurveyDesign(weights="w").subpopulation(data, data["first_treat"].isin([3, 5]))
        est = ContinuousDiD(base_period="universal", control_group="not_yet_treated")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(sub, survey_design=sd, **_UNIVERSAL_NYT_FIT)
        # The corrected controls of (5, 2) are never-treated, 6 and 7, all outside
        # the domain, so the cell has no control mass and is dropped silently.
        assert (5, 2) not in res.group_time_effects
        assert not any("g=5, t=2" in str(w.message) for w in caught)
        # (3, 4) keeps cohort 5 (positive weight) as a control.
        assert np.isfinite(res.group_time_effects[(3, 4)]["att_glob"])

    def test_all_cells_dropped_raises(self):
        from diff_diff import SurveyDesign

        est = ContinuousDiD(base_period="universal", control_group="not_yet_treated")
        # From period 3 on, cohort 3 has no base period and cohort 5 only
        # zero-weight controls.
        data = _universal_nyt_panel(periods=[3, 4, 5, 6], cohorts=(0, 3, 5))
        sd, sub = SurveyDesign(weights="w").subpopulation(data, data["first_treat"] > 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match=r"No valid.*cohort\(s\) 3 have no observed"):
                est.fit(sub, survey_design=sd, **_UNIVERSAL_NYT_FIT)
        # With period 1 the old mask also returned a biased (5, 1) cell, using
        # cohort 3 (treated at the base) as a control.
        data = _universal_nyt_panel(periods=[1, 3, 4, 5, 6], cohorts=(0, 3, 5))
        sd, sub = SurveyDesign(weights="w").subpopulation(data, data["first_treat"] > 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = est.fit(sub, survey_design=sd, **_UNIVERSAL_NYT_FIT)
        assert (5, 1) not in res.group_time_effects and (3, 3) in res.group_time_effects

    def test_post_cells_and_overall_unchanged(self):
        data = _universal_nyt_panel()
        uni = self._fit(data)
        var = self._fit(data, base_period="varying")
        post = [gt for gt in uni.group_time_effects if gt[1] >= gt[0]]
        assert post
        for gt in post:
            np.testing.assert_allclose(
                uni.group_time_effects[gt]["att_glob"],
                var.group_time_effects[gt]["att_glob"],
                atol=1e-12,
            )
        np.testing.assert_allclose(uni.att, var.att, atol=1e-12)

    def test_varying_base_threshold_unchanged(self):
        res = self._fit(_universal_nyt_panel(), base_period="varying")
        cell = res.group_time_effects[(5, 2)]
        # Varying base for a pre cell is t - 1 = 1, so cohort 3 is a valid control.
        assert cell["n_control"] == 80
        assert abs(cell["att_glob"]) < 1e-8

    def test_bootstrap_event_study_leads(self, ci_params):
        data = _universal_nyt_panel()
        analytic = self._fit(data).aggregate("event_study").to_dataframe()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            boot = (
                self._fit(data, n_bootstrap=ci_params.bootstrap(99), seed=42)
                .aggregate("event_study")
                .to_dataframe()
            )
        boot_leads = boot[boot["event_time"] < 0].set_index("event_time")
        ana_leads = analytic[analytic["event_time"] < 0].set_index("event_time")
        # Same lead horizons on both routes (an empty bootstrap set must fail).
        assert list(boot_leads.index) == list(ana_leads.index) == [-6, -5, -4, -3, -2, -1]
        np.testing.assert_allclose(boot_leads["att"], ana_leads["att"], atol=1e-10)
        np.testing.assert_allclose(boot_leads["att"], 0.0, atol=1e-8)
        for e, row in boot_leads.iterrows():
            inference = {
                "se": row["se"],
                "t_stat": row["t_stat"],
                "p_value": row["p_value"],
                "conf_int": (row["conf_int_lower"], row["conf_int_upper"]),
            }
            if e == -1:
                # Base period compared with itself: all draws are zero.
                assert_nan_inference(inference)
                continue
            # The corrected controls share one path, so the lead scores are zero up
            # to rounding (the old mask let cohort 3's effect into e = -3).
            assert not (row["se"] > 1e-8), f"lead {e}: se={row['se']}"
            if np.isnan(row["se"]):
                assert_nan_inference(inference)

    def test_bootstrap_lead_se_carries_control_variance(self, ci_params):
        # Noise on the never-treated units only: they are controls in every lead
        # cell and never treated, so the treated side of every lead is exact and a
        # lead SE can come only from the control mean. Both inference routes must
        # carry it, and agree.
        data = _universal_nyt_panel()
        ctrl = (data["first_treat"] == 0).to_numpy()
        data.loc[ctrl, "outcome"] += np.random.default_rng(1).normal(0, 3, size=int(ctrl.sum()))
        analytic = self._fit(data).aggregate("event_study").to_dataframe().set_index("event_time")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            boot = (
                self._fit(data, n_bootstrap=ci_params.bootstrap(199, min_n=99), seed=42)
                .aggregate("event_study")
                .to_dataframe()
                .set_index("event_time")
            )
        for e in (-5, -4, -3, -2):
            assert analytic.loc[e, "se"] > 0.1
            assert boot.loc[e, "se"] > 0.1
            np.testing.assert_allclose(boot.loc[e, "se"], analytic.loc[e, "se"], rtol=0.35)


class TestEmptyPostTreatment:
    """Test guard for empty post-treatment cells."""

    def test_no_post_treatment_cells_warns(self):
        """When no post-treatment cells exist, should warn and return NaN."""
        data = generate_continuous_did_data(
            n_units=50,
            n_periods=3,
            cohort_periods=[5],
            seed=42,
        )
        est = ContinuousDiD()
        with pytest.warns(UserWarning, match="[Nn]o post-treatment"):
            results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        assert np.isnan(results.att)
        assert np.isnan(results.overall_acrt)


class TestParameterValidation:
    """Test parameter validation for constrained values."""

    def test_invalid_control_group_raises(self):
        """Invalid control_group should raise ValueError."""
        with pytest.raises(ValueError, match="control_group"):
            ContinuousDiD(control_group="invalid")

    def test_invalid_base_period_raises(self):
        """Invalid base_period should raise ValueError."""
        with pytest.raises(ValueError, match="base_period"):
            ContinuousDiD(base_period="invalid")

    def test_set_params_invalid_control_group_raises(self):
        """set_params with invalid control_group should raise ValueError."""
        est = ContinuousDiD()
        with pytest.raises(ValueError, match="control_group"):
            est.set_params(control_group="NEVER_TREATED")

    def test_set_params_invalid_base_period_raises(self):
        """set_params with invalid base_period should raise ValueError."""
        est = ContinuousDiD()
        with pytest.raises(ValueError, match="base_period"):
            est.set_params(base_period="VARYING")


class TestBootstrapPercentileInference:
    """Test that bootstrap uses percentile CI/p-value, not normal approximation."""

    def test_bootstrap_percentile_ci(self, ci_params):
        """Bootstrap CIs should use percentile method (generally asymmetric)."""
        n_boot = ci_params.bootstrap(499, min_n=199)
        data = generate_continuous_did_data(
            n_units=200,
            n_periods=3,
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(n_bootstrap=n_boot, seed=42)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        lo, hi = results.conf_int
        estimate = results.att
        # CI should contain estimate
        assert lo <= estimate <= hi
        # p-value should be finite and in [0, 1]
        assert 0 <= results.p_value <= 1
        # Percentile CIs are generally asymmetric around the estimate.
        # With enough bootstrap reps, the upper and lower distances differ.
        upper_dist = hi - estimate
        lower_dist = estimate - lo
        # Just verify both distances are positive (CI is non-degenerate)
        assert upper_dist > 0
        assert lower_dist > 0


class TestNotYetTreatedNoDZeroError:
    """Test P(D=0)>0 error for not_yet_treated with no never-treated units."""

    def test_no_never_treated_raises(self):
        """not_yet_treated with zero never-treated units should raise ValueError."""
        data = generate_continuous_did_data(
            n_units=100,
            n_periods=4,
            cohort_periods=[2, 3],
            never_treated_frac=0.0,
            seed=42,
        )
        est = ContinuousDiD(control_group="not_yet_treated", degree=1, num_knots=0)
        with pytest.raises(ValueError, match="D=0"):
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")


class TestEventStudyAnalyticalSE:
    """Test analytical SEs for event study aggregation (n_bootstrap=0)."""

    def test_event_study_analytical_se_finite(self):
        """Event study with n_bootstrap=0 should produce finite SE/t/p for all bins."""
        data = generate_continuous_did_data(
            n_units=200,
            n_periods=5,
            cohort_periods=[2, 4],
            seed=42,
            noise_sd=0.5,
        )
        est = ContinuousDiD(n_bootstrap=0)
        results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        es = results.aggregate("event_study").to_dataframe()
        assert len(es) > 0
        for _, row in es.iterrows():
            e = row["event_time"]
            assert np.isfinite(row["se"]), f"SE is NaN for e={e}"
            assert row["se"] > 0, f"SE is non-positive for e={e}"
            assert np.isfinite(row["t_stat"]), f"t_stat is NaN for e={e}"
            assert np.isfinite(row["p_value"]), f"p_value is NaN for e={e}"
            assert 0 <= row["p_value"] <= 1, f"p_value out of range for e={e}"
            lo, hi = row["conf_int_lower"], row["conf_int_upper"]
            assert np.isfinite(lo) and np.isfinite(hi), f"conf_int contains NaN for e={e}"


class TestNearSingularSplineVariance:
    """The variance uses the directions the dose solve kept (issue #1044).

    Cohort 2's doses cover [5, 5.2] of a pooled range [1.2, 9.2], so its cubic
    B-spline design is near-singular but full rank. The oracle fits the same
    cubic in powers of (d - 5.1) / 0.1, which is well conditioned."""

    @staticmethod
    def _panel():
        rng = np.random.default_rng(3)
        n = 60
        # Cohort 9 is never treated in the panel: it only widens the knots.
        g = np.repeat([2, 9, 0], n)
        d = np.concatenate([rng.uniform(5, 5.2, n), np.linspace(1.2, 9.2, n), np.zeros(n)])
        x, a = rng.normal(size=3 * n), rng.normal(size=3 * n)
        w = rng.uniform(0.5, 2.0, 3 * n)
        frames = []
        for t in (1, 2):
            y = a + 0.4 * x * t + d * ((g == 2) & (t == 2)) + rng.normal(size=3 * n)
            frames.append(
                pd.DataFrame(
                    dict(
                        unit=np.arange(3 * n), period=t, first_treat=g, dose=d, outcome=y, x=x, w=w
                    )
                )
            )
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _oracle(data, weighted, degree=3):
        """(estimate, SE) of ATT(5.1), ACRT(5.1) and overall ACRT."""
        wide = data.pivot(index="unit", columns="period", values="outcome")
        dy = (wide[2] - wide[1]).to_numpy()
        base = data[data["period"] == 1]
        g, d = (base[c].to_numpy() for c in ("first_treat", "dose"))
        w = base["w"].to_numpy() if weighted else np.ones(len(g))
        T, C = g == 2, g == 0
        X = np.ones((len(g), 1))
        u = (d[T] - 5.1) / 0.1
        P = u[:, None] ** np.arange(4)
        dP = np.column_stack([0 * u, 1 + 0 * u, 2 * u, 3 * u**2]) / 0.1
        P, dP = P[:, : degree + 1], dP[:, : degree + 1]
        M = np.linalg.inv(X[C].T @ (w[C][:, None] * X[C]))
        gamma = M @ X[C].T @ (w[C] * dy[C])
        ty = dy[T] - X[T] @ gamma
        A, resid, h, s2 = dose_fit(P, ty, w[T])
        beta = A @ ty
        slope = dP @ beta
        mean_dp = np.average(dP, axis=0, weights=w[T])
        rows = np.vstack([np.array([[1.0, 0, 0, 0], [0, 10.0, 0, 0]])[:, : degree + 1], mean_dp])
        score_t = hc2(resid, h)[:, None] * (A.T @ rows.T)
        score_t[:, 2] += w[T] * (slope - mean_dp @ beta) / w[T].sum()
        cross = X[T].T @ (A.T @ rows.T)
        score_c = -(w[C] * (dy[C] - X[C] @ gamma))[:, None] * X[C] @ M @ cross
        var = (score_t**2).sum(axis=0) + (score_c**2).sum(axis=0)
        if weighted:
            # The survey variance centers the scores; corrected ones do not sum to 0.
            total = score_t.sum(axis=0) + score_c.sum(axis=0)
            var = (var - total**2 / len(g)) * len(g) / (len(g) - 1)
        var += absorbed([(A.T @ rows.T, resid, h, s2)])
        return rows @ beta, np.sqrt(var)

    @pytest.mark.parametrize("weighted", [False, True])
    def test_se_is_that_of_the_reported_fit(self, weighted):
        from diff_diff import SurveyDesign

        data = self._panel()
        est, se = self._oracle(data, weighted)
        kw = {}
        if weighted:
            kw["survey_design"] = SurveyDesign(weights="w")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(dvals=[5.1], estimation_method="reg").fit(
                data, "outcome", "unit", "period", "first_treat", "dose", **kw
            )
        att, acrt = res.dose_response_att, res.dose_response_acrt
        np.testing.assert_allclose(
            [att.effects[0], acrt.effects[0], res.overall_acrt], est, rtol=1e-6
        )
        np.testing.assert_allclose([att.se[0], acrt.se[0], res.overall_acrt_se], se, rtol=1e-6)
        # Nothing is dropped any more, so nothing is said about it.
        assert not any("rank" in str(c.message).lower() for c in caught)

    def test_row_space_is_that_of_the_fitted_directions(self):
        """Not that of the design's own leading directions: equal rank does
        not make them the same (a QR-dropped column)."""
        from diff_diff.continuous_did import _outside_row_space

        design = np.array([[1.0, 0.6], [0.0, 0.8]])  # unit columns
        fitted = np.array([[0.0], [1.0]])  # weaker than the leading direction
        rows = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.6]])
        np.testing.assert_array_equal(_outside_row_space(design, rows, fitted), [False, True, True])
        # After a dropped column a row must also lie in the design's own row
        # space, here the span of (1, 1).
        design = np.array([[1.0, 1.0], [0.0, 1e-9]])
        rows = np.array([[1.0, 1.0], [0.0, 1.0]])
        for dropped, want in ((False, [True, False]), (True, [True, True])):
            np.testing.assert_array_equal(
                _outside_row_space(design, rows, fitted, dropped=dropped), want
            )

    @pytest.mark.parametrize("two_doses", [False, True])
    def test_fit_checks_both_spaces_after_a_dropped_column(self, monkeypatch, two_doses):
        import diff_diff.continuous_did as cdid

        real, seen = cdid._outside_row_space, []

        def spy(design, rows, basis, dropped=False):
            seen.append((dropped, basis.shape[1]))
            return real(design, rows, basis, dropped=dropped)

        monkeypatch.setattr(cdid, "_outside_row_space", spy)
        data = self._panel()
        if two_doses:
            c2 = data["first_treat"] == 2
            data.loc[c2, "dose"] = np.where(data.loc[c2, "unit"] % 2, 5.0, 5.2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ContinuousDiD(dvals=[5.0]).fit(data, "outcome", "unit", "period", "first_treat", "dose")
        # Cohort 9's pre-period cell keeps full rank in both cases.
        assert set(seen) == ({(True, 2), (False, 4)} if two_doses else {(False, 4)})

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("cut", [False, True])
    def test_one_factorisation_decides_the_rank(self, monkeypatch, cut, n_boot):
        """At the rank cutoff a second factorisation could disagree with the
        first. The estimate, its variance and the identification check share
        one: when it drops the weakest direction, the cubic, the curve is
        withheld on both routes."""
        import diff_diff.continuous_did as cdid

        real = cdid._truncated_svd

        def one_less(A):
            u, sv, v = real(A)
            return (u[:, :-1], sv[:-1], v[:, :-1]) if A.shape[1] == 4 else (u, sv, v)

        if cut:
            monkeypatch.setattr(cdid, "_truncated_svd", one_less)
        data = self._panel()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(dvals=[5.1], n_bootstrap=n_boot, seed=1).fit(
                data, "outcome", "unit", "period", "first_treat", "dose"
            )
        att, acrt = res.dose_response_att, res.dose_response_acrt
        est, se = self._oracle(data, False)
        if cut:
            assert np.isnan([att.effects[0], att.se[0], acrt.effects[0], acrt.se[0]]).all()
        else:
            assert att.effects[0] == pytest.approx(est[0], rel=1e-3)
            assert att.se[0] == pytest.approx(se[0], rel=0.4 if n_boot else 5e-3)
        assert any("too close together" in str(c.message) for c in caught) is cut

    @staticmethod
    def _narrow(half, **kw):
        """Cohort 2 on 5.1 +- half with the change ((d - 5.1) / half)**3."""
        i = np.arange(60)
        low = np.linspace(5.1 - half, 5.1 + half, 60)
        dose = np.r_[low, np.linspace(1.2, 9.2, 60), np.zeros(40)]
        g = np.repeat([2, 9, 0], [60, 60, 40])
        dy = np.zeros(160)
        dy[:60] = ((low - 5.1) / half) ** 3 + 0.1 * np.sin(3.682 * i)
        dy[120:] = 0.1 * np.cos(2.1 * np.arange(40))
        data = pd.concat(
            [
                pd.DataFrame(
                    dict(
                        unit=np.arange(160),
                        period=t,
                        first_treat=g,
                        dose=dose,
                        outcome=dy * (t == 2),
                    )
                )
                for t in (1, 2)
            ],
            ignore_index=True,
        )
        cols = ("outcome", "unit", "period", "first_treat", "dose")
        if kw.pop("alone", False):
            data = data[data["first_treat"] != 9]
        swap = kw.pop("swap", None)
        if swap:
            data["first_treat"] = data["first_treat"].map(swap)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(dvals=[5.1, 5.1 + half], **kw).fit(data, *cols)
        return res, [m for m in (str(c.message) for c in caught) if "identify" in m or "close" in m]

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("half", [0.045, 0.02, 0.005, 0.0005])
    def test_a_dose_range_too_narrow_for_the_spline(self, half, n_boot):
        """The solver fits a lower-order curve: 0.62 (SE 0.08) for ATT = 1 at
        the top dose, though the row-space check passes that target."""
        res, msgs = self._narrow(half, n_bootstrap=n_boot, seed=1)
        assert len(msgs) == 1 and "cohort 2" in msgs[0] and "too close together" in msgs[0]
        for curve in (res.dose_response_att, res.dose_response_acrt):
            for v in (curve.effects, curve.se, curve.conf_int_lower, curve.conf_int_upper):
                assert np.isnan(v).all()
        assert np.isnan([res.overall_acrt, res.overall_acrt_se]).all()
        cell = res.group_time_effects[(2, 2)]
        assert np.isnan(cell["att_d"]).all() and np.isnan(cell["acrt_d"]).all()
        # The overall ATT does not use the curve.
        assert np.isfinite([res.att, res.se]).all()

    def test_a_narrow_cohort_is_named_without_any_post_period(self):
        """No cohort is treated inside the panel."""
        res, msgs = self._narrow(0.045, swap={2: 9, 9: 10, 0: 0})
        assert len(msgs) == 1 and "cohort 9" in msgs[0] and "group_time_effects" in msgs[0]
        assert np.isnan(res.group_time_effects[(9, 2)]["att_d"]).all()
        assert np.isfinite(res.group_time_effects[(10, 2)]["att_d"]).all()

    def test_a_narrow_cohort_with_only_a_pre_period_cell_is_named(self):
        """The cohort is never treated in the panel: its cell's curve is NaN,
        the overall results stand, and one warning says so."""
        res, msgs = self._narrow(0.045, swap={2: 9, 9: 2, 0: 0})
        assert len(msgs) == 1 and "cohort 9" in msgs[0] and "group_time_effects" in msgs[0]
        assert "overall ACRT are NaN" not in msgs[0]
        assert np.isnan(res.group_time_effects[(9, 2)]["att_d"]).all()
        assert np.isfinite(res.dose_response_att.effects).all()
        assert np.isfinite([res.att, res.overall_acrt]).all()

    @pytest.mark.parametrize("n_bootstrap", [0, 49])
    def test_a_huge_zero_weight_dose_does_not_move_the_curve(self, n_bootstrap):
        """Its cubic power overflows; it must not reach the knots or the checks."""
        from diff_diff import SurveyDesign

        d = np.r_[np.linspace(1, 2, 65), 2.0**346, np.zeros(20)]
        dy = np.r_[(2 * d[:65] - 3) ** 2, 0.0, np.tile([-1e-3, 1e-3], 10)]
        n = len(d)
        data = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(n), 2),
                "period": np.tile([1, 2], n),
                "dose": np.repeat(d, 2),
                "first_treat": np.repeat(np.where(d > 0, 2, 0), 2),
                "outcome": np.column_stack([np.zeros(n), dy]).ravel(),
                "w": np.repeat(np.where(d > 3, 0.0, 1.0), 2),
            }
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(dvals=np.array([1.5, 2.0]), n_bootstrap=n_bootstrap, seed=1).fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=SurveyDesign(weights="w"),
            )
        np.testing.assert_allclose(res.dose_response_att.effects, [0.0, 1.0], atol=1e-3)
        assert np.isfinite(res.dose_response_att.se).all()
        assert not any("overflow" in str(c.message) for c in caught)

    def test_an_error_that_is_not_finite_is_a_miss(self):
        from diff_diff.continuous_did import _local_curve_miss

        op = {"vs": np.eye(1), "basis": np.ones((2, 1)), "sw": np.array([1.0, 0.0]),
              "col_norm": np.ones(1)}  # fmt: skip
        miss = _local_curve_miss(
            op,
            np.array([True]),
            np.ones((3, 1)),
            np.array([[1.0], [np.nan], [2.0]]),
            np.ones((1, 1)),
        )
        np.testing.assert_array_equal(miss, [False, True, True])

    @pytest.mark.parametrize("degree, times", [(3, 1), (3, 2), (3, 4), (1, 2), (0, 1)])
    def test_the_local_functions_span_the_spline(self, degree, times):
        """Repeated interior knots included."""
        from diff_diff.continuous_did import _local_spline
        from diff_diff.continuous_did_bspline import bspline_design_matrix

        inner = np.r_[np.repeat(2.0, times), 3.0]
        knots = np.r_[np.repeat(1.0, degree + 1), inner, np.repeat(4.0, degree + 1)]
        x = np.linspace(1.0, 4.0, 61)[:-1]
        basis = bspline_design_matrix(x, knots, degree)
        local = _local_spline(x, 1.0, 4.0, inner, degree)[0]
        assert local.shape[1] == degree + 1 + len(inner)
        fit = local @ np.linalg.lstsq(local, basis, rcond=None)[0]
        np.testing.assert_allclose(fit, basis, atol=1e-9)

    @pytest.mark.parametrize("kw", [dict(half=0.1), dict(half=0.045, alone=True)])
    def test_the_cubic_is_reported_where_it_can_be_fitted(self, kw):
        res, msgs = self._narrow(**kw)
        assert not msgs
        np.testing.assert_allclose(res.dose_response_att.effects, [0.0, 1.0], atol=0.12)

    def test_a_lower_degree_restores_the_curve(self):
        res, msgs = self._narrow(0.045, degree=1)
        assert not msgs and np.isfinite(res.dose_response_att.effects).all()

    @staticmethod
    def _beside_wide(dose, dy, dvals, weights=None, reverse=False, **kw):
        """Cohort 2 with these doses and changes, a never-treated-in-panel
        cohort spanning [1.2, 9.2], and 60 controls."""
        from diff_diff import SurveyDesign

        n = len(dose)
        d = np.r_[dose, np.linspace(1.2, 9.2, 60), np.zeros(60)]
        g = np.repeat([2, 9, 0], [n, 60, 60])
        y = np.r_[dy, np.zeros(60), 0.01 * np.cos(np.arange(60))]
        unit = np.arange(n + 120)[::-1] if reverse else np.arange(n + 120)
        w = np.r_[np.ones(n) if weights is None else weights, np.ones(120)]
        data = pd.concat(
            [
                pd.DataFrame(
                    dict(unit=unit, period=t, first_treat=g, dose=d, outcome=y * (t == 2), w=w)
                )
                for t in (1, 2)
            ],
            ignore_index=True,
        )
        fit_kw = {} if weights is None else {"survey_design": SurveyDesign(weights="w")}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(dvals=dvals, **kw).fit(
                data, "outcome", "unit", "period", "first_treat", "dose", **fit_kw
            )
        return res, [m for m in (str(c.message) for c in caught) if "identify" in m or "close" in m]

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("spread", [0.0, 1e-7, 1e-6])
    def test_tight_dose_groups_do_not_give_a_curve_between_them(self, spread, n_boot):
        """Three groups 0.005 apart act as three doses: the cubic between them
        is not known, however near a group. ATT(5.0975) was -0.5 for -0.125,
        ACRT(5.1) 200 for 0."""
        i = np.arange(60)
        dose = np.tile([5.095, 5.1, 5.105], 20) + spread * (i // 3 - 9.5)
        res, msgs = self._beside_wide(
            dose,
            ((dose - 5.1) / 0.005) ** 3,
            [5.0975, 5.1, 5.100004],
            n_bootstrap=n_boot,
            seed=1,
        )
        att, acrt = res.dose_response_att, res.dose_response_acrt
        assert len(msgs) == 1 and "cohort 2" in msgs[0] and "ATT(d)" in msgs[0]
        assert np.isnan([*att.effects[[0, 2]], *att.se[[0, 2]]]).all()
        assert np.isnan([*acrt.effects, *acrt.se, res.overall_acrt_se]).all()
        assert np.isfinite([res.att, res.se]).all()

    @pytest.mark.parametrize("reverse", [False, True])
    def test_a_tiny_weight_drops_nothing(self, reverse):
        i = np.arange(60)
        dose, w = np.linspace(1.2, 5.0, 60), np.ones(60)
        w[0] = 1e-26
        res, msgs = self._beside_wide(dose, dose + 0.1 * np.sin(i), [3.0], w, reverse)
        assert not msgs
        assert res.dose_response_att.effects[0] == pytest.approx(3.0, abs=0.05)
        assert np.isfinite(res.dose_response_att.se[0])

    def test_losing_only_a_barely_passed_knot_is_no_loss(self, monkeypatch):
        """The lowest dose is just below a knot: the solver drops a direction
        that changes no level or slope at the reported doses, so they stay."""
        import diff_diff.continuous_did as cdid

        ranks, real = [], cdid._dose_fit_operator

        def spy(psi, w):
            op = real(psi, w)
            ranks.append((op["basis"].shape[1], psi.shape[1]))
            return op

        def knots(doses, degree, num_knots):
            return np.r_[np.full(4, 1.2), 2.001, np.full(4, 9.2)], degree

        monkeypatch.setattr(cdid, "_dose_fit_operator", spy)
        monkeypatch.setattr(cdid, "build_bspline_basis", knots)
        dose = np.linspace(2.0, 6.0, 60)
        res, msgs = self._beside_wide(dose, dose**2, [3.0, 5.0], num_knots=1)
        assert (4, 5) in ranks or (4, 4) in ranks
        assert not any("too close together" in m for m in msgs)
        np.testing.assert_allclose(res.dose_response_att.effects, [9.0, 25.0], atol=0.01)
        np.testing.assert_allclose(res.dose_response_acrt.effects, [6.0, 10.0], atol=0.01)

    def test_bootstrap_agrees(self):
        data = self._panel()
        _, se = self._oracle(data, False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ContinuousDiD(dvals=[5.1], n_bootstrap=999, seed=1).fit(
                data, "outcome", "unit", "period", "first_treat", "dose"
            )
        got = [res.dose_response_att.se[0], res.dose_response_acrt.se[0], res.overall_acrt_se]
        np.testing.assert_allclose(got, se, rtol=0.12)


def _without_jackknife(monkeypatch):
    """The linear variances of the means in place of Note #21's jackknife."""
    import diff_diff.continuous_did as module

    monkeypatch.setattr(module, "_jackknife_means", lambda *a: None)


def _without_design_term(monkeypatch):
    """Switch off the missing design variance (REGISTRY ContinuousDiD Note #20)."""
    import diff_diff.continuous_did as module

    original = module._design_missing_variance

    def nothing(*args):
        out = original(*args)
        return {**out, "rows": out["rows"][:0], "withheld": False}

    monkeypatch.setattr(module, "_design_missing_variance", nothing)


class TestLeverageCorrection:
    """Standard errors where a few units determine the curve (REGISTRY
    ContinuousDiD Note #18, issue #1211)."""

    @staticmethod
    def _panel(dose, n_control, seed, noise=1.0, **unit_columns):
        rng = np.random.default_rng(seed)
        d = np.r_[dose, np.zeros(n_control)]
        n, on = len(d), d > 0
        y0 = rng.normal(size=n)
        y1 = y0 + 0.5 + on * (1 + 2 * d) + noise * rng.normal(size=n)
        data = pd.DataFrame(
            dict(
                unit=np.tile(np.arange(n), 2),
                period=np.repeat([1, 2], n),
                first_treat=np.tile(np.where(on, 2, 0), 2),
                dose=np.tile(d, 2),
                outcome=np.r_[y0, y1],
                **{k: np.tile(v, 2) for k, v in unit_columns.items()},
            )
        )
        return data, (y1 - y0)[on], (y1 - y0)[~on]

    @staticmethod
    def _fit(data, dvals, survey_design=None, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ContinuousDiD(num_knots=0, dvals=dvals, **kw).fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=survey_design,
            )

    @staticmethod
    def _cubic(dose, at):
        return ((np.asarray(dose)[:, None] - at) / 4) ** np.arange(4)

    # One unit far below the others: its leverage is above 0.99 but below 1.
    ISOLATED = np.r_[np.full(60, 8.1), np.linspace(5.5, 7.9, 39), 1.1]

    @pytest.mark.parametrize("n_boot", [0, 999])
    def test_a_unit_that_nearly_determines_the_curve(self, n_boot):
        data, dy, dy0 = self._panel(self.ISOLATED, 60, seed=0)
        res = self._fit(data, [1.1], n_bootstrap=n_boot, seed=1)
        A, r, h, s2 = dose_fit(self._cubic(self.ISOLATED, 1.1), dy - dy0.mean())
        assert 0.99 < h[-1] < 1 - 1e-8
        control = dy0.var() / len(dy0)
        want = np.sqrt((A[0] * hc2(r, h)) @ (A[0] * hc2(r, h)) + h * s2 @ A[0] ** 2 + control)
        se = res.dose_response_att.se[0]
        assert se == pytest.approx(want, rel=0.1 if n_boot else 1e-7)
        # The estimate there is about that unit's own outcome. Uncorrected, the
        # SE misses its error; HC3 multiplies it.
        raw = np.sqrt((A[0] * r) @ (A[0] * r) + control)
        hc3 = np.sqrt((A[0] * r / (1 - h)) @ (A[0] * r / (1 - h)) + control)
        assert raw < 0.4 * np.sqrt(s2) < 0.9 * np.sqrt(s2) < se < hc3 / 3

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_coverage_at_the_largest_dose(self, n_boot):
        """Skewed doses, the curve read at the largest: 0.6 without the correction."""
        hits = []
        for seed in range(150):
            dose = np.random.default_rng(1000 + seed).lognormal(0.5, 0.5, 75)
            data, _, _ = self._panel(dose, 38, seed)
            curve = self._fit(data, [dose.max()], n_bootstrap=n_boot, seed=1).dose_response_att
            hits.append(curve.conf_int_lower[0] <= 1 + 2 * dose.max() <= curve.conf_int_upper[0])
        assert np.mean(hits) >= 0.88

    def test_without_an_error_pool_the_correction_is_hc3(self):
        """12 treated and 12 controls: neither side has 20 residual df."""
        dose = np.linspace(1, 4, 12)
        data, dy, dy0 = self._panel(dose, 12, seed=2)
        A, r, h, _ = dose_fit(self._cubic(dose, 4.0), dy - dy0.mean())
        want = np.sqrt(((A[0] * r / (1 - h)) ** 2).sum() + dy0.var() / 12)
        assert self._fit(data, [4.0]).dose_response_att.se[0] == pytest.approx(want, rel=1e-8)

    def test_the_controls_pool_the_error_of_a_small_cohort(self):
        dose = np.linspace(1, 4, 12)
        data, dy, dy0 = self._panel(dose, 40, seed=3)
        A, r, h, _ = dose_fit(self._cubic(dose, 4.0), dy - dy0.mean())
        s2 = dy0.var(ddof=1)
        want = np.sqrt((A[0] ** 2 * (r**2 / (1 - h) + h * s2)).sum() + dy0.var() / 40)
        assert self._fit(data, [4.0]).dose_response_att.se[0] == pytest.approx(want, rel=1e-8)

    @pytest.mark.parametrize("n_boot", [0, 999])
    @pytest.mark.parametrize("case", ["fpc", "strata", "strata_fpc", "pairs"])
    def test_strata_and_fpc_designs_use_raw_scores(self, monkeypatch, case, n_boot):
        """The design variance of the raw scores, not rescaled as in Note #18; the
        part those miss comes on top (Note #20). Note #21 is off."""
        from diff_diff import SurveyDesign

        dose = np.linspace(1, 4, 40)
        stratum = {
            "fpc": np.zeros(80, dtype=int),
            "pairs": np.tile(np.arange(40), 2),  # one treated unit in each
        }.get(case, np.arange(80) % 5)
        data, dy, dy0 = self._panel(dose, 40, 4, s=stratum, N=2.0 * np.bincount(stratum)[stratum])
        A, r, _, _ = dose_fit(self._cubic(dose, 4.0), dy - dy0.mean())
        psi = np.r_[A[0] * r, -(dy0 - dy0.mean()) / 40]
        parts = [psi[stratum == k] for k in np.unique(stratum)]
        want = sum(len(p) / (len(p) - 1) * ((p - p.mean()) ** 2).sum() for p in parts)
        kwargs = {} if case == "fpc" else {"strata": "s"}
        if "fpc" in case:
            kwargs["fpc"], want = "N", want / 2
        args = (data, [4.0], SurveyDesign(**kwargs))
        _without_jackknife(monkeypatch)
        full = self._fit(*args, n_bootstrap=n_boot, seed=1).dose_response_att.se[0]
        _without_design_term(monkeypatch)
        got = self._fit(*args, n_bootstrap=n_boot, seed=1).dose_response_att.se[0]
        assert got == pytest.approx(np.sqrt(want), rel=0.1 if n_boot else 1e-8)
        assert full > 1.05 * got

    @pytest.mark.parametrize("n_boot", [0, 1999])
    def test_a_weights_only_design_is_corrected(self, n_boot):
        """Also where one dose level shows no spread: its error variance is the
        pool's, as in a fit without a design."""
        from diff_diff import SurveyDesign

        dose = np.repeat([1.0, 2, 3], [10, 10, 20])
        s = np.r_[np.zeros(20), np.tile([1.0, -1.0], 40)]
        data, _, _ = self._panel(dose, 60, 0, w=np.ones(100))
        data["outcome"] = np.r_[np.zeros(100), np.r_[dose, np.zeros(60)] + s]
        design = SurveyDesign(weights="w")
        kw = dict(treatment_type="discrete", n_bootstrap=n_boot, seed=1)
        res = self._fit(data, None, design, **kw).dose_response_att.se
        A, r, h, s2 = dose_fit(np.eye(3)[(dose - 1).astype(int)], s[:40])
        for j in (0, 2):
            psi = np.r_[A[j] * hc2(r, h), -s[40:] / 60]
            want = 100 / 99 * ((psi - psi.mean()) ** 2).sum() + h * s2 @ A[j] ** 2
            assert res[j] == pytest.approx(np.sqrt(want), rel=0.06 if n_boot else 1e-8)

    @pytest.mark.parametrize("n_boot", [0, 1999])
    @pytest.mark.parametrize("n_control", [2, 24])
    def test_strata_that_cannot_move_the_estimate(self, n_control, n_boot):
        """Every sample of the two treated strata gives a weighted mean change of
        1, though their units differ: only the controls vary the design variance.
        One dose level: ATT(d) is the overall ATT, without Note #20's part."""
        from diff_diff import SurveyDesign

        w = np.r_[1.0, 4, 1, 4, np.ones(n_control)]
        noise = 0.01 * np.tile([-1.0, 1.0], n_control // 2)
        change = np.r_[1 + 1 / w[:2], 1 - 1 / w[2:4], noise]
        stratum = np.repeat([0, 1, 2], [2, 2, n_control])
        size = np.repeat([4.0, 2.0 * n_control], [4, n_control])
        data, _, _ = self._panel(np.ones(4), n_control, 0, s=stratum, N=size, w=w)
        data["outcome"] = np.r_[np.zeros(len(w)), change]
        design = SurveyDesign(weights="w", strata="s", fpc="N")
        kw = dict(treatment_type="discrete", n_bootstrap=n_boot, seed=1)

        def ses():
            res = self._fit(data, None, design, **kw)
            return [res.dose_response_att.se[0], res.dose_response_acrt.se[0], res.overall_acrt_se]

        want = 0.01 * np.sqrt(0.5 / (n_control - 1))
        np.testing.assert_allclose(ses(), want, rtol=0.06 if n_boot else 1e-9)

    @pytest.mark.parametrize("n_treated", [40, 12])
    def test_psu_and_replicate_designs_use_raw_scores(self, monkeypatch, n_treated):
        """Their variance is between PSUs: it sums the raw residuals within them
        (12 treated and 12 controls would get HC3 without a design). The part
        those miss comes on top (Note #20), the same for both. Note #21 is off."""
        from diff_diff import SurveyDesign

        n = 2 * n_treated
        dose = np.linspace(1, 4, n_treated)
        psu = np.arange(n) // 2
        G = n // 2
        reps = {f"r{j}": np.where(psu == j, 0.0, G / (G - 1)) for j in range(G)}
        data, dy, dy0 = self._panel(dose, n_treated, 4, psu=psu, w=np.ones(n), **reps)
        A, r, _, _ = dose_fit(self._cubic(dose, 4.0), dy - dy0.mean())
        psi = np.bincount(psu, np.r_[A[0] * r, -(dy0 - dy0.mean()) / n_treated])
        jk1 = SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1")
        # Every total of the scores is zero, so a JK1 replicate is -G/(G-1) psi_j.
        want = np.sqrt(G / (G - 1) * (psi**2).sum())
        designs = (SurveyDesign(psu="psu"), jk1)
        _without_jackknife(monkeypatch)
        full = [self._fit(data, [4.0], d).dose_response_att.se[0] for d in designs]
        assert full[0] == pytest.approx(full[1], rel=1e-8) and full[0] > 1.1 * want
        _without_design_term(monkeypatch)
        for design in designs:
            got = self._fit(data, [4.0], design).dose_response_att.se[0]
            assert got == pytest.approx(want, rel=1e-8)

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_where_every_psu_agrees(self, n_boot):
        """Four PSUs with the same weighted mean outcome change: leaving any one
        out gives the same estimate, so the variance is zero, though units differ."""
        from diff_diff import SurveyDesign

        psu = np.repeat(np.arange(4), 2)
        w = np.array([1.0, 2, 1, 1, 1, 1, 1, 1])
        reps = {f"r{j}": np.where(psu == j, 0.0, w * 4 / 3) for j in range(4)}
        data, _, _ = self._panel(np.ones(4), 4, 0, psu=psu, w=w, **reps)
        data["outcome"] = np.r_[np.zeros(8), 0.0, 3, 1, 3, 0, 0, 0, 0]
        designs = [SurveyDesign(weights="w", psu="psu")]
        if not n_boot:
            designs.append(
                SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1")
            )
        kw = dict(treatment_type="discrete", n_bootstrap=n_boot, seed=1)
        for design in designs:
            res = self._fit(data, None, design, **kw)
            assert res.dose_response_att.effects[0] == pytest.approx(2.0)
            # Rounding decides between exactly 0 and a tiny value, reported as NaN.
            row = res.dose_response_att.to_dataframe().iloc[0]
            assert row["se"] == 0 or np.isnan(row["se"])
            assert np.isnan([row["conf_int_lower"], row["conf_int_upper"], row["p_value"]]).all()

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("step", [2.0**-10, 2.0**-16, 2.0**-20])
    def test_variation_within_strata_counts_at_any_outcome_level(self, step, n_boot):
        """A common shift of the outcomes changes nothing, though the variation
        within the treated strata is then tiny against their level."""
        from diff_diff import SurveyDesign

        stratum, s = np.repeat(np.arange(4), 12), np.tile([1.0, -1.0], 24)
        data, _, _ = self._panel(np.ones(24), 24, 0, s=stratum, N=np.full(48, 24.0))
        change = np.array([-15.75, 16.25, 0, 0])[stratum] + s * np.repeat([step, 0.5], 24)
        fits = []
        for shift in (0.0, 2.0**32):
            data["outcome"] = shift + np.r_[np.zeros(48), change]
            design = SurveyDesign(strata="s", fpc="N")
            res = self._fit(
                data, None, design, treatment_type="discrete", n_bootstrap=n_boot, seed=1
            )
            row = res.dose_response_att.to_dataframe().iloc[0]
            fits.append(row[["se", "conf_int_lower", "conf_int_upper", "p_value"]].astype(float))
        assert np.isfinite(fits).all()
        np.testing.assert_allclose(fits[0], fits[1], rtol=1e-6)
        want = np.sqrt(0.5 * 12 / 11 * 24 * (step**2 + 0.25)) / 24
        assert fits[0]["se"] == pytest.approx(want, rel=0.2 if n_boot else 1e-6)

    @pytest.mark.parametrize("psu", [None, "p"])
    @pytest.mark.parametrize("n_boot", [0, 1999])
    @pytest.mark.parametrize("pool", ["controls", "treated"])
    def test_variation_in_fully_sampled_strata_is_not_an_error(self, pool, n_boot, psu):
        """The sampled treated stratum is constant and the rest is observed in
        full: every sample gives ATT(1) = 1. Variation in the sampled stratum
        is an error, also where the pool is in the full strata only."""
        from diff_diff import SurveyDesign

        own = np.repeat([1.0, 0.0], [12, 24 if pool == "controls" else 36])
        full = {
            "controls": np.tile([-1.0, 1.0], 12),
            "treated": np.r_[np.tile([0.0, 2.0], 6), np.zeros(24)],
        }[pool]
        n, n_t = len(own), 12 if pool == "controls" else 24
        stratum = np.repeat([0, 1, 2], [12, n_t - 12, n - n_t])
        size = np.where(stratum == 0, 24.0, np.bincount(stratum)[stratum])
        data, _, _ = self._panel(np.ones(n_t), n - n_t, 0, s=stratum, N=size, p=np.arange(n))
        rows = []
        for noise in (0.0, 0.25):
            change = np.r_[1 + noise * np.tile([1.0, -1.0], 6), full]
            data["outcome"] = np.r_[np.zeros(n), change]
            design = SurveyDesign(strata="s", fpc="N", psu=psu)
            res = self._fit(
                data, None, design, treatment_type="discrete", n_bootstrap=n_boot, seed=1
            )
            rows.append(res.dose_response_att.to_dataframe().iloc[0])
            assert rows[-1]["effect"] == pytest.approx(1.0)
        fixed, sampled = rows
        assert fixed["se"] == 0 or np.isnan(fixed["se"])
        assert np.isnan(fixed[["p_value", "conf_int_lower", "conf_int_upper"]].astype(float)).all()
        # Half of the 12 units' stratum is sampled.
        var = 0.5 * 12 / 11 * 12 * 0.25**2 / n_t**2
        assert sampled["se"] == pytest.approx(np.sqrt(var), rel=0.06 if n_boot else 1e-9)

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("case", ["adjusted_single_unit", "decimals", "weights", "one_stratum"])
    def test_a_zero_design_variance(self, monkeypatch, case, n_boot):
        """The variance of these designs is zero, though units' residuals are not.
        Only with several dose levels ("one_stratum") does Note #20's part take the
        units' differences as errors. Real variation in one unit brings the SE back."""
        from diff_diff import SurveyDesign

        kwargs = {"strata": "s", "fpc": "N"}
        if case == "adjusted_single_unit":
            stratum = np.repeat([0, 1, 2, 3], [12, 12, 24, 1])
            size = np.array([24.0, 12, 24, 2])[stratum]
            change = np.r_[np.ones(12), np.tile([0.0, 2.0], 6), np.zeros(25)]
            dose, w, base = np.ones(24), np.ones(49), np.zeros(49)
            kwargs["lonely_psu"] = "adjust"
        elif case == "decimals":  # equal changes differ in their last digits
            stratum, size = np.repeat(np.arange(4), 12), np.full(48, 24.0)
            change = np.array([1.1, 3.3, 0.1, 2.7])[stratum]
            dose, w = np.ones(24), np.ones(48)
            base = np.random.default_rng(0).normal(size=48)
        elif case == "weights":  # weighted residuals +2, +2 and -2, -2
            stratum, size = np.repeat([0, 1, 2], [2, 2, 24]), np.repeat([4.0, 24.0], [4, 24])
            w = np.r_[1.0, 4, 1, 4, np.full(24, 0.75)]
            change = np.r_[1 + 1 / w[:2], 1 - 1 / w[2:4], np.tile([-1.0, 1.0], 12)]
            dose, base = np.ones(4), np.zeros(28)
        else:  # no strata: ACRT(2) compares two constant dose levels
            stratum, size = np.zeros(60), np.full(60, 120.0)
            dose, w, base = np.repeat([1.0, 2, 3], 10), np.ones(60), np.zeros(60)
            change = np.r_[np.repeat([1.0, 3.0], 10), np.tile([-1.0, 1.0], 20)]
            kwargs["strata"] = None
        n, n_t = len(change), len(dose)
        data, _, _ = self._panel(dose, n - n_t, 0, s=stratum, N=size, w=w)
        weight_type = "aweight" if case == "weights" else "pweight"
        design = SurveyDesign(weights="w", weight_type=weight_type, **kwargs)
        for shock, added in ((0.0, True), (0.5, True), (0.0, False), (0.5, False)):
            if not added:
                _without_design_term(monkeypatch)
            moved = change + shock * (np.arange(n) == 0)
            data["outcome"] = np.r_[base, base + moved]
            res = self._fit(
                data, None, design, treatment_type="discrete", n_bootstrap=n_boot, seed=1
            )
            if case == "one_stratum":
                row = res.dose_response_acrt.to_dataframe().iloc[1]
                rows = [row[["se", "p_value", "conf_int_lower", "conf_int_upper"]]]
            else:
                rows = [
                    curve.to_dataframe().iloc[0][
                        ["se", "p_value", "conf_int_lower", "conf_int_upper"]
                    ]
                    for curve in (res.dose_response_att, res.dose_response_acrt)
                ]
                rows.append(
                    [res.overall_acrt_se, res.overall_acrt_p_value, *res.overall_acrt_conf_int]
                )
            values = np.array(rows, dtype=float)
            if shock or (added and case == "one_stratum"):
                assert np.isfinite(values).all() and (values[:, 0] > 0).all()
            else:
                assert np.all((values[:, 0] == 0) | np.isnan(values[:, 0]))
                assert np.isnan(values[:, 1:]).all()

    def test_the_pool_is_computed_only_where_it_is_used(self, monkeypatch):
        """Placebo cells need it for exactly fitted units only."""
        rng = np.random.default_rng(3)
        n, treated = 90, np.arange(90) < 40
        dose = np.where(treated, np.tile([1.0, 2.0], 45), 0.0)
        cells = []
        original = ContinuousDiD._pooled_error_sd

        def spy(self, cell, weight_type):
            cells.append(1)
            return original(self, cell, weight_type)

        monkeypatch.setattr(ContinuousDiD, "_pooled_error_sd", spy)
        for lone_dose, expected in ((False, 2), (True, 5)):
            if lone_dose:
                dose[0] = 3.0
            panel = pd.concat(
                pd.DataFrame(
                    {
                        "unit": np.arange(n),
                        "period": t,
                        "outcome": rng.normal(size=n) + dose * (t >= 5),
                        "first_treat": np.where(treated, 5, 0),
                        "dose": dose,
                    }
                )
                for t in range(1, 7)
            )
            cells.clear()
            ContinuousDiD(treatment_type="discrete").fit(
                panel, "outcome", "unit", "period", "first_treat", "dose"
            )
            assert len(cells) == expected

    def test_errors_across_periods(self):
        """The terms follow the residuals' correlation across a cohort's cells;
        with no pooled unit in common they move together."""
        from diff_diff.continuous_did import _absorbed_error_rows

        load = np.array([[1.0, 2.0], [0.5, 0.0], [0.0, 3.0]])

        def cell(resid, units, count=None):
            return {
                "absorbed_error": dict(
                    unit=load,
                    target=np.eye(3)[1:],
                    sigma=1.0,
                    pool_units=units,
                    pool_resid=resid,
                    pool_count=count,
                )
            }

        u = np.arange(4)
        x, y = np.array([1.0, -1.0, 1.0, -1.0]), np.array([1.0, 1.0, -1.0, -1.0])
        one = (load**2).sum(axis=0)
        for other, units, factor in (
            (3 * x, u, 4.0),
            (y, u, 2.0),
            (-x, u, 0.0),
            (x, u + 9, 4.0),
            (0 * x, u, 4.0),
            # Another mean over the common units: control pools that change.
            (x + 5, u, 4.0),
        ):
            rows = _absorbed_error_rows([cell(x, u), cell(other, units)], [1.0, 1.0])
            np.testing.assert_allclose((rows**2).sum(axis=0), np.r_[0, factor * one], atol=1e-12)
        assert _absorbed_error_rows([{"absorbed_error": None}], [1.0]).size == 0
        # Frequencies stand for copies of the residuals.
        z, count = np.array([1.0, 2.0, -1.0, 0.5]), np.array([1.0, 3.0, 2.0, 2.0])
        at = np.repeat(u, count.astype(int))
        stored, copies = (
            _absorbed_error_rows(cells, [1.0, 1.0])
            for cells in (
                [cell(x, u, count), cell(z, u, count)],
                [cell(x[at], np.arange(len(at))), cell(z[at], np.arange(len(at)))],
            )
        )
        np.testing.assert_allclose((stored**2).sum(axis=0), (copies**2).sum(axis=0), rtol=1e-12)

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_rounding_residuals_are_not_corrected(self, n_boot):
        """Without noise the residuals are rounding, which 1 / (1 - h) would lift
        over the screen, and whose signs would decide a PSU variance. Four treated
        units are too few for a pool, so with noisy controls ACRT(2) gets those
        controls' error variance (Note #20), the same in any order."""
        from diff_diff import SurveyDesign

        dose = np.r_[1, np.linspace(4.7, 5.3, 11)]
        data, _, _ = self._panel(dose, 12, seed=0)
        on = data["first_treat"] > 0
        data["outcome"] = np.where(on & (data["period"] == 2), 1 + 2 * data["dose"], 0.0)
        with pytest.warns(RuntimeWarning, match="rounding level"):
            res = ContinuousDiD(num_knots=0, dvals=[1.0, 5.0], n_bootstrap=n_boot, seed=1).fit(
                data, "outcome", "unit", "period", "first_treat", "dose"
            )
        np.testing.assert_allclose(res.dose_response_att.effects, [3, 11], atol=1e-6)
        assert np.isnan(res.dose_response_att.se).all() and np.isnan(res.overall_acrt_se)
        assert np.isnan(res.dose_response_att.conf_int_lower).all()

        # Two units per dose with equal changes, one of each dose in each PSU.
        ses = []
        for order in ([0, 1, 2, 3], [0, 2, 1, 3]):
            dose, psu, change = (
                np.array(v)[order] for v in ([1, 1, 2, 2], [0, 1] * 2, [2, 2, 3, 3])
            )
            data, _, _ = self._panel(
                dose,
                24,
                1,
                psu=np.r_[psu, 2 + np.arange(24) // 2],
                change=np.r_[change, np.zeros(24)],
            )
            treated = data["first_treat"] > 0
            data.loc[treated, "outcome"] = (data["change"] * (data["period"] == 2))[treated]
            res = self._fit(
                data,
                None,
                SurveyDesign(psu="psu"),
                treatment_type="discrete",
                n_bootstrap=n_boot,
                seed=1,
            )
            ses.append(np.r_[res.dose_response_att.se, res.dose_response_acrt.se])
            assert res.dose_response_acrt.effects[1] == pytest.approx(1)
        assert np.isfinite(ses).all() and np.min(ses) > 0.1
        np.testing.assert_allclose(ses[0], ses[1], rtol=1e-10)

    def test_a_period_without_noise_leaves_the_others_correlation(self):
        """Residuals of opposite sign in two periods, none in a third: whatever
        the order of the units, the third adds nothing."""
        dose = np.r_[np.ones(7), np.full(17, 2.0), np.zeros(30)]
        s = np.where(np.arange(54) % 2, 1.0, -1.0)
        on = dose > 0
        later = [2 + on * (dose + k * s) for k in (1, -0.5, 0)]
        ses = []
        for swap in (False, True):
            label = np.arange(54)
            if swap:
                label[[0, 7]] = [7, 0]
            data = pd.concat(
                pd.DataFrame(dict(unit=label, period=t, first_treat=2 * on, dose=dose, outcome=y))
                for t, y in enumerate([np.zeros(54), *later], start=1)
            ).sort_values(["unit", "period"])
            ses.append(self._fit(data, None, treatment_type="discrete").dose_response_att.se)
        np.testing.assert_allclose(ses[0], ses[1], rtol=1e-10)
        # Mean over three periods of errors s and -s/2: those of a sixth of s.
        A, r, h, s2 = dose_fit(np.eye(2)[(dose[on] - 1).astype(int)], s[on] / 6)
        want = np.sqrt(A[0] ** 2 @ (r**2 / (1 - h) + h * s2))
        assert ses[0][0] == pytest.approx(want, rel=1e-8)

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_small_precision_weights_are_not_rounding(self, n_boot):
        """A common shift of the outcomes raises the rounding cutoff, which applies
        to the residuals themselves, not to their products with the weights."""
        from diff_diff import SurveyDesign

        dose = np.r_[1.0, 1.0, np.full(22, 2.0)]
        s = np.tile([1.0, -1.0], 27)
        w = np.r_[np.full(24, 2.0**-20), np.ones(30)]
        ses = []
        for shift in (0.0, 2.0**32):
            data, _, _ = self._panel(dose, 30, 0, w=w, s=s)
            data["outcome"] = shift + (data["period"] == 2) * (data["dose"] + data["s"])
            design = SurveyDesign(weights="w", weight_type="aweight")
            res = self._fit(
                data, None, design, treatment_type="discrete", n_bootstrap=n_boot, seed=1
            )
            ses.append(res.dose_response_att.se)
        assert np.isfinite(ses).all()
        np.testing.assert_allclose(ses[0], ses[1], rtol=1e-6)
        if n_boot == 0:
            A, r, h, s2 = dose_fit(np.eye(2)[(dose - 1).astype(int)], s[:24])
            score = np.r_[A[0] * hc2(r, h), -s[24:] / 30]
            want = np.sqrt(54 / 53 * score @ score + h * s2 @ A[0] ** 2)
            assert ses[1][0] == pytest.approx(want, rel=1e-6)

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_small_weights_and_outcomes_keep_the_pooled_part(self, n_boot):
        """Precision weights are relative and the outcome's unit is a choice: neither
        changes the inference, however small their product with the squares."""
        from diff_diff import SurveyDesign

        w = np.r_[np.full(100, 2.0**-400), np.ones(60)]
        data, dy, dy0 = self._panel(self.ISOLATED, 60, 0, w=w)
        fits = []
        for unit in (1.0, 2.0**-365):
            scaled = data.assign(outcome=data["outcome"] * unit)
            design = SurveyDesign(weights="w", weight_type="aweight")
            res = self._fit(scaled, [1.1], design, n_bootstrap=n_boot, seed=1)
            curve = res.dose_response_att
            row = curve.to_dataframe().iloc[0]
            ends = [curve.conf_int_lower[0] / unit, curve.conf_int_upper[0] / unit]
            fits.append([curve.se[0] / unit, *ends, float(row["p_value"])])
        assert np.isfinite(fits).all()
        np.testing.assert_allclose(fits[0], fits[1], rtol=1e-6)
        if n_boot == 0:
            A, r, h, s2 = dose_fit(self._cubic(self.ISOLATED, 1.1), dy - dy0.mean())
            psi = np.r_[A[0] * hc2(r, h), -(dy0 - dy0.mean()) / 60]
            psi = psi - psi.mean()
            want = np.sqrt(160 / 159 * psi @ psi + h * s2 @ A[0] ** 2)
            assert fits[1][0] == pytest.approx(want, rel=1e-6)

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("scales", [(1e-80, 1e80), (1e80, 1e-80)])
    def test_periods_on_very_different_scales(self, scales, n_boot):
        dose, s = np.repeat([1.0, 0.0], 24), np.tile([1.0, -1.0], 24)
        data = pd.concat(
            pd.DataFrame(
                dict(
                    unit=np.arange(48),
                    period=t + 1,
                    first_treat=np.where(dose > 0, 2, 0),
                    dose=dose,
                    outcome=(dose + s) * k,
                )
            )
            for t, k in enumerate((0.0, *scales))
        )
        res = self._fit(data, None, treatment_type="discrete", n_bootstrap=n_boot, seed=1)
        # The large period's weight is 1/2; h = 1/24 and s^2 = 24/23.
        want = 0.5e80 * np.sqrt([1 / 23 + 1 / (24 * 23) + 1 / 24, 1 / 12])
        got = [res.dose_response_att.se[0], res.se]
        assert got == pytest.approx(want, rel=0.2 if n_boot else 1e-10)
        assert np.isfinite([*res.conf_int, *res.overall_acrt_conf_int]).all()

    def test_seeded_draws_do_not_depend_on_the_grid(self):
        data, _, _ = self._panel(self.ISOLATED, 60, seed=0)
        one, two = (self._fit(data, at, n_bootstrap=199, seed=1) for at in ([1.1], [1.1, 7.0]))
        assert one.overall_acrt_se == pytest.approx(two.overall_acrt_se, rel=1e-9)
        for a, b in (
            (one.dose_response_att, two.dose_response_att),
            (one.dose_response_acrt, two.dose_response_acrt),
        ):
            assert a.se[0] == pytest.approx(b.se[0], rel=1e-9)
            assert a.conf_int_lower[0] == pytest.approx(b.conf_int_lower[0], rel=1e-9)

    def test_bootstrap_draws_of_the_exact_fit_terms_keep_their_order(self, monkeypatch):
        """The original exact-fit normal stream precedes other plug-in rows."""
        import diff_diff.continuous_did as module

        # The peer-mean normals come after all plug-in rows, so replay the original
        # normals here to isolate their ordering.
        monkeypatch.setattr(module, "_resample_exact_errors", lambda draws, pool, mean_noise: draws)
        rng = np.random.default_rng(4)
        first = np.r_[2, np.full(30, 3), np.zeros(30, int)]
        data = pd.DataFrame(
            dict(
                unit=np.tile(np.arange(61), 3),
                period=np.repeat([1, 2, 3], 61),
                first_treat=np.tile(first, 3),
                dose=np.tile((first > 0) * 1.0, 3),
                outcome=rng.normal(size=183),
            )
        )
        seen = []

        def fit():
            res = self._fit(data, None, treatment_type="discrete", n_bootstrap=199, seed=1)
            table = res.aggregate("event_study").to_dataframe()
            seen.append(res.dose_response_att.se[0])
            return np.r_[res.se, res.conf_int, table["se"], table["conf_int_lower"]]

        with_rows = fit()
        monkeypatch.setattr(module, "_absorbed_error_rows", lambda infos, weights: np.zeros((0, 0)))
        np.testing.assert_array_equal(with_rows, fit())
        assert seen[0] != seen[1]

    def test_overall_att_and_event_study_do_not_move(self):
        """They average the outcome changes and do not use the dose regression."""
        data, dy, dy0 = self._panel(self.ISOLATED, 60, seed=0)
        res = self._fit(data, [1.1])
        want = np.sqrt(dy.var() / len(dy) + dy0.var() / len(dy0))
        assert res.se == pytest.approx(want, rel=1e-10)
        assert res.aggregate("event_study").to_dataframe()["se"].dropna().iloc[-1] == pytest.approx(
            want, rel=1e-10
        )


# =============================================================================
# Covariate adjustment — API, params, and fail-closed behavior
# =============================================================================


def _cov_data(seed=5, n_units=120):
    """Continuous-DiD panel with one covariate column added."""
    data = generate_continuous_did_data(n_units=n_units, n_periods=3, seed=seed, noise_sd=0.5)
    rng = np.random.default_rng(seed)
    # time-invariant covariate (one value per unit)
    uc = data.groupby("unit").ngroup().to_numpy()
    per_unit = rng.normal(size=data["unit"].nunique())
    data["x1"] = per_unit[uc]
    return data


class TestDesignMissingVariance:
    """Dose-curve standard errors under strata, fpc, PSUs and replicate weights
    (REGISTRY ContinuousDiD Note #20, issue #1290)."""

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("panel_name", ["spline", "nyt", "discrete", "exact", "lone"])
    def test_unchanged_results(self, panel_name, n_boot, monkeypatch):
        """Estimates of every design, and everything without a design or with weights
        only. The inference of the spline ACRT holds without the jackknife."""
        import json

        import diff_diff.continuous_did as module
        from diff_diff.bootstrap_chunking import effective_weight_backend
        from tests import _capture_continuous_did_design_baseline as base

        stored = json.loads(base.PATH.read_text())[effective_weight_backend()]
        cases = [c for c in base.cases() if c[0] == panel_name and c[2] == n_boot]
        assert len(cases) == (9 if n_boot else 11)
        for case in cases:
            with base.normal_exact_draws():
                fitted = base.fit(*case)
            got, want = base.results(fitted, case[1]), stored["/".join(map(str, case))]
            assert got.keys() == want.keys()
            if case[1] not in base.FULL and len(got) > 1:
                with monkeypatch.context() as m:
                    m.setattr(module, "_jackknife_means", lambda *args: None)
                    with base.normal_exact_draws():
                        linear = base.results(base.fit(*case), case[1])
                got.update({key: linear[key] for key in ("acrt", "acrt_d")})
            for key in want:
                np.testing.assert_allclose(
                    got[key],
                    want[key],
                    rtol=1e-8 if n_boot else 1e-10,
                    atol=1e-12,
                    err_msg=f"{case} {key}",
                )

    # -- an independent dense version ------------------------------------------

    @staticmethod
    def _frame(cohorts=(2,), periods=(1, 2), size=30, n_control=30, psu_size=3, seed=0, **kw):
        """One row per unit (doses, design columns) and its outcomes by period."""
        rng = np.random.default_rng(seed)
        first = np.repeat([*cohorts, 0], [size] * len(cohorts) + [n_control])
        n = len(first)
        grid = kw.get("doses", np.exp(0.5 * rng.normal(size=size)))
        dose = np.r_[np.tile(grid, len(cohorts)), np.zeros(n_control)]
        order = rng.permutation(n) if kw.get("mixed", True) else np.arange(n)
        psu = np.empty(n, dtype=int)
        psu[order] = np.arange(n) // psu_size
        n_psu = psu.max() + 1
        y = rng.normal(size=(n, len(periods))) + rng.normal(size=(n_psu, len(periods)))[psu]
        unit = pd.DataFrame(
            dict(
                first_treat=first,
                dose=dose,
                psu=psu,
                s=psu % 4,
                one=0,
                single=np.where(psu == 0, 9, psu % 4),
                w=np.round(np.exp(0.5 * rng.normal(size=n)), 3),
                f=rng.integers(1, 4, n).astype(float),
            )
        )
        for col in ("s", "one", "single"):
            count = unit.groupby(col)["psu"].nunique()
            unit[f"N_{col}"] = 2.0 * unit[col].map(count)
            unit[f"n_{col}"] = 3.0 * unit[col].map(unit[col].value_counts())
        return unit, y, np.asarray(periods)

    @staticmethod
    def _replicates(unit, kind):
        """Replicate columns, as (columns, SurveyDesign arguments)."""
        from scipy.linalg import hadamard

        psu, w = unit["psu"].to_numpy(), unit["w"].to_numpy()
        n_psu = psu.max() + 1
        if kind == "JK1":
            ratio = np.where(psu[:, None] == np.arange(n_psu), 0, n_psu / (n_psu - 1))
            args = dict(replicate_method="JK1")
        elif kind == "JKn":  # stratum s, one PSU dropped at a time
            s = unit["s"].to_numpy()
            of = unit.groupby("psu")["s"].first().to_numpy()
            n_h = np.bincount(of)
            up = n_h[of] / (n_h[of] - 1)
            ratio = np.where(s[:, None] == of, np.where(psu[:, None] == np.arange(n_psu), 0, up), 1)
            args = dict(replicate_method="JKn", replicate_strata=of.tolist())
        else:
            sign = hadamard(32)[:, 1 + psu // 2].T * np.where(psu % 2, -1, 1)[:, None]
            rho = 0.3 if kind == "Fay" else 0.0
            ratio = 1 + (1 - rho) * sign * (0.5 if kind == "SDR" else 1.0)
            args = dict(replicate_method=kind, **({"fay_rho": rho} if kind == "Fay" else {}))
        cols = {f"r{j}": w * ratio[:, j] for j in range(ratio.shape[1])}
        return cols, dict(weights="w", replicate_weights=list(cols), **args)

    @staticmethod
    def _fit(unit, y, periods, design, **kw):
        n = len(unit)
        data = pd.concat(
            [
                unit.assign(unit=np.arange(n), period=t, outcome=y[:, j])
                for j, t in enumerate(periods)
            ]
        )
        kw = {"num_knots": 0, **kw}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ContinuousDiD(**kw).fit(
                data, "outcome", "unit", "period", "first_treat", "dose", survey_design=design
            )

    @staticmethod
    def _sampled(unit, y, design):
        """The units as the design samples them: frequency weights without a PSU count
        every copy, so the independent versions see each copy as a unit."""
        if design.weight_type != "fweight" or design.psu or design.replicate_weights:
            return unit, y
        at = np.repeat(np.arange(len(unit)), unit[design.weights].to_numpy().astype(int))
        return unit.iloc[at].assign(**{design.weights: 1.0}).reset_index(drop=True), y[at]

    @staticmethod
    def _dose_ses(res):
        return np.r_[res.overall_acrt_se, res.dose_response_att.se, res.dose_response_acrt.se]

    def _added(self, monkeypatch, *args, **kw):
        """The variance the correction adds, from the fits with and without it."""
        with_term = self._dose_ses(self._fit(*args, **kw))
        with monkeypatch.context() as m:
            _without_design_term(m)
            raw = self._dose_ses(self._fit(*args, **kw))
        assert np.all(with_term >= raw * (1 - 1e-12))
        return with_term**2 - raw**2, with_term, raw

    @staticmethod
    def _dense_form(unit, design):
        """``A`` with the design variance ``s'As``, and the sampling units."""
        n, get = len(unit), lambda c: unit[c].to_numpy() if c else None
        if design.replicate_weights:
            w = get("w")
            safe = np.where(w > 0, w, 1.0)
            ratio = unit[design.replicate_weights].to_numpy() / safe[:, None]
            R = ratio.shape[1]
            factor = {
                "JK1": np.full(R, (R - 1) / R),
                "BRR": np.full(R, 1 / R),
                "SDR": np.full(R, 4 / R),
                "Fay": np.full(R, 1 / (R * (1 - design.fay_rho) ** 2)),
            }.get(design.replicate_method)
            if factor is None:
                n_h = pd.Series(design.replicate_strata).map(
                    pd.Series(design.replicate_strata).value_counts()
                )
                factor = ((n_h - 1) / n_h).to_numpy()
            centre = 1.0 if design.mse else ratio.mean(axis=1, keepdims=True)
            root = (ratio - centre) * np.sqrt(factor)
            return root @ root.T, get("psu")
        strata = get(design.strata) if design.strata else np.zeros(n, dtype=int)
        psu = get(design.psu) if design.psu else np.arange(n)
        Z = (psu[:, None] == np.unique(psu)).astype(float)
        of = np.array([strata[psu == p][0] for p in np.unique(psu)])
        A = np.zeros((n, n))
        for h in np.unique(of):
            inside, n_h = of == h, (of == h).sum()
            if n_h == 1:
                if design.lonely_psu == "adjust" and design.strata:
                    dev = Z[:, inside][:, 0] - Z.mean(axis=1)
                    A += np.outer(dev, dev)
                continue
            f = n_h / get(design.fpc)[strata == h][0] if design.fpc else 0.0
            C = Z[:, inside] - Z[:, inside].mean(axis=1, keepdims=True)
            A += (1 - f) * n_h / (n_h - 1) * C @ C.T
        return A, psu

    def _dense(self, unit, y, periods, design, at, levels=None):
        """The added variance by explicit matrices, per target, summed over cohorts."""
        unit, y = self._sampled(unit, y, design)
        A, code = self._dense_form(unit, design)
        w = unit[design.weights].to_numpy() if design.weights else np.ones(len(unit))
        precision = design.weight_type != "pweight"
        first, dose = unit["first_treat"].to_numpy(), unit["dose"].to_numpy()
        on = (first > 0) & (dose > 0) & (w > 0)
        total = 0.0
        for g in np.unique(first[on]):
            post = periods >= g
            change = (y[:, post] - y[:, [np.flatnonzero(periods < g)[-1]]]).mean(axis=1)
            own, controls = np.flatnonzero(on & (first == g)), np.flatnonzero(
                (first == 0) & (w > 0)
            )
            if levels is None:
                X = dose[own, None] ** np.arange(4)
                slopes = np.arange(4) * dose[own, None] ** np.maximum(np.arange(4) - 1, 0)
                rows = np.asarray(at)[:, None] ** np.arange(4)
                d_rows = np.arange(4) * np.asarray(at)[:, None] ** np.maximum(np.arange(4) - 1, 0)
                targets = np.vstack([np.average(slopes, axis=0, weights=w[own]), rows, d_rows])
            else:
                X = (dose[own, None] == levels).astype(float)
                J = len(levels)
                step = np.eye(J) - np.vstack([np.zeros(J), np.eye(J)[:-1]])
                D = step / np.r_[levels[0], np.diff(levels)][:, None]
                share = np.array([w[own][dose[own] == d].sum() for d in levels]) / w[own].sum()
                targets = np.vstack([share @ D, np.eye(J), D])
            W = np.diag(w[own])
            coef = np.linalg.solve(X.T @ W @ X, X.T @ W)
            M_t = np.eye(len(own)) - X @ coef
            wc = w[controls] / w[controls].sum()
            M_c = np.eye(len(controls)) - np.outer(np.ones(len(controls)), wc)

            def components(M, idx):
                a = w[idx] if precision else np.ones(len(idx))
                D_a, V = np.diag(a), np.diag(1 / a)
                Z = (code[idx][:, None] == np.unique(code[idx])).astype(float)
                inner = D_a - D_a @ Z @ np.linalg.inv(Z.T @ D_a @ Z) @ Z.T @ D_a
                r = M @ change[idx]
                m = np.array(
                    [[np.trace(D @ M @ S @ M.T) for S in (V, Z @ Z.T)] for D in (D_a, inner)]
                )
                obs = np.array([r @ D_a @ r, r @ inner @ r])
                K = np.sqrt(D_a) @ M @ V @ M.T @ np.sqrt(D_a)
                df = np.trace(K) ** 2 / np.trace(K @ K)
                between = np.trace(np.linalg.inv(Z.T @ D_a @ Z) @ Z.T @ D_a @ M @ Z)
                grouped = Z.shape[1] < len(idx)
                enough = df >= 20 - 1e-6 and (not grouped or between >= 10 - 1e-6)
                if not grouped:
                    return (obs[0] / m[0, 0], 0.0), enough
                s2, t2 = np.linalg.solve(m, obs)
                if t2 < 0:
                    s2, t2 = obs[0] / m[0, 0], 0.0
                elif s2 < 0:
                    s2, t2 = 0.0, obs[0] / m[0, 1]
                return (s2, t2), enough

            (s2, t2), enough = components(M_t, own)
            if not enough:
                idx, M = np.r_[own, controls], np.zeros((len(own) + len(controls),) * 2)
                M[: len(own), : len(own)], M[len(own) :, len(own) :] = M_t, M_c
                (s2, t2), _ = components(M, idx)
            v = 1 / w[own] if precision else np.ones(len(own))
            omega = s2 * np.diag(v) + t2 * (code[own][:, None] == code[own])
            lost = omega - M_t @ omega @ M_t.T
            q, r_ = np.linalg.qr(np.sqrt(W) @ X)
            load = np.sqrt(W) @ q
            sub = A[np.ix_(own, own)]
            K = X.shape[1]
            B = np.array(
                [
                    [np.sum(sub * np.outer(load[:, k], load[:, m]) * lost) for m in range(K)]
                    for k in range(K)
                ]
            )
            lam, vec = np.linalg.eigh((B + B.T) / 2)
            a = targets @ np.linalg.inv(r_) @ vec
            total = total + (w[own].sum() / w[on].sum()) ** 2 * a**2 @ np.maximum(lam, 0)
        return total

    AT = [0.7, 1.0, 1.4]
    TAYLOR = {
        "strata": dict(strata="s"),
        "fpc": dict(strata="one", fpc="n_one"),
        "strata_fpc": dict(weights="w", strata="s", fpc="n_s"),
        "psu": dict(weights="w", psu="psu"),
        "psu_fpc": dict(psu="psu", strata="s", fpc="N_s", weights="w"),
        "remove": dict(psu="psu", strata="single", weights="w"),
        "certainty": dict(psu="psu", strata="single", weights="w", lonely_psu="certainty"),
        "adjust": dict(psu="psu", strata="single", weights="w", lonely_psu="adjust"),
        "aweight": dict(weights="w", weight_type="aweight", psu="psu"),
        "fweight": dict(weights="f", weight_type="fweight", psu="psu"),
        "fweight_strata": dict(weights="f", weight_type="fweight", strata="s"),
    }

    @pytest.mark.parametrize("group", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("cohorts, periods", [((2,), (1, 2)), ((2, 3, 5), (1, 2, 3, 4, 5))])
    @pytest.mark.parametrize("name", list(TAYLOR))
    def test_matches_explicit_matrices(self, monkeypatch, name, cohorts, periods, group):
        from diff_diff import SurveyDesign

        design = SurveyDesign(**self.TAYLOR[name])
        unit, y, periods = self._frame(cohorts, periods)
        got, _, _ = self._added(
            monkeypatch, unit, y, periods, design, dvals=self.AT, control_group=group
        )
        want = self._dense(unit, y, periods, design, self.AT)
        assert (want > 0).all()
        np.testing.assert_allclose(got, want, rtol=1e-7)

    @pytest.mark.parametrize("mse", [False, True])
    @pytest.mark.parametrize("weight_type", ["pweight", "aweight", "fweight"])
    @pytest.mark.parametrize("kind", ["JK1", "JKn", "BRR", "Fay", "SDR"])
    def test_matches_explicit_matrices_on_replicates(self, monkeypatch, kind, weight_type, mse):
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2, 3), (1, 2, 3))
        if weight_type == "fweight":
            unit["w"] = unit["f"]
        columns, args = self._replicates(unit, kind)
        unit = unit.assign(**columns)
        design = SurveyDesign(**args, weight_type=weight_type, mse=mse)
        got, _, _ = self._added(monkeypatch, unit, y, periods, design, dvals=self.AT)
        np.testing.assert_allclose(got, self._dense(unit, y, periods, design, self.AT), rtol=1e-7)

    @pytest.mark.parametrize("name", ["psu", "adjust", "strata_fpc"])
    @pytest.mark.parametrize("case", ["zero_weights", "dropped", "small", "discrete"])
    def test_matches_explicit_matrices_in_other_samples(self, monkeypatch, name, case):
        """Units of weight zero, dropped units without a dose (both still count in
        the design), a small cohort (pooled with its controls), discrete doses."""
        from diff_diff import SurveyDesign

        kw = {"dvals": self.AT}
        levels, extra = None, {}
        if case == "small":
            extra = dict(size=12)
        if case == "discrete":
            levels = np.array([1.0, 2.0, 4.0])
            extra = dict(doses=np.repeat(levels, [14, 12, 4]))
            kw = {"treatment_type": "discrete"}
        unit, y, periods = self._frame((2, 3), (1, 2, 3), **extra)
        if case == "zero_weights":
            unit.loc[::7, "w"] = 0.0
        if case == "dropped":
            unit.loc[[3, 4, 11], "dose"] = 0.0
        design = SurveyDesign(**{"weights": "w", **self.TAYLOR[name]})
        got, _, _ = self._added(monkeypatch, unit, y, periods, design, **kw)
        want = self._dense(unit, y, periods, design, self.AT, levels)
        np.testing.assert_allclose(got, want, rtol=1e-7)

    # -- properties -------------------------------------------------------------

    @pytest.mark.parametrize("name", list(TAYLOR) + ["JK1", "JKn", "BRR", "Fay", "SDR"])
    @pytest.mark.parametrize("mse", [False, True])
    def test_the_root_gives_the_design_variance(self, name, mse):
        from diff_diff import SurveyDesign
        from diff_diff.continuous_did import _DesignRoot
        from diff_diff.survey import (
            _resolve_survey_for_fit,
            compute_replicate_if_variance,
            compute_survey_if_variance,
        )

        unit, _, _ = self._frame((2,))
        if name in self.TAYLOR:
            args = self.TAYLOR[name]
        else:
            columns, args = self._replicates(unit, name)
            unit, args = unit.assign(**columns), {**args, "mse": mse}
        resolved = _resolve_survey_for_fit(SurveyDesign(**args), unit, "analytical")[0]
        rng = np.random.default_rng(1)
        idx = rng.permutation(len(unit))[:25]  # scores of some units, in any order
        X = rng.normal(size=(25, 3)) * [1.0, 1e-3, 1e3]
        got = np.sum(_DesignRoot(resolved).rows(idx, X) ** 2, axis=0)
        for k in range(3):
            psi = np.zeros(len(unit))
            psi[idx] = X[:, k]
            if resolved.uses_replicate_variance:
                want = compute_replicate_if_variance(psi, resolved)[0]
            else:
                want = compute_survey_if_variance(psi, resolved)
            assert got[k] == pytest.approx(want, rel=1e-10)

    def test_raw_plus_added_is_the_true_variance(self, monkeypatch):
        """With known error variances, what is added is what the raw residuals miss
        on average of the design variance of the errors themselves."""
        import diff_diff.continuous_did as module
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2,))
        design = SurveyDesign(strata="s", psu="psu", fpc="N_s")
        A, code = self._dense_form(unit, design)
        own = np.flatnonzero(unit["first_treat"] > 0)
        dose = unit["dose"].to_numpy()[own]
        X, at = dose[:, None] ** np.arange(4), dose.max()
        M = np.eye(len(own)) - X @ np.linalg.pinv(X)
        omega = 1.4 * np.eye(len(own)) + 0.6 * (code[own][:, None] == code[own])
        load = at ** np.arange(4) @ np.linalg.pinv(X)
        sub = A[np.ix_(own, own)] * np.outer(load, load)
        raw, true = np.sum(sub * (M @ omega @ M.T)), np.sum(sub * omega)
        assert raw < 0.6 * true
        # The library works relative to the largest residual.
        top = np.max(np.abs(M @ (y[own, 1] - y[own, 0])))
        known = (1.4 / top**2, 0.6 / top**2, 99.0, True)
        monkeypatch.setattr(module, "_error_components", lambda *a: known)
        added, _, _ = self._added(monkeypatch, unit, y, periods, design, dvals=[at])
        assert raw + added[1] == pytest.approx(true, rel=1e-8)

    def test_the_eigenvalue_floor_only_adds(self, monkeypatch):
        """With unequal weights the matrix ``B`` can be indefinite: the residuals then
        overstate the variance in some direction, and nothing is subtracted for it."""
        import diff_diff.continuous_did as module
        from diff_diff import SurveyDesign

        rng = np.random.default_rng(30)
        unit, y = self._psu_doses(20, 5)
        unit["w"] = np.exp(1.2 * rng.normal(size=len(unit)))
        own = np.flatnonzero(unit["first_treat"] > 0)
        dose, w = unit["dose"].to_numpy()[own], unit["w"].to_numpy()[own]
        X = dose[:, None] ** np.arange(4)
        coef = np.linalg.solve(X.T @ (w[:, None] * X), X.T * w)
        M = np.eye(len(own)) - X @ coef
        design = SurveyDesign(weights="w", psu="psu")
        A, code = self._dense_form(unit, design)
        omega = 1.4 * np.eye(len(own)) + 0.6 * (code[own][:, None] == code[own])
        lost = (omega - M @ omega @ M.T) * A[np.ix_(own, own)]
        at = np.quantile(dose, np.linspace(0, 1, 25))
        load = at[:, None] ** np.arange(4) @ coef
        want = np.einsum("ij,jk,ik->i", load, lost, load)
        r = M @ (y[own, 1] - y[own, 0])
        top = np.max(np.abs(r))
        known = (1.4 / top**2, 0.6 / top**2, 99.0, True)
        monkeypatch.setattr(module, "_error_components", lambda *a: known)
        added, _, _ = self._added(monkeypatch, unit, y, (1, 2), design, dvals=at)
        got = added[1 : 1 + len(at)]
        assert np.all(got >= want * (1 - 1e-9))
        assert np.max(got / want) > 1.2

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("treatment", ["continuous", "discrete"])
    def test_frequency_weights_are_not_residual_df(self, treatment, n_boot):
        """In a named PSU, few treated units of frequency 8 leave few residuals, whatever
        their frequencies: the controls estimate the error, also for a unit that is alone
        at its dose, and without them there is no variance."""
        from diff_diff import SurveyDesign

        dose_t = [1.0, 1, 2, 2, 3, 3, 4.2] if treatment == "continuous" else [1.0, 2, 3, 4]
        design = SurveyDesign(weights="w", strata="s", psu="p", weight_type="fweight")

        def fit(n_c, scale=1.0):
            dose = np.r_[dose_t, np.zeros(n_c)]
            unit = pd.DataFrame(dict(first_treat=np.where(dose > 0, 2, 0), dose=dose))
            unit["w"], unit["s"] = np.where(dose > 0, 8.0, 1.0), np.arange(len(dose)) % 2
            unit["p"] = np.arange(len(dose))
            y = np.random.default_rng(0).normal(size=(len(dose), 2))
            y[dose == 0] *= scale
            data = pd.concat(
                [unit.assign(unit=unit.index, period=t + 1, outcome=y[:, t]) for t in (0, 1)]
            )
            est = ContinuousDiD(
                treatment_type=treatment, n_bootstrap=n_boot, seed=1, dvals=dose_t[-1:]
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return est.fit(
                    data, "outcome", "unit", "period", "first_treat", "dose", survey_design=design
                )

        base, louder = self._dose_ses(fit(60)), self._dose_ses(fit(60, 3.0))
        # ACRT(d) has no part from the control mean.
        assert base[-1] > 0.3 and louder[-1] > 1.5 * base[-1]
        few = fit(5)
        assert np.isnan(self._dose_ses(few)).all()
        assert np.isfinite(few.dose_response_att.effects).all()
        assert np.isfinite(few.se)

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("n_c, certainty", [(1, True), (1, False), (6, False)])
    def test_a_shock_nothing_estimates_is_withheld(self, n_c, certainty, n_boot):
        """A curve through the means of three treated PSUs, and all controls in one
        PSU: no interval. Six control PSUs estimate the shock. A single sampled
        control PSU is also Deviation #11, which does not cover the slopes."""
        from diff_diff import SurveyDesign

        dose = np.r_[np.repeat([1.0, 2.0, 4.0], 20), np.zeros(20 * n_c)]
        on, psu = dose > 0, np.repeat(np.arange(3 + n_c), 20)
        unit = pd.DataFrame(dict(first_treat=np.where(on, 2, 0), dose=dose, psu=psu, s=1 - on))
        unit["unit"], unit["N"] = np.arange(len(unit)), np.where(
            on, 6.0, 1.0 if certainty else 12.0
        )
        shock = np.array([1.0, -1.0, 1.0, 1.5, -1.5, 1.5, -1.5, 1.5, -1.5])
        y = np.tile([1.0, -1.0], len(unit) // 2) + shock[psu]
        data = pd.concat([unit.assign(period=1, outcome=0.0), unit.assign(period=2, outcome=y)])
        design = SurveyDesign(strata="s", psu="psu", fpc="N", lonely_psu="certainty")
        if not certainty:
            design = SurveyDesign(psu="psu")
        est = ContinuousDiD(degree=1, num_knots=1, dvals=[4.0], n_bootstrap=n_boot, seed=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(
                data, "outcome", "unit", "period", "first_treat", "dose", survey_design=design
            )
        told = any("nothing in the data estimates" in str(c.message) for c in caught)
        assert told == (n_c == 1)
        assert np.isfinite([res.att, res.overall_acrt]).all()
        assert np.isfinite([res.se, res.p_value]).all() == (certainty or n_c == 6)
        assert np.isfinite(res.dose_response_att.effects).all()
        assert np.isfinite(res.dose_response_acrt.effects).all()
        ses = self._dose_ses(res)
        if n_c == 6:
            assert ses[1] > 0.6
            return
        assert np.isnan(ses).all()
        for curve in (res.dose_response_att, res.dose_response_acrt):
            table = curve.to_dataframe()
            assert (
                table[["se", "conf_int_lower", "conf_int_upper", "p_value"]].isna().all(axis=None)
            )
        assert np.isnan([res.overall_acrt_p_value, *res.overall_acrt_conf_int]).all()

    @pytest.mark.parametrize("route", ["psu", "bootstrap", "JK1"])
    def test_the_controls_estimate_a_shock_the_treated_units_cannot(self, route):
        """30 treated units in PSUs of their own have the df, but the only two that
        share a PSU are each alone at a dose: the 14 control PSUs tell the shock."""
        from diff_diff import SurveyDesign

        dose = np.r_[np.ones(30), 2.0, 3.0, np.zeros(42)]
        psu = np.r_[np.arange(30), 30, 30, 31 + np.arange(42) // 3]
        n_psu = psu.max() + 1
        rng = np.random.default_rng(0)
        reps = {f"r{j}": np.where(psu == j, 0.0, n_psu / (n_psu - 1)) for j in range(n_psu)}
        unit = pd.DataFrame(
            dict(unit=np.arange(len(dose)), first_treat=np.where(dose > 0, 2, 0), dose=dose)
        ).assign(psu=psu, w=1.0, **reps)
        y = 2 * dose + rng.normal(size=n_psu)[psu] + rng.normal(size=len(dose))
        data = pd.concat([unit.assign(period=1, outcome=0.0), unit.assign(period=2, outcome=y)])
        design = SurveyDesign(psu="psu")
        if route == "JK1":
            design = SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1")
        est = ContinuousDiD(
            treatment_type="discrete", n_bootstrap=199 if route == "bootstrap" else 0, seed=1
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(
                data, "outcome", "unit", "period", "first_treat", "dose", survey_design=design
            )
        assert not any("nothing in the data estimates" in str(c.message) for c in caught)
        se = res.dose_response_att.se
        # One unit's error and its PSU's shock, each of variance 1, at doses 2 and 3.
        assert np.all((se[1:] > 0.9) & (se[1:] < 2.2)) and se[0] < 0.6
        assert np.isfinite(self._dose_ses(res)).all()

    def test_a_scaled_replicate_contrast_keeps_its_variance(self):
        """Ratios a rounding distance apart, times a large ``replicate_scale``."""
        from diff_diff import SurveyDesign
        from diff_diff.continuous_did import _DesignRoot
        from diff_diff.survey import compute_replicate_if_variance

        e = 2.0**-46
        unit = pd.DataFrame(dict(w=[1.0] * 3, r0=[1 + e, 1, 1], r1=[1 - e, 1, 1]))
        design = SurveyDesign(
            weights="w",
            replicate_weights=["r0", "r1"],
            replicate_method="JK1",
            replicate_scale=2.0**92,
        ).resolve(unit)
        root = _DesignRoot(design).rows(np.arange(3), np.eye(3))
        want, _ = compute_replicate_if_variance(np.array([1.0, 0, 0]), design)
        assert want == pytest.approx(1.0) and np.sum(root[:, 0] ** 2) == pytest.approx(want)
        # A unit whose weight never moves: exactly none.
        assert not root[:, 1:].any()

    @pytest.mark.parametrize("route", ["psu", "bootstrap", "JK1"])
    def test_the_level_of_one_control_does_not_matter(self, route):
        """Adding ``2^44`` to both outcomes of a control leaves every change as it is."""
        from diff_diff import SurveyDesign

        dose = np.r_[np.repeat([1.125, 1.15625, 3.125, 3.15625], [2, 24, 24, 24]), np.zeros(40)]
        n = len(dose)
        rng = np.random.default_rng(0)
        # Multiples of 1/64: exact at either level.
        change = np.round(64 * (2 * dose + 16 * rng.normal(size=n))) / 64
        unit = pd.DataFrame(
            dict(first_treat=np.where(dose > 0, 2, 0), dose=dose, psu=np.arange(n), w=1.0)
        )
        design = SurveyDesign(psu="psu")
        if route == "JK1":
            cols, args = self._replicates(unit, "JK1")
            unit, design = unit.assign(**cols), SurveyDesign(**args)
        kw = dict(degree=3, dvals=[2.125], n_bootstrap=199 if route == "bootstrap" else 0, seed=1)
        fits = []
        for level in (0.0, 2.0**44):
            y = np.c_[np.zeros(n), change]
            y[-1] += level
            fits.append(self._fit(unit, y, (1, 2), design, **kw))
        assert fits[0].dose_response_att.effects[0] == fits[1].dose_response_att.effects[0]
        # Above the rounding cutoff of an SE, 1e-12 * 2^44 = 17.6; most residuals are not.
        assert fits[0].dose_response_att.se[0] > 17.6
        np.testing.assert_allclose(
            self._dose_ses(fits[1])[1], self._dose_ses(fits[0])[1], rtol=1e-9
        )

    @staticmethod
    def _balanced(rng, n_levels):
        """Four treated strata of two PSUs in which every PSU has the same sum of root
        weights at each dose, from 1 to 8 units of weight ``(8 / k)^2``."""
        rows = []
        for j in range(8):
            for level in range(1, n_levels + 1):
                # The two PSUs of a stratum differ in size at the first dose.
                k = (8, 1)[j % 2] if level == 1 else int(rng.choice([1, 2, 4, 8]))
                rows += [(float(level), j, j // 2, (8 / k) ** 2)] * k
        for j in range(20):
            rows += [(0.0, 8 + j, 4 + j % 2, 1.0)] * 3
        unit = pd.DataFrame(rows, columns=["dose", "psu", "s", "w"])
        unit["first_treat"] = np.where(unit["dose"] > 0, 2, 0)
        y = np.zeros((len(unit), 2))
        y[:, 1] = 2 * unit["dose"] + rng.normal(size=28)[unit["psu"]] + rng.normal(size=len(unit))
        return unit, y

    @pytest.mark.parametrize("n_levels", [1, 2, 3])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_contrasts_that_cancel_on_the_basis_keep_their_variance(
        self, monkeypatch, n_levels, seed
    ):
        """The PSU totals of the fitted basis are equal within each stratum, those of the
        scores are not: Taylor equals the dense version and JKn on the same PSUs."""
        from diff_diff import SurveyDesign

        unit, y = self._balanced(np.random.default_rng(seed), n_levels)
        design = SurveyDesign(weights="w", strata="s", psu="psu")
        args = (y, np.array([1, 2]))
        kw = dict(treatment_type="discrete")
        if n_levels == 1:  # ATT(1) and its ACRT are the overall ATT (Note #21)
            res = self._fit(unit, *args, design, **kw)
            assert res.se > 0.01
            np.testing.assert_allclose(self._dose_ses(res), res.se, rtol=1e-10)
            return
        added, taylor, _ = self._added(monkeypatch, unit, *args, design, **kw)
        want = self._dense(unit, *args, design, None, levels=np.arange(1.0, n_levels + 1))
        assert want[1] > 0.001
        np.testing.assert_allclose(added, want, rtol=1e-6, atol=1e-10)

        cols, jkn = self._replicates(unit, "JKn")
        jkn["mse"] = True
        same = self._dose_ses(self._fit(unit.assign(**cols), *args, SurveyDesign(**jkn), **kw))
        np.testing.assert_allclose(same, taylor, rtol=1e-6)

    def test_contrasts_that_cancel_on_the_basis_bootstrap(self, monkeypatch):
        """The same panel under the multiplier bootstrap."""
        from diff_diff import SurveyDesign

        unit, y = self._balanced(np.random.default_rng(0), 2)
        design = SurveyDesign(weights="w", strata="s", psu="psu")
        kw = dict(treatment_type="discrete", n_bootstrap=1999, seed=1)
        _, boot, raw = self._added(monkeypatch, unit, y, np.array([1, 2]), design, **kw)
        exact = self._dose_ses(self._fit(unit, y, (1, 2), design, treatment_type="discrete"))
        np.testing.assert_allclose(boot, exact, rtol=0.1)
        assert np.all(boot[1:] > 1.02 * raw[1:])  # little is missing for overall ACRT

    @pytest.mark.parametrize("mse", [False, True])
    @pytest.mark.parametrize("combined", [False, True])
    @pytest.mark.parametrize("exact", [False, True])
    def test_the_scale_of_replicate_weights_does_not_matter(self, exact, combined, mse):
        """All replicate weights times ``c``: every standard error stays (Note #21), and an
        exactly fitted unit without a pool stays withheld."""
        from diff_diff import SurveyDesign

        rng = np.random.default_rng(0)
        if exact:
            dose = np.r_[np.tile([1.0, 2.0], 4)[:7], 3.0, np.zeros(4)]
        else:
            dose = np.r_[np.exp(0.5 * rng.normal(size=30)), np.zeros(30)]
        n = len(dose)
        y = np.c_[np.zeros(n), rng.normal(size=n) + 2 * dose]
        w = rng.uniform(0.5, 2.0, n)
        unit = pd.DataFrame(dict(unit=np.arange(n), w=w, dose=dose))
        unit["first_treat"] = np.where(dose > 0, 2, 0)

        def fit(c, scale=None):
            own = w if combined else 1.0
            reps = {
                f"r{j}": c * own * np.where(np.arange(n) == j, 0, n / (n - 1)) for j in range(n)
            }
            design = SurveyDesign(
                weights="w",
                replicate_weights=list(reps),
                replicate_method="JK1",
                replicate_scale=scale,
                combined_weights=combined,
                mse=mse,
            )
            data = pd.concat([unit.assign(period=t + 1, outcome=y[:, t], **reps) for t in (0, 1)])
            kind = dict(treatment_type="discrete") if exact else dict(dvals=[dose.max()])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = ContinuousDiD(num_knots=0, **kind).fit(
                    data, "outcome", "unit", "period", "first_treat", "dose", survey_design=design
                )
            told = any("divided by that factor" in str(m.message) for m in caught)
            return res, told

        def ses(res):
            return np.concatenate(
                [
                    np.atleast_1d(np.asarray(v, dtype=float))
                    for v in (
                        res.se,
                        res.overall_acrt_se,
                        res.dose_response_att.se,
                        res.dose_response_acrt.se,
                        TestJackknifeVariance._event_study(res)["se"],
                    )
                ]
            )

        base, told = fit(1.0)
        assert not told and np.isfinite(base.se)
        assert np.isnan(self._dose_ses(base)).all() == exact
        for c in (2.0**-60, 1e-3, 1.05, 2.0, 2.0**40, 1e-120, 1e120):
            other, told = fit(c)
            assert not told
            np.testing.assert_allclose(ses(other), ses(base), rtol=1e-8)
            assert other.survey_metadata.df_survey == base.survey_metadata.df_survey
        # A ``replicate_scale`` set by the user may be a correction for ``c``: say so.
        assert [fit(c, scale=(n - 1) / n)[1] for c in (1.0, 1.05, 2.0)] == [False, False, True]

    @pytest.mark.parametrize("position", ["first", "last"])
    def test_a_replicate_that_does_not_count_changes_nothing(self, position):
        """A column of scale 0, however large and wherever it stands."""
        from diff_diff.continuous_did import _DesignRoot

        class Design:
            uses_replicate_variance, combined_weights, mse = True, True, False
            replicate_method, replicate_strata, fay_rho = "JK1", None, 0.0

        n = 6
        reps, scales = np.where(np.eye(n) > 0, 0.0, n / (n - 1)), np.ones(n)
        extra = np.full((n, 1), 2.0**60)
        extra[0] = 1.0
        order = (lambda a, b: (b, a)) if position == "first" else (lambda a, b: (a, b))
        design = Design()
        design.weights, design.n_replicates = np.ones(n), n + 1
        design.replicate_weights = np.hstack(order(reps, extra))
        design.replicate_scale = (n - 1) / n
        design.replicate_rscales = np.concatenate(order(scales, np.zeros(1)))
        root = _DesignRoot(design).rows(np.arange(n), np.eye(n))
        want = (reps - reps.mean(axis=1)).T
        np.testing.assert_allclose(root.T @ root, want.T @ want * (n - 1) / n, atol=1e-12)

    def test_equivalent_designs_agree(self):
        """JK1 weights without PSU ids and ``psu=``; one unit per PSU and none."""
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2, 3), (1, 2, 3))
        unit["w"] = 1.0
        columns, args = self._replicates(unit, "JK1")
        args["mse"] = True  # ``psu=`` measures each change from the full sample
        unit = unit.assign(own=np.arange(len(unit)), **columns)
        fit = lambda d: self._dose_ses(  # noqa: E731
            self._fit(unit, y, periods, SurveyDesign(**d), dvals=self.AT)
        )
        np.testing.assert_allclose(fit(args), fit(dict(psu="psu")), rtol=1e-9)
        for d in (dict(strata="s"), dict(strata="s", fpc="n_s"), dict(strata="one", fpc="n_one")):
            np.testing.assert_allclose(fit(d), fit({**d, "psu": "own"}), rtol=1e-9)

    @pytest.mark.parametrize("weight_type", ["pweight", "aweight"])
    def test_labels_order_and_scale_do_not_matter(self, weight_type):
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2, 3), (1, 2, 3))
        design = SurveyDesign(weights="w", psu="psu", weight_type=weight_type)
        want = self._dose_ses(self._fit(unit, y, periods, design, dvals=self.AT))
        rng = np.random.default_rng(3)
        order = rng.permutation(len(unit))
        moved = unit.iloc[order].reset_index(drop=True)
        moved["psu"] = rng.permutation(unit["psu"].max() + 1)[moved["psu"]] * 7
        moved["w"] *= 1e3
        for factor in (1.0, 1e-120, 1e120):
            got = self._fit(moved, factor * y[order], periods, design, dvals=self.AT)
            np.testing.assert_allclose(self._dose_ses(got), factor * want, rtol=1e-8)

    def test_blocks_do_not_change_the_result(self, monkeypatch):
        import diff_diff.continuous_did as module
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2,))
        args = (unit, y, periods, SurveyDesign(psu="psu", strata="s"))
        want = self._dose_ses(self._fit(*args, dvals=self.AT))
        monkeypatch.setattr(module, "_DESIGN_BLOCK", 1)
        got = self._dose_ses(self._fit(*args, dvals=self.AT))
        np.testing.assert_allclose(got, want, rtol=1e-12)

    @pytest.mark.parametrize("name", ["psu", "strata_fpc", "adjust", "fpc"])
    def test_bootstrap_agrees(self, name):
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2, 3), (1, 2, 3))
        args = (unit, y, periods, SurveyDesign(**self.TAYLOR[name]))
        want = self._dose_ses(self._fit(*args, dvals=self.AT))
        got = self._dose_ses(self._fit(*args, dvals=self.AT, n_bootstrap=4999, seed=2))
        np.testing.assert_allclose(got, want, rtol=0.08)

    def test_sampling_units_from_ratios_up_to_rounding(self):
        from diff_diff.continuous_did import _DesignRoot
        from diff_diff.survey import SurveyDesign

        ulp = np.spacing(1.0)
        base = np.array([0.0, 40 * ulp, 80 * ulp, 0.25, 0.0])  # a chain of small gaps, and one far
        ratio = np.column_stack([1.0 + base, np.ones(5), 1.0 - base])
        for seed in range(6):
            order = np.random.default_rng(seed).permutation(5)
            unit = pd.DataFrame({"w": 1.0, **{f"r{j}": ratio[order, j] for j in range(3)}})
            design = SurveyDesign(
                weights="w",
                replicate_weights=["r0", "r1", "r2"],
                replicate_method="JK1",
                combined_weights=False,
            ).resolve(unit)
            codes = _DesignRoot(design, np.ones(3, dtype=bool)).sampling_units()
            far = codes[np.flatnonzero(order == 3)[0]]
            assert np.sum(codes == far) == 1 and len(np.unique(codes)) == 2

    # -- the pool, and units fitted exactly ---------------------------------------

    @staticmethod
    def _psu_doses(n_psu, m, seed=0, doses=None):
        """``n_psu`` treated PSUs of ``m`` units with one dose each, as many controls."""
        rng = np.random.default_rng(seed)
        doses = np.exp(0.5 * rng.normal(size=n_psu)) if doses is None else np.asarray(doses)
        psu = np.repeat(np.arange(2 * n_psu), m)
        dose = np.r_[np.repeat(doses, m), np.zeros(n_psu * m)]
        unit = pd.DataFrame(
            dict(first_treat=np.where(dose > 0, 2, 0), dose=dose, psu=psu, s=psu % 2, w=1.0)
        )
        y = np.zeros((len(unit), 2))
        y[:, 1] = rng.normal(size=2 * n_psu)[psu] + rng.normal(size=len(unit)) + 2 * dose
        return unit, y

    @pytest.mark.parametrize("n_psu, with_controls", [(6, True), (13, True), (14, False)])
    def test_few_psus_are_pooled_with_the_controls(self, n_psu, with_controls):
        """The cubic leaves ``n_psu - 4`` df between PSUs; ten are needed."""
        from diff_diff import SurveyDesign

        unit, y = self._psu_doses(n_psu, 5)
        at = [unit["dose"].max()]
        fit = lambda y: self._dose_ses(  # noqa: E731
            self._fit(unit, y, (1, 2), SurveyDesign(psu="psu"), dvals=at)
        )
        louder = y.copy()
        louder[unit["dose"] == 0, 1] *= 3.0
        # ACRT(d) has no part from the control mean.
        assert (fit(louder)[-1] > 1.05 * fit(y)[-1]) == with_controls

    @pytest.mark.parametrize(
        "design, units, n_boot",
        [("psu", u, b) for u in (1, 5) for b in (0, 199)]
        + [("JK1", 1, 0), ("JK1", 5, 0), ("strata", 1, 0), ("strata", 1, 199)],
    )
    def test_an_exact_unit_without_enough_df(self, design, units, n_boot):
        """8 treated and 3 control PSUs: too few unit df, or enough of those but too few
        between PSUs. A dose held by one unit then has no error variance."""
        from diff_diff import SurveyDesign

        n_t = 8 * units
        dose = np.r_[np.tile([1.0, 2.0], n_t)[: n_t - 1], 3.0, np.zeros(3 * units)]
        psu = np.arange(len(dose)) // units
        unit = pd.DataFrame(
            dict(first_treat=np.where(dose > 0, 2, 0), dose=dose, psu=psu, s=psu % 2, w=1.0)
        )
        y = np.random.default_rng(0).normal(size=(len(unit), 2))
        n_all = psu.max() + 1
        reps = {f"r{j}": np.where(psu == j, 0.0, n_all / (n_all - 1)) for j in range(n_all)}
        unit = unit.assign(**reps)
        survey = {
            "psu": SurveyDesign(psu="psu"),
            "strata": SurveyDesign(strata="s"),
            "JK1": SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1"),
        }[design]
        data = pd.concat(
            [unit.assign(unit=np.arange(len(unit)), period=t + 1, outcome=y[:, t]) for t in (0, 1)]
        )
        est = ContinuousDiD(treatment_type="discrete", n_bootstrap=n_boot, seed=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(
                data, "outcome", "unit", "period", "first_treat", "dose", survey_design=survey
            )
        text = " ".join(str(c.message) for c in caught)
        assert "residual degrees of freedom" in text and "ATT(d)" in text
        assert np.isfinite(res.dose_response_att.effects).all()
        assert np.isfinite(res.overall_acrt)
        assert np.isnan(self._dose_ses(res)).all()
        for curve in (res.dose_response_att, res.dose_response_acrt):
            table = curve.to_dataframe()
            assert np.isnan(table[["se", "conf_int_lower", "conf_int_upper", "p_value"]]).all(None)
        assert np.isnan([res.overall_acrt_p_value, *res.overall_acrt_conf_int]).all()
        assert np.isfinite([res.se, res.p_value, *res.conf_int]).all()

        # Without that unit's dose nothing is withheld.
        data.loc[data["dose"] == 3.0, "dose"] = 2.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = est.fit(
                data, "outcome", "unit", "period", "first_treat", "dose", survey_design=survey
            )
        ses = self._dose_ses(res)
        assert np.isfinite(ses).all() and (ses > 0).all()

    def test_two_units_that_share_a_psu_among_five_doses(self):
        """No shock variance can be told apart: it is left out, without an error."""
        from diff_diff import SurveyDesign

        dose = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.0])
        unit = pd.DataFrame(
            dict(first_treat=np.where(dose > 0, 2, 0), dose=dose, psu=[0, 0, 1, 2, 3, 4, 5])
        )
        y = np.random.default_rng(0).normal(size=(7, 2))
        res = self._fit(unit, y, (1, 2), SurveyDesign(psu="psu"), dvals=[2.5], num_knots=0)
        assert np.isfinite(res.dose_response_att.effects).all()

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize(
        "case, moves",
        [("census", False), ("certainty", False), ("remove", False), ("adjust", True)],
    )
    def test_strata_without_variance_add_nothing(self, case, moves, n_boot):
        """The unit alone at dose 3 lies in a fully sampled stratum, or alone in one.
        Only ``lonely_psu="adjust"`` gives its error a variance; 8 other units
        and 6 controls are too few to estimate that, so inference is withheld."""
        from diff_diff import SurveyDesign

        dose = np.r_[3.0, np.tile([1.0, 2.0], 4), np.zeros(6)]
        s = np.r_[0, np.full(14, 1)]
        if case == "census":
            s[1:3] = 0
        size = np.where(s == 0, 3.0, 28.0)
        unit = pd.DataFrame(dict(first_treat=np.where(dose > 0, 2, 0), dose=dose, s=s, N=size))
        y = np.random.default_rng(0).normal(size=(15, 2))
        kw = {} if case == "census" else {"lonely_psu": case}
        design = SurveyDesign(strata="s", fpc="N", **kw)
        res = self._fit(
            unit, y, (1, 2), design, treatment_type="discrete", n_bootstrap=n_boot, seed=1
        )
        assert np.isnan(self._dose_ses(res)).all() == moves
        assert np.isfinite(self._dose_ses(res)).all() != moves

    @pytest.mark.slow
    @pytest.mark.parametrize("case", ["psu", "psu_dose", "strata", "JK1"])
    def test_coverage_at_the_largest_dose(self, case):
        """About 0.6 with the raw residuals, whose SE is about half the SD."""
        from diff_diff import SurveyDesign

        est, ses, hits = [], [], []
        for seed in range(400):
            rng = np.random.default_rng([seed, 7])
            n_psu, m = 40, 5
            psu = np.repeat(np.arange(n_psu), m)
            treated = psu < 20
            z = rng.normal(size=n_psu)[psu] if case == "psu_dose" else rng.normal(size=len(psu))
            dose = np.where(treated, np.exp(0.5 + 0.5 * z), 0.0)
            s = np.arange(len(psu)) % 5
            shock = 0.0 if case == "strata" else np.sqrt(0.6) * rng.normal(size=n_psu)[psu]
            trend = np.linspace(-1, 1, 5)[s] if case == "strata" else 0.0
            reps = {f"r{j}": np.where(psu == j, 0.0, n_psu / (n_psu - 1)) for j in range(n_psu)}
            unit = pd.DataFrame(
                dict(first_treat=np.where(treated, 2, 0), dose=dose, psu=psu, s=s, w=1.0)
            )
            design = {
                "strata": SurveyDesign(strata="s"),
                "JK1": SurveyDesign(
                    weights="w", replicate_weights=list(reps), replicate_method="JK1"
                ),
            }.get(case, SurveyDesign(psu="psu"))
            y = np.zeros((len(psu), 2))
            y[:, 1] = shock + trend + np.sqrt(1.4) * rng.normal(size=len(psu))
            if case == "JK1":
                unit = unit.assign(**reps)
            curve = self._fit(unit, y, (1, 2), design, dvals=[dose.max()]).dose_response_att
            est.append(curve.effects[0])
            ses.append(curve.se[0])
            hits.append(curve.conf_int_lower[0] <= 0 <= curve.conf_int_upper[0])
        assert np.mean(hits) >= 0.89
        assert 0.85 < np.mean(ses) / np.std(est) < 1.15


class TestJackknifeVariance:
    """Overall ATT, event study and the control side of the dose targets under strata,
    fpc, PSUs and replicate weights (REGISTRY ContinuousDiD Note #21, issue #1015)."""

    _frame = staticmethod(TestDesignMissingVariance._frame)
    _fit = staticmethod(TestDesignMissingVariance._fit)
    _dose_ses = staticmethod(TestDesignMissingVariance._dose_ses)
    _sampled = staticmethod(TestDesignMissingVariance._sampled)

    # -- independent versions ----------------------------------------------------

    @staticmethod
    def _replicates(unit, kind):
        cols, args = TestDesignMissingVariance._replicates(unit, kind)
        return unit.assign(**cols), args

    @staticmethod
    def _samples(unit, design):
        """The changed weights (one row per sample), the factor of each squared change
        and whether the changes are centred at their mean."""
        n, get = len(unit), lambda c: unit[c].to_numpy(dtype=float)
        w = get(design.weights) if design.weights else np.ones(n)
        if design.replicate_weights:
            W = unit[design.replicate_weights].to_numpy().T
            R = len(W)
            if not design.combined_weights:
                W = W * w
            if design.replicate_method == "JKn":
                size = pd.Series(design.replicate_strata)
                n_h = size.map(size.value_counts()).to_numpy()
                factor = (n_h - 1) / n_h
            else:
                factor = {
                    "JK1": (R - 1) / R,
                    "BRR": 1 / R,
                    "SDR": 4 / R,
                    "Fay": 1 / (R * (1 - design.fay_rho) ** 2),
                }[design.replicate_method] * np.ones(R)
            if design.replicate_method in ("JK1", "JKn"):
                if design.replicate_rscales is not None:
                    factor = np.asarray(design.replicate_rscales, dtype=float)
                if design.replicate_scale is not None:
                    factor = factor * design.replicate_scale
            keep = (factor > 0) & (W.sum(axis=1) > 0)
            return W[keep], factor[keep], not design.mse
        strata = unit[design.strata].to_numpy() if design.strata else np.zeros(n, dtype=int)
        psu = unit[design.psu].to_numpy() if design.psu else np.arange(n)
        every = np.unique(psu)
        of = np.array([strata[psu == p][0] for p in every])
        rows, factor = [], []
        for p, h in zip(every, of):
            n_h = int(np.sum(of == h))
            if n_h == 1:
                if design.lonely_psu == "adjust" and design.strata:
                    rows.append(np.where(psu == p, 1 / len(every), 1 + 1 / len(every)) * w)
                    factor.append(1.0)
                continue
            f = n_h / get(design.fpc)[strata == h][0] if design.fpc else 0.0
            up = np.where(strata == h, n_h / (n_h - 1), 1.0)
            rows.append(np.where(psu == p, 0.0, up) * w)
            factor.append((1 - f) * (n_h - 1) / n_h)
        return np.array(rows), np.array(factor), False

    @staticmethod
    def _means(w, unit, y, periods, control="never_treated"):
        """Overall ATT and the bins e >= 0, as weighted means."""
        first = unit["first_treat"].to_numpy()
        cohorts = [g for g in np.unique(first) if g > 0]
        cell = {}
        for g in cohorts:
            for t in periods[periods >= g]:
                change = y[:, periods == t][:, 0] - y[:, np.flatnonzero(periods < g)[-1]]
                off = first == 0
                if control == "not_yet_treated":
                    off = off | (first > t)
                cell[g, t] = np.average(change, weights=w * (first == g)) - np.average(
                    change, weights=w * off
                )
        mass = {g: w[first == g].sum() for g in cohorts}

        def mean(values):
            return sum(mass[g] * v for g, v in values) / sum(mass[g] for g, _ in values)

        out = [mean([(g, np.mean([v for (a, _), v in cell.items() if a == g])) for g in cohorts])]
        for e in sorted({t - g for g, t in cell}):
            out.append(mean([(g, v) for (g, t), v in cell.items() if t - g == e]))
        return np.array(out)

    @staticmethod
    def _spread(changes, factor, centred):
        changes = changes - changes.mean(axis=0) if centred else changes
        return np.sqrt(factor @ changes**2)

    def _expected(self, unit, y, periods, design, **kw):
        unit, y = self._sampled(unit, y, design)
        W, factor, centred = self._samples(unit, design)
        w = unit[design.weights].to_numpy() if design.weights else np.ones(len(unit))
        full = self._means(w, unit, y, periods, **kw)
        each = np.array([self._means(v, unit, y, periods, **kw) for v in W])
        return self._spread(each - full, factor, centred)

    @staticmethod
    def _event_study(res):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = res.aggregate("event_study").to_dataframe()
        return es[~es["is_reference"]].set_index("event_time")

    def _got(self, res):
        es = self._event_study(res)
        return np.r_[res.se, es.loc[es.index >= 0, "se"]]

    TAYLOR = {
        **TestDesignMissingVariance.TAYLOR,
        "aweight": dict(weights="w", weight_type="aweight", psu="psu"),
        "fweight": dict(weights="f", weight_type="fweight", strata="s", psu="psu"),
        "unweighted": dict(psu="psu"),
    }

    # -- the variance --------------------------------------------------------------

    @pytest.mark.parametrize("control", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("name", sorted(TAYLOR))
    def test_taylor_designs(self, name, control):
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2, 3), (1, 2, 3, 4), doses=np.tile([1.0, 2.0], 15))
        design = SurveyDesign(**self.TAYLOR[name])
        res = self._fit(unit, y, periods, design, treatment_type="discrete", control_group=control)
        want = self._expected(unit, y, periods, design, control=control)
        np.testing.assert_allclose(self._got(res), want, rtol=1e-9)

    @pytest.mark.parametrize("combined", [True, False])
    @pytest.mark.parametrize("mse", [True, False])
    @pytest.mark.parametrize("kind", ["JK1", "JKn", "BRR", "Fay", "SDR"])
    def test_replicate_designs(self, kind, mse, combined):
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2, 3), (1, 2, 3, 4), doses=np.tile([1.0, 2.0], 15))
        unit, args = self._replicates(unit, kind)
        if not combined:
            for col in args["replicate_weights"]:
                unit[col] = unit[col] / unit["w"]
        design = SurveyDesign(**args, mse=mse, combined_weights=combined)
        res = self._fit(unit, y, periods, design, treatment_type="discrete")
        np.testing.assert_allclose(
            self._got(res), self._expected(unit, y, periods, design), rtol=1e-9
        )

    @pytest.mark.parametrize("mse", [True, False])
    def test_custom_replicate_scales(self, mse):
        """Unequal scales, one of them 0 for a replicate without any treated unit."""
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2,), (1, 2, 3), doses=np.tile([1.0, 2.0], 15))
        unit, args = self._replicates(unit, "JK1")
        R = len(args["replicate_weights"])
        unit["r3"] = np.where(unit["dose"] > 0, 0.0, unit["w"])
        scales = np.linspace(0.5, 1.5, R)
        scales[3] = 0.0
        design = SurveyDesign(**args, mse=mse, replicate_scale=0.9, replicate_rscales=scales)
        res = self._fit(unit, y, periods, design, treatment_type="discrete")
        np.testing.assert_allclose(
            self._got(res), self._expected(unit, y, periods, design), rtol=1e-9
        )
        assert res.survey_metadata.df_survey == R - 1  # as before: scale 0 costs no df

    @pytest.mark.parametrize(
        "kw",
        [
            dict(),
            dict(base_period="universal"),
            dict(control_group="not_yet_treated"),
            dict(anticipation=1),
            dict(control_group="lowest_dose"),
        ],
        ids=lambda kw: "-".join(map(str, kw.values())) or "default",
    )
    @pytest.mark.parametrize("name", ["strata", "psu_fpc", "adjust", "JKn"])
    def test_against_refits(self, name, kw):
        """Every sample refitted through the public API: estimates and standard errors,
        pre-treatment bins included."""
        from diff_diff import SurveyDesign

        lowest = kw.get("control_group") == "lowest_dose"
        cohorts = (4,) if lowest else (3, 4)
        unit, y, periods = self._frame(
            cohorts, (1, 2, 3, 4, 5), doses=np.tile([1.0, 2.0], 15), n_control=0 if lowest else 30
        )
        if name == "JKn":
            unit, args = self._replicates(unit, "JKn")
        else:
            args = {**self.TAYLOR[name], "weights": "w"}
        design = SurveyDesign(**args)
        kw = dict(treatment_type="discrete", **kw)

        def estimates(res):
            es = self._event_study(res)
            return np.r_[res.att, es["att"]], np.r_[res.se, es["se"]]

        full, se = estimates(self._fit(unit, y, periods, design, **kw))
        W, factor, centred = self._samples(unit, design)
        each = [
            estimates(self._fit(unit.assign(v=v), y, periods, SurveyDesign(weights="v"), **kw))[0]
            for v in W
        ]
        np.testing.assert_allclose(
            se, self._spread(np.array(each) - full, factor, centred), rtol=1e-8
        )

    def _dose_expected(self, unit, y, periods, design, at, *, discrete, control="never_treated"):
        """Overall ACRT, ATT(d) and ACRT(d) at the doses ``at``: the coefficients move
        linearly, the control mean, the doses' mix and the cohorts' shares exactly."""
        unit, y = self._sampled(unit, y, design)
        W, factor, centred = self._samples(unit, design)
        w = unit[design.weights].to_numpy() if design.weights else np.ones(len(unit))
        if design.replicate_weights:
            W = W * (w.sum() / W.sum(axis=1).mean())
        first, dose = unit["first_treat"].to_numpy(), unit["dose"].to_numpy()
        at = np.asarray(at, dtype=float)
        low = dose[dose > 0].min() if control == "lowest_dose" else 0.0
        on = (first > 0) & (dose > low)
        if discrete:
            step = np.eye(len(at)) - np.eye(len(at), k=-1)
            slopes = step / np.diff(np.r_[low, at])[:, None]

            def of(d):
                return (d[:, None] == at).astype(float)

            def d_of(d):
                return of(d) @ slopes

        else:

            def of(d):
                return d[:, None] ** np.arange(3)

            def d_of(d):
                return np.c_[np.zeros(len(d)), np.ones(len(d)), 2 * d]

        change, value, mix, mass = {}, {}, {}, {}
        for g in np.unique(first[on]):
            own = on & (first == g)
            X, dX = of(dose[own]), d_of(dose[own])
            rows = np.vstack([np.average(dX, axis=0, weights=w[own]), of(at), d_of(at)])
            solve = np.linalg.solve(X.T @ (w[own, None] * X), X.T)
            load = rows @ solve @ w[own]
            load[np.abs(load) < 1e-9] = 0.0
            moves, betas = [], []
            post = [t for t in periods if t >= g]
            for t in post:
                dy = y[:, periods == t][:, 0] - y[:, np.flatnonzero(periods < g)[-1]]
                off = first == 0
                if control == "not_yet_treated":
                    off = off | (first > t)
                if control == "lowest_dose":
                    off = dose == low
                mu = np.average(dy[off], weights=w[off])
                beta = solve @ (w[own] * (dy[own] - mu))
                resid = dy[own] - mu - X @ beta
                move = (W[:, own] * resid) @ solve.T @ rows.T
                with np.errstate(invalid="ignore", divide="ignore"):
                    exact = W[:, off] @ dy[off] / W[:, off].sum(axis=1) - mu
                move[:, load != 0] -= np.outer(exact, load[load != 0])
                moves.append(move)
                betas.append(beta)
            beta = np.mean(betas, axis=0)
            change[g], value[g] = np.mean(moves, axis=0), rows @ beta
            left = W[:, own].sum(axis=1)
            away = W[:, own] @ (dX @ beta - value[g][0])
            mix[g] = np.divide(away, left, out=np.zeros(len(W)), where=left > 0)
            mass[g] = W[:, own].sum(axis=1), w[own].sum()
        full = sum(m for _, m in mass.values())
        left = sum(v for v, _ in mass.values())
        mean = sum(mass[g][1] / full * value[g] for g in mass)
        out = 0.0
        for g, (now, was) in mass.items():
            out = out + was / full * change[g] + np.outer(now / left, value[g] - mean)
            out[:, 0] += now / left * mix[g]
        return self._spread(out, factor, centred)

    DOSE_FITS = {
        "discrete": ((2, 3), "never_treated", True),
        "spline": ((2, 3), "never_treated", False),
        "discrete-nyt": ((2, 3), "not_yet_treated", True),
        "spline-nyt": ((2, 3), "not_yet_treated", False),
        "discrete-one": ((2,), "never_treated", True),
        "spline-one": ((2,), "never_treated", False),
        "discrete-lowest": ((2,), "lowest_dose", True),
        "spline-lowest": ((2,), "lowest_dose", False),
    }

    def _check_dose_targets(self, monkeypatch, fit, design_of):
        _without_design_term(monkeypatch)
        cohorts, control, discrete = self.DOSE_FITS[fit]
        levels = np.array([1.0, 2.0, 4.0, 5.0])
        if discrete:
            doses = np.tile(levels, 10)
        else:
            doses = np.r_[np.full(6, 0.5), np.random.default_rng(5).uniform(1, 3, 34)]
        lowest = control == "lowest_dose"
        unit, y, periods = self._frame(cohorts, (1, 2, 3, 4), doses=doses, size=40)
        if lowest:
            unit.loc[unit["first_treat"] == 0, ["first_treat", "dose"]] = 2, doses.min()
        unit, design = design_of(unit)
        at = levels[int(lowest) :] if discrete else np.array([1.5, 2.0])
        kw = dict(treatment_type="discrete") if discrete else dict(degree=2, dvals=at)
        res = self._fit(unit, y, periods, design, control_group=control, **kw)
        want = self._dose_expected(unit, y, periods, design, at, discrete=discrete, control=control)
        np.testing.assert_allclose(self._dose_ses(res), want, rtol=1e-8)

    @pytest.mark.parametrize("fit", sorted(DOSE_FITS))
    @pytest.mark.parametrize("name", sorted(TAYLOR))
    def test_dose_targets_by_taylor_designs(self, monkeypatch, name, fit):
        """PSUs hold treated and control units. Note #20's part is off."""
        from diff_diff import SurveyDesign

        design = SurveyDesign(**self.TAYLOR[name])
        self._check_dose_targets(monkeypatch, fit, lambda unit: (unit, design))

    @pytest.mark.parametrize("fit", ["discrete", "spline", "spline-one", "discrete-lowest"])
    @pytest.mark.parametrize("combined", [True, False])
    @pytest.mark.parametrize("mse", [True, False])
    @pytest.mark.parametrize("kind", ["JK1", "JKn", "BRR", "Fay", "SDR"])
    def test_dose_targets_by_replicates(self, monkeypatch, kind, mse, combined, fit):
        from diff_diff import SurveyDesign

        def design_of(unit):
            unit, args = self._replicates(unit, kind)
            for col in args["replicate_weights"]:
                # A common scale is divided out.
                unit[col] = 0.5 * (unit[col] if combined else unit[col] / unit["w"])
            return unit, SurveyDesign(**args, mse=mse, combined_weights=combined)

        self._check_dose_targets(monkeypatch, fit, design_of)

    @pytest.mark.parametrize("cohorts", [(2,), (2, 3)])
    @pytest.mark.parametrize("name", ["psu", "strata_psu", "JKn"])
    def test_dose_targets_against_refits(self, name, cohorts):
        """Without noise the coefficients do not move, and the jackknife is the one of
        full refits; the effects differ by cohort and the slopes by dose."""
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame(cohorts, (1, 2, 3), doses=np.tile([1.0, 2.0, 4.0], 10))
        first, dose = unit["first_treat"].to_numpy(), unit["dose"].to_numpy()
        effect = dose**2 * np.where(first == 3, 2.0, 1.0)
        y = periods + effect[:, None] * ((first > 0)[:, None] & (periods >= first[:, None]))
        if name == "JKn":
            unit, args = self._replicates(unit, name)
        else:
            args = dict(weights="w", psu="psu", **({"strata": "s"} if "strata" in name else {}))
        design = SurveyDesign(**args, **({"mse": True} if name == "JKn" else {}))
        kw = dict(treatment_type="discrete")

        def estimates(res):
            curves = res.dose_response_att.effects, res.dose_response_acrt.effects
            return np.r_[res.overall_acrt, curves[0], curves[1]]

        res = self._fit(unit, y, periods, design, **kw)
        W, factor, centred = self._samples(unit, design)
        each = [
            estimates(self._fit(unit.assign(v=v), y, periods, SurveyDesign(weights="v"), **kw))
            for v in W
        ]
        want = self._spread(np.array(each) - estimates(res), factor, centred)
        assert want[0] > 0.01 and (len(cohorts) == 1 or want[1:].min() > 0.01)
        got = self._dose_ses(res)  # NaN where the noiseless estimate does not vary at all
        np.testing.assert_allclose(np.where(want < 1e-9, 0, got), want, rtol=1e-7, atol=1e-9)

    def test_dose_targets_that_keep_the_linear_standard_error(self, monkeypatch):
        """Bit for bit: no average over doses or cohorts, and no control mean."""
        import diff_diff.continuous_did as module
        from diff_diff import SurveyDesign

        def both(cohorts, design, **kw):
            args = (*self._frame(cohorts, (1, 2, 3)), design)
            exact = self._fit(*args, dvals=[1.0, 1.2], **kw)
            with monkeypatch.context() as m:
                m.setattr(module, "_jackknife_means", lambda *args: None)
                linear = self._fit(*args, dvals=[1.0, 1.2], **kw)
            assert exact.overall_acrt == linear.overall_acrt
            assert exact.survey_metadata.df_survey == linear.survey_metadata.df_survey
            return exact, linear

        psu = SurveyDesign(weights="w", strata="s", psu="psu")
        exact, linear = both((2,), psu)
        np.testing.assert_array_equal(exact.dose_response_acrt.se, linear.dose_response_acrt.se)
        assert exact.overall_acrt_se != linear.overall_acrt_se
        exact, linear = both((2,), psu, degree=1)
        assert exact.overall_acrt_se == linear.overall_acrt_se
        exact, linear = both((2, 3), psu, degree=1)  # the shares
        assert exact.overall_acrt_se != linear.overall_acrt_se
        assert (exact.dose_response_acrt.se != linear.dose_response_acrt.se).all()
        exact, linear = both((2, 3), SurveyDesign(weights="w"))
        np.testing.assert_array_equal(self._dose_ses(exact), self._dose_ses(linear))

    @pytest.mark.parametrize("weight_type", ["pweight", "aweight"])
    @pytest.mark.parametrize("discrete", [True, False])
    def test_dose_targets_labels_order_and_scale(self, discrete, weight_type):
        from diff_diff import SurveyDesign

        levels = {"doses": np.tile([1.0, 2.0, 4.0], 10)} if discrete else {}
        kw = dict(treatment_type="discrete") if discrete else dict(degree=2, dvals=[1.0])
        unit, y, periods = self._frame((2, 3), (1, 2, 3), **levels)
        design = SurveyDesign(weights="w", strata="s", psu="psu", weight_type=weight_type)
        want = self._dose_ses(self._fit(unit, y, periods, design, **kw))
        rng = np.random.default_rng(3)
        order = rng.permutation(len(unit))
        moved = unit.iloc[order].reset_index(drop=True)
        moved["psu"] = rng.permutation(unit["psu"].max() + 1)[moved["psu"]] * 7
        moved["w"] *= 1e3
        for factor in (1.0, 1e-120, 1e120):
            got = self._dose_ses(self._fit(moved, factor * y[order], periods, design, **kw))
            np.testing.assert_allclose(got, factor * want, rtol=1e-8)

    @pytest.mark.parametrize("control", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("cohorts", [(2,), (2, 3, 4)])
    def test_equals_the_jackknife_of_callaway_santanna(self, cohorts, control):
        from diff_diff import CallawaySantAnna, SurveyDesign

        unit, y, periods = self._frame(cohorts, (1, 2, 3, 4, 5), doses=np.ones(30))
        kw = dict(treatment_type="discrete", control_group=control)
        got = self._event_study(self._fit(unit, y, periods, SurveyDesign(psu="psu"), **kw))
        n = len(unit)
        data = pd.concat(
            [
                unit.assign(unit=np.arange(n), period=t, outcome=y[:, j])
                for j, t in enumerate(periods)
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            other = CallawaySantAnna(
                vcov_type="jackknife", cluster="psu", control_group=control
            ).fit(data, "outcome", "unit", "period", "first_treat")
        want = self._event_study(other).loc[got.index]
        np.testing.assert_allclose(got["att"], want["att"], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(got["se"], want["se"], rtol=1e-8)

    @pytest.mark.parametrize("n_levels", [1, 2])
    def test_equivalent_designs(self, n_levels):
        """JK1 is ``psu=``, JKn is strata with PSUs, when the changes are not centred;
        without PSUs each unit is one."""
        from diff_diff import SurveyDesign

        doses = np.tile([1.0, 2.0][:n_levels], 30 // n_levels)
        unit, y, periods = self._frame((2, 3), (1, 2, 3), doses=doses)
        unit["own"] = np.arange(len(unit))

        def ses(data, args):
            res = self._fit(data, y, periods, SurveyDesign(**args), treatment_type="discrete")
            return np.r_[self._got(res), self._dose_ses(res)]

        for kind, args in (("JK1", {}), ("JKn", dict(strata="s"))):
            data, reps = self._replicates(unit, kind)
            np.testing.assert_allclose(
                ses(data, {**reps, "mse": True}),
                ses(unit, dict(weights="w", psu="psu", **args)),
                rtol=1e-9,
            )
        for args in (dict(strata="s"), dict(weights="w", strata="s", fpc="n_s")):
            np.testing.assert_allclose(
                ses(unit, args), ses(unit, {**args, "psu": "own"}), rtol=1e-9
            )

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("name", ["psu", "strata_fpc", "JK1"])
    def test_one_dose_level_is_the_overall_att(self, name, n_boot):
        """ATT(d) and, at dose 2, twice the ACRT, are the overall ATT."""
        from diff_diff import SurveyDesign

        if name == "JK1" and n_boot:
            pytest.skip("replicate weights have no bootstrap")
        unit, y, periods = self._frame((2, 3), (1, 2, 3), doses=np.full(30, 2.0))
        args = self.TAYLOR.get(name)
        if args is None:
            unit, args = self._replicates(unit, name)
        res = self._fit(
            unit,
            y,
            periods,
            SurveyDesign(**args),
            treatment_type="discrete",
            n_bootstrap=n_boot,
            seed=1,
        )
        se = res.se
        assert np.isfinite(se)
        np.testing.assert_allclose(self._dose_ses(res), [se / 2, se, se / 2], rtol=1e-10)

    @pytest.mark.parametrize("weight_type", ["pweight", "aweight"])
    def test_labels_order_and_scale_do_not_matter(self, weight_type):
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2, 3), (1, 2, 3))
        design = SurveyDesign(weights="w", strata="s", psu="psu", weight_type=weight_type)
        want = self._got(self._fit(unit, y, periods, design, dvals=[1.0]))
        rng = np.random.default_rng(3)
        order = rng.permutation(len(unit))
        moved = unit.iloc[order].reset_index(drop=True)
        moved["psu"] = rng.permutation(unit["psu"].max() + 1)[moved["psu"]] * 7
        moved["w"] *= 1e3
        for factor in (1.0, 1e-120, 1e120):
            got = self._fit(moved, factor * y[order], periods, design, dvals=[1.0])
            np.testing.assert_allclose(self._got(got), factor * want, rtol=1e-8)

    def test_blocks_do_not_change_the_result(self, monkeypatch):
        import diff_diff.continuous_did as module
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2, 3), (1, 2, 3, 4))
        args = (unit, y, periods, SurveyDesign(psu="psu"))
        want = self._got(self._fit(*args, dvals=[1.0]))
        monkeypatch.setattr(module, "_DESIGN_BLOCK", 1)
        np.testing.assert_allclose(self._got(self._fit(*args, dvals=[1.0])), want, rtol=1e-12)

    def test_units_outside_the_fit_stay_in_the_design(self):
        """Treated units with dose 0 leave the estimates, not the count of PSUs."""
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2,), (1, 2, 3), doses=np.tile([1.0, 2.0], 15))
        zero = np.flatnonzero(unit["psu"].isin([1, 6]) & (unit["dose"] > 0))
        assert len(zero) > 1
        unit.loc[zero, "dose"] = 0.0
        design = SurveyDesign(weights="w", strata="s", psu="psu")
        got = self._got(self._fit(unit, y, periods, design, treatment_type="discrete"))
        out = unit.assign(w=np.where(unit.index.isin(zero), 0.0, unit["w"]))
        np.testing.assert_allclose(got, self._expected(out, y, periods, design), rtol=1e-9)

    # -- withheld --------------------------------------------------------------------

    @staticmethod
    def _sides(treated, control, doses=(1.0, 2.0), lonely=None, seed=0):
        """Two periods, PSUs of the given sizes on each side."""
        rng = np.random.default_rng(seed)
        size = np.r_[treated, control]
        psu = np.repeat(np.arange(len(size)), size)
        on = psu < len(treated)
        n = len(psu)
        unit = pd.DataFrame(dict(psu=psu, w=1.0, first_treat=np.where(on, 2, 0)))
        unit["dose"] = np.where(on, np.resize(doses, n), 0.0)
        unit["s"] = np.where(psu == lonely, 9, 0)
        unit["census"] = np.where(on, 1, 0)
        n_h = unit.groupby("census")["psu"].transform("nunique")
        unit["N"] = np.where(on, n_h, 10.0 * n_h)
        y = np.c_[np.zeros(n), rng.normal(size=len(size))[psu] + rng.normal(size=n) + 2 * on]
        return unit, y, np.array([1, 2])

    def _assert_means(self, res, finite, bins=(0,)):
        es = self._event_study(res)
        rows = [
            dict(
                se=res.se,
                t_stat=res.t_stat,
                p_value=res.p_value,
                conf_int=res.conf_int,
            )
        ]
        for e in bins:
            r = es.loc[e]
            rows.append(
                dict(
                    se=r["se"],
                    t_stat=r["t_stat"],
                    p_value=r["p_value"],
                    conf_int=(r["conf_int_lower"], r["conf_int_upper"]),
                )
            )
        for row in rows:
            assert np.isfinite(row["se"]) == finite
            if not finite:
                assert np.isnan(row["se"])
                assert_nan_inference(row)
        assert np.isfinite(res.att)

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize(
        "design",
        [dict(psu="psu"), dict(strata="s"), dict(fpc="n_all"), dict(strata="s", psu="psu")],
        ids=["psu", "strata", "fpc", "strata_psu"],
    )
    def test_a_single_treated_unit(self, design, n_boot):
        """No mean's variance; the warning says so. The dose targets keep theirs."""
        from diff_diff import SurveyDesign

        unit, y, periods = self._sides([1], [2] * 20, doses=(2.0,))
        unit["n_all"] = 500.0
        kw = dict(treatment_type="discrete", n_bootstrap=n_boot, seed=1)
        res = self._fit(unit, y, periods, SurveyDesign(**design), **kw)
        self._assert_means(res, finite=False)
        assert np.isfinite(res.dose_response_att.se).all()
        data = pd.concat(
            [unit.assign(unit=np.arange(len(unit)), period=t, outcome=y[:, t - 1]) for t in (1, 2)]
        )
        with pytest.warns(UserWarning, match="a single treated unit"):
            ContinuousDiD(**kw).fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=SurveyDesign(**design),
            )

    def test_a_single_treated_unit_by_replicates(self):
        """Its own replicate has no treated unit; the dose targets keep the same
        standard errors as under ``psu=``, and only one warning names the cell."""
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2, 3), (1, 2, 3), doses=np.ones(30))
        own = np.flatnonzero(unit["first_treat"] == 3)
        unit["w"] = 1.0
        keep = np.setdiff1d(np.arange(len(unit)), own[1:])
        unit = unit.iloc[keep].reset_index(drop=True)
        unit["psu"] = np.unique(unit["psu"], return_inverse=True)[1]
        unit, args = self._replicates(unit, "JK1")
        kw = dict(treatment_type="discrete")
        want = self._fit(unit, y[keep], periods, SurveyDesign(psu="psu"), **kw)
        design = SurveyDesign(**args, mse=True)
        got = self._fit(unit, y[keep], periods, design, **kw)
        for res in (want, got):
            assert np.isnan(res.se)
        np.testing.assert_allclose(self._dose_ses(got), self._dose_ses(want), rtol=1e-8)
        assert np.isfinite(self._dose_ses(got)).all()
        data = pd.concat(
            [
                unit.assign(unit=np.arange(len(unit)), period=t, outcome=y[keep][:, j])
                for j, t in enumerate(periods)
            ]
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ContinuousDiD(**kw).fit(
                data, "outcome", "unit", "period", "first_treat", "dose", survey_design=design
            )
        text = [str(c.message) for c in caught]
        assert any("a single treated unit" in m for m in text)
        assert not any("leave out a whole side" in m for m in text)

    @pytest.mark.parametrize("side", ["treated", "control"])
    @pytest.mark.parametrize(
        "lonely,finite", [(None, False), ("remove", False), ("adjust", False), ("certainty", True)]
    )
    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_one_psu_holds_a_side(self, side, lonely, finite, n_boot):
        """Also when that PSU is alone in its stratum, unless it is a certainty PSU."""
        from diff_diff import SurveyDesign

        sizes = ([8], [2] * 8) if side == "treated" else ([2] * 8, [8])
        unit, y, periods = self._sides(*sizes, lonely=0 if side == "treated" else 8)
        design = dict(strata="s", lonely_psu=lonely) if lonely else {}
        kw = dict(treatment_type="discrete", n_bootstrap=n_boot, seed=1)
        res = self._fit(unit, y, periods, SurveyDesign(psu="psu", **design), **kw)
        self._assert_means(res, finite)
        assert np.isfinite(res.dose_response_att.se).all() == finite

    def test_the_only_treated_psu_of_a_census_stratum(self):
        """Its stratum is enumerated, so leaving it out is no sample of the design."""
        from diff_diff import SurveyDesign

        unit, y, periods = self._sides([8], [2] * 8)
        unit["census"] = np.where(unit["psu"].isin([0, 1, 2]), 1, 0)
        unit["N"] = np.where(unit["census"] == 1, 3.0, 100.0)
        design = SurveyDesign(psu="psu", strata="census", fpc="N")
        res = self._fit(unit, y, periods, design, treatment_type="discrete")
        self._assert_means(res, finite=True)
        W, factor, _ = self._samples(unit, design)
        W, factor = W[factor > 0], factor[factor > 0]
        full = self._means(np.ones(len(unit)), unit, y, periods)
        each = np.array([self._means(v, unit, y, periods) for v in W])
        np.testing.assert_allclose(self._got(res), self._spread(each - full, factor, False))

    @pytest.mark.parametrize("side", ["treated", "control"])
    def test_all_but_a_rounding_share_in_one_psu(self, side):
        from diff_diff import SurveyDesign

        sizes = ([8, 2, 2], [2] * 8) if side == "treated" else ([2] * 8, [8, 2, 2])
        unit, y, periods = self._sides(*sizes)
        big = 0 if side == "treated" else 8
        own = (unit["dose"] > 0) == (side == "treated")
        for tiny, finite in ((1e-12, False), (1e-3, True)):
            unit["w"] = np.where(own & (unit["psu"] != big), tiny, 1.0)
            for args, data in (
                (dict(weights="w", psu="psu"), unit),
                self._replicates(unit, "JK1")[::-1],
            ):
                design = SurveyDesign(**{**args, **({} if "psu" in args else {"mse": True})})
                long = pd.concat(
                    data.assign(unit=np.arange(len(data)), period=t, outcome=y[:, k])
                    for k, t in enumerate(periods)
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res = ContinuousDiD(num_knots=0, treatment_type="discrete").fit(
                        long,
                        "outcome",
                        "unit",
                        "period",
                        "first_treat",
                        "dose",
                        survey_design=design,
                    )
                said = [str(w.message) for w in caught]
                words = (
                    "all but a negligible share" if "psu" in args else f"negligible {side} weight"
                )
                assert any(words in m for m in said) != finite
                self._assert_means(res, finite)
                if side == "control":
                    assert np.isfinite(res.dose_response_att.se).all() == finite

    def test_no_stratum_with_two_psus(self):
        """NaN and not 0."""
        from diff_diff import SurveyDesign

        unit, y, periods = self._sides([8], [8])
        unit["psu"] = np.arange(len(unit)) % 2
        for args in (
            dict(strata="psu", psu="psu"),
            dict(strata="psu", psu="psu", lonely_psu="remove"),
        ):
            res = self._fit(unit, y, periods, SurveyDesign(**args), treatment_type="discrete")
            self._assert_means(res, finite=False)

    def test_an_fpc_below_the_sample_is_refused(self):
        from diff_diff import SurveyDesign

        unit, y, periods = self._sides([2] * 8, [2] * 8)
        unit["few"] = 5.0
        with pytest.raises(ValueError, match="(?i)fpc"):
            self._fit(unit, y, periods, SurveyDesign(fpc="few"), treatment_type="discrete")

    @pytest.mark.parametrize("side", ["treated", "control"])
    @pytest.mark.parametrize("n_levels", [1, 2])
    def test_a_replicate_without_a_side(self, side, n_levels):
        """BRR with one side in two PSUs of different strata: a quarter of the
        replicates leave it out."""
        from diff_diff import SurveyDesign

        sizes = ([6, 6], [2] * 30) if side == "treated" else ([2] * 30, [6, 6])
        doses = np.array([1.0, 2.0])[:n_levels]
        unit, y, periods = self._sides(*sizes, doses=doses)
        if side == "treated":
            unit["psu"] = unit["psu"].replace({0: 0, 1: 2, 2: 1})
        else:
            unit["psu"] = unit["psu"].replace({31: 29, 29: 31})
        unit, args = self._replicates(unit, "BRR")
        gone = [
            c
            for c in args["replicate_weights"]
            if unit.loc[(unit["dose"] > 0) == (side == "treated"), c].max() == 0
        ]
        assert gone
        data = pd.concat(
            [unit.assign(unit=np.arange(len(unit)), period=t, outcome=y[:, t - 1]) for t in (1, 2)]
        )
        with pytest.warns(
            UserWarning, match=f"no or negligible {side} weight in {len(gone)} replicate"
        ):
            res = ContinuousDiD(treatment_type="discrete").fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=SurveyDesign(**args),
            )
        self._assert_means(res, finite=False)
        keeps = side == "treated" and n_levels == 2
        assert np.isfinite(res.dose_response_att.se).all() == keeps
        # It averages the slope over the doses of units that some replicates lack.
        assert np.isnan(res.overall_acrt_se)
        assert np.isfinite(res.dose_response_acrt.se[0]) == keeps
        if n_levels == 2:
            assert np.isfinite(res.dose_response_acrt.se[1])
        # Fay's method leaves nothing out.
        unit, args = self._replicates(unit.drop(columns=args["replicate_weights"]), "Fay")
        res = self._fit(unit, y, periods, SurveyDesign(**args), treatment_type="discrete")
        self._assert_means(res, finite=True)

    def test_spline_slopes_survive_a_replicate_without_controls(self):
        """Their loading on the control mean is a rounding residue, not a use of it."""
        from diff_diff import SurveyDesign

        unit, y, periods = self._sides([2] * 30, [6, 6], doses=np.linspace(1, 3, 60))
        unit["psu"] = unit["psu"].replace({31: 29, 29: 31})
        unit, args = self._replicates(unit, "BRR")
        res = self._fit(unit, y, periods, SurveyDesign(**args), dvals=[1.5, 2.0])
        self._assert_means(res, finite=False)
        assert np.isnan(res.dose_response_att.se).all()
        assert np.isfinite(res.dose_response_acrt.se).all() and np.isfinite(res.overall_acrt_se)

    @pytest.mark.parametrize("name", ["psu", "BRR"])
    def test_spline_slopes_of_two_cohorts_survive_without_controls(self, monkeypatch, name):
        from diff_diff import SurveyDesign

        unit, y, periods, design = self._two_cohorts([2] * 15, [2] * 15, [6, 6])
        if name == "psu":  # all controls in one PSU
            unit["psu"] = unit["psu"].replace({31: 30})
            design = SurveyDesign(psu="psu")
        else:  # both in the same half of some replicates
            unit["psu"] = unit["psu"].replace({31: 29, 29: 31})
            unit, args = self._replicates(unit[["psu", "w", "first_treat", "dose"]], name)
            design = SurveyDesign(**args)
        _without_design_term(monkeypatch)
        res = self._fit(unit, y, periods, design, dvals=[1.5, 2.0], degree=2)
        assert np.isnan(res.se) and np.isnan(res.dose_response_att.se).all()
        want = self._dose_expected(unit, y, periods, design, [1.5, 2.0], discrete=False)
        got = self._dose_ses(res)[[0, 3, 4]]
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, want[[0, 3, 4]], rtol=1e-8)

    def _two_cohorts(self, two, three, control, kind=None, doses=None, seed=0):
        """Periods 1 to 3 and PSUs of the given sizes in cohorts 2, 3 and the controls."""
        from diff_diff import SurveyDesign

        rng = np.random.default_rng(seed)
        size = np.array([*two, *three, *control])
        psu = np.repeat(np.arange(len(size)), size)
        of = np.repeat([2, 3, 0], [len(two), len(three), len(control)])
        unit = pd.DataFrame(dict(psu=psu, w=1.0, first_treat=of[psu]))
        drawn = rng.uniform(1, 3, len(psu)) if doses is None else np.resize(doses, len(psu))
        unit["dose"] = np.where(unit["first_treat"] > 0, drawn, 0.0)
        periods = np.array([1, 2, 3])
        y = rng.normal(size=(len(size), 3))[psu] + rng.normal(size=(len(psu), 3))
        first = unit["first_treat"].to_numpy()
        effect = unit["dose"].to_numpy() ** 2 * np.where(first == 3, 2.0, 1.0)
        y += effect[:, None] * ((first > 0)[:, None] & (periods >= first[:, None]))
        if kind is None:
            return unit, y, periods, SurveyDesign(psu="psu")
        unit, args = self._replicates(unit, kind)
        return unit, y, periods, SurveyDesign(**args)

    @staticmethod
    def _fit_and_warnings(unit, y, periods, design, **kw):
        long = pd.concat(
            unit.assign(unit=np.arange(len(unit)), period=t, outcome=y[:, k])
            for k, t in enumerate(periods)
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(**{"num_knots": 0, **kw}).fit(
                long, "outcome", "unit", "period", "first_treat", "dose", survey_design=design
            )
        return res, " ".join(str(c.message) for c in caught)

    @staticmethod
    def _assert_acrt(res, finite):
        row = dict(
            se=res.overall_acrt_se,
            t_stat=res.overall_acrt_t_stat,
            p_value=res.overall_acrt_p_value,
            conf_int=res.overall_acrt_conf_int,
        )
        assert np.isfinite(res.overall_acrt)
        assert np.isfinite(row["se"]) == finite
        if not finite:
            assert np.isnan(row["se"])
            assert_nan_inference(row)

    OVER_DOSES = "overall ACRT, which averages the slope over their doses"

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize(
        "lonely,finite", [(None, False), ("remove", False), ("adjust", False), ("certainty", True)]
    )
    @pytest.mark.parametrize("cohorts", [1, 2])
    def test_overall_acrt_when_one_psu_holds_a_cohort(self, cohorts, lonely, finite, n_boot):
        """All but a rounding share of the cohort, and alone in its stratum in most
        arms: what the design does with such a PSU is no variance of it."""
        from diff_diff import SurveyDesign

        if cohorts == 1 and finite:
            pytest.skip("the design gives the only cohort's slopes a variance of 0")
        other = [2] * 8 if cohorts == 2 else []
        unit, y, periods, _ = self._two_cohorts([12, 2, 2], other, [2] * 8)
        unit["w"] = np.where(unit["psu"].isin([1, 2]), 1e-12, 1.0)
        unit["s"] = np.where(unit["psu"] == 0, 9, 0)
        args = dict(strata="s", lonely_psu=lonely) if lonely else {}
        res, said = self._fit_and_warnings(
            unit,
            y,
            periods,
            SurveyDesign(weights="w", psu="psu", **args),
            degree=2,
            n_bootstrap=n_boot,
            seed=1,
        )
        self._assert_acrt(res, finite)
        assert np.isfinite(res.se) == finite
        assert np.isfinite(res.dose_response_att.se).all()
        assert (self.OVER_DOSES in said) != finite

    def test_overall_acrt_of_a_census_stratum(self):
        from diff_diff import SurveyDesign

        unit, y, periods, _ = self._two_cohorts([12], [2] * 8, [2] * 8)
        unit["census"] = np.where(unit["psu"].isin([0, 9, 10]), 1, 0)
        unit["N"] = np.where(unit["census"] == 1, 3.0, 100.0)
        design = SurveyDesign(psu="psu", strata="census", fpc="N")
        res, said = self._fit_and_warnings(unit, y, periods, design, degree=2)
        self._assert_acrt(res, True)
        assert self.OVER_DOSES not in said

    @pytest.mark.parametrize("fit", ["spline", "degree 1", "discrete", "one level"])
    def test_replicates_without_one_of_two_cohorts(self, monkeypatch, fit):
        """The dose curve gives the cohort share 0 there. Overall ACRT has no mean over
        its doses, unless the slope is the same at all of them."""
        doses = {"discrete": [1.0, 2.0], "one level": [2.0]}.get(fit)
        unit, y, periods, _ = self._two_cohorts([8, 8], [2] * 14, [2] * 16, doses=doses)
        unit["psu"] = unit["psu"].replace({1: 2, 2: 1})
        from diff_diff import SurveyDesign

        unit, args = self._replicates(unit, "BRR")
        gone = unit.loc[unit["first_treat"] == 2, args["replicate_weights"]].max() == 0
        assert 0 < gone.sum() < len(gone)
        design = SurveyDesign(**args)
        _without_design_term(monkeypatch)
        if doses:
            kw, at = dict(treatment_type="discrete"), doses
        else:
            at = [1.5, 2.0]
            kw = dict(degree=1 if fit == "degree 1" else 2, dvals=at)
        res, said = self._fit_and_warnings(unit, y, periods, design, **kw)
        assert np.isnan(res.se)
        self._assert_acrt(res, fit == "degree 1")
        assert (self.OVER_DOSES in said) == (fit in ("spline", "discrete"))
        got = self._dose_ses(res)[1:]
        if fit == "one level":  # multiples of the overall ATT
            assert np.isnan(got).all()
            return
        assert np.isfinite(got).all()
        if fit != "degree 1":
            want = self._dose_expected(unit, y, periods, design, at, discrete=bool(doses))
            np.testing.assert_allclose(got, want[1:], rtol=1e-8)

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_one_psu_holds_all_cohorts(self, n_boot):
        """Two single treated units in one PSU: no share is left without it."""
        from diff_diff import SurveyDesign

        unit, y, periods, _ = self._two_cohorts([1], [1], [2] * 15, doses=[2.0])
        kw = dict(treatment_type="discrete", n_bootstrap=n_boot, seed=1)
        apart, said = self._fit_and_warnings(unit, y, periods, SurveyDesign(psu="psu"), **kw)
        assert "no cohort is left" not in said
        unit["psu"] = unit["psu"].replace({1: 0})
        res, said = self._fit_and_warnings(unit, y, periods, SurveyDesign(psu="psu"), **kw)
        assert "no cohort is left" in said
        self._assert_acrt(res, False)
        shared = np.isfinite(apart.dose_response_att.se) & np.isnan(res.dose_response_att.se)
        assert shared.any()

    @pytest.mark.parametrize("together", [False, True])
    def test_a_replicate_without_any_cohort(self, together):
        """Two cohorts with different slopes. When some replicates leave neither, no dose
        target has a standard error; when each leaves one, ``ATT(d)`` and ``ACRT(d)`` do."""
        from diff_diff import SurveyDesign

        unit, y, periods, _ = self._two_cohorts([8, 8], [8, 8], [2] * 16, doses=[1.0, 2.0])
        treated, late = unit["first_treat"] > 0, unit["first_treat"] == 3
        psu = 2 * (np.arange(len(unit)) // 2 % 2) + (0 if together else late)
        unit["psu"] = np.where(treated, psu, unit["psu"] + 4)
        unit, args = self._replicates(unit, "BRR")
        left = unit.loc[treated, args["replicate_weights"]].sum()
        assert (left == 0).any() == together
        kw = dict(treatment_type="discrete")
        res, said = self._fit_and_warnings(unit, y, periods, SurveyDesign(**args), **kw)
        assert ("no cohort is left" in said) == together
        assert np.isfinite(res.dose_response_acrt.effects).all()
        assert (np.isnan(self._dose_ses(res)[1:]) == together).all()

    def test_a_cohort_without_doses_between_two_knots(self):
        """Its coefficients are NaN for a basis column its doses do not reach; overall
        ACRT does not use them and keeps its standard error."""
        import diff_diff.continuous_did as module

        unit, y, periods, design = self._two_cohorts([4] * 10, [4] * 10, [4] * 8)
        low = unit["first_treat"] == 3
        unit.loc[low, "dose"] = 1 + 0.25 * (unit.loc[low, "dose"] - 1)
        seen = []
        original = module.ContinuousDiD._attach_dose_averages

        def record(precomp, results, infos, cells):
            seen.extend(np.isnan(infos[gt]["beta_hat"]).any() for gt in cells)
            return original(precomp, results, infos, cells)

        with pytest.MonkeyPatch.context() as m:
            m.setattr(module.ContinuousDiD, "_attach_dose_averages", staticmethod(record))
            res = self._fit(unit, y, periods, design, degree=1, num_knots=2)
        assert any(seen)
        self._assert_acrt(res, True)

    def test_a_value_out_of_range_is_not_replaced_by_the_linear_one(self, monkeypatch):
        import diff_diff.continuous_did as module

        args = self._two_cohorts([4] * 8, [4] * 8, [2] * 15)
        kw = dict(degree=2, dvals=[1.5, 2.0])
        assert np.isfinite(self._dose_ses(self._fit(*args, **kw))).all()
        original = module._jackknife_means

        def broken(*a):
            out = original(*a)
            out["changed_mass"] = {g: m * np.nan for g, m in out["changed_mass"].items()}
            return out

        monkeypatch.setattr(module, "_jackknife_means", broken)
        for n_boot in (0, 49):
            res = self._fit(*args, **kw, n_bootstrap=n_boot, seed=1)
            assert np.isnan(self._dose_ses(res)).all()
            self._assert_acrt(res, False)

    def test_bootstrap_of_the_dose_targets(self, ci_params):
        unit, y, periods, design = self._two_cohorts([10, 2, 2, 2, 2, 2], [4] * 6, [4] * 6)
        kw = dict(degree=2, dvals=[1.5, 2.0])
        n_boot = ci_params.bootstrap(1999, min_n=199)
        exact = self._dose_ses(self._fit(unit, y, periods, design, **kw))
        drawn = self._dose_ses(
            self._fit(unit, y, periods, design, n_bootstrap=n_boot, seed=1, **kw)
        )
        np.testing.assert_allclose(drawn, exact, rtol=0.15 if n_boot >= 999 else 0.40)

    @pytest.mark.parametrize("mse", [True, False])
    def test_a_replicate_of_units_without_full_weight(self, mse):
        """A column that is positive only on them is no replicate: the same fit as with
        combined weights, where the column is all zero."""
        from diff_diff import SurveyDesign

        unit, y, periods = self._frame((2,), (1, 2, 3), doses=np.tile([1.0, 2.0], 15))
        unit.loc[[0, 40], "w"] = 0.0
        ratio, args = self._replicates(unit.assign(w=1.0), "JK1")
        unit = ratio.assign(w=unit["w"])
        unit["empty"] = np.where(unit["w"] == 0, 5.0, 0.0)
        args = {**args, "combined_weights": False, "mse": mse}
        kw = dict(treatment_type="discrete")
        # Not all JK1 columns: the linear contrasts of a full set average 0, so that an
        # estimate of 0 from the empty column would not move their centre.
        args["replicate_weights"] = names = [*args["replicate_weights"][:-3], "empty"]
        product = unit.assign(**{name: unit[name] * unit["w"] for name in names})
        assert (product["empty"] == 0).all()
        combined = SurveyDesign(**{**args, "combined_weights": True})
        want = self._fit(product, y, periods, combined, **kw)
        got = self._fit(unit, y, periods, SurveyDesign(**args), **kw)
        np.testing.assert_allclose(self._got(got), self._got(want), rtol=1e-10)
        assert got.overall_acrt_se == pytest.approx(want.overall_acrt_se, rel=1e-10)
        assert got.overall_acrt_conf_int == pytest.approx(want.overall_acrt_conf_int, rel=1e-10)
        for curve in ("dose_response_att", "dose_response_acrt"):
            for part in ("se", "conf_int_lower", "conf_int_upper"):
                np.testing.assert_allclose(
                    *(getattr(getattr(r, curve), part) for r in (got, want)), rtol=1e-10
                )

    @pytest.mark.parametrize("tiny", [1e-3, 1e-10, 1e-100])
    def test_a_unit_of_tiny_full_weight_empties_no_side(self, tiny):
        """Its replicate weight relative to its full weight is huge; the sides are not empty."""
        from diff_diff import SurveyDesign

        rng = np.random.default_rng(3)
        unit = pd.DataFrame(dict(first_treat=np.repeat([2, 0], 7), w=1.0))
        unit["dose"] = np.where(unit["first_treat"] > 0, 1.0, 0.0)
        unit.loc[13, "w"] = tiny
        cols = [f"r{j}" for j in range(4)]
        for j, col in enumerate(cols):
            unit[col] = np.where(np.arange(14) % 4 == j, 2.0, 1.0)
        y = rng.normal(size=(14, 2))
        design = SurveyDesign(weights="w", replicate_weights=cols, replicate_method="JK1", mse=True)
        res = self._fit(unit, y, (1, 2), design, treatment_type="discrete")
        dy, treated = y[:, 1] - y[:, 0], np.arange(14) < 7

        def att(w):
            w = w.to_numpy()
            return np.average(dy[treated], weights=w[treated]) - np.average(
                dy[~treated], weights=w[~treated]
            )

        each = np.array([att(unit[col]) for col in cols]) - att(unit["w"])
        want = np.sqrt(3 / 4 * np.sum(each**2))
        assert res.se == pytest.approx(want, rel=1e-9)
        assert self._event_study(res)["se"].to_numpy()[-1] == pytest.approx(want, rel=1e-9)

    def test_a_replicate_on_its_own_scale_empties_no_side(self):
        """One replicate column of 1e-12 times the others' size keeps both sides."""
        from diff_diff import SurveyDesign

        rng = np.random.default_rng(3)
        unit = pd.DataFrame(dict(first_treat=np.repeat([2, 0], 8), w=1.0))
        unit["dose"] = np.where(unit["first_treat"] > 0, 1.0, 0.0)
        psu, y = np.arange(16) % 4, rng.normal(size=(16, 2))
        cols = [f"r{j}" for j in range(4)]

        def fit(first):
            for j, col in enumerate(cols):
                unit[col] = np.where(psu == j, 0.0, 4 / 3) * (first if j == 0 else 1.0)
            design = SurveyDesign(weights="w", replicate_weights=cols, replicate_method="JK1")
            return self._fit(unit, y, (1, 2), design, treatment_type="discrete")

        base, res = fit(1.0), fit(1e-12)
        assert np.isfinite(base.se)
        np.testing.assert_allclose(self._got(res), self._got(base), rtol=1e-9)
        assert res.dose_response_att.se[0] == pytest.approx(base.se, rel=1e-9)

    @pytest.mark.parametrize("lone_reference", [False, True])
    def test_a_reference_cell_does_not_withhold_its_bin(self, lone_reference):
        """On a calendar with a gap, a cohort's reference period shares a bin with an
        estimated cell; it is 0 by construction, whoever its controls are."""
        from diff_diff import SurveyDesign

        periods = np.array([1, 2, 4, 5, 6])
        rng = np.random.default_rng(0)
        sizes = [2] * 24
        psu = np.repeat(np.arange(24), sizes)
        first = np.array([4, 5, 0])[psu % 3]
        if lone_reference:
            # Bin -2 is cohort 4's reference and an estimated cell of cohort 6. Cohort 4
            # is one PSU, so its own cells have no variance.
            first = np.where(psu == 0, 4, np.where(psu % 2 == 0, 6, 0))
        unit = pd.DataFrame(dict(psu=psu, first_treat=first, dose=np.where(first > 0, 1.0, 0.0)))
        y = rng.normal(size=(len(psu), 5)) + rng.normal(size=(24, 5))[psu]
        res = self._fit(
            unit,
            y,
            periods,
            SurveyDesign(psu="psu"),
            treatment_type="discrete",
            base_period="universal",
        )
        es = self._event_study(res)
        if lone_reference:
            se = es["se"]
            assert np.isfinite(se[[-5, -4, -2]]).all()
            assert np.isnan(se[[-3, 0, 1, 2]]).all()
            return
        assert np.isfinite(es["se"]).all() and len(es) >= 4
        full = es["att"]
        W, factor, _ = self._samples(unit, SurveyDesign(psu="psu"))
        each = np.array(
            [
                self._event_study(
                    self._fit(
                        unit.assign(v=v),
                        y,
                        periods,
                        SurveyDesign(weights="v"),
                        treatment_type="discrete",
                        base_period="universal",
                    )
                )["att"]
                for v in W
            ]
        )
        np.testing.assert_allclose(
            es["se"], self._spread(each - full.to_numpy(), factor, False), rtol=1e-8
        )

    # -- the bootstrap and the kit -------------------------------------------------

    def _draws(self, monkeypatch, unit, y, periods, design, **kw):
        import diff_diff.continuous_did as module

        seen = {}
        original = module.compute_effect_bootstrap_stats

        def record(effect, draws, **k):
            seen[k["context"]] = np.array(draws)
            return original(effect, draws, **k)

        with monkeypatch.context() as m:
            m.setattr(module, "compute_effect_bootstrap_stats", record)
            res = self._fit(unit, y, periods, design, n_bootstrap=999, seed=1, **kw)
        return res, seen

    def test_bootstrap_agrees_with_the_analytical_standard_errors(self, monkeypatch):
        from diff_diff import SurveyDesign

        unit, y, periods = self._sides([12, 2, 2, 2, 2], [12, 2, 2, 2, 2])
        design = SurveyDesign(psu="psu")
        kw = dict(treatment_type="discrete")
        exact = self._fit(unit, y, periods, design, **kw)
        res, draws = self._draws(monkeypatch, unit, y, periods, design, **kw)
        np.testing.assert_allclose(self._got(res), self._got(exact), rtol=0.1)
        np.testing.assert_allclose(self._dose_ses(res), self._dose_ses(exact), rtol=0.1)
        np.testing.assert_allclose(
            draws["overall ATT_loc"], draws["event study e=0"], rtol=1e-12
        )  # one cell: the same estimate

    @pytest.mark.parametrize("cancels", [False, True])
    def test_the_event_study_does_not_move_the_other_draws(self, monkeypatch, cancels):
        """Also when the linear score is 0 (each PSU's treated and control scores
        cancel) and a normal column replaces it."""
        import diff_diff.continuous_did as module
        from diff_diff import SurveyDesign

        if cancels:
            # Every PSU mean differs only between two sites with opposite shares.
            unit = pd.DataFrame(dict(psu=np.repeat([0, 1], 6)))
            on = np.r_[1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0] == 1
            unit["first_treat"], unit["dose"] = np.where(on, 2, 0), np.where(on, 1.0, 0.0)
            y = np.c_[np.zeros(12), 2.0 * on + 3.0 * (unit["psu"] == 1)]
            periods = np.array([1, 2])
        else:
            unit, y, periods = self._sides([4, 2, 2, 2], [4, 2, 2, 2])
        args = (unit, y, periods, SurveyDesign(psu="psu"))
        res, whole = self._draws(monkeypatch, *args, treatment_type="discrete")
        assert res.se > 0.1

        def fail(*a, **k):
            raise RuntimeError("no surface")

        monkeypatch.setattr(module, "_event_study_influence", fail)
        _, alone = self._draws(monkeypatch, *args, treatment_type="discrete")
        assert "event study e=0" in whole and "event study e=0" not in alone
        for key, draws in alone.items():
            np.testing.assert_array_equal(draws, whole[key], err_msg=key)

    def test_a_kit_without_the_jackknife_keeps_the_linear_standard_errors(self, monkeypatch):
        """As pickled by an earlier release."""
        import diff_diff.continuous_did as module
        from diff_diff import SurveyDesign

        unit, y, periods = self._sides([12, 2, 2, 2, 2], [4] * 5)
        args = (unit, y, periods, SurveyDesign(psu="psu"))
        res = self._fit(*args, treatment_type="discrete")
        new = self._event_study(res)["se"]
        del res._aggregation_kit.bookkeeping["event_study_jackknife"]
        monkeypatch.setattr(module, "_jackknife_means", lambda *a: None)
        linear = self._fit(*args, treatment_type="discrete")
        old = self._event_study(res)["se"]
        np.testing.assert_array_equal(old, self._event_study(linear)["se"])
        assert (new > 1.05 * old).all()

    def test_an_old_kit_of_a_single_treated_unit(self):
        """Its plug-in variance is read as before (captured before the jackknife)."""
        import json

        from diff_diff.bootstrap_chunking import effective_weight_backend
        from tests import _capture_continuous_did_design_baseline as base

        stored = json.loads(base.PATH.read_text())[effective_weight_backend()]["old_kit"]
        res = base.fit("lone", "strata", 0)
        kit = res._aggregation_kit.bookkeeping
        del kit["event_study_jackknife"]
        for (g, t), info in kit["gt_es_payload"].items():
            info.pop("treated_mean_unidentified", None)
            units, load = stored["loads"].get(f"{g}/{t}", ([], []))
            info["missing_error_es_units"] = np.array(units, dtype=int)
            info["missing_error_es_load"] = np.array(load)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = res.aggregate("event_study").to_dataframe()
        np.testing.assert_allclose(es["se"], stored["se"], rtol=1e-10)

    # -- coverage --------------------------------------------------------------------

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "arm", ["16", "shocks", "effect", "controls", "2 sites", "4 sites", "cohorts", "strata"]
    )
    def test_coverage(self, arm):
        """800 draws of the designs in benchmarks/python/cdid_psu_jackknife_coverage.py."""
        bench = self._benchmark()
        lowest = 0.70 if arm == "2 sites" else 0.80
        table = bench.measure(bench.TEST_ARMS[arm], 800)
        for target, (cover, ratio, _) in table.items():
            assert cover >= 0.87, (arm, target, cover)
            assert lowest <= ratio <= 1.30, (arm, target, ratio)

    @pytest.mark.slow
    @pytest.mark.parametrize("arm", ["one cohort", "two cohorts", "discrete", "shares"])
    def test_coverage_of_dose_averages(self, arm):
        """Averages over the treated doses and over cohorts (issue #1446)."""
        bench = self._benchmark()
        table = bench.measure(bench.DOSE_TEST_ARMS[arm], 800)
        for target, (cover, ratio, withheld) in table.items():
            assert cover >= 0.86, (arm, target, cover)
            assert 0.80 <= ratio <= 1.30, (arm, target, ratio)
            assert withheld < (0.25 if arm in ("discrete", "shares") else 1e-9), (arm, withheld)

    @staticmethod
    def _benchmark():
        import importlib.util
        from pathlib import Path

        path = Path(__file__).parents[1] / "benchmarks/python/cdid_psu_jackknife_coverage.py"
        if not path.exists():
            pytest.skip("benchmarks are not part of this checkout")
        spec = importlib.util.spec_from_file_location("cdid_psu_jackknife_coverage", path)
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        return bench


class TestCovariateAPI:
    def test_ctor_covariates_removed(self):
        """``ContinuousDiD(covariates=)`` was removed at 4.0 (M-084):
        covariates are a ``fit()`` argument only."""
        with pytest.raises(TypeError, match="unexpected keyword argument 'covariates'"):
            ContinuousDiD(covariates=["x1"], estimation_method="reg")

    def test_method_in_params_and_no_covariates(self):
        est = ContinuousDiD(estimation_method="reg")
        p = est.get_params()
        assert "covariates" not in p
        assert p["estimation_method"] == "reg"
        assert "pscore_trim" in p and "epv_threshold" in p and "pscore_fallback" in p

    def test_default_estimation_method_is_dr(self):
        assert ContinuousDiD().estimation_method == "dr"

    def test_invalid_estimation_method_raises(self):
        with pytest.raises(ValueError, match="estimation_method"):
            ContinuousDiD(estimation_method="bogus")

    def test_set_params_transactional(self):
        est = ContinuousDiD(estimation_method="reg")
        with pytest.raises(ValueError):
            est.set_params(estimation_method="nope")
        # invalid update left the config unmutated
        assert est.estimation_method == "reg"
        est.set_params(estimation_method="dr")
        assert est.estimation_method == "dr"

    def test_ipw_with_covariates_raises(self):
        data = _cov_data()
        est = ContinuousDiD(estimation_method="ipw")
        with pytest.raises(NotImplementedError, match="ipw"):
            est.fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                covariates=["x1"],
            )

    def test_ipw_without_covariates_ok(self):
        # estimation_method only matters with covariates; ipw default must not
        # break the unconditional path.
        data = _cov_data()
        est = ContinuousDiD(estimation_method="ipw")
        res = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        assert np.isfinite(res.att)

    def test_survey_with_covariates_raises(self):
        from diff_diff.survey import SurveyDesign

        data = _cov_data()
        data["w"] = 1.0
        est = ContinuousDiD(estimation_method="reg")
        with pytest.raises(NotImplementedError, match="survey_design"):
            est.fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                covariates=["x1"],
                survey_design=SurveyDesign(weights="w"),
            )

    def test_missing_covariate_column_raises(self):
        data = _cov_data()
        est = ContinuousDiD(estimation_method="reg")
        with pytest.raises(ValueError, match="not found"):
            est.fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                covariates=["not_a_col"],
            )

    def test_missing_covariate_values_raise(self):
        # Fail closed: a per-cell fallback would silently mix conditional and
        # unconditional estimands in the aggregate.
        data = _cov_data()
        data.loc[data.index[:4], "x1"] = np.nan
        est = ContinuousDiD(estimation_method="reg")
        with pytest.raises(ValueError, match="missing/non-finite covariate"):
            est.fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                covariates=["x1"],
            )

    def test_default_pscore_fallback_is_error(self):
        assert ContinuousDiD().pscore_fallback == "error"

    def test_invalid_nuisance_params_raise(self):
        with pytest.raises(ValueError, match="pscore_fallback"):
            ContinuousDiD(pscore_fallback="maybe")
        with pytest.raises(ValueError, match="pscore_trim"):
            ContinuousDiD(pscore_trim=0.6)
        with pytest.raises(ValueError, match="pscore_trim"):
            ContinuousDiD(pscore_trim=-0.1)
        with pytest.raises(ValueError, match="epv_threshold"):
            ContinuousDiD(epv_threshold=0.0)

    def test_pscore_trim_zero_rejected(self):
        """trim=0 disables the np.clip overlap guard - now rejected, matching
        the TripleDifference tightening (row M-142) via the shared helper."""
        with pytest.raises(ValueError, match=r"pscore_trim must be in \(0, 0.5\)"):
            ContinuousDiD(pscore_trim=0)

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            "0.01",
            True,
            np.array([0.01]),
            Decimal("0.01"),
            Fraction(1, 100),
        ],
    )
    def test_pscore_trim_type_guard(self, bad):
        """Non-real-scalar inputs raise ValueError, closing the old
        np.isfinite(...) TypeError hole (and 1-element-array acceptance)."""
        with pytest.raises(ValueError, match="pscore_trim must be"):
            ContinuousDiD(pscore_trim=bad)

    def test_pscore_trim_numpy_float_coerced(self):
        assert type(ContinuousDiD(pscore_trim=np.float32(0.01)).pscore_trim) is float

    def test_pscore_trim_never_stores_zero_after_coercion(self):
        """Coercion-underflow guard (CI review): an extended-precision
        np.longdouble positive in its own precision can underflow to 0.0 as
        binary64, which would silently disable the overlap clip. The helper
        validates the COERCED value, so it either raises or returns a
        strictly positive float - on every longdouble width."""
        from diff_diff.utils import validate_pscore_trim

        for x in (
            np.longdouble(np.finfo(np.longdouble).smallest_subnormal),
            np.longdouble(np.finfo(np.longdouble).tiny),
        ):
            try:
                r = validate_pscore_trim(x)
            except ValueError:
                continue  # underflowed / sub-ulp and was rejected - correct
            assert type(r) is float and 0.0 < r < 0.5
            # The derived upper clip bound must remain strictly below 1.
            assert 1.0 - r < 1.0

    def test_pscore_trim_sub_ulp_rejected(self):
        """Binary64 cancellation guard (CI review): a positive trim below
        half an ulp of 1.0 makes 1 - trim round to exactly 1.0, so np.clip
        would retain pscore == 1 - reject it like trim=0."""
        from diff_diff.utils import validate_pscore_trim

        assert 1.0 - 1e-20 == 1.0  # the failure mode being guarded
        for bad in (1e-20, 5e-17, 2.0**-54):
            with pytest.raises(ValueError, match="pscore_trim must be in"):
                validate_pscore_trim(bad)
        r = validate_pscore_trim(2.0**-52)  # representable: 1 - 2**-52 < 1
        assert 1.0 - r < 1.0

    def test_pscore_trim_huge_int_raises_valueerror(self):
        """An out-of-float-range Python int raises the documented ValueError,
        not a raw OverflowError/TypeError from float()/np.isfinite."""
        from diff_diff.utils import validate_pscore_trim

        with pytest.raises(ValueError, match=r"pscore_trim must be in \(0, 0.5\)"):
            validate_pscore_trim(10**400)
        with pytest.raises(ValueError, match=r"pscore_trim must be in \(0, 0.5\)"):
            validate_pscore_trim(10**20)

    def test_covariate_metadata_on_results(self):
        data = _cov_data()
        est = ContinuousDiD(
            estimation_method="dr",
            pscore_trim=0.02,
            epv_threshold=8.0,
            pscore_fallback="unconditional",
        )
        res = est.fit(
            data,
            "outcome",
            "unit",
            "period",
            "first_treat",
            "dose",
            covariates=["x1"],
        )
        assert res.covariates == ["x1"]
        assert res.estimation_method == "dr"
        assert res.pscore_trim == 0.02
        assert res.epv_threshold == 8.0
        assert res.pscore_fallback == "unconditional"
        assert "Covariates" in res.summary()

    def test_covariate_eventstudy_and_bootstrap(self):
        """Covariate paths compose with the post-fit event study and
        n_bootstrap>0 (reg + dr), with finite inference and bootstrap SE near
        analytical."""
        data = _cov_data(n_units=200)
        for method in ("reg", "dr"):
            es = ContinuousDiD(estimation_method=method).fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                covariates=["x1"],
            )
            assert np.isfinite(es.att) and np.isfinite(es.se)
            assert len(es.aggregate("event_study").event_time) > 0
            ana = ContinuousDiD(estimation_method=method).fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                covariates=["x1"],
            )
            boot = ContinuousDiD(estimation_method=method, n_bootstrap=199, seed=3).fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                covariates=["x1"],
            )
            assert np.isfinite(boot.se)
            # bootstrap SE within ~30% of analytical (same linearized IF)
            assert abs(boot.se - ana.se) / ana.se < 0.3

    def test_clone_refit_idempotent(self):
        data = _cov_data()
        est = ContinuousDiD(estimation_method="dr", seed=1)
        r1 = est.fit(data, "outcome", "unit", "period", "first_treat", "dose", covariates=["x1"])
        clone = ContinuousDiD(**est.get_params())
        r2 = clone.fit(data, "outcome", "unit", "period", "first_treat", "dose", covariates=["x1"])
        assert abs(float(r1.att) - float(r2.att)) < 1e-12
        assert abs(float(r1.se) - float(r2.se)) < 1e-12

    def test_no_covariate_path_unchanged(self):
        """Passing covariates=None runs the unchanged unconditional path."""
        data = _cov_data()
        base = ContinuousDiD(seed=1).fit(data, "outcome", "unit", "period", "first_treat", "dose")
        # estimation_method has no effect without covariates
        alt = ContinuousDiD(estimation_method="reg", seed=1).fit(
            data, "outcome", "unit", "period", "first_treat", "dose"
        )
        assert float(base.att) == float(alt.att)
        assert float(base.se) == float(alt.se)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("n_units,shift", [(120, 1e5), (120, 1e6), (14, 1e5)])
    def test_covariate_shift_invariance(self, method, n_units, shift):
        """Large constant covariate offsets leave reg and dr point estimates and
        SEs unchanged across overall, curve, and event-study targets."""
        data = _cov_data(seed=7, n_units=n_units)
        shifted = data.copy()
        shifted["x1"] = shifted["x1"] + shift
        est_kw = dict(estimation_method=method, degree=1)

        with warnings.catch_warnings(record=True) as base_w:
            warnings.simplefilter("always")
            base = ContinuousDiD(**est_kw).fit(
                data, "outcome", "unit", "period", "first_treat", "dose", covariates=["x1"]
            )
            base_es = base.aggregate("event_study").to_dataframe()

        with warnings.catch_warnings(record=True) as shifted_w:
            warnings.simplefilter("always")
            res = ContinuousDiD(**est_kw).fit(
                shifted, "outcome", "unit", "period", "first_treat", "dose", covariates=["x1"]
            )
            res_es = res.aggregate("event_study").to_dataframe()

        texts = [str(w.message) for w in shifted_w]
        level = [text for text in texts if "IC-27" in text]
        assert len(level) == 1  # the level itself is reported, once
        texts.remove(level[0])
        assert texts == [str(w.message) for w in base_w]
        assert float(res.att) == pytest.approx(float(base.att), abs=1e-10)
        assert float(res.se) == pytest.approx(float(base.se), abs=1e-10)
        assert float(res.overall_acrt) == pytest.approx(float(base.overall_acrt), abs=1e-10)
        assert float(res.overall_acrt_se) == pytest.approx(float(base.overall_acrt_se), abs=1e-10)
        np.testing.assert_allclose(res.dose_response_att.se, base.dose_response_att.se, atol=1e-10)
        np.testing.assert_allclose(
            res.dose_response_acrt.se, base.dose_response_acrt.se, atol=1e-10
        )
        np.testing.assert_allclose(res_es["se"].to_numpy(), base_es["se"].to_numpy(), atol=1e-10)


# =============================================================================
# Discrete treatment: saturated regression API (treatment_type="discrete")
# =============================================================================


def _discrete_panel(
    effects, n_per=40, n_control=70, noise=0.5, seed=0, cohorts=(1,), n_periods=None
):
    """Balanced discrete-dose panel with known per-level effects + covariate x1."""
    r = np.random.default_rng(seed)
    levels = sorted(effects)
    if n_periods is None:
        n_periods = max(cohorts) + 1
    periods = list(range(n_periods))
    rows = []
    uid = 0

    def add(ft, d):
        nonlocal uid
        base = r.normal(0, 1)
        x = r.normal(0, 1)
        for p in periods:
            on = ft > 0 and p >= ft
            y = base + 0.3 * p + 0.4 * x + (effects[d] if on else 0.0) + r.normal(0, noise)
            rows.append((uid, p, y, ft, d if ft > 0 else 0.0, x))
        uid += 1

    for ft in cohorts:
        for d in levels:
            for _ in range(n_per):
                add(ft, d)
    for _ in range(n_control):
        add(0, levels[0])
    return pd.DataFrame(rows, columns=["unit", "period", "outcome", "first_treat", "dose", "x1"])


_DKW = dict(
    outcome="outcome",
    unit="unit",
    time="period",
    first_treat="first_treat",
    dose="dose",
)


class TestDiscreteSaturatedAPI:
    """API, composition, and guard behavior for treatment_type='discrete'."""

    def test_get_set_params_roundtrip_transactional(self):
        est = ContinuousDiD(treatment_type="discrete")
        assert est.get_params()["treatment_type"] == "discrete"
        est2 = ContinuousDiD()
        est2.set_params(treatment_type="discrete")
        assert est2.treatment_type == "discrete"
        # Transactional: an invalid update leaves config unmutated.
        with pytest.raises(ValueError):
            est2.set_params(treatment_type="bogus")
        assert est2.treatment_type == "discrete"

    def test_invalid_treatment_type_raises(self):
        with pytest.raises(ValueError, match="treatment_type"):
            ContinuousDiD(treatment_type="saturated")

    def test_metadata_on_results_and_summary(self):
        df = _discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, seed=1)
        res = ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df, **_DKW)
        assert res.treatment_type == "discrete"
        text = res.summary()
        assert "discrete" in text
        assert "Dose levels" in text  # discrete summary shows levels, not B-spline knots

    def test_clone_refit_idempotent(self):
        df = _discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, seed=2)
        est = ContinuousDiD(treatment_type="discrete", n_bootstrap=0)
        r1 = est.fit(df, **_DKW)
        params = est.get_params()
        r2 = est.fit(df, **_DKW)  # refit does not mutate config
        assert est.get_params() == params
        assert np.allclose(r1.dose_response_att.effects, r2.dose_response_att.effects)

    def test_dr_discrete_acrt_matches_reg_above_d1(self):
        """DEFAULT covariate path (dr): ACRT(d_j) point+SE == reg for j>=2 (the uniform
        eta_cont level shift cancels in adjacent differences); ACRT(d_1) DIFFERS because
        it references the fixed baseline ATT(0)=0 (backward-to-zero convention). ATT levels
        differ at all doses."""
        levels = [1.0, 2.0, 4.0]
        df = _discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, seed=3)
        reg = ContinuousDiD(treatment_type="discrete", estimation_method="reg", n_bootstrap=0).fit(
            df, covariates=["x1"], **_DKW
        )
        dr = ContinuousDiD(treatment_type="discrete", estimation_method="dr", n_bootstrap=0).fit(
            df, covariates=["x1"], **_DKW
        )
        # j >= 2: ACRT point AND SE identical (constant augmentation cancels in differences).
        assert np.allclose(
            reg.dose_response_acrt.effects[1:], dr.dose_response_acrt.effects[1:], atol=1e-10
        )
        assert np.allclose(reg.dose_response_acrt.se[1:], dr.dose_response_acrt.se[1:], atol=1e-10)
        # d_1: ACRT differs by exactly eta_cont / d_1 (eta_cont = the uniform ATT level shift).
        eta = reg.dose_response_att.effects[0] - dr.dose_response_att.effects[0]
        assert not np.isclose(
            reg.dose_response_acrt.effects[0], dr.dose_response_acrt.effects[0], atol=1e-8
        )
        assert np.isclose(
            reg.dose_response_acrt.effects[0] - dr.dose_response_acrt.effects[0],
            eta / levels[0],
            atol=1e-9,
        )
        # ATT levels differ at all doses (dr subtracts the augmentation eta_cont).
        assert not np.allclose(
            reg.dose_response_att.effects, dr.dose_response_att.effects, atol=1e-6
        )

    def test_dr_discrete_acrt_analytical_matches_bootstrap(self):
        """dr ACRT SE (incl. the augmentation variance carried at d_1 under
        backward-to-zero) matches the multiplier bootstrap -- validates the dr
        influence-function refinement in CI."""
        df = _discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, n_per=70, n_control=120, seed=21)
        kw = dict(treatment_type="discrete", estimation_method="dr")
        an = ContinuousDiD(**kw, n_bootstrap=0).fit(df, covariates=["x1"], **_DKW)
        bs = ContinuousDiD(**kw, n_bootstrap=800, seed=7).fit(df, covariates=["x1"], **_DKW)
        assert np.all(np.isfinite(an.dose_response_acrt.se))
        np.testing.assert_allclose(an.dose_response_acrt.se, bs.dose_response_acrt.se, rtol=0.25)

    def test_survey_discrete_weighted_group_means(self):
        from diff_diff import SurveyDesign

        df = _discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, seed=4)
        rng = np.random.default_rng(4)
        uids = sorted(df["unit"].unique())
        wmap = dict(zip(uids, rng.uniform(0.5, 2.0, len(uids))))
        df["wt"] = df["unit"].map(wmap)
        res = ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(
            df, survey_design=SurveyDesign(weights="wt"), **_DKW
        )
        assert np.all(np.isfinite(res.dose_response_att.se))
        # Hand-calc weighted ATT(d_1).
        wide = df.pivot(index="unit", columns="period", values="outcome")
        dy = wide[wide.columns[-1]] - wide[wide.columns[0]]
        udose = df.groupby("unit")["dose"].first()
        uft = df.groupby("unit")["first_treat"].first()
        uw = df.groupby("unit")["wt"].first()
        cm = uft == 0
        mu0w = np.average(dy[cm], weights=uw[cm])
        att1 = np.average(dy[udose == 1.0], weights=uw[udose == 1.0]) - mu0w
        assert np.isclose(res.dose_response_att.effects[0], att1, atol=1e-9)

    def test_exactly_identified_boundary(self):
        """n_treated == J (one unit per level) fits (not skipped); SE finite."""
        df = _discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, n_per=1, n_control=30, seed=5)
        with pytest.warns(UserWarning):  # over-parameterization warning fires
            res = ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df, **_DKW)
        assert len(res.dose_response_att.effects) == 3
        assert np.all(np.isfinite(res.dose_response_att.effects))
        assert np.all(np.isfinite(res.dose_response_att.se))

    def test_heterogeneous_support_raises(self):
        """Multi-cohort with different dose support -> NotImplementedError."""
        # cohort 1 covers {1,2,4}; cohort 2 covers {1,2} only.
        df1 = _discrete_panel(
            {1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, n_control=0, seed=6, cohorts=(1,), n_periods=3
        )
        df2 = _discrete_panel({1.0: 0.5, 2.0: 1.5}, n_control=40, seed=7, cohorts=(2,), n_periods=3)
        df2["unit"] = df2["unit"] + 10_000
        df = pd.concat([df1, df2], ignore_index=True)
        with pytest.raises(NotImplementedError, match="support"):
            ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df, **_DKW)

    def test_dvals_off_support_raises(self):
        df = _discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, seed=8)
        with pytest.raises(ValueError, match="level"):
            ContinuousDiD(treatment_type="discrete", dvals=np.array([1.5]), n_bootstrap=0).fit(
                df, **_DKW
            )

    def test_survey_zero_weight_level_raises(self):
        """A dose level fully zero-weighted by survey weights -> fail closed (no silent zero)."""
        from diff_diff import SurveyDesign

        df = _discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, seed=10)
        df["wt"] = 1.0
        # Zero out every treated unit at dose 2.0.
        df.loc[df["dose"] == 2.0, "wt"] = 0.0
        with pytest.raises(ValueError, match="positive survey weight|zero"):
            ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(
                df, survey_design=SurveyDesign(weights="wt"), **_DKW
            )

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_survey_multicohort_percell_zero_support_raises(self, n_boot):
        """A level zero-weighted in ONE cohort's cell (positive globally) -> per-cell guard raises.

        The fit-time global positive-weight check passes (cohort 2 keeps dose 2 positive),
        so the silent-zero can only be caught by the per-(g,t)-cell support check. The guard
        runs during the initial cell pass, so it fires before inference for both the
        analytical (n_bootstrap=0) and bootstrap (n_bootstrap>0) paths.
        """
        from diff_diff import SurveyDesign

        df = _discrete_panel(
            {1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, n_per=25, n_control=60, seed=11, cohorts=(1, 2)
        )
        df["wt"] = 1.0
        # Zero cohort-1 units at dose 2.0; cohort-2 dose 2.0 stays positive.
        df.loc[(df["first_treat"] == 1) & (df["dose"] == 2.0), "wt"] = 0.0
        with pytest.raises(ValueError, match="zero effective treated mass|positive survey weight"):
            ContinuousDiD(treatment_type="discrete", n_bootstrap=n_boot, seed=1).fit(
                df, survey_design=SurveyDesign(weights="wt"), **_DKW
            )

    def test_over_parameterization_warning(self):
        df = _discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, n_per=1, n_control=30, seed=9)
        with pytest.warns(UserWarning, match="over-parameterized"):
            ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df, **_DKW)

    def test_continuous_default_matches_explicit(self):
        """Default treatment_type is 'continuous'; explicit value gives identical output."""
        data = generate_continuous_did_data(n_units=120, n_periods=3, seed=13)
        r_default = ContinuousDiD(n_bootstrap=0).fit(
            data, "outcome", "unit", "period", "first_treat", "dose"
        )
        r_explicit = ContinuousDiD(treatment_type="continuous", n_bootstrap=0).fit(
            data, "outcome", "unit", "period", "first_treat", "dose"
        )
        np.testing.assert_allclose(
            r_default.dose_response_att.effects, r_explicit.dose_response_att.effects
        )
        np.testing.assert_allclose(r_default.att, r_explicit.att)


class TestLowestDoseAPI:
    """API, guards, and metadata for control_group='lowest_dose' (Remark 3.1)."""

    def _no_d0(self, effects=None, **kw):
        """Discrete panel with NO never-treated units (P(D=0)=0)."""
        return _discrete_panel(effects or {1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, n_control=0, **kw)

    def test_lowest_dose_valid_in_params_transactional(self):
        est = ContinuousDiD()
        est.set_params(control_group="lowest_dose")
        assert est.control_group == "lowest_dose"
        assert est.get_params()["control_group"] == "lowest_dose"
        # Transactional: an invalid update leaves config unmutated.
        with pytest.raises(ValueError):
            est.set_params(control_group="bogus")
        assert est.control_group == "lowest_dose"

    def test_never_treated_present_raises(self):
        """lowest_dose with never-treated units present fails closed (no silent drop)."""
        df = _discrete_panel({1.0: 0.5, 2.0: 1.5}, n_control=40)  # has D=0 units
        est = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete")
        with pytest.raises(ValueError, match="never-treated"):
            est.fit(df, **_DKW)

    def test_singleton_dL_raises(self):
        """A singleton minimum dose is not a lowest-dose group -> ValueError."""
        df = self._no_d0({2.0: 1.0, 4.0: 2.0})
        # Add a single unit at dose 1.0 (a singleton minimum).
        extra = df[df["unit"] == df["unit"].iloc[0]].copy()
        extra["unit"] = int(df["unit"].max()) + 1
        extra["dose"] = 1.0
        df = pd.concat([df, extra], ignore_index=True)
        est = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete")
        with pytest.raises(ValueError, match="lowest-dose"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(df, **_DKW)

    def test_multi_cohort_raises(self):
        """Multi-cohort lowest_dose is deferred -> NotImplementedError."""
        df = _discrete_panel({1.0: 0.5, 2.0: 1.5}, n_control=0, cohorts=(1, 2))
        est = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete")
        with pytest.raises(NotImplementedError, match="multiple treatment cohorts"):
            est.fit(df, **_DKW)

    def test_covariates_raises_at_fit(self):
        """covariates + lowest_dose is deferred -> NotImplementedError at fit()
        (the constructor no longer takes covariates=, M-084)."""
        df = self._no_d0()
        df["x1"] = 0.0
        est = ContinuousDiD(control_group="lowest_dose")
        with pytest.raises(NotImplementedError, match="covariates"):
            est.fit(df, covariates=["x1"], **_DKW)

    def test_dvals_below_dL_raises(self):
        """User dvals at/below the reference d_L are rejected on both paths."""
        df = self._no_d0()
        est = ContinuousDiD(
            control_group="lowest_dose", treatment_type="discrete", dvals=[1.0, 2.0]
        )
        with pytest.raises(ValueError, match="reference dose"):
            est.fit(df, **_DKW)

    def test_continuous_no_mass_point_raises(self):
        """Continuous dose with a singleton minimum (no mass point) -> ValueError."""
        rng = np.random.default_rng(3)
        rows, uid = [], 0
        for d in np.linspace(1.0, 5.0, 80):  # all distinct -> singleton min
            base = rng.normal(0, 1)
            for p in (0, 1):
                rows.append((uid, p, base + 0.3 * p + rng.normal(0, 0.3), 1, float(d)))
            uid += 1
        df = pd.DataFrame(rows, columns=["unit", "period", "outcome", "first_treat", "dose"])
        est = ContinuousDiD(control_group="lowest_dose", treatment_type="continuous", degree=2)
        with pytest.raises(ValueError, match="mass point"):
            est.fit(
                df,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                dose="dose",
            )

    def test_continuous_one_dose_above_warns(self):
        """Exactly one modelled dose above d_L: warn + valid ATT level; the slope
        is not identified, so ACRT(d) and overall ACRT are withheld (M3;
        REGISTRY ContinuousDiD Deviation #16)."""
        rng = np.random.default_rng(4)
        rows, uid = [], 0
        for d in [1.0] * 40 + [2.0] * 40:  # mass point at 1, one dose above
            base = rng.normal(0, 1)
            for p in (0, 1):
                y = base + 0.3 * p + (0.8 * (d - 1.0) if p >= 1 else 0.0) + rng.normal(0, 0.3)
                rows.append((uid, p, y, 1, d))
            uid += 1
        df = pd.DataFrame(rows, columns=["unit", "period", "outcome", "first_treat", "dose"])
        est = ContinuousDiD(control_group="lowest_dose", treatment_type="continuous", degree=2)
        with pytest.warns(UserWarning, match="single dose"):
            res = est.fit(
                df,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                dose="dose",
            )
        assert np.all(np.isfinite(res.dose_response_att.se))
        assert np.all(np.isnan(res.dose_response_acrt.effects))
        assert np.isnan(res.overall_acrt) and np.isnan(res.overall_acrt_se)

    def test_threshold_boundary_no_phantom_level(self):
        """A unit at d_L + 5e-10 clusters into the control group (no phantom level)."""
        df = self._no_d0()  # doses {1, 2, 4}, d_L = 1
        extra = df[df["unit"] == df["unit"].iloc[0]].copy()
        extra["unit"] = int(df["unit"].max()) + 1
        extra["dose"] = 1.0 + 5e-10  # within SATURATED_TOL of d_L
        df = pd.concat([df, extra], ignore_index=True)
        res = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(df, **_DKW)
        # No spurious level at ~1.0; modelled grid is exactly {2, 4}.
        assert np.allclose(res.dose_response_att.dose_grid, [2.0, 4.0])

    def test_metadata_and_summary(self):
        df = self._no_d0()
        res = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(df, **_DKW)
        assert res.reference_dose == 1.0
        assert res.n_control_units == 40  # the d_L group (n_per=40)
        assert res.n_treated_units == 80  # doses 2 and 4, 40 each
        assert res.control_group == "lowest_dose"
        s = res.summary()
        assert "Reference dose" in s and "lowest_dose" in s

    def test_reference_dose_none_on_other_paths(self):
        """reference_dose is None for never/not-yet-treated (byte-stable metadata)."""
        df = _discrete_panel({1.0: 0.5, 2.0: 1.5}, n_control=40)
        res = ContinuousDiD(control_group="never_treated", treatment_type="discrete").fit(
            df, **_DKW
        )
        assert res.reference_dose is None

    def test_reworded_not_yet_treated_error_points_at_lowest_dose(self):
        """The no-D=0 not_yet_treated error still raises and points at lowest_dose (L5)."""
        df = self._no_d0()
        est = ContinuousDiD(control_group="not_yet_treated", treatment_type="discrete")
        with pytest.raises(ValueError, match="lowest_dose"):
            est.fit(df, **_DKW)

    def test_event_study_lowest_dose(self):
        """Event-study aggregation composes with lowest_dose (the ES IF swaps control)."""
        df = _discrete_panel(
            {1.0: 0.5, 2.0: 1.5}, n_control=0, cohorts=(2,), n_periods=4, noise=0.0, seed=6
        )
        res = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(
            df, "outcome", "unit", "period", "first_treat", "dose"
        )
        es = res.aggregate("event_study").to_dataframe()
        # Pre-period event bins (e < 0) difference out to ~0 (both groups untreated).
        pre = es[es["event_time"] < 0]
        assert len(pre) > 0 and (pre["att"].abs() < 1e-9).all()

    def test_survey_zeroed_dL_group_raises(self):
        """A survey design zeroing the entire d_L reference group fails closed."""
        from diff_diff import SurveyDesign

        df = self._no_d0()  # doses {1, 2, 4}, d_L = 1
        # Zero the survey weight of every d_L unit -> no reference group remains.
        df["wt"] = np.where(np.abs(df["dose"] - 1.0) <= 1e-9, 0.0, 1.0)
        est = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete")
        with pytest.raises(ValueError, match="positive-weight unit"):
            est.fit(df, survey_design=SurveyDesign(weights="wt"), **_DKW)

    def test_survey_effective_singleton_dL_raises(self):
        """Survey weights leaving only ONE positive-weight d_L unit fail closed.

        The raw >= 2 guard runs before weighting; a subpopulation keeping a
        single positive-weight d_L unit gives zero reference-side variance
        (its ee_control = w*(dY - mu_0) = 0), so require >= 2 effective units.
        """
        from diff_diff import SurveyDesign

        df = self._no_d0()  # doses {1, 2, 4}, d_L = 1, >= 2 raw units at d_L
        is_dL = np.abs(df["dose"] - 1.0) <= 1e-9
        keep = sorted(df.loc[is_dL, "unit"].unique())[0]  # keep exactly one d_L unit
        df["wt"] = np.where(is_dL & (df["unit"] != keep), 0.0, 1.0)
        est = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete")
        with pytest.raises(ValueError, match="positive-weight unit"):
            est.fit(df, survey_design=SurveyDesign(weights="wt"), **_DKW)

    def test_idempotent_refit(self):
        """fit() does not mutate config; clone + refit reproduces the fit."""
        df = self._no_d0()
        est = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete")
        cfg = est.get_params()
        r1 = est.fit(df, **_DKW)
        assert est.get_params() == cfg  # config unchanged by fit
        r2 = est.fit(df, **_DKW)
        np.testing.assert_allclose(r1.dose_response_att.effects, r2.dose_response_att.effects)


class TestSummaryAlphaContract:
    """summary(alpha=...) never recomputes stored inference (M-146 family-wide)."""

    @pytest.fixture
    def alpha_fitted(self):
        data = generate_continuous_did_data(n_units=100, n_periods=3, seed=42, noise_sd=0.1)
        return ContinuousDiD(n_bootstrap=49, seed=42).fit(
            data, "outcome", "unit", "period", "first_treat", "dose"
        )

    @pytest.mark.parametrize("bad_alpha", [0.10, 0.0])
    def test_summary_rejects_non_fit_alpha(self, alpha_fitted, bad_alpha):
        with pytest.raises(ValueError, match="never recomputes") as exc:
            alpha_fitted.summary(alpha=bad_alpha)
        msg = str(exc.value)
        assert "re-fit with the desired alpha" in msg
        assert "bootstrap percentile" not in msg

    def test_summary_accepts_fit_alpha(self, alpha_fitted):
        assert alpha_fitted.summary(alpha=alpha_fitted.alpha) == alpha_fitted.summary()


# =============================================================================
# Unidentified control-side variance (REGISTRY ContinuousDiD Deviation #11)
# =============================================================================

_CV_KW = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat", dose="dose")
_CV_MSG = "control-side variance is not identified"


def _cv_panel(
    n_never,
    cohorts=(3, 5),
    n_per=30,
    periods=range(1, 7),
    seed=0,
    dose="continuous",
    psu_layout=None,
    census=False,
):
    """Staggered panel with ``n_never`` never-treated units and survey columns.

    ``psu_layout="one"`` puts every never-treated unit in PSU 0, ``"two"``
    splits them over PSUs 0 and 1; each treated unit is its own PSU.
    Never-treated units form stratum 0, cohorts strata 1, 2, ... ``census``
    moves half of the first cohort into stratum 0 under PSU 100 (so stratum 0
    has two PSUs) and sets fpc = 2 there, 1000 elsewhere.
    """
    rng = np.random.default_rng(seed)
    rows = []
    uid = 0
    groups = [(0, n_never, 0)] + [(g, n_per, k + 1) for k, g in enumerate(cohorts)]
    for g, n, stratum in groups:
        for i in range(n):
            if g == 0:
                d = 0.0
                psu = 0 if psu_layout != "two" else i % 2
            else:
                d = rng.uniform(0.5, 2.0) if dose == "continuous" else float(rng.integers(1, 4))
                psu = 1000 + uid
            st = stratum
            if census and g == cohorts[0] and i < n // 2:
                st, psu = 0, 100
            alpha = rng.normal()
            x = d + rng.normal(0, 0.5)
            w = rng.uniform(0.5, 1.5)
            for t in periods:
                on = g > 0 and t >= g
                y = alpha + 0.5 * t + 0.3 * x + (2.0 * d if on else 0.0) + rng.normal()
                rows.append((uid, t, g, d, y, x, w, psu, st))
            uid += 1
    df = pd.DataFrame(
        rows,
        columns=["unit", "period", "first_treat", "dose", "outcome", "x", "w", "psu", "stratum"],
    )
    if census:
        df["fpc"] = np.where(df["stratum"] == 0, 2.0, 1000.0)
    return df


def _cv_fit(data, survey_design=None, covariates=None, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = ContinuousDiD(**kw).fit(
            data, **_CV_KW, survey_design=survey_design, covariates=covariates
        )
    msgs = [str(w.message) for w in caught if _CV_MSG in str(w.message)]
    return res, msgs


def _withheld(row):
    """Assert one DoseResponseCurve / event-study row carries NaN inference."""
    assert np.isnan(row.se)
    assert_nan_inference(
        {
            "se": row.se,
            "t_stat": row.t_stat,
            "p_value": row.p_value,
            "conf_int": (row.conf_int_lower, row.conf_int_upper),
        }
    )


def _all_withheld(df):
    for row in df.itertuples():
        _withheld(row)


def _all_finite(df):
    assert np.all(np.isfinite(df["se"])) and np.all(df["se"] > 0), df


def _es(res):
    return res.aggregate("event_study").to_dataframe().set_index("event_time")


class TestControlVarianceUnidentified:
    """A cell whose control-side score is forced to zero (one positive-weight
    control, a control the covariate regression fits exactly, or all controls
    in one PSU) carries no control-side variance in the IF or the multiplier
    bootstrap: its exposed targets get NaN inference, point estimates stay."""

    def _assert_overall_att_withheld(self, res):
        assert np.isfinite(res.att)
        assert_nan_inference(
            {
                "se": res.se,
                "t_stat": res.t_stat,
                "p_value": res.p_value,
                "conf_int": res.conf_int,
            }
        )
        assert np.isnan(res.se)

    def _assert_overall_acrt(self, res, withheld):
        assert np.isfinite(res.overall_acrt)
        if withheld:
            assert np.isnan(res.overall_acrt_se)
            assert np.isnan(res.overall_acrt_p_value)
            assert np.all(np.isnan(res.overall_acrt_conf_int))
        else:
            assert np.isfinite(res.overall_acrt_se) and res.overall_acrt_se > 0

    def _assert_same_points(self, a, b):
        np.testing.assert_allclose(a.att, b.att, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.overall_acrt, b.overall_acrt, rtol=0, atol=1e-12)
        for name in ("dose_response_att", "dose_response_acrt"):
            np.testing.assert_allclose(
                getattr(a, name).effects, getattr(b, name).effects, rtol=0, atol=1e-12
            )
        np.testing.assert_allclose(_es(a)["att"], _es(b)["att"], rtol=0, atol=1e-12)

    def test_never_treated_singleton(self, ci_params):
        data = _cv_panel(n_never=1)
        res, msgs = _cv_fit(data)
        assert len(msgs) == 1
        self._assert_overall_att_withheld(res)
        _all_withheld(res.dose_response_att.to_dataframe())
        self._assert_overall_acrt(res, withheld=False)
        _all_finite(res.dose_response_acrt.to_dataframe())
        _all_withheld(_es(res))
        # Point estimates are the plain contrasts: att_glob = mean_T dY - dY_ctrl.
        wide = data.pivot(index="unit", columns="period", values="outcome")
        ft = data.groupby("unit")["first_treat"].first()
        for (g, t), cell in res.group_time_effects.items():
            base = g - 1 if t >= g else t - 1
            dy = wide[t] - wide[base]
            expect = dy[ft == g].mean() - dy[ft == 0].mean()
            np.testing.assert_allclose(cell["att_glob"], expect, rtol=0, atol=1e-10)

        boot, bmsgs = _cv_fit(data, n_bootstrap=ci_params.bootstrap(99), seed=3)
        assert len(bmsgs) == 1
        self._assert_overall_att_withheld(boot)
        _all_withheld(boot.dose_response_att.to_dataframe())
        self._assert_overall_acrt(boot, withheld=False)
        _all_finite(boot.dose_response_acrt.to_dataframe())
        _all_withheld(_es(boot))
        self._assert_same_points(res, boot)

    def test_selective_event_study_masking(self, ci_params):
        data = _cv_panel(n_never=1)
        kw = dict(control_group="not_yet_treated")
        res, msgs = _cv_fit(data, **kw)
        flagged = {
            gt
            for gt, c in res.group_time_effects.items()
            if res._aggregation_kit.bookkeeping["gt_es_payload"]
            .get(gt, {})
            .get("control_variance_unidentified", False)
        }
        assert flagged == {(3, 5), (3, 6), (5, 3), (5, 4), (5, 5), (5, 6)}
        assert len(msgs) == 1
        assert "(5, 3)" in msgs[0] and "(3, 3)" not in msgs[0] and "(5, 2)" not in msgs[0]
        boot, _ = _cv_fit(data, n_bootstrap=ci_params.bootstrap(99), seed=3, **kw)
        for r in (res, boot):
            es = _es(r)
            assert np.isfinite(es.loc[-3, "se"]) and es.loc[-3, "se"] > 0
            _all_withheld(es.drop(index=-3))
            self._assert_overall_att_withheld(r)
        self._assert_same_points(res, boot)

    def test_universal_nyt_singleton_leads(self, ci_params):
        data = _cv_panel(n_never=1, periods=range(1, 8))
        kw = dict(control_group="not_yet_treated", base_period="universal")
        res, msgs = _cv_fit(data, **kw)
        assert len(msgs) == 1
        assert "(3, 2)" not in msgs[0] and "(5, 4)" not in msgs[0]
        es = _es(res)
        _withheld(es.loc[[-3]].itertuples().__next__())
        assert es.loc[-1, "is_reference"]
        self._assert_overall_acrt(res, withheld=False)
        boot, _ = _cv_fit(data, n_bootstrap=ci_params.bootstrap(99), seed=3, **kw)
        _withheld(_es(boot).loc[[-3]].itertuples().__next__())
        self._assert_overall_acrt(boot, withheld=False)

    def test_two_controls_keep_inference(self):
        res, msgs = _cv_fit(_cv_panel(n_never=2))
        assert msgs == []
        assert np.isfinite(res.se) and res.se > 0
        _all_finite(res.dose_response_att.to_dataframe())
        _all_finite(res.dose_response_acrt.to_dataframe())
        _all_finite(_es(res))

    def test_discrete_acrt_exposure(self, ci_params):
        data = _cv_panel(n_never=1, dose="discrete")
        kw = dict(treatment_type="discrete")
        res, msgs = _cv_fit(data, **kw)
        boot, _ = _cv_fit(data, n_bootstrap=ci_params.bootstrap(99), seed=3, **kw)
        assert len(msgs) == 1
        for r in (res, boot):
            self._assert_overall_att_withheld(r)
            _all_withheld(r.dose_response_att.to_dataframe())
            acrt = r.dose_response_acrt.to_dataframe()
            assert list(acrt["dose"]) == [1.0, 2.0, 3.0]
            _withheld(acrt.iloc[[0]].itertuples().__next__())
            _all_finite(acrt.iloc[1:])
            self._assert_overall_acrt(r, withheld=True)
        self._assert_same_points(res, boot)

    def test_discrete_dvals_near_d1(self):
        from diff_diff.continuous_did_bspline import SATURATED_TOL

        data = _cv_panel(n_never=1, dose="discrete")
        dvals = np.array([1.0 + SATURATED_TOL / 2, 2.0, 3.0])
        res, _ = _cv_fit(data, treatment_type="discrete", dvals=dvals)
        acrt = res.dose_response_acrt.to_dataframe()
        _withheld(acrt.iloc[[0]].itertuples().__next__())
        _all_finite(acrt.iloc[1:])

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_covariates_saturated_control_regression(self, method, ci_params):
        data = _cv_panel(n_never=2)
        res, msgs = _cv_fit(data, covariates=["x"], estimation_method=method)
        boot, _ = _cv_fit(
            data,
            covariates=["x"],
            estimation_method=method,
            n_bootstrap=ci_params.bootstrap(99),
            seed=3,
        )
        assert len(msgs) == 1
        for r in (res, boot):
            self._assert_overall_att_withheld(r)
            _all_withheld(r.dose_response_att.to_dataframe())
            # The slopes do not use the controls (Note #19).
            _all_finite(r.dose_response_acrt.to_dataframe())
            self._assert_overall_acrt(r, withheld=False)
            _all_withheld(_es(r))
        self._assert_same_points(res, boot)
        ok, ok_msgs = _cv_fit(_cv_panel(n_never=4), covariates=["x"], estimation_method=method)
        assert ok_msgs == []
        assert np.isfinite(ok.se) and ok.se > 0

    @pytest.mark.parametrize(
        "ctrl_x, flagged",
        [
            ([0.0, 0.0, 1.0], True),  # the x=1 control has a covariate profile alone
            ([0.0, 0.0, 1.0, 1.0], False),
            ([1e8, 1e8, 2e8], True),  # scale-stable leverage
        ],
    )
    def test_covariate_leverage_profiles(self, ctrl_x, flagged):
        data = _cv_panel(n_never=len(ctrl_x))
        never = sorted(data.loc[data["first_treat"] == 0, "unit"].unique())
        for u, xv in zip(never, ctrl_x):
            data.loc[data["unit"] == u, "x"] = xv
        treated_x = ctrl_x[-1]
        data.loc[data["first_treat"] > 0, "x"] = treated_x
        res, msgs = _cv_fit(data, covariates=["x"], estimation_method="reg")
        assert bool(msgs) is flagged
        assert bool(np.isnan(res.se)) is flagged

    def test_covariate_leverage_on_kept_columns(self):
        """A constant covariate is dropped by solve_ols; leverage is measured on
        the columns kept, so three generic controls are not flagged."""
        data = _cv_panel(n_never=3)
        data["c"] = 1.0
        res, msgs = _cv_fit(data, covariates=["x", "c"], estimation_method="reg")
        assert msgs == []
        assert np.isfinite(res.se) and res.se > 0

    def test_survey_domain_single_positive_weight_control(self):
        from diff_diff import SurveyDesign

        data = _cv_panel(n_never=20)
        keep_never = data.loc[data["first_treat"] == 0, "unit"].min()
        mask = (data["first_treat"] > 0) | (data["unit"] == keep_never)
        sd, sub = SurveyDesign(weights="w").subpopulation(data, mask)
        res, msgs = _cv_fit(sub, survey_design=sd)
        assert len(msgs) == 1
        self._assert_overall_att_withheld(res)
        _all_withheld(res.dose_response_att.to_dataframe())
        _all_withheld(_es(res))
        self._assert_overall_acrt(res, withheld=False)

    def test_replicate_weights_singleton(self):
        from diff_diff import SurveyDesign

        data = _cv_panel(n_never=20)
        units = np.sort(data["unit"].unique())
        rep_cols = []
        n_rep = 10
        for r in range(n_rep):
            drop = units[r::n_rep]
            col = f"rep_{r}"
            data[col] = np.where(data["unit"].isin(drop), 0.0, data["w"] * n_rep / (n_rep - 1))
            rep_cols.append(col)
        keep_never = data.loc[data["first_treat"] == 0, "unit"].min()
        mask = (data["first_treat"] > 0) | (data["unit"] == keep_never)
        sd = SurveyDesign(weights="w", replicate_weights=rep_cols, replicate_method="JK1")
        sd, sub = sd.subpopulation(data, mask)
        res, msgs = _cv_fit(sub, survey_design=sd)
        assert len(msgs) == 1
        self._assert_overall_att_withheld(res)
        _all_withheld(res.dose_response_att.to_dataframe())
        _all_withheld(_es(res))

    @pytest.mark.parametrize("block", [None, 1])
    @pytest.mark.parametrize("combined", [True, False])
    def test_replicate_single_cluster_controls(self, combined, block, monkeypatch):
        """Two controls that every JK1 replicate keeps or drops together: their
        centered scores cancel in each replicate, so the replicate SE carries no
        control-side variance. Split across clusters, they keep inference."""
        from diff_diff import SurveyDesign

        def panel(ctrl_clusters):
            rows = []
            spec = [(0, -1.0, ctrl_clusters[0]), (0, 1.0, ctrl_clusters[1])]
            spec += [(2, 0.0, 1)] * 3 + [(2, 2.0, 2)] * 3
            for u, (g, chg, cl) in enumerate(spec):
                for t in (1, 2):
                    y = chg if t == 2 else 0.0
                    rows.append((u, t, g, 1.0 if g else 0.0, y, 1.0, cl))
            df = pd.DataFrame(
                rows, columns=["unit", "period", "first_treat", "dose", "outcome", "w", "cl"]
            )
            reps = []
            for j in range(4):
                col = f"r{j}"
                # Combined columns carry w_r = w * 4/3; non-combined, the factor.
                kept = 4 / 3 * (df["w"] if combined else 1.0)
                df[col] = np.where(df["cl"] == j, 0.0, kept)
                reps.append(col)
            sd = SurveyDesign(
                weights="w",
                replicate_weights=reps,
                replicate_method="JK1",
                combined_weights=combined,
            )
            return df, sd

        if block is not None:
            # One replicate column per block: the check walks every block.
            import diff_diff.continuous_did as cdmod

            monkeypatch.setattr(cdmod, "_REP_CHECK_BLOCK", block)
        df, sd = panel((0, 0))
        res, msgs = _cv_fit(df, survey_design=sd, treatment_type="discrete")
        assert len(msgs) == 1
        self._assert_overall_att_withheld(res)
        _all_withheld(res.dose_response_att.to_dataframe())
        df, sd = panel((0, 3))
        res, msgs = _cv_fit(df, survey_design=sd, treatment_type="discrete")
        assert msgs == []
        assert np.isfinite(res.se) and res.se > 0

    @pytest.mark.parametrize("last_scale", [1.0, 0.0])
    def test_replicate_difference_in_last_block(self, last_scale):
        """17 replicate columns: the first 16 (one full block) keep both
        controls together; only column 17, in the second block, separates
        them. At a positive scale it identifies the control variance; at scale
        0 it does not enter the variance and the cell is flagged."""
        import diff_diff.continuous_did as cdmod
        from diff_diff import SurveyDesign

        assert cdmod._REP_CHECK_BLOCK == 16
        rows = []
        spec = [(0, -1.0), (0, 1.0)] + [(2, 0.0)] * 3 + [(2, 2.0)] * 3
        for u, (g, chg) in enumerate(spec):
            for t in (1, 2):
                rows.append((u, t, g, 1.0 if g else 0.0, chg if t == 2 else 0.0, 1.0))
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "w"])
        reps = []
        for j in range(16):
            dropped = 2 + j % 6  # a treated unit; both controls stay at 1.2
            df[f"r{j}"] = np.where(df["unit"] == dropped, 0.0, 1.2)
            reps.append(f"r{j}")
        df["r16"] = np.where(df["unit"] == 0, 0.0, 1.2)
        reps.append("r16")
        sd = SurveyDesign(
            weights="w",
            replicate_weights=reps,
            replicate_method="JK1",
            replicate_rscales=[1.0] * 16 + [last_scale],
        )
        res, msgs = _cv_fit(df, survey_design=sd, treatment_type="discrete")
        assert res.att == pytest.approx(1.0)
        if last_scale > 0:
            assert msgs == []
            assert np.isfinite(res.se) and res.se > 0
        else:
            assert len(msgs) == 1 and "(2, 2)" in msgs[0]
            self._assert_overall_att_withheld(res)

    @pytest.mark.parametrize("singleton_last", [True, False])
    def test_jkn_singleton_replicate_stratum_ignored(self, singleton_last):
        """Default JKn weights a replicate stratum by (n_h - 1) / n_h, which is
        0 for a one-column stratum. A column that separates the controls but
        sits alone in its stratum adds no variance, so the cell is flagged; in
        a two-column stratum it identifies the control variance."""
        from diff_diff import SurveyDesign

        spec = [(0, -1.0), (0, 1.0)] + [(2, 5.0)] * 3 + [(2, 7.0)] * 3
        block = np.array([0, 0, 1, 1, 1, 2, 2, 2])
        rows = []
        for u, (g, chg) in enumerate(spec):
            for t in (1, 2):
                rows.append((u, t, g, 1.0 if g else 0.0, chg if t == 2 else 0.0, 1.0))
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "w"])
        b = block[df["unit"].to_numpy()]
        df["r0"] = np.choose(b, [1.0, 0.0, 2.0])
        df["r1"] = np.choose(b, [1.0, 2.0, 0.0])
        df["r2"] = np.where(df["unit"] == 0, 0.0, np.where(df["unit"] == 1, 2.0, 1.0))
        sd = SurveyDesign(
            weights="w",
            replicate_weights=["r0", "r1", "r2"],
            replicate_method="JKn",
            replicate_strata=[0, 0, 1] if singleton_last else [0, 1, 1],
            mse=True,
        )
        res, msgs = _cv_fit(df, survey_design=sd, treatment_type="discrete")
        assert res.att == pytest.approx(6.0)
        if singleton_last:
            assert len(msgs) == 1 and "(2, 2)" in msgs[0]
            self._assert_overall_att_withheld(res)
            _all_withheld(res.dose_response_att.to_dataframe())
            _all_withheld(_es(res))
        else:
            assert msgs == []
            assert np.isfinite(res.se) and res.se > 0

    def test_zero_fpc_reaches_survey_validation(self):
        """An FPC below the sampled count is rejected by the survey variance
        code with its own message, not a division error in the census check."""
        from diff_diff import SurveyDesign

        df = _cv_panel(n_never=3)
        df["fpc"] = 0.0
        with pytest.raises(ValueError, match="FPC"):
            ContinuousDiD().fit(
                df,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=SurveyDesign(weights="w", fpc="fpc"),
            )

    def test_replicate_zero_scale_columns_ignored(self):
        """JK1 columns with scale 0 add nothing to the variance, so columns that
        separate the controls but carry scale 0 must not clear the flag."""
        from diff_diff import SurveyDesign

        rows = []
        spec = [(0, -1.0, 0), (0, 1.0, 0)] + [(2, 0.0, 1)] * 3 + [(2, 2.0, 2)] * 3
        for u, (g, chg, cl) in enumerate(spec):
            for t in (1, 2):
                rows.append((u, t, g, 1.0 if g else 0.0, chg if t == 2 else 0.0, 1.0, cl))
        df = pd.DataFrame(
            rows, columns=["unit", "period", "first_treat", "dose", "outcome", "w", "cl"]
        )
        reps = []
        for j in range(3):
            df[f"r{j}"] = np.where(df["cl"] == j, 0.0, 1.5)
            reps.append(f"r{j}")
        # Two zero-scale columns that each drop one control.
        for j, u in enumerate((0, 1)):
            df[f"z{j}"] = np.where(df["unit"] == u, 0.0, 1.0)
            reps.append(f"z{j}")
        sd = SurveyDesign(
            weights="w",
            replicate_weights=reps,
            replicate_method="JK1",
            replicate_rscales=[2 / 3, 2 / 3, 2 / 3, 0.0, 0.0],
        )
        res, msgs = _cv_fit(df, survey_design=sd, treatment_type="discrete")
        assert len(msgs) == 1 and "(2, 2)" in msgs[0]
        assert res.att == pytest.approx(1.0)
        self._assert_overall_att_withheld(res)
        _all_withheld(res.dose_response_att.to_dataframe())
        _all_withheld(_es(res))

    def test_single_control_psu(self, ci_params):
        from diff_diff import SurveyDesign

        sd = SurveyDesign(weights="w", psu="psu")
        one = _cv_panel(n_never=20, psu_layout="one")
        res, msgs = _cv_fit(one, survey_design=sd)
        boot, bmsgs = _cv_fit(one, survey_design=sd, n_bootstrap=ci_params.bootstrap(99), seed=3)
        assert len(msgs) == 1 and len(bmsgs) == 1
        for r in (res, boot):
            self._assert_overall_att_withheld(r)
            _all_withheld(r.dose_response_att.to_dataframe())
            _all_withheld(_es(r))
            self._assert_overall_acrt(r, withheld=False)
            _all_finite(r.dose_response_acrt.to_dataframe())
        two, two_msgs = _cv_fit(_cv_panel(n_never=20, psu_layout="two"), survey_design=sd)
        assert two_msgs == []
        assert np.isfinite(two.se) and two.se > 0
        _all_finite(_es(two))

    @pytest.mark.parametrize(
        "case, flagged",
        [
            ("certainty", False),
            ("remove", True),
            ("census", False),
            ("census_fpc10", True),
            ("certainty_single_unit", False),
            ("unstratified_census", False),
            ("unstratified_census_fpc10", True),
        ],
    )
    def test_known_zero_exemption(self, case, flagged):
        from diff_diff import SurveyDesign

        if case in ("certainty", "remove"):
            data = _cv_panel(n_never=20, psu_layout="one")
            sd = SurveyDesign(weights="w", strata="stratum", psu="psu", lonely_psu=case)
        elif case.startswith("census"):
            data = _cv_panel(n_never=20, psu_layout="one", census=True)
            if case == "census_fpc10":
                data.loc[data["stratum"] == 0, "fpc"] = 10.0
            sd = SurveyDesign(weights="w", strata="stratum", psu="psu", fpc="fpc")
        elif case == "certainty_single_unit":
            # No PSU column: units are the PSUs; the lone control is a
            # certainty singleton stratum.
            data = _cv_panel(n_never=1)
            sd = SurveyDesign(weights="w", strata="stratum", lonely_psu="certainty")
        else:
            data = _cv_panel(n_never=20)
            data["psu"] = np.where(data["first_treat"] == 0, 0, 1)
            data["fpc"] = 2.0 if case == "unstratified_census" else 10.0
            sd = SurveyDesign(weights="w", psu="psu", fpc="fpc")
        _, msgs = _cv_fit(data, survey_design=sd)
        assert bool(msgs) is flagged

    def test_lowest_dose_single_psu(self):
        from diff_diff import SurveyDesign

        def panel(n_dl):
            rng = np.random.default_rng(4)
            rows = []
            doses = [0.5] * n_dl + list(rng.uniform(1.0, 2.0, 30))
            for u, d in enumerate(doses):
                alpha = rng.normal()
                for t in range(1, 5):
                    y = alpha + 0.5 * t + (2.0 * d if t >= 3 else 0.0) + rng.normal()
                    rows.append((u, t, 3, d, y, 1.0, 0 if d == 0.5 else 100 + u))
            return pd.DataFrame(
                rows, columns=["unit", "period", "first_treat", "dose", "outcome", "w", "psu"]
            )

        sd = SurveyDesign(weights="w", psu="psu")
        res, msgs = _cv_fit(panel(3), survey_design=sd, control_group="lowest_dose")
        assert len(msgs) == 1
        self._assert_overall_att_withheld(res)
        with pytest.raises(ValueError, match="lowest-dose"):
            _cv_fit(panel(1), survey_design=sd, control_group="lowest_dose")

    def test_control_design_info(self):
        from diff_diff import SurveyDesign
        from diff_diff.continuous_did import _control_design_info

        assert _control_design_info(None) is None
        df = pd.DataFrame(
            {
                "w": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
                "st": [0, 0, 0, 1, 2, 2],
                "psu": [0, 0, 1, 2, 3, 4],
                "fpc": [2.0, 2.0, 2.0, 50.0, 50.0, 50.0],
                "r1": [1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                "r2": [0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            }
        )

        def info(**kw):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return _control_design_info(SurveyDesign(weights="w", **kw).resolve(df))

        # Stratum 0 counts the zero-weight unit's PSU 1: two PSUs, census.
        out = info(strata="st", psu="psu", fpc="fpc")
        np.testing.assert_array_equal(out["known_zero"], [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(out["psu"], df["psu"])
        # Stratum 1 is a singleton: exempt under certainty only.
        cert = info(strata="st", psu="psu", lonely_psu="certainty")
        np.testing.assert_array_equal(cert["known_zero"], [0, 0, 0, 1, 0, 0])
        rem = info(strata="st", psu="psu", lonely_psu="remove")
        assert not rem["known_zero"].any()
        # Unstratified: census needs n_psu >= 2 and n_psu / fpc >= 1.
        assert info(psu="psu", fpc=None)["known_zero"].sum() == 0
        df["fpc_u"] = 5.0
        assert info(psu="psu", fpc="fpc_u")["known_zero"].all()
        df["psu_one"] = 0
        df["fpc_one"] = 1.0
        assert not info(psu="psu_one", fpc="fpc_one")["known_zero"].any()
        # No PSU column: units are the PSUs.
        df["fpc_n"] = 6.0
        nopsu = info(fpc="fpc_n")
        assert nopsu["psu"] is None and nopsu["known_zero"].all()
        # Replicate designs: no PSU ids or exemptions; references to the
        # replicate weights and the mask of columns that enter the variance
        # (a zero-scale JK1 column, or one with no positive weight, does not).
        df["r3"] = 0.0
        rep = SurveyDesign(
            weights="w",
            replicate_weights=["r1", "r2", "r3"],
            replicate_method="JK1",
            replicate_rscales=[1.0, 0.0, 1.0],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rinfo = _control_design_info(rep.resolve(df))
        assert rinfo["psu"] is None and not rinfo["known_zero"].any()
        assert rinfo["rep_combined"] is True
        np.testing.assert_array_equal(rinfo["rep_active"], [True, False, False])
        np.testing.assert_allclose(rinfo["rep_weights"], df[["r1", "r2", "r3"]].to_numpy())

    def test_legacy_payload_without_flag(self):
        res, _ = _cv_fit(_cv_panel(n_never=1))
        _all_withheld(_es(res))
        for payload in res._aggregation_kit.bookkeeping["gt_es_payload"].values():
            payload.pop("control_variance_unidentified", None)
        es = _es(res)
        assert np.all(np.isfinite(es["se"]))

    def test_anticipation_warning_eligibility(self):
        data = _cv_panel(n_never=1)
        res, msgs = _cv_fit(data, control_group="not_yet_treated", anticipation=1)
        payload = res._aggregation_kit.bookkeeping["gt_es_payload"]
        # (5, 2) and (5, 3) are flagged but lie before the anticipation window
        # (e < -1): no returned target uses them, so the warning omits them.
        assert payload[(5, 2)]["control_variance_unidentified"]
        assert payload[(5, 3)]["control_variance_unidentified"]
        assert len(msgs) == 1
        assert "(5, 4)" in msgs[0]
        assert "(5, 2)" not in msgs[0] and "(5, 3)" not in msgs[0]

    def test_rank_deficient_bspline_exposes_acrt(self):
        from unittest.mock import patch

        import diff_diff.continuous_did as cd_mod

        real_root = cd_mod._bread_root

        # The dose solve dropped a direction: the root has fewer than K columns.
        with patch.object(cd_mod, "_bread_root", side_effect=lambda *a: real_root(*a)[:, :-1]):
            res, msgs = _cv_fit(_cv_panel(n_never=1))
        assert len(msgs) == 1
        self._assert_overall_att_withheld(res)
        _all_withheld(res.dose_response_acrt.to_dataframe())
        self._assert_overall_acrt(res, withheld=True)

    def test_no_post_cells_no_control_variance_warning(self):
        data = generate_continuous_did_data(n_units=50, n_periods=3, cohort_periods=[5], seed=42)
        never = sorted(data.loc[data["first_treat"] == 0, "unit"].unique())
        data = data[~data["unit"].isin(never[1:])]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ContinuousDiD().fit(data, "outcome", "unit", "period", "first_treat", "dose")
        msgs = [str(w.message) for w in caught]
        assert any("o post-treatment" in m for m in msgs)
        assert not any(_CV_MSG in m for m in msgs)


# =============================================================================
# Unidentified treated-side variance (REGISTRY ContinuousDiD Note #15)
# =============================================================================

_TV_MSG = "treated-side variance is not"


def _tv_panel(
    cohorts=((3, "one"),),
    n_per=20,
    n_never=20,
    periods=range(1, 6),
    seed=0,
    dose="continuous",
    level_one_psu=None,
    weights=None,
):
    """Staggered panel whose controls spread over five PSUs of ``n_never / 5``.

    Each cohort is ``(g, layout)``: ``"one"`` puts all its treated units in one
    PSU, ``"spread"`` gives each pair of units its own PSU. With
    ``dose="discrete"`` doses cycle over 1, 2, 3, and ``level_one_psu=d`` moves
    every treated unit at level ``d`` into one PSU. Controls are stratum 0 and
    cohort ``k`` stratum ``k + 1``. ``weights`` optionally maps a unit position
    within a cohort to its survey weight (default: uniform draws).
    """
    rng = np.random.default_rng(seed)
    rows = []
    uid = 0
    groups = [(0, n_never, "ctrl", 0)] + [
        (g, n_per, layout, k + 1) for k, (g, layout) in enumerate(cohorts)
    ]
    for g, n, layout, stratum in groups:
        for i in range(n):
            if g == 0:
                d, psu = 0.0, i % 5
            else:
                d = rng.uniform(0.5, 2.0) if dose == "continuous" else float(1 + i % 3)
                psu = 500 + 100 * stratum + (0 if layout == "one" else i // 2)
                if level_one_psu is not None and d == level_one_psu:
                    psu = 500 + 100 * stratum + 99
            w = rng.uniform(0.5, 1.5) if (weights is None or g == 0) else weights(i)
            alpha = rng.normal()
            for t in periods:
                on = g > 0 and t >= g
                y = alpha + 0.5 * t + (2.0 * d if on else 0.0) + rng.normal()
                rows.append((uid, t, g, d, y, w, psu, stratum))
            uid += 1
    return pd.DataFrame(
        rows,
        columns=["unit", "period", "first_treat", "dose", "outcome", "w", "psu", "stratum"],
    )


def _tv_fit(data, survey_design, rule_off=False, monkeypatch=None, **kw):
    """Fit and return the result and the treated-side warnings.

    ``rule_off`` replaces the treated-side rule with a no-op (the behaviour
    before the rule existed), for equality checks on unaffected targets.
    """
    if rule_off:
        monkeypatch.setattr(
            ContinuousDiD, "_treated_variance_rule", lambda self, *a, **k: (False, None, [])
        )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(**kw).fit(data, **_CV_KW, survey_design=survey_design)
    finally:
        if rule_off:
            monkeypatch.undo()
    msgs = [str(w.message) for w in caught if _TV_MSG in str(w.message)]
    return res, msgs


def _psu_design(**kw):
    from diff_diff import SurveyDesign

    return SurveyDesign(weights="w", psu="psu", **kw)


class TestTreatedVarianceUnidentified:
    """A cell whose positive-weight treated units all lie in one PSU or
    replicate cluster centers its treated scores within that sampling unit,
    so a shock it shares never reaches the variance: its targets get NaN
    inference, point estimates stay. On a discrete treatment the same holds
    for one dose level and the targets that load on it."""

    def _withheld_overall(self, res):
        assert np.isfinite(res.att)
        assert_nan_inference(
            {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
        )
        assert np.isfinite(res.overall_acrt)
        assert_nan_inference(
            {
                "se": res.overall_acrt_se,
                "t_stat": res.overall_acrt_t_stat,
                "p_value": res.overall_acrt_p_value,
                "conf_int": res.overall_acrt_conf_int,
            }
        )

    def test_cohort_in_one_psu(self, ci_params):
        data = _tv_panel()
        res, msgs = _tv_fit(data, _psu_design())
        boot, bmsgs = _tv_fit(data, _psu_design(), n_bootstrap=ci_params.bootstrap(99), seed=3)
        assert len(msgs) == 1 and len(bmsgs) == 1
        assert "(3, 3)" in msgs[0] and "(3, 5)" in msgs[0]
        for r in (res, boot):
            self._withheld_overall(r)
            assert np.all(np.isfinite(r.dose_response_att.effects))
            _all_withheld(r.dose_response_att.to_dataframe())
            _all_withheld(r.dose_response_acrt.to_dataframe())
            _all_withheld(_es(r))

    def test_universal_base_reference_bin(self):
        res, msgs = _tv_fit(_tv_panel(), _psu_design(), base_period="universal")
        assert len(msgs) == 1 and "(3, 2)" not in msgs[0]
        es = _es(res)
        assert es.loc[-1, "is_reference"]
        _all_withheld(es)

    def test_zero_weight_units_in_another_psu(self):
        from diff_diff import SurveyDesign

        data = _tv_panel(n_per=24)
        treated = data.loc[data["first_treat"] == 3, "unit"].unique()
        moved = data["unit"].isin(treated[:4])
        data.loc[moved, "psu"] = 999
        sd, sub = SurveyDesign(weights="w", psu="psu").subpopulation(data, ~moved)
        res, msgs = _tv_fit(sub, sd)
        assert len(msgs) == 1
        self._withheld_overall(res)

    def test_two_cohorts(self, monkeypatch):
        data = _tv_panel(cohorts=((3, "one"), (4, "spread")))
        res, msgs = _tv_fit(data, _psu_design())
        base, _ = _tv_fit(data, _psu_design(), rule_off=True, monkeypatch=monkeypatch)
        assert len(msgs) == 1 and "(3," in msgs[0] and "(4," not in msgs[0]
        self._withheld_overall(res)
        es, es0 = _es(res), _es(base)
        # e = -2 holds only cohort 4's cell; e = 2 only cohort 3's.
        assert np.isfinite(es.loc[-2, "se"]) and es.loc[-2, "se"] > 0
        assert es.loc[-2, "se"] == es0.loc[-2, "se"]
        _all_withheld(es.loc[[-1, 0, 1, 2]])

    def test_spread_cohort_unchanged(self, monkeypatch):
        data = _tv_panel(cohorts=((3, "spread"),))
        res, msgs = _tv_fit(data, _psu_design())
        base, _ = _tv_fit(data, _psu_design(), rule_off=True, monkeypatch=monkeypatch)
        assert msgs == []
        assert res.se == base.se and res.overall_acrt_se == base.overall_acrt_se
        for name in ("dose_response_att", "dose_response_acrt"):
            np.testing.assert_array_equal(getattr(res, name).se, getattr(base, name).se)
        np.testing.assert_array_equal(_es(res)["se"], _es(base)["se"])

    def test_discrete_level_in_one_psu(self, ci_params, monkeypatch):
        data = _tv_panel(cohorts=((3, "spread"),), n_per=30, dose="discrete", level_one_psu=2.0)
        sd = _psu_design()
        res, msgs = _tv_fit(data, sd, treatment_type="discrete")
        boot, bmsgs = _tv_fit(
            data, sd, treatment_type="discrete", n_bootstrap=ci_params.bootstrap(99), seed=3
        )
        base, _ = _tv_fit(
            data, sd, rule_off=True, monkeypatch=monkeypatch, treatment_type="discrete"
        )
        assert len(msgs) == 1 and len(bmsgs) == 1
        assert "cohort 3: dose [2.0]" in msgs[0]
        for r in (res, boot):
            att = r.dose_response_att.to_dataframe().set_index("dose")
            acrt = r.dose_response_acrt.to_dataframe().set_index("dose")
            # beta_2 enters ATT(2), ACRT(2) = beta_2 - beta_1 and ACRT(3) = beta_3 - beta_2.
            _all_withheld(att.loc[[2.0]])
            _all_withheld(acrt.loc[[2.0, 3.0]])
            _all_finite(att.loc[[1.0, 3.0]])
            _all_finite(acrt.loc[[1.0]])
            # Unequal level shares: the overall ACRT loads on beta_2.
            assert np.isnan(r.overall_acrt_se)
            # The overall ATT and the event study keep their (identified) SEs.
            assert np.isfinite(r.se) and r.se > 0
            _all_finite(_es(r))
        np.testing.assert_array_equal(res.se, base.se)
        np.testing.assert_array_equal(_es(res)["se"], _es(base)["se"])
        att, att0 = (x.dose_response_att.to_dataframe().set_index("dose") for x in (res, base))
        np.testing.assert_array_equal(att.loc[[1.0, 3.0], "se"], att0.loc[[1.0, 3.0], "se"])

    def test_discrete_overall_acrt_cancels(self, monkeypatch):
        # Levels 1 and 2 carry the same weighted mass (the same weights in a
        # different order), so the overall ACRT's loading on beta_1,
        # share_1 - share_2, cancels; only a rounding residue can remain.
        ws = [0.3, 0.7, 1.1, 1.9, 0.45, 1.35, 0.8, 1.6, 0.55, 1.25]
        order = {1.0: ws, 2.0: ws[::-1], 3.0: [1.0] * len(ws)}

        def weights(i):
            return order[float(1 + i % 3)][i // 3]

        data = _tv_panel(
            cohorts=((3, "spread"),),
            n_per=30,
            dose="discrete",
            level_one_psu=1.0,
            weights=weights,
        )
        sd = _psu_design()
        res, msgs = _tv_fit(data, sd, treatment_type="discrete")
        base, _ = _tv_fit(
            data, sd, rule_off=True, monkeypatch=monkeypatch, treatment_type="discrete"
        )
        assert len(msgs) == 1 and "cohort 3: dose [1.0]" in msgs[0]
        acrt = res.dose_response_acrt.to_dataframe().set_index("dose")
        _all_withheld(acrt.loc[[1.0, 2.0]])
        assert np.isfinite(res.overall_acrt_se) and res.overall_acrt_se == base.overall_acrt_se

    def test_flagged_level_no_returned_target(self):
        # Level 1 is flagged but cancels in the overall ACRT, and the grid
        # holds only dose 3, whose ATT and ACRT do not load on beta_1.
        ws = [0.3, 0.7, 1.1, 1.9, 0.45, 1.35, 0.8, 1.6, 0.55, 1.25]
        order = {1.0: ws, 2.0: ws[::-1], 3.0: [1.0] * len(ws)}
        data = _tv_panel(
            cohorts=((3, "spread"),),
            n_per=30,
            dose="discrete",
            level_one_psu=1.0,
            weights=lambda i: order[float(1 + i % 3)][i // 3],
        )
        res, msgs = _tv_fit(data, _psu_design(), treatment_type="discrete", dvals=np.array([3.0]))
        assert msgs == []
        assert np.all(np.isfinite(res.dose_response_att.se))
        assert np.all(np.isfinite(res.dose_response_acrt.se))
        assert np.isfinite(res.overall_acrt_se)

    def test_warning_names_only_exposing_levels(self):
        # Levels 1 and 3 each sit in one PSU; with dvals=[3] and level 1's
        # overall-ACRT loading cancelled, only level 3 withholds anything.
        ws = [0.3, 0.7, 1.1, 1.9, 0.45, 1.35, 0.8, 1.6, 0.55, 1.25]
        order = {1.0: ws, 2.0: ws[::-1], 3.0: [1.0] * len(ws)}
        data = _tv_panel(
            cohorts=((3, "spread"),),
            n_per=30,
            dose="discrete",
            level_one_psu=1.0,
            weights=lambda i: order[float(1 + i % 3)][i // 3],
        )
        data.loc[(data["first_treat"] == 3) & (data["dose"] == 3.0), "psu"] = 777
        res, msgs = _tv_fit(data, _psu_design(), treatment_type="discrete", dvals=np.array([3.0]))
        assert len(msgs) == 1 and "cohort 3: dose [3.0]" in msgs[0]
        assert np.all(np.isnan(res.dose_response_att.se))
        assert np.isnan(res.overall_acrt_se)
        assert np.isfinite(res.se) and res.se > 0

    def test_single_unit_level_keeps_se(self):
        data = _tv_panel(cohorts=((3, "spread"),), n_per=30, dose="discrete")
        lone = (
            data["unit"]
            == data.loc[(data["first_treat"] == 3) & (data["dose"] == 3.0), "unit"].min()
        )
        others = (data["first_treat"] == 3) & (data["dose"] == 3.0) & ~lone
        data = data.loc[~others]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(treatment_type="discrete").fit(
                data, **_CV_KW, survey_design=_psu_design()
            )
        text = " ".join(str(w.message) for w in caught)
        assert _TV_MSG not in text
        assert "fits a treated unit exactly" in text
        assert np.all(np.isfinite(res.dose_response_att.se))

    @pytest.mark.parametrize("case, flagged", [("certainty", False), ("remove", True)])
    def test_singleton_stratum(self, case, flagged):
        from diff_diff import SurveyDesign

        sd = SurveyDesign(weights="w", strata="stratum", psu="psu", lonely_psu=case)
        _, msgs = _tv_fit(_tv_panel(), sd)
        assert bool(msgs) is flagged

    @pytest.mark.parametrize("fpc, flagged", [(2.0, False), (10.0, True)])
    def test_census_stratum(self, fpc, flagged):
        from diff_diff import SurveyDesign

        data = _tv_panel()
        # Half of the controls join the cohort's stratum under their own PSU,
        # so that stratum has two PSUs; fpc = 2 makes it a census.
        ctrl = data.loc[data["first_treat"] == 0, "unit"].unique()
        moved = data["unit"].isin(ctrl[::2])
        data.loc[moved, "stratum"] = 1
        data.loc[moved, "psu"] = 42
        data["fpc"] = np.where(data["stratum"] == 1, fpc, 1000.0)
        sd = SurveyDesign(weights="w", strata="stratum", psu="psu", fpc="fpc")
        _, msgs = _tv_fit(data, sd)
        assert bool(msgs) is flagged

    @pytest.mark.parametrize("together", [True, False])
    def test_replicate_cluster(self, together):
        from diff_diff import SurveyDesign

        data = _tv_panel()
        # JK1 over four clusters: controls in clusters 0-3, the cohort in
        # cluster 1 (every replicate keeps or drops it whole) or split 1 / 2.
        cl = np.where(data["first_treat"] == 0, data["psu"] % 4, 1)
        if not together:
            cl = np.where((data["first_treat"] == 3) & (data["unit"] % 2 == 0), 2, cl)
        reps = []
        for j in range(4):
            data[f"r{j}"] = np.where(cl == j, 0.0, 4 / 3 * data["w"])
            reps.append(f"r{j}")
        sd = SurveyDesign(weights="w", replicate_weights=reps, replicate_method="JK1")
        res, msgs = _tv_fit(data, sd)
        assert bool(msgs) is together
        assert bool(np.isnan(res.se)) is together

    def test_replicate_check_independent_of_unit_order(self):
        """Ratios 4/3 x (1 - 0.75e-9, 1, 1 + 0.75e-9) in one replicate: the
        middle one is within tolerance of both ends, the ends are not of each
        other. Swapping the labels of the middle and the lowest unit must not
        change the verdict (input contract IC-07)."""
        from diff_diff import SurveyDesign

        def panel(order):
            rows = []
            spec = [(0, c, cl) for c, cl in zip((-2.0, -1.0, 1.0, 2.0), (0, 2, 3, 3))]
            spec += [(2, float(k), 1) for k in range(3)]
            for u, (g, chg, cl) in enumerate(spec):
                for t in (1, 2):
                    rows.append((u, t, g, 1.0 if g else 0.0, chg if t == 2 else 0.0, cl))
            df = pd.DataFrame(
                rows, columns=["unit", "period", "first_treat", "dose", "outcome", "cl"]
            )
            df["w"] = 1.0
            jitter = dict(zip((4, 5, 6), order))
            for j in range(4):
                base = np.where(df["cl"] == j, 0.0, 4 / 3)
                if j == 0:
                    base = base * (1 + df["unit"].map(jitter).fillna(0.0) * 0.75e-9)
                df[f"r{j}"] = base
            sd = SurveyDesign(
                weights="w",
                replicate_weights=[f"r{j}" for j in range(4)],
                replicate_method="JK1",
                combined_weights=False,
            )
            return df, sd

        out = []
        for order in ((-1.0, 0.0, 1.0), (0.0, -1.0, 1.0)):
            df, sd = panel(order)
            res, msgs = _tv_fit(df, sd, treatment_type="discrete")
            out.append((bool(msgs), res.se))
        assert out[0][0] == out[1][0]
        np.testing.assert_array_equal(np.isnan(out[0][1]), np.isnan(out[1][1]))

    def test_cohort_and_level_warning_consistent(self):
        # Cohort 3 wholly in one PSU (cohort rule); cohort 4 spread except its
        # dose-2 units (level rule). The level clause must not claim that the
        # overall ATT keeps its SE, which the cohort rule withholds.
        data = _tv_panel(cohorts=((3, "one"), (4, "spread")), n_per=30, dose="discrete")
        mask = (data["first_treat"] == 4) & (data["dose"] == 2.0)
        data.loc[mask, "psu"] = 4242
        res, msgs = _tv_fit(data, _psu_design(), treatment_type="discrete")
        assert len(msgs) == 1
        assert "every positive-weight treated unit lies in one PSU" in msgs[0]
        assert "cohort 4: dose [2.0]" in msgs[0]
        assert "keep their standard errors" not in msgs[0]
        assert np.isnan(res.se)

    @staticmethod
    def _split_cohort_clusters():
        """The default panel with controls over clusters 0-3 and the cohort
        split over clusters 1 and 2 (identified: not flagged)."""
        data = _tv_panel()
        cl = np.where(data["first_treat"] == 0, data["psu"] % 4, 1)
        cl = np.where((data["first_treat"] == 3) & (data["unit"] % 2 == 0), 2, cl)
        return data, cl

    def test_replicate_check_rounding_allowance_in_ulps(self):
        """The allowance is 64 ulps (``np.spacing``) of the largest ratio:
        at 1.5, ratios 60 ulps apart share a cluster, 80 ulps apart do not."""
        from diff_diff.continuous_did import _shares_one_sampling_unit

        ulp = np.spacing(1.5)
        for gap, shared in ((60, True), (80, False)):
            rep = np.array([[1.5, 0.0], [1.5 + gap * ulp, 0.0], [0.0, 1.5]])
            design = {
                "psu": None,
                "rep_weights": rep,
                "rep_full_weights": np.ones(3),
                "rep_combined": False,
                "rep_active": np.array([True, True]),
            }
            assert _shares_one_sampling_unit(design, np.array([0, 1])) is shared

    def test_replicate_check_scale_free_jk1(self, monkeypatch):
        """Compressing the JK1 contrasts by 2**-41 and compensating through
        ``replicate_scale`` leaves the linear variance unchanged, so it must not flag
        the split cohort as one cluster."""
        from diff_diff import SurveyDesign

        ses = []
        for eps, scale in ((1.0, None), (2.0**-41, 2.0**82)):
            data, cl = self._split_cohort_clusters()
            reps = []
            for j in range(4):
                ratio = np.where(cl == j, 0.0, 4 / 3)
                data[f"r{j}"] = data["w"] * (1 + (ratio - 1) * eps)
                reps.append(f"r{j}")
            sd = SurveyDesign(
                weights="w",
                replicate_weights=reps,
                replicate_method="JK1",
                replicate_scale=scale,
            )
            res, msgs = _tv_fit(data, sd)
            assert msgs == []
            ses.append(res.se)
        assert np.isfinite(ses[0]) and ses[0] > 0
        # Compressed replicates take the derivative of the estimate, which is the linear
        # variance and not the jackknife's (Note #21). At 2**-41 they keep ~12
        # significant bits, so the compensated SE matches only to about 1e-3.
        _without_jackknife(monkeypatch)
        linear = _tv_fit(data, sd)[0].se
        assert linear != pytest.approx(ses[0], rel=1e-2)
        np.testing.assert_allclose(ses[1], linear, rtol=1e-2)

    def test_replicate_check_ignores_other_units_contrasts(self):
        """Treated contrasts of 2**-31 next to control contrasts of order 1:
        the treated units differ across clusters, so the split cohort is not
        one cluster, whatever the controls do."""
        from diff_diff import SurveyDesign

        data, cl = self._split_cohort_clusters()
        treated = (data["first_treat"] > 0).to_numpy()
        reps = []
        for j in range(4):
            ratio = np.where(cl == j, 0.0, 4 / 3)
            eps = np.where(treated, 2.0**-31, 1.0)
            data[f"r{j}"] = data["w"] * (1 + (ratio - 1) * eps)
            reps.append(f"r{j}")
        sd = SurveyDesign(weights="w", replicate_weights=reps, replicate_method="JK1")
        res, msgs = _tv_fit(data, sd)
        assert msgs == []
        assert np.isfinite(res.se) and res.se > 0

    def test_replicate_check_scale_free_fay(self, monkeypatch):
        """Fay weights ``1 +/- (1 - rho)`` on a balanced pattern: the variance
        factor 1 / (1 - rho)^2 compensates the contrast, so rho = 0.5 and
        rho = 1 - 2**-41 give the same linear SE and neither flags the split cohort."""
        from diff_diff import SurveyDesign

        hadamard = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
        ses = []
        for rho in (0.5, 1 - 2.0**-41):
            data, cl = self._split_cohort_clusters()
            reps = []
            for j in range(4):
                data[f"r{j}"] = data["w"] * (1 + (1 - rho) * hadamard[cl, j])
                reps.append(f"r{j}")
            sd = SurveyDesign(
                weights="w", replicate_weights=reps, replicate_method="Fay", fay_rho=rho
            )
            res, msgs = _tv_fit(data, sd)
            assert msgs == []
            ses.append(res.se)
        assert np.isfinite(ses[0]) and ses[0] > 0
        # Compressed replicates take the derivative of the estimate, which is the linear
        # variance and not the jackknife's (Note #21). At 2**-41 they keep ~12
        # significant bits, so the compensated SE matches only to about 1e-3.
        _without_jackknife(monkeypatch)
        linear = _tv_fit(data, sd)[0].se
        assert linear != pytest.approx(ses[0], rel=1e-2)
        np.testing.assert_allclose(ses[1], linear, rtol=1e-2)

    def test_discrete_level_replicate(self):
        from diff_diff import SurveyDesign

        data = _tv_panel(cohorts=((3, "spread"),), n_per=30, dose="discrete")
        cl = np.where(data["first_treat"] == 0, data["psu"] % 4, (data["unit"] // 3) % 3 + 1)
        cl = np.where((data["first_treat"] == 3) & (data["dose"] == 2.0), 3, cl)
        reps = []
        for j in range(4):
            data[f"r{j}"] = np.where(cl == j, 0.0, 4 / 3 * data["w"])
            reps.append(f"r{j}")
        sd = SurveyDesign(weights="w", replicate_weights=reps, replicate_method="JK1")
        res, msgs = _tv_fit(data, sd, treatment_type="discrete")
        assert len(msgs) == 1 and "dose [2.0]" in msgs[0]
        att = res.dose_response_att.to_dataframe().set_index("dose")
        _all_withheld(att.loc[[2.0]])
        _all_finite(att.loc[[1.0, 3.0]])
        assert np.isfinite(res.se) and res.se > 0

    def test_legacy_payload_without_flag(self):
        res, _ = _tv_fit(_tv_panel(), _psu_design())
        _all_withheld(_es(res))
        for payload in res._aggregation_kit.bookkeeping["gt_es_payload"].values():
            payload.pop("treated_variance_unidentified", None)
        assert np.all(np.isfinite(_es(res)["se"]))

    def test_no_survey_design_never_flags(self):
        data = _tv_panel()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD().fit(data, **_CV_KW)
        assert not any(_TV_MSG in str(w.message) for w in caught)
        assert np.isfinite(res.se) and res.se > 0


@pytest.fixture(scope="module")
def treated_psu_benchmark():
    """The #981 benchmark script as a module (skipped without benchmarks/)."""
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1] / "benchmarks/python/cdid_treated_psu_variance_repro.py"
    )
    if not path.exists():
        pytest.skip("benchmarks/python/cdid_treated_psu_variance_repro.py is not available")
    spec = importlib.util.spec_from_file_location("cdid_treated_psu_variance_repro", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.slow
class TestTreatedVarianceSimulation:
    """Monte Carlo arms of the benchmark (REGISTRY ContinuousDiD Note #15)."""

    def test_one_psu_always_withheld(self, treated_psu_benchmark):
        s = treated_psu_benchmark.run_arm("one_psu", n=50)
        assert s["n_nan"] == 50

    def test_spread_cohort_calibrated(self, treated_psu_benchmark):
        s = treated_psu_benchmark.run_arm("spread", n=200)
        assert s["n_nan"] == 0
        assert 0.85 <= s["ratio"] <= 1.15
        assert 0.90 <= s["coverage"] <= 0.98


# ---------------------------------------------------------------------------
# Dose support across cohorts (#982, REGISTRY ContinuousDiD Deviation #16)
# ---------------------------------------------------------------------------


def _ds_panel(ranges, n_per=40, n_never=40, seed=0, periods=(1, 2, 3), extra_cohorts=None):
    """Staggered panel; cohort g draws doses U(ranges[g])."""
    rng = np.random.default_rng(seed)
    rows = []
    uid = 0
    cohorts = dict(ranges)
    if extra_cohorts:
        cohorts.update(extra_cohorts)
    for g, (lo, hi) in cohorts.items():
        for _ in range(n_per):
            d = rng.uniform(lo, hi)
            a = rng.normal()
            for t in periods:
                eff = (1.0 + d**1.5) if t >= g else 0.0
                rows.append((uid, t, g, d, a + 0.5 * t + eff + rng.normal(0, 0.3)))
            uid += 1
    for _ in range(n_never):
        a = rng.normal()
        for t in periods:
            rows.append((uid, t, 0, 0.0, a + 0.5 * t + rng.normal(0, 0.3)))
        uid += 1
    df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])
    df["w"] = 1.0
    return df


def _ds_fit(data, rule_off=False, monkeypatch=None, survey_design=None, **kw):
    params = dict(degree=1, num_knots=0)
    params.update(kw)
    est = ContinuousDiD(**params)
    with contextlib.ExitStack() as stack:
        if rule_off:
            # Scoped to this fit: the caller's own patches stay in place.
            m = stack.enter_context(monkeypatch.context())
            m.setattr(
                ContinuousDiD,
                "_dose_support",
                lambda self, precomp, cw, dvals, ld: (
                    np.zeros(len(dvals), dtype=bool),
                    {"cohorts": {}, "common": None},
                ),
            )
            m.setattr(ContinuousDiD, "_clip_default_grid", lambda self, precomp, grid, *a: grid)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = est.fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=survey_design,
            )
    msgs = [str(x.message) for x in w if "not identified at doses outside" in str(x.message)]
    return res, msgs


def _curve_nan(curve, j):
    assert np.isnan(curve.effects[j]) and np.isnan(curve.se[j])
    assert np.isnan(curve.conf_int_lower[j]) and np.isnan(curve.conf_int_upper[j])
    row = curve.to_dataframe().iloc[j]
    assert_nan_inference(
        {
            "se": row["se"],
            "t_stat": row["t_stat"],
            "p_value": row["p_value"],
            "conf_int": (row["conf_int_lower"], row["conf_int_upper"]),
        }
    )


def _curve_equal(a, b, j_a, j_b):
    for f in ("effects", "se", "conf_int_lower", "conf_int_upper"):
        np.testing.assert_allclose(getattr(a, f)[j_a], getattr(b, f)[j_b], rtol=1e-12, atol=1e-12)


class TestDoseSupport:
    """ATT(d)/ACRT(d) are withheld at doses outside a contributing cohort's
    own dose range; the default grid stops at the cohorts' common range."""

    DISJOINT = {2: (1.0, 2.4), 3: (2.6, 4.0)}
    OVERLAP = {2: (1.0, 3.0), 3: (2.0, 4.0)}

    @staticmethod
    def _single_dose_panel(seed=0, n_per=40):
        """Cohort 2: every unit at dose 1.5. Cohort 3: doses U(1, 2)."""
        rng = np.random.default_rng(seed)
        rows = []
        uid = 0
        for g, doses in ((2, np.full(n_per, 1.5)), (3, rng.uniform(1.0, 2.0, n_per))):
            for d in doses:
                a = rng.normal()
                for t in (1, 2, 3):
                    rows.append((uid, t, g, d, a + 0.5 * t + (t >= g) * 2.0 * d + rng.normal()))
                uid += 1
        for _ in range(n_per):
            a = rng.normal()
            for t in (1, 2, 3):
                rows.append((uid, t, 0, 0.0, a + 0.5 * t + rng.normal()))
            uid += 1
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])
        df["w"] = 1.0
        return df

    @staticmethod
    def _single_msgs(dvals, data, **kw):
        params = dict(degree=1, num_knots=0)
        params.update(kw)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            survey_design = params.pop("survey_design", None)
            res = ContinuousDiD(dvals=dvals, **params).fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=survey_design,
            )
        return res, [str(x.message) for x in w if "single dose" in str(x.message)]

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_single_dose_cohort_slope_withheld(self, n_boot):
        """A contributing cohort with one dose has no identified slope: the
        aggregate ACRT(d) and overall ACRT are NaN with NaN inference; ATT(d)
        at the shared dose is kept (CGBS Assumption 2-MP; Deviation #16)."""
        data = self._single_dose_panel()
        res, msgs = self._single_msgs(np.array([1.5]), data, n_bootstrap=n_boot, seed=5)
        assert len(msgs) == 1 and "cohort 2 (dose 1.5)" in msgs[0]
        _curve_nan(res.dose_response_acrt, 0)
        assert_nan_inference(
            {
                "se": res.overall_acrt_se,
                "t_stat": res.overall_acrt_t_stat,
                "p_value": res.overall_acrt_p_value,
                "conf_int": res.overall_acrt_conf_int,
            }
        )
        assert np.isnan(res.overall_acrt)
        assert np.isfinite(res.dose_response_att.effects[0])
        assert np.isfinite(res.dose_response_att.se[0])
        assert np.isfinite(res.att) and np.isfinite(res.se)

    def test_single_dose_message_prints_the_exact_dose(self):
        """A dose of 1.5001 prints as 1.5001, not 1.5 (which would be withheld)."""
        data = self._single_dose_panel()
        data.loc[data["dose"] == 1.5, "dose"] = 1.5001
        _, msgs = self._single_msgs(np.array([1.5001]), data)
        assert len(msgs) == 1 and "cohort 2 (dose 1.5001)" in msgs[0]

    def test_single_dose_by_survey_weights(self):
        """Positive survey weights that leave cohort 2 one distinct dose
        trigger the same rule; with all weights positive it does not."""
        from diff_diff import SurveyDesign

        data = _ds_panel({2: (1.0, 2.0), 3: (1.0, 2.0)})
        c2 = data.loc[data["first_treat"] == 2, "unit"].unique()
        # Five cohort-2 units share dose 1.5 (enough to estimate the cells).
        data.loc[data["unit"].isin(c2[:5]), "dose"] = 1.5
        sd = SurveyDesign(weights="w")
        res0, msgs0 = self._single_msgs(np.array([1.5]), data, survey_design=sd)
        assert msgs0 == [] and np.isfinite(res0.overall_acrt)
        data.loc[data["unit"].isin(c2[5:]), "w"] = 0.0
        res, msgs = self._single_msgs(np.array([1.5]), data, survey_design=sd)
        assert len(msgs) == 1 and "cohort 2" in msgs[0]
        assert np.isnan(res.overall_acrt) and np.isnan(res.overall_acrt_se)
        _curve_nan(res.dose_response_acrt, 0)

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_offset_doses_same_decision(self, n_boot):
        """A large common offset with a tiny spread (doses 100.25 + 1e-7 d)
        keeps disjoint ranges disjoint and distinct doses distinct: the
        endpoint slack is a few ulps, not relative to the dose level."""

        def recode(d):
            return 100.25 + 1e-7 * d

        data = _ds_panel({2: (1.0, 2.4), 3: (2.6, 4.0)})
        pos = data["dose"] > 0
        data.loc[pos, "dose"] = recode(data.loc[pos, "dose"])
        dvals = recode(np.array([1.5, 3.3]))
        res, msgs = _ds_fit(data, dvals=dvals, n_bootstrap=n_boot, seed=3)
        assert len(msgs) == 1
        for j in range(2):
            _curve_nan(res.dose_response_att, j)
            _curve_nan(res.dose_response_acrt, j)
        res_d, msgs_d = _ds_fit(data, n_bootstrap=n_boot, seed=3)
        assert len(msgs_d) == 1
        assert np.all(np.isnan(res_d.dose_response_att.effects))
        # A narrow cohort with many distinct doses keeps its slope.
        one = _ds_panel({2: (1.0, 2.0)}, n_per=60)
        pos1 = one["dose"] > 0
        one.loc[pos1, "dose"] = recode(one.loc[pos1, "dose"])
        res1, _ = self._single_msgs(recode(np.array([1.5])), one, n_bootstrap=n_boot, seed=3)
        assert np.isfinite(res1.overall_acrt) and np.isfinite(res1.overall_acrt_se)
        assert np.isfinite(res1.dose_response_acrt.effects[0])

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_endpoint_slack_is_local(self, n_boot):
        """The slack at each endpoint comes from that endpoint alone: a cohort
        range [4, 1e16] (ulp of 1e16 is 2) does not reach down to dose 2, so
        against a cohort on [1, 3] every grid point is withheld."""
        rng = np.random.default_rng(0)
        rows, uid = [], 0
        cohorts = ((2, np.r_[4.0, rng.uniform(4, 10, 58), 1e16]), (3, rng.uniform(1, 3, 60)))
        for g, doses in cohorts:
            for d in doses:
                a = rng.normal()
                for t in (1, 2, 3):
                    rows.append((uid, t, g, d, a + 0.5 * t + (t >= g) * 2.0 + rng.normal()))
                uid += 1
        for _ in range(60):
            a = rng.normal()
            for t in (1, 2, 3):
                rows.append((uid, t, 0, 0.0, a + 0.5 * t + rng.normal()))
            uid += 1
        data = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])
        res, msgs = _ds_fit(data, dvals=np.array([2.0]), n_bootstrap=n_boot, seed=1)
        assert len(msgs) == 1
        _curve_nan(res.dose_response_att, 0)
        _curve_nan(res.dose_response_acrt, 0)
        res_d, msgs_d = _ds_fit(data, n_bootstrap=n_boot, seed=1)
        assert len(msgs_d) == 1
        assert np.all(np.isnan(res_d.dose_response_att.effects))
        assert np.all(np.isnan(res_d.dose_response_att.se))
        assert np.all(np.isnan(res_d.dose_response_acrt.se))

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_ulp_gap_between_ranges_is_not_bridged(self, n_boot):
        """Ranges that end at 1.0 and start six ulps above it do not overlap:
        the default grid stays the pooled grid (no empty grid), a dose in the
        gap is withheld, and the overall ATT is still reported."""
        u = np.spacing(1.0)
        rng = np.random.default_rng(2)
        rows, uid = [], 0
        cohorts = (
            (2, np.r_[rng.uniform(0.5, 1.0, 98), 1.0]),
            (3, np.r_[1.0 + 6 * u, rng.uniform(1.0 + 6 * u, 1.5, 99)]),
        )
        for g, doses in cohorts:
            for d in doses:
                a = rng.normal()
                for t in (1, 2, 3):
                    rows.append((uid, t, g, d, a + 0.5 * t + (t >= g) * 2.0 * d + rng.normal()))
                uid += 1
        for _ in range(60):
            a = rng.normal()
            for t in (1, 2, 3):
                rows.append((uid, t, 0, 0.0, a + 0.5 * t + rng.normal()))
            uid += 1
        data = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])
        res_d, msgs_d = _ds_fit(data, n_bootstrap=n_boot, seed=1)
        assert len(msgs_d) == 1 and "do not overlap" in msgs_d[0]
        assert len(res_d.dose_response_att.dose_grid) == 90
        for curve in (res_d.dose_response_att, res_d.dose_response_acrt):
            assert np.all(np.isnan(curve.effects)) and np.all(np.isnan(curve.se))
        assert np.isfinite(res_d.att) and np.isfinite(res_d.se)
        res, msgs = _ds_fit(data, dvals=np.array([1.0 + 3 * u]), n_bootstrap=n_boot, seed=1)
        assert len(msgs) == 1
        _curve_nan(res.dose_response_att, 0)
        _curve_nan(res.dose_response_acrt, 0)

    def test_cohort_without_base_period_does_not_bound_default_grid(self):
        """Periods 2-4: cohort 2 has no base period, so it never contributes and
        must not bound the default grid; cohort 3 alone sets it."""
        rng = np.random.default_rng(0)
        rows, uid = [], 0
        for g, doses in ((2, rng.uniform(3, 4, 100)), (3, rng.uniform(1, 2, 6))):
            for d in doses:
                a = rng.normal()
                for t in (2, 3, 4):
                    rows.append((uid, t, g, d, a + 0.5 * t + (t >= g) * 2 * d + rng.normal()))
                uid += 1
        for _ in range(40):
            a = rng.normal()
            for t in (2, 3, 4):
                rows.append((uid, t, 0, 0.0, a + 0.5 * t + rng.normal()))
            uid += 1
        data = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])
        res, msgs = _ds_fit(data)
        c3 = data.loc[data["first_treat"] == 3, "dose"]
        grid = res.dose_response_att.dose_grid
        assert msgs == []
        assert grid.min() >= c3.min() and grid.max() <= c3.max()
        assert np.all(np.isfinite(res.dose_response_att.effects))

    def test_printed_common_range_can_be_passed_back(self):
        """The warning prints endpoints at full precision when 4 digits would
        change them, so the printed common range is supported as dvals."""
        import re

        data = _ds_panel({2: (1.0, 2.0), 3: (1.5, 2.5)})
        pos = data["dose"] > 0
        data.loc[pos, "dose"] = 101.25 + 1e-7 * data.loc[pos, "dose"]
        _, msgs = _ds_fit(data, dvals=np.array([101.25 + 1e-7 * 3.0]))
        assert len(msgs) == 1
        lo, hi = (float(v) for v in re.search(r"range \(\[([^,]+), ([^\]]+)\]\)", msgs[0]).groups())
        res, msgs2 = _ds_fit(data, dvals=np.array([lo, hi]))
        assert msgs2 == []
        assert np.all(np.isfinite(res.dose_response_att.effects))

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_rescaled_doses_same_decision(self, n_boot, monkeypatch):
        """The range check does not depend on the dose units: doses near 1e-10
        get the same withholding as the original scale (the endpoint slack is
        relative, not an absolute 1e-9 that would cover the whole range)."""
        scale = 1e-10
        data = _ds_panel({2: (1.0, 2.4), 3: (2.6, 4.0)})
        data["dose"] = data["dose"] * scale
        dvals = np.array([1.5, 3.5]) * scale
        res, msgs = _ds_fit(data, dvals=dvals, n_bootstrap=n_boot, seed=3)
        assert len(msgs) == 1
        for j in range(2):
            _curve_nan(res.dose_response_att, j)
            _curve_nan(res.dose_response_acrt, j)
        off, _ = _ds_fit(
            data, rule_off=True, monkeypatch=monkeypatch, dvals=dvals, n_bootstrap=n_boot, seed=3
        )
        assert np.all(np.isfinite(off.dose_response_att.effects))
        # Default grid: disjoint ranges keep the pooled grid, all withheld.
        res_d, msgs_d = _ds_fit(data, n_bootstrap=n_boot, seed=3)
        assert len(msgs_d) == 1
        assert np.all(np.isnan(res_d.dose_response_att.effects))
        assert np.all(np.isnan(res_d.dose_response_att.se))

    def test_disjoint_explicit_dvals_withheld(self, monkeypatch):
        data = _ds_panel(self.DISJOINT)
        res, msgs = _ds_fit(data, dvals=np.array([1.5, 3.5]))
        assert len(msgs) == 1
        assert "cohort 2" in msgs[0] and "cohort 3" in msgs[0]
        assert "do not overlap" in msgs[0]
        for curve in (res.dose_response_att, res.dose_response_acrt):
            _curve_nan(curve, 0)
            _curve_nan(curve, 1)
        off, off_msgs = _ds_fit(
            data, rule_off=True, monkeypatch=monkeypatch, dvals=np.array([1.5, 3.5])
        )
        assert off_msgs == []
        assert np.all(np.isfinite(off.dose_response_att.effects))
        for f in ("att", "se", "overall_acrt", "overall_acrt_se"):
            assert getattr(res, f) == getattr(off, f)
        pd.testing.assert_frame_equal(_es(res), _es(off))

    def test_overlap_explicit_dvals(self, monkeypatch):
        data = _ds_panel(self.OVERLAP)
        dvals = np.array([1.5, 2.5, 3.5])
        res, msgs = _ds_fit(data, dvals=dvals)
        assert len(msgs) == 1 and "Choose dvals inside every cohort's dose range" in msgs[0]
        off, _ = _ds_fit(data, rule_off=True, monkeypatch=monkeypatch, dvals=dvals)
        for curve, ocurve in (
            (res.dose_response_att, off.dose_response_att),
            (res.dose_response_acrt, off.dose_response_acrt),
        ):
            _curve_nan(curve, 0)
            _curve_nan(curve, 2)
            assert np.isfinite(curve.se[1]) and curve.se[1] > 0
            _curve_equal(curve, ocurve, 1, 1)

    def test_default_grid_clipped_to_common_range(self, monkeypatch):
        data = _ds_panel(self.OVERLAP)
        res, msgs = _ds_fit(data)
        assert msgs == []
        assert np.all(np.isfinite(res.dose_response_att.effects))
        assert np.all(np.isfinite(res.dose_response_att.se))
        t = data[data.first_treat > 0].drop_duplicates("unit")
        lo = max(t[t.first_treat == g].dose.min() for g in (2, 3))
        hi = min(t[t.first_treat == g].dose.max() for g in (2, 3))
        grid = res.dose_grid
        assert grid.min() >= lo - 1e-9 and grid.max() <= hi + 1e-9
        off, _ = _ds_fit(data, rule_off=True, monkeypatch=monkeypatch)
        pooled = off.dose_grid
        assert len(grid) < len(pooled)
        idx = np.searchsorted(pooled, grid)
        np.testing.assert_array_equal(pooled[idx], grid)
        for j, k in enumerate(idx):
            _curve_equal(res.dose_response_att, off.dose_response_att, j, k)

    def test_default_grid_disjoint_all_withheld(self):
        data = _ds_panel(self.DISJOINT)
        res, msgs = _ds_fit(data)
        assert len(msgs) == 1 and "do not overlap" in msgs[0]
        assert len(res.dose_grid) == 90
        assert np.all(np.isnan(res.dose_response_att.effects))
        assert np.all(np.isnan(res.dose_response_att.se))
        assert np.isfinite(res.att) and np.isfinite(res.se)

    def test_narrow_overlap_falls_back_to_in_overlap_grid(self, monkeypatch):
        data = _ds_panel({2: (1.0, 2.4), 3: (2.6, 4.0)}, n_per=150)
        # Common range [2.5, 2.5001], between two pooled quantiles (the cohort
        # sizes are chosen so that no quantile falls inside; asserted below).
        u2 = data[data.first_treat == 2].unit.unique()
        u3 = data[data.first_treat == 3].unit.unique()
        data.loc[data.unit == u2[0], "dose"] = 2.5001
        data.loc[data.unit == u3[0], "dose"] = 2.5
        data = data[~data.unit.isin(u2[1:3])]
        off, _ = _ds_fit(data, rule_off=True, monkeypatch=monkeypatch)
        pooled = off.dose_grid
        assert not np.any((pooled >= 2.5 - 1e-9) & (pooled <= 2.5001 + 1e-9))
        res, msgs = _ds_fit(data)
        assert msgs == []
        grid = res.dose_grid
        assert grid.size == 90
        assert grid.min() >= 2.5 - 1e-9 and grid.max() <= 2.5001 + 1e-9
        assert np.all(np.isfinite(res.dose_response_att.effects))
        assert np.all(np.isfinite(res.dose_response_att.se))

    @pytest.mark.parametrize("ranges", [{2: (1.0, 4.0), 3: (1.0, 4.0)}, {2: (1.0, 4.0)}])
    def test_shared_range_and_single_cohort_unchanged(self, ranges, monkeypatch):
        data = _ds_panel(ranges)
        # Identical draws share exact endpoints only by construction: pin them.
        for g in ranges:
            u = data[data.first_treat == g].unit.unique()
            data.loc[data.unit == u[0], "dose"] = 1.0
            data.loc[data.unit == u[1], "dose"] = 4.0
        res, msgs = _ds_fit(data)
        off, _ = _ds_fit(data, rule_off=True, monkeypatch=monkeypatch)
        assert msgs == []
        np.testing.assert_array_equal(res.dose_grid, off.dose_grid)
        for f in ("effects", "se", "conf_int_lower", "conf_int_upper"):
            np.testing.assert_array_equal(
                getattr(res.dose_response_att, f), getattr(off.dose_response_att, f)
            )
            np.testing.assert_array_equal(
                getattr(res.dose_response_acrt, f), getattr(off.dose_response_acrt, f)
            )

    def test_bootstrap_route(self, ci_params, monkeypatch):
        data = _ds_panel(self.OVERLAP)
        dvals = np.array([1.5, 2.5, 3.5])
        nb = ci_params.bootstrap(99)
        res, msgs = _ds_fit(data, dvals=dvals, n_bootstrap=nb, seed=7)
        off, _ = _ds_fit(
            data, rule_off=True, monkeypatch=monkeypatch, dvals=dvals, n_bootstrap=nb, seed=7
        )
        assert len(msgs) == 1
        for curve, ocurve in (
            (res.dose_response_att, off.dose_response_att),
            (res.dose_response_acrt, off.dose_response_acrt),
        ):
            for j in (0, 2):
                _curve_nan(curve, j)
                assert np.isnan(curve.p_value[j])
            _curve_equal(curve, ocurve, 1, 1)
            assert curve.p_value[1] == ocurve.p_value[1]
        assert res.se == off.se

    def test_replicate_route_masked_columns_leave_df(self, monkeypatch):
        import diff_diff.survey as survey_mod
        from diff_diff import SurveyDesign

        data = _ds_panel(self.OVERLAP)
        units = np.sort(data["unit"].unique())
        rep_cols = []
        n_rep = 8
        for r in range(n_rep):
            col = f"rep_{r}"
            data[col] = np.where(data["unit"].isin(units[r::n_rep]), 0.0, n_rep / (n_rep - 1))
            rep_cols.append(col)
        sd = SurveyDesign(weights="w", replicate_weights=rep_cols, replicate_method="JK1")
        dvals = np.array([1.5, 2.5, 3.5])

        # Record the influence columns of the out-of-range doses (1.5, 3.5) on a
        # rule-off fit: the analytical route visits att, acrt, then att_d[j],
        # acrt_d[j] for each dose j.
        real = survey_mod.compute_replicate_if_variance
        seen = []

        def record(psi, resolved):
            seen.append(np.array(psi, copy=True))
            return real(psi, resolved)

        monkeypatch.setattr(survey_mod, "compute_replicate_if_variance", record)
        _ds_fit(data, rule_off=True, monkeypatch=monkeypatch, survey_design=sd, dvals=dvals)
        monkeypatch.setattr(survey_mod, "compute_replicate_if_variance", record)
        # Only the ATT(d) columns: with degree=1 and no interior knots ACRT(d)
        # is constant, so its columns match those of the supported dose.
        masked_cols = [seen[2], seen[6]]

        # Those columns lose four replicates: entered into the shared df, they
        # would lower it.
        def lossy(psi, resolved):
            v, nv = real(psi, resolved)
            if any(p.shape == np.shape(psi) and np.array_equal(p, psi) for p in masked_cols):
                return v, nv - 4
            return v, nv

        monkeypatch.setattr(survey_mod, "compute_replicate_if_variance", lossy)
        res, msgs = _ds_fit(data, survey_design=sd, dvals=dvals)
        ref, ref_msgs = _ds_fit(data, survey_design=sd, dvals=np.array([2.5]))
        monkeypatch.setattr(survey_mod, "compute_replicate_if_variance", lossy)
        off, _ = _ds_fit(
            data, rule_off=True, monkeypatch=monkeypatch, survey_design=sd, dvals=dvals
        )
        assert len(msgs) == 1 and ref_msgs == []
        assert off.dose_response_att.df_survey < ref.dose_response_att.df_survey
        _curve_nan(res.dose_response_att, 0)
        _curve_nan(res.dose_response_att, 2)
        _curve_equal(res.dose_response_att, ref.dose_response_att, 1, 0)
        _curve_equal(res.dose_response_acrt, ref.dose_response_acrt, 1, 0)
        assert res.dose_response_att.df_survey == ref.dose_response_att.df_survey
        for f in ("se", "p_value", "conf_int", "overall_acrt_se", "overall_acrt_p_value"):
            assert getattr(res, f) == getattr(ref, f)

    def test_endpoints_are_in_range(self):
        data = _ds_panel(self.OVERLAP)
        t = data[data.first_treat > 0].drop_duplicates("unit")
        lo = t[t.first_treat == 3].dose.min()
        hi = t[t.first_treat == 2].dose.max()
        res, msgs = _ds_fit(data, dvals=np.array([lo, hi]))
        assert msgs == []
        assert np.all(np.isfinite(res.dose_response_att.se))

    def test_single_cohort_explicit_dose_beyond_range(self):
        data = _ds_panel({2: (1.0, 3.0)})
        res, msgs = _ds_fit(data, dvals=np.array([2.0, 3.5]))
        assert len(msgs) == 1 and "cohort 2" in msgs[0]
        assert np.isfinite(res.dose_response_att.effects[0])
        _curve_nan(res.dose_response_att, 1)

    def test_survey_zero_weight_units_do_not_extend_range(self, monkeypatch):
        from diff_diff import SurveyDesign

        data = _ds_panel({2: (1.0, 3.0)})
        u = data[data.first_treat == 2].unit.unique()
        # Five treated units with doses above the positive-weight range, weight 0.
        for k, uu in enumerate(u[:5]):
            data.loc[data.unit == uu, "dose"] = 3.5 + 0.1 * k
            data.loc[data.unit == uu, "w"] = 0.0
        sd = SurveyDesign(weights="w")
        pos_max = data[(data.first_treat == 2) & (data.w > 0)].dose.max()
        res, msgs = _ds_fit(data, survey_design=sd, dvals=np.array([2.0, 3.6]))
        assert len(msgs) == 1
        _curve_nan(res.dose_response_att, 1)
        # Default grid stops at the positive-weight range.
        res_d, msgs_d = _ds_fit(data, survey_design=sd)
        assert msgs_d == []
        assert res_d.dose_grid.max() <= pos_max + 1e-9
        off, _ = _ds_fit(data, rule_off=True, monkeypatch=monkeypatch, survey_design=sd)
        # Zero-weight doses do not place the pooled grid either.
        assert off.dose_grid.max() <= pos_max + 1e-9
        # With the same units at positive weight the grid is today's.
        data["w"] = 1.0
        res_p, _ = _ds_fit(data, survey_design=sd)
        off_p, _ = _ds_fit(data, rule_off=True, monkeypatch=monkeypatch, survey_design=sd)
        np.testing.assert_array_equal(res_p.dose_grid, off_p.dose_grid)

    def test_nan_dose_does_not_disable_mask(self):
        from diff_diff.continuous_did import _cohort_dose_ranges

        precomp = {
            "dose_vector": np.array([1.0, np.nan, 2.0, 3.0, 4.0, 0.0]),
            "unit_cohorts": np.array([2, 2, 2, 3, 3, 0]),
        }
        ranges = _cohort_dose_ranges(precomp, [2, 3], None)
        assert ranges == {2: (1.0, 2.0), 3: (3.0, 4.0)}

    def test_lowest_dose_reference_excluded_from_range(self):
        rng = np.random.default_rng(3)
        rows = []
        for i in range(120):
            d = 0.5 if i < 40 else rng.uniform(1.0, 3.0)
            a = rng.normal()
            for t in (1, 2):
                eff = d**1.5 if t == 2 else 0.0
                rows.append((i, t, 2, d, a + 0.5 * t + eff + rng.normal(0, 0.3)))
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])
        res, msgs = _ds_fit(df, control_group="lowest_dose", dvals=np.array([0.8, 2.0]))
        assert len(msgs) == 1
        _curve_nan(res.dose_response_att, 0)
        assert np.isfinite(res.dose_response_att.effects[1])

    @pytest.mark.parametrize("n_bootstrap", [0, 49])
    def test_lowest_dose_boundary_uses_the_fit_predicate(self, n_bootstrap):
        # Modelled units at d_L + 1e-9: the fit admits them (d - d_L > tol),
        # so the range must too, or the cohort drops out of the support check.
        rng = np.random.default_rng(1)
        rows = []
        for i in range(60):
            d = 1.0 if i < 30 else 1.0 + 1e-9
            a = rng.normal()
            for t in (1, 2):
                eff = 3.0 if (t == 2 and i >= 30) else 0.0
                rows.append((i, t, 2, d, a + 0.5 * t + eff + rng.normal(0, 0.3)))
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])
        res, msgs = _ds_fit(
            df,
            control_group="lowest_dose",
            dvals=np.array([100.0]),
            n_bootstrap=n_bootstrap,
            seed=1,
        )
        assert len(msgs) == 1
        _curve_nan(res.dose_response_att, 0)
        _curve_nan(res.dose_response_acrt, 0)
        # The modelled dose itself stays supported: on the default grid and
        # passed explicitly (the dvals check uses the same comparison).
        for kw in ({}, {"dvals": np.array([1.0 + 1e-9])}):
            fit, fit_msgs = _ds_fit(
                df, control_group="lowest_dose", n_bootstrap=n_bootstrap, seed=1, **kw
            )
            assert fit_msgs == []
            assert np.all(np.isfinite(fit.dose_response_att.effects))
            assert np.all(np.isfinite(fit.dose_response_att.se))

    def test_cohort_without_post_cell_does_not_clip_or_mask(self):
        # Cohort 5 is first treated after the panel ends: placebo cells only.
        data = _ds_panel({2: (1.0, 3.0)}, extra_cohorts={5: (3.5, 4.0)})
        res, msgs = _ds_fit(data, dvals=np.array([2.0]))
        assert msgs == []
        assert np.isfinite(res.dose_response_att.effects[0])

    def test_discrete_shared_levels_unchanged(self):
        rng = np.random.default_rng(5)
        rows = []
        uid = 0
        for g in (2, 3):
            for _ in range(60):
                d = float(rng.choice([1.0, 2.0, 3.0]))
                a = rng.normal()
                for t in (1, 2, 3):
                    eff = d if t >= g else 0.0
                    rows.append((uid, t, g, d, a + eff + rng.normal(0, 0.3)))
                uid += 1
        for _ in range(40):
            a = rng.normal()
            for t in (1, 2, 3):
                rows.append((uid, t, 0, 0.0, a + rng.normal(0, 0.3)))
            uid += 1
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])
        res, msgs = _ds_fit(df, treatment_type="discrete")
        assert msgs == []
        assert np.all(np.isfinite(res.dose_response_att.effects))


def _two_dose_panel(n_wide=200, survey_zero=False, seed=0):
    """Cohort 2: four units each at doses 1.2 and 2.5 (two distinct doses);
    cohort 3: n_wide doses spread over [2.5, 4.2]. Their ranges touch at 2.5."""
    rng = np.random.default_rng(seed)
    rows, uid = [], 0
    spec = [(2, [1.2] * 4 + [2.5] * 4), (3, list(np.linspace(2.5, 4.2, n_wide)))]
    for g, doses in spec:
        for d in doses:
            a = rng.normal()
            for t in (1, 2, 3):
                rows.append((uid, t, g, d, a + (2 * d if t >= g else 0.0) + rng.normal()))
            uid += 1
    for _ in range(60):
        a = rng.normal()
        for t in (1, 2, 3):
            rows.append((uid, t, 0, 0.0, a + rng.normal()))
        uid += 1
    df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])
    df["w"] = 1.0
    return df


class TestSplineIdentification:
    """Spline targets a contributing cohort's doses do not identify are
    withheld (REGISTRY ContinuousDiD Deviation #16)."""

    @staticmethod
    def _fit(data, **kw):
        survey_design = kw.pop("survey_design", None)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = ContinuousDiD(**kw).fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=survey_design,
            )
        return res, [
            str(x.message) for x in w if "do not identify the dose-response" in str(x.message)
        ]

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_touching_ranges_cubic_withholds_the_slope(self, n_boot):
        """Default cubic: cohort 2's two doses leave the slope at 2.5 to the
        solver's column choice; ATT(2.5) is identified and kept."""
        res, msgs = self._fit(_two_dose_panel(), n_bootstrap=n_boot, seed=3)
        grid = np.asarray(res.dose_response_att.dose_grid)
        assert np.all(grid == 2.5)
        assert len(msgs) == 1
        assert "cohort 2 (2 distinct doses)" in msgs[0] and "degree 3" in msgs[0]
        assert "ACRT(d)" in msgs[0] and "overall ACRT" in msgs[0]
        for j in range(len(grid)):
            _curve_nan(res.dose_response_acrt, j)
        assert np.isnan(res.overall_acrt)
        assert_nan_inference(
            {
                "se": res.overall_acrt_se,
                "t_stat": res.overall_acrt_t_stat,
                "p_value": res.overall_acrt_p_value,
                "conf_int": res.overall_acrt_conf_int,
            }
        )
        assert np.all(np.isfinite(res.dose_response_att.effects))
        assert np.all(np.isfinite(res.dose_response_att.se))
        assert np.isfinite(res.att) and np.isfinite(res.se)
        # The cohort's own cells: NaN where its doses do not identify the curve.
        for (g, t), cell in res.group_time_effects.items():
            if g == 2 and t >= 2:
                assert np.isnan(cell["acrt_d"]).all() and np.isnan(cell["acrt_glob"])
                assert np.isfinite(cell["att_d"]).all()
            if g == 3 and t >= 3:
                assert np.isfinite(cell["acrt_glob"])

    def test_level_between_two_doses_is_withheld(self):
        """Cubic with doses {1, 3} only: ATT(2) is not identified, ATT(1) and
        ATT(3) are; a cohort spread over [1, 3] identifies everything."""
        data = _two_dose_panel()
        data.loc[data["dose"] == 1.2, "dose"] = 1.0
        data.loc[data["dose"] == 2.5, "dose"] = 3.0
        wide = data["first_treat"] == 3
        units = data.loc[wide, "unit"].unique()
        doses = dict(zip(units, np.linspace(1.0, 3.0, len(units))))
        data.loc[wide, "dose"] = data.loc[wide, "unit"].map(doses)
        res, msgs = self._fit(data, dvals=np.array([1.0, 2.0, 3.0]))
        assert len(msgs) == 1 and "ATT(d) at 1 grid dose(s) in [2, 2]" in msgs[0]
        _curve_nan(res.dose_response_att, 1)
        assert np.isfinite(res.dose_response_att.effects[[0, 2]]).all()
        assert np.isfinite(res.dose_response_att.se[[0, 2]]).all()

    def test_enough_doses_change_nothing(self, monkeypatch):
        """Four distinct doses identify the cubic: no warning, and the fit
        equals the fit with the rule switched off."""
        import diff_diff.continuous_did as cdid

        data = _two_dose_panel()
        c2 = data["first_treat"] == 2
        units = data.loc[c2, "unit"].unique()
        doses = dict(zip(units, [1.2, 1.2, 1.6, 1.6, 2.0, 2.0, 2.5, 2.5]))
        data.loc[c2, "dose"] = data.loc[c2, "unit"].map(doses)
        res, msgs = self._fit(data)
        assert msgs == []
        monkeypatch.setattr(
            cdid,
            "_outside_row_space",
            lambda design, rows, basis, dropped: np.zeros(len(rows), dtype=bool),
        )
        off, _ = self._fit(data)
        np.testing.assert_array_equal(res.dose_response_acrt.se, off.dose_response_acrt.se)
        assert res.overall_acrt == off.overall_acrt

    def test_by_survey_weights(self):
        """Zero weights that leave cohort 2 two distinct positive-weight doses
        trigger the rule; with all weights positive it does not."""
        from diff_diff import SurveyDesign

        data = _two_dose_panel()
        c2 = data["first_treat"] == 2
        units = data.loc[c2, "unit"].unique()
        doses = dict(zip(units, [1.2, 1.2, 1.2, 1.6, 2.0, 2.5, 2.5, 2.5]))
        data.loc[c2, "dose"] = data.loc[c2, "unit"].map(doses)
        sd = SurveyDesign(weights="w")
        res0, msgs0 = self._fit(data, survey_design=sd)
        assert msgs0 == [] and np.isfinite(res0.overall_acrt)
        data.loc[data["dose"].isin([1.6, 2.0]) & c2, "w"] = 0.0
        res, msgs = self._fit(data, survey_design=sd)
        assert len(msgs) == 1 and "cohort 2 (2 distinct doses)" in msgs[0]
        assert np.isnan(res.overall_acrt) and np.isnan(res.overall_acrt_se)

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_dose_mix_withholds_overall_acrt_inference(self, n_boot):
        """Quadratic on two balanced doses: the average slope is identified,
        the slope at each dose is not. Overall ACRT keeps its estimate, and
        its inference (which uses each unit's slope) is NaN; a zero-weight
        unit's dose no longer moves the SE."""
        from diff_diff import SurveyDesign

        def panel(zero_dose):
            rng = np.random.default_rng(0)
            rows, uid = [], 0
            spec = [(2, 1.2, 1.0)] * 40 + [(2, 3.2, 1.0)] * 40 + [(2, zero_dose, 0.0)]
            for g, d, w in spec + [(0, 0.0, 1.0)] * 40:
                a = rng.normal()
                for t in (1, 2):
                    y = a + (d if g and t >= 2 else 0.0) + rng.normal()
                    rows.append((uid, t, g, d, y, w))
                uid += 1
            return pd.DataFrame(
                rows, columns=["unit", "period", "first_treat", "dose", "outcome", "w"]
            )

        sd = SurveyDesign(weights="w")
        fits = [
            self._fit(panel(z), degree=2, n_bootstrap=n_boot, seed=1, survey_design=sd)
            for z in (3.3, 9.2)
        ]
        for res, msgs in fits:
            assert np.isfinite(res.overall_acrt)
            assert_nan_inference(
                {
                    "se": res.overall_acrt_se,
                    "t_stat": res.overall_acrt_t_stat,
                    "p_value": res.overall_acrt_p_value,
                    "conf_int": res.overall_acrt_conf_int,
                }
            )
            assert len(msgs) == 1 and "standard error uses the slope" in msgs[0]
        assert fits[0][0].overall_acrt == pytest.approx(fits[1][0].overall_acrt, rel=1e-12)


# ---------------------------------------------------------------------------
# Exact-fit plug-in variance (REGISTRY ContinuousDiD Note #14, issue #980)
# ---------------------------------------------------------------------------


def _ef_off(monkeypatch):
    """Patch the exact-fit term away (the rule-off reference)."""

    def _empty(self, precomp, cell):
        k = 2 + 2 * cell["Psi_eval"].shape[0]
        return np.zeros(0, dtype=int), np.zeros((0, k)), np.zeros(k, dtype=bool)

    monkeypatch.setattr(ContinuousDiD, "_missing_error_terms", _empty)
    _without_design_term(monkeypatch)


def _ef_panel(spec, periods=(1, 2), n_never=30, seed=0, effect=None, noise=1.0, x=False):
    """Panel from ``{cohort: [doses]}``; outcome a_i + 0.5 t + 1{t>=g} effect(d) + e."""
    effect = effect or (lambda d: 2.0 * d)
    rng = np.random.default_rng(seed)
    rows, uid = [], 0
    groups = list(spec.items()) + [(0, [0.0] * n_never)]
    for g, doses in groups:
        for d in doses:
            a = rng.normal()
            xi = rng.normal()
            for t in periods:
                y = a + 0.5 * t + (effect(d) if g and t >= g else 0.0) + noise * rng.normal()
                if x:
                    y += 0.5 * xi * t
                rows.append((uid, t, g, float(d), y, xi))
            uid += 1
    return pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x"])


def _ef_fit(data, monkeypatch=None, off=False, **kw):
    if off:
        _ef_off(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        survey_design = kw.pop("survey_design", None)
        covariates = kw.pop("covariates", None)
        fit_kw = {}
        if covariates is not None:
            fit_kw["covariates"] = covariates
        return ContinuousDiD(**kw).fit(
            data,
            "outcome",
            "unit",
            "period",
            "first_treat",
            "dose",
            survey_design=survey_design,
            **fit_kw,
        )


def _assert_curve_nan_inference(curve):
    for _, row in curve.to_dataframe().iterrows():
        assert_nan_inference(
            {
                "se": row["se"],
                "t_stat": row["t_stat"],
                "p_value": row["p_value"],
                "conf_int": (row["conf_int_lower"], row["conf_int_upper"]),
            }
        )


class TestExactFitVariance:
    """A treated unit the dose regression fits exactly gets a plug-in variance."""

    DISC = {2: [1.0] * 12 + [3.0] * 12 + [2.0]}  # 22 peer residual df

    def _sigma2_peers(self, data, g, t, base):
        """Rule 1 by hand on a saturated fit: peer residuals around level means."""
        w = data.pivot(index="unit", columns="period", values="outcome")
        meta = data.groupby("unit")[["first_treat", "dose"]].first()
        dy = (w[t] - w[base])[meta["first_treat"] == g]
        dose = meta.loc[dy.index, "dose"]
        num = den = 0.0
        for lvl, grp in dy.groupby(dose):
            if len(grp) < 2:
                continue
            num += float(np.sum((grp - grp.mean()) ** 2))
            den += len(grp) - 1.0
        return num / den

    def test_withheld_cell_registers_no_units(self, monkeypatch):
        """With no qualifying pool the cell flags its dose targets and keeps
        no loadings and no units for bootstrap draws."""
        seen = []
        orig = ContinuousDiD._missing_error_terms

        def spy(self, *a, **k):
            out = orig(self, *a, **k)
            seen.append(out)
            return out

        monkeypatch.setattr(ContinuousDiD, "_missing_error_terms", spy)
        data = _ef_panel({2: [1.0, 1.0, 2.0]}, n_never=20)
        res = _ef_fit(data, treatment_type="discrete", n_bootstrap=49, seed=1)
        units, load, unid = seen[0]
        assert unid[1:].all() and len(units) == 0 and load.shape[0] == 0
        assert np.all(np.isnan(res.dose_response_att.se))

    def test_discrete_singleton_level_hand_calculation(self, monkeypatch):
        data = _ef_panel(self.DISC)
        kw = dict(treatment_type="discrete", dvals=np.array([1.0, 2.0, 3.0]))
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        s2 = self._sigma2_peers(data, 2, 2, 1)
        # Saturated, unweighted: the singleton's ATT(2) loading is 1.
        np.testing.assert_allclose(
            on.dose_response_att.se[1] ** 2, off.dose_response_att.se[1] ** 2 + s2, rtol=1e-10
        )
        # Other levels carry no load from the singleton.
        np.testing.assert_allclose(
            on.dose_response_att.se[[0, 2]], off.dose_response_att.se[[0, 2]]
        )
        # ACRT(2) = (ATT(2) - ATT(1)) / 1 and ACRT(3) = (ATT(3) - ATT(2)) / 1.
        for j in (1, 2):
            np.testing.assert_allclose(
                on.dose_response_acrt.se[j] ** 2,
                off.dose_response_acrt.se[j] ** 2 + s2,
                rtol=1e-10,
            )
        assert on.overall_acrt_se > off.overall_acrt_se
        np.testing.assert_allclose(on.se, off.se)  # the binarized ATT has peers

    def test_weighted_sigma_uses_the_oblique_hat(self, monkeypatch):
        """Unequal weights: sigma^2 = sum r^2 / sum m_jj with m_jj = 1 - 2 w_j /
        W_l + sum_l w^2 / W_l^2 on a saturated level (not 1 - w_j / W_l)."""
        from diff_diff import SurveyDesign

        data = _ef_panel(self.DISC, seed=3)
        rng = np.random.default_rng(9)
        uw = pd.Series(rng.uniform(0.5, 2.0, data["unit"].nunique()))
        data["w"] = data["unit"].map(uw)
        kw = dict(treatment_type="discrete", dvals=np.array([2.0]))
        sd = SurveyDesign(weights="w")
        on = _ef_fit(data, survey_design=sd, **kw)
        off = _ef_fit(data, monkeypatch, off=True, survey_design=sd, **kw)
        wide = data.pivot(index="unit", columns="period", values="outcome")
        meta = data.groupby("unit")[["first_treat", "dose", "w"]].first()
        tr = meta[meta["first_treat"] == 2]
        dy = (wide[2] - wide[1]).loc[tr.index]
        # Survey weights are normalized to mean 1 over the panel; m_jj is scale-free.
        num = den = 0.0
        for lvl, grp in tr.groupby("dose"):
            if len(grp) < 2:
                continue
            w = grp["w"].to_numpy()
            r = dy.loc[grp.index].to_numpy()
            r = r - np.average(r, weights=w)
            W = w.sum()
            m = 1 - 2 * w / W + np.sum(w**2) / W**2
            num += float(np.sum(r**2))
            den += float(np.sum(m))
        np.testing.assert_allclose(
            on.dose_response_att.se[0] ** 2,
            off.dose_response_att.se[0] ** 2 + num / den,
            rtol=1e-9,
        )

    def test_sign_free(self, monkeypatch):
        data = _ef_panel(self.DISC, periods=(1, 2, 3, 4))
        kw = dict(treatment_type="discrete", dvals=np.array([1.0, 2.0, 3.0]))
        on = _ef_fit(data, **kw)
        orig = ContinuousDiD._missing_error_terms

        def negated(self, precomp, cell):
            u, a, f = orig(self, precomp, cell)
            return u, -a, f

        monkeypatch.setattr(ContinuousDiD, "_missing_error_terms", negated)
        neg = _ef_fit(data, **kw)
        np.testing.assert_allclose(neg.dose_response_att.se, on.dose_response_att.se, rtol=1e-12)
        np.testing.assert_allclose(neg.dose_response_acrt.se, on.dose_response_acrt.se, rtol=1e-12)
        np.testing.assert_allclose(neg.overall_acrt_se, on.overall_acrt_se, rtol=1e-12)

    def test_several_post_cells_use_the_bound(self, monkeypatch):
        """Three post cells: M = sum_c cw_c |a_c|, larger than sqrt(sum (cw a)^2)."""
        data = _ef_panel(self.DISC, periods=(1, 2, 3, 4))
        kw = dict(treatment_type="discrete", dvals=np.array([2.0]))
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        # One cohort, three post cells with cell weight 1/3 each.
        s = [np.sqrt(self._sigma2_peers(data, 2, t, 1)) for t in (2, 3, 4)]
        bound = (sum(s) / 3) ** 2
        separate = sum((x / 3) ** 2 for x in s)
        extra = on.dose_response_att.se[0] ** 2 - off.dose_response_att.se[0] ** 2
        np.testing.assert_allclose(extra, bound, rtol=1e-10)
        assert extra > separate * 1.5

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_spline_lone_high_dose(self, monkeypatch, n_boot):
        """Doses {1, 2, 3} plus one unit at 4 (leverage 1 at the top of a cubic)."""
        spec = {2: [1.0] * 14 + [2.0] * 14 + [3.0] * 13 + [4.0]}
        data = _ef_panel(spec, n_never=60, effect=lambda d: 1 + d**2 / 2, noise=0.3)
        kw = dict(dvals=np.array([2.0, 3.0, 4.0]), n_bootstrap=n_boot, seed=4)
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        assert on.dose_response_att.se[2] > 2 * off.dose_response_att.se[2]

    def test_bootstrap_unchanged_without_exact_units(self, monkeypatch):
        spec = {2: list(np.linspace(1.0, 3.0, 40))}
        data = _ef_panel(spec, periods=(1, 2, 3))
        kw = dict(dvals=np.array([1.5, 2.5]), n_bootstrap=49, seed=7)
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        np.testing.assert_array_equal(on.dose_response_att.se, off.dose_response_att.se)
        np.testing.assert_array_equal(on.dose_response_acrt.se, off.dose_response_acrt.se)
        assert on.se == off.se and on.overall_acrt_se == off.overall_acrt_se

    def _lone_panel(self, seed=1):
        # Discrete, one shared level: cohort 2 (40 units) and cohort 3 (one unit).
        return _ef_panel({2: [1.0] * 40, 3: [1.0]}, periods=(1, 2, 3), n_never=30, seed=seed)

    def _sigma2_controls(self, data, t, base):
        wide = data.pivot(index="unit", columns="period", values="outcome")
        meta = data.groupby("unit")["first_treat"].first()
        dy = (wide[t] - wide[base])[meta == 0]
        return float(np.var(dy, ddof=1))

    def test_lone_unit_overall_att_and_event_study(self, monkeypatch):
        data = self._lone_panel()
        kw = dict(treatment_type="discrete")
        on = _ef_fit(data, **kw)
        s2 = self._sigma2_controls(data, 3, 2)
        es_on = on.aggregate("event_study").to_dataframe()
        _ef_off(monkeypatch)
        off = _ef_fit(data, **kw)
        es_off = off.aggregate("event_study").to_dataframe()
        # Cohort 3 is 1 of 41 treated units with one post cell: cell weight 1/41.
        np.testing.assert_allclose(on.se**2, off.se**2 + s2 / 41**2, rtol=1e-10)
        # Bin e=0 averages cells (2,2) and (3,3) by treated count: weight 1/41.
        col = [c for c in es_on.columns if c.lower() in ("se", "std_error", "std. err.")][0]
        rel = [c for c in es_on.columns if "rel" in c.lower() or c.lower() in ("e", "event_time")][
            0
        ]
        se_on = float(es_on.loc[es_on[rel] == 0, col].iloc[0])
        se_off = float(es_off.loc[es_off[rel] == 0, col].iloc[0])
        np.testing.assert_allclose(se_on**2, se_off**2 + s2 / 41**2, rtol=1e-10)

    def test_old_payload_without_keys_aggregates_as_before(self, monkeypatch):
        data = self._lone_panel()
        on = _ef_fit(data, treatment_type="discrete")
        for info in on._aggregation_kit.bookkeeping["gt_es_payload"].values():
            for k in ("missing_error_es_units", "missing_error_es_load"):
                info.pop(k, None)
            info.pop("missing_error_es_unidentified", None)
        es_old = on.aggregate("event_study").to_dataframe()
        _ef_off(monkeypatch)
        off = _ef_fit(data, treatment_type="discrete")
        es_off = off.aggregate("event_study").to_dataframe()
        pd.testing.assert_frame_equal(es_old, es_off)

    def test_lone_unit_bootstrap_event_study_bin(self, monkeypatch):
        """Bin e=-2 holds only the lone cohort's pre-period cell (t=2, base 1):
        its bootstrap SE adds the unit's error, drawn from a Z column."""
        data = _ef_panel({2: [1.0] * 40, 4: [1.0]}, periods=(1, 2, 3, 4), n_never=30, seed=2)
        kw = dict(treatment_type="discrete", n_bootstrap=199, seed=11)
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        assert on.event_study_effects[-2]["se"] > 1.2 * off.event_study_effects[-2]["se"]

    def test_rule3_withholds_zero_sum_acrt(self):
        """Cohort A: one unit at each of d1, d2; cohort B: 10 at each; one
        never-treated control. Neither peers nor controls estimate sigma for
        cohort A, so ACRT(d2) (a zero-sum row the control rule leaves alone)
        is NaN on both routes."""
        data = _ef_panel({2: [1.0, 2.0], 3: [1.0] * 10 + [2.0] * 10}, periods=(1, 2, 3), n_never=1)
        for n_boot in (0, 49):
            res = _ef_fit(
                data, treatment_type="discrete", dvals=np.array([1.0, 2.0]), n_bootstrap=n_boot
            )
            c = res.dose_response_acrt
            assert_nan_inference(
                {
                    "se": c.se[1],
                    "t_stat": c.effects[1] / c.se[1],
                    "p_value": c.p_value[1] if c.p_value is not None else np.nan,
                    "conf_int": (c.conf_int_lower[1], c.conf_int_upper[1]),
                }
            )

    def test_rule3_flag_withholds_the_event_study_bin(self):
        """A lone unit with one control: nothing estimates its error variance.
        The control rule also withholds that bin, so its flag is cleared to
        isolate the exact-fit flag."""
        data = _ef_panel({2: [1.0] * 10, 3: [1.0]}, periods=(1, 2, 3), n_never=1)
        res = _ef_fit(data, treatment_type="discrete")
        payload = res._aggregation_kit.bookkeeping["gt_es_payload"]
        assert payload[(3, 3)]["missing_error_es_unidentified"]
        for info in payload.values():
            info["control_variance_unidentified"] = False
        es = res.aggregate("event_study").to_dataframe().set_index("event_time")
        assert np.isnan(es.loc[0, "se"]) and np.isnan(es.loc[0, "p_value"])
        for info in payload.values():
            info["missing_error_es_unidentified"] = False
        es = res.aggregate("event_study").to_dataframe().set_index("event_time")
        assert np.isfinite(es.loc[0, "se"])

    def test_control_fallback_uses_the_kept_rank(self, monkeypatch):
        """A constant covariate is dropped, so the outcome regression keeps
        rank 1 and sigma^2 is the controls' sample variance of Delta Y."""
        data = self._lone_panel().assign(c=1.0)
        kw = dict(treatment_type="discrete", estimation_method="reg", covariates=["c"])
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        s2 = self._sigma2_controls(data, 3, 2)
        np.testing.assert_allclose(on.se**2, off.se**2 + s2 / 41**2, rtol=1e-8)

    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    def test_reference_cell_and_census_add_nothing(self, monkeypatch, base_period):
        """A census (every unit sampled) adds no term, in the post cell and,
        under the universal base, in the reference cell."""
        from diff_diff import SurveyDesign

        data = _ef_panel({3: [1.0]}, periods=(1, 2, 3), n_never=1)
        data["w"] = 1.0
        data["fpc"] = 2.0
        sd = SurveyDesign(weights="w", fpc="fpc")
        kw = dict(treatment_type="discrete", survey_design=sd, base_period=base_period)
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        np.testing.assert_array_equal(on.dose_response_att.se, off.dose_response_att.se)
        assert on.se == off.se or (np.isnan(on.se) and np.isnan(off.se))

    def test_withheld_warning_names_only_the_targets_withheld(self):
        """Periods 1, 2: cohort 4's lone unit has only a pre-period cell,
        and 20 controls leave 19 df. Only its event-study bin is withheld,
        so the warning names the bins and not the overall ATT, which keeps
        its SE."""
        rng = np.random.default_rng(0)
        rows, uid = [], 0
        for g, n in ((2, 25), (4, 1), (0, 20)):
            for _ in range(n):
                d = 1.0 if g else 0.0
                for t in (1, 2):
                    rows.append((uid, t, g, d, rng.normal() + (g > 0 and t >= g) * 2 * d))
                uid += 1
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome"])
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res = ContinuousDiD(treatment_type="discrete").fit(
                df, "outcome", "unit", "period", "first_treat", "dose"
            )
        msgs = [str(w.message) for w in rec if "residual degrees of freedom" in str(w.message)]
        assert len(msgs) == 1
        assert "cohort 4 (dose [1.0]; pre-period cell(s) (4, 2)): the event-study bins" in msgs[0]
        assert "overall ATT" not in msgs[0]
        assert np.isfinite(res.se)
        assert np.isnan(_es(res).loc[-2, "se"])

    def test_universal_reference_bin_gets_no_term(self, monkeypatch):
        """Universal base, a cohort with one treated unit and 30 controls (a
        qualifying pool): the post bin gets the unit's term, the reference
        bin (e = -1) is a reference row with NaN inference."""
        data = _ef_panel({3: [2.0]}, periods=(1, 2, 3), n_never=30)
        kw = dict(treatment_type="discrete", base_period="universal")
        es = _es(_ef_fit(data, **kw))
        es0 = _es(_ef_fit(data, monkeypatch, off=True, **kw))
        assert es.loc[-1, "is_reference"] and es0.loc[-1, "is_reference"]
        for col in ("se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"):
            assert np.isnan(es.loc[-1, col]), col
        assert es.loc[0, "se"] > es0.loc[0, "se"]

    @pytest.mark.parametrize("lonely", ["certainty", "remove"])
    def test_mixed_certainty_warning_names_the_exempt_dose(self, monkeypatch, lonely):
        """Singletons at doses 2 and 4; the dose-2 unit alone in a certainty
        stratum: only dose 4 gets the term, and the warning says so."""
        from diff_diff import SurveyDesign

        data = _ef_panel({2: [1.0] * 12 + [3.0] * 12 + [2.0, 4.0]}, n_never=30)
        meta = data.groupby("unit")[["first_treat", "dose"]].first()
        lone2 = meta.index[(meta["first_treat"] == 2) & (meta["dose"] == 2.0)][0]
        data["w"] = 1.0
        data["stratum"] = np.where(data["unit"] == lone2, 1, 0)
        sd = SurveyDesign(weights="w", strata="stratum", lonely_psu=lonely)
        kw = dict(treatment_type="discrete", dvals=np.array([1.0, 2.0, 3.0, 4.0]))
        with pytest.warns(UserWarning, match="fits a treated unit exactly") as caught:
            ContinuousDiD(**kw).fit(
                data, "outcome", "unit", "period", "first_treat", "dose", survey_design=sd
            )
        msg = next(
            str(w.message) for w in caught if "fits a treated unit exactly" in str(w.message)
        )
        assert "model-based variance" in msg
        assert "the design removes: cohort 2: dose [2.0]" in msg
        on = _ef_fit(data, survey_design=sd, **kw)
        off = _ef_fit(data, monkeypatch, off=True, survey_design=sd, **kw)
        np.testing.assert_allclose(
            on.dose_response_att.se[1], off.dose_response_att.se[1], rtol=1e-12
        )
        assert on.dose_response_att.se[3] > off.dose_response_att.se[3]

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_rule3_in_a_narrow_cohort_withholds_the_aggregate_curve(self, n_boot):
        """Doses 1, 1.0002, 1.0004, 1.0006 (6, 6, 6, 1) beside a cohort over
        [1, 3]: no pool qualifies in cohort 2's cell, so the aggregate dose
        targets have NaN inference (the singleton's loading on ATT(1.0006)
        is 1)."""
        data = _ef_panel(
            {
                2: [1.0] * 6 + [1.0002] * 6 + [1.0004] * 6 + [1.0006],
                3: list(np.linspace(1.0, 3.0, 30)),
            },
            periods=(1, 2, 3),
            n_never=20,
        )
        dv = np.array([1.0, 1.0002, 1.0004, 1.0006])
        res = _ef_fit(data, dvals=dv, n_bootstrap=n_boot, seed=1)
        _assert_curve_nan_inference(res.dose_response_att)

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_rule3_tiny_weight_level_withholds_the_cell(self, n_boot):
        """A dose-1 singleton beside 12 dose-2 units at weight 1e-22: no pool
        qualifies, so ATT(2) and ACRT(2) (which the singleton moves by -1)
        have NaN inference."""
        from diff_diff import SurveyDesign

        data = _ef_panel({2: [1.0] + [2.0] * 12}, n_never=20, seed=3)
        data["w"] = np.where((data["first_treat"] == 2) & (data["dose"] == 2.0), 1e-22, 1.0)
        res = _ef_fit(
            data,
            treatment_type="discrete",
            dvals=np.array([2.0]),
            survey_design=SurveyDesign(weights="w"),
            n_bootstrap=n_boot,
            seed=1,
        )
        _assert_curve_nan_inference(res.dose_response_acrt)
        _assert_curve_nan_inference(res.dose_response_att)

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("lonely", ["certainty", "adjust"])
    def test_rule3_census_units_do_not_mask_a_singleton(self, n_boot, lonely):
        """A small sampled singleton beside a census stratum: overall ACRT is
        withheld, also when a zero-weight unit in its own stratum makes
        lonely_psu="adjust" give the census peers a design factor."""
        from diff_diff import SurveyDesign

        # 13 treated units and 9 controls: under 20 df together.
        data = _ef_panel({2: [1.0] * 12 + [2.0]}, n_never=9, seed=3)
        data["outcome"] *= 1e12
        never_units = np.sort(data.loc[data["first_treat"] == 0, "unit"].unique())
        single = (data["first_treat"] == 2) & (data["dose"] == 2.0)
        ctrl = data["unit"] == never_units[0]
        extra = data["unit"] == never_units[-1]
        small = single | ctrl
        data["stratum"] = np.where(small, 1, np.where(extra, 3, 2))
        data["w"] = np.where(small, 1e-12, np.where(extra, 0.0, 1.0))
        data["fpc"] = np.where(small, 100.0, np.where(extra, 1.0, 19.0))
        if lonely == "certainty":
            data = data[~extra]
        sd = SurveyDesign(weights="w", strata="stratum", fpc="fpc", lonely_psu=lonely)
        with pytest.warns(UserWarning, match="overall ACRT"):
            res = ContinuousDiD(
                treatment_type="discrete", dvals=np.array([2.0]), n_bootstrap=n_boot, seed=1
            ).fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=sd,
            )
        assert np.isfinite(res.overall_acrt)
        assert_nan_inference(
            {
                "se": res.overall_acrt_se,
                "t_stat": res.overall_acrt_t_stat,
                "p_value": res.overall_acrt_p_value,
                "conf_int": res.overall_acrt_conf_int,
            }
        )

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("n_never, finite", [(22, True), (21, False)])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_control_pool_at_and_below_20_df(self, n_boot, n_never, finite, reverse):
        """reg with one covariate: 22 controls leave exactly 20 residual df
        (qualifies), 21 leave 19 (withheld). The two units at dose 2 are fitted
        exactly: they identify its level and its slope in x."""
        data = _ef_panel({2: [1.0, 1.0, 1.0, 2.0, 2.0]}, n_never=n_never, x=True, seed=3)
        if reverse:  # relabelling the units cannot decide the cutoff (IC-07)
            data["unit"] = data["unit"].max() - data["unit"]
        res = _ef_fit(
            data,
            covariates=["x"],
            estimation_method="reg",
            treatment_type="discrete",
            dvals=np.array([1.0, 2.0]),
            n_bootstrap=n_boot,
            seed=1,
        )
        assert np.isfinite(res.dose_response_att.se[1]) == finite

    def test_pool_at_exactly_20_df_qualifies(self):
        """A projection's trace ratio rounds near its rank: 20 qualifies."""
        from diff_diff.continuous_did import _enough_df

        assert _enough_df(19.999999999999993) and _enough_df(20.0)
        assert not _enough_df(19.99)

    def test_census_warning_claims_no_imputation(self):
        """A census (fpc = population) gives the exactly fitted unit's error no
        sampling variance: no term is added, and the warning says so."""
        from diff_diff import SurveyDesign

        data = _ef_panel(self.DISC)
        data["w"] = 1.0
        data["fpc"] = float(data["unit"].nunique())
        with pytest.warns(UserWarning, match="fits a treated unit exactly") as caught:
            ContinuousDiD(treatment_type="discrete", dvals=np.array([1.0, 2.0, 3.0])).fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=SurveyDesign(weights="w", fpc="fpc"),
            )
        msg = next(
            str(w.message) for w in caught if "fits a treated unit exactly" in str(w.message)
        )
        assert "census or certainty stratum" in msg
        assert "model-based variance" not in msg

    def test_solver_truncated_direction_is_not_exact(self, monkeypatch):
        """A dose 2e-7 from a populated level: the solve drops the near-duplicate
        spline direction, so the unit is pooled with its neighbours, not fitted
        exactly - no term (its true loading is about 1/26, not 1)."""
        data = _ef_panel({2: [1.0] * 30 + [1.5] * 25 + [3.0] * 30 + [1.5000002]}, n_never=60)
        kw = dict(dvals=np.array([1.5000002]))
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        np.testing.assert_array_equal(on.dose_response_att.se, off.dose_response_att.se)

    def test_too_few_peer_df_uses_the_controls(self, monkeypatch):
        """Two peers leave 1 residual df (< 20): sigma comes from the controls."""
        data = _ef_panel({2: [1.0, 1.0, 2.0]}, n_never=60, seed=2)
        kw = dict(treatment_type="discrete", dvals=np.array([1.0, 2.0]))
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        wide = data.pivot(index="unit", columns="period", values="outcome")
        meta = data.groupby("unit")[["first_treat"]].first()
        dy_c = (wide[2] - wide[1]).loc[meta.index[meta["first_treat"] == 0]]
        s2 = float(np.sum((dy_c - dy_c.mean()) ** 2)) / (len(dy_c) - 1)
        np.testing.assert_allclose(
            on.dose_response_att.se[1] ** 2, off.dose_response_att.se[1] ** 2 + s2, rtol=1e-10
        )

    def test_too_few_df_anywhere_withholds(self):
        """Two peers and 15 controls: neither pool reaches 20 df, so the
        cell's dose targets are withheld; the binarized ATT is kept."""
        data = _ef_panel({2: [1.0, 1.0, 2.0]}, n_never=15, seed=2)
        res = _ef_fit(data, treatment_type="discrete", dvals=np.array([1.0, 2.0]))
        _assert_curve_nan_inference(res.dose_response_att)
        assert np.isfinite(res.se)

    def test_aweight_singleton_scales_by_its_precision(self, monkeypatch):
        """Precision weights: Var(e_i) = sigma^2 / w_i, sigma^2 from whitened
        peer residuals sum w r^2 / sum (1 - h)."""
        from diff_diff import SurveyDesign

        data = _ef_panel(self.DISC, seed=5)
        rng = np.random.default_rng(11)
        uw = pd.Series(rng.uniform(0.5, 2.0, data["unit"].nunique()))
        data["w"] = data["unit"].map(uw)
        meta = data.groupby("unit")[["first_treat", "dose", "w"]].first()
        lone = meta.index[(meta["first_treat"] == 2) & (meta["dose"] == 2.0)][0]
        data.loc[data["unit"] == lone, "w"] = 0.05
        sd = SurveyDesign(weights="w", weight_type="aweight")
        kw = dict(treatment_type="discrete", dvals=np.array([2.0]), survey_design=sd)
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        # Hand calculation on the normalised (mean-1) weights the fit uses.
        meta = data.groupby("unit")[["first_treat", "dose", "w"]].first()
        w_norm = meta["w"] / meta["w"].mean()
        wide = data.pivot(index="unit", columns="period", values="outcome")
        dy = wide[2] - wide[1]
        num = den = 0.0
        for d in (1.0, 3.0):
            idx = meta.index[(meta["first_treat"] == 2) & (meta["dose"] == d)]
            wl, yl = w_norm.loc[idx], dy.loc[idx]
            r = yl - np.average(yl, weights=wl)
            num += float(np.sum(wl * r**2))
            den += float(np.sum(1.0 - wl / wl.sum()))
        expected = (num / den) / float(w_norm.loc[lone])
        np.testing.assert_allclose(
            on.dose_response_att.se[0] ** 2 - off.dose_response_att.se[0] ** 2,
            expected,
            rtol=1e-8,
        )

    def test_fweight_unit_above_one_is_not_exact(self, monkeypatch):
        """A frequency weight of 10 is ten observations, none fitted exactly: no
        term, and the compact fit tracks the expanded data."""
        from diff_diff import SurveyDesign

        compact = _ef_panel({2: [1.0] * 20 + [2.0]}, n_never=100, seed=1)
        meta = compact.groupby("unit")[["first_treat", "dose"]].first()
        lone = meta.index[meta["dose"] == 2.0][0]
        compact["w"] = np.where(compact["unit"] == lone, 10.0, 1.0)
        sd = SurveyDesign(weights="w", weight_type="fweight")
        kw = dict(treatment_type="discrete", dvals=np.array([2.0]), survey_design=sd)
        on = _ef_fit(compact, **kw)
        off = _ef_fit(compact, monkeypatch, off=True, **kw)
        np.testing.assert_array_equal(on.dose_response_att.se, off.dose_response_att.se)
        rows = compact[compact["unit"] == lone]
        copies = [rows.assign(unit=10_000 + k, w=1.0) for k in range(10)]
        expanded = pd.concat([compact[compact["unit"] != lone]] + copies, ignore_index=True)
        exp = _ef_fit(expanded, **kw)
        np.testing.assert_allclose(on.dose_response_att.se, exp.dose_response_att.se, rtol=2e-3)

    @pytest.mark.parametrize("n_boot", [0, 99])
    def test_unequal_weights_screen_by_effective_df(self, monkeypatch, n_boot):
        """13 dose-1 peers, one at sampling weight 100: the pool's expectation
        factor exceeds 20 but its effective df do not, so sigma comes from
        the 200 controls."""
        from diff_diff import SurveyDesign
        from diff_diff.continuous_did import _error_pool

        data = _ef_panel({2: [1.0] * 13 + [2.0]}, n_never=200, seed=6)
        meta = data.groupby("unit")[["first_treat", "dose"]].first()
        heavy = meta.index[(meta["first_treat"] == 2) & (meta["dose"] == 1.0)][0]
        data["w"] = np.where(data["unit"] == heavy, 100.0, 1.0)
        sd = SurveyDesign(weights="w")
        kw = dict(
            treatment_type="discrete",
            dvals=np.array([1.0, 2.0]),
            survey_design=sd,
            n_bootstrap=n_boot,
            seed=2,
        )
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        # The peer pool alone: expectation factor above 20, effective df below.
        w_pe = np.where(np.arange(13) == 0, 100.0, 1.0)
        basis = (np.sqrt(w_pe) / np.linalg.norm(np.sqrt(w_pe)))[:, np.newaxis]
        _, den, df, _ = _error_pool(basis, np.ones(13), w_pe, w_pe, np.ones(13, bool), "pweight")
        assert den > 20 > df
        wide = data.pivot(index="unit", columns="period", values="outcome")
        dy_c = (wide[2] - wide[1]).loc[meta.index[meta["first_treat"] == 0]]
        s2 = float(np.sum((dy_c - dy_c.mean()) ** 2)) / (len(dy_c) - 1)
        if n_boot == 0:
            np.testing.assert_allclose(
                on.dose_response_att.se[1] ** 2,
                off.dose_response_att.se[1] ** 2 + s2,
                rtol=1e-10,
            )
        else:
            assert on.dose_response_att.se[1] > off.dose_response_att.se[1]

    def test_satterthwaite_df_equal_weights(self):
        """Equal weights: the effective df equal the residual df."""
        from diff_diff.continuous_did import _error_pool

        rng = np.random.default_rng(0)
        X = np.column_stack([np.ones(30), rng.normal(size=30)])
        basis = np.linalg.qr(X)[0]
        w = np.ones(30)
        _, den, df, _ = _error_pool(basis, rng.normal(size=30), w, w, np.ones(30, bool), None)
        np.testing.assert_allclose([den, df], [28.0, 28.0], rtol=1e-10)

    def test_covariate_fallback_uses_the_solved_rank(self, monkeypatch):
        """Covariates x and x + 1.5e-7 z: the solve keeps one of the two
        directions, so 22 controls leave 20 residual df for the control pool
        (a basis of every finite coefficient would count 19 and withhold).
        Guard off: with it, Note #17 withholds such a cell whole."""
        import diff_diff.continuous_did as cdid

        monkeypatch.setattr(ContinuousDiD, "_covariate_guard", False)

        data = _ef_panel({2: [1.0] * 4 + [2.0] * 3}, n_never=22, x=True, seed=4)
        rng = np.random.default_rng(8)
        z = pd.Series(np.sign(rng.normal(size=data["unit"].nunique())))
        # (The treated units tell the two apart, so their own curve is identified.)
        treated = data["first_treat"] > 0
        data["x2"] = data["x"] + np.where(treated, data["unit"] % 3, 1.5e-7 * data["unit"].map(z))
        pools = []
        orig = cdid._error_pool

        def spy(basis, resid, fit_w, w, rows, weight_type):
            out = orig(basis, resid, fit_w, w, rows, weight_type)
            pools.append((len(resid), out[2]))
            return out

        monkeypatch.setattr(cdid, "_error_pool", spy)
        res = _ef_fit(
            data, covariates=["x", "x2"], treatment_type="discrete", dvals=np.array([1.0, 2.0])
        )
        control_df = [df for n, df in pools if n == 22]
        assert control_df and np.allclose(control_df, 20.0)
        assert np.isfinite(res.dose_response_att.se[1])

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_rule3_withholds_every_dose_target(self, n_boot):
        """Default cubic on four doses (6, 6, 6, 1 units), 20 controls: no
        pool reaches 20 df, so every ATT(d), ACRT(d) and overall ACRT has NaN
        inference; the binarized ATT keeps its interval (19 treated units)."""
        data = _ef_panel({2: [0.7] * 6 + [1.4] * 6 + [2.1] * 6 + [2.8]}, periods=(1, 2), n_never=20)
        res = _ef_fit(data, dvals=np.array([0.7, 1.4, 2.1, 2.8]), n_bootstrap=n_boot, seed=1)
        for curve in (res.dose_response_att, res.dose_response_acrt):
            _assert_curve_nan_inference(curve)
        assert np.isfinite(res.dose_response_att.effects).all()
        assert np.isfinite(res.overall_acrt)
        assert_nan_inference(
            {
                "se": res.overall_acrt_se,
                "t_stat": res.overall_acrt_t_stat,
                "p_value": res.overall_acrt_p_value,
                "conf_int": res.overall_acrt_conf_int,
            }
        )
        assert np.isfinite([res.se, res.p_value, *res.conf_int]).all()

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_covariates(self, monkeypatch, method):
        # Two units at dose 2 identify its level and its slope in x, exactly.
        spec = {2: self.DISC[2] + [2.0]}
        data = _ef_panel(spec, n_never=40, x=True)
        kw = dict(
            treatment_type="discrete",
            dvals=np.array([2.0]),
            covariates=["x"],
            estimation_method=method,
        )
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        assert on.dose_response_att.se[0] > 1.5 * off.dose_response_att.se[0]

    def test_psu_design_adds_the_term(self, monkeypatch):
        """At a unit alone at its dose the raw residual is zero: with one unit per
        PSU the added part is its error variance, but for the PSU centring."""
        from diff_diff import SurveyDesign

        data = _ef_panel(self.DISC, n_never=30)
        data["w"] = 1.0
        data["psu"] = data["unit"]
        sd = SurveyDesign(weights="w", psu="psu")
        kw = dict(treatment_type="discrete", dvals=np.array([2.0]), survey_design=sd)
        plain = _ef_fit(data, treatment_type="discrete", dvals=np.array([2.0]))
        on = _ef_fit(data, **kw)
        off = _ef_fit(data, monkeypatch, off=True, **kw)
        assert on.dose_response_att.se[0] > 1.5 * off.dose_response_att.se[0]
        assert on.dose_response_att.se[0] == pytest.approx(plain.dose_response_att.se[0], rel=0.1)


def _ef_messages(data, **kw):
    survey_design = kw.pop("survey_design", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ContinuousDiD(**kw).fit(
            data, "outcome", "unit", "period", "first_treat", "dose", survey_design=survey_design
        )
    return [str(w.message) for w in caught if "fits a treated unit exactly" in str(w.message)]


class TestExactFitWarning:
    def test_not_yet_treated_names_the_control_role(self):
        """Cohort 3's singleton at dose 3 is a not-yet-treated control in (2, 2)."""
        spec = {2: [1.0] * 10 + [2.0] * 10 + [3.0] * 10, 3: [1.0] * 10 + [2.0] * 10 + [3.0]}
        data_nt = _ef_panel(spec, periods=(1, 2, 3))
        msgs = _ef_messages(data_nt, treatment_type="discrete", control_group="not_yet_treated")
        assert len(msgs) == 1 and "control role is not included" in msgs[0]
        msgs_nt = _ef_messages(data_nt, treatment_type="discrete")
        assert len(msgs_nt) == 1 and "control role" not in msgs_nt[0]

    def test_psu_design_names_the_added_variance(self):
        from diff_diff import SurveyDesign

        data = _ef_panel(TestExactFitVariance.DISC)
        data["w"] = 1.0
        data["psu"] = data["unit"]
        msgs = _ef_messages(
            data, treatment_type="discrete", survey_design=SurveyDesign(weights="w", psu="psu")
        )
        assert len(msgs) == 1 and "add a model-based variance" in msgs[0]
        assert "shock shared within a sampling unit" in msgs[0]
        assert "understated" not in msgs[0]


# ---------------------------------------------------------------------------
# Control influence function on the outcome solve's directions (issue #1006)
# ---------------------------------------------------------------------------


def _near_collinear_panel(treated):
    """Controls on x1 = z, x2 = z + 2**-17 u; ``treated`` lists (dose, z, u, dy)."""
    rows, uid = [], 0
    for z in (-1, 1):
        for u in (-1, 1):
            for k in range(8):
                dy = 1.0 if k < 4 else -1.0
                rows += [(uid, 1, 0, 0.0, 0.0, z, z + 2**-17 * u)]
                rows += [(uid, 2, 0, 0.0, dy, z, z + 2**-17 * u)]
                uid += 1
    for dose, z, u, dy in treated:
        rows += [(uid, 1, 2, dose, 0.0, z, z + 2**-17 * u)]
        rows += [(uid, 2, 2, dose, dy, z, z + 2**-17 * u)]
        uid += 1
    return pd.DataFrame(
        rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x1", "x2"]
    )


class TestControlInfluenceDirections:
    """The control influence function inverts the control Gram on the
    directions the outcome solve kept, so a nearly collinear pair the solve
    keeps (singular-value ratio between 1e-7 and 1e-5) is in the variance
    too (issue #1006)."""

    def _fit(self, data, **kw):
        kw.setdefault("estimation_method", "reg")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ContinuousDiD(**kw).fit(
                data, "outcome", "unit", "period", "first_treat", "dose", covariates=["x1", "x2"]
            )

    def test_issue_1006_panel_matches_the_full_design(self):
        doses = np.linspace(0.5, 2.0, 32)
        treated = [
            (doses[k], -1 if k % 2 == 0 else 1, 1 if k < 28 else -1, 0.38) for k in range(32)
        ]
        data = _near_collinear_panel(treated)
        res = self._fit(data, degree=1)
        assert res.att == pytest.approx(0.38, abs=1e-9)
        # Full-design score (the issue's table); the reduced inverse gave 0.1768.
        assert res.se == pytest.approx(0.2210, abs=5e-5)
        # Covariates of tiny magnitude: the score is formed without the inverse.
        tiny = data.assign(x1=data["x1"] * 2.0**-496, x2=data["x2"] * 2.0**-496)
        assert self._fit(tiny, degree=1).se == pytest.approx(res.se, rel=1e-6)

    @pytest.mark.parametrize("n_boot", [0, 999])
    def test_lone_unit_on_a_profile_two_controls_share(self, n_boot):
        """42 controls: 20 at (z, u) = (-1, 0), 20 at (1, 0), 2 at (0, 1), each
        split between outcome changes -1 and +1; one treated unit at (0, 1)
        with change 2.2. The counterfactual is the two matching controls'
        mean (variance 1/2) and the exact-fit term pools the 39 control df
        (42/39): SE = sqrt(42/39 + 1/2)."""
        rows, uid = [], 0
        for (z, u), n in (((-1, 0), 20), ((1, 0), 20), ((0, 1), 2)):
            for k in range(n):
                dy = -1.0 if k % 2 == 0 else 1.0
                x2 = z + 2**-17 * u
                rows += [(uid, 1, 0, 0.0, 0.0, z, x2), (uid, 2, 0, 0.0, dy, z, x2)]
                uid += 1
        rows += [(uid, 1, 2, 1.0, 0.0, 0, 2**-17), (uid, 2, 2, 1.0, 2.2, 0, 2**-17)]
        data = pd.DataFrame(
            rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x1", "x2"]
        )
        res = self._fit(data, treatment_type="discrete", n_bootstrap=n_boot, seed=1)
        target = np.sqrt(42 / 39 + 0.5)
        se = res.dose_response_att.se[0]
        if n_boot == 0:
            assert se == pytest.approx(target, rel=1e-8)
            es = _es(res)
            assert es.loc[0, "se"] == pytest.approx(target, rel=1e-8)
        else:
            # Seeded draws: within 10% of the target here (eight seeds gave
            # 0.94 to 1.03 of it), while the reduced control score, about
            # 1.05 with the plug-in (0.84 of the target), falls outside.
            assert 0.9 * target < se < 1.1 * target
            assert 0.9 * target < _es(res).loc[0, "se"] < 1.1 * target

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("fractions", [(1.0, 0.2, 0.5, 0.0), (0.0, 0.8, 0.3, 1.0)])
    def test_dr_se_is_invariant_to_an_exact_recoding(self, fractions, n_boot):
        """x1 = z, x2 = z + 2**-16 u span the same space as (z, u), and the
        outcome and propensity fits keep both directions, so every dr SE is
        the same. With the rank-guarded inverses they were not: 0.041 against
        0.120 for ATT(1) on the first panel."""
        profiles = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        rows, uid, rng = [], 0, np.random.default_rng(0)
        for (z, u), n in zip(profiles, (18, 18, 4, 4)):
            a = 1.0 if z == -1 else 0.1
            for k in range(n):
                rows += [
                    (uid, 1, 0, 0.0, 0.0, z, u),
                    (uid, 2, 0, 0.0, a if k % 2 == 0 else -a, z, u),
                ]
                uid += 1
        for (z, u), n, frac in zip(profiles, (2, 10, 38, 2), fractions):
            for k in range(n):
                d = 1.0 if k < round(n * frac) else 2.0
                y = 0.11 * d - 0.03 + 0.05 * rng.normal()
                rows += [(uid, 1, 2, d, 0.0, z, u), (uid, 2, 2, d, y, z, u)]
                uid += 1
        data = pd.DataFrame(
            rows, columns=["unit", "period", "first_treat", "dose", "outcome", "z", "u"]
        )
        near = data.assign(x1=data["z"], x2=data["z"] + 2**-16 * data["u"])
        exact = data.assign(x1=data["z"], x2=data["u"])
        kw = dict(treatment_type="discrete", n_bootstrap=n_boot, seed=1)

        def ses(frame, method):
            res = self._fit(frame, estimation_method=method, **kw)
            return np.r_[
                res.dose_response_att.se,
                res.dose_response_acrt.se,
                res.se,
                res.overall_acrt_se,
                _es(res).loc[0, "se"],
            ]

        dr = ses(near, "dr")
        assert np.all(dr > 0)
        np.testing.assert_allclose(dr, ses(exact, "dr"), rtol=1e-7)
        # ACRT(2) does not see the dr augmentation: reg and dr share its SE.
        np.testing.assert_allclose(dr[3], ses(near, "reg")[3], rtol=1e-7)


@pytest.mark.parametrize("n_boot", [0, 199])
def test_dr_se_does_not_depend_on_a_covariates_scale(n_boot):
    """x1 = z, x2 = c (z + 2**-16 u): with c = 2**-37 the propensity solve cut
    the second direction and the estimate and the score had different ranks
    (SE 0.424 for the score's rank 3, 0.464 for the fit's rank 2)."""
    rows, uid = [], 0
    profiles = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for g, counts, effect in ((0, (18, 18, 4, 4), 0.0), (2, (2, 10, 38, 2), 2.0588)):
        for (z, u), n in zip(profiles, counts):
            for _ in range(n):
                dose = float(g > 0)
                rows += [(uid, 1, g, dose, 0.0, z, u), (uid, 2, g, dose, z * u + effect, z, u)]
                uid += 1
    data = pd.DataFrame(
        rows, columns=["unit", "period", "first_treat", "dose", "outcome", "z", "u"]
    )
    kw = dict(treatment_type="discrete", estimation_method="dr")
    want = _cid_fit(data, ["z", "u"], n_boot, **kw)
    for c in (1.0, 2.0**-37, 2.0**-60):
        near = data.assign(x1=data["z"], x2=c * (data["z"] + 2.0**-16 * data["u"]))
        got = _cid_fit(near, ["x1", "x2"], n_boot, **kw)
        np.testing.assert_allclose([got.att, got.se], [want.att, want.se], rtol=1e-6)
        np.testing.assert_allclose(_es(got).loc[0, "se"], want.se, rtol=1e-6)


@pytest.mark.parametrize("trim, before", [(0.4, 0.06569), (0.01, None)])
def test_dr_se_with_clipped_propensities_matches_refitting(trim, before):
    """Treated/control counts (20/160, 40/80, 80/40) at x = -1, 0, 1. The
    reference refits (and clips again) with one copy of a unit left out of a
    replicated panel, a finite difference in that unit's weight."""
    rows, uid = [], 0
    for x, n_t, n_c in ((-1.0, 20, 160), (0.0, 40, 80), (1.0, 80, 40)):
        for g, n in ((2, n_t), (0, n_c)):
            for _ in range(n):
                dose, dy = float(g > 0), x * x + 0.18 * (g > 0)
                rows += [(uid, 1, g, dose, 0.0, x), (uid, 2, g, dose, dy, x)]
                uid += 1
    data = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x"])
    kw = dict(treatment_type="discrete", estimation_method="dr", pscore_trim=trim)
    res = _cid_fit(data, ["x"], **kw)
    m = 8
    big = pd.concat([data.assign(unit=data["unit"] + j * uid) for j in range(m)])
    base = _cid_fit(big, ["x"], **kw).att
    var = 0.0
    units = data[data["period"] == 1].groupby(["x", "first_treat"])["unit"].agg(["first", "size"])
    for unit, size in units.itertuples(index=False):
        loo = _cid_fit(big[big["unit"] != unit], ["x"], **kw).att
        var += size * (m * (base - loo)) ** 2
    np.testing.assert_allclose(res.se, np.sqrt(var), rtol=5e-3)
    np.testing.assert_allclose(_es(res).loc[0, "se"], res.se, rtol=1e-10)
    if before is not None:
        assert res.se > 1.05 * before


def test_dr_score_keeps_the_directions_the_logit_solved(monkeypatch):
    """s separates 2,000 of 10,000 units, so the logit's last solves give them
    weights near zero, and the direction u adds to x2 is about 1e-12 of x2 on
    the others. The solves keep it and so must the score: the fit is that of
    the same model with x2 - x1 as the covariate. Guard off: with it, the
    outcome solve's own truncated direction withholds the cell."""
    monkeypatch.setattr(ContinuousDiD, "_covariate_guard", False)
    rows, uid = [], 0
    for s, n_t, n_c in ((0.0, 1000, 1000), (-1.0, 0, 250), (1.0, 250, 0)):
        for z in (-1, 1):
            for u in (-1, 1):
                x1 = (0.001 if s == 0 else 1.0) * z
                x2 = x1 + 2.0**-23 * (5e-6 if s == 0 else 1.0) * u
                for g, n in ((2, n_t), (0, n_c)):
                    dy, dose = u * (s == 0) + 0.042 * (g > 0), float(g > 0)
                    for _ in range(n):
                        rows += [
                            (uid, 1, g, dose, 0.0, s, x1, x2),
                            (uid, 2, g, dose, dy, s, x1, x2),
                        ]
                        uid += 1
    cols = ["unit", "period", "first_treat", "dose", "outcome", "s", "x1", "x2"]
    kw = dict(treatment_type="discrete", estimation_method="dr")
    data = pd.DataFrame(rows, columns=cols)
    data["u"] = (data["x2"] - data["x1"]) * 2.0**23
    res = _cid_fit(data, ["s", "x1", "x2"], **kw)
    want = _cid_fit(data, ["s", "x1", "u"], **kw)
    np.testing.assert_allclose([res.att, res.se], [want.att, want.se], rtol=1e-4)


def _truncated_panel(gap, cohorts=(2,), periods=(1, 2)):
    """Unbalanced (z, u) profiles with x2 = z + gap * u: at gap = 2**-23 the
    rank check keeps both columns and the outcome solve drops a direction.
    Cohort 3, when asked for, is compared with the same controls."""
    rng = np.random.default_rng(0)
    rows, uid = [], 0
    for g, counts in [(0, (20, 20, 20, 20))] + [(g, (8, 24, 12, 28)) for g in cohorts]:
        for (z, u), n in zip(((-1, -1), (-1, 1), (1, -1), (1, 1)), counts):
            for k in range(n):
                dose = 0.0 if g == 0 else 1.0 + k % 4 / 2
                e = 0.5 * u + 0.3 * dose + 0.5 * rng.normal()
                for t in periods:
                    y = e * (t >= max(g, 2)) + 0.1 * rng.normal()
                    rows.append((uid, t, g, dose, y, float(z), z + gap * u))
                uid += 1
    return pd.DataFrame(
        rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x1", "x2"]
    )


_TRUNCATED = "dropped a direction in which they differ"


class TestTruncatedCovariateDirection:
    """A covariate direction the outcome solve drops although its rank check
    kept every column: the cell is withheld whole (Note #17)."""

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("treatment_type", ["discrete", "continuous"])
    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_every_target_is_withheld(self, method, treatment_type, n_boot):
        kw = dict(estimation_method=method, treatment_type=treatment_type, n_bootstrap=n_boot)
        est = ContinuousDiD(seed=1, rank_deficient_action="silent", **kw)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(
                _truncated_panel(2.0**-23),
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                covariates=["x1", "x2"],
            )
        hits = [str(w.message) for w in caught if _TRUNCATED in str(w.message)]
        assert len(hits) == 1
        assert "(2, 2)" in hits[0] and "(x1, x2)" in hits[0]
        assert np.isnan([res.att, res.overall_acrt]).all()
        for curve in (res.dose_response_att, res.dose_response_acrt):
            assert np.isnan(curve.effects).all()
            _assert_curve_nan_inference(curve)
        assert_nan_inference(
            {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
        )
        es = _es(res)
        assert np.isnan(es.loc[0, "att"]) and np.isnan(es.loc[0, "se"])

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_a_wider_gap_is_estimated(self, method):
        """One step above the cutoff the solve keeps the direction: the fit
        equals the one coded without near collinearity, with no warning."""
        data = _truncated_panel(2.0**-21)
        kw = dict(treatment_type="discrete", estimation_method=method)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            near = ContinuousDiD(**kw).fit(
                data, "outcome", "unit", "period", "first_treat", "dose", covariates=["x1", "x2"]
            )
        assert not any(_TRUNCATED in str(w.message) for w in caught)
        coded = data.assign(x2=(data["x2"] - data["x1"]) * 2.0**21)
        exact = _cid_fit(coded, ["x1", "x2"], **kw)
        np.testing.assert_allclose([near.att, near.se], [exact.att, exact.se], rtol=1e-5)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_universal_reference_cell_stays_zero(self, method):
        data = _truncated_panel(2.0**-23, cohorts=(3,), periods=(1, 2, 3))
        res = _cid_fit(
            data,
            ["x1", "x2"],
            treatment_type="discrete",
            estimation_method=method,
            base_period="universal",
        )
        es = _es(res)
        assert es.loc[-1, "att"] == 0.0
        assert np.isnan(es.loc[[-2, 0], "att"]).all()


class TestDroppedNearlyCollinearCovariate:
    """The rank check drops a nearly collinear column: the cell is withheld
    whole unless the column is a duplicate up to rounding (Note #17)."""

    @staticmethod
    def _msgs(data, covariates, **kw):
        msgs: list = []
        kw.setdefault("treatment_type", "discrete")
        return _cid_fit(data, covariates, record=msgs, **kw), _note17(msgs)

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("gap", [2.0**-26, 2.0**-34])
    def test_a_real_difference_is_withheld(self, gap, method, n_boot):
        for order in (["x1", "x2"], ["x2", "x1"]):
            res, (msg,) = self._msgs(
                _truncated_panel(gap), order, estimation_method=method, n_boot=n_boot
            )
            assert _TRUNCATED in msg and "(2, 2)" in msg and "(x1, x2)" in msg
            assert np.isnan([res.att, res.overall_acrt]).all()
            _nan_inf(res.se, res.t_stat, res.p_value, res.conf_int)
            for curve in (res.dose_response_att, res.dose_response_acrt):
                assert np.isnan(curve.effects).all()
                _assert_curve_nan_inference(curve)
            assert np.isnan(_es(res).loc[0, "att"])

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_a_common_shift_does_not_hide_a_difference(self, method, n_boot):
        data = _truncated_panel(2.0**-34)
        for c in ("x1", "x2"):
            shifted = data[c] + 1024.0
            assert ((shifted - 1024.0) == data[c]).all()
            data[c] = shifted
        res, (msg,) = self._msgs(data, ["x1", "x2"], estimation_method=method, n_boot=n_boot)
        assert _TRUNCATED in msg and np.isnan([res.att, res.overall_acrt]).all()
        _nan_inf(res.se, res.t_stat, res.p_value, res.conf_int)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_cancelling_offsets_do_not_hide_a_difference(self, method):
        """x9 = sum(x1..x8) + 2**-31 u; offsets of +-32768 on x1..x8 cancel in
        the sum and keep every value exactly."""
        rng = np.random.default_rng(0)
        X = rng.choice([-1.0, 1.0], size=(240, 8))
        u = rng.choice([-1.0, 1.0], size=240)
        names = tuple(f"x{k}" for k in range(1, 10))
        for offset in (0.0, 32768.0):
            Z = X + offset * np.tile([1.0, -1.0], 4)
            Z = np.column_stack([Z, X.sum(axis=1) + 2.0**-31 * u])
            cov = [dict(zip(names, Z[rows].T)) for rows in (slice(0, 120), slice(120, 240))]
            data = _cid_panel(
                [(2, [1.0, 2.0] * 60, cov[0]), (0, [0.0] * 120, cov[1])], cov_names=names
            )
            res, (msg,) = self._msgs(data, list(names), estimation_method=method)
            assert _TRUNCATED in msg and np.isnan(res.att)

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("treated_gap, far", [(0.1, 0.0), (2.0**-20, 1e8)])
    def test_a_rounded_sum_of_nearly_collinear_covariates(self, treated_gap, far, method, n_boot):
        """x3 = x1 + x2 with x1, x2 nearly collinear among the controls. Treated
        units that spread more (the controls pin the relation down poorly), or
        two far-out ones (they swamp a fit on all units): still a duplicate."""
        x, u = np.random.default_rng(5).normal(size=(2, 152))
        treated = np.arange(152) >= 80
        if far:
            x[[80, 81]], u[[80, 81]] = (far, -far), 0.0
        x2 = x + np.where(treated, treated_gap, 2.0**-20) * u
        cov = {"x1": x, "x2": x2, "x3": x + x2}
        data = _cid_panel(
            [
                (2, [1.0, 2.0] * 36, {k: v[treated] for k, v in cov.items()}),
                (0, [0.0] * 80, {k: v[~treated] for k, v in cov.items()}),
            ],
            cov_names=("x1", "x2", "x3"),
        )
        kw = dict(estimation_method=method, n_boot=n_boot)
        three, msgs = self._msgs(data, ["x1", "x2", "x3"], **kw)
        two, _ = self._msgs(data, ["x1", "x2"], **kw)
        assert not msgs
        assert np.isfinite([two.att, two.se]).all()
        np.testing.assert_allclose([three.att, three.se], [two.att, two.se], rtol=1e-5)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize(
        "copy",
        [
            lambda x: 3 * x / 7,
            lambda x: (x - x.mean()) / x.std(),
            lambda x: ((x * 1.8 + 32) - 32) / 1.8,
            lambda x: 1 - x / 1e3,
        ],
    )
    @pytest.mark.parametrize("sparse", [False, True])
    def test_a_duplicate_changes_nothing(self, copy, method, sparse):
        data = _covid_golden_panel()
        if sparse:
            data["x"] = data["x"].where(data["unit"] % 4 == 0, 0.0)
        data["x2"] = copy(data["x"])
        kw = dict(estimation_method=method, treatment_type="continuous")
        res, msgs = self._msgs(data, ["x", "x2"], **kw)
        one, _ = self._msgs(data, ["x"], **kw)
        assert not msgs
        np.testing.assert_allclose(
            [res.att, res.se, res.overall_acrt, res.overall_acrt_se],
            [one.att, one.se, one.overall_acrt, one.overall_acrt_se],
            rtol=1e-8,
        )

    def test_a_float32_copy_is_withheld(self):
        data = _covid_golden_panel()
        data["x2"] = data["x"].astype(np.float32).astype(float)
        res, (msg,) = self._msgs(data, ["x", "x2"], treatment_type="continuous")
        assert _TRUNCATED in msg and np.isnan(res.att)

    def test_an_outlier_does_not_hide_a_difference(self):
        data = _truncated_panel(2.0**-26)
        for c in ("x1", "x2"):
            data.loc[data["unit"] < 2, c] = 1e4
        res, (msg,) = self._msgs(data, ["x1", "x2"])
        assert _TRUNCATED in msg and np.isnan(res.att)

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_outliers_do_not_hide_a_float32_copy(self, method, n_boot):
        """Two control and two treated profiles at +-1e6: the rounding allowed
        for them is not allowed for the others."""
        data = _truncated_panel(2.0**-26)
        data.loc[data["unit"].isin([0, 80]), "x2"] = 1e6
        data.loc[data["unit"].isin([1, 81]), "x2"] = -1e6
        data["x3"] = data["x2"].astype(np.float32).astype(float)
        res, (msg,) = self._msgs(
            data,
            ["x2", "x3"],
            estimation_method=method,
            n_boot=n_boot,
            rank_deficient_action="silent",
        )
        assert _TRUNCATED in msg and np.isnan([res.att, res.overall_acrt]).all()
        _nan_inf(res.se, res.t_stat, res.p_value, res.conf_int)

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("one_side", [False, True])
    def test_many_large_values_do_not_hide_a_float32_copy(self, method, n_boot, one_side):
        """Every sixth unit at +-2**14 or at 2**17, exact in float32; the
        others at 1 +- 2**-26, which float32 does not resolve."""
        data = _truncated_panel(2.0**-26)
        u = np.sign(data["x2"] - data["x1"])
        far = data["unit"] % 6 == 0
        data["x"] = np.where(far, 2.0**17 if one_side else 2.0**14 * data["x1"], 1 + 2.0**-26 * u)
        data["copy"] = data["x"].astype(np.float32).astype(float)
        assert (data.loc[far, "copy"] == data.loc[far, "x"]).all()
        kw = dict(estimation_method=method, n_boot=n_boot, rank_deficient_action="silent")
        res, (msg,) = self._msgs(data, ["x", "copy"], **kw)
        assert _TRUNCATED in msg and np.isnan([res.att, res.overall_acrt]).all()
        _nan_inf(res.se, res.t_stat, res.p_value, res.conf_int)
        data["u"] = (data["x"] - data["copy"]) * 2.0**26
        coded, msgs = self._msgs(data, ["copy", "u"], **kw)
        assert not msgs and np.isfinite([coded.att, coded.se]).all()

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_a_rounded_sum_with_far_out_pairs(self, method, n_boot):
        """x3 = x1 + x2, x1 and x2 nearly collinear among the controls and
        eight treated units at +-5e5: for some draws and column orders no plain
        fit of the relation meets every unit's rounding."""
        for seed in range(6):
            x, u = np.random.default_rng(seed).normal(size=(2, 152))
            treated = np.arange(152) >= 80
            gap = np.where(treated, 0.1, 2.0**-20) * u
            x[80:88] = np.tile([5e5, -5e5], 4)
            gap[80:88] = np.tile([0.1, -0.07], 4)
            cov = {"x1": x, "x2": x + gap}
            cov["x3"] = cov["x1"] + cov["x2"]
            data = _cid_panel(
                [
                    (2, [1.0, 2.0] * 36, {k: v[treated] for k, v in cov.items()}),
                    (0, [0.0] * 80, {k: v[~treated] for k, v in cov.items()}),
                ],
                cov_names=("x1", "x2", "x3"),
            )
            kw = dict(estimation_method=method, n_boot=n_boot)
            two, _ = self._msgs(data, ["x1", "x2"], **kw)
            assert np.isfinite([two.att, two.se]).all()
            for order in (["x1", "x2", "x3"], ["x3", "x2", "x1"]):
                three, msgs = self._msgs(data, order, **kw)
                assert not msgs
                np.testing.assert_allclose([three.att, three.se], [two.att, two.se], rtol=1e-4)
                np.testing.assert_allclose(
                    _es(three).loc[0, ["att", "se"]].astype(float),
                    _es(two).loc[0, ["att", "se"]].astype(float),
                    rtol=1e-4,
                )

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_an_affine_copy_that_least_squares_misses(self, method, n_boot):
        """copy = 2 + 0.0015 x with one far unit per group: a relation within
        every unit's rounding exists, but no least-squares fit finds it."""
        x = np.r_[np.full(1800, 0.005), np.full(1800, 0.035), 1.0]
        cov = {"x": x, "copy": 2 + 0.0015 * x}
        both = {k: np.tile(v, 2) for k, v in cov.items()}
        data = _cid_panel(
            [(2, np.repeat([1.0, 2.0], len(x)), both), (0, np.zeros(len(x)), cov)],
            cov_names=("x", "copy"),
        )
        kw = dict(estimation_method=method, n_boot=n_boot)
        one, _ = self._msgs(data, ["x"], **kw)
        two, msgs = self._msgs(data, ["x", "copy"], **kw)
        assert not msgs and np.isfinite([one.att, one.se]).all()
        np.testing.assert_allclose([two.att, two.se], [one.att, one.se], rtol=1e-8)
        np.testing.assert_allclose(
            _es(two).loc[0, ["att", "se"]].astype(float),
            _es(one).loc[0, ["att", "se"]].astype(float),
            rtol=1e-8,
        )

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_an_exact_dependency_floats_miss_keeps_the_rules_by_target(self, method, n_boot):
        """copy = 2 + x / 2048 exactly among the controls and 0.5 more for every
        treated unit: the float fit misses the exact relation at the far unit,
        and ACRT(2) does not use the controls."""
        profile = np.array([2.0, 36.0, 1012.0]) / 1024
        xc = np.repeat(profile, [1800, 1800, 1])
        xt = np.tile(np.repeat(profile, [100, 100, 1]), 2)
        data = _cid_panel(
            [
                (2, np.repeat([1.0, 2.0], 201), {"x": xt, "copy": 2.5 + xt / 2048}),
                (0, np.zeros(len(xc)), {"x": xc, "copy": 2 + xc / 2048}),
            ],
            cov_names=("x", "copy"),
        )
        kw = dict(estimation_method=method, n_boot=n_boot)
        one, _ = self._msgs(data, ["x"], **kw)
        two, (msg,) = self._msgs(data, ["x", "copy"], **kw)
        assert _TRUNCATED not in msg and "outside the span" in msg
        assert np.isnan([two.att, two.se]).all()
        got, ref = two.dose_response_acrt, one.dose_response_acrt
        np.testing.assert_allclose(
            [got.effects[1], got.se[1]], [ref.effects[1], ref.se[1]], rtol=1e-8
        )
        assert np.isnan([got.effects[0], got.se[0]]).all()

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("exact", [True, False])
    def test_far_out_values_do_not_overflow_the_check(self, exact, method, n_boot):
        """2**-495 everywhere but two units at +-2**495 at each dose.
        Constant controls leave the exact rule. Controls that vary in the
        last bit are a real difference (a stress test: the slope it implies is
        beyond IC-23). Neither may abort the fit."""
        tiny = 2.0**-495
        xt = np.full(32, tiny)
        xt[[0, 16]], xt[[1, 17]] = 2.0**495, -(2.0**495)
        xc = np.full(32, tiny)
        if not exact:
            xc[::2] *= 1 + 2.0**-52
        doses = np.repeat([1.0, 2.0], 16)
        data = _cid_panel([(2, doses, {"x": xt}), (0, np.zeros(32), {"x": xc})])
        rng = np.random.default_rng(0)
        data["outcome"] = data["dose"] * (data["period"] == 2) + rng.normal(size=len(data))
        res, (msg,) = self._msgs(data, ["x"], estimation_method=method, n_boot=n_boot)
        assert (_TRUNCATED in msg) == (not exact) and np.isnan(res.att)
        att, acrt = res.dose_response_att, res.dose_response_acrt
        assert np.isnan([att.effects, att.se]).all()
        np.testing.assert_array_equal(np.isfinite([acrt.effects, acrt.se]), [[False, True]] * 2)

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("seed", [0, 2, 3])
    def test_a_rounded_sum_of_tiny_values_beside_far_units(self, seed, method, n_boot):
        """x3 = 2 x1 + 3 x2 at order 2**-430 but for eight treated units at
        +-0.5: the rounding allowed per unit spans 130 orders of magnitude."""
        rng, tiny = np.random.default_rng(seed), 2.0**-430
        x1 = tiny * rng.normal(size=152)
        x2 = x1 + tiny * np.r_[1e-5 * rng.normal(size=80), rng.normal(size=72)]
        far = np.r_[80:84, 116:120]
        x1[far] = np.tile([0.5, -0.5], 4)
        x2[far] = -x1[far]
        cov = {"x1": x1, "x2": x2, "x3": 2 * x1 + 3 * x2}
        data = _cid_panel(
            [
                (2, np.repeat([1.0, 2.0], 36), {k: v[80:] for k, v in cov.items()}),
                (0, np.zeros(80), {k: v[:80] for k, v in cov.items()}),
            ],
            cov_names=("x1", "x2", "x3"),
        )
        kw = dict(estimation_method=method, n_boot=n_boot)
        two, _ = self._msgs(data, ["x1", "x2"], **kw)
        three, msgs = self._msgs(data, ["x1", "x2", "x3"], **kw)
        assert not msgs and np.isfinite([two.att, two.se]).all()
        np.testing.assert_allclose([three.att, three.se], [two.att, two.se], rtol=1e-4)

    def test_treated_units_off_a_rounded_dependency(self):
        """x2 = 3 x1 / 7 among the controls (a duplicate up to rounding, not
        an exact dependency) and unrelated among the treated."""
        data = _truncated_panel(1.0)
        data["x1"] = data["x1"] + 0.1 * (data["unit"] % 10)
        treated = data["first_treat"] == 2
        data["x2"] = np.where(treated, data["x2"], 3 * data["x1"] / 7)
        res, (msg,) = self._msgs(data, ["x1", "x2"])
        assert _TRUNCATED in msg and np.isnan(res.att)

    def test_an_exact_dependency_keeps_the_rules_by_target(self):
        """The same panel with x2 = 2 x1 among the controls: exact, so the
        cell is not withheld as nearly collinear."""
        data = _truncated_panel(1.0)
        treated = data["first_treat"] == 2
        data["x2"] = np.where(treated, data["x2"], 2 * data["x1"])
        res, (msg,) = self._msgs(data, ["x1", "x2"])
        assert _TRUNCATED not in msg and "outside the span" in msg


def test_dr_warns_when_propensities_reach_the_solver_floor():
    """Fitted propensities within 1e-10 of 0 or 1: the dr SE is reported with
    a warning that it may be wrong (Note #5); moderate overlap has none."""
    text = "standard errors linearize that model and may be wrong"
    for far, expected in ((20.0, 1), (2.0, 0)):
        rows, uid = [], 0
        for s, n_t, n_c in (
            (-far, 0, 5),
            (-1.0, 10, 40),
            (0.0, 25, 25),
            (1.0, 40, 10),
            (far, 5, 0),
        ):
            for q in (-1, 1):
                x = q * (2.0**17 if abs(s) == far else 1.0)
                for g, n in ((2, n_t), (0, n_c)):
                    dy = 0.2 * (g > 0) + x * (abs(s) <= 1)
                    for _ in range(n):
                        rows += [(uid, 1, g, float(g > 0), 0.0, s, x)]
                        rows += [(uid, 2, g, float(g > 0), dy, s, x)]
                        uid += 1
        data = pd.DataFrame(
            rows, columns=["unit", "period", "first_treat", "dose", "outcome", "s", "x"]
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(treatment_type="discrete", estimation_method="dr").fit(
                data, "outcome", "unit", "period", "first_treat", "dose", covariates=["s", "x"]
            )
        hits = [str(w.message) for w in caught if text in str(w.message)]
        assert len(hits) == expected, far
        assert np.isfinite([res.att, res.se]).all()
        if hits:
            assert "(g=2, t=2) puts 20 of 320 units" in hits[0]


@pytest.mark.parametrize("trim, refit_se", [(1e-9, 0.2197), (0.01, 0.0843)])
def test_dr_se_with_controls_clipped_near_one(trim, refit_se):
    """Two controls with 1 - p about 3e-10: clipping at 1e-9 cuts their odds by
    71% though p barely changes, so they carry no propensity derivative. The
    references come from refitting with perturbed unit weights; the score that
    let these weights move gave 6.406 and 1.294."""
    rows, uid = [], 0
    for s, n_t, n_c in ((-1.0, 40, 160), (0.0, 80, 80), (1.0, 160, 40), (20.0, 3, 1)):
        for q in (-1.0, 1.0):
            x = q * (32 if s == 20 else 1)
            for g, n, dy in ((2, n_t, 0.3), (0, n_c, q if s == 20 else -32 * q / 280)):
                for _ in range(n):
                    rows += [(uid, 1, g, float(g > 0), 0.0, s, x)]
                    rows += [(uid, 2, g, float(g > 0), dy, s, x)]
                    uid += 1
    data = pd.DataFrame(
        rows, columns=["unit", "period", "first_treat", "dose", "outcome", "s", "x"]
    )
    kw = dict(treatment_type="discrete", estimation_method="dr", pscore_trim=trim)
    res = _cid_fit(data, ["s", "x"], **kw)
    assert res.att == pytest.approx(0.3, abs=1e-9)
    assert res.se == pytest.approx(refit_se, rel=0.03)
    assert _es(res).loc[0, "se"] == pytest.approx(res.se, rel=1e-10)
    boot = _cid_fit(data, ["s", "x"], n_boot=499, seed=1, **kw)
    assert boot.se == pytest.approx(refit_se, rel=0.2)


def test_dr_se_with_a_propensity_on_the_clipping_bound():
    """Fitted propensities 0.2, 0.5, 0.8: at pscore_trim = 0.2 rounding does
    not decide whether the bound clips; clearly above it, it does."""
    rows, uid = [], 0
    for x, n_t, n_c in ((-1.0, 20, 80), (0.0, 50, 50), (1.0, 80, 20)):
        for g, n in ((2, n_t), (0, n_c)):
            for _ in range(n):
                dose, dy = float(g > 0), x * x + 0.16 * (g > 0)
                rows += [(uid, 1, g, dose, 0.0, x), (uid, 2, g, dose, dy, x)]
                uid += 1
    data = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x"])
    kw = dict(treatment_type="discrete", estimation_method="dr")
    se = {
        t: _cid_fit(data, ["x"], pscore_trim=t, **kw).se
        for t in (0.19, 0.2 - 1e-14, 0.2, 0.2 + 1e-14, 0.2 + 1.5e-10, 0.2 + 1.9e-10, 0.2 + 1e-6)
    }
    for t in (0.2 - 1e-14, 0.2, 0.2 + 1e-14, 0.2 + 1.5e-10):
        np.testing.assert_allclose(se[t], se[0.19], rtol=1e-8)
    # 1.9e-10 changes the odds by 1.2e-9 of themselves, past the 1e-9 rule.
    np.testing.assert_allclose(se[0.2 + 1.9e-10], se[0.2 + 1e-6], rtol=1e-4)
    assert se[0.2 + 1e-6] > 1.25 * se[0.2]


# Golden values for TestCovariateIdentification, captured from the tree before
# the covariate identification guard (REGISTRY ContinuousDiD Note #17). Order:
# ATT(d), SE ATT(d), ACRT(d), SE ACRT(d) at dvals [1.2, 1.8, 2.4]; overall ATT,
# its SE, overall ACRT, its SE. The SEs of the dose curve and overall ACRT were
# recaptured with the leverage correction (Note #18); nothing else moved.
_COVID_ANALYTICAL = {
    None: [
        2.1939912777552992,
        3.4554229457502785,
        4.615246937072434,
        0.388436406080595,
        0.27874452638232844,
        0.30775427108125064,
        2.7198009236764964,
        1.75134217620219,
        2.381108668100419,
        1.7451762194009057,
        0.5410514768444176,
        0.45622408312879736,
        3.9120856659755727,
        0.2511981195822505,
        2.5615474191538676,
        0.5292645528733719,
    ],
    "reg": [
        2.2082763828200935,
        3.524352357717911,
        4.517540435986325,
        0.30646859924797826,
        0.28597979024420744,
        0.29917201669747356,
        3.28153717562016,
        1.5148847258388787,
        2.205244186855483,
        1.4563206725111586,
        0.583127746371929,
        0.5217460379475001,
        3.8804273301317163,
        0.23423296527704074,
        2.667842353129849,
        0.5648864829188721,
    ],
    "dr": [
        2.2113532414923736,
        3.527429216390191,
        4.520617294658605,
        0.3075530342946207,
        0.2854663971681998,
        0.2991360090037131,
        3.28153717562016,
        1.5148847258388787,
        2.205244186855483,
        1.4563206725111586,
        0.583127746371929,
        0.5217460379475001,
        3.8835041888039963,
        0.23404701917900422,
        2.667842353129849,
        0.5648864829188721,
    ],
}
_COVID_BOOTSTRAP = {
    "numpy": {
        None: [
            2.1939912777552992,
            3.4554229457502785,
            4.615246937072434,
            0.4709987602427672,
            0.2913595931617509,
            0.3159237940327087,
            2.7198009236764964,
            1.75134217620219,
            2.381108668100419,
            2.0418765471208684,
            0.5081836952648687,
            0.4174906934384494,
            3.9120856659755727,
            0.27429550287014226,
            2.5615474191538676,
            0.6394140007985123,
        ],
        "reg": [
            2.2082763828200935,
            3.524352357717911,
            4.517540435986325,
            0.32127401353706875,
            0.314715655621765,
            0.32381525586960536,
            3.28153717562016,
            1.5148847258388787,
            2.205244186855483,
            1.3815209960588544,
            0.5210463717561756,
            0.4043539662620354,
            3.8804273301317163,
            0.2602493829626445,
            2.667842353129849,
            0.5108395159218315,
        ],
        "dr": [
            2.2113532414923736,
            3.527429216390191,
            4.520617294658605,
            0.3224622335543598,
            0.3129351316089322,
            0.32245027710966506,
            3.28153717562016,
            1.5148847258388787,
            2.205244186855483,
            1.3815209960588544,
            0.5210463717561756,
            0.4043539662620354,
            3.8835041888039963,
            0.25921478899916545,
            2.667842353129849,
            0.5108395159218315,
        ],
    },
    "rust": {
        None: [
            2.193991277755292,
            3.4554229457502688,
            4.615246937072434,
            0.39947443281828543,
            0.23951592058623913,
            0.24595767125100693,
            2.719800923676478,
            1.751342176202198,
            2.38110866810044,
            1.769252826877818,
            0.4551174099744142,
            0.402311244030902,
            3.9120856659755727,
            0.24537254846505357,
            2.5615474191538743,
            0.5301882833234592,
        ],
        "reg": [
            2.2082763828200935,
            3.5243523577179108,
            4.517540435986325,
            0.26481582204987736,
            0.259688821180542,
            0.28578898693563853,
            3.28153717562016,
            1.5148847258388787,
            2.205244186855483,
            1.5617757378536476,
            0.5952733685192105,
            0.5044739851564488,
            3.8804273301317163,
            0.22484318583217552,
            2.667842353129849,
            0.5706605236238298,
        ],
        "dr": [
            2.2113532414923736,
            3.527429216390191,
            4.520617294658605,
            0.2644929649297955,
            0.25812768807428005,
            0.2855912637459708,
            3.28153717562016,
            1.5148847258388787,
            2.205244186855483,
            1.5617757378536476,
            0.5952733685192105,
            0.5044739851564488,
            3.8835041888039963,
            0.2242643671387889,
            2.667842353129849,
            0.5706605236238298,
        ],
    },
}


def _covid_golden_panel():
    return _ef_panel(
        {2: list(np.linspace(1.0, 3.0, 40)), 3: list(np.linspace(1.0, 3.0, 40))},
        periods=(1, 2, 3),
        n_never=40,
        x=True,
        seed=7,
    )


def _covid_golden_fit(method, n_boot):
    kw = dict(n_bootstrap=n_boot, seed=1, dvals=np.array([1.2, 1.8, 2.4]))
    fit_kw = {}
    if method is not None:
        kw["estimation_method"] = method
        fit_kw["covariates"] = ["x"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = ContinuousDiD(**kw).fit(
            _covid_golden_panel(), "outcome", "unit", "period", "first_treat", "dose", **fit_kw
        )
    return np.array(
        [
            *r.dose_response_att.effects,
            *r.dose_response_att.se,
            *r.dose_response_acrt.effects,
            *r.dose_response_acrt.se,
            r.att,
            r.se,
            r.overall_acrt,
            r.overall_acrt_se,
        ]
    )


def _cid_panel(groups, periods=(1, 2), seed=0, cov_names=("x",)):
    """Panel from ``[(cohort, doses, {name: values})]``, cohort 0 = never
    treated; outcome a_i + 0.5 t + 1{t>=g} 2 d + 0.5 t sum(covariates) + e."""
    rng = np.random.default_rng(seed)
    rows, uid = [], 0
    for g, doses, covs in groups:
        for k, d in enumerate(doses):
            a = rng.normal()
            cv = [float(covs[n][k]) for n in cov_names]
            for t in periods:
                y = a + 0.5 * t + (2.0 * d if g and t >= g else 0.0) + 0.5 * t * sum(cv)
                rows.append((uid, t, g, float(d), y + rng.normal(), *cv))
            uid += 1
    return pd.DataFrame(
        rows, columns=["unit", "period", "first_treat", "dose", "outcome", *cov_names]
    )


def _cid_fit(data, covariates, n_boot=0, record=None, **kw):
    kw.setdefault("seed", 1)
    kw.setdefault("estimation_method", "reg")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = ContinuousDiD(n_bootstrap=n_boot, **kw).fit(
            data, "outcome", "unit", "period", "first_treat", "dose", covariates=covariates
        )
    if record is not None:
        record.extend(str(w.message) for w in caught)
    return res


def _note17(messages):
    return [m for m in messages if "Note #17" in m]


def _nan_inf(se, t, p, ci):
    assert_nan_inference({"se": se, "t_stat": t, "p_value": p, "conf_int": ci})


def _curve_row(curve, k):
    row = curve.to_dataframe().iloc[k]
    return row["effect"], (
        row["se"],
        row["t_stat"],
        row["p_value"],
        (row["conf_int_lower"], row["conf_int_upper"]),
    )


def _per_target_panel(z_scale=1.0, z_shift=0.0, seed=0, extra=None, tied=False):
    """Discrete doses 1, 2, 3 (15, 12, 8 units); z = 1 at every third treated
    unit, or with ``tied`` at every dose-2 unit, and 0 elsewhere (no control
    has z = 1); x ~ N(0, 1) for every unit."""
    rng = np.random.default_rng(seed + 100)
    doses = [1.0] * 15 + [2.0] * 12 + [3.0] * 8
    z_t = np.array([float(d == 2.0 if tied else k % 3 == 0) for k, d in enumerate(doses)])
    n_c = 40
    covs_t = {"z": z_t * z_scale + z_shift, "x": rng.normal(size=len(doses))}
    covs_c = {"z": np.zeros(n_c) * z_scale + z_shift, "x": rng.normal(size=n_c)}
    names = ("z", "x")
    if extra is not None:
        names = names + (extra,)
        covs_t[extra] = 2.0 * covs_t["x"]
        covs_c[extra] = 2.0 * covs_c["x"]
    return _cid_panel([(2, doses, covs_t), (0, [0.0] * n_c, covs_c)], seed=seed, cov_names=names)


def _repro_1004_panel():
    """Issue #1004: 40 treated with x ~ N(0, 1), 40 controls at x = 1."""
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=40), np.ones(40)])
    d = np.concatenate([rng.uniform(0.5, 2.0, size=40), np.zeros(40)])
    noise = rng.normal(size=(80, 2))
    rows = []
    for i in range(80):
        g = 2 if i < 40 else 0
        for k, t in enumerate((1, 2)):
            y = x[i] * t + 2 * d[i] * (g == 2 and t == 2) + noise[i, k]
            rows.append((i, t, g, d[i], y, x[i]))
    return pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x"])


class TestCovariateIdentification:
    """Covariate-adjusted targets the controls cannot identify (REGISTRY
    ContinuousDiD Note #17, issue #1004)."""

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("rank_action", ["warn", "silent", "error"])
    def test_issue_1004_too_few_controls_names_cell(self, method, rank_action):
        rng = np.random.default_rng(16)
        names = ("x1", "x2", "x3", "x4")
        data = _cid_panel(
            [
                (2, np.linspace(1.0, 3.0, 30), {x: rng.normal(size=30) for x in names}),
                (0, np.zeros(3), {x: rng.normal(size=3) for x in names}),
            ],
            cov_names=names,
        )
        with pytest.raises(ValueError, match=r"\(g=2, t=2\).*3 control units.*5 parameters"):
            _cid_fit(data, list(names), estimation_method=method, rank_deficient_action=rank_action)

    @pytest.mark.parametrize("method", [None, "reg", "dr"])
    def test_full_rank_fits_match_goldens(self, method):
        np.testing.assert_allclose(
            _covid_golden_fit(method, 0), _COVID_ANALYTICAL[method], rtol=1e-12, atol=1e-14
        )

    @pytest.mark.parametrize("method", [None, "reg", "dr"])
    def test_full_rank_bootstrap_matches_goldens(self, method):
        from diff_diff.bootstrap_chunking import effective_weight_backend

        np.testing.assert_allclose(
            _covid_golden_fit(method, 49),
            _COVID_BOOTSTRAP[effective_weight_backend()][method],
            rtol=1e-12,
            atol=1e-14,
        )

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_issue_1004_withholds_the_levels(self, method, n_boot):
        msgs: list = []
        res = _cid_fit(_repro_1004_panel(), ["x"], n_boot, msgs, degree=1, estimation_method=method)
        assert np.isnan(res.att)
        _nan_inf(res.se, res.t_stat, res.p_value, res.conf_int)
        curve = res.dose_response_att
        assert np.isnan(curve.effects).all()
        for k in range(len(curve.effects)):
            _nan_inf(*_curve_row(curve, k)[1])
        # The slopes come from the treated units alone (Note #19).
        slopes = res.dose_response_acrt
        assert np.isfinite([slopes.effects, slopes.se]).all()
        assert np.isfinite([res.overall_acrt, res.overall_acrt_se]).all()
        (msg,) = _note17(msgs)
        assert "(2, 2)" in msg and "(x)" in msg
        es = res.to_dataframe(level="event_study")
        post = es[es["event_time"] == 0].iloc[0]
        assert np.isnan(post["att"]) and np.isnan(post["se"])

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_issue_1004_rewritings_agree(self, method):
        base = _repro_1004_panel()
        for tf in (lambda x: x + 2.0, lambda x: 3.0 * x):
            data = base.assign(x=tf(base["x"]))
            res = _cid_fit(data, ["x"], degree=1, estimation_method=method)
            assert np.isnan(res.att)

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_balanced_scores_keep_the_estimate_withhold_inference(self, n_boot):
        """Controls at x = 0, treated split evenly at x = +-1: the shifts sum
        to zero, so the overall ATT is identified, but its per-unit score
        is not."""
        doses = list(np.linspace(1.0, 3.0, 30))
        x_t = np.tile([1.0, -1.0], 15)
        data = _cid_panel([(2, doses, {"x": x_t}), (0, [0.0] * 40, {"x": np.zeros(40)})], seed=3)
        res = _cid_fit(data, ["x"], n_boot)
        assert np.isfinite(res.att)
        _nan_inf(res.se, res.t_stat, res.p_value, res.conf_int)
        es = res.to_dataframe(level="event_study")
        post = es[es["event_time"] == 0].iloc[0]
        assert np.isfinite(post["att"]) and np.isnan(post["se"])

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("tied", [False, True])
    def test_per_target_discrete(self, tied, method, n_boot):
        """What uses the overall ATT is withheld and the other slopes are kept,
        unless the category is tied to one dose, where the treated units do not
        tell its effect from the dose's (Note #19)."""
        msgs: list = []
        res = _cid_fit(
            _per_target_panel(tied=tied),
            ["z", "x"],
            n_boot,
            msgs,
            estimation_method=method,
            treatment_type="discrete",
            dvals=np.array([1.0, 2.0, 3.0]),
        )
        att, acrt = res.dose_response_att, res.dose_response_acrt
        for curve, k in ((att, 0), (att, 1), (att, 2), (acrt, 0)):
            eff, inf = _curve_row(curve, k)
            assert np.isnan(eff)
            _nan_inf(*inf)
        assert np.isnan(res.att) and np.isnan(res.overall_acrt)
        for k in (1, 2):
            eff, inf = _curve_row(acrt, k)
            assert np.isnan(eff) == tied and np.isnan(inf[0]) == tied
        (msg,) = _note17(msgs)
        assert "(z)" in msg
        assert sum("Note #19" in m for m in msgs) == tied

    @pytest.mark.parametrize(
        "variant",
        [dict(z_scale=1e-9), dict(z_scale=1e3), dict(z_shift=5.0), "reorder"],
    )
    def test_per_target_kept_values_do_not_depend_on_how_z_is_written(self, variant):
        kw = dict(treatment_type="discrete", dvals=np.array([1.0, 2.0, 3.0]))
        ref = _cid_fit(_per_target_panel(), ["z", "x"], **kw)
        if variant == "reorder":
            alt = _cid_fit(_per_target_panel(), ["x", "z"], **kw)
        else:
            alt = _cid_fit(_per_target_panel(**variant), ["z", "x"], **kw)
        for name in ("dose_response_att", "dose_response_acrt"):
            a, b = getattr(ref, name), getattr(alt, name)
            np.testing.assert_array_equal(np.isnan(a.effects), np.isnan(b.effects))
            keep = np.isfinite(a.effects)
            assert keep.sum() == (0 if name == "dose_response_att" else 2)
            np.testing.assert_allclose(b.effects[keep], a.effects[keep], rtol=1e-8)
            np.testing.assert_allclose(b.se[keep], a.se[keep], rtol=1e-8)

    def test_per_target_dr_keeps_slopes_without_a_logit(self, monkeypatch):
        import diff_diff.continuous_did as cdmod

        calls = []
        real = cdmod.solve_logit
        monkeypatch.setattr(cdmod, "solve_logit", lambda *a, **k: calls.append(1) or real(*a, **k))
        msgs: list = []
        res = _cid_fit(
            _per_target_panel(),
            ["z", "x"],
            0,
            msgs,
            estimation_method="dr",
            treatment_type="discrete",
            dvals=np.array([1.0, 2.0, 3.0]),
        )
        assert not calls
        assert np.isnan(res.dose_response_att.effects).all()
        np.testing.assert_array_equal(
            np.isnan(res.dose_response_acrt.effects), [True, False, False]
        )
        assert np.isnan(res.att) and np.isnan(res.overall_acrt)
        (msg,) = _note17(msgs)
        assert "no overlap" in msg

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_constant_shift_keeps_slopes(self, n_boot):
        """Controls at x = 2, treated at x = 4: the shift is the same for
        every treated unit, so levels are withheld and slopes are kept,
        equal to the fit without x (bootstrap SEs up to simulation noise: the
        pooled term of Note #18 is drawn in the coordinates of each fit)."""
        doses = list(np.linspace(1.0, 3.0, 30))
        data = _cid_panel(
            [(2, doses, {"x": np.full(30, 4.0)}), (0, [0.0] * 40, {"x": np.full(40, 2.0)})],
            seed=5,
        )
        res = _cid_fit(data, ["x"], n_boot)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plain = ContinuousDiD(n_bootstrap=n_boot, seed=1).fit(
                data, "outcome", "unit", "period", "first_treat", "dose"
            )
        assert np.isnan(res.att) and np.isnan(res.dose_response_att.effects).all()
        np.testing.assert_allclose(
            res.dose_response_acrt.effects, plain.dose_response_acrt.effects, rtol=1e-8
        )
        np.testing.assert_allclose(
            res.dose_response_acrt.se, plain.dose_response_acrt.se, rtol=0.3 if n_boot else 1e-8
        )
        np.testing.assert_allclose(
            res.overall_acrt_se, plain.overall_acrt_se, rtol=0.3 if n_boot else 1e-8
        )

    def test_identified_duplicate_beside_an_unidentified_covariate(self):
        kw = dict(treatment_type="discrete", dvals=np.array([1.0, 2.0, 3.0]))
        msgs: list = []
        ref = _cid_fit(_per_target_panel(), ["z", "x"], **kw)
        alt = _cid_fit(_per_target_panel(extra="x2"), ["z", "x", "x2"], record=msgs, **kw)
        for name in ("dose_response_att", "dose_response_acrt"):
            a, b = getattr(ref, name), getattr(alt, name)
            np.testing.assert_array_equal(np.isnan(a.effects), np.isnan(b.effects))
            np.testing.assert_array_equal(np.isnan(a.se), np.isnan(b.se))
            keep = np.isfinite(a.effects)
            assert keep.sum() == (0 if name == "dose_response_att" else 2)
            np.testing.assert_allclose(b.effects[keep], a.effects[keep], rtol=1e-8)
        (msg,) = _note17(msgs)
        assert "(z)" in msg

    def test_multi_cohort_withholds_only_what_cohort_2_touches(self):
        """w = 1 for cohort 2's units only: cohort 3's cells are identified."""
        rng = np.random.default_rng(4)
        d2, d3 = list(np.linspace(1.0, 3.0, 30)), list(np.linspace(1.0, 3.0, 30))
        data = _cid_panel(
            [
                (2, d2, {"w": np.ones(30), "x": rng.normal(size=30)}),
                (3, d3, {"w": np.zeros(30), "x": rng.normal(size=30)}),
                (0, [0.0] * 40, {"w": np.zeros(40), "x": rng.normal(size=40)}),
            ],
            periods=(1, 2, 3),
            cov_names=("w", "x"),
        )
        msgs: list = []
        res = _cid_fit(data, ["w", "x"], record=msgs)
        assert np.isnan(res.att)
        for (g, t), cell in res.group_time_effects.items():
            if g == 3:
                assert np.isfinite(cell["att_glob"]) and np.isfinite(cell["att_d"]).all()
            elif t >= g:
                assert np.isnan(cell["att_glob"])
        es = res.to_dataframe(level="event_study").set_index("event_time")
        assert np.isfinite(es.loc[-1, "att"]) and np.isfinite(es.loc[-1, "se"])
        assert np.isnan(es.loc[0, "att"])
        assert len(_note17(msgs)) == 1

    def test_pre_period_cell_withholds_only_its_bin(self):
        """Cohort 3: z separates treated from controls only at period 1, the
        base of the placebo cell (3, 2)."""
        rng = np.random.default_rng(6)
        doses = list(np.linspace(1.0, 3.0, 30))
        data = _cid_panel(
            [(3, doses, {"z": np.zeros(30)}), (0, [0.0] * 40, {"z": np.zeros(40)})],
            periods=(1, 2, 3),
            cov_names=("z",),
        )
        treated = data["first_treat"] == 3
        data["z"] = rng.normal(size=len(data))
        data.loc[(data["period"] == 1) & treated, "z"] = 1.0
        data.loc[(data["period"] == 1) & ~treated, "z"] = 0.0
        msgs: list = []
        res = _cid_fit(data, ["z"], record=msgs)
        (msg,) = _note17(msgs)
        assert "pre-period cell(s) (3, 2): event-study bin withheld" in msg
        assert "cohort 3:" not in msg
        es = res.to_dataframe(level="event_study").set_index("event_time")
        assert np.isnan(es.loc[-1, "se"])
        assert np.isfinite(es.loc[0, "att"]) and np.isfinite(es.loc[0, "se"])
        assert np.isfinite(res.att) and np.isfinite(res.se)

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_universal_reference_cell_is_left_alone(self, method, n_boot, monkeypatch):
        import diff_diff.continuous_did as cdmod

        calls = []
        real = cdmod.solve_logit
        monkeypatch.setattr(cdmod, "solve_logit", lambda *a, **k: calls.append(1) or real(*a, **k))
        doses = list(np.linspace(1.0, 3.0, 30))
        data = _cid_panel(
            [(3, doses, {"z": np.ones(30)}), (0, [0.0] * 40, {"z": np.zeros(40)})],
            periods=(1, 2, 3),
            cov_names=("z",),
        )
        res = _cid_fit(data, ["z"], n_boot, base_period="universal", estimation_method=method)
        ref = res.group_time_effects[(3, 2)]
        assert ref["att_glob"] == 0.0
        assert np.isfinite(np.asarray(ref["beta_hat"], dtype=float)).any()
        assert np.isnan(res.att)
        if method == "dr":
            assert len(calls) == 1  # the reference cell's logit only

    def test_silent_rank_action_still_warns(self):
        msgs: list = []
        _cid_fit(_repro_1004_panel(), ["x"], record=msgs, degree=1, rank_deficient_action="silent")
        assert len(_note17(msgs)) == 1

    def test_identified_duplicate_matches_the_goldens(self):
        data = _covid_golden_panel()
        data["x2"] = 2.0 * data["x"]
        msgs: list = []
        res = _cid_fit(data, ["x", "x2"], record=msgs, dvals=np.array([1.2, 1.8, 2.4]))
        assert not _note17(msgs)
        got = np.array(
            [
                *res.dose_response_att.effects,
                *res.dose_response_att.se,
                *res.dose_response_acrt.effects,
                *res.dose_response_acrt.se,
                res.att,
                res.se,
                res.overall_acrt,
                res.overall_acrt_se,
            ]
        )
        np.testing.assert_allclose(got, _COVID_ANALYTICAL["reg"], rtol=1e-8)

    def test_rounding_sized_noise_is_not_flagged(self):
        data = _covid_golden_panel()
        rng = np.random.default_rng(2)
        data["x2"] = data["x"] + 1e-14 * rng.normal(size=len(data))
        msgs: list = []
        res = _cid_fit(data, ["x", "x2"], record=msgs)
        assert not _note17(msgs)
        assert np.isfinite(res.att) and np.isfinite(res.se)

    def test_old_kit_aggregates_as_before(self, monkeypatch):
        """A kit written before covariate_es_unidentified existed (an unguarded
        fit's) aggregates to the same event study without the key."""
        import diff_diff.continuous_did as cdmod

        doses = list(np.linspace(1.0, 3.0, 30))
        data = _cid_panel(
            [(2, doses, {"x": np.tile([1.0, -1.0], 15)}), (0, [0.0] * 40, {"x": np.zeros(40)})],
            seed=3,
        )
        monkeypatch.setattr(cdmod.ContinuousDiD, "_covariate_guard", False)
        off = _cid_fit(data, ["x"])
        before = off.aggregate("event_study").to_dataframe()
        assert np.isfinite(before["att"]).all()
        for payload in off._aggregation_kit.bookkeeping["gt_es_payload"].values():
            assert payload.pop("covariate_es_unidentified") is False
        pd.testing.assert_frame_equal(off.aggregate("event_study").to_dataframe(), before)

    def test_pre_period_inference_only_warning(self):
        """Alternating z = +-1 for the treated at period 1: the placebo bin's
        estimate is identified and its inference is not."""
        rng = np.random.default_rng(6)
        doses = list(np.linspace(1.0, 3.0, 30))
        data = _cid_panel(
            [(3, doses, {"z": np.zeros(30)}), (0, [0.0] * 40, {"z": np.zeros(40)})],
            periods=(1, 2, 3),
            cov_names=("z",),
        )
        treated = data["first_treat"] == 3
        data["z"] = rng.normal(size=len(data))
        p1 = data["period"] == 1
        data.loc[p1 & treated, "z"] = np.tile([1.0, -1.0], 15)
        data.loc[p1 & ~treated, "z"] = 0.0
        msgs: list = []
        res = _cid_fit(data, ["z"], record=msgs)
        (msg,) = _note17(msgs)
        assert "(3, 2): event-study bin inference withheld" in msg
        es = res.to_dataframe(level="event_study").set_index("event_time")
        assert np.isfinite(es.loc[-1, "att"]) and np.isnan(es.loc[-1, "se"])

    def test_anticipation_excluded_pre_cell_names_no_bin(self):
        """anticipation=1, cohort 5, unsupported covariate at period 2: the
        flagged pre-period cell has e < -1, outside the event study, so the warning names no bin and the
        reported bins stay finite."""
        rng = np.random.default_rng(8)
        doses = list(np.linspace(1.0, 3.0, 30))
        data = _cid_panel(
            [(5, doses, {"z": np.zeros(30)}), (0, [0.0] * 40, {"z": np.zeros(40)})],
            periods=(1, 2, 3, 4, 5, 6),
            cov_names=("z",),
        )
        data["z"] = rng.normal(size=len(data))
        treated = data["first_treat"] == 5
        p2 = data["period"] == 2
        data.loc[p2 & treated, "z"] = 1.0
        data.loc[p2 & ~treated, "z"] = 0.0
        msgs: list = []
        res = _cid_fit(data, ["z"], record=msgs, anticipation=1)
        (msg,) = _note17(msgs)
        assert ": group_time_effects only" in msg
        assert "event-study bin" not in msg
        es = res.to_dataframe(level="event_study").set_index("event_time")
        assert -3 not in es.index
        assert np.all(np.isfinite(es["se"]))

    @pytest.mark.parametrize(
        "scales,order",
        [
            ((2.0**-27, 1.0, 2.0**27, 1.0), "abcd"),
            ((2.0**10, 2.0**-10, 1.0, 4.0), "dcba"),
            ((0.25, 2.0**27, 2.0**-27, 2.0**10), "badc"),
            ((2.0**27, 2.0**27, 2.0**-10, 2.0**-27), "cadb"),
        ],
    )
    def test_masks_invariant_to_column_scale_and_order(self, scales, order):
        """The intercept-only panel under extreme per-column rescalings that
        float64 carries out exactly (powers of two) and reorderings: the same
        estimates and inference are withheld. (A rescaling that rounds
        changes the data the exact test sees, Note #17.)"""
        M = 2e12
        signs = [(1, 1), (1, -1), (-1, 1), (-1, -1), (0, 0)] * 12
        u = np.array([a for a, _ in signs], dtype=float)
        v = np.array([b for _, b in signs], dtype=float)
        prof = {1.0: (M, -M, 0, 0), 2.0: (0, 0, 3, -1), 3.0: (M, M, 0, 0), 4.0: (0, 0, 0, 0)}
        doses = [d for d in (1.0, 2.0, 3.0, 4.0) for _ in range(20)]
        # Each dose has every profile with every (u, v), so the treated units
        # identify all slopes at each dose.
        k = np.arange(80) % 20
        ut, vt = np.array(signs[:5], dtype=float)[k % 5].T
        within = {"a": 10 * ut, "b": 10 * vt, "c": ut + vt, "d": 3 * (ut + vt)}
        cols = {
            n: np.array([prof[1.0 + j % 4][i] for j in k], dtype=float) + within[n]
            for i, n in enumerate("abcd")
        }
        data = _cid_panel(
            [
                (2, doses, cols),
                (0, [0.0] * 60, {"a": 10 * u, "b": 10 * v, "c": u + v, "d": 3 * (u + v)}),
            ],
            cov_names=("a", "b", "c", "d"),
        )
        # Outcomes of the size of the noise: the rounding screen is not the subject.
        data["outcome"] = data["dose"] * (data["period"] == 2) + np.random.default_rng(1).normal(
            size=len(data)
        )
        kw = dict(
            treatment_type="discrete",
            dvals=np.array([1.0, 2.0, 3.0, 4.0]),
            rank_deficient_action="silent",
        )

        def pattern(res):
            return np.isnan(
                np.r_[
                    res.att,
                    res.se,
                    res.overall_acrt,
                    res.overall_acrt_se,
                    res.dose_response_att.effects,
                    res.dose_response_att.se,
                    res.dose_response_acrt.effects,
                    res.dose_response_acrt.se,
                ]
            )

        ref = pattern(_cid_fit(data, list("abcd"), **kw))
        alt = data.copy()
        for c, k in zip("abcd", scales):
            alt[c] = k * alt[c]
        np.testing.assert_array_equal(pattern(_cid_fit(alt, list(order), **kw)), ref)
        # The levels, ACRT(1) and the overall ACRT follow the overall ATT.
        np.testing.assert_array_equal(ref[:12], True)
        np.testing.assert_array_equal(ref[12:], np.tile([True, False, False, False], 2))

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_shared_decimal_constant_is_not_flagged(self, method):
        """x = 0.1 for every unit: a covariate constant among the controls that
        the treated units share is in the controls' span, so nothing is
        flagged (exactly, whatever the float centering leaves)."""
        doses = list(np.linspace(1.0, 3.0, 40))
        data = _cid_panel(
            [(2, doses, {"x": np.full(40, 0.1)}), (0, [0.0] * 30, {"x": np.full(30, 0.1)})],
            cov_names=("x",),
        )
        msgs: list = []
        res = _cid_fit(data, ["x"], record=msgs, estimation_method=method)
        assert not _note17(msgs)
        assert np.isfinite(res.att) and np.isfinite(res.se)

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("shift", [0.0, 2.0**46])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_joint_departure_inside_marginal_ranges(self, method, shift, n_boot):
        """Controls a = +-1 with c = 2a; treated a = 0 with c = 0 at dose 1
        and c = +-1 at dose 2: every value is inside the controls' marginal
        ranges, every dose-2 profile is off their joint dependency, so
        ACRT(2) is withheld under any constant added to c."""
        doses = [1.0] * 20 + [2.0] * 20
        a_c = np.tile([1.0, -1.0], 32)
        c_t = np.r_[np.zeros(20), np.ones(14), -np.ones(6)]
        data = _cid_panel(
            [
                (2, doses, {"a": np.zeros(40), "c": c_t + shift}),
                (0, [0.0] * 64, {"a": a_c, "c": 2 * a_c + shift}),
            ],
            cov_names=("a", "c"),
        )
        msgs: list = []
        res = _cid_fit(
            data,
            ["a", "c"],
            n_boot,
            msgs,
            estimation_method=method,
            treatment_type="discrete",
            dvals=np.array([1.0, 2.0]),
            rank_deficient_action="silent",
        )
        eff, inf = _curve_row(res.dose_response_acrt, 1)
        assert np.isnan(eff)
        _nan_inf(*inf)
        assert len(_note17(msgs)) == 1

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("c2", [0.0, 2.0**-46])
    @pytest.mark.parametrize("path", ["discrete", "linear", "recoded"])
    def test_dependency_with_a_rounding_sized_coefficient(
        self, path, c2, method, n_boot, monkeypatch
    ):
        """Controls c = 2a + d b with d = 2**-46 (an exact dependency whose
        coefficient is at rounding scale); treated (0, 0, 0) and (0, 1, c2),
        half each at doses 1 and 2. With c2 = 0 the second profile is off the
        dependency and ATT(2) is withheld; with c2 = d it matches eight
        controls exactly and nothing is flagged. On the saturated and the
        linear-spline paths, and after the exact recoding c -> (c - 2a)/d;
        the overall ATT, the event-study bin and the dr logit follow."""
        import diff_diff.continuous_did as cdmod

        logit_calls: list = []
        real = cdmod.solve_logit
        monkeypatch.setattr(
            cdmod, "solve_logit", lambda *a, **k: logit_calls.append(1) or real(*a, **k)
        )
        d = 2.0**-46
        prof = [(1, 1), (1, -1), (-1, 1), (-1, -1), (0, 1), (0, -1)]
        a_c = np.r_[np.repeat([p[0] for p in prof], 8), np.zeros(16)].astype(float)
        b_c = np.r_[np.repeat([p[1] for p in prof], 8), np.zeros(16)].astype(float)
        doses = [1.0] * 20 + [2.0] * 20
        treated = {
            "a": np.zeros(40),
            "b": np.tile([0.0, 1.0], 20),
            "c": np.tile([0.0, c2], 20),
        }
        data = _cid_panel(
            [(2, doses, treated), (0, [0.0] * 64, {"a": a_c, "b": b_c, "c": 2 * a_c + d * b_c})],
            cov_names=("a", "b", "c"),
        )
        if path == "recoded":
            data["c"] = (data["c"] - 2 * data["a"]) / d
        kw = (
            dict(treatment_type="discrete", dvals=np.array([1.0, 2.0]))
            if path != "linear"
            else dict(degree=1, num_knots=0, dvals=np.array([1.5, 2.0]))
        )
        msgs: list = []
        res = _cid_fit(
            data,
            ["a", "b", "c"],
            n_boot,
            msgs,
            estimation_method=method,
            rank_deficient_action="silent",
            **kw,
        )
        eff, inf = _curve_row(res.dose_response_att, 1)
        es = res.to_dataframe(level="event_study").set_index("event_time")
        assert np.isfinite([res.dose_response_acrt.effects[1], res.dose_response_acrt.se[1]]).all()
        if c2 == 0.0:
            assert np.isnan(eff)
            _nan_inf(*inf)
            assert np.isnan(res.att) and np.isnan(res.se)
            assert np.isnan(es.loc[0, "att"])
            row = es.loc[0]
            _nan_inf(
                row["se"],
                row["t_stat"],
                row["p_value"],
                (row["conf_int_lower"], row["conf_int_upper"]),
            )
            assert len(_note17(msgs)) == 1
            if method == "dr":
                assert not logit_calls
        else:
            assert np.isfinite(eff) and np.isfinite(inf[0])
            assert np.isfinite(res.att) and np.isfinite(res.se)
            assert not _note17(msgs)
            if method == "dr":
                assert logit_calls
            # c is exactly redundant here: the fit equals the one without it.
            ref = _cid_fit(
                data,
                ["a", "b"],
                n_boot,
                estimation_method=method,
                rank_deficient_action="silent",
                **kw,
            )
            es_ref = ref.to_dataframe(level="event_study").set_index("event_time")
            for col in ("att", "se"):
                np.testing.assert_allclose(es.loc[0, col], es_ref.loc[0, col], rtol=1e-6)

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_extreme_magnitudes_keep_the_outside_unit(self, n_boot):
        """Controls x = 0; treated x = 0, 1e-220, 1e120 at doses 1-3: the exact
        test flags the dose-2 unit beside a 1e120 one, so ATT(2) and ACRT(2)
        are withheld."""
        doses = [dd for dd in (1.0, 2.0, 3.0) for _ in range(20)]
        x_t = np.array([{1.0: 0.0, 2.0: 1e-220, 3.0: 1e120}[dd] for dd in doses])
        data = _cid_panel(
            [(2, doses, {"x": x_t}), (0, [0.0] * 40, {"x": np.zeros(40)})],
            cov_names=("x",),
        )
        res = _cid_fit(
            data,
            ["x"],
            n_boot,
            treatment_type="discrete",
            dvals=np.array([2.0]),
            rank_deficient_action="silent",
        )
        for curve in (res.dose_response_att, res.dose_response_acrt):
            eff, inf = _curve_row(curve, 0)
            assert np.isnan(eff)
            _nan_inf(*inf)

    @staticmethod
    def _two_cov_panel(prof, counts, n_c, dose3_first=False, seed=2):
        rng = np.random.default_rng(seed)
        doses = [dd for dd in prof for _ in range(counts[dd])]
        if dose3_first:
            doses = sorted(doses, reverse=True)
        tr = {k: np.array([prof[dd][i] for dd in doses]) for i, k in enumerate("xz")}
        data = _cid_panel(
            [(2, doses, tr), (0, [0.0] * n_c, {"x": np.zeros(n_c), "z": np.zeros(n_c)})],
            cov_names=("x", "z"),
        )
        post = (data["period"] == 2).astype(float)
        data["outcome"] = rng.normal(0, 0.1, len(data)) + post * (
            2 * data["dose"] + 0.5 + 5.5 * data["x"] + 0.5 * data["z"]
        )
        return data

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_discrete_common_shift(self, n_boot):
        """200 dose-1 and 800 dose-2 treated units at x = 1, controls at x = 0:
        the common shift cancels in ACRT(2) (estimate, SE and interval equal
        the fit without x) and moves every ATT(d), ACRT(1) (measured from the
        fixed baseline) and the overall ACRT."""
        prof = {1.0: (1.0, 0.0), 2.0: (1.0, 0.0)}
        data = self._two_cov_panel(prof, {1.0: 200, 2.0: 800}, 200)
        kw = dict(treatment_type="discrete", dvals=np.array([1.0, 2.0]))
        res = _cid_fit(data, ["x"], n_boot, **kw)
        ref = _cid_fit(data, None, n_boot, **kw)
        got = res.dose_response_acrt.to_dataframe().iloc[1]
        want = ref.dose_response_acrt.to_dataframe().iloc[1]
        for col in ("effect", "se", "conf_int_lower", "conf_int_upper"):
            rtol = 0.3 if n_boot and col != "effect" else 1e-8  # bootstrap draws
            np.testing.assert_allclose(got[col], want[col], rtol=rtol)
        assert np.all(np.isnan(res.dose_response_att.effects))
        assert np.isnan(_curve_row(res.dose_response_acrt, 0)[0])
        assert np.isnan(res.overall_acrt) and np.isnan(res.att)

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_spline_shift_not_common_withholds_level_inference(self, n_boot):
        """degree=1, doses 1, 2, 3, x = +-1 balanced at each, controls at 0: the
        shifts sum to zero, so every estimate is kept; the overall ATT's score
        moves, and with it the inference of every ATT(d), but no slope's."""
        doses = [1.0] * 10 + [2.0] * 10 + [3.0] * 10
        data = _cid_panel(
            [(2, doses, {"x": np.tile([1.0, -1.0], 15)}), (0, [0.0] * 40, {"x": np.zeros(40)})]
        )
        res = _cid_fit(data, ["x"], n_boot, degree=1)
        att, acrt = res.dose_response_att, res.dose_response_acrt
        assert np.isfinite([res.att, res.overall_acrt, res.overall_acrt_se]).all()
        assert np.isfinite([att.effects, acrt.effects, acrt.se]).all()
        assert np.isnan(res.se) and np.isnan(att.se).all()

    @pytest.mark.parametrize("scale", [2.0**-55, 2.0**-50, 1.0])
    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_kept_spline_att_survives_a_large_balanced_shift(self, n_boot, scale):
        """x = 0 for every control, z = +/-scale with outcome changes +/-1;
        treated x = +/-1 balanced at doses 1 (z = 0, change 0.5) and 2 (z = x,
        change 0). The shifts sum to zero, so the overall ATT estimate is
        kept: 0.25 whatever the size (1 / scale) of the cancelling
        counterfactuals."""
        s_t, s_c = np.tile([1.0, -1.0], 20), np.tile([1.0, -1.0], 20)
        doses = [1.0] * 20 + [2.0] * 20
        z_t = np.where(np.array(doses) == 2.0, s_t, 0.0)
        data = _cid_panel(
            [
                (2, doses, {"x": s_t, "z": z_t}),
                (0, [0.0] * 40, {"x": np.zeros(40), "z": s_c * scale}),
            ],
            cov_names=("x", "z"),
        )
        change = np.concatenate([np.where(np.array(doses) == 1.0, 0.5, 0.0), s_c])
        unit_order = data["unit"].drop_duplicates().to_numpy()
        by_unit = dict(zip(unit_order, change))
        data["outcome"] = np.where(data["period"] == 2, data["unit"].map(by_unit), 0.0)
        res = _cid_fit(data, ["x", "z"], n_boot, degree=1)
        np.testing.assert_allclose(res.att, 0.25, rtol=1e-12)
        _nan_inf(res.se, res.t_stat, res.p_value, res.conf_int)
        np.testing.assert_allclose(res.group_time_effects[(2, 2)]["att_glob"], 0.25, rtol=1e-12)
        es = res.aggregate("event_study").to_dataframe().set_index("event_time")
        np.testing.assert_allclose(es.loc[0, "att"], 0.25, rtol=1e-12)
        assert np.isnan(es.loc[0, "se"])
        assert np.all(np.isnan(res.dose_response_att.effects))
        assert np.isnan(res.overall_acrt)

    @staticmethod
    def _tiny_common_shift_panel(recode):
        """Controls' covariates at 2**-58 with z = 2x among them; every treated
        unit at (x, z) = (1, 0), so the shift is common to all treated units
        and of size about 2**58. ``recode`` writes x as x - z/2 (exact)."""
        rng = np.random.default_rng(0)
        rows = []
        for i in range(120):
            treated = i >= 80
            d = 0.0 if not treated else (1.0 if i < 100 else 2.0)
            u = 1.0 if i % 2 == 0 else -1.0
            x, z = (1.0, 0.0) if treated else (2.0**-58 * u, 2.0**-57 * u)
            if recode:
                x = x - z / 2
            e = rng.normal(size=2)
            for t in (1, 2):
                y = e[t - 1] + (2 * d if (treated and t == 2) else 0.0)
                rows.append((i, t, 2 if treated else 0, d, y, x, z))
        return pd.DataFrame(
            rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x", "z"]
        )

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("kw", [{"treatment_type": "discrete"}, {"degree": 1, "num_knots": 0}])
    def test_kept_slope_does_not_carry_a_large_common_shift(self, kw, n_boot):
        # The arbitrary shift is taken out exactly before it meets Delta Y, so
        # the kept slope is the same under an exact recoding and equals the
        # fit without covariates (the treated counterfactual is common).
        fits = [
            _cid_fit(self._tiny_common_shift_panel(rec), ["x", "z"], n_boot, **kw)
            for rec in (False, True)
        ]
        plain = _cid_fit(self._tiny_common_shift_panel(False), None, n_boot, **kw)
        for res in fits:
            assert np.isnan(res.dose_response_att.effects).all()
            got, want = res.dose_response_acrt, plain.dose_response_acrt
            np.testing.assert_allclose(got.effects[-1], want.effects[-1], rtol=1e-9)
            np.testing.assert_allclose(got.se[-1], want.se[-1], rtol=0.2 if n_boot else 1e-9)

    def test_retained_slope_se_is_that_of_the_fitted_regression(self):
        # Near-collinear x2 = x1 + 2**-17 u next to a dummy no control has:
        # the dummy's shift is common and cancels in ACRT(2); its SE uses the
        # directions the control solve kept, as with u entered directly.
        rng = np.random.default_rng(0)
        n_c = 32
        x1 = rng.normal(size=n_c + 64)
        u = np.r_[np.tile([-1.0, 1.0], 32), rng.choice([-1.0, 1.0], n_c)]
        g = np.r_[np.full(64, 2), np.zeros(n_c)]
        d = np.r_[np.repeat([1.0, 2.0], 32), np.zeros(n_c)]
        rows = []
        for i in range(64 + n_c):
            for t in (1, 2):
                y = rng.normal() + (t == 2) * (2 * d[i] + x1[i] + 50 * u[i])
                rows.append((i, t, g[i], d[i], y, x1[i], x1[i] + 2.0**-17 * u[i], u[i], g[i] > 0))
        df = pd.DataFrame(
            rows,
            columns=["unit", "period", "first_treat", "dose", "outcome", "x1", "x2", "u", "dm"],
        )
        df["dm"] = df["dm"].astype(float)
        near = _cid_fit(df, ["x1", "x2", "dm"], treatment_type="discrete")
        exact = _cid_fit(df, ["x1", "u", "dm"], treatment_type="discrete")
        assert np.isfinite(near.dose_response_acrt.se[1])
        np.testing.assert_allclose(
            near.dose_response_acrt.se[1], exact.dose_response_acrt.se[1], rtol=1e-6
        )

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_common_shift_keeps_identified_spline_slope_with_a_dropped_column(self, n_boot):
        # Quadratic spline on two doses: the solver drops a basis column, the
        # midpoint slope is identified (the secant) and the overall ACRT keeps
        # its estimate with NaN inference (Deviation #16). A covariate that
        # shifts every treated unit alike changes none of it.
        rng = np.random.default_rng(0)
        units = [(d, 1.0) for d in (1.0, 3.0) for _ in range(40)] + [(0.0, 0.0)] * 40
        rows = []
        for i, (d, x) in enumerate(units):
            e = rng.normal(size=2)
            for t in (1, 2):
                rows.append((i, t, 2 if d else 0, d, e[t - 1] + (t == 2) * (0.5 * d * d + x), x))
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x"])
        kw = dict(degree=2, num_knots=0, dvals=np.array([1.0, 2.0, 3.0]))
        msgs: list = []
        cov = _cid_fit(df, ["x"], n_boot, msgs, **kw)
        plain = _cid_fit(df, None, n_boot, **kw)
        assert len(_note17(msgs)) == 1
        mid = [cov.dose_response_acrt.effects[1], cov.dose_response_acrt.se[1]]
        assert np.isfinite(mid).all()
        want = plain.dose_response_acrt
        np.testing.assert_allclose(mid[0], want.effects[1], rtol=1e-9)
        np.testing.assert_allclose(mid[1], want.se[1], rtol=0.2 if n_boot else 1e-9)
        assert cov.overall_acrt == pytest.approx(plain.overall_acrt, rel=1e-9)
        assert np.isnan(cov.overall_acrt_se) and np.isnan(plain.overall_acrt_se)
        assert cov.group_time_effects[(2, 2)]["acrt_d"][1] == pytest.approx(mid[0], rel=1e-12)

    def test_cells_sharing_their_covariates_run_one_exact_check(self, monkeypatch):
        import diff_diff.continuous_did as cdmod

        calls = []
        real = cdmod._exact_outside_span

        def spy(*a, **k):
            calls.append(1)
            return real(*a, **k)

        monkeypatch.setattr(cdmod, "_exact_outside_span", spy)
        doses = list(np.linspace(1.0, 3.0, 30))
        data = _cid_panel(
            [(2, doses, {"x": np.tile([1.0, -1.0], 15)}), (0, [0.0] * 40, {"x": np.zeros(40)})],
            periods=(1, 2, 3, 4),
            seed=3,
        )
        res = _cid_fit(data, ["x"])
        assert len(res.group_time_effects) >= 3
        assert len(calls) == 1

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_withheld_score_beyond_float_range_does_not_abort(self, n_boot):
        # Doses h, 2h, 1 (h = 2**-28), x = 1 and z = 2**480 at every other
        # treated unit: the arbitrary overall ATT over h exceeds float range.
        # The overall ACRT that uses it is withheld; the fit finishes and keeps
        # the identified ACRT(1).
        rng = np.random.default_rng(3)
        h = 2.0**-28
        dose = np.repeat([0.0, h, 2 * h, 1.0], 32)
        u = np.tile([-1.0, 1.0], 64)
        x = ((dose > 0) & (np.arange(128) // 2 % 2 == 0)).astype(float)
        z = np.where(x > 0, 2.0**480, np.where(dose == 0, u * 2.0**-150, 0.0))
        dy = np.where(dose == 0, u * 2.0**380, 2 * dose + rng.normal(0, 0.05, 128))
        rows = []
        for i in range(128):
            for t, y in ((1, 0.0), (2, dy[i])):
                rows.append((i, t, 2 if dose[i] else 0, dose[i], y, x[i], z[i]))
        df = pd.DataFrame(
            rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x", "z"]
        )
        with rounding_screen_off():  # the outcome's scale is 2**380 (#1080)
            res = _cid_fit(df, ["x", "z"], n_boot, treatment_type="discrete", dvals=np.array([1.0]))
        eff, inf = _curve_row(res.dose_response_acrt, 0)
        assert np.isfinite(eff) and np.isfinite(inf[0])
        assert np.isnan(res.overall_acrt_se)

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_kept_spline_slope_with_a_large_common_trend(self, n_boot):
        # x = 1{dose > 0} moves every treated counterfactual alike. The common
        # trend 1e13 must not reach the dose solve: slope and SE equal those of
        # the fit without x, which differences the trend out.
        rng = np.random.default_rng(0)
        dose = np.repeat([0.0, 1.0, 2.0, 3.0], 32)
        dy = 1e13 + 0.02 * dose + rng.normal(0, 0.01, 128)
        rows = []
        for i in range(128):
            for t, y in ((1, 0.0), (2, dy[i])):
                rows.append((i, t, 2 if dose[i] else 0, dose[i], y, float(dose[i] > 0)))
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x"])
        kw = dict(degree=1, num_knots=1, dvals=np.array([1.5]))
        # The noise is below the rounding cutoff at this level (#1080), which
        # would withhold both SEs and leave nothing to compare.
        with rounding_screen_off():
            ref = _cid_fit(df, None, n_boot, **kw)
            res = _cid_fit(df, ["x"], n_boot, **kw)
        assert ref.dose_response_acrt.se[0] > 0
        direct = dy[dose == 2].mean() - dy[dose == 1].mean()
        assert ref.dose_response_acrt.effects[0] == pytest.approx(direct, abs=2e-3)
        got, want = res.dose_response_acrt, ref.dose_response_acrt
        np.testing.assert_allclose(got.effects[0], want.effects[0], rtol=1e-6)
        np.testing.assert_allclose(got.se[0], want.se[0], rtol=0.2 if n_boot else 1e-6)
        assert np.isnan(res.dose_response_att.effects[0])

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_large_common_trend_keeps_the_identified_adjustment(self, n_boot):
        # As above with a covariate z the controls identify, whose adjustment
        # varies with dose. Outcome changes lie on a 2**-12 grid, so adding
        # 2**40 to the treated ones is exact: slope and SE must not move, and
        # equal those of the fit on z alone.
        n = 512
        g = 2.0**-12
        rng = np.random.default_rng(0)
        dose = np.repeat([0.0, 1.0, 2.0, 3.0], n)
        u = np.tile([-1.0, 1.0], 2 * n)
        z = np.where(dose == 0, u, (dose - 2) * 0.5 + 0.25 * u)
        base = np.round(1.5 * z + dose + rng.normal(0, 0.8, 4 * n)) * g
        got = []
        for trend, cov in ((0.0, ["z"]), (0.0, ["x", "z"]), (2.0**40, ["x", "z"])):
            dy = base + np.where(dose > 0, trend, 0.0)
            unit = np.arange(4 * n)
            df = pd.concat(
                pd.DataFrame(
                    {
                        "unit": unit,
                        "period": t,
                        "first_treat": np.where(dose > 0, 2, 0),
                        "dose": dose,
                        "outcome": y,
                        "x": (dose > 0).astype(float),
                        "z": z,
                    }
                )
                for t, y in ((1, np.zeros(4 * n)), (2, dy))
            )
            # The trend puts the noise below 1e-12 of the outcome (#1080); this
            # test is about the arithmetic, so it reads the computed SE.
            with rounding_screen_off():
                res = _cid_fit(df, cov, n_boot, degree=1, num_knots=1, dvals=np.array([1.5]))
            got.append([res.dose_response_acrt.effects[0], res.dose_response_acrt.se[0]])
        np.testing.assert_allclose(got[1], got[0], rtol=1e-9)
        np.testing.assert_allclose(got[2], got[0], rtol=1e-9)


class TestInteriorKnotsAtASharedDose:
    """Knot quantiles that fall on the edge of the dose range, or on each other."""

    @staticmethod
    def _fit(shared, curve=lambda d: 0.1 * d, share=0.6, noise=0.0, **kw):
        rng = np.random.default_rng(5)
        m = int(200 * share)
        dose = np.r_[np.full(m, float(shared)), rng.uniform(10, 100, 198 - m), 10, 100]
        dose = np.r_[dose, np.zeros(100)]
        n = len(dose)
        change = 0.3 + curve(dose) + noise * rng.normal(size=n)
        data = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(n), 2),
                "period": np.tile([1, 2], n),
                "dose": np.repeat(dose, 2),
                "first_treat": np.repeat(np.where(dose > 0, 2, 0), 2),
                "outcome": np.column_stack([np.zeros(n), change]).ravel(),
            }
        )
        kw.setdefault("dvals", np.array([20.0, 50.0, 90.0]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(**kw).fit(data, "outcome", "unit", "period", "first_treat", "dose")
        # Without noise the standard errors are rounding residue (#1080).
        return res, [str(c.message) for c in caught if "rounding level" not in str(c.message)]

    @pytest.mark.parametrize("n_bootstrap", [0, 199])
    @pytest.mark.parametrize("degree", [1, 3])
    @pytest.mark.parametrize("shared", [10, 100])
    def test_a_knot_on_the_boundary_is_left_out(self, shared, degree, n_bootstrap):
        kw = dict(degree=degree, n_bootstrap=n_bootstrap, seed=1, noise=1.0)
        res, msgs = self._fit(shared, num_knots=1, **kw)
        plain, plain_msgs = self._fit(shared, num_knots=0, **kw)
        assert len(msgs) == 1 and "only 0 of 1 interior knot(s)" in msgs[0]
        assert not plain_msgs and res.num_knots == 0
        for name in ("dose_response_att", "dose_response_acrt"):
            a, b = getattr(res, name), getattr(plain, name)
            np.testing.assert_array_equal(a.effects, b.effects)
            np.testing.assert_array_equal(a.se, b.se)
        assert np.isfinite(res.dose_response_att.se).all()
        np.testing.assert_allclose(res.dose_response_att.effects, [2, 5, 9], atol=1.2)
        assert (res.overall_acrt, res.overall_acrt_se) == (
            plain.overall_acrt,
            plain.overall_acrt_se,
        )

    @pytest.mark.parametrize("shared", [10, 100])
    def test_the_other_knots_are_kept(self, shared):
        res, msgs = self._fit(shared, share=0.4, num_knots=2)
        assert len(msgs) == 1 and "only 1 of 2" in msgs[0] and res.num_knots == 1
        np.testing.assert_allclose(res.dose_response_att.effects, [2, 5, 9], atol=1e-8)
        np.testing.assert_allclose(res.dose_response_acrt.effects, 0.1, atol=1e-8)

    @pytest.mark.parametrize(
        "degree, num_knots, used", [(1, 3, 1), (2, 3, 1), (3, 3, 2), (3, 9, 5)]
    )
    def test_repeats_that_leave_no_slope_are_left_out(self, degree, num_knots, used):
        res, msgs = self._fit(50, degree=degree, num_knots=num_knots)
        assert res.num_knots == used
        assert len(msgs) == (used < num_knots)
        np.testing.assert_allclose(res.dose_response_att.effects, [2, 5, 9], atol=1e-7)
        np.testing.assert_allclose(res.dose_response_acrt.effects, 0.1, atol=1e-7)

    @pytest.mark.parametrize("n_bootstrap", [0, 199])
    def test_the_curve_has_one_slope_at_the_shared_dose(self, n_bootstrap):
        """Three cubic knots at one dose left a corner there."""
        around = np.array([50 - 1e-5, 50.0, 50 + 1e-5])
        res, _ = self._fit(
            50, num_knots=3, curve=lambda d: 0.02 * np.abs(d - 50), noise=0.1, dvals=around,
            n_bootstrap=n_bootstrap, seed=1,
        )  # fmt: skip
        slope = res.dose_response_acrt.effects
        np.testing.assert_allclose(slope, slope[1], atol=1e-5)

    @pytest.mark.parametrize("num_knots, knot", [(4, 19.0), (9, 10.0)])
    def test_a_quantile_hair_above_an_observed_dose_snaps_to_that_dose(self, num_knots, knot):
        """np.linspace(0, 1, 6)[3] == 0.6000000000000001 put the knot for dose 19 at
        19.000000000000004, so ACRT(19) returned the slope to its left (2)
        instead of the right-hand slope (7) promised by REGISTRY."""
        from diff_diff.continuous_did_bspline import build_bspline_basis

        dose = np.arange(1.0, 32.0)
        knots, _ = build_bspline_basis(dose, degree=1, num_knots=num_knots)
        assert knot in knots[2:-2]
        raw = np.quantile(dose, np.linspace(0, 1, num_knots + 2)[1:-1])
        assert any(0 < q - knot < 1e-9 for q in raw)  # raw quantile was just above the dose

        dose = np.r_[np.zeros(36), dose]
        n = len(dose)
        y2 = 3 + 2 * dose + 5 * np.maximum(dose - knot, 0)
        data = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(n), 2),
                "period": np.tile([1, 2], n),
                "dose": np.repeat(dose, 2),
                "first_treat": np.repeat(np.where(dose > 0, 2, 0), 2),
                "outcome": np.column_stack([np.zeros(n), y2]).ravel(),
            }
        )
        res = ContinuousDiD(
            degree=1, num_knots=num_knots, dvals=[knot - 0.01, knot, knot + 0.01]
        ).fit(data, "outcome", "unit", "period", "first_treat", "dose")
        np.testing.assert_allclose(res.dose_response_acrt.effects, [2, 7, 7], atol=1e-6)

        # The default grid is made of quantiles too, and holds the same dose.
        res = ContinuousDiD(degree=1, num_knots=num_knots).fit(
            data, "outcome", "unit", "period", "first_treat", "dose"
        )
        at_knot = res.dose_grid == knot
        assert at_knot.any()
        np.testing.assert_allclose(res.dose_response_acrt.effects[at_knot], 7, atol=1e-6)

    @pytest.mark.parametrize("n_doses, num_knots", [(30, 4), (26, 9), (47, 3), (77, 1)])
    def test_default_grid_holds_the_knots_between_doses(self, n_doses, num_knots):
        doses = np.arange(n_doses) + 1.25
        knots = build_bspline_basis(doses, degree=1, num_knots=num_knots)[0][2:-2]
        assert len(knots) == num_knots
        assert np.isin(knots, default_dose_grid(doses)).all()

    @pytest.mark.parametrize("weight", [None, 1.0])
    @pytest.mark.parametrize("num_knots", [0, 1])
    def test_an_infinite_dose_is_refused(self, num_knots, weight):
        """Also under a survey design, where the knots skip zero weights only."""
        from diff_diff import SurveyDesign

        dose = np.r_[1.25, 2.25, 3.25, 4.25, 5.25, np.inf, np.zeros(8)]
        change = np.r_[1, 2, 3, 4, 5, 100, np.tile([-1.0, 1.0], 4)]
        data = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(14), 2),
                "period": np.tile([1, 2], 14),
                "dose": np.repeat(dose, 2),
                "first_treat": np.repeat(np.where(dose > 0, 2, 0), 2),
                "outcome": np.column_stack([np.zeros(14), change]).ravel(),
                "w": 1.0,
            }
        )
        kw = {} if weight is None else {"survey_design": SurveyDesign(weights="w")}
        with pytest.raises(ValueError, match="infs or nans"):
            ContinuousDiD(degree=1, num_knots=num_knots, dvals=np.array([5.25])).fit(
                data, "outcome", "unit", "period", "first_treat", "dose", **kw
            )

    def test_a_fractional_knot_count_is_refused(self):
        with pytest.raises(TypeError):
            self._fit(50, num_knots=1.9)

    def test_nearly_equal_knots_count_as_one_dose(self):
        dose = np.r_[
            np.linspace(10, 40, 20), 50 + np.arange(-30, 31) * 1e-10, np.linspace(60, 100, 20)
        ]
        with pytest.warns(UserWarning, match="only 2 of 3"):
            knots, _ = build_bspline_basis(dose, degree=3, num_knots=3)
        assert set(knots[4:-4]) <= set(np.quantile(dose, [0.25, 0.5, 0.75]))

    def test_one_dose_for_every_treated_unit(self):
        d = np.r_[np.full(5, 2.5), np.zeros(10)]
        rng = np.random.default_rng(0)
        data = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(15), 2),
                "period": np.tile([1, 2], 15),
                "dose": np.repeat(d, 2),
                "first_treat": np.repeat(np.where(d > 0, 2, 0), 2),
                "outcome": rng.normal(size=30),
            }
        )
        fits = []
        for k in (0, 1):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fits.append(
                    ContinuousDiD(num_knots=k, dvals=np.array([2.5])).fit(
                        data, "outcome", "unit", "period", "first_treat", "dose"
                    )
                )
            assert any("only 0 of 1" in str(c.message) for c in caught) == bool(k)
        a, b = (r.dose_response_att for r in fits)
        assert np.isfinite([b.effects[0], b.se[0]]).all()
        assert (a.effects[0], a.se[0]) == (b.effects[0], b.se[0])
        assert np.isnan(fits[1].dose_response_acrt.effects).all()

    @pytest.mark.parametrize("dvals", [None, np.array([3.0, 5.0, 8.0])])
    @pytest.mark.parametrize("other", [(1, 3), (7, 9), (9, 9), (0.5, 20)])
    def test_units_outside_the_subpopulation_place_no_knots(self, other, dvals):
        from diff_diff import SurveyDesign

        rng = np.random.default_rng(0)
        n = 200
        in_a = np.repeat([True, False], n)
        low, high = np.where(in_a, 1, other[0]), np.where(in_a, 9, other[1])
        dose = np.where(rng.random(2 * n) < 0.6, low + (high - low) * rng.random(2 * n), 0)
        change = 1 + 2 * dose + 6 * np.maximum(dose - 5, 0) + rng.normal(size=2 * n)
        data = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(2 * n), 2),
                "period": np.tile([1, 2], 2 * n),
                "dose": np.repeat(dose, 2),
                "first_treat": np.repeat(np.where(dose > 0, 2, 0), 2),
                "outcome": np.column_stack([np.zeros(2 * n), change]).ravel(),
                "in_a": np.repeat(in_a, 2),
                "w": 1.0,
            }
        )
        args = ("outcome", "unit", "period", "first_treat", "dose")
        est = ContinuousDiD(degree=1, num_knots=1, dvals=dvals)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            design, sample = SurveyDesign(weights="w").subpopulation(data, "in_a")
            part = est.fit(sample, *args, survey_design=design)
            rows = est.fit(data[data.in_a], *args)
        assert part.num_knots == rows.num_knots == 1
        np.testing.assert_allclose(part.dose_grid, rows.dose_grid)
        for name in ("dose_response_att", "dose_response_acrt"):
            a, b = getattr(part, name), getattr(rows, name)
            np.testing.assert_allclose(a.effects, b.effects, rtol=1e-9)
            np.testing.assert_allclose(a.se, b.se, rtol=0.05)

    def test_rounding_does_not_separate_a_knot_from_the_boundary(self):
        dose = np.r_[np.full(30, 0.1 + 0.2), np.full(30, 0.3), np.linspace(0.1, 0.29, 20)]
        with pytest.warns(UserWarning, match="only 0 of 1"):
            knots, _ = build_bspline_basis(dose, degree=3, num_knots=1)
        assert len(knots) == 8

    def test_the_discrete_path_has_no_knots_to_warn_about(self):
        rng = np.random.default_rng(0)
        dose = np.r_[np.full(30, 1.0), np.full(10, 2.0), np.zeros(20)]
        data = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(60), 2),
                "period": np.tile([1, 2], 60),
                "dose": np.repeat(dose, 2),
                "first_treat": np.repeat(np.where(dose > 0, 2, 0), 2),
                "outcome": rng.normal(size=120),
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = ContinuousDiD(treatment_type="discrete", num_knots=1).fit(
                data, "outcome", "unit", "period", "first_treat", "dose"
            )
        assert np.isfinite(res.dose_response_att.se).all()


def _noiseless_panel(y=lambda d: 2.0 * d, level=100.0, noise=1e-12, n=60, doses=(1.0, 2.0, 4.0)):
    """Two periods, a quarter never treated; the change is y(dose) plus noise.

    The default noise is at the rounding level of the outcome (100), but above
    float64 resolution, so no standard error is exactly 0 on any platform.
    """
    rng = np.random.default_rng(11)
    dose = np.array([(0.0, *doses)[u % (len(doses) + 1)] for u in range(n * 2)])
    unit = np.arange(len(dose))
    change = np.where(dose > 0, y(dose), 0.0) + 0.3 + noise * rng.normal(size=len(dose))
    base = level + rng.normal(size=len(dose))
    return pd.concat(
        pd.DataFrame(
            {
                "unit": unit,
                "period": t,
                "first_treat": np.where(dose > 0, 2, 0),
                "dose": dose,
                "outcome": base + (t == 2) * change,
                "w": 1.0 + unit % 3,
                "psu": unit // 4,
            }
        )
        for t in (1, 2)
    )


_ROUNDING_KW = dict(
    outcome="outcome", unit="unit", time="period", first_treat="first_treat", dose="dose"
)


def _rounding_fit(df, survey_design=None, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = ContinuousDiD(seed=1, **kw).fit(df, survey_design=survey_design, **_ROUNDING_KW)
    return res, [str(w.message) for w in rec if "at the rounding level" in str(w.message)]


class TestRoundingLevelStandardErrors:
    """#1080: an SE that is only rounding residue gives no inference."""

    @staticmethod
    def _assert_curve_withheld(curve, expected):
        np.testing.assert_allclose(curve.effects, expected, rtol=1e-9)
        for arr in (curve.se, curve.conf_int_lower, curve.conf_int_upper):
            assert np.all(np.isnan(arr))
        frame = curve.to_dataframe()
        assert frame["p_value"].isna().all() and frame["t_stat"].isna().all()

    @pytest.mark.parametrize("unit_of_dose", [1.0, 1e-6, 1e6])
    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    @pytest.mark.parametrize("kw", [dict(degree=1), dict(treatment_type="discrete")])
    def test_curves_of_an_outcome_without_noise(self, kw, n_bootstrap, unit_of_dose):
        df = _noiseless_panel()
        df["dose"] *= unit_of_dose
        res, msgs = _rounding_fit(df, n_bootstrap=n_bootstrap, **kw)
        self._assert_curve_withheld(res.dose_response_att, 2.0 * res.dose_grid / unit_of_dose)
        self._assert_curve_withheld(res.dose_response_acrt, 2.0 / unit_of_dose)
        assert res.overall_acrt == pytest.approx(2.0 / unit_of_dose)
        assert np.isnan(res.overall_acrt_p_value)
        assert np.all(np.isnan(res.overall_acrt_conf_int))
        # The doses vary, so the overall ATT has a genuine variance.
        assert res.se > 1e-3 and np.isfinite(res.p_value)
        assert (
            len(msgs) == 1
            and "ACRT(d) (cutoff per unit of dose) at" in msgs[0]
            and "overall ATT" not in msgs[0]
        )

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_constant_effect_withholds_the_overall_att_and_event_study(self, n_bootstrap):
        df = _noiseless_panel(y=lambda d: 0.0 * d + 0.7)
        res, msgs = _rounding_fit(df, n_bootstrap=n_bootstrap, treatment_type="discrete")
        assert res.att == pytest.approx(0.7)
        assert np.isnan(res.p_value) and np.all(np.isnan(res.conf_int))
        assert np.isnan(res.se) and "the overall ATT" in msgs[0]
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            es = _es(res)
        assert es.loc[0, "att"] == pytest.approx(0.7)
        assert es.loc[0, ["se", "p_value", "conf_int_lower", "conf_int_upper"]].isna().all()
        named = [w for w in rec if "event time 0" in str(w.message)]
        # A bootstrapped fit relays its event study, which the fit warned about.
        assert len(named) == int(n_bootstrap == 0)
        assert n_bootstrap == 0 or "event time 0" in msgs[0]

    @pytest.mark.parametrize("design", ["weights", "psu"])
    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_survey_designs(self, design, n_bootstrap):
        from diff_diff import SurveyDesign

        sd = SurveyDesign(weights="w", psu="psu" if design == "psu" else None)
        res, msgs = _rounding_fit(_noiseless_panel(), sd, degree=1, n_bootstrap=n_bootstrap)
        self._assert_curve_withheld(res.dose_response_acrt, 2.0)
        assert len(msgs) == 1

    @pytest.mark.parametrize("level", [0.0, 1e6])
    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    @pytest.mark.parametrize("kw", [dict(degree=3), dict(treatment_type="discrete")])
    def test_ordinary_noise_is_untouched(self, monkeypatch, kw, n_bootstrap, level):
        import diff_diff.utils as utils

        df = _noiseless_panel(level=level, noise=0.01, doses=(1.0, 2.0, 2.5, 3.0, 4.0))
        res, msgs = _rounding_fit(df, n_bootstrap=n_bootstrap, **kw)
        monkeypatch.setattr(utils, "ROUNDING_SE_RTOL", 0.0)
        ref, _ = _rounding_fit(df, n_bootstrap=n_bootstrap, **kw)
        assert not msgs and np.isfinite([res.se, res.overall_acrt_se]).all()
        for a, b in (
            (res.dose_response_att, ref.dose_response_att),
            (res.dose_response_acrt, ref.dose_response_acrt),
        ):
            assert np.isfinite(a.se).all()
            np.testing.assert_array_equal(a.se, b.se)
            np.testing.assert_array_equal(a.conf_int_lower, b.conf_int_lower)
        assert (res.se, res.overall_acrt_se) == (ref.se, ref.overall_acrt_se)

    def test_an_unused_cohort_does_not_set_the_scale(self):
        """A cohort treated from the first period enters no estimate, so its
        huge outcome must not raise the cutoff."""
        df = _noiseless_panel(noise=1e-3)
        early = df[df["dose"] > 0].assign(
            unit=lambda x: x["unit"] + 1000, first_treat=1, outcome=1e12
        )
        res, msgs = _rounding_fit(pd.concat([df, early]), degree=1)
        assert not msgs and res.se > 0 and np.isfinite(res.dose_response_acrt.se).all()

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_an_unused_period_does_not_set_the_scale(self, n_bootstrap):
        """Period 1 enters no returned estimate, whatever its level."""
        two = _noiseless_panel(noise=0.1)
        first, last = two[two["period"] == 1], two[two["period"] == 2]
        rng = np.random.default_rng(3)
        df = pd.concat(
            src.assign(period=t, first_treat=4 * (src["dose"] > 0)).assign(
                outcome=lambda x: x["outcome"] + 0.1 * rng.normal(size=len(x))
            )
            for t, src in ((1, first), (2, first), (3, first), (4, last), (5, last))
        )
        shifted = df.assign(outcome=df["outcome"] + 1e12 * (df["period"] == 1))
        kw = dict(degree=1, base_period="universal", anticipation=1, n_bootstrap=n_bootstrap)
        (a, _), (b, msgs) = _rounding_fit(df, **kw), _rounding_fit(shifted, **kw)
        assert not msgs and np.isfinite([b.se, b.overall_acrt_se]).all()
        assert (a.se, a.overall_acrt_se) == (b.se, b.overall_acrt_se)
        for name in ("dose_response_att", "dose_response_acrt"):
            np.testing.assert_array_equal(getattr(a, name).se, getattr(b, name).se)
            assert np.isfinite(getattr(b, name).se).all()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            pd.testing.assert_frame_equal(_es(a), _es(b))
        assert _es(b).loc[[0, 1], "p_value"].notna().all()

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_each_event_time_has_its_own_cutoff(self, n_bootstrap):
        """A huge outcome in the last period withholds that event time only."""
        two = _noiseless_panel(noise=0.1)
        last = two[two["period"] == 2]
        df = pd.concat([two, last.assign(period=3, outcome=last["outcome"] + 3.0)])
        shifted = df.assign(outcome=df["outcome"] + 1e12 * (df["period"] == 3))
        kw = dict(degree=1, n_bootstrap=n_bootstrap)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a, b = (_es(_rounding_fit(d, **kw)[0]) for d in (df, shifted))
        cols = ["se", "p_value", "conf_int_lower", "conf_int_upper"]
        assert a[cols].loc[[0, 1]].notna().all(axis=None)
        pd.testing.assert_series_equal(a.loc[0, cols], b.loc[0, cols])
        assert b.loc[1, cols].isna().all() and np.isfinite(b.loc[1, "att"])

    @staticmethod
    def _discrete_fit(dose, base, change, n_bootstrap, x=None):
        n = len(dose)
        df = pd.concat(
            pd.DataFrame(
                dict(unit=np.arange(n), period=t, first_treat=2 * (dose > 0), dose=dose)
            ).assign(outcome=base + change * (t == 2), x=0.0 if x is None else x)
            for t in (1, 2)
        )
        record = []
        covariates = None if x is None else ["x"]
        res = _cid_fit(df, covariates, n_bootstrap, record, treatment_type="discrete")
        return res, [m for m in record if "rounding level" in m]

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_one_cutoff_for_all_doses(self, n_bootstrap):
        """An outcome level of 1e9 at one dose is harmless; 1e12 withholds all."""
        dose = np.repeat([0.0, 1.0, 2.0, 4.0], 30)
        change = 2 * dose + np.tile([-0.125, 0.125], 60)
        plain, large, extreme = (
            self._discrete_fit(dose, np.where(dose == 4, level, 0.0), change, n_bootstrap)
            for level in (0.0, 1e9, 1e12)
        )
        assert not plain[1] and not large[1] and len(extreme[1]) == 1
        for name in ("dose_response_att", "dose_response_acrt"):
            a, b, c = (getattr(r[0], name) for r in (plain, large, extreme))
            assert np.isfinite(a.se).all()
            np.testing.assert_array_equal(a.se, b.se)
            np.testing.assert_array_equal(a.effects, c.effects)
            assert np.isnan(c.se).all() and np.isnan(c.conf_int_lower).all()

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    @pytest.mark.parametrize("source", ["control change", "counterfactual"])
    def test_a_large_value_that_cancels_still_leaves_residue(self, source, n_bootstrap):
        """ACRT(2) is exactly 0, computed as a difference of large numbers."""
        dose = np.repeat([0.0, 1.0, 2.0, 4.0], [30, 31, 32, 30])
        control = dose == 0
        if source == "control change":
            x, change = None, np.where(control, 1e9, 2.0)
        else:
            sign = np.tile([-1.0, 1.0], 62)[: len(dose)]
            x, change = np.where(control, sign, 1e6), np.where(control, sign, 2.0)
        res, _ = self._discrete_fit(dose, np.zeros(len(dose)), change, n_bootstrap, x)
        acrt = res.dose_response_acrt
        np.testing.assert_allclose(acrt.effects[1:], 0, atol=1e-5)
        assert not np.any(acrt.se > 0) and np.isnan(acrt.conf_int_lower).all()

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("order", [None, 3, 10])
    def test_covariate_terms_that_cancel_leave_residue(self, order, method, n_bootstrap):
        """x - z is small, x and z are near 1e6; the slope at dose 2 is exactly 0.

        The residue depends on the order of the units and on the platform.
        """
        common = np.random.default_rng(0).integers(-16, 17, (40, 2)) / 8
        profiles = []
        for d in (1, 2, 4):
            far = np.repeat([2.0**19 * d + k for k in (-8, -4, 0, 4, 8)], 8)
            profiles += [common, np.column_stack([far, far])]
        x, z = np.vstack(profiles * 2).T  # every treated unit has a matched control
        dose = np.r_[np.repeat([1.0, 2.0, 4.0], 80), np.zeros(240)]
        if order is not None:
            rows = np.random.default_rng(order).permutation(480)
            x, z, dose = x[rows], z[rows], dose[rows]
        df = pd.concat(
            pd.DataFrame(
                dict(unit=np.arange(480), period=t, first_treat=2 * (dose > 0), dose=dose, x=x, z=z)
            ).assign(outcome=(x - z + 2.0 * (dose > 0)) * (t == 2))
            for t in (1, 2)
        )
        kw = dict(treatment_type="discrete", estimation_method=method)
        acrt = _cid_fit(df, ["x", "z"], n_bootstrap, **kw).dose_response_acrt
        assert abs(acrt.effects[1]) < 1e-8
        assert not acrt.se[1] > 0 and np.isnan(acrt.conf_int_lower[1])

    def test_an_infinite_bound_does_not_skip_the_screen(self):
        from diff_diff import SurveyDesign

        df = _noiseless_panel().assign(psu=lambda x: x["unit"] // 30)
        res, msgs = _rounding_fit(
            df, SurveyDesign(psu="psu"), degree=1, dvals=np.array([1.0, 2.0]), alpha=1e-240
        )
        self._assert_curve_withheld(res.dose_response_att, [2.0, 4.0])
        self._assert_curve_withheld(res.dose_response_acrt, 2.0)
        assert "ATT(d) at dose(s) 1, 2" in msgs[0]

    def test_a_kit_without_the_scale_is_not_screened(self):
        df = _noiseless_panel(y=lambda d: 0.0 * d + 0.7)
        res, _ = _rounding_fit(df, treatment_type="discrete")
        with pytest.warns(RuntimeWarning, match="rounding level"):
            assert np.isnan(_es(res).loc[0, "se"])
        del res._aggregation_kit.bookkeeping["outcome_scales"]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            row = _es(res).loc[0]
        assert row["se"] > 0 and np.isfinite(row["p_value"])


class TestMissingDose:
    """Treated units without a dose leave the whole fit (issue #983)."""

    @staticmethod
    def _panel():
        rng = np.random.default_rng(0)
        rows = []
        for u in range(60):
            g = 0 if u < 20 else (2 if u < 40 else 3)
            d = 0.0 if g == 0 else float(rng.uniform(1, 3))
            for t in (1, 2, 3):
                y = 0.2 * t + (d if g and t >= g else 0.0) + rng.normal(0, 0.1)
                rows.append((u, t, g, d, y, 1.0))
        return pd.DataFrame(rows, columns=["unit", "time", "g", "dose", "y", "w"])

    @staticmethod
    def _fit(df, **kw):
        return ContinuousDiD(degree=1, num_knots=0).fit(
            df, outcome="y", unit="unit", time="time", first_treat="g", dose="dose", **kw
        )

    @pytest.mark.parametrize("survey", [False, True])
    def test_the_fit_equals_the_one_without_their_rows(self, survey):
        from diff_diff.survey import SurveyDesign

        df = self._panel()
        gone = df["unit"].isin(range(21, 33))
        missing = df.copy()
        missing.loc[gone, "dose"] = np.nan
        kw = {"survey_design": SurveyDesign(weights="w")} if survey else {}
        with pytest.warns(UserWarning, match="Dropping 12 treated units with a missing 'dose'"):
            res = self._fit(missing, **kw)
        absent = self._fit(df[~gone], **kw)
        for name in ("att", "overall_acrt"):
            assert getattr(res, name) == pytest.approx(getattr(absent, name), rel=1e-12)
        if survey:  # sampled units outside the domain: the design keeps them at weight zero
            absent = self._fit(df.assign(w=df["w"].where(~gone, 0.0)), **kw)
        for name in ("se", "overall_acrt_se"):
            assert getattr(res, name) == pytest.approx(getattr(absent, name), rel=1e-12)

    def test_a_census_has_no_sampling_variance(self):
        from diff_diff.survey import SurveyDesign

        df = self._panel().assign(N=60.0)
        df.loc[df["unit"].isin(range(21, 33)), "dose"] = np.nan
        design = SurveyDesign(weights="w", psu="unit", fpc="N")
        with pytest.warns(UserWarning, match="Dropping 12 treated units"):
            res = self._fit(df, survey_design=design)
        assert np.isfinite(res.att) and res.se == pytest.approx(0.0, abs=1e-12)

    def test_equal_survey_weights_change_nothing(self):
        from diff_diff.survey import SurveyDesign

        df = self._panel()
        df.loc[df["unit"].isin(range(21, 33)), "dose"] = np.nan
        with pytest.warns(UserWarning, match="Dropping 12 treated units"):
            plain = self._fit(df)
            weighted = self._fit(df, survey_design=SurveyDesign(weights="w"))
        assert weighted.att == pytest.approx(plain.att, rel=1e-10)

    def test_a_late_adopter_without_a_dose_is_no_control_either(self):
        df = self._panel()
        gone = df["unit"].isin(range(45, 55))
        df.loc[gone & (df["time"] == 2), "y"] += 5.0  # before its own adoption in period 3
        missing = df.copy()
        missing.loc[gone, "dose"] = np.nan
        est = ContinuousDiD(degree=1, num_knots=0, control_group="not_yet_treated")
        names = dict(outcome="y", unit="unit", time="time", first_treat="g", dose="dose")
        with pytest.warns(UserWarning, match="Dropping 10 treated units"):
            res = est.fit(missing, **names)
        assert res.att == pytest.approx(est.fit(df[~gone], **names).att, rel=1e-12)

    def test_nullable_doses_and_text_weights(self):
        from diff_diff.survey import SurveyDesign

        df = self._panel()
        df.loc[df["unit"].isin([3, 25]), "dose"] = np.nan
        nullable = df.assign(dose=df["dose"].astype("Float64"), w=df["w"].astype(str))
        design = SurveyDesign(weights="w")
        with pytest.warns(UserWarning, match="Dropping 1 treated units"):
            res = self._fit(nullable, survey_design=design)
            plain = self._fit(df, survey_design=design)
        assert (res.att, res.se) == pytest.approx((plain.att, plain.se), rel=1e-12)

    def test_dose_stated_on_one_row_is_enough(self):
        df = self._panel()
        partial = df.copy()
        partial.loc[(partial["unit"] == 25) & (partial["time"] > 1), "dose"] = np.nan
        assert self._fit(partial).att == self._fit(df).att

    def test_unit_of_weight_zero_stays_in_the_design(self):
        from diff_diff.survey import SurveyDesign

        df = self._panel()
        df.loc[df["unit"].isin([25, 45]), "w"] = 0.0
        missing = df.copy()
        missing.loc[missing["unit"].isin([25, 45]), "dose"] = np.nan
        design = SurveyDesign(weights="w")
        with pytest.warns(UserWarning, match="Dropping 2 treated units"):
            res = self._fit(missing, survey_design=design)
        stated = self._fit(df, survey_design=design)
        assert (res.att, res.se) == pytest.approx((stated.att, stated.se), rel=1e-12)

    @pytest.mark.parametrize("weight", [0.0, 1.0])
    def test_a_cohort_without_any_dose_does_not_stop_the_fit(self, weight):
        from diff_diff.survey import SurveyDesign

        df = self._panel()
        late = df["g"] == 3
        df["dose"] = np.where(df["g"] > 0, 1.0 + df["unit"] % 2, 0.0)
        missing = df.assign(dose=df["dose"].mask(late), w=df["w"].where(~late, weight))
        est = ContinuousDiD(treatment_type="discrete")
        names = dict(outcome="y", unit="unit", time="time", first_treat="g", dose="dose")
        with pytest.warns(UserWarning, match="Dropping 20 treated units"):
            res = est.fit(missing, **names, survey_design=SurveyDesign(weights="w"))
        assert res.att == pytest.approx(est.fit(df[~late], **names).att, rel=1e-10)
        assert np.isfinite(res.se) and res.se > 0

    def test_nullable_doses_keep_wide_unit_ids(self):
        df = self._panel()
        wide = df.assign(unit=df["unit"] + 2**60, dose=df["dose"].astype("Float64"))
        wide.loc[df["unit"] == 25, "dose"] = pd.NA
        with pytest.warns(UserWarning, match="Dropping 1 treated units"):
            res = self._fit(wide)
        assert res.att == pytest.approx(self._fit(df[df["unit"] != 25]).att, rel=1e-12)

    def test_never_treated_unit_without_a_dose_still_fits(self):
        df = self._panel()
        missing = df.copy()
        missing.loc[missing["unit"] == 3, "dose"] = np.nan
        with pytest.warns(UserWarning, match="zeroing the dose"):
            res = self._fit(missing)
        assert res.att == self._fit(df).att


class TestCovariateDoseCurve:
    """ATT(d) with covariates averages over all treated units (issue #1307)."""

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("group", ["covariates", "plain"])
    def test_what_must_not_change(self, group, n_boot, monkeypatch):
        """Overall ATT and event study with covariates; everything without."""
        import json

        from diff_diff.bootstrap_chunking import effective_weight_backend
        from tests import _capture_continuous_did_covariate_baseline as base

        stored = json.loads(base.PATH.read_text())[effective_weight_backend()]
        cases = base.COVARIATE_CASES if group == "covariates" else base.PLAIN_CASES
        read = base.level_results if group == "covariates" else base.all_results
        for name, case in cases.items():
            with monkeypatch.context() as m:
                if n_boot and name == "lone":
                    # This baseline predates peer draws for units fitted exactly.
                    m.setattr(
                        "diff_diff.continuous_did._resample_exact_errors",
                        lambda draws, pool, mean_noise: draws,
                    )
                got = read(base.fit(case, n_boot))
            want = stored[f"{group}/{name}/{n_boot}"]
            assert got.keys() == want.keys()
            for key in want:
                np.testing.assert_allclose(
                    got[key], want[key], rtol=1e-9, atol=1e-11, err_msg=f"{name} {key}"
                )

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("shuffle", [False, True])
    @pytest.mark.parametrize("n_large", [1, 3])
    def test_a_huge_outcome_at_one_dose_leaves_the_others(self, method, shuffle, n_large):
        """Each discrete dose has its own regression: outcomes near 2**56 at other
        doses round neither ATT(1), ATT(2) nor the slope between them."""
        n_c, levels = 200, 2 + n_large
        dose = np.r_[np.zeros(n_c), np.repeat(np.arange(1.0, levels + 1), 40)]
        x = np.tile([0.0, 1.0], len(dose) // 2)
        noise = 0.125 * np.tile([1.0, 1.0, -1.0, -1.0], len(dose) // 4)
        change = 0.25 * x + noise + (dose > 0) + 2 * dose
        change = np.where(dose > 2, 2.0**56 + 512 * x, change)
        ids = np.arange(len(dose))
        if shuffle:
            ids = np.random.default_rng(0).permutation(ids)
        first = np.where(dose > 0, 2, 0)
        data = pd.concat(
            pd.DataFrame(dict(unit=ids, period=t, outcome=y, first_treat=first, dose=dose, x1=x))
            for t, y in ((1, np.zeros(len(dose))), (2, change))
        ).sort_values(["unit", "period"], ignore_index=True)
        res = self._run(data, treatment_type="discrete", estimation_method=method)
        np.testing.assert_allclose(res.dose_response_att.effects[:2], [3.0, 5.0], atol=1e-12)
        np.testing.assert_allclose(res.dose_response_acrt.effects[:2], [3.0, 2.0], atol=1e-12)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_the_overall_att_is_not_the_average_of_the_curve(self, method):
        """Effect d (1 + x), dose 2 more likely at x = 1, conditional SPT holds:
        ATT_loc is 2.4 and the curve averages 2.25. The output says ATT_loc."""
        x = np.tile(np.repeat([0.0, 1.0], 100), 2)
        dose = np.r_[np.repeat([1.0, 2.0, 1.0, 2.0], [80, 20, 20, 80]), np.zeros(200)]
        change = 0.5 * x + dose * (1 + x) + np.tile([0.1, -0.1], 200)
        data = pd.concat(
            pd.DataFrame(
                dict(
                    unit=np.arange(400),
                    period=t,
                    outcome=y,
                    first_treat=np.where(dose > 0, 2, 0),
                    dose=dose,
                    x1=x,
                )
            )
            for t, y in ((1, np.zeros(400)), (2, change))
        )
        res = self._run(data, treatment_type="discrete", estimation_method=method)
        np.testing.assert_allclose(res.att, 2.4, atol=1e-12)
        np.testing.assert_allclose(res.dose_response_att.effects, [1.5, 3.0], atol=1e-12)
        for text in (repr(res), res.summary()):
            assert "ATT_loc" in text and "ATT_glob" not in text

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_controls_without_noise_give_a_single_unit_no_variance(self, n_boot):
        """A late cohort of one, controls that never change: no error variance for
        that unit, so inference on what it enters is NaN and the warning says why."""
        rng = np.random.default_rng(4)
        first = np.r_[np.zeros(40), np.full(40, 2), 3].astype(int)
        dose = (first > 0).astype(float)
        x, noise = rng.normal(size=81), rng.normal(0, 0.3, (81, 3))
        data = pd.concat(
            pd.DataFrame(
                dict(
                    unit=np.arange(81),
                    period=t,
                    outcome=np.where(first > 0, noise[:, t - 1] + dose * (t >= first), 0.0),
                    first_treat=first,
                    dose=dose,
                    x1=x,
                )
            )
            for t in (1, 2, 3)
        )
        record: list = []
        res = self._run(data, n_boot, record, treatment_type="discrete")
        assert np.isfinite(res.att)
        assert_nan_inference(
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
        )
        assert any("residuals above the rounding of the outcome" in m for m in record)

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_a_huge_outcome_where_only_the_mean_is_identified(self, n_boot):
        """Controls all at x = 0, treated balanced at -1 and 1 (Note #17): the mean
        counterfactual 0.5 is exact and does not pass through the huge outcomes."""
        dose = np.r_[np.zeros(40), np.repeat([1.0, 2.0, 3.0], 40)]
        x = np.where(dose > 0, np.tile([-1.0, 1.0], 80), 0.0)
        noise = 0.125 * np.tile([1.0, 1.0, -1.0, -1.0], 40)
        change = np.where(dose > 0, 1 + 2 * dose, 0.5) + noise
        change[dose == 3] = 2.0**56 + 512 * x[dose == 3]
        data = pd.concat(
            pd.DataFrame(
                dict(
                    unit=np.arange(160),
                    period=t,
                    outcome=y,
                    first_treat=np.where(dose > 0, 2, 0),
                    dose=dose,
                    x1=x,
                )
            )
            for t, y in ((1, np.zeros(160)), (2, change))
        )
        record: list = []
        res = self._run(data, n_boot, record, treatment_type="discrete")
        att, acrt = res.dose_response_att, res.dose_response_acrt
        np.testing.assert_allclose(att.effects[:2], [2.5, 4.5], atol=1e-12)
        np.testing.assert_allclose(acrt.effects[:2], [2.5, 2.0], atol=1e-12)
        assert np.isnan(att.se[:2]).all() and np.isnan(acrt.se[0])
        assert any("Note #17" in m for m in record)

    # -- the estimate and its standard error against an independent version ----

    @staticmethod
    def _run(data, n_boot=0, record=None, **kw):
        names = [c for c in data.columns if c.startswith("x")]
        kw.setdefault("estimation_method", "reg")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(n_bootstrap=n_boot, seed=1, **kw).fit(
                data, "outcome", "unit", "period", "first_treat", "dose", covariates=names
            )
        if record is not None:
            record.extend(str(w.message) for w in caught)
        return res

    @staticmethod
    def _targets(res, what):
        curves = (res.dose_response_att, res.dose_response_acrt)
        if what == "se":
            return np.r_[res.se, res.overall_acrt_se, curves[0].se, curves[1].se]
        return np.r_[res.att, res.overall_acrt, curves[0].effects, curves[1].effects]

    @staticmethod
    def _uncorrected(monkeypatch):
        import diff_diff.continuous_did as cdmod

        monkeypatch.setattr(cdmod, "_leverage_corrected", lambda resid, *_: resid)
        monkeypatch.setattr(cdmod, "_unit_error_sd", lambda sigma, w, _: np.zeros(len(w)))

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("cohorts", [(2,), (2, 3)])
    @pytest.mark.parametrize("dose", ["discrete", "degree 1", "degree 3"])
    def test_estimate_and_influence_function(self, monkeypatch, dose, cohorts, method):
        """Estimates equal a plain NumPy version, and standard errors its numerical derivative."""
        from tests import _cdid_covariate_oracle as oracle

        self._uncorrected(monkeypatch)
        discrete = dose == "discrete"
        arrays = oracle.panel(cohorts, seed=3, discrete=discrete)
        if discrete:
            terms, grid = oracle.Terms(levels=np.array([1.0, 2.0, 3.5])), np.array([1.0, 2.0, 3.5])
            kw = dict(treatment_type="discrete")
        else:
            degree = int(dose[-1])
            terms, grid = oracle.Terms(degree=degree), np.array([1.2, 2.0, 2.8])
            kw = dict(degree=degree, num_knots=0, dvals=grid)
        res = self._run(oracle.frame(*arrays), estimation_method=method, **kw)
        ones = np.ones(len(arrays[2]))
        want = oracle.estimate(*arrays, ones, terms, grid, method)
        np.testing.assert_allclose(self._targets(res, "effect"), want, rtol=1e-9)
        psi = oracle.influence(*arrays, terms, grid, method=method)
        np.testing.assert_allclose(
            self._targets(res, "se"), np.sqrt((psi**2).sum(axis=0)), rtol=1e-6
        )

    @pytest.mark.parametrize("dose", ["discrete", "spline"])
    @pytest.mark.parametrize("exact", [False, True])
    def test_corrected_standard_error(self, dose, exact):
        """Leverages, corrected residuals and the pooled term come from the full regression.

        ``exact``: units that alone identify a covariate's slope at their dose are fitted
        exactly, and only the pooled variance speaks for them."""
        from tests import _cdid_covariate_oracle as oracle
        from tests import _cdid_leverage_oracle as leverage

        Y, X, d, cohort = oracle.panel((2,), seed=5, discrete=dose == "discrete", periods=2)
        on = cohort > 0
        if dose == "discrete":
            levels = np.array([1.0, 2.0, 3.5])
            terms, grid = oracle.Terms(levels=levels), levels
            kw = dict(treatment_type="discrete")
        else:
            terms, grid = oracle.Terms(degree=1), np.array([1.2, 2.0, 2.8])
            kw = dict(degree=1, num_knots=0, dvals=grid)
        if exact:
            low, high = np.flatnonzero(on & (d < 2))[:2], np.flatnonzero(d > 2)[:8]
            own = np.r_[low[:1], high[:1]] if dose == "spline" else np.r_[low[:1], high]
            mid = np.flatnonzero(d == 2.0)[:8] if dose == "discrete" else []
            X[on, 1] = 0.0
            X[np.r_[own, mid].astype(int), 1] = 1.0
        res = self._run(oracle.frame(Y, X, d, cohort), **kw)
        dy, dt, W = (Y[:, 1] - Y[:, 0])[on], d[on], X[on] - X[on].mean(axis=0)
        B = terms.value(dt)
        Z = np.hstack([B] + [B * W[:, [j]] for j in range(2)])
        A, r, h, s2 = leverage.dose_fit(Z, dy - dy.mean())
        alone = h > 1 - 1e-8
        assert alone.sum() == (0 if not exact else 1 if dose == "discrete" else 2)
        r, corrected = np.where(alone, 0.0, r), np.where(alone, 0.0, h)
        coef = (A @ (dy - dy.mean())).reshape(3, -1)
        n_t, n_c = on.sum(), (~on).sum()
        Xc = np.column_stack([np.ones(n_c), X[~on]])
        G = np.linalg.solve(Xc.T @ Xc, Xc.T)
        dy_c = (Y[:, 1] - Y[:, 0])[~on]
        gamma = G @ dy_c
        mean_t = np.r_[1.0, X[on].mean(axis=0)]
        adjusted = dy - np.column_stack([np.ones(n_t), X[on]]) @ gamma
        if_att_t = (adjusted - adjusted.mean()) / n_t
        if_att_c = -(mean_t @ G) * (dy_c - Xc @ gamma)
        if dose == "discrete":
            L = np.array([[1.0, 0, 0], [-1, 1, 0], [0, -1 / 1.5, 1 / 1.5]])
            const, per_unit = np.array([1.0, 0, 0]), terms.value(dt) @ L
            unit_const = terms.value(dt) @ const
        else:
            L, const, per_unit = terms.slope(grid), np.zeros(3), terms.slope(dt)
            unit_const = np.zeros(n_t)
        rows = np.vstack([per_unit.mean(axis=0), terms.value(grid), L])
        c = np.r_[unit_const.mean(), np.ones(3), const]
        slope_i = per_unit @ coef[0] + unit_const * adjusted.mean()
        loads = rows @ A[: B.shape[1]]
        psi_t = loads * leverage.hc2(r, corrected) + (rows @ coef[1:].T) @ W.T / n_t
        psi_t = psi_t + np.outer(c, if_att_t - (dy - dy.mean()) / n_t)
        psi_t[0] += (slope_i - slope_i.mean()) / n_t
        var = (psi_t**2).sum(axis=1) + c**2 * (if_att_c**2).sum() + s2 * (loads**2 * h).sum(axis=1)
        np.testing.assert_allclose(self._targets(res, "se")[1:], np.sqrt(var), rtol=1e-9)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("discrete", [True, False])
    def test_issue_1307(self, discrete, method):
        """The covariate drives dose and effect: the curve is that of all treated units."""
        rng = np.random.default_rng(0)
        n = 20_000
        x = rng.normal(size=n)
        on = rng.random(n) < 0.6
        q = (np.argsort(np.argsort(x + rng.normal(size=n))) + 0.5) / n
        dose = np.where(on, 1.0 + (np.floor(2 * q) if discrete else q), 0.0)
        change = 1 + 0.5 * x + dose * (1 + 0.5 * x) + 0.2 * rng.normal(size=n)
        first = x + rng.normal(size=n)
        data = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(n), 2),
                "period": np.tile([1, 2], n),
                "first_treat": np.repeat(np.where(on, 2, 0), 2),
                "dose": np.repeat(dose, 2),
                "x1": np.repeat(x, 2),
                "outcome": np.column_stack([first, first + change]).ravel(),
            }
        )
        grid = np.array([1.0, 2.0]) if discrete else np.array([1.1, 1.5, 1.9])
        kw = dict(treatment_type="discrete") if discrete else dict(degree=1, num_knots=0)
        res = self._run(data, dvals=grid, estimation_method=method, **kw)
        slope = 1 + 0.5 * x[on].mean()
        np.testing.assert_allclose(res.dose_response_att.effects, grid * slope, atol=0.05)
        np.testing.assert_allclose(res.dose_response_acrt.effects, slope, atol=0.05)
        assert res.overall_acrt == pytest.approx(slope, abs=0.05)
        assert res.att == pytest.approx((dose * (1 + 0.5 * x))[on].mean(), abs=0.05)

    @pytest.mark.parametrize("discrete", [True, False])
    def test_slopes_do_not_use_the_controls(self, discrete):
        from tests import _cdid_covariate_oracle as oracle

        Y, X, dose, cohort = oracle.panel((2,), seed=1, discrete=discrete, periods=2)
        kw = dict(treatment_type="discrete") if discrete else dict(num_knots=0)
        a = self._run(oracle.frame(Y, X, dose, cohort), **kw)
        Y2 = Y.copy()
        off = cohort == 0
        Y2[off, 1] += 5 + 3 * np.random.default_rng(9).normal(size=off.sum())
        b = self._run(oracle.frame(Y2, X, dose, cohort), **kw)
        assert abs(a.att - b.att) > 1
        first = 1 if discrete else 0  # ACRT(d_1) is measured from zero
        for name in ("effects", "se"):
            np.testing.assert_allclose(
                getattr(a.dose_response_acrt, name)[first:],
                getattr(b.dose_response_acrt, name)[first:],
                rtol=1e-9,
            )
        if not discrete:
            assert a.overall_acrt == pytest.approx(b.overall_acrt, rel=1e-9)
            assert a.overall_acrt_se == pytest.approx(b.overall_acrt_se, rel=1e-9)

    @pytest.mark.parametrize("gap", [1e-1, 1e-3, 1e-5, 1e-7])
    @pytest.mark.parametrize("seed", range(4))
    def test_close_doses_are_right_or_withheld(self, gap, seed):
        """Noise-free: doses in two clusters ``gap`` wide leave the cubic hard to fit."""
        rng = np.random.default_rng(seed)
        n_t, n_c = 60, 40
        dose = np.r_[np.repeat([1.0, 2.0], n_t // 2) + gap * rng.random(n_t), np.zeros(n_c)]
        x = rng.normal(size=n_t + n_c)
        on = dose > 0
        change = 1 + x + on * dose * (1 + 0.5 * x)
        first = rng.normal(size=len(x))
        data = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(len(x)), 2),
                "period": np.tile([1, 2], len(x)),
                "first_treat": np.repeat(np.where(on, 2, 0), 2),
                "dose": np.repeat(dose, 2),
                "x1": np.repeat(x, 2),
                "outcome": np.column_stack([first, first + change]).ravel(),
            }
        )
        grid = np.linspace(dose[on].min(), dose[on].max(), 7)
        res = self._run(data, num_knots=0, dvals=grid)
        slope = 1 + 0.5 * x[on].mean()
        got = res.dose_response_att.effects
        ok = np.isfinite(got)
        np.testing.assert_allclose(got[ok], (grid * slope)[ok], atol=1e-5)
        if gap == 1e-1:
            assert ok.all()

    # -- rounding ---------------------------------------------------------------

    @pytest.mark.parametrize("n_boot", [0, 199])
    def test_a_large_level_rounds_no_slope(self, n_boot):
        """Controls 2**50 above the treated: the level is lost, the slopes are not."""
        from tests import _cdid_covariate_oracle as oracle

        Y, X, dose, cohort = oracle.panel((2,), seed=2, discrete=True, periods=2)
        a = self._run(oracle.frame(Y, X, dose, cohort), n_boot, treatment_type="discrete")
        Y2 = Y.copy()
        Y2[cohort == 0, 1] += 2.0**50
        b = self._run(oracle.frame(Y2, X, dose, cohort), n_boot, treatment_type="discrete")
        for name in ("effects", "se"):
            np.testing.assert_allclose(
                getattr(a.dose_response_acrt, name)[1:],
                getattr(b.dose_response_acrt, name)[1:],
                rtol=1e-9,
            )
        assert np.isfinite(b.dose_response_acrt.se[1:]).all()

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("n_per", [12, 3])
    def test_rounding_gives_no_standard_error(self, n_per, n_boot):
        """No noise and a level of 2**50: nothing but rounding is left, with the
        treated pool (12 units per dose) and the control pool (3, fitted exactly)."""
        rng = np.random.default_rng(4)
        dose = np.r_[np.repeat([1.0, 2.0, 3.0], n_per), np.zeros(60)]
        x = rng.normal(size=len(dose))
        level = 2.0**50
        base = level + rng.normal(size=len(dose))
        change = 1 + x + dose * (dose > 0) * (1 + 0.5 * x)
        data = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(len(x)), 2),
                "period": np.tile([1, 2], len(x)),
                "first_treat": np.repeat(np.where(dose > 0, 2, 0), 2),
                "dose": np.repeat(dose, 2),
                "x1": np.repeat(x, 2),
                "outcome": np.column_stack([base, base + change]).ravel(),
            }
        )
        # The effect's variation with x is real sampling variation; take it out.
        data["outcome"] -= np.where(
            (data["period"] == 2) & (data["dose"] > 0), 0.5 * data["dose"] * data["x1"], 0.0
        )
        res = self._run(data, n_boot, treatment_type="discrete")
        assert np.isnan(res.dose_response_acrt.se[1:]).all()

    def test_a_difference_too_small_for_a_tolerance_is_withheld(self):
        """Covariates of 2**-25 at dose 1, and x - z = 2**-24 at dose 2: dose 2 does not
        show how the outcome moves with x - z at dose 1's values."""
        rng = np.random.default_rng(6)
        n = 20
        z = np.r_[rng.normal(size=2 * n), rng.normal(size=60)]
        x = z.copy()
        x[:n] = 2.0**-25 * rng.choice([-1.0, 1.0], n)
        z[:n] = 2.0**-25 * rng.choice([-1.0, 1.0], n)
        x[n : 2 * n] = z[n : 2 * n] + 2.0**-24
        x[2 * n :] = rng.normal(size=60)
        dose = np.r_[np.ones(n), np.full(n, 2.0), np.zeros(60)]
        Y = np.column_stack([np.zeros(len(x)), 1 + x - z + 2 * dose + rng.normal(size=len(x))])
        from tests import _cdid_covariate_oracle as oracle

        data = oracle.frame(Y, np.column_stack([x, z]), dose, np.where(dose > 0, 2, 0))
        res = self._run(data, treatment_type="discrete")
        assert np.isnan(res.dose_response_acrt.effects[1])
        assert np.isfinite(res.att)

    # -- small cells, one dose, invariance --------------------------------------

    @pytest.mark.parametrize(
        "doses,p,kw",
        [
            ([1.0], 2, dict(treatment_type="discrete")),
            ([1.0, 2.0, 2.0], 5, dict(treatment_type="discrete")),
            ([1.0, 1.3, 1.7, 2.2, 3.0], 5, dict(num_knots=0)),
        ],
    )
    def test_very_small_cells(self, doses, p, kw):
        """Fewer treated units than terms: no error, and the overall ATT as before."""
        from tests import _cdid_covariate_oracle as oracle

        rng = np.random.default_rng(8)
        dose = np.r_[doses, np.zeros(60)]
        X = rng.normal(size=(len(dose), p))
        Y = np.column_stack([rng.normal(size=len(dose)), dose + rng.normal(size=len(dose))])
        cohort = np.where(dose > 0, 2, 0)
        data = oracle.frame(Y, X, dose, cohort)
        res = self._run(data, **kw)
        want = oracle.overall_att(Y[:, 1] - Y[:, 0], X, dose > 0, np.ones(len(dose)), "reg")
        assert res.att == pytest.approx(want, rel=1e-9)
        assert np.isfinite(res.se)
        curve = res.dose_response_att.effects
        assert np.isfinite(curve).all() if len(doses) == 1 else np.isnan(curve).all()

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_one_dose_level_is_the_overall_att(self, monkeypatch, method):
        from tests import _cdid_covariate_oracle as oracle

        self._uncorrected(monkeypatch)
        Y, X, dose, cohort = oracle.panel((2,), seed=1, discrete=True)
        dose = np.where(dose > 0, 2.0, 0.0)
        res = self._run(
            oracle.frame(Y, X, dose, cohort), treatment_type="discrete", estimation_method=method
        )
        curve = res.dose_response_att
        assert curve.effects[0] == pytest.approx(res.att, rel=1e-10)
        assert curve.se[0] == pytest.approx(res.se, rel=1e-10)
        assert res.overall_acrt == pytest.approx(res.att / 2, rel=1e-10)
        assert res.overall_acrt_se == pytest.approx(res.se / 2, rel=1e-10)

    @pytest.mark.parametrize("discrete", [True, False])
    @pytest.mark.parametrize("n_per", [60, 9])
    def test_invariant_to_how_covariates_are_written(self, discrete, n_per):
        """Shift, scale, order and a copy; also (9 units) with fewer units than terms."""
        from tests import _cdid_covariate_oracle as oracle

        p = 2 if n_per == 60 else 4
        Y, X, dose, cohort = oracle.panel((2,), seed=4, discrete=discrete, p=p, n_per=n_per)
        kw = dict(treatment_type="discrete") if discrete else dict(num_knots=0)
        base = self._run(oracle.frame(Y, X, dose, cohort), **kw)
        scale = np.array([1e-9, 1e9, 3.0, 0.1])[:p]
        for other in (X + 1000.0, X * scale, X[:, ::-1], np.column_stack([X, X[:, 0]])):
            res = self._run(oracle.frame(Y, other, dose, cohort), **kw)
            for what in ("effect", "se"):
                np.testing.assert_allclose(
                    self._targets(res, what), self._targets(base, what), rtol=1e-7, atol=1e-9
                )
        if n_per == 9:
            assert np.isnan(base.overall_acrt) and np.isfinite(base.att)

    # -- what the treated units do not identify ----------------------------------

    @staticmethod
    def _category_panel(at_dose, n_per=20, extra_cohort=False, constant=False):
        """Three dose levels; category ``x1`` is present at the doses in ``at_dose`` only."""
        from tests import _cdid_covariate_oracle as oracle

        rng = np.random.default_rng(12)
        dose = np.r_[np.repeat([1.0, 2.0, 3.0], n_per), np.zeros(60)]
        cohort = np.where(dose > 0, 2, 0)
        if extra_cohort:  # a well-filled cohort beside it
            dose = np.r_[dose, np.repeat([1.0, 2.0, 3.0], 20)]
            cohort = np.r_[cohort, np.full(60, 3)]
        x = (rng.random(len(dose)) < 0.4).astype(float)
        x[(cohort == 2) & ~np.isin(dose, at_dose)] = 0.0
        if constant:
            x[cohort > 0] = 1.0
        n = len(dose)
        t = np.arange(1, 4)
        on = (cohort[:, None] > 0) & (t >= cohort[:, None])
        Y = rng.normal(size=(n, 1)) + 0.5 * t * (1 + x[:, None]) + dose[:, None] * on
        return oracle.frame(Y + rng.normal(size=Y.shape), x[:, None], dose, cohort)

    @pytest.mark.parametrize("n_boot", [0, 49])
    @pytest.mark.parametrize("extra_cohort", [False, True])
    def test_a_category_missing_at_one_dose(self, extra_cohort, n_boot):
        msgs: list = []
        data = self._category_panel([1.0, 3.0], extra_cohort=extra_cohort)
        res = self._run(data, n_boot, msgs, treatment_type="discrete")
        att, acrt = res.dose_response_att, res.dose_response_acrt
        for curve, missing in ((att, [False, True, False]), (acrt, [False, True, True])):
            np.testing.assert_array_equal(np.isnan(curve.effects), missing)
            for k, gone in enumerate(missing):
                row = _curve_row(curve, k)[1]
                if gone:
                    _nan_inf(*row)
                else:
                    assert np.isfinite(row[0]) and np.isfinite(row[2])
        assert np.isnan(res.overall_acrt)
        _nan_inf(
            res.overall_acrt_se,
            res.overall_acrt_t_stat,
            res.overall_acrt_p_value,
            res.overall_acrt_conf_int,
        )
        assert np.isfinite([res.att, res.se]).all()
        (msg,) = [m for m in msgs if "Note #19" in m]
        assert "cohort 2 (too few" in msg and "cohort 3" not in msg
        assert "ATT(d) at 2" in msg and "ACRT(d) at 2, 3" in msg and "the overall ACRT" in msg
        cell = res.group_time_effects[(2, 2)]
        np.testing.assert_array_equal(np.isnan(cell["att_d"]), [False, True, False])
        assert np.isnan(cell["acrt_glob"]) and np.isnan(cell["beta_hat"]).all()
        if extra_cohort:
            assert np.isfinite(res.group_time_effects[(3, 3)]["att_d"]).all()

    def test_error_action_raises_only_for_what_is_reported(self):
        data = self._category_panel([1.0, 3.0])
        kw = dict(treatment_type="discrete", rank_deficient_action="error")
        with pytest.raises(ValueError, match="Note #19"):
            self._run(data, **kw)
        # A cohort treated after the panel ends feeds no dose estimate.
        late = data.copy()
        late["unit"] += 10_000
        late = late[late["first_treat"] > 0].assign(first_treat=9)
        good = self._category_panel([1.0, 2.0, 3.0])
        msgs: list = []
        res = self._run(pd.concat([good, late]), record=msgs, **kw)
        assert np.isfinite(res.dose_response_att.effects).all()
        (msg,) = [m for m in msgs if "Note #19" in m]
        assert "cohort 9" in msg and "group_time_effects" in msg
        cell = res.group_time_effects[(9, 2)]
        assert np.isnan(cell["att_d"][1])
        # The warning names what is NaN, and the other dose is not.
        named = [d for d in (1.0, 2.0) if f"ATT(d) at {d:g} " in msg or f"ATT(d) at {d:g}," in msg]
        assert named == [2.0] and np.isfinite(cell["att_d"][0])

    def test_a_covariate_constant_among_the_treated_is_kept(self):
        data = self._category_panel([1.0, 2.0, 3.0], constant=True)
        res = self._run(data, treatment_type="discrete", rank_deficient_action="error")
        assert np.isfinite(self._targets(res, "effect")).all()
        assert np.isfinite(self._targets(res, "se")).all()

    def test_a_dose_seen_only_at_average_covariates(self):
        """The level is identified at the average, but not at the units' covariates."""
        from tests import _cdid_covariate_oracle as oracle

        rng = np.random.default_rng(3)
        dose = np.r_[np.repeat([1.0, 2.0], 20), np.zeros(40)]
        x = np.r_[np.tile([1.0, -1.0], 10), np.zeros(20), rng.normal(size=40)]
        Y = np.column_stack([np.zeros(80), dose * (1 + x) + rng.normal(size=80)])
        data = oracle.frame(Y, x[:, None], dose, np.where(dose > 0, 2, 0))
        res = self._run(data, treatment_type="discrete")
        np.testing.assert_array_equal(np.isnan(res.dose_response_att.effects), [False, True])

    def test_nearly_collinear_treated_covariates(self):
        """Told apart by the controls, not by the treated units: the curve goes, the ATT stays."""
        from tests import _cdid_covariate_oracle as oracle

        Y, X, dose, cohort = oracle.panel((2,), seed=4, discrete=True, periods=2)
        on = cohort > 0
        X[on, 1] = X[on, 0] + 2.0**-30 * np.random.default_rng(1).normal(size=on.sum())
        msgs: list = []
        res = self._run(oracle.frame(Y, X, dose, cohort), record=msgs, treatment_type="discrete")
        assert np.isnan(res.dose_response_att.effects).all() and np.isnan(res.overall_acrt)
        assert np.isfinite([res.att, res.se]).all()
        (msg,) = [m for m in msgs if "Note #19" in m]
        assert "nearly collinear among its treated units" in msg

    # -- controls that do not identify the counterfactual (Note #17) --------------

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("discrete", [True, False])
    @pytest.mark.parametrize("kind", ["outside", "far", "collinear"])
    def test_slopes_survive_controls_that_identify_no_level(self, kind, discrete, method, n_boot):
        """No control has x2 = 1 ("outside", or "far" away at 1e12), or the controls'
        covariates are nearly collinear: the levels go, the slopes stay."""
        from tests import _cdid_covariate_oracle as oracle

        Y, X, dose, cohort = oracle.panel((2,), seed=2, discrete=discrete, periods=2)
        off = cohort == 0
        rng = np.random.default_rng(3)
        if kind == "collinear":
            X[off, 1] = X[off, 0] + 2.0**-30 * rng.normal(size=off.sum())
        else:
            X[:, 1] = np.where(off, 0.0, rng.random(len(dose)) < 0.5)
        reference = X.copy()
        reference[off, 1] = rng.normal(size=off.sum())  # controls that identify it
        if kind == "far":
            X[:, 1] *= 1e12
        kw = dict(treatment_type="discrete") if discrete else dict(num_knots=0)
        kw["estimation_method"] = method
        msgs: list = []
        res = self._run(oracle.frame(Y, X, dose, cohort), n_boot, msgs, **kw)
        ref = self._run(oracle.frame(Y, reference, dose, cohort), n_boot, **kw)
        assert np.isnan(res.att) and np.isnan(res.dose_response_att.effects).all()
        first = 1 if discrete else 0
        for name in ("effects", "se"):
            got = getattr(res.dose_response_acrt, name)
            np.testing.assert_allclose(
                got[first:], getattr(ref.dose_response_acrt, name)[first:], rtol=1e-7
            )
            assert np.isnan(got[:first]).all()
        assert np.isnan(res.overall_acrt) == discrete
        assert len(_note17(msgs)) == 1 and not [m for m in msgs if "Note #19" in m]

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("exact", [False, True])
    def test_controls_at_an_extreme_level_are_no_pool(self, monkeypatch, exact, n_boot):
        """Nine treated units borrow the controls' error SD. At 2**44 the controls'
        noise is at the rounding level of their outcomes: they are then no
        pool (HC3, or NaN where a unit is fitted exactly), not a pool of zero."""
        rng = np.random.default_rng(0)
        doses = [1.0] * 4 + [2.0] * 2 + [3.0] * 3 if exact else [1.0] * 3 + [2.0] * 3 + [3.0] * 3
        data = _cid_panel(
            [(2, doses, {"x": rng.normal(size=9)}), (0, [0.0] * 60, {"x": rng.normal(size=60)})],
            seed=1,
        )
        data["outcome"] = np.round(data["outcome"] * 256) / 256  # the offset adds exactly
        far = data.copy()
        far.loc[far["first_treat"] == 0, "outcome"] += 2.0**44
        kw = dict(treatment_type="discrete")
        pooled = _cid_fit(data, ["x"], n_boot, **kw).dose_response_acrt
        got = _cid_fit(far, ["x"], n_boot, **kw).dose_response_acrt
        monkeypatch.setattr("diff_diff.continuous_did._enough_df", lambda df: False)
        want = _cid_fit(data, ["x"], n_boot, **kw).dose_response_acrt
        assert np.isfinite(pooled.se).all()
        assert np.isfinite(got.se[1:]).all() != exact
        np.testing.assert_allclose(got.effects[1:], want.effects[1:], rtol=1e-12)
        np.testing.assert_allclose(got.se[1:], want.se[1:], rtol=1e-9)
        np.testing.assert_allclose(got.conf_int_lower[1:], want.conf_int_lower[1:], rtol=1e-9)

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_warns_where_a_dose_does_not_surround_the_covariates(self, method, n_boot):
        """Dose 1 holds x in [-2, -1], dose 2 x in [1, 2]: ATT(d) for all treated
        units extends the linear model. The numbers are kept."""
        rng = np.random.default_rng(0)
        far = np.r_[rng.uniform(-2, -1, 100), rng.uniform(1, 2, 100)]
        near = rng.uniform(-2, 2, 200)
        kw = dict(treatment_type="discrete", estimation_method=method)
        doses, zero = [1.0] * 100 + [2.0] * 100, [0.0] * 200
        for x, fires in ((far, True), (near, False)):
            data = _cid_panel([(2, doses, {"x": x}), (0, zero, {"x": near})], seed=2)
            data["z"] = data["unit"].map(dict(zip(data["unit"].unique(), rng.normal(size=400))))
            messages: list = []
            res = _cid_fit(data, ["x", "z"], n_boot, messages, **kw)
            hits = [m for m in messages if "beyond the data" in m]
            assert len(hits) == fires
            if fires:
                assert "cohort 2 at dose 1 (x), 2 (x)." in hits[0]
            for part in (res.dose_response_att, res.dose_response_acrt):
                assert np.isfinite(part.effects).all() and np.isfinite(part.se).all()
        spline = dict(treatment_type="continuous", degree=1, num_knots=0)
        data = _cid_panel([(2, doses, {"x": far}), (0, zero, {"x": near})], seed=2)
        messages = []
        _cid_fit(data, ["x"], 0, messages, **spline)
        assert not [m for m in messages if "beyond the data" in m]

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("small", [2.0**-22, 2.0**-23, 2.0**-40])
    def test_spline_covariate_slope_missing_beyond_the_knot(self, small, method, n_boot):
        """x does not vary at the top dose and barely at the knot: past the knot no
        slope in x is known, however small the variation that is kept."""
        sign = np.tile([1.0, -1.0], 12)
        doses = np.repeat([1.25, 2.25, 3.25], 24)
        z = np.random.default_rng(4).uniform(-1, 1, 72)
        x = np.r_[sign, sign * small, np.zeros(24)]
        data = _cid_panel([(2, doses, {"x": x}), (0, np.zeros(72), {"x": z})], seed=6)
        kw = dict(degree=1, num_knots=1, dvals=np.array([1.25, 2.35, 2.75, 3.25]))
        kw["estimation_method"] = method
        messages: list = []
        res = _cid_fit(data, ["x"], n_boot, messages, **kw)
        att, acrt = res.dose_response_att, res.dose_response_acrt
        for part in (att, acrt):
            rows = part.to_dataframe().iloc[1:]
            for name in ("effect", "se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"):
                assert rows[name].isna().all()
        assert np.isfinite([att.effects[0], att.se[0], res.att, res.se]).all()
        assert np.isnan([res.overall_acrt, res.overall_acrt_se]).all()
        assert sum("do not identify it for cohort 2" in m for m in messages) == 1
        with pytest.raises(ValueError, match="do not identify it for cohort 2"):
            _cid_fit(data, ["x"], n_boot, rank_deficient_action="error", **kw)

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("scale", [1.0, 3.0])
    def test_covariate_constant_at_the_treated_mean_at_one_dose(self, scale, method, n_boot):
        """Its centred values there are rounding, not variation: withheld."""
        rng = np.random.default_rng(3)
        half = np.arange(-9.5, 10)
        x, z = np.r_[np.zeros(20), half, half] * scale, rng.uniform(-9, 9, 60) * scale
        doses = np.repeat([1.0, 2.0, 3.0], 20)
        data = _cid_panel([(2, doses, {"x": x}), (0, np.zeros(60), {"x": z})], seed=5)
        kw = dict(treatment_type="discrete", estimation_method=method)
        messages: list = []
        res = _cid_fit(data, ["x"], n_boot, messages, **kw)
        att, acrt = res.dose_response_att, res.dose_response_acrt
        for part, kept in ((att, [False, True, True]), (acrt, [False, False, True])):
            for name in ("effects", "se", "conf_int_lower", "conf_int_upper"):
                np.testing.assert_array_equal(np.isfinite(getattr(part, name)), kept)
        assert np.isnan([res.overall_acrt, res.overall_acrt_se]).all()
        assert np.isfinite([res.att, res.se]).all()
        assert sum("do not identify it for cohort 2" in m for m in messages) == 1
        with pytest.raises(ValueError, match="do not identify it for cohort 2"):
            _cid_fit(data, ["x"], n_boot, rank_deficient_action="error", **kw)

    @pytest.mark.parametrize("n_boot", [0, 199])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_overall_acrt_kept_without_the_slope_at_each_dose(self, method, n_boot):
        """x = +-1 at the outer doses and 0 between: under a quadratic the average
        slope is the secant and is identified, each dose's own slope is not."""
        sign = np.tile([1.0, -1.0], 12)
        doses = np.repeat([1.25, 2.25, 3.25], 24)
        z = np.random.default_rng(4).uniform(-1, 1, 72)
        x = np.r_[sign, np.zeros(24), sign]
        data = _cid_panel([(2, doses, {"x": x}), (0, np.zeros(72), {"x": z})], seed=6)
        messages: list = []
        res = _cid_fit(
            data, ["x"], n_boot, messages, degree=2, num_knots=0, estimation_method=method
        )
        assert np.isfinite(res.overall_acrt)
        assert_nan_inference(
            {
                "se": res.overall_acrt_se,
                "t_stat": res.overall_acrt_t_stat,
                "p_value": res.overall_acrt_p_value,
                "conf_int": res.overall_acrt_conf_int,
            }
        )
        assert sum("its inference is NaN" in m for m in messages) == 1

    def test_a_withheld_dose_gets_no_overlap_warning(self):
        """A category missing at dose 1 is withheld, with that warning alone."""
        rng = np.random.default_rng(1)
        z = np.r_[np.zeros(20), np.tile([0.0, 1.0], 10)]
        data = _cid_panel(
            [
                (2, [1.0] * 20 + [2.0] * 20, {"x": z}),
                (0, [0.0] * 40, {"x": rng.integers(0, 2, 40).astype(float)}),
            ],
            seed=3,
        )
        messages: list = []
        res = _cid_fit(data, ["x"], 0, messages, treatment_type="discrete")
        assert np.isnan(res.dose_response_att.effects[0])
        assert np.isfinite(res.dose_response_att.effects[1])
        assert not [m for m in messages if "beyond the data" in m]

    def test_cells_share_one_design_factorisation(self, monkeypatch):
        import diff_diff.continuous_did as cdid
        from tests import _cdid_covariate_oracle as oracle

        real, seen = cdid._dose_fit_operator, []

        def spy(design, weights, **kw):
            seen.append(design.shape[1])
            return real(design, weights, **kw)

        monkeypatch.setattr(cdid, "_dose_fit_operator", spy)
        data = oracle.frame(*oracle.panel((2, 3), seed=3))
        res = self._run(data, degree=1, num_knots=0)
        assert len(res.group_time_effects) > 2
        assert sum(k > 2 for k in seen) == 2  # one per cohort

    # -- bootstrap and coverage --------------------------------------------------

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("discrete", [True, False])
    def test_bootstrap_agrees(self, ci_params, discrete, method):
        from tests import _cdid_covariate_oracle as oracle

        data = oracle.frame(*oracle.panel((2, 3), seed=3, discrete=discrete))
        kw = dict(treatment_type="discrete") if discrete else dict(degree=1, num_knots=0)
        n_boot = ci_params.bootstrap(1999, min_n=499)
        a = self._targets(self._run(data, estimation_method=method, **kw), "se")
        b = self._targets(self._run(data, n_boot, estimation_method=method, **kw), "se")
        np.testing.assert_allclose(b, a, rtol=0.15 if n_boot >= 499 else 0.40)

    @pytest.mark.slow
    @pytest.mark.parametrize("discrete", [True, False])
    @pytest.mark.parametrize("n", [300, 1000])
    def test_coverage(self, n, discrete):
        """95% intervals of ATT(d) and the overall ACRT, true ATT(d) = d."""
        from scipy.stats import norm

        from tests import _cdid_covariate_oracle as oracle

        grid = np.array([1.0, 2.0, 3.0]) if discrete else np.array([1.1, 1.75, 2.4])
        kw = dict(treatment_type="discrete") if discrete else dict(dvals=grid)
        truth = np.r_[1.0, grid]
        hits = []
        for seed in range(400):
            rng = np.random.default_rng(seed)
            x = rng.normal(size=n)
            on = rng.random(n) < 0.5
            q = norm.cdf((0.7 * x + rng.normal(size=n)) / np.sqrt(1.49))
            dose = np.where(on, 1 + (np.floor(3 * q) if discrete else 1.5 * q), 0.0)
            change = 1 + 0.5 * x + dose * (1 + 0.5 * x) + rng.normal(size=n)
            Y = np.column_stack([np.zeros(n), change])
            res = self._run(oracle.frame(Y, x[:, None], dose, np.where(on, 2, 0)), **kw)
            est = np.r_[res.overall_acrt, res.dose_response_att.effects]
            se = np.r_[res.overall_acrt_se, res.dose_response_att.se]
            hits.append(np.abs(est - truth) < 1.96 * se)
        cover = np.mean(hits, axis=0)
        assert ((cover > 0.915) & (cover < 0.98)).all(), cover


class TestStepCurveSlope:
    """degree=0 with an interior knot has no slope to report (issue #1266)."""

    @staticmethod
    def _panel():
        rng = np.random.default_rng(0)
        doses = np.concatenate(
            [np.zeros(60), np.full(60, 2.5), np.linspace(1, 2.4, 20), np.linspace(2.6, 4, 20)]
        )
        rows = []
        for u, d in enumerate(doses):
            effect = 0.0 if d == 0 else (2.0 if d < 2.5 else 10.0)
            for t in (1, 2):
                y = 0.5 * t + effect * (t == 2) + rng.normal(0, 0.5)
                rows.append((u, t, 2 if d > 0 else 0, d, y))
        return pd.DataFrame(rows, columns=["unit", "time", "g", "dose", "y"])

    def _fit(self, **kw):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(degree=0, dvals=np.array([1.5, 2.5, 3.5]), **kw).fit(
                self._panel(), outcome="y", unit="unit", time="time", first_treat="g", dose="dose"
            )
        return res, [str(w.message) for w in caught]

    @pytest.mark.parametrize("n_bootstrap", [0, 49])
    def test_slopes_are_withheld_and_levels_kept(self, n_bootstrap):
        res, messages = self._fit(num_knots=1, n_bootstrap=n_bootstrap, seed=1)
        acrt = res.dose_response_acrt
        for values in (acrt.effects, acrt.se, acrt.conf_int_lower, acrt.conf_int_upper):
            assert np.isnan(values).all()
        for value in (res.overall_acrt, res.overall_acrt_se, res.overall_acrt_p_value):
            assert np.isnan(value)
        att = res.dose_response_att
        assert np.isfinite(att.effects).all() and (att.se > 0).all()
        assert att.effects[1] == pytest.approx(10.0, abs=0.5)
        assert np.isfinite(res.att) and res.se > 0
        cell = res.group_time_effects[(2, 2)]
        assert np.isnan(cell["acrt_d"]).all() and np.isnan(cell["acrt_glob"])
        assert sum("fits a step curve" in m for m in messages) == 1
        assert not any("derivative construction failed" in m for m in messages)

    def test_without_a_knot_the_slope_of_a_constant_is_zero(self):
        res, messages = self._fit(num_knots=0)
        assert res.overall_acrt == 0.0
        assert (res.dose_response_acrt.effects == 0.0).all()
        assert not any("step curve" in m for m in messages)


class TestExactFitBootstrapPeerDraws:
    @staticmethod
    def _panel(errors, *, dose=None):
        if dose is None:
            dose = np.r_[np.ones(500), 2.0, np.zeros(200)]
        n = len(dose)
        return pd.DataFrame(
            {
                "unit": np.tile(np.arange(n), 2),
                "period": np.repeat([1, 2], n),
                "first_treat": np.tile(np.where(dose > 0, 2, 0), 2),
                "dose": np.tile(dose, 2),
                "outcome": np.r_[np.zeros(n), 2 * dose + errors],
            }
        )

    @pytest.mark.parametrize("n_rare", [1, 26])
    def test_sparse_peers_keep_positive_width(self, n_rare):
        dose = np.r_[1.0, 2.0, np.zeros(1000)]
        errors = np.zeros(len(dose))
        errors[-n_rare:] = 1.0
        data = self._panel(errors, dose=dose)
        for seed in range(1, 21):
            acrt = _ef_fit(
                data, treatment_type="discrete", dvals=[2.0], n_bootstrap=499, seed=seed
            ).dose_response_acrt
            assert np.isfinite(acrt.se[0]) and acrt.se[0] > 0, seed
            assert acrt.conf_int_lower[0] < acrt.conf_int_upper[0], seed

    def test_frequency_weights_match_expanded_mapping(self):
        from scipy.special import ndtri

        from diff_diff.continuous_did import _resample_exact_errors, _standardize_error_pool

        residuals = np.array([-1.0, 0.0, 1.0])
        frequencies = np.array([80, 840, 80])
        weighted = _standardize_error_pool(residuals, frequencies)
        expanded = _standardize_error_pool(np.repeat(residuals, frequencies), None)
        draws = ndtri((np.arange(499) + 0.5) / 499)
        noise = np.random.default_rng(3).standard_normal(len(draws))
        mapped = _resample_exact_errors(draws, weighted, noise)
        np.testing.assert_allclose(mapped, _resample_exact_errors(draws, expanded, noise))

    @pytest.mark.parametrize("n_peers", [200, 500])  # 200: both kinds of draws
    def test_three_point_coverage(self, monkeypatch, n_peers):
        import diff_diff.continuous_did as module

        peer_hits, normal_hits = [], []
        for i in range(160):
            rng = np.random.default_rng(1072 + i)
            dose = np.repeat([1.0, 2.0, 0.0], [n_peers, 1, 200])
            errors = rng.choice([-1.0, 0.0, 1.0], len(dose), p=[0.1, 0.8, 0.1])
            data = self._panel(errors, dose=dose)
            kw = dict(treatment_type="discrete", dvals=[2.0], n_bootstrap=499, seed=3091 + i)
            peer = _ef_fit(data, **kw).dose_response_att
            with monkeypatch.context() as m:
                # On the pristine implementation the existing normal draws are already used.
                m.setattr(
                    module,
                    "_resample_exact_errors",
                    lambda draws, pool, mean_noise: draws,
                    raising=False,
                )
                normal = _ef_fit(data, **kw).dose_response_att
            for curve, hits in ((peer, peer_hits), (normal, normal_hits)):
                hits.append(curve.conf_int_lower[0] <= 4 <= curve.conf_int_upper[0])
        # Three binomial SEs under the old ~0.80 coverage are about 0.095.
        # Pair the trials so the gain measures intervals on the same panels.
        assert np.mean(peer_hits) > 0.90
        assert np.mean(np.subtract(peer_hits, normal_hits, dtype=int)) >= 0.10

    def test_pvalue_does_not_depend_on_the_units_of_the_outcome(self):
        errors = np.r_[-2.7, np.full(190, -1.0), np.full(10, 19.0)]
        data = self._panel(errors, dose=np.r_[1.0, np.zeros(200)])  # the estimate is -0.7
        got = []
        for scale in (1.0, 1e10):
            fit = _ef_fit(
                data.assign(outcome=data["outcome"] * scale),
                treatment_type="discrete",
                dvals=[1.0],
                n_bootstrap=1999,
                seed=4,
            )
            es = fit.aggregate("event_study").to_dataframe().set_index("event_time").loc[0]
            got.append([fit.p_value, fit.dose_response_att.p_value[0], es["p_value"]])
        assert min(got[0]) > 0.9
        np.testing.assert_allclose(got[0], got[1], rtol=1e-12)

    @pytest.mark.parametrize("lone", [False, True])
    def test_few_peers_give_the_outer_limits(self, monkeypatch, lone):
        """Below 500 peers: the limits of both kinds of draws, the SE of the normal ones."""
        import diff_diff.continuous_did as module

        rng = np.random.default_rng(5)
        n_peers = 200
        dose = np.r_[2.0, np.zeros(n_peers)] if lone else np.repeat([1.0, 2, 0], [n_peers, 1, 900])
        errors = (rng.uniform(size=len(dose)) < 0.1) - 0.1
        target = 0 if lone else n_peers
        errors[target] = -3.55  # near zero, so that the p-values differ
        data = self._panel(errors, dose=dose)
        kw = dict(treatment_type="discrete", dvals=[2.0], n_bootstrap=999, seed=4)

        def rows():
            fit = _ef_fit(data, **kw)
            att = fit.dose_response_att
            got = [(att.conf_int_lower[0], att.conf_int_upper[0], att.se[0], att.p_value[0])]
            if lone:
                es = fit.aggregate("event_study").to_dataframe().set_index("event_time").loc[0]
                got += [
                    (*fit.conf_int, fit.se, fit.p_value),
                    (es["conf_int_lower"], es["conf_int_upper"], es["se"], es["p_value"]),
                ]
            return np.array(got)

        got = rows()
        with monkeypatch.context() as m:
            m.setattr(module, "_MANY_PEERS", 20)
            peer = rows()
        with monkeypatch.context() as m:
            m.setattr(module, "_resample_exact_errors", lambda draws, pool, mean_noise: draws)
            normal = rows()
        assert (peer[:, 0] != normal[:, 0]).all() and (peer[:, 1] != normal[:, 1]).all()
        np.testing.assert_array_equal(got[:, 0], np.minimum(peer[:, 0], normal[:, 0]))
        np.testing.assert_array_equal(got[:, 1], np.maximum(peer[:, 1], normal[:, 1]))
        np.testing.assert_array_equal(got[:, 2], normal[:, 2])
        np.testing.assert_array_equal(got[:, 3], np.maximum(peer[:, 3], normal[:, 3]))

    def test_bernoulli_coverage(self):
        rng = np.random.default_rng(1072)
        dose = np.repeat([1.0, 2.0, 0.0], [500, 1, 1000])
        hits = 0
        for i in range(200):
            data = self._panel(rng.binomial(1, 0.2, size=len(dose)), dose=dose)
            att = _ef_fit(
                data, treatment_type="discrete", dvals=[2.0], n_bootstrap=499, seed=2000 + i
            ).dose_response_att
            hits += att.conf_int_lower[0] <= 4 <= att.conf_int_upper[0]
        # At 95% coverage, a 5-point margin is over three binomial standard errors.
        assert hits > 180

    def test_skew_reflected_se_calibrated_and_other_targets_identical(self, monkeypatch):
        import diff_diff.continuous_did as module

        # A deterministic exponential quantile grid and quiet controls expose the
        # sign of the exact-unit perturbation without comparator-score skew.
        peers = -np.log1p(-(np.arange(500) + 0.5) / 500) - 1
        error = np.r_[peers, 0.0, 0.1 * np.tile([-1.0, 1.0], 100)]
        data = self._panel(error)
        kw = dict(treatment_type="discrete", dvals=[1.0, 2.0], seed=4)
        fit = _ef_fit(data, n_bootstrap=4999, **kw)
        resample = module._resample_exact_errors

        def antithetic(draws, pool, mean_noise):
            # Pair the quantiles to eliminate Monte Carlo noise in the mirror check.
            return resample(-draws, pool, -mean_noise)

        with monkeypatch.context() as m:
            m.setattr(module, "_resample_exact_errors", antithetic)
            mirror = _ef_fit(self._panel(-error), n_bootstrap=4999, **kw)
        analytical = _ef_fit(data, **kw)
        att = fit.dose_response_att
        reflected = mirror.dose_response_att
        lower_arm = att.effects[1] - att.conf_int_lower[1]
        upper_arm = att.conf_int_upper[1] - att.effects[1]
        assert lower_arm > 2 * upper_arm
        np.testing.assert_allclose(
            [lower_arm, upper_arm],
            [
                reflected.conf_int_upper[1] - reflected.effects[1],
                reflected.effects[1] - reflected.conf_int_lower[1],
            ],
            atol=1e-12,
        )
        assert att.se[1] == pytest.approx(analytical.dose_response_att.se[1], rel=0.04)

        monkeypatch.setattr(module, "_resample_exact_errors", lambda draws, pool, mean_noise: draws)
        normal = _ef_fit(data, n_bootstrap=4999, **kw)
        pd.testing.assert_frame_equal(
            att.to_dataframe().iloc[:1],
            normal.dose_response_att.to_dataframe().iloc[:1],
            check_exact=True,
        )
        assert (fit.conf_int, fit.se, fit.p_value) == (normal.conf_int, normal.se, normal.p_value)
        pd.testing.assert_frame_equal(
            fit.aggregate("event_study").to_dataframe(),
            normal.aggregate("event_study").to_dataframe(),
            check_exact=True,
        )

    @pytest.mark.parametrize("effect", [-0.03, -0.23, -5.0])
    def test_skewed_peer_pvalue_matches_percentile_interval(self, effect):
        dose = np.repeat([1.0, 2.0, 0.0], [1000, 1, 200])
        if effect == -0.03:
            # A rare large positive error puts nearly all reflected draws above zero.
            peers = np.repeat([30, -300 / 990], [10, 990])
        else:
            peers = np.repeat([10, -4, -80 / 950], [20, 30, 950])
        errors = np.r_[peers, effect - 4, np.zeros(200)]
        alpha = 0.05
        n_bootstrap = 4999
        att = _ef_fit(
            self._panel(errors, dose=dose),
            treatment_type="discrete",
            dvals=[2.0],
            n_bootstrap=n_bootstrap,
            seed=4,
            alpha=alpha,
        ).dose_response_att
        lo, hi = att.conf_int_lower[0], att.conf_int_upper[0]
        p = att.p_value[0]
        if effect == -0.03:
            assert att.effects[0] < 0 < lo
            assert p < alpha
        # One draw in a tail changes the two-sided p-value by 2 / B.
        excludes_zero = lo > 0 or hi < 0
        assert excludes_zero == (effect != -0.23)
        if excludes_zero:
            assert p <= alpha + 2 / n_bootstrap
        else:
            assert p >= alpha - 2 / n_bootstrap

    @pytest.mark.parametrize("kind", [None, "aweight", "fweight"])
    def test_saturated_pool_factors_and_unit_variance(self, kind):
        from diff_diff.continuous_did import _error_pool, _standardize_error_pool

        # Two peer levels of different sizes, plus the exact unit at a third level.
        counts = np.array([3, 4, 1])
        level = np.repeat(np.arange(len(counts)), counts)
        rows = level != 2
        w = np.array([1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 3.0, 1.0]) if kind else np.ones(len(level))
        mass = np.bincount(level, weights=w)[level]
        basis = np.eye(len(counts))[level] * np.sqrt(w / mass)[:, None]
        y = np.array([2.0, -1.0, 3.0, -2.0, 6.0, 0.0, 2.0, 100.0])
        resid = y - np.bincount(level, weights=w * y)[level] / mass
        _, den, _, factors = _error_pool(basis, resid, w, w, rows, kind)
        expected = (w - w / mass) if kind == "fweight" else (1 - w / mass)
        np.testing.assert_allclose(factors, expected[rows])
        assert den == pytest.approx(expected[rows].sum())

        residuals = resid[rows] * np.sqrt(w[rows] / factors)
        frequencies = w[rows] if kind == "fweight" else None
        values, mass, mean_variance = _standardize_error_pool(residuals, frequencies)
        expanded = np.repeat(residuals, frequencies.astype(int)) if kind == "fweight" else residuals
        np.testing.assert_allclose(values, np.sort(-(residuals - expanded.mean()) / expanded.std()))
        assert np.dot(values, mass) == pytest.approx(0, abs=1e-14)
        assert np.dot(values**2, mass) == pytest.approx(1)
        assert mean_variance == pytest.approx(1 / len(expanded))

    @pytest.mark.parametrize("quiet", [False, True])  # nothing varies in the first period
    def test_average_over_periods_keeps_the_normal_draws(self, monkeypatch, quiet):
        """Its variance is a bound, which a skewed draw would turn into a shifted interval."""
        import diff_diff.continuous_did as module

        n = 1501
        dose = np.r_[np.ones(500), 2.0, np.zeros(1000)]
        rng = np.random.default_rng(0)
        rare = (rng.uniform(size=n) < 0.02) - 0.02 + rng.uniform(-0.001, 0.001, n)
        errors = np.r_[[np.zeros(n)], [0 * rare if quiet else rare], [-rare / 2]]
        effect = np.array([[0], [0 if quiet else 1], [1]])
        data = pd.DataFrame(
            {
                "unit": np.tile(np.arange(n), 3),
                "period": np.repeat([1, 2, 3], n),
                "first_treat": np.tile(np.where(dose > 0, 2, 0), 3),
                "dose": np.tile(dose, 3),
                "outcome": (errors + 2 * dose * effect).ravel(),
            }
        )
        kw = dict(treatment_type="discrete", dvals=[2.0], n_bootstrap=499, seed=4)
        fit = _ef_fit(data, **kw)
        monkeypatch.setattr(module, "_resample_exact_errors", lambda draws, pool, mean_noise: draws)
        normal = _ef_fit(data, **kw)
        for curve in ("dose_response_att", "dose_response_acrt"):
            pd.testing.assert_frame_equal(
                getattr(fit, curve).to_dataframe(),
                getattr(normal, curve).to_dataframe(),
                check_exact=True,
            )
        att = fit.dose_response_att
        assert att.conf_int_lower[0] < (2 if quiet else 4) < att.conf_int_upper[0]

    @pytest.mark.parametrize("kind", [None, "pweight", "aweight", "fweight"])
    def test_own_error_share_is_that_of_the_residual_maker(self, kind):
        from diff_diff.continuous_did import _error_pool, _own_error_share

        w = np.array([10.0, 1.0, 1.0, 3.0, 2.0, 4.0]) if kind else np.ones(6)
        level = np.array([0, 0, 0, 1, 1, 1])
        obs = np.repeat(np.arange(6), w.astype(int)) if kind == "fweight" else np.arange(6)
        fit = np.ones(len(obs)) if kind == "fweight" else w
        X = np.eye(2)[level[obs]]
        maker = np.eye(len(obs)) - X @ np.linalg.solve(X.T @ (fit[:, None] * X), X.T * fit)
        variance = 1 / w if kind == "aweight" else np.ones(len(obs))
        parts = maker**2 * variance
        expected = np.diag(parts) / parts.sum(axis=1)
        basis = np.linalg.qr(np.sqrt(w)[:, None] * np.eye(2)[level])[0]
        rows = np.ones(6, bool)
        factors = _error_pool(basis, np.ones(6), w, w, rows, kind)[3]
        got = _own_error_share(basis, factors, w, w, rows, kind)
        np.testing.assert_allclose(got[obs], expected)
        if kind == "pweight":  # the light units: 55%, although their residual varies more
            np.testing.assert_allclose(got[1:3], 121 / 222)

    def test_rare_errors_in_many_periods(self):
        """A percentile interval of one period's rare errors has no width; the average has."""
        hits, n, periods = 0, 1203, 11
        dose = np.r_[np.ones(600), 2.0, np.zeros(602)]
        for i in range(40):
            rng = np.random.default_rng(i)
            errors = rng.choice([-1.0, 0.0, 1.0], (periods, n), p=[0.02, 0.96, 0.02])
            data = pd.DataFrame(
                {
                    "unit": np.tile(np.arange(n), periods),
                    "period": np.repeat(np.arange(1, periods + 1), n),
                    "first_treat": np.tile(np.where(dose > 0, 2, 0), periods),
                    "dose": np.tile(dose, periods),
                    "outcome": (errors + 2 * dose * (np.arange(periods) > 0)[:, None]).ravel(),
                }
            )
            att = _ef_fit(
                data, treatment_type="discrete", dvals=[2.0], n_bootstrap=199, seed=i
            ).dose_response_att
            hits += att.conf_int_lower[0] <= 4 <= att.conf_int_upper[0]
        assert hits >= 34

    def test_rounding_residue_is_not_a_shape(self):
        """The only units with an error share a dose in pairs; the others show rounding."""
        dose = np.r_[np.repeat([1.0, 2.0, 3.0], [330, 310, 2]), 4.0, np.zeros(60)]
        change = np.r_[np.full(330, 1.0), np.full(310, 2.0), 2.0, 4.0, 0.29, np.zeros(60)]
        kw = dict(treatment_type="discrete", dvals=[4.0], n_bootstrap=199, seed=4)
        got = []
        for scale in (1.0, 10.0):
            data = self._panel(scale * change - 2 * dose, dose=dose)
            att = _ef_fit(data, **kw).dose_response_att
            got.append(np.array([att.se[0], att.conf_int_lower[0], att.conf_int_upper[0]]) / scale)
        assert got[0][0] > 0
        np.testing.assert_allclose(got[0], got[1], rtol=1e-9)

    @pytest.mark.parametrize("extra", [0, 19, 20])
    def test_peers_in_pairs_do_not_show_the_error_shape(self, monkeypatch, extra):
        """Two units alone at a dose have opposite residuals, whatever their errors are."""
        import diff_diff.continuous_did as module

        dose = np.r_[np.repeat(np.arange(1.0, 41.0), 2), np.full(extra, 41.0), 42.0, np.zeros(200)]
        errors = np.random.default_rng(3).exponential(size=len(dose)) - 1
        original, seen = module._resample_exact_errors, []

        def spy(draws, pool, mean_noise):
            seen.append(pool)
            return original(draws, pool, mean_noise)

        monkeypatch.setattr(module, "_resample_exact_errors", spy)
        kw = dict(treatment_type="discrete", dvals=[42.0], n_bootstrap=199, seed=4)
        fit = _ef_fit(self._panel(errors, dose=dose), **kw).dose_response_att
        assert np.isfinite(fit.se[0]) and fit.se[0] > 0
        if extra == 20:  # only the units that share a dose with many others are drawn from
            peers = errors[80:100] - errors[80:100].mean()
            np.testing.assert_allclose(seen[0][0], np.sort(-peers / peers.std()))
        else:
            assert not seen

    @pytest.mark.parametrize("bad", [np.zeros(2), np.ones(2), [0.0, np.nan], [0.0, np.inf]])
    def test_unusable_pool_keeps_normal_draw(self, bad):
        from diff_diff.continuous_did import _resample_exact_errors, _standardize_error_pool

        unusable = _standardize_error_pool(np.asarray(bad), None)
        assert unusable is None
        draws = np.arange(10.0)
        assert _resample_exact_errors(draws, unusable, np.ones_like(draws)) is draws

    def test_frequency_weight_pool_matches_expanded_fit(self, monkeypatch):
        from scipy.special import ndtri

        import diff_diff.continuous_did as module
        from diff_diff import SurveyDesign

        freq = np.array([25, 450, 25, 1, *np.ones(200, dtype=int)])
        dose = np.r_[1.0, 1.0, 1.0, 2.0, np.zeros(200)]
        errors = np.r_[-1.0, 0.0, 1.0, 0.0, 0.1 * np.tile([-1.0, 1.0], 100)]
        n = len(dose)
        compact = pd.DataFrame(
            {
                "unit": np.tile(np.arange(n), 2),
                "period": np.repeat([1, 2], n),
                "first_treat": np.tile(np.where(dose > 0, 2, 0), 2),
                "dose": np.tile(dose, 2),
                "outcome": np.r_[np.zeros(n), 2 * dose + errors],
                "freq": np.tile(freq, 2),
            }
        )
        expanded = compact.iloc[np.repeat(np.arange(2 * n), np.tile(freq, 2))].assign(
            unit=np.tile(np.arange(freq.sum()), 2)
        )
        z = ndtri(np.sort(np.r_[(np.arange(100) + 0.5) / 100, 0.025, 0.975]))
        original = module._resample_exact_errors
        seen = []

        def spy(draws, pool, mean_noise):
            seen.append(original(z, pool, np.ones_like(z)))
            return original(draws, pool, mean_noise)

        monkeypatch.setattr(module, "_resample_exact_errors", spy)
        kw = dict(treatment_type="discrete", dvals=[2.0], n_bootstrap=99, seed=4)
        _ef_fit(
            compact,
            survey_design=SurveyDesign(weights="freq", weight_type="fweight"),
            **kw,
        )
        assert len(seen) == 1
        _ef_fit(expanded, **kw)
        assert len(seen) == 2
        # Expansion changes the multiplier RNG dimensions. Compare the CDF maps
        # on the same normals instead of the resulting percentile intervals.
        np.testing.assert_allclose(seen[0], seen[1], atol=1e-14)
        np.testing.assert_allclose(
            seen[0][[0, -1]], (np.sqrt([10, 10]) * [-1, 1] + np.sqrt(0.002)) / np.sqrt(1.002)
        )

    @pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated", "lowest_dose"])
    def test_rule2_pool_on_lone_cohort_event_study(self, monkeypatch, control_group):
        import diff_diff.continuous_did as module
        from diff_diff import SurveyDesign

        controls = -np.log1p(-(np.arange(800) + 0.5) / 800) - 1
        data = self._panel(np.r_[0.0, controls], dose=np.r_[1.0, np.zeros(800)])
        later = (data["unit"] != 0) & (data["unit"] % 4 == 0)
        if control_group == "lowest_dose":
            data["first_treat"] = 2
            data["dose"] += 1
        else:
            data.loc[later, ["first_treat", "dose"]] = [3, 1.0]
        # Weights alone keep Note #14; other designs withhold a single unit (Note #21).
        data["weight"] = 1.0
        sd = SurveyDesign(weights="weight")
        original = module._resample_exact_errors
        seen = []

        def spy(draws, pool, mean_noise):
            seen.append(pool[0])
            return original(draws, pool, mean_noise)

        monkeypatch.setattr(module, "_resample_exact_errors", spy)
        fit = _ef_fit(
            data,
            treatment_type="discrete",
            dvals=[2.0 if control_group == "lowest_dose" else 1.0],
            control_group=control_group,
            survey_design=sd,
            n_bootstrap=1999,
            seed=4,
        )
        peers = (
            controls[np.arange(1, 801) % 4 != 0] if control_group == "never_treated" else controls
        )
        assert len(seen) == 2  # overall ATT and event time zero
        for values in seen:
            np.testing.assert_allclose(values, np.sort(-(peers - peers.mean()) / peers.std()))
        es = fit.aggregate("event_study").to_dataframe().loc[lambda x: x.event_time == 0].iloc[0]
        assert es["att"] - es["conf_int_lower"] > 1.5 * (es["conf_int_upper"] - es["att"])
        assert fit.conf_int[0] == pytest.approx(es["conf_int_lower"])
        assert fit.conf_int[1] == pytest.approx(es["conf_int_upper"])

    def test_lone_unit_pre_period_pool_stays_in_its_event_bin(self, monkeypatch):
        import diff_diff.continuous_did as module

        n = 501
        skew = -np.log1p(-(np.arange(500) + 0.5) / 500)
        pre = np.r_[0.0, skew]
        post = np.r_[2.0, -skew]
        later = np.r_[2.0, 10 * skew]
        data = pd.DataFrame(
            {
                "unit": np.tile(np.arange(n), 5),
                "period": np.repeat(np.arange(1, 6), n),
                "first_treat": np.tile(np.r_[4, np.zeros(n - 1, dtype=int)], 5),
                "dose": np.tile(np.r_[1.0, np.zeros(n - 1)], 5),
                "outcome": np.r_[np.zeros(n), pre, np.zeros(n), post, later],
            }
        )
        seen = []
        original = module._resample_exact_errors

        def spy(draws, pool, mean_noise):
            assert pool is not None
            seen.append((draws.ravel().copy(), mean_noise.ravel().copy(), pool[0]))
            return original(draws, pool, mean_noise)

        monkeypatch.setattr(module, "_resample_exact_errors", spy)
        kw = dict(treatment_type="discrete", dvals=[1.0], n_bootstrap=499, seed=4)
        varying = _ef_fit(data, base_period="varying", **kw)
        # The overall ATT combines both post periods and keeps the normal draws.
        # Each bin uses its own pool on the same z.
        assert len(seen) == 4
        for draws, mean_noise, _ in seen:
            np.testing.assert_array_equal(draws, seen[0][0])
            np.testing.assert_array_equal(mean_noise, seen[0][1])
        reflected = np.sort(-(skew - skew.mean()) / skew.std())
        mirrored = -reflected[::-1]
        for (_, _, values), expected in zip(seen, (reflected, mirrored, mirrored, reflected)):
            np.testing.assert_allclose(values, expected, atol=1e-13)

        universal = _ef_fit(data, base_period="universal", **kw)
        changed = data.copy()
        changed.loc[changed.period == 1, "outcome"] = 2 * pre
        changed_pre = _ef_fit(changed, base_period="varying", **kw)
        for fit in (universal, changed_pre):
            assert fit.att == varying.att
            assert fit.se == varying.se
            assert fit.conf_int == varying.conf_int

    def test_pre_period_event_study_pool_and_legacy_aggregation(self, monkeypatch):
        import pickle

        import diff_diff.continuous_did as module

        # Cohort 5 only enters the event study. Its non-reference pre-period
        # comparison has 550 never-treated controls.
        data = _ef_panel({2: [1.0] * 30, 5: [1.0]}, periods=(1, 2, 3), n_never=550)
        kw = dict(treatment_type="discrete", dvals=[1.0], seed=4)
        fit = _ef_fit(data, n_bootstrap=499, **kw)
        monkeypatch.setattr(module, "_resample_exact_errors", lambda draws, pool, mean_noise: draws)
        normal = _ef_fit(data, n_bootstrap=499, **kw)
        peer_es, normal_es = (
            r.aggregate("event_study").to_dataframe().set_index("event_time") for r in (fit, normal)
        )
        assert peer_es.loc[-2, "conf_int_lower"] != normal_es.loc[-2, "conf_int_lower"]
        assert fit.conf_int == normal.conf_int

        analytical = _ef_fit(data, **kw)
        legacy = pickle.loads(pickle.dumps(analytical))
        for payload in legacy._aggregation_kit.bookkeeping["gt_es_payload"].values():
            assert "missing_error_pool" not in payload
        pd.testing.assert_frame_equal(
            analytical.aggregate("event_study").to_dataframe(),
            legacy.aggregate("event_study").to_dataframe(),
            check_exact=True,
        )

    def test_covariate_pool_uses_treated_regression(self, monkeypatch):
        import diff_diff.continuous_did as module

        data = _ef_panel({2: [1.0] * 550 + [2.0] * 2}, n_never=40, x=True)
        peers = data.loc[data.dose == 1.0]
        y = peers.pivot(index="unit", columns="period", values="outcome").diff(axis=1)[2]
        x = peers.loc[peers.period == 2, "x"]
        q, _ = np.linalg.qr(np.column_stack([np.ones(len(x)), x]))
        leverage = (q**2).sum(axis=1)
        expected = (y.to_numpy() - q @ (q.T @ y)) / np.sqrt(1 - leverage)
        expected = expected[leverage <= 0.2]
        original = module._resample_exact_errors
        seen = []

        def spy(draws, pool, mean_noise):
            seen.append(pool[0])
            return original(draws, pool, mean_noise)

        monkeypatch.setattr(module, "_resample_exact_errors", spy)
        _ef_fit(
            data,
            treatment_type="discrete",
            dvals=[2.0],
            n_bootstrap=199,
            covariates=["x"],
        )
        np.testing.assert_allclose(seen[0], np.sort(-(expected - expected.mean()) / expected.std()))
