"""
Methodology verification tests for Honest DiD (Rambachan & Roth, 2023).

These tests verify the corrected implementation against the paper's
equations, known analytical cases, and expected mathematical properties.
"""

import json
import os
import warnings

import numpy as np
import pytest
from scipy import optimize, special, stats

from diff_diff.honest_did import (
    HonestDiD,
    _compute_optimal_flci,
    _compute_pre_first_differences,
    _construct_A_sd,
    _construct_constraints_sd,
    _cv_alpha,
    _rm_confidence_set,
    _sdrm_confidence_set,
    _solve_bounds_lp,
    _solve_rm_bounds_union,
    _solve_sdrm_bounds,
)

# =============================================================================
# TestDeltaSDConstraintMatrix
# =============================================================================


class TestDeltaSDConstraintMatrix:
    """Verify DeltaSD constraint matrix accounts for delta_0 = 0 boundary."""

    def test_row_count(self):
        """T+Tbar-1 rows, not T+Tbar-2 (accounts for delta_0 = 0)."""
        for T, Tbar in [(2, 2), (3, 3), (4, 2), (1, 1), (3, 1), (1, 3)]:
            A = _construct_A_sd(T, Tbar)
            expected_rows = T + Tbar - 1
            assert A.shape == (
                expected_rows,
                T + Tbar,
            ), f"T={T}, Tbar={Tbar}: expected {expected_rows} rows, got {A.shape[0]}"

    def test_2pre_2post_hand_computed(self):
        """Hand-computed matrix for 2 pre + 2 post periods."""
        # delta = [d_{-2}, d_{-1}, d_1, d_2]
        A = _construct_A_sd(2, 2)
        expected = np.array(
            [
                [1, -2, 0, 0],  # t=-1: d_{-2} - 2*d_{-1} + 0
                [0, 1, 1, 0],  # t= 0: d_{-1} + d_1 (bridge)
                [0, 0, -2, 1],  # t= 1: 0 - 2*d_1 + d_2
            ]
        )
        np.testing.assert_array_equal(A, expected)

    def test_bridge_constraint_present(self):
        """The bridge constraint delta_{-1} + delta_1 is always present."""
        for T, Tbar in [(1, 1), (2, 2), (4, 3)]:
            A = _construct_A_sd(T, Tbar)
            # Find the bridge row: non-zero only at positions T-1 and T
            bridge_found = False
            for row in A:
                if row[T - 1] != 0 and row[T] != 0:
                    # This should be [0, ..., 1, 1, ..., 0]
                    assert row[T - 1] == 1, "Bridge row should have 1 at delta_{-1}"
                    assert row[T] == 1, "Bridge row should have 1 at delta_1"
                    bridge_found = True
            assert bridge_found, f"Bridge constraint not found for T={T}, Tbar={Tbar}"

    def test_constraints_span_all_periods(self):
        """Constraints involve both pre and post periods (not pre-only)."""
        A = _construct_A_sd(3, 3)
        # Some rows should have non-zero entries in post-period columns
        post_cols = A[:, 3:]  # columns for delta_1, delta_2, delta_3
        assert np.any(post_cols != 0), "No constraints involve post-period deltas"


# =============================================================================
# TestIdentifiedSetLP
# =============================================================================


class TestIdentifiedSetLP:
    """Verify identified set LP pins delta_pre = beta_pre."""

    def test_m0_linear_extrapolation(self):
        """M=0 with linear pre-trends gives finite point-identified bounds."""
        # Pre-trends: linear decline with slope -0.1
        beta_pre = np.array([0.3, 0.2, 0.1])
        beta_post = np.array([2.0])
        l_vec = np.array([1.0])

        A, b = _construct_constraints_sd(3, 1, M=0.0)
        lb, ub = _solve_bounds_lp(beta_pre, beta_post, l_vec, A, b, 3)

        # Linear extrapolation: slope = -0.1, so delta_1 = 0 - 0.1 = -0.1
        # theta = beta_post - delta_post = 2.0 - (-0.1) = 2.1
        assert np.isfinite(lb), "M=0 should give finite lower bound"
        assert np.isfinite(ub), "M=0 should give finite upper bound"
        np.testing.assert_allclose(lb, 2.1, atol=1e-6)
        np.testing.assert_allclose(ub, 2.1, atol=1e-6)

    def test_bounds_widen_with_m(self):
        """Identified set widens monotonically with M."""
        beta_pre = np.array([0.3, 0.2, 0.1])
        beta_post = np.array([2.0])
        l_vec = np.array([1.0])

        prev_width = 0
        for M in [0.0, 0.1, 0.5, 1.0]:
            A, b = _construct_constraints_sd(3, 1, M=M)
            lb, ub = _solve_bounds_lp(beta_pre, beta_post, l_vec, A, b, 3)
            width = ub - lb
            assert (
                width >= prev_width - 1e-10
            ), f"Width should increase: M={M}, width={width}, prev={prev_width}"
            prev_width = width

    @pytest.mark.parametrize("scale", [1e-9, 1e-6, 1.0, 1e6, 1e19])
    def test_bounds_scale_with_the_outcome(self, scale):
        """Curvature 0.3 in the pre-period: empty below M = 0.3, else the same set in any units."""
        beta_pre, beta_post, l_vec = np.array([0.5, 0.1]), np.array([2.0, 2.5]), np.full(2, 0.5)
        for M in (0.0, 0.29, 0.31, 20.0):
            at_one, scaled = (
                _solve_bounds_lp(
                    beta_pre * s,
                    beta_post * s,
                    l_vec,
                    *_construct_constraints_sd(2, 2, M=M * s),
                    2,
                )
                for s in (1.0, scale)
            )
            assert np.isnan(at_one).all() == (M < 0.3)
            np.testing.assert_allclose(np.array(scaled) / scale, at_one, rtol=1e-9)

    @pytest.mark.parametrize("scale", [1.0, 1.5])
    def test_small_curvature_on_a_steep_pre_trend(self, scale):
        """Curvature 3 on pre-period coefficients of 1e7: the set at M = 0 is empty."""
        beta_pre = scale * np.array([20_000_003.0, 10_000_000.0])
        constraints = _construct_constraints_sd(2, 1, M=0.0)
        bounds = _solve_bounds_lp(beta_pre, np.array([100.0]), np.ones(1), *constraints, 2)
        assert np.isnan(bounds).all()

    def test_three_period_analytical(self):
        """Paper Section 2.3: three-period example (T=1, Tbar=1)."""
        # delta = [d_{-1}, d_1], with delta_0 = 0
        # DeltaSD(M): |d_1 + d_{-1}| <= M (bridge constraint only)
        # With d_{-1} = beta_{-1} pinned:
        #   d_1 in [-(beta_{-1} + M), -(beta_{-1} - M)] = [-beta_{-1} - M, -beta_{-1} + M]
        # theta = beta_1 - d_1
        #   lb = beta_1 - (-beta_{-1} + M) = beta_1 + beta_{-1} - M
        #   ub = beta_1 - (-beta_{-1} - M) = beta_1 + beta_{-1} + M
        beta_pre = np.array([0.5])
        beta_post = np.array([3.0])

        for M in [0.0, 0.2, 1.0]:
            A, b = _construct_constraints_sd(1, 1, M=M)
            lb, ub = _solve_bounds_lp(beta_pre, beta_post, np.array([1.0]), A, b, 1)
            expected_lb = 3.0 + 0.5 - M
            expected_ub = 3.0 + 0.5 + M
            np.testing.assert_allclose(lb, expected_lb, atol=1e-6, err_msg=f"M={M}: lb mismatch")
            np.testing.assert_allclose(ub, expected_ub, atol=1e-6, err_msg=f"M={M}: ub mismatch")


# =============================================================================
# TestDeltaRMFirstDifferences
# =============================================================================


class TestDeltaRMFirstDifferences:
    """Verify DeltaRM constrains first differences, not levels."""

    def test_pre_first_differences_computation(self):
        """Pre-period first differences include delta_0=0 boundary."""
        beta_pre = np.array([0.3, 0.2, 0.1])
        diffs = _compute_pre_first_differences(beta_pre)

        # Interior: |0.2-0.3|=0.1, |0.1-0.2|=0.1
        # Boundary: |0 - 0.1| = 0.1
        np.testing.assert_allclose(diffs, [0.1, 0.1, 0.1], atol=1e-10)

    def test_pre_first_differences_boundary(self):
        """The boundary term |0 - beta_{-1}| is included."""
        beta_pre = np.array([0.0, 0.0, 0.5])
        diffs = _compute_pre_first_differences(beta_pre)

        # Interior: |0-0|=0, |0.5-0|=0.5
        # Boundary: |0 - 0.5| = 0.5
        np.testing.assert_allclose(diffs, [0.0, 0.5, 0.5], atol=1e-10)

    @pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6, 1e19])
    @pytest.mark.parametrize("l_vec", [[1.0], [0, 1.0, 0], [0.25] * 4, [1.0, -2.0, 0.5]])
    def test_rm_bounds_equal_the_linear_program(self, l_vec, scale):
        """The closed form against a direct maximum over bounded first differences."""
        from scipy.optimize import linprog

        l_vec = np.array(l_vec, dtype=float)
        num_post = len(l_vec)
        beta_pre = np.array([0.3, -0.4, 0.1])  # first differences 0.7, 0.5, 0.1
        beta_post = np.arange(1.0, num_post + 1)
        # delta_1 and delta_{t+1} - delta_t, as rows acting on delta_post
        steps = np.eye(num_post) - np.eye(num_post, k=-1)
        lp = linprog(
            -l_vec,
            A_ub=np.vstack([steps, -steps]),
            b_ub=np.full(2 * num_post, 1.5 * 0.7),
            bounds=(None, None),
        )
        theta = l_vec @ beta_post
        lb, ub = _solve_rm_bounds_union(beta_pre * scale, beta_post * scale, l_vec, 1.5)
        np.testing.assert_allclose(
            [lb / scale, ub / scale], [theta + lp.fun, theta - lp.fun], rtol=1e-9
        )

    def test_mbar0_gives_point_estimate(self):
        """Mbar=0: all post first diffs = 0, theta = l'beta_post."""
        beta_pre = np.array([0.3, 0.2, 0.1])
        beta_post = np.array([2.0, 2.5])
        l_vec = np.array([0.5, 0.5])

        lb, ub = _solve_rm_bounds_union(beta_pre, beta_post, l_vec, Mbar=0.0)

        theta = np.dot(l_vec, beta_post)
        np.testing.assert_allclose(lb, theta, atol=1e-6)
        np.testing.assert_allclose(ub, theta, atol=1e-6)

    def test_rm_bounds_widen_with_mbar(self):
        """Identified set widens monotonically with Mbar."""
        beta_pre = np.array([0.3, 0.2, 0.1])
        beta_post = np.array([2.0, 2.5])
        l_vec = np.array([0.5, 0.5])

        prev_width = 0
        for Mbar in [0.0, 0.5, 1.0, 2.0]:
            lb, ub = _solve_rm_bounds_union(beta_pre, beta_post, l_vec, Mbar)
            width = ub - lb
            assert width >= prev_width - 1e-10, f"Mbar={Mbar}: width decreased"
            prev_width = width


# =============================================================================
# TestOptimalFLCI
# =============================================================================


class TestOptimalFLCI:
    """Verify optimal FLCI properties."""

    def test_cv_alpha_at_zero(self):
        """cv_alpha(0, alpha) = z_{alpha/2} (standard normal quantile)."""
        from scipy.stats import norm

        np.testing.assert_allclose(_cv_alpha(0, 0.05), norm.ppf(0.975), atol=1e-4)
        np.testing.assert_allclose(_cv_alpha(0, 0.01), norm.ppf(0.995), atol=1e-4)

    def test_cv_alpha_monotonic(self):
        """cv_alpha(t) increases with |t| (more bias -> wider CI)."""
        cvs = [_cv_alpha(t, 0.05) for t in [0, 0.5, 1.0, 2.0, 5.0]]
        assert all(cvs[i] <= cvs[i + 1] + 1e-10 for i in range(len(cvs) - 1))

    @pytest.mark.parametrize("df", [1, 1.0134, 2, 3.5, 8, 31, 120, 2000])
    def test_cv_alpha_finite_df_has_exact_size(self, df):
        """P(|T| > cv) = alpha, by adaptive integration over the standard error.

        The library integrates over the numerator, so this is a separate calculation.
        """
        from scipy import integrate, stats

        def miss(c, t):
            def integrand(s):
                density = 2.0 * df * s * stats.chi2.pdf(df * s * s, df)
                return density * (stats.norm.sf(c * s - t) + stats.norm.cdf(-c * s - t))

            low = np.sqrt(stats.chi2.ppf(1e-13, df) / df)
            high = np.sqrt(stats.chi2.isf(1e-13, df) / df)
            # Split where the normal probability changes from 1 to 0.
            cuts = np.clip([(t - 9) / c, t / c, (t + 9) / c], low, high)
            edges = np.unique(np.r_[low, cuts, high])
            return sum(
                integrate.quad(integrand, a, b, epsabs=1e-11, epsrel=1e-10, limit=200)[0]
                for a, b in zip(edges[:-1], edges[1:])
            )

        for alpha in (0.01, 0.05, 0.1):
            cvs = []
            for t in (0.0, 1e-6, 0.3, 1.0, 2.0, 3.0, 5.0, 12.0, 60.0, 1000.0):
                cvs.append(_cv_alpha(t, alpha, df=df))
                assert miss(cvs[-1], t) == pytest.approx(alpha, abs=1e-8), (df, alpha, t)
                assert _cv_alpha(-t, alpha, df=df) == cvs[-1]
            assert np.all(np.diff(cvs[1:]) > 0)  # t = 0 and 1e-6 agree to rounding

    @pytest.mark.parametrize(
        "df, t, alpha, expected",
        [
            (7, 1e14, 0.05, 1.7971507316515e14),
            (7, 1.0, 1e-20, 2067.1348756513),
            (2000, 1e6, 1e-12, 1122646.8607287),
            (1.0134, 5.0, 0.05, 77.018291115316),
        ],
    )
    def test_cv_alpha_finite_df_extremes(self, df, t, alpha, expected):
        """Values solved in 40-digit arithmetic, by integration over the standard error."""
        assert _cv_alpha(t, alpha, df=df) == pytest.approx(expected, rel=1e-10)

    def test_cv_alpha_finite_df_limits(self):
        """Central t without bias, folded normal with many degrees of freedom."""
        from scipy import stats

        for df in (1, 2.5, 30):
            t_cv = stats.t.ppf(0.975, df)
            assert _cv_alpha(0.0, 0.05, df=df) == pytest.approx(t_cv, rel=1e-9)
            assert _cv_alpha(1e-9, 0.05, df=df) == pytest.approx(t_cv, rel=1e-8)
        assert _cv_alpha(0.0, 1e-20, df=31) == pytest.approx(stats.t.isf(5e-21, 31), rel=1e-12)
        for t in (0.5, 3.0, 50.0):
            assert _cv_alpha(t, 0.05, df=1e9) == pytest.approx(_cv_alpha(t, 0.05), rel=1e-7)

    def test_cv_alpha_not_computable_is_nan_with_warning(self):
        """With 0.001 df the critical value is beyond the floating-point range."""
        with pytest.warns(UserWarning, match="could not be computed"):
            assert np.isnan(_cv_alpha(1.0, 0.05, df=0.001))

        with pytest.warns(UserWarning, match="could not be computed") as caught:
            ci = _compute_optimal_flci(
                np.array([0.1, 0.05]),
                np.array([2.0]),
                np.eye(3),
                np.array([1.0]),
                2,
                1,
                0.5,
                df=0.001,
            )
        assert np.isnan(ci).all()
        assert len(caught) == 1

    def test_cv_alpha_undefined_df_is_nan_without_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for df in (0, -1.0, np.nan, np.inf):
                assert np.isnan(_cv_alpha(1.0, 0.05, df=df))

    def test_optimal_flci_is_finite_and_valid(self):
        """Optimal FLCI should produce finite CIs that cover identified set."""
        beta_pre = np.array([0.3, 0.2, 0.1])
        beta_post = np.array([2.0])
        sigma = np.eye(4) * 0.01
        l_vec = np.array([1.0])

        ci_lb_opt, ci_ub_opt = _compute_optimal_flci(
            beta_pre, beta_post, sigma, l_vec, 3, 1, M=0.5, alpha=0.05
        )

        # CI should be finite
        assert np.isfinite(ci_lb_opt) and np.isfinite(ci_ub_opt)
        # CI should cover the identified set
        A, b = _construct_constraints_sd(3, 1, 0.5)
        lb, ub = _solve_bounds_lp(beta_pre, beta_post, l_vec, A, b, 3)
        assert ci_lb_opt <= lb, "CI lower should be <= identified set lower"
        assert ci_ub_opt >= ub, "CI upper should be >= identified set upper"

    def test_m0_short_circuit(self):
        """M=0 takes the bias=0 fast path and never invokes the LP solver.

        ``_compute_worst_case_bias`` returns ``0.0`` immediately when ``M=0``
        (diff_diff/honest_did.py:1650), so ``scipy.optimize.linprog`` is
        never reached. Patching the LP solver and asserting ``call_count
        == 0`` is a direct correctness signal — CI-safe (no wall-clock
        dependency) and faster than the prior timing-based proxy.
        """
        from unittest.mock import patch

        beta_pre = np.array([0.3, 0.2, 0.1])
        beta_post = np.array([2.0])
        sigma = np.eye(4) * 0.01
        l_vec = np.array([1.0])

        with patch("diff_diff.honest_did.optimize.linprog") as mock_linprog:
            ci_lb, ci_ub = _compute_optimal_flci(beta_pre, beta_post, sigma, l_vec, 3, 1, M=0.0)

        assert mock_linprog.call_count == 0, (
            f"M=0 must skip the LP solver (fast path at "
            f"_compute_worst_case_bias:1650); got "
            f"{mock_linprog.call_count} linprog call(s)."
        )
        # End-to-end correctness: M=0 CI is still well-defined.
        assert np.isfinite(ci_lb) and np.isfinite(
            ci_ub
        ), f"M=0 CI must be finite; got [{ci_lb}, {ci_ub}]"
        assert ci_lb <= ci_ub, f"M=0 CI must be ordered; got [{ci_lb}, {ci_ub}]"

    def test_smoothness_flci_with_survey_df(self):
        """Survey df should widen the smoothness FLCI (folded t vs folded normal)."""
        beta_pre = np.array([0.1, 0.05])
        beta_post = np.array([2.0])
        sigma = np.eye(3) * 0.01

        # Without df: uses folded normal
        ci_lb_norm, ci_ub_norm = _compute_optimal_flci(
            beta_pre, beta_post, sigma, np.array([1.0]), 2, 1, M=0.5
        )
        # With df=2: uses folded non-central t (wider critical values)
        ci_lb_t, ci_ub_t = _compute_optimal_flci(
            beta_pre, beta_post, sigma, np.array([1.0]), 2, 1, M=0.5, df=2
        )
        width_norm = ci_ub_norm - ci_lb_norm
        width_t = ci_ub_t - ci_lb_t
        assert (
            width_t > width_norm
        ), f"Survey df=2 should widen CI: norm={width_norm:.4f}, t={width_t:.4f}"

    def test_m0_se_includes_pre_period_variance(self):
        """M=0 SE should account for pre-period variance, not just post."""
        # Use off-diagonal covariance to make pre-period SE matter
        sigma = np.array(
            [
                [0.04, 0.02, 0.01],  # pre-1 has high variance
                [0.02, 0.01, 0.005],
                [0.01, 0.005, 0.01],
            ]
        )
        beta_pre = np.array([0.2, 0.1])  # linear pre-trend
        beta_post = np.array([2.0])
        l_vec = np.array([1.0])

        ci_lb, ci_ub = _compute_optimal_flci(beta_pre, beta_post, sigma, l_vec, 2, 1, M=0.0)
        # CI should be finite and the width should reflect pre-period variance
        assert np.isfinite(ci_lb) and np.isfinite(ci_ub), "M=0 CI should be finite"
        width = ci_ub - ci_lb

        # Compare to post-only SE: sqrt(l'Sigma_post l) = sqrt(0.01) = 0.1
        post_only_width = 2 * 1.96 * np.sqrt(sigma[2, 2])
        assert (
            width > post_only_width
        ), f"M=0 width ({width:.4f}) should exceed post-only ({post_only_width:.4f})"

    def test_optimal_flci_width_increases_with_m_positive(self):
        """Regression for P0: smoothness CI width must increase with M for M > 0."""
        beta_pre = np.array([0.3, 0.2, 0.1])
        beta_post = np.array([2.0])
        sigma = np.eye(4) * 0.01

        # Test monotonicity for M > 0 only. The M=0 path uses a different
        # SE calculation (conservative, includes pre-period variance) which
        # can produce a wider CI than small M > 0 where the optimizer is active.
        widths = []
        for M in [0.1, 0.5, 1.0, 2.0]:
            ci_lb, ci_ub = _compute_optimal_flci(
                beta_pre, beta_post, sigma, np.array([1.0]), 3, 1, M=M
            )
            widths.append(ci_ub - ci_lb)

        for i in range(len(widths) - 1):
            assert widths[i + 1] >= widths[i] - 1e-4, (
                f"CI width must increase with M: M[{i}]={widths[i]:.4f}, "
                f"M[{i+1}]={widths[i+1]:.4f}"
            )

    def test_optimal_flci_bias_nonzero_for_nonzero_m(self):
        """Regression for P0: bias should be nonzero when M > 0."""
        from diff_diff.honest_did import _compute_worst_case_bias

        # T=3: 3 slopes (including boundary), sum(w)=1 for l=[1]
        w = np.array([0.2, 0.3, 0.5])
        l_vec = np.array([1.0])

        bias = _compute_worst_case_bias(w, l_vec, num_pre=3, num_post=1, M=0.5)
        assert bias > 0, f"Bias should be nonzero for M>0, got {bias}"

    def test_three_period_m0_flci_center(self):
        """T=1, Tbar=1, M=0: FLCI centered on beta_1 + beta_{-1}."""
        beta_pre = np.array([0.5])
        beta_post = np.array([3.0])
        sigma = np.eye(2) * 0.01

        ci_lb, ci_ub = _compute_optimal_flci(
            beta_pre, beta_post, sigma, np.array([1.0]), 1, 1, M=0.0
        )
        center = (ci_lb + ci_ub) / 2
        expected_center = 3.0 + 0.5  # beta_1 + beta_{-1}
        np.testing.assert_allclose(
            center,
            expected_center,
            atol=1e-4,
            err_msg="M=0 FLCI should be centered on beta_1 + beta_{-1}",
        )

    def test_multi_post_m0_finite(self):
        """Default l_vec with Tbar>1: M=0 gives finite CI."""
        beta_pre = np.array([0.3, 0.2, 0.1])
        beta_post = np.array([2.0, 2.5])
        sigma = np.eye(5) * 0.01
        l_vec = np.array([0.5, 0.5])  # average of 2 post periods

        ci_lb, ci_ub = _compute_optimal_flci(beta_pre, beta_post, sigma, l_vec, 3, 2, M=0.0)
        assert np.isfinite(ci_lb) and np.isfinite(
            ci_ub
        ), f"Multi-post M=0 should give finite CI, got [{ci_lb}, {ci_ub}]"

    def test_multi_post_m_positive_finite(self):
        """Default l_vec with Tbar>1: M>0 gives finite CI."""
        beta_pre = np.array([0.3, 0.2, 0.1])
        beta_post = np.array([2.0, 2.5])
        sigma = np.eye(5) * 0.01
        l_vec = np.array([0.5, 0.5])

        ci_lb, ci_ub = _compute_optimal_flci(beta_pre, beta_post, sigma, l_vec, 3, 2, M=0.5)
        assert np.isfinite(ci_lb) and np.isfinite(
            ci_ub
        ), f"Multi-post M=0.5 should give finite CI, got [{ci_lb}, {ci_ub}]"

    def test_infeasible_lp_returns_nan(self):
        """Regression for P1: infeasible LP should return NaN, not [-inf, inf]."""
        # Non-linear pre-trends that are inconsistent with M=0 smoothness
        beta_pre = np.array([1.0, 0.0, 1.0])  # quadratic, not linear
        beta_post = np.array([2.0])
        A, b = _construct_constraints_sd(3, 1, M=0.0)

        lb, ub = _solve_bounds_lp(beta_pre, beta_post, np.array([1.0]), A, b, 3)
        # M=0 with non-linear pre-trends: should be infeasible
        assert np.isnan(lb) and np.isnan(ub), f"Infeasible LP should return NaN, got [{lb}, {ub}]"

    def test_infeasible_smoothness_fit_returns_flci_with_empty_idset(self):
        """Fit-level: an empty ESTIMATED identified set still yields a finite FLCI.

        When the observed pre-trend's curvature exceeds M, the identified-set LP
        (which pins delta_pre = beta_pre) is infeasible, so ``lb``/``ub`` are NaN.
        The FLCI does not depend on that LP - it is an affine estimator whose
        worst-case bias is taken over delta in Delta^SD(M) treating beta as random,
        so it is well-defined given (sigma, M). R's ``HonestDiD::createSensitivityResults``
        returns the FLCI in exactly this case, and so do we (previously the fit
        NaN-propagated the whole result, silently yielding no inference).
        """
        from event_study_surface_builders import calendar_surface

        # Non-linear pre-trends: inconsistent with Delta^SD(M=0.0). Pre 1-3 are
        # estimated, the reference is the (absent) label 4 - inserted so no
        # estimated coefficient is demoted - and 5 is the post period.
        results = calendar_surface(
            {
                1: (1.0, 0.1, 10.0, 0.0, (0.8, 1.2)),
                2: (0.0, 0.1, 0.0, 1.0, (-0.2, 0.2)),
                3: (1.0, 0.1, 10.0, 0.0, (0.8, 1.2)),
                5: (2.0, 0.1, 20.0, 0.0, (1.8, 2.2)),
            },
            reference=4,
            post_periods=[5],
            vcov=np.eye(4) * 0.01,
        )

        honest = HonestDiD(method="smoothness", M=0.0)
        r = honest.fit(results)
        # Estimated identified set is empty -> NaN bounds ...
        assert np.isnan(r.lb) and np.isnan(
            r.ub
        ), f"Expected NaN id-set bounds, got [{r.lb}, {r.ub}]"
        # ... but the FLCI is finite and matches R createSensitivityResults(M=0):
        # [2.082644, 2.488866] (verified against HonestDiD 0.2.6).
        assert np.isfinite(r.ci_lb) and np.isfinite(
            r.ci_ub
        ), f"Expected finite FLCI, got [{r.ci_lb}, {r.ci_ub}]"
        assert abs(r.ci_lb - 2.082644) < 1e-3, f"ci_lb={r.ci_lb:.6f} vs R 2.082644"
        assert abs(r.ci_ub - 2.488866) < 1e-3, f"ci_ub={r.ci_ub:.6f} vs R 2.488866"
        # Finite CI excluding 0 -> significant, with a star.
        assert r.is_significant, "CI [2.08, 2.49] excludes 0 -> significant"
        assert r.significance_stars == "*"

    def test_smoothness_df_survey_zero_returns_nan(self):
        """Smoothness with df_survey=0 should return NaN CI."""
        from diff_diff.honest_did import _compute_optimal_flci

        beta_pre = np.array([0.1, 0.05])
        beta_post = np.array([2.0])
        sigma = np.eye(3) * 0.01

        # df=0 → NaN for all M
        ci_lb, ci_ub = _compute_optimal_flci(
            beta_pre, beta_post, sigma, np.array([1.0]), 2, 1, M=0.5, df=0
        )
        assert np.isnan(ci_lb) and np.isnan(ci_ub), "df=0 should give NaN CI"

    def test_smoothness_flci_finite_and_matches_r_across_M_grid(self):
        """Smoothness FLCI is finite AND matches R across the M grid (not just M=0).

        Regression guard for the identified-set NaN-gate bug (an empty estimated
        identified set must not suppress the FLCI). Also the B2b center-parity lock:
        the nested optimizer now matches R HonestDiD's optimal FLCI CENTER at
        intermediate M (previously the flat Nelder-Mead drifted up to ~9%). This
        ``[1, 0, 1]`` curved pre-trend is the kink-prone case; R centers are the
        deterministic (analytical-quantile) values, matching R's own MC output to its
        simulation noise. See ``TestHonestFLCIParityR`` for the full stress grid.
        """
        from diff_diff.honest_did import _compute_optimal_flci

        beta_pre = np.array([1.0, 0.0, 1.0])
        beta_post = np.array([2.0])
        sigma = np.eye(4) * 0.01
        lvec = np.array([1.0])
        # R HonestDiD 0.2.6, deterministic (analytical .qfoldednormal) centers.
        r_center = {0.0: 2.285755, 0.02: 2.295042, 0.05: 2.326349, 0.10: 2.474526}
        for M in [0.0, 0.02, 0.05, 0.1]:
            ci_lb, ci_ub = _compute_optimal_flci(
                beta_pre, beta_post, sigma, lvec, 3, 1, M=M, df=None
            )
            assert np.isfinite(ci_lb) and np.isfinite(ci_ub), f"M={M}: non-finite FLCI"
            assert ci_ub > ci_lb, f"M={M}: degenerate CI"
            center = (ci_lb + ci_ub) / 2
            assert (
                abs(center - r_center[M]) < 1e-3
            ), f"M={M} center={center:.6f} vs R {r_center[M]:.6f}"
        # M=0: tight R parity on the endpoints too (R 0.2.6: [2.082880, 2.488631]).
        ci_lb, ci_ub = _compute_optimal_flci(beta_pre, beta_post, sigma, lvec, 3, 1, M=0.0, df=None)
        assert abs(ci_lb - 2.082880) < 1e-3, f"M=0 ci_lb={ci_lb:.6f} vs R 2.082880"
        assert abs(ci_ub - 2.488631) < 1e-3, f"M=0 ci_ub={ci_ub:.6f} vs R 2.488631"

    def test_zero_sd_covariance_returns_nan(self):
        """Degenerate (zero) covariance -> zero estimator SD -> NaN inference (no
        ZeroDivisionError in M*bias/h), for M=0 and M>0 (zero-SE convention)."""
        from diff_diff.honest_did import _compute_optimal_flci

        beta_pre = np.array([0.1, -0.05, 0.1])
        beta_post = np.array([1.0])
        sigma = np.zeros((4, 4))
        lvec = np.array([1.0])
        for M in [0.0, 0.1, 0.5]:
            ci_lb, ci_ub = _compute_optimal_flci(beta_pre, beta_post, sigma, lvec, 3, 1, M=M)
            assert np.isnan(ci_lb) and np.isnan(ci_ub), f"M={M}: expected NaN CI on zero SD"

    def test_signed_contrast_lvec_matches_r(self):
        """A signed contrast target (l_vec=[1, -1], a difference of post-period
        effects) matches R HonestDiD's optimal FLCI. Our worst-case-bias objective
        is a faithful port of R's ``.createObjectiveObjectForBias``; for signed
        (non-averaging) l_vec that closed form is CONSERVATIVE relative to the exact
        LP-oracle bias ``_compute_worst_case_bias`` (the two coincide only for
        nonnegative l_vec) -- we match R either way. R HonestDiD 0.2.6 (deterministic
        quantile): center 0.200000, half-length 4.637049.
        """
        from diff_diff.honest_did import _compute_optimal_flci

        lb, ub = _compute_optimal_flci(
            np.array([0.1, 0.0, 0.1]),
            np.array([1.2, 0.9]),
            np.eye(5) * 0.05,
            np.array([1.0, -1.0]),
            3,
            2,
            M=1.0,
        )
        assert abs((lb + ub) / 2 - 0.200000) < 1e-3, f"center={(lb + ub) / 2:.6f} vs R 0.200000"
        assert abs((ub - lb) / 2 - 4.637049) < 1e-3, f"half={(ub - lb) / 2:.6f} vs R 4.637049"

    def test_negative_M_raises(self):
        """Negative smoothness in the direct FLCI helper raises (cv_alpha's abs()
        would otherwise silently treat M=-0.1 like M=0.1)."""
        from diff_diff.honest_did import _compute_optimal_flci

        with pytest.raises(ValueError, match="non-negative"):
            _compute_optimal_flci(
                np.array([0.1, 0.0, 0.1]),
                np.array([1.0]),
                np.eye(4) * 0.01,
                np.array([1.0]),
                3,
                1,
                M=-0.1,
            )


# =============================================================================
# TestHonestFLCIParityR - B2b optimal-FLCI parity vs R HonestDiD 0.2.6
# =============================================================================

_FLCI_GOLDEN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "benchmarks",
    "data",
    "honest_flci_golden.json",
)


@pytest.mark.skipif(
    not os.path.exists(_FLCI_GOLDEN),
    reason="HonestDiD FLCI golden absent (partial checkout); "
    "run benchmarks/R/generate_honest_flci_golden.R",
)
class TestHonestFLCIParityR:
    """B2b: the nested optimal-FLCI optimizer matches R HonestDiD 0.2.6 across a
    stress grid (num_pre x num_post x AR(1) rho x M x l_vec).

    ``center``/``half_length``/``optimal_vec`` in the golden are override-R
    (R's Monte-Carlo ``.qfoldednormal`` replaced by an analytical quantile, so R
    solves the same deterministic outer problem as diff-diff's analytical
    ``_cv_alpha``) -> parity to 1e-3. The same diff-diff values also match stock
    (MC) R (``stock_center``) to ~1e-2, the residual being R's simulation noise on
    the near-flat width surface (diff-diff is strictly more accurate).
    """

    @staticmethod
    def _cases():
        with open(_FLCI_GOLDEN) as fh:
            return json.load(fh)["cases"]

    @staticmethod
    def _unpack(c):
        npre, npost = c["num_pre"], c["num_post"]
        beta = np.asarray(c["beta"], float)
        sigma = np.asarray(c["sigma"], float)
        l_vec = np.atleast_1d(np.asarray(c["l_vec"], float))  # npost==1 auto-unboxed
        return beta[:npre], beta[npre:], sigma, l_vec, npre, npost

    def test_center_and_halflength_match_override_r(self):
        max_dc = max_dw = 0.0
        for c in self._cases():
            if c["center"] is None:
                continue
            bp, bq, sigma, l_vec, npre, npost = self._unpack(c)
            lb, ub = _compute_optimal_flci(bp, bq, sigma, l_vec, npre, npost, c["M"], c["alpha"])
            center, half = (lb + ub) / 2, (ub - lb) / 2
            tag = f"npre={npre} npost={npost} M={c['M']}"
            assert (
                abs(center - c["center"]) < 1e-3
            ), f"{tag}: center {center:.6f} vs R {c['center']:.6f}"
            assert (
                abs(half - c["half_length"]) < 1e-3
            ), f"{tag}: half {half:.6f} vs R {c['half_length']:.6f}"
            max_dc = max(max_dc, abs(center - c["center"]))
            max_dw = max(max_dw, abs(half - c["half_length"]))
        assert max_dc < 1e-3 and max_dw < 1e-3

    def test_optimal_vec_matches_override_r(self):
        from diff_diff.honest_did import _flci_solve

        for c in self._cases():
            if c["optimal_vec"] is None:
                continue
            bp, bq, sigma, l_vec, npre, npost = self._unpack(c)
            _, _, v = _flci_solve(bp, bq, sigma, l_vec, npre, npost, c["M"], c["alpha"])
            r_v = np.atleast_1d(np.asarray(c["optimal_vec"], float))
            assert (
                v is not None and np.max(np.abs(v - r_v)) < 3e-3
            ), f"npre={npre} M={c['M']}: optvec gap {np.max(np.abs(v - r_v)):.2e}"

    def test_center_matches_stock_r_within_mc_noise(self):
        for c in self._cases():
            if c["stock_center"] is None:
                continue
            bp, bq, sigma, l_vec, npre, npost = self._unpack(c)
            lb, ub = _compute_optimal_flci(bp, bq, sigma, l_vec, npre, npost, c["M"], c["alpha"])
            # Loose tier: R's MC .qfoldednormal noise reaches ~1.4e-2 on flat-surface
            # cases (max observed 1.39e-2); the tight parity is vs override-R (1e-3).
            assert (
                abs((lb + ub) / 2 - c["stock_center"]) < 1.5e-2
            ), f"npre={npre} M={c['M']}: vs stock-R {abs((lb + ub) / 2 - c['stock_center']):.2e}"

    def test_inner_solve_failure_nan_consistent(self, monkeypatch):
        """A failed / infeasible inner solve NaN-propagates the full FLCI (no silent
        fallback to a wrong estimator), distinct from R's legitimate Inf-bias branch."""
        import diff_diff.honest_did as hd

        monkeypatch.setattr(
            hd,
            "_flci_min_bias_given_h",
            lambda P, h, x0_w=None: (np.zeros(P["num_pre"]), np.nan, False),
        )
        lb, ub = _compute_optimal_flci(
            np.array([0.1, -0.05, 0.1]),
            np.array([1.2]),
            np.eye(4) * 0.01,
            np.array([1.0]),
            3,
            1,
            M=0.1,
        )
        assert np.isnan(lb) and np.isnan(ub)


# =============================================================================
# TestBreakdownValueMethodology
# =============================================================================


_GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "data")
_RM_GOLDEN_PATH = os.path.join(_GOLDEN_DIR, "honest_rm_golden.json")
_SDRM_GOLDEN_PATH = os.path.join(_GOLDEN_DIR, "honest_sdrm_golden.json")


@pytest.mark.skipif(
    not os.path.exists(_RM_GOLDEN_PATH),
    reason="benchmarks/ is not available in this environment",
)
class TestRelativeMagnitudesParityR:
    """The Delta^RM confidence set against R ``HonestDiD::computeConditionalCS_DeltaRM``.

    Golden from ``benchmarks/R/generate_honest_rm_golden.R``. R tests a grid, so its
    ends are known up to one ``step`` (about 0.01 standard errors).
    """

    @staticmethod
    def _cases(several_post_periods):
        with open(_RM_GOLDEN_PATH) as handle:
            cases = json.load(handle)["cases"]
        for case in cases:
            if (case["num_post"] > 1) is not several_post_periods:
                continue
            beta, l_vec = np.array(case["beta"], float), np.atleast_1d(case["l_vec"]).astype(float)
            sigma, n = np.array(case["sigma"], float), case["num_pre"]
            ours = _rm_confidence_set(
                beta[:n], beta[n:], sigma, l_vec, case["Mbar"], alpha=case["alpha"]
            )
            yield case, np.array(ours), np.sqrt(l_vec @ sigma[n:, n:] @ l_vec)

    def test_several_post_periods(self):
        """R with the exact least-favorable critical value, otherwise unmodified."""
        n_cases = 0
        for case, ours, _ in self._cases(True):
            np.testing.assert_allclose(
                ours, [case["ci_lb"], case["ci_ub"]], rtol=0, atol=1.01 * case["step"]
            )
            n_cases += 1
        assert n_cases == 45

    def test_one_post_period(self):
        """R does not cap the truncation at the first-stage cutoff here, so its set is wider.

        The paper's hybrid test (Section 3.2.2) has the cap, and R applies it with
        several post-periods.
        """
        n_cases = 0
        for case, ours, se in self._cases(False):
            assert case["ci_lb"] < ours[0] + case["step"]
            assert case["ci_ub"] > ours[1] - case["step"]
            np.testing.assert_allclose(ours, [case["ci_lb"], case["ci_ub"]], rtol=0, atol=0.1 * se)
            n_cases += 1
        assert n_cases == 9

    def test_unmodified_r(self):
        """R's own critical value comes from 1000 draws, which moves its ends."""
        gaps = []
        for several in (True, False):
            for case, ours, se in self._cases(several):
                stock = np.array([case["stock_ci_lb"], case["stock_ci_ub"]])
                gaps.append(np.max(np.abs(ours - stock)) / se)
        assert np.median(gaps) < 0.03 and max(gaps) < 0.3


def _sdrm_center_loading(num_pre, l_vec):
    """Loadings of the estimate minus the line through the last pre-period and the reference."""
    loading = np.concatenate([np.zeros(num_pre), l_vec])
    loading[num_pre - 1] = l_vec @ np.arange(1, len(l_vec) + 1)
    return loading


@pytest.mark.skipif(
    not os.path.exists(_SDRM_GOLDEN_PATH),
    reason="benchmarks/ is not available in this environment",
)
class TestSecondDifferenceRestrictionParityR:
    """The Delta^SDRM set against R ``HonestDiD::computeConditionalCS_DeltaSDRM``.

    Golden from ``benchmarks/R/generate_honest_sdrm_golden.R``, built like the one above.
    """

    @staticmethod
    def _cases():
        with open(_SDRM_GOLDEN_PATH) as handle:
            cases = json.load(handle)["cases"]
        for case in cases:
            beta, l_vec = np.array(case["beta"], float), np.atleast_1d(case["l_vec"]).astype(float)
            sigma, n = np.array(case["sigma"], float), case["num_pre"]
            ours = _sdrm_confidence_set(
                beta[:n], beta[n:], sigma, l_vec, case["Mbar"], alpha=case["alpha"]
            )
            loading = _sdrm_center_loading(n, l_vec)
            yield case, np.array(ours), np.sqrt(loading @ sigma @ loading)

    def test_exact_critical_value(self):
        n_several = n_one = 0
        for case, ours, se in self._cases():
            theirs = np.array([case["ci_lb"], case["ci_ub"]])
            if case["num_post"] > 1:
                np.testing.assert_allclose(ours, theirs, rtol=0, atol=1.01 * case["step"])
                n_several += 1
            else:  # without the cap of the paper's test, R's set is wider
                assert theirs[0] < ours[0] + case["step"] and theirs[1] > ours[1] - case["step"]
                np.testing.assert_allclose(ours, theirs, rtol=0, atol=0.25 * se)
                n_one += 1
        assert (n_several, n_one) == (45, 9)

    def test_unmodified_r(self):
        gaps = [
            np.max(np.abs(ours - [case["stock_ci_lb"], case["stock_ci_ub"]])) / se
            for case, ours, se in self._cases()
        ]
        assert np.median(gaps) < 0.03 and max(gaps) < 0.3


class TestSecondDifferenceRestriction:
    """The identified set of Delta^SDRM and its interval at the boundary."""

    def test_matches_linear_program_on_the_definition(self):
        """Extreme ``l'(beta - delta)`` over paths that satisfy the paper's definition."""
        rng = np.random.default_rng(7)
        for num_pre, num_post in [(2, 1), (2, 3), (4, 2), (5, 4)]:
            pre, post, l_vec = (rng.normal(size=n) for n in (num_pre, num_post, num_post))

            def second_differences(path):
                return np.diff(np.concatenate([path[:num_pre], [0.0], path[num_pre:]]), n=2)

            pinned = second_differences(np.concatenate([pre, np.zeros(num_post)]))
            slopes = np.array(
                [second_differences(unit) for unit in np.eye(num_pre + num_post)[num_pre:]]
            ).T[num_pre - 1 :]
            start = pinned[num_pre - 1 :]
            for Mbar in (0.0, 0.5, 2.0):
                bound = Mbar * np.max(np.abs(pinned[: num_pre - 1]))
                limits = np.concatenate([bound - start, bound + start])
                constraints = dict(
                    A_ub=np.vstack([slopes, -slopes]), b_ub=limits, bounds=(None, None)
                )
                smallest = optimize.linprog(l_vec, **constraints).fun
                largest = -optimize.linprog(-l_vec, **constraints).fun
                expected = l_vec @ post - largest, l_vec @ post - smallest
                actual = _solve_sdrm_bounds(pre, post, l_vec, Mbar)
                np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_linear_pre_trend_is_subtracted(self):
        """A straight pre-trend leaves one violation: the line goes on."""
        pre, post = 0.5 * np.arange(-4, 0), np.array([1.5, 3.0, 2.5])
        for l_vec in (np.ones(3) / 3, np.array([0.0, 0.0, 1.0])):
            expected = l_vec @ (post - 0.5 * np.arange(1, 4))
            for Mbar in (0.0, 1.0, 5.0):
                bounds = _solve_sdrm_bounds(pre, post, l_vec, Mbar)
                np.testing.assert_allclose(bounds, (expected, expected), atol=1e-12)

    @pytest.mark.parametrize(
        "num_pre, num_post, l_vec, bend",
        [(2, 1, [1.0], 10.0), (2, 3, [1 / 3] * 3, 3.0), (3, 2, [0.0, 1.0], 10.0)],
    )
    def test_coverage_at_the_boundary(self, num_pre, num_post, l_vec, bend):
        """The trend difference keeps bending by the largest pre-period bend (in SEs).

        The identified set of the estimates widened by 1.96 standard errors on each
        side covers the true effect in 65% to 80% of these samples.
        """
        rng = np.random.default_rng(1055)
        l_vec = np.array(l_vec)
        # Flat before the reference period except for one bend, then a bend in every period
        steps = np.concatenate([np.zeros(num_pre - 1), bend * np.arange(1, num_post + 2)])
        path = np.concatenate([[0.0], np.cumsum(steps)])
        path = np.delete(path - path[num_pre], num_pre)
        loading = _sdrm_center_loading(num_pre, l_vec)
        half = stats.norm.ppf(0.975) * np.sqrt(loading @ loading)
        covered, plug_in = [], []
        for _ in range(500):
            beta = path + rng.normal(size=num_pre + num_post)
            args = beta[:num_pre], beta[num_pre:]
            lb, ub = _sdrm_confidence_set(*args, np.eye(num_pre + num_post), l_vec, 1.0)
            covered.append(lb <= 0 <= ub)
            lb, ub = _solve_sdrm_bounds(*args, l_vec, 1.0)
            plug_in.append(lb - half <= 0 <= ub + half)
        # 95% nominal; 500 draws have a Monte Carlo standard error of 1 point
        assert np.mean(covered) > 0.93
        assert np.mean(plug_in) < 0.9


class TestRelativeMagnitudesConfidenceSet:
    """Properties of the conditional least-favorable hybrid set for Delta^RM.

    Those tested with ``restriction`` hold for Delta^SDRM as well, which needs one more
    pre-period.
    """

    @pytest.fixture(params=["first differences", "second differences"])
    def restriction(self, request):
        """Confidence set, identified set, and the extra pre-periods they need."""
        if request.param == "first differences":
            return _rm_confidence_set, _solve_rm_bounds_union, 0
        return _sdrm_confidence_set, _solve_sdrm_bounds, 1

    @staticmethod
    def _draw(rng, num_pre, num_post):
        root = rng.normal(size=(num_pre + num_post, num_pre + num_post + 3))
        return (
            rng.normal(size=num_pre),
            rng.normal(size=num_post),
            root @ root.T / 20,
            rng.normal(size=num_post),
        )

    def test_type_and_size_of_the_target_weights_do_not_matter(self):
        surface = _one_pre_one_post(1.5, 2.0)
        intervals = [
            np.array([fit.ci_lb, fit.ci_ub]) / float(weights[0])
            for weights in (np.array([1.0]), np.array([1], dtype=np.uint8), np.array([1e9]))
            for fit in [HonestDiD(method="relative_magnitude", l_vec=weights).fit(surface, M=1.0)]
        ]
        assert intervals[0][1] - intervals[0][0] > 1
        for interval in intervals[1:]:
            np.testing.assert_allclose(interval, intervals[0], rtol=1e-6)

    @pytest.mark.parametrize(
        "num_pre, num_post, l_vec, change",
        [(1, 1, [1.0], 3.0), (3, 3, [1 / 3] * 3, 5.0), (2, 2, [0.0, 1.0], 5.0)],
    )
    def test_coverage_at_the_boundary(self, num_pre, num_post, l_vec, change):
        """The violation keeps moving by the largest pre-period change (in standard errors).

        The identified set of the estimates widened by 1.96 standard errors on each
        side covers the true effect in 63% to 92% of these samples.
        """
        rng = np.random.default_rng(1054)
        l_vec = np.array(l_vec)
        pre = np.full(num_pre, -change)  # flat, then one step up to the reference period
        post = change * np.arange(1, num_post + 1)
        covered, plug_in = [], []
        for _ in range(500):
            beta = np.concatenate([pre, post]) + rng.normal(size=num_pre + num_post)
            args = beta[:num_pre], beta[num_pre:]
            lb, ub = _rm_confidence_set(*args, np.eye(num_pre + num_post), l_vec, 1.0)
            covered.append(lb <= 0 <= ub)
            lb, ub = _solve_rm_bounds_union(*args, l_vec, 1.0)
            half = stats.norm.ppf(0.975) * np.sqrt(l_vec @ l_vec)
            plug_in.append(lb - half <= 0 <= ub + half)
        # 95% nominal; 500 draws have a Monte Carlo standard error of 1 point
        assert np.mean(covered) > 0.93
        assert np.mean(plug_in) < 0.93

    def test_contains_the_estimated_identified_set_and_grows_with_m(self, restriction):
        confidence_set, identified_set, extra = restriction
        rng = np.random.default_rng(1)
        for num_pre, num_post in [(1, 1), (2, 3), (5, 2)]:
            pre, post, sigma, l_vec = self._draw(rng, num_pre + extra, num_post)
            previous = confidence_set(pre, post, sigma, l_vec, 0.0)
            for Mbar in (1e-6, 0.1, 0.5, 1.0, 3.0, 100.0):
                lb, ub = confidence_set(pre, post, sigma, l_vec, Mbar)
                set_lb, set_ub = identified_set(pre, post, l_vec, Mbar)
                assert lb <= set_lb and set_ub <= ub
                assert lb <= previous[0] + 1e-9 and previous[1] - 1e-9 <= ub
                previous = lb, ub

    def test_units_and_sign_do_not_matter(self, restriction):
        confidence_set, _, extra = restriction
        rng = np.random.default_rng(2)
        for num_pre, num_post in [(1, 1), (3, 2), (2, 4)]:
            pre, post, sigma, l_vec = self._draw(rng, num_pre + extra, num_post)
            lb, ub = confidence_set(pre, post, sigma, l_vec, 0.8)
            mirrored = confidence_set(-pre, -post, sigma, l_vec, 0.8)
            np.testing.assert_allclose(mirrored, (-ub, -lb), atol=1e-9)
            for scale in (1e-12, 1e9):
                scaled = confidence_set(pre * scale, post * scale, sigma * scale**2, l_vec, 0.8)
                np.testing.assert_allclose(np.array(scaled) / scale, (lb, ub), atol=1e-9)

    @pytest.mark.parametrize("alpha", [0.05, 0.1, 1e-12])
    @pytest.mark.parametrize("df", [None, 3, 40])
    def test_no_violation_gives_the_usual_interval(self, restriction, alpha, df):
        """Also as a limit: the test itself is the two-sided z or t test at Mbar -> 0.

        For second differences it is the test of the estimate minus a linear trend.
        """
        confidence_set, _, extra = restriction
        rng = np.random.default_rng(3)
        pre, post, sigma, l_vec = self._draw(rng, 3, 2)
        loading = _sdrm_center_loading(3, l_vec) if extra else np.concatenate([np.zeros(3), l_vec])
        center, se = loading @ np.concatenate([pre, post]), np.sqrt(loading @ sigma @ loading)
        half = (stats.norm.isf(alpha / 2) if df is None else stats.t.isf(alpha / 2, df)) * se
        expected = (center - half, center + half)
        for Mbar in (0.0, 1e-9):
            result = confidence_set(pre, post, sigma, l_vec, Mbar, alpha=alpha, df=df)
            np.testing.assert_allclose(result, expected, rtol=1e-3 if alpha < 1e-8 else 1e-6)

    def test_degrees_of_freedom(self, restriction):
        confidence_set, _, _ = restriction
        rng = np.random.default_rng(4)
        pre, post, sigma, l_vec = self._draw(rng, 2, 2)
        normal = confidence_set(pre, post, sigma, l_vec, 1.0)
        few = confidence_set(pre, post, sigma, l_vec, 1.0, df=5)
        many = confidence_set(pre, post, sigma, l_vec, 1.0, df=1e9)
        assert few[0] < normal[0] and normal[1] < few[1]
        np.testing.assert_allclose(many, normal, rtol=1e-6)
        assert np.isnan(confidence_set(pre, post, sigma, l_vec, 1.0, df=0)).all()

    def test_grid_does_not_miss_a_narrow_part(self, monkeypatch, restriction):
        """The ends do not move on a grid 50 times as fine."""
        import diff_diff.honest_did as module

        confidence_set, _, extra = restriction
        rng = np.random.default_rng(5)
        sizes = [rng.integers(1, 5, size=2) for _ in range(25)]
        draws = [self._draw(rng, num_pre + extra, num_post) for num_pre, num_post in sizes]
        sets = [confidence_set(*draw, 1.0) for draw in draws]
        monkeypatch.setattr(module, "_HYBRID_GRID_POINTS", 20_000)
        fine = [confidence_set(*draw, 1.0) for draw in draws]
        np.testing.assert_allclose(sets, fine, atol=1e-6)

    def test_results_name_the_interval(self):
        results = _one_pre_one_post(0.5, 5.0)
        fitted = HonestDiD(method="relative_magnitude", M=1.0).fit(results)
        assert fitted.ci_method == "C-LF"
        assert "C-LF" in fitted.summary()
        np.testing.assert_array_equal(
            (fitted.ci_lb, fitted.ci_ub),
            _rm_confidence_set(np.array([0.5]), np.array([5.0]), np.eye(2), np.ones(1), 1.0),
        )


class TestBreakdownValueMethodology:
    """Verify breakdown value properties."""

    def test_breakdown_monotonicity(self):
        """If significant at M=k, should be significant at all M < k."""
        from event_study_surface_builders import calendar_surface

        # Use a weak effect so breakdown is reachable at moderate M. Pre 1-2,
        # reference 3 (inserted), post 4.
        results = calendar_surface(
            {
                1: (0.1, 0.05, 2.0, 0.05, (0.0, 0.2)),
                2: (0.05, 0.05, 1.0, 0.32, (-0.05, 0.15)),
                4: (0.15, 0.05, 3.0, 0.003, (0.05, 0.25)),
            },
            reference=3,
            post_periods=[4],
            vcov=np.eye(3) * 0.0025,
        )

        honest = HonestDiD(method="smoothness")
        # Check that CI at M=0 does not include zero
        r0 = honest.fit(results, M=0.0)
        assert r0.ci_lb > 0, "Should be significant at M=0"

        # At sufficiently large M, CI should include zero.
        # The optimal FLCI is efficient, so need large M for a weak effect.
        r_large = honest.fit(results, M=20.0)
        assert r_large.ci_lb <= 0 <= r_large.ci_ub, "Should lose significance at large M"


def _one_pre_one_post(pre, post, se=1.0, scale=1.0):
    """One pre-period, a reference and one post-period, independent coefficients.

    Hand-computed robust intervals:
    relative magnitudes  see ``_rm_crossing``;
    smoothness  ``(post + pre) -/+ half`` with ``half -> M + 1.645 * sd``,
    ``sd = sqrt(2) * se``, once the bias dominates (M well above ``sd``).
    """
    from event_study_surface_builders import calendar_surface

    row = (1.0, 0.5, (0.0, 0.0))  # t, p and interval are not read
    return calendar_surface(
        {1: (pre * scale, se * scale, *row), 3: (post * scale, se * scale, *row)},
        reference=2,
        post_periods=[3],
        vcov=np.eye(2) * (se * scale) ** 2,
    )


def _two_pre_one_post(first, last, post):
    """Two pre-periods, a reference and one post-period, independent, unit variances."""
    from event_study_surface_builders import calendar_surface

    row = (1.0, 1.0, 0.5, (0.0, 0.0))
    return calendar_surface(
        {1: (first, *row), 2: (last, *row), 4: (post, *row)},
        reference=3,
        post_periods=[4],
        vcov=np.eye(3),
    )


def _not_reached(caught):
    return [str(w.message) for w in caught if "was not reached" in str(w.message)]


def _crossing(theta, u, var_theta, var_u, cov):
    """M at which the hybrid interval of one post-period reaches zero, written out by hand.

    ``theta`` is the estimate, ``u`` the largest pre-period step. At theta = 0 the two
    moments are ``(+/-theta - M * u) / s`` with ``s^2 = var_theta + M^2 * var_u -/+
    2 * M * cov``, and the upper one is the largest.
    """

    def excess(M):
        upper = np.sqrt(var_theta + M**2 * var_u - 2 * M * cov)
        lower = np.sqrt(var_theta + M**2 * var_u + 2 * M * cov)
        rho = (M**2 * var_u - var_theta) / (upper * lower)
        t, other = (theta - M * u) / upper, (-theta - M * u) / lower
        v_lo = (other - rho * t) / (1 - rho)
        # P(max of the two > c) = sf(c) + 2 * T(c, sqrt((1 - rho) / (1 + rho))), Owen's T
        slope = np.sqrt((1 - rho) / (1 + rho))
        cutoff = optimize.brentq(
            lambda c: stats.norm.sf(c) + 2 * special.owens_t(c, slope) - 0.005, 1.0, 6.0
        )
        kept, beyond = stats.norm.sf(v_lo), stats.norm.sf(cutoff)
        return (stats.norm.sf(t) - beyond) / (kept - beyond) - 0.045 / 0.995

    return optimize.brentq(excess, 1e-6, theta / u, xtol=1e-14)


def _rm_crossing(pre, post):
    """``_crossing`` for relative magnitudes on ``_one_pre_one_post`` with unit variances."""
    return _crossing(post, pre, 1.0, 1.0, 0.0)


def _sdrm_crossing(first, last, post):
    """``_crossing`` for ``method="combined"`` on ``_two_pre_one_post``."""
    return _crossing(post + last, first - 2 * last, 2.0, 5.0, -2.0)


class TestBreakdownSearch:
    """The breakdown value is found wherever it lies, and None never hides it."""

    @staticmethod
    def _search(method, results, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = HonestDiD(method=method).breakdown_value(results, **kwargs)
        return value, _not_reached(caught)

    @pytest.mark.parametrize(
        "method, results, expected",
        [
            (
                "smoothness",
                _one_pre_one_post(0.5, 100.0),
                100.5 - stats.norm.ppf(0.95) * np.sqrt(2),
            ),
            ("relative_magnitude", _one_pre_one_post(0.5, 100.0), _rm_crossing(0.5, 100.0)),
            ("combined", _two_pre_one_post(1.5, 0.5, 100.0), _sdrm_crossing(1.5, 0.5, 100.0)),
        ],
    )
    def test_value_above_ten_matches_hand_calculation(self, method, results, expected):
        value, messages = self._search(method, results, tol=1e-4)
        assert value > 10
        assert value == pytest.approx(expected, abs=1e-3)
        assert messages == []

    @pytest.mark.parametrize("scale", [1e-3, 1 / 50, 1e3, 1e6])
    def test_rescaled_outcome(self, scale):
        base, _ = self._search("smoothness", _one_pre_one_post(0.5, 100.0), tol=1e-4)
        scaled = _one_pre_one_post(0.5, 100.0, scale=scale)
        value, messages = self._search("smoothness", scaled, tol=1e-4 * scale)
        assert value / scale == pytest.approx(base, abs=2e-4)
        assert messages == []
        # Relative magnitudes: M is a ratio, so the units do not matter.
        ratio, _ = self._search("relative_magnitude", scaled)
        assert ratio == pytest.approx(_rm_crossing(0.5, 100.0), abs=0.01)

    @pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3])
    @pytest.mark.parametrize("weight", [1.0, 0.01])
    def test_default_precision_follows_the_standard_error(self, scale, weight):
        """Without tol the value is within 1% of an SE, whatever the outcome's units."""
        results = _one_pre_one_post(0.5, 5.0, scale=scale)
        honest = HonestDiD(method="smoothness", l_vec=np.array([weight]))
        expected = 5.5 - stats.norm.ppf(0.95) * np.sqrt(2)
        value = honest.breakdown_value(results)
        assert value / scale == pytest.approx(expected, abs=0.01)
        grid = honest.sensitivity_analysis(results, M_grid=[0, 10 * scale]).breakdown_M
        assert value / scale == pytest.approx(grid / scale, abs=0.01)
        # An explicit tol stays in the units of M.
        coarse = honest.breakdown_value(results, tol=100 * scale)
        assert abs(coarse / scale - expected) > 0.01

    @pytest.mark.parametrize("scale", [1.0, 1e19])
    def test_relative_magnitudes_at_a_huge_scale(self, scale):
        results = _one_pre_one_post(0.5, 100.0, scale=scale)
        crossing = _rm_crossing(0.5, 100.0)
        value, messages = self._search("relative_magnitude", results)
        assert value == pytest.approx(crossing, abs=0.01)
        assert messages == []
        honest = HonestDiD(method="relative_magnitude")
        above = honest.sensitivity_analysis(results, M_grid=[0, 50])
        assert above.breakdown_M == pytest.approx(crossing, abs=0.01)
        assert honest.sensitivity_analysis(results, M_grid=[0, 45]).breakdown_M is None

    @pytest.mark.parametrize("pre, post", [(0.0, 1e15), (1e-16, 1e16)])
    def test_not_reached_is_none_with_a_warning(self, pre, post):
        # The interval includes zero from about M = 5e14 and 5e15 on.
        value, messages = self._search("relative_magnitude", _one_pre_one_post(pre, post))
        assert value is None
        assert len(messages) == 1
        assert "still excludes zero at M=5.629e+13" in messages[0]

    @pytest.mark.parametrize("pre", [0.0, 1e-16])
    def test_no_estimated_pre_trend_still_has_a_breakdown_value(self, pre):
        """The pre-period change is estimated: a zero estimate does not mean no change."""
        value, messages = self._search("relative_magnitude", _one_pre_one_post(pre, 100.0))
        # Both signs of the change fit equally well, and M = z * sqrt(1 + M^2) ~ 100
        assert value == pytest.approx(_rm_crossing(1e-9, 100.0), abs=0.01)
        assert messages == []

    @pytest.mark.parametrize("weight", [1.0, 1e-7, 1e-19])
    def test_smoothness_value_does_not_depend_on_the_scale_of_the_target(self, weight):
        honest = HonestDiD(method="smoothness", l_vec=np.array([weight]))
        value = honest.breakdown_value(_one_pre_one_post(0.5, 1e8))
        assert value == pytest.approx(1e8, rel=1e-6)

    @pytest.mark.parametrize("n_pre", [1, 2])
    def test_interval_narrower_than_rounding(self, n_pre):
        """Effect 100, noise 1e-15: the M=0 interval rounds to a point."""
        from event_study_surface_builders import calendar_surface

        row = (1e-15, 1.0, 0.5, (0.0, 0.0))
        results = calendar_surface(
            {t: (0.0 if t <= n_pre else 100.0, *row) for t in [*range(1, n_pre + 1), n_pre + 2]},
            reference=n_pre + 1,
            post_periods=[n_pre + 2],
            vcov=np.eye(n_pre + 1) * 1e-30,
        )
        assert HonestDiD(method="smoothness").fit(results, M=0).ci_width == 0
        value, messages = self._search("smoothness", results)
        assert value == pytest.approx(100, abs=0.01)
        assert messages == []

    @pytest.mark.parametrize("method", ["smoothness", "relative_magnitude", "combined"])
    def test_insignificant_at_zero(self, method):
        value, messages = self._search(method, _two_pre_one_post(0.3, 0.1, 0.5))
        assert value == 0.0
        assert messages == []

    @pytest.mark.parametrize("tol", [1e-20, 0.0])
    def test_tolerance_below_floating_point_resolution_returns(self, tol):
        results = _one_pre_one_post(0.3, 2.1, se=0.1)
        value, _ = self._search("relative_magnitude", results, tol=tol)
        assert value == pytest.approx(_rm_crossing(3.0, 21.0), abs=1e-6)

    @pytest.mark.parametrize("scale", [1e3, 1e4, 1e6])
    def test_smoothness_interval_scales_with_the_outcome(self, scale):
        """Several pre-periods run the numerical solver, whose tolerances are absolute."""
        rng = np.random.default_rng(0)
        for _ in range(3):
            root = rng.normal(size=(5, 8))
            sigma = 0.3 * root @ root.T / 8 + 0.2
            pre, post = rng.normal(size=3), 10 + rng.normal(size=2)
            for M in (0.2, 1.0):
                lb, ub = _compute_optimal_flci(pre, post, sigma, np.full(2, 0.5), 3, 2, M)
                scaled = _compute_optimal_flci(
                    pre * scale, post * scale, sigma * scale**2, np.full(2, 0.5), 3, 2, M * scale
                )
                np.testing.assert_allclose(np.array(scaled) / scale, [lb, ub], atol=1e-3)


def _fitted_panel(path, scale=1.0):
    """Callaway-Sant'Anna on 40 treated and 40 control units; ``path`` is their gap by period."""
    import pandas as pd

    from diff_diff import CallawaySantAnna

    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        [
            (u, t, len(path) - 1 if u < 40 else 0, rng.normal() + path[t] * (u < 40))
            for u in range(80)
            for t in range(len(path))
        ],
        columns=["unit", "period", "first_treat", "y"],
    )
    data["y"] *= scale
    return CallawaySantAnna(base_period="universal").fit(
        data, outcome="y", unit="unit", time="period", first_treat="first_treat"
    )


class TestZeroDecidesFirst:
    """An M=0 interval that includes zero gives 0.0 on a grid whose points all exclude it.

    The steep early pre-trend of the smoothness fits cancels the effect at M = 0, where
    a straight line is fitted through it. From a small M on the weight leaves it.
    """

    @pytest.mark.parametrize("grid", [[5, 6], [5, 50], [0, 5, 6]])
    def test_smoothness(self, grid):
        honest = HonestDiD(method="smoothness")
        results = _two_pre_one_post(-250.0, 0.0, 100.0)
        at_zero = honest.fit(results, M=0)
        assert at_zero.ci_lb < 0 < at_zero.ci_ub
        assert honest.fit(results, M=5).ci_lb > 0
        assert honest.breakdown_value(results) == 0.0
        out = honest.sensitivity_analysis(results, M_grid=grid)
        assert out.breakdown_M == 0.0
        assert "includes zero, or is undefined, already at M = 0" in out.summary()

    @pytest.mark.parametrize("scale", [1.0, 1e-8, 1e19])
    def test_reports(self, scale):
        from diff_diff import BusinessReport, DiagnosticReport

        # The line fitted through the pre-period predicts 100 at the treated period
        fit = _fitted_panel([-127.4, 0.0, 0.0, 100.0], scale)
        grid = (5 * scale, 6 * scale)
        report = DiagnosticReport(fit, sensitivity_method="smoothness", sensitivity_M_grid=grid)
        section = report.to_dict()["sensitivity"]
        assert all(point["robust_to_zero"] for point in section["grid"])
        assert section["breakdown_M"] == 0.0
        for text in (report.summary(), BusinessReport(fit, diagnostics=report).summary()):
            assert "includes zero, or is undefined, already at M = 0" in text
            assert "not reached" not in text


class TestCombinedInReports:
    """A curved pre-trend has an interval at M = 0, so an effect is not "fragile" for it."""

    def test_breakdown_value_is_reported(self):
        from diff_diff import BusinessReport, DiagnosticReport

        fit = _fitted_panel([2.0, -1.0, 0.0, 100.0])
        surface, honest = fit.aggregate("event_study"), HonestDiD(method="combined")
        report = DiagnosticReport(fit, sensitivity_method="combined", sensitivity_M_grid=(1, 50))
        section = report.to_dict()["sensitivity"]
        value = section["breakdown_M"]
        # The bend before treatment is about 4, so M near 99 / 4
        assert 15 < value < 25
        before, after = (honest.fit(surface, M=value + d) for d in (-1e-3, 1e-3))
        assert before.ci_lb > 0 >= after.ci_lb
        assert section["conclusion"] == f"robust_to_M_{value:.3g}"
        assert "warnings" not in section
        text = f"first loses the significance or sign it has at M = 0 at about M = {value:.3g}"
        for summary in (report.summary(), BusinessReport(fit, diagnostics=report).summary()):
            assert f"{text} (combined restriction)" in summary
            assert "fragile" not in summary

    def test_one_pre_period_is_an_error_with_a_reason(self):
        from diff_diff import DiagnosticReport

        fit = _fitted_panel([-1.0, 0.0, 100.0])
        report = DiagnosticReport(fit, sensitivity_method="combined")
        section = report.to_dict()["sensitivity"]
        assert section["status"] == "error"
        assert "needs at least two pre-periods" in section["reason"]


class TestSmoothnessFirstLoss:
    """Significance is lost, regained with the other sign and lost again.

    A steep early pre-trend makes the M=0 interval extrapolate it; as M grows
    the weight leaves that slope and the interval moves through zero.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def results(cls):
        from event_study_surface_builders import calendar_surface

        row = (1.0, 1.0, 0.5, (0.0, 0.0))
        return calendar_surface(
            {1: (-500.0, *row), 2: (-1.0, *row), 4: (100.0, *row)},
            reference=3,
            post_periods=[4],
            vcov=np.eye(3),
        )

    @pytest.fixture(scope="class")
    @classmethod
    def first_loss(cls, results):
        """The first loss read off two upward scans of plain fits, to within 0.5%."""
        honest = HonestDiD(method="smoothness")
        lo, hi = 0.05, 5.0
        for _ in range(2):
            scan = np.geomspace(lo, hi, 30)
            negative = [honest.fit(results, M=M).ci_ub < 0 for M in scan]
            assert negative[0] and not negative[-1]
            first = negative.index(False)
            lo, hi = scan[first - 1], scan[first]
        return hi

    def test_design_regains_significance(self, results):
        honest = HonestDiD(method="smoothness")
        assert honest.fit(results, M=0).ci_ub < 0
        assert honest.fit(results, M=10).ci_lb > 0 and honest.fit(results, M=20).ci_lb > 0
        assert not honest.fit(results, M=200).is_significant

    @pytest.mark.parametrize("grid", [None, [10, 20], [0, 10, 200]])
    def test_first_loss_is_found(self, results, first_loss, grid):
        honest = HonestDiD(method="smoothness")
        if grid is None:
            value = honest.breakdown_value(results, tol=1e-4)
        else:
            sensitivity = honest.sensitivity_analysis(results, M_grid=grid)
            value = sensitivity.breakdown_M
            assert (
                "Loses the significance or sign it has at M = 0 at about M = "
                in sensitivity.summary()
            )
            assert "robust to violations" not in sensitivity.summary()
        assert value == pytest.approx(first_loss, rel=0.007)

    def test_grid_below_the_loss(self, results, first_loss):
        grid = [0, first_loss / 2]
        out = HonestDiD(method="smoothness").sensitivity_analysis(results, M_grid=grid)
        assert out.breakdown_M is None


class TestSensitivityBreakdown:
    """``breakdown_M`` and ``summary()`` tell the three cases apart."""

    #: Relative-magnitudes crossing for ``_one_pre_one_post(0.5, 10)``.
    CROSSING = _rm_crossing(0.5, 10.0)

    @staticmethod
    def _run(grid, post=10.0):
        return HonestDiD().sensitivity_analysis(_one_pre_one_post(0.5, post), M_grid=grid)

    @pytest.mark.parametrize("grid", [[0, 3, 20], [20, 30], [30, 20], [20, 3, 0]])
    def test_grid_order_and_start_do_not_matter(self, grid):
        out = self._run(grid)
        assert out.breakdown_M == pytest.approx(self.CROSSING, abs=1e-3)
        np.testing.assert_array_equal(out.M_values, grid)
        assert f"robust to violations up to M = {self.CROSSING:.3f}" in out.summary()

    @pytest.mark.parametrize("post", [2.2, 10.0])
    def test_wide_grid_agrees_with_a_narrow_one(self, post):
        expected = _rm_crossing(0.5, post)
        for grid in ([1e7], [0, 3, 30], [30]):
            assert self._run(grid, post=post).breakdown_M == pytest.approx(expected, rel=1e-5)

    def test_grid_fits_are_reused(self, monkeypatch):
        fitted = []
        fit = HonestDiD.fit
        monkeypatch.setattr(
            HonestDiD, "fit", lambda self, r, M=None: fitted.append(M) or fit(self, r, M=M)
        )
        grid = [0, 0.05, 0.2, 0.8]
        assert self._run(grid).breakdown_M is None
        assert sorted(fitted) == grid

    def test_empty_grid_is_refused(self):
        with pytest.raises(ValueError, match="M_grid is empty"):
            self._run([])

    @pytest.mark.parametrize("grid", [[np.nan, 0, 20], [0, 20, np.nan], [0, np.inf], [-np.inf]])
    def test_non_finite_grid_is_refused_before_fitting(self, grid, monkeypatch):
        monkeypatch.setattr(HonestDiD, "fit", lambda *a, **k: pytest.fail("fitted"))
        with pytest.raises(ValueError, match="M must be finite"):
            self._run(grid)

    def test_grid_ends_before_the_crossing(self):
        out = self._run([0, 1, 2])
        assert out.breakdown_M is None
        assert not out.has_breakdown
        text = out.summary()
        assert "not reached by M = 2.0000 (largest M tested)" in text
        assert "always significant" not in text

    @pytest.mark.parametrize("grid", [[0, 1], [0.5, 1]])
    def test_insignificant_at_zero(self, grid):
        out = self._run(grid, post=0.5)
        assert out.breakdown_M == 0.0
        assert "breakdown_M=0.0000" in repr(out)
        assert "Robust CI includes zero, or is undefined, already at M = 0" in out.summary()
        assert "robust to violations" not in out.summary()
