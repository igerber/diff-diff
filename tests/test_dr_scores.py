"""Oracle tests pinning the DR-score relocation (PR-B0).

ORACLE PROVENANCE
-----------------
Captured from the UNMODIFIED tree at commit 4bd5d6b1 (the commit before the
``_dr_scores.py`` lift) with::

    DIFF_DIFF_BACKEND=python python tests/_capture_dml_b0_dr_oracles.py

on a clean working tree (macOS arm64, python backend forced). The literals
below pin the numeric behavior of ``ContinuousDiD._dr_cell_inf_func`` and the
``ContinuousDiD`` DR covariate path across the relocation of the influence
function into ``diff_diff/_dr_scores.py`` — the same-process parity between
two callers of moved code is blind to the move, so the pinned values are the
relocation gate. Regenerate ONLY from a tree without the lift.

Tolerances: function tier atol=1e-10, estimator tier atol=1e-8 (the CI matrix
spans four platforms / BLAS builds; do not tighten to the capture platform's
precision).
"""

import os

import numpy as np
import pytest

from tests._capture_dml_b0_dr_oracles import (
    estimator_tier_fit,
    function_tier_inputs,
)

# The oracles are python-backend literals; the rust leg agrees only to ~1e-8
# and runs the whole suite under DIFF_DIFF_BACKEND=rust (module-local guard,
# same pattern as tests/test_v4_merge_ddd.py).
_BACKEND_IS_PYTHON = os.environ.get("DIFF_DIFF_BACKEND", "").lower() == "python"
requires_python_backend = pytest.mark.skipif(
    not _BACKEND_IS_PYTHON,
    reason="oracle literals captured under DIFF_DIFF_BACKEND=python",
)

FUNCTION_TIER_IF = np.array(
    [
        -1.3770806502333335,
        0.10922482099945141,
        0.43694261678454366,
        -0.9269214384042687,
        0.7731898959810042,
        1.3440297602752902,
        0.6198773966586693,
        -0.43364134433221746,
        2.238379349286304,
        -0.37762629548315796,
        -0.6711431829669507,
        -1.6145482835756453,
        0.3782937194507452,
        0.8142930333269399,
        -0.7355205254870829,
        0.2533172541623486,
    ]
)

ESTIMATOR_TIER_OVERALL_ATT = 4.459287706210213
ESTIMATOR_TIER_OVERALL_ATT_SE = 0.21458964510376213
ESTIMATOR_TIER_OVERALL_ACRT = 1.7652321840166387
# Recaptured via ``estimator_tier_fit()`` when overall ACRT's SE started including
# the sampling variability of the treated dose mix (0.131747670707081 before), and
# when the dose regression's residuals were corrected for leverage (REGISTRY
# ContinuousDiD Note #18; 0.13094949960467742 before). Both overall ACRT values
# recaptured when the curve became that of all treated units (Note #19, issue
# #1307; 1.9764778160087522 and 0.13965072691742983 before).
ESTIMATOR_TIER_OVERALL_ACRT_SE = 0.20996561833002134


def _dr_inf_func(dY, D, X, gamma, ps):
    """The function under oracle: the DRDID panel influence function.

    Commit 1 targeted the pre-lift ``ContinuousDiD._dr_cell_inf_func`` method
    (captured at 4bd5d6b1); this now targets the relocated
    ``_dr_scores.drdid_panel_inf_func`` with the SAME literals.
    """
    from diff_diff._dr_scores import drdid_panel_inf_func

    return drdid_panel_inf_func(dY, D, X, gamma, ps)


class TestDrScoresOracles:
    @requires_python_backend
    def test_inf_func_matches_committed_oracle(self):
        dY, D, X, gamma, ps = function_tier_inputs()
        inf = _dr_inf_func(dY, D, X, gamma, ps)
        np.testing.assert_allclose(inf, FUNCTION_TIER_IF, atol=1e-10, rtol=0)

    @requires_python_backend
    def test_continuous_did_dr_matches_committed_oracle(self):
        res = estimator_tier_fit()
        np.testing.assert_allclose(res.att, ESTIMATOR_TIER_OVERALL_ATT, atol=1e-8, rtol=0)
        np.testing.assert_allclose(res.se, ESTIMATOR_TIER_OVERALL_ATT_SE, atol=1e-8, rtol=0)
        np.testing.assert_allclose(res.overall_acrt, ESTIMATOR_TIER_OVERALL_ACRT, atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            res.overall_acrt_se, ESTIMATOR_TIER_OVERALL_ACRT_SE, atol=1e-8, rtol=0
        )

    def test_inf_func_ordering_contract(self):
        """Consistently permuting all inputs permutes the output identically."""
        dY, D, X, gamma, ps = function_tier_inputs()
        base = _dr_inf_func(dY, D, X, gamma, ps)
        rng = np.random.default_rng(7)
        perm = rng.permutation(len(D))
        permuted = _dr_inf_func(dY[perm], D[perm], X[perm], gamma, ps[perm])
        np.testing.assert_allclose(permuted, base[perm], atol=1e-12, rtol=0)


class TestChangScoreValidation:
    """Both sides of every stated domain raise targeted errors."""

    def _inputs(self, n=20):
        rng = np.random.default_rng(3)
        D = (rng.uniform(size=n) < 0.5).astype(float)
        dY = rng.normal(size=n)
        m_hat = rng.normal(size=n)
        ps = np.clip(rng.uniform(size=n), 0.1, 0.9)
        return dY, D, m_hat, ps

    def test_ps_upper_bound_raises(self):
        from diff_diff._dr_scores import chang_panel_score

        dY, D, m_hat, ps = self._inputs()
        ps[0] = 1.0
        with pytest.raises(ValueError, match=r"ps must lie in \[0, 1\)"):
            chang_panel_score(dY, D, m_hat, ps, 0.5)

    def test_ps_lower_bound_raises(self):
        from diff_diff._dr_scores import chang_panel_score

        dY, D, m_hat, ps = self._inputs()
        ps[0] = -0.01
        with pytest.raises(ValueError, match=r"ps must lie in \[0, 1\)"):
            chang_panel_score(dY, D, m_hat, ps, 0.5)

    def test_drdid_inf_func_validation(self):
        from diff_diff._dr_scores import drdid_panel_inf_func

        dY, D, X, gamma, ps = function_tier_inputs()
        with pytest.raises(ValueError, match="empty"):
            drdid_panel_inf_func(np.empty(0), np.empty(0), np.empty((0, 3)), gamma, np.empty(0))
        with pytest.raises(ValueError, match="both treated and control"):
            drdid_panel_inf_func(dY, np.zeros_like(D), X, gamma, ps)
        with pytest.raises(ValueError, match="columns but gamma"):
            drdid_panel_inf_func(dY, D, X, gamma[:-1], ps)
        with pytest.raises(ValueError, match="row counts"):
            drdid_panel_inf_func(dY, D[:-1], X, gamma, ps)
        bad_ps = ps.copy()
        bad_ps[0] = 1.0
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            drdid_panel_inf_func(dY, D, X, gamma, bad_ps)
        bad_dY = dY.copy()
        bad_dY[0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            drdid_panel_inf_func(bad_dY, D, X, gamma, ps)

    def test_drdid_zero_comparison_mass_raises(self):
        from diff_diff._dr_scores import drdid_panel_inf_func

        dY, D, X, gamma, ps = function_tier_inputs()
        with pytest.raises(ValueError, match="control-odds mass is zero"):
            drdid_panel_inf_func(dY, D, X, gamma, np.zeros_like(ps))

    def test_scalar_input_targeted_error(self):
        from diff_diff._dr_scores import chang_panel_score

        with pytest.raises(ValueError, match="1-dimensional"):
            chang_panel_score(1.0, 1.0, 1.0, 0.5, 0.5)

    def test_empty_inputs_raise(self):
        from diff_diff._dr_scores import chang_panel_score, chang_panel_score_augmented

        empty = np.empty(0)
        with pytest.raises(ValueError, match="empty"):
            chang_panel_score(empty, empty, empty, empty, 0.5)
        with pytest.raises(ValueError, match="empty"):
            chang_panel_score_augmented(empty, empty, 1.0, 0.5)

    @pytest.mark.parametrize("p_hat", [0.0, -0.2, 1.0, 1.5, np.nan])
    def test_p_hat_domain_raises(self, p_hat):
        from diff_diff._dr_scores import chang_panel_score

        dY, D, m_hat, ps = self._inputs()
        with pytest.raises(ValueError, match="p_hat"):
            chang_panel_score(dY, D, m_hat, ps, p_hat)

    def test_non_binary_D_raises(self):
        from diff_diff._dr_scores import chang_panel_score

        dY, D, m_hat, ps = self._inputs()
        D[0] = 2.0
        with pytest.raises(ValueError, match="strictly binary"):
            chang_panel_score(dY, D, m_hat, ps, 0.5)

    def test_shape_mismatch_raises(self):
        from diff_diff._dr_scores import chang_panel_score

        dY, D, m_hat, ps = self._inputs()
        with pytest.raises(ValueError, match="length"):
            chang_panel_score(dY, D, m_hat[:-1], ps, 0.5)

    def test_nonfinite_input_raises(self):
        from diff_diff._dr_scores import chang_panel_score

        dY, D, m_hat, ps = self._inputs()
        dY[0] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            chang_panel_score(dY, D, m_hat, ps, 0.5)

    def test_augmented_validation(self):
        from diff_diff._dr_scores import chang_panel_score_augmented

        summand = np.zeros(4)
        D = np.array([0.0, 1.0, 0.0, 1.0])
        with pytest.raises(ValueError, match="p_hat"):
            chang_panel_score_augmented(summand, D, 1.0, 0.0)
        with pytest.raises(ValueError, match="p_hat"):
            chang_panel_score_augmented(summand, D, 1.0, 1.5)
        with pytest.raises(ValueError, match="theta"):
            chang_panel_score_augmented(summand, D, np.nan, 0.5)
        with pytest.raises(ValueError, match="strictly binary"):
            chang_panel_score_augmented(summand, np.array([0.0, 2.0, 0.0, 1.0]), 1.0, 0.5)
        with pytest.raises(ValueError, match="length"):
            chang_panel_score_augmented(summand[:-1], D, 1.0, 0.5)


class TestChangRCSScoreValidation:
    """Both sides of every stated Case 2 domain raise targeted errors."""

    def _inputs(self, n=24):
        rng = np.random.default_rng(5)
        y = rng.normal(size=n)
        D = (rng.uniform(size=n) < 0.5).astype(float)
        T = (rng.uniform(size=n) < 0.5).astype(float)
        m2_hat = rng.normal(size=n)
        ps = np.clip(rng.uniform(size=n), 0.1, 0.9)
        return y, D, T, m2_hat, ps

    def test_ps_bounds_raise(self):
        from diff_diff._dr_scores import chang_rcs_score

        y, D, T, m2, ps = self._inputs()
        for bad in (1.0, -0.01):
            p = ps.copy()
            p[0] = bad
            with pytest.raises(ValueError, match=r"ps must lie in \[0, 1\)"):
                chang_rcs_score(y, D, T, m2, p, 0.5, 0.5)

    @pytest.mark.parametrize("lam_hat", [0.0, 1.0, -0.2, 1.5, np.nan])
    def test_lam_hat_domain_raises(self, lam_hat):
        from diff_diff._dr_scores import chang_rcs_score

        y, D, T, m2, ps = self._inputs()
        with pytest.raises(ValueError, match="lam_hat"):
            chang_rcs_score(y, D, T, m2, ps, 0.5, lam_hat)

    @pytest.mark.parametrize("p_hat", [0.0, 1.0, np.nan])
    def test_p_hat_domain_raises(self, p_hat):
        from diff_diff._dr_scores import chang_rcs_score

        y, D, T, m2, ps = self._inputs()
        with pytest.raises(ValueError, match="p_hat"):
            chang_rcs_score(y, D, T, m2, ps, p_hat, 0.5)

    def test_non_binary_T_raises(self):
        from diff_diff._dr_scores import chang_rcs_score

        y, D, T, m2, ps = self._inputs()
        T[0] = 0.5
        with pytest.raises(ValueError, match="T must be strictly binary"):
            chang_rcs_score(y, D, T, m2, ps, 0.5, 0.5)

    def test_non_binary_D_raises(self):
        from diff_diff._dr_scores import chang_rcs_score

        y, D, T, m2, ps = self._inputs()
        D[0] = 2.0
        with pytest.raises(ValueError, match="D must be strictly binary"):
            chang_rcs_score(y, D, T, m2, ps, 0.5, 0.5)

    def test_shape_empty_scalar_nonfinite_raise(self):
        from diff_diff._dr_scores import chang_rcs_score

        y, D, T, m2, ps = self._inputs()
        with pytest.raises(ValueError, match="length"):
            chang_rcs_score(y, D, T, m2[:-1], ps, 0.5, 0.5)
        empty = np.empty(0)
        with pytest.raises(ValueError, match="empty"):
            chang_rcs_score(empty, empty, empty, empty, empty, 0.5, 0.5)
        with pytest.raises(ValueError, match="1-dimensional"):
            chang_rcs_score(1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5)
        y_bad = y.copy()
        y_bad[0] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            chang_rcs_score(y_bad, D, T, m2, ps, 0.5, 0.5)

    def test_lambda_slope_shares_validator(self):
        from diff_diff._dr_scores import chang_rcs_lambda_slope

        y, D, T, m2, ps = self._inputs()
        with pytest.raises(ValueError, match="lam_hat"):
            chang_rcs_lambda_slope(y, D, T, m2, ps, 0.5, 1.0)

    def test_augmented_validation(self):
        from diff_diff._dr_scores import chang_rcs_score_augmented

        y, D, T, m2, ps = self._inputs(n=6)
        summand = np.zeros(6)
        with pytest.raises(ValueError, match="lam_hat"):
            chang_rcs_score_augmented(summand, D, T, y, m2, ps, 1.0, 0.5, 0.0)
        with pytest.raises(ValueError, match="theta"):
            chang_rcs_score_augmented(summand, D, T, y, m2, ps, np.nan, 0.5, 0.5)
        with pytest.raises(ValueError, match="summand contains non-finite"):
            bad = summand.copy()
            bad[0] = np.nan
            chang_rcs_score_augmented(bad, D, T, y, m2, ps, 1.0, 0.5, 0.5)
        with pytest.raises(ValueError, match="summand has length"):
            chang_rcs_score_augmented(summand[:-1], D, T, y, m2, ps, 1.0, 0.5, 0.5)
        with pytest.raises(ValueError, match="T must be strictly binary"):
            T_bad = T.copy()
            T_bad[0] = 3.0
            chang_rcs_score_augmented(summand, D, T_bad, y, m2, ps, 1.0, 0.5, 0.5)

    def test_internal_with_slope_variant_matches_public_pair(self):
        """The single-pass internal variant equals the two public calls exactly."""
        from diff_diff._dr_scores import (
            _chang_rcs_score_augmented_with_slope,
            chang_rcs_lambda_slope,
            chang_rcs_score,
            chang_rcs_score_augmented,
        )

        y, D, T, m2, ps = self._inputs()
        p_hat, lam_hat = 0.5, 0.45
        summand = chang_rcs_score(y, D, T, m2, ps, p_hat, lam_hat)
        theta = float(np.mean(summand))
        psi_bar, g2_lambda = _chang_rcs_score_augmented_with_slope(
            summand, D, T, y, m2, ps, theta, p_hat, lam_hat
        )
        np.testing.assert_array_equal(
            psi_bar, chang_rcs_score_augmented(summand, D, T, y, m2, ps, theta, p_hat, lam_hat)
        )
        assert g2_lambda == chang_rcs_lambda_slope(y, D, T, m2, ps, p_hat, lam_hat)


class TestChangRCSSlopeWeights:
    """Survey weights on the lambda-slope family (DMLDiD survey support)."""

    def _inputs(self, n=24):
        rng = np.random.default_rng(5)
        y = rng.normal(size=n)
        D = (rng.uniform(size=n) < 0.5).astype(float)
        T = (rng.uniform(size=n) < 0.5).astype(float)
        m2_hat = rng.normal(size=n)
        ps = np.clip(rng.uniform(size=n), 0.1, 0.9)
        return y, D, T, m2_hat, ps

    def test_uniform_weights_match_unweighted_exactly(self):
        from diff_diff._dr_scores import chang_rcs_lambda_slope

        y, D, T, m2, ps = self._inputs()
        base = chang_rcs_lambda_slope(y, D, T, m2, ps, 0.5, 0.45)
        weighted = chang_rcs_lambda_slope(y, D, T, m2, ps, 0.5, 0.45, weights=np.ones(len(y)))
        # np.average with uniform weights is not guaranteed bit-identical to
        # np.mean, but must agree to float64 roundoff.
        np.testing.assert_allclose(weighted, base, rtol=1e-14)

    def test_weighted_slope_equals_weighted_mean_of_terms(self):
        from diff_diff._dr_scores import chang_rcs_lambda_slope

        y, D, T, m2, ps = self._inputs()
        rng = np.random.default_rng(9)
        w = rng.uniform(0.5, 2.0, size=len(y))
        p_hat, lam_hat = 0.5, 0.45
        odds = (D - ps) / (1.0 - ps)
        term1 = (
            -((1.0 - 2.0 * lam_hat) / (lam_hat**2 * (1.0 - lam_hat) ** 2))
            * (odds / p_hat)
            * ((T - lam_hat) * y - m2)
        )
        term2 = -(y / (p_hat * lam_hat * (1.0 - lam_hat))) * odds
        expected = float(np.average(term1 + term2, weights=w))
        got = chang_rcs_lambda_slope(y, D, T, m2, ps, p_hat, lam_hat, weights=w)
        np.testing.assert_allclose(got, expected, rtol=1e-14)

    def test_weighted_slope_finite_difference_identity(self):
        # The slope is d/d(lambda) of the WEIGHTED mean of psi_2 evaluated at
        # the plug-ins: central finite difference on the weighted score mean.
        from diff_diff._dr_scores import chang_rcs_lambda_slope, chang_rcs_score

        y, D, T, m2, ps = self._inputs()
        rng = np.random.default_rng(11)
        w = rng.uniform(0.5, 2.0, size=len(y))
        p_hat, lam_hat, eps = 0.5, 0.45, 1e-6
        up = np.average(chang_rcs_score(y, D, T, m2, ps, p_hat, lam_hat + eps), weights=w)
        dn = np.average(chang_rcs_score(y, D, T, m2, ps, p_hat, lam_hat - eps), weights=w)
        fd = (up - dn) / (2 * eps)
        got = chang_rcs_lambda_slope(y, D, T, m2, ps, p_hat, lam_hat, weights=w)
        np.testing.assert_allclose(got, fd, rtol=1e-5)

    @pytest.mark.parametrize(
        "bad_weights, match",
        [
            (np.ones((4, 6)), "1-dimensional"),
            (np.ones(5), "length"),
            (np.array([1.0, np.nan] + [1.0] * 22), "non-finite"),
            (np.array([-1.0] + [1.0] * 23), "non-negative"),
            (np.zeros(24), "positive sum"),
        ],
    )
    def test_weight_validation_rejections_public(self, bad_weights, match):
        from diff_diff._dr_scores import chang_rcs_lambda_slope

        y, D, T, m2, ps = self._inputs()
        with pytest.raises(ValueError, match=match):
            chang_rcs_lambda_slope(y, D, T, m2, ps, 0.5, 0.45, weights=bad_weights)

    @pytest.mark.parametrize(
        "bad_weights, match",
        [
            (np.ones((4, 6)), "1-dimensional"),
            (np.ones(5), "length"),
            (np.array([1.0, np.inf] + [1.0] * 22), "non-finite"),
            (np.array([-1.0] + [1.0] * 23), "non-negative"),
            (np.zeros(24), "positive sum"),
        ],
    )
    def test_weight_validation_rejections_internal_entry(self, bad_weights, match):
        # The DMLDiD RCS cell calls the internal _with_slope entry directly,
        # so its weight validation must hold there too, not only on the
        # public wrappers.
        from diff_diff._dr_scores import _chang_rcs_score_augmented_with_slope

        y, D, T, m2, ps = self._inputs()
        summand = np.zeros(len(y))
        with pytest.raises(ValueError, match=match):
            _chang_rcs_score_augmented_with_slope(
                summand, D, T, y, m2, ps, 0.0, 0.5, 0.45, weights=bad_weights
            )

    def test_weighted_augmented_matches_public_pair(self):
        from diff_diff._dr_scores import (
            _chang_rcs_score_augmented_with_slope,
            chang_rcs_lambda_slope,
            chang_rcs_score,
            chang_rcs_score_augmented,
        )

        y, D, T, m2, ps = self._inputs()
        rng = np.random.default_rng(13)
        w = rng.uniform(0.5, 2.0, size=len(y))
        p_hat, lam_hat = 0.5, 0.45
        summand = chang_rcs_score(y, D, T, m2, ps, p_hat, lam_hat)
        theta = float(np.average(summand, weights=w))
        psi_bar, g2 = _chang_rcs_score_augmented_with_slope(
            summand, D, T, y, m2, ps, theta, p_hat, lam_hat, weights=w
        )
        np.testing.assert_array_equal(
            psi_bar,
            chang_rcs_score_augmented(summand, D, T, y, m2, ps, theta, p_hat, lam_hat, weights=w),
        )
        assert g2 == chang_rcs_lambda_slope(y, D, T, m2, ps, p_hat, lam_hat, weights=w)


def _score_inputs(seed=0, n=80):
    rng = np.random.default_rng(seed)
    D = (np.arange(n) < 30).astype(float)
    z, u = rng.normal(size=n), rng.normal(size=n)
    dY = rng.normal(size=n) + z
    index = 0.3 * z - 0.2 * u
    ps = 1.0 / (1.0 + np.exp(-index))
    return dY, D, z, u, ps


def test_first_stage_terms_survive_near_collinearity():
    """An exact change of basis with a nearly collinear pair (singular-value
    ratio about 1e-6, below the old rank-guarded cutoff) leaves the influence
    function unchanged."""
    dY, D, z, u, ps = _score_inputs()
    one = np.ones_like(z)
    X = np.column_stack([one, z, u])
    gamma = np.linalg.lstsq(X[D == 0], dY[D == 0], rcond=None)[0]
    s = 2.0**-20
    X_near = np.column_stack([one, z, z + s * u])
    gamma_near = np.array([gamma[0], gamma[1] - gamma[2] / s, gamma[2] / s])
    np.testing.assert_allclose(
        _dr_inf_func(dY, D, X_near, gamma_near, ps),
        _dr_inf_func(dY, D, X, gamma, ps),
        atol=1e-7,
    )


def test_kept_masks_drop_the_columns_a_fit_dropped():
    """A column both fits dropped contributes nothing, whatever it holds."""
    from diff_diff._dr_scores import drdid_panel_inf_func

    dY, D, z, u, ps = _score_inputs()
    X = np.column_stack([np.ones_like(z), z])
    gamma = np.linalg.lstsq(X[D == 0], dY[D == 0], rcond=None)[0]
    kept = np.array([True, True, False])
    got = drdid_panel_inf_func(
        dY, D, np.column_stack([X, u]), np.r_[gamma, 0.0], ps, or_kept=kept, ps_kept=kept
    )
    np.testing.assert_allclose(got, _dr_inf_func(dY, D, X, gamma, ps), atol=1e-12)


@pytest.mark.parametrize("name", ["or_kept", "ps_kept"])
@pytest.mark.parametrize("mask", [np.array([True]), np.array([1, 1])])
def test_kept_masks_are_validated(name, mask):
    from diff_diff._dr_scores import drdid_panel_inf_func

    dY, D, z, _, ps = _score_inputs()
    X = np.column_stack([np.ones_like(z), z])
    with pytest.raises(ValueError, match=f"{name} must be a boolean mask"):
        drdid_panel_inf_func(dY, D, X, np.zeros(2), ps, **{name: mask})


def test_ps_fit_is_validated():
    from diff_diff._dr_scores import drdid_panel_inf_func

    dY, D, z, _, ps = _score_inputs()
    X = np.column_stack([np.ones_like(z), z])
    for bad in (ps[:-1], np.full_like(ps, 1.5), np.full_like(ps, np.nan)):
        with pytest.raises(ValueError, match="ps_fit must hold one probability"):
            drdid_panel_inf_func(dY, D, X, np.zeros(2), ps, ps_fit=bad)


def _first_stage_design(separation, n=60):
    """Orthonormal directions with a known smallest singular value, and weights with zeros."""
    rng = np.random.default_rng(4)
    z, e = rng.normal(size=(2, n))
    X = np.column_stack([np.ones(n), z, z + separation * e])
    w = rng.uniform(0.5, 2.0, n)
    w[::7] = 0.0
    return X, w


def _qr_score(X, w):
    """x_i' (X'WX)^-1 from a QR decomposition of W^(1/2) X."""
    r = np.linalg.qr(np.sqrt(w)[:, None] * X, mode="r")
    score = np.linalg.solve(r, np.linalg.solve(r.T, X.T)).T
    return np.where(w[:, None] > 0, score, 0.0)


@pytest.mark.parametrize("separation", [1.0, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5])
def test_first_stage_score_matches_qr_on_both_paths(separation):
    """The Gram path ends at a singular-value ratio of 1e-4, the SVD path follows."""
    from diff_diff._dr_scores import first_stage_score

    X, w = _first_stage_design(separation)
    tracker = []
    score = first_stage_score(X, w, np.ones(3, bool), 1e-7, tracker)
    # Several gradients at once; the error grows with the condition number.
    gradients = np.random.default_rng(1).normal(size=(3, 2))
    got, expected = score @ gradients, _qr_score(X, w) @ gradients
    np.testing.assert_allclose(got, expected, atol=1e-7 * np.abs(expected).max())
    assert np.all(score[w == 0] == 0)
    assert tracker == []


def test_first_stage_score_dropped_column_and_direction():
    from diff_diff._dr_scores import first_stage_score

    X, w = _first_stage_design(1.0)
    kept = np.array([True, True, False])
    tracker = []
    score = first_stage_score(X, w, kept, 1e-7, tracker)
    np.testing.assert_allclose(score[:, :2], _qr_score(X[:, :2], w), atol=1e-12)
    assert np.all(score[:, 2] == 0) and len(tracker) == 1

    # Every column kept, one direction below the cutoff: the score of the other two.
    X, w = _first_stage_design(1e-9)
    tracker = []
    score = first_stage_score(X, w, np.ones(3, bool), 1e-7, tracker)
    fitted = np.sum(score * X, axis=1) * w
    expected = np.sum(_qr_score(X[:, :2], w) * X[:, :2], axis=1) * w
    np.testing.assert_allclose(fitted, expected, atol=1e-7)
    assert len(tracker) == 1 and tracker[0] > 1e14


def test_first_stage_score_without_weights_is_nan():
    from diff_diff._dr_scores import first_stage_score

    X, w = _first_stage_design(1.0)
    assert np.all(np.isnan(first_stage_score(X, 0.0 * w, np.ones(3, bool), 1e-7)))


def test_odds_move_only_where_clipping_changed_nothing():
    from diff_diff._dr_scores import odds_move

    fitted = np.array([0.0, 0.05, 0.1, 0.1 * (1 + 1e-13), 0.5, 0.9, 0.95, 1.0])
    moves = odds_move(np.clip(fitted, 0.1, 0.9), fitted)
    np.testing.assert_array_equal(moves, [0, 0, 1, 1, 1, 1, 0, 0])
    # Near 1 the odds differ although the probabilities barely do.
    near = np.array([1 - 3e-10])
    np.testing.assert_array_equal(odds_move(np.clip(near, 1e-9, 1 - 1e-9), near), [0])


def test_logit_working_weights_use_the_solver_floor():
    from diff_diff._dr_scores import logit_working_weights

    w = logit_working_weights(np.array([0.0, 0.2, 1.0]))
    np.testing.assert_allclose(w, [1e-10, 0.16, 1e-10], rtol=1e-6)
