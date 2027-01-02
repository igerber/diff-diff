"""EfficientDiD methodology test file — Chen, Sant'Anna & Xie (2025) walkthrough.

Companion to ``tests/test_efficient_did.py`` (API/unit surface) and
``tests/test_efficient_did_validation.py`` (HRS Table 6 + Compustat MC anchors):
this file validates the EfficientDiD *math* against the specific paper
equations/theorems, with paper-equation-numbered assertions. Mirrors the
structure of ``tests/test_methodology_power.py``.

Paper: Chen, X., Sant'Anna, P. H. C., & Xie, H. (2025). *Efficient
Difference-in-Differences and Event Study Estimators.* arXiv:2506.17729v1.
Paper review on file: ``docs/methodology/papers/chen-santanna-xie-2025-review.md``.

Decision pinned in PR-B (the source-validation pass):

- **D1 (sieve outcome regression):** the covariate doubly-robust path estimates
  the outcome regression ``m_hat(X)`` with a polynomial sieve (AIC/BIC order
  selection), matching the paper's flexible-nuisance specification (Section 4).
  Together with the sieve propensity ratio (Eq 4.1-4.2) and kernel-smoothed
  ``Omega*(X)`` this lets the covariate path attain the semiparametric efficiency
  bound under the paper's regularity conditions; it ELIMINATES the prior
  linear-OLS working-model deviation. Degree 1 reproduces the previous linear OLS
  up to floating point. ``TestCovariateSieveOutcomeRegression`` pins it.

Class structure (Verified Components):

- ``TestEfficientWeights`` — inverse-covariance optimal weights
  ``w = 1' Omega*^-1 / (1' Omega*^-1 1)`` (Eq 3.5 single-date / Eq 3.13 staggered),
  the min-variance property, and the legacy singular-``Omega*`` pseudoinverse
  path (``omega_ridge=0``; the helpers default to it).
- ``TestOmegaRidgeWeights`` / ``TestNoCovOmegaGram`` / ``TestKernelCovBatch`` —
  the v3.7 ridge-regularized inversion and the GEMM/Gram twins of the omega
  constructions (see the Omega* ridge Note in REGISTRY.md).
- ``TestGeneratedOutcomeNoCov`` — the no-covariate generated outcome (Eq 3.9): the
  ``g'=g`` same-cohort pair telescopes to the per-baseline DiD
  ``E[Y_t-Y_tpre|g] - E[Y_t-Y_tpre|inf]`` (Eq 3.3); a ``g'=inf`` pair telescopes
  to the period-1 long-difference whatever its ``t_pre``, which is why PT-All
  stacks exactly one of them, ``(inf, period_1)``.
- ``TestNeverTreatedMoment`` / ``TestHausmanCalibration`` — the single
  never-treated moment: ``Omega*`` equals the covariance of each group's complete
  score vector, the efficient weights on a long and a short DiD are one half each,
  and the Hausman pretest has its nominal size.
- ``TestNoCovariateClosedForm`` — Section 4.1 / Eq 3.13: the fitted efficient
  ``ATT(g,t)`` equals ``weights @ generated_outcomes`` rebuilt independently from
  the within-group sample means/covariances.
- ``TestPTPostReducesToCS`` — Corollary 3.1 / 3.2: under PT-Post EfficientDiD is
  just-identified (single never-treated, ``g-1`` baseline) and reduces to the
  standard single-baseline Callaway-Sant'Anna ``ATT(g,t)``.
- ``TestAnalyticalSE`` — Theorem 4.1: the analytical SE equals
  ``sqrt(mean(EIF^2)/n)``.
- ``TestHausmanStatistic`` — Theorem A.1 (Eq A.2): ``H = delta' V^+ delta`` for a
  given variance ``V`` of the contrast; well-conditioned ``V`` gives ``df = |E|``,
  a rank-deficient ``V`` gives ``df = effective_rank < |E|``, a negative-definite
  ``V`` gives no statistic, and the end-to-end pretest is internally consistent.
- ``TestHausmanCalibration`` — the pretest's ``V`` is the covariance of the paired
  influence-function differences: equal to Theorem A.1's difference of variances
  when the weights are the efficient ones, and still the variance of the contrast
  when the ridge, clustering or a small sample make them inexact.
- ``TestCovariateSieveOutcomeRegression`` — D1: the sieve recovers a nonlinear-in-X
  conditional mean (selects ``K >= 2``), reproduces linear OLS on linear data
  (``K = 1``), and the growing sieve is more accurate than degree-1-capped
  sieves when the nuisances are nonlinear.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, EfficientDiD
from diff_diff.efficient_did import _hausman_quadratic_form, _hausman_untestable_contrast
from diff_diff.efficient_did_covariates import (
    _silverman_bandwidth,
    compute_per_unit_weights,
    estimate_inverse_propensity_sieve,
    estimate_outcome_regression,
    estimate_propensity_ratio_sieve,
)
from diff_diff.efficient_did_weights import (
    LeaveOutScores,
    compute_efficient_weights,
    compute_generated_outcomes_nocov,
    compute_omega_star_nocov,
    enumerate_valid_triples,
    weights_undefined,
)
from diff_diff.survey import SurveyDesign
from diff_diff.utils import rounding_screen_off

# =============================================================================
# Helpers
# =============================================================================


def _staggered_panel(
    groups=(2, 3), n_per_group=120, n_control=120, n_periods=4, effect=2.0, sigma=0.4, seed=42
):
    """Balanced staggered panel with parallel trends (PT-All holds)."""
    rng = np.random.default_rng(seed)
    n_units = n_per_group * len(groups) + n_control
    ft = np.full(n_units, np.inf)
    for j, g in enumerate(groups):
        ft[j * n_per_group : (j + 1) * n_per_group] = g
    units = np.repeat(np.arange(n_units), n_periods)
    times = np.tile(np.arange(1, n_periods + 1), n_units)
    ft_col = np.repeat(ft, n_periods)
    unit_fe = np.repeat(rng.normal(0, 1, n_units), n_periods)
    time_fe = np.tile(np.arange(1, n_periods + 1) * 0.3, n_units)
    tau = np.where((ft_col < np.inf) & (times >= ft_col), effect, 0.0)
    y = unit_fe + time_fe + tau + rng.normal(0, sigma, len(units))
    return pd.DataFrame({"unit": units, "time": times, "first_treat": ft_col, "y": y})


def _single_date_panel(
    n_treated=150, n_control=150, n_periods=3, treat_period=2, effect=2.0, sigma=0.4, seed=7
):
    """Two-group single-treatment-date panel (G in {treat_period, inf})."""
    rng = np.random.default_rng(seed)
    n_units = n_treated + n_control
    ft = np.full(n_units, np.inf)
    ft[:n_treated] = treat_period
    units = np.repeat(np.arange(n_units), n_periods)
    times = np.tile(np.arange(1, n_periods + 1), n_units)
    ft_col = np.repeat(ft, n_periods)
    unit_fe = np.repeat(rng.normal(0, 1, n_units), n_periods)
    time_fe = np.tile(np.arange(1, n_periods + 1) * 0.5, n_units)
    tau = np.where((ft_col < np.inf) & (times >= ft_col), effect, 0.0)
    y = unit_fe + time_fe + tau + rng.normal(0, sigma, len(units))
    return pd.DataFrame({"unit": units, "time": times, "first_treat": ft_col, "y": y})


def _pivot_nocov(df):
    """Rebuild the no-covariate pivoted structures the fit derives internally.

    Means/covariances are permutation-invariant, so this reproduces the exact
    ``Omega*`` / generated outcomes regardless of internal unit ordering.
    """
    units = np.sort(df["unit"].unique())
    times = np.sort(df["time"].unique())
    period_to_col = {float(t): i for i, t in enumerate(times)}
    wide = df.pivot(index="unit", columns="time", values="y").loc[units, times].to_numpy()
    ft = df.groupby("unit")["first_treat"].first().loc[units].to_numpy(dtype=float)
    n = len(units)
    treatment_groups = sorted({float(g) for g in ft if np.isfinite(g)})
    cohort_masks = {float(g): (ft == g) for g in treatment_groups}
    never_treated_mask = ~np.isfinite(ft)
    cohort_fractions = {float(g): float((ft == g).sum()) / n for g in treatment_groups}
    cohort_fractions[np.inf] = float(never_treated_mask.sum()) / n
    return {
        "wide": wide,
        "period_to_col": period_to_col,
        "period_1_col": period_to_col[float(times[0])],
        "period_1": float(times[0]),
        "cohort_masks": cohort_masks,
        "never_treated_mask": never_treated_mask,
        "cohort_fractions": cohort_fractions,
        "time_periods": [float(t) for t in times],
        "treatment_groups": treatment_groups,
    }


def _cs_effect(cs_result, g, t):
    for (gg, tt), info in cs_result.group_time_effects.items():
        if int(gg) == int(g) and int(tt) == int(t):
            return info["effect"]
    return None


def _delta_y_arrays(n, x1, dy):
    """Pack a single-group outcome-change problem for estimate_outcome_regression.

    Returns (outcome_wide[n,2] with col0=Y_tpre=0, col1=Y_t=dy), covariate matrix
    [n,1]=x1, and an all-True group mask.
    """
    ow = np.column_stack([np.zeros(n), dy])
    return ow, x1.reshape(-1, 1), np.ones(n, dtype=bool)


# =============================================================================
# Eq 3.5 / 3.13 — inverse-covariance optimal weights
# =============================================================================


class TestEfficientWeights:
    """Optimal weights ``w = 1' Omega*^-1 / (1' Omega*^-1 1)`` (Eq 3.5 / 3.13)."""

    def test_inverse_covariance_weights_hand_computed(self):
        omega = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 3.0]])
        w, used_pinv, _ = compute_efficient_weights(omega)
        inv = np.linalg.inv(omega)
        ones = np.ones(3)
        expected = (ones @ inv) / (ones @ inv @ ones)
        assert not used_pinv
        np.testing.assert_allclose(w, expected, atol=1e-10)
        assert abs(w.sum() - 1.0) < 1e-12

    def test_weights_are_minimum_variance(self):
        """The inverse-covariance weights minimize ``v' Omega v`` over ``1'v = 1``
        (the semiparametric-efficiency property of Theorem 3.1/3.2)."""
        omega = np.array([[1.0, 0.3], [0.3, 2.0]])
        w, _, _ = compute_efficient_weights(omega)
        var_w = float(w @ omega @ w)
        rng = np.random.default_rng(0)
        for _ in range(500):
            a = rng.uniform(-1.0, 2.0)
            v = np.array([a, 1.0 - a])
            assert v @ omega @ v >= var_w - 1e-12

    def test_singular_omega_uses_pseudoinverse(self):
        """Two identical rows -> singular Omega* -> pinv path; weights still sum to 1."""
        omega = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w, used_pinv, _ = compute_efficient_weights(omega)
        assert used_pinv
        assert abs(w.sum() - 1.0) < 1e-8


class TestOmegaRidgeWeights:
    """Ridge-regularized weights ``(Omega + lam*max(trace/H,0)*I)^-1 1``
    (normalized) - the v3.7 stabilization of the Eq 3.5/3.13 inversion on
    numerically singular Omega*. omega_ridge=0 preserves the legacy path
    exactly; see REGISTRY.md."""

    def test_global_weights_hand_computed(self):
        omega = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 3.0]])
        lam = 1e-3
        w, used_pinv, _ = compute_efficient_weights(omega, omega_ridge=lam)
        scale = np.trace(omega) / 3.0
        num = np.linalg.solve(omega + lam * scale * np.eye(3), np.ones(3))
        expected = num / num.sum()
        assert not used_pinv
        np.testing.assert_allclose(w, expected, atol=1e-12)
        assert abs(w.sum() - 1.0) < 1e-12

    def test_per_unit_weights_hand_computed(self):
        from diff_diff.efficient_did_covariates import compute_per_unit_weights

        base = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 3.0]])
        stack = np.stack([base, 2.0 * base])
        lam = 1e-3
        w = compute_per_unit_weights(stack, omega_ridge=lam)
        for i in range(2):
            scale = np.trace(stack[i]) / 3.0
            num = np.linalg.solve(stack[i] + lam * scale * np.eye(3), np.ones(3))
            np.testing.assert_allclose(w[i], num / num.sum(), atol=1e-12)
        # trace-relative ridge is scale-equivariant: same weights for c*Omega
        np.testing.assert_allclose(w[0], w[1], atol=1e-12)

    def test_zero_matrix_and_indefinite_zero_trace_fall_back_to_uniform(self):
        from diff_diff.efficient_did_covariates import compute_per_unit_weights

        zero = np.zeros((2, 2))
        # Indefinite with zero trace: scale clamps to 0 (no negative ridge)
        # and 1'A^-1 1 = 0 exactly -> den guard -> uniform.
        indefinite = np.array([[1.0, 0.0], [0.0, -1.0]])
        spd = np.array([[1.0, 0.2], [0.2, 2.0]])
        stack = np.stack([zero, indefinite, spd])
        w = compute_per_unit_weights(stack, omega_ridge=1e-6)
        np.testing.assert_allclose(w[0], [0.5, 0.5], atol=1e-15)
        np.testing.assert_allclose(w[1], [0.5, 0.5], atol=1e-15)
        assert abs(w[2].sum() - 1.0) < 1e-12
        assert not np.allclose(w[2], [0.5, 0.5])

    def test_dose_response_larger_lambda_pushes_toward_uniform(self):
        omega = np.array([[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 25.0]])
        uniform = np.ones(3) / 3.0
        dist = []
        for lam in (1e-8, 1e-2, 1e2, 1e6):
            w, _, _ = compute_efficient_weights(omega, omega_ridge=lam)
            dist.append(float(np.linalg.norm(w - uniform)))
        assert dist == sorted(dist, reverse=True), dist
        assert dist[-1] < 1e-4  # huge ridge ~ uniform

    def test_lam_zero_is_exact_legacy(self):
        omega = np.array([[2.0, 0.5], [0.5, 1.0]])
        w_legacy, p1, c1 = compute_efficient_weights(omega)
        w_zero, p2, c2 = compute_efficient_weights(omega, omega_ridge=0.0)
        assert np.array_equal(w_legacy, w_zero)
        assert (p1, c1) == (p2, c2)

    def test_ridge_weights_remain_minimum_variance_up_to_lambda(self):
        """For small lam on a well-conditioned Omega, ridge weights stay
        within O(lam) of the exact minimum-variance solution."""
        omega = np.array([[1.0, 0.3], [0.3, 2.0]])
        w_exact, _, _ = compute_efficient_weights(omega)
        w_ridge, _, _ = compute_efficient_weights(omega, omega_ridge=1e-8)
        np.testing.assert_allclose(w_ridge, w_exact, atol=1e-6)


class TestNoCovOmegaGram:
    """Gram/GEMM twin of compute_omega_star_nocov (v3.7 ridge path): exact
    five-term + guard-semantics parity with the _sample_cov loop, including
    the n<2 group, sum(w)<=1 group, and zero-fraction-cohort guards."""

    @staticmethod
    def _fixture(
        n_per_cohort=(30, 25, 1),
        n_control=20,
        n_periods=6,
        seed=8,
        weighted=False,
        control_weight_total=None,
        extra_never_treated_pairs=False,
    ):
        """Wide-outcome fixture with cohorts at g=3,4 and a 1-UNIT cohort at
        g=5 (exercises the n<2 covariance guard).

        ``extra_never_treated_pairs`` appends never-treated pairs at baselines
        other than period_1. Production never emits them (PT-All stacks one
        never-treated moment), but the builders are general-purpose and their
        loop/Gram parity on the Term 2 / Term 5 never-treated tables is only
        exercised by such pairs."""
        from diff_diff.efficient_did_weights import enumerate_valid_triples

        rng = np.random.default_rng(seed)
        groups = [3.0, 4.0, 5.0]
        sizes = list(n_per_cohort) + [n_control]
        n_units = sum(sizes)
        wide = rng.normal(0, 1.0, (n_units, n_periods))
        cohorts = np.concatenate(
            [np.full(s, g) for s, g in zip(n_per_cohort, groups)] + [np.full(n_control, np.inf)]
        )
        cohort_masks = {g: cohorts == g for g in groups}
        never_mask = np.isinf(cohorts)
        cohort_masks[np.inf] = never_mask
        time_periods = [float(p) for p in range(1, n_periods + 1)]
        period_to_col = {p: i for i, p in enumerate(time_periods)}
        weights = None
        if weighted:
            weights = np.exp(rng.normal(0, 0.5, n_units))
            if control_weight_total is not None:
                w_ctrl = weights[never_mask]
                weights[never_mask] = w_ctrl * (control_weight_total / w_ctrl.sum())
        if weights is not None:
            total = weights.sum()
            fractions = {g: float(weights[cohort_masks[g]].sum()) / total for g in groups}
            fractions[np.inf] = float(weights[never_mask].sum()) / total
        else:
            fractions = {g: float(cohort_masks[g].sum()) / n_units for g in groups}
            fractions[np.inf] = float(never_mask.sum()) / n_units
        pairs = enumerate_valid_triples(3.0, groups, time_periods, 1.0, "all")
        if extra_never_treated_pairs:
            pairs = pairs + [(np.inf, 2.0), (np.inf, 4.0)]
        return dict(
            wide=wide,
            cohort_masks=cohort_masks,
            never_mask=never_mask,
            period_to_col=period_to_col,
            fractions=fractions,
            pairs=pairs,
            weights=weights,
        )

    def _compare(self, fx, target_g=3.0, target_t=4.0, rtol=1e-12, atol=1e-13):
        from diff_diff.efficient_did_weights import (
            _omega_star_nocov_gram,
            compute_omega_star_nocov,
        )

        kwargs = dict(
            target_g=target_g,
            target_t=target_t,
            valid_pairs=fx["pairs"],
            outcome_wide=fx["wide"],
            cohort_masks=fx["cohort_masks"],
            never_treated_mask=fx["never_mask"],
            period_to_col=fx["period_to_col"],
            period_1_col=0,
            cohort_fractions=fx["fractions"],
            unit_weights=fx["weights"],
        )
        legacy = compute_omega_star_nocov(**kwargs)
        gram = _omega_star_nocov_gram(**kwargs)
        assert gram.shape == legacy.shape
        np.testing.assert_allclose(gram, legacy, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("extra", [False, True])
    def test_matches_loop_incl_one_unit_cohort(self, weighted, extra):
        # includes a 1-unit cohort (g=5) in the pair set -> n<2 guard parity
        fx = self._fixture(weighted=weighted, extra_never_treated_pairs=extra)
        assert any(gp == 5.0 for gp, _ in fx["pairs"])
        assert sum(np.isinf(gp) for gp, _ in fx["pairs"]) == (3 if extra else 1)
        self._compare(fx)

    def test_sub_unit_total_weight_group_guard(self):
        # never-treated total survey weight <= 1 -> weighted Bessel guard
        # (sum_w - 1 <= 0) returns 0.0 in _sample_cov; the batch must agree
        fx = self._fixture(weighted=True, control_weight_total=0.9)
        self._compare(fx)

    def test_empty_pairs_shape_contract(self):
        from diff_diff.efficient_did_weights import _omega_star_nocov_gram

        fx = self._fixture()
        out = _omega_star_nocov_gram(
            target_g=3.0,
            target_t=4.0,
            valid_pairs=[],
            outcome_wide=fx["wide"],
            cohort_masks=fx["cohort_masks"],
            never_treated_mask=fx["never_mask"],
            period_to_col=fx["period_to_col"],
            period_1_col=0,
            cohort_fractions=fx["fractions"],
        )
        assert out.shape == (0, 0)

    def test_fit_level_twin(self):
        """Default-ridge nocov fit routed through the Gram omega matches the
        same fit forced onto the legacy loop omega at rel 1e-10."""
        import diff_diff.efficient_did as ed_mod
        from diff_diff.efficient_did_weights import compute_omega_star_nocov

        rng = np.random.default_rng(21)
        n_units, n_periods = 240, 7
        ft = np.full(n_units, np.inf)
        ft[:80] = 3
        ft[80:150] = 5
        y = rng.normal(0, 1, (n_units, n_periods))
        y += 2.0 * ((ft[:, None] < np.inf) & (np.arange(1, n_periods + 1)[None] >= ft[:, None]))
        df = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(n_units), n_periods),
                "time": np.tile(np.arange(1, n_periods + 1), n_units),
                "first_treat": np.repeat(ft, n_periods),
                "y": y.ravel(),
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_gram = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        orig = ed_mod._omega_star_nocov_gram
        ed_mod._omega_star_nocov_gram = compute_omega_star_nocov
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r_loop = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        finally:
            ed_mod._omega_star_nocov_gram = orig
        assert r_gram.att == pytest.approx(r_loop.att, rel=1e-10)
        for k in r_loop.group_time_effects:
            np.testing.assert_allclose(
                (
                    r_gram.group_time_effects[k]["effect"],
                    r_gram.group_time_effects[k]["se"],
                ),
                (
                    r_loop.group_time_effects[k]["effect"],
                    r_loop.group_time_effects[k]["se"],
                ),
                rtol=1e-8,
                atol=1e-10,
                err_msg=str(k),
            )


class TestKernelCovBatch:
    """GEMM-form kernel covariance (v3.7 fused path) vs the dense
    _kernel_weighted_cov loop: KCov_i(A,B) = (W@(A0*B0))_i - (W@A0)_i(W@B0)_i
    for row-normalized W - exact identity, verified with and without survey
    weights and on a row-tile of W."""

    @staticmethod
    def _setup(seed, weighted):
        from diff_diff.efficient_did_covariates import _kernel_weights_matrix

        rng = np.random.default_rng(seed)
        n_all, n_group, m = 60, 25, 7
        x_all = rng.normal(size=(n_all, 3))
        x_group = rng.normal(size=(n_group, 3))
        gw = np.exp(rng.normal(0, 0.5, n_group)) if weighted else None
        W = _kernel_weights_matrix(x_all, x_group, bandwidth=0.8, group_weights=gw)
        # offset columns exercise the global-centering cancellation guard
        A = rng.normal(size=(n_group, m)) + 1e6
        B = rng.normal(size=(n_group, m)) + 1e6
        return W, A, B

    @pytest.mark.parametrize("weighted", [False, True])
    def test_matches_dense_loop(self, weighted):
        from diff_diff.efficient_did_covariates import _kcov_batch, _kernel_weighted_cov

        W, A, B = self._setup(3, weighted)
        got = _kcov_batch(W, A, B)
        for j in range(A.shape[1]):
            expected = _kernel_weighted_cov(A[:, j], B[:, j], W)
            np.testing.assert_allclose(got[:, j], expected, rtol=1e-12, atol=1e-9)

    def test_row_tile_equals_full(self):
        from diff_diff.efficient_did_covariates import _kcov_batch

        W, A, B = self._setup(4, True)
        full = _kcov_batch(W, A, B)
        tiled = np.vstack([_kcov_batch(W[i : i + 7], A, B) for i in range(0, W.shape[0], 7)])
        np.testing.assert_allclose(tiled, full, rtol=1e-13, atol=1e-12)


class TestKcovTableHoisting:
    """v3.8 cross-cell hoisted kernel-covariance tables: the per-group table
    built by ``_build_group_kcov_table`` from the ``_collect_kcov_specs``
    registry must reproduce, column by column, the per-cell ``_kcov_batch``
    construction it dedups (every Omega* term is
    ``s_group * KCov(Y_u1 - Y_v1, Y_u2 - Y_v2 | group)``), and the gather
    assembly must reproduce the legacy per-entry (j, k) loop value-exactly.

    The spec sets below are synthetic/defensive at the helper level: they
    exercise key shapes (reversed orientation, per-cell ``y1_col``) beyond
    what a production fit can currently reach, to lock the key contracts."""

    T = 8

    @classmethod
    def _setup(cls, seed=0, weighted=False):
        from diff_diff.efficient_did_covariates import _kernel_weights_matrix

        rng = np.random.default_rng(seed)
        n = 80
        outcome = rng.normal(size=(n, cls.T)).cumsum(axis=1)
        x = rng.normal(size=(n, 3))
        first = np.full(n, np.inf)
        first[:25] = 4.0
        first[25:45] = 6.0
        masks = {4.0: first == 4.0, 6.0: first == 6.0, np.inf: np.isinf(first)}
        uw = np.exp(rng.normal(0, 0.4, n)) if weighted else None
        s_full = {gk: rng.uniform(1.0, 5.0, n) for gk in masks}

        def w_for(gkey):
            gw = uw[masks[gkey]] if uw is not None else None
            return _kernel_weights_matrix(x, x[masks[gkey]], 0.9, group_weights=gw)

        return outcome, masks, s_full, w_for

    @staticmethod
    def _period_to_col():
        return {float(p): p - 1 for p in range(1, TestKcovTableHoisting.T + 1)}

    @staticmethod
    def _default_specs():
        # (gp, tpre) pairs mixing never-treated, same-cohort (term 3/4
        # active), and another cohort (a second term-5 group); the two cells
        # share t2/t5 keys, exercising the cross-cell dedup.
        return [
            {
                "g": 4.0,
                "t": 5.0,
                "t_col": 4,
                "y1_col": 0,
                "pairs": [(np.inf, 2.0), (np.inf, 3.0), (4.0, 2.0), (6.0, 3.0)],
            },
            {
                "g": 4.0,
                "t": 6.0,
                "t_col": 5,
                "y1_col": 0,
                "pairs": [(np.inf, 2.0), (np.inf, 3.0), (4.0, 3.0)],
            },
        ]

    def _tables_and_oracle(self, specs, seed=0, weighted=False):
        from diff_diff.efficient_did_covariates import (
            _build_group_kcov_table,
            _collect_kcov_specs,
            _kcov_batch,
        )

        outcome, masks, s_full, w_for = self._setup(seed, weighted)
        registry, cell_asm = _collect_kcov_specs(specs, self._period_to_col(), np.inf)
        tables, oracles = {}, {}
        for gkey, reg in registry.items():
            y_g = outcome[masks[gkey]]
            tables[gkey] = _build_group_kcov_table(w_for(gkey), y_g, reg, s_full[gkey])
            dk = reg["diff_keys"]
            a = y_g[:, dk[reg["prod_i"], 0]] - y_g[:, dk[reg["prod_i"], 1]]
            b = y_g[:, dk[reg["prod_j"], 0]] - y_g[:, dk[reg["prod_j"], 1]]
            oracles[gkey] = s_full[gkey][:, None] * _kcov_batch(w_for(gkey), a, b)
        return registry, cell_asm, tables, oracles

    @pytest.mark.parametrize("weighted", [False, True])
    def test_group_tables_match_per_cell_construction(self, weighted):
        registry, _, tables, oracles = self._tables_and_oracle(
            self._default_specs(), seed=1, weighted=weighted
        )
        assert set(registry) == {4.0, 6.0, np.inf}
        for gkey, reg in registry.items():
            n_p = reg["zero_col"]
            np.testing.assert_allclose(tables[gkey][:, :n_p], oracles[gkey], rtol=1e-12, atol=1e-12)
            assert np.all(tables[gkey][:, n_p] == 0.0)

    def test_reversed_orientation_pre_periods_straddle_t(self):
        """Ordered-key contract (review-critical): a pre-treatment cell whose
        pre-periods straddle t puts BOTH (t, earlier) and (t, later) columns
        in the table; sort-canonicalizing the difference key would sign-flip
        the mixed product KCov(Y_t - Y_2, Y_t - Y_5) at t=3."""
        specs = [
            {"g": 4.0, "t": 3.0, "t_col": 2, "y1_col": 0, "pairs": [(np.inf, 2.0), (np.inf, 5.0)]},
        ]
        registry, _, tables, oracles = self._tables_and_oracle(specs, seed=2)
        reg = registry[np.inf]
        keys = {tuple(k) for k in reg["diff_keys"]}
        assert (2, 1) in keys and (2, 4) in keys  # (t_col, p_col) ordered
        np.testing.assert_allclose(
            tables[np.inf][:, : reg["zero_col"]],
            oracles[np.inf],
            rtol=1e-12,
            atol=1e-12,
        )

    def test_multi_y1_cells_share_registry(self):
        """Defensive/synthetic: production reaches per-cohort ``y1_col`` only
        under pt_assumption="post" (all H == 1, no tables built), but the key
        registry carries y1 so two cells with different baselines must dedup
        without collision."""
        specs = self._default_specs()
        specs[1] = dict(specs[1], y1_col=1)
        registry, cell_asm, tables, oracles = self._tables_and_oracle(specs, seed=3)
        for gkey, reg in registry.items():
            np.testing.assert_allclose(
                tables[gkey][:, : reg["zero_col"]],
                oracles[gkey],
                rtol=1e-12,
                atol=1e-12,
            )
        # distinct y1 -> distinct term-1 columns for the two cells
        a0 = cell_asm[(4.0, 5.0)]
        a1 = cell_asm[(4.0, 6.0)]
        assert a0["t1_col"] != a1["t1_col"]

    def test_assembly_matches_legacy_loop_value_exactly(self):
        """The triu-strip gather assembly (incl. the term-1 fold, zero-column
        masking, and the mirror write) must equal the legacy per-entry
        (j, k) loop on identical table inputs - value-exact
        (assert_array_equal; gather + add is not BLAS, and the op sequence
        is preserved up to commutativity of the first add)."""
        from diff_diff.efficient_did_covariates import _assemble_omega_tile

        specs = self._default_specs()
        registry, cell_asm, tables, _ = self._tables_and_oracle(specs, seed=4)

        # key -> column lookup rebuilt from the registry (both pair orders)
        col_of = {}
        for gkey, reg in registry.items():
            dk = reg["diff_keys"]
            for c in range(reg["zero_col"]):
                d1 = tuple(dk[reg["prod_i"][c]])
                d2 = tuple(dk[reg["prod_j"][c]])
                col_of[(gkey, d1, d2)] = c
                col_of[(gkey, d2, d1)] = c

        p2c = self._period_to_col()
        for spec in specs:
            g, t = spec["g"], spec["t"]
            t_col, y1 = spec["t_col"], spec["y1_col"]
            pairs = spec["pairs"]
            H = len(pairs)
            j_c = [p2c[tp] for _, tp in pairs]
            j_gp = [gp for gp, _ in pairs]
            n_rows = tables[g].shape[0]

            ref = np.empty((n_rows, H, H))
            for j in range(H):
                for k in range(j, H):
                    cj, ck = j_c[j], j_c[k]
                    val = (
                        tables[g][:, col_of[(g, (t_col, y1), (t_col, y1))]]
                        + tables[np.inf][:, col_of[(np.inf, (t_col, cj), (t_col, ck))]]
                    )
                    if j_gp[j] == g:
                        val = val - tables[g][:, col_of[(g, (t_col, y1), (cj, y1))]]
                    if j_gp[k] == g:
                        val = val - tables[g][:, col_of[(g, (t_col, y1), (ck, y1))]]
                    if j_gp[j] == j_gp[k]:
                        gk = np.inf if np.isinf(j_gp[j]) else j_gp[j]
                        val = val + tables[gk][:, col_of[(gk, (cj, y1), (ck, y1))]]
                    ref[:, j, k] = val
                    if j != k:
                        ref[:, k, j] = val

            got = _assemble_omega_tile(cell_asm[(g, t)], tables, g, np.inf, n_rows)
            np.testing.assert_array_equal(got, ref)

    def test_production_shaped_spec_has_an_all_zero_never_treated_baseline_column(self):
        """What a PT-All fit sends: one never-treated pair at period_1 plus the
        finite-cohort pairs. The never-treated Term 5 difference is
        ``Y_1 - Y_1``, registered as the ``(y1, y1)`` key, and its table columns
        are exactly zero - no division or standardisation touches them."""
        from diff_diff.efficient_did_covariates import _assemble_omega_tile

        spec = {
            "g": 4.0,
            "t": 5.0,
            "t_col": 4,
            "y1_col": 0,
            "pairs": [(np.inf, 1.0), (4.0, 2.0), (4.0, 3.0), (6.0, 3.0)],
        }
        registry, cell_asm, tables, oracles = self._tables_and_oracle([spec], seed=5)
        reg = registry[np.inf]
        keys = [tuple(k) for k in reg["diff_keys"]]
        assert (0, 0) in keys
        zero_key = keys.index((0, 0))
        touched = [
            c for c in range(reg["zero_col"]) if zero_key in (reg["prod_i"][c], reg["prod_j"][c])
        ]
        assert touched
        assert np.all(tables[np.inf][:, touched] == 0.0)
        for gkey, greg in registry.items():
            np.testing.assert_allclose(
                tables[gkey][:, : greg["zero_col"]], oracles[gkey], rtol=1e-12, atol=1e-12
            )
        omega = _assemble_omega_tile(
            cell_asm[(4.0, 5.0)], tables, 4.0, np.inf, tables[4.0].shape[0]
        )
        assert omega.shape[1:] == (4, 4) and np.all(np.isfinite(omega))

    def test_h1_cells_contribute_no_keys(self):
        """H == 1 cells skip Omega* entirely: a spec set of only single-pair
        cells yields an empty registry (no tables, no kernel matrices)."""
        from diff_diff.efficient_did_covariates import _collect_kcov_specs

        specs = [
            {"g": 4.0, "t": 5.0, "t_col": 4, "y1_col": 3, "pairs": [(np.inf, 3.0)]},
            {"g": 6.0, "t": 7.0, "t_col": 6, "y1_col": 5, "pairs": [(np.inf, 5.0)]},
        ]
        registry, cell_asm = _collect_kcov_specs(specs, self._period_to_col(), np.inf)
        assert registry == {}
        assert cell_asm == {}


# =============================================================================
# Eq 3.9 — no-covariate generated outcome (telescoping)
# =============================================================================


class TestGeneratedOutcomeNoCov:
    """The no-covariate generated outcome ``Y_hat_j`` (Eq 3.9), built from
    within-group sample means, telescopes as the paper describes."""

    def _setup(self):
        # 5 units in cohort g=3, 5 never-treated; periods {1,2,3}.
        # g=3 outcomes [1,2,5]; never-treated [0,3,4] (deliberately non-parallel
        # so the tpre=2 per-baseline DiD differs from the period-1 long-difference).
        wide = np.array([[1.0, 2.0, 5.0]] * 5 + [[0.0, 3.0, 4.0]] * 5)
        cohort_masks = {3.0: np.array([True] * 5 + [False] * 5)}
        never = np.array([False] * 5 + [True] * 5)
        period_to_col = {1.0: 0, 2.0: 1, 3.0: 2}
        return wide, cohort_masks, never, period_to_col

    def test_telescoping_to_per_baseline_and_long_difference(self):
        wide, cohort_masks, never, p2c = self._setup()
        # PT-All stacks the never-treated comparison once, at period_1, because
        # every (inf, t_pre) moment is the same long difference. The property is
        # checked on an explicit list that still carries the redundant pairs.
        assert enumerate_valid_triples(3.0, [3.0], [1.0, 2.0, 3.0], 1.0, "all") == [
            (np.inf, 1.0),
            (3.0, 2.0),
        ]
        pairs = [(3.0, 2.0), (np.inf, 1.0), (np.inf, 2.0), (np.inf, 3.0)]
        y_hat = compute_generated_outcomes_nocov(
            3.0, 3.0, pairs, wide, cohort_masks, never, p2c, period_1_col=0
        )
        gen = dict(zip(pairs, y_hat))

        # g'=g=3, t_pre=2: per-baseline DiD (Eq 3.3) = (Y3-Y2|g) - (Y3-Y2|inf)
        per_baseline = (5.0 - 2.0) - (4.0 - 3.0)  # = 2.0
        assert gen[(3.0, 2.0)] == pytest.approx(per_baseline, abs=1e-12)

        # g'=inf telescopes to the period-1 long-difference (Y3-Y1|g) - (Y3-Y1|inf),
        # independent of t_pre.
        long_diff = (5.0 - 1.0) - (4.0 - 0.0)  # = 0.0
        assert gen[(np.inf, 1.0)] == pytest.approx(long_diff, abs=1e-12)
        assert gen[(np.inf, 2.0)] == pytest.approx(long_diff, abs=1e-12)
        assert gen[(np.inf, 3.0)] == pytest.approx(long_diff, abs=1e-12)

        # The two mechanisms genuinely differ here (non-trivial telescoping).
        assert abs(gen[(3.0, 2.0)] - gen[(np.inf, 1.0)]) > 1.0


# =============================================================================
# Section 4.1 / Eq 3.13 — no-covariate closed form
# =============================================================================


class TestNoCovariateClosedForm:
    """The fitted efficient ATT equals ``weights @ generated_outcomes`` (Eq 3.13)
    rebuilt independently from within-group sample means/covariances (Section 4.1)."""

    def test_efficient_att_equals_weighted_generated_outcomes(self):
        df = _staggered_panel(
            groups=(2, 3), n_per_group=120, n_control=120, n_periods=4, sigma=0.4, seed=11
        )
        res = EfficientDiD(pt_assumption="all").fit(df, "y", "unit", "time", "first_treat")
        P = _pivot_nocov(df)

        # Pick an overidentified (g,t) (|H| >= 2).
        target, valid_pairs = None, None
        for g, t in res.group_time_effects:
            if t < g:
                continue
            pairs = enumerate_valid_triples(
                float(g), P["treatment_groups"], P["time_periods"], P["period_1"], "all"
            )
            if len(pairs) >= 2:
                target, valid_pairs = (float(g), float(t)), pairs
                break
        assert target is not None, "no overidentified (g,t) found"
        assert valid_pairs is not None
        g, t = target

        omega = compute_omega_star_nocov(
            g,
            t,
            valid_pairs,
            P["wide"],
            P["cohort_masks"],
            P["never_treated_mask"],
            P["period_to_col"],
            P["period_1_col"],
            P["cohort_fractions"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Pass the shipped default ridge so this closed-form lock keeps
            # guarding the DEFAULT fit path (the fit above uses it too).
            from diff_diff.efficient_did_covariates import OMEGA_RIDGE_DEFAULT

            w, _, _ = compute_efficient_weights(omega, omega_ridge=OMEGA_RIDGE_DEFAULT)
        y_hat = compute_generated_outcomes_nocov(
            g,
            t,
            valid_pairs,
            P["wide"],
            P["cohort_masks"],
            P["never_treated_mask"],
            P["period_to_col"],
            P["period_1_col"],
        )
        att_manual = float(w @ y_hat)

        fit_effect = None
        for (gg, tt), info in res.group_time_effects.items():
            if float(gg) == g and float(tt) == t:
                fit_effect = info["effect"]
                break
        assert fit_effect == pytest.approx(att_manual, abs=1e-9)


# =============================================================================
# Corollary 3.1 / 3.2 — PT-Post reduces to Callaway-Sant'Anna
# =============================================================================


class TestPTPostReducesToCS:
    """Under PT-Post EfficientDiD is just-identified and matches CS single-baseline."""

    def test_pt_post_is_just_identified_single_baseline(self):
        # Corollary 3.2: PT-Post -> exactly one moment (never-treated, g-1 baseline).
        pairs = enumerate_valid_triples(3.0, [3.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0], 1.0, "post")
        assert pairs == [(np.inf, 2.0)]

    def test_pt_post_matches_cs_single_date(self):
        # Corollary 3.1: two-group single-date PT-Post == CS, exactly.
        df = _single_date_panel(n_treated=200, n_control=200, seed=3)
        edid = EfficientDiD(pt_assumption="post").fit(df, "y", "unit", "time", "first_treat")
        cs = CallawaySantAnna(control_group="never_treated").fit(
            df, "y", "unit", "time", "first_treat"
        )
        checked = 0
        for (g, t), info in edid.group_time_effects.items():
            if t >= g:
                c = _cs_effect(cs, g, t)
                assert c is not None
                assert info["effect"] == pytest.approx(c, abs=1e-9)
                checked += 1
        assert checked >= 1

    def test_pt_post_matches_cs_staggered(self):
        # Corollary 3.2: staggered PT-Post == CS single-baseline (post-treatment).
        df = _staggered_panel(groups=(2, 3), n_per_group=150, n_control=150, seed=5)
        edid = EfficientDiD(pt_assumption="post").fit(df, "y", "unit", "time", "first_treat")
        cs = CallawaySantAnna(control_group="never_treated").fit(
            df, "y", "unit", "time", "first_treat"
        )
        for (g, t), info in edid.group_time_effects.items():
            if t >= g and np.isfinite(info["effect"]):
                c = _cs_effect(cs, g, t)
                if c is not None:
                    assert info["effect"] == pytest.approx(c, abs=1e-8)


# =============================================================================
# Theorem 4.1 — analytical SE = sqrt(mean(EIF^2)/n)
# =============================================================================


class TestAnalyticalSE:
    """The default analytical SE is ``sqrt(mean(EIF^2)/n)`` (Theorem 4.1, p.21)."""

    def test_se_equals_sqrt_mean_eif_squared_over_n(self):
        df = _staggered_panel(groups=(2, 3), n_per_group=120, n_control=120, seed=9)
        res = EfficientDiD(pt_assumption="all").fit(
            df, "y", "unit", "time", "first_treat", store_eif=True
        )
        assert res.influence_functions is not None
        checked = 0
        for (g, t), info in res.group_time_effects.items():
            se = info["se"]
            if not (np.isfinite(se) and se > 0):
                continue
            eif = res.influence_functions[(g, t)]
            expected = float(np.sqrt(np.mean(eif**2) / len(eif)))
            assert se == pytest.approx(expected, rel=1e-9)
            checked += 1
        assert checked >= 1


# =============================================================================
# Theorem A.1 (Eq A.2) — Hausman statistic
# =============================================================================


class TestHausmanStatistic:
    """``H = delta' V^+ delta`` for a given variance ``V`` of the contrast;
    effective-rank degrees of freedom; an indefinite ``V`` is reported, not used."""

    def test_well_conditioned_v_df_equals_number_of_horizons(self):
        from scipy.stats import chi2

        cov_all = np.array([[0.04, 0.01], [0.01, 0.05]])  # efficient (smaller)
        cov_post = np.array([[0.09, 0.02], [0.02, 0.10]])  # restricted (larger)
        delta = np.array([0.3, -0.2])
        V = cov_post - cov_all
        H, rank, p, n_neg, ok = _hausman_quadratic_form(delta, V)
        assert ok and n_neg == 0 and rank == 2
        assert H == pytest.approx(float(delta @ np.linalg.inv(V) @ delta), rel=1e-10)
        assert p == pytest.approx(float(chi2.sf(H, df=2)), rel=1e-10)

    def test_rank_deficient_v_uses_effective_rank(self):
        from scipy.stats import chi2

        # Second coordinate has equal restricted/efficient variance -> V[1,1] = 0
        # -> a zero eigenvalue -> df = effective_rank = 1 < |E| = 2.
        cov_all = np.array([[0.04, 0.0], [0.0, 0.05]])
        cov_post = np.array([[0.09, 0.0], [0.0, 0.05]])
        delta = np.array([0.3, 0.2])
        H, rank, p, n_neg, ok = _hausman_quadratic_form(delta, cov_post - cov_all)
        assert ok and rank == 1 and n_neg == 0
        # Only the positive-variance direction contributes: 0.3^2 / (0.09 - 0.04).
        assert H == pytest.approx(0.3**2 / (0.09 - 0.04), rel=1e-9)
        assert p == pytest.approx(float(chi2.sf(H, df=1)), rel=1e-9)

    def test_contrast_in_a_discarded_direction_is_untestable(self):
        """The statistic covers only the directions ``V`` retains; a material
        contrast in a direction with no variance is flagged, a zero one is not,
        and a component within its own sampling noise is not."""
        V = np.diag([0.05, 0.0])
        assert _hausman_untestable_contrast(np.array([0.3, 0.2]), V, 0.09, 0.3)
        assert not _hausman_untestable_contrast(np.array([0.3, 0.0]), V, 0.09, 0.3)
        # a tiny but positive variance below the cutoff, contrast within 10 SD
        V_small = np.diag([0.05, 1e-13])
        assert not _hausman_untestable_contrast(np.array([0.3, 2e-6]), V_small, 0.09, 0.3)
        assert _hausman_untestable_contrast(np.array([0.3, 2e-5]), V_small, 0.09, 0.3)
        # the rule moves with the outcome's units
        c = 1e-6
        assert _hausman_untestable_contrast(
            c * np.array([0.3, 0.2]), c**2 * V, c**2 * 0.09, c * 0.3
        )
        assert not _hausman_untestable_contrast(
            c * np.array([0.3, 1e-14]), c**2 * V, c**2 * 0.09, c * 0.3
        )

    def test_negative_definite_v_is_reported_and_gives_no_statistic(self):
        # A variance with no positive eigenvalue supports no test: n_negative > 0,
        # rank 0, NaN statistic. (The estimator passes a Gram matrix, which cannot
        # be negative definite; this pins the helper for other callers.)
        cov_all = np.array([[0.04]])
        cov_post = np.array([[0.09]])
        delta = np.array([0.2])
        H1, r1, _, nneg1, _ = _hausman_quadratic_form(delta, cov_post - cov_all)
        H2, r2, _, nneg2, _ = _hausman_quadratic_form(delta, cov_all - cov_post)
        assert nneg1 == 0 and r1 == 1
        assert H1 == pytest.approx(0.2**2 / (0.09 - 0.04), rel=1e-9)
        assert nneg2 == 1 and r2 == 0 and np.isnan(H2)

    def test_end_to_end_pretest_consistent(self):
        df = _staggered_panel(groups=(3, 5), n_per_group=150, n_control=200, n_periods=7, seed=21)
        pretest = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
        assert pretest.gt_details is not None
        n_horizons = len(pretest.gt_details)
        assert n_horizons >= 1
        assert 1 <= pretest.df <= n_horizons  # effective rank <= |E|
        assert pretest.statistic >= 0
        assert 0.0 <= pretest.p_value <= 1.0


# =============================================================================
# D1 — sieve outcome regression (the PR-B upgrade)
# =============================================================================


class TestCovariateSieveOutcomeRegression:
    """The outcome regression m_hat(X) is a polynomial sieve (Section 4)."""

    def test_sieve_recovers_nonlinear_conditional_mean(self):
        # E[dY|x1] = x1^2 : the sieve (K>=2) tracks the curvature; a forced-linear
        # (K=1) fit cannot. A pure-linear m_hat would have corr(m, x1^2) ~ 0.
        rng = np.random.default_rng(0)
        n = 400
        x1 = rng.normal(size=n)
        dy = x1**2 + rng.normal(scale=0.3, size=n)
        ow, cov, mask = _delta_y_arrays(n, x1, dy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m_sieve = estimate_outcome_regression(ow, cov, mask, 1, 0, k_max=4, criterion="bic")
            m_linear = estimate_outcome_regression(ow, cov, mask, 1, 0, k_max=1, criterion="bic")
        truth = x1**2
        mse_sieve = float(np.mean((m_sieve - truth) ** 2))
        mse_linear = float(np.mean((m_linear - truth) ** 2))
        assert np.corrcoef(m_sieve, truth)[0, 1] > 0.9
        assert mse_sieve < 0.5 * mse_linear  # sieve clearly better
        assert not np.allclose(m_sieve, m_linear)  # K>=2 was actually selected

    def test_sieve_degrades_to_linear_on_linear_data(self):
        # E[dY|x1] = 3*x1 (+ noise): BIC selects K=1 and m_hat matches linear OLS.
        rng = np.random.default_rng(1)
        n = 400
        x1 = rng.normal(size=n)
        dy = 3.0 * x1 + rng.normal(scale=0.5, size=n)
        ow, cov, mask = _delta_y_arrays(n, x1, dy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m_sieve = estimate_outcome_regression(ow, cov, mask, 1, 0, k_max=4, criterion="bic")
        Xd = np.column_stack([np.ones(n), x1])
        beta = np.linalg.lstsq(Xd, dy, rcond=None)[0]
        m_ols = Xd @ beta
        np.testing.assert_allclose(m_sieve, m_ols, atol=1e-8)

    def test_all_degrees_skipped_falls_back_to_group_mean(self):
        # A constant covariate makes every design rank-deficient -> fall back to the
        # intercept-only within-group mean of dY (the documented fallback semantic).
        rng = np.random.default_rng(2)
        n = 50
        x1 = np.ones(n)  # zero variance -> [1, X] is singular at every K
        dy = 2.0 + rng.normal(scale=0.1, size=n)
        ow, cov, mask = _delta_y_arrays(n, x1, dy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = estimate_outcome_regression(ow, cov, mask, 1, 0, k_max=4, criterion="bic")
        np.testing.assert_allclose(m, np.full(n, dy.mean()), atol=1e-9)

    def test_sieve_order_selection_invariant_to_survey_weight_scale(self):
        # Rescaling survey weights w -> c*w leaves the selected order and m̂
        # unchanged: the OLS IC uses the positive-weight support count for both n
        # and the penalty, and only RSS is weighted, so the criterion shifts by a
        # K-independent constant (REGISTRY outcome-regression Note).
        rng = np.random.default_rng(7)
        n = 300
        x1 = rng.normal(size=n)
        dy = x1**2 + rng.normal(scale=0.4, size=n)  # nonlinear -> K>=2 selected
        ow, cov, mask = _delta_y_arrays(n, x1, dy)
        w = rng.uniform(0.5, 2.0, size=n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m1 = estimate_outcome_regression(
                ow, cov, mask, 1, 0, k_max=4, criterion="bic", unit_weights=w
            )
            m2 = estimate_outcome_regression(
                ow, cov, mask, 1, 0, k_max=4, criterion="bic", unit_weights=100.0 * w
            )
        np.testing.assert_allclose(m1, m2, atol=1e-9)

    def test_weighted_all_degrees_skipped_uses_weighted_group_mean(self):
        # Survey weights + a constant covariate (every design singular) -> the
        # fallback is the WEIGHTED within-group mean of dY.
        rng = np.random.default_rng(8)
        n = 40
        x1 = np.ones(n)
        dy = 1.0 + rng.normal(scale=0.1, size=n)
        ow, cov, mask = _delta_y_arrays(n, x1, dy)
        w = rng.uniform(0.5, 2.0, size=n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = estimate_outcome_regression(
                ow, cov, mask, 1, 0, k_max=4, criterion="bic", unit_weights=w
            )
        expected = float(np.average(dy, weights=w))
        np.testing.assert_allclose(m, np.full(n, expected), atol=1e-9)

    def test_zero_weight_padding_does_not_change_auto_selected_order(self):
        # Zero-weight (survey-subpopulation / padded) rows must be INERT for sieve
        # ORDER SELECTION, not merely for the WLS coefficients at a fixed K. The
        # auto order, the n_basis admissibility cap, and the IC sample-size terms
        # all key off the positive-weight support; if they used the raw row count
        # instead, padding the panel with zero-weight rows would push floor(n^{1/5})
        # to a higher candidate degree and could silently change the selected K
        # (hence the DR estimate). This exercises the AUTO path (NO explicit k_max)
        # with a genuinely cubic conditional mean: 240 positive-weight units give
        # floor(240^{1/5}) = 2, but raw-count logic on the 300 padded rows would
        # give floor(300^{1/5}) = 3 and select the cubic term -- diverging from the
        # positive-weight-only fit. This test FAILS under raw-count selection and
        # passes once selection uses the positive-weight support.
        rng = np.random.default_rng(101)
        n_real, n_pad = 240, 60  # floor(240^.2)=2 ; floor(300^.2)=3
        x1_real = rng.uniform(-2.0, 2.0, size=n_real)
        dy_real = 2.0 * x1_real**3 + rng.normal(scale=0.3, size=n_real)  # cubic -> K=3 if reachable
        # Padded rows: arbitrary (deliberately wild) covariates/outcomes, weight 0.
        x1_pad = rng.uniform(-2.0, 2.0, size=n_pad)
        dy_pad = rng.normal(scale=5.0, size=n_pad)
        x1 = np.concatenate([x1_real, x1_pad])
        dy = np.concatenate([dy_real, dy_pad])
        ow = np.column_stack([np.zeros(n_real + n_pad), dy])
        cov = x1.reshape(-1, 1)
        w = np.concatenate([rng.uniform(0.5, 2.0, n_real), np.zeros(n_pad)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # group_mask spans all rows; 60 carry zero weight -> support = 240.
            m_padded = estimate_outcome_regression(
                ow, cov, np.ones(n_real + n_pad, dtype=bool), 1, 0, criterion="bic", unit_weights=w
            )
            # group_mask = positive-weight rows only (the analytically-equivalent fit).
            m_support = estimate_outcome_regression(
                ow, cov, w > 0, 1, 0, criterion="bic", unit_weights=w
            )
        assert np.all(np.isfinite(m_padded))
        # Strict invariance: zero-weight padding changes neither the auto-selected
        # order nor the fitted m_hat anywhere.
        np.testing.assert_allclose(m_padded, m_support, atol=1e-9)

    def test_sieve_recovers_multivariate_nonlinear_conditional_mean(self):
        # d=2 covariates with a nonlinear conditional mean including a cross
        # term: E[dY|x1,x2] = x1^2 + x1*x2. The multivariate sieve basis
        # (dimension p_K = comb(K+2, 2)) captures it at K>=2; a degree-1 fit
        # (linear in x1, x2, no quadratic/cross terms) cannot. Exercises the
        # degree-vs-dimension distinction (p_K = comb(K+d, d), not K) that
        # matters once d > 1.
        rng = np.random.default_rng(13)
        n = 600  # floor(n^(1/5)) = 3 -> candidate degrees 1..3
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        cov = np.column_stack([x1, x2])
        truth = x1**2 + x1 * x2
        dy = truth + rng.normal(scale=0.4, size=n)
        ow = np.column_stack([np.zeros(n), dy])
        mask = np.ones(n, dtype=bool)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m_sieve = estimate_outcome_regression(ow, cov, mask, 1, 0, criterion="bic")
            m_lin = estimate_outcome_regression(ow, cov, mask, 1, 0, k_max=1, criterion="bic")
        assert np.corrcoef(m_sieve, truth)[0, 1] > 0.9
        assert np.mean((m_sieve - truth) ** 2) < 0.5 * np.mean((m_lin - truth) ** 2)

    def test_growing_sieve_allows_order_above_5_for_large_group(self):
        # The sieve is a *growing* sieve: the candidate order is floor(n^(1/5))
        # with NO fixed ceiling, which is what satisfies Assumption C.1's
        # uniform-consistency / product-rate conditions (Theorem 4.1). For a
        # large group (n=8000 -> floor(n^(1/5))=6) a genuinely degree-6
        # conditional mean is captured, which the previous hard K<=5 cap could
        # not represent.
        rng = np.random.default_rng(11)
        n = 8000  # floor(n^(1/5)) = 6
        x1 = rng.uniform(-2.0, 2.0, size=n)
        truth = x1**6 - 3.0 * x1**4  # needs degree 6
        dy = truth + rng.normal(scale=0.5, size=n)
        ow, cov, mask = _delta_y_arrays(n, x1, dy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m_grow = estimate_outcome_regression(ow, cov, mask, 1, 0, criterion="bic")
            m_cap5 = estimate_outcome_regression(ow, cov, mask, 1, 0, k_max=5, criterion="bic")
        # The growing sieve (auto k_max=6) captures the degree-6 truth that a
        # K<=5-capped fit structurally cannot.
        assert np.mean((m_grow - truth) ** 2) < np.mean((m_cap5 - truth) ** 2)
        assert np.corrcoef(m_grow, truth)[0, 1] > 0.95

    def test_outcome_regression_rejects_bad_criterion(self):
        # The helper validates its criterion for direct callers (the estimator
        # surface validates upstream, but the helper must fail closed too).
        ow, cov, mask = _delta_y_arrays(10, np.arange(10.0), np.arange(10.0))
        with pytest.raises(ValueError, match="criterion"):
            estimate_outcome_regression(ow, cov, mask, 1, 0, criterion="xic")

    def test_covariate_dr_path_last_cohort_with_anticipation(self):
        # DR (covariate) path under control_group="last_cohort" (all units
        # eventually treated -> last cohort is the pseudo-control) with
        # anticipation trimming. Mirrors the no-covariate last_cohort test on
        # the new sieve outcome-regression path.
        rng = np.random.default_rng(17)
        groups = (3, 5, 7)
        n_per, n_periods = 50, 7
        rows, uid = [], 0
        for g in groups:
            for _ in range(n_per):
                x1 = rng.normal()
                ufe = rng.normal(0, 0.5)
                for t in range(1, n_periods + 1):
                    y = ufe + 0.4 * x1 + 0.2 * t + (1.5 if t >= g else 0.0) + rng.normal(0, 0.3)
                    rows.append((uid, t, float(g), y, x1))
                uid += 1
        df = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "y", "x1"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(
                pt_assumption="all", control_group="last_cohort", anticipation=1
            ).fit(df, "y", "unit", "time", "first_treat", covariates=["x1"])
        # anticipation=1, last_g=7 -> effective last cohort at 6 -> time_periods 1..5
        assert max(res.time_periods) == 5
        assert 7 not in res.groups  # last cohort reclassified as pseudo-control
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)

    @pytest.mark.slow
    def test_covariate_path_beats_forced_linear_under_nonlinear_nuisance(self, ci_params):
        """Conditional-PT DGP with nonlinear selection AND nonlinear Y(0) trend:
        the auto growing sieve recovers ATT (both nuisances captured), while
        sieve_k_max=1 -- which degree-1-constrains ALL covariate-path sieves
        (the outcome regression AND both propensity sieves) -- misspecifies both
        nuisances and so has larger error. This compares growing vs degree-1
        sieves; it does not isolate the outcome regression alone."""
        tau = 2.0
        n_sims = ci_params.bootstrap(60, min_n=20)
        err_sieve, err_linear = [], []
        for s in range(n_sims):
            rng = np.random.default_rng(5000 + s)
            n = 320
            x1 = rng.normal(size=n)
            # Nonlinear selection on x1^2 (kept within (0,1) for overlap).
            p_treat = 1.0 / (1.0 + np.exp(-0.8 * (x1**2 - 1.0)))
            treated = rng.uniform(size=n) < p_treat
            ft = np.where(treated, 2.0, np.inf)
            slope = 0.5 * x1 + 0.6 * x1**2  # nonlinear Y(0) trend in x1
            rows = []
            unit_fe = rng.normal(0, 0.5, n)
            for i in range(n):
                for t in (1, 2, 3):
                    y0 = unit_fe[i] + slope[i] * (t - 1) + rng.normal(0, 0.3)
                    y = y0 + (tau if (np.isfinite(ft[i]) and t >= ft[i]) else 0.0)
                    rows.append((i, t, ft[i], y, x1[i]))
            df = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "y", "x1"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a_sieve = (
                    EfficientDiD(pt_assumption="all")
                    .fit(df, "y", "unit", "time", "first_treat", covariates=["x1"])
                    .att
                )
                a_linear = (
                    EfficientDiD(pt_assumption="all", sieve_k_max=1)
                    .fit(df, "y", "unit", "time", "first_treat", covariates=["x1"])
                    .att
                )
            if np.isfinite(a_sieve):
                err_sieve.append(abs(a_sieve - tau))
            if np.isfinite(a_linear):
                err_linear.append(abs(a_linear - tau))
        mae_sieve = float(np.mean(err_sieve))
        mae_linear = float(np.mean(err_linear))
        # The growing sieve recovers ATT and is no worse than the all-degree-1
        # fit; under this nonlinear-nuisance DGP it is materially better.
        assert mae_sieve < 0.5
        assert mae_sieve <= mae_linear + 0.05


# =============================================================================
# Growing sieve (order > 5) — the two propensity-path sieves
# =============================================================================


def _cheb_t6(u):
    """6th Chebyshev polynomial: its energy is purely degree 6 (orthogonal to all
    lower degrees over [-1, 1]), so a degree-5 sieve captures none of it and a
    degree-6 sieve is required -- a clean way to force order-6 selection."""
    return 32 * u**6 - 48 * u**4 + 18 * u**2 - 1


class TestPropensitySieveGrowingOrder:
    """The two propensity-path sieves are growing sieves with no K<=5 cap.

    Companion to ``test_growing_sieve_allows_order_above_5_for_large_group`` (which
    covers the outcome regression): the hard ``K<=5`` ceiling was removed from ALL
    THREE nuisance sieves, so for a large support (n with floor(n^{1/5}) = 6) a
    genuinely degree-6 nuisance is selected. At that support the auto k_max is
    exactly 6, so ``auto != k_max=5 fit`` is a sharp proof that order 6 was
    selected (and ``auto == k_max=6 fit`` confirms it). The fitted target is made
    pure degree-6 via the 6th Chebyshev polynomial so degree 5 cannot represent it.
    """

    def test_propensity_ratio_sieve_selects_order_six(self):
        # r_{g,g'}(X) = p_g/p_{g'} is built as a pure degree-6 polynomial (0.3 +
        # 0.18*T6, in [0.12, 0.48] so well inside the ratio clip). The comparison
        # group g' is the majority (~78%), so its support clears 7776 and the auto
        # k_max reaches 6.
        rng = np.random.default_rng(0)
        n = 20000  # comparison-group support ~15.6k -> floor(.^{1/5}) = 6
        x1 = rng.uniform(-2.0, 2.0, size=n)
        r_true = 0.3 + 0.18 * _cheb_t6(x1 / 2.0)
        p_g = r_true / (1.0 + r_true)
        g = rng.uniform(size=n) < p_g
        cov = x1.reshape(-1, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            auto = estimate_propensity_ratio_sieve(cov, g, ~g, criterion="bic")
            cap5 = estimate_propensity_ratio_sieve(cov, g, ~g, k_max=5, criterion="bic")
            cap6 = estimate_propensity_ratio_sieve(cov, g, ~g, k_max=6, criterion="bic")
        assert int((~g).sum() ** 0.2) == 6  # comparison support gives auto k_max = 6
        assert not np.allclose(auto, cap5, atol=1e-9)  # order > 5 was selected
        np.testing.assert_allclose(auto, cap6, atol=1e-9)  # specifically order 6

    def test_inverse_propensity_sieve_selects_order_six(self):
        # s_{g'}(X) = 1/p_{g'}(X) is built as a pure degree-6 polynomial
        # (3.0 + 1.8*T6, >= 1.2 so p in (0, 1]); the group support (~8.5k) clears
        # 7776 so the auto k_max reaches 6.
        rng = np.random.default_rng(0)
        n = 20000
        x1 = rng.uniform(-2.0, 2.0, size=n)
        s_true = 3.0 + 1.8 * _cheb_t6(x1 / 2.0)
        p = 1.0 / s_true
        g = rng.uniform(size=n) < p
        cov = x1.reshape(-1, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            auto = estimate_inverse_propensity_sieve(cov, g, criterion="bic")
            cap5 = estimate_inverse_propensity_sieve(cov, g, k_max=5, criterion="bic")
            cap6 = estimate_inverse_propensity_sieve(cov, g, k_max=6, criterion="bic")
        assert int(g.sum() ** 0.2) == 6  # group support gives auto k_max = 6
        assert not np.allclose(auto, cap5, atol=1e-9)  # order > 5 was selected
        np.testing.assert_allclose(auto, cap6, atol=1e-9)  # specifically order 6


# =============================================================================
# Survey-weighted Silverman bandwidth (conditional Omega* kernel)
# =============================================================================


class TestSurveyWeightedSilvermanBandwidth:
    """`_silverman_bandwidth` uses a survey-weighted per-dimension dispersion on
    the positive-weight support, with the rate term `n` kept as the positive-
    weight count (REGISTRY EfficientDiD covariates Note). These lock the
    refinement's behavior and its invariances.
    """

    @staticmethod
    def _weighted_median_std_bandwidth(X, w):
        """Reference: median-of-weighted-std Silverman bandwidth over the
        positive-weight support, n = positive-weight count."""
        support = w > 0
        Xs, ws = X[support], w[support]
        n, d = Xs.shape
        wn = ws / ws.sum()
        mean = wn @ Xs
        var = wn @ (Xs - mean) ** 2
        stds = np.sqrt(var)
        stds[stds < 1e-10] = 1.0
        median_std = float(np.median(stds))
        return (4.0 / (d + 2)) ** (1.0 / (d + 4)) * median_std * n ** (-1.0 / (d + 4))

    def test_matches_weighted_reference_formula(self):
        # Under non-uniform weights the bandwidth equals the hand-computed
        # weighted-dispersion formula (not the unweighted one).
        rng = np.random.default_rng(11)
        X = rng.normal(size=(250, 3))
        w = rng.uniform(0.4, 3.0, size=250)
        got = _silverman_bandwidth(X, w)
        expected = self._weighted_median_std_bandwidth(X, w)
        np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)
        # And it genuinely differs from the unweighted bandwidth.
        assert abs(got - _silverman_bandwidth(X)) > 1e-4

    def test_reduces_to_unweighted_under_uniform_weights(self):
        # Uniform positive weights -> weighted std == unweighted population std.
        rng = np.random.default_rng(12)
        X = rng.normal(size=(200, 2))
        np.testing.assert_allclose(
            _silverman_bandwidth(X, np.full(200, 3.7)),
            _silverman_bandwidth(X),
            rtol=0.0,
            atol=1e-12,
        )

    def test_invariant_to_weight_scale(self):
        # w -> c*w leaves the weighted mean/std and the count unchanged.
        rng = np.random.default_rng(13)
        X = rng.normal(size=(180, 3))
        w = rng.uniform(0.5, 2.0, size=180)
        np.testing.assert_allclose(
            _silverman_bandwidth(X, w), _silverman_bandwidth(X, 137.0 * w), rtol=0.0, atol=1e-12
        )

    def test_invariant_to_zero_weight_padding(self):
        # Appending extreme zero-weight rows must not move the bandwidth: they
        # leave the support, the weighted moments, and the count all unchanged.
        rng = np.random.default_rng(14)
        X = rng.normal(size=(150, 2))
        w = rng.uniform(0.5, 2.0, size=150)
        X_pad = np.vstack([X, rng.uniform(30.0, 60.0, size=(40, 2))])
        w_pad = np.concatenate([w, np.zeros(40)])
        np.testing.assert_allclose(
            _silverman_bandwidth(X, w), _silverman_bandwidth(X_pad, w_pad), rtol=0.0, atol=0.0
        )


# =============================================================================
# End-to-end survey invariance: zero-weight padding must not change the estimate
# =============================================================================


class TestSurveyZeroWeightInvariance:
    """EfficientDiD's DR (covariate) estimate is invariant to zero-weight padding.

    Adding survey rows with weight 0 carries no information, so the point estimate
    must not change. Both auto-selectors on the covariate path key off the
    positive-weight support, so two distinct paths are covered:

    - **Just-identified (H=1)** — ``test_..._invariant``: pins the sieve ORDER
      selection. The never-treated comparison group has 240 positive-weight units
      (floor(240^{1/5}) = 2); padding it with 60 zero-weight units would push the
      raw count to 300 (floor = 3) under the buggy raw-count selection and select
      the genuinely-cubic conditional mean (CI codex P0, round 1). At H=1
      ``compute_per_unit_weights`` short-circuits to 1, so the kernel/bandwidth
      path is NOT exercised here.
    - **Overidentified (H>1)** — ``test_..._invariant_overidentified``: pins the
      auto Silverman BANDWIDTH for the kernel-smoothed ``Omega*(X)``. With H>1 the
      efficient weights depend on ``Omega*(X)``, whose auto bandwidth must ignore
      zero-weight rows — else extreme-covariate padding inflates the unweighted std
      and silently moves ``ATT(g,t)`` (CI codex P0, round 2).
    """

    def _panel(self, seed=0):
        rng = np.random.default_rng(seed)
        rows = []
        uid = 0

        def add(n, ft, weight, fe_sd, noise_sd):
            nonlocal uid
            for _ in range(n):
                x1 = rng.uniform(-2.0, 2.0)
                ufe = rng.normal(0.0, fe_sd)
                cubic = 1.3 * x1**3  # nonlinear conditional trend (needs degree 3)
                for t in (1, 2):
                    treated_now = np.isfinite(ft) and t >= ft
                    y = (
                        ufe
                        + 0.3 * (t - 1)
                        + cubic * (t - 1)
                        + (2.0 if treated_now else 0.0)
                        + rng.normal(0.0, noise_sd)
                    )
                    rows.append((uid, t, ft, y, x1, weight))
                uid += 1

        add(120, 2.0, 1.0, 0.5, 0.3)  # treated cohort
        add(240, np.inf, 1.0, 0.5, 0.3)  # real never-treated (positive weight)
        base = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "y", "x1", "w"])
        n_base_rows = len(rows)
        add(60, np.inf, 0.0, 3.0, 3.0)  # zero-weight padded controls (wild outcomes)
        padded = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "y", "x1", "w"])
        # ``base`` is exactly the positive-weight subset of ``padded``.
        assert (padded["w"].to_numpy()[:n_base_rows] > 0).all()
        return base, padded

    def test_zero_weight_padding_leaves_att_invariant(self):
        from diff_diff.survey import SurveyDesign

        base, padded = self._panel(seed=0)

        def fit(df):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return EfficientDiD(pt_assumption="all").fit(
                    df,
                    "y",
                    "unit",
                    "time",
                    "first_treat",
                    covariates=["x1"],
                    survey_design=SurveyDesign(weights="w"),
                )

        r_filtered = fit(base)
        r_padded = fit(padded)
        # The DR point estimate is exactly invariant to zero-weight padding (the
        # sieve-selection fix): the WLS fit, the weighted RSS, and now the order
        # selection are all keyed off the positive-weight support. NOTE this
        # single-date fixture is just-identified (H=1 per cell), so
        # ``compute_per_unit_weights`` short-circuits to 1 and the kernel/bandwidth
        # path is NOT exercised here — the overidentified test below covers that.
        np.testing.assert_allclose(r_padded.att, r_filtered.att, atol=1e-9, rtol=0.0)
        # The SE is invariant up to a tiny finite-sample DOF correction: the shared
        # survey sandwich (compute_survey_vcov / _compute_stratified_psu_meat) counts
        # zero-weight units as PSUs in its n_psu/(n_psu-1)-style correction. The
        # weighted scores themselves are zero for zero-weight rows, so this is a
        # second-order (~2e-4 relative) cross-cutting survey-infra effect, NOT the
        # sieve selection (tracked in TODO.md).
        np.testing.assert_allclose(r_padded.se, r_filtered.se, rtol=2e-3, atol=0.0)

    def _overid_panel(self, seed=0):
        """Staggered panel (cohorts 2 & 3 + never-treated, 4 periods) whose PT-All
        cells are OVERIDENTIFIED (H > 1): each ATT(g,t) has several admissible
        (g', t_pre) comparison moments, so ``compute_per_unit_weights`` forms the
        inverse-Omega* efficient combination rather than short-circuiting to 1 —
        i.e. the kernel-smoothed Omega*(X) and its auto Silverman bandwidth ARE on
        the path. The zero-weight padded units carry EXTREME covariates so that any
        bandwidth dependence on zero-weight rows is forced to show up (an extreme
        x1 inflates the unweighted std -> a larger auto bandwidth -> different
        Omega*)."""
        rng = np.random.default_rng(seed)
        rows = []
        uid = 0

        def add(n, ft, weight, xlo, xhi, fe_sd, noise_sd):
            nonlocal uid
            for _ in range(n):
                x1 = rng.uniform(xlo, xhi)
                ufe = rng.normal(0.0, fe_sd)
                for t in (1, 2, 3, 4):
                    trend = 0.3 * (t - 1) + (0.5 * x1 + 0.3 * x1**2) * (t - 1)  # nonlinear Y(0)
                    treated_now = np.isfinite(ft) and t >= ft
                    y = ufe + trend + (2.0 if treated_now else 0.0) + rng.normal(0.0, noise_sd)
                    rows.append((uid, t, ft, y, x1, weight))
                uid += 1

        add(90, 2.0, 1.0, -2.0, 2.0, 0.5, 0.3)  # cohort 2
        add(90, 3.0, 1.0, -2.0, 2.0, 0.5, 0.3)  # cohort 3
        add(140, np.inf, 1.0, -2.0, 2.0, 0.5, 0.3)  # never-treated
        base = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "y", "x1", "w"])
        n_base_rows = len(rows)
        # zero-weight padded never-treated units with EXTREME covariates (x1 ~ [40, 60])
        add(40, np.inf, 0.0, 40.0, 60.0, 3.0, 3.0)
        padded = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "y", "x1", "w"])
        assert (padded["w"].to_numpy()[:n_base_rows] > 0).all()
        return base, padded

    def test_zero_weight_padding_leaves_att_invariant_overidentified(self):
        # Overidentified (H>1) DR survey path with the AUTO Silverman bandwidth
        # (kernel_bandwidth=None): the auto bandwidth must ignore zero-weight rows,
        # else extreme-covariate padding inflates the unweighted std, widens the
        # kernel, changes Omega*(X) and the per-unit efficient weights, and silently
        # moves ATT(g,t). This FAILS under a raw (all-row) bandwidth and passes once
        # the bandwidth is keyed off the positive-weight support.
        from diff_diff.survey import SurveyDesign

        base, padded = self._overid_panel(seed=0)

        def fit(df):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return EfficientDiD(pt_assumption="all").fit(
                    df,
                    "y",
                    "unit",
                    "time",
                    "first_treat",
                    covariates=["x1"],
                    survey_design=SurveyDesign(weights="w"),
                )

        r_filtered = fit(base)
        r_padded = fit(padded)
        # Staggered multi-cohort design with a never-treated comparison -> PT-All
        # cells are overidentified (the kernel/bandwidth path is live).
        assert len(r_filtered.groups) >= 2
        # Exact point-estimate invariance per (g,t) and overall.
        for k, info in r_filtered.group_time_effects.items():
            np.testing.assert_allclose(
                r_padded.group_time_effects[k]["effect"], info["effect"], atol=1e-9, rtol=0.0
            )
        np.testing.assert_allclose(r_padded.att, r_filtered.att, atol=1e-9, rtol=0.0)
        # SE invariant up to the same second-order survey-vcov DOF correction.
        np.testing.assert_allclose(r_padded.se, r_filtered.se, rtol=2e-3, atol=0.0)


# ---------------------------------------------------------------------------
# One never-treated moment under PT-All (Eq 3.11 stacks noncollinear moments)
# ---------------------------------------------------------------------------


def _score_covariance(pairs, wide, masks, period_to_col, y1_col, fractions, g, t, ddof):
    """``Omega*`` built independently of the five-term formula: the covariance of
    each group's COMPLETE per-unit score vector, summed over groups.

    For the moment ``(g', t_pre)`` of Eq 3.9 a unit contributes, by group:

    - the target cohort ``g``: ``(Y_t - Y_1) - 1{g' = g} (Y_tpre - Y_1)``;
    - the never-treated: ``(Y_t - Y_tpre) + 1{g' = inf} (Y_tpre - Y_1)``;
    - another cohort ``c``: ``1{g' = c} (Y_tpre - Y_1)``.

    Groups are independent, so ``Omega*[j, k] = sum_c Cov_c(S_j, S_k) / pi_c``.
    """
    t_col = period_to_col[t]
    omega = np.zeros((len(pairs), len(pairs)))
    for c, mask in masks.items():
        y = wide[mask]
        scores = np.zeros((y.shape[0], len(pairs)))
        for j, (gp, tpre) in enumerate(pairs):
            p_col = period_to_col[tpre]
            if c == g:
                scores[:, j] = y[:, t_col] - y[:, y1_col]
                if gp == g:
                    scores[:, j] -= y[:, p_col] - y[:, y1_col]
            elif np.isinf(c):
                scores[:, j] = y[:, t_col] - y[:, p_col]
                if np.isinf(gp):
                    scores[:, j] += y[:, p_col] - y[:, y1_col]
            elif gp == c:
                scores[:, j] = y[:, p_col] - y[:, y1_col]
        omega += np.atleast_2d(np.cov(scores, rowvar=False, ddof=ddof)) / fractions[c]
    return omega


def _eight_path_panel(effect=2.0):
    """Periods 0, 1, 2; a cohort adopting at 2 and never-treated units; each group
    holds all eight +/-1 outcome paths, so every within-group moment is exact."""
    from itertools import product

    paths = np.array(list(product([-1.0, 1.0], repeat=3)))
    wide = np.vstack([paths, paths])
    cohort = np.concatenate([np.full(8, 2.0), np.full(8, np.inf)])
    wide[:8, 2] += effect
    return wide, cohort


def _long_frame(wide, cohort, periods):
    rows = []
    for u in range(wide.shape[0]):
        for j, p in enumerate(periods):
            rows.append(
                {
                    "unit": u,
                    "time": p,
                    "first_treat": 0 if np.isinf(cohort[u]) else int(cohort[u]),
                    "y": wide[u, j],
                }
            )
    return pd.DataFrame(rows)


def _cell_inputs(wide, cohort, groups, periods):
    masks = {float(g): cohort == g for g in groups}
    masks[np.inf] = np.isinf(cohort)
    fractions = {c: float(m.mean()) for c, m in masks.items()}
    period_to_col = {float(p): i for i, p in enumerate(periods)}
    return masks, fractions, period_to_col


class TestNeverTreatedMoment:
    """Under PT-All the never-treated comparison is ONE moment, ``(inf, period_1)``.

    Every ``(inf, t_pre)`` moment of Eq 3.9 is the same long difference-in-differences
    (its two never-treated terms telescope), and Eq 3.12 treats those two terms as if
    they came from different groups, so stacking one per ``t_pre`` gave a wrong
    ``Omega*`` and inefficient weights. With the single pair at ``period_1`` the
    third term vanishes and Eq 3.12 is exact, which these tests check against a
    covariance built from each group's complete score vector.
    """

    PERIODS = [0.0, 1.0, 2.0]

    def _builders(self):
        from diff_diff.efficient_did_weights import _omega_star_nocov_gram

        return {"loop": compute_omega_star_nocov, "gram": _omega_star_nocov_gram}

    @pytest.mark.parametrize("builder", ["loop", "gram"])
    def test_omega_equals_the_covariance_of_complete_scores(self, builder):
        wide, cohort = _eight_path_panel()
        masks, fractions, p2c = _cell_inputs(wide, cohort, [2.0], self.PERIODS)
        pairs = enumerate_valid_triples(2.0, [2.0], self.PERIODS, 0.0, "all")
        got = self._builders()[builder](
            target_g=2.0,
            target_t=2.0,
            valid_pairs=pairs,
            outcome_wide=wide,
            cohort_masks=masks,
            never_treated_mask=masks[np.inf],
            period_to_col=p2c,
            period_1_col=0,
            cohort_fractions=fractions,
        )
        want = _score_covariance(pairs, wide, masks, p2c, 0, fractions, 2.0, 2.0, ddof=1)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("builder", ["loop", "gram"])
    def test_omega_equals_score_covariance_on_a_staggered_panel(self, builder):
        """The identity is algebraic (bilinearity of the sample covariance), so it
        holds on arbitrary data for every cell's production pair set."""
        rng = np.random.default_rng(11)
        periods = [float(p) for p in range(1, 7)]
        cohort = np.concatenate(
            [np.full(30, 3.0), np.full(25, 5.0), np.full(20, 6.0), np.full(35, np.inf)]
        )
        wide = rng.normal(size=(cohort.size, len(periods))).cumsum(axis=1)
        groups = [3.0, 5.0, 6.0]
        masks, fractions, p2c = _cell_inputs(wide, cohort, groups, periods)
        for g in groups:
            pairs = enumerate_valid_triples(g, groups, periods, 1.0, "all")
            assert len(pairs) > 2
            for t in (2.0, 4.0, 6.0):
                got = self._builders()[builder](
                    target_g=g,
                    target_t=t,
                    valid_pairs=pairs,
                    outcome_wide=wide,
                    cohort_masks=masks,
                    never_treated_mask=masks[np.inf],
                    period_to_col=p2c,
                    period_1_col=0,
                    cohort_fractions=fractions,
                )
                want = _score_covariance(pairs, wide, masks, p2c, 0, fractions, g, t, ddof=1)
                np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10, err_msg=f"{g}, {t}")

    @pytest.mark.parametrize("omega_ridge", [0.0, None])
    def test_efficient_weights_are_one_half_each(self, omega_ridge):
        """Long and short difference-in-differences with unit-variance iid paths:
        both have variance ``2/pi_g + 2/pi_inf`` and covariance half of that, so
        the efficient combination is the simple average."""
        wide, cohort = _eight_path_panel()
        df = _long_frame(wide, cohort, [0, 1, 2])
        kwargs = {} if omega_ridge is None else {"omega_ridge": omega_ridge}
        res = EfficientDiD(pt_assumption="all", **kwargs).fit(
            df, "y", "unit", "time", "first_treat"
        )
        (weights,) = [w for (g, t), w in res.efficient_weights.items() if (g, t) == (2, 2)]
        np.testing.assert_allclose(weights, [0.5, 0.5], atol=1e-5)
        (cell,) = [v for (g, t), v in res.group_time_effects.items() if (g, t) == (2, 2)]
        assert cell["effect"] == pytest.approx(2.0, abs=1e-9)

    def test_conditional_builders_equal_the_score_covariance(self):
        """Covariate path. With constant inverse propensities and a bandwidth far
        wider than the covariate's range the Gaussian kernel is uniform, so the
        kernel covariance is the plain within-group covariance divided by n."""
        from diff_diff.efficient_did_covariates import (
            _assemble_omega_tile,
            _build_group_kcov_table,
            _collect_kcov_specs,
            _kernel_weights_matrix,
            compute_omega_star_conditional,
        )

        wide, cohort = _eight_path_panel()
        masks, fractions, p2c = _cell_inputs(wide, cohort, [2.0], self.PERIODS)
        pairs = enumerate_valid_triples(2.0, [2.0], self.PERIODS, 0.0, "all")
        n = wide.shape[0]
        x = np.linspace(-1.0, 1.0, n).reshape(-1, 1)  # order-1 values
        bandwidth = 1e6
        s_hat = {c: np.full(n, 1.0 / fractions[c]) for c in masks}
        want = _score_covariance(pairs, wide, masks, p2c, 0, fractions, 2.0, 2.0, ddof=0)

        dense = compute_omega_star_conditional(
            target_g=2.0,
            target_t=2.0,
            valid_pairs=pairs,
            outcome_wide=wide,
            cohort_masks=masks,
            never_treated_mask=masks[np.inf],
            period_to_col=p2c,
            period_1_col=0,
            cohort_fractions=fractions,
            covariate_matrix=x,
            s_hat_cache=s_hat,
            bandwidth=bandwidth,
        )
        np.testing.assert_allclose(dense, np.broadcast_to(want, dense.shape), atol=1e-9)

        spec = {"g": 2.0, "t": 2.0, "t_col": 2, "y1_col": 0, "pairs": pairs}
        registry, cell_asm = _collect_kcov_specs([spec], p2c, np.inf)
        tables = {
            gkey: _build_group_kcov_table(
                _kernel_weights_matrix(x, x[masks[gkey]], bandwidth),
                wide[masks[gkey]],
                reg,
                s_hat[gkey],
            )
            for gkey, reg in registry.items()
        }
        tiled = _assemble_omega_tile(cell_asm[(2.0, 2.0)], tables, 2.0, np.inf, n)
        np.testing.assert_allclose(tiled, np.broadcast_to(want, tiled.shape), atol=1e-9)


class TestHausmanCalibration:
    """Theorem A.1 writes the variance of ``ES_post - ES_all`` as
    ``Var(ES_post) - Var(ES_all)``, which holds only when the PT-All estimator is
    efficient. With one never-treated moment and exact weights it is (first test,
    the detector for the redundant-moment defect). The pretest itself uses the
    covariance of the paired influence-function differences, which is the
    variance of the contrast whether or not the weights are exactly efficient
    (the remaining tests)."""

    @staticmethod
    def _panel(rng, n_per_group):
        wide = rng.standard_normal((2 * n_per_group, 3))
        cohort = np.concatenate([np.full(n_per_group, 2.0), np.full(n_per_group, np.inf)])
        wide[:n_per_group, 2] += 1.0
        return _long_frame(wide, cohort, [0, 1, 2])

    def test_variance_of_the_difference_is_the_difference_of_variances(self):
        df = self._panel(np.random.default_rng(3), 60)
        eif = {}
        for assumption in ("all", "post"):
            # An algebraic identity of influence values that use the in-sample weights:
            # the fit's own ones use weights estimated without the unit (#1367).
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(LeaveOutScores, "eif", lambda *args: None)
                res = EfficientDiD(pt_assumption=assumption, omega_ridge=0.0).fit(
                    df, "y", "unit", "time", "first_treat", store_eif=True
                )
            (eif[assumption],) = [
                v for (g, t), v in res.influence_functions.items() if (g, t) == (2, 2)
            ]
        paired = float(np.mean((eif["post"] - eif["all"]) ** 2))
        difference = float(np.mean(eif["post"] ** 2) - np.mean(eif["all"] ** 2))
        assert paired > 0
        assert difference == pytest.approx(paired, rel=1e-10)

    @pytest.mark.slow
    def test_null_distribution_has_nominal_size(self):
        """600 seeded panels on which PT-All holds. With the difference-of-variances
        form and the redundant never-treated moments the statistic was 2/3 of a
        chi-square(1): mean 0.66, 1.2% rejections at the 5% level."""
        stats, rejections = [], 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for rep in range(600):
                df = self._panel(np.random.default_rng(20260 + rep), 100)
                pretest = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
                assert pretest.df == 1
                stats.append(pretest.statistic)
                rejections += pretest.p_value < 0.05
        assert 0.85 < float(np.mean(stats)) < 1.15
        assert 0.02 < rejections / 600 < 0.08

    @staticmethod
    def _collinear_panel(seed, n_per_group=100, eps=1e-3):
        """Three periods, period 1 within ``eps`` of period 0: the long and the
        short difference-in-differences are nearly the same moment, so the
        default ridge changes the PT-All weights materially."""
        z = np.random.default_rng(seed).standard_normal((2 * n_per_group, 3))
        y0 = z[:, 0]
        y1 = y0 + eps * z[:, 1]
        wide = np.column_stack([y0, y1, y1 + z[:, 2]])
        cohort = np.concatenate([np.full(n_per_group, 2.0), np.full(n_per_group, np.inf)])
        return _long_frame(wide, cohort, [0, 1, 2])

    @pytest.mark.parametrize("seed", [5, 6])
    def test_statistic_does_not_depend_on_the_ridge(self, seed):
        """With one horizon the contrast is a multiple of the difference between
        the two moments, so ``delta^2 / Var(delta)`` hardly depends on the PT-All
        weights (not at all if their estimation is ignored, #1367). The
        difference-of-variances form did: 0.004 against 0.013 and 0.054 against
        0.257 on these two panels."""
        df = self._collinear_panel(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ridged = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
            exact = EfficientDiD.hausman_pretest(
                df, "y", "unit", "time", "first_treat", omega_ridge=0.0
            )
        assert exact.df == 1 and ridged.df == 1 and exact.statistic > 0
        assert ridged.statistic == pytest.approx(exact.statistic, rel=1e-2)
        assert ridged.p_value == pytest.approx(exact.p_value, rel=1e-2)

    def test_contrast_with_no_cluster_variation_is_inconclusive(self):
        """64 clusters of eight units, periods 0-4, adoption at 3. Within every
        cluster the two horizon contrasts cancel to (-1, 1) with no variation
        across clusters, so the cluster-level variance has a zero direction that
        carries a contrast of about 1.41. The test of the retained direction gave
        p = 0.999996 and recommended PT-All; the pretest now warns and is
        inconclusive. The unit-level test of the same panel is unaffected."""
        import itertools

        rows = []
        unit = 0
        cl = 0
        for treated in (1, 0):
            for k in range(32):
                b = 1 if k % 2 == 0 else -1
                for a, c, e in itertools.product((-1, 1), repeat=3):
                    path = (0, a + 2 * treated, b + treated, c + 2 * treated, a + e + 2 * treated)
                    for t, y in enumerate(path):
                        rows.append(
                            {
                                "unit": unit,
                                "time": t,
                                "first_treat": 3 if treated else 0,
                                "y": float(y),
                                "cl": cl,
                            }
                        )
                    unit += 1
                cl += 1
        df = pd.DataFrame(rows)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clustered = EfficientDiD.hausman_pretest(
                df, "y", "unit", "time", "first_treat", cluster="cl"
            )
        assert any("no estimated sampling variation" in str(w.message) for w in caught)
        assert clustered.recommendation == "inconclusive"
        assert np.isnan(clustered.statistic) and np.isnan(clustered.p_value)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            plain = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
        assert not any("no estimated sampling variation" in str(w.message) for w in caught)
        assert plain.df == 2 and plain.reject

    def test_untestable_contrast_warns_even_when_no_direction_is_retained(self):
        """Periods 0-2, adoption at 2, 32 + 32 clusters of four units whose
        cluster sums of the paired score differences are all zero: the cluster
        covariance has rank 0, yet the contrast is not zero. That used to return
        "inconclusive" silently, exactly as coinciding fits do; it now warns."""
        import itertools

        rows = []
        unit = 0
        cl = 0
        for treated in (1, 0):
            for _ in range(32):
                for a, b in itertools.product((-1, 1), repeat=2):
                    path = (0.0, a + 1.0 * treated, b + a + 2.0 * treated)
                    for t, y in enumerate(path):
                        rows.append(
                            {
                                "unit": unit,
                                "time": t,
                                "first_treat": 2 if treated else 0,
                                "y": y,
                                "cl": cl,
                            }
                        )
                    unit += 1
                cl += 1
        df = pd.DataFrame(rows)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat", cluster="cl")
        assert any("no estimated sampling variation" in str(w.message) for w in caught)
        assert res.recommendation == "inconclusive" and res.df == 0

    def test_coinciding_fits_are_inconclusive_without_the_untestable_warning(self):
        """Periods 1-3, adoption at 2: every post-treatment cell has only the
        never-treated moment, whose baseline is PT-Post's, so the two fits
        coincide and the pretest is inconclusive with no warning about an
        untestable contrast."""
        rng = np.random.default_rng(3)
        rows = []
        for u in range(200):
            g = 2 if u < 100 else 0
            level = rng.normal()
            for t in (1, 2, 3):
                y = level + 0.3 * t + rng.normal() + (2.0 if g and t >= g else 0.0)
                rows.append({"unit": u, "time": t, "first_treat": g, "y": y})
        df = pd.DataFrame(rows)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
        assert not any("no estimated sampling variation" in str(w.message) for w in caught)
        assert res.recommendation == "inconclusive" and np.isnan(res.statistic)

    @pytest.mark.parametrize("scale", [1e-4, 1e-8, 1e6])
    def test_rank_rule_does_not_depend_on_outcome_units(self, scale):
        """A near-collinear panel with a small pre-period gap for the treated
        cohort. The contrast's variance scales with the square of the outcome's
        units; an absolute eigenvalue floor of 1e-15 dropped it at a scale of 1e-4
        and returned df=0, "inconclusive". The rank rule is relative to the two
        estimators' own variances, so the test is the same in any units."""
        df = self._collinear_panel(6, eps=1e-4)
        # treated cohort only (never-treated units are labelled 0)
        df.loc[(df["first_treat"] == 2) & (df["time"] == 1), "y"] += 4e-5
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
            scaled = EfficientDiD.hausman_pretest(
                df.assign(y=df["y"] * scale), "y", "unit", "time", "first_treat"
            )
        assert base.df == 1 and base.reject and base.recommendation == "pt_post"
        assert scaled.df == base.df
        assert scaled.statistic == pytest.approx(base.statistic, rel=1e-8)
        assert scaled.p_value == pytest.approx(base.p_value, rel=1e-8)
        assert scaled.recommendation == base.recommendation

    @pytest.mark.slow
    def test_null_distribution_with_nearly_collinear_periods(self):
        """300 seeded null panels where the ridge binds. The difference-of-variances
        form gave a statistic in only 260 of them, with mean 0.51 and 1.9%
        rejections at the 5% level."""
        stats, rejections = [], 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for rep in range(300):
                pretest = EfficientDiD.hausman_pretest(
                    self._collinear_panel(700 + rep), "y", "unit", "time", "first_treat"
                )
                assert pretest.df == 1
                stats.append(pretest.statistic)
                rejections += pretest.p_value < 0.05
        assert 0.8 < float(np.mean(stats)) < 1.25
        assert 0.02 < rejections / 300 < 0.10

    @staticmethod
    def _staggered_null_panel(seed, n_per_group=60):
        wide = np.cumsum(np.random.default_rng(seed).standard_normal((3 * n_per_group, 7)), axis=1)
        return _long_frame(wide, np.tile([3.0, 5.0, np.inf], n_per_group), list(range(7)))

    @pytest.mark.parametrize("seed", [40, 43])
    def test_staggered_variance_is_positive_definite(self, seed):
        """On these two panels the difference of the two estimated covariances had
        a negative eigenvalue, so the pretest warned and tested 3 of 4 horizons. A
        covariance of differences is a Gram matrix: all 4 horizons, no warning."""
        df = self._staggered_null_panel(seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pretest = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
        assert not [w for w in caught if "eigenvalue" in str(w.message)]
        assert len(pretest.gt_details) == 4
        assert pretest.df == 4
        assert np.isfinite(pretest.statistic) and 0.0 <= pretest.p_value <= 1.0

    def test_one_cluster_per_unit_is_the_unit_level_test_rescaled(self):
        """Clustering by the unit itself aggregates nothing; only the
        ``n / (n - 1)`` small-sample factor of the cluster covariance remains, and
        its centring: the PT-All influence values add up to zero only nearly (#1367)."""
        df = self._staggered_null_panel(41)
        df["own_cluster"] = df["unit"]
        n = df["unit"].nunique()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plain = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
            clustered = EfficientDiD.hausman_pretest(
                df, "y", "unit", "time", "first_treat", cluster="own_cluster"
            )
        assert clustered.df == plain.df
        assert clustered.statistic == pytest.approx(plain.statistic * (n - 1) / n, rel=1e-3)

    @pytest.mark.slow
    def test_clustered_null_distribution_has_nominal_size(self):
        """200 seeded null panels with shocks shared within 40 clusters of 6 units.
        The contrast's variance is taken from cluster sums of the paired
        differences, so it does not rely on weights that are optimal only against
        the unit-level covariance."""
        stats, rejections = [], 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for rep in range(200):
                rng = np.random.default_rng(9100 + rep)
                n_clusters, size = 40, 6
                shared = np.repeat(rng.standard_normal((n_clusters, 3)), size, axis=0)
                wide = shared + rng.standard_normal((n_clusters * size, 3))
                treated_cluster = np.repeat(np.arange(n_clusters) % 2 == 0, size)
                cohort = np.where(treated_cluster, 2.0, np.inf)
                df = _long_frame(wide, cohort, [0, 1, 2])
                df["cl"] = df["unit"] // size
                pretest = EfficientDiD.hausman_pretest(
                    df, "y", "unit", "time", "first_treat", cluster="cl"
                )
                assert pretest.df == 1
                stats.append(pretest.statistic)
                rejections += pretest.p_value < 0.05
        assert 0.75 < float(np.mean(stats)) < 1.3
        assert 0.02 < rejections / 200 < 0.11


# ---------------------------------------------------------------------------
# Eq 3.10 - covariate-path scores are centred on (G_g / pi_g) ATT(g, t)
# ---------------------------------------------------------------------------


def _covariate_panel(seed, n_per_group=100, effect=2.0, noise=1.0, shift=0.0):
    """Periods 0, 1, 2; a cohort adopting at 2 and never-treated units; one
    unit-level covariate that moves the outcome trend for everyone, so parallel
    trends holds conditionally on it. ``shift`` is added to every treated
    post-treatment outcome on top of ``effect``."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    x = rng.standard_normal(n)
    level = rng.standard_normal(n)
    eps = rng.standard_normal((n, 3))
    rows = []
    for i in range(n):
        treated = i < n_per_group
        for t in (0, 1, 2):
            y = level[i] + 0.3 * t + 0.5 * x[i] * t + noise * eps[i, t]
            if treated and t == 2:
                y += effect + shift
            rows.append(
                {"unit": i, "time": t, "first_treat": 2 if treated else 0, "y": y, "x": x[i]}
            )
    return pd.DataFrame(rows)


_COV_FIT = dict(outcome="y", unit="unit", time="time", first_treat="first_treat", covariates=["x"])


def _fit_cov(df, assumption, omega_ridge, **fit_kwargs):
    kwargs = {} if omega_ridge is None else {"omega_ridge": omega_ridge}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return EfficientDiD(pt_assumption=assumption, **kwargs).fit(df, **_COV_FIT, **fit_kwargs)


@pytest.mark.parametrize("assumption", ["all", "post"])
@pytest.mark.parametrize("omega_ridge", [0.0, None], ids=["dense", "tiled"])
class TestCovariateScoreCentring:
    """The influence function of ``ATT(g, t)`` is ``Y_tilde - (G_g / pi_g) ATT``
    (Eq 3.10): the cohort share is estimated too, and its contribution cancels
    the part of the score that only reflects the size of the effect. Centring on
    the scalar ATT instead leaves ``ATT (G_g / pi_g - 1)`` in every score, an
    extra variance of ``ATT^2 (1 - pi_g) / pi_g`` that has nothing to do with
    sampling noise."""

    @rounding_screen_off()  # pins the arithmetic, not what is reported
    def test_noiseless_constant_effect_leaves_no_effect_sized_variance(
        self, assumption, omega_ridge
    ):
        """With no noise the scores carry nothing but roundoff, so the SE is at
        roundoff level instead of the 0.1414 scalar centring adds. This pins the
        size of the SE only: a roundoff-level SE is not usable for inference, and
        ``fit()`` reports it as NaN (``tests/test_rounding_level_se.py``)."""
        res = _fit_cov(_covariate_panel(1, noise=0.0), assumption, omega_ridge)
        (cell,) = [v for (g, t), v in res.group_time_effects.items() if (g, t) == (2, 2)]
        assert cell["effect"] == pytest.approx(2.0, abs=1e-8)
        # scalar centring gives |ATT| sqrt((1 - pi) / (pi n)) = 2 / sqrt(200) = 0.1414
        assert cell["se"] < 1e-8
        assert res.se < 1e-8

    def test_standard_errors_do_not_depend_on_the_size_of_the_effect(self, assumption, omega_ridge):
        """Adding a constant to every treated post-treatment outcome moves the
        ATT by that constant and nothing else. Two moments per cell, so Omega* is
        well conditioned; the tolerance covers the shift changing the rounding of
        the differences that enter it."""
        base = _fit_cov(_covariate_panel(2), assumption, omega_ridge)
        moved = _fit_cov(_covariate_panel(2, shift=10.0), assumption, omega_ridge)
        assert moved.att == pytest.approx(base.att + 10.0, abs=1e-6)
        for key, cell in base.group_time_effects.items():
            other = moved.group_time_effects[key]
            assert other["se"] == pytest.approx(cell["se"], rel=1e-6), key
        assert moved.se == pytest.approx(base.se, rel=1e-6)

    def test_influence_functions_average_to_zero(self, assumption, omega_ridge):
        """Regression guard (scalar centring also averaged to zero)."""
        res = _fit_cov(_covariate_panel(3), assumption, omega_ridge, store_eif=True)
        for key, eif in res.influence_functions.items():
            assert abs(float(np.mean(eif))) < 1e-10, key


@pytest.mark.parametrize("omega_ridge", [0.0, None], ids=["dense", "tiled"])
def test_pt_post_covariate_se_matches_callaway_santanna_dr(omega_ridge):
    """Under PT-Post the estimator is the single-baseline doubly robust DiD, so its
    standard error has to agree with Callaway-Sant'Anna's DR one whatever the size
    of the effect. With scalar centring it was 0.72 against 0.21 on this panel."""
    df = _covariate_panel(4, effect=10.0)
    edid = _fit_cov(df, "post", omega_ridge)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cs = CallawaySantAnna(estimation_method="dr").fit(
            df, outcome="y", unit="unit", time="time", first_treat="first_treat", covariates=["x"]
        )
    assert edid.att == pytest.approx(cs.att, abs=0.05)
    assert edid.se == pytest.approx(cs.se, rel=0.05)


def _units_panel(scale=1.0, level=6.0, noise=1.0, far=False):
    """120 units, cohorts 4 and 6 and never treated, eight periods. ``far`` puts two units
    at covariate values that no other unit comes near."""
    rng = np.random.default_rng(1)
    n, periods = 120, np.arange(1, 9)
    units = pd.DataFrame(
        dict(
            unit=np.arange(n),
            first_treat=np.resize([0, 4, 6], n),
            x=rng.normal(size=n),
            w=rng.uniform(0.5, 2.0, size=n),
            cl=np.arange(n) // 4,
            stratum=np.arange(n) % 3,
            a=rng.normal(size=n),
        )
    )
    if far:
        units.loc[[7, 8], "x"] = [60.0, -60.0]
    df = units.merge(pd.DataFrame(dict(time=periods)), how="cross")
    on = (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])
    y = level + df["a"] + 0.05 * df["time"] + 0.5 * on + noise * rng.normal(size=len(df))
    return df.assign(y=scale * y)


_UNITS_DESIGN = SurveyDesign(weights="w", strata="stratum")
_UNITS_FITS = {
    "plain": ({}, {}),
    "unregularised": ({"omega_ridge": 0.0}, {}),
    "survey": ({}, {"survey_design": _UNITS_DESIGN}),
    "cluster": ({"cluster": "cl"}, {}),
    "bootstrap": ({"n_bootstrap": 59, "seed": 1}, {}),
    "covariates": ({}, {"covariates": ["x"]}),
    "covariates-unregularised": ({"omega_ridge": 0.0}, {"covariates": ["x"]}),
    "covariates-survey": ({}, {"covariates": ["x"], "survey_design": _UNITS_DESIGN}),
    "covariates-cluster-bootstrap": (
        {"cluster": "cl", "n_bootstrap": 59, "seed": 1},
        {"covariates": ["x"]},
    ),
}


class TestOutcomeUnits:
    """REGISTRY "Numerical conventions": the units of the outcome rescale the result."""

    @staticmethod
    def _fit(df, est=None, fit=None):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = EfficientDiD(**(est or {})).fit(
                df, "y", "unit", "time", "first_treat", **(fit or {})
            )
            es = res.aggregate("event_study").to_dataframe()
        return res, es, [str(w.message) for w in caught]

    @pytest.mark.parametrize("scale", [1e-12, 1e-8, 1e-5, 1e8, 1e12])
    @pytest.mark.parametrize("design", list(_UNITS_FITS))
    def test_rescaled_outcome_rescales_the_result(self, design, scale):
        est, fit = _UNITS_FITS[design]
        base, base_es, _ = self._fit(_units_panel(), est, fit)
        res, es, messages = self._fit(_units_panel(scale), est, fit)
        assert not any("uniform weights" in m for m in messages)
        assert res.att / scale == pytest.approx(base.att, rel=1e-7)
        assert res.se / scale == pytest.approx(base.se, rel=1e-7)
        assert res.p_value == pytest.approx(base.p_value, rel=1e-6)
        np.testing.assert_allclose(es["att"] / scale, base_es["att"], rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(es["se"] / scale, base_es["se"], rtol=1e-6)

    @pytest.mark.parametrize("covariates", [None, ["x"]])
    @pytest.mark.parametrize("scale", [1.0, 1e-5])
    def test_a_constant_added_to_the_outcome_changes_nothing(self, covariates, scale):
        base, _, _ = self._fit(_units_panel(scale), fit={"covariates": covariates})
        moved, _, _ = self._fit(_units_panel(scale, level=1e6), fit={"covariates": covariates})
        assert moved.att == pytest.approx(base.att, rel=1e-5)
        assert moved.se == pytest.approx(base.se, rel=1e-5)

    @pytest.mark.parametrize("omega_ridge", [0.0, 1e-6])
    @pytest.mark.parametrize("scale", [2.0**-24, 2.0**30])
    def test_units_far_out_in_the_covariate(self, omega_ridge, scale):
        """Powers of two rescale exactly, so the badly conditioned matrices of the
        far units cannot hide behind rounding."""
        fit = {"covariates": ["x"]}
        base, _, _ = self._fit(_units_panel(far=True), {"omega_ridge": omega_ridge}, fit)
        res, _, _ = self._fit(_units_panel(scale, far=True), {"omega_ridge": omega_ridge}, fit)
        assert res.att / scale == pytest.approx(base.att, rel=1e-9)
        assert res.se / scale == pytest.approx(base.se, rel=1e-9)

    @rounding_screen_off()  # pins the arithmetic, not what is reported
    @pytest.mark.parametrize("omega_ridge", [0.0, 1e-6])
    @pytest.mark.parametrize("scale", [1e-4, 1.0, 1e8])
    def test_a_unit_far_from_every_other_has_no_covariance(self, omega_ridge, scale):
        """Outcome changes are constant within the cohorts, so every covariance is 0 and the
        weights are uniform, also at the two treated units far out."""
        rows = []
        for unit in range(24):
            treated = unit >= 12
            x = {22: 8.9, 23: -8.9}.get(unit, 0.1 * (-1) ** unit)
            y = (0, 2, 6) if treated else (0, 1, 4)
            rows += [(unit, t + 1, 3 * treated, x, scale * y[t]) for t in range(3)]
        df = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "x", "y"])
        est = {"omega_ridge": omega_ridge, "kernel_bandwidth": 1.0, "sieve_k_max": 1}
        res = self._fit(df, est, {"covariates": ["x"]})[0]
        assert res.att / scale == pytest.approx(1.5, abs=1e-9)
        assert res.se / scale < 1e-9

    @staticmethod
    def _cancelling_panel(scale, small, near=0.0):
        """Three moments per cell that sum to a constant for every unit, up to ``near``."""
        rows = []
        for unit, (g, x, a, b) in enumerate(itertools.product([0, 4], [-1, 1], [1, -1], [1, -1])):
            y = [0.0, 2 * small * b, 3 * a + small * b, a + small * b + near * a + (g == 4)]
            rows += [(unit, t + 1, g, x, scale * y[t]) for t in range(4)]
        return pd.DataFrame(rows, columns=["unit", "time", "first_treat", "x", "y"])

    @rounding_screen_off()  # pins the arithmetic, not what is reported
    @pytest.mark.parametrize("covariates", [None, ["x"]])
    @pytest.mark.parametrize("scale", [2.0**-20, 7 * 2.0**-20, 1.0, 7.0, 100.0])
    @pytest.mark.parametrize("small", [2.0**-10, 2.0**-16, 2.0**-22])
    def test_moments_that_cancel_get_uniform_weights(self, small, covariates, scale):
        """The ones vector is in the null space of a rank-two Omega*. Rounding used to give
        weights in the thousands and an SE of several hundred outcome units. The smaller
        ``small``, the less the second eigenvector is determined."""
        df = self._cancelling_panel(scale, small)
        est = {"omega_ridge": 0.0, "kernel_bandwidth": 0.01 if covariates else None}
        cell = self._fit(df, est, {"covariates": covariates})[0].group_time_effects[(4, 4)]
        assert cell["effect"] / scale == pytest.approx(1.0, abs=1e-9)
        assert cell["se"] / scale < 1e-9

    @pytest.mark.parametrize("covariates", [None, ["x"]])
    @pytest.mark.parametrize("scale", [1.0, 7.0])
    def test_moments_that_almost_cancel_get_uniform_weights(self, covariates, scale):
        df = self._cancelling_panel(scale, 2.0**-16, near=1e-6)
        est = {"omega_ridge": 0.0, "kernel_bandwidth": 0.01 if covariates else None}
        cell = self._fit(df, est, {"covariates": covariates})[0].group_time_effects[(4, 4)]
        assert cell["effect"] / scale == pytest.approx(1.0, abs=1e-5)
        assert cell["se"] / scale == pytest.approx(5e-7, rel=1e-3)

    @pytest.mark.parametrize("scale", [1e-7, 1.0, 1e7])
    @pytest.mark.parametrize("level", [6.0, 1e6])
    def test_outcome_without_noise_keeps_uniform_weights(self, scale, level):
        res, _, messages = self._fit(_units_panel(scale, level=level, noise=0.0))
        assert any("Omega* matrix is all zeros; using uniform weights" in m for m in messages)
        assert res.att / scale == pytest.approx(0.5, abs=1e-8)
        for w in res.efficient_weights.values():
            np.testing.assert_array_equal(w, np.full(len(w), 1.0 / len(w)))

    @rounding_screen_off()  # pins the arithmetic, not what is reported
    @pytest.mark.parametrize("covariates", [None, ["x"]])
    @pytest.mark.parametrize("omega_ridge", [0.0, 1e-6])
    @pytest.mark.parametrize("factor, shift", [(1e9, 0.0), (1.0, 2e14)])
    @pytest.mark.parametrize("cohort, period", [(None, 8), (4, 5)])
    def test_outcomes_outside_the_moments_do_not_count(
        self, covariates, omega_ridge, factor, shift, cohort, period
    ):
        """No moment of cell (4, 4) uses period 8, or period 5 of cohort 4."""
        df = _units_panel()
        unused = df["time"] == period
        if cohort is not None:
            unused &= df["first_treat"] == cohort
        changed = df.assign(y=df["y"].where(~unused, factor * df["y"] + shift))
        est, fit = {"omega_ridge": omega_ridge}, {"covariates": covariates}
        base, res = (self._fit(d, est, fit)[0].group_time_effects[(4, 4)] for d in (df, changed))
        assert res["effect"] == pytest.approx(base["effect"], rel=1e-9)
        assert res["se"] == pytest.approx(base["se"], rel=1e-9)

    @rounding_screen_off()  # pins the arithmetic, not what is reported
    @pytest.mark.parametrize("covariates", [None, ["x"]])
    @pytest.mark.parametrize("omega_ridge", [0.0, 1e-6])
    @pytest.mark.parametrize("weight, jump", [(1e-14, 1e7), (1e-30, 1e14)])
    def test_units_with_almost_no_weight_do_not_count(self, covariates, omega_ridge, weight, jump):
        """Two units of cohort 4 with opposite jumps in period 4. They barely enter
        Omega*, so the cell keeps its efficient weights and does not move."""
        df = _units_panel(noise=0.03).assign(w=1.0)
        df.loc[df["unit"].isin([1, 4]), "w"] = weight
        sign = df["unit"].map({1: 1.0, 4: -1.0}).fillna(0.0) * (df["time"] == 4)
        est = {"omega_ridge": omega_ridge}
        fit = {"covariates": covariates, "survey_design": SurveyDesign(weights="w")}
        base, res = (
            self._fit(d, est, fit)[0].group_time_effects[(4, 4)]
            for d in (df, df.assign(y=df["y"] + jump * sign))
        )
        assert res["effect"] == pytest.approx(base["effect"], abs=0.05 * base["se"])
        assert res["se"] == pytest.approx(base["se"], rel=0.05)

    @pytest.mark.parametrize("covariates", [None, ["x"]])
    @pytest.mark.parametrize("omega_ridge", [0.0, 1e-6])
    def test_large_frequency_weights_do_not_overflow(self, covariates, omega_ridge):
        """Frequency weights keep their size, so the cutoff has to normalise them first."""
        design = SurveyDesign(weights="w", weight_type="fweight")
        est = {"omega_ridge": omega_ridge}
        if covariates:  # the defaults depend on the number of units
            est.update(kernel_bandwidth=1.0, sieve_k_max=1)
        fit = {"covariates": covariates, "survey_design": design}
        base, res = (
            self._fit(_units_panel(scale, level=1e5).assign(w=w), est, fit)[0].group_time_effects[
                (4, 4)
            ]
            for scale, w in ((1.0, 1.0), (1e100, 1e105))
        )
        assert res["effect"] / 1e100 == pytest.approx(base["effect"], rel=1e-6)

    def test_weights_need_a_finite_nonzero_denominator(self):
        den = np.array([np.nan, np.inf, -np.inf, 0.0, 1e-16, 1.0, -1.0])
        np.testing.assert_array_equal(weights_undefined(den, 1.0), [True] * 5 + [False] * 2)
        assert weights_undefined(float("nan"), 1.0)
        assert not weights_undefined(2.0, 1.0)

    @pytest.mark.parametrize("scale", [1e-6, 1e8])
    def test_hausman_pretest(self, scale):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base, res = (
                EfficientDiD.hausman_pretest(_units_panel(c), "y", "unit", "time", "first_treat")
                for c in (1.0, scale)
            )
        assert res.df == base.df
        assert res.statistic == pytest.approx(base.statistic, rel=1e-6)

    @pytest.mark.parametrize("omega_ridge", [0.0, 1e-6])
    @pytest.mark.parametrize("scale", [1e-30, 1e-10, 1e16, 1e30])
    def test_weights_do_not_depend_on_the_size_of_omega(self, omega_ridge, scale):
        omega = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 3.0]])
        expected = np.linalg.solve(omega, np.ones(3))
        expected /= expected.sum()
        w, _, _ = compute_efficient_weights(scale * omega, omega_ridge=omega_ridge)
        np.testing.assert_allclose(w, expected, atol=1e-5)
        per_unit = compute_per_unit_weights(scale * omega[None], omega_ridge=omega_ridge)
        np.testing.assert_allclose(per_unit[0], w, atol=1e-10)

    @pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
    def test_weights_without_a_solution_stay_uniform(self, scale):
        """``1' Omega^+ 1`` is zero: the ones vector spans the null space."""
        omega = scale * np.array([[1.0, -1.0], [-1.0, 1.0]])
        with pytest.warns(UserWarning, match="near zero or not finite; using uniform"):
            w, _, _ = compute_efficient_weights(omega)
        np.testing.assert_array_equal(w, [0.5, 0.5])
        np.testing.assert_array_equal(compute_per_unit_weights(omega[None])[0], [0.5, 0.5])
