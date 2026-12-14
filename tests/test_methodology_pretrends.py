"""
PreTrendsPower methodology test file — Roth (2022) Section II.A-B walkthrough.

Companion to ``tests/test_pretrends.py`` (basic unit-test surface): this file
validates the library against Roth's specific paper equations and propositions,
with paper-equation-numbered assertions. Mirrors the structure of
``tests/test_methodology_bacon.py``.

Roth, J. (2022). Pretest with Caution: Event-Study Estimates after Testing for
    Parallel Trends. *American Economic Review: Insights*, 4(3), 305-322.
    https://doi.org/10.1257/aeri.20210236

Paper review on file: ``docs/methodology/papers/roth-2022-review.md``.

Class structure:

- ``TestPretrendsHandCalculation`` — K=1 closed-form match against
  Proposition 2 proof's univariate truncated-normal expression; NIS power
  against Monte Carlo simulation at small K; MDV inversion sanity.
- ``TestPretrendsPropositions`` — Roth Propositions 1-4 numerical
  verification via Monte Carlo simulation.
- ``TestPretrendsLinearGrid`` — γ-unit MDV on regular, irregular, and
  anticipation-shifted pre-period grids (PR-B Step 4 regression).
- ``TestPretrendsCustomWeightPersistence`` — custom weights stored on
  PreTrendsPowerResults; power_at(M) for custom matches a refit (PR-B
  Step 5 regression).
- ``TestPretrendsCovarianceSource`` — CS/SA full-VCV routing through
  event_study_vcov (PR-B Step 3 regression).
- ``TestPretrendsHelperAPI`` — compute_pretrends_power + compute_mdv accept
  violation_weights + pretest_form end-to-end (PR-B Step 6 regression).
- ``TestPretrendsNISvsWald`` — NIS and Wald forms produce form-consistent
  output; backwards-compat regression on the Wald path.
- ``TestPretrendsParityR`` — R `pretrends` package parity at
  `jonathandroth/pretrends` commit ``122731d082`` (package version 0.1.0).
  Goldens at ``benchmarks/data/r_pretrends_golden.json`` populated in PR-C
  (2026-05-19). The ``@pytest.mark.skipif`` guards partial checkouts where
  the JSON is absent.
"""

import dataclasses
import datetime
import io
import json
import os
import warnings

import numpy as np
import pandas as pd
import pytest
from event_study_surface_builders import calendar_surface
from pretrends_panels import (
    long_pre_event_study,
    near_singular_event_study,
    probe_event_study,
    singular_event_study,
)
from scipy import optimize, stats

from diff_diff import TwoWayFixedEffects, generate_did_data
from diff_diff.pretrends import (
    _MVN_CDF_SUPPORTS_RNG,
    _WALD_CORR_EIG_TOL,
    PreTrendsPower,
    PreTrendsPowerResults,
    _coerce_relative_times_from_reference,
    _two_sided_z,
    _wald_precision,
    compute_mdv,
    compute_pretrends_power,
)
from diff_diff.sun_abraham import SunAbraham

# =============================================================================
# Shared fixtures
# =============================================================================


def _pandas_handles_dateutil_zones():
    """Whether the installed pandas / python-dateutil pair can convert to a
    ``dateutil/...`` zone. pandas before 3 with python-dateutil 3 or later
    cannot (``get_dst_info`` fails); such pairs are out of contract
    (docs/input-contract.md, docs/dev-status.md)."""
    try:
        ts = pd.Timestamp("2024-11-03 06:00", tz="UTC").tz_convert("dateutil/America/New_York")
        return ts.hour == 1 and ts.utcoffset() == pd.Timedelta(hours=-5)
    except Exception:
        return False


_DATEUTIL_ZONES_SKIP = pytest.mark.skipif(
    not _pandas_handles_dateutil_zones(),
    reason="installed pandas / python-dateutil pair cannot convert to dateutil zones",
)


def _make_sa_panel(n_units_per_cohort=20, cohorts=(3, 4, 5), n_periods=6, seed=0):
    """Build a staggered-adoption panel for SunAbraham fitting.

    Default: 3 timing cohorts (3, 4, 5) of 20 units each + 20 never-treated,
    panel length 6. K=3 pre-periods for the first-treated cohort under default
    `anticipation=0`. Null DGP (no real treatment effect) — useful for
    SE-and-power tests without confounding.
    """
    rng = np.random.default_rng(seed)
    rows = []
    uid = 0
    for g in cohorts:
        for _ in range(n_units_per_cohort):
            for t in range(1, n_periods + 1):
                rows.append((uid, g, t))
            uid += 1
    for _ in range(n_units_per_cohort):
        for t in range(1, n_periods + 1):
            rows.append((uid, 0, t))
        uid += 1
    df = pd.DataFrame(rows, columns=["unit", "first_treat", "time"])
    df["y"] = rng.normal(0, 0.5, len(df))
    return df


@pytest.fixture
def sa_results():
    """Fitted SunAbraham results on a 3-cohort + never-treated panel.

    Returns a SunAbrahamResults with event_study_vcov populated (post-PR-B
    Step 3 SA extension). Pre-periods at first-treated cohort g=3 are
    {-2, -1} under default anticipation=0 — but the full event_study_vcov_index
    spans {-4, -3, -2, 0, 1, 2, 3} across all cohorts.
    """
    df = _make_sa_panel()
    return SunAbraham().fit(df, outcome="y", unit="unit", first_treat="first_treat", time="time")


# =============================================================================
# TestPretrendsHandCalculation — paper-equation closed-forms + small-K MC
# =============================================================================


class TestPretrendsHandCalculation:
    """Closed-form sanity checks against Roth (2022) Section II.A-B equations."""

    def test_z_critical_value_matches_paper_default(self):
        """B_NIS critical value z_{1-α/2} = 1.96 at α=0.05 (Roth Eq. for B_NIS)."""
        pt = PreTrendsPower(alpha=0.05, pretest_form="nis")
        # The critical_value field on results is exactly z_{1-α/2} for NIS
        # (set in _compute_power_nis).
        # Build a minimal SunAbraham fit so we can extract it via the results.
        df = _make_sa_panel(n_units_per_cohort=15)
        sa_res = SunAbraham().fit(
            df, outcome="y", unit="unit", first_treat="first_treat", time="time"
        )
        result = pt.fit(sa_res)
        assert np.isclose(result.critical_value, 1.96, atol=0.01)

    def test_nis_power_at_h0_matches_independent_normals_formula(self):
        """Under H0 (M=0) with diagonal Σ, NIS power = 1 - (1 - α)^K.

        Roth Section II.A: B_NIS is the joint individual-CI acceptance event.
        Under H0 with independent normals, P(reject) = 1 - (1 - α)^K.
        """
        pt = PreTrendsPower(alpha=0.05, pretest_form="nis")
        # K=3, independent Σ_22 = 0.25 * I, M=0 (null)
        weights = np.array([1.0, 1.0, 1.0])
        vcov_diag = np.eye(3) * 0.25
        power, _, _, z_alpha = pt._compute_power_nis(0.0, weights, vcov_diag)
        expected = 1.0 - (1.0 - 0.05) ** 3
        assert np.isclose(power, expected, atol=0.005)
        assert np.isclose(z_alpha, stats.norm.ppf(0.975), atol=1e-10)

    def test_wald_power_at_h0_equals_alpha(self):
        """Under H0 (M=0), Wald noncentral-χ² power = alpha (size).

        Roth Section II.A: Wald form `W ~ χ²(K)` under H0 by construction;
        rejection probability at the (1-α) chi-squared critical value is α.
        """
        pt = PreTrendsPower(alpha=0.05, pretest_form="wald")
        weights = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)  # L2-normalized
        vcov = np.eye(3) * 0.25
        power, _, _, _ = pt._compute_power_wald(0.0, weights, vcov)
        assert np.isclose(power, 0.05, atol=0.01)

    def test_nis_power_matches_monte_carlo_K2_diagonal(self):
        """NIS power via scipy MVN matches MC simulation at K=2, diag Σ_22."""
        pt = PreTrendsPower(alpha=0.05, pretest_form="nis")
        weights = np.array([1.0, 1.0])  # equal weights, K=2
        vcov = np.eye(2) * 0.16  # σ = 0.4 each
        M = 0.6

        # Analytical via _compute_power_nis
        power_analytical, _, _, z_alpha = pt._compute_power_nis(M, weights, vcov)

        # MC: draw N samples from N(M * weights, vcov), check NIS rejection
        rng = np.random.default_rng(42)
        delta = M * weights
        samples = rng.multivariate_normal(mean=delta, cov=vcov, size=50_000)
        sigma = np.sqrt(np.diag(vcov))
        reject = np.any(np.abs(samples) > z_alpha * sigma, axis=1)
        power_mc = float(reject.mean())

        # MC SE on N=50k with power ~ 0.5: ~0.003. Allow 0.01 tolerance.
        assert np.isclose(
            power_analytical, power_mc, atol=0.01
        ), f"analytical={power_analytical:.4f}, mc={power_mc:.4f}"

    def test_nis_power_matches_monte_carlo_K3_correlated(self):
        """NIS power matches MC at K=3 with correlated Σ_22 (off-diagonals).

        This is the regime where Wald and NIS genuinely differ — both
        analytical paths must match their respective simulation truth.
        """
        pt = PreTrendsPower(alpha=0.05, pretest_form="nis")
        weights = np.array([1.0, 1.0, 1.0])
        # ρ=0.3 equicorrelation, σ²=0.25
        rho = 0.3
        sigma2 = 0.25
        vcov = sigma2 * (rho * np.ones((3, 3)) + (1 - rho) * np.eye(3))
        M = 0.5

        power_analytical, _, _, z_alpha = pt._compute_power_nis(M, weights, vcov)

        rng = np.random.default_rng(123)
        delta = M * weights
        samples = rng.multivariate_normal(mean=delta, cov=vcov, size=50_000)
        sigma_per = np.sqrt(np.diag(vcov))
        reject = np.any(np.abs(samples) > z_alpha * sigma_per, axis=1)
        power_mc = float(reject.mean())

        assert np.isclose(
            power_analytical, power_mc, atol=0.01
        ), f"analytical={power_analytical:.4f}, mc={power_mc:.4f}"

    def test_mdv_inversion_round_trip_nis(self):
        """MDV(target_power) achieves exactly target_power when evaluated.

        Both NIS and Wald: M = MDV computed at target_power=0.8 should give
        power(M) ≈ 0.8.
        """
        for form in ("nis", "wald"):
            pt = PreTrendsPower(alpha=0.05, power=0.80, pretest_form=form)
            weights = np.array([3.0, 2.0, 1.0])
            if form == "wald":
                weights = weights / np.linalg.norm(weights)
            vcov = np.eye(3) * 0.16
            mdv = pt._compute_mdv(weights, vcov)
            power_at_mdv = pt._compute_power(mdv, weights, vcov)[0]
            assert np.isclose(
                power_at_mdv, 0.80, atol=0.01
            ), f"form={form}: MDV={mdv:.4f}, power(MDV)={power_at_mdv:.4f}"

    def test_power_monotone_in_M_nis(self):
        """NIS power is monotone non-decreasing in |M| (basic sanity)."""
        pt = PreTrendsPower(pretest_form="nis")
        weights = np.array([3.0, 2.0, 1.0])
        vcov = np.eye(3) * 0.16
        powers = [pt._compute_power_nis(M, weights, vcov)[0] for M in [0, 0.5, 1.0, 2.0]]
        # Strictly non-decreasing
        for i in range(1, len(powers)):
            assert powers[i] >= powers[i - 1] - 1e-10, f"NIS power not monotone: {powers}"

    def test_mdv_nis_returns_zero_when_target_below_null_size(self):
        """NIS MDV returns 0.0 when target_power ≤ null rejection probability.

        NIS size under the null (with independent Σ) is `1 - (1-α)^K`, not α.
        For α=0.05, K=3 that's ≈ 0.143. Calling MDV with target_power=0.10
        should return 0.0 — no violation needed because the null already
        rejects at the target rate. Pre-fix: `_compute_mdv_nis` silently
        fell through to `M_high=1.0` because `brentq(0, 1)` raised
        ValueError on the boundary (power_minus_target(0) > 0).
        Post-fix: short-circuit at the boundary check.
        """
        pt = PreTrendsPower(alpha=0.05, power=0.10, pretest_form="nis")
        weights = np.array([1.0, 1.0, 1.0])
        vcov = np.eye(3) * 0.25  # diagonal, independence
        mdv = pt._compute_mdv_nis(weights, vcov)
        assert mdv == 0.0, f"target=0.10 < null size≈0.143; MDV should be 0.0, got {mdv}"

    def test_nis_power_handles_non_finite_cdf_via_mc_fallback(self):
        """NIS power_at falls back to MC when MVN CDF returns NaN (not just raises).

        The pre-fix code only triggered MC fallback on ValueError /
        LinAlgError exceptions; if scipy's Genz algorithm returns NaN
        directly (e.g., extreme numerical degeneracy), the NaN propagated
        through np.clip and into the MDV solver. Post-fix: explicit
        `np.isfinite(accept_prob)` check triggers MC fallback uniformly.

        We exercise this by monkey-patching `scipy.stats.multivariate_normal.cdf`
        to return NaN; the helper should fall through to simulation and
        produce a finite power in [0, 1].
        """
        from unittest.mock import patch

        from diff_diff.pretrends import _compute_nis_acceptance_prob

        weights = np.array([1.0, 1.0, 1.0])
        vcov = np.eye(3) * 0.16

        # Force the CDF to return NaN — verify MC fallback engages.
        with patch(
            "diff_diff.pretrends.stats.multivariate_normal.cdf",
            return_value=float("nan"),
        ):
            accept_prob = _compute_nis_acceptance_prob(0.5, weights, vcov, 1.96)

        # MC fallback should produce a valid probability in [0, 1].
        assert np.isfinite(accept_prob), "MC fallback did not engage"
        assert 0.0 <= accept_prob <= 1.0, f"MC accept_prob={accept_prob} out of [0, 1]"

    def test_mdv_nis_large_standard_error_is_found(self):
        """NIS MDV scales with the standard error instead of stopping at a cap.

        With K=1 and sigma = 1e4, power is 1 - [Phi(z - M/sigma) - Phi(-z - M/sigma)],
        so the MDV is sigma times the unit-free shift solving power = 0.99. The
        search runs in standard-error units; it used to double M itself up to
        an absolute cap of 1000 and returned inf here.
        """
        pt = PreTrendsPower(alpha=0.05, power=0.99, pretest_form="nis")
        weights = np.array([1.0])
        vcov = np.array([[1e8]])  # sigma = 1e4
        z = stats.norm.ppf(0.975)
        shift = optimize.brentq(
            lambda d: 1.0 - (stats.norm.cdf(z - d) - stats.norm.cdf(-z - d)) - 0.99,
            0.0,
            50.0,
            xtol=1e-15,
        )
        mdv = pt._compute_mdv_nis(weights, vcov)
        assert mdv == pytest.approx(1e4 * shift, rel=1e-9)

    def test_mdv_nis_finite_root_at_doubling_endpoint(self):
        """NIS MDV returns the finite root for sigma ~ 224 (vcov=[[50000]]).

        With target_power=0.8 the root is about 626 in outcome units. An earlier
        search doubled M itself from 512 to 1024 and then checked the cap of
        1000 on that endpoint, returning inf. The search now runs in
        standard-error units, where the root is about 2.8.
        """
        pt = PreTrendsPower(alpha=0.05, power=0.8, pretest_form="nis")
        weights = np.array([1.0])
        vcov = np.array([[50000.0]])  # σ ≈ 223.6, root in [512, 1024]
        mdv = pt._compute_mdv_nis(weights, vcov)
        assert np.isfinite(mdv), f"finite-root case should NOT return ∞, got {mdv}"
        assert 512.0 < mdv < 1024.0, f"root expected in (512, 1024), got {mdv}"
        # Spot-check: the brentq result actually achieves target power.
        achieved, _, _, _ = pt._compute_power_nis(mdv, weights, vcov)
        assert abs(achieved - 0.8) < 1e-3, f"brentq root power={achieved}, expected ≈ 0.8"


# =============================================================================
# TestPretrendsPropositions — Roth Props 1-4 numerical verification (MC)
# =============================================================================


class TestPretrendsPropositions:
    """Roth (2022) Propositions 1-4 numerical verification via Monte Carlo.

    These tests validate that the LIBRARY's downstream consumers can rely on
    the conditional moments + variance reduction guarantees Roth proves. The
    library does not compute conditional moments in production code (it only
    needs the box probability for power), but the methodology test file
    exercises them via simulation to lock the contract that future audit
    rounds can compare against.

    Roth Proposition 1 (Section II.B):
        E[β̂_post | β̂_pre ∈ B(Σ)] = τ_post + δ_post
          + Σ_{12} Σ_{22}^{-1} ( E[β̂_pre | β̂_pre ∈ B(Σ)] - β_pre )

    Roth Proposition 3 (Section II.C):
        Var[β̂_post | β̂_pre ∈ B(Σ)]
          = Var[β̂_post] + (Σ_{12} Σ_{22}^{-1}) (Var[β̂_pre | β̂_pre ∈ B(Σ)]
            - Var[β̂_pre]) (Σ_{12} Σ_{22}^{-1})'

    Roth Proposition 4 (Section II.C): for convex B(Σ),
        Var[β̂_post | β̂_pre ∈ B(Σ)] ≤ Var[β̂_post]
    """

    @pytest.mark.slow
    def test_proposition_1_conditional_mean_matches_mc(self):
        """Prop 1: conditional mean E[β̂_post | NIS] matches MC at atol=0.01."""
        # Simple joint normal setup: K=2 pre-periods, M=1 post-period
        rng = np.random.default_rng(0)
        K, M_post = 2, 1
        # Σ structure: K+M-dim joint covariance
        # Block form: Σ = [[Σ_post, Σ_post,pre], [Σ_pre,post, Σ_pre]]
        sigma_pre = np.eye(K) * 0.16
        sigma_post = np.eye(M_post) * 0.16
        sigma_cross = 0.05 * np.ones((M_post, K))  # post-pre covariance
        # Build full joint Σ via block stacking — but for the test we just need
        # the regression coefficient Σ_{12} Σ_{22}^{-1} from post-on-pre.
        # Truth: β_pre = (0.3, 0.2), τ_post = 0, δ_post = 0.1
        beta_pre = np.array([0.3, 0.2])
        tau_post = np.array([0.0])
        delta_post = np.array([0.1])

        # Draw N samples from joint normal
        N = 200_000
        # Use scipy: sample jointly with mean = [beta_post; beta_pre]
        # beta_post = tau_post + delta_post under Roth's decomposition
        mean_post = tau_post + delta_post
        full_mean = np.concatenate([mean_post, beta_pre])
        full_cov = np.block(
            [
                [sigma_post, sigma_cross],
                [sigma_cross.T, sigma_pre],
            ]
        )
        joint = rng.multivariate_normal(full_mean, full_cov, size=N)
        beta_post_samples = joint[:, :M_post]
        beta_pre_samples = joint[:, M_post:]

        # NIS acceptance: |β̂_pre,t| ≤ 1.96 σ_t for all t
        sigma_pre_diag = np.sqrt(np.diag(sigma_pre))
        accept = np.all(np.abs(beta_pre_samples) <= 1.96 * sigma_pre_diag, axis=1)
        cond_post_mean_mc = beta_post_samples[accept].mean(axis=0)

        # Prop 1 prediction
        cond_pre_mean_mc = beta_pre_samples[accept].mean(axis=0)
        gamma = sigma_cross @ np.linalg.inv(sigma_pre)
        prop1_prediction = tau_post + delta_post + gamma @ (cond_pre_mean_mc - beta_pre)

        # MC noise floor at this N: ~0.01 with accept rate ~0.7.
        assert np.allclose(
            cond_post_mean_mc, prop1_prediction, atol=0.01
        ), f"MC={cond_post_mean_mc}, Prop1={prop1_prediction}"

    @pytest.mark.slow
    def test_proposition_4_variance_reduction_under_convex_B(self):
        """Prop 4: Var[β̂_post | β̂_pre ∈ B_NIS] ≤ Var[β̂_post] (B_NIS convex).

        B_NIS is convex (a Cartesian product of intervals), so Prop 4 applies.
        """
        rng = np.random.default_rng(1)
        K, M_post = 3, 1
        sigma_pre = np.eye(K) * 0.16
        sigma_post = np.eye(M_post) * 0.16
        sigma_cross = 0.04 * np.ones((M_post, K))
        full_cov = np.block(
            [
                [sigma_post, sigma_cross],
                [sigma_cross.T, sigma_pre],
            ]
        )
        # Parallel trends: β_pre = 0 → δ_pre = 0
        full_mean = np.zeros(K + M_post)
        N = 200_000
        joint = rng.multivariate_normal(full_mean, full_cov, size=N)
        beta_post_samples = joint[:, :M_post]
        beta_pre_samples = joint[:, M_post:]

        sigma_pre_diag = np.sqrt(np.diag(sigma_pre))
        accept = np.all(np.abs(beta_pre_samples) <= 1.96 * sigma_pre_diag, axis=1)

        var_unconditional = float(beta_post_samples.var(ddof=1))
        var_conditional = float(beta_post_samples[accept].var(ddof=1))

        # Prop 4: conditional variance should be NO LARGER than unconditional.
        # Allow small MC slop.
        assert (
            var_conditional <= var_unconditional + 0.01
        ), f"Prop 4 violated: unc={var_unconditional:.4f}, cond={var_conditional:.4f}"


# =============================================================================
# TestPretrendsLinearGrid — γ-unit MDV (PR-B Step 4 regression)
# =============================================================================


class TestPretrendsLinearGrid:
    """Linear weights honor actual pre-period relative-time labels.

    PR-B Step 4 closed the PR-A linear-pattern deviation by threading
    `relative_times` through `_get_violation_weights('linear')` and skipping
    L2 normalization on that path so the reported MDV is in Roth's γ units.
    """

    def test_regular_grid_produces_decreasing_weights(self):
        """Regular grid [-3, -2, -1] → linear weights = |t| = [3, 2, 1]."""
        pt = PreTrendsPower(violation_type="linear", pretest_form="nis")
        weights = pt._get_violation_weights(3, relative_times=np.array([-3, -2, -1]))
        np.testing.assert_allclose(weights, [3.0, 2.0, 1.0])

    def test_irregular_grid_reflects_actual_spacing(self):
        """Irregular grid [-5, -3, -1] → weights = [5, 3, 1] (not [3, 2, 1])."""
        pt = PreTrendsPower(violation_type="linear", pretest_form="nis")
        weights = pt._get_violation_weights(3, relative_times=np.array([-5, -3, -1]))
        np.testing.assert_allclose(weights, [5.0, 3.0, 1.0])

    def test_max_abs_pre_violation_uses_weight_scale_on_irregular_grid(self):
        """PR-B R12 P1 regression: ``PreTrendsPowerResults.max_abs_pre_violation``
        scales raw γ-unit ``mdv`` by ``max(|violation_weights|)`` so the
        level-scale comparison against ``|att|`` / per-period SEs is
        unit-consistent.

        On an irregular grid ``[-5, -3, -1]`` with linear weights
        ``[5, 3, 1]``, the largest level-scale pre-period violation under
        the MDV is ``mdv * 5``, NOT ``mdv * 1`` (the wrong unit-mixed
        scalar the report layer used pre-R12). Locks the architectural
        fix: raw γ should NEVER be compared to a level effect; always go
        through ``max_abs_pre_violation``.

        Uses synthetic Σ_22 + sa_results-shaped inputs so the fixture
        runs deterministically across pure-Python and Rust backends.
        """
        from diff_diff.pretrends import _coerce_relative_times_from_reference

        # Confirm the helper produces the irregular relative times.
        _ = _coerce_relative_times_from_reference([-5, -3, -1], 0)

        # K=3, ρ=0.4 equicorrelated, σ²=0.04 → moderate-power regime
        # so we get a finite mdv and can spot-check the level-scale scalar.
        K = 3
        rho = 0.4
        sigma2 = 0.04
        vcov = sigma2 * (rho * np.ones((K, K)) + (1 - rho) * np.eye(K))

        # Construct a synthetic result skeleton directly to exercise the
        # max_abs_pre_violation property end-to-end.
        relative_times = np.array([-5.0, -3.0, -1.0])
        pt = PreTrendsPower(violation_type="linear", pretest_form="nis", power=0.5)
        weights = pt._get_violation_weights(3, relative_times=relative_times)
        np.testing.assert_allclose(weights, [5.0, 3.0, 1.0])

        mdv = pt._compute_mdv_nis(weights, vcov)
        assert np.isfinite(mdv), f"MDV should be finite, got {mdv}"

        # Hand-construct the result with the right weights field so the
        # property exercises the new code path. Use minimal repr=False
        # field placeholders.
        from diff_diff.pretrends import PreTrendsPowerResults

        res = PreTrendsPowerResults(
            power=0.5,
            mdv=mdv,
            violation_magnitude=mdv,
            violation_type="linear",
            alpha=0.05,
            target_power=0.5,
            n_pre_periods=3,
            test_statistic=np.nan,
            critical_value=1.96,
            noncentrality=np.nan,
            pre_period_effects=np.zeros(3),
            pre_period_ses=np.full(3, np.sqrt(sigma2)),
            vcov=vcov,
            violation_weights=weights,
            covariance_source="full_pre_period_vcov",
        )
        # Level-scale scalar: mdv * max(|weights|) = mdv * 5 (the
        # `t=-5` slot dominates on irregular grids).
        expected = float(mdv * 5.0)
        assert np.isclose(res.max_abs_pre_violation, expected, atol=1e-10), (
            f"max_abs_pre_violation={res.max_abs_pre_violation} should equal "
            f"mdv * max(|w|) = {expected} on irregular grid [-5, -3, -1]"
        )
        # Sanity: raw mdv is materially smaller — confirms the unit-fix
        # actually moves the scalar (regression against a future revert
        # back to raw γ).
        assert (
            res.max_abs_pre_violation > 4 * mdv
        ), "max_abs_pre_violation must scale by max(|w|)=5, not collapse to mdv"

    def test_constant_violation_pattern_is_level_shift(self, sa_results):
        """``violation_type='constant'`` produces a per-period level shift,
        not an L2-normalized direction (PR-B R13 fix).

        REGISTRY ``## PreTrendsPower`` documents constant as ``δ_t = c``.
        The implementation now returns unnormalized ``[1, 1, ..., 1]``
        weights so the contract holds at the public API surface:

        - ``violation_weights == [1, 1, ..., 1]`` after fit (no L2 norm).
        - ``max_abs_pre_violation == mdv * 1 == mdv`` (level-scale and
          γ-scale coincide for the constant pattern).
        - ``power_at(M)`` evaluates the violation `δ_t = M` per period,
          not `δ_t = M/√K`.

        Pre-PR-B-R13 the constant path was silently divided by √K,
        so a constant MDV of 0.5 was a per-period shift of 0.5/√K,
        not 0.5 as the docs claimed. Locks the level-shift contract
        end-to-end on a real fit.
        """
        pt = PreTrendsPower(violation_type="constant", pretest_form="nis")
        result = pt.fit(sa_results)

        n_pre = result.n_pre_periods
        # Weights are exactly [1, 1, ..., 1] — NOT L2-normalized.
        assert result.violation_weights is not None
        np.testing.assert_allclose(result.violation_weights, np.ones(n_pre))
        # L2 norm of weights is √K, not 1.
        assert np.isclose(np.linalg.norm(result.violation_weights), np.sqrt(n_pre))
        # Level-scale max coincides with raw mdv (max(|w|) = 1).
        assert np.isclose(result.max_abs_pre_violation, result.mdv)

        # power_at(M) round-trip: under the level-shift contract,
        # power_at(M) for constant must equal power at `M=0.1` of a refit.
        # Loose atol because scipy MVN CDF and the centered helper take
        # slightly different paths with ~1e-6 sub-ULP roundoff.
        refit = pt.fit(sa_results, M=0.1)
        assert np.isclose(result.power_at(0.1), refit.power, atol=1e-4)

    def test_is_informative_uses_level_scale_not_raw_gamma(self):
        """``is_informative`` consumes ``max_abs_pre_violation`` (level scale)
        rather than raw ``mdv`` (slope scale) — locks the R12 fix on the
        property surface so future regressions cannot flip back to the
        wrong-unit heuristic.
        """
        from diff_diff.pretrends import PreTrendsPowerResults

        # SE = 0.5 across pre-periods; MDV = 0.4 (raw γ); weights have
        # max(|w|)=3 on a regular `[-3, -2, -1]` grid → level-scale max
        # violation = 1.2, well above 2 * max(SE) = 1.0 → NOT informative.
        res = PreTrendsPowerResults(
            power=0.5,
            mdv=0.4,
            violation_magnitude=0.4,
            violation_type="linear",
            alpha=0.05,
            target_power=0.5,
            n_pre_periods=3,
            test_statistic=np.nan,
            critical_value=1.96,
            noncentrality=np.nan,
            pre_period_effects=np.zeros(3),
            pre_period_ses=np.full(3, 0.5),
            vcov=np.eye(3) * 0.25,
            violation_weights=np.array([3.0, 2.0, 1.0]),
        )
        # max_abs_pre_violation = 0.4 * 3 = 1.2 > 2 * 0.5 = 1.0 → not informative
        assert np.isclose(res.max_abs_pre_violation, 1.2, atol=1e-10)
        assert res.is_informative is False, (
            "raw mdv=0.4 < 2*SE=1.0 would say 'informative', but the level-scale "
            "violation 1.2 > 1.0 says 'not informative' — the level-scale check wins"
        )

    def test_no_l2_normalization_when_relative_times_provided(self):
        """Linear-with-relative_times skips L2 norm → ||weights||_2 ≠ 1."""
        pt = PreTrendsPower(violation_type="linear", pretest_form="nis")
        weights = pt._get_violation_weights(3, relative_times=np.array([-3, -2, -1]))
        norm = np.linalg.norm(weights)
        # Norm should NOT be 1.0 — that's the bug we're regressing against.
        assert (
            norm > 1.5
        ), f"Linear-with-relative_times should NOT be L2-normalized, got ||·||_2 = {norm}"

    def test_backwards_compat_no_relative_times_uses_legacy_normalized(self):
        """Without relative_times: legacy [n-1, ..., 0]/||·||_2 direction.

        Preserves the pre-PR-B shipped behavior for callers that bypass fit()
        and call _get_violation_weights(n_pre) directly without relative_times.
        """
        pt = PreTrendsPower(violation_type="linear", pretest_form="nis")
        weights = pt._get_violation_weights(3)  # no relative_times
        # Legacy: [2, 1, 0] / sqrt(5) = [0.894, 0.447, 0]
        expected_legacy = np.array([2.0, 1.0, 0.0]) / np.sqrt(5.0)
        np.testing.assert_allclose(weights, expected_legacy, atol=1e-10)


# =============================================================================
# TestPretrendsCustomWeightPersistence — power_at(custom) (PR-B Step 5)
# =============================================================================


class TestPretrendsCustomWeightPersistence:
    """Custom violation weights are persisted on PreTrendsPowerResults.

    Per PR-B Step 5, the new ``violation_weights`` field on the result class
    enables ``power_at(M)`` to work for ``violation_type='custom'`` without
    re-fitting (lifting the PR-A R18 NotImplementedError guard for fresh fits).
    """

    def test_custom_weights_stored_on_results(self, sa_results):
        """After fit, results.violation_weights matches the L2-normalized input.

        The custom path in ``_get_violation_weights`` L2-normalizes the input
        weights to unit norm before fitting. The persisted
        ``violation_weights`` field on the result reflects the NORMALIZED
        weights (matching what `power_at()` and `_compute_power_*` actually
        operated on).
        """
        # Probe via a linear fit to learn n_pre (panel-dependent).
        probe = PreTrendsPower(violation_type="linear", pretest_form="nis").fit(sa_results)
        n_pre = probe.n_pre_periods
        # Build a length-n_pre custom weights vector deterministically.
        custom_w_raw = np.linspace(0.1, 0.6, n_pre)
        custom_w_normalized = custom_w_raw / np.linalg.norm(custom_w_raw)

        pt = PreTrendsPower(
            violation_type="custom", violation_weights=custom_w_raw, pretest_form="nis"
        )
        result = pt.fit(sa_results)
        assert result.violation_weights is not None
        np.testing.assert_allclose(result.violation_weights, custom_w_normalized)

    def test_power_at_custom_matches_refit(self, sa_results):
        """results.power_at(M) for custom matches a fresh fit(M=M)."""
        probe = PreTrendsPower(violation_type="linear", pretest_form="nis").fit(sa_results)
        n_pre = probe.n_pre_periods
        custom_w = np.array([0.2, 0.3, 0.5][:n_pre])
        if len(custom_w) < n_pre:
            custom_w = np.concatenate([custom_w, np.zeros(n_pre - len(custom_w))])

        pt = PreTrendsPower(violation_type="custom", violation_weights=custom_w, pretest_form="nis")
        results_base = pt.fit(sa_results)
        results_at_target = pt.fit(sa_results, M=0.5)

        power_via_method = results_base.power_at(0.5)
        power_via_refit = results_at_target.power

        # Tight tolerance — both paths use the same _compute_power_nis call.
        assert np.isclose(
            power_via_method, power_via_refit, atol=1e-6
        ), f"power_at={power_via_method:.6f}, refit={power_via_refit:.6f}"

    def test_to_dict_is_json_serializable(self, sa_results):
        """PR-B R5 regression: ``to_dict()`` must produce JSON-serializable
        output. ``violation_weights`` is emitted as ``list[float]`` (not raw
        ``np.ndarray``) so ``json.dumps`` works out of the box.

        Pre-R5 the dict carried a raw ``np.ndarray`` for ``violation_weights``;
        ``json.dumps(result.to_dict())`` raised ``TypeError``. Post-R5 the
        helper coerces to a Python list of floats.
        """
        probe = PreTrendsPower(violation_type="linear", pretest_form="nis").fit(sa_results)
        n_pre = probe.n_pre_periods
        custom_w = np.linspace(0.1, 0.6, n_pre)

        pt = PreTrendsPower(violation_type="custom", violation_weights=custom_w, pretest_form="nis")
        result = pt.fit(sa_results)

        d = result.to_dict()
        # Type contract: violation_weights round-trips as list[float] or None.
        assert isinstance(d["violation_weights"], list)
        for w in d["violation_weights"]:
            assert isinstance(w, float)

        # End-to-end JSON round-trip (NaN → strings in default mode? scipy
        # returns finite NaN — json.dumps with allow_nan=True is default).
        encoded = json.dumps(d, allow_nan=True)
        decoded = json.loads(encoded)
        # Spot-check provenance fields round-trip intact.
        assert decoded["covariance_source"] == result.covariance_source
        assert decoded["pretest_form"] == result.pretest_form


# =============================================================================
# TestPretrendsCovarianceSource — CS/SA full-VCV routing (PR-B Step 3)
# =============================================================================


class TestPretrendsCovarianceSource:
    """CS and SA adapters route through event_study_vcov on non-bootstrap fits.

    Pre-PR-B, both CS and SA branches in _extract_pre_period_params hard-coded
    diag(ses^2). PR-B Step 3 added the W-matrix construction for SA and
    routed both branches through the new module-level helper
    _extract_event_study_vcov_subblock when event_study_vcov is available.
    """

    def test_sa_non_bootstrap_persists_event_study_vcov(self, sa_results):
        """SunAbrahamResults.event_study_vcov is populated on non-bootstrap fits."""
        assert sa_results.event_study_vcov is not None
        assert sa_results.event_study_vcov_index is not None
        # Shape: |event_times| × |event_times|
        n_et = len(sa_results.event_study_vcov_index)
        assert sa_results.event_study_vcov.shape == (n_et, n_et)
        # Symmetric
        np.testing.assert_allclose(
            sa_results.event_study_vcov, sa_results.event_study_vcov.T, atol=1e-12
        )

    def test_sa_event_study_vcov_diagonal_matches_per_event_se(self, sa_results):
        """event_study_vcov diagonal[i, i] = se(e_i)^2 (W-matrix sanity).

        The diagonal entries should reproduce the existing per-event-time SE
        computation in _compute_iw_effects at atol=1e-10.
        """
        es_vcov = sa_results.event_study_vcov
        es_index = sa_results.event_study_vcov_index
        for i, e in enumerate(es_index):
            diag_se = float(np.sqrt(es_vcov[i, i]))
            es_effect = sa_results.event_study_effects.get(e, {})
            if "se" in es_effect:
                assert np.isclose(
                    diag_se, es_effect["se"], atol=1e-10
                ), f"e={e}: diag_se={diag_se}, es_effects[e][se]={es_effect['se']}"

    def test_sa_pretrends_consumes_full_vcov_not_diag(self, sa_results):
        """compute_pretrends_power on SA uses the full sub-VCV, not diag(ses^2)."""
        from diff_diff.pretrends import _extract_event_study_vcov_subblock

        # The new helper should produce a sub-block that differs from the
        # diag(ses**2) fallback IF the off-diagonals are nonzero.
        # Find the pre-periods of the SA panel.
        pre_periods = [t for t in sa_results.event_study_effects if t < 0]
        if not pre_periods:
            pytest.skip("No pre-periods in fixture")

        ses = np.array([sa_results.event_study_effects[t]["se"] for t in sorted(pre_periods)])
        sub, source = _extract_event_study_vcov_subblock(sa_results, sorted(pre_periods), ses)
        diag_fallback = np.diag(ses**2)

        # Source label reflects the full-VCV path being actually taken.
        assert source == "full_pre_period_vcov"
        # Should NOT be identical (assuming the panel produces nonzero
        # off-diagonal cohort overlap). At minimum the shape matches.
        assert sub.shape == diag_fallback.shape
        # Off-diagonals should generally be nonzero (cohort weights overlap
        # at adjacent event times).
        off_diag_sum = float(np.abs(sub - np.diag(np.diag(sub))).sum())
        assert off_diag_sum > 1e-8, (
            "SA event_study_vcov sub-block has all-zero off-diagonals — "
            "either the panel is degenerate or the W-matrix routing didn't fire."
        )


# =============================================================================
# TestPretrendsHelperAPI — helper-API extension (PR-B Step 6)
# =============================================================================


class TestPretrendsHelperAPI:
    """Helper functions accept violation_weights and pretest_form end-to-end."""

    def test_compute_pretrends_power_accepts_violation_weights_custom(self, sa_results):
        """compute_pretrends_power(..., violation_type='custom', violation_weights=...)"""
        # Probe n_pre
        probe = compute_pretrends_power(sa_results, violation_type="linear")
        n_pre = probe.n_pre_periods

        custom_w = np.arange(1, n_pre + 1, dtype=float)
        custom_w = custom_w / np.linalg.norm(custom_w)  # arbitrary normalized

        result = compute_pretrends_power(
            sa_results,
            violation_type="custom",
            violation_weights=custom_w,
        )
        assert isinstance(result, PreTrendsPowerResults)
        assert result.violation_type == "custom"
        assert result.violation_weights is not None
        np.testing.assert_allclose(result.violation_weights, custom_w)

    def test_compute_mdv_accepts_violation_weights_custom(self, sa_results):
        """compute_mdv mirrors compute_pretrends_power for custom support."""
        probe = compute_pretrends_power(sa_results, violation_type="linear")
        n_pre = probe.n_pre_periods
        custom_w = np.arange(1, n_pre + 1, dtype=float)
        custom_w = custom_w / np.linalg.norm(custom_w)

        mdv = compute_mdv(sa_results, violation_type="custom", violation_weights=custom_w)
        assert isinstance(mdv, float)
        assert mdv >= 0

    def test_compute_pretrends_power_accepts_pretest_form_wald(self, sa_results):
        """pretest_form='wald' opt-in selects the Wald acceptance-region form.

        Routes through ``_compute_power_wald`` / ``_compute_mdv_wald`` (the
        renamed pre-PR-B math), preserving the noncentral-χ² ellipsoidal
        acceptance region. NOTE: bit-identity to pre-PR-B numerical output
        on a fitted result is only guaranteed on the legacy `relative_times=None`
        path; new fits via `compute_pretrends_power(...)` thread `relative_times`
        into both NIS and Wald linear-weight construction, so a Wald fit on an
        irregular grid produces γ-unit MDV (not the pre-PR-B count-based L2-
        normalized MDV). See REGISTRY `## PreTrendsPower` linear-pattern Note.
        """
        wald_result = compute_pretrends_power(sa_results, pretest_form="wald")
        nis_result = compute_pretrends_power(sa_results, pretest_form="nis")

        assert wald_result.pretest_form == "wald"
        assert nis_result.pretest_form == "nis"
        # Wald has a finite noncentrality; NIS has NaN noncentrality.
        assert np.isfinite(wald_result.noncentrality)
        assert np.isnan(nis_result.noncentrality)
        # NIS has a finite box probability; Wald has NaN box probability.
        assert np.isfinite(nis_result.nis_box_probability)
        assert np.isnan(wald_result.nis_box_probability)


# =============================================================================
# TestPretrendsNISvsWald — form-comparison + backwards-compat (PR-B Step 2)
# =============================================================================


class TestPretrendsNISvsWald:
    """NIS and Wald form-comparison; Wald backwards-compat regression."""

    def test_default_pretest_form_is_nis(self):
        """PR-B Step 2 flipped the default from implicit-Wald to explicit-NIS."""
        pt = PreTrendsPower()
        assert pt.pretest_form == "nis"

    def test_wald_path_preserves_pre_pr_b_acceptance_region_form(self, sa_results):
        """pretest_form='wald' preserves the pre-PR-B acceptance-region form.

        The Wald math (noncentral-χ² on the quadratic form
        ``δ' Σ_22^{-1} δ``) is byte-identical to pre-PR-B: the methods
        are renamed to ``_compute_power_wald`` + ``_compute_mdv_wald``
        with unchanged function bodies, and the dispatcher in
        ``_compute_power`` / ``_compute_mdv`` selects this branch when
        ``pretest_form='wald'``.

        **Backward-compat scope**: this test locks the form-of-the-test
        contract, NOT bit-identity to pre-PR-B fitted-result numerics.
        Bit-identity for fitted results is regime-dependent:

        - On the **legacy `relative_times=None` path** (callers that
          bypass `fit()` and call `_get_violation_weights(n_pre)`
          directly), the count-based L2-normalized direction is
          unchanged, so Wald numerics ARE bit-identical to pre-PR-B.
        - On the **new `fit()`-threaded path** (PR-B Step 4), both NIS
          and Wald consume `relative_times` for linear violations and
          skip L2 normalization → γ-unit MDV. A Wald fit on an
          irregular grid `{-5, -3, -1}` therefore produces a
          γ-different MDV than pre-PR-B. See REGISTRY linear-pattern
          Note for the convention.
        """
        pt = PreTrendsPower(pretest_form="wald")
        result = pt.fit(sa_results)
        # Wald-specific fields populated (acceptance-region form contract)
        assert np.isfinite(result.noncentrality)
        assert np.isfinite(result.test_statistic)
        # NIS-specific fields are NaN under Wald
        assert np.isnan(result.nis_box_probability)
        # Power is in [0, 1]
        assert 0.0 <= result.power <= 1.0

    def test_nis_and_wald_differ_in_general(self):
        """NIS and Wald produce different power at the same M (general case).

        Under correlated Σ_22, the rectangular (NIS) and ellipsoidal (Wald)
        acceptance regions cover different probability mass under H1. Use a
        synthetic vcov with non-trivial off-diagonals at a small M so power
        is well-inside (0, 1) and the differentiation is observable.
        """
        # K=3, ρ=0.6 equicorrelated, σ²=0.04 — moderate-power regime
        rho = 0.6
        sigma2 = 0.04
        K = 3
        vcov = sigma2 * (rho * np.ones((K, K)) + (1 - rho) * np.eye(K))
        weights = np.array([3.0, 2.0, 1.0])
        weights_wald = weights / np.linalg.norm(weights)

        pt_nis = PreTrendsPower(pretest_form="nis")
        pt_wald = PreTrendsPower(pretest_form="wald")

        # Use a small M so power isn't saturated at 1
        M = 0.3
        power_nis, _, _, _ = pt_nis._compute_power_nis(M, weights, vcov)
        power_wald, _, _, _ = pt_wald._compute_power_wald(M, weights_wald, vcov)

        # The two forms should produce different power values
        assert not np.isclose(power_nis, power_wald, atol=0.02), (
            f"NIS and Wald produced essentially-equal power: "
            f"NIS={power_nis:.4f}, Wald={power_wald:.4f}"
        )


# =============================================================================
# TestPretrendsParityR — R parity (skips when goldens missing; PR-C)
# =============================================================================


@pytest.mark.skipif(
    not os.path.exists(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "benchmarks",
            "data",
            "r_pretrends_golden.json",
        )
    ),
    reason="R `pretrends` parity goldens not present (partial checkout)",
)
class TestPretrendsParityR:
    """R `pretrends` package parity at commit ``122731d082`` (PR-C).

    Goldens at ``benchmarks/data/r_pretrends_golden.json`` populated in
    PR-C 2026-05-19 against `jonathandroth/pretrends` commit ``122731d082``
    (package version 0.1.0). The ``@pytest.mark.skipif`` decorator guards
    partial checkouts where the JSON is absent (the full repo always has
    it post-PR-C).

    Tolerance rationale: R hardcodes ``thresholdTstat.Pretest = 1.96``
    while Python uses ``scipy.stats.norm.isf(0.025) = 1.9599639845400545``
    (``dz ≈ 3.6e-5``); on top of that, ``mvtnorm::pmvnorm`` (R) and
    ``scipy.stats.multivariate_normal.cdf`` (Python) use Genz-Bretz
    randomized-lattice rules with different absolute-error defaults
    (abseps ≈ 1e-3 vs 1e-5). Combined, the empirical NIS power gap is
    bounded by ~5e-5 in the K=4 shifted-grid fixture (smaller for K∈{1,3}).
    For the inverse path (γ_p), R's ``slope_for_power`` uses
    ``uniroot(tol = .Machine$double.eps^0.25 ≈ 1.22e-4)`` versus Python
    ``brentq(xtol=2e-12)``; the inverse-solver tolerance gap dominates the
    γ_p residual. ``atol=1e-4`` is therefore the realistic ceiling on both
    tiers without tightening either solver.
    """

    @staticmethod
    def _load_r_golden():
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "benchmarks",
            "data",
            "r_pretrends_golden.json",
        )
        with open(path) as f:
            return json.load(f)

    @staticmethod
    def _extract_python_params(fixture):
        """Parse a fixture's panel into ``(pre_periods, Sigma_22, weights)``.

        ``weights = |pre_periods|`` is the Roth γ-unit linear violation
        weight. ``Sigma_22`` is the pre-period sub-block of the full
        ``Sigma``. K=1 fixtures arrive with jsonlite ``auto_unbox`` scalar
        ``pre_periods`` — ``np.atleast_1d`` normalizes them to a length-1
        array.
        """
        panel = fixture["panel"]
        pre_periods = np.atleast_1d(np.array(panel["pre_periods"], dtype=float))
        K_pre = len(pre_periods)
        Sigma_full = np.atleast_2d(np.array(panel["Sigma"], dtype=float))
        Sigma_22 = Sigma_full[:K_pre, :K_pre]
        weights = np.abs(pre_periods)
        return pre_periods, Sigma_22, weights

    def test_nis_power_matches_r_pretrends(self):
        """Python ``_compute_power_nis`` matches R ``pretrends()`` at atol=1e-4.

        Iterates all 4 fixtures × 4 γ values (16 comparisons). See class
        docstring for the tolerance derivation.
        """
        goldens = self._load_r_golden()
        pt = PreTrendsPower(alpha=0.05, pretest_form="nis")
        for fixture_name, fixture in goldens.items():
            if fixture_name == "meta":
                continue
            _, Sigma_22, weights = self._extract_python_params(fixture)
            for g_val, r_power in zip(
                fixture["r_power_at_gamma"]["gamma_test_values"],
                fixture["r_power_at_gamma"]["power_values"],
            ):
                py_power, _, _, _ = pt._compute_power_nis(g_val, weights, Sigma_22)
                assert np.isclose(py_power, r_power, atol=1e-4), (
                    f"{fixture_name} γ={g_val}: Python={py_power:.7f}, "
                    f"R={r_power:.7f}, diff={py_power - r_power:+.2e}"
                )

    def test_mdv_gamma_p_matches_r_slope_for_power(self):
        """Python ``_compute_mdv_nis`` matches R ``slope_for_power()`` at atol=1e-4.

        Iterates all 4 fixtures × 2 target_power values (8 comparisons).
        See class docstring for the tolerance derivation — R uniroot vs
        Python brentq solver gap dominates.
        """
        goldens = self._load_r_golden()
        for fixture_name, fixture in goldens.items():
            if fixture_name == "meta":
                continue
            _, Sigma_22, weights = self._extract_python_params(fixture)
            for target_p, r_gamma_p in zip(
                fixture["r_gamma_p"]["target_power"],
                fixture["r_gamma_p"]["gamma_p_values"],
            ):
                pt = PreTrendsPower(alpha=0.05, power=target_p, pretest_form="nis")
                py_mdv = pt._compute_mdv_nis(weights, Sigma_22)
                assert np.isclose(py_mdv, r_gamma_p, atol=1e-4), (
                    f"{fixture_name} target_power={target_p}: "
                    f"Python={py_mdv:.7f}, R={r_gamma_p:.7f}, "
                    f"diff={py_mdv - r_gamma_p:+.2e}"
                )

    def test_irregular_grid_gamma_unit_end_to_end_matches_r(self):
        """End-to-end ``fit()`` on irregular grid matches R γ_p at atol=1e-4.

        Constructs a synthetic calendar ``EventStudyResults`` from the
        ``irregular_pre_periods`` fixture (pre {-5, -3, -1}; post {1, 2, 3};
        reference_period 0) with the fixture's β̂ + full Σ + populated
        ``interaction_indices``, then calls ``pt.fit()`` and asserts the
        produced ``mdv`` matches R's ``slope_for_power()``. This exercises
        the full
        ``fit() → _extract_pre_period_params → _get_violation_weights
        (γ-unit linear path) → _compute_mdv_nis`` chain, which the direct
        ``_compute_mdv_nis`` test in
        ``test_mdv_gamma_p_matches_r_slope_for_power`` does not. Locks the
        PR-B Step 4 γ-unit fix at the public API boundary.
        """
        from event_study_surface_builders import calendar_surface

        goldens = self._load_r_golden()
        fixture = goldens["irregular_pre_periods"]
        panel = fixture["panel"]
        Sigma_full = np.atleast_2d(np.array(panel["Sigma"], dtype=float))
        beta_hat = np.array(panel["beta_hat"], dtype=float)
        all_periods = [int(p) for p in np.atleast_1d(np.array(panel["all_periods"], dtype=int))]
        post_period_ids = [
            int(p) for p in np.atleast_1d(np.array(panel["post_periods"], dtype=int))
        ]

        # The fixture's beta_hat + full Sigma as a hand-built TWFE event-study
        # surface (4.0 cut, PR 4c-i): rows over all_periods, reference 0.
        ses_full = np.sqrt(np.diag(Sigma_full))
        mpd_results = calendar_surface(
            {
                int(p): (float(beta_hat[i]), float(ses_full[i]), 0.0, 0.5, (0.0, 0.0))
                for i, p in enumerate(all_periods)
            },
            reference=0,
            post_periods=post_period_ids,
            vcov=Sigma_full,
            vcov_index=all_periods,
        )

        # Target power 0.8 (second entry in r_gamma_p).
        target_p = fixture["r_gamma_p"]["target_power"][1]
        r_gamma_p = fixture["r_gamma_p"]["gamma_p_values"][1]

        pt = PreTrendsPower(alpha=0.05, power=target_p, pretest_form="nis")
        result = pt.fit(mpd_results)

        # Provenance assertion: end-to-end path took the full-Σ_22 branch,
        # not the diag fallback (PR-B Step 3 routing).
        assert (
            result.covariance_source == "full_pre_period_vcov"
        ), f"Expected full_pre_period_vcov, got {result.covariance_source}"

        assert np.isclose(result.mdv, r_gamma_p, atol=1e-4), (
            f"End-to-end fit() mdv={result.mdv:.7f} ≠ R slope_for_power()={r_gamma_p:.7f}, "
            f"diff={result.mdv - r_gamma_p:+.2e}"
        )

    def test_k1_matches_r_and_closed_form(self):
        """K=1 fixture: Python ≡ closed form, both within atol=1e-4 of R.

        Three-way cross-check on the ``single_pre_period_closed_form``
        fixture (K=1, diagonal Σ = 0.25·I). Roth Proposition 2 univariate
        truncated-normal scalar:

            power(γ) = 1 - Φ(z - γ/σ) + Φ(-z - γ/σ)

        where ``z = Φ⁻¹(1 - α/2) = 1.9599639845400545`` (``norm.isf(α/2)``) and
        ``σ = sqrt(Σ_22[0,0]) = 0.5``. Python ``_compute_power_nis`` for
        K=1 reduces to the same scalar normal-tail computation (no MVN
        randomization), so the Python-vs-closed-form match is essentially
        exact (atol=1e-7). R differs by the ``thresholdTstat=1.96`` vs
        ``qnorm(0.975)`` z-hardcoding (~1e-5 to ~2e-5 on power, ~3e-6 to
        ~2e-5 on γ_p). All three within 1e-4 of each other. Strongest
        parity claim in the suite.
        """
        goldens = self._load_r_golden()
        fixture = goldens["single_pre_period_closed_form"]
        _, Sigma_22, weights = self._extract_python_params(fixture)
        sigma = float(np.sqrt(Sigma_22[0, 0]))
        z = float(stats.norm.ppf(1 - 0.05 / 2))

        pt = PreTrendsPower(alpha=0.05, pretest_form="nis")
        for g_val, r_power in zip(
            fixture["r_power_at_gamma"]["gamma_test_values"],
            fixture["r_power_at_gamma"]["power_values"],
        ):
            py_power, _, _, _ = pt._compute_power_nis(g_val, weights, Sigma_22)
            closed_form = (
                1.0 - stats.norm.cdf(z - g_val / sigma) + stats.norm.cdf(-z - g_val / sigma)
            )
            # Python ≡ closed form (effectively exact — same scalar path).
            assert np.isclose(py_power, closed_form, atol=1e-7), (
                f"K=1 Python NIS power ≠ analytical closed form (γ={g_val}): "
                f"Python={py_power:.10f}, closed_form={closed_form:.10f}"
            )
            # Both within 1e-4 of R (z-hardcoding gap).
            assert np.isclose(py_power, r_power, atol=1e-4), (
                f"K=1 Python ≠ R (γ={g_val}): "
                f"Python={py_power:.7f}, R={r_power:.7f}, diff={py_power - r_power:+.2e}"
            )
            assert np.isclose(closed_form, r_power, atol=1e-4), (
                f"K=1 closed form ≠ R (γ={g_val}): "
                f"closed_form={closed_form:.7f}, R={r_power:.7f}, "
                f"diff={closed_form - r_power:+.2e}"
            )


# =============================================================================
# Signed linear violation, exact elapsed time, singular Wald covariance
# =============================================================================

_WALD_UNDEFINED = "Wald pre-trends test is undefined"


def _wald_warnings(record):
    return [w for w in record if _WALD_UNDEFINED in str(w.message)]


def _wald_mdv_hand(weights, vcov, alpha=0.05, target=0.80):
    """Wald MDV from the noncentral chi-squared, independently of the library."""
    k = len(weights)
    crit = stats.chi2.ppf(1 - alpha, df=k)
    nc_star = optimize.brentq(
        lambda nc: stats.ncx2.sf(crit, df=k, nc=nc) - target, 1e-12, 1e4, xtol=1e-14
    )
    return float(np.sqrt(nc_star / (weights @ np.linalg.inv(vcov) @ weights)))


def _nis_power_hand(M, weights, vcov, alpha=0.05):
    z = stats.norm.ppf(1 - alpha / 2)
    sigma = np.sqrt(np.diag(vcov))
    delta = M * weights
    accept = stats.multivariate_normal.cdf(
        z * sigma - delta,
        lower_limit=-z * sigma - delta,
        mean=np.zeros(len(weights)),
        cov=vcov,
    )
    return 1.0 - accept


def _check_mdv(res, w, pretest_form):
    """Reported MDV against an independent calculation on the fitted vcov."""
    V = np.asarray(res.vcov)
    if pretest_form == "wald":
        np.testing.assert_allclose(res.mdv, _wald_mdv_hand(w, V), rtol=1e-9)
    else:
        np.testing.assert_allclose(_nis_power_hand(res.mdv, w, V), 0.8, atol=1e-3)


def _interior_reference_fit():
    df = generate_did_data(n_units=60, n_periods=6, treatment_period=4, seed=1)
    return TwoWayFixedEffects().fit(
        df,
        outcome="outcome",
        treatment="treated",
        time="period",
        unit="unit",
        event_study=True,
        spec="pooled",
        post_periods=[4, 5],
        reference_period=2,
    )


class TestPretrendsSignedLinearViolation:
    """Linear weights are the signed offsets ``t_ref - t``: Roth's line
    ``delta_t = gamma * t`` through the reference with ``gamma = -M``."""

    def test_interior_reference_gives_a_line_not_a_v(self):
        es = _interior_reference_fit()
        wald = PreTrendsPower(pretest_form="wald").fit(es, pre_periods=[1, 3])
        np.testing.assert_array_equal(wald.violation_weights, [1.0, -1.0])
        V = np.asarray(wald.vcov)
        w = np.array([1.0, -1.0])
        np.testing.assert_allclose(wald.mdv, _wald_mdv_hand(w, V), rtol=1e-9)
        # The old |t - t_ref| weights [1, 1] describe a V and give another MDV.
        assert not np.isclose(wald.mdv, _wald_mdv_hand(np.array([1.0, 1.0]), V), rtol=1e-3)

        nis = PreTrendsPower(pretest_form="nis").fit(es, pre_periods=[1, 3], M=0.5)
        np.testing.assert_array_equal(nis.violation_weights, [1.0, -1.0])
        z = stats.norm.ppf(0.975)
        sigma = np.sqrt(np.diag(V))
        delta = 0.5 * w
        accept = stats.multivariate_normal.cdf(
            z * sigma - delta, lower_limit=-z * sigma - delta, mean=np.zeros(2), cov=V
        )
        np.testing.assert_allclose(nis.power, 1.0 - accept, atol=1e-4)

    @pytest.mark.parametrize(
        "make, key, wald_mdv, nis_mdv",
        [
            (near_singular_event_study, "G12", 0.04244501009170398, 0.17146219905127538),
            (lambda: probe_event_study(40, 0), "G40", 0.12025126820396521, 0.09885354443300451),
            (long_pre_event_study, "long_pre", 0.520398526915742, 0.4171022116123146),
        ],
    )
    def test_default_reference_is_unchanged(self, make, key, wald_mdv, nis_mdv):
        # Literals captured on main before the change (Rust backend; the Python
        # backend differs by about 2e-12 relative).
        es = make()
        wald = PreTrendsPower(pretest_form="wald").fit(es)
        rel = np.asarray(wald.violation_weights)
        np.testing.assert_array_equal(rel, np.abs(rel))
        assert np.all(rel > 0)
        np.testing.assert_allclose(wald.mdv, wald_mdv, rtol=1e-10)
        np.testing.assert_allclose(wald.power, 0.8, rtol=1e-10)
        nis = PreTrendsPower(pretest_form="nis").fit(es)
        # The seeded NIS integration is repeatable within a SciPy release but
        # moves by integration error across releases (7.6e-6 relative on
        # 1.16.0 against these 1.18 literals); unseeded releases more.
        if _MVN_CDF_SUPPORTS_RNG:
            np.testing.assert_allclose(nis.mdv, nis_mdv, rtol=1e-4)
        else:
            np.testing.assert_allclose(nis.mdv, nis_mdv, atol=1e-4)


class TestPretrendsElapsedTime:
    """Datetime offsets are exact elapsed days, not whole days."""

    def test_hourly_and_36_hour_timestamps(self):
        t0 = pd.Timestamp("2024-01-01")
        hourly = [t0 + pd.Timedelta(hours=h) for h in (0, 1, 2)]
        rel = _coerce_relative_times_from_reference(hourly, t0 + pd.Timedelta(hours=3))
        np.testing.assert_array_equal(rel, [-3 / 24, -2 / 24, -1 / 24])
        spaced = [t0 + pd.Timedelta(hours=h) for h in (0, 36, 72)]
        rel = _coerce_relative_times_from_reference(spaced, t0 + pd.Timedelta(hours=108))
        np.testing.assert_array_equal(rel, [-4.5, -3.0, -1.5])
        daily = [t0 + pd.Timedelta(days=d) for d in (0, 1, 2)]
        rel = _coerce_relative_times_from_reference(daily, t0 + pd.Timedelta(days=3))
        np.testing.assert_array_equal(rel, [-3.0, -2.0, -1.0])

    @staticmethod
    def _fit_with_time(df, time_col, labels):
        return TwoWayFixedEffects().fit(
            df,
            outcome="outcome",
            treatment="treated",
            time=time_col,
            unit="unit",
            event_study=True,
            spec="pooled",
            post_periods=[labels[4], labels[5]],
            reference_period=labels[3],
        )

    @pytest.mark.parametrize(
        "kind",
        [
            "timestamp",
            "timedelta",
            "utc_object",
        ],
    )
    def test_sub_day_labels_on_the_twfe_route(self, kind):
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        if kind == "timestamp":
            labels = [pd.Timestamp("2024-01-01") + pd.Timedelta(hours=h) for h in range(6)]
            df["ts"] = df["period"].map(dict(enumerate(labels)))
        elif kind == "timedelta":
            labels = [pd.Timedelta(hours=h) for h in range(6)]
            df["ts"] = df["period"].map(dict(enumerate(labels)))
        else:
            labels = [
                pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(hours=h) for h in range(6)
            ]
            df["ts"] = pd.Series([labels[p] for p in df["period"]], index=df.index, dtype=object)
        es = self._fit_with_time(df, "ts", labels)
        wald = PreTrendsPower(pretest_form="wald").fit(es)
        np.testing.assert_array_equal(wald.violation_weights, [3 / 24, 2 / 24, 1 / 24])
        w = np.array([3 / 24, 2 / 24, 1 / 24])
        np.testing.assert_allclose(wald.mdv, _wald_mdv_hand(w, np.asarray(wald.vcov)), rtol=1e-9)

    @staticmethod
    def _object_column_fit(labels):
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        df["ts"] = pd.Series([labels[p] for p in df["period"]], index=df.index, dtype=object)
        return TestPretrendsElapsedTime._fit_with_time(df, "ts", labels)

    @pytest.mark.parametrize("pretest_form", ["wald", "nis"])
    def test_offsets_beyond_the_nanosecond_range(self, pretest_form):
        # 1700 is 182,621 days (about 500 years) before 2200: beyond the
        # ~292-year range of a nanosecond Timedelta.
        labels = [pd.Timestamp(f"{y}-01-01") for y in (1700, 1750, 1800, 2200, 2201, 2202)]
        res = PreTrendsPower(pretest_form=pretest_form).fit(self._object_column_fit(labels))
        w = np.array([182621.0, 164359.0, 146097.0])
        np.testing.assert_array_equal(res.violation_weights, w)
        assert np.isfinite(res.mdv)
        if pretest_form == "wald":
            np.testing.assert_allclose(res.mdv, _wald_mdv_hand(w, np.asarray(res.vcov)), rtol=1e-9)

    @pytest.mark.parametrize("pretest_form", ["wald", "nis"])
    def test_aware_python_datetimes_across_a_dst_change(self, pretest_form):
        # 2024-03-10 is the New York spring-forward date: noon on March 8 is
        # 71 hours, not 72, before noon on March 11. Python subtracts aware
        # datetimes sharing a tzinfo in wall-clock time; offsets are elapsed.
        import datetime as dt
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        labels = [dt.datetime(2024, 3, d, 12, tzinfo=ny) for d in range(8, 14)]
        res = PreTrendsPower(pretest_form=pretest_form).fit(self._object_column_fit(labels))
        w = np.array([71 / 24, 47 / 24, 1.0])
        np.testing.assert_allclose(res.violation_weights, w, rtol=1e-15)
        assert np.isfinite(res.mdv)
        as_pandas = [pd.Timestamp(x) for x in labels]
        ref = PreTrendsPower(pretest_form=pretest_form).fit(self._object_column_fit(as_pandas))
        if pretest_form == "wald" or _MVN_CDF_SUPPORTS_RNG:
            np.testing.assert_allclose(res.mdv, ref.mdv, rtol=1e-10)
        else:
            np.testing.assert_allclose(res.mdv, ref.mdv, atol=1e-4)

    @pytest.mark.parametrize("pretest_form", ["wald", "nis"])
    def test_nanosecond_labels_keep_full_precision(self, pretest_form):
        t0 = pd.Timestamp("2024-01-01")
        labels = [t0 + pd.Timedelta(nanoseconds=100 * k) for k in range(6)]
        res = PreTrendsPower(pretest_form=pretest_form).fit(self._object_column_fit(labels))
        w = np.array([300.0, 200.0, 100.0]) / 86_400e9
        np.testing.assert_allclose(res.violation_weights, w, rtol=1e-15)
        _check_mdv(res, w, pretest_form)

    @pytest.mark.parametrize("pretest_form", ["wald", "nis"])
    def test_long_span_in_a_nanosecond_datetime_column(self, pretest_form):
        # datetime64[ns] holds 1700-2202, but a 500-year nanosecond
        # Timedelta overflows; offsets come from integer ticks instead.
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        years = (1700, 1750, 1800, 2200, 2201, 2202)
        df["ts"] = pd.to_datetime([f"{years[p]}-01-01" for p in df["period"]]).astype(
            "datetime64[ns]"
        )
        labels = [pd.Timestamp(f"{y}-01-01") for y in years]
        es = self._fit_with_time(df, "ts", labels)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            res = PreTrendsPower(pretest_form=pretest_form).fit(es)
        w = np.array([182621.0, 164359.0, 146097.0])
        np.testing.assert_array_equal(res.violation_weights, w)
        _check_mdv(res, w, pretest_form)

    @pytest.mark.parametrize("pretest_form", ["wald", "nis"])
    def test_python_date_column(self, pretest_form):
        import datetime as dt

        days = (0, 3, 8, 10, 11, 12)  # leads 10, 7, 2 days before the reference
        labels = [dt.date(2024, 1, 1) + dt.timedelta(days=d) for d in days]
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            res = PreTrendsPower(pretest_form=pretest_form).fit(self._object_column_fit(labels))
        w = np.array([10.0, 7.0, 2.0])
        np.testing.assert_array_equal(res.violation_weights, w)
        _check_mdv(res, w, pretest_form)

    @pytest.mark.parametrize("pretest_form", ["wald", "nis"])
    def test_python_datetimes_beyond_the_nanosecond_range(self, pretest_form):
        # Python datetimes are converted without pandas, so 1400-2202 (outside
        # a nanosecond Timestamp) keeps elapsed days on every pandas version.
        import datetime as dt

        labels = [dt.datetime(y, 1, 1) for y in (1400, 1600, 1800, 2200, 2201, 2202)]
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            res = PreTrendsPower(pretest_form=pretest_form).fit(self._object_column_fit(labels))
        w = np.array([(dt.datetime(2200, 1, 1) - x).days for x in labels[:3]], dtype=float)
        np.testing.assert_array_equal(res.violation_weights, w)
        _check_mdv(res, w, pretest_form)
        rel = _coerce_relative_times_from_reference([dt.timedelta(days=-220000)], dt.timedelta(0))
        np.testing.assert_array_equal(rel, [-220000.0])

    def test_canonical_label_keeps_numpy_unit_multiplier(self):
        """``np.timedelta64(2, "2h")`` is 4 hours on every pandas version
        (pandas < 2 read it as 2 hours; pandas >= 2 refuses the multiplier)."""
        from diff_diff.results_base import _canonical_calendar_label as canon

        assert canon(np.timedelta64(2, "2h")) == pd.Timedelta(hours=4)
        assert canon(np.datetime64("1970-01-01T04", "2h")) == pd.Timestamp("1970-01-01 04:00")
        assert canon(np.timedelta64(3, "15m")) == pd.Timedelta(minutes=45)
        assert canon(np.datetime64("NaT", "2h")) is pd.NaT
        with pytest.raises(ValueError, match="outside the range"):
            canon(np.timedelta64(2**62, "4D"))
        with pytest.raises(ValueError, match="outside the range"):
            canon(np.datetime64(-(2**62), "2ns"))  # would be numpy's NaT count
        # Finer than a nanosecond: exact whole nanoseconds convert, anything
        # else is refused (pandas would truncate it onto another label).
        assert canon(np.timedelta64(2_000_000_000, "2ps")) == pd.Timedelta(milliseconds=4)
        assert canon(np.datetime64(2_000_000_000, "2ps")) == pd.Timestamp(4_000_000, unit="ns")
        assert canon(np.timedelta64(7_000_000, "fs")) == pd.Timedelta(7, unit="ns")
        assert canon(np.datetime64("NaT", "ps")) is pd.NaT
        for bad in (np.datetime64(2_000_000_001, "2ps"), np.timedelta64(1, "as")):
            with pytest.raises(ValueError, match="whole number of nanoseconds"):
                canon(bad)

    @pytest.mark.parametrize("kind", ["datetime", "timedelta"])
    def test_twfe_unmatched_temporal_selector_is_refused(self, kind):
        """A temporal selector is matched only by its canonical value; a miss
        raises before any raw numpy comparison (numpy < 2 can overflow
        comparing attosecond and nanosecond values and report a false match:
        12 s in ``3as`` ticks 'equalled' a label 2**55 ns later)."""
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        offsets_ns = [0, 4, 8, 12_000_000_000 + 2**55, 2**56, 2**56 + 4]
        if kind == "datetime":
            labels = [pd.Timestamp(o, unit="ns") for o in offsets_ns]
            np_t = np.datetime64
        else:
            labels = [pd.Timedelta(o, unit="ns") for o in offsets_ns]
            np_t = np.timedelta64
        df["t"] = df["period"].map(dict(enumerate(labels)))
        common = dict(
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="t",
            event_study=True,
            spec="pooled",
        )
        absent = np_t(4_000_000_000_000_000_000, "3as")  # exactly 12 s, not observed
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="Reference period .* not found"):
                TwoWayFixedEffects().fit(
                    df, post_periods=labels[4:], reference_period=absent, **common
                )
            with pytest.raises(ValueError, match="Post-period .* not found"):
                TwoWayFixedEffects().fit(
                    df, post_periods=[absent, labels[5]], reference_period=labels[2], **common
                )
            # Positive control with the same numpy scalar once 12 s is observed.
            twelve = labels[0] + pd.Timedelta(seconds=12)
            labels_obs = [labels[0], labels[1], labels[2], twelve, labels[4], labels[5]]
            df_obs = df.assign(t=df["period"].map(dict(enumerate(labels_obs))))
            fit = TwoWayFixedEffects().fit(
                df_obs, post_periods=labels_obs[4:], reference_period=absent, **common
            )
        assert fit.reference_period == twelve

    @pytest.mark.parametrize("spec", ["pooled", "within"])
    @pytest.mark.parametrize(
        "tz",
        [
            "UTC",
            "America/New_York",
            "zoneinfo_new_york",
            pytest.param("dateutil/America/New_York", marks=_DATEUTIL_ZONES_SKIP),
            "zoneinfo_utc",
        ],
    )
    def test_twfe_native_timezone_aware_column(self, spec, tz):
        """A native ``datetime64[ns, tz]`` column fits like its integer-label
        copy (``.values`` drops the zone, so every period indicator used to be
        zero and every coefficient NaN). New York spans the fall-back, whose
        two 01:00 hours are separate periods."""
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        if tz in ("zoneinfo_new_york", "zoneinfo_utc", "dateutil/America/New_York"):
            # zoneinfo / dateutil zones: on pandas < 2, iterating the column
            # or writing it to JSON gave the repeated 01:00 the earlier
            # hour's instant.
            from zoneinfo import ZoneInfo

            zone = {
                "zoneinfo_new_york": ZoneInfo("America/New_York"),
                "zoneinfo_utc": ZoneInfo("UTC"),
                "dateutil/America/New_York": "dateutil/America/New_York",
            }[tz]
            idx = pd.date_range("2024-11-03 04:00", periods=6, freq="h", tz="UTC")
            idx = idx.tz_convert(zone)
        else:
            idx = pd.date_range("2024-11-03 00:00", periods=6, freq="h", tz=tz)
        labels = [idx[i] for i in range(len(idx))]
        df["t"] = pd.Series(idx[df["period"].to_numpy()], index=df.index)
        assert isinstance(df["t"].dtype, pd.DatetimeTZDtype)
        common = dict(outcome="outcome", treatment="treated", unit="unit", event_study=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = TwoWayFixedEffects().fit(
                df,
                time="t",
                spec=spec,
                post_periods=labels[4:],
                reference_period=labels[3],
                **common,
            )
            want = TwoWayFixedEffects().fit(
                df, time="period", spec=spec, post_periods=[4, 5], reference_period=3, **common
            )
        assert np.isfinite(fit.att[~fit.is_reference]).all()
        np.testing.assert_allclose(fit.att, want.att, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(fit.vcov, want.vcov, rtol=1e-12)
        # Exported labels are the observed instants, one per period.
        exported = [pd.Timestamp(x).value for x in fit.event_time.tolist()]
        assert exported == [ts.value for ts in labels]
        assert pd.Timestamp(fit.reference_period).value == labels[3].value
        # Reference on the repeated hour, first post period right after it.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit2 = TwoWayFixedEffects().fit(
                df,
                time="t",
                spec=spec,
                post_periods=labels[2:],
                reference_period=labels[1],
                **common,
            )
            want2 = TwoWayFixedEffects().fit(
                df,
                time="period",
                spec=spec,
                post_periods=[2, 3, 4, 5],
                reference_period=1,
                **common,
            )
        np.testing.assert_allclose(fit2.att, want2.att, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(fit2.vcov, want2.vcov, rtol=1e-12)
        assert [pd.Timestamp(x).value for x in fit2.vcov_index.tolist()] == [
            ts.value for i, ts in enumerate(labels) if i != 1
        ]
        # The DataFrame export keeps each row's instant (pandas < 2 stored the
        # repeated hour at the earlier hour's instant for a zoneinfo zone).
        for f in (fit, fit2):
            frame = f.to_dataframe()
            got = [pd.Timestamp(frame["event_time"].iloc[i]).value for i in range(len(frame))]
            assert got == [ts.value for ts in labels]
            js = pd.read_json(io.StringIO(frame.to_json(date_format="iso")))
            got_js = [pd.Timestamp(x).value for x in js["event_time"]]
            assert got_js == [ts.value for ts in labels]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # pandas 3 deprecates "epoch"
                epoch = json.loads(frame.to_json(date_format="epoch", date_unit="ns"))
            got_ep = [pd.Timestamp(epoch["event_time"][str(i)]).value for i in range(len(frame))]
            assert got_ep == [ts.value for ts in labels]
        if tz in ("UTC", "zoneinfo_utc"):
            # Calendars pandas stores correctly keep the native dtype, so the
            # export merges back onto the original calendar column.
            frame = fit.to_dataframe()
            assert isinstance(frame["event_time"].dtype, pd.DatetimeTZDtype)
            merged = frame.merge(
                pd.DataFrame({"event_time": idx, "k": range(len(idx))}), on="event_time"
            )
            assert merged["k"].tolist() == list(range(len(idx)))
        ref_row = fit2.to_dataframe().set_index("is_reference").loc[True]
        assert pd.Timestamp(ref_row["event_time"]).value == labels[1].value

    @pytest.mark.parametrize(
        "zone_kind", ["zoneinfo", pytest.param("dateutil", marks=_DATEUTIL_ZONES_SKIP)]
    )
    def test_repeated_hour_detection(self, zone_kind):
        """Only the second occurrence of a repeated daylight-saving hour
        triggers the pandas < 2 object-column export; the first occurrence,
        UTC and nanosecond-shifted labels do not, and no warning is raised."""
        from zoneinfo import ZoneInfo

        from diff_diff.results_base import _in_repeated_hour

        zone = {
            "zoneinfo": ZoneInfo("America/New_York"),
            "dateutil": "dateutil/America/New_York",
        }[zone_kind]
        idx = pd.date_range("2024-11-03 04:00", periods=4, freq="h", tz="UTC")
        idx = idx.tz_convert(zone)
        flags = [_in_repeated_hour(idx[i]) for i in range(len(idx))]
        assert flags == [False, False, True, False]  # 00:00, 01:00 EDT, 01:00 EST
        shifted = pd.Timestamp("2024-11-03 06:00", tz="UTC") + pd.Timedelta(123, unit="ns")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert _in_repeated_hour(shifted) is False
            assert _in_repeated_hour(shifted.tz_convert(ZoneInfo("America/New_York"))) is True

    @pytest.mark.parametrize("edt_first", [True, False])
    def test_twfe_object_column_of_python_datetimes_across_fall_back(self, edt_first):
        """An object column of raw Python ``ZoneInfo`` datetimes holding both
        01:00 hours of the New York fall-back: Python compares the two as
        equal (same zone and wall time, ``fold`` ignored), so they used to be
        one period. Each is its own period, selectable as the reference or a
        post period, and a 02:00 reference gives three leads with covariance
        parity against the integer-labelled fit and weights [3, 2, 1] / 24."""
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        hours = [
            datetime.datetime(2024, 11, 3, 0, tzinfo=ny),
            datetime.datetime(2024, 11, 3, 1, tzinfo=ny, fold=0),
            datetime.datetime(2024, 11, 3, 1, tzinfo=ny, fold=1),
            datetime.datetime(2024, 11, 3, 2, tzinfo=ny),
            datetime.datetime(2024, 11, 3, 3, tzinfo=ny),
            datetime.datetime(2024, 11, 3, 4, tzinfo=ny),
        ]
        assert hours[1] == hours[2]  # Python's wall-time comparison
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        if not edt_first:
            df = df.iloc[::-1].reset_index(drop=True)  # EST row appears first
        df["t"] = pd.Series([hours[p] for p in df["period"]], index=df.index, dtype=object)
        common = dict(
            outcome="outcome",
            treatment="treated",
            unit="unit",
            event_study=True,
            spec="pooled",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = TwoWayFixedEffects().fit(
                df,
                time="t",
                post_periods=[hours[4], hours[5]],
                reference_period=hours[3],
                **common,
            )
            want = TwoWayFixedEffects().fit(
                df, time="period", post_periods=[4, 5], reference_period=3, **common
            )
            fit_ref = TwoWayFixedEffects().fit(
                df, time="t", post_periods=hours[3:], reference_period=hours[2], **common
            )
            want_ref = TwoWayFixedEffects().fit(
                df, time="period", post_periods=[3, 4, 5], reference_period=2, **common
            )
            fit_post = TwoWayFixedEffects().fit(
                df, time="t", post_periods=hours[2:], reference_period=hours[0], **common
            )
            want_post = TwoWayFixedEffects().fit(
                df, time="period", post_periods=[2, 3, 4, 5], reference_period=0, **common
            )
        np.testing.assert_allclose(fit.att, want.att, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(fit.vcov, want.vcov, rtol=1e-12)
        assert pd.Timestamp(fit_ref.reference_period).value == pd.Timestamp(hours[2]).value
        np.testing.assert_allclose(fit_ref.att, want_ref.att, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(fit_post.att, want_post.att, rtol=1e-12, equal_nan=True)
        res = PreTrendsPower(pretest_form="wald").fit(fit)
        assert res.n_pre_periods == 3
        np.testing.assert_allclose(
            res.violation_weights, np.array([3.0, 2.0, 1.0]) / 24.0, rtol=1e-12
        )

    @pytest.mark.parametrize("utc_first", [True, False])
    def test_twfe_object_column_one_instant_in_two_zones(self, utc_first):
        """The first treated hour written as 06:00 UTC for half the units and
        01:00 EST for the rest is ONE period (the two hash differently, so it
        used to be two rows and the surviving copy was tested as a lead)."""
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        utc = datetime.timezone.utc
        idx = pd.date_range("2024-11-03 01:00", periods=6, freq="h", tz="UTC")
        hours = [idx[i].tz_convert(ny) for i in range(6)]  # 6th instant = 01:00 EST
        alt = idx[5].tz_convert(utc).to_pydatetime()
        assert pd.Timestamp(alt) == hours[5]
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=5, seed=2)
        if not utc_first:
            df = df.iloc[::-1].reset_index(drop=True)
        labels = [
            alt if (p == 5 and u % 2 == 0) else hours[p] for p, u in zip(df["period"], df["unit"])
        ]
        df["t"] = pd.Series(labels, index=df.index, dtype=object)
        common = dict(
            outcome="outcome",
            treatment="treated",
            unit="unit",
            event_study=True,
            spec="pooled",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = TwoWayFixedEffects().fit(
                df, time="t", post_periods=[hours[5]], reference_period=hours[4], **common
            )
            want = TwoWayFixedEffects().fit(
                df, time="period", post_periods=[5], reference_period=4, **common
            )
        assert len(fit.event_time) == 6
        np.testing.assert_allclose(fit.att, want.att, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(fit.vcov, want.vcov, rtol=1e-12)
        res = PreTrendsPower(pretest_form="wald").fit(fit, pre_periods=[hours[3]])
        ref = PreTrendsPower(pretest_form="wald").fit(want, pre_periods=[3])
        assert res.n_pre_periods == 1
        np.testing.assert_allclose(res.mdv / 24, ref.mdv, rtol=1e-10)

    def test_twfe_object_column_beyond_timestamp_range(self):
        """Aware Python datetimes in year 2400 (New York fall-back): pandas
        >= 2 keeps the two 01:00 hours apart; pandas < 2 cannot represent them
        as Timestamps, and the fit is refused instead of pooling them."""
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        hours = [
            datetime.datetime(2400, 11, 5, 0, tzinfo=ny),
            datetime.datetime(2400, 11, 5, 1, tzinfo=ny, fold=0),
            datetime.datetime(2400, 11, 5, 1, tzinfo=ny, fold=1),
            datetime.datetime(2400, 11, 5, 2, tzinfo=ny),
            datetime.datetime(2400, 11, 5, 3, tzinfo=ny),
            datetime.datetime(2400, 11, 5, 4, tzinfo=ny),
        ]
        assert hours[1].utcoffset() != hours[2].utcoffset()
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        df["t"] = pd.Series([hours[p] for p in df["period"]], index=df.index, dtype=object)
        kw = dict(
            outcome="outcome",
            treatment="treated",
            unit=None,
            time="t",
            event_study=True,
            spec="pooled",
            post_periods=[hours[4], hours[5]],
            reference_period=hours[3],
        )
        if int(pd.__version__.split(".")[0]) < 2:
            with pytest.raises(ValueError, match="cannot represent as a Timestamp"):
                TwoWayFixedEffects().fit(df, **kw)
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = TwoWayFixedEffects().fit(df, **kw)
        res = PreTrendsPower(pretest_form="wald").fit(fit)
        assert res.n_pre_periods == 3
        np.testing.assert_allclose(
            res.violation_weights, np.array([3.0, 2.0, 1.0]) / 24.0, rtol=1e-12
        )

    def test_numpy_selectors_for_timezone_aware_column_are_refused(self):
        """numpy datetimes carry no zone, so for a timezone-aware column they
        are out of the input contract; they must be refused, never matched to
        a different period."""
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        idx = pd.date_range("2024-11-03 00:00", periods=6, freq="h", tz="America/New_York")
        df["t"] = idx[df["period"].to_numpy()]
        u = pd.unique(df.sort_values("period")["t"].values)  # naive UTC datetime64
        assert isinstance(u[0], np.datetime64)
        kw = dict(
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="t",
            event_study=True,
            spec="pooled",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="Reference period .* not found"):
                TwoWayFixedEffects().fit(
                    df, post_periods=list(idx[4:]), reference_period=u[3], **kw
                )
            with pytest.raises(ValueError, match="Post-period .* not found"):
                TwoWayFixedEffects().fit(
                    df, post_periods=[u[4], u[5]], reference_period=idx[3], **kw
                )
            fit = TwoWayFixedEffects().fit(
                df, post_periods=list(idx[4:]), reference_period=idx[3], **kw
            )
        with pytest.raises(ValueError, match="not eligible"):
            PreTrendsPower(pretest_form="wald").fit(fit, pre_periods=[u[0]])

    @pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
    def test_plot_keeps_both_fall_back_hours(self, backend):
        """A native zoneinfo New York column, the first 01:00 as reference and
        the second as the first post-period: the plot labels each hour with
        its own instant (pandas < 2 read the second back as the first)."""
        from zoneinfo import ZoneInfo

        from diff_diff import plot_event_study

        if backend == "matplotlib":
            pytest.importorskip("matplotlib")
            import matplotlib

            matplotlib.use("Agg")
        else:
            pytest.importorskip("plotly")
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        idx = pd.date_range("2024-11-03 04:00", periods=6, freq="h", tz="UTC")
        idx = idx.tz_convert(ZoneInfo("America/New_York"))
        labels = [idx[i] for i in range(6)]
        df["t"] = pd.Series(idx[df["period"].to_numpy()], index=df.index)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = TwoWayFixedEffects().fit(
                df,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="t",
                event_study=True,
                post_periods=labels[2:],
                reference_period=labels[1],
            )
        want = [str(x) for x in labels]
        assert want[1] != want[2]
        if backend == "matplotlib":
            import matplotlib.pyplot as plt

            ax = plot_event_study(fit)
            assert [t.get_text() for t in ax.get_xticklabels()] == want
            plt.close(ax.get_figure())
        else:
            fig = plot_event_study(fit, backend="plotly")
            points = [tr for tr in fig.data if tr.customdata is not None]
            placed = {int(x): str(label) for tr in points for x, label in zip(tr.x, tr.customdata)}
            assert placed == dict(enumerate(want))

    @pytest.mark.parametrize("mode", ["explicit", "inferred", "dataframe"])
    @pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
    def test_plot_selectors_match_by_instant(self, backend, mode):
        """Plot selectors given in UTC for a New York column match the stored
        labels by instant (the second 01:00 as 06:00 UTC hashes differently
        from the stored label) on every route: explicit reference / periods /
        pre_periods normalize, mark, select and shade as the local labels do;
        with ``pre_periods`` omitted the inferred pre/post partition keeps the
        second 01:00 (first post-period) unshaded; a DataFrame input matches
        the same way."""
        from zoneinfo import ZoneInfo

        from diff_diff import plot_event_study

        if backend == "matplotlib":
            pytest.importorskip("matplotlib")
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        else:
            pytest.importorskip("plotly")
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        idx = pd.date_range("2024-11-03 04:00", periods=6, freq="h", tz="UTC")
        idx = idx.tz_convert(ZoneInfo("America/New_York"))
        labels = [idx[i] for i in range(6)]
        df["t"] = pd.Series(idx[df["period"].to_numpy()], index=df.index)
        # explicit / dataframe: the second 01:00 is a pre-period, named as the
        # plot reference; inferred: it is the first post-period.
        first_post = 2 if mode == "inferred" else 3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = TwoWayFixedEffects().fit(
                df,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="t",
                event_study=True,
                post_periods=labels[first_post:],
                reference_period=labels[1],
            )
        utc = [x.tz_convert("UTC") for x in labels]
        assert utc[2] == labels[2] and hash(utc[2]) != hash(labels[2])
        if mode == "dataframe":
            source = pd.DataFrame({"period": pd.Series(idx), "effect": fit.att, "se": fit.se})
        else:
            source = fit

        def render(sel):
            if mode == "inferred":
                kw = dict(periods=sel)
            else:
                kw = dict(reference_period=sel[2], periods=sel[1:], pre_periods=sel[1:3])
            if backend == "matplotlib":
                ax = plot_event_study(source, show=False, **kw)
                lines = [
                    (np.asarray(ln.get_xdata(), float).tolist(), np.asarray(ln.get_ydata(), float))
                    for ln in ax.get_lines()
                ]
                segs = [
                    np.asarray(seg, float)
                    for c in ax.collections
                    if hasattr(c, "get_segments")
                    for seg in c.get_segments()
                ]
                span_x = [
                    p.get_patch_transform().transform(p.get_path().vertices)[:, 0]
                    for p in ax.patches
                ]
                ticks = [t.get_text() for t in ax.get_xticklabels()]
                plt.close(ax.get_figure())
                return (lines, segs, span_x, ticks), span_x
            fig = plot_event_study(source, backend="plotly", show=False, **kw)
            traces = [
                (tr.name, list(tr.x or ()), np.asarray(tr.y if tr.y is not None else (), float))
                for tr in fig.data
            ]
            shapes = [(s.type, s.x0, s.x1) for s in fig.layout.shapes]
            span_x = [np.array([s.x0, s.x1], float) for s in fig.layout.shapes if s.type == "rect"]
            return (traces, shapes), span_x

        (local, local_spans), (from_utc, _) = render(labels), render(utc)
        assert len(local) == len(from_utc)
        for a, b in zip(local, from_utc):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                if isinstance(x, tuple):
                    assert len(x) == len(y)
                    for xi, yi in zip(x, y):
                        if isinstance(xi, np.ndarray):
                            np.testing.assert_array_equal(xi, yi)
                        else:
                            assert xi == yi
                elif isinstance(x, np.ndarray):
                    np.testing.assert_array_equal(x, y)
                else:
                    assert x == y
        if mode == "inferred":
            # Only the first 00:00 (x = 0) is pre; the reference (x = 1) and
            # the second 01:00 (x = 2, first post-period) are unshaded.
            assert local_spans and max(float(np.max(x)) for x in local_spans) <= 0.5
        if mode == "dataframe":
            # Both 01:00 hours keep their own label and estimate (pandas < 2
            # iteration gave the second the first's instant, merging them),
            # and the zero reference sits at 06:00 UTC (x = 1).
            att = np.asarray(fit.att, float)
            want = {x: att[i] - att[2] for x, i in enumerate(range(1, 6))}
            assert want[0] != want[1]
            if backend == "matplotlib":
                lines, _, _, ticks = local
                assert ticks == [str(x) for x in labels[1:]]
                pts = [(x, y) for xs, ys in lines for x, y in zip(xs, ys) if np.isfinite(y)]
                for x, y in want.items():
                    assert any(px == x and abs(py - y) < 1e-12 for px, py in pts)
            else:
                fig = plot_event_study(
                    source,
                    backend="plotly",
                    show=False,
                    reference_period=utc[2],
                    periods=utc[1:],
                    pre_periods=utc[1:3],
                )
                pts = {}
                for tr in fig.data:
                    if tr.customdata is None:
                        continue
                    for x, y, lab in zip(tr.x, tr.y, tr.customdata):
                        pts[int(x)] = (float(y), str(lab))
                assert {x: lab for x, (_, lab) in pts.items()} == {
                    x: str(labels[x + 1]) for x in range(5)
                }
                for x, y in want.items():
                    assert abs(pts[x][0] - y) < 1e-12
                assert pts[1][0] == 0.0
        if mode != "inferred":
            # The second 01:00, named as the plot reference, is normalized to 0.
            ref_y = fit.att[[i for i, t in enumerate(fit.event_time) if t == labels[2]][0]]
            assert np.isfinite(ref_y) and ref_y != 0.0
            if backend == "plotly":
                ys = np.concatenate([t[2] for t in local[0] if len(t[2])])
                assert 0.0 in ys and ref_y not in ys

    def test_twfe_native_zoneinfo_jk1_refit(self):
        """The absorbed (within) survey replicate refit builds its period
        indicators from the same zone-preserving values: a JK1 fit on a native
        zoneinfo New York column across the fall-back matches its integer-label
        copy (coefficients and full covariance)."""
        from zoneinfo import ZoneInfo

        from diff_diff import SurveyDesign

        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        idx = pd.date_range("2024-11-03 04:00", periods=6, freq="h", tz="UTC")
        idx = idx.tz_convert(ZoneInfo("America/New_York"))
        labels = [idx[i] for i in range(len(idx))]
        df["t"] = pd.Series(idx[df["period"].to_numpy()], index=df.index)
        df["w"] = 1.0
        group = df["unit"].to_numpy() % 8
        rep_cols = []
        for g in range(8):
            col = f"jk_{g}"
            df[col] = np.where(group == g, 0.0, 8.0 / 7.0)
            rep_cols.append(col)
        design = SurveyDesign(weights="w", replicate_weights=rep_cols, replicate_method="JK1")
        common = dict(
            outcome="outcome",
            treatment="treated",
            unit="unit",
            event_study=True,
            spec="within",
            survey_design=design,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = TwoWayFixedEffects().fit(
                df, time="t", post_periods=labels[2:], reference_period=labels[1], **common
            )
            want = TwoWayFixedEffects().fit(
                df, time="period", post_periods=[2, 3, 4, 5], reference_period=1, **common
            )
        assert np.isfinite(fit.se[~fit.is_reference]).all()
        np.testing.assert_allclose(fit.att, want.att, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(fit.vcov, want.vcov, rtol=1e-12)

    @pytest.mark.parametrize("selector_type", ["python", "pandas"])
    def test_twfe_dst_repeated_hour_selectors(self, selector_type):
        """New York fall-back: the two 01:00 hours are different periods. A
        selector for the later one picks it through ``reference_period``,
        ``post_periods`` and ``pre_periods`` (Python datetimes in one zone
        compare by wall time and ignore ``fold``), and is refused once that
        instant is not observed."""
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        ny = list(pd.date_range("2024-11-03 00:00", periods=6, freq="h", tz="America/New_York"))
        assert str(ny[1]).endswith("-04:00") and str(ny[2]).endswith("-05:00")
        # object-backed labels; the native tz-aware column has its own
        # regression (test_twfe_native_timezone_aware_column).
        df["t"] = df["period"].map(dict(enumerate(ny))).astype(object)

        def sel(i):
            return ny[i].to_pydatetime() if selector_type == "python" else ny[i]

        common = dict(
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="t",
            event_study=True,
            spec="pooled",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = TwoWayFixedEffects().fit(
                df, post_periods=[sel(4), sel(5)], reference_period=sel(2), **common
            )
            want = TwoWayFixedEffects().fit(
                df.assign(t=df["period"]), post_periods=[4, 5], reference_period=2, **common
            )
            fit_post = TwoWayFixedEffects().fit(
                df,
                post_periods=[sel(2), sel(3), sel(4), sel(5)],
                reference_period=sel(0),
                **common,
            )
            want_post = TwoWayFixedEffects().fit(
                df.assign(t=df["period"]),
                post_periods=[2, 3, 4, 5],
                reference_period=0,
                **common,
            )
            dropped = df[df["period"] != 2]
            with pytest.raises(ValueError, match="Reference period .* not found"):
                TwoWayFixedEffects().fit(
                    dropped, post_periods=[sel(4), sel(5)], reference_period=sel(2), **common
                )
        assert fit.reference_period == ny[2]
        np.testing.assert_allclose(fit.att, want.att, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(fit_post.att, want_post.att, rtol=1e-12, equal_nan=True)

        # The same instants written in UTC (Python or pandas): equal to the
        # stored New York labels but hashed differently. Both leads are kept.
        def utc(i):
            ts = ny[i].tz_convert("UTC")
            return ts.to_pydatetime() if selector_type == "python" else ts

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_utc = TwoWayFixedEffects().fit(
                df, post_periods=[utc(4), utc(5)], reference_period=utc(2), **common
            )
            with pytest.raises(ValueError, match="Reference period .* not found"):
                TwoWayFixedEffects().fit(
                    dropped, post_periods=[utc(4), utc(5)], reference_period=utc(2), **common
                )
        assert fit_utc.reference_period == ny[2]
        np.testing.assert_allclose(fit_utc.att, want.att, rtol=1e-12, equal_nan=True)
        want_pre = TwoWayFixedEffects().fit(
            df.assign(t=df["period"]), post_periods=[4, 5], reference_period=3, **common
        )
        fit_pre = TwoWayFixedEffects().fit(
            df, post_periods=[sel(4), sel(5)], reference_period=sel(3), **common
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # The repeated hour in UTC as a POST selector.
            fit_post_utc = TwoWayFixedEffects().fit(
                df,
                post_periods=[utc(2), utc(3), utc(4), utc(5)],
                reference_period=sel(0),
                **common,
            )
            with pytest.raises(ValueError, match="Post-period .* not found"):
                TwoWayFixedEffects().fit(
                    dropped, post_periods=[utc(2), utc(4)], reference_period=sel(0), **common
                )
        np.testing.assert_allclose(fit_post_utc.att, want_post.att, rtol=1e-12, equal_nan=True)
        two = PreTrendsPower(pretest_form="wald").fit(fit_pre, pre_periods=[sel(1), utc(2)])
        assert two.n_pre_periods == 2
        two_ref = PreTrendsPower(pretest_form="wald").fit(want_pre, pre_periods=[1, 2])
        np.testing.assert_allclose(two.mdv / 24, two_ref.mdv, rtol=1e-10)
        np.testing.assert_allclose(two.vcov, two_ref.vcov, rtol=1e-12)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_pre_dropped = TwoWayFixedEffects().fit(
                dropped, post_periods=[sel(4), sel(5)], reference_period=sel(3), **common
            )
        with pytest.raises(ValueError, match="not eligible"):
            PreTrendsPower(pretest_form="wald").fit(fit_pre_dropped, pre_periods=[utc(2)])
        with pytest.raises(ValueError, match="duplicate"):
            PreTrendsPower(pretest_form="wald").fit(fit_pre, pre_periods=[sel(2), utc(2)])
        one = PreTrendsPower(pretest_form="wald").fit(fit, pre_periods=[sel(1)])
        assert one.n_pre_periods == 1
        ref = PreTrendsPower(pretest_form="wald").fit(want, pre_periods=[1])
        # per-day slope: 1 hour = 1/24 day
        np.testing.assert_allclose(one.mdv / 24, ref.mdv, rtol=1e-10)

    @pytest.mark.parametrize("kind", ["datetime", "timedelta"])
    def test_twfe_sub_nanosecond_selectors(self, kind):
        """On a 0 / 4 ms / 4 s ... grid, picosecond selectors for 4 ms pick 4 ms
        through ``reference_period``, ``post_periods`` and ``pre_periods`` on
        every pandas version; a selector 2 ps off any label is refused."""
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        offsets_ns = [0, 4_000_000, 4_000_000_000, 5_000_000_000, 6_000_000_000, 7_000_000_000]
        if kind == "datetime":
            labels = [pd.Timestamp(o, unit="ns") for o in offsets_ns]
            np_t = np.datetime64
        else:
            labels = [pd.Timedelta(o, unit="ns") for o in offsets_ns]
            np_t = np.timedelta64
        df["t"] = df["period"].map(dict(enumerate(labels)))

        def ps(o_ns, extra=0):
            return np_t(o_ns * 500 + extra, "2ps")

        common = dict(
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="t",
            event_study=True,
            spec="pooled",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = TwoWayFixedEffects().fit(
                df, post_periods=labels[4:], reference_period=labels[1], **common
            )
            got = TwoWayFixedEffects().fit(
                df,
                post_periods=[ps(o) for o in offsets_ns[4:]],
                reference_period=ps(offsets_ns[1]),
                **common,
            )
            with pytest.raises(ValueError, match="whole number of nanoseconds"):
                TwoWayFixedEffects().fit(
                    df,
                    post_periods=labels[4:],
                    reference_period=ps(offsets_ns[1], extra=1),
                    **common,
                )
        assert got.reference_period == labels[1]
        np.testing.assert_allclose(got.att, want.att, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(got.vcov, want.vcov, rtol=1e-12)
        a = PreTrendsPower(pretest_form="wald").fit(want, pre_periods=[labels[0], labels[2]])
        b = PreTrendsPower(pretest_form="wald").fit(got, pre_periods=[ps(0), ps(offsets_ns[2])])
        np.testing.assert_allclose(b.violation_weights, a.violation_weights, rtol=1e-12)
        np.testing.assert_allclose(b.mdv, a.mdv, rtol=1e-12)
        with pytest.raises(ValueError, match="whole number of nanoseconds"):
            PreTrendsPower(pretest_form="wald").fit(got, pre_periods=[ps(0, extra=1)])

    @pytest.mark.parametrize("vcov_type", [None, "hc2_bm"])
    @pytest.mark.parametrize("kind", ["datetime", "timedelta"])
    @pytest.mark.parametrize(
        "selectors", ["pandas", "numpy_unique", "numpy_to_numpy", "numpy_unit_multiplier"]
    )
    def test_twfe_temporal_column_selectors_on_every_pandas_version(
        self, kind, selectors, vcov_type
    ):
        """Hourly datetime / timedelta TWFE columns with pandas- or numpy-scalar
        selectors give the same calendar labels and elapsed-day weights on
        every pandas / numpy version. On pandas < 2 the labels used to arrive
        as numpy scalars whose ``.tolist()`` gave integer nanoseconds: the fit
        raised, or (timedelta, numpy selectors) the weights were nanoseconds
        and the Wald MDV 1.28e-13 instead of about 11 per day."""
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        if kind == "datetime":
            labels = [pd.Timestamp("2024-01-01") + pd.Timedelta(hours=h) for h in range(6)]
        else:
            labels = [pd.Timedelta(hours=h) for h in range(6)]
        df["t"] = df["period"].map(dict(enumerate(labels)))
        if selectors == "pandas":
            sel = labels
        elif selectors == "numpy_unique":
            sel = list(df["t"].unique())
        elif selectors == "numpy_to_numpy":
            sel = list(np.unique(df["t"].to_numpy()))
        else:
            # numpy scalars in a multiplied unit (30-minute ticks): pandas < 2
            # dropped the multiplier, so hour 4 was read as hour 2 and could
            # silently select the wrong period.
            unit = "datetime64[30m]" if kind == "datetime" else "timedelta64[30m]"
            sel = [np.asarray(x.to_numpy()).astype(unit)[()] for x in labels]
            assert np.datetime_data(sel[4].dtype) == ("m", 30)
        est_kw = {"vcov_type": vcov_type} if vcov_type else {}
        common = dict(
            outcome="outcome", treatment="treated", unit="unit", event_study=True, spec="pooled"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = TwoWayFixedEffects(**est_kw).fit(
                df, time="t", post_periods=[sel[4], sel[5]], reference_period=sel[3], **common
            )
            # Relabeling the integer grid preserves the covariance and the
            # per-period df (Bell-McCaffrey looks selectors up by label).
            fit_int = TwoWayFixedEffects(**est_kw).fit(
                df, time="period", post_periods=[4, 5], reference_period=3, **common
            )
        np.testing.assert_allclose(fit.vcov, fit_int.vcov, rtol=1e-12)
        if vcov_type == "hc2_bm":
            np.testing.assert_allclose(fit.df, fit_int.df, rtol=1e-12)
        scalar = pd.Timestamp if kind == "datetime" else pd.Timedelta
        assert all(isinstance(x, scalar) for x in fit.event_time.tolist())
        assert fit.reference_period == labels[3]
        assert list(fit.post_periods) == labels[4:]
        w = np.array([3.0, 2.0, 1.0]) / 24.0
        for form in ("wald", "nis"):
            res = PreTrendsPower(pretest_form=form).fit(fit)
            np.testing.assert_allclose(res.violation_weights, w, rtol=1e-12)
            _check_mdv(res, w, form)
        sub = PreTrendsPower(pretest_form="wald").fit(fit, pre_periods=[sel[0], sel[1]])
        np.testing.assert_allclose(sub.violation_weights, w[:2], rtol=1e-12)

    def test_numpy_temporal_scalars(self):
        t0 = pd.Timestamp("2024-01-01")
        stamps = [t0 + pd.Timedelta(hours=h) for h in (0, 1, 2)]
        ref = t0 + pd.Timedelta(hours=3)
        expected = [-3 / 24, -2 / 24, -1 / 24]
        np.testing.assert_array_equal(
            _coerce_relative_times_from_reference([s.to_datetime64() for s in stamps], ref),
            expected,
        )
        np.testing.assert_array_equal(
            _coerce_relative_times_from_reference(stamps, ref.to_datetime64()), expected
        )
        deltas = [np.timedelta64(h, "h") for h in (0, 1, 2)]
        np.testing.assert_array_equal(
            _coerce_relative_times_from_reference(deltas, np.timedelta64(3, "h")), expected
        )

    @pytest.mark.parametrize("pretest_form", ["wald", "nis"])
    def test_numpy_reference_on_the_twfe_route(self, pretest_form):
        df = generate_did_data(n_units=40, n_periods=6, treatment_period=4, seed=2)
        years = (1700, 1750, 1800, 2200, 2201, 2202)
        df["ts"] = pd.to_datetime([f"{years[p]}-01-01" for p in df["period"]]).astype(
            "datetime64[ns]"
        )
        labels = [pd.Timestamp(f"{y}-01-01") for y in years]
        es = self._fit_with_time(df, "ts", labels)
        a = PreTrendsPower(pretest_form=pretest_form).fit(es)
        # The reference taken from the column as a numpy scalar.
        np_labels = list(labels)
        np_labels[3] = df["ts"].to_numpy()[df["period"].to_numpy() == 3][0]
        assert isinstance(np_labels[3], np.datetime64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            b = PreTrendsPower(pretest_form=pretest_form).fit(
                self._fit_with_time(df, "ts", np_labels)
            )
        np.testing.assert_array_equal(b.violation_weights, [182621.0, 164359.0, 146097.0])
        np.testing.assert_array_equal(a.violation_weights, b.violation_weights)
        np.testing.assert_allclose(b.mdv, a.mdv, rtol=1e-10 if pretest_form == "wald" else 1e-3)


class TestPretrendsWaldSingularCovariance:
    """A Wald pretest on a numerically singular or invalid covariance is
    undefined: NaN with one warning per call (direction A, not pinv)."""

    def test_fewer_clusters_than_coefficients_is_refused(self):
        for scale in (1.0, 10.0):
            es = singular_event_study(scale)
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                res = PreTrendsPower(pretest_form="wald").fit(es)
            msgs = _wald_warnings(rec)
            assert len(msgs) == 1
            assert "rank 6 of 9" in str(msgs[0].message)
            for value in (res.mdv, res.power, res.noncentrality, res.test_statistic):
                assert np.isnan(value)
            assert np.isfinite(res.critical_value)
            assert res.power_adequate is False
            assert "Wald pretest undefined" in res.summary()
            assert "nan" not in res.summary().lower()

    def test_every_public_path_is_refused_once(self):
        es = singular_event_study()
        pt = PreTrendsPower(pretest_form="wald")
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            assert np.isnan(pt.power_at(es, 1.0))
        assert len(_wald_warnings(rec)) == 1

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            curve = pt.power_curve(es, n_points=4)
        assert len(_wald_warnings(rec)) == 1
        assert np.all(np.isnan(curve.powers)) and np.isnan(curve.mdv)
        assert curve.refusal_reason is not None
        assert "nan" not in curve.summary().lower()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = pt.fit(es)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            assert np.isnan(res.power_at(1.0))
        assert len(_wald_warnings(rec)) == 1

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            sens = pt.sensitivity_to_honest_did(es)
        assert len(_wald_warnings(rec)) == 1
        assert np.isnan(sens["mdv_in_ses"])
        assert "Wald pretest undefined" in sens["interpretation"]

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            assert np.isnan(compute_mdv(es, pretest_form="wald"))
        assert len(_wald_warnings(rec)) == 1

    @pytest.mark.slow
    def test_nis_on_the_singular_panel_is_finite_and_scale_equivariant(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m1 = PreTrendsPower(pretest_form="nis").fit(singular_event_study(1.0)).mdv
            m10 = PreTrendsPower(pretest_form="nis").fit(singular_event_study(10.0)).mdv
        assert np.isfinite(m1)
        rtol = 1e-6 if _MVN_CDF_SUPPORTS_RNG else 1e-3
        np.testing.assert_allclose(m10, 10.0 * m1, rtol=rtol)

    def test_near_singular_full_rank_is_accepted_and_scale_equivariant(self):
        es1 = near_singular_event_study(1.0)
        V = np.asarray(PreTrendsPower(pretest_form="wald").fit(es1).vcov)
        sd = np.sqrt(np.diag(V))
        min_eig = np.linalg.eigvalsh(V / np.outer(sd, sd))[0]
        assert 1e-4 <= min_eig <= 1e-2
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            m1 = PreTrendsPower(pretest_form="wald").fit(es1).mdv
            m10 = PreTrendsPower(pretest_form="wald").fit(near_singular_event_study(10.0)).mdv
        assert not _wald_warnings(rec)
        np.testing.assert_allclose(m10, 10.0 * m1, rtol=1e-10)

    def test_invalid_covariance_on_a_stored_result(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = PreTrendsPower(pretest_form="wald").fit(
                long_pre_event_study(), pre_periods=[3, 4]
            )
        nan_off = np.array([[1.0, np.nan], [np.nan, 1.0]])
        with pytest.warns(UserWarning, match="non-finite entries"):
            assert np.isnan(dataclasses.replace(base, vcov=nan_off).power_at(1.0))
        asym = np.array([[1.0, 3e-25], [0.0, 1e-50]])
        with pytest.warns(UserWarning, match="asymmetric correlation matrix"):
            assert np.isnan(dataclasses.replace(base, vcov=asym).power_at(1.0))

    def test_asymmetric_block_on_the_container_route(self):
        rows = {
            0: (0.0, 1.0, 0.0, 1.0, (-1.96, 1.96)),
            1: (0.0, 1e-25, 0.0, 1.0, (-1.96e-25, 1.96e-25)),
            3: (1.0, 1.0, 1.0, 0.3, (-0.96, 2.96)),
            4: (1.0, 1.0, 1.0, 0.3, (-0.96, 2.96)),
        }
        vcov = np.eye(4)
        vcov[:2, :2] = [[1.0, 3e-25], [0.0, 1e-50]]
        surface = calendar_surface(rows, reference=2, post_periods=[3, 4], vcov=vcov)
        with pytest.warns(UserWarning, match="asymmetric correlation matrix"):
            res = PreTrendsPower(pretest_form="wald").fit(surface)
        assert np.isnan(res.mdv) and np.isnan(res.power)


class TestPretrendsWaldTargetAtOrBelowAlpha:
    """With no violation the Wald test rejects at rate alpha, so a target
    power at or below alpha has MDV 0 (previously a positive MDV from the
    normal-approximation fallback: 0.273 at target 0.05, alpha 0.10)."""

    @pytest.mark.parametrize("target", [0.05, 0.10])
    def test_mdv_is_zero(self, target):
        es = long_pre_event_study()
        pt = PreTrendsPower(pretest_form="wald", alpha=0.10, power=target)
        res = pt.fit(es)
        assert res.mdv == 0.0
        assert res.power == res.alpha  # the exact null, not ncx2.sf at nc=0
        assert res.power_adequate
        curve = pt.power_curve(es, n_points=5)
        assert curve.M_values[-1] > 0
        assert np.all(np.diff(curve.powers) > 0)
        mdv80 = PreTrendsPower(pretest_form="wald", alpha=0.10).fit(es).mdv
        np.testing.assert_allclose(curve.M_values[-1], 2.5 * mdv80, rtol=1e-12)

    def test_target_just_above_alpha_is_positive(self):
        res = PreTrendsPower(pretest_form="wald", alpha=0.10, power=0.11).fit(
            long_pre_event_study()
        )
        assert res.mdv > 0
        np.testing.assert_allclose(res.power, 0.11, rtol=1e-8)


class TestWaldPrecisionHelper:
    """``_wald_precision`` refuses on the correlation scale."""

    @pytest.mark.parametrize(
        "V",
        [
            np.array([[0.0, 0.0], [0.0, 1.0]]),
            np.array([[np.nan, 0.0], [0.0, 1.0]]),
            np.array([[1.0, np.nan], [np.nan, 1.0]]),
            np.array([[1.0, 3e-25], [0.0, 1e-50]]),
        ],
    )
    def test_invalid_covariances(self, V):
        assert _wald_precision(V) == (None, None)

    def test_variance_at_the_float64_limit(self):
        # Correlation is exactly 1, so the check itself must not overflow;
        # the inverse (1e309) is not representable, so the fit is refused
        # rather than reporting MDV 0.
        from diff_diff.pretrends import _wald_refusal_reason

        V = np.array([[1e-309]])
        assert _wald_precision(V) == (None, None)
        assert "too small to invert" in _wald_refusal_reason(V)
        V = np.array([[1e-300, 0.0], [0.0, 1e-300]])
        precision, rank = _wald_precision(V)
        assert rank == 2
        np.testing.assert_array_equal(precision, np.linalg.inv(V))

    def test_rank_of_a_singular_covariance(self):
        rng = np.random.default_rng(0)
        A = rng.standard_normal((9, 7))
        precision, rank = _wald_precision(A @ A.T)
        assert precision is None and rank == 7
        rho = 1 - 1e-12
        precision, rank = _wald_precision(np.array([[1.0, rho], [rho, 1.0]]))
        assert precision is None and rank == 1

    def test_tolerance_is_pinned(self):
        assert _WALD_CORR_EIG_TOL == np.sqrt(np.finfo(float).eps)
        rho = 1 - 1e-7  # smallest correlation eigenvalue 1e-7, above the tolerance
        V = np.array([[1.0, rho], [rho, 1.0]])
        precision, rank = _wald_precision(V)
        assert rank == 2
        np.testing.assert_array_equal(precision, np.linalg.inv(V))
        rho = 1 - 1e-9  # 1e-9, below it
        precision, rank = _wald_precision(np.array([[1.0, rho], [rho, 1.0]]))
        assert precision is None and rank == 1

    def test_verdict_does_not_depend_on_coefficient_units(self):
        D = np.diag([1e6, 1.0, 1.0])
        V = D @ np.eye(3) @ D
        precision, rank = _wald_precision(V)
        assert precision is not None and rank == 3
        eig = np.linalg.eigvalsh(V)
        assert eig[0] <= 1e-10 * eig[-1]  # a raw-scale relative rule would refuse it

        rng = np.random.default_rng(1)
        A = rng.standard_normal((3, 2))
        S = A @ A.T
        sd = np.sqrt(np.diag(S))
        C = S / np.outer(sd, sd)
        assert _wald_precision(C)[0] is None
        assert _wald_precision(C)[1] == _wald_precision(D @ C @ D)[1] == 2
        assert _wald_precision(D @ C @ D)[0] is None


# =============================================================================
# Finite cutoffs, the Wald MDV guarantee, the automatic curve grid, zero-MDV
# reporting, curve inspections and Period units (PR #937 widening)
# =============================================================================


def _two_lead_surface(vcov=None):
    """Two pre-period coefficients (labels 0, 1), reference 2, post 3-4."""
    rows = {0: (0.0, 1.0), 1: (0.0, 1.0), 3: (1.0, 1.0), 4: (1.0, 1.0)}
    V = np.eye(4) if vcov is None else vcov
    return calendar_surface(rows, reference=2, post_periods=[3, 4], vcov=V)


def _twenty_lead_surface():
    """Twenty independent unit-variance leads, reference 2020, post 2021-2022."""
    rows = {year: (0.0, 1.0) for year in range(2000, 2020)}
    rows[2021] = (1.0, 1.0)
    rows[2022] = (1.0, 1.0)
    return calendar_surface(rows, reference=2020, post_periods=[2021, 2022], vcov=np.eye(22))


class TestPretrendsFiniteCutoffs:
    """``isf`` cutoffs stay finite below alpha 1e-16, where ``ppf(1 - alpha)``
    is inf and power was reported as 0."""

    @pytest.mark.parametrize("alpha", [0.5, 0.05, 1e-6, 1e-18, 1e-300])
    def test_two_sided_z(self, alpha):
        z = _two_sided_z(alpha)
        assert np.isfinite(z)
        np.testing.assert_allclose(z, stats.norm.isf(alpha / 2), rtol=1e-14)

    def test_two_sided_z_calibration_at_1e300(self):
        z = _two_sided_z(1e-300)
        np.testing.assert_allclose(np.log(2) + stats.norm.logsf(z), np.log(1e-300), rtol=1e-12)

    def test_wald_tiny_alpha_surfaces_agree(self):
        es = long_pre_event_study()
        pt = PreTrendsPower(pretest_form="wald", alpha=1e-18)
        res = pt.fit(es, M=2.0)
        k = res.n_pre_periods
        cv = stats.chi2.isf(1e-18, k)
        assert np.isfinite(res.critical_value)
        np.testing.assert_allclose(res.critical_value, cv, rtol=1e-14)
        V = res.vcov
        w = res.violation_weights

        def ref_power(M):
            d = M * w
            return stats.ncx2.sf(cv, k, d @ np.linalg.inv(V) @ d)

        np.testing.assert_allclose(res.power, ref_power(2.0), rtol=1e-10)
        assert res.power > 0.5
        np.testing.assert_allclose(pt.power_at(es, 2.0), ref_power(2.0), rtol=1e-10)
        np.testing.assert_allclose(res.power_at(2.0), ref_power(2.0), rtol=1e-10)
        curve = pt.power_curve(es, n_points=6)
        np.testing.assert_allclose(
            curve.powers[1:], [ref_power(m) for m in curve.M_values[1:]], rtol=1e-10
        )
        assert curve.powers[0] == 1e-18

    def test_wald_bracket_reaches_large_noncentrality(self):
        # One coefficient at alpha 1e-300: the 80%-power noncentrality is
        # about 1437, beyond the old doubling cap of 1000 (MDV was inf).
        res = PreTrendsPower(pretest_form="wald", alpha=1e-300).fit(
            long_pre_event_study(), pre_periods=[4]
        )
        assert np.isfinite(res.mdv) and res.mdv > 0
        assert res.power >= 0.80
        assert res.power_adequate

    def test_nis_tiny_alpha_closed_form(self):
        es = long_pre_event_study()
        res = PreTrendsPower(alpha=1e-18).fit(es, pre_periods=[4])
        se = float(res.pre_period_ses[0])
        w = float(res.violation_weights[0])
        z = stats.norm.isf(0.5e-18)
        m = optimize.brentq(
            lambda m: stats.norm.sf(z - m) + stats.norm.cdf(-z - m) - 0.80, 0.0, 50.0, xtol=1e-14
        )
        assert 9.6 < m < 9.7
        np.testing.assert_allclose(res.mdv, m * se / abs(w), rtol=1e-6)

    def test_large_noncentrality_power_is_one(self):
        # Noncentrality 2e10 and 2e22: power is 1 without calling SciPy's
        # noncentral chi-squared there (SciPy 1.10 aborts above about 4.3e9,
        # later releases return NaN above about 1e20).
        surface = _two_lead_surface()
        pt = PreTrendsPower(pretest_form="wald", violation_type="constant")
        res = pt.fit(surface)
        import diff_diff.pretrends as ptm

        real_sf = ptm.stats.ncx2.sf

        def spy(x, df, nc, *a, **k):
            # Fail before SciPy sees a large noncentrality (SciPy 1.10 aborts).
            assert float(nc) < 1e4, f"ncx2.sf called at noncentrality {nc}"
            return real_sf(x, df, nc, *a, **k)

        from unittest import mock

        with mock.patch.object(ptm.stats.ncx2, "sf", spy):
            for M in (1e5, 1e11):
                assert res.power_at(M) == 1.0
                assert pt.power_at(surface, M) == 1.0
            curve = pt.power_curve(surface, M_grid=[0.0, 1e5, 1e11])
            np.testing.assert_array_equal(curve.powers, [res.alpha, 1.0, 1.0])
            # Noncentrality about 1e308: the guard's standard deviation must
            # not overflow before the comparison.
            M = 7e153
            assert np.isfinite(2 * M * M)
            assert res.power_at(M) == 1.0
            assert pt.power_at(surface, M) == 1.0
            assert pt.fit(surface, M=M).power == 1.0
            np.testing.assert_array_equal(pt.power_curve(surface, M_grid=[M]).powers, [1.0])

    def test_zero_mdv_advice_only_when_benchmark_is_positive(self):
        surface = _twenty_lead_surface()
        out = PreTrendsPower(alpha=0.10, power=0.50).sensitivity_to_honest_did(surface)
        assert "met with no violation" in out["interpretation"]
        assert "conventional target power" not in out["interpretation"]
        es = long_pre_event_study()
        out = PreTrendsPower(alpha=0.10, power=0.05).sensitivity_to_honest_did(es)
        assert "conventional target power" in out["interpretation"]
        out = PreTrendsPower(
            pretest_form="wald",
            alpha=0.10,
            power=0.05,
            violation_type="custom",
            violation_weights=np.zeros(5),
        ).sensitivity_to_honest_did(es)
        assert "met with no violation" in out["interpretation"]
        assert "conventional target power" not in out["interpretation"]

    def test_all_zero_weights(self):
        surface = _two_lead_surface()
        pt = PreTrendsPower(
            pretest_form="wald", violation_type="custom", violation_weights=np.zeros(2)
        )
        res = pt.fit(surface, M=1.0)
        assert res.mdv == np.inf
        assert res.power == res.alpha
        curve = pt.power_curve(surface, n_points=4)
        np.testing.assert_allclose(curve.M_values[-1], 10 * np.max(res.pre_period_ses))
        assert np.all(curve.powers == res.alpha)


class TestPretrendsWaldMDVMeetsTarget:
    """Power at the reported Wald MDV meets the target, by construction."""

    @pytest.mark.parametrize("violation_type", ["linear", "constant", "last_period", "custom"])
    @pytest.mark.parametrize(
        "make", [near_singular_event_study, lambda: probe_event_study(40, 0), long_pre_event_study]
    )
    def test_power_at_mdv(self, make, violation_type):
        es = make()
        kw = {}
        if violation_type == "custom":
            k = 9 if es is not long_pre_event_study() else 5
            kw["violation_weights"] = np.linspace(1, 2, k)
        res = PreTrendsPower(pretest_form="wald", violation_type=violation_type, **kw).fit(es)
        assert res.power >= res.target_power
        assert res.power_adequate

    @pytest.mark.parametrize("target", [0.60, 0.050001])
    def test_identity_cases(self, target):
        surface = _two_lead_surface()
        res = PreTrendsPower(
            pretest_form="wald", violation_type="constant", alpha=0.05, power=target
        ).fit(surface)
        assert res.power >= target
        assert res.power_adequate
        cv = stats.chi2.isf(0.05, 2)
        nc_star = optimize.brentq(
            lambda nc: stats.ncx2.sf(cv, 2, nc) - target, 1e-300, 100.0, xtol=1e-300
        )
        # weights [1, 1] on I_2: nc = 2 M^2.
        np.testing.assert_allclose(res.mdv, np.sqrt(nc_star / 2), rtol=1e-7)


class TestPretrendsCurveGrid:
    """The automatic grid always ends at a positive value in the violation's units."""

    def test_wald_alpha_above_target_uses_formula(self):
        es = long_pre_event_study()
        pt = PreTrendsPower(pretest_form="wald", alpha=0.85, power=0.80)
        curve = pt.power_curve(es)
        assert curve.mdv == 0.0
        res = pt.fit(es)
        w = np.abs(res.violation_weights)
        nz = w > 0
        expected = (
            2.5
            * (stats.norm.isf(0.85 / 2) + stats.norm.isf(0.20))
            * np.min(res.pre_period_ses[nz] / w[nz])
        )
        np.testing.assert_allclose(curve.M_values[-1], expected, rtol=1e-12)
        assert np.all(np.diff(curve.powers) >= 0)
        assert curve.powers[-1] > 0.85

    def test_nis_null_rate_above_benchmark(self):
        surface = _twenty_lead_surface()
        pt = PreTrendsPower(alpha=0.10, power=0.80)
        res = pt.fit(surface)
        assert res.mdv == 0.0
        null_rate = 1 - 0.9**20
        np.testing.assert_allclose(res.power_at(0.0), null_rate, atol=1e-4)
        curve = pt.power_curve(surface, n_points=5)
        assert curve.M_values[-1] > 0
        assert curve.powers[-1] > null_rate + 0.05

    def test_nis_zero_mdv_uses_benchmark_mdv(self):
        es = long_pre_event_study()
        pt = PreTrendsPower(alpha=0.05, power=0.10)
        curve = pt.power_curve(es, n_points=5)
        assert curve.mdv == 0.0
        mdv80 = PreTrendsPower(alpha=0.05, power=0.80).fit(es).mdv
        assert curve.M_values[-1] == pytest.approx(2.5 * mdv80, rel=1e-4)

    @pytest.mark.parametrize("mdv", [np.inf, np.nan])
    def test_non_finite_mdv_endpoint(self, mdv):
        V = np.eye(2)
        ses = np.ones(2)
        w = np.array([1.0, 1.0])
        est = PreTrendsPower(pretest_form="wald", power=0.50)
        mdv80 = PreTrendsPower(pretest_form="wald")._compute_mdv(w, V)
        np.testing.assert_allclose(est._curve_endpoint(mdv, w, ses, V), 2.5 * mdv80, rtol=1e-14)
        np.testing.assert_allclose(
            est._curve_endpoint(mdv, 2 * w, ses, V), 1.25 * mdv80, rtol=1e-12
        )
        assert est._curve_endpoint(mdv, np.zeros(2), ses, V) == 10.0

    def test_refused_wald_curve_grid(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pt = PreTrendsPower(pretest_form="wald")
            curve = pt.power_curve(singular_event_study())
            res = pt.fit(singular_event_study())
        assert np.all(np.isnan(curve.powers))
        w = np.abs(res.violation_weights)
        nz = w > 0
        expected = (
            2.5
            * (stats.norm.isf(0.025) + stats.norm.isf(0.20))
            * np.min(res.pre_period_ses[nz] / w[nz])
        )
        np.testing.assert_allclose(curve.M_values[-1], expected, rtol=1e-12)
        assert curve.M_values[-1] != 10 * np.max(res.pre_period_ses)


class TestPretrendsZeroMDVReporting:
    """An MDV of 0 means the target is met with no violation; it is not power."""

    def test_wald(self):
        es = long_pre_event_study()
        pt = PreTrendsPower(pretest_form="wald", alpha=0.10, power=0.05)
        res = pt.fit(es)
        assert res.mdv == 0.0
        assert res.is_informative is False
        assert res.to_dict()["is_informative"] is False
        text = res.summary()
        assert "met with no violation" in text
        assert "rejects at rate 0.1 under" in text
        assert np.isnan(pt.sensitivity_to_honest_did(es)["mdv_in_ses"])
        assert "met with no violation" in pt.sensitivity_to_honest_did(es)["interpretation"]

    def test_nis(self):
        es = long_pre_event_study()
        res = PreTrendsPower(alpha=0.10, power=0.05).fit(es)
        assert res.mdv == 0.0
        text = res.summary()
        assert "met with no violation" in text
        assert f"about {res.power_at(0.0):.3g}" in text


class TestPretrendsCurveInspections:
    """A Wald curve inspects the covariance a fixed number of times."""

    def test_inspection_count(self, monkeypatch):
        import diff_diff.pretrends as ptm

        es = near_singular_event_study()
        pt = PreTrendsPower(pretest_form="wald")
        calls = {"n": 0}
        real = ptm._wald_inspect

        def counting(vcov):
            calls["n"] += 1
            return real(vcov)

        monkeypatch.setattr(ptm, "_wald_inspect", counting)
        curve = pt.power_curve(es, n_points=50)
        assert calls["n"] <= 3
        monkeypatch.undo()
        for m, p in zip(curve.M_values, curve.powers):
            np.testing.assert_allclose(p, pt.fit(es, M=m).power, rtol=1e-14)


class TestPretrendsPeriodUnits:
    """``Period`` labels count the frequency's base unit (months for ``2M``)."""

    def test_two_month_grid(self):
        labels = pd.period_range("2020-01", periods=6, freq="2M")
        rows = {labels[i]: (0.0, float(np.sqrt(i + 1))) for i in range(3)}
        rows[labels[4]] = (1.0, 1.0)
        rows[labels[5]] = (1.0, 1.0)
        V = np.diag([1.0, 2.0, 3.0])
        surface = calendar_surface(
            rows,
            reference=labels[3],
            post_periods=[labels[4], labels[5]],
            vcov=V,
            vcov_index=list(labels[:3]),
        )
        res = PreTrendsPower(pretest_form="wald").fit(surface)
        np.testing.assert_array_equal(res.violation_weights, [6.0, 4.0, 2.0])
        np.testing.assert_allclose(
            res.mdv, _wald_mdv_hand(np.array([6.0, 4.0, 2.0]), V), rtol=1e-10
        )
