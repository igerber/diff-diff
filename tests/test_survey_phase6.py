"""Tests for Phase 6 survey support: Subpopulation, DEFF, Replicate Weights."""

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    CallawaySantAnna,
    DEFFDiagnostics,
    DifferenceInDifferences,
    SurveyDesign,
    compute_deff_diagnostics,
)
from diff_diff.survey import compute_survey_metadata

# =============================================================================
# Shared Fixtures
# =============================================================================


@pytest.fixture
def basic_did_data():
    """Simple 2x2 DiD panel with survey design columns."""
    np.random.seed(42)
    n_units = 80
    n_periods = 4
    rows = []
    for unit in range(n_units):
        treated = unit < 40
        ft = 3 if treated else 0
        stratum = unit // 20  # 4 strata
        psu = unit // 10  # 8 PSUs
        wt = 1.0 + 0.5 * (unit % 5)

        for t in range(1, n_periods + 1):
            y = 10.0 + unit * 0.05 + t * 0.3
            if treated and t >= 3:
                y += 2.0
            y += np.random.normal(0, 0.5)
            rows.append(
                {
                    "unit": unit,
                    "time": t,
                    "first_treat": ft,
                    "outcome": y,
                    "stratum": stratum,
                    "psu": psu,
                    "weight": wt,
                    "fpc": 200.0,
                }
            )
    return pd.DataFrame(rows)


# =============================================================================
# Subpopulation Analysis
# =============================================================================


class TestSubpopulationAnalysis:
    """Tests for SurveyDesign.subpopulation()."""

    def test_basic_subpopulation(self, basic_did_data):
        """Subpopulation returns a new SurveyDesign and DataFrame."""
        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        mask = basic_did_data["unit"] < 60  # Exclude last 20 units
        new_sd, new_data = sd.subpopulation(basic_did_data, mask)

        assert new_sd.weights == "_subpop_weight"
        assert new_sd.strata == "stratum"
        assert new_sd.psu == "psu"
        assert "_subpop_weight" in new_data.columns

        # Excluded obs have zero weight
        excluded = new_data[~mask.values]
        assert (excluded["_subpop_weight"] == 0.0).all()

        # Included obs have original weights
        included = new_data[mask.values]
        np.testing.assert_array_equal(
            included["_subpop_weight"].values,
            basic_did_data.loc[mask.values, "weight"].values,
        )

    def test_subpopulation_preserves_design_structure(self, basic_did_data):
        """PSU/strata structure is preserved even when some PSUs are zeroed."""
        sd = SurveyDesign(
            weights="weight",
            strata="stratum",
            psu="psu",
            nest=True,
        )
        # Exclude all units in stratum 0
        mask = basic_did_data["stratum"] != 0
        new_sd, new_data = sd.subpopulation(basic_did_data, mask)

        # Should resolve without error — stratum 0 PSUs still exist in design
        resolved = new_sd.resolve(new_data)
        assert resolved.n_strata == 4  # All strata still present
        assert resolved.n_psu == 8  # All PSUs still present

    def test_subpopulation_with_did(self, basic_did_data):
        """Subpopulation works end-to-end with DifferenceInDifferences."""
        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        mask = basic_did_data["unit"] < 60
        new_sd, new_data = sd.subpopulation(basic_did_data, mask)

        # Add treated/post columns for the estimator
        new_data["treated"] = (new_data["first_treat"] > 0).astype(int)
        new_data["post"] = (new_data["time"] >= 3).astype(int)
        est = DifferenceInDifferences()
        result = est.fit(
            new_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            survey_design=new_sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None

    def test_subpopulation_preserves_more_psus_than_subset(self, basic_did_data):
        """Subpopulation retains all PSUs in the design; subset drops them."""
        sd = SurveyDesign(
            weights="weight",
            strata="stratum",
            psu="psu",
            nest=True,
        )
        mask = basic_did_data["unit"] < 60

        # Subpopulation: preserves full design
        new_sd, new_data = sd.subpopulation(basic_did_data, mask)
        resolved_subpop = new_sd.resolve(new_data)

        # Naive subset: loses PSUs in excluded observations
        subset = basic_did_data[mask.values].copy()
        resolved_subset = sd.resolve(subset)

        # Subpopulation preserves the full PSU count
        assert resolved_subpop.n_psu >= resolved_subset.n_psu

    def test_subpopulation_design_effect_ignores_excluded_rows(self, basic_did_data):
        """The Kish design effect is that of the rows inside the subpopulation (#1101)."""
        data = basic_did_data.copy()
        data["treated"] = (data["first_treat"] > 0).astype(int)
        data["post"] = (data["time"] >= 3).astype(int)
        mask = data["unit"] < 60
        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        new_sd, new_data = sd.subpopulation(data, mask)

        def fit(frame, design):
            return (
                DifferenceInDifferences()
                .fit(
                    frame,
                    outcome="outcome",
                    treatment="treated",
                    post="post",
                    survey_design=design,
                )
                .survey_metadata
            )

        subpop = fit(new_data, new_sd)
        filtered = fit(data[mask], sd)
        w = data.loc[mask, "weight"].to_numpy()
        np.testing.assert_allclose(
            subpop.design_effect, len(w) * np.sum(w**2) / np.sum(w) ** 2, rtol=1e-12
        )
        np.testing.assert_allclose(subpop.design_effect, filtered.design_effect, rtol=1e-12)
        np.testing.assert_allclose(subpop.effective_n, filtered.effective_n, rtol=1e-12)

    @pytest.mark.parametrize("route", ["subpopulation", "missing_outcome"])
    def test_staggered_design_effect_ignores_zero_weight_units(self, basic_did_data, route):
        """Units outside the domain, or without an outcome, do not raise the DEFF (#1101)."""
        data = basic_did_data.copy()
        mask = data["unit"] % 4 != 0
        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")

        def fit(frame, design):
            return (
                CallawaySantAnna()
                .fit(
                    frame,
                    outcome="outcome",
                    unit="unit",
                    time="time",
                    first_treat="first_treat",
                    survey_design=design,
                )
                .survey_metadata
            )

        if route == "subpopulation":
            new_sd, new_data = sd.subpopulation(data, mask)
            meta = fit(new_data, new_sd)
        else:
            unobserved = data.copy()
            unobserved.loc[~mask, "outcome"] = np.nan
            with pytest.warns(UserWarning, match="outcome"):
                meta = fit(unobserved, sd)
        filtered = fit(data[mask], sd)
        np.testing.assert_allclose(meta.design_effect, filtered.design_effect, rtol=1e-12)
        np.testing.assert_allclose(meta.effective_n, filtered.effective_n, rtol=1e-12)

    @pytest.mark.parametrize("scale", [1.0, 1e-160, 1e155])
    @pytest.mark.parametrize(
        "weights, deff",
        [([2.0, 2.0, 2.0, 0.0], 1.0), ([3.0, 3.0, 1.0, 1.0, 0.0], 4 * 20 / 8**2)],
    )
    def test_kish_design_effect_does_not_depend_on_the_weight_scale(self, weights, deff, scale):
        raw = np.array(weights) * scale
        resolved = SurveyDesign(weights="w").resolve(pd.DataFrame({"w": weights}))
        meta = compute_survey_metadata(resolved, raw)
        n_positive = np.count_nonzero(raw)
        np.testing.assert_allclose(meta.design_effect, deff, rtol=1e-12)
        np.testing.assert_allclose(meta.effective_n, n_positive / deff, rtol=1e-12)
        assert meta.sum_weights == np.sum(raw)
        assert meta.weight_range == (0.0, raw.max())

    def test_subpopulation_mask_as_column_name(self, basic_did_data):
        """Mask can be a column name string."""
        sd = SurveyDesign(weights="weight")
        data = basic_did_data.copy()
        data["include"] = data["unit"] < 60
        new_sd, new_data = sd.subpopulation(data, "include")
        assert (new_data.loc[~data["include"], "_subpop_weight"] == 0.0).all()

    def test_subpopulation_mask_as_callable(self, basic_did_data):
        """Mask can be a callable."""
        sd = SurveyDesign(weights="weight")
        new_sd, new_data = sd.subpopulation(
            basic_did_data,
            lambda df: df["unit"] < 60,
        )
        excluded = new_data[basic_did_data["unit"] >= 60]
        assert (excluded["_subpop_weight"] == 0.0).all()

    def test_subpopulation_no_weights_uses_uniform(self, basic_did_data):
        """When SurveyDesign has no weights, subpopulation uses 1.0."""
        sd = SurveyDesign(strata="stratum")
        mask = basic_did_data["unit"] < 60
        new_sd, new_data = sd.subpopulation(basic_did_data, mask)

        included = new_data[mask.values]
        assert (included["_subpop_weight"] == 1.0).all()

    def test_subpopulation_all_excluded_raises(self, basic_did_data):
        """Excluding all obs should raise ValueError."""
        sd = SurveyDesign(weights="weight")
        mask = np.zeros(len(basic_did_data), dtype=bool)
        with pytest.raises(ValueError, match="excludes all"):
            sd.subpopulation(basic_did_data, mask)

    def test_subpopulation_none_excluded_identity(self, basic_did_data):
        """Including all obs should return weights unchanged."""
        sd = SurveyDesign(weights="weight")
        mask = np.ones(len(basic_did_data), dtype=bool)
        new_sd, new_data = sd.subpopulation(basic_did_data, mask)
        np.testing.assert_array_equal(
            new_data["_subpop_weight"].values,
            basic_did_data["weight"].values,
        )

    def test_subpopulation_mask_length_mismatch_raises(self, basic_did_data):
        """Mask length must match data length."""
        sd = SurveyDesign(weights="weight")
        mask = np.ones(10, dtype=bool)
        with pytest.raises(ValueError, match="length"):
            sd.subpopulation(basic_did_data, mask)

    def test_zero_weights_allowed_in_resolve(self):
        """resolve() should accept zero weights (no longer strictly positive)."""
        data = pd.DataFrame(
            {
                "w": [1.0, 2.0, 0.0, 1.5],
                "y": [1, 2, 3, 4],
            }
        )
        sd = SurveyDesign(weights="w")
        resolved = sd.resolve(data)
        assert resolved.weights[2] == 0.0  # Zero preserved after normalization

    def test_negative_weights_rejected(self):
        """Negative weights should still be rejected."""
        data = pd.DataFrame({"w": [1.0, -1.0, 2.0], "y": [1, 2, 3]})
        sd = SurveyDesign(weights="w")
        with pytest.raises(ValueError, match="non-negative"):
            sd.resolve(data)


# =============================================================================
# DEFF Diagnostics
# =============================================================================


class TestDEFFDiagnostics:
    """Tests for per-coefficient design effect diagnostics."""

    @staticmethod
    def _fit_lr_with_survey(data, sd):
        """Fit a LinearRegression with survey design for testing DEFF."""
        from diff_diff.linalg import LinearRegression
        from diff_diff.survey import _resolve_survey_for_fit

        resolved, sw, swt, sm = _resolve_survey_for_fit(sd, data, "analytical")
        y = data["outcome"].values
        X = np.column_stack(
            [
                np.ones(len(data)),
                data["treated"].values,
                data["post"].values,
                (data["treated"] * data["post"]).values,
            ]
        )
        reg = LinearRegression(
            include_intercept=False,
            weights=sw,
            weight_type=swt,
            survey_design=resolved,
        )
        reg.fit(X, y)
        return reg

    def test_uniform_weights_deff_near_one(self, basic_did_data):
        """With uniform weights and no clustering, DEFF should be ~1."""
        data = basic_did_data.copy()
        data["treated"] = (data["first_treat"] > 0).astype(int)
        data["post"] = (data["time"] >= 3).astype(int)
        data["uniform_wt"] = 1.0

        sd = SurveyDesign(weights="uniform_wt")
        reg = self._fit_lr_with_survey(data, sd)
        deff = reg.compute_deff()
        assert isinstance(deff, DEFFDiagnostics)
        # With uniform weights, DEFF should be close to 1
        for d in deff.deff:
            if np.isfinite(d):
                assert d == pytest.approx(1.0, abs=0.15)

    def test_clustered_design_deff_gt_one(self, basic_did_data):
        """With clustered design, DEFF should be > 1 for at least some coefs."""
        data = basic_did_data.copy()
        data["treated"] = (data["first_treat"] > 0).astype(int)
        data["post"] = (data["time"] >= 3).astype(int)

        sd = SurveyDesign(
            weights="weight",
            strata="stratum",
            psu="psu",
            nest=True,
        )
        reg = self._fit_lr_with_survey(data, sd)
        deff = reg.compute_deff()
        # At least one coefficient should have DEFF > 1 (design effect)
        assert np.any(deff.deff[np.isfinite(deff.deff)] > 1.0)

    def test_deff_srs_se_matches_robust_vcov(self, basic_did_data):
        """SRS SE in DEFF diagnostics should match compute_robust_vcov."""
        from diff_diff.linalg import compute_robust_vcov

        data = basic_did_data.copy()
        data["treated"] = (data["first_treat"] > 0).astype(int)
        data["post"] = (data["time"] >= 3).astype(int)

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        reg = self._fit_lr_with_survey(data, sd)
        deff = reg.compute_deff()

        # Manually compute SRS SE
        srs_vcov = compute_robust_vcov(
            reg._X,
            reg.residuals_,
            cluster_ids=None,
            weights=reg.weights,
            weight_type=reg.weight_type,
        )
        expected_srs_se = np.sqrt(np.diag(srs_vcov))
        np.testing.assert_allclose(deff.srs_se, expected_srs_se, rtol=1e-10)

    def test_standalone_compute_deff_diagnostics(self, basic_did_data):
        """compute_deff_diagnostics() works as a standalone function."""
        data = basic_did_data.copy()
        data["treated"] = (data["first_treat"] > 0).astype(int)
        data["post"] = (data["time"] >= 3).astype(int)

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        reg = self._fit_lr_with_survey(data, sd)
        deff = compute_deff_diagnostics(
            reg._X,
            reg.residuals_,
            reg.vcov_,
            reg.weights,
            weight_type=reg.weight_type,
            coefficient_names=["intercept", "treated", "post", "treated:post"],
        )
        assert deff.coefficient_names is not None
        assert len(deff.coefficient_names) == 4
        assert len(deff.deff) == 4

    def test_deff_effective_n(self, basic_did_data):
        """effective_n should be n / DEFF."""
        data = basic_did_data.copy()
        data["treated"] = (data["first_treat"] > 0).astype(int)
        data["post"] = (data["time"] >= 3).astype(int)

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        reg = self._fit_lr_with_survey(data, sd)
        deff = reg.compute_deff()
        n = reg.n_obs_
        for i in range(len(deff.deff)):
            if np.isfinite(deff.deff[i]) and deff.deff[i] > 0:
                assert deff.effective_n[i] == pytest.approx(n / deff.deff[i], rel=1e-10)

    def test_deff_effective_n_fweight_matches_expanded(self):
        """fweight DEFF effective_n uses sum(w) and matches expanded data."""
        from diff_diff.linalg import LinearRegression
        from diff_diff.survey import _resolve_survey_for_fit

        rng = np.random.default_rng(7)
        n_rows = 20
        freq = np.array([1, 2, 3, 4] * 5, dtype=float)
        treated = np.tile([0, 1], n_rows // 2)
        post = np.repeat([0, 1], n_rows // 2)
        y = 1.0 + 0.5 * treated + 0.8 * post + 1.5 * (treated * post) + rng.normal(0, 0.5, n_rows)
        df_stored = pd.DataFrame({"y": y, "treated": treated, "post": post, "f": freq})
        df_exp = df_stored.loc[df_stored.index.repeat(freq.astype(int))].assign(f=1.0)

        X_s = np.column_stack(
            [
                np.ones(len(df_stored)),
                df_stored["treated"].values,
                df_stored["post"].values,
                (df_stored["treated"] * df_stored["post"]).values,
            ]
        )
        X_e = np.column_stack(
            [
                np.ones(len(df_exp)),
                df_exp["treated"].values,
                df_exp["post"].values,
                (df_exp["treated"] * df_exp["post"]).values,
            ]
        )
        reg_s = LinearRegression(include_intercept=False, weights=freq, weight_type="fweight")
        reg_s.fit(X_s, df_stored["y"].values)
        reg_e = LinearRegression(
            include_intercept=False, weights=np.ones(len(df_exp)), weight_type="fweight"
        )
        reg_e.fit(X_e, df_exp["y"].values)

        survey_vcov = reg_s.vcov_ * 1.5
        deff_s = compute_deff_diagnostics(
            X_s, reg_s.residuals_, survey_vcov, freq, weight_type="fweight"
        )
        deff_e = compute_deff_diagnostics(
            X_e, reg_e.residuals_, survey_vcov, np.ones(len(df_exp)), weight_type="fweight"
        )
        np.testing.assert_allclose(deff_s.srs_se, deff_e.srs_se, rtol=1e-10)
        np.testing.assert_allclose(deff_s.deff, deff_e.deff, rtol=1e-10)
        np.testing.assert_allclose(deff_s.effective_n, deff_e.effective_n, rtol=1e-10)
        np.testing.assert_allclose(deff_s.effective_n, np.sum(freq) / deff_s.deff, rtol=1e-10)

        # With zero-weight subpopulation rows, sum(w) excludes zeros
        freq_sub = freq.copy()
        freq_sub[[0, 5]] = 0.0
        reg_sub = LinearRegression(include_intercept=False, weights=freq_sub, weight_type="fweight")
        reg_sub.fit(X_s, df_stored["y"].values)
        deff_sub = compute_deff_diagnostics(
            X_s, reg_sub.residuals_, reg_sub.vcov_ * 1.2, freq_sub, weight_type="fweight"
        )
        np.testing.assert_allclose(
            deff_sub.effective_n, np.sum(freq_sub) / deff_sub.deff, rtol=1e-10
        )

        # LinearRegression.compute_deff() path with fweight survey design
        sd_fw = SurveyDesign(weights="f", weight_type="fweight")
        resolved, sw, swt, _ = _resolve_survey_for_fit(sd_fw, df_stored, "analytical")
        reg_lr = LinearRegression(
            include_intercept=False, weights=sw, weight_type=swt, survey_design=resolved
        )
        reg_lr.fit(X_s, df_stored["y"].values)
        deff_lr = reg_lr.compute_deff()
        np.testing.assert_allclose(deff_lr.effective_n, np.sum(sw) / deff_lr.deff, rtol=1e-10)

        # pweight continues to use positive-weight row count
        deff_pw = compute_deff_diagnostics(
            X_s, reg_sub.residuals_, reg_sub.vcov_ * 1.2, freq_sub, weight_type="pweight"
        )
        n_pos = int(np.count_nonzero(freq_sub > 0))
        np.testing.assert_allclose(deff_pw.effective_n, n_pos / deff_pw.deff, rtol=1e-10)

    def test_compute_deff_no_survey_raises(self, basic_did_data):
        """compute_deff() without survey should raise."""
        from diff_diff.linalg import LinearRegression

        data = basic_did_data.copy()
        data["treated"] = (data["first_treat"] > 0).astype(int)
        data["post"] = (data["time"] >= 3).astype(int)

        y = data["outcome"].values
        X = np.column_stack([np.ones(len(data)), data["treated"].values])
        reg = LinearRegression(include_intercept=False)
        reg.fit(X, y)
        with pytest.raises(ValueError, match="survey design"):
            reg.compute_deff()


# =============================================================================
# Replicate Weight Variance
# =============================================================================


@pytest.fixture
def replicate_data():
    """Data with full-sample + replicate weight columns for testing."""
    np.random.seed(123)
    n = 200
    k = 20  # number of replicates

    # Simple regression: y = 1 + 2*x + eps
    x = np.random.randn(n)
    eps = np.random.randn(n) * 0.5
    y = 1.0 + 2.0 * x + eps

    # Full-sample weights (non-uniform)
    w = 1.0 + np.random.exponential(0.5, n)

    data = pd.DataFrame({"x": x, "y": y, "weight": w})

    # Generate JK1 replicate weights (delete-1 jackknife on PSU clusters)
    # Each replicate drops one cluster and rescales remaining weights
    cluster_size = n // k
    for r in range(k):
        w_r = w.copy()
        start = r * cluster_size
        end = min((r + 1) * cluster_size, n)
        w_r[start:end] = 0.0
        # Rescale remaining: multiply by k/(k-1)
        w_r[w_r > 0] *= k / (k - 1)
        data[f"rep_{r}"] = w_r

    return data, [f"rep_{r}" for r in range(k)]


class TestReplicateWeightVariance:
    """Tests for replicate weight variance estimation."""

    def test_brr_validation(self):
        """BRR validation: method + weights required together."""
        with pytest.raises(ValueError, match="replicate_method must be provided"):
            SurveyDesign(weights="w", replicate_weights=["r1", "r2"])
        with pytest.raises(ValueError, match="replicate_weights must be provided"):
            SurveyDesign(weights="w", replicate_method="BRR")

    def test_fay_rho_validation(self):
        """Fay requires rho in (0, 1)."""
        with pytest.raises(ValueError, match="fay_rho"):
            SurveyDesign(
                weights="w",
                replicate_weights=["r1", "r2"],
                replicate_method="Fay",
                fay_rho=0.0,
            )
        with pytest.raises(ValueError, match="fay_rho"):
            SurveyDesign(
                weights="w",
                replicate_weights=["r1", "r2"],
                replicate_method="BRR",
                fay_rho=0.5,
            )

    def test_replicate_strata_mutual_exclusion(self):
        """Replicate weights cannot be combined with strata/psu/fpc."""
        with pytest.raises(ValueError, match="cannot be combined"):
            SurveyDesign(
                weights="w",
                strata="s",
                replicate_weights=["r1", "r2"],
                replicate_method="BRR",
            )

    def test_replicate_requires_weights(self):
        """Full-sample weights required alongside replicates."""
        with pytest.raises(ValueError, match="Full-sample weights"):
            SurveyDesign(
                replicate_weights=["r1", "r2"],
                replicate_method="BRR",
            )

    def test_jk1_resolve(self, replicate_data):
        """JK1 replicates resolve correctly."""
        data, rep_cols = replicate_data
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        resolved = sd.resolve(data)
        assert resolved.uses_replicate_variance
        assert resolved.n_replicates == len(rep_cols)
        assert resolved.replicate_weights.shape == (len(data), len(rep_cols))
        assert resolved.strata is None  # Short-circuited
        assert resolved.df_survey == len(rep_cols) - 1

    def test_jk1_vcov_finite(self, replicate_data):
        """JK1 replicate vcov produces finite results."""
        from diff_diff.linalg import LinearRegression

        data, rep_cols = replicate_data
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        resolved = sd.resolve(data)
        y = data["y"].values
        X = np.column_stack([np.ones(len(data)), data["x"].values])

        reg = LinearRegression(
            include_intercept=False,
            weights=resolved.weights,
            weight_type="pweight",
            survey_design=resolved,
        )
        reg.fit(X, y)

        assert np.all(np.isfinite(reg.coefficients_))
        assert np.all(np.isfinite(np.diag(reg.vcov_)))
        # SE should be positive
        se = np.sqrt(np.diag(reg.vcov_))
        assert np.all(se > 0)

    def test_brr_vcov(self, replicate_data):
        """BRR uses 1/R factor."""
        from diff_diff.survey import compute_replicate_vcov

        data, rep_cols = replicate_data
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="BRR",
        )
        resolved = sd.resolve(data)
        y = data["y"].values
        X = np.column_stack([np.ones(len(data)), data["x"].values])

        from diff_diff.linalg import solve_ols

        coef, _, _ = solve_ols(
            X,
            y,
            weights=resolved.weights,
            weight_type="pweight",
        )

        vcov, _nv = compute_replicate_vcov(X, y, coef, resolved)
        assert np.all(np.isfinite(np.diag(vcov)))

    def test_fay_inflates_over_brr(self, replicate_data):
        """Fay's BRR with rho > 0 produces larger variance than BRR."""
        from diff_diff.linalg import solve_ols
        from diff_diff.survey import compute_replicate_vcov

        data, rep_cols = replicate_data
        y = data["y"].values
        X = np.column_stack([np.ones(len(data)), data["x"].values])

        sd_brr = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="BRR",
        )
        resolved_brr = sd_brr.resolve(data)
        coef, _, _ = solve_ols(X, y, weights=resolved_brr.weights)
        vcov_brr, _nv = compute_replicate_vcov(X, y, coef, resolved_brr)

        sd_fay = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="Fay",
            fay_rho=0.5,
        )
        resolved_fay = sd_fay.resolve(data)
        vcov_fay, _nv = compute_replicate_vcov(X, y, coef, resolved_fay)

        # Fay variance = BRR variance / (1-rho)^2 > BRR variance
        assert np.all(np.diag(vcov_fay) > np.diag(vcov_brr))

    def test_replicate_metadata(self, replicate_data):
        """SurveyMetadata should include replicate info."""
        from diff_diff.survey import compute_survey_metadata

        data, rep_cols = replicate_data
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        resolved = sd.resolve(data)
        sm = compute_survey_metadata(resolved, data["weight"].values)
        assert sm.replicate_method == "JK1"
        assert sm.n_replicates == len(rep_cols)
        assert sm.df_survey == len(rep_cols) - 1

    def test_replicate_accepted_by_base_did(self, replicate_data):
        """DifferenceInDifferences now supports replicate-weight designs."""
        data, rep_cols = replicate_data
        n = len(data)
        data["treated"] = (np.arange(n) < n // 2).astype(int)
        data["post"] = (np.arange(n) % 4 >= 2).astype(int)
        data["outcome"] = data["y"] + 1.5 * data["treated"] * data["post"]

        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        result = DifferenceInDifferences().fit(
            data,
            outcome="outcome",
            treatment="treated",
            post="post",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se) and result.se > 0

    def test_replicate_if_variance(self, replicate_data):
        """IF-based replicate variance produces finite results."""
        from diff_diff.survey import compute_replicate_if_variance

        data, rep_cols = replicate_data
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        resolved = sd.resolve(data)

        # Synthetic influence function
        psi = np.random.randn(len(data)) * 0.1
        var, _nv = compute_replicate_if_variance(psi, resolved)
        assert np.isfinite(var)
        assert var >= 0

    def test_min_2_replicates(self, replicate_data):
        """Need at least 2 replicate columns."""
        data, _ = replicate_data
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=["rep_0"],
            replicate_method="BRR",
        )
        with pytest.raises(ValueError, match="At least 2"):
            sd.resolve(data)

    def test_jkn_requires_replicate_strata(self):
        """JKn must have replicate_strata."""
        with pytest.raises(ValueError, match="replicate_strata is required"):
            SurveyDesign(
                weights="w",
                replicate_weights=["r1", "r2"],
                replicate_method="JKn",
            )

    def test_jkn_replicate_strata_length_mismatch(self):
        """replicate_strata length must match replicate_weights."""
        with pytest.raises(ValueError, match="length"):
            SurveyDesign(
                weights="w",
                replicate_weights=["r1", "r2"],
                replicate_method="JKn",
                replicate_strata=[0],
            )

    def test_jkn_variance(self, replicate_data):
        """JKn with per-stratum scaling produces finite results."""
        from diff_diff.linalg import solve_ols
        from diff_diff.survey import compute_replicate_vcov

        data, rep_cols = replicate_data
        # Assign first half of replicates to stratum 0, second half to stratum 1
        n_rep = len(rep_cols)
        strata = [0] * (n_rep // 2) + [1] * (n_rep - n_rep // 2)

        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JKn",
            replicate_strata=strata,
        )
        resolved = sd.resolve(data)
        y = data["y"].values
        X = np.column_stack([np.ones(len(data)), data["x"].values])

        coef, _, _ = solve_ols(X, y, weights=resolved.weights)
        vcov, _nv = compute_replicate_vcov(X, y, coef, resolved)
        assert np.all(np.isfinite(np.diag(vcov)))
        assert np.all(np.diag(vcov) > 0)

    def test_replicate_if_scale_matches_analytical(self):
        """Replicate IF variance should match analytical sum(psi^2) for SRS."""
        from diff_diff.survey import compute_replicate_if_variance

        np.random.seed(42)
        n = 50
        psi = np.random.randn(n) * 0.1

        # Build JK1 replicates: delete-1 jackknife
        w_full = np.ones(n)
        rep_cols = []
        data = pd.DataFrame({"w": w_full})
        for r in range(n):
            w_r = np.ones(n) * n / (n - 1)
            w_r[r] = 0.0
            col = f"rep_{r}"
            data[col] = w_r
            rep_cols.append(col)

        sd = SurveyDesign(
            weights="w",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        resolved = sd.resolve(data)

        v_rep, _nv = compute_replicate_if_variance(psi, resolved)
        v_analytical = float(np.sum(psi**2))

        # JK1 gives (n-1)/n * sum(...) which should approximate sum(psi^2)
        assert v_rep == pytest.approx(v_analytical, rel=0.05), (
            f"Replicate IF variance {v_rep:.6f} does not match analytical " f"{v_analytical:.6f}"
        )

    def test_replicate_if_matches_survey_if_variance(self):
        """Replicate IF variance should approximate compute_survey_if_variance
        when JK1 replicates match the PSU structure."""
        from diff_diff.survey import (
            ResolvedSurveyDesign,
            compute_replicate_if_variance,
            compute_survey_if_variance,
        )

        np.random.seed(123)
        n = 60
        n_psu = 15
        psu = np.repeat(np.arange(n_psu), n // n_psu)
        psi = np.random.randn(n) * 0.1
        weights = np.ones(n)

        # TSL variance with PSU clustering
        resolved_tsl = ResolvedSurveyDesign(
            weights=weights,
            weight_type="pweight",
            strata=None,
            psu=psu,
            fpc=None,
            n_strata=0,
            n_psu=n_psu,
            lonely_psu="remove",
        )
        v_tsl = compute_survey_if_variance(psi, resolved_tsl)

        # JK1 replicates: delete one PSU at a time, rescale remaining
        rep_arr = np.zeros((n, n_psu))
        for r in range(n_psu):
            w_r = weights.copy()
            w_r[psu == r] = 0.0
            w_r[psu != r] *= n_psu / (n_psu - 1)
            rep_arr[:, r] = w_r
        # Normalize each column to sum=n (matching resolve() normalization)
        for c in range(n_psu):
            cs = rep_arr[:, c].sum()
            if cs > 0:
                rep_arr[:, c] *= n / cs

        resolved_rep = ResolvedSurveyDesign(
            weights=weights,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr,
            replicate_method="JK1",
            n_replicates=n_psu,
        )
        v_rep, _nv = compute_replicate_if_variance(psi, resolved_rep)

        # Should be in the same ballpark (within 50% — different estimators
        # of the same quantity)
        assert v_rep > 0 and v_tsl > 0
        ratio = v_rep / v_tsl
        assert 0.5 < ratio < 2.0, (
            f"Replicate IF var ({v_rep:.6f}) vs TSL IF var ({v_tsl:.6f}) "
            f"ratio={ratio:.2f}, expected within [0.5, 2.0]"
        )

    def test_all_zero_weights_rejected_by_solve_ols(self):
        """solve_ols should reject all-zero weight vectors."""
        from diff_diff.linalg import solve_ols

        X = np.column_stack([np.ones(10), np.random.randn(10)])
        y = np.random.randn(10)
        with pytest.raises(ValueError, match="sum to zero"):
            solve_ols(X, y, weights=np.zeros(10))

    def test_solve_logit_rejects_single_class_positive_weight(self):
        """solve_logit should reject when positive-weight obs have one class."""
        from diff_diff.linalg import solve_logit

        n = 20
        X = np.column_stack([np.ones(n), np.random.randn(n)])
        y = np.array([1] * 10 + [0] * 10, dtype=float)
        w = np.ones(n)
        # Zero out all class-0 obs — only class 1 remains
        w[10:] = 0.0
        with pytest.raises(ValueError, match="outcome class"):
            solve_logit(X, y, weights=w)

    def test_solve_logit_allows_constant_fractional_positive_weight(self):
        """solve_logit should allow a constant fractional outcome in (0, 1)
        when some weights are zero, while still rejecting all-0 positive weights."""
        from diff_diff.linalg import solve_logit

        rng = np.random.default_rng(42)
        n = 24
        X = rng.normal(size=(n, 2))
        w = np.ones(n)
        w[::6] = 0.0
        pos = w > 0

        # Constant fractional outcome strictly in (0, 1) on positive-weight rows
        y_frac = np.where(pos, 0.25, 0.5)
        beta_full, probs_full = solve_logit(X, y_frac, weights=w, outcome_model=True)
        beta_pos, probs_pos = solve_logit(X[pos], y_frac[pos], weights=w[pos], outcome_model=True)
        np.testing.assert_allclose(beta_full, beta_pos, atol=1e-10)
        np.testing.assert_allclose(probs_full[pos], probs_pos, atol=1e-10)
        np.testing.assert_allclose(probs_full[pos], 0.25, atol=1e-10)

        # Only an outcome can be a share: as treatment classes, 0.25 is still refused
        with pytest.raises(ValueError, match="outcome class"):
            solve_logit(X, y_frac, weights=w)

        # All-0 positive-weight outcomes must still be rejected
        y_zero = np.where(pos, 0.0, 1.0)
        with pytest.raises(ValueError, match="outcome class"):
            solve_logit(X, y_zero, weights=w)

    def test_solve_logit_rejects_too_few_positive_weight_obs(self):
        """solve_logit should reject when too few positive-weight obs."""
        from diff_diff.linalg import solve_logit

        n = 20
        X = np.column_stack([np.ones(n), np.random.randn(n)])
        y = np.array([1] * 10 + [0] * 10, dtype=float)
        w = np.zeros(n)
        # Only 2 positive-weight obs (one per class), but 2 params
        w[0] = 1.0  # class 1
        w[10] = 1.0  # class 0
        with pytest.raises(ValueError, match="Cannot identify"):
            solve_logit(X, y, weights=w)

    def test_solve_logit_rank_deficient_positive_weight_subset_error_mode(self):
        """solve_logit with rank_deficient_action='error' should reject when
        positive-weight subset is rank-deficient."""
        from diff_diff.linalg import solve_logit

        n = 20
        x1 = np.random.randn(n)
        x2 = np.random.randn(n)
        X = np.column_stack([x1, x2])
        y = np.array([1] * 10 + [0] * 10, dtype=float)
        w = np.zeros(n)
        for i in [0, 1, 2, 10, 11, 12]:
            w[i] = 1.0
            X[i, 1] = 5.0  # x2 constant → rank deficient in subset
        with pytest.raises(ValueError, match="rank-deficient"):
            solve_logit(X, y, weights=w, rank_deficient_action="error")

    def test_solve_logit_rank_deficient_positive_weight_subset_warn_mode(self):
        """solve_logit with rank_deficient_action='warn' should warn but not
        error on rank-deficient positive-weight subset."""
        from diff_diff.linalg import solve_logit

        n = 20
        x1 = np.random.randn(n)
        x2 = np.random.randn(n)
        X = np.column_stack([x1, x2])
        y = np.array([1] * 10 + [0] * 10, dtype=float)
        w = np.zeros(n)
        for i in [0, 1, 2, 10, 11, 12]:
            w[i] = 1.0
            X[i, 1] = 5.0
        with pytest.warns(UserWarning, match="rank-deficient"):
            beta, probs = solve_logit(X, y, weights=w, rank_deficient_action="warn")
        # Key assertion: beta must have original p+1 length (intercept + 2 covariates)
        assert len(beta) == 3, (
            f"Expected beta length 3 (p+1), got {len(beta)}. "
            f"Column dropping broke the coefficient vector shape."
        )

    def test_subpopulation_string_mask_rejected(self, basic_did_data):
        """Subpopulation mask with string values should be rejected."""
        sd = SurveyDesign(weights="weight")
        mask = ["yes"] * len(basic_did_data)
        mask[0] = "no"
        with pytest.raises(ValueError, match="string"):
            sd.subpopulation(basic_did_data, mask)

    def test_nonbinary_numeric_mask_rejected(self, basic_did_data):
        """Subpopulation mask with non-binary numeric codes should be rejected."""
        sd = SurveyDesign(weights="weight")
        # Coded domain column {1, 2} — not boolean, should fail
        mask = np.ones(len(basic_did_data), dtype=int)
        mask[:10] = 2
        with pytest.raises(ValueError, match="non-binary"):
            sd.subpopulation(basic_did_data, mask)

    def test_scale_invariance_combined_weights(self):
        """Multiplying all replicate columns by a constant should not change SE."""
        from diff_diff.survey import ResolvedSurveyDesign, compute_replicate_if_variance

        np.random.seed(42)
        n = 40
        R = 10
        psi = np.random.randn(n) * 0.1
        weights = 1.0 + np.random.exponential(0.3, n)

        # Build replicate weights (combined: include full-sample weight)
        rep_arr = np.zeros((n, R))
        cluster_size = n // R
        for r in range(R):
            w_r = weights.copy()
            start = r * cluster_size
            end = min((r + 1) * cluster_size, n)
            w_r[start:end] = 0.0
            w_r[w_r > 0] *= R / (R - 1)
            rep_arr[:, r] = w_r

        resolved1 = ResolvedSurveyDesign(
            weights=weights,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr,
            replicate_method="JK1",
            n_replicates=R,
            combined_weights=True,
        )
        v1, _ = compute_replicate_if_variance(psi, resolved1)

        # Scale all replicate columns by 3x
        resolved2 = ResolvedSurveyDesign(
            weights=weights * 3,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr * 3,
            replicate_method="JK1",
            n_replicates=R,
            combined_weights=True,
        )
        v2, _ = compute_replicate_if_variance(psi, resolved2)

        assert v1 == pytest.approx(
            v2, rel=1e-10
        ), f"Scale invariance violated: v1={v1:.8f} vs v2={v2:.8f}"

    def test_combined_weights_false(self):
        """combined_weights=False treats replicate cols as perturbation factors."""
        sd = SurveyDesign(
            weights="w",
            replicate_weights=["r1", "r2"],
            replicate_method="BRR",
            combined_weights=False,
        )
        assert sd.combined_weights is False

    def test_custom_scale(self):
        """Custom replicate_scale overrides default factor."""
        sd = SurveyDesign(
            weights="w",
            replicate_weights=["r1", "r2"],
            replicate_method="BRR",
            replicate_scale=0.5,
        )
        assert sd.replicate_scale == 0.5

    def test_scale_rscales_multiplicative(self):
        """scale and rscales are applied multiplicatively for JK1."""
        from diff_diff.linalg import solve_ols
        from diff_diff.survey import ResolvedSurveyDesign, compute_replicate_vcov

        np.random.seed(42)
        n, R = 100, 5
        x = np.random.randn(n)
        y = 1.0 + 2.0 * x + np.random.randn(n) * 0.5
        X = np.column_stack([np.ones(n), x])
        w = np.ones(n)

        cluster_size = n // R
        rep_arr = np.ones((n, R))
        for r in range(R):
            start = r * cluster_size
            end = min((r + 1) * cluster_size, n)
            rep_arr[start:end, r] = 0.0
            rep_arr[~((np.arange(n) >= start) & (np.arange(n) < end)), r] *= R / (R - 1)

        coef, _, _ = solve_ols(X, y, weights=w)

        # rscales only
        rscales = np.array([0.5, 1.0, 1.5, 1.0, 0.5])
        resolved_rscales = ResolvedSurveyDesign(
            weights=w,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr,
            replicate_method="JK1",
            n_replicates=R,
            replicate_rscales=rscales,
        )
        vcov_rscales, _ = compute_replicate_vcov(X, y, coef, resolved_rscales)

        # scale * rscales should multiply
        scale_val = 2.0
        resolved_both = ResolvedSurveyDesign(
            weights=w,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr,
            replicate_method="JK1",
            n_replicates=R,
            replicate_scale=scale_val,
            replicate_rscales=rscales,
        )
        vcov_both, _ = compute_replicate_vcov(X, y, coef, resolved_both)

        # V(scale+rscales) == scale * V(rscales)
        assert np.allclose(np.diag(vcov_both), scale_val * np.diag(vcov_rscales), rtol=1e-10)

    def test_brr_ignores_custom_scaling(self):
        """BRR ignores custom scale/rscales with a warning."""
        import warnings

        from diff_diff.linalg import solve_ols
        from diff_diff.survey import ResolvedSurveyDesign, compute_replicate_vcov

        np.random.seed(42)
        n, R = 100, 5
        x = np.random.randn(n)
        y = 1.0 + 2.0 * x + np.random.randn(n) * 0.5
        X = np.column_stack([np.ones(n), x])
        w = np.ones(n)
        rep_arr = np.random.uniform(0.8, 1.2, (n, R))

        coef, _, _ = solve_ols(X, y, weights=w)

        # Default BRR
        resolved_default = ResolvedSurveyDesign(
            weights=w,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr,
            replicate_method="BRR",
            n_replicates=R,
        )
        vcov_default, _ = compute_replicate_vcov(X, y, coef, resolved_default)

        # BRR with custom scale (should be ignored with warning)
        resolved_custom = ResolvedSurveyDesign(
            weights=w,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr,
            replicate_method="BRR",
            n_replicates=R,
            replicate_scale=99.0,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            vcov_custom, _ = compute_replicate_vcov(X, y, coef, resolved_custom)
        assert any("ignored" in str(w.message) for w in caught)
        assert np.allclose(np.diag(vcov_default), np.diag(vcov_custom), rtol=1e-10)

    def test_replicate_if_no_divide_by_zero_warning(self):
        """compute_replicate_if_variance should not warn on zero weights."""
        from diff_diff.survey import ResolvedSurveyDesign, compute_replicate_if_variance

        n = 20
        psi = np.random.randn(n)
        weights = np.ones(n)
        weights[:5] = 0.0  # Some zero full-sample weights (subpopulation)

        rep_arr = np.ones((n, 5))
        rep_arr[:5, :] = 0.0  # Match zero pattern
        for r in range(5):
            cs = rep_arr[:, r].sum()
            if cs > 0:
                rep_arr[:, r] *= n / cs

        resolved = ResolvedSurveyDesign(
            weights=weights,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr,
            replicate_method="JK1",
            n_replicates=5,
        )
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            # Should NOT raise RuntimeWarning for divide by zero
            v, _nv = compute_replicate_if_variance(psi, resolved)
            assert np.isfinite(v)


class TestReplicateEdgeCases:
    """Regression tests for analysis-weight df and rscales centering."""

    def test_df_survey_combined_weights_false(self):
        """df_survey uses analysis-weight rank when combined_weights=False."""
        from diff_diff.survey import ResolvedSurveyDesign

        np.random.seed(42)
        n = 50
        R = 5
        weights = 1.0 + np.random.exponential(0.5, n)
        # Perturbation factors (not full weights)
        rep_factors = np.random.uniform(0.8, 1.2, (n, R))

        resolved = ResolvedSurveyDesign(
            weights=weights,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_factors,
            replicate_method="BRR",
            n_replicates=R,
            combined_weights=False,
        )
        # df should match pivoted QR rank of analysis weights
        analysis_weights = rep_factors * weights[:, np.newaxis]
        from scipy.linalg import qr as scipy_qr

        _, R_mat, _ = scipy_qr(analysis_weights, pivoting=True, mode="economic")
        diag_abs = np.abs(np.diag(R_mat))
        expected_rank = int(np.sum(diag_abs > 1e-5 * diag_abs.max()))
        expected_df = expected_rank - 1 if expected_rank > 1 else None
        assert resolved.df_survey == expected_df

        # Verify it differs from raw perturbation-factor rank when weights
        # cause a rank reduction (e.g., zero full-sample weights)
        weights_with_zeros = weights.copy()
        weights_with_zeros[:10] = 0.0  # subpopulation-zeroed
        resolved2 = ResolvedSurveyDesign(
            weights=weights_with_zeros,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_factors,
            replicate_method="BRR",
            n_replicates=R,
            combined_weights=False,
        )
        analysis_z = rep_factors * weights_with_zeros[:, np.newaxis]
        _, R_z, _ = scipy_qr(analysis_z, pivoting=True, mode="economic")
        diag_z = np.abs(np.diag(R_z))
        z_rank = int(np.sum(diag_z > 1e-5 * diag_z.max())) if diag_z.max() > 0 else 0
        z_df = z_rank - 1 if z_rank > 1 else None
        assert resolved2.df_survey == z_df

    def test_rscales_zero_centering_vcov(self):
        """mse=False with zero rscales: center only on rscales > 0 replicates."""
        from diff_diff.linalg import solve_ols
        from diff_diff.survey import ResolvedSurveyDesign, compute_replicate_vcov

        np.random.seed(42)
        n = 100
        R = 6
        x = np.random.randn(n)
        y = 1.0 + 2.0 * x + np.random.randn(n) * 0.5
        X = np.column_stack([np.ones(n), x])
        w = np.ones(n)

        # Build JK1-style replicates
        cluster_size = n // R
        rep_arr = np.ones((n, R))
        for r in range(R):
            start = r * cluster_size
            end = min((r + 1) * cluster_size, n)
            rep_arr[start:end, :] = 0.0
            # Correct column r only
            rep_arr[:, r] = np.where(
                (np.arange(n) >= start) & (np.arange(n) < end), 0.0, R / (R - 1)
            )

        # rscales with one zero entry
        rscales = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0])

        coef, _, _ = solve_ols(X, y, weights=w)

        resolved = ResolvedSurveyDesign(
            weights=w,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr,
            replicate_method="JK1",
            n_replicates=R,
            replicate_rscales=rscales,
            mse=False,
        )
        vcov, _nv = compute_replicate_vcov(X, y, coef, resolved)

        # Manual computation: center only on replicates with rscales > 0
        coef_reps = []
        for r in range(R):
            c_r, _, _ = solve_ols(X, y, weights=rep_arr[:, r])
            coef_reps.append(c_r)
        coef_reps = np.array(coef_reps)
        pos_mask = rscales > 0
        center = np.mean(coef_reps[pos_mask], axis=0)
        diffs = coef_reps - center[np.newaxis, :]
        V_manual = np.zeros((2, 2))
        for r in range(R):
            V_manual += rscales[r] * np.outer(diffs[r], diffs[r])

        assert np.allclose(np.diag(vcov), np.diag(V_manual), rtol=1e-10)

    def test_rscales_zero_centering_if(self):
        """mse=False with zero rscales: IF path centers only on rscales > 0."""
        from diff_diff.survey import ResolvedSurveyDesign, compute_replicate_if_variance

        np.random.seed(42)
        n = 50
        R = 5
        psi = np.random.randn(n) * 0.1
        w = np.ones(n)

        # Build simple replicates
        rep_arr = np.ones((n, R))
        for r in range(R):
            start = r * (n // R)
            end = min((r + 1) * (n // R), n)
            rep_arr[start:end, r] = 0.0
            rep_arr[:, r] = np.where(
                (np.arange(n) >= start) & (np.arange(n) < end), 0.0, R / (R - 1)
            )

        rscales = np.array([1.0, 0.0, 1.0, 1.0, 1.0])

        resolved = ResolvedSurveyDesign(
            weights=w,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr,
            replicate_method="JK1",
            n_replicates=R,
            replicate_rscales=rscales,
            mse=False,
        )
        var, _nv = compute_replicate_if_variance(psi, resolved)

        # Manual: theta_r = sum((w_r/w) * psi), center on rscales > 0 only
        theta_reps = np.array(
            [
                float(np.sum(np.divide(rep_arr[:, r], w, out=np.zeros(n), where=w > 0) * psi))
                for r in range(R)
            ]
        )
        pos_mask = rscales > 0
        center = float(np.mean(theta_reps[pos_mask]))
        diffs = theta_reps - center
        var_manual = float(np.sum(rscales * diffs**2))

        assert var == pytest.approx(var_manual, rel=1e-10)

    def test_rank_one_replicate_nan_inference(self):
        """Rank-1 replicate design yields df_survey=None and NaN inference."""
        from diff_diff.survey import ResolvedSurveyDesign
        from diff_diff.utils import safe_inference

        np.random.seed(42)
        n = 50
        R = 3
        weights = np.ones(n)
        # All replicate columns identical → rank 1
        col = 1.0 + np.random.randn(n) * 0.1
        rep_arr = np.column_stack([col, col, col])

        resolved = ResolvedSurveyDesign(
            weights=weights,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_arr,
            replicate_method="JK1",
            n_replicates=R,
        )
        # Rank-1 → df_survey should be None
        assert resolved.df_survey is None

        # Passing df=0 (the guard value) should produce NaN p-value and CI
        _, p_val, ci = safe_inference(1.0, 0.5, df=0)
        assert np.isnan(p_val)
        assert np.isnan(ci[0]) and np.isnan(ci[1])


# =============================================================================
# Estimator-Level Replicate Weight Tests
# =============================================================================


class TestEstimatorReplicateWeights:
    """End-to-end tests for replicate weights with each estimator."""

    @staticmethod
    def _make_staggered_replicate_data():
        """Create staggered panel with replicate weight columns."""
        np.random.seed(42)
        n_units, n_periods = 60, 6
        n_rep = 15
        rows = []
        for unit in range(n_units):
            if unit < 20:
                ft = 3
            elif unit < 40:
                ft = 5
            else:
                ft = 0
            wt = 1.0 + 0.3 * (unit % 5)
            for t in range(1, n_periods + 1):
                y = 10.0 + unit * 0.05 + t * 0.2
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
                    }
                )
        data = pd.DataFrame(rows)
        # Generate JK1 replicates (delete-cluster jackknife)
        cluster_size = n_units // n_rep
        rep_cols = []
        for r in range(n_rep):
            start = r * cluster_size
            end = min((r + 1) * cluster_size, n_units)
            w_r = data["weight"].values.copy()
            mask = (data["unit"] >= start) & (data["unit"] < end)
            w_r[mask] = 0.0
            w_r[~mask] *= n_rep / (n_rep - 1)
            col = f"rep_{r}"
            data[col] = w_r
            rep_cols.append(col)
        return data, rep_cols

    def test_callaway_santanna_replicate(self):
        """CallawaySantAnna with replicate weights produces finite results."""
        from diff_diff import CallawaySantAnna

        data, rep_cols = self._make_staggered_replicate_data()
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        result = CallawaySantAnna(estimation_method="reg", n_bootstrap=0).fit(
            data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None

    def test_efficient_did_replicate(self):
        """EfficientDiD with replicate weights produces finite results."""
        from diff_diff import EfficientDiD

        data, rep_cols = self._make_staggered_replicate_data()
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
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None

    def test_subpopulation_preserves_replicate_metadata(self):
        """subpopulation() should preserve replicate design fields."""
        data, rep_cols = self._make_staggered_replicate_data()
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        mask = data["unit"] < 40
        new_sd, new_data = sd.subpopulation(data, mask)

        assert new_sd.replicate_method == "JK1"
        assert new_sd.replicate_weights == rep_cols
        # Excluded obs have zero replicate weights
        excluded = new_data[~mask.values]
        for col in rep_cols:
            assert (excluded[col] == 0.0).all()

    def test_continuous_did_replicate_bootstrap_rejected(self):
        """ContinuousDiD should reject replicate weights + n_bootstrap > 0."""
        from diff_diff import ContinuousDiD

        data, rep_cols = self._make_staggered_replicate_data()
        data["dose"] = np.where(data["first_treat"] > 0, 1.0 + 0.5 * data["unit"] % 3, 0.0)
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        with pytest.raises(NotImplementedError, match="not supported"):
            ContinuousDiD(n_bootstrap=30, seed=42).fit(
                data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                "dose",
                survey_design=sd,
            )

    @pytest.mark.parametrize("est_method", ["reg", "ipw", "dr"])
    def test_triple_diff_replicate_all_methods(self, est_method):
        """TripleDifference with replicate weights works for reg/ipw/dr."""
        from diff_diff import TripleDifference

        np.random.seed(42)
        n = 200
        n_rep = 10
        d1 = np.repeat([0, 1], n // 2)
        d2 = np.tile([0, 1], n // 2)
        post = np.random.choice([0, 1], n)
        y = 1.0 + 0.5 * d1 + 0.3 * d2 + 2.0 * d1 * d2 * post + np.random.randn(n) * 0.5
        w = 1.0 + np.random.exponential(0.3, n)

        data = pd.DataFrame(
            {
                "y": y,
                "d1": d1,
                "d2": d2,
                "post": post,
                "weight": w,
            }
        )
        # Build JK1 replicates
        cluster_size = n // n_rep
        rep_cols = []
        for r in range(n_rep):
            w_r = w.copy()
            start = r * cluster_size
            end = min((r + 1) * cluster_size, n)
            w_r[start:end] = 0.0
            w_r[w_r > 0] *= n_rep / (n_rep - 1)
            col = f"rep_{r}"
            data[col] = w_r
            rep_cols.append(col)

        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        result = TripleDifference(estimation_method=est_method).fit(
            data,
            outcome="y",
            group="d1",
            partition="d2",
            post="post",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None

    def test_sun_abraham_replicate_accepted(self):
        """SunAbraham now supports replicate-weight survey designs."""
        from diff_diff import SunAbraham

        data, rep_cols = self._make_staggered_replicate_data()
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        result = SunAbraham(n_bootstrap=0).fit(
            data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)


class TestSubpopulationMaskValidation:
    """Tests for subpopulation mask edge cases."""

    def test_nan_mask_rejected(self, basic_did_data):
        """Subpopulation mask with NaN should be rejected."""
        sd = SurveyDesign(weights="weight")
        nan_mask = np.ones(len(basic_did_data))
        nan_mask[0] = np.nan
        with pytest.raises(ValueError, match="NA|NaN|missing"):
            sd.subpopulation(basic_did_data, nan_mask)

    def test_none_mask_rejected(self, basic_did_data):
        """Subpopulation mask with None should be rejected."""
        sd = SurveyDesign(weights="weight")
        mask = [True] * len(basic_did_data)
        mask[0] = None
        with pytest.raises(ValueError, match="None|NA|missing"):
            sd.subpopulation(basic_did_data, mask)

    def test_pd_na_mask_rejected(self, basic_did_data):
        """Subpopulation mask with pd.NA should be rejected."""
        sd = SurveyDesign(weights="weight")
        mask = pd.array([True] * len(basic_did_data), dtype=pd.BooleanDtype())
        mask[0] = pd.NA
        with pytest.raises(ValueError, match="NA|missing"):
            sd.subpopulation(basic_did_data, mask)

    def test_efficient_did_replicate_bootstrap_rejected(self):
        """EfficientDiD should reject replicate weights + n_bootstrap > 0."""
        from diff_diff import EfficientDiD

        data, rep_cols = TestEstimatorReplicateWeights._make_staggered_replicate_data()
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        with pytest.raises(NotImplementedError, match="not supported"):
            EfficientDiD(n_bootstrap=30, seed=42).fit(
                data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                survey_design=sd,
            )

    def test_callaway_santanna_replicate_bootstrap_rejected(self):
        """CallawaySantAnna should reject replicate weights + n_bootstrap > 0."""
        from diff_diff import CallawaySantAnna

        data, rep_cols = TestEstimatorReplicateWeights._make_staggered_replicate_data()
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        with pytest.raises(NotImplementedError, match="not supported"):
            CallawaySantAnna(estimation_method="reg", n_bootstrap=30, seed=42).fit(
                data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                survey_design=sd,
            )

    def test_twfe_replicate_accepted(self):
        """TwoWayFixedEffects now supports replicate-weight designs."""
        from diff_diff.twfe import TwoWayFixedEffects

        # Create a simple 2-period panel that works with within-transformation
        np.random.seed(77)
        rows = []
        for i in range(40):
            treated = 1 if i < 20 else 0
            wt = 1.0 + 0.2 * (i % 5)
            for t in [0, 1]:
                y = 5.0 + i * 0.05 + t * 1.0
                if treated and t == 1:
                    y += 2.0
                y += np.random.normal(0, 0.3)
                rows.append(
                    {
                        "unit": i,
                        "time": t,
                        "treated": treated,
                        "post": t,
                        "outcome": y,
                        "weight": wt,
                    }
                )
        data = pd.DataFrame(rows)
        # Use BRR to avoid zero-weight units breaking within-transform
        rng = np.random.RandomState(42)
        units = sorted(data["unit"].unique())
        rep_cols = []
        for r in range(16):
            signs = rng.choice([-1, 1], size=len(units))
            sm = dict(zip(units, signs))
            p = data["unit"].map(sm).values.astype(float)
            data[f"brr_{r}"] = np.maximum(data["weight"].values * (1.0 + 0.5 * p), 0.0)
            rep_cols.append(f"brr_{r}")
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="BRR",
        )
        result = TwoWayFixedEffects().fit(
            data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se) and result.se > 0

    def test_stacked_did_replicate_accepted(self):
        """StackedDiD now supports replicate-weight designs."""
        from diff_diff import StackedDiD

        data, rep_cols = TestEstimatorReplicateWeights._make_staggered_replicate_data()
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        result = StackedDiD().fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)

    def test_invalid_replicate_scale_rejected(self):
        """Negative or zero replicate_scale should be rejected."""
        with pytest.raises(ValueError, match="positive finite"):
            SurveyDesign(
                weights="w",
                replicate_weights=["r1", "r2"],
                replicate_method="JK1",
                replicate_scale=-1.0,
            )
        with pytest.raises(ValueError, match="positive finite"):
            SurveyDesign(
                weights="w",
                replicate_weights=["r1", "r2"],
                replicate_method="JK1",
                replicate_scale=0.0,
            )

    def test_invalid_replicate_rscales_rejected(self):
        """Negative replicate_rscales should be rejected."""
        with pytest.raises(ValueError, match="non-negative"):
            SurveyDesign(
                weights="w",
                replicate_weights=["r1", "r2"],
                replicate_method="JK1",
                replicate_rscales=[-1.0, 1.0],
            )

    def _replicate_sd_and_data(self):
        data, rep_cols = TestEstimatorReplicateWeights._make_staggered_replicate_data()
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        return data, sd

    def test_twfe_event_study_replicate_accepted(self):
        """The TWFE event-study mode supports replicate-weight designs."""
        from event_study_average import post_period_average

        from diff_diff import TwoWayFixedEffects

        data, sd = self._replicate_sd_and_data()
        data["treated"] = (data["first_treat"] > 0).astype(int)
        data["post"] = (data["time"] >= 3).astype(int)
        # time="post" has labels {0, 1}: the former midpoint default resolved to [1].
        result = TwoWayFixedEffects().fit(
            data,
            outcome="outcome",
            treatment="treated",
            time="post",
            event_study=True,
            spec="pooled",
            post_periods=[1],
            survey_design=sd,
        )
        att_bar, _ = post_period_average(result)
        assert np.isfinite(att_bar)

    def test_imputation_did_replicate_accepted(self):
        """ImputationDiD now supports replicate-weight designs."""
        from diff_diff.imputation import ImputationDiD

        data, sd = self._replicate_sd_and_data()
        result = ImputationDiD(n_bootstrap=0).fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)

    def test_two_stage_did_replicate_accepted(self):
        """TwoStageDiD now supports replicate-weight designs."""
        from diff_diff.two_stage import TwoStageDiD

        data, sd = self._replicate_sd_and_data()
        result = TwoStageDiD(n_bootstrap=0).fit(
            data,
            outcome="outcome",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)

    def test_bacon_replicate_rejected(self):
        """BaconDecomposition rejects replicate-weight designs."""
        from diff_diff.bacon import BaconDecomposition

        data, sd = self._replicate_sd_and_data()
        with pytest.raises(NotImplementedError):
            BaconDecomposition().fit(
                data,
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
                survey_design=sd,
            )

    def test_synthetic_did_replicate_rejected(self):
        """SyntheticDiD rejects replicate-weight designs."""
        from diff_diff.synthetic_did import SyntheticDiD

        data, sd = self._replicate_sd_and_data()
        data["treated"] = (data["first_treat"] > 0).astype(int)
        with pytest.raises(NotImplementedError):
            SyntheticDiD().fit(
                data,
                outcome="outcome",
                unit="unit",
                time="time",
                treatment="treated",
                survey_design=sd,
            )

    @pytest.mark.slow
    def test_trop_replicate_rejected(self):
        """TROP rejects replicate-weight designs."""
        from diff_diff.trop import TROP

        data, sd = self._replicate_sd_and_data()
        data["treated"] = (data["first_treat"] > 0).astype(int)
        with pytest.raises(NotImplementedError):
            TROP().fit(
                data,
                outcome="outcome",
                unit="unit",
                time="time",
                treatment="treated",
                survey_design=sd,
            )


class TestCSReplicateMethodCoverage:
    """Test that CS replicate weights work for all supported estimation methods."""

    @staticmethod
    def _make_cs_replicate_data():
        data, rep_cols = TestEstimatorReplicateWeights._make_staggered_replicate_data()
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        return data, sd

    @pytest.mark.parametrize("method", ["ipw", "dr"])
    def test_cs_replicate_ipw_dr_no_covariates(self, method):
        """CS replicate weights work for ipw/dr without covariates."""
        from diff_diff import CallawaySantAnna

        data, sd = self._make_cs_replicate_data()
        result = CallawaySantAnna(
            estimation_method=method,
            n_bootstrap=0,
        ).fit(
            data,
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
# Effective-sample and d.f. consistency tests
# =============================================================================


class TestEffectiveSampleAndDfConsistency:
    """Tests for P1 effective-sample gates and P2 d.f. metadata consistency."""

    def test_continuous_did_positive_weight_gate(self):
        """ContinuousDiD skips cells where positive-weight count < n_basis."""
        import warnings

        from diff_diff import ContinuousDiD

        np.random.seed(42)
        n_units, n_periods = 60, 6
        n_rep = 10
        rows = []
        for unit in range(n_units):
            if unit < 20:
                ft = 3
            elif unit < 40:
                ft = 5
            else:
                ft = 0
            dose = float(unit % 3 + 1) if ft > 0 else 0.0
            wt = 1.0 + 0.3 * (unit % 5)
            for t in range(1, n_periods + 1):
                y = 10.0 + unit * 0.05 + t * 0.2
                if ft > 0 and t >= ft:
                    y += 2.0 * dose
                y += np.random.normal(0, 0.5)
                rows.append(
                    {
                        "unit": unit,
                        "time": t,
                        "first_treat": ft,
                        "outcome": y,
                        "weight": wt,
                        "dose": dose,
                    }
                )
        data = pd.DataFrame(rows)

        # Build replicate columns
        cluster_size = n_units // n_rep
        rep_cols = []
        for r in range(n_rep):
            w_r = data["weight"].values.copy()
            start = r * cluster_size
            end = min((r + 1) * cluster_size, n_units)
            mask = (data["unit"] >= start) & (data["unit"] < end)
            w_r[mask] = 0.0
            w_r[~mask] *= n_rep / (n_rep - 1)
            col = f"rep_{r}"
            data[col] = w_r
            rep_cols.append(col)

        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )

        # Zero weights for most of cohort ft=5 (units 20-39) while keeping
        # cohort ft=3 (units 0-19) and controls intact. This leaves too few
        # positive-weight treated units in ft=5 cells, triggering the warning,
        # but ft=3 cells remain valid so the estimator still produces a result.
        subpop_mask = (data["first_treat"] != 5) | (data["unit"] < 22)
        new_sd, new_data = sd.subpopulation(data, subpop_mask)

        # Should emit warning about not enough positive-weight treated units
        # for the cohort-5 cells, but still produce a result from cohort-3
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = ContinuousDiD(n_bootstrap=0, num_knots=2).fit(
                new_data,
                "outcome",
                "unit",
                "time",
                "first_treat",
                "dose",
                survey_design=new_sd,
            )
        weight_warnings = [w for w in caught if "positive-weight" in str(w.message)]
        assert len(weight_warnings) > 0, "Expected warning about insufficient positive-weight units"
        # Result should still be finite (from the valid cohort-3 cells)
        assert result is not None
        assert np.isfinite(result.att)

    def test_triple_diff_positive_weight_gate(self):
        """TripleDifference falls back to weighted mean when n_eff < n_cols."""
        from diff_diff.triple_diff import TripleDifference

        np.random.seed(42)
        n = 200
        d1 = np.repeat([0, 1], n // 2)
        d2 = np.tile([0, 1], n // 2)
        post = np.tile([0, 0, 1, 1], n // 4)
        x1 = np.random.randn(n)
        x2 = np.random.randn(n)
        x3 = np.random.randn(n)
        y = 1.0 + 0.5 * d1 + 0.3 * d2 + 2.0 * d1 * d2 * post + np.random.randn(n) * 0.5
        w = 1.0 + np.random.exponential(0.3, n)

        # Create a cell (d1=1, d2=1, post=1) where most obs have zero weight
        # but each cell still has SOME positive weight for cell means.
        # With 3 covariates + intercept = 4 columns, n_eff=2 < 4 triggers fallback
        cell_target = (d1 == 1) & (d2 == 1) & (post == 1)
        cell_indices = np.where(cell_target)[0]
        # Zero all but 2 obs in this cell
        for idx in cell_indices[2:]:
            w[idx] = 0.0

        data = pd.DataFrame(
            {
                "y": y,
                "d1": d1,
                "d2": d2,
                "post": post,
                "weight": w,
                "x1": x1,
                "x2": x2,
                "x3": x3,
            }
        )

        sd = SurveyDesign(weights="weight")

        # Should not crash — falls back to weighted mean for the thin cell
        result = TripleDifference(estimation_method="reg").fit(
            data,
            outcome="y",
            group="d1",
            partition="d2",
            post="post",
            covariates=["x1", "x2", "x3"],
            survey_design=sd,
        )
        assert result is not None
        assert np.isfinite(result.att)

    def test_cs_replicate_df_metadata_consistency(self):
        """CS survey_metadata.df_survey matches the d.f. used for inference."""
        from diff_diff import CallawaySantAnna

        data, rep_cols = TestEstimatorReplicateWeights._make_staggered_replicate_data()
        n_rep = len(rep_cols)
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        result = CallawaySantAnna(estimation_method="reg", n_bootstrap=0).fit(
            data,
            "outcome",
            "unit",
            "time",
            "first_treat",
            survey_design=sd,
        )
        sm = result.survey_metadata
        assert sm is not None
        assert sm.df_survey is not None
        assert sm.df_survey == n_rep - 1

        # summary() should include the df line
        summary_str = result.summary()
        assert "Survey d.f." in summary_str

    def test_triple_diff_replicate_df_metadata_consistency(self):
        """TripleDifference survey_metadata.df_survey matches inference d.f."""
        from diff_diff import TripleDifference

        np.random.seed(42)
        n = 200
        n_rep = 10
        d1 = np.repeat([0, 1], n // 2)
        d2 = np.tile([0, 1], n // 2)
        post = np.random.choice([0, 1], n)
        y = 1.0 + 0.5 * d1 + 0.3 * d2 + 2.0 * d1 * d2 * post + np.random.randn(n) * 0.5
        w = 1.0 + np.random.exponential(0.3, n)

        data = pd.DataFrame(
            {
                "y": y,
                "d1": d1,
                "d2": d2,
                "post": post,
                "weight": w,
            }
        )
        cluster_size = n // n_rep
        rep_cols = []
        for r in range(n_rep):
            w_r = w.copy()
            start = r * cluster_size
            end = min((r + 1) * cluster_size, n)
            w_r[start:end] = 0.0
            w_r[w_r > 0] *= n_rep / (n_rep - 1)
            col = f"rep_{r}"
            data[col] = w_r
            rep_cols.append(col)

        sd = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
        )
        result = TripleDifference(estimation_method="reg").fit(
            data,
            outcome="y",
            group="d1",
            partition="d2",
            post="post",
            survey_design=sd,
        )
        sm = result.survey_metadata
        assert sm is not None
        assert sm.df_survey is not None
        assert sm.df_survey == n_rep - 1

        d = result.to_dict()
        assert d["df_survey"] == sm.df_survey


# =============================================================================
# JKn centering: implicit (n_h - 1) / n_h scales exclude single-column strata
# =============================================================================


def _rep_resolved_jkn(rep, method="JKn", *, rep_strata=None, rscales=None, mse=False):
    """Directly built unit-level replicate design (full-sample weights 1)."""
    from diff_diff.survey import ResolvedSurveyDesign

    n, R = rep.shape
    return ResolvedSurveyDesign(
        weights=np.ones(n),
        weight_type="pweight",
        strata=None,
        psu=None,
        fpc=None,
        n_strata=0,
        n_psu=0,
        lonely_psu="remove",
        replicate_weights=rep,
        replicate_method=method,
        fay_rho=0.0,
        n_replicates=R,
        replicate_strata=None if rep_strata is None else np.asarray(rep_strata),
        combined_weights=True,
        replicate_rscales=None if rscales is None else np.asarray(rscales, dtype=float),
        mse=mse,
    )


def _identity_rep(theta, dropped=()):
    """psi and replicate weights whose IF-route replicate estimates are ``theta``.

    Column r weights only unit r with total weight matching ``sum(weights) == R``
    so ``theta_r = theta[r]`` without rescaling; a dropped column is all zero,
    which the IF route turns into a NaN replicate estimate.
    """
    theta = np.asarray(theta, dtype=float)
    R = len(theta)
    rep = np.eye(R) * float(R)
    for r in dropped:
        rep[:, r] = 0.0
    return theta / float(R), rep


def _pre_fix_if_variance(psi, resolved):
    """Pre-fix IF replicate variance: centre on explicit rscales > 0 only."""
    rep = resolved.replicate_weights
    R = rep.shape[1]
    theta = np.array(
        [np.sum(rep[:, r] * psi) if np.any(rep[:, r] > 0) else np.nan for r in range(R)]
    )
    valid = np.isfinite(theta)
    tv = theta[valid]
    if resolved.mse:
        center = float(np.sum(psi))
    elif resolved.replicate_rscales is not None and np.any(resolved.replicate_rscales[valid] > 0):
        center = float(np.mean(tv[resolved.replicate_rscales[valid] > 0]))
    else:
        center = float(np.mean(tv))
    d = tv - center
    m = resolved.replicate_method
    if m in ("BRR", "Fay", "SDR"):
        factor = {"BRR": 1.0 / R, "Fay": 1.0 / (R * (1.0 - resolved.fay_rho) ** 2), "SDR": 4.0 / R}[
            m
        ]
        return factor * float(np.sum(d**2))
    if resolved.replicate_rscales is not None:
        return float(np.sum(resolved.replicate_rscales[valid] * d**2))
    if m == "JK1":
        return (R - 1.0) / R * float(np.sum(d**2))
    strata = resolved.replicate_strata
    out = 0.0
    for h in np.unique(strata):
        n_h = int(np.sum(strata == h))
        out += (n_h - 1.0) / n_h * float(np.sum(d[strata[valid] == h] ** 2))
    return out


def _jkn_probe_panel():
    """90-unit two-period panel with a JKn design whose third stratum has one column."""
    rng = np.random.default_rng(3)
    n_t, n_c = 60, 30
    n = n_t + n_c
    unit = np.arange(n)
    treated = unit < n_t
    block = unit % 3
    w = np.where(unit % 4 == 0, 3.0, 1.0)
    y1 = rng.normal(0, 1, n)
    dy = rng.normal(0, 1, n) + 2.0 * treated + 1.5 * (block == 2) * treated
    ratios = np.array([[0, 2, 1], [2, 0, 1], [1, 1, 0]], dtype=float)
    rep = np.stack([w * ratios[r][block] for r in range(3)], axis=1)
    frames = []
    for t, y in ((1, y1), (2, y1 + dy)):
        frames.append(
            pd.DataFrame(
                {
                    "unit": unit,
                    "time": t,
                    "y": y,
                    "first_treat": np.where(treated, 2, 0),
                    "dose": treated.astype(float),
                    "w": w,
                    "r0": rep[:, 0],
                    "r1": rep[:, 1],
                    "r2": rep[:, 2],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class TestJKnZeroScaleCentering:
    """Default JKn scales (n_h - 1) / n_h decide the mse=False centre, as explicit ones do."""

    def test_if_variance_implicit_equals_explicit(self):
        from diff_diff.survey import compute_replicate_if_variance

        psi, rep = _identity_rep([-1.0, 1.0, 3.0])
        implicit = _rep_resolved_jkn(rep, rep_strata=[0, 0, 1])
        explicit = _rep_resolved_jkn(rep, rep_strata=[0, 0, 1], rscales=[0.5, 0.5, 0.0])
        v_imp, n_imp = compute_replicate_if_variance(psi, implicit)
        v_exp, n_exp = compute_replicate_if_variance(psi, explicit)
        # Centre over columns 0-1 only: 0.5 * ((-1 - 0)^2 + (1 - 0)^2) = 1.
        assert v_imp == pytest.approx(1.0, rel=1e-14)
        assert v_exp == pytest.approx(1.0, rel=1e-14)
        assert n_imp == n_exp == 3
        # The pre-fix centre (mean of all three, 1) gave 2.
        assert _pre_fix_if_variance(psi, implicit) == pytest.approx(2.0)

    def test_vcov_and_refit_implicit_equal_explicit(self):
        from diff_diff.survey import compute_replicate_refit_variance, compute_replicate_vcov

        rng = np.random.default_rng(11)
        n, R = 40, 5
        X = np.column_stack([np.ones(n), rng.normal(size=n)])
        y = X @ np.array([1.0, 2.0]) + rng.normal(size=n)
        Y2 = rng.normal(size=(n, 2))
        rep = rng.uniform(0.5, 1.5, size=(n, R))
        strata = [0, 0, 1, 1, 2]
        implicit = _rep_resolved_jkn(rep, rep_strata=strata)
        explicit = _rep_resolved_jkn(rep, rep_strata=strata, rscales=[0.5, 0.5, 0.5, 0.5, 0.0])
        coef = np.linalg.lstsq(X, y, rcond=None)[0]

        v_imp, _ = compute_replicate_vcov(X, y, coef, implicit)
        v_exp, _ = compute_replicate_vcov(X, y, coef, explicit)
        np.testing.assert_allclose(v_imp, v_exp, rtol=1e-12, atol=0)

        def refit(w):
            return (w @ Y2) / w.sum()

        full = refit(np.ones(n))
        r_imp, _ = compute_replicate_refit_variance(refit, full, implicit)
        r_exp, _ = compute_replicate_refit_variance(refit, full, explicit)
        np.testing.assert_allclose(r_imp, r_exp, rtol=1e-12, atol=0)

        # Hand check of the refit centre: mean of the four positive-scale replicates.
        est = np.array([refit(rep[:, r]) for r in range(R)])
        d = est - est[:4].mean(axis=0)
        expected = 0.5 * d[:4].T @ d[:4]
        np.testing.assert_allclose(r_imp, expected, rtol=1e-12, atol=0)

    def test_dropped_replicate_with_zero_scale_replicate(self):
        from diff_diff.survey import compute_replicate_if_variance

        # Stratum 0 has 3 columns (one dropped), stratum 1 a single column.
        psi, rep = _identity_rep([-1.0, 5.0, 2.0, 7.0], dropped=(1,))
        # The others take the weight of the empty one: 3 columns of positive scale.
        psi, rep = psi / 1.5, rep * 1.5
        implicit = _rep_resolved_jkn(rep, rep_strata=[0, 0, 0, 1])
        explicit = _rep_resolved_jkn(rep, rep_strata=[0, 0, 0, 1], rscales=[2 / 3, 2 / 3, 2 / 3, 0])
        v_imp, n_imp = compute_replicate_if_variance(psi, implicit)
        v_exp, _ = compute_replicate_if_variance(psi, explicit)
        # Centre 0.5 (columns 0 and 2); n_h = 3 for stratum 0: 2/3 * (1.5^2 + 1.5^2) = 3.
        assert n_imp == 3
        assert v_imp == pytest.approx(3.0, rel=1e-14)
        assert v_exp == pytest.approx(3.0, rel=1e-14)

    def test_scales_count_all_columns_of_a_stratum(self):
        """A 2-column stratum that loses a column keeps its survivor in the centre."""
        from diff_diff.survey import compute_replicate_if_variance

        psi, rep = _identity_rep([4.0, 9.0, -1.0, 1.0, 10.0], dropped=(1,))
        psi, rep = psi * 3 / 4, rep * 4 / 3  # the others take the weight of the empty one
        strata = [0, 0, 1, 1, 2]
        implicit = _rep_resolved_jkn(rep, rep_strata=strata)
        explicit = _rep_resolved_jkn(rep, rep_strata=strata, rscales=[0.5, 0.5, 0.5, 0.5, 0.0])
        v_imp, _ = compute_replicate_if_variance(psi, implicit)
        v_exp, _ = compute_replicate_if_variance(psi, explicit)
        # Centre 4/3 over columns 0, 2, 3: 0.5 * (8/3)^2 + 0.5 * ((7/3)^2 + (1/3)^2) = 19/3.
        assert v_imp == pytest.approx(19.0 / 3.0, rel=1e-14)
        assert v_exp == pytest.approx(19.0 / 3.0, rel=1e-14)

    def test_single_positive_scale_survivor_gives_zero_variance(self):
        from diff_diff.survey import compute_replicate_if_variance

        psi, rep = _identity_rep([2.0, 5.0, 9.0], dropped=(1,))
        resolved = _rep_resolved_jkn(rep, rep_strata=[0, 0, 1])
        v, n_valid = compute_replicate_if_variance(psi, resolved)
        # The centre is the lone positive-scale replicate, and the singleton's factor is 0.
        assert n_valid == 2
        assert v == 0.0

    def test_fewer_than_two_valid_replicates(self):
        from diff_diff.survey import compute_replicate_if_variance

        psi, rep = _identity_rep([2.0, 5.0, 9.0], dropped=(0, 1))
        v, n_valid = compute_replicate_if_variance(
            psi, _rep_resolved_jkn(rep, rep_strata=[0, 0, 1])
        )
        assert n_valid == 1
        assert np.isnan(v)

    @pytest.mark.parametrize(
        "method,strata,rscales,mse",
        [
            ("JKn", [0, 0, 1, 1], None, False),  # no single-column stratum
            ("JKn", [0, 0, 1, 2], None, True),  # mse=True centres on the full estimate
            ("JK1", None, None, False),
            ("BRR", None, None, False),
            ("Fay", None, None, False),
            ("SDR", None, None, False),
            ("JK1", None, [0.75, 0.75, 0.0, 0.75], False),  # explicit JK1 scales
        ],
    )
    def test_unchanged_outside_single_column_jkn(self, method, strata, rscales, mse):
        import warnings

        from diff_diff.survey import _contributing_replicates, compute_replicate_if_variance

        rng = np.random.default_rng(5)
        psi = rng.normal(size=12)
        rep = rng.uniform(0.5, 1.5, size=(12, 4))
        probe = _rep_resolved_jkn(rep, method, rep_strata=strata, rscales=rscales, mse=mse)
        active = _contributing_replicates(probe)
        rep = rep * (12.0 / rep[:, active].sum(axis=0).mean())
        resolved = _rep_resolved_jkn(rep, method, rep_strata=strata, rscales=rscales, mse=mse)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v, _ = compute_replicate_if_variance(psi, resolved)
        assert v == pytest.approx(_pre_fix_if_variance(psi, resolved), rel=1e-13)

    def test_all_single_column_strata_fall_back_to_mean(self):
        from diff_diff.survey import _replicate_center, compute_replicate_if_variance

        psi, rep = _identity_rep([1.0, 4.0, 10.0])
        resolved = _rep_resolved_jkn(rep, rep_strata=[0, 1, 2])
        valid = np.ones(3, dtype=bool)
        assert _replicate_center(np.array([1.0, 4.0, 10.0]), resolved, valid, 0.0) == pytest.approx(
            5.0
        )
        v, _ = compute_replicate_if_variance(psi, resolved)
        assert v == 0.0

    def test_jkn_without_strata_still_raises(self):
        from diff_diff.survey import compute_replicate_if_variance

        psi, rep = _identity_rep([1.0, 4.0, 10.0])
        with pytest.raises(ValueError, match="JKn requires replicate_strata"):
            compute_replicate_if_variance(psi, _rep_resolved_jkn(rep, rep_strata=None))

    @pytest.mark.parametrize("estimator", ["CallawaySantAnna", "SunAbraham", "ContinuousDiD"])
    def test_estimators_implicit_equals_explicit(self, estimator):
        import warnings

        import diff_diff as dd

        df = _jkn_probe_panel()
        cols = ["r0", "r1", "r2"]
        designs = [
            SurveyDesign(
                weights="w",
                replicate_weights=cols,
                replicate_method="JKn",
                replicate_strata=[0, 0, 1],
            ),
            SurveyDesign(
                weights="w",
                replicate_weights=cols,
                replicate_method="JKn",
                replicate_strata=[0, 0, 1],
                replicate_rscales=[0.5, 0.5, 0.0],
            ),
        ]
        ses = []
        for sd in designs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if estimator == "ContinuousDiD":
                    res = dd.ContinuousDiD(treatment_type="discrete").fit(
                        df,
                        outcome="y",
                        unit="unit",
                        time="time",
                        first_treat="first_treat",
                        dose="dose",
                        survey_design=sd,
                    )
                    ses.append(res.se)
                else:
                    res = getattr(dd, estimator)().fit(
                        df,
                        outcome="y",
                        unit="unit",
                        time="time",
                        first_treat="first_treat",
                        survey_design=sd,
                    )
                    ses.append(res.overall_se if hasattr(res, "overall_se") else res.se)
        assert np.isfinite(ses[0]) and ses[0] > 0
        assert ses[0] == pytest.approx(ses[1], rel=1e-12)
        if estimator != "ContinuousDiD":
            # Before the fix the implicit scales gave 0.3741 (IF route) / 0.3829 (refit route).
            assert ses[0] == pytest.approx(0.3672, abs=5e-5)

    @pytest.mark.parametrize("method", ["BRR", "Fay", "SDR"])
    def test_fixed_scale_methods_ignore_custom_scales_for_centering(self, method):
        """BRR/Fay/SDR warn that custom rscales are ignored, and ignore them for the centre too."""
        from diff_diff.survey import (
            compute_replicate_if_variance,
            compute_replicate_refit_variance,
            compute_replicate_vcov,
        )

        rng = np.random.default_rng(17)
        n, R = 30, 4
        X = np.column_stack([np.ones(n), rng.normal(size=n)])
        y = X @ np.array([1.0, -1.0]) + rng.normal(size=n)
        psi = rng.normal(size=n)
        rep = rng.uniform(0.5, 1.5, size=(n, R))
        fay = 0.3 if method == "Fay" else 0.0
        default = _rep_resolved_jkn(rep, method)
        default.fay_rho = fay
        custom = _rep_resolved_jkn(rep, method, rscales=[1.0, 1.0, 1.0, 0.0])
        custom.fay_rho = fay
        coef = np.linalg.lstsq(X, y, rcond=None)[0]

        def refit(w):
            return np.array([np.sum(w * y) / np.sum(w)])

        full = refit(np.ones(n))
        v_def, _ = compute_replicate_if_variance(psi, default)
        with pytest.warns(UserWarning, match="ignored"):
            v_cus, _ = compute_replicate_if_variance(psi, custom)
        assert v_cus == v_def
        m_def, _ = compute_replicate_vcov(X, y, coef, default)
        with pytest.warns(UserWarning, match="ignored"):
            m_cus, _ = compute_replicate_vcov(X, y, coef, custom)
        np.testing.assert_array_equal(m_cus, m_def)
        r_def, _ = compute_replicate_refit_variance(refit, full, default)
        with pytest.warns(UserWarning, match="ignored"):
            r_cus, _ = compute_replicate_refit_variance(refit, full, custom)
        np.testing.assert_array_equal(r_cus, r_def)

    @pytest.mark.parametrize("estimator", ["CallawaySantAnna", "SunAbraham"])
    def test_lone_positive_scale_survivor_gives_nan_inference(self, estimator):
        """A dropped column leaves one positive-scale replicate beside a single-column
        stratum: the variance is 0, so every inference field is NaN (as with the
        equivalent explicit scales)."""
        import warnings

        import diff_diff as dd
        from tests.conftest import assert_nan_inference

        df = _jkn_probe_panel()
        df["r1"] = 0.0  # replicate column 1 has no positive weight: dropped
        sd = SurveyDesign(
            weights="w",
            replicate_weights=["r0", "r1", "r2"],
            replicate_method="JKn",
            replicate_strata=[0, 0, 1],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = getattr(dd, estimator)().fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="first_treat",
                survey_design=sd,
            )
        assert np.isfinite(res.overall_att if hasattr(res, "overall_att") else res.att)
        se = res.overall_se if hasattr(res, "overall_se") else res.se
        assert se == 0.0
        assert_nan_inference(
            {
                "se": se,
                "t_stat": res.overall_t_stat if hasattr(res, "overall_t_stat") else res.t_stat,
                "p_value": res.overall_p_value if hasattr(res, "overall_p_value") else res.p_value,
                "conf_int": (
                    res.overall_conf_int if hasattr(res, "overall_conf_int") else res.conf_int
                ),
            }
        )

    @pytest.mark.parametrize(
        "theta, expected",
        [
            # The zero-scale term alone would overflow when squared.
            ([-1e153, 1e153, 1.5e154], 1e306),
            # The unscaled partial sum (2e308) would overflow before the 0.5 factor.
            ([-1e154, 1e154, 1.5e154], 1e308),
        ],
    )
    @pytest.mark.parametrize("rscales", [None, [0.5, 0.5, 0.0]])
    @pytest.mark.parametrize("route", ["if", "vcov", "refit"])
    def test_zero_scale_term_is_never_squared(self, route, rscales, theta, expected):
        """A zero-scale replicate far from the centre cannot overflow the variance
        (0 * inf = NaN): its term is skipped, not squared then multiplied by 0."""
        import warnings

        from diff_diff.survey import (
            compute_replicate_if_variance,
            compute_replicate_refit_variance,
            compute_replicate_vcov,
        )

        theta = np.array(theta)
        # Column r weights units 2r and 2r+1 (total 6 == sum(weights)), outcomes theta_r.
        y = np.repeat(theta, 2)
        rep = np.zeros((6, 3))
        for r in range(3):
            rep[2 * r : 2 * r + 2, r] = 3.0
        resolved = _rep_resolved_jkn(rep, rep_strata=[0, 0, 1], rscales=rscales)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no overflow RuntimeWarning either
            if route == "if":
                v, n_valid = compute_replicate_if_variance(y / 6.0, resolved)
            elif route == "vcov":
                X = np.ones((6, 1))
                m, n_valid = compute_replicate_vcov(X, y, np.array([0.0]), resolved)
                v = float(m[0, 0])
            else:
                m, n_valid = compute_replicate_refit_variance(
                    lambda w: np.array([np.sum(w * y) / np.sum(w)]), np.array([0.0]), resolved
                )
                v = float(m[0, 0])
        # Centre 0 over the two positive-scale replicates: 0.5 * 2 * theta[1]^2.
        assert n_valid == 3
        assert v == pytest.approx(expected, rel=1e-12, abs=0.0)

    @pytest.mark.parametrize(
        "method, theta, strata, rscales, scale, expected",
        [
            # A positive-scale square overflows before its 0.5 factor.
            ("JKn", [1.35, -0.45, -0.45, -0.45, 1.5], [0, 0, 1, 1, 2], None, None, 1.215e308),
            (
                "JKn",
                [1.35, -0.45, -0.45, -0.45, 1.5],
                [0, 0, 1, 1, 2],
                [0.5, 0.5, 0.5, 0.5, 0.0],
                None,
                1.215e308,
            ),
            ("JKn", [1.5, -0.5, -0.5, -0.5, 0.75], [0, 0, 1, 1, 2], None, None, 1.5e308),
            (
                "JKn",
                [1.5, -0.5, -0.5, -0.5, 0.75],
                [0, 0, 1, 1, 2],
                [0.5, 0.5, 0.5, 0.5, 0.0],
                None,
                1.5e308,
            ),
            # The sum (2e308) overflows before replicate_scale=0.5 brings it back.
            ("JKn", [-1.0, 1.0, -1.0, 1.0, 1.5], [0, 0, 1, 1, 2], None, 0.5, 1e308),
            (
                "JKn",
                [-1.0, 1.0, -1.0, 1.0, 1.5],
                [0, 0, 1, 1, 2],
                [0.5, 0.5, 0.5, 0.5, 0.0],
                0.5,
                1e308,
            ),
            # JK1, factor (R-1)/R = 0.5: sum 2.88e308 overflows before the factor.
            ("JK1", [-1.2, 1.2], None, None, None, 1.44e308),
            # BRR, factor 1/R = 0.5: same.
            ("BRR", [-1.2, 1.2], None, None, None, 1.44e308),
            # Normalised sum (2 * 1e308) overflows before the deviations are restored.
            (
                "JKn",
                [-1e-155, 1e-155, -1e-155, 1e-155, 2e-155],
                [0, 0, 1, 1, 2],
                None,
                1e308,
                2e306,
            ),
            (
                "JKn",
                [-1e-155, 1e-155, -1e-155, 1e-155, 2e-155],
                [0, 0, 1, 1, 2],
                [0.5, 0.5, 0.5, 0.5, 0.0],
                1e308,
                2e306,
            ),
            # replicate_scale * rscales (2e308) overflows as a product.
            ("JKn", [-1e-155, 1e-155, 2e-155], [0, 0, 1], [2.0, 2.0, 0.0], 1e308, 4e306),
            # replicate_scale * rscales (1e-324) underflows to 0 as a product.
            ("JKn", [-1e-144, 1e-144, 2e-144], [0, 0, 1], [1e-162, 1e-162, 0.0], 1e-162, 2e-304),
        ],
    )
    @pytest.mark.parametrize("route", ["if", "vcov", "refit"])
    def test_variance_does_not_overflow_when_representable(
        self, route, method, theta, strata, rscales, scale, expected
    ):
        """Every method computes a representable variance (not within rounding of
        the float64 limits) without overflow: the factors are applied before
        squaring and columns are normalised first."""
        import dataclasses
        import warnings

        from diff_diff.survey import (
            compute_replicate_if_variance,
            compute_replicate_refit_variance,
            compute_replicate_vcov,
        )

        theta = np.asarray(theta) * 1e154
        R = len(theta)
        y = np.repeat(theta, 2)  # column r weights units 2r, 2r+1 (outcome theta_r)
        rep = np.zeros((2 * R, R))
        for r in range(R):
            rep[2 * r : 2 * r + 2, r] = float(R)
        resolved = _rep_resolved_jkn(rep, method=method, rep_strata=strata, rscales=rscales)
        if scale is not None:
            resolved = dataclasses.replace(resolved, replicate_scale=scale)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            if route == "if":
                v, n_valid = compute_replicate_if_variance(y / (2.0 * R), resolved)
            elif route == "vcov":
                m, n_valid = compute_replicate_vcov(
                    np.ones((2 * R, 1)), y, np.array([0.0]), resolved
                )
                v = float(m[0, 0])
            else:
                m, n_valid = compute_replicate_refit_variance(
                    lambda w: np.array([np.sum(w * y) / np.sum(w)]), np.array([0.0]), resolved
                )
                v = float(m[0, 0])
        assert n_valid == R
        assert v == pytest.approx(expected, rel=1e-12, abs=0.0)


class TestReplicateIFWeightScaleInvariance:
    """Replicate weights on another scale than the full weights leave IF SEs unchanged (#1454)."""

    @pytest.mark.parametrize("method", ["JK1", "JKn", "BRR", "Fay", "SDR"])
    @pytest.mark.parametrize("combined", [True, False])
    @pytest.mark.parametrize("mse", [False, True])
    def test_direct_if_variance_invariant_to_weight_scale(self, method, combined, mse):
        import warnings

        from diff_diff.survey import ResolvedSurveyDesign, compute_replicate_if_variance

        rng = np.random.default_rng(1454)
        n = 18
        R = 6
        rep_strata = np.array([0, 0, 1, 1, 2, 2]) if method == "JKn" else None
        fay_rho = 0.3 if method == "Fay" else 0.0
        w = rng.uniform(0.5, 2.0, size=n)
        eif = rng.normal(size=n)
        psi = w * eif / w.sum()
        # Balanced JK1-like perturbation factors (average total matches full weights).
        psu = np.repeat(np.arange(R), n // R)
        factors = np.where(psu[:, None] == np.arange(R)[None, :], 0.0, R / (R - 1.0))

        def make_resolved(rep_scale, full_scale):
            fw = w * full_scale
            # Not built from fw: only one of the two sets changes its scale.
            rw = (factors * w[:, None] if combined else factors) * rep_scale
            return ResolvedSurveyDesign(
                weights=fw,
                weight_type="pweight",
                strata=None,
                psu=None,
                fpc=None,
                n_strata=0,
                n_psu=0,
                lonely_psu="remove",
                replicate_weights=rw,
                replicate_method=method,
                fay_rho=fay_rho,
                n_replicates=R,
                replicate_strata=rep_strata,
                combined_weights=combined,
                mse=mse,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            base, n_base = compute_replicate_if_variance(psi, make_resolved(1.0, 1.0))
            assert np.isfinite(base) and base > 0 and n_base == R
            for c in (1e-120, 0.01, 0.5, 1.05, 2.0, 1e120):
                v_rep, n_rep = compute_replicate_if_variance(psi, make_resolved(c, 1.0))
                assert n_rep == R
                assert v_rep == pytest.approx(base, rel=1e-11)
                v_full, n_full = compute_replicate_if_variance(psi, make_resolved(1.0, c))
                assert n_full == R
                assert v_full == pytest.approx(base, rel=1e-11)

    def test_unbalanced_psu_scale_is_exactly_one(self):
        from diff_diff.survey import ResolvedSurveyDesign, _replicate_scale_of_weights

        rng = np.random.default_rng(7)
        # Unbalanced PSU sizes: 2, 5, 1, 7, 3, 4.
        psu = np.repeat(np.arange(6), [2, 5, 1, 7, 3, 4])
        n = len(psu)
        w = rng.uniform(0.5, 3.0, size=n)
        # JK1
        rep_jk1 = w[:, None] * np.where(psu[:, None] == np.arange(6)[None, :], 0.0, 6.0 / 5.0)
        res_jk1 = ResolvedSurveyDesign(
            weights=w,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_jk1,
            replicate_method="JK1",
            fay_rho=0.0,
            n_replicates=6,
            combined_weights=True,
        )
        assert _replicate_scale_of_weights(res_jk1) == 1.0

        # JKn with two 2-PSU strata + one 1-PSU stratum.
        psu_jkn = np.repeat(np.arange(5), [2, 6, 3, 5, 4])
        w_jkn = rng.uniform(0.5, 3.0, size=len(psu_jkn))
        rep_jkn = np.empty((len(psu_jkn), 5))
        for r, (lo, hi, nh) in enumerate([(0, 2, 2), (0, 2, 2), (2, 4, 2), (2, 4, 2), (4, 5, 1)]):
            col = w_jkn.copy()
            if nh > 1:
                in_stratum = (psu_jkn >= lo) & (psu_jkn < hi)
                col[in_stratum] *= np.where(psu_jkn[in_stratum] == r, 0.0, nh / (nh - 1.0))
            rep_jkn[:, r] = col
        res_jkn = ResolvedSurveyDesign(
            weights=w_jkn,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_jkn,
            replicate_method="JKn",
            fay_rho=0.0,
            n_replicates=5,
            replicate_strata=np.array([0, 0, 1, 1, 2]),
            combined_weights=True,
        )
        assert _replicate_scale_of_weights(res_jkn) == 1.0

        # Balanced BRR (2 strata of 2 PSUs each, 4 orthogonal half-samples).
        had = np.array([[1, -1, 1, -1], [1, 1, -1, -1]], dtype=float)
        psu_signs = np.vstack([had[0], -had[0], had[1], -had[1]])
        brr_psu = np.repeat(np.arange(4), [2, 5, 3, 6])
        w_brr = rng.uniform(0.5, 3.0, size=len(brr_psu))
        rep_brr = w_brr[:, None] * (1.0 + psu_signs[brr_psu])
        res_brr = ResolvedSurveyDesign(
            weights=w_brr,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep_brr,
            replicate_method="BRR",
            fay_rho=0.0,
            n_replicates=4,
            combined_weights=True,
        )
        assert _replicate_scale_of_weights(res_brr) == 1.0

    def test_non_contributing_extreme_column_ignored(self):
        from diff_diff.survey import (
            ResolvedSurveyDesign,
            _replicate_scale_of_weights,
            compute_replicate_if_variance,
        )

        n = 6
        w = np.ones(n)
        psi = np.array([1.0, -2.0, 0.5, 1.5, -0.5, -0.5])
        base_rep = np.where(np.eye(n) > 0, 0.0, n / (n - 1.0))
        extra = np.full((n, 1), 2.0**60)
        extra[0] = 1.0
        rep = np.hstack([base_rep, extra])

        base_res = ResolvedSurveyDesign(
            weights=w,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=base_rep,
            replicate_method="JK1",
            fay_rho=0.0,
            n_replicates=n,
            combined_weights=True,
            replicate_scale=(n - 1.0) / n,
            replicate_rscales=np.ones(n),
        )
        ext_res = ResolvedSurveyDesign(
            weights=w,
            weight_type="pweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
            replicate_weights=rep,
            replicate_method="JK1",
            fay_rho=0.0,
            n_replicates=n + 1,
            combined_weights=True,
            replicate_scale=(n - 1.0) / n,
            replicate_rscales=np.append(np.ones(n), 0.0),
        )
        assert _replicate_scale_of_weights(ext_res) == 1.0
        v_base, _ = compute_replicate_if_variance(psi, base_res)
        v_ext, _ = compute_replicate_if_variance(psi, ext_res)
        assert v_ext == pytest.approx(v_base, rel=1e-13)

    @pytest.mark.parametrize("method", ["JK1", "JKn", "BRR", "Fay", "SDR"])
    def test_replicate_scale_warning_behavior(self, method):
        import warnings

        from diff_diff.survey import ResolvedSurveyDesign, compute_replicate_if_variance

        n = 6
        R = 4
        w = np.ones(n)
        psi = np.array([1.0, -1.0, 0.5, -0.5, 0.25, -0.25])
        rep_strata = np.array([0, 0, 1, 1]) if method == "JKn" else None
        fay_rho = 0.3 if method == "Fay" else 0.0
        psu = np.array([0, 0, 1, 2, 2, 3])
        base_rep = np.where(psu[:, None] == np.arange(R)[None, :], 0.0, R / (R - 1.0))

        for c, scale_arg, expect_warn in [
            (2.0, None, False),
            (1.0, 1.0, False),
            (1.05, 1.0, False),
            (2.0, 1.0, method in ("JK1", "JKn")),
            (0.01, 1.0, method in ("JK1", "JKn")),
        ]:
            resolved = ResolvedSurveyDesign(
                weights=w,
                weight_type="pweight",
                strata=None,
                psu=None,
                fpc=None,
                n_strata=0,
                n_psu=0,
                lonely_psu="remove",
                replicate_weights=base_rep * c,
                replicate_method=method,
                fay_rho=fay_rho,
                n_replicates=R,
                replicate_strata=rep_strata,
                combined_weights=True,
                replicate_scale=scale_arg,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                v, _ = compute_replicate_if_variance(psi, resolved)
            assert np.isfinite(v)
            divided = any("divided by that factor" in str(m.message) for m in caught)
            assert divided is expect_warn

    @pytest.mark.parametrize("mse", [True, False])
    @pytest.mark.parametrize(
        "estimator",
        [
            "CallawaySantAnna",
            "EfficientDiD",
            "DMLDiD",
            "TripleDifference",
            "ChaisemartinDHaultfoeuille",
        ],
    )
    def test_estimators_invariant_to_replicate_scale(self, estimator, mse):
        import warnings

        import diff_diff as dd

        rng = np.random.default_rng(3)
        P, m = 14, 6
        n = P * m
        psu = np.repeat(np.arange(P), m)
        g = np.array([3] * 7 + [0] * 7)[psu]
        y = np.cumsum(rng.normal(0, 0.5, (P, 4))[psu] + rng.normal(0, 0.5, (n, 4)), 1)
        df = pd.DataFrame(
            dict(
                unit=np.repeat(np.arange(n), 4),
                t=np.tile([1, 2, 3, 4], n),
                y=y.ravel(),
                g=np.repeat(g, 4),
                w=1.0,
            )
        )
        df["d"] = ((df["g"] > 0) & (df["t"] >= df["g"])).astype(int)
        df["x1"] = rng.normal(size=len(df))
        rep_cols = [f"r{j}" for j in range(P)]

        if estimator == "TripleDifference":
            work = df[df["t"].isin([2, 3])].copy()
            work["post"] = (work["t"] == 3).astype(int)
            work["group"] = (work["g"] > 0).astype(int)
            work["partition"] = (work["unit"] % 2).astype(int)
        else:
            work = df

        def fit_for(c):
            x = work.copy()
            u = x["unit"].to_numpy()
            for j in range(P):
                x[f"r{j}"] = np.where(psu[u] == j, 0.0, P / (P - 1.0)) * c
            sd = SurveyDesign(
                weights="w",
                replicate_weights=rep_cols,
                replicate_method="JK1",
                mse=mse,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if estimator == "CallawaySantAnna":
                    return dd.CallawaySantAnna().fit(
                        x, outcome="y", unit="unit", time="t", first_treat="g", survey_design=sd
                    )
                if estimator == "EfficientDiD":
                    return dd.EfficientDiD().fit(
                        x, outcome="y", unit="unit", time="t", first_treat="g", survey_design=sd
                    )
                if estimator == "DMLDiD":
                    return dd.DMLDiD(seed=0).fit(
                        x,
                        outcome="y",
                        unit="unit",
                        time="t",
                        first_treat="g",
                        covariates=["x1"],
                        survey_design=sd,
                    )
                if estimator == "TripleDifference":
                    return dd.TripleDifference().fit(
                        x,
                        outcome="y",
                        group="group",
                        partition="partition",
                        post="post",
                        survey_design=sd,
                    )
                return dd.ChaisemartinDHaultfoeuille().fit(
                    x, outcome="y", unit="unit", time="t", treatment="d", survey_design=sd
                )

        base = fit_for(1.0)
        assert np.isfinite(base.se) and base.se > 0
        for c in (2.0, 0.01):
            other = fit_for(c)
            assert other.se == pytest.approx(base.se, rel=1e-11)
            if estimator == "CallawaySantAnna":
                for k, v in base.group_time_effects.items():
                    assert other.group_time_effects[k]["se"] == pytest.approx(v["se"], rel=1e-11)

    def test_dcdh_certainty_group_invariant_under_mse_true(self):
        import warnings

        import diff_diff as dd
        from diff_diff.chaisemartin_dhaultfoeuille import _replicate_group_psus, _replicate_units

        rng = np.random.default_rng(7)
        P, m = 10, 4
        n = P * m
        psu = np.repeat(np.arange(P), m)
        g = np.array([3] * 5 + [0] * 5)[psu]
        y = np.cumsum(rng.normal(0, 0.5, (P, 5))[psu] + rng.normal(0, 0.5, (n, 5)), 1)
        df = pd.DataFrame(
            dict(
                unit=np.repeat(np.arange(n), 5),
                t=np.tile([1, 2, 3, 4, 5], n),
                y=y.ravel(),
                g=np.repeat(g, 5),
                w=1.0,
            )
        )
        df["d"] = ((df["g"] > 0) & (df["t"] >= df["g"])).astype(int)
        u = df["unit"].to_numpy()
        rep_cols = [f"r{j}" for j in range(1, P)]

        results = {}
        devs_max = {}
        for c in (1.0, 2.0, 0.01):
            x = df.copy()
            for j in range(1, P):
                x[f"r{j}"] = (
                    np.where(psu[u] == 0, 1.0, np.where(psu[u] == j, 0.0, (P - 1) / (P - 2))) * c
                )
            sd = SurveyDesign(
                weights="w", replicate_weights=rep_cols, replicate_method="JK1", mse=True
            )
            resolved = sd.resolve(x)
            rows = np.arange(len(x))
            gpsu = _replicate_group_psus(resolved, rows, x["unit"].to_numpy(), resolved.weights, n)
            assert np.all(gpsu[:m] == -1)
            _, devs, scale = _replicate_units(
                resolved, rows, x["unit"].to_numpy(), resolved.weights
            )
            devs_max[c] = float(np.max(np.abs(devs * scale)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results[c] = dd.ChaisemartinDHaultfoeuille().fit(
                    x, outcome="y", unit="unit", time="t", treatment="d", L_max=2, survey_design=sd
                )
        for c in (2.0, 0.01):
            assert devs_max[c] == pytest.approx(devs_max[1.0], rel=1e-12)
            assert results[c].se == pytest.approx(results[1.0].se, rel=1e-11)
            for h, v in results[1.0].event_study_effects.items():
                assert results[c].event_study_effects[h]["se"] == pytest.approx(v["se"], rel=1e-11)

    def test_aggregate_survey_invariant_to_replicate_scale(self):
        import warnings

        from diff_diff import aggregate_survey

        rng = np.random.default_rng(1454)
        P, m = 10, 8
        n = P * m
        psu = np.repeat(np.arange(P), m)
        df = pd.DataFrame(
            dict(
                geo=np.arange(n) % 4,
                t=(np.arange(n) // 4) % 2 + 1,
                y=rng.normal(size=n),
                w=1.0,
            )
        )
        rep_cols = [f"r{j}" for j in range(P)]

        ses = {}
        for c in (1.0, 2.0, 0.01):
            x = df.copy()
            for j in range(P):
                x[f"r{j}"] = np.where(psu == j, 0.0, P / (P - 1.0)) * c
            sd = SurveyDesign(
                weights="w", replicate_weights=rep_cols, replicate_method="JK1", mse=True
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out, _ = aggregate_survey(x, by=["geo", "t"], outcomes="y", survey_design=sd)
            assert not out["srs_fallback"].any()
            ses[c] = out["y_se"].to_numpy()
        assert np.all(np.isfinite(ses[1.0])) and np.all(ses[1.0] > 0)
        for c in (2.0, 0.01):
            np.testing.assert_allclose(ses[c], ses[1.0], rtol=1e-11)

    @pytest.mark.parametrize("mse", [False, True])
    def test_a_domain_that_empties_a_replicate(self, mse):
        """Two strata of two PSUs, the domain is one PSU of each: one half-sample has no
        unit of it. The weights are on the full-weight scale, so the variance stays 0.5."""
        from scipy.linalg import hadamard

        from diff_diff.survey import compute_replicate_if_variance

        sign = hadamard(4)[:, [1, 1, 2, 2]].T * np.array([1, -1, 1, -1])[:, None]
        names = [f"r{j}" for j in range(4)]
        data = pd.DataFrame(1.0 + sign, columns=names).assign(w=1.0, y=[0.0, 9.0, 2.0, 9.0])
        design = SurveyDesign(weights="w", replicate_weights=names, replicate_method="BRR", mse=mse)
        domain, domain_data = design.subpopulation(data, np.array([True, False, True, False]))
        psi = np.array([-0.5, 0.0, 0.5, 0.0])
        variance, n_valid = compute_replicate_if_variance(psi, domain.resolve(domain_data))
        assert n_valid == 3
        assert variance == pytest.approx(0.5, rel=1e-12)
        whole, _ = compute_replicate_if_variance(psi, design.resolve(data))
        assert whole == pytest.approx(0.5, rel=1e-12)

    @pytest.mark.parametrize("estimator", ["CallawaySantAnna", "EfficientDiD"])
    def test_rows_of_a_domain_that_empties_a_replicate(self, estimator):
        """The estimate is a difference of means, so the refit standard error is exact."""
        from scipy.linalg import hadamard

        import diff_diff as dd

        rng = np.random.default_rng(0)
        psu, treated = np.repeat([0, 2], 12), np.tile([1, 0], 12)
        change = rng.normal(size=24) + treated + rng.normal(size=3)[psu]
        names = [f"r{j}" for j in range(4)]
        unit = pd.DataFrame(1.0 + hadamard(4)[:, 1 + psu // 2].T, columns=names)
        unit = unit.assign(unit=np.arange(24), g=2 * treated, w=1.0)
        data = pd.concat([unit.assign(t=1, y=0.0), unit.assign(t=2, y=change)])
        design = SurveyDesign(
            weights="w", replicate_weights=names, replicate_method="BRR", mse=True
        )
        fit = getattr(dd, estimator)().fit(data, "y", "unit", "t", "g", survey_design=design)

        def att(w):
            arms = [np.average(change[treated == a], weights=w[treated == a]) for a in (0, 1)]
            return arms[1] - arms[0]

        kept = [name for name in names if unit[name].sum() > 0]
        assert len(kept) == 3
        squares = [(att(unit[name].to_numpy()) - att(np.ones(24))) ** 2 for name in kept]
        assert fit.se == pytest.approx(np.sqrt(np.sum(squares) / 4), rel=1e-10)
