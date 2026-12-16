"""Tests for Phase 7b: CallawaySantAnna repeated cross-section support.

Covers: panel=False mode with reg/ipw/dr, covariates, survey weights,
aggregation, bootstrap, control group options, base period options,
and edge cases.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, SurveyDesign, generate_staggered_data
from tests.conftest import assert_nan_inference

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture(scope="module")
def rc_data():
    """Basic repeated cross-section data."""
    return generate_staggered_data(n_units=200, n_periods=6, panel=False, seed=42)


@pytest.fixture(scope="module")
def rc_data_with_covariates():
    """RCS data with a covariate."""
    data = generate_staggered_data(n_units=200, n_periods=6, panel=False, seed=42)
    rng = np.random.default_rng(42)
    data["x1"] = rng.normal(0, 1, len(data))
    return data


@pytest.fixture(scope="module")
def rc_data_with_survey():
    """RCS data with survey weights."""
    data = generate_staggered_data(n_units=200, n_periods=6, panel=False, seed=42)
    rng = np.random.default_rng(42)
    data["x1"] = rng.normal(0, 1, len(data))
    data["weight"] = rng.uniform(0.5, 2.0, len(data))
    return data


# =============================================================================
# Basic Fit
# =============================================================================


class TestBasicFit:
    """Basic repeated cross-section fit tests."""

    def test_basic_reg(self, rc_data):
        result = CallawaySantAnna(estimation_method="reg", panel=False).fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.se > 0

    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    def test_all_methods(self, rc_data, method):
        result = CallawaySantAnna(estimation_method=method, panel=False).fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.se > 0

    def test_panel_param_in_get_params(self):
        cs = CallawaySantAnna(panel=False)
        params = cs.get_params()
        assert params["panel"] is False


# =============================================================================
# Methods Agree Without Covariates
# =============================================================================


class TestMethodsAgreeNoCovariates:
    """Without covariates, reg/ipw/dr should give identical ATTs in RCS."""

    def test_no_covariate_methods_agree(self, rc_data):
        results = {}
        for method in ["reg", "ipw", "dr"]:
            r = CallawaySantAnna(estimation_method=method, panel=False).fit(
                rc_data,
                "outcome",
                "unit",
                "period",
                "first_treat",
            )
            results[method] = r.att

        np.testing.assert_allclose(results["reg"], results["ipw"], atol=1e-10)
        np.testing.assert_allclose(results["reg"], results["dr"], atol=1e-10)


# =============================================================================
# Treatment Effect Recovery
# =============================================================================


class TestTreatmentEffectRecovery:
    """Known DGP should recover approximately correct treatment effect."""

    def test_positive_effect(self, rc_data):
        result = CallawaySantAnna(estimation_method="reg", panel=False).fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        # DGP has treatment_effect=2.0 by default
        assert result.att > 0
        assert abs(result.att - 2.0) < 2.0  # within 2 SE roughly


# =============================================================================
# Aggregation
# =============================================================================


class TestAggregation:
    """Post-fit aggregation levels work with RCS."""

    def test_aggregation(self, rc_data):
        result = CallawaySantAnna(estimation_method="reg", panel=False).fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert np.isfinite(result.att)
        # the fit never populates the fit-time surface; aggregation is post-fit
        assert result.event_study_effects is None
        assert result.group_effects is None
        es = result.aggregate("event_study")
        for att, n in zip(es.att, es.n):
            if np.isfinite(n) and n > 0:
                assert np.isfinite(att)
        grp = result.aggregate("group")
        assert len(grp.label) > 0
        assert np.all(np.isfinite(grp.att))


# =============================================================================
# Covariates
# =============================================================================


class TestCovariates:
    """Covariate-adjusted estimation in RCS."""

    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    def test_with_covariates(self, rc_data_with_covariates, method):
        result = CallawaySantAnna(estimation_method=method, panel=False).fit(
            rc_data_with_covariates,
            "outcome",
            "unit",
            "period",
            "first_treat",
            covariates=["x1"],
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.se > 0


# =============================================================================
# Survey Weights
# =============================================================================


class TestSurveyWeights:
    """Survey weights work with RCS (per-observation)."""

    def test_survey_weights_pweight(self, rc_data_with_survey):
        sd = SurveyDesign(weights="weight")
        result = CallawaySantAnna(estimation_method="reg", panel=False).fit(
            rc_data_with_survey,
            "outcome",
            "unit",
            "period",
            "first_treat",
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.survey_metadata is not None

    def test_survey_covariates_dr(self, rc_data_with_survey):
        """Combined: survey + covariates + DR + RCS."""
        sd = SurveyDesign(weights="weight")
        result = CallawaySantAnna(estimation_method="dr", panel=False).fit(
            rc_data_with_survey,
            "outcome",
            "unit",
            "period",
            "first_treat",
            covariates=["x1"],
            survey_design=sd,
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.se > 0


# =============================================================================
# Control Group Options
# =============================================================================


class TestControlGroup:
    """Control group options work with RCS."""

    def test_not_yet_treated(self, rc_data):
        result = CallawaySantAnna(
            estimation_method="reg", panel=False, control_group="not_yet_treated"
        ).fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert np.isfinite(result.att)

    def test_never_treated(self, rc_data):
        result = CallawaySantAnna(
            estimation_method="reg", panel=False, control_group="never_treated"
        ).fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert np.isfinite(result.att)


# =============================================================================
# Base Period Options
# =============================================================================


class TestBasePeriod:
    """Base period options work with RCS."""

    def test_universal(self, rc_data):
        result = CallawaySantAnna(
            estimation_method="reg", panel=False, base_period="universal"
        ).fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert np.isfinite(result.att)

    def test_varying(self, rc_data):
        result = CallawaySantAnna(estimation_method="reg", panel=False, base_period="varying").fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert np.isfinite(result.att)


# =============================================================================
# Bootstrap
# =============================================================================


class TestBootstrap:
    """Bootstrap works with RCS."""

    def test_bootstrap_reg(self, rc_data):
        result = CallawaySantAnna(
            estimation_method="reg", panel=False, n_bootstrap=49, seed=42
        ).fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert result.bootstrap_results is not None
        assert np.isfinite(result.att)


# =============================================================================
# Data Generator
# =============================================================================


class TestDataGenerator:
    """Test the RCS data generator."""

    def test_rc_data_structure(self):
        data = generate_staggered_data(n_units=100, n_periods=5, panel=False, seed=99)
        # Each observation should have a unique unit ID
        assert data["unit"].nunique() == len(data)
        # Should have n_units * n_periods rows
        assert len(data) == 100 * 5
        # Each period should have n_units observations
        assert all(data.groupby("period")["unit"].count() == 100)

    def test_panel_data_unchanged(self):
        """panel=True (default) should produce panel data."""
        data = generate_staggered_data(n_units=50, n_periods=4, panel=True, seed=42)
        # Units should repeat across periods
        assert data["unit"].nunique() < len(data)
        assert data["unit"].nunique() == 50


# =============================================================================
# Edge Cases
# =============================================================================


class TestEdgeCases:
    """Edge cases for RCS."""

    def test_empty_cell_nan(self):
        """(g,t) cell with no observations should be NaN, not crash."""
        data = generate_staggered_data(n_units=50, n_periods=4, panel=False, seed=42)
        # This should handle cells with few/no observations gracefully
        result = CallawaySantAnna(estimation_method="reg", panel=False).fit(
            data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        # Should produce at least some finite effects
        finite_effects = [
            v["effect"] for v in result.group_time_effects.values() if np.isfinite(v["effect"])
        ]
        assert len(finite_effects) > 0


# =============================================================================
# Methodology: IF corrections change SE
# =============================================================================


class TestIFCorrections:
    """Verify RCS DR/IPW IF corrections are non-trivial."""

    def test_dr_se_differs_from_reg_rc(self, rc_data_with_covariates):
        """DR and reg should give different SEs in RCS (DR has IF corrections)."""
        r_reg = CallawaySantAnna(estimation_method="reg", panel=False).fit(
            rc_data_with_covariates,
            "outcome",
            "unit",
            "period",
            "first_treat",
            covariates=["x1"],
        )
        r_dr = CallawaySantAnna(estimation_method="dr", panel=False).fit(
            rc_data_with_covariates,
            "outcome",
            "unit",
            "period",
            "first_treat",
            covariates=["x1"],
        )
        # SEs should differ (DR has nuisance IF corrections)
        assert r_reg.se != r_dr.se

    def test_panel_field_on_results(self, rc_data):
        """panel=False should be reflected on CallawaySantAnnaResults."""
        result = CallawaySantAnna(estimation_method="reg", panel=False).fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert result.panel is False

    def test_summary_labels_rcs(self, rc_data):
        """Summary should use 'obs' labels for RCS, not 'units'."""
        result = CallawaySantAnna(estimation_method="reg", panel=False).fit(
            rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        summary = result.summary()
        assert "obs:" in summary
        assert "units:" not in summary.split("\n")[3]  # Treated line


# =============================================================================
# Analytical vs Bootstrap SE convergence (proves IF scaling is correct)
# =============================================================================


class TestAnalyticalBootstrapConvergence:
    """Analytical SE should closely match bootstrap SE — proves IF magnitude is correct."""

    def test_reg_se_matches_bootstrap(self, rc_data_with_covariates):
        """Analytical reg SE should be within 20% of bootstrap SE."""
        r_analytical = CallawaySantAnna(estimation_method="reg", panel=False).fit(
            rc_data_with_covariates,
            "outcome",
            "unit",
            "period",
            "first_treat",
            covariates=["x1"],
        )
        r_bootstrap = CallawaySantAnna(
            estimation_method="reg", panel=False, n_bootstrap=499, seed=42
        ).fit(
            rc_data_with_covariates,
            "outcome",
            "unit",
            "period",
            "first_treat",
            covariates=["x1"],
        )
        # ATTs should match (bootstrap doesn't change point estimate)
        np.testing.assert_allclose(r_analytical.att, r_bootstrap.att, atol=1e-10)
        # SEs should be within 10% (proves IF scaling is correct)
        ratio = r_analytical.se / r_bootstrap.se
        assert 0.9 < ratio < 1.1, (
            f"Analytical/bootstrap SE ratio {ratio:.3f} outside [0.9, 1.1] — "
            f"analytical={r_analytical.se:.4f}, bootstrap={r_bootstrap.se:.4f}"
        )


# =============================================================================
# Unequal Cohort Counts Across Periods
# =============================================================================


class TestUnequalCohortCounts:
    """Tests with n_gt != n_gs — catches normalizer/weight bugs."""

    @pytest.fixture
    def unequal_rc_data(self):
        """RCS data where cohort sizes differ across periods."""
        rng = np.random.default_rng(77)
        records = []
        # 4 periods, cohort g=2 treated at period 2
        for period in range(4):
            # Vary n_per_period so cohort counts differ across periods
            n_per_period = 100 + period * 30  # 100, 130, 160, 190
            for i in range(n_per_period):
                # ~30% treated (cohort 2), ~70% never-treated
                ft = 2 if rng.random() < 0.3 else 0
                treated = (ft > 0) and (period >= ft)
                y = rng.normal(0, 1) + (2.0 if treated else 0.0)
                records.append(
                    {
                        "unit": f"u{period}_{i}",
                        "period": period,
                        "outcome": y,
                        "first_treat": ft,
                    }
                )
        import pandas as pd

        return pd.DataFrame(records)

    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    def test_finite_results_unequal(self, unequal_rc_data, method):
        result = CallawaySantAnna(estimation_method=method, panel=False).fit(
            unequal_rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)
        assert result.se > 0

    def test_dr_covariates_unequal(self, unequal_rc_data):
        """DR with covariates under unequal cohort counts."""
        rng = np.random.default_rng(77)
        unequal_rc_data["x1"] = rng.normal(0, 1, len(unequal_rc_data))
        result = CallawaySantAnna(estimation_method="dr", panel=False).fit(
            unequal_rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
            covariates=["x1"],
        )
        assert np.isfinite(result.att)
        assert np.isfinite(result.se)

    def test_bootstrap_unequal(self, unequal_rc_data):
        """Bootstrap with unequal cohort counts."""
        result = CallawaySantAnna(
            estimation_method="reg", panel=False, n_bootstrap=49, seed=42
        ).fit(
            unequal_rc_data,
            "outcome",
            "unit",
            "period",
            "first_treat",
        )
        assert result.bootstrap_results is not None
        assert np.isfinite(result.att)


# =============================================================================
# A group with a single observation
# =============================================================================


def _single_obs_warnings(caught):
    return [w for w in caught if "has a single observation" in str(w.message)]


class TestSingletonGroup:
    """A treated or comparison group of one observation withholds inference.

    Each of the four groups of an RC cell (treated/comparison at the base
    period and at t) enters the influence function as ``(y - mean) / n``,
    which is identically 0 when the group has one observation: its sampling
    variance would drop out of every SE. The cell keeps its point estimate;
    its inference, and that of every aggregate over it, is NaN, with a
    warning.
    """

    @staticmethod
    def _two_period(missing_outcomes):
        """Cohort 2 and never-treated, periods 1-2; the never-treated group at
        period 2 has one observed outcome (the other 99 rows are absent, or
        present with a missing outcome: the IC-03 route)."""
        rng = np.random.default_rng(0)
        rows = []
        for g in (0, 2):
            for t in (1, 2):
                for k in range(100):
                    y = rng.normal()
                    if g == 0 and t == 2 and k > 0:
                        if not missing_outcomes:
                            continue
                        y = np.nan
                    rows.append(dict(unit=len(rows), period=t, first_treat=g, y=y))
        return pd.DataFrame(rows)

    @staticmethod
    def _three_period(keep=1, panel=False, seed=1):
        """Cohorts 2 and 3 plus never-treated, periods 1-3, 60 rows per group and
        period; cohort 2 keeps ``keep`` rows at period 3, so only (2, 3) has a
        small group. ``panel=True`` gives a panel with cohort 2 unbalanced."""
        rng = np.random.default_rng(seed)
        rows = []
        if panel:
            for u in range(180):
                g = (0, 2, 3)[u // 60]
                for t in (1, 2, 3):
                    if g == 2 and t == 3 and u >= 60 + keep:
                        continue
                    y = 0.2 * t + 1.5 * (g > 0 and t >= g) + rng.normal()
                    rows.append(dict(unit=u, period=t, first_treat=g, y=y))
            return pd.DataFrame(rows)
        for g in (0, 2, 3):
            for t in (1, 2, 3):
                for _ in range(keep if (g == 2 and t == 3) else 60):
                    y = 0.2 * t + 1.5 * (g > 0 and t >= g) + rng.normal()
                    i = len(rows)
                    rows.append(
                        dict(unit=i, period=t, first_treat=g, y=y, x=rng.normal(), cl=i % 10)
                    )
        return pd.DataFrame(rows)

    @staticmethod
    def _fit(est, data, **kw):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(data, "y", "unit", "period", "first_treat", **kw)
            es = res.aggregate("event_study")
            grp = res.aggregate("group")
        return res, es, grp, caught

    def test_flagged_cell_keeps_its_cohorts_reference(self):
        # A point estimate with a NaN SE is an estimate: under the universal
        # base the cohort keeps its reference cell (2, 1).
        data = self._two_period(missing_outcomes=False)
        est = CallawaySantAnna(panel=False, base_period="universal")
        res, _, _, caught = self._fit(est, data)
        cell = res.group_time_effects[(2, 2)]
        assert np.isfinite(cell["effect"]) and np.isnan(cell["se"])
        assert res.group_time_effects[(2, 1)].get("is_reference") is True
        assert not [w for w in caught if "reference cell (att = 0) is left out" in str(w.message)]

    @pytest.mark.parametrize("missing_outcomes", [False, True])
    def test_single_comparison_observation(self, missing_outcomes):
        data = self._two_period(missing_outcomes)
        res, es, _, caught = self._fit(CallawaySantAnna(panel=False), data)
        obs = data.dropna(subset=["y"])

        def mean(g, t):
            return obs.loc[(obs.first_treat == g) & (obs.period == t), "y"].mean()

        cell = res.group_time_effects[(2, 2)]
        assert cell["effect"] == pytest.approx(
            (mean(2, 2) - mean(2, 1)) - (mean(0, 2) - mean(0, 1))
        )
        assert np.isnan(cell["se"])
        assert_nan_inference({k: cell[k] for k in ("se", "t_stat", "p_value", "conf_int")})
        assert np.isfinite(res.att) and np.isnan(res.se)
        assert np.isnan(res.p_value) and np.all(np.isnan(res.conf_int))
        e0 = list(es.event_time).index(0)
        assert np.isfinite(es.att[e0]) and np.isnan(es.se[e0]) and np.isnan(es.p_value[e0])
        msgs = _single_obs_warnings(caught)
        assert len(msgs) == 1 and "(2, 2)" in str(msgs[0].message)

    @pytest.mark.parametrize(
        "lane",
        ["plain", "cluster", "unbalanced_panel", "bootstrap"],
    )
    def test_exposure_is_limited_to_aggregates_over_the_cell(self, lane):
        if lane == "unbalanced_panel":
            est = CallawaySantAnna(allow_unbalanced_panel=True)
            data = self._three_period(panel=True)
        else:
            kw = {"cluster": "cl"} if lane == "cluster" else {}
            if lane == "bootstrap":
                kw = {"n_bootstrap": 99, "seed": 0}
            est = CallawaySantAnna(panel=False, **kw)
            data = self._three_period()
        res, es, grp, caught = self._fit(est, data)
        assert np.isfinite(res.group_time_effects[(2, 3)]["effect"])
        assert np.isnan(res.group_time_effects[(2, 3)]["se"])
        assert np.isnan(res.se)
        e = list(es.event_time)
        assert np.isnan(es.se[e.index(1)]) and np.isfinite(es.att[e.index(1)])
        assert np.isfinite(es.se[e.index(0)]) and np.isfinite(es.se[e.index(-1)])
        g = list(grp.label)
        assert np.isnan(grp.se[g.index(2)]) and np.isfinite(grp.se[g.index(3)])
        # A horizon with withheld inference is left out of the VCV, as the
        # bootstrap and jackknife VCVs leave out a horizon with a NaN SE.
        assert list(es.vcov_index) == [-1, 0]
        assert np.all(np.isfinite(es.vcov))
        assert len(_single_obs_warnings(caught)) == 1

    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    def test_covariates(self, method):
        data = self._three_period()
        res, es, _, caught = self._fit(
            CallawaySantAnna(panel=False, estimation_method=method), data, covariates=["x"]
        )
        cell = res.group_time_effects[(2, 3)]
        if method == "dr":
            # The locally efficient DR fits an outcome regression on the treated
            # groups too, which one observation cannot identify: the cell is
            # not estimable (skipped, with the consolidated skip warning).
            assert np.isnan(cell["effect"])
            assert cell["skip_reason"] == "non_finite_regression"
            assert any("could not be estimated" in str(w.message) for w in caught)
            assert np.isfinite(res.se)
            return
        assert np.isfinite(cell["effect"]) and np.isnan(cell["se"])
        assert np.isnan(res.se)
        assert np.isnan(es.se[list(es.event_time).index(1)])
        assert len(_single_obs_warnings(caught)) == 1

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize("rank_deficient_action", ["warn", "error"])
    def test_zero_weight_rows_do_not_identify_a_regression(self, method, rank_deficient_action):
        # A regression group (the treated group at t for "dr", the comparison
        # group at t for "reg") with one positive-weight observation cannot
        # identify a one-covariate regression. Padding it with a row outside
        # the survey domain must not change that: the cell is skipped either
        # way, under every rank_deficient_action, and the aggregates match.
        data = self._three_period(keep=1 if method == "dr" else 60)
        group = (data.period == 3) & (data.first_treat == (2 if method == "dr" else 0))
        if method == "reg":
            data = data[~group | (data.index == data.index[group][0])].reset_index(drop=True)
            group = (data.period == 3) & (data.first_treat == 0)
        pad = data[group].iloc[[0]].assign(y=5.0, x=3.0)
        padded = pd.concat([data, pad], ignore_index=True)
        padded["unit"] = np.arange(len(padded))
        fits = []
        for df, n_out in ((data, 0), (padded, 1)):
            df = df.assign(w=1.0)
            keep = np.ones(len(df), dtype=bool)
            keep[len(df) - n_out :] = False
            design, sub = SurveyDesign(weights="w").subpopulation(df, keep)
            est = CallawaySantAnna(
                panel=False, estimation_method=method, rank_deficient_action=rank_deficient_action
            )
            res, _, _, _ = self._fit(est, sub, covariates=["x"], survey_design=design)
            fits.append(res)
        for res in fits:
            cell = res.group_time_effects[(2, 3)]
            assert np.isnan(cell["effect"])
            assert cell["skip_reason"] == "non_finite_regression"
        assert fits[1].att == pytest.approx(fits[0].att, rel=1e-10)

    def test_two_observations_are_not_flagged(self):
        res, es, _, caught = self._fit(CallawaySantAnna(panel=False), self._three_period(keep=2))
        assert np.isfinite(res.group_time_effects[(2, 3)]["se"])
        assert np.isfinite(res.se)
        assert 1 in list(es.vcov_index)
        assert not _single_obs_warnings(caught)

    def test_survey_counts_positive_weight_observations(self):
        # Two rows at (2, 3), one outside the domain: one positive-weight
        # observation, so the cell is flagged.
        data = self._three_period(keep=2).assign(w=1.0)
        keep = np.ones(len(data), dtype=bool)
        keep[np.flatnonzero((data.first_treat == 2) & (data.period == 3))[0]] = False
        design, sub = SurveyDesign(weights="w").subpopulation(data, keep)
        res, es, _, caught = self._fit(CallawaySantAnna(panel=False), sub, survey_design=design)
        assert np.isfinite(res.group_time_effects[(2, 3)]["effect"])
        assert np.isnan(res.group_time_effects[(2, 3)]["se"])
        assert np.isnan(res.se)
        assert len(_single_obs_warnings(caught)) == 1

    @pytest.mark.parametrize("keep", [1, 2])
    def test_jackknife_inference_stands_without_the_warning(self, keep):
        # The jackknife builds its SEs from refits, not from the influence
        # function. With keep=2 (rows in clusters 0 and 1) deleting either
        # cluster leaves a group of one in that refit, whose warning concerns
        # only the refit's analytical variance and is not relayed.
        data = self._three_period(keep=keep)
        res, es, _, caught = self._fit(
            CallawaySantAnna(panel=False, cluster="cl", vcov_type="jackknife"), data
        )
        assert not _single_obs_warnings(caught)
        assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
        assert np.isfinite(es.se[list(es.event_time).index(0)])
        se_23 = res.group_time_effects[(2, 3)]["se"]
        if keep == 1:
            # Deleting the singleton's cluster leaves the cell unestimated in
            # that replicate (rule (c)).
            assert np.isnan(se_23)
        else:
            assert np.isfinite(se_23)
