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


@pytest.mark.parametrize("route", ["panel=False", "allow_unbalanced_panel=True"])
def test_stationarity_warning_names_groups_and_covariates(rc_data, route):
    """Sant'Anna & Zhao (2020) Assumption 1(b): the joint distribution of (D, X) is
    invariant to T. Outcomes are not restricted, so the warning must not name them."""
    if route == "panel=False":
        est, data = CallawaySantAnna(panel=False), rc_data
    else:
        est = CallawaySantAnna(allow_unbalanced_panel=True)
        data = generate_staggered_data(n_units=60, n_periods=5, seed=1).drop(index=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        est.fit(data, outcome="outcome", unit="unit", time="period", first_treat="first_treat")
    messages = [str(w.message) for w in caught if "(G, X)" in str(w.message)]
    assert len(messages) == 1
    assert "joint population distribution of treatment groups and covariates" in messages[0]
    assert "the same in every period" in messages[0]
    assert "(Y, X, G)" not in messages[0]
    assert "the fit does not test" in messages[0].lower()
    assert "data-checkable" not in messages[0]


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


def _lone_warnings(caught):
    return [w for w in caught if "do not show how that side varies" in str(w.message)]


class TestSingletonGroup:
    """A treated or comparison group of one observation withholds inference.

    Each of the four groups of an RC cell (treated/comparison at the base
    period and at t) enters the influence function as ``(y - mean) / n``,
    which is identically 0 when the group has one observation: its sampling
    variance would drop out of every SE. The cell keeps its point estimate;
    its inference is NaN, with a warning. A comparison group of one withholds
    every aggregate over the cell too; a treated group of one only those
    without a cell that has two or more treated observations in both groups.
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
        assert np.isfinite(res.se)  # the other cells have many treated observations
        e = list(es.event_time)
        assert np.isnan(es.se[e.index(1)]) and np.isfinite(es.att[e.index(1)])
        assert np.isfinite(es.se[e.index(0)]) and np.isfinite(es.se[e.index(-1)])
        g = list(grp.label)
        assert np.isfinite(grp.se[g.index(2)]) and np.isfinite(grp.se[g.index(3)])
        # A horizon with withheld inference is left out of the VCV, as the
        # bootstrap and jackknife VCVs leave out a horizon with a NaN SE.
        assert list(es.vcov_index) == [-1, 0]
        assert np.all(np.isfinite(es.vcov))
        assert "ATT(g=2, t=3) rests on a single" in str(_lone_warnings(caught)[0].message)
        assert not _single_obs_warnings(caught)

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
        assert np.isfinite(res.se)
        assert np.isnan(es.se[list(es.event_time).index(1)])
        assert _lone_warnings(caught) and not _single_obs_warnings(caught)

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
        assert np.isfinite(res.se) and np.isnan(es.se[list(es.event_time).index(1)])
        assert _lone_warnings(caught) and not _single_obs_warnings(caught)

    def test_replicate_weights_name_the_treated_singleton(self):
        # Replicate weights keep the strict rule, so the warning covers the treated side too.
        data = self._three_period().assign(w=1.0)
        reps = [f"r{r}" for r in range(10)]
        for r, name in enumerate(reps):
            data[name] = np.where(np.arange(len(data)) % 10 == r, 0.0, 10 / 9)
        design = SurveyDesign(weights="w", replicate_weights=reps, replicate_method="JK1")
        res, _, _, caught = self._fit(CallawaySantAnna(panel=False), data, survey_design=design)
        assert np.isfinite(res.att) and np.isnan(res.se)
        assert np.isnan(res.group_time_effects[(2, 3)]["se"])
        told = _single_obs_warnings(caught)
        assert len(told) == 1 and "(2, 3)" in str(told[0].message)
        assert "one of these groups has a single observation" in str(told[0].message)
        assert not _lone_warnings(caught)

    @pytest.mark.parametrize("keep,method", [(1, "dr"), (2, "dr"), (3, "dr-x")])
    def test_jackknife_inference_stands_without_the_warning(self, keep, method):
        # The jackknife builds its SEs from refits, not from the influence
        # function. With keep=2 (rows in clusters 0 and 1) deleting either
        # cluster leaves a group of one in that refit, whose warning concerns
        # only the refit's analytical variance and is not relayed. With keep=3
        # and a covariate under "dr", deleting a cluster leaves 2 treated rows
        # for a 2-parameter treated regression: an exact fit in that refit,
        # whose warning is not relayed either.
        data = self._three_period(keep=keep)
        kw = {"covariates": ["x"]} if method == "dr-x" else {}
        res, es, _, caught = self._fit(
            CallawaySantAnna(
                panel=False, cluster="cl", vcov_type="jackknife", estimation_method="dr"
            ),
            data,
            **kw,
        )
        assert not _single_obs_warnings(caught) and not _lone_warnings(caught)
        assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
        assert np.isfinite(es.se[list(es.event_time).index(0)])
        se_23 = res.group_time_effects[(2, 3)]["se"]
        if keep == 1:
            # Deleting the singleton's cluster leaves the cell unestimated in
            # that replicate (rule (c)).
            assert np.isnan(se_23)
        else:
            assert np.isfinite(se_23)


# =============================================================================
# An outcome regression that fits one of its rows exactly
# =============================================================================


def _inference(obj):
    return {k: obj[k] for k in ("se", "t_stat", "p_value", "conf_int")}


class TestExactlyFittedRegression:
    """A regression row at leverage 1 withholds inference, like a singleton.

    An outcome regression (on the comparison groups for "reg"; on all four
    groups for "dr") that fits one of its rows exactly forces that row's
    residual to zero, so its share of the sampling variance drops out of the
    influence function. The cell keeps its point estimate; its inference, and
    that of every aggregate over it, is NaN, with the single-observation warning.
    """

    @staticmethod
    def _two_period(where="t", missing=True, panel=False, seed=0):
        """Cohort 2 (100 rows per period) and never-treated, periods 1-2. The
        never-treated group at period 2 (``where="t"``) or at period 1
        (``where="base"``) has two observed rows, at x = -1 and +1, plus a third
        row at x = 0 whose outcome is missing (``missing=True``) or which is
        absent. The other never-treated group has 100 rows. ``panel=True`` gives
        one unit per never-treated row at the full period, observed at the sparse
        period only for the two rows (time-invariant x)."""
        rng = np.random.default_rng(seed)
        sparse = 2 if where == "t" else 1
        rows = []
        for t in (1, 2):
            for k in range(100):
                x = rng.normal()
                rows.append(
                    dict(
                        unit=f"tr{k}" if panel else len(rows),
                        period=t,
                        first_treat=2,
                        y=0.3 * x + 2.0 * (t == 2) + rng.normal(),
                        x=x,
                    )
                )
        full = 3 - sparse
        if panel:
            for k in range(100):
                x = (-1.0, 1.0)[k] if k < 2 else rng.normal()
                rows.append(
                    dict(unit=f"c{k}", period=full, first_treat=0, y=0.3 * x + rng.normal(), x=x)
                )
                if k < 2:
                    rows.append(
                        dict(
                            unit=f"c{k}",
                            period=sparse,
                            first_treat=0,
                            y=0.3 * x + rng.normal(),
                            x=x,
                        )
                    )
            return pd.DataFrame(rows)
        for _ in range(100):
            x = rng.normal()
            rows.append(
                dict(unit=len(rows), period=full, first_treat=0, y=0.3 * x + rng.normal(), x=x)
            )
        for x in (-1.0, 1.0):
            rows.append(
                dict(unit=len(rows), period=sparse, first_treat=0, y=0.3 * x + rng.normal(), x=x)
            )
        if missing:
            rows.append(dict(unit=len(rows), period=sparse, first_treat=0, y=np.nan, x=0.0))
        return pd.DataFrame(rows)

    _fit = staticmethod(TestSingletonGroup._fit)
    _three_period = staticmethod(TestSingletonGroup._three_period)

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_exactly_fitted_comparison_regression(self, method, n_bootstrap):
        est = CallawaySantAnna(
            panel=False, estimation_method=method, n_bootstrap=n_bootstrap, seed=0
        )
        res, es, _, caught = self._fit(est, self._two_period(), covariates=["x"])
        ref, _, _, _ = self._fit(est, self._two_period(missing=False), covariates=["x"])
        cell = res.group_time_effects[(2, 2)]
        assert np.isfinite(cell["effect"])
        assert cell["effect"] == pytest.approx(ref.group_time_effects[(2, 2)]["effect"], rel=1e-12)
        assert_nan_inference(_inference(cell))
        assert_nan_inference(
            {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
        )
        e0 = list(es.event_time).index(0)
        assert np.isnan(es.se[e0]) and np.isnan(es.p_value[e0])
        msgs = _single_obs_warnings(caught)
        assert len(msgs) == 1 and "(2, 2)" in str(msgs[0].message)
        assert "(leverage 1)" in str(msgs[0].message)

    def test_exactly_fitted_base_period_group(self):
        data = self._two_period(where="base")
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, estimation_method="reg"), data, covariates=["x"]
        )
        cell = res.group_time_effects[(2, 2)]
        assert np.isfinite(cell["effect"]) and np.isnan(cell["se"])
        assert len(_single_obs_warnings(caught)) == 1

    def test_unbalanced_panel_route(self):
        data = self._two_period(panel=True)
        res, _, _, caught = self._fit(
            CallawaySantAnna(allow_unbalanced_panel=True, estimation_method="reg"),
            data,
            covariates=["x"],
        )
        cell = res.group_time_effects[(2, 2)]
        assert np.isfinite(cell["effect"]) and np.isnan(cell["se"])
        assert len(_single_obs_warnings(caught)) == 1

    def test_spread_regression_is_not_flagged(self):
        # Three rows at x = -1, 0, 1: the largest leverage is 5/6.
        data = self._two_period()
        data.loc[data.y.isna(), "y"] = 0.1
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, estimation_method="reg"), data, covariates=["x"]
        )
        assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
        assert not _single_obs_warnings(caught)

    def test_collinear_column_is_measured_on_kept_columns(self):
        # x2 = 2 x: the solve drops one of the two columns, and on the kept
        # columns the three rows (x = -1, 0, 1) are not fitted exactly.
        data = self._two_period()
        data.loc[data.y.isna(), "y"] = 0.1
        data["x2"] = 2.0 * data["x"]
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, estimation_method="reg"), data, covariates=["x", "x2"]
        )
        assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
        assert not _single_obs_warnings(caught)

    @pytest.mark.parametrize("zero_weight", [True, False])
    def test_survey_weight_zero_row_does_not_count(self, zero_weight):
        # Three rows at x = -1, 0, 1. With the x = 0 row outside the survey
        # domain (weight 0), the two positive-weight rows fit two parameters
        # exactly; with all three in the domain they do not.
        data = self._two_period()
        data.loc[data.y.isna(), "y"] = 0.1
        data["w"] = 1.0
        keep = np.ones(len(data), dtype=bool)
        if zero_weight:
            keep[len(data) - 1] = False
        design, sub = SurveyDesign(weights="w").subpopulation(data, keep)
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, estimation_method="reg"),
            sub,
            covariates=["x"],
            survey_design=design,
        )
        se = res.group_time_effects[(2, 2)]["se"]
        if zero_weight:
            assert np.isnan(se) and len(_single_obs_warnings(caught)) == 1
        else:
            assert np.isfinite(se) and not _single_obs_warnings(caught)

    def test_single_row_with_its_own_covariate_profile(self):
        # One period-3 never-treated row has d = 1, every other row d = 0: the
        # period-3 comparison regression fits that row exactly (in the period-1
        # and period-2 groups d is all zero and the solve drops it).
        data = self._three_period(keep=60)
        data["d"] = 0.0
        data.loc[data.index[(data.first_treat == 0) & (data.period == 3)][0], "d"] = 1.0
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, estimation_method="reg"), data, covariates=["d"]
        )
        for cell in ((2, 3), (3, 3)):
            eff = res.group_time_effects[cell]
            assert np.isfinite(eff["effect"]) and np.isnan(eff["se"])
        assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
        msgs = _single_obs_warnings(caught)
        assert len(msgs) == 1
        assert "(2, 3)" in str(msgs[0].message) and "(3, 3)" in str(msgs[0].message)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_treated_group_fitted_exactly_flags_dr_only(self, method):
        # Cohort 2 keeps 2 rows at period 3: "dr" fits a 2-parameter treated
        # regression on them exactly; "reg" fits no treated regression.
        data = self._three_period(keep=2)
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, estimation_method=method), data, covariates=["x"]
        )
        cell = res.group_time_effects[(2, 3)]
        assert np.isfinite(cell["effect"])
        if method == "dr":
            assert np.isnan(cell["se"]) and len(_single_obs_warnings(caught)) == 1
        else:
            assert np.isfinite(cell["se"]) and not _single_obs_warnings(caught)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_dr_treated_base_period_group(self, method):
        # Cohort 2 keeps 2 rows at period 1, the base of both its post cells.
        data = self._three_period(keep=60)
        base = data.index[(data.first_treat == 2) & (data.period == 1)]
        data = data.drop(base[2:]).reset_index(drop=True)
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, estimation_method=method), data, covariates=["x"]
        )
        for cell in ((2, 2), (2, 3)):
            eff = res.group_time_effects[cell]
            assert np.isfinite(eff["effect"])
            assert np.isnan(eff["se"]) if method == "dr" else np.isfinite(eff["se"])
        assert len(_single_obs_warnings(caught)) == (1 if method == "dr" else 0)


# =============================================================================
# A group whose variance sits in one cluster
# =============================================================================


def _cluster_wave(variant="missing", n_ctrl_t=100):
    """Cohort 2 and never-treated, periods 1-2, every row its own PSU except the
    never-treated rows at period 2, which sit in PSU "A". ``variant``: "missing"
    adds a never-treated period-2 row in PSU "B" with a missing outcome (IC-03),
    "absent" leaves it out, "two" moves half of the period-2 never-treated rows
    to PSU "B" (and "zero" adds the B row with an observed outcome, for the
    weight tests)."""
    rng = np.random.default_rng(0)
    rows = []
    for t, level in ((1, 0.0), (2, 2.0)):
        for k in range(100):
            y = level + (0.1 if k % 2 else -0.1) + 0.1 * rng.normal()
            rows.append(dict(period=t, first_treat=2, y=y, psu=f"p{len(rows)}"))
    for _ in range(100):
        rows.append(dict(period=1, first_treat=0, y=0.1 * rng.normal(), psu=f"p{len(rows)}"))
    for k in range(n_ctrl_t):
        psu = "B" if (variant == "two" and k % 2) else "A"
        rows.append(dict(period=2, first_treat=0, y=0.1 * rng.normal(), psu=psu))
    if variant == "missing":
        rows.append(dict(period=2, first_treat=0, y=np.nan, psu="B"))
    elif variant == "zero":
        rows.append(dict(period=2, first_treat=0, y=0.1 * rng.normal(), psu="B"))
    df = pd.DataFrame(rows)
    df["unit"] = np.arange(len(df))
    df["w"] = 1.0
    return df


def _absorbed(n_clusters=2, with_z=False, seed=0):
    """Cohort 2 and never-treated, periods 1-2, every row its own PSU except the
    never-treated rows at period 2: 50 per cluster, with ``x`` constant within a
    cluster (-1, 1, or -1, 0, 1 for three clusters) and a per-cluster shock."""
    rng = np.random.default_rng(seed)
    levels = (-1.0, 1.0) if n_clusters == 2 else (-1.0, 0.0, 1.0)
    rows = []
    for t in (1, 2):
        for _ in range(100):
            x = rng.choice(levels)
            y = x + 2.0 * (t == 2) + 0.1 * rng.normal()
            rows.append(dict(period=t, first_treat=2, x=x, y=y, psu=f"p{len(rows)}"))
    for _ in range(100):
        x = rng.choice(levels)
        rows.append(
            dict(period=1, first_treat=0, x=x, y=x + 0.1 * rng.normal(), psu=f"p{len(rows)}")
        )
    for j, x in enumerate(levels):
        shock = rng.normal()
        for _ in range(50):
            y = x + shock + 0.1 * rng.normal()
            rows.append(dict(period=2, first_treat=0, x=x, y=y, psu=f"C{j}"))
    df = pd.DataFrame(rows)
    df["unit"] = np.arange(len(df))
    df["z"] = rng.normal(size=len(df))
    return df


def _variance_warnings(caught):
    return [w for w in caught if "so its sampling variance cannot be estimated" in str(w.message)]


class TestSingleClusterGroup:
    """A group whose variance sits in one cluster withholds inference.

    A sampling unit is a PSU (``cluster=`` or ``SurveyDesign(psu=...)``), or a
    row without one. A treated or comparison group whose positive-weight rows
    all sit in one PSU, or whose covariate adjustment (outcome regression or
    propensity correction) absorbs variation confined to one PSU (leverage 1 of the PSU: its indicator in the fit's column space),
    loses that PSU's common shock from every residual and score. The cell keeps
    its point estimate; its analytical and bootstrap inference, and that of every
    aggregate over it, is NaN, with a warning. A treated group in one PSU withholds
    only the aggregates without a cell that has two or more treated PSUs.
    """

    _fit = staticmethod(TestSingletonGroup._fit)

    @staticmethod
    def _assert_flagged(res, cell=(2, 2)):
        eff = res.group_time_effects[cell]
        assert np.isfinite(eff["effect"])
        assert np.isnan(eff["se"])
        assert_nan_inference(_inference(eff))

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_comparison_wave_in_one_cluster(self, n_bootstrap):
        est = CallawaySantAnna(panel=False, cluster="psu", n_bootstrap=n_bootstrap, seed=0)
        res, es, grp, caught = self._fit(est, _cluster_wave("missing"))
        ref, _, _, _ = self._fit(est, _cluster_wave("absent"))
        cell = res.group_time_effects[(2, 2)]
        assert cell["effect"] == pytest.approx(ref.group_time_effects[(2, 2)]["effect"], rel=1e-12)
        assert cell["effect"] == pytest.approx(2.0, abs=0.1)
        self._assert_flagged(res)
        assert np.isnan(res.se)
        assert_nan_inference(
            {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
        )
        assert np.isnan(grp.se[list(grp.label).index(2)])
        e0 = list(es.event_time).index(0)
        assert np.isnan(es.se[e0]) and np.isnan(es.p_value[e0])
        assert es.vcov is None
        msgs = _variance_warnings(caught)
        assert len(msgs) == 1
        assert "(2, 2)" in str(msgs[0].message) and "one cluster (PSU)" in str(msgs[0].message)

    def test_treated_wave_in_one_cluster(self):
        # Cohort 2's period-1 rows (the base of its post cells) all in one
        # cluster: its cells are flagged, cohort 3's are not.
        data = TestSingletonGroup._three_period(keep=60)
        data.loc[(data.first_treat == 2) & (data.period == 1), "cl"] = 99
        res, es, grp, caught = self._fit(CallawaySantAnna(panel=False, cluster="cl"), data)
        for cell in ((2, 2), (2, 3)):
            self._assert_flagged(res, cell)
        assert np.isfinite(res.group_time_effects[(3, 3)]["se"])
        g = list(grp.label)
        assert np.isnan(grp.se[g.index(2)]) and np.isfinite(grp.se[g.index(3)])
        assert np.isfinite(res.se)
        assert list(es.vcov_index) == [-1, 0]  # both of cohort 3; event time 1 is cohort 2 alone
        assert np.all(np.isfinite(es.vcov))
        assert "a single cluster (PSU)" in str(_lone_warnings(caught)[0].message)
        assert not _variance_warnings(caught)

    def test_explicit_survey_psu_absent_row(self):
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False),
            _cluster_wave("absent"),
            survey_design=SurveyDesign(psu="psu"),
        )
        self._assert_flagged(res)
        assert len(_variance_warnings(caught)) == 1

    def test_two_clusters_not_flagged(self):
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, cluster="psu"), _cluster_wave("two")
        )
        assert np.isfinite(res.group_time_effects[(2, 2)]["se"]) and np.isfinite(res.se)
        assert not _variance_warnings(caught)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize(
        "n_clusters,with_z,flagged", [(2, False, True), (2, True, True), (3, False, False)]
    )
    def test_absorbed_cluster_regression(self, method, n_clusters, with_z, flagged):
        covs = ["x", "z"] if with_z else ["x"]
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, cluster="psu", estimation_method=method),
            _absorbed(n_clusters, with_z),
            covariates=covs,
        )
        if flagged:
            self._assert_flagged(res)
            assert len(_variance_warnings(caught)) == 1
        else:
            assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
            assert not _variance_warnings(caught)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_dr_treated_cluster_absorbed(self, method):
        # Cohort 2's period-1 rows in two clusters with x constant in each: the
        # "dr" treated regression absorbs both clusters' levels; "reg" fits no
        # treated regression, and the treated group spans two clusters.
        rng = np.random.default_rng(3)
        rows = []
        for t in (1, 2):
            for g in (0, 2):
                for k in range(100):
                    if g == 2 and t == 1:
                        x, psu = (-1.0, "T1") if k < 50 else (1.0, "T2")
                    else:
                        x, psu = rng.normal(), f"p{len(rows)}"
                    y = x + 2.0 * (g == 2 and t == 2) + rng.normal()
                    rows.append(dict(period=t, first_treat=g, x=x, y=y, psu=psu))
        data = pd.DataFrame(rows).assign(unit=lambda d: np.arange(len(d)))
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, cluster="psu", estimation_method=method),
            data,
            covariates=["x"],
        )
        if method == "dr":
            self._assert_flagged(res)
            (told,) = _variance_warnings(caught)
            assert "Found in: the treated group of cohort 2 at period 1 (leverage 1)." in str(
                told.message
            )
        else:
            assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
            assert not _variance_warnings(caught)

    @pytest.mark.parametrize("n_clusters,flagged", [(2, True), (3, False)])
    def test_ipw_cluster_level_covariate(self, n_clusters, flagged):
        # Under ipw the comparison-design leverage check is a conservative
        # proxy for what the propensity correction absorbs (REGISTRY): with x
        # constant within each of two comparison clusters the cell is withheld.
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, cluster="psu", estimation_method="ipw"),
            _absorbed(n_clusters),
            covariates=["x"],
        )
        if flagged:
            self._assert_flagged(res)
            assert len(_variance_warnings(caught)) == 1
        else:
            assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
            assert not _variance_warnings(caught)

    def test_ipw_unconditional_fallback_not_flagged(self, monkeypatch):
        # Two positive-weight rows per group and wave, and a dummy that tells the
        # two apart: when the pooled logit fails, pscore_fallback="unconditional"
        # drops the covariates, so the comparison designs' leverage (1) is
        # irrelevant and the cell matches the fit without covariates.

        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("no solution")

        monkeypatch.setattr("diff_diff.staggered.solve_logit", fail)
        rows = []
        uid = 0
        for t in (1, 2):
            for g in (2, 0):
                for j in range(2):
                    d = [j] + [0] * 6
                    y = float(uid % 3) + (3.0 if g and t == 2 else 0.0) + 0.5 * j
                    rows.append(
                        dict(unit=uid, period=t, first_treat=g, w=1.0, y=y)
                        | {f"d{i}": d[i] for i in range(7)}
                    )
                    uid += 1
        rows.append(
            dict(unit=uid, period=2, first_treat=0, w=0.0, y=9.0) | {f"d{i}": 1 for i in range(7)}
        )
        data = pd.DataFrame(rows)
        design = SurveyDesign(weights="w")
        kw = dict(outcome="y", unit="unit", time="period", first_treat="first_treat")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = CallawaySantAnna(
                panel=False, estimation_method="ipw", pscore_fallback="unconditional"
            ).fit(data, covariates=[f"d{i}" for i in range(7)], survey_design=design, **kw)
        assert any("Falling back to unconditional propensity" in str(w.message) for w in caught)
        assert not _variance_warnings(caught)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plain = CallawaySantAnna(panel=False, estimation_method="ipw").fit(
                data, survey_design=design, **kw
            )
        cell, ref = res.group_time_effects[(2, 2)], plain.group_time_effects[(2, 2)]
        assert cell["effect"] == pytest.approx(ref["effect"], rel=1e-12)
        assert np.isfinite(cell["se"]) and cell["se"] == pytest.approx(ref["se"], rel=1e-12)

    @pytest.mark.parametrize("design", ["certainty_psu", "certainty_no_psu", "census_fpc"])
    @pytest.mark.parametrize("zero_variance", [True, False])
    def test_known_zero_stratum_exempt(self, design, zero_variance):
        # The flagged group sits in a stratum of zero design variance: exempt.
        # Without the certainty or census declaration it is flagged.
        if design == "census_fpc":
            data = _cluster_wave("absent")
            sc = (data.psu == "A") | ((data.first_treat == 0) & (data.period == 1))
            pre = sc & (data.psu != "A")
            data.loc[pre[pre].index[:50], "psu"] = "B"
            sc = data.psu.isin(["A", "B"])
            data["st"] = np.where(sc, "SC", "S")
            data["fpc"] = np.where(sc, 2.0, 1e6)
            kw = dict(psu="psu", strata="st")
            if zero_variance:
                kw["fpc"] = "fpc"
        else:
            data = _cluster_wave("absent", n_ctrl_t=1 if design == "certainty_no_psu" else 100)
            data["st"] = np.where(data.psu == "A", "SA", "S")
            kw = dict(strata="st")
            if design == "certainty_psu":
                kw["psu"] = "psu"
            if zero_variance:
                kw["lonely_psu"] = "certainty"
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False), data, survey_design=SurveyDesign(**kw)
        )
        if zero_variance:
            assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
            assert not _variance_warnings(caught)
        else:
            self._assert_flagged(res)
            assert len(_variance_warnings(caught)) == 1

    @pytest.mark.parametrize("zero_weight", [True, False])
    def test_zero_weight_row_on_psu_route(self, zero_weight):
        # The only period-2 never-treated row in PSU "B": outside the domain,
        # the group sits in PSU "A" alone.
        data = _cluster_wave("zero")
        keep = np.ones(len(data), dtype=bool)
        if zero_weight:
            keep[len(data) - 1] = False
        design, sub = SurveyDesign(weights="w", psu="psu").subpopulation(data, keep)
        res, _, _, caught = self._fit(CallawaySantAnna(panel=False), sub, survey_design=design)
        if zero_weight:
            self._assert_flagged(res)
            assert len(_variance_warnings(caught)) == 1
        else:
            assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
            assert not _variance_warnings(caught)

    def test_survey_weights_with_cluster(self):
        # Under a survey design a missing outcome leaves its cell unestimated
        # (tracked), so this uses the absent-row data.
        res, _, _, caught = self._fit(
            CallawaySantAnna(panel=False, cluster="psu"),
            _cluster_wave("absent"),
            survey_design=SurveyDesign(weights="w"),
        )
        self._assert_flagged(res)
        assert len(_variance_warnings(caught)) == 1

    @pytest.mark.parametrize("n_states", [1, 2])
    def test_unbalanced_panel_with_cluster(self, n_states):
        # Never-treated units all in one state: on the RC route of
        # allow_unbalanced_panel the PSU is the state, so each comparison group
        # (several units) sits in one PSU.
        rng = np.random.default_rng(5)
        rows = []
        for u in range(160):
            g = 2 if u < 80 else 0
            state = f"s{u}" if g == 2 else ("A" if (n_states == 1 or u % 2) else "B")
            for t in (1, 2):
                if u == 0 and t == 1:
                    continue  # unbalanced
                y = 2.0 * (g == 2 and t == 2) + rng.normal()
                rows.append(dict(unit=u, period=t, first_treat=g, y=y, state=state))
        res, _, _, caught = self._fit(
            CallawaySantAnna(allow_unbalanced_panel=True, cluster="state"), pd.DataFrame(rows)
        )
        if n_states == 1:
            self._assert_flagged(res)
            assert len(_variance_warnings(caught)) == 1
        else:
            assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
            assert not _variance_warnings(caught)


class TestSamplingUnitLeverage:
    """``max_regression_leverage`` with PSUs: ``lambda_max(Q_c' Q_c)``."""

    @staticmethod
    def _lev(*args, **kw):
        from diff_diff.staggered import max_regression_leverage

        return max_regression_leverage(*args, **kw)

    def test_distinct_psus_match_rows(self):
        X = np.random.default_rng(0).normal(size=(30, 2))
        assert self._lev(X, psu=np.arange(30)) == pytest.approx(self._lev(X), rel=1e-12)

    def test_single_psu(self):
        X = np.random.default_rng(0).normal(size=(10, 2))
        assert self._lev(X, psu=np.zeros(10, dtype=int)) == pytest.approx(1.0)
        assert self._lev(np.zeros((10, 0)), psu=np.zeros(10, dtype=int)) == pytest.approx(1.0)

    def test_cluster_constant_covariate(self):
        rng = np.random.default_rng(0)
        x2 = np.repeat([-1.0, 1.0], 50)
        c2 = np.repeat([0, 1], 50)
        z = rng.normal(size=100)
        assert self._lev(x2[:, None], psu=c2) == pytest.approx(1.0)
        assert self._lev(np.c_[x2, z], psu=c2) == pytest.approx(1.0)
        x3 = np.repeat([-1.0, 0.0, 1.0], 50)
        assert self._lev(x3[:, None], psu=np.repeat([0, 1, 2], 50)) < 1 - 1e-6

    def test_trace_above_one_without_absorption(self):
        # One large PSU carries summed hat diagonals above 1, but no vector
        # supported on it lies in the column space: the exact value is below 1.
        rng = np.random.default_rng(0)
        n = [200, 20, 20]
        c = np.repeat([0, 1, 2], n)
        X = np.c_[np.repeat([-1.0, 0.0, 1.0], n), rng.normal(size=240)]
        q, _ = np.linalg.qr(np.c_[np.ones(240), X] / np.linalg.norm(np.c_[np.ones(240), X], axis=0))
        assert np.sum(q[c == 0] ** 2) > 1
        assert self._lev(X, psu=c) < 1 - 1e-6

    def test_zero_weight_psu(self):
        x = np.r_[np.repeat([-1.0, 1.0], 50), np.full(50, 0.0)]
        c = np.repeat([0, 1, 2], 50)
        w = np.r_[np.ones(100), np.zeros(50)]
        assert self._lev(x[:, None], weights=w, psu=c) == pytest.approx(1.0)
        assert self._lev(x[:, None], weights=np.ones(150), psu=c) < 1 - 1e-6


@pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
def test_rc_nullable_covariate_matches_float64(method):
    # A nullable Float64 covariate used to give an object matrix and a
    # TypeError on the repeated-cross-section route.
    rng = np.random.default_rng(0)
    n = 600
    d = pd.DataFrame(
        dict(
            unit=np.arange(n),
            time=rng.integers(1, 4, n),
            first_treat=rng.choice([0, 2, 3], n),
            x1=rng.standard_normal(n),
            x2=rng.standard_normal(n),
        )
    )
    d["y"] = d["x1"] + 0.3 * (d["time"] >= d["first_treat"]) * (d["first_treat"] > 0)
    d["y"] += rng.standard_normal(n)
    kw = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = CallawaySantAnna(panel=False, estimation_method=method).fit(
            d, covariates=["x1", "x2"], **kw
        )
        res = CallawaySantAnna(panel=False, estimation_method=method).fit(
            d.assign(x1=d["x1"].astype("Float64")), covariates=["x1", "x2"], **kw
        )
    assert np.isfinite(ref.att)
    np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-12)


@pytest.mark.parametrize("kind", ["datetime", "timedelta", "object_timedelta"])
def test_rc_datetime_covariate_with_nat_is_not_cast(kind):
    # Only real-number covariates convert to float64: a cast would read NaT as a
    # finite number and return a large finite ATT. This fixture keeps the
    # dtype error it raised before the conversion existed.
    rng = np.random.default_rng(0)
    n = 600
    d = pd.DataFrame(
        dict(
            unit=np.arange(n),
            time=rng.integers(1, 4, n),
            first_treat=rng.choice([0, 3], n),
            y=rng.standard_normal(n),
        )
    )
    days = pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    d["x"] = pd.Timestamp("2020-01-01") + days if kind == "datetime" else days
    d.loc[(d["first_treat"] == 3) & (d["time"] == 3), "x"] = pd.NaT
    if kind == "object_timedelta":
        d["x"] = pd.Series(list(d["x"].to_numpy()), dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(TypeError):
            CallawaySantAnna(panel=False).fit(
                d, "y", "unit", "time", "first_treat", covariates=["x"]
            )


def _reg_did_rc_oracle(y, post, d, x):
    """DRDID::reg_did_rc (unit weights), written out from the R source.

    Returns the ATT and the SE in the library's convention,
    sqrt(sum(psi^2)) / n, which equals sd(psi) * sqrt(n - 1) / n since the
    scores sum to zero.
    """
    n = len(y)
    X = np.column_stack([np.ones(n), x])

    def ols(mask):
        beta = np.linalg.lstsq(X[mask], y[mask], rcond=None)[0]
        return X @ beta

    out_pre = ols((d == 0) & (post == 0))
    out_post = ols((d == 0) & (post == 1))
    w_tpre, w_tpost, w_c = d * (1 - post), d * post, d.astype(float)
    att_tpre, att_tpost = w_tpre * y, w_tpost * y
    att_c = w_c * (out_post - out_pre)
    eta_tpre = att_tpre.mean() / w_tpre.mean()
    eta_tpost = att_tpost.mean() / w_tpost.mean()
    eta_c = att_c.mean() / w_c.mean()
    att = (eta_tpost - eta_tpre) - eta_c

    def asy_lin_rep(w_ols, out):
        bread = np.linalg.inv((w_ols[:, None] * X).T @ X / n)
        return (w_ols * (y - out))[:, None] * X @ bread

    alr_pre = asy_lin_rep((1 - d) * (1 - post), out_pre)
    alr_post = asy_lin_rep((1 - d) * post, out_post)
    inf_treat = (att_tpost - w_tpost * eta_tpost) / w_tpost.mean() - (
        att_tpre - w_tpre * eta_tpre
    ) / w_tpre.mean()
    m1 = (w_c[:, None] * X).mean(axis=0)
    inf_cont = (att_c - w_c * eta_c + alr_post @ m1 - alr_pre @ m1) / w_c.mean()
    psi = inf_treat - inf_cont
    return att, np.sqrt(np.sum(psi**2)) / n


def test_rc_outcome_regression_matches_drdid_reg_did_rc():
    # The control regression's estimation effect enters on the same scale as
    # R's: before #1021 it was divided by the cell's row count a second time.
    rng = np.random.default_rng(7)
    n = 800
    d = rng.integers(0, 2, n)
    post = rng.integers(0, 2, n)
    x = rng.standard_normal((n, 2)) + 0.5 * d[:, None]
    y = x @ np.array([1.0, -0.5]) + post * (0.4 + x[:, 0]) + 0.3 * d * post
    y = y + rng.standard_normal(n)
    df = pd.DataFrame(
        dict(unit=np.arange(n), time=post + 1, first_treat=2 * d, y=y, x1=x[:, 0], x2=x[:, 1])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = CallawaySantAnna(panel=False, estimation_method="reg").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1", "x2"]
        )
    cell = res.group_time_effects[(2, 2)]
    att, se = _reg_did_rc_oracle(y, post, d, x)
    np.testing.assert_allclose([cell["effect"], cell["se"]], [att, se], rtol=1e-10)


@pytest.mark.parametrize("pad", [False, True])
def test_rc_outcome_regression_se_with_zero_weight_rows(pad):
    # All the variance comes from the control regression: comparison post
    # outcomes alternate -2 / 2 across PSUs, treated outcomes are fixed. The
    # SE is the one dr and ipw report (2/3), and a missing-outcome copy of
    # every row (zero weight, same PSUs) leaves it unchanged.
    rows = []
    for p in range(10):
        for t in (1, 2):
            for g in (0, 2):
                for k in range(10):
                    if g == 2:
                        y = 0.05 if t == 2 else 0.0
                    else:
                        y = (2.0 if p % 2 == 0 else -2.0) if t == 2 else 0.0
                    rows.append(dict(psu=p, time=t, first_treat=g, x=1.0 - 2 * (k % 2), y=y))
    df = pd.DataFrame(rows)
    if pad:
        df = pd.concat([df, df.assign(y=np.nan)], ignore_index=True)
    df["unit"] = np.arange(len(df))
    df["w"] = 1.0
    design = SurveyDesign(weights="w", psu="psu")
    fits = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in ("reg", "dr", "ipw"):
            fits[method] = CallawaySantAnna(panel=False, estimation_method=method).fit(
                df, "y", "unit", "time", "first_treat", covariates=["x"], survey_design=design
            )
    np.testing.assert_allclose(fits["reg"].att, 0.05, rtol=1e-10)
    np.testing.assert_allclose(fits["reg"].se, 2 / 3, rtol=1e-8)
    for method in ("dr", "ipw"):
        np.testing.assert_allclose(fits["reg"].se, fits[method].se, rtol=1e-8)
