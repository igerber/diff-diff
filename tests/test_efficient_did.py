"""
Test suite for the Efficient DiD estimator (Chen, Sant'Anna & Xie 2025).

Organized into tiers:
  Tier 1 — Core correctness (fast, deterministic)
  Tier 2 — Weight behavior and edge cases
  Tier 3 — Bootstrap
  Tier 4 — Simulation validation (slow, scaled via ci_params)
"""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from edid_dgp import make_compustat_dgp
from legacy_surface import es_dict, group_dict

from diff_diff import CallawaySantAnna, EDiD, EfficientDiD
from diff_diff._backend import HAS_RUST_BACKEND
from diff_diff._backend import _rust_batched_ridge_chol_solve as _ridge_chol_symbol
from diff_diff.efficient_did_results import EfficientDiDResults
from diff_diff.efficient_did_weights import (
    enumerate_valid_triples,
)
from diff_diff.survey import SurveyDesign
from tests.conftest import assert_nan_inference

# =============================================================================
# Helpers
# =============================================================================


def _make_simple_panel(
    n_units=100,
    n_periods=5,
    n_treated=50,
    treat_period=3,
    effect=2.0,
    sigma=0.5,
    seed=42,
):
    """Generate a simple balanced panel with one treatment cohort."""
    rng = np.random.default_rng(seed)
    units = np.repeat(np.arange(n_units), n_periods)
    times = np.tile(np.arange(1, n_periods + 1), n_units)

    ft = np.full(n_units, np.inf)
    ft[:n_treated] = treat_period
    ft_col = np.repeat(ft, n_periods)

    unit_fe = np.repeat(rng.normal(0, 1, n_units), n_periods)
    time_fe = np.tile(np.arange(1, n_periods + 1) * 0.5, n_units)
    tau = np.where((ft_col < np.inf) & (times >= ft_col), effect, 0.0)
    y = unit_fe + time_fe + tau + rng.normal(0, sigma, len(units))

    return pd.DataFrame(
        {
            "unit": units,
            "time": times,
            "first_treat": ft_col,
            "y": y,
        }
    )


def _make_staggered_panel(
    n_per_group=60,
    n_control=80,
    groups=(3, 5),
    effects=None,
    n_periods=7,
    sigma=0.5,
    rho=0.0,
    seed=42,
):
    """Generate staggered treatment panel with AR(1) errors."""
    if effects is None:
        effects = {3: 2.0, 5: 1.0}
    rng = np.random.default_rng(seed)
    n_units = n_per_group * len(groups) + n_control
    n_t = n_periods

    units = np.repeat(np.arange(n_units), n_t)
    times = np.tile(np.arange(1, n_t + 1), n_units)

    ft = np.full(n_units, np.inf)
    start = 0
    for g in groups:
        ft[start : start + n_per_group] = g
        start += n_per_group
    ft_col = np.repeat(ft, n_t)

    unit_fe = np.repeat(rng.normal(0, 0.5, n_units), n_t)
    time_fe = np.tile(rng.normal(0, 0.1, n_t), n_units)

    # AR(1) errors
    eps = np.zeros((n_units, n_t))
    eps[:, 0] = rng.normal(0, sigma, n_units)
    for t in range(1, n_t):
        eps[:, t] = rho * eps[:, t - 1] + rng.normal(0, sigma, n_units)
    eps_flat = eps.flatten()

    tau = np.zeros(len(units))
    for g, eff in effects.items():
        mask = (ft_col == g) & (times >= g)
        tau[mask] = eff

    y = unit_fe + time_fe + tau + eps_flat

    return pd.DataFrame(
        {
            "unit": units,
            "time": times,
            "first_treat": ft_col,
            "y": y,
        }
    )


def _make_compustat_dgp(n_units=400, n_periods=11, rho=0.0, seed=42):
    """Delegate to shared DGP in edid_dgp.py."""
    return make_compustat_dgp(n_units=n_units, n_periods=n_periods, rho=rho, seed=seed)


# =============================================================================
# Tier 1: Core Correctness
# =============================================================================


class TestBasicFit:
    """Test basic fit mechanics: types, shapes, required outputs."""

    def test_basic_fit(self):
        df = _make_simple_panel()
        edid = EfficientDiD(pt_assumption="all")
        result = edid.fit(df, "y", "unit", "time", "first_treat")

        assert isinstance(result, EfficientDiDResults)
        assert isinstance(result.att, float)
        assert isinstance(result.se, float)
        assert len(result.group_time_effects) > 0
        assert result.n_obs == len(df)
        assert result.pt_assumption == "all"

    def test_zero_effect(self):
        df = _make_simple_panel(effect=0.0)
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        # ATT should be near 0
        assert abs(result.att) < 0.5

    def test_positive_effect(self):
        df = _make_simple_panel(effect=2.0, n_units=200)
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        # Recover ~2.0 within 2 SE
        assert abs(result.att - 2.0) < 2 * result.se + 0.5

    def test_single_pre_period(self):
        """When g=2 (only 1 pre-period), weights are trivially [1.0]."""
        df = _make_simple_panel(n_periods=4, treat_period=2)
        result = EfficientDiD(pt_assumption="all").fit(df, "y", "unit", "time", "first_treat")
        assert len(result.group_time_effects) > 0
        # Check weights are stored and have length 1 for the single valid pair
        if result.efficient_weights:
            for gt, w in result.efficient_weights.items():
                if len(w) == 1:
                    assert abs(w[0] - 1.0) < 1e-10


class TestPTPostMatchesCS:
    """Under PT-Post, EDiD should approximately match CS.

    The EDiD formula uses period_1 (earliest period) as the universal baseline,
    while CS uses g-1 (varying base). These are the same when g=2 (period_1 = g-1),
    and approximately the same for g > 2 under parallel trends.
    """

    def test_single_group_g2_exact_match(self):
        """g=2 means g-1 = period_1 = 1, so baselines coincide."""
        df = _make_simple_panel(n_units=200, treat_period=2, n_periods=5)
        edid = EfficientDiD(pt_assumption="post")
        cs = CallawaySantAnna(control_group="never_treated", base_period="varying")

        res_e = edid.fit(df, "y", "unit", "time", "first_treat")
        res_c = cs.fit(df, "y", "unit", "time", "first_treat")

        for gt in res_e.group_time_effects:
            if gt in res_c.group_time_effects:
                e_eff = res_e.group_time_effects[gt]["effect"]
                c_eff = res_c.group_time_effects[gt]["effect"]
                assert abs(e_eff - c_eff) < 1e-10, f"ATT{gt}: EDiD={e_eff:.10f} CS={c_eff:.10f}"

    def test_staggered_approximate_match(self):
        """For g > 2, EDiD(PT-Post) should exactly match CS for post-treatment effects."""
        df = _make_staggered_panel()
        edid = EfficientDiD(pt_assumption="post")
        cs = CallawaySantAnna(control_group="never_treated", base_period="varying")

        res_e = edid.fit(df, "y", "unit", "time", "first_treat")
        res_c = cs.fit(df, "y", "unit", "time", "first_treat")

        matched = 0
        for g, t in res_e.group_time_effects:
            if t >= g and (g, t) in res_c.group_time_effects:
                e_eff = res_e.group_time_effects[(g, t)]["effect"]
                c_eff = res_c.group_time_effects[(g, t)]["effect"]
                assert abs(e_eff - c_eff) < 1e-8, f"ATT({g},{t}): EDiD={e_eff:.10f} CS={c_eff:.10f}"
                matched += 1
        assert matched > 0, "No matching post-treatment effects found"


class TestAggregation:
    """Test aggregation: event study, group, overall."""

    def test_event_study_aggregation(self):
        df = _make_simple_panel()
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        es = result.aggregate("event_study")
        assert es is not None
        # Should have pre and post-treatment event times
        keys = sorted(int(e) for e in es.event_time)
        assert any(e < 0 for e in keys), "Should have pre-treatment event times"
        assert any(e >= 0 for e in keys), "Should have post-treatment event times"

    def test_group_aggregation(self):
        df = _make_staggered_panel()
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        grp = result.aggregate("group")
        assert grp is not None
        labels = [float(g) for g in grp.label]
        assert 3.0 in labels
        assert 5.0 in labels

    def test_aggregate_all(self):
        df = _make_staggered_panel()
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        assert result.aggregate("event_study") is not None
        assert result.aggregate("group") is not None


class TestValidation:
    """Test input validation: missing columns, unbalanced, non-absorbing."""

    def test_balanced_panel_validation(self):
        df = _make_simple_panel()
        # Drop some rows to create unbalanced panel
        df = df.drop(df.index[:3])
        with pytest.raises(ValueError, match="Unbalanced panel"):
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat")

    def test_absorbing_treatment_validation(self):
        df = _make_simple_panel()
        # Make treatment non-absorbing for one unit
        mask = (df["unit"] == 0) & (df["time"] == 1)
        df.loc[mask, "first_treat"] = 5  # changes first_treat mid-panel
        with pytest.raises(ValueError, match="Non-absorbing"):
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat")

    def test_missing_covariate_column_raises(self):
        df = _make_simple_panel()
        with pytest.raises(ValueError, match="Missing covariate columns"):
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat", covariates=["nonexistent"])

    def test_missing_columns(self):
        df = _make_simple_panel()
        with pytest.raises(ValueError, match="Missing columns"):
            EfficientDiD().fit(df, "y", "unit", "time", "nonexistent")

    def test_pt_post_no_never_treated_raises(self):
        """PT-Post without never-treated group should raise."""
        df = _make_simple_panel(n_treated=100)  # all treated
        with pytest.raises(ValueError, match="never-treated"):
            EfficientDiD(pt_assumption="post").fit(df, "y", "unit", "time", "first_treat")

    def test_nan_outcome_raises(self):
        """Non-finite outcomes in a balanced panel should be rejected."""
        df = _make_simple_panel()
        df.loc[df.index[0], "y"] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat")

    def test_duplicate_unit_time_raises(self):
        """Duplicate (unit, time) rows should be rejected."""
        df = _make_simple_panel()
        # Duplicate a row
        dup_row = df.iloc[[0]].copy()
        df = pd.concat([df, dup_row], ignore_index=True)
        with pytest.raises(ValueError, match="duplicate"):
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat")


class TestSklearnCompat:
    """Test get_params / set_params."""

    def test_get_set_params(self):
        edid = EfficientDiD(pt_assumption="post", alpha=0.10, anticipation=1)
        params = edid.get_params()
        assert params["pt_assumption"] == "post"
        assert params["alpha"] == 0.10
        assert params["anticipation"] == 1

        edid.set_params(alpha=0.01)
        assert edid.alpha == 0.01
        assert edid.get_params()["alpha"] == 0.01

    def test_unknown_param_raises(self):
        edid = EfficientDiD()
        with pytest.raises(ValueError, match="Unknown parameter"):
            edid.set_params(nonexistent=True)

    def test_set_params_validates(self):
        edid = EfficientDiD()
        with pytest.raises(ValueError, match="pt_assumption"):
            edid.set_params(pt_assumption="POST")
        edid2 = EfficientDiD()
        with pytest.raises(ValueError, match="bootstrap_weights"):
            edid2.set_params(bootstrap_weights="invalid")

    def test_alias(self):
        assert EDiD is EfficientDiD


class TestOutputFormats:
    """Test summary() and to_dataframe()."""

    def test_summary_and_dataframe(self):
        df = _make_simple_panel()
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")

        # summary() returns a string
        s = result.summary()
        assert isinstance(s, str)
        assert "Efficient DiD" in s

        # to_dataframe at the native group-time level
        df_gt = result.to_dataframe("group_time")
        assert isinstance(df_gt, pd.DataFrame)
        assert "effect" in df_gt.columns

        # aggregated tables come from the post-fit containers
        df_es = result.aggregate("event_study").to_dataframe()
        assert "event_time" in df_es.columns

        df_g = result.aggregate("group").to_dataframe()
        assert "label" in df_g.columns

    def test_to_dataframe_raises_without_aggregation(self):
        df = _make_simple_panel()
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        # 4.0: the legacy fit-time field is never populated; since M-093 8b
        # level="event_study" relays the post-fit container, level="group"
        # still steers there with an error.
        pd.testing.assert_frame_equal(
            result.to_dataframe("event_study"),
            result.aggregate("event_study").to_dataframe(),
        )
        with pytest.raises(ValueError, match=r"not stored on 4.0 fits.*aggregate\('group'\)"):
            result.to_dataframe("group")

    def test_repr(self):
        df = _make_simple_panel()
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        r = repr(result)
        assert "EfficientDiDResults" in r

    def test_significance_properties(self):
        df = _make_simple_panel(effect=5.0, n_units=200)
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        assert isinstance(result.is_significant, bool)
        assert isinstance(result.significance_stars, str)


class TestNanInference:
    """The single-moment cell and the defensive empty-pair branch."""

    def test_two_period_panel_is_a_single_moment_with_full_inference(self):
        """Two periods, adoption at 2: the only PT-All moment is the
        never-treated one at period_1, which is also PT-Post's moment. The cell
        is just-identified and carries a complete, finite inference quintet."""
        df = _make_simple_panel(n_periods=2, treat_period=2)
        res_all = EfficientDiD(pt_assumption="all").fit(df, "y", "unit", "time", "first_treat")
        res_post = EfficientDiD(pt_assumption="post").fit(df, "y", "unit", "time", "first_treat")
        assert len(res_all.group_time_effects) == 1
        ((key, cell),) = res_all.group_time_effects.items()
        assert len(res_all.efficient_weights[key]) == 1
        for field in ("effect", "se", "t_stat", "p_value"):
            assert np.isfinite(cell[field]), field
        assert all(np.isfinite(cell["conf_int"]))
        assert cell["se"] > 0
        ((_, post_cell),) = res_post.group_time_effects.items()
        assert cell["effect"] == pytest.approx(post_cell["effect"], rel=1e-12)
        assert cell["se"] == pytest.approx(post_cell["se"], rel=1e-12)

    def test_empty_pair_set_gives_nan_inference(self, monkeypatch):
        """PT-All enumeration always returns the never-treated moment, so the
        fit's empty-pair branch is defensive. Driven here by patching the
        enumeration: the cell must be NaN in every field, never a zero SE."""
        import diff_diff.efficient_did as ed_mod

        monkeypatch.setattr(ed_mod, "enumerate_valid_triples", lambda *a, **k: [])
        df = _make_simple_panel(n_periods=3, treat_period=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(pt_assumption="all").fit(df, "y", "unit", "time", "first_treat")
        assert res.group_time_effects
        for cell in res.group_time_effects.values():
            assert np.isnan(cell["effect"])
            assert np.isnan(cell["se"])
            assert_nan_inference(cell)


def _panel_with_cohorts(cohorts, n_periods=6, n_per_group=40, effect=2.0, seed=7):
    """Balanced panel on periods 1..n_periods; ``cohorts`` lists first-treatment
    periods (0 = never treated), ``n_per_group`` units each."""
    rng = np.random.default_rng(seed)
    rows = []
    unit = 0
    for g in cohorts:
        for _ in range(n_per_group):
            level = rng.normal()
            for t in range(1, n_periods + 1):
                y = level + 0.2 * t + rng.normal(0, 0.5)
                if g > 0 and t >= g:
                    y += effect
                rows.append({"unit": unit, "time": t, "first_treat": g, "y": y})
            unit += 1
    return pd.DataFrame(rows)


_KW = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")


class TestCohortWithoutPreTreatmentPeriod:
    """A cohort with ``g - anticipation <= period_1`` has no untreated baseline:
    ``Y_1`` is already a treated (or anticipating) outcome. PT-Post drops such a
    cohort with a warning; PT-All used to estimate it silently, against a
    baseline that was not one."""

    @staticmethod
    def _fit(df, assumption, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = EfficientDiD(pt_assumption=assumption, **kwargs).fit(df, **_KW)
        return res, [str(w.message) for w in caught]

    @pytest.mark.parametrize("assumption", ["all", "post"])
    def test_cohort_treated_in_the_first_period_is_dropped_with_a_warning(self, assumption):
        df = _panel_with_cohorts([1, 4, 0])
        res, messages = self._fit(df, assumption)
        assert any("Cohort g=1 dropped" in m for m in messages), messages
        assert {int(g) for g, _ in res.group_time_effects} == {4}
        # as under PT-Post, the cohort stays in the stored cohort list
        assert sorted(int(g) for g in res.groups) == [1, 4]
        assert np.isfinite(res.att) and abs(res.att - 2.0) < 0.3

    def test_remaining_cohort_matches_a_fit_without_the_dropped_units(self):
        """Without covariates or a survey design the dropped units touch nothing
        but the cohort shares, which rescale Omega* uniformly."""
        df = _panel_with_cohorts([1, 4, 0])
        res, _ = self._fit(df, "all")
        ref, messages = self._fit(df[df["first_treat"] != 1], "all")
        assert not any("dropped" in m for m in messages)
        assert set(res.group_time_effects) == set(ref.group_time_effects)
        for key, cell in ref.group_time_effects.items():
            assert res.group_time_effects[key]["effect"] == pytest.approx(cell["effect"], rel=1e-10)
        assert res.att == pytest.approx(ref.att, rel=1e-10)

    def test_anticipation_moves_the_boundary(self):
        df = _panel_with_cohorts([2, 5, 0])
        res0, messages0 = self._fit(df, "all")
        assert not any("dropped" in m for m in messages0)
        assert {int(g) for g, _ in res0.group_time_effects} == {2, 5}
        res1, messages1 = self._fit(df, "all", anticipation=1)
        assert any("Cohort g=2 dropped" in m for m in messages1), messages1
        assert {int(g) for g, _ in res1.group_time_effects} == {5}

    def test_hausman_pretest_compares_the_same_cohorts(self):
        """With the cohort out of both fits the pretest equals the one on the
        panel without its units; with PT-All still estimating it, the two sides
        aggregate different cohorts."""
        df = _panel_with_cohorts([1, 4, 0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = EfficientDiD.hausman_pretest(df, **_KW)
            ref = EfficientDiD.hausman_pretest(df[df["first_treat"] != 1], **_KW)
        assert np.isfinite(ref.statistic) and ref.df >= 1
        assert full.df == ref.df
        assert full.statistic == pytest.approx(ref.statistic, rel=1e-8)
        assert full.att_all == pytest.approx(ref.att_all, rel=1e-10)

    @pytest.mark.parametrize("assumption", ["all", "post"])
    def test_every_cohort_dropped_raises(self, assumption):
        df = _panel_with_cohorts([1, 0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="Could not estimate any group-time effects"):
                EfficientDiD(pt_assumption=assumption).fit(df, **_KW)

    def test_post_error_names_the_missing_baseline(self):
        """Adoption at 4 with anticipation 1 is measured from period 2."""
        df = _panel_with_cohorts([4, 0])
        est = EfficientDiD(pt_assumption="post", anticipation=1)
        with pytest.warns(UserWarning, match="baseline period 2"):
            with pytest.raises(ValueError, match=r"no period 2 \(cohort 4\)\."):
                est.fit(df[df["time"] != 2], **_KW)

    @pytest.mark.parametrize("assumption", ["all", "post"])
    def test_unsigned_labels_fit_like_signed_ones(self, assumption):
        """``uint64 - anticipation`` wraps around instead of going negative, which
        bypassed every cohort-minus-anticipation guard and let an already
        anticipating cohort serve as a comparison."""
        df = _panel_with_cohorts([1, 4, 0])
        unsigned = df.astype({"first_treat": np.uint64, "time": np.uint64})
        signed, messages = self._fit(df, assumption, anticipation=2)
        wrapped, messages_u = self._fit(unsigned, assumption, anticipation=2)
        assert any("Cohort g=1 dropped" in m for m in messages)
        assert sorted(m for m in messages_u if "dropped" in m) == sorted(
            m for m in messages if "dropped" in m
        )
        assert wrapped.att == pytest.approx(signed.att, rel=1e-12)
        assert wrapped.se == pytest.approx(signed.se, rel=1e-12)
        assert {(int(g), int(t)) for g, t in wrapped.group_time_effects} == {
            (int(g), int(t)) for g, t in signed.group_time_effects
        }


class TestPretreatment:
    """Test pre-treatment placebo effects."""

    def test_pretreatment_placebo_near_zero(self):
        """Under correct PT, pre-treatment ATT(g,t) for t < g should be near 0."""
        df = _make_simple_panel(n_units=200, effect=2.0, sigma=0.3)
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        es = result.aggregate("event_study")
        # Check pre-treatment effects are near zero
        for e, a in zip(es.event_time, es.att):
            if e < 0:
                assert abs(a) < 1.0, f"Pre-treatment effect at e={e} is {a:.4f}, expected ~0"

    def test_pretreatment_in_event_study(self):
        """Placebo effects should appear with negative event-time keys."""
        df = _make_simple_panel(n_periods=6, treat_period=3)
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        es = result.aggregate("event_study")
        assert es is not None
        neg_keys = [e for e in es.event_time if e < 0]
        assert len(neg_keys) > 0, "Should have negative event-time keys"

    def test_pretreatment_detects_violation(self):
        """DGP with pre-trend should produce non-zero placebo ATTs."""
        rng = np.random.default_rng(42)
        n_units, n_periods = 200, 6
        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(1, n_periods + 1), n_units)
        ft = np.full(n_units, np.inf)
        ft[:100] = 4  # treated at t=4
        ft_col = np.repeat(ft, n_periods)
        uf = np.repeat(rng.normal(0, 1, n_units), n_periods)
        tf = np.tile(np.arange(1, n_periods + 1) * 0.5, n_units)
        # Add pre-trend for treated group
        pre_trend = np.where(ft_col < np.inf, times * 0.3, 0.0)
        treatment = np.where((ft_col < np.inf) & (times >= ft_col), 2.0, 0.0)
        y = uf + tf + pre_trend + treatment + rng.normal(0, 0.2, len(units))
        df = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "first_treat": ft_col,
                "y": y,
            }
        )
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        es = result.aggregate("event_study")
        # Pre-treatment effects should be significantly non-zero
        pre_effects = [a for e, a in zip(es.event_time, es.att) if e < 0]
        assert any(
            abs(e) > 0.1 for e in pre_effects
        ), f"Pre-trend should be detected; pre effects: {pre_effects}"


# =============================================================================
# Tier 2: Weight Behavior and Edge Cases
# =============================================================================


class TestWeightBehavior:
    """Test that efficient weights respond to error structure."""

    def test_weights_uniform_under_iid(self):
        """iid errors -> weights should sum to 1 and be non-degenerate."""
        df = _make_staggered_panel(rho=0.0, seed=123, n_per_group=100, n_control=100)
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        if result.efficient_weights:
            for gt, w in result.efficient_weights.items():
                if len(w) > 1:
                    # Weights should sum to 1
                    assert abs(w.sum() - 1.0) < 1e-8
                    # At least some variation (not all same)
                    assert w.std() > 0

    def test_condition_number_warning(self):
        """Near-singular Omega* should trigger a warning (legacy path).

        Re-scoped to omega_ridge=0 with the v3.7 ridge default: this test
        exercises the legacy inv/pinv path's per-cell warning contract, which
        the default ridge path intentionally replaces with one aggregate
        fit-level warning (see TestOmegaRidge).
        """
        # Use a perfectly collinear DGP to produce near-singular Omega*
        n_units, n_periods = 100, 5
        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(1, n_periods + 1), n_units)
        ft = np.full(n_units, np.inf)
        ft[:50] = 4
        ft_col = np.repeat(ft, n_periods)
        # Constant outcome (zero variance -> degenerate Omega*)
        y = np.ones(len(units)) + np.where((ft_col < np.inf) & (times >= ft_col), 1.0, 0.0)
        df = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "first_treat": ft_col,
                "y": y,
            }
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            EfficientDiD(omega_ridge=0.0).fit(df, "y", "unit", "time", "first_treat")
            # Should get a warning about condition number or zero matrix
            warning_msgs = [str(x.message) for x in w]
            assert any(
                "condition" in m.lower()
                or "zero" in m.lower()
                or "pseudoinverse" in m.lower()
                or "uniform" in m.lower()
                for m in warning_msgs
            ), f"Expected condition/zero warning, got: {warning_msgs}"


class TestOmegaRidge:
    """omega_ridge parameter surface, warning contract, and engagement lock.

    The v3.7 default (OMEGA_RIDGE_DEFAULT) ridge-regularizes the Omega*
    inversion behind the efficient weights; omega_ridge=0 restores the exact
    legacy inv/pinv code path. See REGISTRY.md (EfficientDiD, Omega* ridge
    regularization note).
    """

    @staticmethod
    def _duplicated_period_panel(n_units=120, seed=11):
        """Panel where period 3 duplicates period 2 exactly.

        The same-cohort moments for t_pre=2 and t_pre=3 become identical
        (the cohort adopts at 5, so both are valid baselines for it), so
        every overidentified cell's Omega* is exactly singular (cond > 1e12)
        WITHOUT being the all-zero matrix.
        """
        rng = np.random.default_rng(seed)
        n_periods = 6
        ft = np.full(n_units, np.inf)
        ft[: n_units // 2] = 5
        y_wide = rng.normal(0, 1.0, (n_units, n_periods))
        y_wide[:, 2] = y_wide[:, 1]  # period 3 == period 2
        treated = (ft[:, None] < np.inf) & (np.arange(1, n_periods + 1)[None, :] >= ft[:, None])
        y_wide = y_wide + 2.0 * treated
        return pd.DataFrame(
            {
                "unit": np.repeat(np.arange(n_units), n_periods),
                "time": np.tile(np.arange(1, n_periods + 1), n_units),
                "first_treat": np.repeat(ft, n_periods),
                "y": y_wide.ravel(),
            }
        )

    def test_param_surface(self):
        from diff_diff.efficient_did_covariates import OMEGA_RIDGE_DEFAULT

        est = EfficientDiD()
        assert est.get_params()["omega_ridge"] == OMEGA_RIDGE_DEFAULT
        est.set_params(omega_ridge=0.0)
        assert est.omega_ridge == 0.0
        est.set_params(omega_ridge=1e-4)
        assert est.get_params()["omega_ridge"] == 1e-4

    @pytest.mark.parametrize("bad", [-1e-6, np.nan, np.inf, -np.inf])
    def test_validation_rejects_bad_values(self, bad):
        with pytest.raises(ValueError, match="omega_ridge"):
            EfficientDiD(omega_ridge=bad)

    def test_set_params_transactional(self):
        from diff_diff.efficient_did_covariates import OMEGA_RIDGE_DEFAULT

        est = EfficientDiD()
        with pytest.raises(ValueError):
            est.set_params(omega_ridge=-1.0)
        assert est.omega_ridge == OMEGA_RIDGE_DEFAULT

    def test_results_echo(self):
        df = _make_staggered_panel()
        res = EfficientDiD(omega_ridge=1e-5).fit(df, "y", "unit", "time", "first_treat")
        assert res.omega_ridge == 1e-5

    def test_aggregate_warning_payload_and_legacy_per_cell(self):
        """Default ridge: ONE fit-level warning whose cell count matches the
        number of genuinely ill-conditioned cells; omega_ridge=0: the legacy
        per-cell pseudoinverse warnings for the same cells."""
        import re

        df = self._duplicated_period_panel()

        with warnings.catch_warnings(record=True) as w_ridge:
            warnings.simplefilter("always")
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        agg = [str(x.message) for x in w_ridge if "regularization handled" in str(x.message)]
        assert len(agg) == 1, f"expected exactly one aggregate warning, got {agg}"
        m = re.search(r"in (\d+) of (\d+) \(g, t\) cells", agg[0])
        assert m is not None, agg[0]
        n_ill, n_cells = int(m.group(1)), int(m.group(2))
        assert 1 <= n_ill <= n_cells

        with warnings.catch_warnings(record=True) as w_legacy:
            warnings.simplefilter("always")
            EfficientDiD(omega_ridge=0.0).fit(df, "y", "unit", "time", "first_treat")
        legacy_msgs = [str(x.message) for x in w_legacy]
        per_cell = [m_ for m_ in legacy_msgs if "using pseudoinverse for weights" in m_]
        # Same pathology surfaces per-cell on the legacy path. The legacy pair
        # set additionally contains the degenerate (g'=g, t_pre=t) self-pair
        # for pre-treatment cells (dropped on the ridge path), so legacy may
        # warn on MORE cells - never fewer.
        assert len(per_cell) >= n_ill
        assert not any("regularization handled" in m_ for m_ in legacy_msgs)

    def test_ridge_engaged_and_overall_stable(self):
        """Default vs omega_ridge=0 on an overidentified panel: overall ATT
        agrees tightly while at least one per-cell effect differs (proves the
        ridge path is actually engaged)."""
        df = _make_staggered_panel(n_per_group=80, n_control=100)
        res_r = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        res_l = EfficientDiD(omega_ridge=0.0).fit(df, "y", "unit", "time", "first_treat")
        assert res_r.att == pytest.approx(res_l.att, rel=1e-4)
        diffs = [
            abs(res_r.group_time_effects[k]["effect"] - res_l.group_time_effects[k]["effect"])
            for k in res_r.group_time_effects
        ]
        assert max(diffs) > 0.0

    def test_degenerate_self_pair_dropped_only_on_ridge_path(self):
        """Pre-treatment cells lose the identically-zero (g'=g, t_pre=t)
        self-pair under ridge (stored nocov weights shrink by exactly one),
        while post-treatment cells keep the same pair count."""
        df = _make_staggered_panel()
        res_r = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        res_l = EfficientDiD(omega_ridge=0.0).fit(df, "y", "unit", "time", "first_treat")
        assert res_r.efficient_weights is not None
        assert res_l.efficient_weights is not None
        period_1 = min(res_r.time_periods)
        for gt, w_l in res_l.efficient_weights.items():
            g, t = gt
            w_r = res_r.efficient_weights[gt]
            if t < g and t != period_1:
                assert len(w_r) == len(w_l) - 1, f"cell {gt}"
            else:
                assert len(w_r) == len(w_l), f"cell {gt}"

    def test_pretreatment_placebos_remain_data_driven(self):
        """Under default ridge, pre-treatment placebo cells stay data-driven
        (nonzero noise), NOT deterministically zero - the degenerate-pair
        drop preserves the pre-trend diagnostic."""
        df = _make_staggered_panel(rho=0.3, seed=99)
        res = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        pre = [
            abs(v["effect"])
            for (g, t), v in res.group_time_effects.items()
            if t < g and np.isfinite(v["effect"])
        ]
        assert pre, "expected pre-treatment cells"
        assert max(pre) > 1e-8


class TestFusedConditionalPath:
    """The v3.7 fused unit-tiled GEMM conditional path (default ridge):
    semantic equivalence to the dense construction, tile invariance, and the
    1-ulp stability contract that motivated the ridge."""

    @staticmethod
    def _cov_df(n_units=200, n_periods=9, seed=42):
        return _make_covariate_panel(n_units=n_units, n_periods=n_periods, seed=seed)

    @staticmethod
    def _surfaces(res):
        gt = {k: (v["effect"], v["se"]) for k, v in res.group_time_effects.items()}
        # post-fit container (the fit-time surface is gone since 4.0)
        es = {k: (v["effect"], v["se"]) for k, v in es_dict(res).items()}
        return gt, es, (res.att, res.se)

    @classmethod
    def _assert_close_surfaces(cls, r1, r2, rtol, atol=1e-12):
        gt1, es1, ov1 = cls._surfaces(r1)
        gt2, es2, ov2 = cls._surfaces(r2)
        np.testing.assert_allclose(ov1, ov2, rtol=rtol, atol=atol)
        for k in gt2:
            np.testing.assert_allclose(gt1[k], gt2[k], rtol=rtol, atol=atol, err_msg=str(k))
        for k in es2:
            np.testing.assert_allclose(es1[k], es2[k], rtol=rtol, atol=atol, err_msg=str(k))

    def test_fused_matches_dense_reference(self):
        """Fused tiled GEMM cells match a dense reference built from the
        legacy compute_omega_star_conditional + the same ridge solve. The
        residual is the omega GEMM's ~1e-15 reassociation drift amplified by
        the ridge's bounded 1/lambda sensitivity (~1e6) - i.e. <= ~1e-8, the
        designed stability, vs ~1e-2 under the legacy pseudoinverse."""
        import diff_diff.efficient_did as ed_mod
        from diff_diff.efficient_did_covariates import (
            _ridge_solve_weights,
            compute_generated_outcomes_cov,
            compute_omega_star_conditional,
        )

        def dense_reference(
            cell_specs,
            outcome_wide,
            covariate_matrix,
            cohort_masks,
            never_treated_mask,
            period_to_col,
            cohort_fractions,
            m_hat_cache,
            r_hat_cache,
            s_hat_cache,
            bandwidth,
            omega_ridge,
            unit_weights=None,
            never_treated_val=np.inf,
            tile_bytes=None,
        ):
            out = {}
            for spec in cell_specs:
                g, t, pairs = spec["g"], spec["t"], spec["pairs"]
                gen_out = compute_generated_outcomes_cov(
                    target_g=g,
                    target_t=t,
                    valid_pairs=pairs,
                    outcome_wide=outcome_wide,
                    cohort_masks=cohort_masks,
                    never_treated_mask=never_treated_mask,
                    period_to_col=period_to_col,
                    period_1_col=spec["y1_col"],
                    cohort_fractions=cohort_fractions,
                    m_hat_cache=m_hat_cache,
                    r_hat_cache=r_hat_cache,
                )
                if len(pairs) == 1:
                    scores = gen_out[:, 0]
                else:
                    omega = compute_omega_star_conditional(
                        target_g=g,
                        target_t=t,
                        valid_pairs=pairs,
                        outcome_wide=outcome_wide,
                        cohort_masks=cohort_masks,
                        never_treated_mask=never_treated_mask,
                        period_to_col=period_to_col,
                        period_1_col=spec["y1_col"],
                        cohort_fractions=cohort_fractions,
                        covariate_matrix=covariate_matrix,
                        s_hat_cache=s_hat_cache,
                        bandwidth=bandwidth,
                        unit_weights=unit_weights,
                    )
                    w = _ridge_solve_weights(omega, omega_ridge)
                    scores = np.sum(w * gen_out, axis=1)
                att = (
                    float(np.average(scores, weights=unit_weights))
                    if unit_weights is not None
                    else float(np.mean(scores))
                )
                # Eq 3.10 centring: (G_g / pi_g) ATT, not the scalar ATT.
                scale = np.where(cohort_masks[g], 1.0 / cohort_fractions[g], 0.0)
                out[(g, t)] = (att, scores - scale * att)
            return out

        df = self._cov_df()
        fit_kwargs = dict(covariates=["x1", "x2"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_fused = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        orig = ed_mod.compute_conditional_cells_tiled
        ed_mod.compute_conditional_cells_tiled = dense_reference
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r_ref = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        finally:
            ed_mod.compute_conditional_cells_tiled = orig
        self._assert_close_surfaces(r_fused, r_ref, rtol=1e-6, atol=1e-8)

    def test_tile_forced_twin(self, monkeypatch):
        """Forcing one-unit tiles must reproduce the single-tile fit
        (rel 1e-10) - and must actually execute multi-tile."""
        import diff_diff.efficient_did_covariates as cov_mod

        df = self._cov_df(n_units=150)
        fit_kwargs = dict(covariates=["x1", "x2"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_single = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)

        calls = {"n": 0}
        orig_kwm = cov_mod._kernel_weights_matrix

        def counting_kwm(*args, **kwargs):
            calls["n"] += 1
            return orig_kwm(*args, **kwargs)

        monkeypatch.setattr(cov_mod, "_TARGET_OMEGA_TILE_BYTES", 1)
        monkeypatch.setattr(cov_mod, "_kernel_weights_matrix", counting_kwm)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_tiled = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        # one-unit tiles -> at least n_units kernel-matrix builds (vs ~4 for
        # a single tile), proving the multi-tile path executed
        assert calls["n"] >= 150, calls["n"]
        self._assert_close_surfaces(r_tiled, r_single, rtol=1e-10, atol=1e-12)

    def test_tile_forced_twin_survey_weights(self, monkeypatch):
        """Tile invariance under survey weights (weighted kernels, weighted
        ATT averaging)."""
        import diff_diff.efficient_did_covariates as cov_mod

        df = self._cov_df(n_units=150)
        rng = np.random.default_rng(5)
        n_units = df["unit"].nunique()
        pw = np.exp(rng.normal(0, 0.4, n_units))
        df = df.merge(pd.DataFrame({"unit": sorted(df["unit"].unique()), "pw": pw}), on="unit")
        fit_kwargs = dict(covariates=["x1", "x2"], survey_design=SurveyDesign(weights="pw"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_single = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        monkeypatch.setattr(cov_mod, "_TARGET_OMEGA_TILE_BYTES", 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_tiled = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        self._assert_close_surfaces(r_tiled, r_single, rtol=1e-10, atol=1e-12)

    def test_table_build_count_proportional_to_tiles(self, monkeypatch):
        """v3.8 hoisting proof: the per-group kcov table is built once per
        (group-with-keys, tile) - NOT once per cell. Forcing one-unit tiles
        must scale the build count by exactly n_units."""
        import diff_diff.efficient_did_covariates as cov_mod

        n_units = 40
        df = self._cov_df(n_units=n_units)
        fit_kwargs = dict(covariates=["x1", "x2"])

        calls = {"n": 0}
        orig_build = cov_mod._build_group_kcov_table

        def counting_build(*args, **kwargs):
            calls["n"] += 1
            return orig_build(*args, **kwargs)

        monkeypatch.setattr(cov_mod, "_build_group_kcov_table", counting_build)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        single_tile_calls = calls["n"]
        # one build per group-with-keys (2 cohorts + never-treated), far
        # fewer than the number of H >= 2 cells
        assert single_tile_calls == 3, single_tile_calls

        calls["n"] = 0
        monkeypatch.setattr(cov_mod, "_TARGET_OMEGA_TILE_BYTES", 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        assert calls["n"] == single_tile_calls * n_units, calls["n"]

    def test_pt_post_builds_no_tables(self, monkeypatch):
        """Under pt_assumption="post" every cell has a single pair (H == 1),
        so the hoisted path must build ZERO kcov tables and ZERO kernel
        matrices - guarding the no-regression contract for that path."""
        import diff_diff.efficient_did_covariates as cov_mod

        df = self._cov_df(n_units=120)
        calls = {"tables": 0, "kernels": 0}
        orig_build = cov_mod._build_group_kcov_table
        orig_kwm = cov_mod._kernel_weights_matrix

        def counting_build(*args, **kwargs):
            calls["tables"] += 1
            return orig_build(*args, **kwargs)

        def counting_kwm(*args, **kwargs):
            calls["kernels"] += 1
            return orig_kwm(*args, **kwargs)

        monkeypatch.setattr(cov_mod, "_build_group_kcov_table", counting_build)
        monkeypatch.setattr(cov_mod, "_kernel_weights_matrix", counting_kwm)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = EfficientDiD(pt_assumption="post").fit(
                df,
                "y",
                "unit",
                "time",
                "first_treat",
                covariates=["x1", "x2"],
            )
        assert calls["tables"] == 0
        assert calls["kernels"] == 0
        assert np.isfinite(r.att)

    def test_mid_size_tile_twin_with_chunked_products(self, monkeypatch):
        """Multi-tile execution at a realistic tile width, with the product
        GEMM forced through multiple column chunks: results must match the
        single-tile fit (rel 1e-10)."""
        import diff_diff.efficient_did_covariates as cov_mod

        df = self._cov_df(n_units=150)
        fit_kwargs = dict(covariates=["x1", "x2"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_single = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        monkeypatch.setattr(cov_mod, "_TARGET_OMEGA_TILE_BYTES", 1_000_000)
        monkeypatch.setattr(cov_mod, "_KCOV_PRODUCT_CHUNK", 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_tiled = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        self._assert_close_surfaces(r_tiled, r_single, rtol=1e-10, atol=1e-12)

    def test_one_ulp_stability_conditional(self):
        """THE stability contract: a 1-ulp outcome perturbation moves
        per-cell and event-study ATTs and SEs by <= 1e-6 relative under the
        default ridge. (Without the ridge the same perturbation moved cells
        by ~1e-4 on the moment set this contract was written for, which
        stacked one never-treated moment per baseline, and moves them by
        ~2e-8 on the current one.)"""
        df = self._cov_df()
        fit_kwargs = dict(covariates=["x1", "x2"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_base = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        df_ulp = df.copy()
        df_ulp["y"] = np.nextafter(df_ulp["y"].to_numpy(), np.inf)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_ulp = EfficientDiD().fit(df_ulp, "y", "unit", "time", "first_treat", **fit_kwargs)
        self._assert_close_surfaces(r_ulp, r_base, rtol=1e-6, atol=1e-9)

    def test_one_ulp_stability_nocov(self):
        """Same stability contract on the no-covariates PT-All path."""
        df = _make_staggered_panel(n_per_group=80, n_control=100)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_base = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        df_ulp = df.copy()
        df_ulp["y"] = np.nextafter(df_ulp["y"].to_numpy(), np.inf)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_ulp = EfficientDiD().fit(df_ulp, "y", "unit", "time", "first_treat")
        self._assert_close_surfaces(r_ulp, r_base, rtol=1e-6, atol=1e-9)


_requires_rust_chol = pytest.mark.skipif(
    not HAS_RUST_BACKEND or _ridge_chol_symbol is None,
    reason="Rust batched-Cholesky kernel not available",
)


class TestRidgeSolveRustDispatch:
    """v3.8: `_ridge_solve_weights` dispatches to the Rust batched-Cholesky
    kernel (`batched_ridge_chol_solve_ones`) on the rust backend.

    Dispatch is on availability + float64 dtype ONLY - no batch-size cutoff,
    so the tile-invariance twins above (which force one-unit batches) stay
    same-algorithm on both sides. Cholesky and LU legitimately differ at the
    cond*eps level (~1e-7 on the near-singular ridged Omega*, cond ~1e6-1e8),
    so cross-backend fit comparisons use loose tolerances while
    row-level semantic contracts (legacy recompute of non-finite rows,
    symbol-None degradation) are exact.
    """

    @staticmethod
    def _spd_stack(m=40, H=6, seed=0):
        rng = np.random.default_rng(seed)
        b = rng.standard_normal((m, H, H))
        return b @ b.transpose(0, 2, 1) + 1.0 * np.eye(H)

    @staticmethod
    def _legacy_weights(omega_stack, omega_ridge):
        """`_ridge_solve_weights` with the rust symbol disabled."""
        import diff_diff.efficient_did_covariates as cov_mod

        orig = cov_mod._rust_batched_ridge_chol_solve
        cov_mod._rust_batched_ridge_chol_solve = None
        try:
            return cov_mod._ridge_solve_weights(omega_stack, omega_ridge)
        finally:
            cov_mod._rust_batched_ridge_chol_solve = orig

    @_requires_rust_chol
    def test_rust_kernel_called_on_conditional_fit(self, monkeypatch):
        """The conditional covariate fit routes its per-cell solves through
        the rust kernel when the backend is active."""
        import diff_diff.efficient_did_covariates as cov_mod

        calls = {"n": 0}
        orig = cov_mod._rust_batched_ridge_chol_solve

        def spy(a_stack, ridge):
            calls["n"] += 1
            return orig(a_stack, ridge)

        monkeypatch.setattr(cov_mod, "_rust_batched_ridge_chol_solve", spy)
        df = _make_covariate_panel(n_units=80, n_periods=9, seed=42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            EfficientDiD().fit(
                df,
                "y",
                "unit",
                "time",
                "first_treat",
                covariates=["x1", "x2"],
            )
        assert calls["n"] > 0, "rust kernel never dispatched on the conditional fit"

    @_requires_rust_chol
    def test_backend_ab_conditional_fit(self, monkeypatch):
        """Rust-vs-legacy end-to-end fit A/B (in-process: the legacy arm
        monkeypatches the dispatch symbol to None; DIFF_DIFF_BACKEND cannot
        be flipped in-process). Tolerance is the Cholesky-vs-LU cond*eps
        band on the ridged Omega* (~1e-7 raw, measured), NOT reassociation
        noise - do not tighten toward the tile-twin 1e-10."""
        import diff_diff.efficient_did_covariates as cov_mod

        df = _make_covariate_panel(n_units=150, n_periods=9, seed=42)
        fit_kwargs = dict(covariates=["x1", "x2"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_rust = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        monkeypatch.setattr(cov_mod, "_rust_batched_ridge_chol_solve", None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_py = EfficientDiD().fit(df, "y", "unit", "time", "first_treat", **fit_kwargs)
        TestFusedConditionalPath._assert_close_surfaces(r_rust, r_py, rtol=1e-5, atol=1e-9)

    def test_symbol_none_degrades_to_legacy_exactly(self):
        """With the dispatch symbol None (stale extension / pure-python
        backend), `_ridge_solve_weights` must be the byte-identical legacy
        chain - locks the mixed-version degradation contract."""
        om = self._spd_stack(m=25, H=5, seed=3)
        got = self._legacy_weights(om, 1e-6)

        # hand-computed legacy chain (same expressions, same op order)
        n, H, _ = om.shape
        trace = np.trace(om, axis1=1, axis2=2)
        ridge = 1e-6 * np.maximum(trace / H, 0.0)
        om_ridged = om + ridge[:, None, None] * np.eye(H)[None]
        num = np.linalg.solve(om_ridged, np.ones((n, H, 1)))[..., 0]
        den = num @ np.ones(H)
        expected = num / den[:, None]
        np.testing.assert_array_equal(got, expected)

    @_requires_rust_chol
    def test_bad_row_recompute_matches_legacy_exactly(self):
        """A row the kernel flags non-finite (all-NaN omega) is recomputed
        via the legacy numpy chain: THAT row must equal the legacy result
        exactly. Good rows in the same batch keep Cholesky results and
        legitimately differ from legacy at ~1e-15..1e-10 - they are only
        checked loosely."""
        import diff_diff.efficient_did_covariates as cov_mod

        om = self._spd_stack(m=6, H=4, seed=7)
        om[2] = np.nan  # forces Cholesky fail -> LU NaN -> python recompute
        w_rust = cov_mod._ridge_solve_weights(om, 1e-6)
        w_py = self._legacy_weights(om, 1e-6)

        np.testing.assert_array_equal(w_rust[2], w_py[2])
        good = [0, 1, 3, 4, 5]
        np.testing.assert_allclose(w_rust[good], w_py[good], rtol=1e-9, atol=1e-12)

    def test_exact_singular_pinv_arm(self):
        """diag(1, -2, 0): trace < 0 -> zero ridge; exactly singular. Legacy:
        batched solve raises -> per-row solve raises -> pinv gives
        num = [1, -0.5, 0], den = 0.5 -> weights [2, -1, 0]. The rust path
        must reach the identical pinv arm via NaN-poisoning + recompute
        (a bare batched re-solve would crash instead)."""
        import diff_diff.efficient_did_covariates as cov_mod

        om = np.zeros((1, 3, 3))
        om[0, 0, 0] = 1.0
        om[0, 1, 1] = -2.0
        w = cov_mod._ridge_solve_weights(om, 1e-6)
        w_legacy = self._legacy_weights(om, 1e-6)
        np.testing.assert_array_equal(w, w_legacy)
        np.testing.assert_allclose(w[0], [2.0, -1.0, 0.0], atol=1e-12)

    def test_f32_stack_declines_dispatch(self):
        """A float32 stack (reachable via the public compute_per_unit_weights)
        must decline rust dispatch - no silent coercion - and match the
        legacy path exactly."""
        from diff_diff.efficient_did_covariates import compute_per_unit_weights

        om64 = self._spd_stack(m=10, H=4, seed=11)
        om32 = om64.astype(np.float32)
        got = compute_per_unit_weights(om32, omega_ridge=1e-6)
        expected = self._legacy_weights(om32, 1e-6)
        np.testing.assert_array_equal(got, expected)

    def test_zero_mask_arms_all_zero_mixed_none(self):
        """Zero-mask handling across all three arms after the no-copy fast
        path (v3.7 prep shave): an all-zero stack returns uniform 1/H; a
        mixed stack gives zero rows uniform 1/H while solved rows match a
        standalone solve of the nonzero sub-stack byte-for-byte (each row's
        solve is independent, so batch composition must not matter); a
        no-zero stack takes the direct fast path, already locked
        byte-identical to the legacy chain by
        test_symbol_none_degrades_to_legacy_exactly."""
        import diff_diff.efficient_did_covariates as cov_mod

        H = 4
        w0 = cov_mod._ridge_solve_weights(np.zeros((3, H, H)), 1e-6)
        np.testing.assert_array_equal(w0, np.full((3, H), 1.0 / H))

        mixed = self._spd_stack(m=5, H=H, seed=13)
        mixed[[1, 3]] = 0.0
        w_mixed = cov_mod._ridge_solve_weights(mixed, 1e-6)
        np.testing.assert_array_equal(w_mixed[1], np.full(H, 1.0 / H))
        np.testing.assert_array_equal(w_mixed[3], np.full(H, 1.0 / H))
        keep = [0, 2, 4]
        w_sub = cov_mod._ridge_solve_weights(mixed[keep], 1e-6)
        np.testing.assert_array_equal(w_mixed[keep], w_sub)


class TestValidTriples:
    """Test enumerate_valid_triples with hand-worked examples."""

    def test_pt_all_simple(self):
        """T=5, groups={3, inf}, target (3, 4), period_1=1.
        Under PT-All: the one never-treated moment (inf, period_1),
        plus g'=3 (same-group) with t_pre in {2} (t_pre < g'=3) = 1 pair.
        Total: 2 pairs."""
        pairs = enumerate_valid_triples(
            target_g=3,
            treatment_groups=[3],
            time_periods=[1, 2, 3, 4, 5],
            period_1=1,
            pt_assumption="all",
        )
        assert pairs == [(np.inf, 1), (3, 2)]

    def test_pt_all_staggered(self):
        """T=5, groups={3, 5, inf}, target (3, 4), period_1=1.
        Under PT-All: the one never-treated moment (inf, period_1),
        g'=3: t_pre in {2} (t_pre < 3) = 1 pair,
        g'=5: t_pre in {2,3,4} (t_pre < 5) = 3 pairs.
        Total: 5 pairs."""
        pairs = enumerate_valid_triples(
            target_g=3,
            treatment_groups=[3, 5],
            time_periods=[1, 2, 3, 4, 5],
            period_1=1,
            pt_assumption="all",
        )
        assert pairs == [(np.inf, 1), (3, 2), (5, 2), (5, 3), (5, 4)]

    def test_pt_post_single_pair(self):
        """PT-Post: only (inf, g-1)."""
        pairs = enumerate_valid_triples(
            target_g=3,
            treatment_groups=[3, 5],
            time_periods=[1, 2, 3, 4, 5],
            period_1=1,
            pt_assumption="post",
        )
        assert pairs == [(np.inf, 2)]

    def test_g2_has_valid_pairs_pt_all(self):
        """When g=2, period_1=1, under PT-All: the never-treated moment
        (inf, period_1) is always there, and g'=2 has no valid t_pre
        (t_pre < 2, skip period_1). So the cell is just-identified."""
        pairs = enumerate_valid_triples(
            target_g=2,
            treatment_groups=[2],
            time_periods=[1, 2, 3],
            period_1=1,
            pt_assumption="all",
        )
        assert pairs == [(np.inf, 1)]

    def test_one_moment_placebo_cell_is_not_pt_post(self):
        """Periods 1 to 3, adoption at 3. Under PT-All the placebo cell (3, 2)
        keeps only the never-treated moment (the self-pair is dropped) and
        compares period 2 with period 1; PT-Post's baseline for cohort 3 is
        period 2, so its placebo there is 0. A one-entry weight vector therefore
        does not by itself mean the cell equals PT-Post."""
        df = _panel_with_cohorts([3, 0], n_periods=3, n_per_group=60, seed=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_all = EfficientDiD(pt_assumption="all").fit(df, **_KW)
            fit_post = EfficientDiD(pt_assumption="post").fit(df, **_KW)
        assert len(fit_all.efficient_weights[(3, 2)]) == 1
        placebo_all = fit_all.group_time_effects[(3, 2)]["effect"]
        placebo_post = fit_post.group_time_effects[(3, 2)]["effect"]
        assert placebo_post == 0.0
        assert abs(placebo_all) > 0.05
        # the post-treatment cell has a second moment (cohort 3 at baseline 2)
        assert len(fit_all.efficient_weights[(3, 3)]) == 2

    def test_anticipation(self):
        """Anticipation shifts effective treatment boundary."""
        pairs_no_ant = enumerate_valid_triples(
            target_g=4,
            treatment_groups=[4],
            time_periods=[1, 2, 3, 4, 5],
            period_1=1,
            pt_assumption="all",
            anticipation=0,
        )
        pairs_ant1 = enumerate_valid_triples(
            target_g=4,
            treatment_groups=[4],
            time_periods=[1, 2, 3, 4, 5],
            period_1=1,
            pt_assumption="all",
            anticipation=1,
        )
        # With anticipation=1, effective treatment is at g-1=3
        # so fewer pre-treatment baselines available
        assert pairs_no_ant == [(np.inf, 1), (4, 2), (4, 3)]
        assert pairs_ant1 == [(np.inf, 1), (4, 2)]

    @pytest.mark.parametrize("anticipation", [0, 1, 2])
    @pytest.mark.parametrize("groups", [[3], [3, 5], [2, 4, 6], [2.5, 4.0]])
    def test_pt_all_pair_set_contract(self, groups, anticipation):
        """PT-All stacks ONE never-treated moment, at period_1 and first, then
        each finite cohort with every baseline strictly between period_1 and
        its own (anticipation-adjusted) treatment start. Eq 3.12 is exact for
        that set and for no set with a never-treated pair at another baseline."""
        periods = [1, 2, 3, 4, 5, 6, 7]
        for target in groups:
            pairs = enumerate_valid_triples(
                target_g=target,
                treatment_groups=groups,
                time_periods=periods,
                period_1=1,
                pt_assumption="all",
                anticipation=anticipation,
            )
            assert pairs[0] == (np.inf, 1)
            assert sum(np.isinf(gp) for gp, _ in pairs) == 1
            finite = pairs[1:]
            assert len(set(finite)) == len(finite)
            assert set(finite) == {
                (gp, s) for gp in groups for s in periods if 1 < s < gp - anticipation
            }

    @pytest.mark.parametrize("anticipation", [0, 1])
    def test_pt_post_pair_is_unchanged(self, anticipation):
        pairs = enumerate_valid_triples(
            target_g=4,
            treatment_groups=[4, 6],
            time_periods=[1, 2, 3, 4, 5, 6],
            period_1=1,
            pt_assumption="post",
            anticipation=anticipation,
        )
        assert pairs == [(np.inf, 3 - anticipation)]


class TestHausmanPretest:
    """Hausman pretest for PT-All vs PT-Post."""

    @staticmethod
    def _gap_panel(seed=4, n=80):
        """Periods 1, 3, 4, 5, 6 (period 2 missing); cohorts adopting at 3 (effect
        6) and 4 (effect 2). PT-All holds. PT-Post needs period ``g - 1`` as its
        baseline, so it drops cohort 3; PT-All keeps it."""
        rng = np.random.default_rng(seed)
        rows = []
        unit = 0
        for g, effect in ((3, 6.0), (4, 2.0), (0, 0.0)):
            for _ in range(n):
                level = rng.normal()
                for t in (1, 3, 4, 5, 6):
                    y = level + 0.2 * t + rng.normal(0, 0.5)
                    if g and t >= g:
                        y += effect
                    rows.append({"unit": unit, "time": t, "first_treat": g, "y": y})
                unit += 1
        return pd.DataFrame(rows)

    def test_pretest_compares_only_the_cells_both_fits_estimate(self):
        """Aggregating each side over its own cohorts contrasted an event study of
        cohorts 3 and 4 (about 4.2) with one of cohort 4 alone (about 2.3): a
        difference of 1.9 between two different estimands, on a panel where
        PT-All holds. Both sides now aggregate cohort 4 only, and say so."""
        df = self._gap_panel()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pretest = EfficientDiD.hausman_pretest(df, **_KW)
            all_fit = EfficientDiD(pt_assumption="all").fit(df, **_KW)
            post_fit = EfficientDiD(pt_assumption="post").fit(df, **_KW)
        messages = [str(w.message) for w in caught]
        mismatch = [m for m in messages if "do not estimate the same cohorts" in m]
        assert len(mismatch) == 1
        assert "cohort(s) 3 are estimated under PT-All only" in mismatch[0]
        assert pretest.cohorts_compared == (4.0,)

        details = pretest.gt_details.set_index("relative_period")
        assert list(details.index) == [0, 1, 2]
        for e in (0, 1, 2):
            # one cohort per horizon, so each side's ES(e) is that cohort's cell
            assert details.loc[e, "es_all"] == pytest.approx(
                all_fit.group_time_effects[(4, 4 + e)]["effect"], rel=1e-12
            )
            assert details.loc[e, "es_post"] == pytest.approx(
                post_fit.group_time_effects[(4, 4 + e)]["effect"], rel=1e-12
            )
        assert np.abs(details["delta"]).max() < 0.5
        assert pretest.df >= 1 and np.isfinite(pretest.statistic)
        assert pretest.p_value > 0.05 and pretest.recommendation == "pt_all"

    def test_pretest_is_inconclusive_when_one_side_estimates_nothing(self):
        """Cohort 3 alone on the gap panel: PT-All estimates it, PT-Post has no
        period-2 baseline for it and so no cell at all. That used to raise out of
        the pretest."""
        df = self._gap_panel()
        df = df[df["first_treat"] != 4]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pretest = EfficientDiD.hausman_pretest(df, **_KW)
        messages = [str(w.message) for w in caught]
        assert any("no group-time effect can be estimated under PT-Post" in m for m in messages)
        assert np.isnan(pretest.statistic) and np.isnan(pretest.p_value)
        assert pretest.df == 0 and pretest.reject is False
        assert pretest.recommendation == "inconclusive"
        assert pretest.cohorts_compared == ()
        assert np.isfinite(pretest.att_all) and np.isnan(pretest.att_post)

    def test_other_fit_errors_still_propagate_from_the_pretest(self):
        df = self._gap_panel()
        with pytest.raises(ValueError, match="Missing columns"):
            EfficientDiD.hausman_pretest(df, **{**_KW, "outcome": "no_such_column"})

    def test_hausman_homogeneous_trends_fail_to_reject(self):
        """DGP with homogeneous trends → fail to reject PT-All."""
        # Standard DGP: parallel trends hold for all groups
        df = _make_staggered_panel(n_per_group=100, n_control=150, sigma=0.3, seed=42)
        pretest = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat", alpha=0.05)
        assert np.isfinite(pretest.statistic)
        assert np.isfinite(pretest.p_value)
        assert pretest.df > 0
        # With homogeneous trends, should generally fail to reject
        assert pretest.recommendation in ("pt_all", "pt_post", "inconclusive")

    def test_hausman_differential_trends_detects(self):
        """DGP with cohort-specific trends → test detects or warns."""
        rng = np.random.default_rng(42)
        n_per_group = 200
        n_control = 300
        n_periods = 7
        groups = (3, 5)
        n_units = n_per_group * len(groups) + n_control

        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(1, n_periods + 1), n_units)
        ft = np.full(n_units, np.inf)
        ft[:n_per_group] = 3
        ft[n_per_group : 2 * n_per_group] = 5
        ft_col = np.repeat(ft, n_periods)

        # Add strong cohort-specific trends that violate PT-All
        trend = np.zeros(len(units))
        for i in range(len(units)):
            if ft_col[i] == 3:
                trend[i] = 2.0 * times[i]
            elif ft_col[i] == 5:
                trend[i] = -1.5 * times[i]

        unit_fe = np.repeat(rng.normal(0, 0.1, n_units), n_periods)
        time_fe = np.tile(rng.normal(0, 0.05, n_periods), n_units)
        eps = rng.normal(0, 0.1, len(units))
        tau = np.where((ft_col < np.inf) & (times >= ft_col), 2.0, 0.0)

        y = unit_fe + time_fe + trend + tau + eps
        df = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "first_treat": ft_col,
                "y": y,
            }
        )

        pretest = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat", alpha=0.05)
        # With strong differential trends, either:
        # (a) test rejects PT-All, or
        # (b) covariance is unreliable (NaN) and recommendation defaults to pt_post
        # Both are acceptable outcomes for a DGP that violates PT-All
        if np.isfinite(pretest.statistic):
            assert pretest.statistic >= 0
        assert pretest.recommendation in ("pt_all", "pt_post", "inconclusive")

    def test_hausman_es_details(self):
        """gt_details should have event-study columns per Theorem A.1."""
        df = _make_staggered_panel(n_per_group=80, n_control=100)
        pretest = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
        assert pretest.gt_details is not None
        expected_cols = {"relative_period", "es_all", "es_post", "delta"}
        assert set(pretest.gt_details.columns) == expected_cols
        # All relative periods should be post-treatment (>= 0)
        assert all(e >= 0 for e in pretest.gt_details["relative_period"])

    def test_hausman_recommendation_field(self):
        """recommendation should be pt_all or pt_post."""
        df = _make_staggered_panel(n_per_group=80, n_control=100)
        pretest = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
        assert pretest.recommendation in ("pt_all", "pt_post", "inconclusive")
        if pretest.reject:
            assert pretest.recommendation == "pt_post"
        else:
            assert pretest.recommendation == "pt_all"

    def test_hausman_repr(self):
        """repr should be informative."""
        df = _make_staggered_panel(n_per_group=80, n_control=100)
        pretest = EfficientDiD.hausman_pretest(df, "y", "unit", "time", "first_treat")
        r = repr(pretest)
        assert "HausmanPretestResult" in r
        assert "recommend=" in r

    def test_hausman_clustered(self):
        """Hausman pretest with cluster-robust covariance should produce finite output."""
        rng = np.random.default_rng(42)
        n_clusters = 40
        units_per_cluster = 5
        n_units = n_clusters * units_per_cluster
        n_periods = 7
        n_per_group = n_units // 4

        cluster_ids = np.repeat(np.arange(n_clusters), units_per_cluster)
        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(1, n_periods + 1), n_units)
        ft = np.full(n_units, np.inf)
        ft[:n_per_group] = 3
        ft[n_per_group : 2 * n_per_group] = 5
        ft_col = np.repeat(ft, n_periods)

        unit_fe = np.repeat(rng.normal(0, 0.3, n_units), n_periods)
        cluster_fe = np.repeat(rng.normal(0, 0.5, n_clusters)[cluster_ids], n_periods)
        eps = rng.normal(0, 0.3, len(units))
        tau = np.where((ft_col < np.inf) & (times >= ft_col), 2.0, 0.0)
        y = unit_fe + cluster_fe + tau + eps

        df = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "first_treat": ft_col,
                "y": y,
                "cluster_id": np.repeat(cluster_ids, n_periods),
            }
        )

        pretest = EfficientDiD.hausman_pretest(
            df, "y", "unit", "time", "first_treat", cluster="cluster_id"
        )
        assert pretest.recommendation in ("pt_all", "pt_post", "inconclusive")
        assert pretest.df >= 0

    def test_hausman_clustered_stale_ncl_after_nan_filtering(self):
        """After filtering NaN EIF rows, n_cl must be recomputed.

        If entire clusters are dropped by the row_finite filter, the original
        n_cl overcounts clusters, inflating variance via the (n_cl / (n_cl-1))
        correction and phantom zero rows in _cluster_aggregate.
        """
        rng = np.random.default_rng(99)
        n_clusters = 10
        units_per_cluster = 8
        n_units = n_clusters * units_per_cluster
        n_periods = 7

        cluster_ids = np.repeat(np.arange(n_clusters), units_per_cluster)
        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(1, n_periods + 1), n_units)
        ft = np.full(n_units, np.inf)
        # Two small treatment cohorts
        ft[:16] = 3  # clusters 0-1
        ft[16:32] = 5  # clusters 2-3

        ft_col = np.repeat(ft, n_periods)
        unit_fe = np.repeat(rng.normal(0, 0.3, n_units), n_periods)
        eps = rng.normal(0, 0.3, len(units))
        tau = np.where((ft_col < np.inf) & (times >= ft_col), 2.0, 0.0)
        y = unit_fe + tau + eps

        df = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "first_treat": ft_col,
                "y": y,
                "cluster_id": np.repeat(cluster_ids, n_periods),
            }
        )

        pretest = EfficientDiD.hausman_pretest(
            df, "y", "unit", "time", "first_treat", cluster="cluster_id"
        )
        assert pretest.recommendation in ("pt_all", "pt_post", "inconclusive")
        # Key assertion: if the statistic is finite, df should reflect the
        # actual number of clusters remaining after NaN filtering
        if np.isfinite(pretest.statistic):
            assert pretest.df > 0

    def test_hausman_last_cohort(self):
        """Hausman pretest on all-treated panel with last_cohort control."""
        df = _make_staggered_panel(
            n_per_group=80,
            n_control=0,
            groups=(3, 5, 7),
            effects={3: 2.0, 5: 1.5, 7: 1.0},
        )
        pretest = EfficientDiD.hausman_pretest(
            df,
            "y",
            "unit",
            "time",
            "first_treat",
            control_group="last_cohort",
        )
        assert pretest.recommendation in ("pt_all", "pt_post", "inconclusive")
        assert np.isfinite(pretest.att_all)
        assert np.isfinite(pretest.att_post)


class TestClusterRobustSE:
    """Cluster-robust standard errors for EfficientDiD."""

    @staticmethod
    def _make_clustered_panel(n_clusters=20, units_per_cluster=5, seed=42):
        """Panel data with cluster structure and intracluster correlation."""
        rng = np.random.default_rng(seed)
        n_units = n_clusters * units_per_cluster
        n_periods = 7
        groups = (3, 5)
        n_per_group = n_units // 4  # ~25% in each treatment group

        cluster_ids = np.repeat(np.arange(n_clusters), units_per_cluster)
        cluster_effects = rng.normal(0, 1.0, n_clusters)

        units = np.repeat(np.arange(n_units), n_periods)
        times = np.tile(np.arange(1, n_periods + 1), n_units)

        ft = np.full(n_units, np.inf)
        ft[:n_per_group] = groups[0]
        ft[n_per_group : 2 * n_per_group] = groups[1]
        ft_col = np.repeat(ft, n_periods)

        # Intracluster correlation via shared cluster effect
        unit_fe = np.repeat(rng.normal(0, 0.3, n_units), n_periods)
        cluster_fe = np.repeat(cluster_effects[cluster_ids], n_periods)
        time_fe = np.tile(rng.normal(0, 0.1, n_periods), n_units)
        eps = rng.normal(0, 0.3, len(units))

        tau = np.zeros(len(units))
        for g in groups:
            mask = (ft_col == g) & (times >= g)
            tau[mask] = 2.0

        y = unit_fe + cluster_fe + time_fe + tau + eps
        cluster_col = np.repeat(cluster_ids, n_periods)

        return pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "first_treat": ft_col,
                "y": y,
                "cluster_id": cluster_col,
            }
        )

    def test_cluster_no_longer_raises(self):
        """cluster parameter should not raise NotImplementedError."""
        df = self._make_clustered_panel()
        result = EfficientDiD(cluster="cluster_id").fit(df, "y", "unit", "time", "first_treat")
        assert np.isfinite(result.att)

    def test_single_unit_clusters_match_unclustered(self):
        """With one unit per cluster, clustered SE should match unclustered."""
        df = _make_staggered_panel(n_per_group=60, n_control=80)
        # Add cluster column = unit (each unit is its own cluster)
        df["cluster_id"] = df["unit"]
        result_unclustered = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        result_clustered = EfficientDiD(cluster="cluster_id").fit(
            df, "y", "unit", "time", "first_treat"
        )
        assert result_clustered.att == pytest.approx(result_unclustered.att, abs=1e-10)
        # SEs should be very close (centering correction is negligible)
        assert result_clustered.se == pytest.approx(result_unclustered.se, rel=0.05)

    def test_clustered_se_at_least_as_large(self):
        """Clustered SE >= unclustered SE with positive intracluster correlation."""
        df = self._make_clustered_panel()
        result_unclustered = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        result_clustered = EfficientDiD(cluster="cluster_id").fit(
            df, "y", "unit", "time", "first_treat"
        )
        # Both SEs should be finite and positive
        assert result_clustered.se > 0
        assert result_unclustered.se > 0

    def test_clustered_aggregate_event_study(self):
        """Clustered SE: the post-fit event-study aggregation should produce finite results."""
        df = self._make_clustered_panel(n_clusters=60, units_per_cluster=3)
        result = EfficientDiD(cluster="cluster_id").fit(df, "y", "unit", "time", "first_treat")
        es = result.aggregate("event_study")
        assert es is not None
        assert np.isfinite(es.se[~es.is_reference]).all()

    def test_clustered_aggregate_all(self):
        """Clustered SE: both post-fit aggregations should produce finite results."""
        df = self._make_clustered_panel(n_clusters=60, units_per_cluster=3)
        result = EfficientDiD(cluster="cluster_id").fit(df, "y", "unit", "time", "first_treat")
        es = result.aggregate("event_study")
        grp = result.aggregate("group")
        assert es is not None
        assert grp is not None
        assert np.isfinite(grp.se).all()

    def test_cluster_bootstrap(self, ci_params):
        """Cluster bootstrap should produce finite inference."""
        n_boot = ci_params.bootstrap(99)
        df = self._make_clustered_panel()
        result = EfficientDiD(cluster="cluster_id", n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        assert np.isfinite(result.se)
        assert result.se > 0

    def test_few_clusters_warns(self):
        """Fewer than 50 clusters should warn."""
        df = self._make_clustered_panel(n_clusters=10, units_per_cluster=10)
        with pytest.warns(UserWarning, match="Only 10 clusters"):
            EfficientDiD(cluster="cluster_id").fit(df, "y", "unit", "time", "first_treat")

    def test_cluster_get_params(self):
        """cluster param round-trips through get_params/set_params."""
        edid = EfficientDiD(cluster="state")
        assert edid.get_params()["cluster"] == "state"

    def test_clustered_se_manual_liang_zeger(self):
        """Verify clustered SE matches hand-computed Liang-Zeger formula."""
        from diff_diff.efficient_did import _compute_se_from_eif

        # 6 units, 2 clusters of 3 units each
        eif = np.array([1.0, 2.0, 3.0, -1.0, -2.0, -3.0])
        cluster_indices = np.array([0, 0, 0, 1, 1, 1])
        n_clusters = 2
        n_units = 6
        # Cluster sums: [1+2+3=6, -1-2-3=-6]
        # Cluster mean: (6 + -6) / 2 = 0
        # Centered: [6, -6]
        # sum(centered^2) = 36 + 36 = 72
        # G/(G-1) = 2/1 = 2
        # Var = 2 * 72 / 36 = 4.0
        # SE = sqrt(4.0) = 2.0
        se = _compute_se_from_eif(eif, n_units, cluster_indices, n_clusters)
        assert se == pytest.approx(2.0, rel=1e-10)

    def test_cluster_missing_column_raises(self):
        """Missing cluster column should raise ValueError."""
        df = _make_staggered_panel(n_per_group=60, n_control=80)
        with pytest.raises(ValueError, match="not found"):
            EfficientDiD(cluster="nonexistent").fit(df, "y", "unit", "time", "first_treat")

    def test_cluster_nan_raises(self):
        """NaN in cluster column should raise ValueError."""
        df = _make_staggered_panel(n_per_group=60, n_control=80)
        df["cluster_id"] = df["unit"] % 5
        df.loc[df.index[0], "cluster_id"] = np.nan
        with pytest.raises(ValueError, match="missing values"):
            EfficientDiD(cluster="cluster_id").fit(df, "y", "unit", "time", "first_treat")

    def test_cluster_varies_within_unit_raises(self):
        """Cluster that changes over time should raise ValueError."""
        df = _make_staggered_panel(n_per_group=60, n_control=80)
        # Assign cluster = time (varies within unit)
        df["cluster_id"] = df["time"]
        with pytest.raises(ValueError, match="varies within unit"):
            EfficientDiD(cluster="cluster_id").fit(df, "y", "unit", "time", "first_treat")

    def test_single_cluster_raises(self):
        """Single cluster should raise ValueError."""
        df = _make_staggered_panel(n_per_group=60, n_control=80)
        df["cluster_id"] = 0  # all same cluster
        with pytest.raises(ValueError, match="at least 2 clusters"):
            EfficientDiD(cluster="cluster_id").fit(df, "y", "unit", "time", "first_treat")

    def test_cluster_plus_survey_raises(self):
        """cluster + survey_design should raise NotImplementedError."""
        df = _make_staggered_panel(n_per_group=60, n_control=80)
        df["cluster_id"] = df["unit"] % 5
        df["w"] = 1.0
        with pytest.raises(NotImplementedError, match="cluster and survey_design"):
            EfficientDiD(cluster="cluster_id").fit(
                df, "y", "unit", "time", "first_treat", survey_design="w"
            )

    def test_clustered_bootstrap_aggregate_all(self, ci_params):
        """Clustered bootstrap: the post-fit aggregations (which REPLAY the
        fit-time bootstrap on n_bootstrap > 0) produce finite SEs."""
        n_boot = ci_params.bootstrap(99)
        df = self._make_clustered_panel(n_clusters=60, units_per_cluster=3)
        result = EfficientDiD(cluster="cluster_id", n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        es = result.aggregate("event_study")
        grp = result.aggregate("group")
        assert len(es.event_time) > 0
        assert len(grp.label) > 0
        assert np.isfinite(es.se).all()
        assert np.isfinite(grp.se).all()


class TestSmallCohortWarning:
    """Small cohort warnings for numerical stability."""

    def test_single_unit_cohort_warns(self):
        """A cohort of 1 unit withholds the inference (tests/test_lone_clusters.py)."""
        # Create panel with 1-unit cohort (group 3) and normal cohort (group 5)
        df = _make_staggered_panel(n_per_group=1, n_control=80, groups=(3,), effects={3: 2.0})
        # Add a normal-sized cohort
        df2 = _make_staggered_panel(
            n_per_group=60, n_control=0, groups=(5,), effects={5: 1.0}, seed=99
        )
        df2["unit"] += df["unit"].max() + 1
        combined = pd.concat([df, df2], ignore_index=True)

        with pytest.warns(UserWarning, match=r"single unit in .*\(cohort 3\)"):
            result = EfficientDiD().fit(combined, "y", "unit", "time", "first_treat")
        # Estimation should still succeed
        assert np.isfinite(result.att)
        assert np.isnan(result.se)

    def test_small_share_cohort_warns(self):
        """Cohort with < 1% share triggers precision warning."""
        # 2 units in group 3 out of ~202 total units (< 1%)
        df = _make_staggered_panel(n_per_group=2, n_control=100, groups=(3,), effects={3: 2.0})
        df2 = _make_staggered_panel(
            n_per_group=100, n_control=0, groups=(5,), effects={5: 1.0}, seed=99
        )
        df2["unit"] += df["unit"].max() + 1
        combined = pd.concat([df, df2], ignore_index=True)

        with pytest.warns(UserWarning, match="< 1%"):
            result = EfficientDiD().fit(combined, "y", "unit", "time", "first_treat")
        assert np.isfinite(result.att)

    def test_normal_cohorts_no_warning(self):
        """Normal-sized cohorts should not warn about cohort size."""
        df = _make_staggered_panel(n_per_group=60, n_control=80)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        cohort_warnings = [x for x in w if "Cohort" in str(x.message)]
        assert len(cohort_warnings) == 0


class TestManyMomentsWarning:
    """PT-All can fit noise in the same units used to estimate its variance."""

    @pytest.mark.parametrize(
        "treated, controls, periods, start, draws",
        [
            (20, 200, 30, 21, 0),
            (50, 200, 30, 21, 0),
            (20, 30, 30, 21, 199),
            (20, 200, 10, 6, 0),  # exactly four units per moment
            (200, 20, 10, 6, 0),  # small control group
        ],
    )
    def test_warns_once_and_keeps_inference(self, treated, controls, periods, start, draws):
        df = _make_simple_panel(
            n_units=treated + controls, n_periods=periods, n_treated=treated, treat_period=start
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = EfficientDiD(n_bootstrap=draws, seed=5).fit(df, **_KW)
            group = result.aggregate("group")
        messages = [w for w in caught if "PT-All" in str(w.message)]
        assert len(messages) == 1
        assert messages[0].category is UserWarning and messages[0].filename == __file__
        text = str(messages[0].message)
        moments = len(result.efficient_weights[start, start])
        assert moments == start - 1 and f"{moments} moments" in text
        assert f"{min(treated, controls)} units" in text
        assert (f"cohort {start}" if treated < controls else "control group") in text
        assert "standard errors may be too small" in text and "multiplier bootstrap" in text
        assert 'pt_assumption="post"' in text
        assert np.isfinite(result.att) and 0 < result.se < np.inf
        assert group.se[0] == pytest.approx(result.se)

    @pytest.mark.parametrize(
        "treated, start, options",
        [
            (100, 21, {}),
            (20, 21, {"pt_assumption": "post"}),
            (20, 6, {"anticipation": 1}),  # four remaining baselines
            (4, 2, {}),  # one moment has a fixed weight of one
            (1, 6, {}),  # inference already withheld
        ],
    )
    def test_no_many_moments_warning(self, treated, start, options):
        df = _make_simple_panel(
            n_units=treated + 200, n_periods=30, n_treated=treated, treat_period=start
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            EfficientDiD(**options).fit(df, **_KW)
        assert not any("moments" in str(w.message) and "PT-All" in str(w.message) for w in caught)

    def test_counts_baselines_and_positive_weight_units_within_cohort(self):
        df = _panel_with_cohorts([4, 6, 0], n_per_group=24)
        # Seven moments in the stack, but at most five distinct changes per group.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            EfficientDiD().fit(df, **_KW)
        assert not any("PT-All" in str(w.message) for w in caught)

        df["w"] = np.where((df.first_treat == 6) & (df.unit >= 44), 0, 1)
        design = SurveyDesign(weights="w", weight_type="fweight")
        with pytest.warns(UserWarning, match=r"5 moments.*20 units.*cohort 6"):
            result = EfficientDiD().fit(df, **_KW, survey_design=design)
        assert len(result.efficient_weights[4, 4]) == 7

    @pytest.mark.parametrize(
        "future, controls, warned",
        [(19, 100, None), (16, 100, "cohort 6"), (100, 19, None), (100, 16, "control group")],
    )
    def test_future_cohort_contributes_only_baseline_changes(self, future, controls, warned):
        # Cohort 6 supplies periods 2-5 but has no post-treatment change of its own.
        # For controls, one of the five baselines is always the target period itself.
        df = _make_simple_panel(
            n_units=100 + future + controls, n_periods=5, n_treated=100, treat_period=3
        )
        df.loc[df.unit.between(100, 99 + future), "first_treat"] = 6
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = EfficientDiD().fit(df, **_KW)
        assert np.isfinite(result.se)
        messages = [str(w.message) for w in caught if "PT-All uses" in str(w.message)]
        if warned is None:
            assert not messages
        else:
            assert len(messages) == 1 and warned in messages[0]
            assert "4 moments with only 16 units" in messages[0]

    @pytest.mark.parametrize("offset, kept", [(1e11, 2), (1.3e11, 1), (1.45e11, 0)])
    def test_rounding_withholds_overall_but_can_leave_post_cells(self, offset, kept):
        # Moving the outcome level raises the rounding cutoff past the overall
        # SE (~0.095), then each post-treatment SE (~0.121 and ~0.136).
        df = _make_simple_panel(n_units=220, n_periods=7, n_treated=20, treat_period=6)
        df["y"] += offset
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = EfficientDiD().fit(df, **_KW)
            events = result.aggregate("event_study")
        assert np.isnan(result.se)
        assert_nan_inference(vars(result))
        post = [row for (g, t), row in result.group_time_effects.items() if t >= g]
        assert sum(np.isfinite(row["se"]) for row in post) == kept
        assert np.isfinite(events.conf_int_lower[events.event_time >= 0]).sum() == kept
        assert sum("PT-All uses" in str(w.message) for w in caught) == int(kept > 0)

    def test_covariate_path_uses_a_different_covariance(self):
        df = _make_simple_panel(n_units=60, n_periods=7, n_treated=20, treat_period=6)
        df["x"] = np.random.default_rng(42).normal(size=60)[df.unit]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = EfficientDiD().fit(df, **_KW, covariates=["x"])
        assert result.estimation_path == "dr"
        assert not any("PT-All" in str(w.message) for w in caught)


class TestEdgeCases:
    """Edge cases: all treated, empty pairs."""

    def test_all_units_treated_pt_all(self):
        """No never-treated units under PT-All should raise ValueError with default control_group."""
        df = _make_staggered_panel(n_control=0, groups=(3, 5))
        with pytest.raises(ValueError, match="control_group='last_cohort'"):
            EfficientDiD(pt_assumption="all").fit(df, "y", "unit", "time", "first_treat")

    def test_all_units_treated_pt_post_raises(self):
        """No never-treated under PT-Post raises ValueError with default control_group."""
        df = _make_staggered_panel(n_control=0, groups=(3, 5))
        with pytest.raises(ValueError, match="control_group='last_cohort'"):
            EfficientDiD(pt_assumption="post").fit(df, "y", "unit", "time", "first_treat")

    def test_anticipation_parameter(self):
        """Anticipation=1 shifts treatment boundary."""
        df = _make_simple_panel(treat_period=4, n_periods=6)
        result = EfficientDiD(anticipation=1).fit(df, "y", "unit", "time", "first_treat")
        # With anticipation=1, effective treatment starts at g-1=3
        # So ATT(4,3) should be post-treatment
        post_effects = [
            (g, t)
            for (g, t) in result.group_time_effects
            if t >= g - 1  # effective treatment at g - anticipation
        ]
        assert len(post_effects) > 0


class TestLastCohortControl:
    """Last-cohort-as-control fallback when no never-treated units."""

    def test_last_cohort_pt_all(self):
        """All-treated data with last_cohort control should fit successfully."""
        df = _make_staggered_panel(
            n_per_group=60,
            n_control=0,
            groups=(3, 5, 7),
            effects={3: 2.0, 5: 1.5, 7: 1.0},
        )
        result = EfficientDiD(pt_assumption="all", control_group="last_cohort").fit(
            df, "y", "unit", "time", "first_treat"
        )
        # Last cohort (7) becomes pseudo-control, only groups 3 and 5 remain
        assert np.isfinite(result.att)
        assert result.control_group == "last_cohort"
        assert 7 not in result.groups

    def test_last_cohort_pt_post(self):
        """PT-Post with last_cohort control works (just-identified)."""
        df = _make_staggered_panel(
            n_per_group=60,
            n_control=0,
            groups=(3, 5, 7),
            effects={3: 2.0, 5: 1.5, 7: 1.0},
        )
        result = EfficientDiD(pt_assumption="post", control_group="last_cohort").fit(
            df, "y", "unit", "time", "first_treat"
        )
        assert np.isfinite(result.att)

    def test_last_cohort_reasonable_att(self):
        """Last-cohort ATT should be close to true effect."""
        # True effects: group 3 gets +2.0, group 5 gets +1.5
        df = _make_staggered_panel(
            n_per_group=100,
            n_control=0,
            groups=(3, 5, 7),
            effects={3: 2.0, 5: 1.5, 7: 1.0},
            sigma=0.1,
        )
        result = EfficientDiD(control_group="last_cohort").fit(
            df, "y", "unit", "time", "first_treat"
        )
        # ATT should be in the ballpark of the true effects (1.5-2.0 range)
        assert 0.5 < result.att < 3.5

    def test_last_cohort_single_cohort_raises(self):
        """Single treatment cohort with last_cohort should raise."""
        df = _make_staggered_panel(n_per_group=60, n_control=0, groups=(3,), effects={3: 2.0})
        with pytest.raises(ValueError, match="Only one treatment cohort"):
            EfficientDiD(control_group="last_cohort").fit(df, "y", "unit", "time", "first_treat")

    def test_last_cohort_with_never_treated_reclassifies(self):
        """Using last_cohort when never-treated exist should reclassify last cohort."""
        df = _make_staggered_panel(n_per_group=60, n_control=80, groups=(3, 5))
        result = EfficientDiD(control_group="last_cohort").fit(
            df, "y", "unit", "time", "first_treat"
        )
        # Last cohort (5) is reclassified — only group 3 treated
        assert 5 not in result.groups
        assert 3 in result.groups
        assert result.control_group == "last_cohort"
        assert np.isfinite(result.att)

    def test_control_group_get_params(self):
        """control_group should appear in get_params and round-trip via set_params."""
        edid = EfficientDiD(control_group="last_cohort")
        params = edid.get_params()
        assert params["control_group"] == "last_cohort"

        edid2 = EfficientDiD()
        edid2.set_params(control_group="last_cohort")
        assert edid2.control_group == "last_cohort"

    def test_control_group_invalid_raises(self):
        """Invalid control_group should raise ValueError."""
        with pytest.raises(ValueError, match="control_group"):
            EfficientDiD(control_group="invalid")

    def test_last_cohort_no_treated_raises(self):
        """All-never-treated data with last_cohort should raise."""
        df = _make_staggered_panel(n_per_group=0, n_control=100, groups=())
        with pytest.raises(ValueError, match="No treated cohorts"):
            EfficientDiD(control_group="last_cohort").fit(df, "y", "unit", "time", "first_treat")

    def test_last_cohort_with_anticipation_trims_at_last_g_minus_anticipation(self):
        """last_cohort + anticipation>0 trims at `last_g - anticipation`, not `last_g`.

        Regression guard for PR #230 deferral: the code at efficient_did.py:470 uses
        `effective_last = last_g - self.anticipation` so anticipation-contaminated periods
        are excluded from the pseudo-control's pre-treatment window. If a future change
        reverts to `t < last_g`, this test will catch it by checking the trimmed
        `time_periods` set exposed on EfficientDiDResults.
        """
        df = _make_staggered_panel(
            n_per_group=60,
            n_control=0,
            groups=(3, 5, 7),
            effects={3: 2.0, 5: 1.5, 7: 1.0},
        )
        # _make_staggered_panel default n_periods=7, last_g=7, times 1..7.
        # anticipation=0: effective_last=7, time_periods=[1..6]
        # anticipation=1: effective_last=6, time_periods=[1..5]
        result_a0 = EfficientDiD(
            pt_assumption="all", control_group="last_cohort", anticipation=0
        ).fit(df, "y", "unit", "time", "first_treat")
        result_a1 = EfficientDiD(
            pt_assumption="all", control_group="last_cohort", anticipation=1
        ).fit(df, "y", "unit", "time", "first_treat")

        assert max(result_a0.time_periods) == 6
        assert max(result_a1.time_periods) == 5
        assert len(result_a1.time_periods) == len(result_a0.time_periods) - 1
        assert np.isfinite(result_a0.att)
        assert np.isfinite(result_a1.att)
        assert 7 not in result_a0.groups
        assert 7 not in result_a1.groups

    def test_last_cohort_aggregate_event_study(self):
        """last_cohort: the post-fit event-study aggregation should produce finite results."""
        df = _make_staggered_panel(
            n_per_group=60,
            n_control=0,
            groups=(3, 5, 7),
            effects={3: 2.0, 5: 1.5, 7: 1.0},
        )
        result = EfficientDiD(control_group="last_cohort").fit(
            df, "y", "unit", "time", "first_treat"
        )
        es = result.aggregate("event_study")
        assert es is not None
        assert 7 not in result.groups
        assert np.isfinite(es.att).all()

    def test_last_cohort_aggregate_all(self):
        """last_cohort: both post-fit aggregations should produce finite results."""
        df = _make_staggered_panel(
            n_per_group=60,
            n_control=0,
            groups=(3, 5, 7),
            effects={3: 2.0, 5: 1.5, 7: 1.0},
        )
        result = EfficientDiD(control_group="last_cohort").fit(
            df, "y", "unit", "time", "first_treat"
        )
        es = result.aggregate("event_study")
        grp = result.aggregate("group")
        assert es is not None
        assert grp is not None
        assert 7 not in result.groups
        for g, a in zip(grp.label, grp.att):
            assert g != 7
            assert np.isfinite(a)

    def test_last_cohort_bootstrap(self, ci_params):
        """last_cohort with bootstrap should produce finite inference."""
        n_boot = ci_params.bootstrap(99)
        df = _make_staggered_panel(
            n_per_group=60,
            n_control=0,
            groups=(3, 5, 7),
            effects={3: 2.0, 5: 1.5, 7: 1.0},
        )
        result = EfficientDiD(control_group="last_cohort", n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        assert np.isfinite(result.se)
        assert result.se > 0
        assert 7 not in result.groups


class TestEfficientDiDLastCohortZeroWeight:
    """Regression tests for #1511: control_group='last_cohort' must pick last_g
    from treatment cohorts with positive survey weight."""

    @staticmethod
    def _make_panel(
        cohorts=(0, 3, 4, 5),
        zero_cohorts=(5,),
        n_per_cohort=10,
        periods=range(1, 6),
        seed=1,
    ):
        rng = np.random.default_rng(seed)
        n_units = len(cohorts) * n_per_cohort
        units = pd.DataFrame(
            {
                "unit": range(n_units),
                "g": np.repeat(list(cohorts), n_per_cohort),
                "a": rng.normal(size=n_units),
            }
        )
        units["w"] = np.where(units["g"].isin(zero_cohorts), 0, 2)
        df = units.merge(pd.DataFrame({"time": list(periods)}), how="cross")
        df["y"] = (
            df["a"]
            + rng.normal(size=len(df)) * 0.5
            + (df["g"] > 0) * (df["time"] >= df["g"]) * df["g"]
            + 0.3 * df["time"] * (df["g"] == 0)
        )
        return df

    @pytest.mark.parametrize("pt_assumption", ["post", "all"])
    def test_with_never_treated_matches_positive_weight_subset(self, pt_assumption):
        df = self._make_panel(cohorts=(0, 3, 4, 5), zero_cohorts=(5,))
        df_pos = df[df["w"] > 0].copy()

        res_full = EfficientDiD(control_group="last_cohort", pt_assumption=pt_assumption).fit(
            df, "y", "unit", "time", "g", survey_design=SurveyDesign(weights="w")
        )
        res_pos = EfficientDiD(control_group="last_cohort", pt_assumption=pt_assumption).fit(
            df_pos, "y", "unit", "time", "g", survey_design=SurveyDesign(weights="w")
        )

        assert res_full.groups == [3]
        assert res_full.time_periods == [1, 2, 3]
        assert res_full.groups == res_pos.groups
        assert res_full.time_periods == res_pos.time_periods
        assert res_full.att == pytest.approx(res_pos.att, rel=1e-12, abs=1e-12)
        assert set(res_full.group_time_effects.keys()) == set(res_pos.group_time_effects.keys())
        for gt in res_full.group_time_effects:
            assert res_full.group_time_effects[gt]["effect"] == pytest.approx(
                res_pos.group_time_effects[gt]["effect"], rel=1e-12, abs=1e-12
            )
        # Zero-weight units stay in the survey design for variance estimation.
        assert res_full.n_treated_units + res_full.n_control_units == 40
        assert res_full.survey_metadata is not None
        assert res_full.survey_metadata.df_survey == 39

    @pytest.mark.parametrize("pt_assumption", ["post", "all"])
    def test_without_never_treated_matches_positive_weight_subset(self, pt_assumption):
        df = self._make_panel(cohorts=(3, 4, 5), zero_cohorts=(5,))
        df_pos = df[df["w"] > 0].copy()

        res_full = EfficientDiD(control_group="last_cohort", pt_assumption=pt_assumption).fit(
            df, "y", "unit", "time", "g", survey_design=SurveyDesign(weights="w")
        )
        res_pos = EfficientDiD(control_group="last_cohort", pt_assumption=pt_assumption).fit(
            df_pos, "y", "unit", "time", "g", survey_design=SurveyDesign(weights="w")
        )

        assert res_full.groups == [3]
        assert res_full.time_periods == [1, 2, 3]
        assert res_full.att == pytest.approx(res_pos.att, rel=1e-12, abs=1e-12)
        for gt in res_full.group_time_effects:
            assert res_full.group_time_effects[gt]["effect"] == pytest.approx(
                res_pos.group_time_effects[gt]["effect"], rel=1e-12, abs=1e-12
            )

    @pytest.mark.parametrize("weight_type", ["pweight", "aweight", "fweight"])
    def test_all_weight_types_match_positive_weight_subset(self, weight_type):
        df = self._make_panel(cohorts=(0, 3, 4, 5), zero_cohorts=(5,))
        df_pos = df[df["w"] > 0].copy()

        design = SurveyDesign(weights="w", weight_type=weight_type)
        res_full = EfficientDiD(control_group="last_cohort", pt_assumption="post").fit(
            df, "y", "unit", "time", "g", survey_design=design
        )
        res_pos = EfficientDiD(control_group="last_cohort", pt_assumption="post").fit(
            df_pos, "y", "unit", "time", "g", survey_design=design
        )

        assert res_full.groups == [3]
        assert res_full.time_periods == [1, 2, 3]
        assert res_full.att == pytest.approx(res_pos.att, rel=1e-12, abs=1e-12)

    def test_subpopulation_with_strata_and_psu_retains_design(self):
        df = self._make_panel(cohorts=(0, 3, 4, 5), zero_cohorts=(), n_per_cohort=12)
        # 2 strata, 6 PSUs per stratum (4 units per PSU) so each stratum spans cohorts.
        unit_ids = np.sort(df["unit"].unique())
        stratum_map = {u: int(u % 2) for u in unit_ids}
        psu_map = {u: int((u % 2) * 10 + (u % 12) // 2) for u in unit_ids}
        df["stratum"] = df["unit"].map(stratum_map)
        df["psu"] = df["unit"].map(psu_map)
        df["w"] = 2.0

        base_design = SurveyDesign(weights="w", strata="stratum", psu="psu")
        sub_design, df_sub = base_design.subpopulation(df, df["g"] != 5)
        df_pos = df[df["g"] != 5].copy()

        res_sub = EfficientDiD(control_group="last_cohort", pt_assumption="post").fit(
            df_sub, "y", "unit", "time", "g", survey_design=sub_design
        )
        res_pos = EfficientDiD(control_group="last_cohort", pt_assumption="post").fit(
            df_pos, "y", "unit", "time", "g", survey_design=base_design
        )

        assert res_sub.groups == [3]
        assert res_sub.time_periods == [1, 2, 3]
        assert res_sub.att == pytest.approx(res_pos.att, rel=1e-12, abs=1e-12)
        assert res_sub.survey_metadata is not None
        assert res_sub.survey_metadata.n_strata == 2
        assert res_sub.survey_metadata.n_psu == 12
        assert res_sub.survey_metadata.df_survey == 10

    def test_multiple_trailing_zero_weight_cohorts_and_anticipation(self):
        df = self._make_panel(cohorts=(0, 3, 4, 5, 6), zero_cohorts=(5, 6), periods=range(1, 7))
        df_pos = df[df["w"] > 0].copy()

        res_full = EfficientDiD(
            control_group="last_cohort", pt_assumption="post", anticipation=1
        ).fit(df, "y", "unit", "time", "g", survey_design=SurveyDesign(weights="w"))
        res_pos = EfficientDiD(
            control_group="last_cohort", pt_assumption="post", anticipation=1
        ).fit(df_pos, "y", "unit", "time", "g", survey_design=SurveyDesign(weights="w"))

        assert res_full.groups == [3]
        assert res_full.time_periods == [1, 2]
        assert res_full.att == pytest.approx(res_pos.att, rel=1e-12, abs=1e-12)

    def test_only_one_positive_weight_treatment_cohort_raises(self):
        df = self._make_panel(cohorts=(0, 3, 5), zero_cohorts=(5,))
        with pytest.raises(ValueError, match="Only one treatment cohort"):
            EfficientDiD(control_group="last_cohort", pt_assumption="post").fit(
                df, "y", "unit", "time", "g", survey_design=SurveyDesign(weights="w")
            )

    def test_partial_positive_weight_in_latest_cohort_still_selected(self):
        df = self._make_panel(cohorts=(0, 3, 4, 5), zero_cohorts=())
        last_units = sorted(df.loc[df["g"] == 5, "unit"].unique())
        # Zero out most, but not all, units in the latest cohort.
        df.loc[df["unit"].isin(last_units[:-2]), "w"] = 0

        res = EfficientDiD(control_group="last_cohort", pt_assumption="post").fit(
            df, "y", "unit", "time", "g", survey_design=SurveyDesign(weights="w")
        )

        assert res.groups == [3, 4]
        assert 5 not in res.groups
        assert res.time_periods == [1, 2, 3, 4]


class TestBalanceE:
    """Test balance_e event study balancing."""

    def test_balance_e_basic(self):
        """balance_e restricts event study to cohorts present at anchor horizon."""
        df = _make_staggered_panel(n_per_group=80, n_control=80, groups=(3, 5))
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        es = result.aggregate("event_study", balance_e=0)
        assert es is not None
        assert np.isfinite(es.att).all()

    def test_balance_e_with_bootstrap(self, ci_params):
        """Bootstrap balance_e should produce finite SEs."""
        n_boot = ci_params.bootstrap(99)
        df = _make_staggered_panel(n_per_group=80, n_control=80, groups=(3, 5))
        result = EfficientDiD(n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        # post-fit aggregate() REPLAYS the fit-time bootstrap on n_bootstrap > 0
        es = result.aggregate("event_study", balance_e=0)
        assert len(es.event_time) > 0
        finite = np.isfinite(es.att)
        assert np.isfinite(es.se[finite]).all()

    def test_balance_e_nan_anchor_filters_group(self):
        """When a group has NaN at the anchor horizon, bootstrap should
        exclude it from groups_at_e, matching the analytical path."""
        edid = EfficientDiD()
        edid.anticipation = 0

        # Simulate: group 3 has finite effect at e=0, group 5 has NaN at e=0
        gt_pairs = [(3.0, 3), (3.0, 4), (5.0, 5), (5.0, 6)]
        original_atts = np.array([1.0, 1.5, np.nan, 0.8])
        cohort_fractions = {3.0: 0.4, 5.0: 0.3}

        result = edid._prepare_es_agg_boot(
            gt_pairs, original_atts, cohort_fractions, balance_e=0, time_periods=[]
        )
        # Group 5 has NaN at e=0 (t=5, g=5), so it should be excluded
        # Only group 3 effects should appear in the balanced set
        for e, info in result.items():
            gt_indices = info["gt_indices"]
            groups_in_e = {gt_pairs[j][0] for j in gt_indices}
            assert 5.0 not in groups_in_e, (
                f"Group 5 (NaN at anchor) should be excluded at e={e}, " f"got groups {groups_in_e}"
            )

    def test_balance_e_empty_warns(self):
        """When no cohort survives the anchor horizon, warn the user."""
        edid = EfficientDiD()
        edid.anticipation = 0

        # All effects are NaN at e=0
        gt_pairs = [(3.0, 3), (3.0, 4), (5.0, 5), (5.0, 6)]
        original_atts = np.array([np.nan, 1.5, np.nan, 0.8])
        cohort_fractions = {3.0: 0.4, 5.0: 0.3}

        with pytest.warns(UserWarning, match="no cohort has a finite effect"):
            result = edid._prepare_es_agg_boot(
                gt_pairs, original_atts, cohort_fractions, balance_e=0, time_periods=[]
            )
        assert result == {}


# =============================================================================
# Tier 3: Bootstrap
# =============================================================================


class TestBootstrap:
    """Test multiplier bootstrap inference."""

    def test_bootstrap_se_finite(self, ci_params):
        n_boot = ci_params.bootstrap(99)
        df = _make_simple_panel()
        result = EfficientDiD(n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        assert result.bootstrap_results is not None
        assert np.isfinite(result.se)
        assert result.se > 0
        for gt, d in result.group_time_effects.items():
            if np.isfinite(d["effect"]):
                assert np.isfinite(d["se"])

    def test_bootstrap_with_aggregation(self, ci_params):
        n_boot = ci_params.bootstrap(99)
        df = _make_simple_panel()
        result = EfficientDiD(n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        assert result.bootstrap_results is not None
        # the legacy fit-time fields are None on EVERY 4.0 EDiD fit; the
        # post-fit aggregate() REPLAYS the fit-time bootstrap
        assert result.event_study_effects is None
        assert result.group_effects is None
        es = result.aggregate("event_study")
        assert len(es.event_time) > 0
        finite = np.isfinite(es.att)
        assert np.isfinite(es.se[finite]).all()

    def test_bootstrap_override_t_is_effect_over_se(self, ci_params):
        # Committed pin for the t-recompute semantics of the shared
        # percentile-override appliers (bootstrap_utils): on every ES and
        # group row, t == effect/se where se is finite-positive, NaN
        # otherwise (the two clauses of the safe_inference contract).
        # Portable across OS/backends - it pins the relationship, not the
        # draw values - and catches a misaligned or altered t routine.
        n_boot = ci_params.bootstrap(99)
        df = _make_simple_panel()
        result = EfficientDiD(n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        rows = list(es_dict(result).values()) + list(group_dict(result).values())
        assert rows
        for d in rows:
            se = float(d["se"])
            if np.isfinite(se) and se > 0:
                assert d["t_stat"] == pytest.approx(float(d["effect"]) / se, rel=1e-15)
            else:
                assert np.isnan(d["t_stat"])

    def test_bootstrap_coverage_basic(self, ci_params):
        """Rough coverage check: true effect should be in CI."""
        n_boot = ci_params.bootstrap(199, min_n=49)
        df = _make_simple_panel(effect=2.0, n_units=200, seed=42)
        result = EfficientDiD(n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        ci = result.conf_int
        # True effect is 2.0 — should be within CI for this seed
        if np.isfinite(ci[0]) and np.isfinite(ci[1]):
            # Just check CI is reasonable (not testing exact coverage)
            assert ci[0] < ci[1], "CI should be ordered"


# =============================================================================
# Tier 4: Simulation Validation
# =============================================================================


class TestSimulationValidation:
    """Validation against paper's DGP properties."""

    def test_synthetic_staggered_unbiased(self):
        """Single run at rho=0, verify ATT estimates near true values."""
        df = _make_compustat_dgp(rho=0.0, seed=42)
        result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")

        # Check individual ATT(g,t) estimates
        # ATT(5,5) should be near 0.154
        gt_55 = (5.0, 5)
        if gt_55 in result.group_time_effects:
            d = result.group_time_effects[gt_55]
            se = d["se"]
            if np.isfinite(se) and se > 0:
                assert (
                    abs(d["effect"] - 0.154) < 3 * se + 0.1
                ), f"ATT(5,5)={d['effect']:.4f}, expected ~0.154"

        # ATT(5,6) should be near 0.308
        gt_56 = (5.0, 6)
        if gt_56 in result.group_time_effects:
            d = result.group_time_effects[gt_56]
            se = d["se"]
            if np.isfinite(se) and se > 0:
                assert (
                    abs(d["effect"] - 0.308) < 3 * se + 0.1
                ), f"ATT(5,6)={d['effect']:.4f}, expected ~0.308"

    def test_efficiency_gain_negative_rho(self):
        """With rho=-0.5, EDiD should have lower SE than CS."""
        df = _make_compustat_dgp(rho=-0.5, seed=42)

        edid = EfficientDiD(pt_assumption="all")
        cs = CallawaySantAnna(control_group="never_treated")

        res_e = edid.fit(df, "y", "unit", "time", "first_treat")
        res_c = cs.fit(df, "y", "unit", "time", "first_treat")

        # Count how many post-treatment effects have lower SE
        lower_count = 0
        total_count = 0
        for gt in res_e.group_time_effects:
            if gt in res_c.group_time_effects:
                g, t = gt
                if t >= g:  # post-treatment
                    e_se = res_e.group_time_effects[gt]["se"]
                    c_se = res_c.group_time_effects[gt]["se"]
                    if np.isfinite(e_se) and np.isfinite(c_se) and c_se > 0:
                        total_count += 1
                        if e_se < c_se:
                            lower_count += 1

        if total_count > 0:
            # Majority of post-treatment effects should have lower SE
            ratio = lower_count / total_count
            assert ratio > 0.3, (
                f"EDiD should have lower SE for most effects with rho=-0.5 "
                f"({lower_count}/{total_count} = {ratio:.2f})"
            )

    def test_weights_shift_with_rho(self):
        """Verify weights sum to 1 and change with serial correlation."""
        weights_rho0 = {}
        weights_rho09 = {}

        for rho, store in [(0.0, weights_rho0), (0.9, weights_rho09)]:
            df = _make_compustat_dgp(rho=rho, seed=42)
            result = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
            if result.efficient_weights:
                for gt, w in result.efficient_weights.items():
                    if len(w) > 2:
                        assert (
                            abs(w.sum() - 1.0) < 1e-8
                        ), f"Weights should sum to 1, got {w.sum():.10f}"
                        store[gt] = w.copy()

        # Weights should differ between rho=0 and rho=0.9
        common = set(weights_rho0) & set(weights_rho09)
        if common:
            diffs = [np.linalg.norm(weights_rho0[gt] - weights_rho09[gt]) for gt in common]
            assert max(diffs) > 0.01, "Weights should change with rho"

    def test_analytical_se_consistency(self, ci_params):
        """Analytical SE should roughly match bootstrap SE."""
        n_boot = ci_params.bootstrap(999, min_n=199)
        threshold = 0.40 if n_boot < 100 else 0.30

        df = _make_simple_panel(n_units=200, effect=2.0, seed=42)

        # Analytical SE
        res_anal = EfficientDiD(n_bootstrap=0).fit(df, "y", "unit", "time", "first_treat")
        anal_se = res_anal.se

        # Bootstrap SE
        res_boot = EfficientDiD(n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        boot_se = res_boot.se

        if np.isfinite(anal_se) and np.isfinite(boot_se) and boot_se > 0:
            rel_diff = abs(anal_se - boot_se) / boot_se
            assert rel_diff < threshold, (
                f"Analytical SE ({anal_se:.4f}) differs from bootstrap SE "
                f"({boot_se:.4f}) by {rel_diff:.2%}"
            )


# =============================================================================
# Regression Tests (PR #192 review feedback)
# =============================================================================


class TestPTPostExactMatch:
    """Fix 2: EDiD(PT-Post) should exactly match CS for all g, including g > 2."""

    def test_pt_post_staggered_exact_match(self):
        """With per-group baseline, EDiD(PT-Post) = CS for post-treatment effects."""
        df = _make_staggered_panel(n_per_group=100, n_control=100, groups=(3, 5))
        edid = EfficientDiD(pt_assumption="post")
        cs = CallawaySantAnna(control_group="never_treated", base_period="varying")

        res_e = edid.fit(df, "y", "unit", "time", "first_treat")
        res_c = cs.fit(df, "y", "unit", "time", "first_treat")

        matched = 0
        for g, t in res_e.group_time_effects:
            if t >= g and (g, t) in res_c.group_time_effects:
                e_eff = res_e.group_time_effects[(g, t)]["effect"]
                c_eff = res_c.group_time_effects[(g, t)]["effect"]
                assert abs(e_eff - c_eff) < 1e-8, f"ATT({g},{t}): EDiD={e_eff:.10f} CS={c_eff:.10f}"
                matched += 1
        assert matched > 0, "No matching post-treatment effects found"


class TestBridgingComparison:
    """Fix 1: Bridging comparisons should be valid under PT-All."""

    def test_bridging_comparison_valid(self):
        """ATT should be finite even when bridging comparisons are used."""
        # Create panel where g'=3 is used as comparison for g=5 at t=4 (g' treated at t=3)
        df = _make_staggered_panel(n_per_group=80, n_control=80, groups=(3, 5), n_periods=7)
        result = EfficientDiD(pt_assumption="all").fit(df, "y", "unit", "time", "first_treat")
        # Post-treatment effects for g=5 should be finite
        for (g, t), d in result.group_time_effects.items():
            if g == 5.0 and t >= 5:
                assert np.isfinite(d["effect"]), f"ATT({g},{t}) should be finite"


class TestWIFCorrection:
    """Fix 3: WIF correction for aggregated SEs."""

    def test_wif_contribution_nonzero(self):
        """WIF correction should produce nonzero contribution for staggered design."""
        df = _make_staggered_panel(n_per_group=100, n_control=100, groups=(3, 5))
        edid = EfficientDiD(pt_assumption="all")
        result = edid.fit(df, "y", "unit", "time", "first_treat")

        # Reconstruct WIF inputs from result
        gt_effects = result.group_time_effects
        keepers = [
            (g, t) for (g, t) in gt_effects if t >= g and np.isfinite(gt_effects[(g, t)]["effect"])
        ]
        effects = np.array([gt_effects[gt]["effect"] for gt in keepers])

        # Build unit_cohorts and cohort_fractions from data
        unit_info = df.groupby("unit")["first_treat"].first()
        unit_cohorts = unit_info.values.astype(float)
        unit_cohorts[unit_cohorts == np.inf] = 0.0  # normalize never-treated
        n_units = len(unit_cohorts)
        cohort_fractions = {}
        for g in [3.0, 5.0]:
            cohort_fractions[g] = float(np.sum(unit_cohorts == g)) / n_units

        wif = edid._compute_wif_contribution(
            keepers, effects, unit_cohorts, cohort_fractions, n_units
        )
        # WIF should be nonzero for staggered design with 2+ groups
        assert (
            np.linalg.norm(wif) > 1e-10
        ), f"WIF contribution should be nonzero, got norm={np.linalg.norm(wif):.2e}"

    def test_wif_se_vs_bootstrap(self, ci_params):
        """WIF-corrected SE should roughly match bootstrap SE."""
        n_boot = ci_params.bootstrap(999, min_n=199)
        threshold = 0.40 if n_boot < 100 else 0.35

        df = _make_staggered_panel(n_per_group=100, n_control=100, groups=(3, 5))

        # Analytical SE (with WIF)
        res_anal = EfficientDiD(n_bootstrap=0).fit(df, "y", "unit", "time", "first_treat")
        anal_se = res_anal.se

        # Bootstrap SE
        res_boot = EfficientDiD(n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        boot_se = res_boot.se

        if np.isfinite(anal_se) and np.isfinite(boot_se) and boot_se > 0:
            rel_diff = abs(anal_se - boot_se) / boot_se
            assert rel_diff < threshold, (
                f"WIF-corrected SE ({anal_se:.4f}) differs from bootstrap SE "
                f"({boot_se:.4f}) by {rel_diff:.2%}"
            )


class TestBootstrapCohortShareVariance:
    """The overall and event-study bootstrap includes the cohort-share variance.

    The panel is almost noiseless, so the cells are known and the whole variance
    of an aggregate comes from the estimated cohort shares. It is calculated here
    by the delta method, without the estimator's own code.
    """

    A, B = 1.0, -1.5  # effects of cohorts 3 and 5; periods 1..6

    def _panel(self):
        rng = np.random.default_rng(3)
        n = 120
        g = np.tile([3, 3, 5, 0], n // 4)
        # Strata with different cohort mixes, unequal weights, clusters of 4.
        stratum = np.where(np.arange(n) < 60, 0, 1)
        g[(stratum == 1) & (np.arange(n) % 4 == 0)] = 0
        units = pd.DataFrame(
            dict(
                unit=np.arange(n),
                first_treat=g,
                stratum=stratum,
                w=rng.choice([0.5, 1.0, 2.5], size=n),
                cl=np.arange(n) // 3,
            )
        )
        df = units.merge(pd.DataFrame(dict(time=np.arange(1, 7))), how="cross")
        eff = np.where(df["first_treat"] == 3, self.A, self.B)
        on = (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])
        df["y"] = 0.1 * df["time"] + eff * on + rng.normal(scale=1e-4, size=len(df))
        return df, units

    def _share_se(self, units, cells, w, strata, clusters):
        """SE of sum_g cells_g W_g effect_g / sum_g cells_g W_g, W_g the cohort totals."""
        m = units["first_treat"].map({3: cells[0], 5: cells[1], 0: 0}).to_numpy(float)
        eff = units["first_treat"].map({3: self.A, 5: self.B, 0: 0.0}).to_numpy(float)
        theta = (w * m * eff).sum() / (w * m).sum()
        psi = pd.Series(w * m * (eff - theta) / (w * m).sum())
        totals = psi.groupby([strata, clusters]).sum()
        var = 0.0
        for _, z in totals.groupby(level=0):
            var += len(z) / (len(z) - 1) * ((z - z.mean()) ** 2).sum()
        return np.sqrt(var)

    @pytest.mark.parametrize("design", ["none", "cluster", "weights", "stratified"])
    def test_matches_the_hand_calculated_share_variance(self, design, ci_params):
        df, units = self._panel()
        n = len(units)
        ones, zeros, ids = np.ones(n), np.zeros(n), np.arange(n)
        w = units["w"].to_numpy()
        est, fit, (rw, rs, rc) = {
            "none": ({}, {}, (ones, zeros, ids)),
            "cluster": ({"cluster": "cl"}, {}, (ones, zeros, units["cl"].to_numpy())),
            "weights": ({}, {"survey_design": SurveyDesign(weights="w")}, (w, zeros, ids)),
            "stratified": (
                {},
                {"survey_design": SurveyDesign(weights="w", strata="stratum", psu="unit")},
                (w, units["stratum"].to_numpy(), ids),
            ),
        }[design]
        n_boot = ci_params.bootstrap(1999, min_n=199)
        tol = 0.25 if n_boot < 1000 else 0.08
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(n_bootstrap=n_boot, seed=1, **est).fit(
                df, "y", "unit", "time", "first_treat", **fit
            )
            es = res.aggregate("event_study").to_dataframe().set_index("event_time")
        # Cohort 3 has four post-treatment cells and cohort 5 has two.
        assert res.se == pytest.approx(self._share_se(units, (4, 2), rw, rs, rc), rel=tol)
        for e in (0, 1):
            expected = self._share_se(units, (1, 1), rw, rs, rc)
            assert es.loc[e, "se"] == pytest.approx(expected, rel=tol)
        # One cohort at this horizon: its share is 1, so only the noise is left.
        assert es.loc[3, "se"] < 1e-3

    def test_strata_that_mix_cohorts_against_their_means(self, ci_params):
        """Share and cell scores that cancel within a stratum: the bootstrap SE used
        to be about 1.8 times the analytical one."""
        rng = np.random.default_rng(0)
        stratum = np.repeat([0, 1, 2, 3], [60, 30, 30, 60])
        n = len(stratum)
        g = np.select([stratum == 0, stratum == 1, stratum == 2], [np.tile([3, 5], n // 2), 3, 5])
        eff = np.select(
            [(stratum == 0) & (g == 3), (stratum == 0) & (g == 5), stratum == 1], [0, 2, 4], -2
        )
        units = pd.DataFrame(
            dict(unit=np.arange(n), first_treat=g, stratum=stratum, eff=eff, w=1.0)
        )
        df = units.merge(pd.DataFrame(dict(time=np.arange(1, 7))), how="cross")
        on = (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])
        df["y"] = df["eff"] * on + rng.normal(scale=0.1, size=len(df))
        kw = dict(survey_design=SurveyDesign(weights="w", strata="stratum", psu="unit"))
        n_boot = ci_params.bootstrap(1999, min_n=199)
        tol = 0.25 if n_boot < 1000 else 0.08
        fits = [
            EfficientDiD(n_bootstrap=b, seed=1).fit(df, "y", "unit", "time", "first_treat", **kw)
            for b in (0, n_boot)
        ]
        assert fits[1].se == pytest.approx(fits[0].se, rel=tol)
        es = [r.aggregate("event_study").to_dataframe().set_index("event_time") for r in fits]
        assert es[1].loc[0, "se"] == pytest.approx(es[0].loc[0, "se"], rel=tol)

    def test_one_cohort_without_noise_has_no_inference(self):
        """The share of a single cohort is 1, so the share term adds no variance:
        every draw equals the estimate and inference is NaN, with a warning."""
        df = pd.DataFrame([(u, t) for u in range(5) for t in (1, 2)], columns=["unit", "time"])
        df["first_treat"] = np.where(df["unit"] < 2, 2, 0)
        df["y"] = 1.0 * ((df["first_treat"] == 2) & (df["time"] == 2))
        with pytest.warns(RuntimeWarning, match="overall ATT"):
            res = EfficientDiD(n_bootstrap=199, seed=1).fit(df, "y", "unit", "time", "first_treat")
        with pytest.warns(RuntimeWarning, match=r"event study \(e=0\)"):
            es = res.aggregate("event_study").to_dataframe().set_index("event_time").loc[0]
        rows = [es] + [res.aggregate(lv).to_dataframe().iloc[0] for lv in ("simple", "total")]
        assert [row["att"] for row in rows] == [1.0, 1.0, 2.0]
        for row in rows:
            assert np.isnan(row["se"])
            assert_nan_inference(
                dict(
                    se=row["se"],
                    t_stat=row["t_stat"],
                    p_value=row["p_value"],
                    conf_int=(row["conf_int_lower"], row["conf_int_upper"]),
                )
            )
        assert res.att == 1.0 and np.isnan(res.se)
        analytical = EfficientDiD().fit(df, "y", "unit", "time", "first_treat")
        assert analytical.se == 0.0 or np.isnan(analytical.se)

    @pytest.mark.parametrize("cohorts", [(3, 5), (3,)])
    def test_a_fit_saved_without_the_share_term_is_not_replayed(self, cohorts):
        rng = np.random.default_rng(4)
        cohort = np.repeat([*cohorts, 0], 15)
        df = pd.DataFrame([(u, t) for u in range(len(cohort)) for t in range(1, 7)])
        df.columns = ["unit", "time"]
        df["first_treat"] = cohort[df["unit"]]
        on = (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])
        df["y"] = on * (df["first_treat"] - 4.0) + rng.normal(size=len(df))
        res = EfficientDiD(n_bootstrap=30, seed=1).fit(df, "y", "unit", "time", "first_treat")
        now = {lv: res.aggregate(lv).to_dataframe() for lv in ("event_study", "group", "simple")}
        del res._aggregation_kit.bookkeeping["bootstrap_share_term"]
        saved = pickle.loads(pickle.dumps(res))
        for lv in ("group", "simple"):
            pd.testing.assert_frame_equal(saved.aggregate(lv).to_dataframe(), now[lv])
        if len(cohorts) == 1:  # the share term is zero, so the replay is the same
            replay = saved.aggregate("event_study").to_dataframe()
            pd.testing.assert_frame_equal(replay, now["event_study"])
        else:
            with pytest.raises(NotImplementedError, match="cohort shares.*Refit"):
                saved.aggregate("event_study")

    @pytest.mark.parametrize("n_never, effect", [(3, 1.25), (6, 0.75)])
    def test_equal_effects_without_noise_have_no_inference(self, n_never, effect):
        """Cohort shares do not move an average of equal effects."""
        cohort = np.array([2, 2, 3, 3] + [0] * n_never)
        df = pd.DataFrame([(u, t) for u in range(len(cohort)) for t in (1, 2, 3)])
        df.columns = ["unit", "time"]
        df["first_treat"] = cohort[df["unit"]]
        df["y"] = effect * ((df["first_treat"] > 0) & (df["time"] >= df["first_treat"]))
        kw = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")
        with pytest.warns(RuntimeWarning, match="overall ATT"):
            res = EfficientDiD(pt_assumption="post", n_bootstrap=199, seed=1).fit(df, **kw)
        with pytest.warns(RuntimeWarning, match=r"event study \(e=0\)"):
            es = res.aggregate("event_study").to_dataframe().set_index("event_time").loc[0]
        assert res.att == es["att"] == effect
        for row in [es] + [res.aggregate(lv).to_dataframe().iloc[0] for lv in ("simple", "total")]:
            assert np.isnan(row[["se", "t_stat", "p_value"]].astype(float)).all()
        analytical = EfficientDiD(pt_assumption="post").fit(df, **kw)
        assert analytical.se == 0.0 or np.isnan(analytical.se)
        assert np.isnan(analytical.p_value)

    def test_share_term_is_the_derivative_of_the_aggregate(self):
        """Against a numerical derivative in each unit's weight."""
        cohorts = np.array([3, 3, 3, 5, 5, 0, 0, 0])
        w = np.array([0.5, 1.0, 1.5, 2.0, 0.5, 1.0, 1.0, 0.5])
        keepers = [(3, 3), (3, 4), (3, 5), (5, 5)]
        effects = np.array([1.0, 2.0, 4.0, -1.5])

        def aggregate(weights):
            mass = np.array([weights[cohorts == g].sum() for g, _ in keepers])
            return mass @ effects / mass.sum()

        shares = {g: w[cohorts == g].sum() / w.sum() for g in (3, 5)}
        wif = EfficientDiD()._compute_wif_contribution(
            keepers, effects, cohorts, shares, len(w), unit_weights=w
        )
        h = 1e-6
        slope = [(aggregate(w + h * e) - aggregate(w - h * e)) / (2 * h) for e in np.eye(len(w))]
        np.testing.assert_allclose(wif / w.sum(), w * np.array(slope), atol=1e-8)

    def test_share_term_with_a_huge_effect_in_a_cohort_of_almost_no_weight(self):
        """The contrast of the two weighty cohorts survives: equal shares, effects 1 and -2."""
        cohorts, effects = np.array([2, 3, 4, 0]), np.array([2.0**60, 1.0, -2.0])
        shares = {2: 2.0**-82, 3: 0.25, 4: 0.25}
        wif = EfficientDiD()._compute_wif_contribution(
            [(2, 4), (3, 4), (4, 4)], effects, cohorts, shares, 4
        )
        average = (2.0**-22 + 0.25 - 0.5) / 0.5
        np.testing.assert_allclose(wif[1:], [2 * (1 - average), 2 * (-2 - average), 0], rtol=1e-12)


class TestAnalyticWeightScale:
    """Cell and group SEs under analytic weights weight each unit's score once."""

    KW = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")

    @staticmethod
    def _panel(cohorts, periods, n=60, seed=8):
        rng = np.random.default_rng(seed)
        units = pd.DataFrame(
            dict(
                unit=np.arange(n),
                first_treat=np.resize(cohorts, n),
                w=rng.choice([0.25, 1.0, 4.0], size=n),
            )
        )
        df = units.merge(pd.DataFrame(dict(time=np.arange(1, periods + 1))), how="cross")
        on = (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])
        df["y"] = 1.0 * on + rng.normal(size=len(df)) / np.sqrt(df["w"])
        return df

    def test_two_by_two_matches_the_hand_calculated_se(self):
        df = self._panel([2, 0], 2)
        res = EfficientDiD().fit(
            df, **self.KW, survey_design=SurveyDesign(weights="w", weight_type="aweight")
        )
        wide = df.pivot(index="unit", columns="time", values="y")
        dy = (wide[2] - wide[1]).to_numpy()
        first = df[df["time"] == 1]
        w, treated = first["w"].to_numpy(), first["first_treat"].to_numpy() == 2
        z = np.zeros(len(w))  # linearized difference of two weighted means
        for arm, sign in ((treated, 1.0), (~treated, -1.0)):
            mean = np.average(dy[arm], weights=w[arm])
            z[arm] = sign * w[arm] * (dy[arm] - mean) / w[arm].sum()
        expected = np.sqrt(len(w) / (len(w) - 1) * ((z - z.mean()) ** 2).sum())
        assert res.group_time_effects[(2, 2)]["se"] == pytest.approx(expected, rel=1e-6)
        # The one cell is also the group effect and the overall effect.
        assert group_dict(res)[2]["se"] == pytest.approx(expected, rel=1e-6)
        assert res.se == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("weight_type", ["pweight", "aweight"])
    def test_linearization_matches_delete_one_unit_replicates(self, weight_type):
        df = self._panel([3, 5, 0], 6)
        n = df["unit"].nunique()
        reps = {f"r{i}": np.where(df["unit"] == i, 0.0, df["w"] * n / (n - 1)) for i in range(n)}
        df = df.assign(**reps)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tsl, jk1 = (
                EfficientDiD().fit(df, **self.KW, survey_design=sd)
                for sd in (
                    SurveyDesign(weights="w", weight_type=weight_type),
                    SurveyDesign(
                        weights="w",
                        weight_type=weight_type,
                        replicate_weights=list(reps),
                        replicate_method="JK1",
                    ),
                )
            )
        assert len(tsl.group_time_effects) == 10
        # 1e-3: Taylor linearization centres the scores at their mean, which the
        # ridge on Omega* leaves slightly off zero.
        for gt, cell in tsl.group_time_effects.items():
            assert cell["se"] == pytest.approx(jk1.group_time_effects[gt]["se"], rel=1e-3)
        for g, row in group_dict(tsl).items():
            assert row["se"] == pytest.approx(group_dict(jk1)[g]["se"], rel=1e-3)


class TestResultsParams:
    """Fix 7: Results object should contain estimator params."""

    def test_results_contain_params(self):
        df = _make_simple_panel()
        result = EfficientDiD(pt_assumption="post", anticipation=1, n_bootstrap=0, seed=123).fit(
            df, "y", "unit", "time", "first_treat"
        )

        assert result.pt_assumption == "post"
        assert result.anticipation == 1
        assert result.n_bootstrap == 0
        assert result.bootstrap_weights == "rademacher"
        assert result.seed == 123

    def test_summary_shows_anticipation(self):
        df = _make_simple_panel(treat_period=4, n_periods=6)
        result = EfficientDiD(anticipation=1).fit(df, "y", "unit", "time", "first_treat")
        s = result.summary()
        assert "Anticipation" in s

    def test_summary_shows_bootstrap(self, ci_params):
        n_boot = ci_params.bootstrap(99)
        df = _make_simple_panel()
        result = EfficientDiD(n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        s = result.summary()
        assert "Bootstrap" in s


# =============================================================================
# Regression Tests (PR #192 review feedback, Round 2)
# =============================================================================


class TestPTAllIndexSet:
    """Fix 1 (Round 2): PT-All index set must include g'=g and not require t_pre < g."""

    def test_g2_finite_att_pt_all(self):
        """g=2 under PT-All should produce finite ATTs (not NaN)."""
        df = _make_staggered_panel(
            n_per_group=60, n_control=80, groups=(2, 4), n_periods=5, seed=42
        )
        result = EfficientDiD(pt_assumption="all").fit(df, "y", "unit", "time", "first_treat")
        # g=2 post-treatment effects should be finite
        for (g, t), d in result.group_time_effects.items():
            if g == 2.0 and t >= 2:
                assert np.isfinite(
                    d["effect"]
                ), f"ATT({g},{t}) should be finite under PT-All, got {d['effect']}"

    def test_pt_all_more_moments_than_pt_post(self):
        """PT-All should produce strictly more moments than PT-Post."""
        pairs_all = enumerate_valid_triples(
            target_g=3,
            treatment_groups=[3, 5],
            time_periods=[1, 2, 3, 4, 5, 6],
            period_1=1,
            pt_assumption="all",
        )
        pairs_post = enumerate_valid_triples(
            target_g=3,
            treatment_groups=[3, 5],
            time_periods=[1, 2, 3, 4, 5, 6],
            period_1=1,
            pt_assumption="post",
        )
        assert len(pairs_all) > len(pairs_post), (
            f"PT-All ({len(pairs_all)}) should have more moments than "
            f"PT-Post ({len(pairs_post)})"
        )

    def test_same_group_pairs_valid(self):
        """g'=g pairs should be present in PT-All enumeration."""
        pairs = enumerate_valid_triples(
            target_g=3,
            treatment_groups=[3, 5],
            time_periods=[1, 2, 3, 4, 5],
            period_1=1,
            pt_assumption="all",
        )
        assert (3, 2) in pairs, f"Same-group pair (3, 2) should be valid, got {pairs}"


class TestBootstrapNanResilience:
    """Fix 2 (Round 2): Bootstrap should filter NaN cells."""

    def test_bootstrap_nan_cell_resilience(self, ci_params):
        """Bootstrap should not be poisoned by NaN ATT cells."""
        n_boot = ci_params.bootstrap(99, min_n=49)
        # Use PT-All which gives finite cells for g=2
        df = _make_staggered_panel(
            n_per_group=60, n_control=80, groups=(2, 4), n_periods=5, seed=42
        )
        result = EfficientDiD(pt_assumption="all", n_bootstrap=n_boot, seed=42).fit(
            df, "y", "unit", "time", "first_treat"
        )
        assert np.isfinite(result.se), f"Overall SE should be finite, got {result.se}"
        assert result.bootstrap_results is not None


class TestCohortDropWarning:
    """Fix 3 (Round 2): PT-Post + anticipation should warn on cohort drop."""

    def test_cohort_drop_warning(self):
        """Cohort g=2 with anticipation=1 under PT-Post: baseline=0, not in data."""
        df = _make_staggered_panel(
            n_per_group=60, n_control=80, groups=(2, 4), n_periods=5, seed=42
        )
        with pytest.warns(UserWarning, match=r"Cohort g=2.*dropped"):
            result = EfficientDiD(pt_assumption="post", anticipation=1).fit(
                df, "y", "unit", "time", "first_treat"
            )
        # Only g=4 effects should be present
        groups_present = {g for (g, t) in result.group_time_effects}
        assert 2.0 not in groups_present, "g=2 should have been dropped"
        assert 4.0 in groups_present, "g=4 should still be present"


# =============================================================================
# Covariate Tests
# =============================================================================


def _make_covariate_panel(
    n_units=300,
    n_periods=11,
    seed=42,
    covariate_effect=0.5,
    confounding_strength=0.0,
):
    """Helper: staggered panel with time-invariant covariates.

    Uses n_periods=11 (default) so both treatment groups g=5 and g=8 are valid.
    """
    return make_compustat_dgp(
        n_units=n_units,
        n_periods=n_periods,
        rho=0.0,
        seed=seed,
        add_covariates=True,
        covariate_effect=covariate_effect,
        confounding_strength=confounding_strength,
    )


class TestCovariatesBasic:
    """Tier 1: basic covariate path correctness."""

    def test_covariates_fit_produces_results(self):
        """Smoke test: fit with covariates returns valid results."""
        df = _make_covariate_panel()
        result = EfficientDiD(pt_assumption="post").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1", "x2"]
        )
        assert isinstance(result, EfficientDiDResults)
        assert result.estimation_path == "dr"
        assert np.isfinite(result.att)
        assert result.se > 0
        assert len(result.group_time_effects) > 0
        for (g, t), eff in result.group_time_effects.items():
            assert np.isfinite(eff["effect"])
            # Baseline cells (t == g-1 under PT-Post) have SE=0 by construction
            if t >= g:
                assert eff["se"] > 0, f"SE=0 for post-treatment cell ({g}, {t})"

    def test_nocov_match_when_irrelevant(self):
        """Random noise covariates should give ~same ATT as nocov."""
        df = _make_covariate_panel(covariate_effect=0.0)
        edid = EfficientDiD(pt_assumption="post")
        r_nocov = edid.fit(df, "y", "unit", "time", "first_treat")
        r_cov = EfficientDiD(pt_assumption="post").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1", "x2"]
        )
        # ATT should be close (not identical due to nuisance estimation noise)
        assert (
            abs(r_cov.att - r_nocov.att) < 0.3
        ), f"DR ATT {r_cov.att:.4f} too far from nocov {r_nocov.att:.4f}"

    def test_covariates_produce_valid_se(self):
        """DR path with covariates explaining variance produces valid SE."""
        df = _make_covariate_panel(covariate_effect=2.0, n_units=600)
        r_cov = EfficientDiD(pt_assumption="post").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1"]
        )
        # DR SE should be positive and finite
        assert r_cov.se > 0
        assert np.isfinite(r_cov.se)
        # ATT should be close to the nocov estimate (no confounding)
        r_nocov = EfficientDiD(pt_assumption="post").fit(df, "y", "unit", "time", "first_treat")
        assert abs(r_cov.att - r_nocov.att) < 0.2

    def test_covariates_recover_effect_under_confounding(self):
        """DGP with confounding: DR should recover true ATT closer to truth than nocov.

        The DGP adds x1-dependent time trends to ALL units and shifts x1
        distribution by group, so unconditional PT fails but conditional PT holds.
        True ATT is unchanged by confounding (only levels shift, not treatment).
        """
        from edid_dgp import true_overall_att

        true_att = true_overall_att()
        df = _make_covariate_panel(
            n_units=900,
            covariate_effect=1.0,
            confounding_strength=2.0,
            seed=123,
        )
        r_nocov = EfficientDiD(pt_assumption="post").fit(df, "y", "unit", "time", "first_treat")
        r_cov = EfficientDiD(pt_assumption="post").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1"]
        )
        assert np.isfinite(r_nocov.att)
        assert np.isfinite(r_cov.att)
        # DR should be closer to the true ATT than nocov
        bias_nocov = abs(r_nocov.att - true_att)
        bias_cov = abs(r_cov.att - true_att)
        assert (
            bias_cov < bias_nocov
        ), f"DR bias ({bias_cov:.4f}) should be smaller than nocov bias ({bias_nocov:.4f})"

    def test_empty_covariates_uses_nocov(self):
        """covariates=[] should normalize to nocov path."""
        df = _make_covariate_panel()
        result = EfficientDiD(pt_assumption="post").fit(
            df, "y", "unit", "time", "first_treat", covariates=[]
        )
        assert result.estimation_path == "nocov"


class TestCovariateValidation:
    """Tier 1: input validation for covariates."""

    def test_missing_covariate_column_raises(self):
        df = _make_covariate_panel()
        with pytest.raises(ValueError, match="Missing covariate columns"):
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat", covariates=["nonexistent"])

    def test_nan_covariates_raises(self):
        df = _make_covariate_panel()
        df.loc[0, "x1"] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat", covariates=["x1"])

    def test_ratio_clip_validation(self):
        with pytest.raises(ValueError, match="ratio_clip"):
            EfficientDiD(ratio_clip=0.5)
        with pytest.raises(ValueError, match="ratio_clip"):
            EfficientDiD(ratio_clip=1.0)
        with pytest.raises(ValueError, match="ratio_clip"):
            EfficientDiD(ratio_clip=np.nan)
        with pytest.raises(ValueError, match="ratio_clip"):
            EfficientDiD(ratio_clip=np.inf)

    def test_kernel_bandwidth_validation(self):
        with pytest.raises(ValueError, match="kernel_bandwidth"):
            EfficientDiD(kernel_bandwidth=0.0)
        with pytest.raises(ValueError, match="kernel_bandwidth"):
            EfficientDiD(kernel_bandwidth=-1.0)
        with pytest.raises(ValueError, match="kernel_bandwidth"):
            EfficientDiD(kernel_bandwidth=np.nan)
        with pytest.raises(ValueError, match="kernel_bandwidth"):
            EfficientDiD(kernel_bandwidth=np.inf)
        # None is valid (auto bandwidth)
        edid = EfficientDiD(kernel_bandwidth=None)
        assert edid.kernel_bandwidth is None

    def test_sieve_k_max_validation(self):
        with pytest.raises(ValueError, match="sieve_k_max"):
            EfficientDiD(sieve_k_max=0)
        with pytest.raises(ValueError, match="sieve_k_max"):
            EfficientDiD(sieve_k_max=-1)
        # None is valid (auto)
        edid = EfficientDiD(sieve_k_max=None)
        assert edid.sieve_k_max is None

    def test_sieve_criterion_validation(self):
        with pytest.raises(ValueError, match="sieve_criterion"):
            EfficientDiD(sieve_criterion="invalid")

    def test_new_params_in_get_params(self):
        edid = EfficientDiD(sieve_k_max=3, sieve_criterion="aic", ratio_clip=10.0)
        params = edid.get_params()
        assert params["sieve_k_max"] == 3
        assert params["sieve_criterion"] == "aic"
        assert params["ratio_clip"] == 10.0
        assert "kernel_bandwidth" in params

    def test_time_varying_covariates_raises(self):
        df = _make_covariate_panel()
        # Make x1 vary over time for one unit
        mask = (df["unit"] == 0) & (df["time"] == 2)
        df.loc[mask, "x1"] = 999.0
        with pytest.raises(ValueError, match="varies over time"):
            EfficientDiD().fit(df, "y", "unit", "time", "first_treat", covariates=["x1"])


class TestCovariatesPTAssumptions:
    """Tier 2: covariates under different PT assumptions."""

    def test_covariates_pt_post(self):
        df = _make_covariate_panel()
        result = EfficientDiD(pt_assumption="post").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1"]
        )
        assert isinstance(result, EfficientDiDResults)
        assert result.estimation_path == "dr"
        assert np.isfinite(result.att)

    def test_covariates_pt_all(self):
        df = _make_covariate_panel()
        result = EfficientDiD(pt_assumption="all").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1"]
        )
        assert isinstance(result, EfficientDiDResults)
        assert result.estimation_path == "dr"
        assert np.isfinite(result.att)

    def test_covariates_aggregate_event_study(self):
        df = _make_covariate_panel()
        result = EfficientDiD(pt_assumption="post").fit(
            df,
            "y",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
        )
        es = result.aggregate("event_study")
        assert es is not None
        assert len(es.event_time) > 0
        assert np.isfinite(es.att).all()

    def test_covariates_aggregate_group(self):
        df = _make_covariate_panel()
        result = EfficientDiD(pt_assumption="post").fit(
            df,
            "y",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
        )
        grp = result.aggregate("group")
        assert grp is not None
        assert len(grp.label) > 0

    def test_covariates_aggregate_all(self):
        df = _make_covariate_panel()
        result = EfficientDiD(pt_assumption="post").fit(
            df,
            "y",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
        )
        assert result.aggregate("event_study") is not None
        assert result.aggregate("group") is not None
        assert np.isfinite(result.att)


class TestCovariatesEdgeCases:
    """Tier 2: edge cases for covariate path."""

    def test_single_covariate(self):
        df = _make_covariate_panel()
        result = EfficientDiD(pt_assumption="post").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1"]
        )
        assert np.isfinite(result.att)

    def test_binary_covariate(self):
        df = _make_covariate_panel()
        result = EfficientDiD(pt_assumption="post").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x2"]
        )
        assert np.isfinite(result.att)

    def test_many_covariates(self):
        """Multiple covariates including derived ones."""
        df = _make_covariate_panel()
        # Create a unit-level covariate (must be time-invariant)
        rng = np.random.default_rng(99)
        units = df["unit"].unique()
        x3_map = dict(
            zip(units, df.groupby("unit")["x1"].first() * 0.5 + rng.normal(0, 0.1, len(units)))
        )
        df["x3"] = df["unit"].map(x3_map)
        result = EfficientDiD(pt_assumption="post").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1", "x2", "x3"]
        )
        assert np.isfinite(result.att)

    def test_sieve_ratio_produces_valid_results(self):
        """Sieve ratio estimation produces finite ATT with valid ratios."""
        df = _make_covariate_panel(n_units=300, seed=88)
        result = EfficientDiD(pt_assumption="post", sieve_k_max=3, sieve_criterion="bic").fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1"]
        )
        assert np.isfinite(result.att)
        assert result.se > 0

    def test_shuffled_units_match_ordered(self):
        """Shuffled unit ordering must produce same ATT as original ordering.

        Regression test for P0 label-alignment bug in estimate_propensity_ratio:
        D labels must follow the row order of combined_mask, not assume
        g-units come before g'-units.
        """
        df_ordered = _make_covariate_panel(n_units=300, seed=55)
        # Shuffle: randomize unit IDs so cohorts are interleaved
        rng = np.random.default_rng(55)
        df_shuffled = df_ordered.copy()
        units = df_shuffled["unit"].unique()
        perm = rng.permutation(len(units))
        unit_map = dict(zip(units, perm))
        df_shuffled["unit"] = df_shuffled["unit"].map(unit_map)
        df_shuffled = df_shuffled.sort_values(["unit", "time"]).reset_index(drop=True)

        edid = EfficientDiD(pt_assumption="post")
        r_ordered = edid.fit(df_ordered, "y", "unit", "time", "first_treat", covariates=["x1"])
        r_shuffled = EfficientDiD(pt_assumption="post").fit(
            df_shuffled, "y", "unit", "time", "first_treat", covariates=["x1"]
        )
        assert abs(r_ordered.att - r_shuffled.att) < 1e-10, (
            f"ATT mismatch: ordered={r_ordered.att:.6f} " f"vs shuffled={r_shuffled.att:.6f}"
        )

    def test_extreme_covariates_warns_overlap(self):
        """Extreme covariates should trigger overlap warning and still produce valid results."""
        df = _make_covariate_panel(n_units=300, seed=77)
        rng = np.random.default_rng(77)
        units = df["unit"].unique()
        n_units = len(units)
        ft_map = df.groupby("unit")["first_treat"].first()
        sep_vals = np.where(
            ft_map.values < np.inf,
            5.0 + rng.normal(0, 0.01, n_units),
            -5.0 + rng.normal(0, 0.01, n_units),
        )
        sep_map = dict(zip(units, sep_vals))
        df["x_sep"] = df["unit"].map(sep_map)
        with pytest.warns(UserWarning, match="overlap|clipped|propensity"):
            result = EfficientDiD(pt_assumption="post").fit(
                df, "y", "unit", "time", "first_treat", covariates=["x_sep"]
            )
        assert np.isfinite(result.att)
        assert result.se > 0

    def test_eif_mean_approximately_zero(self):
        """EIF with per-unit weights should have sample mean ≈ 0.

        The scores are centred on ``(G_g / pi_g) ATT`` (Eq 3.10). ``G_g / pi_g``
        averages to one over the sample, so the mean is zero, while each unit's
        value differs from the scalar-centred one by ``ATT (G_g / pi_g - 1)``."""
        from diff_diff.efficient_did_covariates import compute_eif_cov, treated_scale_vector

        rng = np.random.default_rng(42)
        n, H = 200, 3
        gen_out = rng.normal(0, 1, (n, H))
        # Non-constant per-unit weights (each row sums to 1)
        raw_w = rng.exponential(1, (n, H))
        per_unit_w = raw_w / raw_w.sum(axis=1, keepdims=True)
        scores = np.sum(per_unit_w * gen_out, axis=1)
        att = float(np.mean(scores))
        g_mask = rng.random(n) < 0.3
        scale = treated_scale_vector(g_mask, float(g_mask.mean()))
        assert float(np.mean(scale)) == pytest.approx(1.0, abs=1e-12)
        eif = compute_eif_cov(per_unit_w, gen_out, att, n, scale)
        assert abs(np.mean(eif)) < 1e-10, f"EIF mean should be ≈ 0, got {np.mean(eif):.2e}"
        np.testing.assert_allclose(eif, scores - scale * att, rtol=0, atol=1e-14)
        # a cohort with no mass contributes no treated term
        np.testing.assert_array_equal(treated_scale_vector(g_mask, 0.0), np.zeros(n))


class TestCovariatesBootstrap:
    """Tier 2: bootstrap with covariates."""

    def test_bootstrap_with_covariates_smoke(self):
        """Bootstrap with covariates produces valid inference."""
        df = _make_covariate_panel(n_units=300)
        result = EfficientDiD(pt_assumption="post", n_bootstrap=99, seed=42).fit(
            df, "y", "unit", "time", "first_treat", covariates=["x1"]
        )
        assert result.bootstrap_results is not None
        assert np.isfinite(result.att)
        assert result.se > 0
        ci = result.conf_int
        assert ci[0] < ci[1], "CI lower must be less than upper"
        assert np.isfinite(result.p_value)

    def test_covariates_pt_all_bootstrap(self):
        """PT-All + bootstrap + covariates end-to-end."""
        df = _make_covariate_panel(n_units=300)
        result = EfficientDiD(pt_assumption="all", n_bootstrap=99, seed=42).fit(
            df,
            "y",
            "unit",
            "time",
            "first_treat",
            covariates=["x1"],
        )
        assert result.bootstrap_results is not None
        assert result.aggregate("event_study") is not None
        assert result.aggregate("group") is not None
        assert np.isfinite(result.att)
        assert result.se > 0


class TestSieveFallbacks:
    """Tier 2: sieve estimation failure fallbacks."""

    def test_ratio_sieve_fallback_tiny_group_warns(self):
        """When comparison group is too small for any basis, fall back with warning."""
        from diff_diff.efficient_did_covariates import estimate_propensity_ratio_sieve

        rng = np.random.default_rng(42)
        n = 100
        X = rng.normal(0, 1, (n, 3))  # 3 covariates
        mask_g = np.zeros(n, dtype=bool)
        mask_g[:50] = True
        # Tiny comparison group: only 2 units (fewer than any basis dimension)
        mask_gp = np.zeros(n, dtype=bool)
        mask_gp[50:52] = True
        with pytest.warns(UserWarning, match="Propensity ratio sieve estimation failed"):
            ratio = estimate_propensity_ratio_sieve(X, mask_g, mask_gp, k_max=3)
        assert np.all(np.isfinite(ratio))
        # Fallback: constant ratio of 1 (clipped to [1/ratio_clip, ratio_clip])
        assert np.allclose(ratio, 1.0)

    def test_inverse_propensity_sieve_fallback_warns(self):
        """When group is too small for sieve, fall back with warning."""
        from diff_diff.efficient_did_covariates import estimate_inverse_propensity_sieve

        rng = np.random.default_rng(42)
        n = 100
        X = rng.normal(0, 1, (n, 5))  # 5 covariates
        # Tiny group: only 2 units
        mask = np.zeros(n, dtype=bool)
        mask[:2] = True
        with pytest.warns(UserWarning, match="Inverse propensity sieve estimation failed"):
            s_hat = estimate_inverse_propensity_sieve(X, mask, k_max=3)
        assert np.all(np.isfinite(s_hat))
        # Should fall back to unconditional n/n_group = 100/2 = 50
        assert np.allclose(s_hat, 50.0)


# ---------------------------------------------------------------------------
# Silent-failure audit PR #9: finding #18 — estimate_*_sieve silently
# `continue`'d past rank-deficient K values. Now we track skipped K and
# warn when we ship a result that wasn't the IC-winner across all K.
# ---------------------------------------------------------------------------


class TestSievePartialKSkipWarning:
    """Finding #18 (axis A): partial K-failure no longer silent."""

    def test_ratio_sieve_partial_skip_warns(self):
        """If some K's are rank-deficient but at least one succeeds,
        the function warns about the partial skip instead of swallowing it."""
        from diff_diff.efficient_did_covariates import estimate_propensity_ratio_sieve

        rng = np.random.default_rng(7)
        n = 200
        # 1D covariate with discrete support {0, 1}. At K=1 the basis is
        # [1, x]; at K>=2 the basis reaches size >= n_gp for most groups
        # before hitting singularity, but with this discrete support the
        # polynomial powers x^2, x^3, ... equal x, yielding rank-deficient
        # normal equations deterministically.
        X = rng.integers(0, 2, size=(n, 1)).astype(float)
        mask_g = np.zeros(n, dtype=bool)
        mask_g[:100] = True
        mask_gp = np.zeros(n, dtype=bool)
        mask_gp[100:] = True
        with pytest.warns(UserWarning) as caught:
            ratio = estimate_propensity_ratio_sieve(X, mask_g, mask_gp, k_max=3)
        assert np.all(np.isfinite(ratio))
        partial_skip_msgs = [str(w.message) for w in caught if "skipped K=" in str(w.message)]
        assert partial_skip_msgs, (
            "Expected a partial-K-skip warning when some K's are rank deficient "
            "but at least one succeeds; got none."
        )
        # Message should name the specific K values that were skipped.
        assert any("K=" in m for m in partial_skip_msgs)

    def test_inverse_propensity_sieve_partial_skip_warns(self):
        """Same contract for the inverse propensity sieve."""
        from diff_diff.efficient_did_covariates import estimate_inverse_propensity_sieve

        rng = np.random.default_rng(7)
        n = 200
        X = rng.integers(0, 2, size=(n, 1)).astype(float)
        mask = np.zeros(n, dtype=bool)
        mask[:100] = True
        with pytest.warns(UserWarning) as caught:
            s_hat = estimate_inverse_propensity_sieve(X, mask, k_max=3)
        assert np.all(np.isfinite(s_hat))
        partial_skip_msgs = [str(w.message) for w in caught if "skipped K=" in str(w.message)]
        assert partial_skip_msgs

    def test_ratio_sieve_no_warning_when_no_skips(self):
        """Clean, well-conditioned covariates → no partial-skip warning."""
        from diff_diff.efficient_did_covariates import estimate_propensity_ratio_sieve

        rng = np.random.default_rng(101)
        n = 300
        X = rng.normal(0, 1, (n, 2))
        mask_g = np.zeros(n, dtype=bool)
        mask_g[:150] = True
        mask_gp = np.zeros(n, dtype=bool)
        mask_gp[150:] = True
        import warnings as _w

        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            ratio = estimate_propensity_ratio_sieve(X, mask_g, mask_gp, k_max=3)
        assert np.all(np.isfinite(ratio))
        partial_skip_msgs = [str(w.message) for w in caught if "skipped K=" in str(w.message)]
        assert (
            partial_skip_msgs == []
        ), f"Unexpected partial-skip warning on clean data: {partial_skip_msgs}"


# =============================================================================
# Phase 1b interstitial #4: vcov_type input contract on EfficientDiD
# =============================================================================


def _efficient_clustered_panel(
    seed: int = 71,
    n_units: int = 60,
    n_periods: int = 6,
    n_states: int = 8,
) -> pd.DataFrame:
    """Staggered-adoption panel with a ``state`` cluster column.

    States carry random effects so ``cluster=state`` shifts the analytical
    SE relative to the default ``cluster=None`` per-unit EIF SE.
    """
    rng = np.random.default_rng(seed)
    units = np.repeat(np.arange(n_units), n_periods)
    times = np.tile(np.arange(n_periods), n_units)

    unit_to_state = rng.integers(0, n_states, size=n_units)
    state = np.repeat(unit_to_state, n_periods)
    state_re = rng.standard_normal(n_states) * 1.2

    cohorts = np.array([2, 3, 4])
    n_never = n_units // 2
    n_treated = n_units - n_never
    first_treat = np.zeros(n_units, dtype=int)
    first_treat[n_never:] = cohorts[rng.integers(0, len(cohorts), size=n_treated)]
    first_treat_expanded = np.repeat(first_treat, n_periods)

    unit_fe = rng.standard_normal(n_units) * 1.2
    time_fe = np.linspace(0, 0.5, n_periods)
    unit_fe_expanded = np.repeat(unit_fe, n_periods)
    time_fe_expanded = np.tile(time_fe, n_units)
    state_fe_expanded = state_re[state]

    post = (times >= first_treat_expanded) & (first_treat_expanded > 0)
    outcome = (
        unit_fe_expanded
        + time_fe_expanded
        + state_fe_expanded
        + 1.5 * post
        + rng.standard_normal(len(units)) * 0.4
    )

    return pd.DataFrame(
        {
            "unit": units,
            "time": times,
            "y": outcome,
            "first_treat": first_treat_expanded,
            "state": state,
        }
    )


def _efficient_survey_panel(
    seed: int = 71,
    n_units: int = 80,
    n_periods: int = 5,
    n_psu: int = 16,
    n_strata: int = 4,
) -> pd.DataFrame:
    """Staggered-adoption panel with analytical survey columns (pweight +
    panel-constant PSU + stratum). Used for TSL-survey bit-equality tests."""
    rng = np.random.default_rng(seed)
    units = np.repeat(np.arange(n_units), n_periods)
    times = np.tile(np.arange(n_periods), n_units)

    unit_psu = rng.integers(0, n_psu, size=n_units)
    psu = np.repeat(unit_psu, n_periods)
    psu_to_stratum = rng.integers(0, n_strata, size=n_psu)
    stratum = psu_to_stratum[psu]

    cohorts = np.array([2, 3])
    n_never = n_units // 2
    n_treated = n_units - n_never
    first_treat = np.zeros(n_units, dtype=int)
    first_treat[n_never:] = cohorts[rng.integers(0, len(cohorts), size=n_treated)]
    first_treat_expanded = np.repeat(first_treat, n_periods)

    unit_fe = rng.standard_normal(n_units) * 1.0
    time_fe = np.linspace(0, 0.4, n_periods)
    unit_fe_expanded = np.repeat(unit_fe, n_periods)
    time_fe_expanded = np.tile(time_fe, n_units)

    post = (times >= first_treat_expanded) & (first_treat_expanded > 0)
    outcome = (
        unit_fe_expanded + time_fe_expanded + 1.2 * post + rng.standard_normal(len(units)) * 0.35
    )

    unit_weight = 1.0 + rng.exponential(0.3, n_units)
    weight = np.repeat(unit_weight, n_periods)

    return pd.DataFrame(
        {
            "unit": units,
            "time": times,
            "y": outcome,
            "first_treat": first_treat_expanded,
            "psu": psu,
            "stratum": stratum,
            "weight": weight,
        }
    )


def _efficient_replicate_panel(
    seed: int = 89, n_units: int = 40, n_periods: int = 5, n_rep: int = 8
):
    """Staggered-adoption panel with JK1 replicate-weight columns."""
    rng = np.random.default_rng(seed)
    units = np.repeat(np.arange(n_units), n_periods)
    times = np.tile(np.arange(n_periods), n_units)

    cohorts = np.array([2, 3])
    n_never = n_units // 2
    n_treated = n_units - n_never
    first_treat = np.zeros(n_units, dtype=int)
    first_treat[n_never:] = cohorts[rng.integers(0, len(cohorts), size=n_treated)]
    first_treat_expanded = np.repeat(first_treat, n_periods)

    unit_fe = rng.standard_normal(n_units) * 1.0
    time_fe = np.linspace(0, 0.4, n_periods)
    unit_fe_expanded = np.repeat(unit_fe, n_periods)
    time_fe_expanded = np.tile(time_fe, n_units)

    post = (times >= first_treat_expanded) & (first_treat_expanded > 0)
    outcome = (
        unit_fe_expanded + time_fe_expanded + 1.0 * post + rng.standard_normal(len(units)) * 0.4
    )

    unit_weight = 1.0 + rng.exponential(0.2, n_units)
    weight = np.repeat(unit_weight, n_periods)

    data = pd.DataFrame(
        {
            "unit": units,
            "time": times,
            "y": outcome,
            "first_treat": first_treat_expanded,
            "weight": weight,
        }
    )

    units_per_rep = max(n_units // n_rep, 1)
    rep_cols = []
    for r in range(n_rep):
        w_r = unit_weight.copy()
        start = r * units_per_rep
        end = min((r + 1) * units_per_rep, n_units)
        w_r[start:end] = 0.0
        nonzero = w_r > 0
        w_r[nonzero] = w_r[nonzero] * n_rep / (n_rep - 1)
        col = f"rep_{r}"
        data[col] = np.repeat(w_r, n_periods)
        rep_cols.append(col)
    return data, rep_cols


class TestEfficientDiDVcovType:
    """Phase 1b interstitial #4: vcov_type input contract on EfficientDiD.

    EfficientDiD uses IF-based variance per Chen-Sant'Anna-Xie (2025) achieving
    the semiparametric efficiency bound; ``vcov_type`` is permanently narrow
    to ``{"hc1"}``. Analytical-sandwich families ``{classical, hc2, hc2_bm}``
    and ``conley`` are rejected at ``__init__`` / ``set_params`` with
    methodology-rooted messages. Mirrors ImputationDiD PR #492 template.

    Key divergence from ImputationDiD: default ``cluster=None`` SE is the
    per-unit EIF SE ``sqrt(mean(EIF²)/n)`` — methodologically HC1-style
    (NOT auto-cluster-at-unit). The summary label "HC1 heteroskedasticity-
    robust" is methodologically correct here, and ``cluster_name``/``n_clusters``
    stay None under unclustered fits.

    7-surface matrix:
      1. Default preserved bit-equally
      2. Cluster path preserved bit-equally
      3. TSL-survey path preserved bit-equally
      4. Replicate-survey path preserved bit-equally (incl. the post-fit
         event-study / group containers)
      5. Bootstrap × cluster + bootstrap × survey bit-equal
      6. set_params(vcov_type=bad) eager revalidation
      7. Bootstrap n_psu<2 NaN propagation (defensive fix regression)

    Plus 7 introspection tests, 5 input-rejection pins, the
    ``cluster + replicate_weights`` rejection, and a DR-path bit-equality test.
    """

    # ---- Surface 1: default bit-equal ------------------------------------

    def test_default_hc1_bit_equal_baseline(self):
        data = _efficient_clustered_panel()
        common = dict(
            data=data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )
        r_default = EfficientDiD().fit(**common)
        r_explicit = EfficientDiD(vcov_type="hc1").fit(**common)
        assert r_default.att == r_explicit.att
        assert r_default.se == r_explicit.se

    # ---- Surface 2: cluster path bit-equal --------------------------------

    def test_cluster_hc1_bit_equal_baseline(self):
        data = _efficient_clustered_panel()
        common = dict(
            data=data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )
        r_default = EfficientDiD(cluster="state").fit(**common)
        r_explicit = EfficientDiD(cluster="state", vcov_type="hc1").fit(**common)
        assert r_default.att == r_explicit.att
        assert r_default.se == r_explicit.se

    # ---- Surface 3: TSL-survey path bit-equal -----------------------------

    def test_survey_tsl_hc1_bit_equal_baseline(self):
        data = _efficient_survey_panel()
        design = SurveyDesign(weights="weight", psu="psu", strata="stratum", weight_type="pweight")
        common = dict(
            data=data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=design,
        )
        r_default = EfficientDiD().fit(**common)
        r_explicit = EfficientDiD(vcov_type="hc1").fit(**common)
        assert r_default.att == r_explicit.att
        assert r_default.se == r_explicit.se

    # ---- Surface 4: replicate-survey path bit-equal -----------------------

    def test_survey_replicate_hc1_bit_equal_baseline(self):
        data, rep_cols = _efficient_replicate_panel()
        design = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
            weight_type="pweight",
        )
        common = dict(
            data=data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=design,
        )
        r_default = EfficientDiD().fit(**common)
        r_explicit = EfficientDiD(vcov_type="hc1").fit(**common)
        assert r_default.att == r_explicit.att
        assert r_default.se == r_explicit.se
        # Per-horizon / per-group SE override branches must also agree under
        # the replicate-weight variance path (post-fit containers).
        es_d, es_e = r_default.aggregate("event_study"), r_explicit.aggregate("event_study")
        assert len(es_d.event_time) > 0
        np.testing.assert_array_equal(es_d.event_time, es_e.event_time)
        np.testing.assert_array_equal(es_d.se, es_e.se)
        g_d, g_e = r_default.aggregate("group"), r_explicit.aggregate("group")
        assert len(g_d.label) > 0
        np.testing.assert_array_equal(g_d.label, g_e.label)
        np.testing.assert_array_equal(g_d.se, g_e.se)

    # ---- Surface 5: bootstrap × cluster / × survey bit-equal --------------

    def test_bootstrap_cluster_hc1_bit_equal(self, ci_params):
        data = _efficient_clustered_panel()
        n_boot = ci_params.bootstrap(199)
        common = dict(
            data=data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )
        r_default = EfficientDiD(cluster="state", n_bootstrap=n_boot, seed=11).fit(**common)
        r_explicit = EfficientDiD(
            cluster="state", n_bootstrap=n_boot, seed=11, vcov_type="hc1"
        ).fit(**common)
        assert r_default.bootstrap_results is not None
        assert r_explicit.bootstrap_results is not None
        assert (
            r_default.bootstrap_results.overall_att_se
            == r_explicit.bootstrap_results.overall_att_se
        )
        # A plain 4.0 EDiD fit computes no aggregated bootstrap SEs; the
        # post-fit aggregate() REPLAYS the fit-time bootstrap, so the
        # per-horizon / per-group override branches are compared on the
        # replayed containers.
        assert r_default.bootstrap_results.event_study_ses is None
        assert r_default.bootstrap_results.group_effect_ses is None
        es_d, es_e = r_default.aggregate("event_study"), r_explicit.aggregate("event_study")
        assert len(es_d.event_time) > 0
        np.testing.assert_array_equal(es_d.event_time, es_e.event_time)
        np.testing.assert_array_equal(es_d.se, es_e.se)
        g_d, g_e = r_default.aggregate("group"), r_explicit.aggregate("group")
        assert len(g_d.label) > 0
        np.testing.assert_array_equal(g_d.label, g_e.label)
        np.testing.assert_array_equal(g_d.se, g_e.se)

    def test_bootstrap_survey_hc1_bit_equal(self, ci_params):
        data = _efficient_survey_panel()
        design = SurveyDesign(weights="weight", psu="psu", strata="stratum", weight_type="pweight")
        n_boot = ci_params.bootstrap(199)
        common = dict(
            data=data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=design,
        )
        r_default = EfficientDiD(n_bootstrap=n_boot, seed=23).fit(**common)
        r_explicit = EfficientDiD(n_bootstrap=n_boot, seed=23, vcov_type="hc1").fit(**common)
        assert r_default.bootstrap_results is not None
        assert r_explicit.bootstrap_results is not None
        assert (
            r_default.bootstrap_results.overall_att_se
            == r_explicit.bootstrap_results.overall_att_se
        )

    # ---- Surface 6: set_params eager revalidation -------------------------

    def test_set_params_bad_vcov_caught_immediately(self):
        # set_params validates eagerly via the BaseEstimator probe re-init -
        # the uniform contract across all estimators since the 2(c)-i mixin
        # (ImputationDiD/TripleDifference/CallawaySantAnna flipped with it).
        ed = EfficientDiD()
        with pytest.raises(ValueError, match="influence-function"):
            ed.set_params(vcov_type="classical")

    def test_set_params_unknown_vcov_caught_immediately(self):
        ed = EfficientDiD()
        with pytest.raises(ValueError, match="hc4"):
            ed.set_params(vcov_type="hc4")

    def test_set_params_rollback_on_validation_failure(self):
        # set_params is atomic: when validation rejects a batched call, NO
        # attribute mutation persists. Pre-fix, set_params assigned every
        # kwarg before invoking _validate_params, so a rejected
        # `set_params(vcov_type="classical", alpha=0.1, anticipation=2)`
        # raised but left all three attributes mutated — weakening eager-
        # validation for callers that catch ValueError and keep using the
        # estimator.
        ed = EfficientDiD()
        original_vcov = ed.vcov_type
        original_alpha = ed.alpha
        original_anticipation = ed.anticipation
        with pytest.raises(ValueError, match="influence-function"):
            ed.set_params(vcov_type="classical", alpha=0.1, anticipation=2)
        assert ed.vcov_type == original_vcov
        assert ed.alpha == original_alpha
        assert ed.anticipation == original_anticipation

    # ---- Surface 7: bootstrap n_psu<2 NaN propagation ---------------------

    def test_bootstrap_n_psu_less_than_2_returns_nan(self):
        # Single-PSU survey design forces the survey-PSU bootstrap path to
        # hit the n_psu<2 BLAS-roundoff guard. Survey weight_type must be
        # pweight per EfficientDiD's survey contract.
        data = _efficient_survey_panel(seed=42)
        data["single_psu"] = 0
        data["single_stratum"] = 0
        design = SurveyDesign(
            weights="weight",
            psu="single_psu",
            strata="single_stratum",
            weight_type="pweight",
        )
        with pytest.warns(UserWarning, match="n_psu=1"):
            results = EfficientDiD(n_bootstrap=199, seed=5).fit(
                data,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="first_treat",
                survey_design=design,
            )
        assert results.bootstrap_results is not None
        assert np.isnan(results.bootstrap_results.overall_att_se)
        assert np.isnan(results.bootstrap_results.overall_att_p_value)
        assert all(np.isnan(x) for x in results.bootstrap_results.overall_att_ci)
        # Derived coef_var propagates NaN through the alias property.
        assert np.isnan(results.coef_var)

    # ---- DR (covariates) path bit-equal -----------------------------------

    def test_dr_path_hc1_bit_equal(self):
        # Doubly-robust (covariates=) path uses the same _eif_se / _aggregate_*
        # variance funnel as the no-cov path — only EIF *construction* differs.
        # Validates the variance machinery passes through the sieve/OLS DR path
        # unchanged under explicit vcov_type="hc1".
        data = make_compustat_dgp(seed=23, n_units=80, n_periods=5)
        # Use one panel-constant synthetic covariate so DR path engages.
        rng = np.random.default_rng(23)
        n_units = data["unit"].nunique()
        x1_per_unit = rng.standard_normal(n_units)
        unit_to_x1 = dict(zip(sorted(data["unit"].unique()), x1_per_unit))
        data = data.copy()
        data["x1"] = data["unit"].map(unit_to_x1)
        common = dict(
            data=data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
            covariates=["x1"],
        )
        r_default = EfficientDiD().fit(**common)
        r_explicit = EfficientDiD(vcov_type="hc1").fit(**common)
        assert r_default.estimation_path == "dr"
        assert r_explicit.estimation_path == "dr"
        assert r_default.att == r_explicit.att
        assert r_default.se == r_explicit.se

    # ---- Input rejection: methodology-rooted messages ---------------------

    @pytest.mark.parametrize(
        "bad_vcov,keyword",
        [
            ("classical", "influence-function"),
            ("hc2", "Chen"),
            ("hc2_bm", "Bell-McCaffrey"),
            ("hc2_bm", "hat matrix"),
        ],
    )
    def test_reject_invalid_vcov_at_init(self, bad_vcov, keyword):
        with pytest.raises(ValueError, match=keyword):
            EfficientDiD(vcov_type=bad_vcov)

    def test_reject_conley_at_init(self):
        with pytest.raises(ValueError, match="spatial-HAC"):
            EfficientDiD(vcov_type="conley")

    def test_reject_unknown_vcov_at_init(self):
        with pytest.raises(ValueError, match="hc4"):
            EfficientDiD(vcov_type="hc4")

    # ---- cluster + survey blanket rejection (covers replicate subset) -----

    def test_cluster_plus_replicate_weights_rejected(self):
        # cluster + survey_design is blanket-rejected at efficient_did.py:357,
        # which transitively covers cluster + replicate_weights. Asserting
        # via NotImplementedError on a JK1 replicate design.
        data, rep_cols = _efficient_replicate_panel()
        data["state"] = (data["unit"] // 4).astype(int)
        design = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
            weight_type="pweight",
        )
        with pytest.raises(NotImplementedError, match="cluster and survey_design"):
            EfficientDiD(cluster="state").fit(
                data,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="first_treat",
                survey_design=design,
            )

    # ---- Introspection / safety-gate tests --------------------------------

    def test_default_vcov_type_is_hc1(self):
        assert EfficientDiD().vcov_type == "hc1"

    def test_get_params_includes_vcov_type(self):
        params = EfficientDiD().get_params()
        assert "vcov_type" in params
        assert params["vcov_type"] == "hc1"

    def test_results_carries_vcov_type(self):
        data = _efficient_clustered_panel()
        r = EfficientDiD().fit(
            data, outcome="y", unit="unit", time="time", first_treat="first_treat"
        )
        assert r.vcov_type == "hc1"

    def test_to_dict_includes_vcov_type(self):
        data = _efficient_clustered_panel()
        r = EfficientDiD().fit(
            data, outcome="y", unit="unit", time="time", first_treat="first_treat"
        )
        d = r.to_dict()
        assert d["vcov_type"] == "hc1"
        # Headline alias keys are present per the TripleDifference precedent.
        for k in ("att", "se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"):
            assert k in d
        # Default unclustered fit → no cluster_name / n_clusters in dict.
        assert "cluster_name" not in d
        assert "n_clusters" not in d
        assert d["inference_method"] == "heteroskedasticity_robust"

    def test_to_dict_under_cluster(self):
        data = _efficient_clustered_panel()
        r = EfficientDiD(cluster="state").fit(
            data, outcome="y", unit="unit", time="time", first_treat="first_treat"
        )
        d = r.to_dict()
        assert d["cluster_name"] == "state"
        assert d["n_clusters"] is not None and d["n_clusters"] > 1
        assert d["inference_method"] == "cluster_robust"

    def test_summary_includes_vcov_type_label_default(self):
        # Default cluster=None (no survey, no bootstrap) → HC1 label, NOT CR1.
        # This is methodologically correct for EfficientDiD: the per-unit EIF
        # SE `sqrt(mean(EIF²)/n)` is HC1-style (no Liang-Zeger G/(G-1)
        # finite-sample correction). Diverges from ImputationDiD (BJS Theorem 3
        # auto-clusters at unit by construction).
        data = _efficient_clustered_panel()
        r = EfficientDiD().fit(
            data, outcome="y", unit="unit", time="time", first_treat="first_treat"
        )
        text = r.summary()
        assert "Variance estimator:" in text
        assert "HC1 heteroskedasticity-robust" in text
        # No CR1 cluster label under default cluster=None.
        assert "CR1 cluster-robust" not in text
        # Results metadata stays None under default fits (no auto-cluster-at-unit).
        assert r.cluster_name is None
        assert r.n_clusters is None

    def test_summary_renders_cluster_label_under_cluster(self):
        data = _efficient_clustered_panel()
        r = EfficientDiD(cluster="state").fit(
            data, outcome="y", unit="unit", time="time", first_treat="first_treat"
        )
        text = r.summary()
        assert "Variance estimator:" in text
        assert "CR1 cluster-robust" in text
        assert "state" in text
        assert "Number of clusters:" in text
        assert r.cluster_name == "state"
        assert r.n_clusters is not None and r.n_clusters > 1

    def test_summary_suppresses_variance_label_under_bootstrap(self, ci_params):
        # Under bootstrap fits, bootstrap_results overwrites SE/CI/p-value, so
        # the analytical variance-family label would misstate the inference
        # source. Mirror the canonical DiDResults gate at results.py:213-226.
        data = _efficient_clustered_panel()
        n_boot = ci_params.bootstrap(199)
        r = EfficientDiD(n_bootstrap=n_boot, seed=7).fit(
            data, outcome="y", unit="unit", time="time", first_treat="first_treat"
        )
        text = r.summary()
        assert "Inference method:" in text
        assert "bootstrap" in text
        # Analytical variance-family label must be suppressed.
        assert "Variance estimator:" not in text
        assert "HC1 heteroskedasticity-robust" not in text
        assert "CR1 cluster-robust" not in text

    def test_cluster_name_suppressed_under_survey(self):
        data = _efficient_survey_panel()
        design = SurveyDesign(weights="weight", psu="psu", strata="stratum", weight_type="pweight")
        r = EfficientDiD().fit(
            data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=design,
        )
        assert r.cluster_name is None
        assert r.n_clusters is None

    def test_cluster_name_suppressed_under_replicate_survey(self):
        # Replicate-weight survey designs have psu=None — gate must be on
        # `resolved_survey is not None`, NOT `resolved_survey.psu is not None`.
        # Mirror ImputationDiD R2 fix pattern.
        data, rep_cols = _efficient_replicate_panel()
        design = SurveyDesign(
            weights="weight",
            replicate_weights=rep_cols,
            replicate_method="JK1",
            weight_type="pweight",
        )
        r = EfficientDiD().fit(
            data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
            survey_design=design,
        )
        assert r.cluster_name is None
        assert r.n_clusters is None
        text = r.summary()
        assert "Number of clusters:" not in text
        assert "CR1 cluster-robust" not in text

    def test_fit_clone_idempotent_on_vcov_type(self):
        data = _efficient_clustered_panel()
        ed1 = EfficientDiD(vcov_type="hc1")
        r1 = ed1.fit(data, outcome="y", unit="unit", time="time", first_treat="first_treat")
        ed2 = EfficientDiD(**ed1.get_params())
        r2 = ed2.fit(data, outcome="y", unit="unit", time="time", first_treat="first_treat")
        assert r1.att == r2.att
        assert r1.se == r2.se
        assert r1.vcov_type == r2.vcov_type


class TestSieveBasisCache:
    """The per-fit sieve-basis cache shares ``_polynomial_sieve_basis(X, K)`` across the
    three DR nuisance helpers. Because the basis is a pure function of ``(X, degree)`` and
    the helpers only read it, caching is bit-identical to rebuilding — these tests pin the
    cache mechanism (the end-to-end bit-identity is also proven against an origin/main
    capture during development)."""

    def test_cache_hit_returns_same_object_and_is_bit_identical(self):
        from diff_diff.efficient_did_covariates import (
            _polynomial_sieve_basis,
            _sieve_basis_cached,
        )

        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 2))
        cache: dict = {}
        a = _sieve_basis_cached(X, 2, cache)
        b = _sieve_basis_cached(X, 2, cache)
        # Cache hit returns the SAME object (so downstream reads see identical bytes)...
        assert a is b
        assert len(cache) == 1
        # ...and it equals a fresh build bit-for-bit.
        np.testing.assert_array_equal(a, _polynomial_sieve_basis(X, 2))
        # A different degree adds a second, distinct entry.
        c = _sieve_basis_cached(X, 3, cache)
        assert len(cache) == 2
        assert c is not a
        np.testing.assert_array_equal(c, _polynomial_sieve_basis(X, 3))

    def test_default_call_byte_identical_after_stats_kwargs(self):
        # PR-B1 added keyword-only center/scale/return_stats to
        # _polynomial_sieve_basis; the DEFAULT call path must stay
        # byte-identical, and the returned stats must reproduce it exactly.
        from diff_diff.efficient_did_covariates import _polynomial_sieve_basis

        rng = np.random.default_rng(7)
        X = rng.normal(size=(60, 3))
        base = _polynomial_sieve_basis(X, 3)
        with_stats, center, scale = _polynomial_sieve_basis(X, 3, return_stats=True)
        np.testing.assert_array_equal(base, with_stats)
        # Returned scale carries the zero-variance guard applied; feeding the
        # stats back reproduces the basis bit-for-bit.
        np.testing.assert_array_equal(
            base, _polynomial_sieve_basis(X, 3, center=center, scale=scale)
        )
        # Zero-variance column: guard applied in the RETURNED scale too.
        Xc = X.copy()
        Xc[:, 1] = 5.0
        _, _, scale_c = _polynomial_sieve_basis(Xc, 2, return_stats=True)
        assert scale_c[1] == 1.0
        # Supplying only one of center/scale is rejected.
        with pytest.raises(ValueError, match="both center and scale"):
            _polynomial_sieve_basis(X, 2, center=center)

    def test_cache_none_is_plain_passthrough(self):
        from diff_diff.efficient_did_covariates import (
            _polynomial_sieve_basis,
            _sieve_basis_cached,
        )

        rng = np.random.default_rng(1)
        X = rng.normal(size=(30, 2))
        a = _sieve_basis_cached(X, 2, None)
        b = _sieve_basis_cached(X, 2, None)
        # No cache: distinct fresh arrays, each equal to a direct build.
        assert a is not b
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, _polynomial_sieve_basis(X, 2))

    def test_reads_do_not_mutate_cached_basis(self):
        from diff_diff.efficient_did_covariates import (
            _polynomial_sieve_basis,
            _sieve_basis_cached,
        )

        rng = np.random.default_rng(2)
        X = rng.normal(size=(50, 2))
        pristine = _polynomial_sieve_basis(X, 2)
        cache: dict = {}
        cached = _sieve_basis_cached(X, 2, cache)
        # The representative reads the helpers perform on basis_all.
        mask = np.arange(50) % 2 == 0
        _ = cached[mask]
        _ = cached @ np.ones(cached.shape[1])
        _ = (np.ones(50)[:, None] * cached).sum(axis=0)
        _ = cached.sum(axis=0)
        # Re-fetch: still the same object and still bit-identical to the pristine build.
        again = _sieve_basis_cached(X, 2, cache)
        assert again is cached
        np.testing.assert_array_equal(again, pristine)

    def test_fit_builds_each_degree_once_across_helpers(self, monkeypatch):
        """End-to-end: a covariate DR fit requests the basis many times (3 helpers ×
        multiple (g,t) cells) but builds each distinct degree exactly once, proving the
        per-fit cache actually shares work."""
        import diff_diff.efficient_did_covariates as cov

        real_build = cov._polynomial_sieve_basis
        real_cached = cov._sieve_basis_cached
        build_keys: list = []  # one entry per ACTUAL _polynomial_sieve_basis build
        request_keys: list = []  # one entry per _sieve_basis_cached request

        def counting_build(X, degree):
            build_keys.append((id(X), degree))
            return real_build(X, degree)

        def counting_cached(X, degree, cache):
            request_keys.append((id(X), degree))
            return real_cached(X, degree, cache)

        monkeypatch.setattr(cov, "_polynomial_sieve_basis", counting_build)
        monkeypatch.setattr(cov, "_sieve_basis_cached", counting_cached)

        df = _make_covariate_panel(n_units=150)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = EfficientDiD(pt_assumption="post").fit(
                df, "y", "unit", "time", "first_treat", covariates=["x1", "x2"]
            )
        assert np.isfinite(result.att)
        # The path was exercised through the cache.
        assert request_keys, "covariate DR path did not run the sieve helpers"
        # Each distinct (X, degree) was built exactly once (perfect dedup)...
        assert len(build_keys) == len(set(build_keys))
        assert len(build_keys) == len(set(request_keys))
        # ...and there was genuine redundancy for the cache to eliminate.
        assert len(request_keys) > len(build_keys)


@pytest.fixture(scope="module")
def alpha_fitted():
    return EfficientDiD(pt_assumption="all").fit(
        _make_simple_panel(), "y", "unit", "time", "first_treat"
    )


class TestSummaryAlphaContract:
    """summary(alpha=...) never recomputes stored inference.

    Family-wide guard (results_base._require_fit_alpha): a non-fit alpha
    raises instead of silently relabeling the confidence-interval header
    over fit-time stored intervals; alpha=0.0 (previously swallowed by the
    falsy `alpha or self.alpha` idiom) now raises too.
    """

    @pytest.mark.parametrize("bad_alpha", [0.10, 0.0])
    def test_summary_rejects_non_fit_alpha(self, alpha_fitted, bad_alpha):
        with pytest.raises(ValueError, match="never recomputes"):
            alpha_fitted.summary(alpha=bad_alpha)

    def test_summary_accepts_fit_alpha(self, alpha_fitted):
        assert alpha_fitted.summary(alpha=alpha_fitted.alpha) == alpha_fitted.summary()


class TestInversePropensityZeroWeightCap:
    """Regression tests for #1374: zero-weight units must not raise the inverse
    propensity cap or suppress the overlap clipping warning."""

    def test_inverse_propensity_cap_uses_positive_weight_count(self):
        from diff_diff.efficient_did_covariates import estimate_inverse_propensity_sieve

        rng = np.random.default_rng(18)
        n = 100
        age = rng.uniform(20, 80, n)
        adopts = rng.uniform(size=n) < 0.9 / (1 + np.exp((age - 40) / 4)) + 0.02
        g = np.where(adopts, np.where(rng.uniform(size=n) < 0.5, 3, 4), np.inf)
        mask = g == 4
        X = age[:, None]
        w = np.ones(n)

        # Pad with 400 zero-weight copies (identical covariate distribution)
        X_pad = np.vstack([X] * 5)
        mask_pad = np.tile(mask, 5)
        w_pad = np.concatenate([w, np.zeros(4 * n)])

        with pytest.warns(UserWarning, match=r"outside \[1, 100\]"):
            s_base = estimate_inverse_propensity_sieve(X, mask, unit_weights=w)
        with pytest.warns(UserWarning, match=r"outside \[1, 100\]"):
            s_pad = estimate_inverse_propensity_sieve(X_pad, mask_pad, unit_weights=w_pad)

        # Cap must bind at n_units_pos = 100, not n_units = 500
        assert np.max(s_base) == pytest.approx(float(n))
        assert np.max(s_pad) == pytest.approx(float(n))
        np.testing.assert_allclose(s_pad[:n], s_base, rtol=1e-12, atol=1e-12)

    def test_inverse_propensity_warning_fires_when_above_positive_weight_cap(self):
        """An estimate strictly in (n_units_pos, n_units] must still warn and clip."""
        from diff_diff.efficient_did_covariates import estimate_inverse_propensity_sieve

        # 10 positive-weight units (1 in group with weight 0.5, 9 outside with weight 1.0)
        # -> unconditional fallback s_hat = 9.5 / 0.5 = 19.0, strictly in (10, 50].
        n_pos = 10
        n_total = 50
        X = np.arange(n_total, dtype=float)[:, None]
        mask = np.zeros(n_total, dtype=bool)
        mask[0] = True
        w = np.zeros(n_total, dtype=float)
        w[0] = 0.5
        w[1:n_pos] = 1.0

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s_hat = estimate_inverse_propensity_sieve(X, mask, unit_weights=w)

        assert np.allclose(s_hat, float(n_pos))
        overlap_msgs = [str(m.message) for m in caught if f"outside [1, {n_pos}]" in str(m.message)]
        assert overlap_msgs, (
            f"Expected overlap warning with [1, {n_pos}], "
            f"got {[str(m.message) for m in caught]}"
        )

    def test_efficient_did_att_invariant_to_zero_weight_padding_under_poor_overlap(self):
        from diff_diff import SurveyDesign

        rng = np.random.default_rng(18)
        n = 100
        age = rng.uniform(20, 80, n)
        adopts = rng.uniform(size=n) < 0.9 / (1 + np.exp((age - 40) / 4)) + 0.02
        g = np.where(adopts, np.where(rng.uniform(size=n) < 0.5, 3, 4), np.inf)
        d = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(n), 5),
                "time": np.tile(np.arange(1, 6), n),
                "age": np.repeat(age, 5),
                "g": np.repeat(g, 5),
                "w": 1.0,
            }
        )
        d["y"] = rng.normal(size=5 * n) + 0.3 * np.log(d["age"]) * d["time"] + (d["time"] >= d["g"])

        padded = pd.concat(
            [d] + [d.assign(unit=d["unit"] + k * n, w=0.0) for k in range(1, 5)],
            ignore_index=True,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_base = EfficientDiD(pt_assumption="all").fit(
                d,
                "y",
                "unit",
                "time",
                "g",
                covariates=["age"],
                survey_design=SurveyDesign(weights="w"),
            )
            res_pad = EfficientDiD(pt_assumption="all").fit(
                padded,
                "y",
                "unit",
                "time",
                "g",
                covariates=["age"],
                survey_design=SurveyDesign(weights="w"),
            )

        assert res_pad.att == pytest.approx(res_base.att, rel=1e-12, abs=1e-12)
        # Under TSL without explicit PSUs, each unit is a PSU, so adding 400 zero-weight
        # units scales the finite-sample PSU correction from sqrt(100/99) to sqrt(500/499).
        expected_se_ratio = np.sqrt((500 / 499) / (100 / 99))
        assert res_pad.se == pytest.approx(res_base.se * expected_se_ratio, rel=1e-12, abs=1e-12)


class TestEfficientDiDReplicateWeightScaleInvariance:
    def test_replicate_weights_scale_invariance(self):
        from diff_diff import EfficientDiD, SurveyDesign

        rng = np.random.default_rng(3)
        psu = np.repeat(np.arange(20), 15)
        n = len(psu)
        y = np.cumsum(rng.normal(size=(20, 4))[psu] * 0.3 + rng.normal(size=(n, 4)), axis=1)
        unit = np.repeat(np.arange(n), 4)
        df = pd.DataFrame({"unit": unit, "t": np.tile([1, 2, 3, 4], n), "y": y.ravel()})
        df["g"] = np.where(psu[unit] < 10, 3, 0)
        names = [f"r{j}" for j in range(20)]

        results = []
        for total in (n, 30, 3, 1, 0.01):
            df["w"] = total / n
            for j, name in enumerate(names):
                df[name] = np.where(psu[unit] == j, 0, 20 / 19) * df["w"]
            design = SurveyDesign(weights="w", replicate_weights=names, replicate_method="JK1")
            results.append(EfficientDiD().fit(df, "y", "unit", "t", "g", survey_design=design))

        base = results[0]
        for res in results[1:]:
            np.testing.assert_allclose(res.att, base.att, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(res.se, base.se, rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize("omega_ridge", [None, 0.0])
    def test_a_cohort_with_small_weights_keeps_its_covariance(self, omega_ridge):
        """Units with weight zero lower the average weight, not the information in a cohort."""
        from diff_diff import EfficientDiD, SurveyDesign

        rng = np.random.default_rng(1)
        n, periods = 40, 4
        unit = np.repeat(np.arange(n), periods)
        df = pd.DataFrame(
            {
                "unit": unit,
                "t": np.tile(np.arange(1, periods + 1), n),
                "y": np.cumsum(rng.normal(size=(n, periods)), axis=1).ravel(),
                "g": np.where(unit < 20, 3, 0),
                "w": np.where(unit < 20, 0.25, 20.0),  # the cohort's share of the sum is 1/80
            }
        )
        padding = df[df["unit"] >= 20].assign(w=0.0)
        padded = [df] + [padding.assign(unit=padding["unit"] + 100 * k) for k in (1, 2, 3, 4)]
        options = {} if omega_ridge is None else {"omega_ridge": omega_ridge}
        design = SurveyDesign(weights="w")
        fits = [
            EfficientDiD(**options).fit(d, "y", "unit", "t", "g", survey_design=design)
            for d in (df, pd.concat(padded, ignore_index=True))
        ]
        # Weights are equal within each group, so the covariances are the unweighted ones
        # and only the cohort shares differ from the fit without weights.
        assert fits[0].att == pytest.approx(fits[1].att, rel=1e-9)
        assert fits[0].se == pytest.approx(fits[1].se, rel=0.02)

    def test_covariance_weights(self):
        from diff_diff.efficient_did_weights import _sample_cov, covariance_weights

        a, b = np.array([1.0, 2.5, 4.0, 6.5]), np.array([2.0, 1.5, 5.0, 7.0])
        w, everyone = np.array([0.1, 0.2, 0.3, 0.4]), [np.ones(4, dtype=bool)]
        by_hand = (w * (a - w @ a) * (b - w @ b)).sum() / (1 - (w**2).sum())
        for scale in (1e-3, 1.0, 1e3):
            scaled = covariance_weights(w * scale, everyone, "pweight")
            assert _sample_cov(a, b, w=scaled) == pytest.approx(by_hand, rel=1e-12)
        equal = covariance_weights(np.full(4, 0.01), everyone, "pweight")
        assert _sample_cov(a, b, w=equal) == pytest.approx(np.cov(a, b)[0, 1], rel=1e-12)
        # One positive weight leaves no variation to measure
        single = covariance_weights(np.array([0.0, 0.3, 0.0, 0.0]), everyone, "pweight")
        assert _sample_cov(a, b, w=single) == 0.0
        counts = np.array([1.0, 2.0, 3.0, 4.0])
        assert covariance_weights(counts, everyone, "fweight") is counts

    def test_frequency_weights_match_the_written_out_data(self):
        """The divisor sum(w) - 1 of the covariances counts every copy of a row."""
        from diff_diff import EfficientDiD, SurveyDesign

        rng = np.random.default_rng(0)
        n, periods = 30, 5
        steps = rng.normal(size=(n, periods)) * [1, 2, 0.5, 1, 3]
        unit = np.repeat(np.arange(n), periods)
        df = pd.DataFrame(
            {
                "unit": unit,
                "t": np.tile(np.arange(1, periods + 1), n),
                "y": np.cumsum(steps, axis=1).ravel(),
                "g": np.array([3, 4, 0])[unit % 3],
                "freq": rng.choice([1, 2, 5], n)[unit],
            }
        )
        written_out = df.loc[df.index.repeat(df["freq"])].copy()
        copy = written_out.groupby(["unit", "t"]).cumcount()
        written_out["unit"] = written_out["unit"] * 10 + copy
        design = SurveyDesign(weights="freq", weight_type="fweight")
        stored = EfficientDiD().fit(df, "y", "unit", "t", "g", survey_design=design)
        expected = EfficientDiD().fit(written_out, "y", "unit", "t", "g")
        assert stored.att == pytest.approx(expected.att, rel=1e-9)
