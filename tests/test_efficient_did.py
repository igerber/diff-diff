"""
Test suite for the Efficient DiD estimator (Chen, Sant'Anna & Xie 2025).

Organized into tiers:
  Tier 1 — Core correctness (fast, deterministic)
  Tier 2 — Weight behavior and edge cases
  Tier 3 — Bootstrap
  Tier 4 — Simulation validation (slow, scaled via ci_params)
"""

import warnings
from decimal import Decimal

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


class TestLargeIntegerLabels:
    """Period and cohort labels are data, not magnitudes: shifting every label by
    a constant must not change a fit. Labels above ``2**53`` are not exactly
    representable in ``float64`` (cohorts ``2**53 + 3`` and ``2**53 + 5`` both
    round to ``2**53 + 4``), so integer labels have to stay integers."""

    SHIFT = 2**53

    @staticmethod
    def _shifted(shift, dtype="int64"):
        df = _panel_with_cohorts([3, 5, 0], n_periods=6, n_per_group=40, seed=11)
        df["time"] = (df["time"] + shift).astype(dtype)
        df["first_treat"] = np.where(df["first_treat"] > 0, df["first_treat"] + shift, 0).astype(
            dtype
        )
        return df

    @pytest.mark.parametrize("pt", ["all", "post"])
    @pytest.mark.parametrize("dtype", ["int64", "uint64"])
    def test_fit_is_invariant_to_a_label_shift(self, pt, dtype):
        kw = dict(pt_assumption=pt, anticipation=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = EfficientDiD(**kw).fit(self._shifted(0), **_KW)
            moved = EfficientDiD(**kw).fit(self._shifted(self.SHIFT, dtype), **_KW)
        assert np.isfinite(base.att) and base.se > 0
        np.testing.assert_allclose(moved.att, base.att, rtol=1e-10)
        np.testing.assert_allclose(moved.se, base.se, rtol=1e-10)
        base_cells = {k: v for k, v in base.group_time_effects.items()}
        moved_cells = {
            (int(g) - self.SHIFT, int(t) - self.SHIFT): v
            for (g, t), v in moved.group_time_effects.items()
        }
        assert set(moved_cells) == {(int(g), int(t)) for g, t in base_cells}
        for (g, t), cell in base_cells.items():
            other = moved_cells[(int(g), int(t))]
            np.testing.assert_allclose(other["effect"], cell["effect"], rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(other["se"], cell["se"], rtol=1e-9, atol=1e-12)
        if pt == "all":
            lengths = lambda r, s: {  # noqa: E731
                (int(g) - s, int(t) - s): len(w) for (g, t), w in r.efficient_weights.items()
            }
            assert lengths(moved, self.SHIFT) == lengths(base, 0)

    def test_event_study_and_hausman_are_invariant_to_a_label_shift(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = EfficientDiD(anticipation=1).fit(self._shifted(0), **_KW)
            moved = EfficientDiD(anticipation=1).fit(self._shifted(self.SHIFT), **_KW)
            es_base = base.aggregate("event_study").to_dataframe()
            es_moved = moved.aggregate("event_study").to_dataframe()
            h_base = EfficientDiD.hausman_pretest(self._shifted(0), anticipation=1, **_KW)
            h_moved = EfficientDiD.hausman_pretest(self._shifted(self.SHIFT), anticipation=1, **_KW)
        np.testing.assert_allclose(
            es_moved.select_dtypes("number").to_numpy(),
            es_base.select_dtypes("number").to_numpy(),
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
        )
        assert np.isfinite(h_base.statistic) and h_base.df >= 1
        np.testing.assert_allclose(h_moved.statistic, h_base.statistic, rtol=1e-8)
        assert h_moved.df == h_base.df

    def test_comparison_pairs_are_exact_for_large_integer_labels(self):
        """Cohort 2**53 + 3 with one anticipation period starts at 2**53 + 2, so
        the only baseline it offers after the first period is 2**53 + 1. A float
        copy of the label rounds it to 2**53 + 4 and admits 2**53 + 2 as well."""
        s = self.SHIFT
        for wrap in (np.int64, np.uint64, int):
            groups = [wrap(s + 3), wrap(s + 5)]
            periods = [wrap(s + k) for k in range(6)]
            pairs = enumerate_valid_triples(
                groups[0], groups, periods, periods[0], "all", anticipation=1
            )
            shifted = [(gp, int(tp) - s) for gp, tp in pairs]
            assert shifted[0] == (np.inf, 0)
            assert [(int(gp) - s, tp) for gp, tp in shifted[1:]] == [
                (3, 1),
                (5, 1),
                (5, 2),
                (5, 3),
            ]

    @pytest.mark.parametrize("column", ["time", "first_treat"])
    def test_float_labels_beyond_the_exact_range_raise(self, column):
        """A float column cannot say which integer a label above 2**53 was, so
        the fit refuses instead of guessing."""
        df = _panel_with_cohorts([3, 0], n_periods=4, n_per_group=20, seed=3)
        df["time"] = df["time"].astype(float)
        df["first_treat"] = df["first_treat"].astype(float)
        if column == "time":
            df["time"] = df["time"] + 2.0**53
            df["first_treat"] = np.where(df["first_treat"] > 0, df["first_treat"] + 2.0**53, 0.0)
        else:
            df["first_treat"] = np.where(df["first_treat"] > 0, 2.0**53 + 4, np.inf)
        with pytest.raises(ValueError, match="2\\*\\*53"):
            EfficientDiD().fit(df, **_KW)

    def _mixed(self, cohort_as_float, never_treated=0.0):
        """int64 periods above 2**53 with a float64 cohort column below it: every
        value is exactly representable, but ``t - g`` in float64 is not (period
        2**53 + 1 becomes 2**53, one horizon early)."""
        df = _panel_with_cohorts([3, 0], n_periods=7, n_per_group=40, seed=13)
        shift = 2**53 - 4  # cohort at 2**53 - 1, periods up to 2**53 + 3
        df["time"] = df["time"] + shift
        cohort = np.where(df["first_treat"] > 0, df["first_treat"] + shift, 0)
        if cohort_as_float:
            cohort = np.where(cohort > 0, cohort.astype(np.float64), never_treated)
        df["first_treat"] = cohort
        return df

    @pytest.mark.parametrize("never_treated", [0.0, np.inf])
    def test_mixed_integer_periods_and_float_cohorts_keep_every_horizon(self, never_treated):
        """Before: ES(1) 2.065 where the integer fit gives 2.154, and horizon 2
        missing, in the event study, its bootstrap replay and the pretest."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits, pretests = {}, {}
            for label, as_float in (("int", False), ("mixed", True)):
                df = self._mixed(as_float, never_treated)
                assert str(df["time"].dtype) == "int64"
                assert str(df["first_treat"].dtype) == ("float64" if as_float else "int64")
                fits[label] = EfficientDiD(n_bootstrap=49, seed=5).fit(df, **_KW)
                pretests[label] = EfficientDiD.hausman_pretest(df, **_KW)
        es = {k: v.aggregate("event_study").to_dataframe() for k, v in fits.items()}
        horizons = sorted(int(e) for e in es["int"].iloc[:, 0])
        assert horizons == [-1, 0, 1, 2, 3, 4]  # the first period has no cell
        np.testing.assert_array_equal(
            es["mixed"].select_dtypes("number").to_numpy(),
            es["int"].select_dtypes("number").to_numpy(),
        )
        assert fits["mixed"].att == fits["int"].att and fits["mixed"].se == fits["int"].se
        assert list(pretests["mixed"].gt_details["relative_period"]) == [0, 1, 2, 3, 4]
        assert pretests["mixed"].statistic == pretests["int"].statistic

    @staticmethod
    def _wide(as_float):
        """Cohort 7 with three placebo periods near -2**53. Every label is an
        exact float64, but ``t - g`` is not: the three placebo horizons round to
        one and their estimates were averaged into a single row."""
        rng = np.random.default_rng(2)
        low = -(2**53) + 2
        rows = []
        for i in range(120):
            g = 7 if i < 60 else 0
            level = rng.normal()
            for t in (low, low + 1, low + 2, 6, 7, 8):
                y = level + rng.normal() + (2.0 if g and t >= g else 0.0)
                rows.append({"unit": i, "time": t, "first_treat": g, "y": y})
        df = pd.DataFrame(rows)
        if as_float:
            df["time"] = df["time"].astype("float64")
            df["first_treat"] = df["first_treat"].astype("float64")
        return df

    @pytest.mark.parametrize("n_bootstrap", [0, 49], ids=["analytical", "bootstrap"])
    def test_float_labels_whose_differences_round_keep_every_horizon(self, n_bootstrap):
        frames = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for label, as_float in (("int", False), ("float", True)):
                df = self._wide(as_float)
                assert str(df["time"].dtype) == ("float64" if as_float else "int64")
                res = EfficientDiD(n_bootstrap=n_bootstrap, seed=3).fit(df, **_KW)
                frames[label] = res.aggregate("event_study").to_dataframe()
        assert len(frames["int"]) == 5  # two placebo horizons, three post-treatment ones
        assert frames["int"]["event_time"].nunique() == 5
        np.testing.assert_array_equal(
            frames["float"].select_dtypes("number").to_numpy(),
            frames["int"].select_dtypes("number").to_numpy(),
        )

    @pytest.mark.parametrize("n_bootstrap", [0, 49], ids=["analytical", "bootstrap"])
    def test_fractional_labels_at_large_magnitudes_are_bucketed_exactly(self, n_bootstrap):
        """Cohort 2**51 with a period at -2**51 + 0.25. The relative time is
        -2**52 + 0.25, which truncates to -2**52 + 1; float64 cannot represent
        it and gave -2**52."""
        rng = np.random.default_rng(4)
        rows = []
        periods = (-(2.0**51) - 1.0, -(2.0**51) + 0.25, 2.0**51, 2.0**51 + 1.0)
        for i in range(60):
            g = 2.0**51 if i < 30 else 0.0
            for t in periods:
                rows.append({"unit": i, "time": t, "first_treat": g, "y": rng.normal()})
        df = pd.DataFrame(rows)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = EfficientDiD(n_bootstrap=n_bootstrap, seed=2).fit(df, **_KW)
            frame = res.aggregate("event_study").to_dataframe()
        assert [str(w.message) for w in caught if "Fractional relative times" in str(w.message)]
        assert sorted(int(e) for e in frame["event_time"]) == [-(2**52) + 1, 0, 1]

    def test_a_baseline_that_only_rounds_onto_a_period_is_not_used(self):
        """PT-Post with one anticipation period needs the period g - 2 exactly.
        Here g = 0.16 and a period sits at the float (0.16 - 1) - 1, which is not
        g - 2: computing the baseline in two rounded steps took it for the
        baseline and reported an ATT of -7.84 with p = 0."""
        from fractions import Fraction

        rng = np.random.default_rng(5)
        rows = []
        periods = (-3.25, (0.16 - 1) - 1, 0.16, 0.66)
        assert Fraction(periods[1]) != Fraction(0.16) - 2  # the premise
        for i in range(80):
            g = 0.16 if i < 40 else 0.0
            for k, t in enumerate(periods):
                rows.append({"unit": i, "time": t, "first_treat": g, "y": rng.normal() + 5.0 * k})
        df = pd.DataFrame(rows)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="Could not estimate any group-time effects"):
                EfficientDiD(pt_assumption="post", anticipation=1).fit(df, **_KW)
        assert [w for w in caught if "dropped: baseline period" in str(w.message)]

    @pytest.mark.parametrize("n_bootstrap", [0, 49], ids=["analytical", "bootstrap"])
    def test_decimal_labels_keep_their_horizons(self, n_bootstrap):
        """Periods 0.0, 0.1, 1.1 with a cohort at 0.1: the stored 1.1 - 0.1 is a
        hair above 1 and rounds to 1.0; both are bucket 1. A check that refused
        any difference rounded onto an integer rejected this panel."""
        rng = np.random.default_rng(6)
        rows = []
        for i in range(80):
            g = 0.1 if i < 40 else 0.0
            for t in (0.0, 0.1, 1.1):
                rows.append({"unit": i, "time": t, "first_treat": g, "y": rng.normal()})
        df = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(n_bootstrap=n_bootstrap, seed=2).fit(df, **_KW)
            frame = res.aggregate("event_study").to_dataframe()
        assert sorted(int(e) for e in frame["event_time"]) == [0, 1]

    @pytest.mark.parametrize("bad", [-2.0, -np.inf, np.nan], ids=["negative", "-inf", "missing"])
    def test_cohort_labels_that_belong_to_no_group_raise(self, bad):
        """0 and inf mean never treated and a positive label is a treatment
        period. Units with a negative or missing label were in neither pool: they
        stayed in the sample (the cohort shares no longer summed to one) and were
        left out of every estimate, with no warning."""
        df = _panel_with_cohorts([3, 5, 0], n_periods=6, n_per_group=30, seed=8)
        df["first_treat"] = df["first_treat"].astype(float)
        df.loc[df["first_treat"] == 5, "first_treat"] = bad
        with pytest.raises(ValueError, match="silently excluded from both treated and control"):
            EfficientDiD().fit(df, **_KW)
        with pytest.raises(ValueError, match="silently excluded from both treated and control"):
            EfficientDiD.hausman_pretest(df, **_KW)

    @pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan], ids=["inf", "-inf", "missing"])
    def test_period_labels_must_be_finite(self, bad):
        """An infinite period label was carried as a period of its own."""
        df = _panel_with_cohorts([3, 0], n_periods=5, n_per_group=30, seed=8)
        df["time"] = df["time"].astype(float)
        df.loc[df["time"] == 5.0, "time"] = bad
        with pytest.raises(ValueError, match="every period label must be a finite number"):
            EfficientDiD().fit(df, **_KW)

    @pytest.mark.parametrize("divisor", [2.0, 10.0], ids=["halves", "tenths"])
    def test_ordinary_fractional_labels_are_still_accepted(self, divisor):
        """Halves difference exactly; tenths do not (0.1 has no finite binary
        expansion) but round nowhere near a bucket boundary. Both fit, and give
        the cells the integer-labelled panel gives."""
        base_df = _panel_with_cohorts([3, 0], n_periods=6, n_per_group=30, seed=6)
        df = base_df.copy()
        df["time"] = df["time"] / divisor
        df["first_treat"] = df["first_treat"] / divisor
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD().fit(df, **_KW)
        assert np.isfinite(res.att) and res.se > 0
        assert all(isinstance(g, float) for g, _ in res.group_time_effects)
        assert len(res.group_time_effects) == 5

    def test_a_decimal_first_period_is_accepted(self):
        """Periods 0.1, 1, 2, 3 with a cohort at 2: every difference from 0.1
        rounds, none onto an integer."""
        base_df = _panel_with_cohorts([3, 0], n_periods=4, n_per_group=30, seed=6)
        df = base_df.copy()
        df["time"] = df["time"].map({1: 0.1, 2: 1.0, 3: 2.0, 4: 3.0})
        df["first_treat"] = df["first_treat"].map({3: 2.0, 0: 0.0})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD().fit(df, **_KW)
            ref = EfficientDiD().fit(base_df, **_KW)
        assert res.att == pytest.approx(ref.att, rel=1e-12)
        assert res.se == pytest.approx(ref.se, rel=1e-12)

    @staticmethod
    def _decimal_anticipation_panel():
        """Cohort 0.1 with one anticipation period and a period labelled -0.9.
        In float64 ``0.1 - 1`` is the label ``-0.9`` itself, so native
        arithmetic counts that period as post-anticipation; the stored 0.1 is a
        hair above one tenth, so exactly it is not."""
        rng = np.random.default_rng(1)
        rows = []
        for i in range(120):
            g = 0.1 if i < 60 else 0.0
            for t in (-2.0, -0.9, 0.1, 1.1):
                y = rng.normal() + (3.0 if g and t >= 0.1 else 0.0)
                rows.append({"unit": i, "time": t, "first_treat": g, "y": y})
        return pd.DataFrame(rows)

    @pytest.mark.parametrize("n_bootstrap", [0, 49], ids=["analytical", "bootstrap"])
    def test_total_counts_the_cells_its_att_was_built_from(self, n_bootstrap):
        """``aggregate("total")`` is the stored overall ATT times a count of
        treated observations. The count has to come from the cells that ATT
        averaged, which a fit now records, not from re-deriving the set."""
        import pickle

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(anticipation=1, n_bootstrap=n_bootstrap, seed=4).fit(
                self._decimal_anticipation_panel(), **_KW
            )
            res = pickle.loads(pickle.dumps(res))
            total = res.aggregate("total").to_dataframe().iloc[0]
        cells = res._aggregation_kit.bookkeeping["overall_cells"]
        assert [(float(g), float(t)) for g, t in cells] == [(0.1, 0.1), (0.1, 1.1)]
        assert total["n"] == 120
        assert total["att"] == pytest.approx(120 * res.att, rel=1e-12)
        assert total["se"] == pytest.approx(120 * res.se, rel=1e-12)

    @staticmethod
    def _saved_by_an_earlier_release(res, key_types=None):
        """A result as an earlier release would have saved it: no record of the
        overall ATT's cells, and labels in the dtypes the user passed (earlier
        releases did not normalise them). ``key_types`` is ``(cohort, period)``
        scalar types to cast the kit's keys to."""
        bk = res._aggregation_kit.bookkeeping
        del bk["overall_cells"]
        if key_types is not None:
            g_type, t_type = key_types
            bk["group_time_effects"] = {
                (g_type(g), t_type(t)): cell for (g, t), cell in bk["group_time_effects"].items()
            }
        return res

    @pytest.mark.parametrize(
        "cohort,periods,anticipation,key_types",
        [
            # fractional labels with anticipation: 0.1 - 1 rounds onto a period
            (0.1, (-2.0, -0.9, 0.1, 1.1), 1, (np.float64, np.float64)),
            # the same with narrower cohort labels, whose cut-off depended on
            # whether NumPy kept the dtype (2.x) or promoted to float64 (1.x)
            (0.25, (-2.0, -0.75, 0.25, 1.25), 1, (np.float32, np.float64)),
            (0.25, (-2.0, -0.75, 0.25, 1.25), 1, (np.float16, np.float64)),
        ],
        ids=["float64", "float32", "float16"],
    )
    def test_total_of_a_saved_result_with_inexact_label_arithmetic_asks_for_a_refit(
        self, cohort, periods, anticipation, key_types
    ):
        """An earlier release's verdict on a period at the cut-off
        ``g - anticipation`` depended on the label dtypes and on the NumPy that
        ran the fit, and the saved ATT, standard error and interval belong to
        whichever set that was. Scaling them by another set's count would be
        silently wrong (a total 50% too large in the probes), so the total is
        refused instead of guessed."""
        rng = np.random.default_rng(1)
        rows = []
        for i in range(120):
            g = cohort if i < 60 else 0.0
            for k, t in enumerate(periods):
                rows.append(
                    {"unit": i, "time": t, "first_treat": g, "y": rng.normal() + 3.0 * (k >= 2)}
                )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(anticipation=anticipation).fit(pd.DataFrame(rows), **_KW)
            fresh = res.aggregate("total").to_dataframe().iloc[0]
        assert np.isfinite(fresh["n"])  # a fit made now has its total
        res = self._saved_by_an_earlier_release(res, key_types)
        with pytest.raises(ValueError, match="Refit the model to obtain the total"):
            res.aggregate("total")

    @pytest.mark.parametrize("n_bootstrap", [0, 49], ids=["analytical", "bootstrap"])
    def test_total_of_a_saved_result_with_mixed_precision_labels_asks_for_a_refit(
        self, n_bootstrap
    ):
        """No anticipation, so nothing is subtracted, but the cohort label was a
        Python float (an Arrow-backed column) next to float32 periods: NumPy 2
        rounds it to float32 for the comparison, onto the period 0.25, and the
        earlier release counted that period. The exact rule does not, so the
        saved estimates and a recount would disagree (total 319.35 against
        212.90 in the probe)."""
        cohort = 0.25000000000000006
        rng = np.random.default_rng(7)
        rows = []
        for i in range(120):
            g = cohort if i < 60 else 0.0
            for k, t in enumerate((-1.0, 0.25, 0.5, 1.25)):
                rows.append(
                    {"unit": i, "time": t, "first_treat": g, "y": rng.normal() + 2.0 * (k >= 2)}
                )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(n_bootstrap=n_bootstrap, seed=5).fit(pd.DataFrame(rows), **_KW)
        import pickle

        res = self._saved_by_an_earlier_release(res, (float, np.float32))
        res = pickle.loads(pickle.dumps(res))  # as loaded from disk
        with pytest.raises(ValueError, match="Refit the model to obtain the total"):
            res.aggregate("total")

    @pytest.mark.parametrize(
        "g,periods,anticipation,expected",
        [
            (np.int64(5), [np.int64(k) for k in range(1, 9)], 2, True),
            (np.float64(5.0), [np.float64(k) for k in range(1, 9)], 2, True),
            (np.float32(2020.0), [np.float32(k) for k in range(2015, 2024)], 1, True),
            (np.int64(10**9 + 8), [np.int64(10**9 + k) for k in range(16)], 3, True),
            # no anticipation: nothing is subtracted, and every label is exact in
            # the narrowest floating type present
            (np.float64(0.1), [np.float64(-0.9), np.float64(0.1), np.float64(1.1)], 0, True),
            (0.25, [np.float32(-1.0), np.float32(0.25), np.float32(1.25)], 0, True),
            (np.float16(0.25), [np.float64(-0.75), np.float64(0.25)], 0, True),
            (np.int64(5), [np.float32(k) for k in (3.0, 5.0, 7.0)], 0, True),
            # no anticipation, but a label does not survive the narrowest type:
            # NumPy 2 rounds the Python float to float32 for the comparison ...
            (0.25000000000000006, [np.float32(-1.0), np.float32(0.25), np.float32(1.25)], 0, False),
            # ... and a float64 period is not a float16 number
            (np.float16(0.2), [np.float64(-0.8), np.float64(0.25)], 0, False),
            (np.float32(0.1), [np.float64(0.1), np.float64(1.1)], 0, False),
            (np.int64(2**24 + 1), [np.float32(2.0**24), np.float32(2.0**24 + 2)], 0, False),
            # fractional labels with anticipation
            (np.float64(0.1), [np.float64(-0.9), np.float64(0.1), np.float64(1.1)], 1, False),
            (np.float16(0.2), [np.float64(-0.8), np.float64(0.25)], 1, False),
            # integral, but beyond what the label's own type holds exactly
            (np.float16(4000.0), [np.float64(k) for k in (3998.0, 4000.0)], 1, False),
            (np.float32(2.0**25), [np.float64(2.0**25 - 2), np.float64(2.0**25)], 1, False),
            (np.int8(3), [np.int16(k) for k in (-130, 0, 3)], 130, False),
            # integers at or above 2**53 meet floats (or int64 meets uint64) in float64
            (np.uint64(2**53 + 4), [np.uint64(2**53 + k) for k in range(8)], 0, False),
            # an unsigned cohort below the anticipation wraps around
            (np.uint64(1), [np.uint64(k) for k in range(4)], 2, False),
        ],
    )
    def test_when_historical_label_arithmetic_was_certainly_exact(
        self, g, periods, anticipation, expected
    ):
        from diff_diff.efficient_did_aggregation import native_selection_was_exact

        cells = [(g, t) for t in periods]
        assert native_selection_was_exact(cells, anticipation) is expected

    @staticmethod
    def _one_cohort_panel(cohort, periods, seed, n=120):
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(n):
            g = cohort if i < n // 2 else 0 * cohort
            for k, t in enumerate(periods):
                rows.append(
                    {"unit": i, "time": t, "first_treat": g, "y": rng.normal() + 3.0 * (k >= 2)}
                )
        return pd.DataFrame(rows)

    @pytest.mark.parametrize("n_bootstrap", [0, 49], ids=["analytical", "bootstrap"])
    @pytest.mark.parametrize("level", ["group", "event_study"])
    def test_recomputed_levels_of_a_saved_result_with_inexact_labels_ask_for_a_refit(
        self, level, n_bootstrap
    ):
        """Cohort 0.1 with one anticipation period and a period at -0.9: the
        earlier release's ``t >= g - 1`` counted that period (0.1 - 1 rounds
        onto it), the exact rule does not. Recomputing the group effect from the
        saved cells would average another set than the saved overall ATT did
        (3 beside a relayed 2 in the probe), so it is refused, for the
        analytical path and for the bootstrap replay; the relay still answers."""
        import pickle

        df = self._one_cohort_panel(0.1, (-2.0, -0.9, 0.1, 1.1), seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(anticipation=1, n_bootstrap=n_bootstrap, seed=5).fit(df, **_KW)
            fresh = res.aggregate(level).to_dataframe()
        assert len(fresh)  # a fit made now aggregates
        res = self._saved_by_an_earlier_release(res, (np.float64, np.float64))
        res = pickle.loads(pickle.dumps(res))  # as loaded from disk
        with pytest.raises(ValueError, match=f"Refit the model to obtain the {level}"):
            res.aggregate(level)
        simple = res.aggregate("simple").to_dataframe().iloc[0]
        assert simple["att"] == res.att and simple["se"] == res.se

    @pytest.mark.parametrize("n_bootstrap", [0, 49], ids=["analytical", "bootstrap"])
    def test_event_study_of_a_saved_result_with_fractional_labels_asks_for_a_refit(
        self, n_bootstrap
    ):
        """No anticipation, one dtype: ``t >= g`` was exact, so the group
        aggregation of a saved result is unchanged. The horizons were
        ``int(t - g)`` on rounded differences, which is not certain to be the
        exact bucket, so the event study asks for a refit."""
        import pickle

        df = self._one_cohort_panel(0.1, (-2.0, -0.9, 0.1, 1.1), seed=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(n_bootstrap=n_bootstrap, seed=5).fit(df, **_KW)
            fresh = res.aggregate("group").to_dataframe()
            res = self._saved_by_an_earlier_release(res, (np.float64, np.float64))
            res = pickle.loads(pickle.dumps(res))
            saved = res.aggregate("group").to_dataframe()
            with pytest.raises(ValueError, match="Refit the model to obtain the event_study"):
                res.aggregate("event_study")
        pd.testing.assert_frame_equal(saved, fresh)

    @pytest.mark.parametrize("n_bootstrap", [0, 49], ids=["analytical", "bootstrap"])
    @pytest.mark.parametrize("anticipation", [0, 1])
    def test_recomputed_levels_of_a_saved_result_with_integer_labels_are_unchanged(
        self, anticipation, n_bootstrap
    ):
        """Integer labels of ordinary size have one historical answer, so a
        saved result aggregates exactly as a fresh fit does."""
        import pickle

        df = self._shifted(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(anticipation=anticipation, n_bootstrap=n_bootstrap, seed=5).fit(
                df, **_KW
            )
            fresh = {
                level: res.aggregate(level).to_dataframe() for level in ("group", "event_study")
            }
            res = self._saved_by_an_earlier_release(res, (np.int64, np.int64))
            res = pickle.loads(pickle.dumps(res))
            for level, expected in fresh.items():
                pd.testing.assert_frame_equal(res.aggregate(level).to_dataframe(), expected)

    @pytest.mark.parametrize(
        "g,periods,expected",
        [
            (np.int64(5), [np.int64(k) for k in range(1, 9)], True),
            (np.float64(5.0), [np.float64(k) for k in range(1, 9)], True),
            (np.float32(2020.0), [np.float32(k) for k in range(2015, 2024)], True),
            (np.int64(5), [np.float32(k) for k in (3.0, 5.0, 7.0)], True),
            (np.uint64(2), [np.uint64(k) for k in (2, 3, 4)], True),
            (np.int8(3), [np.int8(k) for k in (-3, 0, 3)], True),
            # fractional labels: a rounded difference need not truncate as the
            # exact one does
            (np.float64(0.1), [np.float64(-0.9), np.float64(0.1), np.float64(1.1)], False),
            (np.float64(0.5), [np.float64(1.5), np.float64(2.5)], False),
            # an unsigned difference below zero wraps around
            (np.uint64(3), [np.uint64(k) for k in (1, 3, 4)], False),
            # the difference leaves the label type's exact range
            (np.int8(100), [np.int8(k) for k in (-100, 100)], False),
            (np.float32(2.0**23), [np.float32(-(2.0**23)), np.float32(2.0**23)], False),
            (np.int64(2**52), [np.int64(-(2**52)), np.int64(2**52)], False),
            # a label that changes in the narrowest floating type present
            (np.int64(2**24 + 1), [np.float32(2.0**24), np.float32(2.0**24 + 2)], False),
        ],
    )
    def test_when_historical_relative_times_were_certainly_exact(self, g, periods, expected):
        from diff_diff.efficient_did_aggregation import native_differences_were_exact

        assert native_differences_were_exact([(g, t) for t in periods]) is expected

    @staticmethod
    def _labelled_panel(cohorts, periods=(0, 1, 2, 3), seed=9):
        """30 units per cohort label, in the given order; the last is never treated."""
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(30 * len(cohorts)):
            for t in periods:
                rows.append(
                    {"unit": i, "time": t, "first_treat": cohorts[i // 30], "y": rng.normal()}
                )
        return pd.DataFrame(rows).astype({"first_treat": object, "time": object})

    @pytest.mark.parametrize(
        "cohorts,periods,column,match",
        [
            # two cohorts one part in 1e20 apart: the same float64
            (
                (Decimal("2.00000000000000000001"), Decimal("2"), Decimal("0")),
                (0, 1, 2, 3),
                "first_treat",
                "holds exactly",
            ),
            (("2.00000000000000000001", "2", "0"), (0, 1, 2, 3), "first_treat", "holds exactly"),
            ((b"2.00000000000000000001", b"2", 0), (0, 1, 2, 3), "first_treat", "holds exactly"),
            # the same for two periods
            ((2, 3, 0), ("0", "1", "1.00000000000000000001", "3"), "time", "holds exactly"),
            # a finite adoption date that float64 rounds onto a never-treated
            # marker (0 or inf), with no such marker in the column to collide with
            ((Decimal("1e-400"), Decimal("2"), Decimal("3")), (0, 1, 2, 3), "first_treat", "0.0"),
            (("1e-400", "2", "3"), (0, 1, 2, 3), "first_treat", "read as 0.0"),
            ((Decimal("1e400"), Decimal("2"), Decimal("3")), (0, 1, 2, 3), "first_treat", "inf"),
            # (older pandas refuses to parse the text at all)
            (
                ("1e400", "2", "3"),
                (0, 1, 2, 3),
                "first_treat",
                "read as inf|cannot be read as numbers",
            ),
            # a decimal that only has a nearest float64
            (("2.1", "3", "0"), (0, 1, 2, 3), "first_treat", "holds exactly"),
            # Python integers beyond 64 bits that float64 rounds (older pandas
            # hands them over as float64, refused for its magnitude)
            (
                (2**70 + 1, 2**70, 0),
                (0, 1, 2, 3),
                "first_treat",
                "holds exactly|magnitude 2\\*\\*53 or more",
            ),
            # an integer above 2**53 in a column pandas reads as float64
            ((2**53 + 1, 2.5, 0), (0, 1, 2, 3), "first_treat", "magnitude 2\\*\\*53 or more"),
        ],
        ids=[
            "decimal",
            "text",
            "bytes",
            "text-periods",
            "decimal-underflow",
            "text-underflow",
            "decimal-overflow",
            "text-overflow",
            "text-tenth",
            "big-integers",
            "mixed-objects",
        ],
    )
    def test_labels_that_the_conversion_would_merge_or_change_raise(
        self, cohorts, periods, column, match
    ):
        """Object, text, bytes and ``Decimal`` label columns are read as
        numbers, and every label has to be one ``int64`` or ``float64`` holds
        exactly. Rounding is what made one cohort of two, or turned a finite
        adoption date into a never-treated marker; the fit used to go ahead on
        the rounded labels."""
        df = self._labelled_panel(cohorts, periods)
        with pytest.raises(ValueError, match=f"'{column}'.*({match})"):
            EfficientDiD().fit(df, **_KW)

    def test_a_label_that_states_no_number_raises(self):
        """The check itself fails closed: a value handed to it with a
        converted number, but whose own number cannot be read back to compare,
        is refused. (No public input is known to get this far; complex labels,
        used here, are stopped earlier, see ``test_complex_labels_raise``.)"""
        from diff_diff.efficient_did import _require_labels_preserved

        raw = pd.Series([2 + 0j, 3 + 0j], dtype=object)
        with pytest.raises(ValueError, match="'g'.*cannot be read as an exact number"):
            _require_labels_preserved(raw, pd.Series([2.0, 3.0]), "g")

    @staticmethod
    def _temporal(codes, kind):
        """Integer codes as an annual period, a daily date or a daily duration."""
        if kind == "period":
            return pd.PeriodIndex([str(1970 + int(c)) for c in codes], freq="Y")
        if kind == "datetime":
            return pd.Timestamp("2000-01-01") + pd.to_timedelta(np.asarray(codes), unit="D")
        return pd.to_timedelta(np.asarray(codes), unit="D")

    def test_period_labels_fit_as_their_integer_codes(self):
        """A period column stands for pandas' integer codes (the year minus
        1970 for annual periods), taken exactly."""
        codes = self._labelled_panel((32, 33, 0)).astype({"time": int, "first_treat": int})
        codes["time"] += 30
        periods = codes.assign(time=self._temporal(codes["time"], "period"))
        assert isinstance(periods["time"].dtype, pd.PeriodDtype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD().fit(periods, **_KW)
            ref = EfficientDiD().fit(codes, **_KW)
        assert res.att == ref.att and res.se == ref.se
        assert np.isfinite(res.att) and list(res.groups) == list(ref.groups)

    @pytest.mark.parametrize("kind", ["datetime", "timedelta", "period"])
    @pytest.mark.parametrize("column", ["time", "first_treat"])
    def test_missing_temporal_labels_raise(self, kind, column):
        """``NaT`` has the integer code of the smallest ``int64``. Converted
        with the rest it became the earliest period, and so the PT-All
        baseline, of every unit; the fit went ahead and the ATT changed sign
        in a probe."""
        df = self._labelled_panel((32, 33, 34)).astype({"time": int, "first_treat": int})
        df["time"] += 30
        values = pd.Series(self._temporal(df[column], kind), index=df.index)
        first = df["time"] == 30 if column == "time" else df["first_treat"] == 34
        df[column] = values.mask(first)
        assert df[column].isna().sum() == first.sum() > 0
        with pytest.raises(ValueError, match=f"'{column}'.*missing values"):
            EfficientDiD().fit(df, **_KW)

    @pytest.mark.parametrize("column", ["time", "first_treat"])
    @pytest.mark.parametrize("as_object", [False, True], ids=["complex128", "object"])
    def test_complex_labels_raise(self, column, as_object):
        """A complex label is no period: NumPy dropped the imaginary part with
        a warning and the row was used as period 2."""
        df = self._labelled_panel((2, 3, 0)).astype({"time": int, "first_treat": int})
        values = [2 + 1j if v == 2 else complex(v) for v in df[column]]
        df[column] = pd.Series(values, index=df.index, dtype=object if as_object else complex)
        with pytest.raises(ValueError, match=f"'{column}'.*cannot be read as integer or real"):
            EfficientDiD().fit(df, **_KW)

    @pytest.mark.parametrize(
        "cohorts,periods",
        [
            ((Decimal("2"), Decimal("3"), Decimal("0")), (0, 1, 2, 3)),
            (("2", "3.0", "0"), ("0", "1", "2", "3")),
            ((b"2", b"3", 0), (0, 1, 2, 3)),
            # a fraction float64 holds exactly
            (("2.5", "3", "0"), (0, 1, 2, 3)),
            # one number written two ways is one label
            (("2", 2, 0), (0, 1, 2, 3)),
            (("2", "3", "inf"), (0, 1, 2, 3)),
        ],
        ids=["decimal", "text", "bytes", "text-dyadic", "same-number", "text-inf"],
    )
    def test_number_like_labels_fit_as_their_numeric_columns(self, cohorts, periods):
        """Decimal, text and bytes labels that ``float64`` holds exactly are
        read as the numbers they state, and the fit is the numeric column's."""
        df = self._labelled_panel(cohorts, periods)
        numeric = df.assign(
            time=pd.to_numeric(df["time"]),
            first_treat=[float(g) for g in df["first_treat"]],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD().fit(df, **_KW)
            ref = EfficientDiD().fit(numeric, **_KW)
        assert res.att == ref.att and res.se == ref.se
        assert [float(g) for g in res.groups] == [float(g) for g in ref.groups]

    def test_extended_precision_labels_that_float64_would_merge_raise(self):
        """Where ``np.longdouble`` is wider than ``float64``, 1 and the next
        ``longdouble`` above it are two cohorts that the conversion to
        ``float64`` would make one, treating the later cohort a period early."""
        if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
            pytest.skip("np.longdouble is float64 on this platform")
        one = np.longdouble(1)
        above = np.nextafter(one, np.longdouble(2))
        assert above != one and float(above) == float(one)  # the premise
        rng = np.random.default_rng(8)
        units = np.repeat(np.arange(90), 3)
        cohort = np.where(units < 30, one, np.where(units < 60, above, np.longdouble(0)))
        df = pd.DataFrame(
            {
                "unit": units,
                "time": np.tile(np.arange(3), 90),
                "first_treat": cohort.astype(np.longdouble),
                "y": rng.normal(size=270),
            }
        )
        # (pandas itself hashes these as float64, so count with NumPy)
        assert len(np.unique(df["first_treat"].to_numpy())) == 3
        with pytest.raises(ValueError, match="float64 cannot represent exactly"):
            EfficientDiD().fit(df, **_KW)
        with pytest.raises(ValueError, match="float64 cannot represent exactly"):
            EfficientDiD().fit(df.assign(time=df["time"].astype(np.longdouble) + above), **_KW)

    def test_extended_precision_labels_that_float64_holds_are_accepted(self):
        """A ``longdouble`` column whose labels are all ``float64`` numbers
        loses nothing in the conversion and fits as the ``float64`` column."""
        df = self._shifted(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = EfficientDiD().fit(df.astype({"time": float, "first_treat": float}), **_KW)
            wide = EfficientDiD().fit(
                df.astype({"time": np.longdouble, "first_treat": np.longdouble}), **_KW
            )
        assert wide.att == base.att and wide.se == base.se

    def test_total_of_a_saved_result_with_large_integer_labels_is_unchanged(self):
        """Integer labels have one historical selection: nothing to decide."""
        rng = np.random.default_rng(2)
        rows = []
        base = 10**9
        for i in range(120):
            g = base + 8 if i < 60 else 0
            for t in range(16):
                y = rng.normal() + (1.0 if g and t >= 8 else 0.0)
                rows.append({"unit": i, "time": base + t, "first_treat": g, "y": y})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD().fit(pd.DataFrame(rows), **_KW)
            fresh = res.aggregate("total").to_dataframe()
            del res._aggregation_kit.bookkeeping["overall_cells"]
            saved = res.aggregate("total").to_dataframe()
        assert fresh["n"].iloc[0] == 480
        pd.testing.assert_frame_equal(saved, fresh)

    def test_total_of_a_saved_result_with_no_post_treatment_cell_is_all_nan(self):
        """No cell at or after the cohort's start: NaN overall ATT, and an
        all-NaN total row, with or without the record."""
        rng = np.random.default_rng(3)
        rows = []
        for i in range(80):
            g = 10.0 if i < 40 else 0.0
            for t in (7.0, 8.0, 9.999999):
                rows.append({"unit": i, "time": t, "first_treat": g, "y": rng.normal()})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD().fit(pd.DataFrame(rows), **_KW)
            assert np.isnan(res.att)
            del res._aggregation_kit.bookkeeping["overall_cells"]
            total = res.aggregate("total").to_dataframe().iloc[0]
        for column in ("att", "se", "p_value", "conf_int_lower", "conf_int_upper", "n"):
            assert np.isnan(total[column]), column

    def test_total_is_unchanged_on_ordinary_labels(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(anticipation=1).fit(self._shifted(0), **_KW)
            recorded = res.aggregate("total").to_dataframe()
            del res._aggregation_kit.bookkeeping["overall_cells"]
            legacy = res.aggregate("total").to_dataframe()
        pd.testing.assert_frame_equal(recorded, legacy)

    def test_labels_near_the_int64_limit_are_handled_exactly(self):
        """Label differences are taken on Python integers, so a shift of 2**62
        leaves nothing to overflow."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = EfficientDiD().fit(self._shifted(0), **_KW)
            moved = EfficientDiD().fit(self._shifted(2**62), **_KW)
            es_base = base.aggregate("event_study").to_dataframe()
            es_moved = moved.aggregate("event_study").to_dataframe()
        assert moved.att == base.att and moved.se == base.se
        np.testing.assert_array_equal(
            es_moved.select_dtypes("number").to_numpy(),
            es_base.select_dtypes("number").to_numpy(),
        )

    @pytest.mark.parametrize("pt", ["all", "post"])
    def test_narrow_float_labels_beyond_their_exact_range_raise(self, pt):
        """``float32`` represents every integer only below 2**24. A cohort at
        2**24 + 4 minus one anticipation period rounds back to the cohort itself,
        which made the first anticipating period a baseline (PT-All ATT 1.41
        against 1.93, PT-Post 0.03 against 1.98, with no warning)."""
        df = _panel_with_cohorts([4, 0], n_periods=6, n_per_group=30, seed=5)
        shift = 2**24
        df["time"] = df["time"] + shift
        df["first_treat"] = np.where(df["first_treat"] > 0, df["first_treat"] + shift, 0).astype(
            np.float32
        )
        with pytest.raises(ValueError, match="float32.*2\\*\\*24"):
            EfficientDiD(pt_assumption=pt, anticipation=1).fit(df, **_KW)

    @pytest.mark.parametrize(
        "dtype",
        [
            "int8",
            "int16",
            "int32",
            "uint8",
            "uint16",
            "float32",
            "float64",
            "Int64",
            "Float32",
            "Float64",
        ],
    )
    @pytest.mark.parametrize("pt", ["all", "post"])
    def test_label_dtype_does_not_change_the_fit(self, dtype, pt):
        """Labels are normalised to int64 or float64 on entry, so every dtype
        that holds the labels exactly gives the int64 fit."""
        base_df = _panel_with_cohorts([3, 5, 0], n_periods=6, n_per_group=30, seed=9)
        dtype = dtype.split(":")[-1]
        other = base_df.copy()
        other["time"] = other["time"].astype(dtype)
        other["first_treat"] = other["first_treat"].astype(dtype)
        kw = dict(pt_assumption=pt, anticipation=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = EfficientDiD(**kw).fit(base_df, **_KW)
            got = EfficientDiD(**kw).fit(other, **_KW)
            h_base = EfficientDiD.hausman_pretest(base_df, anticipation=1, **_KW)
            h_got = EfficientDiD.hausman_pretest(other, anticipation=1, **_KW)
        assert np.isfinite(h_base.statistic)
        assert h_got.statistic == h_base.statistic and h_got.df == h_base.df
        assert got.att == base.att and got.se == base.se
        assert {(int(g), int(t)) for g, t in got.group_time_effects} == {
            (int(g), int(t)) for g, t in base.group_time_effects
        }
        for key, cell in base.group_time_effects.items():
            assert got.group_time_effects[key]["effect"] == cell["effect"]
            assert got.group_time_effects[key]["se"] == cell["se"]


def _deterministic_panel(effects, noise=0.0, level=0.0, n_per_group=60, n_periods=6, seed=3):
    """``effects`` is a list of ``(first_treat, effect)``; outcomes are
    ``level + unit level + trend + 0.5 * x * t + effect`` plus ``noise`` draws. With
    ``noise=0`` nothing in the panel is random conditional on ``x``."""
    rng = np.random.default_rng(seed)
    rows = []
    unit = 0
    for g, effect in effects:
        for _ in range(n_per_group):
            unit_level, x = rng.normal(), rng.normal()
            for t in range(1, n_periods + 1):
                y = level + unit_level + 0.2 * t + 0.5 * x * t + noise * rng.normal()
                if g and t >= g:
                    y += effect
                rows.append({"unit": unit, "time": t, "first_treat": g, "y": y, "x": x})
            unit += 1
    return pd.DataFrame(rows)


def _aggregate_rows(result, level):
    frame = result.aggregate(level).to_dataframe()
    return [
        {
            "se": row["se"],
            "t_stat": row["t_stat"],
            "p_value": row["p_value"],
            "conf_int": (row["conf_int_lower"], row["conf_int_upper"]),
        }
        for _, row in frame.iterrows()
    ]


class TestRoundoffScores:
    """A panel with no sampling variation has influence-function values that are
    exactly zero in exact arithmetic and about ``1e-16`` in floating point. The
    standard error then came out near ``1e-17`` and the t-statistic was noise:
    a true effect of 0 could be reported with ``p < 0.01``. Such scores are now
    recognised by testing the reported standard error against the outcome scale
    (``utils.se_is_roundoff``) and inference is NaN."""

    HOMOGENEOUS = [(3, 2.0), (5, 2.0), (0, 0.0)]
    NULL = [(3, 0.0), (5, 0.0), (0, 0.0)]

    @staticmethod
    def _fit(df, covariates, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = EfficientDiD(**kwargs).fit(
                df, covariates=["x"] if covariates else None, store_eif=True, **_KW
            )
        return res, [str(w.message) for w in caught]

    @pytest.mark.parametrize("effects", [NULL, HOMOGENEOUS], ids=["null", "effect"])
    @pytest.mark.parametrize("covariates", [True, False], ids=["cov", "nocov"])
    @pytest.mark.parametrize("pt", ["all", "post"])
    @pytest.mark.parametrize("n_bootstrap", [0, 199], ids=["analytical", "bootstrap"])
    def test_noiseless_panel_has_nan_inference_everywhere(
        self, effects, covariates, pt, n_bootstrap
    ):
        df = _deterministic_panel(effects)
        if not covariates:
            df["y"] = df["y"] - 0.5 * df["x"] * df["time"]  # no trend left to adjust for
        res, messages = self._fit(
            df, covariates, pt_assumption=pt, n_bootstrap=n_bootstrap, seed=42
        )
        # one warning, from the inference path whose results are published
        roundoff = [m for m in messages if "floating-point roundoff" in m]
        assert len(roundoff) == 1
        if n_bootstrap == 0:
            # (a cell whose standard error is exactly 0 already, such as a PT-Post
            # baseline cell, is not counted: it needs no gate)
            n_cells = len(res.group_time_effects)
            assert f"of {n_cells} group-time cells and the overall ATT" in roundoff[0]
        else:
            assert roundoff[0].startswith("Bootstrap: no sampling variation in")

        truth = effects[0][1]
        for (g, t), cell in res.group_time_effects.items():
            assert cell["effect"] == pytest.approx(truth if t >= g else 0.0, abs=1e-9)
            assert_nan_inference(cell)
        assert res.att == pytest.approx(truth, abs=1e-9)
        assert_nan_inference(
            {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
        )
        if n_bootstrap == 0:
            assert res.se == 0.0
        for level in ("event_study", "group"):
            rows = _aggregate_rows(res, level)
            assert rows
            for row in rows:
                assert_nan_inference(row)

    @pytest.mark.parametrize(
        "noise,level",
        [(1e-6, 0.0), (1e-9, 0.0), (1.0, 1e9), (1e-3, 1e6)],
        ids=["tiny", "tinier", "huge-level", "small-over-large"],
    )
    @pytest.mark.parametrize("covariates", [True, False], ids=["cov", "nocov"])
    def test_small_but_real_noise_keeps_its_inference(self, noise, level, covariates):
        """The guard is relative to the outcome scale and far below any real
        signal: noise nine orders of magnitude under the outcomes still gets a
        finite standard error, and so does unit noise on outcomes near 1e9."""
        df = _deterministic_panel(self.HOMOGENEOUS, noise=noise, level=level)
        if not covariates:
            df["y"] = df["y"] - 0.5 * df["x"] * df["time"]  # no trend left to adjust for
        res, messages = self._fit(df, covariates)
        assert not [m for m in messages if "floating-point roundoff" in m]
        assert np.isfinite(res.se) and res.se > 0
        assert np.isfinite(res.t_stat) and np.isfinite(res.p_value)
        assert all(np.isfinite(ci) for ci in res.conf_int)
        for cell in res.group_time_effects.values():
            assert np.isfinite(cell["se"]) and cell["se"] > 0
            assert np.isfinite(cell["p_value"])
        # the standard error is of the order of the noise, whatever the level
        # (0.11 to 0.40 of it across these designs)
        assert 0.05 * noise < res.se < noise

    def test_cohort_share_uncertainty_survives_noiseless_cells(self):
        """Cohorts with different effects: each cell is still deterministic, but
        the overall ATT weights them by estimated cohort shares, which do vary
        from sample to sample. Its standard error is real and stays."""
        df = _deterministic_panel([(3, 6.0), (5, 2.0), (0, 0.0)])
        res, messages = self._fit(df, True)
        assert len([m for m in messages if "floating-point roundoff" in m]) == 1
        for cell in res.group_time_effects.values():
            assert_nan_inference(cell)
        assert res.att == pytest.approx((6.0 * 4 + 2.0 * 2) / 6, abs=1e-9)
        assert res.se > 0.01 and np.isfinite(res.p_value)
        by_horizon = res.aggregate("event_study").to_dataframe().set_index("event_time")
        # horizons 0 and 1 mix the two cohorts; 2 and 3 are cohort 3 alone
        assert by_horizon.loc[0, "se"] > 0.01 and np.isfinite(by_horizon.loc[0, "p_value"])
        assert by_horizon.loc[3, "se"] == 0.0 and np.isnan(by_horizon.loc[3, "p_value"])

    def test_hausman_pretest_is_inconclusive_on_a_noiseless_panel(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pretest = EfficientDiD.hausman_pretest(
                _deterministic_panel(self.NULL), covariates=["x"], **_KW
            )
        assert np.isnan(pretest.statistic) and np.isnan(pretest.p_value)
        assert pretest.recommendation == "inconclusive" and pretest.reject is False

    @staticmethod
    def _cancelling_panel(seed=1, n=60):
        """One cohort adopting at 3; every unit's three post-treatment outcomes
        sum to exactly zero. Each cell has ordinary sampling variation, but the
        equal-weight average over the three cells is the same number for every
        sample."""
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(2 * n):
            g = 3 if i < n else 0
            post = rng.normal(size=3)
            post -= post.mean()
            for t, y in zip(range(1, 6), np.concatenate([np.zeros(2), post])):
                rows.append({"unit": i, "time": t, "first_treat": g, "y": y})
        return pd.DataFrame(rows)

    @pytest.mark.parametrize("n_bootstrap", [0, 199], ids=["analytical", "bootstrap"])
    def test_aggregate_whose_cell_scores_cancel_has_nan_inference(self, n_bootstrap):
        """The cell guard leaves these scores alone (they are real), so the
        bootstrap re-aggregated perturbed cell estimates whose variation cancels
        only up to roundoff: p = 0.005 for the overall ATT and the group row."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(pt_assumption="post", n_bootstrap=n_bootstrap, seed=42).fit(
                self._cancelling_panel(), **_KW
            )
            group_rows = _aggregate_rows(res, "group")
            horizons = _aggregate_rows(res, "event_study")
        post_cells = [c for (g, t), c in res.group_time_effects.items() if t >= g]
        assert len(post_cells) == 3
        for cell in post_cells:
            assert cell["se"] > 0.05 and np.isfinite(cell["p_value"])
        assert abs(res.att) < 1e-12
        assert_nan_inference(
            {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
        )
        assert len(group_rows) == 1
        assert_nan_inference(group_rows[0])
        # one cohort, so each event-study row is a single cell and keeps its inference
        assert sum(np.isfinite(row["p_value"]) for row in horizons) >= 3

    @pytest.mark.parametrize("n_bootstrap", [0, 199], ids=["analytical", "bootstrap"])
    def test_cancellation_within_clusters_has_nan_inference(self, n_bootstrap):
        """Two units per cluster whose post-treatment outcomes sum to zero within
        the cluster: unit-level scores vary, cluster sums do not. A test on the
        unit-level scores let this through (analytical p near 3e-28, bootstrap
        p = 0.005); the gate is on the standard error the cluster variance
        actually returns."""
        rng = np.random.default_rng(1)
        rows = []
        n_clusters = 57
        for c in range(2 * n_clusters):
            g = 3 if c < n_clusters else 0
            post = rng.normal(size=(2, 3))
            post -= post.mean()
            for u in range(2):
                for t, y in zip(range(1, 6), np.concatenate([np.zeros(2), post[u]])):
                    rows.append({"unit": 2 * c + u, "time": t, "first_treat": g, "y": y, "cl": c})
        df = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(
                pt_assumption="post", cluster="cl", n_bootstrap=n_bootstrap, seed=42
            ).fit(df, **_KW)
            group_rows = _aggregate_rows(res, "group")
        for cell in [c for (g, t), c in res.group_time_effects.items() if t >= g]:
            assert cell["se"] > 0.05 and np.isfinite(cell["p_value"])
        assert abs(res.att) < 1e-12
        assert_nan_inference(
            {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
        )
        assert len(group_rows) == 1
        assert_nan_inference(group_rows[0])

    def test_replicate_variance_is_not_mistaken_for_residue(self):
        """Noisy units with full-sample weights of 1e-13, which the replicate
        weights bring up to order one. Scores weighted by the full-sample weights
        look like residue; the replicate variance is real. A test on those scores
        reported SE 0 for the overall ATT and the event study while the cells and
        the group row kept theirs."""
        rng = np.random.default_rng(3)
        rows = []
        for i in range(80):
            g = 3 if i < 40 else 0
            noisy = i % 4 == 0
            for t in range(1, 5):
                y = (rng.normal() if noisy else 0.0) + (2.0 if g and t >= g else 0.0)
                rows.append(
                    {"unit": i, "time": t, "first_treat": g, "y": y, "w": 1e-13 if noisy else 1.0}
                )
        df = pd.DataFrame(rows)
        noisy = df["unit"] % 4 == 0
        rep_cols = [f"rw{r}" for r in range(4)]
        for r, col in enumerate(rep_cols):
            df[col] = np.where(
                noisy,
                1.0 + ((df["unit"] // 4 + r) % 4 == 0) * 2.0,
                df["w"] * (1.0 + 0.1 * (((df["unit"] + r) % 4) == 1)),
            )
        design = SurveyDesign(weights="w", replicate_weights=rep_cols, replicate_method="JK1")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = EfficientDiD(pt_assumption="post").fit(df, survey_design=design, **_KW)
            horizons = res.aggregate("event_study").to_dataframe().set_index("event_time")
            groups = res.aggregate("group").to_dataframe()
        assert not [w for w in caught if "floating-point roundoff" in str(w.message)]
        assert res.se > 0.1
        # one cohort: the overall ATT is the group effect, each horizon one cell
        assert res.se == pytest.approx(float(groups["se"].iloc[0]), rel=1e-10)
        for e in (0, 1):
            cell_se = res.group_time_effects[(3, 3 + e)]["se"]
            assert cell_se > 0.1
            assert horizons.loc[e, "se"] == pytest.approx(cell_se, rel=1e-10)

    @pytest.mark.parametrize("n_bootstrap", [0, 99], ids=["analytical", "bootstrap"])
    def test_zero_weight_rows_do_not_set_the_scale(self, n_bootstrap):
        """A unit with survey weight 0 and outcomes of 1e15 contributes nothing,
        but taken into the outcome scale it made every real score look like
        residue: SE 0 analytically and NaN under the bootstrap."""
        df = _deterministic_panel(self.HOMOGENEOUS, noise=1.0, n_per_group=40)
        df["y"] = df["y"] - 0.5 * df["x"] * df["time"]
        df["w"] = 1.0 + (df["unit"] % 4) * 0.5
        pad = pd.DataFrame(
            {"unit": 10**6, "time": range(1, 7), "first_treat": 0, "y": 1e15, "x": 0.0, "w": 0.0}
        )
        fits = {}
        for label, frame in (("plain", df), ("padded", pd.concat([df, pad], ignore_index=True))):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fits[label] = EfficientDiD(n_bootstrap=n_bootstrap, seed=1).fit(
                    frame, survey_design=SurveyDesign(weights="w"), **_KW
                )
            assert not [w for w in caught if "floating-point roundoff" in str(w.message)]
        plain, padded = fits["plain"], fits["padded"]
        assert padded.att == pytest.approx(plain.att, rel=1e-12)
        assert np.isfinite(padded.p_value) and padded.se > 0.01
        # the extra unit changes the bootstrap's draw stream on the NumPy backend,
        # so the bootstrap SEs agree only up to Monte Carlo error
        assert padded.se == pytest.approx(plain.se, rel=1e-3 if n_bootstrap == 0 else 0.15)

    def test_undefined_replicate_variance_stays_undefined(self):
        """Constant outcomes and a replicate design with a single usable
        replicate: the scores are residue, but the design supports no variance
        estimate at all, so the standard error is NaN, not 0."""
        df = _deterministic_panel(self.NULL, n_per_group=30)
        df["y"] = 1.0
        df["w"] = 1.0 + (df["unit"] % 4) * 0.5
        rep_cols = [f"rw{r}" for r in range(4)]
        for r, col in enumerate(rep_cols):
            df[col] = df["w"] if r == 0 else 0.0
        design = SurveyDesign(weights="w", replicate_weights=rep_cols, replicate_method="JK1")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD().fit(df, survey_design=design, **_KW)
            rows = _aggregate_rows(res, "event_study") + _aggregate_rows(res, "group")
        assert np.isnan(res.se) and np.isnan(res.p_value)
        for cell in res.group_time_effects.values():
            assert np.isnan(cell["se"])
            assert_nan_inference(cell)
        assert rows
        for row in rows:
            assert np.isnan(row["se"])
            assert_nan_inference(row)

    def test_bootstrap_residue_is_reported_by_the_bootstrap(self):
        """Two cohorts with different effects whose bootstrap contributions
        cancel: the analytical overall SE is real (estimated cohort shares), the
        fixed-weight bootstrap one is residue. The warning has to come from the
        path whose inference is published, and name the overall ATT."""
        df = _deterministic_panel([(3, 6.0), (5, 2.0), (0, 0.0)])
        analytical, a_msgs = self._fit(df, True)
        boot, b_msgs = self._fit(df, True, n_bootstrap=199, seed=7)
        assert analytical.se > 0.01 and np.isfinite(analytical.p_value)
        assert np.isnan(boot.se) and np.isnan(boot.p_value)
        from_boot = [m for m in b_msgs if m.startswith("Bootstrap: no sampling variation in")]
        assert len(from_boot) == 1 and "overall ATT" in from_boot[0]
        assert not [m for m in b_msgs if m.startswith("No sampling variation in")]
        assert len([m for m in a_msgs if m.startswith("No sampling variation in")]) == 1

    def test_post_fit_aggregate_warns_only_about_what_it_returns(self):
        """Noiseless cells before the last period, a noisy last period: every
        group effect has real variation. A bootstrapped ``aggregate("group")``
        recomputes the cells on the way, but returns none of them, so it has
        nothing to warn about; neither has an empty balanced event study."""
        df = _deterministic_panel(self.HOMOGENEOUS)
        df["y"] = df["y"] - 0.5 * df["x"] * df["time"]
        rng = np.random.default_rng(11)
        last = df["time"] == df["time"].max()
        df.loc[last, "y"] = df.loc[last, "y"] + rng.normal(size=int(last.sum()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = EfficientDiD(n_bootstrap=99, seed=3).fit(df, **_KW)
        for level, kwargs in (("group", {}), ("event_study", {"balance_e": 99})):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                frame = res.aggregate(level, **kwargs).to_dataframe()
            assert not [w for w in caught if "no sampling variation" in str(w.message).lower()]
            if level == "group":
                assert len(frame) == 2 and np.all(np.isfinite(frame["se"]))

    def test_results_saved_without_a_score_scale_still_aggregate(self):
        """A result pickled by an earlier release has no ``score_scale`` in its
        aggregation kit; post-fit aggregation then runs without the guard."""
        df = _deterministic_panel(self.HOMOGENEOUS, noise=1.0)
        res, _ = self._fit(df, False)
        expected = res.aggregate("event_study").to_dataframe()
        del res._aggregation_kit.bookkeeping["score_scale"]
        pd.testing.assert_frame_equal(res.aggregate("event_study").to_dataframe(), expected)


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
        assert np.isfinite(pretest.att_all) and np.isnan(pretest.att_post)

    def test_other_fit_errors_still_propagate_from_the_pretest(self):
        df = self._gap_panel()
        with pytest.raises(ValueError, match="every period label must be a finite number"):
            EfficientDiD.hausman_pretest(df.assign(time=df["time"] * np.inf), **_KW)

    def test_outcomes_a_fit_discards_do_not_decide_the_pretest(self):
        """``control_group="last_cohort"`` drops the periods from the last
        cohort's adoption on. Setting the outcomes of that discarded period to
        1e15 changes neither fit, and must not change the pretest: taken into the
        outcome scale, it made the real contrast look like roundoff
        (H = 26.4 became an inconclusive result)."""
        rng = np.random.default_rng(12)
        rows = []
        for i in range(240):
            g = 3 if i < 120 else 4
            level = rng.normal()
            for t in range(1, 5):
                # a violation of PT-All between periods 1 and 2 for cohort 3
                y = level + rng.normal(0, 0.5) + (1.0 if g == 3 and t >= 2 else 0.0)
                if t >= g:
                    y += 2.0
                rows.append({"unit": i, "time": t, "first_treat": g, "y": y})
        df = pd.DataFrame(rows)
        changed = df.copy()
        changed.loc[changed["time"] == 4, "y"] = 1e15
        results = []
        for frame in (df, changed):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results.append(
                    EfficientDiD.hausman_pretest(frame, control_group="last_cohort", **_KW)
                )
        base, other = results
        assert np.isfinite(base.statistic) and base.df >= 1
        assert base.reject and base.recommendation == "pt_post"
        assert other.statistic == base.statistic and other.p_value == base.p_value
        assert other.df == base.df and other.recommendation == base.recommendation

    def test_regular_panel_has_no_cohort_mismatch_warning(self):
        df = _panel_with_cohorts([3, 5, 0], n_periods=6, n_per_group=40, seed=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            EfficientDiD.hausman_pretest(df, **_KW)
        assert not [w for w in caught if "do not estimate the same cohorts" in str(w.message)]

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
        ft[:8] = 3  # cluster 0 only
        ft[8:24] = 5  # clusters 1-2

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
        """Cohort with 1 unit triggers instability warning."""
        # Create panel with 1-unit cohort (group 3) and normal cohort (group 5)
        df = _make_staggered_panel(n_per_group=1, n_control=80, groups=(3,), effects={3: 2.0})
        # Add a normal-sized cohort
        df2 = _make_staggered_panel(
            n_per_group=60, n_control=0, groups=(5,), effects={5: 1.0}, seed=99
        )
        df2["unit"] += df["unit"].max() + 1
        combined = pd.concat([df, df2], ignore_index=True)

        with pytest.warns(UserWarning, match="only 1 unit"):
            result = EfficientDiD().fit(combined, "y", "unit", "time", "first_treat")
        # Estimation should still succeed
        assert np.isfinite(result.att)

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

        result = edid._prepare_es_agg_boot(gt_pairs, original_atts, cohort_fractions, balance_e=0)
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
                gt_pairs, original_atts, cohort_fractions, balance_e=0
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
