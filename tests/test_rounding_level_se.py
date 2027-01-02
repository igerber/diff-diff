"""Inference is withheld when a standard error is only float64 rounding residue.

REGISTRY.md, "Numerical conventions (all estimators)": a positive SE at or below
1e-12 of the outcome's largest magnitude becomes NaN with every other inference
field, the point estimate is kept, and one warning names the rows.
"""

import inspect
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from diff_diff.bootstrap_utils import (
    compute_effect_bootstrap_stats,
    compute_effect_bootstrap_stats_batch,
)
from diff_diff.changes_in_changes import _bootstrap_inference
from diff_diff.linalg import LinearRegression, _coefficient_units, solve_ols
from diff_diff.results_base import build_event_study_surface
from diff_diff.staggered_jackknife import _override_rows
from diff_diff.staggered_results import drop_withheld_horizons
from diff_diff.utils import (
    ROUNDING_SE_RTOL,
    RoundingScreen,
    outcome_scale,
    rounding_screen_off,
    wild_bootstrap_se,
)
from tests.conftest import assert_nan_inference

STAG = {"outcome": "y", "unit": "unit", "time": "period", "first_treat": "g"}
TEXT = "at the rounding level of the outcome"


def make_panel(kind="effect", noise=0.0, noiseless_periods=(), n=60, periods=8, cohorts=(0, 4, 6)):
    """Unit plus period effects (and an effect of 2), with optional noise."""
    rng = np.random.default_rng(0)
    rows = []
    for u in range(n):
        g, q = cohorts[u % len(cohorts)], (u // len(cohorts)) % 2
        level, x = rng.normal(0, 3), rng.normal()
        for t in range(1, periods + 1):
            y = 7.3
            if kind != "constant":
                y = 10.1 + level + 0.37 * t
            if kind == "effect" and g > 0 and t >= g:
                y += 2.0
            e = rng.normal()
            if t not in noiseless_periods:
                y += noise * e
            rows.append((u, t, g, q, x, y))
    return pd.DataFrame(rows, columns=["unit", "period", "g", "q", "x", "y"])


def caught(fn):
    """The result of ``fn()`` and its rounding-level warnings."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out = fn()
    return out, [w for w in record if TEXT in str(w.message)]


def fit(estimator, data, **kwargs):
    if isinstance(estimator, dd.TripleDifference):
        kwargs["partition"] = "q"
    return caught(lambda: estimator.fit(data, **STAG, **kwargs))


def assert_table_withheld(table):
    """Every inference field of a table is NaN; SEs are NaN or exactly 0."""
    se = np.asarray(table.se, dtype=float)
    assert np.all(np.isnan(se) | (se == 0))
    for name in ("t_stat", "p_value", "conf_int_lower", "conf_int_upper"):
        assert np.all(np.isnan(np.asarray(getattr(table, name), dtype=float))), name


CS_CONFIGS = [
    pytest.param({"estimation_method": "reg"}, id="reg"),
    pytest.param({"estimation_method": "dr"}, id="dr"),
    pytest.param({"estimation_method": "ipw"}, id="ipw"),
    pytest.param({"n_bootstrap": 60, "seed": 1}, id="bootstrap"),
    pytest.param({"vcov_type": "jackknife"}, id="jackknife"),
]
DDD_CONFIGS = [
    pytest.param({"estimation_method": "reg"}, id="reg"),
    pytest.param({"estimation_method": "dr"}, id="dr"),
    pytest.param({"n_bootstrap": 60, "seed": 1}, id="bootstrap"),
]


def check_noiseless(estimator, kind, covariates, expected_att, levels):
    results, fit_warnings = fit(estimator, make_panel(kind), covariates=covariates)
    assert results.att == pytest.approx(expected_att, abs=1e-9)
    cells = list(results.group_time_effects.values())
    for row in [
        {
            "se": results.se,
            "t_stat": results.t_stat,
            "p_value": results.p_value,
            "conf_int": results.conf_int,
        }
    ] + cells:
        assert np.isnan(row["se"]) or row["se"] == 0
        assert np.isnan([row["t_stat"], row["p_value"], *row["conf_int"]]).all()
    assert all(np.isfinite(c["effect"]) for c in cells)
    # Residue is never exactly 0 everywhere on the panels with unit effects; a
    # constant outcome cancels exactly, which is a zero SE and not withheld.
    if kind != "constant":
        assert len(fit_warnings) == 1
    else:
        assert len(fit_warnings) <= 1
    for args in levels:
        table, table_warnings = caught(lambda: results.aggregate(*args[:1], **args[1]))
        assert_table_withheld(table)
        assert len(table_warnings) <= 1
        if kind != "constant":
            assert len(table_warnings) == 1


@pytest.mark.parametrize("covariates", [None, ["x"]], ids=["plain", "covariate"])
@pytest.mark.parametrize("kind", ["effect", "no_effect", "constant"])
class TestNoiselessPanels:
    @pytest.mark.parametrize("config", CS_CONFIGS)
    def test_callaway_santanna(self, config, kind, covariates):
        check_noiseless(
            dd.CallawaySantAnna(**config),
            kind,
            covariates,
            2.0 if kind == "effect" else 0.0,
            [("event_study", {}), ("group", {})],
        )

    @pytest.mark.parametrize("config", DDD_CONFIGS)
    def test_staggered_triple_difference(self, config, kind, covariates):
        # The effect is common to both partitions, so the triple difference is 0.
        check_noiseless(
            dd.TripleDifference(**config),
            kind,
            covariates,
            0.0,
            [("event_study", {}), ("group", {}), ("simple", {"weights": "event_time"})],
        )


def test_repeated_cross_section_uses_its_retained_rows():
    data = make_panel("constant")
    data["y"] = 10.1 + 0.37 * data["period"]  # no unit effects: exact in a cross-section
    data["unit"] = np.arange(len(data))
    results, _ = fit(dd.CallawaySantAnna(panel=False), data)
    assert results.att == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(results.p_value) and np.isnan(results.t_stat)

    # A row with no outcome leaves the sample; the scale follows the rest.
    noisy = make_panel(noise=1.0)
    noisy["unit"] = np.arange(len(noisy))
    noisy.loc[3, "y"] = np.nan
    results, screened = fit(dd.CallawaySantAnna(panel=False), noisy)
    assert np.isfinite(results.p_value) and not screened
    scale = results._aggregation_kit.bookkeeping["outcome_scale"]
    assert scale == np.nanmax(np.abs(noisy["y"]))


class TestMixedHorizons:
    """One treated cohort, no noise in periods 3 and 4: event time -2 (period 4
    against period 3, varying base) has no variance, the others do."""

    data = make_panel(noise=1.0, noiseless_periods=(3, 4), n=80, periods=9, cohorts=(0, 6))

    @pytest.mark.parametrize(
        "config",
        [{}, {"n_bootstrap": 60, "seed": 1}, {"vcov_type": "jackknife"}],
        ids=["analytical", "bootstrap", "jackknife"],
    )
    def test_only_the_noiseless_horizon_is_withheld(self, config):
        estimator = dd.CallawaySantAnna(**config)
        with rounding_screen_off():
            raw = fit(estimator, self.data)[0].aggregate("event_study")
        results, fit_warnings = fit(estimator, self.data)
        assert np.isfinite(results.p_value)
        surface, es_warnings = caught(lambda: results.aggregate("event_study"))
        horizon = np.asarray(surface.event_time)
        noiseless = horizon == -2
        assert noiseless.sum() == 1
        assert_nan_inference(
            {
                "se": np.nan,
                "t_stat": surface.t_stat[noiseless][0],
                "p_value": surface.p_value[noiseless][0],
                "conf_int": (
                    surface.conf_int_lower[noiseless][0],
                    surface.conf_int_upper[noiseless][0],
                ),
            }
        )
        np.testing.assert_array_equal(surface.att, raw.att)
        for name in ("se", "p_value", "conf_int_lower"):
            np.testing.assert_array_equal(
                np.asarray(getattr(surface, name))[~noiseless],
                np.asarray(getattr(raw, name))[~noiseless],
            )
        # Residue here is positive (unit effects), so the horizon is withheld.
        assert np.isnan(surface.se[noiseless][0])
        assert len(es_warnings) == 1 and "event time -2" in str(es_warnings[0].message)
        assert -2 not in list(surface.vcov_index)
        keep = [list(raw.vcov_index).index(e) for e in surface.vcov_index]
        np.testing.assert_allclose(surface.vcov, raw.vcov[np.ix_(keep, keep)], rtol=1e-12)
        # fit() names the cell; the aggregation does not repeat it.
        assert len(fit_warnings) == 1
        assert "ATT(g,t)" in str(fit_warnings[0].message)
        assert "ATT(g,t)" not in str(es_warnings[0].message)

    def test_band_is_calibrated_on_the_valid_horizons(self, monkeypatch):
        from diff_diff import staggered_bootstrap

        original = staggered_bootstrap._compute_effect_bootstrap_stats_batch_func
        calls = []

        def record(effects, matrix, **kwargs):
            out = original(effects, matrix, **kwargs)
            calls.append((kwargs["labels"], effects, matrix, out[0]))
            return out

        monkeypatch.setattr(
            staggered_bootstrap, "_compute_effect_bootstrap_stats_batch_func", record
        )
        results, _ = fit(dd.CallawaySantAnna(n_bootstrap=60, seed=1), self.data)
        surface, _ = caught(lambda: results.aggregate("event_study"))
        labels, effects, draws, ses = [c for c in calls if c[0][0][0] == "event"][-1]
        valid = np.array([label != ("event", -2) for label in labels])
        assert (~valid).sum() == 1 and np.isnan(ses[~valid]).all()
        ratios = np.abs(draws[:, valid] - effects[valid]) / ses[valid]
        expected = np.quantile(ratios.max(axis=1), 0.95)
        assert surface.cband_crit_value == pytest.approx(expected, rel=1e-12)
        noiseless = np.asarray(surface.event_time) == -2
        band = np.asarray(surface.cband_lower)
        assert np.isnan(band[noiseless]).all() and np.isfinite(band[~noiseless]).all()

    def test_pretrends_power_runs_on_the_remaining_horizons(self):
        results, _ = fit(dd.CallawaySantAnna(), self.data)
        surface, _ = caught(lambda: results.aggregate("event_study"))
        power = dd.PreTrendsPower().fit(surface)
        assert np.isfinite(power.mdv) and power.mdv > 0


def test_covariance_pruning():
    vcov = np.array([[4.0, 1.0, 0.5], [1.0, 1e-32, 0.1], [0.5, 0.1, 9.0]])
    pruned, index = drop_withheld_horizons(vcov, [-2, 0, 1], [0])
    np.testing.assert_array_equal(pruned, [[4.0, 0.5], [0.5, 9.0]])
    assert index == [-2, 1]
    assert drop_withheld_horizons(vcov, [-2, 0, 1], [-2, 0, 1]) == (None, None)
    assert drop_withheld_horizons(None, None, [0]) == (None, None)
    same, _ = drop_withheld_horizons(vcov, [-2, 0, 1], [])
    assert same is vcov


def test_jackknife_override_returns_the_screened_array():
    rng = np.random.default_rng(2)
    z = rng.normal(size=20)
    rows = {0: {"effect": 2.0}, 1: {"effect": 2.0}}
    values = np.column_stack([2.0 + 4.4e-16 * np.round(3 * z), 2.0 + 0.1 * z])
    screen = RoundingScreen(2.0)
    ses = _override_rows(rows, [0, 1], values, 0.05, 19, "event", screen)
    assert np.isnan(ses[0]) and np.isfinite(ses[1])
    assert screen.withheld == [("event", 0)]
    assert_nan_inference(rows[0])
    assert np.isfinite(rows[1]["p_value"])


class TestBootstrapHelper:
    draws = 2.0 + 2.2e-16 * np.random.default_rng(1).normal(size=199) * 4

    def test_scalar(self):
        se, _, p = compute_effect_bootstrap_stats(2.0, self.draws)
        assert 0 < se < 1e-14 and p == pytest.approx(1 / 200)
        screen = RoundingScreen(2.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the screen's owner warns, not the helper
            se, ci, p = compute_effect_bootstrap_stats(
                2.0, self.draws, screen=screen, label=("cell", (3, 4))
            )
        assert np.isnan([se, p, *ci]).all()
        assert screen.withheld == [("cell", (3, 4))]

    def test_batch_including_the_partially_finite_fallback(self):
        partial = self.draws.copy()
        partial[:5] = np.nan
        good = 2.0 + 0.1 * np.random.default_rng(3).normal(size=199)
        matrix = np.column_stack([good, self.draws, np.full(199, 2.0), partial])
        labels = [("event", e) for e in "abcd"]
        screen = RoundingScreen(2.0)
        with pytest.warns(RuntimeWarning, match=r"1 effect\(s\) had non-finite or zero"):
            ses, lo, hi, p = compute_effect_bootstrap_stats_batch(
                np.full(4, 2.0), matrix, screen=screen, labels=labels
            )
        assert np.isfinite([ses[0], lo[0], hi[0], p[0]]).all()
        assert np.isnan([ses[1:], lo[1:], hi[1:], p[1:]]).all()
        assert screen.withheld == [("event", "b"), ("event", "d")]

    def test_labels_are_required_with_a_screen(self):
        with pytest.raises(ValueError, match="labels are required"):
            compute_effect_bootstrap_stats_batch(
                np.ones(1), np.ones((3, 1)), screen=RoundingScreen(1.0)
            )


class TestScreen:
    def test_cutoff_zero_and_nan(self):
        screen = RoundingScreen(1e3)
        cut = ROUNDING_SE_RTOL * 1e3
        out = screen.se([0.0, np.nan, cut, 1.01 * cut], [("cell", i) for i in range(4)])
        assert out[0] == 0 and np.isnan(out[1:3]).all() and out[3] == 1.01 * cut
        assert screen.withheld == [("cell", 2)]

    def test_rows_already_without_inference_keep_their_se(self):
        rows = {"a": {"se": 1e-17, "t_stat": np.nan, "p_value": np.nan, "conf_int": (np.nan,) * 2}}
        screen = RoundingScreen(1.0)
        assert screen.rows(rows, "cell") == []
        assert rows["a"]["se"] == 1e-17 and not screen.withheld

    def test_outcome_scale(self):
        assert outcome_scale([[1.0, -5.0, np.nan], [2.0]]) == 5.0
        assert outcome_scale([[0.0]]) == 0.0
        assert outcome_scale([[np.nan], [np.inf], []]) is None
        assert outcome_scale([]) is None

    def test_screen_off(self):
        with pytest.raises(RuntimeError):
            with rounding_screen_off():
                assert RoundingScreen(5.0).scale is None
                raise RuntimeError
        assert RoundingScreen(5.0).scale == 5.0


class TestNothingElseChanges:
    @pytest.mark.parametrize(
        "estimator, kwargs",
        [
            (dd.CallawaySantAnna, {}),
            (dd.TripleDifference, {"partition": "q"}),
            (dd.DMLDiD, {"covariates": ["x"]}),
            (dd.ContinuousDiD, {"dose": "dose"}),
        ],
    )
    def test_universal_base_bootstrap_on_noisy_data(self, estimator, kwargs):
        data = make_panel(noise=1.0, n=120)
        data["dose"] = np.where(data.g > 0, np.exp(data.x), 0.0)
        # Without period 5, e=-2 mixes cohort 6's reference with cohort 4's
        # estimated pre-trend. Only e=-1 consists entirely of references.
        data = data[data.period != 5]
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            results = estimator(base_period="universal", n_bootstrap=60, seed=1).fit(
                data, **STAG, **kwargs
            )
            rows = results.aggregate("event_study").to_dataframe().set_index("event_time")
        messages = [str(w.message) for w in record]
        assert not any(TEXT in m for m in messages)
        assert not any("non-finite or zero" in m for m in messages)
        assert np.isfinite(results.p_value)
        assert rows.loc[-1, "att"] == 0
        assert rows.loc[-1, ["se", "p_value", "conf_int_lower", "conf_int_upper"]].isna().all()
        assert rows.loc[-2, "se"] > 0
        assert np.isfinite(rows.drop(-1)["p_value"]).all()

    def test_balancing_leaves_only_a_reference_at_a_mixed_event_time(self):
        data = make_panel(noise=1.0, n=120)
        # Missing period 3 makes period 2 the reference for cohort 4. Balancing
        # at e=3 drops cohort 6, for which that is period 9, after the last one.
        results = dd.CallawaySantAnna(base_period="universal", n_bootstrap=60, seed=1).fit(
            data[data.period != 3], **STAG
        )
        mixed = results.aggregate("event_study").to_dataframe().set_index("event_time")
        assert mixed.loc[-2, "se"] > 0

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            balanced = results.aggregate("event_study", balance_e=3)
        assert not any("non-finite or zero bootstrap SE" in str(w.message) for w in record)
        row = balanced.to_dataframe().set_index("event_time").loc[-2]
        assert row["is_reference"] and row["att"] == 0
        assert np.isnan(row["se"])

    @pytest.mark.parametrize("estimator", [dd.CallawaySantAnna, dd.ContinuousDiD])
    def test_zero_se_still_warns_for_an_estimated_period(self, estimator):
        data = make_panel(noise=1.0, cohorts=(0, 4))
        data["dose"] = np.where(data.g > 0, np.exp(data.x), 0.0)
        # Period 2 has exactly the same outcomes as the base period 3.
        data.loc[data.period == 2, "y"] = data.loc[data.period == 3, "y"].to_numpy()
        kwargs = {"dose": "dose"} if estimator is dd.ContinuousDiD else {}
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            results = estimator(base_period="universal", n_bootstrap=60, seed=1).fit(
                data, **STAG, **kwargs
            )
            rows = results.aggregate("event_study").to_dataframe().set_index("event_time")
        messages = [str(w.message) for w in record if "non-finite or zero" in str(w.message)]
        assert messages
        if estimator is dd.ContinuousDiD:
            assert all("event study e=-2" in m for m in messages)
        else:
            assert all(m.startswith("1 effect(s)") for m in messages)
        assert np.isnan(rows.loc[-2, "se"])

    @pytest.mark.parametrize("config", [{}, {"n_bootstrap": 60, "seed": 1}])
    def test_full_census(self, config):
        data = make_panel(noise=1.0).assign(w=1.0, fpc=60.0)
        design = dd.SurveyDesign(weights="w", fpc="fpc")
        results, screened = fit(dd.CallawaySantAnna(**config), data, survey_design=design)
        assert not screened and not results._headline_se_withheld
        assert np.isnan(results.p_value)
        assert np.isnan(results.se) if config else results.se == 0

    def test_single_psu_bootstrap_is_not_called_rounding(self):
        data = make_panel(noise=1.0).assign(w=1.0, psu=1)
        design = dd.SurveyDesign(weights="w", psu="psu")
        results, screened = fit(
            dd.CallawaySantAnna(n_bootstrap=60, seed=1), data, survey_design=design
        )
        assert np.isnan(results.se) and not screened

    def test_undefined_survey_df_keeps_its_se(self):
        data = make_panel()
        data["w"] = 1.0
        reps = []
        for r in range(6):
            data[f"r{r}"] = 1.1 if r % 2 else 0.9  # 1 on average: no rescaling
            reps.append(f"r{r}")
        design = dd.SurveyDesign(
            weights="w", replicate_weights=reps, replicate_method="JK1", mse=True
        )
        results, screened = fit(dd.CallawaySantAnna(), data, survey_design=design)
        ses = np.array([c["se"] for c in results.group_time_effects.values()])
        assert (ses > 0).any() and np.nanmax(ses) < 1e-14
        assert all(np.isnan(c["p_value"]) for c in results.group_time_effects.values())
        assert not screened

    def test_the_internal_flag_is_not_a_constructor_argument(self):
        """It would shift the positional fields of a subclass (DMLDiDResults)."""
        from diff_diff.dml_did_results import DMLDiDResults

        for cls in (dd.CallawaySantAnnaResults, dd.TripleDifferenceResults, DMLDiDResults):
            assert "_headline_se_withheld" not in inspect.signature(cls).parameters

    def test_stored_results_are_returned_without_a_second_warning(self):
        results, screened = fit(dd.CallawaySantAnna(), make_panel())
        assert len(screened) == 1
        table, again = caught(lambda: results.aggregate("simple"))
        assert_table_withheld(table)
        assert not again

    def test_kit_without_the_scale(self):
        results, _ = fit(dd.CallawaySantAnna(), make_panel())
        del results._aggregation_kit.bookkeeping["outcome_scale"]
        surface, screened = caught(lambda: results.aggregate("event_study"))
        assert not screened and np.nanmax(surface.se) > 0

    def test_huge_outcome_on_a_zero_weight_unit(self):
        data = make_panel(noise=1.0).assign(w=1.0)
        data.loc[data["unit"] == 59, "w"] = 0.0
        data.loc[data["unit"] == 59, "y"] = 1e15
        design = dd.SurveyDesign(weights="w")
        results, screened = fit(dd.CallawaySantAnna(), data, survey_design=design)
        assert np.isfinite(results.p_value) and not screened

    @pytest.mark.parametrize(
        "estimator",
        [
            dd.CallawaySantAnna(),
            dd.CallawaySantAnna(control_group="not_yet_treated"),
            dd.CallawaySantAnna(control_group="not_yet_treated", estimation_method="reg"),
            dd.CallawaySantAnna(control_group="not_yet_treated", base_period="universal"),
            dd.CallawaySantAnna(control_group="not_yet_treated", n_bootstrap=60, seed=1),
            dd.CallawaySantAnna(control_group="not_yet_treated", vcov_type="jackknife"),
            dd.CallawaySantAnna(n_bootstrap=60, seed=1),
            dd.CallawaySantAnna(vcov_type="jackknife"),
            dd.CallawaySantAnna(panel=False),
            dd.TripleDifference(),
            dd.TripleDifference(control_group="not_yet_treated"),
            dd.TripleDifference(control_group="not_yet_treated", n_bootstrap=60, seed=1),
            dd.TripleDifference(n_bootstrap=60, seed=1),
        ],
    )
    @pytest.mark.parametrize("unused", ["always_treated", "period"])
    def test_outcome_that_enters_no_cell_does_not_set_the_cutoff(self, estimator, unused):
        if unused == "always_treated":
            data = make_panel(noise=1.0, n=80, cohorts=(0, 4, 6, 1))
            target = data["g"] == 1
        elif estimator.control_group == "never_treated":
            pytest.skip("every period is compared with the never-treated")
        else:  # no never-treated units: nothing is left to compare with from period 6
            data = make_panel(noise=1.0, n=80, cohorts=(4, 6))
            target = (data["g"] == 6) & (data["period"] == 8)
        if getattr(estimator, "panel", True) is False:
            data["unit"] = np.arange(len(data))
        base, _ = fit(estimator, data)
        data.loc[target, "y"] = 1e13
        results, screened = fit(estimator, data)
        surface, screened_too = caught(lambda: results.aggregate("event_study"))
        assert not screened and not screened_too
        assert np.isfinite(base.se)
        np.testing.assert_allclose([results.att, results.se], [base.att, base.se], rtol=1e-9)
        before = base.aggregate("event_study")
        np.testing.assert_allclose(surface.se, before.se, rtol=1e-9)
        assert surface.cband_crit_value == before.cband_crit_value
        for field in ("vcov", "vcov_index", "cband_lower", "cband_upper"):
            old, new = getattr(before, field), getattr(surface, field)
            assert (old is None) == (new is None), field
            if old is not None:
                np.testing.assert_allclose(new, old, rtol=1e-9, atol=1e-12)

    @pytest.mark.parametrize("estimator", [dd.CallawaySantAnna, dd.TripleDifference])
    @pytest.mark.parametrize("noise", [1.0, 1e-4, 1e-8])
    @pytest.mark.parametrize("units", [1e-6, 1.0, 1e6])
    def test_small_genuine_standard_errors_are_kept(self, estimator, noise, units):
        data = make_panel(noise=noise)
        data["y"] *= units
        results, screened = fit(estimator(), data)
        assert not screened
        assert 0.01 * noise * units < results.se < 2 * noise * units
        assert all(np.isfinite(c["p_value"]) for c in results.group_time_effects.values())


def test_warning_comes_from_the_inference_returned(monkeypatch):
    """An analytical SE withheld and a valid bootstrap SE: nothing to report."""
    original = dd.CallawaySantAnna._run_multiplier_bootstrap

    def valid(self, *args, **kwargs):
        kwargs["rounding_screen"] = None
        return original(self, *args, **kwargs)

    monkeypatch.setattr(dd.CallawaySantAnna, "_run_multiplier_bootstrap", valid)
    results, screened = fit(dd.CallawaySantAnna(n_bootstrap=60, seed=1), make_panel())
    assert np.isfinite(results.p_value)
    assert not screened and not results._headline_se_withheld


@pytest.mark.parametrize("n_bootstrap", [0, 60])
def test_design_variance_exactly_zero(n_bootstrap):
    """Three identical PSUs in each stratum: the scores have no variance within
    a stratum and the centered draws vary only at rounding level."""
    base = make_panel(noise=1.0, n=18, cohorts=(0, 0, 4))
    data = pd.concat([base.assign(psu=k) for k in range(3)], ignore_index=True)
    data["stratum"] = data["unit"] // 3
    data["psu"] = data["stratum"] * 3 + data["psu"]
    data["unit"] = data["unit"] * 3 + data["psu"] % 3
    data["w"] = 1.0 + 0.1 * data["stratum"]
    design = dd.SurveyDesign(weights="w", strata="stratum", psu="psu")
    withheld = 0
    for seed in range(4):
        config = {"n_bootstrap": n_bootstrap, "seed": seed} if n_bootstrap else {}
        shifted = data.assign(y=data["y"] + seed)
        results, screened = fit(dd.CallawaySantAnna(**config), shifted, survey_design=design)
        assert np.isfinite(results.att)
        assert np.isnan([results.t_stat, results.p_value, *results.conf_int]).all()
        surface, _ = caught(lambda: results.aggregate("event_study"))
        assert np.isnan(surface.p_value).all()
        withheld += len(screened)
    assert withheld  # at least one seed leaves residue rather than an exact 0


@pytest.mark.parametrize("estimator", [dd.CallawaySantAnna, dd.TripleDifference])
def test_warning_points_at_the_callers_line(estimator):
    results, fit_warnings = fit(estimator(), make_panel())
    calls = [lambda: results.aggregate("event_study"), lambda: results.aggregate("group")]
    if estimator is dd.TripleDifference:
        calls.append(lambda: results.aggregate("simple", weights="event_time"))
    for record in [fit_warnings] + [caught(call)[1] for call in calls]:
        assert [w.filename for w in record] == [__file__]
        assert record[0].category is RuntimeWarning


class TestDiagnoseDesign:
    """Its own rule judges the headline; placebo event studies are screened."""

    def test_placebo_fits_are_not_screened(self):
        from diff_diff.design import _PlaceboFit

        adapter = _PlaceboFit(dd.CallawaySantAnna(), None)
        result, screened = caught(lambda: adapter.fit(make_panel(), **STAG))
        assert 0 < result.se < 1e-14 and np.isfinite(result.p_value)
        assert not screened
        # The placebo event study is screened, as the planned fit's will be.
        assert_table_withheld(result.aggregate("event_study"))
        # The next direct fit is screened again, also after a failed placebo fit.
        with pytest.raises(ValueError):
            adapter.fit(make_panel().drop(columns="g"), **STAG)
        assert np.isnan(fit(dd.CallawaySantAnna(), make_panel())[0].se)

    @staticmethod
    def diagnose(data, estimator=None, n_warnings=1, **kwargs):
        estimator = estimator or dd.CallawaySantAnna(base_period="universal")
        name = type(estimator).__name__
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            diagnosis = dd.diagnose_design(
                data,
                outcome="y",
                unit="unit",
                time="period",
                estimators=[estimator],
                n_simulations=100,
                seed=1,
                progress=False,
                event_study=True,
                **kwargs,
            )
        assert len([w for w in record if TEXT in str(w.message)]) == n_warnings
        return diagnosis.event_study_results[name]

    @staticmethod
    def seasonal():
        """An exact two-period season makes lead -3 of 20 declared units noiseless."""
        rng = np.random.default_rng(0)
        level, season = rng.normal(0, 2, 80), rng.normal(0, 1, (80, 2))
        shock = np.cumsum(rng.normal(0, 0.01, 49))
        rows = [
            (u, t, 20 + level[u] + 0.1 * t + season[u, t % 2] + (u < 20) * shock[t])
            for u in range(80)
            for t in range(1, 49)
        ]
        return pd.DataFrame(rows, columns=["unit", "period", "y"])

    def test_planned_power_leaves_out_a_withheld_lead_stacked(self):
        """Its aggregate() relays stored rows, so the fit screens them itself."""
        surface = self.diagnose(
            self.seasonal(),
            dd.StackedDiD(kappa_pre=3, kappa_post=0),
            n_warnings=0,
            cohort_periods=[46],
            treated_units=list(range(20)),
            n_pre=3,
        )
        assert -3 not in list(surface.event_time) and -2 in list(surface.event_time)
        assert dd.PreTrendsPower().fit(surface).mdv > 0.1

    def test_planned_power_leaves_out_a_withheld_lead(self):
        data = self.seasonal()
        surface = self.diagnose(data, cohort_periods=[46], treated_units=list(range(20)), n_pre=3)
        assert -3 not in list(surface.event_time) and -2 in list(surface.event_time)
        assert dd.PreTrendsPower().fit(surface).mdv > 0.1

        direct = data.assign(g=np.where(data["unit"] < 20, 46, 0))
        results, _ = fit(dd.CallawaySantAnna(base_period="universal"), direct)
        table, _ = caught(lambda: results.aggregate("event_study"))
        withheld = ~(table.se > 0) & ~table.is_reference
        assert set(table.event_time[withheld]).isdisjoint(surface.event_time)
        assert withheld.any()

    def test_random_assignment_leaves_out_a_withheld_lead(self):
        data = make_panel("none", noise=1.0, noiseless_periods=(3, 5), n=80)
        surface = self.diagnose(data.drop(columns="g"), cohort_periods=[6], treatment_fraction=0.25)
        times = list(surface.event_time)
        assert -3 not in times and {-5, -4, -2} <= set(times)
        kept = [i for i, e in enumerate(surface.vcov_index) if e < 0]
        assert np.linalg.matrix_rank(surface.vcov[np.ix_(kept, kept)]) == len(kept)


REPLICATES = [f"r{k}" for k in range(10)]
DESIGN = {
    "weights": {"weights": "w"},
    "tsl": {"weights": "w", "strata": "s", "psu": "c"},
    "replicates": {"weights": "w", "replicate_weights": REPLICATES, "replicate_method": "JK1"},
}
SUN_ABRAHAM = {
    "default": ({}, None),
    "hc2": ({"vcov_type": "hc2"}, None),
    "hc2_bm": ({"vcov_type": "hc2_bm"}, None),
    "classical": ({"vcov_type": "classical"}, None),
    "conley": (
        {
            "vcov_type": "conley",
            "conley_coords": ("lat", "lon"),
            "conley_cutoff_km": 40,
            "conley_lag_cutoff": 1,
        },
        None,
    ),
    "unclustered": ({"cluster": False}, None),
    "bootstrap": ({"n_bootstrap": 60, "seed": 1}, None),
    "weights": ({}, "weights"),
    "tsl": ({}, "tsl"),
    "rao-wu": ({"n_bootstrap": 60, "seed": 1}, "tsl"),
    "replicates": ({}, "replicates"),
}


class TestSunAbraham:
    @staticmethod
    def panel(last_cohort=False, missing=0.0, **kwargs):
        cohorts = (4, 6, 8) if last_cohort else (0, 4, 6)
        data = make_panel(cohorts=cohorts, n=120, **kwargs)
        unit = data["unit"]
        data = data.assign(
            w=1.0 + unit % 2,
            c=unit // 6,
            s=(unit // 6) % 2,
            lat=30 + (unit % 12) * 0.1,
            lon=-90 + (unit // 12) * 0.1,
        )
        for k, name in enumerate(REPLICATES):
            data[name] = np.where(data["c"] % 10 == k, 0.0, data["w"] * 10 / 9)
        kept = np.random.default_rng(3).random(len(data)) >= missing
        return data[kept].reset_index(drop=True)

    @staticmethod
    def fit(data, config, last_cohort=False, **kwargs):
        settings, design = SUN_ABRAHAM[config]
        group = "last_cohort" if last_cohort else "never_treated"
        if design is not None:
            kwargs["survey_design"] = dd.SurveyDesign(**DESIGN[design])
        return fit(dd.SunAbraham(control_group=group, **settings), data, **kwargs)

    @pytest.mark.parametrize("last_cohort", [False, True], ids=["never", "last"])
    @pytest.mark.parametrize("missing", [0.0, 0.15])
    @pytest.mark.parametrize("kind", ["effect", "no_effect"])
    @pytest.mark.parametrize("config", list(SUN_ABRAHAM))
    def test_noiseless(self, config, kind, missing, last_cohort):
        data = self.panel(last_cohort, missing, kind=kind)
        results, screened = self.fit(data, config, last_cohort)
        assert results.att == pytest.approx(2.0 if kind == "effect" else 0.0, abs=1e-8)
        assert_nan_inference(
            {k: getattr(results, k) for k in ("se", "t_stat", "p_value", "conf_int")}
        )
        assert results.inference_df is None
        assert_table_withheld(build_event_study_surface(results))
        ses = np.array([row["se"] for row in results.cohort_effects.values()])
        assert np.all(np.isnan(ses) | (ses == 0))
        assert len(screened) == 1 and "the overall ATT" in str(screened[0].message)
        boot = results.bootstrap_results
        if boot is not None:
            assert np.isnan([boot.overall_att_se, boot.overall_att_p_value]).all()
            assert np.isnan(list(boot.event_study_ses.values())).all()
            assert np.isnan(list(boot.event_study_p_values.values())).all()
            assert np.isnan(list(boot.event_study_cis.values())).all()

    @pytest.mark.parametrize("factor", [1e-6, 1.0, 1e6])
    @pytest.mark.parametrize("noise", [1e-8, 1.0])
    @pytest.mark.parametrize("config", ["default", "bootstrap", "tsl", "replicates"])
    def test_genuine_standard_errors_are_kept(self, config, noise, factor):
        data = self.panel(missing=0.1, noise=noise)
        results, screened = self.fit(data.assign(y=data["y"] * factor), config)
        assert not screened and np.isfinite(results.p_value)
        assert 0.01 < results.se / (noise * factor) < 1
        table = build_event_study_surface(results)
        assert np.isfinite(np.asarray(table.p_value)[~np.asarray(table.is_reference)]).all()

    def test_only_the_noiseless_horizon_is_withheld(self):
        """One cohort, no noise in periods 3 and 5: event time -3 against -1."""
        data = make_panel(noise=1.0, noiseless_periods=(3, 5), n=80, periods=9, cohorts=(0, 6))
        with rounding_screen_off():
            raw_fit, quiet = fit(dd.SunAbraham(), data)
        assert not quiet and raw_fit.p_value > 0
        results, screened = fit(dd.SunAbraham(), data)
        assert len(screened) == 1 and "event time -3, ATT(g,t) (6, 3)." in str(screened[0].message)
        assert (results.se, results.p_value) == (raw_fit.se, raw_fit.p_value)
        table = build_event_study_surface(results)
        withheld = np.isnan(table.se) & ~np.asarray(table.is_reference)
        assert list(np.asarray(table.event_time)[withheld]) == [-3]
        assert -3 not in list(table.vcov_index)
        assert np.isnan(results.cohort_effects[6, -3]["se"])
        assert dd.PreTrendsPower().fit(results).mdv > 0

    def test_rows_outside_the_regression_do_not_raise_the_cutoff(self):
        data = self.panel(True, noise=1e-3)
        data.loc[data["period"] == 8, "y"] = 1e12
        results, screened = self.fit(data, "default", True)
        assert not screened and np.isfinite(results.p_value)
        data = self.panel(noise=1e-3)
        extra = data[data["unit"] == 0].assign(unit=999, w=0.0, c=0, s=0, y=1e12)
        data = pd.concat([data, extra], ignore_index=True)
        results, screened = self.fit(data, "weights")
        assert not screened and np.isfinite(results.p_value)

    def test_placebo_fit_keeps_its_headline(self):
        """diagnose_design judges the headline itself; the event study is screened."""
        with rounding_screen_off():
            results, screened = self.fit(self.panel(), "default")
        assert not screened and 0 < results.se < 1e-12 and np.isfinite(results.p_value)
        assert_table_withheld(build_event_study_surface(results))


def did_panel(data):
    """make_panel output with the columns of the common-timing estimators."""
    period = data["period"]
    return data.assign(
        treated=(data["g"] > 0).astype(int),
        post=(period >= 5).astype(int),
        z=np.sin(1.7 * data["unit"]) * (period >= 5),
    )


def did(estimator, **fit_kwargs):
    return lambda data, covariates=None: estimator.fit(
        data, outcome="y", treatment="treated", post="post", covariates=covariates, **fit_kwargs
    )


def event_study(spec, survey_design=None, **config):
    return lambda data, covariates=None: dd.TwoWayFixedEffects(**config).fit(
        data,
        outcome="y",
        treatment="treated",
        time="period",
        unit="unit",
        event_study=True,
        post_periods=[5, 6, 7, 8],
        spec=spec,
        covariates=covariates,
        survey_design=survey_design,
    )


def stacked(survey_design=None, **config):
    return lambda data, covariates=None: dd.StackedDiD(**config).fit(
        data, **STAG, survey_design=survey_design
    )


DID, TWFE = dd.DifferenceInDifferences, dd.TwoWayFixedEffects
WILD = {"inference": "wild_bootstrap", "n_bootstrap": 99, "seed": 1}
ROUTES = {
    "did": did(DID(cluster="unit")),
    "did-cr2": did(DID(cluster="unit", vcov_type="hc2_bm")),
    "did-absorb": did(DID(cluster="unit"), absorb=["unit"]),
    "did-wild": did(DID(cluster="unit", **WILD)),
    "twfe": did(TWFE(), unit="unit"),
    "twfe-cr2": did(TWFE(vcov_type="hc2_bm"), unit="unit"),
    "twfe-wild": did(TWFE(cluster="unit", **WILD), unit="unit"),
    "event-within": event_study("within"),
    "event-within-hc1": event_study("within", cluster=False),
    "event-within-cr2": event_study("within", vcov_type="hc2_bm"),
    "event-pooled": event_study("pooled"),
    "stacked": stacked(),
    "stacked-cr2": stacked(vcov_type="hc2_bm"),
    "stacked-subexp": stacked(cluster="unit_subexp"),
}


def tables(result):
    """The inference tables a fit returns (the scalar first, if it has one)."""
    if isinstance(result, dd.EventStudyResults):
        return [result]
    if isinstance(result, dd.StackedDiDResults):
        return [result.aggregate("simple"), result.aggregate("event_study")]
    return [result]


def assert_withheld(table):
    if hasattr(table, "conf_int_lower"):
        assert_table_withheld(table)
        assert np.isnan(np.asarray(table.df, dtype=float)).all()
    else:
        assert_nan_inference(
            {k: getattr(table, k) for k in ("se", "t_stat", "p_value", "conf_int")}
        )
        assert table.inference_df is None


@pytest.mark.parametrize("route", ROUTES)
class TestRegressionEstimators:
    """DiD, both TWFE modes and StackedDiD."""

    @pytest.mark.parametrize("covariate", [False, True], ids=["plain", "covariate"])
    @pytest.mark.parametrize("kind", ["effect", "no_effect"])
    def test_noiseless(self, route, kind, covariate):
        if covariate and route.startswith("stacked"):
            pytest.skip("StackedDiD has no regression covariates")
        # x is constant within unit, so the unit effects would absorb it; without
        # them, a covariate that varies within unit picks up the unit levels.
        absorbs_units = route.startswith(("twfe", "did-absorb", "event-within"))
        covariates = (["z"] if absorbs_units else ["x"]) if covariate else None
        cohorts = (0, 4, 6) if route.startswith("stacked") else (0, 5)
        data = did_panel(make_panel(kind, cohorts=cohorts))
        result, record = caught(lambda: ROUTES[route](data, covariates))
        for table in tables(result):
            assert_withheld(table)
        att = np.asarray(tables(result)[-1].att, dtype=float)
        expected = 2.0 if kind == "effect" else 0.0
        assert np.all(np.isclose(att, expected, atol=1e-9) | np.isclose(att, 0, atol=1e-9))
        assert np.any(np.isclose(att, expected, atol=1e-9))
        assert len(record) == 1 and record[0].filename == __file__

        # The fit did compute a positive SE, so the rule is what withheld it.
        with rounding_screen_off():
            computed, record = caught(lambda: ROUTES[route](data, covariates))
        se = np.asarray(tables(computed)[0].se, dtype=float)
        assert np.nanmax(se) > 0 and not record
        assert np.isfinite(np.asarray(tables(computed)[0].p_value, dtype=float)).any()

    @pytest.mark.parametrize("factor", [1e-6, 1.0, 1e6])
    @pytest.mark.parametrize("noise", [1e-8, 1.0])
    def test_genuine_standard_errors_are_kept(self, route, noise, factor):
        cohorts = (0, 4, 6) if route.startswith("stacked") else (0, 5)
        data = did_panel(make_panel(noise=noise, cohorts=cohorts))
        data["y"] *= factor
        result, record = caught(lambda: ROUTES[route](data))
        assert not record
        for table in tables(result):
            keep = ~np.atleast_1d(getattr(table, "is_reference", False))
            for name in ("se", "p_value"):
                assert np.isfinite(np.atleast_1d(getattr(table, name))[keep]).all()

    def test_a_huge_outcome_with_zero_weight_does_not_raise_the_cutoff(self, route):
        cohorts = (0, 4, 6) if route.startswith("stacked") else (0, 5)
        data = did_panel(make_panel(noise=1.0, cohorts=cohorts)).assign(w=1.0)
        data.loc[data["unit"] == 0, ["y", "w"]] = 1e15, 0.0
        design = dd.SurveyDesign(weights="w")
        fits = {
            "did": did(DID(), survey_design=design),
            "did-absorb": did(DID(), absorb=["unit"], survey_design=design),
            "twfe": did(TWFE(), unit="unit", survey_design=design),
            "event-within": event_study("within", survey_design=design),
            "event-pooled": event_study("pooled", survey_design=design),
            "stacked": stacked(survey_design=design),
        }
        if route not in fits:
            pytest.skip("this configuration takes no survey design")
        result, record = caught(lambda: fits[route](data))
        assert not record
        assert np.isfinite(np.asarray(tables(result)[0].se, dtype=float)).any()


class TestRegressionDetails:
    def test_large_level_with_absorbed_effects(self):
        """The cutoff follows the outcome as given, not the demeaned one."""
        data = did_panel(make_panel(cohorts=(0, 5)))
        data["y"] += 1e8
        for route in ("did-absorb", "twfe", "event-within"):
            result, record = caught(lambda: ROUTES[route](data))
            assert_withheld(tables(result)[0])
            assert len(record) <= 1

    def test_trimmed_cohort_does_not_raise_the_stacked_cutoff(self):
        data = make_panel(noise=1.0, cohorts=(0, 4, 6, 8))
        data.loc[data["g"] == 8, "y"] += 1e15
        # Strict controls are never treated within the window: cohort 8 is neither
        # stacked nor a control.
        result, record = caught(
            lambda: dd.StackedDiD(kappa_pre=2, kappa_post=1, control_group="never_treated").fit(
                data[data["period"] <= 8], **STAG
            )
        )
        assert 8 in result.trimmed_groups and not record and np.isfinite(result.se)

    @pytest.mark.parametrize("route", ["event-within", "event-pooled", "stacked"])
    def test_only_the_noiseless_period_is_withheld(self, route):
        """The rest keeps a full-rank covariance that the consumers accept."""
        is_stacked = route == "stacked"
        data = did_panel(make_panel(noise=1.0, cohorts=(0, 5), noiseless_periods=(1, 4), n=80))
        fit_route = stacked(kappa_pre=4, kappa_post=3) if is_stacked else ROUTES[route]
        result, record = caught(lambda: fit_route(data))
        table = tables(result)[-1]
        first = -4 if is_stacked else 1
        assert len(record) == 1 and f"{first}" in str(record[0].message)
        i = list(table.event_time).index(first)
        assert np.isnan([table.se[i], table.p_value[i], table.df[i]]).all()
        assert np.isfinite(table.att[i])
        kept = ~table.is_reference & (np.arange(len(table.se)) != i)
        assert np.isfinite(table.se[kept]).all() and np.isfinite(table.p_value[kept]).all()
        assert first not in list(table.vcov_index)
        assert len(table.vcov) == len(table.vcov_index) == kept.sum()
        assert np.linalg.matrix_rank(table.vcov) == kept.sum()
        if is_stacked:
            assert np.isfinite(result.se) and result.inference_df is not None
        assert np.isfinite(dd.PreTrendsPower().fit(table).mdv)
        assert np.isfinite(dd.HonestDiD(M=0.5).fit(table).ci_lb)

    @pytest.mark.parametrize("inference", ["analytical", "wild_bootstrap"])
    def test_one_cluster_per_arm(self, inference):
        """The clustered variance is zero by construction; the one-cluster rule says why."""
        data = did_panel(make_panel(noise=1.0, cohorts=(0, 5)))
        estimator = DID(cluster="treated", inference=inference, n_bootstrap=99, seed=1)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            result = did(estimator)(data)
        assert_withheld(result)
        assert np.isfinite(result.att)
        texts = [str(w.message) for w in record if "are NaN" in str(w.message)]
        assert len(texts) == 1 and "rests on a single 'treated' cluster" in texts[0]

    def test_full_census_keeps_its_zero(self):
        data = did_panel(make_panel(noise=1.0, cohorts=(0, 5))).assign(w=1.0, fpc=60.0)
        design = dd.SurveyDesign(weights="w", psu="unit", fpc="fpc")
        result, record = caught(lambda: did_survey(data, design))
        assert result.se == 0 and np.isnan(result.p_value) and not record

    def test_survey_residue_can_exceed_the_cutoff(self):
        """Known limitation (#1078): the survey variance squares before it cancels."""
        seen = []
        for step in (0.1, 0.3, 0.7, 1.1, 1.9, 2.3):
            data = did_panel(make_panel(cohorts=(0, 5))).assign(w=1.0)
            data["y"] += step * data["unit"]
            result, _ = caught(lambda: did_survey(data, dd.SurveyDesign(weights="w", psu="unit")))
            seen.append(result.se / data["y"].abs().max())
        assert np.nanmax(seen) > ROUNDING_SE_RTOL

    def test_diagnostics_refits_do_not_warn(self):
        data = did_panel(make_panel(cohorts=(0, 5), n=12))
        kwargs = {"outcome": "y", "treatment": "treated", "post": "post", "unit": "unit"}
        loo, record = caught(lambda: dd.leave_one_out_test(data, cluster="unit", **kwargs))
        # The one warning is about the fit whose SE is reported.
        assert np.isnan(loo.original_se) and len(record) == 1
        assert record[0].filename == __file__
        assert all(v == pytest.approx(2.0) for v in loo.leave_one_out_effects.values())
        _, record = caught(
            lambda: dd.permutation_test(data, cluster="unit", n_permutations=20, seed=1, **kwargs)
        )
        assert len(record) == 1

    def test_placebo_tests_report_the_withheld_fields(self):
        data = did_panel(make_panel(cohorts=(0, 5)))
        result, record = caught(
            lambda: dd.placebo_timing_test(
                data,
                outcome="y",
                treatment="treated",
                time="period",
                fake_treatment_period=3,
                post_periods=[5, 6, 7, 8],
                cluster="unit",
            )
        )
        assert_nan_inference(
            {k: getattr(result, k) for k in ("se", "t_stat", "p_value", "conf_int")}
        )
        assert result.is_significant is False
        assert record and {w.filename for w in record} == {__file__}


def did_survey(data, design):
    return DID().fit(data, outcome="y", treatment="treated", post="post", survey_design=design)


class TestWildBootstrapFunction:
    """The public ``wild_bootstrap_se``, which no estimator screens for the caller."""

    @staticmethod
    def run(noise, unit=1.0, **kwargs):
        d = np.repeat(np.arange(60) < 30, 8).astype(float) * unit
        post = np.tile(np.arange(8) >= 4, 60).astype(float)
        cluster = np.repeat(np.arange(60), 8)
        X = np.column_stack([np.ones(480), d, post, d * post])
        z = np.random.default_rng(0).normal(size=480)
        y = 100 + cluster + 3 * post + 2 * d * post / unit + noise * z
        return caught(
            lambda: wild_bootstrap_se(
                X, y, y, cluster, 3, n_bootstrap=199, seed=1, return_distribution=True, **kwargs
            )
        )

    @pytest.mark.parametrize("p_val_type", ["two-tailed", "equal-tailed"])
    @pytest.mark.parametrize("unit", [1.0, 1e6, 1e-6])
    def test_noiseless(self, unit, p_val_type):
        r, record = self.run(0.0, unit, p_val_type=p_val_type)
        inference = [r.se, r.t_stat_original, r.p_value, r.ci_lower, r.ci_upper]
        assert np.isnan(inference).all() and r.bootstrap_distribution is None
        assert len(record) == 1 and "wild_bootstrap_se" in str(record[0].message)
        assert record[0].filename == __file__

    def test_draws_that_fail_do_not_hide_the_reason(self):
        """The sample's variance is residue, that of its all-ones draw exactly 0.

        Where the residue itself comes out as exactly 0, no warning is due.
        """
        y, cluster = np.full(32, 1.75), np.repeat(np.arange(8), 4)
        r, record = caught(lambda: wild_bootstrap_se(np.ones((32, 1)), y, y, cluster, 0, 256))
        assert np.isnan([r.se, r.p_value, r.ci_lower, r.ci_upper]).all()
        vcov = solve_ols(np.ones((32, 1)), y, cluster_ids=cluster)[2]
        assert sum("rounding level" in str(w.message) for w in record) == (vcov[0, 0] > 0)

        cell = pd.DataFrame({"unit": cluster, "time": np.tile(np.arange(4), 8)})
        cell["treated"], cell["post"] = (cell.unit < 4) * 1, (cell.time >= 2) * 1
        cell["y"] = -1.75 * cell.treated * cell.post
        fit = {"outcome": "y", "treatment": "treated", "post": "post"}
        wild = {**WILD, "n_bootstrap": 256}
        for estimator, extra in (
            (TWFE(**wild), {"unit": "unit"}),
            (DID(cluster="unit", **wild), {"absorb": ["unit", "post"]}),
        ):
            r, record = caught(lambda: estimator.fit(cell, **fit, **extra))
            assert r.att == pytest.approx(-1.75)
            assert np.isnan([r.t_stat, r.p_value, *r.conf_int]).all()
            analytical = type(estimator)(cluster="unit")
            with rounding_screen_off():
                residue = analytical.fit(cell, **fit, **extra).se > 0
            assert sum("rounding level" in str(w.message) for w in record) == residue
            assert r._headline_se_withheld == residue

    @pytest.mark.parametrize("unit", [1.0, 1e6, 1e-6])
    @pytest.mark.parametrize("noise", [1.0, 1e-6])
    def test_noisy_data_is_kept(self, noise, unit):
        r, record = self.run(noise, unit)
        assert np.isfinite([r.se, r.t_stat_original, r.p_value, r.ci_lower, r.ci_upper]).all()
        assert not record and len(r.bootstrap_distribution) == 199

    def test_integer_design_gives_the_float_result(self):
        """X'X of an int8 design used to overflow in the bootstrap projection."""
        d = np.repeat(np.arange(60) < 30, 8)
        post = np.tile(np.arange(8) >= 4, 60)
        cluster = np.repeat(np.arange(60), 8)
        X = np.column_stack([np.ones(480), d, post, -100 + 200 * (d & post)]).astype(np.int8)
        y = np.random.default_rng(0).normal(size=480)
        a, b = (
            wild_bootstrap_se(design, y, y, cluster, 3, n_bootstrap=199, seed=1)
            for design in (X, X.astype(float))
        )
        assert (a.se, a.p_value, a.ci_lower, a.ci_upper) == (
            b.se,
            b.p_value,
            b.ci_lower,
            b.ci_upper,
        )

    def test_units_of_an_integer_design(self):
        X = np.array([[1, -100], [1, 100]], dtype=np.int8)
        np.testing.assert_array_equal(_coefficient_units(X), [1.0, 1 / 200])


class TestLinearRegression:
    def test_indices_from_an_iterator(self):
        X = np.column_stack([np.ones(50), np.arange(50.0), np.arange(50.0) ** 2])
        reg = LinearRegression(include_intercept=False)
        reg.fit(X, np.random.default_rng(0).normal(size=50))
        assert list(reg.get_inference_batch(iter([1, 2]))) == [1, 2]

    def test_scales_follow_a_refit(self):
        """The cutoff is computed once per fit, never carried over to the next one."""
        x = np.linspace(0, 1, 50)
        X = np.column_stack([np.ones(50), x])
        z = np.random.default_rng(0).normal(size=50)
        reg = LinearRegression(include_intercept=False).fit(X, 1e6 + z)
        assert np.isfinite(reg.get_se(1))
        reg.fit(X, 1e-8 * z)
        assert np.isfinite(reg.get_se(1))
        reg.fit(X, 1e6 + 1e-8 * z)
        assert np.isnan(reg.get_se(1))

    @staticmethod
    def design(n=200):
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 1, n)
        return x, rng.normal(size=n)

    def test_noiseless(self):
        x, _ = self.design()
        reg = LinearRegression().fit(x[:, None], 1.0 + 2.0 * x)
        result, record = caught(lambda: reg.get_inference(1))
        assert result.coefficient == pytest.approx(2.0)
        assert result.df is None
        assert_nan_inference(
            {k: getattr(result, k) for k in ("se", "t_stat", "p_value", "conf_int")}
        )
        assert len(record) == 1 and record[0].filename == __file__
        assert reg.vcov_[1, 1] > 0
        se, record = caught(lambda: reg.get_se(1))
        assert np.isnan(se) and not record
        for call in (reg.get_all_inference, lambda: reg.get_inference_batch([0, 1]).values()):
            results, record = caught(call)
            assert all(np.isnan(r.se) for r in results)
            assert len(record) == 1 and record[0].filename == __file__
            assert "2 estimate(s)" in str(record[0].message)

    @pytest.mark.parametrize("noise", [3e-12, 1e-9])
    def test_a_constant_added_to_a_regressor_changes_nothing(self, noise):
        x, z = self.design()
        y = 1.0 + 2.0 * x + noise * z
        ses = []
        for shift in (0.0, 10.0):
            reg = LinearRegression().fit((x + shift)[:, None], y)
            ses.append(reg.get_se(1))
            assert np.isnan(caught(lambda: reg.get_inference(1))[0].se) == np.isnan(ses[-1])
        assert np.isnan(ses).all() if noise == 3e-12 else np.allclose(ses[0], ses[1], rtol=1e-3)

    def test_the_cutoff_follows_the_units_of_the_regressor(self):
        """A covariate near 1e14 has a tiny coefficient and SE, both genuine."""
        x, z = self.design()
        y = 1.0 + 2.0 * x + z
        plain = LinearRegression().fit(x[:, None], y).get_inference(1)
        for unit in (1e-14, 1e14):
            scaled, record = caught(
                lambda: LinearRegression().fit((x * unit)[:, None], y).get_inference(1)
            )
            assert not record
            assert scaled.se * unit == pytest.approx(plain.se, rel=1e-6)

    def test_nearly_constant_regressor_without_an_intercept(self):
        """Nothing else in the design absorbs its level, so its size sets the scale."""
        x, z = self.design()
        X = (100.0 + 1e-6 * x)[:, None]
        reg = LinearRegression(include_intercept=False).fit(X, X[:, 0] * 2.0 + 1e-6 * z)
        result, record = caught(lambda: reg.get_inference(0))
        assert not record and result.se > 0 and np.isfinite(result.p_value)

    def test_zero_by_construction_on_noisy_data(self):
        """Unit dummies in a fit clustered by unit; the treatment row is kept."""
        data = did_panel(make_panel(noise=1.0, cohorts=(0, 5), n=20))
        dummies = pd.get_dummies(data["unit"]).to_numpy(dtype=float)[:, 1:]
        effect = (data["treated"] * data["post"]).to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(data)), effect, data["post"], dummies])
        reg = LinearRegression(
            include_intercept=False, vcov_type="hc1", cluster_ids=data["unit"].to_numpy()
        ).fit(X, data["y"].to_numpy())
        results, record = caught(reg.get_all_inference)
        assert np.isfinite(results[1].p_value) and np.isfinite(results[1].se)
        assert any(np.isnan(r.se) for r in results[3:])
        assert len(record) == 1 and "zero by construction" in str(record[0].message)

    def test_undefined_df_keeps_the_se_and_warns_at_the_caller(self):
        x, z = self.design()
        w = np.r_[np.ones(100), np.zeros(100)]
        reg = LinearRegression(vcov_type="hc1", weights=w, weight_type="pweight")
        reg.fit(x[:, None], x + z)
        reg.n_clusters_ = 1  # one effective cluster: G - 1 is undefined
        with pytest.warns(UserWarning, match="at least 2 effective clusters") as record:
            result = reg.get_inference(1)
        assert result.se == reg.get_se(1) > 0 and np.isnan(result.p_value)
        assert [r.filename for r in record] == [__file__]

    def test_screen_off(self):
        x, _ = self.design()
        reg = LinearRegression().fit(x[:, None], 1.0 + 2.0 * x)
        with rounding_screen_off():
            result, record = caught(lambda: reg.get_inference(1))
            assert result.se == reg.get_se(1) > 0 and np.isfinite(result.p_value)
        assert not record


class TestSimulatePower:
    kwargs = {"n_simulations": 5, "seed": 1, "progress": False}

    def test_noiseless_replicates_are_failures(self):
        def noiseless(**_):
            return make_panel().rename(columns={"g": "first_treat", "y": "outcome"})

        for call in (dd.simulate_power, dd.simulate_mde, dd.simulate_sample_size):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with pytest.raises(RuntimeError, match="All simulations failed"):
                    call(dd.CallawaySantAnna(), data_generator=noiseless, **self.kwargs)

    def test_mixed_run_counts_only_the_withheld_replicates(self):
        panels = iter([make_panel(noise=s) for s in (1.0, 0.0, 1.0, 0.0, 1.0)])

        def generator(**_):
            return next(panels).rename(columns={"g": "first_treat", "y": "outcome"})

        with pytest.warns(UserWarning, match="2/5 simulations"):
            result = dd.simulate_power(
                dd.CallawaySantAnna(), data_generator=generator, **self.kwargs
            )
        assert result.n_simulation_failures == 2
        assert np.isfinite(result.mean_se)

    @pytest.mark.parametrize(
        "estimator",
        [
            DID(cluster="unit"),
            TWFE(),
            dd.StackedDiD(),
            DID(cluster="unit", **WILD),
            TWFE(cluster="unit", **WILD),
        ],
        ids=["did", "twfe", "stacked", "did-wild", "twfe-wild"],
    )
    def test_regression_estimators(self, estimator):
        """Withheld replicates are failures, not non-rejections."""

        def panels(noises):
            stream = iter(noises)

            def generator(**_):
                data = did_panel(make_panel(noise=next(stream), cohorts=(0, 5)))
                return data.rename(columns={"g": "first_treat", "y": "outcome"})

            return generator

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(RuntimeError, match="All simulations failed"):
                dd.simulate_power(estimator, data_generator=panels([0.0] * 5), **self.kwargs)
            result = dd.simulate_power(
                estimator, data_generator=panels([1.0, 0.0, 1.0, 0.0, 1.0]), **self.kwargs
            )
        assert result.n_simulation_failures == 2 and np.isfinite(result.mean_se)

    @pytest.mark.parametrize("name", ["simulate_power", "simulate_mde", "simulate_sample_size"])
    def test_an_extractor_takes_precedence_over_the_profile(self, name):
        """It scores its own statistic even when the headline SE is withheld."""
        seen = []

        def generator(**_):
            # Noise in the pre-periods 1 to 3 only: the headline ATT compares
            # noiseless periods, the pre-period horizons do not.
            data = make_panel(noise=1.0, cohorts=(0, 5), noiseless_periods=(4, 5, 6, 7, 8))
            return data.rename(columns={"g": "first_treat", "y": "outcome"})

        def horizon(results):
            table = results.aggregate("event_study")
            i = list(table.event_time).index(-3)
            assert np.isnan(results.p_value) and np.isfinite(table.p_value[i])
            seen.append(float(table.se[i]))
            return table.att[i], table.se[i], 0.0, (-10.0, 10.0)

        def refuses(_):
            raise ValueError("withheld")

        call = getattr(dd, name)
        estimator = dd.CallawaySantAnna()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            call(estimator, data_generator=generator, result_extractor=horizon, **self.kwargs)
            assert seen and min(seen) > 0.01
            with pytest.raises(RuntimeError, match="All simulations failed"):
                call(estimator, data_generator=generator, **self.kwargs)
            with pytest.raises(RuntimeError, match="All simulations failed"):
                call(estimator, result_extractor=refuses, **self.kwargs)

    def test_full_census_stays_a_non_rejection(self):
        def generator(**_):
            data = make_panel(noise=1.0).assign(w=1.0, fpc=60.0)
            return data.rename(columns={"g": "first_treat", "y": "outcome"})

        design = dd.SurveyDesign(weights="w", fpc="fpc")
        result = dd.simulate_power(
            dd.CallawaySantAnna(),
            data_generator=generator,
            estimator_kwargs={"survey_design": design},
            **self.kwargs,
        )
        assert result.power == 0 and result.n_simulation_failures == 0


def two_by_two(kind, noise=0.0, n=80):
    """Two periods, half the units treated in the second, half of each eligible."""
    rng = np.random.default_rng(0)
    rows = []
    for u in range(n):
        d, q, level, x = u % 2, (u // 2) % 2, rng.normal(0, 3), rng.normal()
        for post in (0, 1):
            y = 7.3 if kind == "constant" else 10.1 + level + 0.37 * post
            if kind == "effect" and d and q and post:
                y += 2.0
            rows.append((u, post, d, q, x, u % 20, y + noise * rng.normal()))
    return pd.DataFrame(rows, columns=["unit", "post", "d", "q", "x", "cl", "y"])


def block_panel(kind, noise=0.0, n=16, periods=6):
    """Four of 16 units treated from period 4."""
    rng = np.random.default_rng(0)
    rows = []
    for u in range(n):
        level = rng.normal(0, 3)
        for t in range(1, periods + 1):
            d = int(u < 4 and t >= 4)
            y = 7.3 if kind == "constant" else 10.1 + level + 0.37 * t
            y += 2.0 * d if kind == "effect" else 0.0
            rows.append((u, t, int(u < 4), d, y + noise * rng.normal()))
    return pd.DataFrame(rows, columns=["unit", "period", "tr", "d", "y"])


def synthetic(method, **config):
    est = dd.SyntheticDiD(variance_method=method, n_bootstrap=20, seed=1, **config)
    return lambda d, **kw: est.fit(
        d,
        outcome="y",
        treatment="tr",
        unit="unit",
        time="period",
        post_periods=[4, 5, 6],
        **kw,
    )


def trop(method, **config):
    grid = {"lambda_time_grid": [0.1], "lambda_unit_grid": [0.1], "lambda_nn_grid": [0.1]}
    est = dd.TROP(method=method, n_bootstrap=20, seed=1, tol=1e-10, **grid, **config)
    return lambda d, **kw: est.fit(d, "y", "d", "unit", "period", **kw)


def changes(method, panel):
    est = dd.ChangesInChanges(method=method, panel=panel, n_bootstrap=60, seed=1)
    names = {"outcome": "y", "treatment": "d", "time": "post"}
    return lambda d: est.fit(d, **names, **({"unit": "unit"} if panel else {}))


def ddd(method, covariates=None, **config):
    est = dd.TripleDifference(estimation_method=method, **config)
    names = {"outcome": "y", "group": "d", "partition": "q", "post": "post"}
    return lambda d, **kw: est.fit(d, **names, covariates=covariates, **kw)


# (panel, fit, {outcome: True if its standard error is genuine, False if withheld or 0})
ALL_WITHHELD = {"effect": False, "no_effect": False, "constant": False}
ONE_ATT = {
    "synthetic-placebo": (block_panel, synthetic("placebo"), ALL_WITHHELD),
    "synthetic-bootstrap": (block_panel, synthetic("bootstrap"), ALL_WITHHELD),
    "synthetic-jackknife": (block_panel, synthetic("jackknife"), ALL_WITHHELD),
    "trop-local": (block_panel, trop("local"), ALL_WITHHELD),
    "trop-global": (block_panel, trop("global"), ALL_WITHHELD),
    "ddd-cluster": (two_by_two, ddd("dr", cluster="cl"), ALL_WITHHELD),
    # Without unit effects the spread of the unit levels is sampling error.
    "ddd-reg": (
        two_by_two,
        ddd("reg", covariates=["x"]),
        {"effect": True, "no_effect": True, "constant": False},
    ),
    # Half the treated units gain, so their changes differ.
    "qdid": (
        two_by_two,
        changes("qdid", True),
        {"effect": True, "no_effect": False, "constant": False},
    ),
    "cic": (
        two_by_two,
        changes("cic", True),
        {"effect": True, "no_effect": True, "constant": False},
    ),
    "cic-rows": (
        two_by_two,
        changes("cic", False),
        {"effect": True, "no_effect": True, "constant": False},
    ),
}


@pytest.mark.parametrize("name", ONE_ATT)
class TestOneEffect:
    """Estimators whose fit reports one effect (and quantile effects)."""

    @pytest.mark.parametrize("kind", ["effect", "no_effect", "constant"])
    def test_noiseless(self, name, kind):
        panel, run, genuine = ONE_ATT[name]
        result, found = caught(lambda: run(panel(kind)))
        assert np.isfinite(result.att)
        if genuine[kind]:
            assert not found and result.se > 0.01 and np.isfinite(result.p_value)
            assert not result._headline_se_withheld
            return
        assert np.isnan(result.se) or result.se == 0
        assert np.all(np.isnan([result.t_stat, result.p_value, *result.conf_int]))
        assert len(found) == int(result._headline_se_withheld)
        if kind == "no_effect":
            assert found and found[0].filename == __file__
        if result._headline_se_withheld and hasattr(result, "bootstrap_distribution"):
            assert result.bootstrap_distribution is None

    @pytest.mark.parametrize("factor", [1e-6, 1.0, 1e6])
    def test_small_noise_is_kept(self, name, factor):
        if name.startswith("trop") and factor > 1:
            pytest.skip("TROP's lambda is per unit of the outcome: no weight is left")
        panel, run, _ = ONE_ATT[name]
        data = panel("no_effect", noise=1e-5)
        result, found = caught(lambda: run(data.assign(y=data["y"] * factor)))
        assert not found and result.se > 0 and np.isfinite(result.p_value)


class TestOneEffectDetails:
    def test_leave_one_out_estimates_stay_available(self):
        result, found = caught(lambda: synthetic("jackknife")(block_panel("effect")))
        assert found and np.isnan(result.se)
        np.testing.assert_allclose(result.get_loo_effects_df()["att_loo"], 2.0, atol=1e-10)

    @pytest.mark.parametrize("run", [synthetic("bootstrap"), trop("global")], ids=["sdid", "trop"])
    def test_a_huge_outcome_with_zero_weight_does_not_raise_the_cutoff(self, run):
        """The treated cells of a unit without weight. Its earlier outcomes are fitted by TROP."""
        data = block_panel("no_effect", noise=1.0)
        data["w"] = np.where(data["unit"] == 0, 0.0, 1.0)
        data.loc[(data["unit"] == 0) & (data["d"] == 1), "y"] = 1e13
        design = dd.SurveyDesign(weights="w")
        result, found = caught(lambda: run(data, survey_design=design))
        assert not found and np.isfinite(result.p_value)

    @pytest.mark.parametrize(
        "run",
        [*(synthetic(v) for v in ("placebo", "bootstrap", "jackknife")), trop("global")],
        ids=["placebo", "bootstrap", "jackknife", "trop"],
    )
    def test_a_control_with_zero_weight_is_part_of_the_fit(self, run):
        """Its size leaves residue in the fit: p-values near 0 on data without noise."""
        data = block_panel("no_effect")
        data["w"] = np.where(data["unit"] == 15, 0.0, 1.0)
        data.loc[data["unit"] == 15, "y"] += 1e12
        design = dd.SurveyDesign(weights="w")
        result, found = caught(lambda: run(data, survey_design=design))
        assert np.isnan(result.p_value) and len(found) == int(result._headline_se_withheld)

    @pytest.mark.parametrize("method", ["local", "global"])
    def test_trop_leaves_out_a_treated_unit_it_cannot_estimate(self, method):
        data = block_panel("no_effect", noise=1.0)
        data = data[(data["unit"] != 0) | (data["d"] == 1)]
        moved = data.assign(y=data["y"].where(data["unit"] != 0, 1e13))
        base, _ = caught(lambda: trop(method)(data))
        result, found = caught(lambda: trop(method)(moved))
        assert not found and (result.att, result.se) == (base.att, base.se)

    def test_a_huge_outcome_with_zero_weight_ddd(self):
        data = two_by_two("no_effect", noise=1.0)
        data["w"] = np.where(data["unit"] == 15, 0.0, 1.0)
        data.loc[data["unit"] == 15, "y"] = 1e13
        run, design = ddd("reg"), dd.SurveyDesign(weights="w")
        result, found = caught(lambda: run(data, survey_design=design))
        assert not found and np.isfinite(result.p_value)

    @pytest.mark.parametrize("factor", [1e-3, 0.1, 1.0, 1e3])
    def test_trop_local_tolerance_is_in_units_of_the_outcome(self, factor):
        """The same fit in other units needs a ``tol`` in those units."""
        data = block_panel("no_effect")
        data["y"] *= factor

        def run(tol):
            grids = {"lambda_unit_grid": [0.1 / factor], "lambda_nn_grid": [0.1 * factor]}
            est = dd.TROP(n_bootstrap=20, seed=1, tol=tol, lambda_time_grid=[0.1], **grids)
            return caught(lambda: est.fit(data, "y", "d", "unit", "period"))

        result, found = run(1e-12 * data["y"].abs().max())
        assert len(found) == 1 and np.isnan(result.p_value)
        if factor < 1:  # a known limit: the solver's error is above the cutoff
            result, found = run(1e-10)
            assert not found and result.se > 0

    def test_trop_local_has_no_tolerance_that_is_always_enough(self):
        """A known limit: what was enough for the panel above gives p = 0.02 here."""
        data = block_panel("no_effect")
        data.loc[data["unit"] < 4, "y"] += 8.0

        def run(tol):
            grids = {"lambda_unit_grid": [0.5], "lambda_nn_grid": [0.1]}
            est = dd.TROP(
                n_bootstrap=20, seed=1, max_iter=1000, tol=tol, lambda_time_grid=[1.0], **grids
            )
            return caught(lambda: est.fit(data, "y", "d", "unit", "period"))

        size = data["y"].abs().max()
        result, found = run(1e-12 * size)
        assert not found and result.se > 0
        result, found = run(1e-14 * size)
        assert len(found) == 1
        assert np.all(np.isnan([result.se, result.t_stat, result.p_value, *result.conf_int]))

    @pytest.mark.parametrize("method", ["local", "global"])
    def test_business_report_of_a_withheld_trop_fit(self, method):
        result, _ = caught(lambda: trop(method)(block_panel("effect")))
        report = dd.BusinessReport(result, alpha=0.10, auto_diagnostics=False).to_dict()
        text = " ".join(str(c) for c in report["caveats"])
        assert "bootstrap inference and stored no confidence interval" in text
        assert "analytical" not in text and "95%" not in text

    def test_screen_off(self):
        with rounding_screen_off():
            result, found = caught(lambda: ddd("dr", cluster="cl")(two_by_two("effect")))
        assert not found and 0 < result.se < 1e-12

    def test_band_leaves_out_the_withheld_quantiles(self):
        """A quantile without sampling error neither sets nor breaks the critical value."""
        rng = np.random.default_rng(0)
        draws, effects = rng.normal(size=(200, 4)), np.zeros(3)
        rows = [("overall", None), ("quantile", 1)]
        noisy = np.delete(draws, 2, axis=1)
        draws[:, 2] = 1e-15 * draws[:, 2]
        screen = RoundingScreen(1.0)
        se, ses, crit, _, _ = _bootstrap_inference(draws, effects, 200, "test", screen)
        alone = _bootstrap_inference(noisy, effects[:2], 200, "test", RoundingScreen(1.0))
        assert screen.withheld == rows[1:] and np.isnan(ses[1])
        assert (se, crit) == (alone[0], alone[2])
        np.testing.assert_array_equal(ses[[0, 2]], alone[1])
        # A withheld quantile with an IQR of 0 keeps the SD scale for the others.
        draws = np.zeros((100, 3))
        draws[:, 1], draws[7, 2] = np.repeat([-1.0, 1.0], 50), 1e-14
        _, ses, crit, _, _ = _bootstrap_inference(
            draws, np.zeros(2), 100, "test", RoundingScreen(1.0)
        )
        assert np.isnan(ses[1]) and crit * ses[0] == pytest.approx(1.0)
        nothing = _bootstrap_inference(1e-15 * noisy, effects[:2], 200, "test", RoundingScreen(1.0))
        assert np.isnan(nothing[0]) and np.all(np.isnan(nothing[1])) and np.isnan(nothing[2])

    def test_band_endpoints_use_the_scale_of_the_critical_value(self, monkeypatch):
        """With the SD instead, the band is 0.68 wide here and holds none of the draws."""
        signs = np.repeat([-1.0, 1.0], 50)
        residue = 1e-14 * np.repeat([-1.0, 1.0, 4.0], [45, 45, 10])
        draws = np.column_stack([signs, signs, residue])
        monkeypatch.setattr(
            "diff_diff.changes_in_changes._bootstrap_replicates", lambda *a, **k: draws
        )
        data = two_by_two("constant").sort_values(["post", "d"], ignore_index=True)
        data["y"] = np.tile(np.random.default_rng(0).normal(size=40), 4)  # every effect is 0
        est = dd.ChangesInChanges(method="qdid", n_bootstrap=100, quantiles=[0.4, 0.6])
        result, found = caught(lambda: est.fit(data, "y", "d", "post"))
        effects = result.quantile_effects
        assert len(found) == 1 and np.all(effects["qte"] == 0)
        np.testing.assert_array_equal(effects["se"], [np.std(signs, ddof=1), np.nan])
        ends = ["band_low", "band_high"]
        bands = result.uniform_bands()[ends].to_numpy()
        np.testing.assert_allclose(bands, [[-1.0, 1.0], [np.nan, np.nan]], rtol=1e-12)
        saved = pickle.loads(pickle.dumps(result))
        np.testing.assert_array_equal(saved.uniform_bands()[ends], bands)
        del saved.__dict__["_band_scale"]  # as saved before the scale was kept
        with pytest.warns(UserWarning, match="Fit again"):
            assert saved.uniform_bands()[ends].isna().all(axis=None)


def mixed_cohorts():
    """Cohort 4 and the controls without noise, cohort 6 with it."""
    data = make_panel(n=90)
    noisy = data["g"] == 6
    data.loc[noisy, "y"] += np.random.default_rng(1).normal(size=noisy.sum())
    return data


GROUP_TIME = {
    "efficient-all": (dd.EfficientDiD, {}, None),
    "efficient-post": (dd.EfficientDiD, {"pt_assumption": "post"}, None),
    "efficient-covariate": (dd.EfficientDiD, {}, ["x"]),
    "efficient-bootstrap": (dd.EfficientDiD, {"n_bootstrap": 60, "seed": 1}, None),
    "dml": (dd.DMLDiD, {"seed": 1}, ["x"]),
    "dml-bootstrap": (dd.DMLDiD, {"seed": 1, "n_bootstrap": 60}, ["x"]),
    "chained": (dd.ChainedDiD, {}, None),
    "chained-covariate": (dd.ChainedDiD, {}, ["x"]),
}


@pytest.mark.parametrize("name", GROUP_TIME)
class TestGroupTimeEstimators:
    @staticmethod
    def run(name, data):
        cls, config, covariates = GROUP_TIME[name]
        return caught(lambda: cls(**config).fit(data, **STAG, covariates=covariates))

    @staticmethod
    def levels(name):
        return ("event_study",) if name.startswith("chained") else ("event_study", "group")

    @pytest.mark.parametrize("kind", ["effect", "no_effect", "constant"])
    def test_noiseless(self, name, kind):
        result, found = self.run(name, make_panel(kind, n=90))
        assert result.att == pytest.approx(2.0 if kind == "effect" else 0.0, abs=1e-10)
        for row in [vars(result), *result.group_time_effects.values()]:
            assert np.isnan(row["se"]) or row["se"] == 0
            assert np.all(np.isnan([row["t_stat"], row["p_value"], *row["conf_int"]]))
        withheld = result._headline_se_withheld
        assert withheld == (kind != "constant") and len(found) == int(withheld)
        if withheld:
            assert found[0].filename == __file__ and "np." not in str(found[0].message)
        for level in self.levels(name):
            table, again = caught(lambda: result.aggregate(level))
            assert_table_withheld(table)
            assert len(again) == int(withheld)
        assert not caught(lambda: result.aggregate("simple"))[1]
        boot = getattr(result, "bootstrap_results", None)
        if boot is not None and withheld:
            assert np.isnan(boot.overall_att_se) and np.isnan(boot.overall_att_p_value)
            assert np.all(np.isnan(list(boot.group_time_ses.values())))
            assert np.all(np.isnan(list(boot.group_time_p_values.values())))
            assert boot.bootstrap_distribution is None

    def test_only_the_noiseless_cohort_is_withheld(self, name):
        if name.startswith("efficient") and name != "efficient-post":
            pytest.skip("under PT-All the noisy cohort is a comparison for the other one")
        data = mixed_cohorts()
        result, found = self.run(name, data)
        with rounding_screen_off():
            computed, none = self.run(name, data)
        assert len(found) == 1 and not none
        assert (result.att, result.se, result.p_value) == (
            computed.att,
            computed.se,
            computed.p_value,
        )
        for (g, t), row in result.group_time_effects.items():
            if g == 6 and not np.isnan(computed.group_time_effects[g, t]["p_value"]):
                assert row["se"] == computed.group_time_effects[g, t]["se"] > 0.01
            elif g == 4:
                assert np.isnan(row["p_value"])
        table, _ = caught(lambda: result.aggregate("event_study"))
        at = {e: i for i, e in enumerate(table.event_time)}
        assert np.isfinite(table.p_value[at[0]])  # both cohorts
        if 4 in at:
            assert np.isnan(table.se[at[4]]) and np.isnan(table.p_value[at[4]])  # cohort 4 alone

    @pytest.mark.parametrize("factor", [1e-6, 1.0, 1e6])
    def test_small_noise_is_kept(self, name, factor):
        data = make_panel("no_effect", noise=1e-5, n=90)
        result, found = self.run(name, data.assign(y=data["y"] * factor))
        assert not found and np.isfinite(result.p_value)
        for level in self.levels(name):
            assert not caught(lambda: result.aggregate(level))[1]

    def test_kit_without_the_scale(self, name):
        """Results saved by an earlier release are not checked."""
        result, _ = self.run(name, make_panel(n=90))
        del result._aggregation_kit.bookkeeping["outcome_scale"]
        assert not caught(lambda: result.aggregate("event_study"))[1]


class TestGroupTimeDetails:
    def test_an_outcome_outside_every_comparison_does_not_count(self):
        """One observation of a control forms no pair; PT-Post does not use period 1."""
        noisy = make_panel("no_effect", noise=1.0, n=90)
        lone = (noisy["unit"] == 0) & (noisy["period"] > 1)
        first = noisy["period"] == 1
        for est, data, row in (
            (dd.ChainedDiD(), noisy[~lone], (noisy["unit"] == 0) & first),
            (dd.EfficientDiD(pt_assumption="post"), noisy, first),
        ):
            moved = data.assign(y=data["y"].where(~row[data.index], 1e13))
            base, _ = caught(lambda: est.fit(data, **STAG))
            result, found = caught(lambda: est.fit(moved, **STAG))
            assert not found and (result.att, result.se) == (base.att, base.se)

    def test_chained_covariances_drop_the_withheld_rows(self):
        result, _ = TestGroupTimeEstimators.run("chained", mixed_cohorts())
        nan = np.array([np.isnan(c["p_value"]) for c in result.group_time_effects.values()])
        cohort_4 = np.array([g == 4 for g, _ in result.vcov_index])
        reference = np.array([key in ((4, 3), (6, 5)) for key in result.vcov_index])
        assert np.all(np.isnan(result.vcov[cohort_4 & ~reference]))
        assert np.all(np.isfinite(result.vcov[np.ix_(~nan, ~nan)]))
        table, _ = caught(lambda: result.aggregate("event_study"))
        assert table.vcov.shape == (len(table.vcov_index),) * 2
        assert np.all(np.isfinite(table.vcov)) and 4 not in table.vcov_index

    @pytest.mark.parametrize("n_bootstrap", [0, 60])
    def test_bad_control_is_judged_by_its_own_size(self, n_bootstrap):
        class LeastSquares:
            """Accepts collinear regressors, as an exactly explained bad control needs."""

            def get_params(self, deep=True):
                return {}

            def fit(self, X, y):
                self.coef = np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0]
                return self

            def predict(self, X):
                return np.c_[np.ones(len(X)), X] @ self.coef

        data = make_panel(noise=1.0, n=90)
        data["bad"] = 100 + np.sin(data["unit"]) + 0.2 * data["period"]
        est = dd.DMLDiD(seed=1, outcome_learner=LeastSquares(), n_bootstrap=n_bootstrap)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            result = est.fit(data, **STAG, covariates=["x"], bad_control="bad")
        found = [w for w in record if "at the rounding level of the bad control" in str(w.message)]
        table = result.bad_control_summary()
        assert len(found) == 1 and np.isfinite(result.p_value)
        assert np.all(np.isfinite(table["att_x"]))
        assert table[["se_x", "t_stat", "p_value", "conf_int_lower"]].isna().all().all()


class TestHausmanPretest:
    @staticmethod
    def run(data):
        return caught(lambda: dd.EfficientDiD.hausman_pretest(data, **STAG))

    @pytest.mark.parametrize("factor", [1e-6, 0.1, 1.0])
    def test_noiseless(self, factor):
        """Reported H = 40 and p = 1e-7 before, on y = 0.1 * (unit + period / 2 + 2 * D)."""
        data = make_panel()
        effect = 2.0 * ((data["g"] > 0) & (data["period"] >= data["g"]))
        data["y"] = factor * (data["unit"] + 0.5 * data["period"] + effect)
        result, found = self.run(data)
        # On whole numbers (factor 1) the difference is exactly 0 and there is no residue.
        assert len(found) == int(factor != 1.0)
        assert all("Hausman" in str(w.message) for w in found)
        assert np.isnan(result.statistic) and np.isnan(result.p_value) and not result.reject
        assert result.recommendation == "inconclusive"
        if found:
            assert result.cohorts_compared == ()

    def test_reports_only_what_is_still_tested(self):
        """At this level the first horizons differ by rounding only; the rest is cohort 4."""
        data = make_panel(noise=1.0, n=90)
        result, found = self.run(data.assign(y=data["y"] + 2e11))
        assert len(found) == 1 and "The test uses the other event times" in str(found[0].message)
        assert list(result.gt_details["relative_period"]) == [3, 4]
        assert result.cohorts_compared == (4.0,)

    @staticmethod
    def with_influence(monkeypatch, differences, estimates):
        """The pretest on given PT-Post minus PT-All contrasts and their influence functions."""
        real = dd.EfficientDiD.fit

        def fit(self, *args, **kwargs):
            result = real(self, *args, **kwargs)
            post = self.pt_assumption == "post"
            for (g, t), row in result.group_time_effects.items():
                at = t - g if g == 4 else None
                scores = result.influence_functions[g, t] * 0.0
                used = post and at is not None and 0 <= at < len(estimates)
                row["effect"] = estimates[at] if used else 0.0
                if used:
                    scores[: len(differences)] = differences[:, at]
                result.influence_functions[g, t] = scores
            return result

        monkeypatch.setattr(dd.EfficientDiD, "fit", fit)

    def test_an_exact_coincidence_is_left_out_quietly(self, monkeypatch):
        data = make_panel(noise=1.0, n=90)
        data = data[data["g"] != 6]
        scores = np.zeros((40, 4))
        scores[:20, 1], scores[20:, 1] = 1.0, -1.0
        self.with_influence(monkeypatch, scores, [0.0, 0.05, 0.0, 0.0])
        result, found = self.run(data)
        assert not found and np.isfinite(result.p_value) and result.df == 1
        assert list(result.gt_details["relative_period"]) == [1]
        assert result.cohorts_compared == (4.0,)

    def test_what_is_left_can_be_untestable(self, monkeypatch):
        """Dropping one horizon can push the variance of another below the rank rule."""
        data = make_panel(noise=1.0, n=90)
        data = data[data["g"] != 6]
        cutoff = 1e-12 * data["y"].abs().max()
        n = data["unit"].nunique()
        scores = np.zeros((40, 4))
        # In units of the cutoff: variances 2, (1.2e-5)^2 and (1e-5)^2, the last two collinear.
        pair = np.array([1.0, -1.0]) * n * cutoff / np.sqrt(2)
        scores[:2, 0] = np.sqrt(2) * pair
        scores[2:4, 1], scores[2:4, 2] = 1.2e-5 * pair, 1e-5 * pair
        self.with_influence(monkeypatch, scores, [0.0, 1.125 * cutoff, 0.9375 * cutoff, 0.0])
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            result = dd.EfficientDiD.hausman_pretest(data, **STAG)
        assert np.isnan(result.p_value) and result.recommendation == "inconclusive"
        assert any("cannot assess it" in str(w.message) for w in record)

    def test_noisy_data_is_unchanged(self):
        result, found = self.run(make_panel(noise=1.0))
        assert not found and np.isfinite(result.p_value)

    def test_a_material_contrast_without_variance_stays_inconclusive(self):
        """PT-All is off by a trend, and nothing varies: not something to leave out."""
        data = make_panel()
        data["y"] += 0.5 * data["period"] * (data["g"] > 0)
        with pytest.warns(UserWarning, match="cannot assess it"):
            result = dd.EfficientDiD.hausman_pretest(data, **STAG)
        assert result.recommendation == "inconclusive" and np.isnan(result.p_value)


# --- ImputationDiD, TwoStageDiD, SpilloverDiD ---------------------------------------


def with_design(data):
    """A weight constant within units and two strata."""
    weight = 1 + np.random.default_rng(5).random(data["unit"].max() + 1)
    return data.assign(w=weight[data["unit"]], stratum=data["unit"] // 3 % 2)


BY_WEIGHT = dd.SurveyDesign(weights="w", strata="stratum", psu="unit")
IMPUTED = {
    "plain": ({}, {}),
    "leads": ({"pretrends": True}, {}),
    "covariate": ({"pretrends": True}, {"covariates": ["x"]}),
    "bootstrap": ({"pretrends": True, "n_bootstrap": 60, "seed": 1}, {}),
    "survey": ({"pretrends": True}, {"survey_design": BY_WEIGHT}),
}


@pytest.mark.parametrize("name", IMPUTED)
@pytest.mark.parametrize("cls", [dd.ImputationDiD, dd.TwoStageDiD])
class TestImputationEstimators:
    @staticmethod
    def run(cls, name, data):
        config, fit_kwargs = IMPUTED[name]
        return caught(lambda: cls(**config).fit(with_design(data), **STAG, **fit_kwargs))

    @pytest.mark.parametrize("kind", ["effect", "no_effect", "constant"])
    @pytest.mark.parametrize("missing, unit", [(0.0, 1.0), (0.2, 1.0), (0.2, 1e-6)])
    def test_noiseless(self, cls, name, kind, missing, unit):
        data = make_panel(kind)
        data = data[np.random.default_rng(2).random(len(data)) >= missing]
        result, found = self.run(cls, name, data.assign(y=data["y"] * unit))
        assert result.att == pytest.approx(2.0 * unit * (kind == "effect"), abs=1e-10 * unit)
        assert np.isnan(result.se) or result.se == 0
        assert np.all(np.isnan([result.t_stat, result.p_value, *result.conf_int]))
        assert result._headline_se_withheld == np.isnan(result.se) or name == "bootstrap"
        assert len(found) == 1 or (kind == "constant" and not found)
        assert all(w.filename == __file__ for w in found)
        for level in ("event_study", "group"):
            table, again = caught(lambda: result.aggregate(level))
            assert_table_withheld(table)
            # A bootstrapped fit has judged its rows; the others are judged here
            assert len(again) <= (name != "bootstrap")
            assert again or kind == "constant" or name == "bootstrap"
        assert not caught(lambda: result.aggregate("simple"))[1]
        if name == "bootstrap":
            boot = result.bootstrap_results
            assert np.isnan(boot.overall_att_se) and boot.bootstrap_distribution is None
            for rows in (boot.event_study_p_values, boot.group_p_values, boot.group_ses):
                assert np.all(np.isnan(list(rows.values())))

    def test_only_the_noiseless_rows_are_withheld(self, cls, name):
        """Noise only in the treated periods of cohort 6."""
        if name == "covariate":
            pytest.skip("the covariate of the treated rows is part of every imputed effect")
        data = make_panel()
        noisy = (data["g"] == 6) & (data["period"] >= 6)
        data.loc[noisy, "y"] += np.random.default_rng(1).normal(size=noisy.sum())
        result, _ = self.run(cls, name, data)
        with rounding_screen_off():
            computed, none = self.run(cls, name, data)
        assert not none
        assert (result.att, result.se, result.p_value) == (
            computed.att,
            computed.se,
            computed.p_value,
        )
        assert result.se > 0.01 and not result._headline_se_withheld
        groups = result.aggregate("group")
        assert np.isnan(groups.p_value[0]) and groups.se[1] > 0.01
        events = result.aggregate("event_study")
        at = {e: i for i, e in enumerate(events.event_time)}
        for e in (0, 1, 2):  # both cohorts
            assert events.se[at[e]] > 0.01
        assert np.isnan(events.se[at[3]]) and np.isnan(events.se[at[4]])  # cohort 4 alone
        if events.vcov is not None:
            assert set(events.vcov_index) == {0, 1, 2}

    @pytest.mark.parametrize("factor", [1e-6, 1.0, 1e6])
    def test_small_noise_is_kept(self, cls, name, factor):
        data = make_panel("no_effect", noise=1e-5)
        result, found = self.run(cls, name, data)
        scaled, more = self.run(cls, name, data.assign(y=data["y"] * factor))
        assert not found and not more
        assert scaled.att / factor == pytest.approx(result.att, abs=1e-6 * result.se)
        assert scaled.p_value == pytest.approx(result.p_value, abs=1e-6)
        for level in ("event_study", "group"):
            table, again = caught(lambda: scaled.aggregate(level))
            assert not again and np.isfinite(table.p_value).sum() >= 2


class TestImputationDetails:
    def test_leads_are_judged_by_the_untreated_outcomes(self):
        """A huge treated outcome withholds the effects but not the leads."""
        data = make_panel("no_effect", noise=1.0)
        data.loc[(data["g"] == 4) & (data["period"] == 8), "y"] = 1e15
        result, _ = fit(dd.ImputationDiD(pretrends=True), data)
        table, found = caught(lambda: result.aggregate("event_study"))
        p = dict(zip(table.event_time, table.p_value))
        assert np.isfinite([p[-5], p[-4], p[-3], p[-2]]).all() and np.isnan(p[0])
        assert len(found) == 1 and "event time 0" in str(found[0].message)
        assert np.isfinite(result.pretrend_test()["p_value"])

    @pytest.mark.parametrize("cls", [dd.ImputationDiD, dd.TwoStageDiD])
    def test_unused_outcomes_do_not_raise_the_cutoff(self, cls):
        """Of a unit that is always treated, and of one with weight zero."""
        data = with_design(make_panel("no_effect", noise=1.0))
        extra = data[data["unit"] < 2].assign(y=1e15)
        extra["unit"] += 1000
        extra["g"] = extra["unit"].map({1000: 1, 1001: 0})
        extra["w"] = extra["unit"].map({1000: 1.0, 1001: 0.0})
        both = pd.concat([data, extra], ignore_index=True)
        design = dd.SurveyDesign(weights="w")
        result, found = fit(cls(), both, survey_design=design)
        assert np.isfinite(result.p_value) and not found

    @pytest.mark.parametrize("cls", [dd.ImputationDiD, dd.TwoStageDiD])
    def test_pickle_and_screen_off(self, cls):
        result, _ = fit(cls(), make_panel())
        again = pickle.loads(pickle.dumps(result))
        assert again._headline_se_withheld
        assert_table_withheld(again.aggregate("group"))
        with rounding_screen_off():
            computed, found = fit(cls(), make_panel())
        assert computed.se > 0 and np.isfinite(computed.p_value) and not found
        assert_table_withheld(computed.aggregate("group"))  # after the block

    @pytest.mark.parametrize("cls", [dd.ImputationDiD, dd.TwoStageDiD])
    def test_long_chain_of_short_histories(self, cls):
        """Units seen for four periods each: a stop at 1e-10 leaves an SE far above the cutoff."""
        rng = np.random.default_rng(0)
        unit, step = np.repeat(np.arange(200), 4), np.tile(np.arange(4), 200)
        period = unit % 27 + step
        first = rng.choice([0, 10, 20], 200)[unit]
        first = np.where(period - step >= first, 0, first)
        y = rng.normal(size=200)[unit] + rng.normal(size=30)[period]
        y = y + 2.0 * ((first > 0) & (period >= first))
        data = pd.DataFrame({"unit": unit, "period": period, "g": first, "y": y * 1e-3})
        result, found = fit(cls(), data)
        assert result.att == pytest.approx(2e-3, abs=1e-12)
        assert np.isnan(result.p_value) and found


def spillover_panel(kind="effect", noise=0.0, n=90, periods=8):
    """A third treated from period 4, a third within 60 km of them, a third far away."""
    rng = np.random.default_rng(3)
    unit, period = np.repeat(np.arange(n), periods), np.tile(np.arange(1, periods + 1), n)
    where = unit % 3
    treated, near = where == 0, where == 1
    y = 10.1 + rng.normal(0, 3, n)[unit] + 0.37 * period if kind != "constant" else 7.3 + 0 * unit
    if kind == "effect":
        y = y + (period >= 4) * (2.0 * treated + 1.0 * near)
    lat = 40 + 0.001 * unit + np.select([treated, near], [0, 0.2 + 0.02 * (unit % 7)], 5.0)
    return with_design(
        pd.DataFrame(
            {
                "unit": unit,
                "period": period,
                "g": np.where(treated, 4, 0),
                "y": y + noise * rng.normal(size=len(unit)),
                "lat": lat,
                "lon": -90 + 0.001 * unit,
            }
        )
    )


SPILLOVER = {
    "static": ({}, {}),
    "hc1": ({"cluster": False}, {}),
    "events": ({"event_study": True}, {}),
    "conley": ({"vcov_type": "conley", "conley_cutoff_km": 50.0, "conley_lag_cutoff": 0}, {}),
    "survey": ({"event_study": True}, {"survey_design": BY_WEIGHT}),
}


@pytest.mark.parametrize("name", SPILLOVER)
class TestSpillover:
    @staticmethod
    def run(name, data):
        config, fit_kwargs = SPILLOVER[name]
        model = dd.SpilloverDiD(
            rings=[0, 60], conley_coords=("lat", "lon"), conley_metric="haversine", **config
        )
        return caught(lambda: model.fit(data, **STAG, **fit_kwargs))

    @staticmethod
    def tables(result):
        return [t for t in (result.spillover_effects, result.att_dynamic) if t is not None]

    @pytest.mark.parametrize("kind", ["effect", "no_effect", "constant"])
    @pytest.mark.parametrize("unit", [1.0, 1e-6])
    def test_noiseless(self, name, kind, unit):
        data = spillover_panel(kind)
        result, found = self.run(name, data.assign(y=data["y"] * unit))
        assert result.att == pytest.approx(2.0 * unit * (kind == "effect"), abs=1e-10 * unit)
        assert np.isnan(result.se) or result.se == 0
        assert np.all(np.isnan([result.t_stat, result.p_value, *result.conf_int]))
        for table in self.tables(result):
            assert table["p_value"].isna().all()
            assert table["se"].isna().sum() + (table["se"] == 0).sum() == len(table)
        for row in (result.event_study_effects or {}).values():
            assert np.isnan(row["p_value"])
        assert len(found) == 1 or (kind == "constant" and not found)
        if kind != "constant":
            assert result._headline_se_withheld and found[0].filename == __file__
            if result.event_study_effects is None:  # otherwise not among the first five
                assert "the spillover effect in ring" in str(found[0].message)

    def test_only_the_noiseless_series_is_withheld(self, name):
        """Noise only near the treated units, after treatment: the ring keeps its inference."""
        data = spillover_panel()
        noisy = (data["unit"] % 3 == 1) & (data["period"] >= 4)
        data.loc[noisy, "y"] += np.random.default_rng(1).normal(size=noisy.sum())
        result, found = self.run(name, data)
        with rounding_screen_off():
            computed, none = self.run(name, data)
        assert len(found) == 1 and not none
        assert result.att == computed.att and np.isnan(result.se) and result._headline_se_withheld
        rings = result.spillover_effects
        after = rings[computed.spillover_effects["se"] > 0.01]
        assert len(after) and np.isfinite(after["p_value"]).all()

    @pytest.mark.parametrize("factor", [1e-6, 1.0, 1e6])
    def test_small_noise_is_kept(self, name, factor):
        data = spillover_panel("no_effect", noise=1e-5)
        result, found = self.run(name, data)
        scaled, more = self.run(name, data.assign(y=data["y"] * factor))
        assert not found and not more
        assert scaled.p_value == pytest.approx(result.p_value, abs=1e-6)


@pytest.mark.parametrize("name", ["events", "survey"])
@pytest.mark.parametrize("unit", [1.0, 1e6])
def test_spillover_average_whose_event_times_cancel(name, unit):
    """Opposite shocks in the two event times: only the average has no variance. A slight
    imbalance gives it a small one, which a sum over the covariance matrix cannot resolve."""
    data = spillover_panel(periods=5)
    treated = (data["unit"] % 3 == 0).to_numpy()
    shock = np.random.default_rng(0).normal(size=90)[data["unit"]] * treated
    later = (data["period"] == 5).to_numpy()

    def fit(imbalance):
        y = data["y"] + shock * ((data["period"] == 4) * 1.0 - later * (1 - imbalance))
        return TestSpillover.run(name, data.assign(y=y * unit))

    result, found = fit(0.0)
    assert result.att == pytest.approx(2.0 * unit)
    assert np.isnan([result.se, result.t_stat, result.p_value]).all()
    assert "the overall ATT" in str(found[0].message)
    rows = [result.event_study_effects[k] for k in (0, 1)]
    assert all(row["se"] > 0.1 * unit and np.isfinite(row["p_value"]) for row in rows)

    reference = fit(1e-2)[0].se / 1e-2
    for imbalance in (1e-5, 2.2e-7, 1e-9):
        result, _ = fit(imbalance)
        assert result.se / imbalance == pytest.approx(reference, rel=1e-2 + 1e-14 / imbalance)
        assert np.isfinite(result.p_value)


def test_spillover_average_adds_no_conley_warning():
    """The scores of the average are a combination of the others, so a matrix with both is
    singular; only the coefficients' own block is checked for negative eigenvalues."""
    data = spillover_panel(n=24, periods=5, noise=1.0)
    model = dd.SpilloverDiD(
        rings=[0, 60],
        conley_coords=("lat", "lon"),
        conley_metric="haversine",
        vcov_type="conley",
        conley_cutoff_km=0.001,
        conley_lag_cutoff=0,
        event_study=True,
    )
    for unit in (1.0, 1e2, 1e4, 1e6):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*negative eigenvalue")
            result = model.fit(data.assign(y=data["y"] * unit), **STAG)
        assert result.se > 0
