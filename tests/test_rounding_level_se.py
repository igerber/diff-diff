"""Inference is withheld when a standard error is only float64 rounding residue.

REGISTRY.md, "Numerical conventions (all estimators)": a positive SE at or below
1e-12 of the outcome's largest magnitude becomes NaN with every other inference
field, the point estimate is kept, and one warning names the rows.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from diff_diff.bootstrap_utils import (
    compute_effect_bootstrap_stats,
    compute_effect_bootstrap_stats_batch,
)
from diff_diff.staggered_jackknife import _override_rows
from diff_diff.staggered_results import drop_withheld_horizons
from diff_diff.utils import (
    ROUNDING_SE_RTOL,
    RoundingScreen,
    outcome_scale,
    rounding_screen_off,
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
    @pytest.mark.parametrize("estimator", [dd.CallawaySantAnna, dd.TripleDifference])
    def test_universal_base_bootstrap_on_noisy_data(self, estimator):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            results = estimator(base_period="universal", n_bootstrap=60, seed=1).fit(
                make_panel(noise=1.0),
                **STAG,
                **({"partition": "q"} if estimator is dd.TripleDifference else {}),
            )
            surface = results.aggregate("event_study")
        messages = [str(w.message) for w in record]
        assert not any(TEXT in m for m in messages)
        # The reference rows' zero draws keep their own warning. Staggered
        # TripleDifference stores no reference cells.
        zero_draws = any("had non-finite or zero bootstrap SE" in m for m in messages)
        assert zero_draws == (estimator is dd.CallawaySantAnna)
        assert np.isfinite(results.p_value)
        assert np.isfinite(surface.p_value).sum() >= len(surface.p_value) - 1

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
            data[f"r{r}"] = 1.1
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
    def diagnose(data, **kwargs):
        name = "CallawaySantAnna"
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            diagnosis = dd.diagnose_design(
                data,
                outcome="y",
                unit="unit",
                time="period",
                estimators=[dd.CallawaySantAnna(base_period="universal")],
                n_simulations=100,
                seed=1,
                progress=False,
                event_study=True,
                **kwargs,
            )
        assert len([w for w in record if TEXT in str(w.message)]) == 1
        return diagnosis.event_study_results[name]

    def test_planned_power_leaves_out_a_withheld_lead(self):
        """Declared units: an exact two-period season makes lead -3 noiseless."""
        rng = np.random.default_rng(0)
        level, season = rng.normal(0, 2, 80), rng.normal(0, 1, (80, 2))
        shock = np.cumsum(rng.normal(0, 0.01, 49))
        rows = [
            (u, t, 20 + level[u] + 0.1 * t + season[u, t % 2] + (u < 20) * shock[t])
            for u in range(80)
            for t in range(1, 49)
        ]
        data = pd.DataFrame(rows, columns=["unit", "period", "y"])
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
