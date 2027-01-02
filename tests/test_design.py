"""Behavioural tests for diff_diff.design (diagnose_design)."""

import copy
import dataclasses
import itertools
import json
import math
import pickle
import re
import types
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    DESIGN_LOCK_SCHEMA_VERSION,
    CallawaySantAnna,
    DesignDiagnosisResults,
    DesignLock,
    DesignReconciliationResults,
    Diagnostic,
    DifferenceInDifferences,
    EfficientDiD,
    ImputationDiD,
    StackedDiD,
    SunAbraham,
    SyntheticDiD,
    TwoStageDiD,
    TwoWayFixedEffects,
    diagnose_design,
)
from diff_diff.design import (
    _CELL_FIELDS,
    _DECLARED_LOCK_FIELDS,
    _OPTIONAL_LOCK_FIELDS,
    _data_fingerprint,
    _dates_check_cause,
    _encode_cell,
    _failed_cell,
    _fmt_range,
    _is_choice,
    _is_noiseless,
    _json_value,
    _labels_from_zero,
    _lock_digest,
    _make_placebo_generator,
    _numeric_calendar,
    _outcome_as_float,
    _range_line,
    _rate_range,
    _recent_gap,
    _size_bound,
    _size_controlled,
    _units_check_cause,
)
from diff_diff.power import SimulationPowerResults

POWER_COLUMNS = list(
    SimulationPowerResults(
        power=0.5,
        power_se=0.1,
        power_ci=(0.3, 0.7),
        rejection_rate=0.5,
        mean_estimate=0.0,
        std_estimate=1.0,
        mean_se=1.0,
        coverage=0.9,
        n_simulations=10,
        effect_sizes=[0.0],
        powers=[0.5],
        true_effect=0.0,
        alpha=0.05,
        estimator_name="X",
    )
    .to_dict()
    .keys()
)


def make_panel(n_units=20, n_periods=8, noise=1.0, seed=0, first_period=1):
    """Additive unit and period effects plus iid noise."""
    rng = np.random.default_rng(seed)
    unit_fe = rng.normal(size=n_units)
    time_fe = np.linspace(0.0, 1.0, n_periods)
    y = unit_fe[:, None] + time_fe[None, :] + noise * rng.normal(size=(n_units, n_periods))
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n_units), n_periods),
            "period": np.tile(np.arange(first_period, first_period + n_periods), n_units),
            "y": y.ravel(),
        }
    )


def run(panel, estimators, **kwargs):
    kwargs.setdefault("cohort_periods", [6])
    if "n_treated" not in kwargs:
        kwargs.setdefault("treatment_fraction", 0.5)
    kwargs.setdefault("n_simulations", 20)
    kwargs.setdefault("seed", 11)
    kwargs.setdefault("progress", False)
    return diagnose_design(panel, "y", "unit", "period", estimators, **kwargs)


def estimates(result, label, cell=0):
    return np.array([r["estimate"] for r in result.power_results[label][cell].simulation_results])


ALL_EIGHT = [
    DifferenceInDifferences,
    TwoWayFixedEffects,
    CallawaySantAnna,
    SunAbraham,
    ImputationDiD,
    TwoStageDiD,
    StackedDiD,
    EfficientDiD,
]
STAGGERED_SIX = ALL_EIGHT[2:]


class TestRecovery:
    def test_all_eight_recover_injected_effect_common_timing(self):
        panel = make_panel(n_units=24, n_periods=8, noise=1e-3, seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run(panel, [cls() for cls in ALL_EIGHT], effect_sizes=[2.0], n_simulations=4)
        assert list(result.power_results) == [cls.__name__ for cls in ALL_EIGHT]
        for label, cells in result.power_results.items():
            assert cells[0].n_simulations == 4, label
            assert abs(cells[0].mean_estimate) < 1e-2, label
            assert abs(cells[1].mean_estimate - 2.0) < 1e-2, label
            assert abs(cells[1].bias) < 1e-2, label

    def test_staggered_six_recover_injected_effect(self):
        panel = make_panel(n_units=30, n_periods=9, noise=1e-3, seed=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run(
                panel,
                [cls() for cls in STAGGERED_SIX],
                cohort_periods=[5, 7],
                n_treated=14,
                effect_sizes=[1.5],
                n_simulations=4,
            )
        for label, cells in result.power_results.items():
            assert cells[1].n_simulations == 4, label
            assert abs(cells[1].mean_estimate - 1.5) < 1e-2, label

    def test_negative_effect_shifts_estimates_down(self):
        panel = make_panel(seed=3)
        result = run(panel, [DifferenceInDifferences()], effect_sizes=[-0.7])
        shift = estimates(result, "DifferenceInDifferences", 1) - estimates(
            result, "DifferenceInDifferences", 0
        )
        np.testing.assert_allclose(shift, -0.7, atol=1e-10)


class TestPlaceboDraws:
    def test_seed_reproducible(self):
        panel = make_panel(seed=4)
        first = run(panel, [DifferenceInDifferences(), CallawaySantAnna()], effect_sizes=[0.5])
        second = run(panel, [DifferenceInDifferences(), CallawaySantAnna()], effect_sizes=[0.5])
        pd.testing.assert_frame_equal(first.to_dataframe(), second.to_dataframe())
        assert first.seed == 11

    def test_seed_none_is_resolved_and_shared_across_estimators(self):
        panel = make_panel(seed=5)
        result = run(
            panel,
            {"a": DifferenceInDifferences(), "b": DifferenceInDifferences(cluster="unit")},
            seed=None,
        )
        assert isinstance(result.seed, int)
        # Same placebo draws for both labels: identical point estimates.
        np.testing.assert_allclose(estimates(result, "a"), estimates(result, "b"), atol=1e-12)
        again = run(
            panel,
            {"a": DifferenceInDifferences(), "b": DifferenceInDifferences(cluster="unit")},
            seed=result.seed,
        )
        np.testing.assert_allclose(estimates(result, "a"), estimates(again, "a"), atol=1e-12)

    def test_same_draws_across_effect_sizes(self):
        panel = make_panel(seed=6)
        result = run(panel, [DifferenceInDifferences()], effect_sizes=[0.25, 1.0])
        base = estimates(result, "DifferenceInDifferences", 0)
        np.testing.assert_allclose(
            estimates(result, "DifferenceInDifferences", 1) - base, 0.25, atol=1e-10
        )
        np.testing.assert_allclose(
            estimates(result, "DifferenceInDifferences", 2) - base, 1.0, atol=1e-10
        )

    def test_row_order_invariant(self):
        panel = make_panel(seed=7)
        shuffled = panel.sample(frac=1.0, random_state=0).reset_index(drop=True)
        first = run(panel, [TwoWayFixedEffects()])
        second = run(shuffled, [TwoWayFixedEffects()])
        np.testing.assert_allclose(
            estimates(first, "TwoWayFixedEffects"),
            estimates(second, "TwoWayFixedEffects"),
            atol=1e-10,
        )
        assert first.data_sha256 == second.data_sha256

    def test_fixed_panel_matches_exact_enumeration(self):
        """N=6, one date, no resampling: 20 possible assignments, all enumerable."""
        panel = make_panel(n_units=6, n_periods=6, noise=1.0, seed=8)
        estimator = DifferenceInDifferences(vcov_type="classical")
        enumerated = {}
        for treated in itertools.combinations(range(6), 3):
            frame = panel.copy()
            frame["g"] = frame["unit"].isin(treated).astype(int)
            frame["p"] = (frame["period"] >= 4).astype(int)
            fit = DifferenceInDifferences(vcov_type="classical").fit(
                frame, outcome="y", treatment="g", post="p"
            )
            enumerated[round(float(fit.att), 10)] = bool(fit.p_value < 0.05)
        exact_rate = float(np.mean(list(enumerated.values())))
        result = run(
            panel,
            [estimator],
            cohort_periods=[4],
            n_treated=3,
            resample_units=False,
            n_simulations=400,
        )
        cell = result.power_results["DifferenceInDifferences"][0]
        drawn = {round(float(e), 10) for e in estimates(result, "DifferenceInDifferences")}
        assert drawn <= set(enumerated)
        assert len(drawn) > 10
        rate_from_draws = np.mean(
            [enumerated[round(float(e), 10)] for e in estimates(result, "DifferenceInDifferences")]
        )
        assert cell.rejection_rate == pytest.approx(rate_from_draws)
        assert abs(cell.rejection_rate - exact_rate) < 0.1


class TestPlaceboGenerator:
    def test_resampled_duplicates_are_distinct_units(self):
        panel = make_panel(n_units=10, n_periods=6, seed=9)
        generator = _make_placebo_generator(panel, "y", "unit", "period", 4, [4], True)
        frame = generator(treatment_effect=0.0, seed=3)
        assert len(frame) == len(panel)
        assert not frame.duplicated(["unit", "period"]).any()
        assert frame["unit"].nunique() == 10
        # With replacement, some original series repeat.
        first_period = frame[frame["period"] == 1]["y"].round(12)
        assert first_period.nunique() < 10

    def test_common_timing_columns(self):
        panel = make_panel(n_units=10, n_periods=6, seed=10)
        generator = _make_placebo_generator(panel, "y", "unit", "period", 4, [4], False)
        null = generator(treatment_effect=0.0, seed=5)
        shifted = generator(treatment_effect=2.0, seed=5)
        by_unit = null.groupby("unit")["_placebo_treated"].agg(["min", "max"])
        assert (by_unit["min"] == by_unit["max"]).all()  # time-invariant group indicator
        assert by_unit["max"].sum() == 4
        np.testing.assert_array_equal(null["_placebo_post"], (null["period"] >= 4).astype(int))
        active = (null["_placebo_treated"] == 1) & (null["_placebo_post"] == 1)
        np.testing.assert_allclose((shifted["y"] - null["y"])[active], 2.0)
        np.testing.assert_allclose((shifted["y"] - null["y"])[~active], 0.0)
        np.testing.assert_allclose(null["y"], panel["y"])  # fixed panel left as observed

    def test_staggered_columns(self):
        panel = make_panel(n_units=40, n_periods=8, seed=11)
        generator = _make_placebo_generator(panel, "y", "unit", "period", 15, [4, 6, 7], True)
        null = generator(treatment_effect=0.0, seed=2)
        shifted = generator(treatment_effect=1.0, seed=2)
        assert "_placebo_post" not in null.columns
        first_treat = null.groupby("unit")["_placebo_first_treat"].agg(["min", "max"])
        assert (first_treat["min"] == first_treat["max"]).all()
        per_unit = first_treat["max"]
        assert (per_unit > 0).sum() == 15
        assert set(per_unit[per_unit > 0]) <= {4, 6, 7}
        assert len(set(per_unit[per_unit > 0])) > 1
        active = (null["_placebo_first_treat"] > 0) & (
            null["period"] >= null["_placebo_first_treat"]
        )
        np.testing.assert_allclose((shifted["y"] - null["y"])[active], 1.0)
        np.testing.assert_allclose((shifted["y"] - null["y"])[~active], 0.0)


class TestOutcomeBlindGuard:
    def test_truncates_at_earliest_real_adoption(self):
        panel = make_panel(n_units=20, n_periods=10, seed=12)
        panel["ft"] = np.where(panel["unit"] < 5, 8, np.where(panel["unit"] < 8, 9, 0))
        clean = panel[panel["period"] < 8]
        result = run(panel, [DifferenceInDifferences()], cohort_periods=[5], first_treat="ft")
        assert result.n_dropped == 20 * 3
        assert result.n_periods == 7
        assert result.first_treat == "ft"
        # Rows from the first real adoption on are never read.
        poisoned = panel.copy()
        poisoned.loc[poisoned["period"] >= 8, "y"] = np.nan
        again = run(poisoned, [DifferenceInDifferences()], cohort_periods=[5], first_treat="ft")
        np.testing.assert_allclose(
            estimates(result, "DifferenceInDifferences"),
            estimates(again, "DifferenceInDifferences"),
        )
        assert result.data_sha256 == again.data_sha256
        assert result.data_sha256 == _data_fingerprint(clean, "unit", "period")[0]

    @pytest.mark.parametrize("never", [0, np.inf])
    def test_never_treated_codes_drop_nothing(self, never):
        panel = make_panel(seed=13)
        panel["ft"] = float(never)
        result = run(panel, [DifferenceInDifferences()], first_treat="ft")
        assert result.n_dropped == 0
        assert result.n_periods == 8

    @pytest.mark.parametrize("code", [np.nan, -np.inf, -1.0])
    def test_cohort_codes_other_than_zero_or_inf_are_refused(self, code):
        """IC-15: estimators read such codes differently; the lock hashes them."""
        panel = make_panel(n_units=20, n_periods=10, seed=64)
        panel["ft"] = np.where(panel["unit"] < 5, 8.0, code)
        with pytest.raises(ValueError, match="IC-15"):
            run(panel, [DifferenceInDifferences()], cohort_periods=[5], first_treat="ft")

    @pytest.mark.parametrize("dtype", ["Int64", "Float64"])
    def test_nullable_first_treat_with_pd_na_is_refused(self, dtype):
        """pd.NA is a missing cohort, not a never-treated code (IC-15)."""
        panel = make_panel(n_units=20, n_periods=10, seed=64)
        nullable = panel.assign(
            ft=pd.array([8 if u < 5 else pd.NA for u in panel["unit"]], dtype=dtype)
        )
        with pytest.raises(ValueError, match=r"IC-15"):
            run(nullable, [DifferenceInDifferences()], cohort_periods=[5], first_treat="ft")
        coded = panel.assign(ft=pd.array([8 if u < 5 else 0 for u in panel["unit"]], dtype=dtype))
        result = run(coded, [DifferenceInDifferences()], cohort_periods=[5], first_treat="ft")
        assert result.n_periods == 7  # periods 8 onward are dropped
        assert result.n_dropped == 20 * 3

    def test_nullable_integer_calendar_column(self):
        panel = make_panel(seed=65)
        expected = run(panel, [DifferenceInDifferences(), CallawaySantAnna()])
        nullable = panel.assign(period=panel["period"].astype("Int64"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run(nullable, [DifferenceInDifferences(), CallawaySantAnna()])
        for label in ("DifferenceInDifferences", "CallawaySantAnna"):
            np.testing.assert_allclose(estimates(result, label), estimates(expected, label))

    def test_always_treated_unit_is_named(self):
        panel = make_panel(seed=14)
        panel["ft"] = np.where(panel["unit"] == 3, 1, 0)
        with pytest.raises(ValueError, match="always-treated"):
            run(panel, [DifferenceInDifferences()], first_treat="ft")

    def test_declared_untreated_is_reported_in_summary(self):
        result = run(make_panel(seed=15), [DifferenceInDifferences()])
        assert result.first_treat is None
        assert "declared by caller" in result.summary()

    def test_first_treat_must_be_constant_within_unit(self):
        panel = make_panel(seed=16)
        panel["ft"] = np.where(panel["period"] > 4, 7, 0)
        with pytest.raises(ValueError, match="constant within each unit"):
            run(panel, [DifferenceInDifferences()], first_treat="ft")


class TestRefusals:
    def test_unbalanced_panel(self):
        panel = make_panel(seed=17).iloc[1:]
        with pytest.raises(ValueError, match="balanced panel"):
            run(panel, [DifferenceInDifferences()])

    def test_missing_outcome(self):
        panel = make_panel(seed=18)
        panel.loc[3, "y"] = np.nan
        with pytest.raises(ValueError, match="missing values"):
            run(panel, [DifferenceInDifferences()])

    def test_non_numeric_time(self):
        panel = make_panel(seed=19)
        panel["period"] = panel["period"].astype(str)
        with pytest.raises(TypeError, match="diagnose_design: label column 'period'"):
            run(panel, [DifferenceInDifferences()], cohort_periods=["6"])

    def test_reserved_column(self):
        panel = make_panel(seed=20)
        panel["_placebo_post"] = 0
        with pytest.raises(ValueError, match="_placebo_"):
            run(panel, [DifferenceInDifferences()])

    @pytest.mark.parametrize(
        "cohort_periods, match",
        [
            ([], "empty"),
            ([6, 6], "duplicates"),
            ([99], "not a period"),
            ([2], "Too few periods"),
        ],
    )
    def test_cohort_periods(self, cohort_periods, match):
        with pytest.raises(ValueError, match=match):
            run(make_panel(seed=21), [CallawaySantAnna()], cohort_periods=cohort_periods)

    def test_non_positive_adoption_period(self):
        panel = make_panel(seed=22, first_period=-5)  # periods -5..2
        with pytest.raises(ValueError, match="not positive"):
            run(panel, [CallawaySantAnna()], cohort_periods=[0])

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"treatment_fraction": None, "n_treated": None}, "exactly one"),
            ({"treatment_fraction": 0.5, "n_treated": 3}, "exactly one"),
            ({"treatment_fraction": 0.01, "n_treated": None}, "at least one treated"),
            ({"treatment_fraction": None, "n_treated": 20}, "at least one treated"),
            ({"treatment_fraction": 1.5, "n_treated": None}, r"in \(0, 1\)"),
        ],
    )
    def test_treated_count(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            run(make_panel(seed=23), [DifferenceInDifferences()], **kwargs)

    def test_unsupported_estimator(self):
        with pytest.raises(ValueError, match="does not support"):
            run(make_panel(seed=24), [SyntheticDiD()])

    def test_duplicate_class_in_list_asks_for_mapping(self):
        with pytest.raises(ValueError, match="Pass a mapping"):
            run(
                make_panel(seed=25),
                [DifferenceInDifferences(), DifferenceInDifferences(cluster="unit")],
            )

    def test_alpha_mismatch(self):
        with pytest.raises(ValueError, match="alpha"):
            run(make_panel(seed=26), [DifferenceInDifferences(alpha=0.10)])

    def test_anticipation_refused(self):
        with pytest.raises(ValueError, match="anticipation"):
            run(make_panel(seed=27), [CallawaySantAnna(anticipation=1)])

    def test_other_cluster_column_refused_when_resampling(self):
        panel = make_panel(seed=60)
        panel["unit_copy"] = panel["unit"]
        with pytest.raises(ValueError, match="clusters on column 'unit_copy'"):
            run(panel, [DifferenceInDifferences(cluster="unit_copy")])
        with pytest.raises(ValueError, match="clusters on column 'unit_copy'"):
            run(panel, [CallawaySantAnna(cluster="unit_copy")])

    def test_other_cluster_column_allowed_on_the_fixed_panel(self):
        """Without resampling the panel's clusters are as observed, so an
        equivalent cluster column gives identical inference."""
        panel = make_panel(seed=61)
        panel["unit_copy"] = panel["unit"]
        result = run(
            panel,
            {
                "by_unit": DifferenceInDifferences(cluster="unit"),
                "by_copy": DifferenceInDifferences(cluster="unit_copy"),
            },
            resample_units=False,
        )
        a, b = result.power_results["by_unit"][0], result.power_results["by_copy"][0]
        assert a.rejection_rate == b.rejection_rate
        assert a.mean_se == pytest.approx(b.mean_se, rel=1e-12)

    def test_unit_cluster_allowed_when_resampling_whatever_the_column_is_called(self):
        panel = make_panel(seed=62).rename(columns={"unit": "store"})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = diagnose_design(
                panel,
                "y",
                "store",
                "period",
                # StackedDiD's cluster="unit" is a mode, not a column name.
                {"did": DifferenceInDifferences(cluster="store"), "stacked": StackedDiD()},
                cohort_periods=[6],
                treatment_fraction=0.5,
                n_simulations=5,
                seed=1,
                progress=False,
            )
        for cells in result.power_results.values():
            assert cells[0].n_simulations == 5

    def test_common_timing_estimator_under_staggered_declaration(self):
        with pytest.raises(ValueError, match="one common adoption period"):
            run(make_panel(seed=28), [TwoWayFixedEffects()], cohort_periods=[5, 6])

    @pytest.mark.parametrize(
        "key",
        ["data", "outcome", "unit", "time", "first_treat", "treatment", "post", "formula"]
        + ["post_periods", "survey_design"],
    )
    def test_refused_fit_keywords(self, key):
        with pytest.raises(ValueError, match="may not contain"):
            run(make_panel(seed=29), [DifferenceInDifferences()], estimator_kwargs={key: "x"})

    def test_fit_keyword_not_accepted_by_one_estimator(self):
        with pytest.raises(ValueError, match="not accepted by TwoWayFixedEffects.fit"):
            run(
                make_panel(seed=30),
                [DifferenceInDifferences(), TwoWayFixedEffects()],
                estimator_kwargs={"absorb": ["unit"]},
            )

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"n_simulations": 0}, "positive integer"),
            ({"n_simulations": 2.5}, "positive integer"),
            ({"alpha": 0.0}, "alpha"),
            ({"power": 0.05}, "alpha < power < 1"),
            ({"power": 1.0}, "alpha < power < 1"),
            ({"effect_sizes": [np.inf]}, "finite"),
        ],
    )
    def test_scalar_validation(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            run(make_panel(seed=31), [DifferenceInDifferences()], **kwargs)


def _stub_fit(monkeypatch, behaviour):
    """Replace TwoWayFixedEffects.fit with a call-counted wrapper.

    ``behaviour(call_index, result_factory)`` returns the fit result (or
    raises). Call order is deterministic: the pre-flight fit(s), then
    n_simulations fits per cell in effect order, then the MDE search.
    """
    original = TwoWayFixedEffects.fit
    calls = {"n": 0}

    def fit(self, data, **kwargs):
        calls["n"] += 1
        return behaviour(calls["n"], lambda: original(self, data, **kwargs))

    monkeypatch.setattr(TwoWayFixedEffects, "fit", fit)
    return calls


def _with_nan_inference(result):
    result.se = np.nan
    result.p_value = np.nan
    result.conf_int = (np.nan, np.nan)
    return result


class TestFailurePolicy:
    estimators = staticmethod(
        lambda: {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()}
    )

    def test_nan_inference_after_preflight_is_excluded_and_counted(self, monkeypatch):
        _stub_fit(monkeypatch, lambda i, make: make() if i == 1 else _with_nan_inference(make()))
        with pytest.warns(UserWarning):
            result = run(make_panel(seed=32), self.estimators(), n_simulations=15, power=0.8)
        cell = result.power_results["twfe"][0]
        assert cell.n_simulations == 0
        assert cell.n_simulation_failures == 15
        assert np.isnan(cell.rejection_rate)
        assert result.n_nan_inference["twfe"] == [15]
        assert result.size_controlled["twfe"] is False
        assert np.isnan(result.mde["twfe"])
        assert "twfe" not in result.mde_results
        assert result.power_results["did"][0].n_simulations == 15  # the other estimator completes

    def test_some_nan_replicates_leave_rates_over_the_rest(self, monkeypatch):
        # Calls 2..6 are the first five replicates of the effect-0 cell.
        _stub_fit(
            monkeypatch,
            lambda i, make: _with_nan_inference(make()) if 2 <= i <= 6 else make(),
        )
        with pytest.warns(UserWarning):
            result = run(make_panel(seed=33), self.estimators(), n_simulations=20)
        cell = result.power_results["twfe"][0]
        assert cell.n_simulations == 15
        assert cell.n_simulation_failures == 5
        assert result.n_nan_inference["twfe"] == [5]
        assert np.isfinite(cell.mean_estimate)
        assert result.size_controlled["twfe"] is False  # 25% lost > 10%

    def test_value_error_after_preflight_is_a_failed_row(self, monkeypatch):
        def behaviour(i, make):
            if i == 1:
                return make()
            raise ValueError("boom on this draw")

        _stub_fit(monkeypatch, behaviour)
        with pytest.warns(UserWarning):
            result = run(make_panel(seed=34), self.estimators(), n_simulations=12)
        cell = result.power_results["twfe"][0]
        assert cell.n_simulations == 0
        assert cell.n_simulation_failures == 12
        assert result.n_nan_inference["twfe"] == [0]
        assert result.size_controlled["twfe"] is False
        assert result.power_results["did"][0].n_simulations == 12

    def test_value_error_on_every_call_is_refused_by_preflight(self, monkeypatch):
        def behaviour(i, make):
            raise ValueError("cannot fit this design")

        calls = _stub_fit(monkeypatch, behaviour)
        with pytest.raises(ValueError, match="'twfe'.*cannot fit this design"):
            run(make_panel(seed=35), self.estimators())
        assert calls["n"] == 5  # all pre-flight attempts, nothing else

    def test_nan_inference_on_every_call_is_refused_by_preflight(self, monkeypatch):
        _stub_fit(monkeypatch, lambda i, make: _with_nan_inference(make()))
        with pytest.raises(ValueError, match="non-finite inference"):
            run(make_panel(seed=36), self.estimators())

    def test_type_error_propagates(self, monkeypatch):
        def behaviour(i, make):
            if i == 1:
                return make()
            raise TypeError("a bug, not a data problem")

        _stub_fit(monkeypatch, behaviour)
        with pytest.raises(TypeError, match="a bug"):
            run(make_panel(seed=37), self.estimators())

    def test_failures_after_the_null_cell_leave_size_intact(self, monkeypatch):
        n = 12

        def behaviour(i, make):
            if i > 1 + n:  # pre-flight + effect-0 cell succeed
                raise ValueError("fails once an effect is injected")
            return make()

        _stub_fit(monkeypatch, behaviour)
        with pytest.warns(UserWarning):
            result = run(
                make_panel(seed=38), self.estimators(), n_simulations=n, effect_sizes=[1.0]
            )
        null, shifted = result.power_results["twfe"]
        assert null.n_simulations == n and null.n_simulation_failures == 0
        assert shifted.n_simulations == 0 and shifted.n_simulation_failures == n
        assert np.isfinite(null.rejection_rate)

    def test_lost_fits_during_mde_search_give_nan_mde(self, monkeypatch):
        n = 30

        def behaviour(i, make):
            # After the pre-flight and the effect-0 cell, lose every third fit.
            if i > 1 + n and i % 3 == 0:
                raise ValueError("lost during the search")
            return make()

        _stub_fit(monkeypatch, behaviour)
        panel = make_panel(n_units=30, n_periods=8, seed=39)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = run(panel, self.estimators(), n_simulations=n, power=0.8)
        messages = [str(w.message) for w in caught]
        assert any(m.startswith("[twfe] MDE not reported") for m in messages)
        assert result.power_results["twfe"][0].n_simulation_failures == 0
        assert result.size_controlled["twfe"]  # the size check looks at effect 0 only
        assert np.isnan(result.mde["twfe"])
        assert "twfe" in result.mde_results  # the search ran; its value is withheld
        assert result.size_controlled["did"] and np.isfinite(result.mde["did"])

    def test_event_study_keyword_is_refused_by_preflight(self):
        with pytest.raises(ValueError, match="could not be fitted"):
            run(
                make_panel(seed=40),
                [TwoWayFixedEffects()],
                estimator_kwargs={"event_study": True},
            )

    def test_stacked_did_on_gapped_calendar_is_refused(self):
        panel = make_panel(n_units=20, n_periods=8, seed=41)
        panel["period"] = panel["period"] * 2  # 2, 4, ..., 16: no period before adoption
        with pytest.raises(ValueError, match="'StackedDiD'.*could not be fitted"):
            run(panel, [StackedDiD()], cohort_periods=[10])

    def test_stacked_did_trimming_late_cohort_is_refused(self):
        panel = make_panel(n_units=24, n_periods=20, seed=42)
        with pytest.raises(ValueError, match="adopting at 17,.*kappa_post can be at most 3"):
            diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                [StackedDiD(kappa_pre=2, kappa_post=6)],
                cohort_periods=[13, 17],
                n_treated=12,
                n_simulations=10,
                seed=7,
                progress=False,
            )

    def test_stacked_did_trimming_early_cohort_is_refused(self):
        panel = make_panel(n_units=24, n_periods=20, seed=43)
        with pytest.raises(ValueError, match="adopting at 13,.*kappa_pre can be at most 12"):
            diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                [StackedDiD(kappa_pre=14, kappa_post=2)],
                cohort_periods=[13, 17],
                n_treated=12,
                n_simulations=10,
                seed=7,
                progress=False,
            )

    def test_stacked_did_fitting_all_cohorts_succeeds(self):
        panel = make_panel(n_units=24, n_periods=20, seed=44)
        res = diagnose_design(
            panel,
            "y",
            "unit",
            "period",
            [StackedDiD(kappa_pre=2, kappa_post=3)],
            cohort_periods=[13, 17],
            n_treated=12,
            n_simulations=10,
            seed=7,
            progress=False,
        )
        assert res.power_results["StackedDiD"][0].n_simulations == 10

    def test_efficient_did_last_cohort_staggered_is_refused(self):
        panel = make_panel(n_units=24, n_periods=20, seed=45)
        with pytest.raises(ValueError, match="adopting at 17,.*control_group='last_cohort'"):
            diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                [EfficientDiD(control_group="last_cohort")],
                cohort_periods=[13, 17],
                n_treated=12,
                n_simulations=10,
                seed=7,
                progress=False,
            )

    def test_efficient_did_never_treated_staggered_succeeds(self):
        panel = make_panel(n_units=24, n_periods=20, seed=46)
        res = diagnose_design(
            panel,
            "y",
            "unit",
            "period",
            [EfficientDiD(control_group="never_treated")],
            cohort_periods=[13, 17],
            n_treated=12,
            n_simulations=10,
            seed=7,
            progress=False,
        )
        assert res.power_results["EfficientDiD"][0].n_simulations == 10

    def test_dropped_cohort_refusal_reports_original_shifted_labels(self):
        panel = make_panel(n_units=24, n_periods=20, seed=47, first_period=-5)
        # Periods are -5..14; shifted to 0..19 internally, so 8 and 12 are >= 0.
        with pytest.raises(ValueError, match="adopting at 12,"):
            diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                [EfficientDiD(control_group="last_cohort")],
                cohort_periods=[8, 12],
                n_treated=12,
                n_simulations=10,
                seed=7,
                progress=False,
            )

    def test_random_draw_without_a_declared_wave_is_scored(self):
        """The fit uses every wave of its own draw, so nothing is left out."""
        from diff_diff.design import _make_placebo_generator, _PlaceboFit

        panel = make_panel(n_units=24, n_periods=20, seed=48)
        generator = _make_placebo_generator(panel, "y", "unit", "period", 3, [13, 17], False)
        adapter = _PlaceboFit(StackedDiD(kappa_pre=2, kappa_post=3))
        columns = dict(outcome="y", unit="unit", time="period", first_treat="_placebo_first_treat")
        missing = set()
        for seed in range(30):
            frame = generator(seed=seed)
            absent = {13, 17} - set(frame["_placebo_first_treat"])
            if absent:
                missing |= absent
                adapter.fit(frame, **columns)
        assert missing == {13, 17}
        assert adapter.n_fits > 0 and adapter.n_lost == 0

    def test_window_is_refused_when_the_first_draws_miss_the_wave(self):
        """With this seed the pre-flight draws treat units from period 13 only."""
        panel = make_panel(n_units=24, n_periods=20, seed=49)
        with pytest.raises(ValueError, match="adopting at 17,.*kappa_post can be at most 3"):
            diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                [StackedDiD(kappa_pre=2, kappa_post=6)],
                cohort_periods=[13, 17],
                n_treated=3,
                resample_units=False,
                n_simulations=10,
                seed=523600,
                progress=False,
            )

    def test_skipped_period_is_named_on_a_calendar_of_large_floats(self):
        """Labels near 2**52, where a float sum in the wrong order is one off."""
        from diff_diff.design import _lost_wave_refusal

        base = 2.0**52
        frame = pd.DataFrame({"period": [base + t for t in range(1, 21) if t != 18]})
        message, _ = _lost_wave_refusal(
            "s",
            StackedDiD(kappa_pre=2, kappa_post=3),
            frame,
            [base + 17],
            {base + 13: base + 13, base + 17: base + 17},
            "period",
        )
        assert f"needs period(s) {2**52 + 18}," in message

    @pytest.mark.parametrize("first_period", [1, -5])
    def test_skipped_period_that_loses_every_trial_fit_is_refused(self, first_period):
        """The window around the second wave needs a period that the calendar skips."""
        start = first_period - 1
        panel = make_panel(n_units=24, n_periods=20, seed=51, first_period=first_period)
        panel = panel[panel["period"] != start + 18]
        with pytest.raises(
            ValueError, match=rf"adopting at {start + 17},.* needs period\(s\) {start + 18},"
        ):
            diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                [StackedDiD(kappa_pre=2, kappa_post=3)],
                cohort_periods=[start + 13, start + 17],
                n_treated=12,
                n_simulations=10,
                seed=7,
                progress=False,
            )

    def test_draws_affected_by_a_skipped_period_are_lost(self):
        """Two of these ten draws treat units from period 12 only, whose window is complete."""
        panel = make_panel(n_units=24, n_periods=20, seed=53)
        panel = panel[panel["period"] != 16]
        with pytest.warns(UserWarning, match="8/10 simulations .* failed for effect_size=0.0"):
            result = diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                [StackedDiD(kappa_pre=2, kappa_post=3)],
                cohort_periods=[12, 17],
                n_treated=3,
                resample_units=False,
                n_simulations=10,
                seed=7,
                progress=False,
            )
        null = result.power_results["StackedDiD"][0]
        assert (null.n_simulations, null.n_simulation_failures) == (2, 8)
        assert not result.size_controlled["StackedDiD"]

    def test_estimator_that_always_leaves_a_wave_out_is_refused(self, monkeypatch):
        """Also when its settings do not show it."""
        from diff_diff import design

        monkeypatch.setattr(design, "_waves_in_estimate", lambda result: {13})
        with pytest.raises(ValueError, match="'CallawaySantAnna'.*adopting at 17,"):
            diagnose_design(
                make_panel(n_units=24, n_periods=20, seed=52),
                "y",
                "unit",
                "period",
                [CallawaySantAnna()],
                cohort_periods=[13, 17],
                n_treated=12,
                n_simulations=10,
                seed=7,
                progress=False,
            )

    def test_random_draw_whose_fit_leaves_a_wave_out_is_lost(self, monkeypatch):
        """Draws that never assigned the wave are scored."""
        from diff_diff import design

        panel = make_panel(n_units=24, n_periods=20, seed=50)
        generator = design._make_placebo_generator(panel, "y", "unit", "period", 3, [13, 17], False)
        monkeypatch.setattr(design, "_waves_in_estimate", lambda result: {13})
        adapter = design._PlaceboFit(CallawaySantAnna())
        columns = dict(outcome="y", unit="unit", time="period", first_treat="_placebo_first_treat")
        seen = set()
        for seed in range(12):
            frame = generator(seed=seed)
            has_wave = bool((frame["_placebo_first_treat"] == 17).any())
            seen.add(has_wave)
            before = adapter.n_lost
            if has_wave:
                with pytest.raises(ValueError, match="leaves out a wave"):
                    adapter.fit(frame, **columns)
            else:
                adapter.fit(frame, **columns)
            assert adapter.n_lost - before == has_wave
        assert seen == {True, False}


class TestSizeCheck:
    def test_bound(self):
        # Below 292 scored runs the Monte Carlo term is the larger.
        alpha, n = 0.05, 200
        bound = alpha + 1.96 * np.sqrt(alpha * (1 - alpha) / n)
        assert _size_bound(alpha, n) == pytest.approx(bound)
        assert _size_controlled(bound - 1e-9, n, 0, alpha) is True
        assert _size_controlled(bound, n, 0, alpha) is True
        assert _size_controlled(bound + 1e-9, n, 0, alpha) is False
        assert _size_controlled(0.0, n, 0, alpha) is True

    def test_bound_uses_scored_count(self):
        # 0.09 passes with 100 scored replicates but not with 10,000.
        assert _size_controlled(0.09, 100, 0, 0.05) is True
        assert _size_controlled(0.09, 10_000, 0, 0.05) is False

    def test_floor_of_one_and_a_half_alpha(self):
        alpha = 0.05
        old = alpha + 1.96 * np.sqrt(alpha * (1 - alpha) / 291)
        assert old > 0.075
        assert _size_bound(alpha, 291) == pytest.approx(old)
        assert _size_bound(alpha, 292) == pytest.approx(0.075)
        assert _size_bound(alpha, 1_000) == pytest.approx(0.075)
        assert _size_bound(alpha, np.inf) == pytest.approx(0.075)
        assert _size_bound(0.10, 10_000) == pytest.approx(0.15)

    def test_rate_at_the_floor_passes_despite_rounding(self):
        # 1.5 * 0.15 computes as 0.22499999999999998, below 90 / 400.
        assert 1.5 * 0.15 < 90 / 400
        assert _size_controlled(90 / 400, 400, 0, 0.15) is True
        assert _size_controlled(91 / 400, 400, 0, 0.15) is False
        assert _size_controlled(0.225, 400, 0, 0.15, n_effective=400.0) is True

    def test_rounding_allowance_never_crosses_the_ceiling(self):
        # Just below alpha = 1/3 the computed bound is 0.4999999999999999; a
        # rate of one half still fails, so a pass always rules it out.
        alpha = math.nextafter(1 / 3, 0.0)
        assert _size_bound(alpha, 50.0) < 0.5
        assert _size_controlled(200 / 400, 400, 0, alpha, n_effective=50.0) is False

    def test_rate_near_alpha_passes_with_many_runs(self):
        # 7.4% over 1,000 runs failed under alpha plus 1.96 standard errors
        # (6.35%) and passes under the floor.
        assert _size_controlled(0.074, 1_000, 0, 0.05) is True
        assert _size_controlled(0.076, 1_000, 0, 0.05) is False

    def test_floor_binds_through_the_effective_count(self):
        assert _size_controlled(0.074, 400, 0, 0.05, n_effective=400.0) is True
        assert _size_controlled(0.076, 400, 0, 0.05, n_effective=400.0) is False

    def test_lost_share_boundary(self):
        assert _size_controlled(0.05, 90, 10, 0.05) is True  # exactly 10% lost
        assert _size_controlled(0.05, 89, 11, 0.05) is False  # 11% lost
        assert _size_controlled(0.0, 80, 20, 0.05) is False

    def test_nothing_scored(self):
        assert _size_controlled(float("nan"), 0, 50, 0.05) is False
        assert _size_controlled(0.0, 0, 0, 0.05) is False


class TestFingerprint:
    def frame(self):
        return pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "period": [1, 2, 1, 2],
                "y": [0.1, 0.2, 0.3, 0.4],
                "tag": ["a", "b", "c", "d"],
            }
        )

    def test_deterministic_and_order_invariant(self):
        frame = self.frame()
        digest, columns = _data_fingerprint(frame, "unit", "period")
        assert columns == ["period", "tag", "unit", "y"]
        assert _data_fingerprint(frame, "unit", "period")[0] == digest
        reordered = frame.iloc[[3, 0, 2, 1]][["tag", "y", "unit", "period"]]
        assert _data_fingerprint(reordered, "unit", "period")[0] == digest

    def test_changes_with_any_value(self):
        frame = self.frame()
        digest = _data_fingerprint(frame, "unit", "period")[0]
        changed = frame.copy()
        changed.loc[2, "y"] = 0.3000000001
        assert _data_fingerprint(changed, "unit", "period")[0] != digest
        changed = frame.copy()
        changed.loc[1, "tag"] = "B"
        assert _data_fingerprint(changed, "unit", "period")[0] != digest

    def test_distinguishes_types(self):
        def digest(values):
            frame = self.frame()
            frame["tag"] = pd.Series(values, dtype=object)
            return _data_fingerprint(frame, "unit", "period")[0]

        base = ["a", "b", "c", "d"]
        assert digest(["", "b", "c", "d"]) != digest([None, "b", "c", "d"])
        assert digest(["", "b", "c", "d"]) != digest([np.nan, "b", "c", "d"])
        assert digest([True, "b", "c", "d"]) != digest([1, "b", "c", "d"])
        # Numbers are encoded by value, not by storage type.
        assert digest([1, "b", "c", "d"]) == digest([1.0, "b", "c", "d"])
        assert digest([1, "b", "c", "d"]) != digest([1.5, "b", "c", "d"])
        assert digest([1, "b", "c", "d"]) != digest(["1", "b", "c", "d"])
        assert digest([(1, 2), "b", "c", "d"]) != digest(["(1, 2)", "b", "c", "d"])
        assert digest(base) == digest(list(base))

    def test_column_labels_equal_as_strings_are_refused(self):
        frame = self.frame()
        frame[1] = [1.0, 2.0, 3.0, 4.0]
        frame["1"] = [5.0, 6.0, 7.0, 8.0]
        with pytest.raises(ValueError, match="equal as strings"):
            _data_fingerprint(frame, "unit", "period")
        panel = make_panel(seed=63)
        panel[1] = 0.0
        panel["1"] = 1.0
        with pytest.raises(ValueError, match="equal as strings"):
            run(panel, [DifferenceInDifferences()])

    def test_not_fooled_by_punctuation_inside_values(self):
        def digest(first, second):
            frame = self.frame().iloc[:2].copy()
            frame["tag"] = [first, second]
            frame["tag2"] = ["x", "y"]
            return _data_fingerprint(frame, "unit", "period")[0]

        assert digest('a"],["s","b', "c") != digest("a", 'b"],["s","c')
        assert digest("a\nb", "c") != digest("a", "b\nc")


class _Chatty:
    """Stub behaviour: warn on every fit, with a different message each time."""

    def __call__(self, i, make):
        warnings.warn(f"chatty estimator, call {i}", UserWarning)
        return make()


class TestWarnings:
    estimators = staticmethod(
        lambda: {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()}
    )

    def test_aggregated_and_labelled(self, monkeypatch):
        _stub_fit(monkeypatch, _Chatty())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = run(make_panel(seed=42), self.estimators(), n_simulations=10)
        messages = [str(w.message) for w in caught if "chatty" in str(w.message)]
        assert messages and all(m.startswith("[twfe] ") for m in messages)
        # One per block (pre-flight, the single cell), not one per fit.
        assert len(messages) == 2
        assert any("raised 10 times" in m for m in messages)
        assert result.power_results["twfe"][0].n_simulation_failures == 0

    def test_caller_ignore_filter_does_not_lose_replicates(self, monkeypatch):
        _stub_fit(monkeypatch, _Chatty())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("ignore")
            result = run(make_panel(seed=43), self.estimators(), n_simulations=10)
        assert caught == []
        assert result.power_results["twfe"][0].n_simulations == 10

    def test_caller_error_filter_raises_the_labelled_warning(self, monkeypatch):
        _stub_fit(monkeypatch, _Chatty())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # Raised at re-emission (labelled), not from inside a fit, and the
            # estimator is not refused by the pre-flight because of it.
            with pytest.raises(UserWarning, match=r"^\[twfe\] chatty estimator, call 1$"):
                run(make_panel(seed=44), self.estimators(), n_simulations=10)

    def test_unseeded_bootstrap_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run(
                make_panel(seed=45),
                {"cs": CallawaySantAnna(n_bootstrap=19)},
                n_simulations=3,
            )
        assert [w for w in caught if "[cs] uses bootstrap inference" in str(w.message)]

    def test_seeded_bootstrap_does_not_warn(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run(
                make_panel(seed=46),
                {"cs": CallawaySantAnna(n_bootstrap=19, seed=1)},
                n_simulations=3,
            )
        assert not [w for w in caught if "not reproducible" in str(w.message)]


@pytest.fixture(scope="module")
def contract_result():
    return run(
        make_panel(seed=47),
        {
            "did": DifferenceInDifferences(),
            "did_clustered": DifferenceInDifferences(cluster="unit"),
        },
        effect_sizes=[0.5, 0.5, 0.0, 1.0],
        n_simulations=15,
    )


class TestResultsContract:
    @pytest.fixture
    def result(self, contract_result):
        return contract_result

    def test_is_a_diagnostic_without_the_estimator_quintet(self, result):
        assert isinstance(result, DesignDiagnosisResults)
        assert isinstance(result, Diagnostic)
        for name in ("att", "se", "t_stat", "p_value", "conf_int"):
            assert not hasattr(result, name)

    def test_effect_sizes_are_the_ones_run(self, result):
        assert result.effect_sizes == [0.0, 0.5, 1.0]
        for cells in result.power_results.values():
            assert [cell.true_effect for cell in cells] == [0.0, 0.5, 1.0]

    def test_dataframe_layout(self, result):
        frame = result.to_dataframe()
        assert list(frame.columns) == (
            ["label"] + POWER_COLUMNS + ["size_controlled", "n_nan_inference", "mde"]
        )
        assert list(frame["label"]) == ["did"] * 3 + ["did_clustered"] * 3
        assert set(frame["estimator_name"]) == {"DifferenceInDifferences"}
        assert list(frame["true_effect"]) == [0.0, 0.5, 1.0] * 2
        # The requested count is scored + failed on every row.
        assert ((frame["n_simulations"] + frame["n_simulation_failures"]) == 15).all()

    def test_rejection_rate_at_zero_is_the_size(self, result):
        null = result.power_results["did"][0]
        assert null.true_effect == 0.0
        assert null.rejection_rate == null.power
        assert 0.0 <= null.rejection_rate <= 1.0

    def test_to_dict(self, result):
        payload = result.to_dict()
        assert payload["estimators"]["did_clustered"] == {
            "estimator_name": "DifferenceInDifferences",
            "params": DifferenceInDifferences(cluster="unit").get_params(),
        }
        assert payload["n_treated"] == 10
        assert payload["cohort_periods"] == [6]
        assert len(payload["power_results"]) == 6
        assert payload["data_sha256"] == result.data_sha256

    def test_estimators_field_holds_unfitted_copies(self, result):
        copy = result.estimators["did_clustered"]
        assert isinstance(copy, DifferenceInDifferences)
        assert copy.get_params()["cluster"] == "unit"
        assert not getattr(copy, "is_fitted_", False)

    def test_summary_lists_every_estimator_in_input_order(self, result):
        text = result.summary()
        assert text.index("did ") < text.index("did_clustered")
        assert "not ranked" in text

    def test_progress_prints_one_line_per_cell(self, capsys):
        run(
            make_panel(seed=48),
            [DifferenceInDifferences()],
            effect_sizes=[0.5],
            n_simulations=5,
            progress=True,
        )
        lines = [ln for ln in capsys.readouterr().out.splitlines() if "diagnose_design" in ln]
        assert len(lines) == 2


class TestMDE:
    def test_mde_reported_only_for_size_controlled_estimators(self, monkeypatch):
        import diff_diff.design as design

        monkeypatch.setattr(
            design,
            "_size_controlled",
            lambda rate, n_scored, n_lost, alpha: False,
        )
        result = run(make_panel(seed=49), [DifferenceInDifferences()], power=0.8)
        assert np.isnan(result.mde["DifferenceInDifferences"])
        assert result.mde_results == {}
        assert result.target_power == 0.8

    def test_mde_is_on_the_outcome_scale(self):
        # Same panel in two units: the MDE scales with the outcome.
        panel = make_panel(n_units=30, n_periods=8, seed=50)
        scaled = panel.assign(y=panel["y"] * 1000.0)
        kwargs = dict(
            estimators=[DifferenceInDifferences(cluster="unit")],
            n_simulations=60,
            power=0.8,
        )
        small = run(panel, **kwargs)
        large = run(scaled, **kwargs)
        label = "DifferenceInDifferences"
        assert small.size_controlled[label]
        assert np.isfinite(small.mde[label]) and small.mde[label] > 0
        assert large.mde[label] == pytest.approx(1000.0 * small.mde[label], rel=1e-6)
        found = small.mde_results[label]
        assert found.estimator_name == label
        assert found.power_at_mde >= 0.8

    def test_no_mde_without_power(self):
        result = run(make_panel(seed=51), [DifferenceInDifferences()])
        assert result.target_power is None
        assert np.isnan(result.mde["DifferenceInDifferences"])


class TestConfigurations:
    @pytest.mark.parametrize("estimator_class", [DifferenceInDifferences, TwoWayFixedEffects])
    @pytest.mark.parametrize("lag_cutoff", [0, 1])
    @pytest.mark.parametrize("resample_units", [True, False])
    def test_conley_candidates_are_refused(self, estimator_class, lag_cutoff, resample_units):
        """Their Conley calendar would be the 0/1 post indicator, not the period."""
        panel = make_panel(n_units=20, n_periods=8, seed=52)
        rng = np.random.default_rng(0)
        coords = pd.DataFrame(
            {
                "unit": np.arange(20),
                "lat": rng.uniform(30, 45, size=20),
                "lon": rng.uniform(-120, -80, size=20),
            }
        )
        panel = panel.merge(coords, on="unit")
        estimator = estimator_class(
            vcov_type="conley",
            conley_coords=("lat", "lon"),
            conley_cutoff_km=500.0,
            conley_lag_cutoff=lag_cutoff,
        )
        with pytest.raises(ValueError, match="vcov_type='conley'"):
            run(panel, [estimator], resample_units=resample_units)

    def test_fit_keyword_reaches_every_estimator(self):
        panel = make_panel(seed=53)
        panel["x"] = np.random.default_rng(1).normal(size=len(panel))
        result = run(
            panel,
            [DifferenceInDifferences(), TwoWayFixedEffects()],
            estimator_kwargs={"covariates": ["x"]},
            n_simulations=5,
        )
        assert result.estimator_kwargs == {"covariates": ["x"]}
        for cells in result.power_results.values():
            assert cells[0].n_simulations == 5


# ---------------------------------------------------------------------------
# The design lock and reconcile
# ---------------------------------------------------------------------------

NUMERIC = ["power", "rejection_rate", "mean_estimate", "bias", "rmse", "mean_se", "coverage"]


def lock_seed(seed):
    return int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])


def relock(lock, **changes):
    """A lock with some fields replaced and its sha256 recomputed."""
    fields = {k: v for k, v in lock.to_dict().items() if k != "sha256"}
    fields.update(changes)
    # Unset declared-units fields are not part of the digest.
    hashed = {k: v for k, v in fields.items() if not (k in _DECLARED_LOCK_FIELDS and v is None)}
    return DesignLock(**fields, sha256=_lock_digest(hashed))


def deviating(reconciliation):
    return {c["item"] for c in reconciliation.checks if c["status"] == "deviates"}


def statuses(reconciliation):
    return {c["item"]: c["status"] for c in reconciliation.checks}


def analysis_frame(panel, n_new=3, cohorts=((9, range(10)),)):
    """The diagnosed panel plus ``n_new`` later periods and a real adoption column."""
    last = int(panel["period"].max())
    units = np.sort(panel["unit"].unique())
    rng = np.random.default_rng(5)
    later = pd.DataFrame(
        {
            "unit": np.repeat(units, n_new),
            "period": np.tile(np.arange(last + 1, last + 1 + n_new), len(units)),
            "y": rng.normal(size=len(units) * n_new),
        }
    )
    frame = pd.concat([panel[["unit", "period", "y"]], later], ignore_index=True)
    frame["g"] = 0
    for period, members in cohorts:
        frame.loc[frame["unit"].isin(list(members)), "g"] = period
    return frame


def ar1_panel(n_units=30, n_periods=12, rho=0.8, seed=0):
    """Unit effects plus strongly serially correlated noise."""
    rng = np.random.default_rng(seed)
    noise = np.empty((n_units, n_periods))
    noise[:, 0] = rng.normal(size=n_units)
    for period in range(1, n_periods):
        noise[:, period] = rho * noise[:, period - 1] + np.sqrt(1 - rho**2) * rng.normal(
            size=n_units
        )
    y = rng.normal(size=n_units)[:, None] + noise
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n_units), n_periods),
            "period": np.tile(np.arange(1, n_periods + 1), n_units),
            "y": y.ravel(),
        }
    )


def diagnosed(seed=80, single=False, **kwargs):
    """A panel and its diagnosis: two estimators (lock reruns), or one (it does not)."""
    panel = make_panel(n_periods=10, seed=seed)
    kwargs.setdefault("cohort_periods", [6])
    kwargs.setdefault("effect_sizes", [1.0])
    kwargs.setdefault("n_simulations", 12)
    default = {"did": DifferenceInDifferences()}
    if not single:
        default["twfe"] = TwoWayFixedEffects()
    estimators = kwargs.pop("estimators", default)
    return panel, run(panel, estimators, **kwargs)


class TestDiagnosedPanel:
    def test_whole_panel_is_compared(self):
        panel = make_panel(n_periods=12, seed=71)
        result = run(
            panel,
            [DifferenceInDifferences(), TwoWayFixedEffects()],
            cohort_periods=[7],
            n_simulations=5,
        )
        assert result.n_periods == 12 and result.n_obs == 20 * 12
        assert result.time_periods == list(range(1, 13))
        assert result.to_dict()["time_periods"] == list(range(1, 13))

    def test_summary_says_what_the_runs_test(self):
        _, result = diagnosed(single=True)
        assert "not parallel trends" in result.summary()
        assert "not parallel trends" in result.lock().summary()

    def test_numbers_are_fingerprinted_by_value(self):
        assert _encode_cell(1) == _encode_cell(1.0) == _encode_cell(np.int64(1))
        assert _encode_cell(1.5) != _encode_cell(1)
        assert _encode_cell(True) != _encode_cell(1)
        assert _encode_cell("1") != _encode_cell(1)
        assert _encode_cell(np.inf) != _encode_cell(-np.inf)

    def test_truncated_panel_locks(self):
        panel = make_panel(n_periods=10, seed=76)
        panel["ft"] = np.where(panel["unit"] < 5, 9, 0)
        estimators = {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()}
        result = run(panel, estimators, cohort_periods=[5], first_treat="ft", n_simulations=6)
        # Truncated at the earliest real adoption: periods 1..8 are diagnosed.
        assert result.n_dropped == 2 * 20
        assert result.time_periods == list(range(1, 9))
        lock = result.lock("did", data=panel, progress=False)
        assert lock.time_periods == list(range(1, 9))
        assert lock.n_periods == 8
        assert lock.first_treat == "ft"
        assert lock.rerun_results

    def test_adoption_in_the_final_period_with_several_estimators(self):
        panel = make_panel(seed=72)
        result = run(
            panel,
            {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()},
            cohort_periods=[8],
            n_simulations=6,
        )
        assert result.time_periods == list(range(1, 9))
        lock = result.lock("twfe", data=panel, progress=False)
        assert lock.cohort_periods == [8]
        assert [row["true_effect"] for row in lock.rerun_results] == [0.0]

    def test_unlockable_parameter_warns_before_the_run(self):
        estimator = CallawaySantAnna(epv_threshold=np.inf)
        with pytest.warns(UserWarning, match="cannot be recorded in a design lock"):
            result = run(make_panel(seed=77), {"cs": estimator}, n_simulations=3)
        with pytest.raises(ValueError, match=r"params\.epv_threshold"):
            result.lock()


class TestLock:
    def test_several_estimators_need_data(self):
        _, result = diagnosed()
        with pytest.raises(ValueError, match="pass data="):
            result.lock("did")

    def test_non_binary_treatment_deviates(self):
        """Random placebo assignment: fit() returns the estimate, and the
        reconciliation reports a treatment coded other than 0/1."""
        panel = make_panel()
        lock = quiet(run, panel, [TwoWayFixedEffects()], n_simulations=5).lock(progress=False)
        frame = panel.copy()
        treated = frame["unit"].isin(sorted(frame["unit"].unique())[:5])
        frame["treated"] = np.where(treated, 1, 2)
        frame["post"] = (frame["period"] >= frame["period"].max() - 1).astype(int)
        reconciliation = quiet(lock.fit, frame, treatment="treated", post="post")
        assert reconciliation.status == "deviates"
        rows = {c["item"]: c["status"] for c in reconciliation.checks}
        assert rows["n_treated"] == rows["n_cohorts"] == "deviates"

    def test_label_rules(self):
        panel, result = diagnosed()
        with pytest.raises(ValueError, match="pass the label"):
            result.lock(data=panel)
        with pytest.raises(ValueError, match="Unknown label"):
            result.lock("nope", data=panel)
        single = run(make_panel(seed=81), [DifferenceInDifferences()], n_simulations=5)
        assert single.lock().label == "DifferenceInDifferences"

    def test_refuses_a_panel_that_was_not_diagnosed(self):
        panel, result = diagnosed()
        changed = panel.copy()
        changed.loc[(changed["unit"] == 3) & (changed["period"] == 2), "y"] += 1.0
        with pytest.raises(ValueError, match="not the panel that was diagnosed"):
            result.lock("did", data=changed)

    def test_refuses_extra_or_missing_periods(self):
        panel, result = diagnosed()
        extra = pd.concat(
            [panel, panel[panel["period"] == 10].assign(period=11)], ignore_index=True
        )
        with pytest.raises(ValueError, match=r"other periods found: \[11\]"):
            result.lock("did", data=extra)
        with pytest.raises(ValueError, match=r"Diagnosed periods missing: \[10\]"):
            result.lock("did", data=panel[panel["period"] != 10])
        with pytest.raises(ValueError, match=r"Diagnosed periods missing: \[4\]"):
            result.lock("did", data=panel[panel["period"] != 4])

    def test_rerun_is_a_plain_run_of_the_chosen_estimator(self):
        panel, result = diagnosed()
        lock = result.lock("did", data=panel, progress=False)
        expected = run(
            panel,
            {"did": DifferenceInDifferences()},
            cohort_periods=[6],
            effect_sizes=[1.0],
            n_simulations=12,
            seed=lock_seed(result.seed),
        )
        np.testing.assert_allclose(
            pd.DataFrame(lock.rerun_results)[NUMERIC].to_numpy(dtype=float),
            expected.to_dataframe()[NUMERIC].to_numpy(dtype=float),
            rtol=1e-12,
        )
        # The lock describes the diagnosed panel: the rerun uses the same rows.
        assert lock.n_periods == 10 and lock.n_obs == 200
        assert lock.time_periods == list(range(1, 11))
        assert lock.data_sha256 == result.data_sha256 == expected.data_sha256
        assert lock.size_controlled == expected.size_controlled["did"]
        # The comparison rows of every estimator are kept alongside.
        assert [row["label"] for row in lock.comparison_results] == ["did", "did", "twfe", "twfe"]
        pd.testing.assert_frame_equal(lock.to_dataframe(), pd.DataFrame(lock.rerun_results))
        # The locked rows are a different run from the comparison rows.
        compared = result.to_dataframe().query("label == 'did'")[NUMERIC].to_numpy(dtype=float)
        assert not np.allclose(compared, lock.to_dataframe()[NUMERIC].to_numpy(dtype=float))

    def test_only_the_chosen_estimator_is_fitted(self, monkeypatch):
        panel, result = diagnosed()
        calls = {"twfe": 0}
        original = TwoWayFixedEffects.fit

        def counting(self, *args, **kwargs):
            calls["twfe"] += 1
            return original(self, *args, **kwargs)

        monkeypatch.setattr(TwoWayFixedEffects, "fit", counting)
        result.lock("did", data=panel, progress=False)
        assert calls["twfe"] == 0

    def test_relocking_is_reproducible_and_a_second_label_warns(self):
        panel, result = diagnosed()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            first = result.lock("did", data=panel, progress=False)
            second = result.lock("did", data=panel, progress=False)
        assert first == second
        assert not [w for w in caught if "already made" in str(w.message)]
        with pytest.warns(UserWarning, match="already made for \\['did'\\]"):
            result.lock("twfe", data=panel, progress=False)

    def test_progress_prints_one_line_per_effect(self, capsys):
        panel, result = diagnosed()
        result.lock("did", data=panel)
        lines = [line for line in capsys.readouterr().out.splitlines() if "lock: did" in line]
        assert len(lines) == 2

    def test_size_failure_without_a_rerun_warns_and_is_recorded(self):
        _, result = diagnosed(single=True)
        result.size_controlled["did"] = False
        with pytest.warns(UserWarning, match="did not pass the size check"):
            lock = result.lock("did")
        assert lock.size_controlled is False
        assert lock.rerun_results == []

    def test_rerun_fails_the_size_check_the_comparison_passed(self):
        panel = ar1_panel(seed=3)
        result = run(
            panel,
            {"classical": TwoWayFixedEffects(vcov_type="classical"), "twfe": TwoWayFixedEffects()},
            cohort_periods=[7],
            effect_sizes=[1.0],
            n_simulations=60,
        )
        result.size_controlled["classical"] = True  # as if the comparison had passed it
        with pytest.warns(UserWarning, match="different verdicts for 'classical'") as caught:
            lock = result.lock("classical", data=panel, progress=False)
        assert lock.size_controlled is False
        assert lock.rerun_results[0]["size_controlled"] is False
        message = next(str(w.message) for w in caught if "different verdicts" in str(w.message))
        compared, rerun = result.power_results["classical"][0], lock.rerun_results[0]
        assert f"Comparison: no-effect rejection rate {compared.rejection_rate:.1%}" in message
        assert f"{compared.n_simulations} scored, {compared.n_simulation_failures} lost" in message
        assert f"rerun: no-effect rejection rate {rerun['rejection_rate']:.1%}" in message
        assert f"{rerun['n_simulations']} scored, {rerun['n_simulation_failures']} lost" in message
        assert "passed" in message and "failed" in message
        assert "size_controlled=False" in message and "not meaningful" in message
        assert "NO (rerun); comparison: yes" in lock.summary()

    def test_rerun_passes_the_size_check_the_comparison_failed(self):
        panel, result = diagnosed(n_simulations=40)
        result.size_controlled["twfe"] = False  # as if the comparison had failed it
        with pytest.warns(UserWarning, match="different verdicts for 'twfe'") as caught:
            lock = result.lock("twfe", data=panel, progress=False)
        assert lock.size_controlled is True
        message = next(str(w.message) for w in caught if "different verdicts" in str(w.message))
        assert "size_controlled=True" in message and "not meaningful" not in message
        assert "yes (rerun); comparison: NO" in lock.summary()

    @pytest.mark.parametrize("single", [True, False])
    def test_estimator_changed_after_the_diagnosis_is_refused(self, single):
        panel, result = diagnosed(single=single)
        result.estimators["did"].set_params(cluster="unit")
        with pytest.raises(ValueError, match="changed after the diagnosis"):
            result.lock("did", data=panel, progress=False)

    @pytest.mark.parametrize("single", [True, False])
    def test_estimator_replaced_by_another_class_is_refused(self, single, monkeypatch):
        """Default DiD and TWFE have equal parameters; the class is checked too."""
        import diff_diff.design as design_module

        panel, result = diagnosed(single=single)
        assert TwoWayFixedEffects().get_params() == result.estimators["did"].get_params()
        result.estimators["did"] = TwoWayFixedEffects()

        def no_run(*args, **kwargs):
            raise AssertionError("lock() went on to the panel after a class change")

        monkeypatch.setattr(design_module, "_preflight", no_run)
        monkeypatch.setattr(design_module, "_untreated_rows", no_run)
        with pytest.raises(ValueError, match="a DifferenceInDifferences was diagnosed"):
            result.lock("did", data=panel, progress=False)
        if single:
            with pytest.raises(ValueError, match="changed after the diagnosis"):
                result.lock("did")

    @pytest.mark.parametrize("single", [True, False])
    def test_fit_keywords_changed_after_the_diagnosis(self, single):
        panel = make_panel(n_periods=10, seed=85)
        panel["x"] = np.random.default_rng(2).normal(size=len(panel))
        covariates = ["x"]
        estimators = {"did": DifferenceInDifferences()}
        if not single:
            estimators["twfe"] = TwoWayFixedEffects()
        result = run(
            panel,
            estimators,
            cohort_periods=[6],
            n_simulations=5,
            estimator_kwargs={"covariates": covariates},
        )
        # The caller's own list is not the one the results keep.
        covariates.clear()
        assert result.estimator_kwargs == {"covariates": ["x"]}
        lock = result.lock("did", data=panel, progress=False)
        assert lock.estimator_kwargs == {"covariates": ["x"]}
        assert bool(lock.rerun_results) is (not single)
        # Editing the stored keywords is refused.
        result.estimator_kwargs["covariates"].clear()
        with pytest.raises(ValueError, match="estimator_kwargs was changed after"):
            result.lock("did", data=panel, progress=False)

    @pytest.mark.parametrize("single", [True, False])
    def test_column_swapped_for_a_same_named_one_is_refused(self, single):
        panel, _ = diagnosed()
        panel[1] = np.arange(len(panel), dtype=float)
        estimators = {"did": DifferenceInDifferences()}
        if not single:
            estimators["twfe"] = TwoWayFixedEffects()
        result = run(panel, estimators, cohort_periods=[6], n_simulations=5)
        lock = result.lock("did", data=panel, progress=False)
        swapped = panel.copy()
        swapped["1"] = swapped[1]  # the diagnosed values, under a string label
        swapped[1] = 0.0  # the diagnosed column, changed
        with pytest.raises(ValueError, match="equal as strings"):
            result.lock("did", data=swapped, progress=False)
        reconciliation = lock.reconcile(
            DifferenceInDifferences(), outcome="y", unit="unit", time="period", data=swapped
        )
        assert statuses(reconciliation)["data_sha256"] == "deviates"
        assert reconciliation.status == "deviates"

    def test_one_estimator_needs_no_data_and_makes_no_rerun(self):
        panel = make_panel(seed=82)
        # A calendar with gaps cannot be rebuilt from a period count.
        panel["period"] = panel["period"].map(dict(zip(range(1, 9), [1, 2, 4, 5, 7, 8, 10, 11])))
        result = run(panel, [DifferenceInDifferences()], cohort_periods=[8], n_simulations=6)
        lock = result.lock(progress=False)
        assert lock.rerun_results == []
        assert lock.time_periods == [1, 2, 4, 5, 7, 8, 10, 11]
        assert lock.data_sha256 == result.data_sha256
        assert "comparison run (one estimator, nothing was chosen)" in lock.summary()
        pd.testing.assert_frame_equal(
            lock.to_dataframe()[NUMERIC], result.to_dataframe()[NUMERIC], check_dtype=False
        )
        # data is optional here, but it is still verified when given.
        assert result.lock(data=panel) == lock
        changed = panel.copy()
        changed.loc[0, "y"] += 1.0
        with pytest.raises(ValueError, match="not the panel that was diagnosed"):
            result.lock(data=changed)

    def test_non_string_column_label_locks_and_reconciles(self):
        panel, _ = diagnosed()
        panel[1] = 0.5
        result = run(
            panel,
            {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()},
            cohort_periods=[6],
            n_simulations=5,
        )
        assert result.data_columns == ["1", "period", "unit", "y"]
        lock = result.lock("did", data=panel, progress=False)
        reconciliation = lock.reconcile(
            DifferenceInDifferences(), outcome="y", unit="unit", time="period", data=panel
        )
        assert statuses(reconciliation)["data_sha256"] == "match"

    def test_contract(self):
        panel, result = diagnosed()
        lock = result.lock("did", data=panel, progress=False)
        assert isinstance(lock, Diagnostic)
        for name in ("att", "se", "t_stat", "p_value", "conf_int"):
            assert not hasattr(lock, name)
        with pytest.raises(dataclasses.FrozenInstanceError):
            lock.label = "twfe"
        assert lock.label == "did" and lock.estimator_name == "DifferenceInDifferences"
        assert lock.params == _json_value(DifferenceInDifferences().get_params(), "params")
        assert lock.schema_version == DESIGN_LOCK_SCHEMA_VERSION == "1.4"
        text = lock.summary()
        assert "did (DifferenceInDifferences)" in text and lock.sha256 in text
        assert "rerun of the chosen estimator (new placebo draws, same panel)" in text
        assert repr(lock).startswith("DesignLock(label='did'")

    def test_estimand(self):
        panel, result = diagnosed()
        plain = result.lock("did", data=panel, progress=False)
        assert plain.estimand is None and "estimand" not in plain.to_dict()
        assert "Estimand" not in plain.summary()
        text = "The average effect on y of the\nreform, in the units it reached, over its years."
        lock = result.lock("did", data=panel, progress=False, estimand=f" {text} ")
        assert lock.estimand == text.replace("\n", " ")
        assert DesignLock.from_json(lock.to_json()) == lock
        assert lock.sha256 != plain.sha256
        shown = " ".join(lock.summary().split())
        assert f"Estimand (stated, not checked): {lock.estimand}" in shown
        long = result.lock("did", data=panel, progress=False, estimand="word " * 60)
        assert max(map(len, long.summary().splitlines())) == max(
            map(len, plain.summary().splitlines())
        )
        checks = lock.reconcile(
            DifferenceInDifferences(), outcome="y", unit="unit", time="period"
        ).checks
        assert not any("estimand" in check["item"] for check in checks)
        # A file from someone else cannot steer the terminal.
        odd = DesignLock.from_json(
            result.lock(
                "did", data=panel, progress=False, estimand="a \x1b[2Jreal \u202eeffect"
            ).to_json()
        )
        shown = odd.summary()
        assert "real" in shown and "effect" in shown
        assert "\x1b" not in shown and "\u202e" not in shown
        for wrong in ("", " \n", 3, ["y"]):
            with pytest.raises(ValueError, match="estimand must be"):
                result.lock("did", data=panel, progress=False, estimand=wrong)
            with pytest.raises(ValueError, match="estimand must be"):
                DesignLock.from_dict({**lock.to_dict(), "estimand": wrong})
        assert "rerun=True" in repr(lock)


class TestLockSerialization:
    def lock(self, **kwargs):
        panel, result = diagnosed(**kwargs)
        return result.lock("did", data=panel, progress=False)

    def test_json_round_trip(self):
        lock = self.lock()
        text = lock.to_json()
        assert DesignLock.from_json(text) == lock
        assert DesignLock.from_dict(lock.to_dict()) == lock
        payload = json.loads(text)
        assert payload["schema_version"] == DESIGN_LOCK_SCHEMA_VERSION
        # A lock of random assignment leaves out the declared-units fields.
        assert set(payload) == {f.name for f in dataclasses.fields(DesignLock)} - set(
            _DECLARED_LOCK_FIELDS + _OPTIONAL_LOCK_FIELDS
        )
        # The rerun rows are part of what is serialized and hashed.
        assert len(payload["rerun_results"]) == 2
        # to_dict returns copies.
        lock.to_dict()["params"]["alpha"] = 0.5
        assert lock.params["alpha"] == 0.05

    def test_edited_file_fails_the_hash(self):
        payload = self.lock().to_dict()
        payload["n_treated"] += 1
        with pytest.raises(ValueError, match="does not match its sha256"):
            DesignLock.from_dict(payload)
        with pytest.raises(ValueError, match="does not match its sha256"):
            DesignLock.from_json(json.dumps(payload))

    def test_unknown_missing_and_unsupported(self):
        payload = self.lock().to_dict()
        with pytest.raises(ValueError, match=r"unknown key\(s\) \['extra'\]"):
            DesignLock.from_dict({**payload, "extra": 1})
        with pytest.raises(ValueError, match=r"missing key\(s\) \['seed'\]"):
            DesignLock.from_dict({k: v for k, v in payload.items() if k != "seed"})
        with pytest.raises(ValueError, match="schema version '2.0' is not supported"):
            DesignLock.from_dict({**payload, "schema_version": "2.0"})
        with pytest.raises(TypeError, match="dictionary"):
            DesignLock.from_dict([1, 2])

    def test_unreported_mde_is_none(self):
        lock = self.lock()  # no power= target, so no MDE search ran
        assert lock.mde is None
        assert DesignLock.from_json(lock.to_json()).mde is None
        assert all(row["mde"] is None for row in lock.comparison_results)

    def test_reported_mde_round_trips(self):
        panel = make_panel(n_units=40, n_periods=10, noise=0.2, seed=83)
        result = run(
            panel,
            {"did": DifferenceInDifferences(cluster="unit"), "twfe": TwoWayFixedEffects()},
            cohort_periods=[6],
            n_simulations=30,
            power=0.8,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lock = result.lock("twfe", data=panel, progress=False)
        if lock.size_controlled:
            assert lock.mde is not None and lock.mde > 0
        assert DesignLock.from_json(lock.to_json()) == lock

    def test_cell_that_could_not_be_scored_round_trips(self):
        _, result = diagnosed(single=True)
        result.power_results["did"][1] = _failed_cell(1.0, 0.05, "DifferenceInDifferences", 12)
        lock = result.lock("did")
        failed = lock.comparison_results[1]
        for name in ("power", "power_ci_lower", "power_ci_upper", "bias", "rmse", "coverage"):
            assert failed[name] is None
        assert failed["n_simulations"] == 0 and failed["n_simulation_failures"] == 12
        assert DesignLock.from_json(lock.to_json()) == lock
        assert "-" in lock.summary()

    def test_callable_parameter_is_refused(self):
        estimator = DifferenceInDifferences(conley_metric=lambda a, b: np.zeros((len(a), len(b))))
        with pytest.warns(UserWarning, match="cannot be recorded in a design lock"):
            result = run(make_panel(seed=84), {"did": estimator}, n_simulations=3)
        with pytest.raises(ValueError, match=r"params\.conley_metric holds a function"):
            result.lock()

    def test_editing_a_lock_in_place_is_caught(self):
        lock = self.lock()
        lock.params["cluster"] = "unit"
        with pytest.raises(ValueError, match="edited after it was made"):
            lock.to_estimator()
        with pytest.raises(ValueError, match="edited after it was made"):
            lock.reconcile(DifferenceInDifferences(), outcome="y", unit="unit", time="period")


class TestToEstimator:
    @pytest.mark.parametrize(
        "estimator",
        [
            DifferenceInDifferences(cluster="unit"),
            TwoWayFixedEffects(),
            CallawaySantAnna(control_group="not_yet_treated"),
            SunAbraham(),
            ImputationDiD(),
            TwoStageDiD(),
            StackedDiD(kappa_pre=2),
            EfficientDiD(),
        ],
        ids=lambda est: type(est).__name__,
    )
    def test_rebuilds_the_locked_estimator(self, estimator):
        _, result = diagnosed(single=True, n_simulations=3)
        params = _json_value(estimator.get_params(), "params")
        lock = relock(
            result.lock("did", progress=False),
            estimator_name=type(estimator).__name__,
            params=params,
        )
        built = lock.to_estimator()
        assert type(built) is type(estimator)
        assert not getattr(built, "is_fitted_", False)
        assert _json_value(built.get_params(), "params") == params
        reconciliation = lock.reconcile(built, outcome="y", unit="unit", time="period")
        assert reconciliation.status == "match"
        assert not deviating(reconciliation)

    def test_unsupported_class_name_is_refused(self):
        _, result = diagnosed(single=True, n_simulations=3)
        lock = relock(result.lock("did", progress=False), estimator_name="SyntheticDiD")
        with pytest.raises(ValueError, match="not one of"):
            lock.to_estimator()


@pytest.fixture(scope="module")
def staggered():
    """A diagnosed panel and the lock of a staggered-API estimator on it."""
    panel = make_panel(seed=90)
    lock = run(
        panel, {"cs": CallawaySantAnna()}, cohort_periods=[6], n_treated=10, n_simulations=4
    ).lock(progress=False)
    return panel, lock


@pytest.fixture(scope="module")
def two_group():
    """An analysis frame with 0/1 group and post columns, and a DiD lock."""
    panel = make_panel(seed=91)
    lock = run(
        panel,
        {"did": DifferenceInDifferences()},
        cohort_periods=[6],
        n_treated=10,
        n_simulations=4,
    ).lock(progress=False)
    frame = analysis_frame(panel)
    frame["treated"] = (frame["unit"] < 10).astype(int)
    frame["post"] = (frame["period"] >= 9).astype(int)
    return frame, lock


class TestReconcile:
    DATA = ("data_sha256", "n_units", "is_balanced", "n_treated", "n_cohorts", "n_post_by_cohort")

    def reconcile(self, lock, estimator=None, **kwargs):
        estimator = CallawaySantAnna() if estimator is None else estimator
        kwargs.setdefault("outcome", "y")
        kwargs.setdefault("unit", "unit")
        kwargs.setdefault("time", "period")
        return lock.reconcile(estimator, **kwargs)

    def test_matching_analysis_matches(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        estimator = lock.to_estimator()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = estimator.fit(frame, outcome="y", unit="unit", time="period", first_treat="g")
        reconciliation = self.reconcile(lock, estimator, first_treat="g", data=frame, results=fit)
        assert reconciliation.status == "match"
        assert set(statuses(reconciliation).values()) == {"match"}
        assert reconciliation.label == "cs"
        assert reconciliation.lock_sha256 == lock.sha256
        assert isinstance(reconciliation, DesignReconciliationResults)
        assert isinstance(reconciliation, Diagnostic)

    @pytest.mark.parametrize("keys", [{"unit": np.float16}, {"period": np.uint8}])
    def test_unit_and_period_keys_of_any_width(self, keys):
        """Half-precision unit labels and unsigned periods are read exactly in
        the fingerprint and the timing checks."""
        panel = make_panel(seed=90).astype(keys)
        lock = run(
            panel, {"cs": CallawaySantAnna()}, cohort_periods=[6], n_treated=10, n_simulations=4
        ).lock(progress=False)
        frame = analysis_frame(make_panel(seed=90)).astype(keys)
        reconciliation = self.reconcile(lock, first_treat="g", data=frame)
        assert {item: statuses(reconciliation)[item] for item in self.DATA} == {
            item: "match" for item in self.DATA
        }

    def test_never_treated_coded_inf_is_not_a_cohort(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame["g"] = frame["g"].astype(float).replace(0.0, np.inf)
        reconciliation = self.reconcile(lock, first_treat="g", data=frame)
        assert reconciliation.status == "match"

    def test_estimator_class(self, staggered):
        _, lock = staggered
        reconciliation = self.reconcile(lock, SunAbraham())
        assert reconciliation.status == "deviates"
        assert "estimator_name" in deviating(reconciliation)

    def test_one_parameter(self, staggered):
        _, lock = staggered
        reconciliation = self.reconcile(lock, CallawaySantAnna(control_group="not_yet_treated"))
        assert deviating(reconciliation) == {"params.control_group"}
        assert reconciliation.status == "deviates"

    def test_fit_keyword(self, staggered):
        _, lock = staggered
        reconciliation = self.reconcile(lock, estimator_kwargs={"covariates": ["x"]})
        assert deviating(reconciliation) == {"estimator_kwargs.covariates"}

    def test_column_name(self, staggered):
        _, lock = staggered
        assert deviating(self.reconcile(lock, outcome="sales")) == {"outcome"}

    def test_alpha_on_results(self, staggered):
        _, lock = staggered
        estimator = CallawaySantAnna()
        estimator.results_ = types.SimpleNamespace(alpha=0.10)
        reconciliation = self.reconcile(lock, estimator, results=estimator.results_)
        assert deviating(reconciliation) == {"alpha"}
        assert statuses(self.reconcile(lock))["alpha"] == "not_checked"

    def test_results_of_another_estimator_are_refused(self, staggered):
        _, lock = staggered
        with pytest.raises(ValueError, match="not this estimator's results_"):
            self.reconcile(lock, results=types.SimpleNamespace(alpha=0.05))

    def test_changed_pre_period_data(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame.loc[(frame["unit"] == 4) & (frame["period"] == 3), "y"] += 1.0
        reconciliation = self.reconcile(lock, first_treat="g", data=frame)
        assert deviating(reconciliation) == {"data_sha256"}

    def test_unit_count(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame = frame[frame["unit"] != 19]
        reconciliation = self.reconcile(lock, first_treat="g", data=frame)
        # The dropped unit's diagnosed rows are gone too.
        assert deviating(reconciliation) == {"n_units", "data_sha256"}

    def test_treated_count(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel, cohorts=((9, range(9)),))
        assert deviating(self.reconcile(lock, first_treat="g", data=frame)) == {"n_treated"}

    def test_cohort_count(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel, cohorts=((9, range(5)), (10, range(5, 10))))
        reconciliation = self.reconcile(lock, first_treat="g", data=frame)
        # One more cohort also means one more post window.
        assert deviating(reconciliation) == {"n_cohorts", "n_post_by_cohort"}
        rows = {c["item"]: c for c in reconciliation.checks}
        assert rows["n_post_by_cohort"]["locked"] == [3]
        assert rows["n_post_by_cohort"]["realized"] == [3, 2]

    def test_post_window_length(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel, n_new=4)
        reconciliation = self.reconcile(lock, first_treat="g", data=frame)
        assert deviating(reconciliation) == {"n_post_by_cohort"}

    def test_lost_follow_up_shows_as_unbalanced(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame = frame[~((frame["unit"] < 10) & (frame["period"] == 11))]
        reconciliation = self.reconcile(lock, first_treat="g", data=frame)
        assert deviating(reconciliation) == {"is_balanced"}

    def test_adoption_varying_within_unit(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame.loc[(frame["unit"] == 0) & (frame["period"] < 5), "g"] = 0
        reconciliation = self.reconcile(lock, first_treat="g", data=frame)
        assert deviating(reconciliation) == {"n_treated", "n_cohorts", "n_post_by_cohort"}
        rows = {c["item"]: c for c in reconciliation.checks}
        assert rows["n_treated"]["realized"] == "varies within unit"

    def test_missing_columns_deviate_and_do_not_raise(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        reconciliation = self.reconcile(lock, first_treat="nope", data=frame)
        assert deviating(reconciliation) == {"n_treated", "n_cohorts", "n_post_by_cohort"}
        reconciliation = self.reconcile(lock, data=frame.drop(columns="y"))
        assert deviating(reconciliation) == {"data_sha256"}
        reconciliation = self.reconcile(lock, unit="store", data=frame)
        assert deviating(reconciliation) == {"unit", "n_units", "is_balanced"}

    @pytest.mark.parametrize("column", ["unit", "period"])
    def test_missing_identifier_is_never_a_match(self, staggered, column):
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame[column] = frame[column].astype(float)
        # One row after the diagnosed periods loses its identifier, so the
        # diagnosed rows (and their fingerprint) are intact. Counting distinct
        # units alone would still see a complete panel.
        row = (frame["unit"] == 19) & (frame["period"] == frame["period"].max())
        frame.loc[row, column] = np.nan
        reconciliation = self.reconcile(lock, first_treat="g", data=frame)
        assert statuses(reconciliation)["data_sha256"] == "match"
        assert deviating(reconciliation) == {
            "n_units",
            "is_balanced",
            "n_treated",
            "n_cohorts",
            "n_post_by_cohort",
        }
        assert reconciliation.status == "deviates"
        balance = next(c for c in reconciliation.checks if c["item"] == "is_balanced")
        assert balance["realized"] == f"missing values in column(s) ['{column}']"

    @pytest.mark.parametrize("column", ["unit", "period", "g"])
    def test_duplicate_column_label_deviates_and_does_not_raise(self, staggered, column):
        panel, lock = staggered
        frame = analysis_frame(panel)
        doubled = pd.concat([frame, frame[[column]]], axis=1)
        reconciliation = self.reconcile(lock, first_treat="g", data=doubled)
        assert reconciliation.status == "deviates"
        timing = {"n_treated", "n_cohorts", "n_post_by_cohort"}
        panel_items = {"n_units", "is_balanced"} if column != "g" else set()
        assert timing | panel_items <= deviating(reconciliation)
        reason = next(c for c in reconciliation.checks if c["item"] == "n_treated")["realized"]
        assert reason == f"column label '{column}' appears 2 times in data"

    @pytest.mark.parametrize(
        "column, items",
        [("treated", {"n_treated", "n_cohorts"}), ("post", {"n_post_by_cohort"})],
    )
    def test_duplicate_group_or_post_label_deviates(self, two_group, column, items):
        frame, lock = two_group
        doubled = pd.concat([frame, frame[[column]]], axis=1)
        reconciliation = self.reconcile(
            lock, DifferenceInDifferences(), treatment="treated", post="post", data=doubled
        )
        assert reconciliation.status == "deviates"
        assert items <= deviating(reconciliation)
        reason = next(c for c in reconciliation.checks if c["item"] == sorted(items)[0])
        assert reason["realized"] == f"column label '{column}' appears 2 times in data"

    def test_what_is_not_checked(self, staggered):
        panel, lock = staggered
        without_data = statuses(self.reconcile(lock))
        assert all(without_data[item] == "not_checked" for item in self.DATA)
        assert self.reconcile(lock).status == "match"
        with_data = statuses(self.reconcile(lock, data=analysis_frame(panel)))
        for item in ("n_treated", "n_cohorts", "n_post_by_cohort"):
            assert with_data[item] == "not_checked"
        for item in ("data_sha256", "n_units", "is_balanced"):
            assert with_data[item] == "match"

    def test_integer_outcome_stored_as_float_still_matches(self):
        panel = make_panel(seed=92)
        panel["y"] = np.round(panel["y"] * 10).astype(int)
        lock = run(panel, [DifferenceInDifferences()], n_simulations=3).lock(progress=False)
        frame = analysis_frame(panel)
        frame.loc[frame["period"] > 8, "y"] = np.nan
        assert frame["y"].dtype == float
        reconciliation = self.reconcile(lock, DifferenceInDifferences(), data=frame)
        assert statuses(reconciliation)["data_sha256"] == "match"

    def test_unserializable_realized_parameter_deviates(self, staggered, two_group):
        _, lock = staggered
        reconciliation = self.reconcile(lock, CallawaySantAnna(epv_threshold=np.inf))
        assert deviating(reconciliation) == {"params.epv_threshold"}
        rows = {c["item"]: c for c in reconciliation.checks}
        assert rows["params.epv_threshold"]["realized"] == "inf"
        _, did_lock = two_group
        estimator = DifferenceInDifferences(conley_metric=lambda a, b: None)
        assert deviating(self.reconcile(did_lock, estimator)) == {"params.conley_metric"}

    def test_two_group_design(self, two_group):
        frame, lock = two_group
        estimator = DifferenceInDifferences()
        reconciliation = self.reconcile(
            lock, estimator, treatment="treated", post="post", data=frame
        )
        assert reconciliation.status == "match"
        assert not [s for s in statuses(reconciliation).values() if s == "deviates"]
        without_post = statuses(self.reconcile(lock, estimator, treatment="treated", data=frame))
        assert without_post["n_post_by_cohort"] == "not_checked"
        assert without_post["n_treated"] == "match"

    def test_two_group_structure(self, two_group):
        frame, lock = two_group
        estimator = DifferenceInDifferences()
        varying = frame.copy()
        varying.loc[(varying["unit"] == 0) & (varying["period"] < 9), "treated"] = 0
        reconciliation = self.reconcile(
            lock, estimator, treatment="treated", post="post", data=varying
        )
        assert deviating(reconciliation) == {"n_treated", "n_cohorts"}
        staggered_post = frame.copy()
        staggered_post.loc[
            (staggered_post["unit"] == 0) & (staggered_post["period"] == 9), "post"
        ] = 0
        reconciliation = self.reconcile(
            lock, estimator, treatment="treated", post="post", data=staggered_post
        )
        assert deviating(reconciliation) == {"n_post_by_cohort"}
        rows = {c["item"]: c for c in reconciliation.checks}
        assert rows["n_post_by_cohort"]["realized"] == "varies within period"

    def test_argument_rules(self, two_group):
        frame, lock = two_group
        with pytest.raises(ValueError, match="not both"):
            self.reconcile(lock, first_treat="g", treatment="treated", data=frame)
        with pytest.raises(TypeError, match="estimator instance"):
            self.reconcile(lock, "DifferenceInDifferences")
        with pytest.raises(TypeError, match="DataFrame"):
            self.reconcile(lock, DifferenceInDifferences(), data=[1, 2])

    def test_the_two_parts_of_the_status(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        other = CallawaySantAnna(control_group="not_yet_treated")
        fewer = frame[frame["unit"] != frame["unit"].max()]

        def parts(estimator=None, **kwargs):
            found = self.reconcile(lock, *([estimator] if estimator else []), **kwargs)
            both = found.choices_status, found.design_status
            assert (found.status == "deviates") == ("deviates" in both)
            as_dict = found.to_dict()
            assert (as_dict["choices_status"], as_dict["design_status"]) == both
            return both

        assert parts(first_treat="g", data=frame) == ("match", "match")
        assert parts(other, first_treat="g", data=frame) == ("deviates", "match")
        assert parts(first_treat="g", data=fewer) == ("match", "deviates")
        assert parts(other, first_treat="g", data=fewer) == ("deviates", "deviates")
        assert parts() == ("match", "not_checked")
        text = self.reconcile(lock, data=frame).summary()
        assert "Analysis choices:        match - 1 not checked" in text
        assert "Data and design:         match - 3 not checked" in text
        assert "Data and design:         not_checked\n" in self.reconcile(lock).summary()

    def test_a_keyword_at_its_default_is_the_same_call(self, staggered):
        _, lock = staggered

        def check(made, kwargs):
            found = self.reconcile(made, estimator_kwargs=kwargs)
            (row,) = [c for c in found.checks if c["item"] == "estimator_kwargs.covariates"]
            assert found.choices_status == found.status == row["status"]
            return row["status"]

        explicit = relock(lock, estimator_kwargs={"covariates": None})
        adjusted = relock(lock, estimator_kwargs={"covariates": ["x"]})
        assert check(lock, {"covariates": None}) == "match"
        assert check(explicit, {}) == "match"
        assert check(explicit, {"covariates": None}) == "match"
        assert check(lock, {"covariates": ["x"]}) == "deviates"
        assert check(adjusted, {}) == "deviates"
        assert check(adjusted, {"covariates": None}) == "deviates"
        # A name that fit() does not have is never a default.
        found = self.reconcile(lock, estimator_kwargs={"nope": None})
        assert deviating(found) == {"estimator_kwargs.nope"}

    def test_a_column_that_the_lock_passes_has_no_default(self, two_group):
        """DifferenceInDifferences.fit has unit=None, and the lock passes its unit column."""
        frame, lock = two_group
        declared = dict(treatment="treated", post="post", data=frame)
        for kwargs, expected in (
            ({"unit": None}, {"estimator_kwargs.unit"}),
            ({"covariates": None}, set()),
        ):
            found = self.reconcile(
                lock, DifferenceInDifferences(), estimator_kwargs=kwargs, **declared
            )
            assert deviating(found) == expected
            assert found.choices_status == ("deviates" if expected else "match")

    def test_every_item_belongs_to_one_part(self, staggered):
        _, lock = staggered
        design_items = {
            "data_sha256",
            "n_units",
            "is_balanced",
            "n_treated",
            "n_cohorts",
            "n_post_by_cohort",
            "treated_units",
            "n_pre",
        }
        lock = relock(lock, estimator_kwargs={"covariates": ["x"]})
        items = {check["item"] for check in self.reconcile(lock).checks}
        assert "estimator_kwargs.covariates" in items
        chosen = {item for item in items if _is_choice(item)}
        assert items - chosen == design_items - {"treated_units", "n_pre"}
        assert not any(_is_choice(item) for item in design_items)

    def test_design_differences(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)

        def differences(data, **kwargs):
            found = self.reconcile(lock, data=data, **kwargs)
            return {r.pop("item"): r for r in found._design_differences()}, found

        last = frame["unit"].max()
        records, _ = differences(frame[frame["unit"] != last])
        assert records == {
            "data_sha256": {},
            "n_units": {"locked": lock.n_units, "realized": lock.n_units - 1},
        }
        records, _ = differences(frame.drop(index=frame.index[-1]))
        assert records["is_balanced"] == {"locked": True, "realized": False}
        # A changed fingerprint and one that could not be read are both texts.
        records, found = differences(frame.drop(columns="y"))
        assert records == {"data_sha256": {"explained": True}}
        # Without the field (a result of an older version) nothing is claimed.
        old = pickle.loads(pickle.dumps(found))
        del old.__dict__["_explained"]
        assert old._design_differences() == [{"item": "data_sha256", "explained": True}]
        records, found = differences(frame, first_treat="nope")
        assert set(records) == {"n_treated", "n_cohorts", "n_post_by_cohort"}
        assert all(record == {"explained": True} for record in records.values())
        assert "nope" not in json.dumps(found._design_differences())

    @pytest.mark.parametrize("n, kept", [(20, True), (21, False)])
    def test_a_long_list_of_counts_is_named_only(self, n, kept):
        row = {"item": "n_post_by_cohort", "locked": [1], "realized": [2] * n}
        found = DesignReconciliationResults(
            "deviates", [dict(row, status="deviates")], "cs", "ab", _explained=frozenset()
        )
        assert found._design_differences() == [row if kept else {"item": "n_post_by_cohort"}]

    def test_results_contract(self, staggered):
        _, lock = staggered
        reconciliation = self.reconcile(lock, CallawaySantAnna(control_group="not_yet_treated"))
        frame = reconciliation.to_dataframe()
        assert list(frame.columns) == ["item", "locked", "realized", "status"]
        assert len(frame) == len(reconciliation.checks)
        assert frame.loc[0, "item"] == "estimator_name"
        as_dict = reconciliation.to_dict()
        assert as_dict["status"] == "deviates" and as_dict["lock_sha256"] == lock.sha256
        json.dumps(as_dict)
        text = reconciliation.summary()
        assert "deviates" in text and "params.control_group" in text
        assert "1 deviate" in text
        assert repr(reconciliation).startswith("DesignReconciliationResults(status='deviates'")
        for name in ("att", "se", "t_stat", "p_value", "conf_int"):
            assert not hasattr(reconciliation, name)

    def test_status_is_never_shown_without_the_checks_not_run(self, staggered):
        frame, lock = staggered
        analysis = analysis_frame(frame)
        # No data and no results: seven checks are not run.
        partial = self.reconcile(lock)
        skipped = sum(1 for check in partial.checks if check["status"] == "not_checked")
        assert partial.status == "match" and skipped == 7
        assert f"match - {skipped} not checked" in partial.summary()
        assert f"not_checked={skipped}, declared=True)" in repr(partial)
        assert "does not\nsay when the design was fixed" in partial.summary()
        # Everything passed: nothing is left unchecked and the status stands alone.
        estimator = lock.to_estimator()
        fit = estimator.fit(analysis, outcome="y", unit="unit", time="period", first_treat="g")
        full = self.reconcile(lock, estimator, first_treat="g", data=analysis, results=fit)
        assert full.status == "match"
        assert "not checked" not in full.summary().split("Checks:")[0]
        assert "not_checked=0, declared=True)" in repr(full)


class TestFit:
    """``DesignLock.fit``: the locked analysis, fitted and reconciled in one call."""

    def test_staggered_estimator_matches_and_equals_the_fit_by_hand(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reconciliation = lock.fit(frame, first_treat="g")
            by_hand = lock.to_estimator().fit(
                frame, outcome="y", unit="unit", time="period", first_treat="g"
            )
        assert isinstance(reconciliation, DesignReconciliationResults)
        assert reconciliation.status == "match"
        assert set(statuses(reconciliation).values()) == {"match"}
        assert reconciliation.declared is False
        assert type(reconciliation.results).__name__ == "CallawaySantAnnaResults"
        np.testing.assert_allclose(reconciliation.results.att, by_hand.att)
        np.testing.assert_allclose(reconciliation.results.se, by_hand.se)

    def test_two_group_estimator(self, two_group):
        frame, lock = two_group
        reconciliation = lock.fit(frame, treatment="treated", post="post")
        by_hand = lock.to_estimator().fit(
            frame, outcome="y", treatment="treated", post="post", unit="unit"
        )
        assert reconciliation.status == "match"
        assert reconciliation.declared is False
        np.testing.assert_allclose(reconciliation.results.att, by_hand.att)
        np.testing.assert_allclose(reconciliation.results.se, by_hand.se)

    def covariate_lock(self):
        panel = make_panel(seed=92)
        panel["x"] = np.random.default_rng(3).normal(size=len(panel))
        lock = run(
            panel,
            {"did": DifferenceInDifferences()},
            cohort_periods=[6],
            n_treated=10,
            n_simulations=4,
            estimator_kwargs={"covariates": ["x"]},
        ).lock(progress=False)
        frame = analysis_frame(panel)
        frame["x"] = np.concatenate(
            [panel["x"].to_numpy(), np.random.default_rng(4).normal(size=len(frame) - len(panel))]
        )
        frame["treated"] = (frame["unit"] < 10).astype(int)
        frame["post"] = (frame["period"] >= 9).astype(int)
        return frame, lock

    def test_locked_fit_keywords_reach_the_fit(self):
        frame, lock = self.covariate_lock()
        reconciliation = lock.fit(frame, treatment="treated", post="post")
        columns = dict(outcome="y", treatment="treated", post="post", unit="unit")
        with_x = DifferenceInDifferences().fit(frame, covariates=["x"], **columns)
        without_x = DifferenceInDifferences().fit(frame, **columns)
        assert reconciliation.status == "match"
        np.testing.assert_allclose(reconciliation.results.att, with_x.att)
        assert abs(reconciliation.results.att - without_x.att) > 1e-8

    def test_estimator_error_propagates(self):
        frame, lock = self.covariate_lock()
        columns = dict(outcome="y", treatment="treated", post="post", unit="unit")
        without_column = frame.drop(columns="x")
        with pytest.raises(Exception) as by_hand:
            DifferenceInDifferences().fit(without_column, covariates=["x"], **columns)
        with pytest.raises(type(by_hand.value)) as from_lock:
            lock.fit(without_column, treatment="treated", post="post")
        assert str(from_lock.value) == str(by_hand.value)

    def test_column_arguments_by_family(self, staggered, two_group):
        panel, cs_lock = staggered
        frame = analysis_frame(panel)
        with pytest.raises(ValueError, match="pass first_treat="):
            cs_lock.fit(frame)
        with pytest.raises(ValueError, match="pass first_treat="):
            cs_lock.fit(frame, first_treat="g", post="post")
        with pytest.raises(ValueError, match="pass first_treat="):
            cs_lock.fit(frame, treatment="treated", post="post")
        two_group_frame, did_lock = two_group
        with pytest.raises(ValueError, match="pass treatment= and post="):
            did_lock.fit(two_group_frame, treatment="treated")
        with pytest.raises(ValueError, match="pass treatment= and post="):
            did_lock.fit(two_group_frame, first_treat="g")
        with pytest.raises(ValueError, match="pass treatment= and post="):
            did_lock.fit(two_group_frame, treatment="treated", post="post", first_treat="g")

    def test_refusals(self, staggered):
        panel, lock = staggered
        with pytest.raises(TypeError, match="DataFrame"):
            lock.fit(analysis_frame(panel).to_numpy(), first_treat="g")
        tampered = dataclasses.replace(lock, alpha=0.10)
        with pytest.raises(ValueError, match="sha256"):
            tampered.fit(analysis_frame(panel), first_treat="g")

    def test_realized_design_can_still_deviate(self, staggered):
        panel, lock = staggered
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fewer = analysis_frame(panel)
            fewer = fewer[fewer["unit"] != fewer["unit"].max()]
            reconciliation = lock.fit(fewer, first_treat="g")
            assert reconciliation.declared is False
            assert reconciliation.status == "deviates"
            assert {"n_units", "data_sha256"} <= deviating(reconciliation)
            changed = analysis_frame(panel)
            changed.loc[0, "y"] += 1.0
            assert deviating(lock.fit(changed, first_treat="g")) == {"data_sha256"}
        # Everything the analyst could have declared is the lock's by construction.
        configuration = {
            item: status
            for item, status in statuses(reconciliation).items()
            if item.startswith(("estimator", "params.")) or item in ("outcome", "unit", "time")
        }
        assert set(configuration.values()) == {"match"}

    def test_reconcile_keeps_the_results_it_was_given(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        estimator = lock.to_estimator()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = estimator.fit(frame, outcome="y", unit="unit", time="period", first_treat="g")
        columns = dict(outcome="y", unit="unit", time="period", first_treat="g")
        declared = lock.reconcile(estimator, data=frame, results=fit, **columns)
        assert declared.results is fit and declared.declared is True
        assert lock.reconcile(estimator, data=frame, **columns).results is None

    def test_contract(self, staggered):
        panel, lock = staggered
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = lock.fit(analysis_frame(panel), first_treat="g")
        declared = lock.reconcile(lock.to_estimator(), outcome="y", unit="unit", time="period")
        assert fitted.to_dict()["declared"] is False and declared.to_dict()["declared"] is True
        assert "results" not in fitted.to_dict()
        json.dumps(fitted.to_dict())
        assert "declared=False)" in repr(fitted)
        assert "fitted from the lock" in fitted.summary()
        assert "what was declared to reconcile()" not in fitted.summary()
        assert "declared to reconcile()" in declared.summary()
        for text in (fitted.summary(), declared.summary()):
            assert "say when the design was fixed" in text.replace("\n", " ")
            assert "pre-specified" not in text


# ---------------------------------------------------------------------------
# Declared treated units: placebo dates and the random-units check
# ---------------------------------------------------------------------------

DECLARED = [0, 1, 2, 3, 4]
# make_panel(n_periods=40) has periods 1..40; adoption period 39 leaves two
# post periods, and with n_pre=4 the placebo dates are periods 5..39 (35).
N_DATES = 35
# Draws of the random-units check in these tests (the minimum at alpha = 0.05
# is 81), and a seed at which the fixtures below pass that check.
N_DRAWS = 90
DATES_SEED = 7


def dates_panel(seed=50, slope=0.0, **kwargs):
    panel = make_panel(n_units=20, n_periods=40, seed=seed, **kwargs)
    if slope:
        declared = panel["unit"].isin(DECLARED)
        panel.loc[declared, "y"] += slope * panel.loc[declared, "period"]
    return panel


def run_dates(panel, estimators, **kwargs):
    kwargs.setdefault("cohort_periods", [39])
    kwargs.setdefault("treated_units", DECLARED)
    kwargs.setdefault("n_pre", 4)
    kwargs.setdefault("n_simulations", N_DRAWS)
    kwargs.setdefault("seed", DATES_SEED)
    kwargs.setdefault("progress", False)
    return diagnose_design(panel, "y", "unit", "period", estimators, **kwargs)


def hand_fit(panel, date, treated=DECLARED, n_pre=4, n_post=2, effect=0.0):
    """Fit DifferenceInDifferences by hand on the window of one placebo date."""
    periods = np.sort(panel["period"].unique())
    position = int(np.searchsorted(periods, date))
    window = periods[position - n_pre : position + n_post]
    frame = panel[panel["period"].isin(window)].copy()
    frame["d"] = frame["unit"].isin(list(treated)).astype(int)
    frame["post"] = (frame["period"] >= date).astype(int)
    frame.loc[(frame["d"] == 1) & (frame["post"] == 1), "y"] += effect
    return DifferenceInDifferences().fit(
        frame, outcome="y", treatment="d", post="post", unit="unit"
    )


def hand_fits(panel, dates, effect=0.0):
    return [hand_fit(panel, date, effect=effect) for date in dates]


def units_estimates(result, label):
    return np.array([r["estimate"] for r in result._units_cells[label].simulation_results])


class TestTreatedUnits:
    def test_cells_equal_a_hand_loop_over_the_dates(self):
        panel = dates_panel()
        result = run_dates(panel, [DifferenceInDifferences()], effect_sizes=[0.7])
        dates = list(range(39, 4, -1))  # most recent first
        assert len(dates) == N_DATES
        for index, effect in enumerate([0.0, 0.7]):
            cell = result.power_results["DifferenceInDifferences"][index]
            fits = hand_fits(panel, dates, effect=effect)
            rows = cell.simulation_results
            np.testing.assert_allclose([r["estimate"] for r in rows], [f.att for f in fits])
            np.testing.assert_allclose([r["se"] for r in rows], [f.se for f in fits])
            np.testing.assert_allclose([r["p_value"] for r in rows], [f.p_value for f in fits])
            assert [r["rejected"] for r in rows] == [bool(f.p_value < 0.05) for f in fits]
            covered = [f.conf_int[0] <= effect <= f.conf_int[1] for f in fits]
            np.testing.assert_allclose(cell.coverage, np.mean(covered))
            np.testing.assert_allclose(
                cell.rejection_rate, np.mean([f.p_value < 0.05 for f in fits])
            )
            np.testing.assert_allclose(cell.mean_estimate, np.mean([f.att for f in fits]))
            np.testing.assert_allclose(cell.std_estimate, np.std([f.att for f in fits], ddof=1))
            np.testing.assert_allclose(cell.mean_se, np.mean([f.se for f in fits]))
            assert cell.n_simulations == N_DATES
            assert cell.n_simulation_failures == 0
            assert cell.true_effect == effect
            assert cell.estimator_name == "DifferenceInDifferences"

    def test_every_date_is_used_whatever_n_simulations_is(self):
        panel = dates_panel()
        for n_simulations in (81, 200):
            result = run_dates(panel, [DifferenceInDifferences()], n_simulations=n_simulations)
            assert result.power_results["DifferenceInDifferences"][0].n_simulations == N_DATES
            assert result._units_cells["DifferenceInDifferences"].n_simulations == n_simulations

    def test_power_se_and_interval_are_not_reported(self):
        result = run_dates(dates_panel(), [DifferenceInDifferences()], effect_sizes=[1.0])
        for cell in result.power_results["DifferenceInDifferences"]:
            assert np.isnan(cell.power_se)
            assert np.all(np.isnan(cell.power_ci))
            assert np.isfinite(cell.power)

    def test_all_eight_shift_by_exactly_the_injected_effect(self):
        candidates = [cls() for cls in ALL_EIGHT if cls is not StackedDiD]
        candidates.append(StackedDiD(kappa_pre=3, kappa_post=1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_dates(dates_panel(seed=51), candidates, effect_sizes=[2.0])
        assert len(result.power_results) == 8
        for label, cells in result.power_results.items():
            assert cells[0].n_simulations == N_DATES, label
            np.testing.assert_allclose(
                estimates(result, label, 1) - estimates(result, label, 0), 2.0, atol=1e-10
            )
            null_se = [r["se"] for r in cells[0].simulation_results]
            shifted_se = [r["se"] for r in cells[1].simulation_results]
            np.testing.assert_allclose(shifted_se, null_se, rtol=1e-10)
            assert result._units_cells[label].n_simulations == N_DRAWS, label

    def test_mde_is_the_larger_direction_read_from_the_intervals(self):
        panel = dates_panel(slope=0.05)  # the declared units drift upward
        result = run_dates(panel, [DifferenceInDifferences()], power=0.8)
        fits = hand_fits(panel, list(range(39, 4, -1)))
        lower = np.array([f.conf_int[0] for f in fits])
        upper = np.array([f.conf_int[1] for f in fits])
        k = int(np.ceil(0.8 * N_DATES))
        positive = np.sort(-lower)[k - 1]
        negative = np.sort(upper)[k - 1]
        assert negative > positive  # an upward lean makes negative effects harder
        assert result.size_controlled["DifferenceInDifferences"] is True
        np.testing.assert_allclose(
            result.mde["DifferenceInDifferences"], negative * (1 + 1e-6), rtol=1e-12
        )
        assert result.mde_results == {}
        assert result.power_results["DifferenceInDifferences"][0].mean_estimate > 0.1

    def test_mde_is_withheld_when_the_size_check_fails(self):
        result = run_dates(dates_panel(seed=51, slope=1.0), [DifferenceInDifferences()], power=0.8)
        assert result._size_checks["DifferenceInDifferences"]["dates"] is False
        assert result.size_controlled["DifferenceInDifferences"] is False
        assert np.isnan(result.mde["DifferenceInDifferences"])
        assert result.power_results["DifferenceInDifferences"][0].rejection_rate > 0.5

    def test_no_mde_without_power(self):
        result = run_dates(dates_panel(), [DifferenceInDifferences()])
        assert np.isnan(result.mde["DifferenceInDifferences"])

    def test_tuple_and_array_are_accepted(self):
        panel = dates_panel()
        reference = run_dates(panel, [DifferenceInDifferences()])
        for declared in (tuple(DECLARED), np.array(DECLARED)):
            other = run_dates(panel, [DifferenceInDifferences()], treated_units=declared)
            np.testing.assert_allclose(
                estimates(other, "DifferenceInDifferences"),
                estimates(reference, "DifferenceInDifferences"),
            )
            assert other.treated_units == DECLARED

    def test_string_unit_identifiers(self):
        panel = dates_panel()
        named = panel.assign(unit=panel["unit"].map(lambda u: f"m{u:02d}"))
        result = run_dates(
            named,
            [DifferenceInDifferences()],
            treated_units=["m00", "m01", "m02", "m03", "m04"],
        )
        reference = run_dates(panel, [DifferenceInDifferences()])
        np.testing.assert_allclose(
            estimates(result, "DifferenceInDifferences"),
            estimates(reference, "DifferenceInDifferences"),
        )
        # The random units are drawn by position in the sorted units, so the
        # draws do not depend on how the units are named.
        np.testing.assert_allclose(
            units_estimates(result, "DifferenceInDifferences"),
            units_estimates(reference, "DifferenceInDifferences"),
        )

    @pytest.mark.parametrize("as_array", [False, True])
    def test_timestamp_unit_identifiers(self, as_array):
        panel = dates_panel()
        stamps = pd.Timestamp("2020-01-01") + pd.to_timedelta(panel["unit"], unit="D")
        named = panel.assign(unit=stamps)
        declared = [pd.Timestamp("2020-01-01") + pd.Timedelta(days=u) for u in DECLARED]
        treated = np.array(declared, dtype="datetime64[ns]") if as_array else declared
        result = run_dates(named, [DifferenceInDifferences()], treated_units=treated)
        reference = run_dates(panel, [DifferenceInDifferences()])
        assert result.treated_units == declared
        assert result.n_treated == 5
        for read in (estimates, units_estimates):
            np.testing.assert_allclose(
                read(result, "DifferenceInDifferences"),
                read(reference, "DifferenceInDifferences"),
            )
        # A timestamp that is not a unit is named, whichever container holds it.
        missing = pd.Timestamp("2021-06-01")
        other = np.array([missing], dtype="datetime64[ns]") if as_array else [missing]
        with pytest.raises(ValueError, match="not units of the untreated panel"):
            run_dates(named, [DifferenceInDifferences()], treated_units=other)

    def test_identifiers_are_matched_exactly(self):
        """A declared identifier is never coerced into another unit's."""
        big = 2**53
        panel = dates_panel()
        # Units 0..17 keep their ids; the last two get adjacent large integers.
        ids = panel["unit"].map(lambda u: {18: big, 19: big + 1}.get(u, u))
        named = panel.assign(unit=ids).sort_values(["unit", "period"])
        exact = run_dates(named, [DifferenceInDifferences()], treated_units=[1, big])
        assert exact.treated_units == [1, big]
        # A float 1.0 is unit 1; mixing it with a large integer must not turn
        # 2**53 into its neighbour, which a common float type would do.
        mixed = run_dates(named, [DifferenceInDifferences()], treated_units=[1.0, big])
        assert mixed.treated_units == [1, big]
        np.testing.assert_allclose(
            estimates(mixed, "DifferenceInDifferences"),
            estimates(exact, "DifferenceInDifferences"),
        )
        other = run_dates(named, [DifferenceInDifferences()], treated_units=[1, big + 1])
        assert other.treated_units == [1, big + 1]
        assert not np.allclose(
            estimates(other, "DifferenceInDifferences"),
            estimates(exact, "DifferenceInDifferences"),
        )
        # Two spellings of one unit are a duplicate, not two units.
        with pytest.raises(ValueError, match="duplicates"):
            run_dates(named, [DifferenceInDifferences()], treated_units=[1, 1.0])
        # A value that equals no identifier exactly is unknown.
        with pytest.raises(ValueError, match="not units of the untreated panel: 1.5"):
            run_dates(named, [DifferenceInDifferences()], treated_units=[1.5, big])
        with pytest.raises(ValueError, match="not units of the untreated panel"):
            run_dates(named, [DifferenceInDifferences()], treated_units=[[1, 2], big])

    def test_row_order_invariant(self):
        panel = dates_panel()
        shuffled = run_dates(panel.sample(frac=1.0, random_state=3), [DifferenceInDifferences()])
        ordered = run_dates(panel, [DifferenceInDifferences()])
        for read in (estimates, units_estimates):
            np.testing.assert_allclose(
                read(shuffled, "DifferenceInDifferences"),
                read(ordered, "DifferenceInDifferences"),
            )

    def test_truncation_at_the_earliest_real_adoption(self):
        panel = make_panel(n_units=20, n_periods=50, seed=52)
        panel["ft"] = np.where(panel["unit"] == 19, 41, 0)
        clean = panel[panel["period"] < 41].drop(columns="ft")
        poisoned = panel.copy()
        poisoned.loc[poisoned["period"] >= 41, "y"] = np.nan
        result = run_dates(poisoned, [DifferenceInDifferences()], first_treat="ft")
        reference = run_dates(clean, [DifferenceInDifferences()])
        assert result.n_periods == 40
        assert result.n_dropped == 20 * 10
        assert result.power_results["DifferenceInDifferences"][0].n_simulations == N_DATES
        for read in (estimates, units_estimates):
            np.testing.assert_allclose(
                read(result, "DifferenceInDifferences"),
                read(reference, "DifferenceInDifferences"),
            )

    def test_results_record_the_declared_design(self):
        result = run_dates(dates_panel(), [DifferenceInDifferences()], power=0.8)
        assert result.treated_units == DECLARED
        assert result.n_pre == 4
        assert result.n_treated == 5
        assert result.treatment_fraction is None
        assert result.resample_units is False
        assert result.seed == DATES_SEED
        assert result.event_study is False
        payload = result.to_dict()
        assert payload["treated_units"] == DECLARED
        assert payload["n_pre"] == 4
        assert payload["seed"] == DATES_SEED
        json.dumps(payload)
        np.testing.assert_allclose(result._n_effective["DifferenceInDifferences"], N_DATES / 6)
        assert result._size_checks["DifferenceInDifferences"] == {"dates": True, "units": True}

    def test_recent_half_of_the_dates_is_shown_next_to_the_mde(self):
        panel = dates_panel()
        result = run_dates(panel, [DifferenceInDifferences()], power=0.8)
        label = "DifferenceInDifferences"
        fits = hand_fits(panel, list(range(39, 21, -1)))  # the 18 most recent dates
        lower = np.array([f.conf_int[0] for f in fits])
        upper = np.array([f.conf_int[1] for f in fits])
        k = int(np.ceil(0.8 * 18))
        expected = max(np.sort(-lower)[k - 1], np.sort(upper)[k - 1]) * (1 + 1e-6)
        np.testing.assert_allclose(result._recent_mde[label], expected, rtol=1e-12)
        text = result.summary()
        assert "Does the history resemble the campaign period?" in text
        assert f"{result.mde[label]:.4g}" in text and f"{expected:.4g}" in text
        assert "not checked by injection" in text
        # Nothing is shown when no MDE is reported.
        for other in (
            run_dates(panel, [DifferenceInDifferences()]),
            run_dates(dates_panel(seed=51, slope=1.0), [DifferenceInDifferences()], power=0.8),
        ):
            assert other._recent_mde == {}
            assert "Does the history resemble" not in other.summary()

    def test_a_late_jump_in_variability_shows_in_the_recent_half(self):
        """The pooled MDE assumes the history resembles the campaign period;
        when the outcome turns much noisier near the end it is far too small,
        and the recent-half value says so."""
        panel = dates_panel()
        rng = np.random.default_rng(0)
        late = panel["period"] > 34  # six of the 35 placebo windows reach these periods
        panel.loc[late, "y"] += 9.0 * rng.normal(size=int(late.sum()))
        result = run_dates(panel, [DifferenceInDifferences()], power=0.8)
        label = "DifferenceInDifferences"
        assert result.size_controlled[label] is True
        assert result._recent_mde[label] > 2.0 * result.mde[label]
        calm = run_dates(dates_panel(), [DifferenceInDifferences()], power=0.8)
        assert 0.8 < calm._recent_mde[label] / calm.mde[label] < 1.25

    def test_summary_shows_both_checks(self):
        text = run_dates(dates_panel(), [DifferenceInDifferences()], power=0.8).summary()
        assert "Design Diagnosis (declared treated units; experimental)" in text
        assert "Declared treated units:          5" in text
        assert "Periods per fit (pre + post):    4 + 2" in text
        assert f"Seed (random-units draws):       {DATES_SEED}" in text
        assert "Checks behind 'Size OK'" in text
        assert "Placebo-date check" in text
        assert "Random-units check (5 units drawn at random" in text
        dates_bound = 0.05 + 1.96 * np.sqrt(0.05 * 0.95 / (N_DATES / 6))
        units_bound = 0.05 + 1.96 * np.sqrt(0.05 * 0.95 / N_DRAWS)
        assert f"{dates_bound:.1%}" in text
        assert f"{units_bound:.1%}" in text
        assert "'Size OK' needs both" in text
        assert "Experimental: this mode may change" in text
        assert "chosen by comparing sets on this" in text
        assert "Units resampled:" not in text
        assert "assigned at random, so these runs test inference" not in text
        checks = text[text.index("Checks behind") :]
        assert all(len(line) <= 78 for line in checks.splitlines())

    def test_random_assignment_summary_is_unchanged(self):
        text = run(make_panel(seed=53), [DifferenceInDifferences()]).summary()
        assert "placebo assignments on the supplied panel" in text
        assert "assigned at random" in text
        assert "Seed:" in text
        assert "Checks behind 'Size OK'" not in text
        assert "experimental" not in text

    def test_pickle_round_trip(self):
        import pickle

        result = run_dates(dates_panel(), [DifferenceInDifferences()], power=0.8)
        copy_ = pickle.loads(pickle.dumps(result))
        pd.testing.assert_frame_equal(copy_.to_dataframe(), result.to_dataframe())
        assert copy_.treated_units == DECLARED
        assert copy_.summary() == result.summary()

    def test_pickle_from_before_the_fields_existed(self):
        result = run(make_panel(seed=54), [DifferenceInDifferences()])
        state = dict(result.__dict__)
        for name in (
            "treated_units",
            "n_pre",
            "_n_effective",
            "_units_cells",
            "_size_checks",
            "_recent_mde",
        ):
            del state[name]
        old = DesignDiagnosisResults.__new__(DesignDiagnosisResults)
        old.__setstate__(state)
        assert old.treated_units is None
        assert old.n_pre is None
        assert old._n_effective == {}
        assert old._units_cells == {}
        assert old._size_checks == {}
        assert old._recent_mde == {}
        assert old.summary() == result.summary()

    def test_planning_consumers_need_the_event_study(self):
        from diff_diff import HonestDiD, PreTrendsPower

        result = run_dates(dates_panel(), [CallawaySantAnna()])
        with pytest.raises(ValueError, match="holds no placebo event study"):
            PreTrendsPower().fit(result)
        with pytest.raises(ValueError, match="holds no placebo event study"):
            HonestDiD().power_by_M(result)

    def test_default_resampling_under_random_assignment_is_unchanged(self):
        panel = make_panel(seed=55)
        assert run(panel, [DifferenceInDifferences()]).resample_units is True
        assert run(panel, [DifferenceInDifferences()], resample_units=True).resample_units is True
        assert run(panel, [DifferenceInDifferences()], resample_units=False).resample_units is False
        np.testing.assert_allclose(
            estimates(run(panel, [DifferenceInDifferences()]), "DifferenceInDifferences"),
            estimates(
                run(panel, [DifferenceInDifferences()], resample_units=True),
                "DifferenceInDifferences",
            ),
        )


class TestTreatedUnitsRandomUnitsCheck:
    """The check that assigns the same number of units at random."""

    label = "DifferenceInDifferences"

    def test_draws_equal_a_hand_loop(self):
        from diff_diff.design import _replicate_seeds

        panel = dates_panel()
        result = run_dates(panel, [DifferenceInDifferences()])
        cell = result._units_cells[self.label]
        positions = np.arange(38, 3, -1)  # the placebo dates, most recent first
        periods = np.arange(1, 41)
        fits = []
        for draw_seed in _replicate_seeds(DATES_SEED, N_DRAWS):
            rng = np.random.default_rng(draw_seed)
            position = int(positions[rng.integers(len(positions))])
            chosen = rng.choice(20, size=5, replace=False)
            fits.append(hand_fit(panel, periods[position], treated=chosen))
        rows = cell.simulation_results
        np.testing.assert_allclose([r["estimate"] for r in rows], [f.att for f in fits])
        np.testing.assert_allclose([r["p_value"] for r in rows], [f.p_value for f in fits])
        np.testing.assert_allclose(cell.rejection_rate, np.mean([f.p_value < 0.05 for f in fits]))
        assert cell.n_simulations == N_DRAWS
        assert cell.n_simulation_failures == 0
        assert cell.true_effect == 0.0

    def test_every_estimator_sees_the_same_draws(self):
        result = run_dates(
            dates_panel(), {"a": DifferenceInDifferences(), "b": DifferenceInDifferences()}
        )
        np.testing.assert_allclose(units_estimates(result, "a"), units_estimates(result, "b"))

    def test_seed_fixes_the_draws_and_only_the_draws(self):
        panel = dates_panel()
        first = run_dates(panel, [DifferenceInDifferences()], seed=3)
        again = run_dates(panel, [DifferenceInDifferences()], seed=3)
        other = run_dates(panel, [DifferenceInDifferences()], seed=4)
        np.testing.assert_allclose(
            units_estimates(first, self.label), units_estimates(again, self.label)
        )
        pd.testing.assert_frame_equal(first.to_dataframe(), again.to_dataframe())
        assert not np.allclose(
            units_estimates(first, self.label), units_estimates(other, self.label)
        )
        # The placebo dates are enumerated: their cells do not depend on the seed.
        np.testing.assert_allclose(estimates(first, self.label), estimates(other, self.label))

    def test_seed_none_is_resolved_and_recorded(self):
        panel = dates_panel()
        result = run_dates(panel, [DifferenceInDifferences()], seed=None)
        assert isinstance(result.seed, int)
        again = run_dates(panel, [DifferenceInDifferences()], seed=result.seed)
        np.testing.assert_allclose(
            units_estimates(result, self.label), units_estimates(again, self.label)
        )

    def test_progress_reports_the_random_units_cell(self, capsys):
        run_dates(dates_panel(), [DifferenceInDifferences()], progress=True)
        out = capsys.readouterr().out
        assert "random units: rejection rate" in out
        assert f"({N_DRAWS} draws scored, 0 lost)" in out

    def test_minimum_number_of_draws(self):
        from diff_diff.design import _min_units_draws, _units_draws_suffice

        assert _min_units_draws(0.05) == 81
        assert _min_units_draws(0.10) == 38
        assert _min_units_draws(0.01) == 423
        # 81 draws: at most 8 may be lost, and 73 scored put the bound below 10%.
        assert _units_draws_suffice(0.05, 81) and not _units_draws_suffice(0.05, 80)
        for alpha in (0.01, 0.05, 0.10, 0.20, 0.40):
            need = _min_units_draws(alpha)
            assert _units_draws_suffice(alpha, need) is True
            assert _units_draws_suffice(alpha, need - 1) is False
        for n_simulations in (1, 80):
            with pytest.raises(ValueError, match="n_simulations must be at least 81"):
                run_dates(dates_panel(), [DifferenceInDifferences()], n_simulations=n_simulations)
        run_dates(dates_panel(), [DifferenceInDifferences()], n_simulations=81)


class TestTreatedUnitsRefusals:
    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            ({"n_treated": 3}, ValueError, "exactly one of treatment_fraction, n_treated"),
            ({"treatment_fraction": 0.2}, ValueError, "exactly one"),
            ({"treated_units": "abc"}, TypeError, "list, tuple or array"),
            ({"treated_units": pd.Index(DECLARED)}, TypeError, r"list\(\.\.\.\)"),
            ({"treated_units": []}, ValueError, "empty"),
            ({"treated_units": [0, 0, 1]}, ValueError, "duplicates"),
            ({"treated_units": [0, 99]}, ValueError, "not units of the untreated panel: 99"),
            ({"treated_units": list(range(20))}, ValueError, "must stay untreated"),
            ({"n_pre": None}, ValueError, "needs n_pre"),
            ({"n_pre": 2.5}, ValueError, "n_pre must be an integer"),
            ({"n_pre": True}, ValueError, "n_pre must be an integer"),
            ({"n_pre": 1}, ValueError, "at least 2"),
            ({"n_pre": 39}, ValueError, "leaves no placebo date"),
            ({"n_pre": 20}, ValueError, "Too few periods.*holds 19 placebo"),
            ({"n_simulations": 50}, ValueError, "n_simulations must be at least 81"),
            ({"cohort_periods": [30, 39]}, ValueError, "2 adoption periods.*pass a dict"),
            ({"resample_units": True}, ValueError, "resample_units=True cannot"),
            ({"alpha": 0.5}, ValueError, "alpha must be below 1/3"),
            ({"alpha": 1 / 3}, ValueError, "alpha must be below 1/3"),
        ],
    )
    def test_refusals(self, kwargs, error, match):
        with pytest.raises(error, match=match):
            run_dates(dates_panel(), [DifferenceInDifferences()], **kwargs)

    def test_cluster_above_the_unit_is_refused(self):
        """Random units would spread treatment over more clusters than the
        declared units occupy, so the check could pass inference that fails
        for them (three treated regions, say)."""
        panel = dates_panel()
        panel["region"] = panel["unit"] // 4  # five regions of four units
        with pytest.raises(ValueError, match="clusters on column 'region'.*treated_units"):
            run_dates(
                panel,
                [DifferenceInDifferences(cluster="region")],
                treated_units=[0, 1, 2, 3],
            )
        # Clustering on the unit column, and StackedDiD's cluster mode, are accepted.
        run_dates(panel, [DifferenceInDifferences(cluster="unit")])
        run_dates(panel, [StackedDiD(kappa_pre=3, kappa_post=1, cluster="unit")])

    @pytest.mark.parametrize(
        "alpha, match",
        [
            (1e-8, "n_simulations must be at least 426844441"),
            (0.333, "Too few periods"),
            (0.499999999, "alpha must be below 1/3"),
        ],
    )
    def test_extreme_alpha_is_refused_at_once(self, alpha, match):
        import time

        started = time.perf_counter()
        with pytest.raises(ValueError, match=match):
            run_dates(dates_panel(), [DifferenceInDifferences(alpha=alpha)], alpha=alpha)
        assert time.perf_counter() - started < 5.0

    def test_n_pre_without_treated_units(self):
        with pytest.raises(ValueError, match="n_pre applies only with treated_units"):
            run(make_panel(seed=56), [DifferenceInDifferences()], n_pre=3)

    def test_larger_alpha_needs_more_dates(self):
        from diff_diff.design import _min_dates

        assert _min_dates(0.05, 6) == 12
        assert _min_dates(0.05, 16) == 32
        assert _min_dates(0.2, 16) == 110
        with pytest.raises(ValueError, match="at least 41 are needed"):
            run_dates(dates_panel(), [DifferenceInDifferences(alpha=0.2)], alpha=0.2)

    @pytest.mark.parametrize("declared", [True, False])
    def test_alpha_must_equal_the_estimators_own(self, declared):
        """A level that is only close moves fits with a p-value between the
        two across the threshold while their intervals stay the same."""
        panel = dates_panel()
        runner = run_dates if declared else run
        with pytest.raises(ValueError, match="alpha"):
            runner(panel, [DifferenceInDifferences(alpha=0.05)], alpha=0.0500004)
        result = runner(panel, [DifferenceInDifferences(alpha=0.05)], alpha=0.05)
        assert result.alpha == 0.05


# Call order of the stubbed fit in the tests below: the pre-flight (one call
# when the most recent date fits), one call per placebo date for each effect,
# the draws of the random-units check, then the two injected runs that check
# the MDE.
FIRST_DRAW = 1 + N_DATES + 1
FIRST_CHECK = FIRST_DRAW + N_DRAWS


class TestTreatedUnitsInputForms:
    """The outcome is fitted as float64 in every placebo fit, and identifiers
    of any float width are found."""

    @staticmethod
    def count_panel():
        panel = dates_panel()
        rng = np.random.default_rng(3)
        panel["y"] = rng.integers(30, 60, len(panel)).astype(float)
        return panel

    @pytest.mark.parametrize("declared", [True, False])
    @pytest.mark.parametrize("dtype", ["uint8", "Int64", "int64"])
    def test_integer_outcome_scores_as_its_float_values(self, declared, dtype):
        """CallawaySantAnna subtracts outcomes in their own dtype, so an
        unsigned outcome wrapped on a decline in the no-effect fits only."""
        panel = self.count_panel()
        kwargs = {"power": 0.8}
        if not declared:
            kwargs.update(cohort_periods=[38], n_treated=5, n_simulations=100)
        runner = run_dates if declared else run
        reference = runner(panel, {"cs": CallawaySantAnna()}, **kwargs)
        other = runner(panel.astype({"y": dtype}), {"cs": CallawaySantAnna()}, **kwargs)
        np.testing.assert_allclose(
            estimates(other, "cs"), estimates(reference, "cs"), rtol=1e-12, atol=1e-12
        )
        if declared:
            np.testing.assert_allclose(
                units_estimates(other, "cs"),
                units_estimates(reference, "cs"),
                rtol=1e-12,
                atol=1e-12,
            )
        assert other.size_controlled == reference.size_controlled

    @pytest.mark.parametrize("dtype", ["int64", "Int64", "uint64"])
    def test_outcome_float64_cannot_hold_is_refused(self, dtype):
        """An integer is compared with its float64 value as an integer:
        2**53 + 1 is refused, 2**53 + 2 (exactly representable) is not."""
        panel = dates_panel()
        counts = (panel["y"].round() - panel["y"].round().min()).astype(np.int64) * 2
        inexact = panel.assign(y=(counts + 2**53 + 1).astype(dtype))
        with pytest.raises(ValueError, match="float64 cannot hold exactly"):
            run_dates(inexact, [DifferenceInDifferences(cluster="unit")])
        exact = (counts + 2**53 + 2).astype(dtype)
        np.testing.assert_array_equal(
            _outcome_as_float(exact, "y"), [float(c) + 2.0**53 + 2 for c in counts]
        )

    @pytest.mark.parametrize("declared", [True, False])
    def test_an_effect_the_outcome_cannot_hold_is_refused(self, declared):
        """At a level of 2**36 float64 addition rounds an effect of 1e-5 to
        another amount: the fits would be scored against an effect never
        applied. (At 2**53 the window itself has no measurable noise and is
        refused earlier.)"""
        panel = dates_panel()
        rng = np.random.default_rng(4)
        panel["y"] = (rng.integers(0, 2, len(panel)) * 4 + 2**36).astype(np.int64)
        kwargs = {"effect_sizes": [1e-5]}
        if not declared:
            kwargs.update(cohort_periods=[38], n_treated=5)
        runner = run_dates if declared else run
        with pytest.raises(ValueError, match="cannot be added to 'y' exactly"):
            runner(panel, [DifferenceInDifferences(cluster="unit")], **kwargs)

    @pytest.mark.parametrize("declared", [True, False])
    @pytest.mark.parametrize(
        "dtype", [pd.SparseDtype("int64", 2049), pd.SparseDtype("float16", 2049)]
    )
    def test_sparse_outcome_matches_dense(self, declared, dtype):
        """The fill value is read as given (to_dense would cast 2049 to 2048
        in float16)."""
        panel = dates_panel()
        rng = np.random.default_rng(5)
        panel["y"] = (rng.integers(0, 3, len(panel)) + 2048).astype(float)
        kwargs = {"effect_sizes": [1.0]}
        if not declared:
            kwargs.update(cohort_periods=[38], n_treated=5)
        runner = run_dates if declared else run
        estimator = {"did": DifferenceInDifferences(cluster="unit")}
        reference = runner(panel, estimator, **kwargs)
        other = runner(panel.astype({"y": dtype}), estimator, **kwargs)
        for cell in (0, 1):
            np.testing.assert_array_equal(
                estimates(other, "did", cell), estimates(reference, "did", cell)
            )

    def test_sparse_values_float64_cannot_hold_are_refused(self):
        big = 2**53 + 1
        stored = pd.Series(pd.arrays.SparseArray([0, big], dtype=pd.SparseDtype("int64", 0)))
        filled = pd.Series(pd.arrays.SparseArray([big, 3], dtype=pd.SparseDtype("int64", big)))
        for column in (stored, filled):
            with pytest.raises(ValueError, match="float64 cannot hold exactly"):
                _outcome_as_float(column, "y")
        # A fill value beyond every NumPy integer type is checked as an integer.
        exact = pd.Series(pd.arrays.SparseArray([1.0, 2.0], dtype=pd.SparseDtype("float64", 2**64)))
        exact = exact.reindex(range(3), fill_value=2**64)
        np.testing.assert_array_equal(_outcome_as_float(exact, "y"), [1.0, 2.0, 2.0**64])
        inexact = pd.Series(
            pd.arrays.SparseArray([1.0, 2.0], dtype=pd.SparseDtype("float64", 2**64 + 1))
        ).reindex(range(3), fill_value=2**64 + 1)
        with pytest.raises(ValueError, match="float64 cannot hold exactly"):
            _outcome_as_float(inexact, "y")

    @pytest.mark.parametrize("declared", [True, False])
    def test_unsigned_periods_fit_as_signed(self, declared):
        """StackedDiD subtracts the adoption period in the period column's own
        dtype; unsigned periods made event time -1 wrap to 255."""
        estimator = {"s": StackedDiD(kappa_pre=3, kappa_post=1)}
        panel = dates_panel() if declared else make_panel()
        runner = run_dates if declared else run
        reference = runner(panel, estimator)
        other = runner(panel.astype({"period": "uint8"}), estimator)
        np.testing.assert_array_equal(estimates(other, "s"), estimates(reference, "s"))
        assert other.size_controlled == reference.size_controlled

    def test_float16_units_with_first_treat_and_lock(self):
        """Half-precision unit labels are widened before truncation, and the
        lock's rerun matches the panel's fingerprint."""
        panel = make_panel()
        panel["ft"] = 0
        half = panel.astype({"unit": np.float16})
        estimators = [DifferenceInDifferences(), CallawaySantAnna()]
        reference = run(panel, estimators, first_treat="ft")
        result = run(half, estimators, first_treat="ft")
        assert result.size_controlled == reference.size_controlled
        assert result.data_sha256 == reference.data_sha256
        lock = result.lock("DifferenceInDifferences", data=half)
        assert lock.rerun_results is not None

    def test_extreme_integers_that_float64_holds(self):
        column = pd.Series(np.array([-(2**63), 0, 2**62], dtype=np.int64))
        np.testing.assert_array_equal(_outcome_as_float(column, "y"), [-(2.0**63), 0.0, 2.0**62])
        top = pd.Series(np.array([2**64 - 1], dtype=np.uint64))
        with pytest.raises(ValueError, match="float64 cannot hold exactly"):
            _outcome_as_float(top, "y")

    @pytest.mark.parametrize(
        "estimator",
        [
            DifferenceInDifferences(cluster="unit"),
            CallawaySantAnna(),
            ImputationDiD(),
            StackedDiD(),
        ],
        ids=lambda e: type(e).__name__,
    )
    def test_float16_identifiers(self, estimator):
        panel = dates_panel()
        reference = run_dates(panel, {"e": estimator}, power=0.8)
        half = panel.astype({"unit": np.float16})
        declared = [np.float16(u) for u in DECLARED]
        other = run_dates(half, {"e": estimator}, treated_units=declared, power=0.8)
        assert other.treated_units == reference.treated_units
        np.testing.assert_allclose(estimates(other, "e"), estimates(reference, "e"))
        np.testing.assert_allclose(units_estimates(other, "e"), units_estimates(reference, "e"))
        assert other.size_controlled == reference.size_controlled
        np.testing.assert_allclose(other.mde["e"], reference.mde["e"], rtol=1e-12)


class TestTreatedUnitsNoiselessOutcome:
    """A placebo window whose outcome is exactly unit plus period effects has
    rounding-level standard errors; its fits are lost, never scored."""

    @staticmethod
    def common_trend(level, scale=1.0):
        panel = dates_panel()
        panel["y"] = (level + 3.0 * panel["period"]) * scale
        return panel

    @pytest.mark.parametrize("declared", [True, False])
    @pytest.mark.parametrize("scale", [1.0, 1e-15])
    @pytest.mark.parametrize("level", [20.0, 1024.0])
    @pytest.mark.parametrize(
        "estimator",
        [DifferenceInDifferences(cluster="unit"), TwoWayFixedEffects(), ImputationDiD()],
        ids=lambda e: type(e).__name__,
    )
    def test_noiseless_panel_is_refused_by_name(self, declared, level, scale, estimator):
        """Without the rule these fits rejected in 37% to 100% of windows."""
        panel = self.common_trend(level, scale)
        kwargs = {} if declared else {"cohort_periods": [36], "n_treated": 5}
        runner = run_dates if declared else run
        with pytest.raises(ValueError, match="at the rounding level of the outcome"):
            runner(panel, [estimator], **kwargs)

    @pytest.mark.filterwarnings("ignore")
    @pytest.mark.parametrize("declared", [True, False])
    def test_one_treated_unit_is_the_reason_given(self, declared):
        """No noise and one treated unit: recentering the outcome would not help."""
        kwargs = {"treated_units": DECLARED[:1]}
        if not declared:
            kwargs = {"cohort_periods": [36], "n_treated": 1}
        runner = run_dates if declared else run
        with pytest.raises(ValueError, match="the treated side rests on a single unit"):
            runner(self.common_trend(20.0), [TwoWayFixedEffects()], **kwargs)

    @pytest.mark.parametrize("declared", [True, False])
    def test_small_genuine_noise_is_scored(self, declared):
        panel = self.common_trend(20.0)
        panel["y"] += np.random.default_rng(1).normal(0.0, 1e-6, len(panel))
        kwargs = {} if declared else {"cohort_periods": [36], "n_treated": 5}
        runner = run_dates if declared else run
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = runner(panel, {"did": DifferenceInDifferences(cluster="unit")}, **kwargs)
        cell = result.power_results["did"][0]
        assert len(cell.simulation_results) == cell.n_simulations

    def test_noiseless_windows_are_lost_and_named(self):
        """Noise only in the last six periods: the earlier windows are lost,
        the warning names why, and the verdict fails on the lost share."""
        panel = self.common_trend(20.0)
        late = panel["period"] > 34
        panel.loc[late, "y"] += np.random.default_rng(1).normal(0.0, 1.0, int(late.sum()))
        with pytest.warns(UserWarning, match="standard error at the rounding level"):
            result = run_dates(panel, {"did": DifferenceInDifferences(cluster="unit")})
        cell = result.power_results["did"][0]
        assert 0 < len(cell.simulation_results) < N_DATES
        assert result.size_controlled["did"] is False

    @staticmethod
    def explained_panel(noise):
        """An outcome exactly explained by a covariate, or by a categorical
        column, plus unit and period effects: the raw two-way check alone
        would see noise."""
        panel = dates_panel()
        panel["x"] = ((panel["unit"] * panel["period"]) % 17).astype(float)
        panel["z"] = ((panel["unit"] + panel["period"]) % 5).astype(str)
        panel["y_cov"] = 20.0 + 3.0 * panel["x"]
        panel["y_fe"] = 20.0 + 3.0 * panel["z"].astype(int) + 0.5 * panel["period"]
        if noise:
            draws = np.random.default_rng(1).normal(0.0, noise, len(panel))
            panel["y_cov"] += draws
            panel["y_fe"] += draws
        return panel

    REGRESSORS = [
        ("y_cov", {"covariates": ["x"]}),
        ("y_fe", {"fixed_effects": ["z"]}),
        ("y_fe", {"absorb": ["z"]}),
    ]

    @pytest.mark.parametrize("declared", [True, False])
    @pytest.mark.parametrize("outcome,fit_kwargs", REGRESSORS, ids=["covariates", "fe", "absorb"])
    def test_a_fit_made_exact_by_its_regressors_is_refused(self, declared, outcome, fit_kwargs):
        """The window has noise, but the candidate's own regressors explain it
        exactly: unguarded, these fits rejected in about a third of the windows
        (SE near 1e-14). The rule reads each fit's own standard error."""
        panel = self.explained_panel(0.0)
        panel["y"] = panel[outcome]
        kwargs = {} if declared else {"cohort_periods": [36], "n_treated": 5}
        runner = run_dates if declared else run
        with pytest.raises(ValueError, match="at the rounding level of the outcome"):
            runner(
                panel,
                {"did": DifferenceInDifferences(cluster="unit")},
                estimator_kwargs=fit_kwargs,
                **kwargs,
            )

    @pytest.mark.parametrize("declared", [True, False])
    @pytest.mark.parametrize("outcome,fit_kwargs", REGRESSORS, ids=["covariates", "fe", "absorb"])
    def test_the_same_fit_with_small_noise_is_scored(self, declared, outcome, fit_kwargs):
        panel = self.explained_panel(1e-4)
        panel["y"] = panel[outcome]
        kwargs = {} if declared else {"cohort_periods": [36], "n_treated": 5}
        runner = run_dates if declared else run
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = runner(
                panel,
                {"did": DifferenceInDifferences(cluster="unit")},
                estimator_kwargs=fit_kwargs,
                **kwargs,
            )
        cell = result.power_results["did"][0]
        assert len(cell.simulation_results) == cell.n_simulations

    @pytest.mark.parametrize("declared", [True, False])
    def test_baseline_covariates_are_not_mistaken_for_an_exact_fit(self, declared):
        """CallawaySantAnna adjusts outcome changes for baseline covariates, so
        on the outcome a contemporaneous covariate explains exactly its fits
        have genuine sampling variation: they are scored, and a placebo window
        gives the same estimate as a direct fit on it."""
        panel = self.explained_panel(0.0)
        panel["y"] = panel["y_cov"]
        estimator = CallawaySantAnna(estimation_method="reg")
        kwargs = {} if declared else {"cohort_periods": [36], "n_treated": 5}
        runner = run_dates if declared else run
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = runner(
                panel, {"cs": estimator}, estimator_kwargs={"covariates": ["x"]}, **kwargs
            )
        cell = result.power_results["cs"][0]
        assert len(cell.simulation_results) == cell.n_simulations
        assert all(row["se"] > 1.0 for row in cell.simulation_results)
        if declared:
            # The most recent placebo date, 39: four periods before, two after.
            window = panel.loc[panel["period"].between(35, 40)].copy()
            window["g"] = np.where(window["unit"].isin(DECLARED), 39, 0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                direct = CallawaySantAnna(estimation_method="reg").fit(
                    window,
                    outcome="y",
                    unit="unit",
                    time="period",
                    first_treat="g",
                    covariates=["x"],
                )
            first = cell.simulation_results[0]
            assert first["estimate"] == pytest.approx(direct.att, rel=1e-12)
            assert first["se"] == pytest.approx(direct.se, rel=1e-12)

    @pytest.mark.parametrize("scale", [1.0, 1e-15])
    @pytest.mark.parametrize("declared", [True, False])
    def test_an_additive_window_with_genuine_variance_is_scored(self, declared, scale):
        """The outcome is exactly unit plus period effects, but a DiD with a
        covariate and no unit effects has genuine sampling variation on it
        (SE 0.11 to 0.75): every fit is scored, and the most recent placebo
        date gives the same estimate and SE as a direct fit, in any units."""
        panel = dates_panel()
        panel["y"] = (20.0 + panel["unit"] + 3.0 * panel["period"]) * scale
        panel["x"] = ((panel["unit"] + 1) * panel["period"]).astype(float)
        estimator = DifferenceInDifferences(cluster="unit")
        kwargs = {} if declared else {"cohort_periods": [36], "n_treated": 5}
        runner = run_dates if declared else run
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = runner(
                panel, {"did": estimator}, estimator_kwargs={"covariates": ["x"]}, **kwargs
            )
        cell = result.power_results["did"][0]
        assert len(cell.simulation_results) == (N_DATES if declared else 20)
        if declared:
            units = result._units_cells["did"]
            assert len(units.simulation_results) == N_DRAWS
            window = panel.loc[panel["period"].between(35, 40)].copy()
            window["d"] = window["unit"].isin(DECLARED).astype(int)
            window["post"] = (window["period"] >= 39).astype(int)
            direct = DifferenceInDifferences(cluster="unit").fit(
                window, outcome="y", treatment="d", post="post", covariates=["x"]
            )
            first = cell.simulation_results[0]
            assert first["estimate"] / scale == pytest.approx(direct.att / scale, rel=1e-10, abs=0)
            assert first["se"] / scale == pytest.approx(direct.se / scale, rel=1e-10, abs=0)
            assert first["se"] / scale == pytest.approx(0.11422, rel=1e-4, abs=0)

    def test_mde_search_names_a_few_rounding_losses(self, monkeypatch):
        """A search that succeeds with under 10% of its fits lost to the
        rounding rule still says so."""
        from diff_diff import design

        original_check = design._rounding_problem
        original_search = design._run_mde
        state = {"searching": False, "n": 0}

        def every_twentieth_in_the_search(data, result, estimator, fit_kwargs):
            if state["searching"]:
                state["n"] += 1
                if state["n"] % 20 == 0:
                    return design._ROUNDING_SE_MESSAGE
            return original_check(data, result, estimator, fit_kwargs)

        def search(*args, **kwargs):
            state["searching"] = True
            try:
                return original_search(*args, **kwargs)
            finally:
                state["searching"] = False

        monkeypatch.setattr(design, "_rounding_problem", every_twentieth_in_the_search)
        monkeypatch.setattr(design, "_run_mde", search)
        with pytest.warns(UserWarning, match="standard error at the rounding level") as record:
            result = run(
                make_panel(),
                {"did": DifferenceInDifferences(cluster="unit")},
                n_treated=10,
                n_simulations=60,
                power=0.8,
            )
        assert state["n"] >= 20
        assert np.isfinite(result.mde["did"])
        assert not any("MDE not reported" in str(w.message) for w in record)

    @pytest.mark.parametrize("declared", [True, False])
    def test_an_aborted_mde_run_still_names_its_rounding_losses(self, declared, monkeypatch):
        """One fit lost to the rounding rule, then an effect the outcome cannot
        hold: the MDE is withheld and both causes are named."""
        from diff_diff import design

        original_check = design._rounding_problem
        original_inject = design._inject
        state = {"mde": False, "flagged": False, "injections": 0}

        def flag_the_first(data, result, estimator, fit_kwargs):
            if state["mde"] and not state["flagged"]:
                state["flagged"] = True
                return design._ROUNDING_SE_MESSAGE
            return original_check(data, result, estimator, fit_kwargs)

        def inject(values, rows, effect, name):
            if state["mde"]:
                state["injections"] += 1
                if state["injections"] > 3:
                    raise design._InexactEffect("stubbed: cannot be added exactly")
            return original_inject(values, rows, effect, name)

        stage = "_run_dates_mde" if declared else "_run_mde"
        original_stage = getattr(design, stage)

        def staged(*args, **kwargs):
            state["mde"] = True
            try:
                return original_stage(*args, **kwargs)
            finally:
                state["mde"] = False

        monkeypatch.setattr(design, "_rounding_problem", flag_the_first)
        monkeypatch.setattr(design, "_inject", inject)
        monkeypatch.setattr(design, stage, staged)
        estimators = {"did": DifferenceInDifferences(cluster="unit")}
        with pytest.warns(UserWarning) as record:
            if declared:
                result = run_dates(dates_panel(), estimators, power=0.8)
            else:
                result = run(make_panel(), estimators, n_treated=10, n_simulations=60, power=0.8)
        messages = [str(w.message) for w in record]
        assert state["flagged"]
        assert np.isnan(result.mde["did"])
        assert any("1 of" in m and "standard error at the rounding level" in m for m in messages)
        assert any("MDE not reported" in m and "stubbed" in m for m in messages)

    def test_an_all_failed_search_step_names_its_rounding_losses(self, monkeypatch):
        """Five distinct fit errors fill the error slots, then every further
        fit of the search is lost to the rounding rule: the warning still
        names the rounding losses."""
        from diff_diff import design

        original_check = design._rounding_problem
        original_search = design._run_mde
        state = {"searching": False, "n": 0}

        def fail_in_the_search(data, result, estimator, fit_kwargs):
            if state["searching"]:
                state["n"] += 1
                if state["n"] <= 5:
                    raise ValueError(f"stubbed error {state['n']}")
                return design._ROUNDING_SE_MESSAGE
            return original_check(data, result, estimator, fit_kwargs)

        def search(*args, **kwargs):
            state["searching"] = True
            try:
                return original_search(*args, **kwargs)
            finally:
                state["searching"] = False

        monkeypatch.setattr(design, "_rounding_problem", fail_in_the_search)
        monkeypatch.setattr(design, "_run_mde", search)
        with pytest.warns(UserWarning) as record:
            result = run(
                make_panel(),
                {"did": DifferenceInDifferences(cluster="unit")},
                n_treated=10,
                n_simulations=60,
                power=0.8,
            )
        messages = [str(w.message) for w in record]
        assert state["n"] > 5
        assert np.isnan(result.mde["did"])
        assert any("lost every replicate" in m for m in messages)
        assert any("standard error at the rounding level" in m for m in messages)

    def test_declared_mde_check_withholds_an_effect_it_cannot_inject(self):
        """At a level of 2**34 the MDE (about 0.3) cannot be added exactly: the
        completed diagnosis is returned with the MDE withheld."""
        panel = dates_panel()
        panel["y"] = 2.0**34 + np.random.default_rng(3).normal(0.0, 0.25, len(panel))
        with pytest.warns(UserWarning, match="the effect to be checked cannot be injected"):
            result = run_dates(panel, {"did": DifferenceInDifferences(cluster="unit")}, power=0.8)
        assert result.size_controlled["did"] is True
        assert np.isnan(result.mde["did"])

    def test_is_noiseless(self):
        grid = 5.0 + np.arange(4.0)[:, None] * 0.5 + np.arange(6.0)[None, :] * 3.3
        assert _is_noiseless(grid.ravel(), 4)
        assert _is_noiseless(np.full(24, 7.0), 4)
        noisy = grid + np.random.default_rng(0).normal(0.0, 1e-8, grid.shape)
        assert not _is_noiseless(noisy.ravel(), 4)

    def test_mde_search_withholds_an_effect_it_cannot_inject(self):
        """With noise of 1e-9 the search tries effects the outcome cannot hold:
        the MDE is withheld with a warning instead of the call raising."""
        panel = make_panel()
        panel["y"] = 20.0 + 3.0 * panel["period"]
        panel["y"] += np.random.default_rng(2).normal(0.0, 1e-9, len(panel))
        with pytest.warns(UserWarning, match="search reached an effect too small"):
            result = run(
                panel,
                {"did": DifferenceInDifferences(cluster="unit")},
                n_treated=10,
                n_simulations=60,
                power=0.8,
            )
        assert np.isnan(result.mde["did"])


class TestTreatedUnitsFailurePolicy:
    """Both loops exclude and count lost fits as the random-assignment loop does."""

    label = "TwoWayFixedEffects"

    def test_lost_dates_are_excluded_and_counted(self, monkeypatch):
        _stub_fit(
            monkeypatch,
            lambda i, make: _with_nan_inference(make()) if 2 <= i <= 4 else make(),
        )
        result = run_dates(dates_panel(), [TwoWayFixedEffects()])
        cell = result.power_results[self.label][0]
        assert cell.n_simulations == N_DATES - 3
        assert cell.n_simulation_failures == 3
        assert result.n_nan_inference[self.label] == [3]
        np.testing.assert_allclose(result._n_effective[self.label], (N_DATES - 3) / 6)
        assert result._size_checks[self.label]["dates"] is True  # 8.6% lost
        assert result.size_controlled[self.label] is True

    def test_more_than_a_tenth_of_the_dates_lost(self, monkeypatch):
        def behaviour(i, make):
            if 2 <= i <= 7:
                raise ValueError("no fit on this window")
            return make()

        _stub_fit(monkeypatch, behaviour)
        with pytest.warns(UserWarning, match=r"6/35 placebo dates \(17.1%\) failed"):
            result = run_dates(dates_panel(), [TwoWayFixedEffects()], power=0.8)
        cell = result.power_results[self.label][0]
        assert cell.n_simulations == N_DATES - 6
        assert result.n_nan_inference[self.label] == [0]  # raised, not NaN
        assert result._size_checks[self.label] == {"dates": False, "units": True}
        assert result.size_controlled[self.label] is False
        assert np.isnan(result.mde[self.label])

    def test_every_fit_lost_is_two_failed_cells(self, monkeypatch):
        _stub_fit(monkeypatch, lambda i, make: make() if i == 1 else _with_nan_inference(make()))
        with pytest.warns(UserWarning, match="35/35 placebo dates"):
            result = run_dates(dates_panel(), [TwoWayFixedEffects()], power=0.8)
        cell = result.power_results[self.label][0]
        assert cell.n_simulations == 0
        assert cell.n_simulation_failures == N_DATES  # the dates attempted, not n_simulations
        assert np.isnan(cell.rejection_rate)
        units = result._units_cells[self.label]
        assert units.n_simulations == 0
        assert units.n_simulation_failures == N_DRAWS
        assert np.isnan(units.rejection_rate)
        assert result._size_checks[self.label] == {"dates": False, "units": False}
        assert result.size_controlled[self.label] is False
        assert np.isnan(result.mde[self.label])
        assert np.isnan(result._n_effective[self.label])
        text = " ".join(result.summary().split())
        assert "none of its random-units draws could be fitted" in text
        assert "rejects too often" not in text

    def test_more_than_a_tenth_of_the_draws_lost(self, monkeypatch):
        def behaviour(i, make):
            if FIRST_DRAW <= i < FIRST_DRAW + 14:
                raise ValueError("no fit on this draw")
            return make()

        _stub_fit(monkeypatch, behaviour)
        with pytest.warns(UserWarning, match=r"14/90 simulations \(15.6%\) failed"):
            result = run_dates(dates_panel(), [TwoWayFixedEffects()], power=0.8)
        units = result._units_cells[self.label]
        assert units.n_simulations == N_DRAWS - 14
        assert units.n_simulation_failures == 14
        assert result._size_checks[self.label] == {"dates": True, "units": False}
        assert result.size_controlled[self.label] is False
        assert np.isnan(result.mde[self.label])
        text = " ".join(result.summary().split())
        assert "more than 10% of its random-units draws were lost (14 of 90)" in text
        assert "rejects too often" not in text

    def test_all_draws_lost(self, monkeypatch):
        _stub_fit(
            monkeypatch,
            lambda i, make: (
                _with_nan_inference(make()) if FIRST_DRAW <= i < FIRST_CHECK else make()
            ),
        )
        with pytest.warns(UserWarning):
            result = run_dates(dates_panel(), [TwoWayFixedEffects()], power=0.8)
        units = result._units_cells[self.label]
        assert units.n_simulations == 0
        assert units.n_simulation_failures == N_DRAWS
        for value in (units.rejection_rate, units.power, units.coverage, units.mean_estimate):
            assert np.isnan(value)
        assert result._size_checks[self.label] == {"dates": True, "units": False}
        assert np.isnan(result.mde[self.label])
        text = " ".join(result.summary().split())
        assert "none of its random-units draws could be fitted" in text

    def test_preflight_moves_on_from_dates_that_do_not_fit(self, monkeypatch):
        def behaviour(i, make):
            if i <= 3:  # the three most recent dates, tried by the pre-flight
                raise ValueError("no fit on this window")
            return make()

        _stub_fit(monkeypatch, behaviour)
        result = run_dates(dates_panel(), [TwoWayFixedEffects()])
        assert result.power_results[self.label][0].n_simulations == N_DATES

    def test_an_estimator_that_fits_no_date_is_refused(self, monkeypatch):
        def behaviour(i, make):
            raise ValueError("never fits")

        _stub_fit(monkeypatch, behaviour)
        with pytest.raises(ValueError, match="could not be fitted on any of the 35 placebo dates"):
            run_dates(dates_panel(), [TwoWayFixedEffects()])

    def test_type_error_propagates(self, monkeypatch):
        def behaviour(i, make):
            if i > 1:
                raise TypeError("a bug, not a data problem")
            return make()

        _stub_fit(monkeypatch, behaviour)
        with pytest.raises(TypeError, match="a bug"):
            run_dates(dates_panel(), [TwoWayFixedEffects()])

    def test_mde_is_withheld_when_injected_fits_are_lost(self, monkeypatch):
        _stub_fit(
            monkeypatch,
            lambda i, make: (
                _with_nan_inference(make()) if FIRST_CHECK <= i < FIRST_CHECK + 6 else make()
            ),
        )
        with pytest.warns(UserWarning, match="MDE not reported"):
            result = run_dates(dates_panel(), [TwoWayFixedEffects()], power=0.8)
        assert result.size_controlled[self.label] is True
        assert np.isnan(result.mde[self.label])

    def test_mde_is_withheld_when_the_injected_effect_is_not_detected(self, monkeypatch):
        def behaviour(i, make):
            result = make()
            if i >= FIRST_CHECK:  # the interval rule and the p-value rule disagree
                result.p_value = 0.5
            return result

        _stub_fit(monkeypatch, behaviour)
        with pytest.warns(UserWarning, match="MDE not reported.*0.0% for a positive effect"):
            result = run_dates(dates_panel(), [TwoWayFixedEffects()], power=0.8)
        assert result.size_controlled[self.label] is True
        assert np.isnan(result.mde[self.label])

    def test_wrong_sign_rejections_do_not_count(self, monkeypatch):
        def behaviour(i, make):
            result = make()
            if FIRST_CHECK <= i < FIRST_CHECK + N_DATES:  # the positive run
                result.att = -abs(result.att)
                result.p_value = 0.0
            return result

        _stub_fit(monkeypatch, behaviour)
        with pytest.warns(UserWarning, match="MDE not reported"):
            result = run_dates(dates_panel(), [TwoWayFixedEffects()], power=0.8)
        assert result.size_controlled[self.label] is True
        assert np.isnan(result.mde[self.label])

    def test_tied_interval_endpoints_still_report(self, monkeypatch):
        checked = 1.0 * (1 + 1e-6)

        def behaviour(i, make):
            result = make()
            if i < FIRST_CHECK:  # every no-effect interval is [-1, 1]
                result.att, result.se, result.p_value = 0.0, 0.5, 1.0
                result.conf_int = (-1.0, 1.0)
            else:
                sign = 1.0 if i < FIRST_CHECK + N_DATES else -1.0
                result.att, result.se, result.p_value = sign * checked, 0.5, 0.0
                result.conf_int = (sign * checked - 1.0, sign * checked + 1.0)
            return result

        _stub_fit(monkeypatch, behaviour)
        result = run_dates(dates_panel(), [TwoWayFixedEffects()], power=0.8)
        np.testing.assert_allclose(result.mde[self.label], checked, rtol=1e-12)

    def test_seeded_bootstrap_inference_goes_through_the_injected_check(self):
        """With bootstrap inference the interval and the p-value follow
        different rules, so the value read from the intervals need not be
        detected at the target power; the injected check withholds it then."""
        estimator = CallawaySantAnna(n_bootstrap=199, seed=19)
        # The shares differ between the Rust and the pure-Python bootstrap
        # draws; on both, one direction misses the target.
        with pytest.warns(UserWarning, match="MDE not reported: when an effect of"):
            result = run_dates(
                dates_panel(),
                [estimator],
                treated_units=list(range(10)),
                n_simulations=100,
                power=0.8,
            )
        assert result._size_checks["CallawaySantAnna"] == {"dates": True, "units": True}
        assert result.size_controlled["CallawaySantAnna"] is True
        assert np.isnan(result.mde["CallawaySantAnna"])
        # Seeded, so the run is reproducible.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            again = run_dates(
                dates_panel(),
                [CallawaySantAnna(n_bootstrap=199, seed=19)],
                treated_units=list(range(10)),
                n_simulations=100,
                power=0.8,
            )
        np.testing.assert_allclose(
            estimates(again, "CallawaySantAnna"), estimates(result, "CallawaySantAnna")
        )

    def test_gapped_calendar(self):
        panel = dates_panel()
        gapped = panel.assign(period=panel["period"] * 2)  # 2, 4, ..., 80
        result = run_dates(gapped, [DifferenceInDifferences()], cohort_periods=[78])
        assert result.power_results["DifferenceInDifferences"][0].n_simulations == N_DATES
        with pytest.raises(ValueError, match="'StackedDiD'.*any of the 35 placebo dates"):
            run_dates(gapped, [StackedDiD(kappa_pre=3, kappa_post=1)], cohort_periods=[78])

    def test_a_gap_near_the_end_loses_dates_without_refusing(self):
        panel = dates_panel()
        # Periods 1..38, 40, 41: the two most recent windows span the gap.
        late_gap = panel.assign(
            period=panel["period"].where(panel["period"] < 39, panel["period"] + 1)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_dates(
                late_gap,
                {
                    "stacked": StackedDiD(kappa_pre=3, kappa_post=1),
                    "eff": EfficientDiD(pt_assumption="post"),
                },
                cohort_periods=[40],
            )
        stacked = result.power_results["stacked"][0]
        assert stacked.n_simulation_failures >= 1
        assert stacked.n_simulations + stacked.n_simulation_failures == N_DATES
        eff = result.power_results["eff"][0]
        assert eff.n_simulations + eff.n_simulation_failures == N_DATES
        for label in ("stacked", "eff"):
            units = result._units_cells[label]
            assert units.n_simulations + units.n_simulation_failures == N_DRAWS


class TestTreatedUnitsWarnings:
    def test_unseeded_bootstrap_warning(self):
        with pytest.warns(
            UserWarning,
            match="fixes the random-units draws only.*minimum detectable effect may withhold",
        ):
            run_dates(dates_panel(), [CallawaySantAnna(n_bootstrap=20)])

    def test_lock_warning_for_an_unlockable_parameter(self):
        # Declared treated units can be locked, so an unlockable parameter
        # is flagged at diagnosis as it is under random assignment.
        with pytest.warns(UserWarning, match="cannot be recorded in a design lock"):
            run_dates(dates_panel(), [CallawaySantAnna(epv_threshold=np.inf)])


class TestSizeCheckWithEffectiveCount:
    def test_lost_share_is_taken_over_the_dates(self):
        # 5 of 100 dates lost is 5%, whatever the effective count.
        assert _size_controlled(0.05, 95, 5, 0.05, n_effective=9.0) is True
        assert _size_controlled(0.05, 85, 15, 0.05, n_effective=9.0) is False

    def test_bound_uses_the_effective_count(self):
        assert _size_controlled(0.12, 89, 0, 0.05) is False
        assert _size_controlled(0.12, 89, 0, 0.05, n_effective=89 / 16) is True
        bound = 0.05 + 1.96 * np.sqrt(0.05 * 0.95 / (89 / 16))
        assert _size_controlled(bound - 1e-9, 89, 0, 0.05, n_effective=89 / 16) is True
        assert _size_controlled(bound + 1e-9, 89, 0, 0.05, n_effective=89 / 16) is False

    def test_a_bound_of_one_half_or_more_fails(self):
        # alpha = 0.10 over two effective draws gives a bound of 0.516.
        assert _size_controlled(0.0, 32, 0, 0.10, n_effective=2.0) is False
        assert _size_controlled(0.0, 32, 0, 0.10, n_effective=3.0) is True
        # Without an effective count or a ceiling the rule is unchanged.
        assert _size_controlled(0.0, 2, 0, 0.10) is True

    def test_ceiling_on_the_bound(self):
        # 73 scored draws put the bound just below 2 * alpha, 72 just above.
        assert _size_controlled(0.0, 73, 0, 0.05, max_bound=0.10) is True
        assert _size_controlled(0.0, 72, 0, 0.05, max_bound=0.10) is False
        assert _size_controlled(0.0, 72, 0, 0.05) is True
        # An explicit ceiling replaces the default one of an effective count.
        assert _size_controlled(0.0, 32, 0, 0.10, n_effective=2.0, max_bound=0.6) is True

    def test_effective_dates(self):
        from diff_diff.design import _effective_dates

        assert _effective_dates(89, 16) == 89 / 16
        assert _effective_dates(10, 16) == 1.0
        assert np.isnan(_effective_dates(0, 16))

    def test_planned_mde_helper(self):
        from diff_diff.design import _planned_mde

        lower = np.array([-1.0, -2.0, -3.0, -4.0, -5.0])
        upper = np.array([1.5, 1.0, 0.5, 2.0, 3.0])
        # k = 4 of 5: the fourth smallest of -lower (4) and of upper (2).
        assert _planned_mde(lower, upper, 0.8) == 4.0
        assert _planned_mde(-upper, -lower, 0.8) == 4.0
        assert _planned_mde(np.array([1.0]), np.array([2.0]), 0.8) == 2.0


# ---------------------------------------------------------------------------
# The design lock of declared treated units
# ---------------------------------------------------------------------------

# The analysis of a declared lock: the diagnosed periods 1..40, four later
# periods, and adoption at 43, so the locked window (4 + 2) is periods 39..44.
ADOPTION = 43


def declared_frame(panel, cohorts=((ADOPTION, DECLARED),), n_new=4):
    frame = analysis_frame(panel, n_new=n_new, cohorts=cohorts)
    frame["treated"] = (frame["g"] > 0).astype(int)
    frame["post"] = (frame["period"] >= ADOPTION).astype(int)
    return frame


def window(frame, first=ADOPTION - 4, last=ADOPTION + 1):
    return frame[frame["period"].between(first, last)]


def quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def lock_rerun_stub(monkeypatch, change):
    """Replace what the lock's rerun returns: ``change(output) -> output``."""
    import diff_diff.design as design

    original = design._run_dates_estimator

    def stub(phase, *args, **kwargs):
        output = original(phase, *args, **kwargs)
        return change(list(output)) if phase == "lock" else output

    monkeypatch.setattr(design, "_run_dates_estimator", stub)


@pytest.fixture(scope="module")
def declared_cs():
    panel = dates_panel()
    return panel, run_dates(panel, [CallawaySantAnna()], power=0.8)


@pytest.fixture(scope="module")
def declared_cs_lock(declared_cs):
    _, result = declared_cs
    return result.lock(progress=False)


@pytest.fixture(scope="module")
def declared_pair():
    panel = dates_panel()
    estimators = {"did": DifferenceInDifferences(), "cs": CallawaySantAnna()}
    return panel, quiet(run_dates, panel, estimators, power=0.8)


class TestTreatedUnitsLock:
    def test_period_digests(self, declared_cs):
        panel, result = declared_cs
        periods = list(range(1, 41))
        assert result.time_periods == periods
        assert result._period_sha256 == [
            _data_fingerprint(panel[panel["period"] == p], "unit", "period")[0] for p in periods
        ]
        assert run(make_panel(), [DifferenceInDifferences()])._period_sha256 == []

    def test_one_estimator_records_the_declared_design(self, declared_cs, declared_cs_lock):
        _, result = declared_cs
        lock = declared_cs_lock
        label = "CallawaySantAnna"
        assert lock.rerun_results == []
        assert lock.schema_version == "1.4"
        assert lock.treated_units == [_encode_cell(unit) for unit in DECLARED]
        assert lock.n_pre == 4
        assert lock.period_sha256 == result._period_sha256
        null, units = result.power_results[label][0], result._units_cells[label]
        n_effective = result._n_effective[label]
        expected = {
            "placebo_dates": {
                "rejection_rate": null.rejection_rate,
                "n_scored": N_DATES,
                "n_lost": 0,
                "n_effective": n_effective,
                "bound": _size_bound(0.05, n_effective),
                "passed": result._size_checks[label]["dates"],
            },
            "random_units": {
                "rejection_rate": units.rejection_rate,
                "n_scored": N_DRAWS,
                "n_lost": 0,
                "bound": _size_bound(0.05, N_DRAWS),
                "passed": result._size_checks[label]["units"],
            },
        }
        assert lock.size_checks == expected
        assert result.to_dict()["size_checks"] == {label: expected}
        assert lock.size_controlled == (
            expected["placebo_dates"]["passed"] and expected["random_units"]["passed"]
        )
        payload = json.loads(lock.to_json())
        # One adoption period and no estimand: every field but these two.
        assert set(payload) == {f.name for f in dataclasses.fields(DesignLock)} - {
            "treated_periods",
            "estimand",
        }
        assert DesignLock.from_json(lock.to_json()) == lock

    def test_summary(self, declared_cs_lock):
        text = declared_cs_lock.summary()
        assert "Declared treated units:          5" in text
        assert "Periods per fit (pre + post):    4 + 2" in text
        assert "comparison run (one estimator, nothing was chosen)" in text
        assert "Placebo-date check:" in text and "Random-units check:" in text
        assert "the placebo date moves through the history" in text
        assert "Placebo-treated units" not in text

    def test_old_diagnosis_without_period_digests(self, declared_cs):
        panel, result = declared_cs
        state = dict(result.__dict__)
        del state["_period_sha256"]
        old = DesignDiagnosisResults.__new__(DesignDiagnosisResults)
        old.__setstate__(state)
        assert old._period_sha256 == []
        with pytest.raises(ValueError, match="pass data= \\(the diagnosed panel\\)"):
            old.lock(progress=False)
        assert old.lock(data=panel, progress=False).period_sha256 == result._period_sha256

    def test_several_estimators_rerun_the_chosen_one(self, declared_pair, monkeypatch):
        panel, result = declared_pair
        calls = {"cs": 0}
        original = CallawaySantAnna.fit

        def counting(self, *args, **kwargs):
            calls["cs"] += 1
            return original(self, *args, **kwargs)

        monkeypatch.setattr(CallawaySantAnna, "fit", counting)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lock = result.lock("did", data=panel, progress=False)
        assert calls["cs"] == 0
        messages = [str(w.message) for w in caught if "redraws only" in str(w.message)]
        assert len(messages) == 1
        assert re.search(r"by \d+ percentage points or less on average", messages[0])
        both = np.isfinite(result.mde["did"]) and lock.mde is not None
        assert ("minimum detectable effect" in messages[0]) == both
        compared = [r for r in lock.comparison_results if r["label"] == "did"]
        for name in _CELL_FIELDS:
            np.testing.assert_allclose(
                lock.rerun_results[0][name], compared[0][name], rtol=1e-14, equal_nan=True
            )
        units = lock.size_checks["random_units"]
        assert units["n_scored"] + units["n_lost"] == N_DRAWS
        assert "placebo dates repeat the comparison" in lock.summary()

    def test_comparison_fails_rerun_passes(self, declared_pair, monkeypatch):
        panel, result = declared_pair
        result = copy.deepcopy(result)
        assert result._size_checks["did"] == {"dates": True, "units": True}
        result._size_checks["did"]["units"] = False
        result.size_controlled["did"] = False
        result.mde["did"] = float("nan")
        with pytest.warns(UserWarning, match="random-units check: comparison") as caught:
            lock = result.lock("did", data=panel, progress=False)
        assert lock.size_controlled is True
        assert lock.mde is not None and np.isfinite(lock.mde)
        text = [str(w.message) for w in caught if "different verdicts" in str(w.message)]
        assert len(text) == 1 and "placebo-date check" not in text[0]

    def test_rerun_of_an_earlier_alpha_now_refused(self, declared_pair):
        """A diagnosis of an earlier version at alpha in [1/3, 0.5) cannot be
        rerun: its placebo-date check could not pass at any history length, so
        the lock says why instead of asking for more periods."""
        panel, result = declared_pair
        result = copy.deepcopy(result)
        result.alpha = 0.35
        # A rerun already made for another label: the refusal comes before the
        # warning about a second comparison, and records nothing.
        result._rerun_labels = ["cs"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match=r"alpha=0\.35.*below 1/3") as caught:
                result.lock("did", data=panel, progress=False)
        assert "Too few periods" not in str(caught.value)
        assert result._rerun_labels == ["cs"]

    def test_comparison_passes_rerun_fails(self, declared_pair, monkeypatch):
        panel, result = declared_pair

        def fail_units(output):
            output[2], output[3] = False, float("nan")
            output[6] = {"dates": True, "units": False}
            return output

        lock_rerun_stub(monkeypatch, fail_units)
        with pytest.warns(UserWarning, match="different verdicts for 'did'") as caught:
            lock = result.lock("did", data=panel, progress=False)
        assert lock.size_controlled is False and lock.mde is None
        assert lock.size_checks["random_units"]["passed"] is False
        text = [str(w.message) for w in caught if "different verdicts" in str(w.message)][0]
        assert "random-units check: comparison" in text and "Its power is not meaningful" in text

    def test_every_units_draw_lost(self, declared_pair, monkeypatch):
        panel, result = declared_pair

        def lose_units(output):
            units = copy.copy(output[5])
            units.n_simulation_failures = units.n_simulations + units.n_simulation_failures
            units.n_simulations = 0
            units.rejection_rate = float("nan")
            output[5] = units
            output[2], output[3] = False, float("nan")
            output[6] = {"dates": True, "units": False}
            return output

        lock_rerun_stub(monkeypatch, lose_units)
        lock = quiet(result.lock, "did", data=panel, progress=False)
        units = lock.size_checks["random_units"]
        assert units["rejection_rate"] is None and units["bound"] is None
        assert units["n_scored"] == 0 and units["n_lost"] == N_DRAWS
        assert DesignLock.from_json(lock.to_json()) == lock

    def test_timestamp_unit_labels(self):
        # Timezone-aware labels are recorded in UTC, so the lock round-trips
        # and the realized set compares equal.
        start = pd.Timestamp("2020-01-01", tz="US/Eastern")

        def stamped(frame):
            return frame.assign(unit=start + pd.to_timedelta(frame["unit"], unit="D"))

        panel = dates_panel()
        frame = stamped(declared_frame(panel))
        declared = [start + pd.Timedelta(days=unit) for unit in DECLARED]
        result = run_dates(stamped(panel), [DifferenceInDifferences()], treated_units=declared)
        lock = result.lock(progress=False)
        assert lock.treated_units == [_encode_cell(stamp.tz_convert("UTC")) for stamp in declared]
        assert DesignLock.from_json(lock.to_json()) == lock
        reconciliation = quiet(lock.fit, frame, treatment="treated", post="post")
        assert statuses(reconciliation)["treated_units"] == "match"
        assert reconciliation.status == "match"


class TestDeclaredLockCompatibility:
    def test_random_lock_keeps_the_1_0_keys(self):
        panel, result = diagnosed()
        lock = result.lock("did", data=panel, progress=False)
        assert all(getattr(lock, name) is None for name in _DECLARED_LOCK_FIELDS)
        assert not set(lock.to_dict()) & set(_DECLARED_LOCK_FIELDS)
        assert result.to_dict()["size_checks"] is None

    def test_a_1_0_file_loads(self):
        panel, result = diagnosed()
        payload = result.lock("did", data=panel, progress=False).to_dict()
        payload["schema_version"] = "1.0"
        payload["sha256"] = _lock_digest({k: v for k, v in payload.items() if k != "sha256"})
        loaded = DesignLock.from_dict(payload)
        assert loaded.schema_version == "1.0" and loaded.treated_units is None

    def test_declared_fields_come_together(self, declared_cs_lock):
        payload = declared_cs_lock.to_dict()
        del payload["size_checks"]
        with pytest.raises(ValueError, match="come together"):
            DesignLock.from_dict(payload)


class TestTreatedUnitsReconcile:
    def reconcile(self, lock, frame, **columns):
        estimator = lock.to_estimator()
        results = quiet(estimator.fit, frame, outcome="y", unit="unit", time="period", **columns)
        return lock.reconcile(
            estimator,
            outcome="y",
            unit="unit",
            time="period",
            data=frame,
            results=results,
            **columns,
        )

    def test_match_on_the_locked_window(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        reconciliation = self.reconcile(
            declared_cs_lock, window(declared_frame(panel)), first_treat="g"
        )
        assert reconciliation.status == "match"
        assert {"treated_units", "n_pre", "data_sha256"} <= set(statuses(reconciliation))

    @pytest.mark.parametrize("members", [[1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]])
    def test_other_treated_units_deviate(self, declared_cs, declared_cs_lock, members):
        panel, _ = declared_cs
        frame = window(declared_frame(panel, cohorts=((ADOPTION, members),)))
        reconciliation = self.reconcile(declared_cs_lock, frame, first_treat="g")
        assert "treated_units" in deviating(reconciliation)

    def test_a_longer_pre_window_deviates(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        frame = window(declared_frame(panel), first=ADOPTION - 6)
        reconciliation = self.reconcile(declared_cs_lock, frame, first_treat="g")
        assert deviating(reconciliation) == {"n_pre"}
        row = [c for c in reconciliation.checks if c["item"] == "n_pre"][0]
        assert row["locked"] == 4 and row["realized"] == 6

    def test_n_pre_needs_post(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        frame = window(declared_frame(panel))
        estimator = declared_cs_lock.to_estimator()
        reconciliation = declared_cs_lock.reconcile(
            estimator, outcome="y", unit="unit", time="period", treatment="treated", data=frame
        )
        assert statuses(reconciliation)["n_pre"] == "not_checked"
        assert statuses(reconciliation)["treated_units"] == "match"

    def test_several_adoption_periods(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        frame = window(declared_frame(panel, cohorts=((ADOPTION, [0, 1, 2]), (44, [3, 4]))))
        reconciliation = self.reconcile(declared_cs_lock, frame, first_treat="g")
        row = [c for c in reconciliation.checks if c["item"] == "n_pre"][0]
        assert row["status"] == "deviates" and row["realized"] == "several adoption periods"

    def test_fingerprint_on_the_shared_periods(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        frame = window(declared_frame(panel))
        assert (
            statuses(self.reconcile(declared_cs_lock, frame, first_treat="g"))["data_sha256"]
            == "match"
        )
        edited = frame.copy()
        edited.loc[(edited["period"] == 39) & (edited["unit"] == 7), "y"] += 1e-9
        assert "data_sha256" in deviating(self.reconcile(declared_cs_lock, edited, first_treat="g"))
        later = frame[frame["period"] > 40]
        row = [
            c
            for c in self.reconcile(declared_cs_lock, later, first_treat="g").checks
            if c["item"] == "data_sha256"
        ][0]
        assert row["status"] == "not_checked"
        assert row["realized"] == "no period of the analysis lies in the diagnosed panel"

    def test_a_gap_inside_the_shared_periods_deviates(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        frame = declared_frame(panel)
        frame = frame[frame["period"].isin([36, 37, 39, 40, 41, 42, 43, 44])]
        row = [
            c
            for c in self.reconcile(declared_cs_lock, frame, first_treat="g").checks
            if c["item"] == "data_sha256"
        ][0]
        assert row["status"] == "deviates" and "[38]" in row["realized"]


@pytest.fixture(scope="module")
def declared_did_lock():
    panel = dates_panel()
    return panel, run_dates(panel, [DifferenceInDifferences()]).lock(progress=False)


class TestTreatedUnitsFit:
    def test_full_data_is_fitted_on_the_window(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        frame = declared_frame(panel)
        with pytest.warns(UserWarning, match="38 earlier and 0 later period") as caught:
            reconciliation = declared_cs_lock.fit(frame, first_treat="g")
        assert any("used periods 39..44" in str(w.message) for w in caught)
        assert reconciliation.status == "match"
        by_hand = quiet(
            CallawaySantAnna().fit,
            window(frame),
            outcome="y",
            unit="unit",
            time="period",
            first_treat="g",
        )
        np.testing.assert_allclose(reconciliation.results.att, by_hand.att, rtol=1e-12)
        np.testing.assert_allclose(reconciliation.results.se, by_hand.se, rtol=1e-12)

    def test_no_warning_on_the_window(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            declared_cs_lock.fit(window(declared_frame(panel)), first_treat="g")
        assert not [w for w in caught if "left out" in str(w.message)]

    def test_two_group_estimator(self, declared_did_lock):
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        reconciliation = quiet(lock.fit, frame, treatment="treated", post="post")
        assert reconciliation.status == "match"
        by_hand = DifferenceInDifferences().fit(
            window(frame), outcome="y", treatment="treated", post="post", unit="unit"
        )
        np.testing.assert_allclose(reconciliation.results.att, by_hand.att, rtol=1e-12)
        np.testing.assert_allclose(reconciliation.results.se, by_hand.se, rtol=1e-12)

    def test_the_window_is_positional(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        frame = declared_frame(panel)
        frame = frame[frame["period"] != 41]  # a gap in the calendar
        reconciliation = quiet(declared_cs_lock.fit, frame, first_treat="g")
        by_hand = quiet(
            CallawaySantAnna().fit,
            frame[frame["period"].isin([38, 39, 40, 42, 43, 44])],
            outcome="y",
            unit="unit",
            time="period",
            first_treat="g",
        )
        np.testing.assert_allclose(reconciliation.results.att, by_hand.att, rtol=1e-12)

    def test_a_short_pre_window_fits_and_deviates(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        frame = declared_frame(panel)
        frame = frame[frame["period"] >= ADOPTION - 2]
        reconciliation = quiet(declared_cs_lock.fit, frame, first_treat="g")
        assert "n_pre" in deviating(reconciliation)

    def test_a_short_post_window_fits_and_deviates(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        frame = declared_frame(panel, n_new=3)
        reconciliation = quiet(declared_cs_lock.fit, frame, first_treat="g")
        assert "n_post_by_cohort" in deviating(reconciliation)

    def test_refusals(self, declared_cs, declared_cs_lock, declared_did_lock):
        panel, _ = declared_cs
        two = declared_frame(panel, cohorts=((ADOPTION, [0, 1]), (44, [2, 3, 4])))
        with pytest.raises(ValueError, match="one adoption period; data has 2"):
            declared_cs_lock.fit(two, first_treat="g")
        none = declared_frame(panel, cohorts=())
        with pytest.raises(ValueError, match="no treated unit"):
            declared_cs_lock.fit(none, first_treat="g")
        _, did_lock = declared_did_lock
        frame = declared_frame(panel)
        gapped = frame.assign(post=frame["post"].where(frame["period"] != 44, 0))
        with pytest.raises(ValueError, match="0 before its first 1 and 1 from then on"):
            did_lock.fit(gapped, treatment="treated", post="post")
        with pytest.raises(ValueError, match="No period of data has post == 1"):
            did_lock.fit(frame.assign(post=0), treatment="treated", post="post")
        with pytest.raises(ValueError, match="no treated unit"):
            did_lock.fit(frame.assign(treated=0), treatment="treated", post="post")


class TestDeclaredLockLabelsAndOutcomes:
    """The declared lock's window and fingerprint read data as the diagnosis does."""

    def test_rational_outcomes_fingerprint_alike(self, declared_cs, declared_cs_lock):
        from fractions import Fraction

        panel, _ = declared_cs
        reconciliation = quiet(
            TestTreatedUnitsReconcile().reconcile,
            declared_cs_lock,
            window(declared_frame(panel)).assign(
                y=lambda f: [Fraction.from_float(v) for v in f["y"]]
            ),
            first_treat="g",
        )
        assert statuses(reconciliation)["data_sha256"] == "match"

    def test_rational_outcomes_under_random_assignment(self):
        from fractions import Fraction

        panel, result = diagnosed()
        exact = panel.assign(y=[Fraction.from_float(v) for v in panel["y"]])
        lock = result.lock("did", data=exact, progress=False)
        frame = analysis_frame(panel)
        frame["treated"] = (frame["unit"] < 10).astype(int)
        frame["post"] = (frame["period"] >= 9).astype(int)
        estimator = lock.to_estimator()
        exact_frame = frame.assign(y=[Fraction.from_float(v) for v in frame["y"]])
        reconciliation = lock.reconcile(
            estimator, outcome="y", unit="unit", time="period", data=exact_frame
        )
        assert statuses(reconciliation)["data_sha256"] == "match"
        edited = exact_frame.copy()
        edited.loc[0, "y"] += Fraction(1, 10**9)
        assert "data_sha256" in deviating(
            lock.reconcile(estimator, outcome="y", unit="unit", time="period", data=edited)
        )

    @pytest.mark.parametrize("family", ["first_treat", "two_group"])
    def test_half_precision_unit_labels(self, family, declared_cs_lock, declared_did_lock):
        panel, did_lock = declared_did_lock
        frame = declared_frame(panel)
        frame["unit"] = frame["unit"].astype(np.float16)
        if family == "first_treat":
            reconciliation = quiet(declared_cs_lock.fit, frame, first_treat="g")
        else:
            reconciliation = quiet(did_lock.fit, frame, treatment="treated", post="post")
        assert reconciliation.status == "match"

    def test_unsigned_periods_with_stacked(self):
        panel = dates_panel()
        lock = quiet(run_dates, panel, [StackedDiD(kappa_pre=3, kappa_post=1)]).lock(progress=False)
        frame = declared_frame(panel)
        frame["period"] = frame["period"].astype(np.uint8)
        frame["g"] = frame["g"].astype(np.uint8)
        reconciliation = quiet(lock.fit, frame, first_treat="g")
        assert np.isfinite(reconciliation.results.att)
        assert reconciliation.status == "match"

    def test_nullable_cohorts_with_stacked(self):
        """A nullable integer cohort column with zero-coded controls (IC-10,
        IC-15) fits as its NumPy copy does."""
        panel = dates_panel()
        lock = quiet(run_dates, panel, [StackedDiD(kappa_pre=3, kappa_post=1)]).lock(progress=False)
        frame = declared_frame(panel)
        assert (frame["g"] == 0).any() and set(frame["g"]) == {0, ADOPTION}
        reference = quiet(lock.fit, frame, first_treat="g")
        nullable = quiet(lock.fit, frame.astype({"g": "Int64"}), first_treat="g")
        assert nullable.status == reference.status == "match"
        assert nullable.results.att == reference.results.att
        assert nullable.results.se == reference.results.se

    def test_no_shared_period_needs_no_history_columns(self, declared_cs, declared_cs_lock):
        panel, _ = declared_cs
        lock = declared_cs_lock
        frame = declared_frame(panel)
        later = frame[frame["period"] > 40].drop(columns=["y"]).assign(z=1.0)
        row = [
            c
            for c in lock.reconcile(
                lock.to_estimator(), outcome="y", unit="unit", time="period", data=later
            ).checks
            if c["item"] == "data_sha256"
        ][0]
        assert row["status"] == "not_checked"

    def test_post_must_be_binary(self, declared_did_lock):
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        frame.loc[frame["period"] == 2, "post"] = 2
        with pytest.raises(ValueError, match="'post' must hold only 0 and 1"):
            lock.fit(frame, treatment="treated", post="post")

    def test_categorical_calendar_with_unused_categories(self, declared_did_lock):
        """Unused period categories are not periods: the window and n_pre match
        the integer calendar's (pandas 2.x groups unused categories unless
        observed=True)."""
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        periods = sorted(frame["period"].unique())
        levels = [periods[0] - 1] + periods  # one unused leading category
        categorical = frame.assign(
            period=pd.Categorical(frame["period"], categories=levels, ordered=True)
        )
        reference = quiet(lock.fit, frame, treatment="treated", post="post")
        other = quiet(lock.fit, categorical, treatment="treated", post="post")
        assert other.status == reference.status == "match"
        assert other.results.att == reference.results.att
        assert other.results.se == reference.results.se
        for data in (frame, categorical):
            checks = lock.reconcile(
                lock.to_estimator(),
                outcome="y",
                unit="unit",
                time="period",
                treatment="treated",
                post="post",
                data=window(data),
            ).checks
            rows = {c["item"]: c for c in checks}
            assert rows["n_pre"]["realized"] == lock.n_pre, rows["n_pre"]

    @pytest.mark.parametrize("calendar", ["reordered", "text", "window_text", "mixed"])
    def test_categorical_calendar_order(self, declared_did_lock, calendar):
        """The window is taken in calendar order: an ordered categorical's own
        (text labels sort m10 before m9), else the labels', whatever order the
        categories are listed in."""
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        if calendar == "window_text":
            frame = window(frame)
        periods = sorted(frame["period"].unique())
        reference = quiet(lock.fit, frame, treatment="treated", post="post")
        if calendar == "reordered":
            moved = ADOPTION - 2
            levels = [p for p in periods if p != moved] + [moved]
            labels = pd.Categorical(frame["period"], categories=levels)
        else:
            # 98, 99, 100, ...: label order differs from calendar order inside the window.
            names = {p: f"m{p - ADOPTION + 100}" for p in periods}
            levels = [names[p] for p in periods]
            assert sorted(levels) != levels
            if calendar == "mixed":  # labels that cannot be sorted at all
                names[periods[0]] = 0
                levels[0] = 0
            labels = pd.Categorical(frame["period"].map(names), categories=levels, ordered=True)
        other = quiet(lock.fit, frame.assign(period=labels), treatment="treated", post="post")
        assert other.status == reference.status == "match"
        assert other.results.n_obs == reference.results.n_obs
        assert other.results.att == reference.results.att
        assert other.results.se == reference.results.se
        rows = {c["item"]: c for c in other.checks}
        assert rows["n_pre"]["realized"] == lock.n_pre

    def test_an_empty_frame_names_the_missing_post_period(self, declared_did_lock):
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        result = lock.reconcile(
            lock.to_estimator(),
            outcome="y",
            unit="unit",
            time="period",
            treatment="treated",
            post="post",
            data=frame.iloc[:0],
        )
        rows = {c["item"]: c for c in result.checks}
        assert result.status == "deviates"
        assert "no period has post == 1" in str(rows["n_pre"])

    @pytest.mark.parametrize("change", ["gap", "code"])
    def test_post_must_be_one_binary_window(self, declared_did_lock, change):
        """reconcile does not match a post column that fit refuses."""
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        if change == "gap":  # n_pre and the number of post periods still agree
            frame = window(frame, last=ADOPTION + 2)
            frame.loc[frame["period"] == ADOPTION + 1, "post"] = 0
            item, text = "n_pre", "returns to 0"
        else:
            frame = window(frame)
            frame.loc[frame["post"] == 0, "post"] = 2
            item, text = "n_post_by_cohort", "other than 0 and 1"
        with pytest.raises(ValueError, match="'post' must"):
            lock.fit(frame, treatment="treated", post="post")
        result = lock.reconcile(
            lock.to_estimator(),
            outcome="y",
            unit="unit",
            time="period",
            treatment="treated",
            post="post",
            data=frame,
        )
        assert result.status == "deviates"
        row = {c["item"]: c for c in result.checks}[item]
        assert row["status"] == "deviates" and text in str(row["realized"])

    def test_treatment_must_be_binary(self, declared_did_lock):
        """TwoWayFixedEffects multiplies the raw codes: controls coded 2 would
        flip the estimate while the treated set still looks right."""
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        frame.loc[frame["treated"] == 0, "treated"] = 2
        with pytest.raises(ValueError, match="'treated' must hold only 0 and 1"):
            lock.fit(frame, treatment="treated", post="post")
        checks = lock.reconcile(
            lock.to_estimator(),
            outcome="y",
            unit="unit",
            time="period",
            treatment="treated",
            post="post",
            data=frame,
        ).checks
        rows = {c["item"]: c for c in checks}
        for item in ("n_treated", "treated_units"):
            assert rows[item]["status"] == "deviates", item
        varying = declared_frame(panel)
        first = varying["unit"] == varying["unit"].iloc[0]
        varying.loc[first & (varying["period"] == 2), "treated"] = (
            1 - varying.loc[first & (varying["period"] == 2), "treated"]
        )
        with pytest.raises(ValueError, match="'treated' varies within a unit"):
            lock.fit(varying, treatment="treated", post="post")

    def test_missing_period_labels_are_refused(self, declared_cs, declared_cs_lock):
        """Dropping rows with no period label would move the window onto
        other periods (period 38 in place of 41) without a word."""
        panel, _ = declared_cs
        frame = declared_frame(panel)
        frame["period"] = frame["period"].astype(float)
        frame.loc[frame["period"] == 41, "period"] = np.nan
        with pytest.raises(
            ValueError, match=r"DesignLock.fit: time column 'period' has \d+ missing"
        ):
            declared_cs_lock.fit(frame, first_treat="g")


class TestFingerprintOutcomeRule:
    """The fingerprint reads the outcome by the library's rule (IC-01 to IC-03)."""

    @pytest.fixture(scope="class")
    def binary(self):
        panel = dates_panel()
        panel["y"] = (panel["y"] > panel["y"].median()).astype(float)
        lock = run_dates(panel, [DifferenceInDifferences()]).lock(progress=False)
        return panel, lock

    def data_row(self, lock, frame):
        estimator = lock.to_estimator()
        checks = lock.reconcile(
            estimator, outcome="y", unit="unit", time="period", data=frame
        ).checks
        return [c for c in checks if c["item"] == "data_sha256"][0]

    def test_sparse_bool_outcome_matches_and_fits_alike(self, binary):
        panel, lock = binary
        frame = declared_frame(panel)
        frame["y"] = (frame["y"] > 0.5).astype(float)
        sparse = frame.assign(y=pd.arrays.SparseArray(frame["y"] > 0.5, fill_value=False))
        assert self.data_row(lock, window(sparse))["status"] == "match"
        dense_fit = quiet(lock.fit, frame, treatment="treated", post="post")
        sparse_fit = quiet(lock.fit, sparse, treatment="treated", post="post")
        assert sparse_fit.status == "match"
        assert sparse_fit.results.att == dense_fit.results.att
        assert sparse_fit.results.se == dense_fit.results.se

    def test_outcomes_an_estimator_refuses_deviate(self, declared_cs, declared_cs_lock):
        from fractions import Fraction

        panel, _ = declared_cs
        frame = window(declared_frame(panel))
        as_text = frame.assign(y=frame["y"].map(repr))
        row = self.data_row(declared_cs_lock, as_text)
        assert row["status"] == "deviates" and "unavailable" in row["realized"]
        # A rational that rounds to the same float but is not that float.
        inexact = frame.assign(y=[Fraction.from_float(v) + Fraction(1, 10**40) for v in frame["y"]])
        row = self.data_row(declared_cs_lock, inexact)
        assert row["status"] == "deviates" and "unavailable" in row["realized"]

    def test_lock_refuses_such_data(self):
        panel, result = diagnosed()
        with pytest.raises(ValueError):
            result.lock("did", data=panel.assign(y=panel["y"].map(repr)), progress=False)


class TestBigEndianOutcome:
    """A big-endian float64 outcome (IC-01) is read like a native one."""

    @staticmethod
    def big_endian(frame):
        return frame.assign(y=frame["y"].astype(">f8"))

    def test_random_assignment_reconcile(self):
        panel, result = diagnosed()
        lock = result.lock("did", data=self.big_endian(panel), progress=False)
        frame = self.big_endian(analysis_frame(panel))
        reconciliation = lock.reconcile(
            lock.to_estimator(), outcome="y", unit="unit", time="period", data=frame
        )
        assert statuses(reconciliation)["data_sha256"] == "match"

    def test_lock_data_truncated_at_the_real_adoption(self):
        frame = self.big_endian(analysis_frame(make_panel(seed=3)))
        estimators = {"did": DifferenceInDifferences(), "cs": CallawaySantAnna()}
        result = quiet(
            diagnose_design,
            frame,
            "y",
            "unit",
            "period",
            estimators,
            first_treat="g",
            cohort_periods=[6],
            n_treated=10,
            n_simulations=4,
            seed=1,
            progress=False,
        )
        lock = quiet(result.lock, "cs", data=frame, progress=False)
        assert lock.data_sha256 == result.data_sha256

    def test_declared_fit(self, declared_did_lock):
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        native = quiet(lock.fit, frame, treatment="treated", post="post")
        swapped = quiet(lock.fit, self.big_endian(frame), treatment="treated", post="post")
        assert swapped.status == "match"
        assert swapped.results.att == native.results.att
        assert swapped.results.se == native.results.se


def _check(reconciliation, item):
    return [c for c in reconciliation.checks if c["item"] == item][0]


def _with_controls_coded(frame, code, members=range(15, 20)):
    frame = frame.copy()
    frame["g"] = frame["g"].astype(float)
    frame.loc[frame["unit"].isin(list(members)), "g"] = code
    return frame


class TestLockCohortCodes:
    """A missing, -inf or negative cohort (IC-15), or one at or above 2**53 (IC-11),
    is refused or deviates in the lock."""

    CODES = [np.nan, -np.inf, -1.0, "pd.NA"]

    @staticmethod
    def coded(frame, code):
        if isinstance(code, str):
            coded = _with_controls_coded(frame, np.nan)
            return coded.assign(g=pd.array(coded["g"], dtype="Float64"))
        return _with_controls_coded(frame, code)

    def reconcile(self, lock, frame):
        return lock.reconcile(
            lock.to_estimator(),
            outcome="y",
            unit="unit",
            time="period",
            first_treat="g",
            data=frame,
        )

    def test_callaway_santanna_refuses_nan_coded_controls(self, staggered):
        """The estimator's own entry check refuses the same codes (IC-15)."""
        panel, _ = staggered
        frame = _with_controls_coded(analysis_frame(panel), np.nan)
        with pytest.raises(ValueError, match="CallawaySantAnna: cohort column 'g'.*IC-15"):
            CallawaySantAnna().fit(frame, "y", "unit", "period", "g")

    def test_label_above_the_bound(self, staggered):
        # The design stage reads cohorts through float64, which merges 2**53 and 2**53 + 1.
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame.loc[frame["unit"] < 3, "g"] = 2**53 + 1
        row = _check(quiet(self.reconcile, lock, frame), "n_treated")
        assert row["status"] == "deviates" and "IC-11" in str(row["realized"])
        with pytest.raises(ValueError, match="label column 'g' holds.*IC-11"):
            quiet(
                diagnose_design,
                frame,
                "y",
                "unit",
                "period",
                {"cs": CallawaySantAnna()},
                first_treat="g",
                cohort_periods=[6],
                n_treated=10,
                n_simulations=4,
                seed=1,
                progress=False,
            )

    @pytest.mark.parametrize("code", CODES)
    def test_random_assignment(self, staggered, code):
        panel, lock = staggered
        frame = self.coded(analysis_frame(panel), code)
        with pytest.raises(ValueError, match="IC-15"):
            lock.fit(frame, first_treat="g")
        row = _check(quiet(self.reconcile, lock, frame), "n_treated")
        assert row["status"] == "deviates"
        assert "IC-15" in str(row["realized"])

    @pytest.mark.parametrize("code", CODES)
    def test_declared_units(self, declared_cs, declared_cs_lock, code):
        panel, _ = declared_cs
        frame = self.coded(declared_frame(panel), code)
        with pytest.raises(ValueError, match="IC-15"):
            quiet(declared_cs_lock.fit, frame, first_treat="g")
        row = _check(quiet(self.reconcile, declared_cs_lock, window(frame)), "n_treated")
        assert row["status"] == "deviates"

    def test_infinite_code_is_never_treated(self, staggered):
        panel, lock = staggered
        frame = _with_controls_coded(analysis_frame(panel), np.inf)
        assert _check(quiet(self.reconcile, lock, frame), "n_treated")["status"] == "match"
        assert quiet(lock.fit, frame, first_treat="g").results is not None

    def test_missing_code_on_a_later_row_is_refused(self, staggered):
        """Every row is checked, not only each unit's first row."""
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame["g"] = frame["g"].astype(float)
        frame.loc[(frame["unit"] == 15) & (frame["period"] > 3), "g"] = np.nan
        with pytest.raises(ValueError, match=r"DesignLock.fit: cohort column 'g' has 8 missing"):
            lock.fit(frame, first_treat="g")

    def test_message_counts_the_rows(self, staggered):
        panel, lock = staggered
        frame = _with_controls_coded(analysis_frame(panel), np.nan, members=[15])
        n_rows = int((frame["unit"] == 15).sum())
        with pytest.raises(ValueError, match=rf"cohort column 'g' has {n_rows} missing.*IC-15"):
            lock.fit(frame, first_treat="g")

    def test_two_group_lock_keeps_its_column_message(self, two_group):
        frame, lock = two_group
        with pytest.raises(ValueError, match="pass treatment= and post="):
            lock.fit(frame.assign(g=np.nan), first_treat="g")


def _run_end_encoded(series, values_type=None, dictionary=False, nulls=False):
    """``nulls``: a missing value becomes Arrow's null instead of NaN."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.compute as pc

    if not hasattr(pc, "run_end_encode"):
        pytest.skip("pyarrow < 12 has no run-end encoding")
    array = pa.array(series.to_numpy(), type=values_type, from_pandas=nulls)
    if dictionary:
        encoded = pa.RunEndEncodedArray.from_arrays(
            pa.array(np.arange(1, len(array) + 1), pa.int32()), array.dictionary_encode()
        )
    else:
        encoded = pc.run_end_encode(array)
    return pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array([encoded])), index=series.index)


def _float_sparse_with_bool_fill(values):
    """A float64 Sparse array whose fill value is ``False`` (the zeros).

    pandas before 3 builds it directly; pandas 3 refuses the fill at
    construction, so the array is assembled from its parts.
    """
    try:
        return pd.arrays.SparseArray(values, fill_value=False, dtype=np.float64)
    except (TypeError, ValueError):
        from pandas._libs.sparse import IntIndex

        dtype = pd.SparseDtype(np.float64, 0.0)
        dtype._fill_value = False
        stored = np.flatnonzero(values != 0).astype(np.int32)
        return pd.arrays.SparseArray._simple_new(
            values[stored], IntIndex(len(values), stored), dtype
        )


def _dictionary_encoded(series):
    """``series`` as an Arrow dictionary-encoded column over its plain values."""
    pa = pytest.importorskip("pyarrow")
    codes, uniques = pd.factorize(series, sort=True)
    encoded = pa.DictionaryArray.from_arrays(
        pa.array(codes, pa.int32()), pa.array(np.asarray(uniques))
    )
    return pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array([encoded])), index=series.index)


class TestRunEndEncodedOutcome:
    """IC-01 covers a run-end-encoded Arrow outcome; Arrow cannot take its rows."""

    def test_random_assignment_reconcile(self, two_group):
        frame, lock = two_group
        encoded = frame.assign(y=_run_end_encoded(frame["y"]))
        dense = lock.reconcile(
            lock.to_estimator(), outcome="y", unit="unit", time="period", data=frame
        )
        checked = lock.reconcile(
            lock.to_estimator(), outcome="y", unit="unit", time="period", data=encoded
        )
        assert statuses(checked)["data_sha256"] == "match"
        assert _check(checked, "data_sha256") == _check(dense, "data_sha256")

    def test_random_assignment_fit(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        dense = quiet(lock.fit, frame, first_treat="g")
        encoded = quiet(lock.fit, frame.assign(y=_run_end_encoded(frame["y"])), first_treat="g")
        assert encoded.status == dense.status
        assert encoded.results.att == dense.results.att
        assert encoded.results.se == dense.results.se

    def test_declared_fit(self, declared_did_lock):
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        dense = quiet(lock.fit, frame, treatment="treated", post="post")
        encoded = quiet(
            lock.fit, frame.assign(y=_run_end_encoded(frame["y"])), treatment="treated", post="post"
        )
        assert encoded.status == "match"
        assert encoded.results.att == dense.results.att
        assert encoded.results.se == dense.results.se

    def test_nested_encoding_is_refused_or_deviates(self, two_group, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        with pytest.raises(TypeError):
            lock.fit(frame.assign(y=_run_end_encoded(frame["y"], dictionary=True)), first_treat="g")
        frame, lock = two_group
        nested = frame.assign(y=_run_end_encoded(frame["y"], dictionary=True))
        row = _check(
            lock.reconcile(
                lock.to_estimator(), outcome="y", unit="unit", time="period", data=nested
            ),
            "data_sha256",
        )
        assert row["status"] == "deviates" and "unavailable" in row["realized"]

    def test_inexact_integer_outcome_deviates(self, two_group):
        pa = pytest.importorskip("pyarrow")
        frame, lock = two_group
        big = pd.Series(np.full(len(frame), 2**53 + 1, dtype=np.int64), index=frame.index)
        inexact = frame.assign(y=_run_end_encoded(big, values_type=pa.int64()))
        row = _check(
            lock.reconcile(
                lock.to_estimator(), outcome="y", unit="unit", time="period", data=inexact
            ),
            "data_sha256",
        )
        assert row["status"] == "deviates" and "unavailable" in row["realized"]


@pytest.fixture(scope="module")
def declared_covariate_lock():
    """A declared-units lock whose diagnosed panel holds a covariate ``x``."""
    panel = dates_panel()
    panel["x"] = np.random.default_rng(3).normal(size=len(panel))
    return panel, run_dates(panel, [CallawaySantAnna()]).lock(progress=False)


class TestRunEndEncodedCovariate:
    """Every run-end-encoded column is decoded before rows are taken, without
    converting a value, so the window and the fingerprint can take its rows."""

    @pytest.mark.parametrize("text", [False, True])
    def test_declared_fit_and_reconcile(self, declared_covariate_lock, text):
        panel, lock = declared_covariate_lock
        assert "x" in lock.data_columns
        # The diagnosed covariate, and values for the periods after the panel.
        frame = declared_frame(panel).merge(panel[["unit", "period", "x"]], how="left")
        frame["x"] = frame["x"].fillna(0.5)
        if text:
            frame = frame.assign(label=frame["unit"].map(lambda u: f"market {u % 3}"))

        def encode(each):
            each = each.assign(x=_run_end_encoded(each["x"]))
            return each.assign(label=_run_end_encoded(each["label"])) if text else each

        encoded = encode(frame)
        dense = quiet(lock.fit, frame, first_treat="g")
        fitted = quiet(lock.fit, encoded, first_treat="g")
        assert fitted.status == dense.status == "match"
        assert fitted.results.att == dense.results.att
        assert fitted.results.se == dense.results.se
        result = lock.reconcile(
            lock.to_estimator(),
            outcome="y",
            unit="unit",
            time="period",
            first_treat="g",
            data=encode(window(frame)),
        )
        assert _check(result, "data_sha256")["status"] == "match"

    def test_covariate_adjusted_fit(self):
        """With ``x`` and ``z`` covariates of the candidate, encoded ``x`` and
        ``z`` give the diagnosis, the lock and the fit of the dense ones, also
        with a missing ``x`` (Arrow's null) in a row no fit reads."""
        covariates = ["x", "z"]
        panel = dates_panel()
        rng = np.random.default_rng(3)
        for name in covariates:
            panel[name] = rng.normal(size=len(panel))
        # An untreated row before the locked fit's window (periods 39 to 44).
        panel.loc[(panel["unit"] == DECLARED[0]) & (panel["period"] == 38), "x"] = np.nan

        def encode(frame):
            return frame.assign(
                **{name: _run_end_encoded(frame[name], nulls=True) for name in covariates}
            )

        kwargs = {"estimator_kwargs": {"covariates": covariates}}
        # Two candidates, so that the lock reruns the chosen one.
        candidates = {"dr": CallawaySantAnna(), "reg": CallawaySantAnna(estimation_method="reg")}
        dense_diagnosis = quiet(run_dates, panel, candidates, **kwargs)
        encoded_diagnosis = quiet(run_dates, encode(panel), candidates, **kwargs)
        assert encoded_diagnosis.data_sha256 == dense_diagnosis.data_sha256
        # Same rates, verdicts and ranges in every table.
        assert encoded_diagnosis.summary() == dense_diagnosis.summary()
        dense_lock = quiet(dense_diagnosis.lock, "dr", data=panel, progress=False)
        lock = quiet(dense_diagnosis.lock, "dr", data=encode(panel), progress=False)
        assert lock.summary() == dense_lock.summary()  # the same rerun
        frame = declared_frame(panel).merge(panel[["unit", "period"] + covariates], how="left")
        # The covariates vary across units in every later period, the
        # baseline included.
        later = frame["period"] > panel["period"].max()
        for name in covariates:
            frame.loc[later, name] = rng.normal(size=int(later.sum()))
        assert frame["x"].isna().sum() == 1  # the lock's own missing row
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dense = lock.fit(frame, first_treat="g")
        # No fit reads the missing row.
        assert not [w for w in caught if "Missing values in covariates" in str(w.message)]
        unadjusted = quiet(
            CallawaySantAnna().fit,
            window(frame),
            outcome="y",
            unit="unit",
            time="period",
            first_treat="g",
        )
        assert dense.results.att != unadjusted.att  # the covariates are used
        fitted = quiet(lock.fit, encode(frame), first_treat="g")
        assert fitted.status == dense.status == "match"
        assert fitted.results.att == dense.results.att
        assert fitted.results.se == dense.results.se

    def test_encoded_role_columns_reconcile_as_dense(self, two_group, declared_did_lock):
        """The columns reconcile reads besides the fingerprint (unit, treatment,
        post) are decoded too, so their storage changes no status."""

        def reconcile(lock, data):
            return statuses(
                lock.reconcile(
                    lock.to_estimator(),
                    outcome="y",
                    unit="unit",
                    time="period",
                    treatment="treated",
                    post="post",
                    data=data,
                )
            )

        frame, lock = two_group
        panel, declared_lock = declared_did_lock
        cases = ((lock, frame), (declared_lock, window(declared_frame(panel))))
        for each_lock, each_frame in cases:
            dense = reconcile(each_lock, each_frame)
            for column in ("unit", "treated", "post"):
                encoded = each_frame.assign(**{column: _run_end_encoded(each_frame[column])})
                assert reconcile(each_lock, encoded) == dense, column

    def test_role_named_through_an_equal_label(self, declared_did_lock):
        """A role pandas selects through an equal label (column 2 for 2.0) is
        decoded too."""
        panel, lock = declared_did_lock
        frame = window(declared_frame(panel)).rename(columns={"treated": 2})

        def reconcile(data):
            return statuses(
                lock.reconcile(
                    lock.to_estimator(),
                    outcome="y",
                    unit="unit",
                    time="period",
                    treatment=2.0,
                    post="post",
                    data=data,
                )
            )

        encoded = frame.copy()
        encoded[2] = _run_end_encoded(frame[2])
        assert reconcile(encoded) == reconcile(frame)

    def test_unread_fingerprint_column_stays_encoded(self, declared_covariate_lock, monkeypatch):
        """With no diagnosed period in the analysis the fingerprint is not
        taken, so its columns are not decoded."""
        import diff_diff.design as design

        panel, lock = declared_covariate_lock
        frame = declared_frame(panel).merge(panel[["unit", "period", "x"]], how="left")
        frame = frame[frame["period"] > 40].assign(x=0.5)
        frame = frame.assign(x=_run_end_encoded(frame["x"]))
        seen = []
        original = design._run_end_decoded
        monkeypatch.setattr(
            design, "_run_end_decoded", lambda column: seen.append(column.name) or original(column)
        )
        result = lock.reconcile(
            lock.to_estimator(),
            outcome="y",
            unit="unit",
            time="period",
            first_treat="g",
            data=frame,
        )
        assert _check(result, "data_sha256")["status"] == "not_checked"
        assert "x" not in seen

    def test_encoded_text_calendar_with_no_diagnosed_period(self, declared_did_lock):
        panel, lock = declared_did_lock
        frame = window(declared_frame(panel))
        frame = frame.assign(period=frame["period"].map(lambda p: f"week {p:02d}"))

        def data_row(data):
            result = lock.reconcile(
                lock.to_estimator(),
                outcome="y",
                unit="unit",
                time="period",
                treatment="treated",
                post="post",
                data=data,
            )
            return _check(result, "data_sha256")["status"]

        assert data_row(frame) == "not_checked"
        assert data_row(frame.assign(period=_run_end_encoded(frame["period"]))) == "not_checked"

    def test_random_assignment_reconcile(self):
        panel = make_panel()
        panel["x"] = np.random.default_rng(4).normal(size=len(panel))
        lock = run(panel, [DifferenceInDifferences()]).lock(progress=False)
        assert "x" in lock.data_columns
        # A later period outside the diagnosed panel, so rows are taken.
        later = panel[panel["period"] == 8].assign(period=9)
        frame = pd.concat([panel, later], ignore_index=True)
        encoded = frame.assign(x=_run_end_encoded(frame["x"]))
        result = lock.reconcile(
            lock.to_estimator(), outcome="y", unit="unit", time="period", data=encoded
        )
        assert statuses(result)["data_sha256"] == "match"

    def test_values_are_not_converted(self):
        from diff_diff.design import _selectable_columns

        pa = pytest.importorskip("pyarrow")
        frame = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0],
                "x": [5, 5, 7],
                "f": [0.25, 0.25, 1.5],
                "b": [True, True, False],
                "s": ["a", "a", "b"],
            }
        )
        encoded = frame.assign(
            x=_run_end_encoded(frame["x"]),
            f=_run_end_encoded(frame["f"]),
            b=_run_end_encoded(frame["b"]),
            s=_run_end_encoded(frame["s"]),
            m=_run_end_encoded(pd.Series([1.0, np.nan, 3.0]), pa.int64(), nulls=True),
            g=_run_end_encoded(pd.Series([0.5, np.nan, np.nan]), nulls=True),
        )
        before = encoded.dtypes.copy()
        read = _selectable_columns(encoded, "y")
        assert encoded.dtypes.equals(before)  # the caller's frame is unchanged
        # Numbers and booleans with no missing value become NumPy columns.
        assert read["x"].dtype == np.int64 and read["x"].tolist() == [5, 5, 7]
        assert read["f"].dtype == np.float64 and read["f"].tolist() == [0.25, 0.25, 1.5]
        assert read["b"].dtype == np.bool_ and read["b"].tolist() == [True, True, False]
        # Floats with a missing value become floats with NaN.
        assert read["g"].dtype == np.float64 and read["g"].isna().tolist() == [False, True, True]
        # Text, and integers with a missing value, keep their plain Arrow type.
        assert str(read["s"].dtype) in ("string[pyarrow]", "large_string[pyarrow]")
        assert str(read["m"].dtype) == "int64[pyarrow]"
        assert read["m"].isna().tolist() == [False, True, False]
        assert read.iloc[[2, 0]]["x"].tolist() == [7, 5]


class TestBoundWordingAndRerunWarning:
    def test_a_check_can_fail_below_its_bound(self):
        """80 scored and 20 lost: the loss rule fails the check at a rate of 0."""
        bound = _size_bound(0.05, 80)
        assert np.isfinite(bound) and bound > 0
        assert _size_controlled(0.0, 80, 20, 0.05) is False

    def test_summaries_explain_the_bound(self, declared_cs, declared_cs_lock):
        _, result = declared_cs
        for text in (result.summary(), declared_cs_lock.summary()):
            assert "Bound" in text or "bound" in text
            assert "more than 10% of its fits are lost" in text
            footnote = [line for line in text.splitlines() if "fits are lost" in line]
            assert footnote and all(len(line) <= 78 for line in footnote)
        assert "Fails above" not in result.summary()
        assert "fails above" not in declared_cs_lock.summary()

    def test_mde_clause_needs_equal_values(self, declared_pair):
        from diff_diff.design import _warn_dates_rerun

        _, result = declared_pair
        label = next(lb for lb, value in result.mde.items() if np.isfinite(value))
        cell = result.power_results[label][0]
        chosen = None  # read only when the placebo-date cells differ
        with pytest.warns(UserWarning) as same:
            _warn_dates_rerun(result, label, chosen, cell, result.mde[label])
        with pytest.warns(UserWarning) as other:
            _warn_dates_rerun(result, label, chosen, cell, result.mde[label] * 1.5)
        assert "minimum detectable effect" in str(same[0].message)
        assert "minimum detectable effect" not in str(other[0].message)

    def test_fingerprint_does_not_depend_on_row_order(self, declared_did_lock):
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        shuffled = frame.sample(frac=1.0, random_state=3)
        result = quiet(lock.fit, shuffled, treatment="treated", post="post")
        assert statuses(result)["data_sha256"] == "match"


@pytest.fixture(scope="module")
def adopted_random():
    """A two-estimator diagnosis whose data holds a real adoption (period 9)."""
    panel = make_panel(n_periods=10, seed=80)
    panel["g"] = np.where(panel["unit"] < 3, 9, 0)
    estimators = {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()}
    result = run(
        panel, estimators, n_simulations=12, effect_sizes=[1.0], first_treat="g", n_treated=5
    )
    return panel, result


@pytest.fixture(scope="module")
def adopted_declared():
    """A declared diagnosis whose data holds the real adoption, so rows are truncated."""
    frame = analysis_frame(dates_panel(), n_new=4, cohorts=((ADOPTION, DECLARED),))
    estimators = {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()}
    return frame, quiet(run_dates, frame, estimators, first_treat="g", power=0.8)


class TestRunEndEncodedTruncation:
    """IC-01: the shared truncation step takes rows of a run-end-encoded outcome."""

    @pytest.mark.parametrize("mode", ["adopted_random", "adopted_declared"])
    def test_lock_matches_dense(self, request, mode):
        frame, result = request.getfixturevalue(mode)
        dense = quiet(result.lock, "did", data=frame, progress=False)
        encoded = quiet(
            result.lock, "did", data=frame.assign(y=_run_end_encoded(frame["y"])), progress=False
        )
        assert encoded.to_dict() == dense.to_dict()
        assert encoded.sha256 == dense.sha256

    def test_diagnosis_matches_dense(self, adopted_random):
        panel, result = adopted_random
        encoded = run(
            panel.assign(y=_run_end_encoded(panel["y"])),
            {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()},
            n_simulations=12,
            effect_sizes=[1.0],
            first_treat="g",
            n_treated=5,
        )
        assert encoded.data_sha256 == result.data_sha256
        assert encoded.n_dropped == result.n_dropped > 0

    @staticmethod
    def _inexact_after(frame, period, before=False):
        """An int64 outcome holding 2**53 + 1 (not exact in float64) from ``period`` on
        (or, with ``before``, before ``period``)."""
        pa = pytest.importorskip("pyarrow")
        values = np.round(frame["y"].to_numpy() * 1000).astype(np.int64)
        periods = frame["period"].to_numpy()
        values[periods < period if before else periods >= period] = 2**53 + 1
        dense = frame.assign(y=values)
        encoded = frame.assign(
            y=_run_end_encoded(pd.Series(values, index=frame.index), values_type=pa.int64())
        )
        return dense, encoded

    def test_unused_inexact_rows_do_not_matter_to_lock(self, adopted_random):
        panel, _ = adopted_random
        dense, encoded = self._inexact_after(panel, 9)
        estimators = {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()}
        result = run(
            dense, estimators, n_simulations=12, effect_sizes=[1.0], first_treat="g", n_treated=5
        )
        locks = [quiet(result.lock, "did", data=data, progress=False) for data in (dense, encoded)]
        assert locks[0].to_dict() == locks[1].to_dict()

    def test_unused_inexact_rows_do_not_matter_to_declared_fit(self, declared_did_lock):
        panel, lock = declared_did_lock
        frame = declared_frame(panel)
        # The locked window is ADOPTION - 4 to ADOPTION + 1; the rows before it are not fitted.
        dense, encoded = self._inexact_after(frame, ADOPTION - 4, before=True)
        fits = [
            quiet(lock.fit, data, treatment="treated", post="post") for data in (dense, encoded)
        ]
        assert fits[1].results.att == fits[0].results.att
        assert fits[1].results.se == fits[0].results.se

    def test_unused_inexact_rows_do_not_matter_to_reconcile(self, two_group):
        frame, lock = two_group
        dense, encoded = self._inexact_after(frame, int(max(lock.time_periods)) + 1)
        rows = [
            _check(
                lock.reconcile(
                    lock.to_estimator(), outcome="y", unit="unit", time="period", data=data
                ),
                "data_sha256",
            )
            for data in (dense, encoded)
        ]
        assert rows[1]["status"] == rows[0]["status"]
        assert rows[1]["realized"] == rows[0]["realized"]


class TestBoolOutcomeDiagnosis:
    """IC-01: a bool outcome is read as 0/1 by the diagnosis, as estimators read it."""

    ESTIMATORS = {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()}

    def diagnose(self, mode, frame):
        if mode == "adopted_random":
            return run(
                frame,
                self.ESTIMATORS,
                n_simulations=12,
                effect_sizes=[1.0],
                first_treat="g",
                n_treated=5,
            )
        return quiet(run_dates, frame, self.ESTIMATORS, first_treat="g", power=0.8)

    @staticmethod
    def forms(frame):
        flags = frame["y"] > frame["y"].median()
        forms = {
            "float": frame.assign(y=flags.astype(float)),
            "bool": frame.assign(y=flags),
            "boolean": frame.assign(y=flags.astype("boolean")),
        }
        return forms

    @pytest.mark.parametrize("mode", ["adopted_random", "adopted_declared"])
    def test_bool_diagnoses_as_zero_one(self, request, mode):
        frame, _ = request.getfixturevalue(mode)
        forms = self.forms(frame)
        results = {name: self.diagnose(mode, data) for name, data in forms.items()}
        reference = results["float"]
        for name, result in results.items():
            assert result.data_sha256 == reference.data_sha256, name
            np.testing.assert_equal(result.mde, reference.mde, err_msg=name)
            for label, cells in reference.power_results.items():
                rates = [cell.rejection_rate for cell in result.power_results[label]]
                np.testing.assert_equal(rates, [cell.rejection_rate for cell in cells], name)

    @pytest.mark.parametrize("encoding", ["run-end", "dictionary"])
    @pytest.mark.parametrize("mode", ["adopted_random", "adopted_declared"])
    def test_encoded_bool_diagnoses_and_locks_as_zero_one(self, request, mode, encoding):
        """Each encoding runs whenever its own encoder is available."""
        frame, _ = request.getfixturevalue(mode)
        flags = frame["y"] > frame["y"].median()
        encode = _run_end_encoded if encoding == "run-end" else _dictionary_encoded
        encoded = frame.assign(y=encode(flags))
        dense = frame.assign(y=flags.astype(float))
        reference = self.diagnose(mode, dense)
        result = self.diagnose(mode, encoded)
        assert result.data_sha256 == reference.data_sha256
        np.testing.assert_equal(result.mde, reference.mde)
        for label, cells in reference.power_results.items():
            rates = [cell.rejection_rate for cell in result.power_results[label]]
            np.testing.assert_equal(rates, [cell.rejection_rate for cell in cells])
        locks = [quiet(reference.lock, "did", data=d, progress=False) for d in (dense, encoded)]
        assert locks[1].to_dict() == locks[0].to_dict()

    @pytest.mark.parametrize("mode", ["adopted_random", "adopted_declared"])
    def test_other_forms_the_outcome_rule_accepts(self, request, mode):
        """A dictionary-encoded integer and an object column of Fractions (IC-01)."""
        from fractions import Fraction

        frame, _ = request.getfixturevalue(mode)
        counts = np.round(frame["y"].to_numpy() * 4).astype(np.int64)
        reference = self.diagnose(mode, frame.assign(y=counts.astype(float)))
        forms = {
            "object Fraction": frame.assign(
                y=pd.Series([Fraction(int(c), 1) for c in counts], index=frame.index, dtype=object)
            )
        }
        try:
            forms["dictionary int"] = frame.assign(
                y=_dictionary_encoded(pd.Series(counts, index=frame.index))
            )
        except pytest.skip.Exception:
            pass
        for name, data in forms.items():
            result = self.diagnose(mode, data)
            assert result.data_sha256 == reference.data_sha256, name
            np.testing.assert_equal(result.mde, reference.mde, err_msg=name)

    def test_missing_bool_value_is_refused(self, adopted_random):
        frame, _ = adopted_random
        flags = (frame["y"] > frame["y"].median()).astype("boolean")
        flags.iloc[3] = pd.NA
        with pytest.raises(ValueError, match="missing values"):
            self.diagnose("adopted_random", frame.assign(y=flags))

    @pytest.mark.parametrize("form", ["str", "category", "complex128"])
    def test_non_numeric_outcome_is_still_refused(self, adopted_random, form):
        frame, _ = adopted_random
        with pytest.raises(ValueError, match="must be numeric"):
            self.diagnose("adopted_random", frame.assign(y=frame["y"].astype(form)))

    @pytest.mark.parametrize("mode", ["adopted_random", "adopted_declared"])
    def test_sparse_bool_fill_reads_as_zero(self, request, mode):
        """A float64 Sparse outcome whose fill value is False: the fill rows
        read as 0.0, as estimators read them (IC-01)."""
        frame, _ = request.getfixturevalue(mode)
        dense = (frame["y"] > frame["y"].median()).astype(float)
        sparse = pd.Series(_float_sparse_with_bool_fill(dense.to_numpy()), index=frame.index)
        assert isinstance(sparse.array.fill_value, (bool, np.bool_))
        assert sparse.array.sp_index.npoints < len(sparse)  # fill rows exist
        np.testing.assert_array_equal(_outcome_as_float(sparse, "y"), dense.to_numpy())
        reference = self.diagnose(mode, frame.assign(y=dense))
        result = self.diagnose(mode, frame.assign(y=sparse))
        assert result.data_sha256 == reference.data_sha256
        np.testing.assert_equal(result.mde, reference.mde)
        for label, cells in reference.power_results.items():
            rates = [cell.rejection_rate for cell in result.power_results[label]]
            np.testing.assert_equal(rates, [cell.rejection_rate for cell in cells])

    def test_sparse_missing_and_infinite_outcomes_are_refused(self):
        missing = pd.Series(pd.arrays.SparseArray([1.0, np.nan, 2.0], fill_value=np.nan))
        with pytest.raises(ValueError, match="missing values"):
            _outcome_as_float(missing, "y")
        for fill in (np.inf, -np.inf):
            infinite = pd.Series(pd.arrays.SparseArray([1.0, fill, 2.0], fill_value=fill))
            with pytest.raises(ValueError, match="non-finite"):
                _outcome_as_float(infinite, "y")


def test_declared_lock_without_data_names_the_random_units_check():
    """With declared units the placebo dates repeat; only the random-units
    check is redrawn, and the error says so."""
    estimators = {"did": DifferenceInDifferences(), "twfe": TwoWayFixedEffects()}
    result = quiet(run_dates, dates_panel(), estimators)
    with pytest.raises(ValueError, match="random-units check.*pass data="):
        result.lock("did")


class TestCalendarBelowZero:
    """Placebo frames mark controls 0, which estimators refuse when a period is below 0
    (IC-15): the frames are shifted, and the diagnosis is that of the shifted panel."""

    ESTIMATORS = {"did": DifferenceInDifferences(), "cs": CallawaySantAnna()}

    @staticmethod
    def compare(base, low, shift):
        def rows(result):
            out = result.to_dataframe().select_dtypes("number")
            return out.drop(columns=[c for c in out if "period" in c])

        pd.testing.assert_frame_equal(rows(low), rows(base), rtol=1e-9)
        assert low.size_controlled == base.size_controlled
        assert low.time_periods == [p + shift for p in base.time_periods]
        assert low.cohort_periods == [p + shift for p in base.cohort_periods]

    @staticmethod
    def recorded(function, *args, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = function(*args, **kwargs)
        return result, [str(w.message) for w in caught]

    def test_random_assignment(self):
        panel = make_panel(seed=90)
        low = panel.assign(period=panel["period"] - 4)
        kw = dict(n_treated=10, n_simulations=4)
        base, base_notes = self.recorded(run, panel, self.ESTIMATORS, cohort_periods=[6], **kw)
        got, notes = self.recorded(run, low, self.ESTIMATORS, cohort_periods=[2], **kw)
        self.compare(base, got, -4)
        assert notes == base_notes
        assert got.lock("cs", data=low, progress=False).cohort_periods == [2]

    def test_shift_of_a_narrow_calendar(self):
        # 30 - (-110) = 140 does not fit in int8. Both placebo modes use this helper.
        wide = make_panel(seed=90).assign(period=lambda d: -110 + 20 * (d["period"] - 1))
        narrow = wide.astype({"period": "int8"})
        shifted, cohorts = _labels_from_zero(narrow, "period", np.int8([10]))
        assert sorted(shifted["period"].unique()) == list(range(0, 141, 20))
        assert cohorts.tolist() == [120]
        kw = dict(cohort_periods=[10], n_treated=10)
        results = [run(p, {"did": DifferenceInDifferences()}, **kw) for p in (wide, narrow)]
        pd.testing.assert_frame_equal(*(r.to_dataframe() for r in results))

    # Placebo dates run from 5 to 39: shifted by 10, some are at or below 0.
    @pytest.mark.parametrize("shift", [3, 10])
    def test_declared_units(self, shift):
        panel = dates_panel()
        low = panel.assign(period=panel["period"] - shift)
        base, base_notes = self.recorded(run_dates, panel, self.ESTIMATORS)
        got, notes = self.recorded(run_dates, low, self.ESTIMATORS, cohort_periods=[39 - shift])
        self.compare(base, got, -shift)
        assert len(notes) == len(base_notes)
        assert got.lock("cs", data=low, progress=False).cohort_periods == [39 - shift]

    def test_zero_code_is_ambiguous(self):
        # 0 could be an adoption at period 0, whose treated rows must not be kept.
        panel = make_panel(seed=90, first_period=-3)
        coded = panel.assign(g=np.where(panel["unit"] < 5, 0.0, np.inf))
        kw = dict(cohort_periods=[2], n_treated=5, n_simulations=4)
        with pytest.raises(ValueError, match="could mean never treated.*IC-15"):
            run(coded, self.ESTIMATORS, first_treat="g", **kw)
        run(coded.assign(g=np.inf), self.ESTIMATORS, first_treat="g", **kw)

    @pytest.mark.parametrize("dtype", ["int64", "Int64", object])
    def test_lock_reads_the_zero_code_on_the_whole_frame(self, dtype):
        # Every label of the locked window is positive; the frame's are not.
        panel = dates_panel(first_period=-29)
        kw = dict(cohort_periods=[9])
        lock = run_dates(panel, self.ESTIMATORS, **kw).lock("cs", data=panel, progress=False)
        treated = panel["unit"].isin(DECLARED)
        frame = panel.assign(g=np.where(treated, 9.0, np.inf))
        assert quiet(lock.fit, frame, first_treat="g").status == "match"
        frame.loc[frame["unit"] == frame.loc[~treated, "unit"].iloc[0], "g"] = 0.0
        frame["period"] = frame["period"].astype(dtype)
        with pytest.raises(ValueError, match="could mean never treated.*IC-15"):
            lock.fit(frame, first_treat="g")
        result = quiet(
            lock.reconcile,
            lock.to_estimator(),
            outcome="y",
            unit="unit",
            time="period",
            first_treat="g",
            data=frame,
        )
        row = _check(result, "treated_units")
        assert row["status"] == "deviates" and "IC-15" in str(row["realized"])

    def test_lock_names_a_missing_calendar(self):
        lock = run_dates(dates_panel(), self.ESTIMATORS).lock(
            "cs", data=dates_panel(), progress=False
        )
        frame = dates_panel().assign(g=0.0)
        frame["period"] = pd.array([pd.NA] * len(frame), dtype="Int64")
        with pytest.raises(ValueError, match="period"):
            lock.fit(frame, first_treat="g")

    @pytest.mark.parametrize("declared", [np.inf, 39])
    def test_infinite_period_is_refused(self, declared):
        panel = dates_panel().astype({"period": float})
        panel["period"] = panel["period"].replace(40.0, np.inf)
        with pytest.raises(ValueError, match="missing or infinite value.*IC-19"):
            run_dates(panel, self.ESTIMATORS, cohort_periods=[declared])

    @pytest.mark.parametrize("units", [dict(), dict(treated_units=None, n_treated=10, n_pre=None)])
    def test_span_of_2_53_is_refused(self, units):
        # The shift would wrap the last labels below the adoption period.
        panel = dates_panel().astype({"period": "int64"})
        panel["period"] = panel["period"].replace(1, -(2**63) + 10)
        with pytest.raises(ValueError, match="IC-11"):
            run_dates(panel, self.ESTIMATORS, **units)


# ---------------------------------------------------------------------------
# The 95% range of a no-effect rate, and the limits a diagnosis stores
# ---------------------------------------------------------------------------


def _wilson(rate, n):
    z = 1.96
    centre = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


class TestSizeRange:
    def test_rate_range_is_the_wilson_interval(self):
        for rate, n in ((0.062, 500), (0.0, 90), (1.0, 90), (0.11, 200)):
            assert _rate_range(rate, n) == pytest.approx(_wilson(rate, n))
        assert _rate_range(0.0, 0) is None
        assert _rate_range(float("nan"), 100) is None
        assert _fmt_range(1.0, 90) == "95.9-100.0%"
        assert len(_fmt_range(0.986, 1000)) <= 11

    def test_range_lines_fit_the_width(self):
        label = "A" * 30
        for rate, n, bound in ((1.0, 90, 0.0951), (0.1234, 1000, 0.075), (0.0, 81, 0.0975)):
            line = _range_line(label, rate, n, bound)
            assert len(line) <= 78
            assert line.startswith("  " + "A" * 25 + " ")
        assert _range_line("x", float("nan"), 0, float("nan")).rstrip().endswith("-")
        assert "limit -" in _range_line("x", 0.05, 100, float("nan"))

    def test_random_assignment_summary(self):
        result = run(make_panel(seed=53), [DifferenceInDifferences()])
        label = "DifferenceInDifferences"
        null = result.power_results[label][0]
        scored = int(null.n_simulations)
        bound = _size_bound(0.05, scored)
        assert result._size_bounds == {label: {"no_effect": pytest.approx(bound)}}
        text = result.summary()
        assert "No-effect rate with its 95% range (independent draws):" in text
        assert f"(95% range {_fmt_range(float(null.rejection_rate), scored)})" in text
        assert f"limit {bound:.1%}" in text
        assert "at most 7.5% (1.5 x alpha)" in text
        start = text.index("No-effect rate with its 95% range")
        new_lines = text[start:].splitlines()[: 1 + len(result.power_results)]
        footer = text[text.index("'Size OK': the no-effect") :].splitlines()[:3]
        assert all(len(line) <= 78 for line in new_lines + footer)
        assert "earlier diff-diff version" not in text

    def test_footer_follows_alpha(self):
        result = run(make_panel(seed=53), [DifferenceInDifferences(alpha=0.10)], alpha=0.10)
        assert "at most 15.0% (1.5 x alpha)" in result.summary()

    def test_declared_summary_ranges_only_the_random_units(self):
        result = run_dates(dates_panel(), [DifferenceInDifferences()])
        label = "DifferenceInDifferences"
        cell = result._units_cells[label]
        text = result.summary()
        assert text.count("95% range") == 2  # the heading and one estimator
        assert "Random-units rate with its 95% range (independent draws):" in text
        assert (
            f"(95% range {_fmt_range(float(cell.rejection_rate), N_DRAWS)}), "
            f"limit {_size_bound(0.05, N_DRAWS):.1%}" in text
        )
        assert "both checks behind it (listed above) must" in " ".join(text.split())
        assert result._size_bounds[label] == {
            "dates": pytest.approx(_size_bound(0.05, N_DATES / 6)),
            "units": pytest.approx(_size_bound(0.05, N_DRAWS)),
        }

    @pytest.mark.parametrize("declared", [False, True])
    def test_pickle_from_before_the_limits_were_stored(self, declared):
        import pickle

        if declared:
            result = run_dates(dates_panel(), [DifferenceInDifferences()])
        else:
            result = run(make_panel(seed=54), [DifferenceInDifferences()])
        state = dict(result.__dict__)
        del state["_size_bounds"]
        old = DesignDiagnosisResults.__new__(DesignDiagnosisResults)
        old.__setstate__(state)
        old = pickle.loads(pickle.dumps(old))
        assert old._size_bounds == {}
        assert old.size_controlled == result.size_controlled
        text = old.summary()
        assert "Size verdicts were made by an earlier diff-diff version" in text
        assert "limit -" in text
        # Today's rule would contradict a verdict made under the earlier one.
        assert "'Size OK': the no-effect rate is at most" not in text
        if declared:
            label = "DifferenceInDifferences"
            record = old.to_dict()["size_checks"][label]
            assert record["random_units"]["bound"] is None
            assert record["placebo_dates"]["bound"] is None
            assert record["random_units"]["passed"] == result._size_checks[label]["units"]
            lock = quiet(old.lock, progress=False)
            assert lock.size_checks["random_units"]["bound"] is None

    def test_random_assignment_lock_prints_rate_and_range(self, staggered):
        _, lock = staggered
        row = lock.to_dataframe().to_dict("records")[0]
        text = lock.summary()
        expected = _fmt_range(float(row["rejection_rate"]), int(row["n_simulations"]))
        assert f"(95% range {expected})" in text
        line = [ln for ln in text.splitlines() if ln.startswith("No-effect rate:")][0]
        assert "limit" not in line and len(line) <= 78

    def test_declared_lock_ranges_only_the_random_units(self, declared_cs_lock):
        text = declared_cs_lock.summary()
        assert "No-effect rate:" not in text
        check = declared_cs_lock.size_checks["random_units"]
        expected = _fmt_range(check["rejection_rate"], check["n_scored"])
        assert f"{'Random-units 95% range:':<32} {expected}" in text

    def test_stored_lock_keeps_its_bound(self, declared_cs_lock):
        """A lock made under the earlier rule prints the bound it stored."""
        payload = declared_cs_lock.to_dict()
        payload["size_checks"]["random_units"]["bound"] = 0.0951
        payload["sha256"] = _lock_digest({k: v for k, v in payload.items() if k != "sha256"})
        stored = DesignLock.from_dict(payload)
        text = stored.summary()
        assert "bound 9.5%," in text
        assert stored.size_controlled == declared_cs_lock.size_controlled


class TestFailureCause:
    """Why a check of declared treated units failed, as ``summary()`` words it."""

    def test_placebo_dates_at_the_ceiling(self):
        # alpha 0.15 with 3.83 effective dates: the bound (50.75%) passes 50%.
        text, over_rejects = _dates_check_cause(0.348, 23, 1, 3.83, 0.15)
        assert "too few effective placebo dates" in text and over_rejects is False
        text, over_rejects = _dates_check_cause(0.348, 23, 1, 30.0, 0.15)
        assert "reject too often" in text and over_rejects is True

    def test_random_units_too_few_draws(self):
        text, over_rejects = _units_check_cause(5, 0.2, 30, 0, 0.05)
        assert "too few random-units draws" in text and over_rejects is False
        text, over_rejects = _units_check_cause(5, 0.2, 500, 0, 0.05)
        assert "rejects too often" in text and over_rejects is True

    def test_limit_not_stored(self):
        """An earlier version's diagnosis stored no limit: the rate and the
        tolerated losses cannot tell over-rejection from a limit at its
        ceiling, so no cause is named."""
        for (text, over_rejects), rate in (
            (_dates_check_cause(0.348, 23, 1, 3.83, 0.15, bound=np.nan), "34.8%"),
            (_units_check_cause(5, 0.2, 500, 0, 0.05, bound=np.nan), "20.0%"),
        ):
            assert "did not store the limit" in text and f"its rate was {rate}" in text
            assert "too often" not in text and "too few" not in text
            assert over_rejects is False
        # Lost fits are still named: that cause does not depend on the limit.
        text, _ = _dates_check_cause(0.3, 20, 4, 3.83, 0.15, bound=np.nan)
        assert "were lost" in text


# ---------------------------------------------------------------------------
# Time and cohort labels through the shared input check
# ---------------------------------------------------------------------------


TIMING = ("n_treated", "n_cohorts", "n_post_by_cohort")


class _PrintsAs:
    """A column label that is not a string but prints as one."""

    def __init__(self, text):
        self.text = text

    def __str__(self):
        return self.text

    def __hash__(self):
        return hash(("prints-as", self.text))

    def __eq__(self, other):
        return isinstance(other, _PrintsAs) and other.text == self.text


class TestSharedLabelCheck:
    def reconcile(self, lock, frame):
        return quiet(
            lock.reconcile,
            lock.to_estimator(),
            outcome="y",
            unit="unit",
            time="period",
            first_treat="g",
            data=frame,
        )

    def test_object_cohort_is_read_as_numbers(self, staggered):
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame["g"] = frame["g"].astype(object)
        assert self.reconcile(lock, frame).status == "match"
        assert quiet(lock.fit, frame, first_treat="g").status == "match"
        kwargs = dict(first_treat="g", cohort_periods=[6], n_treated=10, n_simulations=4, seed=1)
        as_object = quiet(run, frame, {"cs": CallawaySantAnna()}, **kwargs)
        as_int = quiet(run, analysis_frame(panel), {"cs": CallawaySantAnna()}, **kwargs)
        assert as_object.data_sha256 == as_int.data_sha256
        assert as_object.time_periods == as_int.time_periods

    @staticmethod
    def broken(frame, kind):
        frame = frame.copy()
        if kind == "fractional cohort":
            frame["g"] = frame["g"].astype(float)
            treated = frame["g"] > 0
            frame.loc[treated, "g"] = frame.loc[treated, "g"] + 0.5
            return frame, "label column 'g' holds"
        frame["period"] = frame["period"].astype(float)
        frame.loc[frame["period"] == frame["period"].max(), "period"] = np.inf
        return frame, "time column 'period' has"

    @pytest.mark.parametrize("kind", ["fractional cohort", "infinite period"])
    def test_random_assignment_lock(self, staggered, kind):
        panel, lock = staggered
        frame, message = self.broken(analysis_frame(panel), kind)
        result = self.reconcile(lock, frame)
        for item in TIMING:
            row = _check(result, item)
            assert row["status"] == "deviates"
            assert f"DesignLock.reconcile: {message}" in str(row["realized"])
        with pytest.raises(ValueError, match=f"DesignLock.fit: {message}"):
            quiet(lock.fit, frame, first_treat="g")

    @pytest.mark.parametrize("kind", ["fractional cohort", "infinite period"])
    def test_declared_lock(self, declared_cs, declared_cs_lock, kind):
        panel, _ = declared_cs
        frame, message = self.broken(window(declared_frame(panel)), kind)
        result = self.reconcile(declared_cs_lock, frame)
        for item in TIMING + ("treated_units", "n_pre"):
            row = _check(result, item)
            assert row["status"] == "deviates"
            assert f"DesignLock.reconcile: {message}" in str(row["realized"])
        with pytest.raises(ValueError, match=f"DesignLock.fit: {message}"):
            quiet(declared_cs_lock.fit, frame, first_treat="g")

    @pytest.mark.parametrize(
        "column, values, error, match",
        [
            ("period", lambda f: f["period"] + 0.5, ValueError, "label column 'period' holds"),
            ("g", lambda f: np.where(f["g"] > 0, 9.5, 0.0), ValueError, "label column 'g'"),
            ("g", lambda f: f["g"] > 0, TypeError, "label column 'g' has dtype bool"),
        ],
    )
    def test_diagnosis_refuses(self, staggered, column, values, error, match):
        panel, _ = staggered
        frame = analysis_frame(panel)
        frame[column] = values(frame)
        cohort = [6.5] if column == "period" else [6]
        with pytest.raises(error, match=f"diagnose_design: {match}"):
            quiet(
                run,
                frame,
                {"cs": CallawaySantAnna()},
                first_treat="g",
                cohort_periods=cohort,
                n_treated=10,
                n_simulations=4,
            )

    def test_run_end_encoded_calendar(self, staggered):
        panel, _ = staggered
        encoded = panel.assign(period=_run_end_encoded(panel["period"]))
        diagnosis = run(
            encoded, {"cs": CallawaySantAnna()}, cohort_periods=[6], n_treated=10, n_simulations=4
        )
        plain = run(
            panel, {"cs": CallawaySantAnna()}, cohort_periods=[6], n_treated=10, n_simulations=4
        )
        assert diagnosis.data_sha256 == plain.data_sha256
        lock = diagnosis.lock(progress=False)
        frame = analysis_frame(panel)
        frame = frame.assign(period=_run_end_encoded(frame["period"]))
        assert self.reconcile(lock, frame).status == "match"
        assert quiet(lock.fit, frame, first_treat="g").status == "match"

    @staticmethod
    def recoded(frame, calendar):
        if calendar == "float16":
            return frame.assign(period=frame["period"].astype(np.float16))
        return frame.assign(period=_run_end_encoded(frame["period"]))

    @pytest.mark.parametrize("calendar", ["float16", "run-end encoded"])
    def test_treatment_post_locks_read_a_numeric_calendar(
        self, two_group, declared_did_lock, calendar
    ):
        """The treatment/post path applies no label clauses, but the lock reads a
        numeric calendar as the diagnosis did: fit and reconcile give what the
        integer calendar gives, in both assignment modes."""
        frame, lock = two_group
        panel, declared_lock = declared_did_lock
        for each_lock, each_frame in ((lock, frame), (declared_lock, declared_frame(panel))):
            columns = dict(treatment="treated", post="post")
            plain = quiet(each_lock.fit, each_frame, **columns)
            coded = quiet(each_lock.fit, self.recoded(each_frame, calendar), **columns)
            assert statuses(coded) == statuses(plain)
            assert coded.results.att == pytest.approx(plain.results.att, rel=1e-12)
            by_hand = {}
            for name, data in (
                ("plain", each_frame),
                ("coded", self.recoded(each_frame, calendar)),
            ):
                by_hand[name] = quiet(
                    each_lock.reconcile,
                    each_lock.to_estimator(),
                    outcome="y",
                    unit="unit",
                    time="period",
                    data=data,
                    **columns,
                )
            assert statuses(by_hand["coded"]) == statuses(by_hand["plain"])

    @pytest.mark.parametrize("calendar", ["float16", "run-end encoded"])
    def test_reconcile_without_a_cohort_column(
        self, staggered, declared_cs, declared_cs_lock, calendar
    ):
        panel, lock = staggered
        frames = (
            (lock, analysis_frame(panel)),
            (declared_cs_lock, window(declared_frame(declared_cs[0]))),
        )
        for each_lock, frame in frames:
            columns = dict(outcome="y", unit="unit", time="period")
            estimator = each_lock.to_estimator()
            plain = quiet(each_lock.reconcile, estimator, data=frame, **columns)
            coded = quiet(
                each_lock.reconcile, estimator, data=self.recoded(frame, calendar), **columns
            )
            assert statuses(coded) == statuses(plain)
            assert statuses(coded)["data_sha256"] == "match"

    def test_refused_cohort_on_an_encoded_calendar(self, staggered, declared_cs, declared_cs_lock):
        """With labels the estimator refuses, the timing items deviate with the
        reason and the other checks still read the encoded calendar."""
        panel, lock = staggered
        frames = (
            (lock, analysis_frame(panel), TIMING),
            (
                declared_cs_lock,
                window(declared_frame(declared_cs[0])),
                TIMING + ("treated_units", "n_pre"),
            ),
        )
        for each_lock, frame, timing in frames:
            frame, message = self.broken(frame, "fractional cohort")
            result = self.reconcile(each_lock, self.recoded(frame, "run-end encoded"))
            for item in timing:
                row = _check(result, item)
                assert row["status"] == "deviates"
                assert f"DesignLock.reconcile: {message}" in str(row["realized"])
            assert _check(result, "data_sha256")["status"] == "match"

    @pytest.mark.parametrize("calendar", ["float16", "run-end encoded"])
    def test_lock_calendar_read_for_the_fingerprint(
        self, staggered, declared_cs, declared_cs_lock, calendar
    ):
        """The fingerprint reads the lock's own calendar column, which need not
        be the analysis calendar: it is read as the diagnosis read it too."""
        panel, lock = staggered
        frames = (
            (lock, analysis_frame(panel)),
            (declared_cs_lock, window(declared_frame(declared_cs[0]))),
        )
        for each_lock, frame in frames:
            frame = self.recoded(frame.assign(analysis_period=frame["period"]), calendar)
            result = quiet(
                each_lock.reconcile,
                each_lock.to_estimator(),
                outcome="y",
                unit="unit",
                time="analysis_period",
                first_treat="g",
                data=frame,
            )
            assert _check(result, "time")["status"] == "deviates"
            assert _check(result, "data_sha256")["status"] == "match"

    def test_encoded_calendar_with_a_missing_period(self, staggered, declared_cs, declared_cs_lock):
        """A calendar the check refuses keeps its values but is decoded, so the
        timing items report the refusal instead of the frame raising."""
        pa = pytest.importorskip("pyarrow")
        import pyarrow.compute as pc

        if not hasattr(pc, "run_end_encode"):
            pytest.skip("pyarrow < 12 has no run-end encoding")
        panel, lock = staggered
        frames = (
            (lock, analysis_frame(panel)),
            (declared_cs_lock, window(declared_frame(declared_cs[0]))),
        )
        for each_lock, frame in frames:
            periods = frame["period"].to_numpy(dtype=float, copy=True)
            periods[3] = np.nan
            array = pc.run_end_encode(pa.array(periods, type=pa.int64(), from_pandas=True))
            frame = frame.assign(
                period=pd.Series(
                    pd.arrays.ArrowExtensionArray(pa.chunked_array([array])), index=frame.index
                )
            )
            result = self.reconcile(each_lock, frame)
            for item in TIMING:
                row = _check(result, item)
                assert row["status"] == "deviates"
                assert "DesignLock.reconcile: time column 'period' has 1 missing" in str(
                    row["realized"]
                )

    def test_calendar_looked_up_by_string(self, staggered):
        """The fingerprint finds the lock's columns by their string name, so the
        calendar is read under the same lookup (a column labelled 1 for "1")."""
        panel, _ = staggered
        frame = panel.rename(columns={"period": 1})
        frame[1] = _run_end_encoded(frame[1])
        read = _numeric_calendar(frame, ("1",), "DesignLock.reconcile")
        assert read[1].dtype == np.int64
        assert (read[1].to_numpy() == panel["period"].to_numpy()).all()

    @pytest.mark.parametrize("calendar", ["float16", "run-end encoded"])
    @pytest.mark.parametrize("numpy_label", [False, True])
    def test_named_calendar_beside_a_label_of_the_same_string(
        self, two_group, declared_did_lock, calendar, numpy_label
    ):
        """With time "period" and another column whose label prints the same,
        the column pandas selects for "period" is the calendar that is read
        (also when that column's label is a NumPy string)."""
        frame, lock = two_group
        panel, declared_lock = declared_did_lock
        for each_lock, each_frame in ((lock, frame), (declared_lock, declared_frame(panel))):
            columns = dict(treatment="treated", post="post")
            plain = quiet(each_lock.fit, each_frame, **columns)
            coded = self.recoded(each_frame, calendar)
            if numpy_label:
                coded.columns = pd.Index(
                    [np.str_(c) if c == "period" else c for c in coded.columns], dtype=object
                )
            coded[_PrintsAs("period")] = 0.0
            assert sum(str(label) == "period" for label in coded.columns) == 2
            result = quiet(each_lock.fit, coded, **columns)
            timing = [item for item in statuses(plain) if item in TIMING]
            assert {k: statuses(result)[k] for k in timing} == {
                k: statuses(plain)[k] for k in timing
            }
            assert result.results.att == pytest.approx(plain.results.att, rel=1e-12)

    @pytest.mark.parametrize("swap", [False, True])
    @pytest.mark.parametrize("calendar", ["int", "run-end encoded"])
    def test_lookups_that_pick_different_columns(
        self, staggered, declared_cs, declared_cs_lock, calendar, swap
    ):
        """pandas takes "period" to a str-enum label whose value is "period",
        the fingerprint to the column whose string name is "period". The fit
        and the check would read different columns, so the frame is refused by
        fit and deviates in reconcile, whether or not the two agree."""
        import enum

        class Column(str, enum.Enum):
            ALIAS = "period"

        panel, lock = staggered
        frames = (
            (lock, analysis_frame(panel), (7, 8)),
            (declared_cs_lock, window(declared_frame(declared_cs[0])), (41, 42)),
        )
        for each_lock, frame, (first, second) in frames:
            coded = frame if calendar == "int" else self.recoded(frame, calendar)
            fitted = frame["period"]
            if swap:
                fitted = fitted.replace({first: second, second: first})
            aliased = pd.DataFrame(
                {
                    **{c: coded[c] for c in coded.columns if c != "period"},
                    _PrintsAs("period"): coded["period"],
                    Column.ALIAS: fitted.to_numpy(),
                }
            )
            assert aliased.columns.get_loc("period") == len(aliased.columns) - 1
            result = self.reconcile(each_lock, aliased)
            for item in ("data_sha256",) + TIMING:
                row = _check(result, item)
                assert row["status"] == "deviates"
                assert "the column name 'period' selects" in str(row["realized"])
            with pytest.raises(ValueError, match="DesignLock.fit: the column name 'period'"):
                quiet(each_lock.fit, aliased, first_treat="g")

    def test_covariate_aliased_by_an_enum_label(self):
        """The guard covers every column the lock fingerprints, covariates
        included, not only the column roles."""
        import enum

        class Column(str, enum.Enum):
            ALIAS = "x"

        panel = make_panel(seed=93)
        panel["x"] = np.random.default_rng(3).normal(size=len(panel))
        lock = quiet(
            run,
            panel,
            {"cs": CallawaySantAnna()},
            n_treated=10,
            n_simulations=4,
            estimator_kwargs={"covariates": ["x"]},
        ).lock(progress=False)
        frame = analysis_frame(panel)
        frame["x"] = np.random.default_rng(4).normal(size=len(frame))
        frame.loc[: len(panel) - 1, "x"] = panel["x"].to_numpy()
        aliased = pd.DataFrame(
            {
                **{c: frame[c] for c in frame.columns if c != "x"},
                _PrintsAs("x"): frame["x"],
                Column.ALIAS: frame["x"].to_numpy()[::-1],
            }
        )
        result = self.reconcile(lock, aliased)
        row = _check(result, "data_sha256")
        assert row["status"] == "deviates"
        assert "the column name 'x' selects" in str(row["realized"])
        with pytest.raises(ValueError, match="DesignLock.fit: the column name 'x'"):
            quiet(lock.fit, aliased, first_treat="g")

    def test_diagnosis_and_lock_refuse_an_aliased_covariate(self):
        """diagnose_design and lock(data=...) refuse a name that the
        fingerprint (by string) and the candidates (through pandas) would
        resolve to different columns."""
        import enum

        class Column(str, enum.Enum):
            ALIAS = "x"

        panel = make_panel(seed=93)
        panel["x"] = np.random.default_rng(3).normal(size=len(panel))
        aliased = pd.DataFrame(
            {
                **{c: panel[c] for c in panel.columns if c != "x"},
                _PrintsAs("x"): panel["x"],
                Column.ALIAS: panel["x"].to_numpy()[::-1],
            }
        )
        with pytest.raises(ValueError, match="diagnose_design: the column name 'x'"):
            quiet(
                run,
                aliased,
                {"cs": CallawaySantAnna()},
                n_treated=10,
                n_simulations=4,
                estimator_kwargs={"covariates": ["x"]},
            )
        diagnosis = quiet(
            run,
            panel,
            {"cs": CallawaySantAnna(), "cs2": CallawaySantAnna(vcov_type="jackknife")},
            n_treated=10,
            n_simulations=4,
            estimator_kwargs={"covariates": ["x"]},
        )
        with pytest.raises(ValueError, match="DesignDiagnosisResults.lock: the column name"):
            quiet(diagnosis.lock, "cs", data=aliased, progress=False)

    def test_enum_label_recorded_by_its_printed_name(self):
        """A str enum label that prints other than its value: pandas reads it as
        "x" and the fingerprint would record "Column.X", so it is refused at
        diagnosis (and wherever a checked name meets it)."""
        import enum

        class Column(str, enum.Enum):
            X = "x"

        panel = make_panel(seed=93)
        values = np.random.default_rng(3).normal(size=len(panel))
        panel = panel.assign(_x=values)
        panel.columns = pd.Index(
            [Column.X if c == "_x" else c for c in panel.columns], dtype=object
        )
        assert any(type(c) is Column for c in panel.columns)
        with pytest.raises(ValueError, match="prints as 'Column.X'"):
            quiet(
                run,
                panel,
                {"cs": CallawaySantAnna()},
                n_treated=10,
                n_simulations=4,
                estimator_kwargs={"covariates": ["x"]},
            )

    def test_reconciled_outcome_aliased_by_an_enum_label(self, staggered):
        """An aliased outcome name passed to reconcile (one the lock did not
        record) also makes the data items deviate, besides the outcome row."""
        import enum

        class Column(str, enum.Enum):
            ALIAS = "z"

        panel, lock = staggered
        frame = analysis_frame(panel)
        aliased = frame.assign(**{"z_plain": frame["y"]})
        aliased = aliased.rename(columns={"z_plain": _PrintsAs("z")})
        aliased[Column.ALIAS] = frame["y"].to_numpy()[::-1]
        result = lock.reconcile(
            lock.to_estimator(),
            outcome="z",
            unit="unit",
            time="period",
            first_treat="g",
            data=aliased,
        )
        assert _check(result, "outcome")["status"] == "deviates"
        row = _check(result, "data_sha256")
        assert row["status"] == "deviates"
        assert "the column name 'z' selects" in str(row["realized"])
        # The enum member itself as the outcome: pandas reads the column "z",
        # the string lookup the column printed "Column.ALIAS".
        plain = frame.assign(z=frame["y"])
        plain[_PrintsAs(str(Column.ALIAS))] = frame["y"].to_numpy()[::-1]
        result = lock.reconcile(
            lock.to_estimator(),
            outcome=Column.ALIAS,
            unit="unit",
            time="period",
            first_treat="g",
            data=plain,
        )
        row = _check(result, "data_sha256")
        assert row["status"] == "deviates"
        assert "selects" in str(row["realized"])

        # Two members of one class that print alike: each is checked as given.
        class Printed(str, enum.Enum):
            OUTCOME = "y"
            COHORT = "g"

            def __str__(self):
                return "y"

        result = lock.reconcile(
            lock.to_estimator(),
            outcome=Printed.OUTCOME,
            unit="unit",
            time="period",
            first_treat=Printed.COHORT,
            data=frame,
        )
        row = _check(result, "data_sha256")
        assert row["status"] == "deviates"
        assert "selects" in str(row["realized"])

    def test_unrelated_missing_column_label(self, staggered):
        """A column labelled ``pd.NA`` (a label no contract clause covers) makes
        pandas' column lookups ambiguous; reconcile reports what it could not
        read instead of raising."""
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame = frame.assign(extra=0.0)
        frame.columns = pd.Index([*frame.columns[:-1], pd.NA], dtype=object)
        assert frame.columns[-1] is pd.NA
        result = self.reconcile(lock, frame)
        row = _check(result, "n_treated")
        assert row["status"] == "deviates" and "could not be read" in str(row["realized"])

    def test_float32_calendar_counts_the_estimators_periods(self, staggered):
        """A float32 calendar is widened to float64 before periods are counted."""
        panel, lock = staggered
        frame = analysis_frame(panel)
        frame["period"] = frame["period"].astype(np.float32)
        assert self.reconcile(lock, frame).status == "match"

    def test_gapped_calendar_warns_as_before(self):
        panel = make_panel(n_units=20, n_periods=8, seed=41)
        panel = panel[panel["period"] != 3]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run(panel, [CallawaySantAnna()], cohort_periods=[6])
        assert not any(
            "IC-14" in str(w.message) and "diagnose_design" in str(w.message) for w in caught
        )

    def test_duplicate_label_column_is_refused(self, staggered):
        panel, _ = staggered
        frame = analysis_frame(panel)
        doubled = pd.concat([frame, frame[["g"]]], axis=1)
        with pytest.raises(ValueError, match="'g' appears 2 times"):
            quiet(
                run,
                doubled,
                {"cs": CallawaySantAnna()},
                first_treat="g",
                cohort_periods=[6],
                n_treated=10,
                n_simulations=4,
            )


# ---------------------------------------------------------------------------
# Recent gap of declared units
# ---------------------------------------------------------------------------


def shifted_panel(shift, units=DECLARED):
    """The panel with the units moved by ``shift`` in its last four periods."""
    panel = dates_panel()
    panel.loc[panel["unit"].isin(units) & (panel["period"] > 36), "y"] += shift
    return panel


def hand_gap(panel, units=DECLARED):
    """The two averages, from the long frame."""
    named, recent = panel["unit"].isin(units), panel["period"] > 36

    def gap(rows):
        return panel.loc[rows & named, "y"].mean() - panel.loc[rows & ~named, "y"].mean()

    return {"recent": gap(recent), "earlier": gap(~recent)}


class TestRecentGap:
    @pytest.mark.parametrize("units", [DECLARED, [6, 9], list(range(18))])
    @pytest.mark.parametrize("shift", [0.0, -1.5])
    def test_matches_the_definition(self, units, shift):
        panel = shifted_panel(shift, units)
        result = quiet(run_dates, panel, [DifferenceInDifferences()], treated_units=units)
        assert result.recent_gap == pytest.approx(hand_gap(panel, units))
        assert result.to_dict()["recent_gap"] == result.recent_gap

    @pytest.mark.parametrize("units", [[6], list(range(19))])
    def test_one_unit_on_a_side(self, units):
        """Few estimators report inference then, but the gap is defined."""
        panel = shifted_panel(-1.5, units)
        values = panel.pivot(index="period", columns="unit", values="y")
        found = _recent_gap(values.to_numpy(), values.columns.get_indexer(units), 4)
        assert found == pytest.approx(hand_gap(panel, units))

    def test_a_dip_moves_the_estimate_by_its_reversal(self):
        """What the summary says: a gap that closes is the estimate's shift."""
        panel, dipped = dates_panel(), shifted_panel(-1.5)
        shift = {}
        for name, data in (("plain", panel), ("dipped", dipped)):
            result = quiet(run_dates, data, [DifferenceInDifferences()])
            shift[name] = result.recent_gap["earlier"] - result.recent_gap["recent"]
        assert shift["dipped"] - shift["plain"] == pytest.approx(1.5)
        # A campaign without effect, in which the outcome is back to normal.
        later = panel[panel["period"].between(1, 4)].assign(period=lambda d: d["period"] + 40)
        fits = [
            quiet(
                DifferenceInDifferences().fit,
                pd.concat([data[data["period"] > 36], later]).assign(
                    d=lambda f: f["unit"].isin(DECLARED).astype(int),
                    post=lambda f: (f["period"] > 40).astype(int),
                ),
                outcome="y",
                treatment="d",
                post="post",
            ).att
            for data in (panel, dipped)
        ]
        assert fits[1] - fits[0] == pytest.approx(1.5)

    def test_no_other_number_depends_on_it(self, monkeypatch):
        def outputs():
            panel, estimators = shifted_panel(-1.5), [DifferenceInDifferences()]
            result = quiet(run_dates, panel, estimators, power=0.8)
            assert np.isfinite(result.mde["DifferenceInDifferences"])
            out = result.to_dict()
            return out.pop("recent_gap"), repr(out)

        gap, others = outputs()
        monkeypatch.setattr("diff_diff.design._recent_gap", lambda *args: None)
        assert gap is not None and outputs() == (None, others)

    def test_no_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run_dates(shifted_panel(-1.5), [DifferenceInDifferences()])
        assert not [w for w in caught if "gap" in str(w.message).lower()]

    @pytest.mark.parametrize("scale", [1e100, 1e-100, 1e307])
    def test_units_of_measurement(self, scale):
        values = np.random.default_rng(1).uniform(-1, 1, size=(40, 6))
        plain, scaled = (_recent_gap(v, [0, 3], 4) for v in (values, values * scale))
        for name in ("recent", "earlier"):
            assert scaled[name] == pytest.approx(plain[name] * scale, rel=1e-9, abs=0)

    def test_constant_panel(self):
        assert _recent_gap(np.zeros((40, 6)), [0], 4) == {"recent": 0.0, "earlier": 0.0}

    def test_summaries_name_the_periods_and_the_shift(self):
        panel = shifted_panel(-1.5)
        later = panel[panel["period"] <= 4].assign(period=lambda d: d["period"] + 40, y=99.0)
        full = pd.concat([panel, later], ignore_index=True)
        full["g"] = np.where(full["unit"].isin(DECLARED), 41, 0)
        # With first_treat= only untreated periods are used.
        result = quiet(run_dates, full, [DifferenceInDifferences()], first_treat="g")
        gap = hand_gap(panel)
        assert result.recent_gap == pytest.approx(gap)
        lock = quiet(result.lock, progress=False)
        for text in (result.summary(), lock.summary()):
            assert re.search(
                rf"periods 37 to 40 +{re.escape(format(gap['recent'], '.4g'))}\n", text
            )
            assert re.search(
                rf"periods 1 to 36 +{re.escape(format(gap['earlier'], '.4g'))}\n", text
            )
            assert (
                f"move by about {gap['earlier'] - gap['recent']:+.4g} without any effect"
                in text.replace("\n  ", " ")
            )
            assert "it is not a test" in text

    def test_random_assignment_has_none(self):
        panel, result = diagnosed()
        assert result.recent_gap is None and result.to_dict()["recent_gap"] is None
        assert "Recent gap" not in result.summary()
        lock = result.lock("did", data=panel, progress=False)
        assert "recent_gap" not in lock.to_dict() and "Recent gap" not in lock.summary()


class TestRecentGapLock:
    def test_the_shift_is_that_of_a_plain_did(self):
        """An estimator with another baseline can move the other way."""
        panel = dates_panel()
        recent = panel["period"] > 36
        gap = panel["unit"].isin(DECLARED) * panel["period"].map({37: -3, 38: -3, 39: -3, 40: 1})
        panel["y"] += gap.where(recent, 0.0)
        flat = dates_panel()
        later = flat[flat["period"] <= 4].assign(period=lambda d: d["period"] + 40)
        moved = {}
        for name, estimator in (("did", DifferenceInDifferences()), ("cs", CallawaySantAnna())):
            att = []
            for data in (flat, panel):
                full = pd.concat([data[data["period"] > 36], later], ignore_index=True)
                full["d"] = full["unit"].isin(DECLARED).astype(int)
                full["post"] = (full["period"] > 40).astype(int)
                full["g"] = full["d"] * 41
                if name == "did":
                    fit = quiet(estimator.fit, full, outcome="y", treatment="d", post="post")
                    att.append(fit.att)
                else:
                    fit = quiet(
                        estimator.fit,
                        full,
                        outcome="y",
                        unit="unit",
                        time="period",
                        first_treat="g",
                    )
                    att.append(fit.att)
            moved[name] = att[1] - att[0]
        assert moved == pytest.approx({"did": 2.0, "cs": -1.0})
        summary = quiet(run_dates, panel, [CallawaySantAnna()]).summary()
        assert "plain 2x2 DiD" in summary and "even the other way" in summary

    def test_a_shift_beyond_the_range_of_floats(self):
        """Each gap fits into a float, their difference does not."""
        values = np.zeros((40, 2))
        values[:-4] = [0.7e308, -0.7e308]
        values[-4:] = [-0.7e308, 0.7e308]
        assert _recent_gap(values, [0], 4) is None

    def test_extreme_outcomes_still_give_a_readable_lock(self):
        panel = dates_panel()
        end = panel["period"] > 36
        named = panel["unit"].isin(DECLARED)
        panel.loc[end & named, "y"], panel.loc[end & ~named, "y"] = 1.4e308, -1.4e308
        result = quiet(run_dates, panel, [DifferenceInDifferences()])
        assert result.recent_gap is None and "not recorded" in result.summary()
        lock = quiet(result.lock, progress=False)
        assert "not recorded" in lock.summary()
        assert DesignLock.from_json(lock.to_json()) == lock

    def test_round_trip_and_match(self):
        panel = shifted_panel(-1.5)
        result = quiet(run_dates, panel, [DifferenceInDifferences()])
        lock = quiet(result.lock, progress=False)
        assert lock.recent_gap == result.recent_gap
        assert DesignLock.from_json(lock.to_json()) == lock
        fitted = quiet(lock.fit, declared_frame(panel), treatment="treated", post="post")
        assert fitted.status == "match"

    def test_older_pickle(self):
        result = quiet(run_dates, dates_panel(), [DifferenceInDifferences()])
        state = dict(result.__dict__)
        del state["recent_gap"]
        old = DesignDiagnosisResults.__new__(DesignDiagnosisResults)
        old.__setstate__(state)
        lock = quiet(old.lock, progress=False)
        assert old.recent_gap is None and "recent_gap" not in lock.to_dict()
        assert "not recorded" in old.summary() and "not recorded" in lock.summary()

    @pytest.mark.parametrize(
        "given, match",
        [
            ({"recent": 1.0}, "exactly recent and earlier"),
            ({"recent": 1.0, "earlier": 0.5, "extra": 1.0}, "exactly recent and earlier"),
            ([1.0, 0.5], "exactly recent and earlier"),
            ({"recent": None, "earlier": 0.5}, "finite decimal"),
            ({"recent": "1", "earlier": 0.5}, "finite decimal"),
            ({"recent": True, "earlier": 0.5}, "finite decimal"),
            ({"recent": 10**400, "earlier": 0.5}, "finite decimal"),
            ({"recent": float("nan"), "earlier": 0.5}, "finite decimal"),
            ({"recent": 1.0, "earlier": float("inf")}, "finite decimal"),
            ({"recent": -1.4e308, "earlier": 1.4e308}, "difference of recent and earlier"),
        ],
    )
    def test_malformed(self, declared_cs_lock, given, match):
        payload = {**declared_cs_lock.to_dict(), "recent_gap": given}
        try:
            payload["sha256"] = _lock_digest({k: v for k, v in payload.items() if k != "sha256"})
        except ValueError:
            pass  # NaN and infinity have no digest; the field check comes first
        with pytest.raises(ValueError, match=match):
            DesignLock.from_dict(payload)

    def test_refused_without_declared_units(self, declared_cs_lock):
        panel, result = diagnosed()
        payload = result.lock("did", data=panel, progress=False).to_dict()
        payload["recent_gap"] = declared_cs_lock.recent_gap
        payload["sha256"] = _lock_digest({k: v for k, v in payload.items() if k != "sha256"})
        with pytest.raises(ValueError, match="applies only to declared"):
            DesignLock.from_dict(payload)
