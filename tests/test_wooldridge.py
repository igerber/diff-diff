"""Tests for WooldridgeDiD estimator and WooldridgeDiDResults."""

import itertools
import json
import pickle
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import root
from scipy.special import expit

import diff_diff.wooldridge as wooldridge_module
from diff_diff import CallawaySantAnna, SurveyDesign, generate_staggered_data
from diff_diff._reporting_helpers import describe_target_parameter
from diff_diff.results_base import EVENT_STUDY_SCHEMA
from diff_diff.wooldridge import (
    WooldridgeDiD,
    _build_interaction_matrix,
    _center_within_cells,
    _ExactCone,
    _ExactRemainder,
    _filter_sample,
    _suggest_nonlinear_method,
)
from diff_diff.wooldridge_results import WooldridgeDiDResults
from tests.conftest import assert_nan_inference


def _make_minimal_results(**kwargs):
    """Helper: build a WooldridgeDiDResults with required fields."""
    defaults = dict(
        group_time_effects={
            (2, 2): {
                "att": 1.0,
                "se": 0.5,
                "t_stat": 2.0,
                "p_value": 0.04,
                "conf_int": (0.02, 1.98),
            },
            (2, 3): {
                "att": 1.5,
                "se": 0.6,
                "t_stat": 2.5,
                "p_value": 0.01,
                "conf_int": (0.32, 2.68),
            },
            (3, 3): {
                "att": 0.8,
                "se": 0.4,
                "t_stat": 2.0,
                "p_value": 0.04,
                "conf_int": (0.02, 1.58),
            },
        },
        att=1.1,
        se=0.35,
        t_stat=3.14,
        p_value=0.002,
        conf_int=(0.41, 1.79),
        group_effects=None,
        calendar_effects=None,
        event_study_effects=None,
        method="ols",
        control_group="not_yet_treated",
        groups=[2, 3],
        time_periods=[1, 2, 3],
        n_obs=300,
        n_treated_units=100,
        n_control_units=200,
        alpha=0.05,
        _gt_weights={(2, 2): 50, (2, 3): 50, (3, 3): 30},
        _gt_vcov=None,
    )
    defaults.update(kwargs)
    return WooldridgeDiDResults(**defaults)


class TestWooldridgeDiDResults:
    def test_repr(self):
        r = _make_minimal_results()
        s = repr(r)
        assert "WooldridgeDiDResults" in s
        assert "ATT" in s

    def test_summary_default(self):
        r = _make_minimal_results()
        s = r.summary()
        assert "1.1" in s or "ATT" in s

    def test_to_dataframe_event(self):
        r = _make_minimal_results()
        r.aggregate("event_study")
        df = r.to_dataframe("event_study")
        assert isinstance(df, pd.DataFrame)
        assert "att" in df.columns
        # 4.0 (M-093 8b): the unified EVENT_STUDY_SCHEMA prefix plus the two
        # Wooldridge fit-configuration columns.
        assert list(df.columns) == list(EVENT_STUDY_SCHEMA) + [
            "cohort_trends",
            "aggregation_weights",
        ]

    def test_to_dataframe_event_before_aggregate_raises(self):
        # Through 3.x this returned an EMPTY frame (a silent failure); the
        # weighting scheme changes the numbers, so 4.0 raises instead.
        r = _make_minimal_results()
        with pytest.raises(ValueError, match=r"aggregate\('event_study'\) first"):
            r.to_dataframe("event_study")

    def test_aggregate_simple_returns_self(self):
        r = _make_minimal_results()
        result = r.aggregate("simple")
        assert result is r  # chaining

    def test_aggregate_group(self):
        r = _make_minimal_results()
        r.aggregate("group")
        assert r.group_effects is not None
        assert 2 in r.group_effects
        assert 3 in r.group_effects

    def test_aggregate_calendar(self):
        r = _make_minimal_results()
        r.aggregate("calendar")
        assert r.calendar_effects is not None
        assert 2 in r.calendar_effects or 3 in r.calendar_effects

    def test_aggregate_event(self):
        r = _make_minimal_results()
        r.aggregate("event_study")
        assert r.event_study_effects is not None
        # relative period 0 (treatment period itself) should be present
        assert 0 in r.event_study_effects or 1 in r.event_study_effects

    def test_aggregate_invalid_raises(self):
        r = _make_minimal_results()
        with pytest.raises(ValueError, match="type"):
            r.aggregate("bad_type")


class TestWooldridgeDiDAPI:
    def test_default_construction(self):
        est = WooldridgeDiD()
        assert est.method == "ols"
        assert est.control_group == "not_yet_treated"
        assert est.anticipation == 0
        assert est.demean_covariates is True
        assert est.alpha == 0.05
        assert est.cluster is None
        assert est.n_bootstrap == 0
        assert est.bootstrap_weights == "rademacher"
        assert est.seed is None
        assert est.rank_deficient_action == "warn"
        assert not est.is_fitted_

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="method"):
            WooldridgeDiD(method="probit")

    def test_invalid_control_group_raises(self):
        with pytest.raises(ValueError, match="control_group"):
            WooldridgeDiD(control_group="clean_control")

    def test_invalid_anticipation_raises(self):
        with pytest.raises(ValueError, match="anticipation"):
            WooldridgeDiD(anticipation=-1)

    def test_get_params_roundtrip(self):
        est = WooldridgeDiD(method="logit", alpha=0.1, anticipation=1)
        params = est.get_params()
        assert params["method"] == "logit"
        assert params["alpha"] == 0.1
        assert params["anticipation"] == 1

    def test_set_params_roundtrip(self):
        est = WooldridgeDiD()
        est.set_params(alpha=0.01, n_bootstrap=100)
        assert est.alpha == 0.01
        assert est.n_bootstrap == 100

    def test_set_params_returns_self(self):
        est = WooldridgeDiD()
        result = est.set_params(alpha=0.1)
        assert result is est

    def test_set_params_unknown_raises(self):
        est = WooldridgeDiD()
        with pytest.raises(ValueError, match="Unknown"):
            est.set_params(nonexistent_param=42)

    def test_results_before_fit_raises(self):
        est = WooldridgeDiD()
        with pytest.raises(RuntimeError, match="fit"):
            _ = est.results_


def _make_panel(n_units=10, n_periods=5, treat_share=0.5, seed=0):
    """Create a simple balanced panel for testing."""
    rng = np.random.default_rng(seed)
    units = np.arange(n_units)
    n_treated = int(n_units * treat_share)
    # Two cohorts: half treated in period 3, rest never treated
    cohort = np.array([3] * n_treated + [0] * (n_units - n_treated))
    rows = []
    for u in units:
        for t in range(1, n_periods + 1):
            rows.append(
                {
                    "unit": u,
                    "time": t,
                    "cohort": cohort[u],
                    "y": rng.standard_normal(),
                    "x1": rng.standard_normal(),
                }
            )
    return pd.DataFrame(rows)


class TestDataPrep:
    def test_filter_sample_not_yet_treated(self):
        df = _make_panel()
        filtered = _filter_sample(
            df,
            unit="unit",
            time="time",
            cohort="cohort",
            control_group="not_yet_treated",
            anticipation=0,
        )
        # All treated units should be present (all periods)
        treated_units = df[df["cohort"] == 3]["unit"].unique()
        assert set(treated_units).issubset(filtered["unit"].unique())

    def test_filter_sample_never_treated(self):
        df = _make_panel()
        filtered = _filter_sample(
            df,
            unit="unit",
            time="time",
            cohort="cohort",
            control_group="never_treated",
            anticipation=0,
        )
        # Only never-treated (cohort==0) and treated units should remain
        assert (filtered["cohort"].isin([0, 3])).all()

    def test_build_interaction_matrix_columns(self):
        df = _make_panel()
        filtered = _filter_sample(df, "unit", "time", "cohort", "not_yet_treated", anticipation=0)
        X_int, col_names, gt_keys, _ = _build_interaction_matrix(
            filtered, cohort="cohort", time="time", anticipation=0
        )
        # Each column should be a valid (g, t) pair with t >= g
        for g, t in gt_keys:
            assert t >= g

    def test_build_interaction_matrix_binary(self):
        df = _make_panel()
        filtered = _filter_sample(df, "unit", "time", "cohort", "not_yet_treated", anticipation=0)
        X_int, col_names, gt_keys, _ = _build_interaction_matrix(
            filtered, cohort="cohort", time="time", anticipation=0
        )
        # All values should be 0 or 1
        assert set(np.unique(X_int)).issubset({0, 1})

    def test_center_within_cells(self):
        X = np.array([[1.0], [3.0], [10.0], [20.0], [5.0]])
        g = np.array([0.0, -0.0, 3.0, 3.0, 3.0])  # 0.0 and -0.0 are one cohort
        t = np.array([1, 1, 1, 1, 2])
        plain = _center_within_cells(X, g, t)
        np.testing.assert_allclose(plain[:, 0], [-1, 1, -5, 5, 0])
        # Weighted means; the zero-weight row does not count, nor does its value
        w = np.array([1.0, 3.0, 0.0, 2.0, 0.0])
        X[2] = np.inf
        weighted = _center_within_cells(X, g, t, w)
        np.testing.assert_allclose(weighted[[0, 1, 3], 0], [-1.5, 0.5, 0.0])
        assert weighted[4, 0] == 5.0  # a cell without weight is left as it is

    @pytest.mark.parametrize("dtype", ["float64", "Float64", "object"])
    def test_centring_groups_signed_zero_by_value(self, dtype):
        # The sign of zero in either key must not split a cohort-period cell.
        cohort = pd.Series([0.0, -0.0, 3.0, 3.0, 3.0, 3.0], dtype=dtype)
        time = pd.Series([1.0, 1.0, -0.0, 0.0, 1.0, 1.0], dtype=dtype)
        X = np.array([[2.0], [6.0], [10.0], [16.0], [20.0], [30.0]])
        for weights in (None, np.ones(6)):
            result = _center_within_cells(X, cohort.to_numpy(), time.to_numpy(), weights)
            np.testing.assert_array_equal(result[:, 0], [-2, 2, -3, 3, -5, 5])

    def test_centring_a_label_column(self):
        # A label column is constant within its cells, so it centers to zero.
        df = _make_panel()
        X = df[["cohort", "time", "x1"]].to_numpy(dtype=float)
        result = _center_within_cells(X, df["cohort"].to_numpy(), df["time"].to_numpy())
        means = df["x1"].groupby([df["cohort"], df["time"]]).transform("mean")
        np.testing.assert_array_equal(result[:, :2], 0.0)
        np.testing.assert_allclose(result[:, 2], df["x1"] - means, atol=1e-12)

    @pytest.mark.parametrize("kind", ["exovar", "xtvar", "xgvar"])
    def test_object_column_beside_a_float_column(self, kind):
        df = _make_panel()
        df["x2"] = df["x1"] ** 2
        mixed = df.assign(x2=df["x2"].astype(object))
        want, got = (
            WooldridgeDiD().fit(d, "y", "unit", "time", "cohort", **{kind: ["x1", "x2"]})
            for d in (df, mixed)
        )
        assert np.isfinite(want.att) and np.isfinite(want.se)
        assert (got.att, got.se) == (want.att, want.se)

    @pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
    def test_fit_ignores_the_sign_of_zero_labels(self, method):
        df = _make_panel().astype({"cohort": float, "time": float})
        df["time"] -= df["time"].min()
        df.loc[df["cohort"] > 0, "cohort"] -= 1.0
        if method == "logit":
            df["y"] = (df["y"] > df["y"].median()).astype(float)
        elif method == "poisson":
            df["y"] = np.exp(df["y"] / 10)
        signed = df.copy()
        even = signed["unit"] % 2 == 0
        for col in ("cohort", "time"):
            signed.loc[even & (signed[col] == 0), col] = -0.0

        def fit(data):
            return WooldridgeDiD(method=method).fit(
                data, "y", "unit", "time", "cohort", xtvar=["x1"]
            )

        plain, mixed = fit(df), fit(signed)
        assert np.isfinite(plain.att) and np.isfinite(plain.se)
        assert mixed.att == pytest.approx(plain.att, rel=1e-10)
        assert mixed.se == pytest.approx(plain.se, rel=1e-10)


class TestWooldridgeDiDFitOLS:
    @pytest.fixture
    def mpdta(self):
        from diff_diff.datasets import load_mpdta

        return load_mpdta()

    def test_fit_returns_results(self, mpdta):
        est = WooldridgeDiD()
        results = est.fit(
            mpdta, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        assert isinstance(results, WooldridgeDiDResults)

    def test_fit_sets_is_fitted(self, mpdta):
        est = WooldridgeDiD()
        est.fit(mpdta, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat")
        assert est.is_fitted_

    def test_overall_att_finite(self, mpdta):
        est = WooldridgeDiD()
        r = est.fit(
            mpdta, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)
        assert r.se > 0

    def test_group_time_effects_populated(self, mpdta):
        est = WooldridgeDiD()
        r = est.fit(
            mpdta, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        assert len(r.group_time_effects) > 0
        for (g, t), eff in r.group_time_effects.items():
            assert t >= g
            assert "att" in eff and "se" in eff

    def test_all_inference_fields_finite(self, mpdta):
        """No inference field should be NaN in normal data."""
        est = WooldridgeDiD()
        r = est.fit(
            mpdta, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        assert np.isfinite(r.t_stat)
        assert np.isfinite(r.p_value)
        assert all(np.isfinite(c) for c in r.conf_int)

    def test_never_treated_control_group(self, mpdta):
        est = WooldridgeDiD(control_group="never_treated")
        r = est.fit(
            mpdta, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        assert len(r.group_time_effects) > 0

    def test_metadata_correct(self, mpdta):
        est = WooldridgeDiD()
        r = est.fit(
            mpdta, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        assert r.method == "ols"
        assert r.n_obs > 0
        assert r.n_treated_units > 0
        assert r.n_control_units > 0


class TestAggregations:
    @pytest.fixture
    def fitted(self):
        from diff_diff.datasets import load_mpdta

        df = load_mpdta()
        est = WooldridgeDiD()
        return est.fit(
            df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )

    def test_simple_matches_manual_weighted_average(self, fitted):
        """simple ATT must equal manually computed weighted average of ATT(g,t)."""
        gt = fitted.group_time_effects
        w = fitted._gt_weights
        post_keys = [(g, t) for (g, t) in w if t >= g]
        w_total = sum(w[k] for k in post_keys)
        manual_att = sum(w[k] * gt[k]["att"] for k in post_keys) / w_total
        assert abs(fitted.att - manual_att) < 1e-10

    def test_aggregate_group_keys_match_cohorts(self, fitted):
        fitted.aggregate("group")
        assert set(fitted.group_effects.keys()) == set(fitted.groups)

    def test_aggregate_event_relative_periods(self, fitted):
        fitted.aggregate("event_study")
        for k in fitted.event_study_effects:
            assert isinstance(k, (int, np.integer))

    def test_aggregate_calendar_finite(self, fitted):
        fitted.aggregate("calendar")
        for t, eff in fitted.calendar_effects.items():
            assert np.isfinite(eff["att"])

    def test_summary_runs(self, fitted):
        s = fitted.summary()
        assert "ETWFE" in s or "Wooldridge" in s

    def test_to_dataframe_event(self, fitted):
        fitted.aggregate("event_study")
        df = fitted.to_dataframe("event_study")
        assert "event_time" in df.columns
        assert "att" in df.columns

    def test_to_dataframe_gt(self, fitted):
        df = fitted.to_dataframe("gt")
        assert "cohort" in df.columns
        assert "time" in df.columns
        assert len(df) == len(fitted.group_time_effects)


class TestWooldridgeDiDLogit:
    @pytest.fixture
    def binary_panel(self):
        """Simulated binary outcome panel with known positive ATT."""
        rng = np.random.default_rng(42)
        n_units, n_periods = 60, 5
        rows = []
        for u in range(n_units):
            cohort = 3 if u < 30 else 0
            for t in range(1, n_periods + 1):
                treated = int(cohort > 0 and t >= cohort)
                eta = -0.5 + 1.0 * treated + 0.1 * rng.standard_normal()
                y = int(rng.random() < 1 / (1 + np.exp(-eta)))
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y})
        return pd.DataFrame(rows)

    def test_logit_fit_runs(self, binary_panel):
        est = WooldridgeDiD(method="logit")
        r = est.fit(binary_panel, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert isinstance(r, WooldridgeDiDResults)

    def test_logit_att_sign(self, binary_panel):
        """ATT should be positive (treatment increases binary outcome)."""
        est = WooldridgeDiD(method="logit")
        r = est.fit(binary_panel, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert r.att > 0

    def test_logit_se_positive(self, binary_panel):
        est = WooldridgeDiD(method="logit")
        r = est.fit(binary_panel, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert r.se > 0

    def test_logit_method_stored(self, binary_panel):
        est = WooldridgeDiD(method="logit")
        r = est.fit(binary_panel, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert r.method == "logit"

    @pytest.mark.parametrize("weighted", [False, True])
    def test_few_events_only_warn(self, weighted):
        """Few events per variable are not a rank deficiency (issue #1308)."""
        rng = np.random.default_rng(0)
        cohort = rng.choice([0, 3, 4], 100)
        df = pd.DataFrame(
            [
                (u, t, cohort[u], int(rng.random() < 0.1 + 0.05 * (0 < cohort[u] <= t)))
                for u in range(100)
                for t in range(1, 6)
            ],
            columns=["unit", "time", "cohort", "y"],
        )
        design = SurveyDesign(weights="w") if weighted else None
        df["w"] = 1.0 + df["unit"] % 2

        def fit(action):
            est = WooldridgeDiD(method="logit", rank_deficient_action=action)
            with pytest.warns(UserWarning, match="Low Events Per Variable") as caught:
                r = est.fit(df, "y", "unit", "time", "cohort", survey_design=design)
            (message,) = [str(w.message) for w in caught if "Low Events" in str(w.message)]
            assert "in outcome model" in message
            assert "propensity" not in message and "estimation_method" not in message
            return r.att, r.se

        expected = fit("warn")
        assert np.all(np.isfinite(expected))
        assert fit("error") == expected
        assert fit("silent") == expected

    @pytest.mark.parametrize("weighted", [False, True])
    def test_a_fractional_outcome_has_no_events_to_count(self, weighted):
        """Shares that sum to less than 10 per regressor, on either side."""
        df = pd.DataFrame({"unit": np.repeat(np.arange(80), 2), "time": np.tile([1, 2], 80)})
        df["cohort"] = np.where(df.unit < 40, 2, 0)
        df["y"] = (1 + (df.unit + df.time * (df.unit % 3)) % 4) / 32
        df.loc[(df.cohort == 2) & (df.time == 2), "y"] += 1 / 16
        df["w"] = 1.0
        if weighted:  # the 0/1 rows are outside the sample, so they do not matter
            df.loc[df.unit % 10 == 0, ["y", "w"]] = 0.0
        design = SurveyDesign(weights="w") if weighted else None
        for data in (df, df.assign(y=1 - df["y"])):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = WooldridgeDiD(method="logit", rank_deficient_action="error").fit(
                    data, "y", "unit", "time", "cohort", survey_design=design
                )
            assert np.isfinite(r.att) and r.se > 0
            assert not any("Events Per Variable" in str(w.message) for w in caught)


class TestWooldridgeDiDPoisson:
    @pytest.fixture
    def count_panel(self):
        rng = np.random.default_rng(7)
        n_units, n_periods = 60, 5
        rows = []
        for u in range(n_units):
            cohort = 3 if u < 30 else 0
            for t in range(1, n_periods + 1):
                treated = int(cohort > 0 and t >= cohort)
                mu = np.exp(0.5 + 0.8 * treated + 0.1 * rng.standard_normal())
                y = rng.poisson(mu)
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": float(y)})
        return pd.DataFrame(rows)

    def test_poisson_fit_runs(self, count_panel):
        est = WooldridgeDiD(method="poisson")
        r = est.fit(count_panel, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert isinstance(r, WooldridgeDiDResults)

    def test_poisson_att_sign(self, count_panel):
        est = WooldridgeDiD(method="poisson")
        r = est.fit(count_panel, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert r.att > 0

    def test_poisson_se_positive(self, count_panel):
        est = WooldridgeDiD(method="poisson")
        r = est.fit(count_panel, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert r.se > 0


class TestBootstrap:
    @pytest.mark.slow
    def test_multiplier_bootstrap_ols(self, ci_params):
        """Bootstrap SE should be close to analytic SE."""
        from diff_diff.datasets import load_mpdta

        df = load_mpdta()
        n_boot = ci_params.bootstrap(50, min_n=19)
        est = WooldridgeDiD(n_bootstrap=n_boot, seed=42)
        r = est.fit(df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat")
        assert abs(r.se - r.att) / max(abs(r.att), 1e-8) < 10

    def test_bootstrap_zero_disables(self):
        from diff_diff.datasets import load_mpdta

        df = load_mpdta()
        est = WooldridgeDiD(n_bootstrap=0)
        r = est.fit(df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat")
        assert np.isfinite(r.se)


class TestMethodologyCorrectness:
    def test_ols_att_sign_direction(self):
        """ATT sign should be consistent across cohorts on mpdta."""
        from diff_diff.datasets import load_mpdta

        df = load_mpdta()
        # No `rank_deficient_action="silent"` here any more. That workaround was
        # added because never_treated emitted the reference cell and left QR to
        # drop something arbitrary (#724); the reference is now omitted by
        # construction, so a clean fit must produce NO rank warning.
        est = WooldridgeDiD(control_group="never_treated")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = est.fit(
                df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
            )
        assert np.isfinite(r.att)
        rank = [w for w in caught if "Rank-deficient" in str(w.message)]
        assert rank == [], f"unexpected rank deficiency: {[str(w.message)[:100] for w in rank]}"

    def test_never_treated_produces_event_effects_with_placebo_leads(self):
        """With never_treated, event aggregation should include negative event
        times (placebo leads) because pre-treatment interactions are included."""
        from diff_diff.datasets import load_mpdta

        df = load_mpdta()
        est = WooldridgeDiD(control_group="never_treated")
        r = est.fit(df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat")
        r.aggregate("event_study")
        assert r.event_study_effects is not None
        assert len(r.event_study_effects) > 0
        # never_treated includes pre-treatment interaction indicators,
        # so negative event times (placebo leads) should be present
        neg_keys = [k for k in r.event_study_effects.keys() if k < 0]
        assert len(neg_keys) > 0, (
            "Expected negative event times (placebo leads) for never_treated, "
            f"got keys: {sorted(r.event_study_effects.keys())}"
        )

    def test_single_cohort_degenerates_to_simple_did(self):
        """With one cohort, ETWFE should collapse to a standard DiD."""
        rng = np.random.default_rng(0)
        n = 100
        rows = []
        for u in range(n):
            cohort = 2 if u < 50 else 0
            for t in [1, 2]:
                treated = int(cohort > 0 and t >= cohort)
                y = 1.0 * treated + rng.standard_normal()
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y})
        df = pd.DataFrame(rows)
        r = WooldridgeDiD().fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert len(r.group_time_effects) == 1
        assert abs(r.att - 1.0) < 0.5

    def test_aggregation_weights_sum_to_one(self):
        """Simple aggregation weights should sum to 1."""
        from diff_diff.datasets import load_mpdta

        df = load_mpdta()
        r = WooldridgeDiD().fit(
            df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        w = r._gt_weights
        post_keys = [(g, t) for (g, t) in w if t >= g]
        w_total = sum(w[k] for k in post_keys)
        norm_weights = [w[k] / w_total for k in post_keys]
        assert abs(sum(norm_weights) - 1.0) < 1e-10

    def test_logit_delta_method_se_finite(self):
        """Logit delta-method SEs should be finite and non-negative."""
        from diff_diff.datasets import load_mpdta

        df = load_mpdta().copy()
        df["lemp_bin"] = (df["lemp"] > df["lemp"].median()).astype(int)

        est = WooldridgeDiD(method="logit")
        results = est.fit(
            df, outcome="lemp_bin", unit="countyreal", time="year", first_treat="first_treat"
        )

        assert len(results.group_time_effects) > 0
        for key, cell in results.group_time_effects.items():
            assert cell["se"] >= 0, f"Negative SE at {key}"
            assert np.isfinite(cell["se"]), f"Non-finite SE at {key}"

    def test_poisson_delta_method_se_finite(self):
        """Poisson delta-method SEs should be finite and non-negative."""
        from diff_diff.datasets import load_mpdta

        df = load_mpdta().copy()
        df["emp_count"] = np.exp(df["lemp"]).round().astype(int)

        est = WooldridgeDiD(method="poisson")
        results = est.fit(
            df, outcome="emp_count", unit="countyreal", time="year", first_treat="first_treat"
        )

        assert len(results.group_time_effects) > 0
        for key, cell in results.group_time_effects.items():
            assert cell["se"] >= 0, f"Negative SE at {key}"
            assert np.isfinite(cell["se"]), f"Non-finite SE at {key}"


class TestExports:
    def test_top_level_import(self):
        from diff_diff import ETWFE, WooldridgeDiD

        assert ETWFE is WooldridgeDiD

    def test_alias_etwfe(self):
        import diff_diff

        assert hasattr(diff_diff, "ETWFE")
        assert diff_diff.ETWFE is diff_diff.WooldridgeDiD


class TestAnticipation:
    def test_anticipation_includes_pre_treatment_cells(self):
        """With anticipation=1, cells include t >= g-1 (one period before treatment)."""
        rng = np.random.default_rng(42)
        rows = []
        for u in range(40):
            cohort = 3 if u < 20 else 0
            for t in range(1, 6):
                y = rng.standard_normal() + (1.0 if cohort > 0 and t >= cohort else 0)
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y})
        df = pd.DataFrame(rows)
        est = WooldridgeDiD(anticipation=1)
        r = est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        # With anticipation=1, should have cells for t >= g-1 = 2
        keys = list(r.group_time_effects.keys())
        min_t = min(t for (g, t) in keys)
        assert min_t == 2, f"Expected min t=2 with anticipation=1, got {min_t}"

    def test_anticipation_aware_identification_rejects_pseudo_controls(self):
        """When anticipation consumes all not-yet-treated controls, fit() must
        raise ValueError rather than proceeding with an unidentified design."""
        rows = []
        # Single cohort g=2, times 1-3, no never-treated. With anticipation=1:
        # cohort - anticipation = 1, so all obs have time >= cohort - anticipation.
        # No untreated comparison observations remain.
        for u in range(20):
            for t in range(1, 4):
                rows.append({"unit": u, "time": t, "cohort": 2, "y": float(u + t)})
        df = pd.DataFrame(rows)
        with pytest.raises(ValueError, match="no untreated comparison"):
            WooldridgeDiD(anticipation=1, control_group="not_yet_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )

    def test_anticipation_aggregate_semantics(self):
        """With anticipation > 0, simple/group/calendar aggregation uses t >= g
        (not t >= g - anticipation). Anticipation cells are estimated but excluded
        from the overall ATT."""
        rng = np.random.default_rng(42)
        rows = []
        for u in range(60):
            cohort = 4 if u < 30 else 0
            for t in range(1, 8):
                y = rng.standard_normal() + (1.5 if cohort > 0 and t >= cohort else 0)
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y})
        df = pd.DataFrame(rows)
        est = WooldridgeDiD(anticipation=1)
        r = est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        r.aggregate("event_study").aggregate("group").aggregate("simple")
        assert np.isfinite(r.att)
        assert r.event_study_effects is not None
        assert r.group_effects is not None
        # Anticipation cells (t < g but t >= g - anticipation) should be in
        # group_time_effects but NOT included in overall_att aggregation.
        # The overall ATT should only average post-treatment cells (t >= g).
        gt = r.group_time_effects
        post_keys = [(g, t) for (g, t) in gt if t >= g]
        antic_keys = [(g, t) for (g, t) in gt if g - 1 <= t < g]
        assert len(antic_keys) > 0, "Expected anticipation cells in group_time_effects"
        assert len(post_keys) > 0, "Expected post-treatment cells"
        # Manually compute post-treatment-only weighted ATT
        w = r._gt_weights
        w_total = sum(w.get(k, 0) for k in post_keys)
        manual_att = sum(w.get(k, 0) * gt[k]["att"] for k in post_keys) / w_total
        assert abs(r.att - manual_att) < 1e-10


class TestXgvarCovariates:
    def test_xgvar_fit_runs(self):
        """xgvar covariates should not crash and should produce finite results."""
        rng = np.random.default_rng(0)
        rows = []
        for u in range(60):
            cohort = 3 if u < 30 else 0
            x1 = rng.standard_normal()
            for t in range(1, 6):
                y = rng.standard_normal() + 0.5 * x1
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y, "x1": x1})
        df = pd.DataFrame(rows)
        est = WooldridgeDiD()
        r = est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort", xgvar=["x1"])
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)
        assert r.se > 0


class TestAllEventuallyTreated:
    def test_no_never_treated_not_yet_treated_control(self):
        """All units eventually treated: the fit SUCCEEDS via W2025 Section 5.4.

        This panel used to be refused. Before the #729 completeness gate it was
        worse than refused -- it returned finite and WRONG numbers, because once
        QR dropped one of the jointly-collinear cells at a fully-treated period
        the survivors identified contrasts BETWEEN treated cohorts while keeping
        their ATT(g, t) labels. Measured then (true ATT = 1.5 everywhere)::

            ATT(3, 8) = -0.0096      ATT(3, 9) = -0.1038
            ATT(5, 8) = -0.0214      ATT(5, 9) = -0.2393
            overall_att = 1.0023     (true 1.5)

        Comparison-support filtering now removes those periods BEFORE the solve,
        which is exactly the paper's rule: with no never-treated group the last
        cohort serves as the reference and "all dT_i-containing regressors get
        dropped" (W2025 Eq. 5.13-5.15). Cohort 8 therefore receives no cells,
        and the retained cells are the absolute tau_gt on t <= G_max - 1.
        """
        rng = np.random.default_rng(7)
        rows = []
        for u in range(200):
            # Three cohorts: t=3, t=5, t=8 — wide gaps give plenty of
            # not-yet-treated controls for the earlier cohorts.
            if u < 70:
                cohort = 3
            elif u < 140:
                cohort = 5
            else:
                cohort = 8
            for t in range(1, 10):
                treated = int(t >= cohort)
                y = rng.standard_normal() + 1.5 * treated
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y})
        df = pd.DataFrame(rows)
        est = WooldridgeDiD(control_group="not_yet_treated")
        with pytest.warns(UserWarning, match="no eligible comparison group"):
            res = est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")

        # Eq. 5.15 on a balanced panel: cells {(g, t) : g <= G_max - 1,
        # g <= t <= G_max - 1}. G_max = 8, so periods 8 and 9 are dropped and
        # cohort 8 emits nothing.
        assert sorted((int(g), int(t)) for g, t in res.group_time_effects) == [
            (3, 3),
            (3, 4),
            (3, 5),
            (3, 6),
            (3, 7),
            (5, 5),
            (5, 6),
            (5, 7),
        ]
        # The dropped cohort is not advertised as an estimated one.
        assert set(int(g) for g in res.groups) == {3, 5}
        assert 8 not in res.groups
        # Absolute ATTs, not relative: true effect is 1.5 for every post cell.
        # Scaled by each cell's own SE rather than a fixed band -- per-cell SEs
        # here are ~0.17-0.21, so a fixed tolerance is either flaky or vacuous.
        # The pre-fix values this guards against sat ~9 SE away (-0.0096 etc.).
        assert res.att == pytest.approx(1.5502, abs=1e-3)
        for key, eff in res.group_time_effects.items():
            assert (
                abs(eff["att"] - 1.5) < 3 * eff["se"]
            ), f"ATT{key} = {eff['att']:.4f} is more than 3 SE from the true 1.5"

    def test_all_treated_names_the_zero_cell_cohort(self):
        """The user is told which cohort lost its cells, not just that rows went.

        Dropping data silently is the failure mode this whole path exists to
        avoid: `jwdid` drops the same rows and only reports a smaller N.
        """
        rng = np.random.default_rng(7)
        rows = []
        for u in range(120):
            cohort = 3 if u < 60 else 6
            for t in range(1, 7):
                rows.append(
                    {
                        "unit": u,
                        "time": t,
                        "cohort": cohort,
                        "y": rng.standard_normal() + 1.5 * int(t >= cohort),
                    }
                )
        df = pd.DataFrame(rows)
        with pytest.warns(UserWarning, match=r"Cohort\(s\) 6 have NO estimated cells"):
            WooldridgeDiD(control_group="not_yet_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )


class TestEmptyCells:
    def test_sparse_panel_no_crash(self):
        """Panel where some cohort-time cells have few/no obs should not crash."""
        rng = np.random.default_rng(3)
        rows = []
        for u in range(80):
            cohort = 3 if u < 20 else (5 if u < 40 else 0)
            for t in range(1, 7):
                y = rng.standard_normal() + (1.0 if cohort > 0 and t >= cohort else 0)
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y})
        df = pd.DataFrame(rows)
        est = WooldridgeDiD()
        r = est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert np.isfinite(r.att)
        r.aggregate("event_study")
        assert r.event_study_effects is not None


class TestMpdtaLogitPoisson:
    @pytest.fixture
    def mpdta(self):
        from diff_diff.datasets import load_mpdta

        return load_mpdta()

    def test_logit_on_mpdta(self, mpdta):
        """Logit fit on binary outcome derived from mpdta should produce finite results."""
        df = mpdta.copy()
        df["lemp_bin"] = (df["lemp"] > df["lemp"].median()).astype(int)
        est = WooldridgeDiD(method="logit")
        r = est.fit(
            df, outcome="lemp_bin", unit="countyreal", time="year", first_treat="first_treat"
        )
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)
        assert r.se > 0
        r.aggregate("event_study")
        assert r.event_study_effects is not None

    def test_poisson_on_mpdta(self, mpdta):
        """Poisson fit on exp(lemp) should produce finite results."""
        df = mpdta.copy()
        df["emp"] = np.exp(df["lemp"])
        est = WooldridgeDiD(method="poisson")
        r = est.fit(df, outcome="emp", unit="countyreal", time="year", first_treat="first_treat")
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)
        assert r.se > 0
        r.aggregate("simple")
        assert np.isfinite(r.att)


class TestControlGroupDistinction:
    """P0 regression test: never_treated and not_yet_treated must differ."""

    def test_never_treated_differs_from_not_yet_treated(self):
        """On multi-cohort data with never-treated group, the two control
        group settings must produce different overall ATT estimates."""
        from diff_diff.datasets import load_mpdta

        df = load_mpdta()
        r_nyt = WooldridgeDiD(control_group="not_yet_treated").fit(
            df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        r_nt = WooldridgeDiD(control_group="never_treated").fit(
            df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        assert np.isfinite(r_nyt.att)
        assert np.isfinite(r_nt.att)
        # They must differ — if they don't, control_group is a no-op
        assert r_nyt.att != r_nt.att, (
            f"never_treated ATT ({r_nt.att:.6f}) == not_yet_treated ATT "
            f"({r_nyt.att:.6f}); control_group has no effect"
        )

    def test_never_treated_more_interaction_terms(self):
        """never_treated should have more interaction terms (includes pre-treatment
        placebo indicators) but the same sample size."""
        from diff_diff.datasets import load_mpdta

        df = load_mpdta()
        r_nyt = WooldridgeDiD(control_group="not_yet_treated").fit(
            df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        r_nt = WooldridgeDiD(control_group="never_treated").fit(
            df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        # Same sample (all obs kept), but more (g,t) cells for never_treated
        assert r_nt.n_obs == r_nyt.n_obs
        assert len(r_nt.group_time_effects) > len(r_nyt.group_time_effects)


class TestIdentificationChecks:
    def test_no_treated_raises(self):
        """Fitting with no treated cohorts should raise ValueError."""
        df = pd.DataFrame(
            {"unit": [1, 1, 2, 2], "time": [1, 2, 1, 2], "cohort": [0, 0, 0, 0], "y": [1, 2, 3, 4]}
        )
        with pytest.raises(ValueError, match="No treated cohorts"):
            WooldridgeDiD().fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")

    def test_never_treated_no_controls_raises(self):
        """never_treated with no cohort==0 units should raise ValueError."""
        df = pd.DataFrame(
            {"unit": [1, 1, 2, 2], "time": [1, 2, 1, 2], "cohort": [2, 2, 3, 3], "y": [1, 2, 3, 4]}
        )
        with pytest.raises(ValueError, match="no never-treated"):
            WooldridgeDiD(control_group="never_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )


class TestBootstrapValidation:
    def test_invalid_bootstrap_weights_raises(self):
        with pytest.raises(ValueError, match="bootstrap_weights"):
            WooldridgeDiD(bootstrap_weights="invalid_dist")

    def test_bootstrap_nonlinear_raises(self):
        """Bootstrap with logit/poisson should raise ValueError."""
        rng = np.random.default_rng(0)
        rows = []
        for u in range(40):
            cohort = 3 if u < 20 else 0
            for t in range(1, 5):
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": rng.standard_normal()})
        df = pd.DataFrame(rows)
        with pytest.raises(ValueError, match="Bootstrap inference is only supported"):
            WooldridgeDiD(method="logit", n_bootstrap=50).fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        with pytest.raises(ValueError, match="Bootstrap inference is only supported"):
            WooldridgeDiD(method="poisson", n_bootstrap=50).fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )


class TestBootstrapClusterLevel:
    """Regression test: bootstrap must draw weights at the analytic cluster level."""

    def test_bootstrap_with_coarser_cluster(self):
        """Bootstrap with cluster != unit should produce different SE than unit-level."""
        rng = np.random.default_rng(42)
        rows = []
        for u in range(80):
            cohort = 3 if u < 40 else 0
            region = u // 10  # 8 regions, coarser than 80 units
            for t in range(1, 6):
                y = rng.standard_normal() + (1.0 if cohort > 0 and t >= cohort else 0)
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y, "region": region})
        df = pd.DataFrame(rows)

        # Bootstrap at unit level (default)
        r_unit = WooldridgeDiD(n_bootstrap=99, seed=0).fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        # Bootstrap at region level (coarser)
        r_region = WooldridgeDiD(n_bootstrap=99, seed=0, cluster="region").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert np.isfinite(r_unit.se)
        assert np.isfinite(r_region.se)
        # Coarser clustering with fewer clusters should produce different SE
        assert r_unit.se != r_region.se


@pytest.mark.parametrize(
    "method, inference",
    [
        ("ols", "analytical"),
        ("ols", "bootstrap"),
        ("ols", "survey"),
        ("logit", "analytical"),
        ("logit", "survey"),
        ("poisson", "analytical"),
        ("poisson", "survey"),
    ],
)
def test_cluster_column_with_an_empty_name(method, inference):
    """cluster="" names a column; it must not fall back to the unit."""
    from diff_diff.survey import SurveyDesign

    rng = np.random.default_rng(0)
    unit, time = np.repeat(np.arange(120), 5), np.tile(np.arange(1, 6), 120)
    cohort = np.array([0, 3, 4])[unit % 3]
    region = unit // 3 % 10
    shock = rng.normal(scale=0.6, size=(10, 6))[region, time]
    y = (shock + 0.4 * ((cohort > 0) & (time >= cohort)) + rng.logistic(size=600) > 0).astype(int)
    df = pd.DataFrame(
        {"unit": unit, "time": time, "cohort": cohort, "y": y, "w": 1.0, "region": region}
    )
    df[""] = df["region"]

    empty, named, by_unit = (
        WooldridgeDiD(
            method=method,
            cluster=cluster,
            n_bootstrap=49 if inference == "bootstrap" else 0,
            seed=0,
        ).fit(
            df,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=SurveyDesign(weights="w") if inference == "survey" else None,
        )
        for cluster in ("", "region", "unit")
    )

    assert empty.se == named.se
    assert empty.se != by_unit.se


class TestNonlinearRankDeficiency:
    """Regression test: rank-deficient logit/Poisson must produce finite SEs
    for estimable ATT cells when columns are dropped."""

    def test_logit_rank_deficient_design(self):
        """Logit with a rank-deficient design (many cohort×time cells on small
        data) should handle dropped columns and produce finite SEs."""
        rng = np.random.default_rng(42)
        rows = []
        for u in range(60):
            cohort = 3 if u < 30 else 0
            for t in range(1, 6):
                treated = int(cohort > 0 and t >= cohort)
                eta = -0.5 + 1.0 * treated + 0.1 * rng.standard_normal()
                y = int(rng.random() < 1 / (1 + np.exp(-eta)))
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y})
        df = pd.DataFrame(rows)
        est = WooldridgeDiD(method="logit", rank_deficient_action="silent")
        r = est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert len(r.group_time_effects) > 0
        for cell in r.group_time_effects.values():
            assert np.isfinite(cell["se"]), "SE should be finite for estimable cells"
            assert cell["se"] >= 0

    def test_poisson_rank_deficient_design(self):
        """Poisson with a rank-deficient design should handle dropped columns
        and produce finite SEs."""
        rng = np.random.default_rng(7)
        rows = []
        for u in range(60):
            cohort = 3 if u < 30 else 0
            for t in range(1, 6):
                treated = int(cohort > 0 and t >= cohort)
                mu = np.exp(0.5 + 0.8 * treated + 0.1 * rng.standard_normal())
                y = rng.poisson(mu)
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": float(y)})
        df = pd.DataFrame(rows)
        est = WooldridgeDiD(method="poisson", rank_deficient_action="silent")
        r = est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert len(r.group_time_effects) > 0
        for cell in r.group_time_effects.values():
            assert np.isfinite(cell["se"]), "SE should be finite for estimable cells"
            assert cell["se"] >= 0

    def test_logit_with_covariates(self):
        """Logit with covariates should produce finite ATT/SE and differ from
        no-covariate fit (confirming covariates are used)."""
        rng = np.random.default_rng(42)
        rows = []
        for u in range(60):
            cohort = 3 if u < 30 else 0
            x1 = rng.standard_normal()
            for t in range(1, 6):
                treated = int(cohort > 0 and t >= cohort)
                eta = -0.5 + 1.0 * treated + 0.3 * x1 + 0.1 * rng.standard_normal()
                y = int(rng.random() < 1 / (1 + np.exp(-eta)))
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y, "x1": x1})
        df = pd.DataFrame(rows)
        r_cov = WooldridgeDiD(method="logit").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort", exovar=["x1"]
        )
        r_nocov = WooldridgeDiD(method="logit").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert np.isfinite(r_cov.att)
        assert np.isfinite(r_cov.se)
        assert r_cov.se > 0
        assert r_cov.att != r_nocov.att, "Covariates should affect ATT"

    def test_poisson_with_covariates(self):
        """Poisson with covariates should produce finite ATT/SE and differ from
        no-covariate fit (confirming covariates are used)."""
        rng = np.random.default_rng(7)
        rows = []
        for u in range(60):
            cohort = 3 if u < 30 else 0
            x1 = rng.standard_normal()
            for t in range(1, 6):
                treated = int(cohort > 0 and t >= cohort)
                mu = np.exp(0.5 + 0.8 * treated + 0.2 * x1 + 0.1 * rng.standard_normal())
                y = rng.poisson(mu)
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": float(y), "x1": x1})
        df = pd.DataFrame(rows)
        r_cov = WooldridgeDiD(method="poisson").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort", exovar=["x1"]
        )
        r_nocov = WooldridgeDiD(method="poisson").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert np.isfinite(r_cov.att)
        assert np.isfinite(r_cov.se)
        assert r_cov.se > 0
        assert r_cov.att != r_nocov.att, "Covariates should affect ATT"


class TestCohortTimeInvariance:
    def test_varying_cohort_raises(self):
        """cohort must be constant within each unit."""
        df = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "time": [1, 2, 1, 2],
                "cohort": [2, 3, 0, 0],  # unit 1 has varying cohort
                "y": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with pytest.raises(ValueError, match="not time-invariant"):
            WooldridgeDiD().fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")


class TestAnticipationEventLabels:
    def test_event_summary_labels_anticipation_cells(self):
        """summary('event') should label anticipation cells as [antic], not [pre]."""
        rng = np.random.default_rng(42)
        rows = []
        for u in range(60):
            cohort = 4 if u < 30 else 0
            for t in range(1, 8):
                y = rng.standard_normal() + (1.5 if cohort > 0 and t >= cohort else 0)
                rows.append({"unit": u, "time": t, "cohort": cohort, "y": y})
        df = pd.DataFrame(rows)
        est = WooldridgeDiD(anticipation=1)
        r = est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        r.aggregate("event_study")
        # k=-1 lies inside the anticipation window: the event-study rows must
        # carry effects for -anticipation <= k < 0 (the 3.x summary("event")
        # table that labelled them [antic] is gone at 4.0).
        assert r.anticipation == 1
        antic_ks = [int(k) for k in r.event_study_effects if -r.anticipation <= int(k) < 0]
        assert antic_ks == [-1], f"Expected anticipation-window k=-1 row, got {antic_ks}"


class TestOutcomeValidation:
    def test_logit_rejects_out_of_range(self):
        """Logit should reject outcomes outside [0, 1]."""
        df = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "time": [1, 2, 1, 2],
                "cohort": [2, 2, 0, 0],
                "y": [0.0, 5.0, 0.0, 1.0],
            }
        )
        with pytest.raises(ValueError, match="outcomes in \\[0, 1\\]"):
            WooldridgeDiD(method="logit").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )

    def test_poisson_rejects_negative(self):
        """Poisson should reject negative outcomes."""
        df = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "time": [1, 2, 1, 2],
                "cohort": [2, 2, 0, 0],
                "y": [1.0, -1.0, 2.0, 3.0],
            }
        )
        with pytest.raises(ValueError, match="non-negative"):
            WooldridgeDiD(method="poisson").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )


class TestUnbalancedOLS:
    """Regression: OLS with exact FE absorption on unbalanced panels.

    The iterative alternating-projections within-transform must match
    explicit unit+time dummy OLS on unbalanced data (P0 fix).
    """

    @pytest.fixture
    def unbalanced_data(self):
        """Panel where some units have fewer periods (dropout)."""
        rng = np.random.RandomState(42)
        rows = []
        for u in range(20):
            g = 3 if u < 10 else 0
            # Make 3 units unbalanced (observed only periods 1-3)
            max_t = 3 if u in [2, 5, 7] else 5
            for t in range(1, max_t + 1):
                effect = 0.5 if g > 0 and t >= g else 0.0
                y = rng.normal() + effect
                rows.append({"unit": u, "time": t, "cohort": g, "y": y})
        return pd.DataFrame(rows)

    def test_parity_with_dummy_ols_not_yet_treated(self, unbalanced_data):
        from diff_diff.linalg import solve_ols

        df = unbalanced_data
        r = WooldridgeDiD(control_group="not_yet_treated").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )

        # Build explicit dummy regression on same sample
        sample = _filter_sample(df, "unit", "time", "cohort", "not_yet_treated", 0)
        X_int, _, gt_keys, _ = _build_interaction_matrix(
            sample,
            cohort="cohort",
            time="time",
            anticipation=0,
            control_group="not_yet_treated",
            method="ols",
        )
        unit_dummies = pd.get_dummies(sample["unit"], drop_first=True).values.astype(float)
        time_dummies = pd.get_dummies(sample["time"], drop_first=True).values.astype(float)
        intercept = np.ones((len(sample), 1))
        X_full = np.hstack([intercept, X_int, unit_dummies, time_dummies])
        y = sample["y"].values

        coefs_dummy, _, _ = solve_ols(X_full, y)

        for i, (g, t) in enumerate(gt_keys):
            if (g, t) in r.group_time_effects:
                np.testing.assert_allclose(
                    r.group_time_effects[(g, t)]["att"],
                    coefs_dummy[1 + i],
                    atol=1e-6,
                    err_msg=f"ATT mismatch at cell ({g},{t})",
                )

    def test_never_treated_unbalanced_finite(self, unbalanced_data):
        """never_treated on unbalanced data should produce finite results.

        Explicit-dummy parity is not meaningful for never_treated because the
        all-cells interaction matrix creates rank deficiency with unit dummies
        (within-transform avoids this by absorbing FE before solving).
        """
        df = unbalanced_data
        r = WooldridgeDiD(control_group="never_treated").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)
        # Should have pre-treatment placebo cells (OLS never_treated)
        pre_cells = [(g, t) for (g, t) in r.group_time_effects if t < g]
        assert len(pre_cells) > 0


class TestNonlinearNeverTreated:
    """Regression: nonlinear never_treated uses post-treatment cells only (P1 fix).

    Nonlinear methods with never_treated must produce a complete post-treatment
    ATT grid without arbitrary QR-based column dropping.
    """

    @pytest.fixture
    def binary_data(self):
        rng = np.random.RandomState(42)
        rows = []
        for u in range(60):
            g = 3 if u < 20 else (4 if u < 40 else 0)
            for t in range(1, 6):
                effect = 0.3 if g > 0 and t >= g else 0.0
                p = 1 / (1 + np.exp(-(rng.normal() * 0.3 + effect)))
                y = int(rng.random() < p)
                rows.append({"unit": u, "time": t, "cohort": g, "y": float(y)})
        return pd.DataFrame(rows)

    @pytest.fixture
    def count_data(self):
        rng = np.random.RandomState(42)
        rows = []
        for u in range(60):
            g = 3 if u < 20 else (4 if u < 40 else 0)
            for t in range(1, 6):
                effect = 0.3 if g > 0 and t >= g else 0.0
                y = rng.poisson(np.exp(0.5 + effect))
                rows.append({"unit": u, "time": t, "cohort": g, "y": float(y)})
        return pd.DataFrame(rows)

    def test_logit_never_treated_post_treatment_only(self, binary_data):
        r = WooldridgeDiD(method="logit", control_group="never_treated").fit(
            binary_data, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        # All cells should be post-treatment
        for g, t in r.group_time_effects:
            assert t >= g, f"Pre-treatment cell ({g},{t}) in nonlinear never_treated"
        # All expected post-treatment cells present
        expected = {(g, t) for g in [3, 4] for t in range(1, 6) if t >= g}
        assert set(r.group_time_effects.keys()) == expected
        assert np.isfinite(r.att)

    def test_poisson_never_treated_post_treatment_only(self, count_data):
        r = WooldridgeDiD(method="poisson", control_group="never_treated").fit(
            count_data, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        for g, t in r.group_time_effects:
            assert t >= g, f"Pre-treatment cell ({g},{t}) in nonlinear never_treated"
        expected = {(g, t) for g in [3, 4] for t in range(1, 6) if t >= g}
        assert set(r.group_time_effects.keys()) == expected
        assert np.isfinite(r.att)

    def test_interaction_matrix_fewer_cols_for_nonlinear(self):
        """For never_treated, nonlinear methods get fewer interaction columns
        than OLS (no pre-treatment cells)."""
        rows = []
        for u in range(20):
            g = 3 if u < 10 else 0
            for t in range(1, 6):
                rows.append({"unit": u, "time": t, "cohort": g, "y": 0.0})
        df = pd.DataFrame(rows)

        X_ols, _, _, _ = _build_interaction_matrix(df, "cohort", "time", 0, "never_treated", "ols")
        X_logit, _, _, _ = _build_interaction_matrix(
            df, "cohort", "time", 0, "never_treated", "logit"
        )
        X_nyt, _, _, _ = _build_interaction_matrix(
            df, "cohort", "time", 0, "not_yet_treated", "ols"
        )
        # OLS never_treated > nonlinear never_treated == not_yet_treated
        assert X_ols.shape[1] > X_logit.shape[1]
        assert X_logit.shape[1] == X_nyt.shape[1]

    def test_ols_never_treated_still_has_pre_treatment(self):
        """OLS path should still include pre-treatment placebo cells."""
        from diff_diff.datasets import load_mpdta

        df = load_mpdta()
        r = WooldridgeDiD(control_group="never_treated").fit(
            df, outcome="lemp", unit="countyreal", time="year", first_treat="first_treat"
        )
        # OLS never_treated should have pre-treatment cells
        pre_treatment = [(g, t) for (g, t) in r.group_time_effects if t < g]
        assert len(pre_treatment) > 0, "OLS never_treated lost pre-treatment placebo cells"


class TestFullCovariateBasis:
    """Regression: covariate-adjusted ETWFE includes full W2025 Eq. 5.3 basis
    (D_g × X, f_t × X, D_{g,t} × X̃, raw X)."""

    @pytest.fixture
    def cov_data(self):
        rng = np.random.RandomState(42)
        rows = []
        for u in range(30):
            g = 3 if u < 10 else (4 if u < 20 else 0)
            x1 = rng.normal()
            for t in range(1, 6):
                effect = 0.5 if g > 0 and t >= g else 0.0
                y = rng.normal() + effect + 0.3 * x1
                rows.append({"unit": u, "time": t, "cohort": g, "y": y, "x1": x1})
        return pd.DataFrame(rows)

    def test_ols_covariate_parity_with_full_basis_dummy_ols(self, cov_data):
        """OLS with exovar should match explicit-dummy OLS with full basis."""
        from diff_diff.linalg import solve_ols

        df = cov_data
        r = WooldridgeDiD(control_group="not_yet_treated").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort", exovar=["x1"]
        )

        # Build explicit-dummy regression with full basis
        sample = _filter_sample(df, "unit", "time", "cohort", "not_yet_treated", 0)
        X_int, _, gt_keys, _ = _build_interaction_matrix(
            sample, "cohort", "time", 0, "not_yet_treated", "ols"
        )
        n_int = X_int.shape[1]
        x1_raw = sample["x1"].values.astype(float)

        # Cell × demeaned-X interactions
        groups = sorted(g for g in sample["cohort"].unique() if g > 0)
        x1_demeaned = x1_raw.copy()
        for g in groups:
            mask = sample["cohort"].values == g
            if mask.any():
                x1_demeaned[mask] -= x1_raw[mask].mean()
        cell_cov = np.column_stack([X_int[:, i] * x1_demeaned for i in range(n_int)])

        # D_g × X (cohort × covariate)
        cohort_cov = np.column_stack(
            [(sample["cohort"].values == g).astype(float) * x1_raw for g in groups]
        )

        # f_t × X (time × covariate, drop first)
        times = sorted(sample["time"].unique())
        time_cov = np.column_stack(
            [(sample["time"].values == t).astype(float) * x1_raw for t in times[1:]]
        )

        # Full design: intercept + cells + cell×cov + D_g×X + f_t×X + raw_X + unit + time dummies
        unit_dummies = pd.get_dummies(sample["unit"], drop_first=True).values.astype(float)
        time_dummies = pd.get_dummies(sample["time"], drop_first=True).values.astype(float)
        intercept = np.ones((len(sample), 1))
        X_full = np.hstack(
            [
                intercept,
                X_int,
                cell_cov,
                cohort_cov,
                time_cov,
                x1_raw.reshape(-1, 1),
                unit_dummies,
                time_dummies,
            ]
        )
        y = sample["y"].values
        coefs_dummy, _, _ = solve_ols(X_full, y, rank_deficient_action="silent")

        # Compare ATT coefficients (positions 1..n_int in dummy OLS)
        for i, (g, t) in enumerate(gt_keys):
            if (g, t) in r.group_time_effects:
                np.testing.assert_allclose(
                    r.group_time_effects[(g, t)]["att"],
                    coefs_dummy[1 + i],
                    atol=1e-5,
                    err_msg=f"Covariate ATT mismatch at cell ({g},{t})",
                )

    def test_covariates_affect_ols_att(self, cov_data):
        """OLS with covariates should produce different ATT than without."""
        df = cov_data
        r_cov = WooldridgeDiD().fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort", exovar=["x1"]
        )
        r_nocov = WooldridgeDiD().fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert r_cov.att != r_nocov.att, "Covariate-adjusted ATT should differ from unadjusted"


class TestWooldridgeSurvey:
    """Survey design support for WooldridgeDiD."""

    @pytest.fixture
    def survey_panel(self):
        """Panel data with survey design columns."""
        rng = np.random.default_rng(99)
        n_units, n_periods = 80, 5
        rows = []
        for u in range(n_units):
            cohort = 3 if u < 30 else (4 if u < 50 else 0)
            stratum = u % 4
            psu = u  # globally unique PSU per unit
            weight = 1.0 + rng.exponential(0.5)
            for t in range(1, n_periods + 1):
                treated = int(cohort > 0 and t >= cohort)
                y_cont = 1.0 + 2.0 * treated + 0.3 * rng.standard_normal()
                eta = -0.5 + 1.0 * treated + 0.1 * rng.standard_normal()
                y_bin = int(rng.random() < 1 / (1 + np.exp(-eta)))
                mu = np.exp(0.5 + 0.5 * treated + 0.1 * rng.standard_normal())
                y_count = float(rng.poisson(mu))
                rows.append(
                    {
                        "unit": u,
                        "time": t,
                        "cohort": cohort,
                        "y": y_cont,
                        "y_bin": y_bin,
                        "y_count": y_count,
                        "stratum": stratum,
                        "psu": psu,
                        "weight": weight,
                    }
                )
        return pd.DataFrame(rows)

    def test_ols_survey_runs(self, survey_panel):
        """OLS with full survey design completes."""
        from diff_diff.survey import SurveyDesign

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        r = WooldridgeDiD().fit(
            survey_panel,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)
        assert r.se > 0

    def test_ols_survey_se_differs_from_naive(self, survey_panel):
        """Survey SE should differ from naive (unweighted) SE."""
        from diff_diff.survey import SurveyDesign

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        r_survey = WooldridgeDiD().fit(
            survey_panel,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        r_naive = WooldridgeDiD().fit(
            survey_panel,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
        )
        assert r_survey.se != r_naive.se

    def test_logit_survey_runs(self, survey_panel):
        """Logit with survey design completes."""
        from diff_diff.survey import SurveyDesign

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        r = WooldridgeDiD(method="logit").fit(
            survey_panel,
            outcome="y_bin",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)
        assert r.se > 0

    def test_poisson_survey_runs(self, survey_panel):
        """Poisson with survey design completes."""
        from diff_diff.survey import SurveyDesign

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        r = WooldridgeDiD(method="poisson").fit(
            survey_panel,
            outcome="y_count",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)
        assert r.se > 0

    def test_bootstrap_survey_rejected(self, survey_panel):
        """n_bootstrap > 0 with survey_design raises ValueError."""
        from diff_diff.survey import SurveyDesign

        sd = SurveyDesign(weights="weight")
        with pytest.raises(
            ValueError, match="Bootstrap inference is not supported with survey_design"
        ):
            WooldridgeDiD(n_bootstrap=100).fit(
                survey_panel,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=sd,
            )

    def test_weights_only_survey(self, survey_panel):
        """Weights-only survey (no strata/PSU) works."""
        from diff_diff.survey import SurveyDesign

        sd = SurveyDesign(weights="weight")
        r = WooldridgeDiD().fit(
            survey_panel,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)
        assert r.survey_metadata is not None

    def test_survey_metadata_present(self, survey_panel):
        """survey_metadata is populated with correct fields."""
        from diff_diff.survey import SurveyDesign

        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        r = WooldridgeDiD().fit(
            survey_panel,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        sm = r.survey_metadata
        assert sm is not None
        assert sm.weight_type == "pweight"
        assert sm.effective_n > 0
        assert sm.design_effect > 0
        assert sm.n_strata is not None
        assert sm.n_psu is not None
        assert sm.df_survey is not None

    def test_replicate_weights_rejected(self, survey_panel):
        """Replicate-weight designs raise NotImplementedError."""
        from diff_diff.survey import SurveyDesign

        # Add replicate weight columns
        survey_panel["rep_w1"] = 1.0
        survey_panel["rep_w2"] = 1.0
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=["rep_w1", "rep_w2"],
            replicate_method="BRR",
        )
        with pytest.raises(NotImplementedError, match="replicate-weight variance"):
            WooldridgeDiD().fit(
                survey_panel,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=sd,
            )

    def test_weights_only_plus_cluster(self, survey_panel):
        """Weights-only survey + cluster= injects cluster as PSU."""
        from diff_diff.survey import SurveyDesign

        sd = SurveyDesign(weights="weight")
        r = WooldridgeDiD(cluster="stratum").fit(
            survey_panel,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        # Cluster should have been injected as PSU
        n_strata = survey_panel["stratum"].nunique()
        assert r.survey_metadata is not None
        assert r.survey_metadata.n_psu == n_strata

        # SE should differ from same run without cluster
        r_no_cluster = WooldridgeDiD().fit(
            survey_panel,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        assert r.se != r_no_cluster.se

    def test_weights_only_no_cluster_implicit_psu(self, survey_panel):
        """Weights-only survey without cluster= keeps implicit per-obs PSUs."""
        from diff_diff.survey import SurveyDesign
        from diff_diff.wooldridge import _filter_sample

        sd = SurveyDesign(weights="weight")
        r = WooldridgeDiD().fit(
            survey_panel,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        # n_psu should equal n_obs in the filtered sample (not n_units)
        sample = _filter_sample(
            survey_panel.copy().assign(cohort=lambda d: d["cohort"].fillna(0)),
            "unit",
            "time",
            "cohort",
            "not_yet_treated",
            0,
        )
        assert r.survey_metadata is not None
        assert r.survey_metadata.n_psu == len(sample)

    def test_fweight_rejected(self, survey_panel):
        """fweight raises ValueError (pweight only)."""
        from diff_diff.survey import SurveyDesign

        # Use integer weights so fweight validation passes in resolve(),
        # and the pweight guard in _resolve_survey_for_wooldridge fires.
        df = survey_panel.copy()
        df["int_weight"] = 1
        sd = SurveyDesign(weights="int_weight", weight_type="fweight")
        with pytest.raises(ValueError, match="weight_type='pweight'"):
            WooldridgeDiD().fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=sd,
            )

    def test_poisson_zero_weight_cell(self, survey_panel):
        """Poisson survey fit handles zero-weight treated cells cleanly."""
        from diff_diff.survey import SurveyDesign

        df = survey_panel.copy()
        # Zero out ONE treated cell's weights. Deliberately NOT the whole cohort:
        # that would leave cohort 3 with no supported reference period, and
        # exclusion under a survey design is now refused outright (see
        # test_survey_plus_unidentified_cohort_is_refused). Cohort 3 keeps its
        # t=1,2 pre-periods, so this still exercises what the test is for --
        # a zero-weight TREATED CELL inside an otherwise identified design.
        df.loc[(df["cohort"] == 3) & (df["time"] == 5), "weight"] = 0.0
        sd = SurveyDesign(weights="weight", strata="stratum", psu="unit")
        r = WooldridgeDiD(method="poisson").fit(
            df,
            outcome="y_count",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)

    def test_ols_survey_all_treated_refuses_period_filtering(self, survey_panel):
        """Comparison-support filtering under `survey_design=` is REFUSED.

        This panel previously returned finite and WRONG numbers (a surviving
        cell came back as -1.94 against true effects of 1.0 and 3.0), then was
        made to fail closed with a rank-reduction ValueError. Now the periods
        that caused it are unsupported and would be FILTERED -- but deleting
        rows under a complex survey design is naive subsetting: it removes
        their PSUs and strata from the TSL meat and from
        `df_survey = n_PSU - n_strata`, so the surviving estimates would carry a
        variance computed on a design the user never specified.

        The refusal is raised BEFORE any row is removed, and points at explicit
        frame restriction -- NOT `SurveyDesign.subpopulation()`, whose
        zero-weight padding `_reject_zero_weight_groups` refuses on this path.
        """
        from diff_diff.survey import SurveyDesign

        # Remove never-treated (cohort=0) so later periods lose all comparisons.
        df = survey_panel[survey_panel["cohort"] > 0].copy()
        sd = SurveyDesign(weights="weight", strata="stratum", psu="unit")
        with pytest.raises(NotImplementedError, match="no eligible comparison group"):
            WooldridgeDiD(control_group="not_yet_treated").fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=sd,
            )

    def test_survey_refusal_is_conditional_on_rows_actually_dropping(self, survey_panel):
        """The refusal must NOT fire on survey fits that lose nothing.

        Instrumented over the suite, 59 `fit` calls pass `survey_design=` and
        exactly one has an unsupported period. An unconditional refusal would
        break the other 58, so the guard is pinned as conditional here.
        """
        from diff_diff.survey import SurveyDesign

        sd = SurveyDesign(weights="weight", strata="stratum", psu="unit")
        res = WooldridgeDiD(control_group="not_yet_treated").fit(
            survey_panel,  # retains its never-treated units at every period
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        assert np.isfinite(res.att)

    def test_ols_survey_zero_weight_unit_rejected(self, survey_panel):
        """Zero-weight unit raises ValueError before within_transform."""
        from diff_diff.survey import SurveyDesign

        df = survey_panel.copy()
        # Zero out all weights for unit 0
        df.loc[df["unit"] == 0, "weight"] = 0.0
        sd = SurveyDesign(weights="weight", strata="stratum", psu="unit")
        with pytest.raises(ValueError, match="Survey weights sum to zero for unit"):
            WooldridgeDiD().fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=sd,
            )

    def test_logit_survey_zero_weight_cell(self, survey_panel):
        """Logit survey fit skips zero-weight treated cells cleanly."""
        from diff_diff.survey import SurveyDesign

        df = survey_panel.copy()
        # Zero out ONE treated cell's weights. Deliberately NOT the whole cohort:
        # that would leave cohort 3 with no supported reference period, and
        # exclusion under a survey design is now refused outright (see
        # test_survey_plus_unidentified_cohort_is_refused). Cohort 3 keeps its
        # t=1,2 pre-periods, so this still exercises what the test is for --
        # a zero-weight TREATED CELL inside an otherwise identified design.
        df.loc[(df["cohort"] == 3) & (df["time"] == 5), "weight"] = 0.0
        sd = SurveyDesign(weights="weight", strata="stratum", psu="unit")
        r = WooldridgeDiD(method="logit").fit(
            df,
            outcome="y_bin",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)

    def test_ols_survey_non_range_index(self, survey_panel):
        """OLS survey zero-weight guard works with non-RangeIndex DataFrames."""
        from diff_diff.survey import SurveyDesign

        df = survey_panel.copy()
        df.index = df.index + 1000  # shift to non-zero-based index
        df.loc[df["unit"] == 0, "weight"] = 0.0
        sd = SurveyDesign(weights="weight", strata="stratum", psu="unit")
        with pytest.raises(ValueError, match="Survey weights sum to zero for unit"):
            WooldridgeDiD().fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=sd,
            )

    def test_survey_aggregate_and_summary(self, survey_panel):
        """Survey aggregate() uses df_survey and summary() shows survey block."""
        from diff_diff.survey import SurveyDesign

        sd = SurveyDesign(weights="weight", strata="stratum", psu="unit")
        r = WooldridgeDiD().fit(
            survey_panel,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=sd,
        )
        # aggregate() should use t-distribution with survey df
        r.aggregate("group")
        assert r.group_effects is not None
        assert r._df_survey is not None
        for eff in r.group_effects.values():
            assert np.isfinite(eff["p_value"])

        # summary() should include survey design block
        s = r.summary()
        assert "Survey Design" in s
        assert "pweight" in s


class TestSurveyAggregationWeights:
    """Survey fits average the cell effects by the survey-weight total of each cell (#1053)."""

    COLS = dict(unit="unit", time="time", first_treat="cohort")
    LEVELS = ("group", "calendar", "event_study")

    @staticmethod
    def _panel():
        """Unbalanced panel; weights and effects differ by cohort, weights also by unit."""
        rng = np.random.default_rng(1053)
        n = 90
        cohort = np.array([0, 3, 4])[np.arange(n) % 3]
        d = pd.DataFrame({"unit": np.repeat(np.arange(n), 5), "time": np.tile(range(1, 6), n)})
        d["cohort"] = cohort[d["unit"]]
        d["w"] = (rng.integers(1, 4, n) + 3 * (cohort == 3))[d["unit"]]
        d["x"] = rng.normal(size=n)[d["unit"]]
        post = (d["cohort"] > 0) & (d["time"] >= d["cohort"])
        index = 0.2 * d["x"] + post * np.where(d["cohort"] == 3, 1.2, 0.2) * (d["time"] - 2)
        d["y"] = index + rng.normal(size=n)[d["unit"]] + 0.3 * rng.normal(size=len(d))
        d["y_bin"] = (rng.random(len(d)) < 1 / (1 + np.exp(0.8 - index))).astype(int)
        d["y_count"] = rng.poisson(np.exp(0.3 + 0.4 * index)).astype(float)
        return d[(d["time"] < 5) | (d["unit"] % 4 != 0)].reset_index(drop=True)

    def _effects(self, r):
        out = {("overall", None): (r.att, r.se)}
        for level in self.LEVELS:
            r.aggregate(level)
            for k, e in getattr(r, f"{level}_effects").items():
                out[(level, k)] = (e["att"], e["se"])
        r.aggregate("simple")
        out[("simple", None)] = (r.att, r.se)
        return out

    @pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
    def test_issue_example_gives_the_weighted_effects(self, method):
        rng = np.random.default_rng(0)
        d = pd.DataFrame([(u, t) for u in range(300) for t in (1, 2, 3)], columns=["unit", "time"])
        d["cohort"] = np.array([0, 2, 3])[d["unit"] % 3]
        d["w"] = np.where(d["cohort"] == 2, 9.0, 1.0)
        post = (d["cohort"] > 0) & (d["time"] >= d["cohort"])
        if method == "ols":
            effect = np.where(d["cohort"] == 2, 5.0, 1.0)
            y = rng.normal(size=300)[d["unit"]] + 0.01 * rng.normal(size=900)
        else:  # cell means the model fits exactly
            effect = np.where(d["cohort"] == 2, 0.5, 0.1)
            y = 0.3
        d["y"] = y + post * effect
        r = WooldridgeDiD(method=method).fit(
            d, "y", **self.COLS, survey_design=SurveyDesign(weights="w")
        )
        r.aggregate("event_study").aggregate("calendar")
        both = np.array([9.0, 1.0]) @ np.unique(effect)[::-1] / 10  # one cell of each cohort
        tol = 0.01 if method == "ols" else 1e-6
        assert r.att == pytest.approx(np.average(effect[post], weights=d["w"][post]), abs=tol)
        assert r.event_study_effects[0]["att"] == pytest.approx(both, abs=tol)
        assert r.calendar_effects[3]["att"] == pytest.approx(both, abs=tol)

    @pytest.mark.parametrize("covariates", [{}, {"exovar": ["x"]}], ids=["plain", "covariate"])
    @pytest.mark.parametrize(
        "method, outcome", [("ols", "y"), ("logit", "y_bin"), ("poisson", "y_count")]
    )
    def test_integer_weights_equal_repeated_units(self, method, outcome, covariates):
        d = self._panel()
        copies = d.loc[d.index.repeat(d["w"])].copy()
        copies["original"] = copies["unit"]
        copies["unit"] = 100 * copies["unit"] + copies.groupby(["unit", "time"]).cumcount()

        def fit(frame, design=None):
            est = WooldridgeDiD(method=method)
            return self._effects(
                est.fit(frame, outcome, **self.COLS, **covariates, survey_design=design)
            )

        weighted = fit(d, SurveyDesign(weights="w", psu="unit"))
        repeated = fit(copies)
        # Copies of a unit are one draw of the sample, so their SE needs the original unit.
        repeated_se = fit(copies, SurveyDesign(psu="original"))
        assert weighted.keys() == repeated.keys()
        for k, (att, se) in weighted.items():
            assert att == pytest.approx(repeated[k][0], abs=1e-6), k
            assert se == pytest.approx(repeated_se[k][1], rel=1e-5), k

    def test_ols_standard_errors_by_hand(self):
        """Explicit-dummy WLS and the linearized variance, with weights that vary by row."""
        d = self._panel()
        d["w"] = d["w"] * (1 + 0.5 * (d["time"] == 4))
        r = WooldridgeDiD(cohort_shares="fixed").fit(
            d, "y", **self.COLS, survey_design=SurveyDesign(weights="w", psu="unit")
        )
        cells = sorted(r.group_time_effects)
        own = [((d["cohort"] == g) & (d["time"] == t)).to_numpy(float) for g, t in cells]
        units = pd.get_dummies(d["unit"]).to_numpy(float)
        times = pd.get_dummies(d["time"], drop_first=True).to_numpy(float)
        X = np.column_stack([*own, units, times])
        w, y = d["w"].to_numpy(float), d["y"].to_numpy()
        bread = np.linalg.inv(X.T @ (w[:, None] * X))
        beta = bread @ X.T @ (w * y)
        scores = units.T @ ((w * (y - X @ beta))[:, None] * X)  # one row per PSU
        n_psu = len(scores)
        V = bread @ (scores.T @ scores) @ bread * n_psu / (n_psu - 1)
        total = np.array([w @ c for c in own])
        key = {
            "overall": lambda g, t: None,
            "simple": lambda g, t: None,
            "group": lambda g, t: g,
            "calendar": lambda g, t: t,
            "event_study": lambda g, t: t - g,
        }
        for (level, k), (att, se) in self._effects(r).items():
            share = total * [key[level](g, t) == k for g, t in cells]
            share = np.append(share / share.sum(), np.zeros(X.shape[1] - len(cells)))
            assert att == pytest.approx(share @ beta, abs=1e-7), (level, k)
            assert se == pytest.approx(np.sqrt(share @ V @ share), rel=1e-6), (level, k)

    @staticmethod
    def _label(result):
        found = [
            w
            for w in ("observation-count", "survey-weight-total", "cohort-share")
            if w in describe_target_parameter(result)["definition"]
        ]
        assert len(found) == 1
        return found[0]

    @pytest.mark.parametrize(
        "method, outcome", [("ols", "y"), ("logit", "y_bin"), ("poisson", "y_count")]
    )
    def test_report_names_the_weights_of_fresh_and_migrated_results(self, method, outcome):
        d = self._panel()
        fresh = WooldridgeDiD(method=method).fit(
            d, outcome, **self.COLS, survey_design=SurveyDesign(weights="w", psu="unit")
        )
        # What 4.2.1 stored for this fit: counts, and no record of where they come from.
        state = dict(fresh.__dict__)
        del state["_survey_cell_weights"]
        counts = d.groupby(["cohort", "time"]).size()
        state["_gt_weights"] = {k: int(counts[k]) for k in fresh._gt_weights}
        old = type(fresh).__new__(type(fresh))
        old.__setstate__(state)
        old = pickle.loads(pickle.dumps(old)).aggregate("simple")
        cells = {k: e["att"] for k, e in fresh.group_time_effects.items()}
        by_count = np.average(list(cells.values()), weights=[counts[k] for k in cells])

        assert old.att == pytest.approx(by_count, abs=1e-12)
        assert abs(old.att - fresh.att) > 0.01
        assert self._label(old) == "observation-count"
        assert self._label(fresh) == "survey-weight-total"
        assert self._label(pickle.loads(pickle.dumps(fresh))) == "survey-weight-total"

    def test_report_names_counts_for_a_design_without_weights(self):
        r = WooldridgeDiD().fit(
            self._panel(), "y", **self.COLS, survey_design=SurveyDesign(psu="unit")
        )
        assert self._label(r) == "observation-count"

    @pytest.mark.parametrize(
        "method, outcome", [("ols", "y"), ("logit", "y_bin"), ("poisson", "y_count")]
    )
    def test_report_names_cohort_shares(self, method, outcome):
        d = self._panel()
        # Cohort 3 loses rows, so its share of the cells is below its share of the units.
        d = d[(d["cohort"] != 3) | (d["time"] < 4) | (d["unit"] % 2 == 0)]
        r = WooldridgeDiD(method=method).fit(d, outcome, **self.COLS)
        by_count = r.att
        assert self._label(r) == "observation-count"
        r.aggregate("simple", weights="cohort_share")
        assert abs(r.att - by_count) > 0.005
        assert self._label(r) == "cohort-share"
        assert self._label(r.aggregate("simple")) == "observation-count"


class TestMissingCohort:
    def test_fit_refuses_a_missing_cohort(self):
        # Earlier releases warned and read the rows as never treated.
        df = pd.DataFrame(
            [
                dict(unit=u, time=t, cohort=np.nan if u < 2 else 0.0, y=float(u + t))
                for u in range(10)
                for t in range(1, 5)
            ]
        )
        with pytest.raises(ValueError, match=r"cohort column 'cohort' has 8 missing.*IC-15"):
            WooldridgeDiD(method="ols").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )


def _make_vcov_panel(n_units=40, n_periods=6, seed=202605211230):
    """Fixed-seed staggered panel for vcov_type tests.

    Three cohorts (0=never, 3, 5), heterogeneous treatment effects (stronger
    for cohort=3), 40 units × 6 periods. Heterogeneous effects per
    ``feedback_homogeneous_dgp_no_twfe_bias`` — required for meaningful
    TWFE-style bias-vs-corrected comparisons. The fixed seed and panel
    shape are pinned by
    ``TestWooldridgeVcovType::test_hc1_se_bit_equal_to_pre_pr_baseline``
    against a hardcoded SE captured on the Phase 1b PR 3/8 branch
    (commit-SHA-equivalent to ``origin/main`` at fork time: ``24de9062``).
    """
    rng = np.random.default_rng(seed)
    units = np.repeat(np.arange(n_units), n_periods)
    periods = np.tile(np.arange(1, n_periods + 1), n_units)
    cohort_choices = [0, 3, 5]
    cohorts = rng.choice(cohort_choices, size=n_units, p=[0.4, 0.3, 0.3])
    cohort_per_obs = cohorts[units]
    tau = np.where(
        (cohort_per_obs > 0) & (periods >= cohort_per_obs),
        0.4 + 0.25 * (periods - cohort_per_obs) + 0.3 * (cohort_per_obs == 3),
        0.0,
    )
    y = 0.7 + 0.1 * periods + 0.05 * units + tau + 0.15 * rng.normal(size=len(units))
    return pd.DataFrame({"unit": units, "time": periods, "cohort": cohort_per_obs, "y": y})


class TestWooldridgeVcovType:
    """Phase 1b PR 3/8: vcov_type input contract + branching for OLS path."""

    def test_default_vcov_type_is_hc1(self):
        est = WooldridgeDiD()
        assert est.vcov_type == "hc1"
        assert est._vcov_type_explicit is False

    def test_hc1_se_bit_equal_to_pre_pr_baseline(self):
        """HC1 within-transform path must match the frozen baseline at atol=1e-14.

        Baseline originally captured on the Phase 1b PR 3/8 branch with
        ``_make_vcov_panel(seed=202605211230)``; recaptured under the v3.6.x
        factorize-once + bincount demeaner (~1e-15 move), and recaptured
        AGAIN under the 3.9 clustered-CR1 K_reference convergence
        (variance-conventions.md D2): the CR1 factor now counts the absorbed
        FE not nested in the unit cluster, matching Stata reghdfe (jwdid) at
        machine precision on the committed arms. The ATT is unchanged; the SE
        moved from the pre-fix 0.03149488781317813 by exactly the K change.
        It takes the cohort shares as known; the default counts their sampling error.
        """
        df = _make_vcov_panel()
        res = WooldridgeDiD(method="ols", vcov_type="hc1", cohort_shares="fixed").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert res.att == pytest.approx(0.9178849934516233, abs=1e-14)
        assert res.se == pytest.approx(0.031906603167527435, abs=1e-14)

    def test_hc2_bm_finite_and_inflates_over_hc1(self):
        df = _make_vcov_panel()
        res_hc1 = WooldridgeDiD(method="ols", vcov_type="hc1").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        res_bm = WooldridgeDiD(method="ols", vcov_type="hc2_bm").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        for k, eff in res_bm.group_time_effects.items():
            assert np.isfinite(eff["se"])
        assert np.isfinite(res_bm.se)
        assert res_bm.se > res_hc1.se
        # ATT identity across vcov branches (only SE differs)
        assert res_bm.att == pytest.approx(res_hc1.att, abs=1e-10)

    def test_atts_identical_across_vcov_branches(self):
        """Per-cell ATT estimates must be identical across all 4 vcov branches
        (within-transform hc1 vs full-dummy hc2_bm/hc2/classical)."""
        df = _make_vcov_panel()
        results = {}
        for vt in ("hc1", "hc2_bm", "hc2", "classical"):
            results[vt] = WooldridgeDiD(method="ols", vcov_type=vt).fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        ref = results["hc1"]
        for vt in ("hc2_bm", "hc2", "classical"):
            assert results[vt].att == pytest.approx(ref.att, abs=1e-10)
            for k in ref.group_time_effects:
                assert results[vt].group_time_effects[k]["att"] == pytest.approx(
                    ref.group_time_effects[k]["att"], abs=1e-10
                ), f"per-cell ATT diverged for vcov_type={vt!r} at cell {k}"

    def test_classical_with_explicit_user_cluster_rejected_by_linalg(self):
        df = _make_vcov_panel()
        est = WooldridgeDiD(method="ols", vcov_type="classical", cluster="unit")
        with pytest.raises(ValueError):
            est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")

    def test_classical_drops_auto_cluster(self):
        df = _make_vcov_panel()
        res = WooldridgeDiD(method="ols", vcov_type="classical").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert np.isfinite(res.se)
        assert res.cluster_name is None
        assert res.n_clusters is None

    def test_classical_saturated_fit_has_nan_inference(self):
        """As many parameters as rows: the estimate stands, its inference is NaN."""
        df = pd.DataFrame(
            {
                "unit": np.repeat([1, 2], 3),
                "time": np.tile([1, 2, 3], 2),
                "cohort": np.repeat([0, 2], 3),
                "y": [1.0, 2.0, 2.5, 1.5, 4.0, 5.0],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(method="ols", vcov_type="classical").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert res.att == pytest.approx(1.75)
        assert np.isnan([res.se, res.t_stat, res.p_value, *res.conf_int]).all()

    def test_hc2_drops_auto_cluster(self):
        df = _make_vcov_panel()
        res = WooldridgeDiD(method="ols", vcov_type="hc2").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert np.isfinite(res.se)
        assert res.cluster_name is None
        assert res.n_clusters is None

    def test_conley_accepted_at_init(self):
        """conley is a valid constructor value as of the conley-threading PR
        (coords/cutoff/unit/lag validation is deferred to fit()). The OLS-only
        restriction still rejects conley on the logit/poisson paths."""
        est = WooldridgeDiD(vcov_type="conley")
        assert est.vcov_type == "conley"
        with pytest.raises(NotImplementedError):
            WooldridgeDiD(method="logit", vcov_type="conley")

    def test_invalid_vcov_type_rejected(self):
        with pytest.raises(ValueError, match="hc4"):
            WooldridgeDiD(vcov_type="hc4")

    def test_logit_plus_hc2_bm_rejected_at_init(self):
        with pytest.raises(NotImplementedError, match=r"method='logit'"):
            WooldridgeDiD(method="logit", vcov_type="hc2_bm")

    def test_poisson_plus_hc2_bm_rejected_at_init(self):
        with pytest.raises(NotImplementedError, match=r"method='poisson'"):
            WooldridgeDiD(method="poisson", vcov_type="hc2_bm")

    def test_logit_plus_hc1_default_preserved(self):
        # method='logit' + vcov_type='hc1' (default) must NOT raise —
        # preserves the prior nonlinear path bit-equally.
        est = WooldridgeDiD(method="logit", vcov_type="hc1")
        assert est.method == "logit"
        assert est.vcov_type == "hc1"

    def test_survey_design_plus_hc2_bm_rejected(self):
        from diff_diff.survey import SurveyDesign

        df = _make_vcov_panel()
        df["w"] = 1.0
        design = SurveyDesign(weights="w", weight_type="pweight")
        est = WooldridgeDiD(method="ols", vcov_type="hc2_bm")
        with pytest.raises(NotImplementedError, match=r"survey_design"):
            est.fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=design,
            )

    def test_survey_design_plus_classical_rejected(self):
        from diff_diff.survey import SurveyDesign

        df = _make_vcov_panel()
        df["w"] = 1.0
        design = SurveyDesign(weights="w", weight_type="pweight")
        est = WooldridgeDiD(method="ols", vcov_type="classical")
        with pytest.raises(NotImplementedError, match=r"survey_design"):
            est.fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=design,
            )

    def test_bootstrap_plus_one_way_rejected_regardless_of_cluster(self):
        """Bootstrap + one-way analytical vcov_type is rejected at the
        estimator boundary regardless of ``self.cluster`` — under
        ``cluster=None`` the auto-cluster is dropped (no cluster for the
        bootstrap to draw at); under ``cluster=X`` the linalg validator
        rejects one-way + cluster_ids. Both fail paths produce a less-
        informative downstream error, so the estimator rejects up front."""
        df = _make_vcov_panel()
        # Case 1: cluster=None (default) — bootstrap reject fires
        est = WooldridgeDiD(method="ols", vcov_type="classical", n_bootstrap=10, seed=0)
        with pytest.raises(ValueError, match=r"multiplier bootstrap"):
            est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        # Case 2: cluster=X — also rejected at the estimator boundary (would
        # otherwise hit the linalg validator with a less-informative message)
        est_cl = WooldridgeDiD(
            method="ols", vcov_type="hc2", n_bootstrap=10, cluster="unit", seed=0
        )
        with pytest.raises(ValueError, match=r"multiplier bootstrap"):
            est_cl.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")

    def test_hc2_bm_plus_bootstrap_finite_inference(self):
        """Positive regression: ``vcov_type='hc2_bm'`` + ``n_bootstrap > 0``
        runs through the new full-dummy branch's bootstrap closure (with
        ``coef_offset=1`` for the post-period ATT reconstruction) without
        regressing. Asserts finite ``overall_se`` (overridden by the
        multiplier bootstrap), stable ``overall_att`` (matches the
        analytical fit at machine precision since the bootstrap only
        overrides SE), and finite event-study aggregation."""
        df = _make_vcov_panel()
        # Analytical hc2_bm fit for ATT reference.
        res_analytical = WooldridgeDiD(method="ols", vcov_type="hc2_bm").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        # Bootstrap fit on the same data + seed.
        res_boot = WooldridgeDiD(method="ols", vcov_type="hc2_bm", n_bootstrap=50, seed=0).fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        # ATT is unchanged by the bootstrap (only SE is overridden)
        assert res_boot.att == pytest.approx(res_analytical.att, abs=1e-10)
        # SE finite + sensible (positive, smaller than the panel SD of y)
        assert np.isfinite(res_boot.se)
        assert res_boot.se > 0
        assert res_boot.se < df["y"].std()
        # Bootstrap overrides analytical inference for overall ATT
        assert np.isfinite(res_boot.t_stat)
        assert np.isfinite(res_boot.p_value)
        # Per-cell SEs still come from the analytical full-dummy CR2-BM path
        # (bootstrap only overrides overall_*); locks the coef_offset
        # bootstrap indexing didn't regress the per-cell analytical path.
        for k, eff in res_boot.group_time_effects.items():
            assert np.isfinite(eff["se"])
            assert eff["att"] == pytest.approx(
                res_analytical.group_time_effects[k]["att"], abs=1e-10
            )
        # Event-study aggregate also produces finite inference under bootstrap
        res_boot.aggregate("event_study")
        assert res_boot.event_study_effects is not None
        for k, eff in res_boot.event_study_effects.items():
            assert np.isfinite(eff["att"])
            assert np.isfinite(eff["se"])
            assert np.isfinite(eff["t_stat"])

    def test_hc2_bm_plus_bootstrap_rank_deficient(self):
        """hc2_bm + bootstrap on a rank-deficient design (all-eventually-
        treated panel where late cohorts drop out of solve_ols) — bootstrap
        loop must still run because cluster_ids_bootstrap defaults to unit
        (cluster_ids itself is non-None on hc2_bm). Locks that the
        coef_offset + dropped-cell indexing in the bootstrap closure
        survives rank deficiency."""
        rng = np.random.default_rng(42)
        n_units, n_periods = 20, 8
        units = np.repeat(np.arange(n_units), n_periods)
        periods = np.tile(np.arange(1, n_periods + 1), n_units)
        # Rank deficiency is induced by a DUPLICATED COVARIATE, not by dropping
        # treatment cells. The panel keeps a never-treated group so every
        # ATT(g, t) stays identified: a lost treatment cell now fails closed
        # (codex R8 P0), and it always meant the survivors were relabeled
        # contrasts -- which is not what this test is about. The subject here is
        # the coef_offset / dropped-column indexing in the bootstrap closure,
        # and a collinear covariate exercises exactly that on a design whose
        # estimands are sound.
        cohorts = rng.choice([0, 3, 5, 7], size=n_units)
        cohort_per_obs = cohorts[units]
        treated = (cohort_per_obs > 0) & (periods >= cohort_per_obs)
        tau = np.where(treated, 0.5 + 0.2 * (periods - cohort_per_obs), 0.0)
        y = 1.0 + 0.1 * periods + tau + 0.1 * rng.normal(size=len(units))
        xc = rng.normal(size=len(units))
        df = pd.DataFrame(
            {
                "unit": units,
                "time": periods,
                "cohort": cohort_per_obs,
                "y": y,
                "xc": xc,
                "xc_dup": xc,  # exactly collinear -> one covariate column dropped
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = WooldridgeDiD(method="ols", vcov_type="hc2_bm", n_bootstrap=50, seed=0).fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                exovar=["xc", "xc_dup"],
            )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        assert res.se > 0

    def test_get_params_includes_vcov_type(self):
        est = WooldridgeDiD(vcov_type="hc2_bm")
        params = est.get_params()
        assert params["vcov_type"] == "hc2_bm"
        # Round-trip via get_params → __init__
        est2 = WooldridgeDiD(**params)
        assert est2.vcov_type == "hc2_bm"

    def test_set_params_revalidates_vcov_type(self):
        est = WooldridgeDiD()
        with pytest.raises(ValueError, match="hc4"):
            est.set_params(vcov_type="hc4")

    def test_set_params_catches_method_vcov_interaction(self):
        est = WooldridgeDiD(method="ols", vcov_type="hc1")
        with pytest.raises(NotImplementedError):
            est.set_params(method="logit", vcov_type="hc2_bm")

    def test_set_params_is_atomic_on_validation_failure(self):
        """Per codex R5 P1: rejected set_params must leave the estimator
        unchanged so subsequent fit() runs on the validated configuration,
        not a half-mutated one. Without atomicity, a caller that catches
        the exception could later run e.g. a logit HC1 fit while
        ``self.vcov_type`` silently reads ``'hc2_bm'``."""
        est = WooldridgeDiD(method="ols", vcov_type="hc1")
        original_params = est.get_params()
        # Reject: method=logit + vcov_type=hc2_bm (interaction guard)
        with pytest.raises(NotImplementedError):
            est.set_params(method="logit", vcov_type="hc2_bm")
        # Estimator must be unchanged
        assert est.get_params() == original_params
        assert est.method == "ols"
        assert est.vcov_type == "hc1"
        assert est._vcov_type_explicit is False
        # Reject: unknown vcov_type. Try changing multiple params at once
        # to verify atomicity catches partial application.
        with pytest.raises(ValueError, match="hc4"):
            est.set_params(method="poisson", vcov_type="hc4")
        # method must NOT have changed to "poisson" — the validator rejected
        # the batch before any setattr() ran.
        assert est.method == "ols"
        assert est.vcov_type == "hc1"
        # Unknown parameter key: same atomicity guarantee.
        with pytest.raises(ValueError, match="bogus_param"):
            est.set_params(vcov_type="hc2_bm", bogus_param=42)
        assert est.vcov_type == "hc1"
        assert est._vcov_type_explicit is False

    def test_survey_design_clears_cluster_metadata(self):
        """Per codex R5 P2: under survey TSL the analytical sandwich (and
        its cluster_ids) is replaced — cluster_name / n_clusters should be
        ``None`` (the survey design's stratification lives in
        ``survey_metadata``), not a misleading echo of the default unit
        cluster."""
        from diff_diff.survey import SurveyDesign

        df = _make_vcov_panel()
        df["w"] = 1.0
        design = SurveyDesign(weights="w", weight_type="pweight")
        # OLS + survey + default hc1: the analytical fall-through would
        # have surfaced cluster_name='unit', n_clusters=N — but survey TSL
        # replaces that vcov, so the dataclass must report None.
        res = WooldridgeDiD(method="ols", vcov_type="hc1").fit(
            df,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="cohort",
            survey_design=design,
        )
        assert res.survey_metadata is not None
        assert res.cluster_name is None
        assert res.n_clusters is None

    def test_set_params_updates_vcov_type_explicit_flag(self):
        est = WooldridgeDiD(vcov_type="hc1")
        assert est._vcov_type_explicit is False
        est.set_params(vcov_type="hc2_bm")
        assert est._vcov_type_explicit is True
        est.set_params(vcov_type="hc1")
        assert est._vcov_type_explicit is False

    def test_results_carries_vcov_type(self):
        df = _make_vcov_panel()
        res = WooldridgeDiD(method="ols", vcov_type="hc2_bm").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert res.vcov_type == "hc2_bm"

    def test_results_carries_cluster_name_for_clustered_fit(self):
        df = _make_vcov_panel()
        res = WooldridgeDiD(method="ols", vcov_type="hc1").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert res.cluster_name == "unit"
        assert res.n_clusters is not None
        assert res.n_clusters > 0

    def test_explicit_user_cluster_preserved_under_hc1(self):
        df = _make_vcov_panel()
        # Synthetic state column with 4 levels — 10 units per state on the
        # 40-unit panel
        df["state"] = (df["unit"] // 10).astype(int)
        res = WooldridgeDiD(method="ols", vcov_type="hc1", cluster="state").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        assert res.cluster_name == "state"
        assert res.n_clusters == 4

    def test_fit_clone_idempotent_on_vcov_type(self):
        """fit, clone via get_params, refit — SE must be bit-equal."""
        df = _make_vcov_panel()
        est = WooldridgeDiD(method="ols", vcov_type="hc2_bm")
        res1 = est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        est2 = WooldridgeDiD(**est.get_params())
        res2 = est2.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert res1.se == pytest.approx(res2.se, abs=1e-14)
        assert res1.att == pytest.approx(res2.att, abs=1e-14)

    def test_bm_dof_nan_fails_closed(self, monkeypatch):
        """When ``_compute_cr2_bm_contrast_dof`` returns NaN, BOTH per-cell
        AND overall ATT inference fields (t_stat / p_value / conf_int) MUST
        be NaN — do NOT fall back to ``safe_inference(df=None)`` which
        silently uses normal-theory. Per ``feedback_bm_contrast_dof_fail_closed``.
        """
        df = _make_vcov_panel()
        import diff_diff.linalg as linalg_mod

        def _fake_dof(X, cluster_ids, bread, contrasts):
            return np.full(contrasts.shape[1], np.nan)

        monkeypatch.setattr(linalg_mod, "_compute_cr2_bm_contrast_dof", _fake_dof)
        res = WooldridgeDiD(method="ols", vcov_type="hc2_bm").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        # Overall: att + se preserved (sandwich is finite); inference NaN
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)
        assert np.isnan(res.t_stat)
        assert np.isnan(res.p_value)
        assert np.isnan(res.conf_int[0])
        assert np.isnan(res.conf_int[1])
        # Per-cell: same pattern (att + se preserved, inference NaN)
        for (g, t), eff in res.group_time_effects.items():
            assert np.isfinite(eff["att"]), f"cell ({g},{t}) att should be finite"
            assert np.isfinite(eff["se"]), f"cell ({g},{t}) se should be finite"
            assert np.isnan(eff["t_stat"]), f"cell ({g},{t}) t_stat should be NaN"
            assert np.isnan(eff["p_value"]), f"cell ({g},{t}) p_value should be NaN"
            assert np.isnan(eff["conf_int"][0]), f"cell ({g},{t}) conf_int[0] should be NaN"
            assert np.isnan(eff["conf_int"][1]), f"cell ({g},{t}) conf_int[1] should be NaN"

    def test_aggregate_group_under_hc2_bm_uses_bm_contrast_dof(self):
        """aggregate('group') under hc2_bm produces finite p-values using
        Bell-McCaffrey contrast DOFs; reverts to NaN under monkeypatch-
        induced fail-closed."""
        df = _make_vcov_panel()
        res = WooldridgeDiD(method="ols", vcov_type="hc2_bm").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        res.aggregate("group")
        assert res.group_effects is not None
        for g, eff in res.group_effects.items():
            assert np.isfinite(eff["att"])
            assert np.isfinite(eff["se"])
            assert np.isfinite(eff["t_stat"]), f"group {g} t_stat NaN — BM DOF threading regressed"
            assert np.isfinite(eff["p_value"])
            assert np.isfinite(eff["conf_int"][0])
            assert np.isfinite(eff["conf_int"][1])

    def test_aggregate_event_under_hc2_bm_uses_bm_contrast_dof(self):
        """aggregate('event') under hc2_bm produces finite p-values using
        Bell-McCaffrey contrast DOFs."""
        df = _make_vcov_panel()
        res = WooldridgeDiD(method="ols", vcov_type="hc2_bm").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        res.aggregate("event_study")
        assert res.event_study_effects is not None
        for k, eff in res.event_study_effects.items():
            assert np.isfinite(eff["att"])
            assert np.isfinite(eff["se"])
            assert np.isfinite(
                eff["t_stat"]
            ), f"event k={k} t_stat NaN — BM DOF threading regressed"
            assert np.isfinite(eff["p_value"])
            assert np.isfinite(eff["conf_int"][0])
            assert np.isfinite(eff["conf_int"][1])

    def test_aggregate_calendar_under_hc2_bm_uses_bm_contrast_dof(self):
        """aggregate('calendar') under hc2_bm produces finite p-values using
        Bell-McCaffrey contrast DOFs."""
        df = _make_vcov_panel()
        res = WooldridgeDiD(method="ols", vcov_type="hc2_bm").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        res.aggregate("calendar")
        assert res.calendar_effects is not None
        for t, eff in res.calendar_effects.items():
            assert np.isfinite(eff["att"])
            assert np.isfinite(eff["se"])
            assert np.isfinite(
                eff["t_stat"]
            ), f"calendar t={t} t_stat NaN — BM DOF threading regressed"
            assert np.isfinite(eff["p_value"])
            assert np.isfinite(eff["conf_int"][0])
            assert np.isfinite(eff["conf_int"][1])

    def test_hc2_bm_handles_rank_deficient_reduced_design(self):
        """hc2_bm must compute BM DOF on the REDUCED design (kept-column
        subspace) — operating on the unreduced full-dummy bread would
        LinAlgError and fail-close every inference field to NaN (codex R3 P1).
        Per-cell + aggregate inference on identified cells must remain finite.

        Rank deficiency comes from a DUPLICATED COVARIATE rather than from
        dropping late-cohort treatment cells. The original all-eventually-treated
        panel produced finite-but-WRONG ATTs (the survivors were relabeled
        cohort contrasts) and now fails closed (codex R8 P0); a collinear
        covariate reaches the same reduced-design code path on a panel whose
        estimands are sound."""
        rng = np.random.default_rng(42)
        n_units, n_periods = 20, 8
        units = np.repeat(np.arange(n_units), n_periods)
        periods = np.tile(np.arange(1, n_periods + 1), n_units)
        cohorts = rng.choice([0, 3, 5, 7], size=n_units)
        cohort_per_obs = cohorts[units]
        treated = (cohort_per_obs > 0) & (periods >= cohort_per_obs)
        tau = np.where(treated, 0.5 + 0.2 * (periods - cohort_per_obs), 0.0)
        y = 1.0 + 0.1 * periods + tau + 0.1 * rng.normal(size=len(units))
        xc = rng.normal(size=len(units))
        df = pd.DataFrame(
            {
                "unit": units,
                "time": periods,
                "cohort": cohort_per_obs,
                "y": y,
                "xc": xc,
                "xc_dup": xc,
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = WooldridgeDiD(method="ols", vcov_type="hc2_bm").fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                exovar=["xc", "xc_dup"],
            )
        # Per-cell inference: all identified cells finite (att + se + p +
        # CI). solve_ols already excluded the dropped cells from
        # group_time_effects, so every key here is identified.
        assert len(res.group_time_effects) > 0
        for k, eff in res.group_time_effects.items():
            assert np.isfinite(eff["att"]), f"({k}) att NaN"
            assert np.isfinite(eff["se"]), f"({k}) se NaN"
            assert np.isfinite(
                eff["t_stat"]
            ), f"({k}) t_stat NaN — BM DOF not threaded on reduced design"
            assert np.isfinite(eff["p_value"]), f"({k}) p_value NaN"
            assert np.isfinite(eff["conf_int"][0])
            assert np.isfinite(eff["conf_int"][1])
        # Overall ATT inference: finite end-to-end.
        assert np.isfinite(res.t_stat)
        assert np.isfinite(res.p_value)
        # All three aggregations (group/calendar/event) must produce finite
        # inference on identified contrasts under the reduced-design BM path.
        for agg_type in ("group", "calendar", "event_study"):
            res.aggregate(agg_type)
        assert res.event_study_effects is not None
        for k, eff in res.event_study_effects.items():
            assert np.isfinite(
                eff["t_stat"]
            ), f"event k={k} t_stat NaN — aggregate BM DOF on reduced design regressed"
            assert np.isfinite(eff["p_value"])
        assert res.group_effects is not None
        for g, eff in res.group_effects.items():
            assert np.isfinite(
                eff["t_stat"]
            ), f"group g={g} t_stat NaN — aggregate BM DOF on reduced design regressed"
            assert np.isfinite(eff["p_value"])
        assert res.calendar_effects is not None
        # Calendar entries with at least one identified treated cell should
        # have finite BM inference; entirely-pre-treatment calendar periods
        # are absent from calendar_effects (their cells aren't post-treatment).
        for t, eff in res.calendar_effects.items():
            assert np.isfinite(
                eff["t_stat"]
            ), f"calendar t={t} t_stat NaN — aggregate BM DOF on reduced design regressed"
            assert np.isfinite(eff["p_value"])

    def test_hc2_bm_handles_rank_deficient_with_unit_invariant_exovar(self):
        """Unit-invariant exovar covariate is collinear with unit FE under
        full-dummy: solve_ols drops it as rank-deficient. hc2_bm must
        compute BM DOF on the reduced design (P1 codex R3 regression)."""
        df = _make_vcov_panel(n_units=30, n_periods=6, seed=20260521)
        # Unit-invariant covariate: x = f(unit) only → collinear with unit FE
        df["x_unit"] = df["unit"].astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = WooldridgeDiD(method="ols", vcov_type="hc2_bm").fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                exovar=["x_unit"],
            )
        # Per-cell + overall inference finite on identified cells
        assert len(res.group_time_effects) > 0
        for k, eff in res.group_time_effects.items():
            assert np.isfinite(eff["att"]), f"({k}) att NaN"
            assert np.isfinite(eff["se"]), f"({k}) se NaN"
            assert np.isfinite(
                eff["t_stat"]
            ), f"({k}) t_stat NaN under rank-deficient exovar — BM DOF not threaded"
            assert np.isfinite(eff["p_value"])
        assert np.isfinite(res.t_stat)
        assert np.isfinite(res.p_value)
        # Group + calendar + event aggregates should all produce finite
        # inference under the reduced-design BM path.
        for agg_type in ("group", "calendar", "event_study"):
            res.aggregate(agg_type)
        for g, eff in (res.group_effects or {}).items():
            assert np.isfinite(eff["t_stat"]), f"group g={g} t_stat NaN under rank-deficient exovar"
        for t, eff in (res.calendar_effects or {}).items():
            assert np.isfinite(
                eff["t_stat"]
            ), f"calendar t={t} t_stat NaN under rank-deficient exovar"
        for k, eff in (res.event_study_effects or {}).items():
            assert np.isfinite(eff["t_stat"]), f"event k={k} t_stat NaN under rank-deficient exovar"

    def test_aggregate_under_hc2_bm_fail_closed_on_dof_helper_error(self, monkeypatch):
        """When _compute_cr2_bm_contrast_dof raises in aggregate(), the
        affected aggregate inference fields are NaN (fail-closed),
        att + se preserved."""
        df = _make_vcov_panel()
        res = WooldridgeDiD(method="ols", vcov_type="hc2_bm").fit(
            df, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
        # Patch the helper AFTER fit so that aggregate() retry fails.
        import diff_diff.linalg as linalg_mod

        def _raise(X, cluster_ids, bread, contrasts):
            raise ValueError("induced failure for fail-closed test")

        monkeypatch.setattr(linalg_mod, "_compute_cr2_bm_contrast_dof", _raise)
        with pytest.warns(UserWarning, match=r"could not compute Bell-McCaffrey"):
            res.aggregate("group")
        assert res.group_effects is not None
        for g, eff in res.group_effects.items():
            assert np.isfinite(eff["att"])
            assert np.isfinite(eff["se"])
            assert np.isnan(eff["t_stat"])
            assert np.isnan(eff["p_value"])
            assert np.isnan(eff["conf_int"][0])
            assert np.isnan(eff["conf_int"][1])


class TestOutcomeFitHint:
    """method='ols' outcome-fit hint: binary -> logit, count -> poisson.

    Per Wooldridge (2023), a matching nonlinear model is often the *more
    appropriate* specification for binary/count outcomes -- link-scale (not
    level) parallel trends. Where the nonlinear mean holds in the paper's
    Section 5 simulations, it is more precise in every design and much less
    biased in some (not all) of them. A different identifying assumption, so a recommended
    comparison, never a free efficiency upgrade or a canonical-link / validity
    requirement. See REGISTRY.md WooldridgeDiD "Nonlinear extensions".
    """

    # ---- detector unit tests ----
    @pytest.mark.parametrize(
        "values, expected",
        [
            ([0, 1, 1, 0, 1], "logit"),  # binary {0, 1}
            ([0.0, 1.0, 0.0], "logit"),  # binary as floats
            (pd.Series([True, False, True]), "logit"),  # bool dtype
            ([0, 1, 2, 3, 4], "poisson"),  # count
            ([1, 2, 3], "poisson"),  # count without zero
            ([0, 1, 2, 3], "poisson"),  # bounded-support integer routes to poisson too
            # ^ documented heuristic limit: a known-upper-bound (binomial-style)
            #   integer outcome is NOT separately distinguished from an unbounded
            #   count -- both take the poisson branch (Wooldridge 2023 Table 1).
            ([0.1, 0.5, 1.7, 2.3], None),  # continuous
            ([0.1, 0.4, 0.9], None),  # fractional in [0, 1]
            ([-1, 0, 1, 2], None),  # has a negative
            ([np.nan, np.nan], None),  # all non-finite
            ([1.0, 1.0, 1.0], None),  # constant / single value
            (pd.Series(["a", "b", "c"], dtype=object), None),  # non-numeric
        ],
    )
    def test_detector(self, values, expected):
        assert _suggest_nonlinear_method(values) == expected

    # ---- gate behavior ----
    def _binary_panel(self):
        df = _make_panel(seed=1)
        rng = np.random.default_rng(1)
        df["y"] = rng.integers(0, 2, len(df)).astype(float)
        return df

    def _count_panel(self):
        df = _make_panel(seed=2)
        rng = np.random.default_rng(2)
        df["y"] = rng.integers(0, 6, len(df)).astype(float)
        return df

    @staticmethod
    def _fit(df, **kwargs):
        return WooldridgeDiD(**kwargs).fit(df, "y", "unit", "time", "cohort")

    @staticmethod
    def _hint_msgs(rec):
        return [str(w.message) for w in rec if "matching nonlinear model" in str(w.message)]

    def test_ols_binary_warns_logit(self):
        df = self._binary_panel()
        with pytest.warns(UserWarning, match=r"method='logit'.*more appropriate"):
            res = self._fit(df, method="ols")
        assert np.isfinite(res.att)

    def test_ols_count_warns_poisson(self):
        df = self._count_panel()
        with pytest.warns(UserWarning, match=r"method='poisson'.*more appropriate"):
            self._fit(df, method="ols")

    def test_ols_continuous_silent(self):
        df = _make_panel(seed=3)  # default y is standard-normal continuous
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            self._fit(df, method="ols")
        assert not self._hint_msgs(rec)

    def test_logit_binary_no_hint(self):
        # The hint is OLS-only; a logit fit on binary data must not emit it.
        df = self._binary_panel()
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            self._fit(df, method="logit")
        assert not self._hint_msgs(rec)

    def test_hint_fires_with_cohort_trends(self):
        # Param-interaction smoke: hint still fires on the cohort_trends path.
        df = self._binary_panel()
        with pytest.warns(UserWarning, match=r"more appropriate"):
            self._fit(df, method="ols", cohort_trends=True)

    def test_suppression_via_filterwarnings(self):
        df = self._binary_panel()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            res = self._fit(df, method="ols")  # must not raise
        assert np.isfinite(res.att)

    def test_framing_paper_faithful(self):
        # Lock the paper-faithful framing (Wooldridge 2023: LPT vs IPT + the
        # Section 5 simulations). The nonlinear model is the *more appropriate*
        # specification for binary/count outcomes — it can reduce bias (in some
        # designs, not all), not only variance, and rests on a *different identifying assumption* (link-scale
        # vs level parallel trends): a recommended comparison, never an
        # unconditional efficiency upgrade and never a "violation" of OLS.
        df = self._binary_panel()
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            self._fit(df, method="ols")
        msgs = self._hint_msgs(rec)
        assert msgs
        text = msgs[0].lower()
        assert "more appropriate" in text  # appropriateness, not only efficiency
        assert "biased in some of them" in text  # two of the four designs, not all
        assert "less precise in every design" in text
        assert "simulations where the nonlinear mean holds" in text  # not in all simulations
        assert "assumption" in text  # a different identifying assumption
        assert "recommended comparison" in text  # a comparison, not a switch
        # Never frame OLS as wrong / a link requirement or an automatic upgrade.
        for forbidden in ("canonical", "violation", "required", "must use"):
            assert forbidden not in text

    def test_filter_sample_preserves_outcome_support(self):
        # Invariant behind full-column detection: _filter_sample selects the
        # control group via the design matrix, NOT by dropping rows, so the
        # full outcome column and the estimation sample always share the same
        # support -- the pre/post-filter detection distinction is therefore
        # moot. A future refactor that drops rows would surface here.
        df = self._count_panel()
        for cg in ("not_yet_treated", "never_treated"):
            sample = _filter_sample(df, "unit", "time", "cohort", cg, 0)
            assert sorted(sample["y"].unique()) == sorted(df["y"].unique())


class TestAbsorbedCovariateSnap:
    """Unit-constant exovar columns (and their cohort interactions, which are
    also unit-constant) are spanned by the unit FE on the within-transform
    path: they must snap to deterministic NaN with a cause warning
    (REGISTRY 'Absorbed FE')."""

    def test_unit_constant_exovar_snaps_with_cause_warning(self):
        rng = np.random.default_rng(5)
        n_units, n_periods = 60, 6
        units = np.repeat(np.arange(n_units), n_periods)
        t = np.tile(np.arange(n_periods), n_units)
        cohort = np.repeat(
            np.where(np.arange(n_units) % 3 == 0, 0, np.where(np.arange(n_units) % 3 == 1, 3, 4)),
            n_periods,
        )
        d = (cohort > 0) & (t >= cohort)
        y = 0.5 * d + rng.normal(size=len(units))
        df = pd.DataFrame({"unit": units, "time": t, "cohort": cohort, "y": y})
        df["xc"] = np.repeat(rng.normal(size=n_units), n_periods)

        with pytest.warns(UserWarning, match="collinear with the absorbed"):
            res = WooldridgeDiD(method="ols", vcov_type="hc1").fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                exovar=["xc"],
            )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)


class TestReferencePeriodNormalization:
    """Issue #724 and the edge cases the reference-period fix introduced.

    The ETWFE design omits the ``g-1`` cell as the reference (Wooldridge 2025,
    Eq. 6.1/6.4). The library previously emitted it and left generic QR rank
    detection to drop something arbitrary, which silently removed genuine
    post-treatment effects. Cross-implementation parity against Stata
    ``jwdid ... never`` lives in ``tests/test_etwfe_cs_stata_parity.py``; this
    class covers the edges that have no Stata counterpart.
    """

    @staticmethod
    def _panel(cohorts, times, n_per=20, seed=0, drop=None):
        """Balanced panel unless ``drop`` names ``(cohort, time)`` pairs to omit."""
        rng = np.random.default_rng(seed)
        drop = set(drop or ())
        rows = []
        uid = 0
        for g in cohorts:
            for _ in range(n_per):
                for t in times:
                    if (g, t) in drop:
                        continue
                    treated = g != 0 and t >= g
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "x1": rng.normal(),
                            "y": 0.3 * t + (1.0 if treated else 0.0) + rng.normal(0, 0.2),
                        }
                    )
                uid += 1
        return pd.DataFrame(rows)

    def test_gapped_cohort_keeps_every_post_cell(self):
        """A cohort unobserved at the panel-wide latest pre-period.

        A panel-wide reference rule would omit an all-zero column here, leaving
        the collinearity intact and reproducing #724. The per-cohort rule uses
        that cohort's own support instead.
        """
        df = self._panel([0, 4], [1, 2, 3, 4, 5], drop={(4, 3)})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = WooldridgeDiD(method="ols", control_group="never_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        post = {k for k in res.group_time_effects if k[1] >= k[0]}
        assert post == {(4, 4), (4, 5)}
        assert [w for w in caught if "Rank-deficient" in str(w.message)] == []

    def test_unobserved_pairs_are_skipped_and_reported(self):
        """Identically-zero columns are not emitted, and the skip is not silent."""
        df = self._panel([0, 4], [1, 2, 3, 4, 5], drop={(4, 3)})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            WooldridgeDiD(method="ols", control_group="never_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        skipped = [w for w in caught if "no observations" in str(w.message)]
        assert len(skipped) == 1
        assert "(4, 3)" in str(skipped[0].message)

    def test_skip_warning_respects_rank_deficient_action_silent(self):
        """``silent`` is a documented, supported value; the new notice must not
        become an unsuppressible replacement for the rank warning it removes."""
        df = self._panel([0, 4], [1, 2, 3, 4, 5], drop={(4, 3)})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            WooldridgeDiD(
                method="ols", control_group="never_treated", rank_deficient_action="silent"
            ).fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")
        assert [w for w in caught if "no observations" in str(w.message)] == []

    def test_cohort_without_a_reference_is_excluded_not_silently_rebaselined(self):
        """The P0 guard.

        A cohort with no period before ``g - anticipation`` is unidentified.
        Dropping only its COLUMNS leaves its rows in the omitted baseline, so its
        treatment effect loads onto the time FE and biases the cohorts that ARE
        identified. The estimates must therefore match a fit where that cohort
        was removed by hand -- asserting only the warning would not catch this.
        """
        df = self._panel([0, 3, 5], [1, 2, 3, 4, 5, 6])
        kw = dict(outcome="y", unit="unit", time="time", first_treat="cohort")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            auto = WooldridgeDiD(method="ols", control_group="never_treated", anticipation=2).fit(
                df, **kw
            )
        excluded = [w for w in caught if "unidentified under the ETWFE" in str(w.message)]
        assert len(excluded) == 1, "the excluded cohort must be named"
        assert "3" in str(excluded[0].message)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            manual = WooldridgeDiD(method="ols", control_group="never_treated", anticipation=2).fit(
                df[df["cohort"] != 3].copy(), **kw
            )

        shared = set(auto.group_time_effects) & set(manual.group_time_effects)
        assert shared, "no cells survived to compare"
        for key in shared:
            np.testing.assert_allclose(
                auto.group_time_effects[key]["att"],
                manual.group_time_effects[key]["att"],
                rtol=0,
                atol=1e-12,
                err_msg=f"ATT{key} differs from an explicit-exclusion fit -- "
                "the excluded cohort's rows are still in the baseline",
            )

    def test_excluding_every_comparison_fails_closed(self):
        """Exclusion can cascade. On an all-treated ``{1, 3}`` panel, removing
        cohort 1 leaves cohort 3 alone with its cells collinear with the time FE
        -- which previously produced an all-NaN fit and no error at all.
        """
        df = self._panel([1, 3], [1, 2, 3, 4])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="no comparison observations remain"):
                WooldridgeDiD(method="ols", control_group="not_yet_treated").fit(
                    df, outcome="y", unit="unit", time="time", first_treat="cohort"
                )

    def test_no_post_treatment_cell_fails_closed(self):
        """A cohort observed only BEFORE its own treatment start has no
        estimable ATT, and the fit must say so rather than return NaN.

        This is the case the old ``X_int.shape[1] == 0`` guard could not see.
        On ``never_treated`` + OLS, ``include_pre`` also emits placebo
        (``t < g``) columns, so the design is NON-empty even when not one
        post-treatment cell survives -- the fit returned placebo coefficients
        with ``overall_att = NaN``. The first half of this test pins that
        mechanism (columns exist, no post cell among them) so the guard cannot
        be weakened back to a column count without failing here.
        """
        df = self._panel([0, 4], [1, 2, 3, 4], drop=[(4, 3), (4, 4)])

        X_int, _, gt_keys, _ = _build_interaction_matrix(
            df, cohort="cohort", time="time", anticipation=0, control_group="never_treated"
        )
        assert X_int.shape[1] > 0, "design is empty -- test no longer exercises the guard"
        assert [(g, t) for g, t in gt_keys if t >= g] == []

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="No estimable post-treatment cells"):
                WooldridgeDiD(method="ols", control_group="never_treated").fit(
                    df, outcome="y", unit="unit", time="time", first_treat="cohort"
                )

    def test_not_yet_treated_is_also_fixed(self):
        """#724 was NOT confined to never_treated: any cohort whose cell block
        spans its own cohort dummy hits it, which anticipation makes reachable
        on the default path."""
        df = self._panel([0, 3, 5], [1, 2, 3, 4, 5, 6])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = WooldridgeDiD(method="ols", control_group="not_yet_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert [w for w in caught if "Rank-deficient" in str(w.message)] == []
        assert {k for k in res.group_time_effects if k[1] >= k[0]}

    @pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
    def test_covariate_path_keeps_every_cell(self, control_group):
        """The cell x covariate block is built from the interaction columns, so
        the reference omission propagates into it; nothing may be rank-dropped."""
        df = self._panel([0, 3, 5], [1, 2, 3, 4, 5, 6])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = WooldridgeDiD(method="ols", control_group=control_group).fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort", exovar=["x1"]
            )
        assert [w for w in caught if "Rank-deficient" in str(w.message)] == []
        assert {k for k in res.group_time_effects if k[1] >= k[0]}

    @pytest.mark.parametrize("method", ["logit", "poisson"])
    def test_nonlinear_methods_unaffected(self, method):
        """The builder runs before method dispatch, so logit/Poisson see the
        same changes. They restrict to post-treatment cells, so rule 1 is
        unreachable there -- this pins that they still fit cleanly."""
        df = self._panel([0, 3, 5], [1, 2, 3, 4, 5, 6])
        if method == "logit":  # with noise, so that no cohort is all 0 before treatment
            noisy = df["y"] + np.random.default_rng(0).normal(0, 3, len(df))
            df["y"] = (noisy > noisy.median()).astype(int)
        else:
            df["y"] = df["y"].abs()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(method=method, control_group="never_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert {k for k in res.group_time_effects if k[1] >= k[0]}

    def test_zero_weight_reference_cell_does_not_lose_a_post_cell(self):
        """Survey weights scale the design by ``sqrt(w)``, so a reference cell
        whose rows all carry zero ``pweight`` is absent from the EFFECTIVE
        regression even though its rows are in the frame. Choosing the reference
        from raw presence therefore omitted nothing, the cohort's block again
        spanned the absorbed cohort dummy, and QR dropped a real post cell --
        returning a finite `overall_att` from an incomplete cell set, silently
        under the supported ``rank_deficient_action="silent"``.
        """
        from diff_diff import SurveyDesign

        rng = np.random.default_rng(1)
        rows = []
        uid = 0
        for g in (0, 4):
            for _ in range(25):
                for t in range(1, 6):
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            # cohort 4's natural reference (4, 3) carries no weight
                            "w": 0.0 if (g == 4 and t == 3) else 1.0,
                            "y": 0.3 * t + (1.0 if (g and t >= g) else 0.0) + rng.normal(0, 0.2),
                        }
                    )
                uid += 1
        df = pd.DataFrame(rows)

        for action in ("warn", "silent"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = WooldridgeDiD(
                    method="ols", control_group="never_treated", rank_deficient_action=action
                ).fit(
                    df,
                    outcome="y",
                    unit="unit",
                    time="time",
                    first_treat="cohort",
                    survey_design=SurveyDesign(weights="w"),
                )
            post = {k for k in res.group_time_effects if k[1] >= k[0]}
            assert post == {(4, 4), (4, 5)}, f"{action}: lost a post cell, got {sorted(post)}"
            assert [w for w in caught if "Rank-deficient" in str(w.message)] == []

    def test_excluded_cohort_leaves_no_stale_derived_state(self):
        """``groups`` is read by covariate construction, fit dispatch, results
        metadata and aggregation counts. Left stale after an exclusion it
        reports a phantom zero-member cohort and emits an all-zero
        ``D{g}_x_{cov}`` column, which fails outright under
        ``rank_deficient_action="error"``.
        """
        rng = np.random.default_rng(0)
        rows = []
        uid = 0
        for g in (0, 3, 5):
            for _ in range(20):
                for t in range(1, 7):
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "x1": rng.normal(),
                            "y": 0.3 * t + (1.0 if (g and t >= g) else 0.0) + rng.normal(0, 0.2),
                        }
                    )
                uid += 1
        df = pd.DataFrame(rows)
        kw = dict(outcome="y", unit="unit", time="time", first_treat="cohort")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(method="ols", control_group="never_treated", anticipation=2).fit(
                df, **kw
            )
        assert 3 not in res.groups, "excluded cohort still advertised in results.groups"
        assert set(res.groups) == {k[0] for k in res.group_time_effects}
        counts = getattr(res, "_n_g_per_cohort", {})
        assert 3 not in counts, f"phantom zero-member cohort in {counts}"

        # The strict path must fit rather than trip on an artificial column.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            strict = WooldridgeDiD(
                method="ols",
                control_group="never_treated",
                anticipation=2,
                rank_deficient_action="error",
            ).fit(df, exovar=["x1"], **kw)
        assert {k for k in strict.group_time_effects if k[1] >= k[0]}


class TestOverallAttFailsClosed:
    """A successful fit reports a finite overall ATT, or raises saying why not.

    Three distinct paths used to return a result object with
    ``overall_att = overall_se = NaN`` and no error, which reads as a completed
    estimate. Two of them (rank reduction, the anticipation window) are only
    visible AFTER the solve, so the build-time cell guard cannot see them --
    hence the separate last-line-of-defence check. Surfaced by codex R2 (M1);
    both post-solve cases were verified PRE-EXISTING against the pre-PR base
    commit before being fixed here (ledger row M-124).
    """

    @staticmethod
    def _unbalanced(support, n_per=15, seed=0):
        """``{cohort: [observed times]}`` -> panel. ``0`` is never-treated."""
        rng = np.random.default_rng(seed)
        rows = []
        uid = 0
        for g, times in support.items():
            for _ in range(n_per):
                for t in times:
                    rows.append(
                        {"unit": uid, "time": t, "cohort": g, "y": 0.3 * t + rng.normal(0, 0.2)}
                    )
                uid += 1
        return pd.DataFrame(rows)

    def test_all_post_columns_rank_dropped_fails_closed(self):
        """One treated cohort, no never-treated group: every post cell equals a
        time indicator, so QR drops them all and nothing is left to average.

        The upstream ``has_untreated`` guard passes here because it counts this
        cohort's OWN pre-treatment rows as comparison observations -- which is
        precisely why the check has to also run after the solve.

        Still fails closed, but now with a DIFFERENT and more accurate message.
        Periods 3 and 4 have no untreated unit, so support filtering removes
        them; cohort 3 then has no observation at or after its own treatment
        start, so there is nothing to estimate. The old rank-reduction path is
        no longer reached.
        """
        df = self._unbalanced({3: [1, 2, 3, 4]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="No estimable post-treatment cells found"):
                WooldridgeDiD(method="ols", control_group="not_yet_treated").fit(
                    df, outcome="y", unit="unit", time="time", first_treat="cohort"
                )

    def test_two_cohorts_without_same_period_controls_fail_closed(self):
        """Cohort COUNT is not a proxy for comparison support.

        Two treated cohorts survive identification here -- so any guard keyed on
        "fewer than 2 cohorts" passes -- yet neither post cell has a usable
        same-period comparison and both are dropped as collinear. Regression
        gate for exactly that substitution.
        """
        df = self._unbalanced({3: [1, 2, 3], 5: [3, 4, 5]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="not identified and were removed"):
                WooldridgeDiD(method="ols", control_group="not_yet_treated").fit(
                    df, outcome="y", unit="unit", time="time", first_treat="cohort"
                )

    def test_only_anticipation_window_cells_fails_closed(self):
        """Cells inside the anticipation window are ESTIMATED (t >= g - k) but
        excluded from the overall ATT (t >= g), so a cohort never observed once
        actually treated yields cells and a NaN headline.

        This is the gap the build-time guard cannot close: its notion of a
        treatment cell is deliberately the wider one, so the two checks are not
        redundant. The first half pins that the fit really does produce cells,
        so the test cannot pass for the trivial reason of an empty design.
        """
        df = self._unbalanced({0: [1, 2, 3, 4, 5, 6], 5: [1, 2, 3, 4]})

        _, _, gt_keys, _ = _build_interaction_matrix(
            df, cohort="cohort", time="time", anticipation=2, control_group="never_treated"
        )
        assert [(g, t) for g, t in gt_keys if t >= g - 2] != [], "no treatment cell was emitted"
        assert [(g, t) for g, t in gt_keys if t >= g] == []

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="No cohort-time cell contributes"):
                WooldridgeDiD(method="ols", control_group="never_treated", anticipation=2).fit(
                    df, outcome="y", unit="unit", time="time", first_treat="cohort"
                )

    def test_valid_fit_is_unaffected(self):
        """The guard must not fire on an ordinary identified design."""
        df = self._unbalanced({0: [1, 2, 3, 4], 3: [1, 2, 3, 4]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(method="ols", control_group="never_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)


class TestInvalidWeightsCannotHideBehindExclusion:
    """Invalid survey weights must be REJECTED, never silently reshape the sample.

    Cell support is decided from RAW weights (a zero-weight cell is absent from
    the effective regression), and an unsupported reference period excludes the
    cohort's rows. So an invalid weight confined to those rows used to be
    consumed by the support logic and then never reach ``SurveyDesign.resolve``:
    the fit dropped the cohort, returned a confident finite ``overall_att``, and
    warned that the cohort "has no pre-treatment period" -- when in truth its
    pre-periods were merely poisoned. Measured before the fix: all three invalid
    values below produced overall_att = 0.021416714008590323.

    Surfaced by codex R3 (M1); introduced by this PR's weight-aware support, so
    it is gated here rather than tracked. `validate_raw_weights` is shared with
    survey.py so both paths raise identically.
    """

    @staticmethod
    def _poisoned(bad, cohorts=(0, 3, 4), poisoned_cohort=4, n_per=12, seed=0):
        """Panel whose bad weights sit ONLY in ``poisoned_cohort``'s pre-periods."""
        rng = np.random.default_rng(seed)
        rows = []
        uid = 0
        for g in cohorts:
            for _ in range(n_per):
                for t in (1, 2, 3, 4):
                    w = bad if (g == poisoned_cohort and t < poisoned_cohort) else 1.0
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "w": w,
                            "y": float(rng.integers(0, 2)),
                        }
                    )
                uid += 1
        return pd.DataFrame(rows)

    @pytest.mark.parametrize(
        "bad,message",
        [
            (np.nan, "Weights contain NaN values"),
            (-1.0, "Weights must be non-negative"),
            (-np.inf, "Weights contain Inf values"),
            (np.inf, "Weights contain Inf values"),
        ],
    )
    @pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
    def test_invalid_weights_raise_instead_of_excluding_the_cohort(
        self, bad, message, control_group, method
    ):
        from diff_diff.survey import SurveyDesign

        df = self._poisoned(bad)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match=message):
                WooldridgeDiD(method=method, control_group=control_group).fit(
                    df,
                    outcome="y",
                    unit="unit",
                    time="time",
                    first_treat="cohort",
                    survey_design=SurveyDesign(weights="w"),
                )

    def test_rejection_precedes_any_exclusion_warning(self):
        """The error must arrive INSTEAD of the misleading exclusion warning,
        not after it -- a user who sees only the warning would conclude their
        panel lacks pre-periods and 'fix' the wrong thing."""
        from diff_diff.survey import SurveyDesign

        df = self._poisoned(np.nan)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="Weights contain NaN values"):
                WooldridgeDiD(method="ols", control_group="never_treated").fit(
                    df,
                    outcome="y",
                    unit="unit",
                    time="time",
                    first_treat="cohort",
                    survey_design=SurveyDesign(weights="w"),
                )
        assert [w for w in caught if "no pre-treatment period" in str(w.message)] == []

    def test_valid_weights_still_fit(self):
        """The guard must not reject a legitimate weighted design."""
        from diff_diff.survey import SurveyDesign

        df = self._poisoned(1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(method="ols", control_group="never_treated").fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=SurveyDesign(weights="w"),
            )
        assert np.isfinite(res.att)
        assert set(res.groups) == {3, 4}, "no cohort should be excluded on valid weights"

    def test_zero_weights_still_shape_support_without_excluding(self):
        """Zero is VALID and keeps its support semantics -- the guard must not
        over-reject.

        Zeroing the LATEST pre-period moves the reference to the next supported
        one rather than eliminating it, so the cohort stays identified and the
        fit proceeds. This is the weight-aware support this PR added, exercised
        without tripping the survey-exclusion refusal below.
        """
        from diff_diff.survey import SurveyDesign

        rng = np.random.default_rng(0)
        rows = []
        uid = 0
        for g in (0, 4):
            for _ in range(12):
                for t in (1, 2, 3, 4):
                    # cohort 4's latest pre-period (t=3) carries zero weight ->
                    # reference falls back to t=2, cohort remains identified.
                    w = 0.0 if (g == 4 and t == 3) else 1.0
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "w": w,
                            "y": 0.3 * t + rng.normal(0, 0.2),
                        }
                    )
                uid += 1
        df = pd.DataFrame(rows)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = WooldridgeDiD(method="ols", control_group="never_treated").fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=SurveyDesign(weights="w"),
            )
        assert np.isfinite(res.att)
        assert (4, 3) not in res.group_time_effects, "zero-weight cell should be unsupported"
        assert [w for w in caught if "no pre-treatment period" in str(w.message)] == []

    def test_filtered_out_categorical_units_are_not_zero_weight_units(self):
        """A categorical unit column keeps the units that were filtered out. pandas 2
        sums them to 0, which must not count as a unit with zero weight (#1291)."""
        from diff_diff.survey import SurveyDesign

        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "unit": np.repeat(np.arange(24), 4),
                "time": np.tile([1, 2, 3, 4], 24),
                "cohort": np.repeat([0, 4], 48),
                "w": 1.0,
            }
        )
        df["y"] = 0.3 * df["time"] + rng.normal(0, 0.2, len(df))
        df.loc[0, "w"] = 0.0  # one zero-weight row; its unit keeps a positive total

        def fit(unit):
            return WooldridgeDiD(method="ols").fit(
                df.assign(unit=unit).query("unit != 23"),
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=SurveyDesign(weights="w"),
            )

        by_int = fit(df["unit"])
        by_category = fit(df["unit"].astype("category"))
        assert np.isfinite(by_int.att)
        assert by_category.att == pytest.approx(by_int.att, rel=1e-12)
        assert by_category.se == pytest.approx(by_int.se, rel=1e-12)

    @pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
    def test_survey_plus_unidentified_cohort_is_refused(self, method):
        """Excluding a cohort under a survey design is DOMAIN estimation, and
        this path does not implement it -- so it is refused, not approximated.

        Deleting the rows also deletes their PSUs/strata from the TSL meat and
        from ``df_survey = n_PSU - n_strata``. Measured before this refusal on a
        two-stratum panel: the fit returned a finite SE with ``df_survey = 14``
        against a full-design 22, i.e. variance from a design the user never
        specified. Applies to ALL THREE methods -- the earlier zero-weight guard
        caught only zero-weight units, and every unit here carries POSITIVE
        weight. Codex R5.
        """
        from diff_diff.survey import SurveyDesign

        rng = np.random.default_rng(3)
        rows = []
        uid = 0
        # cohort 4 observed only at t=3,4; with anticipation=1 it needs t < 3.
        for g, times in ((0, [1, 2, 3, 4]), (3, [1, 2, 3, 4]), (4, [3, 4])):
            for k in range(8):
                stratum = f"s{k % 2}"
                for t in times:
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "stratum": stratum,
                            "psu": f"{stratum}_g{g}_p{k}",
                            "w": 1.0 + 0.1 * (uid % 3),
                            "y": float(rng.integers(0, 2)),
                        }
                    )
                uid += 1
        df = pd.DataFrame(rows)
        assert (df.groupby("unit")["w"].sum() > 0).all(), "fixture must have no zero-weight unit"

        sd = SurveyDesign(weights="w", strata="stratum", psu="psu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(NotImplementedError, match="not supported"):
                WooldridgeDiD(method=method, control_group="never_treated", anticipation=1).fit(
                    df,
                    outcome="y",
                    unit="unit",
                    time="time",
                    first_treat="cohort",
                    survey_design=sd,
                )

    @pytest.mark.parametrize(
        "field,mutate,message",
        [
            (
                "psu",
                lambda d: d.assign(psu=np.where(d["cohort"] == 4, None, d["psu"])),
                "PSU column",
            ),
            (
                "strata",
                lambda d: d.assign(stratum=np.where(d["cohort"] == 4, None, d["stratum"])),
                "[Ss]trat",
            ),
        ],
    )
    def test_invalid_survey_structure_cannot_hide_in_an_excluded_cohort(
        self, field, mutate, message
    ):
        """Structural survey metadata is validated on the PRE-exclusion sample.

        Weight validation alone was not enough: missing strata/PSU values, PSU
        reuse and invalid FPC were all still checked inside
        ``SurveyDesign.resolve()``, which ran after the rows were deleted. So
        invalid metadata confined to the excluded cohort vanished and the fit
        returned finite inference. Resolving the whole design up front fixes the
        class, not the instance -- and preserves the SPECIFIC error rather than
        a generic refusal. Codex R5.
        """
        from diff_diff.survey import SurveyDesign

        rng = np.random.default_rng(3)
        rows = []
        uid = 0
        for g, times in ((0, [1, 2, 3, 4]), (3, [1, 2, 3, 4]), (4, [3, 4])):
            for k in range(8):
                stratum = f"s{k % 2}"
                for t in times:
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "stratum": stratum,
                            "psu": f"{stratum}_g{g}_p{k}",
                            "w": 1.0,
                            "y": 0.3 * t + rng.normal(0, 0.2),
                        }
                    )
                uid += 1
        df = mutate(pd.DataFrame(rows))

        sd = SurveyDesign(weights="w", strata="stratum", psu="psu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match=message):
                WooldridgeDiD(method="ols", control_group="never_treated", anticipation=1).fit(
                    df,
                    outcome="y",
                    unit="unit",
                    time="time",
                    first_treat="cohort",
                    survey_design=sd,
                )

    @pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
    def test_fractional_fweight_is_rejected_before_exclusion(self, control_group):
        """Every documented weight-TYPE rule must also run before exclusion.

        `fweight` must be a non-negative integer. That check originally lived
        only in ``SurveyDesign.resolve()``, i.e. AFTER support-based exclusion --
        so a cohort whose reference periods carry zero weight (excluded) and
        whose remaining rows carry a fractional fweight slipped through and the
        fit returned finite estimates on the reduced sample. Codex R4.
        """
        from diff_diff.survey import SurveyDesign

        rng = np.random.default_rng(0)
        rows = []
        uid = 0
        for g in (0, 3, 4):
            for _ in range(12):
                for t in (1, 2, 3, 4):
                    # cohort 4: zero-weight pre-periods (kills its reference, so
                    # exclusion would fire) + a FRACTIONAL fweight after.
                    w = (0.0 if t < 4 else 0.5) if g == 4 else 2.0
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "w": w,
                            "y": 0.3 * t + rng.normal(0, 0.2),
                        }
                    )
                uid += 1
        df = pd.DataFrame(rows)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="must be non-negative integers"):
                WooldridgeDiD(method="ols", control_group=control_group).fit(
                    df,
                    outcome="y",
                    unit="unit",
                    time="time",
                    first_treat="cohort",
                    survey_design=SurveyDesign(weights="w", weight_type="fweight"),
                )
        assert [w for w in caught if "no pre-treatment period" in str(w.message)] == []

    def test_zero_weight_units_cannot_be_deleted_by_cohort_exclusion(self):
        """A zero-weight UNIT must be rejected even when exclusion would remove it.

        The library rejects zero-weight units rather than estimating around them
        (`test_ols_survey_zero_weight_unit_rejected`); genuine domain estimation
        is `SurveyDesign.subpopulation`, which this within-transform path does
        not implement. That guard ran only just before the within-transform, so
        unidentified-cohort exclusion could delete the offending rows first: a
        subpopulation-style fit whose zero-weight units made up a whole
        unidentified cohort silently degraded to naive subsetting and reported a
        survey df computed from a design missing entire PSUs (measured: 22 ->
        14, with a misleading "no pre-treatment period" warning) instead of
        raising. Codex R4.
        """
        from diff_diff.survey import SurveyDesign

        rng = np.random.default_rng(7)
        rows = []
        uid = 0
        for g in (0, 3, 4):
            for k in range(8):
                stratum = f"s{k % 2}"
                for t in (1, 2, 3, 4):
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "stratum": stratum,
                            "psu": f"{stratum}_g{g}_p{k}",
                            "w": 1.0,
                            "y": 0.3 * t + rng.normal(0, 0.2),
                        }
                    )
                uid += 1
        df = pd.DataFrame(rows)
        sd = SurveyDesign(weights="w", strata="stratum", psu="psu")
        sub_design, sub_data = sd.subpopulation(df, (df["cohort"] != 4).to_numpy())

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="Survey weights sum to zero for unit"):
                WooldridgeDiD(method="ols", control_group="never_treated").fit(
                    sub_data,
                    outcome="y",
                    unit="unit",
                    time="time",
                    first_treat="cohort",
                    survey_design=sub_design,
                )
        assert [w for w in caught if "no pre-treatment period" in str(w.message)] == []


class TestRankDeficientActionHonoredOnSkippedCells:
    """`rank_deficient_action` must mean the same thing after the skip rewrite.

    Pre-3.9, an unobserved (g, t) reached the design as an identically-zero
    column and QR dropped it, so ``"error"`` FAILED CLOSED. This branch skips
    those cells earlier -- better behavior, but the first version gated only on
    ``!= "silent"``, collapsing ``"warn"`` and ``"error"`` into a warning and
    silently downgrading a caller's explicit fail-closed request. Measured on a
    cohort-4-gapped panel: base RAISED under ``"error"``; the skip returned
    att=0.009034 with only a warning. Codex R6.
    """

    @staticmethod
    def _gapped():
        rng = np.random.default_rng(0)
        rows = []
        uid = 0
        for g, times in ((0, [1, 2, 3, 4]), (4, [1, 2, 4])):  # cohort 4 unobserved at t=3
            for _ in range(12):
                for t in times:
                    rows.append(
                        {"unit": uid, "time": t, "cohort": g, "y": 0.3 * t + rng.normal(0, 0.2)}
                    )
                uid += 1
        return pd.DataFrame(rows)

    def test_error_raises_naming_the_skipped_pair(self):
        with pytest.raises(ValueError, match=r"Skipped 1 cohort-time cell\(s\).*\(4, 3\)"):
            WooldridgeDiD(
                method="ols", control_group="never_treated", rank_deficient_action="error"
            ).fit(self._gapped(), outcome="y", unit="unit", time="time", first_treat="cohort")

    def test_warn_still_fits_and_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = WooldridgeDiD(
                method="ols", control_group="never_treated", rank_deficient_action="warn"
            ).fit(self._gapped(), outcome="y", unit="unit", time="time", first_treat="cohort")
        assert np.isfinite(res.att)
        assert [w for w in caught if "Skipped 1 cohort-time" in str(w.message)] != []

    def test_silent_fits_without_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = WooldridgeDiD(
                method="ols", control_group="never_treated", rank_deficient_action="silent"
            ).fit(self._gapped(), outcome="y", unit="unit", time="time", first_treat="cohort")
        assert np.isfinite(res.att)
        assert [w for w in caught if "Skipped" in str(w.message)] == []

    @staticmethod
    def _gapped_post():
        """Cohort 4 unobserved at t=5, a POST-treatment cell.

        ``_gapped()``'s hole is at t=3, which is PRE-treatment for cohort 4 and
        so is only ever emitted on the ``never_treated`` + OLS path
        (``include_pre``). The nonlinear paths emit post cells only, so the gate
        has to be exercised there with a gapped POST cell or the test passes
        vacuously.
        """
        rng = np.random.default_rng(0)
        rows = []
        uid = 0
        for g, times in ((0, [1, 2, 3, 4, 5]), (4, [1, 2, 4])):
            for _ in range(12):
                for t in times:
                    rows.append(
                        {"unit": uid, "time": t, "cohort": g, "y": 0.3 * t + rng.normal(0, 0.2)}
                    )
                uid += 1
        return pd.DataFrame(rows)

    @pytest.mark.parametrize("method", ["logit", "poisson"])
    def test_error_is_honored_on_the_nonlinear_paths_too(self, method):
        """The builder runs before method dispatch, so all three share the gate."""
        df = self._gapped_post()
        df["y"] = (df["y"] > df["y"].median()).astype(float)
        with pytest.raises(ValueError, match=r"Skipped 1 cohort-time cell\(s\).*\(4, 5\)"):
            WooldridgeDiD(
                method=method, control_group="never_treated", rank_deficient_action="error"
            ).fit(df, outcome="y", unit="unit", time="time", first_treat="cohort")


class TestWithinCohortSupportConnectivity:
    """Per-period support does not imply identification -- connectivity does.

    A cohort can have positive-weight observations in every period while its
    UNITS split into groups with disjoint observation windows. Identification
    runs through the unit fixed effects, so a group whose periods are all
    treatment cells contributes columns that sum to its own unit indicators:
    rank-deficient, and QR drops one -- possibly a genuine post-treatment
    effect, leaving `overall_att` an average over an incomplete cell set. That
    is issue #724's failure mode reached through unit support instead of the
    reference period. Codex R7.
    """

    @staticmethod
    def _split_support():
        """Cohort 4: half the units observe {2,4}, the other half {1,5}.

        Aggregate support covers 1,2,4,5 so ref=2 and cells 1,4,5 are emitted,
        but {1,5} is a closed component: both its periods are cells.
        """
        rng = np.random.default_rng(11)
        rows = []
        uid = 0
        for _ in range(15):
            for t in (1, 2, 3, 4, 5):
                rows.append(
                    {"unit": uid, "time": t, "cohort": 0, "y": 0.3 * t + rng.normal(0, 0.2)}
                )
            uid += 1
        for times in ((2, 4), (1, 5)):
            for _ in range(10):
                for t in times:
                    rows.append(
                        {"unit": uid, "time": t, "cohort": 4, "y": 0.3 * t + 1 + rng.normal(0, 0.2)}
                    )
                uid += 1
        return pd.DataFrame(rows)

    def test_disconnected_component_fails_closed(self):
        """Measured before the check: `g4_t5` was dropped by QR and the fit
        returned overall_att=0.0589 from the single surviving post cell."""
        with pytest.raises(ValueError, match="observed but NOT identified"):
            WooldridgeDiD(method="ols", control_group="never_treated").fit(
                self._split_support(), outcome="y", unit="unit", time="time", first_treat="cohort"
            )

    def test_the_builder_names_the_unidentified_cells(self):
        """The diagnostic must name the closed component's cells (1 and 5), not
        the connected ones -- otherwise the error cannot guide a fix."""
        df = self._split_support()
        _, _, _, diag = _build_interaction_matrix(
            df,
            cohort="cohort",
            time="time",
            anticipation=0,
            control_group="never_treated",
            method="ols",
            unit="unit",
        )
        assert sorted(t for _, t in diag.disconnected) == [1, 5]

    def test_connected_unbalanced_panel_is_not_flagged(self):
        """Guards against a false positive that would reject legitimate data:
        an unbalanced cohort whose units still share a period stays connected,
        so it must fit normally."""
        rng = np.random.default_rng(5)
        rows = []
        uid = 0
        for _ in range(15):
            for t in (1, 2, 3, 4, 5):
                rows.append(
                    {"unit": uid, "time": t, "cohort": 0, "y": 0.3 * t + rng.normal(0, 0.2)}
                )
            uid += 1
        # Both subsets observe t=2, so the cohort graph is one component.
        for times in ((2, 3, 4), (1, 2, 5)):
            for _ in range(10):
                for t in times:
                    rows.append(
                        {"unit": uid, "time": t, "cohort": 4, "y": 0.3 * t + 1 + rng.normal(0, 0.2)}
                    )
                uid += 1
        df = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(method="ols", control_group="never_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert np.isfinite(res.att)
        assert (4, 5) in res.group_time_effects

    @pytest.mark.parametrize("method", ["logit", "poisson"])
    def test_nonlinear_paths_are_not_subject_to_the_unit_fe_condition(self, method):
        """The connectivity condition is collinearity with ABSORBED UNIT FEs.

        Only the OLS path within-transforms unit fixed effects away.
        logit/Poisson use explicit cohort + time dummies, so nothing absorbs a
        component's cell block and the design is full rank. Applying the check
        there rejected valid fits (codex R9). Same split-support panel the OLS
        test refuses -- here it must estimate.
        """
        rng = np.random.default_rng(3)
        rows = []
        uid = 0
        for _ in range(20):
            for t in (1, 2, 4, 5):
                rows.append({"unit": uid, "time": t, "cohort": 0, "y": float(rng.integers(0, 2))})
            uid += 1
        # cohort 4's pre-period units are DISJOINT from its post-period units,
        # so its post-only component has every period emitted.
        for times in ((1, 2), (4, 5)):
            for _ in range(10):
                for t in times:
                    rows.append(
                        {"unit": uid, "time": t, "cohort": 4, "y": float(rng.integers(0, 2))}
                    )
                uid += 1
        df = pd.DataFrame(rows)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(method=method, control_group="never_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert {k for k in res.group_time_effects if k[1] >= k[0]} == {(4, 4), (4, 5)}
        assert np.isfinite(res.att)

    def test_ols_still_refuses_the_same_panel(self):
        """The OLS half of the contrast: the same data IS unidentified there,
        so gating on method must not weaken the OLS guard."""
        rng = np.random.default_rng(3)
        rows = []
        uid = 0
        for _ in range(20):
            for t in (1, 2, 4, 5):
                rows.append(
                    {"unit": uid, "time": t, "cohort": 0, "y": 0.3 * t + rng.normal(0, 0.2)}
                )
            uid += 1
        for times in ((1, 2), (4, 5)):
            for _ in range(10):
                for t in times:
                    rows.append(
                        {"unit": uid, "time": t, "cohort": 4, "y": 0.3 * t + rng.normal(0, 0.2)}
                    )
                uid += 1
        with pytest.raises(ValueError, match="observed but NOT identified"):
            WooldridgeDiD(method="ols", control_group="never_treated").fit(
                pd.DataFrame(rows), outcome="y", unit="unit", time="time", first_treat="cohort"
            )


class TestPartialRankLossFailsClosed:
    """A finite overall ATT does not mean the reported cell set is complete.

    When rank reduction removes SOME treatment columns, the survivors are
    re-identified as whatever contrast the reduced design supports and keep
    their `ATT(g, t)` labels. Codex R8 P0.
    """

    @staticmethod
    def _no_comparison_final_period():
        """Never-treated observed through t=4; cohorts 3 and 4 through t=5.

        At t=5 every observed unit is treated, so `g3_t5 + g4_t5` equals the
        t=5 indicator and the pair is collinear with the time fixed effect.
        Effects are deliberately far apart (1.0 vs 3.0) so a relabeled
        contrast is unmistakable.
        """
        rng = np.random.default_rng(4)
        eff = {3: 1.0, 4: 3.0}
        rows = []
        uid = 0
        for _ in range(20):
            for t in (1, 2, 3, 4):
                rows.append(
                    {"unit": uid, "time": t, "cohort": 0, "y": 0.2 * t + rng.normal(0, 0.05)}
                )
            uid += 1
        for g in (3, 4):
            for _ in range(20):
                for t in (1, 2, 3, 4, 5):
                    y = 0.2 * t + (eff[g] if t >= g else 0.0) + rng.normal(0, 0.05)
                    rows.append({"unit": uid, "time": t, "cohort": g, "y": y})
                uid += 1
        return pd.DataFrame(rows)

    @pytest.mark.parametrize("action", ["warn", "silent", "error"])
    def test_partial_cell_loss_is_now_filtered_for_every_rank_deficient_action(self, action):
        """The unsupported period is removed BEFORE the solve, in every mode.

        This panel used to raise under all three settings, and before the #729
        gate it was worse: under `"silent"` ATT(3,5) came back as -1.9393 (true
        +1.0, wrong SIGN) inside overall_att=+0.7703 (true ~1.8), with no
        warning of any kind.

        `t=5` has no never-treated observations, so comparison-support filtering
        drops it and the remaining design is exactly the one
        `test_the_same_panel_fits_once_the_bad_period_is_removed` fits by hand.
        Parameterized across all three modes because the drop is NOT gated on
        `rank_deficient_action` -- that setting governs how rank warnings
        surface, not whether the estimation sample changes.
        """
        with pytest.warns(UserWarning, match="no eligible comparison group"):
            res = WooldridgeDiD(
                method="ols", control_group="never_treated", rank_deficient_action=action
            ).fit(
                self._no_comparison_final_period(),
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
            )
        assert sorted((int(g), int(t)) for g, t in res.group_time_effects) == [
            (3, 1),
            (3, 3),
            (3, 4),
            (4, 1),
            (4, 2),
            (4, 4),
        ]
        # The values the pre-gate bug corrupted, now recovered.
        assert res.group_time_effects[(3, 3)]["att"] == pytest.approx(1.0, abs=0.1)
        assert res.group_time_effects[(4, 4)]["att"] == pytest.approx(3.0, abs=0.1)

    def test_the_drop_warning_names_the_period_and_row_count(self):
        """A user cannot act on 'something was dropped' -- the message has to say
        WHICH period and how much data, since the remedy is theirs to choose
        (add never-treated units, or restrict the panel deliberately).

        Replaces an earlier test that pinned the lost-CELL error message; that
        error is no longer reached on this panel because the period is filtered
        before the solve.
        """
        with pytest.warns(UserWarning) as rec:
            WooldridgeDiD(method="ols", control_group="never_treated").fit(
                self._no_comparison_final_period(),
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
            )
        msgs = [str(w.message) for w in rec]
        drop = [m for m in msgs if "no eligible comparison group" in m]
        assert drop, f"no comparison-support warning emitted; got {msgs}"
        assert "1 of 5 periods: 5" in drop[0]
        assert "observations" in drop[0]
        # Branch 1 (never_treated + OLS): the cause is missing never-treated
        # rows, NOT "every unit is already treated".
        assert "no never-treated units are observed" in drop[0]

    def test_the_same_panel_fits_once_the_bad_period_is_removed(self):
        """The gate must not be a blanket refusal: dropping the period that has
        no comparison group leaves a design that estimates correctly."""
        df = self._no_comparison_final_period()
        df = df[df["time"] <= 4]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(method="ols", control_group="never_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert np.isfinite(res.att)
        # True ATT(3,3)=ATT(3,4)=1.0, ATT(4,4)=3.0 -- recovered, not contrasts.
        assert res.group_time_effects[(3, 3)]["att"] == pytest.approx(1.0, abs=0.1)
        assert res.group_time_effects[(4, 4)]["att"] == pytest.approx(3.0, abs=0.1)


class TestControlGroupCellSets:
    """The two control groups are DIFFERENT specifications, not a tuning knob.

    `never_treated` + OLS is Wooldridge (2025) Eq. 6.1/6.4's lead-and-lag
    design: it emits pre-treatment cells and omits one per cohort as the
    reference. The default `not_yet_treated` is the lag-only design: post cells
    only, so it emits no placebo cells and omits no reference. The REGISTRY note
    and tutorial previously applied the `g-1` reference claim to the default,
    which does not exhibit it (codex R9).
    """

    @staticmethod
    def _panel():
        rng = np.random.default_rng(2)
        rows = []
        uid = 0
        for g in (0, 3, 5):
            for _ in range(20):
                for t in range(1, 7):
                    rows.append(
                        {"unit": uid, "time": t, "cohort": g, "y": 0.3 * t + rng.normal(0, 0.2)}
                    )
                uid += 1
        return pd.DataFrame(rows)

    def test_default_emits_no_pre_cells_and_omits_no_reference(self):
        df = self._panel()
        _, _, gt, diag = _build_interaction_matrix(
            df, cohort="cohort", time="time", anticipation=0, control_group="not_yet_treated"
        )
        assert [k for k in gt if k[1] < k[0]] == [], "lag-only design must emit no placebo cells"
        # A reference is still COMPUTED (it gates unidentified-cohort detection)
        # but it is never in the emitted set, so nothing is omitted from this design.
        assert set(diag.references) == {3, 5}
        for g, ref in diag.references.items():
            assert (g, ref) not in gt

    def test_never_treated_emits_pre_cells_except_the_reference(self):
        df = self._panel()
        _, _, gt, diag = _build_interaction_matrix(
            df, cohort="cohort", time="time", anticipation=0, control_group="never_treated"
        )
        assert [k for k in gt if k[1] < k[0]] != [], "lead-and-lag design must emit placebo cells"
        for g, ref in diag.references.items():
            assert ref == g - 1, "balanced panel: the reference is g-1"
            assert (g, ref) not in gt, "the reference cell must be omitted"
            emitted = {t for (gg, t) in gt if gg == g}
            expected = set(range(1, 7)) - {ref}
            assert emitted == expected, f"cohort {g}: expected all periods but {ref}"


class TestComparisonSupportFiltering:
    """Per-period comparison support (W2025 Section 5.4).

    Every panel and every number in this class was measured before the feature
    was written; the plan that specifies them was revised nine times against
    executed output, twice because a figure had been paired with the wrong
    frame. Assertions therefore name the panel they were taken on.
    """

    @staticmethod
    def _all_treated(cohorts=(3, 5, 8), periods=9, n_per=70, seed=7, effect=1.5):
        """All-eventually-treated panel: no cohort 0 anywhere."""
        rng = np.random.default_rng(seed)
        rows = []
        uid = 0
        for g in cohorts:
            for _ in range(n_per):
                for t in range(1, periods + 1):
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "y": rng.standard_normal() + effect * int(t >= g),
                        }
                    )
                uid += 1
        return pd.DataFrame(rows)

    @pytest.mark.parametrize("anticipation,expected_kept", [(0, 7), (1, 6), (2, 5)])
    def test_eq_5_15_cell_set_on_a_balanced_panel(self, anticipation, expected_kept):
        """The retained cell set is Eq. 5.15's, intersected with observed times.

        `{(g, t) : g <= G_max - 1, g - anticipation <= t <= G_max - 1 -
        anticipation}`. The window bound is `t >= g - anticipation` (the builder
        emits anticipation-window cells), NOT `t >= g` -- an earlier draft of
        this assertion used `g <= t` and would have failed at anticipation > 0.
        """
        df = self._all_treated()
        g_max = 8
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(control_group="not_yet_treated", anticipation=anticipation).fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )

        kept = sorted({int(t) for (_g, t) in res.group_time_effects})
        assert max(kept) == g_max - 1 - anticipation
        assert len(set(range(1, g_max - anticipation))) == expected_kept

        observed = set(range(1, 10))
        expected = {
            (g, t)
            for g in (3, 5, 8)
            for t in observed
            if g <= g_max - 1
            # A cohort with no observed period before `g - anticipation` has no
            # reference and is excluded as unidentified, even though it meets
            # the Eq. 5.15 cohort bound. Observations start at t=1, so that is
            # `g - anticipation > 1`. At anticipation=2 this removes cohort 3,
            # leaving exactly {(5,3),(5,4),(5,5)} -- measured.
            and g - anticipation > 1 and g - anticipation <= t <= g_max - 1 - anticipation
        }
        assert {(int(g), int(t)) for g, t in res.group_time_effects} == expected
        # cohort G_max is the reference: no cells of its own.
        assert g_max not in {int(g) for (g, _t) in res.group_time_effects}

    def test_no_op_when_every_period_has_a_comparison(self):
        """Filtering is a no-op iff every period has an eligible comparison --
        not merely 'a never-treated group exists'."""
        rng = np.random.default_rng(21)
        rows = []
        for u in range(120):
            g = 0 if u < 40 else (3 if u < 80 else 5)
            for t in range(1, 7):
                rows.append(
                    {
                        "unit": u,
                        "time": t,
                        "cohort": g,
                        "y": rng.standard_normal() + 1.0 * int(g > 0 and t >= g),
                    }
                )
        df = pd.DataFrame(rows)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = WooldridgeDiD(control_group="not_yet_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert not [m for m in w if "no eligible comparison group" in str(m.message)]
        assert res.n_obs == len(df)

    def test_branch_one_reference_move_warns_by_name(self):
        """`never_treated` + OLS: a reference CAN move, and must say so.

        The ATTs stay correctly labelled and validly identified -- they are just
        normalized against a different baseline period than an unfiltered fit
        would use. Silent renormalization is the #724 defect class, so this
        warns rather than raising.
        """
        rng = np.random.default_rng(5)
        rows = []
        uid = 0
        for _ in range(30):  # never-treated, observed t=1..4 only
            for t in range(1, 5):
                rows.append(
                    {"unit": uid, "time": t, "cohort": 0, "y": 0.2 * t + rng.normal(0, 0.05)}
                )
            uid += 1
        for g in (3, 6):
            for _ in range(30):
                for t in range(1, 7):
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "y": 0.2 * t + (1.0 if t >= g else 0.0) + rng.normal(0, 0.05),
                        }
                    )
                uid += 1
        df = pd.DataFrame(rows)
        with pytest.warns(UserWarning, match=r"reference period moved from 5 to 4"):
            res = WooldridgeDiD(method="ols", control_group="never_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert res.att == pytest.approx(1.0171, abs=5e-3)

    def test_branch_one_no_move_when_never_treated_covers_the_period(self):
        """Companion to the above, on a frame truncated to t <= 5.

        Stated explicitly as truncated: on the untruncated 6-period frame t=6
        is still unsupported, so rows WOULD drop and warning (a) would fire
        correctly -- an earlier draft described this case as 'nothing is
        filtered', which is false.
        """
        rng = np.random.default_rng(5)
        rows = []
        uid = 0
        for _ in range(30):  # never-treated now observed through t=5
            for t in range(1, 6):
                rows.append(
                    {"unit": uid, "time": t, "cohort": 0, "y": 0.2 * t + rng.normal(0, 0.05)}
                )
            uid += 1
        for g in (3, 6):
            for _ in range(30):
                for t in range(1, 7):
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": g,
                            "y": 0.2 * t + (1.0 if t >= g else 0.0) + rng.normal(0, 0.05),
                        }
                    )
                uid += 1
        df = pd.DataFrame(rows)
        df = df[df["time"] <= 5]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = WooldridgeDiD(method="ols", control_group="never_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert not [m for m in w if "reference period moved" in str(m.message)]
        assert res.att == pytest.approx(0.9951, abs=5e-3)

    def test_branch_two_references_are_invariant(self):
        """`not_yet_treated`: references provably cannot move, so no warning.

        Reference eligibility (`t < g - anticipation`) IS the predicate's second
        disjunct evaluated at the cohort's own rows, so any reference period is
        supported by construction. The estimator asserts this at runtime; a
        violation would mean silent renormalization.
        """
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            WooldridgeDiD(control_group="not_yet_treated").fit(
                self._all_treated(), outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert not [m for m in w if "reference period moved" in str(m.message)]

    @staticmethod
    def _all_treated_nonlinear(kind, cohorts=(3, 5, 8), periods=9, n_per=25, seed=17):
        """All-eventually-treated panel with a binary / count outcome."""
        rng = np.random.default_rng(seed)
        rows = []
        uid = 0
        for g in cohorts:
            for _ in range(n_per):
                uid += 1
                fe = rng.standard_normal() * 0.4
                for t in range(1, periods + 1):
                    lin = -0.2 + fe + 0.05 * t + 0.8 * int(t >= g)
                    y = (
                        rng.binomial(1, 1.0 / (1.0 + np.exp(-lin)))
                        if kind == "logit"
                        else rng.poisson(np.exp(lin))
                    )
                    rows.append({"unit": uid, "time": t, "cohort": g, "y": y})
        return pd.DataFrame(rows)

    @pytest.mark.parametrize("kind", ["logit", "poisson"])
    def test_nonlinear_all_treated_paths_filter_identically(self, kind):
        """The filter runs on logit/Poisson too, and they were untested.

        These paths differ from OLS in design (explicit cohort + time dummies,
        no within-transform) and in control-pool semantics, so OLS coverage
        does not carry over. The Section 5.4 cell set is a property of the
        PERIODS, not of the link, so all three must agree on it exactly.
        """
        df = self._all_treated_nonlinear(kind)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = WooldridgeDiD(method=kind, control_group="not_yet_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        # Same cell set as the OLS path: cohorts 3 and 5 over t <= 7, none for 8.
        assert sorted((int(g), int(t)) for g, t in res.group_time_effects) == [
            (3, 3),
            (3, 4),
            (3, 5),
            (3, 6),
            (3, 7),
            (5, 5),
            (5, 6),
            (5, 7),
        ]
        assert sorted(int(g) for g in res.groups) == [3, 5]
        # 2 of 9 periods removed -> 7/9 of the rows survive.
        assert res.n_obs == len(df) * 7 // 9
        assert np.isfinite(res.att) and np.isfinite(res.se)

        # Both warnings fire here, exactly as on OLS.
        assert [m for m in w if "no eligible comparison group" in str(m.message)]
        assert [m for m in w if "have NO estimated cells" in str(m.message)]
        # References cannot move on this branch, whatever the link.
        assert not [m for m in w if "reference period moved" in str(m.message)]

    @pytest.mark.parametrize("kind", ["logit", "poisson"])
    def test_nonlinear_survey_refusal_also_fires(self, kind):
        """The survey refusal is decided before any row is removed, so it must
        fire on every method -- not only the OLS default."""
        from diff_diff.survey import SurveyDesign

        df = self._all_treated_nonlinear(kind)
        df["w"] = 1.0
        design = SurveyDesign(weights="w")
        with pytest.raises(NotImplementedError, match="no eligible comparison group"):
            WooldridgeDiD(method=kind, control_group="not_yet_treated").fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="cohort",
                survey_design=design,
            )

    def test_warning_a_survives_a_downstream_raise(self):
        """The drop warning fires at filter time, before anything can raise.

        On this panel `_exclude_unidentified_cohorts` raises after the filter,
        so a build-time-only warning would never reach the user -- they would
        see an error about comparison observations with no indication that
        half their rows had already been removed.
        """
        rng = np.random.default_rng(9)
        rows = []
        uid = 0
        for g in (1, 3):
            for _ in range(20):
                for t in range(1, 5):
                    rows.append({"unit": uid, "time": t, "cohort": g, "y": rng.standard_normal()})
                uid += 1
        df = pd.DataFrame(rows)
        with pytest.warns(UserWarning, match="no eligible comparison group"):
            with pytest.raises(ValueError):
                WooldridgeDiD(control_group="not_yet_treated").fit(
                    df, outcome="y", unit="unit", time="time", first_treat="cohort"
                )

    def test_zero_cell_cohort_is_reported_once_not_twice(self):
        """Warning (b) reads the FINAL cell set.

        On `{3,5,8}` at anticipation=2 the filter drops rows AND cohort 3 is
        then excluded as unidentified. Cohort 3 already has its own exclusion
        warning, so reading the first build's cell set would double-report it.
        """
        df = self._all_treated()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                WooldridgeDiD(control_group="not_yet_treated", anticipation=2).fit(
                    df, outcome="y", unit="unit", time="time", first_treat="cohort"
                )
            except ValueError:
                pass
        zero_cell = [m for m in w if "have NO estimated cells" in str(m.message)]
        for m in zero_cell:
            assert (
                "3" not in str(m.message).split("have NO estimated cells")[0].split("Cohort(s)")[-1]
            ), f"cohort 3 double-reported: {m.message}"

    def test_zero_cell_warning_does_not_misattribute_the_cause(self):
        """A zero-cell cohort is explained by ITS cause, not by Section 5.4.

        Section 5.4 explains exactly one cohort -- the last, and only when no
        never-treated group exists. Here a never-treated group IS present and
        cohort 7 is zero-cell purely because the panel never reaches t=7, so
        telling the user this is "the W2025 Section 5.4 normalization when no
        never-treated group exists" states something false about their panel.
        The companion all-treated case must keep the Section 5.4 wording.
        """
        rng = np.random.default_rng(21)
        rows = []
        uid = 0
        for cohort in (0, 3, 7):
            for _ in range(40):
                uid += 1
                fe = rng.standard_normal()
                for t in range(1, 6):
                    eff = 1.5 if (cohort > 0 and t >= cohort) else 0.0
                    rows.append(
                        {
                            "unit": uid,
                            "time": t,
                            "cohort": cohort,
                            "y": fe + 0.1 * t + eff + rng.standard_normal() * 0.3,
                        }
                    )
        df = pd.DataFrame(rows)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = WooldridgeDiD(control_group="not_yet_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert 7 not in res.groups
        zero = [m for m in w if "have NO estimated cells" in str(m.message)]
        assert len(zero) == 1, f"expected one zero-cell warning, got {len(zero)}"
        text = str(zero[0].message)
        assert "7" in text
        assert "Section 5.4" not in text, f"misattributed to Section 5.4: {text}"
        assert "not treated within the observed periods" in text

        # The genuine Section 5.4 case still says so.
        with warnings.catch_warnings(record=True) as w2:
            warnings.simplefilter("always")
            WooldridgeDiD(control_group="not_yet_treated").fit(
                self._all_treated(), outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        sec54 = [m for m in w2 if "have NO estimated cells" in str(m.message)]
        assert len(sec54) == 1
        assert "Section 5.4" in str(sec54[0].message)

    def test_cohort_share_fails_closed_when_filtering_removes_units(self):
        """`N_g` is read off the FINAL sample, so filtering can shrink it.

        Period filtering is the first thing in this estimator that removes SOME
        units of a RETAINED cohort: `_filter_sample` keeps every row of every
        treated unit, and unidentified-cohort exclusion removes whole cohorts.
        On an unbalanced panel a unit observed only at unsupported periods
        vanishes, and `aggregate(weights="cohort_share")` silently reweights --
        measured on this panel: 1.8078 with the supplied N_g against 3.8157
        with the post-filter one, a 2x swing on a headline number.

        W2025 Section 7 defines N_g on a balanced panel and does not say which
        reading applies, so `aggregate` refuses rather than picking one.
        `weights="cell"` never reads N_g and must keep working.
        """
        rng = np.random.default_rng(11)
        rows = []
        uid = 0

        def add(u, c, ts, eff):
            fe = rng.standard_normal()
            for t in ts:
                rows.append(
                    {
                        "unit": u,
                        "time": t,
                        "cohort": c,
                        "y": fe + 0.1 * t + (eff if t >= c else 0.0) + rng.standard_normal() * 0.25,
                    }
                )

        every = list(range(1, 8))
        for _ in range(10):
            uid += 1
            add(uid, 2, every, 1.0)
        for _ in range(90):  # observed ONLY at t=7, which has no comparison
            uid += 1
            add(uid, 2, [7], 1.0)
        for _ in range(40):
            uid += 1
            add(uid, 4, every, 5.0)
        for _ in range(40):
            uid += 1
            add(uid, 7, every, 9.0)
        df = pd.DataFrame(rows)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(control_group="not_yet_treated").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        # 90 of cohort 2's 100 units lived only in the dropped period.
        assert res._cohort_units_dropped == {2: 90}
        assert res._n_g_per_cohort[2] == 10

        with pytest.raises(ValueError, match="comparison-support filtering removed"):
            res.aggregate(type="simple", weights="cohort_share")
        # The default weighting is untouched.
        assert np.isfinite(res.aggregate(type="simple", weights="cell").att)

    def test_every_aggregation_surface_reads_the_filtered_cell_set(self):
        """`group` / `calendar` / `event` all consume the REDUCED cell set.

        `results.groups` and `time_periods` both shrink under filtering, and
        each aggregation keys off a different one of them. A stale read would
        surface an all-NaN row for `G_max`, or a calendar entry for a period
        that was removed before the solve -- either of which would advertise an
        estimate the fit never produced.

        Cells here are (3, 3..7) and (5, 5..7), so k = t - g spans 0..4 and
        cohort 8 contributes nothing to any of the three.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(control_group="not_yet_treated").fit(
                self._all_treated(), outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert res.time_periods == [1, 2, 3, 4, 5, 6, 7], "dropped periods leaked into metadata"

        # group: G_max has no cells and must not appear.
        grp = res.aggregate(type="group")
        assert sorted(int(g) for g in grp.group_effects) == [3, 5]

        # calendar: only periods carrying an estimated cell, so never 8 or 9.
        cal = res.aggregate(type="calendar")
        cal_keys = sorted(int(t) for t in cal.calendar_effects)
        assert cal_keys == [3, 4, 5, 6, 7]
        assert not {8, 9} & set(cal_keys)

        # event: exposure times of the retained cells only.
        evt = res.aggregate(type="event_study")
        assert sorted(int(k) for k in evt.event_study_effects) == [0, 1, 2, 3, 4]

        for agg in (grp, cal, evt):
            assert np.isfinite(agg.att) and np.isfinite(agg.se)

    def test_cohort_share_still_works_when_no_unit_is_lost(self):
        """The refusal must not fire on the balanced deliverable.

        Filtering there removes whole PERIODS and no units at all, so `N_g` is
        exactly the supplied cohort size and cohort-share weighting is
        well-defined. A guard that fired here would break the capability this
        change exists to restore.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(control_group="not_yet_treated").fit(
                self._all_treated(), outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert res._cohort_units_dropped == {}
        agg = res.aggregate(type="simple", weights="cohort_share")
        assert np.isfinite(agg.att)

    def test_the_last_cohort_is_the_covariate_baseline(self):
        """Without never-treated units the last cohort is the covariate baseline.

        W2025 Section 5.4 drops `D_{G_max} x X`: it repeats the raw covariate, so
        the design has full rank and the effects do not depend on the choice.
        """
        rng = np.random.default_rng(11)
        df = self._all_treated(n_per=60, seed=11)
        df["x"] = rng.standard_normal(len(df))

        fits = {
            kind: WooldridgeDiD(control_group="not_yet_treated", rank_deficient_action="error").fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort", **{kind: ["x"]}
            )
            for kind in ("exovar", "xtvar", "xgvar")
        }
        # Same effects as with the last cohort relabelled as never treated
        last = df["cohort"].max()
        kept = df[df["time"] < last].copy()
        kept["cohort"] = kept["cohort"].where(kept["cohort"] < last, 0)
        relabelled = WooldridgeDiD(control_group="not_yet_treated").fit(
            kept, outcome="y", unit="unit", time="time", first_treat="cohort", xtvar=["x"]
        )
        for fit in fits.values():
            assert fit.att == pytest.approx(relabelled.att, abs=1e-10)

    def test_bootstrap_runs_on_a_filtered_fit(self):
        """Bootstrap consumes the FILTERED sample's residuals and cluster ids.

        Row alignment between the reduced frame and the resampling machinery is
        exercised here rather than assumed.
        """
        df = self._all_treated(n_per=40, seed=13)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD(control_group="not_yet_treated", n_bootstrap=49, seed=42).fit(
                df, outcome="y", unit="unit", time="time", first_treat="cohort"
            )
        assert np.isfinite(res.att)
        assert np.isfinite(res.se)


class TestUnsupportedPeriodAction:
    """M-147: opt out of period deletion without weakening identification."""

    @staticmethod
    def _panel(supported=False):
        rng = np.random.default_rng(147)
        rows = []
        for j, g in enumerate((0, 3, 6)):
            for u in range(20):
                fe = rng.normal(0, 0.2)
                stop = 7 if supported or g else 5
                for t in range(1, stop):
                    eta = fe + 0.05 * t + 0.4 * (g > 0 and t >= g) + rng.normal(0, 0.2)
                    rows.append((20 * j + u, t, g, 1 / (1 + np.exp(-eta))))
        return pd.DataFrame(rows, columns=["unit", "time", "cohort", "y"])

    @staticmethod
    def _fit(est, df, **kwargs):
        return est.fit(df, outcome="y", unit="unit", time="time", first_treat="cohort", **kwargs)

    @staticmethod
    def _assert_same_estimates(left, right):
        assert left.n_obs == right.n_obs
        assert left.groups == right.groups
        assert left.time_periods == right.time_periods
        pd.testing.assert_frame_equal(left.to_dataframe(level="gt"), right.to_dataframe(level="gt"))
        np.testing.assert_equal(left._gt_vcov, right._gt_vcov)
        for level in ("simple", "group", "calendar", "event_study"):
            left.aggregate(level)
            right.aggregate(level)
            pd.testing.assert_frame_equal(
                left.to_dataframe(level=level), right.to_dataframe(level=level)
            )

    def test_parameter_roundtrip_and_switch(self):
        est = WooldridgeDiD()
        assert est.get_params()["unsupported_period_action"] == "drop"
        for action in ("error", "drop"):
            assert est.set_params(unsupported_period_action=action) is est
            assert est.unsupported_period_action == action
            assert WooldridgeDiD(**est.get_params()).get_params() == est.get_params()

    @pytest.mark.parametrize(
        "bad",
        ["warn", "DROP", "", None, True, 0, 1.0, ["drop"], np.array(["drop"]), {"drop": True}],
    )
    def test_invalid_policy_is_transactional_and_rechecked(self, bad):
        with pytest.raises(ValueError, match="unsupported_period_action must be"):
            WooldridgeDiD(unsupported_period_action=bad)
        est = WooldridgeDiD(unsupported_period_action="error")
        original = est.get_params()
        with pytest.raises(ValueError, match="unsupported_period_action must be"):
            est.set_params(alpha=0.1, unsupported_period_action=bad)
        assert est.get_params() == original
        est.unsupported_period_action = bad
        with pytest.raises(ValueError, match="unsupported_period_action must be"):
            self._fit(est, self._panel(supported=True))
        assert not est.is_fitted_

    @pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
    @pytest.mark.parametrize("control", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("rank", ["warn", "error", "silent"])
    def test_unsupported_matrix(self, method, control, rank, monkeypatch):
        df = self._panel()
        original = df.copy(deep=True)
        options = dict(method=method, control_group=control, rank_deficient_action=rank)
        periods = [5, 6] if method == "ols" and control == "never_treated" else [6]
        n_dropped = int(df.time.isin(periods).sum())
        with warnings.catch_warnings(record=True) as implicit_warnings:
            warnings.simplefilter("always")
            implicit = self._fit(WooldridgeDiD(**options), df)
        with warnings.catch_warnings(record=True) as explicit_warnings:
            warnings.simplefilter("always")
            explicit = self._fit(WooldridgeDiD(**options, unsupported_period_action="drop"), df)
        assert [(w.category, str(w.message)) for w in implicit_warnings] == [
            (w.category, str(w.message)) for w in explicit_warnings
        ]
        assert any(
            f"Dropped {n_dropped} of {len(df)} observations" in str(w.message)
            for w in explicit_warnings
        )
        assert explicit.n_obs == len(df) - n_dropped
        assert explicit.time_periods == [t for t in range(1, 7) if t not in periods]
        assert np.isfinite(explicit.att) and np.isfinite(explicit.se)
        self._assert_same_estimates(implicit, explicit)
        assert explicit.to_dict()["unsupported_period_action"] == "drop"

        def forbidden_build(*args, **kwargs):
            pytest.fail("unsupported-period refusal must precede interaction construction")

        monkeypatch.setattr("diff_diff.wooldridge._build_interaction_matrix", forbidden_build)
        strict = WooldridgeDiD(**options, unsupported_period_action="error")
        with warnings.catch_warnings(record=True) as strict_warnings:
            warnings.simplefilter("always")
            with pytest.raises(ValueError) as exc:
                self._fit(strict, df)
        message = str(exc.value)
        assert (
            f"Period(s) {', '.join(map(str, periods))} have no eligible comparison group" in message
        )
        assert f"{n_dropped} of {len(df)} observations" in message
        assert "unsupported_period_action='error'" in message
        assert "unsupported_period_action='drop'" in message
        assert not strict_warnings
        assert not strict.is_fitted_
        with pytest.raises(RuntimeError, match="fit"):
            _ = strict.results_
        pd.testing.assert_frame_equal(df, original)

    @pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
    @pytest.mark.parametrize("control", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("rank", ["warn", "error", "silent"])
    def test_supported_matrix_and_result_provenance(self, method, control, rank):
        df = self._panel(supported=True)
        options = dict(method=method, control_group=control, rank_deficient_action=rank)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dropped = self._fit(WooldridgeDiD(**options), df)
            est = WooldridgeDiD(**options, unsupported_period_action="error")
            strict = self._fit(est, df)
        assert not caught
        assert strict.n_obs == len(df)
        assert np.isfinite(strict.att) and np.isfinite(strict.se)
        self._assert_same_estimates(dropped, strict)
        est.set_params(unsupported_period_action="drop")
        for result in (strict, pickle.loads(pickle.dumps(strict))):
            assert result.unsupported_period_action == "error"
            assert result.to_dict()["unsupported_period_action"] == "error"
            assert "Unsupported period action: error" in result.summary()
        # Failed updates/refits must not overwrite the last completed fit's provenance.
        with pytest.raises(ValueError, match="unsupported_period_action must be"):
            est.set_params(unsupported_period_action=None)
        est.set_params(unsupported_period_action="error")
        with pytest.raises(ValueError, match="no eligible comparison group"):
            self._fit(est, self._panel())
        assert est.results_ is strict
        assert strict.to_dict()["unsupported_period_action"] == "error"

    def test_legacy_result_state_defaults_to_drop(self):
        result = _make_minimal_results()
        assert result.unsupported_period_action == "drop"
        del result.__dict__["unsupported_period_action"]
        restored = pickle.loads(pickle.dumps(result))
        assert restored.__dict__["unsupported_period_action"] == "drop"
        assert restored.to_dict()["unsupported_period_action"] == "drop"
        assert "Unsupported period action: drop" in restored.summary()

    @pytest.mark.parametrize("method", ["logit", "poisson"])
    @pytest.mark.parametrize(
        "invalid", ["missing_outcome", "invalid_outcome", "exovar", "xtvar", "xgvar", "cluster"]
    )
    def test_support_refusal_can_precede_later_input_validation(self, method, invalid):
        """The policy preserves the existing pipeline, not a full-input preflight."""
        df = self._panel()
        fit_options = {}
        options = dict(method=method)
        if invalid == "missing_outcome":
            df = df.drop(columns="y")
            expected_error, match = KeyError, "y"
        elif invalid == "invalid_outcome":
            # Invalid on a RETAINED period too, so the default fitter must reject it.
            df.loc[df.time == 3, "y"] = -1.0
            expected_error, match = ValueError, f"method='{method}' requires"
        elif invalid == "cluster":
            options["cluster"] = "missing_cluster"
            expected_error, match = KeyError, "missing_cluster"
        else:
            fit_options[invalid] = ["missing_covariate"]
            expected_error, match = KeyError, "missing_covariate"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="no eligible comparison group"):
                self._fit(
                    WooldridgeDiD(**options, unsupported_period_action="error"), df, **fit_options
                )
        assert not caught
        # When filtering is allowed (or already performed), the existing input
        # error surfaces at its normal point rather than being silently accepted.
        with pytest.warns(UserWarning, match="Dropped"):
            with pytest.raises(expected_error, match=match):
                self._fit(WooldridgeDiD(**options), df, **fit_options)
        with pytest.raises(expected_error, match=match):
            self._fit(
                WooldridgeDiD(**options, unsupported_period_action="error"),
                df[df.time < 6],
                **fit_options,
            )

    @pytest.mark.parametrize("method", ["logit", "poisson"])
    def test_outcomes_in_discarded_periods_are_not_preflighted(self, method):
        """Full-frame outcome validation would break an existing successful fit."""
        df = self._panel()
        df.loc[df.time == 6, "y"] = 2.0 if method == "logit" else -1.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = self._fit(WooldridgeDiD(method=method), df)
            supported = self._fit(
                WooldridgeDiD(method=method, unsupported_period_action="error"), df[df.time < 6]
            )
        assert result.n_obs == len(df[df.time < 6])
        assert np.isfinite(result.att) and np.isfinite(result.se)
        self._assert_same_estimates(result, supported)

    @pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
    @pytest.mark.parametrize("control", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("action", ["drop", "error"])
    def test_survey_positive_weight_support_and_validation(self, method, control, action):
        from diff_diff.survey import SurveyDesign

        df = self._panel(supported=True)
        df["w"] = 1.0
        df["psu"] = df.unit
        design = SurveyDesign(weights="w", psu="psu")
        est = WooldridgeDiD(method=method, control_group=control, unsupported_period_action=action)
        result = self._fit(est, df, survey_design=design)
        reference = self._fit(
            WooldridgeDiD(method=method, control_group=control), df, survey_design=design
        )
        self._assert_same_estimates(result, reference)
        assert result.n_obs == len(df)
        assert result.survey_metadata is not None
        assert result.to_dict()["unsupported_period_action"] == action
        # Observed but zero-weight controls cannot supply comparison support.
        df.loc[(df.cohort == 0) & (df.time >= 5), "w"] = 0.0
        error_type = ValueError if action == "error" else NotImplementedError
        with pytest.raises(error_type, match="no eligible comparison group") as exc:
            self._fit(est, df, survey_design=design)
        periods = "5, 6" if method == "ols" and control == "never_treated" else "6"
        assert f"Period(s) {periods} have no eligible comparison group" in str(exc.value)
        # Invalid design metadata in an unsupported period must not be hidden by the policy.
        df.loc[(df.cohort == 3) & (df.time == 6), "psu"] = np.nan
        with pytest.raises(ValueError) as exc:
            self._fit(est, df, survey_design=design)
        assert "no eligible comparison group" not in str(exc.value)
        assert "psu" in str(exc.value).lower()

    @pytest.mark.parametrize("anticipation", [0, 1, 2])
    @pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
    def test_all_treated_anticipation_threshold(self, anticipation, method):
        df = self._panel()
        df = df[df.cohort > 0]
        periods = list(range(6 - anticipation, 7))
        n_unsupported = int(df.time.isin(periods).sum())
        with pytest.raises(ValueError) as exc:
            self._fit(
                WooldridgeDiD(
                    method=method, anticipation=anticipation, unsupported_period_action="error"
                ),
                df,
            )
        assert f"Period(s) {', '.join(map(str, periods))} have no eligible comparison group" in str(
            exc.value
        )
        assert f"{n_unsupported} of {len(df)} observations" in str(exc.value)

    @pytest.mark.parametrize("action", ["drop", "error"])
    def test_policy_does_not_disable_unidentified_cohort_exclusion(self, action):
        df = self._panel(supported=True)
        df.loc[df.cohort == 6, "cohort"] = 1
        with pytest.warns(UserWarning, match="observations are EXCLUDED"):
            result = self._fit(WooldridgeDiD(unsupported_period_action=action), df)
        assert result.n_obs == len(df[df.cohort != 1])
        assert result.groups == [3]
        assert np.isfinite(result.att)

    @pytest.mark.parametrize("options", [{"n_bootstrap": 49, "seed": 147}, {"cohort_trends": True}])
    def test_bootstrap_and_cohort_trends(self, options, ci_params):
        if options.get("n_bootstrap"):
            options = dict(options, n_bootstrap=ci_params.bootstrap(options["n_bootstrap"]))
        df = self._panel(supported=True)
        dropped = self._fit(WooldridgeDiD(**options), df)
        strict = self._fit(WooldridgeDiD(**options, unsupported_period_action="error"), df)
        self._assert_same_estimates(dropped, strict)
        assert np.isfinite(strict.att) and np.isfinite(strict.se)
        assert strict.unsupported_period_action == "error"
        if options.get("n_bootstrap"):
            assert strict._bootstrap_used
        else:
            assert set(strict.cohort_trend_coefs) == {3, 6}
        with pytest.raises(ValueError, match="unsupported_period_action='error'"):
            self._fit(WooldridgeDiD(**options, unsupported_period_action="error"), self._panel())


class TestWooldridgeDfConvention:
    """The three-value df_convention knob on WooldridgeDiD OLS arms (3.9 / M-127)."""

    @staticmethod
    def _panel(seed=5):
        rng = np.random.default_rng(seed)
        rows = []
        for u in range(50):
            coh = [0, 4, 5][u % 3]
            for t in range(1, 7):
                eff = 0.6 if (coh and t >= coh) else 0.0
                rows.append(
                    dict(
                        unit=u,
                        time=t,
                        cohort=coh,
                        outcome=0.2 * u / 50 + 0.1 * t + eff + rng.standard_normal() * 0.5,
                    )
                )
        return pd.DataFrame(rows)

    _kw = dict(outcome="outcome", unit="unit", time="time", first_treat="cohort")

    @staticmethod
    def _t_p(t_stat, df):
        from scipy import stats

        return 2 * stats.t.sf(abs(t_stat), df)

    @staticmethod
    def _z_p(t_stat):
        from scipy import stats

        return 2 * stats.norm.sf(abs(t_stat))

    def test_default_hc1_is_t_g_minus_1_not_z(self):
        """The 4.0 default (M-129): the auto-clustered hc1 arm uses t(G-1) -
        not z (the pre-3.9 defect) and not the residual df (the 3.x default)."""
        data = self._panel()
        res = WooldridgeDiD().fit(data, **self._kw)
        assert res.p_value != self._z_p(res.t_stat)
        G = res.n_clusters
        assert G == data["unit"].nunique()
        # recover the df the p-value was computed at: it is exactly G-1
        n = 300
        match = [d for d in range(2, n) if abs(res.p_value - self._t_p(res.t_stat, d)) < 1e-13]
        assert match == [G - 1], match
        # per-cell inference shares the same df
        _, eff = next(iter(res.group_time_effects.items()))
        assert eff["p_value"] == pytest.approx(self._t_p(eff["t_stat"], G - 1), rel=1e-12)
        # explicit "residual" is the 3.x residual df (n - k_kept - absorbed rank)
        rr = WooldridgeDiD(df_convention="residual").fit(data, **self._kw)
        match_r = [d for d in range(2, n) if abs(rr.p_value - self._t_p(rr.t_stat, d)) < 1e-13]
        assert len(match_r) == 1 and match_r[0] > G - 1, match_r

    def test_cluster_matches_g_minus_1(self):
        data = self._panel()
        r0 = WooldridgeDiD(df_convention="residual").fit(data, **self._kw)
        r1 = WooldridgeDiD(df_convention="cluster").fit(data, **self._kw)
        G = data["unit"].nunique()
        assert r1.att == r0.att and r1.se == r0.se
        assert r1.p_value == pytest.approx(self._t_p(r1.t_stat, G - 1), rel=1e-12)

    def test_normal_reproduces_pre39_z(self):
        data = self._panel()
        r0 = WooldridgeDiD().fit(data, **self._kw)
        rn = WooldridgeDiD(df_convention="normal").fit(data, **self._kw)
        assert rn.att == r0.att and rn.se == r0.se
        assert rn.p_value == pytest.approx(self._z_p(rn.t_stat), rel=1e-14)

    def test_classical_and_hc2_bit_identical_under_default(self):
        """classical/hc2 already used t(n - rank(X)); the ONE resolved
        fallback must reproduce those values exactly (n - k_kept on the
        full-dummy design)."""
        data = self._panel()
        for vt in ("classical", "hc2"):
            res = WooldridgeDiD(vcov_type=vt).fit(data, **self._kw)
            _, eff = next(iter(res.group_time_effects.items()))
            n = len(data)
            match = [
                d
                for d in range(2, n)
                if abs(eff["p_value"] - self._t_p(eff["t_stat"], n - d)) < 1e-12
            ]
            assert match, f"{vt} cell not on t(n-k)"

    def test_hc1_cohort_trends_uses_full_dummy_residual_df(self):
        """The easy-to-miss lane: hc1 + cohort_trends routes FULL-DUMMY, so
        its residual df is n - k_kept (no absorbed-rank subtraction). Both
        arms pin the explicit "residual" branch (the 3.x default); the
        default twin at the end pins G-1 on the same full-dummy lane."""
        data = self._panel()
        res = WooldridgeDiD(cohort_trends=True, df_convention="residual").fit(data, **self._kw)
        res_within = WooldridgeDiD(df_convention="residual").fit(data, **self._kw)
        _, eff = next(iter(res.group_time_effects.items()))
        n = len(data)
        # full-dummy residual df: recover as n - k_kept
        match_fd = [
            k
            for k in range(1, 200)
            if abs(eff["p_value"] - self._t_p(eff["t_stat"], n - k)) < 1e-12
        ]
        assert match_fd, "cohort_trends hc1 cell not on t(n - k_kept)"
        # and the within arm's df differs (it subtracts the absorbed rank on
        # top of a much smaller visible k)
        _, effw = next(iter(res_within.group_time_effects.items()))
        match_w = [
            d for d in range(2, n) if abs(effw["p_value"] - self._t_p(effw["t_stat"], d)) < 1e-13
        ]
        assert match_w and (n - match_fd[0]) != match_w[0]
        # default twin: the full-dummy lane also honours the 4.0 G-1 default
        res_def = WooldridgeDiD(cohort_trends=True).fit(data, **self._kw)
        _, eff_def = next(iter(res_def.group_time_effects.items()))
        assert eff_def["p_value"] == pytest.approx(
            self._t_p(eff_def["t_stat"], res_def.n_clusters - 1), rel=1e-12
        )

    def test_postfit_aggregate_reproduces_fit_time_convention(self):
        """aggregate() consumes the stored resolved fallback on every OLS arm."""
        res = WooldridgeDiD().fit(self._panel(), **self._kw)
        n = 300
        match = [d for d in range(2, n) if abs(res.p_value - self._t_p(res.t_stat, d)) < 1e-13]
        agg = res.aggregate("group")
        ge = next(iter(agg.group_effects.values()))
        assert ge["p_value"] == pytest.approx(self._t_p(ge["t_stat"], match[0]), rel=1e-12)
        simple = res.aggregate("simple")
        assert simple.p_value == pytest.approx(self._t_p(simple.t_stat, match[0]), rel=1e-12)

    def test_bootstrap_aggregate_group_stays_analytical_t(self):
        """On a bootstrap fit only the overall p/CI are percentile-overridden;
        post-fit aggregate('group') re-derives ANALYTICAL inference from the
        stored fallback (the _df_analytic_fallback-stays-live behavior)."""
        res = WooldridgeDiD(n_bootstrap=20, seed=1).fit(self._panel(), **self._kw)
        agg = res.aggregate("group")
        ge = next(iter(agg.group_effects.values()))
        assert np.isfinite(ge["p_value"])
        assert ge["p_value"] != self._z_p(ge["t_stat"]), "bootstrap fit reverted aggregates to z"

    def test_glm_warns_on_explicit_nondefault_only(self):
        data = self._panel()
        data["bin"] = (data["outcome"] > data["outcome"].median()).astype(int)
        kw = dict(outcome="bin", unit="unit", time="time", first_treat="cohort")
        with pytest.warns(UserWarning, match="no effect on the logit/poisson"):
            WooldridgeDiD(method="logit", df_convention="residual").fit(data, **kw)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            WooldridgeDiD(method="logit").fit(data, **kw)
        assert not any("no effect on the logit" in str(w.message) for w in caught)

    def test_pickle_setstate_migrates_df_one_way(self):
        """A pre-3.9 pickle stores _df_one_way; __setstate__ carries it into
        _df_analytic_fallback so a legacy result's aggregate() keeps its
        fit-time classical/hc2 inference."""
        res = WooldridgeDiD(vcov_type="classical").fit(self._panel(), **self._kw)
        legacy_df = res._df_analytic_fallback
        state = dict(res.__dict__)
        state.pop("_df_analytic_fallback")
        state.pop("df_convention", None)
        state["_df_one_way"] = legacy_df
        revived = WooldridgeDiDResults.__new__(WooldridgeDiDResults)
        revived.__setstate__(state)
        assert revived._df_analytic_fallback == legacy_df
        assert not hasattr(revived, "_df_one_way") or "_df_one_way" not in revived.__dict__
        assert revived.df_convention == "residual"
        agg = revived.aggregate("simple")
        assert np.isfinite(agg.p_value)

    def test_survey_df_precedence_over_knob(self):
        """Survey design df wins under EVERY knob value: the three fits are
        bit-identical on overall AND per-cell inference (the knob is never
        consulted on surveyed fits)."""
        from diff_diff.survey import SurveyDesign

        data = self._panel()
        data["w"] = 1.0 + (data["unit"] % 5) * 0.2
        data["stratum"] = data["unit"] % 4
        sd = SurveyDesign(weights="w", strata="stratum", psu="unit")
        fits = {
            conv: WooldridgeDiD(df_convention=conv).fit(data, survey_design=sd, **self._kw)
            for conv in ("residual", "cluster", "normal")
        }
        base = fits["residual"]
        # the survey df is finite -> t inference even under "normal"
        assert base.p_value != self._z_p(base.t_stat)
        for conv in ("cluster", "normal"):
            r = fits[conv]
            assert r.p_value == base.p_value
            assert r.conf_int == base.conf_int
            for k, eff in base.group_time_effects.items():
                assert r.group_time_effects[k]["p_value"] == eff["p_value"]

    def test_validation_and_transactional_set_params(self):
        with pytest.raises(ValueError, match="df_convention"):
            WooldridgeDiD(df_convention="bogus")
        est = WooldridgeDiD()
        with pytest.raises(ValueError, match="df_convention"):
            est.set_params(df_convention="bogus", alpha=0.10)
        assert est.df_convention == "cluster" and est.alpha == 0.05
        # Valid value + unknown key: the unknown-key rejection must also
        # leave the estimator fully unchanged (no partial application).
        before = est.get_params()
        with pytest.raises(ValueError, match="Unknown parameter"):
            est.set_params(df_convention="normal", nonexistent_param=1)
        assert est.get_params() == before
        assert WooldridgeDiD(df_convention="residual").get_params()["df_convention"] == "residual"


def _given_covariates(monkeypatch):
    """Leave the sampling error of the covariate means out of the variance.

    What remains is the variance at given covariates, the one that etwfe reports.
    """
    conley = wooldridge_module._conley_covariance
    monkeypatch.setattr(wooldridge_module, "_add_mean_influence", lambda vcov, *a, **k: vcov)
    monkeypatch.setattr(
        wooldridge_module, "_conley_covariance", lambda means, *a, **k: conley(0 * means, *a, **k)
    )


COVARIATES_GOLDEN = (
    Path(__file__).parent.parent / "benchmarks" / "data" / "etwfe_covariates_golden.json"
)


class TestCovariateDesign:
    """Raw covariates in the regression; only the treatment interactions are
    centred, at the (survey-weighted) mean of the cell (W2025 Eqs. 5.3, 10.2-10.3).
    """

    KINDS = [("exovar", "z"), ("xtvar", "x"), ("xgvar", "z")]
    DESIGN = SurveyDesign(weights="w")

    @staticmethod
    def _panel(balanced=True):
        """The panel of benchmarks/R/generate_etwfe_covariates_golden.R."""
        d = pd.DataFrame([(u, t) for u in range(120) for t in range(1, 6)], columns=["unit", "t"])
        u, t = d["unit"], d["t"]
        d["g"] = np.array([0, 3, 4])[u % 3]
        d["z"] = np.sin(1.7 * u)
        post = (d["g"] > 0) & (t >= d["g"])
        d["x"] = np.cos(2.3 * u + 1.1 * t) + 0.5 * d["z"] + 0.2 * t * (d["g"] > 0) + 0.8 * post
        d["w"] = np.exp(0.5 * d["z"] + 0.4 * d["z"] * (t == 5))
        d["y"] = (
            np.cos(u)
            + 0.3 * t
            + d["x"]
            + 0.2 * t * d["z"]
            + post * (2 + 0.5 * d["x"] + d["z"])
            + 0.1 * np.sin(5.1 * u + 3.7 * t)
        )
        return d if balanced else d[~((t == 5) & (d["z"] > 0.3) & (u % 4 != 0))]

    def _fit(self, d, weighted=False, outcome="y", **kw):
        params = {k: kw.pop(k) for k in ("method", "control_group", "cohort_shares") if k in kw}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return WooldridgeDiD(**params).fit(
                d, outcome, "unit", "t", "g", survey_design=self.DESIGN if weighted else None, **kw
            )

    @staticmethod
    def _cells(fit):
        return {
            (int(g), int(t)): v["att"] for (g, t), v in fit.group_time_effects.items() if t >= g
        }

    @pytest.mark.skipif(not COVARIATES_GOLDEN.is_file(), reason="etwfe reference values missing")
    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("balanced", [True, False])
    @pytest.mark.parametrize("kind, x", KINDS)
    def test_matches_etwfe(self, kind, x, balanced, weighted, monkeypatch):
        """The ATTs, and the part of the standard error that etwfe has.

        etwfe takes the covariates of the sample and the cohort shares as given. Ours is larger,
        because both are a sample too.
        """
        golden = json.loads(COVARIATES_GOLDEN.read_text())
        case = dict(balanced=balanced, covariate=x)
        fit = self._fit(self._panel(balanced), weighted, **{kind: [x]})
        expected = {
            (c["g"], c["t"]): c["att"]
            for c in golden["cells"]
            if case.items() <= c.items() and c["weighted"] == weighted
        }
        cells = self._cells(fit)
        assert cells.keys() == expected.keys() and len(expected) == 5
        for cell in expected:
            assert cells[cell] == pytest.approx(expected[cell], abs=1e-7)
        if not weighted:
            (overall,) = [c for c in golden["overall"] if case.items() <= c.items()]
            assert fit.att == pytest.approx(overall["att"], abs=1e-7)
            assert fit.se > 1.05 * overall["se"]  # 10 to 42% larger on these panels
            _given_covariates(monkeypatch)
            given = self._fit(self._panel(balanced), cohort_shares="fixed", **{kind: [x]})
            assert given.att == fit.att
            assert given.se == pytest.approx(overall["se"], rel=1e-5)

    @pytest.mark.parametrize("control_group", ["not_yet_treated", "never_treated"])
    @pytest.mark.parametrize("path", ["last periods", "trend", "one early period"])
    @pytest.mark.parametrize("kind", ["exovar", "xtvar", "xgvar"])
    def test_a_covariate_that_moves_differently_between_cohorts(self, kind, path, control_group):
        """The path of the covariate is given: it is the same with and without the
        treatment (W2025 Eq. 10.1). With ``xtvar`` the ATTs were 2.87 and 3.03 for a
        true 2, because the centred covariate stood in for the raw one."""
        rng = np.random.default_rng(1)
        d = pd.DataFrame([(u, t) for u in range(200) for t in range(1, 6)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 100, 4, 0)
        treated, t = d["g"] > 0, d["t"]
        moves = {"last periods": t >= 4, "trend": 0.2 * t, "one early period": t == 2}[path]
        d["x"] = rng.normal(size=len(d)) + treated * moves + 1.0 * (t == 1)
        d["y"] = rng.normal(size=200)[d["unit"]] + 0.3 * t + d["x"] + 2 * (treated & (t >= 4))
        cells = self._cells(self._fit(d, control_group=control_group, **{kind: ["x"]}))
        assert cells == pytest.approx({(4, 4): 2.0, (4, 5): 2.0}, abs=1e-8)

    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("kind, x", KINDS)
    @pytest.mark.parametrize("method", ["poisson", "logit"])
    def test_nonlinear_fits_recover_the_effect(self, method, kind, x, weighted):
        """An outcome equal to its mean is fitted exactly, so the effects are known."""
        d = self._panel()
        post = (d["g"] > 0) & (d["t"] >= d["g"])
        index = -0.4 + 0.1 * d["t"] + 0.2 * (d["g"] == 3) + 0.6 * d[x]
        mean = np.exp if method == "poisson" else lambda v: 1 / (1 + np.exp(-v))
        d["m"] = mean(index + 0.4 * post)
        effect = d["m"] - mean(index)
        cells = self._cells(self._fit(d, weighted, "m", method=method, **{kind: [x]}))
        assert len(cells) == 5
        for (g, t), att in cells.items():
            s = (d["g"] == g) & (d["t"] == t)
            weights = d.loc[s, "w"] if weighted else None
            assert att == pytest.approx(np.average(effect[s], weights=weights), abs=1e-6)

    @pytest.mark.parametrize("kind, x", KINDS)
    @pytest.mark.parametrize("method", ["ols", "poisson", "logit"])
    def test_integer_weights_equal_repeated_units(self, method, kind, x):
        d = self._panel()
        rng = np.random.default_rng(2)
        d["w"] = np.clip(np.round(2 * np.exp(0.8 * d["z"])), 1, 8)  # related to the effect
        if method == "poisson":
            d["y"] = rng.poisson(np.exp(0.2 + 0.2 * d["x"]))
        elif method == "logit":
            d["y"] = 1.0 * (rng.random(len(d)) < 1 / (1 + np.exp(-0.3 * d["x"])))
        many = d.loc[d.index.repeat(d["w"].astype(int))].copy()
        copy = many.groupby(["unit", "t"]).cumcount()
        many = many.assign(unit=many["unit"] * 100 + copy, w=1.0).reset_index(drop=True)
        weighted = self._cells(self._fit(d, True, method=method, **{kind: [x]}))
        repeated = self._cells(self._fit(many, True, method=method, **{kind: [x]}))
        assert weighted == pytest.approx(repeated, abs=1e-8)

    @pytest.mark.parametrize("kind, x", KINDS)
    def test_rows_with_zero_weight_do_not_move_the_cells(self, kind, x):
        d = self._panel()
        out = (d["unit"] % 6 == 1) & (d["t"] == 5)  # half of cohort 3 in one period
        d.loc[out, "w"] = 0.0
        moved = d.copy()
        moved.loc[out, x] += 10.0
        before = self._cells(self._fit(d, True, **{kind: [x]}))
        after = self._cells(self._fit(moved, True, **{kind: [x]}))
        assert after == pytest.approx(before, abs=1e-8)

    @pytest.mark.parametrize("kind, x", KINDS)
    def test_weighted_standard_errors_equal_a_dummy_regression(self, kind, x):
        """Weighted least squares with explicit dummies and the linearized variance
        over units, on an unbalanced panel that has rows with zero weight.

        A row counts through its score and through the covariate mean of its cell.
        """
        d = self._panel(balanced=False).reset_index(drop=True)
        d.loc[(d["unit"] % 6 == 1) & (d["t"] == 5), "w"] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = WooldridgeDiD(cohort_shares="fixed").fit(
                d,
                "y",
                "unit",
                "t",
                "g",
                survey_design=SurveyDesign(weights="w", psu="unit"),
                **{kind: [x]},
            )

        cov, w = d[x].to_numpy(), d["w"].to_numpy()
        pairs = [(3, 3), (3, 4), (3, 5), (4, 4), (4, 5)]
        inside = [((d["g"] == g) & (d["t"] == t)).to_numpy() for g, t in pairs]
        cols = [1.0 * c for c in inside]
        cols += [c * (cov - np.average(cov[c], weights=w[c])) for c in inside]
        cols += [cov] + [cov * (d["g"] == g) for g in (3, 4)]
        cols += [cov * (d["t"] == t) for t in range(2, 6)]
        cols += [1.0 * (d["t"] == t) for t in range(2, 6)]
        cols += [1.0 * (d["unit"] == u) for u in range(120)]
        X = np.column_stack(cols)
        bread = np.linalg.pinv(X.T @ (w[:, None] * X), rcond=1e-11, hermitian=True)
        beta = bread @ X.T @ (w * d["y"].to_numpy())
        influence = (X * (w * (d["y"].to_numpy() - X @ beta))[:, None]) @ bread[:, :5]
        for k, c in enumerate(inside):
            influence[:, k] += w * cols[5 + k] * beta[5 + k] / w[c].sum()
        totals = pd.DataFrame(influence).groupby(d["unit"]).sum().to_numpy()
        totals = totals - totals.mean(axis=0)
        n = len(totals)
        V = n / (n - 1) * totals.T @ totals
        for k, (g, t) in enumerate(pairs):
            cell = fit.group_time_effects[(g, t)]
            assert cell["att"] == pytest.approx(beta[k], abs=1e-8)
            assert cell["se"] == pytest.approx(np.sqrt(V[k, k]), rel=1e-6)
        totals = np.array([w[c].sum() for c in inside])  # cells are averaged by weight
        share = totals / totals.sum()
        assert fit.att == pytest.approx(share @ beta[:5], abs=1e-8)
        assert fit.se == pytest.approx(np.sqrt(share @ V[:5, :5] @ share), rel=1e-6)

    def test_a_covariate_named_twice_enters_once(self):
        d = self._panel()
        once = self._fit(d, xtvar=["x"])
        twice = self._fit(d, xtvar=["x"], xgvar=["x"])
        assert (twice.att, twice.se) == (once.att, once.se)


class TestCovariateLeavesCellUnidentified:
    """A kept cell whose effect depends on which tied column was removed is refused.

    Before the check, the first panel gave ATT = 2.0 or 0.5 depending on the units
    of the covariate, for a true effect of 2.
    """

    METHODS = [("ols", "y"), ("poisson", "count"), ("logit", "share")]
    REFUSED = r"not identified: \({}, {}\).*jointly collinear"

    @staticmethod
    def _panel(x_period_1=0.5, x_treated_mean=0.0):
        """40 treated (period 2) and 40 never-treated units; x = +-4 in period 2."""
        d = pd.DataFrame([(u, t) for u in range(80) for t in (1, 2)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 40, 2, 0)
        treated, late = d["g"] > 0, d["t"] == 2
        sign = np.where(d["unit"] % 2 == 0, 4.0, -4.0)
        d["x"] = np.where(late, sign + x_treated_mean * treated, x_period_1 * treated)
        d["w"] = 1.0 + d["unit"] % 3
        noise = 0.05 * np.where(d["unit"] % 4 < 2, 1.0, -1.0) * late
        d["y"] = 3 * d["x"] + 2 * (treated & late) + noise
        index = -0.2 + 0.3 * d["x"] + 0.5 * (treated & late)
        d["count"], d["share"] = np.exp(index), 1 / (1 + np.exp(-index))
        return d

    @staticmethod
    def _fit(d, y, covariates, kind="xtvar", survey_design=None, **config):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return WooldridgeDiD(**config).fit(
                d, y, "unit", "t", "g", survey_design=survey_design, **{kind: covariates}
            )

    @pytest.mark.parametrize("scale", [1.0, 0.1, 0.01, -1.0])
    @pytest.mark.parametrize("kind", ["exovar", "xtvar", "xgvar"])
    @pytest.mark.parametrize("method, y", METHODS)
    def test_refused_in_any_units(self, method, y, kind, scale):
        d = self._panel()
        d["x"] *= scale
        for action in ("silent", "warn"):
            with pytest.raises(ValueError, match=self.REFUSED.format(2, 2)):
                self._fit(d, y, ["x"], kind, method=method, rank_deficient_action=action)

    @pytest.mark.parametrize("method, y", METHODS)
    def test_refused_with_weights_and_a_large_level(self, method, y):
        d = self._panel()
        d["x"] += 1000.0
        design = SurveyDesign(weights="w")
        with pytest.raises(ValueError, match=self.REFUSED.format(2, 2)):
            self._fit(d, y, ["x"], survey_design=design, method=method)

    @pytest.mark.parametrize("level", [2.0**36, 2.0**44])
    @pytest.mark.parametrize("vcov_type", ["hc1", "hc2"])
    @pytest.mark.parametrize("method, y", METHODS)
    def test_refused_at_a_very_large_level(self, method, y, vcov_type, level):
        # The covariate terms were dropped as absorbed, which hid the tie (OLS ATT 0.5)
        if method != "ols" and vcov_type != "hc1":
            pytest.skip("OLS only")
        d = self._panel()
        d["x"] += level
        with pytest.raises(ValueError, match=self.REFUSED.format(2, 2)):
            self._fit(
                d, y, ["x"], method=method, vcov_type=vcov_type, rank_deficient_action="silent"
            )

    @pytest.mark.parametrize("method, y", METHODS)
    def test_refused_when_the_tie_combines_removed_columns(self, method, y):
        # x3 - x2 is a multiple of the cell, but x1, x2 and x3 are so close that x2 and
        # x3 are both removed, and neither is an exact combination of the kept columns
        d = pd.DataFrame([(u, t) for u in range(64) for t in (1, 2)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 32, 2, 0)
        cell = 1.0 * ((d["g"] > 0) & (d["t"] == 2))
        bit = [np.where((d["unit"] // 2**k) % 2 == 0, 1.0, -1.0) for k in range(3)]
        d["x1"] = np.where(d["t"] == 1, bit[0], bit[1])
        d["x2"] = d["x1"] + 2.0**-25 * bit[2]
        d["x3"] = d["x2"] + 2.0**-29 * cell
        index = 0.1 + 0.2 * d["x1"] + 0.1 * bit[2] + 0.5 * cell
        d["y"], d["count"], d["share"] = index, np.exp(index), 1 / (1 + np.exp(-index))
        with pytest.raises(ValueError, match=self.REFUSED.format(2, 2)):
            self._fit(d, y, ["x1", "x2", "x3"], method=method, rank_deficient_action="silent")

    @pytest.mark.parametrize("scale, level", [(1e-3, 0), (1e-6, 0), (1e6, 0), (1, 1e3), (1, 1e7)])
    @pytest.mark.parametrize("kind", ["exovar", "xtvar", "xgvar"])
    @pytest.mark.parametrize("method", ["poisson", "logit"])
    @pytest.mark.parametrize("demean", [True, False])
    def test_units_and_level_do_not_change_a_nonlinear_fit(
        self, demean, method, kind, scale, level
    ):
        # The Poisson solver stopped early (0.87 for a true effect of 2 at x * 0.001) (#1068)
        d = pd.DataFrame([(u, t) for u in range(120) for t in (1, 2)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 60, 2, 0)
        d["x"] = np.where((d["unit"] < 40) | (d["unit"] >= 100), 1.0, -1.0)
        treated, late = d["g"] > 0, d["t"] == 2
        d["y"] = np.select([treated & late, ~treated & ~late & (d["x"] < 0)], [4.0, 1.0], 2.0)
        d.loc[~treated & ~late & (d["x"] > 0), "y"] = 4.0
        expected = 2.0
        if method == "logit":
            d["y"] /= 5
            expected = self._fit(d, "y", ["x"], kind, method=method).att
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # in particular no non-convergence
            # The model explains the outcome exactly, so there is no standard error
            warnings.filterwarnings("ignore", message=".*at the rounding level of the outcome")
            if level == 1e7:  # the level itself is reported (input contract IC-27)
                warnings.filterwarnings("ignore", message=".*standard deviations from zero")
            res = WooldridgeDiD(method=method, demean_covariates=demean).fit(
                d.assign(x=d["x"] * scale + level), "y", "unit", "t", "g", **{kind: ["x"]}
            )
        np.testing.assert_allclose(res.att, expected, rtol=1e-6)

    @pytest.mark.parametrize("kind", ["exovar", "xtvar", "xgvar"])
    def test_a_small_panel_with_full_dummies(self, kind):
        # 42 columns on 40 rows, of rank 32: the fit raised before reducing the rank
        rng = np.random.default_rng(0)
        d = pd.DataFrame([(u, t) for u in range(20) for t in (1, 2)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 10, 2, 0)
        names = [f"z{j}" for j in range(5)]
        Z = rng.normal(size=(20, 5))
        d[names] = Z[d["unit"]]
        cell = 1.0 * ((d["g"] > 0) & (d["t"] == 2)).to_numpy()
        late = 1.0 * (d["t"] == 2).to_numpy()
        d["y"] = np.sin(d["unit"]) + 2 * cell + 0.3 * d["z0"] * late + 0.1 * rng.normal(size=40)
        res = self._fit(d, "y", names, kind, vcov_type="classical")

        X = d[names].to_numpy()
        centred = X - Z[:10].mean(axis=0)
        units = pd.get_dummies(d["unit"]).to_numpy(dtype=float)
        design = np.column_stack([cell, cell[:, None] * centred, late, late[:, None] * X, units])
        inverse = np.linalg.pinv(design.T @ design)
        beta = inverse @ design.T @ d["y"].to_numpy()
        rss = ((d["y"].to_numpy() - design @ beta) ** 2).sum()
        rank = np.linalg.matrix_rank(design)
        assert rank == 32
        se = np.sqrt(rss / (40 - rank) * inverse[0, 0])
        np.testing.assert_allclose([res.att, res.se], [beta[0], se], rtol=1e-8)

        # The columns left out follow rank_deficient_action
        with pytest.warns(UserWarning, match="leaving out 10 covariate columns"):
            WooldridgeDiD(vcov_type="classical").fit(d, "y", "unit", "t", "g", **{kind: names})
        with pytest.raises(ValueError, match="Fewer observations"):
            self._fit(d, "y", names, kind, vcov_type="classical", rank_deficient_action="error")

    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("cluster", ["unit", None])
    def test_a_small_panel_with_every_dummy_in_the_default_fit(self, cluster, weighted):
        # More columns than the 54 rows until the redundant dummies are left out (#1231)
        rng = np.random.default_rng(3)
        d = pd.DataFrame([(u, t) for u in range(18) for t in (1, 2, 3)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] >= 9, 2, 0)
        d["industry"] = d["unit"] % 9 // 2 % 4
        d["region"] = (d["unit"] % 9 + 1) // 2
        d["w"] = 1.0 + d["unit"] % 3
        cell = 1.0 * ((d["g"] > 0) & (d["t"] >= 2))
        d["y"] = np.sin(d["unit"]) + 0.3 * d["t"] + cell * (1 + 0.2 * d["industry"])
        d["y"] += 0.1 * d["t"] * d["region"] + 0.1 * rng.normal(size=len(d))

        def fit(drop_first, **kwargs):
            dummies = pd.get_dummies(
                d, columns=["industry", "region"], dtype=float, drop_first=drop_first
            )
            names = [c for c in dummies if c.startswith(("industry_", "region_"))]
            design = SurveyDesign(weights="w", psu="unit") if weighted else None
            return WooldridgeDiD(cluster=cluster, **kwargs).fit(
                dummies, "y", "unit", "t", "g", exovar=names, survey_design=design
            )

        with pytest.warns(UserWarning, match=r"leaving out \d+ covariate columns"):
            every = fit(False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            one_less = fit(True)
        np.testing.assert_allclose([every.att, every.se], [one_less.att, one_less.se], rtol=1e-8)
        assert np.isfinite(every.se) and every.se > 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit(False, rank_deficient_action="silent")
        assert not [w for w in caught if "leaving out" in str(w.message)]
        with pytest.raises(ValueError, match="Fewer observations"):
            fit(False, rank_deficient_action="error")

    @pytest.mark.parametrize("vcov_type", ["classical", "hc2", "hc2_bm"])
    def test_a_small_panel_with_redundant_time_varying_covariates(self, vcov_type):
        # 42 columns on 40 rows: every column varies within units, but the rank is lower
        d = pd.DataFrame([(u, t) for u in range(20) for t in (1, 2)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 10, 2, 0)
        cell, late = 1.0 * ((d["g"] > 0) & (d["t"] == 2)), 1.0 * (d["t"] == 2)
        names = [f"z{j}" for j in range(5)]
        for j, name in enumerate(names):
            sign = np.where(d["unit"] % 2 == 0, 1.0, -1.0)
            d[name] = d["t"] * sign * (d["unit"] % 10 // 2 == j)
        # Five coordinates of opposite signs per arm: the residuals are +-0.05 (j - 2)
        d["y"] = 2 * cell + 0.2 * late + 0.3 * d["z0"] + 0.1 * (d["unit"] % 10 // 2 - 2) * late
        with pytest.warns(UserWarning, match="leaving out 10 covariate columns"):
            res = WooldridgeDiD(vcov_type=vcov_type).fit(d, "y", "unit", "t", "g", xgvar=names)
        np.testing.assert_allclose(res.att, 2.0, atol=1e-10)
        if vcov_type == "classical":
            np.testing.assert_allclose(res.se, 0.1, rtol=1e-8)

        # The indicators of all five categories fit like four of them
        rng = np.random.default_rng(2)
        category = rng.permuted(np.tile(np.arange(5), (8, 1)), axis=1).ravel()
        for j, name in enumerate(names):
            d[name] = 1.0 * (category == j)
        d["y"] = np.sin(d["unit"]) + 2 * cell + 0.1 * rng.normal(size=40)
        full = self._fit(d, "y", names, "xgvar", vcov_type=vcov_type)
        four = self._fit(d, "y", names[:4], "xgvar", vcov_type=vcov_type)
        np.testing.assert_allclose([full.att, full.se], [four.att, four.se], rtol=1e-8)
        # The ATT is identified, the effect of each category is not. So the variance of the
        # covariate mean is not known; "classical" does not need it.
        assert np.isfinite(full.se) == (vcov_type == "classical")

        # A tie with the treatment cell is still refused
        d["z4"] = d["z3"] + cell
        with pytest.raises(ValueError, match="not identified|Fewer observations"):
            self._fit(d, "y", names, "xgvar", vcov_type=vcov_type)

    @pytest.mark.parametrize("code", [-9999.0, 9999.0, 1e8])
    @pytest.mark.parametrize("method", ["poisson", "logit", "ols"])
    def test_a_missing_value_code_on_a_row_with_zero_weight(self, method, code):
        # exp overflowed in the Poisson counterfactual of a row that has no weight, and
        # an extreme value made the rank checks drop columns
        rng = np.random.default_rng(0)
        d = pd.DataFrame([(u, t) for u in range(200) for t in (1, 2)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 100, 2, 0)
        d["x"] = rng.normal(size=400)
        cell = (d["g"] > 0) & (d["t"] == 2)
        index = 0.1 + 0.5 * d["x"] + (0.3 + 0.3 * d["x"]) * cell
        d["y"] = 1.0 * (rng.random(400) < 0.5) if method == "logit" else rng.poisson(np.exp(index))
        d["w"] = 1.0 + d["unit"] % 3
        d.loc[(d["unit"] == 5) & (d["t"] == 2), "w"] = 0.0
        fits = []
        for value in (0.0, code):
            d.loc[(d["unit"] == 5) & (d["t"] == 2), "x"] = value
            res = WooldridgeDiD(method=method).fit(
                d, "y", "unit", "t", "g", xtvar=["x"], survey_design=SurveyDesign(weights="w")
            )
            fits.append([res.att, res.se])
        np.testing.assert_allclose(fits[1], fits[0], rtol=1e-8)

    def test_poisson_counterfactual_of_a_row_with_a_tiny_fitted_mean(self):
        # A row with a fitted index near -690: the index was clipped at -500 before the
        # treatment block was removed, which gave an untreated index near 190
        d = pd.DataFrame([(u, t) for u in range(80) for t in (1, 2)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 40, 2, 0)
        d["x"] = np.where(d["unit"] % 2 == 0, 0.0, 0.001)
        d.loc[d["unit"].isin([5, 45]), "x"] = 0.3
        cell = (d["g"] > 0) & (d["t"] == 2)
        d["y"] = np.where(cell, np.select([d["x"] == 0, d["x"] < 0.1], [20.0, 2.0], 0.0), 3.0)
        d["y"] += np.where(cell & (d["x"] < 0.1), np.where(d["unit"] % 4 < 2, 1.0, -1.0), 0.0)
        res = WooldridgeDiD(method="poisson").fit(d, "y", "unit", "t", "g", xtvar=["x"])
        np.testing.assert_allclose(res.att, d.loc[cell, "y"].mean() - 3.0, rtol=1e-6)
        assert 0 < res.se < 10

    def test_poisson_predicts_only_for_rows_with_weight(self):
        # The covariate is near 0 before and near 1 after the treatment, so the untreated
        # prediction overflows at the median that stands in for a row without weight
        rng = np.random.default_rng(0)
        d = pd.DataFrame([(u, t) for u in range(200) for t in (1, 2)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 100, 2, 0)
        late = d["t"] == 2
        near = 0.002 * rng.uniform(-1, 1, size=400)
        d["x"] = near + late
        cell = (d["g"] > 0) & late
        untreated = np.exp(1 - 900 * near * late)
        d["y"] = np.where(cell, 3.0, untreated)
        d["w"] = 1.0
        d.loc[(d["unit"] == 5) & late, "w"] = 0.0
        res = WooldridgeDiD(method="poisson").fit(
            d, "y", "unit", "t", "g", xtvar=["x"], survey_design=SurveyDesign(weights="w")
        )
        np.testing.assert_allclose(res.att, 3 - untreated[cell & (d["w"] > 0)].mean(), rtol=1e-6)
        assert np.isfinite(res.se)

    def test_unequal_spread_within_cells_does_not_stop_the_poisson_solver(self):
        # A slope of 460 per unit in period 1: 200 capped steps gave 1.81 for a true 2 (#1068)
        rows = [
            (100 * arm + i, t, 2 * arm, 1 if i % 2 else -1, arm == 0 and t == 2 and i < 40)
            for arm in (0, 1)
            for i in range(60)
            for t in (1, 2)
        ]
        d = pd.DataFrame(rows, columns=["unit", "t", "g", "sign", "wide"])
        d["x"] = d["sign"] * np.where(d["wide"], 1.0, 0.0015)
        d["y"] = np.where(d["t"] == 1, np.where(d["sign"] < 0, 1.0, 4.0), 2.0 + d["g"])
        for scale in (1, 1.25, 1e-3):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                # The model explains the outcome exactly, so there is no standard error
                warnings.filterwarnings("ignore", message=".*at the rounding level of the outcome")
                res = WooldridgeDiD(method="poisson").fit(
                    d.assign(x=d["x"] * scale), "y", "unit", "t", "g", xtvar=["x"]
                )
            np.testing.assert_allclose(res.att, 2.0, rtol=1e-8)

    @pytest.mark.parametrize("value", [1.0, 40.0])
    @pytest.mark.parametrize("method", ["poisson", "logit"])
    def test_a_covariate_that_is_constant_within_a_cell(self, method, value):
        # Uncentred, its cell interaction is a multiple of the cell indicator, which was
        # then the column to go
        rng = np.random.default_rng(3)
        d = pd.DataFrame([(u, t) for u in range(300) for t in (1, 2, 3)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 100, 3, 0)
        d["x"] = np.round(rng.normal(size=len(d)), 2)
        cell = (d["g"] > 0) & (d["t"] == 3)
        d.loc[cell | ((d["unit"] >= 200) & (d["t"] == 3)), "x"] = value
        index = 0.1 + 0.3 * d["x"].clip(upper=2) + 0.4 * cell
        d["y"] = np.exp(index) if method == "poisson" else 1 / (1 + np.exp(-index))
        d["y"] *= 1 - 0.1 * rng.random(len(d))
        fits = [
            self._fit(d, "y", ["x"], method=method, demean_covariates=demean)
            for demean in (True, False)
        ]
        assert np.isfinite([fits[0].att, fits[0].se]).all()
        assert (fits[0].att, fits[0].se) == (fits[1].att, fits[1].se)

    @pytest.mark.parametrize("vcov_type", ["hc1", "hc2"])
    def test_refused_with_large_values_outside_the_tied_columns(self, vcov_type):
        # Four control rows do not enter the treated-only columns that are tied, so
        # their size does not blur the tie (ATT 0.5 before)
        d = self._panel()
        d["y"] -= 3 * d["x"] * (d["g"] == 0)
        d.loc[(d["unit"] >= 76) & (d["t"] == 2), "x"] *= 2.0**42
        with pytest.raises(ValueError, match=self.REFUSED.format(2, 2)):
            self._fit(d, "y", ["x"], vcov_type=vcov_type, rank_deficient_action="silent")

    @pytest.mark.parametrize("level", [2.0**35, -(2.0**40)])
    @pytest.mark.parametrize("weighted", [True, False])
    @pytest.mark.parametrize("method", ["ols", "poisson", "logit"])
    def test_the_level_of_a_covariate_does_not_change_the_fit(self, method, weighted, level):
        rng = np.random.default_rng(0)
        d = pd.DataFrame([(u, t) for u in range(200) for t in range(1, 6)], columns=["unit", "t"])
        d["g"] = np.select([d["unit"] < 60, d["unit"] < 120], [3, 4], 0)
        treated = (d["g"] > 0) & (d["t"] >= d["g"])
        # Quarter steps, so that the shifted values are exact
        d["x"] = np.round(4 * rng.normal(size=len(d)) + 2 * treated) / 4
        index = 0.2 * d["t"] + 0.5 * treated + 0.3 * d["x"]
        d["y"] = index + 0.2 * rng.normal(size=len(d))
        if method != "ols":
            d["y"] = np.exp(index) if method == "poisson" else 1 / (1 + np.exp(-index))
            d["y"] *= 1 - 0.1 * rng.random(len(d))
        d["w"] = 1.0 + d["unit"] % 3
        design = SurveyDesign(weights="w") if weighted else None
        config = dict(method=method, survey_design=design)
        base = self._fit(d, "y", ["x"], **config)
        moved = self._fit(d.assign(x=d["x"] + level), "y", ["x"], **config)
        np.testing.assert_allclose([moved.att, moved.se], [base.att, base.se], rtol=1e-6)

    def test_the_level_does_not_matter_with_unequal_weights(self):
        # Few treated units with a small weight each: their covariate terms were
        # dropped as absorbed at this level (ATT 3.04 instead of 2.02)
        rng = np.random.default_rng(1)
        d = pd.DataFrame([(u, t) for u in range(100) for t in range(1, 5)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 10, 3, 0)
        treated = (d["g"] > 0) & (d["t"] >= 3)
        d["x"] = np.round(64 * (0.05 * rng.normal(size=len(d)) + 0.5 * treated)) / 64
        d["y"] = np.sin(d["unit"]) + 0.2 * d["t"] + 2 * treated + 2 * d["x"]
        d["y"] += 0.01 * rng.normal(size=len(d))
        d["w"] = np.where(d["unit"] < 10, 0.01, 1.0)
        design = SurveyDesign(weights="w")
        base = self._fit(d, "y", ["x"], survey_design=design)
        moved = self._fit(d.assign(x=d["x"] + 2.0**40), "y", ["x"], survey_design=design)
        np.testing.assert_allclose([moved.att, moved.se], [base.att, base.se], rtol=1e-9)

    def test_uncentred_covariates_keep_the_effect_at_zero(self):
        # demean_covariates=False: a cell coefficient is the effect at x = 0, so a
        # shift of x by c moves it by c times the slope of the cell interaction
        d = self._panel()
        d["x"] = np.cos(1.3 * d["unit"] + 2.1 * d["t"])
        d["y"] += 0.7 * d["x"] * ((d["g"] > 0) & (d["t"] == 2))
        at = [
            self._fit(d.assign(x=d["x"] + c), "y", ["x"], demean_covariates=False).att
            for c in (0.0, 1.0, 3.0)
        ]
        slope = at[0] - at[1]
        assert abs(slope) > 0.5
        np.testing.assert_allclose(at[0] - at[2], 3 * slope, rtol=1e-8)

    def test_a_unit_constant_covariate_with_a_large_level_is_still_absorbed(self):
        d = self._panel()
        d["x"] = 1e11 + np.sin(d["unit"])
        with pytest.warns(UserWarning, match="collinear with the absorbed fixed effects"):
            res = WooldridgeDiD().fit(d, "y", "unit", "t", "g", exovar=["x"])
        ref = self._fit(d.assign(x=np.sin(d["unit"])), "y", ["x"], "exovar")
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-4)

    @pytest.mark.parametrize("scale", [1.0, 0.01, 1e-6])
    @pytest.mark.parametrize("weighted", [True, False])
    def test_refused_when_demeaning_iterates(self, weighted, scale):
        # Weights that change over time, or missing rows: the first pass alone left
        # the tie inexact (ATT 1.252 with SE 3476 at 0.01 * x in the weighted case)
        d = self._panel()
        d["w"] = 10 ** np.random.default_rng(163).uniform(-1, 1, len(d))
        d["x"] *= scale
        design = SurveyDesign(weights="w") if weighted else None
        if not weighted:
            d = d[np.random.default_rng(3).random(len(d)) > 0.3]
        with pytest.raises(ValueError, match=self.REFUSED.format(2, 2)):
            self._fit(d, "y", ["x"], survey_design=design)

    @pytest.mark.parametrize("column", ["unit", "t", "y"])
    @pytest.mark.parametrize("name", ["_y", "_y_demeaned", "y_demeaned", "_x0", "_unit", "_time"])
    def test_column_names_do_not_change_the_fit(self, column, name):
        d = self._panel()
        d["x"] = np.cos(1.3 * d["unit"] + 2.1 * d["t"])
        names = {"y": "y", "unit": "unit", "t": "t", column: name}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WooldridgeDiD().fit(
                d.rename(columns={column: name}),
                names["y"],
                names["unit"],
                names["t"],
                "g",
                xtvar=["x"],
            )
        base = self._fit(d, "y", ["x"])
        assert (res.att, res.se) == (base.att, base.se)

    def test_refused_with_full_dummies(self):
        with pytest.raises(ValueError, match=self.REFUSED.format(2, 2)):
            self._fit(self._panel(), "y", ["x"], vcov_type="hc2")

    @pytest.mark.parametrize("method, y", METHODS)
    def test_a_covariate_that_varies_only_by_period(self, method, y):
        d = self._panel()
        d["g"] = np.where(d["unit"] < 40, 3, 4)
        d = pd.concat([d.assign(t=d["t"] + k) for k in (0, 2)], ignore_index=True)
        d["x"] = 1.0 * (d["t"] >= 3)
        # Either check may report it: which tied column goes is up to the pivoting
        with pytest.raises(ValueError, match=r"not identified.*: \(3, 3\)"):
            self._fit(d, y, ["x"], method=method)

    def test_a_common_trend_with_never_treated_controls(self):
        rng = np.random.default_rng(0)
        d = pd.DataFrame([(u, t) for u in range(60) for t in range(1, 6)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 30, 4, 0)
        d["age"] = rng.integers(20, 60, size=60)[d["unit"]] + d["t"]
        d["y"] = 0.1 * d["age"] + 2.0 * ((d["g"] > 0) & (d["t"] >= 4)) + rng.normal(size=300) / 50
        with pytest.raises(ValueError, match="not identified"):
            self._fit(d, "y", ["age"], control_group="never_treated")
        # The default comparison group has no pre-treatment cells to span a trend
        assert self._fit(d, "y", ["age"]).att == pytest.approx(2.0, abs=0.02)

    @pytest.mark.parametrize("method, y", METHODS)
    def test_a_tie_that_misses_the_effects_is_accepted(self, method, y):
        d = self._panel()
        d["x"] = np.cos(1.3 * d["unit"] + 2.1 * d["t"])
        d["twin"] = 1.0 - 3.0 * d["x"]  # every column of the twin is redundant
        one = self._fit(d, y, ["x"], method=method)
        both = self._fit(d, y, ["x", "twin"], method=method)
        assert both.att == pytest.approx(one.att, abs=1e-7)
        assert both.se == pytest.approx(one.se, rel=1e-5)

    def test_nonlinear_needs_every_observation_of_the_cell(self):
        # x is zero in period 1 and has mean zero in the treated cell, so D_g x X
        # repeats the cell x covariate term. The OLS cell coefficient does not
        # involve that tie; the logit and Poisson counterfactuals do.
        d = self._panel(x_period_1=0.0)
        for scale in (1.0, 0.1, 10.0):
            res = self._fit(d.assign(x=scale * d["x"]), "y", ["x"])
            assert res.att == pytest.approx(2.0, abs=1e-8)
        for method, y in self.METHODS[1:]:
            with pytest.raises(ValueError, match=self.REFUSED.format(2, 2)):
                self._fit(d, y, ["x"], method=method)


class TestPoissonUnitsAndZeroCounts:
    """Poisson ATTs in any units, and with groups of observations that are all zero."""

    KW = dict(outcome="y", unit="unit", time="period", first_treat="first_treat")

    @staticmethod
    def _panel(seed=1, n_units=120):
        df = generate_staggered_data(n_units=n_units, n_periods=6, seed=seed)
        rng = np.random.default_rng(seed + 10)
        df["x"] = rng.normal(size=n_units)[df["unit"]]
        df["w"] = rng.uniform(0.5, 2, n_units)[df["unit"]]
        df["y"] = rng.poisson(np.exp(1 + 0.2 * df["x"] + 0.4 * df["treated"])).astype(float)
        return df

    def _zeros(self, df, where):
        cohort, period = df["first_treat"], df["period"]
        first = min(cohort[cohort > 0])
        rows = {
            "treated cell": (cohort == first) & (period == first),
            "cohort": cohort == first,
            "cohort before treatment": (cohort == first) & (period < first),
            "controls in the last period": (cohort == 0) & (period == period.max()),
            "first period": period == 0,
            "never-treated": cohort == 0,
        }[where]
        return df.assign(y=np.where(rows, 0.0, df["y"]))

    def _fit(self, df, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return WooldridgeDiD(method="poisson").fit(df, **self.KW, **kwargs)

    @pytest.mark.parametrize(
        "change", [lambda x: x * 1e-3, lambda x: x * 1e-6, lambda x: x + 1e3, lambda x: x + 1e5]
    )
    def test_covariate_units_and_level(self, change, monkeypatch):
        # The example of issue #1068, whose ATT fell from 0.94 to nearly zero.
        df = generate_staggered_data(n_units=120, n_periods=8, seed=1)
        df["x"] = np.random.default_rng(5).normal(size=120)[df["unit"]]
        mean = np.exp(1 + 0.3 * df["x"] + 0.4 * df["treated"])
        df["y"] = np.random.default_rng(6).poisson(mean)

        def fit():
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                # The largest shift is just above the limit of the input contract's IC-27
                warnings.filterwarnings(
                    "ignore", message=".*about 1e.05 standard deviations from zero"
                )
                return WooldridgeDiD(method="poisson", cohort_shares="fixed").fit(
                    df.assign(x=change(df["x"])), exovar=["x"], **self.KW
                )

        res = fit()
        assert res.att == pytest.approx(0.9411268237, abs=1e-8)
        # 0.2100 at given covariates; the rest is the sampling error of their means
        assert res.se == pytest.approx(0.2242978354, abs=1e-5)
        _given_covariates(monkeypatch)
        assert fit().se == pytest.approx(0.2099669459, abs=1e-5)

    @pytest.mark.parametrize("zeros", [None, "treated cell"])
    @pytest.mark.parametrize("scale", [1e-6, 1e3, 1e6])
    def test_valid_fits_are_not_refused_in_any_outcome_units(self, zeros, scale):
        for seed in range(12):
            df = self._panel(seed, n_units=80)
            df = self._zeros(df, zeros) if zeros else df
            base = self._fit(df, exovar=["x"])
            res = self._fit(df.assign(y=df["y"] * scale), exovar=["x"])
            assert res.att / scale == pytest.approx(base.att, rel=1e-7, abs=1e-8)
            assert res.se / scale == pytest.approx(base.se, rel=1e-6)

    @pytest.mark.parametrize("survey", [False, True])
    @pytest.mark.parametrize(
        "where",
        [
            "treated cell",
            "cohort",
            "cohort before treatment",
            "controls in the last period",
            "first period",
        ],
    )
    def test_zero_counts_that_leave_the_att_identified(self, where, survey, monkeypatch):
        df = self._zeros(self._panel(), where)
        kwargs = {"survey_design": SurveyDesign(weights="w")} if survey else {}
        with pytest.warns(UserWarning, match="have only zero outcomes") as caught:
            base = WooldridgeDiD(method="poisson").fit(df, **self.KW, **kwargs)
        assert not any("converge" in str(w.message) for w in caught)
        assert not any("ill-conditioned" in str(w.message) for w in caught)
        assert np.isfinite(base.att) and base.se > 0

        # Neither the starting point nor the outcome's units may matter.
        solve = wooldridge_module.solve_poisson
        for shift in (-2.0, 3.0):

            def shifted(X, y, **kw):
                start = np.zeros(X.shape[1])
                start[0] = np.log(np.mean(y)) + shift
                return solve(X, y, init_beta=start, **kw)

            monkeypatch.setattr(wooldridge_module, "solve_poisson", shifted)
            res = self._fit(df.assign(y=df["y"] * 1e-4), **kwargs)
            monkeypatch.setattr(wooldridge_module, "solve_poisson", solve)
            for cell, effect in base.group_time_effects.items():
                got = res.group_time_effects[cell]
                assert got["att"] * 1e4 == pytest.approx(effect["att"], rel=1e-7, abs=1e-8)
                assert got["se"] * 1e4 == pytest.approx(effect["se"], rel=1e-6, abs=1e-6)

    def test_zero_counts_match_a_fit_without_those_rows(self):
        # An all-zero period says nothing about the other periods.
        df = self._zeros(self._panel(), "first period")
        full, without = self._fit(df), self._fit(df[df["period"] > 0])
        n, n_less = len(df), int((df["period"] > 0).sum())
        # Same scores and clusters; only the row count of the small-sample factor differs.
        # Columns: intercept, cells, cohort dummies, dummies of the 5 other periods.
        k = 1 + len(full.group_time_effects) + (df["first_treat"].nunique() - 1) + 4
        factor = np.sqrt((n - 1) / (n - k) / ((n_less - 1) / (n_less - k)))
        assert full.att == pytest.approx(without.att, rel=1e-8)
        assert full.se == pytest.approx(without.se * factor, rel=1e-4)

    @pytest.mark.parametrize("scale", [1.0, 1e-6])
    @pytest.mark.parametrize("survey", [False, True])
    def test_all_zero_never_treated_units_are_refused(self, scale, survey):
        # The later periods of the counterfactual rest on them alone.
        df = self._zeros(self._panel(), "never-treated")
        df["y"] *= scale
        df["w"] = np.where(df["first_treat"] == 0, 1e-6, 1.0)
        kwargs = {"survey_design": SurveyDesign(weights="w")} if survey else {}
        with pytest.raises(ValueError, match="counterfactual of .* is not identified"):
            self._fit(df, **kwargs)

    @staticmethod
    def _two_by_two(control, treated):
        rows = [
            (unit, period, 1 if unit >= 10 else 0, (treated if unit >= 10 else control)[period])
            for unit in range(20)
            for period in (0, 1)
        ]
        return pd.DataFrame(rows, columns=["unit", "period", "first_treat", "y"])

    def test_two_by_two_with_zero_means(self):
        # ATT = treated post - treated pre * control post / control pre
        with pytest.raises(ValueError, match=r"not identified: \(1, 1\)"):
            self._fit(self._two_by_two((0.0, 2.0), (2.0, 3.0)))
        assert self._fit(self._two_by_two((1.0, 0.0), (2.0, 3.0))).att == pytest.approx(3.0)
        assert self._fit(self._two_by_two((1.0, 2.0), (2.0, 0.0))).att == pytest.approx(-4.0)

    def test_small_positive_outcomes_are_not_treated_as_zero(self):
        res = self._fit(self._two_by_two((1.0, 1e10), (1e10, 1e10)))
        assert res.att == pytest.approx(1e10 - 1e20, rel=1e-6)

    @staticmethod
    def _two_period_panel(control, treated, x=None):
        """Units of (pre, post) outcomes; ``x`` holds the covariate per unit in that order."""
        rows = [
            (u, t, first, float(y[t - 1]))
            for u, (first, y) in enumerate([(0, c) for c in control] + [(2, d) for d in treated])
            for t in (1, 2)
        ]
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "y"])
        return df if x is None else df.assign(x=np.asarray(x, dtype=float)[df["unit"]])

    def test_zero_counterfactual_mean_is_exact(self):
        # The control post mean is zero, so the ATT is the treated post mean, 2.5, however
        # large the treated pre-period counts are.
        df = self._two_period_panel([(1, 0), (2, 0)] * 5, [(1e8, 2), (1e8, 3)] * 5)
        with pytest.warns(UserWarning, match="only zero outcomes"):
            res = WooldridgeDiD(method="poisson").fit(df, **self.KW)
        small = self._two_period_panel([(1, 0), (2, 0)] * 5, [(4, 2), (4, 3)] * 5)
        with pytest.warns(UserWarning, match="only zero outcomes"):
            expected = WooldridgeDiD(method="poisson").fit(small, **self.KW)
        assert res.att == pytest.approx(2.5, rel=1e-9)
        assert res.se == pytest.approx(expected.se, rel=1e-9)

    @pytest.mark.parametrize("outside", [1e-7, 1e-3])
    def test_covariate_just_outside_all_zero_controls(self, outside):
        x = np.linspace(0, 1, 10)
        units = ([(1, 0), (2, 0)] * 5, [(1, 2), (2, 4)] * 5)
        with pytest.warns(UserWarning, match="only zero outcomes"):
            inside = WooldridgeDiD(method="poisson").fit(
                self._two_period_panel(*units, x=np.r_[x, x]), exovar=["x"], **self.KW
            )
        assert inside.att == pytest.approx(3.0, rel=1e-9)
        beyond = self._two_period_panel(*units, x=np.r_[x, x[:-1], 1 + outside])
        with pytest.raises(ValueError, match=r"not identified: \(2, 2\)"):
            WooldridgeDiD(method="poisson").fit(beyond, exovar=["x"], **self.KW)

    @pytest.mark.parametrize("small", [1e-3, 1e-7])
    def test_small_weights_are_not_mistaken_for_zero_means(self, small):
        # Control-post outcomes (0, 1, 0) at x = (-1, 0, 1): the zeros on both sides hold the
        # slope at a finite value, however small their weights are.
        df = self._two_period_panel([(20, 0), (20, 1), (20, 0)] * 5, [(20, 20)] * 15)
        side = np.array([-1.0, 0.0, 1.0])[df["unit"] % 3]
        control_post = (df["first_treat"] == 0) & (df["period"] == 2)
        treated_post = (df["first_treat"] == 2) & (df["period"] == 2)
        # Flat outcomes before treatment identify the slope of each cohort there as zero.
        df["x"] = np.where(treated_post, 0.8, side)
        df["w"] = np.where(control_post & (side != 0), small, 1.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = WooldridgeDiD(method="poisson").fit(
                df, exovar=["x"], survey_design=SurveyDesign(weights="w"), **self.KW
            )
        assert not any("only zero outcomes" in str(w.message) for w in caught)
        assert res.att == pytest.approx(19.0, abs=0.01)
        # Only the slope is uncertain: variance 1/10, times 0.8 ** 2 and 60/59.
        assert res.se == pytest.approx(0.2551, abs=1e-3)

    @staticmethod
    def _with_covariate(df, control_pre, control_post, treated_pre, treated_post):
        """Add a time-varying covariate, given per unit for each arm and period."""
        parts = {(0, 1): control_pre, (0, 2): control_post, (2, 1): treated_pre}
        parts[(2, 2)] = treated_post
        df = df.assign(x=0.0, w=1.0)
        for (first, period), values in parts.items():
            df.loc[(df["first_treat"] == first) & (df["period"] == period), "x"] = values
        return df

    @pytest.mark.parametrize("survey", [False, True])
    def test_zero_counts_far_apart_in_the_covariate(self, survey, monkeypatch):
        """The full fit runs out of iterations here, but the ATT has a finite estimate."""
        x = np.tile([0.0, 0.01, 1.0], 4)
        low = np.repeat([0.0, 1.0, 0.0, 1.0], 3)
        control = list(zip(2 + low, np.where(x == 0, 4 + low, 0.0)))
        treated = list(zip(2 + low, np.tile([4.0, 9.0, 5.0], 4) + low))
        df = self._with_covariate(self._two_period_panel(control, treated), x, x, x, x)
        kwargs = dict(xtvar=["x"])
        if survey:
            kwargs["survey_design"] = SurveyDesign(weights="w")
        with pytest.warns(UserWarning, match="only zero outcomes"):
            res = WooldridgeDiD(method="poisson").fit(df, **self.KW, **kwargs)
        # The counterfactual mean is 4.5 at x = 0 and zero at the other two values.
        assert res.att == pytest.approx(6.5 - 4.5 / 3, rel=1e-9)
        # The effect is near 0 at x = 0 and 6 to 10 elsewhere, so the share of units at
        # x = 0 matters more than the noise does.
        assert res.se == pytest.approx(1.1586025 if survey else 1.2095711, rel=1e-6)
        # A row with a mean of zero carries no information, wherever its covariate is.
        zeros = (df["first_treat"] == 0) & (df["period"] == 2) & (df["y"] == 0)
        near = self._fit(df.assign(x=df["x"].mask(zeros, 1.0)), **kwargs)
        assert res.att == pytest.approx(near.att, rel=1e-9)
        assert res.se == pytest.approx(near.se, rel=1e-9)
        # The sandwich of the 7 coefficients the other rows determine, computed by hand.
        _given_covariates(monkeypatch)
        given = self._fit(df, **kwargs)
        assert given.se == pytest.approx(0.6391863 if survey else 0.6584238, rel=1e-6)

    @staticmethod
    def _two_covariates(width, z):
        """x varies by ``width`` where outcomes are positive; control zeros are at z = 1 only.

        The treated post-period has z at the given value and at 1.
        """
        sign = np.array([-1.0, 1.0, -1.0, 1.0])
        cells = {  # (cohort, period): x, z, y of four kinds of units, eight times each
            (0, 1): (width * sign, [-1, -1, 1, 1], [1, 2, 2, 1]),
            (0, 2): (sign * [width / 10, width / 10, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0]),
            (2, 1): (width * sign, [-1, -1, 1, 1], [1, 2, 2, 1]),
            (2, 2): (sign * [0.005, 0.005, 1, 1], [z, z, 1, 1], [4, 4, 4, 4]),
        }
        blocks = []
        for (first, period), columns in cells.items():
            block = pd.DataFrame({k: np.tile(v, 8) for k, v in zip("xzy", columns)}, dtype=float)
            if (first, period) == (2, 2):
                block["y"] += np.arange(32) // 4 % 2
            blocks.append(
                block.assign(unit=np.arange(32) + 100 * first, period=period, first_treat=first)
            )
        return pd.concat(blocks, ignore_index=True).assign(w=1.0)

    @pytest.mark.parametrize("survey", [False, True])
    def test_weak_slope_on_one_covariate_does_not_hide_separation_on_another(self, survey):
        """Positive outcomes barely identify the slope of x and leave that of z unbounded."""
        kwargs = {"survey_design": SurveyDesign(weights="w")} if survey else {}
        # Every counterfactual mean is zero, so only the treated post-period is uncertain.
        for z in (0.01, 1e-8):
            res = self._fit(self._two_covariates(0.1, z), xtvar=["x", "z"], **kwargs)
            assert res.att == pytest.approx(4.5, abs=1e-8)
            assert res.se == pytest.approx(0.088736 if survey else 0.092816, abs=1e-6)
            # On the other side of z = 0 the counterfactual mean is unbounded.
            with pytest.raises(ValueError, match=r"is not identified: \(2, 2\)"):
                self._fit(self._two_covariates(0.1, -z), xtvar=["x", "z"], **kwargs)
        # Rounding could decide here, so there is no answer (it was 3.5 or 4 for either sign).
        for width, z in [(1e-5, 0.01), (1e-5, -0.01), (1e-4, 1e-8), (1e-4, 0.0), (1e-4, -1e-8)]:
            with pytest.raises(ValueError, match="cannot be determined numerically"):
                self._fit(self._two_covariates(width, z), xtvar=["x", "z"], **kwargs)

    def test_many_distinct_all_zero_rows_with_a_finite_estimate(self):
        """The search for a cancelling combination stays small with thousands of rows."""
        rng = np.random.default_rng(0)
        n, few, m = 3000, 100, 500
        x = np.r_[rng.uniform(-1, 1, n), np.zeros(few)]
        y = np.r_[np.zeros(n), rng.integers(1, 4, few)]
        parts = [(0, 1, rng.normal(size=n + few), rng.integers(1, 5, n + few)), (0, 2, x, y)]
        parts += [(2, t, rng.uniform(0.2, 0.8, m), rng.integers(1, 5, m) + t) for t in (1, 2)]
        df = pd.concat(
            pd.DataFrame(
                dict(unit=np.arange(len(v)) + 10**6 * g, period=t, first_treat=g, x=v, y=o)
            )
            for g, t, v, o in parts
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # zeros lie on both sides, so no estimate runs away
            res = WooldridgeDiD(method="poisson").fit(
                df.astype({"y": float}), xtvar=["x"], **self.KW
            )
        assert np.isfinite(res.att) and res.se > 0

    @pytest.mark.parametrize("survey", [False, True])
    def test_separated_rows_with_ordinary_fitted_means(self, survey):
        """Large pre-period counts let the solver stop while a separated row has a mean of 1."""
        n = 10_000
        blocks = []
        for first, size in ((0, 4), (2, n)):
            i = np.arange(size)
            pre = pd.DataFrame({"x": i % 2, "y": 1e6 * (1 + (i // 2) % 2)})
            post = pd.DataFrame({"x": 1e-7 * (1 + i % 2), "y": 4.0 + (i // 2) % 2})
            if first == 0:
                post = pd.DataFrame({"x": [0, 0, 1e-7, 1.0], "y": [2.0, 1.0, 0.0, 0.0]})
            for period, block in ((1, pre), (2, post)):
                block = block.assign(unit=i + first * n, period=period, first_treat=first, w=1.0)
                blocks.append(block)
        kwargs = {"survey_design": SurveyDesign(weights="w")} if survey else {}
        with pytest.warns(UserWarning, match="only zero outcomes"):
            res = WooldridgeDiD(method="poisson").fit(
                pd.concat(blocks, ignore_index=True), xtvar=["x"], **self.KW, **kwargs
            )
        # The counterfactual means are zero, so the ATT is the treated mean of 4.5, with the
        # standard error of a mean of 10,000 values 4 and 5.
        assert res.att == pytest.approx(4.5, abs=1e-8)
        assert res.se == pytest.approx(0.5 / np.sqrt(n), rel=1e-3)

    def test_sparse_counts_do_not_leave_separation_undecided(self):
        """The 46 positive outcomes determine one direction only weakly, which adds rounding."""
        rng = np.random.default_rng(133)
        n_units, n_periods = int(rng.integers(30, 150)), int(rng.integers(4, 8))
        df = generate_staggered_data(n_units=n_units, n_periods=n_periods, seed=133)
        x = np.exp(1.5 * rng.normal(size=(n_units, 2)))[:, 0]
        rng.uniform(size=n_units), rng.integers(5)  # draws that lead to these outcomes
        df["x"] = x[df["unit"]]
        z = (df["x"] - df["x"].mean()) / df["x"].std()
        df["y"] = rng.poisson(np.exp(-3 + 0.3 * z + 0.3 * df["treated"])).astype(float)
        assert (df["y"] > 0).sum() == 46
        with pytest.raises(ValueError, match=r"is not identified: \(2, 4\), \(2, 6\)"):
            self._fit(df, exovar=["x"])

    def test_non_convergence_without_separation_still_raises(self, monkeypatch):
        solve = wooldridge_module.solve_poisson
        monkeypatch.setattr(
            wooldridge_module, "solve_poisson", lambda X, y, **kw: solve(X, y, max_iter=1, **kw)
        )
        df = self._panel()
        assert (df["y"] == 0).any()
        with pytest.raises(ValueError, match="did not converge") as caught:
            self._fit(df, exovar=["x"])
        # A process pool has to be able to send the error back.
        assert str(pickle.loads(pickle.dumps(caught.value))) == str(caught.value)

    @pytest.mark.parametrize("survey", [False, True])
    def test_narrow_covariate_before_treatment_does_not_hide_extrapolation(self, survey):
        # x spans 0.1 before treatment and 1 after it. A treated unit at 1.001 lies outside
        # the range of the all-zero controls; one at 1 does not.
        grid = np.repeat(np.linspace(0, 1, 5), 2)
        df = self._two_period_panel([(1, 0), (2, 0)] * 5, [(1, 2), (2, 4)] * 5)
        kw = dict(self.KW, xtvar=["x"], survey_design=SurveyDesign(weights="w") if survey else None)
        est = WooldridgeDiD(method="poisson", demean_covariates=False)
        with pytest.warns(UserWarning, match="only zero outcomes"):
            res = est.fit(self._with_covariate(df, grid * 0.1, grid, grid * 0.1, grid), **kw)
        assert res.att == pytest.approx(3.0, rel=1e-9)
        beyond = np.r_[grid[:-1], 1.001]
        with pytest.raises(ValueError, match=r"not identified: \(2, 2\)"):
            est.fit(self._with_covariate(df, grid * 0.1, grid, grid * 0.1, beyond), **kw)
        # With a span of 2e-6, rounding hides which of the two it is.
        for x in (grid, beyond):
            with pytest.raises(ValueError, match="cannot be determined numerically"):
                est.fit(self._with_covariate(df, grid * 2e-6, grid, grid * 2e-6, x), **kw)

    @pytest.mark.parametrize("survey", [False, True])
    def test_treated_covariate_inside_the_range_of_all_zero_controls(self, survey):
        # The slope is weakly determined, but 0.25 and 0.75 lie well inside [0, 1], also when
        # one control has exactly that value.
        grid = np.repeat(np.linspace(0, 1, 5), 2)
        df = self._two_period_panel([(1, 0), (2, 0)] * 5, [(1, 2), (2, 4)] * 5)
        kwargs = {"survey_design": SurveyDesign(weights="w")} if survey else {}

        def fit(treated):
            data = self._with_covariate(df, grid * 0.02, grid, grid * 0.02, treated)
            return self._fit(data, xtvar=["x"], **kwargs)

        res = fit(np.repeat([0.25, 0.75, 0.25, 0.75, 0.5], 2))  # mean outcome 3 at each value
        assert res.att == pytest.approx(3.0, rel=1e-9)
        assert res.se == pytest.approx(0.3203 if survey else 0.3475, abs=1e-4)
        with pytest.raises(ValueError, match=r"not identified: \(2, 2\)"):
            fit(np.r_[np.full(9, 0.5), 1.01])

    @pytest.mark.parametrize("survey", [False, True])
    @pytest.mark.parametrize("pre_range", [0.001, 0.005, 0.02])
    def test_treated_covariate_at_the_edge_of_all_zero_controls(self, pre_range, survey):
        """Issue #1116: rounding must not decide, in either direction.

        Controls with only zero counts cover x in [0, 1], and the slope is weakly determined.
        The ATT is 3 for any treated x in that range, and unknown outside it.
        """
        x = np.linspace(0, 1, 1002) ** 4
        df = self._two_period_panel([(1, 0), (2, 0)] * 501, [(1, 2), (2, 4)] * 5)
        pre, pre_treated = np.linspace(0, pre_range, 1002), np.linspace(0, pre_range, 10)
        kwargs = {"survey_design": SurveyDesign(weights="w")} if survey else {}

        def fit(last, order=None):
            treated = np.r_[np.full(9, 0.45), last]
            data = self._with_covariate(df, pre, x, pre_treated, treated)
            if order is not None:
                data = data.sample(frac=1, random_state=order)
            return self._fit(data, xtvar=["x"], **kwargs).att

        for last in (0.0, 1e-9, 0.99, 0.99999, 0.999998, 1.0):
            assert fit(last) == pytest.approx(3.0, rel=1e-9)
        for order in range(3):
            assert fit(1.0, order) == pytest.approx(3.0, rel=1e-9)
            for outside in (-1e-7, 1 + 1e-7, 1.001):
                with pytest.raises(ValueError, match="cannot be determined|not identified"):
                    fit(outside, order)

    def test_zero_counts_that_repeat_a_weakly_determined_group(self):
        """A zero count in the span of the positive ones is not separated, whatever rounding."""
        rng = np.random.default_rng(0)
        parts = []
        for first, n in ((0, 1000), (2, 200), (3, 200), (4, 200)):
            for t in range(1, 5):
                x = rng.random(n)
                x = np.where(rng.random(n) < 0.6, np.round(x), x) * (0.02 if t == 1 else 1.0)
                y = rng.integers(0, 2, n) + 1.0
                if first == 0 and t > 1:
                    y = np.zeros(n)
                unit = np.arange(n) + 10**6 * first
                parts.append(pd.DataFrame(dict(unit=unit, period=t, first_treat=first, x=x, y=y)))
        df = pd.concat(parts)
        res = self._fit(df, xtvar=["x"])
        # In the last period only the all-zero controls are untreated: the mean there is zero.
        for g in (2, 3, 4):
            cell = df[(df["first_treat"] == g) & (df["period"] == 4)]
            assert res.group_time_effects[g, 4]["att"] == pytest.approx(cell["y"].mean(), rel=1e-9)
        assert all(0 < e["se"] < 1 for e in res.group_time_effects.values())

    def test_many_treated_values_reuse_the_same_controls(self, monkeypatch):
        calls = []
        solve = wooldridge_module.linprog
        monkeypatch.setattr(
            wooldridge_module, "linprog", lambda *a, **k: calls.append(1) or solve(*a, **k)
        )
        n, m = 1500, 300
        df = self._two_period_panel([(1, 0), (2, 0)] * (n // 2), [(1, 2), (2, 4)] * (m // 2))
        df = self._with_covariate(
            df,
            np.linspace(0, 0.02, n),
            np.linspace(0, 1, n),
            np.linspace(0, 0.02, m),
            np.linspace(0.3, 0.7, m),
        )
        assert self._fit(df, xtvar=["x"]).att == pytest.approx(3.0, rel=1e-9)
        assert len(calls) < 10

    def test_covariate_just_inside_the_range_of_many_all_zero_controls(self):
        n = 1002  # above the size where a linear program picks the rows to combine
        x = np.linspace(0, 1, n)
        df = self._two_period_panel([(1, 0), (2, 0)] * (n // 2), [(1, 2), (2, 4)] * 5)
        near = np.full(10, 1e-8)
        res = self._fit(self._with_covariate(df, x, x, np.linspace(0, 1, 10), near), xtvar=["x"])
        assert res.att == pytest.approx(3.0, rel=1e-9)

    def test_slope_with_almost_no_information_is_refused(self):
        # Among the positive control-post outcomes x varies by 4e-9 only. The slope is finite,
        # but too weakly determined for the solver to find.
        df = self._two_period_panel(
            [(1, 1), (2, 2), (2, 2), (1, 1), (2, 0)] * 4, [(2, 2), (3, 3), (2, 4), (3, 5)] * 5
        )
        df = self._with_covariate(
            df,
            [0, 1, 0, 1, 0] * 4,
            [-2e-9, -2e-9, 2e-9, 2e-9, 1] * 4,
            [0.5, 0.8] * 10,
            [0.5, 0.8] * 10,
        )
        est = WooldridgeDiD(method="poisson", demean_covariates=False)
        with pytest.raises(ValueError, match="almost no information|did not converge"):
            est.fit(df, xtvar=["x"], **self.KW)

    def test_slope_that_only_zero_counts_determine(self):
        # Control-post outcomes are 0, 1, 0 at x = -1, 0, 1, so the zeros pin the slope down
        # from both sides: wl * exp(-s) = wr * exp(s). The other cells are 1e8 times larger.
        wl, wr = 1e-12, 1e-6
        rows = []
        for unit in range(60):
            treated, x = unit < 30, unit % 3 - 1
            for t in (1, 2):
                y, w = 1e8, 1.0
                if t == 2:
                    y = 4.0 if treated else float(x == 0)
                    w = 1.0 if treated else (wl, 1.0, wr)[x + 1]
                rows.append((unit, t, 2 * treated, float(x), y, w))
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "x", "y", "w"])
        res = WooldridgeDiD(method="poisson").fit(
            df, xtvar=["x"], survey_design=SurveyDesign(weights="w"), **self.KW
        )
        slope = 0.5 * np.log(wl / wr)
        level = 1 / (1 + wl * np.exp(-slope) + wr * np.exp(slope))
        expected = 4 - level * (np.exp(-slope) + 1 + np.exp(slope)) / 3
        assert res.att == pytest.approx(expected, rel=1e-6)  # -329.667

    def test_rounding_in_the_separation_check_does_not_grow_with_the_rows(self):
        from diff_diff.wooldridge import _row_space_svd

        m = 90_000
        x, group = np.linspace(0, 1, m), np.random.default_rng(0).integers(0, 5, m)
        rows = np.column_stack([np.eye(5)[group], x, np.ones(m), 0.5 * x + (group == 0)])
        rows /= np.linalg.norm(rows, axis=1)[:, None]
        sv, vt = _row_space_svd(rows)  # the last two columns depend on the others
        assert np.all(sv[-2:] <= 10 * np.finfo(float).eps * sv[0])
        np.testing.assert_allclose(sv[:-2] ** 2, np.linalg.eigvalsh(rows.T @ rows)[:1:-1])
        np.testing.assert_allclose(rows @ vt[:-2].T @ vt[:-2], rows, atol=1e-13)

    @pytest.mark.parametrize("n", [3000, 30_000])
    def test_many_distinct_covariate_values_among_all_zero_controls(self, n):
        x = np.linspace(0, 1, n)
        df = self._two_period_panel([(1, 0), (2, 0)] * (n // 2), [(1, 2), (2, 4)] * (n // 2))
        with pytest.warns(UserWarning, match="only zero outcomes"):
            res = WooldridgeDiD(method="poisson").fit(
                df.assign(x=np.r_[x, x][df["unit"]]), exovar=["x"], **self.KW
            )
        assert res.att == pytest.approx(3.0, rel=1e-9)

    def test_wrong_distance_from_nnls_is_not_trusted(self, monkeypatch):
        # SciPy 1.18 can return weights that miss the target together with a distance of zero.
        x = np.linspace(0, 1, 10)
        units = ([(1, 0), (2, 0)] * 5, [(1, 2), (2, 4)] * 5)
        monkeypatch.setattr(wooldridge_module, "nnls", lambda A, b: (np.ones(A.shape[1]), 0.0))
        inside = self._two_period_panel(*units, x=np.r_[x, x])
        assert self._fit(inside, exovar=["x"]).att == pytest.approx(3.0, rel=1e-9)
        beyond = self._two_period_panel(*units, x=np.r_[x, x[:-1], 1.5])
        with pytest.raises(ValueError, match="cannot be determined|not identified"):
            self._fit(beyond, exovar=["x"])

    @pytest.mark.parametrize("method", ["logit", "poisson"])
    def test_understated_distance_from_nnls_is_not_used(self, method, monkeypatch):
        # The covariate leaves the range of the all-zero controls by less than the
        # discrepancy that is tolerated in the distance.
        solve = wooldridge_module.nnls
        monkeypatch.setattr(wooldridge_module, "nnls", lambda A, b: (solve(A, b)[0], 0.0))
        x = np.linspace(0, 1, 10)
        treated = np.where(np.arange(10) < 2, 0.5, 1 + 1e-12)
        df = self._two_period_panel(
            [(1, 0), (0, 0)] * 5, [(1, 1), (0, 0), (0, 1), (1, 0)] * 2 + [(1, 1), (0, 0)]
        )
        df["x"] = np.r_[x, x][df["unit"]]
        late = (df["unit"] >= 10) & (df["period"] == df["period"].max())
        df.loc[late, "x"] = treated[df.loc[late, "unit"] - 10]
        with pytest.raises(ValueError, match="cannot be determined|not identified"):
            WooldridgeDiD(method=method).fit(df, exovar=["x"], **self.KW)

    def test_row_order_does_not_decide_whether_a_logit_fit_is_returned(self, monkeypatch):
        x = [1.2, 0.2, 0.7, 0.1, 0.9, 2.7, 1.7, 1.4, 1.0, 1.0]
        cells = ("1001110001", "0011101010", "0110010000", "0000000000")
        rows = [
            (i + 10 * (c // 2), 1 + c % 2, 2 * (c // 2), x[i], float(cells[c][i]))
            for c in range(4)
            for i in range(10)
        ]
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "x", "y"])
        for seed in (None, 1, 2, 3, 4, 6):
            shuffled = df if seed is None else df.sample(frac=1, random_state=seed)
            with pytest.warns(UserWarning):
                res = WooldridgeDiD(method="logit").fit(shuffled, exovar=["x"], **self.KW)
            assert res.att == pytest.approx(-0.31431351, abs=1e-7)
            assert res.se == pytest.approx(0.28101810, abs=1e-7)
        _given_covariates(monkeypatch)  # without the sampling error of the covariate mean
        with pytest.warns(UserWarning):
            res = WooldridgeDiD(method="logit").fit(df, exovar=["x"], **self.KW)
        assert res.se == pytest.approx(0.26952560, abs=1e-7)

    def test_search_on_few_rows_that_does_not_finish_falls_back_to_all_rows(self, monkeypatch):
        # Older SciPy versions can reach the iteration limit of nnls on a handful of rows.
        import diff_diff.wooldridge as module

        n, stopped, nnls = 200, [], module.nnls

        def stop_on_few(A, b):
            if A.shape[1] < n:
                stopped.append(A.shape[1])
                raise RuntimeError("Maximum number of iterations reached.")
            return nnls(A, b)

        monkeypatch.setattr(module, "nnls", stop_on_few)
        x = np.linspace(0, 1, n)
        df = self._two_period_panel([(1, 0), (2, 0)] * (n // 2), [(1, 2), (2, 4)] * (n // 2))
        df = df.assign(x=np.r_[x, x][df["unit"]])
        with pytest.warns(UserWarning, match="only zero outcomes"):
            res = WooldridgeDiD(method="poisson").fit(df, exovar=["x"], **self.KW)
        assert stopped
        assert res.att == pytest.approx(3.0, rel=1e-9)

    @pytest.mark.parametrize("survey", [False, True])
    @pytest.mark.parametrize("scale", [1e-24, 1e24])
    def test_inference_does_not_depend_on_the_outcome_scale(self, survey, scale):
        df = self._two_period_panel([(1, 3), (2, 4)] * 5, [(2, 5), (3, 6)] * 5).assign(w=1.0)
        kw = dict(self.KW, survey_design=SurveyDesign(weights="w") if survey else None)
        base = WooldridgeDiD(method="poisson").fit(df, **kw)
        res = WooldridgeDiD(method="poisson").fit(df.assign(y=df["y"] * scale), **kw)
        assert res.att / scale == pytest.approx(base.att, rel=1e-9)
        assert res.se / scale == pytest.approx(base.se, rel=1e-9)
        assert res.p_value == pytest.approx(base.p_value, rel=1e-9)

    def test_tiny_fitted_means_with_finite_coefficients_do_not_warn(self):
        # A steep covariate gives some units negligible means; every coefficient is finite.
        df = self._panel()
        df["x"] = np.random.default_rng(2).uniform(-12, 2, df["unit"].nunique())[df["unit"]]
        mean = np.exp(1 + 2 * df["x"] + 0.4 * df["treated"])
        df["y"] = np.random.default_rng(3).poisson(mean).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = WooldridgeDiD(method="poisson").fit(df, exovar=["x"], **self.KW)
        assert np.isfinite(res.att) and res.se > 0

    def test_covariate_outside_the_range_of_all_zero_controls(self):
        df = self._zeros(self._panel(), "controls in the last period")
        assert self._fit(df).att > 0
        df.loc[df["unit"] == df.loc[df["first_treat"] > 0, "unit"].iloc[0], "x"] = 50.0
        with pytest.raises(ValueError, match="is not identified"):
            self._fit(df, exovar=["x"])
        # With zero weight that unit is not part of any ATT.
        df["w"] = np.where(df["x"] == 50.0, 0.0, 1.0)
        inside = df["x"].where(df["first_treat"] == 0).agg(["min", "max"])
        df.loc[(df["first_treat"] > 0) & ~df["x"].between(*inside), "w"] = 0.0
        assert np.isfinite(self._fit(df, exovar=["x"], survey_design=SurveyDesign(weights="w")).att)

    def test_all_zero_outcome_raises(self):
        with pytest.raises(ValueError, match="zero in every row"):
            self._fit(self._panel().assign(y=0.0))


class TestLogitNonConvergence:
    """A logit fit reaches the finite maximum or raises (#1415)."""

    KW = dict(outcome="y", unit="unit", time="time", first_treat="cohort", exovar=["x1", "x2"])

    @staticmethod
    def _panel():
        """A 2x2 panel on which full IRLS steps overshoot for ever, and its ATT.

        With one cohort and two periods the model is a separate logit in each of the four
        cells, so the ATT follows from four fits by a general-purpose optimizer.
        """
        rng = np.random.default_rng(4985)
        n = 35
        x = rng.lognormal(0, 1.35, size=(n, 2))
        z = (x - np.median(x, axis=0)) / x.std(axis=0)
        early, late = z @ [-0.5, 0.5], z @ [-6.0, 5.0]
        control_post = rng.random(n) < 0.03 + 0.94 * expit(late - 1.0)
        outcomes = {
            (0, 1): rng.random(n) < expit(early - 0.5),
            (0, 2): control_post,
            (2, 1): rng.random(n) < expit(early - 0.25),
            (2, 2): rng.random(n) < expit(late + 0.25),
        }
        frames = [
            pd.DataFrame(
                {
                    "unit": np.arange(n) + (g == 2) * n,
                    "time": t,
                    "cohort": g,
                    "x1": x[:, 0],
                    "x2": x[:, 1],
                    "y": y.astype(float),
                    "w": 2.0,
                }
            )
            for (g, t), y in outcomes.items()
        ]
        design = np.column_stack([np.ones(n), z])
        index = {}
        for cell, y in outcomes.items():

            def score(beta):
                return design.T @ (y - expit(design @ beta))

            fit = root(score, np.zeros(3), options={"xtol": 1e-11})
            assert fit.success and np.max(np.abs(score(fit.x))) < 1e-8
            index[cell] = design @ fit.x
        p0 = expit(index[2, 1] + index[0, 2] - index[0, 1])
        return pd.concat(frames, ignore_index=True), float(np.mean(outcomes[2, 2] - p0))

    @pytest.mark.parametrize("survey", [False, True])
    def test_overshooting_steps_reach_the_maximum(self, survey):
        df, expected = self._panel()
        design = SurveyDesign(weights="w") if survey else None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = WooldridgeDiD(method="logit").fit(df, **self.KW, survey_design=design)
        assert res.att == pytest.approx(expected, abs=1e-6)
        assert np.isfinite(res.se) and res.se > 0
        texts = [str(w.message) for w in caught]
        assert not any("did not converge" in t for t in texts)
        assert sum("Events Per Variable" in t for t in texts) == 1

    def test_overshooting_steps_next_to_separated_outcomes(self):
        """All treated outcomes are 1 after treatment; the other cells still overshoot."""
        df, att = self._panel()
        cell = (df["cohort"] == 2) & (df["time"] == 2)
        expected = att + 1 - df.loc[cell, "y"].mean()  # the counterfactual does not change
        df.loc[cell, "y"] = 1.0
        with pytest.warns(UserWarning, match="logit"):
            res = WooldridgeDiD(method="logit").fit(df, **self.KW)
        assert res.att == pytest.approx(expected, abs=1e-6)

    def test_no_estimate_without_convergence(self, monkeypatch):
        solve = wooldridge_module.solve_logit
        monkeypatch.setattr(
            wooldridge_module,
            "solve_logit",
            lambda X, y, **kw: solve(X, y, **{**kw, "max_iter": 2}),
        )
        df, _ = self._panel()
        with pytest.raises(ValueError, match="did not converge"):
            WooldridgeDiD(method="logit").fit(df, **self.KW)


class TestLogitSeparatedOutcomes:
    """Logit ATTs when groups of observations have only one outcome value (issue #1090)."""

    KW = dict(outcome="y", unit="unit", time="period", first_treat="first_treat")
    LOST = r"method='logit': the counterfactual of .* is not identified"

    @staticmethod
    def _frame(cells, x=None):
        """Units of each arm over two periods; ``cells`` maps (first_treat, period) to outcomes."""
        rows = [
            (100 * g + i, t, g, float(v)) for (g, t), ys in cells.items() for i, v in enumerate(ys)
        ]
        df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "y"]).assign(w=1.0)
        return df if x is None else df.assign(x=np.concatenate([x[c] for c in cells]))

    def _fit(self, df, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return WooldridgeDiD(method="logit", cluster=False).fit(df, **self.KW, **kwargs)

    def test_survey_design_is_checked_when_every_outcome_is_predicted_exactly(self):
        cells = {(0, 1): [1] * 12, (0, 2): [0] * 12, (2, 1): [0] * 12, (2, 2): [1] * 12}
        df = self._frame(cells).assign(few=12.0, many=100.0, one=1)

        def fit(design, cluster=None):
            with pytest.warns(UserWarning, match="predicted exactly"):
                return WooldridgeDiD(method="logit", cluster=cluster).fit(
                    df, survey_design=design, **self.KW
                )

        def ses(res):
            res.aggregate("event_study")
            rows = [*res.group_time_effects.values(), *res.event_study_effects.values()]
            return np.array([res.se, *(r["se"] for r in rows)])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="FPC"):
                WooldridgeDiD(method="logit", cluster="unit").fit(
                    df, survey_design=SurveyDesign(fpc="few"), **self.KW
                )
        valid = fit(SurveyDesign(fpc="many"), "unit")
        assert valid.att == pytest.approx(1.0) and np.isnan(valid.p_value)
        assert np.all(ses(valid) == 0)
        single = fit(SurveyDesign(weights="w", psu="one"))
        assert single.att == pytest.approx(1.0) and np.isnan(single.p_value)
        assert np.all(np.isnan(ses(single)))

    @pytest.mark.parametrize("action", ["warn", "silent"])
    @pytest.mark.parametrize("separated", [True, False])
    @pytest.mark.parametrize(
        "method, vcov",
        [("logit", "hc1"), ("poisson", "hc1")]
        + [("ols", vcov) for vcov in ("classical", "hc2", "hc2_bm")],
    )
    def test_cell_without_a_link_to_the_periods_before_treatment(
        self, method, vcov, separated, action
    ):
        # Never-treated units are seen in periods 2 and 3, the cohort in 1 and 3. Rank
        # reduction drops a cohort or period effect and keeps the cell: which one goes
        # decides the ATT, whether or not any outcome is predicted exactly. The large treated
        # cell makes sure that it is not the cell's own column that goes.
        last = {"logit": (10, 8), "poisson": (0, 5), "ols": (0, 5)}[method][0 if separated else 1]
        rows = []
        for g, t, mean in ((0, 2, 3), (0, 3, 4), (3, 1, 6), (3, 3, last)):
            for i in range(100 if (g, t) == (3, 3) else 20):
                y = float(i % 10 < mean) if method == "logit" else float(mean + (-1) ** i)
                rows.append((1000 * g + i, t, g, y if mean else 0.0))
        df = pd.DataFrame(rows, columns=["unit", "period", "g", "y"])
        keys = dict(outcome="y", unit="unit", time="period", first_treat="g")
        est = WooldridgeDiD(
            method=method,
            vcov_type=vcov,
            cluster=False if vcov in ("classical", "hc2") else None,
            rank_deficient_action=action,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match=r"not identified: \(3, 3\).*No comparison"):
                est.fit(df, **keys)
            # Comparison units seen in period 1 as well identify the cell.
            more = df[(df["g"] == 0) & (df["period"] == 2)].assign(period=1)
            res = est.fit(pd.concat([df, more]), **keys)
        assert np.isfinite(res.att)

    def test_three_periods_can_pull_the_counterfactual_in_opposite_directions(self):
        # The 2x2 conditions for a probability of exactly 0 hold here (controls with events
        # before treatment and none after), but the cohort effect diverges upwards.
        rows = []
        for g, means in ((0, (3, 0, 0)), (3, (10, 6, 7))):
            for t, events in enumerate(means, start=1):
                rows += [(100 * g + i, t, g, float(i < events)) for i in range(10)]
        df = pd.DataFrame(rows, columns=["unit", "period", "g", "y"])
        with pytest.raises(ValueError, match=r"not identified: \(3, 3\)"):
            WooldridgeDiD(method="logit").fit(
                df, outcome="y", unit="unit", time="period", first_treat="g"
            )

    @pytest.mark.parametrize("gap", [1e-3, 1e-6, 1e-8])
    def test_covariate_splits_outcomes_within_a_short_distance(self, gap):
        """Zeros and ones separated by a very steep slope in the treated post cell only."""
        cells = {c: [0.3, 0.3, 0.5, 0.5] * 5 for c in ((0, 1), (0, 2), (2, 1))}
        cells[2, 2] = [0, 0, 1, 1] * 5
        x = {c: [-1.0, 1.0] * 10 for c in cells}
        x[2, 2] = [-1.0, -gap, gap, 1.0] * 5
        with pytest.warns(UserWarning, match="predicted exactly"):
            res = WooldridgeDiD(method="logit", cluster=False).fit(
                self._frame(cells, x), xtvar=["x"], **self.KW
            )
        assert res.att == pytest.approx(0.1, abs=1e-8)
        assert res.se > 0

    def test_a_warning_from_another_thread_does_not_stop_the_refit(self, monkeypatch):
        solve = wooldridge_module.solve_logit

        def noisy(*args, **kwargs):
            warnings.warn("unrelated", UserWarning)
            return solve(*args, **kwargs)

        cells = {(0, 1): [0, 1] * 5, (0, 2): [0] * 10, (2, 1): [0, 1] * 5, (2, 2): [0, 1] * 5}
        plain = self._fit(self._frame(cells))
        monkeypatch.setattr(wooldridge_module, "solve_logit", noisy)
        assert self._fit(self._frame(cells)).att == plain.att == pytest.approx(0.5)

    @pytest.mark.parametrize("post", ["zeros", "mixed", "ones"])
    @pytest.mark.parametrize("treated_pre", ["zeros", "mixed", "ones"])
    @pytest.mark.parametrize("control_post", ["zeros", "mixed", "ones"])
    @pytest.mark.parametrize("control_pre", ["zeros", "mixed", "ones"])
    def test_two_by_two_closed_form(self, control_pre, control_post, treated_pre, post):
        """The counterfactual index is treated pre + control post - control pre, in logits.

        A group with one outcome value pushes it to plus or minus infinity. The counterfactual
        is exactly 0 or 1 if all such groups push the same way, and unknown if they disagree.
        """
        share = {"zeros": 0.0, "ones": 1.0}
        p = {
            (0, 1): share.get(control_pre, 0.3),
            (0, 2): share.get(control_post, 0.4),
            (2, 1): share.get(treated_pre, 0.6),
            (2, 2): share.get(post, 0.7),
        }
        df = self._frame({c: np.arange(10) < round(10 * v) for c, v in p.items()})
        if len(set(p.values())) == 1:
            with pytest.raises(ValueError, match="in every row with positive weight"):
                self._fit(df)
            return
        with np.errstate(divide="ignore"):
            logit = {c: np.log(v) - np.log1p(-v) for c, v in p.items()}
        pushes = [logit[2, 1], logit[0, 2], -logit[0, 1]]
        if {-np.inf, np.inf} <= set(pushes):
            with pytest.raises(ValueError, match=self.LOST):
                self._fit(df)
            return
        index = sum(pushes)
        p0 = 1 / (1 + np.exp(-index))
        res = self._fit(df)
        assert res.att == pytest.approx(p[2, 2] - p0, abs=1e-10)

        variance = p[2, 2] * (1 - p[2, 2]) / 10
        if np.isfinite(index):
            pre_and_controls = [p[2, 1], p[0, 2], p[0, 1]]
            variance += (p0 * (1 - p0)) ** 2 * sum(1 / (10 * v * (1 - v)) for v in pre_and_controls)
        informative = sum(0 < v < 1 for v in p.values())
        assert res.se == pytest.approx(np.sqrt(variance * 40 / (40 - informative)), abs=1e-9)
        assert np.isnan(res.p_value) == (variance == 0)

    @pytest.mark.parametrize("survey", [False, True])
    @pytest.mark.parametrize("where", ["treated cell", "controls in the last period"])
    def test_result_does_not_depend_on_the_solver_limit(self, where, survey, monkeypatch):
        df = generate_staggered_data(n_units=120, n_periods=6, seed=1)
        p = 1 / (1 + np.exp(0.5 - 0.8 * df["treated"]))
        df["y"] = (np.random.default_rng(6).random(len(df)) < p).astype(float)
        df["w"] = np.random.default_rng(7).uniform(0.5, 2, 120)[df["unit"]]
        cohort, period = df["first_treat"], df["period"]
        first = min(cohort[cohort > 0])
        zeros = {
            "treated cell": (cohort == first) & (period == first),
            "controls in the last period": (cohort == 0) & (period == period.max()),
        }[where]
        df.loc[zeros, "y"] = 0.0
        kwargs = {"survey_design": SurveyDesign(weights="w")} if survey else {}
        with pytest.warns(UserWarning, match="are predicted exactly") as caught:
            base = WooldridgeDiD(method="logit").fit(df, **self.KW, **kwargs)
        messages = " ".join(str(w.message) for w in caught)
        assert "converge" not in messages and "Near-separation" not in messages
        assert np.isfinite(base.att) and 0 < base.se < 0.2

        solve = wooldridge_module.solve_logit
        for limit in (15, 35):
            monkeypatch.setattr(
                wooldridge_module,
                "solve_logit",
                lambda X, y, **kw: solve(X, y, **{**kw, "max_iter": limit}),
            )
            res = self._fit_default(df, **kwargs)
            for cell, effect in base.group_time_effects.items():
                got = res.group_time_effects[cell]
                assert got["att"] == pytest.approx(effect["att"], abs=1e-9)
                assert got["se"] == pytest.approx(effect["se"], abs=1e-9)
            assert res.se == pytest.approx(base.se, abs=1e-9)

    def _fit_default(self, df, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return WooldridgeDiD(method="logit").fit(df, **self.KW, **kwargs)

    def test_no_events_among_never_treated_units_is_refused(self):
        # The example of issue #1090: ATT 0.1122 with a standard error from 0.07 to 7e5.
        df = generate_staggered_data(n_units=120, n_periods=6, seed=1)
        p = 1 / (1 + np.exp(0.5 - 0.8 * df["treated"]))
        df["y"] = (np.random.default_rng(6).random(len(df)) < p).astype(float)
        df.loc[df["first_treat"] == 0, "y"] = 0.0
        with pytest.raises(ValueError, match=r"not identified: \(2, 4\), \(2, 5\), \(4, 4\)"):
            self._fit_default(df)

    def test_all_zero_cell_equals_a_fit_without_those_rows(self):
        # An all-zero first period says nothing about the other periods.
        df = generate_staggered_data(n_units=120, n_periods=6, seed=1)
        df["y"] = (np.random.default_rng(6).random(len(df)) < 0.4).astype(float)
        df.loc[df["period"] == 0, "y"] = 0.0
        estimator = WooldridgeDiD(method="logit", cluster=False, cohort_shares="fixed")
        full, without = (estimator.fit(d, **self.KW) for d in (df, df[df["period"] > 0]))
        n, n_less = len(df), int((df["period"] > 0).sum())
        k = len(full.group_time_effects) + df["first_treat"].nunique() + 4
        assert full.att == pytest.approx(without.att, abs=1e-9)
        assert full.se == pytest.approx(
            without.se * np.sqrt(n / (n - k) / (n_less / (n_less - k))), rel=1e-7
        )

    @pytest.mark.parametrize("survey", [False, True])
    @pytest.mark.parametrize("value", [0.0, 1.0])
    def test_treated_covariate_against_the_range_of_one_valued_controls(self, value, survey):
        x = np.repeat(np.linspace(0, 1, 5), 4)
        mixed = np.tile([0, 1, 1, 0], 5)
        cells = {(0, 1): mixed, (0, 2): np.full(20, value), (2, 1): mixed, (2, 2): mixed}
        kwargs = {"survey_design": SurveyDesign(weights="w")} if survey else {}

        def fit(last):
            inside = {c: x for c in cells}
            inside[2, 2] = np.r_[x[:-1], last]
            return self._fit(self._frame(cells, inside), xtvar=["x"], **kwargs)

        res = fit(1.0)  # every counterfactual probability is ``value``
        assert res.att == pytest.approx(0.5 - value, abs=1e-9)
        assert 0.1 < res.se < 0.13
        with pytest.raises(ValueError, match=self.LOST):
            fit(1.01)

    def test_covariate_that_separates_a_treated_cell(self, monkeypatch):
        """The treated cell has its own slope, so the counterfactual does not change."""
        rng = np.random.default_rng(3)
        x = {(g, t): rng.normal(size=40) for g in (0, 2) for t in (1, 2)}
        cells = {c: rng.random(40) < 0.5 for c in x}
        mixed_frame = self._frame(cells, x)
        mixed = self._fit(mixed_frame, xtvar=["x"])
        cells[2, 2], before = x[2, 2] > 0.2, cells[2, 2]
        split_frame = self._frame(cells, x)
        split = self._fit(split_frame, xtvar=["x"])
        # A logit with an intercept for the cell reproduces its mean outcome.
        assert split.att - cells[2, 2].mean() == pytest.approx(mixed.att - before.mean(), abs=1e-9)
        # Outcomes predicted without error add no noise. But their probabilities are 0 or 1,
        # so the ATT depends more on the covariate values that are in the sample.
        _given_covariates(monkeypatch)
        given_split = self._fit(split_frame, xtvar=["x"]).se
        given_mixed = self._fit(mixed_frame, xtvar=["x"]).se
        assert 0 < given_split < given_mixed
        assert split.se - given_split > mixed.se - given_mixed > 0

    def test_fractional_outcomes_hold_the_coefficients(self):
        # An outcome strictly between 0 and 1 is never fitted exactly.
        cells = {(0, 1): [0.2, 0.4], (0, 2): [0, 0.5], (2, 1): [0.5, 0.7], (2, 2): [1, 1]}
        res = self._fit(self._frame(cells))
        index = np.log(0.6 / 0.4) + np.log(0.25 / 0.75) - np.log(0.3 / 0.7)
        assert res.att == pytest.approx(1 - 1 / (1 + np.exp(-index)), abs=1e-10)

    def test_constant_fractional_outcome_with_zero_survey_weights(self):
        # Issue #1416: a constant fractional outcome in (0, 1) among positive-weight
        # rows should match the fit without the zero-weight rows instead of raising.
        df = pd.DataFrame(
            [(u, t, 0 if u < 12 else 2) for u in range(24) for t in (1, 2)],
            columns=["unit", "period", "first_treat"],
        )
        outside = df["unit"] % 6 == 0
        df["w"] = np.where(outside, 0.0, 1.0 + df["unit"] % 3)
        df["y"] = np.where(outside, 0.5, 0.25)
        design = SurveyDesign(weights="w", psu="unit")

        without = self._fit(df[~outside], survey_design=design)
        with_zeros = self._fit(df, survey_design=design)
        assert with_zeros.att == pytest.approx(without.att, abs=1e-10)
        assert with_zeros.att == pytest.approx(0.0, abs=1e-8)
        for res in (with_zeros, without):
            assert res.se == 0 or np.isnan(res.se)  # exactly zero, or withheld as rounding
            assert np.isnan([res.t_stat, res.p_value, *res.conf_int]).all()

        # All-0 or all-1 positive-weight outcomes remain refused.
        for boundary in (0.0, 1.0):
            df_bound = df.assign(y=np.where(outside, 0.5, boundary))
            with pytest.raises(ValueError, match="no finite fit"):
                self._fit(df_bound, survey_design=design)


class TestRoundingLevelStandardErrors:
    """A standard error that is only rounding residue is withheld, the ATT is kept."""

    KW = dict(outcome="y", unit="unit", time="period", first_treat="first_treat")
    LEVELS = {
        "group": "group_effects",
        "calendar": "calendar_effects",
        "event_study": "event_study_effects",
    }
    WARNING = "at the rounding level of the outcome"

    @staticmethod
    def _one_treated_cluster():
        """No control has an event after period 1 and all treated units share one site.

        The counterfactual is exactly 0 and the only cluster with a score has a score of
        zero, so the variance is zero by construction.
        """
        share = {(0, 1): 0.3, (0, 2): 0.0, (0, 3): 0.0, (2, 1): 0.6, (2, 2): 0.7, (2, 3): 0.35}
        rows = [
            (100 * g + i, t, g, "T" if g else f"c{i % 5}", float(i < 40 * v), 1.0)
            for (g, t), v in share.items()
            for i in range(40)
        ]
        return pd.DataFrame(rows, columns=["unit", "period", "first_treat", "site", "y", "w"])

    @staticmethod
    def _staggered(noise=0.0):
        """Unit and period effects plus an effect of 2."""
        df = generate_staggered_data(n_units=60, n_periods=6, seed=3)
        rng = np.random.default_rng(3)
        y = rng.normal(size=60)[df["unit"]] + 0.3 * df["period"] + 2.0 * df["treated"]
        return df.assign(y=y + noise * rng.normal(size=len(df)))

    @staticmethod
    def _withheld(row):
        """No inference. The SE is NaN, or 0 where the residue comes out as exactly 0."""
        no_se = np.isnan(row["se"]) or row["se"] == 0
        return no_se and np.isnan([row["t_stat"], row["p_value"], *row["conf_int"]]).all()

    def _check(self, compute, rows):
        """Run ``compute``; every row it gives is withheld, with one warning if any SE is NaN."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = compute()
        found = rows(result)
        assert found and all(np.isfinite(r["att"]) and self._withheld(r) for r in found)
        said = [w for w in caught if self.WARNING in str(w.message)]
        assert len(said) == any(np.isnan(r["se"]) for r in found)
        assert all(w.category is RuntimeWarning for w in said)
        return result

    @staticmethod
    def _fit_rows(res):
        return [vars(res), *res.group_time_effects.values()]

    @pytest.mark.parametrize("survey", [False, True])
    @pytest.mark.parametrize("method", ["logit", "poisson"])
    def test_variance_zero_by_construction(self, method, survey):
        df = self._one_treated_cluster()
        design = SurveyDesign(weights="w", psu="site") if survey else None
        est = WooldridgeDiD(method=method, **({} if survey else {"cluster": "site"}))
        res = self._check(lambda: est.fit(df, survey_design=design, **self.KW), self._fit_rows)
        assert res._headline_se_withheld == np.isnan(res.se)
        for cell, att in {(2, 2): 0.7, (2, 3): 0.35}.items():
            assert res.group_time_effects[cell]["att"] == pytest.approx(att, abs=1e-10)
        self._check(lambda: res.aggregate("simple"), lambda r: [vars(r)])
        assert res.att == pytest.approx((0.7 + 0.35) / 2, abs=1e-10)
        for level, attr in self.LEVELS.items():
            self._check(lambda: res.aggregate(level), lambda r: list(getattr(r, attr).values()))

    def test_every_aggregation_screens_its_own_standard_errors(self):
        res = WooldridgeDiD(cohort_shares="fixed").fit(self._staggered(noise=1.0), **self.KW)
        res._gt_vcov = np.eye(len(res._gt_keys)) * 1e-30  # residue, on any platform
        with pytest.warns(RuntimeWarning, match="the overall ATT"):
            res.aggregate("simple")
        assert np.isfinite(res.att) and np.isnan(res.se) and self._withheld(vars(res))
        for level, attr in self.LEVELS.items():
            with pytest.warns(RuntimeWarning, match=self.WARNING):
                rows = getattr(res.aggregate(level), attr)
            assert all(np.isnan(r["se"]) and self._withheld(r) for r in rows.values())

    @pytest.mark.parametrize("vcov_type", ["hc1", "hc2_bm"])
    def test_linear_fit_without_noise(self, vcov_type):
        est = WooldridgeDiD(vcov_type=vcov_type)
        res = self._check(lambda: est.fit(self._staggered(), **self.KW), self._fit_rows)
        assert res.att == pytest.approx(2.0, abs=1e-10)
        assert np.isnan(res.se)

    @pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
    def test_small_genuine_standard_errors_are_kept(self, scale):
        df = self._staggered(noise=1e-6)
        df["y"] *= scale
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = WooldridgeDiD().fit(df, **self.KW)
            for level in ("simple", *self.LEVELS):
                res.aggregate(level)
        assert 1e-8 < res.se / scale < 1e-5
        rows = [res.group_time_effects, *(getattr(res, a) for a in self.LEVELS.values())]
        assert all(np.isfinite(r["p_value"]) for level in rows for r in level.values())

    def test_rows_without_weight_do_not_set_the_scale(self):
        df = self._staggered().assign(w=1.0)
        df["y"] = np.random.default_rng(0).poisson(3, len(df)).astype(float)
        unused = df["unit"] == df.loc[df["first_treat"] == 0, "unit"].iloc[0]
        df.loc[unused, ["y", "w"]] = [1e13, 0.0]
        design = SurveyDesign(weights="w")
        res = WooldridgeDiD(method="poisson").fit(df, survey_design=design, **self.KW)
        assert res._outcome_scale == df.loc[~unused, "y"].max()
        assert np.isfinite(res.p_value)

    def test_bootstrap_headline_is_not_screened(self):
        with pytest.warns(RuntimeWarning, match=self.WARNING) as caught:
            res = WooldridgeDiD(n_bootstrap=20, seed=1).fit(self._staggered(), **self.KW)
        assert res._bootstrap_used and 0 < res.se < 1e-12
        assert all(self._withheld(r) for r in res.group_time_effects.values())
        assert not any("the overall ATT" in str(w.message) for w in caught)

    def test_results_pickled_without_the_scale_still_aggregate(self):
        res = WooldridgeDiD().fit(self._staggered(noise=1.0), **self.KW)
        state = {k: v for k, v in vars(res).items() if k != "_outcome_scale"}
        old = WooldridgeDiDResults.__new__(WooldridgeDiDResults)
        old.__setstate__(state)
        old.aggregate("group")
        assert old.group_effects == res.aggregate("group").group_effects


class TestCohortTrendIsEstimable:
    """``cohort_trend_coefs`` when a covariate has a trend of its own (issue #1071)."""

    MESSAGE = "linear trend of cohort"

    @staticmethod
    def _panel():
        """Cohort 5 has a trend of 0.8; cohort 4 has none."""
        r = np.random.default_rng(4)
        d = pd.DataFrame([(u, t) for u in range(90) for t in range(1, 7)], columns=["unit", "t"])
        d["g"] = np.repeat([5, 4, 0], 30)[d["unit"]]
        treated = (d["g"] > 0) & (d["t"] >= d["g"])
        d["y"] = np.sin(d["unit"]) + 2 * treated + 0.8 * d["t"] * (d["g"] == 5)
        d["y"] += 0.01 * r.normal(size=len(d))
        d["age"] = r.integers(20, 60, 90)[d["unit"]] + d["t"]
        return d.assign(noise=r.normal(size=len(d)))

    @staticmethod
    def _fit(d, covariate=None, **options):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = WooldridgeDiD(cohort_trends=True, **options).fit(
                d, "y", "unit", "t", "g", xtvar=covariate and [covariate]
            )
        return res, [str(w.message) for w in caught]

    @pytest.mark.parametrize("action", ["warn", "silent"])
    @pytest.mark.parametrize("scale", [1, 10, 1e-3])
    def test_covariate_with_a_common_trend(self, scale, action):
        d = self._panel()
        plain, _ = self._fit(d)
        res, messages = self._fit(
            d.assign(age=d["age"] * scale), "age", rank_deficient_action=action
        )
        assert set(res.cohort_trend_coefs) == {4, 5}
        assert np.isnan(list(res.cohort_trend_coefs.values())).all()
        named = [m for m in messages if self.MESSAGE in m]
        assert len(named) == 1 and "cohort(s) 4, 5 is not identified" in named[0]
        assert res.att == pytest.approx(plain.att, abs=0.01)

    def test_only_the_tied_cohort_is_withheld(self):
        d = self._panel()
        d["x"] = np.where(d["g"] == 5, d["age"], d["noise"])
        res, messages = self._fit(d, "x")
        assert np.isnan(res.cohort_trend_coefs[5])
        assert res.cohort_trend_coefs[4] == pytest.approx(0.0, abs=0.01)
        assert any("cohort(s) 5 is not identified" in m for m in messages)

    @pytest.mark.parametrize("covariate", [None, "noise"])
    def test_identified_trends_are_reported(self, covariate):
        res, messages = self._fit(self._panel(), covariate)
        assert res.cohort_trend_coefs[4] == pytest.approx(0.0, abs=0.01)
        assert res.cohort_trend_coefs[5] == pytest.approx(0.8, abs=0.01)
        assert not any(self.MESSAGE in m for m in messages)

    def test_effects_measured_from_an_unidentified_trend_are_refused(self):
        # Before treatment, only period 4 has comparison units. The ATT was -6.2 instead of 2,
        # and it moved with the trend of the cohort.
        d = self._panel()
        d = d[(d["g"] == 5) | ((d["g"] == 0) & (d["t"] >= 4))]
        with pytest.raises(ValueError, match=r"not identified: \(5, 5\), \(5, 6\).*linear trend"):
            self._fit(d)
        # With a second such period the trend is identified.
        d = self._panel()
        res, _ = self._fit(d[(d["g"] == 5) | ((d["g"] == 0) & (d["t"] >= 3))])
        assert res.att == pytest.approx(2.0, abs=0.03)


class TestExactCone:
    """The exact decision behind ``_separated_outcomes`` against a search over all bases."""

    @staticmethod
    def _solve(columns, target):
        """Exact solution of a square system by Cramer's rule; None if singular."""

        def det(m):
            if not m:
                return Fraction(1)
            minors = ([row[:j] + row[j + 1 :] for row in m[1:]] for j in range(len(m)))
            return sum(
                (-1) ** j * m[0][j] * det(minor) for j, minor in enumerate(minors) if m[0][j]
            )

        base = det(columns)
        if not base:
            return None
        return [det(columns[:j] + [target] + columns[j + 1 :]) / base for j in range(len(columns))]

    @pytest.mark.parametrize("greedy_steps", [None, 0])
    def test_matches_enumeration(self, greedy_steps):
        rng = np.random.default_rng(1)
        answers = []
        for _ in range(60):
            d, m = int(rng.integers(1, 4)), int(rng.integers(5, 9))
            fixed = np.hstack([np.eye(2), rng.integers(-3, 4, (2, d)) / 8 * 1e-3])
            cone = rng.integers(-1, 5, (m, d)) * rng.choice([1.0, 1e-9], (m, 1))
            generators = np.hstack([rng.random((m, 2)), np.zeros((m, d))])
            generators[:, 2:] = cone
            remainder = _ExactRemainder(fixed)
            left = [remainder(g) for g in generators]
            bases = [
                c
                for c in itertools.combinations(range(m), d)
                if self._solve([left[i] for i in c], left[0])
            ]
            if not bases:
                continue
            exact = _ExactCone(remainder, generators, np.array(bases[0]))
            assert exact.usable
            if greedy_steps is not None:
                exact.greedy_steps = greedy_steps
            for _ in range(6):
                # Combinations of few generators lie on the boundary, up to one rounding.
                few = rng.integers(-1, 4, m) * (rng.random(m) < 0.3)
                row = few @ generators + rng.choice([0, 0, 1e-12, -1e-12], d + 2) * (
                    rng.random() < 0.5
                )
                target = remainder(row)
                weights = (self._solve([left[i] for i in c], target) for c in bases)
                expected = any(min(w) >= 0 for w in weights)
                assert exact.contains(row) == expected
                answers.append(expected)
        assert 50 < sum(answers) < len(answers) - 50


class TestCovariateMeanUncertainty:
    """The ATTs are averages over covariate values that are a sample (W2025 below Eq. 7.5)."""

    LEVELS = {
        "group": ("group_effects", lambda g, t: (t >= g, g)),
        "calendar": ("calendar_effects", lambda g, t: (t >= g, t)),
        "event_study": ("event_study_effects", lambda g, t: (True, t - g)),
    }

    @staticmethod
    def _panel(n=90, seed=0, slope=1.0, unbalanced=True):
        """Staggered; the effect rises with the covariates, one constant and one not."""
        rng = np.random.default_rng(seed)
        u, t = np.repeat(np.arange(n), 5), np.tile(np.arange(1, 6), n)
        g = np.array([0, 3, 4])[u % 3]
        x, level = rng.normal(size=n)[u], rng.normal(size=n)[u]
        z = 0.6 * x + rng.normal(size=len(u))
        post = (g > 0) & (t >= g)
        index = 0.2 * level + 0.1 * t + 0.3 * x + post * (0.4 + 0.5 * slope * x)
        d = pd.DataFrame(dict(unit=u, t=t, g=g, x=x, z=z, w=rng.uniform(0.5, 2, n)[u]))
        d["ols"] = level + 0.3 * x * t + post * (1 + slope * (x + z)) + rng.normal(size=len(u))
        d["poisson"] = 1.0 * rng.poisson(np.exp(index))
        d["logit"] = 1.0 * (rng.random(len(u)) < 1 / (1 + np.exp(-index)))
        d["block"], d["lat"], d["lon"] = u // 6, 30.0 + (u // 6) % 4, 1.0 * (u // 24)
        return d[rng.random(len(d)) > 0.15].reset_index(drop=True) if unbalanced else d

    @staticmethod
    def _fit(d, method="ols", design=None, covariates=None, **params):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return WooldridgeDiD(method=method, **params).fit(
                d,
                method,
                "unit",
                "t",
                "g",
                survey_design=design,
                **(covariates or {"exovar": ["x"]}),
            )

    def _standard_errors(self, fit):
        """Standard errors and cell weights of the overall ATT, cells and aggregates."""
        cells = list(fit._gt_keys)
        size = np.array([fit._gt_weights[c] for c in cells])
        rows = {"overall": (fit.se, [t >= g for g, t in cells])}
        for k, c in enumerate(cells):
            rows[("cell", *c)] = (fit.group_time_effects[c]["se"], np.arange(len(cells)) == k)
        for level, (attribute, member) in self.LEVELS.items():
            fit.aggregate(level)
            for key, row in getattr(fit, attribute).items():
                rows[(level, key)] = (row["se"], [member(*c) == (True, key) for c in cells])
        return {k: (se, size * used / (size @ used)) for k, (se, used) in rows.items()}

    @pytest.mark.parametrize("kind, x", [("exovar", "x"), ("xtvar", "z"), ("xgvar", "x")])
    @pytest.mark.parametrize("method", ["ols", "poisson", "logit"])
    @pytest.mark.parametrize("shares", ["estimated", "fixed"])
    def test_equals_the_derivative_in_the_weight_of_each_unit(self, method, kind, x, shares):
        """The influence of a unit is the derivative of the estimates in its weight.

        Refits with a slightly larger and smaller weight know nothing of the formula. The
        sizes of the cells depend on the weights too, which ``cohort_shares="fixed"`` leaves out.
        """
        d = self._panel(45, seed=4)
        design = SurveyDesign(weights="w", psu="unit")

        def atts(frame):
            fit = self._fit(frame, method, design, {kind: [x]}, cohort_shares=shares)
            every = [fit.att] + [e["att"] for e in fit.group_time_effects.values()]
            for level, (attribute, _) in self.LEVELS.items():
                every += [e["att"] for e in getattr(fit.aggregate(level), attribute).values()]
            return fit, np.array(every)

        fit, every = atts(d)
        influence = []
        for unit in d["unit"].unique():
            up, down = (
                atts(d.assign(w=d["w"] * np.where(d["unit"] == unit, 1 + step, 1.0)))[1]
                for step in (1e-4, -1e-4)
            )
            influence.append((up - down) / 2e-4)
        influence = np.array(influence)
        n = len(influence)
        rows = self._standard_errors(fit)
        assert len(rows) == 1 + 5 + 2 + 3 + 3  # overall, cells, group, calendar, event
        assert len(every) == len(rows)
        cells = influence[:, 1:6]  # the overall ATT comes first
        for k, (se, share) in enumerate(rows.values()):
            total = cells @ share if shares == "fixed" else influence[:, k]
            assert se == pytest.approx(np.sqrt(n / (n - 1) * (total**2).sum()), rel=1e-5)

    @pytest.mark.parametrize(
        "params",
        [
            dict(),
            dict(cluster="block"),
            dict(cluster=False),
            dict(vcov_type="hc2"),
            dict(vcov_type="hc2_bm"),
            dict(vcov_type="conley"),
            dict(cohort_trends=True),
        ],
        ids=str,
    )
    def test_scores_and_means_enter_each_variance_together(self, params, monkeypatch):
        """Against a regression with every dummy, whose scores get the term by hand."""
        from diff_diff.conley import _compute_conley_meat

        d = self._panel()
        kernel = dict(cutoff=150.0, metric="haversine", kernel="bartlett", lag_cutoff=2)
        if params.get("vcov_type") == "conley":
            named = {f"conley_{k}": v for k, v in kernel.items() if k != "cutoff"}
            params = dict(params, conley_coords=("lat", "lon"), conley_cutoff_km=150.0, **named)
        fit = self._fit(d, covariates={"xtvar": ["z"]}, cohort_shares="fixed", **params)
        with monkeypatch.context() as patch:
            _given_covariates(patch)
            given = self._fit(d, covariates={"xtvar": ["z"]}, cohort_shares="fixed", **params)

        z, g, t = (d[c].to_numpy() for c in ("z", "g", "t"))
        cells = fit._gt_keys
        inside = [(g == a) & (t == b) for a, b in cells]
        cols = [1.0 * c for c in inside] + [c * (z - z[c].mean()) for c in inside]
        cols += [z] + [z * (g == a) for a in (3, 4)] + [z * (t == b) for b in range(2, 6)]
        cols += [1.0 * (t == b) for b in range(2, 6)]
        cols += [1.0 * (d["unit"] == u) for u in d["unit"].unique()]
        if params.get("cohort_trends"):
            cols += [t * (g == a) for a in (3, 4)]
        X, m = np.column_stack(cols), len(cells)
        inverse = np.linalg.pinv(X.T @ X, rcond=1e-12, hermitian=True)
        beta = inverse @ X.T @ d["ols"].to_numpy()
        resid = d["ols"].to_numpy() - X @ beta
        family = params.get("vcov_type", "hc1")
        by_row = params.get("cluster") is False or family in ("hc2", "conley")
        labels = np.arange(len(d)) if by_row else d[params.get("cluster", "unit")].to_numpy()
        if family.startswith("hc2"):
            for label in np.unique(labels):
                rows = labels == label
                values, vectors = np.linalg.eigh(np.eye(rows.sum()) - X[rows] @ inverse @ X[rows].T)
                root = np.where(values > 1e-9, 1 / np.sqrt(np.maximum(values, 1e-9)), 0.0)
                resid[rows] = vectors @ (root * (vectors.T @ resid[rows]))
        scores = (X @ inverse[:, :m]) * resid[:, None]
        means = np.zeros_like(scores)
        for k, c in enumerate(inside):
            n = len(np.unique(labels[c]))
            means[:, k] = cols[m + k] * beta[m + k] / c.sum() * np.sqrt(n / (n - 1))

        def variance(influence):
            if family == "conley":
                where = dict(coords=d[["lat", "lon"]].to_numpy(), time=t, unit=d["unit"].to_numpy())
                return _compute_conley_meat(influence[:, None], **where, **kernel)[0, 0]
            return (pd.Series(influence).groupby(labels).sum() ** 2).sum()

        before, after = self._standard_errors(given), self._standard_errors(fit)
        factor = before["overall"][0] / np.sqrt(variance(scores @ before["overall"][1]))
        for key, (se, share) in after.items():
            # The finite-sample factor of the scores is that of the family, for every row
            assert before[key][0] == pytest.approx(
                factor * np.sqrt(variance(scores @ share)), rel=1e-6
            )
            together = variance((factor * scores + means) @ share)
            assert se == pytest.approx(np.sqrt(together), rel=1e-6)
        assert fit.att == given.att
        if family == "hc2_bm":  # the degrees of freedom are those of the regression
            assert fit._bm_per_cell_dof == given._bm_per_cell_dof
            width = [np.diff(f.conf_int)[0] / f.se for f in (fit, given)]
            assert width[0] == pytest.approx(width[1], rel=1e-12)

    @pytest.mark.parametrize("case", ["nearly equal", "birth year"])
    @pytest.mark.parametrize("cutoff, lags", [(0.1, 0), (30.0, 2)])
    def test_conley_does_not_depend_on_how_covariates_are_written(self, case, cutoff, lags):
        """Two sets of covariates with the same span: x and x + 1e-5 z, or powers of a year."""
        d = self._panel(60, 2, unbalanced=False)
        d["lat"], d["lon"] = 30 + 0.1 * (d["unit"] % 8), 0.1 * (d["unit"] // 8)
        if case == "nearly equal":
            d["near"] = d["x"] + 1e-5 * d["z"]
            names, others = ["x", "near"], ["x", "z"]
        else:
            year = np.random.default_rng(1).integers(1920, 1961, len(d)) * 1.0
            names, others = ["b1", "b2", "b3"], ["c1", "c2", "c3"]
            for k in (1, 2, 3):
                d[f"b{k}"], d[f"c{k}"] = year**k, ((year - 1940) / 20) ** k
        params = dict(vcov_type="conley", conley_coords=("lat", "lon"), conley_cutoff_km=cutoff)
        rows = []
        for covariates in (names, others):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit = WooldridgeDiD(conley_lag_cutoff=lags, **params).fit(
                    d, "ols", "unit", "t", "g", xtvar=covariates
                )
            assert not [w for w in caught if "redundant" in str(w.message)]
            rows.append({key: se for key, (se, _) in self._standard_errors(fit).items()})
        assert rows[0] == pytest.approx(rows[1], rel=1e-6) and min(rows[1].values()) > 0

    @pytest.mark.parametrize("strata", [False, True])
    @pytest.mark.parametrize("shock", [1.0, 1e-4, 1e-9])
    def test_parts_that_nearly_cancel(self, shock, strata):
        """The effects differ within the PSUs, but their PSU means hardly do.

        The scores and the covariate means are then large and nearly cancel in each PSU, so
        the variance has to come from their sum. The direct calculation is regression
        adjustment with two periods.
        """
        rng = np.random.default_rng(0)
        psu = np.repeat(np.arange(24), 6)
        n, treated = len(psu), psu % 2 == 1
        x = rng.normal(size=n)
        within = rng.normal(size=n) + x
        within -= (np.bincount(psu, within) / 6)[psu]
        change = 0.3 * x + shock * rng.normal(size=24)[psu] + treated * (within + 1.5 * shock)
        d = pd.DataFrame(dict(unit=np.tile(np.arange(n), 2), t=np.repeat([1, 2], n), w=1.0))
        d["g"], d["x"], d["psu"] = np.tile(2 * treated, 2), np.tile(x, 2), np.tile(psu, 2)
        d["st"], d["ols"] = d["psu"] // 6, np.r_[np.zeros(n), change]
        design = SurveyDesign(weights="w", psu="psu", strata="st" if strata else None)
        fit = self._fit(d, design=design, covariates={"xtvar": ["x"]})

        mean, centre = x[~treated].mean(), x[~treated] - x[~treated].mean()
        slope = centre @ change[~treated] / (centre @ centre)
        left = change - change[~treated].mean() - slope * (x - mean)
        att, size = left[treated].mean(), treated.sum()
        influence = np.zeros(n)
        influence[treated] = (left[treated] - att) / size
        share = 1 / (n - size) + centre * (x[treated].mean() - mean) / (centre @ centre)
        influence[~treated] = -share * left[~treated]
        totals = pd.Series(np.bincount(psu, influence))
        groups = totals.groupby(np.arange(24) // 6 if strata else np.zeros(24))
        direct = np.sqrt(sum(len(v) * v.var(ddof=1) for _, v in groups))
        assert fit.att == pytest.approx(att, rel=1e-5)
        assert fit.se == pytest.approx(direct, rel=1e-5)
        assert direct < shock and fit.p_value < 0.05

    @pytest.mark.parametrize("second", ["z", "x + 2e-6 * z"])
    def test_survey_variance_of_nearly_equal_covariates(self, second):
        """The two ways to write the covariates are one model, with one direct PSU calculation.

        The scores must not be scaled by the solver's covariance, which is inaccurate here.
        """
        rng = np.random.default_rng(0)
        psu = np.repeat(np.arange(24), 6)
        n, treated = len(psu), psu % 2 == 1
        x, z = rng.normal(size=n), rng.normal(size=n)
        within = rng.normal(size=n) + x
        within -= (np.bincount(psu, within) / 6)[psu]
        change = 0.3 * x + 1e-6 * rng.normal(size=24)[psu] + treated * (within + 1.5e-6)
        d = pd.DataFrame(dict(unit=np.tile(np.arange(n), 2), t=np.repeat([1, 2], n), w=1.0))
        d["g"], d["psu"] = np.tile(2 * treated, 2), np.tile(psu, 2)
        d["x"], d["second"] = np.tile(x, 2), np.tile(z if second == "z" else x + 2e-6 * z, 2)
        d["ols"] = np.r_[np.zeros(n), change]
        design = SurveyDesign(weights="w", psu="psu")
        fit = self._fit(d, design=design, covariates={"xtvar": ["x", "second"]})

        # Regression adjustment with the covariates x and z
        design_matrix = np.column_stack([np.ones(n), x, z])
        inverse = np.linalg.inv(design_matrix[~treated].T @ design_matrix[~treated])
        coefs = inverse @ design_matrix[~treated].T @ change[~treated]
        left = change - design_matrix @ coefs
        att, size = left[treated].mean(), treated.sum()
        influence = np.zeros(n)
        influence[treated] = (left[treated] - att) / size
        share = design_matrix[~treated] @ inverse @ design_matrix[treated].mean(axis=0)
        influence[~treated] = -share * left[~treated]
        direct = np.sqrt(24 * np.bincount(psu, influence).var(ddof=1))
        assert fit.att == pytest.approx(att, abs=0.01 * direct)
        assert fit.se == pytest.approx(direct, rel=1e-4)

    def test_one_masked_cell_does_not_take_the_means_from_the_others(self):
        rng = np.random.default_rng(0)
        X, resid, means = rng.normal(size=(50, 3)), rng.normal(size=50), rng.normal(size=(50, 3))
        inverse = np.linalg.inv(X.T @ X)
        given = inverse @ (X * resid[:, None] ** 2).T @ X @ inverse
        args = (means / 50, X, np.eye(3), resid, None, None, None)
        every = wooldridge_module._add_mean_influence(given, *args)
        given[1, :] = given[:, 1] = np.nan
        others = wooldridge_module._add_mean_influence(given, *args)
        assert np.isnan(others[1]).all() and np.isnan(others[:, 1]).all()
        keep = np.ix_([0, 2], [0, 2])
        np.testing.assert_allclose(others[keep], every[keep], rtol=1e-12)
        # Nor does a derivative of that cell that is not finite
        gradients = np.eye(3)
        gradients[1] = np.nan
        again = wooldridge_module._add_mean_influence(given, args[0], X, gradients, *args[3:])
        np.testing.assert_array_equal(again[keep], others[keep])

    @pytest.mark.parametrize(
        "params",
        [
            dict(),
            dict(cluster="block"),
            dict(cluster=False),
            dict(cohort_trends=True),
            dict(vcov_type="hc2"),
            dict(vcov_type="hc2_bm"),
        ],
        ids=lambda params: str(params),
    )
    def test_nearly_collinear_powers(self, params):
        """A birth year, its square and cube give the standard errors of the centred powers.

        The covariance of the solver, which is less exact for the raw powers, does not enter.
        """
        d = self._panel(60, unbalanced=False)
        d["block"] = d["unit"] // 3
        year = np.random.default_rng(0).integers(1940, 1996, 60)[d["unit"]].astype(float)
        errors = []
        for x in (year, (year - 1968) / 16):
            for power in (1, 2, 3):
                d[f"x{power}"] = x**power
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = WooldridgeDiD(**params).fit(
                    d, "ols", "unit", "t", "g", exovar=["x1", "x2", "x3"]
                )
            errors.append({key: se for key, (se, _) in self._standard_errors(fit).items()})
        assert errors[0] == pytest.approx(errors[1], rel=1e-8) and min(errors[1].values()) > 0

    @pytest.mark.parametrize("scale", [1.0, 1e-6, 1e6])
    @pytest.mark.parametrize(
        "seed, covariates", [(4, dict(xtvar=["z"])), (None, {})], ids=["covariate", "none"]
    )
    def test_negative_conley_variance_is_withheld(self, seed, covariates, scale):
        """Whatever the units of the outcome: NaN, not 0, and a warning that says so."""
        params = dict(
            vcov_type="conley",
            conley_coords=("lat", "lon"),
            conley_cutoff_km=0.22,
            conley_metric="euclidean",
            conley_kernel="uniform",
            conley_lag_cutoff=2,
            cohort_shares="fixed",  # the sizes have a check of their own
        )
        negative = 0
        for draw in range(60) if seed is None else [seed]:
            d = self._panel(60, draw, unbalanced=False)
            d["lat"], d["lon"], d["ols"] = 0.0, (d["unit"] % 10) / 10, scale * d["ols"]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit = WooldridgeDiD(**params).fit(d, "ols", "unit", "t", "g", **covariates)
            variances = np.diag(fit._gt_vcov)
            for key, variance in zip(fit._gt_keys, variances):
                row = fit.group_time_effects[key]
                if variance < 0:
                    assert_nan_inference({k: v for k, v in row.items() if k != "att"})
                else:
                    assert row["se"] == pytest.approx(np.sqrt(variance), rel=1e-12)
            told = [w for w in caught if "materially negative eigenvalue" in str(w.message)]
            if (variances < 0).any():
                negative += 1
                named = [w for w in caught if "estimated variance of" in str(w.message)]
                assert len(told) == len(named) == 1 and "withheld (NaN)" in str(told[0].message)
                fit.aggregate("event_study")
                for lag, row in fit.event_study_effects.items():
                    w = np.array([fit._gt_weights[k] * (k[1] - k[0] == lag) for k in fit._gt_keys])
                    assert np.isnan(row["se"]) == (w @ fit._gt_vcov @ w < 0)
            if seed is not None:
                assert np.linalg.eigvalsh(fit._gt_vcov)[0] < 0 and variances[0] < 0
                assert fit.group_time_effects[(3, 4)]["se"] > 0 and fit.se > 0
        assert negative >= 1

    @pytest.mark.parametrize("calendar", [1, 10**6])
    def test_negative_conley_variance_with_cohort_trends(self, calendar):
        """The units of the calendar, and so the size of the trend terms, do not matter."""
        d = self._panel(60, 5, unbalanced=False)
        d["lat"], d["lon"] = 0.0, (d["unit"] % 10) / 10
        d["t"], d["g"] = d["t"] * calendar, d["g"] * calendar
        params = dict(vcov_type="conley", conley_coords=("lat", "lon"), conley_cutoff_km=0.22)
        params.update(conley_metric="euclidean", conley_kernel="uniform", conley_lag_cutoff=2)
        params["cohort_shares"] = "fixed"  # the sizes have a check of their own
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = WooldridgeDiD(cohort_trends=True, **params).fit(d, "ols", "unit", "t", "g")
        assert np.isfinite(fit.att) and np.isnan(fit.se)
        assert [np.isnan(fit.group_time_effects[k]["se"]) for k in fit._gt_keys] == [True] * 3 + [
            False
        ] * 2
        told = [str(w.message) for w in caught if "negative" in str(w.message)]
        assert len(told) == 2 and "materially negative eigenvalue" in told[0]
        assert "variance of the overall ATT, ATT(g=" in told[1]
        # An average has its own warning, which names it
        with pytest.warns(UserWarning, match=r"variance of group 3\d* is negative") as caught:
            fit.aggregate("group")
        assert len(caught) == 1
        assert [np.isnan(row["se"]) for row in fit.group_effects.values()] == [True, False]

    def test_negative_variance_warns_if_the_conley_check_does_not(self, monkeypatch):
        from diff_diff import conley

        monkeypatch.setattr(conley, "_validate_meat_psd", lambda *args, **kwargs: None)
        d = self._panel(60, 4, unbalanced=False)
        d["lat"], d["lon"] = 0.0, (d["unit"] % 10) / 10
        params = dict(vcov_type="conley", conley_coords=("lat", "lon"), conley_cutoff_km=0.22)
        params.update(conley_metric="euclidean", conley_kernel="uniform", conley_lag_cutoff=2)
        with pytest.warns(UserWarning, match=r"variance of ATT\(g=3, t=3\) is negative") as caught:
            fit = WooldridgeDiD(**params).fit(d, "ols", "unit", "t", "g", xtvar=["z"])
        assert sum("negative" in str(w.message) for w in caught) == 1
        assert caught[0].filename == __file__
        assert_nan_inference(
            {k: v for k, v in fit.group_time_effects[(3, 3)].items() if k != "att"}
        )

    @pytest.mark.parametrize("covariates", [["z"], ["z", "zz"], ["zz", "z"]])
    def test_covariate_constant_in_a_cell_up_to_rounding(self, covariates):
        """No slope there, whether or not a second covariate makes the solver drop columns."""
        d = self._panel(60, unbalanced=False)
        cell = (d["g"] == 3) & (d["t"] == 3)
        d.loc[cell, "z"] = 1 + 1e-14 * d["x"][cell]
        d["zz"] = 2 * d["z"]
        with pytest.warns(UserWarning, match=r"varies with the covariates in ATT\(g=3, t=3\) \("):
            fit = WooldridgeDiD().fit(d, "ols", "unit", "t", "g", xtvar=covariates)
        assert fit.att == pytest.approx(1.0510, abs=1e-3) and np.isnan(fit.se)
        for key, row in fit.group_time_effects.items():
            assert np.isfinite(row["att"]) and np.isnan(row["se"]) == (key == (3, 3))

    def test_each_average_is_computed_once(self, monkeypatch):
        from diff_diff import wooldridge_results

        fit, calls = self._fit(self._panel(), cohort_shares="fixed"), []
        variance = wooldridge_results.contrast_variance
        monkeypatch.setattr(
            wooldridge_results, "contrast_variance", lambda *a: calls.append(1) or variance(*a)
        )
        fit.aggregate("event_study")
        assert len(calls) == len(fit.event_study_effects) == 3

    def test_conley_average_with_a_negative_variance_is_withheld(self):
        from diff_diff.wooldridge_results import contrast_se

        vcov = np.array([[1.0, -1.5], [-1.5, 1.0]])
        for scale in (1.0, 1e-20, 1e12):
            assert np.isnan(contrast_se(np.array([0.5, 0.5]), scale * vcov))
            assert contrast_se(np.array([1.0, 0.0]), scale * vcov) == np.sqrt(scale)
            # Rounding, on either side of the exact 0
            for off in (-1.0 - 1e-15, -1.0 + 1e-15):
                residue = scale * np.array([[1.0, off], [off, 1.0]])
                assert np.isnan(contrast_se(np.array([0.5, 0.5]), residue))
            # Small but not rounding
            small = scale * np.array([[1.0, -1.0 + 1e-10], [-1.0 + 1e-10, 1.0]])
            assert contrast_se(np.array([0.5, 0.5]), small) > 0
        # No variance in any cell, as in a full census: a genuine 0
        assert contrast_se(np.array([0.5, 0.5]), np.zeros((2, 2))) == 0.0

    @pytest.mark.parametrize("scale", [1.0, 0.01, 3.0, 1e4])
    @pytest.mark.parametrize("covariates", [{"exovar": ["x"]}, {}], ids=["covariate", "none"])
    @pytest.mark.parametrize("variance", ["cr1", "hc2_bm", "survey"])
    def test_average_whose_parts_cancel_is_withheld(self, variance, covariates, scale):
        """Without noise, effects 1.5 + x and 1.5 - x average to 1.5 in every unit.

        The variance of the average is 0; its rounding residue is no standard error.
        """
        x = np.random.default_rng(1).normal(size=30)
        d = pd.DataFrame(dict(unit=np.repeat(np.arange(30), 3), t=np.tile([1, 2, 3], 30), w=1.0))
        d["g"], d["x"] = np.where(d["unit"] < 15, 2, 0), x[d["unit"]]
        effect = np.select([d["t"] == 2, d["t"] == 3], [1.5 + d["x"], 1.5 - d["x"]], 0.0)
        d["ols"] = scale * (d["unit"] + 0.5 * d["t"] + (d["g"] == 2) * effect)
        estimator = WooldridgeDiD(vcov_type="hc2_bm" if variance == "hc2_bm" else "hc1")
        design = SurveyDesign(weights="w", psu="unit") if variance == "survey" else None
        with pytest.warns(RuntimeWarning, match="1 estimate.*rounding level.*the overall ATT"):
            fit = estimator.fit(d, "ols", "unit", "t", "g", survey_design=design, **covariates)
        with pytest.warns(RuntimeWarning, match="1 estimate.*rounding level.*group 2"):
            fit.aggregate("group")
        fields = ("se", "t_stat", "p_value", "conf_int")
        assert_nan_inference({k: getattr(fit, k) for k in fields})
        assert_nan_inference({k: fit.group_effects[2][k] for k in fields})
        assert fit.att == pytest.approx(1.5 * scale)
        cells = fit.group_time_effects.values()
        assert all(0.1 * scale < c["se"] < scale and c["p_value"] < 0.05 for c in cells)

    def test_negative_variance_next_to_a_much_noisier_cell(self):
        """It is not taken for rounding of the noisier one: NaN and a warning, not 0."""
        d = self._panel(60, unbalanced=False)
        fit = WooldridgeDiD().fit(d, "ols", "unit", "t", "g")
        noisy = fit._gt_keys.index((3, 5))
        fit._gt_vcov = np.zeros_like(fit._gt_vcov)
        np.fill_diagonal(fit._gt_vcov, 1.0)
        fit._gt_vcov[noisy, noisy] = 2e14
        first = fit._gt_keys.index((3, 3))
        fit._gt_vcov[first, first] = -2.0
        with pytest.warns(UserWarning, match="variance of period 3 is negative"):
            fit.aggregate("calendar")
        assert np.isnan(fit.calendar_effects[3]["se"]) and fit.calendar_effects[5]["se"] > 0

    @pytest.mark.parametrize("distance, left_out", [(1e-5, False), (8e-7, True)])
    def test_conley_leaves_out_what_the_regression_left_out(self, distance, left_out, monkeypatch):
        """z is written as x + distance * z. The scores belong to the ATTs that are reported.

        With an outcome as residuals, the score influence sums to the ATTs of that outcome.
        """
        import diff_diff.wooldridge as module

        d = self._panel(60, seed=2, unbalanced=False)
        d["x"] += np.random.default_rng(9).normal(scale=0.15, size=len(d))
        plain = d.copy()
        d["z"] = d["x"] + distance * d["z"]
        params = dict(
            vcov_type="conley",
            conley_coords=("lat", "lon"),
            conley_cutoff_km=150.0,
            conley_lag_cutoff=1,
        )
        outcome, atts = [], []
        covariance, solve = module._conley_covariance, module.solve_ols

        def recording_solve(X, y, **kwargs):
            outcome.append(y)
            return solve(X, y, **kwargs)

        def recording(mean_influence, X, cells, residuals, clusters, **kwargs):
            with monkeypatch.context() as patch, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                patch.setattr(
                    "diff_diff.conley._compute_conley_meat", lambda s, *a, **k: s.sum(axis=0)
                )
                nothing = np.zeros_like(mean_influence)
                atts.append(covariance(nothing, X, cells, outcome[-1], clusters, **kwargs))
            return covariance(mean_influence, X, cells, residuals, clusters, **kwargs)

        monkeypatch.setattr(module, "solve_ols", recording_solve)
        monkeypatch.setattr(module, "_conley_covariance", recording)
        fits = []
        for data in (plain, d):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fits.append(
                    WooldridgeDiD(**params).fit(data, "ols", "unit", "t", "g", xtvar=["x", "z"])
                )
            told = ["the regression leaves them out" in str(w.message) for w in caught]
            assert sum(told) == (left_out and data is d)
            effects = [e["att"] for e in fits[-1].group_time_effects.values()]
            np.testing.assert_allclose(atts[-1], effects, atol=1e-7)
        if not left_out:
            assert fits[1].att == pytest.approx(fits[0].att, rel=1e-7)
            assert fits[1].se == pytest.approx(fits[0].se, rel=1e-7)

    @pytest.mark.parametrize("distance, warned", [(1.155388815947541e-6, True), (2e-6, False)])
    def test_conley_warns_at_the_cutoff_of_the_regression(self, distance, warned):
        """At the first distance a singular value is 1e-7 of the largest up to rounding.

        The regression can leave that direction out while the scores use it, or the reverse.
        """
        d = self._panel(60, seed=2, unbalanced=False)
        d["x"] += np.random.default_rng(9).normal(scale=0.15, size=len(d))
        d["lat"], d["lon"] = 0.0, 2.0 * np.random.default_rng(29).integers(2, size=60)[d["unit"]]
        d.loc[(d["g"] == 4) & (d["t"] == 4), "ols"] -= 0.12
        d["z"] = d["x"] + distance * d["z"]
        d = d.sample(frac=1, random_state=2).reset_index(drop=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            WooldridgeDiD(
                vcov_type="conley",
                conley_coords=("lat", "lon"),
                conley_cutoff_km=150.0,
                conley_lag_cutoff=0,
            ).fit(d, "ols", "unit", "t", "g", xtvar=["x", "z"])
        told = [w for w in caught if "1 direction(s) of the design are below" in str(w.message)]
        assert len(told) == warned

    @pytest.mark.parametrize(
        "variance", ["cluster", "rows", "hc2", "hc2_bm", "survey", "classical"]
    )
    def test_scores_leave_out_what_the_regression_left_out(self, variance, monkeypatch):
        """With z = x + 8e-7 * z all columns have a coefficient, but one direction has no part.

        The standard error is that of a pseudo-inverse with the cutoff of the regression.
        """
        import diff_diff.wooldridge as module

        rng = np.random.default_rng(6)
        u, t = np.repeat(np.arange(20), 2), np.tile([1, 2], 20)
        g, x, z = np.where(u < 10, 2, 0), rng.normal(size=20)[u], rng.normal(size=20)[u]
        d = pd.DataFrame(dict(u=u, t=t, g=g, x=x, w=1.0 + u % 3))
        d["y"] = rng.normal(size=20)[u] + 0.3 * t + (2 + x + z) * ((g > 0) & (t >= g))
        d["y"] += rng.normal(size=40)
        d["z"] = x + 8e-7 * z
        solved, means = [], [np.zeros((40, 1))]
        solve, mean_influence = module.solve_ols, module._covariate_mean_influence

        def recording_solve(X, y, **kwargs):
            result = solve(X, y, **kwargs)
            solved.append((X, y, *result[:2]))
            return result

        def recording_means(*args):
            means.append(mean_influence(*args))
            return means[-1].copy()

        monkeypatch.setattr(module, "solve_ols", recording_solve)
        monkeypatch.setattr(module, "_covariate_mean_influence", recording_means)
        params = dict(rows=dict(cluster=False), cluster={}, survey={})
        design = SurveyDesign(weights="w", psu="u") if variance == "survey" else None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = WooldridgeDiD(**params.get(variance, dict(vcov_type=variance))).fit(
                d, "y", "u", "t", "g", exovar=["x", "z"], survey_design=design
            )
        told = [w for w in caught if "1 direction(s) of the design are below" in str(w.message)]
        assert len(told) == 1 and told[0].filename == __file__

        X, y, coefs, residuals = solved[0]
        kept = ~np.isnan(coefs)
        cell = int(kept[:1].sum()) if variance in ("hc2", "hc2_bm", "classical") else 0
        root = np.sqrt(d["w"] / d["w"].mean()).to_numpy() if design else np.ones(40)
        Xw = X[:, kept] * root[:, None]
        size = np.linalg.norm(Xw, axis=0)
        sv = np.linalg.svd(Xw / size, compute_uv=False)
        assert sv[-2] > 1.5e-7 * sv[0] and sv[-1] < 0.9e-7 * sv[0]
        inverse = np.linalg.pinv(Xw / size, rcond=1e-7)
        row = inverse[cell] / size[cell]
        assert row @ (root * y) == pytest.approx(fit.att, rel=1e-6)
        if variance == "classical":
            return  # its numbers are those of the solver
        projection = Xw @ (inverse / size[:, None])
        if variance == "hc2":
            residuals = residuals / np.sqrt(1 - np.diag(projection))
        elif variance == "hc2_bm":
            residuals = residuals.copy()
            for unit in range(20):
                block = np.ix_(u == unit, u == unit)
                values, vectors = np.linalg.eigh(np.eye(2) - projection[block])
                values = np.array([v**-0.5 if v > 1e-10 else 0.0 for v in values])
                residuals[u == unit] = (vectors * values) @ vectors.T @ residuals[u == unit]
        # The columns with a coefficient count, and the absorbed effects not nested in clusters
        factor = {"cluster": 20 / 19 * 39 / (40 - 5 - 2), "rows": 40 / (40 - 5 - 21)}
        influence = np.sqrt(factor.get(variance, 1.0)) * row * root * residuals + means[-1][:, 0]
        if variance not in ("rows", "hc2"):
            influence = np.bincount(u, influence)
        expected = np.sum(influence**2) * (20 / 19 if design else 1.0)
        assert fit.se == pytest.approx(np.sqrt(expected), rel=1e-6)

    @pytest.mark.parametrize("variance", [{}, dict(vcov_type="hc2"), dict(vcov_type="classical")])
    @pytest.mark.parametrize("gap", [None, 8e-7])
    def test_effects_at_zero_warn_about_directions_left_out(self, variance, gap):
        rng = np.random.default_rng(6)
        u, t = np.repeat(np.arange(20), 2), np.tile([1, 2], 20)
        g, x, z = np.where(u < 10, 2, 0), rng.normal(size=20)[u], rng.normal(size=20)[u]
        d = pd.DataFrame(dict(u=u, t=t, g=g, x=x, z=z if gap is None else x + gap * z))
        d["y"] = 0.3 * t + (2 + x + z) * ((g > 0) & (t >= g)) + rng.normal(size=40)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = WooldridgeDiD(demean_covariates=False, **variance).fit(
                d, "y", "u", "t", "g", exovar=["x", "z"]
            )
        assert np.isfinite(fit.se)
        told = [w for w in caught if "may not match the estimates" in str(w.message)]
        assert len(told) == (gap is not None)
        assert all(w.filename == __file__ for w in told)

    @pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
    def test_average_that_cancels_without_covariates(self, method):
        """The outcomes of each treated unit add up to 1 over the two treated periods."""
        n = 80
        unit, t = np.repeat(np.arange(n), 3), np.tile([1, 2, 3], n)
        d = pd.DataFrame(dict(unit=unit, t=t, g=np.where(unit < n // 2, 2, 0), y=0.5))
        up = np.random.default_rng(0).uniform(0.1, 0.4, n)[unit]
        d["y"] += np.select([t == 2, t == 3], [up, -up], 0.0)
        with pytest.warns(RuntimeWarning, match="the overall ATT"):
            result = WooldridgeDiD(method=method).fit(d, "y", "unit", "t", "g")
        for again in (False, True):  # aggregate() writes to the same result
            if again:
                result.se = result.t_stat = result.p_value = 1.0
                result.conf_int = (0.0, 1.0)
                result.aggregate("simple")
            values = [result.se, result.t_stat, result.p_value, *result.conf_int]
            assert np.isfinite(result.att) and np.isnan(values).all()
        assert np.isfinite([cell["se"] for cell in result.group_time_effects.values()]).all()

    @pytest.mark.parametrize("gap", [1.0, 0.001])
    def test_hc2_with_an_observation_that_is_fitted_exactly(self, gap):
        """A covariate that marks one row, also hidden in a near copy of another covariate."""
        d = self._panel(60, unbalanced=False)
        d["second"] = d.z * (gap < 1) + gap * ((d.unit == 0) & (d.t == 1))
        with pytest.warns(UserWarning, match=r"HC2 variance is undefined: 1 observation"):
            fit = WooldridgeDiD(vcov_type="hc2").fit(
                d, "ols", "unit", "t", "g", xtvar=["z", "second"]
            )
        assert fit.att == pytest.approx(1.0703930199)
        assert np.isnan([fit.se, fit.t_stat, fit.p_value, *fit.conf_int]).all()

    @pytest.mark.parametrize("vcov_type", ["hc1", "hc2", "classical"])
    def test_design_without_any_column_left_names_the_cell(self, vcov_type):
        # Other comparison units in each period: the fixed effects absorb the whole design
        t = np.repeat([1, 2], 20)
        treated = np.tile(np.arange(20) < 10, 2)
        u = np.where(treated, 0, 100 * t) + np.tile(np.arange(20), 2)
        d = pd.DataFrame(dict(u=u, t=t, g=np.where(treated, 2, 0), x=1.0 * ~treated))
        d["y"] = np.random.default_rng(1).normal(size=40)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match=r"\(2, 2\)"):
                WooldridgeDiD(vcov_type=vcov_type, demean_covariates=False).fit(
                    d, "y", "u", "t", "g", exovar=["x"]
                )

    def test_conley_builds_each_kernel_once(self):
        calls = []

        def metric(a, b):
            calls.append(len(a))
            return np.linalg.norm(a[:, None] - b[None], axis=2)

        self._fit(
            self._panel(unbalanced=False),
            vcov_type="conley",
            conley_coords=("lat", "lon"),
            conley_cutoff_km=2.0,
            conley_lag_cutoff=0,
            conley_metric=metric,
        )
        assert len(calls) == 7  # one per period, and two over the units for the cohort shares

    def test_two_periods_equal_regression_adjustment(self):
        """Callaway and Sant'Anna's regression estimator is the same number there."""
        rng = np.random.default_rng(1)
        n, x = 120, rng.normal(size=120)
        g, first = np.repeat([0, 2], n // 2), rng.normal(size=n)
        second = first + 0.3 * x + (g > 0) * (1 + x) + rng.normal(size=n)
        d = pd.DataFrame(dict(unit=np.tile(np.arange(n), 2), t=np.repeat([1, 2], n), w=1.0))
        d["g"], d["x"], d["ols"] = np.tile(g, 2), np.tile(x, 2), np.r_[first, second]
        design = SurveyDesign(weights="w", psu="unit")  # one small-sample factor for both
        ours = self._fit(d, design=design)
        theirs = CallawaySantAnna(estimation_method="reg").fit(
            d, "ols", "unit", "t", "g", covariates=["x"], survey_design=design
        )
        assert ours.att == pytest.approx(theirs.att, abs=1e-10)
        assert ours.se == pytest.approx(theirs.se, rel=1e-8)

    @pytest.mark.parametrize("method", ["ols", "poisson", "logit"])
    def test_units_level_and_order_do_not_matter(self, method):
        d = self._panel()
        base = self._standard_errors(self._fit(d, method, covariates={"xtvar": ["x", "z"]}))
        moved = d.assign(x=5 - 1e4 * d["x"], z=d["z"] / 1e3)
        for frame, names in (
            (d, ["z", "x"]),
            (moved, ["x", "z"]),
            (d.sample(frac=1, random_state=1), ["x", "z"]),
            (d.assign(again=2 * d["x"]), ["again", "x", "z"]),
        ):
            other = self._standard_errors(self._fit(frame, method, covariates={"xtvar": names}))
            assert {k: v[0] for k, v in other.items()} == pytest.approx(
                {k: v[0] for k, v in base.items()}, rel=1e-6
            )

    @pytest.mark.parametrize(
        "params, covariates",
        [
            (dict(), {"exovar": []}),
            (dict(method="poisson"), {"exovar": []}),
            (dict(method="logit"), {"exovar": []}),
            (dict(demean_covariates=False), None),
            (dict(vcov_type="classical"), None),
        ],
        ids=str,
    )
    def test_fits_without_an_estimated_mean_do_not_use_it(self, params, covariates, monkeypatch):
        d = self._panel()
        base = self._fit(d, covariates=covariates, **params)

        def refuse(*args, **kwargs):
            raise AssertionError("no covariate mean is estimated here")

        for name in ("_covariate_mean_influence", "_add_mean_influence"):
            monkeypatch.setattr(wooldridge_module, name, refuse)
        again = self._fit(d, covariates=covariates, **params)
        assert (again.att, again.se) == (base.att, base.se) and base.se > 0

    @pytest.mark.parametrize("weights", ["rademacher", "webb", "mammen"])
    def test_multiplier_bootstrap(self, weights, monkeypatch):
        d = self._panel(unbalanced=False)
        boot = dict(n_bootstrap=499, seed=3, bootstrap_weights=weights)
        analytical, fit = self._fit(d), self._fit(d, **boot)
        assert fit._bootstrap_used
        assert fit.se == pytest.approx(analytical.se, rel=0.12)
        monkeypatch.setattr(
            wooldridge_module,
            "_covariate_mean_influence",
            lambda effects, n, *args: np.zeros((n, len(effects))),
        )
        assert self._fit(d, **boot).se < 0.9 * fit.se

    def test_no_noise(self):
        """The effects differ between units, so their average has a sampling error."""
        d = self._panel(unbalanced=False)
        post = (d["g"] > 0) & (d["t"] >= d["g"])
        d["ols"] = d["unit"] % 7 + 0.3 * d["x"] * d["t"] + post * (1 + d["x"])
        fit = self._fit(d)
        x = d.drop_duplicates("unit").set_index("unit")[["g", "x"]]
        for (g, t), cell in fit.group_time_effects.items():
            assert cell["se"] == pytest.approx(x.loc[x["g"] == g, "x"].sem(), rel=1e-8)

    @staticmethod
    def _unidentified_slopes():
        """x is 0 in all controls and averages 0 in cohort 3; cohort 4 has no variation."""
        rng = np.random.default_rng(0)
        u, t = np.repeat(np.arange(90), 4), np.tile(np.arange(1, 5), 90)
        g = np.repeat([0, 3, 4], 30)[u]
        d = pd.DataFrame(dict(unit=u, t=t, g=g, x=np.where(g == 3, u % 30 - 14.5, 0.0) / 10))
        d["ols"] = rng.normal(size=90)[u] + (g > 0) * (t >= g) * (1 + d["x"])
        d["ols"] += rng.normal(size=len(d))
        return d

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    def test_effect_identified_but_not_how_it_varies(self, n_bootstrap, monkeypatch):
        import diff_diff.wooldridge as module

        params, solve, solved = dict(n_bootstrap=n_bootstrap, seed=1), module.solve_ols, []
        monkeypatch.setattr(module, "solve_ols", lambda *a, **k: solved.append(0) or solve(*a, **k))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = WooldridgeDiD(**params).fit(
                self._unidentified_slopes(), "ols", "unit", "t", "g", exovar=["x"]
            )
        assert len(solved) == 1  # no draws, which would all be NaN
        assert fit._bootstrap_used == (n_bootstrap > 0)
        told = [str(w.message) for w in caught if "how the effect varies" in str(w.message)]
        assert len(told) == 1 and "ATT(g=3, t=3), ATT(g=3, t=4) (" in told[0]
        assert np.isfinite(fit.att)
        assert_nan_inference(
            dict(se=fit.se, t_stat=fit.t_stat, p_value=fit.p_value, conf_int=fit.conf_int)
        )
        assert fit._headline_se_withheld and "covariates" in fit._inference_withheld_reason
        for level in self.LEVELS:
            fit.aggregate(level)
        withheld = {
            "cell": fit.group_time_effects,
            "group": fit.group_effects,
            "calendar": fit.calendar_effects,
            "event": fit.event_study_effects,
        }
        for level, rows in withheld.items():
            for key, row in rows.items():
                assert np.isfinite(row["att"])
                if (level, key) in (("cell", (4, 4)), ("group", 4)):
                    assert row["se"] > 0 and np.isfinite(row["p_value"])
                else:
                    assert_nan_inference({k: v for k, v in row.items() if k != "att"})
        # "classical" takes the covariates as fixed and needs no slopes
        assert self._fit(self._unidentified_slopes(), vcov_type="classical").se > 0

    @pytest.mark.parametrize("params", [dict(), dict(vcov_type="hc2_bm")], ids=str)
    def test_unidentified_slopes_do_not_depend_on_the_column_order(self, params):
        """Five categories on 20 units: which columns are tied is a matter of their order."""
        categories = np.random.default_rng(2).permuted(np.tile(np.arange(5), (8, 1)), axis=1)
        d = pd.DataFrame([(u, t) for u in range(20) for t in (1, 2)], columns=["unit", "t"])
        d["g"] = np.where(d["unit"] < 10, 2, 0)
        names = [f"z{j}" for j in range(5)]
        for j, name in enumerate(names):
            d[name] = 1.0 * (categories.ravel() == j)
        noise = np.random.default_rng(3).normal(size=40)
        d["ols"] = np.sin(d["unit"]) + 2 * ((d["g"] > 0) & (d["t"] == 2)) + 0.1 * noise
        atts = []
        for order in (names, names[::-1], names[:4], names[1:], names[2:] + names[:2]):
            fit = self._fit(d, covariates={"xgvar": order}, **params)
            atts.append(fit.att)
            assert np.isnan(fit.se) and fit._no_slopes == [(2, 2)]
        np.testing.assert_allclose(atts, atts[0], rtol=1e-9)

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    @pytest.mark.parametrize("size", [1.0, 1e-7, 1e-9])
    def test_unidentified_slope_of_a_covariate_that_varies_little(self, size, n_bootstrap):
        """After treatment x varies by ``size`` in the treated and not at all in the others.

        So its cell term equals its period term, whatever z next to it looks like.
        """
        rng = np.random.default_rng(0)
        u, t = np.repeat(np.arange(80), 2), np.tile([1, 2], 80)
        treated, post = u < 40, t == 2
        d = pd.DataFrame(dict(unit=u, t=t, g=np.where(treated, 2, 0), z=rng.normal(size=160)))
        sign = np.where(u % 2, -1.0, 1.0)
        d["x"] = np.where(treated, np.where(post, size * sign, rng.normal(size=160)), 0.0)
        d["ols"] = rng.normal(size=80)[u] + 0.5 * d["z"] + rng.normal(size=160)
        d["ols"] += (treated & post) * (2 + sign + 0.4 * d["z"])
        atts = []
        for order in (["x", "z"], ["z", "x"]):
            for units in (dict(x=1.0, z=1.0), dict(x=1e5, z=1e-3)):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = WooldridgeDiD(
                        rank_deficient_action="silent", n_bootstrap=n_bootstrap, seed=1
                    ).fit(
                        d.assign(**{k: d[k] * m for k, m in units.items()}),
                        "ols",
                        "unit",
                        "t",
                        "g",
                        xtvar=order,
                    )
                told = [str(w.message) for w in caught if "how the effect" in str(w.message)]
                assert len(told) == 1 and "ATT(g=2, t=2) (" in told[0]
                fit.aggregate("event_study")
                headline = dict(
                    se=fit.se, t_stat=fit.t_stat, p_value=fit.p_value, conf_int=fit.conf_int
                )
                for row in (headline, fit.group_time_effects[(2, 2)], fit.event_study_effects[0]):
                    assert_nan_inference({k: v for k, v in row.items() if k != "att"})
                atts.append(fit.att)
        np.testing.assert_allclose(atts, atts[0], rtol=1e-8)

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    @pytest.mark.parametrize("left_out", [False, True])
    def test_unidentified_slope_behind_a_column_that_is_nearly_a_period_effect(
        self, left_out, n_bootstrap, monkeypatch
    ):
        """After treatment x is 1 in the comparisons and 1 +- 2^-35 in the treated.

        The period term of x is then nearly the period effect and is removed, by the check
        against the fixed effects or, with more columns than rows, before the solve. What is
        left of it is tied to the term of the cell.
        """
        from diff_diff import wooldridge

        stayed, original = [], wooldridge._leave_out_spanned_covariates

        def leave_out(X, sizes, names, *args):
            out = original(X, sizes, names, *args)
            stayed.append(dict(zip(names, out[3])))
            return out

        monkeypatch.setattr(wooldridge, "_leave_out_spanned_covariates", leave_out)
        rng = np.random.default_rng(0)
        u, t = np.repeat(np.arange(40), 2), np.tile([1, 2], 40)
        treated, post, sign = u < 20, t == 2, np.where(u % 2, -1.0, 1.0)
        d = pd.DataFrame(dict(unit=u, t=t, g=np.where(treated, 2, 0), z=rng.normal(size=80)))
        d["x"] = np.where(post, 1 + 2.0**-35 * sign * treated, -np.abs(rng.normal(size=80)))
        d["ols"] = rng.normal(size=40)[u] + (treated & post) * (2 + sign) + rng.normal(size=80)
        others = [f"z{j}" for j in range(22 if left_out else 1)]
        d = d.assign(**{name: d["z"] * (j + 1) for j, name in enumerate(others)})
        atts = []
        for order in (["x", *others], [*others, "x"]):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit = WooldridgeDiD(
                    rank_deficient_action="silent", n_bootstrap=n_bootstrap, seed=1
                ).fit(d, "ols", "unit", "t", "g", xtvar=order)
            told = [str(w.message) for w in caught if "how the effect" in str(w.message)]
            assert len(told) == 1 and "ATT(g=2, t=2) (" in told[0]
            fit.aggregate("event_study")
            headline = dict(se=fit.se, t_stat=fit.t_stat, p_value=fit.p_value)
            headline["conf_int"] = fit.conf_int
            for row in (headline, fit.group_time_effects[(2, 2)], fit.event_study_effects[0]):
                assert_nan_inference({k: v for k, v in row.items() if k != "att"})
            atts.append(fit.att)
        assert atts[0] == pytest.approx(atts[1], rel=1e-8)
        assert len(stayed) == (2 if left_out else 0)
        assert not any(names["ft2_x_x"] for names in stayed)

    @pytest.mark.parametrize("vcov_type", ["hc1", "hc2_bm"])
    @pytest.mark.parametrize(
        "kind", ["correlated", "polynomial", "two units", "all categories", "fixed over time"]
    )
    def test_identified_slopes_are_not_withheld(self, kind, vcov_type):
        """Strongly related covariates, and columns that are removed without a consequence."""
        for seed in range(4):
            d, rng = self._panel(60, seed, unbalanced=seed % 2 == 1), np.random.default_rng(seed)
            age = 40 + 10 * d["z"]
            category = rng.integers(0, 3, len(d))
            columns = {
                "correlated": [d["z"], d["z"] + 1e-4 * rng.normal(size=len(d))],
                "polynomial": [age, age**2, age**3],
                "two units": [age, 1.8 * age + 32, 1e-6 * d["z"] ** 2],
                "all categories": [1.0 * (category == k) for k in range(3)],
                "fixed over time": [1e6 + d["x"], d["x"] ** 2],
            }[kind]
            names = [f"c{j}" for j in range(len(columns))]
            d = d.assign(**dict(zip(names, columns)))
            fits = [
                self._fit(d, covariates={"exovar": order}, vcov_type=vcov_type)
                for order in (names, names[::-1])
            ]
            assert fits[0]._no_slopes == fits[1]._no_slopes == []
            assert fits[0].se > 0 and fits[1].se == pytest.approx(fits[0].se, rel=1e-6)

    @pytest.mark.parametrize("method", ["ols", "poisson"])
    def test_one_treated_cluster_is_still_withheld(self, method):
        """The rows of the only treated cluster do not show how the cluster varies."""
        d = self._panel(unbalanced=False)
        d["site"] = np.where(d["g"] > 0, -1, d["unit"])
        with pytest.warns(UserWarning, match="rests on a single 'site' cluster"):
            fit = WooldridgeDiD(method=method, cluster="site").fit(
                d, method, "unit", "t", "g", exovar=["x"]
            )
        assert np.isfinite(fit.att) and np.isnan(fit.se)
        assert all(np.isnan(e["se"]) for e in fit.group_time_effects.values())

    @pytest.mark.parametrize("method", ["ols", "poisson", "logit"])
    def test_rows_with_zero_weight(self, method):
        d = self._panel(unbalanced=False)
        out = (d["unit"] % 6 == 1) & (d["t"] == 5)  # half of cohort 3 in one period
        d.loc[out, "w"] = 0.0
        design = SurveyDesign(weights="w", psu="unit")
        base = self._standard_errors(self._fit(d, method, design))
        moved = self._standard_errors(self._fit(d.assign(x=d["x"] + 10.0 * out), method, design))
        for key, (se, _) in base.items():
            assert se > 0 and moved[key][0] == pytest.approx(se, rel=1e-8)

    @pytest.mark.parametrize("method", ["poisson", "logit"])
    def test_subpopulation(self, method):
        """Units outside the domain count as PSUs, but add nothing to the variance.

        OLS refuses units without weight.
        """
        d = self._panel(120, unbalanced=False)
        d["w"], inside = 1.0, d["unit"] % 4 != 0
        design, domain = SurveyDesign(weights="w", psu="unit").subpopulation(d, inside)
        fit = self._standard_errors(self._fit(domain, method, design))
        only = self._standard_errors(
            self._fit(d[inside], method, SurveyDesign(weights="w", psu="unit"))
        )
        factor = np.sqrt((120 / 119) / (90 / 89))
        for key, (se, _) in only.items():
            assert fit[key][0] == pytest.approx(factor * se, rel=1e-7)

    @pytest.mark.slow
    @pytest.mark.parametrize("method", ["ols", "poisson"])
    def test_covers_the_effect_in_the_population(self, method, monkeypatch):
        """Mean standard error over the spread of the estimates, and coverage, in 400 draws.

        The effect in the population is 1 for OLS (x and z have mean 0). For Poisson it is
        the average over the draws, which is unbiased to within the noise of this check.
        """

        def simulate():
            fits = [
                self._fit(self._panel(240, seed, unbalanced=False), method) for seed in range(400)
            ]
            att, se = np.array([(f.att, f.se) for f in fits]).T
            center = 1.0 if method == "ols" else att.mean()
            return se.mean() / att.std(ddof=1), np.mean(np.abs(att - center) <= 1.96 * se)

        ratio, coverage = simulate()
        assert 0.92 < ratio < 1.09 and 0.92 < coverage < 0.98
        _given_covariates(monkeypatch)
        ratio, coverage = simulate()
        assert ratio < 0.9 and coverage < 0.92


class TestNonlinearRowsWithoutWeight:
    """Rows outside `SurveyDesign.subpopulation()` do not decide whether a fit is possible."""

    DESIGN = SurveyDesign(weights="w", strata="stratum", psu="psu")

    @staticmethod
    def _panel():
        rng = np.random.default_rng(5)
        rows = []
        for unit in range(360):
            first = (0, 3, 5)[unit % 3]
            weight = rng.uniform(0.5, 3.0)
            for wave in (1, 2, 3):
                p = 0.35 + 0.08 * (wave == 3) + 0.05 * (first == 3) + 0.15 * (first == wave == 3)
                y = float(rng.random() < p)
                rows.append((unit, wave, first, unit % 4, unit % 40, weight, y))
        return pd.DataFrame(rows, columns=["unit", "wave", "first", "stratum", "psu", "w", "y"])

    @staticmethod
    def _fit(data, method, design, **covariates):
        return WooldridgeDiD(method=method, rank_deficient_action="error").fit(
            data, "y", "unit", "wave", "first", survey_design=design, **covariates
        )

    @pytest.mark.parametrize("method", ["logit", "poisson"])
    def test_outcome_code_outside_the_domain(self, method):
        d = self._panel()
        refused = np.arange(len(d)) % 90 == 7
        fits = []
        for code in (-999.0, 0.0):
            coded = d.assign(y=d["y"].mask(refused, code))
            design, domain = self.DESIGN.subpopulation(coded, ~refused)
            fits.append(self._fit(domain, method, design))
        assert fits[0].att == fits[1].att and fits[0].se == fits[1].se > 0

    @pytest.mark.parametrize("covariates", [{}, {"exovar": ["x"]}])
    @pytest.mark.parametrize("method", ["logit", "poisson"])
    def test_never_treated_units_outside_the_domain(self, method, covariates):
        d = self._panel().assign(x=np.random.default_rng(6).normal(size=1080))
        inside = d["first"] > 0
        design, domain = self.DESIGN.subpopulation(d, inside)
        fit = self._fit(domain, method, design, **covariates)
        only = self._fit(d[inside], method, self.DESIGN, **covariates)
        assert fit.att == pytest.approx(only.att, rel=1e-8) and fit.se > 0

    @pytest.mark.parametrize("method, bad", [("logit", 2.0), ("poisson", -1.0)])
    def test_outcome_out_of_range_in_the_domain_is_refused(self, method, bad):
        d = self._panel()
        d.loc[0, "y"], d.loc[1, "y"] = bad, -999.0
        design, domain = self.DESIGN.subpopulation(d, d["y"] != -999.0)
        with pytest.raises(ValueError, match=f"method='{method}' requires") as err:
            self._fit(domain, method, design)
        assert "999" not in str(err.value) and f"{bad:.4f}" in str(err.value)
