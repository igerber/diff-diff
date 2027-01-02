"""The input contract (``docs/input-contract.md``), enforced by one shared entry step.

Every exported estimator whose ``fit`` takes an outcome column calls
``diff_diff._input_boundary.check_inputs`` once at entry. This file has two parts:

- unit tests of ``check_inputs`` for each class of outcome dtype;
- per-clause tests run over a dynamic roster: every exported ``BaseEstimator``
  subclass whose ``fit`` signature has ``outcome``. A new estimator is enrolled
  automatically and fails ``test_roster_is_documented`` until it has a recipe here.

Clauses covered so far: IC-01 (numeric outcomes are converted to ``float64``
exactly), IC-02 (non-numeric outcomes are refused), IC-03 (non-finite outcomes),
IC-07 (unit labels), IC-08 (row order),
IC-09 (duplicate unit-time rows), IC-10 (integer label widths), and IC-11 to IC-15
and IC-19 (the values time and cohort labels may take). Later sections check the convention on
the units and level of a covariate (REGISTRY.md, "Numerical conventions"), IC-27, IC-28 and
IC-29 (missing cluster labels).
"""

import collections
import functools
import inspect
import re
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import diff_diff
from diff_diff import _input_boundary, design
from diff_diff._base import BaseEstimator
from diff_diff._input_boundary import check_inputs
from diff_diff._learners import LinearLearner
from diff_diff.lwdid_sensitivity import robustness_pre_periods, sensitivity_no_anticipation
from tests.conftest import assert_nan_inference

# --------------------------------------------------------------------------- #
# Unit tests of check_inputs
# --------------------------------------------------------------------------- #


def _swapped(dtype):
    """``dtype`` in the byte order this host does not use (a non-native dtype)."""
    return np.dtype(dtype).newbyteorder("S")


def _frame(values, dtype=None):
    return pd.DataFrame({"y": pd.Series(values, dtype=dtype), "z": np.arange(len(values))})


def _dtype_error(dtype, hint):
    return re.escape(
        f"Est: outcome column 'y' has dtype {dtype}; outcomes must be real numbers. {hint}"
    )


def _exact_error(shown):
    return re.escape(
        f"Est: outcome column 'y' holds {shown}, which float64 cannot represent exactly."
    )


TO_NUMERIC = "Convert it first, for example pd.to_numeric(data['y'])."


def _missing_error(count, marker, owner="Est"):
    return re.escape(
        f"{owner}: outcome column 'y' has {count} missing or non-finite value(s), "
        f"such as {marker!r}. They are refused; drop or fix those rows before fitting"
    )


class TestConversion:
    @pytest.mark.parametrize(
        "values, dtype",
        [
            ([0, 7, 255], "uint8"),
            ([-3, 0, 120], "int8"),
            ([1, 2, 3], "uint64"),
            ([1, 2, 3], "Int64"),
            ([1, 2, 3], "UInt16"),
            ([0.5, 1.25, -2.0], "float16"),
            ([0.5, 1.25, -2.0], "float32"),
            ([0.5, 1.25, -2.0], "Float32"),
            ([True, False, True], "bool"),
            ([True, False, True], "boolean"),
        ],
    )
    def test_numeric_dtypes_convert_exactly(self, values, dtype):
        df = _frame(values, dtype)
        out = check_inputs(df, owner="Est", outcome="y")
        assert out["y"].dtype == np.float64
        np.testing.assert_array_equal(out["y"].to_numpy(), np.asarray(values, dtype=np.float64))
        assert df["y"].dtype == pd.Series(values, dtype=dtype).dtype  # caller untouched

    @pytest.mark.parametrize("dtype", ["Int64", "Float64", "boolean"])
    def test_nullable_missing_is_refused(self, dtype):
        values = [True, None, False] if dtype == "boolean" else [1, None, 3]
        with pytest.raises(ValueError, match=_missing_error(1, pd.NA)):
            check_inputs(_frame(values, dtype), owner="Est", outcome="y")

    def test_sparse_numeric_converts(self):
        df = pd.DataFrame({"y": pd.arrays.SparseArray([0, 2, 0, 5])})
        out = check_inputs(df, owner="Est", outcome="y")
        assert out["y"].dtype == np.float64
        np.testing.assert_array_equal(out["y"].to_numpy(), [0.0, 2.0, 0.0, 5.0])

    def test_arrow_numeric_converts(self):
        pytest.importorskip("pyarrow")
        out = check_inputs(_frame([1, 2, 3], "int64[pyarrow]"), owner="Est", outcome="y")
        np.testing.assert_array_equal(out["y"].to_numpy(), [1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match=_missing_error(1, pd.NA)):
            check_inputs(_frame([1, 2, None], "int64[pyarrow]"), owner="Est", outcome="y")

    @pytest.mark.parametrize(
        "values, expected",
        [
            ([1, 2.5, np.int16(4)], [1.0, 2.5, 4.0]),
            ([True, 2], [1.0, 2.0]),
        ],
    )
    def test_object_columns_of_real_numbers_convert(self, values, expected):
        out = check_inputs(_frame(values, object), owner="Est", outcome="y")
        assert out["y"].dtype == np.float64
        np.testing.assert_array_equal(out["y"].to_numpy(), expected)

    def test_float64_frame_is_returned_as_is(self):
        df = _frame([1.0, 2.0])
        assert check_inputs(df, owner="Est", outcome="y") is df

    def test_new_frame_and_caller_unchanged(self):
        df = _frame([1, 2], "int64")
        out = check_inputs(df, owner="Est", outcome="y")
        assert out is not df
        assert df["y"].dtype == np.int64
        assert out["z"].tolist() == df["z"].tolist()

    @pytest.mark.parametrize("data", [[1, 2], {"y": [1, 2]}, None, np.arange(3)])
    def test_non_dataframe_passes_through(self, data):
        assert check_inputs(data, owner="Est", outcome="y") is data

    def test_absent_column_or_no_outcome_passes_through(self):
        df = _frame([1, 2], "int64")
        assert check_inputs(df, owner="Est", outcome="missing") is df
        assert check_inputs(df, owner="Est", outcome=None) is df

    def test_unused_unit_categories_dropped(self):
        # On pandas < 3 a groupby over a categorical keeps unused categories,
        # which would add a unit with no rows (IC-07): they are dropped on the
        # fit's copy, the caller's frame is untouched.
        df = pd.DataFrame(
            {
                "unit": pd.Categorical(["a", "a", "b", "b"], categories=["a", "b", "gone"]),
                "t": [1, 2, 1, 2],
                "y": [1.0, 2.0, 3.0, 4.0],
            }
        )
        out = check_inputs(df, owner="Est", outcome="y", unit_time=("unit", "t"))
        assert list(out["unit"].cat.categories) == ["a", "b"]
        assert out["unit"].tolist() == df["unit"].tolist()
        assert list(df["unit"].cat.categories) == ["a", "b", "gone"]
        used = df.assign(unit=df["unit"].cat.remove_unused_categories())
        assert check_inputs(used, owner="Est", outcome="y", unit_time=("unit", "t")) is used

    def test_unused_unit_category_balance_checks(self):
        # IC-07 on the balance checks that run after entry: dropping a
        # zero-dose treated unit (ContinuousDiD) and the TWFE decomposition's
        # own count must not see an unused category as a unit with no rows.
        rng = np.random.default_rng(0)
        rows = []
        for u in range(30):
            g = 3 if u < 15 else 0
            for t in (1, 2, 3, 4):
                dose = 0.0 if (g == 0 or u == 0) else 1.0 + u % 3
                y = rng.normal() + (g > 0 and t >= g)
                rows.append(dict(unit=f"u{u:02d}", t=t, g=g, dose=dose, y=y))
        plain = pd.DataFrame(rows)
        labels = sorted(plain["unit"].unique())
        cat = plain.assign(unit=pd.Categorical(plain["unit"], categories=labels + ["gone"]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = diff_diff.decompose_twfe_weights(
                plain, outcome="y", unit="unit", time="t", first_treat="g"
            )
            b = diff_diff.decompose_twfe_weights(
                cat, outcome="y", unit="unit", time="t", first_treat="g"
            )
            np.testing.assert_allclose(a.estimate, b.estimate, rtol=1e-12)
            c = diff_diff.ContinuousDiD().fit(plain, "y", "unit", "t", "g", "dose")
            d = diff_diff.ContinuousDiD().fit(cat, "y", "unit", "t", "g", "dose")
            np.testing.assert_allclose(c.att, d.att, rtol=1e-12)

    def test_non_string_column_label(self):
        df = pd.DataFrame({0: np.array([1, 2], dtype="uint8"), 1: ["a", "b"]})
        out = check_inputs(df, owner="Est", outcome=0)
        assert out[0].dtype == np.float64
        assert df[0].dtype == np.uint8


class TestExactness:
    @pytest.mark.parametrize("value", [2**53, 2**53 + 2, -(2**53), 2**60])
    def test_integers_float64_holds_are_accepted(self, value):
        out = check_inputs(_frame([value, 0], "int64"), owner="Est", outcome="y")
        assert int(out["y"].iloc[0]) == value

    @pytest.mark.parametrize("value", [2**53 + 1, -(2**53) - 1, 2**60 + 1])
    def test_integers_float64_cannot_hold_are_refused(self, value):
        with pytest.raises(ValueError, match=_exact_error(repr(value))):
            check_inputs(_frame([value, 0], "int64"), owner="Est", outcome="y")

    def test_uint64_above_int64_range(self):
        value = 2**64 - 1
        with pytest.raises(ValueError, match=_exact_error(repr(value))):
            check_inputs(_frame([value, 0], "uint64"), owner="Est", outcome="y")

    def test_object_integer_not_exact_is_refused(self):
        with pytest.raises(ValueError, match=_exact_error(repr(2**53 + 1))):
            check_inputs(_frame([2**53 + 1, 1], object), owner="Est", outcome="y")

    @pytest.mark.parametrize("value", [10**400, 10**5000], ids=["1e400", "1e5000"])
    def test_object_integer_too_large_for_float64(self, value):
        # 10**5000 is past Python's integer-to-string digit limit: the message
        # must not call repr on it.
        shown = f"an integer of {value.bit_length()} bits"
        with pytest.raises(ValueError, match=_exact_error(shown)):
            check_inputs(_frame([value, 1], object), owner="Est", outcome="y")

    def test_exact_fractions_convert(self):
        out = check_inputs(
            _frame([Fraction(1, 2), Fraction(-3, 4), 2], object), owner="Est", outcome="y"
        )
        np.testing.assert_array_equal(out["y"].to_numpy(), [0.5, -0.75, 2.0])

    def test_inexact_fraction_is_refused(self):
        with pytest.raises(ValueError, match=_exact_error(repr(Fraction(1, 10)))):
            check_inputs(_frame([Fraction(1, 10), 1], object), owner="Est", outcome="y")

    def test_callaway_santanna_fraction_outcome_matches_float64(self):
        panel = _staggered_panel()
        kw = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        halves = panel["outcome"].map(lambda v: Fraction(int(v), 2))
        got = _fit("CallawaySantAnna", {}, panel.assign(outcome=halves), kw)
        expected = _fit("CallawaySantAnna", {}, panel.assign(outcome=panel["outcome"] / 2), kw)
        assert got.att == expected.att
        assert got.se == expected.se

    @pytest.mark.skipif(
        np.finfo(np.longdouble).nmant <= 52,
        reason="np.longdouble has no extra mantissa bits on this platform",
    )
    def test_longdouble_narrowing_must_be_exact(self):
        exact = np.array([1.5, 2.0], dtype=np.longdouble)
        out = check_inputs(pd.DataFrame({"y": exact}), owner="Est", outcome="y")
        np.testing.assert_array_equal(out["y"].to_numpy(), [1.5, 2.0])
        inexact = np.array([1.0, 1.0 + np.finfo(np.longdouble).eps], dtype=np.longdouble)
        with pytest.raises(ValueError, match="which float64 cannot represent exactly"):
            check_inputs(pd.DataFrame({"y": inexact}), owner="Est", outcome="y")


class TestRefusal:
    @pytest.mark.parametrize(
        "series, dtype_text, hint",
        [
            (pd.Series(["1.5", "2"], dtype=object), "object (holding str values)", TO_NUMERIC),
            (pd.Series(["1.5", "2"], dtype="string"), None, TO_NUMERIC),
            (pd.Series([1.5, 2.0], dtype="category"), "category", TO_NUMERIC),
            (pd.Series(pd.to_datetime(["2020-01-01"])), None, "Encode it as a number first."),
            (pd.Series(pd.to_timedelta([1], unit="s")), None, "Encode it as a number first."),
            (
                pd.Series(pd.period_range("2020", periods=2, freq="Y")),
                None,
                "Encode it as a number first.",
            ),
            (
                pd.Series([1 + 2j, 3.0]),
                "complex128",
                "Pass the real part explicitly, for example np.real(data['y']).",
            ),
        ],
    )
    def test_non_numeric_dtypes_raise_type_error(self, series, dtype_text, hint):
        df = pd.DataFrame({"y": series})
        shown = dtype_text if dtype_text is not None else str(series.dtype)
        with pytest.raises(TypeError, match=_dtype_error(shown, hint)):
            check_inputs(df, owner="Est", outcome="y")

    @pytest.mark.parametrize(
        "values, held",
        [(["1.5", 2.0], "str"), ([1, "a"], "str"), ([pd.Timestamp("2020"), 1.0], "Timestamp")],
    )
    def test_object_columns_with_non_numbers_raise(self, values, held):
        # The first non-number found is named; the column order puts it first or second.
        with pytest.raises(TypeError, match=re.escape(f"object (holding {held} values)")):
            check_inputs(_frame(values, object), owner="Est", outcome="y")

    def test_decimal_values_raise_with_rounding_hint(self):
        hint = "Convert it to float first, accepting the rounding: data['y'].astype(float)."
        with pytest.raises(TypeError, match=_dtype_error("object (holding Decimal values)", hint)):
            check_inputs(_frame([Decimal("1.5"), Decimal("2")], object), owner="Est", outcome="y")

    def test_complex_python_values_in_object_column_raise(self):
        with pytest.raises(TypeError, match=re.escape("object (holding complex values)")):
            check_inputs(_frame([1 + 1j, 2.0], object), owner="Est", outcome="y")


# --------------------------------------------------------------------------- #
# The roster: every exported estimator whose fit takes an outcome column
# --------------------------------------------------------------------------- #


def _roster():
    seen, out = set(), []
    for name in diff_diff.__all__:
        obj = getattr(diff_diff, name)
        if not inspect.isclass(obj) or id(obj) in seen or not issubclass(obj, BaseEstimator):
            continue
        seen.add(id(obj))
        if "outcome" in inspect.signature(obj.fit).parameters:
            out.append(obj)
    return sorted(out, key=lambda c: c.__name__)


ROSTER = _roster()

DOCUMENTED = {
    "BaconDecomposition",
    "CallawaySantAnna",
    "ChainedDiD",
    "ChaisemartinDHaultfoeuille",
    "ChangesInChanges",
    "ContinuousDiD",
    "DMLDiD",
    "DifferenceInDifferences",
    "DurationDiD",
    "EfficientDiD",
    "ForecastedTreatmentEffects",
    "HeterogeneousAdoptionDiD",
    "ImputationDiD",
    "LPDiD",
    "LWDiD",
    "RDPlot",
    "RegressionDiscontinuity",
    "SpilloverDiD",
    "StackedDiD",
    "SunAbraham",
    "SyntheticControl",
    "SyntheticDiD",
    "TROP",
    "TripleDifference",
    "TwoStageDiD",
    "TwoWayFixedEffects",
    "WooldridgeDiD",
}


def test_roster_is_documented():
    assert {c.__name__ for c in ROSTER} == DOCUMENTED


# IC-03 exemption: these estimators document their handling of missing outcomes in
# REGISTRY.md, so the boundary passes missing values on (infinite values are refused
# everywhere). All but ChainedDiD warn when they use it: ChainedDiD reads a missing
# outcome as an unobserved unit-date, which is its method, and handles it exactly.
EXEMPT = {
    "CallawaySantAnna",
    "ChainedDiD",
    "ChangesInChanges",
    "DMLDiD",
    "LPDiD",
    "RDPlot",
    "RegressionDiscontinuity",
    "TROP",
}


def test_exempt_estimators_are_on_the_roster():
    assert EXEMPT <= DOCUMENTED


# --------------------------------------------------------------------------- #
# Fixtures: small panels whose outcome holds integers in 0..1000
# --------------------------------------------------------------------------- #


def _integerize(df, col, top=1000):
    """Rescale a float outcome to integers in 0..top (exact in uint16, float32)."""
    y = df[col].to_numpy(dtype=float)
    out = df.copy()
    out[col] = np.round((y - y.min()) / (y.max() - y.min()) * top)
    return out


def _staggered_panel(n_units=60, n_periods=8, cohorts=(0, 4, 6), seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        ft = cohorts[u % len(cohorts)]
        lat, lon = 40.0 + 0.05 * (u // 6), -100.0 + 0.05 * (u % 6)
        x1, x2 = rng.standard_normal(), rng.standard_normal()
        for t in range(1, n_periods + 1):
            eff = 0.6 if (ft and t >= ft) else 0.0
            y = 0.3 * u / n_units + 0.1 * t + 0.2 * x1 + eff + rng.standard_normal() * 0.6
            rows.append((u, t, ft, int(ft > 0), int(t >= 4), y, lat, lon, x1, x2))
    df = pd.DataFrame(
        rows,
        columns=["unit", "time", "first_treat", "grp", "post", "outcome"]
        + ["lat", "lon", "x1", "x2"],
    )
    df["d"] = df["grp"] * df["post"]
    df["treated"] = ((df["first_treat"] > 0) & (df["time"] >= df["first_treat"])).astype(int)
    return _integerize(df, "outcome")


def _duration_panel(n=150, n_periods=6, seed=0):
    rng = np.random.default_rng(seed)
    s = np.arange(2, n_periods + 1)
    lam2 = 0.15 + 0.02 * s
    lam1 = lam2 + 0.05
    lam1[2:] += 0.3
    s2 = 0.8 * np.exp(-np.concatenate([[0.0], np.cumsum(lam2)]))
    s1 = 0.6 * np.exp(-np.concatenate([[0.0], np.cumsum(lam1)]))
    u = rng.uniform(size=2 * n)
    g = np.repeat([1, 0], n)
    surv = np.where(g[:, None] == 1, s1[None, :], s2[None, :])
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(2 * n), n_periods),
            "time": np.tile(np.arange(1, n_periods + 1), 2 * n),
            "treated": np.repeat(g, n_periods),
            "exited": (u[:, None] > surv).astype(int).ravel(),
        }
    )


def _had_panel(n_units=200, seed=3):
    rng = np.random.default_rng(seed)
    d = rng.uniform(0.0, 1.0, n_units)
    d[0] = 0.0
    dy = 0.3 * d + 0.1 * rng.standard_normal(n_units)
    df = pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n_units), 2),
            "period": np.tile([1, 2], n_units),
            "dose": np.column_stack([np.zeros(n_units), d]).ravel(),
            "outcome": np.column_stack([np.zeros(n_units), dy]).ravel(),
        }
    )
    return _integerize(df, "outcome")


def _rd_sample(n=400, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    y = 0.5 * x + 1.0 * (x >= 0) + 0.3 * rng.standard_normal(n)
    return _integerize(pd.DataFrame({"x": x, "y": y}), "y")


def _recipes():
    """name -> list of (label, constructor kwargs, data, fit kwargs)."""
    panel = _staggered_panel()
    block = panel[panel["first_treat"].isin([0, 4])].reset_index(drop=True)
    small_block = _staggered_panel(n_units=16, n_periods=6, cohorts=(0, 4), seed=11)
    sa_kw = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
    ddd = _integerize(diff_diff.generate_ddd_data(n_per_cell=60, seed=42), "outcome")
    sddd = _integerize(diff_diff.generate_staggered_ddd_data(seed=1), "outcome")
    did2 = _integerize(diff_diff.generate_did_data(seed=1), "outcome")
    cont = _integerize(diff_diff.generate_continuous_did_data(n_units=150, seed=1), "outcome")
    sc = _integerize(diff_diff.generate_synthetic_control_data(seed=1), "outcome")
    dcdh = _integerize(
        diff_diff.generate_reversible_did_data(n_groups=40, n_periods=5, seed=1), "outcome"
    )
    rd = _rd_sample()
    return {
        "BaconDecomposition": [("default", {}, panel, sa_kw)],
        "CallawaySantAnna": [("default", {}, panel, sa_kw)],
        "ChainedDiD": [("default", {}, panel, sa_kw)],
        "ChaisemartinDHaultfoeuille": [
            (
                "default",
                {},
                dcdh,
                dict(outcome="outcome", unit="group", time="period", treatment="treatment"),
            )
        ],
        "ChangesInChanges": [
            (
                "columns",
                dict(n_bootstrap=0),
                did2,
                dict(outcome="outcome", treatment="treated", time="post"),
            ),
            ("formula", dict(n_bootstrap=0), did2, dict(formula="outcome ~ treated * post")),
        ],
        "ContinuousDiD": [
            (
                "default",
                {},
                cont,
                dict(
                    outcome="outcome",
                    unit="unit",
                    time="period",
                    first_treat="first_treat",
                    dose="dose",
                ),
            )
        ],
        "DMLDiD": [
            ("default", dict(seed=0, n_folds=2), panel, dict(covariates=["x1", "x2"], **sa_kw))
        ],
        "DifferenceInDifferences": [
            ("columns", {}, block, dict(outcome="outcome", treatment="grp", post="post")),
            ("formula", {}, block, dict(formula="outcome ~ grp * post")),
        ],
        "DurationDiD": [
            (
                "default",
                dict(n_bootstrap=0),
                _duration_panel(),
                dict(
                    outcome="exited",
                    unit="unit",
                    time="time",
                    treatment="treated",
                    last_pre_period=3,
                ),
            )
        ],
        "EfficientDiD": [("default", {}, panel, sa_kw)],
        "ForecastedTreatmentEffects": [
            (
                "default",
                dict(forecast_window=3, variance_method="cross_sectional"),
                panel[panel["first_treat"] == 4].reset_index(drop=True),
                sa_kw,
            )
        ],
        "HeterogeneousAdoptionDiD": [
            (
                "default",
                dict(design="continuous_at_zero"),
                _had_panel(),
                dict(outcome="outcome", dose="dose", time="period", unit="unit"),
            )
        ],
        "ImputationDiD": [("default", {}, panel, sa_kw)],
        "LPDiD": [
            (
                "default",
                dict(pre_window=2, post_window=2),
                panel,
                dict(outcome="outcome", unit="unit", time="time", treatment="treated"),
            )
        ],
        "LWDiD": [
            (
                "default",
                {},
                block,
                dict(outcome="outcome", unit="unit", time="time", treatment="treated"),
            )
        ],
        "RDPlot": [("default", {}, rd, dict(outcome="y", running="x"))],
        "RegressionDiscontinuity": [("default", {}, rd, dict(outcome="y", running="x"))],
        "SpilloverDiD": [
            (
                "default",
                dict(rings=[0.0, 1.0], conley_coords=("lat", "lon")),
                panel,
                dict(outcome="outcome", unit="unit", time="time", treatment="treated"),
            )
        ],
        "StackedDiD": [("default", {}, panel, sa_kw)],
        "SunAbraham": [("default", {}, panel, sa_kw)],
        "SyntheticControl": [
            (
                "default",
                dict(seed=0, n_starts=1),
                sc,
                dict(outcome="outcome", treatment="treatment", unit="unit", time="period"),
            )
        ],
        "SyntheticDiD": [
            (
                "default",
                dict(n_bootstrap=10, seed=0),
                block,
                dict(
                    outcome="outcome",
                    treatment="grp",
                    unit="unit",
                    time="time",
                    post_periods=[4, 5, 6, 7, 8],
                ),
            )
        ],
        "TROP": [
            (
                "default",
                dict(
                    lambda_time_grid=[0.5],
                    lambda_unit_grid=[0.5],
                    lambda_nn_grid=[0.0],
                    n_bootstrap=2,
                    seed=0,
                ),
                small_block,
                dict(outcome="outcome", treatment="treated", unit="unit", time="time"),
            )
        ],
        "TripleDifference": [
            (
                "2x2x2",
                {},
                ddd,
                dict(outcome="outcome", group="group", partition="partition", post="time"),
            ),
            (
                "staggered",
                {},
                sddd,
                dict(
                    outcome="outcome",
                    unit="unit",
                    time="period",
                    first_treat="first_treat",
                    partition="eligibility",
                ),
            ),
        ],
        "TwoStageDiD": [("default", {}, panel, sa_kw)],
        "TwoWayFixedEffects": [
            (
                "static",
                {},
                block,
                dict(outcome="outcome", treatment="d", post="post", unit="unit"),
            ),
            (
                "event_study",
                {},
                panel,
                dict(
                    outcome="outcome",
                    treatment="grp",
                    unit="unit",
                    time="time",
                    event_study=True,
                    post_periods=[4, 5, 6, 7, 8],
                ),
            ),
        ],
        "WooldridgeDiD": [("default", {}, panel, sa_kw)],
    }


RECIPES = _recipes()
ENTRIES = [
    pytest.param(name, label, ctor, data, kw, id=f"{name}-{label}")
    for name in sorted(RECIPES)
    for (label, ctor, data, kw) in RECIPES[name]
]


def test_every_roster_class_has_a_recipe():
    assert set(RECIPES) == DOCUMENTED


def _outcome_column(kw):
    if "formula" in kw:
        return kw["formula"].split("~")[0].strip()
    return kw["outcome"]


def _fit(name, ctor, data, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(diff_diff, name)(**ctor).fit(data, **kw)


def _flatten(obj, prefix, out):
    """Collect every numeric value under ``obj`` into ``out`` keyed by path."""
    if isinstance(obj, dict):
        for key in sorted(obj, key=str):
            _flatten(obj[key], f"{prefix}.{key}", out)
    elif isinstance(obj, pd.DataFrame):
        for col in obj.columns:
            _flatten(obj[col], f"{prefix}[{col}]", out)
    elif isinstance(obj, pd.Series):
        if pd.api.types.is_numeric_dtype(obj.dtype) and not pd.api.types.is_bool_dtype(obj):
            out[prefix] = obj.to_numpy(dtype=float, na_value=np.nan)
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _flatten(item, f"{prefix}[{i}]", out)
    elif isinstance(obj, np.ndarray):
        if obj.dtype.kind in "iuf":
            out[prefix] = obj.astype(float)
    elif isinstance(obj, (bool, np.bool_)):
        return
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        out[prefix] = np.asarray([float(obj)])


CS_LEVELS = ("group_time", "event_study", "group", "calendar")


def _extract(result):
    """Every numeric output of a fit result, keyed by where it came from."""
    out = {}
    if hasattr(result, "to_dict"):
        _flatten(result.to_dict(), "to_dict", out)
    if hasattr(result, "to_dataframe"):
        try:
            _flatten(result.to_dataframe(), "to_dataframe", out)
        except (ValueError, TypeError):
            pass
        for level in CS_LEVELS:
            try:
                _flatten(result.to_dataframe(level=level), f"to_dataframe({level})", out)
            except (ValueError, TypeError, KeyError):
                pass
    for attr in sorted(dir(result)):
        if attr.startswith("get_") and attr.endswith("_df"):
            try:
                _flatten(getattr(result, attr)(), attr, out)
            except (ValueError, TypeError):
                pass
    for attr in ("coef", "vars_poly", "vars_bins", "event_study_vcov", "event_study_vcov_index"):
        if hasattr(result, attr):
            _flatten(getattr(result, attr), attr, out)
    return out


@pytest.fixture(scope="module")
def float64_results():
    cache = {}

    def get(name, label, ctor, data, kw):
        key = (name, label)
        if key not in cache:
            cache[key] = _extract(_fit(name, ctor, data, kw))
        return cache[key]

    return get


# --------------------------------------------------------------------------- #
# Per-clause tests over the roster
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dtype", ["uint16", "Int64", "float32"])
@pytest.mark.parametrize("name, label, ctor, data, kw", ENTRIES)
def test_ic01_integer_and_narrow_outcomes_match_float64(
    name, label, ctor, data, kw, dtype, float64_results
):
    col = _outcome_column(kw)
    if name == "DurationDiD" and dtype == "float32":
        dtype = "bool"  # the binary outcome: bool is the narrow form to test
    expected = float64_results(name, label, ctor, data.assign(**{col: data[col].astype(float)}), kw)
    narrow = data.assign(**{col: data[col].astype(dtype)})
    got = _extract(_fit(name, ctor, narrow, kw))
    assert expected, f"{name}-{label}: the extractor found no numeric output"
    assert got.keys() == expected.keys()
    for key in expected:
        np.testing.assert_allclose(
            got[key], expected[key], rtol=1e-14, atol=0, equal_nan=True, err_msg=key
        )


@pytest.mark.parametrize(
    "make_bad",
    [
        pytest.param(lambda s: s.astype(int).astype(str), id="digit-strings"),
        pytest.param(lambda s: s.astype("category"), id="category"),
        pytest.param(
            lambda s: pd.to_datetime(s.astype(int), unit="D", origin="2000-01-01"),
            id="datetime64",
        ),
    ],
)
@pytest.mark.parametrize("name, label, ctor, data, kw", ENTRIES)
def test_ic02_non_numeric_outcomes_refused(name, label, ctor, data, kw, make_bad):
    col = _outcome_column(kw)
    bad = data.assign(**{col: make_bad(data[col])})
    with pytest.raises(TypeError, match=re.escape(f"{name}: outcome column '{col}' has dtype")):
        _fit(name, ctor, bad, kw)


@pytest.mark.parametrize("name, label, ctor, data, kw", ENTRIES)
def test_every_roster_fit_calls_the_boundary(name, label, ctor, data, kw, monkeypatch):
    calls = []
    real = _input_boundary.check_inputs

    def spy(frame, **kwargs):
        calls.append(kwargs)
        return real(frame, **kwargs)

    monkeypatch.setattr(_input_boundary, "check_inputs", spy)
    _fit(name, ctor, data, kw)
    assert len(calls) == 1, calls
    assert calls[0]["owner"] == name
    assert calls[0]["outcome"] == _outcome_column(kw)
    expected = "unobserved" if name in EXEMPT else "refuse"
    assert calls[0].get("missing_outcome", "refuse") == expected


# --------------------------------------------------------------------------- #
# IC-03: non-finite outcomes
# --------------------------------------------------------------------------- #


def _row(data, kw, where):
    """Index of one row: a treated post-period row, or a control row."""
    if "running" in kw:
        side = data[kw["running"]] >= 0
        return data.index[side if where == "treated" else ~side][0]
    if "first_treat" in kw:
        ft, tm = data[kw["first_treat"]], data[kw["time"]]
        mask = (ft > 0) & (tm >= ft) if where == "treated" else ft == 0
    else:
        if "formula" in kw:
            treat = kw["formula"].split("~")[1].split("*")[0].strip()
        else:
            treat = kw.get("treatment") or kw.get("group") or kw.get("dose")
        mask = data[treat] > 0 if where == "treated" else data[treat] == 0
        if "post" in kw and where == "treated":
            mask &= data[kw["post"]] > 0
    return data.index[mask][0]


def _with_outcome_at(data, kw, where, value):
    col = _outcome_column(kw)
    out = data.copy()
    out[col] = out[col].astype("float64")
    out.loc[_row(out, kw, where), col] = value
    return out


REFUSING = [e for e in ENTRIES if e.values[0] not in EXEMPT]
EXEMPTED = [e for e in ENTRIES if e.values[0] in EXEMPT]
WARNING = [e for e in EXEMPTED if e.values[0] != "ChainedDiD"]


@pytest.mark.parametrize("marker", [np.nan, np.inf])
@pytest.mark.parametrize("name, label, ctor, data, kw", REFUSING)
def test_ic03_refusing_estimators_refuse_nan_and_inf(name, label, ctor, data, kw, marker):
    col = _outcome_column(kw)
    bad = _with_outcome_at(data, kw, "treated", marker)
    msg = f"{name}: outcome column '{col}' has 1 missing or non-finite value(s)"
    with pytest.raises(ValueError, match=re.escape(msg)):
        _fit(name, ctor, bad, kw)


@pytest.mark.parametrize("marker", [np.inf, -np.inf])
@pytest.mark.parametrize("name, label, ctor, data, kw", EXEMPTED)
def test_ic03_exempt_estimators_refuse_inf(name, label, ctor, data, kw, marker):
    col = _outcome_column(kw)
    bad = _with_outcome_at(data, kw, "treated", marker)
    msg = (
        f"{name}: outcome column '{col}' has 1 non-finite value(s) (+/-inf), "
        f"such as {marker!r}. {name} accepts missing values (NaN) but refuses infinite ones"
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        _fit(name, ctor, bad, kw)


def _warns_about_missing(name, ctor, data, kw):
    col = _outcome_column(kw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = getattr(diff_diff, name)(**ctor).fit(data, **kw)
    assert result is not None
    texts = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert any("missing" in t and f"'{col}'" in t for t in texts), texts


@pytest.mark.parametrize("where", ["treated", "control"])
@pytest.mark.parametrize("name, label, ctor, data, kw", WARNING)
def test_ic03_exempt_nan_warns(name, label, ctor, data, kw, where):
    _warns_about_missing(name, ctor, _with_outcome_at(data, kw, where, np.nan), kw)


@pytest.mark.parametrize("where", ["treated", "control"])
def test_ic03_chained_did_reads_missing_as_unobserved(where):
    # A missing outcome is an unobserved unit-date: the fit equals the fit on the
    # panel without that row, and the unit keeps its other dates.
    label, ctor, data, kw = RECIPES["ChainedDiD"][0]
    row = _row(data, kw, where)
    with_nan = _fit("ChainedDiD", ctor, _with_outcome_at(data, kw, where, np.nan), kw)
    without = _fit("ChainedDiD", ctor, data.drop(index=row), kw)
    assert with_nan.n_obs == without.n_obs == len(data) - 1
    got, want = _extract(with_nan), _extract(without)
    assert got.keys() == want.keys()
    for key in want:
        np.testing.assert_allclose(got[key], want[key], rtol=1e-14, equal_nan=True)


@pytest.mark.parametrize("method", ["local", "global"])
def test_ic03_trop_control_only_nan_warns(method):
    label, ctor, data, kw = RECIPES["TROP"][0]
    bad = _with_outcome_at(data, kw, "control", np.nan)
    route = {"method": method}
    if method == "global":  # the recipe's 0.5 decay leaves no weight on this panel
        route.update(lambda_time_grid=[0.0], lambda_unit_grid=[0.0])
    _warns_about_missing("TROP", {**ctor, **route}, bad, kw)


@pytest.mark.parametrize("route", [{"panel": False}, {"allow_unbalanced_panel": True}])
def test_ic03_callaway_santanna_routes_warn(route):
    label, ctor, data, kw = RECIPES["CallawaySantAnna"][0]
    if route.get("panel") is False:  # repeated cross-sections: one row per unit ID
        data = data.assign(**{kw["unit"]: np.arange(len(data))})
    bad = _with_outcome_at(data, kw, "control", np.nan)
    _warns_about_missing("CallawaySantAnna", {**ctor, **route}, bad, kw)


# --------------------------------------------------------------------------- #
# Regression: CallawaySantAnna on narrow outcome dtypes (the IC-01/IC-02 TODO row)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dtype", ["uint8", "float16", "Int64", "bool"])
def test_callaway_santanna_narrow_outcomes_match_float64(dtype):
    panel = _staggered_panel()
    top = 1 if dtype == "bool" else 100  # values exact in uint8 and float16
    panel = _integerize(panel, "outcome", top=top)
    kw = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
    expected = _fit("CallawaySantAnna", {}, panel, kw)
    got = _fit("CallawaySantAnna", {}, panel.assign(outcome=panel["outcome"].astype(dtype)), kw)
    assert got.att == expected.att
    assert got.se == expected.se
    pd.testing.assert_frame_equal(got.to_dataframe(), expected.to_dataframe())


# --------------------------------------------------------------------------- #
# Wrapper dtypes are classified by the values they hold (local review, round 1)
# --------------------------------------------------------------------------- #

ENCODE = "Encode it as a number first."


class TestWrapperDtypes:
    @pytest.mark.parametrize(
        "series",
        [
            pd.Series(pd.arrays.SparseArray(pd.to_datetime(["2020-01-01", "2020-01-02"]).values)),
            pd.Series(pd.arrays.SparseArray(pd.to_timedelta([1, 2], unit="D").values)),
            pd.Series(pd.interval_range(0, 2)),
        ],
        ids=["sparse-datetime", "sparse-timedelta", "interval"],
    )
    def test_temporal_values_in_wrappers_are_refused(self, series):
        df = pd.DataFrame({"y": series})
        with pytest.raises(TypeError, match=_dtype_error(series.dtype, ENCODE)):
            check_inputs(df, owner="Est", outcome="y")

    def test_sparse_datetime_outcome_refused_by_public_fit(self):
        panel = _staggered_panel()
        days = pd.to_datetime(panel["outcome"].astype(int), unit="D", origin="2000-01-01")
        bad = panel.assign(outcome=pd.arrays.SparseArray(days.values))
        kw = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        with pytest.raises(TypeError, match="CallawaySantAnna: outcome column 'outcome'"):
            _fit("CallawaySantAnna", {}, bad, kw)

    @pytest.mark.parametrize(
        "value, held, hint",
        [
            (Decimal("NaN"), "Decimal", None),
            (complex(np.nan, 1.0), "complex", None),
            (np.timedelta64(3, "D"), "timedelta64", ENCODE),
            (np.datetime64("2020-01-01"), "datetime64", ENCODE),
        ],
    )
    def test_non_real_objects_are_refused_even_when_nan_like(self, value, held, hint):
        match = re.escape(f"object (holding {held} values)")
        if hint is not None:
            match += ".*" + re.escape(hint)
        with pytest.raises(TypeError, match=match):
            check_inputs(_frame([value, 1.0], object), owner="Est", outcome="y")

    @pytest.mark.parametrize(
        "values, count, marker",
        [
            ([None, 2.0, None], 2, None),
            ([pd.NA, 2.0], 1, pd.NA),
            ([pd.NaT, np.nan, 2.0], 2, pd.NaT),
            ([1.5, np.nan, np.float32("nan")], 2, np.nan),
            ([None, None], 2, None),
        ],
    )
    def test_missing_markers_in_object_columns_are_refused(self, values, count, marker):
        # Every missing marker (None, pd.NA, pd.NaT, float NaN) is refused in an
        # object column (IC-01). Only a native float64 column passes NaN on,
        # and IC-03 governs that.
        with pytest.raises(ValueError, match=_missing_error(count, marker)):
            check_inputs(_frame(values, object), owner="Est", outcome="y")

    @pytest.mark.parametrize("values", [[2**53 + 1, "bad"], ["bad", 2**53 + 1]])
    def test_non_numeric_wins_over_inexact_in_either_order(self, values):
        with pytest.raises(TypeError, match="outcome column 'y' has dtype object"):
            check_inputs(_frame(values, object), owner="Est", outcome="y")

    def test_sparse_missing_fill_is_refused(self):
        arr = pd.arrays.SparseArray([1.0, pd.NA, pd.NA], dtype=pd.SparseDtype("float64", pd.NA))
        with pytest.raises(ValueError, match=_missing_error(2, pd.NA)):
            check_inputs(pd.DataFrame({"y": arr}), owner="Est", outcome="y")

    @pytest.mark.parametrize(
        "arr, count",
        [
            (pd.arrays.SparseArray([1.0, np.nan, 2.0]), 1),  # NaN as the fill
            (pd.arrays.SparseArray([1.0, np.nan, 0.0], fill_value=0.0), 1),  # stored NaN
        ],
        ids=["fill", "stored"],
    )
    def test_sparse_nan_is_refused(self, arr, count):
        with pytest.raises(ValueError, match=_missing_error(count, np.nan)):
            check_inputs(pd.DataFrame({"y": arr}), owner="Est", outcome="y")

    @pytest.mark.parametrize(
        "values, dtype, count, marker",
        [
            ([1, np.inf, -np.inf], object, 2, np.inf),
            ([1.0, -np.inf, 2.0], "float32", 1, -np.inf),
            ([1.0, np.inf, None], "Float64", 2, np.inf),
            ([1.0, None, np.inf], object, 2, None),
        ],
    )
    def test_infinite_values_in_a_converted_column_are_refused(self, values, dtype, count, marker):
        with pytest.raises(ValueError, match=_missing_error(count, marker)):
            check_inputs(_frame(values, dtype), owner="Est", outcome="y")

    def test_sparse_object_infinity_is_refused(self):
        arr = pd.arrays.SparseArray([1, np.inf, 0], dtype=pd.SparseDtype(object, 0))
        with pytest.raises(ValueError, match=_missing_error(1, np.inf)):
            check_inputs(pd.DataFrame({"y": arr}), owner="Est", outcome="y")

    @pytest.mark.parametrize("dtype", ["float32", "float16"])
    def test_nan_in_a_converted_float_column_is_refused(self, dtype):
        with pytest.raises(ValueError, match=_missing_error(1, np.nan)):
            check_inputs(_frame([1.0, np.nan, 2.0], dtype), owner="Est", outcome="y")

    @pytest.mark.parametrize("marker", [np.nan, np.inf, -np.inf])
    def test_float64_column_with_nan_or_inf_is_refused(self, marker):
        # IC-03: a native float64 column is checked too.
        df = _frame([1.0, marker, 2.0], "float64")
        with pytest.raises(ValueError, match=_missing_error(1, marker)):
            check_inputs(df, owner="Est", outcome="y")

    @pytest.mark.parametrize("name", ["CallawaySantAnna", "ImputationDiD", "LPDiD", "TROP"])
    @pytest.mark.parametrize(
        "form",
        ["Int64", "object", "sparse", "object-nan", "sparse-nan", "object-inf", "Float64-inf"],
    )
    def test_missing_markers_through_public_fit(self, name, form):
        label, ctor, data, kw = RECIPES[name][0]
        col = _outcome_column(kw)
        y = data[col].astype(int)
        if form == "Int64":
            bad = y.astype("Int64")
            bad.iloc[:3] = pd.NA
        elif form == "object":
            bad = y.astype(object)
            bad.iloc[:3] = None
        elif form == "object-inf":
            bad = y.astype(object)
            bad.iloc[:3] = np.inf
        elif form == "Float64-inf":
            bad = y.astype("Float64")
            bad.iloc[:3] = -np.inf
        elif form == "object-nan":
            bad = y.astype(object)
            bad.iloc[:3] = np.nan
        elif form == "sparse-nan":
            dense = y.astype(float)
            dense.iloc[:3] = np.nan
            bad = pd.arrays.SparseArray(dense.to_numpy(), fill_value=0.0)
        else:
            dense = y.astype(object)
            dense.iloc[:3] = pd.NA
            bad = pd.arrays.SparseArray(dense.to_numpy(), dtype=pd.SparseDtype("float64", pd.NA))
        if name in EXEMPT and "inf" not in form:
            # IC-03 exemption: the missing values reach the fit as NaN, so it equals
            # the fit on a float64 column with NaN in the same rows.
            ref = y.astype(float)
            ref.iloc[:3] = np.nan
            got = _extract(_fit(name, ctor, data.assign(**{col: bad}), kw))
            want = _extract(_fit(name, ctor, data.assign(**{col: ref}), kw))
            assert got.keys() == want.keys()
            for key in want:
                np.testing.assert_allclose(got[key], want[key], rtol=1e-14, equal_nan=True)
            return
        with pytest.raises(ValueError, match=re.escape(f"{name}: outcome column '{col}' has")):
            _fit(name, ctor, data.assign(**{col: bad}), kw)

    @pytest.mark.skipif(
        np.finfo(np.longdouble).nmant <= 52,
        reason="np.longdouble has no extra mantissa bits on this platform",
    )
    @pytest.mark.parametrize("wrap", ["object", "sparse"])
    def test_longdouble_in_object_or_sparse_must_be_exact(self, wrap):
        big = np.longdouble(2**53) + 1
        ok = np.array([np.longdouble(2**53), 1.5], dtype=np.longdouble)
        bad = np.array([big, 1.5], dtype=np.longdouble)

        def make(arr):
            if wrap == "object":
                return pd.DataFrame({"y": pd.Series(list(arr), dtype=object)})
            frame = pd.DataFrame({"y": pd.arrays.SparseArray(arr)})
            if frame["y"].dtype.subtype.itemsize <= 8:
                pytest.skip("pandas narrowed the Sparse subtype before the boundary")
            return frame

        out = check_inputs(make(ok), owner="Est", outcome="y")
        np.testing.assert_array_equal(out["y"].to_numpy(), [2.0**53, 1.5])
        with pytest.raises(ValueError, match="which float64 cannot represent exactly"):
            check_inputs(make(bad), owner="Est", outcome="y")


class TestArrowDtypes:
    """Run where pyarrow is installed; the nullable dtypes cover the same path in CI."""

    @pytest.fixture(autouse=True)
    def _pyarrow(self):
        return pytest.importorskip("pyarrow")

    def test_arrow_double_nan_is_refused(self, _pyarrow):
        arr = _pyarrow.array([1.0, float("nan"), 2.0], from_pandas=False)
        df = pd.DataFrame({"y": pd.Series(pd.arrays.ArrowExtensionArray(arr))})
        with pytest.raises(ValueError, match=_missing_error(1, np.nan)):
            check_inputs(df, owner="Est", outcome="y")

    def test_arrow_nulls_and_nans_are_counted_together(self, _pyarrow):
        arr = _pyarrow.array(
            [1.0, None, float("nan"), float("nan"), float("inf")], from_pandas=False
        )
        df = pd.DataFrame({"y": pd.Series(pd.arrays.ArrowExtensionArray(arr))})
        with pytest.raises(ValueError, match=_missing_error(4, pd.NA)):
            check_inputs(df, owner="Est", outcome="y")

    def test_arrow_bool_converts(self):
        out = check_inputs(_frame([True, False, True], "bool[pyarrow]"), owner="Est", outcome="y")
        np.testing.assert_array_equal(out["y"].to_numpy(), [1.0, 0.0, 1.0])

    def test_arrow_decimal_refused(self, _pyarrow):
        dtype = pd.ArrowDtype(_pyarrow.decimal128(5, 2))
        hint = "Convert it to float first, accepting the rounding: data['y'].astype(float)."
        with pytest.raises(TypeError, match=_dtype_error(dtype, hint)):
            check_inputs(_frame([Decimal("1.5"), Decimal("2")], dtype), owner="Est", outcome="y")

    @pytest.mark.parametrize("dtype", ["timestamp[ns][pyarrow]", "duration[ns][pyarrow]"])
    def test_arrow_temporal_refused(self, dtype):
        series = pd.Series(pd.to_datetime(["2020-01-01"]))
        if dtype.startswith("duration"):
            series = pd.Series(pd.to_timedelta([1], unit="s"))
        df = pd.DataFrame({"y": series.astype(dtype)})
        with pytest.raises(TypeError, match=_dtype_error(dtype, ENCODE)):
            check_inputs(df, owner="Est", outcome="y")

    @pytest.mark.parametrize("name", ["DurationDiD", "DifferenceInDifferences"])
    def test_arrow_bool_binary_outcome_matches_float64(self, name):
        label, ctor, data, kw = RECIPES[name][0]
        col = _outcome_column(kw)
        if name == "DurationDiD":
            binary = data.assign(**{col: data[col].astype(bool)})
        else:
            binary = data.assign(**{col: (data[col] > data[col].median())})
        assert binary[col].nunique() == 2  # both values reach the comparison
        expected = _extract(_fit(name, ctor, binary.assign(**{col: binary[col].astype(float)}), kw))
        got = _extract(
            _fit(name, ctor, binary.assign(**{col: binary[col].astype("bool[pyarrow]")}), kw)
        )
        assert got.keys() == expected.keys()
        for key in expected:
            np.testing.assert_allclose(
                got[key], expected[key], rtol=1e-14, equal_nan=True, err_msg=key
            )


class TestSparseFillValues:
    """A Sparse fill value is checked in its own type (local review, round 2)."""

    def test_integer_fill_not_exact_in_float64_is_refused(self):
        fill = 2**53 + 1
        arr = pd.arrays.SparseArray([1.0, fill, fill], dtype=pd.SparseDtype("float64", fill))
        with pytest.raises(ValueError, match=_exact_error(repr(fill))):
            check_inputs(pd.DataFrame({"y": arr}), owner="Est", outcome="y")

    def test_exact_fill_is_accepted(self):
        arr = pd.arrays.SparseArray([1.5, 0, 0], dtype=pd.SparseDtype("float64", 0))
        out = check_inputs(pd.DataFrame({"y": arr}), owner="Est", outcome="y")
        np.testing.assert_array_equal(out["y"].to_numpy(), [1.5, 0.0, 0.0])

    def test_sparse_object_of_real_numbers_converts(self):
        arr = pd.arrays.SparseArray([1, 2, 0], dtype=pd.SparseDtype(object, 0))
        out = check_inputs(pd.DataFrame({"y": arr}), owner="Est", outcome="y")
        assert out["y"].dtype == np.float64
        np.testing.assert_array_equal(out["y"].to_numpy(), [1.0, 2.0, 0.0])

    def test_sparse_object_holding_a_string_is_refused(self):
        arr = pd.arrays.SparseArray([1, "a", 0], dtype=pd.SparseDtype(object, 0))
        with pytest.raises(TypeError, match=re.escape("Sparse[object, 0] (holding str values)")):
            check_inputs(pd.DataFrame({"y": arr}), owner="Est", outcome="y")

    def test_callaway_santanna_sparse_object_outcome_matches_float64(self):
        panel = _staggered_panel()
        kw = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
        expected = _fit("CallawaySantAnna", {}, panel, kw)
        ints = panel["outcome"].astype(int).astype(object)
        sparse = pd.arrays.SparseArray(ints.to_numpy(), dtype=pd.SparseDtype(object, 0))
        got = _fit("CallawaySantAnna", {}, panel.assign(outcome=sparse), kw)
        assert got.att == expected.att
        assert got.se == expected.se


def test_refusal_without_arrow_dtype(monkeypatch):
    # pandas < 1.5 has no pd.ArrowDtype; the refusal must still be the named TypeError.
    monkeypatch.delattr(pd, "ArrowDtype", raising=False)
    dtype = pd.StringDtype(storage="python")
    with pytest.raises(TypeError, match=_dtype_error(dtype, TO_NUMERIC)):
        check_inputs(_frame(["1", "2"], dtype), owner="Est", outcome="y")


class TestEncodedArrowAndByteOrder:
    """Local review, post-#934 rounds: encoded Arrow, byte order, huge fractions."""

    @staticmethod
    def _encoded(values, how):
        pa = pytest.importorskip("pyarrow")
        import pyarrow.compute as pc

        if "ree" in how and not hasattr(pc, "run_end_encode"):
            pytest.skip("pyarrow < 12 has no run-end encoding")
        arr = pa.array(values)
        if how == "ree":
            enc = pc.run_end_encode(arr)
        elif how == "dictionary":
            enc = arr.dictionary_encode()
        elif how == "ree-of-dictionary":
            enc = pa.RunEndEncodedArray.from_arrays(
                pa.array(np.arange(1, len(values) + 1), pa.int32()), arr.dictionary_encode()
            )
        else:  # dictionary-of-ree
            enc = pa.DictionaryArray.from_arrays(
                pa.array(np.arange(len(values)), pa.int32()), pc.run_end_encode(arr)
            )
        return pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array([enc])))

    HOWS = ["ree", "dictionary"]
    NESTED = ["ree-of-dictionary", "dictionary-of-ree"]
    DECODE_FIRST = (
        "Nested Arrow encodings and Arrow extension types are not supported; convert "
        "it to a plain numeric or boolean column first, using the extension's own "
        "definition of its values (a generic cast can change them; for example "
        "arrow.bool8 stores true as any nonzero byte)."
    )

    @pytest.mark.parametrize("how", NESTED)
    def test_nested_encoding_is_refused_with_a_decode_hint(self, how):
        series = self._encoded([1.0, 1.0, 2.5], how)
        with pytest.raises(TypeError, match=_dtype_error(series.dtype, self.DECODE_FIRST)):
            check_inputs(pd.DataFrame({"y": series}), owner="Est", outcome="y")

    def test_extension_value_type_is_refused_with_a_decode_hint(self):
        pa = pytest.importorskip("pyarrow")
        if not hasattr(pa, "bool8"):
            pytest.skip("pyarrow has no bool8 extension type")
        values = pa.ExtensionArray.from_storage(pa.bool8(), pa.array([0, 2], pa.int8()))
        arr = pa.DictionaryArray.from_arrays(pa.array([0, 1, 0], pa.int32()), values)
        series = pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array([arr])))
        with pytest.raises(TypeError, match=_dtype_error(series.dtype, self.DECODE_FIRST)):
            check_inputs(pd.DataFrame({"y": series}), owner="Est", outcome="y")

    @pytest.mark.parametrize("how", HOWS)
    def test_encoded_arrow_numeric_converts(self, how):
        out = check_inputs(
            pd.DataFrame({"y": self._encoded([1.0, 1.0, 2.5], how)}), owner="Est", outcome="y"
        )
        np.testing.assert_array_equal(out["y"].to_numpy(), [1.0, 1.0, 2.5])

    @pytest.mark.parametrize("how", HOWS)
    def test_encoded_arrow_integer_exactness_still_checked(self, how):
        df = pd.DataFrame({"y": self._encoded([2**53 + 1, 0], how)})
        with pytest.raises(ValueError, match=_exact_error(repr(2**53 + 1))):
            check_inputs(df, owner="Est", outcome="y")

    @pytest.mark.parametrize("how", HOWS)
    def test_encoded_arrow_outcome_matches_float64_in_public_fit(self, how):
        label, ctor, data, kw = RECIPES["DifferenceInDifferences"][0]
        expected = _fit("DifferenceInDifferences", ctor, data, kw)
        encoded = self._encoded(data["outcome"].astype(float).tolist(), how)
        encoded.index = data.index
        got = _fit("DifferenceInDifferences", ctor, data.assign(outcome=encoded), kw)
        assert got.att == expected.att
        assert got.se == expected.se

    @pytest.mark.parametrize("how", ["ree", "dictionary"])
    def test_encoded_non_numeric_arrow_keeps_the_dtype_refusal(self, how):
        pa = pytest.importorskip("pyarrow")
        import pyarrow.compute as pc

        if how == "ree" and not hasattr(pc, "run_end_encode"):
            pytest.skip("pyarrow < 12 has no run-end encoding")
        cases = [
            (pa.array([None, None], pa.string()), TO_NUMERIC),
            (pa.array([2147483647], pa.date32()), "Encode it as a number first."),
        ]
        for arr, hint in cases:
            enc = pc.run_end_encode(arr) if how == "ree" else arr.dictionary_encode()
            series = pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array([enc])))
            with pytest.raises(TypeError, match=_dtype_error(series.dtype, hint)):
                check_inputs(pd.DataFrame({"y": series}), owner="Est", outcome="y")

    def test_plain_arrow_extension_type_is_refused(self):
        pa = pytest.importorskip("pyarrow")
        if not hasattr(pa, "bool8"):
            pytest.skip("pyarrow has no bool8 extension type")
        arr = pa.ExtensionArray.from_storage(pa.bool8(), pa.array([0, 2, 1], pa.int8()))
        series = pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array([arr])))
        with pytest.raises(TypeError, match=_dtype_error(series.dtype, self.DECODE_FIRST)):
            check_inputs(pd.DataFrame({"y": series}), owner="Est", outcome="y")

    @pytest.mark.parametrize("dtype", [_swapped("i8"), _swapped("u8"), "i8", "u8"])
    def test_non_native_64bit_integers_keep_the_exactness_check(self, dtype):
        df = pd.DataFrame({"y": np.array([0, 2**53], dtype=dtype)})
        out = check_inputs(df, owner="Est", outcome="y")
        np.testing.assert_array_equal(out["y"].to_numpy(), [0.0, 2.0**53])
        bad = pd.DataFrame({"y": np.array([0, 2**53 + 1], dtype=dtype)})
        with pytest.raises(ValueError, match=_exact_error(repr(2**53 + 1))):
            check_inputs(bad, owner="Est", outcome="y")

    @pytest.mark.parametrize("dtype", [_swapped("i8"), _swapped("u8"), "i8", "u8"])
    def test_non_native_sparse_integers_keep_the_exactness_check(self, dtype):
        ok = pd.arrays.SparseArray(np.array([0, 1, 2**53], dtype=dtype), fill_value=0)
        out = check_inputs(pd.DataFrame({"y": ok}), owner="Est", outcome="y")
        np.testing.assert_array_equal(out["y"].to_numpy(), [0.0, 1.0, 2.0**53])
        bad = pd.arrays.SparseArray(np.array([0, 1, 2**53 + 1], dtype=dtype), fill_value=0)
        with pytest.raises(ValueError, match=_exact_error(repr(2**53 + 1))):
            check_inputs(pd.DataFrame({"y": bad}), owner="Est", outcome="y")

    @pytest.mark.parametrize("dtype", [_swapped(d) for d in ("i2", "u4", "f4", "f2")])
    def test_non_native_narrow_dtypes_convert(self, dtype):
        df = pd.DataFrame({"y": np.array([0, 3], dtype=dtype)}, index=[5, 7])
        out = check_inputs(df, owner="Est", outcome="y")
        assert out["y"].dtype == np.float64
        assert list(out.index) == [5, 7]
        np.testing.assert_array_equal(out["y"].to_numpy(), [0.0, 3.0])

    def test_non_native_float32_nan_is_refused_like_native(self):
        df = pd.DataFrame({"y": np.array([1.0, np.nan], dtype=_swapped("f4"))})
        with pytest.raises(ValueError, match=_missing_error(1, float("nan"))):
            check_inputs(df, owner="Est", outcome="y")

    @pytest.mark.parametrize("order", ["=", "S"])
    def test_longdouble_becomes_canonical_float64(self, order):
        # On Apple silicon longdouble is 8 bytes and compares equal to float64,
        # but numpy.linalg refuses its scalar type.
        dtype = np.dtype(np.longdouble).newbyteorder(order)
        out = check_inputs(
            pd.DataFrame({"y": np.array([1.0, 2.5], dtype=dtype)}), owner="Est", outcome="y"
        )
        assert out["y"].to_numpy().dtype.type is np.float64
        np.testing.assert_array_equal(out["y"].to_numpy(), [1.0, 2.5])

    @pytest.mark.parametrize("order", ["=", "S"])
    @pytest.mark.parametrize("name", ["TwoStageDiD", "TROP"])
    def test_longdouble_outcome_matches_float64_in_public_fit(self, name, order):
        label, ctor, data, kw = RECIPES[name][0]
        col = _outcome_column(kw)
        expected = _extract(_fit(name, ctor, data.assign(**{col: data[col].astype(float)}), kw))
        dtype = np.dtype(np.longdouble).newbyteorder(order)
        got = _extract(
            _fit(name, ctor, data.assign(**{col: data[col].to_numpy().astype(dtype)}), kw)
        )
        assert got.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(got[key], expected[key], err_msg=key)

    def test_big_endian_float64_is_made_native(self):
        df = pd.DataFrame({"y": np.array([1.0, 2.0], dtype=_swapped("f8"))})
        out = check_inputs(df, owner="Est", outcome="y")
        assert out["y"].to_numpy().dtype.type is np.float64
        assert out["y"].dtype.isnative
        np.testing.assert_array_equal(out["y"].to_numpy(), [1.0, 2.0])
        assert df["y"].dtype == _swapped("f8")  # caller untouched

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("order", ["S", "S-longdouble", "=-longdouble"])
    def test_non_native_64bit_float_refuses_non_finite(self, order, bad):
        # A 64-bit float that needs converting is refused like a native one (IC-03).
        if order == "S":
            dtype = _swapped("f8")
        else:
            dtype = np.dtype(np.longdouble).newbyteorder(order.split("-")[0])
        df = pd.DataFrame({"y": np.array([1.0, bad], dtype=dtype)})
        with pytest.raises(ValueError, match=_missing_error(1, np.float64(bad).item())):
            check_inputs(df, owner="Est", outcome="y")

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_imputation_big_endian_non_finite_outcome_is_refused(self, bad):
        # CI review on #934: a big-endian NaN used to reach ImputationDiD, which
        # silently dropped the cell (ATT 2.0 instead of 4.0).
        rows = []
        effects = {(0, 3): 10, (0, 4): 1, (1, 3): 2, (1, 4): 3}
        for u in range(6):
            for t in range(1, 5):
                y = float(u + t + effects.get((u, t), 0))
                rows.append({"unit": u, "time": t, "first_treat": 3 if u < 2 else 0, "y": y})
        df = pd.DataFrame(rows)
        kw = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")
        swapped = df.assign(y=df["y"].to_numpy().astype(_swapped("f8")))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = diff_diff.ImputationDiD().fit(swapped, **kw).att
        np.testing.assert_allclose(full, 4.0, rtol=1e-9)
        y = df["y"].to_numpy().copy()
        y[(df["unit"] == 0).to_numpy() & (df["time"] == 3).to_numpy()] = bad
        match = _missing_error(1, np.float64(bad).item(), owner="ImputationDiD")
        with pytest.raises(ValueError, match=match):
            diff_diff.ImputationDiD().fit(df.assign(y=y.astype(_swapped("f8"))), **kw)

    @pytest.mark.parametrize("name", ["ImputationDiD", "SunAbraham", "TwoWayFixedEffects"])
    def test_big_endian_outcome_matches_native_in_public_fit(self, name):
        label, ctor, data, kw = RECIPES[name][0]
        col = _outcome_column(kw)
        expected = _extract(_fit(name, ctor, data.assign(**{col: data[col].astype(float)}), kw))
        swapped = data.assign(**{col: data[col].to_numpy().astype(_swapped("f8"))})
        got = _extract(_fit(name, ctor, swapped, kw))
        assert got.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(got[key], expected[key], err_msg=key)

    def test_rd_nan_dropped_alike_for_native_and_non_native(self):
        # RD is IC-03-exempt: a missing outcome is dropped with a warning whatever
        # the byte order of the column.
        label, ctor, data, kw = RECIPES["RegressionDiscontinuity"][0]
        native = data.assign(y=data["y"].astype(float))
        native.loc[native.index[0], "y"] = np.nan
        swapped = native.assign(y=native["y"].to_numpy().astype(_swapped("f8")))
        fits = []
        for frame in (native, swapped):
            with pytest.warns(UserWarning, match="Dropping 1 row"):
                fits.append(_extract(diff_diff.RegressionDiscontinuity(**ctor).fit(frame, **kw)))
        assert fits[0].keys() == fits[1].keys()
        for key in fits[0]:
            np.testing.assert_array_equal(fits[1][key], fits[0][key], err_msg=key)

    def test_huge_fraction_is_named_without_repr(self):
        value = Fraction(10**5000, 3)
        shown = f"a fraction with a {(10**5000).bit_length()}-bit term"
        with pytest.raises(ValueError, match=_exact_error(shown)):
            check_inputs(_frame([value, 1], object), owner="Est", outcome="y")


# --------------------------------------------------------------------------- #
# missing_outcome="unobserved": missing values pass as NaN, infinities do not
# --------------------------------------------------------------------------- #


class TestMissingOutcomeUnobserved:
    @pytest.mark.parametrize("dtype", ["Float64", "Int64"])
    def test_default_refuses_nullable_missing(self, dtype):
        with pytest.raises(ValueError, match="missing or non-finite"):
            check_inputs(_frame([1, None, 3], dtype), owner="Est", outcome="y")

    @pytest.mark.parametrize("dtype", ["Float64", "Int64", object])
    def test_unobserved_passes_missing_as_nan(self, dtype):
        values = [1, None, 3] if isinstance(dtype, str) else [1, None, pd.NA]
        out = check_inputs(
            _frame(values, dtype), owner="Est", outcome="y", missing_outcome="unobserved"
        )
        assert out["y"].dtype == np.float64
        assert out["y"].isna().tolist() == [v is None or v is pd.NA for v in values]
        assert out["y"].iloc[0] == 1.0

    @pytest.mark.parametrize("bad", [np.inf, -np.inf])
    @pytest.mark.parametrize("dtype", ["Float64", object])
    def test_unobserved_still_refuses_converted_infinity(self, bad, dtype):
        with pytest.raises(ValueError, match="refuses infinite ones"):
            check_inputs(
                _frame([1.0, bad, None], dtype),
                owner="Est",
                outcome="y",
                missing_outcome="unobserved",
            )

    def test_native_float64_with_nan_passes_unchanged(self):
        df = _frame([1.0, np.nan, 3.0], "float64")
        assert check_inputs(df, owner="Est", outcome="y", missing_outcome="unobserved") is df

    @pytest.mark.parametrize("mode", ["refuse", "unobserved"])
    def test_native_float64_infinity_is_refused(self, mode):
        df = _frame([1.0, np.nan, np.inf], "float64")
        with pytest.raises(ValueError, match="'y' has"):
            check_inputs(df, owner="Est", outcome="y", missing_outcome=mode)

    def test_unknown_mode_is_refused(self):
        with pytest.raises(ValueError, match="missing_outcome"):
            check_inputs(_frame([1.0], "float64"), owner="Est", outcome="y", missing_outcome="x")


class TestDCDHZeroWeightRows:
    """dCDH's SurveyDesign.subpopulation() contract: a zero-weight row is out of
    sample, so a missing outcome there is not refused (an infinite one is)."""

    def _fit(self, value, weight):
        label, ctor, data, kw = RECIPES["ChaisemartinDHaultfoeuille"][0]
        df = data.assign(outcome=data["outcome"].astype(float), pw=1.0)
        extra = df.iloc[[0]].assign(outcome=value, pw=weight)
        df = pd.concat([df, extra], ignore_index=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return diff_diff.ChaisemartinDHaultfoeuille(**ctor).fit(
                df, survey_design=diff_diff.SurveyDesign(weights="pw"), **kw
            )

    def test_missing_outcome_on_a_zero_weight_row_is_accepted(self):
        assert np.isfinite(self._fit(np.nan, 0.0).att)

    def test_missing_outcome_on_a_positive_weight_row_is_refused(self):
        msg = "ChaisemartinDHaultfoeuille: outcome column 'outcome' has 1 missing"
        with pytest.raises(ValueError, match=re.escape(msg)):
            self._fit(np.nan, 1.0)

    @pytest.mark.parametrize("value", [np.inf, -np.inf])
    def test_infinite_outcome_on_a_zero_weight_row_is_refused(self, value):
        msg = "ChaisemartinDHaultfoeuille: outcome column 'outcome' has 1 missing or non-finite"
        with pytest.raises(ValueError, match=re.escape(msg)):
            self._fit(value, 0.0)


def _trop_panel(missing_controls_at_last=None):
    """3 treated units (treated from period 3) and 5 controls over 5 periods."""
    rng = np.random.default_rng(0)
    rows = []
    for u in range(8):
        for t in range(5):
            d = int(u < 3 and t >= 3)
            rows.append(dict(unit=u, time=t, treated=d, outcome=u + t + rng.normal() + 4 * d))
    df = pd.DataFrame(rows)
    if missing_controls_at_last is not None:
        rows_out = (df["unit"].isin(missing_controls_at_last)) & (df["time"] == 4)
        df.loc[rows_out, "outcome"] = np.nan
    return df


TROP_UNIFORM = dict(
    lambda_time_grid=[0.0], lambda_unit_grid=[0.0], lambda_nn_grid=[0.0], n_bootstrap=20, seed=0
)
TROP_KW = dict(outcome="outcome", treatment="treated", unit="unit", time="time")


@pytest.mark.parametrize("method", ["local", "global"])
def test_trop_missing_treatment_is_refused_before_the_ic03_count(method):
    # A missing outcome on a row whose nullable treatment is also missing: the fit
    # reports the missing treatment, not a TypeError from the IC-03 warning's count.
    label, ctor, data, kw = RECIPES["TROP"][0]
    bad = data.copy()
    bad[kw["outcome"]] = bad[kw["outcome"]].astype("float64")
    bad[kw["treatment"]] = bad[kw["treatment"]].astype("Int64")
    row = bad.index[0]
    bad.loc[row, kw["outcome"]] = np.nan
    bad.loc[row, kw["treatment"]] = pd.NA
    with pytest.raises(ValueError, match="have missing treatment values"):
        _fit("TROP", {**ctor, "method": method}, bad, kw)


class TestTROPMissingControlSupport:
    """IC-03: a period with no observed control outcome identifies no effect."""

    @pytest.mark.parametrize("method", ["local", "global"])
    def test_period_without_observed_controls_gets_no_effect(self, method):
        df = _trop_panel(missing_controls_at_last=[3, 4, 5, 6, 7])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = diff_diff.TROP(method=method, **TROP_UNIFORM).fit(df, **TROP_KW)
        last = [v for (u, t), v in res.treatment_effects.items() if t == 4]
        rest = [v for (u, t), v in res.treatment_effects.items() if t == 3]
        assert len(last) == 3 and all(np.isnan(v) for v in last)
        assert len(rest) == 3 and all(np.isfinite(v) for v in rest)
        assert np.isclose(res.att, np.mean(rest))
        texts = [str(w.message) for w in caught]
        assert any("Only 3 of 6 treated" in t for t in texts), texts

    @pytest.mark.parametrize("backend", ["rust", "python"])
    @pytest.mark.parametrize("case", ["missing-outcome", "zero-kernel-weight"])
    @pytest.mark.parametrize("method", ["local", "global"])
    def test_draws_that_lose_support_are_guarded(self, method, case, backend, monkeypatch):
        import diff_diff.trop_global as trop_global
        import diff_diff.trop_local as trop_local

        module = trop_local if method == "local" else trop_global
        if backend == "rust" and not module.HAS_RUST_BACKEND:
            pytest.skip("Rust backend not built")
        monkeypatch.setattr(module, "HAS_RUST_BACKEND", backend == "rust")
        if case == "missing-outcome":
            # Only control 3 is observed at period 4: a resample without it keeps
            # the period-3 effects and drops the period-4 ones.
            df = _trop_panel(missing_controls_at_last=[4, 5, 6, 7])
            ctor = {**TROP_UNIFORM, "lambda_nn_grid": [np.inf]}
        else:
            # Fully observed, but four controls sit so far from the treated units
            # that their kernel weight underflows to 0: a resample that drops the
            # fifth control leaves the treated cells with no weighted support.
            df = _trop_panel()
            df.loc[df["unit"].isin([4, 5, 6, 7]), "outcome"] += 160
            ctor = {**TROP_UNIFORM, "lambda_unit_grid": [5.0], "lambda_nn_grid": [np.inf]}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = diff_diff.TROP(method=method, **ctor).fit(df, **TROP_KW)
        texts = [str(w.message) for w in caught]
        if case == "missing-outcome":
            # Uniform weights: each draw is a two-way fixed-effects fit by hand.
            from diff_diff.bootstrap_utils import stratified_bootstrap_indices

            Y = df.pivot(index="time", columns="unit", values="outcome").to_numpy()
            control, treated = stratified_bootstrap_indices(np.random.default_rng(0), 5, 3, 20)
            expected = []
            for c, tr in zip(control + 3, treated):
                units = np.r_[c, tr]
                last = 5 if 3 in c else 4  # without control 3, period 4 has no support
                X, y = [], []
                for j, u in enumerate(units):
                    for t in range(last if j < 5 else 3):
                        if np.isfinite(Y[t, u]):
                            X.append(np.r_[np.arange(8) == j, np.arange(last) == t].astype(float))
                            y.append(Y[t, u])
                fit = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
                unit_fe, time_fe = fit[5:8], fit[8:]
                effects = Y[3:last, tr] - unit_fe - time_fe[3:, np.newaxis]
                expected.append(effects.mean())
            assert any(3 not in c for c in control + 3)
            np.testing.assert_allclose(
                np.sort(res.bootstrap_distribution), np.sort(expected), atol=1e-4
            )
        else:
            # 9 of the 20 draws drop the only positively-weighted control.
            assert any("Only 11/20 bootstrap iterations succeeded" in m for m in texts), texts
            np.testing.assert_allclose(res.se, 0.545 * np.sqrt(10 / 11), atol=5e-4)

    @pytest.mark.parametrize("method", ["local", "global"])
    @pytest.mark.parametrize("panel", ["missing-pre-periods", "complete"])
    def test_zero_weight_on_every_estimable_cell_gives_nan_att(self, method, panel):
        # missing-pre-periods: two treated units have no observed pre-period
        # outcome, so only unit 2's cells are estimable, and unit 2 has zero weight.
        # complete: every treated cell is estimable, and every treated unit has
        # zero weight. Either way no survey mass is left for the ATT.
        df = _trop_panel()
        if panel == "missing-pre-periods":
            df.loc[df["unit"].isin([0, 1]) & (df["time"] < 3), "outcome"] = np.nan
            df["w"] = np.where(df["unit"] == 2, 0.0, 1.0)
        else:
            df["w"] = np.where(df["unit"].isin([0, 1, 2]), 0.0, 1.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = diff_diff.TROP(method=method, **{**TROP_UNIFORM, "n_bootstrap": 5}).fit(
                df, survey_design=diff_diff.SurveyDesign(weights="w"), **TROP_KW
            )
        texts = [str(w.message) for w in caught]
        assert any("have zero total survey weight" in t for t in texts), texts
        assert np.isnan(res.att)
        assert_nan_inference(
            {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
        )


def test_trop_global_zero_mass_withholds_inference_even_if_draws_recover():
    # Full sample: the only estimable treated cells carry zero survey weight, so
    # there is no ATT. Resamples can restore weighted support, but an SE for an
    # undefined ATT would be meaningless: all inference must be NaN.
    rng = np.random.default_rng(0)
    offsets = [(0, 1), (0, 1), (250, 1), (0, 0), (83.333, 0), (166.667, 0), (250, 0), (84, 0)]
    rows = []
    for u, (off, tr) in enumerate(offsets):
        for t in range(5):
            d = int(tr and t >= 3)
            rows.append(
                dict(unit=u, time=t, treated=d, outcome=off + t + 4 * d + rng.normal(0, 0.25))
            )
    df = pd.DataFrame(rows)
    df["w"] = np.where(df["unit"] < 2, 0.0, 1.0)
    ctor = dict(
        method="global",
        lambda_time_grid=[0.0],
        lambda_unit_grid=[5.0],
        lambda_nn_grid=[np.inf],
        n_bootstrap=20,
        seed=0,
    )
    with pytest.warns(UserWarning, match="zero total survey weight"):
        res = diff_diff.TROP(**ctor).fit(
            df, survey_design=diff_diff.SurveyDesign(weights="w"), **TROP_KW
        )
    assert np.isnan(res.att)
    assert_nan_inference(
        {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
    )


@pytest.mark.parametrize("method", ["local", "global"])
def test_trop_rao_wu_draw_with_zero_estimable_mass_is_a_failed_draw(method):
    # Only unit 2's cells are estimable (units 0 and 1 have no observed
    # pre-period outcome); a Rao-Wu draw that gives unit 2's PSU zero weight
    # leaves no mass and must be counted as a failure, not crash or enter the SE.
    df = _trop_panel()
    df.loc[df["unit"].isin([0, 1]) & (df["time"] < 3), "outcome"] = np.nan
    df["w"] = 1.0
    df["psu"] = df["unit"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = diff_diff.TROP(method=method, **TROP_UNIFORM).fit(
            df, survey_design=diff_diff.SurveyDesign(weights="w", psu="psu"), **TROP_KW
        )
    # The successful draws all give unit 2's effect, so they carry no SE.
    assert np.isfinite(res.att) and np.isnan(res.se)
    np.testing.assert_allclose(res.bootstrap_distribution, res.att, rtol=1e-12)
    assert len(res.bootstrap_distribution) == 12
    texts = [str(w.message) for w in caught]
    assert any("Only 12/20 bootstrap iterations succeeded" in m for m in texts), texts


@pytest.mark.parametrize("method", ["local", "global"])
def test_trop_bootstrap_draw_keeps_the_full_calendar(monkeypatch, method):
    # Period 3 is observed only for treated unit T0 and control Cz. Both draws
    # leave them out, so a draw has no period-3 row. The refit must keep the full
    # calendar: rebuilt from the draw, global TROP counted period 2 as post and
    # dropped period 1 from the unit distances (draws 18.9994 and 19, SE 0.0004).
    rows = []

    def add(u, ys, treat_from):
        for t, y in enumerate(ys):
            if y is not None:
                d = int(treat_from is not None and t >= treat_from)
                rows.append(dict(unit=u, time=t, outcome=float(y), treated=d))

    add("T0", [0, 0, 14, 15], 2)
    add("T1", [0, 0, 14, None], 2)
    for k in range(2):
        add(f"Ca{k}", [0, 10, 0, None], None)
        add(f"Cb{k}", [10, 0, 20, None], None)
    add("Cz", [5, 5, 5, 5], None)
    df = pd.DataFrame(rows)
    # Controls sort as Ca0, Ca1, Cb0, Cb1, Cz; treated as T0, T1.
    draws = (np.array([[0, 1, 2, 3, 0], [0, 1, 0, 1, 0]]), np.array([[1, 1], [1, 1]]))
    module = diff_diff.trop_global if method == "global" else diff_diff.trop_local
    monkeypatch.setattr(module, "stratified_bootstrap_indices", lambda *a: draws)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = diff_diff.TROP(
            method=method,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[1.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=2,
            seed=0,
        ).fit(df, outcome="outcome", treatment="treated", unit="unit", time="time")
    np.testing.assert_allclose(np.sort(res.bootstrap_distribution), [11.0, 19.0], atol=1e-5)
    np.testing.assert_allclose(res.se, 8.0 / 2, atol=1e-5)


@pytest.mark.parametrize("lambda_nn", [np.inf, 0.1])
@pytest.mark.parametrize("method", ["local", "global"])
def test_trop_missing_treated_outcome_keeps_the_rust_bootstrap(monkeypatch, method, lambda_nn):
    # The Rust bootstrap runs on a panel with a missing outcome, and matches the
    # Python refits draw for draw.
    import diff_diff.trop_global as trop_global
    import diff_diff.trop_local as trop_local

    module = trop_local if method == "local" else trop_global
    if not module.HAS_RUST_BACKEND:
        pytest.skip("Rust backend not built")
    name = "_rust_bootstrap_trop_variance" + ("" if method == "local" else "_global")
    rust = getattr(module, name)
    rng = np.random.default_rng(0)
    rows = []
    for u in range(10):
        for t in range(6):
            d = int(u < 3 and t >= 4)
            y = u * 0.3 + t + 2 * d + rng.normal(0, 0.5)
            rows.append(dict(unit=u, time=t, outcome=y, treated=d))
    df = pd.DataFrame(rows)
    df.loc[(df["unit"] == 0) & (df["time"] == 5), "outcome"] = np.nan
    ctor = dict(
        method=method,
        n_bootstrap=40,
        seed=3,
        lambda_time_grid=[0.5],
        lambda_unit_grid=[0.5],
        lambda_nn_grid=[lambda_nn],
    )
    kw = dict(outcome="outcome", treatment="treated", unit="unit", time="time")

    def fit():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return diff_diff.TROP(**ctor).fit(df, **kw)

    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        return rust(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    via_rust = fit()
    assert calls == [1]
    monkeypatch.setattr(module, "HAS_RUST_BACKEND", False)
    via_python = fit()
    assert via_rust.att == via_python.att
    np.testing.assert_allclose(
        np.sort(via_rust.bootstrap_distribution),
        np.sort(via_python.bootstrap_distribution),
        rtol=1e-10,
    )
    np.testing.assert_allclose(via_rust.se, via_python.se, rtol=1e-10)


@pytest.mark.parametrize("method", ["local", "global"])
def test_trop_weighted_draw_with_no_observed_treated_mass_is_a_failed_draw(monkeypatch, method):
    # Treated effects 2, 3, 4, 8 with survey weights 0, 1.2, 1.2, 1.2, and unit 1's
    # post outcome missing. The draw [0, 0, 1, 1] observes only unit 0, which has
    # zero weight, so its ATT is undefined; it must fail, not enter the SE as NaN.
    effects = [2, 3, 4, 8]
    rows = []
    for u in range(8):
        treated = u < 4
        for t in range(4):
            d = int(treated and t == 3)
            w = (0.0 if u == 0 else 1.2) if treated else 1.0
            y = 0.5 * u + t + (effects[u] if d else 0)
            rows.append(dict(unit=u, time=t, outcome=y, treated=d, w=w))
    df = pd.DataFrame(rows).astype({"outcome": "Float64"})
    df.loc[(df["unit"] == 1) & (df["time"] == 3), "outcome"] = pd.NA
    draws = (np.tile(np.arange(4), (3, 1)), np.array([[0, 0, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]]))
    module = diff_diff.trop_global if method == "global" else diff_diff.trop_local
    monkeypatch.setattr(module, "stratified_bootstrap_indices", lambda *a: draws)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = diff_diff.TROP(
            method=method,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=3,
            seed=0,
        ).fit(
            df,
            outcome="outcome",
            treatment="treated",
            unit="unit",
            time="time",
            survey_design=diff_diff.SurveyDesign(weights="w"),
        )
    np.testing.assert_allclose(np.sort(res.bootstrap_distribution), [4.0, 8.0], atol=1e-5)
    np.testing.assert_allclose(res.se, 4.0 / 2, atol=1e-5)
    texts = [str(w.message) for w in caught]
    assert any("Only 2/3 bootstrap iterations succeeded" in t for t in texts), texts


@pytest.mark.parametrize("ids", [[0, 1, 2, 3], [0, 1, 2**63, 2**63 + 1]])
@pytest.mark.parametrize("method", ["local", "global"])
def test_trop_bootstrap_keeps_large_uint64_unit_ids_distinct(monkeypatch, method, ids):
    # Treated IDs 0 and 1 alone would infer int64, controls above 2**63 uint64; a
    # float64 cast of the pooled IDs would merge the two controls (IC-07).
    rows = []
    for k, u in enumerate(ids):
        for t in range(4):
            d = int(k < 2 and t >= 2)
            y = 1.5 * k + t + (2.0 if k == 0 else 6.0) * d
            rows.append(dict(unit=u, time=t, outcome=None if (k, t) == (0, 3) else y, treated=d))
    df = pd.DataFrame(rows).astype({"unit": "uint64", "outcome": "float64"})
    # Both draws keep both controls; one doubles treated unit 0 (effect 2), the
    # other treated unit 1 (effect 6).
    draws = (np.array([[0, 1], [0, 1]]), np.array([[0, 0], [1, 1]]))
    module = diff_diff.trop_global if method == "global" else diff_diff.trop_local
    monkeypatch.setattr(module, "stratified_bootstrap_indices", lambda *a: draws)
    # The pools are combined in the Python refits; Rust would bypass them.
    monkeypatch.setattr(module, "HAS_RUST_BACKEND", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = diff_diff.TROP(
            method=method,
            lambda_time_grid=[0.0],
            lambda_unit_grid=[0.0],
            lambda_nn_grid=[np.inf],
            n_bootstrap=2,
            seed=0,
        ).fit(df, outcome="outcome", treatment="treated", unit="unit", time="time")
    np.testing.assert_allclose(np.sort(res.bootstrap_distribution), [2.0, 6.0], atol=1e-5)
    np.testing.assert_allclose(res.se, 4.0 / 2, atol=1e-5)


@pytest.mark.parametrize("method", ["local", "global"])
def test_trop_no_observed_treated_pre_period_gives_nan_not_an_error(method):
    # Every treated pre-period outcome is missing: no unit has a distance to the
    # treated trajectory, so no control carries weight and no treated cell is
    # estimable. The fit returns NaN effects and inference with a warning.
    df = _trop_panel()
    df.loc[df["unit"].isin([0, 1]) & (df["time"] < 3), "outcome"] = np.nan
    df.loc[df["unit"] == 2, "treated"] = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = diff_diff.TROP(method=method, **TROP_UNIFORM).fit(df, **TROP_KW)
    texts = [str(w.message) for w in caught]
    assert any("estimable" in m for m in texts), texts
    assert np.isnan(res.att)
    assert all(np.isnan(v) for v in res.treatment_effects.values())
    assert_nan_inference(
        {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
    )


def test_trop_global_tiny_positive_weights_give_the_weighted_fit():
    # Complete panel whose control weights are all positive but near exp(-50): the
    # weighted fixed-effects fit identifies an ATT of 3 whatever their scale.
    rows = []
    for u, (offset, treated) in enumerate([(0, 1), (100, 1), (0, 0), (100, 0)]):
        for t in range(3):
            d = int(treated and t == 2)
            rows.append(dict(unit=u, time=t, outcome=float(offset + t + 3 * d), treated=d))
    est = diff_diff.TROP(
        method="global",
        lambda_time_grid=[0.0],
        lambda_unit_grid=[1.0],
        lambda_nn_grid=[np.inf],
        n_bootstrap=10,
        seed=0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = est.fit(pd.DataFrame(rows), **TROP_KW)
    assert not [w for w in caught if "LOOCV" in str(w.message) or "defaults" in str(w.message)]
    assert (res.lambda_time, res.lambda_unit) == (0.0, 1.0)
    np.testing.assert_allclose(res.att, 3.0, atol=1e-10)


def test_trop_global_support_check_matches_the_per_cell_rule():
    from diff_diff.trop_global import _estimable_treated_cells
    from diff_diff.trop_local import _treated_cell_is_estimable

    rng = np.random.default_rng(1)
    for _ in range(200):
        n_t, n_u = rng.integers(2, 7, size=2)
        Y = rng.normal(size=(n_t, n_u))
        Y[rng.random((n_t, n_u)) < 0.3] = np.nan
        D = (rng.random((n_t, n_u)) < 0.3).astype(float)
        W = (rng.random((n_t, n_u)) > 0.2).astype(float)
        cells = D == 1
        fast = _estimable_treated_cells(D == 0, Y, W, cells)
        slow = np.zeros_like(cells)
        for t, i in zip(*np.nonzero(cells)):
            slow[t, i] = _treated_cell_is_estimable(D == 0, Y, W, i, t)
        np.testing.assert_array_equal(fast, slow)


class TestCallawaySantAnnaMissingOutcomeRoutes:
    def _rcs(self):
        rng = np.random.default_rng(1)
        n = 600
        df = pd.DataFrame(
            dict(
                unit=np.arange(n),
                period=rng.integers(1, 6, n),
                first_treat=rng.choice([0, 3], n),
                x=rng.normal(size=n),
            )
        )
        effect = 2 * ((df.first_treat > 0) & (df.period >= df.first_treat))
        df["y"] = df.x + df.period + effect + rng.normal(size=n)
        victim = df.index[(df.first_treat == 3) & (df.period == 4)][0]
        df.loc[victim, "y"] = np.nan
        return df

    def _fit(self, df, method="dr", covariates=None, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return diff_diff.CallawaySantAnna(
                panel=False, estimation_method=method, n_bootstrap=0
            ).fit(
                df,
                outcome="y",
                unit="unit",
                time="period",
                first_treat="first_treat",
                covariates=covariates,
                **kw,
            )

    @pytest.mark.parametrize("method", ["dr", "reg", "ipw"])
    @pytest.mark.parametrize("covariates", [None, ["x"]])
    def test_panel_false_missing_outcome_row_leaves_the_sample(self, method, covariates):
        # IC-03 without a survey design: the row with a missing outcome leaves
        # the sample, so the fit equals the fit without that row.
        df = self._rcs()
        res = self._fit(df, method, covariates)
        ref = self._fit(df[df.y.notna()], method, covariates)
        assert not any(v["skip_reason"] for v in res.group_time_effects.values())
        assert res.group_time_effects.keys() == ref.group_time_effects.keys()
        for k, v in res.group_time_effects.items():
            np.testing.assert_allclose(
                [v["effect"], v["se"]],
                [ref.group_time_effects[k]["effect"], ref.group_time_effects[k]["se"]],
                rtol=1e-12,
            )
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-12)
        assert res.n_obs == ref.n_obs == len(df) - 1

    def test_survey_panel_false_missing_outcome_row_has_zero_weight(self):
        # With a survey design the row stays in the design with zero weight
        # (IC-03): every cell is estimated, ATT, SE and cells equal the fit without
        # that row, and the row still counts as its own PSU in the survey df.
        df = self._rcs()
        df["w"] = 1.0 + (df.index % 3)
        design = diff_diff.SurveyDesign(weights="w")

        def fit(data):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                res = diff_diff.CallawaySantAnna(panel=False, n_bootstrap=0).fit(
                    data,
                    outcome="y",
                    unit="unit",
                    time="period",
                    first_treat="first_treat",
                    survey_design=design,
                )
            return res, [str(w.message) for w in rec]

        res, texts = fit(df)
        ref, _ = fit(df[df.y.notna()])
        assert not any(v["skip_reason"] for v in res.group_time_effects.values())
        assert res.group_time_effects.keys() == ref.group_time_effects.keys()
        for k, v in res.group_time_effects.items():
            np.testing.assert_allclose(
                [v["effect"], v["se"]],
                [ref.group_time_effects[k]["effect"], ref.group_time_effects[k]["se"]],
                rtol=1e-10,
            )
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-10)
        assert res.survey_metadata.df_survey == ref.survey_metadata.df_survey + 1
        assert res.n_treated_units + res.n_control_units == len(df) - 1
        assert any("stay in the design with zero weight" in t for t in texts)
        assert not any("may be wrong" in t for t in texts)


class TestSyntheticControlUnselectedUnits:
    """IC-03 applies to the units the fit uses: the treated unit and the donors."""

    def _panel(self):
        rng = np.random.default_rng(0)
        rows = []
        for u in range(8):
            for t in range(10):
                d = int(u == 0 and t >= 7)
                rows.append(dict(unit=u, period=t, d=d, y=0.3 * u + t + rng.normal() + 3 * d))
        return pd.DataFrame(rows)

    def _att(self, df, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (
                diff_diff.SyntheticControl(seed=0, n_starts=1)
                .fit(df, outcome="y", treatment="d", unit="unit", time="period", **kw)
                .att
            )

    def test_missing_outcome_outside_the_donor_pool_is_ignored(self):
        df = self._panel()
        pool = [1, 2, 3, 4, 5, 6]
        bad = df.copy()
        bad.loc[(bad["unit"] == 7) & (bad["period"] == 2), "y"] = np.nan
        assert self._att(bad, donor_pool=pool) == self._att(df[df["unit"] != 7], donor_pool=pool)

    def test_one_shot_donor_iterator_fits_like_its_list(self):
        # The pool is read for the IC-03 mask and again for donor resolution.
        df = self._panel()
        pool = [1, 2, 3, 4, 5, 6]
        assert self._att(df, donor_pool=iter(pool)) == self._att(df, donor_pool=pool)

    @pytest.mark.parametrize("unit_with_nan", [0, 3])
    def test_missing_outcome_on_a_used_unit_is_refused(self, unit_with_nan):
        bad = self._panel()
        bad.loc[(bad["unit"] == unit_with_nan) & (bad["period"] == 2), "y"] = np.nan
        msg = "SyntheticControl: outcome column 'y' has 1 missing or non-finite value(s)"
        with pytest.raises(ValueError, match=re.escape(msg)):
            self._att(bad, donor_pool=[1, 2, 3, 4, 5, 6])


# --------------------------------------------------------------------------- #
# IC-09 (duplicate unit-time rows) and IC-10 (integer label widths)
# --------------------------------------------------------------------------- #

# What each roster fit declares at the boundary. ``UNIT_TIME``: the fit path takes
# one row per unit and period (IC-09). ``LABELS``: the time and cohort columns the
# fit does label arithmetic on (IC-10). A (name, label) pair absent here declares
# nothing. Pinned by test_ic09_ic10_declarations, so every new fit path makes the
# choice explicitly.
UNIT_TIME = {
    ("BaconDecomposition", "default"): ("unit", "time"),
    ("CallawaySantAnna", "default"): ("unit", "time"),
    ("ChainedDiD", "default"): ("unit", "time"),
    ("ContinuousDiD", "default"): ("unit", "period"),
    ("DMLDiD", "default"): ("unit", "time"),
    ("DurationDiD", "default"): ("unit", "time"),
    ("EfficientDiD", "default"): ("unit", "time"),
    ("ForecastedTreatmentEffects", "default"): ("unit", "time"),
    ("HeterogeneousAdoptionDiD", "default"): ("unit", "period"),
    ("HeterogeneousAdoptionDiD", "event_study"): ("unit", "period"),
    ("LPDiD", "default"): ("unit", "time"),
    ("LWDiD", "default"): ("unit", "time"),
    ("LWDiD", "first_treat"): ("unit", "time"),
    ("LWDiD", "first_treat-UInt8-NA"): ("unit", "time"),
    ("SpilloverDiD", "default"): ("unit", "time"),
    ("SpilloverDiD", "first_treat"): ("unit", "time"),
    ("SpilloverDiD", "event_study"): ("unit", "time"),
    ("StackedDiD", "default"): ("unit", "time"),
    ("SyntheticControl", "default"): ("unit", "period"),
    ("SyntheticDiD", "default"): ("unit", "time"),
    ("TROP", "default"): ("unit", "time"),
    ("TripleDifference", "staggered"): ("unit", "period"),
}

_TF = ("time", "first_treat")
LABELS = {
    ("BaconDecomposition", "default"): _TF,
    ("CallawaySantAnna", "default"): _TF,
    ("CallawaySantAnna", "rcs"): _TF,
    ("ChainedDiD", "default"): _TF,
    ("ContinuousDiD", "default"): ("period", "first_treat"),
    ("DMLDiD", "default"): _TF,
    ("DMLDiD", "rcs"): _TF,
    ("DurationDiD", "default"): ("time",),
    ("EfficientDiD", "default"): _TF,
    ("ForecastedTreatmentEffects", "default"): _TF,
    ("HeterogeneousAdoptionDiD", "event_study"): ("period",),
    ("ImputationDiD", "default"): _TF,
    ("LPDiD", "default"): ("time",),
    ("LWDiD", "default"): ("time",),
    ("LWDiD", "first_treat"): _TF,
    ("LWDiD", "first_treat-UInt8-NA"): _TF,
    ("SpilloverDiD", "default"): ("time",),
    ("SpilloverDiD", "first_treat"): _TF,
    ("SpilloverDiD", "event_study"): ("time",),
    ("StackedDiD", "default"): _TF,
    ("SunAbraham", "default"): _TF,
    ("TripleDifference", "staggered"): ("period", "first_treat"),
    ("TwoStageDiD", "default"): _TF,
    ("WooldridgeDiD", "default"): _TF,
}

# The label clauses a fit path leaves to its own convention, and the estimators that
# read a negative cohort as a treatment date (IC-15). Also pinned below.
LABEL_EXEMPT = {
    "BaconDecomposition": ("IC-14",),
    "DurationDiD": ("IC-11", "IC-12", "IC-13", "IC-14", "IC-19"),
    "ForecastedTreatmentEffects": ("IC-14",),
    "HeterogeneousAdoptionDiD": ("IC-12", "IC-13"),
    "LPDiD": ("IC-14",),
    "LWDiD": ("IC-12", "IC-13", "IC-15"),
}
NEGATIVE_COHORTS = {
    "BaconDecomposition",
    "ChainedDiD",
    "ImputationDiD",
    "SpilloverDiD",
    "StackedDiD",
    "TwoStageDiD",
}

# Regression estimators left out of IC-09 until their support for repeated
# cross-sections with a group-level unit is decided (TODO.md).
UNDECIDED_GRAIN = {"ImputationDiD", "SunAbraham", "TwoStageDiD", "WooldridgeDiD"}


def _variants():
    """Fit paths the roster recipes do not reach: (name, label, ctor, data, kw)."""
    panel = RECIPES["CallawaySantAnna"][0][2]
    rcs = panel.assign(unit=np.arange(len(panel)))  # each row its own unit
    _, lw_ctor, block, lw_kw = RECIPES["LWDiD"][0]
    lw_ft = dict(lw_kw, first_treat="first_treat")
    na_cohort = block.assign(
        first_treat=block["first_treat"].astype("UInt8").where(block["first_treat"] > 0)
    )
    _, sp_ctor, sp_data, sp_kw = RECIPES["SpilloverDiD"][0]
    sp_ft = {k: v for k, v in sp_kw.items() if k != "treatment"}
    sp_ft["first_treat"] = "first_treat"
    _, dml_ctor, _, dml_kw = RECIPES["DMLDiD"][0]
    sa_kw = RECIPES["CallawaySantAnna"][0][3]
    _, had_ctor, had_two, had_kw = RECIPES["HeterogeneousAdoptionDiD"][0]
    # Periods 3 and 4 repeat 1 and 2 with other outcomes: pre 1, 3; post 2, 4 renumbered.
    had_es = pd.concat([had_two, had_two.assign(period=had_two["period"] + 2)], ignore_index=True)
    had_es["period"] = had_es["period"].map({1: 1, 3: 2, 2: 3, 4: 4})
    had_es["outcome"] = had_es["outcome"] + had_es["unit"] * had_es["period"] % 7
    return [
        ("CallawaySantAnna", "rcs", dict(panel=False), rcs, sa_kw),
        ("DMLDiD", "rcs", dict(dml_ctor, panel=False), rcs, dml_kw),
        ("HeterogeneousAdoptionDiD", "event_study", had_ctor, had_es, had_kw),
        ("LWDiD", "first_treat", lw_ctor, block, lw_ft),
        ("LWDiD", "first_treat-UInt8-NA", lw_ctor, na_cohort, lw_ft),
        ("SpilloverDiD", "first_treat", sp_ctor, sp_data, sp_ft),
        ("SpilloverDiD", "event_study", dict(sp_ctor, event_study=True), sp_data, sp_kw),
    ]


VARIANTS = [
    pytest.param(name, label, ctor, data, kw, id=f"{name}-{label}")
    for (name, label, ctor, data, kw) in _variants()
]
ALL_PATHS = ENTRIES + VARIANTS


def test_declarations_name_real_fit_paths():
    known = {(p.values[0], p.values[1]) for p in ALL_PATHS}
    assert set(UNIT_TIME) <= known
    assert set(LABELS) <= known


@pytest.mark.parametrize("name, label, ctor, data, kw", ALL_PATHS)
def test_ic09_ic10_declarations(name, label, ctor, data, kw, monkeypatch):
    calls = []
    real = _input_boundary.check_inputs

    def spy(frame, **kwargs):
        calls.append(kwargs)
        return real(frame, **kwargs)

    monkeypatch.setattr(_input_boundary, "check_inputs", spy)
    _fit(name, ctor, data, kw)
    assert len(calls) == 1, calls
    assert calls[0].get("unit_time") == UNIT_TIME.get((name, label))
    assert tuple(calls[0].get("labels", ())) == LABELS.get((name, label), ())
    assert calls[0].get("label_exempt", ()) == LABEL_EXEMPT.get(name, ())
    assert calls[0].get("negative_cohorts", False) == (name in NEGATIVE_COHORTS)


def _with_duplicate(data, kw, how):
    """``data`` plus a second copy of one treated row; ``how`` sets the copy's outcome."""
    col = _outcome_column(kw)
    out = data.copy()
    out[col] = out[col].astype("float64")
    copy = out.loc[[_row(out, kw, "treated")]].copy()
    if how == "outcome-differs":
        copy[col] = copy[col] + 1.0
    elif how == "outcome-missing":
        copy[col] = np.nan
    return pd.concat([out, copy], ignore_index=True)


DUPLICATES = ["exact", "outcome-differs", "outcome-missing"]
DECLARED = [p for p in ALL_PATHS if (p.values[0], p.values[1]) in UNIT_TIME]
UNDECLARED = [p for p in ALL_PATHS if (p.values[0], p.values[1]) not in UNIT_TIME]


def _ic09_error(name):
    return re.escape(f"{name}: 1 duplicate (unit, time) pair(s) appear on more than one row")


@pytest.mark.parametrize("how", DUPLICATES)
@pytest.mark.parametrize("name, label, ctor, data, kw", DECLARED)
def test_ic09_duplicates_refused(name, label, ctor, data, kw, how):
    with pytest.raises(ValueError, match=_ic09_error(name)):
        _fit(name, ctor, _with_duplicate(data, kw, how), kw)


@pytest.mark.parametrize("name, label, ctor, data, kw", UNDECLARED)
def test_ic09_not_covered_paths_unchanged(name, label, ctor, data, kw):
    """Paths outside IC-09 never raise its message; the undecided four still fit."""
    duplicated = _with_duplicate(data, kw, "exact")
    if label == "rcs":  # repeated cross-sections keep their own unique-ID check
        with pytest.raises(ValueError, match="panel=False requires unique unit IDs"):
            _fit(name, ctor, duplicated, kw)
        return
    try:
        _fit(name, ctor, duplicated, kw)
    except (ValueError, TypeError) as error:
        assert name not in UNDECIDED_GRAIN, error
        assert "IC-09" not in str(error)


def test_ic25_fixed_effect_covariates():
    df = pd.DataFrame({"firm": [1, 2], "year": [2010, 2011], "trend": [2010, 2011]})
    keys = ("firm", "year")
    with pytest.raises(ValueError, match="Est: Remove .* from covariates.*fixed effects") as exc:
        check_inputs(df, owner="Est", key_columns=keys, fe_covariates=["year", "firm", "trend"])
    assert "firm" in str(exc.value)
    assert "year" in str(exc.value)
    assert "trend" not in str(exc.value)


class TestIC09Boundary:
    def _panel(self, **extra):
        return pd.DataFrame({"u": [1, 1, 2, 2], "t": [1, 2, 1, 2], "y": [0.0, 1.0, 2.0, 3.0]})

    def _check(self, df, **kw):
        return check_inputs(df, owner="Est", outcome="y", unit_time=("u", "t"), **kw)

    def test_unique_keys_pass_unchanged(self):
        df = self._panel()
        assert self._check(df) is df

    def test_refusal_message(self):
        df = pd.concat([self._panel(), self._panel().iloc[[3]]], ignore_index=True)
        msg = (
            "Est: 1 duplicate (unit, time) pair(s) appear on more than one row, for example "
            "u=2 at t=2. Est takes one row per unit and period; aggregate or drop the "
            "repeated rows before fitting (docs/input-contract.md, IC-09)."
        )
        with pytest.raises(ValueError, match=re.escape(msg)):
            self._check(df)

    def test_count_is_of_distinct_pairs(self):
        df = self._panel()
        df = pd.concat([df, df.iloc[[0, 0, 3]]], ignore_index=True)
        with pytest.raises(ValueError, match=re.escape("Est: 2 duplicate (unit, time) pair(s)")):
            self._check(df)

    def test_outcome_plays_no_part(self):
        df = self._panel()
        copy = df.iloc[[1]].assign(y=np.nan)
        for mode in ("refuse", "unobserved"):
            with pytest.raises(ValueError, match="IC-09"):
                self._check(pd.concat([df, copy], ignore_index=True), missing_outcome=mode)

    @pytest.mark.parametrize("col", ["u", "t"])
    def test_rows_missing_a_key_are_skipped(self, col):
        df = self._panel().astype({col: float})
        df = pd.concat([df, df.iloc[[0]], df.iloc[[0]]], ignore_index=True)
        df.loc[[4, 5], col] = np.nan
        out = self._check(df)
        assert out is df

    def test_out_of_sample_rows_are_skipped(self):
        df = pd.concat([self._panel(), self._panel().iloc[[3]]], ignore_index=True)
        mask = np.array([False, False, False, True, True])
        assert self._check(df, out_of_sample=mask) is df
        with pytest.raises(ValueError, match="IC-09"):
            self._check(df, out_of_sample=np.array([True, False, False, False, False]))

    def test_out_of_sample_length_is_checked(self):
        with pytest.raises(ValueError, match=re.escape("out_of_sample has 2 entries for 4 rows")):
            self._check(self._panel(), out_of_sample=[True, False])

    @pytest.mark.parametrize("col", ["u", "t"])
    def test_byte_swapped_keys(self, col):
        df = self._panel()
        df[col] = df[col].to_numpy().astype(_swapped("i8"))
        out = self._check(df)
        assert list(out[col]) == list(self._panel()[col])
        dup = pd.concat([self._panel(), self._panel().iloc[[3]]], ignore_index=True)
        dup[col] = dup[col].to_numpy().astype(_swapped("i8"))
        with pytest.raises(ValueError, match="IC-09"):
            self._check(dup)

    def test_absent_unhashable_or_repeated_names_are_left_to_the_estimator(self):
        df = pd.concat([self._panel(), self._panel().iloc[[3]]], ignore_index=True)
        assert check_inputs(df, owner="Est", outcome="y", unit_time=("u", "nope")) is df
        assert check_inputs(df, owner="Est", outcome="y", unit_time=(["u"], "t")) is df
        twice = pd.concat([df, df[["t"]]], axis=1)
        assert check_inputs(twice, owner="Est", outcome="y", unit_time=("u", "t")) is twice

    def test_no_declaration_leaves_duplicates_alone(self):
        df = pd.concat([self._panel(), self._panel().iloc[[3]]], ignore_index=True)
        assert check_inputs(df, owner="Est", outcome="y") is df

    def test_checked_without_an_outcome(self):
        df = pd.concat([self._panel(), self._panel().iloc[[3]]], ignore_index=True)
        with pytest.raises(ValueError, match="IC-09"):
            check_inputs(df, owner="Est", unit_time=("u", "t"))


def _label_column(values, dtype):
    """``values`` (non-negative integers, or None for missing) in ``dtype``."""
    if dtype.endswith("[pyarrow]"):
        pytest.importorskip("pyarrow")
    if dtype == "swapped":
        return pd.Series(np.asarray(values, dtype=np.int64).astype(_swapped("i8")))
    return pd.Series(values).astype(dtype)


WIDTHS = [
    "int8",
    "int16",
    "int32",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "Int64",
    "UInt8",
    "int64[pyarrow]",
    "uint8[pyarrow]",
    "swapped",
]


class TestIC10Boundary:
    def _check(self, df, labels=("t",)):
        return check_inputs(df, owner="Est", outcome="y", labels=labels)

    @pytest.mark.parametrize("dtype", WIDTHS)
    def test_integer_labels_become_native_int64(self, dtype):
        df = pd.DataFrame({"t": _label_column([0, 3, 7], dtype), "y": [1.0, 2.0, 3.0]})
        out = self._check(df)
        assert out["t"].dtype == np.dtype("int64")
        assert out["t"].dtype.isnative
        assert list(out["t"]) == [0, 3, 7]
        assert df["t"].dtype == _label_column([0], dtype).dtype  # caller's frame unchanged

    @pytest.mark.parametrize("dtype", ["Int8", "UInt8", "UInt64", "Int64"])
    def test_nullable_with_missing_becomes_nullable_int64(self, dtype):
        # A missing cohort reaches the estimator only where it is the estimator's own
        # never-treated marker (LWDiD).
        df = pd.DataFrame({"t": [1, 2, 3], "g": pd.Series([0, None, 7], dtype=dtype)})
        out = check_inputs(df, owner="Est", labels=("t", "g"), label_exempt=("IC-15",))
        assert out["g"].dtype == pd.Int64Dtype()
        assert out["g"].isna().tolist() == [False, True, False]
        assert out["g"].dropna().tolist() == [0, 7]

    def test_native_float64_passes_unchanged(self):
        df = pd.DataFrame({"t": [0.0, 3.0, 6.0], "y": [1.0, 2.0, 3.0]})
        assert self._check(df) is df

    def test_native_int64_returns_data_itself(self):
        df = pd.DataFrame({"t": [0, 3, 6], "y": [1.0, 2.0, 3.0]})
        assert self._check(df) is df

    def test_only_declared_columns_convert(self):
        df = pd.DataFrame({"t": _label_column([0, 3, 7], "uint8"), "y": [1.0, 2.0, 3.0]})
        assert check_inputs(df, owner="Est", outcome="y") is df

    def test_converted_without_an_outcome(self):
        df = pd.DataFrame({"t": _label_column([0, 3, 7], "uint8")})
        assert check_inputs(df, owner="Est", labels=("t",))["t"].dtype == np.int64

    def test_absent_unhashable_or_repeated_names_are_skipped(self):
        df = pd.DataFrame({"t": _label_column([0, 3, 7], "uint8"), "y": [1.0, 2.0, 3.0]})
        assert self._check(df, labels=("nope", ["t"])) is df
        twice = pd.concat([df, df[["t"]]], axis=1)
        assert self._check(twice) is twice


LABELLED = [p for p in ALL_PATHS if LABELS.get((p.values[0], p.values[1]))]


@pytest.fixture(scope="module")
def int64_label_results():
    cache = {}

    def get(name, label, ctor, data, kw):
        key = (name, label)
        if key not in cache:
            cache[key] = _extract(_fit(name, ctor, data, kw))
        return cache[key]

    return get


@pytest.mark.parametrize("dtype", WIDTHS)
@pytest.mark.parametrize("name, label, ctor, data, kw", LABELLED)
def test_ic10_integer_widths_fit_like_int64(
    name, label, ctor, data, kw, dtype, int64_label_results
):
    cols = [kw[role] for role in ("time", "first_treat") if role in kw]
    reference = data.copy()
    cast = data.copy()
    for col in cols:
        if reference[col].isna().any():  # a never-treated marker: nullable Int64 reference
            reference[col] = reference[col].astype("Int64")
            if dtype.endswith("[pyarrow]"):
                pytest.importorskip("pyarrow")
            elif dtype == "swapped" or dtype.startswith(("int", "uint")):
                pytest.skip("a missing marker needs a nullable dtype")
            cast[col] = reference[col].astype(dtype)
        else:
            reference[col] = reference[col].astype("int64")
            cast[col] = _label_column(reference[col].tolist(), dtype).set_axis(reference.index)
    expected = int64_label_results(name, label, ctor, reference, kw)
    got = _extract(_fit(name, ctor, cast, kw))
    assert expected, f"{name}-{label}: the extractor found no numeric output"
    assert got.keys() == expected.keys()
    for key in expected:
        np.testing.assert_allclose(
            got[key], expected[key], rtol=1e-14, atol=0, equal_nan=True, err_msg=key
        )


# --------------------------------------------------------------------------- #
# IC-11 to IC-15 and IC-19 (the values time and cohort labels may take)
# --------------------------------------------------------------------------- #

BIG = 2**53
UNEVEN = "are not evenly spaced"


def _labels_frame(time, cohort=None, dtype=None):
    frame = pd.DataFrame({"t": pd.Series(time, dtype=dtype)})
    if cohort is not None:
        frame["g"] = cohort
    return frame


def _check_labels(frame, **kw):
    labels = tuple(c for c in ("t", "g") if c in frame)
    return check_inputs(frame, owner="Est", labels=labels, **kw)


class TestLabelClausesBoundary:
    """Each rule on ``check_inputs`` itself."""

    @pytest.mark.parametrize("dtype", ["int64", "float64"])
    def test_ic11_bound_is_strict(self, dtype):
        _check_labels(_labels_frame([BIG - 2, BIG - 1], dtype=dtype))
        with pytest.raises(ValueError, match=r"'t' holds 9007199254740992.*IC-11"):
            _check_labels(_labels_frame([BIG - 1, BIG], dtype=dtype))
        with pytest.raises(ValueError, match="IC-11"):
            _check_labels(_labels_frame([-BIG, -BIG + 1], dtype=dtype))

    @pytest.mark.parametrize("dtype", ["uint64", "UInt64"])
    def test_ic11_unsigned_above_int64(self, dtype):
        with pytest.raises(ValueError, match=r"'t' holds 9223372036854775808.*IC-11"):
            _check_labels(_labels_frame([0, 3, 2**63], dtype=dtype))

    def test_ic11_sparse_unsigned_does_not_wrap(self):
        column = pd.arrays.SparseArray(np.array([1, 2, 2**64 - 2], dtype=np.uint64))
        with pytest.raises(ValueError, match="IC-11"):
            _check_labels(_labels_frame(column))

    def test_ic11_reads_nullable_integers_exactly(self):
        # Through float64, 2**53 + 1 next to a missing value reads as 2**53.
        cohort = pd.Series([1, BIG + 1, None], dtype="Int64")
        with pytest.raises(ValueError, match="holds 9007199254740993"):
            _check_labels(_labels_frame([1, 2, 3], cohort), label_exempt=("IC-15",))

    def test_ic11_span(self):
        time = [-BIG + 1, -BIG + 2, -BIG + 3]
        _check_labels(_labels_frame(time, [np.inf, -5.0, -5.0]), negative_cohorts=True)
        _check_labels(_labels_frame([t + 1 for t in time], [np.inf, 1.0, 1.0]))
        for cohort in (1.0, 2.0):
            with pytest.raises(ValueError, match=r"span 2\*\*53 or more .*IC-11"):
                _check_labels(_labels_frame(time, [np.inf, cohort, cohort]))
        # The periods alone, when adoption comes from a treatment indicator.
        with pytest.raises(ValueError, match=r"labels in 't' span 2\*\*53 or more .*IC-11"):
            _check_labels(_labels_frame([-BIG + 1, -BIG + 2, 2, 3]))

    def test_never_treated_markers_are_not_labels(self):
        # 0 and inf play no part in the magnitude, whole-number and span checks.
        _check_labels(_labels_frame([BIG - 2, BIG - 1], [0.0, np.inf]))

    @pytest.mark.parametrize(
        "column",
        [
            pd.Series(pd.to_datetime(["2020-01-01", "2021-01-01"])),
            pd.Series(pd.to_datetime(["2020-01-01", "2021-01-01"], utc=True)),
            pd.Series(pd.period_range("2020", periods=2, freq="Y")),
            pd.Series(pd.to_timedelta([1, 2], unit="D")),
            pd.Series([pd.Timestamp("2020").date(), pd.Timestamp("2021").date()], dtype=object),
        ],
        ids=["datetime", "datetime-tz", "period", "timedelta", "object-date"],
    )
    def test_ic12_dates(self, column):
        with pytest.raises(TypeError, match="Number the periods.*IC-12"):
            _check_labels(_labels_frame(column))

    @pytest.mark.parametrize(
        "column",
        [
            pd.Series(["1", "2"]),
            pd.Series(["1", "2"], dtype="string"),
            pd.Series([1, 2]).astype("category"),
            pd.Series([True, False]),
            pd.Series([True, False], dtype="boolean"),
            pd.Series([1 + 0j, 2 + 0j]),
            pd.Series([Decimal(1), Decimal(2)], dtype=object),
            pd.Series([1, "2"], dtype=object),
            pd.Series([1, True], dtype=object),
        ],
        ids=lambda c: str(c.dtype) + "-" + type(c.iloc[-1]).__name__,
    )
    def test_ic13_other_dtypes(self, column):
        with pytest.raises(TypeError, match=r"pd\.to_numeric\(data\['t'\]\).*IC-13"):
            _check_labels(_labels_frame(column))

    def test_arrow_labels(self):
        pytest.importorskip("pyarrow")
        out = _check_labels(_labels_frame([1.0, 2.0], dtype="double[pyarrow]"))
        assert out["t"].dtype == np.float64
        with pytest.raises(TypeError, match="IC-13"):
            _check_labels(_labels_frame(["a", "b"], dtype="string[pyarrow]"))
        dates = pd.Series(pd.to_datetime(["2020-01-01", "2021-01-01"]))
        with pytest.raises(TypeError, match="IC-12"):
            _check_labels(_labels_frame(dates.astype("timestamp[ns][pyarrow]")))

    @pytest.mark.parametrize(
        "values, dtype",
        [([0, 2, 5], "int64"), ([0.0, 2.0, 5.0], "float64"), ([0, 2.0, np.inf], "float64")],
    )
    def test_object_columns_of_numbers_are_read(self, values, dtype):
        frame = _labels_frame([1, 2, 3], pd.Series(values, dtype=object))
        out = _check_labels(frame)
        assert out["g"].dtype == dtype
        assert out["g"].tolist() == values
        assert frame["g"].dtype == object  # caller's frame unchanged

    @pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
    def test_object_columns_with_missing_values(self, missing):
        for values in ([1, missing, 2], [missing] * 3):
            with pytest.raises(ValueError, match="missing.*IC-15"):
                _check_labels(_labels_frame([1, 2, 3], pd.Series(values, dtype=object)))

    @pytest.mark.parametrize("value", [2**70, -(2**70), BIG])
    def test_object_columns_with_large_integers(self, value):
        with pytest.raises(ValueError, match=f"holds {value};.*IC-11"):
            _check_labels(_labels_frame([1, 2], pd.Series([1, value], dtype=object)))

    def test_big_endian_above_int64(self):
        labels = pd.Series(np.array([1, 2, 2**63], dtype=">u8"))
        with pytest.raises(ValueError, match=f"holds {2**63};.*IC-11"):
            _check_labels(_labels_frame([1, 2, 3], labels))

    def test_object_integer_past_the_digit_limit(self):
        with pytest.raises(ValueError, match="holds an integer of 16610 bits;.*IC-11"):
            _check_labels(_labels_frame([1, 2], pd.Series([1, 10**5000], dtype=object)))

    @pytest.mark.skipif(
        np.finfo(np.longdouble).nmant <= 52,
        reason="np.longdouble has no extra mantissa bits on this platform",
    )
    @pytest.mark.parametrize("position", ["time", "cohort"])
    @pytest.mark.parametrize("dtype", [object, np.longdouble])
    def test_longdouble_labels_must_be_exact(self, dtype, position):
        late = np.nextafter(np.longdouble(3), np.longdouble(4))  # float64 rounds it to 3
        labels = pd.Series([np.longdouble(1), np.longdouble(2), late], dtype=dtype)
        frame = _labels_frame(*([labels] if position == "time" else [[1, 2, 3], labels]))
        with pytest.raises(ValueError, match="cannot represent exactly.*IC-19"):
            _check_labels(frame)

    @pytest.mark.parametrize("dtype", ["float16", "float32", "swapped", "longdouble", "Float64"])
    def test_other_floats_become_float64(self, dtype):
        values = np.array([1.0, 2.0, 3.0])
        if dtype == "Float64":
            column = pd.Series(values, dtype=dtype)
        else:
            column = pd.Series(values.astype(_swapped("f8") if dtype == "swapped" else dtype))
        out = _check_labels(_labels_frame(column))
        assert out["t"].dtype == np.float64 and out["t"].dtype.isnative
        assert out["t"].tolist() == [1.0, 2.0, 3.0]

    def test_sparse_integers_become_int64(self):
        out = _check_labels(_labels_frame(pd.arrays.SparseArray([0, 1, 2])))
        assert out["t"].dtype == np.dtype("int64")

    def test_ic14_warns_once_on_uneven_spacing(self):
        with pytest.warns(UserWarning, match=f"'t' {UNEVEN}.*from 1 to 7.*IC-14") as caught:
            _check_labels(_labels_frame([20241, 20242, 20243, 20244, 20251 - 1 + 1]))
        assert len(caught) == 1

    @pytest.mark.parametrize("time", [[1, 2, 3], [1, 3, 5], [1, 9], [4], [3, 1, 2, 2]])
    def test_ic14_silent_on_even_spacing(self, time):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _check_labels(_labels_frame(time))

    @pytest.mark.parametrize("value", [np.nan, -np.inf])
    def test_ic15_missing_cohort(self, value):
        with pytest.raises(ValueError, match=r"'g' has 1 missing or -inf value.*IC-15"):
            _check_labels(_labels_frame([1, 2, 3], [0.0, value, 2.0]))

    def test_ic15_zero_with_periods_below_zero(self):
        frame = _labels_frame([-3, -2, -1, 0, 1], [0, 0, 1, 1, 1])
        for negative_cohorts in (False, True):
            with pytest.raises(ValueError, match="never treated or treated at period 0.*IC-15"):
                _check_labels(frame, negative_cohorts=negative_cohorts)
        marked = frame.assign(g=[np.inf, np.inf, 1, 1, 1])
        assert _check_labels(marked)["g"].tolist() == [np.inf, np.inf, 1, 1, 1]

    def test_ic15_negative_cohort(self):
        frame = _labels_frame([1, 2, 3], [0, -1, 2])
        with pytest.raises(ValueError, match="'g' holds the negative label -1.*IC-15"):
            _check_labels(frame)
        assert _check_labels(frame, negative_cohorts=True)["g"].tolist() == [0, -1, 2]

    def test_ic19_time_present_finite_and_whole(self):
        for value in (np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError, match="'t' has 1 missing or infinite value.*IC-19"):
                _check_labels(_labels_frame([1.0, 2.0, value]))
        with pytest.raises(ValueError, match="'t' holds 2.5;.*whole numbers.*IC-19"):
            _check_labels(_labels_frame([1.0, 2.0, 2.5]))
        with pytest.raises(ValueError, match="'g' holds 1.5;.*whole numbers.*IC-19"):
            _check_labels(_labels_frame([1, 2, 3], [0.0, 1.5, 2.0]))

    def test_exemptions(self):
        frame = _labels_frame(["a", "b"])
        assert _check_labels(frame, label_exempt=("IC-13",)) is frame
        with pytest.raises(ValueError, match=r"unknown label_exempt entries \['IC-99'\]"):
            _check_labels(frame, label_exempt=("IC-99",))

    def test_labels_may_be_a_one_shot_iterable(self):
        frame = _labels_frame([1.0, 1.5])
        with pytest.raises(ValueError, match="IC-19"):
            check_inputs(frame, owner="Est", labels=iter(("t",)))


def _cohort_marked_inf(data, kw):
    g = data[kw["first_treat"]]
    return data.assign(**{kw["first_treat"]: g.astype(float).where(g > 0, np.inf)})


def _bad_label(kind, data, kw):
    """``data`` with one kind of bad label, and the clause and error that name it."""
    time, cohort = kw["time"], kw.get("first_treat")
    out = data.copy()
    if kind == "missing-cohort":
        out[cohort] = out[cohort].astype(float)
        out.loc[out.index[0], cohort] = np.nan
        return out, "IC-15", ValueError
    if kind == "minus-inf-cohort":
        out[cohort] = out[cohort].astype(float)
        out.loc[out.index[0], cohort] = -np.inf
        return out, "IC-15", ValueError
    if kind == "adoption-at-zero":
        shift = int(out.loc[out[cohort] > 0, cohort].min())
        out[cohort] = out[cohort].where(out[cohort] == 0, out[cohort] - shift)
        out[time] = out[time] - shift
        return out, "IC-15", ValueError
    columns = [c for c in (time, cohort) if c is not None]
    if kind == "dates":
        for c in columns:
            out[c] = pd.to_datetime(out[c].astype(int) + 2000, format="%Y")
        return out, "IC-12", TypeError
    if kind == "strings":
        for c in columns:
            out[c] = out[c].astype(int).astype(str)
        return out, "IC-13", TypeError
    if kind == "halves":
        for c in columns:
            out[c] = out[c] / 2
        return out, "IC-19", ValueError
    if kind == "large":
        for c in columns:
            out[c] = out[c].where(out[c] == 0, out[c] + BIG)
        return out, "IC-11", ValueError
    out[time] = out[time].astype(float)
    out.loc[out.index[0], time] = np.nan if kind == "missing-time" else np.inf
    return out, "IC-19", ValueError


@pytest.mark.parametrize(
    "kind",
    [
        "missing-cohort",
        "minus-inf-cohort",
        "adoption-at-zero",
        "dates",
        "strings",
        "halves",
        "large",
        "missing-time",
        "infinite-time",
    ],
)
@pytest.mark.parametrize("name, label, ctor, data, kw", LABELLED)
def test_bad_labels_are_refused(name, label, ctor, data, kw, kind):
    if "first_treat" not in kw and ("cohort" in kind or kind == "adoption-at-zero"):
        pytest.skip("no cohort column")
    if data[kw["time"]].isna().any() or (
        "first_treat" in kw and data[kw["first_treat"]].isna().any()
    ):
        pytest.skip("the estimator's own missing-cohort marker")
    bad, clause, error = _bad_label(kind, data, kw)
    if clause in LABEL_EXEMPT.get(name, ()):
        pytest.skip(f"{name} has its own convention for {clause}")
    with pytest.raises(error, match=rf"^{name}: .*\(docs/input-contract\.md, {clause}\)\.$"):
        _fit(name, ctor, bad, kw)


@pytest.mark.parametrize("name, label, ctor, data, kw", LABELLED)
def test_ic14_uneven_spacing_warns_once(name, label, ctor, data, kw):
    if "IC-14" in LABEL_EXEMPT.get(name, ()):
        pytest.skip(f"{name} does not count in label units, or refuses gaps itself")
    last = data[kw["time"]].max()
    uneven = data.assign(**{kw["time"]: data[kw["time"]].where(data[kw["time"]] < last, last + 3)})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(diff_diff, name)(**ctor).fit(uneven, **kw)
    messages = [w for w in caught if UNEVEN in str(w.message)]
    assert len(messages) == 1
    assert str(messages[0].message).startswith(f"{name}: ")
    assert messages[0].filename == __file__  # attributed to the line that calls fit()


COHORT_PATHS = [
    p
    for p in LABELLED
    if p.values[0] != "LWDiD" and "first_treat" in p.values[4] and p.values[1] != "rcs"
]


def _named_outputs(result):
    """Estimates, SEs, unit counts and cohorts, on the fields the result has."""
    out = {}
    for attr in (
        "att",
        "se",
        "overall_att",
        "overall_se",
        "twfe_estimate",
        "n_treated_units",
        "n_control_units",
        "n_never_treated",
        "n_treated",
        "n_control",
    ):
        value = getattr(result, attr, None)
        if isinstance(value, (int, float, np.integer, np.floating)):
            out[attr] = np.asarray([float(value)])
    groups = getattr(result, "groups", getattr(result, "timing_groups", None))
    if groups is not None:
        out["groups"] = np.asarray([float(g) for g in groups])
    for level, labels in (("group", "label"), ("event_study", "event_time")):
        try:
            table = result.aggregate(level).to_dataframe()
        except (AttributeError, NotImplementedError, TypeError, ValueError):
            continue
        out[f"{level} labels"] = table.pop(labels).to_numpy(dtype=float)
        out[level] = table.select_dtypes("number").to_numpy(dtype=float)
    return out


def _assert_same_outputs(got, expected, shift=0):
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        found = got[key]
        if key in ("groups", "group labels"):
            found = found - shift
        np.testing.assert_allclose(found, value, rtol=1e-8, atol=1e-10, err_msg=key)


@pytest.mark.parametrize("marker", [0, np.inf])
@pytest.mark.parametrize("name, label, ctor, data, kw", COHORT_PATHS)
def test_inf_marker_matches_zero(name, label, ctor, data, kw, marker):
    """``0`` and ``inf`` both mark never-treated units (IC-15)."""
    g = data[kw["first_treat"]].astype(float)
    marked = data.assign(**{kw["first_treat"]: g.where(g > 0, marker)})
    expected = _named_outputs(_fit(name, ctor, data, kw))
    assert len(expected) > 1
    _assert_same_outputs(_named_outputs(_fit(name, ctor, marked, kw)), expected)


@pytest.mark.parametrize("control_group", ["not_yet_treated", "never_treated"])
def test_wooldridge_inf_marker_matches_zero(control_group):
    _, _, data, kw = RECIPES["WooldridgeDiD"][0]
    ctor = dict(control_group=control_group)
    expected = _fit("WooldridgeDiD", ctor, data, kw)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*(cohort|rank)")
        got = diff_diff.WooldridgeDiD(**ctor).fit(_cohort_marked_inf(data, kw), **kw)
    assert got.n_treated_units == expected.n_treated_units == 40
    assert got.groups == expected.groups == [4, 6]
    _assert_same_outputs(_named_outputs(got), _named_outputs(expected))


NEGATIVE_PATHS = [p for p in COHORT_PATHS if p.values[0] in NEGATIVE_COHORTS]


@pytest.mark.parametrize("shift", [-5, -20], ids=["mixed-signs", "all-negative"])
@pytest.mark.parametrize("arm", ["analytical", "anticipation", "bootstrap"])
@pytest.mark.parametrize("name, label, ctor, data, kw", NEGATIVE_PATHS)
def test_negative_cohorts_match_shifted_labels(name, label, ctor, data, kw, arm, shift):
    extra = {
        "analytical": {},
        "anticipation": dict(anticipation=1),
        "bootstrap": dict(n_bootstrap=30, seed=1),
    }[arm]
    if not set(extra) <= set(inspect.signature(getattr(diff_diff, name)).parameters):
        pytest.skip(f"{name} has no {arm} option")
    ctor = dict(ctor, **extra)
    if name == "StackedDiD":
        ctor.update(kappa_pre=1, kappa_post=1)
    marked = _cohort_marked_inf(data, kw)
    shifted = marked.assign(**{col: marked[col] + shift for col in (kw["time"], kw["first_treat"])})
    expected = _named_outputs(_fit(name, ctor, marked, kw))
    got = _named_outputs(_fit(name, ctor, shifted, kw))
    assert "groups" in expected or name == "SpilloverDiD"
    _assert_same_outputs(got, expected, shift)


@pytest.mark.parametrize(
    "name, label, ctor, data, kw",
    [p for p in COHORT_PATHS if p.values[0] not in NEGATIVE_COHORTS],
)
def test_negative_cohorts_refused_elsewhere(name, label, ctor, data, kw):
    marked = _cohort_marked_inf(data, kw)
    for col in (kw["time"], kw["first_treat"]):
        marked[col] = marked[col] - 5
    with pytest.raises(ValueError, match=rf"^{name}: .*negative label.*IC-15"):
        _fit(name, ctor, marked, kw)


class TestLabelClausePaths:
    """Cases where a label rule meets an estimator's own code."""

    @staticmethod
    def _panel(shift=0):
        return _staggered_panel().assign(
            time=lambda d: d["time"] + shift,
            first_treat=lambda d: d["first_treat"].where(
                d["first_treat"] == 0, d["first_treat"] + shift
            ),
        )

    def test_a_cohort_at_zero_recoded_by_a_constant_is_a_cohort(self):
        # Periods -3..4 with adoption at 0 and 2: refused; plus 4 gives cohorts 4 and 6.
        kw = RECIPES["CallawaySantAnna"][0][3]
        panel = self._panel()
        low = panel.assign(
            time=panel["time"] - 4,
            first_treat=(panel["first_treat"] - 4).where(panel["first_treat"] > 0, np.inf),
        )
        with pytest.raises(ValueError, match="never treated or treated at period 0"):
            _fit("CallawaySantAnna", {}, low, kw)
        recoded = low.assign(time=low["time"] + 4, first_treat=low["first_treat"] + 4)
        got = _fit("CallawaySantAnna", {}, recoded, kw)
        assert [float(g) for g in got.groups] == [4.0, 6.0]
        assert got.att == _fit("CallawaySantAnna", {}, panel, kw).att

    @pytest.mark.parametrize("route", ["cluster", "bootstrap", "psu"])
    def test_wooldridge_keeps_cluster_labels_held_in_the_cohort_column(self, route):
        panel, kw = _staggered_panel(), dict(RECIPES["WooldridgeDiD"][0][3])
        never = panel["first_treat"] == 0
        half = panel["unit"] % 2 == 0
        panel["first_treat"] = panel["first_treat"].astype(float).mask(never & half, np.inf)
        panel["copy"] = panel["first_treat"]
        fits = []
        for column in ("first_treat", "copy"):
            ctor = {} if route == "psu" else dict(cluster=column)
            if route == "bootstrap":
                ctor.update(n_bootstrap=50, seed=1)
            if route == "psu":
                kw["survey_design"] = diff_diff.SurveyDesign(psu=column)
            fits.append(_fit("WooldridgeDiD", ctor, panel, kw))
        assert (fits[0].att, fits[0].se) == (fits[1].att, fits[1].se)
        assert fits[0].se > 0

    def test_wooldridge_cohort_trends_do_not_depend_on_the_label_origin(self):
        kw = RECIPES["WooldridgeDiD"][0][3]
        ctor = dict(cohort_trends=True)
        base = _fit("WooldridgeDiD", ctor, self._panel(), kw)
        dates = _fit("WooldridgeDiD", ctor, self._panel(20_240_000), kw)
        np.testing.assert_allclose([dates.att, dates.se], [base.att, base.se], rtol=1e-8)

    def test_wooldridge_cohort_trends_ignore_an_early_control_only_period(self):
        # Its distance must not make the cohort's trend column look collinear.
        kw = dict(outcome="y", unit="unit", time="time", first_treat="g")
        unit, time = np.repeat(np.arange(20), 8), np.tile(np.arange(1, 9), 20)
        treated = unit < 10
        effect = 0.5 * time * treated + 2.0 * (treated & (time >= 4))
        noise = 0.01 * np.random.default_rng(0).normal(size=len(unit))
        panel = pd.DataFrame(
            {"unit": unit, "time": time, "g": np.where(treated, 4.0, np.inf), "y": effect + noise}
        )
        early = panel[(panel["time"] == 1) & ~treated].assign(time=-50_000_000)
        base = _fit("WooldridgeDiD", dict(cohort_trends=True), panel, kw)
        got = _fit("WooldridgeDiD", dict(cohort_trends=True), pd.concat([panel, early]), kw)
        assert base.att == pytest.approx(2.0, abs=0.05)
        assert got.att == pytest.approx(base.att, rel=1e-8)
        assert got.se == pytest.approx(base.se, rel=0.05)
        for result in (base, got):
            assert result.cohort_trend_coefs[4.0] == pytest.approx(0.5, abs=0.02)

    def test_float32_labels_above_2_24_match_float64(self):
        # In float32, g - 1 rounds back onto the adoption period g.
        kw = RECIPES["EfficientDiD"][0][3]
        panel = _staggered_panel()
        panel["time"] = panel["time"] * 2 + 2**24
        panel["first_treat"] = panel["first_treat"].where(
            panel["first_treat"] == 0, panel["first_treat"] * 2 + 2**24
        )
        wide = panel.astype({"time": "float64", "first_treat": "float64"})
        narrow = panel.astype({"time": "float32", "first_treat": "float32"})
        expected = _fit("EfficientDiD", {}, wide, kw)
        got = _fit("EfficientDiD", {}, narrow, kw)
        assert (got.att, got.se) == (expected.att, expected.se)
        # The periods step by 2, so no cohort has its PT-Post baseline g - 1.
        for data in (wide, narrow):
            with pytest.raises(ValueError, match="Could not estimate any group-time effects"):
                _fit("EfficientDiD", dict(pt_assumption="post"), data, kw)

    def test_dml_anticipation_headroom(self):
        _, ctor, data, kw = RECIPES["DMLDiD"][0]
        with pytest.raises(ValueError, match=r"anticipation exceeds 2\*\*62"):
            _fit("DMLDiD", dict(ctor, anticipation=2**62), data, kw)

    def test_hausman_pretest_warns_from_its_fits_only(self):
        _, _, data, kw = RECIPES["EfficientDiD"][0]
        uneven = data.assign(time=data["time"].where(data["time"] < 8, 11))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            diff_diff.EfficientDiD.hausman_pretest(uneven, **kw)
        assert sum(UNEVEN in str(w.message) for w in caught) == 2

    @pytest.mark.parametrize("last, expected", [(8, 0), (11, 1)])
    def test_lwdid_sensitivity_reports_only_the_callers_gaps(self, last, expected):
        # The check refits without the last pre-periods, which opens a gap of its own.
        _, _, block, kw = RECIPES["LWDiD"][0]
        data = block.assign(time=block["time"].where(block["time"] < 8, last))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = sensitivity_no_anticipation(data, **kw)
        assert len(result.specifications) > 1
        assert sum(UNEVEN in str(w.message) for w in caught) == expected

    def test_jackknife_refits_do_not_report_a_gap(self):
        # Period 5 is observed in cluster 0 only, so its deletion leaves a gap.
        kw = RECIPES["CallawaySantAnna"][0][3]
        panel = _staggered_panel()
        panel["cl"] = panel["unit"] % 10
        panel = panel[(panel["time"] != 5) | (panel["cl"] == 0)].reset_index(drop=True)
        estimator = diff_diff.CallawaySantAnna(vcov_type="jackknife", cluster="cl")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(panel, **kw)
        assert not [w for w in caught if UNEVEN in str(w.message)]


class TestIC09Paths:
    """Fit paths where IC-09 meets rows the estimator drops or units it leaves out."""

    def test_synthetic_control_ignores_duplicates_on_units_it_leaves_out(self):
        rng = np.random.default_rng(0)
        rows = [
            dict(unit=u, period=t, d=int(u == 0 and t >= 7), y=0.3 * u + t + rng.normal())
            for u in range(8)
            for t in range(10)
        ]
        df = pd.DataFrame(rows)
        dup = pd.concat([df, df[(df["unit"] == 7) & (df["period"] == 2)]], ignore_index=True)
        kw = dict(outcome="y", treatment="d", unit="unit", time="period")
        pool = [1, 2, 3, 4, 5, 6]
        att = _fit("SyntheticControl", dict(seed=0, n_starts=1), dup, dict(kw, donor_pool=pool))
        ref = _fit("SyntheticControl", dict(seed=0, n_starts=1), df, dict(kw, donor_pool=pool))
        assert att.att == ref.att
        with pytest.raises(ValueError, match=_ic09_error("SyntheticControl")):
            _fit("SyntheticControl", dict(seed=0, n_starts=1), dup, kw)  # unit 7 is a donor

    def test_had_refuses_a_duplicate_on_a_cohort_it_drops(self):
        rng = np.random.default_rng(0)
        G = 300
        ft = np.array([0, 3, 5])[rng.integers(0, 3, G)]
        dose = np.where(ft == 0, 0.0, rng.uniform(0.1, 1.0, G))
        rows = []
        for g in range(G):
            for t in range(1, 7):
                d = dose[g] if (ft[g] and t >= 5) else 0.0
                rows.append(dict(unit=g, period=t, first_treat=ft[g], dose=d, y=g % 7 + 0.3 * d))
        df = pd.DataFrame(rows)
        dup = pd.concat([df, df[df["first_treat"] == 3].iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match=_ic09_error("HeterogeneousAdoptionDiD")):
            diff_diff.HeterogeneousAdoptionDiD(design="auto").fit(
                dup, "y", "dose", "period", "unit", first_treat="first_treat"
            )

    def test_callaway_santanna_unbalanced_route_refuses_a_missing_outcome_copy(self):
        panel = RECIPES["CallawaySantAnna"][0][2]
        kw = RECIPES["CallawaySantAnna"][0][3]
        unbalanced = panel.drop(index=panel.index[[3, 50, 97]]).reset_index(drop=True)
        dup = _with_duplicate(unbalanced, kw, "outcome-missing")
        with pytest.raises(ValueError, match=_ic09_error("CallawaySantAnna")):
            _fit("CallawaySantAnna", dict(allow_unbalanced_panel=True), dup, kw)

    def test_continuous_did_refuses_a_duplicate_on_a_zero_dose_unit_it_drops(self):
        _, ctor, data, kw = RECIPES["ContinuousDiD"][0]
        treated = data.loc[data[kw["first_treat"]] > 0, kw["unit"]].iloc[0]
        zero = data.assign(**{kw["dose"]: data[kw["dose"]].where(data[kw["unit"]] != treated, 0.0)})
        _fit("ContinuousDiD", ctor, zero, kw)  # the unit is dropped with a warning
        dup = pd.concat([zero, zero[zero[kw["unit"]] == treated].iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match=_ic09_error("ContinuousDiD")):
            _fit("ContinuousDiD", ctor, dup, kw)

    def test_bacon_through_twfe_decompose_refuses_duplicates(self):
        panel = RECIPES["BaconDecomposition"][0][2]
        kw = RECIPES["BaconDecomposition"][0][3]
        dup = _with_duplicate(panel, kw, "exact")
        with pytest.raises(ValueError, match=_ic09_error("BaconDecomposition")):
            diff_diff.TwoWayFixedEffects().decompose(dup, **kw)

    def test_diagnostic_report_bacon_section_names_the_duplicate(self):
        panel = RECIPES["CallawaySantAnna"][0][2]
        kw = RECIPES["CallawaySantAnna"][0][3]
        result = _fit("CallawaySantAnna", {}, panel, kw)
        dup = _with_duplicate(panel, kw, "exact")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = diff_diff.DiagnosticReport(result, data=dup, **kw).to_dict()
        assert report["bacon"]["status"] == "error"
        assert "IC-09" in report["bacon"]["reason"]


class TestIC09IC10Followups:
    def test_duplicate_message_names_exact_labels(self):
        # A row read would cast both keys to float64 and print 9007199254740992.0.
        big = np.uint64(2**53 + 1)
        df = pd.DataFrame(
            {
                "u": np.array([big, big, 1], dtype=np.uint64),
                "t": np.array([1, 1, 1], dtype=np.int64),
                "y": [0.0, 1.0, 2.0],
            }
        )
        with pytest.raises(ValueError, match=r"for example u=9007199254740993 at t=1\."):
            _input_boundary.check_inputs(df, owner="Est", outcome="y", unit_time=("u", "t"))

    @pytest.mark.parametrize("spec", ["within", "pooled"])
    def test_twfe_event_study_fits_several_rows_per_unit_and_period(self, spec):
        # Not covered by IC-09: a row-level regression on respondent rows.
        _, ctor, panel, kw = RECIPES["TwoWayFixedEffects"][1]
        rows = pd.concat(
            [panel.assign(outcome=panel["outcome"] + 0.01 * k) for k in range(3)],
            ignore_index=True,
        )
        result = _fit("TwoWayFixedEffects", ctor, rows, dict(kw, spec=spec))
        assert np.all(np.isfinite(np.asarray(result.att, dtype=float)))

    @pytest.mark.parametrize(
        "name, ctor",
        [
            ("CallawaySantAnna", dict(anticipation=1)),
            ("SunAbraham", dict(anticipation=1)),
            ("ImputationDiD", dict(anticipation=1)),
            ("TwoStageDiD", dict(anticipation=1)),
            ("StackedDiD", dict(kappa_pre=1, kappa_post=1, anticipation=1)),
            ("WooldridgeDiD", dict(anticipation=1)),
        ],
    )
    def test_unsigned_labels_with_anticipation_fit_like_int64(self, name, ctor):
        # g - anticipation and t - g wrap around on unsigned labels (IC-10).
        rng = np.random.default_rng(1)
        rows = [
            dict(
                unit=u,
                time=t,
                first_treat=g,
                y=0.2 * u + t + (1.5 if g and t >= g - 1 else 0.0) + rng.normal(scale=0.3),
            )
            for u in range(60)
            for g in [[0, 5, 7][u % 3]]
            for t in range(1, 11)
        ]
        df = pd.DataFrame(rows)
        unsigned = df.astype({"time": np.uint64, "first_treat": np.uint64})
        kw = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = [_fit(name, ctor, frame, kw) for frame in (df, unsigned)]
            if name == "WooldridgeDiD":  # its event study is computed on request
                results = [r.aggregate("event_study", weights="cell") for r in results]
            expected, got = (_extract(r) for r in results)
        # Every output, event-time labels included: a wrapped horizon changes keys or values.
        assert "to_dataframe(event_study)[event_time]" in expected or name != "WooldridgeDiD"
        assert got.keys() == expected.keys()
        for key in expected:
            np.testing.assert_allclose(
                got[key], expected[key], rtol=1e-12, atol=0, equal_nan=True, err_msg=key
            )

    @pytest.mark.parametrize("dtype", ["swapped", "uint8", "UInt8"])
    def test_hausman_pretest_cohort_widths_match_int64(self, dtype):
        # The pretest reads cohort labels itself for its weights, outside the two fits.
        rng = np.random.default_rng(0)
        rows = [
            (u, t, g, rng.normal() + 0.1 * t + (1.0 if g and t >= g else 0.0))
            for u in range(60)
            for g in [[0, 4, 6][u % 3]]
            for t in range(1, 8)
        ]
        df = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "y"])
        cast = df.copy()
        cast["first_treat"] = _label_column(df["first_treat"].tolist(), dtype)
        kw = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected, got = (
                diff_diff.EfficientDiD.hausman_pretest(frame, **kw) for frame in (df, cast)
            )
            result = diff_diff.EfficientDiD().fit(cast, **kw)
            report = diff_diff.DiagnosticReport(result, data=cast, **kw).to_dict()
        assert np.isfinite(expected.statistic) and expected.df > 0
        assert got.df == expected.df
        np.testing.assert_allclose(
            [got.statistic, got.p_value], [expected.statistic, expected.p_value], rtol=1e-12
        )
        pt = report["parallel_trends"]
        assert pt["status"] == "ran" and pt["method"] == "hausman"
        np.testing.assert_allclose(pt["test_statistic"], expected.statistic, rtol=1e-12)


# --------------------------------------------------------------------------- #
# IC-03, CallawaySantAnna and DMLDiD without a survey design: units (rows, with
# panel=False) with no observed outcome leave the sample; the time axis is kept.
# --------------------------------------------------------------------------- #

_IC03_KW = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
_LEFT_OUT = "reference cell (att = 0) is left out"
_LEFT_OUT_RE = r"reference cell \(att = 0\) is left out"


def _ic03_panel(**kw):
    df = _staggered_panel(**kw)
    df["cl"] = df["unit"] % 7
    return df


def _ic03_rcs(**kw):
    df = _ic03_panel(**kw)
    df["unit"] = np.arange(len(df))
    return df


def _ic03_fit(make, df, **fit_kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make().fit(df, **_IC03_KW, **fit_kw)


def _ic03_pattern(df, pattern, panel=True):
    """``df`` with some outcomes missing, and the rows that leave the sample."""
    treated = df.loc[df.first_treat > 0, "unit"].iloc[0]
    control = df.loc[df.first_treat == 0, "unit"].iloc[0]
    if pattern == "one_row":
        gone = (df.first_treat == 4) & (df.time == 5)
        gone &= df.index == df.index[gone][0]
    elif pattern == "treated_unit":
        gone = df.unit == treated
    elif pattern == "control_unit":
        gone = df.unit == control
    else:  # a whole cohort
        gone = df.first_treat == 6
    missing = df.copy()
    missing.loc[gone, "outcome"] = np.nan
    if panel and pattern == "one_row":
        # A partly observed unit keeps its rows; its missing cell is skipped.
        return missing, missing
    return missing, df[~gone]


def _assert_same_fit(res, ref, jackknife=False):
    fields = ["att", "se", "t_stat", "p_value"]
    np.testing.assert_allclose(
        [getattr(res, f) for f in fields], [getattr(ref, f) for f in fields], rtol=1e-12
    )
    np.testing.assert_allclose(res.conf_int, ref.conf_int, rtol=1e-12)
    assert res.group_time_effects.keys() == ref.group_time_effects.keys()
    for key, cell in res.group_time_effects.items():
        other = ref.group_time_effects[key]
        np.testing.assert_allclose(
            [cell["effect"], cell["se"]], [other["effect"], other["se"]], rtol=1e-12
        )
        assert (cell["n_treated"], cell["n_control"]) == (other["n_treated"], other["n_control"])
    for name in ("n_obs", "n_treated_units", "n_control_units"):
        assert getattr(res, name) == getattr(ref, name), name
    assert list(res.time_periods) == list(ref.time_periods)
    assert list(res.groups) == list(ref.groups)
    if jackknife:
        assert (res.n_clusters, res.df_inference) == (ref.n_clusters, ref.df_inference)
    for level in ("event_study", "group"):
        got, want = (r.aggregate(level).to_dataframe() for r in (res, ref))
        pd.testing.assert_frame_equal(got, want, rtol=1e-12)


_CS = diff_diff.CallawaySantAnna
_IC03_CS_FITS = {
    "default": (lambda: _CS(), {}),
    "cluster": (lambda: _CS(cluster="cl"), {}),
    "jackknife": (lambda: _CS(vcov_type="jackknife"), {}),
    "bootstrap": (lambda: _CS(n_bootstrap=99, seed=3), {}),
    "dr_covariates": (lambda: _CS(estimation_method="dr"), dict(covariates=["x1", "x2"])),
    "universal": (lambda: _CS(base_period="universal"), {}),
}
_IC03_CS_RCS_FITS = {
    "rcs": (lambda: _CS(panel=False), {}),
    "rcs_cluster_jackknife": (lambda: _CS(panel=False, vcov_type="jackknife", cluster="cl"), {}),
}
_IC03_PATTERNS = ["one_row", "treated_unit", "control_unit", "cohort"]


def _with_control_group(make, control_group):
    def build():
        est = make()
        est.set_params(control_group=control_group)
        return est

    return build


class TestIC03UnobservedOutcomes:
    @pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("pattern", _IC03_PATTERNS)
    @pytest.mark.parametrize("fit", sorted(_IC03_CS_FITS))
    def test_cs_panel_equals_fit_without_the_rows(self, fit, pattern, control_group):
        make, fit_kw = _IC03_CS_FITS[fit]
        make = _with_control_group(make, control_group)
        missing, reference = _ic03_pattern(_ic03_panel(), pattern)
        res = _ic03_fit(make, missing, **fit_kw)
        if pattern == "one_row":
            # A partly observed unit keeps its rows (its missing cell is skipped
            # per cell); only the missing row stops counting as an observation.
            assert res.n_obs == len(missing) - 1
            assert res.n_treated_units + res.n_control_units == missing.unit.nunique()
            return
        ref = _ic03_fit(make, reference, **fit_kw)
        _assert_same_fit(res, ref, jackknife=fit == "jackknife")

    @pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("pattern", ["one_row", "treated_unit", "cohort"])
    @pytest.mark.parametrize("fit", sorted(_IC03_CS_RCS_FITS))
    def test_cs_rcs_equals_fit_without_the_rows(self, fit, pattern, control_group):
        make, fit_kw = _IC03_CS_RCS_FITS[fit]
        make = _with_control_group(make, control_group)
        missing, reference = _ic03_pattern(_ic03_rcs(), pattern, panel=False)
        res = _ic03_fit(make, missing, **fit_kw)
        ref = _ic03_fit(make, reference, **fit_kw)
        _assert_same_fit(res, ref, jackknife="jackknife" in fit)

    @pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("pattern", ["treated_unit", "control_unit", "cohort"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_dml_equals_fit_without_the_rows(self, panel, pattern, control_group):
        def make():
            return diff_diff.DMLDiD(seed=0, n_folds=2, panel=panel, control_group=control_group)

        df = _ic03_panel() if panel else _ic03_rcs()
        missing, reference = _ic03_pattern(df, pattern, panel=panel)
        kw = dict(covariates=["x1", "x2"])
        _assert_same_fit(_ic03_fit(make, missing, **kw), _ic03_fit(make, reference, **kw))

    def test_one_missing_row_counts_once(self):
        # A partly observed panel unit keeps its rows; n_obs counts observed outcomes.
        missing, _ = _ic03_pattern(_ic03_panel(), "one_row")
        for make, kw in [
            (_CS, {}),
            (lambda: diff_diff.DMLDiD(seed=0, n_folds=2), dict(covariates=["x1", "x2"])),
        ]:
            res = _ic03_fit(make, missing, **kw)
            assert res.n_obs == len(missing) - 1
            assert res.n_treated_units + res.n_control_units == missing.unit.nunique()

    def test_dml_repeated_index_labels_with_cluster(self):
        missing, reference = _ic03_pattern(_ic03_panel(), "treated_unit")
        missing.index = np.repeat(np.arange(len(missing) // 2), 2)
        reference = missing[missing.outcome.notna()]

        def make():
            return diff_diff.DMLDiD(seed=0, n_folds=2, cluster="cl")

        kw = dict(covariates=["x1", "x2"])
        _assert_same_fit(_ic03_fit(make, missing, **kw), _ic03_fit(make, reference, **kw))

    def test_rcs_jackknife_reads_clusters_of_the_kept_rows(self):
        # panel=False: rows are matched to clusters by position, so the cluster
        # column must come from the kept rows. Here the first rows form a
        # cluster whose outcomes are all missing; it leaves the sample, and the
        # fit (H included) equals the fit without it.
        df = _ic03_rcs()
        ghost = df.iloc[:6].copy()
        ghost["outcome"] = np.nan
        ghost["cl"] = 99
        ghost["unit"] = np.arange(len(df), len(df) + len(ghost))
        missing = pd.concat([ghost, df], ignore_index=True)

        def make():
            return _CS(panel=False, vcov_type="jackknife", cluster="cl")

        res = _ic03_fit(make, missing)
        ref = _ic03_fit(make, df)
        assert res.n_clusters == ref.n_clusters == 7
        _assert_same_fit(res, ref, jackknife=True)

    def test_unbalanced_rc_route_unchanged(self):
        # allow_unbalanced_panel=True on unbalanced observed rows keeps its own
        # rule (every missing-outcome row dropped, as R does).
        df = _ic03_panel()
        df.loc[(df.unit == 3) & (df.time == 5), "outcome"] = np.nan
        df.loc[df.unit == 0, "outcome"] = np.nan

        def make():
            return _CS(allow_unbalanced_panel=True)

        res = _ic03_fit(make, df)
        ref = _ic03_fit(make, df[df.outcome.notna()])
        _assert_same_fit(res, ref)

    @pytest.mark.parametrize("dml", [False, True])
    def test_every_never_treated_unit_unobserved_is_refused_with_hint(self, dml):
        df = _ic03_panel()
        df.loc[df.first_treat == 0, "outcome"] = np.nan
        make = (lambda: diff_diff.DMLDiD(seed=0, n_folds=2)) if dml else _CS
        kw = dict(covariates=["x1", "x2"]) if dml else {}
        with pytest.raises(ValueError, match=r"No never-treated units found.*IC-03"):
            _ic03_fit(make, df, **kw)

    @pytest.mark.parametrize("dml", [False, True])
    def test_cluster_id_of_rows_that_leave_is_not_checked(self, dml):
        df = _ic03_panel().astype({"cl": float})
        unit0 = df.unit == 0
        df.loc[unit0, "outcome"] = np.nan
        df.loc[unit0, "cl"] = np.nan

        def make():
            if dml:
                return diff_diff.DMLDiD(seed=0, n_folds=2, cluster="cl")
            return _CS(cluster="cl")

        kw = dict(covariates=["x1", "x2"]) if dml else {}
        _assert_same_fit(_ic03_fit(make, df, **kw), _ic03_fit(make, df[~unit0], **kw))

    @pytest.mark.parametrize("dml", [False, True])
    def test_panel_false_duplicate_id_with_missing_copy_is_refused(self, dml):
        df = _ic03_rcs()
        dup = df.iloc[[0]].assign(outcome=np.nan)
        df = pd.concat([df, dup], ignore_index=True)
        make = (
            (lambda: diff_diff.DMLDiD(seed=0, n_folds=2, panel=False))
            if dml
            else (lambda: _CS(panel=False))
        )
        kw = dict(covariates=["x1", "x2"]) if dml else {}
        with pytest.raises(ValueError, match="panel=False requires unique unit IDs"):
            _ic03_fit(make, df, **kw)


class TestIC03TimeAxisKept:
    """A period with no observed outcome stays on the grid (REGISTRY Deviation from R)."""

    @staticmethod
    def _rcs_empty_period():
        df = _ic03_rcs(cohorts=(0, 3, 5))
        missing = df.copy()
        missing.loc[missing.time == 2, "outcome"] = np.nan
        return missing, df[df.time != 2]

    @staticmethod
    def _panel_empty_period():
        # Period 2 is carried only by two units with no observed outcome.
        df = _ic03_panel(cohorts=(0, 3, 5))
        cols = ["unit", "time", "first_treat", "outcome", "x1", "x2", "cl"]
        rest = df.loc[df.time != 2, cols]
        extra = pd.DataFrame(
            {
                "unit": [1000, 1001],
                "time": [2, 2],
                "first_treat": [0, 0],
                "outcome": [np.nan, np.nan],
                "x1": [0.1, -0.2],
                "x2": [0.3, 0.0],
                "cl": [99, 99],
            }
        )
        return pd.concat([rest, extra], ignore_index=True), rest

    @staticmethod
    def _needs_period(results, key, period):
        g, t = key
        # Varying base: post cells (t >= g) use g - 1, pre cells use t - 1.
        base = g - 1 if t >= g else t - 1
        return period in (t, base)

    @pytest.mark.parametrize("dml", [False, True])
    @pytest.mark.parametrize("layout", ["rcs", "panel"])
    def test_empty_period_stays_and_its_cells_are_not_estimated(self, layout, dml):
        missing, reference = (
            self._rcs_empty_period() if layout == "rcs" else self._panel_empty_period()
        )
        panel = layout == "panel"
        if dml:

            def make():
                return diff_diff.DMLDiD(seed=0, n_folds=2, panel=panel)

            kw = dict(covariates=["x1", "x2"])
        else:

            def make():
                return _CS(panel=panel)

            kw = {}
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res = make().fit(missing, **_IC03_KW, **kw)
        ref = _ic03_fit(make, reference, **kw)
        assert 2 in list(res.time_periods) and 2 not in list(ref.time_periods)
        assert any("could not be estimated" in str(w.message) for w in rec)
        assert np.isnan(res.group_time_effects[(3, 3)]["effect"])  # base 2
        for key, cell in res.group_time_effects.items():
            if self._needs_period(res, key, 2):
                assert np.isnan(cell["effect"]) and np.isnan(cell["se"])
                assert_nan_inference(
                    {
                        "se": cell["se"],
                        "t_stat": cell["t_stat"],
                        "p_value": cell["p_value"],
                        "conf_int": cell["conf_int"],
                    }
                )
                continue
            assert np.isfinite(cell["effect"])
            if not dml:
                # Cross-fitting draws depend on the period index, so only CS
                # cells are compared by value.
                other = ref.group_time_effects[key]
                np.testing.assert_allclose(
                    [cell["effect"], cell["se"]], [other["effect"], other["se"]], rtol=1e-12
                )

    def test_dml_bad_control_pivots_cover_the_kept_period(self):
        missing, _ = self._panel_empty_period()
        rng = np.random.default_rng(0)
        missing["bc"] = rng.normal(size=len(missing))
        missing["w"] = rng.normal(size=len(missing))
        res = _ic03_fit(
            lambda: diff_diff.DMLDiD(seed=0, n_folds=2),
            missing,
            covariates=["x1", "x2"],
            bad_control="bc",
            bad_control_covariates=["w"],
        )
        assert 2 in list(res.time_periods)
        assert np.isnan(res.group_time_effects[(3, 3)]["effect"])
        assert np.isfinite(res.group_time_effects[(5, 5)]["effect"])

    def test_jackknife_cluster_of_unobserved_rows_is_not_a_deletion_unit(self, monkeypatch):
        from diff_diff import staggered_jackknife

        seen = {}
        original = staggered_jackknife.resolve_deletion_units

        def spy(*args, **kwargs):
            out = original(*args, **kwargs)
            seen["units"] = out
            return out

        monkeypatch.setattr(staggered_jackknife, "resolve_deletion_units", spy)
        missing, reference = self._panel_empty_period()
        make = lambda: _CS(vcov_type="jackknife", cluster="cl")  # noqa: E731
        res = _ic03_fit(make, missing)
        units = seen.pop("units")  # the fit on the frame with cluster 99
        ref = _ic03_fit(make, reference)
        assert 2 in list(res.time_periods)
        assert res.n_clusters == ref.n_clusters == 7
        assert res.df_inference == ref.df_inference
        assert 99 not in set(units.values) | set(units.spare_values)

    def test_unconvertible_time_label_on_a_dropped_row_raises(self):
        # The time column is converted on the full input, before the drop, so a
        # label that cannot be converted is reported even when only a unit with
        # no observed outcome carries it.
        df = _ic03_panel()
        df["time"] = df["time"].astype(object)
        ghost = df.loc[df.unit == df.unit.iloc[0]].copy()
        ghost["unit"] = df.unit.max() + 1
        ghost["outcome"] = np.nan
        ghost.iloc[0, ghost.columns.get_loc("time")] = "bad-period"
        bad = pd.concat([df, ghost], ignore_index=True)
        with pytest.raises(TypeError, match=r"label column 'time'.*IC-13"):
            _ic03_fit(lambda: _CS(), bad)


class TestIC03Guards:
    """Public operations that refused a panel only for its unobserved units."""

    @staticmethod
    def _missing_unit():
        df = _ic03_panel()
        df.loc[df.unit == df.loc[df.first_treat > 0, "unit"].iloc[0], "outcome"] = np.nan
        return df

    def test_attgt_weights_balance_guard_passes(self):
        # Refused on 5052f4ba: "attgt_weights requires a balanced panel".
        res = _ic03_fit(lambda: _CS(base_period="universal"), self._missing_unit())
        out = diff_diff.attgt_weights(res)
        assert out is not None

    def test_total_aggregation_with_bare_cluster_runs(self):
        # Refused on 5052f4ba: the treated-mass guard of aggregate("total").
        df = self._missing_unit()
        res = _ic03_fit(lambda: _CS(cluster="cl"), df)
        ref = _ic03_fit(lambda: _CS(cluster="cl"), df[df.outcome.notna()])
        got, want = res.aggregate("total"), ref.aggregate("total")
        np.testing.assert_allclose([got.att[0], got.se[0]], [want.att[0], want.se[0]], rtol=1e-12)


class TestIC03Helper:
    def test_none_when_nothing_drops(self):
        df = _ic03_panel()
        assert _input_boundary.observed_rows(df, owner="Est", outcome="outcome") is None
        assert (
            _input_boundary.observed_rows(df, owner="Est", outcome="outcome", unit="unit") is None
        )

    def test_nothing_observed_raises(self):
        df = _ic03_panel().assign(outcome=np.nan)
        with pytest.raises(ValueError, match="Est: outcome column 'outcome' has no observed"):
            _input_boundary.observed_rows(df, owner="Est", outcome="outcome", unit="unit")

    def test_unit_rule_and_row_rule(self):
        df = pd.DataFrame({"u": [1, 1, 2, 2, np.nan], "y": [1.0, np.nan, np.nan, np.nan, np.nan]})
        df.loc[4, "y"] = np.nan
        keep = _input_boundary.observed_rows(df, owner="Est", outcome="y", unit="u")
        # Unit 1 is partly observed (kept), unit 2 has none (dropped), a missing
        # unit ID is kept for the estimator's own check.
        assert keep.tolist() == [True, True, False, False, True]
        rows = _input_boundary.observed_rows(df, owner="Est", outcome="y")
        assert rows.tolist() == [True, False, False, False, False]

    def test_absent_columns_give_none(self):
        df = pd.DataFrame({"y": [1.0, np.nan]})
        assert _input_boundary.observed_rows(df, owner="Est", outcome="nope") is None
        assert _input_boundary.observed_rows(df, owner="Est", outcome="y", unit="nope") is None
        assert _input_boundary.observed_rows([1.0], owner="Est", outcome="y") is None

    def test_categorical_units_lose_unused_categories(self):
        df = _ic03_panel()
        df.loc[df.unit == 0, "outcome"] = np.nan
        df["unit"] = df["unit"].astype("category")
        keep = _input_boundary.observed_rows(df, owner="Est", outcome="outcome", unit="unit")
        out = _input_boundary.take_rows(df, keep, "unit")
        assert 0 not in out["unit"].cat.categories
        assert len(out) == len(df) - (df.unit == 0).sum()
        assert out.index.equals(df.index[keep])


# IC-03 under a survey design: units (rows, with panel=False) with no observed
# outcome stay in the design with zero weight, outside the estimation domain.
_IC03S_MISSING = 7  # cohort 4; the first unit of its PSU (3 = {5, 7}) is unit 5


def _ic03s_panel(missing=(_IC03S_MISSING,), panel=True):
    df = _staggered_panel()
    rng = np.random.default_rng(3)
    u = df["unit"].to_numpy()
    df["w"] = rng.uniform(0.5, 2, df["unit"].nunique())[u]
    df["stratum"] = u % 2
    df["psu"] = u // 4 * 2 + u % 2
    psus = sorted(df["psu"].unique())
    for j, p in enumerate(psus):
        df[f"r{j}"] = np.where(df["psu"] == p, 0.0, df["w"] * len(psus) / (len(psus) - 1))
    df.loc[df["unit"].isin(missing), "outcome"] = np.nan
    if not panel:
        df["unit"] = np.arange(len(df))
    return df


def _ic03s_design(kind, df):
    reps = sorted(c for c in df.columns if c.startswith("r") and c[1:].isdigit())
    return {
        "strata_psu": lambda: diff_diff.SurveyDesign(weights="w", strata="stratum", psu="psu"),
        "psu_only": lambda: diff_diff.SurveyDesign(psu="psu"),
        "weights_only": lambda: diff_diff.SurveyDesign(weights="w"),
        "jk1": lambda: diff_diff.SurveyDesign(
            weights="w", replicate_weights=reps, replicate_method="JK1"
        ),
    }[kind]()


def _ic03s_make(name, panel, **kw):
    if name == "CS":
        return _CS(panel=panel, **kw), {}
    return (
        diff_diff.DMLDiD(seed=0, n_folds=2, panel=panel, **kw),
        dict(covariates=["x1", "x2"]),
    )


def _ic03s_fit(name, df, design, panel=True, record=False, **kw):
    est, fit_kw = _ic03s_make(name, panel, **kw)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = est.fit(df, **_IC03_KW, survey_design=design, **fit_kw)
    return (res, [str(w.message) for w in rec]) if record else res


def _ic03s_assert_same(res, ref, rtol=1e-10, aggregates=True, se_rtol=None):
    se_rtol = rtol if se_rtol is None else se_rtol
    np.testing.assert_allclose(res.att, ref.att, rtol=rtol)
    np.testing.assert_allclose(res.se, ref.se, rtol=se_rtol)
    assert res.group_time_effects.keys() == ref.group_time_effects.keys()
    for k, v in res.group_time_effects.items():
        np.testing.assert_allclose(v["effect"], ref.group_time_effects[k]["effect"], rtol=rtol)
        np.testing.assert_allclose(v["se"], ref.group_time_effects[k]["se"], rtol=se_rtol)
    if aggregates:
        for level in ("event_study", "group"):
            a, b = res.aggregate(level), ref.aggregate(level)
            np.testing.assert_allclose(a.att, b.att, rtol=rtol)
            np.testing.assert_allclose(a.se, b.se, rtol=se_rtol)


def _ic03s_absent(df):
    return df[df["outcome"].notna()].reset_index(drop=True)


class TestIC03Survey:
    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    @pytest.mark.parametrize("kind", ["strata_psu", "psu_only", "jk1"])
    def test_equals_the_fit_without_those_rows(self, name, panel, kind):
        # Every PSU, period and cohort keeps an observed unit, and the unobserved
        # unit is not the first of its PSU: the zero-weight fit equals the fit
        # with those rows absent, including the survey df.
        df = _ic03s_panel(panel=panel)
        res, texts = _ic03s_fit(name, df, _ic03s_design(kind, df), panel, record=True)
        ref = _ic03s_fit(name, _ic03s_absent(df), _ic03s_design(kind, df), panel)
        _ic03s_assert_same(res, ref)
        assert res.survey_metadata.df_survey == ref.survey_metadata.df_survey
        assert res.n_obs == ref.n_obs == int(df["outcome"].notna().sum())
        assert (res.n_treated_units, res.n_control_units) == (
            ref.n_treated_units,
            ref.n_control_units,
        )
        assert any("stay in the design with zero weight" in t for t in texts)
        assert not any("may be wrong" in t for t in texts)
        assert not any("a missing outcome is not estimated" in t for t in texts)
        assert not any("excluded from" in t for t in texts)

    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_cs_methods_with_covariates(self, method, panel):
        df = _ic03s_panel(panel=panel)
        kw = dict(estimation_method=method)
        design = _ic03s_design("strata_psu", df)
        est = lambda: _CS(panel=panel, **kw)  # noqa: E731
        res = _ic03_fit(est, df, covariates=["x1", "x2"], survey_design=design)
        ref = _ic03_fit(est, _ic03s_absent(df), covariates=["x1", "x2"], survey_design=design)
        _ic03s_assert_same(res, ref)

    @pytest.mark.parametrize("panel", [True, False])
    def test_cs_bootstrap(self, panel):
        df = _ic03s_panel(panel=panel)
        design = _ic03s_design("strata_psu", df)
        res = _ic03s_fit("CS", df, design, panel, n_bootstrap=49, seed=5)
        ref = _ic03s_fit("CS", _ic03s_absent(df), design, panel, n_bootstrap=49, seed=5)
        _ic03s_assert_same(res, ref, aggregates=False)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_weights_only_design(self, name, panel):
        # Without a PSU column each unit (row) is its own PSU: the unobserved
        # ones stay in the survey df, while ATT, SE and cells are unchanged.
        df = _ic03s_panel(panel=panel)
        res = _ic03s_fit(name, df, _ic03s_design("weights_only", df), panel)
        ref = _ic03s_fit(name, _ic03s_absent(df), _ic03s_design("weights_only", df), panel)
        _ic03s_assert_same(res, ref)
        n_gone = 1 if panel else int(df["outcome"].isna().sum())
        assert res.survey_metadata.df_survey == ref.survey_metadata.df_survey + n_gone

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_a_psu_of_unobserved_units_stays_in_the_design(self, name, panel):
        # Units 5 and 7 are all of PSU 3. Dropping their rows would delete the
        # PSU; with zero weight it stays in n_psu and the survey df.
        df = _ic03s_panel(missing=(5, 7), panel=panel)
        design = _ic03s_design("strata_psu", df)
        res = _ic03s_fit(name, df, design, panel)
        ref = _ic03s_fit(name, _ic03s_absent(df), design, panel)
        full = df.assign(outcome=df["outcome"].fillna(0.0))
        full_fit = _ic03s_fit(name, full, design, panel)
        assert res.survey_metadata.n_psu == full_fit.survey_metadata.n_psu
        assert res.survey_metadata.n_psu == ref.survey_metadata.n_psu + 1
        assert res.survey_metadata.df_survey == full_fit.survey_metadata.df_survey
        if name == "CS":
            # Independent oracle: an explicit subpopulation fit with those
            # outcomes filled (no missing outcome reaches the new path).
            sub_design, sub = design.subpopulation(full, df["outcome"].notna().to_numpy())
            if panel:
                keep_units = df.groupby("unit")["outcome"].transform(lambda s: s.notna().any())
                sub_design, sub = design.subpopulation(full, keep_units.to_numpy())
            oracle = _ic03s_fit("CS", sub, sub_design, panel)
            np.testing.assert_allclose([res.att, res.se], [oracle.att, oracle.se], rtol=1e-10)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_nothing_about_an_unobserved_unit_but_its_design_matters(self, name, panel):
        df = _ic03s_panel(panel=panel)
        gone = df["outcome"].isna()
        base = _ic03s_fit(name, df, _ic03s_design("strata_psu", df), panel)
        moved = df.copy()
        moved.loc[gone, "w"] *= 5
        moved.loc[gone, ["x1", "x2"]] += 3.0
        res = _ic03s_fit(name, moved, _ic03s_design("strata_psu", moved), panel)
        np.testing.assert_allclose([res.att, res.se], [base.att, base.se], rtol=1e-10)
        base_jk = _ic03s_fit(name, df, _ic03s_design("jk1", df), panel)
        moved_jk = df.copy()
        moved_jk.loc[gone, "r0"] = moved_jk.loc[gone, "r0"] * 5 + 1
        res_jk = _ic03s_fit(name, moved_jk, _ic03s_design("jk1", moved_jk), panel)
        np.testing.assert_allclose([res_jk.att, res_jk.se], [base_jk.att, base_jk.se], rtol=1e-10)

    @pytest.mark.parametrize("method", ["ipw", "dr", "reg"])
    def test_cs_panel_false_extreme_covariates_on_an_unobserved_row(self, method):
        # Binary covariates; the untreated change is x1 + x2 and treatment adds 1.
        # Covariates of 1e10 on one unobserved row used to reach the propensity
        # fit's full-matrix rank check, drop a covariate and move the ipw ATT to
        # 7/6. Zero-weight rows are read as 0.
        rows = []
        for t in (1, 2):
            for (a, b), n_treated in {(0, 0): 100, (0, 1): 200, (1, 0): 200, (1, 1): 400}.items():
                for g, n in ((0, 100), (2, n_treated)):
                    y = (a + b + (g == 2)) * (t == 2)
                    rows += [dict(time=t, first_treat=g, x1=a, x2=b, outcome=y)] * n
        df = pd.DataFrame(rows, dtype=float)
        df["psu"] = np.arange(len(df)) % 10
        # PSU effects that average 0 in every cell: the ATT stays 1, the SE is not 0.
        noisy = (df["first_treat"] == 0) & (df["time"] == 2)
        df.loc[noisy, "outcome"] += (df.loc[noisy, "psu"] - 4.5) / 10
        extra = df.iloc[[5]].assign(x1=1e10, x2=1e10, outcome=np.nan)
        fits = []
        for frame in (df, pd.concat([df, extra], ignore_index=True)):
            frame = frame.assign(unit=np.arange(len(frame)), w=1.0)
            fits.append(
                _CS(panel=False, estimation_method=method, rank_deficient_action="error").fit(
                    frame,
                    outcome="outcome",
                    unit="unit",
                    time="time",
                    first_treat="first_treat",
                    covariates=["x1", "x2"],
                    survey_design=diff_diff.SurveyDesign(weights="w", psu="psu"),
                )
            )
        ref, res = fits
        np.testing.assert_allclose(res.att, 1.0, rtol=1e-10)
        assert ref.se > 0.01
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-10)
        assert res.survey_metadata.df_survey == ref.survey_metadata.df_survey

    @pytest.mark.parametrize("method", ["ipw", "dr"])
    @pytest.mark.parametrize("level", [10.0, 20.0])
    def test_cs_panel_false_propensity_warnings_count_in_domain_rows(self, method, level):
        # In-domain covariates of `level` and `level + 1` give scores of 0.5 and
        # 2/3; the unobserved copies of those rows are read as 0 and score near 0
        # (the trimming bound at 10, the near-separation bound at 20). They
        # carry no weight, so neither warning counts them.
        rows = []
        for t in (1, 2):
            for x, n_treated in ((level, 50), (level + 1, 100)):
                for g, n in ((0, 50), (2, n_treated)):
                    y = (x / level + (g == 2)) * (t == 2)
                    rows += [dict(time=t, first_treat=g, x1=x, outcome=y)] * n
        df = pd.DataFrame(rows, dtype=float)
        # Noise gives a nonzero SE to compare; the scores do not depend on it.
        df["outcome"] += np.random.default_rng(0).normal(size=len(df))
        df["psu"] = np.arange(len(df)) % 10
        fits, texts = [], []
        for frame in (df, pd.concat([df, df.assign(outcome=np.nan)], ignore_index=True)):
            frame = frame.assign(unit=np.arange(len(frame)), w=1.0)
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                fits.append(
                    _CS(panel=False, estimation_method=method).fit(
                        frame,
                        outcome="outcome",
                        unit="unit",
                        time="time",
                        first_treat="first_treat",
                        covariates=["x1"],
                        survey_design=diff_diff.SurveyDesign(weights="w", psu="psu"),
                    )
                )
            texts.append([str(w.message) for w in rec])
        ref, res = fits
        assert not any("will be trimmed" in t or "Near-separation" in t for t in texts[1])
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-10)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize(
        "column, value, kind, match",
        [
            ("w", np.nan, "strata_psu", "Weights contain NaN values"),
            ("w", -1.0, "strata_psu", "Weights must be non-negative"),
            ("r0", np.nan, "jk1", "Replicate weights contain NaN values"),
        ],
    )
    def test_invalid_values_on_an_unobserved_unit_are_still_refused(
        self, name, column, value, kind, match
    ):
        df = _ic03s_panel()
        df.loc[df["outcome"].isna(), column] = value
        with pytest.raises(ValueError, match=match):
            _ic03s_fit(name, df, _ic03s_design(kind, df))

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    def test_malformed_combined_weights_on_an_unobserved_unit_is_refused(self, name):
        df = _ic03s_panel()
        df.loc[df["outcome"].isna(), "w"] = 0.0
        df.loc[df["outcome"].isna(), "r0"] = 1.0
        with pytest.raises(ValueError, match="Malformed combined_weights=True design"):
            _ic03s_fit(name, df, _ic03s_design("jk1", df))

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    def test_weights_varying_within_an_unobserved_unit_are_refused(self, name):
        df = _ic03s_panel()
        rows = df.index[df["outcome"].isna()]
        df.loc[rows[0], "w"] = df.loc[rows[0], "w"] + 1.0
        with pytest.raises(ValueError, match="varies within units"):
            _ic03s_fit(name, df, _ic03s_design("strata_psu", df))

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    def test_a_user_column_named_like_the_internal_one(self, name):
        df = _ic03s_panel()
        design = _ic03s_design("strata_psu", df)
        res = _ic03s_fit(name, df, design)
        renamed = df.rename(columns={"outcome": "_ic03_weight"})
        est, fit_kw = _ic03s_make(name, True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = est.fit(
                renamed,
                **{**_IC03_KW, "outcome": "_ic03_weight"},
                survey_design=design,
                **fit_kw,
            )
        np.testing.assert_allclose([out.att, out.se], [res.att, res.se], rtol=1e-10)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("role", ["cluster", "covariate"])
    def test_an_absent_column_named_like_the_internal_one_is_refused(self, name, role):
        # The zeroed weights go to a fresh column that avoids every column the
        # fit asks for, so a requested column the frame lacks stays missing.
        df = _ic03s_panel()
        design = _ic03s_design("weights_only", df)
        ctor = dict(cluster="_ic03_weight") if role == "cluster" else {}
        est, fit_kw = _ic03s_make(name, True, **ctor)
        if role == "covariate":
            fit_kw = dict(covariates=["x1", "_ic03_weight"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises((ValueError, KeyError), match="_ic03_weight"):
                est.fit(df, **_IC03_KW, survey_design=design, **fit_kw)

    @pytest.mark.parametrize(
        "kind, absent", [("weights_only", "_ic03_weight"), ("jk1", "_ic03_rep_0")]
    )
    @pytest.mark.parametrize("wrap", [list, iter, pd.Index, np.array, collections.UserList])
    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    def test_absent_covariate_named_like_an_internal_one(self, kind, absent, wrap, name):
        # The covariate names are read once, whatever container holds them.
        df = _ic03s_panel()
        est, _ = _ic03s_make(name, True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises((ValueError, KeyError), match=absent):
                est.fit(
                    df,
                    **_IC03_KW,
                    covariates=wrap(["x1", absent]),
                    survey_design=_ic03s_design(kind, df),
                )

    @pytest.mark.parametrize("explicit", [False, True])
    def test_cs_panel_false_object_covariate_missing_on_zero_weight_rows(self, explicit):
        # Real numbers on the in-domain rows, pd.NA on the zero-weight rows (the
        # unobserved rows, or a user's own subpopulation exclusion).
        df = _ic03s_panel(missing=() if explicit else (_IC03S_MISSING,), panel=False)
        design = _ic03s_design("strata_psu", df)
        if explicit:
            out = np.asarray(df.index % 9 == 0)
            design, df = design.subpopulation(df, ~out)
        else:
            out = df["outcome"].isna().to_numpy()
        holes = df.copy()
        holes["x1"] = holes["x1"].astype(object)
        holes.loc[out, "x1"] = pd.NA
        filled = df.copy()
        filled.loc[out, "x1"] = 0.0
        est = lambda: _CS(panel=False)  # noqa: E731
        res = _ic03_fit(est, holes, covariates=["x1", "x2"], survey_design=design)
        ref = _ic03_fit(est, filled, covariates=["x1", "x2"], survey_design=design)
        _ic03s_assert_same(res, ref)

    def test_cs_panel_false_nullable_covariate_missing_on_unobserved_rows(self):
        df = _ic03s_panel(panel=False)
        df["x1"] = df["x1"].astype("Float64")
        df.loc[df["outcome"].isna(), "x1"] = pd.NA
        design = _ic03s_design("strata_psu", df)
        est = lambda: _CS(panel=False)  # noqa: E731
        res = _ic03_fit(est, df, covariates=["x1", "x2"], survey_design=design)
        ref = _ic03_fit(est, _ic03s_absent(df), covariates=["x1", "x2"], survey_design=design)
        _ic03s_assert_same(res, ref)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    def test_a_replicate_column_that_is_also_the_time_column(self, name):
        # The zeroed replicate weights go to fresh columns; the time column the
        # fit reads is left alone.
        df = _ic03s_panel(panel=False)
        df["time_copy"] = df["time"]
        reps = [f"r{j}" for j in range(5)]
        as_time = diff_diff.SurveyDesign(
            weights="w", replicate_weights=reps + ["time"], replicate_method="JK1"
        )
        as_copy = diff_diff.SurveyDesign(
            weights="w", replicate_weights=reps + ["time_copy"], replicate_method="JK1"
        )
        res = _ic03s_fit(name, df, as_time, panel=False)
        ref = _ic03s_fit(name, df, as_copy, panel=False)
        _ic03s_assert_same(res, ref, aggregates=False)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    def test_replicate_columns_named_by_an_index(self, name):
        # SurveyDesign accepts any sequence of replicate column names, e.g.
        # ``df.filter(...).columns``; the caller's frame is left unchanged.
        df = _ic03s_panel()
        before = df.copy()
        reps = sorted(c for c in df.columns if c.startswith("r") and c[1:].isdigit())
        as_index = diff_diff.SurveyDesign(
            weights="w", replicate_weights=pd.Index(reps), replicate_method="JK1"
        )
        res = _ic03s_fit(name, df, as_index)
        ref = _ic03s_fit(name, df, _ic03s_design("jk1", df))
        _ic03s_assert_same(res, ref, aggregates=False)
        pd.testing.assert_frame_equal(df, before)

    def test_dmldid_generator_covariates(self):
        df = _ic03s_panel()
        design = _ic03s_design("strata_psu", df)
        est = diff_diff.DMLDiD(seed=0, n_folds=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = est.fit(
                df, **_IC03_KW, covariates=(c for c in ["x1", "x2"]), survey_design=design
            )
        ref = _ic03s_fit("DMLDiD", df, design)
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-10)

    def test_cs_panel_false_missing_covariates_on_unobserved_rows(self):
        df = _ic03s_panel(panel=False)
        df.loc[df["outcome"].isna(), "x1"] = np.nan
        design = _ic03s_design("strata_psu", df)
        est = lambda: _CS(panel=False)  # noqa: E731
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res = est().fit(df, **_IC03_KW, covariates=["x1", "x2"], survey_design=design)
        assert not any("Falling back to unconditional" in str(w.message) for w in rec)
        ref = _ic03_fit(est, _ic03s_absent(df), covariates=["x1", "x2"], survey_design=design)
        _ic03s_assert_same(res, ref)

    def test_cs_panel_false_user_subpopulation_with_missing_values_outside(self):
        # A user's own subpopulation design: missing values on its zero-weight
        # rows no longer leave cells unestimated or force the fallback.
        df = _ic03s_panel(missing=(), panel=False)
        inside = np.asarray(df.index % 9 != 0)
        design = _ic03s_design("strata_psu", df)
        sub_design, filled = design.subpopulation(df, inside)
        holes = filled.copy()
        holes.loc[~inside, ["outcome", "x1"]] = np.nan
        est = lambda: _CS(panel=False)  # noqa: E731
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res = est().fit(holes, **_IC03_KW, covariates=["x1", "x2"], survey_design=sub_design)
        assert not any("Falling back to unconditional" in str(w.message) for w in rec)
        assert not any(v["skip_reason"] for v in res.group_time_effects.values())
        ref = _ic03_fit(est, filled, covariates=["x1", "x2"], survey_design=sub_design)
        _ic03s_assert_same(res, ref)
        # Counts on a subpopulation fit without missing outcomes are unchanged:
        # the excluded rows still count (only unobserved units leave the counts).
        assert ref.n_treated_units + ref.n_control_units == int(
            (filled["first_treat"] > 0).sum() + (filled["first_treat"] == 0).sum()
        )
        assert res.n_treated_units + res.n_control_units == int(inside.sum())

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_counts_match_the_fit_without_a_survey_design(self, name, panel):
        df = _ic03s_panel(panel=panel)
        res = _ic03s_fit(name, df, _ic03s_design("strata_psu", df), panel)
        ref = _ic03s_fit(name, df, None, panel)
        assert (res.n_treated_units, res.n_control_units) == (
            ref.n_treated_units,
            ref.n_control_units,
        )
        assert res.n_obs == ref.n_obs

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_no_observed_never_treated_unit_is_refused(self, name, panel):
        df = _ic03s_panel(panel=panel)
        df.loc[df["first_treat"] == 0, "outcome"] = np.nan
        with pytest.raises(ValueError, match=r"No never-treated units found.*IC-03"):
            _ic03s_fit(name, df, _ic03s_design("strata_psu", df), panel)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_not_yet_treated_needs_two_observed_cohorts(self, name, panel):
        df = _ic03s_panel(missing=(), panel=panel)
        df = df[df["first_treat"] > 0].reset_index(drop=True)
        df.loc[df["first_treat"] == 6, "outcome"] = np.nan
        with pytest.raises(ValueError, match="at least 2 treatment cohorts"):
            _ic03s_fit(
                name,
                df,
                _ic03s_design("strata_psu", df),
                panel,
                control_group="not_yet_treated",
            )


class TestIC03UniversalEmptyBase:
    """A universal base period with no observed outcome is refused.

    Periods 1, 3, ..., 8 (no period 2), cohorts 3 and 7 and never-treated units;
    every outcome at period 1 is missing. Cohort 3's universal base is period 1,
    so none of its effects can be measured. Before the refusal, its
    normalization cell (ATT = 0 at the base) entered the event study at e = -2
    with the cohort's full weight, halving cohort 7's estimate there.
    """

    @staticmethod
    def _gapped(panel=True, empty_base=True):
        rng = np.random.default_rng(0)
        rows = []
        for u in range(120):
            g = [0, 3, 7][u % 3]
            x1, x2 = rng.normal(), rng.normal()
            for t in (1, 3, 4, 5, 6, 7, 8):
                y = 0.3 * t + (1.0 if g and t >= g else 0.0) + 0.5 * x1 + rng.normal(0, 0.3)
                rows.append((u, t, g, y, x1, x2))
        df = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "outcome", "x1", "x2"])
        if empty_base:
            df.loc[df.time == 1, "outcome"] = np.nan
        if not panel:
            df["unit"] = np.arange(len(df))
        df["w"] = 1.0 + (df["unit"] % 3)
        return df

    @staticmethod
    def _make(name, panel, base_period="universal", **extra):
        if name == "CS":
            return (lambda: _CS(panel=panel, base_period=base_period, **extra)), {}
        return (
            lambda: diff_diff.DMLDiD(
                seed=0, n_folds=2, panel=panel, base_period=base_period, **extra
            ),
            dict(covariates=["x1", "x2"]),
        )

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_empty_universal_base_raises(self, name, panel):
        make, kw = self._make(name, panel)
        with pytest.raises(ValueError, match=r"cohort 3 \(base period 1\) has no observed"):
            _ic03_fit(make, self._gapped(panel), **kw)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    def test_empty_universal_base_raises_with_a_survey_design(self, name):
        make, kw = self._make(name, True)
        design = diff_diff.SurveyDesign(weights="w")
        with pytest.raises(ValueError, match="has no observed outcome with a positive survey"):
            _ic03_fit(make, self._gapped(), survey_design=design, **kw)

    @staticmethod
    def _domain(df, keep, panel):
        """A subpopulation design (weights, strata, PSUs) keeping ``keep``."""
        df = df.assign(stratum=df.unit % 2, psu=df.unit // 4 * 2 + df.unit % 2)
        if not panel:
            df["unit"] = np.arange(len(df))
        design = diff_diff.SurveyDesign(weights="w", strata="stratum", psu="psu")
        return design.subpopulation(df, keep.to_numpy())

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_survey_domain_without_the_empty_base_cohort_fits(self, name, panel):
        # Cohort 3's base (period 1) has no observed outcome, but the domain
        # excludes cohort 3: it has no mass and nothing to refuse.
        # Its cells are not estimated, but it is outside the domain, so no
        # reference-cell warning is issued for it either.
        df = self._gapped()
        design, data = self._domain(df, df.first_treat != 3, panel)
        make, kw = self._make(name, panel)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = make().fit(data, **_IC03_KW, survey_design=design, **kw)
        assert np.isfinite(res.att)
        assert np.isfinite(res.group_time_effects[(7, 7)]["effect"])
        assert (3, 1) not in res.group_time_effects
        assert not [w for w in caught if _LEFT_OUT in str(w.message)]

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_survey_base_observed_only_outside_the_domain_raises(self, name, panel):
        # Period 1 is observed only on never-treated units the domain excludes,
        # so in-domain cohort 3 has no positive-weight outcome at its base.
        df = self._gapped()
        outside = (df.first_treat == 0) & (df.unit < 12)
        df.loc[outside & (df.time == 1), "outcome"] = 1.0
        design, data = self._domain(df, ~outside, panel)
        make, kw = self._make(name, panel)
        with pytest.raises(
            ValueError,
            match=r"cohort 3 \(base period 1\) has no observed outcome with a positive survey",
        ):
            _ic03_fit(make, data, survey_design=design, **kw)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_cohort_unobserved_at_its_own_base_raises(self, name, panel):
        # Period 1 is observed for every other cohort; only cohort 3's own units
        # have no observed outcome there. The check is per cohort: its
        # normalization cell would still dilute cohort 7's cell at e = -2.
        df = self._gapped(panel, empty_base=False)
        df.loc[(df.first_treat == 3) & (df.time == 1), "outcome"] = np.nan
        make, kw = self._make(name, panel)
        with pytest.raises(
            ValueError,
            match=r"cohort 3 \(base period 1\) has no observed outcome among the cohort's units",
        ):
            _ic03_fit(make, df, **kw)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_cohort_base_observed_only_outside_the_domain_raises(self, name, panel):
        # Cohort 3's period-1 outcomes are observed only on cohort-3 units the
        # domain excludes, while the other cohorts are observed at period 1
        # with positive weight: the pair rule reads the weights.
        df = self._gapped(empty_base=False)
        cohort3_base = (df.first_treat == 3) & (df.time == 1)
        outside = (df.first_treat == 3) & (df.unit < 12)
        df.loc[cohort3_base & ~outside, "outcome"] = np.nan
        design, data = self._domain(df, ~outside, panel)
        make, kw = self._make(name, panel)
        with pytest.raises(
            ValueError,
            match=(
                r"cohort 3 \(base period 1\) has no observed outcome with a positive "
                r"survey weight among the cohort's units"
            ),
        ):
            _ic03_fit(make, data, survey_design=design, **kw)

    @pytest.mark.parametrize(
        "name, panel, extra",
        [
            ("CS", True, {}),
            ("CS", False, {}),
            ("CS", True, {"allow_unbalanced_panel": True}),
            ("DMLDiD", False, {}),
        ],
    )
    def test_cohort_without_rows_at_its_base_raises(self, name, panel, extra):
        # No missing value anywhere: cohort 3 simply has no rows at its base.
        # That includes the allow_unbalanced_panel route, whose grid comes from
        # the observed rows (period 1 stays: other cohorts are observed there).
        df = self._gapped(panel, empty_base=False)
        df = df[~((df.first_treat == 3) & (df.time == 1))].reset_index(drop=True)
        make, kw = self._make(name, panel, **extra)
        with pytest.raises(
            ValueError,
            match=r"cohort 3 \(base period 1\) has no observed outcome among the cohort's units",
        ):
            _ic03_fit(make, df, **kw)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    def test_not_yet_treated_without_never_treated_units_fits(self, name):
        # The last cohort has no comparison group at any period, by design; the
        # check is on the cohort's own units, so the fit goes ahead.
        # None of cohort 7's cells is estimated, so its reference (7, 6), the
        # only cell at e = -1, is left out with a warning.
        df = self._gapped(empty_base=False)
        df = df[df.first_treat > 0].reset_index(drop=True)
        make, kw = self._make(name, True, control_group="not_yet_treated")
        with pytest.warns(UserWarning, match=_LEFT_OUT_RE) as rec:
            res = make().fit(df, **_IC03_KW, **kw)
        assert np.isfinite(res.att)
        assert np.isfinite(res.group_time_effects[(3, 3)]["effect"])
        assert (7, 6) not in res.group_time_effects
        left_out = [str(w.message) for w in rec if _LEFT_OUT in str(w.message)]
        assert len(left_out) == 1 and "cohort(s) 7 could" in left_out[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = res.aggregate("event_study")
        assert -1 not in list(es.to_dataframe()["event_time"])

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    @pytest.mark.parametrize("mode", ["missing", "absent"])
    def test_comparison_unobserved_at_base_leaves_the_reference_out(self, name, panel, mode):
        # Cohort 3's own units are observed at its base (period 1), but no
        # never-treated unit is, so none of its cells is estimated. Its zero
        # reference (3, 1) would sit at e = -2 with cohort 7's (7, 5) and pull
        # it toward zero; it is left out with a warning.
        df = self._gapped(panel, empty_base=False)
        base_ctrl = (df.first_treat == 0) & (df.time == 1)
        if mode == "missing":
            df.loc[base_ctrl, "outcome"] = np.nan
        else:
            df = df[~base_ctrl].reset_index(drop=True)
        make, kw = self._make(name, panel)
        with pytest.warns(UserWarning, match=_LEFT_OUT_RE) as rec:
            res = make().fit(df, **_IC03_KW, **kw)
        gt = res.group_time_effects
        assert (3, 1) not in gt
        assert not any(np.isfinite(c["effect"]) for (g, _t), c in gt.items() if g == 3)
        left_out = [str(w.message) for w in rec if _LEFT_OUT in str(w.message)]
        assert len(left_out) == 1 and "cohort(s) 3 could" in left_out[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = res.aggregate("event_study")
        frame = es.to_dataframe().set_index("event_time")
        assert frame.loc[-2, "att"] == pytest.approx(gt[(7, 5)]["effect"], rel=1e-12)
        assert res.reference_event_times == es.reference_event_times == (-1,)

    def test_comparison_observed_at_base_only_outside_the_domain_leaves_the_reference_out(
        self,
    ):
        # In-domain never-treated units have no observed outcome at period 1;
        # the never-treated units observed there are outside the domain.
        df = self._gapped(empty_base=False)
        never = df.first_treat == 0
        outside = never & (df.unit < 30)
        df.loc[never & ~outside & (df.time == 1), "outcome"] = np.nan
        design, data = self._domain(df, ~outside, True)
        make, kw = self._make("CS", True)
        with pytest.warns(UserWarning, match=_LEFT_OUT_RE) as rec:
            res = make().fit(data, **_IC03_KW, survey_design=design, **kw)
        assert (3, 1) not in res.group_time_effects
        assert np.isfinite(res.group_time_effects[(7, 5)]["effect"])
        left_out = [str(w.message) for w in rec if _LEFT_OUT in str(w.message)]
        assert len(left_out) == 1 and "cohort(s) 3 could" in left_out[0]

    def test_empty_universal_base_raises_with_the_bootstrap(self):
        make, kw = self._make("CS", True, n_bootstrap=49, seed=0)
        with pytest.raises(ValueError, match="has no observed outcome"):
            _ic03_fit(make, self._gapped(), **kw)

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    @pytest.mark.parametrize("panel", [True, False])
    def test_varying_base_fits_and_leaves_the_cells_unestimated(self, name, panel):
        make, kw = self._make(name, panel, base_period="varying")
        res = _ic03_fit(make, self._gapped(panel), **kw)
        assert 1 in list(res.time_periods)
        # Cohort 3's first post cell needs period 1 as its base.
        assert np.isnan(res.group_time_effects[(3, 3)]["effect"])
        assert np.isfinite(res.group_time_effects[(7, 7)]["effect"])

    @pytest.mark.parametrize("name", ["CS", "DMLDiD"])
    def test_observed_universal_base_fits(self, name):
        make, kw = self._make(name, True)
        res = _ic03_fit(make, self._gapped(empty_base=False), **kw)
        assert np.isfinite(res.att)
        assert res.group_time_effects[(3, 1)].get("is_reference") is True


# --------------------------------------------------------------------------- #
# IC-07 / IC-10: storage of the unit and time columns
# --------------------------------------------------------------------------- #


def _swapped_ids(column):
    values = column.to_numpy()
    return pd.Series(values.astype(_swapped(values.dtype)), index=column.index)


KEY_STORAGE = {
    "float16": lambda column: column.astype("float16"),
    "swapped": _swapped_ids,
}
_DML_RCS = [v for v in _variants() if v[:2] == ("DMLDiD", "rcs")][0]
KEY_PATHS = ALL_PATHS + [
    pytest.param(
        "DMLDiD",
        "rcs-cluster",
        dict(_DML_RCS[2], cluster="unit"),
        _DML_RCS[3],
        _DML_RCS[4],
        id="DMLDiD-rcs-cluster",
    )
]
UNIT_PATHS = [e for e in KEY_PATHS if "unit" in e.values[4]]
TIME_PATHS = [e for e in KEY_PATHS if "time" in e.values[4]]


@pytest.fixture(scope="module")
def plain_key_results():
    cache = {}

    def get(name, label, ctor, data, kw, key):
        if key not in cache:
            cache[key] = _extract(_fit(name, ctor, data, kw))
        return cache[key]

    return get


def _assert_same_extract(got, expected, where):
    assert expected, f"{where}: the extractor found no numeric output"
    assert got.keys() == expected.keys()
    # SyntheticControl chooses its predictor weights with an iterative optimizer:
    # a last-bit change of the outcome moves its effect by about 1e-8 of its size,
    # and so can the same arrays at another memory alignment (seen on x86 Linux).
    rtol, atol = (1e-6, 1e-5) if where.startswith("SyntheticControl") else (1e-14, 0)
    for key in expected:
        np.testing.assert_allclose(
            got[key], expected[key], rtol=rtol, atol=atol, equal_nan=True, err_msg=key
        )


@pytest.mark.parametrize("storage", sorted(KEY_STORAGE))
@pytest.mark.parametrize("name, label, ctor, data, kw", UNIT_PATHS)
def test_unit_column_storage_does_not_change_results(
    name, label, ctor, data, kw, storage, plain_key_results
):
    """A ``float16`` or other-byte-order unit column gives the plain fit (IC-07).

    pandas cannot group or index ``float16`` or the other byte order; the
    boundary reads these columns into plain storage.
    """
    unit = kw["unit"]
    ids = data[unit]
    assert ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < 2048  # exact in float16
    expected = plain_key_results(name, label, ctor, data, kw, (name, label, "plain"))
    stored = data.assign(**{unit: KEY_STORAGE[storage](ids)})
    _assert_same_extract(_extract(_fit(name, ctor, stored, kw)), expected, f"{name}-{label}")


@pytest.mark.parametrize("name, label, ctor, data, kw", UNIT_PATHS)
def test_sparse_unit_column_is_refused(name, label, ctor, data, kw):
    """A Sparse unit column is refused with a plain error (IC-07).

    A lookup on a Sparse column can return the fill value for a unit missing from
    the lookup, which silently gave LPDiD's never-treated unit 0 a treatment date.
    """
    unit = kw["unit"]
    ids = pd.arrays.SparseArray(data[unit].to_numpy(), fill_value=data[unit].iloc[0])
    with pytest.raises(
        TypeError, match=r"to identify units because it is stored as a pandas Sparse"
    ):
        _fit(name, ctor, data.assign(**{unit: ids}), kw)


@pytest.mark.parametrize("method", ["cd", "ph"])
@pytest.mark.parametrize("clock", ["half-steps", "above-2**53"])
def test_duration_did_sparse_clock_gives_the_dense_fit(method, clock):
    """DurationDiD reads its own spell clock (IC-19 exempt): a Sparse clock, with
    fractional steps or adjacent integers above ``2**53``, gives the dense fit,
    bootstrap included."""
    from diff_diff import DurationDiD

    df = _duration_panel(n=60)
    if clock == "half-steps":
        df["time"] = df["time"] * 0.5
        last_pre = 1.5
    else:
        df["time"] = df["time"].astype(np.int64) + 2**53
        last_pre = 2**53 + 3
    kw = dict(outcome="exited", unit="unit", time="time", treatment="treated")
    kw["last_pre_period"] = last_pre

    def fit(frame):
        return DurationDiD(method=method, n_bootstrap=49, seed=7).fit(frame, **kw)

    sparse = pd.arrays.SparseArray(df["time"].to_numpy(), fill_value=df["time"].iloc[0])
    got, expected = fit(df.assign(time=sparse)), fit(df)
    _assert_same_extract(_extract(got), _extract(expected), f"{method}-{clock}")
    # Labels compared exactly, not through float64 (adjacent integers above 2**53).
    for name in ("periods", "pre_periods", "post_periods"):
        assert [repr(p) for p in getattr(got, name)] == [repr(p) for p in getattr(expected, name)]
    assert list(got.att_by_period) == list(expected.att_by_period)


_SPARSE_UNIT = r"to identify units because it is stored as a pandas Sparse"


def _sparse(column):
    return pd.arrays.SparseArray(column.to_numpy(), fill_value=column.iloc[0])


def test_sparse_unit_that_is_also_the_cohort_column_is_refused():
    """The unit check runs before the label clauses convert a Sparse cohort column."""
    data = diff_diff.generate_staggered_data(n_units=40, n_periods=6, seed=2)
    data = data[data["first_treat"].isin([0, 4])]
    # The same Sparse column named as both the unit and the cohort.
    data = data.assign(both=_sparse(data["unit"]))
    with pytest.raises(TypeError, match=_SPARSE_UNIT):
        diff_diff.WooldridgeDiD().fit(
            data, outcome="outcome", unit="both", time="period", first_treat="both"
        )


def test_did_conley_refuses_a_sparse_unit_column():
    rng = np.random.default_rng(0)
    data = diff_diff.generate_did_data(n_units=30, n_periods=4, seed=5)
    coords = pd.DataFrame(
        {"unit": range(30), "lat": rng.uniform(40, 45, 30), "lon": rng.uniform(-80, -75, 30)}
    )
    data = data.merge(coords, on="unit")
    data = data[data["period"].isin([1, 2])]
    ctor = dict(
        vcov_type="conley",
        conley_coords=("lat", "lon"),
        conley_cutoff_km=2000.0,
        conley_lag_cutoff=1,
    )
    with pytest.raises(TypeError, match=_SPARSE_UNIT):
        diff_diff.DifferenceInDifferences(**ctor).fit(
            data.assign(unit=_sparse(data["unit"])),
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
        )


@pytest.mark.parametrize("method", ["cic", "qdid"])
def test_panel_changes_in_changes_refuses_a_sparse_unit_column(method):
    data = diff_diff.generate_did_data(n_units=40, n_periods=4, seed=4)
    data = data[data["period"].isin([1, 3])]
    est = diff_diff.ChangesInChanges(panel=True, method=method, n_bootstrap=49, seed=7)
    with pytest.raises(TypeError, match=_SPARSE_UNIT):
        est.fit(
            data.assign(unit=_sparse(data["unit"])),
            outcome="outcome",
            treatment="treated",
            time="post",
            unit="unit",
        )


def test_efficient_did_hausman_refuses_a_sparse_unit_column():
    data = diff_diff.generate_staggered_data(n_units=60, n_periods=6, seed=1)
    with pytest.raises(TypeError, match=_SPARSE_UNIT):
        diff_diff.EfficientDiD.hausman_pretest(
            data.assign(unit=_sparse(data["unit"])),
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        )


def test_did_without_conley_ignores_a_sparse_unit_column():
    """DifferenceInDifferences uses ``unit`` only for the Conley sandwich, so a
    Sparse unit column is not refused (and not read) on its other paths."""
    from diff_diff import DifferenceInDifferences

    df = diff_diff.generate_did_data(n_units=40, n_periods=4, seed=3)
    kw = dict(outcome="outcome", treatment="treated", post="post", unit="unit")
    expected = DifferenceInDifferences().fit(df, **kw)
    sparse = pd.arrays.SparseArray(df["unit"].to_numpy(), fill_value=0)
    got = DifferenceInDifferences().fit(df.assign(unit=sparse), **kw)
    assert got.att == expected.att and got.se == expected.se


@pytest.mark.parametrize("name, label, ctor, data, kw", TIME_PATHS)
def test_sparse_time_column_gives_the_dense_fit(name, label, ctor, data, kw, plain_key_results):
    """Only the unit column is refused when Sparse: a Sparse time column gives the
    dense fit, whether or not the fit converts it as a label (IC-07, IC-10)."""
    time = kw["time"]
    if not pd.api.types.is_integer_dtype(data[time]):
        pytest.skip("not an integer time column")
    expected = plain_key_results(name, label, ctor, data, kw, (name, label, "plain"))
    sparse = pd.arrays.SparseArray(data[time].to_numpy(), fill_value=data[time].iloc[0])
    got = _extract(_fit(name, ctor, data.assign(**{time: sparse}), kw))
    _assert_same_extract(got, expected, f"{name}-{label}")


@pytest.mark.parametrize("dtype", ["int64", "float64"])
@pytest.mark.parametrize("name, label, ctor, data, kw", TIME_PATHS)
def test_time_column_in_other_byte_order_gives_the_native_fit(
    name, label, ctor, data, kw, dtype, plain_key_results
):
    """Time labels in the other byte order give the native fit (IC-10)."""
    time = kw["time"]
    if not pd.api.types.is_numeric_dtype(data[time]) or pd.api.types.is_bool_dtype(data[time]):
        pytest.skip("not a numeric time column")
    native = data.assign(**{time: data[time].astype(dtype)})
    expected = plain_key_results(name, label, ctor, native, kw, (name, label, dtype))
    swapped = native.assign(**{time: _swapped_ids(native[time])})
    _assert_same_extract(_extract(_fit(name, ctor, swapped, kw)), expected, f"{name}-{label}")


class TestReadableKeys:
    def test_nothing_to_convert_returns_the_frame(self):
        df = pd.DataFrame({"u": [1, 2], "t": [1.0, 2.0]})
        assert _input_boundary.readable_keys(df, ["u", "t", "absent", ["unhashable"]]) is df

    def test_conversions_keep_values_and_leave_the_input_alone(self):
        df = pd.DataFrame(
            {
                "sparse": pd.arrays.SparseArray([0, 3, 0], fill_value=0),
                "half": np.array([1.5, 2.0, 2048.0], dtype=np.float16),
                "swapped": np.array([3, 1, 2], dtype=_swapped(np.int64)),
                "other": np.array([1, 2, 3], dtype=_swapped(np.int64)),
            }
        )
        out = _input_boundary.readable_keys(df, ["sparse", "half", "swapped", "half"])
        assert isinstance(out["sparse"].dtype, pd.SparseDtype)  # passed on as it is
        assert out["half"].dtype == np.float64
        assert out["half"].tolist() == [1.5, 2.0, 2048.0]
        assert out["swapped"].dtype.isnative and out["swapped"].tolist() == [3, 1, 2]
        assert not out["other"].dtype.isnative  # not named: unchanged
        assert isinstance(df["sparse"].dtype, pd.SparseDtype)
        assert df["half"].dtype == np.float16 and not df["swapped"].dtype.isnative

    def test_a_sparse_key_is_refused_with_the_owner_and_column(self):
        df = pd.DataFrame({"u": pd.arrays.SparseArray([0, 3, 0], fill_value=0), "t": [1, 2, 3]})
        with pytest.raises(
            TypeError, match=r"^Owner cannot use column 'u' .*\(Sparse\[int64, 0\]\)"
        ):
            _input_boundary.readable_keys(df, ["t", "u"], owner="Owner", unit="u")
        # Not the unit column: passed on as it is.
        out = _input_boundary.readable_keys(df, ["t", "u"], owner="Owner", unit="t")
        assert isinstance(out["u"].dtype, pd.SparseDtype)


@pytest.mark.parametrize("storage", ["float16", "swapped"])
def test_synthetic_control_donor_pool_reads_the_unit_storage(storage):
    """The donor mask (IC-03) groups by unit, so it sees the same units at any storage."""
    sc = TestSyntheticControlUnselectedUnits()
    df = sc._panel()
    df.loc[(df["unit"] == 7) & (df["period"] == 2), "y"] = np.nan  # outside the pool
    pool = [1, 2, 3, 4, 5, 6]
    stored = df.assign(unit=KEY_STORAGE[storage](df["unit"]))
    assert sc._att(stored, donor_pool=pool) == sc._att(df, donor_pool=pool)


def test_static_twfe_post_column_in_other_byte_order_gives_the_native_fit():
    name, label, ctor, data, kw = [
        e.values for e in ENTRIES if e.id == "TwoWayFixedEffects-static"
    ][0]
    expected = _extract(_fit(name, ctor, data, kw))
    swapped = data.assign(**{kw["post"]: _swapped_ids(data[kw["post"]])})
    _assert_same_extract(_extract(_fit(name, ctor, swapped, kw)), expected, "static TWFE")


@pytest.mark.parametrize("how", ["fixed_effects", "absorb"])
@pytest.mark.parametrize("storage", ["float16", "swapped"])
def test_did_unit_fixed_effect_storage_gives_the_native_fit(how, storage):
    data = diff_diff.generate_did_data(n_units=20, n_periods=4, seed=3)
    kw = dict(outcome="outcome", treatment="treated", post="post", **{how: ["unit"]})
    expected = diff_diff.DifferenceInDifferences().fit(data, **kw)
    stored = data.assign(unit=KEY_STORAGE[storage](data["unit"]))
    got = diff_diff.DifferenceInDifferences().fit(stored, **kw)
    assert got.att == pytest.approx(expected.att, rel=1e-12)
    assert got.se == pytest.approx(expected.se, rel=1e-12)


def test_did_post_column_in_other_byte_order_gives_the_native_fit():
    data = diff_diff.generate_did_data(n_units=20, n_periods=4, seed=3)
    kw = dict(outcome="outcome", treatment="treated", post="post")
    expected = diff_diff.DifferenceInDifferences().fit(data, **kw)
    stored = data.assign(post=_swapped_ids(data["post"]))
    got = diff_diff.DifferenceInDifferences().fit(stored, **kw)
    assert got.att == pytest.approx(expected.att, rel=1e-12)
    assert got.se == pytest.approx(expected.se, rel=1e-12)


@pytest.mark.parametrize("storage", ["float16", "swapped"])
def test_efficient_did_hausman_reads_the_unit_storage(storage):
    data = diff_diff.generate_staggered_data(n_units=60, n_periods=6, seed=1)
    kw = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = diff_diff.EfficientDiD.hausman_pretest(data, **kw)
        stored = data.assign(unit=KEY_STORAGE[storage](data["unit"]))
        got = diff_diff.EfficientDiD.hausman_pretest(stored, **kw)
    assert got.statistic == pytest.approx(expected.statistic, rel=1e-12, nan_ok=True)
    assert got.p_value == pytest.approx(expected.p_value, rel=1e-12, nan_ok=True)


@pytest.mark.parametrize("unit_name", ["unit", ""])
@pytest.mark.parametrize("method", ["cic", "qdid"])
@pytest.mark.parametrize("storage", ["float16", "swapped"])
def test_changes_in_changes_reads_the_unit_and_time_storage(storage, method, unit_name):
    data = diff_diff.generate_did_data(n_units=40, n_periods=4, seed=4)
    data = data[data["period"].isin([1, 3])].rename(columns={"unit": unit_name})
    kw = dict(outcome="outcome", treatment="treated", time="post", unit=unit_name)
    ctor = dict(panel=True, method=method, n_bootstrap=49, seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = diff_diff.ChangesInChanges(**ctor).fit(data, **kw)
        stored = data.assign(
            **{unit_name: KEY_STORAGE[storage](data[unit_name])},
            post=_swapped_ids(data["post"]),
        )
        got = diff_diff.ChangesInChanges(**ctor).fit(stored, **kw)
    assert got.att == pytest.approx(expected.att, rel=1e-12)
    assert got.se == pytest.approx(expected.se, rel=1e-12, nan_ok=True)


def test_did_panel_conley_post_column_in_other_byte_order_gives_the_native_fit():
    rng = np.random.default_rng(0)
    data = diff_diff.generate_did_data(n_units=30, n_periods=4, seed=5)
    coords = pd.DataFrame(
        {"unit": range(30), "lat": rng.uniform(40, 45, 30), "lon": rng.uniform(-80, -75, 30)}
    )
    # Two periods: the static Conley path reads `post` as the calendar (#1014).
    data = data.merge(coords, on="unit")
    data = data[data["period"].isin([1, 2])]
    kw = dict(outcome="outcome", treatment="treated", post="post", unit="unit")
    ctor = dict(
        vcov_type="conley",
        conley_coords=("lat", "lon"),
        conley_cutoff_km=200.0,
        conley_lag_cutoff=1,
    )
    expected = diff_diff.DifferenceInDifferences(**ctor).fit(data, **kw)
    stored = data.assign(post=_swapped_ids(data["post"]))
    got = diff_diff.DifferenceInDifferences(**ctor).fit(stored, **kw)
    assert got.att == pytest.approx(expected.att, rel=1e-12)
    assert expected.se > 0
    assert got.se == pytest.approx(expected.se, rel=1e-12)


# Every argument that names a unit, period or cell key, across the roster.
_KEY_ARGS = ("unit", "group", "time", "post", "partition", "first_treat", "cohort")
_KEY_ARG_CASES = [
    pytest.param(e.values, arg, id=f"{e.id}-{arg}")
    for e in ENTRIES
    for arg, column in e.values[4].items()
    if arg in _KEY_ARGS
    and isinstance(column, str)
    and column in e.values[3].columns
    and e.values[3][column].dtype.kind in "iuf"
]


@pytest.mark.parametrize("entry, arg", _KEY_ARG_CASES)
def test_every_key_argument_in_other_byte_order_gives_the_native_fit(entry, arg):
    """A key column in the non-native byte order gives the native fit (IC-07)."""
    name, _, ctor, data, kw = entry
    column = kw[arg]
    expected = _extract(_fit(name, ctor, data, kw))
    stored = data.assign(**{column: _swapped_ids(data[column])})
    _assert_same_extract(_extract(_fit(name, ctor, stored, kw)), expected, f"{name}-{arg}")


def test_did_conley_cluster_with_a_unit_column_named_empty_string():
    rng = np.random.default_rng(0)
    data = diff_diff.generate_did_data(n_units=30, n_periods=4, seed=5)
    coords = pd.DataFrame(
        {"unit": range(30), "lat": rng.uniform(40, 45, 30), "lon": rng.uniform(-80, -75, 30)}
    )
    data = data.merge(coords, on="unit").rename(columns={"unit": ""})
    data = data[data["period"].isin([1, 2])]  # static Conley reads `post` as the calendar
    data["region"] = data[""] % 5
    kw = dict(outcome="outcome", treatment="treated", post="post", unit="")
    ctor = dict(
        vcov_type="conley",
        conley_coords=("lat", "lon"),
        conley_cutoff_km=2000.0,
        conley_lag_cutoff=1,
        cluster="region",
    )
    expected = diff_diff.DifferenceInDifferences(**ctor).fit(data, **kw)
    stored = data.assign(**{"": _swapped_ids(data[""])})
    got = diff_diff.DifferenceInDifferences(**ctor).fit(stored, **kw)
    assert got.att == pytest.approx(expected.att, rel=1e-12)
    assert got.se == pytest.approx(expected.se, rel=1e-12)


@pytest.mark.parametrize("vcov_type", ["hc1", "hc2_bm"])
@pytest.mark.parametrize("dtype", ["float64", "float16", "Float64", "Float32", "object"])
def test_stacked_did_counts_a_signed_zero_unit_id_as_one_cluster(dtype, vcov_type):
    """``-0.0`` and ``0.0`` are one unit ID: ``unit_subexp`` clusters are built by value."""
    data = diff_diff.generate_staggered_data(n_units=40, n_periods=6, seed=2)
    floats = data["unit"].astype(float)
    data = data.assign(unit=floats.astype(object) if dtype == "object" else floats.astype(dtype))
    zero = data.index[data["unit"] == 0]
    assert len(zero) > 1
    mixed = data.copy()
    mixed.loc[zero[::2], "unit"] = -0.0
    assert np.signbit(mixed["unit"].to_numpy(dtype=float)).any()
    kw = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
    est = dict(cluster="unit_subexp", vcov_type=vcov_type)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = diff_diff.StackedDiD(**est).fit(data, **kw)
        got = diff_diff.StackedDiD(**est).fit(mixed, **kw)
    assert got.n_clusters == expected.n_clusters
    assert got.att == pytest.approx(expected.att, rel=1e-12)
    assert got.se == pytest.approx(expected.se, rel=1e-12)


# --------------------------------------------------------------------------- #
# IC-07, IC-08 and the covariate convention of REGISTRY.md: a fit gives the same
# results whatever the unit labels, the row order, and the units and level of a
# covariate. Every path of KEY_PATHS is enrolled, so a new estimator is too.
# --------------------------------------------------------------------------- #

_WITHIN_UNIT = {  # unit effects would absorb a covariate that is constant in a unit
    "ChaisemartinDHaultfoeuille",
    "DifferenceInDifferences",
    "ImputationDiD",
    "LPDiD",
    "SunAbraham",
    "SyntheticDiD",
    "TwoStageDiD",
    "TwoWayFixedEffects",
}
_METHODS = {
    "CallawaySantAnna": ("reg", "ipw", "dr"),
    "LWDiD": ("reg", "ipw", "dr", "psm"),
    "TripleDifference": ("reg", "ipw", "dr"),
}
_NO_COVARIATES = {"HeterogeneousAdoptionDiD", "SpilloverDiD"}
_NO_SURVEY = {"SyntheticControl"}
_NO_CLUSTER = {("ChaisemartinDHaultfoeuille", "default"), ("TripleDifference", "staggered")}


def _unit_column(data, kw):
    return kw.get("unit") or ("unit" if "unit" in data else None)


def _with_unit_columns(data, kw):
    """Add covariates ``cx`` (fixed in a unit) and ``cv`` (not), and a survey design."""
    rng = np.random.default_rng(5)
    unit = _unit_column(data, kw)
    codes = np.arange(len(data)) if unit is None else pd.factorize(data[unit], sort=True)[0]
    n = codes.max() + 1
    cx = rng.normal(size=n)[codes]
    cv = cx + rng.normal(size=len(data))
    return data.assign(
        cx=(cx - cx.mean()) / cx.std(),
        cv=(cv - cv.mean()) / cv.std(),
        sw=rng.choice([1.0, 1.5, 2.0], size=n)[codes],
        psu=codes // 3,
        stratum=(codes // 3) % 2,
    )


def _survey():
    return diff_diff.SurveyDesign(weights="sw", strata="stratum", psu="psu")


def _tied_donors(data):
    """Two donors with the same pre-periods, which the permuted labels put in reverse."""
    donors = np.sort(
        data.loc[data.groupby("unit")["treatment"].transform("max") == 0, "unit"].unique()
    )
    rank = dict(zip(np.sort(data["unit"].unique()), _permutation(data["unit"].nunique())))
    before = data[data["period"] < data.loc[data["treatment"] == 1, "period"].min()]
    paths = before.pivot(index="period", columns="unit", values="outcome")
    treated = data.loc[data["treatment"] == 1, "unit"].iloc[0]
    # The donor closest to the treated unit, so that the fit gives it weight.
    first = paths[donors].sub(paths[treated], axis=0).abs().sum().idxmin()
    later = [d for d in donors if (d > first) == (rank[d] < rank[first]) and d != first]
    out = data.copy()
    pre = out["period"] < out.loc[out["treatment"] == 1, "period"].min()
    row = out.set_index(["unit", "period"])["outcome"]
    mask = (out["unit"] == later[0]) & pre
    out.loc[mask, "outcome"] = [row[(first, t)] for t in out.loc[mask, "period"]]
    return out


def _permutation(n):
    return np.random.default_rng(1).permutation(n)


def _invariance_paths():
    """(path id, name, ctor, data, kw, covariate or None)."""
    out = []

    def add(name, label, ctor, data, kw, covariate=None):
        out.append((f"{name}-{label}", name, ctor, data, kw, covariate))

    for entry in KEY_PATHS:
        name, label, ctor, data, kw = entry.values
        if name == "SyntheticDiD":  # the recipe's placebo SE is 0
            ctor = dict(variance_method="jackknife")
        add(name, label, ctor, data, kw)
        cls = getattr(diff_diff, name)
        fit_args = inspect.signature(cls.fit).parameters
        ctor_args = inspect.signature(cls.__init__).parameters
        wide = _with_unit_columns(data, kw)
        unit = _unit_column(data, kw)
        recipe = (name, label) in {(e.values[0], e.values[1]) for e in ENTRIES}
        if "formula" in kw:
            if name == "DifferenceInDifferences":
                add(name, "formula+cov", ctor, wide, dict(formula=kw["formula"] + " + cv"), "cv")
            continue
        if recipe and "survey_design" in fit_args and name not in _NO_SURVEY:
            add(name, f"{label}+survey", ctor, wide, dict(kw, survey_design=_survey()))
        if recipe and "cluster" in ctor_args and unit and (name, label) not in _NO_CLUSTER:
            add(name, f"{label}+cluster", dict(ctor, cluster=unit), data, kw)
        if name in _NO_COVARIATES or not (recipe or label == "rcs"):
            continue
        if name == "WooldridgeDiD":
            for arg, x in (("exovar", "cx"), ("xtvar", "cv"), ("xgvar", "cx")):
                add(name, f"{label}+{arg}", ctor, wide, {**kw, arg: [x]}, x)
            binary = wide.assign(outcome=(wide["outcome"] > wide["outcome"].median()).astype(int))
            exo = dict(kw, exovar=["cx"])
            add(name, "logit+exovar", dict(ctor, method="logit"), binary, exo, "cx")
            add(name, "poisson+exovar", dict(ctor, method="poisson"), wide, exo, "cx")
        elif "covariates" in fit_args:
            if name == "ChainedDiD":
                wide = _with_unit_columns(_staggered_panel(n_units=150), kw)
            x = "cv" if name in _WITHIN_UNIT else "cx"
            cov_kw = dict(kw, covariates=[x])
            if name == "ChaisemartinDHaultfoeuille":
                cov_kw["L_max"] = 1
            if name == "StackedDiD":
                ctor = dict(ctor, balance="entropy")
            for method in _METHODS.get(name, (None,)):
                chosen = ctor if method is None else dict(ctor, estimation_method=method)
                add(
                    name, f"{label}+cov" + (f"-{method}" if method else ""), chosen, wide, cov_kw, x
                )

    # Paths the recipes do not reach.
    seeded = dict(n_bootstrap=49, seed=0)
    _, _, panel, sa_kw = RECIPES["CallawaySantAnna"][0]
    wide = _with_unit_columns(panel, sa_kw)
    add("CallawaySantAnna", "bootstrap", seeded, panel, sa_kw)
    add("SunAbraham", "bootstrap", seeded, panel, sa_kw)
    add("DurationDiD", "bootstrap", seeded, *RECIPES["DurationDiD"][0][2:])
    _, _, block, sdid_kw = RECIPES["SyntheticDiD"][0]
    add("SyntheticDiD", "bootstrap", dict(seeded, variance_method="bootstrap"), block, sdid_kw)
    cs_survey = dict(sa_kw, covariates=["cx"], survey_design=_survey())
    add("CallawaySantAnna", "survey+cov", dict(estimation_method="reg"), wide, cs_survey, "cx")
    _, lw_ctor, _, lw_kw = RECIPES["LWDiD"][0]
    lw_wide = _with_unit_columns(RECIPES["LWDiD"][0][2], lw_kw)
    add("LWDiD", "coarse-cluster", dict(lw_ctor, cluster="psu"), lw_wide, lw_kw)
    first = lw_wide["time"].where(lw_wide[lw_kw["treatment"]] == 1).groupby(lw_wide["unit"])
    staggered = lw_wide.assign(first=first.transform("min").fillna(0).astype(int))
    lw_kw = dict(lw_kw, first_treat="first")
    add("LWDiD", "staggered-cluster", dict(lw_ctor, cluster="psu"), staggered, lw_kw)
    lw_boot, lw_kw = dict(lw_ctor, n_bootstrap=20, seed=0), RECIPES["LWDiD"][0][3]
    add("LWDiD", "bootstrap", lw_boot, lw_wide, lw_kw)
    add("LWDiD", "cluster-bootstrap", dict(lw_boot, cluster="psu"), lw_wide, lw_kw)
    add("LWDiD", "unit-cluster-bootstrap", dict(lw_boot, cluster="unit"), lw_wide, lw_kw)
    coarse = dict(RECIPES["DMLDiD"][0][1], cluster="psu")
    add("DMLDiD", "coarse-cluster", coarse, wide, RECIPES["DMLDiD"][0][3])

    kept = wide.sample(frac=0.7, random_state=0).sort_index().reset_index(drop=True)
    for arg, x in (("exovar", "cx"), ("xtvar", "cv")):
        add("WooldridgeDiD", f"unbalanced+{arg}", {}, kept, {**sa_kw, arg: [x]}, x)
    _, _, _, tw_kw = RECIPES["TwoWayFixedEffects"][0]
    kept = _with_unit_columns(block, tw_kw).sample(frac=0.7, random_state=0).sort_index()
    kept = kept.reset_index(drop=True)
    add("TwoWayFixedEffects", "unbalanced+cov", {}, kept, dict(tw_kw, covariates=["cv"]), "cv")

    did_kw = dict(outcome="outcome", treatment="grp", post="post")
    did = _with_unit_columns(block, dict(unit="unit"))
    add("DifferenceInDifferences", "fixed_effects", {}, block, dict(did_kw, fixed_effects=["unit"]))
    add("DifferenceInDifferences", "absorb", {}, block, dict(did_kw, absorb=["unit"]))
    absorbed = dict(did_kw, absorb=["unit"], covariates=["cv"])
    add("DifferenceInDifferences", "absorb+cov", {}, did, absorbed, "cv")
    # These variance types put the covariate in the design undemeaned.
    bm = dict(vcov_type="hc2_bm")
    add("DifferenceInDifferences", "absorb+cov-hc2_bm", bm, did, absorbed, "cv")
    add(
        "TwoWayFixedEffects",
        "unbalanced+cov-hc2_bm",
        bm,
        kept,
        dict(tw_kw, covariates=["cv"]),
        "cv",
    )
    add("SunAbraham", "default+cov-hc2_bm", bm, wide, dict(sa_kw, covariates=["cv"]), "cv")
    controls = dict(RECIPES["DMLDiD"][0][3], covariates=["cx"], bad_control="cv")
    add("DMLDiD", "bad_control", RECIPES["DMLDiD"][0][1], wide, controls, "cv")

    two = diff_diff.generate_did_data(n_units=40, n_periods=4, seed=4)
    two = _with_unit_columns(two[two["period"].isin([1, 3])], dict(unit="unit"))
    cic_kw = dict(outcome="outcome", treatment="treated", time="post", unit="unit")
    for method in ("cic", "qdid"):
        ctor = dict(panel=True, method=method, n_bootstrap=49, seed=7)
        add("ChangesInChanges", f"panel-{method}", ctor, two, cic_kw)
        cov_kw = dict(cic_kw, covariates=["cx"])
        ctor = dict(ctor, n_bootstrap=0)  # a covariate bootstrap takes seconds
        add("ChangesInChanges", f"panel-{method}+cov", ctor, two, cov_kw, "cx")
    rng = np.random.default_rng(0)
    where = dict(lat=rng.uniform(40, 45, 30), lon=rng.uniform(-80, -75, 30))
    conley = diff_diff.generate_did_data(n_units=30, n_periods=4, seed=5)
    conley = conley.merge(pd.DataFrame(dict(where, unit=range(30))), on="unit")
    ctor = dict(
        vcov_type="conley",
        conley_coords=("lat", "lon"),
        conley_cutoff_km=300.0,
        conley_lag_cutoff=1,
    )
    kw = dict(outcome="outcome", treatment="treated", post="post", unit="unit")
    conley = conley[conley["period"].isin([1, 2])]
    add("DifferenceInDifferences", "conley", ctor, conley, kw)

    _, sc_ctor, sc, sc_kw = RECIPES["SyntheticControl"][0]
    add("SyntheticControl", "tied-donors", sc_ctor, _tied_donors(sc), sc_kw)
    names = [f"p{i}" for i in range(sc["unit"].nunique() + 5)]
    codes = pd.factorize(sc["unit"], sort=True)[0]
    extra = pd.DataFrame(rng.normal(size=(codes.max() + 1, len(names)))[codes], columns=names)
    ctor = dict(v_method="custom", custom_v=[1.0] * len(names))
    predictors = pd.concat([sc.reset_index(drop=True), extra], axis=1)
    add("SyntheticControl", "predictors", ctor, predictors, dict(sc_kw, predictors=names), "p0")
    _, _, rd, rd_kw = RECIPES["RDPlot"][0]
    add("RDPlot", "tied-running", {}, rd.assign(x=rd["x"].round(3)), rd_kw)
    return {path[0]: path[1:] for path in out}


INVARIANCE_PATHS = _invariance_paths()


def _relabel(data, unit, kind):
    """(data with new unit labels, new label -> old label)."""
    ids = np.sort(data[unit].unique())
    rank = _permutation(len(ids)) if kind in PERMUTED else np.arange(len(ids))
    new = {
        # A list of small ids and ids above 2**63 is float64 in numpy, which merges them.
        "wide-integer": lambda k: int(k) if k < len(ids) // 2 else 2**63 + int(k),
        "ordered": lambda k: f"id_{k:05d}",
        "string": lambda k: f"id_{k:05d}",
        "integer": lambda k: int(7 * k - 50),
        "float": lambda k: 0.5 * k + 0.25,
    }[kind]
    labels = {old: new(k) for old, k in zip(ids, rank)}
    column = data[unit].map(labels)
    if kind == "wide-integer":
        column = column.astype("uint64")
    return data.assign(**{unit: column}), {v: k for k, v in labels.items()}


_TIME_COLUMNS = ("time", "period", "post")


def _extract_tables(result, original=None):
    """Like ``_extract``, with unit labels mapped back by ``original`` and unit tables sorted."""
    back = (lambda label: label) if original is None else (lambda label: original.get(label, label))

    def plain(obj):
        if isinstance(obj, pd.DataFrame):
            units = [c for c in obj.columns if c in ("unit", "treated_unit", "group_unit")]
            obj = obj.assign(**{c: obj[c].map(back) for c in units})
            order = units + [c for c in _TIME_COLUMNS if c in obj]
            return obj.sort_values(order).reset_index(drop=True) if units else obj
        if isinstance(obj, dict):
            return {k: back(v) if k == "treated_unit" else plain(v) for k, v in obj.items()}
        return obj

    out = {}
    if hasattr(result, "to_dict"):
        _flatten(plain(result.to_dict()), "to_dict", out)
    if hasattr(result, "to_dataframe"):
        for level in (None, *CS_LEVELS, "gt"):
            try:
                table = result.to_dataframe(**({} if level is None else {"level": level}))
            except (ValueError, TypeError, KeyError):
                continue
            _flatten(plain(table), f"to_dataframe({level})", out)
    for attr in sorted(dir(result)):
        if attr.startswith("get_") and attr.endswith("_df"):
            try:
                _flatten(plain(getattr(result, attr)()), attr, out)
            except (ValueError, TypeError, NotImplementedError):
                pass
    for attr in ("coef", "vars_poly", "vars_bins", "J", "event_study_vcov"):
        if hasattr(result, attr):
            _flatten(plain(getattr(result, attr)), attr, out)
    if type(result).__name__ == "WooldridgeDiDResults":
        table = result.aggregate("event_study").to_dataframe(level="event_study")
        _flatten(table, "aggregate(event_study)", out)
    return out


@functools.lru_cache(maxsize=None)
def _baseline(path):
    name, ctor, data, kw, _ = INVARIANCE_PATHS[path]
    return _extract_tables(_fit(name, ctor, data, kw))


def _gaps(got, expected):
    """key -> difference relative to the output's size (at least 1).

    Infinite for an output that is missing, has another shape, or is NaN or infinite in
    other places.
    """
    assert expected
    out = {key: np.inf for key in got.keys() ^ expected.keys()}
    for key in got.keys() & expected.keys():
        have, want = got[key], expected[key]
        if have.shape != want.shape:
            out[key] = np.inf
            continue
        ok = np.isfinite(want)
        if not np.array_equal(np.where(ok, 0, want), np.where(np.isfinite(have), 0, have), True):
            out[key] = np.inf
        elif ok.any():
            scale = max(1.0, np.abs(want[ok]).max())
            out[key] = np.abs(have[ok] - want[ok]).max() / scale
    return out


ROW_ORDERS = {
    "rows": lambda d: d.sample(frac=1, random_state=1),
    "rows-reindexed": lambda d: d.sample(frac=1, random_state=1).reset_index(drop=True),
}
SMALL_CHANGES = {
    "plus-1e3": lambda x: x + 1e3,
    "negated": lambda x: -x,
    "times-1e6": lambda x: x * 1e6,
    "times-1e-6": lambda x: x * 1e-6,
}
LARGE_LEVEL = {"plus-1e7": lambda x: x + 1e7}
COVARIATE_CHANGES = {**SMALL_CHANGES, **LARGE_LEVEL}
PERMUTED = ("string", "integer", "float")

INFERENCE = r"[.\[]se|t_stat|p_value|conf_|band_|crit|vcov|statistic|n_bootstrap_valid|n_draws"

# Seeded draws follow the unit order or the row order. (path, transforms) -> the outputs
# that move with them; every other output is compared.
_FOLDS = r"^(?!to_dict\.n_(obs|control_units|treated_units)$|.*\[(group|time|event_time|n)\]$)"
SEEDED = {
    ("CallawaySantAnna-bootstrap", PERMUTED): INFERENCE,
    ("ChangesInChanges-panel-cic", PERMUTED): INFERENCE,
    ("ChangesInChanges-panel-qdid", PERMUTED): INFERENCE,
    ("DMLDiD-default", PERMUTED): _FOLDS,
    ("DMLDiD-default+cluster", PERMUTED): _FOLDS,
    ("DMLDiD-default+cov", PERMUTED): _FOLDS,
    ("DMLDiD-default+survey", tuple(ROW_ORDERS)): _FOLDS,  # PSUs hold several units
    ("DMLDiD-bad_control", PERMUTED): _FOLDS,
    ("DMLDiD-coarse-cluster", tuple(ROW_ORDERS)): _FOLDS,
    ("DMLDiD-rcs", tuple(ROW_ORDERS)): _FOLDS,
    ("DMLDiD-rcs+cov", tuple(ROW_ORDERS)): _FOLDS,
    ("DMLDiD-rcs-cluster", tuple(ROW_ORDERS)): _FOLDS,
    ("DurationDiD-bootstrap", PERMUTED): INFERENCE,
    ("LWDiD-bootstrap", (*ROW_ORDERS, *PERMUTED)): INFERENCE,
    ("LWDiD-cluster-bootstrap", (*ROW_ORDERS, *PERMUTED)): INFERENCE,
    ("LWDiD-unit-cluster-bootstrap", (*ROW_ORDERS, *PERMUTED)): INFERENCE,
    ("SunAbraham-bootstrap", tuple(ROW_ORDERS)): INFERENCE,
    ("SyntheticDiD-bootstrap", PERMUTED): INFERENCE,
    ("TROP-default", PERMUTED): INFERENCE,
    ("TROP-default+survey", PERMUTED): INFERENCE,
}
SEEDED = {(path, kind): keys for (path, kinds), keys in SEEDED.items() for kind in kinds}

# Changes that do not leave the results alone today: (path, transform) -> (where it is
# tracked, the outputs that move, the error if the fit raises). Each is a strict xfail,
# so a fix must delete its entry, except those in PLATFORM_DEPENDENT. Only failures of at least 10 times the tolerance are
# listed.
# Any estimate or statistic, but no count, label or setting of the fit.
_ANY = r"^(?!to_dict\.(n_|alpha|anticipation|seed|pscore_trim)|.*\[(n|n_\w+|group|cohort|time|event_time|relative_period)\]$)"
_TIES = "TODO.md, SyntheticControl at an exact-fit tie; REGISTRY.md, ties in W"
_ABSORBED_SE = "#1391"
_CS_METHODS = [f"CallawaySantAnna-{p}+cov-{m}" for p in ("default", "rcs") for m in ("ipw", "dr")]
_ROUNDED = "9.223372036854776e+18"  # 2**63 as a float
_BM = ("SunAbraham-default+cov-hc2_bm", "TwoWayFixedEffects-unbalanced+cov-hc2_bm")
_BM_UNITS = "#1390"
_INFERENCE = r"\bse\b|\bdf\b|_df\b|t_stat|p_value|conf_|cband|vcov"
_RESCALED = ("times-1e6", "times-1e-6")
KNOWN_FAILURES = {
    **{
        (path, "wide-integer"): ("#1213", _ANY, _ROUNDED)
        for path in (
            "ContinuousDiD-default",
            "ContinuousDiD-default+cov",
            "ContinuousDiD-default+survey",
            "TripleDifference-staggered",
            "TripleDifference-staggered+cov-dr",
            "TripleDifference-staggered+cov-ipw",
            "TripleDifference-staggered+cov-reg",
            "TripleDifference-staggered+survey",
        )
    },
    **{("SyntheticControl-tied-donors", kind): (_TIES, _ANY, None) for kind in PERMUTED},
    **{("RDPlot-tied-running", k): ("#1067", r"rdplot_(?!x|y)|^J", None) for k in ROW_ORDERS},
    ("ImputationDiD-default+cov", "plus-1e7"): (_ABSORBED_SE, INFERENCE, None),
    ("TwoStageDiD-default+cov", "plus-1e7"): (_ABSORBED_SE, INFERENCE, None),
    **{
        (path, "plus-1e7"): ("IC-27", _ANY, "Could not estimate any group-time")
        for path in ("DMLDiD-default+cov", "DMLDiD-bad_control")
    },
    ("DMLDiD-rcs+cov", "plus-1e7"): (
        "IC-27",
        # It loses cells, so the event study's own rows and counts move too.
        _ANY + r"|^to_dataframe\(event_study\)\[(n|event_time)\]$",
        None,
    ),
    **{(path, "plus-1e7"): ("IC-27", _ANY, None) for path in _CS_METHODS},
    **{
        (path, "plus-1e7"): ("IC-27", _ANY, None)
        for path in (
            "CallawaySantAnna-default+cov-reg",
            "CallawaySantAnna-rcs+cov-reg",
            "CallawaySantAnna-survey+cov",
            "DifferenceInDifferences-columns+cov",
            "DifferenceInDifferences-formula+cov",
            "DifferenceInDifferences-absorb+cov-hc2_bm",
            "LPDiD-default+cov",
            "LWDiD-default+cov-reg",
            "LWDiD-default+cov-ipw",
            "LWDiD-default+cov-dr",
            "LWDiD-default+cov-psm",
            "RDPlot-default+cov",
            "RegressionDiscontinuity-default+cov",
            "SunAbraham-default+cov-hc2_bm",
            "SyntheticDiD-default+cov",
            "TwoWayFixedEffects-unbalanced+cov-hc2_bm",
            "TripleDifference-2x2x2+cov-reg",
            "TripleDifference-2x2x2+cov-ipw",
            "TripleDifference-2x2x2+cov-dr",
            "TripleDifference-staggered+cov-reg",
            "TripleDifference-staggered+cov-ipw",
            "TripleDifference-staggered+cov-dr",
        )
    },
    **{(path, kind): (_BM_UNITS, _INFERENCE, None) for path in _BM for kind in _RESCALED},
}

# Known failures that rounding decides, so they happen on some platforms only: whether the
# rank check of the propensity model drops the intercept, which changes the propensities.
# These may pass; every other known failure must fail.
PLATFORM_DEPENDENT = {(f"LWDiD-default+cov-{m}", "plus-1e7") for m in ("ipw", "psm")}
PLATFORM_DEPENDENT |= {(path, kind) for path in _BM for kind in _RESCALED}

# The known failures that also drop outputs, resize them or turn finite ones into NaN, and
# the outputs concerned. Anywhere else that is a new failure.
RESHAPED = {
    **{("RDPlot-tied-running", kind): r"\[rdplot_(?!x|y)" for kind in ROW_ORDERS},
    **{(path, "plus-1e7"): r"\[epv\]$" for path in _CS_METHODS},
    ("TripleDifference-staggered+cov-ipw", "plus-1e7"): r"\[epv\]$",
    ("TripleDifference-staggered+cov-dr", "plus-1e7"): r"\[epv\]$",
    # Rounding decides which Bell-McCaffrey degrees of freedom are withheld.
    **{(path, k): r"df\]?$|t_stat|p_value|conf_" for path in _BM for k in (*_RESCALED, "plus-1e7")},
    # Some cells can no longer be estimated, so their rows and diagnostics are missing.
    ("DMLDiD-rcs+cov", "plus-1e7"): r"cross_fit_diagnostics|^to_dataframe",
}

# Outputs that describe the covariate itself, so they follow its units and level.
_COVARIATE_OUTPUTS = re.compile(
    r"covariate_coefficients|^to_dict\.params|^coef\[|bad_control_(diagnostics|outcome)"
    r"|\[(att|se)_x\]$"
)


class ResultMoved(Exception):
    """A known failure happened as KNOWN_FAILURES describes it."""


def _cases(kinds, paths):
    out = []
    for path in paths:
        for kind in kinds:
            known = KNOWN_FAILURES.get((path, kind))
            strict = (path, kind) not in PLATFORM_DEPENDENT
            mark = known and pytest.mark.xfail(strict=strict, raises=ResultMoved, reason=known[0])
            out.append(pytest.param(path, kind, id=f"{path}-{kind}", marks=mark or ()))
    return out


def _check_unchanged(path, kind, data, tol, original=None):
    """Refit ``path`` on the transformed ``data`` and compare with the plain fit."""
    name, ctor, _, kw, covariate = INVARIANCE_PATHS[path]
    expected = _baseline(path)
    _, moves, error = KNOWN_FAILURES.get((path, kind), (None, None, None))
    try:
        result = _fit(name, ctor, data, kw)
    except (KeyError, ValueError) as exc:
        if error and error in str(exc):
            raise ResultMoved(str(exc)) from exc
        raise
    if error:  # the known failure is the error, so a fit that succeeds must be right
        assert (path, kind) in PLATFORM_DEPENDENT, f"{path}, {kind}: no longer raises {error!r}"
        moves = None
    got = _extract_tables(result, original)
    missing = expected.keys() - got.keys()  # a cell can lose its diagnostics, a table no column
    allowed = RESHAPED.get((path, kind), r"(?!)")  # by default, none
    lost = {key for key in missing if "cross_fit_diagnostics" not in key}
    # Withheld inference is NaN, not absent; only its degrees of freedom are left out.
    droppable = r"inference_df" if path in _BM else allowed
    assert all(re.search(droppable, key) for key in lost), f"{path}, {kind}: {missing}"
    gaps = _gaps(got, expected)
    if name == "SyntheticControl":  # an iterative search picks its predictor weights
        tol = max(tol, 1e-6)
    elif "method" in ctor and name == "WooldridgeDiD":  # iterative logit and Poisson fits
        tol = max(tol, 1e-7)
    moved = {key: gap for key, gap in gaps.items() if gap > tol}
    if kind in COVARIATE_CHANGES:
        moved = {key: gap for key, gap in moved.items() if not _COVARIATE_OUTPUTS.search(key)}
    reshaped = {key for key, gap in moved.items() if np.isinf(gap)}
    assert all(re.search(allowed, key) for key in reshaped), f"{path}, {kind}: {reshaped}"
    seeded = SEEDED.get((path, kind))
    if seeded is not None:
        assert moved, "the draws no longer follow this change: delete its SEEDED entry"
        moved = {key: gap for key, gap in moved.items() if not re.search(seeded, key)}
    unexpected = {k: gap for k, gap in moved.items() if moves is None or not re.search(moves, k)}
    assert not unexpected, f"{path}, {kind}: {unexpected}"
    if moved:
        raise ResultMoved(f"{path}, {kind}: {moved}")


UNIT_LABEL_PATHS = [p for p, v in INVARIANCE_PATHS.items() if _unit_column(v[2], v[3])]
COVARIATE_PATHS = [p for p, v in INVARIANCE_PATHS.items() if v[4]]


def test_invariance_lists_name_real_cases():
    kinds = set(ROW_ORDERS) | {"wide-integer", *PERMUTED} | set(COVARIATE_CHANGES)
    listed = set(SEEDED) | set(KNOWN_FAILURES)
    assert set(RESHAPED) | PLATFORM_DEPENDENT <= set(KNOWN_FAILURES)
    assert {path for path, _ in listed} <= set(INVARIANCE_PATHS)
    assert {kind for _, kind in listed} <= kinds
    assert {name for name, *_ in INVARIANCE_PATHS.values()} == DOCUMENTED


# Paths with no standard error: no analytical one, or a bootstrap that is off here.
NO_SE = {
    "BaconDecomposition-default",
    "BaconDecomposition-default+survey",
    "ChangesInChanges-columns",
    "ChangesInChanges-columns+cov",
    "ChangesInChanges-formula",
    "ChangesInChanges-panel-cic+cov",
    "ChangesInChanges-panel-qdid+cov",
    "DurationDiD-default",
    "LWDiD-default+cov-psm",
    "RDPlot-default",
    "RDPlot-default+cov",
    "RDPlot-tied-running",
    "SyntheticControl-default",
    "SyntheticControl-predictors",
    "SyntheticControl-tied-donors",
}


@pytest.mark.parametrize("path", INVARIANCE_PATHS)
def test_invariance_baselines(path):
    """The plain fits are worth comparing: finite, with a real SE and a covariate that acts."""
    name, ctor, data, kw, covariate = INVARIANCE_PATHS[path]
    base = _baseline(path)
    if name not in ("BaconDecomposition", "RDPlot"):
        effects = [v for k, v in base.items() if re.search(r"[.\[](att|effect)(\[\d+\])?\]?$", k)]
        assert effects and np.isfinite(np.concatenate(effects)).any()
    if "to_dict.att" in base:
        assert np.isfinite(base["to_dict.att"]).all()
    ses = [v for k, v in base.items() if re.search(r"[.\[]se(\[\d+\])?\]?$", k)]
    ses = np.concatenate(ses) if ses else np.array([])
    if path not in NO_SE:
        assert (ses > 0).any()
        if "to_dict.se" in base:
            assert base["to_dict.se"] > 1e-6
    else:
        assert not np.isfinite(base.get("to_dict.se", np.nan)).any()
    if covariate:
        bent = data.assign(**{covariate: data[covariate] ** 2})  # not a shift or a rescale
        gaps = _gaps(_extract_tables(_fit(name, ctor, bent, kw)), base)
        assert max(v for k, v in gaps.items() if not _COVARIATE_OUTPUTS.search(k)) > 1e-4


@pytest.mark.parametrize("path, kind", _cases(ROW_ORDERS, INVARIANCE_PATHS))
def test_ic08_row_order(path, kind):
    _check_unchanged(path, kind, ROW_ORDERS[kind](INVARIANCE_PATHS[path][2]), 1e-8)


@pytest.mark.parametrize("timing", [{}, dict(first_treat="g")], ids=["common", "staggered"])
@pytest.mark.parametrize("replace", [True, False], ids=["tied", "without-replacement"])
def test_ic08_row_order_of_matching(replace, timing):
    """Tied controls are averaged; without replacement, units are matched in identifier order."""
    if replace:  # one binary covariate: controls with the same score and other outcomes
        size, treated = [10, 10, 10, 20, 20], [1, 0, 0, 1, 0]
        x, change = np.repeat([0.0, 0.0, 0.0, 1.0, 1.0], size), [15.0, 0.0, 12.0, 15.0, 0.0]
        order = np.r_[0:10, 20:30, 10:20, 30:70]  # swaps two groups of tied controls
    else:  # distinct scores: two treated groups compete for the first group of controls
        size, treated = [10] * 5, [1, 1, 0, 0, 0]
        x = np.repeat([0.0, 1.0, 0.9, -1.0, 2.5], size) + 1e-3 * np.arange(50)
        change = [15.0, 15.0, 0.0, 0.0, 12.0]
        order = np.r_[10:20, 0:10, 20:50]  # swaps the two treated groups
    n, treated = len(x), np.repeat(treated, size)
    units = pd.DataFrame(dict(unit=np.arange(n), x=x, g=2 * treated))
    before = units.assign(time=1, y=0.0, d=0)
    after = units.assign(time=2, y=np.repeat(change, size), d=treated)
    data = pd.concat([before, after], ignore_index=True)
    kw = dict(outcome="y", unit="unit", time="time", treatment="d", covariates=["x"], **timing)
    ctor = dict(estimation_method="psm", with_replacement=replace)
    swapped = data.iloc[np.r_[order, order + n]]
    plain, moved = _fit("LWDiD", ctor, data, kw).att, _fit("LWDiD", ctor, swapped, kw).att
    assert np.isfinite([plain, moved]).all()
    assert abs(plain - moved) <= 1e-8


@pytest.mark.parametrize(
    "path, kind", _cases(("ordered", "wide-integer") + PERMUTED, UNIT_LABEL_PATHS)
)
def test_ic07_unit_labels(path, kind):
    """The first two keep the order of the units, so seeded draws must not move either."""
    _, _, data, kw, _ = INVARIANCE_PATHS[path]
    relabelled, original = _relabel(data, _unit_column(data, kw), kind)
    _check_unchanged(path, kind, relabelled, 1e-8, original)


def test_ic07_lwdid_cluster_bootstrap_with_python_integers():
    """One cluster can hold a negative id and ids above 2**63, which numpy reads as float64."""
    _, ctor, data, kw, _ = INVARIANCE_PATHS["LWDiD-cluster-bootstrap"]
    ids = np.sort(data["unit"].unique())
    # In the same order as before, which the seeded draws follow.
    labels = {u: k - len(ids) if k < len(ids) // 2 else 2**63 + k for k, u in enumerate(ids)}
    # Each cluster gets units from both halves.
    data = data.assign(psu=data["unit"].map({u: k % 5 for k, u in enumerate(ids)}))
    large = data.assign(unit=data["unit"].map(labels).astype(object))
    want, got = (_fit("LWDiD", ctor, d, kw) for d in (data, large))
    assert np.isfinite(want.se)
    np.testing.assert_allclose([got.att, got.se], [want.att, want.se], rtol=1e-10)


@pytest.mark.parametrize("own_pool", [False, True], ids=["all-donors", "donor_pool"])
def test_ic07_unit_labels_synthetic_control_diagnostics(own_pool):
    """The checks run after the fit look the donors up again."""
    rng = np.random.default_rng(3)
    n_units, n_periods = 7, 12
    paths = rng.normal(size=(n_periods, n_units)).cumsum(axis=0)
    data = pd.DataFrame(
        dict(
            unit=np.tile(np.arange(n_units), n_periods),
            period=np.repeat(np.arange(n_periods), n_units),
            outcome=paths.ravel(),
            x=rng.normal(size=paths.size),
        )
    )
    data["treatment"] = ((data["unit"] == 1) & (data["period"] >= 8)).astype(int)
    kw = dict(outcome="outcome", treatment="treatment", unit="unit", time="period")
    kw["predictors"] = ["x"]
    donors = [0, 2, 3, 5, 6]

    def diagnostics(data, label):
        pool = dict(donor_pool=[label(u) for u in donors]) if own_pool else {}
        res = _fit("SyntheticControl", dict(seed=0, n_starts=1), data, dict(kw, **pool))
        sparse = res.sparse_synthetic_control(sizes=[1, 2])
        conformal = dict(scheme="iid", n_iid=500, seed=0)
        return {
            "conformal outcomes": res._conformal_panel()[1],
            "conformal covariates": res._conformal_covariate_rows(["x"], [0, 1, 2])[1],
            "conformal p-value": res.conformal_test(3.0, **conformal)["p_value"],
            "placebo gaps": np.sort(res.in_space_placebo()["rmspe_ratio"].to_numpy(dtype=float)),
            "leave-one-out": res.leave_one_out()["att"].to_numpy(dtype=float),
            "sparse": sparse["att"].to_numpy(dtype=float),
        }

    relabelled, original = _relabel(data, "unit", "wide-integer")
    new = {old: label for label, old in original.items()}
    expected = diagnostics(data, int)
    got = diagnostics(relabelled, new.__getitem__)
    for key, want in expected.items():
        np.testing.assert_allclose(got[key], want, rtol=0, atol=1e-6, err_msg=key)


def _check_covariate(path, kind, tol):
    _, _, data, _, x = INVARIANCE_PATHS[path]
    _check_unchanged(path, kind, data.assign(**{x: COVARIATE_CHANGES[kind](data[x])}), tol)


@pytest.mark.parametrize("path, kind", _cases(SMALL_CHANGES, COVARIATE_PATHS))
def test_covariate_shift_and_rescale(path, kind):
    _check_covariate(path, kind, 1e-7 if kind == "plus-1e3" else 1e-8)


@pytest.mark.parametrize("path, kind", _cases(LARGE_LEVEL, COVARIATE_PATHS))
def test_covariate_large_level(path, kind):
    _check_covariate(path, kind, 1e-6)


# --------------------------------------------------------------------------- #
# IC-27: one warning for covariates whose level is very large
# --------------------------------------------------------------------------- #


def _level_warnings(call):
    """(the IC-27 warnings of ``call()``, the error it raised or None), also if it raises."""
    error = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            call()
        except ValueError as exc:
            error = exc
    return [w for w in caught if "IC-27" in str(w.message)], error


def _shifted_fit(path, level, **ctor):
    name, own, data, kw, x = INVARIANCE_PATHS[path]
    data = data.assign(**{x: data[x] + level})
    return lambda: getattr(diff_diff, name)(**{**own, **ctor}).fit(data, **kw)


@pytest.mark.parametrize("path", COVARIATE_PATHS)
def test_ic27_every_estimator_warns_once(path):
    """A new estimator that does not pass its covariates to the shared check fails here."""
    name, _, _, _, x = INVARIANCE_PATHS[path]
    for level in (0.0, 1e3):
        found, error = _level_warnings(_shifted_fit(path, level))
        assert not found and error is None
    found, _ = _level_warnings(_shifted_fit(path, 1e7))
    if name == "SyntheticControl":  # works with differences between units
        assert not found
        return
    assert len(found) == 1
    assert str(found[0].message).startswith(
        f"{name}: the values of covariate '{x}' lie about 1e+07"
    )
    assert found[0].filename == __file__  # the user's line, not one of the library


@pytest.mark.parametrize(
    "path",
    [path for path, kind in KNOWN_FAILURES if kind == "plus-1e7"],
)
def test_ic27_centering_gives_the_plain_fit(path):
    name, ctor, data, kw, x = INVARIANCE_PATHS[path]
    far = data[x] + 1e7
    got = _extract_tables(_fit(name, ctor, data.assign(**{x: far - far.mean()}), kw))
    gaps = _gaps(got, _baseline(path))
    moved = {k: v for k, v in gaps.items() if v > 1e-6 and not _COVARIATE_OUTPUTS.search(k)}
    assert not moved


def _check_level(column, **extra):
    data = pd.DataFrame({"y": np.zeros(len(column)), "x": column})
    before = data.copy()
    found, error = _level_warnings(
        lambda: _input_boundary.check_inputs(
            data, **{**dict(owner="Est", outcome="y", covariates=["x"]), **extra}
        )
    )
    assert error is None
    pd.testing.assert_frame_equal(data, before)
    return [str(w.message) for w in found]


_UNIT_SPREAD = np.tile([-1.0, 1.0], 50)  # mean 0, standard deviation 1


@pytest.mark.parametrize(
    "values, warns",
    [
        pytest.param(_UNIT_SPREAD + 0.99e5, False, id="below"),
        pytest.param(_UNIT_SPREAD + 1.01e5, True, id="above"),
        pytest.param(_UNIT_SPREAD - 1.01e5, True, id="negative"),
        pytest.param((_UNIT_SPREAD + 1.01e5) * 1e145, True, id="near-1e150"),
        pytest.param((_UNIT_SPREAD + 1.01e5) * 1e-150, True, id="near-1e-145"),
        pytest.param(np.full(100, 1e9), False, id="constant"),
        pytest.param(np.zeros(100), False, id="zero"),
        pytest.param(np.r_[0.1 + 0.2, np.full(99, 0.3)], False, id="constant-up-to-rounding"),
        pytest.param(np.full(100, np.nan), False, id="all-missing"),
        pytest.param(np.r_[np.nan, np.inf, -np.inf, _UNIT_SPREAD + 1e7], True, id="nan-and-inf"),
        pytest.param(1.7e9 + np.linspace(-43200, 43200, 100), False, id="seconds-in-a-day"),
        pytest.param(np.tile([True, False], 50), False, id="bool"),
    ],
)
def test_ic27_limit(values, warns):
    found = _check_level(values)
    assert len(found) == warns
    for text in found:
        assert "covariate 'x'" in text and "Subtract a constant from it" in text
        assert "as a new column" in text


_LARGE = pd.Series(np.tile([10**7, 10**7 + 1], 50))


@pytest.mark.parametrize(
    "column, warns",
    [
        pytest.param(_LARGE, True, id="int64"),
        pytest.param(_LARGE.astype("Int64").where(_LARGE.index > 0), True, id="Int64"),
        pytest.param(_LARGE.astype("Float64"), True, id="Float64"),
        pytest.param(_LARGE.astype(">f8"), True, id="big-endian"),
        pytest.param(_LARGE.astype(pd.SparseDtype("int64", 10**7)), True, id="Sparse"),
        pytest.param(_LARGE.astype(object), True, id="object"),
        pytest.param(_LARGE.astype(object).where(_LARGE.index > 0, None), True, id="object-None"),
        pytest.param(_LARGE.astype(str), False, id="string"),
        pytest.param(_LARGE.astype(object).where(_LARGE.index > 0, "a"), False, id="object-text"),
        pytest.param(_LARGE.astype("category"), False, id="categorical"),
        pytest.param(_LARGE.astype(complex), False, id="complex"),
        pytest.param(pd.to_datetime(_LARGE, unit="s"), False, id="datetime"),
    ],
)
def test_ic27_reads_numbers_in_any_storage(column, warns):
    assert len(_check_level(column)) == warns


@pytest.mark.parametrize("encoded", [False, True])
def test_ic27_reads_arrow_columns(encoded):
    pa = pytest.importorskip("pyarrow")
    values = pa.array(_LARGE).cast(pa.int64())
    if encoded:
        values = values.dictionary_encode()
    column = pd.Series(pd.array(values, dtype=pd.ArrowDtype(values.type)))
    assert len(_check_level(column)) == 1


def test_ic27_reads_the_rows_the_fit_can_use():
    """One far row outside the sample does not hide the level of the others."""
    x = np.r_[0.0, _UNIT_SPREAD + 1e7]
    assert not _check_level(x)
    assert len(_check_level(x, out_of_sample=np.arange(101) == 0)) == 1
    data = pd.DataFrame(dict(x=x, y=np.r_[np.nan, np.zeros(100)]))
    kw = dict(owner="Est", outcome="y", missing_outcome="unobserved", covariates=["x"])
    found, _ = _level_warnings(lambda: _input_boundary.check_inputs(data, **kw))
    assert len(found) == 1


_SURVEY_PATHS = [
    path
    for path in COVARIATE_PATHS
    for fit in [getattr(diff_diff, INVARIANCE_PATHS[path][0]).fit]
    if "survey_design" in inspect.signature(fit).parameters
]


@pytest.mark.parametrize("path", _SURVEY_PATHS)
def test_ic27_leaves_out_rows_with_zero_weight(path):
    """A row outside the survey domain changes nothing, so it must not hide the level."""
    name, ctor, data, kw, x = INVARIANCE_PATHS[path]
    if name == "SyntheticControl":
        pytest.skip("works with differences between units")
    first = np.arange(len(data)) < 20
    data = data.assign(**{x: (data[x] + 1e7).where(~first, 0.0), "dom": np.where(first, 0.0, 1.0)})
    kw = dict(kw, survey_design=diff_diff.SurveyDesign(weights="dom"))
    # Some of these fits refuse the design; the check comes before that
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        try:
            getattr(diff_diff, name)(**ctor).fit(data, **kw)
        except (ValueError, NotImplementedError):
            pass
    assert sum("IC-27" in str(w.message) for w in found) == 1


def test_ic27_zero_weight_rows_do_not_enter_the_estimate():
    name, ctor, data, kw, x = INVARIANCE_PATHS["CallawaySantAnna-rcs+cov-reg"]
    data = data.assign(dom=np.where(np.arange(len(data)) < 20, 0.0, 1.0))
    kw = dict(kw, survey_design=diff_diff.SurveyDesign(weights="dom"))
    fits = [
        _fit(name, ctor, data.assign(**{x: data[x].where(data["dom"] > 0, far)}), kw)
        for far in (0.0, 5.0)
    ]
    assert fits[0].att == fits[1].att and fits[0].se == fits[1].se
    assert np.isfinite(fits[0].se)


@pytest.mark.parametrize("name", ["RDPlot", "RegressionDiscontinuity"])
@pytest.mark.parametrize("gap", ["running", "takeup"])
def test_ic27_leaves_out_rows_the_rd_fits_drop(name, gap):
    _, ctor, data, kw, x = INVARIANCE_PATHS[f"{name}-default+cov"]
    data = data.assign(**{x: data[x] + 1e7})
    if gap == "takeup":
        if name == "RDPlot":
            pytest.skip("no take-up column")
        data["d"] = (data[kw["running"]] >= 0) * 1.0
        kw = dict(kw, takeup="d")
    row = data.iloc[[0]].assign(**{x: 0.0, kw[gap]: np.nan})
    frame = pd.concat([data, row], ignore_index=True)
    found, error = _level_warnings(lambda: getattr(diff_diff, name)(**ctor).fit(frame, **kw))
    assert len(found) == 1 and error is None


@pytest.mark.parametrize(
    "names", [None, "x", ["absent"], [["x"]], 5, iter(["x"])], ids=lambda n: type(n).__name__
)
def test_ic27_leaves_invalid_names_to_the_estimator(names):
    assert not _check_level(_LARGE, covariates=names)


def test_ic27_names_every_covariate_in_one_warning():
    data = pd.DataFrame(dict(a=_LARGE, b=_LARGE + 10**9, c=_UNIT_SPREAD, d=_LARGE))
    data.columns = ["a", "b", "c", "c"]  # a repeated label: the estimator's own check
    arguments = {"exovar": ["a"], "xtvar": ["a", "b", "c"]}  # "a" in two arguments
    names = _input_boundary.joined_names(*arguments.values())
    found, _ = _level_warnings(
        lambda: _input_boundary.check_inputs(
            data, owner="Est", covariates=names, covariate_arguments=arguments
        )
    )
    assert len(found) == 1
    text = str(found[0].message)
    assert text.startswith("Est: the values of covariates 'a', 'b' lie up to about 2e+09")
    assert "Subtract a constant from each" in text


@pytest.mark.parametrize(
    "path, ctor",
    [
        ("CallawaySantAnna-default+cov-reg", dict(n_bootstrap=20, seed=0)),
        ("CallawaySantAnna-default+cov-reg", dict(vcov_type="jackknife", cluster="psu")),
        ("SyntheticDiD-default+cov", dict(variance_method="bootstrap", n_bootstrap=20, seed=0)),
        ("DifferenceInDifferences-columns+cov", dict(rank_deficient_action="silent")),
    ],
    ids=["bootstrap", "jackknife", "refit-bootstrap", "silent"],
)
def test_ic27_warns_once_with_resampling_and_in_silent_mode(path, ctor):
    found, error = _level_warnings(_shifted_fit(path, 1e7, **ctor))
    assert len(found) == 1 and error is None


def _staggered_far(n_units=60, seed=0, **_):
    data = diff_diff.generate_staggered_data(n_units=n_units, n_periods=6, seed=seed)
    z = np.random.default_rng(0).normal(size=data["unit"].max() + 1)
    return data.assign(z=z[data["unit"]] + 1e7)


def test_ic27_warns_once_per_call_that_fits_many_times():
    names = dict(unit="unit", time="period", first_treat="first_treat", covariates=["z"])
    sims = dict(n_simulations=3, seed=0, progress=False, data_generator=_staggered_far)
    sims["estimator_kwargs"] = dict(names, outcome="outcome")
    lw = INVARIANCE_PATHS["LWDiD-default+cov-reg"]
    panel = lw[2].assign(cx=lw[2]["cx"] + 1e7)
    lw_kw = dict({k: v for k, v in lw[3].items() if k != "covariates"}, controls=["cx"])
    calls = {
        "simulate_power": lambda: diff_diff.simulate_power(
            diff_diff.CallawaySantAnna(), effect_sizes=[0.0, 1.0], **sims
        ),
        "simulate_mde": lambda: diff_diff.simulate_mde(
            diff_diff.CallawaySantAnna(), effect_range=(0.0, 4.0), max_steps=2, **sims
        ),
        "simulate_sample_size": lambda: diff_diff.simulate_sample_size(
            diff_diff.CallawaySantAnna(), n_range=(40, 80), max_steps=2, **sims
        ),
        "hausman_pretest": lambda: diff_diff.EfficientDiD.hausman_pretest(
            _staggered_far(100), "outcome", **names
        ),
        "robustness_pre_periods": lambda: robustness_pre_periods(panel, **lw_kw),
        "sensitivity_no_anticipation": lambda: sensitivity_no_anticipation(panel, **lw_kw),
    }
    counts = {name: len(_level_warnings(call)[0]) for name, call in calls.items()}
    assert counts == dict.fromkeys(calls, 1)


def test_ic27_warns_when_only_a_later_fit_calls_for_it():
    draws = []

    def generator(**kwargs):
        draws.append(1)
        data = _staggered_far(**kwargs)
        return data.assign(z=data["z"] - 1e7) if len(draws) == 1 else data

    fit = dict(unit="unit", time="period", first_treat="first_treat", covariates=["z"])
    common = dict(n_simulations=2, seed=0, progress=False, data_generator=generator)
    common["estimator_kwargs"] = dict(fit, outcome="outcome")
    found, _ = _level_warnings(
        lambda: diff_diff.simulate_power(
            diff_diff.CallawaySantAnna(), effect_sizes=[0.0, 1.0], **common
        )
    )
    assert len(draws) == 4 and len(found) == 1

    # A covariate that a later fit adds is named too, without repeating the first
    data = pd.DataFrame(dict(a=_LARGE, b=_UNIT_SPREAD))
    warned = []

    def fits():
        for frame in (data, data.assign(b=data["b"] + 1e7), data):
            with _input_boundary.covariate_level_once(warned):
                _input_boundary.check_inputs(frame, owner="Est", covariates=["a", "b"])

    found, _ = _level_warnings(fits)
    assert [str(w.message).split(" lie")[0] for w in found] == [
        "Est: the values of covariate 'a'",
        "Est: the values of covariate 'b'",
    ]

    # One cluster holds the level down; the refit without it loses the covariate
    name, ctor, data, kw, x = INVARIANCE_PATHS["CallawaySantAnna-default+cov-reg"]
    one = data["psu"] == data["psu"].iloc[0]
    data = data.assign(**{x: (data[x] + 1e7).where(~one, 0.0)})
    estimator = getattr(diff_diff, name)(**{**ctor, "vcov_type": "jackknife", "cluster": "psu"})
    found, _ = _level_warnings(lambda: estimator.fit(data, **kw))
    assert len(found) == 1 and "delete-one refits" in str(found[0].message)

    # Covariates held down by one cluster each are all named, once
    clusters = data["psu"].drop_duplicates().iloc[:4]
    names = ["x1", "x2", "x3", "x4"]
    for column, cluster in zip(names, clusters):
        noise = np.random.default_rng(len(column)).normal(size=len(data))
        data[column] = np.where(data["psu"] == cluster, 0.0, noise + 1e7)
    found, _ = _level_warnings(lambda: estimator.fit(data, **{**kw, "covariates": names}))
    assert len(found) == 1
    listed = str(found[0].message).split(" lie ")[0]
    assert [listed.count(f"'{column}'") for column in names] == [1] * 4

    # diagnose_design reports the warnings of its draws together
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        for column in ("a", "b", "a"):
            far = pd.DataFrame({column: _LARGE})
            _input_boundary.check_inputs(far, owner="Est", covariates=[column])
    found, _ = _level_warnings(lambda: design._reemit("did", records))
    assert len(found) == 1
    assert str(found[0].message).startswith("[did] Est: the values of covariates 'a', 'b' lie")


def test_ic27_reads_the_whole_column_and_the_rank_warning_covers_one_period():
    # REGISTRY.md, CallawaySantAnna: levels that cancel over the periods
    rng = np.random.default_rng(0)
    unit = np.tile(np.arange(200), 2)
    time = np.repeat([1, 2], 200)
    x = np.tile(rng.normal(size=200), 2)
    treated = unit < 100
    data = pd.DataFrame(
        {
            "unit": unit,
            "time": time,
            "first_treat": np.where(treated, 2, 0),
            "x": x + np.where(time == 1, 5e6, -5e6),
            "y": x * time + treated * (time == 2) + rng.normal(size=400),
        }
    )
    for action, given in (("warn", True), ("silent", False)):
        estimator = diff_diff.CallawaySantAnna(
            estimation_method="reg", rank_deficient_action=action
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(data, "y", "unit", "time", "first_treat", covariates=["x"])
        texts = [str(w.message) for w in caught]
        assert not any("IC-27" in text for text in texts)
        assert any("Rank-deficient" in text for text in texts) == given


def _jackknife_panel(seed, n_units=24):
    rng = np.random.default_rng(seed)
    unit, time = np.repeat(np.arange(n_units), 6), np.tile(np.arange(6), n_units)
    data = pd.DataFrame(dict(unit=unit, time=time, y=rng.normal(size=6 * n_units)))
    for j in range(3):  # each covariate is held down by one unit
        level = 1e7 + rng.normal(size=n_units)[unit]
        data[f"x{j}"] = np.where(unit == j, 0.0, level)
    return data


@pytest.mark.parametrize("seed", range(4))
def test_ic27_diagnose_design_names_what_only_jackknife_refits_flag(seed):
    """Which refits flag which covariate differs between the draws of resampled units."""
    names = ["x0", "x1", "x2"]
    found, error = _level_warnings(
        lambda: diff_diff.diagnose_design(
            _jackknife_panel(0),
            outcome="y",
            unit="unit",
            time="time",
            estimators={"cs": diff_diff.CallawaySantAnna(vcov_type="jackknife")},
            cohort_periods=[3],
            n_treated=10,
            effect_sizes=[0.5],
            n_simulations=5,
            estimator_kwargs={"covariates": names},
            seed=seed,
            progress=False,
        )
    )
    assert error is None
    listed = [str(w.message).split(" lie ")[0] for w in found]
    assert [sum(f"'{name}'" in text for text in listed) for name in names] == [1, 1, 1]


@pytest.mark.parametrize("declared", [False, True], ids=["random-units", "declared-units"])
def test_ic27_diagnose_design_warns_before_it_fails(declared):
    rng = np.random.default_rng(0)
    data = pd.DataFrame(dict(unit=np.repeat(range(60), 20), time=np.tile(range(20), 60)))
    data["y"], data["x"] = rng.normal(size=1200), 1e9 + rng.normal(size=1200)
    estimator = diff_diff.DifferenceInDifferences(rank_deficient_action="error")
    design_kw = dict(n_treated=20, cohort_periods=[16])
    if declared:
        design_kw = dict(treated_units=list(range(20)), cohort_periods=[16], n_pre=2)
    found, error = _level_warnings(
        lambda: diff_diff.diagnose_design(
            data,
            outcome="y",
            unit="unit",
            time="time",
            estimators={"did": estimator},
            effect_sizes=[1.0],
            n_simulations=100,
            estimator_kwargs={"covariates": ["x"]},
            seed=0,
            progress=False,
            **design_kw,
        )
    )
    assert "rank-deficient" in str(error).lower()
    assert len(found) == 1 and str(found[0].message).startswith("[did] ")
    assert "covariate 'x'" in str(found[0].message) and found[0].filename == __file__


def test_ic27_a_discarded_jackknife_refit_does_not_count_as_a_warning():
    """An always-treated unit holds the level down in the first data set only."""
    frames = []

    def generator(**_):
        data = _jackknife_panel(len(frames)).assign(time=lambda d: d["time"] + 1)
        data["g"] = data["unit"].map(lambda u: 1 if u == 0 else 4 if u <= 10 else 0)
        if frames:
            data["x0"] = data["x0"].where(data["unit"] > 0, 1e7)
        frames.append(data)
        return data

    fit = dict(outcome="y", unit="unit", time="time", first_treat="g", covariates=["x0"])
    estimator = diff_diff.CallawaySantAnna(vcov_type="jackknife")
    found, error = _level_warnings(
        lambda: diff_diff.simulate_power(
            estimator,
            data_generator=generator,
            estimator_kwargs=fit,
            effect_sizes=[0.0],
            n_simulations=3,
            seed=0,
            progress=False,
        )
    )
    assert error is None and len(found) == 1
    alone = [len(_level_warnings(lambda f=f: estimator.fit(f, **fit))[0]) for f in frames]
    assert alone == [0, 1, 1]


def test_ic27_names_a_covariate_once_in_diagnose_design():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"unit": np.repeat(range(30), 6), "time": np.tile(range(6), 30)})
    data["y"], data["x"] = rng.normal(size=180), 1e7 + rng.normal(size=180)
    found, error = _level_warnings(
        lambda: diff_diff.diagnose_design(
            data,
            outcome="y",
            unit="unit",
            time="time",
            estimators={"twfe": diff_diff.TwoWayFixedEffects()},
            cohort_periods=[3],
            n_treated=10,
            effect_sizes=[0.5, 1.0],
            n_simulations=5,
            estimator_kwargs={"covariates": ["x"]},
            seed=1,
            progress=False,
        )
    )
    assert error is None
    assert len(found) == 1 and str(found[0].message).startswith("[twfe] ")


@pytest.mark.parametrize("shift, scale", [(1e3, 1.0), (0.0, -1.0), (0.0, 1e6), (0.0, 1e-6)])
def test_bad_control_summary_follows_the_level_and_units_of_the_bad_control(shift, scale):
    """The bad control is the outcome of this table, so its units carry over to the effects."""
    name, ctor, data, kw, x = INVARIANCE_PATHS["DMLDiD-bad_control"]
    plain = _fit(name, ctor, data, kw).bad_control_summary()
    moved = data.assign(**{x: scale * data[x] + shift})
    got = _fit(name, ctor, moved, kw).bad_control_summary()

    want = plain.copy()
    want["att_x"] *= scale
    want["se_x"] *= abs(scale)
    want["t_stat"] *= np.sign(scale)
    ends = plain[["conf_int_lower", "conf_int_upper"]].to_numpy() * scale
    want["conf_int_lower"], want["conf_int_upper"] = ends.min(axis=1), ends.max(axis=1)
    assert len(want) and np.isfinite(want["se_x"]).all()
    pd.testing.assert_frame_equal(got, want, rtol=1e-8, atol=1e-9 * abs(scale))


def test_ic27_ignores_a_column_named_none_and_keeps_the_note_of_wooldridge():
    name, ctor, data, kw, _ = INVARIANCE_PATHS["DMLDiD-default+cov"]
    far = data.assign(**{"tmp": 1e7 + np.arange(len(data)) % 2}).rename(columns={"tmp": None})
    found, error = _level_warnings(lambda: getattr(diff_diff, name)(**ctor).fit(far, **kw))
    assert not found and error is None

    _, _, data, kw, x = INVARIANCE_PATHS["WooldridgeDiD-default+exovar"]
    data = data.assign(**{x: data[x] + 1e7})
    for demean in (True, False):
        estimator = diff_diff.WooldridgeDiD(demean_covariates=demean)
        found, _ = _level_warnings(lambda: estimator.fit(data, **kw))
        assert len(found) == 1
        assert ("covariate value of 0" in str(found[0].message)) == (not demean)

    class Own(LinearLearner):
        pass

    name, ctor, data, kw, x = INVARIANCE_PATHS["DMLDiD-default+cov"]
    data = data.assign(**{x: data[x] + 1e7})
    for learner in (LinearLearner(), Own()):
        estimator = getattr(diff_diff, name)(**{**ctor, "outcome_learner": learner})
        found, _ = _level_warnings(lambda: estimator.fit(data, **kw))
        assert len(found) == 1
        assert ("your own learner" in str(found[0].message)) == isinstance(learner, Own)


def test_ic27_center_a_copy_when_the_covariate_is_also_the_weight():
    """The remedy names a new column: overwriting the column would change the weights."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.integers(0, 2, (400, 2)), columns=["treated", "post"])
    data["w"] = 1_000_001.0 + rng.integers(0, 5, 400)
    data["copy"] = data["w"] - 1_000_000
    data["y"] = 5 * data["treated"] * data["post"] * data["copy"] + 3 * data["copy"]
    data["y"] += rng.normal(size=400)

    def fit(covariate, weight):
        results = []
        kw = dict(outcome="y", treatment="treated", post="post", covariates=[covariate])
        kw["survey_design"] = diff_diff.SurveyDesign(weights=weight)
        found, error = _level_warnings(
            lambda: results.append(diff_diff.DifferenceInDifferences().fit(data, **kw))
        )
        assert error is None
        return len(found), results[0].att

    warned, original = fit("w", "w")
    silent, remedy = fit("copy", "w")
    assert (warned, silent) == (1, 0)
    assert remedy == pytest.approx(original, rel=1e-6)
    assert abs(fit("copy", "copy")[1] - original) > 1


@pytest.mark.parametrize("slope", [1, 2])
def test_ic27_an_own_learner_must_keep_its_features(slope):
    """Subtracting a constant is safe if the learner still computes the same features."""

    class Wave(LinearLearner):
        def __init__(self, origin):
            super().__init__()
            self.origin = origin

        def fit(self, X, y, sample_weight=None):
            return super().fit(np.sin(slope * X - self.origin), y, sample_weight)

        def predict(self, X):
            return super().predict(np.sin(slope * X - self.origin))

    name, ctor, data, kw, x = INVARIANCE_PATHS["DMLDiD-default+cov"]
    level = 3e5 * data[x].std()

    def fit(shift, origin):
        results = []
        estimator = getattr(diff_diff, name)(**{**ctor, "outcome_learner": Wave(origin)})
        shifted = data.assign(**{x: data[x] + shift})
        found, error = _level_warnings(lambda: results.append(estimator.fit(shifted, **kw)))
        assert error is None
        return found, np.array([results[0].att, results[0].se])

    found, far = fit(level, slope * level)
    assert len(found) == 1 and "computes the same features as before" in str(found[0].message)
    found, centered = fit(0.0, 0.0)
    assert not found
    np.testing.assert_allclose(centered, far, rtol=1e-4)
    _, origin_left_behind = fit(0.0, slope * level)
    assert np.abs(origin_left_behind / far - 1).max() > 1e-3


@pytest.mark.parametrize(
    "path",
    [
        "CallawaySantAnna-default+cov-reg",
        "DMLDiD-rcs+cov",
        "DifferenceInDifferences-columns+cov",
        "LPDiD-default+cov",
        "RDPlot-default+cov",
        "RegressionDiscontinuity-default+cov",
    ],
)
def test_ic27_reads_a_tuple_or_generator_and_leaves_it_to_the_fit(path):
    name, ctor, data, kw, x = INVARIANCE_PATHS[path]
    data = data.assign(**{x: data[x] + 1e7})
    want = _extract_tables(_fit(name, ctor, data, kw))
    forms = [(x,)]
    if name not in ("DifferenceInDifferences", "LPDiD"):  # these read the names repeatedly
        forms.append(c for c in [x])
    for covariates in forms:
        results = []
        found, error = _level_warnings(
            lambda: results.append(
                getattr(diff_diff, name)(**ctor).fit(data, **dict(kw, covariates=covariates))
            )
        )
        assert len(found) == 1 and error is None
        assert max(_gaps(_extract_tables(results[0]), want).values()) == 0


@pytest.mark.parametrize("shift", [0.0, 2.0])
def test_callaway_santanna_reports_no_effect_where_the_comparison_has_no_support(shift):
    """Every comparison unit has one covariate value, so the effect is not identified.

    A number would change with ``shift``, so the fit refuses and says why.
    """
    rng = np.random.default_rng(0)
    unit, time = np.repeat(np.arange(80), 2), np.tile([1, 2], 80)
    treated = unit < 40
    x = np.where(treated, rng.normal(size=80)[unit], 1.0)
    y = x * time + 2.0 * (treated & (time == 2)) + rng.normal(size=160)
    data = pd.DataFrame(dict(unit=unit, time=time, outcome=y, x=x + shift, first_treat=2 * treated))
    kw = dict(RECIPES["CallawaySantAnna"][0][3], covariates=["x"])
    with pytest.raises(ValueError, match="do not cover the covariates"):
        _fit("CallawaySantAnna", dict(estimation_method="reg"), data, kw)


def test_wooldridge_undemeaned_covariates_depend_on_the_level():
    """The linear fit with ``demean_covariates=False`` has its effects at ``x = 0``: no defect."""
    name, _, data, kw, x = INVARIANCE_PATHS["WooldridgeDiD-default+exovar"]
    ctor = dict(demean_covariates=False)
    shifted = data.assign(**{x: data[x] + 1.0})
    plain, moved = _fit(name, ctor, data, kw), _fit(name, ctor, shifted, kw)
    assert abs(moved.att - plain.att) > 1.0


@pytest.mark.parametrize("method", ["logit", "poisson"])
def test_wooldridge_nonlinear_effects_do_not_depend_on_the_level_undemeaned(method):
    """These average predictions over the treated units' own covariates."""
    name, _, data, kw, x = INVARIANCE_PATHS[f"WooldridgeDiD-{method}+exovar"]
    ctor = dict(method=method, demean_covariates=False)
    shifted = data.assign(**{x: data[x] + 1.0})
    plain, moved = _fit(name, ctor, data, kw), _fit(name, ctor, shifted, kw)
    assert moved.att == pytest.approx(plain.att, rel=1e-6)
    assert moved.se == pytest.approx(plain.se, rel=1e-6)


def _refused(name, ctor=None, label=0, **extra):
    _, recipe_ctor, data, kw = RECIPES[name][label]
    data = _with_unit_columns(data, kw)
    return name, dict(recipe_ctor, **(ctor or {})), data, dict(kw, **extra)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_refused("HeterogeneousAdoptionDiD", covariates=["cx"]), id="HAD-cov"),
        pytest.param(_refused("SpilloverDiD", covariates=["cv"]), id="SpilloverDiD-cov"),
        pytest.param(_refused("SyntheticControl", survey_design=_survey()), id="SC-survey"),
        pytest.param(_refused("TripleDifference", dict(cluster="unit"), 1), id="DDD-cluster"),
        pytest.param(
            _refused("ChaisemartinDHaultfoeuille", dict(cluster="group")), id="dCDH-cluster"
        ),
    ],
)
def test_paths_left_out_because_the_estimator_refuses_them(case):
    """If one of these starts to work, enroll it above."""
    with pytest.raises((NotImplementedError, ValueError)) as info:
        _fit(*case)
    assert re.search("covariate|survey|cluster", str(info.value))


# --------------------------------------------------------------------------- #
# IC-28: duplicate covariate names are refused at entry
# --------------------------------------------------------------------------- #

_COVARIATE_UNSUPPORTED = {"HeterogeneousAdoptionDiD", "SpilloverDiD"}

_DUPLICATE_COV_ENTRIES = [
    pytest.param(name, label, ctor, data, kw, id=f"{name}-{label}")
    for name in sorted(RECIPES)
    if name not in _COVARIATE_UNSUPPORTED
    and "covariates" in inspect.signature(getattr(diff_diff, name).fit).parameters
    for (label, ctor, data, kw) in RECIPES[name]
    if "formula" not in kw
]


class TestIC28DuplicateCovariates:
    def test_boundary_refuses_duplicate_sequence(self):
        df = pd.DataFrame({"y": [1.0, 2.0], "x": [0.1, 0.2], "z": [0.3, 0.4]})
        with pytest.raises(
            ValueError,
            match=re.escape(
                "Est: duplicate column(s) ['x'] in `covariates`. "
                "Remove the duplicate(s) before fitting (docs/input-contract.md, IC-28)."
            ),
        ):
            check_inputs(df, owner="Est", outcome="y", covariates=["x", "x"])
        with pytest.raises(
            ValueError, match=re.escape("Est: duplicate column(s) ['x', 'z'] in `covariates`.")
        ):
            check_inputs(df, owner="Est", outcome="y", covariates=("x", "z", "x", "z", "x"))
        with pytest.raises(
            ValueError, match=re.escape("Est: duplicate column(s) ['x'] in `covariates`.")
        ):
            check_inputs(df, owner="Est", outcome="y", covariates=pd.Index(["x", "x"]))

    def test_boundary_checks_mapping_groups_separately(self):
        df = pd.DataFrame({"y": [1.0, 2.0], "x": [0.1, 0.2]})
        assert (
            check_inputs(
                df,
                owner="Est",
                outcome="y",
                covariates=["x", "x"],
                covariate_arguments={"exovar": ["x"], "xtvar": ["x"]},
            )
            is df
        )
        with pytest.raises(
            ValueError, match=re.escape("Est: duplicate column(s) ['x'] in `xtvar`.")
        ):
            check_inputs(
                df,
                owner="Est",
                outcome="y",
                covariates=["x", "x", "x"],
                covariate_arguments={"exovar": ["x"], "xtvar": ["x", "x"]},
            )

    def test_boundary_leaves_non_sequences_and_generators_untouched(self):
        df = pd.DataFrame({"y": [1.0, 2.0], "x": [0.1, 0.2]})
        assert check_inputs(df, owner="Est", outcome="y", covariates=None) is df
        assert check_inputs(df, owner="Est", outcome="y", covariates=[]) is df
        assert check_inputs(df, owner="Est", outcome="y", covariates="xx") is df
        assert check_inputs(df, owner="Est", outcome="y", covariates=[["x"], ["x"]]) is df
        gen = (c for c in ["x", "x"])
        assert check_inputs(df, owner="Est", outcome="y", covariates=gen) is df
        assert list(gen) == ["x", "x"]

    @pytest.mark.parametrize("name, label, ctor, data, kw", _DUPLICATE_COV_ENTRIES)
    def test_all_covariate_estimators_refuse_duplicate_covariates(
        self, name, label, ctor, data, kw
    ):
        df = data.copy()
        if "x1" not in df.columns:
            df["x1"] = np.linspace(0.0, 1.0, len(df))
        fit_kw = dict(kw, covariates=["x1", "x1"])
        with pytest.raises(
            ValueError,
            match=re.escape(f"{name}: duplicate column(s) ['x1'] in `covariates`.") + ".*IC-28",
        ):
            _fit(name, ctor, df, fit_kw)

    @pytest.mark.parametrize("param", ["exovar", "xtvar", "xgvar"])
    def test_wooldridge_refuses_duplicate_within_each_argument(self, param):
        _, ctor, data, kw = RECIPES["WooldridgeDiD"][0]
        with pytest.raises(
            ValueError,
            match=re.escape(f"WooldridgeDiD: duplicate column(s) ['x1'] in `{param}`.") + ".*IC-28",
        ):
            _fit("WooldridgeDiD", ctor, data, dict(kw, **{param: ["x1", "x1"]}))

    def test_efficient_did_hausman_pretest_refuses_duplicate_covariates(self):
        _, _, data, kw = RECIPES["EfficientDiD"][0]
        with pytest.raises(
            ValueError,
            match=re.escape("EfficientDiD: duplicate column(s) ['x1'] in `covariates`.")
            + ".*IC-28",
        ):
            diff_diff.EfficientDiD.hausman_pretest(data, covariates=["x1", "x1"], **kw)


# --------------------------------------------------------------------------- #
# IC-29: a missing cluster label is refused
# --------------------------------------------------------------------------- #

# No cluster column to name: dCDH and the staggered triple difference refuse cluster=,
# and StackedDiD takes only "unit" or "unit_subexp".
_NO_CLUSTER_COLUMN = {
    ("ChaisemartinDHaultfoeuille", "default"),
    ("StackedDiD", "default"),
    ("TripleDifference", "staggered"),
}
_CLUSTERED = [
    pytest.param(name, ctor, data, kw, id=f"{name}-{label}")
    for name in sorted(RECIPES)
    if "cluster" in inspect.signature(getattr(diff_diff, name).__init__).parameters
    for (label, ctor, data, kw) in RECIPES[name]
    if (name, label) not in _NO_CLUSTER_COLUMN
]
_WITH_PSU = [
    pytest.param(name, ctor, data, kw, id=f"{name}-{label}")
    for name in sorted(RECIPES)
    if name != "SyntheticControl"  # refuses survey_design
    and "survey_design" in inspect.signature(getattr(diff_diff, name).fit).parameters
    for (label, ctor, data, kw) in RECIPES[name]
]


def _clusters_of_two(data, kw):
    unit = kw.get("unit") or "unit"
    codes = pd.factorize(data[unit])[0] if unit in data else np.arange(len(data))
    return pd.Series(codes // 2, index=data.index, dtype="float64")


def _without_first_label(labels):
    return labels.where(np.arange(len(labels)) > 0)


@pytest.mark.parametrize("name, ctor, data, kw", _CLUSTERED)
def test_ic29_missing_cluster_label_is_refused(name, ctor, data, kw):
    bad = data.assign(cl=_without_first_label(_clusters_of_two(data, kw)))
    with pytest.raises(ValueError, match="(?i)cluster.*(missing|NaN|must be complete)"):
        _fit(name, dict(ctor, cluster="cl"), bad, kw)


@pytest.mark.parametrize("name, ctor, data, kw", _WITH_PSU)
def test_ic29_missing_psu_label_is_refused(name, ctor, data, kw):
    bad = data.assign(cl=_without_first_label(_clusters_of_two(data, kw)), w=1.0)
    design = diff_diff.SurveyDesign(weights="w", psu="cl")
    with pytest.raises(ValueError, match="PSU column 'cl' contains missing values"):
        _fit(name, ctor, bad, dict(kw, survey_design=design))


_IMPUTATION_ESTIMATORS = pytest.mark.parametrize("name", ["ImputationDiD", "TwoStageDiD"])
_IC29_MESSAGE = "^Cluster column 'cl' contains missing values"


@_IMPUTATION_ESTIMATORS
@pytest.mark.parametrize("n_bootstrap", [0, 20])
@pytest.mark.parametrize("dtype", ["float64", "object", "string", "category", "Int64"])
def test_ic29_imputation_estimators_by_dtype(name, dtype, n_bootstrap):
    _, ctor, data, kw = RECIPES[name][0]
    ctor = dict(ctor, cluster="cl", n_bootstrap=n_bootstrap, seed=1)
    labels = _clusters_of_two(data, kw).astype("int64")
    if dtype in ("object", "string", "category"):
        labels = "c" + labels.astype(str)
    complete = data.assign(cl=labels.astype(dtype))
    assert np.isfinite(_fit(name, ctor, complete, kw).se)
    bad = complete.assign(cl=_without_first_label(complete["cl"]))
    assert bad["cl"].dtype == dtype and bad["cl"].isna().sum() == 1
    with pytest.raises(ValueError, match=_IC29_MESSAGE):
        _fit(name, ctor, bad, kw)


@_IMPUTATION_ESTIMATORS
def test_ic29_imputation_estimators_check_rows_left_out(name):
    """The rows of an always-treated unit."""
    _, ctor, data, kw = RECIPES[name][0]
    ctor = dict(ctor, cluster="cl")
    data = data.assign(cl=_clusters_of_two(data, kw))
    first = data[kw["unit"]] == data[kw["unit"]].iloc[0]
    always = data.assign(
        **{kw["first_treat"]: data[kw["first_treat"]].mask(first, data[kw["time"]].min())}
    )
    assert np.isfinite(_fit(name, ctor, always, kw).se)
    with pytest.raises(ValueError, match=_IC29_MESSAGE):
        _fit(name, ctor, always.assign(cl=always["cl"].mask(first)), kw)


@pytest.mark.parametrize(
    "name, n_bootstrap",
    [
        ("DifferenceInDifferences", 0),
        ("TwoWayFixedEffects", 0),
        ("WooldridgeDiD", 0),
        ("ImputationDiD", 0),
        ("ImputationDiD", 20),
        ("TwoStageDiD", 0),
        ("TwoStageDiD", 20),
    ],
)
def test_ic29_cluster_is_not_read_when_the_design_names_a_psu(name, n_bootstrap):
    _, ctor, data, kw = RECIPES[name][0]
    if n_bootstrap:
        ctor = dict(ctor, n_bootstrap=n_bootstrap, seed=1)
    labels = _clusters_of_two(data, kw)
    data = data.assign(cl=labels, p=labels, w=1.0)
    kw = dict(kw, survey_design=diff_diff.SurveyDesign(weights="w", psu="p"))
    bad = data.assign(cl=_without_first_label(labels))
    want = _fit(name, ctor, data, kw)
    got = _fit(name, dict(ctor, cluster="cl"), bad, kw)
    assert np.isfinite(want.se) and (got.att, got.se) == (want.att, want.se)


def test_ic29_rows_outside_the_fit_that_need_no_label():
    """The result is that of the complete column."""
    rng = np.random.default_rng(0)
    unit, time = np.repeat(np.arange(120), 6), np.tile(np.arange(1, 7), 120)
    data = pd.DataFrame(dict(unit=unit, time=time, y=rng.normal(size=720), cl=unit // 2 * 1.0))
    kw = dict(outcome="y", unit="unit", time="time", first_treat="g")

    always = data.assign(g=np.array([0, 1, 4, 5])[unit % 4])
    bad = always.assign(cl=always["cl"].mask(always["g"] == 1))
    want, got = (_fit("WooldridgeDiD", dict(cluster="cl"), d, kw) for d in (always, bad))
    assert got.se == want.se

    earlier = data.assign(g=np.array([0, 3, 4])[unit % 3], cl=unit * 1.0)
    dose = rng.uniform(0.1, 1, 120)[unit]
    earlier["d"] = np.where((earlier["g"] > 0) & (time >= earlier["g"]), dose, 0.0)
    bad = earlier.assign(cl=earlier["cl"].mask(earlier["g"] == 3))
    kw["dose"] = "d"
    want, got = (
        _fit("HeterogeneousAdoptionDiD", dict(cluster="cl"), d, kw) for d in (earlier, bad)
    )
    np.testing.assert_array_equal(got.se, want.se)
