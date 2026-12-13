"""The input contract (``docs/input-contract.md``), enforced by one shared entry step.

Every exported estimator whose ``fit`` takes an outcome column calls
``diff_diff._input_boundary.check_inputs`` once at entry. This file has two parts:

- unit tests of ``check_inputs`` for each class of outcome dtype;
- per-clause tests run over a dynamic roster: every exported ``BaseEstimator``
  subclass whose ``fit`` signature has ``outcome``. A new estimator is enrolled
  automatically and fails ``test_roster_is_documented`` until it has a recipe here.

Clauses covered so far: IC-01 (numeric outcomes are converted to ``float64``
exactly) and IC-02 (non-numeric outcomes are refused).
"""

import inspect
import re
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import diff_diff
from diff_diff import _input_boundary
from diff_diff._base import BaseEstimator
from diff_diff._input_boundary import check_inputs

# --------------------------------------------------------------------------- #
# Unit tests of check_inputs
# --------------------------------------------------------------------------- #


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
        f"{owner}: outcome column 'y' has {count} missing or infinite value(s), "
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
    for attr in ("coef", "vars_poly", "vars_bins"):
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

    def test_float64_column_with_nan_is_passed_on_unchanged(self):
        # IC-03 (refusing a float64 NaN) is a later slice.
        df = _frame([1.0, np.nan, 2.0], "float64")
        assert check_inputs(df, owner="Est", outcome="y") is df

    @pytest.mark.parametrize("name", ["CallawaySantAnna", "ImputationDiD", "LPDiD", "TROP"])
    @pytest.mark.parametrize(
        "form",
        ["Int64", "object", "sparse", "object-nan", "sparse-nan", "object-inf", "Float64-inf"],
    )
    def test_missing_markers_refused_by_public_fit(self, name, form):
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

    @pytest.mark.parametrize("dtype", [">i8", ">u8", "<i8", "<u8"])
    def test_non_native_64bit_integers_keep_the_exactness_check(self, dtype):
        df = pd.DataFrame({"y": np.array([0, 2**53], dtype=dtype)})
        out = check_inputs(df, owner="Est", outcome="y")
        np.testing.assert_array_equal(out["y"].to_numpy(), [0.0, 2.0**53])
        bad = pd.DataFrame({"y": np.array([0, 2**53 + 1], dtype=dtype)})
        with pytest.raises(ValueError, match=_exact_error(repr(2**53 + 1))):
            check_inputs(bad, owner="Est", outcome="y")

    @pytest.mark.parametrize("dtype", [">i8", ">u8", "<i8", "<u8"])
    def test_non_native_sparse_integers_keep_the_exactness_check(self, dtype):
        ok = pd.arrays.SparseArray(np.array([0, 1, 2**53], dtype=dtype), fill_value=0)
        out = check_inputs(pd.DataFrame({"y": ok}), owner="Est", outcome="y")
        np.testing.assert_array_equal(out["y"].to_numpy(), [0.0, 1.0, 2.0**53])
        bad = pd.arrays.SparseArray(np.array([0, 1, 2**53 + 1], dtype=dtype), fill_value=0)
        with pytest.raises(ValueError, match=_exact_error(repr(2**53 + 1))):
            check_inputs(pd.DataFrame({"y": bad}), owner="Est", outcome="y")

    @pytest.mark.parametrize("dtype", [">i2", ">u4", ">f4", ">f2"])
    def test_non_native_narrow_dtypes_convert(self, dtype):
        df = pd.DataFrame({"y": np.array([0, 3], dtype=dtype)}, index=[5, 7])
        out = check_inputs(df, owner="Est", outcome="y")
        assert out["y"].dtype == np.float64
        assert list(out.index) == [5, 7]
        np.testing.assert_array_equal(out["y"].to_numpy(), [0.0, 3.0])

    def test_non_native_float32_nan_is_refused_like_native(self):
        df = pd.DataFrame({"y": np.array([1.0, np.nan], dtype=">f4")})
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
        df = pd.DataFrame({"y": np.array([1.0, 2.0], dtype=">f8")})
        out = check_inputs(df, owner="Est", outcome="y")
        assert out["y"].to_numpy().dtype.type is np.float64
        assert out["y"].dtype.isnative
        np.testing.assert_array_equal(out["y"].to_numpy(), [1.0, 2.0])
        assert df["y"].dtype == np.dtype(">f8")  # caller untouched

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("order", [">", "S-longdouble", "=-longdouble"])
    def test_non_native_64bit_float_refuses_non_finite(self, order, bad):
        # Only a native float64 column passes NaN/inf on (IC-03 governs it); a
        # 64-bit float that needs converting is refused like any other.
        if order == ">":
            dtype = np.dtype(">f8")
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
        swapped = df.assign(y=df["y"].to_numpy().astype(">f8"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = diff_diff.ImputationDiD().fit(swapped, **kw).att
        np.testing.assert_allclose(full, 4.0, rtol=1e-9)
        y = df["y"].to_numpy().copy()
        y[(df["unit"] == 0).to_numpy() & (df["time"] == 3).to_numpy()] = bad
        match = _missing_error(1, np.float64(bad).item(), owner="ImputationDiD")
        with pytest.raises(ValueError, match=match):
            diff_diff.ImputationDiD().fit(df.assign(y=y.astype(">f8")), **kw)

    @pytest.mark.parametrize("name", ["ImputationDiD", "SunAbraham", "TwoWayFixedEffects"])
    def test_big_endian_outcome_matches_native_in_public_fit(self, name):
        label, ctor, data, kw = RECIPES[name][0]
        col = _outcome_column(kw)
        expected = _extract(_fit(name, ctor, data.assign(**{col: data[col].astype(float)}), kw))
        swapped = data.assign(**{col: data[col].to_numpy().astype(">f8")})
        got = _extract(_fit(name, ctor, swapped, kw))
        assert got.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(got[key], expected[key], err_msg=key)

    def test_rd_nan_dropped_for_native_refused_for_big_endian(self):
        label, ctor, data, kw = RECIPES["RegressionDiscontinuity"][0]
        native = data.assign(y=data["y"].astype(float))
        native.loc[native.index[0], "y"] = np.nan
        with pytest.warns(UserWarning, match="Dropping 1 row"):
            diff_diff.RegressionDiscontinuity(**ctor).fit(native, **kw)
        swapped = native.assign(y=native["y"].to_numpy().astype(">f8"))
        match = _missing_error(1, float("nan"), owner="RegressionDiscontinuity")
        with pytest.raises(ValueError, match=match):
            diff_diff.RegressionDiscontinuity(**ctor).fit(swapped, **kw)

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
        with pytest.raises(ValueError, match="missing or infinite"):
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
        with pytest.raises(ValueError, match="missing or infinite"):
            check_inputs(
                _frame([1.0, bad, None], dtype),
                owner="Est",
                outcome="y",
                missing_outcome="unobserved",
            )

    @pytest.mark.parametrize("mode", ["refuse", "unobserved"])
    def test_native_float64_passes_unchanged(self, mode):
        df = _frame([1.0, np.nan, np.inf], "float64")
        assert check_inputs(df, owner="Est", outcome="y", missing_outcome=mode) is df

    def test_unknown_mode_is_refused(self):
        with pytest.raises(ValueError, match="missing_outcome"):
            check_inputs(_frame([1.0], "float64"), owner="Est", outcome="y", missing_outcome="x")
