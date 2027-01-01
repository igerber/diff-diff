"""Covariates fit the same whatever their storage (#1043).

A ``bool`` covariate next to a ``float64`` one, Arrow-backed or nullable
columns used to give an ``object`` covariate matrix, and ``CallawaySantAnna``
(panel), ``ImputationDiD``, ``TwoStageDiD`` and ``ChaisemartinDHaultfoeuille``
raised ``TypeError``. Each fit must equal the fit on ``float64`` covariates,
with a missing value read as ``NaN``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    CallawaySantAnna,
    ChaisemartinDHaultfoeuille,
    ImputationDiD,
    TwoStageDiD,
)
from diff_diff.utils import _covariate_matrix, _float_covariates

FT = dict(outcome="y", unit="unit", time="period", first_treat="g")
ESTIMATORS = {
    "cs_dr": (lambda: CallawaySantAnna(), FT),
    "cs_reg": (lambda: CallawaySantAnna(estimation_method="reg"), FT),
    "cs_ipw": (lambda: CallawaySantAnna(estimation_method="ipw"), FT),
    "imputation": (lambda: ImputationDiD(), FT),
    "two_stage": (lambda: TwoStageDiD(), FT),
    "dcdh": (
        lambda: ChaisemartinDHaultfoeuille(),
        dict(outcome="y", unit="unit", time="period", treatment="d", L_max=1),
    ),
}


def _panel(n_units=60, n_periods=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        g = 6 if u < 20 else (8 if u < 30 else 0)
        a = rng.normal()
        for t in range(1, n_periods + 1):
            x1 = rng.normal()
            x2 = bool(rng.random() < 0.5)
            effect = 1.0 if g and t >= g else 0.0
            y = a + 0.2 * t + 0.5 * x1 + 0.3 * x2 + effect + rng.normal()
            rows.append((u, t, g, y, x1, x2))
    d = pd.DataFrame(rows, columns=["unit", "period", "g", "y", "x1", "x2"])
    d["d"] = ((d["g"] > 0) & (d["period"] >= d["g"])).astype(int)
    return d


def _fit(name, frame, covariates=("x1", "x2")):
    make, kw = ESTIMATORS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make().fit(frame, covariates=list(covariates), **kw)


def _att_se(res):
    if hasattr(res, "overall_att"):
        return [res.overall_att, res.overall_se]
    return [res.att, res.se]


def _variants():
    """Storage variants of ``x1``/``x2``, as (id, builder, needs pyarrow)."""
    return [
        ("bool_next_to_float", lambda d: d, False),
        (
            "nullable",
            lambda d: d.assign(x1=d["x1"].astype("Float64"), x2=d["x2"].astype("boolean")),
            False,
        ),
        ("nullable_int", lambda d: d.assign(x2=d["x2"].astype("Int64")), False),
        ("object", lambda d: d.assign(x1=d["x1"].astype(object)), False),
        (
            "arrow",
            lambda d: d.assign(
                x1=d["x1"].astype("double[pyarrow]"), x2=d["x2"].astype("bool[pyarrow]")
            ),
            True,
        ),
    ]


VARIANTS = _variants()


@pytest.mark.parametrize("name", list(ESTIMATORS))
@pytest.mark.parametrize("variant", VARIANTS, ids=[v[0] for v in VARIANTS])
def test_storage_fits_as_float64(name, variant):
    _, build, needs_arrow = variant
    if needs_arrow:
        pytest.importorskip("pyarrow")
    d = _panel()
    ref = _fit(name, d.assign(x2=d["x2"].astype(float)))
    frame = build(d)
    dtypes = frame.dtypes.copy()
    res = _fit(name, frame)
    assert np.isfinite(_att_se(ref)).all()
    np.testing.assert_allclose(_att_se(res), _att_se(ref), rtol=1e-12, atol=0)
    # The caller's frame is left as it was.
    pd.testing.assert_series_equal(frame.dtypes, dtypes)


@pytest.mark.parametrize("name", ["imputation", "two_stage"])
def test_post_fit_steps_read_the_converted_covariates(name):
    pytest.importorskip("pyarrow")
    d = _panel()
    ref = _fit(name, d.assign(x2=d["x2"].astype(float)))
    res = _fit(name, d.assign(x1=d["x1"].astype("double[pyarrow]")))
    es_ref = ref.aggregate("event_study")
    es = res.aggregate("event_study")
    table, table_ref = es.to_dataframe(), es_ref.to_dataframe()
    assert list(table.columns) == list(table_ref.columns)
    numeric = table_ref.select_dtypes("number").columns
    np.testing.assert_allclose(
        table[numeric].to_numpy(dtype=float),
        table_ref[numeric].to_numpy(dtype=float),
        rtol=1e-12,
        atol=0,
        equal_nan=True,
    )
    if name == "imputation":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pre_ref = ref.pretrend_test()
            pre = res.pretrend_test()
        np.testing.assert_allclose(
            [pre["f_stat"], pre["p_value"]], [pre_ref["f_stat"], pre_ref["p_value"]], rtol=1e-12
        )


def _outcome(name, frame):
    """The fit's ATT and SE, or the error it raises."""
    try:
        return ("fit", *_att_se(_fit(name, frame)))
    except (TypeError, ValueError) as err:
        return ("raise", type(err).__name__, str(err))


@pytest.mark.parametrize("name", ["cs_dr", "cs_reg", "imputation", "two_stage"])
@pytest.mark.parametrize("storage", ["Float64", "double[pyarrow]"])
@pytest.mark.parametrize("cell", [(3, 2), (0, 7)], ids=["untreated_row", "treated_row"])
def test_missing_value_reads_as_nan(name, storage, cell):
    # A missing covariate gives what NaN in a float64 column gives: the same
    # estimates, or the same error (ImputationDiD and TwoStageDiD refuse a
    # missing covariate on an untreated row).
    if "pyarrow" in storage:
        pytest.importorskip("pyarrow")
    d = _panel().assign(x2=lambda z: z["x2"].astype(float))
    row = d.index[(d["unit"] == cell[0]) & (d["period"] == cell[1])][0]
    dense = d.copy()
    dense.loc[row, "x1"] = np.nan
    stored = d.assign(x1=d["x1"].astype(storage))
    stored.loc[row, "x1"] = None
    assert stored["x1"].isna().sum() == 1
    ref = _outcome(name, dense)
    res = _outcome(name, stored)
    if ref[0] == "raise":
        assert res == ref
    else:
        assert res[0] == "fit" and np.isfinite(ref[1])
        np.testing.assert_allclose(res[1:], ref[1:], rtol=1e-12, atol=0, equal_nan=True)


def test_dcdh_missing_value_is_refused_as_nan():
    d = _panel().assign(x1=lambda z: z["x1"].astype("Float64"))
    d.loc[5, "x1"] = pd.NA
    with pytest.raises(ValueError, match="contains 1 NaN value"):
        _fit("dcdh", d)


def test_cs_unbalanced_panel_with_bool_covariate():
    # The panel route reindexes each period's covariates onto every unit, so a
    # unit absent in a period gets NaN there.
    d = _panel()
    d = d.drop(d.index[(d["unit"] == 40) & (d["period"] == 3)])
    ref = _fit("cs_dr", d.assign(x2=d["x2"].astype(float)))
    res = _fit("cs_dr", d)
    np.testing.assert_allclose(_att_se(res), _att_se(ref), rtol=1e-12, atol=0)


@pytest.mark.parametrize("with_bool", [False, True], ids=["alone", "next_to_bool"])
def test_dcdh_missing_datetime_control_is_refused(with_bool):
    # A missing date is counted as missing before the control is converted to
    # numbers, which would read NaT as a finite integer.
    d = _panel()
    d["date"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(d["unit"] * 3 + d["period"], unit="D")
    d.loc[(d["unit"] == 0) & (d["period"] == 6), "date"] = pd.NaT
    with pytest.raises(ValueError, match="'date' contains 1 NaN value"):
        _fit("dcdh", d, covariates=["date", "x2"] if with_bool else ["date"])


@pytest.mark.parametrize("name", ["imputation", "two_stage"])
@pytest.mark.parametrize("storage", ["int64", "object_numpy_int", "object_numpy_uint", "Int64"])
def test_cluster_column_used_as_covariate_keeps_its_labels(name, storage):
    # Labels above 2**53 that float64 would merge: the cluster column must keep
    # them when it is also a covariate.
    d = _panel().assign(x2=lambda z: z["x2"].astype(float))
    d["psu"] = 2**53 + d["unit"] // 2
    if storage == "object_numpy_int":
        d["psu"] = pd.Series(list(d["psu"].to_numpy(dtype=np.int64)), dtype=object)
    elif storage == "object_numpy_uint":
        d["psu"] = pd.Series(list(d["psu"].to_numpy(dtype=np.uint64)), dtype=object)
    elif storage == "Int64":
        d["psu"] = d["psu"].astype("Int64")
    d["psu_float"] = d["psu"].astype(float)
    make = ImputationDiD if name == "imputation" else TwoStageDiD
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if storage != "int64":
            # float64 cannot hold these labels, so the column is left as it is:
            # it mixes into an object matrix and the fit raises as before,
            # instead of summing scores over merged clusters.
            with pytest.raises(TypeError):
                make(cluster="psu").fit(d, covariates=["x1", "psu"], **FT)
            return
        both = make(cluster="psu").fit(d, covariates=["x1", "psu"], **FT)
        copy = make(cluster="psu").fit(d, covariates=["x1", "psu_float"], **FT)
    np.testing.assert_allclose([both.att, both.se], [copy.att, copy.se], rtol=1e-12, atol=0)


@pytest.mark.parametrize("storage", ["object_numpy_int", "object_numpy_uint", "Int64"])
def test_inexact_integer_covariate_is_left_unconverted(storage):
    values = [2**53 + 1, 3]
    if storage == "object_numpy_int":
        column = pd.Series([np.int64(v) for v in values], dtype=object)
    elif storage == "object_numpy_uint":
        column = pd.Series([np.uint64(v) for v in values], dtype=object)
    else:
        column = pd.Series(values, dtype="Int64")
    d = pd.DataFrame({"psu": column, "b": [True, False]})
    out = _float_covariates(d, ["psu", "b"])
    assert out["psu"].dtype == d["psu"].dtype
    assert out["psu"].tolist() == d["psu"].tolist()
    assert out["b"].dtype == np.float64


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "survey"])
@pytest.mark.parametrize("with_bool", [False, True], ids=["alone", "next_to_bool"])
def test_dcdh_arrow_nan_value_is_refused(with_bool, weighted):
    # An Arrow column can store NaN as a value, which pandas does not count as
    # missing; it is refused as a missing control, as NaN in float64 is.
    pa = pytest.importorskip("pyarrow")
    from diff_diff import SurveyDesign

    d = _panel()
    row = d.index[(d["unit"] == 0) & (d["period"] == 6)][0]
    x = d["x1"].to_numpy().copy()
    x[row] = np.nan
    stored = pd.arrays.ArrowExtensionArray(pa.array(x, from_pandas=False))
    d["x1"] = pd.Series(stored, index=d.index)
    assert d["x1"].isna().sum() == 0
    make, kw = ESTIMATORS["dcdh"]
    if weighted:
        d["w"] = 1.0 + (d["unit"] % 3)
        kw = dict(kw, survey_design=SurveyDesign(weights="w"))
    with pytest.raises(ValueError, match="'x1' contains 1 NaN value"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            make().fit(d, covariates=["x1", "x2"] if with_bool else ["x1"], **kw)


def test_dcdh_complex_control_with_infinite_part_is_refused():
    d = _panel().assign(x1=lambda z: z["x1"].astype(complex))
    d.loc[5, "x1"] = complex(0, np.inf)
    with pytest.raises(ValueError, match="Inf value"):
        _fit("dcdh", d, covariates=["x1"])


def test_float_covariates_converts_only_what_reads_as_exact_numbers():
    d = pd.DataFrame(
        {
            "i": np.array([2**53 + 1, 3], dtype=np.int64),
            "b": [True, False],
            "big": pd.array([2**53 + 1, 3], dtype="Int64"),
            "f": pd.array([1.5, None], dtype="Float64"),
            "s": pd.array(["a", None], dtype="string"),
        }
    )
    out = _float_covariates(d, ["i", "b", "big", "f", "s"])
    assert out is not d
    assert out["i"].dtype == np.int64 and out["big"].dtype == "Int64"
    assert out["s"].dtype == "string"
    assert out["b"].dtype == np.float64 and out["f"].dtype == np.float64
    assert np.isnan(out["f"].iloc[1])
    # The caller's frame is unchanged, and nothing to convert returns it as is.
    assert d["b"].dtype == bool and d["f"].dtype == "Float64"
    assert _float_covariates(d, ["i"]) is d


def test_all_missing_text_covariate_is_not_read_as_numbers():
    d = _panel().assign(x2=pd.array([None] * 600, dtype="string"))
    with pytest.raises(TypeError):
        _fit("cs_dr", d)


def test_cs_datetime_covariate_is_not_cast():
    # Only real numbers are converted: a datetime covariate raises as before
    # instead of being read as a number.
    d = _panel()
    d["x2"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(d["unit"], unit="D")
    with pytest.raises(TypeError):
        _fit("cs_dr", d)


def test_covariate_matrix():
    frame = pd.DataFrame(
        {
            "b": [True, False, True],
            "f": pd.array([1.5, None, 2.0], dtype="Float64"),
            "o": pd.Series([1, 2.5, None], dtype=object),
        }
    )
    out = _covariate_matrix(frame)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, [[1.0, 1.5, 1.0], [0.0, np.nan, 2.5], [1.0, 2.0, np.nan]])
    text = pd.DataFrame({"f": [1.0, 2.0], "s": ["a", "b"]})
    assert _covariate_matrix(text).dtype == object
    when = pd.DataFrame({"t": pd.to_datetime(["2020-01-01", None])})
    assert _covariate_matrix(when).dtype.kind == "M"


@pytest.mark.parametrize("offset", [0, 2**60], ids=["small_labels", "labels_above_2_53"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "survey"])
@pytest.mark.parametrize("key", ["unit", "period"])
def test_dcdh_key_column_used_as_covariate_keeps_its_labels(key, weighted, offset):
    # The covariate's float64 values must not replace the group or time key:
    # above 2**53 they merge labels, and the survey branch selected the key twice.
    from diff_diff import SurveyDesign

    d = _panel()
    d[key] = d[key] + offset
    d["copy"] = d[key]
    make, kw = ESTIMATORS["dcdh"]
    if weighted:
        d["w"] = 1.0 + (d["unit"] % 3)
        kw = dict(kw, survey_design=SurveyDesign(weights="w"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        both = make().fit(d, covariates=[key, "x2"], **kw)
        copy = make().fit(d, covariates=["copy", "x2"], **kw)
    assert np.isfinite(_att_se(copy)).all()
    np.testing.assert_array_equal(_att_se(both), _att_se(copy))


@pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
def test_cs_cross_section_arrow_dictionary(method):
    pa = pytest.importorskip("pyarrow")
    d = _panel().assign(x2=lambda z: z["x2"].astype(float))
    d["unit"] = np.arange(len(d))
    dense = d.assign(x1=np.round(d["x1"]).astype(np.int64))
    values = pa.array(dense["x1"].to_numpy()).dictionary_encode()
    stored = d.assign(x1=pd.Series(pd.arrays.ArrowExtensionArray(values), index=d.index))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref, res = (
            CallawaySantAnna(panel=False, estimation_method=method).fit(
                frame, covariates=["x1", "x2"], **FT
            )
            for frame in (dense, stored)
        )
    assert np.isfinite(_att_se(ref)).all()
    np.testing.assert_allclose(_att_se(res), _att_se(ref), rtol=1e-12, atol=0)


@pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
@pytest.mark.parametrize("storage", ["float", "arrow null"])
def test_cs_cross_section_covariate_without_any_value_is_refused(method, storage):
    d = _panel()
    d["unit"] = np.arange(len(d))
    if storage == "float":
        d["x1"] = np.nan
    else:
        pa = pytest.importorskip("pyarrow")
        d["x1"] = pd.Series(pd.arrays.ArrowExtensionArray(pa.nulls(len(d))), index=d.index)
    with pytest.raises(ValueError, match="no row has a value in every covariate.*'x1'"):
        CallawaySantAnna(panel=False, estimation_method=method).fit(
            d, covariates=["x1", "x2"], **FT
        )


def test_covariate_matrix_arrow_dictionary_and_null():
    pa = pytest.importorskip("pyarrow")

    def column(values):
        return pd.Series(pd.arrays.ArrowExtensionArray(values))

    frame = pd.DataFrame(
        {
            "i": column(pa.array([1, None, 3]).dictionary_encode()),
            "f": column(pa.array([1.5, 2.5, None]).dictionary_encode()),
            "n": column(pa.nulls(3)),
        }
    )
    out = _covariate_matrix(frame)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(
        out, [[1.0, 1.5, np.nan], [np.nan, 2.5, np.nan], [3.0, np.nan, np.nan]]
    )
    # Text stays text, and integers float64 cannot hold keep their labels.
    text = pd.DataFrame({"s": column(pa.array(["a", None]).dictionary_encode())})
    assert _covariate_matrix(text).dtype == object
    big = pd.DataFrame({"g": column(pa.array([2**53 + 1, 3]).dictionary_encode())})
    assert _float_covariates(big, ["g"]) is big
