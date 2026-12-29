"""An ordered categorical time column gives the results of numbered periods (#1154)."""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from diff_diff import utils

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
# Categories without rows, before, between and after the used ones.
DECLARED = ["none", *MONTHS[:3], "gap", *MONTHS[3:], "later"]


def _numbers(value, depth=0):
    """Every number a result holds, in a fixed order; labels and fit details are left out."""
    if isinstance(value, (bool, int, float, np.bool_, np.number)):
        return [float(value)]
    if isinstance(value, np.ndarray):
        return value.astype(float).ravel().tolist() if value.dtype.kind in "fiub" else []
    if isinstance(value, pd.DataFrame):
        columns = [
            c for c in value if c not in ("t", "month", "back_to_front", "self", "time", "period")
        ]
        return [x for c in columns for x in _numbers(value[c].to_numpy())]
    if isinstance(value, dict):
        return [x for v in value.values() for x in _numbers(v, depth)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _numbers(v, depth)]
    if dataclasses.is_dataclass(value) and depth < 2:
        skip = ("period", "ledger", "snapshot", "groups")
        names = [f.name for f in dataclasses.fields(value)]
        return [
            x
            for n in names
            if not any(s in n for s in skip)
            for x in _numbers(getattr(value, n), depth + 1)
        ]
    return []


@pytest.fixture(scope="module")
def panel():
    """40 units, 8 periods ``t`` with month names; treated from period 3, 5 or never."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame([(u, t) for u in range(40) for t in range(8)], columns=["unit", "t"])
    start = np.repeat([3, 5, 99], [8, 8, 24])[df["unit"]]
    df["d"] = (df["t"] >= start).astype(int)
    df["back"] = df["d"] * (1 - (df["t"] == 7) * (df["unit"] % 2))  # some switch off again
    df["treated"] = (df["unit"] < 8).astype(int)
    df["x"], df["set"], df["w"] = rng.normal(size=len(df)), df["unit"] % 4, 1 + df["unit"] % 3
    noise = rng.normal(size=40)[df["unit"]] + 0.3 * rng.normal(size=len(df))
    df["y"] = df["d"] + 0.5 * df["x"] + 0.3 * df["t"] + noise
    names = [MONTHS[t] for t in df["t"]]
    df["month"] = pd.Categorical(names, categories=DECLARED, ordered=True)
    return df.sample(frac=1, random_state=2)


def _dcdh(init=None, data=lambda df: df, treatment="d", **kw):
    return lambda df, time, label: dd.ChaisemartinDHaultfoeuille(**(init or {})).fit(
        data(df), outcome="y", unit="unit", time=time, treatment=treatment, **kw
    )


def _block(df):
    """One treated cohort (period 3) and the never-treated units."""
    return df[~df["unit"].between(8, 15)]


def _sdid(named_post=True, **kw):
    init = {"seed": 1, "n_bootstrap": 20, "variance_method": kw.pop("variance", "placebo")}
    return lambda df, time, label: dd.SyntheticDiD(**init).fit(
        _block(df),
        outcome="y",
        treatment="treated",
        unit="unit",
        time=time,
        **({"post_periods": label(3, 8)} if named_post else {}),
        **kw,
    )


def _trop(method):
    grids = {"lambda_time_grid": [0, 0.5], "lambda_unit_grid": [0, 0.5], "lambda_nn_grid": [1e10]}
    return lambda df, time, label: dd.TROP(method=method, n_bootstrap=5, seed=1, **grids).fit(
        _block(df), outcome="y", treatment="d", unit="unit", time=time
    )


def _with_gaps(df):
    return df[~(df["unit"].isin([1, 20]) & (df["t"] == 4))]


def _ending_early(df):
    return df[~((df["unit"] % 5 == 0) & (df["t"] >= 6))]


SURVEY = dd.SurveyDesign(weights="w", strata="set")
CALLS = {
    "dCDH": _dcdh(),
    "dCDH horizons": _dcdh(L_max=3),
    "dCDH bootstrap": _dcdh({"n_bootstrap": 30, "seed": 1}, L_max=2),
    "dCDH units with a gap": _dcdh(data=_with_gaps, L_max=2),
    "dCDH units ending early": _dcdh(data=_ending_early, L_max=3),
    "dCDH covariates": _dcdh(L_max=2, covariates=["x"]),
    "dCDH trends": _dcdh(L_max=2, trends_linear=True),
    "dCDH sets": _dcdh(L_max=2, trends_nonparam="set"),
    "dCDH paths": _dcdh({"by_path": 2}, L_max=2),
    "dCDH heterogeneity": _dcdh(L_max=2, heterogeneity="set"),
    "dCDH design 2": _dcdh({"drop_larger_lower": False}, treatment="back", L_max=2, design2=True),
    "dCDH survey": _dcdh(L_max=2, survey_design=SURVEY),
    "SDID default periods": _sdid(named_post=False),
    "SDID": _sdid(),
    "SDID covariates": _sdid(covariates=["x"]),
    "SDID bootstrap": _sdid(variance="bootstrap"),
    "SDID jackknife": _sdid(variance="jackknife"),
    "TROP local": _trop("local"),
    "TROP global": _trop("global"),
    "SyntheticControl": lambda df, time, label: dd.SyntheticControl().fit(
        df[(df["unit"] == 0) | (df["unit"] >= 16)],
        outcome="y",
        treatment="d",
        unit="unit",
        time=time,
        predictors=["x"],
        predictor_window=label(1, 3),
    ),
    "robust trend check": lambda df, time, label: utils.check_parallel_trends_robust(
        df, "y", time, "treated", unit="unit", seed=1
    ),
    "equivalence test": lambda df, time, label: utils.equivalence_test_trends(
        df, "y", time, "treated", unit="unit"
    ),
    "placebo timing": lambda df, time, label: dd.placebo_timing_test(
        _block(df),
        outcome="y",
        treatment="treated",
        time=time,
        fake_treatment_period=label(2, 3)[0],
    ),
    "placebo group": lambda df, time, label: dd.placebo_group_test(
        _block(df), outcome="y", time=time, unit="unit", fake_treated_units=[17, 18, 19, 20]
    ),
    "rank_control_units": lambda df, time, label: dd.rank_control_units(
        _block(df),
        unit_column="unit",
        time_column=time,
        outcome_column="y",
        treatment_column="treated",
    ),
    "balance_panel": lambda df, time, label: dd.balance_panel(
        _with_gaps(df)[["unit", time, "y", "x"]],
        unit_column="unit",
        time_column=time,
        method="fill",
    ).sort_values(["unit", time])[["y", "x"]],
}


def _run(call, df, time):
    values = list(range(8)) if time == "t" else MONTHS
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call(df, time, lambda a, b: values[a:b])
    kinds = sorted(w.category.__name__ for w in caught if "Deprec" not in w.category.__name__)
    return result, kinds


@pytest.mark.parametrize("name", CALLS)
def test_ordered_months_give_the_results_of_numbered_periods(panel, name):
    (months, kinds), (numbers, expected_kinds) = (
        _run(CALLS[name], panel, time) for time in ("month", "t")
    )
    got, expected = _numbers(months), _numbers(numbers)
    assert np.isfinite(expected).sum() >= 5
    # SyntheticControl's optimizer repeats itself only to about 1e-7 on the same data
    rtol = 1e-5 if name == "SyntheticControl" else 1e-9
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=rtol / 10)
    assert kinds == expected_kinds  # no extra warning


UNORDERED = {
    **{k: CALLS[k] for k in ("dCDH", "dCDH horizons", "SDID default periods", "TROP local")},
    **{k: CALLS[k] for k in CALLS if "SDID" not in k and "dCDH" not in k and "TROP" not in k},
    "summarize_did_data": lambda df, time, label: dd.summarize_did_data(
        df, outcome="y", treatment="treated", time=time
    ),
    **{
        f"{check.__name__}, unit={unit}": lambda df, time, label, check=check, unit=unit: check(
            df,
            "y",
            time,
            "treated",
            unit=unit,
            **({"seed": 1} if check is utils.check_parallel_trends_robust else {}),
        )
        for check in (utils.check_parallel_trends_robust, utils.equivalence_test_trends)
        for unit in ("unit", None)
        if unit is None or check is utils.equivalence_test_trends
    },
    "check_parallel_trends": lambda df, time, label: utils.check_parallel_trends(
        df, "y", time, "treated"
    ),
}


@pytest.mark.parametrize("name", UNORDERED)
def test_unordered_categories_sort_by_value(panel, name):
    """The categories are listed backwards, but nothing says that this is their order."""
    df = panel.assign(back_to_front=pd.Categorical(panel["t"], categories=range(9, -1, -1)))
    values = list(range(8))
    got, expected = (
        UNORDERED[name](df, time, lambda a, b: values[a:b]) for time in ("back_to_front", "t")
    )
    np.testing.assert_allclose(_numbers(got), _numbers(expected), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(
    "check", [utils.check_parallel_trends_robust, utils.equivalence_test_trends]
)
def test_trend_checks_without_units_leave_out_unused_months(panel, check):
    robust = check is utils.check_parallel_trends_robust
    kw = {"seed": 1} if robust else {"equivalence_margin": 0.5}
    got, expected = (check(panel, "y", time, "treated", **kw) for time in ("month", "t"))
    np.testing.assert_allclose(_numbers(got), _numbers(expected), rtol=1e-9)
    # Without units the robust check reports distances only (#1206).
    withheld = {"wasserstein_p_value", "ks_p_value"} if robust else set()
    assert {k for k, v in got.items() if np.isnan(_numbers(v)).any()} == withheld


@pytest.mark.parametrize("time", ["month", "t"])
def test_check_parallel_trends_without_treated_rows_before_treatment(panel, time):
    df = panel[(panel["treated"] == 0) | (panel["t"] >= 5)]
    res = utils.check_parallel_trends(df, "y", time, "treated")
    # No period has both groups, so nothing is left to fit a trend on, for either group: the
    # slopes describe the periods the groups share.
    slopes = [res[k] for k in ("treated_trend", "control_trend", "trend_difference")]
    assert np.isnan([*slopes, res["p_value"]]).all()
    assert res["parallel_trends_plausible"] is None


def test_time_column_named_self(panel):
    """A name that is also a pandas argument."""
    df = panel.assign(back_to_front=pd.Categorical(panel["t"], categories=range(9, -1, -1)))
    df = df.rename(columns={"back_to_front": "self"})
    values = list(range(8))
    for name in ("dCDH", "placebo timing", "check_parallel_trends"):
        got, expected = (UNORDERED[name](df, c, lambda a, b: values[a:b]) for c in ("self", "t"))
        np.testing.assert_allclose(_numbers(got), _numbers(expected), rtol=1e-9)
    kw = dict(unit="unit", treatment="d", outcome="y")
    assert dd.profile_panel(df, time="self", **kw) == dd.profile_panel(df, time="t", **kw)


def test_dcdh_with_an_unused_group_category(panel):
    df = panel.assign(group=pd.Categorical(panel["unit"], categories=range(41)))
    fits = [
        dd.ChaisemartinDHaultfoeuille().fit(
            df, outcome="y", unit=unit, time="month", treatment="d", L_max=2
        )
        for unit in ("group", "unit")
    ]
    assert (fits[0].att, fits[0].se) == pytest.approx((fits[1].att, fits[1].se), rel=1e-12)


def test_dcdh_reports_the_month_names_in_order(panel):
    res = _run(_dcdh(L_max=2), panel, "month")[0]
    assert list(res.time_periods) == MONTHS
    table = res.to_dataframe(level="per_period")["period"].tolist()
    assert len(table) > 1 and table == [m for m in MONTHS if m in table]


@pytest.mark.parametrize("ordered", [True, False])
def test_dcdh_reads_treatment_paths_in_the_order_of_the_periods(panel, ordered):
    """Unordered categories sort by label, whatever order they are listed in."""
    names = MONTHS if ordered else sorted(MONTHS)
    listed = MONTHS if ordered else MONTHS[::-1]
    df = panel.assign(
        when=pd.Categorical([names[t] for t in panel["t"]], categories=listed, ordered=ordered)
    )
    call = _dcdh(L_max=2, treatment="back")
    got, expected = (_numbers(_run(call, df, time)[0]) for time in ("when", "t"))
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-10)


def test_twowayfeweights_with_ordered_months(panel):
    fits = [
        dd.twowayfeweights(panel, outcome="y", unit="unit", time=time, treatment="d")
        for time in ("month", "t")
    ]
    for name in ("beta_fe", "sigma_fe", "fraction_negative"):
        assert getattr(fits[0], name) == pytest.approx(getattr(fits[1], name), rel=1e-9)


@pytest.mark.parametrize("ordered", [True, False])
def test_profile_panel_counts_only_cohorts_with_units(panel, ordered):
    names = MONTHS if ordered else sorted(MONTHS)
    listed = [*names, "unused"]
    df = panel.assign(
        when=pd.Categorical([names[t] for t in panel["t"]], categories=listed, ordered=ordered)
    )
    got, expected = (
        dd.profile_panel(df, unit="unit", time=time, treatment="d", outcome="y").to_dict()
        for time in ("when", "t")
    )
    assert got["cohort_sizes"] == {names[3]: 8, names[5]: 8}
    assert (got["first_treatment_period"], got["last_treatment_period"]) == (names[3], names[5])
    differ = {k for k in expected if got[k] != expected[k]}
    assert differ <= {"cohort_sizes", "first_treatment_period", "last_treatment_period"}


def test_check_parallel_trends_measures_time_in_declared_steps(panel):
    """The unused category between March and April is a month without data."""
    df = panel.assign(step=panel["t"] + (panel["t"] >= 3))
    for pre in (3, 6):
        got, expected = (
            utils.check_parallel_trends(df, "y", time, "treated", pre_periods=values[:pre])
            for time, values in (("month", MONTHS), ("step", sorted(df["step"].unique())))
        )
        np.testing.assert_allclose(_numbers(got), _numbers(expected), rtol=1e-9)


def test_balance_panel_keeps_the_declared_order(panel):
    res = dd.balance_panel(
        _with_gaps(panel)[["unit", "month", "y"]],
        unit_column="unit",
        time_column="month",
        method="outer",
    )
    assert res["month"].dtype == panel["month"].dtype
    assert len(res) == 320


def test_summarize_did_data_labels_pre_and_post_in_order(panel):
    two = _block(panel)[lambda df: df["t"].isin([2, 3])]  # Mar, Apr: alphabetically reversed
    got, expected = (
        dd.summarize_did_data(two, outcome="y", treatment="treated", time=time)
        for time in ("month", "t")
    )
    pd.testing.assert_frame_equal(got.reset_index(drop=True), expected.reset_index(drop=True))
    assert list(got.index) == list(expected.index)


TREND_CHECKS = [
    lambda df, **kw: utils.check_parallel_trends_robust(df, "y", "when", "treated", seed=1, **kw),
    lambda df, **kw: utils.equivalence_test_trends(df, "y", "when", "treated", **kw),
]


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("check", TREND_CHECKS, ids=["robust", "equivalence"])
def test_trend_checks_without_units_compare_equal_spans(check, ordered):
    """The treated group is seen every second period; both groups follow the same path."""
    df = pd.DataFrame(
        [(g, u, t) for g in (0, 1) for u in range(3) for t in range(8)],
        columns=["treated", "u", "t"],
    )
    df["y"] = 1.0 * df["t"] + 0.1 * df["t"] ** 2 + df["u"]
    months = pd.Categorical([MONTHS[t] for t in df["t"]], categories=MONTHS, ordered=True)
    df["when"] = months if ordered else df["t"]
    periods = MONTHS if ordered else list(range(8))
    gaps = df[(df["treated"] == 0) | (df["t"] % 2 == 0)]
    with pytest.warns(UserWarning, match="4 of 8 periods have outcomes for only one group"):
        res = check(gaps, pre_periods=periods)
    assert res["mean_difference"] == pytest.approx(0, abs=1e-12)
    # two shared periods give one change: no verdict
    few = df[(df["treated"] == 0) | df["t"].isin([0, 2])]
    with pytest.warns(UserWarning, match="6 of 8 periods"):
        res = check(few, pre_periods=periods)
    assert "Insufficient data" in res["error"]
    if "se_difference" in res:  # the difference itself is known, its error is not
        assert res["mean_difference"] == pytest.approx(0, abs=1e-12)
        assert np.isnan(res["se_difference"]) and res["equivalent"] is None
    else:
        assert np.isnan(res["mean_difference"]) and res["parallel_trends_plausible"] is None
    with pytest.warns(UserWarning) as caught:  # what the checks assume without units
        check(df, pre_periods=periods)
    assert not any("only one group" in str(w.message) for w in caught)


@pytest.mark.parametrize("check", TREND_CHECKS, ids=["robust", "equivalence"])
def test_unit_trends_compare_the_same_intervals(check):
    df = pd.DataFrame(
        [(u, t) for u in range(4) for t in range(8) if u < 2 or t % 2 == 0],
        columns=["unit", "t"],
    )
    df["treated"] = (df["unit"] >= 2).astype(int)
    df["y"] = df["t"] ** 2 + df["unit"]
    df["when"] = pd.Categorical([MONTHS[t] for t in df["t"]], categories=DECLARED, ordered=True)
    with pytest.warns(UserWarning, match="4 of 8 periods"):
        result = check(df, unit="unit", pre_periods=MONTHS)
    assert result["mean_difference"] == pytest.approx(0)


def test_unit_trends_skip_gaps_and_changes_without_a_comparison():
    # At t=1 the treated units switch, so neither interval touching it has a treated pair.
    df = pd.DataFrame(
        [(0, 0, t) for t in range(5)] + [(1, 1, 0), (1, 1, 2), (1, 1, 3), (2, 1, 1), (2, 1, 4)],
        columns=["unit", "treated", "t"],
    )
    df["y"] = df["t"] ** 2
    sample = utils._trend_sample(df, "y", "t", "treated", "unit", range(5), "check")
    assert sample.labels == [0, 1, 2, 3, 4]
    changes = utils._consecutive_changes(sample)
    np.testing.assert_array_equal(changes.value[~changes.treated], [1, 3, 5, 7])
    np.testing.assert_array_equal(changes.value[changes.treated], [5])
    # Unit 2 seen only once cannot show a change: it leaves, and period 1 with it, so the
    # changes run from 0 to 2 and from 2 to 3 in both groups.
    once = df[df["t"] < 4]
    with pytest.warns(UserWarning, match="fewer than two of the periods"):
        sample = utils._trend_sample(once, "y", "t", "treated", "unit", range(4), "check")
    changes = utils._consecutive_changes(sample)
    np.testing.assert_array_equal(changes.value[~changes.treated], [4, 5])
    np.testing.assert_array_equal(changes.value[changes.treated], [4, 5])


UNDATED = {
    **{k: CALLS[k] for k in ("SDID", "TROP local", "TROP global", "SyntheticControl")},
    "placebo timing": lambda df, time, label: dd.placebo_timing_test(
        df, outcome="y", treatment="treated", time=time, fake_treatment_period=label(1, 2)[0]
    ),
    "placebo group": lambda df, time, label: dd.placebo_group_test(
        df, outcome="y", time=time, unit="unit", fake_treated_units=[17, 18, 19]
    ),
    "balance inner": lambda df, time, label: dd.balance_panel(df, "unit", time),
    "balance outer": lambda df, time, label: dd.balance_panel(df, "unit", time, method="outer"),
    "balance fill": lambda df, time, label: dd.balance_panel(df, "unit", time, method="fill"),
    "check_parallel_trends": lambda df, time, label: utils.check_parallel_trends(
        df, "y", time, "treated"
    ),
}


@pytest.mark.parametrize("name", UNDATED)
def test_a_row_without_a_month_is_refused(panel, name):
    extra = panel[(panel["unit"] == 30) & (panel["t"] == 0)].copy()
    extra["month"] = np.nan
    df = pd.concat([panel, extra], ignore_index=True)
    df["month"] = df["month"].astype(panel["month"].dtype)
    with pytest.raises(ValueError, match="olumn 'month' (has 1|contains) missing"):
        UNDATED[name](df, "month", lambda a, b: MONTHS[a:b])


@pytest.mark.parametrize("time", ["month", "t"])
def test_a_missing_value_in_pre_periods_selects_no_rows(panel, time):
    extra = panel[(panel["unit"] == 0) & (panel["t"] == 0)].assign(y=1000.0)
    extra[time] = np.nan
    df = pd.concat([panel, extra], ignore_index=True)
    df[time] = df[time].astype(panel[time].dtype if time == "month" else float)
    pre = MONTHS[:3] if time == "month" else [0, 1, 2]
    checks = {
        utils.check_parallel_trends: [{}],
        utils.check_parallel_trends_robust: [{"seed": 1}, {"seed": 1, "unit": "unit"}],
        utils.equivalence_test_trends: [{}, {"unit": "unit"}],
    }
    for check, options in checks.items():
        for kw in options:
            got = check(df, "y", time, "treated", pre_periods=[*pre, np.nan], **kw)
            expected = check(panel, "y", time, "treated", pre_periods=pre, **kw)
            np.testing.assert_allclose(_numbers(got), _numbers(expected), rtol=1e-12)


def test_profile_panel_with_categorical_units():
    """One unit adopts in the fourth of six months, one never."""
    df = pd.DataFrame([(u, t) for u in ("a", "b") for t in range(6)], columns=["unit", "t"])
    df["d"] = ((df["unit"] == "a") & (df["t"] >= 3)).astype(int)
    df["y"] = np.arange(12.0)
    df["unit"] = pd.Categorical(df["unit"])
    names = [MONTHS[t] for t in df["t"]]
    df["month"] = pd.Categorical(names, categories=MONTHS, ordered=True)
    for time, start in (("month", MONTHS[3]), ("t", 3)):
        res = dd.profile_panel(df, unit="unit", time=time, treatment="d", outcome="y")
        assert res.cohort_sizes == {start: 1}
        assert (res.min_pre_periods, res.min_post_periods) == (3, 3)
