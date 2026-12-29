"""Event-study periods follow the declared order of an ordered categorical (#1147)."""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import HonestDiD, PreTrendsPower, SurveyDesign, TwoWayFixedEffects

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
WINTER = [10, 11, 12, 1, 2, 3]
CONLEY = dict(
    vcov_type="conley",
    conley_coords=("a", "b"),
    conley_cutoff_km=60.0,
    conley_metric="euclidean",
    conley_lag_cutoff=2,
)


@pytest.fixture(scope="module")
def panel():
    """40 units, 6 periods ``t``; treatment from the fourth; a few rows missing."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame([(u, t) for u in range(40) for t in range(6)], columns=["unit", "t"])
    df["treated"] = (df["unit"] < 20).astype(int)
    df["x"] = rng.normal(size=len(df))
    df["y"] = df["treated"] * (df["t"] >= 3) + 0.3 * df["x"] + rng.normal(size=len(df))
    df["group"], df["stratum"], df["w"] = df["unit"] % 10, df["unit"] % 2, 1.0 + df["unit"] % 3
    place = rng.uniform(0, 100, (40, 2))
    df["a"], df["b"] = place[df["unit"], 0], place[df["unit"], 1]
    for k in range(10):
        df[f"rep{k}"] = df["w"] * rng.uniform(0.5, 1.5, 40)[df["unit"]]
    return df.drop(index=[7, 50, 121]).reset_index(drop=True)


def _fit(df, labels, *, unused=None, est=None, post=3, **kw):
    """Fit with the periods named ``labels``; no reference period is passed."""
    values = [labels[t] for t in df["t"]]
    if labels != list(range(6)):
        cats = labels if unused is None else [unused, *labels[:2], f"{unused}2", *labels[2:]]
        values = pd.Categorical(values, categories=cats, ordered=True)
    return TwoWayFixedEffects(**(est or {})).fit(
        df.assign(when=values),
        outcome="y",
        treatment="treated",
        unit="unit",
        time="when",
        event_study=True,
        post_periods=labels[-post:],
        **kw,
    )


def _numbers(surface):
    return surface.to_dataframe().drop(columns="event_time")


SURVEY = SurveyDesign(weights="w", strata="stratum", psu="unit")
REPLICATE = SurveyDesign(
    weights="w", replicate_weights=[f"rep{k}" for k in range(10)], replicate_method="BRR"
)


@pytest.mark.parametrize("spec", ["within", "pooled"])
@pytest.mark.parametrize("labels", [MONTHS, WINTER], ids=["months", "winter"])
@pytest.mark.parametrize(
    "est, kw",
    [
        ({}, {}),
        ({"vcov_type": "classical"}, {}),
        ({"vcov_type": "hc2"}, {}),
        ({"vcov_type": "hc2_bm"}, {}),
        ({"vcov_type": "hc2_bm", "cluster": "group"}, {}),
        (CONLEY, {}),
        ({}, {"covariates": ["x"]}),
        ({}, {"survey_design": SURVEY}),
        ({}, {"survey_design": REPLICATE}),
    ],
    ids=["hc1", "classical", "hc2", "bm", "bm-cluster", "conley", "cov", "survey", "replicate"],
)
def test_same_as_numbered_periods(panel, spec, labels, est, kw):
    ref = _fit(panel, list(range(6)), est=est, spec=spec, **kw)
    res = _fit(panel, labels, est=est, spec=spec, **kw)
    assert ref.reference_period == 2
    assert res.reference_period == labels[2]
    assert res.event_time.tolist() == labels
    pd.testing.assert_frame_equal(_numbers(res), _numbers(ref), check_exact=True)
    if ref.vcov is not None:
        np.testing.assert_array_equal(res.vcov, ref.vcov)
        assert res.vcov_index.tolist() == [labels[t] for t in ref.vcov_index]


@pytest.mark.parametrize("spec", ["within", "pooled"])
def test_unused_category_adds_no_period(panel, spec):
    ref = _fit(panel, MONTHS, spec=spec)
    res = _fit(panel, MONTHS, unused="Dec", spec=spec)
    assert res.event_time.tolist() == MONTHS and res.reference_period == "Mar"
    pd.testing.assert_frame_equal(_numbers(res), _numbers(ref), check_exact=True)


def test_labels_without_a_declared_order_sort_by_value(panel):
    names = panel["t"].map(dict(enumerate(MONTHS)))
    for column in (names, pd.Categorical(names, categories=MONTHS)):
        res = TwoWayFixedEffects().fit(
            panel.assign(when=column),
            outcome="y",
            treatment="treated",
            unit="unit",
            time="when",
            event_study=True,
            post_periods=MONTHS[3:],
        )
        assert res.event_time.tolist() == sorted(MONTHS)


def test_mixed_labels_keep_their_type(panel):
    labels = [1, 2, "base", 4, 5, "last"]
    res = _fit(panel, labels)
    assert res.event_time.tolist() == labels and res.reference_period == "base"
    pd.testing.assert_frame_equal(_numbers(res), _numbers(_fit(panel, list(range(6)))))


@pytest.mark.parametrize("labels", [MONTHS, WINTER], ids=["months", "winter"])
@pytest.mark.parametrize("copied", [False, True])
def test_honest_did_uses_the_declared_order(panel, labels, copied):
    ref = HonestDiD(method="relative_magnitude", M=1.0).fit(_fit(panel, list(range(6))))
    surface = _fit(panel, labels)
    if copied:
        surface = dataclasses.replace(surface)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a declared order needs no string-label warning
        res = HonestDiD(method="relative_magnitude", M=1.0).fit(surface)
    assert (res.ci_lb, res.ci_ub) == (ref.ci_lb, ref.ci_ub)
    assert res.pre_periods_used == labels[:2]
    assert res.post_periods_used == labels[3:]


def _calendar_without(df, position):
    """The month labels, with one declared month that no row has."""
    cats = [*MONTHS[:position], "gap", *MONTHS[position:]]
    return df.assign(
        when=pd.Categorical([MONTHS[t] for t in df["t"]], categories=cats, ordered=True)
    )


def _fit_months(df, periods):
    df = df[df["t"].isin(periods)]
    return TwoWayFixedEffects().fit(
        df,
        outcome="y",
        treatment="treated",
        unit="unit",
        time="when",
        event_study=True,
        post_periods=[m for t, m in enumerate(MONTHS) if t >= 3 and t in periods],
    )


@pytest.mark.parametrize("method", ["smoothness", "relative_magnitude"])
@pytest.mark.parametrize("position", range(7))
def test_honest_did_refuses_a_gap_in_the_declared_calendar(panel, method, position):
    surface = _fit_months(_calendar_without(panel, position), range(6))
    honest = HonestDiD(method=method, M=1.0)
    if 0 < position < 6:
        for fitted in (surface, dataclasses.replace(surface)):
            with pytest.raises(ValueError, match=r"evenly spaced periods.*\['gap'\]"):
                honest.fit(fitted)
    else:  # an unused month before or after the sample leaves no gap
        res, ref = honest.fit(surface), honest.fit(_fit(panel, MONTHS))
        assert (res.ci_lb, res.ci_ub) == (ref.ci_lb, ref.ci_ub)


@pytest.mark.parametrize("method", ["smoothness", "relative_magnitude"])
def test_honest_did_finds_the_category_of_a_rounded_label(panel, method):
    """The label array holds these integers as floats, which changes the first."""
    honest = HonestDiD(method=method, M=1.0)
    res = honest.fit(_fit(panel, [-(2**53 + 1), -2, -1, 0, 2, 2**63]))
    ref = honest.fit(_fit(panel, MONTHS))
    assert (res.ci_lb, res.ci_ub) == (ref.ci_lb, ref.ci_ub)


def test_honest_did_accepts_evenly_spaced_declared_periods(panel):
    df = _calendar_without(panel, 6)
    honest = HonestDiD(method="smoothness", M=0.5)
    res = honest.fit(_fit_months(df, [0, 2, 4]))  # every second month
    dropped = df[df["t"].isin([0, 2, 4])].copy()
    dropped["when"] = dropped["when"].cat.remove_unused_categories()
    ref = honest.fit(_fit_months(dropped, [0, 2, 4]))
    assert (res.ci_lb, res.ci_ub) == (ref.ci_lb, ref.ci_ub)
    with pytest.raises(ValueError, match=r"\['Apr'\]"):
        honest.fit(_fit_months(df, [0, 1, 2, 4, 5]))


def _dates(*args, **kw):
    return list(pd.date_range(*args, **kw))


EVEN = {
    "years": [2000, 2001, 2002, 2003, 2004, 2005],
    "every second year": [2000, 2002, 2004, 2006, 2008, 2010],
    "year strings": ["2000", "2001", "2002", "2003", "2004", "2005"],
    "rounded months": [2003.83, 2003.92, 2004.0, 2004.08, 2004.17, 2004.25],
    "YYYYMM": [202311, 202312, 202401, 202402, 202403, 202404],
    "every second YYYYMM": [202309, 202311, 202401, 202403, 202405, 202407],
    "YYYYQ": [20233, 20234, 20241, 20242, 20243, 20244],
    "YYYYWW": [202050, 202051, 202052, 202053, 202101, 202102],
    "YYYYMMDD": [20231229, 20231230, 20231231, 20240101, 20240102, 20240103],
    "YYYYMMDD months": [20231101, 20231201, 20240101, 20240201, 20240301, 20240401],
    "Period": list(pd.period_range("2023-11", periods=6, freq="M")),
    "month starts": _dates("2023-11-01", periods=6, freq="MS"),
    "month ends": [d - pd.Timedelta(days=1) for d in _dates("2023-11-01", periods=6, freq="MS")],
    "last business days": list(
        pd.bdate_range("2023-01-01", "2023-12-31").to_series().groupby(lambda d: d.month).max()[:6]
    ),
    "quarters": _dates("2023-01-01", periods=6, freq="QS"),
    "leap years": _dates("2019-01-01", periods=6, freq="YS"),
    "weekdays": list(pd.bdate_range("2024-01-03", periods=6)),
    "clock change": _dates("2024-03-08", periods=6, freq="D", tz="America/New_York"),
    "timedeltas": list(pd.timedelta_range("1D", periods=6)),
    "ISO months": ["2023-11", "2023-12", "2024-01", "2024-02", "2024-03", "2024-04"],
    "ISO days": [
        "2023-12-29",
        "2023-12-30",
        "2023-12-31",
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
    ],
    "quarter strings": ["2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4"],
    "30th or month end": [pd.Timestamp(2023, 11, 30) + pd.DateOffset(months=k) for k in range(6)],
    "third Fridays": _dates("2024-01-01", periods=6, freq="WOM-3FRI"),
    "last Fridays": _dates("2024-01-01", periods=6, freq=pd.offsets.LastWeekOfMonth(weekday=4)),
    "hours": _dates("2024-01-03 08:00", periods=6, freq="h"),
    "weekend hours": _dates("2024-01-06 08:00", periods=6, freq="h"),
    "month starts at 9:30": _dates("2023-11-01 09:30", periods=6, freq="MS"),
    "autumn clock change": _dates("2024-11-03", periods=6, freq="h", tz="America/New_York"),
    "old ISO months": ["1750-11", "1750-12", "1751-01", "1751-02", "1751-03", "1751-04"],
    "ISO weeks": ["2020-51", "2020-52", "2020-53", "2021-01", "2021-02", "2021-03"],
    "names": ["a", "b", "c", "d", "e", "f"],
}


@pytest.mark.parametrize("kind", EVEN)
def test_honest_did_accepts_consecutive_periods(panel, kind):
    honest = HonestDiD(method="smoothness", M=0.5)
    ref = honest.fit(_fit(panel, list(range(6))))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The event-study container carries STRING")
        res = honest.fit(_fit_plain(panel, EVEN[kind], range(6)))
    assert (res.ci_lb, res.ci_ub) == (ref.ci_lb, ref.ci_ub)


def _fit_plain(df, labels, periods):
    df = df[df["t"].isin(periods)]
    return TwoWayFixedEffects().fit(
        df.assign(when=[labels[t] for t in df["t"]]),
        outcome="y",
        treatment="treated",
        unit="unit",
        time="when",
        event_study=True,
        post_periods=[labels[t] for t in periods if t >= 3],
    )


@pytest.mark.parametrize("method", ["smoothness", "relative_magnitude"])
@pytest.mark.parametrize("missing", [1, 2, 3, 4])
@pytest.mark.parametrize("kind", [k for k in EVEN if k != "names"])
def test_honest_did_refuses_a_skipped_period(panel, kind, missing, method):
    labels = EVEN[kind]
    surface = _fit_plain(panel, labels, [t for t in range(6) if t != missing])
    step = f"{surface.event_time[missing - 1]} to {surface.event_time[missing]}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="evenly spaced periods") as err:
            HonestDiD(method=method, M=1.0).fit(surface)
    assert f"shortest one: {step}. If" in str(err.value)


@pytest.mark.parametrize("form", ["ISO", "code", "Period"])
def test_honest_did_reads_months_as_months(panel, form):
    """These uneven months would be 52 ISO weeks apart."""
    months = ["2018-05", "2019-05", "2020-05", "2021-04", "2022-04", "2023-04"]
    labels = {
        "ISO": months,
        "code": [int(m.replace("-", "")) for m in months],
        "Period": [pd.Period(m, freq="M") for m in months],
    }[form]
    surface = _fit_plain(panel, labels, range(6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="evenly spaced periods"):
            HonestDiD(method="smoothness", M=0.0).fit(surface)


@pytest.mark.parametrize("method", ["smoothness", "relative_magnitude", "combined"])
@pytest.mark.parametrize(
    "labels",
    [
        ["2023-11", "2023-12", "2024-01-01", "2024-02-01", "2024-03", "2024-04"],
        ["2024-01", "2024-01-02", "2024-01-03", "2024-01-05", "2024-01-06", "2024-01-07"],
        ["202310", "202311", "202312", "2024-02", "2024-03", "2024-04"],
        ["20223", "20224", "2023Q2", "2023Q3", "2023Q4", "2024Q1"],
        ["2023", "2023-02", "2023-03", "2023-04", "2023-05", "2023-06"],
        ["2023-Q1", "2023-Q2", "2023-Q3", "2023-Q4", "2024", "2024-Q2"],
        ["2022-Q3", "2022-Q4", "2023Q1", "2023Q2", "2023Q3", "2023Q4"],
    ],
)
def test_honest_did_refuses_mixed_date_formats(panel, labels, method):
    surface = _fit_plain(panel, labels, range(6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=f"different date formats: {', '.join(labels)}"):
            HonestDiD(method=method, M=0.5).fit(surface)


@pytest.mark.parametrize("kind", [int, str])
@pytest.mark.parametrize(
    "codes",
    [
        [202301, 202351, 202401, 202451, 202501, 202551],  # steps of 50 and 2 weeks
        [20240103, 20240210, 20240317, 20240424, 20240531],  # 38, 36, 38 and 37 days
    ],
)
def test_long_steps_compares_codes_as_dates(codes, kind):
    """The codes themselves are evenly spaced numbers."""
    from diff_diff.honest_did import _long_steps

    assert _long_steps([kind(c) for c in codes])


def test_long_steps_beyond_the_nanosecond_range():
    from diff_diff.honest_did import _long_steps

    months = [np.datetime64(f"16{y:02d}-{m:02d}-01", "s") for y in (0, 1) for m in range(1, 13)]
    days = [np.timedelta64(120_000 + k, "D").astype("timedelta64[s]") for k in range(6)]
    mondays = [
        np.datetime64(f"10001-{m:02d}-{d:02d}", "s")
        for m, d in ((1, 1), (2, 5), (3, 5), (4, 2), (5, 7), (6, 4))
    ]
    for labels in (months, days, mondays):
        assert _long_steps(labels) == []
        assert _long_steps([*labels[:2], *labels[3:]]) == [(labels[1], labels[3])]


def test_honest_did_ignores_skipped_periods_outside_the_ones_used(panel):
    """Only the steps between the periods used count: the first period has no estimate."""
    surface = _fit_plain(panel, [1990, 2001, 2002, 2003, 2004, 2005], range(6))
    honest = HonestDiD(method="smoothness", M=0.5)
    with pytest.raises(ValueError, match="1990 to 2001"):
        honest.fit(surface)
    se, first = surface.se.copy(), surface.event_time == 1990
    se[first] = np.nan
    nan = {
        name: np.where(first, np.nan, getattr(surface, name))
        for name in ("t_stat", "p_value", "conf_int_lower", "conf_int_upper")
    }
    assert np.isfinite(honest.fit(dataclasses.replace(surface, se=se, **nan)).ci_lb)


def test_honest_did_with_numbered_irregular_waves(panel):
    waves = [1990, 1994, 1999, 2003, 2010, 2012]
    honest = HonestDiD(method="smoothness", M=0.5)
    with pytest.raises(ValueError, match="number the periods 0, 1, 2"):
        honest.fit(_fit_plain(panel, waves, range(6)))
    res, ref = (honest.fit(_fit(panel, labels)) for labels in (waves, list(range(6))))
    assert (res.ci_lb, res.ci_ub) == (ref.ci_lb, ref.ci_ub)  # _fit declares the order


def test_pretrends_power_uses_the_declared_order(panel):
    numbered, months = _fit(panel, list(range(6))), _fit(panel, MONTHS)
    last = PreTrendsPower(violation_type="last_period")
    with pytest.warns(UserWarning, match="not numeric or datetime-like"):
        assert last.fit(months).mdv == last.fit(numbered).mdv


def test_pretrends_power_reads_no_distance_from_labels_out_of_order(panel):
    """Pre-periods 11, 12 and reference 1: label differences are not distances."""
    labels = [11, 12, 1, 2, 3, 4]
    surface = _fit(panel, labels)
    with pytest.warns(UserWarning, match="do not increase in the order"):
        res = PreTrendsPower().fit(surface)
    with pytest.warns(UserWarning, match="not numeric or datetime-like"):
        ref = PreTrendsPower().fit(_fit(panel, MONTHS))
    assert res.mdv == ref.mdv


def test_pretrends_power_checks_untested_periods_before_the_reference(panel):
    """10 falls between the tested 11, 12 and the reference 13, so 13 - 12 is no distance."""
    surface = _fit(panel, [11, 12, 10, 13, 14, 15], post=2)
    assert surface.reference_period == 13
    with pytest.warns(UserWarning, match="do not increase in the order"):
        assert PreTrendsPower().fit(surface, pre_periods=[11, 12]).mdv > 0


def test_pretrends_power_reads_distances_where_the_labels_increase(panel):
    """A reversal after the reference (10, 11, 12 | 1, 2, 3) leaves the leads readable."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = PreTrendsPower().fit(_fit(panel, WINTER))
    assert res.mdv == PreTrendsPower().fit(_fit(panel, list(range(6)))).mdv


@pytest.mark.parametrize("labels", [MONTHS, WINTER], ids=["months", "winter"])
def test_plotly_uses_the_declared_order(panel, labels):
    pytest.importorskip("plotly")
    from diff_diff import plot_event_study, plot_honest_event_study

    surface = _fit(panel, labels)
    honest = HonestDiD(method="relative_magnitude", M=1.0).fit(surface)
    for fig in (
        plot_event_study(surface, backend="plotly", show=False),
        plot_honest_event_study(honest, backend="plotly", show=False),
    ):
        # The honest plot has a last tick for the target of the robust interval.
        ticks = dict(zip(fig.layout.xaxis.tickvals, fig.layout.xaxis.ticktext))
        assert [ticks[x] for x in sorted(ticks)][:6] == [str(p) for p in labels]
        points = {}
        for trace in fig.data:
            # bands and markers share the positions (None is a gap in a band)
            assert {x for x in trace.x if x is not None} <= set(ticks)
            if trace.mode == "markers" and trace.name != "Target estimate":
                points.update(zip(trace.x, zip(trace.customdata, trace.y)))
        assert [points[x][0] for x in sorted(points)] == [str(p) for p in labels]
        np.testing.assert_array_equal([points[x][1] for x in sorted(points)], surface.att)


def test_plots_use_the_declared_order(panel):
    plt = pytest.importorskip("matplotlib.pyplot")
    from diff_diff import plot_event_study, plot_honest_event_study

    surface = _fit(panel, MONTHS)
    honest = HonestDiD(method="relative_magnitude", M=1.0).fit(surface)
    for ax in (
        plot_event_study(surface, show=False),
        plot_honest_event_study(honest, show=False),
    ):
        assert [t.get_text() for t in ax.get_xticklabels()][:6] == MONTHS
        plt.close(ax.figure)


@pytest.mark.parametrize("form", ["wald", "nis"])
@pytest.mark.parametrize("ordered", [False, True], ids=["strings", "ordered"])
def test_digit_strings_are_numbers_only_when_consecutive(panel, form, ordered):
    """Months "202312", "202401" are one period apart, so they are not subtracted."""

    def power(labels, pre_periods=None):
        values = pd.Series([labels[t] for t in panel["t"]])
        if ordered and any(isinstance(label, str) for label in labels):
            values = pd.Categorical(values, categories=labels, ordered=True)
        surface = TwoWayFixedEffects().fit(
            panel.assign(when=values),
            outcome="y",
            treatment="treated",
            unit="unit",
            time="when",
            event_study=True,
            post_periods=labels[-3:],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = PreTrendsPower(violation_type="linear", pretest_form=form).fit(
                surface, pre_periods=pre_periods
            )
        return res, any("not numeric or datetime-like" in str(w.message) for w in caught)

    months = list(pd.period_range("2023-12", periods=6, freq="M"))
    truth, _ = power(months)
    np.testing.assert_array_equal(truth.violation_weights, [2, 1])
    codes, fell_back = power([m.strftime("%Y%m") for m in months])
    assert fell_back and codes.violation_weights[0] < 2
    years, fell_back = power([str(2015 + k) for k in range(6)])
    assert not fell_back
    np.testing.assert_array_equal(years.violation_weights, [2, 1])
    assert years.mdv == truth.mdv
    # "10" sorts before "8" and "9", and "01" and "1" are two periods with one number.
    for labels in (["10", "8", "9", "91", "92", "93"], ["01", "1", "2", "3", "4", "5"]):
        assert power(labels)[1]
    # A fraction is not a whole number, also next to digit strings.
    if ordered:
        assert power([0.5, "1", 2.5, "3", 4, 5])[1]
        mixed, fell_back = power([1, "2", 3.0, "4", 5, 6])
        assert not fell_back
        np.testing.assert_array_equal(mixed.violation_weights, [2, 1])
        # Beyond 2**53 the parsed integers are subtracted, not their floats.
        big, fell_back = power([str(2**53 + k) for k in range(6)])
        assert not fell_back
        np.testing.assert_array_equal(big.violation_weights, [2, 1])
    # A period left out of the test does not break the count.
    first, fell_back = power([str(2015 + k) for k in range(6)], pre_periods=["2015"])
    assert not fell_back
    np.testing.assert_array_equal(first.violation_weights, [2])


@pytest.mark.parametrize("ordered", [False, True], ids=["ints", "ordered"])
@pytest.mark.parametrize(
    "labels, warns",
    [
        ([202312, 202401, 202402, 202403, 202404, 202405], True),
        ([202312.0, 202401.0, 202402.0, 202403.0, 202404.0, 202405.0], True),
        ([202351, 202352, 202401, 202402, 202403, 202404], True),  # ISO weeks
        ([20233, 20234, 20241, 20242, 20243, 20244], True),  # quarters
        ([20231230, 20231231, 20240101, 20240102, 20240103, 20240104], True),  # days
        ([202310, 202311, 202312, 202401, 202402, 202403], False),  # new year is not used
        ([202401, 202402, 202403, 202404, 202405, 202406], False),
        ([20240101, 20240102, 20240103, 20240104, 20240105, 20240106], False),
        ([20240105, 20240106, 20240107, 20240108, 20240109, 20240110], False),  # weekend
        ([20240101, 20240201, 20240301, 20240401, 20240501, 20240601], True),  # month starts
        ([24000101, 24000102, 24000103, 24000104, 24000105, 24000106], False),
        ([2015, 2016, 2017, 2018, 2019, 2020], False),
        ([0, 1, 2, 3, 4, 5], False),
    ],
)
def test_calendar_codes_with_gaps_warn(panel, labels, warns, ordered):
    """Codes such as 202312, 202401 are subtracted as numbers, with a warning."""
    values = pd.Series([labels[t] for t in panel["t"]])
    if ordered:
        values = pd.Categorical(values, categories=labels, ordered=True)
    surface = TwoWayFixedEffects().fit(
        panel.assign(when=values),
        outcome="y",
        treatment="treated",
        unit="unit",
        time="when",
        event_study=True,
        post_periods=labels[-3:],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = PreTrendsPower(violation_type="linear").fit(surface)
    assert any("calendar codes" in str(w.message) for w in caught) == warns
    ref = labels[2]
    np.testing.assert_array_equal(res.violation_weights, [ref - labels[0], ref - labels[1]])

    if warns:
        assert f"{labels[0]}, {labels[1]}, {ref}" in " ".join(str(w.message) for w in caught)

    # Other violations do not use the differences.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PreTrendsPower(violation_type="constant").fit(surface)


def test_calendar_codes_are_compared_in_any_order():
    """The reference can lie between the tested periods."""
    from diff_diff.pretrends import _are_calendar_codes_with_gaps

    assert not _are_calendar_codes_with_gaps([24000101, 24000103, 24000102])
    assert _are_calendar_codes_with_gaps([202312, 202402, 202401])
