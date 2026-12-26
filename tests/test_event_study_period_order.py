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
def test_integer_year_month_crossing_year_warns(panel, ordered):
    """Integer YYYYMM labels crossing a year boundary warn about uneven spacing."""

    def fit_power(labels):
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
            PreTrendsPower(violation_type="linear").fit(surface)
        return [str(w.message) for w in caught]

    cross_year = [int(m.strftime("%Y%m")) for m in pd.period_range("2023-12", periods=6, freq="M")]
    msgs = fit_power(cross_year)
    assert any("YYYYMM" in m for m in msgs)

    same_year = [int(m.strftime("%Y%m")) for m in pd.period_range("2024-01", periods=6, freq="M")]
    assert not any("YYYYMM" in m for m in fit_power(same_year))

    plain_years = [2015 + k for k in range(6)]
    assert not any("YYYYMM" in m for m in fit_power(plain_years))
