"""HonestDiD and the reports when an estimated post-treatment event time has no standard error."""

import json
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    BusinessReport,
    CallawaySantAnna,
    ChaisemartinDHaultfoeuille,
    DiagnosticReport,
    HonestDiD,
    TwoWayFixedEffects,
    compute_honest_did,
)
from diff_diff.prep import generate_reversible_did_data

COLUMNS = dict(outcome="y", unit="unit", time="time")


def staggered(n_first):
    """``n_first`` units treated from period 3, 20 from period 4, 40 never, 5 periods. The effect
    is 1 at event times 0 and 1, and -100 at event time 2, which only the first cohort reaches.
    """
    rng = np.random.default_rng(0)
    cohort = np.r_[[3] * n_first, [4] * 20, [0] * 40]
    n = len(cohort)
    data = pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n), 5),
            "time": np.tile(np.arange(1, 6), n),
            "g": np.repeat(cohort, 5),
        }
    )
    event = data.time - data.g
    effect = np.where((data.g > 0) & (event >= 0), np.where(event == 2, -100.0, 1.0), 0.0)
    data["y"] = np.repeat(rng.normal(size=n), 5) + 0.2 * data.time + effect
    data["y"] += rng.normal(size=len(data)) * 0.2
    return data


def fit_cs(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CallawaySantAnna(base_period="universal").fit(data, "y", "unit", "time", "g")


def told(call):
    """The result of ``call`` and its warnings about event times left out."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in caught if "HonestDiD leaves out" in str(w.message)]


@pytest.fixture(scope="module")
def one_unit():
    data = staggered(1)
    return data, fit_cs(data)


@pytest.mark.parametrize("n_first", [1, 2])
@pytest.mark.parametrize("method", ["relative_magnitude", "smoothness", "combined"])
def test_warns_once_and_keeps_the_bounds(n_first, method):
    events = fit_cs(staggered(n_first)).aggregate("event_study")
    honest = HonestDiD(method=method, M=0.5)
    calls = [
        lambda: honest.fit(events),
        lambda: honest.sensitivity_analysis(events, M_grid=[0.5, 1.0, 1.5]),
        lambda: honest.breakdown_value(events),
        lambda: compute_honest_did(events, method=method, M=0.5),
    ]
    results, messages = zip(*(told(call) for call in calls))
    used = [0, 1] if n_first == 1 else [0, 1, 2]
    for result in results[:2]:
        assert result.post_periods_used == used
        assert result.post_periods_left_out == ([2] if n_first == 1 else [])
        assert result.original_estimate == pytest.approx(events.att[-3:][: len(used)].mean())
    if n_first == 2:
        assert not any(messages)
        return
    for found in messages:
        (message,) = found
        assert "leaves out horizon 2:" in message and "at horizons [0, 1] only" in message


def calendar_fit(dates=None):
    """A TwoWayFixedEffects event study with one treated unit left at the last date, and its data."""
    data = staggered(0)
    data["treated"] = (data.g > 0).astype(int)
    first = data.unit[data.treated == 1].min()
    data = data[(data.treated == 0) | (data.time < 5) | (data.unit == first)]
    label = {t: t if dates is None else dates[t - 1] for t in range(1, 6)}
    data["time"] = data.time.map(label)
    data["post"] = (data.time >= label[4]).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = TwoWayFixedEffects().fit(
            data,
            outcome="y",
            treatment="treated",
            time="time",
            unit="unit",
            event_study=True,
            post_periods=[label[4], label[5]],
            reference_period=label[3],
        )
    return data, fit


def test_calendar_event_study_names_the_period():
    _, fit = calendar_fit()
    assert np.isfinite(fit.att[-1]) and np.isnan(fit.se[-1])
    result, messages = told(lambda: HonestDiD().sensitivity_analysis(fit, M_grid=[0.0, 0.5]))
    assert (result.post_periods_used, result.post_periods_left_out) == ([4], [5])
    assert len(messages) == 1 and "leaves out period 5:" in messages[0]


def test_exports_of_one_result():
    result, _ = told(lambda: HonestDiD().fit(calendar_fit()[1]))
    exported = result.to_dict()
    assert (exported["post_periods_used"], exported["post_periods_left_out"]) == ([4], [5])
    row = result.to_dataframe().iloc[0]
    assert (row["post_periods_used"], row["post_periods_left_out"]) == ([4], [5])


@pytest.mark.parametrize("supplied", ["grid", "single M"])
@pytest.mark.parametrize("labels", ["datetime64", "Period", "numpy integer"])
def test_reports_write_the_labels_to_json(labels, supplied):
    dates = pd.date_range("2020-01-01", periods=5, freq="YS")
    data, fit = calendar_fit(dates if labels == "datetime64" else None)
    honest = HonestDiD()
    grid = lambda: honest.sensitivity_analysis(fit, M_grid=[0.0, 0.5])  # noqa: E731
    result, _ = told(grid if supplied == "grid" else lambda: honest.fit(fit))
    expected = ["2023-01-01T00:00:00"], ["2024-01-01T00:00:00"]
    if labels != "datetime64":  # the other label types come with a supplied result
        periods = [pd.Period("2023", "Y")], [pd.Period("2024", "Y")]
        integers = [np.int64(4)], [np.int64(5)]
        raw = periods if labels == "Period" else integers
        expected = (["2023"], ["2024"]) if labels == "Period" else ([4], [5])
        result = replace(result, post_periods_used=raw[0], post_periods_left_out=raw[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scalar = TwoWayFixedEffects().fit(
            data, outcome="y", treatment="treated", post="post", unit="unit"
        )
        for report in (BusinessReport, DiagnosticReport):
            text = report(scalar, precomputed={"sensitivity": result})
            text = text.to_json() if report is BusinessReport else json.dumps(text.to_dict())
            block = json.loads(text)["sensitivity"]
            assert (block["event_times_used"], block["event_times_left_out"]) == expected


@pytest.mark.parametrize("supplied", [None, "grid", "single M"])
def test_reports_do_not_apply_the_bounds_to_the_headline(one_unit, supplied):
    data, fit = one_unit
    assert fit.att < 0  # event time 2 decides the sign; the bounds are about +1
    precomputed = {}
    if supplied:
        honest, events = HonestDiD(method="relative_magnitude"), fit.aggregate("event_study")
        run = honest.sensitivity_analysis if supplied == "grid" else honest.fit
        precomputed = {"precomputed": {"sensitivity": told(lambda: run(events))[0]}}
    columns = dict(data=data, first_treat="g", **COLUMNS)
    business = BusinessReport(fit, outcome_label="y", **columns, **precomputed)
    diagnostic = DiagnosticReport(fit, **columns, **precomputed)
    schemas = business.to_dict(), diagnostic.to_dict()
    for schema in schemas:
        block = schema["sensitivity"]
        assert (block["event_times_used"], block["event_times_left_out"]) == ([0, 1], [2])
    assert schemas[0]["headline"]["breakdown_M"] is None
    told_as = "keeps event times 0 and 1 for" if supplied else "leaves out horizon 2:"
    assert any(told_as in c["message"] for c in schemas[0]["caveats"])
    assert any(told_as in message for message in schemas[1]["warnings"])
    for text in (business.summary(), business.full_report(), diagnostic.full_report()):
        assert "HonestDiD keeps event times 0 and 1 for its analysis and leaves out 2." in text
        assert "the result remains significant" not in text
        assert "The effect remains significant" not in text


def test_bounds_are_not_about_a_headline_with_the_same_value(one_unit):
    # The headline uses event time 2, so it is another average also when the values agree.
    data, fit = one_unit
    grid = told(
        lambda: HonestDiD(method="relative_magnitude").sensitivity_analysis(
            fit.aggregate("event_study"), M_grid=[0.0, 5.0, 50.0]
        )
    )[0]
    assert grid.breakdown_M > 0
    grid = replace(grid, original_estimate=fit.att)
    report = BusinessReport(
        fit, data=data, first_treat="g", precomputed={"sensitivity": grid}, **COLUMNS
    )
    schema = report.to_dict()
    assert schema["sensitivity"]["target_is_headline"] is False
    assert schema["headline"]["breakdown_M"] is None
    assert schema["sensitivity"]["breakdown_M"] == pytest.approx(grid.breakdown_M)
    assert f"{fit.att:.3g}, not the headline)" in report.summary()


def test_event_time_that_only_the_other_fit_has():
    # One cohort, of which one unit is left at event time 2. The headline of a fit without that
    # date is the average of event times 0 and 1, which is what the supplied analysis is about.
    data = staggered(20).query("g != 4 and (g == 0 or time < 5 or unit == 0)")
    full, short = fit_cs(data), fit_cs(data[data.time < 5])
    honest = HonestDiD(method="relative_magnitude")
    grid = told(
        lambda: honest.sensitivity_analysis(full.aggregate("event_study"), M_grid=[0.0, 5.0, 50.0])
    )[0]
    assert grid.post_periods_left_out == [2] and grid.breakdown_M > 0
    assert short.att == pytest.approx(grid.original_estimate, rel=1e-12)
    agrees = replace(grid, original_estimate=full.att)
    no_rows = replace(short)  # a result that cannot say which event times it has
    no_rows._aggregation_kit = None
    # The effect at event time 0 alone, with the same estimate as the average of 0 and 1
    single = HonestDiD(method="relative_magnitude", l_vec=np.array([1.0, 0.0]))
    first = told(
        lambda: single.sensitivity_analysis(full.aggregate("event_study"), M_grid=[0.0, 5.0, 50.0])
    )[0]
    assert first.target_label.startswith("Effect at") and first.breakdown_M > 0
    first = replace(first, original_estimate=short.att)
    cases = [
        (short, grid, True),
        (short, first, False),
        (full, agrees, False),
        (no_rows, grid, False),
    ]
    for fit, sensitivity, same in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            supplied = {"sensitivity": sensitivity}
            business = BusinessReport(fit, precomputed=supplied).to_dict()
            diagnostic = DiagnosticReport(fit, precomputed=supplied).to_dict()
        assert business["sensitivity"]["target_is_headline"] is same
        assert diagnostic["sensitivity"]["target_is_headline"] is same
        assert business["headline"]["breakdown_M"] == (grid.breakdown_M if same else None)
        assert business["sensitivity"]["event_times_left_out"] == [2]


@pytest.mark.parametrize("single_m", [False, True])
def test_other_weights_with_the_same_estimate_are_another_target(single_m):
    # 20, 10 and 1 treated units at event times 0, 1 and 2: the headline of the fit without the
    # last date weights event times 0 and 1 by 2/3 and 1/3, HonestDiD equally. Both average 1.
    data = staggered(20).query("g != 4 and (g == 0 or time < 4 or unit == 0 or unit < 10)")
    data = data.query("g == 0 or time < 5 or unit == 0").reset_index(drop=True)
    effects = fit_cs(data).group_time_effects
    for time in (3, 4):
        shift = 1.0 - effects[(3, time)]["effect"]
        data.loc[(data.g == 3) & (data.time == time), "y"] += shift
    full, short = fit_cs(data), fit_cs(data[data.time < 5])
    honest = HonestDiD(method="relative_magnitude", M=5.0)
    surface = full.aggregate("event_study")
    supplied = told(
        lambda: honest.fit(surface) if single_m else honest.sensitivity_analysis(surface, [0.0, 5])
    )[0]
    assert supplied.original_estimate == pytest.approx(short.att, rel=1e-9)
    assert supplied.original_se != pytest.approx(short.se, rel=0.01)
    for report in (BusinessReport, DiagnosticReport):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            schema = report(short, precomputed={"sensitivity": supplied}).to_dict()
        assert schema["sensitivity"]["target_is_headline"] is False
        assert report is DiagnosticReport or schema["headline"]["breakdown_M"] is None


def test_custom_target_uses_fewer_event_times_than_are_kept(one_unit):
    data, fit = one_unit
    grid = told(
        lambda: HonestDiD(
            method="relative_magnitude", l_vec=np.array([1.0, 0.0])
        ).sensitivity_analysis(fit.aggregate("event_study"), M_grid=[0.0, 1.0])
    )[0]
    assert grid.target_label.startswith("Effect at")
    columns = dict(data=data, first_treat="g", precomputed={"sensitivity": grid}, **COLUMNS)
    for report in (BusinessReport(fit, **columns), DiagnosticReport(fit, **columns)):
        text = report.full_report()
        assert "keeps event times 0 and 1 for its analysis and leaves out 2." in text
        assert f"he analyzed target ({grid.target_label}: " in text  # "the" or "The"
        assert "covers" not in text


@pytest.mark.parametrize("supplied", [False, True])
def test_reports_on_horizons_behind_a_gap(supplied):
    # Horizon 3 has a standard error, but the bounds need consecutive horizons.
    data = generate_reversible_did_data(n_groups=40, n_periods=8, seed=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ChaisemartinDHaultfoeuille(seed=1).fit(
            data, "outcome", "group", "period", "treatment", L_max=3
        )
        fit.event_study_effects[2]["se"] = np.nan
        assert np.isfinite(fit.event_study_effects[3]["se"])
        honest = HonestDiD(method="relative_magnitude")
        precomputed = {"sensitivity": honest.sensitivity_analysis(fit, M_grid=[0.0, 1.0])}
        columns = dict(data=data, unit="group", time="period", outcome="outcome")
        columns["precomputed"] = precomputed if supplied else None
        for report in (BusinessReport(fit, **columns), DiagnosticReport(fit, **columns)):
            for text in (report.summary(), report.full_report()):
                assert "keeps event times 1 for its analysis and leaves out 2 and 3." in text


def test_reports_do_not_mention_event_times_when_none_is_left_out():
    data = staggered(2)
    fit = fit_cs(data)
    columns = dict(data=data, first_treat="g", **COLUMNS)
    for report in (BusinessReport(fit, **columns), DiagnosticReport(fit, **columns)):
        sensitivity = report.to_dict()["sensitivity"]
        assert sensitivity["grid"]
        assert not any(key.startswith("event_times") for key in sensitivity)
        assert "keeps event times" not in report.summary()
