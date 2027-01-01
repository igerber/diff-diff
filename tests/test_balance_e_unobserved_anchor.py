"""balance_e keeps a cohort whose anchor period nobody was surveyed in (issue #1438)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, DMLDiD, EfficientDiD, TripleDifference
from diff_diff.aggregation import balanced_cohorts

LAST = 7


def _panel(n=240):
    """Waves 0-7; a third of the units each first treated in wave 4 (+2), wave 6 (+5), never."""
    rng = np.random.default_rng(1)
    unit, wave = np.repeat(np.arange(n), LAST + 1), np.tile(np.arange(LAST + 1), n)
    first = np.array([4, 6, 0])[unit % 3]
    effect = np.where((first > 0) & (wave >= first), np.where(first == 4, 2.0, 5.0), 0.0)
    return pd.DataFrame(
        {
            "unit": unit,
            "time": wave,
            "y": rng.normal(size=n)[unit] + 0.1 * wave + 0.1 * rng.normal(size=len(unit)) + effect,
            "cohort": first,
            "eligible": unit // 3 % 2,
            "state": unit % 12,
            "x": rng.normal(size=n)[unit],
        }
    )


def _two_yearly(data):
    return data.assign(
        time=2000 + 2 * data["time"],
        cohort=np.where(data["cohort"] > 0, 2000 + 2 * data["cohort"], 0),
    )


def _fit(estimator, data, **kwargs):
    extra = {"partition": "eligible"} if estimator is TripleDifference else {}
    extra |= {"covariates": ["x"]} if estimator is DMLDiD else {}
    if estimator is DMLDiD:
        kwargs = {"seed": 0, **kwargs}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(**kwargs).fit(
            data, outcome="y", unit="unit", time="time", first_treat="cohort", **extra
        )


def _event_study(result, **kwargs):
    """The event study as a frame, and the texts of its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        surface = result.aggregate("event_study", **kwargs)
    return surface.to_dataframe().set_index("event_time"), [str(w.message) for w in caught]


ESTIMATORS = [CallawaySantAnna, EfficientDiD, DMLDiD, TripleDifference]


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_skipped_year_drops_no_cohort(estimator):
    # Without wave 5, cohort 4 has no estimate one wave after treatment.
    data = _panel()
    result = _fit(estimator, data[data["time"] != 5])
    balanced, _ = _event_study(result, balance_e=1)
    pd.testing.assert_frame_equal(balanced, _event_study(result)[0])
    if estimator is not TripleDifference:  # there both halves of a state get the effect
        assert balanced.loc[0, "att"] == pytest.approx(3.5, abs=0.1)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_two_yearly_panel(estimator):
    result = _fit(estimator, _two_yearly(_panel()))
    everyone, _ = _event_study(result)
    between, _ = _event_study(result, balance_e=1)
    pd.testing.assert_frame_equal(between, everyone)
    # Three years after 2012 is past the last survey of 2014, so only cohort 2008 is left.
    early, _ = _event_study(result, balance_e=3)
    assert max(early.index) == 6
    cell = result.group_time_effects[(2008, 2008)]["effect"]
    assert early.loc[0, "att"] == pytest.approx(cell)
    assert early.loc[0, "att"] != pytest.approx(everyone.loc[0, "att"])


@pytest.mark.parametrize("estimator", [CallawaySantAnna, EfficientDiD])
def test_bootstrap(estimator):
    data = _panel()
    result = _fit(estimator, data[data["time"] != 5], n_bootstrap=60, seed=3)
    balanced, _ = _event_study(result, balance_e=1)
    assert np.isfinite(balanced.loc[0, "se"])
    pd.testing.assert_frame_equal(balanced, _event_study(result)[0])


def test_jackknife():
    # Cohorts 4 and 6 have two treated clusters each, so later horizons rest on few.
    data = _panel()
    data["cohort"] = data["state"].map({0: 4, 1: 4, 2: 6, 3: 6}).fillna(0).astype(int)
    data = data[data["time"] != 5]
    result = _fit(CallawaySantAnna, data, cluster="state", vcov_type="jackknife")
    balanced, balanced_warnings = _event_study(result, balance_e=1)
    everyone, all_warnings = _event_study(result)
    pd.testing.assert_frame_equal(balanced, everyone)
    assert any("treated cluster" in text for text in all_warnings)
    assert balanced_warnings == all_warnings


@pytest.mark.parametrize("estimator", [CallawaySantAnna, DMLDiD])
@pytest.mark.parametrize("kwargs", [{}, {"n_bootstrap": 199, "seed": 1}], ids=["analytic", "boot"])
def test_a_year_with_never_treated_units_only(estimator, kwargs):
    # Wave 4 was surveyed, so cohort 3 is out. What is left is cohort 6 alone: estimate and
    # standard error are those of its cell, also where the draws of a bootstrap are averaged.
    data = _panel()
    data["cohort"] = data["cohort"].replace(4, 3)
    data = data[(data["time"] != 4) | (data["cohort"] == 0)]
    result = _fit(estimator, data, **kwargs)
    balanced, _ = _event_study(result, balance_e=1)
    for horizon in (0, 1):
        cell = result.group_time_effects[(6, 6 + horizon)]
        assert balanced.loc[horizon, "att"] == pytest.approx(cell["effect"], rel=1e-10)
        assert balanced.loc[horizon, "se"] == pytest.approx(cell["se"], rel=1e-6)


def test_a_cohort_without_a_year_that_others_have_drops_out():
    data = _panel()
    data = data[~((data["cohort"] == 4) & (data["time"] == 5))]
    result = _fit(CallawaySantAnna, data, allow_unbalanced_panel=True)
    balanced, _ = _event_study(result, balance_e=1)
    assert balanced.loc[0, "att"] == pytest.approx(result.group_time_effects[(6, 6)]["effect"])


def test_jackknife_sample_that_loses_the_anchor_year():
    # Only state 11 (never treated) has wave 4, so cohort 3 has no estimate there and
    # is left out. The sample without state 11 has no wave 4 and must leave it out too.
    data = _panel()
    data["cohort"] = data["cohort"].replace(4, 3)
    data = data[(data["time"] != 4) | (data["state"] == 11)]
    options = {"cluster": "state", "vcov_type": "jackknife", "base_period": "universal"}
    result = _fit(CallawaySantAnna, data, **options)
    balanced, _ = _event_study(result, balance_e=1)
    only_six = _fit(CallawaySantAnna, data[data["cohort"] != 3], **options)
    only_six, _ = _event_study(only_six)
    for horizon in (0, 1):
        assert balanced.loc[horizon, "att"] == pytest.approx(only_six.loc[horizon, "att"])
    # One sample fewer per state of cohort 3, which does not move cohort 6.
    states = data["state"].nunique()
    other = data.loc[data["cohort"] != 3, "state"].nunique()
    ratio = np.sqrt((states - 1) / states * other / (other - 1))
    assert balanced.loc[0, "se"] == pytest.approx(only_six.loc[0, "se"] * ratio)


@pytest.mark.parametrize("estimator", [CallawaySantAnna, EfficientDiD])
@pytest.mark.parametrize("options", [{}, {"n_bootstrap": 199, "seed": 1}], ids=["analytic", "boot"])
def test_an_anchor_between_the_first_two_waves(estimator, options):
    # Waves 2000, 2003, 2006, 2009 and adoption in 2001 and 2004: the anchors 2002 and 2005
    # have no wave. EfficientDiD has no cells for the first wave.
    data = _panel()
    data = data[data["time"] < 4]
    data = data.assign(
        time=2000 + 3 * data["time"], cohort=data["cohort"].replace({4: 2001, 6: 2004})
    )
    data["y"] += np.where(data["cohort"] == 2001, 2.0, 5.0) * (
        (data["cohort"] > 0) & (data["time"] >= data["cohort"])
    )
    result = _fit(estimator, data, **options)
    balanced, _ = _event_study(result, balance_e=1)
    everyone, _ = _event_study(result)
    assert balanced.loc[2, "att"] == pytest.approx(3.5, abs=0.2)
    pd.testing.assert_frame_equal(balanced, everyone)


def test_jackknife_warning_counts_the_cohorts_of_that_calendar():
    # Four treated clusters per cohort are enough; event time 8 rests on cohort 2001 alone.
    data = _panel()
    data = data[data["time"] < 4]
    data = data.assign(
        time=2000 + 3 * data["time"], cohort=data["cohort"].replace({4: 2001, 6: 2004})
    )
    result = _fit(CallawaySantAnna, data, cluster="state", vcov_type="jackknife")
    _, messages = _event_study(result, balance_e=1)
    assert not any("treated cluster" in text for text in messages), messages


NAN = float("nan")


@pytest.mark.parametrize(
    "effects, balance_e, kept",
    [
        # Period 5 was surveyed: cohort 4 needs an estimate in it.
        ({(4, 4): 1.0, (4, 5): NAN, (4, 6): 1.0, (6, 6): 1.0, (6, 7): 1.0}, 1, {6}),
        ({(4, 4): 1.0, (4, 6): 1.0, (3, 4): 1.0, (3, 5): 1.0}, 1, {3}),
        # It was not surveyed.
        ({(4, 4): 1.0, (4, 6): 1.0, (6, 6): 1.0, (6, 7): 1.0}, 1, {4, 6}),
        # The last period with an effect is the last one that counts.
        ({(4, 4): 1.0, (4, 6): 1.0, (6, 6): 1.0, (4, 8): NAN}, 1, {4}),
        # Nothing was surveyed before period 4.
        ({(6, 4): 0.0, (6, 6): 1.0, (8, 4): 0.0, (8, 7): 0.0}, -3, {8}),
        ({(4, 4): NAN}, 0, set()),
    ],
)
def test_the_rule(effects, balance_e, kept):
    assert balanced_cohorts(effects, balance_e, [t for _, t in effects]) == kept


def test_a_surveyed_period_without_any_cell():
    effects = {(4, 4): 1.0, (4, 6): 1.0, (6, 6): 1.0, (6, 7): 1.0}
    assert balanced_cohorts(effects, 1, [4, 5, 6, 7]) == {6}


def test_fractional_periods_share_an_integer_horizon():
    # 2003.0 is 2.5 after treatment: EfficientDiD puts it at horizon 2, where it has no estimate.
    effects = {(2000.5, 2000.5): 1.0, (2000.5, 2003.0): NAN, (2000.5, 2004.0): 1.0}
    assert balanced_cohorts(effects, 2, [], truncate=True) == set()
    # CallawaySantAnna keeps it at 2.5, so nobody was surveyed exactly 2 after treatment.
    assert balanced_cohorts(effects, 2, []) == {2000.5}
