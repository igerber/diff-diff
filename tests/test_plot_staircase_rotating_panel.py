import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, ContinuousDiD, DMLDiD, SurveyDesign
from diff_diff.visualization._staggered import _extract_staircase_data


def test_cohort_size_counts_units_seen_in_different_periods():
    n = 300
    unit, time = np.repeat(np.arange(n), 6), np.tile(np.arange(6), n)
    cohort = np.array([3, 4, 0])[unit % 3]
    y = np.random.default_rng(1).normal(size=6 * n) + (cohort > 0) * (time >= cohort)
    data = pd.DataFrame({"unit": unit, "time": time, "cohort": cohort, "y": y})
    data = data[(data.unit // 3 + data.time) % 2 == 0]

    results = CallawaySantAnna(allow_unbalanced_panel=True).fit(data, "y", "unit", "time", "cohort")

    counts = _extract_staircase_data(results, None, None, None, None)
    assert [int(c) for _, c in counts] == [100, 100]


@pytest.mark.parametrize("base_period", ["varying", "universal"])
@pytest.mark.parametrize("estimator", [CallawaySantAnna, DMLDiD])
def test_units_without_an_outcome_do_not_count_under_a_survey_design(estimator, base_period):
    n = 300
    unit, time = np.repeat(np.arange(n), 6), np.tile(np.arange(6), n)
    cohort = np.array([3, 4, 0])[unit % 3]
    rng = np.random.default_rng(1)
    y = rng.normal(size=6 * n) + (cohort > 0) * (time >= cohort)
    data = pd.DataFrame({"unit": unit, "time": time, "cohort": cohort, "y": y, "w": 1.0})
    data["x"] = rng.normal(size=n)[unit]
    data.loc[(data.cohort == 3) & (data.unit < 150), "y"] = np.nan
    extra = {"covariates": ["x"]} if estimator is DMLDiD else {}

    results = estimator(base_period=base_period).fit(
        data, "y", "unit", "time", "cohort", survey_design=SurveyDesign(weights="w"), **extra
    )

    counts = _extract_staircase_data(results, None, None, None, None)
    assert [int(c) for _, c in counts] == [50, 100]


def test_the_lowest_dose_comparison_group_is_not_counted_as_treated():
    unit, time = np.repeat(np.arange(90), 3), np.tile([1, 2, 3], 90)
    dose = np.array([1.0, 2.0, 4.0])[unit % 3]
    y = np.random.default_rng(0).normal(size=270) + dose * (time >= 2)
    data = pd.DataFrame({"unit": unit, "time": time, "g": 2, "dose": dose, "y": y})

    results = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(
        data, outcome="y", unit="unit", time="time", first_treat="g", dose="dose"
    )

    assert _extract_staircase_data(results, None, None, None, None) == [(2, 60)]
