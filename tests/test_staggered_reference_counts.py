import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, DMLDiD, SurveyDesign


def _panel(n=300):
    rng = np.random.default_rng(1)
    unit, time = np.repeat(np.arange(n), 7), np.tile(np.arange(7), n)
    cohort = np.array([4, 6, 0])[unit % 3]
    y = rng.normal(size=7 * n) + (cohort > 0) * (time >= cohort)
    weight = np.where(cohort == 4, 0.5, 2.0)
    return pd.DataFrame({"unit": unit, "time": time, "cohort": cohort, "w": weight, "y": y})


@pytest.mark.parametrize("panel", [True, False])
def test_reference_rows_count_the_units_at_the_reference_period(panel):
    data = _panel()
    kwargs = {}
    if not panel:
        data = data.assign(unit=np.arange(len(data)))
    else:
        kwargs["survey_design"] = SurveyDesign(weights="w")

    result = CallawaySantAnna(base_period="universal", panel=panel).fit(
        data, "y", unit="unit", time="time", first_treat="cohort", **kwargs
    )

    counts = {c["n_treated"] for c in result.group_time_effects.values() if c.get("is_reference")}
    assert counts == {100}


@pytest.mark.parametrize("estimator", [CallawaySantAnna, DMLDiD])
def test_unobserved_units_leave_the_count_but_not_the_weight(estimator):
    # A third of cohort 4 has no outcome at its reference period 3.
    data = _panel()
    data.loc[(data["cohort"] == 4) & (data["time"] == 3) & (data["unit"] % 9 == 0), "y"] = np.nan
    if estimator is DMLDiD:
        data["x"] = np.random.default_rng(2).normal(size=300)[data["unit"]]
        kwargs = {"covariates": ["x"]}
        model = DMLDiD(base_period="universal", n_folds=2, seed=1)
    else:
        kwargs, model = {}, CallawaySantAnna(base_period="universal")
    with pytest.warns(UserWarning):
        result = model.fit(data, "y", unit="unit", time="time", first_treat="cohort", **kwargs)

    cells = {k: c for k, c in result.group_time_effects.items() if c.get("is_reference")}
    observed = data[(data["cohort"] == 4) & (data["time"] == 3)]["y"].notna().sum()
    assert observed < 100
    assert cells[(4, 3)]["n_treated"] == observed
    assert cells[(6, 5)]["n_treated"] == 100
    assert {c["agg_weight"] for c in cells.values()} == {100}


@pytest.mark.parametrize("design", ["plain", "survey", "cluster", "cross-sections", "unbalanced"])
def test_staircase_plot_counts_the_whole_cohort(design):
    # A third of cohort 4 has no outcome at its reference period, so all its cells count 66.
    pytest.importorskip("matplotlib")
    from diff_diff.visualization._staggered import _extract_staircase_data

    data, kwargs, size = _panel(), {}, 100
    if design == "cross-sections":
        data, kwargs, size = data.assign(unit=np.arange(len(data))), {"panel": False}, 700
    else:
        lost = (data["cohort"] == 4) & (data["time"] == 3) & (data["unit"] % 9 == 0)
        data.loc[lost, "y"] = np.nan
    if design == "cluster":
        kwargs["cluster"] = "unit"
    if design == "unbalanced":
        kwargs["allow_unbalanced_panel"] = True
        data = data[(data["unit"] % 7 != 0) | (data["time"] != 1)]  # some units also lack a row
    survey = SurveyDesign(weights="w") if design == "survey" else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CallawaySantAnna(base_period="universal", **kwargs).fit(
            data, "y", unit="unit", time="time", first_treat="cohort", survey_design=survey
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the count is exact, so no advice to pass data=
        counts = _extract_staircase_data(result, None, None, None, None)
    assert counts == [(4, size), (6, size)]
