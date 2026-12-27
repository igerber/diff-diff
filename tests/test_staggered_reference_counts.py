import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, SurveyDesign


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
