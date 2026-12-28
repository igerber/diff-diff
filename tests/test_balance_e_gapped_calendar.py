"""balance_e requires only event times that occur in the data (issue #1216)."""

import numpy as np
import pandas as pd
import pytest

from diff_diff import ImputationDiD, TwoStageDiD


def _panel(step, n=300):
    # 8 waves; a third each first treated in wave 4, wave 6, never.
    rng = np.random.default_rng(1)
    unit, wave = np.repeat(np.arange(n), 8), np.tile(np.arange(8), n)
    first = np.array([4, 6, 0])[unit % 3]
    on = (first > 0) & (wave >= first)
    y = rng.normal(size=n)[unit] + 0.1 * wave + 0.5 * rng.normal(size=8 * n) + on
    return pd.DataFrame(
        {
            "unit": unit,
            "year": 2000 + step * wave,
            "y": y,
            "cohort": np.where(first > 0, 2000 + step * first, 0),
        }
    )


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
@pytest.mark.parametrize("kwargs", [{}, {"pretrends": True}])
def test_balance_e_on_two_year_labels_matches_yearly(estimator, kwargs):
    def post_effects(step):
        result = estimator(**kwargs).fit(_panel(step), "y", "unit", "year", "cohort")
        table = result.aggregate("event_study", balance_e=2 * step)
        return {t: a for t, a in zip(table.event_time, table.att) if t >= 0}

    yearly, biennial = post_effects(1), post_effects(2)
    assert yearly
    assert sorted(biennial) == [2 * t for t in sorted(yearly)]
    for t, att in yearly.items():
        assert biennial[2 * t] == pytest.approx(att)


@pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
@pytest.mark.parametrize("step", [1, 2])
def test_balance_e_beyond_the_panel_leaves_no_cohort(estimator, step):
    # One treated cohort, first treated in wave 4: nothing is observed 5 waves before.
    data = _panel(step)
    data = data[data["cohort"] != 2000 + step * 6]
    result = estimator().fit(data, "y", "unit", "year", "cohort")
    table = result.aggregate("event_study", balance_e=4 * step)
    assert max(table.event_time) == 3 * step
    with pytest.warns(UserWarning, match=f"balance_e={5 * step}"):
        table = result.aggregate("event_study", balance_e=5 * step)
    assert list(table.is_reference) == [True]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
def test_cohort_without_a_wave_that_others_have_drops_out(estimator):
    # The later cohort (first treated in 2012) is not observed in 2010, event time -2.
    data = _panel(2)
    data = data[~((data["cohort"] == 2012) & (data["year"] == 2010))]
    result = estimator(horizon_max=2).fit(data, "y", "unit", "year", "cohort")

    def post_units(**kwargs):
        table = result.aggregate("event_study", **kwargs)
        return {t: n for t, n in zip(table.event_time, table.n) if t >= 0}

    assert post_units() == {0: 200, 2: 200}
    assert post_units(balance_e=4) == {0: 100, 2: 100}
