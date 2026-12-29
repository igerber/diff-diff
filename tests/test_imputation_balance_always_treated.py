import numpy as np
import pandas as pd
import pytest

from diff_diff import ImputationDiD, SurveyDesign, TwoStageDiD


def test_balance_e_ignores_a_cohort_treated_from_the_first_period():
    rng = np.random.default_rng(3)
    unit, year = np.repeat(np.arange(120), 8), np.tile(np.arange(2001, 2009), 120)
    cohort = np.array([2001, 2004, 0])[unit % 3]
    y = 0.1 * year + 1.3 * ((cohort > 0) & (year >= cohort)) + rng.normal(0, 0.3, len(unit))
    data = pd.DataFrame({"unit": unit, "year": year, "cohort": cohort, "y": y})

    result = ImputationDiD().fit(data, "y", "unit", "year", "cohort")
    effects = result.aggregate("event_study", balance_e=0)

    post = effects.att[effects.event_time >= 0]
    assert len(post) and np.isfinite(post).all()


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("anticipation, first", [(0, 2001), (0, 1999), (1, 2002)])
def test_effects_equal_those_without_the_cohort(anticipation, first, weighted):
    """Its units have no untreated period, so dropping them by hand changes nothing."""
    rng = np.random.default_rng(3)
    unit, year = np.repeat(np.arange(120), 8), np.tile(np.arange(2001, 2009), 120)
    cohort = np.array([first, 2004, 2006, 0])[unit % 4]
    y = 0.1 * year + 1.3 * ((cohort > 0) & (year >= cohort)) + rng.normal(0, 0.3, len(unit))
    data = pd.DataFrame({"unit": unit, "year": year, "cohort": cohort, "y": y})
    data["w"] = 1.0 + unit % 3
    design = SurveyDesign(weights="w") if weighted else None

    def effects(frame, balance_e):
        fit = ImputationDiD(anticipation=anticipation).fit(
            frame, "y", "unit", "year", "cohort", survey_design=design
        )
        table = fit.aggregate("event_study", balance_e=balance_e)
        return np.asarray(table.event_time), np.asarray(table.att, dtype=float)

    for balance_e in (0, 2):
        times, att = effects(data, balance_e)
        times_without, att_without = effects(data[data["cohort"] != first], balance_e)
        np.testing.assert_array_equal(times, times_without)
        np.testing.assert_allclose(att, att_without, atol=1e-8)
        assert np.isfinite(att[times >= 0]).all() and times.max() == 4


@pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
@pytest.mark.parametrize("case", ["anticipation", "late entry", "first period of weight zero"])
def test_a_later_cohort_without_an_untreated_period(case, estimator):
    """The cohort of 2002 has no untreated period that counts, although the panel starts in 2001."""
    rng = np.random.default_rng(3)
    unit, year = np.repeat(np.arange(120), 8), np.tile(np.arange(2001, 2009), 120)
    cohort = np.array([2002, 2004, 0])[unit % 3]
    y = 0.1 * year + 1.3 * ((cohort > 0) & (year >= cohort)) + rng.normal(0, 0.3, len(unit))
    data = pd.DataFrame({"unit": unit, "year": year, "cohort": cohort, "y": y, "w": 1.0})
    anticipation, design = 0, None
    if case == "anticipation":
        anticipation = 1
    elif case == "late entry":
        data = data[(data["cohort"] != 2002) | (data["year"] >= 2002)]
    else:
        design = SurveyDesign(weights="w")
        data["w"] = np.where(data["unit"] >= 90, 0.0, 1.0)
        data = data[(data["w"] == 0) | (data["year"] > 2001)]

    def effects(frame):
        fit = estimator(anticipation=anticipation).fit(
            frame, "y", "unit", "year", "cohort", survey_design=design
        )
        table = fit.aggregate("event_study", balance_e=0)
        found = zip(np.asarray(table.event_time), np.asarray(table.att, dtype=float))
        return {int(h): att for h, att in found if 0 <= h <= 4}

    found, without = effects(data), effects(data[data["cohort"] != 2002])
    assert sorted(found) == sorted(without) == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(
        [found[h] for h in range(5)], [without[h] for h in range(5)], atol=1e-8
    )
    assert np.isfinite(list(found.values())).all()


@pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
def test_replicate_weights_use_the_same_cohorts(estimator):
    """JK1 over eight groups: estimates and standard errors as without the cohort of 2002."""
    rng = np.random.default_rng(3)
    unit, year = np.repeat(np.arange(120), 8), np.tile(np.arange(2001, 2009), 120)
    cohort = np.array([2002, 2004, 0])[unit % 3]
    y = 0.1 * year + 1.3 * ((cohort > 0) & (year >= cohort)) + rng.normal(0, 0.3, len(unit))
    data = pd.DataFrame({"unit": unit, "year": year, "cohort": cohort, "y": y, "w": 1.0})
    names = [f"r{j}" for j in range(8)]
    for j, name in enumerate(names):
        data[name] = np.where(data["unit"] % 8 == j, 0.0, 8 / 7)
    design = SurveyDesign(weights="w", replicate_weights=names, replicate_method="JK1")

    def effects(frame):
        fit = estimator(anticipation=1).fit(
            frame, "y", "unit", "year", "cohort", survey_design=design
        )
        table = fit.aggregate("event_study", balance_e=0)
        found = zip(np.asarray(table.event_time), table.att, table.se)
        return np.array([[h, att, se] for h, att, se in found if 0 <= h <= 4], dtype=float)

    found = effects(data)
    assert found.shape == (5, 3) and np.isfinite(found).all()
    np.testing.assert_allclose(found, effects(data[data["cohort"] != 2002]), rtol=1e-6)


@pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
def test_the_cohort_does_not_set_the_last_event_time(estimator):
    """The cohort of 2004 is not observed within ``horizon_max``, so nothing is balanced."""
    rng = np.random.default_rng(3)
    unit, year = np.repeat(np.arange(120), 8), np.tile(np.arange(2001, 2009), 120)
    cohort = np.array([2002, 2004, 0])[unit % 3]
    data = pd.DataFrame({"unit": unit, "year": year, "cohort": cohort})
    data["y"] = rng.normal(size=len(data))
    data = data[(data["cohort"] != 2002) | (data["year"] >= 2002)]
    data = data[(data["cohort"] != 2004) | ~data["year"].isin([2004, 2005, 2006])]
    fit = estimator(horizon_max=2, pretrends=True).fit(data, "y", "unit", "year", "cohort")
    with pytest.warns(UserWarning, match="balance_e=2"):
        table = fit.aggregate("event_study", balance_e=2)
    assert len(table.event_time) == 1
