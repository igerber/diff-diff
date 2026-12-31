"""HonestDiD on evenly spaced periods that are not 1 apart, such as a two-yearly survey (#1437)."""

import dataclasses
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from legacy_surface import legacy_standin

from diff_diff import (
    CallawaySantAnna,
    ChaisemartinDHaultfoeuille,
    DiagnosticReport,
    DMLDiD,
    HonestDiD,
    compute_honest_did,
    diagnose_design,
)

FIT = dict(outcome="y", unit="unit", time="time", first_treat="g")
WAVES = range(1, 10)
RESTRICTIONS = [
    ("relative_magnitude", 1.0),
    ("smoothness", 0.0),
    ("smoothness", 0.1),
    ("combined", 0.5),
]

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def panel(cohorts=(5, 6, 0), n=30, seed=0):
    """Waves numbered 1 to 9; ``g`` is the first treated wave, 0 for never."""
    rng = np.random.default_rng(seed)
    g = np.repeat(cohorts, n)
    rows = pd.DataFrame(
        {
            "unit": np.repeat(np.arange(len(g)), len(WAVES)),
            "time": np.tile(WAVES, len(g)),
            "g": np.repeat(g, len(WAVES)),
            "x": np.repeat(rng.normal(size=len(g)), len(WAVES)),
        }
    )
    treated = (rows.g > 0) & (rows.time >= rows.g)
    noise = rng.normal(size=len(rows))
    return rows.assign(d=treated.astype(int), y=0.15 * rows.time + rows.x + 2.0 * treated + noise)


def spaced(waves, step, start=2000):
    """The same rows, the waves labelled ``step`` apart."""
    return waves.assign(
        time=start + step * waves.time, g=np.where(waves.g > 0, start + step * waves.g, 0)
    )


def numbers(result):
    return (result.lb, result.ub, result.ci_lb, result.ci_ub)


def event_study(data, native=False, **settings):
    fit = CallawaySantAnna(**settings).fit(data, **FIT)
    return legacy_standin(fit) if native else fit.aggregate("event_study")


def without_se(surface, event_times):
    se = np.where(np.isin(surface.event_time, event_times), np.nan, surface.se)
    return dataclasses.replace(surface, se=se)


@pytest.mark.parametrize("native", [False, True], ids=["container", "native"])
@pytest.mark.parametrize("anticipation", [0, 1])
@pytest.mark.parametrize("base_period", ["universal", "varying"])
@pytest.mark.parametrize("step", [2, 5])
def test_bounds_equal_those_of_numbered_waves(step, base_period, anticipation, native):
    waves = panel()
    numbered = event_study(waves, native, base_period=base_period, anticipation=anticipation)
    labelled = event_study(
        spaced(waves, step), native, base_period=base_period, anticipation=step * anticipation
    )
    for method, M in RESTRICTIONS:
        expected = compute_honest_did(numbered, method=method, M=M)
        result = compute_honest_did(labelled, method=method, M=M)
        np.testing.assert_array_equal(numbers(result), numbers(expected))
        assert np.isfinite([result.ci_lb, result.ci_ub]).all()
        assert result.pre_periods_used == [step * e for e in expected.pre_periods_used]
        assert result.post_periods_used == [step * e for e in expected.post_periods_used]


@pytest.mark.parametrize("base_period", ["universal", "varying"])
def test_anticipation_shorter_than_a_step(base_period):
    # One year of anticipation reaches no other wave of a two-yearly panel.
    waves = panel()
    expected = compute_honest_did(event_study(waves, base_period=base_period))
    result = compute_honest_did(
        event_study(spaced(waves, 2), base_period=base_period, anticipation=1)
    )
    np.testing.assert_array_equal(numbers(result), numbers(expected))


def test_M_counts_per_wave():
    """The bounds follow by hand from the coefficients, one wave being one step."""
    surface = event_study(spaced(panel(cohorts=(5, 0)), 2), base_period="universal")
    att = dict(zip(surface.event_time.tolist(), surface.att))
    first = [1.0] + [0.0] * 4
    pre = np.array([att[e] for e in (-8, -6, -4)] + [0.0])
    largest = np.abs(np.diff(pre)).max()
    rm = compute_honest_did(surface, method="relative_magnitude", M=1.0, l_vec=first)
    np.testing.assert_allclose([rm.lb, rm.ub], [att[0] - largest, att[0] + largest])
    M = 1.01 * np.abs(np.diff(pre, 2)).max()  # large enough for the set not to be empty
    sd = compute_honest_did(surface, method="smoothness", M=M, l_vec=first)
    slope = pre[-1] - pre[-2]
    np.testing.assert_allclose([sd.lb, sd.ub], [att[0] - slope - M, att[0] - slope + M], rtol=1e-6)


def test_other_routes_equal_numbered_waves():
    waves = panel(n=40)
    years = spaced(waves, 2)

    def dml(data):
        fit = DMLDiD(base_period="universal", seed=1).fit(data, covariates=["x"], **FIT)
        return fit.aggregate("event_study")

    def dcdh(data):
        return ChaisemartinDHaultfoeuille().fit(
            data, outcome="y", unit="unit", time="time", treatment="d", L_max=3
        )

    for fit in (dml, dcdh):
        expected, result = compute_honest_did(fit(waves)), compute_honest_did(fit(years))
        np.testing.assert_allclose(numbers(result), numbers(expected), rtol=1e-12)


def test_report_and_planning_run_on_two_yearly_periods():
    waves = panel()
    grids = []
    for data in (waves, spaced(waves, 2)):
        fit = CallawaySantAnna(base_period="universal").fit(data, **FIT)
        report = DiagnosticReport(fit, data=data, **FIT).to_dict()["sensitivity"]
        assert report["status"] == "ran", report
        grids.append(report["grid"])
    assert grids[0] == grids[1]

    tables = []
    untreated = panel(cohorts=(0, 0))
    for step in (1, 2):
        data = spaced(untreated, step)
        diagnosis = diagnose_design(
            data,
            outcome="y",
            unit="unit",
            time="time",
            estimators=[CallawaySantAnna(base_period="universal")],
            cohort_periods=[2000 + 6 * step],
            n_treated=20,
            n_simulations=30,
            seed=1,
            event_study=True,
        )
        tables.append(HonestDiD().power_by_M(diagnosis, M_grid=[0.5], effect_size=1.0))
    assert tables[0]["ci_width"].notna().all()
    pd.testing.assert_frame_equal(tables[0], tables[1])


class TestRefusals:
    @pytest.mark.parametrize("native", [False, True], ids=["container", "native"])
    @pytest.mark.parametrize("base_period", ["universal", "varying"])
    def test_lost_standard_error(self, base_period, native):
        surface = without_se(event_study(spaced(panel(), 2), base_period=base_period), [2])
        if native:
            fit = event_study(spaced(panel(), 2), native=True, base_period=base_period)
            fit.event_study_effects[2]["se"] = np.nan
            surface = fit
        with pytest.raises(ValueError, match=r"Event times \[2\] have no usable standard error"):
            compute_honest_did(surface)

    @pytest.mark.parametrize("base_period", ["universal", "varying"])
    def test_every_second_standard_error_lost(self, base_period):
        # The event times left are 2 apart, the periods of the fit 1.
        surface = event_study(panel(), base_period=base_period)
        lost = [e for e in surface.event_time.tolist() if e % 2 and e != -1]
        with pytest.raises(ValueError, match="have no usable standard error") as error:
            compute_honest_did(without_se(surface, lost))
        assert "evenly spaced" not in str(error.value)

    @pytest.mark.parametrize("native", [False, True], ids=["container", "native"])
    @pytest.mark.parametrize("base_period", ["universal", "varying"])
    def test_skipped_period(self, base_period, native):
        years = spaced(panel(cohorts=(6, 0)), 2)
        surface = event_study(years[years.time != 2006], native, base_period=base_period)
        with pytest.raises(ValueError, match="not evenly spaced: 2004 to 2008") as error:
            compute_honest_did(surface)
        assert "count `anticipation` in waves" in str(error.value)
        assert "standard error (non-finite" not in str(error.value)

    def test_skipped_period_that_another_cohort_covers(self):
        # Event times are 2 apart throughout, and one step of the panel is 4.
        years = spaced(panel(cohorts=(5, 6, 0)), 2)
        surface = event_study(years[years.time != 2014], base_period="varying")
        assert set(np.diff(surface.event_time)) == {2}
        with pytest.raises(ValueError, match="not evenly spaced: 2012 to 2016"):
            compute_honest_did(surface)

    @pytest.mark.parametrize("native", [False, True], ids=["container", "native"])
    @pytest.mark.parametrize("base_period", ["universal", "varying"])
    def test_first_treatment_between_two_periods(self, base_period, native):
        waves = panel()
        years = spaced(waves, 2)
        between = years.assign(g=years.g.replace(2012, 2011))
        with pytest.raises(ValueError, match="first-treatment date between two periods") as error:
            compute_honest_did(event_study(between, native, base_period=base_period))
        assert "gapped" not in str(error.value)
        # The advice in the message gives the bounds of the numbered waves.
        expected = compute_honest_did(event_study(waves, native, base_period=base_period))
        result = compute_honest_did(event_study(years, native, base_period=base_period))
        np.testing.assert_array_equal(numbers(result), numbers(expected))

    @pytest.mark.parametrize("base_period", ["universal", "varying"])
    def test_first_treatment_between_two_periods_with_anticipation(self, base_period):
        # Dated 2011 and 2014, with effects one year early: the first affected waves are 2010
        # (wave 5) and 2014 (wave 7).
        waves = panel(cohorts=(5, 7, 0))
        years = spaced(waves, 2)
        dated = years.assign(g=years.g.replace(2010, 2011))
        with pytest.raises(ValueError, match="use anticipation=0"):
            compute_honest_did(event_study(dated, base_period=base_period, anticipation=1))
        # What the message says to do.
        periods = np.sort(years.time.unique())
        first = periods[np.searchsorted(periods, dated.g.where(dated.g > 0, 2011) - 1)]
        moved = dated.assign(g=np.where(dated.g > 0, first, 0))
        before = CallawaySantAnna(base_period=base_period, anticipation=1).fit(dated, **FIT)
        after = CallawaySantAnna(base_period=base_period).fit(moved, **FIT)
        # Every group-time effect is the same: each cohort keeps its clean periods.
        effects = [
            {(g, t): cell["effect"] for (g, t), cell in fit.group_time_effects.items()}
            for fit in (before, after)
        ]
        date = {2011: 2010, 2014: 2014}
        assert {(date[g], t): v for (g, t), v in effects[0].items()} == effects[1]
        expected = compute_honest_did(event_study(waves, base_period=base_period))
        result = compute_honest_did(after.aggregate("event_study"))
        np.testing.assert_array_equal(numbers(result), numbers(expected))

    @pytest.mark.parametrize("base_period", ["universal", "varying"])
    def test_first_treatment_between_two_periods_numbered_from_zero(self, base_period):
        """With anticipation the advice can give the date 0, which means never treated."""
        # Periods 0, 2, ..., 16; dates 1, 6 and 9, with effects up to 1 before them.
        waves = panel(cohorts=(1, 4, 5, 0))
        dated = spaced(waves, 2, start=-2).assign(g=waves.g.map({1: 1, 4: 6, 5: 9, 0: 0}))
        settings = {"base_period": base_period, "anticipation": 1}
        with pytest.raises(ValueError, match="0 means never treated, so first add a constant"):
            compute_honest_did(event_study(dated, **settings))
        shifted = dated.assign(time=dated.time + 2000, g=np.where(dated.g > 0, dated.g + 2000, 0))
        with pytest.raises(ValueError, match="use anticipation=0") as error:
            compute_honest_did(event_study(shifted, **settings))
        assert "never treated" not in str(error.value)
        # What the messages say to do. The cohort treated first has no clean period and
        # does not become a never-treated one.
        first = shifted.g.map({2001: 2000, 2006: 2006, 2009: 2008, 0: 0})
        fit = CallawaySantAnna(base_period=base_period).fit(shifted.assign(g=first), **FIT)
        assert fit.n_control_units == 30
        expected = compute_honest_did(event_study(waves, base_period=base_period))
        np.testing.assert_array_equal(
            numbers(compute_honest_did(fit.aggregate("event_study"))), numbers(expected)
        )

    @pytest.mark.parametrize("native", [False, True], ids=["container", "native"])
    def test_first_treatment_between_two_periods_without_standard_errors(self, native):
        # The cohort dated between two periods is one cluster: its event times are listed
        # without a standard error, and those that are left look evenly spaced.
        years = spaced(panel(cohorts=(5, 7, 0)), 2)
        dated = years.assign(g=years.g.replace(2014, 2013))
        dated["cluster"] = np.where(dated.g == 2013, -1, dated.unit)
        surface = event_study(dated, native, base_period="varying", cluster="cluster")
        with pytest.raises(ValueError, match="have no usable standard error") as error:
            compute_honest_did(surface)
        assert "1, 3" in str(error.value) and "between two periods" in str(error.value)

    def test_absent_event_time_next_to_unusable_ones_between_periods(self):
        surface = event_study(spaced(panel(), 2), base_period="varying")
        keep = surface.event_time != 4
        columns = {
            name: getattr(surface, name)[keep]
            for name in ("event_time", "is_reference", *surface._ARRAY_FIELDS)
        }
        # 4 has no row; 3 and 5 have one without a standard error.
        between = {name: np.append(values, values[:2]) for name, values in columns.items()}
        between["event_time"][-2:] = [3, 5]
        between["se"][-2:] = np.nan
        surface = dataclasses.replace(surface, vcov=None, vcov_index=None, df=None, **between)
        with pytest.raises(ValueError, match="no event time between 2 and 6"):
            compute_honest_did(surface)

    def test_cohort_treated_long_after_the_data(self):
        years = spaced(panel(cohorts=(5, 0)), 2)
        late = years.assign(g=years.g.where(years.unit % 3 > 0, 10**9))
        surface = event_study(late, base_period="varying")
        with pytest.raises(ValueError, match="has no event time between -99999") as error:
            compute_honest_did(surface)
        assert len(str(error.value)) < 1000

    def test_periods_are_not_recorded(self):
        # As in a container built by hand, or saved by an earlier version.
        surface = event_study(spaced(panel(), 2), base_period="universal")
        with pytest.raises(ValueError, match="does not record the periods of its fit"):
            compute_honest_did(dataclasses.replace(surface, _time_periods=None))
        assert np.isfinite(compute_honest_did(pickle.loads(pickle.dumps(surface))).lb)
        waves = event_study(panel(), base_period="universal")
        np.testing.assert_array_equal(
            numbers(compute_honest_did(dataclasses.replace(waves, _time_periods=None))),
            numbers(compute_honest_did(waves)),
        )


@pytest.mark.parametrize("native", [False, True], ids=["container", "native"])
@pytest.mark.parametrize("step", [1, 2])
def test_varying_base_inside_the_anticipation_window(step, native):
    """The second anticipated period is compared with the first, which has the effect too."""
    waves = panel(cohorts=(7, 0), n=60)
    early = (waves.g > 0) & waves.time.isin([5, 6])
    years = spaced(waves.assign(y=waves.y + 2.0 * early), step)

    def bounds(base_period, anticipation):
        surface = event_study(years, native, base_period=base_period, anticipation=anticipation)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = compute_honest_did(surface, method="relative_magnitude", M=0.0)
        return result, " ".join(str(w.message) for w in caught)

    varying, message = bounds("varying", 2 * step)
    assert f"estimates at event times [{-step}] are changes" in message
    assert "base_period='universal'" in message
    universal, message = bounds("universal", 2 * step)
    assert "are changes" not in message
    # Five effects of 2, one of which reads 0 with the varying base.
    assert universal.lb == pytest.approx(2.0, abs=0.25)
    assert universal.lb - varying.lb == pytest.approx(0.4, abs=0.15)
    # One anticipated period is compared with a clean one.
    assert "are changes" not in bounds("varying", step)[1]


def test_all_first_treatments_between_periods():
    # 2009 and 2011 in a panel of even years: treated from 2010 and 2012 on, all alike.
    waves = panel()
    years = spaced(waves, 2)
    odd = years.assign(g=np.where(years.g > 0, years.g - 1, 0))
    expected = compute_honest_did(event_study(waves, base_period="universal"))
    result = compute_honest_did(event_study(odd, base_period="universal"))
    np.testing.assert_array_equal(numbers(result), numbers(expected))
    assert result.post_periods_used[0] == 1


def test_no_warning_is_added():
    surface = event_study(spaced(panel(), 2), base_period="universal")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compute_honest_did(surface, method="relative_magnitude", M=1.0)
