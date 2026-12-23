"""Placebo event studies of declared treated units and their planning consumers.

``diagnose_design(treated_units=..., event_study=True)`` records the event
study of the no-effect fit at every placebo date; ``PreTrendsPower`` counts
planned pre-trend power over those dates and ``HonestDiD.power_by_M`` scores
each date's robust interval with the effective number of dates.
"""

import dataclasses
import pickle
import time
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, HonestDiD, PreTrendsPower, diagnose_design
from diff_diff import design as design_module
from diff_diff.design import (
    _PLACEBO_SIZE,
    _PLACEBO_WINDOW,
    _PRETEST_RECORD,
    _effective_dates,
    _event_study_record,
    _placebo_event_study,
    _placebo_pretest_rate,
    _size_bound,
)
from diff_diff.honest_did import _score_planned_intervals
from diff_diff.pretrends import (
    _acceptance_intervals,
    _counted_default_magnitude,
    _counted_mdv,
    _counted_power,
    _counted_power_above,
)

DECLARED = [0, 1, 2, 3, 4, 5, 6, 7]
N_PRE = 4
N_POST = 2
WINDOW = N_PRE + N_POST
COHORT = 39
DATES = list(range(COHORT, N_PRE, -1))  # most recent first
N_DATES = len(DATES)
LABEL = "CallawaySantAnna"


def panel_ar1(n_units=24, n_periods=40, rho=0.5, seed=3, slope=0.0, periods=None):
    rng = np.random.default_rng(seed)
    periods = np.arange(1, n_periods + 1) if periods is None else np.asarray(periods)
    n_periods = len(periods)
    noise = np.empty((n_units, n_periods))
    noise[:, 0] = rng.normal(size=n_units)
    for t in range(1, n_periods):
        noise[:, t] = rho * noise[:, t - 1] + np.sqrt(1 - rho**2) * rng.normal(size=n_units)
    y = rng.normal(size=n_units)[:, None] + rng.normal(size=n_periods)[None, :] + noise
    if slope:
        y[DECLARED] += slope * np.arange(n_periods)[None, :]
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n_units), n_periods),
            "period": np.tile(periods, n_units),
            "y": y.ravel(),
        }
    )


def run_declared(panel, estimator=None, **kwargs):
    kwargs.setdefault("cohort_periods", [COHORT])
    kwargs.setdefault("treated_units", DECLARED)
    kwargs.setdefault("n_pre", N_PRE)
    kwargs.setdefault("n_simulations", 90)
    kwargs.setdefault("seed", 7)
    kwargs.setdefault("progress", False)
    kwargs.setdefault("event_study", True)
    estimator = CallawaySantAnna(base_period="universal") if estimator is None else estimator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return diagnose_design(panel, "y", "unit", "period", {LABEL: estimator}, **kwargs)


def hand_container(panel, date):
    periods = np.sort(panel["period"].unique())
    position = int(np.searchsorted(periods, date))
    window = periods[position - N_PRE : position + N_POST]
    frame = panel[panel["period"].isin(window)].copy()
    frame["g"] = np.where(frame["unit"].isin(DECLARED), date, 0)
    result = CallawaySantAnna(base_period="universal").fit(
        frame, outcome="y", unit="unit", time="period", first_treat="g"
    )
    return result.aggregate("event_study")


def passing(surface):
    """A copy of the size record that passes both checks (consumers then plan)."""
    record = dict(getattr(surface, _PLACEBO_SIZE))
    setattr(surface, _PLACEBO_SIZE, {**record, "units": True, "dates": True, "cause": None})
    return surface


@pytest.fixture(scope="module")
def panel():
    return panel_ar1()


@pytest.fixture(scope="module")
def diagnosis(panel):
    return run_declared(panel)


@pytest.fixture
def surface(diagnosis):
    surface = pickle.loads(pickle.dumps(diagnosis.event_study_results[LABEL]))
    return passing(surface)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


class TestTreatedUnitsEventStudyRecord:
    def test_surface_equals_a_hand_reduction_over_the_dates(self, panel, diagnosis):
        surface = diagnosis.event_study_results[LABEL]
        containers = [hand_container(panel, date) for date in DATES]
        estimated = [
            ~c.is_reference & np.isfinite(np.asarray(c.se, dtype=float)) for c in containers
        ]
        draws = np.vstack([np.asarray(c.att)[mask] for c, mask in zip(containers, estimated)])
        estimated_rows = ~surface.is_reference
        np.testing.assert_allclose(surface.att[estimated_rows], draws.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(surface.vcov, np.cov(draws, rowvar=False), atol=1e-12)
        record = getattr(surface, _PRETEST_RECORD)
        labels = record["labels"]
        lower = np.vstack(
            [
                [float(c.conf_int_lower[list(c.event_time).index(e)]) for e in labels]
                for c in containers
            ]
        )
        np.testing.assert_allclose(record["ci_lower"], lower, atol=1e-12)
        assert record["ci_lower"].shape == (N_DATES, len(labels))

    def test_attributes_and_checks(self, diagnosis):
        surface = diagnosis.event_study_results[LABEL]
        assert getattr(surface, _PLACEBO_WINDOW) == WINDOW
        size = getattr(surface, _PLACEBO_SIZE)
        assert set(size) == {"label", "units", "dates", "cause", "over_rejects"}
        assert size["label"] == LABEL
        checks = diagnosis._event_study_checks[LABEL]
        assert checks["n_draws"] == N_DATES and checks["n_excluded"] == 0
        assert checks["window"] == WINDOW
        assert checks["n_effective"] == _effective_dates(N_DATES, WINDOW)
        assert "pretest_expected_rate" not in checks and "pretest_agrees" not in checks
        assert checks["lean"] >= 0.0
        counted, n = _placebo_pretest_rate(
            surface, getattr(surface, _PRETEST_RECORD)["labels"], 0.05
        )
        assert n == N_DATES and checks["pretest_rejection_rate"] == counted

    def test_counted_rate_uses_the_reported_intervals(self, surface):
        record = getattr(surface, _PRETEST_RECORD)
        labels = record["labels"]
        # The intervals decide, not the normal cutoff on abs_t.
        record["abs_t"] = np.zeros_like(record["abs_t"])
        lower = record["ci_lower"].copy()
        lower[:5, 0] = 0.1
        record["ci_lower"] = lower
        upper = record["ci_upper"].copy()
        upper[:5, 0] = np.maximum(upper[:5, 0], 0.2)
        record["ci_upper"] = upper
        rate, _ = _placebo_pretest_rate(surface, labels, 0.05)
        assert rate >= 5 / N_DATES

    def test_random_mode_surfaces_carry_no_dates_attributes(self):
        panel = panel_ar1(n_periods=10, seed=4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                {LABEL: CallawaySantAnna(base_period="universal")},
                cohort_periods=[8],
                treatment_fraction=0.3,
                n_simulations=30,
                seed=1,
                progress=False,
                event_study=True,
            )
        surface = result.event_study_results[LABEL]
        assert getattr(surface, _PLACEBO_WINDOW, None) is None
        assert getattr(surface, _PLACEBO_SIZE, None) is None
        assert "ci_lower" not in getattr(surface, _PRETEST_RECORD)
        assert "pretest_agrees" in result._event_study_checks[LABEL]

    def test_capture_only_in_the_no_effect_date_cell(self, panel, monkeypatch):
        calls = []
        original = design_module._event_study_record

        def spy(result, intervals=False):
            calls.append(intervals)
            return original(result, intervals=intervals)

        monkeypatch.setattr(design_module, "_event_study_record", spy)
        run_declared(panel, effect_sizes=[1.0], power=0.8)
        assert len(calls) == N_DATES and all(calls)

    def _failing_at(self, monkeypatch, indices):
        original = design_module._event_study_record
        count = {"n": 0}

        def patched(result, intervals=False):
            index = count["n"]
            count["n"] += 1
            if index in indices:
                return None
            return original(result, intervals=intervals)

        monkeypatch.setattr(design_module, "_event_study_record", patched)

    def test_failure_at_the_declared_date_leaves_no_surface(self, panel, monkeypatch):
        self._failing_at(monkeypatch, {0})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                {LABEL: CallawaySantAnna(base_period="universal")},
                cohort_periods=[COHORT],
                treated_units=DECLARED,
                n_pre=N_PRE,
                n_simulations=90,
                seed=7,
                progress=False,
                event_study=True,
            )
        assert result.event_study_results == {}
        assert any("declared adoption period" in str(w.message) for w in caught)

    def test_a_middle_date_failure_keeps_alignment(self, panel, monkeypatch):
        self._failing_at(monkeypatch, {5})
        result = run_declared(panel)
        checks = result._event_study_checks[LABEL]
        assert checks["n_draws"] == N_DATES - 1 and checks["n_excluded"] == 1
        containers = [hand_container(panel, date) for i, date in enumerate(DATES) if i != 5]
        draws = np.vstack(
            [np.asarray(c.att)[~c.is_reference & np.isfinite(c.se)] for c in containers]
        )
        surface = result.event_study_results[LABEL]
        np.testing.assert_allclose(
            surface.att[~surface.is_reference], draws.mean(axis=0), atol=1e-12
        )

    @pytest.mark.parametrize("n_failed, kept", [(3, True), (4, False)])
    def test_ten_percent_rule(self, panel, monkeypatch, n_failed, kept):
        # 3 of 35 dates is 8.6%, 4 of 35 is 11.4%.
        self._failing_at(monkeypatch, set(range(1, 1 + n_failed)))
        result = run_declared(panel)
        assert (LABEL in result.event_study_results) is kept

    def test_minimum_count_message(self, diagnosis):
        surface = diagnosis.event_study_results[LABEL]
        draws, _ = design_module._placebo_draw_record(surface)
        record = getattr(surface, _PRETEST_RECORD)
        assert len(draws) == N_DATES and record["ci_lower"].shape[0] == N_DATES
        template = _event_study_record(_FakeResult(draws[0]), intervals=True)
        assert template is not None
        too_few = [template] * (2 * WINDOW - 1)
        out, checks, reason = _placebo_event_study(CallawaySantAnna(), too_few, 0.05, window=WINDOW)
        assert out is None and checks is None
        assert f"at least {2 * WINDOW} needed" in reason and "smaller n_pre" in reason

    def test_rank_deficient_message_names_the_dates(self, diagnosis):
        surface = diagnosis.event_study_results[LABEL]
        draws, _ = design_module._placebo_draw_record(surface)
        template = _event_study_record(_FakeResult(draws[0]), intervals=True)
        identical = [template] * (2 * WINDOW + 4)
        _, _, reason = _placebo_event_study(CallawaySantAnna(), identical, 0.05, window=WINDOW)
        assert "placebo dates" in reason and "resample_units" not in reason

    def test_non_finite_pre_period_interval_is_not_a_record(self, diagnosis):
        surface = diagnosis.event_study_results[LABEL]
        draws, _ = design_module._placebo_draw_record(surface)
        container = draws[0]
        lower = np.asarray(container.conf_int_lower, dtype=float).copy()
        pre = np.flatnonzero(~container.is_reference & (np.asarray(container.event_time) < 0))
        lower[pre[0]] = np.nan
        broken = dataclasses.replace(container, conf_int_lower=lower)
        assert _event_study_record(_FakeResult(broken), intervals=True) is None
        assert _event_study_record(_FakeResult(broken)) is not None

    def test_irregular_calendar_excludes_dates_spanning_the_gap(self):
        periods = [p for p in range(1, 82) if p != 3]  # one gap early in the history
        panel = panel_ar1(periods=periods, seed=6)
        result = run_declared(panel, cohort_periods=[80])
        checks = result._event_study_checks[LABEL]
        assert checks["n_excluded"] > 0
        assert checks["n_excluded"] / (checks["n_excluded"] + checks["n_draws"]) <= 0.10

    def test_irregular_calendar_short_history_has_no_surface(self):
        periods = [p for p in range(1, 41) if p != 30]  # gap inside many windows
        panel = panel_ar1(periods=periods, seed=6)
        result = run_declared(panel, cohort_periods=[39])
        assert result.event_study_results == {}


class _FakeResult:
    """A fit result whose event study is a given container."""

    def __init__(self, container):
        self._container = container

    def aggregate(self, kind):
        assert kind == "event_study"
        return self._container


class TestTreatedUnitsEventStudyReporting:
    def test_summary_in_dates_wording(self, diagnosis):
        text = diagnosis.summary()
        assert "Dates Excl." in text
        assert "effective dates (window 6)" in text
        assert "PreTrendsPower counts planned power over the same dates" in text

    def test_pickle_round_trip_keeps_the_attributes(self, diagnosis):
        copy = pickle.loads(pickle.dumps(diagnosis))
        surface = copy.event_study_results[LABEL]
        assert getattr(surface, _PLACEBO_WINDOW) == WINDOW
        assert getattr(surface, _PLACEBO_SIZE) == getattr(
            diagnosis.event_study_results[LABEL], _PLACEBO_SIZE
        )
        assert "ci_lower" in getattr(surface, _PRETEST_RECORD)

    def test_failed_size_check_warns_and_explains(self):
        panel = panel_ar1(slope=1.0, seed=8)  # the declared units drift away
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                {LABEL: CallawaySantAnna(base_period="universal")},
                cohort_periods=[COHORT],
                treated_units=DECLARED,
                n_pre=N_PRE,
                n_simulations=90,
                seed=7,
                progress=False,
                event_study=True,
            )
        assert not result.size_controlled[LABEL]
        messages = [str(w.message) for w in caught]
        assert any("will be withheld" in m for m in messages)
        assert all(w.filename == __file__ for w in caught if "will be withheld" in str(w.message))
        size = getattr(result.event_study_results[LABEL], _PLACEBO_SIZE)
        assert size["dates"] is False and size["cause"]
        assert "fails the placebo-date check" in result.summary()
        with pytest.raises(ValueError, match="placebo-date check failed"):
            PreTrendsPower().fit(result)
        with pytest.raises(ValueError, match="Planned sensitivity power is not reported"):
            HonestDiD().power_by_M(result, progress=False)

    def test_event_study_runs_both_consumers(self, diagnosis):
        surface = passing(pickle.loads(pickle.dumps(diagnosis.event_study_results[LABEL])))
        result = PreTrendsPower().fit(surface)
        assert result.planned_intervals is not None
        table = HonestDiD(method="relative_magnitude").power_by_M(
            surface, M_grid=[0.5], progress=False
        )
        assert table["n_simulations"].iloc[0] == N_DATES


# ---------------------------------------------------------------------------
# Counted planning
# ---------------------------------------------------------------------------


def _brute_mdv(lo, hi, empty, target):
    """The MDV by exact evaluation at every end and on every gap."""
    ends = np.concatenate([lo[~empty], hi[~empty], -lo[~empty], -hi[~empty]])
    ends = np.unique(np.concatenate([[0.0], ends[np.isfinite(ends) & (ends >= 0)]]))
    probes = list(ends) + [np.nextafter(e, np.inf) for e in ends]
    probes += [0.5 * (a + b) for a, b in zip(ends[:-1], ends[1:])]
    probes.append(ends[-1] + 1.0)
    below = [p for p in probes if _counted_power(lo, hi, empty, p) < target]
    if not below:
        return 0.0
    worst = max(below)
    larger = ends[ends > worst]
    if np.any(ends == worst):
        return float(worst)
    return float(larger[0]) if larger.size else np.inf


def _intervals(pairs, n_empty=0):
    lo = np.array([a for a, _ in pairs] + [0.0] * n_empty, dtype=float)
    hi = np.array([b for _, b in pairs] + [0.0] * n_empty, dtype=float)
    empty = np.array([False] * len(pairs) + [True] * n_empty)
    return lo, hi, empty


class TestCountedHelpers:
    def test_acceptance_intervals_by_hand(self):
        lower = np.array([[-1.0, -2.0, -0.5], [0.5, -1.0, -1.0], [-1.0, -1.0, 0.2]])
        upper = np.array([[1.0, 2.0, 0.5], [1.5, 1.0, 1.0], [1.0, 1.0, 0.4]])
        lo, hi, empty = _acceptance_intervals(lower, upper, np.array([2.0, -1.0, 0.0]))
        # date 0: w=2 -> [-0.5, 0.5]; w=-1 -> [-2, 2]; w=0 contains zero
        assert (lo[0], hi[0], empty[0]) == (-0.5, 0.5, False)
        # date 1: w=2 -> [-0.75, -0.25]; w=-1 -> [-1, 1]
        assert (lo[1], hi[1], empty[1]) == (-0.75, -0.25, False)
        # date 2: zero-weight period excludes zero -> empty
        assert empty[2]

    def test_disjoint_constraints_are_empty(self):
        lower = np.array([[0.5, -3.0]])
        upper = np.array([[1.0, -2.0]])
        _, _, empty = _acceptance_intervals(lower, upper, np.array([1.0, 1.0]))
        assert empty[0]

    def test_non_finite_weight_raises(self):
        with pytest.raises(ValueError, match="finite"):
            _acceptance_intervals(np.zeros((1, 2)), np.ones((1, 2)), np.array([1.0, np.nan]))

    @pytest.mark.parametrize(
        "pairs, n_empty, expected",
        [
            ([(1.5, 2.0), (1.5, 2.0)], 3, 2.0),
            ([(0.0, 1.0), (1.0, 2.0)], 3, 1.0),
            ([(-1.0, 1.0)] * 10, 0, 1.0),
            ([(0.5, 1.5), (-1.5, -0.5), (0.2, 3.0), (-3.0, 4.0)], 1, 3.0),
            ([(-3.0, -1.0)] * 9 + [(1.0, 2.0)], 0, 3.0),
        ],
    )
    def test_mdv_matches_brute_force(self, pairs, n_empty, expected):
        lo, hi, empty = _intervals(pairs, n_empty)
        assert _counted_mdv(lo, hi, empty, 0.8) == expected == _brute_mdv(lo, hi, empty, 0.8)

    def test_mdv_on_random_intervals(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            centre = rng.normal(size=30)
            half = rng.uniform(0.1, 2.0, size=30)
            lo, hi = centre - half, centre + half
            empty = rng.uniform(size=30) < 0.1
            assert _counted_mdv(lo, hi, empty, 0.8) == _brute_mdv(lo, hi, empty, 0.8)

    def test_mdv_with_ties_and_infinite_ends(self):
        lo = np.array([-np.inf, 0.5, 0.5, -1.0, 0.5, -0.5])
        hi = np.array([np.inf, 1.0, 1.0, 0.5, 2.0, 0.5])
        empty = np.array([False, False, False, False, True, False])
        for target in (0.3, 0.5, 0.6, 0.7, 0.9):
            assert _counted_mdv(lo, hi, empty, target) == _brute_mdv(lo, hi, empty, target)

    def test_mdv_on_many_dates_is_fast(self):
        rng = np.random.default_rng(1)
        centre = rng.normal(size=20000)
        lo, hi = centre - 1.0, centre + 1.0
        empty = np.zeros(20000, dtype=bool)
        started = time.perf_counter()
        _counted_mdv(lo, hi, empty, 0.8)
        assert time.perf_counter() - started < 1.0

    def test_target_already_met_at_every_magnitude(self):
        lo, hi, empty = _intervals([(1.0, 2.0)], 9)
        assert _counted_mdv(lo, hi, empty, 0.8) == 0.0

    def test_no_midpoint_rounding(self):
        a = 1.0
        b = np.nextafter(a, 2.0)
        lo, hi, empty = _intervals([(0.0, a), (0.5, a), (b, 2.0)], 2)
        assert _counted_mdv(lo, hi, empty, 0.8) == a == _brute_mdv(lo, hi, empty, 0.8)
        # Power on (a, b) and just above a: every date rejects but the last two.
        assert _counted_power_above(lo, hi, empty, a) == pytest.approx(1.0)

    def test_all_zero_weights(self):
        lower = np.array([[-1.0], [0.5], [-1.0], [0.2], [0.3]])
        upper = np.array([[1.0], [1.0], [1.0], [1.0], [1.0]])
        lo, hi, empty = _acceptance_intervals(lower, upper, np.array([0.0]))
        assert empty.sum() == 3
        assert _counted_mdv(lo, hi, empty, 0.5) == 0.0
        assert _counted_mdv(lo, hi, empty, 0.8) == np.inf

    def test_power_is_the_weaker_direction_and_symmetric(self):
        lo, hi, empty = _intervals([(-1.0, 3.0)] * 5 + [(-3.0, 1.0)])
        assert _counted_power(lo, hi, empty, 2.0) == pytest.approx(1 / 6)
        assert _counted_power(lo, hi, empty, -2.0) == _counted_power(lo, hi, empty, 2.0)


class TestCountedPlanning:
    def test_fit_reports_counted_power(self, surface):
        result = PreTrendsPower(violation_type="linear").fit(surface)
        lo, hi, empty = result.planned_intervals
        assert result.mdv == _counted_mdv(lo, hi, empty, 0.8)
        assert result.violation_magnitude > result.mdv
        assert result.power >= result.target_power and result.power_adequate
        assert result.power == _counted_power_above(lo, hi, empty, result.mdv)
        assert result.power == result.power_at(result.violation_magnitude)
        assert np.isnan(result.critical_value)
        assert np.isnan(result.test_statistic) and np.isnan(result.noncentrality)
        assert result.nis_box_probability == pytest.approx(1.0 - result.power)
        assert result.covariance_source == "placebo_draws"
        text = result.summary()
        assert f"counted over {N_DATES} placebo dates" in text
        assert f"strictly above {result.mdv!r}" in text

    def test_default_power_is_power_at_the_stored_magnitude(self):
        # At the MDV itself power can be below target (an interval end is not
        # an exclusion); the default reports a magnitude above it.
        panel = panel_ar1(n_units=50, periods=range(1, 18), seed=3)
        diagnosis = run_declared(panel, cohort_periods=[16], treated_units=list(range(20)))
        assert diagnosis.size_controlled[LABEL]
        planner = PreTrendsPower(violation_type="linear")
        default = planner.fit(diagnosis)
        at_mdv = planner.fit(diagnosis, M=default.mdv)
        assert default.power >= 0.8 > at_mdv.power
        assert default.power == default.power_at(default.violation_magnitude)
        assert at_mdv.power == default.power_at(default.mdv)
        curve = planner.power_curve(diagnosis, M_grid=[default.mdv, default.violation_magnitude])
        assert list(curve.powers) == [at_mdv.power, default.power]
        assert default.to_dict()["violation_magnitude"] == default.violation_magnitude
        assert f"strictly above {default.mdv!r}" in at_mdv.summary()
        assert f"for every violation strictly above {default.mdv!r}" in default.summary()
        # The printed threshold round-trips to the stored one.
        assert default.power_at(float(repr(default.mdv))) == at_mdv.power
        text = default.summary()
        assert f"Minimum detectable violation (MDV): {default.mdv!r}" in text
        printed = {
            line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip()
            for line in text.splitlines()
            if line.startswith(("Violation magnitude (M):", "Minimum detectable violation:"))
        }
        assert float(printed["Minimum detectable violation"]) == default.mdv
        assert float(printed["Violation magnitude (M)"]) == default.violation_magnitude

    def test_summary_keeps_small_and_infinite_mdvs(self, surface):
        planner = PreTrendsPower(violation_type="linear")
        mdv = planner.fit(surface).mdv
        lo, hi, empty = PreTrendsPower(violation_type="linear").fit(surface).planned_intervals
        small = dataclasses.replace(
            planner.fit(surface, M=mdv / 2),
            mdv=mdv * 1e-3,
            planned_intervals=(lo * 1e-3, hi * 1e-3, empty),
            power=0.1,
        )
        assert f"strictly above {mdv * 1e-3!r}" in small.summary()
        assert "0.0000" not in small.summary()
        never = dataclasses.replace(small, mdv=float("inf"))
        assert "No finite violation reaches 80% power" in never.summary()

    def test_zero_counted_mdv_with_power_below_target_at_zero(self, surface):
        """Closed intervals [0, 1] and [-1, 0] at a 50% target: counted power
        is 0 at M = 0 and at least 50% above it, so the MDV is 0 but the
        summary must not say the target is met with no violation."""
        base = PreTrendsPower(violation_type="linear").fit(surface)
        lo = np.array([0.0, -1.0])
        hi = np.array([1.0, 0.0])
        empty = np.array([False, False])
        assert _counted_power(lo, hi, empty, 0.0) == 0.0
        assert _counted_power(lo, hi, empty, 1e-9) >= 0.5
        assert _counted_mdv(lo, hi, empty, 0.5) == 0.0
        res = dataclasses.replace(
            base, mdv=0.0, target_power=0.5, planned_intervals=(lo, hi, empty)
        )
        text = res.summary()
        assert "strictly above 0" in text
        assert "met with no violation" not in text
        assert res.is_informative is False
        met = dataclasses.replace(
            res, planned_intervals=(np.array([1.0, 1.0]), np.array([2.0, 2.0]), empty)
        )
        assert met.power_at(0.0) == 1.0
        assert "met with no violation" in met.summary()

    def test_counted_curve_grid_uses_counted_benchmark_mdv(self, surface):
        """A zero counted MDV at a 5% target: the automatic grid ends at 2.5
        times the counted MDV at 0.80 from the same intervals (2 here, so 5),
        not at 10 * max(se)."""
        lo = np.concatenate([np.full(18, -2.0), [0.05, -0.07]])
        hi = np.concatenate([np.full(18, 2.0), [0.07, -0.05]])
        empty = np.zeros(20, dtype=bool)
        assert _counted_mdv(lo, hi, empty, 0.05) == 0.0
        assert _counted_mdv(lo, hi, empty, 0.80) == 2.0
        planner = PreTrendsPower(violation_type="linear", power=0.05)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(PreTrendsPower, "_counted_intervals", lambda self, *a, **k: (lo, hi, empty))
            curve = planner.power_curve(surface, n_points=11)
        assert curve.mdv == 0.0
        assert curve.M_values[-1] == pytest.approx(5.0, rel=1e-12)
        assert curve.powers[-1] >= 0.8

    def test_counted_curve_plots_points_not_a_line(self, surface):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from diff_diff.visualization import plot_pretrends_power

        curve = PreTrendsPower(violation_type="linear").power_curve(surface, n_points=7)
        assert curve.counted
        exported = curve.to_dataframe()
        assert exported["counted"].all()
        # An empty slice keeps its mode; a non-Boolean column is not the flag.
        ax = plot_pretrends_power(exported.iloc[:0], mdv=curve.mdv, show=False)
        assert ax.lines[0].get_linestyle() == "None"
        plt.close(ax.get_figure())
        other = exported.assign(counted="yes")
        ax = plot_pretrends_power(other, mdv=curve.mdv, show=False)
        assert ax.lines[0].get_linestyle() == "-"
        plt.close(ax.get_figure())
        for ax in (
            plot_pretrends_power(curve, show=False),
            plot_pretrends_power(exported, mdv=curve.mdv, show=False),
            curve.plot(),
        ):
            line = ax.lines[0]
            assert line.get_linestyle() == "None" and line.get_marker() == "o"
            assert not ax.collections  # no interpolated point at the MDV
            labels = ax.get_legend_handles_labels()[1]
            assert f"MDV = {curve.mdv!r}" in labels
            plt.close(ax.get_figure())
        try:
            import plotly  # noqa: F401
        except ImportError:
            pass
        else:
            for source in (curve, exported):
                fig = plot_pretrends_power(source, mdv=curve.mdv, backend="plotly", show=False)
                assert fig.data[0].mode == "markers"
        # A small counted MDV is labelled exactly, not rounded to zero.
        scaled = PreTrendsPower(violation_type="linear").fit(surface)
        tiny = dataclasses.replace(scaled, mdv=4e-05)
        ax = plot_pretrends_power(tiny, show=False)
        assert "MDV = 4e-05" in ax.get_legend_handles_labels()[1]
        plt.close(ax.get_figure())
        # A single fit shows its own evaluated power as a point.
        ax = plot_pretrends_power(scaled, show=False)
        (dot,) = [ln for ln in ax.lines if ln.get_marker() == "o"]
        assert list(dot.get_xdata()) == [scaled.violation_magnitude]
        assert list(dot.get_ydata()) == [scaled.power]
        plt.close(ax.get_figure())
        try:
            import plotly  # noqa: F401
        except ImportError:
            pass
        else:
            fig = plot_pretrends_power(scaled, backend="plotly", show=False)
            assert [t.y[0] for t in fig.data if t.mode == "markers"] == [scaled.power]
        tiny_curve = dataclasses.replace(curve, mdv=4e-05, M_values=curve.M_values * 1e-4)
        assert "4e-05" in tiny_curve.summary() and "0.0000 " not in tiny_curve.summary()
        assert "mdv=4e-05" in repr(tiny_curve)
        assert "mdv=4e-05" in repr(tiny)
        # The target line follows the curve's own target.
        curve_90 = PreTrendsPower(violation_type="linear", power=0.9).power_curve(surface)
        ax = plot_pretrends_power(curve_90, show=False)
        assert "Target power (90%)" in ax.get_legend_handles_labels()[1]
        plt.close(ax.get_figure())
        ax = plot_pretrends_power(curve_90.to_dataframe(), show=False)
        assert "Target power (80%)" in ax.get_legend_handles_labels()[1]
        plt.close(ax.get_figure())
        # Styling arguments are accepted; the default stays points only.
        for style in (
            dict(marker="x"),
            dict(linestyle="none"),
            dict(ls="none"),
            dict(linestyle="-", marker="s"),
            dict(ls="--"),
        ):
            ax = curve.plot(**style)
            assert ax.lines[0].get_linestyle() == "None"
            plt.close(ax.get_figure())

    def test_default_magnitude_survives_shifting_the_intervals(self):
        # One date, interval [-0.07, 0.07], weight 3: the next float above the
        # MDV rounds back onto the interval end when the shift is applied.
        ci_lo, ci_hi, weights = np.array([[-0.07]]), np.array([[0.07]]), np.array([3.0])
        lo, hi, empty = _acceptance_intervals(ci_lo, ci_hi, weights)
        mdv = _counted_mdv(lo, hi, empty, 0.8)
        nudged = np.nextafter(mdv, np.inf)
        assert ci_lo[0, 0] + nudged * weights[0] == 0.0  # the rounding the default avoids

        def shifted_power(m):
            def share(x):
                shifted_lo, shifted_hi = ci_lo + x * weights, ci_hi + x * weights
                return np.mean(np.any((shifted_lo > 0) | (shifted_hi < 0), axis=1))

            return min(share(m), share(-m))

        default = _counted_default_magnitude(lo, hi, empty, mdv, fallback=1.0)
        assert default == 2.0 * mdv
        assert _counted_power(lo, hi, empty, default) == shifted_power(default) == 1.0

    def test_default_magnitude_skips_ends_a_float_apart(self):
        # 20 dates end at 0.07 / 3 on a weight-3 period; 5 dates end one float
        # above it on a weight-1 period. The gap between them is too narrow.
        third = 0.07 / 3.0
        nudged = np.nextafter(third, 1.0)
        ci_lo = np.array([[-0.07, -1.0]] * 20 + [[-1.0, -nudged]] * 5)
        ci_hi = np.array([[0.07, 1.0]] * 20 + [[1.0, nudged]] * 5)
        weights = np.array([3.0, 1.0])
        lo, hi, empty = _acceptance_intervals(ci_lo, ci_hi, weights)
        mdv = _counted_mdv(lo, hi, empty, 0.8)
        default = _counted_default_magnitude(lo, hi, empty, mdv, fallback=1.0)
        assert default > 2.0 * nudged * 0.99

        def shifted_power(m):
            def share(x):
                shifted_lo, shifted_hi = ci_lo + x * weights, ci_hi + x * weights
                return np.mean(np.any((shifted_lo > 0) | (shifted_hi < 0), axis=1))

            return min(share(m), share(-m))

        assert _counted_power(lo, hi, empty, default) == shifted_power(default) >= 0.8

    def test_default_magnitude_with_subnormal_ends(self):
        tiny = 1e-315
        lo, hi, empty = _intervals(
            [(-tiny, tiny)] * 20 + [(-np.nextafter(tiny, 1.0), np.nextafter(tiny, 1.0))] * 5
        )
        mdv = _counted_mdv(lo, hi, empty, 0.8)
        default = _counted_default_magnitude(lo, hi, empty, mdv, fallback=1.0)
        assert default > mdv
        assert _counted_power(lo, hi, empty, default) >= 0.8

    def test_default_magnitude_is_inside_the_gap_above_the_mdv(self):
        lo, hi, empty = _intervals([(-1.0, 1.0), (-2.0, 2.0), (-3.0, 3.0)])
        mdv = _counted_mdv(lo, hi, empty, 0.6)
        assert mdv == 2.0
        assert _counted_default_magnitude(lo, hi, empty, mdv, fallback=9.0) == 2.5
        none_move = np.array([-np.inf]), np.array([np.inf]), np.array([False])
        assert _counted_default_magnitude(*none_move, 0.0, fallback=9.0) == 9.0

    def test_explicit_m_is_exact_and_symmetric(self, surface):
        planner = PreTrendsPower(violation_type="linear")
        m = 2.0 * planner.fit(surface).mdv
        result = planner.fit(surface, M=m)
        assert result.planned_intervals is not None
        lo, hi, empty = result.planned_intervals
        assert result.power == _counted_power(lo, hi, empty, m) >= result.target_power
        assert result.power_at(-m) == result.power_at(m) == result.power
        assert "violations of magnitude" in result.summary()

    def test_power_adequate_has_no_tolerance_band(self, surface):
        result = PreTrendsPower(violation_type="linear").fit(surface)
        below = dataclasses.replace(result, power=result.target_power - 1e-4)
        assert not below.power_adequate

    def test_power_at_zero_is_the_counted_pretest_rate(self, surface, diagnosis):
        result = PreTrendsPower(violation_type="linear").fit(surface)
        assert (
            result.power_at(0.0) == diagnosis._event_study_checks[LABEL]["pretest_rejection_rate"]
        )

    def test_power_curve_agrees_with_fit(self, surface):
        planner = PreTrendsPower(violation_type="linear")
        result = planner.fit(surface)
        curve = planner.power_curve(surface, n_points=25)
        assert curve.mdv == result.mdv
        for m, p in zip(curve.M_values, curve.powers):
            if m != result.mdv:
                assert p == result.power_at(m)

    def test_power_by_pre_periods_rows_equal_direct_fits(self, surface):
        planner = PreTrendsPower(violation_type="linear")
        table = planner.power_by_pre_periods(surface, M=0.2)
        labels = getattr(surface, _PRETEST_RECORD)["labels"]
        for _, row in table.iterrows():
            tested = list(row["pre_periods"])
            direct = planner.fit(surface, M=0.2, pre_periods=tested)
            assert row["mdv"] == direct.mdv
            assert row["power"] == direct.power
            assert row["power_no_violation"] == row["placebo_rejection_rate"]
            assert row["power_no_violation"] == direct.power_at(0.0)
        assert len(table) == len(labels)

    def test_duplicate_pre_periods(self, surface):
        planner = PreTrendsPower(violation_type="linear")
        labels = getattr(surface, _PRETEST_RECORD)["labels"]
        once = planner.fit(surface, pre_periods=labels[-2:])
        twice = planner.fit(surface, pre_periods=labels[-2:] + [labels[-1]])
        assert once.mdv == twice.mdv and once.power == twice.power

    def test_to_dict_keys_unchanged(self, surface):
        keys = set(PreTrendsPower().fit(surface).to_dict())
        assert "planned_intervals" not in keys and "n_planned_dates" not in keys
        assert keys == set(PreTrendsPower().fit(surface).to_dataframe().columns)

    def test_old_pickle_without_intervals(self, surface):
        result = PreTrendsPower().fit(surface, M=0.2)
        state = dict(result.__dict__)
        del state["planned_intervals"]
        old = object.__new__(type(result))
        old.__dict__.update(state)
        assert old.planned_intervals is None

    def test_level_must_match(self, surface):
        for call in ("fit", "power_curve", "power_by_pre_periods"):
            with pytest.raises(ValueError, match="alpha=0.05"):
                getattr(PreTrendsPower(alpha=0.10), call)(surface)
            # Compared exactly: the intervals were built at the diagnosis level.
            with pytest.raises(ValueError, match=r"got alpha=0\.0500000000005\)"):
                getattr(PreTrendsPower(alpha=0.0500000000005), call)(surface)

    def test_wald_is_refused(self, surface):
        for call in ("fit", "power_curve", "power_by_pre_periods"):
            with pytest.raises(ValueError, match="pretest_form='nis' only"):
                getattr(PreTrendsPower(pretest_form="wald"), call)(surface)

    @pytest.mark.parametrize("failed", ["units", "dates"])
    def test_withheld_on_a_failed_size_check(self, surface, failed):
        record = dict(getattr(surface, _PLACEBO_SIZE))
        record[failed] = False
        record["cause"] = "a stated cause."
        setattr(surface, _PLACEBO_SIZE, record)
        which = "random-units" if failed == "units" else "placebo-date"
        for call in ("fit", "power_curve", "power_by_pre_periods"):
            with pytest.raises(ValueError, match=f"'{LABEL}': its {which} check failed"):
                getattr(PreTrendsPower(), call)(surface)
        with pytest.raises(ValueError, match="Planned sensitivity power"):
            HonestDiD().power_by_M(surface, progress=False)


# ---------------------------------------------------------------------------
# HonestDiD.power_by_M
# ---------------------------------------------------------------------------


class TestDeclaredSensitivity:
    def test_effective_count_widens_the_bound(self):
        lower = np.full(60, -1.0)
        upper = np.full(60, 1.0)
        upper[:9] = -0.1  # 15% reject
        raw = _score_planned_intervals(lower, upper, 0, 0.05, 0.8, None)
        dated = _score_planned_intervals(lower, upper, 0, 0.05, 0.8, None, window=6)
        assert not raw["size_controlled"] and dated["size_controlled"]

    def test_ceiling_at_large_alpha(self):
        lower = np.full(100, -1.0)
        upper = np.full(100, 1.0)
        upper[:20] = -0.1  # 20% reject
        raw = _score_planned_intervals(lower, upper, 0, 0.3, 0.8, None)
        dated = _score_planned_intervals(lower, upper, 0, 0.3, 0.8, None, window=30)
        assert raw["size_controlled"] and not dated["size_controlled"]

    def test_rows_use_their_own_scored_count(self):
        lower = np.full(60, -1.0)
        upper = np.full(60, 1.0)
        upper[:9] = -0.1
        lower_lost = lower.copy()
        lower_lost[50:] = np.nan
        full = _score_planned_intervals(lower, upper, 0, 0.05, 0.8, None, window=6)
        fewer = _score_planned_intervals(lower_lost, upper, 0, 0.05, 0.8, None, window=6)
        assert full["n_simulations"] == 60 and fewer["n_simulations"] == 50

    def test_size_verdict_uses_the_scored_count(self):
        """9 rejections in 44 scored dates (20.45%) pass the 44-date bound
        (20.77%); the bound for all 48 dates (20.10%) would fail them."""
        lower = np.full(48, -1.0)
        upper = np.full(48, 1.0)
        upper[:9] = -0.1
        lower[44:] = np.nan  # four lost dates, under the 10% limit
        row = _score_planned_intervals(lower, upper, 0, 0.05, 0.8, None, window=6)
        assert row["n_simulations"] == 44 and row["n_simulation_failures"] == 4
        rate = row["placebo_rejection_rate"]
        assert _size_bound(0.05, 48 / 6) < rate < _size_bound(0.05, 44 / 6)
        assert row["size_controlled"]

    @pytest.mark.parametrize("alpha", [1 / 3, 0.5, 0.9])
    def test_power_by_m_refuses_alpha_of_a_third_or_more(self, surface, alpha):
        """From alpha = 1/3 the placebo-date bound (at least 1.5 x alpha)
        reaches its ceiling of 0.5, so every row would fail the size check."""
        with pytest.raises(ValueError, match="alpha must be below 1/3"):
            HonestDiD(method="relative_magnitude", alpha=alpha).power_by_M(
                surface, M_grid=[0.5], power=0.8, progress=False
            )

    def test_power_by_m_on_a_bare_surface(self, surface):
        table = HonestDiD(method="relative_magnitude").power_by_M(
            surface, M_grid=[0.5], power=0.8, progress=False
        )
        draws, _ = design_module._placebo_draw_record(surface)
        intervals = [HonestDiD(method="relative_magnitude").fit(d, M=0.5) for d in draws]
        expected = _score_planned_intervals(
            np.array([i.ci_lb for i in intervals]),
            np.array([i.ci_ub for i in intervals]),
            0,
            0.05,
            0.8,
            None,
            window=WINDOW,
        )
        assert table["mde"].iloc[0] == expected["mde"]
        assert table["size_controlled"].iloc[0] == expected["size_controlled"]
