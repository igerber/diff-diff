"""Method tests for ForecastedTreatmentEffects.

Botosaru, Giacomini & Weidner (2027), J. Econometrics 259, 106358: Equation 4 (estimator),
Definition 1 (forecast), Lemma 2 (weights), Appendix B (cross-sectional variance). The
placebo-date standard error is this library's addition.
"""

import json
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from diff_diff import ForecastedTreatmentEffects
from diff_diff._placebo_calibration import calibrated_se, placebo_positions
from diff_diff.forecasted_effects import _forecast_weights

GOLDEN = Path(__file__).parents[1] / "benchmarks" / "data" / "forecasted_effects_golden.json"
COLUMNS = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")


def panel(y, launch):
    """A long panel from outcomes (units by periods); ``launch`` is a position."""
    y = np.atleast_2d(y)
    unit, time = np.indices(y.shape)
    return pd.DataFrame(
        {"unit": unit.ravel(), "time": time.ravel() + 1, "y": y.ravel(), "first_treat": launch + 1}
    )


def fit(y, launch, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*(cross_sectional|no standard error).*")
        return ForecastedTreatmentEffects(*args, **kwargs).fit(panel(y, launch), **COLUMNS)


def exact_weights(window, degree, length):
    """H (X'X)^-1 X' in rational arithmetic (Lemma 2)."""
    times = [Fraction(t) for t in range(-window, 0)]
    k = degree + 1
    x = [[t**j for j in range(k)] for t in times]
    rows = []
    for ahead in range(length):
        target = [Fraction(ahead) ** j for j in range(k)]
        # Solve (X'X) a = target by Gauss-Jordan elimination.
        m = [[sum(r[i] * r[j] for r in x) for j in range(k)] + [target[i]] for i in range(k)]
        for c in range(k):
            pivot = next(i for i in range(c, k) if m[i][c] != 0)
            m[c], m[pivot] = m[pivot], m[c]
            m[c] = [v / m[c][c] for v in m[c]]
            for i in range(k):
                if i != c:
                    m[i] = [a - m[i][c] * b for a, b in zip(m[i], m[c])]
        rows.append([float(sum(r[j] * m[j][k] for j in range(k))) for r in x])
    return np.array(rows)


class TestWeights:
    @pytest.mark.parametrize("degree", range(1, 6))
    @pytest.mark.parametrize("extra", [0, 1, 20])
    @pytest.mark.parametrize("length", [1, 12])
    def test_match_exact_arithmetic(self, degree, extra, length):
        window = degree + 1 + extra
        got, want = _forecast_weights(window, degree, length), exact_weights(window, degree, length)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-11 * np.abs(want).sum(axis=1).max())

    def test_one_period_window_repeats_the_last_outcome(self):
        data = panel(np.array([[5.0, 1.0, 2.0, 4.0, 7.0], [0.0, 3.0, 6.0, 6.0, 8.0]]), 2)
        with pytest.warns(UserWarning, match="independent units"):
            r = ForecastedTreatmentEffects(1, variance_method="cross_sectional").fit(
                data, **COLUMNS
            )
        np.testing.assert_allclose(r.to_dataframe()["att"], [2.0, 3.0, 5.5], atol=1e-14)

    def test_hand_computed(self):
        np.testing.assert_allclose(_forecast_weights(2, 1, 1), [[-1, 2]], atol=1e-14)


class TestEstimate:
    def test_hand_computed(self):
        # Window means 2 and 20, outcomes after the launch 5, 6 and 20, 24.
        y = np.array([[1.0, 3, 5, 6], [10, 30, 20, 24]])
        r = fit(y, 2, 2, variance_method="cross_sectional")
        assert r.att == pytest.approx((3 + 4 + 0 + 4) / 4)
        events = r.to_dataframe()
        np.testing.assert_allclose(events["att"], [1.5, 4.0])
        # Unit gaps 3 and 0 at event time 0: deviation 1.5, divisor n twice.
        np.testing.assert_allclose(events["se"], [1.5 / np.sqrt(2), 0.0])
        # Linear forecasts: 5, 7 and 50, 70.
        r = fit(y, 2, 2, 1, variance_method="cross_sectional")
        np.testing.assert_allclose(r.to_dataframe()["att"], [(0 - 30) / 2, (-1 - 46) / 2])

    @pytest.mark.parametrize("degree", range(6))
    def test_polynomials_up_to_the_degree_leave_no_gap(self, degree):
        t = np.arange(40) / 10
        y = np.stack(
            [np.polyval(c, t) for c in np.random.default_rng(1).normal(size=(4, degree + 1))]
        )
        r = fit(y, 36, 14, degree)
        assert abs(r.att) < 1e-9 and np.abs(r.to_dataframe()["att"]).max() < 1e-9
        if degree:
            assert abs(fit(y, 36, 14, degree - 1).att) > 1e-6

    def test_season_removes_a_seasonal_pattern_and_keeps_the_effect(self):
        rng = np.random.default_rng(2)
        t = np.arange(80)
        pattern = rng.normal(size=(3, 12))[:, t % 12]
        y = pattern + np.array([[0.1], [0.2], [-0.3]]) * t + 2.0 * (t >= 76)
        assert fit(y, 76, 10, season_length=12).att == pytest.approx(2.0, abs=1e-10)
        assert np.abs(fit(y, 76, 10).to_dataframe()["att"] - 2.0).max() > 0.1

    @pytest.mark.skipif(
        not GOLDEN.parent.is_dir(), reason="benchmarks/data is not next to this copy of the tests"
    )
    def test_r_parity(self):
        golden = json.loads(GOLDEN.read_text())
        data = pd.DataFrame(golden["panel"])
        assert len(golden["cases"]) == 18
        for case in golden["cases"]:
            with pytest.warns(UserWarning, match="independent units"):
                r = ForecastedTreatmentEffects(
                    case["forecast_window"],
                    case["trend_degree"],
                    horizon_max=2,
                    variance_method="cross_sectional",
                ).fit(data, **COLUMNS)
            row = r.to_dataframe().iloc[case["event_time"]]
            assert row["att"] == pytest.approx(case["att"], abs=1e-10)
            assert row["se"] == pytest.approx(case["se"], abs=1e-10)


class TestPlaceboDates:
    def test_positions(self):
        # Windows of 3 periods that end before 20 and leave 8 periods of history.
        np.testing.assert_array_equal(placebo_positions(20, 3, 8), [17, 14, 11, 8])
        assert len(placebo_positions(20, 3, 18)) == 0
        assert len(placebo_positions(20, 3, 17)) == 1

    def test_standard_error(self):
        misses = np.array([[1.0], [-3.0]] * 6)
        se, df = calibrated_se([4.0], misses, np.ones((12, 1)))
        assert df == 12 and se[0] == pytest.approx(np.sqrt(5 + 4 - 1))
        # A spread below the usual one takes nothing away from the misses.
        se, _ = calibrated_se([4.0], misses, np.full((12, 1), 9.0))
        assert se[0] == pytest.approx(np.sqrt(5))
        assert np.isnan(calibrated_se([4.0], misses[:11], np.ones((11, 1)))[0][0])

    @pytest.mark.parametrize("variance_method", ["placebo_dates", "cross_sectional"])
    @pytest.mark.parametrize("season", [None, 6])
    def test_inference_follows_from_the_placebo_table(self, variance_method, season):
        y = np.random.default_rng(3).normal(size=(7, 60)).cumsum(axis=1)
        r = fit(y, 57, 9, 1, season, variance_method=variance_method, alpha=0.1)
        table = r.to_dataframe("placebo_dates")
        assert r.n_placebo_dates == len(placebo_positions(57, 3, 9 + (season or 0))) >= 12
        rows = [("att", None, r.aggregate("simple").to_dataframe().iloc[0])]
        rows += [("event_time", e, row) for e, row in r.to_dataframe().iterrows()]
        for target, e, got in rows:
            part = table[table["target"] == target]
            if e is not None:
                part = part[part["event_time"] == e]
            launch, placebo = part[part["is_launch"]].iloc[0], part[~part["is_launch"]]
            se, tail = launch["cross_sectional_se"], stats.norm()
            if variance_method == "placebo_dates":
                extra = se**2 - (placebo["cross_sectional_se"] ** 2).mean()
                se = np.sqrt((placebo["gap"] ** 2).mean() + max(0, extra))
                tail = stats.t(len(placebo))
            assert got["att"] == pytest.approx(launch["gap"])
            assert got["se"] == pytest.approx(se)
            assert got["p_value"] == pytest.approx(2 * tail.sf(abs(launch["gap"] / se)))
            assert got["conf_int_upper"] == pytest.approx(launch["gap"] + tail.ppf(0.95) * se)
            if variance_method == "placebo_dates":
                assert got["df"] == len(placebo)
            else:
                assert np.isnan(got["df"])

    def test_gaps_match_a_fit_at_the_placebo_date(self):
        y = np.random.default_rng(4).normal(size=(5, 50)).cumsum(axis=1)
        table = fit(y, 48, 8, 1, 4).to_dataframe("placebo_dates")
        for date, rows in table.groupby("date"):
            # Cut the panel after that window and treat the date as the launch.
            again = fit(y[:, : date + 1], date - 1, 8, 1, 4).to_dataframe("placebo_dates")
            np.testing.assert_allclose(rows["gap"], again[again["is_launch"]]["gap"])

    def test_outcomes_from_the_launch_on_do_not_reach_the_placebo_dates(self):
        y = np.random.default_rng(5).normal(size=(5, 50))
        changed = y.copy()
        changed[:, 47:] += 100
        a, b = (fit(v, 47, 8, season_length=4).to_dataframe("placebo_dates") for v in (y, changed))
        assert not a["is_launch"].all()
        np.testing.assert_allclose(a["gap"][~a["is_launch"]], b["gap"][~b["is_launch"]], atol=1e-12)

    def test_a_shared_shock_moves_the_estimate_but_not_the_cross_sectional_se(self):
        y = np.random.default_rng(6).normal(size=(9, 50))
        shocked = y + 5.0 * (np.arange(50) >= 47)
        a, b = (fit(v, 47, 8, variance_method="cross_sectional") for v in (y, shocked))
        assert b.att - a.att == pytest.approx(5.0)
        assert b.se == pytest.approx(a.se)


# 2,000 replications judge the rate; 300 would already show a standard error that is far off.
SIZES = [
    (300, 0.01, 0.10),
    pytest.param(2000, 0.03, 0.07, marks=pytest.mark.slow),
]


@pytest.mark.parametrize("replications, low, high", SIZES)
@pytest.mark.parametrize("rho", [0.0, 0.5, 0.8])
def test_false_alarms_with_a_shared_shock(rho, replications, low, high):
    """50 units with independent noise and one AR(1) series that all of them share.

    Settings and bounds were fixed before the library code was run on them.
    """
    rng = np.random.default_rng(20270101)
    units, history, length = 50, 60, 2
    alarms = np.zeros((replications, 2))
    frame = panel(np.zeros((units, history + length)), history)
    estimators = [
        ForecastedTreatmentEffects(8, variance_method=v)
        for v in ("placebo_dates", "cross_sectional")
    ]
    for i in range(replications):
        innovations = rng.normal(size=history + length + 50)
        shared = np.zeros_like(innovations)
        for t in range(1, len(innovations)):
            shared[t] = rho * shared[t - 1] + innovations[t]
        y = shared[50:] + rng.normal(size=(units, history + length))
        frame["y"] = y.ravel()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*independent units.*")
            fits = [e.fit(frame, **COLUMNS) for e in estimators]
        assert fits[0].n_placebo_dates == 26
        alarms[i] = [f.p_value < 0.05 for f in fits]
    placebo, cross_sectional = alarms.mean(axis=0)
    assert low <= placebo <= high
    assert cross_sectional > 0.60


@pytest.mark.parametrize("replications, low, high", SIZES)
def test_false_alarms_when_regional_shocks_cancel(replications, low, high):
    """A shared shock, and now and then a large one that moves two halves of the units apart.

    The second kind raises the spread between units at some placebo dates and never moves the
    average. No such shock falls near the launch, which is where taking it out of the misses
    would do most harm.
    """
    rng = np.random.default_rng(20270102)
    units, history, length = 20, 66, 2
    half = np.where(np.arange(units) < units // 2, 1.0, -1.0)[:, None]
    frame = panel(np.zeros((units, history + length)), history)
    alarms = np.zeros((replications, 3))
    for i in range(replications):
        apart = 10 * rng.normal(size=history + length) * (rng.random(history + length) < 0.1)
        apart[history - 2 :] = 0
        y = 0.7 * rng.normal(size=history + length) + half * apart
        frame["y"] = (y + 0.1 * rng.normal(size=(units, history + length))).ravel()
        r = ForecastedTreatmentEffects(2).fit(frame, **COLUMNS)
        alarms[i] = np.array([r.p_value, *r.to_dataframe()["p_value"]]) < 0.05
    rates = alarms.mean(axis=0)
    assert ((low <= rates) & (rates <= high)).all(), rates
