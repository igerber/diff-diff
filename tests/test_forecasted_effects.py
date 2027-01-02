"""Interface, input and consumer tests for ForecastedTreatmentEffects."""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    BusinessReport,
    DiagnosticReport,
    ForecastedTreatmentEffects,
    HonestDiD,
    PreTrendsPower,
    plot_event_study,
    practitioner_next_steps,
    simulate_power,
    simulate_sample_size,
)
from tests.conftest import assert_nan_inference

COLUMNS = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")
LAUNCH = 40  # 40 periods of history: room for (40 - 6) // 2 = 17 placebo dates


def make(units=4, launch=LAUNCH, after=2, seed=0, values=None):
    periods = launch + after
    unit, time = np.indices((units, periods))
    y = np.random.default_rng(seed).normal(size=(units, periods)) if values is None else values
    return pd.DataFrame(
        {"unit": unit.ravel(), "time": time.ravel(), "y": np.ravel(y), "first_treat": launch}
    )


def quiet_fit(data, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ForecastedTreatmentEffects(*args, **kwargs).fit(data, **COLUMNS)


def same(a, b, **tolerance):
    pd.testing.assert_frame_equal(a.to_dataframe(), b.to_dataframe(), **tolerance)
    pd.testing.assert_frame_equal(
        a.to_dataframe("placebo_dates"), b.to_dataframe("placebo_dates"), **tolerance
    )
    left, right = a.aggregate("simple").to_dataframe(), b.aggregate("simple").to_dataframe()
    pd.testing.assert_frame_equal(left, right, **tolerance)


class TestParameters:
    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(forecast_window=0), "forecast_window must be a positive integer"),
            (dict(forecast_window=6.0), "forecast_window must be a positive integer"),
            (dict(forecast_window=True), "forecast_window must be a positive integer"),
            (dict(trend_degree=-1), "trend_degree must be an integer from 0 to 5"),
            (
                dict(trend_degree=6, forecast_window=20),
                "trend_degree must be an integer from 0 to 5",
            ),
            (dict(trend_degree=3, forecast_window=3), "too short for trend_degree=3"),
            (dict(season_length=1), "season_length must be None or an integer of at least 2"),
            (dict(horizon_max=-1), "horizon_max must be None or a non-negative integer"),
            (dict(variance_method="bootstrap"), "variance_method must be one of"),
            (dict(alpha=0), "alpha must be"),
            (dict(alpha=1), "alpha must be"),
            (dict(alpha=np.nan), "alpha must be"),
            (dict(alpha="0.05"), "alpha must be"),
        ],
    )
    def test_refused(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            ForecastedTreatmentEffects(**{"forecast_window": 6, **kwargs})
        estimator = ForecastedTreatmentEffects(6)
        before = estimator.get_params()
        with pytest.raises(ValueError, match=match):
            estimator.set_params(**kwargs)
        assert estimator.get_params() == before

    def test_window_is_required(self):
        with pytest.raises(TypeError, match="forecast_window"):
            ForecastedTreatmentEffects()

    def test_checked_again_at_fit(self):
        estimator = ForecastedTreatmentEffects(6)
        estimator.trend_degree = 9
        with pytest.raises(ValueError, match="trend_degree"):
            estimator.fit(make(), **COLUMNS)


class TestInput:
    @pytest.mark.parametrize(
        "change, match",
        [
            (lambda d: d.iloc[:0], "non-empty DataFrame"),
            (lambda d: d.drop(columns="y"), "missing columns"),
            (lambda d: pd.concat([d, d[["y"]]], axis=1), "unique columns"),
            (lambda d: d.assign(unit=d["unit"].where(d["unit"] > 0)), "must be complete"),
            (
                lambda d: d.assign(first_treat=d["first_treat"].where(d["unit"] > 0, 0)),
                "never treated",
            ),
            (
                lambda d: d.assign(first_treat=d["first_treat"].where(d["unit"] > 0, np.inf)),
                "never treated",
            ),
            (lambda d: d.assign(first_treat=LAUNCH - (d["unit"] == 0)), "share one launch date"),
            (
                lambda d: d.assign(first_treat=LAUNCH - (d["time"] == 0)),
                "constant within each unit",
            ),
            (lambda d: d.assign(first_treat=99), "launch period 99 is not in"),
            (lambda d: d[d["time"] != 10], "one apart"),
            (lambda d: d[(d["time"] != 10) | (d["unit"] != 1)], "1 of 4 units do not have every"),
            (lambda d: d[d["time"] >= LAUNCH - 5], "needs 6 periods before the launch"),
            (lambda d: d.assign(y=d["y"].where(d["time"] != 3)), "missing"),
        ],
    )
    def test_refused(self, change, match):
        estimator = ForecastedTreatmentEffects(6)
        with pytest.raises(ValueError, match=match):
            estimator.fit(change(make()), **COLUMNS)
        assert not estimator.is_fitted_ and estimator.results_ is None

    def test_one_column_in_two_roles(self):
        with pytest.raises(ValueError, match="four different columns"):
            ForecastedTreatmentEffects(6).fit(make(), "y", "unit", "time", "time")

    def test_horizon_beyond_the_data(self):
        with pytest.raises(
            ValueError, match="needs data through period 42, and the last one is 41"
        ):
            ForecastedTreatmentEffects(6, horizon_max=2).fit(make(), **COLUMNS)

    def test_season_shorter_than_the_horizon(self):
        data = make(after=4)
        with pytest.raises(ValueError, match="Use horizon_max=2 or less"):
            ForecastedTreatmentEffects(6, season_length=3).fit(data, **COLUMNS)
        assert quiet_fit(data, 6, season_length=3, horizon_max=2).horizon_max == 2

    def test_season_counts_towards_the_history(self):
        with pytest.raises(ValueError, match="needs 41 periods before the launch"):
            ForecastedTreatmentEffects(6, season_length=35).fit(make(), **COLUMNS)

    @pytest.mark.parametrize("units, few", [(2, True), (19, True), (20, False)])
    def test_cross_sectional_warns_about_few_units(self, units, few):
        with pytest.warns(UserWarning, match="assumes independent units") as caught:
            ForecastedTreatmentEffects(6, variance_method="cross_sectional").fit(
                make(units=units), **COLUMNS
            )
        assert (f"the data have {units}:" in str(caught[0].message)) == few

    def test_cross_sectional_needs_two_units(self):
        with pytest.raises(ValueError, match="needs two or more units"):
            ForecastedTreatmentEffects(6, variance_method="cross_sectional").fit(
                make(units=1), **COLUMNS
            )

    def test_extreme_extrapolation(self):
        data = make(units=1, launch=90, after=1000, values=np.ones(1090))
        with pytest.raises(ValueError, match="cannot be extended to event time 999"):
            ForecastedTreatmentEffects(6, 5).fit(data, **COLUMNS)
        # Below the limit, rounding that the forecast magnifies is not read as a finding.
        with pytest.warns(RuntimeWarning, match="rounding"):
            r = ForecastedTreatmentEffects(6, 5, horizon_max=6).fit(data, **COLUMNS)
        assert 0 < abs(r.att) < 1e-8 and r.n_placebo_dates == 12
        # Each standard error is rounding residue (withheld) or exactly zero.
        assert np.isnan(r.se) and r.to_dataframe()["se"].fillna(0).eq(0).all()
        assert r.to_dataframe()["p_value"].isna().all()


class TestSample:
    def test_later_rows_change_nothing(self):
        data = make(after=6)
        kept = data[data["time"] <= LAUNCH + 1]
        reference = quiet_fit(kept, 6)
        later = data["time"] > LAUNCH + 1
        variants = [
            data,
            data.assign(y=data["y"].where(~later, 1e6)),
            data[~later | (data["unit"] == 2)],
            data[data["time"] != LAUNCH + 2],
        ]
        for variant in variants:
            result = quiet_fit(variant, 6, horizon_max=1)
            same(result, reference)
            assert (result.n_obs, result.n_units) == (len(kept), 4)

    def test_unit_seen_only_later(self):
        data = make(after=6)
        late = data[(data["unit"] == 0) & (data["time"] > LAUNCH + 1)].assign(unit=9)
        with pytest.raises(ValueError, match="1 of 5 units"):
            ForecastedTreatmentEffects(6, horizon_max=1).fit(pd.concat([data, late]), **COLUMNS)

    def test_row_order_index_and_unit_names(self):
        data = make()
        reference = quiet_fit(data, 6, 1, 4)
        shuffled = data.sample(frac=1, random_state=1)
        same(quiet_fit(shuffled, 6, 1, 4), reference, rtol=1e-10)
        names = np.array(["d", "b", "a", "c"])[data["unit"]]
        same(quiet_fit(data.assign(unit=names), 6, 1, 4), reference, rtol=1e-10)

    def test_shifted_periods(self):
        data, reference = make(), quiet_fit(make(), 6)
        moved = data.assign(time=data["time"] + 2000, first_treat=LAUNCH + 2000)
        result = quiet_fit(moved, 6)
        pd.testing.assert_frame_equal(result.to_dataframe(), reference.to_dataframe())
        assert result.first_treat == LAUNCH + 2000
        assert result.to_dataframe("placebo_dates")["date"].max() == LAUNCH + 2000

    @pytest.mark.parametrize("factor", [1e-200, 3.0, 1e200])
    def test_outcome_scale_and_level(self, factor):
        data = make()
        a, b = quiet_fit(data, 6, 1), quiet_fit(data.assign(y=factor * data["y"]), 6, 1)
        assert b.att == pytest.approx(factor * a.att, rel=1e-9)
        assert b.se == pytest.approx(factor * a.se, rel=1e-9)
        assert b.p_value == pytest.approx(a.p_value, rel=1e-9)
        level = quiet_fit(data.assign(y=data["y"] + 1e3 * (1 + data["unit"])), 6, 1)
        assert level.att == pytest.approx(a.att, rel=1e-9)
        assert level.se == pytest.approx(a.se, rel=1e-9)

    def test_fit_changes_neither_settings_nor_data(self):
        data, estimator = make(), ForecastedTreatmentEffects(6, 1, 4, 1)
        copy, params = data.copy(), estimator.get_params()
        first, second = estimator.fit(data, **COLUMNS), estimator.fit(data, **COLUMNS)
        same(first, second)
        pd.testing.assert_frame_equal(data, copy)
        assert estimator.get_params() == params
        assert estimator.results_ is second

    def test_single_unit(self):
        r = quiet_fit(make(units=1), 6)
        table = r.to_dataframe("placebo_dates")
        assert (table["cross_sectional_se"] == 0).all()
        misses = table[~table["is_launch"] & (table["target"] == "att")]["gap"]
        assert r.se == pytest.approx(np.sqrt((misses**2).mean()))
        assert 0 < r.p_value < 1 and r.df_inference == 17

    def test_one_period_window(self):
        data = make()
        r, y = quiet_fit(data, 1), data["y"].to_numpy().reshape(4, -1)
        np.testing.assert_allclose(r.to_dataframe()["att"], (y[:, 40:] - y[:, 39:40]).mean(axis=0))


class TestWithheldInference:
    def test_eleven_placebo_dates_are_too_few(self):
        # 6 + 12 * 2 = 30 periods give 12 dates.
        with pytest.warns(UserWarning, match="room for 11 placebo dates") as record:
            r = ForecastedTreatmentEffects(6).fit(make(launch=29), **COLUMNS)
        text = str(record[0].message)
        assert len(record) == 1 and record[0].filename == __file__
        assert "takes 30 periods" in text and "the data have 29" in text
        assert "horizon_max=0 or less reaches the minimum" in text
        assert np.isfinite(r.att) and np.isnan(r.se) and r.df_inference is None
        assert_nan_inference(r.to_dict())
        events = r.to_dataframe()
        columns = ["se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper", "df"]
        assert events[columns].isna().all().all() and events["att"].notna().all()
        assert r.n_placebo_dates == 11
        assert r.to_dataframe("placebo_dates")["date"].nunique() == 12
        assert r._headline_se_withheld and r._withheld_for == "history"
        surface = r.aggregate("event_study")
        assert "No standard error at 1: the history before the launch" in surface.summary()
        assert set(events.attrs["inference_notes"]) == {0, 1}
        assert "No standard error: the history before the launch" in r.summary()

    def test_twelve_are_enough(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = ForecastedTreatmentEffects(6).fit(make(launch=30), **COLUMNS)
        assert r.n_placebo_dates == r.df_inference == 12
        assert r.to_dataframe()["se"].gt(0).all() and (r.to_dataframe()["df"] == 12).all()
        assert not r._headline_se_withheld and r._inference_withheld_reason is None

    def test_no_shorter_horizon_helps(self):
        with pytest.warns(UserWarning, match="room for 5 placebo dates") as record:
            ForecastedTreatmentEffects(6).fit(make(launch=17), **COLUMNS)
        assert "reaches the minimum" not in str(record[0].message)

    @pytest.mark.parametrize("launch, count", [(6, 0), (29, 11)])
    def test_cross_sectional_needs_no_placebo_dates(self, launch, count):
        with pytest.warns(UserWarning, match="one region"):
            r = ForecastedTreatmentEffects(6, variance_method="cross_sectional").fit(
                make(launch=launch), **COLUMNS
            )
        assert r.n_placebo_dates == count and r.se > 0 and r.df_inference is None
        table = r.to_dataframe("placebo_dates")
        assert len(table) == 3 * (count + 1) and table["is_launch"].sum() == 3
        assert "leave out shared shocks" in r.summary()

    def test_zero_standard_error(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = ForecastedTreatmentEffects(6).fit(make(values=np.zeros((4, 42))), **COLUMNS)
        assert r.att == 0 and r.se == 0
        assert_nan_inference(r.to_dict())
        assert not r._headline_se_withheld and r._inference_withheld_reason is None

    def test_rounding_level_standard_error(self):
        data = make(launch=60, values=np.full((4, 62), 0.7))
        raw = quiet_fit(data, 26).to_dataframe("placebo_dates")
        assert raw["gap"].abs().gt(0).any()  # rounding residue, not zero
        with pytest.warns(RuntimeWarning, match="rounding"):
            r = ForecastedTreatmentEffects(26).fit(data, **COLUMNS)
        assert np.isnan(r.se)
        assert_nan_inference(r.to_dict())
        assert r._headline_se_withheld and r._inference_withheld_reason is None

    def test_event_times_can_have_inference_when_the_average_has_none(self):
        # Blocks (a, -a): every two-period average and every forecast is zero.
        a = np.random.default_rng(0).integers(1, 9, size=16).astype(float)
        data = make(units=1, launch=30, values=np.ravel(np.column_stack([a, -a])))
        r = quiet_fit(data, 2)
        assert r.att == 0 and r.se == 0 and r.df_inference is None
        events = r.to_dataframe()
        assert events["p_value"].notna().all() and (events["df"] == 14).all()


class TestResults:
    def test_serialization(self):
        r = quiet_fit(make(), 6, 1, 4, 1)
        out = json.loads(json.dumps(r.to_dict()))
        assert out["att"] == r.att and out["conf_int"] == list(r.conf_int)
        assert out["season_length"] == 4 and out["horizon_max"] == 1
        assert [row["event_time"] for row in out["event_study"]] == [0, 1]
        assert len(out["placebo_dates"]) == 3 * (r.n_placebo_dates + 1)
        same(pickle.loads(pickle.dumps(r)), r)

    def test_levels(self):
        r = quiet_fit(make(), 6)
        with pytest.raises(ValueError, match="'event_study', 'simple' or 'placebo_dates'"):
            r.to_dataframe("group_time")
        with pytest.raises(ValueError, match="Unsupported aggregation type"):
            r.aggregate("group")
        surface = r.aggregate("event_study")
        assert surface.source == "ForecastedTreatmentEffectsResults"
        assert surface.event_time.tolist() == [0, 1] and surface.reference_period is None
        assert surface.base_period is None and surface.vcov is None
        assert (surface.n == 4).all() and surface.n_kind == "units"

    def test_summary(self, capsys):
        r = quiet_fit(make(), 6, alpha=0.1)
        r.print_summary()
        text = capsys.readouterr().out
        assert "90% Confidence Interval" in text and "No untreated group" in text
        with pytest.raises(ValueError, match="never recomputes"):
            r.summary(alpha=0.05)


class TestConsumers:
    @pytest.mark.parametrize("report", [BusinessReport, DiagnosticReport])
    def test_reports_refuse(self, report):
        with pytest.raises(TypeError, match="no untreated group"):
            report(quiet_fit(make(), 6))

    def test_practitioner_guidance(self):
        r = quiet_fit(make(), 6)
        out = practitioner_next_steps(r, verbose=False)
        text = json.dumps(out)
        assert "no untreated group" in out["estimator"]
        assert "parallel trends variant" not in text.lower() and "HonestDiD" not in text
        assert "check_parallel_trends" not in text
        for phrase in ("right on average", "nothing else", "how was the date chosen"):
            assert phrase in text.lower()
        assert not out["warnings"]
        short = practitioner_next_steps(quiet_fit(make(launch=29), 6), verbose=False)
        assert any("no standard error" in w for w in short["warnings"])
        paper = quiet_fit(make(), 6, variance_method="cross_sectional")
        found = practitioner_next_steps(paper, verbose=False)["warnings"]
        assert any("independent units" in w for w in found)

    @pytest.mark.parametrize(
        "launch, args, settings",
        [
            (LAUNCH, (6,), {}),
            (40, (3,), dict(season_length=4, trend_degree=1, horizon_max=1)),
            (8, (6,), dict(variance_method="cross_sectional", alpha=0.1)),
            # The half window of 6 is refused this far ahead, and then there is no longer one.
            (260, (12, 5), dict(horizon_max=18)),
            (12, (12, 5), dict(horizon_max=18, variance_method="cross_sectional")),
        ],
    )
    def test_suggested_windows_run_with_the_same_settings(self, launch, args, settings, capsys):
        data = make(launch=launch, after=settings.get("horizon_max", 1) + 1)
        r = quiet_fit(data, *args, **settings)
        (step,) = (
            s
            for s in practitioner_next_steps(r, verbose=False)["next_steps"]
            if "vary the forecast window" in s["label"]
        )
        scope = {
            "ForecastedTreatmentEffects": ForecastedTreatmentEffects,
            "data": data.rename(columns={"time": "period"}),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(step["code"], scope)
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) >= 2
        assert f"{args[0]} {r.att} {r.conf_int}" in lines
        assert all("nan" not in line for line in lines)

    def test_no_window_is_suggested_when_only_one_fits(self):
        r = quiet_fit(make(launch=6), 6, 5, variance_method="cross_sectional")
        steps = practitioner_next_steps(r, verbose=False)["next_steps"]
        assert steps and not any("vary the forecast window" in s["label"] for s in steps)

    @pytest.mark.parametrize("consumer", [HonestDiD, PreTrendsPower])
    def test_pre_period_tools_refuse(self, consumer):
        r = quiet_fit(make(), 6)
        for surface in (r, r.aggregate("event_study")):
            with pytest.raises((ValueError, TypeError)):
                consumer().fit(surface)

    def test_plot(self):
        pytest.importorskip("matplotlib").use("Agg")
        r = quiet_fit(make(), 6)
        axes = plot_event_study(r.aggregate("event_study"), show=False)
        assert axes is not None

    def test_simulated_power_names_the_short_history(self):
        calls = []

        def generator(n_units=10, seed=None, **_):
            calls.append(n_units)
            return make(units=4, launch=20, seed=seed or 0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(RuntimeError) as error:
                simulate_power(
                    ForecastedTreatmentEffects(6),
                    data_generator=generator,
                    estimator_kwargs=COLUMNS,
                    n_simulations=3,
                    seed=1,
                    progress=False,
                )
        assert calls, "the generator must have run"
        assert "room for 7 placebo dates" in str(error.value)
        assert "too few units" not in str(error.value)

    @pytest.mark.parametrize("short", [14, 2], ids=["no standard error", "no forecast"])
    def test_sample_size_search_counts_short_histories_as_non_rejections(self, short):
        """18 of 20 studies reject and two have too little history: 90%, not 100%."""
        drawn = []

        def generator(**_):
            drawn.append(0)
            launch = short if len(drawn) % 10 == 0 else 15
            data = make(units=4, launch=launch, after=1, seed=len(drawn))
            return data.assign(y=data["y"] + 50 * (data["time"] >= launch))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kwargs = dict(
                data_generator=generator,
                estimator_kwargs=COLUMNS,
                n_simulations=20,
                seed=1,
                progress=False,
            )
            alone = simulate_power(ForecastedTreatmentEffects(3), **kwargs)
            found = simulate_sample_size(
                ForecastedTreatmentEffects(3), power=0.95, n_range=(20, 24), **kwargs
            )
        assert alone.power == 1.0 and alone.n_simulation_failures == 2
        assert {step["power"] for step in found.search_path} == {0.9}

    @pytest.mark.parametrize("launch", [14, 2], ids=["no standard error", "no forecast"])
    def test_sample_size_search_stops_when_every_history_is_too_short(self, launch):
        """It says why when it reaches the largest size."""
        sizes = []

        def generator(n_units, seed, **_):
            sizes.append(n_units)
            return make(units=n_units, launch=launch, after=1, seed=seed)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(RuntimeError, match="placebo dates|periods before the launch"):
                simulate_sample_size(
                    ForecastedTreatmentEffects(3),
                    data_generator=generator,
                    estimator_kwargs=COLUMNS,
                    n_simulations=1,
                    seed=1,
                    progress=False,
                )
        assert sorted(set(sizes)) == [20, *(100 * 2**k for k in range(10))]

    @pytest.mark.parametrize("short", [14, 2], ids=["no standard error", "no forecast"])
    @pytest.mark.parametrize(
        "enough_from, n_range",
        [(21, (20, 21)), (23, (20, 26)), (99, (20, 24)), (11, None), (21, None), (101, None)],
    )
    def test_sample_size_search_passes_sizes_with_too_short_histories(
        self, short, enough_from, n_range
    ):
        """A generator whose history is long enough only from some number of units on."""

        def generator(n_units, seed, **_):
            launch = 15 if n_units >= enough_from else short
            data = make(units=n_units, launch=launch, after=1, seed=seed)
            return data.assign(y=data["y"] + 50 * (data["time"] >= launch))

        def search():
            return simulate_sample_size(
                ForecastedTreatmentEffects(3),
                data_generator=generator,
                estimator_kwargs=COLUMNS,
                n_range=n_range,
                n_simulations=5,
                seed=1,
                progress=False,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if n_range is not None and enough_from > n_range[1]:
                with pytest.raises(RuntimeError, match="history before the launch is too short"):
                    search()
            else:
                found = search()
                assert (found.required_n, found.power_at_n) == (enough_from, 1.0)
                for step in found.search_path:
                    assert step["power"] == float(step["n_units"] >= enough_from)

    @pytest.mark.parametrize(
        "method, n_range", [("cross_sectional", (1, 1)), ("placebo_dates", (0, 0))]
    )
    def test_sample_size_range_below_the_minimum_is_refused(self, method, n_range):
        with pytest.raises(ValueError, match="n_range upper bound"):
            simulate_sample_size(
                ForecastedTreatmentEffects(3, variance_method=method),
                data_generator=lambda **_: make(),
                estimator_kwargs=COLUMNS,
                n_range=n_range,
                progress=False,
            )

    @pytest.mark.parametrize("method, smallest", [("placebo_dates", 1), ("cross_sectional", 2)])
    @pytest.mark.parametrize("needed", [1, 2, 3])
    def test_sample_size_search_reaches_the_smallest_samples(self, method, smallest, needed):
        """The effect is only large enough to be found from ``needed`` units on."""

        def generator(n_units, seed, **_):
            data = make(units=n_units, launch=60, after=1, seed=seed)
            effect = 50 if n_units >= needed else 0
            return data.assign(y=data["y"] + effect * (data["time"] >= 60))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = simulate_sample_size(
                ForecastedTreatmentEffects(6, variance_method=method),
                data_generator=generator,
                estimator_kwargs=COLUMNS,
                n_range=(1, 3),
                n_simulations=10,
                seed=1,
                progress=False,
            )
        assert found.required_n == max(smallest, needed)
        assert {"n_units": float(found.required_n), "power": 1.0} in found.search_path
