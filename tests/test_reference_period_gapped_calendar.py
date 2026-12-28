"""The event-study reference is a period that occurs in the data (issue #1217)."""

import numpy as np
import pandas as pd
import pytest

from diff_diff import LWDiD, SpilloverDiD


def _panel(step, n=300):
    # 8 waves; a third each first treated in wave 4, wave 6, never.
    rng = np.random.default_rng(1)
    unit, wave = np.repeat(np.arange(n), 8), np.tile(np.arange(8), n)
    first = np.array([4, 6, 0])[unit % 3]
    on = (first > 0) & (wave >= first)
    y = rng.normal(size=n)[unit] + 0.1 * wave + 0.5 * rng.normal(size=8 * n) + on
    lat = rng.random(n) + np.where(np.arange(n) % 2, 50, 0)
    lat = np.where(first[::8] > 0, lat % 50, lat + np.where(np.arange(n) % 2, 0, 50))
    return pd.DataFrame(
        {
            "unit": unit,
            "year": 2000 + step * wave,
            "y": y,
            "cohort": np.where(first > 0, 2000 + step * first, 0),
            "treated": on.astype(int),
            "lat": lat[unit],
            "lon": rng.random(n)[unit],
        }
    )


@pytest.mark.parametrize("rolling, anchors", [("demean", [-2]), ("detrend", [-4, -2])])
def test_lwdid_staggered_reference_on_two_year_labels(rolling, anchors):
    fit = LWDiD(rolling=rolling).fit(
        _panel(2), "y", "unit", "year", "treated", first_treat="cohort"
    )
    table = fit.aggregate("event_study")
    assert [t for t, ref in zip(table.event_time, table.is_reference) if ref] == anchors


@pytest.mark.parametrize("rolling, anchors", [("demean", [-2]), ("detrend", [-4, -2])])
def test_lwdid_common_timing_reference_on_two_year_labels(rolling, anchors):
    # No first_treat: with it, one cohort would still take the staggered path.
    data = _panel(2)
    data = data[data["cohort"] != 2012].copy()
    fit = LWDiD(rolling=rolling).fit(data, "y", "unit", "year", "treated")
    table = fit.aggregate("event_study")
    assert [t for t, ref in zip(table.event_time, table.is_reference) if ref] == anchors


def _fit_spillover(step, **options):
    model = SpilloverDiD(
        event_study=True,
        rings=[0, 0.5, 2],
        conley_coords=("lat", "lon"),
        conley_metric="euclidean",
        **options,
    )
    return model.fit(_panel(step), outcome="y", unit="unit", time="year", first_treat="cohort")


@pytest.mark.filterwarnings("ignore")
def test_spillover_two_year_labels_match_yearly():
    yearly, biennial = (_fit_spillover(step).event_study_effects for step in (1, 2))
    assert sorted(biennial) == [2 * k if k != -1 else -2 for k in sorted(yearly)]
    assert [k for k, v in biennial.items() if v.get("is_reference")] == [-2]
    for k, v in yearly.items():
        assert biennial[2 * k if k != -1 else -2]["effect"] == pytest.approx(v["effect"])


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("horizon_max, reference_pools", [(2, True), (4, False)])
def test_spillover_summary_names_a_pooled_reference_row(horizon_max, reference_pools):
    fit = _fit_spillover(2, horizon_max=horizon_max)
    assert fit.reference_period == -2
    assert ("the omitted reference row -2 absorbs" in fit.summary()) is reference_pools
