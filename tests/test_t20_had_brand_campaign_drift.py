"""Drift test for Tutorial 20 (``docs/tutorials/20_had_brand_campaign.ipynb``).

Re-fits the tutorial's simulated campaign (210 markets, true slope 100, seed 87) and
checks the numbers the prose and the committed outputs quote.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from diff_diff import HeterogeneousAdoptionDiD, generate_continuous_did_data
from tests._tutorial_drift import _read_notebook, assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/20_had_brand_campaign.ipynb"
TRUE_SLOPE = 100.0
DGP = dict(
    n_units=210,
    n_periods=8,
    cohort_periods=[5],
    never_treated_frac=0.0,
    dose_distribution="uniform",
    dose_params=dict(low=5.0, high=50.0),
    att_function="linear",
    att_intercept=0.0,
    att_slope=TRUE_SLOPE,
    unit_fe_sd=800.0,
    time_trend=25.0,
    noise_sd=200.0,
    seed=87,
)


def _fit(data, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*requires Assumption 6.*", category=UserWarning)
        return HeterogeneousAdoptionDiD().fit(
            data, outcome="visits", dose="spend_k", unit="dma", **kwargs
        )


@pytest.fixture(scope="module")
def panel():
    raw = generate_continuous_did_data(**DGP)
    panel = raw.rename(
        columns={"unit": "dma", "period": "week", "outcome": "visits", "dose": "spend_k"}
    )
    panel["visits"] += 5000.0
    panel.loc[panel["week"] < 5, "spend_k"] = 0.0
    return panel


@pytest.fixture(scope="module")
def overall(panel):
    two_period = (
        panel.assign(period=(panel["week"] >= 5).astype(int))
        .groupby(["dma", "period"], as_index=False)[["visits", "spend_k"]]
        .mean()
    )
    return _fit(two_period, time="period")


@pytest.fixture(scope="module")
def weekly(panel):
    fit = _fit(panel, time="week", first_treat="first_treat")
    return fit.aggregate("event_study").to_dataframe().set_index("event_time")


def test_notebook_builds_the_same_data():
    assert notebook_calls(NB, "generate_continuous_did_data") == [DGP]


def test_overall_estimate_covers_truth(overall):
    assert overall.att == pytest.approx(101.448, abs=5e-3)
    assert overall.se == pytest.approx(2.035, abs=5e-3)
    np.testing.assert_allclose(overall.conf_int, [97.459, 105.437], atol=0.01)
    assert overall.conf_int[0] <= TRUE_SLOPE <= overall.conf_int[1]
    assert_quotes_in_rendered(
        NB,
        [
            "about 101 more weekly\nvisits, with a 95% interval of [97.5, 105.4]",
            "**101 more weekly\n> visits** per market (95% CI: 97.5 to 105.4)",
        ],
        surface="markdown",
    )
    assert_quotes_in_rendered(
        NB, ["101.4478       2.0352", "[97.4589, 105.4367]"], surface="output"
    )


def test_design_is_detected_from_the_dose_floor(overall):
    assert overall.design == "continuous_near_d_lower"
    assert overall.target_parameter == "WAS_d_lower"
    assert overall.d_lower == pytest.approx(5.01, abs=5e-3)
    extra = overall.att * (30 - overall.d_lower)
    assert extra == pytest.approx(2536, abs=1)
    assert_quotes_in_rendered(NB, ["gained about 2,500 visits a week"], surface="markdown")
    assert_quotes_in_rendered(
        NB, ["$30K vs the same market at the lowest spend: 2,536"], surface="output"
    )


def test_weekly_effects(weekly):
    assert list(weekly.index) == [-4, -3, -2, 0, 1, 2, 3]
    post, placebo = weekly.loc[0:], weekly.loc[:-2]
    np.testing.assert_allclose(post["att"].round(1), [96.3, 95.8, 100.1, 106.4], atol=0.051)
    assert (post["conf_int_lower"] <= TRUE_SLOPE).all()
    assert (post["conf_int_upper"] >= TRUE_SLOPE).all()
    # "Their intervals overlap"
    assert post["conf_int_lower"].max() < post["conf_int_upper"].min()
    assert (placebo["conf_int_lower"] <= 0).all() and (placebo["conf_int_upper"] >= 0).all()
    assert_quotes_in_rendered(NB, ["run from 96 to 106"], surface="markdown")

    # The committed table, row by row.
    header = "event_time att se conf_int_lower conf_int_upper".split()
    cells = [c for c in _read_notebook(NB)["cells"] if c["cell_type"] == "code"]
    lines = "\n".join("".join(o.get("text", "")) for c in cells for o in c["outputs"]).splitlines()
    start = [line.split() for line in lines].index(header) + 1
    shown = np.array([line.split() for line in lines[start : start + 7]], dtype=float)
    assert list(shown[:, 0]) == list(weekly.index)
    np.testing.assert_allclose(shown[:, 1:], weekly[header[1:]].to_numpy(), atol=0.051)
