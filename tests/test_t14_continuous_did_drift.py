"""Drift test for Tutorial 14 (``docs/tutorials/14_continuous_did.ipynb``).

Re-fits the tutorial's panels (true ATT(d) = 1 + 2d, seed 42) and checks the
numbers its prose quotes, and that they appear in the committed outputs.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pytest

from diff_diff import CallawaySantAnna, ContinuousDiD, generate_continuous_did_data
from tests._tutorial_drift import assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/14_continuous_did.ipynb"
FIT = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat", dose="dose")
BINARY = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")


SETTINGS: Dict[str, Any] = dict(
    n_units=500,
    n_periods=4,
    cohort_periods=[2],
    never_treated_frac=0.3,
    att_function="linear",
    att_intercept=1.0,
    att_slope=2.0,
    seed=42,
)


def panel(**kwargs):
    return generate_continuous_did_data(**dict(SETTINGS, **kwargs))


@pytest.fixture(scope="module")
def data():
    return panel()


@pytest.fixture(scope="module")
def two_cohorts():
    return panel(n_periods=6, cohort_periods=[3, 5])


@pytest.fixture(scope="module")
def results(data):
    return ContinuousDiD(seed=42).fit(data, **FIT)


def test_overall_parameters_cover_truth(data, results):
    doses = data.loc[data["first_treat"] > 0].groupby("unit")["dose"].first()
    true_att = 1.0 + 2.0 * doses.mean()
    assert true_att == pytest.approx(4.675, abs=5e-4)
    assert results.att == pytest.approx(4.547, abs=5e-4)
    assert results.conf_int[0] <= true_att <= results.conf_int[1]
    assert results.overall_acrt == pytest.approx(2.149, abs=5e-4)
    lower, upper = results.overall_acrt_conf_int
    assert lower <= 2.0 <= upper
    assert_quotes_in_rendered(
        NB,
        [
            "Overall ATT        4.547       [4.238, 4.855]    4.675",
            "4.55 [4.24, 4.86] against a true overall ATT of 4.68",
            "2.15 [1.95, 2.35]",
        ],
    )


def test_dose_response_curve(data, results):
    curve = results.dose_response_att.to_dataframe()
    assert curve["dose"].min() == pytest.approx(0.897, abs=1e-3)
    assert curve["dose"].max() == pytest.approx(4.80, abs=5e-3)
    near_three = curve.iloc[(curve["dose"] - 3.05).abs().argmin()]
    assert near_three["effect"] == pytest.approx(6.962, abs=1e-3)
    doses = data.loc[data["first_treat"] > 0].groupby("unit")["dose"].first()
    assert doses.max() == pytest.approx(7.08, abs=5e-3)
    assert_quotes_in_rendered(NB, ["6.96 against a true 7.10", "from 0.90 to 4.80 hours"])


def test_event_study(two_cohorts):
    es = ContinuousDiD(seed=42).fit(two_cohorts, **FIT).aggregate("event_study")
    df = es.to_dataframe().set_index("event_time")
    pre = df.loc[-3:-1]
    assert ((pre["att"] / pre["se"]).abs() < 1.1).all()
    post = df.loc[0:3, "att"]
    assert post.between(4.55, 4.75).all()


def test_spline_settings():
    log_data = panel(att_function="log")
    fits = [
        ContinuousDiD(seed=42, degree=d, num_knots=k).fit(log_data, **FIT)
        for d, k in [(1, 0), (3, 0), (3, 2)]
    ]
    for fit in fits:
        assert fit.att == pytest.approx(2.862, abs=5e-4)
    acrt = [fit.overall_acrt for fit in fits]
    np.testing.assert_allclose(acrt, [0.672, 0.910, 0.965], atol=1e-3)
    assert_quotes_in_rendered(NB, ["0.67 against a true 0.77", "(0.91 and 0.97)"])


def test_control_groups_agree(two_cohorts):
    never = ContinuousDiD(control_group="never_treated", seed=42).fit(two_cohorts, **FIT)
    later = ContinuousDiD(control_group="not_yet_treated", seed=42).fit(two_cohorts, **FIT)
    assert round(never.att, 2) == round(later.att, 2)


def test_bootstrap_agrees_with_analytical(results, data):
    # The two backends draw different multiplier weights: compare with the analytical
    # standard errors, and pin the exact values only in the committed output.
    boot = ContinuousDiD(n_bootstrap=999, seed=42).fit(data, **FIT)
    assert boot.se == pytest.approx(results.se, rel=0.06)
    assert boot.overall_acrt_se == pytest.approx(results.overall_acrt_se, rel=0.06)
    assert_quotes_in_rendered(NB, ["0.157 and 0.164", "0.100\non both routes"], surface="markdown")
    assert_quotes_in_rendered(
        NB,
        ["Bootstrap           4.547   0.164", "Bootstrap           2.149   0.100"],
        surface="output",
    )


def test_binary_comparison(results, data, two_cohorts):
    binary = CallawaySantAnna(control_group="never_treated").fit(data, **BINARY)
    assert binary.att == pytest.approx(results.att, abs=1e-10)
    assert binary.se == pytest.approx(results.se, abs=1e-8)
    continuous_two = ContinuousDiD(seed=42).fit(two_cohorts, **FIT)
    binary_two = CallawaySantAnna(control_group="never_treated").fit(two_cohorts, **BINARY)
    assert continuous_two.att == pytest.approx(4.707, abs=5e-4)
    assert binary_two.att == pytest.approx(4.674, abs=5e-4)
    assert_quotes_in_rendered(NB, ["4.71 against 4.67"])


def test_notebook_builds_the_same_data():
    # The numbers above are re-derived from the test's own panel; this keeps the
    # notebook's generator call in step with it.
    assert notebook_calls(NB, "generate_continuous_did_data") == [
        SETTINGS,
        dict(SETTINGS, n_periods=6, cohort_periods=[3, 5]),
        dict(SETTINGS, att_function="log"),
    ]
