"""Drift test for Tutorial 21 (``docs/tutorials/21_had_pretest_workflow.ipynb``).

Re-runs the tutorial's pre-test workflow (210 markets, doses from $10, seed 87,
bootstrap seed 21) and checks the numbers the prose and the committed outputs quote.
Bootstrap p-values differ between the Rust and pure-Python backends, so they are
checked within +/-0.15 here; the committed outputs come from the Rust backend.
"""

from __future__ import annotations

import numpy as np
import pytest

from diff_diff import (
    HeterogeneousAdoptionDiD,
    did_had_pretest_workflow,
    generate_continuous_did_data,
    yatchew_hr_test,
)
from tests._tutorial_drift import _read_notebook, assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/21_had_pretest_workflow.ipynb"
TRUE_SLOPE = 100.0
DGP = dict(
    n_units=210,
    n_periods=8,
    cohort_periods=[5],
    never_treated_frac=0.0,
    dose_distribution="uniform",
    dose_params=dict(low=0.01, high=50.0),
    att_function="linear",
    att_intercept=0.0,
    att_slope=TRUE_SLOPE,
    unit_fe_sd=800.0,
    time_trend=25.0,
    noise_sd=200.0,
    seed=87,
)
COLUMNS = dict(outcome="visits", dose="spend_k", unit="dma")
BOOTSTRAP = dict(n_bootstrap=999, seed=21)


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
def two_period(panel):
    return (
        panel.assign(period=(panel["week"] >= 5).astype(int))
        .groupby(["dma", "period"], as_index=False)[["visits", "spend_k"]]
        .mean()
    )


@pytest.fixture(scope="module")
def overall(two_period):
    return did_had_pretest_workflow(two_period, time="period", **COLUMNS, **BOOTSTRAP)


@pytest.fixture(scope="module")
def full(panel):
    return did_had_pretest_workflow(
        panel, time="week", first_treat="first_treat", **COLUMNS, **BOOTSTRAP
    )


def test_notebook_builds_the_same_data():
    assert notebook_calls(NB, "generate_continuous_did_data") == [DGP]
    for call in notebook_calls(NB, "did_had_pretest_workflow"):
        assert {k: call[k] for k in BOOTSTRAP} == BOOTSTRAP


def test_estimate_and_design(two_period):
    fit = HeterogeneousAdoptionDiD().fit(two_period, time="period", **COLUMNS)
    assert fit.design == "continuous_at_zero"
    assert fit.target_parameter == "WAS"
    assert fit.att == pytest.approx(101.31, abs=0.01)
    np.testing.assert_allclose(fit.conf_int, [97.7, 104.9], atol=0.051)
    assert fit.conf_int[0] <= TRUE_SLOPE <= fit.conf_int[1]
    assert_quotes_in_rendered(
        NB,
        ["Estimate:  101.3 visits per $1K, 95% CI [97.7, 104.9]", "continuous_at_zero"],
        surface="output",
    )


def test_two_period_workflow_skips_pretrends(overall):
    assert overall.all_pass
    assert "pre-trends test NOT run" in overall.verdict
    assert overall.pretrends_joint is None and overall.homogeneity_joint is None
    assert_quotes_in_rendered(NB, [overall.verdict], surface="output")


def test_lowest_dose_test_misses_the_false_null(overall, full):
    # The true lowest dose is $0.01K, so "does not reject" is a miss, as the prose says.
    qug = overall.qug
    assert not qug.reject
    assert qug.t_stat == pytest.approx(0.098, abs=5e-4)
    assert qug.p_value == pytest.approx(0.911, abs=5e-4)
    assert qug.critical_value == pytest.approx(19.0)
    assert full.qug.t_stat == qug.t_stat
    assert_quotes_in_rendered(
        NB,
        ["statistic is\n0.10, far below the critical value of 19", "the first test missed it"],
        surface="markdown",
    )
    assert_quotes_in_rendered(
        NB, ["Lowest spends: $16, $181, $199", "0.0981", "0.9106"], surface="output"
    )


def test_two_period_linearity(overall):
    assert not overall.stute.reject and not overall.yatchew.reject
    assert overall.stute.p_value == pytest.approx(0.935, abs=0.15)
    assert overall.yatchew.t_stat_hr == pytest.approx(-1.03, abs=5e-3)
    assert overall.yatchew.p_value == pytest.approx(0.849, abs=1e-3)
    assert_quotes_in_rendered(NB, ["0.9350", "-1.0305", "0.8486"], surface="output")


def test_full_workflow(full):
    assert full.all_pass
    assert "TWFE admissible" in full.verdict
    assert full.pretrends_joint.horizon_labels == ["1", "2", "3"]
    assert full.homogeneity_joint.horizon_labels == ["5", "6", "7", "8"]
    assert not full.pretrends_joint.reject and not full.homogeneity_joint.reject
    assert full.pretrends_joint.p_value == pytest.approx(0.613, abs=0.15)
    assert full.homogeneity_joint.p_value == pytest.approx(0.484, abs=0.15)
    assert_quotes_in_rendered(
        NB, ["about 0.61 for\npre-trends and 0.48 for linearity"], surface="markdown"
    )
    assert_quotes_in_rendered(NB, [full.verdict, "0.6130", "0.4840"], surface="output")


def _shown_row(label):
    """Numbers on the committed output line that starts with ``label``."""
    cells = [c for c in _read_notebook(NB)["cells"] if c["cell_type"] == "code"]
    text = "\n".join("".join(o.get("text", "")) for c in cells for o in c["outputs"])
    (row,) = [x.split()[1:] for x in text.splitlines() if x.split()[:1] == [label]]
    return [float(x) for x in row]


def test_yatchew_under_both_nulls(panel):
    visits = panel.pivot(index="dma", columns="week", values="visits")
    dose = panel[panel["week"] == 5].set_index("dma")["spend_k"].loc[visits.index]
    change = (visits[4] - visits[3]).to_numpy()
    expected = {"linearity": (0.19, 0.42), "mean_independence": (0.29, 0.385)}
    for null, (statistic, p_value) in expected.items():
        test = yatchew_hr_test(d=dose.to_numpy(), dy=change, null=null)
        assert test.t_stat_hr == pytest.approx(statistic, abs=5e-3)
        assert test.p_value == pytest.approx(p_value, abs=5e-3)
        assert not test.reject
        shown = _shown_row(null)
        assert shown == pytest.approx([test.t_stat_hr, test.p_value], abs=0.0051)
