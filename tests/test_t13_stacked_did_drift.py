"""Drift test for Tutorial 13 (``docs/tutorials/13_stacked_did.ipynb``).

Re-fits the tutorial's panel (constant true effect 2.0, seed 42) and checks the
numbers its prose quotes, and that they appear in the committed outputs.
"""

from __future__ import annotations

import warnings

import pytest

from diff_diff import StackedDiD, generate_staggered_data
from tests._tutorial_drift import assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/13_stacked_did.ipynb"
TRUE_ATT = 2.0
DGP = dict(n_units=300, n_periods=10, treatment_effect=TRUE_ATT, dynamic_effects=False, seed=42)
FIT = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")


@pytest.fixture(scope="module")
def data():
    return generate_staggered_data(**DGP)


def stacked(data, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # trimming warnings, shown in the notebook
        return StackedDiD(**{"kappa_pre": 2, "kappa_post": 2, **kwargs}).fit(data, **FIT)


@pytest.fixture(scope="module")
def results(data):
    return stacked(data)


def test_overall_estimate_covers_truth(results):
    assert results.att == pytest.approx(1.922, abs=5e-4)
    assert results.conf_int[0] <= TRUE_ATT <= results.conf_int[1]
    assert results.n_control_units == 165
    assert_quotes_in_rendered(
        NB,
        ["Estimate: 1.922  (SE 0.051)", "The estimate is 1.92 with a 95% interval of [1.82, 2.02]"],
    )


def test_event_study(results):
    es = results.aggregate("event_study").to_dataframe().set_index("event_time")
    post = es.loc[0:2, "att"]
    assert post.min() == pytest.approx(1.885, abs=5e-4)
    assert post.max() == pytest.approx(1.945, abs=5e-4)
    assert es.loc[-2, "att"] == pytest.approx(-0.103, abs=5e-4)


def test_q_weights(results):
    stack = results.stacked_data
    assert len(stack) == 2775
    q = stack[stack["_D_sa"] == 0].groupby("_sub_exp")["_Q_weight"].mean()
    assert q[3] == pytest.approx(0.597, abs=1e-3)
    assert q[5] == pytest.approx(1.369, abs=1e-3)
    assert set(stack.loc[stack["_D_sa"] == 1, "_Q_weight"].unique()) == {1.0}


def test_window_trims_cohorts(data):
    fits = {k: stacked(data, kappa_pre=k, kappa_post=k) for k in (1, 2, 3, 4)}
    assert [int(g) for g in fits[3].trimmed_groups] == [7]
    assert [int(g) for g in fits[4].trimmed_groups] == [3, 7]
    atts = [f.att for f in fits.values()]
    assert min(atts) == pytest.approx(1.922, abs=5e-4)
    assert max(atts) == pytest.approx(2.005, abs=5e-4)
    assert fits[1].se == pytest.approx(0.054, abs=1e-3)
    assert fits[4].se == pytest.approx(0.087, abs=1e-3)
    for f in fits.values():
        assert f.conf_int[0] <= TRUE_ATT <= f.conf_int[1]


def test_asymmetric_window_keeps_every_cohort(results, data):
    fit = stacked(data, kappa_pre=3, kappa_post=2)
    assert len(fit.trimmed_groups) == 0
    assert fit.att == pytest.approx(results.att, abs=1e-10)


def test_weighting_and_control_definitions(data):
    population = data["first_treat"].map({3: 1000, 5: 2000, 7: 500}).fillna(0).astype(int)
    with_population = data.assign(population=population)
    pop = StackedDiD(kappa_pre=2, kappa_post=2, weighting="population").fit(
        with_population, population="population", **FIT
    )
    assert pop.att == pytest.approx(1.960, abs=5e-4)
    strict = stacked(data, control_group="strict")
    never = stacked(data, control_group="never_treated")
    assert strict.att == pytest.approx(never.att, abs=1e-10)
    assert strict.n_control_units == 90


def test_anticipation(data):
    fit = stacked(data, anticipation=1)
    assert fit.att == pytest.approx(1.544, abs=5e-4)
    assert_quotes_in_rendered(
        NB, ["ATT, one period anticipated: 1.544", "The estimate falls from 1.92 to 1.54"]
    )


def test_clustering(data):
    unit = stacked(data, cluster="unit")
    sub = stacked(data, cluster="unit_subexp")
    assert unit.att == pytest.approx(sub.att, abs=1e-12)
    assert unit.se < sub.se


def test_notebook_builds_the_same_data():
    # The numbers above are re-derived from the test's own panel; this keeps the
    # notebook's generator call in step with it.
    assert notebook_calls(NB, "generate_staggered_data") == [DGP]
