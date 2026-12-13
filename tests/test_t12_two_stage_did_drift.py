"""Drift test for Tutorial 12 (``docs/tutorials/12_two_stage_did.ipynb``).

Re-fits the tutorial's panel (constant true effect 2.0, seed 42) and checks the
numbers its prose quotes, and that they appear in the committed outputs.
"""

from __future__ import annotations

import pytest

from diff_diff import CallawaySantAnna, ImputationDiD, TwoStageDiD, generate_staggered_data
from tests._tutorial_drift import assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/12_two_stage_did.ipynb"
TRUE_ATT = 2.0
DGP = dict(n_units=300, n_periods=10, treatment_effect=TRUE_ATT, dynamic_effects=False, seed=42)
FIT = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")


@pytest.fixture(scope="module")
def data():
    return generate_staggered_data(**DGP)


@pytest.fixture(scope="module")
def results(data):
    return TwoStageDiD(pretrends=True).fit(data, **FIT)


@pytest.fixture(scope="module")
def imputation(data):
    return ImputationDiD(pretrends=True).fit(data, **FIT)


def test_overall_estimate_covers_truth(results):
    assert results.att == pytest.approx(1.982, abs=5e-4)
    assert results.conf_int[0] <= TRUE_ATT <= results.conf_int[1]
    assert_quotes_in_rendered(
        NB,
        [
            "Estimate: 1.982  (SE 0.037)",
            "The estimate is 1.98 with a 95% interval of [1.91, 2.05]",
        ],
    )


def test_pre_treatment_coefficients(results):
    es = results.aggregate("event_study").to_dataframe().set_index("event_time")
    pre = es.loc[-7:-2]
    assert pre["att"].abs().max() < 0.05
    t_stats = (pre["att"] / pre["se"]).abs()
    assert t_stats.max() < 2.0
    assert (t_stats > 1.0).sum() >= 2


def test_observation_level_effects(results):
    effects = results.treatment_effects
    assert len(effects) == 1020
    assert (effects["tau_hat"] * effects["weight"]).sum() == pytest.approx(results.att, rel=1e-10)
    assert effects["tau_hat"].std() == pytest.approx(0.563, abs=1e-3)
    assert_quotes_in_rendered(NB, ["SD of tau_hat across observations: 0.563", "0.56"])


def test_identical_to_imputation_after_treatment(results, imputation):
    assert results.att == pytest.approx(imputation.att, abs=1e-12)
    two = results.aggregate("event_study").to_dataframe().set_index("event_time")
    imp = imputation.aggregate("event_study").to_dataframe().set_index("event_time")
    post = range(0, 7)
    assert (two.loc[post, "att"] - imp.loc[post, "att"]).abs().max() < 1e-10
    ratio = two.loc[post, "se"] / imp.loc[post, "se"]
    assert ((ratio - 1).abs() < 0.02).all()
    pre_ratio = two.loc[-7:-2, "se"] / imp.loc[-7:-2, "se"]
    assert (pre_ratio < 0.55).all()


def test_callaway_santanna_comparison(results, data):
    cs = CallawaySantAnna().fit(data, **FIT)
    assert cs.conf_int[0] <= TRUE_ATT <= cs.conf_int[1]
    assert cs.se / results.se == pytest.approx(1.4, abs=0.05)


def test_anticipation(data):
    fit = TwoStageDiD(anticipation=1).fit(data, **FIT)
    assert fit.att == pytest.approx(1.674, abs=1e-3)
    assert_quotes_in_rendered(NB, ["ATT, one period anticipated: 1.674"])


def test_notebook_builds_the_same_data():
    # The numbers above are re-derived from the test's own panel; this keeps the
    # notebook's generator call in step with it.
    assert notebook_calls(NB, "generate_staggered_data") == [DGP]
