"""Drift test for Tutorial 15 (``docs/tutorials/15_efficient_did.ipynb``).

Re-fits the tutorial's panel (constant true effect 2.0, seed 42) and checks the
numbers its prose quotes, and that they appear in the committed outputs.
"""

from __future__ import annotations

import numpy as np
import pytest

from diff_diff import CallawaySantAnna, EfficientDiD, ImputationDiD, generate_staggered_data
from tests._tutorial_drift import assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/15_efficient_did.ipynb"
TRUE_ATT = 2.0
DGP = dict(n_units=300, n_periods=10, treatment_effect=TRUE_ATT, dynamic_effects=False, seed=42)
FIT = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")


@pytest.fixture(scope="module")
def data():
    return generate_staggered_data(**DGP)


@pytest.fixture(scope="module")
def results(data):
    return EfficientDiD(pt_assumption="all").fit(data, **FIT)


@pytest.fixture(scope="module")
def callaway(data):
    return CallawaySantAnna().fit(data, **FIT)


def test_overall_estimate_covers_truth(results):
    assert results.att == pytest.approx(1.9797, abs=5e-4)
    assert results.se == pytest.approx(0.0362, abs=2e-4)
    assert results.conf_int[0] <= TRUE_ATT <= results.conf_int[1]
    assert_quotes_in_rendered(
        NB,
        [
            "Estimate: 1.980  (SE 0.0362)",
            "The estimate is 1.98 with a 95% interval of [1.91, 2.05]",
        ],
    )


def test_pt_post_reproduces_callaway_santanna(results, callaway, data):
    post = EfficientDiD(pt_assumption="post").fit(data, **FIT)
    assert post.att == pytest.approx(callaway.att, abs=1e-10)
    assert post.se == pytest.approx(callaway.se, rel=1e-6)
    assert results.se / post.se == pytest.approx(0.69, abs=0.005)
    assert_quotes_in_rendered(NB, ["PT-All SE as a share of the PT-Post SE: 69%"])


def test_gain_across_panels():
    ratios = []
    for seed in range(10):
        panel = generate_staggered_data(
            n_units=200, n_periods=8, treatment_effect=TRUE_ATT, dynamic_effects=False, seed=seed
        )
        ratios.append(
            EfficientDiD(pt_assumption="all").fit(panel, **FIT).se
            / CallawaySantAnna().fit(panel, **FIT).se
        )
    assert np.mean(ratios) == pytest.approx(0.683, abs=1e-3)
    assert min(ratios) == pytest.approx(0.631, abs=1e-3)
    assert max(ratios) == pytest.approx(0.744, abs=1e-3)
    assert_quotes_in_rendered(NB, ["between 0.63 and 0.74 in every panel and 0.68 on average"])


def test_hausman_pretest(data):
    hausman = EfficientDiD.hausman_pretest(data, **FIT)
    assert hausman.p_value == pytest.approx(0.388, abs=1e-3)
    assert hausman.df == 7
    assert_quotes_in_rendered(NB, ["p-value:   0.388", "(p = 0.388)"])


def test_event_study(results):
    es = results.aggregate("event_study").to_dataframe().set_index("event_time")
    assert (es.loc[0:6, "att"] - TRUE_ATT).abs().max() < 0.07
    assert es.loc[-5, "conf_int_upper"] < 0  # the one pre-period interval that excludes zero
    others = es.loc[[-6, -4, -3, -2, -1]]
    assert ((others["conf_int_lower"] <= 0) & (0 <= others["conf_int_upper"])).all()


def test_bootstrap_agrees_with_analytical(data):
    ses = [
        EfficientDiD(pt_assumption="all", n_bootstrap=999, bootstrap_weights=w, seed=42)
        .fit(data, **FIT)
        .se
        for w in ("rademacher", "mammen", "webb")
    ]
    # The two backends draw different multiplier weights: compare with the analytical
    # standard error rather than pinning the draws.
    for se in ses:
        assert se == pytest.approx(0.0362, rel=0.03)
    assert_quotes_in_rendered(NB, ["0.0362 to 0.0369"], surface="markdown")
    assert_quotes_in_rendered(
        NB,
        [
            "Bootstrap, rademacher    1.980   0.0363",
            "Bootstrap, mammen        1.980   0.0369",
            "Bootstrap, webb          1.980   0.0362",
        ],
        surface="output",
    )


def test_weights_and_conditioning(results):
    weights = results.efficient_weights[(5, 6)]
    assert len(weights) == 13
    assert weights.sum() == pytest.approx(1.0, abs=1e-10)
    assert weights.min() < 0
    sizes = [len(w) for w in results.efficient_weights.values()]
    assert (min(sizes), max(sizes)) == (12, 13)
    conditioning = np.array(list(results.omega_condition_numbers.values()))
    assert 25 < conditioning.min() and conditioning.max() < 75
    assert_quotes_in_rendered(NB, ["ATT(5, 6) combines 13 comparisons", "combines 13\ncomparisons"])


def test_anticipation(data):
    fit = EfficientDiD(pt_assumption="all", anticipation=1).fit(data, **FIT)
    assert fit.att == pytest.approx(1.674, abs=1e-3)


def test_comparison_with_imputation(results, callaway, data):
    imputation = ImputationDiD().fit(data, **FIT)
    assert abs(results.se / imputation.se - 1) < 0.02
    assert results.se / callaway.se == pytest.approx(0.69, abs=0.01)


def test_notebook_builds_the_same_data():
    # The numbers above are re-derived from the test's own panel; this keeps the
    # notebook's generator call in step with it.
    assert notebook_calls(NB, "generate_staggered_data") == [
        DGP,
        dict(DGP, n_units=200, n_periods=8, seed="<range(10)>"),
    ]
