"""Drift test for Tutorial 11 (``docs/tutorials/11_imputation_did.ipynb``).

Re-fits the tutorial's panel (constant true effect 2.0, seed 42) and checks the
numbers its prose quotes, and that they appear in the committed outputs.
"""

from __future__ import annotations

import numpy as np
import pytest

from diff_diff import CallawaySantAnna, ImputationDiD, SunAbraham, generate_staggered_data
from tests._tutorial_drift import assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/11_imputation_did.ipynb"
TRUE_ATT = 2.0
DGP = dict(n_units=300, n_periods=10, treatment_effect=TRUE_ATT, dynamic_effects=False, seed=42)
FIT = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")


@pytest.fixture(scope="module")
def data():
    return generate_staggered_data(**DGP)


@pytest.fixture(scope="module")
def results(data):
    return ImputationDiD(pretrends=True).fit(data, **FIT)


def test_data_matches_the_stated_truth(data):
    treated = data[data["treated"] == 1]
    assert len(treated) == 1020
    np.testing.assert_allclose(treated["true_effect"].to_numpy(), TRUE_ATT)
    sizes = data.groupby("unit")["first_treat"].first().value_counts().to_dict()
    assert sizes == {0: 90, 3: 60, 5: 75, 7: 75}


def test_overall_estimate_covers_truth(results):
    assert results.att == pytest.approx(1.982, abs=5e-4)
    assert results.se == pytest.approx(0.0369, abs=2e-4)
    assert results.conf_int[0] <= TRUE_ATT <= results.conf_int[1]
    assert_quotes_in_rendered(
        NB,
        [
            "Estimate: 1.982  (SE 0.037)",
            "95% CI:   [1.909, 2.054]",
            "The estimate is 1.98 with a 95% interval of [1.91, 2.05]",
        ],
    )


def test_event_study(results):
    es = results.aggregate("event_study").to_dataframe().set_index("event_time")
    post = es.loc[0:6]
    assert (post["att"] - TRUE_ATT).abs().max() < 0.07
    pre = es.loc[-7:-2]
    t_stats = (pre["att"] / pre["se"]).abs()
    assert t_stats.idxmax() == -5
    assert t_stats.max() == pytest.approx(1.4, abs=0.05)


def test_joint_pretrend_test(results):
    test = results.pretrend_test(n_leads=3)
    assert test["p_value"] == pytest.approx(0.285, abs=2e-3)
    assert_quotes_in_rendered(NB, ["p-value:     0.285", "(p = 0.285)"])


def test_cohort_effects_cover_truth(results):
    groups = results.aggregate("group").to_dataframe()
    assert ((groups["conf_int_lower"] <= TRUE_ATT) & (TRUE_ATT <= groups["conf_int_upper"])).all()


def test_precision_against_callaway_santanna(results, data):
    cs = CallawaySantAnna().fit(data, **FIT)
    sa = SunAbraham().fit(data, **FIT)
    assert sa.att == pytest.approx(cs.att, abs=1e-3)
    for fit in (cs, sa):
        assert fit.conf_int[0] <= TRUE_ATT <= fit.conf_int[1]
    assert results.se / cs.se == pytest.approx(0.70, abs=0.005)
    assert_quotes_in_rendered(
        NB,
        [
            "Imputation SE as a share of the Callaway-Sant'Anna SE: 70%",
            "The imputation standard error is 70% of the Callaway-Sant'Anna one",
        ],
    )


def test_anticipation(data):
    fit = ImputationDiD(anticipation=1).fit(data, **FIT)
    assert fit.att == pytest.approx(1.674, abs=1e-3)
    assert_quotes_in_rendered(
        NB, ["ATT, one period anticipated: 1.674", "The estimate falls from 1.98 to 1.67"]
    )


def test_aux_partition_moves_only_the_se(data):
    fits = {
        p: ImputationDiD(aux_partition=p).fit(data, **FIT)
        for p in ("cohort_horizon", "cohort", "horizon")
    }
    atts = [f.att for f in fits.values()]
    assert max(atts) - min(atts) < 1e-12
    assert abs(fits["horizon"].se - fits["cohort_horizon"].se) < 5e-4


def test_notebook_builds_the_same_data():
    # The numbers above are re-derived from the test's own panel; this keeps the
    # notebook's generator call in step with it.
    assert notebook_calls(NB, "generate_staggered_data") == [DGP]
