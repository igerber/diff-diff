"""Drift test for Tutorial 10 (``docs/tutorials/10_trop.ipynb``).

Re-fits the tutorial's factor-confounded panel (true effect 2.0, seed 42) and
checks the numbers its prose quotes, and that they appear in the committed
outputs. TROP fits cross-validate and are slow, so those tests are marked
``slow``; the 12-panel comparison is checked against the committed output only.
"""

from __future__ import annotations

import pytest

from diff_diff import TROP, DifferenceInDifferences, SyntheticDiD, generate_factor_data
from tests._tutorial_drift import assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/10_trop.ipynb"
TRUE_ATT = 2.0
N_PRE, N_POST = 6, 3
DESIGN = dict(
    n_units=30,
    n_pre=N_PRE,
    n_post=N_POST,
    n_treated=6,
    n_factors=2,
    treatment_effect=TRUE_ATT,
    factor_strength=1.5,
    treated_loading_shift=0.5,
    unit_fe_sd=1.0,
    noise_sd=0.5,
)
FIT = dict(outcome="outcome", treatment="treated", unit="unit", time="period")
GRIDS = dict(
    lambda_time_grid=[0.0, 0.3, 1.0], lambda_unit_grid=[0.0, 0.3, 1.0], lambda_nn_grid=[0.1, 1.0]
)
SOLVER = dict(max_iter=500, tol=1e-4)


@pytest.fixture(scope="module")
def data():
    frame = generate_factor_data(seed=42, **DESIGN)
    frame["post"] = (frame["period"] >= N_PRE).astype(int)
    return frame


@pytest.fixture(scope="module")
def results(data):
    return TROP(n_bootstrap=200, seed=42, **GRIDS, **SOLVER).fit(data, **FIT)


@pytest.mark.slow
def test_trop_estimate_and_tuning(results):
    assert results.att == pytest.approx(2.072, abs=5e-4)
    assert results.conf_int[0] <= TRUE_ATT <= results.conf_int[1]
    assert (results.lambda_time, results.lambda_unit, results.lambda_nn) == (0.3, 1.0, 1.0)
    assert results.effective_rank == pytest.approx(1.18, abs=5e-3)


@pytest.mark.slow
def test_factor_penalty(results, data):
    atts, ranks = [], []
    for lambda_nn in (0.1, 1.0, 10.0):
        fit = TROP(
            lambda_time_grid=[results.lambda_time],
            lambda_unit_grid=[results.lambda_unit],
            lambda_nn_grid=[lambda_nn],
            n_bootstrap=2,
            seed=42,
            **SOLVER,
        ).fit(data, **FIT)
        atts.append(fit.att)
        ranks.append(fit.effective_rank)
    assert min(atts) == pytest.approx(2.040, abs=5e-4)
    assert max(atts) == pytest.approx(2.072, abs=5e-4)
    assert ranks[0] == pytest.approx(2.13, abs=5e-3)
    assert ranks[2] == 0.0


def test_did_and_synthetic_did_on_this_panel(data):
    did = DifferenceInDifferences(cluster="unit").fit(
        data, outcome="outcome", treatment="treat", post="post"
    )
    sdid = SyntheticDiD(variance_method="jackknife", seed=42).fit(
        data,
        outcome="outcome",
        treatment="treat",
        unit="unit",
        time="period",
        post_periods=list(range(N_PRE, N_PRE + N_POST)),
    )
    assert did.att == pytest.approx(2.191, abs=5e-4)
    assert sdid.att == pytest.approx(2.034, abs=5e-4)
    for fit in (did, sdid):
        assert fit.conf_int[0] <= TRUE_ATT <= fit.conf_int[1]


def test_rendered_numbers():
    assert_quotes_in_rendered(
        NB,
        [
            "Estimate: 2.072  (SE 0.259)",
            "The estimate is 2.07 with a 95% interval of [1.52, 2.62]",
            "`effective_rank` is 1.18",
            "DiD                1.623   0.843   0.891",
            "Synthetic DiD      1.948   0.335   0.325",
            "TROP               1.946   0.343   0.332",
            "error of 0.332 and 0.325",
            "local      2.072",
            "global     2.036",
        ],
    )


def test_notebook_builds_the_same_data():
    # The numbers above are re-derived from the test's own panel; this keeps the
    # notebook's generator call in step with it.
    assert notebook_calls(NB, "generate_factor_data") == [
        dict(seed=42, **DESIGN),
        dict(seed="<range(12)>", **DESIGN),
    ]
