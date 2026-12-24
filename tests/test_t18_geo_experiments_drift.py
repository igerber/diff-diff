"""Drift test for Tutorial 18 (``docs/tutorials/18_geo_experiments.ipynb``).

Re-fits the tutorial's geo panel (``generate_factor_data``, seed 42, true effect
300) and checks the numbers the prose quotes against the committed notebook.

Structure as in the Tutorial 03 test: the point estimate, the weights, the
pre-launch fit diagnostics and the jackknife cross-check do not depend on the
placebo draws, so the unmarked tests read them from a deterministic jackknife
fit. The 499-draw placebo fit must reproduce the notebook's seed and count, and
takes minutes in pure Python, so it is ``@pytest.mark.slow``. Its quoted digits
are checked on the committed notebook in an unmarked test.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
import pytest

from diff_diff import DifferenceInDifferences, SyntheticDiD, generate_factor_data
from tests._tutorial_drift import _read_notebook, assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/18_geo_experiments.ipynb"
TRUE_EFFECT = 300.0
N_PLACEBO = 499
DGP = dict(
    n_units=80,
    n_pre=6,
    n_post=6,
    n_treated=5,
    n_factors=2,
    treatment_effect=TRUE_EFFECT,
    factor_strength=150.0,
    treated_loading_shift=0.5,
    unit_fe_sd=80.0,
    noise_sd=25.0,
    seed=42,
)
FIT = dict(
    outcome="conversions",
    treatment="treated",
    unit="market_id",
    time="week",
    post_periods=[7, 8, 9, 10, 11, 12],
)


@pytest.fixture(scope="module")
def df():
    # Run the notebook's own data cell, so a change to how it builds the panel
    # (not only to the generator arguments) changes what the tests fit.
    nb = _read_notebook(NB)
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    (cell,) = [c for c in cells if "generate_factor_data(" in c]
    ns: dict = {"np": np, "pd": pd, "generate_factor_data": generate_factor_data}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cell, ns)
    return ns["df"]


@pytest.fixture(scope="module")
def jackknife(df):
    # seed 42 as in the notebook's placebo fit: the pre-fit placebo reference draws with it
    return SyntheticDiD(variance_method="jackknife", seed=42).fit(df, **FIT)


@pytest.fixture(scope="module")
def placebo(df):
    return SyntheticDiD(variance_method="placebo", n_bootstrap=N_PLACEBO, seed=42).fit(df, **FIT)


def test_notebook_builds_the_same_panel():
    calls = notebook_calls(NB, "generate_factor_data")
    assert len(calls) == 1
    expected = {**DGP, "treatment_effect": TRUE_EFFECT}
    assert calls[0] == expected
    calls = notebook_calls(NB, "SyntheticDiD")
    assert {"variance_method": "placebo", "n_bootstrap": N_PLACEBO, "seed": 42} in calls
    assert {"variance_method": "jackknife"} in calls


def test_point_estimate_and_jackknife(jackknife):
    assert jackknife.att == pytest.approx(311.854, abs=5e-3)
    assert jackknife.se == pytest.approx(5.006, abs=5e-3)
    low, high = jackknife.conf_int
    assert high < TRUE_EFFECT or low > TRUE_EFFECT  # the jackknife interval misses 300
    assert_quotes_in_rendered(NB, ["Jackknife 311.85 5.01  302.04   321.67"], surface="output")
    assert_quotes_in_rendered(
        NB,
        [
            "5.01 against 7.78",
            "[302.04, 321.67], misses the true 300",
            "The estimate is about 12 above the truth",
            "**about 312 per pilot market** (95% CI: 297 to 327)",
        ],
        surface="markdown",
    )


def test_pre_launch_fit(jackknife):
    # Bounds formerly asserted inside the notebook.
    assert jackknife.pre_treatment_fit < 50
    assert abs(jackknife.pre_treatment_level_gap) < 10
    assert jackknife.pre_treatment_fit == pytest.approx(33.42, abs=5e-3)
    assert jackknife.pre_fit_placebo_pvalue == pytest.approx(8 / 21, abs=1e-9)
    assert_quotes_in_rendered(
        NB,
        [
            "Pre-fit RMSE (shape): 33.42",
            "Pre-fit level gap:    4.41",
            "Placebo fit p-value:  0.381",
        ],
        surface="output",
    )


def test_plot_gap_equals_the_att(df, jackknife):
    """Run the notebook's own plot cell on the refit: its average post-launch gap
    must equal the ATT (the shift uses the estimator's time-weighted baseline)."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cell = next(
        "".join(c["source"])
        for c in _read_notebook(NB)["cells"]
        if c["cell_type"] == "code" and "post_gap" in "".join(c["source"])
    )
    ns = {
        "df": df,
        "results": jackknife,
        "unit_weights": jackknife.get_unit_weights_df(),
        "time_weights": jackknife.get_time_weights_df(),
        "plt": plt,
        "pd": pd,
        "np": np,
    }
    exec(cell, ns)
    plt.close("all")
    assert ns["post_gap"] == pytest.approx(jackknife.att, abs=1e-6)
    assert_quotes_in_rendered(
        NB, ["Average post-launch gap: 311.85  (ATT: 311.85)"], surface="output"
    )


def test_leave_one_out(jackknife):
    loo = jackknife.get_loo_effects_df()
    top = loo.iloc[0]
    assert top["unit"] == "market_004" and top["role"] == "treated"
    assert top["delta_from_full"] == pytest.approx(3.24, abs=5e-3)
    assert_quotes_in_rendered(
        NB,
        ["Largest change from dropping one market: +3.24 (market_004, treated)"],
        surface="output",
    )
    assert_quotes_in_rendered(
        NB, ["at most 3.24 conversions per market per week"], surface="markdown"
    )


def test_basic_did_is_biased(df):
    data = df.assign(post=(df["week"] >= 7).astype(int))
    did = DifferenceInDifferences(cluster="market_id").fit(
        data, outcome="conversions", treatment="treated", post="post"
    )
    assert did.att == pytest.approx(353.6, abs=0.05)
    assert did.conf_int[0] > TRUE_EFFECT
    assert_quotes_in_rendered(
        NB, ["Basic DiD: 353.6, 95% CI [324.1, 383.0] (truth 300)"], surface="output"
    )
    assert_quotes_in_rendered(
        NB,
        ["353.6 with an interval of [324.1, 383.0], which excludes the true 300"],
        surface="markdown",
    )


def test_placebo_quotes_in_the_notebook():
    assert_quotes_in_rendered(
        NB,
        [
            "ATT                 311.8536       7.7778     40.095     0.0020",
            "95% Confidence Interval: [296.6094, 327.0977]",
            "Placebo (default) 311.85 7.78  296.61   327.10",
        ],
        surface="output",
    )
    assert_quotes_in_rendered(
        NB,
        [
            "None of the 499 placebo estimates is as\nlarge in absolute value as the actual one",
            "floor of 1/(499 + 1) = 0.002",
            "The p-value, 0.0020",
        ],
        surface="markdown",
    )


@pytest.mark.slow
def test_placebo_fit(placebo, jackknife):
    np.testing.assert_allclose(placebo.att, jackknife.att, rtol=1e-10)
    draws = np.asarray(placebo.variance_effects)
    assert len(draws) == N_PLACEBO
    assert int(np.sum(np.abs(draws) >= abs(placebo.att))) == 0
    assert placebo.p_value == pytest.approx(1.0 / (N_PLACEBO + 1), rel=1e-9)
    low, high = placebo.conf_int
    assert low <= TRUE_EFFECT <= high
    # placebo draws are backend-specific: loose numeric pin, digits on the surface
    assert placebo.se == pytest.approx(7.78, abs=1.0)
    # the pre-fit diagnostic draws its own reference fits (up to 20), seeded by the same seed
    assert placebo.pre_fit_placebo_pvalue == pytest.approx(0.381, abs=0.05)
