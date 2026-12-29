"""Drift test for Tutorial 17 (``docs/tutorials/17_brand_awareness_survey.ipynb``).

Runs the notebook's own simulator cell (seed 17), re-fits the survey with the
public API, and checks the numbers the prose quotes against the committed
notebook. The truths are checked against their formula, and the simulated
design against its assignment rule (half the sampled markets in every region).
"""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, DifferenceInDifferences, SurveyDesign, compute_honest_did
from tests._tutorial_drift import _read_notebook, assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/17_brand_awareness_survey.ipynb"
FIT = dict(outcome="aware", treatment="campaign", post="post")
DESIGN = SurveyDesign(weights="weight", strata="region", psu="market")
WEIGHTS_ONLY = SurveyDesign(weights="weight")
TOL = 5e-3  # two-decimal pins; Rust and pure-Python agree far closer than this


# The expected messages the notebook explains: weights rescaled to mean 1, and the
# repeated-cross-section assumption of CallawaySantAnna(panel=False).
pytestmark = [
    pytest.mark.filterwarnings("ignore:.*normalized to mean=1.*:UserWarning"),
    pytest.mark.filterwarnings("ignore:.*panel=False uses.*:UserWarning"),
]


@pytest.fixture(scope="module")
def ns():
    """Namespace after running the notebook's simulator cell."""
    cells = [
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in _read_notebook(NB)["cells"]
        if c["cell_type"] == "code"
    ]
    sim_cells = [c for c in cells if "def simulate_survey" in c]
    assert len(sim_cells) == 1, "expected exactly one simulator cell"
    namespace: dict = {"np": np, "pd": pd}
    exec(sim_cells[0], namespace)  # noqa: S102 - trusted repo-committed notebook
    return namespace


@pytest.fixture(scope="module")
def survey(ns):
    return ns["survey"]


@pytest.fixture(scope="module")
def staggered(ns):
    return ns["simulate_survey"](seed=17, launch_waves=(3, 5), growth=0.1)


@pytest.fixture(scope="module")
def cs(staggered):
    return CallawaySantAnna(panel=False, base_period="universal").fit(
        staggered,
        outcome="aware",
        unit="respondent_id",
        time="wave",
        first_treat="launch_wave",
        survey_design=DESIGN,
    )


def test_truths_follow_the_formula(ns):
    adults = np.array([12.0, 9.0, 6.0, 3.0, 2.0])
    lifts = {
        "TRUE_AWARE": [3.0, 4.0, 6.0, 10.0, 14.0],
        "TRUE_CONSIDER": [1.0, 2.0, 3.5, 4.5, 6.0],
        "TRUE_INTENT": [0.8, 0.6, 1.2, 1.5, 2.5],
    }
    for name, lift in lifts.items():
        assert ns[name] == pytest.approx(float((adults * np.array(lift)).sum() / adults.sum()))
    assert ns["TRUE_AWARE"] == pytest.approx(5.1875)
    assert ns["SAMPLE_AVERAGE_AWARE"] == pytest.approx(7.4)
    np.testing.assert_array_equal(ns["REGION_ADULTS_M"], adults)
    assert ns["SAMPLED_MARKETS"] == 8 and ns["CAMPAIGN_MARKETS"] == 4
    assert ns["RESPONDENTS"] == 100 and ns["WAVES"] == 8 and ns["LAUNCH_WAVE"] == 5


def test_design_assigns_half_the_markets_in_every_region(survey, staggered):
    assert len(survey) == 32_000
    assert survey["respondent_id"].is_unique
    treated = survey[survey["campaign"] == 1].groupby("region")["market"].nunique()
    assert treated.tolist() == [4, 4, 4, 4, 4]
    assert survey.groupby("region")["market"].nunique().tolist() == [8] * 5
    cohorts = (
        staggered[staggered["campaign"] == 1]
        .groupby(["region", "launch_wave"])["market"]
        .nunique()
        .unstack()
    )
    assert cohorts[3].tolist() == [2] * 5 and cohorts[5].tolist() == [2] * 5


def _run_notebook_cell(marker: str, ns: dict) -> dict:
    """Execute the notebook's code cell containing ``marker`` in ``ns``."""
    nb = _read_notebook(NB)
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    (cell,) = [c for c in cells if marker in c]
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        exec(cell, ns)
    return ns


def test_notebook_full_fit_uses_the_full_design(survey):
    # Run the notebook's own full-design cell, so a design that stops reaching the
    # fit (say weights only) fails here even while the stored output stays put.
    ns = _run_notebook_cell(
        "full = DifferenceInDifferences().fit(",
        {
            "warnings": warnings,
            "survey": survey,
            "fit_columns": FIT,
            "SurveyDesign": SurveyDesign,
            "DifferenceInDifferences": DifferenceInDifferences,
            "TRUE_AWARE": 5.1875,
        },
    )
    # and the notebook's fit_columns are the test's FIT (resolved statically)
    assert {**FIT, "survey_design": "<design>"} in notebook_calls(NB, "fit")
    design = ns["design"]
    assert (design.weights, design.strata, design.psu) == ("weight", "region", "market")
    assert ns["full"].se == pytest.approx(1.334, abs=TOL)
    assert ns["full"].att == pytest.approx(4.201, abs=TOL)


def test_three_fits(survey):
    designs = notebook_calls(NB, "SurveyDesign")
    assert {"weights": "weight"} in designs
    naive = DifferenceInDifferences().fit(survey, **FIT)
    weights_only = DifferenceInDifferences().fit(survey, **FIT, survey_design=WEIGHTS_ONLY)
    full = DifferenceInDifferences().fit(survey, **FIT, survey_design=DESIGN)
    assert naive.att == pytest.approx(5.312, abs=TOL)
    assert weights_only.att == pytest.approx(full.att, abs=1e-10)
    assert full.att == pytest.approx(4.201, abs=TOL)
    assert weights_only.se == pytest.approx(1.284, abs=TOL)
    assert full.se == pytest.approx(1.334, abs=TOL)
    assert full.conf_int[0] <= 5.1875 <= full.conf_int[1]
    assert naive.conf_int[0] <= 5.1875 <= 7.4 <= naive.conf_int[1]
    assert_quotes_in_rendered(
        NB,
        [
            "Ignoring the design: 5.31, 95% CI [3.13, 7.50]",
            "unweighted target 7.40, population target 5.19",
            "Weights only: 4.20, 95% CI [1.69, 6.72]",
            "Full design: 4.20, 95% CI [1.49, 6.91] (truth 5.19)",
        ],
        surface="output",
    )
    assert_quotes_in_rendered(
        NB,
        [
            "it lands at 5.31, interval [3.13, 7.50]",
            "estimate to 4.20, interval [1.69, 6.72]",
            "from 1.28 to 1.33",
            "widens to [1.49, 6.91]",
        ],
        surface="markdown",
    )


def test_repeated_surveys(ns):
    rows = []
    for seed in range(200):
        draw = ns["simulate_survey"](seed)
        draw["post"] = (draw["wave"] >= 5).astype(int)
        for label, kwargs in [
            ("naive", {}),
            ("weights", dict(survey_design=WEIGHTS_ONLY)),
            ("full", dict(survey_design=DESIGN)),
        ]:
            res = DifferenceInDifferences().fit(draw, **FIT, **kwargs)
            rows.append((label, res.att, res.se, res.conf_int[0] <= 5.1875 <= res.conf_int[1]))
    table = pd.DataFrame(rows, columns=["fit", "att", "se", "covers"]).groupby("fit")
    mean, sd, se, cover = (
        table["att"].mean(),
        table["att"].std(),
        table["se"].mean(),
        table["covers"].mean(),
    )
    assert mean["naive"] == pytest.approx(7.25, abs=TOL)
    assert mean["full"] == pytest.approx(5.10, abs=TOL)
    assert sd["full"] == pytest.approx(1.52, abs=TOL)
    assert se["weights"] == pytest.approx(1.29, abs=TOL)
    assert se["full"] == pytest.approx(1.53, abs=TOL)
    assert cover["naive"] == pytest.approx(0.52, abs=0.0051)
    assert cover["weights"] == pytest.approx(0.90, abs=0.0051)
    assert cover["full"] == pytest.approx(0.94, abs=0.0051)
    assert_quotes_in_rendered(
        NB,
        [
            "the estimate averages 7.25",
            "covers 5.19 in only 52% of",
            "(1.29 on average)",
            "spread of the estimates\n(1.52)",
            "standard error (1.53)",
            "covers the truth in 90% of surveys",
            "covers the truth in 94% of surveys",
        ],
        surface="markdown",
    )


def test_funnel(ns, survey):
    res = {
        y: DifferenceInDifferences().fit(
            survey, outcome=y, treatment="campaign", post="post", survey_design=DESIGN
        )
        for y in ("consider", "intent")
    }
    assert res["consider"].att == pytest.approx(4.105, abs=TOL)
    assert res["consider"].conf_int[0] <= ns["TRUE_CONSIDER"] <= res["consider"].conf_int[1]
    assert res["intent"].conf_int[0] < 0 < res["intent"].conf_int[1]
    assert res["intent"].conf_int[0] <= ns["TRUE_INTENT"] <= res["intent"].conf_int[1]
    assert_quotes_in_rendered(
        NB,
        ["estimated 4.10 points (95%\nCI 2.14 to 6.07)", "the interval, [-0.82, 2.03]"],
        surface="markdown",
    )
    assert_quotes_in_rendered(
        NB,
        ["Consideration rose by about 4 points (95% CI: 2.1 to 6.1)", "runs from -0.8 to 2.0"],
        surface="markdown",
    )


def test_placebo(survey):
    before = survey[survey["wave"] < 5].assign(post=lambda d: (d["wave"] >= 3).astype(int))
    res = DifferenceInDifferences().fit(before, **FIT, survey_design=DESIGN)
    assert res.att == pytest.approx(2.483, abs=TOL)
    assert res.p_value == pytest.approx(0.239, abs=1e-3)
    assert_quotes_in_rendered(
        NB, ["Placebo launch at wave 3: 2.48, 95% CI [-1.72, 6.69], p = 0.239"], surface="output"
    )
    assert_quotes_in_rendered(
        NB, ["2.48 with an interval of [-1.72, 6.69] (p = 0.239"], surface="markdown"
    )


def test_staggered_overall_and_truth(cs, staggered):
    # Independent recomputation of the cohort-mass-weighted truth.
    mass = staggered[staggered["launch_wave"] > 0].groupby("launch_wave")["weight"].sum()
    num = den = 0.0
    equal = []
    for g in (3, 5):
        for t in range(g, 9):
            lift = 5.1875 * (1 + 0.1 * (t - g))
            num, den = num + mass[g] * lift, den + mass[g]
            equal.append(lift)
    truth = num / den
    assert truth == pytest.approx(np.mean(equal), abs=0.1)
    assert truth == pytest.approx(6.277, abs=1e-3)
    assert cs.att == pytest.approx(7.36, abs=TOL)
    assert cs.conf_int[0] <= truth <= cs.conf_int[1]
    assert_quotes_in_rendered(
        NB, ["Overall ATT: 7.36, 95% CI [3.44, 11.28] (truth 6.28)"], surface="output"
    )
    assert_quotes_in_rendered(
        NB, ["7.36 with an interval of [3.44, 11.28], covering the true 6.28"], surface="markdown"
    )


def test_event_study_and_honest_did(cs):
    es = cs.aggregate("event_study")
    frame = es.to_dataframe().set_index("event_time")
    assert frame.loc[-2, "att"] == pytest.approx(3.06, abs=TOL)
    post = frame[frame.index >= 0]
    truth = 5.1875 * (1 + 0.1 * post.index.to_numpy())
    assert ((post["conf_int_lower"] <= truth) & (truth <= post["conf_int_upper"])).all()
    pre = frame[frame.index < -1]
    assert ((pre["conf_int_lower"] < 0) & (0 < pre["conf_int_upper"])).all()
    honest = compute_honest_did(es, method="relative_magnitude", M=1.0)
    event_truth = float(np.mean(truth))
    assert event_truth == pytest.approx(6.484, abs=1e-3)
    assert honest.ci_lb == pytest.approx(-33.44, abs=TOL)
    assert honest.ci_ub == pytest.approx(47.76, abs=TOL)
    assert honest.ci_lb <= event_truth <= honest.ci_ub
    assert_quotes_in_rendered(
        NB,
        ["Sensitivity interval at M = 1 (nominal 95%): [-33.44, 47.76] (truth 6.48)"],
        surface="output",
    )
    assert_quotes_in_rendered(
        NB, ["very wide because the pre-launch coefficients here are noisy"], surface="markdown"
    )
    # the notebook's own sensitivity settings, so a changed M cannot pass on stale output
    assert {"method": "relative_magnitude", "M": 1.0} in notebook_calls(NB, "compute_honest_did")
    assert_quotes_in_rendered(NB, ["interval at M = 1 is [-33.44, 47.76]"], surface="markdown")


def test_headline_quotes():
    assert_quotes_in_rendered(
        NB,
        [
            "about **4 percentage points** (95% CI: 1.5 to 6.9)",
            "overstates the population effect by about 2 points",
        ],
        surface="markdown",
    )
