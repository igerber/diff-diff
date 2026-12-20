"""Drift test for Tutorial 22 (``docs/tutorials/22_had_survey_design.ipynb``).

Runs the notebook's own data cell, checks the panel against the one built here, and
re-derives the numbers the prose and the committed outputs quote. Bootstrap p-values
differ between the Rust and pure-Python backends, so they are checked within +/-0.15
here; the committed outputs come from the Rust backend.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    HeterogeneousAdoptionDiD,
    SurveyDesign,
    did_had_pretest_workflow,
    generate_continuous_did_data,
)
from diff_diff.had_pretests import _QUG_DEFERRED_SUFFIX
from diff_diff.local_linear import bias_corrected_local_linear
from tests._tutorial_drift import _read_notebook, assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/22_had_survey_design.ipynb"
DISTRICTS = np.array([200, 150, 100, 70, 50])
SLOPES = np.array([0.4, 0.7, 1.0, 1.3, 1.6])
TRUTH = 0.80
DESIGN = dict(weights="weight", strata="stratum", psu="district", fpc="districts_in_stratum")
OVERALL = dict(outcome="screenings", dose="spend_k", time="period", unit="county")
WEEKLY = dict(
    outcome="screenings", dose="spend_k", time="week", unit="county", first_treat="first_treat"
)


def _outputs():
    """Text printed by the notebook's committed cells."""
    cells = [c for c in _read_notebook(NB)["cells"] if c["cell_type"] == "code"]
    return "\n".join("".join(o.get("text", "")) for c in cells for o in c["outputs"])


def _code_cell(marker):
    """Source of the notebook's only code cell that contains ``marker``."""
    cells = ["".join(c["source"]) for c in _read_notebook(NB)["cells"] if c["cell_type"] == "code"]
    (cell,) = [c for c in cells if marker in c]
    return cell


def _quiet(func, *args, **kwargs):
    """Run a fit with the reminders that the tutorial explains filtered out."""
    with warnings.catch_warnings():
        for message in (
            ".*continuous_near_d_lower.*",
            ".*normalized to mean=1.*",
            ".*QUG step skipped.*",
        ):
            warnings.filterwarnings("ignore", message=message, category=UserWarning)
        return func(*args, **kwargs)


@pytest.fixture(scope="module")
def panel():
    raw = generate_continuous_did_data(
        n_units=250,
        n_periods=8,
        cohort_periods=[5],
        never_treated_frac=0.0,
        dose_distribution="uniform",
        dose_params=dict(low=5.0, high=50.0),
        att_function="linear",
        att_intercept=0.0,
        att_slope=0.0,
        unit_fe_sd=30.0,
        time_trend=0.5,
        noise_sd=4.0,
        seed=87,
    )
    spend = raw["dose"].where(raw["period"] >= 5, 0.0)
    district = raw["unit"] // 5
    stratum = district // 10
    shock = np.random.default_rng([87, 1]).normal(0, 2.0, (50, 8))
    return pd.DataFrame(
        {
            "county": raw["unit"],
            "week": raw["period"],
            "first_treat": raw["first_treat"],
            "spend_k": spend,
            "screenings": raw["outcome"]
            + 350.0
            + SLOPES[stratum] * spend
            + shock[district, raw["period"] - 1],
            "stratum": stratum,
            "district": district,
            "weight": DISTRICTS[stratum] / 10,
            "districts_in_stratum": DISTRICTS[stratum],
        }
    )


@pytest.fixture(scope="module")
def two_period(panel):
    frame = panel.assign(period=(panel["week"] >= 5).astype(int))
    means = frame.groupby(["county", "period"])[["screenings", "spend_k"]].mean()
    fixed = frame.groupby(["county", "period"])[
        ["stratum", "district", "weight", "districts_in_stratum"]
    ].first()
    return means.join(fixed).reset_index()


@pytest.fixture(scope="module")
def fits(two_period):
    designs = {
        "unweighted": None,
        "weights": SurveyDesign(weights="weight"),
        "strata": SurveyDesign(weights="weight", strata="stratum"),
        "districts": SurveyDesign(weights="weight", strata="stratum", psu="district"),
        "full": SurveyDesign(**DESIGN),
    }
    return {
        name: _quiet(HeterogeneousAdoptionDiD().fit, two_period, survey_design=design, **OVERALL)
        for name, design in designs.items()
    }


@pytest.fixture(scope="module")
def weekly(panel):
    fit = _quiet(
        HeterogeneousAdoptionDiD(seed=87).fit,
        panel,
        survey_design=SurveyDesign(**DESIGN),
        cband=True,
        **WEEKLY,
    )
    return fit.aggregate("event_study").to_dataframe().set_index("event_time")


@pytest.fixture(scope="module")
def report(panel):
    return _quiet(
        did_had_pretest_workflow,
        panel,
        survey_design=SurveyDesign(**DESIGN),
        n_bootstrap=999,
        seed=87,
        **WEEKLY,
    )


def test_notebook_builds_the_same_panel(panel):
    # Executes the notebook's data cell, so that any change to the recipe (dose reset,
    # weights, slopes, shocks) shows up here.
    namespace = {
        "np": np,
        "pd": pd,
        "generate_continuous_did_data": generate_continuous_did_data,
    }
    exec(
        _code_cell("DISTRICTS = np.array("), namespace
    )  # noqa: S102 - trusted repo-committed notebook
    assert namespace["TRUE_POPULATION_EFFECT"] == pytest.approx(TRUTH)
    pd.testing.assert_frame_equal(namespace["panel"], panel, check_exact=False, rtol=1e-12)
    assert DESIGN in notebook_calls(NB, "SurveyDesign")


def test_sample_over_represents_remote_counties(panel):
    counties = panel.drop_duplicates("county")
    assert len(counties) == 250
    assert (counties.groupby("stratum")["district"].nunique() == 10).all()
    assert (counties.groupby("district").size() == 5).all()
    assert counties["weight"].sum() == 5 * DISTRICTS.sum() == 2850
    assert DISTRICTS[4] / DISTRICTS.sum() == pytest.approx(0.09, abs=5e-3)


def test_weights_change_the_answer(fits, two_period):
    unweighted, full = fits["unweighted"], fits["full"]
    assert unweighted.att == pytest.approx(1.107, abs=1e-3)
    np.testing.assert_allclose(unweighted.conf_int, [0.987, 1.227], atol=1e-3)
    assert full.att == pytest.approx(0.887, abs=1e-3)
    np.testing.assert_allclose(full.conf_int, [0.783, 0.990], atol=1e-3)
    assert unweighted.conf_int[0] > TRUTH
    assert full.conf_int[0] <= TRUTH <= full.conf_int[1]

    post = two_period[two_period["period"] == 1]
    above = post["spend_k"] - post["spend_k"].min()
    sample_effect = (SLOPES[post["stratum"]] * above).sum() / above.sum()
    assert sample_effect == pytest.approx(1.03, abs=5e-3)
    assert unweighted.conf_int[0] <= sample_effect <= unweighted.conf_int[1]
    assert_quotes_in_rendered(
        NB,
        [
            "1.11, with a 95% interval of [0.99, 1.23]",
            "the estimate is 0.89, interval [0.78, 0.99]",
            "is 1.03, which the interval does cover",
            "(95% CI: 0.78 to 0.99)",
        ],
        surface="markdown",
    )
    assert_quotes_in_rendered(NB, ["1.107 0.061", "0.887 0.051"], surface="output")


def test_design_elements_change_only_the_uncertainty(fits):
    names = ["weights", "strata", "districts", "full"]
    for name in names:
        assert fits[name].design == "continuous_near_d_lower"
        assert fits[name].att == pytest.approx(fits["weights"].att, abs=1e-12)
    np.testing.assert_allclose(
        [fits[n].se for n in names], [0.0622, 0.0618, 0.0533, 0.0513], atol=1e-4
    )
    assert [fits[n].survey_metadata.df_survey for n in names] == [249, 245, 45, 45]
    assert_quotes_in_rendered(NB, ["from 0.062 to 0.053", "from 249 to 45"], surface="markdown")


def _run_neighbour_cell(post):
    """Run the notebook's own neighbour-share cell on ``post``."""
    namespace = {"pd": pd, "post": post}
    exec(_code_cell("closest = "), namespace)  # noqa: S102 - trusted repo-committed notebook
    return namespace["share"], namespace["chance"]


def _neighbour_share(post):
    """The same share from the full distance matrix (no tied doses), lowest dose first."""
    post = post.sort_values("spend_k")
    spend, district = post["spend_k"].to_numpy(), post["district"].to_numpy()
    gap = np.abs(spend[:, None] - spend)
    np.fill_diagonal(gap, np.inf)
    return (district[gap.argsort(axis=1)[:, :3]] == district[:, None]).mean(axis=1)


def test_closest_spenders_rarely_share_a_district(two_period):
    post = two_period[two_period["period"] == 1]
    share, chance = _run_neighbour_cell(post)
    np.testing.assert_allclose(share, _neighbour_share(post))
    np.testing.assert_allclose(chance, 4 / 249)
    assert share.mean() <= 4 / 249 and share.head(50).mean() <= 4 / 249
    assert_quotes_in_rendered(
        NB,
        [
            f"all counties:       {share.mean():.1%} (by chance: {chance.mean():.1%})",
            f"50 lowest spenders: {share.head(50).mean():.1%} "
            f"(by chance: {chance.head(50).mean():.1%})",
        ],
        surface="output",
    )


def test_neighbour_cell_on_other_designs(two_period):
    post = two_period[two_period["period"] == 1]

    # Unequal districts: the chance level follows each county's district size.
    unequal = post[(post["district"] >= 10) | (post["county"] % 5 < 2)]
    share, chance = _run_neighbour_cell(unequal)
    np.testing.assert_allclose(share, _neighbour_share(unequal))
    size = np.where(unequal["district"] < 10, 2, 5)
    expected = pd.Series((size - 1) / (len(unequal) - 1), index=unequal.index)
    np.testing.assert_allclose(chance, expected.loc[chance.index])

    # Tied doses, with the rows sorted by district: no false alarm.
    tied = pd.DataFrame({"county": range(1000), "district": np.arange(1000) // 20})
    tied["spend_k"] = 5.0 + tied["county"] % 10
    share, chance = _run_neighbour_cell(tied.sort_values(["spend_k", "district"]))
    assert share.mean() < 2 * chance.mean()


def test_notebook_passes_the_design_to_the_weekly_steps():
    event_study = [c for c in notebook_calls(NB, "fit") if "cband" in c]
    pretests = notebook_calls(NB, "did_had_pretest_workflow")
    assert len(event_study) == len(pretests) == 1
    assert event_study[0]["cband"] is True
    assert {"seed": 87} in notebook_calls(NB, "HeterogeneousAdoptionDiD")
    assert {k: pretests[0][k] for k in ("n_bootstrap", "seed")} == {"n_bootstrap": 999, "seed": 87}
    for call in event_study + pretests:
        assert call["survey_design"] == "<design>"
        assert {k: call[k] for k in WEEKLY} == WEEKLY


def test_displayed_band_is_the_tested_one(weekly):
    shown = ["att", "se", "conf_int_lower", "conf_int_upper", "cband_lower", "cband_upper"]
    table = _outputs().split("cband_upper\n")[1].splitlines()[: len(weekly)]
    rows = [line.split() for line in table]
    assert [int(r[0]) for r in rows] == list(weekly.index)
    # 0.02: the band's critical value is simulated and differs between the backends.
    np.testing.assert_allclose(
        np.array([r[1:] for r in rows], dtype=float), weekly[shown].to_numpy(), atol=0.02
    )


def test_weekly_effects(weekly):
    assert list(weekly.index) == [-4, -3, -2, 0, 1, 2, 3]
    for low, high in (("conf_int_lower", "conf_int_upper"), ("cband_lower", "cband_upper")):
        post, placebo = weekly.loc[0:], weekly.loc[:-2]
        assert (post[low] <= TRUTH).all() and (post[high] >= TRUTH).all()
        assert (placebo[low] <= 0).all() and (placebo[high] >= 0).all()
    assert (weekly["cband_lower"] <= weekly["conf_int_lower"]).all()
    assert (weekly["cband_upper"] >= weekly["conf_int_upper"]).all()


def test_pretests_under_the_survey_design(report):
    assert report.qug is None
    assert report.all_pass
    assert report.verdict.endswith(_QUG_DEFERRED_SUFFIX.strip())
    assert "joint pre-trends and joint linearity" in report.verdict
    assert "skipped" in report.summary()
    assert report.stute is None and report.yatchew is None
    assert report.pretrends_joint.horizon_labels == ["1", "2", "3"]
    assert report.homogeneity_joint.horizon_labels == ["5", "6", "7", "8"]
    # Effects differ fourfold between strata and the linearity test does not see it.
    assert not report.homogeneity_joint.reject
    assert report.pretrends_joint.p_value == pytest.approx(0.295, abs=0.15)
    assert report.homogeneity_joint.p_value == pytest.approx(0.684, abs=0.15)
    assert_quotes_in_rendered(NB, [report.verdict, "0.2950", "0.6840"], surface="output")


def test_two_period_workflow_also_skips_the_lowest_dose_test(two_period):
    overall = _quiet(
        did_had_pretest_workflow,
        two_period,
        survey_design=SurveyDesign(**DESIGN),
        n_bootstrap=199,
        seed=87,
        **OVERALL,
    )
    assert overall.qug is None and overall.pretrends_joint is None
    assert "Stute and Yatchew" in overall.verdict
    assert overall.verdict.endswith(_QUG_DEFERRED_SUFFIX.strip())


def test_survey_att_matches_weighted_local_linear_identity(two_period, fits):
    """The weights enter the mean outcome change, the boundary fit and the mean dose."""
    full = fits["full"]
    wide = two_period.pivot(index="county", columns="period", values="screenings")
    post = two_period[two_period["period"] == 1].set_index("county")
    dy = (wide[1] - wide[0]).to_numpy()
    weights = post["weight"].to_numpy()
    above = (post["spend_k"] - post["spend_k"].min()).to_numpy()

    mean_above = np.average(above, weights=weights)
    assert full.effective_dose_mean == pytest.approx(mean_above, abs=1e-10)
    boundary = bias_corrected_local_linear(
        above, dy, weights=weights, alpha=0.05, kernel="epanechnikov"
    ).estimate_bias_corrected
    expected = (np.average(dy, weights=weights) - boundary) / mean_above
    assert full.att == pytest.approx(expected, abs=1e-10)
