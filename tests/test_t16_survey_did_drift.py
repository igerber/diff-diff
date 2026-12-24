"""Drift test for Tutorial 16 (``docs/tutorials/16_survey_did.ipynb``).

Re-fits the tutorial's synthetic survey panel (seed 42, whole tracts assigned to
adoption cohorts) and, when the committed NHANES subset is available, its
real-data section, and checks the numbers the prose quotes. Numerical checks and
notebook-surface checks are separate tests: the latter skip when the notebook is
not available, as in the isolated Rust job.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    CallawaySantAnna,
    DifferenceInDifferences,
    LinearRegression,
    SurveyDesign,
    generate_survey_did_data,
)
from tests._tutorial_drift import _read_notebook, assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/16_survey_did.ipynb"
N_SIM = 200
BASE = dict(
    n_units=200,
    n_periods=8,
    cohort_periods=[3, 5],
    never_treated_frac=0.3,
    treatment_effect=2.0,
    dynamic_effects=False,
    n_strata=5,
    psu_per_stratum=8,
    weight_variation="moderate",
    psu_period_factor=1.0,
    return_true_population_att=True,
    treatment_assignment="psu",
)
MAIN = dict(
    BASE,
    fpc_per_stratum=200.0,
    psu_re_sd=2.0,
    informative_sampling=True,
    heterogeneous_te_by_strata=True,
)
SIMPLE = dict(BASE, informative_sampling=False, heterogeneous_te_by_strata=False, seed=42)
DESIGN = dict(weights="weight", strata="stratum", psu="psu", fpc="fpc")
NHANES_DESIGN = dict(weights="WTINT2YR", strata="SDMVSTRA", psu="SDMVPSU", nest=True)
FIT = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")

pytestmark = [
    pytest.mark.filterwarnings("ignore:pweight weights normalized:UserWarning"),
    pytest.mark.filterwarnings("ignore:.*matmul.*:RuntimeWarning"),
]


def _cs(frame, design=None, **kwargs):
    return CallawaySantAnna(control_group="never_treated", **kwargs).fit(
        frame, **FIT, survey_design=design
    )


def _weighted_truth(frame):
    treated = frame[frame["treated"] == 1]
    return np.average(treated["true_effect"], weights=treated["weight"])


def _check(res, att, se, conf_int, p_value=None):
    assert res.att == pytest.approx(att, abs=6e-5)
    assert res.se == pytest.approx(se, abs=6e-5)
    np.testing.assert_allclose(res.conf_int, conf_int, atol=6e-4)
    if p_value is not None:
        assert res.p_value == pytest.approx(p_value, abs=6e-5)


@pytest.fixture(scope="module")
def data():
    df = generate_survey_did_data(**MAIN, seed=42)
    df["treat"] = (df["first_treat"] == 3).astype(int)
    df["post"] = (df["period"] >= 3).astype(int)
    df["treat_x_post"] = df["treat"] * df["post"]
    return df


@pytest.fixture(scope="module")
def design():
    return SurveyDesign(**DESIGN)


@pytest.fixture(scope="module")
def fits(data, design):
    return _cs(data), _cs(data, design)


@pytest.fixture(scope="module")
def nhanes():
    path = Path(__file__).resolve().parents[1] / "benchmarks/data/real/nhanes_aca_subset.csv"
    if not path.exists():
        pytest.skip("benchmarks/data/real/nhanes_aca_subset.csv not available")
    frame = pd.read_csv(path)
    # 7 = refused, 9 = don't know: neither insured nor uninsured
    assert frame["HIQ011"].isin([1, 2, 7, 9]).all()
    assert (~frame["HIQ011"].isin([1, 2])).sum() == 5
    # The extract is the interview sample: it keeps the 115 respondents without an exam,
    # whose exam weight is zero (about 5e-79 in the CDC transport files).
    no_exam = frame["WTMEC2YR"] < 1
    assert no_exam.sum() == 115
    assert (frame.loc[no_exam, "WTINT2YR"] > 0).all()
    return frame[frame["HIQ011"].isin([1, 2])].reset_index(drop=True)


# --- numbers re-derived from the library ---------------------------------------


def test_population_and_assignment(data):
    truth = data.attrs["dgp_truth"]
    assert truth["population_att"] == pytest.approx(2.1544, abs=6e-5)
    assert data.loc[data["treated"] == 1, "true_effect"].mean() == pytest.approx(1.919, abs=6e-4)
    assert truth["icc_realized"] == pytest.approx(0.813, abs=6e-4)
    assert truth["deff_kish"] == pytest.approx(1.390, abs=6e-4)
    # Whole tracts adopt together, and every region holds all three groups
    assert (data.groupby("psu")["first_treat"].nunique() == 1).all()
    tracts = data.drop_duplicates("psu")
    assert tracts["first_treat"].value_counts().to_dict() == {0: 12, 3: 14, 5: 14}
    assert pd.crosstab(tracts["stratum"], tracts["first_treat"]).to_numpy().min() >= 2


def test_main_fits(fits):
    naive, survey = fits
    _check(naive, 2.4370, 0.2931, (1.862, 3.011))
    _check(survey, 2.5491, 0.6933, (1.142, 3.957), 0.0008)
    assert survey.survey_metadata.df_survey == 35
    assert survey.se / naive.se == pytest.approx(2.37, abs=6e-3)
    for res in fits:
        assert res.conf_int[0] <= 2.1544 <= res.conf_int[1]


def test_event_study_misses_named_in_prose(data, fits):
    treated = data[data["treated"] == 1]
    at_4 = treated[treated["period"] - treated["first_treat"] == 4]
    truth_4 = np.average(at_4["true_effect"], weights=at_4["weight"])
    naive, survey = (
        r.aggregate("event_study").to_dataframe().set_index("event_time") for r in fits
    )
    assert len(survey) == 9
    assert naive.loc[-1, "conf_int_upper"] < 0
    assert survey.loc[4, "conf_int_lower"] > truth_4
    # e=4 is the only miss of the survey-aware intervals
    for e, row in survey.drop(index=4).iterrows():
        at_e = treated[treated["period"] - treated["first_treat"] == e]
        true_e = np.average(at_e["true_effect"], weights=at_e["weight"]) if e >= 0 else 0.0
        assert row["conf_int_lower"] <= true_e <= row["conf_int_upper"], e
    # The survey-aware interval is wider at every event time
    assert (survey["se"] > naive["se"]).all()


def test_2x2_fits(data, design):
    def in_2x2(d):
        return d["first_treat"].isin([0, 3]) & d["period"].isin([2, 3])

    filtered = data[in_2x2(data)]
    sub_design, sub_data = design.subpopulation(data, in_2x2)
    args = dict(outcome="outcome", treatment="treat", post="post")
    naive = DifferenceInDifferences().fit(filtered, **args)
    on_rows = DifferenceInDifferences().fit(filtered, **args, survey_design=design)
    survey = DifferenceInDifferences().fit(sub_data, **args, survey_design=sub_design)

    assert _weighted_truth(filtered) == pytest.approx(2.0537, abs=6e-5)
    assert filtered["psu"].nunique() == 26
    _check(naive, 2.3330, 0.6798, (0.994, 3.672), 0.0007)
    _check(on_rows, 2.4628, 0.9997, (0.384, 4.542), 0.0225)
    _check(survey, 2.4628, 1.0130, (0.406, 4.519), 0.0203)
    assert [r.inference_df for r in (naive, on_rows, survey)] == [256, 21, 35]
    assert survey.survey_metadata.effective_n == pytest.approx(196.0, abs=0.06)

    reg = LinearRegression(include_intercept=True, survey_design=sub_design.resolve(sub_data))
    reg.fit(
        X=sub_data[["treat", "post", "treat_x_post"]].to_numpy(),
        y=sub_data["outcome"].to_numpy(),
    )
    np.testing.assert_allclose(reg.compute_deff().deff, [3.70, 4.38, 1.72, 1.64], atol=6e-3)


def test_metro_subpopulation(data, design):
    def is_metro(d):
        return d["stratum"].isin([0, 1])

    metro = data[is_metro(data)]
    sub_design, sub_data = design.subpopulation(data, is_metro)
    survey = _cs(sub_data, sub_design)
    on_rows = _cs(metro, design)
    naive = _cs(metro)

    assert _weighted_truth(metro) == pytest.approx(0.9480, abs=6e-5)
    _check(survey, 0.7457, 0.8630, (-1.006, 2.498), 0.3934)
    _check(on_rows, 0.7457, 0.8630, (-1.105, 2.597), 0.4021)
    _check(naive, 0.9314, 0.3454, (0.255, 1.608), 0.0070)
    # Whole strata leave: same estimate and SE, only the degrees of freedom differ
    assert survey.se == pytest.approx(on_rows.se, rel=1e-10)
    assert survey.survey_metadata.df_survey == 35
    assert on_rows.survey_metadata.df_survey == 14


def test_replicate_weights():
    frame = generate_survey_did_data(**SIMPLE, include_replicate_weights=True)
    reps = [c for c in frame.columns if c.startswith("rep_")]
    res = _cs(frame, SurveyDesign(weights="weight", replicate_weights=reps, replicate_method="JK1"))
    assert len(reps) == 40
    assert frame.attrs["dgp_truth"]["population_att"] == pytest.approx(2.0)
    _check(res, 2.7221, 0.6587, (1.390, 4.055))
    assert res.survey_metadata.df_survey == 39


@pytest.mark.filterwarnings("ignore:panel=False uses repeated:UserWarning")
def test_repeated_cross_sections(design):
    frame = generate_survey_did_data(**SIMPLE, panel=False)
    res = _cs(frame, design, panel=False)
    assert frame.attrs["dgp_truth"]["population_att"] == pytest.approx(2.0)
    _check(res, 2.7212, 0.6476, (1.406, 4.036))
    assert res.survey_metadata.df_survey == 35


def test_nhanes(nhanes):
    args = dict(outcome="outcome", treatment="treated", post="post")
    design = SurveyDesign(**NHANES_DESIGN)
    naive = DifferenceInDifferences().fit(nhanes, **args)
    survey = DifferenceInDifferences().fit(nhanes, **args, survey_design=design)

    def is_female(d):
        return d["RIAGENDR"] == 2

    sub_design, sub_data = design.subpopulation(nhanes, is_female)
    women = DifferenceInDifferences().fit(sub_data, **args, survey_design=sub_design)
    women_rows = DifferenceInDifferences().fit(
        nhanes[is_female(nhanes)], **args, survey_design=design
    )

    _check(naive, 0.0669, 0.0345, (-0.0007, 0.1345), 0.0526)
    _check(survey, 0.0869, 0.0437, (-0.0022, 0.1760), 0.0557)
    _check(women, 0.0477, 0.0646, (-0.0841, 0.1795), 0.4656)
    assert (naive.inference_df, survey.inference_df) == (2937, 31)
    # "filtering the rows and passing the same design would give the same answer"
    assert women_rows.se == pytest.approx(women.se, rel=1e-10)
    np.testing.assert_allclose(women_rows.conf_int, women.conf_int, rtol=1e-10)


@pytest.mark.slow
def test_simulation():
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(N_SIM):
            frame = generate_survey_did_data(**MAIN, seed=seed)
            weighted = frame.attrs["dgp_truth"]["population_att"]
            unweighted = frame.loc[frame["treated"] == 1, "true_effect"].mean()
            naive = _cs(frame)
            survey = _cs(frame, SurveyDesign(weights="weight", strata="stratum", psu="psu"))
            false_pre = []
            for res in (naive, survey):
                es = res.aggregate("event_study").to_dataframe()
                false_pre.append((es.loc[es["event_time"] < 0, "p_value"] < 0.05).any())
            rows.append(
                [
                    naive.conf_int[0] <= weighted <= naive.conf_int[1],
                    naive.conf_int[0] <= unweighted <= naive.conf_int[1],
                    survey.conf_int[0] <= weighted <= survey.conf_int[1],
                    *false_pre,
                    naive.se,
                    survey.se,
                    naive.att - unweighted,
                    survey.att - weighted,
                ]
            )
    sims = np.array(rows, dtype=float)
    np.testing.assert_allclose(sims[:, :5].mean(axis=0), [0.595, 0.620, 0.925, 0.785, 0.185])
    np.testing.assert_allclose(sims[:, 5:7].mean(axis=0), [0.290, 0.691], atol=6e-4)
    np.testing.assert_allclose(sims[:, 7:].std(axis=0, ddof=1), [0.640, 0.711], atol=6e-4)


# --- what the notebook runs and shows ------------------------------------------


def test_notebook_generator_calls():
    main, sim, replicate, cross_section = notebook_calls(NB, "generate_survey_did_data")
    assert main == dict(MAIN, seed=42)
    assert sim == dict(MAIN, seed="<range(N_SIM)>")
    assert replicate == dict(SIMPLE, include_replicate_weights=True)
    assert cross_section == dict(SIMPLE, panel=False)


def test_notebook_designs():
    designs = notebook_calls(NB, "SurveyDesign")
    no_fpc = {k: v for k, v in DESIGN.items() if k != "fpc"}
    # The FPC belongs to the single-draw analyses and not to the simulation
    assert designs[0] == DESIGN
    assert designs[1] == no_fpc
    assert designs.count(no_fpc) == 1
    assert NHANES_DESIGN in designs
    assert any(d.get("replicate_method") == "JK1" for d in designs)


def test_notebook_estimator_calls():
    calls = notebook_calls(NB, "CallawaySantAnna")
    assert all(c.pop("control_group") == "never_treated" for c in calls)
    assert calls.count({"panel": False}) == 1
    assert calls.count({}) == len(calls) - 1
    assert notebook_calls(NB, "DifferenceInDifferences") == [{}] * 6
    source = "\n".join("".join(c["source"]) for c in _read_notebook(NB)["cells"])
    assert f"\nN_SIM = {N_SIM}\n" in source


def test_notebook_nhanes_load_cell(tmp_path, monkeypatch):
    """Without the committed CSV the load cell builds the data from CDC files, and only
    "yes" and "no" insurance answers reach the fits."""
    (cell,) = [
        src
        for src in ("".join(c["source"]) for c in _read_notebook(NB)["cells"])
        if "CDC_FILES = {" in src
    ]
    demo = pd.DataFrame(
        {
            "SEQN": range(1, 8),
            "SDMVSTRA": 1.0,
            "SDMVPSU": 1.0,
            "WTINT2YR": 100.0,
            "RIDAGEYR": [20.0, 30.0, 20.0, 30.0, 20.0, 26.0, 30.0],
            "RIAGENDR": 1.0,
            "INDFMPIR": 1.0,
            "WTMEC2YR": [0.0] + [100.0] * 6,  # an interview-only respondent is kept
        }
    )
    hiq = pd.DataFrame({"SEQN": range(1, 8), "HIQ011": [1.0, 2.0, 7.0, 9.0, np.nan, 1.0, 1.0]})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("urllib.request.urlretrieve", lambda url, path: None)
    monkeypatch.setattr(pd, "read_sas", lambda path, format: demo if "demo" in str(path) else hiq)
    namespace = {"pd": pd}
    exec(compile(cell, NB, "exec"), namespace)
    nhanes = namespace["nhanes"]
    # Per cycle: refused, don't know, missing and age 26 are left out
    assert nhanes["HIQ011"].tolist() == [1, 2, 1] * 2
    assert nhanes["outcome"].tolist() == [1, 0, 1] * 2
    assert nhanes["treated"].tolist() == [1, 0, 0] * 2


def test_quotes_in_prose():
    assert_quotes_in_rendered(
        NB,
        [
            "it is 2.154 in our data",
            "1.919 against 2.154",
            "about 2.4 times the naive one",
            "ICC = 0.81",
            "in only 59.5% of the datasets",
            "only 62.0% of the time",
            "averages 0.290",
            "standard deviation of 0.640",
            "in 78.5% of the datasets",
            "covers 92.5% of the time",
            "(0.691) is slightly smaller than the actual spread (0.711)",
            "cover the true effect of 2.05",
            "0.9997 against 1.0130",
            "26 - 5 = 21",
            "40 - 5 = 35",
            "16 - 2 = 14",
            "how unequal the weights are, 1.39 here",
            "(p = 0.007)",
            "has a DEFF of 1.64",
            "DEFFs of 3.7 and 4.4",
            "from 0.067 (unweighted) to 0.087 (weighted)",
            "[-0.002, 0.176]",
            "the 115 people who skipped the examination",
            "31 = 62 PSUs - 31 strata",
            "4.8 percentage points with a 95% interval of [-0.084, 0.180]",
            "from 6.7 to 8.7 percentage points",
        ],
        surface="markdown",
    )


def test_quotes_in_outputs():
    assert_quotes_in_rendered(
        NB,
        [
            "Weighted ATT:      2.154",
            "All          12  14  14   40",
            "Naive estimate:     2.4370  (error: +0.2826)",
            "Survey estimate:    2.5491  (error: +0.3948)",
            "59.5%    92.5%    95.0%",
            "62.0%        -    95.0%",
            "78.5%    18.5%    14.3%*",
            "0.640    0.711",
            "2.4628   0.9997     [0.384, 4.542]   0.0225    21",
            "2.4628   1.0130     [0.406, 4.519]   0.0203    35",
            "0.7457   0.8630    [-1.006, 2.498]   0.3934    35",
            "0.7457   0.8630    [-1.105, 2.597]   0.4021    14",
            "0.9314   0.3454     [0.255, 1.608]   0.0070",
            "treat_x_post             1.64       1.0130           0.7907",
            "2.7221 (SE: 0.6587), 95% CI [1.390, 4.055]",
            "2.7212 (SE: 0.6476), 95% CI [1.406, 4.036]",
            "Dropped 5 respondents who refused or did not know",
            "Everyone         0.0869   0.0437    [-0.0022, 0.1760]   0.0557",
            "Women            0.0477   0.0646    [-0.0841, 0.1795]   0.4656",
        ],
        surface="output",
    )
