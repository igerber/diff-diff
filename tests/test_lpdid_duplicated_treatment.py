"""An LPDiD direct-inclusion treatment effect must be separately identified."""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import LPDiD, SurveyDesign

NOT_IDENTIFIED = "LPDiD: Treatment effect cannot be identified due to collinearity"
INFERENCE_COLS = ["coefficient", "se", "t_stat", "p_value", "conf_low", "conf_high"]


def _panel():
    # Issue #1305: a policy covariate switches on in the adoption period.
    rng = np.random.default_rng(0)
    unit = np.repeat(np.arange(30), 8)
    time = np.tile(np.arange(8), 30)
    cohort = np.repeat([3, 5, 0], 10)[unit]
    return pd.DataFrame(
        dict(
            unit=unit,
            time=time,
            on=((cohort > 0) & (time >= cohort)).astype(int),
            y=rng.normal(size=240),
            entry=((cohort > 0) & (time == cohort)).astype(float),
            weight=1.0,
        )
    )


def _fit(panel, *, covariates, action="silent", survey=False, cluster=None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LPDiD(
            pre_window=2, post_window=1, rank_deficient_action=action, cluster=cluster
        ).fit(
            panel,
            "y",
            "unit",
            "time",
            "on",
            covariates=covariates,
            survey_design=SurveyDesign(weights="weight") if survey else None,
        )
    return result, [str(w.message) for w in caught]


def _assert_unidentified(result):
    assert np.isnan([result.att, result.se, result.t_stat, result.p_value, *result.conf_int]).all()
    estimated = result.event_study.query("horizon != -1")
    assert estimated[INFERENCE_COLS].isna().all().all()
    assert result.pooled[INFERENCE_COLS].isna().all().all()
    assert np.isnan(list(result.event_study_df.values())).all()
    assert np.isnan(list(result.pooled_df.values())).all()
    # The synthetic reference period is still the reference period.
    assert result.event_study.query("horizon == -1")["coefficient"].iloc[0] == 0.0
    assert (estimated["n_obs"] > 0).all() and (result.pooled["n_obs"] > 0).all()


@pytest.mark.parametrize("action", ["warn", "silent"])
@pytest.mark.parametrize("survey", [False, True])
@pytest.mark.parametrize("cluster", [None, False])
def test_treatment_duplicated_by_covariate(action, survey, cluster):
    panel = _panel()
    panel["x"] = 0.25 * panel["entry"]
    result, messages = _fit(panel, covariates=["x"], action=action, survey=survey, cluster=cluster)
    _assert_unidentified(result)
    assert any(NOT_IDENTIFIED in message for message in messages) == (action == "warn")


def test_treatment_duplicated_only_on_positive_weight_rows():
    panel = _panel()
    outside = panel["unit"] == 20
    panel["weight"] = (~outside).astype(float)
    panel["x"] = 0.25 * panel["entry"] + outside.astype(float)
    # The zero-weight unit makes the column independent in the unweighted design,
    # but contributes nothing to identifying the weighted treatment effect.
    result, _ = _fit(panel, covariates=["x"], survey=True)
    _assert_unidentified(result)
    plain, _ = _fit(panel, covariates=["x"])
    assert np.isfinite([plain.att, plain.se]).all()


@pytest.mark.parametrize("survey", [False, True])
def test_redundant_nuisance_does_not_withhold_identified_treatment(survey):
    panel = _panel()
    panel["x"] = np.random.default_rng(8).normal(size=len(panel))
    panel["duplicate"] = 0.25 * panel["x"]
    reference, _ = _fit(panel, covariates=["x"], survey=survey)
    result, messages = _fit(panel, covariates=["x", "duplicate"], survey=survey, action="warn")
    assert np.isfinite([result.att, result.se]).all()
    assert not any(NOT_IDENTIFIED in message for message in messages)
    np.testing.assert_allclose(result.pooled[INFERENCE_COLS], reference.pooled[INFERENCE_COLS])
    np.testing.assert_allclose(
        result.event_study[INFERENCE_COLS], reference.event_study[INFERENCE_COLS], equal_nan=True
    )


@pytest.mark.parametrize("survey", [False, True])
def test_error_mode_still_raises(survey):
    panel = _panel()
    panel["x"] = 0.25 * panel["entry"]
    with pytest.raises(ValueError, match="rank-deficient"):
        _fit(panel, covariates=["x"], survey=survey, action="error")


@pytest.mark.parametrize("survey", [False, True])
def test_treatment_duplicated_by_combination(survey):
    panel = _panel()
    panel["z"] = np.random.default_rng(2).normal(size=len(panel))
    panel["x"] = 0.25 * panel["entry"] + 2.0 * panel["z"]
    result, _ = _fit(panel, covariates=["z", "x"], survey=survey)
    _assert_unidentified(result)


def test_treatment_duplicated_in_saturated_regression():
    # At horizon zero there are three long differences and three design columns.
    # The saturated path already withholds inference, but must withhold the point too.
    panel = pd.DataFrame(
        dict(unit=[0, 0, 1, 1, 2, 2], time=[0, 1] * 3, y=[0, 3, 0, 1, 0, 2], on=[0, 1, 0, 0, 0, 0])
    )
    panel["x"] = 0.25 * panel["on"]
    with pytest.warns(UserWarning, match="direct inclusion"):
        result = LPDiD(pre_window=0, post_window=0, rank_deficient_action="silent").fit(
            panel, "y", "unit", "time", "on", covariates=["x"], only_event=True
        )
    assert result.event_study[INFERENCE_COLS].isna().all().all()
    assert result.event_study["n_obs"].iloc[0] == 3
