import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import DifferenceInDifferences, SurveyDesign, SyntheticDiD


def _data():
    return pd.DataFrame({"w": 1.0, "region": [30, 30, 10], "psu": [1, 2, 3], "one": 0})


def test_lonely_psu_warning_names_the_callers_stratum():
    with pytest.warns(UserWarning, match="Stratum 10 has only 1 PSU"):
        SurveyDesign(weights="w", strata="region", psu="psu", lonely_psu="remove").resolve(_data())


def test_fpc_error_names_the_callers_stratum():
    data = _data().assign(fpc=[1, 1, 5])
    with pytest.raises(ValueError, match="in stratum 30"):
        SurveyDesign(weights="w", strata="region", psu="psu", fpc="fpc").resolve(data)


def _panel():
    # 24 units, 6 periods; units 0-3 treated from period 4.
    unit, time = np.repeat(np.arange(24), 6), np.tile(np.arange(6), 24)
    y = np.random.default_rng(0).normal(size=len(unit)) + unit % 5
    region = np.where(unit < 12, "west", "east")
    return pd.DataFrame(
        {"unit": unit, "time": time, "y": y, "d": (unit < 4).astype(int), "w": 1.0}
    ).assign(region=region, post=lambda d: (d["time"] >= 4).astype(int))


def test_cluster_as_psu_names_the_callers_stratum():
    # Region "east" holds a single cluster; the design itself declares no PSU.
    data = _panel().assign(cluster=lambda d: np.where(d["region"] == "east", 99, d["unit"]))
    design = SurveyDesign(weights="w", strata="region", lonely_psu="remove")
    with pytest.warns(UserWarning, match="Stratum east has only 1 PSU"):
        DifferenceInDifferences(cluster="cluster").fit(
            data, outcome="y", treatment="d", post="post", survey_design=design
        )


@pytest.mark.parametrize(
    "variance_method, fpc, region, message",
    [
        ("bootstrap", 5.0, "west", "in stratum west is less than"),
        ("placebo", None, "treated only", "stratum treated only has 0 controls"),
    ],
)
def test_synthetic_did_names_the_callers_stratum(variance_method, fpc, region, message):
    data = _panel()
    data.loc[data["unit"] < 4, "region"] = region
    data["fpc"] = np.where(data["region"] == "west", 5.0, 100.0)
    design = SurveyDesign(weights="w", strata="region", fpc="fpc" if fpc else None)
    with pytest.raises(ValueError, match=message), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        SyntheticDiD(variance_method=variance_method, n_bootstrap=50, seed=1).fit(
            data, "y", "d", "unit", "time", post_periods=[4, 5], survey_design=design
        )


def test_single_certainty_psu_warning_agrees_with_the_standard_errors():
    data = _panel().assign(one=0)
    design = SurveyDesign(weights="w", psu="one", lonely_psu="certainty")
    message = "certainty PSU; design-based variance will be NaN"
    with pytest.warns(UserWarning, match=message):
        did = DifferenceInDifferences().fit(
            data, outcome="y", treatment="d", post="post", survey_design=design
        )
    assert np.isnan(did.se)
    # The placebo permutes units, so it does not need between-PSU variation.
    with pytest.warns(UserWarning, match=message):
        placebo = SyntheticDiD(variance_method="placebo", n_bootstrap=50, seed=1).fit(
            data, "y", "d", "unit", "time", post_periods=[4, 5], survey_design=design
        )
    assert placebo.se > 0
