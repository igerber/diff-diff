import warnings

import pandas as pd
import pytest

from diff_diff import SurveyDesign


def _data():
    return pd.DataFrame({"w": 1.0, "region": [30, 30, 10], "psu": [1, 2, 3], "one": 0})


def test_lonely_psu_warning_names_the_callers_stratum():
    with pytest.warns(UserWarning, match="Stratum 10 has only 1 PSU"):
        SurveyDesign(weights="w", strata="region", psu="psu", lonely_psu="remove").resolve(_data())


def test_fpc_error_names_the_callers_stratum():
    data = _data().assign(fpc=[1, 1, 5])
    with pytest.raises(ValueError, match="in stratum 30"):
        SurveyDesign(weights="w", strata="region", psu="psu", fpc="fpc").resolve(data)


def test_single_certainty_psu_warning_does_not_promise_a_zero_contribution():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SurveyDesign(weights="w", psu="one", lonely_psu="certainty").resolve(_data())
    assert any("variance will be NaN" in str(w.message) for w in caught)
