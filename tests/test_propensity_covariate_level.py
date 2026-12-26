"""A propensity fit gives the same effect for a timestamp and for the same data near zero."""

import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd

METHODS = ("ipw", "dr")


def _panel(seed=0, n=300):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    first = np.where(rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-0.6 * z)), 3, 0)
    unit, time = np.repeat(np.arange(n), 4), np.tile(np.arange(1, 5), n)
    treated = first[unit] > 0
    effect = (treated & (time >= 3)).astype(float)
    seen = np.round(1.7e9 + 86400.0 * z)[unit]
    return pd.DataFrame(
        {
            "unit": unit,
            "time": time,
            "first": first[unit],
            "y": 0.5 * time * z[unit] + effect + 0.5 * rng.standard_normal(4 * n),
            "seen": seen,
            "near_zero": seen - 1.7e9,
            "treated": treated.astype(int),
            "on": effect.astype(int),
            "post": (time >= 3).astype(int),
            "eligible": unit % 2,
            "w": rng.uniform(0.5, 2.0, n)[unit],
        }
    )


def _callaway(data, x, method, **fit):
    return dd.CallawaySantAnna(estimation_method=method).fit(
        data, "y", "unit", "time", "first", covariates=[x], **fit
    )


def _callaway_rcs(data, x, method):
    data = data.assign(unit=np.arange(len(data)))
    return dd.CallawaySantAnna(estimation_method=method, panel=False).fit(
        data, "y", "unit", "time", "first", covariates=[x]
    )


def _lwdid(data, x, method):
    return dd.LWDiD(estimation_method=method).fit(
        data, outcome="y", unit="unit", time="time", treatment="on", covariates=[x]
    )


def _triple(data, x, method):
    return dd.TripleDifference(estimation_method=method).fit(
        data[data["time"].isin([2, 3])],
        outcome="y",
        group="treated",
        partition="eligible",
        post="post",
        covariates=[x],
    )


def _triple_staggered(data, x, method):
    return dd.TripleDifference(estimation_method=method).fit(
        data,
        outcome="y",
        unit="unit",
        time="time",
        first_treat="first",
        partition="eligible",
        covariates=[x],
    )


def _dml(data, x, method):
    return dd.DMLDiD(seed=1).fit(data, "y", "unit", "time", "first", covariates=[x])


FITS = {
    "CallawaySantAnna": _callaway,
    "CallawaySantAnna-weights": lambda d, x, m: _callaway(
        d, x, m, survey_design=dd.SurveyDesign(weights="w")
    ),
    "CallawaySantAnna-rcs": _callaway_rcs,
    "LWDiD": _lwdid,
    "TripleDifference": _triple,
    "TripleDifference-staggered": _triple_staggered,
}
CASES = [(name, fit, m) for name, fit in FITS.items() for m in METHODS]
CASES += [("LWDiD", _lwdid, "psm"), ("DMLDiD", _dml, "default")]


@pytest.mark.parametrize(
    "fit, method", [c[1:] for c in CASES], ids=[f"{c[0]}-{c[2]}" for c in CASES]
)
def test_timestamp_covariate(fit, method):
    data = _panel()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw = fit(data, "seen", method)
    messages = " ".join(str(c.message) for c in caught)
    assert "Large coefficients" not in messages
    assert "did not converge" not in messages
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = fit(data, "near_zero", method)
    assert np.isfinite(raw.att)
    assert raw.att == pytest.approx(expected.att, abs=1e-6)
    if method == "psm":  # one treated cohort: no matching variance, at any level
        assert np.isnan(raw.se) and np.isnan(expected.se)
    else:
        assert raw.se == pytest.approx(expected.se, rel=1e-6)


@pytest.mark.parametrize("fit", [_callaway, _triple, _triple_staggered])
@pytest.mark.parametrize("method", METHODS)
def test_smaller_spread_keeps_the_att_and_warns_about_the_se(fit, method):
    """A spread of 8 hours (#1064): the effect is right, the SE is not and a warning is raised."""
    data = _panel()
    data["near_zero"] /= 3.0
    data["seen"] = 1.7e9 + data["near_zero"]
    with pytest.warns(UserWarning, match="Rank-deficient"):
        raw = fit(data, "seen", method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = fit(data, "near_zero", method)
    assert raw.att == pytest.approx(expected.att, abs=1e-6)
