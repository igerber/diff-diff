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
    with pytest.warns(UserWarning, match="the standard errors may be wrong"):
        raw = fit(data, "seen", method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = fit(data, "near_zero", method)
    assert raw.att == pytest.approx(expected.att, abs=1e-6)


@pytest.mark.parametrize("method", ("reg",) + METHODS)
def test_smaller_spread_warns_that_the_att_can_move_with_several_comparison_groups(method):
    """The influence functions set the weights of the comparison groups (#1064)."""
    data = _panel()
    later = (data["first"] == 0) & (data["unit"] % 3 == 0)
    data.loc[later, "first"] = 4
    data["seen"] = 1.7e9 + data["near_zero"] / 3.0
    with pytest.warns(UserWarning, match="The ATT may be wrong too"):
        result = _triple_staggered(data, "seen", method)
    assert max(result.comparison_group_counts.values()) > 1


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sds", [1e5, 3e5, 1e6])
def test_lwdid_se_with_an_outcome_that_follows_the_covariate(method, sds):
    """The covariate moves the outcome 10,000 times more than the noise does, so any error in
    the correction for the estimated propensity shows in the SE."""
    z = np.repeat([-1.0, 1.0], 300)
    treated = np.concatenate([np.arange(300) < 75, np.arange(300) < 225]).astype(int)
    change = 1e4 * z + 0.5 * treated + np.random.default_rng(0).standard_normal(600)
    data = pd.DataFrame(
        {
            "unit": np.tile(np.arange(600), 2),
            "time": np.repeat([1, 2], 600),
            "y": np.concatenate([np.zeros(600), change]),
            "on": np.concatenate([np.zeros(600, int), treated]),
            "z": np.tile(z, 2),
            "seen": np.tile(1.7e9 + 1.7e9 / sds * z, 2),
        }
    )
    raw, expected = _lwdid(data, "seen", method), _lwdid(data, "z", method)
    # The outcome also multiplies the rounding of the propensities by 10,000, and that
    # rounding differs by platform (up to 1e-5 in the ATT). The bound is 0.001 SE.
    assert raw.att == pytest.approx(expected.att, abs=1e-3 * expected.se)
    assert raw.se == pytest.approx(expected.se, rel=1e-4)


@pytest.mark.parametrize("extreme", [1e12, 2.0**64])
def test_lwdid_dr_se_keeps_the_outcome_slope_next_to_extreme_treated_rows(extreme):
    """Two treated rows pull the overall covariate mean far from the comparison units, whose
    slope the outcome model estimates. The extrapolation to those rows dominates the SE."""
    x = np.concatenate([np.repeat([-1.0, 1.0], 64), np.repeat([-1.0, 1.0], 63)])
    x = np.concatenate([x, [extreme, -extreme / 2]])
    treated = np.repeat([0, 1], 128)
    change = np.concatenate([np.tile([1.0, -1.0], 64), np.ones(128)])
    data = pd.DataFrame(
        {
            "unit": np.tile(np.arange(256), 2),
            "time": np.repeat([1, 2], 256),
            "y": np.concatenate([np.zeros(256), change]),
            "on": np.concatenate([np.zeros(256, int), treated]),
            "x": np.tile(x, 2),
        }
    )
    # Slope SE 1 / sqrt(128) times the distance of the treated mean, extreme / 2 / 128,
    # from the comparison mean.
    expected = extreme / 256 / np.sqrt(128)
    assert _lwdid(data, "x", "dr").se == pytest.approx(expected, rel=0.05)
