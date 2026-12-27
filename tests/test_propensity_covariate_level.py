"""Effects and standard errors are the same for a timestamp and for the same data near zero."""

import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from tests.conftest import assert_nan_inference

METHODS = ("ipw", "dr")


def _panel(seed=0, n=300, spread=86400.0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    first = np.where(rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-0.6 * z)), 3, 0)
    unit, time = np.repeat(np.arange(n), 4), np.tile(np.arange(1, 5), n)
    treated = first[unit] > 0
    effect = (treated & (time >= 3)).astype(float)
    seen = np.round(1.7e9 + spread * z)[unit]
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


def _names(x):
    return [x] if isinstance(x, str) else list(x)


def _callaway(data, x, method, **fit):
    return dd.CallawaySantAnna(estimation_method=method).fit(
        data, "y", "unit", "time", "first", covariates=_names(x), **fit
    )


def _callaway_rcs(data, x, method):
    data = data.assign(unit=np.arange(len(data)))
    return dd.CallawaySantAnna(estimation_method=method, panel=False).fit(
        data, "y", "unit", "time", "first", covariates=_names(x)
    )


def _lwdid(data, x, method):
    return dd.LWDiD(estimation_method=method).fit(
        data, outcome="y", unit="unit", time="time", treatment="on", covariates=_names(x)
    )


def _triple(data, x, method):
    return dd.TripleDifference(estimation_method=method).fit(
        data[data["time"].isin([2, 3])],
        outcome="y",
        group="treated",
        partition="eligible",
        post="post",
        covariates=_names(x),
    )


def _triple_staggered(data, x, method):
    return dd.TripleDifference(estimation_method=method).fit(
        data,
        outcome="y",
        unit="unit",
        time="time",
        first_treat="first",
        partition="eligible",
        covariates=_names(x),
    )


def _lpdid(data, x, method):
    return dd.LPDiD(reweight=True).fit(
        data, outcome="y", unit="unit", time="time", treatment="on", covariates=_names(x)
    )


def _several_comparison_groups(data):
    data.loc[(data["first"] == 0) & (data["unit"] % 3 == 0), "first"] = 4
    return data


def _quiet(fit, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args)


def _dml(data, x, method):
    return dd.DMLDiD(seed=1).fit(data, "y", "unit", "time", "first", covariates=_names(x))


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


ALL = ("reg",) + METHODS
SE_FITS = {
    "CallawaySantAnna": _callaway,
    "CallawaySantAnna-nyt": lambda d, x, m: dd.CallawaySantAnna(
        estimation_method=m, control_group="not_yet_treated"
    ).fit(d, "y", "unit", "time", "first", covariates=_names(x)),
    "CallawaySantAnna-weights": FITS["CallawaySantAnna-weights"],
    "CallawaySantAnna-rcs": _callaway_rcs,
    "TripleDifference": _triple,
    "TripleDifference-weights": lambda d, x, m: dd.TripleDifference(estimation_method=m).fit(
        d[d["time"].isin([2, 3])],
        outcome="y",
        group="treated",
        partition="eligible",
        post="post",
        covariates=_names(x),
        survey_design=dd.SurveyDesign(weights="w"),
    ),
    "TripleDifference-staggered": _triple_staggered,
    "TripleDifference-staggered-weights": lambda d, x, m: dd.TripleDifference(
        estimation_method=m
    ).fit(
        d,
        outcome="y",
        unit="unit",
        time="time",
        first_treat="first",
        partition="eligible",
        covariates=_names(x),
        survey_design=dd.SurveyDesign(weights="w"),
    ),
}
SE_CASES = [(name, fit, m) for name, fit in SE_FITS.items() for m in ALL]
SE_CASES += [("LPDiD", _lpdid, "reg")]
RANK_WARNING = "rank-deficient first-stage fit"


@pytest.mark.parametrize("spread", [8 * 3600.0, 3600.0, 1800.0])
@pytest.mark.parametrize(
    "fit, method", [c[1:] for c in SE_CASES], ids=[f"{c[0]}-{c[2]}" for c in SE_CASES]
)
def test_timestamp_with_a_small_spread(fit, method, spread):
    """The fits keep the covariate, so the influence functions must too (#1003, #1064).

    Staggered triple differences also weight their comparison groups by the influence
    functions, so the effect depends on them.
    """
    data = _several_comparison_groups(_panel(spread=spread))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw = fit(data, "seen", method)
    assert not [c for c in caught if RANK_WARNING in str(c.message)]
    expected = _quiet(fit, data, "near_zero", method)
    assert raw.att == pytest.approx(expected.att, rel=1e-6)
    assert raw.se == pytest.approx(expected.se, rel=1e-6)


def test_lpdid_small_spread_every_horizon_and_window():
    data = _panel(spread=3600.0)
    raw, expected = _quiet(_lpdid, data, "seen", ""), _quiet(_lpdid, data, "near_zero", "")
    for table in ("event_study", "pooled"):
        got, want = getattr(raw, table), getattr(expected, table)
        assert np.isfinite(want["se"]).any()
        for column in ("coefficient", "se"):
            np.testing.assert_allclose(got[column], want[column], rtol=1e-6, atol=1e-9)


def test_ipw_keeps_a_covariate_that_least_squares_drops():
    """At 6e6 standard deviations: ipw has no outcome fit."""
    data = _panel(spread=1.7e9 / 6e6)
    raw = _quiet(_callaway, data, "seen", "ipw")
    expected = _quiet(_callaway, data, "near_zero", "ipw")
    assert raw.att == pytest.approx(expected.att, rel=1e-6)
    assert raw.se == pytest.approx(expected.se, rel=1e-6)


@pytest.mark.parametrize("method", ALL)
def test_small_spread_multiplier_bootstrap(method):
    data = _several_comparison_groups(_panel(spread=3600.0))

    def callaway(x):
        return dd.CallawaySantAnna(estimation_method=method, n_bootstrap=99, seed=1).fit(
            data, "y", "unit", "time", "first", covariates=_names(x)
        )

    def triple(x):
        return dd.TripleDifference(estimation_method=method, n_bootstrap=99, seed=1).fit(
            data,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first",
            partition="eligible",
            covariates=_names(x),
        )

    for fit in (callaway, triple):
        assert _quiet(fit, "seen").se == pytest.approx(_quiet(fit, "near_zero").se, rel=1e-6)


@pytest.mark.parametrize("fit", [_callaway, _triple, _triple_staggered])
@pytest.mark.parametrize("method", ALL)
def test_collinear_pair_that_the_fit_keeps(fit, method):
    """Two covariates that differ by 1e-6, and a year with its square, are the same models
    as (covariate, difference) and (centered year, its square)."""
    data = _several_comparison_groups(_panel())
    rng = np.random.default_rng(2)
    n = data["unit"].nunique()
    a, year = data["near_zero"] / 86400.0, rng.integers(1995, 2016, n)[data["unit"]] * 1.0
    near = a + 1e-6 * rng.standard_normal(n)[data["unit"]]
    data = data.assign(a=a, near=near, gap=1e6 * (near - a))
    data = data.assign(year=year, year2=year**2, c=year - 2005, c2=(year - 2005) ** 2)

    for names, equivalent in ((("a", "near"), ("a", "gap")), (("year", "year2"), ("c", "c2"))):
        raw = _quiet(fit, data, names, method)
        expected = _quiet(fit, data, equivalent, method)
        assert raw.att == pytest.approx(expected.att, rel=1e-6)
        assert raw.se == pytest.approx(expected.se, rel=1e-6)


@pytest.mark.parametrize("fit", [_callaway, _callaway_rcs, _triple, _triple_staggered])
@pytest.mark.parametrize("method", ALL)
def test_a_dropped_direction_is_reported(fit, method):
    """At 2e7 standard deviations the fits do drop a column, and the warning says so."""
    data = _panel(spread=1.7e9 / 2e7)
    with pytest.warns(UserWarning, match=RANK_WARNING):
        fit(data, "seen", method)


def test_lpdid_reports_a_truncated_direction():
    """At 7e6 standard deviations least squares keeps every column but truncates a direction."""
    data = _panel(spread=1.7e9 / 7e6).assign(one=1, twice=lambda d: 2.0 * d["seen"])

    def fit(action, cluster=None, covariates=("seen",)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = dd.LPDiD(reweight=True, rank_deficient_action=action, cluster=cluster).fit(
                data,
                outcome="y",
                unit="unit",
                time="time",
                treatment="on",
                covariates=list(covariates),
            )
        return result, [str(c.message) for c in caught if RANK_WARNING in str(c.message)]

    assert fit("warn")[1]
    assert fit("error")[1]  # "error" raises for a dropped column only
    assert not fit("silent")[1]

    # One cluster: no standard error, but the effect rests on the same fit.
    result, messages = fit("warn", cluster="one")
    assert np.isfinite(result.att)
    assert_nan_inference({k: getattr(result, k) for k in ("se", "t_stat", "p_value", "conf_int")})
    assert messages

    # A dropped column does not hide the truncation among the columns that were kept.
    assert fit("warn", covariates=("seen", "twice"))[1]


def test_lpdid_dropped_column_is_reported_once_by_the_fit():
    """``solve_ols`` reports a dropped column; the influence function adds nothing."""
    data = _panel().assign(copy=lambda d: 2.0 * d["near_zero"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = dd.LPDiD(reweight=True).fit(
            data,
            outcome="y",
            unit="unit",
            time="time",
            treatment="on",
            covariates=["near_zero", "copy"],
        )
    messages = [str(c.message) for c in caught]
    assert any("Rank-deficient design matrix" in m for m in messages)
    assert not any(RANK_WARNING in m for m in messages)
    assert result.se == pytest.approx(_lpdid(data, "near_zero", "").se, rel=1e-9)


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
