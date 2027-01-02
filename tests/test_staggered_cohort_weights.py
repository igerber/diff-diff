"""The averages weight a cohort by all its units, not by those left in each cell (#1501)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, DMLDiD

KW = dict(outcome="y", unit="unit", time="time", first_treat="g")
LOSSES = ["rows", "outcomes", "covariates"]


def _panel(loss):
    """Cohorts 3, 4 and 6 with different effects; cohort 3 loses more observations."""
    rng = np.random.default_rng(3)
    n, periods = 160, 6
    unit, time = np.repeat(np.arange(n), periods), np.tile(np.arange(1, periods + 1), n)
    g = np.array([0, 3, 4, 6, 0, 3, 4, 3])[unit % 8]  # 40, 60, 40 and 20 units
    x = rng.normal(size=n)[unit]
    effect = np.select([g == 3, g == 4, g == 6], [1.0, 3.0, 2.0]) * (time >= g)
    y = rng.normal(size=n)[unit] + 0.3 * x * time + effect + rng.normal(size=unit.size, scale=0.5)
    df = pd.DataFrame(dict(unit=unit, time=time, g=g, y=y, x=x))
    lost = rng.random(len(df)) < np.where(g == 3, 0.3, 0.08)
    # Unit 1 (cohort 3) keeps one pre-treatment period: it enters no cell, but it
    # is a unit of the cohort.
    lost[unit == 1] = time[unit == 1] != 1
    if loss == "rows":
        return df[~lost]
    column = "y" if loss == "outcomes" else "x"
    return df.assign(**{column: df[column].where(~lost)})


def _fit(df, loss, cls=CallawaySantAnna, **params):
    covariates = ["x"] if loss == "covariates" or cls is DMLDiD else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(**params).fit(df, covariates=covariates, **KW)


def _by_hand(res, df):
    """The overall ATT and the event study from the cells and the cohort sizes."""
    used = df.dropna()
    size = used.groupby("g")["unit"].nunique()
    cells = pd.DataFrame(
        [(g, t - g, c["effect"], size[g]) for (g, t), c in res.group_time_effects.items()],
        columns=["g", "e", "att", "w"],
    ).dropna()
    post = cells[cells.e >= 0]
    study = {e: np.average(c.att, weights=c.w) for e, c in cells.groupby("e")}
    return np.average(post.att, weights=post.w), study


def _rows(res, level, **kw):
    table = res.aggregate(level, **kw).to_dataframe()
    return table.set_index(table.columns[0] if level == "group" else "event_time")[["att", "se"]]


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("base_period", ["varying", "universal"])
def test_weights_are_cohort_sizes(loss, base_period):
    df = _panel(loss)
    res = _fit(df, loss, base_period=base_period)
    counts = {c["n_treated"] for (g, _), c in res.group_time_effects.items() if g == 3}
    assert max(counts) < 60, "every cell of cohort 3 must miss units for this test to say anything"

    att, study = _by_hand(res, df)
    assert res.att == pytest.approx(att, abs=1e-12)
    rows = _rows(res, "event_study")["att"]
    assert set(rows.index) == set(study)
    for e, value in study.items():
        assert rows[e] == pytest.approx(value, abs=1e-12)


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("base_period", ["varying", "universal"])
def test_cluster_by_unit_changes_no_estimate(loss, base_period):
    df = _panel(loss)
    plain = _fit(df, loss, base_period=base_period)
    clustered = _fit(df, loss, base_period=base_period, cluster="unit")
    assert plain.att == pytest.approx(clustered.att, abs=1e-12)
    for level, kw in (("event_study", {}), ("event_study", {"balance_e": 1}), ("group", {})):
        pd.testing.assert_series_equal(
            _rows(plain, level, **kw)["att"], _rows(clustered, level, **kw)["att"], rtol=1e-12
        )


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("params", [dict(n_bootstrap=60, seed=1), dict(vcov_type="jackknife")])
def test_bootstrap_and_jackknife_use_the_same_weights(loss, params):
    """Draw for draw (and refit for refit) the two fits aggregate the same way."""
    df = _panel(loss)
    plain, clustered = _fit(df, loss, **params), _fit(df, loss, cluster="unit", **params)
    # The clustered bootstrap has the factor sqrt(H / (H - 1)); the jackknife has it on both.
    units = df.dropna()["unit"].nunique()
    factor = np.sqrt(units / (units - 1)) if "n_bootstrap" in params else 1.0
    assert np.isfinite(plain.se)
    assert (plain.att, plain.se * factor) == pytest.approx((clustered.att, clustered.se), rel=1e-9)
    expected = _rows(clustered, "event_study")
    actual = _rows(plain, "event_study").assign(se=lambda d: d["se"] * factor)
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-9)


@pytest.mark.parametrize("loss", LOSSES)
def test_dml_did_uses_the_same_weights(loss):
    df = _panel(loss)
    res = _fit(df, loss, cls=DMLDiD, n_folds=3, seed=0)
    att, study = _by_hand(res, df)
    assert res.att == pytest.approx(att, abs=1e-12)
    rows = _rows(res, "event_study")["att"]
    assert {e: rows[e] for e in study} == pytest.approx(study, abs=1e-12)
