"""Drift test for Tutorial 37 (``docs/tutorials/37_twfe_weights.ipynb``).

Re-fits both simulated panels and, from the canonical ``mpdta`` data when the
file is available, the real-data section. Checks the numbers the prose quotes and
the claims it makes about them.
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    CallawaySantAnna,
    SurveyDesign,
    TwoWayFixedEffects,
    attgt_weights,
    decompose_twfe_weights,
    generate_staggered_data,
    load_mpdta,
)
from tests._tutorial_drift import _read_notebook, assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/37_twfe_weights.ipynb"
TREATMENT_EFFECT = 2.0
DESIGN = dict(
    n_units=400,
    n_periods=10,
    cohort_periods=[3, 6],
    never_treated_frac=0.1,
    treatment_effect=TREATMENT_EFFECT,
    unit_fe_sd=2.0,
    noise_sd=0.5,
    seed=37,
)
GROWING = dict(DESIGN, dynamic_effects=True, effect_growth=0.5)
CONSTANT = dict(DESIGN, dynamic_effects=False)
SETTINGS = dict(control_group="never_treated", base_period="universal")
FIT = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
MPDTA = dict(outcome="lemp", unit="countyreal", time="year", first_treat="first_treat")
KINDS = ("twfe", "overall", "simple")


@pytest.fixture(scope="module")
def growing():
    return generate_staggered_data(**GROWING)


@pytest.fixture(scope="module")
def cs(growing):
    return CallawaySantAnna(**SETTINGS).fit(growing, **FIT)


@pytest.fixture(scope="module")
def cs_constant():
    return CallawaySantAnna(**SETTINGS).fit(generate_staggered_data(**CONSTANT), **FIT)


@pytest.fixture(scope="module")
def true_effects(growing):
    treated = growing[growing["treated"] == 1]
    return treated.groupby(["first_treat", "period"])["true_effect"].mean()


@pytest.fixture(scope="module")
def mpdta(tmp_path_factory):
    # Feed the committed canonical CSV (its digest is the loader's pin) through the
    # loader, so the real-data checks run offline too.
    import diff_diff.datasets as datasets_mod

    fixture = Path(__file__).resolve().parents[1] / "benchmarks/data/real/mpdta.csv"
    if not fixture.exists():
        pytest.skip("benchmarks/data/real/mpdta.csv not available")
    response = MagicMock()
    response.__enter__ = lambda self: self
    response.__exit__ = lambda self, *a: False
    response.read.return_value = fixture.read_bytes()
    with (
        patch.object(datasets_mod, "_CACHE_DIR", tmp_path_factory.mktemp("cache")),
        patch("diff_diff.datasets.urlopen", return_value=response),
    ):
        frame = load_mpdta(force_download=True)
    assert frame.attrs["source"] == "callaway_santanna_mpdta"
    return frame


def _post(results, kind):
    table = attgt_weights(results, type=kind).to_dataframe()
    return table[table["post"] == 1]


def _split(results):
    table = attgt_weights(results, type="twfe").to_dataframe()
    return (table["weight"] * table["att"]).groupby(table["post"]).sum()


def _on_true_effects(results, kind, true_effects):
    table = _post(results, kind)
    truth = [true_effects[cell] for cell in zip(table["group"], table["time"])]
    return float(table["weight"] @ np.array(truth))


def test_notebook_builds_the_same_panels_and_fits():
    assert notebook_calls(NB, "generate_staggered_data") == [GROWING, CONSTANT]
    assert notebook_calls(NB, "CallawaySantAnna") == [SETTINGS]


def test_twfe_weights_of_the_early_cohort_turn_negative(cs):
    table = _post(cs, "twfe").set_index(["group", "time"])["weight"]
    negative = table[table < 0]
    assert list(negative.index) == [(3, 6), (3, 7), (3, 8), (3, 9)]
    np.testing.assert_allclose(negative, -0.073, atol=5e-4)
    np.testing.assert_allclose(table.loc[[(3, 3), (3, 4), (3, 5)]], 0.249, atol=5e-4)
    assert table.sum() == pytest.approx(1.0)
    # "the largest effects in the data", as estimated
    effects = _post(cs, "twfe").set_index(["group", "time"])["att"]
    assert set(effects.nlargest(4).index) == set(negative.index)
    assert_quotes_in_rendered(
        NB,
        ["weight of 0.249 in each of its first three", "**-0.073 in each of the last four**"],
        surface="markdown",
    )


def test_targets_have_ordinary_weights(cs):
    for kind in ("overall", "simple"):
        weights = _post(cs, kind)["weight"]
        assert (weights > 0).all()
        assert weights.sum() == pytest.approx(1.0)


def test_estimates_against_the_truth(cs, true_effects):
    estimate = {k: attgt_weights(cs, type=k).implied_att for k in KINDS}
    truth = {k: _on_true_effects(cs, k, true_effects) for k in KINDS}
    assert estimate["twfe"] == pytest.approx(2.277, abs=5e-4)
    assert estimate["overall"] == pytest.approx(4.295, abs=1e-3)
    assert estimate["simple"] == pytest.approx(4.524, abs=5e-4)
    assert truth["twfe"] == pytest.approx(2.245, abs=1e-3)
    assert truth["overall"] == pytest.approx(4.308, abs=1e-3)
    assert truth["simple"] == pytest.approx(4.507, abs=1e-3)
    assert_quotes_in_rendered(
        NB,
        [
            "4.29 against 4.31, and 4.52 against 4.51",
            "The TWFE estimate is 2.28",
            "to the *true* effects, which are zero before\nadoption, gives 2.25",
        ],
        surface="markdown",
    )


def test_twfe_lies_below_every_interval(cs, true_effects):
    twfe = attgt_weights(cs, type="twfe").implied_att
    assert cs.att == pytest.approx(attgt_weights(cs, type="simple").implied_att)
    lower, upper = cs.conf_int
    assert twfe < lower <= _on_true_effects(cs, "simple", true_effects) <= upper
    cohorts = cs.aggregate("group").to_dataframe().set_index("label")
    for cohort, row in cohorts.iterrows():
        truth = true_effects[cohort].mean()
        assert twfe < row["conf_int_lower"] <= truth <= row["conf_int_upper"]
    assert_quotes_in_rendered(
        NB,
        [
            "cohort 3 5.09            4.89            5.29   5.00          True        False",
            "cohort 6 3.36            3.20            3.53   3.50          True        False",
            "simple 4.52            4.35            4.70   4.51          True        False",
        ],
        surface="output",
    )


def test_constant_effect_has_the_same_weights_and_no_harm(cs, cs_constant):
    ours, constant = (attgt_weights(r, type="twfe") for r in (cs, cs_constant))
    np.testing.assert_allclose(
        constant.to_dataframe()["weight"], ours.to_dataframe()["weight"], rtol=0, atol=1e-12
    )
    assert constant.n_negative_post == ours.n_negative_post == 4
    assert constant.implied_att == pytest.approx(2.03, abs=5e-3)
    assert_quotes_in_rendered(NB, ["now 2.03, close to the true 2.0"], surface="markdown")
    assert_quotes_in_rendered(
        NB, ["TWFE weights equal to those in the first panel: True"], surface="output"
    )


def test_decomposition(growing, cs):
    parts = decompose_twfe_weights(growing, **FIT)
    assert parts.pre_period_contribution == pytest.approx(-0.092, abs=5e-4)
    assert parts.post_only == pytest.approx(2.369, abs=1e-3)
    assert parts.estimate == pytest.approx(
        parts.post_only + parts.pre_period_contribution + parts.remainder
    )
    implied = attgt_weights(cs, type="twfe")
    assert implied.implied_att == pytest.approx(parts.estimate, abs=1e-10)

    # Same weights; effects shifted by a constant within each cohort
    keys = ["group", "time"]
    both = implied.to_dataframe().merge(parts.to_dataframe(), on=keys, suffixes=("", "_first"))
    assert len(both) == 20
    np.testing.assert_allclose(both["weight"], both["weight_first"], atol=1e-10)
    shift = (both["att"] - both["att_first"]).groupby(both["group"])
    assert shift.std().max() < 1e-10
    assert shift.mean().abs().min() > 0.01
    split = _split(cs)
    assert split[1] == pytest.approx(2.293, abs=5e-4)
    assert split[0] == pytest.approx(-0.016, abs=5e-4)
    assert split.sum() == pytest.approx(parts.estimate)
    assert_quotes_in_rendered(
        NB, ["contribute -0.016 in one and -0.092 in the\nother"], surface="markdown"
    )


def _twfe(data):
    return decompose_twfe_weights(data, **FIT).estimate


def test_dropped_cohorts_are_left_out_of_the_identity(growing):
    # Treated from the first observed period
    panel = generate_staggered_data(**{**GROWING, "cohort_periods": [1, 3, 6]})
    panel = panel[panel["period"] >= 1]
    fit = CallawaySantAnna(**SETTINGS).fit(panel, **FIT)
    with pytest.warns(UserWarning, match=r"cohort\(s\) \[1\].*were dropped"):
        implied = attgt_weights(fit, type="twfe").implied_att
    assert implied == pytest.approx(_twfe(panel[panel["first_treat"] != 1]), abs=1e-10)
    full = TwoWayFixedEffects().decompose(panel, **FIT).twfe_estimate
    assert abs(implied - full) > 1

    # Within the anticipation window of the first period
    fit = CallawaySantAnna(**SETTINGS, anticipation=3).fit(growing, **FIT)
    with pytest.warns(UserWarning, match=r"cohort\(s\) \[3\].*were dropped"):
        implied = attgt_weights(fit, type="twfe").implied_att
    assert implied == pytest.approx(_twfe(growing[growing["first_treat"] != 3]), abs=1e-10)
    assert abs(implied - _twfe(growing)) > 1


def test_the_warning_names_the_cohort_to_leave_out(growing):
    # The window is in units of the time labels: with a panel every second year,
    # anticipation=3 keeps the first cohort and anticipation=6 drops it.
    panel = growing.assign(
        period=2000 + 2 * growing["period"],
        first_treat=np.where(growing["first_treat"] > 0, 2000 + 2 * growing["first_treat"], 0),
    )
    kept = CallawaySantAnna(**SETTINGS, anticipation=3).fit(panel, **FIT)
    assert attgt_weights(kept, type="twfe").implied_att == pytest.approx(_twfe(panel), abs=1e-10)
    dropped = CallawaySantAnna(**SETTINGS, anticipation=6).fit(panel, **FIT)
    with pytest.warns(UserWarning, match=r"cohort\(s\) \[2006\].*were dropped"):
        implied = attgt_weights(dropped, type="twfe").implied_att
    assert implied == pytest.approx(_twfe(panel[panel["first_treat"] != 2006]), abs=1e-10)


def test_pre_trend_moves_twfe_but_not_the_targets():
    # Same effect everywhere, but one cohort is off trend in the first period.
    panel = generate_staggered_data(**{**GROWING, "dynamic_effects": False})
    shifted = panel.copy()
    shifted.loc[(shifted["first_treat"] == 3) & (shifted["period"] == 0), "outcome"] += 5
    before, after = (
        {k: attgt_weights(fit, type=k).implied_att for k in KINDS}
        for fit in (CallawaySantAnna(**SETTINGS).fit(p, **FIT) for p in (panel, shifted))
    )
    assert after["simple"] == pytest.approx(before["simple"], abs=1e-10)
    assert after["overall"] == pytest.approx(before["overall"], abs=1e-10)
    assert before["twfe"] - after["twfe"] > 0.5


def test_cohort_outside_the_observed_periods_raises(growing):
    for panel in (growing[growing["period"] >= 4], growing[growing["period"] != 6]):
        fit = CallawaySantAnna(**SETTINGS).fit(panel, **FIT)
        with pytest.raises(ValueError, match="not one of the observed time periods"):
            attgt_weights(fit, type="twfe")


def test_weighted_fit_matches_the_weighted_regression(growing):
    panel = growing.assign(w=np.where(growing["first_treat"] == 3, 4.0, 1.0))
    fit = CallawaySantAnna(**SETTINGS).fit(
        panel, survey_design=SurveyDesign(weights="w", weight_type="pweight"), **FIT
    )
    implied = attgt_weights(fit, type="twfe").implied_att
    weighted = decompose_twfe_weights(panel, weights="w", **FIT).estimate
    assert implied == pytest.approx(weighted, abs=1e-10)
    assert abs(implied - _twfe(panel)) > 0.1


def test_mpdta(mpdta):
    counties = mpdta.groupby("first_treat")["countyreal"].nunique()
    assert counties[0] == 309 and counties.sum() == 500
    fit = CallawaySantAnna(**SETTINGS).fit(mpdta, **MPDTA)
    estimate = {k: attgt_weights(fit, type=k).implied_att for k in KINDS}
    assert estimate["twfe"] == pytest.approx(-0.0365, abs=5e-5)
    assert estimate["overall"] == pytest.approx(-0.0310, abs=5e-5)
    assert estimate["simple"] == pytest.approx(-0.0400, abs=5e-5)
    assert estimate["simple"] < estimate["twfe"] < estimate["overall"]
    split = _split(fit)
    assert split.sum() == pytest.approx(estimate["twfe"])
    assert split[1] == pytest.approx(-0.0276, abs=5e-5)
    assert split[0] == pytest.approx(-0.0089, abs=5e-5)
    assert abs(split[1]) < min(abs(estimate["overall"]), abs(estimate["simple"]))

    cells = attgt_weights(fit, type="twfe").to_dataframe().query("post == 0")
    before = (cells["weight"] * cells["att"]).groupby(cells["group"]).sum()
    assert before[2007] / before.sum() > 0.95

    table = _post(fit, "twfe").set_index(["group", "time"])["weight"]
    assert list(table[table < 0].index) == [(2004, 2007)]
    assert table[(2004, 2007)] == pytest.approx(-0.011, abs=5e-4)
    assert_quotes_in_rendered(
        NB,
        [
            "309 of 500 counties",
            "-0.011 on the 2004 cohort in 2007",
            "-0.0365 for TWFE, against -0.0310 and -0.0400",
            "nearly all of it from the 2007 cohort",
            "About a quarter of its estimate, -0.0089",
            "post-treatment cells alone give -0.0276",
        ],
        surface="markdown",
    )


def test_real_data_cells_on_mpdta(mpdta, monkeypatch):
    # Run the notebook's own code on the offline panel and compare what it prints.
    monkeypatch.setattr("diff_diff.load_mpdta", lambda *args, **kwargs: mpdta.copy())
    nb = _read_notebook(NB)
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    namespace = {}
    compared = 0
    for cell in cells:
        source = "".join(cell["source"])
        if "plot_twfe_weights(" in source:
            continue
        out = io.StringIO()
        with redirect_stdout(out):
            exec(source, namespace)
        if "mpdta" in source and out.getvalue():
            committed = "".join("".join(o.get("text", "")) for o in cell["outputs"])
            assert out.getvalue().split() == committed.split()
            compared += 1
    assert compared == 2

    split = namespace["split_twfe"](namespace["cs_mpdta"], mpdta, namespace["mpdta_columns"])
    row = split.loc["from the last period before adoption"]
    assert row["post-treatment"] == pytest.approx(-0.0276, abs=5e-5)
    assert row["pre-treatment"] == pytest.approx(-0.0089, abs=5e-5)
    assert row["TWFE estimate"] == pytest.approx(-0.0365, abs=5e-5)


def test_real_data_cells_skip_on_synthetic_fallback():
    # Without the canonical data the loader returns a marked synthetic panel; the
    # real-data cells must say so and fit nothing.
    nb = _read_notebook(NB)
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    start = next(i for i, c in enumerate(cells) if c.startswith("mpdta = load_mpdta()"))
    real = cells[start:]
    assert len(real) == 2

    fallback = pd.DataFrame({"countyreal": [1], "year": [2003]})
    fallback.attrs["source"] = "synthetic_fallback"
    fit = MagicMock(side_effect=AssertionError("fitted on synthetic data"))
    namespace = {
        "load_mpdta": lambda: fallback.copy(),
        "fit_group_time_effects": fit,
        "attgt_weights": fit,
        "split_twfe": fit,
        "KINDS": list(KINDS),
    }
    out = io.StringIO()
    with redirect_stdout(out):
        for cell in real:
            exec(cell, namespace)
    assert "skipping the real-data fits" in out.getvalue()
    fit.assert_not_called()
