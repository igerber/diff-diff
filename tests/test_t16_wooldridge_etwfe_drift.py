"""Drift test for Tutorial 16 (``docs/tutorials/16_wooldridge_etwfe.ipynb``).

Re-fits the tutorial's simulated panel (constant true effect 2.0, seed 42) and,
when the canonical ``mpdta`` data is available, its real-data section, and
checks the numbers the prose quotes against the committed outputs.
"""

from __future__ import annotations

import io
import json
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, WooldridgeDiD, generate_staggered_data, load_mpdta
from tests._tutorial_drift import assert_quotes_in_rendered, notebook_calls

NB = "docs/tutorials/16_wooldridge_etwfe.ipynb"
TRUE_ATT = 2.0
DGP = dict(n_units=300, n_periods=10, treatment_effect=TRUE_ATT, dynamic_effects=False, seed=42)
FIT = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
MPDTA = dict(outcome="lemp", unit="countyreal", time="year", first_treat="first_treat")


@pytest.fixture(scope="module")
def data():
    return generate_staggered_data(**DGP)


@pytest.fixture(scope="module")
def results(data):
    return WooldridgeDiD().fit(data, **FIT)


@pytest.fixture(scope="module")
def results_never(data):
    return WooldridgeDiD(control_group="never_treated").fit(data, **FIT)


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


def test_overall_estimate_covers_truth(results):
    assert results.att == pytest.approx(1.982, abs=5e-4)
    assert results.conf_int[0] <= TRUE_ATT <= results.conf_int[1]
    assert_quotes_in_rendered(
        NB, ["The estimate is 1.98 with a 95% interval of [1.91, 2.05]"], surface="markdown"
    )


def test_placebo_cells(results_never):
    placebo = {k: v for k, v in results_never.group_time_effects.items() if k[1] < k[0]}
    assert len(placebo) == 12
    assert placebo[(7, 2)]["p_value"] == pytest.approx(0.018, abs=1e-3)
    assert all(v["att"] < 0 for (g, _), v in placebo.items() if g == 7)
    for cohort in (3, 5, 7):
        cells = {t for g, t in results_never.group_time_effects if g == cohort}
        assert set(range(10)) - cells == {cohort - 1}


def test_cohort_effects(results):
    results.aggregate("group")
    groups = results.to_dataframe(level="group")
    np.testing.assert_allclose(groups["att"].round(2), [2.01, 2.00, 1.91])


def test_poisson_recovers_the_effect_in_levels(data):
    count = data.assign(emp=np.exp(data["outcome"] / 4 + 3))
    treated = count["treated"] == 1
    untreated = np.exp((count["outcome"] - count["true_effect"]) / 4 + 3)
    truth = (count.loc[treated, "emp"] - untreated[treated]).mean()
    fit = WooldridgeDiD(method="poisson").fit(count, **{**FIT, "outcome": "emp"})
    assert truth == pytest.approx(223.1, abs=0.05)
    assert fit.att == pytest.approx(222.6, abs=0.05)
    assert fit.conf_int[0] <= truth <= fit.conf_int[1]
    assert_quotes_in_rendered(NB, ["222.6 with an interval of [203.5, 241.7]", "true 223.1"])


def test_logit_recovers_the_effect_in_probability(data):
    threshold = data.loc[data["period"] == 0, "outcome"].median()
    binary = data.assign(high=(data["outcome"] > threshold).astype(int))
    treated = binary["treated"] == 1
    untreated = ((binary["outcome"] - binary["true_effect"]) > threshold).astype(int)
    truth = (binary.loc[treated, "high"] - untreated[treated]).mean()
    fit = WooldridgeDiD(method="logit").fit(binary, **{**FIT, "outcome": "high"})
    assert truth == pytest.approx(0.231, abs=5e-4)
    assert fit.att == pytest.approx(0.246, abs=5e-4)
    assert fit.conf_int[0] <= truth <= fit.conf_int[1]


def test_matches_callaway_santanna_with_the_same_controls(results, results_never, data):
    callaway = CallawaySantAnna().fit(data, **FIT)
    assert results_never.att == pytest.approx(callaway.att, abs=5e-5)
    results_never.aggregate("event_study")
    universal = CallawaySantAnna(base_period="universal").fit(data, **FIT)
    cs = universal.aggregate("event_study").to_dataframe().set_index("event_time")["att"]
    etwfe = results_never.to_dataframe(level="event_study").set_index("event_time")["att"]
    both = pd.concat({"etwfe": etwfe, "cs": cs.loc[etwfe.index]}, axis=1)
    assert (both["etwfe"] - both["cs"]).abs().max() < 5e-5
    assert results.se / results_never.se == pytest.approx(0.70, abs=0.01)


def test_every_unit_eventually_treated():
    rng = np.random.default_rng(7)
    unit = np.repeat(np.arange(200), 9)
    time = np.tile(np.arange(1, 10), 200)
    cohort = np.where(unit < 70, 3, np.where(unit < 140, 5, 8))
    panel = pd.DataFrame(
        {
            "unit": unit,
            "time": time,
            "cohort": cohort,
            "y": rng.standard_normal(len(unit)) + 1.5 * (time >= cohort),
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = WooldridgeDiD(control_group="not_yet_treated").fit(
            panel, outcome="y", unit="unit", time="time", first_treat="cohort"
        )
    assert any("Dropped 400 of 1800 observations" in str(w.message) for w in caught)
    assert sorted(int(g) for g in fit.groups) == [3, 5]
    assert fit.att == pytest.approx(1.550, abs=5e-4)
    assert fit.conf_int[0] <= 1.5 <= fit.conf_int[1]


def test_mpdta(mpdta):
    fit = WooldridgeDiD().fit(mpdta, **MPDTA)
    assert fit.att == pytest.approx(-0.0477, abs=5e-5)
    assert fit.se == pytest.approx(0.0133, abs=5e-5)
    fit.aggregate("event_study")
    es = fit.to_dataframe(level="event_study").set_index("event_time")
    np.testing.assert_allclose(es.loc[[2, 3], "att"], [-0.1361, -0.1047], atol=5e-5)
    frame = mpdta.assign(state=mpdta["countyreal"] // 1000)
    by_state = WooldridgeDiD(cluster="state").fit(frame, **MPDTA)
    assert by_state.se == pytest.approx(0.0190, abs=5e-5)
    assert frame["state"].nunique() == 29
    poisson = WooldridgeDiD(method="poisson").fit(
        mpdta.assign(emp=np.exp(mpdta["lemp"])), **{**MPDTA, "outcome": "emp"}
    )
    assert poisson.att == pytest.approx(-28.9, abs=0.05)
    assert_quotes_in_rendered(
        NB, ["-0.048 (SE 0.013)", "from 0.013\nto 0.019", "[-0.087, -0.009] over 29 states"]
    )


def test_notebook_builds_the_same_data():
    # The numbers above are re-derived from the test's own panel; this keeps the
    # notebook's generator call in step with it.
    assert notebook_calls(NB, "generate_staggered_data") == [DGP]


def test_real_data_cells_skip_on_synthetic_fallback():
    # Without the canonical data the loader returns a marked synthetic panel; the
    # real-data cells must say so and fit nothing.
    import diff_diff.datasets as datasets_mod

    nb = json.loads((Path(__file__).resolve().parents[1] / NB).read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    start = next(i for i, c in enumerate(cells) if c.startswith("mpdta = load_mpdta()"))
    real = [c for c in cells[start:] if "mpdta" in c]
    assert len(real) == 4

    fallback = datasets_mod._construct_mpdta_data()
    fallback.attrs["source"] = "synthetic_fallback"
    estimator = MagicMock(side_effect=AssertionError("fitted on synthetic data"))
    namespace = {"load_mpdta": lambda: fallback.copy(), "WooldridgeDiD": estimator}
    out = io.StringIO()
    with redirect_stdout(out):
        for cell in real:
            exec(cell, namespace)
    assert "skipping the real-data fits" in out.getvalue()
    estimator.assert_not_called()
