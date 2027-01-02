"""Drift test for Tutorial 38 (``docs/tutorials/38_declared_units.ipynb``).

The notebook downloads public data that cannot be bundled, so there are two layers.

Without a network: the design settings, the numbers in the prose against the committed
outputs, and the data cell with faked downloads (failing, malformed, incomplete, revised).

With the real file, only when ``DIFF_DIFF_CLAIMS_DATA`` is set: every code cell runs again
and must print what is committed. ``try`` skips when the file is unreachable or revised;
``require`` fails instead (the weekly run of notebooks.yml, so that a dead link or a
revision is noticed).
"""

from __future__ import annotations

import io
import json
import os
import re
import urllib.request
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests._tutorial_drift import _read_notebook, notebook_markdown, notebook_output_text

NB = "docs/tutorials/38_declared_units.ipynb"
REAL_PANELS = (
    Path(__file__).resolve().parents[1] / "benchmarks/data/declared_units_real_panels.json"
)
MODE = os.environ.get("DIFF_DIFF_CLAIMS_DATA", "")

NAMED = "CA NY VT MA RI ME IA MN WI IL OH NC KY MD SC OK NV ID NM MT".split()
FIVE = "CA NY VT IA NC".split()


# --------------------------------------------------------------------------- #
# Running the notebook's own cells
# --------------------------------------------------------------------------- #
def code_cells():
    return [
        ("".join(cell["source"]), cell["outputs"])
        for cell in _read_notebook(NB)["cells"]
        if cell["cell_type"] == "code"
    ]


def printed(outputs):
    return "".join(
        "".join(out["text"]) for out in outputs if out.get("name") == "stdout" and "text" in out
    )


def run(source, namespace):
    """Run one cell and return what it prints."""
    pytest.importorskip("matplotlib").use("Agg", force=True)
    before = warnings.formatwarning
    stream = io.StringIO()
    try:
        with redirect_stdout(stream), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(compile(source, NB, "exec"), namespace)
    finally:
        warnings.formatwarning = before
    return stream.getvalue()


def cell_with(text):
    found = [source for source, _ in code_cells() if text in source]
    assert len(found) == 1, f"{len(found)} code cells contain {text!r}"
    return found[0]


class FakeResponse(io.BytesIO):
    pass


def load_with(monkeypatch, payload, source=None):
    """The namespace after the data cell, with ``payload`` (bytes or an error) as the download.

    ``source``: the data cell to run, by default the one of this notebook.
    """

    def fake(url, timeout):
        assert timeout > 0
        if isinstance(payload, Exception):
            raise payload
        return FakeResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    namespace: dict = {}
    text = run(source or cell_with("def download_claims"), namespace)
    return namespace, text


def as_file(panel):
    """A panel in the layout of the published file, with rows that must be left out."""
    rows = panel.rename_axis(index="c2", columns="st").stack().rename("c3").reset_index()
    rows["c2"] = rows["c2"].dt.strftime("%m/%d/%Y")
    extra = pd.DataFrame(
        {"c2": ["01/06/1990", "04/04/2020"], "st": ["PR", "CA"], "c3": [100, 900_000]}
    )
    return pd.concat([rows, extra]).to_csv(index=False).encode()


@pytest.fixture
def simulated(monkeypatch):
    return load_with(monkeypatch, OSError("no network"))


# --------------------------------------------------------------------------- #
# The data cell
# --------------------------------------------------------------------------- #
def test_failed_download_gives_a_marked_simulated_panel(simulated):
    namespace, text = simulated
    assert "Source: SIMULATED" in text
    claims = namespace["claims"]
    assert claims.shape == (1565, 50)
    assert claims.index.equals(namespace["SATURDAYS"])
    assert list(claims.columns) == namespace["STATES"]
    assert (claims > 0).all(axis=None)


@pytest.mark.parametrize(
    "problem", ["malformed", "missing week", "zero", "fraction", "missing state"]
)
def test_unusable_file_gives_the_simulated_panel(monkeypatch, simulated, problem):
    panel = simulated[0]["claims"].copy()
    if problem == "missing week":
        panel = panel.drop(panel.index[700])
    elif problem == "zero":
        panel.iloc[3, 4] = 0
    elif problem == "fraction":
        panel = panel + 0.25
    elif problem == "missing state":
        panel = panel.drop(columns="WY")
    payload = b"<html>moved</html>" if problem == "malformed" else as_file(panel)
    _, text = load_with(monkeypatch, payload)
    assert "Source: SIMULATED" in text


def test_revised_file_is_used_and_announced(monkeypatch, simulated):
    panel = simulated[0]["claims"] + 1
    namespace, text = load_with(monkeypatch, as_file(panel))
    np.testing.assert_array_equal(namespace["claims"], panel)
    assert "REVISED" in text and "SIMULATED" not in text


def test_slow_download_is_given_up(monkeypatch, simulated):
    namespace, _ = simulated
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: FakeResponse(b"x" * 10))
    namespace["urlopen"] = urllib.request.urlopen
    with pytest.raises(TimeoutError, match="took longer"):
        namespace["download_claims"](limit_seconds=-1)


def test_simulated_panel_runs_through_diagnosis_planning_and_lock(simulated):
    namespace, _ = simulated
    for text in ("def long_panel", "def growth", "MUST_HAVE = ", "def diagnose("):
        run(cell_with(text), namespace)
    result = namespace["result"]
    assert result.size_controlled == {"did": True, "cs": True}
    assert namespace["named"] == NAMED
    planned = run(cell_with("can_plan = "), namespace)
    assert namespace["can_plan"] and "nothing is planned" not in planned
    assert "size check passed" in run(cell_with("lock_text = "), namespace)


def test_planning_cell_without_an_event_study():
    class NoEventStudy:
        size_controlled = {"cs": True}
        event_study_results: dict = {}

    printed_line = run(cell_with("can_plan = "), {"result": NoEventStudy()})
    assert "has no event study" in printed_line and "nothing is planned with it" in printed_line


def test_failed_lock_is_repeated_at_the_final_fit(simulated):
    namespace, _ = simulated
    for text in ("def long_panel", "def growth", "MUST_HAVE = "):
        run(cell_with(text), namespace)
    # A drift of the named states alone: the diagnosis then fails.
    drift = 0.025 * np.arange(len(namespace["log_claims"]))
    for state in namespace["named"]:
        namespace["log_claims"][state] += drift
    launch, n_history = namespace["launch"], namespace["N_HISTORY"]
    namespace["history"] = namespace["long_panel"](launch - n_history, launch)
    run(cell_with("def diagnose("), namespace)
    assert not namespace["result"].size_controlled["cs"]
    assert "nothing is planned with it" in run(cell_with("can_plan = "), namespace)
    assert "do not use this design" in run(cell_with("lock_text = "), namespace)
    assert "did not pass its size check" in run(cell_with("TRUE_EFFECT = "), namespace)


def test_replay_refuses_a_comparison_without_a_valid_test(simulated):
    namespace, _ = simulated
    for text in ("def long_panel", "def growth"):
        run(cell_with(text), namespace)
    # A stretch of constant claims in every state, away from the launch of the parity check.
    namespace["log_claims"].iloc[200:260] = 5.0
    with pytest.raises(ValueError, match="without a valid test"):
        run(cell_with("def two_by_two"), namespace)


# --------------------------------------------------------------------------- #
# Settings and prose
# --------------------------------------------------------------------------- #
def test_settings():
    code = "\n".join(source for source, _ in code_cells())
    for setting in (
        "N_HISTORY, N_BASELINE, N_CAMPAIGN = 104, 12, 4",
        "SEED = 38",
        'pd.Timestamp("2019-03-01")',
        'MUST_HAVE = ["CA", "NY"]',
        "cohort_periods=[N_HISTORY - N_CAMPAIGN + 1]",
        "power=0.8",
        "n_simulations=200",
        '"did": DifferenceInDifferences(cluster="state")',
        '"cs": CallawaySantAnna(base_period="universal")',
        'did_corrected=DifferenceInDifferences(cluster="state", vcov_type="hc2_bm")',
        'HonestDiD(method="relative_magnitude")',
        "M_grid=[0, 0.5, 1], effect_size=0.2",
        "TRUE_EFFECT = 0.20",
    ):
        assert setting in code, setting


def test_committed_outputs_come_from_the_published_data():
    output = notebook_output_text(NB)
    assert "Source: U.S. Department of Labor, ETA 539\n" in output
    assert "SIMULATED" not in output and "REVISED" not in output
    assert "/ipykernel_" not in output
    assert "Five states: " + " ".join(FIVE) in output
    drawn = re.findall(r"^([A-Z]{2})  (?:must-have|drawn at random)", output, flags=re.M)
    assert drawn == NAMED


# What the prose says, and the committed output line it comes from.
QUOTES = [
    ("**+18.4** log", r"'Lift' in March 2019 without any campaign: \+18\.4 "),
    ("**5.3%** of the\n  comparisons", r"at random +-?0\.0 +5\.3\n"),
    ("no visible harm (**5.4%**)", r"two largest \+ random +-?0\.0 +5\.4\n"),
    ("lift of **+4.8**", r"\nweak growth +4\.8 +33\.2\n"),
    ("**33.2%** of the weeks", r"\nweak growth +4\.8 +33\.2\n"),
    ("still gives **16.2%**", r"half weak growth +2\.6 +16\.2\n"),
    ("shows **-0.8**", r"Same comparison in March 2019, no campaign: -0\.8 "),
    ("**3.4%** for `did`\n  and **4.5%** for `cs`", r"did +3\.4% +89 .*\ncs +4\.5% +89 "),
    ("at 89 pretend launch dates", r"did +3\.4% +89 "),
    ("limit is therefore loose, 23.1%", r"did +3\.4% +89 +5\.562 +23\.1% +yes"),
    ("**4.0%** and **3.5%**, below the limit of 8.0%", r"did +4\.0% +200 +0 +8\.0% +yes\ncs +3\.5% "),
    ("**0.207** for `did` and **0.179** for `cs`", r"yes +0\.2069\ncs .* 0\.1791"),
    ("Our states are **0.36** above", r"periods 93 to 104 +0\.3585"),
    ("were **0.26** above them before", r"periods 1 to 92 +0\.2633"),
    ("move by about **-0.10**", r"move by about -0\.09515"),
    ("**64.0%** of the time", r"did +placebo dates 64\.0% .* FAILS"),
    ("`cs`\n**34.8%**", r"cs +placebo dates 34\.8% .* FAILS"),
    ("**7.9%** with one week tested", r"\n +1 +0\.079 "),
    ("**31.5%** with all eleven", r"\n +11 +0\.315 "),
    ("**0.179** (`M = 0`) to **0.414** (`M = 0.5`) and\n**0.731**", r"0\.0 .*0\.179 +0\.854\n0\.5 .*0\.414 +0\.079\n1\.0 .*0\.731 +0\.000"),
    ("found at 85% of the past dates", r"0\.0 .*0\.179 +0\.854"),
    ("at 8% with `M = 0.5`", r"0\.5 .*0\.414 +0\.079"),
    ("estimate is **0.160**, with an interval from **0.039** to **0.282**", r"Estimate 0\.160, 95% interval 0\.039 to 0\.282"),
    ("the MDE was 0.179", r"size check passed, MDE 0\.179 "),
    ("**-0.040** with p = **0.522**", r"No campaign: estimate -0\.040, .* p = 0\.522"),
    ("`did` finds a false effect\n**10.5%**", r"did .*random units 10\.5% .*FAILS"),
    ("`cs` **13.5%**", r"cs .*random units 13\.5% .*FAILS"),
    ("the MDE is **0.425**", r"did_corrected .*passes, MDE 0\.425"),
    ("in 33.2% of the weeks without a campaign. At random it was 5.3%", r"\nweak growth +4\.8 +33\.2\n"),
]  # fmt: skip


@pytest.mark.parametrize("quote, output", QUOTES, ids=[q[:40] for q, _ in QUOTES])
def test_prose_matches_the_committed_output(quote, output):
    assert quote in notebook_markdown(NB)
    assert re.search(output, notebook_output_text(NB))


def test_percentages_derived_from_log_points():
    prose = notebook_markdown(NB)
    for text, log_points in (
        ("log points (100 times the difference in logs), about 20%", 0.184),
        ("**0.20 in logs** (about\n22%)", 0.20),
        ("0.20 means about 22% more", 0.20),
        ("about 23% and 20%", 0.207),
        ("from 4% to 33% more", 0.282),
    ):
        assert text in prose, text
        assert f"{100 * np.expm1(log_points):.0f}%" in text


def test_iowa_figures_match_the_published_replay():
    prose = notebook_markdown(NB)
    if not REAL_PANELS.exists():
        pytest.skip("benchmarks/ is not available in this environment")
    cells = json.loads(REAL_PANELS.read_text())["cells"]
    for row, rule in (
        ("at random", "random"),
        ("half for weak growth", "halfgrowth"),
        ("all for weak growth", "lowgrowth"),
        ("all for strong growth", "highgrowth"),
    ):
        cell = cells[f"iowa_sales_{rule}_K20"]
        lift = 100 * cell["mean_estimate"]["mean"]
        effects = 100 * cell["false_effects"]["mean"]
        assert f"| {row} | {lift:+.1f} | {effects:.0f}% |" in prose
    weak = cells["iowa_sales_lowgrowth_K20"]
    assert f"{100 * weak['passes']['mean']:.0f}% of the lists named entirely for weak" in prose
    assert "about half of those that passed" in prose
    assert 0.45 < weak["false_effects_when_passing"]["mean"] < 0.55


# --------------------------------------------------------------------------- #
# The published data
# --------------------------------------------------------------------------- #
def published_claims(mode, source=None):
    """The namespace after the data cell on the real file, or a skip / failure by ``mode``."""
    namespace: dict = {}
    text = run(source or cell_with("def download_claims"), namespace)
    if "SIMULATED" in text or "REVISED" in text:
        reason = (
            f"the published claims cannot confirm the tutorial's numbers: {text.splitlines()[0]}"
        )
        if mode == "require":
            pytest.fail(reason)
        pytest.skip(reason)
    return namespace, text


@pytest.mark.parametrize("payload", ["offline", "revised"])
def test_modes_skip_or_fail(monkeypatch, simulated, payload):
    content = OSError("no network")
    if payload == "revised":
        content = as_file(simulated[0]["claims"] + 1)
    load_with(monkeypatch, content)  # leaves the faked download in place
    with pytest.raises(pytest.skip.Exception, match="cannot confirm"):
        published_claims("try")
    with pytest.raises(pytest.fail.Exception, match="cannot confirm"):
        published_claims("require")


@pytest.mark.skipif(MODE not in ("try", "require"), reason="DIFF_DIFF_CLAIMS_DATA is not set")
def test_every_cell_prints_what_is_committed():
    namespace, text = published_claims(MODE)
    for source, outputs in code_cells():
        now = text if "def download_claims" in source else run(source, namespace)
        # The digest and version inside the lock file follow the library version.
        if "lock_text = " in source:
            now, committed = now.splitlines()[0], printed(outputs).splitlines()[0]
        else:
            committed = printed(outputs)
        assert now == committed
