"""Drift test for docs/tutorials/36_project_ledger.ipynb.

Rebuilds the tutorial's data with the notebook's own generator call, re-fits the
five specifications its scripts run, and checks the numbers and counts the
rendered notebook quotes. Also checks that no output shows a local path.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, ImputationDiD, SunAbraham, generate_staggered_data
from tests._tutorial_drift import (
    _read_notebook,
    assert_quotes_in_rendered,
    notebook_calls,
    notebook_output_text,
)

NB = "docs/tutorials/36_project_ledger.ipynb"
TRUE_ATT = 2.0
DGP: dict = dict(
    n_units=200,
    n_periods=8,
    cohort_periods=[3, 5],
    never_treated_frac=0.3,
    treatment_effect=TRUE_ATT,
    dynamic_effects=False,
    effect_growth=0.0,
    seed=36,
)
FIT = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
# Each script's estimator calls, as the notebook writes them.
CALLS = {
    "explore.py": ["dd.CallawaySantAnna()", "dd.ImputationDiD()"],
    "robustness.py": [
        'dd.CallawaySantAnna(control_group="not_yet_treated")',
        "dd.SunAbraham()",
    ],
    "report.py": ["dd.CallawaySantAnna()"],
}


@pytest.fixture(scope="module")
def fits(tmp_path_factory):
    # The scripts read the panel back from a CSV, so do the same.
    path = Path(tmp_path_factory.mktemp("t36")) / "panel.csv"
    generate_staggered_data(**DGP).to_csv(path, index=False)
    data = pd.read_csv(path)
    return {
        "cs": CallawaySantAnna().fit(data, **FIT),
        "bjs": ImputationDiD().fit(data, **FIT),
        "cs_nyt": CallawaySantAnna(control_group="not_yet_treated").fit(data, **FIT),
        "sa": SunAbraham().fit(data, **FIT),
    }


def _scripts():
    """The SCRIPTS dict the notebook writes into the project folder."""
    for cell in _read_notebook(NB)["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "SCRIPTS" for target in node.targets
            ):
                return ast.literal_eval(node.value)
    raise AssertionError("the notebook no longer defines SCRIPTS")


def test_data_call_matches():
    assert notebook_calls(NB, "generate_staggered_data") == [DGP]


def test_scripts_fit_the_specifications_the_test_refits():
    scripts = _scripts()
    assert sorted(scripts) == sorted(CALLS)
    for name, calls in CALLS.items():
        found = [call for call in calls if f"{call}.fit(data, **columns)" in scripts[name]]
        assert found == calls, (name, scripts[name])
    total = sum(script.count(".fit(") for script in scripts.values())
    assert total == 5


def test_quoted_estimates(fits):
    cs, bjs, cs_nyt, sa = fits["cs"], fits["bjs"], fits["cs_nyt"], fits["sa"]
    low, high = cs.conf_int
    assert_quotes_in_rendered(
        NB,
        [
            f"explore.py: Callaway-Sant'Anna {cs.att:.3f}, imputation {bjs.att:.3f}",
            f"robustness.py: not yet treated {cs_nyt.att:.3f}, Sun-Abraham {sa.att:.3f}",
            f"report.py: ATT = {cs.att:.2f} (95% CI {low:.2f} to {high:.2f})",
        ],
        surface="output",
    )


def test_every_interval_covers_the_truth(fits):
    # The prose says so, and the table's covers_truth column shows it.
    for result in fits.values():
        low, high = result.conf_int
        assert low <= TRUE_ATT <= high
        assert abs(result.att - TRUE_ATT) < 0.05
    assert notebook_output_text(NB).count("True") == 5
    assert "False" not in notebook_output_text(NB)


def test_ledger_counts_and_checks():
    assert_quotes_in_rendered(
        NB,
        [
            "entries recorded:  5",
            "processes:         3 (0 not closed)",
            "scripts:           explore.py, report.py, robustness.py",
            "labels:            checker, explorer, writer",
            "chain:             intact",
            "before: None",
            "edited: <report.py's file>, line 2: contents changed",
            "restored: None",
            "stderr: diff-diff: recording fits in <project> (off: DIFF_DIFF_LEDGER=off)",
            "('checker', 'not_yet_treated')",
        ],
        surface="output",
    )
    # The run with DIFF_DIFF_LEDGER=off leaves the count at five.
    outputs = []
    for cell in _read_notebook(NB)["cells"]:
        if cell["cell_type"] == "code" and 'DIFF_DIFF_LEDGER="off"' in "".join(cell["source"]):
            outputs = [out for out in cell["outputs"] if out.get("output_type") == "execute_result"]
    shown = ["".join(out["data"]["text/plain"]) for out in outputs]
    assert shown == ["5"]


def test_outputs_show_no_local_path():
    text = notebook_output_text(NB)
    for marker in ("/Users", "/home", "/tmp", "/private", "/var/folders", "C:\\"):
        assert marker not in text, marker
    assert ".jsonl" not in text  # record file names hold a time and a random id
    nb = json.dumps(_read_notebook(NB)["metadata"])
    assert "/Users" not in nb
