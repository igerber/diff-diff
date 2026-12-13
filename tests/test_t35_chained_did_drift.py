"""Drift test for Tutorial 35 (``docs/tutorials/35_chained_did.ipynb``).

Rebuilds the tutorial's overlapping panel (true effects 3 and 7, deterministic)
and checks the numbers the prose quotes, and that they appear in the committed
outputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from diff_diff import ChainedDiD
from tests._tutorial_drift import assert_quotes_in_rendered

NB = "docs/tutorials/35_chained_did.ipynb"


def overlapping_panel():
    rows = []
    for cohort in (0, 2):
        for s, t in ((0, 1), (1, 2), (2, 3)):
            for j, slope in enumerate((-1.5, -0.5, 0.5, 1.5) * 5):
                for date in (s, t):
                    effect = {2: 3, 3: 7}.get(date, 0) if cohort else 0
                    y = j + (3 + slope) * date
                    if cohort:
                        y += 10 + 2 * (date >= 1) + effect
                    rows.append((f"{cohort}-{s}-{j}", date, cohort, y))
    return pd.DataFrame(rows, columns=["id", "date", "cohort", "outcome"])


@pytest.fixture(scope="module")
def panel():
    return overlapping_panel()


@pytest.fixture(scope="module")
def result(panel):
    return ChainedDiD().fit(panel, outcome="outcome", unit="id", time="date", first_treat="cohort")


def test_every_unit_is_observed_at_two_dates(panel):
    assert panel.groupby("id").size().eq(2).all()
    spans = panel.groupby("id").date.agg(["min", "max"])
    assert not ((spans["min"] <= 1) & (spans["max"] >= 3)).any()


def test_effects_pre_period_comparison_and_overall(result):
    cells = result.group_time_effects
    assert cells[2, 2]["effect"] == pytest.approx(3)
    assert cells[2, 3]["effect"] == pytest.approx(7)
    assert cells[2, 0]["effect"] == pytest.approx(-2)
    assert result.att == pytest.approx(5)
    np.testing.assert_allclose(result.get_aggregation_weights_df("simple").weight, [0.5, 0.5])
    event = result.aggregate("event_study")
    np.testing.assert_allclose(event.att[event.event_time >= 0], [3, 7])
    assert_quotes_in_rendered(
        NB,
        [
            "effects of 3 at date 2 and 7 at date 3",
            "value of -2",
            "here 0.5 each, so it is 5",
            "ATT                   5.0000",
        ],
    )


def test_missing_bridge_leaves_targets_unsupported(panel):
    broken = panel.copy()
    broken.loc[broken.date == 2, "outcome"] = np.nan
    result = ChainedDiD().fit(broken, "outcome", "id", "date", "cohort")
    assert np.isnan(result.att)
    for t in (2, 3):
        assert result.group_time_effects[2, t]["skip_reason"] == "unsupported_target"
    assert_quotes_in_rendered(NB, ['skip_reason="unsupported_target"', "unsupported_target"])
