"""Drift test for Tutorial 40 (``docs/tutorials/40_choosing_markets.ipynb``).

Built like the test of Tutorial 38, which downloads the same public file. Without a
network: settings, the numbers in the prose against the committed outputs and the
published study, and the notebook's own functions on a simulated panel. With the real
file, when ``DIFF_DIFF_CLAIMS_DATA`` is ``try`` or ``require``: every code cell runs again
and must print what is committed.
"""

from __future__ import annotations

import ast
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diff_diff import TwoWayFixedEffects, diagnose_design
from tests import test_t38_declared_units_drift as t38
from tests._tutorial_drift import _read_notebook, notebook_markdown, notebook_output_text
from tests.test_t38_declared_units_drift import MODE, printed, run

NB = "docs/tutorials/40_choosing_markets.ipynb"
STUDY = Path(__file__).resolve().parents[1] / "benchmarks/data/market_search_comparison.json"
SIZES = (5, 10, 20)


def code_cells():
    return [
        ("".join(cell["source"]), cell["outputs"])
        for cell in _read_notebook(NB)["cells"]
        if cell["cell_type"] == "code"
    ]


def cell_with(text):
    found = [source for source, _ in code_cells() if text in source]
    assert len(found) == 1, f"{len(found)} code cells contain {text!r}"
    return found[0]


def flat(text):
    """Prose with its line breaks removed, so that a quote may cross one."""
    return re.sub(r"\s+", " ", text)


@pytest.fixture(scope="module")
def simulated():
    """The notebook's functions on its simulated panel, without the two slow cells."""
    with pytest.MonkeyPatch.context() as patch:
        namespace, text = t38.load_with(
            patch, OSError("no network"), cell_with("def download_claims")
        )
    assert "Source: SIMULATED" in text
    run(cell_with("USEFUL_LIFT = "), namespace)
    namespace["drawn"] = ["CA", "NY"] + [s for s in namespace["STATES"] if s not in ("CA", "NY")]
    hide = cell_with("def hide_dummy_messages(").split("history = ")[0]
    run(hide, namespace)
    run(cell_with("def compare("), namespace)
    run(cell_with("def choices("), namespace)
    return namespace


# --------------------------------------------------------------------------- #
# The data cell and the settings
# --------------------------------------------------------------------------- #
def test_data_cell_is_the_one_of_tutorial_38():
    """Same constants, download, checks and fallback, so the tests of 38 cover both."""

    def statements(source):
        imports = (ast.Import, ast.ImportFrom)
        return [ast.dump(s) for s in ast.parse(source).body if not isinstance(s, imports)]

    mine, theirs = cell_with("def download_claims"), t38.cell_with("def download_claims")
    assert statements(mine) == statements(theirs)


def test_settings():
    code = "\n".join(source for source, _ in code_cells())
    for setting in (
        "N_HISTORY, N_BASELINE, N_CAMPAIGN = 104, 12, 4",
        "SEED = 40",
        'MUST_HAVE = ["CA", "NY"]',
        "USEFUL_LIFT = np.log(1.15)",
        'pd.Timestamp("2019-03-01")',
        'TwoWayFixedEffects(cluster="state", vcov_type="hc2_bm")',
        "cohort_periods=[N_HISTORY - N_CAMPAIGN + 1]",
        "power=0.8",
        "effect_sizes=[USEFUL_LIFT],",
        "N_SEARCH, N_RANDOM, N_LATE = 5_000, 20, 47",
        "range(208, len(claims) - N_CAMPAIGN + 1, 9)",
    ):
        assert setting in code, setting


def test_committed_outputs_come_from_the_published_data():
    output = notebook_output_text(NB)
    assert "Source: U.S. Department of Labor, ETA 539\n" in output
    assert "SIMULATED" not in output and "REVISED" not in output
    assert "/ipykernel_" not in output and "Warning" not in output
    assert "151 pretend campaigns, 1994-01-01 to 2019-11-16" in output


# --------------------------------------------------------------------------- #
# The notebook's formula and rules against the library
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("size", SIZES)
def test_formula_is_the_library_fit(simulated, size):
    ns, start = simulated, 700
    named = np.random.default_rng(size).permutation(50)[:size]
    first, last = start - 12, start + 4
    window = ns["long_panel"](first, last)
    window["named"] = window["state"].isin([ns["STATES"][i] for i in named]).astype(int)
    window["post"] = (window["week"] > 12).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = TwoWayFixedEffects(cluster="state", vcov_type="hc2_bm").fit(
            window, outcome="log_claims", treatment="named", post="post", unit="state"
        )
    changes = ns["state_changes"](ns["LOGS"][first:last])
    estimate, half_width = ns["compare"](changes, named[None])
    np.testing.assert_allclose(estimate, fit.att, rtol=1e-8)
    np.testing.assert_allclose(half_width, fit.conf_int[1] - fit.att, rtol=1e-8)


def test_rules_are_those_of_diagnose_design(simulated):
    """Same rejection rate, same limit, same minimum detectable effect."""
    ns, start = simulated, 700
    named = [4, 31, 7, 19, 23, 40, 11, 2, 36, 48]
    past = ns["compare"](ns["state_changes"](ns["LOGS"][start - 104 : start]), np.array([named]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = diagnose_design(
            ns["long_panel"](start - 104, start),
            outcome="log_claims",
            unit="state",
            time="week",
            estimators={"twfe": TwoWayFixedEffects(cluster="state", vcov_type="hc2_bm")},
            cohort_periods=[101],
            treated_units=[ns["STATES"][i] for i in named],
            n_pre=12,
            power=0.8,
            n_simulations=200,
            seed=0,
            progress=False,
        )
    check = result.to_dict()["size_checks"]["twfe"]["placebo_dates"]
    assert (np.abs(past[0]) > past[1]).mean() == pytest.approx(check["rejection_rate"])
    assert bool(ns["passes"](*past)[0]) is (check["rejection_rate"] <= check["bound"])
    # 89 dates: 20 false effects are within the limit, 21 are not.
    assert np.floor(89 * check["bound"]) == 20
    for n_false, ok in ((20, True), (21, False)):
        estimates = np.r_[np.ones(n_false), np.zeros(89 - n_false)][:, None]
        assert bool(ns["passes"](estimates, np.full((89, 1), 0.5))[0]) is ok
    assert result.size_controlled["twfe"]
    assert ns["detectable"](*past)[0] == pytest.approx(result.mde["twfe"], rel=1e-5)


def test_replay_refuses_a_comparison_without_a_valid_test(simulated):
    flat_weeks = np.full((104, 50), 5.0)
    with pytest.raises(ValueError, match="without a valid test"):
        simulated["choices"](flat_weeks, 10, np.random.default_rng(0))


# --------------------------------------------------------------------------- #
# How lists are chosen
# --------------------------------------------------------------------------- #
def test_every_list_holds_the_must_haves_and_the_right_number(simulated):
    ns = simulated
    must = {ns["STATES"].index("CA"), ns["STATES"].index("NY")}
    history = ns["LOGS"][596:700]
    steady = list(ns["steadiness"](ns["state_changes"](history)))
    for size in SIZES:
        found = ns["choices"](history, size, np.random.default_rng(1))
        assert [len(lists) for lists, _ in found.values()] == [20, 1, 1, 20, 1]
        for lists, _ in found.values():
            for members in lists:
                assert len(set(members)) == size and must <= set(members)
        half = set(found["from the steadier half"][0].ravel()) - must
        assert half <= set(steady[:24])
        assert set(found["only the steadiest"][0][0]) - must == set(steady[: size - 2])


def test_held_back_weeks_never_reach_the_search(simulated):
    """Changing the last 47 weeks moves the promise of the chosen list, not the choice."""
    ns, method = simulated, "best on held-back weeks"
    history = ns["LOGS"][596:700]
    changed = history.copy()
    changed[-47:] += np.random.default_rng(5).normal(0, 0.3, (47, 50))
    before, dates_before = ns["choices"](history, 10, np.random.default_rng(2))[method]
    after, dates_after = ns["choices"](changed, 10, np.random.default_rng(2))[method]
    np.testing.assert_array_equal(before, after)
    promises = [
        ns["detectable"](*ns["compare"](dates, before))[0] for dates in (dates_before, dates_after)
    ]
    assert promises[1] > 1.2 * promises[0]
    # The plain search does see them.
    plain = [
        ns["choices"](h, 10, np.random.default_rng(2))["best of 5,000"][0]
        for h in (history, changed)
    ]
    assert not np.array_equal(*plain)


def test_simulated_panel_runs_through_every_cell():
    with pytest.MonkeyPatch.context() as patch:
        namespace, _ = t38.load_with(patch, OSError("no network"), cell_with("def download_claims"))
    for source, _ in code_cells():
        if "def download_claims" not in source:
            # Fewer launch dates and lists: this is about running, not about numbers.
            source = source.replace("N_CAMPAIGN + 1, 9)", "N_CAMPAIGN + 1, 180)")
            source = source.replace("N_LATE = 5_000,", "N_LATE = 200,")
            run(source, namespace)
    assert len(namespace["scores"]) == 15
    assert namespace["scores"].notna().all(axis=None)


@pytest.mark.parametrize("must_have", ["[19001, 19003]", "[]"])
def test_steps_for_your_own_data(simulated, must_have):
    """The changes the text names are enough to run another panel, with other markets."""
    rng = np.random.default_rng(3)
    weeks = pd.date_range("2020-01-04", periods=260, freq="W-SAT")
    markets = [19001 + 2 * i for i in range(30)]  # numbers, such as county codes
    launch = [line for line in cell_with("USEFUL_LIFT = ").splitlines() if "launch = " in line]
    assert len(launch) == 1
    sales = np.exp(8 + rng.normal(0, 1, 30) + rng.normal(0, 0.1, (260, 30)))
    namespace = dict(simulated)
    namespace["claims"] = pd.DataFrame(sales, index=weeks, columns=markets)
    for source, _ in code_cells():
        if "def download_claims" in source:
            continue
        source = source.replace('["CA", "NY"]', must_have)
        source = source.replace(launch[0], "launch = len(claims)")
        source = source.replace("range(208,", "range(N_HISTORY,")
        source = source.replace("SIZES = (5, 10, 20)", "SIZES = (5, 10)")
        run(source.replace("N_LATE = 5_000,", "N_LATE = 200,"), namespace)
    assert namespace["campaigns"]["start"].nunique() == 17
    assert len(namespace["scores"]) == 10

    # Two years of data leave nothing to replay.
    two_years = dict(namespace, claims=namespace["claims"].iloc[-104:])
    replay = cell_with("campaigns = []").replace("range(208,", "range(N_HISTORY,")
    with pytest.raises(ValueError, match="no past campaign to replay"):
        run(replay, two_years)

    # A search that never finds a passing list keeps its row and its place in the charts.
    no_winner = dict(namespace)
    run(cell_with("def choices(").replace("N_LATE = 5_000,", "N_LATE = 200,"), no_winner)
    no_winner["best_list"] = lambda changes, lists: lists[:0]
    shown = run(replay, no_winner)
    assert no_winner["scores"].loc["best of 5,000", "dates"].tolist() == [0, 0]
    assert no_winner["scores"].loc["best of 5,000", "needed"].isna().all()
    assert "at least 0 for every way" in shown
    for cell in ("def chart(", "All five ways"):
        run(cell_with(cell), no_winner)

    # One size, and no list that passes: shown as missing instead of an error.
    namespace["SIZES"] = (5,)
    namespace["chart"](["random", "best of 5,000"], "One size")
    failed = namespace["campaigns"].query("size == 5 and method == 'random'").assign(passes=False)
    missing = namespace["score"](failed)
    assert missing["dates"] == 0 and missing.drop("dates").isna().all()
    namespace["passes"] = lambda estimates, half_widths: np.zeros(estimates.shape[1], dtype=bool)
    assert "no list passes the check" in run(cell_with("one_draw = "), namespace)


def test_only_rises_count_as_a_rise_found(simulated):
    """A significant fall is a rejection too; and the hidden messages stay hidden here only."""
    dates = [{"rejected": True, "estimate": 0.2}] * 71 + [{"rejected": True, "estimate": -0.2}] * 4
    dates += [{"rejected": False, "estimate": 0.1}] * 14
    check = {"rejection_rate": 0.05, "bound": 0.2}

    class Result:
        n_nan_inference, mde, size_controlled = {"twfe": [0, 0]}, {"twfe": 0.1}, {"twfe": True}
        power_results = {"twfe": [None, type("Cell", (), {"simulation_results": dates})]}

        def to_dict(self):
            return {"size_checks": {"twfe": {"placebo_dates": check, "random_units": check}}}

    namespace = dict(simulated)
    filters = list(warnings.filters)
    namespace["diagnose_design"] = lambda *args, **kwargs: Result()
    assert "a rise of 15% is found at 80% of the past dates" in run(
        cell_with("def diagnose("), namespace
    )
    assert warnings.filters == filters


def test_markets_left_out_are_gone_everywhere(simulated):
    namespace = dict(simulated)
    source = cell_with("USEFUL_LIFT = ").replace("LEAVE_OUT = []", 'LEAVE_OUT = ["TX"]')
    source = source.replace("CANNOT_USE = []", 'CANNOT_USE = ["FL"]')
    run(source, namespace)
    assert "TX" not in namespace["STATES"] and "TX" not in namespace["OPEN"]
    panel = namespace["long_panel"](0, 20)
    assert panel["state"].nunique() == 49 and not (panel["state"] == "TX").any()
    assert "FL" not in namespace["OPEN"] and (panel["state"] == "FL").any()

    # Running the cell again without the exclusion brings the state back.
    run(cell_with("USEFUL_LIFT = "), namespace)
    for name in ("STATES", "OPEN"):
        assert namespace[name] == simulated[name]
    pd.testing.assert_frame_equal(namespace["log_claims"], simulated["log_claims"])


@pytest.mark.parametrize(
    "must_have, sizes", [("list('ABCDEF')", "(5, 10)"), ("['A', 'B']", "(5, 20)")]
)
def test_sizes_need_room_for_the_must_haves(simulated, must_have, sizes):
    """Six must-haves do not fit into 5; 20 do not fit into 2 and half of the other 24."""
    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    namespace = dict(simulated, claims=pd.DataFrame(1.0, index=[0], columns=letters))
    source = cell_with("USEFUL_LIFT = ").replace('["CA", "NY"]', must_have)
    with pytest.raises(ValueError, match="every size needs room for the must-haves"):
        run(source.replace("SIZES = (5, 10, 20)", f"SIZES = {sizes}"), namespace)


# --------------------------------------------------------------------------- #
# Prose
# --------------------------------------------------------------------------- #
# Rows of the committed tables: promised, needed, found, false.
RANDOM = r"\n5 +random +33% +31% +82% +6%\n10 +random +21% +20% +81% +5%\n20 +random +17% +16% +81% +4%\n"
BEST = (
    r"best of 5,000 +21% +23% +76% +3%\n.*\n +best of 5,000 +15% +17% +69% +2%\n"
    r".*\n +best of 5,000 +13% +14% +72% +0%\n"
)
STEADY = (
    r"half +26% +26% +80% +5%\n +only the steadiest +22% +21% +79% +5%\n.*\n"
    r".*half +17% +16% +79% +6%\n +only the steadiest +15% +15% +79% +6%\n.*\n"
    r".*half +15% +15% +80% +6%\n +only the steadiest +15% +15% +79% +6%\n"
)
# What the prose says, and the committed output it comes from.
QUOTES = [
    ("15% is **0.140** in logs", r"15%, which is 0\.140 in logs"),
    ("the lists can find **43%**, **30%** and **28%**", r"lift of 43%\n(.*\n)+.*lift of 30%\n(.*\n)+.*lift of 28%"),
    ("found at **31%** of the past dates with 5 states, **55%** with 10 and **66%** with 20", r"found at 31% of(.*\n)+.*found at 55% of(.*\n)+.*found at 66% of"),
    ("found at **66%** of the past dates, up from 55%", r"CA NY MA NE VA WV UT GA DE AL\n(.*\n){3} +a rise of 15% is found at 66% of"),
    ("at **20.2%** of the past dates", r"5 states:\n.*\n +placebo_dates +false effects 20\.2%, limit 23\.1%"),
    ("shows an effect of 0.176, give or take 0.114", r" 5 states: estimate \+0\.176 \+/- 0\.114"),
    ("falls from **31%** with 5 states to **20%** with 10 and **16%** with 20", RANDOM),
    ("found in **81% to 82%** of the campaigns", RANDOM),
    ("averages over the 151 launch dates", r"Dates with a passing list: at least 151 "),
    ("drops from 20% to **17%**", BEST),
    ("found only **69%** of the time, with 20 states **72%**", BEST),
    ("falls only from 16% to 14%", BEST),
    ("found in **79% to 81%** of the campaigns", r"held-back weeks +25% +24% +79% +5%\n.*\n.* 17% +17% +79% +3%\n.*\n.* 15% +14% +81% +1%\n"),
    ("a lift of **26%** with 5 states and **16%** with 10, against 31% and 20%", STEADY),
    ("needs **21%** and **15%**, less than the winner of the search (23% and 17%)", STEADY),
    ("little left to gain: 15% against 16%", STEADY),
    ("false effects stay at 5% to 6%", STEADY),
    ("Lift needed, 5 states | 24% | 26% |", r"held-back weeks +25% +24% (.*\n)+5 +random .*\n +from the steadier half +26% +26% "),
    ("Lift needed, 10 states | 17% | 16% |", r"held-back weeks +17% +17% (.*\n)+10 +random .*\n +from the steadier half +17% +16% "),
    ("about as many claims in both halves", r"typical state: 2,751 claims(.*\n)+.*typical state: 2,466 claims"),
    ("Half of the random lists of 10 are below 25%, and ours was at 30%", r"10 from all open states +: median 25%"),
    ("can detect **18%**", r"CA NY MA NE VA WV UT GA DE AL\n(.*\n)+.*0\.166 in logs, a lift of 18%"),
    ("typical for such lists (19%)", r"10 from the steadier half: median 19%"),
    ("28% was at the unlucky end there too", r"20 from all open states +: .* 17% to 23%"),
    ("96% to 97% of the random lists passed it", r"lists that pass: 96% of 5, 97% of 10, 97% of 20"),
    ("a lift of 31% with 5 states and 16% with 20", RANDOM),
]  # fmt: skip


@pytest.mark.parametrize("quote, output", QUOTES, ids=[q[:40] for q, _ in QUOTES])
def test_prose_matches_the_committed_output(quote, output):
    assert quote in flat(notebook_markdown(NB))
    assert re.search(output, notebook_output_text(NB))


def test_figures_from_the_study():
    if not STUDY.exists():
        pytest.skip("benchmarks/ is not available in this environment")
    study = json.loads(STUDY.read_text())
    text = flat(notebook_markdown(NB))

    def found(panel, size, method, key):
        kind = "twfe" if size == 20 else "twfe_bm"
        return 100 * study["cells"][f"{panel}_104w_K{size}_must_{kind}"][method][key]

    worst = max(found("iowa_category", size, "steadiest", "false_effects") for size in SIZES)
    assert f"false effects up to **{worst:.0f}%** of the time in one product category" in text
    search, half = (
        [f"{found('iowa_sales', size, method, 'gain'):.0f}%" for size in (5, 10)]
        for method in ("holdout_10000", "steady_half")
    )
    assert f"by {search[0]} with 5 counties and by {search[1]} with 10" in text
    assert f"the steadier half by {half[0]} and {half[1]}" in text
    assert f"different, the {search[1]} was 7%" in text
    assert study["decision"]["52w_K10_steady"]["steady_half"] == {"steady": True, "as_good": True}


# --------------------------------------------------------------------------- #
# The published data
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(MODE not in ("try", "require"), reason="DIFF_DIFF_CLAIMS_DATA is not set")
def test_every_cell_prints_what_is_committed():
    namespace, text = t38.published_claims(MODE, cell_with("def download_claims"))
    for source, outputs in code_cells():
        now = text if "def download_claims" in source else run(source, namespace)
        assert now == printed(outputs)
