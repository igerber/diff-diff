"""Claim-sync guard for the DurationDiD carousel.

``carousel/generate_duration_did_carousel.py`` hardcodes numbers from the committed,
executed tutorial 39. ``tests/test_t39_duration_did_drift.py`` ties that notebook to the
library; this file ties the deck to the notebook. The generator is parsed with ``ast``
and never imported, because ``fpdf2`` is deliberately absent from CI.

Skips when ``carousel/`` or ``docs/`` is absent (isolated-install jobs copy only ``tests/``).
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from tests._tutorial_drift import notebook_markdown, notebook_output_text

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "carousel" / "generate_duration_did_carousel.py"
REVIEW = ROOT / "docs" / "methodology" / "papers" / "deaner-ku-2026-review.md"
NB = "docs/tutorials/39_duration_did.ipynb"


@pytest.fixture(scope="module")
def tree():
    if not GENERATOR.exists():
        pytest.skip(f"{GENERATOR} not available in this CI environment.")
    return ast.parse(GENERATOR.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def deck(tree):
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return consts


@pytest.fixture(scope="module")
def slides(tree):
    """Per slide: its visible strings, and the module-level names it uses."""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("slide_"):
            text = " ".join(
                n.value
                for n in ast.walk(node)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
            )
            names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            found[int(node.name[6:8])] = (re.sub(r"\s+", " ", text), names)
    assert sorted(found) == list(range(1, 11))
    return found


@pytest.fixture(scope="module")
def output():
    return notebook_output_text(NB)


@pytest.fixture(scope="module")
def prose():
    return re.sub(r"\s+", " ", notebook_markdown(NB))


@pytest.fixture(scope="module")
def code():
    path = ROOT / NB
    if not path.exists():
        pytest.skip(f"{path} not available in this CI environment.")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


def _estimate_line(label, interval, truth):
    est, low, high = interval
    return (
        rf"{re.escape(label)}\s+{re.escape(f'{est:+.1f}')} points, 95% interval "
        rf"{re.escape(f'{low:+.1f}')} to {re.escape(f'{high:+.1f}')}\s+"
        rf"\(truth: {re.escape(f'{truth:+.1f}')}\)"
    )


class TestNumbersMatchTutorial:
    def test_design(self, deck, code):
        for line in (
            f"N_PER_PLAN = {deck['N_PER_PLAN']:_}",
            f"LAST_BEFORE = {deck['LAST_BEFORE']} ",
            f"LAST_MONTH = {deck['LAST_MONTH']}\n",
            f"PRICE_FACTOR = {deck['PRICE_FACTOR']} ",
            "PERK_FACTOR = 1.0 ",
        ):
            assert line in code

    @pytest.mark.parametrize(
        "name, row",
        [("BASIC_CANCELLED", "Basic cancelled"), ("PREMIUM_CANCELLED", "Premium cancelled")],
    )
    def test_shares_without_change(self, deck, output, name, row):
        line = re.search(rf"^{row}\s+(.*)$", output, re.MULTILINE).group(1)
        assert tuple(map(float, line.split())) == deck[name]

    def test_customers_left(self, deck, output):
        left = re.search(r"^Basic still here\s+(.*)$", output, re.MULTILINE).group(1).split()
        assert float(left[deck["LAST_BEFORE"] - 1]) == deck["BASIC_LEFT_5"]
        assert float(left[deck["LAST_MONTH"] - 1]) == deck["BASIC_LEFT_12"]

    def test_rounded_differences_in_the_copy(self, deck, slides):
        differences = [
            f"{deck['BASIC_CANCELLED'][m - 1] - deck['PREMIUM_CANCELLED'][m - 1]:.0f}"
            for m in (deck["LAST_BEFORE"], deck["LAST_MONTH"])
        ]
        assert differences == ["18", "13"]
        assert "stay at 18 points" in slides[3][0] and "drop to 13 points" in slides[3][0]

    def test_monthly_ratios(self, deck, output, slides):
        for month, ratio in zip(range(2, 6), deck["MONTHLY_RATIOS"]):
            assert re.search(rf"^{month}\s+(?:[\d.]+\s+){{3}}{ratio:.3f}\b", output, re.MULTILINE)
        assert "In months 2 to 5, Basic customers cancelled about 1.5 times as fast" in slides[4][0]
        assert "We start after month 1" in slides[4][0]
        assert f"{deck['RATIO_C']:.1f}" == "1.5"

    def test_worked_example(self, deck, output):
        assert f"ratio c:              {deck['RATIO_C']:.4f}" in output
        assert (
            f"{deck['OBSERVED_LEFT_12']:.4f} observed, {deck['EXPECTED_LEFT_12']:.4f} imagined"
            in output
        )
        assert "effect in month 12:   -0.0060" in output
        shown = round(100 * deck["EXPECTED_LEFT_12"], 1) - round(100 * deck["OBSERVED_LEFT_12"], 1)
        assert f"{shown:.1f}" == "-0.6"

    def test_estimates(self, deck, output):
        for label, name, truth in (
            ("Standard DiD", "PERK_DID", "PERK_TRUTH"),
            ("ph, from month 1", "PERK_PH", "PERK_TRUTH"),
            ("Standard DiD", "PRICE_DID", "PRICE_TRUTH"),
            ("DurationDiD (ph)", "PRICE_PH", "PRICE_TRUTH"),
        ):
            assert re.search(_estimate_line(label, deck[name], deck[truth]), output), name

    def test_extra_cancellations(self, deck, output):
        extra, low, high = deck["EXTRA_12"]
        assert (
            f"{extra} extra cancellations, 95% interval {low} to {high}"
            f"   (truth: {deck['EXTRA_12_TRUTH']})" in output
        )

    def test_p_values_are_the_perk_ones(self, deck, output):
        assert f"Trend check: p = {deck['P_TREND']:.3f}\n" in output
        assert f"pretest of ph: p = {deck['P_PH']:.3f}, rejected: False" in output

    def test_each_result_is_in_its_own_panel(self, tree):
        slide = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "slide_06_results"
        )
        loops = {ast.unparse(n.iter): n for n in ast.walk(slide) if isinstance(n, ast.For)}
        assert ast.unparse(loops["panels"].target) == "(title, truth, did, ph, base)"
        panels = next(
            n.value
            for n in ast.walk(slide)
            if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "panels"
        )
        assert [[ast.unparse(e) for e in p.elts[:4]] for p in panels.elts] == [
            ["'Loyalty perk'", "PERK_TRUTH", "PERK_DID", "PERK_PH"],
            ["'Price increase'", "PRICE_TRUTH", "PRICE_DID", "PRICE_PH"],
        ]
        rows = next(
            n.iter
            for n in ast.walk(loops["panels"])
            if isinstance(n, ast.For) and n is not loops["panels"]
        )
        assert [[ast.unparse(e) for e in r.elts[1:3]] for r in rows.elts] == [
            ["'Standard DiD'", "did"],
            ["'DurationDiD'", "ph"],
        ]

    def test_numbers_are_rendered_from_the_constants(self, slides):
        for slide, names in {
            1: {"BASIC_LEFT_5", "BASIC_LEFT_12"},
            2: {"N_PER_PLAN"},
            3: {"BASIC_CANCELLED", "PREMIUM_CANCELLED"},
            4: {"MONTHLY_RATIOS", "RATIO_C"},
            5: {"RATIO_C", "EXPECTED_LEFT_12", "OBSERVED_LEFT_12"},
            6: {"PERK_DID", "PERK_PH", "PRICE_DID", "PRICE_PH", "EXTRA_12", "EXTRA_12_TRUTH"},
            7: {"P_TREND", "P_PH", "RATIO_C"},
            9: {"CODE"},
        }.items():
            assert names <= slides[slide][1], f"slide {slide} bypasses {names - slides[slide][1]}"


class TestMethodClaims:
    def test_formulas_match_review(self, slides):
        if not REVIEW.exists():
            pytest.skip(f"{REVIEW} not available in this CI environment.")
        review = REVIEW.read_text(encoding="utf-8")
        assert "PH: S_1t^(0) = S_11 (S_2t/S_21)^c" in review
        assert "tau[t] = S_1t^(0)-S_1t." in review
        math = slides[5][0]
        assert r"R(t) = -\log\, S(t)" in math
        assert r"c = \dfrac{R_{Basic}(t) - R_{Basic}(1)}{R_{Premium}(t) - R_{Premium}(1)}" in math
        assert (
            r"S^{0}_{Basic}(t) = S_{Basic}(1) \times "
            r"\left(\dfrac{S_{Premium}(t)}{S_{Premium}(1)}\right)^{c}" in math
        )
        assert "this share minus the share observed" in math
        assert "averaged over months 2 to 5" in math

    def test_each_test_belongs_to_its_own_assumption(self, slides):
        text = slides[7][0]
        standard, duration = text.index("Standard DiD"), text.index("DurationDiD")
        assert standard < text.index("share of customers who have cancelled") < duration
        assert standard < text.index("The difference was already moving") < duration
        assert duration < text.index("times as fast as Premium")
        assert duration < text.index("No sign that the ratio was moving")
        assert "found no problem in these months" in text  # scoped to before the change

    def test_constant_ratio_is_tied_to_its_setting(self, slides):
        # The library default, method="cd", assumes a constant difference instead.
        assert 'With method="ph", DurationDiD assumes' in slides[4][0]
        assert 'DurationDiD (method="ph")' in slides[7][0]

    def test_estimate_quoted_in_the_check(self, deck, slides):
        assert f"the {deck['PERK_DID'][0]:+.1f} estimate" in slides[7][0]

    def test_requirements(self, slides, prose):
        text = slides[8][0]
        for phrase in (
            "happens once and is permanent",
            "must not affect the comparison group",
            "one start date",
            "Nobody reacts to the change before it happens",
            "followed to the end",
            "before you look at the effect",
        ):
            assert phrase in text
        assert "two groups, one common date of change" in prose

    def test_snippet_is_the_tutorial_call(self, deck, code):
        snippet = ast.parse(deck["CODE"])
        kwargs = {
            k.arg: ast.literal_eval(k.value)
            for call in ast.walk(snippet)
            if isinstance(call, ast.Call)
            for k in call.keywords
        }
        assert kwargs == {
            "method": "ph",
            "n_bootstrap": 999,
            "seed": 39,
            "outcome": "cancelled",
            "unit": "customer",
            "time": "month",
            "treatment": "treated",
            "last_pre_period": deck["LAST_BEFORE"],
        }
        assert 'def duration_did(data, method="ph", n_bootstrap=999' in code
        assert "SEED = 39" in code and "ph_price = duration_did(price)" in code
        assert 'outcome="cancelled", unit="customer", time="month", treatment="treated"' in code


class TestCopy:
    def test_simulated_is_said_with_every_result(self, slides):
        for number in range(1, 8):
            assert "simulated data" in slides[number][0].lower(), f"slide {number}"

    def test_cover_introduces_the_estimator(self, slides):
        assert "Introducing DurationDiD" in slides[1][0]
        assert "Deaner and Ku (2026)" in slides[1][0]

    def test_close(self, deck, slides):
        assert "pip install diff-diff" in slides[10][0] and "Working paper" in slides[10][0]
        assert deck["TUTORIAL_URL"].endswith("/latest/tutorials/39_duration_did.html")

    def test_wording(self, tree, slides):
        copy = " ".join(text for text, _ in slides.values()).lower()
        for banned in (
            "new in", "new estimator", "new method", "the gap", "unbiased", "guarantee",
            "game changer", "revolutionary", "best ", "always wrong", "\u2014", "\u2013",
        ):  # fmt: skip
            assert banned not in copy, banned

    def test_version_is_not_hardcoded(self, tree):
        literals = [
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        ]
        module_doc = ast.get_docstring(tree, clean=False)
        assert not any(re.search(r"\bv?\d+\.\d+\.\d+\b", s) for s in literals if s != module_doc)
