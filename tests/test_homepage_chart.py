"""The chart on the documentation homepage shows what the library computes.

``docs/_static/homepage.js`` draws the chart, and ``docs/_homepage/chart.html``
holds a static copy of its first picture for visitors without JavaScript. The
Node script ``.github/scripts/homepage_chart.mjs`` keeps the two identical.
These tests tie the static copy to ``DifferenceInDifferences``, and the output
shown on the page to what the example prints.
"""

import contextlib
import io
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diff_diff import DifferenceInDifferences

DOCS = Path(__file__).resolve().parents[1] / "docs"
CHART = DOCS / "_homepage" / "chart.html"
ASSETS = [
    CHART,
    DOCS / "_static" / "homepage.js",
    DOCS / "_static" / "homepage.css",
    DOCS / "_static" / "copy-code.js",
]
LAUNCH = 7  # first week after the launch

# Isolated-install CI runs from a wheel install with no docs/ tree.
pytestmark = pytest.mark.skipif(
    not (DOCS / "index.rst").exists(),
    reason="docs tree not present (isolated-install CI)",
)


def _number(text):
    return float(text.replace("\u2212", "-"))


def _points():
    """One row per group and week, from the table of points."""
    body = re.search(
        r'<tbody id="dd-points">(.*?)</tbody>', CHART.read_text(encoding="utf-8"), re.S
    )
    assert body is not None
    rows = []
    for row in re.findall(r"<tr>(.*?)</tr>", body.group(1)):
        week, when, treated, control = re.findall(r"<td>(.*?)</td>", row)
        post = int(int(week) >= LAUNCH)
        assert when == ("after" if post else "before")
        rows.append({"week": int(week), "treated": 1, "post": post, "y": _number(treated)})
        rows.append({"week": int(week), "treated": 0, "post": post, "y": _number(control)})
    points = pd.DataFrame(rows)
    assert len(points) == 24
    return points


def _shown(key):
    match = re.search(rf'<b data-dd="{key}">([^<]+)</b>', CHART.read_text(encoding="utf-8"))
    assert match is not None
    return _number(match.group(1))


def test_shown_estimates_match_the_library():
    points = _points()
    att = DifferenceInDifferences().fit(points, outcome="y", treatment="treated", post="post").att
    # The table has two decimals and the page shows one.
    assert _shown("did") == pytest.approx(att, abs=0.06)
    means = points[points["treated"] == 1].groupby("post")["y"].mean()
    assert _shown("naive") == pytest.approx(means[1] - means[0], abs=0.06)


def test_first_picture_teaches_the_lesson():
    """Before/after is clearly wrong at the start, and DiD is close."""
    effect = _shown("effect")
    assert abs(_shown("naive") - effect) > 3
    assert abs(_shown("did") - effect) < 0.5


@pytest.mark.parametrize("name", ["wide", "narrow"])
def test_static_chart_draws_the_listed_points(name):
    text = CHART.read_text(encoding="utf-8")
    svg = text.split(f"<!-- static:{name} -->")[1].split(f"<!-- /static:{name} -->")[0]
    treated = re.findall(r'<circle class="dd-treated-mark" cx="[\d.]+" cy="([\d.]+)"', svg)
    control = re.findall(r'<rect class="dd-control-mark" x="[\d.]+" y="([\d.]+)"', svg)
    assert len(treated) == len(control) == 12
    points = _points()
    drawn = np.array([float(y) for y in treated] + [float(y) + 4 for y in control])
    values = np.concatenate([points.loc[points["treated"] == g, "y"] for g in (1, 0)])
    slope, intercept = np.polyfit(values, drawn, 1)
    assert slope < 0  # larger values are higher on the page
    np.testing.assert_allclose(drawn, intercept + slope * values, atol=0.25)


def test_example_output_is_what_the_example_prints():
    page = (DOCS / "index.rst").read_text(encoding="utf-8")
    blocks = re.findall(r"^ +\.\. code-block:: (python|text)\n\n((?:(?: {6}.*)?\n)+)", page, re.M)
    assert [language for language, _ in blocks] == ["python", "text"]
    code, shown = (textwrap.dedent(body).strip() for _, body in blocks)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "docs/index.rst", "exec"), names := {})
    # The panel repeats units over time, so the example clusters by unit.
    assert names["results"].cluster_name == "unit"
    assert names["results"].n_clusters == 100
    lines = [line.rstrip() for line in printed.getvalue().splitlines()]
    for line in shown.splitlines():
        assert line.rstrip() in lines, f"the example does not print: {line!r}"


@pytest.mark.parametrize("path", ASSETS, ids=lambda path: path.name)
def test_no_requests_to_other_sites(path):
    text = path.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
    assert not re.search(r"(?:https?:)?//[\w-]+\.\w", text)


def test_font_ships_with_its_license():
    fonts = DOCS / "_static" / "fonts"
    assert (fonts / "archivo-latin.woff2").read_bytes()[:4] == b"wOF2"
    assert "SIL OPEN FONT LICENSE" in (fonts / "OFL-Archivo.txt").read_text(encoding="utf-8")
