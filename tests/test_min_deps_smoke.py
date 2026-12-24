"""tools/min_deps_smoke.py: its pins come from the minimums in pyproject.toml.

The smoke itself runs in the Linux x64 floor job of rust-test.yml, after it installs
those pins. Skipped outside a repo checkout (the matrix runs a copy of tests/).
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "min_deps_smoke.py"


@pytest.fixture(scope="module")
def smoke():
    if not SCRIPT.exists() or not (ROOT / "pyproject.toml").exists():
        pytest.skip("tools/min_deps_smoke.py not present (not a repo checkout)")
    spec = importlib.util.spec_from_file_location("min_deps_smoke", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pins_are_the_declared_minimums(smoke, capsys):
    assert smoke.main(["--pins"]) == 0
    pins = capsys.readouterr().out.split()
    assert [p.split("==")[0] for p in pins] == ["numpy", "pandas", "scipy"]
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for pin in pins:
        name, version = pin.split("==")
        assert f'"{name}>={version}"' in text, pin


def test_a_dependency_without_a_minimum_is_refused(smoke, tmp_path):
    fake = tmp_path / "pyproject.toml"
    fake.write_text('[project]\ndependencies = ["numpy>=1.23.2", "pandas", "scipy>=1.10"]\n')
    with pytest.raises(SystemExit, match="pandas"):
        smoke.minimums(fake)


@pytest.mark.parametrize(
    "att, ok", [(2.0, True), (2.0 + 5e-9, True), (2.0 + 1e-6, False), (float("nan"), False)]
)
def test_att_check(smoke, att, ok):
    assert smoke.att_ok(att) is ok


def test_fixture_keeps_the_effect_and_a_real_standard_error(smoke):
    import numpy as np
    import pandas as pd

    import diff_diff as dd

    df = smoke.fixture_panel(np, pd)
    means = df.groupby(["treated", "post"])["y"].mean()
    assert means[1, 1] - means[1, 0] - (means[0, 1] - means[0, 0]) == pytest.approx(2.0, abs=1e-12)
    res = dd.DifferenceInDifferences().fit(df, outcome="y", treatment="treated", post="post")
    assert smoke.att_ok(res.att)
    expected = smoke.hc1_se(np, df)
    assert expected == pytest.approx(0.0704295212274, rel=1e-9)  # computed by hand
    assert smoke.se_ok(res.se, expected)


@pytest.mark.parametrize(
    "se, ok",
    [
        (0.0704295212274, True),
        (0.704295212274, False),  # a scaled covariance
        (0.0505501241869, False),  # the classical SE of the fixture
        (0.0706524542845, False),  # its HC2 SE
        (float("nan"), False),
        (0.0, False),
    ],
)
def test_se_ok(smoke, se, ok):
    assert smoke.se_ok(se, 0.0704295212274) is ok


@pytest.mark.parametrize(
    "installed, minimum, ok",
    [
        ("1.10.0", "1.10", True),
        ("1.23.2", "1.23.2", True),
        ("1.5.0", "1.5.0", True),
        ("1.10.1", "1.10", False),
        ("1.10.0rc1", "1.10", False),
        ("1.10.0.post1", "1.10", False),
        ("1.10.0.1", "1.10", False),
        ("1.10.0+local", "1.10", False),
    ],
)
def test_only_the_exact_minimum_matches(smoke, installed, minimum, ok):
    assert smoke.is_minimum(installed, minimum) is ok


def test_pandas_minimum_supports_numpy_2(smoke):
    # numpy has no upper bound, so a pandas release built only for numpy 1 could be
    # paired with numpy 2 and fail at import (#1076). pandas 2.2.2 is the first release
    # built for numpy 2.
    low = smoke.minimums()["pandas"]
    assert tuple(int(x) for x in low.split(".")) >= (2, 2, 2), low


def test_parse_minimums_reads_wheel_metadata(smoke):
    reqs = ["numpy>=1.23.2", "pandas >=2.2.2", "scipy>=1.10", "pytest>=7; extra == 'dev'"]
    assert smoke.parse_minimums(reqs, "x") == {
        "numpy": "1.23.2",
        "pandas": "2.2.2",
        "scipy": "1.10",
    }
    with pytest.raises(SystemExit, match="pandas"):
        smoke.parse_minimums(["numpy>=1.23.2", "pandas", "scipy>=1.10"], "x")
