"""The split of the pure Python fallback into halves, and the report on their balance.

CI runs the fallback in two halves side by side (``.github/workflows/rust-test.yml``):
``DIFF_DIFF_TEST_SHARD=k/n`` makes ``tests/conftest.py`` keep part k of n, and the
nightly's ``tools/ci_fallback_balance.py`` reports whether the halves take about the same time.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
# Three small files from this directory; any real tests would do.
SAMPLE = ["test_ci_params.py", "test_t11_imputation_did_drift.py", "test_t13_stacked_did_drift.py"]


def _collect(shard=None):
    """Node ids pytest collects from SAMPLE, with DIFF_DIFF_TEST_SHARD set only if given."""
    env = {k: v for k, v in os.environ.items() if k != "DIFF_DIFF_TEST_SHARD"}
    if shard is not None:
        env["DIFF_DIFF_TEST_SHARD"] = shard
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            *SAMPLE,
        ],
        cwd=TESTS,
        env=env,
        capture_output=True,
        text=True,
    )
    ids = {line for line in done.stdout.splitlines() if "::" in line}
    return done.returncode, ids, done.stdout + done.stderr


def _ids(shard=None):
    """Like _collect, but a failed or empty collection fails the test instead of comparing."""
    code, ids, out = _collect(shard)
    assert code == 0, out
    assert ids, out
    return ids


class TestShardHook:
    def test_halves_split_the_collection(self):
        code, everything, out = _collect()
        assert code == 0, out
        assert len(everything) > 10
        code1, first, out1 = _collect("1/2")
        code2, second, out2 = _collect("2/2")
        assert (code1, code2) == (0, 0), out1 + out2
        assert first and second
        assert first.isdisjoint(second)
        assert first | second == everything

    def test_the_split_is_the_same_on_every_run(self):
        assert _ids("1/2") == _ids("1/2")

    def test_one_part_keeps_everything(self):
        assert _ids("1/1") == _ids()

    @pytest.mark.parametrize("value", ["0/2", "3/2", "2/x", "x", "1/0", "/2"])
    def test_a_bad_value_is_a_usage_error(self, value):
        code, _, out = _collect(value)
        assert code == 4, out
        assert f"DIFF_DIFF_TEST_SHARD={value!r}" in out


# The script lives in the checkout. The Rust matrix jobs run a copy of tests/ without
# it; the pure Python fallback runs in the checkout, so these tests run there.
SCRIPT = TESTS.parent / "tools" / "ci_fallback_balance.py"


@pytest.fixture(scope="module")
def balance():
    if not SCRIPT.exists():
        pytest.skip("tools/ci_fallback_balance.py is not in this copy of the tests")
    spec = importlib.util.spec_from_file_location("ci_fallback_balance", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks the module up by name while the class is built.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def _junit(path, elapsed, tests=(), wrap=True):
    cases = "".join(
        f'<testcase classname="tests.test_x" name="{name}" time="{seconds}"/>'
        for name, seconds in tests
    )
    suite = f'<testsuite name="pytest" time="{elapsed}">{cases}</testsuite>'
    path.write_text(f"<testsuites>{suite}</testsuites>" if wrap else suite)
    return str(path)


class TestBalanceCheck:
    @pytest.fixture(autouse=True)
    def _no_live_summary(self, monkeypatch):
        # In CI these tests run inside the fallback job: fixture reports must not land in
        # its step summary, where they would read as real timings.
        monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    def _run(self, balance, tmp_path, first, second, *extra):
        return balance.main(
            [_junit(tmp_path / "a.xml", first), _junit(tmp_path / "b.xml", second), *extra]
        )

    @pytest.mark.parametrize(
        "first, second, limit, warns",
        [
            # The default, 0.65, which the nightly passes.
            (50, 50, (), False),
            (65, 35, (), False),
            (66, 34, (), True),
            # Exactly 65%, which float division puts a hair above 0.65.
            (666.965, 359.135, (), False),
            # Any other limit is compared the same way.
            (60, 40, ("--max-share", "0.60"), False),
            (61, 39, ("--max-share", "0.60"), True),
        ],
    )
    def test_the_limit(self, balance, tmp_path, capsys, first, second, limit, warns):
        # An uneven share never fails the job: the halves run on machines of different speed.
        assert self._run(balance, tmp_path, first, second, *limit) == 0
        out = capsys.readouterr().out
        assert "::error::" not in out
        assert ("::warning::" in out) == warns
        assert ("_SHARD_SALT" in out) == warns

    @pytest.mark.parametrize("first, second, half", [(66, 34, 1), (34, 66, 2)])
    def test_the_warning_names_the_larger_half(
        self, balance, tmp_path, capsys, first, second, half
    ):
        assert self._run(balance, tmp_path, first, second) == 0
        assert f"::warning::Fallback balance: half {half} takes 66.0%" in capsys.readouterr().out

    def test_a_tighter_limit(self, balance, tmp_path, capsys):
        assert self._run(balance, tmp_path, 55, 45, "--max-share", "0.5") == 0
        assert "::warning::" in capsys.readouterr().out

    @pytest.mark.parametrize("limit", ["nan", "0.4", "1.5", "inf"])
    def test_an_unusable_limit(self, balance, tmp_path, limit):
        # NaN would compare false and pass any split.
        with pytest.raises(SystemExit) as stop:
            self._run(balance, tmp_path, 99, 1, "--max-share", limit)
        assert stop.value.code == 2

    def test_the_report(self, balance, tmp_path, monkeypatch, capsys):
        summary = tmp_path / "summary.md"
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
        tests = [(f"test_{i}", i) for i in range(1, 8)]
        first = _junit(tmp_path / "a.xml", 600, tests)
        # A bare <testsuite> root, as some pytest versions write it.
        second = _junit(tmp_path / "b.xml", 540, [("test_heavy", 300)], wrap=False)
        assert balance.main([first, second]) == 0
        text = summary.read_text()
        assert capsys.readouterr().out == text + "\n"
        assert "Larger half: 52.6%" in text
        assert "| 1 | 10.0 min | 0.5 min |" in text
        # The 5 slowest of half 1, heaviest first, and no others.
        listed = [line for line in text.splitlines() if line.startswith("- ")]
        assert listed[:5] == [f"- {i} s `tests.test_x::test_{i}`" for i in (7, 6, 5, 4, 3)]
        assert "test_2`" not in text
        assert "- 300 s `tests.test_x::test_heavy`" in text

    @pytest.mark.parametrize(
        "elapsed, message",
        [
            ("0", "no elapsed time"),
            ("NaN", "not a finite, non-negative number"),
            ("-5", "not a finite, non-negative number"),
            ("inf", "not a finite, non-negative number"),
            ("soon", "not a finite, non-negative number"),
        ],
    )
    def test_unusable_times(self, balance, tmp_path, capsys, elapsed, message):
        assert self._run(balance, tmp_path, elapsed, elapsed) == 1
        assert message in capsys.readouterr().out

    def test_an_unusable_test_time(self, balance, tmp_path, capsys):
        first = _junit(tmp_path / "a.xml", 10, [("test_a", "NaN")])
        assert balance.main([first, _junit(tmp_path / "b.xml", 10)]) == 1
        assert "::error::" in capsys.readouterr().out

    def test_a_missing_file(self, balance, tmp_path, capsys):
        assert balance.main([_junit(tmp_path / "a.xml", 10), str(tmp_path / "gone.xml")]) == 1
        assert "file not found" in capsys.readouterr().out

    def test_bad_xml(self, balance, tmp_path, capsys):
        bad = tmp_path / "bad.xml"
        bad.write_text("<testsuites><testsuite")
        assert balance.main([_junit(tmp_path / "a.xml", 10), str(bad)]) == 1
        assert "cannot read the JUnit report" in capsys.readouterr().out
