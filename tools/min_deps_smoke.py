"""Smoke test of the installed diff-diff at its minimum numpy, pandas and scipy.

The test matrix installs the latest numpy, pandas and scipy, so the minimums declared in
pyproject.toml are otherwise never run. The Linux x64 floor job of rust-test.yml installs
the built wheel and the output of ``--pins`` into a fresh venv, then runs this script there.

``--pins`` prints ``numpy==X pandas==Y scipy==Z`` from the ``>=`` minimums in
pyproject.toml, so the pins cannot drift from the metadata. Without it, the script checks
that exactly those versions are installed, that the Rust backend is loaded, and that a
2x2 DiD with a known effect recovers it with no warning (a Rust-to-Python fallback warns).
"""

import argparse
import math
import re
import sys
import tomllib
import warnings
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
PACKAGES = ("numpy", "pandas", "scipy")


def parse_minimums(deps, source: str) -> dict:
    """{package: minimum version} for numpy, pandas and scipy from requirement strings."""
    found = {}
    for dep in deps:
        m = re.fullmatch(r"\s*([A-Za-z0-9_.-]+)\s*>=\s*([0-9][0-9.]*)\s*", dep)
        if m and m.group(1).lower() in PACKAGES:
            found[m.group(1).lower()] = m.group(2)
    missing = [p for p in PACKAGES if p not in found]
    if missing:
        raise SystemExit(f"no '>=' minimum in {source} for: {', '.join(missing)}")
    return found


def minimums(pyproject: Path = PYPROJECT) -> dict:
    """{package: minimum version} for numpy, pandas and scipy from [project] dependencies."""
    deps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
    return parse_minimums(deps, "pyproject.toml")


def is_minimum(installed: str, minimum: str) -> bool:
    """True when ``installed`` is exactly the release ``minimum`` names (``1.10`` matches
    ``1.10.0``); a pre-release, post-release, local or longer version does not match."""
    m = re.fullmatch(r"(\d+(?:\.\d+)*)", installed)
    if not m:
        return False

    def parts(v: str) -> list:
        nums = [int(x) for x in v.split(".")]
        while len(nums) > 1 and nums[-1] == 0:
            nums.pop()
        return nums

    return len(installed.split(".")) <= 3 and parts(installed) == parts(minimum)


def fixture_panel(np, pd):
    """A 2x2 panel whose DiD effect is exactly 2. Units are unbalanced (60 treated, 140
    control) and the noise is heteroskedastic (+/-0.375 for treated units, +/-0.125 for
    controls), balanced within each treatment-by-period cell. The cell means (and the
    ATT) are unchanged, and HC1, HC2 and the classical SE all differ."""
    n_treated, n = 60, 200  # even counts, so the noise cancels within each cell
    unit = np.repeat(np.arange(n), 2)
    post = np.tile([0, 1], n)
    treated = (unit < n_treated).astype(int)
    sign = np.where((unit + post) % 2 == 0, 1.0, -1.0)
    noise = np.where(treated == 1, 0.375, 0.125) * sign
    y = 1.0 + 0.5 * treated + 0.3 * post + 2.0 * treated * post + noise
    return pd.DataFrame({"y": y, "treated": treated, "post": post})


def hc1_se(np, df) -> float:
    """The interaction's HC1 standard error in closed form. The 2x2 model is saturated,
    so its residuals are deviations from the cell means and the HC0 variance of the
    difference in differences is the sum over the four cells of (sum of squared
    residuals) / n_cell^2; HC1 scales it by n / (n - 4). No matrix products, so no BLAS."""
    var = 0.0
    for _, y in df.groupby(["treated", "post"])["y"]:
        r = y.to_numpy(float) - y.mean()
        var += float((r**2).sum()) / len(r) ** 2
    n = len(df)
    return float(np.sqrt(var * n / (n - 4)))


def se_ok(se, expected) -> bool:
    """True for a finite SE within a relative 1e-8 of ``expected`` (a NaN fails)."""
    return math.isfinite(se) and abs(se - expected) <= 1e-8 * expected


def att_ok(att) -> bool:
    """True for a finite ATT within 1e-8 of 2 (a NaN fails)."""
    return math.isfinite(att) and abs(att - 2.0) <= 1e-8


def _counted(fn, name, calls):
    def wrapper(*args, **kwargs):
        calls.append(name)
        return fn(*args, **kwargs)

    return wrapper


def check() -> None:
    import os

    os.environ["DIFF_DIFF_BACKEND"] = "rust"  # fail on a broken extension, never fall back
    import numpy as np
    import pandas as pd
    import scipy

    import diff_diff as dd

    installed = {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}
    for pkg, low in minimums().items():
        if not is_minimum(installed[pkg], low):
            raise SystemExit(f"{pkg} {installed[pkg]} installed, expected the minimum {low}")
    # The installed wheel must carry the same minimums: pip reads the wheel's metadata,
    # not pyproject.toml.
    from importlib.metadata import requires

    wheel = parse_minimums(requires("diff-diff") or [], "the installed wheel's metadata")
    if wheel != minimums():
        raise SystemExit(f"wheel requires {wheel}, pyproject.toml {minimums()}")
    if not dd.HAS_RUST_BACKEND:
        raise SystemExit("the Rust backend is not loaded")

    # Count the calls into the Rust solvers, so a fit that quietly takes the Python
    # solver fails.
    import diff_diff.linalg as linalg

    calls = []
    for name in ("_rust_solve_ols", "_rust_solve_ols_chol"):
        fn = getattr(linalg, name)
        if fn is not None:
            setattr(linalg, name, _counted(fn, name, calls))

    df = fixture_panel(np, pd)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = dd.DifferenceInDifferences().fit(df, outcome="y", treatment="treated", post="post")
    if not calls:
        raise SystemExit("the fit did not call the Rust solver")
    if not att_ok(res.att):
        raise SystemExit(f"ATT {res.att!r}, expected 2.0")
    expected = hc1_se(np, df)
    if not se_ok(res.se, expected):
        raise SystemExit(f"SE {res.se!r}, expected the HC1 value {expected!r}")
    print("minimum dependencies:", ", ".join(f"{k} {v}" for k, v in installed.items()))
    print(f"Rust solver used ({calls[0]}); 2x2 DiD ATT = {res.att:.12f}, SE = {res.se:.6f}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test at the minimum dependencies.")
    parser.add_argument("--pins", action="store_true", help="print the pip pins and exit")
    args = parser.parse_args(argv)
    if args.pins:
        print(" ".join(f"{k}=={v}" for k, v in minimums().items()))
        return 0
    check()
    return 0


if __name__ == "__main__":
    sys.exit(main())
