"""
Pytest configuration and shared fixtures for diff-diff tests.

This module provides shared fixtures including lazy R availability checking
to avoid import-time subprocess latency.
"""

import hashlib
import math
import os
import subprocess
import sys

# Make tests/helpers/ importable without adding all of tests/ to sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "helpers"))

# Force non-interactive matplotlib backend before any test imports it.
# Prevents plt.show() from blocking the test suite on a GUI window.
os.environ.setdefault("MPLBACKEND", "Agg")

# The suite is not an analysis: a project ledger that is on for the folder it
# runs in must not record its fits. Set before anything imports diff_diff.
os.environ["DIFF_DIFF_LEDGER"] = "off"

import pytest

# =============================================================================
# Running Part of the Suite (DIFF_DIFF_TEST_SHARD)
# =============================================================================
# CI runs the pure Python fallback in two halves side by side
# (.github/workflows/rust-test.yml): DIFF_DIFF_TEST_SHARD=k/n keeps the tests whose
# name hashes to part k of n. A new test lands in either part at random, so the parts
# stay about even as the suite grows. When the "Fallback balance" job warns about the same
# half in most runs (one warning can be a slow machine), change _SHARD_SALT (every test is then assigned afresh), or shorten the
# heavy tests the job lists. Marking one slow takes it out of the fallback altogether.
_SHARD_SALT = "23"
_SHARD_ENV = "DIFF_DIFF_TEST_SHARD"
_SHARD_KEY = pytest.StashKey[tuple]()


def _parse_shard(value):
    """``"k/n"`` as ``(k, n)`` with ``1 <= k <= n``, else a usage error naming the value."""
    k, sep, n = value.partition("/")
    try:
        part, parts = int(k), int(n)
    except ValueError:
        part = parts = 0
    if sep != "/" or not 1 <= part <= parts:
        raise pytest.UsageError(
            f"{_SHARD_ENV}={value!r}: expected k/n with 1 <= k <= n, such as 1/2"
        )
    return part, parts


def _shard_of(nodeid, parts):
    """The part (0-based) a test belongs to: the same on every run and every worker."""
    digest = hashlib.md5(f"{_SHARD_SALT}:{nodeid}".encode(), usedforsecurity=False)
    return int(digest.hexdigest(), 16) % parts


def pytest_configure(config):
    value = os.environ.get(_SHARD_ENV, "")
    if value:
        config.stash[_SHARD_KEY] = _parse_shard(value)


def pytest_collection_modifyitems(config, items):
    shard = config.stash.get(_SHARD_KEY, None)
    if shard is None:
        return
    part, parts = shard
    keep, drop = [], []
    for item in items:
        (keep if _shard_of(item.nodeid, parts) == part - 1 else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


# =============================================================================
# R Availability Fixtures (Lazy Loading)
# =============================================================================

_r_available_cache = None


def _check_r_available() -> bool:
    """
    Check if R and required packages (did, jsonlite) are available (cached).

    This is called lazily when the r_available fixture is first used,
    not at module import time, to avoid subprocess latency during test collection.

    Returns
    -------
    bool
        True if R and required packages are available, False otherwise.
    """
    global _r_available_cache
    if _r_available_cache is None:
        # Allow environment override (matches DIFF_DIFF_BACKEND pattern)
        r_env = os.environ.get("DIFF_DIFF_R", "auto").lower()
        if r_env == "skip":
            _r_available_cache = False
        else:
            try:
                result = subprocess.run(
                    ["Rscript", "-e", "library(did); library(jsonlite); cat('OK')"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                _r_available_cache = result.returncode == 0 and "OK" in result.stdout
            except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                _r_available_cache = False
    return _r_available_cache


@pytest.fixture(scope="session")
def r_available():
    """
    Lazy check for R availability.

    This fixture is session-scoped and cached, so R availability is only
    checked once per test session, and only when a test actually needs it.

    Returns
    -------
    bool
        True if R and required packages (did, jsonlite) are available.
    """
    return _check_r_available()


@pytest.fixture
def require_r(r_available):
    """
    Skip test if R is not available.

    Use this fixture in tests that require R:

    ```python
    def test_comparison_with_r(require_r):
        # This test will be skipped if R is not available
        ...
    ```
    """
    if not r_available:
        pytest.skip("R or did package not available")


# =============================================================================
# R Availability Fixtures: DIDmultiplegtDYN (dCDH)
# =============================================================================
#
# Parallel cache + fixture for the de Chaisemartin-D'Haultfoeuille (dCDH)
# parity tests, which require the R package `DIDmultiplegtDYN` (CRAN v2.3.3+)
# rather than `did`. The fixture is independent so missing `DIDmultiplegtDYN`
# does not affect CallawaySantAnna parity tests, and vice versa.

_r_dcdh_available_cache = None


def _check_r_dcdh_available() -> bool:
    """
    Check if R and the DIDmultiplegtDYN package are available (cached).

    This is called lazily when the r_dcdh_available fixture is first used,
    not at module import time, to avoid subprocess latency during test
    collection.

    Honors the `DIFF_DIFF_R=skip` environment variable, matching the
    existing `_check_r_available` pattern, so users can force-skip all
    R-dependent tests in one place.

    Returns
    -------
    bool
        True if R and DIDmultiplegtDYN are available, False otherwise.
    """
    global _r_dcdh_available_cache
    if _r_dcdh_available_cache is None:
        r_env = os.environ.get("DIFF_DIFF_R", "auto").lower()
        if r_env == "skip":
            _r_dcdh_available_cache = False
        else:
            try:
                result = subprocess.run(
                    [
                        "Rscript",
                        "-e",
                        "library(DIDmultiplegtDYN); library(jsonlite); cat('OK')",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                _r_dcdh_available_cache = result.returncode == 0 and "OK" in result.stdout
            except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                _r_dcdh_available_cache = False
    return _r_dcdh_available_cache


@pytest.fixture(scope="session")
def r_dcdh_available():
    """
    Lazy check for R + DIDmultiplegtDYN availability.

    Session-scoped and cached. Independent of `r_available` so a missing
    `DIDmultiplegtDYN` does not affect tests that depend only on `did`.

    Returns
    -------
    bool
        True if R and DIDmultiplegtDYN are available.
    """
    return _check_r_dcdh_available()


@pytest.fixture
def require_r_dcdh(r_dcdh_available):
    """
    Skip test if R + DIDmultiplegtDYN is not available.

    Use this fixture in dCDH (de Chaisemartin-D'Haultfoeuille) parity
    tests that compare Python output to R `did_multiplegt_dyn`:

    ```python
    def test_dcdh_parity_with_r(require_r_dcdh):
        # Skipped when R or DIDmultiplegtDYN missing
        ...
    ```
    """
    if not r_dcdh_available:
        pytest.skip("R or DIDmultiplegtDYN package not available")


# =============================================================================
# CI Performance: Backend-Aware Parameter Scaling
# =============================================================================

from diff_diff._backend import HAS_RUST_BACKEND

_PURE_PYTHON_MODE = (
    os.environ.get("DIFF_DIFF_BACKEND", "auto").lower() == "python" or not HAS_RUST_BACKEND
)


class CIParams:
    """Scale test parameters in pure Python mode for CI performance.

    When Rust backend is available, all values pass through unchanged.
    In pure Python mode, bootstrap iterations and LOOCV grids are scaled
    down to reduce CI time while preserving code path coverage.
    """

    @staticmethod
    def bootstrap(n: int, *, min_n: int = 11) -> int:
        """Scale bootstrap iterations. Guaranteed monotonic: bootstrap(n+1) >= bootstrap(n).

        Use a larger min_n for tests comparing analytical vs bootstrap SEs,
        which need more iterations for stable convergence.
        In pure Python mode, min_n is capped at 49 to keep CI fast.
        """
        if not _PURE_PYTHON_MODE or n <= 10:
            return n
        effective_min = min(min_n, 49)
        return min(n, max(effective_min, int(math.sqrt(n) * 1.6)))

    @staticmethod
    def grid(values: list) -> list:
        """Scale TROP lambda grids. Keeps first, middle, last for grids > 3 elements."""
        if not _PURE_PYTHON_MODE or len(values) <= 3:
            return values
        return [values[0], values[len(values) // 2], values[-1]]


@pytest.fixture(scope="session")
def ci_params():
    """Backend-aware parameter scaling for CI performance."""
    return CIParams()


# =============================================================================
# NaN Inference Assertion Helper
# =============================================================================

import numpy as np


def assert_nan_inference(inference_dict):
    """Assert ALL inference fields are NaN-consistent when SE is non-finite or <= 0.

    Use this helper to validate that when SE is undefined, ALL downstream
    inference fields are NaN (not zero, not some valid-looking number).

    Parameters
    ----------
    inference_dict : dict
        Dictionary with keys: ``se``, ``t_stat``, ``p_value``, ``conf_int``
        where ``conf_int`` is a 2-tuple ``(ci_lower, ci_upper)``.

    Raises
    ------
    AssertionError
        If any inference field is not NaN when it should be.
    """
    se = inference_dict["se"]
    assert not (np.isfinite(se) and se > 0), (
        f"assert_nan_inference called but SE={se} is finite and positive. "
        "This helper is for validating NaN propagation when SE is invalid."
    )
    assert np.isnan(
        inference_dict["t_stat"]
    ), f"t_stat should be NaN when SE={se}, got {inference_dict['t_stat']}"
    assert np.isnan(
        inference_dict["p_value"]
    ), f"p_value should be NaN when SE={se}, got {inference_dict['p_value']}"
    ci = inference_dict["conf_int"]
    assert np.isnan(ci[0]), f"ci_lower should be NaN when SE={se}, got {ci[0]}"
    assert np.isnan(ci[1]), f"ci_upper should be NaN when SE={se}, got {ci[1]}"


@pytest.fixture
def require_lwdid():
    """Skip test if lwdid package not installed (optional for equivalence tests)."""
    pytest.importorskip("lwdid", reason="lwdid package required for equivalence tests")


def paired_clusters(noise, weighted=False, n_clusters=40):
    """Clusters whose levels differ by far more than the noise, with exact SEs.

    Two rows per cluster, d = 0 and d = 1, share a level, so the levels cancel
    from the slope on d: a cluster's influence on it is w_g * e_g / sum(w), with
    e_g its own d-effect. Returns X, y, cluster ids, weights (None if not
    ``weighted``) and the exact CR1 and CR2 standard errors of the slope.
    """
    g = np.arange(n_clusters)
    w = np.where(g % 2, 1.0, 2.0) if weighted else np.ones(n_clusters)
    share = w / w.sum()
    e = noise * np.random.default_rng(0).normal(size=n_clusters)
    e -= share @ e
    X = np.tile([[1.0, 0.0], [1.0, 1.0]], (n_clusters, 1))
    level = 5.0 * (g - n_clusters / 2)
    y = np.column_stack([level, level + 2.0 + e]).ravel()
    n = 2 * n_clusters
    cr1 = n_clusters / (n_clusters - 1) * (n - 1) / (n - 2) * np.sum((share * e) ** 2)
    # Each cluster's leverage block is share_g times the identity.
    cr2 = np.sum((share * e) ** 2 / (1 - 2 * share + np.sum(share**2)))
    weights = np.repeat(w, 2) if weighted else None
    return X, y, np.repeat(g, 2), weights, np.sqrt(cr1), np.sqrt(cr2)


def weight_derivatives(att, n, step=1e-3):
    """Derivative of an estimate in the relative weight of each unit, shape ``(n, ...)``.

    ``att`` maps a vector of ``n`` relative weights to the estimate, or to several.
    """
    slopes = []
    for i in range(n):
        up, down = np.ones(n), np.ones(n)
        up[i] += step
        down[i] -= step
        slopes.append((np.asarray(att(up)) - np.asarray(att(down))) / (2 * step))
    return np.array(slopes, dtype=float)


def derivative_se(att, n, step=1e-3):
    """SE from the derivative of an estimate in the weight of each unit.

    An influence function is that derivative (times n), so this checks an analytical SE
    without using its formula. ``att`` maps a weight vector of length ``n`` to the estimate.
    """
    return float(np.sqrt(np.sum(np.square(weight_derivatives(att, n, step)))))


def assert_clipping_binds(x, treated, trim, weights=None):
    """Clipping at ``trim`` changes some fitted propensities, not all, and none is on the bound.

    On the bound the estimate has a kink, so there is no derivative to compare with.
    Returns the fitted propensities.
    """
    from diff_diff.linalg import solve_logit

    treated = np.asarray(treated, dtype=float)
    ps = solve_logit(
        np.asarray(x, dtype=float).reshape(len(treated), -1), treated, weights=weights
    )[1]
    clipped = (ps < trim) | (ps > 1 - trim)
    assert 0 < clipped.sum() < len(ps)
    assert min(np.abs(ps - trim).min(), np.abs(ps - 1 + trim).min()) > 1e-5
    return ps
