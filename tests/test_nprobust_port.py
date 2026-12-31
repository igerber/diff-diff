"""Unit tests for the private port in ``diff_diff._nprobust_port``.

These tests exercise the internal helpers directly (``kernel_W``,
``qrXXinv``, ``lprobust_bw``, etc.) so that when an end-to-end parity
test in ``tests/test_bandwidth_selector.py`` drifts, the root cause is
localised to a single helper.
"""

from __future__ import annotations

import numpy as np
import pytest

from diff_diff._nprobust_port import (
    NPROBUST_SHA,
    NPROBUST_VERSION,
    kernel_W,
    lprobust_bw,
    qrXXinv,
)

# =============================================================================
# Metadata
# =============================================================================


def test_pinned_nprobust_version():
    assert NPROBUST_VERSION == "0.5.0"
    assert NPROBUST_SHA == "36e4e532d2f7d23d4dc6e162575cca79e0927cda"


# =============================================================================
# kernel_W (W.fun port)
# =============================================================================


class TestKernelW:
    def test_epa_symmetric(self):
        u = np.array([-0.7, -0.3, 0.0, 0.3, 0.7])
        w = kernel_W(u, "epa")
        # Symmetric around 0.
        np.testing.assert_allclose(w, w[::-1], atol=1e-14, rtol=1e-14)
        # k(0) = 0.75.
        assert w[2] == pytest.approx(0.75)
        # Zero at |u| = 1.
        assert kernel_W(np.array([1.0, -1.0]), "epa")[0] == pytest.approx(0.0)
        # Zero outside.
        assert kernel_W(np.array([1.5, -1.5]), "epa")[0] == 0.0

    def test_epa_nonneg_matches_one_sided_phase1a(self):
        """For u >= 0, nprobust symmetric epa = Phase 1a one-sided epa."""
        from diff_diff.local_linear import epanechnikov_kernel

        u = np.linspace(0.0, 1.0, 20)
        assert np.allclose(kernel_W(u, "epa"), epanechnikov_kernel(u))

    def test_uniform(self):
        u = np.array([-0.9, 0.0, 0.5, 1.0, 1.1])
        w = kernel_W(u, "uni")
        assert w[0] == 0.5
        assert w[1] == 0.5
        assert w[2] == 0.5
        assert w[3] == 0.5  # |u|=1 is inside
        assert w[4] == 0.0  # |u|>1 is outside

    def test_triangular(self):
        u = np.array([-0.3, 0.0, 0.7, 1.0, 1.5])
        w = kernel_W(u, "tri")
        assert w[0] == pytest.approx(0.7)
        assert w[1] == pytest.approx(1.0)
        assert w[2] == pytest.approx(0.3)
        assert w[3] == pytest.approx(0.0)
        assert w[4] == 0.0

    def test_gaussian(self):
        from scipy.stats import norm

        u = np.array([-1.0, 0.0, 1.0, 2.0])
        np.testing.assert_allclose(kernel_W(u, "gau"), norm.pdf(u), atol=1e-14)

    def test_unknown_kernel_raises(self):
        with pytest.raises(ValueError, match="Unknown kernel"):
            kernel_W(np.array([0.5]), "cosine")


# =============================================================================
# qrXXinv (chol2inv(chol(crossprod(.))) port)
# =============================================================================


class TestQrXXinv:
    def test_matches_numpy_inverse(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 5))
        expected = np.linalg.inv(X.T @ X)
        actual = qrXXinv(X)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)

    def test_symmetric_output(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(30, 3))
        A = qrXXinv(X)
        np.testing.assert_allclose(A, A.T, atol=1e-14, rtol=1e-14)

    def test_identity_for_orthonormal_input(self):
        # If X has orthonormal columns, X.T @ X = I, so inverse = I.
        X = np.eye(4)[:, :3]
        np.testing.assert_allclose(qrXXinv(X), np.eye(3), atol=1e-14, rtol=1e-14)


# =============================================================================
# lprobust_bw: single-stage parity against the golden JSON
# =============================================================================


def _precompute_for_test(x):
    """Helper that sorts and builds dups/dupsid."""
    from diff_diff._nprobust_port import _precompute_nn_duplicates

    order = np.argsort(x)
    x_sorted = x[order]
    dups, dupsid = _precompute_nn_duplicates(x_sorted)
    return order, x_sorted, dups, dupsid


class TestLprobustBwStageD1:
    """First Stage-2 call (C.d1 with o=q+1=3, nu=q+1=3, o_B=q+2=4).

    Uses the DGP 1 golden values as reference. The c_bw input must
    match R's clipped value, which is the raw rule-of-thumb bandwidth
    when bwcheck does not bind (true for DGP 1 at G=2000).
    """

    def _setup(self):
        import json
        from pathlib import Path

        golden_path = (
            Path(__file__).resolve().parents[1]
            / "benchmarks"
            / "data"
            / "nprobust_mse_dpi_golden.json"
        )
        if not golden_path.exists():
            pytest.skip(
                "Golden values file not found; "
                "run: Rscript benchmarks/R/generate_nprobust_golden.R"
            )
        with golden_path.open() as f:
            golden = json.load(f)
        dgp = golden["dgp1"]
        d = np.array(dgp["d"], dtype=np.float64)
        y = np.array(dgp["y"], dtype=np.float64)
        _, d_sorted, dups, dupsid = _precompute_for_test(d)
        order = np.argsort(d)
        y_sorted = y[order]
        c_bw = float(dgp["c_bw"])
        range_ = float(d_sorted.max() - d_sorted.min())
        return d_sorted, y_sorted, dups, dupsid, c_bw, range_, dgp["stage_d1"]

    def test_V_matches(self):
        d, y, dups, dupsid, c_bw, range_, stage = self._setup()
        C_d1 = lprobust_bw(
            y,
            d,
            None,
            0.0,
            o=3,
            nu=3,
            o_B=4,
            h_V=c_bw,
            h_B1=range_,
            h_B2=range_,
            scale=0.0,
            vce="nn",
            nnmatch=3,
            kernel="epa",
            dups=dups,
            dupsid=dupsid,
        )
        assert C_d1.V == pytest.approx(stage["V"], rel=0.01)

    def test_B1_matches(self):
        d, y, dups, dupsid, c_bw, range_, stage = self._setup()
        C_d1 = lprobust_bw(
            y,
            d,
            None,
            0.0,
            o=3,
            nu=3,
            o_B=4,
            h_V=c_bw,
            h_B1=range_,
            h_B2=range_,
            scale=0.0,
            vce="nn",
            nnmatch=3,
            kernel="epa",
            dups=dups,
            dupsid=dupsid,
        )
        assert C_d1.B1 == pytest.approx(stage["B1"], rel=0.01)

    def test_B2_matches(self):
        d, y, dups, dupsid, c_bw, range_, stage = self._setup()
        C_d1 = lprobust_bw(
            y,
            d,
            None,
            0.0,
            o=3,
            nu=3,
            o_B=4,
            h_V=c_bw,
            h_B1=range_,
            h_B2=range_,
            scale=0.0,
            vce="nn",
            nnmatch=3,
            kernel="epa",
            dups=dups,
            dupsid=dupsid,
        )
        assert C_d1.B2 == pytest.approx(stage["B2"], rel=0.01)

    def test_R_is_zero_when_scale_zero(self):
        d, y, dups, dupsid, c_bw, range_, _stage = self._setup()
        C_d1 = lprobust_bw(
            y,
            d,
            None,
            0.0,
            o=3,
            nu=3,
            o_B=4,
            h_V=c_bw,
            h_B1=range_,
            h_B2=range_,
            scale=0.0,
            vce="nn",
            nnmatch=3,
            kernel="epa",
            dups=dups,
            dupsid=dupsid,
        )
        # With scale=0, BWreg is never computed -> R stays 0.
        assert C_d1.R == 0.0


# =============================================================================
# lpbwselect_mse_dpi: input validation on the advanced-use entry point
# =============================================================================


class TestLpbwselectMseDpiValidation:
    """The public wrapper is restricted to the HAD surface; the port is
    the advertised advanced-use entry point. It must enforce its own
    shape / emptiness / finiteness contract -- silently truncating a
    longer y or cluster through sort-index reindexing would be a real
    bug."""

    def test_mismatched_shapes_raise(self):
        from diff_diff._nprobust_port import lpbwselect_mse_dpi

        x = np.array([0.1, 0.2, 0.3])
        y = np.array([1.0, 2.0, 3.0, 4.0])  # length 4 != 3
        with pytest.raises(ValueError, match="same 1-D shape"):
            lpbwselect_mse_dpi(y, x, eval_point=0.0)

    def test_longer_y_silent_truncation_rejected(self):
        """Regression: len(y) > len(x) previously got truncated via
        the sort-indexer under vce='nn'. Must now raise."""
        from diff_diff._nprobust_port import lpbwselect_mse_dpi

        rng = np.random.default_rng(0)
        x = rng.uniform(0.0, 1.0, size=100)
        y = rng.normal(size=200)  # twice the length
        with pytest.raises(ValueError, match="same 1-D shape"):
            lpbwselect_mse_dpi(y, x, eval_point=0.0, vce="nn")

    def test_cluster_wrong_length_rejected(self):
        from diff_diff._nprobust_port import lpbwselect_mse_dpi

        rng = np.random.default_rng(0)
        x = rng.uniform(0.0, 1.0, size=100)
        y = rng.normal(size=100)
        cluster = np.arange(50)  # wrong length
        with pytest.raises(ValueError, match="cluster must have"):
            lpbwselect_mse_dpi(y, x, cluster=cluster, eval_point=0.0)

    def test_empty_direct_port_input_rejected(self):
        from diff_diff._nprobust_port import lpbwselect_mse_dpi

        x = np.array([], dtype=np.float64)
        y = np.array([], dtype=np.float64)
        with pytest.raises(ValueError, match="non-empty"):
            lpbwselect_mse_dpi(y, x, eval_point=0.0)

    def test_non_finite_x_rejected(self):
        from diff_diff._nprobust_port import lpbwselect_mse_dpi

        x = np.array([0.1, np.nan, 0.3])
        y = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="x contains non-finite"):
            lpbwselect_mse_dpi(y, x, eval_point=0.0)

    def test_non_finite_y_rejected(self):
        from diff_diff._nprobust_port import lpbwselect_mse_dpi

        x = np.array([0.1, 0.2, 0.3])
        y = np.array([1.0, np.inf, 3.0])
        with pytest.raises(ValueError, match="y contains non-finite"):
            lpbwselect_mse_dpi(y, x, eval_point=0.0)

    def test_non_finite_eval_point_rejected(self):
        from diff_diff._nprobust_port import lpbwselect_mse_dpi

        rng = np.random.default_rng(0)
        x = rng.uniform(0.0, 1.0, size=100)
        y = rng.normal(size=100)
        with pytest.raises(ValueError, match="eval_point"):
            lpbwselect_mse_dpi(y, x, eval_point=np.nan)

    def test_missing_cluster_id_rejected_nan(self):
        """Missing (NaN) cluster IDs must be rejected, not silently
        dropped from block grouping (cluster == c is False for NaN).
        Deviates from nprobust's complete-case filter -- documented
        in the module docstring."""
        from diff_diff._nprobust_port import lpbwselect_mse_dpi

        rng = np.random.default_rng(0)
        x = rng.uniform(0.0, 1.0, size=100)
        y = rng.normal(size=100)
        cluster = np.arange(100, dtype=np.float64)
        cluster[7] = np.nan
        cluster[42] = np.nan
        with pytest.raises(ValueError, match="missing values"):
            lpbwselect_mse_dpi(y, x, cluster=cluster, eval_point=0.0)

    def test_missing_cluster_id_rejected_none(self):
        """``None`` sentinel in an object-dtype cluster array must
        also be rejected."""
        from diff_diff._nprobust_port import lpbwselect_mse_dpi

        rng = np.random.default_rng(0)
        x = rng.uniform(0.0, 1.0, size=10)
        y = rng.normal(size=10)
        cluster = np.array([1, 2, None, 3, 4, 5, 6, 7, 8, 9], dtype=object)
        with pytest.raises(ValueError, match="missing values"):
            lpbwselect_mse_dpi(y, x, cluster=cluster, eval_point=0.0)


# =============================================================================
# lprobust_vce clustered branch: port fidelity vs R source
# =============================================================================


class TestLprobustVceClustered:
    """Pin the clustered lprobust_vce result against the R source
    formula. R's lprobust.vce (npfunctions.R:165-185) returns M (the
    sum over clusters of outer products of sum-of-scores), NOT a
    finite-sample-scaled M. An earlier port mistakenly returned
    ``w * M``; this test is the regression anchor."""

    def test_clustered_meat_matches_unscaled_sum(self):
        from diff_diff._nprobust_port import lprobust_vce

        rng = np.random.default_rng(123)
        n, k = 40, 3
        RX = rng.normal(size=(n, k))
        res = rng.normal(size=(n, 1))
        cluster = np.repeat(np.arange(10), 4)

        # Manual computation: M = sum_g (X_g' r_g) outer (X_g' r_g),
        # with NO ((n-1)/(n-k))*(g/(g-1)) scaling.
        expected = np.zeros((k, k), dtype=np.float64)
        for c in np.unique(cluster):
            ind = cluster == c
            v = RX[ind].T @ res[ind].ravel()
            expected += np.outer(v, v)

        actual = lprobust_vce(RX, res, cluster)
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)

    def test_clustered_is_symmetric(self):
        """The meat is a sum of outer products of rank-1 vectors and
        must be symmetric."""
        from diff_diff._nprobust_port import lprobust_vce

        rng = np.random.default_rng(7)
        n, k = 30, 4
        RX = rng.normal(size=(n, k))
        res = rng.normal(size=(n, 1))
        cluster = np.array([0] * 10 + [1] * 10 + [2] * 10)
        M = lprobust_vce(RX, res, cluster)
        np.testing.assert_allclose(M, M.T, atol=1e-14, rtol=1e-14)

    def test_clustered_end_to_end_through_lprobust_bw(self):
        """Smoke test: a clustered call through lpbwselect_mse_dpi
        completes and returns finite stage bandwidths. Pins that the
        clustered DPI path exercises lprobust_vce -> lprobust_bw ->
        driver without rank / shape / indexing crashes."""
        from diff_diff._nprobust_port import lpbwselect_mse_dpi

        rng = np.random.default_rng(20260419)
        G = 500
        d = rng.uniform(0.0, 1.0, size=G)
        y = d + d**2 + rng.normal(0, 0.3, size=G)
        # 50 clusters, balanced.
        cluster = np.repeat(np.arange(50), G // 50)
        res = lpbwselect_mse_dpi(
            y,
            d,
            cluster=cluster,
            eval_point=0.0,
            p=1,
            deriv=0,
            kernel="epa",
            vce="nn",
        )
        assert np.isfinite(res.h_mse_dpi)
        assert res.h_mse_dpi > 0.0
        assert np.isfinite(res.c_bw)
        assert res.c_bw > 0.0


# =============================================================================
# lprobust single-eval (Phase 1c: lprobust.R:177-246 port)
# =============================================================================
#
# Port-level parity tests. Exercise lprobust() directly with R-supplied
# bandwidths so drift is localized to the single-eval math (Q.q, beta.bc,
# CCT-2014 robust variance), not the bandwidth-selection pipeline. Wrapper-
# level parity lives in tests/test_bias_corrected_lprobust.py.


def _load_lprobust_golden():
    """Skip if benchmarks/ is absent (CI isolated-install path)."""
    import json
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "data"
        / "nprobust_lprobust_golden.json"
    )
    if not path.exists():
        pytest.skip(
            "Golden values file not found; "
            "run: Rscript benchmarks/R/generate_nprobust_lprobust_golden.R"
        )
    with path.open() as f:
        return json.load(f)


@pytest.fixture(scope="module")
def lprobust_golden():
    return _load_lprobust_golden()


class TestLprobustSingleEval:
    """Parity and behavioral tests for the single-eval-point port of
    nprobust::lprobust (lprobust.R:177-246).

    Cluster parity here is ORTHOGONAL to the wrapper-level clustered test
    in test_bias_corrected_lprobust.py: this class exercises the port
    (lprobust_vce cluster branch -> Q.q -> V.Y.bc), while the wrapper test
    verifies the public API's cluster contract (NaN rejection, vce+cluster
    interactions).
    """

    def _dgp(self, golden, name):
        g = golden[name]
        return (
            np.asarray(g["d"], dtype=np.float64),
            np.asarray(g["y"], dtype=np.float64),
            g,
        )

    def test_lprobust_dgp1_parity(self, lprobust_golden):
        from diff_diff._nprobust_port import lprobust

        d, y, g = self._dgp(lprobust_golden, "dgp1")
        res = lprobust(
            y,
            d,
            eval_point=0.0,
            h=g["h"],
            b=g["b"],
            p=1,
            q=2,
            deriv=0,
            kernel="epa",
            vce="nn",
        )
        # Tiered tolerances per plan commit criterion #1.
        np.testing.assert_allclose(res.tau_cl, g["tau_cl"], atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(res.se_cl, g["se_cl"], atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(res.tau_bc, g["tau_bc"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(res.se_rb, g["se_rb"], atol=1e-12, rtol=1e-12)
        assert res.n_used == int(g["n_used"])

    def test_lprobust_dgp2_parity(self, lprobust_golden):
        from diff_diff._nprobust_port import lprobust

        d, y, g = self._dgp(lprobust_golden, "dgp2")
        res = lprobust(
            y,
            d,
            eval_point=0.0,
            h=g["h"],
            b=g["b"],
            p=1,
            q=2,
            deriv=0,
            kernel="epa",
            vce="nn",
        )
        np.testing.assert_allclose(res.tau_cl, g["tau_cl"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(res.se_cl, g["se_cl"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(res.tau_bc, g["tau_bc"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(res.se_rb, g["se_rb"], atol=1e-12, rtol=1e-12)

    def test_lprobust_dgp3_parity(self, lprobust_golden):
        from diff_diff._nprobust_port import lprobust

        d, y, g = self._dgp(lprobust_golden, "dgp3")
        res = lprobust(
            y,
            d,
            eval_point=0.0,
            h=g["h"],
            b=g["b"],
            p=1,
            q=2,
            deriv=0,
            kernel="epa",
            vce="nn",
        )
        np.testing.assert_allclose(res.tau_cl, g["tau_cl"], atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(res.se_cl, g["se_cl"], atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(res.tau_bc, g["tau_bc"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(res.se_rb, g["se_rb"], atol=1e-12, rtol=1e-12)

    def test_lprobust_manual_bandwidths_rho_1(self):
        """Smoke test that lprobust runs with user-supplied h == b == 0.3."""
        from diff_diff._nprobust_port import lprobust

        rng = np.random.default_rng(20260420)
        G = 1000
        d = rng.uniform(0.0, 1.0, G)
        y = d + d**2 + rng.normal(0, 0.5, G)
        res = lprobust(
            y, d, eval_point=0.0, h=0.3, b=0.3, p=1, q=2, deriv=0, kernel="epa", vce="nn"
        )
        assert np.isfinite(res.tau_cl)
        assert np.isfinite(res.tau_bc)
        assert res.se_cl > 0
        assert res.se_rb > 0
        assert res.h == 0.3
        assert res.b == 0.3

    def test_lprobust_cluster_parity(self, lprobust_golden):
        """Port-level clustered parity. DGP 4 uses manual h=b=0.3 to sidestep
        an nprobust-internal singleton-cluster bug in mse-dpi pilot fits.
        """
        from diff_diff._nprobust_port import lprobust

        g = lprobust_golden["dgp4"]
        d = np.asarray(g["d"], dtype=np.float64)
        y = np.asarray(g["y"], dtype=np.float64)
        cluster = np.asarray(g["cluster"])
        res = lprobust(
            y,
            d,
            eval_point=0.0,
            h=g["h"],
            b=g["b"],
            p=1,
            q=2,
            deriv=0,
            kernel="epa",
            vce="nn",
            cluster=cluster,
        )
        # Cluster IDs happen to match R's first-appearance order here (IDs
        # are already sequential 1..50), so bit-parity is achievable.
        np.testing.assert_allclose(res.tau_cl, g["tau_cl"], atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(res.tau_bc, g["tau_bc"], atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(res.se_cl, g["se_cl"], atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(res.se_rb, g["se_rb"], atol=1e-14, rtol=1e-14)

    def test_lprobust_bwcheck_clip_floor(self):
        """Sparse-ish data where requested h is below the 21st-NN
        distance should clip up to bw.min."""
        from diff_diff._nprobust_port import lprobust

        rng = np.random.default_rng(7)
        G = 100
        d = np.abs(rng.normal(0, 1, G))  # few obs near 0
        y = d + rng.normal(0, 0.5, G)
        # Very small h; bwcheck should float it up.
        res = lprobust(
            y,
            d,
            eval_point=0.0,
            h=0.001,
            b=0.001,
            p=1,
            q=2,
            deriv=0,
            kernel="epa",
            vce="nn",
            bwcheck=21,
        )
        # Bandwidth must have been floored — original 0.001 will not hold.
        assert res.h > 0.001
        assert res.b > 0.001
        # The floor is the 21st-NN distance to boundary 0; must be positive.
        sorted_dists = np.sort(np.abs(d - 0.0))
        expected_floor = sorted_dists[20]
        assert res.h == pytest.approx(expected_floor, rel=1e-14)

    def test_lprobust_shifted_boundary_dgp5(self, lprobust_golden):
        """Parity at a non-zero boundary (Design 1 continuous-near-d_lower)."""
        from diff_diff._nprobust_port import lprobust

        g = lprobust_golden["dgp5"]
        d = np.asarray(g["d"], dtype=np.float64)
        y = np.asarray(g["y"], dtype=np.float64)
        res = lprobust(
            y,
            d,
            eval_point=g["eval_point_override"],
            h=g["h"],
            b=g["b"],
            p=1,
            q=2,
            deriv=0,
            kernel="epa",
            vce="nn",
        )
        np.testing.assert_allclose(res.tau_cl, g["tau_cl"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(res.tau_bc, g["tau_bc"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(res.se_cl, g["se_cl"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(res.se_rb, g["se_rb"], atol=1e-12, rtol=1e-12)

    def test_lprobust_cluster_object_none_raises(self):
        """Port-level: object-dtype cluster with None sentinel is rejected.
        Mirror of the wrapper test; pins that `_cluster_has_missing` fires
        inside the direct port entry point too (CI review PR #340
        follow-up P1)."""
        from diff_diff._nprobust_port import lprobust

        rng = np.random.default_rng(0)
        G = 200
        d = rng.uniform(0.0, 1.0, G)
        y = d + rng.normal(0, 0.3, G)
        cluster = np.array([i // 10 if i != 5 else None for i in range(G)], dtype=object)
        with pytest.raises(ValueError, match="cluster contains missing"):
            lprobust(y, d, eval_point=0.0, h=0.3, b=0.3, cluster=cluster)

    def test_lprobust_cluster_object_nan_raises(self):
        """Port-level: object-dtype cluster with np.nan is rejected."""
        from diff_diff._nprobust_port import lprobust

        rng = np.random.default_rng(0)
        G = 200
        d = rng.uniform(0.0, 1.0, G)
        y = d + rng.normal(0, 0.3, G)
        cluster = np.array([i // 10 if i != 5 else np.nan for i in range(G)], dtype=object)
        with pytest.raises(ValueError, match="cluster contains missing"):
            lprobust(y, d, eval_point=0.0, h=0.3, b=0.3, cluster=cluster)

    def test_lprobust_h_gt_b_selects_h_window(self):
        """When h > b, the active window is ind.h (lprobust.R:182 conditional
        replacement), not a union of ind.h and ind.b."""
        from diff_diff._nprobust_port import lprobust

        rng = np.random.default_rng(42)
        G = 800
        d = rng.uniform(0.0, 1.0, G)
        y = d + rng.normal(0, 0.3, G)
        # h = 0.4 > b = 0.2 -> active window = ind.h (the larger window).
        # Expected n_used = count of obs within kernel support of h-window,
        # which for epa is 0 <= (d - 0)/h <= 1 => 0 <= d <= h.
        h = 0.4
        b = 0.2
        res = lprobust(
            y, d, eval_point=0.0, h=h, b=b, p=1, q=2, deriv=0, kernel="epa", vce="nn", bwcheck=None
        )
        # Post-sort d; ind.h = (|d|/h <= 1) & (d <= h) => d in [0, h].
        sorted_d = np.sort(d)
        # Relaxed: assert n_used > sum of b-window (which is smaller).
        expected_n_b = int(np.sum((np.abs(sorted_d) / b <= 1)))
        assert res.n_used > expected_n_b, (
            f"h > b should select the wider h-window: n_used={res.n_used} "
            f"should exceed b-window count ({expected_n_b})"
        )


# =============================================================================
# Weighted lprobust (Phase 4.5 survey support)
# =============================================================================


class TestWeightedLprobust:
    """Validation harness for weighted ``lprobust`` (Phase 4.5 A).

    nprobust 0.5.0 has no weight argument, and its 1.0.0 ``weights`` have not
    been compared with this port; the uniform-weights bit-parity
    against the unweighted path is the primary regression lock. Informative-
    weight behavior is validated via MC oracle tests in ``test_had_mc.py``
    and parity with a weighted ``lm`` fit in R of the raw local linear in
    ``test_np_npreg_weighted_parity.py``.
    """

    def _panel(self, seed=42, n=200):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1.0, 1.0, n)
        y = 2.0 * x + 0.3 * x**2 + rng.normal(0.0, 0.25, n)
        return x, y

    def test_uniform_weights_bit_parity(self):
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel()
        base = lprobust(y, x, eval_point=0.0, h=0.4, b=0.4)
        w1 = lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, weights=np.ones(x.size))
        np.testing.assert_allclose(w1.tau_cl, base.tau_cl, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(w1.tau_bc, base.tau_bc, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(w1.se_cl, base.se_cl, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(w1.se_rb, base.se_rb, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(w1.V_Y_cl, base.V_Y_cl, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(w1.V_Y_bc, base.V_Y_bc, atol=1e-14, rtol=1e-14)
        assert w1.n_used == base.n_used

    def test_uniform_weights_bit_parity_hc1(self):
        """vce='hc1' threads weights through the hat-matrix hii term
        (line 1276). Confirm bit-parity under w=ones for 'hc1' as well."""
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel()
        base = lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, vce="hc1")
        w1 = lprobust(
            y,
            x,
            eval_point=0.0,
            h=0.4,
            b=0.4,
            vce="hc1",
            weights=np.ones(x.size),
        )
        np.testing.assert_allclose(w1.tau_bc, base.tau_bc, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(w1.se_rb, base.se_rb, atol=1e-14, rtol=1e-14)

    def test_nontrivial_weights_change_estimate(self):
        """Sanity check: under informative weights, the weighted estimate
        differs from unweighted (weight mechanism has teeth)."""
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel()
        base = lprobust(y, x, eval_point=0.0, h=0.4, b=0.4)
        w = np.exp(-np.abs(x) * 2.0)  # upweight near boundary
        r_w = lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, weights=w)
        assert not np.isclose(r_w.tau_bc, base.tau_bc, atol=1e-6)

    def test_negative_weights_reject(self):
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel()
        w = np.ones(x.size)
        w[0] = -0.5
        with pytest.raises(ValueError, match="non-negative"):
            lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, weights=w)

    def test_nan_weights_reject(self):
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel()
        w = np.ones(x.size)
        w[0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, weights=w)

    def test_inf_weights_reject(self):
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel()
        w = np.ones(x.size)
        w[0] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, weights=w)

    def test_zero_sum_weights_reject(self):
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel()
        with pytest.raises(ValueError, match="sum to zero"):
            lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, weights=np.zeros(x.size))

    def test_weights_length_mismatch(self):
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel()
        with pytest.raises(ValueError, match="weights length"):
            lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, weights=np.ones(x.size - 1))

    def test_zero_weight_observations_drop_from_window(self):
        """Observations with weights[i]=0 filter out via combined ``w>0``
        selector, matching filtering the data first and re-fitting."""
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel(n=100)
        in_window = np.abs(x) < 0.3
        drop_idx = np.where(in_window)[0][:5]
        w = np.ones(x.size)
        w[drop_idx] = 0.0
        r_w = lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, weights=w)
        mask = w > 0
        r_ref = lprobust(y[mask], x[mask], eval_point=0.0, h=0.4, b=0.4)
        np.testing.assert_allclose(r_w.tau_bc, r_ref.tau_bc, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(r_w.se_rb, r_ref.se_rb, atol=1e-12, rtol=1e-12)

    def test_weights_with_cluster(self):
        """Weights + cluster are orthogonal threading paths (weights enter
        via W_h/W_b; cluster enters via variance crossproduct aggregation)."""
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel(n=200)
        rng = np.random.default_rng(7)
        cluster = rng.integers(0, 20, x.size)
        w = rng.uniform(0.5, 1.5, x.size)
        r = lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, cluster=cluster, weights=w)
        assert np.isfinite(r.tau_bc) and np.isfinite(r.se_rb) and r.se_rb > 0

    def test_uniform_weights_bit_parity_with_cluster(self):
        from diff_diff._nprobust_port import lprobust

        x, y = self._panel(n=200)
        rng = np.random.default_rng(7)
        cluster = rng.integers(0, 20, x.size)
        base = lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, cluster=cluster)
        w1 = lprobust(y, x, eval_point=0.0, h=0.4, b=0.4, cluster=cluster, weights=np.ones(x.size))
        np.testing.assert_allclose(w1.tau_bc, base.tau_bc, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(w1.se_rb, base.se_rb, atol=1e-14, rtol=1e-14)


class TestBetweenClusterResiduals:
    """``vce="nn_between"``: the closest other clusters, one neighbor per cluster."""

    @staticmethod
    def _res(x, y, cluster, vce="nn_between", matches=3):
        from diff_diff._nprobust_port import _precompute_nn_duplicates, lprobust_res

        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        dups = _precompute_nn_duplicates(x)
        zeros = np.zeros((len(x), 1))
        out = lprobust_res(x, y, zeros, None, vce, matches, *dups, 2, cluster=np.asarray(cluster))
        return out.ravel()

    def test_hand_computed(self):
        # Unit 0 (cluster a, x=0): clusters b (x=2, y=10), c (x=3, y=20) and d (x=5, y=60).
        # The second unit of b at x=2.5 is farther away and does not count.
        x = [0.0, 0.1, 2.0, 2.5, 3.0, 5.0, 9.0]
        y = [1.0, 3.0, 10.0, 99.0, 20.0, 60.0, 7.0]
        res = self._res(x, y, list("aabbcde"))
        assert res[0] == pytest.approx(np.sqrt(3 / 4) * (1.0 - 30.0))
        assert res[1] == pytest.approx(np.sqrt(3 / 4) * (3.0 - 30.0))  # same clusters, same mean
        # Unit 2 (b): c at 1, a at 1.9 (its unit at 0.1), d at 3.
        assert res[2] == pytest.approx(np.sqrt(3 / 4) * (10.0 - (20.0 + 3.0 + 60.0) / 3))

    def test_ties(self):
        # Cluster b has units at the same distance on both sides, and two at x=4: their mean
        # counts once. c and d tie for the last place, so both are used (as "nn" does).
        x = [2.0, 4.0, 4.0, 5.0, 6.0, 7.0, 1.0]
        y = [6.0, 1.0, 3.0, 0.0, 11.0, 30.0, 50.0]
        res = self._res(x, y, list("bbbabdc"), matches=2)
        # Unit 3 (a, x=5): b at 1 -> mean(1, 3, 11) = 5; d at 2 -> 30; c at 4 is farther.
        assert res[3] == pytest.approx(np.sqrt(2 / 3) * (0.0 - 17.5))
        # x=3 lies as close to c (1) as to a (5): three clusters for matches=2.
        res = self._res([3.0, 1.0, 5.0, 3.5], [0.0, 3.0, 6.0, 9.0], list("bcad"), matches=2)
        assert res[0] == pytest.approx(np.sqrt(3 / 4) * (0.0 - 6.0))

    def test_row_order_and_labels_do_not_matter(self):
        rng = np.random.default_rng(3)
        c = np.repeat(np.arange(12), 6)
        x = np.sort(np.round(rng.uniform(0, 12, 12)[c] + rng.uniform(-1, 1, 72)))
        y = rng.normal(size=72)
        p = np.lexsort((rng.random(72), x))  # shuffles the rows within each tie
        labels = rng.permutation(12)
        np.testing.assert_allclose(
            self._res(x[p], y[p], labels[c[p]]), self._res(x, y, c)[p], rtol=1e-13, atol=1e-13
        )

    def test_singleton_clusters_equal_nn(self):
        rng = np.random.default_rng(4)
        x = np.sort(np.round(rng.uniform(0, 80, 80)) / 8)  # differences without rounding error
        y = rng.normal(size=80)
        unit = np.arange(80)
        np.testing.assert_allclose(self._res(x, y, unit), self._res(x, y, unit, "nn"), rtol=1e-12)

    def test_fewer_than_three_other_clusters(self):
        x, y = [0.0, 1.0, 2.0, 3.0], [1.0, 5.0, 2.0, 8.0]
        res = self._res(x, y, [0, 0, 1, 1])
        np.testing.assert_allclose(res, np.sqrt(1 / 2) * np.array([-1.0, 3.0, -3.0, 3.0]))

    def test_equals_a_direct_search(self):
        for seed in range(300):
            rng = np.random.default_rng(seed)
            G, n = int(rng.integers(2, 9)), 40
            c = np.r_[np.arange(G), rng.integers(0, G, n - G)]
            x = [np.zeros(n), rng.integers(-3, 4, n) * 1.0, rng.uniform(size=n)][seed % 3]
            order = np.argsort(x, kind="stable")
            x, c, y = x[order], c[order], rng.normal(size=n)
            expected = np.empty(n)
            for i in range(n):
                near = {g: np.abs(x[c == g] - x[i]).min() for g in range(G) if g != c[i]}
                last = sorted(near.values())[min(3, G - 1) - 1]
                means = [
                    y[(c == g) & (np.abs(x - x[i]) == dist)].mean()
                    for g, dist in near.items()
                    if dist <= last
                ]
                J = len(means)
                expected[i] = np.sqrt(J / (J + 1)) * (y[i] - np.mean(means))
            np.testing.assert_allclose(self._res(x, y, c), expected, rtol=1e-12, atol=1e-13)

    @pytest.mark.parametrize("scale", [0.1, 1 / 60, 1 + 2.0**-40, 1e-7, 1e12 / 7])
    def test_ties_do_not_depend_on_the_unit_of_the_dose(self, scale):
        """0.3 - 0.2 < 0.2 - 0.1 in floating point; the clusters there are equally close to 0.2."""
        rng = np.random.default_rng(0)
        for _ in range(50):
            step, y = np.sort(rng.integers(0, 40, 60)) * 1.0, rng.normal(size=60)
            c = np.unique(rng.integers(0, 15, 60), return_inverse=True)[1]
            expected = self._res(step, y, c)
            np.testing.assert_allclose(self._res(step * scale, y, c), expected, rtol=1e-10)
            np.testing.assert_allclose(
                self._res(step * scale + 5.0 * scale, y, c), expected, rtol=1e-10
            )

    @pytest.mark.parametrize("origin", [1e6, 2e10])
    def test_origin_of_the_dose_does_not_matter(self, origin):
        from diff_diff.local_linear import bias_corrected_local_linear

        dose = np.arange(100.0)
        cluster = np.arange(100) // 5
        outcome = 10.0 + cluster + np.random.default_rng(0).normal(size=100)
        here, there = (
            bias_corrected_local_linear(
                dose + shift, outcome, boundary=shift, h=100.0, b=100.0, cluster=cluster
            )
            for shift in (0.0, origin)
        )
        assert there.se_robust == pytest.approx(here.se_robust, rel=1e-9)
        assert there.estimate_bias_corrected == pytest.approx(
            here.estimate_bias_corrected, rel=1e-9
        )

    def test_origin_does_not_matter_for_a_tight_grid(self):
        """The shift is exact, so all dose differences stay as they are."""
        from diff_diff.local_linear import bias_corrected_local_linear

        grid = np.arange(100)
        dose = np.r_[grid / 32768, np.ones(4901)]
        cluster = np.r_[grid // 5, np.full(4901, 20)]
        h = 100 / 32768
        here, there = (
            bias_corrected_local_linear(
                dose + shift,
                10.0 + cluster,
                boundary=shift,
                kernel="uniform",
                h=h,
                b=h,
                cluster=cluster,
            ).se_robust
            for shift in (0.0, 2e10)
        )
        assert there == pytest.approx(here, rel=1e-9)

    @pytest.mark.parametrize("start", [0, 10**8, 10**10])
    def test_cents_and_dollars_agree_for_large_amounts(self, start):
        """59 cents of variation around 100 million dollars: rounding must not break ties."""
        from diff_diff.local_linear import bias_corrected_local_linear

        step = np.repeat(np.arange(60), 3)
        outcome = np.random.default_rng(0).normal(size=20)[step % 20]
        outcome = outcome + 0.3 * np.random.default_rng(1).normal(size=180)
        cents, dollars = (
            bias_corrected_local_linear(
                (start + step) / unit,
                outcome,
                boundary=start / unit,
                kernel="uniform",
                h=59.5 / unit,
                b=59.5 / unit,
                cluster=step,
            ).se_robust
            for unit in (1.0, 100.0)
        )
        assert dollars == pytest.approx(cents, rel=1e-6)

    def test_doses_that_differ_by_rounding_only_count_as_equal(self):
        """Their distances to other doses round to the same value, so they would be ties there."""
        rng = np.random.default_rng(0)
        tiny = 2.0**-60 * np.arange(40)
        far = np.linspace(0.2, 0.8, 200)
        four = np.r_[0, 0, np.ones(200, dtype=int), 2, 3]
        cases = [
            (np.r_[tiny, far], np.r_[np.arange(40), np.full(200, 40)]),  # 40 clusters of one unit
            (np.r_[0.0, 2.0**-60, far, 0.85, 0.9], four),  # two units of one cluster
        ]
        for x, c in cases:
            y = rng.normal(size=len(x))
            np.testing.assert_allclose(
                self._res(x, y, c), self._res(np.where(x < 0.1, 0.0, x), y, c), rtol=1e-12
            )

    @pytest.mark.parametrize("doses", ["two dominant clusters", "one dose", "two doses"])
    def test_search_does_not_slow_down(self, doses):
        """Two clusters alternate below two others, or many clusters share a dose.

        Counts comparisons, not seconds.
        """
        import sys

        def lines(n):
            x = np.r_[np.linspace(0, 1, n), 1.1, 1.2]
            codes = np.r_[np.arange(n) % 2, 2, 3]
            if doses != "two dominant clusters":
                x = np.sort(np.arange(n) % (1 if doses == "one dose" else 2) * 1.0)
                codes = np.arange(n)
            count = 0

            def trace(frame, event, arg):
                nonlocal count
                count += event == "line"
                return trace

            previous = sys.gettrace()
            sys.settrace(trace)
            try:
                self._res(x, x, codes)
            finally:
                sys.settrace(previous)
            return count

        assert lines(400) < 2.5 * lines(200)

    @pytest.mark.parametrize("share", [0.0, 0.3])
    def test_unequal_cluster_sizes_do_not_understate(self, share):
        """One dose per cluster, 2 or 20 units: the SE is not below the true one.

        It is above it (REGISTRY, "Unequal cluster sizes"). That is a known limit and not
        wanted, so there is no upper bound here. The estimate is linear in the outcome and
        gives all units of a cluster one weight, so the true SE is exact.
        """
        from diff_diff._nprobust_port import lprobust

        G = 100
        g = np.arange(G)
        size = np.where(g % 2, 20, 2)
        cluster = np.repeat(g, size)
        x = (g / G + 0.1 * (g / G) ** 2)[cluster]

        def fit(y):
            return lprobust(y, x, eval_point=0.0, h=1.1, b=1.1, vce="nn_between", cluster=cluster)

        weight = np.array([fit((cluster == k).astype(float)).tau_bc for k in g])
        true_se = np.sqrt(np.sum(weight**2 * (share + (1 - share) / size)))
        rng = np.random.default_rng(0)
        shock = np.sqrt(share) * rng.normal(size=(100, G))[:, cluster]
        ys = shock + np.sqrt(1 - share) * rng.normal(size=(100, len(cluster)))
        assert np.sqrt(np.mean([fit(y).se_rb ** 2 for y in ys])) >= true_se

    def test_variance_clusters_and_residual_groups_are_counted_separately(self):
        from diff_diff._nprobust_port import lprobust

        rng = np.random.default_rng(0)
        x, y = np.sort(rng.uniform(size=200)), rng.normal(size=200)
        one, many = np.zeros(200, dtype=int), np.arange(200) // 4

        def se(vce, cluster, groups):
            return lprobust(
                y, x, eval_point=0.0, h=0.5, b=0.5, vce=vce, cluster=cluster, residual_groups=groups
            ).se_rb

        assert np.isnan(se("nn_between", one, many)) and np.isnan(se("nn", one, many))
        assert np.isnan(se("nn_between", many, one))
        assert se("nn", many, one) == se("nn", many, None) > 0
        fit = lprobust(
            y, x, eval_point=0.0, h=0.5, b=0.5, vce="nn", cluster=many, residual_groups=one
        )
        assert fit.n_clusters == len(np.unique(many[x <= 0.5]))

    def test_cluster_required(self):
        from diff_diff._nprobust_port import lprobust_res

        with pytest.raises(ValueError, match="requires cluster"):
            lprobust_res(np.arange(4.0), np.arange(4.0), None, None, "nn_between", 3, None, None, 2)
