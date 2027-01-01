"""
Equation verification and R benchmark tests for ContinuousDiD.

Phase 1: Hand-calculable cases verifying the estimator recovers known truths.
Phase 2: R `contdid` benchmarks (skipped if R not installed).
"""

import json
import os
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff.continuous_did import ContinuousDiD
from diff_diff.prep_dgp import generate_continuous_did_data
from tests._cdid_leverage_oracle import absorbed, dose_fit, hc2
from tests.conftest import assert_nan_inference

# =============================================================================
# Phase 1: Hand-calculable equation verification
# =============================================================================


class TestLinearDoseResponse:
    """Two-period case with linear dose-response ATT(d) = 2d."""

    @pytest.fixture
    def linear_data(self):
        """6 treated, 4 control. True ATT(d) = 2d. No noise."""
        treated_doses = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        n_control = 4

        rows = []
        # Control units: Delta Y = 0 (no treatment)
        for i in range(n_control):
            rows.append({"unit": i, "period": 1, "outcome": 0.0, "first_treat": 0, "dose": 0.0})
            rows.append({"unit": i, "period": 2, "outcome": 0.0, "first_treat": 0, "dose": 0.0})

        # Treated units: Delta Y = ATT(d) = 2*d
        for j, d in enumerate(treated_doses):
            uid = n_control + j
            rows.append({"unit": uid, "period": 1, "outcome": 0.0, "first_treat": 2, "dose": d})
            rows.append({"unit": uid, "period": 2, "outcome": 2 * d, "first_treat": 2, "dose": d})

        return pd.DataFrame(rows)

    def test_linear_att_recovery(self, linear_data):
        """With degree=1 and linear truth, ATT(d) should be exactly 2d."""
        est = ContinuousDiD(degree=1, num_knots=0, dvals=np.array([1.0, 3.0, 5.0]))
        results = est.fit(linear_data, "outcome", "unit", "period", "first_treat", "dose")
        expected = np.array([2.0, 6.0, 10.0])
        np.testing.assert_allclose(results.dose_response_att.effects, expected, atol=1e-10)

    def test_linear_acrt(self, linear_data):
        """ACRT(d) should be constant = 2 for linear truth."""
        est = ContinuousDiD(degree=1, num_knots=0, dvals=np.array([1.5, 3.0, 4.5]))
        results = est.fit(linear_data, "outcome", "unit", "period", "first_treat", "dose")
        # Derivative of 2d is 2
        np.testing.assert_allclose(results.dose_response_acrt.effects, 2.0, atol=1e-6)

    def test_att_glob_binarized(self, linear_data):
        """ATT_glob = mean(Delta_Y | treated) - mean(Delta_Y | control)."""
        treated_doses = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        mean_delta_treated = np.mean(2 * treated_doses)  # = 7.0
        mean_delta_control = 0.0
        expected_att_glob = mean_delta_treated - mean_delta_control

        est = ContinuousDiD(degree=1, num_knots=0)
        results = est.fit(linear_data, "outcome", "unit", "period", "first_treat", "dose")
        np.testing.assert_allclose(results.att, expected_att_glob, atol=1e-10)

    def test_acrt_glob_plugin(self, linear_data):
        """ACRT_glob = mean(ACRT(D_i)) over treated = 2."""
        est = ContinuousDiD(degree=1, num_knots=0)
        results = est.fit(linear_data, "outcome", "unit", "period", "first_treat", "dose")
        np.testing.assert_allclose(results.overall_acrt, 2.0, atol=1e-6)


class TestQuadraticWithCubicBasis:
    """ATT(d) = d^2. Cubic B-spline can represent quadratic exactly."""

    @pytest.fixture
    def quadratic_data(self):
        doses = np.linspace(1, 5, 20)
        n_control = 10

        rows = []
        for i in range(n_control):
            rows.append({"unit": i, "period": 1, "outcome": 0.0, "first_treat": 0, "dose": 0.0})
            rows.append({"unit": i, "period": 2, "outcome": 0.0, "first_treat": 0, "dose": 0.0})

        for j, d in enumerate(doses):
            uid = n_control + j
            rows.append({"unit": uid, "period": 1, "outcome": 0.0, "first_treat": 2, "dose": d})
            rows.append({"unit": uid, "period": 2, "outcome": d**2, "first_treat": 2, "dose": d})

        return pd.DataFrame(rows)

    def test_quadratic_recovery(self, quadratic_data):
        """Cubic basis should recover d^2 exactly."""
        eval_grid = np.array([1.5, 2.5, 3.5, 4.5])
        est = ContinuousDiD(degree=3, num_knots=0, dvals=eval_grid)
        results = est.fit(quadratic_data, "outcome", "unit", "period", "first_treat", "dose")
        expected = eval_grid**2
        np.testing.assert_allclose(results.dose_response_att.effects, expected, atol=1e-6)


class TestMultiPeriodAggregation:
    """4 periods, 2 cohorts. Verify (g,t) cells and aggregation weights."""

    @pytest.fixture
    def staggered_data(self):
        return generate_continuous_did_data(
            n_units=200,
            n_periods=4,
            cohort_periods=[2, 3],
            seed=42,
            noise_sd=0.0,  # No noise for exact verification
            att_function="linear",
            att_slope=2.0,
            att_intercept=1.0,
        )

    def test_multiple_groups(self, staggered_data):
        est = ContinuousDiD(degree=1, num_knots=0)
        results = est.fit(staggered_data, "outcome", "unit", "period", "first_treat", "dose")
        assert len(results.groups) == 2
        assert 2 in results.groups
        assert 3 in results.groups

    def test_gt_cell_count(self, staggered_data):
        est = ContinuousDiD(degree=1, num_knots=0)
        results = est.fit(staggered_data, "outcome", "unit", "period", "first_treat", "dose")
        # Group 2: periods 1(pre-via-varying),2,3,4; Group 3: periods 2(pre),3,4
        # Exact count depends on base period logic
        assert len(results.group_time_effects) >= 4


class TestEdgeCasesMethodology:
    """Edge cases: all-same dose, single treated unit, boundary doses."""

    def test_all_same_dose(self):
        """When all treated have same dose, OLS can only recover mean effect."""
        n_control = 10
        n_treated = 5
        dose_val = 3.0
        rows = []
        for i in range(n_control):
            rows.append({"unit": i, "period": 1, "outcome": 0.0, "first_treat": 0, "dose": 0.0})
            rows.append({"unit": i, "period": 2, "outcome": 0.0, "first_treat": 0, "dose": 0.0})
        for j in range(n_treated):
            uid = n_control + j
            rows.append(
                {"unit": uid, "period": 1, "outcome": 0.0, "first_treat": 2, "dose": dose_val}
            )
            rows.append(
                {"unit": uid, "period": 2, "outcome": 5.0, "first_treat": 2, "dose": dose_val}
            )

        data = pd.DataFrame(rows)
        est = ContinuousDiD(degree=1, num_knots=0, rank_deficient_action="silent")
        with pytest.warns(UserWarning, match="[Ii]dentical"):
            results = est.fit(data, "outcome", "unit", "period", "first_treat", "dose")
        # ATT_glob should be 5.0
        np.testing.assert_allclose(results.att, 5.0, atol=1e-10)
        # Dose-response: ATT(d) should be constant = overall_att everywhere.
        # With all-same dose, only the intercept is identified, which equals
        # mean(delta_tilde_Y) = att_glob — same quantity by both paths.
        np.testing.assert_allclose(
            results.dose_response_att.effects,
            results.att,
            atol=1e-10,
        )
        # The slope is not identified with one dose: ACRT(d) and overall ACRT
        # are withheld (REGISTRY ContinuousDiD Deviation #16), not reported as 0.
        assert np.all(np.isnan(results.dose_response_acrt.effects))
        assert np.all(np.isnan(results.dose_response_acrt.se))
        assert np.isnan(results.overall_acrt) and np.isnan(results.overall_acrt_se)

        # Verify bootstrap path produces finite ATT SE for rank-deficient
        # cells — regression test for P1 bootstrap fix.  Use data with
        # heterogeneous outcomes (natural sampling variance) but the same
        # dose so the design matrix is still rank-deficient.
        # ACRT SE is correctly NaN: zero dose variation → zero-variance
        # bootstrap distribution → degenerate SE → NaN by design.
        rng = np.random.default_rng(123)
        rows_hetero = []
        for i in range(n_control):
            y_pre = rng.normal(0, 0.3)
            y_post = rng.normal(0, 0.3)
            rows_hetero.append(
                {"unit": i, "period": 1, "outcome": y_pre, "first_treat": 0, "dose": 0.0}
            )
            rows_hetero.append(
                {"unit": i, "period": 2, "outcome": y_post, "first_treat": 0, "dose": 0.0}
            )
        for j in range(n_treated):
            uid = n_control + j
            y_pre = rng.normal(0, 0.3)
            rows_hetero.append(
                {"unit": uid, "period": 1, "outcome": y_pre, "first_treat": 2, "dose": dose_val}
            )
            rows_hetero.append(
                {
                    "unit": uid,
                    "period": 2,
                    "outcome": y_pre + 5.0,
                    "first_treat": 2,
                    "dose": dose_val,
                }
            )
        data_hetero = pd.DataFrame(rows_hetero)
        est_boot = ContinuousDiD(
            degree=1,
            num_knots=0,
            n_bootstrap=199,
            rank_deficient_action="silent",
            seed=42,
        )
        with pytest.warns(UserWarning, match="[Ii]dentical"):
            results_boot = est_boot.fit(
                data_hetero, "outcome", "unit", "period", "first_treat", "dose"
            )
        assert np.all(np.isfinite(results_boot.dose_response_att.se))

    def test_single_treated_unit(self):
        """Single treated unit: not enough for OLS → no valid cells → ValueError."""
        rows = []
        for i in range(5):
            rows.append({"unit": i, "period": 1, "outcome": 0.0, "first_treat": 0, "dose": 0.0})
            rows.append({"unit": i, "period": 2, "outcome": 0.0, "first_treat": 0, "dose": 0.0})
        rows.append({"unit": 5, "period": 1, "outcome": 0.0, "first_treat": 2, "dose": 2.0})
        rows.append({"unit": 5, "period": 2, "outcome": 4.0, "first_treat": 2, "dose": 2.0})

        data = pd.DataFrame(rows)
        est = ContinuousDiD(degree=1, num_knots=0, rank_deficient_action="silent")
        with pytest.raises(ValueError, match="No valid"):
            est.fit(data, "outcome", "unit", "period", "first_treat", "dose")


# =============================================================================
# Phase 2: R `contdid` benchmarks
# =============================================================================


def _check_r_contdid():
    """Check that R and the pinned contdid version (0.1.0) are available."""
    try:
        result = subprocess.run(
            [
                "Rscript",
                "-e",
                "library(contdid); if (packageVersion('contdid') == '0.1.0') cat('OK')",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip() == "OK"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


_HAS_R_CONTDID = _check_r_contdid()

require_contdid = pytest.mark.skipif(
    not _HAS_R_CONTDID,
    reason="R or contdid 0.1.0 not installed",
)


def _run_r_contdid(
    csv_path,
    degree=3,
    num_knots=0,
    control_group="nevertreated",
    aggregation="dose",
    staggered=False,
):
    """Run R's cont_did() and return results for comparison.

    For 2-period data (staggered=False): recomputes ATT(d)/ACRT(d) with consistent
    boundary knots, fixing R's contdid v0.1.0 quirk of using range(dvals) instead
    of range(dose) for the evaluation basis.

    For multi-period data (staggered=True): compares only overall ATT/ACRT, which
    are not affected by the boundary knot issue.
    """
    cg = "nevertreated" if control_group == "never_treated" else "notyettreated"

    if staggered:
        # For staggered data, compare overall ATT/ACRT only
        r_code = f"""
        library(contdid)
        library(jsonlite)

        data <- read.csv("{csv_path}")
        res_level <- cont_did(
            yname = "outcome", tname = "period", idname = "unit",
            gname = "first_treat", dname = "dose", data = data,
            target_parameter = "level", aggregation = "{aggregation}",
            treatment_type = "continuous", control_group = "{cg}",
            degree = {degree}, num_knots = {num_knots},
            bstrap = FALSE, print_details = FALSE
        )
        res_slope <- cont_did(
            yname = "outcome", tname = "period", idname = "unit",
            gname = "first_treat", dname = "dose", data = data,
            target_parameter = "slope", aggregation = "{aggregation}",
            treatment_type = "continuous", control_group = "{cg}",
            degree = {degree}, num_knots = {num_knots},
            bstrap = FALSE, print_details = FALSE
        )
        out <- list(
            overall_att = res_level$overall_att,
            overall_att_se = res_level$overall_att_se,
            overall_acrt = res_slope$overall_acrt,
            overall_acrt_se = res_slope$overall_acrt_se,
            dvals = as.numeric(res_level$dose)
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = 10))
        """
    else:
        # For 2-period data, recompute dose-response with consistent knots
        r_code = f"""
        library(contdid)
        library(jsonlite)
        library(splines2)

        data <- read.csv("{csv_path}")
        res <- cont_did(
            yname = "outcome", tname = "period", idname = "unit",
            gname = "first_treat", dname = "dose", data = data,
            target_parameter = "level", aggregation = "{aggregation}",
            treatment_type = "continuous", control_group = "{cg}",
            degree = {degree}, num_knots = {num_knots},
            bstrap = FALSE, print_details = FALSE
        )
        res_slope <- cont_did(
            yname = "outcome", tname = "period", idname = "unit",
            gname = "first_treat", dname = "dose", data = data,
            target_parameter = "slope", aggregation = "{aggregation}",
            treatment_type = "continuous", control_group = "{cg}",
            degree = {degree}, num_knots = {num_knots},
            bstrap = FALSE, print_details = FALSE
        )

        dvals <- as.numeric(res$dose)
        first_period <- min(data[["period"]])
        fp_data <- data[data[["period"]] == first_period,]
        treated_doses <- fp_data[["dose"]][fp_data[["first_treat"]] > 0 & fp_data[["dose"]] > 0]
        bknots <- range(treated_doses)
        interior_knots <- as.numeric(res$pte_params$knots)

        # Rebuild OLS with consistent boundary knots
        bs_train <- bSpline(treated_doses, degree = {degree},
                            knots = interior_knots, Boundary.knots = bknots,
                            intercept = FALSE)
        post_period <- sort(unique(data[["period"]]))[2]
        pre_data <- data[data[["period"]] == first_period,]
        post_data <- data[data[["period"]] == post_period,]
        pre_data <- pre_data[order(pre_data[["unit"]]),]
        post_data <- post_data[order(post_data[["unit"]]),]
        dy <- post_data[["outcome"]] - pre_data[["outcome"]]
        dy_treated <- dy[pre_data[["first_treat"]] > 0 & pre_data[["dose"]] > 0]
        dy_control <- dy[pre_data[["first_treat"]] == 0]
        mu_0 <- mean(dy_control)

        bs_df <- as.data.frame(bs_train)
        colnames(bs_df) <- paste0("V", seq_len(ncol(bs_df)))
        bs_df$dy <- dy_treated
        reg <- lm(dy ~ ., data = bs_df)
        beta <- coef(reg)

        bs_grid <- bSpline(dvals, degree = {degree}, knots = interior_knots,
                           Boundary.knots = bknots, intercept = FALSE)
        bs_grid_df <- as.data.frame(bs_grid)
        colnames(bs_grid_df) <- paste0("V", seq_len(ncol(bs_grid_df)))
        att_d <- predict(reg, newdata = bs_grid_df) - mu_0

        dbs_grid <- dbs(dvals, degree = {degree}, knots = interior_knots,
                        Boundary.knots = bknots)
        acrt_d <- as.numeric(dbs_grid %*% beta[-1])

        out <- list(
            overall_att = res$overall_att,
            overall_att_se = res$overall_att_se,
            overall_acrt = res_slope$overall_acrt,
            overall_acrt_se = res_slope$overall_acrt_se,
            att_d = as.numeric(att_d),
            acrt_d = acrt_d,
            dvals = dvals,
            beta = as.numeric(beta)
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = 10))
        """
    result = subprocess.run(
        ["Rscript", "-e", r_code],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        pytest.skip(f"R contdid failed: {result.stderr[:500]}")
    return json.loads(result.stdout)


@require_contdid
class TestRBenchmark:
    """R `contdid` v0.1.0 benchmark comparisons."""

    def _compare_with_r(
        self,
        data,
        degree=3,
        num_knots=0,
        control_group="never_treated",
        aggregation="dose",
        staggered=False,
        att_tol=0.01,
        acrt_tol=0.02,
    ):
        """Helper: run both Python and R, compare."""
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
            data.to_csv(f, index=False)
            csv_path = f.name

        r_out = _run_r_contdid(
            csv_path,
            degree=degree,
            num_knots=num_knots,
            control_group=control_group,
            aggregation=aggregation,
            staggered=staggered,
        )

        # Python estimation using R's dvals for exact grid match. M-025:
        # the dose curves are always computed by fit(); the event-study
        # route (R aggregation "eventstudy") is exercised POST-FIT so the
        # benchmark keeps validating that code path.
        dvals = np.array(r_out["dvals"])
        est = ContinuousDiD(
            degree=degree,
            num_knots=num_knots,
            dvals=dvals,
            control_group=control_group,
        )
        results = est.fit(
            data,
            "outcome",
            "unit",
            "period",
            "first_treat",
            "dose",
        )
        if aggregation == "eventstudy":
            results.aggregate("event_study")

        # Compare overall ATT
        r_overall_att = r_out["overall_att"]
        py_overall_att = results.att
        overall_att_diff = abs(py_overall_att - r_overall_att) / (abs(r_overall_att) + 1e-10)
        assert overall_att_diff < att_tol, (
            f"Overall ATT diff: {overall_att_diff:.4f} "
            f"(R={r_overall_att:.6f}, Py={py_overall_att:.6f})"
        )

        # Compare ATT(d) and ACRT(d) only for non-staggered cases
        # (staggered cases have the R boundary knot quirk in aggregated curves)
        if not staggered:
            r_att_d = np.array(r_out["att_d"])
            py_att_d = results.dose_response_att.effects
            rel_diff_att = np.abs(py_att_d - r_att_d) / (np.abs(r_att_d) + 1e-10)
            max_att_diff = np.max(rel_diff_att)
            assert max_att_diff < att_tol, (
                f"ATT(d) max relative diff: {max_att_diff:.4f}\n"
                f"  R:  {r_att_d[:5]}...\n"
                f"  Py: {py_att_d[:5]}..."
            )

            r_acrt_d = np.array(r_out["acrt_d"])
            py_acrt_d = results.dose_response_acrt.effects
            rel_diff_acrt = np.abs(py_acrt_d - r_acrt_d) / (np.abs(r_acrt_d) + 1e-10)
            max_acrt_diff = np.max(rel_diff_acrt)
            assert max_acrt_diff < acrt_tol, (
                f"ACRT(d) max relative diff: {max_acrt_diff:.4f}\n"
                f"  R:  {r_acrt_d[:5]}...\n"
                f"  Py: {py_acrt_d[:5]}..."
            )

        return results, r_out

    def test_benchmark_1_basic_cubic(self):
        """2 periods, 1 cohort, degree=3, no knots, never_treated."""
        data = generate_continuous_did_data(
            n_units=300,
            n_periods=2,
            cohort_periods=[2],
            seed=100,
            noise_sd=0.5,
        )
        self._compare_with_r(data, degree=3, num_knots=0)

    def test_benchmark_2_linear(self):
        """2 periods, 1 cohort, degree=1 (linear), never_treated."""
        data = generate_continuous_did_data(
            n_units=300,
            n_periods=2,
            cohort_periods=[2],
            seed=101,
            noise_sd=0.5,
        )
        self._compare_with_r(data, degree=1, num_knots=0)

    def test_benchmark_3_interior_knots(self):
        """2 periods, 1 cohort, degree=3, 2 interior knots."""
        data = generate_continuous_did_data(
            n_units=300,
            n_periods=2,
            cohort_periods=[2],
            seed=102,
            noise_sd=0.5,
        )
        self._compare_with_r(data, degree=3, num_knots=2)

    def test_benchmark_4_staggered_dose(self):
        """4 periods, 3 cohorts, degree=3, dose aggregation.

        Uses R's simulate_contdid_data() to generate data compatible with
        contdid's internal aggregation. overall_att is a matched never-treated
        comparison (R's pte_default receives control_group). overall_acrt is a
        cross-control comparison: cont_did() 0.1.0 does not forward
        control_group, so R's dose path uses not-yet-treated controls while
        Python uses never-treated (REGISTRY ContinuousDiD Deviation #10).
        Benchmark 5 is the matched staggered ACRT comparison.
        """
        tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        tmp_path = tmp.name
        tmp.close()
        try:
            r_code = f"""
            library(contdid)
            library(ptetools)
            library(jsonlite)

            set.seed(42)
            df <- simulate_contdid_data(
                n = 200, num_time_periods = 4, num_groups = 4,
                dose_linear_effect = 2, dose_quadratic_effect = 0.5
            )

            # Overall ACRT via cont_did (dose aggregation)
            res_slope <- cont_did(
                yname = "Y", tname = "time_period", idname = "id",
                gname = "G", dname = "D", data = df,
                target_parameter = "slope", aggregation = "dose",
                treatment_type = "continuous", control_group = "nevertreated",
                degree = 3, num_knots = 0, bstrap = FALSE, print_details = FALSE
            )

            # Overall ATT via pte_default (with matching control_group)
            att_res <- suppressWarnings(pte_default(
                yname = "Y", gname = "G", tname = "time_period",
                idname = "id", data = df, d_outcome = TRUE,
                anticipation = 0, base_period = "varying",
                control_group = "nevertreated",
                biters = 100, alp = 0.05
            ))

            write.csv(df, "{tmp_path}", row.names = FALSE)
            out <- list(
                overall_att = att_res$overall_att$overall.att,
                overall_acrt = res_slope$overall_acrt,
                dvals = as.numeric(res_slope$dose)
            )
            cat(toJSON(out, auto_unbox = TRUE, digits = 10))
            """
            result = subprocess.run(
                ["Rscript", "-e", r_code],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode != 0:
                pytest.skip(f"R contdid failed: {result.stderr[:500]}")
            r_out = json.loads(result.stdout)

            data = pd.read_csv(tmp_path)
            data = data.rename(
                columns={
                    "id": "unit",
                    "time_period": "period",
                    "Y": "outcome",
                    "G": "first_treat",
                    "D": "dose",
                }
            )
            dvals = np.array(r_out["dvals"])
            est = ContinuousDiD(
                degree=3,
                num_knots=0,
                dvals=dvals,
                control_group="never_treated",
            )
            results = est.fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
            )

            # Overall ATT
            att_diff = abs(results.att - r_out["overall_att"]) / (abs(r_out["overall_att"]) + 1e-10)
            assert att_diff < 0.01, (
                f"Overall ATT diff: {att_diff:.4f} "
                f"(R={r_out['overall_att']:.6f}, Py={results.att:.6f})"
            )

            # Overall ACRT
            acrt_diff = abs(results.overall_acrt - r_out["overall_acrt"]) / (
                abs(r_out["overall_acrt"]) + 1e-10
            )
            assert acrt_diff < 0.01, (
                f"Overall ACRT diff: {acrt_diff:.4f} "
                f"(R={r_out['overall_acrt']:.6f}, Py={results.overall_acrt:.6f})"
            )
        finally:
            os.unlink(tmp_path)

    def test_benchmark_5_not_yet_treated(self):
        """4 periods, 3 cohorts, not-yet-treated control: the matched staggered
        comparison for both overall_att and overall_acrt."""
        tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        tmp_path = tmp.name
        tmp.close()
        try:
            r_code = f"""
            library(contdid)
            library(ptetools)
            library(jsonlite)

            set.seed(123)
            df <- simulate_contdid_data(
                n = 200, num_time_periods = 4, num_groups = 4,
                dose_linear_effect = 1.5, dose_quadratic_effect = 0
            )

            res_slope <- cont_did(
                yname = "Y", tname = "time_period", idname = "id",
                gname = "G", dname = "D", data = df,
                target_parameter = "slope", aggregation = "dose",
                treatment_type = "continuous", control_group = "notyettreated",
                degree = 3, num_knots = 0, bstrap = FALSE, print_details = FALSE
            )

            att_res <- suppressWarnings(pte_default(
                yname = "Y", gname = "G", tname = "time_period",
                idname = "id", data = df, d_outcome = TRUE,
                anticipation = 0, base_period = "varying",
                control_group = "notyettreated",
                biters = 100, alp = 0.05
            ))

            write.csv(df, "{tmp_path}", row.names = FALSE)
            out <- list(
                overall_att = att_res$overall_att$overall.att,
                overall_acrt = res_slope$overall_acrt,
                dvals = as.numeric(res_slope$dose)
            )
            cat(toJSON(out, auto_unbox = TRUE, digits = 10))
            """
            result = subprocess.run(
                ["Rscript", "-e", r_code],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode != 0:
                pytest.skip(f"R contdid failed: {result.stderr[:500]}")
            r_out = json.loads(result.stdout)

            data = pd.read_csv(tmp_path)
            data = data.rename(
                columns={
                    "id": "unit",
                    "time_period": "period",
                    "Y": "outcome",
                    "G": "first_treat",
                    "D": "dose",
                }
            )
            dvals = np.array(r_out["dvals"])
            est = ContinuousDiD(
                degree=3,
                num_knots=0,
                dvals=dvals,
                control_group="not_yet_treated",
            )
            results = est.fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
            )

            att_diff = abs(results.att - r_out["overall_att"]) / (abs(r_out["overall_att"]) + 1e-10)
            assert att_diff < 0.01, (
                f"Overall ATT diff: {att_diff:.4f} "
                f"(R={r_out['overall_att']:.6f}, Py={results.att:.6f})"
            )

            acrt_diff = abs(results.overall_acrt - r_out["overall_acrt"]) / (
                abs(r_out["overall_acrt"]) + 1e-10
            )
            assert acrt_diff < 0.01, (
                f"Overall ACRT diff: {acrt_diff:.4f} "
                f"(R={r_out['overall_acrt']:.6f}, Py={results.overall_acrt:.6f})"
            )
        finally:
            os.unlink(tmp_path)

    def test_benchmark_6_event_study(self):
        """4 periods, 3 cohorts, event study aggregation (binarized ATT).

        R's event study uses ptetools::did_attgt (standard binary DiD) for
        per-cell estimation, then aggregates by relative period. We compare
        overall ATT (binarized) via pte_default with matching control_group.
        """
        tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        tmp_path = tmp.name
        tmp.close()
        try:
            r_code = f"""
            library(contdid)
            library(ptetools)
            library(jsonlite)

            set.seed(99)
            df <- simulate_contdid_data(
                n = 200, num_time_periods = 4, num_groups = 4,
                dose_linear_effect = 2, dose_quadratic_effect = 0
            )

            # Overall ATT via pte_default (matching control_group)
            att_res <- suppressWarnings(pte_default(
                yname = "Y", gname = "G", tname = "time_period",
                idname = "id", data = df, d_outcome = TRUE,
                anticipation = 0, base_period = "varying",
                control_group = "nevertreated",
                biters = 100, alp = 0.05
            ))

            write.csv(df, "{tmp_path}", row.names = FALSE)
            out <- list(
                overall_att = att_res$overall_att$overall.att
            )
            cat(toJSON(out, auto_unbox = TRUE, digits = 10))
            """
            result = subprocess.run(
                ["Rscript", "-e", r_code],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode != 0:
                pytest.skip(f"R contdid failed: {result.stderr[:500]}")
            r_out = json.loads(result.stdout)

            data = pd.read_csv(tmp_path)
            data = data.rename(
                columns={
                    "id": "unit",
                    "time_period": "period",
                    "Y": "outcome",
                    "G": "first_treat",
                    "D": "dose",
                }
            )
            est = ContinuousDiD(
                degree=3,
                num_knots=0,
                control_group="never_treated",
            )
            results = est.fit(
                data,
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
            )
            # M-025: keep validating the event-study code path (this
            # benchmark's documented purpose) via the post-fit route -
            # overall_att itself is aggregate-independent.
            results.aggregate("event_study")

            # Compare overall ATT (binarized)
            att_diff = abs(results.att - r_out["overall_att"]) / (abs(r_out["overall_att"]) + 1e-10)
            assert att_diff < 0.01, (
                f"Overall ATT diff: {att_diff:.4f} "
                f"(R={r_out['overall_att']:.6f}, Py={results.att:.6f})"
            )
        finally:
            os.unlink(tmp_path)


# =============================================================================
# Phase 3: Covariate adjustment (conditional parallel trends) — reg + dr
#
# The covariate-adjusted dose curve has NO external anchor (`contdid` v0.1.0
# hard-stops on covariates). Validation strategy:
#   - scalar overall_att + SE map EXACTLY onto DRDID reg_did_panel / drdid_panel
#     (skip-guarded, DRDID not in CI);
#   - an R-free NumPy reconstruction of the reg/dr att + SE runs IN CI (the guard
#     the p=1 reduction cannot provide for the dr propensity/augmentation terms);
#   - reg/dr ACRT(d) identity, DGP recovery, and MC coverage (R-free).
# =============================================================================


def _check_r_drdid():
    try:
        result = subprocess.run(
            ["Rscript", "-e", "library(DRDID); cat('OK')"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip() == "OK"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


_HAS_R_DRDID = _check_r_drdid()
require_drdid = pytest.mark.skipif(not _HAS_R_DRDID, reason="R or DRDID package not installed")


def _covariate_cell_data(seed=101, n=500):
    """2-period single-cohort panel with 2 covariates and conditional PT.

    Returns (df, dY, D, X_with_intercept) so the estimator's single (g=2,t=2)
    cell overall_att maps onto one DRDID reg/dr att.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    treated = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.4 * x1 - 0.3 * x2)))).astype(int)
    dose = np.where(treated == 1, rng.uniform(0.2, 2.0, n), 0.0)
    g = np.where(treated == 1, 2, 0)
    y1 = 1.0 + 0.5 * x1 + rng.normal(0, 0.3, n)
    y2 = (
        y1 + (0.8 * x1 - 0.5 * x2) + np.where(treated == 1, 1.5 * dose, 0.0) + rng.normal(0, 0.3, n)
    )
    rows = []
    for i in range(n):
        for period, y in [(1, y1[i]), (2, y2[i])]:
            rows.append(
                {
                    "unit": i,
                    "period": period,
                    "outcome": y,
                    "first_treat": g[i],
                    "dose": dose[i],
                    "x1": x1[i],
                    "x2": x2[i],
                }
            )
    df = pd.DataFrame(rows)
    dY = y2 - y1
    D = treated.astype(float)
    X = np.column_stack([np.ones(n), x1, x2])
    return df, dY, D, X


def _numpy_reg_dr(dY, D, X):
    """Independent NumPy reconstruction of DRDID reg_did_panel / drdid_panel
    att + SE (unit weights=1, moderate overlap => no trimming). Separate
    implementation from the estimator internals — the in-CI transcription guard.
    """
    n = len(D)
    cf = D == 0
    gamma = np.linalg.lstsq(X[cf], dY[cf], rcond=None)[0]
    out = X @ gamma

    def se(inf):
        return inf.std(ddof=1) * np.sqrt(n - 1) / n

    # reg
    eta_t = (D * dY).mean() / D.mean()
    eta_c = (D * out).mean() / D.mean()
    reg_att = eta_t - eta_c
    XpX = ((1 - D)[:, None] * X).T @ X / n
    XpXi = np.linalg.inv(XpX)
    asy = ((1 - D) * (dY - out))[:, None] * X @ XpXi
    inf_t = (D * dY - D * eta_t) / D.mean()
    inf_c1 = D * out - D * eta_c
    M1 = (D[:, None] * X).mean(0)
    reg_inf = inf_t - (inf_c1 + asy @ M1) / D.mean()
    # dr
    ps = 1 / (1 + np.exp(-X @ np.linalg.lstsq(X, D, rcond=None)[0]))  # rough; refit below
    # proper logit via IRLS
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        mu = 1 / (1 + np.exp(-X @ beta))
        W = mu * (1 - mu)
        z = X @ beta + (D - mu) / np.clip(W, 1e-10, None)
        beta_new = np.linalg.solve((X * W[:, None]).T @ X, (X * W[:, None]).T @ z)
        if np.max(np.abs(beta_new - beta)) < 1e-12:
            beta = beta_new
            break
        beta = beta_new
    ps = np.clip(1 / (1 + np.exp(-X @ beta)), 0.01, 0.99)
    wt = D
    wc = ps * (1 - D) / (1 - ps)
    drt = wt * (dY - out)
    drc = wc * (dY - out)
    et = drt.mean() / wt.mean()
    ec = drc.mean() / wc.mean()
    dr_att = et - ec
    asy_w = ((1 - D) * (dY - out))[:, None] * X @ XpXi
    Wm = ps * (1 - ps)
    Hess = np.linalg.inv(X.T @ (Wm[:, None] * X)) * n
    asy_ps = ((D - ps)[:, None] * X) @ Hess
    it = (drt - wt * et - asy_w @ (wt[:, None] * X).mean(0)) / wt.mean()
    M2 = (wc[:, None] * (dY - out - ec)[:, None] * X).mean(0)
    M3 = (wc[:, None] * X).mean(0)
    ic = (drc - wc * ec + asy_ps @ M2 - asy_w @ M3) / wc.mean()
    dr_inf = it - ic
    return {"reg_att": reg_att, "reg_se": se(reg_inf), "dr_att": dr_att, "dr_se": se(dr_inf)}


def _fit_cov(df, method, **kw):
    est = ContinuousDiD(estimation_method=method, **kw)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est.fit(
            df,
            "outcome",
            "unit",
            "period",
            "first_treat",
            "dose",
            covariates=["x1", "x2"],
        )


class TestCovariateReg:
    """reg + dr covariate adjustment (conditional parallel trends)."""

    @require_drdid
    def test_reg_matches_drdid(self):
        df, dY, D, X = _covariate_cell_data()
        with tempfile.TemporaryDirectory() as tmp:
            np.savetxt(f"{tmp}/dY.csv", dY, delimiter=",")
            np.savetxt(f"{tmp}/D.csv", D, delimiter=",")
            np.savetxt(f"{tmp}/X.csv", X, delimiter=",")
            r = subprocess.run(
                [
                    "Rscript",
                    "-e",
                    f"""
                suppressMessages(library(DRDID)); library(jsonlite)
                dY<-as.numeric(read.csv("{tmp}/dY.csv",header=F)[,1])
                D<-as.numeric(read.csv("{tmp}/D.csv",header=F)[,1])
                X<-as.matrix(read.csv("{tmp}/X.csv",header=F)); n<-length(D)
                o<-reg_did_panel(dY,rep(0,n),D,covariates=X)
                cat(toJSON(list(att=o$ATT,se=o$se),auto_unbox=T,digits=12))
            """,
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                pytest.skip(f"R DRDID failed: {r.stderr[:300]}")
            ref = json.loads(r.stdout)
        res = _fit_cov(df, "reg")
        assert abs(float(res.att) - ref["att"]) < 1e-8
        assert abs(float(res.se) - ref["se"]) < 1e-8

    @require_drdid
    def test_dr_matches_drdid(self):
        df, dY, D, X = _covariate_cell_data()
        with tempfile.TemporaryDirectory() as tmp:
            np.savetxt(f"{tmp}/dY.csv", dY, delimiter=",")
            np.savetxt(f"{tmp}/D.csv", D, delimiter=",")
            np.savetxt(f"{tmp}/X.csv", X, delimiter=",")
            r = subprocess.run(
                [
                    "Rscript",
                    "-e",
                    f"""
                suppressMessages(library(DRDID)); library(jsonlite)
                dY<-as.numeric(read.csv("{tmp}/dY.csv",header=F)[,1])
                D<-as.numeric(read.csv("{tmp}/D.csv",header=F)[,1])
                X<-as.matrix(read.csv("{tmp}/X.csv",header=F)); n<-length(D)
                o<-drdid_panel(dY,rep(0,n),D,covariates=X)
                cat(toJSON(list(att=o$ATT,se=o$se),auto_unbox=T,digits=12))
            """,
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                pytest.skip(f"R DRDID failed: {r.stderr[:300]}")
            ref = json.loads(r.stdout)
        res = _fit_cov(df, "dr")
        # dr att/se match DRDID (~1e-6; Python IRLS vs fastglm method=3)
        assert abs(float(res.att) - ref["att"]) < 1e-5
        assert abs(float(res.se) - ref["se"]) < 1e-5

    def test_dr_reg_numpy_crosscheck_p2(self):
        """R-free: estimator reg/dr att+se match an independent NumPy
        reconstruction at p>=2. This is the CI guard the p=1 reduction cannot
        provide for the dr propensity/augmentation terms (at p=1 dr collapses
        to reg)."""
        df, dY, D, X = _covariate_cell_data(seed=202)
        ref = _numpy_reg_dr(dY, D, X)
        reg = _fit_cov(df, "reg")
        dr = _fit_cov(df, "dr")
        assert abs(float(reg.att) - ref["reg_att"]) < 1e-9
        assert abs(float(reg.se) - ref["reg_se"]) < 1e-9
        assert abs(float(dr.att) - ref["dr_att"]) < 1e-7
        assert abs(float(dr.se) - ref["dr_se"]) < 1e-7

    def test_reg_vs_dr_acrt_identical(self):
        """reg and dr share the dose-response shape: ACRT(d) point AND SE are
        identical (the dr augmentation enters only the intercept direction,
        which dPsi annihilates). ATT(d) differs by a single constant."""
        df, _, _, _ = _covariate_cell_data(seed=303)
        reg = _fit_cov(df, "reg")
        dr = _fit_cov(df, "dr")
        np.testing.assert_allclose(
            reg.dose_response_acrt.effects, dr.dose_response_acrt.effects, atol=1e-10
        )
        np.testing.assert_allclose(reg.dose_response_acrt.se, dr.dose_response_acrt.se, atol=1e-10)
        att_diff = reg.dose_response_att.effects - dr.dose_response_att.effects
        assert np.ptp(att_diff) < 1e-9  # constant shift across the grid
        assert abs(float(reg.att) - float(dr.att)) > 1e-4  # levels differ

    def test_covariate_dgp_recovery(self):
        """Conditional-PT DGP where unconditional DiD is biased but covariate
        reg/dr recover the truth."""
        tau = 2.0
        rng = np.random.default_rng(7)
        n = 600
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        tr = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.7 * x1 - 0.5 * x2)))).astype(int)
        dose = np.where(tr == 1, rng.uniform(0.2, 2, n), 0.0)
        g = np.where(tr == 1, 2, 0)
        y1 = 1 + 0.5 * x1 + rng.normal(0, 0.3, n)
        y2 = y1 + (1.2 * x1 - 0.8 * x2) + np.where(tr == 1, tau, 0.0) + rng.normal(0, 0.3, n)
        rows = []
        for i in range(n):
            for period, y in [(1, y1[i]), (2, y2[i])]:
                rows.append(
                    {
                        "unit": i,
                        "period": period,
                        "outcome": y,
                        "first_treat": g[i],
                        "dose": dose[i],
                        "x1": x1[i],
                        "x2": x2[i],
                    }
                )
        df = pd.DataFrame(rows)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            uncond = ContinuousDiD().fit(df, "outcome", "unit", "period", "first_treat", "dose")
        assert abs(float(uncond.att) - tau) > 0.5  # unconditional biased
        for method in ("reg", "dr"):
            res = _fit_cov(df, method)
            assert abs(float(res.att) - tau) < 0.1  # recovered

    @pytest.mark.slow
    def test_covariate_coverage(self):
        """Analytical SE achieves nominal coverage under conditional PT (reg &
        dr). R-free validation of the curve/scalar SE (esp. the dr SE). Slow —
        a fixed rep count is needed for a meaningful coverage estimate; the fast
        CI guard is test_dr_reg_numpy_crosscheck_p2."""
        tau = 2.0
        n = 400
        reps = 150
        import warnings

        for method in ("reg", "dr"):
            cover = 0
            total = 0
            for s in range(reps):
                rng = np.random.default_rng(10_000 + s)
                x1 = rng.normal(size=n)
                x2 = rng.normal(size=n)
                tr = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.7 * x1 - 0.5 * x2)))).astype(int)
                dose = np.where(tr == 1, rng.uniform(0.2, 2, n), 0.0)
                g = np.where(tr == 1, 2, 0)
                y1 = 1 + 0.5 * x1 + rng.normal(0, 0.3, n)
                y2 = (
                    y1 + (1.2 * x1 - 0.8 * x2) + np.where(tr == 1, tau, 0.0) + rng.normal(0, 0.3, n)
                )
                rows = []
                for i in range(n):
                    for period, y in [(1, y1[i]), (2, y2[i])]:
                        rows.append(
                            {
                                "unit": i,
                                "period": period,
                                "outcome": y,
                                "first_treat": g[i],
                                "dose": dose[i],
                                "x1": x1[i],
                                "x2": x2[i],
                            }
                        )
                df = pd.DataFrame(rows)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = _fit_cov(df, method)
                lo, hi = res.conf_int
                cover += int(lo <= tau <= hi)
                total += 1
            rate = cover / total
            # Wide band: MC noise at 150 reps; catches a broken (too small/large) SE.
            assert 0.88 <= rate <= 0.99, f"{method} coverage {rate:.3f} off nominal"


# =============================================================================
# Discrete treatment: saturated regression (treatment_type="discrete")
# =============================================================================


def _make_discrete_panel(
    per_level_effect,
    n_per_level=40,
    n_control=80,
    control_trend=0.3,
    noise=0.5,
    seed=0,
    cohorts=(1,),
    n_periods=None,
):
    """Balanced discrete-dose panel with known per-level effects.

    ``per_level_effect`` maps dose level -> ATT(d). Each cohort in ``cohorts``
    (first_treat value) gets ``n_per_level`` treated units at every level, plus
    ``n_control`` never-treated units. Effects switch on at ``t >= first_treat``.
    """
    r = np.random.default_rng(seed)
    levels = sorted(per_level_effect)
    max_g = max(cohorts)
    if n_periods is None:
        n_periods = max_g + 1
    periods = list(range(n_periods))
    rows = []
    uid = 0

    def add_unit(ft, d):
        nonlocal uid
        base = r.normal(0, 1)
        for p in periods:
            on = ft > 0 and p >= ft
            y = base + control_trend * p + (per_level_effect[d] if on else 0.0)
            y += r.normal(0, noise)
            rows.append((uid, p, y, ft, d if ft > 0 else 0.0))
        uid += 1

    for ft in cohorts:
        for d in levels:
            for _ in range(n_per_level):
                add_unit(ft, d)
    for _ in range(n_control):
        add_unit(0, levels[0])
    return pd.DataFrame(rows, columns=["unit", "period", "outcome", "first_treat", "dose"])


def _hand_level_se(dy, unit_dose, levels, control):
    """Per-level 2x2 SE with the leverage correction (REGISTRY Note #18)."""
    treated = np.isin(unit_dose, levels)
    X = (unit_dose[treated, None] == np.asarray(levels)).astype(float)
    mu0 = dy[control].mean()
    A, resid, h, s2 = dose_fit(X, dy[treated] - mu0)
    var_t = ((A * hc2(resid, h)) ** 2).sum(axis=1) + absorbed([(A.T, resid, h, s2)])
    return np.sqrt(var_t + ((dy[control] - mu0) ** 2).sum() / control.sum() ** 2)


def _hand_calc_discrete(df, levels):
    """Independent NumPy ATT(d_j) / ACRT / overall from a 2-period panel."""
    periods = sorted(df["period"].unique())
    p0, p1 = periods[0], periods[-1]
    wide = df.pivot(index="unit", columns="period", values="outcome")
    dy = (wide[p1] - wide[p0]).to_numpy()
    udose = df.groupby("unit")["dose"].first().to_numpy()
    uft = df.groupby("unit")["first_treat"].first().to_numpy()
    cm = uft == 0
    mu0 = dy[cm].mean()
    att = np.array([dy[udose == d].mean() - mu0 for d in levels])
    acrt = np.empty(len(levels))
    for j in range(len(levels)):
        if j == 0:
            # Backward difference to the zero-dose baseline d_0 = 0, ATT(0) = 0.
            acrt[0] = att[0] / levels[0]
        else:
            acrt[j] = (att[j] - att[j - 1]) / (levels[j] - levels[j - 1])
    overall = (dy[~cm] - mu0).mean()
    return att, acrt, overall, _hand_level_se(dy, udose, levels, cm)


def _hand_calc_lowest_dose(df, all_levels):
    """Independent NumPy lowest-dose-as-control (Remark 3.1) recomputation.

    ``all_levels`` are the sorted distinct positive doses; ``d_L = all_levels[0]``
    is the reference (control), modelled levels are ``all_levels[1:]``. Returns
    ``(modelled_levels, att, acrt, overall, overall_acrt, se)`` where
    ``att[j] = mean(dY | d_j) - mean(dY | d_L)`` (a per-level 2x2 DiD vs the
    lowest-dose group), ACRT is the backward difference with base ``d_L``, and
    ``se`` is the per-level 2x2 SE with the ``d_L`` group as control.
    """
    periods = sorted(df["period"].unique())
    p0, p1 = periods[0], periods[-1]
    wide = df.pivot(index="unit", columns="period", values="outcome")
    dy = (wide[p1] - wide[p0]).to_numpy()
    udose = df.groupby("unit")["dose"].first().to_numpy()
    d_L = all_levels[0]
    modelled = all_levels[1:]
    cm = np.abs(udose - d_L) <= 1e-9  # d_L group = control
    mu0 = dy[cm].mean()
    att = np.array([dy[np.abs(udose - d) <= 1e-9].mean() - mu0 for d in modelled])
    acrt = np.empty(len(modelled))
    for j in range(len(modelled)):
        if j == 0:
            acrt[0] = att[0] / (modelled[0] - d_L)  # backward diff to d_L
        else:
            acrt[j] = (att[j] - att[j - 1]) / (modelled[j] - modelled[j - 1])
    treated = udose - d_L > 1e-9
    overall = (dy[treated] - mu0).mean()
    # Plug-in overall ACRT: density-weighted mean over treated units' doses.
    tdose = udose[treated]
    acrt_by_level = {d: acrt[j] for j, d in enumerate(modelled)}
    overall_acrt = np.mean([acrt_by_level[min(modelled, key=lambda m: abs(m - d))] for d in tdose])
    se = _hand_level_se(dy, udose, modelled, cm)
    return modelled, att, acrt, overall, overall_acrt, se


class TestDiscreteSaturated:
    """Saturated regression for discrete/multi-valued treatment (CGBS 2024 Eq 4.1)."""

    _KW = dict(
        outcome="outcome",
        unit="unit",
        time="period",
        first_treat="first_treat",
        dose="dose",
    )

    def test_hand_calc_att_acrt_overall(self):
        """ATT(d_j) = per-level 2x2 DiD; ACRT = finite diffs; overall = mean_T."""
        levels = [1.0, 2.0, 4.0]
        df = _make_discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, seed=1)
        res = ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df, **self._KW)
        att, acrt, overall, _ = _hand_calc_discrete(df, levels)
        assert np.allclose(res.dose_response_att.dose_grid, levels)
        assert np.allclose(res.dose_response_att.effects, att, atol=1e-12)
        assert np.allclose(res.dose_response_acrt.effects, acrt, atol=1e-12)
        assert np.isclose(res.att, overall, atol=1e-12)

    def test_hand_calc_analytical_se(self):
        """Saturated SE is the per-level 2x2 DiD SE with the leverage correction."""
        levels = [1.0, 2.0, 4.0]
        df = _make_discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, seed=2)
        res = ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df, **self._KW)
        _, _, _, se = _hand_calc_discrete(df, levels)
        assert np.allclose(res.dose_response_att.se, se, atol=1e-10)
        assert np.all(np.isfinite(res.dose_response_att.se))

    def test_acrt_boundary_backward_to_zero(self):
        """ACRT(d_1) = ATT(d_1)/d_1 (backward diff to d_0=0); ACRT(d_j>=2) backward."""
        levels = [1.0, 2.0, 4.0]
        df = _make_discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, seed=3)
        res = ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df, **self._KW)
        att = res.dose_response_att.effects
        acrt = res.dose_response_acrt.effects
        assert np.isclose(acrt[0], att[0] / levels[0], atol=1e-12)  # ref d_0 = 0
        assert np.isclose(acrt[1], (att[1] - att[0]) / (levels[1] - levels[0]), atol=1e-12)
        assert np.isclose(acrt[2], (att[2] - att[1]) / (levels[2] - levels[1]), atol=1e-12)

    def test_binary_single_dose_acrt_equals_att(self):
        """Single positive dose (J=1): ACRT(d_1) = ATT(d_1)/d_1; binary d=1 -> ACRT=ATT."""
        import warnings

        # d_1 = 1.0 -> ACRT = ATT (documented binary identity).
        df1 = _make_discrete_panel({1.0: 1.7}, n_per_level=60, n_control=90, seed=30)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r1 = ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df1, **self._KW)
        assert np.isclose(
            r1.dose_response_acrt.effects[0], r1.dose_response_att.effects[0], atol=1e-12
        )
        assert np.isclose(r1.overall_acrt, r1.att, atol=1e-12)
        assert np.isfinite(r1.dose_response_acrt.se[0]) and r1.dose_response_acrt.se[0] > 0
        # d_1 = 2.0 -> ACRT = ATT / 2.
        df2 = _make_discrete_panel({2.0: 3.0}, n_per_level=60, n_control=90, seed=31)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r2 = ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df2, **self._KW)
        assert np.isclose(
            r2.dose_response_acrt.effects[0], r2.dose_response_att.effects[0] / 2.0, atol=1e-12
        )

    def test_dgp_recovery(self):
        """Recover heterogeneous per-level effects (no noise -> exact)."""
        effects = {1.0: 0.5, 2.0: 2.0, 4.0: 1.0}  # non-monotone ACRT
        df = _make_discrete_panel(effects, n_per_level=60, n_control=100, noise=0.0, seed=4)
        res = ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df, **self._KW)
        assert np.allclose(res.dose_response_att.effects, [0.5, 2.0, 1.0], atol=1e-10)
        # ACRT steps: d1 ref 0 = 0.5/1 = 0.5; bwd@d2 = (2-.5)/1 = 1.5; bwd@d3 = (1-2)/2 = -0.5
        assert np.allclose(res.dose_response_acrt.effects, [0.5, 1.5, -0.5], atol=1e-10)

    def test_staggered_shared_support(self):
        """Multi-cohort (shared dose support) discrete fit aggregates + recovers."""
        effects = {1.0: 0.5, 2.0: 1.5, 4.0: 2.5}
        df = _make_discrete_panel(
            effects, n_per_level=40, n_control=90, noise=0.0, seed=5, cohorts=(2, 3)
        )
        res = ContinuousDiD(treatment_type="discrete", n_bootstrap=0).fit(df, **self._KW)
        # Homogeneous effects across cohorts + no noise -> exact recovery. With
        # no noise there is no inference (an SE of exactly 0 stays 0).
        assert np.allclose(res.dose_response_att.effects, [0.5, 1.5, 2.5], atol=1e-9)
        assert np.all(np.isnan(res.dose_response_att.conf_int_lower))
        assert not np.any(res.dose_response_att.se > 0)

    @pytest.mark.slow
    def test_coverage(self, ci_params):
        """Analytical & bootstrap SE achieve nominal coverage for ATT(d_j)."""
        import warnings

        levels = [1.0, 2.0, 4.0]
        effects = {1.0: 0.5, 2.0: 1.5, 4.0: 2.5}
        reps = 150
        for use_boot in (False, True):
            # Bootstrap draws are scaled down in pure-Python mode; use a wider
            # coverage band there (mirrors the conftest small-n_boot tolerance
            # convention). Analytical SE has no such scaling.
            nb = ci_params.bootstrap(299, min_n=99) if use_boot else 0
            lo_band = 0.85 if (use_boot and nb < 200) else 0.88
            cover = np.zeros(len(levels))
            for s in range(reps):
                df = _make_discrete_panel(
                    effects, n_per_level=40, n_control=80, noise=1.0, seed=20_000 + s
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ContinuousDiD(treatment_type="discrete", n_bootstrap=nb, seed=s).fit(
                        df, **self._KW
                    )
                lo = res.dose_response_att.conf_int_lower
                hi = res.dose_response_att.conf_int_upper
                for j, d in enumerate(levels):
                    cover[j] += int(lo[j] <= effects[d] <= hi[j])
            rate = cover / reps
            assert np.all(
                (rate >= lo_band) & (rate <= 0.995)
            ), f"{'boot' if use_boot else 'analytic'} coverage {rate} off nominal"


class TestLowestDose:
    """Remark 3.1 lowest-dose-as-control (CGBS 2024): estimand ATT(d) - ATT(d_L)."""

    _KW = dict(
        outcome="outcome",
        unit="unit",
        time="period",
        first_treat="first_treat",
        dose="dose",
    )

    def test_dL_to_zero_exact_equivalence(self):
        """Relabelling the D=0 group as a tiny common dose d_L=eps reproduces the
        never_treated fit EXACTLY (same control units, same dY) — for any eps."""
        effects = {1.0: 0.5, 2.0: 1.5, 4.0: 2.5}
        df0 = _make_discrete_panel(effects, n_per_level=45, n_control=90, seed=11)
        res_nt = ContinuousDiD(control_group="never_treated", treatment_type="discrete").fit(
            df0, **self._KW
        )
        eps = 1e-6
        df_re = df0.copy()
        m = df_re["first_treat"] == 0
        df_re.loc[m, "first_treat"] = 1
        df_re.loc[m, "dose"] = eps
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # tiny-boundary-gap warning
            res_ld = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(
                df_re, **self._KW
            )
        # ATT and SE are EXACTLY equal (the differencing arithmetic is identical).
        assert np.allclose(
            res_ld.dose_response_att.effects, res_nt.dose_response_att.effects, atol=1e-10
        )
        assert np.allclose(res_ld.dose_response_att.se, res_nt.dose_response_att.se, atol=1e-10)
        assert res_ld.reference_dose == eps
        # Boundary ACRT references d_L=eps: ACRT(d_1) = ATT(d_1)/(d_1 - eps).
        att1 = res_ld.dose_response_att.effects[0]
        assert np.isclose(res_ld.dose_response_acrt.effects[0], att1 / (1.0 - eps), atol=1e-10)

    def test_hand_calc_att_acrt_overall(self):
        """ATT(d)=mean(dY|d)-mean(dY|d_L); ACRT backward-to-d_L; overall = mean_T."""
        all_levels = [1.0, 2.0, 4.0]
        df = _make_discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, n_control=0, seed=12)
        res = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(
            df, **self._KW
        )
        modelled, att, acrt, overall, overall_acrt, _ = _hand_calc_lowest_dose(df, all_levels)
        assert np.allclose(res.dose_response_att.dose_grid, modelled)  # d_L excluded
        assert np.allclose(res.dose_response_att.effects, att, atol=1e-12)
        assert np.allclose(res.dose_response_acrt.effects, acrt, atol=1e-12)
        assert np.isclose(res.att, overall, atol=1e-12)
        # overall_acrt (plug-in scalar) asserted explicitly, not just the rows.
        assert np.isclose(res.overall_acrt, overall_acrt, atol=1e-12)

    def test_hand_calc_analytical_se(self):
        """Lowest-dose SE == per-level 2x2 DiD SE with the d_L group as control
        and the leverage correction."""
        all_levels = [1.0, 2.0, 4.0]
        df = _make_discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, n_control=0, seed=13)
        res = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(
            df, **self._KW
        )
        _, _, _, _, _, se = _hand_calc_lowest_dose(df, all_levels)
        assert np.allclose(res.dose_response_att.se, se, atol=1e-10)
        assert np.all(np.isfinite(res.dose_response_att.se))

    def test_acrt_boundary_backward_to_dL(self):
        """ACRT(d_1) = ATT(d_1)/(d_1 - d_L); ACRT(d_j>=2) adjacent backward diffs."""
        df = _make_discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, n_control=0, seed=14)
        res = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(
            df, **self._KW
        )
        att = res.dose_response_att.effects
        acrt = res.dose_response_acrt.effects
        modelled = res.dose_response_att.dose_grid  # [2, 4]; d_L = 1
        assert np.isclose(acrt[0], att[0] / (modelled[0] - 1.0), atol=1e-12)
        assert np.isclose(acrt[1], (att[1] - att[0]) / (modelled[1] - modelled[0]), atol=1e-12)

    def test_binary_above_reference(self):
        """Single modelled dose above d_L (J=1): ACRT(d_1) = ATT(d_1)/(d_1 - d_L)."""
        df = _make_discrete_panel({1.0: 0.4, 3.0: 2.0}, n_per_level=60, n_control=0, seed=15)
        res = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(
            df, **self._KW
        )
        assert res.reference_dose == 1.0
        assert np.allclose(res.dose_response_att.dose_grid, [3.0])
        att1 = res.dose_response_att.effects[0]
        assert np.isclose(res.dose_response_acrt.effects[0], att1 / (3.0 - 1.0), atol=1e-12)

    def test_dgp_recovery_discrete(self):
        """Recover ATT(d) - ATT(d_L) with known effects (no noise -> exact)."""
        effects = {1.0: 0.5, 2.0: 2.0, 4.0: 1.0}  # non-monotone
        df = _make_discrete_panel(effects, n_per_level=60, n_control=0, noise=0.0, seed=16)
        res = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(
            df, **self._KW
        )
        # d_L = 1 (effect 0.5); ATT(2)=2.0-0.5=1.5, ATT(4)=1.0-0.5=0.5.
        assert np.allclose(res.dose_response_att.effects, [1.5, 0.5], atol=1e-10)
        # ACRT: bwd@2 = 1.5/(2-1) = 1.5; bwd@4 = (0.5-1.5)/(4-2) = -0.5.
        assert np.allclose(res.dose_response_acrt.effects, [1.5, -0.5], atol=1e-10)

    def test_continuous_mass_point_recovery(self):
        """Continuous B-spline with a mass point at d_L recovers a linear slope."""
        rng = np.random.default_rng(17)
        rows, uid = [], 0
        beta = 0.7  # ATT(d) - ATT(d_L) = beta * (d - d_L)
        for d in [1.0] * 70 + list(rng.uniform(1.5, 5.0, 210)):
            base = rng.normal(0, 1)
            for p in (0, 1):
                y = base + 0.3 * p + (beta * (d - 1.0) if p >= 1 else 0.0)
                rows.append((uid, p, y, 1, d))
            uid += 1
        df = pd.DataFrame(rows, columns=["unit", "period", "outcome", "first_treat", "dose"])
        res = ContinuousDiD(control_group="lowest_dose", treatment_type="continuous", degree=1).fit(
            df, **self._KW
        )
        assert res.reference_dose == 1.0
        assert np.all(res.dose_response_att.dose_grid > 1.0)  # grid above d_L
        grid = res.dose_response_att.dose_grid
        expected = beta * (grid - 1.0)
        # B-spline + finite sample: modest tolerance on the recovered curve.
        assert np.allclose(res.dose_response_att.effects, expected, atol=0.15)

    def test_analytical_vs_bootstrap_se(self, ci_params):
        """Analytical and multiplier-bootstrap SE agree (both carry d_L variance)."""
        df = _make_discrete_panel({1.0: 0.5, 2.0: 1.5, 4.0: 2.5}, n_control=0, noise=1.0, seed=18)
        res_a = ContinuousDiD(control_group="lowest_dose", treatment_type="discrete").fit(
            df, **self._KW
        )
        nb = ci_params.bootstrap(999, min_n=199)
        res_b = ContinuousDiD(
            control_group="lowest_dose", treatment_type="discrete", n_bootstrap=nb, seed=7
        ).fit(df, **self._KW)
        thr = 0.40 if nb < 200 else 0.15
        rel = (
            np.abs(res_b.dose_response_att.se - res_a.dose_response_att.se)
            / res_a.dose_response_att.se
        )
        assert np.all(rel < thr), f"boot/analytic SE disagree: {rel}"

    def test_pre_period_placebo(self):
        """Pre-treatment cell att_glob ~ 0 (both treated and d_L control untreated)."""
        effects = {1.0: 0.5, 2.0: 1.5, 4.0: 2.5}
        df = _make_discrete_panel(
            effects, n_per_level=50, n_control=0, noise=0.0, seed=19, cohorts=(2,), n_periods=3
        )
        res = ContinuousDiD(
            control_group="lowest_dose", treatment_type="discrete", base_period="varying"
        ).fit(df, **self._KW)
        # Pre-period (t=1 < g=2) cell effects difference out to ~0.
        pre = [v for (g, t), v in res.group_time_effects.items() if t < g]
        assert pre, "expected a pre-period cell"
        assert all(abs(c["att_glob"]) < 1e-9 for c in pre)

    @pytest.mark.slow
    def test_coverage(self, ci_params):
        """Analytical & bootstrap SE achieve nominal coverage for ATT(d)-ATT(d_L)."""
        modelled = [2.0, 4.0]
        effects = {1.0: 0.5, 2.0: 1.5, 4.0: 2.5}
        truth = {d: effects[d] - effects[1.0] for d in modelled}  # ATT(d) - ATT(d_L)
        reps = 150
        for use_boot in (False, True):
            nb = ci_params.bootstrap(299, min_n=99) if use_boot else 0
            lo_band = 0.85 if (use_boot and nb < 200) else 0.88
            cover = np.zeros(len(modelled))
            for s in range(reps):
                df = _make_discrete_panel(
                    effects, n_per_level=45, n_control=0, noise=1.0, seed=40_000 + s
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ContinuousDiD(
                        control_group="lowest_dose",
                        treatment_type="discrete",
                        n_bootstrap=nb,
                        seed=s,
                    ).fit(df, **self._KW)
                lo = res.dose_response_att.conf_int_lower
                hi = res.dose_response_att.conf_int_upper
                for j, d in enumerate(modelled):
                    cover[j] += int(lo[j] <= truth[d] <= hi[j])
            rate = cover / reps
            assert np.all(
                (rate >= lo_band) & (rate <= 0.995)
            ), f"{'boot' if use_boot else 'analytic'} coverage {rate} off nominal"


# =============================================================================
# Survey-weighted analytical standard errors (once-weighted influence function)
# =============================================================================
#
# The per-unit influence functions already carry the survey weights, so the
# design-based variance must be taken of them as they are. These oracles are
# independent numpy re-derivations: a once-weighted 2x2 linearization, a
# stratified-PSU variance with FPC, a JK1 replicate variance, and (for the
# B-spline path) a weighted cubic regression.


def _weighted_level_var(dy, w, treated, levels, dose):
    """Design-based variance of ``ATT(d)`` per level under ``weights`` only."""
    X = (dose[treated, None] == np.asarray(levels)).astype(float)
    A, resid, h, s2 = dose_fit(X, dy[treated], w[treated])
    out = absorbed([(A.T, resid, h, s2)])
    for j in range(len(levels)):
        psi, _ = _once_weighted_2x2_if(dy, w, treated)
        psi[treated] = A[j] * hc2(resid, h)
        out[j] += _design_var(psi)
    return out


def _once_weighted_2x2_if(dy, w, treated, level_mask=None):
    """Per-unit IF of the weighted 2x2 DiD: treated w(dY - m1)/W1, control
    -w(dY - m0)/W0. ``level_mask`` restricts the treated side to one level."""
    t_mask = treated if level_mask is None else (treated & level_mask)
    c_mask = ~treated
    W1, W0 = w[t_mask].sum(), w[c_mask].sum()
    m1 = np.sum(w[t_mask] * dy[t_mask]) / W1
    m0 = np.sum(w[c_mask] * dy[c_mask]) / W0
    psi = np.zeros(len(dy))
    psi[t_mask] = w[t_mask] * (dy[t_mask] - m1) / W1
    psi[c_mask] = -w[c_mask] * (dy[c_mask] - m0) / W0
    return psi, m1 - m0


def _design_var(psi, strata=None, psu=None, fpc=None):
    """Stratified-PSU variance: (1 - f_h) n_h/(n_h - 1) sum_j (psi_hj - mean_h)^2."""
    n = len(psi)
    strata = np.zeros(n, dtype=int) if strata is None else np.asarray(strata)
    psu = np.arange(n) if psu is None else np.asarray(psu)
    total = 0.0
    for h in np.unique(strata):
        m = strata == h
        ids, inv = np.unique(psu[m], return_inverse=True)
        psu_sums = np.bincount(inv, weights=psi[m])
        n_h = len(ids)
        f_h = 0.0 if fpc is None else n_h / float(np.asarray(fpc)[m][0])
        total += (1.0 - f_h) * n_h / (n_h - 1) * np.sum((psu_sums - psu_sums.mean()) ** 2)
    return total


def _mean_gap(dy, w, treated):
    """Weighted mean change of the treated less that of the controls."""
    return np.average(dy[treated], weights=w[treated]) - np.average(
        dy[~treated], weights=w[~treated]
    )


def _jackknife_var(dy, w, treated, strata=None, psu=None, fpc=None):
    """Stratified delete-one-PSU jackknife of ``_mean_gap``: the other PSUs of the
    stratum take the weight, and each change is from the full sample (Note #21)."""
    n = len(dy)
    strata = np.zeros(n, dtype=int) if strata is None else np.asarray(strata)
    psu = np.arange(n) if psu is None else np.asarray(psu)
    total = 0.0
    for h in np.unique(strata):
        ids = np.unique(psu[strata == h])
        n_h = len(ids)
        f_h = 0.0 if fpc is None else n_h / float(np.asarray(fpc)[strata == h][0])
        if f_h == 1.0:
            continue
        up = np.where(strata == h, n_h / (n_h - 1), 1.0)
        gaps = [_mean_gap(dy, np.where(psu == j, 0.0, w * up), treated) for j in ids]
        change = np.array(gaps) - _mean_gap(dy, w, treated)
        total += (1.0 - f_h) * (n_h - 1) / n_h * np.sum(change**2)
    return total


def _jk1_refit_var(dy, rep_w, treated):
    """JK1 of ``_mean_gap`` around the mean of the replicates with any weight."""
    R = rep_w.shape[1]
    gaps = [_mean_gap(dy, c, treated) for c in rep_w.T if c.max() > 0]
    return (R - 1) / R * np.sum((np.array(gaps) - np.mean(gaps)) ** 2)


def _jk1_columns(full_w, groups):
    """Delete-one-group JK1 replicate weights (combined: scaled full weights)."""
    labels = np.unique(groups)
    R = len(labels)
    cols = np.zeros((len(full_w), R))
    for r, g in enumerate(labels):
        cols[:, r] = np.where(groups == g, 0.0, full_w * R / (R - 1))
    return cols


def _two_period(seed, w_rule, n_t=100, n_c=20, dose="one", noise=None):
    """Two-period panel: units 0..n_t-1 treated at period 2, the rest never treated.

    ``dose``: "one" (1.0), "two_levels" ({1, 2}), "two" (2.0) or "uniform"
    (Uniform(0.5, 2), effect 1 + d^2). ``noise``: per-unit noise sd (array) or None.
    """
    rng = np.random.default_rng(seed)
    n = n_t + n_c
    units = np.arange(n)
    treated = units < n_t
    if dose == "one":
        d = np.where(treated, 1.0, 0.0)
    elif dose == "two_levels":
        d = np.where(treated, np.where(units % 2 == 0, 1.0, 2.0), 0.0)
    elif dose == "two":
        d = np.where(treated, 2.0, 0.0)
    else:
        d = np.where(treated, rng.uniform(0.5, 2.0, n), 0.0)
    effect = np.where(treated, 1.0 + d**2 if dose == "uniform" else 1.5 * d, 0.0)
    sd = np.ones(n) if noise is None else np.asarray(noise, dtype=float)
    a = rng.normal(0, 1, n)
    y1 = a + rng.normal(0, 1, n) * sd
    y2 = a + 0.5 + effect + rng.normal(0, 1, n) * sd
    w = np.array([w_rule(u) for u in units], dtype=float)
    rows = []
    for u in units:
        ft = 2 if treated[u] else 0
        rows.append(dict(unit=u, period=1, outcome=y1[u], first_treat=ft, dose=d[u], w=w[u]))
        rows.append(dict(unit=u, period=2, outcome=y2[u], first_treat=ft, dose=d[u], w=w[u]))
    df = pd.DataFrame(rows)
    return df, y2 - y1, w, treated, d


def _cdid_fit(df, survey_design, **est_kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousDiD(**est_kw).fit(
            df,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            dose="dose",
            survey_design=survey_design,
        )


def _w_unequal(u):
    return 10.0 if u % 5 == 0 else 1.0


def _es_panel(seed=5):
    """One cohort (first_treat=4) of 10 units, 6 never-treated, periods 1-6."""
    rng = np.random.default_rng(seed)
    rows = []
    w = np.array([1.2 if u % 2 == 0 else 0.8 for u in range(10)] + [0.5, 1.5] * 3)
    y = np.zeros((16, 7))
    for u in range(16):
        a = rng.normal()
        for t in range(1, 7):
            eff = (1.0 + 0.3 * (t - 4)) if (u < 10 and t >= 4) else 0.0
            y[u, t] = a + 0.2 * t + eff + rng.normal()
            rows.append(
                dict(
                    unit=u,
                    period=t,
                    outcome=y[u, t],
                    first_treat=4 if u < 10 else 0,
                    dose=1.0 if u < 10 else 0.0,
                    w=w[u],
                )
            )
    return pd.DataFrame(rows), y, w, np.arange(16) < 10


class TestSurveyAnalyticalSE:
    """Survey-weighted analytical SEs equal the design-based variance of the
    once-weighted influence function (the weights are not applied twice)."""

    RTOL = 1e-10

    def _sd(self, **kw):
        from diff_diff import SurveyDesign

        return SurveyDesign(**kw)

    def test_unequal_pweights_overall_att_discrete_and_continuous(self):
        for dose in ("one", "uniform"):
            df, dy, w, tr, _ = _two_period(11, _w_unequal, dose=dose)
            res = _cdid_fit(
                df,
                self._sd(weights="w"),
                treatment_type="discrete" if dose == "one" else "continuous",
            )
            psi, att = _once_weighted_2x2_if(dy, w, tr)
            np.testing.assert_allclose(res.att, att, rtol=self.RTOL)
            np.testing.assert_allclose(res.se, np.sqrt(_design_var(psi)), rtol=self.RTOL)

    def test_two_level_att_d(self):
        df, dy, w, tr, d = _two_period(12, _w_unequal, dose="two_levels")
        res = _cdid_fit(df, self._sd(weights="w"), treatment_type="discrete")
        curve = res.dose_response_att
        for j, level in enumerate(curve.dose_grid):
            _, att = _once_weighted_2x2_if(dy, w, tr, level_mask=(d == level))
            np.testing.assert_allclose(curve.effects[j], att, rtol=self.RTOL)
        var = _weighted_level_var(dy, w, tr, curve.dose_grid, d)
        np.testing.assert_allclose(curve.se, np.sqrt(var), rtol=self.RTOL)

    def test_single_level_acrt(self):
        df, dy, w, tr, d = _two_period(13, _w_unequal, dose="two")
        res = _cdid_fit(df, self._sd(weights="w"), treatment_type="discrete")
        _, att = _once_weighted_2x2_if(dy, w, tr)
        se = np.sqrt(_weighted_level_var(dy, w, tr, [2.0], d)[0])
        np.testing.assert_allclose(res.overall_acrt, att / 2, rtol=self.RTOL)
        np.testing.assert_allclose(res.overall_acrt_se, se / 2, rtol=self.RTOL)
        np.testing.assert_allclose(res.dose_response_acrt.se[0], se / 2, rtol=self.RTOL)

    def test_strata_psu_fpc(self):
        df, dy, w, tr, _ = _two_period(14, _w_unequal)
        units = df["unit"].to_numpy()
        df["psu"] = units // 2
        df["strata"] = (units // 2) % 2
        n_psu = 30  # 60 PSUs in all, 30 per stratum; population 50 per stratum
        df["fpc"] = 50.0
        res = _cdid_fit(
            df,
            self._sd(weights="w", strata="strata", psu="psu", fpc="fpc"),
            treatment_type="discrete",
        )
        u = np.arange(len(dy))
        v = _jackknife_var(dy, w, tr, strata=(u // 2) % 2, psu=u // 2, fpc=np.full(len(u), 50.0))
        assert len(np.unique(u // 2)) == 2 * n_psu
        np.testing.assert_allclose(res.se, np.sqrt(v), rtol=self.RTOL)

    def test_jk1_overall_and_att_d(self):
        df, dy, w, tr, _ = _two_period(15, _w_unequal)
        groups = np.arange(len(dy)) // 10  # 12 groups of 10 units
        cols = _jk1_columns(w, groups)
        names = [f"rw{r}" for r in range(cols.shape[1])]
        for r, nm in enumerate(names):
            df[nm] = df["unit"].map(dict(enumerate(cols[:, r])))
        res = _cdid_fit(
            df,
            self._sd(weights="w", replicate_weights=names, replicate_method="JK1"),
            treatment_type="discrete",
        )
        se = np.sqrt(_jk1_refit_var(dy, cols, tr))
        np.testing.assert_allclose(res.se, se, rtol=self.RTOL)
        # One dose level: ATT(d) is the overall ATT (REGISTRY ContinuousDiD Note #21).
        np.testing.assert_allclose(res.dose_response_att.se, se, rtol=self.RTOL)

    def test_small_residual_heavy_weights(self):
        n = 120
        noise = np.array([0.1 if u % 5 == 0 else 1.0 for u in range(n)])
        df, dy, w, tr, _ = _two_period(16, lambda u: 2.5 if u % 5 == 0 else 0.625, noise=noise)
        res = _cdid_fit(df, self._sd(weights="w"), treatment_type="discrete")
        psi, _ = _once_weighted_2x2_if(dy, w, tr)
        np.testing.assert_allclose(res.se, np.sqrt(_design_var(psi)), rtol=self.RTOL)

    @staticmethod
    def _se_vector(res):
        return np.concatenate(
            [
                [res.se, res.overall_acrt_se],
                np.asarray(res.dose_response_att.se, dtype=float),
                np.asarray(res.dose_response_acrt.se, dtype=float),
            ]
        )

    @pytest.mark.parametrize("dose", ["one", "uniform"])
    def test_scale_invariance_jk1(self, dose):
        """Doubling the full-sample and replicate weights leaves every ``w_r / w``
        ratio unchanged, so the replicate SEs must not move (before the fix the
        extra weight factor doubled them). Equal frequency weights are not used
        here: under a survey design the library's Taylor linearization treats
        them like probability weights rather than as expanded copies (tracked)."""
        kw = dict(treatment_type="discrete") if dose == "one" else {}
        if dose == "uniform":
            kw["dvals"] = np.linspace(0.7, 1.8, 5)
        df, dy, w, tr, _ = _two_period(17, lambda u: 1.0, dose=dose)
        groups = np.arange(len(dy)) // 10
        cols = _jk1_columns(np.ones(len(dy)), groups)
        names = [f"rw{r}" for r in range(cols.shape[1])]
        dfj, dfj2 = df.copy(), df.copy()
        dfj2["w"] = 2.0
        for r, nm in enumerate(names):
            dfj[nm] = dfj["unit"].map(dict(enumerate(cols[:, r])))
            dfj2[nm] = dfj2["unit"].map(dict(enumerate(2.0 * cols[:, r])))
        sd_kw = dict(weights="w", replicate_weights=names, replicate_method="JK1")
        jb = _cdid_fit(dfj, self._sd(**sd_kw), **kw)
        jd = _cdid_fit(dfj2, self._sd(**sd_kw), **kw)
        np.testing.assert_allclose(self._se_vector(jd), self._se_vector(jb), rtol=self.RTOL)
        v = self._se_vector(jb)
        assert np.all(np.isfinite(v)) and np.all(v > 0)

    def test_bspline_matches_weighted_cubic_regression(self):
        dvals = np.linspace(0.7, 1.8, 5)
        df, dy, w, tr, d = _two_period(18, _w_unequal, dose="uniform")
        res = _cdid_fit(df, self._sd(weights="w"), degree=3, num_knots=0, dvals=dvals)
        c = ~tr
        W0 = w[c].sum()
        mu0 = np.sum(w[c] * dy[c]) / W0
        dt, wt = d[tr], w[tr]
        X = np.column_stack([np.ones_like(dt), dt, dt**2, dt**3])
        A, e, h, s2 = dose_fit(X, dy[tr] - mu0, wt)
        beta = A @ (dy[tr] - mu0)
        for j, dv in enumerate(dvals):
            x = np.array([1.0, dv, dv**2, dv**3])
            xp = np.array([0.0, 1.0, 2 * dv, 3 * dv**2])
            np.testing.assert_allclose(res.dose_response_att.effects[j], x @ beta, rtol=1e-8)
            np.testing.assert_allclose(res.dose_response_acrt.effects[j], xp @ beta, rtol=1e-8)
            for vec, curve, has_control in (
                (x, res.dose_response_att, True),
                (xp, res.dose_response_acrt, False),
            ):
                psi = np.zeros(len(dy))
                psi[tr] = (vec @ A) * hc2(e, h)
                if has_control:
                    psi[c] = -w[c] * (dy[c] - mu0) / W0
                var = _design_var(psi) + absorbed([((vec @ A)[:, None], e, h, s2)])[0]
                np.testing.assert_allclose(curve.se[j], np.sqrt(var), rtol=1e-8)

    def test_aweight_unchanged(self):
        df, dy, w, tr, _ = _two_period(19, _w_unequal)
        res = _cdid_fit(df, self._sd(weights="w", weight_type="aweight"), treatment_type="discrete")
        psi, _ = _once_weighted_2x2_if(dy, w, tr)
        np.testing.assert_allclose(res.se, np.sqrt(_design_var(psi)), rtol=self.RTOL)

    @staticmethod
    def _all_inference(res, es):
        out = [
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int),
            dict(
                se=res.overall_acrt_se,
                t_stat=res.overall_acrt_t_stat,
                p_value=res.overall_acrt_p_value,
                conf_int=res.overall_acrt_conf_int,
            ),
        ]
        for curve in (res.dose_response_att, res.dose_response_acrt):
            frame = curve.to_dataframe()
            for _, row in frame.iterrows():
                out.append(
                    dict(
                        se=row["se"],
                        t_stat=row["t_stat"],
                        p_value=row["p_value"],
                        conf_int=(row["conf_int_lower"], row["conf_int_upper"]),
                    )
                )
        ref = np.asarray(es.is_reference, dtype=bool)
        for i in range(len(ref)):
            if not ref[i]:
                out.append(
                    dict(
                        se=es.se[i],
                        t_stat=es.t_stat[i],
                        p_value=es.p_value[i],
                        conf_int=(es.conf_int_lower[i], es.conf_int_upper[i]),
                    )
                )
        return out

    def _es_fit(self, df, sd):
        res = _cdid_fit(df, sd, treatment_type="discrete", base_period="universal")
        return res, res.aggregate("event_study")

    def test_census_fpc_zero_se_and_nan_inference(self):
        from tests.conftest import assert_nan_inference

        df, *_ = _es_panel()
        units = df["unit"].to_numpy()
        df["psu"] = units // 2
        df["strata"] = (units // 2) % 2
        df["fpc"] = 4.0  # every stratum holds all 4 of its PSUs
        res, es = self._es_fit(df, self._sd(weights="w", strata="strata", psu="psu", fpc="fpc"))
        fields = self._all_inference(res, es)
        assert len(fields) > 4
        for f in fields:
            assert f["se"] == 0.0, f
            assert_nan_inference(f)

    def test_unidentified_variance_is_nan(self):
        from tests.conftest import assert_nan_inference

        df, *_ = _es_panel()
        df["psu"] = df["unit"]
        df["strata"] = df["unit"]  # one PSU per stratum, all removed
        res, es = self._es_fit(
            df, self._sd(weights="w", strata="strata", psu="psu", lonely_psu="remove")
        )
        fields = self._all_inference(res, es)
        assert len(fields) > 4
        for f in fields:
            assert np.isnan(f["se"]), f
            assert_nan_inference(f)

    @pytest.mark.parametrize("design", ["tsl", "jk1"])
    def test_event_study_leads_and_lags(self, design):
        df, y, w, tr = _es_panel()
        if design == "tsl":
            sd = self._sd(weights="w")
            rep = None
        else:
            rep = _jk1_columns(w, np.arange(16) % 4)
            names = [f"rw{r}" for r in range(4)]
            for r, nm in enumerate(names):
                df[nm] = df["unit"].map(dict(enumerate(rep[:, r])))
            sd = self._sd(weights="w", replicate_weights=names, replicate_method="JK1")
        _, es = self._es_fit(df, sd)
        labels = list(es.event_time)
        for e in (-3, -2, 0, 1, 2):
            i = labels.index(e)
            dy = y[:, 4 + e] - y[:, 3]
            psi, att = _once_weighted_2x2_if(dy, w, tr)
            v = _design_var(psi) if rep is None else _jk1_refit_var(dy, rep, tr)
            np.testing.assert_allclose(es.att[i], att, rtol=self.RTOL)
            np.testing.assert_allclose(es.se[i], np.sqrt(v), rtol=self.RTOL)


# =============================================================================
# Zero-dose treated units under a survey design: domain estimation
# =============================================================================
#
# ContinuousDiD drops treated units with zero dose (R convention). Under a
# survey design those units stay in the VARIANCE design with zero weight and
# zero influence (REGISTRY ContinuousDiD Note #13, *Subpopulation Analysis*):
# strata, PSU count, centering, FPC and df come from the full design. The
# oracles below pad the once-weighted 2x2 IF with zeros at the dropped units
# and take the design variance over the full design.


def _zd_panel(units, n_periods=2, first_treat=2, seed=0):
    """Panel from per-unit specs.

    ``units``: list of dicts with ``role`` ("drop" = zero-dose treated,
    "treat" = dose 1, "ctrl" = never treated), ``w`` and any design columns
    (``strata``, ``psu``, ``fpc``, replicate columns). Two-period panels take
    ``dy`` (Y2 - Y1); longer panels draw outcomes from ``seed``. Units appear
    in list order, so the first spec is first in the data and in unit order.
    Returns (data, Y matrix units x periods).
    """
    rng = np.random.default_rng(seed)
    rows = []
    Y = np.zeros((len(units), n_periods))
    for u, spec in enumerate(units):
        if n_periods == 2 and "dy" in spec:
            Y[u] = [10.0 + u, 10.0 + u + spec["dy"]]
        else:
            a = rng.normal()
            for t in range(n_periods):
                eff = 1.0 + 0.5 * (t + 1 - first_treat) if spec["role"] == "treat" else 0.0
                eff = eff if t + 1 >= first_treat else 0.0
                Y[u, t] = a + 0.3 * (t + 1) + eff + rng.normal()
        extra = {k: v for k, v in spec.items() if k not in ("role", "dy")}
        for t in range(n_periods):
            rows.append(
                dict(
                    unit=u,
                    period=t + 1,
                    outcome=Y[u, t],
                    first_treat=0 if spec["role"] == "ctrl" else first_treat,
                    dose=1.0 if spec["role"] == "treat" else 0.0,
                    **extra,
                )
            )
    return pd.DataFrame(rows), Y


def _zd_fit(data, survey_design, **est_kw):
    """Fit, asserting the zero-dose drop warning fires (other warnings pass)."""
    est_kw.setdefault("treatment_type", "discrete")
    with pytest.warns(UserWarning, match="zero dose"):
        return ContinuousDiD(**est_kw).fit(
            data,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            dose="dose",
            survey_design=survey_design,
        )


def _zd_padded_if(units, dy):
    """Once-weighted 2x2 IF on the retained units, zero at the dropped ones."""
    roles = np.array([s["role"] for s in units])
    w = np.array([s["w"] for s in units], dtype=float)
    kept = roles != "drop"
    psi_k, att = _once_weighted_2x2_if(dy[kept], w[kept], roles[kept] == "treat")
    psi = np.zeros(len(units))
    psi[kept] = psi_k
    return psi, att, kept


def _zd_jackknife_var(units, dy, *design):
    """``_jackknife_var`` over the full design, the dropped units at weight 0."""
    roles, w = _zd_col(units, "role"), _zd_col(units, "w").astype(float)
    treated = roles != "ctrl"
    return _jackknife_var(
        np.asarray(dy, dtype=float),
        np.where(roles == "drop", 0.0, w),
        treated,
        *(_zd_col(units, key) for key in design),
    )


def _zd_col(units, key):
    return np.array([s[key] for s in units])


def _nan_rows(curve):
    """Per-grid-point inference dicts of a DoseResponseCurve (t, p from to_dataframe)."""
    frame = curve.to_dataframe()
    return [
        {
            "se": r.se,
            "t_stat": r.t_stat,
            "p_value": r.p_value,
            "conf_int": (r.conf_int_lower, r.conf_int_upper),
        }
        for r in frame.itertuples()
    ]


def _es_rows(es):
    return [
        {
            "se": es.se[i],
            "t_stat": es.t_stat[i],
            "p_value": es.p_value[i],
            "conf_int": (es.conf_int_lower[i], es.conf_int_upper[i]),
        }
        for i in range(len(es.event_time))
        if not bool(es.is_reference[i])
    ]


def _census_units():
    # Unit 0 is the zero-dose treated unit; one stratum, five one-unit PSUs,
    # fpc=5: the full design is a census.
    roles_dy = [("drop", 1.0), ("treat", 4.0), ("treat", 6.0), ("ctrl", 0.0), ("ctrl", 2.0)]
    return [
        dict(role=r, dy=dy, w=1.0, strata=0, psu=u, fpc=5.0) for u, (r, dy) in enumerate(roles_dy)
    ]


def _three_strata_units(n_periods=2):
    """Strata A (0) and B (1) hold the retained units in one-unit PSUs; the
    zero-dose unit 0 sits alone in a PSU of A; stratum C (2) holds only
    zero-dose units (two PSUs). Non-census FPC."""
    fpc = {0: 50.0, 1: 40.0, 2: 30.0}
    units = [dict(role="drop", w=100.0, strata=0)]
    for k in range(14):
        role = "treat" if k < 8 else "ctrl"
        units.append(dict(role=role, w=1.0 + (k % 3), strata=k % 2))
    units += [dict(role="drop", w=2.0, strata=2), dict(role="drop", w=3.0, strata=2)]
    rng = np.random.default_rng(7)
    for u, s in enumerate(units):
        s["psu"] = u
        s["fpc"] = fpc[s["strata"]]
        if n_periods == 2:
            s["dy"] = float(rng.normal()) + (2.0 if s["role"] == "treat" else 0.0)
    return units


class TestZeroDoseSurveyDomain:
    """Zero-dose treated units stay in the variance design at zero weight."""

    RTOL = 1e-10

    def _sd(self, **kw):
        from diff_diff import SurveyDesign

        return SurveyDesign(**kw)

    def test_census_tsl_analytic(self):
        from tests.conftest import assert_nan_inference

        units = _census_units()
        data, _ = _zd_panel(units)
        res = _zd_fit(data, self._sd(weights="w", strata="strata", psu="psu", fpc="fpc"))
        assert res.att == pytest.approx(4.0)
        for f in (
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int),
            dict(
                se=res.overall_acrt_se,
                t_stat=res.overall_acrt_t_stat,
                p_value=res.overall_acrt_p_value,
                conf_int=res.overall_acrt_conf_int,
            ),
            *_nan_rows(res.dose_response_att),
            *_nan_rows(res.dose_response_acrt),
        ):
            assert f["se"] == 0.0
            assert_nan_inference(f)
        assert res.survey_metadata.n_psu == 5
        assert res.survey_metadata.df_survey == 4
        assert res.dose_response_att.df_survey == 4
        es = res.aggregate("event_study")
        assert es.df_survey == 4
        rows = _es_rows(es)
        assert rows
        for f in rows:
            assert f["se"] == 0.0
            assert_nan_inference(f)
        # EventStudyResults masks the per-row df where p is NaN.
        assert np.all(np.isnan(np.asarray(es.df, dtype=float)[~np.asarray(es.is_reference)]))

    def test_three_strata_empty_domain_stratum(self):
        units = _three_strata_units()
        data, _ = _zd_panel(units)
        res = _zd_fit(data, self._sd(weights="w", strata="strata", psu="psu", fpc="fpc"))
        _, att, _ = _zd_padded_if(units, _zd_col(units, "dy").astype(float))
        v = _zd_jackknife_var(units, _zd_col(units, "dy"), "strata", "psu", "fpc")
        np.testing.assert_allclose(res.att, att, rtol=self.RTOL)
        np.testing.assert_allclose(res.se, np.sqrt(v), rtol=self.RTOL)
        # An empty-domain stratum is kept (REGISTRY *Subpopulation Analysis*).
        assert res.survey_metadata.n_strata == 3
        assert res.survey_metadata.n_psu == 17
        assert res.survey_metadata.df_survey == 17 - 3

    def test_three_strata_event_study(self):
        units = _three_strata_units(n_periods=4)
        data, Y = _zd_panel(units, n_periods=4, first_treat=3, seed=11)
        res = _zd_fit(
            data,
            self._sd(weights="w", strata="strata", psu="psu", fpc="fpc"),
            base_period="universal",
        )
        es = res.aggregate("event_study")
        labels = [int(e) for e in es.event_time]
        checked = 0
        for i, e in enumerate(labels):
            if bool(es.is_reference[i]):
                continue
            # Universal base: the 2x2 compares Y_{3+e} with Y_2 (column 1).
            _, att, _ = _zd_padded_if(units, Y[:, 2 + e] - Y[:, 1])
            v = _zd_jackknife_var(units, Y[:, 2 + e] - Y[:, 1], "strata", "psu", "fpc")
            np.testing.assert_allclose(es.att[i], att, rtol=self.RTOL)
            np.testing.assert_allclose(es.se[i], np.sqrt(v), rtol=self.RTOL)
            if e != -1:  # e = -1 is the universal base itself (effect and SE 0)
                assert es.df[i] == 14
                checked += 1
        assert checked >= 3

    def test_weights_only(self):
        units = _three_strata_units()
        data, _ = _zd_panel(units)
        res = _zd_fit(data, self._sd(weights="w"))
        psi, _, _ = _zd_padded_if(units, _zd_col(units, "dy").astype(float))
        # Implicit one-unit PSUs: n/(n-1) uses the full n, dropped units included.
        np.testing.assert_allclose(res.se, np.sqrt(_design_var(psi)), rtol=self.RTOL)
        assert res.survey_metadata.df_survey == len(units) - 1

    def _jk1_units(self, n_periods=2):
        units = _three_strata_units(n_periods)
        w = _zd_col(units, "w").astype(float)
        groups = np.arange(len(units)) // 3
        cols = _jk1_columns(w, groups)
        # One extra column positive only on the zero-dose unit 0: it carries no
        # retained unit, so it is an invalid replicate for the retained units.
        extra = np.zeros(len(units))
        extra[0] = w[0]
        cols = np.column_stack([cols, extra])
        names = [f"rep{r}" for r in range(cols.shape[1])]
        for u, s in enumerate(units):
            for r, name in enumerate(names):
                s[name] = cols[u, r]
        return units, cols, names

    def test_jk1_matches_predropped_fit_bit_for_bit(self):
        units, cols, names = self._jk1_units()
        data, _ = _zd_panel(units)
        sd = self._sd(weights="w", replicate_weights=names, replicate_method="JK1")
        res = _zd_fit(data, sd)
        kept = _zd_col(units, "role") != "drop"
        dy, treated = _zd_col(units, "dy").astype(float)[kept], _zd_col(units, "role") == "treat"
        want = np.sqrt(_jk1_refit_var(dy, cols[kept], treated[kept]))
        np.testing.assert_allclose(res.se, want, rtol=self.RTOL)
        pre = data[data["unit"].isin(np.flatnonzero(kept))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = ContinuousDiD(treatment_type="discrete").fit(
                pre, "outcome", "unit", "period", "first_treat", "dose", survey_design=sd
            )
        assert res.se == ref.se
        assert res.overall_acrt_se == ref.overall_acrt_se
        assert res.survey_metadata.df_survey == ref.survey_metadata.df_survey

    def test_jk1_event_study_matches_predropped_fit(self):
        units, _, names = self._jk1_units(n_periods=4)
        data, _ = _zd_panel(units, n_periods=4, first_treat=3, seed=12)
        sd = self._sd(weights="w", replicate_weights=names, replicate_method="JK1")
        res = _zd_fit(data, sd, base_period="universal")
        kept_units = [u for u, s in enumerate(units) if s["role"] != "drop"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = ContinuousDiD(treatment_type="discrete", base_period="universal").fit(
                data[data["unit"].isin(kept_units)],
                "outcome",
                "unit",
                "period",
                "first_treat",
                "dose",
                survey_design=sd,
            )
        es, es_ref = res.aggregate("event_study"), ref.aggregate("event_study")
        np.testing.assert_array_equal(es.se, es_ref.se)
        np.testing.assert_array_equal(
            np.asarray(es.df, dtype=float), np.asarray(es_ref.df, dtype=float)
        )
        assert np.isfinite(es.se[~np.asarray(es.is_reference)]).all()

    def test_fpc_refusal_implicit_psus(self):
        roles = ["drop", "treat", "treat", "ctrl", "ctrl"]
        units = [dict(role=r, dy=float(u), w=1.0, fpc=4.0) for u, r in enumerate(roles)]
        data, _ = _zd_panel(units)
        sd = self._sd(weights="w", fpc="fpc")
        with pytest.raises(ValueError, match="FPC"):
            _zd_fit(data, sd)
        with pytest.raises(ValueError, match="FPC"):
            _zd_fit(data, sd, n_bootstrap=19, seed=0)
        data["fpc"] = 5.0
        res = _zd_fit(data, sd)
        assert np.isfinite(res.se)

    def test_fpc_refusal_implicit_psus_stratified(self):
        # Stratum 0's FPC (2) counts only its retained units; the dropped unit
        # makes three sampled units there.
        spec = [("drop", 0), ("treat", 0), ("treat", 1), ("ctrl", 0), ("ctrl", 1), ("treat", 1)]
        spec += [("ctrl", 1)]
        units = [
            dict(role=r, dy=float(u % 4), w=1.0, strata=h, fpc=2.0 if h == 0 else 10.0)
            for u, (r, h) in enumerate(spec)
        ]
        data, _ = _zd_panel(units)
        with pytest.raises(ValueError, match="FPC"):
            _zd_fit(data, self._sd(weights="w", strata="strata", fpc="fpc"))

    def test_control_side_census_rule(self):
        # Stratum 0: PSU 100 holds both controls, PSU 101 only the zero-dose
        # unit, fpc=2 (census). Stratum 1: three treated one-unit PSUs, fpc=100.
        units = [
            dict(role="drop", dy=0.5, w=1.0, strata=0, psu=101, fpc=2.0),
            dict(role="treat", dy=3.0, w=1.0, strata=1, psu=1, fpc=100.0),
            dict(role="treat", dy=5.0, w=2.0, strata=1, psu=2, fpc=100.0),
            dict(role="treat", dy=4.5, w=1.0, strata=1, psu=3, fpc=100.0),
            dict(role="ctrl", dy=0.0, w=1.0, strata=0, psu=100, fpc=2.0),
            dict(role="ctrl", dy=1.0, w=1.5, strata=0, psu=100, fpc=2.0),
        ]
        data, _ = _zd_panel(units)
        res = _zd_fit(data, self._sd(weights="w", strata="strata", psu="psu", fpc="fpc"))
        v = _zd_jackknife_var(units, _zd_col(units, "dy"), "strata", "psu", "fpc")
        assert np.isfinite(res.se) and res.se > 0
        assert np.isfinite(res.p_value)
        np.testing.assert_allclose(res.se, np.sqrt(v), rtol=self.RTOL)

    def test_bootstrap_census_gives_nan(self, ci_params):
        from tests.conftest import assert_nan_inference

        data, _ = _zd_panel(_census_units())
        sd = self._sd(weights="w", strata="strata", psu="psu", fpc="fpc")
        with pytest.warns(RuntimeWarning):
            res = _zd_fit(data, sd, n_bootstrap=ci_params.bootstrap(99), seed=3)
        assert np.isnan(res.se)
        for f in (
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int),
            dict(
                se=res.overall_acrt_se,
                t_stat=res.overall_acrt_t_stat,
                p_value=res.overall_acrt_p_value,
                conf_int=res.overall_acrt_conf_int,
            ),
            *_nan_rows(res.dose_response_att),
            *_nan_rows(res.dose_response_acrt),
            *_es_rows(res.aggregate("event_study")),
        ):
            assert_nan_inference(f)

    def test_bootstrap_census_lonely_psu_scope(self, ci_params):
        # A census with one four-PSU stratum and two singleton strata, one of
        # them holding only the zero-dose unit. "certainty" zeroes every
        # multiplier (NaN inference); "adjust" centers each singleton PSU total
        # at the grand mean of all PSU totals, without FPC (the Taylor rule the
        # survey bootstrap matches), so inference stays finite.
        units = [dict(role="drop", dy=1.0, w=1.0, strata=2, psu=0, fpc=1.0)]
        for psu, (role, dy) in enumerate(
            [("treat", 4.0), ("treat", 6.0), ("ctrl", 0.0), ("ctrl", 2.0)], start=1
        ):
            units.append(dict(role=role, dy=dy, w=1.0, strata=0, psu=psu, fpc=4.0))
        units.append(dict(role="ctrl", dy=3.0, w=1.0, strata=1, psu=5, fpc=1.0))
        data, _ = _zd_panel(units)
        n_boot = ci_params.bootstrap(99)

        def fit(lonely):
            sd = self._sd(weights="w", strata="strata", psu="psu", fpc="fpc", lonely_psu=lonely)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return _zd_fit(data, sd, n_bootstrap=n_boot, seed=5)

        certain = fit("certainty")
        for prefix in ("", "overall_acrt_"):
            assert_nan_inference(
                {k: getattr(certain, prefix + k) for k in ("se", "t_stat", "p_value", "conf_int")}
            )
        adjusted = fit("adjust")
        assert np.isfinite(adjusted.se) and adjusted.se > 0

        # A LONE singleton stratum also contributes variance under "adjust":
        # its PSU total is centered at the grand mean, which is not its own
        # value here (the census stratum's totals enter the grand mean). Every
        # overall inference field is finite; the dose-response curves carry
        # bootstrap se / p / CI (their t_stat is undefined by design). The
        # zero-dose unit joins the census stratum (now five PSUs, FPC 5).
        lone = [dict(u, strata=0, fpc=5.0) if u["strata"] != 1 else u for u in units]
        data, _ = _zd_panel(lone)
        res = fit("adjust")
        for prefix in ("", "overall_acrt_"):
            se = getattr(res, prefix + "se")
            assert np.isfinite(se) and se > 0, prefix
            assert np.isfinite(getattr(res, prefix + "t_stat")), prefix
            assert 0.0 <= getattr(res, prefix + "p_value") <= 1.0, prefix
            assert np.all(np.isfinite(getattr(res, prefix + "conf_int"))), prefix
        for curve in (res.dose_response_att, res.dose_response_acrt):
            assert np.all(np.isfinite(curve.se)) and np.all(curve.se > 0)
            assert np.all((curve.p_value >= 0.0) & (curve.p_value <= 1.0))
            assert np.all(np.isfinite(curve.conf_int_lower))
            assert np.all(np.isfinite(curve.conf_int_upper))

        # Varying draws do not by themselves give finite inference: with the
        # sole control in an adjusted singleton stratum, the cell
        # control-variance rule (Deviation #11) warns and withholds it.
        sole_control = [
            dict(role="drop", dy=1.0, w=1.0, strata=0, psu=0, fpc=3.0),
            dict(role="treat", dy=4.0, w=1.0, strata=0, psu=1, fpc=3.0),
            dict(role="treat", dy=6.0, w=1.0, strata=0, psu=2, fpc=3.0),
            dict(role="treat", dy=8.0, w=1.0, strata=1, psu=3, fpc=1.0),
            dict(role="ctrl", dy=0.0, w=1.0, strata=2, psu=4, fpc=1.0),
        ]
        data, _ = _zd_panel(sole_control)
        sd = self._sd(weights="w", strata="strata", psu="psu", fpc="fpc", lonely_psu="adjust")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with pytest.warns(UserWarning, match="control-side variance is not identified"):
                res = _zd_fit(data, sd, n_bootstrap=n_boot, seed=5)
        assert res.att == pytest.approx(6.0)
        assert np.isnan(res.se) and np.isnan(res.overall_acrt_se)

    def test_bootstrap_psu_mapping(self, ci_params):
        from diff_diff.bootstrap_utils import (
            compute_effect_bootstrap_stats,
            generate_survey_multiplier_weights_batch,
        )

        # Two strata of one-unit PSUs; zero-dose units 0 (first) and 7.
        roles = ["drop", "treat", "ctrl", "treat", "ctrl", "treat", "ctrl", "drop"]
        roles += ["treat", "ctrl", "treat", "ctrl"]
        rng = np.random.default_rng(21)
        units = [
            dict(
                role=r,
                dy=float(rng.normal()) + (1.5 if r == "treat" else 0.0),
                w=1.0 + (u % 3) * 0.5,
                strata=u % 2,
                psu=u,
            )
            for u, r in enumerate(roles)
        ]
        data, _ = _zd_panel(units)
        sd = self._sd(weights="w", strata="strata", psu="psu")
        n_boot = ci_params.bootstrap(199, min_n=199)
        seed = 5
        res = _zd_fit(data, sd, n_bootstrap=n_boot, seed=seed)

        # Reference: the same multiplier draws over the FULL unit-level design
        # (resolved in data order, so PSU codes match the fit's), mapped to the
        # retained units by their PSU, applied to the once-weighted IF.
        unit_frame = data[data["period"] == 1].reset_index(drop=True)
        resolved_u = sd.resolve(unit_frame)
        mult, psu_ids = generate_survey_multiplier_weights_batch(
            n_boot, resolved_u, "rademacher", np.random.default_rng(seed)
        )
        psi, att, kept = _zd_padded_if(units, _zd_col(units, "dy").astype(float))
        col_of = {int(p): c for c, p in enumerate(psu_ids)}
        cols = np.array([col_of[int(resolved_u.psu[i])] for i in np.flatnonzero(kept)])
        draws = att + mult[:, cols] @ psi[kept]
        se_ref = compute_effect_bootstrap_stats(att, draws, alpha=0.05)[0]
        # The draws are scaled to the jackknife's variance (Note #21).
        strata, psu = _zd_col(units, "strata"), _zd_col(units, "psu")
        jackknife = _zd_jackknife_var(units, _zd_col(units, "dy"), "strata", "psu")
        se_ref *= np.sqrt(jackknife / _design_var(psi, strata, psu))
        np.testing.assert_allclose(res.se, se_ref, rtol=self.RTOL)

    def test_metadata_split(self):
        units = _three_strata_units()
        data, _ = _zd_panel(units)
        res = _zd_fit(data, self._sd(weights="w", strata="strata", psu="psu", fpc="fpc"))
        kept_w = np.array([s["w"] for s in units if s["role"] != "drop"])
        meta = res.survey_metadata
        np.testing.assert_allclose(meta.sum_weights, kept_w.sum(), rtol=self.RTOL)
        assert tuple(meta.weight_range) == pytest.approx((kept_w.min(), kept_w.max()))
        assert meta.n_psu == len(units)

    def test_legacy_kit_without_design_rows(self):
        from diff_diff.survey import _resolve_survey_for_fit

        units = _three_strata_units()
        data, _ = _zd_panel(units)
        sd = self._sd(weights="w")
        res = _zd_fit(data, sd)
        kept_units = [u for u, s in enumerate(units) if s["role"] != "drop"]
        pre = data[data["unit"].isin(kept_units)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = ContinuousDiD(treatment_type="discrete").fit(
                pre, "outcome", "unit", "period", "first_treat", "dose", survey_design=sd
            )
            kept_resolved = _resolve_survey_for_fit(sd, pre, "analytical")[0]
        # A kit pickled before ``design_unit_rows`` existed stored the design
        # resolved on the retained rows, and that design's df / metadata.
        bk = res._aggregation_kit.bookkeeping
        assert "design_unit_rows" in bk
        bk.pop("design_unit_rows")
        bk["resolved_survey"] = kept_resolved
        bk["survey_df"] = ref._aggregation_kit.bookkeeping["survey_df"]
        bk["survey_metadata"] = ref._aggregation_kit.bookkeeping["survey_metadata"]
        es, es_ref = res.aggregate("event_study"), ref.aggregate("event_study")
        np.testing.assert_allclose(es.se, es_ref.se, rtol=self.RTOL)
        np.testing.assert_array_equal(
            np.asarray(es.df, dtype=float), np.asarray(es_ref.df, dtype=float)
        )


# =============================================================================
# Sampling variability of the cohort shares and of the treated dose mix
# =============================================================================


def _check_r_did():
    """R with ``did`` and ``jsonlite`` (``contdid`` itself is not needed here)."""
    try:
        result = subprocess.run(
            ["Rscript", "-e", "library(did); library(jsonlite); cat('OK')"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.stdout.strip() == "OK"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


_SHARE_KW = dict(outcome="y", unit="unit", time="time", first_treat="first_treat", dose="dose")


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _share_fit(df, fit_kw=None, **est_kw):
    return _quiet(ContinuousDiD(**est_kw).fit, df, **_SHARE_KW, **(fit_kw or {}))


def _share_panel(cohort, dose, effect, noise=None, periods=(1, 2, 3), **columns):
    """Balanced panel from per-unit cohorts, doses and effects; ``noise`` is (n, T)."""
    cohort, dose, effect = (np.asarray(a, dtype=float) for a in (cohort, dose, effect))
    n = len(cohort)
    unit, col = (a.ravel() for a in np.meshgrid(range(n), range(len(periods)), indexing="ij"))
    time = np.asarray(periods)[col]
    treated = cohort[unit] > 0
    y = effect[unit] * (treated & (time >= cohort[unit]))
    if noise is not None:
        y = y + noise.ravel()
    data = dict(
        unit=unit,
        time=time,
        first_treat=cohort[unit].astype(int),
        dose=np.where(treated, dose[unit], 0.0),
        y=y,
    )
    data.update({name: np.asarray(values)[unit] for name, values in columns.items()})
    return pd.DataFrame(data)


def _noiseless_shares():
    """30 units with effect 1 (cohort 2) and 10 with effect 3 (cohort 3): ATT 1.5."""
    cohort = np.repeat([2, 3, 0], [30, 10, 20])
    dose = np.tile([1.0, 2.0], 30)
    df = _share_panel(cohort, dose, np.where(cohort == 2, 1.0, 3.0))
    return df, np.sqrt(30 * 0.5**2 + 10 * 1.5**2) / 40


def _noiseless_doses():
    """Doses 1 and 2 (20 units each) with effects 1 and 5: ACRT 1 and 4, mean 2.5."""
    cohort = np.repeat([2, 0], [40, 20])
    dose = np.tile([1.0, 2.0], 30)
    df = _share_panel(cohort, dose, np.where(dose == 1.0, 1.0, 5.0))
    return df, np.sqrt(40 * 1.5**2) / 40


def _unit_bootstrap_sd(df, stat, n_draws, seed=0, **est_kw):
    """SD of ``stat`` over refits on units drawn with replacement."""
    rng = np.random.default_rng(seed)
    blocks = [block for _, block in df.groupby("unit")]
    draws = []
    for _ in range(n_draws):
        pick = rng.integers(0, len(blocks), len(blocks))
        sample = pd.concat([blocks[i].assign(unit=j) for j, i in enumerate(pick)])
        draws.append(stat(_share_fit(sample, **est_kw)))
    return np.std(draws, ddof=1)


def _hand_discrete_se(df, levels, cohorts):
    """Closed-form per-unit scores of a never-treated-control discrete fit.

    Written from the estimator's definition, one 2x2 per cohort, period and dose
    level, with every post cell of a cohort weighted equally and the cohorts
    weighted by size. Returns the SEs of (ATT, ATT(d), ACRT(d), overall ACRT).
    """
    y = df.pivot(index="unit", columns="time", values="y")
    units = df.groupby("unit").first()
    g, d = units["first_treat"].to_numpy(), units["dose"].to_numpy()
    levels = np.asarray(levels, dtype=float)
    n, k = len(g), len(levels)
    L = np.diag(1.0 / np.diff(np.r_[0.0, levels]))
    L = L - np.diag(1.0 / np.diff(levels), -1)
    level_of = np.searchsorted(levels, d)
    ctrl = g == 0
    n_treated = np.isin(g, cohorts).sum()
    # columns: ATT, ATT(d_1..k), ACRT(d_1..k), overall ACRT
    psi, theta, pooled = np.zeros((n, 2 + 2 * k)), {}, np.zeros(2 + 2 * k)
    for c in cohorts:
        post = [t for t in y.columns if t >= c]
        tr = g == c
        share = tr.sum() / n_treated
        theta[c] = np.zeros(2 + 2 * k)
        cells = []
        for t in post:
            dy = (y[t] - y[c - 1]).to_numpy()
            mu0 = dy[ctrl].mean()
            s_att, s_beta, beta = np.zeros(n), np.zeros((n, k)), np.zeros(k)
            s_att[tr] = (dy[tr] - dy[tr].mean()) / tr.sum()
            s_att[ctrl] = -(dy[ctrl] - mu0) / ctrl.sum()
            for j in range(k):
                at = tr & (level_of == j)
                beta[j] = dy[at].mean() - mu0
                s_beta[ctrl, j] = s_att[ctrl]
            X = (level_of[tr, None] == np.arange(k)).astype(float)
            A, resid, h, s2 = dose_fit(X, dy[tr])
            # Leverage-corrected residuals; a noiseless fit has none.
            s_beta[tr] = A.T * hc2(resid, h)[:, None]
            acrt = L @ beta
            mix = np.bincount(level_of[tr], minlength=k) / tr.sum()
            s_acrt = s_beta @ L.T
            s_glob = s_acrt @ mix
            s_glob[tr] += (acrt[level_of[tr]] - mix @ acrt) / tr.sum()
            w = share / len(post)
            if s2 > 1e-20:
                rows = np.vstack([np.zeros(k), np.eye(k), L, mix @ L])
                cells.append((w * A.T @ rows.T, resid, h, s2))
            psi += w * np.column_stack([s_att, s_beta, s_acrt, s_glob])
            cell = np.r_[dy[tr].mean() - mu0, beta, acrt, mix @ acrt]
            theta[c] += cell / len(post)
        pooled = pooled + (absorbed(cells) if cells else 0.0)
    total = sum((g == c).sum() / n_treated * theta[c] for c in cohorts)
    for c in cohorts:
        psi[g == c] += (theta[c] - total) / n_treated
    se = np.sqrt((psi**2).sum(axis=0) + pooled)
    return se[0], se[1 : 1 + k], se[1 + k : 1 + 2 * k], se[-1]


def _headline_ses(res):
    return np.r_[res.se, res.overall_acrt_se, res.dose_response_att.se, res.dose_response_acrt.se]


def _planning_panels():
    """Two-cohort panels with effects ``d**2`` (cohort 2) and ``1 + 3d`` (cohort 3).

    One with a continuous dose and one with doses 1 and 2, sharing cohorts, a
    covariate and weights.
    """
    rng = np.random.default_rng(3)
    n = 200
    cohort = rng.choice([0, 2, 3], n, p=[0.4, 0.4, 0.2])
    continuous, discrete = rng.uniform(0.5, 2, n), rng.choice([1.0, 2.0], n)
    x, w = rng.normal(size=n), rng.choice([0.5, 1.0, 3.0], n)
    out = []
    for dose in (continuous, discrete):
        effect = np.where(cohort == 2, dose**2, 1 + 3 * dose)
        noise = 0.5 * np.outer(x, [1, 2, 3]) + 0.3 * rng.normal(size=(n, 3))
        out.append(_share_panel(cohort, dose, effect, noise, x=x, w=w))
    return out


class TestShareAndDoseMixVariance:
    """The aggregation weights are estimated, so their variance belongs in the SE.

    Every (g, t) aggregate carries the cohort-share term, and overall ACRT also
    the treated dose-mix term, on the analytical and the bootstrap route
    (REGISTRY ContinuousDiD Note #12).
    """

    # ---- noiseless panels: all of the variance comes from the two terms ----

    def test_noiseless_cohort_shares(self):
        df, se = _noiseless_shares()
        for est_kw in (dict(treatment_type="discrete"), dict(degree=1, num_knots=0)):
            res = _share_fit(df, **est_kw)
            assert res.att == pytest.approx(1.5, abs=1e-12)
            assert res.se == pytest.approx(se, rel=1e-10)
            np.testing.assert_allclose(res.dose_response_att.se, se, rtol=1e-10)
            es = res.aggregate("event_study")
            at_zero = list(es.event_time).index(0)
            assert es.att[at_zero] == pytest.approx(1.5, abs=1e-12)
            assert es.se[at_zero] == pytest.approx(se, rel=1e-10)

    def test_noiseless_dose_mix(self):
        df, se = _noiseless_doses()
        res = _share_fit(df, treatment_type="discrete")
        assert res.overall_acrt == pytest.approx(2.5, abs=1e-12)
        assert res.overall_acrt_se == pytest.approx(se, rel=1e-10)

    def test_noiseless_multiplier_bootstrap(self, ci_params):
        n_boot = ci_params.bootstrap(999, min_n=199)
        tol = 0.40 if n_boot < 100 else 0.15
        df, se = _noiseless_shares()
        res = _share_fit(df, treatment_type="discrete", n_bootstrap=n_boot, seed=1)
        assert res.se == pytest.approx(se, rel=tol)
        np.testing.assert_allclose(res.dose_response_att.se, se, rtol=tol)
        assert res.event_study_effects[0]["se"] == pytest.approx(se, rel=tol)
        df, se = _noiseless_doses()
        res = _share_fit(df, treatment_type="discrete", n_bootstrap=n_boot, seed=1)
        assert res.overall_acrt_se == pytest.approx(se, rel=tol)

    def test_noiseless_bootstrap_over_units(self):
        df, se = _noiseless_shares()
        # Not the discrete fit: a resample can lose a dose level in cohort 3.
        sd = _unit_bootstrap_sd(df, lambda r: r.att, 500, degree=1, num_knots=0)
        assert sd == pytest.approx(se, rel=0.15)
        df, se = _noiseless_doses()
        sd = _unit_bootstrap_sd(df, lambda r: r.overall_acrt, 500, treatment_type="discrete")
        assert sd == pytest.approx(se, rel=0.15)

    # ---- hand calculation ----

    @pytest.mark.parametrize("cohorts", [(2,), (2, 3)])
    def test_hand_calc(self, cohorts):
        rng = np.random.default_rng(11)
        n = 90
        cohort = rng.choice([0, *cohorts], n)
        dose = rng.choice([1.0, 2.0, 4.0], n)
        effect = np.where(cohort == 2, dose**2, 1 + 3 * dose)
        df = _share_panel(cohort, dose, effect, rng.normal(size=(n, 3)))
        res = _share_fit(df, treatment_type="discrete")
        att, att_d, acrt_d, acrt = _hand_discrete_se(df, [1.0, 2.0, 4.0], cohorts)
        assert res.se == pytest.approx(att, rel=1e-10)
        np.testing.assert_allclose(res.dose_response_att.se, att_d, rtol=1e-10)
        np.testing.assert_allclose(res.dose_response_acrt.se, acrt_d, rtol=1e-10)
        assert res.overall_acrt_se == pytest.approx(acrt, rel=1e-10)

    def test_overall_acrt_averages_each_cohorts_own_doses(self):
        """Not the aggregated curve over the pooled doses, which would give 2.25."""
        cohort = np.repeat([2, 3, 0], [50, 50, 20])
        dose = np.r_[np.repeat([1.0, 2.0], [40, 10]), np.repeat([1.0, 2.0], [10, 40]), np.ones(20)]
        # Slopes (1, 4) in cohort 2 and (3, 1) in cohort 3.
        effect = np.where(cohort == 2, np.where(dose == 1, 1.0, 5.0), np.where(dose == 1, 3.0, 4.0))
        df = _share_panel(cohort, dose, effect)
        res = _share_fit(df, treatment_type="discrete")
        np.testing.assert_allclose(res.dose_response_acrt.effects, [2.0, 2.5], atol=1e-12)
        assert res.overall_acrt == pytest.approx(0.5 * 1.6 + 0.5 * 1.4, abs=1e-12)
        expected = _hand_discrete_se(df, [1.0, 2.0], (2, 3))[-1]
        assert res.overall_acrt_se == pytest.approx(expected, rel=1e-10)
        # Dose-mix variances 1.44 and 0.64 over 100 treated units, share deviation 0.1.
        assert expected == pytest.approx(np.sqrt(50 * 1.44 + 50 * 0.64 + 100 * 0.01) / 100)

        # Weights that keep the cohort masses equal (50 each) and reverse the dose mix.
        from diff_diff import SurveyDesign

        w = np.ones(len(cohort))
        for g, by_dose in ((2, (0.5, 3.0)), (3, (3.0, 0.5))):
            w[cohort == g] = np.where(dose[cohort == g] == 1, *by_dose)
        df = _share_panel(cohort, dose, effect, w=w)
        fit_kw = dict(survey_design=SurveyDesign(weights="w"))
        res = _share_fit(df, fit_kw, treatment_type="discrete")
        # Cohort means of the slopes: 0.4 * 1 + 0.6 * 4 and 0.6 * 3 + 0.4 * 1.
        assert res.overall_acrt == pytest.approx(0.5 * 2.8 + 0.5 * 2.2, abs=1e-12)
        slope = np.where(cohort == 2, np.where(dose == 1, 1.0, 4.0), np.where(dose == 1, 3.0, 1.0))
        own = np.where(cohort == 2, 2.8, 2.2)
        psi = np.where(cohort > 0, w * ((slope - own) + (own - 2.5)) / 100, 0.0)
        n = len(psi)
        assert res.overall_acrt_se == pytest.approx(np.sqrt(n / (n - 1) * (psi**2).sum()))

    def test_equal_cohort_effects_add_nothing(self):
        """Equal effects leave no share term, not even at rounding level."""
        cohort = np.repeat([2, 3, 4, 0], [2, 15, 18, 20])
        dose = 1.0 + np.arange(len(cohort)) % 2
        df = _share_panel(cohort, dose, np.ones(len(cohort)), periods=(1, 2, 3, 4, 5))
        res = _share_fit(df, treatment_type="discrete")
        post = [gt for gt in res.group_time_effects if gt[1] >= gt[0]]
        assert {g for g, _ in post} == {2, 3, 4}
        assert res.se == 0.0
        assert_nan_inference(
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
        )

    def test_equal_effects_over_unequal_post_periods_add_nothing(self):
        """The plain mean of three 0.1 cells is 0.10000000000000002, of two 0.1."""
        cohort = np.repeat([2, 3, 0], 4)
        df = _share_panel(cohort, np.tile([1, 1, 2, 2], 3), np.full(12, 0.1), periods=(1, 2, 3, 4))
        res = _share_fit(df, treatment_type="discrete")
        assert res.se == 0.0
        assert_nan_inference(
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
        )

    def test_units_with_a_missing_dose_do_not_enter_the_shares(self):
        """They are left out of the point estimate's cohort sizes."""
        cohort = np.repeat([2, 3, 0], [20, 10, 20])
        dose = np.tile([1.0, 2.0], 25)
        dose[10:20] = np.nan
        df = _share_panel(cohort, dose, np.where(cohort == 2, 1.0, 3.0))
        for data in (df, df[~df["unit"].between(10, 19)]):
            res = _share_fit(data, treatment_type="discrete")
            es = res.aggregate("event_study").to_dataframe().set_index("event_time")
            assert res.att == pytest.approx(2.0)
            # Ten units a cohort, each one effect unit away from the mean.
            assert res.se == pytest.approx(np.sqrt(20) / 20, rel=1e-10)
            assert es.loc[0, "se"] == pytest.approx(np.sqrt(20) / 20, rel=1e-10)

    @staticmethod
    def _lone_level_fit(n_bootstrap=0, fit_kw=None, early=(39, 1), late=(20, 20), **columns):
        """Doses 1 and 2 held by ``early`` units of cohort 2 and ``late`` of cohort 3."""
        cohort = np.repeat([2, 3, 0], [sum(early), sum(late), 60])
        dose = np.concatenate([np.repeat([1.0, 2.0], early), np.repeat([1.0, 2.0], late)])
        dose = np.concatenate([dose, np.zeros(60)])
        noise = np.random.default_rng(4).normal(size=(len(cohort), 3))
        columns = {k: v(cohort, dose) for k, v in columns.items()}
        df = _share_panel(cohort, dose, dose, noise, **columns)
        est = ContinuousDiD(treatment_type="discrete", n_bootstrap=n_bootstrap, seed=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(df, **_SHARE_KW, **(fit_kw or {}))
        return res, [
            str(w.message) for w in caught if "fits a treated unit exactly" in str(w.message)
        ]

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_single_unit_dose_level_warns(self, n_bootstrap, weighted):
        """Dose 2 is common in the panel, but one (positive-weight) unit of cohort 2 has it."""
        kw = {}
        if weighted:
            from diff_diff import SurveyDesign

            def w(cohort, dose):
                w = np.ones(len(cohort))
                w[np.flatnonzero((cohort == 2) & (dose == 2))[1:]] = 0.0
                return w

            kw = dict(early=(30, 10), w=w, fit_kw=dict(survey_design=SurveyDesign(weights="w")))
        res, messages = self._lone_level_fit(n_bootstrap, **kw)
        assert len(messages) == 1
        assert "(cohort 2: dose [2.0])" in messages[0] and "cohort 3" not in messages[0]
        # Since #980 the unit's error enters through a plug-in variance (Note #14).
        assert "model-based variance" in messages[0] and "overall ATT" not in messages[0]
        # The estimates and their standard errors are kept.
        assert np.all(np.isfinite(res.dose_response_att.effects))
        assert np.all(res.dose_response_att.se > 0)

    def test_single_unit_warning_scope(self):
        assert self._lone_level_fit(early=(38, 2))[1] == []
        # 25 controls: at least 20 residual df for the lone unit's error scale.
        cohort = np.repeat([2, 3, 0], [1, 10, 25])
        noise = np.random.default_rng(4).normal(size=(36, 3))
        df = _share_panel(cohort, np.ones(36), np.ones(36), noise)
        with pytest.warns(UserWarning, match=r"overall ATT \(cohort\(s\) \[2\]\).*event-study"):
            ContinuousDiD(treatment_type="discrete").fit(df, **_SHARE_KW)

    def test_single_unit_warning_with_withheld_inference(self):
        """One treated unit and one control: the control side withholds the
        inference, and nothing estimates the unit's error variance (Note #14)."""
        noise = np.random.default_rng(4).normal(size=(2, 2))
        df = _share_panel(np.array([2, 0]), np.ones(2), np.ones(2), noise, periods=(1, 2))
        with pytest.warns(UserWarning, match="residual degrees of freedom needed to estimate"):
            res = ContinuousDiD(treatment_type="discrete").fit(df, **_SHARE_KW)
        assert np.isnan(res.se) and np.isnan(res.dose_response_att.se).all()

    def test_single_unit_warning_names_only_returned_targets(self):
        """The panel ends before cohort 4 is treated: it has only a placebo cell."""
        for n_early in (10, 1):
            cohort = np.repeat([2, 4, 0], [n_early, 1, 25])
            n = len(cohort)
            noise = np.random.default_rng(4).normal(size=(n, 2))
            df = _share_panel(cohort, np.ones(n), np.ones(n), noise, periods=(1, 2))
            with pytest.warns(UserWarning, match="a single treated unit in total") as caught:
                ContinuousDiD(treatment_type="discrete").fit(df, **_SHARE_KW)
            message = next(str(w.message) for w in caught if "in total" in str(w.message))
            if n_early == 1:
                assert "overall ATT (cohort(s) [2])" in message
                assert "bins they enter (cohort(s) [2, 4])" in message
            else:
                assert "bins they enter (cohort(s) [4])" in message
                assert "overall ATT" not in message and "ACRT" not in message

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    def test_spline_identified_by_one_unit_warns(self, n_bootstrap):
        """Four distinct doses and a cubic: the lone unit at dose 4 is fitted exactly."""
        cohort = np.repeat([2, 0], [41, 60])
        for lone, dose in ((True, 4.0), (False, 3.0)):
            doses = np.concatenate([np.tile([1.0, 2.0, 3.0], 14)[:40], [dose], np.zeros(60)])
            if not lone:
                doses[:2] = 4.0
            df = _share_panel(cohort, doses, doses, np.random.default_rng(4).normal(size=(101, 3)))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = ContinuousDiD(n_bootstrap=n_bootstrap, seed=1).fit(df, **_SHARE_KW)
            exact = [str(w.message) for w in caught if "fits a treated unit" in str(w.message)]
            assert len(exact) == int(lone)
            assert not lone or "(cohort 2: dose [4.0])" in exact[0]
            assert np.all(res.dose_response_att.se > 0)

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_exact_fit_is_found_in_an_ill_conditioned_spline(self, n_bootstrap, weighted):
        """Doses 1.5 and 1.50005: an inverse-Gram leverage comes out below 1 - 1e-8."""
        from diff_diff import SurveyDesign

        cohort = np.repeat([2, 0], [86, 60])
        dose = np.concatenate([np.repeat([1.0, 1.5, 1.50005, 3.0], [30, 1, 25, 30]), np.zeros(60)])
        noise = np.random.default_rng(4).normal(size=(146, 2))
        df = _share_panel(cohort, dose, dose, noise, periods=(1, 2), w=np.full(146, 2.0))
        kw = dict(survey_design=SurveyDesign(weights="w")) if weighted else {}
        est = ContinuousDiD(dvals=np.array([1.5]), n_bootstrap=n_bootstrap, seed=1)
        with pytest.warns(UserWarning, match=r"exactly \(cohort 2: dose \[1\.5\]\).*model-based"):
            est.fit(df, **_SHARE_KW, **kw)

    # ---- CallawaySantAnna: the binarized event study is the same estimator ----

    @pytest.mark.parametrize(
        "case",
        ["never", "not_yet", "reg", "strata_psu", "jk1", "anticipation"],
    )
    def test_event_study_matches_callaway_santanna(self, monkeypatch, case):
        from diff_diff import CallawaySantAnna, SurveyDesign

        df, _ = _planning_panels()
        df["stratum"], df["psu"] = df["unit"] % 4, df["unit"] // 2
        # PSUs must nest in strata.
        df["stratum"] = df["psu"] % 4
        est_kw, fit_kw = {}, {}
        if case == "not_yet":
            est_kw = dict(control_group="not_yet_treated")
        elif case == "reg":
            fit_kw = dict(covariates=["x"])
        elif case == "strata_psu":
            fit_kw = dict(survey_design=SurveyDesign(weights="w", strata="stratum", psu="psu"))
        elif case == "jk1":
            w = df.groupby("unit")["w"].first().to_numpy()
            rep = _jk1_columns(w, np.arange(len(w)) % 20)
            names = [f"rw{r}" for r in range(rep.shape[1])]
            df = pd.concat(
                [df, pd.DataFrame(rep[df["unit"]], columns=names, index=df.index)], axis=1
            )
            fit_kw = dict(
                survey_design=SurveyDesign(
                    weights="w", replicate_weights=names, replicate_method="JK1"
                )
            )
        elif case == "anticipation":
            est_kw = dict(anticipation=1)
            df = df.assign(
                time=df["time"] + 1, first_treat=df["first_treat"] + (df["first_treat"] > 0)
            )
            first = df[df["time"] == 2].assign(time=1)
            first["y"] = np.random.default_rng(0).normal(size=len(first))
            df = pd.concat([df, first], ignore_index=True)
        reg = dict(estimation_method="reg")
        ours = _share_fit(df, fit_kw, degree=2, num_knots=0, **reg, **est_kw)
        cs_kw = {k: v for k, v in _SHARE_KW.items() if k != "dose"}
        theirs = _quiet(CallawaySantAnna(**reg, **est_kw).fit, df, **cs_kw, **fit_kw)
        a = ours.aggregate("event_study").to_dataframe().set_index("event_time")
        b = theirs.aggregate("event_study").to_dataframe().set_index("event_time")
        shared = a.index.intersection(b.index)
        assert {-1, 0, 1} <= set(shared)
        np.testing.assert_allclose(a.loc[shared, "att"], b.loc[shared, "att"], rtol=1e-8)
        if case in ("strata_psu", "jk1"):
            # CallawaySantAnna's default is the linear variance; the jackknife of Note #21
            # is compared with its vcov_type="jackknife" in test_continuous_did.py.
            assert not np.allclose(a.loc[shared, "se"], b.loc[shared, "se"], rtol=1e-4)
            monkeypatch.setattr("diff_diff.continuous_did._jackknife_means", lambda *a: None)
            ours = _share_fit(df, fit_kw, degree=2, num_knots=0, **reg, **est_kw)
            a = ours.aggregate("event_study").to_dataframe().set_index("event_time")
        np.testing.assert_allclose(a.loc[shared, "se"], b.loc[shared, "se"], rtol=1e-8)

    def test_matches_r_did_aggte(self, tmp_path):
        """did::aggte is the reference: ptetools scales its share term by P(treated)."""
        if not _check_r_did():
            pytest.skip("R with did and jsonlite not available")
        df, _ = _planning_panels()
        path = tmp_path / "panel.csv"
        df.to_csv(path, index=False)
        code = f"""
        suppressMessages(library(did))
        d <- read.csv("{path}")
        a <- att_gt("y", "time", "unit", "first_treat", data = d, bstrap = FALSE,
                    cband = FALSE, est_method = "reg", control_group = "nevertreated")
        g <- aggte(a, type = "group", bstrap = FALSE, cband = FALSE)
        e <- aggte(a, type = "dynamic", bstrap = FALSE, cband = FALSE)
        cat(jsonlite::toJSON(list(att = g$overall.att, se = g$overall.se, egt = e$egt,
            es_att = e$att.egt, es_se = e$se.egt), auto_unbox = TRUE, digits = NA))
        """
        out = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr
        r = json.loads(out.stdout)
        res = _share_fit(df, degree=2, num_knots=0)
        assert res.att == pytest.approx(r["att"], rel=1e-6)
        assert res.se == pytest.approx(r["se"], rel=1e-6)
        es = res.aggregate("event_study").to_dataframe().set_index("event_time").loc[r["egt"]]
        np.testing.assert_allclose(es["att"], r["es_att"], rtol=1e-6)
        np.testing.assert_allclose(es["se"], r["es_se"], rtol=1e-6)

    # ---- refit jackknife: the paths without a closed form above ----

    @pytest.mark.parametrize("case", ["reg", "dr", "discrete", "weighted"])
    def test_delete_one_unit_jackknife(self, case):
        from diff_diff import SurveyDesign

        continuous, discrete = _planning_panels()
        df = discrete if case == "discrete" else continuous
        # Interior grid points and no interior knots: every refit has one target.
        est_kw = dict(degree=2, num_knots=0, dvals=np.array([0.8, 1.7]))
        fit_kw = {}
        if case in ("reg", "dr"):
            est_kw["estimation_method"] = case
            fit_kw = dict(covariates=["x"])
        elif case == "discrete":
            est_kw = dict(treatment_type="discrete")
            counts = df[df["first_treat"] > 0].groupby(["first_treat", "dose"])["unit"].nunique()
            assert counts.min() >= 2
        else:
            fit_kw = dict(survey_design=SurveyDesign(weights="w"))

        def estimates(data):
            r = _share_fit(data, fit_kw, **est_kw)
            return np.r_[r.att, r.overall_acrt, r.dose_response_att.effects]

        n = df["unit"].nunique()
        refits = np.array([estimates(df[df["unit"] != u]) for u in range(n)])
        jack = np.sqrt((n - 1) / n * ((refits - refits.mean(axis=0)) ** 2).sum(axis=0))
        ratio = _headline_ses(_share_fit(df, fit_kw, **est_kw))[: len(jack)] / jack
        assert np.all((ratio > 0.92) & (ratio < 1.05)), (case, ratio)

    # ---- the two routes agree ----

    @pytest.mark.parametrize("design", ["plain", "stratified"])
    def test_bootstrap_matches_analytical(self, design, ci_params):
        from diff_diff import SurveyDesign

        df, _ = _planning_panels()
        df["psu"] = df["unit"] // 2
        df["stratum"] = df["psu"] % 4
        fit_kw = {}
        if design == "stratified":
            fit_kw = dict(survey_design=SurveyDesign(weights="w", strata="stratum", psu="psu"))
        est_kw = dict(degree=2, num_knots=0, dvals=np.array([0.8, 1.7]))
        n_boot = ci_params.bootstrap(999, min_n=199)
        tol = 0.40 if n_boot < 100 else 0.15
        analytical = _share_fit(df, fit_kw, **est_kw)
        boot = _share_fit(df, fit_kw, n_bootstrap=n_boot, seed=2, **est_kw)
        np.testing.assert_allclose(_headline_ses(boot), _headline_ses(analytical), rtol=tol)
        np.testing.assert_allclose(
            boot.aggregate("event_study").se, analytical.aggregate("event_study").se, rtol=tol
        )

    # ---- saved results ----

    def test_older_kit_recomputes_with_the_share_term(self):
        """Kits pickled before the optional keys existed need no new field."""
        df, _ = _planning_panels()
        res = _share_fit(df, degree=2, num_knots=0)
        fresh = res.aggregate("event_study")
        bookkeeping = res._aggregation_kit.bookkeeping
        bookkeeping.pop("design_unit_rows")
        for payload in bookkeeping["gt_es_payload"].values():
            payload.pop("control_variance_unidentified")
        np.testing.assert_array_equal(res.aggregate("event_study").se, fresh.se)

    # ---- coverage ----

    @pytest.mark.slow
    def test_coverage_with_sampled_cohorts(self):
        """Cohorts are redrawn in every panel, so their shares vary as in sampling."""
        dvals = np.array([0.8, 1.25, 1.7])
        truth = np.r_[2.75, 8 / 3, (2 * dvals**2 + 1 + 3 * dvals) / 3]
        est, se = [], []
        for seed in range(500):
            rng = np.random.default_rng(seed)
            cohort = rng.choice([0, 2, 3], 240, p=[0.4, 0.4, 0.2])
            dose = rng.uniform(0.5, 2, 240)
            effect = np.where(cohort == 2, dose**2, 1 + 3 * dose)
            df = _share_panel(cohort, dose, effect, 0.3 * rng.normal(size=(240, 3)))
            r = _share_fit(df, degree=2, num_knots=0, dvals=dvals)
            est.append(np.r_[r.att, r.overall_acrt, r.dose_response_att.effects])
            se.append(_headline_ses(r)[: len(truth)])
        est, se = np.array(est), np.array(se)
        coverage = np.mean(np.abs(est - truth) < 1.96 * se, axis=0)
        # These 500 draws are favourable. Over 4,000 the overall ACRT covers 0.963
        # with calibration 1.07 (Note #18 is slightly conservative), the rest 0.95.
        assert np.all((coverage > 0.92) & (coverage < 0.985)), coverage
        calibration = se.mean(axis=0) / est.std(axis=0, ddof=1)
        assert np.all((calibration > 0.9) & (calibration < 1.13)), calibration
