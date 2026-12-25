"""
Tests for diagnostics module (placebo tests).

Tests the placebo test functions for validating DiD assumptions.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from diff_diff import DifferenceInDifferences
from diff_diff._backend import HAS_RUST_BACKEND
from diff_diff.diagnostics import (
    PlaceboTestResults,
    leave_one_out_test,
    permutation_test,
    placebo_group_test,
    placebo_timing_test,
    run_all_placebo_tests,
    run_placebo_test,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def panel_data_parallel_trends():
    """Create panel data where parallel trends holds."""
    np.random.seed(42)

    n_units = 50
    n_treated = 25
    n_periods = 6  # Periods 0-2 are pre-treatment, 3-5 are post-treatment

    data = []
    for unit in range(n_units):
        is_treated = unit < n_treated
        unit_effect = np.random.normal(0, 1)

        for period in range(n_periods):
            y = 10.0
            y += unit_effect
            y += period * 0.5  # Common time trend

            # Treatment effect only in post periods
            if is_treated and period >= 3:
                y += 3.0  # True ATT = 3.0

            y += np.random.normal(0, 0.5)

            data.append(
                {
                    "unit": unit,
                    "period": period,
                    "treated": int(is_treated),
                    "post": int(period >= 3),
                    "outcome": y,
                }
            )

    return pd.DataFrame(data)


@pytest.fixture
def panel_data_violated_trends():
    """Create panel data where parallel trends is violated."""
    np.random.seed(42)

    n_units = 50
    n_treated = 25
    n_periods = 6

    data = []
    for unit in range(n_units):
        is_treated = unit < n_treated
        unit_effect = np.random.normal(0, 1)

        for period in range(n_periods):
            y = 10.0
            y += unit_effect
            y += period * 0.5  # Common time trend

            # Differential pre-trend for treated (violation!)
            if is_treated:
                y += period * 0.8  # Treated growing faster

            # Treatment effect only in post periods
            if is_treated and period >= 3:
                y += 3.0

            y += np.random.normal(0, 0.5)

            data.append(
                {
                    "unit": unit,
                    "period": period,
                    "treated": int(is_treated),
                    "post": int(period >= 3),
                    "outcome": y,
                }
            )

    return pd.DataFrame(data)


@pytest.fixture
def simple_panel_data():
    """Simple panel data for basic tests."""
    np.random.seed(42)

    data = []
    for unit in range(20):
        is_treated = unit < 10

        for period in [0, 1, 2, 3]:
            y = 10.0 + np.random.normal(0, 1)

            if period >= 2:
                y += 2.0  # Time effect

            if is_treated and period >= 2:
                y += 5.0  # Treatment effect

            data.append(
                {
                    "unit": unit,
                    "period": period,
                    "treated": int(is_treated),
                    "post": int(period >= 2),
                    "outcome": y,
                }
            )

    return pd.DataFrame(data)


# =============================================================================
# PlaceboTestResults Tests
# =============================================================================


class TestPlaceboTestResults:
    """Tests for PlaceboTestResults dataclass."""

    def test_summary_format(self):
        """Test summary produces readable output."""
        results = PlaceboTestResults(
            test_type="fake_timing",
            placebo_effect=0.5,
            se=0.2,
            t_stat=2.5,
            p_value=0.02,
            conf_int=(0.1, 0.9),
            n_obs=100,
            is_significant=True,
        )

        summary = results.summary()

        assert "Placebo Test Results" in summary
        assert "fake_timing" in summary
        assert "0.5" in summary
        assert "WARNING" in summary  # Because significant

    def test_summary_not_significant(self):
        """Test summary for non-significant result."""
        results = PlaceboTestResults(
            test_type="permutation",
            placebo_effect=0.1,
            se=0.5,
            t_stat=0.2,
            p_value=0.85,
            conf_int=(-0.9, 1.1),
            n_obs=100,
            is_significant=False,
        )

        summary = results.summary()

        assert "The observed effect is not unusually large (p >= 0.05)" in summary
        assert "parallel trends" not in summary

    def test_to_dict(self):
        """Test conversion to dictionary."""
        results = PlaceboTestResults(
            test_type="fake_timing",
            placebo_effect=0.5,
            se=0.2,
            t_stat=2.5,
            p_value=0.02,
            conf_int=(0.1, 0.9),
            n_obs=100,
            is_significant=True,
            original_effect=3.0,
        )

        d = results.to_dict()

        assert d["test_type"] == "fake_timing"
        assert d["placebo_effect"] == 0.5
        assert d["original_effect"] == 3.0

    def test_to_dataframe(self):
        """Test conversion to DataFrame."""
        results = PlaceboTestResults(
            test_type="fake_timing",
            placebo_effect=0.5,
            se=0.2,
            t_stat=2.5,
            p_value=0.02,
            conf_int=(0.1, 0.9),
            n_obs=100,
            is_significant=True,
        )

        df = results.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_significance_stars(self):
        """Test significance stars property."""
        # Very significant
        r1 = PlaceboTestResults(
            test_type="test",
            placebo_effect=0,
            se=1,
            t_stat=0,
            p_value=0.0001,
            conf_int=(0, 0),
            n_obs=100,
            is_significant=True,
        )
        assert r1.significance_stars == "***"

        # Not significant
        r2 = PlaceboTestResults(
            test_type="test",
            placebo_effect=0,
            se=1,
            t_stat=0,
            p_value=0.5,
            conf_int=(0, 0),
            n_obs=100,
            is_significant=False,
        )
        assert r2.significance_stars == ""


# =============================================================================
# Fake Timing Test
# =============================================================================


class TestPlaceboTimingTest:
    """Tests for fake timing placebo test."""

    def test_basic_fake_timing(self, simple_panel_data):
        """Test basic fake timing test."""
        results = placebo_timing_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            fake_treatment_period=1,
            post_periods=[2, 3],
        )

        assert isinstance(results, PlaceboTestResults)
        assert results.test_type == "fake_timing"
        assert results.fake_period == 1

    def test_fake_timing_no_effect_when_parallel(self, panel_data_parallel_trends):
        """Should find no significant effect when parallel trends holds."""
        results = placebo_timing_test(
            panel_data_parallel_trends,
            outcome="outcome",
            treatment="treated",
            time="period",
            fake_treatment_period=1,
            post_periods=[3, 4, 5],
        )

        # With parallel trends, placebo effect should not be significant
        # Using a lenient threshold since this is statistical
        assert results.p_value > 0.01 or abs(results.placebo_effect) < 1.0

    def test_fake_timing_detects_violation(self, panel_data_violated_trends):
        """Should detect effect when parallel trends violated."""
        results = placebo_timing_test(
            panel_data_violated_trends,
            outcome="outcome",
            treatment="treated",
            time="period",
            fake_treatment_period=1,
            post_periods=[3, 4, 5],
        )

        # With violated trends, should see larger placebo effect
        # The differential trend should create a detectable effect
        assert abs(results.placebo_effect) > 0.3

    def test_fake_timing_invalid_period_raises(self, simple_panel_data):
        """Test error when fake period is a post period."""
        with pytest.raises(ValueError, match="must be a pre-treatment period"):
            placebo_timing_test(
                simple_panel_data,
                outcome="outcome",
                treatment="treated",
                time="period",
                fake_treatment_period=3,  # This is a post period
                post_periods=[2, 3],
            )

    def test_fake_timing_returns_original_effect(self, simple_panel_data):
        """Test that original effect is included."""
        results = placebo_timing_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            fake_treatment_period=1,
            post_periods=[2, 3],
        )

        assert results.original_effect is not None
        assert results.original_se is not None


# =============================================================================
# Fake Group Test
# =============================================================================


class TestPlaceboGroupTest:
    """Tests for fake group placebo test."""

    def test_basic_fake_group(self, simple_panel_data):
        """Test basic fake group test."""
        # Use some control units as fake treated
        control_units = simple_panel_data[simple_panel_data["treated"] == 0]["unit"].unique()
        fake_treated = list(control_units[:3])

        results = placebo_group_test(
            simple_panel_data,
            outcome="outcome",
            time="period",
            unit="unit",
            fake_treated_units=fake_treated,
            post_periods=[2, 3],
        )

        assert isinstance(results, PlaceboTestResults)
        assert results.test_type == "fake_group"
        assert results.fake_group == fake_treated

    def test_fake_group_empty_raises(self, simple_panel_data):
        """Test error when fake group is empty."""
        with pytest.raises(ValueError, match="non-empty list"):
            placebo_group_test(
                simple_panel_data,
                outcome="outcome",
                time="period",
                unit="unit",
                fake_treated_units=[],
                post_periods=[2, 3],
            )


# =============================================================================
# Permutation Test
# =============================================================================


class TestPermutationTest:
    """Tests for permutation inference."""

    def test_basic_permutation(self, simple_panel_data):
        """Test basic permutation test."""
        results = permutation_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
            n_permutations=50,
            seed=42,
        )

        assert isinstance(results, PlaceboTestResults)
        assert results.test_type == "permutation"
        assert results.n_permutations == 50

    def test_permutation_p_value_range(self, simple_panel_data):
        """P-value should be in (0, 1]."""
        results = permutation_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
            n_permutations=50,
            seed=42,
        )

        assert 0 < results.p_value <= 1

    def test_permutation_null_distribution(self, simple_panel_data):
        """Null distribution should be approximately centered at zero."""
        results = permutation_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
            n_permutations=100,
            seed=42,
        )

        # Mean of null distribution should be close to zero
        # (but not exactly, due to finite permutations)
        assert abs(np.mean(results.permutation_distribution)) < 2.0

    def test_permutation_reproducibility(self, simple_panel_data):
        """Same seed gives same results."""
        results1 = permutation_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
            n_permutations=50,
            seed=42,
        )

        results2 = permutation_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
            n_permutations=50,
            seed=42,
        )

        assert results1.p_value == results2.p_value
        np.testing.assert_array_equal(
            results1.permutation_distribution, results2.permutation_distribution
        )

    def test_permutation_detects_true_effect(self, simple_panel_data):
        """Should detect when true effect exists."""
        results = permutation_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
            n_permutations=100,
            seed=42,
        )

        # Original effect should be outside the bulk of null distribution
        assert results.original_effect is not None
        assert abs(results.original_effect) > 3.0  # True effect is 5.0


# =============================================================================
# Leave-One-Out Test
# =============================================================================


class TestLeaveOneOutTest:
    """Tests for leave-one-out sensitivity."""

    def test_basic_leave_one_out(self, simple_panel_data):
        """Test basic LOO test."""
        results = leave_one_out_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
        )

        assert isinstance(results, PlaceboTestResults)
        assert results.test_type == "leave_one_out"
        assert results.leave_one_out_effects is not None

    def test_loo_returns_all_treated_units(self, simple_panel_data):
        """Should have estimate for each treated unit."""
        results = leave_one_out_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
        )

        # Get number of treated units
        n_treated = simple_panel_data[simple_panel_data["treated"] == 1]["unit"].nunique()

        assert len(results.leave_one_out_effects) == n_treated

    def test_loo_detects_influential_unit(self):
        """Should detect when one unit drives results."""
        np.random.seed(42)

        # Create data where one unit has extreme effect
        data = []
        for unit in range(10):
            is_treated = unit < 5

            for period in [0, 1]:
                y = 10.0 + np.random.normal(0, 0.5)

                if period == 1:
                    y += 1.0

                if is_treated and period == 1:
                    if unit == 0:
                        y += 20.0  # Extreme influential unit
                    else:
                        y += 2.0  # Normal treatment effect

                data.append(
                    {
                        "unit": unit,
                        "period": period,
                        "treated": int(is_treated),
                        "post": period,
                        "outcome": y,
                    }
                )

        df = pd.DataFrame(data)

        results = leave_one_out_test(
            df,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
        )

        effects = list(results.leave_one_out_effects.values())

        # Dropping unit 0 should significantly change the estimate
        # High variance in LOO effects indicates influential unit
        assert np.std(effects) > 1.0

    def test_loo_summary_shows_stats(self, simple_panel_data):
        """Test that summary shows LOO statistics."""
        results = leave_one_out_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
        )

        summary = results.summary()

        assert "Leave-One-Out Summary" in summary
        assert "Units analyzed" in summary
        assert "Mean effect" in summary

    def test_loo_single_valid_effect_nan_inference(self):
        """SE should be NaN when only 1 valid LOO effect (len(valid_effects) <= 1)."""
        from tests.conftest import assert_nan_inference

        # Unit 0: treated, both periods (the only unit providing a valid LOO effect)
        # Unit 1: treated, pre-period only → removing unit 0 leaves unit 1 with
        #   no post-treatment data, making treated*post unidentified → NaN ATT
        # Controls: units 2-5 with both periods
        data = []
        data.append({"unit": 0, "post": 0, "outcome": 1.0, "treated": 1})
        data.append({"unit": 0, "post": 1, "outcome": 4.0, "treated": 1})
        data.append({"unit": 1, "post": 0, "outcome": 1.5, "treated": 1})
        for u in [2, 3, 4, 5]:
            data.append({"unit": u, "post": 0, "outcome": 1.0, "treated": 0})
            data.append({"unit": u, "post": 1, "outcome": 2.0, "treated": 0})

        df = pd.DataFrame(data)

        import warnings

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = leave_one_out_test(
                df,
                outcome="outcome",
                treatment="treated",
                post="post",
                unit="unit",
            )

        # Only 1 valid LOO effect → SE should be NaN (not 0.0)
        assert np.isnan(result.se), f"SE should be NaN with 1 valid effect, got {result.se}"
        assert_nan_inference(
            {
                "se": result.se,
                "t_stat": result.t_stat,
                "p_value": result.p_value,
                "conf_int": result.conf_int,
            }
        )


# =============================================================================
# run_placebo_test dispatcher
# =============================================================================


class TestRunPlaceboTest:
    """Tests for run_placebo_test dispatcher."""

    def test_dispatch_fake_timing(self, simple_panel_data):
        """Test dispatch to fake timing test."""
        results = run_placebo_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            test_type="fake_timing",
            fake_treatment_period=1,
            post_periods=[2, 3],
        )

        assert results.test_type == "fake_timing"

    def test_dispatch_permutation(self, simple_panel_data):
        """Test dispatch to permutation test."""
        results = run_placebo_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            test_type="permutation",
            post_periods=[2, 3],
            n_permutations=50,
            seed=42,
        )

        assert results.test_type == "permutation"

    def test_dispatch_leave_one_out(self, simple_panel_data):
        """Test dispatch to LOO test."""
        results = run_placebo_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            test_type="leave_one_out",
            post_periods=[2, 3],
        )

        assert results.test_type == "leave_one_out"

    def test_invalid_test_type_raises(self, simple_panel_data):
        """Test error on invalid test type."""
        with pytest.raises(ValueError, match="test_type must be one of"):
            run_placebo_test(
                simple_panel_data,
                outcome="outcome",
                treatment="treated",
                time="post",
                test_type="invalid_type",
            )

    def test_permutation_requires_unit(self, simple_panel_data):
        """Test that permutation requires unit."""
        with pytest.raises(ValueError, match="unit is required"):
            run_placebo_test(
                simple_panel_data,
                outcome="outcome",
                treatment="treated",
                time="post",
                test_type="permutation",
            )


# =============================================================================
# run_all_placebo_tests
# =============================================================================


class TestRunAllPlaceboTests:
    """Tests for comprehensive placebo suite."""

    def test_runs_all_tests(self, panel_data_parallel_trends):
        """Should run fake timing, permutation, and LOO."""
        results = run_all_placebo_tests(
            panel_data_parallel_trends,
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            pre_periods=[0, 1, 2],
            post_periods=[3, 4, 5],
            n_permutations=50,
            seed=42,
        )

        # Fake timing tests for periods 1 and 2, plus permutation and LOO -
        # every one a real result on a six-period calendar column (through
        # 3.x the two dummy-consuming tests came back as error dicts here).
        assert set(results) == {"fake_timing_1", "fake_timing_2", "permutation", "leave_one_out"}
        for key, value in results.items():
            assert isinstance(value, PlaceboTestResults), (key, value)
        assert results["permutation"].test_type == "permutation"
        assert results["leave_one_out"].test_type == "leave_one_out"
        assert np.isfinite(results["permutation"].p_value)
        assert np.isfinite(results["leave_one_out"].placebo_effect)

    def test_returns_dict_structure(self, simple_panel_data):
        """Should return properly structured dict."""
        results = run_all_placebo_tests(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            pre_periods=[0, 1],
            post_periods=[2, 3],
            n_permutations=20,
            seed=42,
        )

        assert isinstance(results, dict)
        assert set(results) == {"fake_timing_1", "permutation", "leave_one_out"}
        for key, value in results.items():
            assert isinstance(value, PlaceboTestResults), (key, value)


class TestIntervalLevel:
    """The interval, the verdict and the printed level all follow ``alpha``."""

    ALPHAS = [0.01, 0.05, 0.10]

    @staticmethod
    def _did(data, treatment, post, alpha):
        return DifferenceInDifferences(alpha=alpha).fit(
            data, outcome="outcome", treatment=treatment, post=post
        )

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_fake_timing(self, simple_panel_data, alpha):
        args = dict(outcome="outcome", treatment="treated", time="period", alpha=alpha)
        args.update(fake_treatment_period=1, post_periods=[2, 3])
        pre = simple_panel_data[simple_panel_data["period"] < 2].copy()
        pre["fake"] = (pre["period"] >= 1).astype(int)
        expected = self._did(pre, "treated", "fake", alpha)
        suite = run_all_placebo_tests(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            pre_periods=[0, 1],
            post_periods=[2, 3],
            n_permutations=5,
            alpha=alpha,
            seed=1,
        )
        for result in (
            placebo_timing_test(simple_panel_data, **args),
            run_placebo_test(simple_panel_data, test_type="fake_timing", **args),
            suite["fake_timing_1"],
        ):
            assert result.conf_int == expected.conf_int
            assert result.p_value == expected.p_value
            assert result.is_significant == (expected.p_value < alpha)

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_fake_group(self, simple_panel_data, alpha):
        controls = simple_panel_data[simple_panel_data["treated"] == 0].copy()
        fake_units = sorted(controls["unit"].unique())[:5]
        controls["fake"] = controls["unit"].isin(fake_units).astype(int)
        controls["after"] = (controls["period"] >= 2).astype(int)
        expected = self._did(controls, "fake", "after", alpha)
        args = dict(outcome="outcome", treatment="treated", time="period", unit="unit")
        args.update(post_periods=[2, 3], alpha=alpha)
        for result in (
            placebo_group_test(simple_panel_data, fake_treated_units=fake_units, **args),
            run_placebo_test(
                simple_panel_data, test_type="fake_group", fake_treatment_group=fake_units, **args
            ),
        ):
            assert result.conf_int == expected.conf_int
            assert result.p_value == expected.p_value

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_permutation_and_leave_one_out(self, simple_panel_data, alpha):
        args = dict(outcome="outcome", treatment="treated", time="period", unit="unit")
        args.update(post_periods=[2, 3], alpha=alpha)
        perm = run_placebo_test(
            simple_panel_data, test_type="permutation", n_permutations=40, seed=1, **args
        )
        draws = perm.permutation_distribution
        assert perm.conf_int == pytest.approx(np.quantile(draws, [alpha / 2, 1 - alpha / 2]))
        loo = run_placebo_test(simple_panel_data, test_type="leave_one_out", **args)
        effects = np.array(list(loo.leave_one_out_effects.values()))
        half = stats.t.ppf(1 - alpha / 2, len(effects) - 1) * effects.std(ddof=1)
        assert loo.conf_int == pytest.approx((effects.mean() - half, effects.mean() + half))

    @pytest.mark.parametrize("alpha", [0.05, 0.10])
    def test_wild_bootstrap_interval_agrees_with_its_p_value(self, simple_panel_data, alpha):
        data = simple_panel_data.assign(state=simple_panel_data["unit"] % 6)
        result = placebo_timing_test(
            data,
            outcome="outcome",
            treatment="treated",
            time="period",
            fake_treatment_period=1,
            post_periods=[2, 3],
            alpha=alpha,
            inference="wild_bootstrap",
            cluster="state",
            n_bootstrap=199,
            seed=1,
        )
        lower, upper = result.conf_int
        assert np.isfinite([lower, upper]).all()
        assert (result.p_value < alpha) == (lower > 0 or upper < 0)

    @pytest.mark.parametrize("kind", ["fake_timing", "fake_group", "leave_one_out"])
    def test_undefined_inference_gets_no_verdict(self, simple_panel_data, kind):
        data = simple_panel_data.assign(outcome=0.0)
        controls = sorted(data.loc[data["treated"] == 0, "unit"].unique())
        result = run_placebo_test(
            data,
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            test_type=kind,
            fake_treatment_period=1,
            fake_treatment_group=controls[:3],
            post_periods=[2, 3],
            alpha=0.10,
        )
        assert np.isnan(result.p_value)
        summary = result.summary()
        assert "Inference is undefined" in summary
        assert "p >=" not in summary and "consistent with" not in summary
        assert ("parallel trends" in summary) == (kind != "leave_one_out")
        if kind == "leave_one_out":
            assert "Dropping one gives estimates from 0.0000 to 0.0000." in summary

    def test_summary_answers_the_question_of_each_test(self, simple_panel_data):
        """Parallel untreated trends and a true effect of 5."""
        args = dict(outcome="outcome", treatment="treated", time="period", unit="unit")
        args.update(post_periods=[2, 3], n_permutations=99, seed=1)
        args.update(fake_treatment_period=1, fake_treatment_group=[10, 11, 12, 13, 14])
        text = {}
        for kind in ("fake_timing", "fake_group", "permutation", "leave_one_out"):
            result = run_placebo_test(simple_panel_data, test_type=kind, **args)
            if kind in ("permutation", "leave_one_out"):
                assert result.is_significant
            head, text[kind] = result.summary().split("Interpretation")
            assert ("95% of effects under reassignment: [" in head) == (kind == "permutation")
            assert ("Heuristic range (not a CI): [" in head) == (kind == "leave_one_out")
            draws = kind in ("permutation", "leave_one_out")
            assert ("95% CI: [" in head) != draws
            assert ("Std. dev. of estimates:" in head) == draws
            assert ("Standard error:" in head) != draws
        assert "The observed effect is unusually large (p < 0.05)" in text["permutation"]
        assert "randomly reassigned treatment" in text["permutation"]
        assert "The p-value and range are heuristics" in text["leave_one_out"]
        effects = list(result.leave_one_out_effects.values())
        assert f"estimates from {min(effects):.4f} to {max(effects):.4f}." in text["leave_one_out"]
        for kind in ("permutation", "leave_one_out"):
            assert "parallel trends" not in text[kind] and "WARNING" not in text[kind]
        for kind in ("fake_timing", "fake_group"):
            assert "the parallel trends assumption" in text[kind]

    @pytest.mark.parametrize("kind", ["fake_timing", "fake_group"])
    def test_interval_at_a_tiny_alpha(self, simple_panel_data, kind):
        result = run_placebo_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            test_type=kind,
            fake_treatment_period=1,
            fake_treatment_group=[10, 11, 12, 13, 14],
            post_periods=[2, 3],
            alpha=1e-17,
        )
        rows = 40  # 20 units x 2 pre-periods, or 10 controls x 4 periods
        assert result.n_obs == rows
        critical = (result.conf_int[1] - result.placebo_effect) / result.se
        assert np.isfinite(critical)
        # The t tail through the incomplete beta function, without a t quantile
        df = rows - 4
        tail = special.betainc(df / 2, 0.5, df / (df + critical**2))
        assert tail == pytest.approx(1e-17, rel=1e-6, abs=0)
        assert result.placebo_effect - result.conf_int[0] == pytest.approx(critical * result.se)

    @pytest.mark.parametrize("backend", ["python", "rust"])
    @pytest.mark.parametrize("noise", [0.0, 1.0])
    def test_permutation_p_value_is_invariant(self, monkeypatch, backend, noise):
        """Units, level and row order of the outcome, without and with noise."""
        if backend == "rust" and not HAS_RUST_BACKEND:
            pytest.skip("Rust backend not available")
        monkeypatch.setattr("diff_diff.linalg.HAS_RUST_BACKEND", backend == "rust")
        unit, period = np.divmod(np.arange(120), 6)
        data = pd.DataFrame({"unit": unit, "treated": (unit < 10) * 1, "post": (period >= 3) * 1})
        z = np.random.default_rng(0).normal(size=120)
        data["y"] = 100 + data["treated"] + 0.5 * data["post"] + noise * z
        # Reversed periods within each unit: the units, so the draws, keep their order
        order = np.lexsort((-period, unit))
        variants = [data.assign(y=y) for y in (data.y, data.y * 3, data.y / 3, data.y + 1000)]
        p_values = []
        for panel in [*variants, data.iloc[order]]:
            args = dict(outcome="y", treatment="treated", post="post", unit="unit")
            result = permutation_test(panel, **args, n_permutations=199, seed=1)
            p_values.append(result.p_value)
            if noise:
                draws = np.abs(result.permutation_distribution)
                count = np.sum(draws >= abs(result.original_effect))
                assert result.p_value == (1 + count) / 200
        assert len(set(p_values)) == 1
        assert (p_values[0] == 1.0) == (noise == 0.0)

    def test_undefined_observed_effect_has_no_p_value(self):
        """Without treated rows after treatment the observed effect is NaN, so is its rank."""
        unit, period = np.divmod(np.arange(120), 4)
        data = pd.DataFrame({"unit": unit, "treated": (unit < 10) * 1, "post": (period >= 2) * 1})
        data["y"] = np.random.default_rng(0).normal(size=120)
        data = data[(data["treated"] == 0) | (data["post"] == 0)]
        args = dict(outcome="y", treatment="treated", post="post", unit="unit")
        result = permutation_test(
            data, **args, n_permutations=99, seed=1, rank_deficient_action="silent"
        )
        assert np.isnan(result.original_effect)
        assert np.isnan(result.p_value) and not result.is_significant
        assert "unusually large" not in result.summary()

    def test_a_high_level_does_not_create_ties(self):
        """Effect 0.007, no draw above 0.001: an outcome near 5e8 keeps the smallest p-value."""
        unit, period = np.divmod(np.arange(4800), 4)
        data = pd.DataFrame({"unit": unit, "treated": (unit < 600) * 1, "post": (period >= 2) * 1})
        noise = 0.005 * np.random.default_rng(0).normal(size=4800)
        # Multiples of 2**-20, so that adding 2**29 is exact
        y = np.round((noise + 0.0074 * data["treated"] * data["post"]) * 2**20) / 2**20
        args = dict(outcome="y", treatment="treated", post="post", unit="unit")
        for level in (0.0, 2.0**29):
            result = permutation_test(data.assign(y=y + level), **args, n_permutations=99, seed=1)
            assert result.p_value == 0.01

    def test_no_t_statistic_from_rounding_residue(self):
        """Every assignment has an effect of exactly zero, computed as about 1e-13."""
        unit, period = np.divmod(np.arange(120), 6)
        data = pd.DataFrame({"unit": unit, "treated": (unit < 10) * 1, "post": (period >= 3) * 1})
        data["y"] = 100 + data["treated"] + 0.5 * data["post"]
        args = dict(outcome="y", treatment="treated", post="post", unit="unit")
        result = permutation_test(data, **args, n_permutations=99, seed=1)
        assert result.p_value == 1.0
        assert np.isnan(result.t_stat)

    def test_degenerate_permutation_keeps_its_verdict(self, simple_panel_data):
        result = run_placebo_test(
            simple_panel_data.assign(outcome=0.0),
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            test_type="permutation",
            post_periods=[2, 3],
            n_permutations=10,
            seed=1,
            alpha=0.10,
        )
        assert result.p_value == 1.0
        assert "(p >= 0.1)" in result.summary()

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_summary_names_the_level(self, alpha):
        for p_value, text in ((alpha / 2, f"(p < {alpha:g})"), (0.5, f"(p >= {alpha:g})")):
            summary = PlaceboTestResults(
                test_type="fake_timing",
                placebo_effect=1.0,
                se=0.5,
                t_stat=2.0,
                p_value=p_value,
                conf_int=(0.0, 2.0),
                n_obs=10,
                is_significant=p_value < alpha,
                alpha=alpha,
            ).summary()
            assert text in summary


# =============================================================================
# Wrapper calendar contract (ledger rows M-156 / M-157, 4.0 item 9b)
# =============================================================================


class TestPlaceboWrapperCalendarContract:
    """``time`` is the calendar column; the post dummy is derived from ``post_periods``."""

    @pytest.mark.parametrize(
        "test_type", ["fake_timing", "fake_group", "permutation", "leave_one_out"]
    )
    @pytest.mark.parametrize("post_periods", [None, []])
    def test_run_placebo_test_requires_post_periods(
        self, simple_panel_data, test_type, post_periods
    ):
        with pytest.raises(ValueError, match="post_periods is required"):
            run_placebo_test(
                simple_panel_data,
                outcome="outcome",
                treatment="treated",
                time="period",
                unit="unit",
                test_type=test_type,
                fake_treatment_period=1,
                fake_treatment_group=[15, 16],
                post_periods=post_periods,
                n_permutations=10,
                seed=0,
            )

    @pytest.mark.parametrize("post_periods", [None, []])
    def test_run_all_requires_post_periods_and_raises_not_error_dict(
        self, simple_panel_data, post_periods
    ):
        # post_periods is a required positional on run_all_placebo_tests, so
        # omitting it is Python's own TypeError; None / [] reach the helper and
        # raise BEFORE the try blocks (never recorded as an error dict).
        with pytest.raises(ValueError, match="post_periods is required"):
            run_all_placebo_tests(
                simple_panel_data,
                outcome="outcome",
                treatment="treated",
                time="period",
                unit="unit",
                pre_periods=[0, 1],
                post_periods=post_periods,
                n_permutations=10,
                seed=0,
            )

    def test_misspelled_time_column_raises_value_error(self, simple_panel_data):
        with pytest.raises(ValueError, match="time column 'perido' not found"):
            run_all_placebo_tests(
                simple_panel_data,
                outcome="outcome",
                treatment="treated",
                time="perido",
                unit="unit",
                pre_periods=[0, 1],
                post_periods=[2, 3],
            )

    def test_post_periods_absent_from_time_column_raises(self, simple_panel_data):
        with pytest.raises(ValueError, match=r"post_periods values \[7\] do not occur"):
            run_placebo_test(
                simple_panel_data,
                outcome="outcome",
                treatment="treated",
                time="period",
                unit="unit",
                test_type="permutation",
                post_periods=[3, 7],
                n_permutations=10,
                seed=0,
            )

    def test_nan_in_time_column_raises(self, simple_panel_data):
        data = simple_panel_data.copy()
        data.loc[data.index[:3], "period"] = np.nan
        with pytest.raises(ValueError, match="has missing values"):
            run_all_placebo_tests(
                data,
                outcome="outcome",
                treatment="treated",
                time="period",
                unit="unit",
                pre_periods=[0, 1],
                post_periods=[2, 3],
            )

    def test_preexisting_placebo_post_column_raises(self, simple_panel_data):
        data = simple_panel_data.copy()
        data["_placebo_post"] = 0
        with pytest.raises(ValueError, match="already has a '_placebo_post' column"):
            run_placebo_test(
                data,
                outcome="outcome",
                treatment="treated",
                time="period",
                unit="unit",
                test_type="leave_one_out",
                post_periods=[2, 3],
            )

    def test_wrapper_does_not_mutate_input(self, simple_panel_data):
        before = simple_panel_data.copy()
        run_placebo_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            test_type="permutation",
            post_periods=[2, 3],
            n_permutations=10,
            seed=0,
        )
        pd.testing.assert_frame_equal(simple_panel_data, before)
        assert "_placebo_post" not in simple_panel_data.columns

    def test_permutation_parity_with_direct_callee(self, simple_panel_data):
        """The derived dummy reproduces ``post`` exactly, so the wrapper equals the callee bitwise."""
        assert (
            simple_panel_data["post"] == simple_panel_data["period"].isin([2, 3]).astype(int)
        ).all()
        via_wrapper = run_placebo_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            test_type="permutation",
            post_periods=[2, 3],
            n_permutations=40,
            seed=7,
        )
        direct = permutation_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
            n_permutations=40,
            seed=7,
        )
        assert via_wrapper.placebo_effect == direct.placebo_effect
        assert via_wrapper.p_value == direct.p_value
        np.testing.assert_array_equal(
            via_wrapper.permutation_distribution, direct.permutation_distribution
        )

    @pytest.mark.parametrize("label_kind", ["pandas_timestamp", "numpy_datetime64"])
    def test_datetime_calendar_column_with_either_scalar_kind(self, simple_panel_data, label_kind):
        """Datetime periods: ``post_periods`` may be pandas Timestamps or NumPy datetime64
        scalars (``data[time].values[...]``) - membership is dtype-aware, never a Python-set
        hash comparison, so both spellings validate and reproduce the direct callees."""
        data = simple_panel_data.copy()
        data["date"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(data["period"] * 30, unit="D")
        dates = np.sort(data["date"].unique().to_numpy(dtype="datetime64[ns]"))
        if label_kind == "numpy_datetime64":
            post_dates = list(dates[2:])
            assert all(isinstance(d, np.datetime64) for d in post_dates)
        else:
            post_dates = [pd.Timestamp(d) for d in dates[2:]]
            assert all(isinstance(d, pd.Timestamp) for d in post_dates)
        assert (data["post"] == data["date"].isin(post_dates).astype(int)).all()
        for test_type in ("permutation", "leave_one_out"):
            via_wrapper = run_placebo_test(
                data,
                outcome="outcome",
                treatment="treated",
                time="date",
                unit="unit",
                test_type=test_type,
                post_periods=post_dates,
                n_permutations=20,
                seed=3,
            )
            if test_type == "permutation":
                direct = permutation_test(
                    data,
                    outcome="outcome",
                    treatment="treated",
                    post="post",
                    unit="unit",
                    n_permutations=20,
                    seed=3,
                )
            else:
                direct = leave_one_out_test(
                    data, outcome="outcome", treatment="treated", post="post", unit="unit"
                )
            assert via_wrapper.placebo_effect == direct.placebo_effect
            assert via_wrapper.p_value == direct.p_value
        suite = run_all_placebo_tests(
            data,
            outcome="outcome",
            treatment="treated",
            time="date",
            unit="unit",
            pre_periods=list(dates[:2]),
            post_periods=post_dates,
            n_permutations=20,
            seed=3,
        )
        for key, value in suite.items():
            assert isinstance(value, PlaceboTestResults), (key, value)

    def test_leave_one_out_parity_with_direct_callee(self, simple_panel_data):
        via_wrapper = run_placebo_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            time="period",
            unit="unit",
            test_type="leave_one_out",
            post_periods=[2, 3],
        )
        direct = leave_one_out_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
        )
        assert via_wrapper.placebo_effect == direct.placebo_effect
        assert via_wrapper.p_value == direct.p_value
        np.testing.assert_array_equal(
            via_wrapper.leave_one_out_effects, direct.leave_one_out_effects
        )


class TestDiagnosticsTStatNaN:
    """Tests for NaN t_stat when SE is invalid in diagnostic functions."""

    def test_permutation_test_tstat_nan_when_se_zero(self):
        """permutation_test t_stat is NaN when SE is zero (all permutations identical)."""
        np.random.seed(42)

        # Create data where all units have deterministic outcomes
        # so permutation distribution has zero variance
        n_units = 20
        data = []
        for unit in range(n_units):
            is_treated = unit < n_units // 2
            for post in [0, 1]:
                y = 5.0
                if is_treated and post == 1:
                    y += 2.0
                data.append(
                    {
                        "unit": unit,
                        "post": post,
                        "outcome": y,
                        "treated": int(is_treated),
                    }
                )

        df = pd.DataFrame(data)

        import warnings

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = permutation_test(
                df,
                outcome="outcome",
                treatment="treated",
                post="post",
                unit="unit",
                n_permutations=20,
                seed=42,
            )

        se = result.se
        t_stat = result.t_stat

        if not np.isfinite(se) or se == 0:
            assert np.isnan(t_stat), f"permutation t_stat should be NaN when SE={se}, got {t_stat}"
        else:
            expected = result.original_effect / se
            assert np.isclose(t_stat, expected), (
                f"permutation t_stat should be effect/SE, " f"expected {expected}, got {t_stat}"
            )

    def test_leave_one_out_tstat_nan_when_se_zero(self):
        """leave_one_out_test t_stat and CI are NaN when SE is zero."""
        np.random.seed(42)

        # Create data where leaving out any unit gives identical results
        # (deterministic outcomes, no noise)
        n_units = 20
        data = []
        for unit in range(n_units):
            is_treated = unit < n_units // 2
            for post in [0, 1]:
                y = 5.0
                if is_treated and post == 1:
                    y += 2.0
                data.append(
                    {
                        "unit": unit,
                        "post": post,
                        "outcome": y,
                        "treated": int(is_treated),
                    }
                )

        df = pd.DataFrame(data)

        import warnings

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = leave_one_out_test(
                df,
                outcome="outcome",
                treatment="treated",
                post="post",
                unit="unit",
            )

        se = result.se
        t_stat = result.t_stat

        if not np.isfinite(se) or se == 0:
            assert np.isnan(t_stat), f"LOO t_stat should be NaN when SE={se}, got {t_stat}"
            ci = result.conf_int
            assert np.isnan(ci[0]) and np.isnan(
                ci[1]
            ), f"LOO conf_int should be (NaN, NaN) when SE={se}, got {ci}"

    def test_permutation_tstat_consistency(self, simple_panel_data):
        """permutation_test t_stat = effect/SE when SE is valid."""
        result = permutation_test(
            simple_panel_data,
            outcome="outcome",
            treatment="treated",
            post="post",
            unit="unit",
            n_permutations=50,
            seed=42,
        )

        se = result.se
        t_stat = result.t_stat

        if not np.isfinite(se) or se == 0:
            assert np.isnan(t_stat), f"t_stat should be NaN when SE={se}, got {t_stat}"
        else:
            expected = result.original_effect / se
            assert np.isclose(
                t_stat, expected
            ), f"t_stat should be effect/SE, expected {expected}, got {t_stat}"
