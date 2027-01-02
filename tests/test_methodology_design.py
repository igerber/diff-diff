"""Methodology tests for diff_diff.design (diagnose_design).

``docs/methodology/REGISTRY.md`` ``## DesignDiagnosis`` is the contract. The
source papers evaluate their procedures on CPS data that is not reproduced
here; these tests reproduce the *shape* of their findings on simulated panels
and pin the library choices the registry documents.

Sources: Bertrand, Duflo & Mullainathan (2004); Mizushima & Powell (2025);
Blair, Cooper, Coppock & Humphreys (2019). Paper reviews:
``docs/methodology/papers/``.
"""

import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from diff_diff import (
    CallawaySantAnna,
    DifferenceInDifferences,
    ImputationDiD,
    SunAbraham,
    TwoWayFixedEffects,
    diagnose_design,
)


def ar1_panel(n_units, n_periods, rho, seed, unit_sd=1.0):
    """Unit effects plus a stationary AR(1) error, no treatment anywhere."""
    rng = np.random.default_rng(seed)
    errors = np.empty((n_units, n_periods))
    state = rng.normal(size=n_units)
    for t in range(n_periods):
        state = rho * state + np.sqrt(1.0 - rho**2) * rng.normal(size=n_units)
        errors[:, t] = state
    y = rng.normal(scale=unit_sd, size=(n_units, 1)) + errors
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n_units), n_periods),
            "period": np.tile(np.arange(1, n_periods + 1), n_units),
            "y": y.ravel(),
        }
    )


def diagnose(panel, estimators, **kwargs):
    kwargs.setdefault("seed", 7)
    kwargs.setdefault("progress", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return diagnose_design(panel, "y", "unit", "period", estimators, **kwargs)


@pytest.fixture(scope="module")
def serial_correlation_result():
    """50 units x 21 periods, rho = 0.8: the Bertrand et al. AR(1) design."""
    panel = ar1_panel(50, 21, 0.8, seed=1)
    return diagnose(
        panel,
        {
            "twfe_classical": TwoWayFixedEffects(vcov_type="classical"),
            "twfe_clustered": TwoWayFixedEffects(),
        },
        cohort_periods=[11],
        treatment_fraction=0.5,
        effect_sizes=[0.25, 0.5, 1.0],
        n_simulations=300,
    )


class TestSerialCorrelationOverRejection:
    """Bertrand, Duflo & Mullainathan (2004), Table II Panel B, in shape.

    With serially correlated outcomes and an absorbing treatment, standard
    errors that ignore within-unit correlation reject a true null far above
    the nominal level; clustering on the unit restores it.
    """

    def test_unclustered_standard_errors_over_reject(self, serial_correlation_result):
        null = serial_correlation_result.power_results["twfe_classical"][0]
        assert null.true_effect == 0.0
        assert null.rejection_rate > 0.25
        assert serial_correlation_result.size_controlled["twfe_classical"] is False

    def test_unit_clustered_standard_errors_are_near_nominal(self, serial_correlation_result):
        null = serial_correlation_result.power_results["twfe_clustered"][0]
        assert null.rejection_rate < 0.12
        assert serial_correlation_result.size_controlled["twfe_clustered"] is True

    def test_both_variants_share_point_estimates(self, serial_correlation_result):
        """Same estimator, same placebo draws: only the inference differs."""
        cells = serial_correlation_result.power_results
        for i in range(4):
            assert cells["twfe_classical"][i].mean_estimate == pytest.approx(
                cells["twfe_clustered"][i].mean_estimate, abs=1e-10
            )

    def test_coverage_mirrors_size_under_the_null(self, serial_correlation_result):
        for cells in serial_correlation_result.power_results.values():
            null = cells[0]
            assert null.coverage == pytest.approx(1.0 - null.rejection_rate, abs=1e-12)


class TestEffectInjection:
    """Bertrand et al. (2004), pp.259, 261: add the effect to treated observations."""

    def test_power_rises_with_the_injected_effect(self, serial_correlation_result):
        cells = serial_correlation_result.power_results["twfe_clustered"]
        powers = [cell.power for cell in cells]
        assert powers[0] < powers[1] < powers[2] <= powers[3]
        assert powers[3] > 0.8

    def test_estimates_are_unbiased_for_the_injected_effect(self, serial_correlation_result):
        cells = serial_correlation_result.power_results["twfe_clustered"]
        for cell in cells:
            # Bias is the same at every effect: the placebo draws are shared.
            assert cell.bias == pytest.approx(cells[0].bias, abs=1e-10)
            assert abs(cell.bias) < 4.0 * cell.std_estimate / np.sqrt(cell.n_simulations)

    def test_over_rejecting_test_shows_inflated_power(self, serial_correlation_result):
        """The raw rejection rate of an over-sized test is not size-adjusted."""
        cells = serial_correlation_result.power_results
        assert cells["twfe_classical"][1].power > cells["twfe_clustered"][1].power


class TestFewTreatedUnits:
    """Mizushima & Powell (2025), in shape: asymptotic inference over-rejects
    when very few units are treated, and is near nominal when many are."""

    estimators = staticmethod(lambda: [CallawaySantAnna(), ImputationDiD(), SunAbraham()])

    def test_two_treated_units_over_reject(self):
        result = diagnose(
            ar1_panel(40, 12, 0.5, seed=2),
            self.estimators(),
            cohort_periods=[8],
            n_treated=2,
            n_simulations=300,
        )
        for label, cells in result.power_results.items():
            assert cells[0].rejection_rate > 0.15, label
            assert result.size_controlled[label] is False, label

    def test_twenty_treated_units_are_near_nominal(self):
        result = diagnose(
            ar1_panel(40, 12, 0.5, seed=2),
            self.estimators(),
            cohort_periods=[8],
            n_treated=20,
            n_simulations=300,
        )
        for label, cells in result.power_results.items():
            assert cells[0].rejection_rate < 0.12, label


class TestDocumentedChoices:
    """Library choices recorded as Notes in REGISTRY ``## DesignDiagnosis``."""

    def test_rmse_is_the_existing_sample_sd_form(self, serial_correlation_result):
        """Not Blair et al.'s root mean squared error: the variance term uses ddof=1."""
        cell = serial_correlation_result.power_results["twfe_clustered"][2]
        estimates = np.array([r["estimate"] for r in cell.simulation_results])
        bias = estimates.mean() - cell.true_effect
        assert cell.rmse == pytest.approx(np.sqrt(bias**2 + estimates.std(ddof=1) ** 2))
        root_mse = np.sqrt(np.mean((estimates - cell.true_effect) ** 2))
        n = len(estimates)
        assert cell.rmse**2 - root_mse**2 == pytest.approx(estimates.var(ddof=1) / n)

    def test_mde_is_close_to_the_normal_multiplier(self):
        """For a correctly sized test the MDE is about (z_{1-a/2} + z_power) standard errors."""
        panel = ar1_panel(60, 10, 0.0, seed=3)
        result = diagnose(
            panel,
            {"did": DifferenceInDifferences(cluster="unit")},
            cohort_periods=[6],
            treatment_fraction=0.5,
            n_simulations=300,
            power=0.8,
        )
        assert result.size_controlled["did"] is True
        spread = result.power_results["did"][0].std_estimate
        multiplier = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
        assert result.mde["did"] == pytest.approx(multiplier * spread, rel=0.25)
        assert result.mde_results["did"].power_at_mde >= 0.8

    def test_no_mde_for_an_estimator_that_fails_the_size_check(self):
        result = diagnose(
            ar1_panel(50, 21, 0.8, seed=1),
            {"twfe_classical": TwoWayFixedEffects(vcov_type="classical")},
            cohort_periods=[11],
            treatment_fraction=0.5,
            n_simulations=200,
            power=0.8,
        )
        assert result.size_controlled["twfe_classical"] is False
        assert np.isnan(result.mde["twfe_classical"])
        assert result.mde_results == {}

    def test_fixed_panel_and_resampled_panel_both_run(self):
        """``resample_units=False`` reassigns treatment on the panel as observed."""
        panel = ar1_panel(30, 10, 0.3, seed=4)
        kwargs = dict(cohort_periods=[6], treatment_fraction=0.5, n_simulations=100)
        estimator = {"did": DifferenceInDifferences(cluster="unit")}
        resampled = diagnose(panel, estimator, **kwargs)
        fixed = diagnose(panel, estimator, resample_units=False, **kwargs)
        assert resampled.resample_units is True and fixed.resample_units is False
        assert fixed.power_results["did"][0].n_simulations == 100
        # Different designs, hence different draws.
        assert (
            fixed.power_results["did"][0].mean_estimate
            != resampled.power_results["did"][0].mean_estimate
        )

    def test_staggered_declaration_draws_each_unit_from_the_declared_periods(self):
        panel = ar1_panel(40, 12, 0.3, seed=5)
        result = diagnose(
            panel,
            [CallawaySantAnna(), ImputationDiD()],
            cohort_periods=[6, 8, 10],
            n_treated=18,
            effect_sizes=[1.0],
            n_simulations=100,
        )
        for label, cells in result.power_results.items():
            assert cells[1].mean_estimate == pytest.approx(1.0, abs=0.15), label
            assert cells[1].power > cells[0].power, label


@pytest.fixture(scope="module")
def locked():
    """The AR(1) comparison of two variants, and the lock of one of them."""
    panel = ar1_panel(50, 21, 0.8, seed=1)
    result = diagnose(
        panel,
        {
            "twfe_classical": TwoWayFixedEffects(vcov_type="classical"),
            "twfe_clustered": TwoWayFixedEffects(),
        },
        cohort_periods=[11],
        treatment_fraction=0.5,
        effect_sizes=[0.5],
        n_simulations=300,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lock = result.lock("twfe_clustered", data=panel, progress=False)
    return result, lock


class TestLockRerun:
    """Library choice (REGISTRY ``## DesignDiagnosis``, lock rerun).

    When several estimators were compared, the lock reruns the chosen one
    alone on the same panel with new placebo draws. The tests pin that the
    rerun is a correctly sized, separate run of the declared design. How much
    of the overstatement from choosing it removes is measured by
    ``benchmarks/python/design_lock_rerun.py`` (see ``TestLockRerunEvidence``).
    """

    def test_rerun_uses_the_diagnosed_panel(self, locked):
        result, lock = locked
        assert result.n_periods == lock.n_periods == 21
        assert lock.data_sha256 == result.data_sha256
        assert lock.time_periods == result.time_periods

    def test_rerun_of_a_correctly_sized_estimator_is_near_nominal(self, locked):
        _, lock = locked
        null = lock.rerun_results[0]
        assert null["true_effect"] == 0.0
        assert null["rejection_rate"] < 0.12
        assert lock.size_controlled is True

    def test_rerun_is_separate_from_the_comparison(self, locked):
        result, lock = locked
        compared = result.power_results["twfe_clustered"]
        for cell, row in zip(compared, lock.rerun_results):
            assert row["true_effect"] == cell.true_effect
            assert row["mean_estimate"] != cell.mean_estimate
            assert row["n_simulations"] == cell.n_simulations


# Simulation artifact (generated by benchmarks/python/design_lock_rerun.py)
EVIDENCE = Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "design_lock_rerun.json"
LONG_WINDOW = ("S3_window", "S5_default_replicates")


@pytest.fixture(scope="module")
def evidence():
    # Skip, not fail, when the file is absent: the CI matrix runs the tests from an
    # isolated copy of tests/ that has no benchmarks/ directory (the repo convention
    # for every test reading benchmarks/data). The file is tracked, so runs from a
    # checkout read it.
    if not EVIDENCE.exists():
        pytest.skip(
            "benchmarks/data/design_lock_rerun.json is absent; regenerate it with "
            "`python benchmarks/python/design_lock_rerun.py --output "
            "benchmarks/data/design_lock_rerun.json`."
        )
    return json.loads(EVIDENCE.read_text())["scenarios"]


class TestLockRerunEvidence:
    """The numbers REGISTRY ``Note (lock rerun)`` quotes from the simulation."""

    def test_scenarios(self, evidence):
        assert set(evidence) == {
            "S1_typical",
            "S2_staggered",
            "S3_window",
            "S4_specification_search",
            "S5_default_replicates",
        }
        for scenario in evidence.values():
            assert scenario["n_panels"] == 400

    def test_holding_out_periods_moves_the_rerun_by_under_one_point(self, evidence):
        for name, scenario in evidence.items():
            assert abs(scenario["paired_difference"]) <= 0.01, name

    def test_selection_effect_is_small_on_the_same_panel(self, evidence):
        for name, scenario in evidence.items():
            arm = scenario["same_panel"]
            assert abs(arm["comparison_minus_reference"]) <= 0.03, name
            assert abs(arm["rerun_minus_reference"]) <= 0.02, name

    def test_shortened_comparison_understates_power_on_long_windows(self, evidence):
        for name in LONG_WINDOW:
            assert evidence[name]["held_out"]["comparison_minus_reference"] <= -0.10, name

    def test_size_verdict_near_the_threshold(self, evidence):
        """REGISTRY ``Note (size verdict near the threshold)``: the R = 500 scenario,
        regenerated under the floor of 1.5 x alpha."""
        arm = evidence["S5_default_replicates"]["same_panel"]
        assert round(100 * arm["rerun_size_fail"]) == 18
        by_candidate = arm["rerun_size_fail_by_candidate"]
        assert round(100 * by_candidate["imp"]) == 12
        assert round(100 * by_candidate["twfe_classical"]) == 41
        assert by_candidate["twfe"] == 0.0
        assert arm["picks"]["twfe_classical"] == 94
        assert round(100 * arm["reference_size_of_chosen"], 1) == 6.3
        reruns = json.loads(EVIDENCE.read_text())["meta"]["reruns"]
        assert set(reruns) == {"S5_default_replicates"}

    def test_lock_reports_the_rerun(self, evidence):
        recorded = [s["lock_matches_rerun"] for s in evidence.values() if s["lock_matches_rerun"]]
        assert len(recorded) == 4  # not the specification search: one estimator per call
        assert all(all(flags) for flags in recorded)


# ---------------------------------------------------------------------------
# Declared treated units: placebo dates (Doudchenko et al. 2019, in shape)
# and the random-units check
# ---------------------------------------------------------------------------

HALF = list(range(20))
FEW = list(range(5))


def diagnose_dates(panel, estimators=None, **kwargs):
    kwargs.setdefault("cohort_periods", [58])
    kwargs.setdefault("treated_units", HALF)
    kwargs.setdefault("n_pre", 6)
    kwargs.setdefault("n_simulations", 100)
    kwargs.setdefault("seed", 7)
    kwargs.setdefault("progress", False)
    estimators = estimators or [DifferenceInDifferences(cluster="unit")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return diagnose_design(panel, "y", "unit", "period", estimators, **kwargs)


def with_trend(panel, slope, units=HALF):
    out = panel.copy()
    declared = out["unit"].isin(units)
    out.loc[declared, "y"] += slope * out.loc[declared, "period"]
    return out


class TestPlaceboDates:
    """Moving a placebo date through the history of a declared set.

    40 units x 60 periods, AR(1) errors with rho = 0.3, six baseline periods
    and three post periods per fit (52 placebo dates), unit-clustered
    DifferenceInDifferences, 100 random-units draws.
    """

    label = "DifferenceInDifferences"

    @pytest.mark.parametrize("seed", [4, 5])
    def test_a_set_on_its_own_trend_fails_the_date_check_only(self, seed):
        """What the placebo dates add: random assignment makes parallel trends
        hold by construction, so the random-units check cannot see a declared
        set that drifts away; the placebo dates of that set can."""
        panel = with_trend(ar1_panel(40, 60, 0.3, seed=seed), slope=0.15)
        result = diagnose_dates(panel, power=0.8)
        assert result.power_results[self.label][0].rejection_rate > 0.5
        assert result._size_checks[self.label] == {"dates": False, "units": True}
        assert result.size_controlled[self.label] is False
        assert np.isnan(result.mde[self.label])

    @pytest.mark.parametrize("seed", [4, 5])
    def test_few_declared_units_fail_the_random_units_check_only(self, seed):
        """Mizushima & Powell, in shape: with five treated units the default
        cluster-robust test over-rejects. The placebo dates of one set, a
        handful of independent looks, cannot show that; the random-units check
        does, and the minimum detectable effect is withheld."""
        result = diagnose_dates(ar1_panel(40, 60, 0.3, seed=seed), treated_units=FEW, power=0.8)
        assert result._size_checks[self.label] == {"dates": True, "units": False}
        assert result._units_cells[self.label].rejection_rate > 0.10
        assert result.size_controlled[self.label] is False
        assert np.isnan(result.mde[self.label])
        text = " ".join(result.summary().split())
        assert "rejects too often when 5 units are treated at random" in text

    @pytest.mark.parametrize("seed", [4, 5])
    def test_a_set_that_moves_with_its_controls_passes_both(self, seed):
        result = diagnose_dates(ar1_panel(40, 60, 0.3, seed=seed), power=0.8)
        assert result._size_checks[self.label] == {"dates": True, "units": True}
        assert result.size_controlled[self.label] is True
        assert result._units_cells[self.label].rejection_rate < 0.08
        assert np.isfinite(result.mde[self.label])

    @pytest.mark.parametrize("seed", [4, 5])
    def test_the_reported_mde_is_detected_in_both_directions(self, seed):
        panel = ar1_panel(40, 60, 0.3, seed=seed)
        mde = diagnose_dates(panel, power=0.8).mde[self.label]
        cells = diagnose_dates(panel, effect_sizes=[mde, -mde]).power_results[self.label]
        assert cells[1].power >= 0.8
        assert cells[2].power >= 0.8
        # Near the multiplier of a correctly sized two-sided test at 80% power.
        assert 2.5 < mde / cells[0].mean_se < 3.6

    def test_just_below_the_mde_one_direction_falls_short(self):
        panel = ar1_panel(40, 60, 0.3, seed=4)
        mde = diagnose_dates(panel, power=0.8).mde[self.label]
        below = 0.9 * mde
        cells = diagnose_dates(panel, effect_sizes=[below, -below]).power_results[self.label]
        assert min(cells[1].power, cells[2].power) < 0.8

    def test_level_differences_and_common_shocks_do_not_matter(self):
        """Unit effects and period shocks difference out of every window."""
        panel = ar1_panel(40, 60, 0.3, seed=4)
        rng = np.random.default_rng(0)
        shifted = panel.copy()
        shifted["y"] += rng.normal(scale=5.0, size=40)[shifted["unit"].to_numpy()]
        shifted["y"] += rng.normal(scale=5.0, size=60)[shifted["period"].to_numpy() - 1]
        first = diagnose_dates(panel)
        second = diagnose_dates(shifted)
        for read in (
            lambda r: r.power_results[self.label][0],
            lambda r: r._units_cells[self.label],
        ):
            np.testing.assert_allclose(
                [row["estimate"] for row in read(second).simulation_results],
                [row["estimate"] for row in read(first).simulation_results],
                atol=1e-10,
            )
            assert read(second).rejection_rate == read(first).rejection_rate


# Simulation artifact (generated by benchmarks/python/placebo_dates_size_check.py)
DATES_EVIDENCE = (
    Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "placebo_dates_size_check.json"
)
# cell -> (histories, declared units, random-units draws, continuations, checked)
DATES_CELLS = {
    **{
        f"{s}_T{t}_K{k}_DifferenceInDifferences": (200, k, 500, 100, True)
        for s in ("S1", "S2")
        for t in (52, 104)
        for k in (5, 20)
    },
    **{
        f"{s}_T{t}_K20_DifferenceInDifferences": (200, 20, 500, 100, False)
        for s in ("S3", "S4")
        for t in (52, 104)
    },
    **{
        f"{s}_T104_K{k}_CallawaySantAnna": (100, k, 500, 100, True)
        for s in ("S1", "S2")
        for k in (5, 20)
    },
    "S1_T104_K5_CallawaySantAnnaJackknife": (40, 5, 200, 25, False),
    "S5_T104_K5_DifferenceInDifferencesDefault": (200, 5, 500, 100, False),
}


@pytest.fixture(scope="module")
def dates_evidence():
    # Skip, not fail, when the file is absent (see ``evidence`` above).
    if not DATES_EVIDENCE.exists():
        pytest.skip(
            "benchmarks/data/placebo_dates_size_check.json is absent; regenerate it with "
            "`python benchmarks/python/placebo_dates_size_check.py --output "
            "benchmarks/data/placebo_dates_size_check.json`."
        )
    return json.loads(DATES_EVIDENCE.read_text())


class TestPlaceboDatesEvidence:
    """The numbers the declared-units Notes of REGISTRY quote from the simulation."""

    @staticmethod
    def cells(payload, declared=None, estimator=None, scenarios=("S1", "S2")):
        return {
            name: cell
            for name, cell in payload["cells"].items()
            if name.split("_")[0] in scenarios
            and (declared is None or cell["n_declared"] == declared)
            and (estimator is None or name.endswith("_" + estimator))
        }

    def test_cells_and_their_configuration(self, dates_evidence):
        assert dates_evidence["meta"]["complete"] is True
        assert set(dates_evidence["cells"]) == set(DATES_CELLS)
        for name, (histories, declared, draws, continuations, checked) in DATES_CELLS.items():
            cell = dates_evidence["cells"][name]
            assert cell["n_histories"] == histories, name
            assert cell["n_declared"] == declared, name
            assert cell["n_draws"] == draws, name
            assert cell["n_continuations"] == continuations, name
            assert cell["checked"] is checked, name

    def test_effective_count_check(self, dates_evidence):
        """The effective count bounds the variance of the placebo-date rate."""
        for name, cell in dates_evidence["cells"].items():
            check = cell["effective_count_check"]
            assert cell["histories_losing_a_date"] == 0, name
            assert check["ratio"] <= 1.0 + 1.96 * check["bootstrap_se"], name
            assert check["holds"] is True, name
            assert check["ratio"] <= (0.28 if cell["checked"] else 0.41) + 1e-3, name
        persistent = self.cells(dates_evidence, scenarios=("S2",))
        assert max(c["effective_count_check"]["ratio"] for c in persistent.values()) > 0.25

    def test_reported_mde_is_detected(self, dates_evidence):
        checked = {n: c for n, c in self.cells(dates_evidence, declared=20).items() if c["checked"]}
        assert len(checked) == 6
        for name, cell in checked.items():
            check = cell["mde_check"]
            n = cell["n_histories"]
            assert check["applies"] is True and check["holds"] is True, name
            assert check["n_reported"] >= n / 2 and check["n_with_realized_power"] >= n / 2, name
            for side in ("realized_power_positive", "realized_power_negative"):
                assert 0.79 <= check[side]["mean"] <= 0.86, (name, side)

    def test_over_rejecting_tests_are_withheld(self, dates_evidence):
        assert dates_evidence["meta"]["over_rejection_check_has_a_cell"] is True
        few = {n: c for n, c in self.cells(dates_evidence, declared=5).items() if c["checked"]}
        assert len(few) == 6
        assert sum(c["n_histories"] for c in few.values()) == 1000
        for name, cell in few.items():
            check = cell["over_rejection_check"]
            assert check["over_rejects"] is True and check["holds"] is True, name
            assert cell["histories_with_realized_rate"] == cell["n_histories"], name
            assert 0.119 <= round(cell["realized_false_positive_rate"]["mean"], 3) <= 0.174, name
            # The placebo-date check alone passes nearly all of them ...
            assert cell["fails_placebo_date_check"]["share"] <= 0.08, name
            # ... the random-units check fails every one, and nothing is reported.
            assert cell["fails_random_units_check"]["share"] == 1.0, name
            assert cell["size_controlled"]["share"] == 0.0, name
            assert cell["mde_check"]["n_reported"] == 0, name

    def test_near_nominal_designs_pass(self, dates_evidence):
        assert dates_evidence["meta"]["sound_design_check_has_a_cell"] is True
        did = self.cells(dates_evidence, declared=20, estimator="DifferenceInDifferences")
        assert len(did) == 4
        for name, cell in did.items():
            check = cell["sound_design_check"]
            assert check["applies"] is True and check["holds"] is True, name
            assert cell["random_units_rate"]["mean"] <= 0.06, name
            assert 0.975 <= cell["size_controlled"]["share"] <= 0.985, name
            passed = cell["realized_false_positive_rate_when_size_controlled"]["mean"]
            assert 0.053 <= round(passed, 3) <= 0.059, name
            # Counting every date as its own draw would fail far more of them.
            assert 0.12 <= cell["fails_with_dates_counted_singly"]["share"] <= 0.16, name
            assert cell["fails_placebo_date_check"]["share"] <= 0.005, name

    def test_a_candidate_near_the_threshold_passes_by_chance(self, dates_evidence):
        cs = self.cells(dates_evidence, declared=20, estimator="CallawaySantAnna")
        assert sorted(round(c["size_controlled"]["share"], 2) for c in cs.values()) == [0.79, 0.89]
        passed = sorted(
            round(c["realized_false_positive_rate_when_size_controlled"]["mean"], 3)
            for c in cs.values()
        )
        assert passed == [0.06, 0.073]
        for name, cell in cs.items():
            check = cell["sound_design_check"]
            assert check["near_nominal"] is False and check["applies"] is False, name
            assert 0.061 <= round(cell["random_units_rate"]["mean"], 3) <= 0.064, name
            assert 0.062 <= round(cell["realized_false_positive_rate"]["mean"], 3) <= 0.069, name

    def test_jackknife_with_five_declared_units(self, dates_evidence):
        cell = dates_evidence["cells"]["S1_T104_K5_CallawaySantAnnaJackknife"]
        assert round(cell["random_units_rate"]["mean"], 3) == 0.074
        assert cell["size_controlled"]["share"] == 31 / 40
        assert round(cell["realized_false_positive_rate"]["mean"], 3) == 0.039
        # The rule under which summary() names it as an example.
        assert cell["size_controlled"]["share"] >= 0.5
        assert cell["realized_false_positive_rate"]["mean"] <= 1.5 * 0.05

    def test_unsound_sets(self, dates_evidence):
        cells = self.cells(dates_evidence, scenarios=("S3", "S4"))
        assert len(cells) == 4
        failed = 0
        for name, cell in cells.items():
            assert cell["fails_placebo_date_check"]["share"] <= 0.025, name
            those = cell["realized_false_positive_rate_failing_dates_check"]
            failed += those["n"]
            if those["n"]:
                assert 0.12 <= round(those["mean"], 2) <= 0.39, name
        assert failed == 10

    def test_declared_units_that_differ_from_the_others_can_pass_both(self, dates_evidence):
        """A limit of the two checks, on record: the random units are typical
        sets, so a declared set that is more variable than the rest, with
        standard errors that are not robust to that, passes while it rejects
        about twice as often as it should."""
        cell = dates_evidence["cells"]["S5_T104_K5_DifferenceInDifferencesDefault"]
        assert round(cell["random_units_rate"]["mean"], 3) == 0.031
        assert round(cell["placebo_date_rate"]["mean"], 3) == 0.090
        assert cell["size_controlled"]["share"] == 0.995
        passed = cell["realized_false_positive_rate_when_size_controlled"]
        assert passed["n"] == 199
        assert round(passed["mean"], 3) == 0.095

    def test_larger_direction_against_the_average(self, dates_evidence):
        def compared(cell):
            return cell["larger_direction_against_average"]

        trends = self.cells(dates_evidence, scenarios=("S4",))
        for name, cell in trends.items():
            both = compared(cell)["all"]
            assert 1.15 <= both["larger_over_average"]["mean"] <= 1.16, name
            assert 0.785 <= both["larger_against_the_lean"]["mean"] <= 0.805, name
            assert 0.625 <= both["average_against_the_lean"]["mean"] <= 0.66, name
            quarter = compared(cell)["most_leaning_quarter"]
            assert 0.455 <= quarter["average_against_the_lean"]["mean"] <= 0.48, name
            assert quarter["larger_against_the_lean"]["mean"] >= 0.79, name
        no_lean = {
            n: c
            for n, c in self.cells(
                dates_evidence, declared=20, scenarios=("S1", "S2", "S3")
            ).items()
        }
        assert len(no_lean) == 8
        for name, cell in no_lean.items():
            both = compared(cell)["all"]
            assert 1.018 <= round(both["larger_over_average"]["mean"], 3) <= 1.074, name
            # Less power in the direction of the set's mean placebo estimate.
            assert both["larger_with_the_lean"]["mean"] < both["larger_against_the_lean"]["mean"]
            assert 0.738 <= round(both["larger_with_the_lean"]["mean"], 3) <= 0.805, name
            assert 0.70 <= round(both["average_with_the_lean"]["mean"], 3) <= 0.76, name


# ---------------------------------------------------------------------------
# Placebo event study of declared treated units
# (benchmarks/python/placebo_dates_event_study.py)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
)


@pytest.fixture(scope="module")
def event_study_script():
    return _import_study("placebo_dates_event_study")


def _import_study(name):
    """A script of ``benchmarks/python``, without the thread settings and path it leaves behind."""
    import importlib
    import os
    import sys

    if not (REPO_ROOT / "benchmarks" / "python" / f"{name}.py").exists():
        pytest.skip(f"benchmarks/python/{name}.py is absent.")
    saved = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    saved_path = list(sys.path)
    sys.path.insert(0, str(REPO_ROOT))
    try:
        return importlib.import_module(f"benchmarks.python.{name}")
    finally:
        sys.path[:] = saved_path
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class TestPlaceboDatesEventStudyScript:
    def test_pre_shift_moves_universal_base_coefficients_exactly(self, event_study_script):
        """The injected violation moves coefficient e by exactly s * MDV * w_e."""
        module = event_study_script
        rng = np.random.default_rng(0)
        values = rng.normal(size=(module.WINDOW, module.N_UNITS))
        treated = list(range(10))
        adoption = 1 + module.N_PRE
        base = module.fit_event_study("CallawaySantAnna", values, 1, treated, adoption)
        shift = {e: -0.3 * (e + 1) for e in range(-module.N_PRE, -1)}
        moved = module.fit_event_study(
            "CallawaySantAnna", values, 1, treated, adoption, pre_shift=shift
        )
        assert base is not None and moved is not None
        before, after = base[0], moved[0]
        for i, e in enumerate(np.asarray(before.event_time).tolist()):
            if before.is_reference[i]:
                continue
            expected = shift.get(int(e), 0.0)
            assert after.att[i] - before.att[i] == pytest.approx(expected, abs=1e-10), e
            assert after.se[i] == pytest.approx(before.se[i], rel=1e-10), e

    def test_sensitivity_row_without_power_evidence_is_not_judged(self, event_study_script):
        script = event_study_script
        size = dict(mean=-0.15, mc_error=0.01, n=100)  # null rate minus bound
        none = dict(mean=None, mc_error=None, n=0)
        strong = dict(mean=0.8, mc_error=0.01, n=100)
        weak = dict(mean=0.6, mc_error=0.01, n=100)
        verdict = script._sensitivity_row_verdict
        assert verdict(size, none, none) == "too few to judge"
        assert verdict(size, strong, dict(strong, n=9)) == "too few to judge"
        assert verdict(size, strong, strong) == "holds"
        assert verdict(size, strong, weak) == "fails"
        assert verdict(dict(size, mean=0.1), none, none) == "fails"
        assert verdict(dict(size, n=9), strong, strong) == "too few to judge"

    def test_sensitivity_size_check_is_paired(self, event_study_script):
        # Histories scoring different numbers of dates have different bounds;
        # the excess over each history's own bound carries their variation.
        script = event_study_script
        rows = []
        for n_dates, rate in ((93, 0.205), (84, 0.215)):
            bound = script._size_bound(
                script.ALPHA, script._effective_dates(n_dates, script.WINDOW)
            )
            rows += [dict(realized_null=rate, bound=bound)] * 5
        excess = script._null_excess(rows)
        assert excess["n"] == 10 and excess["mean"] > 0
        assert excess["mean"] > 1.96 * excess["mc_error"]
        strong = dict(mean=0.8, mc_error=0.01, n=100)
        assert script._sensitivity_row_verdict(excess, strong, strong) == "fails"
        # The unpaired rule (rates' own error only) would have passed it.
        rates = script._mean([r["realized_null"] for r in rows])
        bounds = script._mean([r["bound"] for r in rows])
        assert rates["mean"] <= bounds["mean"] + 1.96 * rates["mc_error"]

    def test_effective_count_uses_each_rows_own_dates(self, event_study_script):
        script = event_study_script
        n_rows = len(script.SENSITIVITY_ROWS)

        def history(lost_by_first_row):
            rows = [dict(rate=0.1, n_scored=60, n_lost=0) for _ in range(n_rows)]
            if lost_by_first_row:
                rows[0] = dict(rate=0.2, n_scored=59, n_lost=1)
            n_eff = script._effective_dates(60, script.WINDOW)
            return dict(n_excluded=0, n_effective=n_eff, pretest_rate=0.3, sensitivity=rows)

        unplanned = {k: v for k, v in history(False).items() if k != "sensitivity"}
        failed = history(False)
        failed["sensitivity"] = [failed["sensitivity"][0]] + [
            script._failed_row(method, m, ValueError("no draw"))
            for method, m in script.SENSITIVITY_ROWS[1:]
        ]
        planned = [
            history(False),
            history(True),
            dict(history(False), n_excluded=1),
            unplanned,
            failed,
        ]
        samples = {
            name: (rates, n_eff) for name, rates, n_eff in script._effective_count_samples(planned)
        }
        # A history whose planning failed still counts for the pre-test rate.
        assert samples["pretest"][0] == [0.3, 0.3, 0.3, 0.3]
        first = next(name for name in samples if name != "pretest")
        # A later row that raised does not drop this row's complete history,
        # and its exception is reported.
        assert samples[first][0] == [0.1, 0.1]
        errors = script._planning_errors(planned + [dict(planning_error="ValueError: x")])
        method, m = script.SENSITIVITY_ROWS[1]
        assert dict(history=4, method=method, M=m, error="ValueError: no draw") in errors
        assert errors[-1] == dict(history=5, error="ValueError: x")
        assert samples[first][1] == script._effective_dates(60, script.WINDOW)
        for name, (rates, _) in samples.items():
            if name not in ("pretest", first):
                assert rates == [0.1, 0.1], name

    def test_zero_mdv_keeps_realized_power(self, event_study_script):
        record = dict(mdv=0.0, formula_mdv=0.4, realized_no_violation=0.85)
        event_study_script._zero_mdv_rates(record)
        assert record["realized_plus"] == record["realized_minus"] == 0.85
        assert "formula_realized_plus" not in record
        record = dict(mdv=0.0, formula_mdv=None, realized_no_violation=None)
        event_study_script._zero_mdv_rates(record)
        assert record["realized_plus"] is None  # lost runs stay lost

    def test_formula_error_keeps_the_history(self, event_study_script):
        script = event_study_script

        class Raising:
            def _extract_pre_period_params(self, surface, pre_periods):
                return None, None, np.eye(2), None, None, None

            def _compute_mdv(self, weights, vcov):
                raise np.linalg.LinAlgError("singular")

        value, error = script._formula_mdv(Raising(), None, np.ones(2))
        assert value is None and error == "LinAlgError: singular"
        errors = script._planning_errors([dict(formula_error=error)])
        assert errors == [dict(history=0, formula=True, error=error)]

    def test_sensitivity_coverage_counts_distinct_histories(self, event_study_script):
        cell = event_study_script._sensitivity_cell
        names = ("relative_magnitude_M0.5", "relative_magnitude_M1", "smoothness_M0")

        def rows(*verdicts):
            return {name: dict(verdict=v) for name, v in zip(names, verdicts)}

        ids = {
            names[0]: set(range(49)),
            names[1]: set(range(49, 98)),
            names[2]: set(range(100)),
        }
        # Rows qualifying different histories add up.
        assert cell(rows("holds", "holds", "holds"), ids, 100) == (True, 98)
        # An inconclusive row supplies no coverage.
        assert cell(rows("holds", "too few to judge", "holds"), ids, 100) == (False, 49)
        too_few = "too few to judge"
        assert cell(rows(too_few, too_few, too_few), ids, 10) == (False, 0)
        # A failed row fails the cell; an empty cell does not pass.
        assert cell(rows("holds", "holds", "fails"), ids, 100) == (False, 98)
        empty = {name: set() for name in names}
        assert cell(rows("holds", "holds", "holds"), empty, 0) == (False, 0)

    def test_formula_comparison_needs_all_four_rates(self, event_study_script):
        complete = dict(
            formula_realized_plus=0.9,
            formula_realized_minus=0.8,
            realized_plus=0.85,
            realized_minus=0.75,
        )
        missing = {k: v for k, v in complete.items() if k != "realized_minus"}
        lost = {**complete, "realized_plus": None}
        out = event_study_script._formula_comparison([complete, missing, lost])
        assert out["formula_n_with_realized_power"] == 1
        assert out["formula_realized_weaker"]["mean"] == 0.8
        assert out["counted_realized_weaker"]["mean"] == 0.75


EVENT_STUDY_EVIDENCE = REPO_ROOT / "benchmarks" / "data" / "placebo_dates_event_study.json"
_ALL_CHECKS = ["covariance", "pretrend_power", "sensitivity_power", "effective_count"]
# cell -> (histories, continuations, checks)
EVENT_STUDY_CELLS = {
    "S1_T104_K20_CallawaySantAnna": (100, 200, _ALL_CHECKS),
    "S2_T104_K20_CallawaySantAnna": (100, 200, _ALL_CHECKS),
    "S1_T104_K5_CallawaySantAnna": (100, 200, ["covariance"]),
    "S2_T104_K5_CallawaySantAnna": (100, 200, ["covariance"]),
    "S4_T104_K20_CallawaySantAnna": (100, 200, ["covariance", "pretrend_power"]),
    "S1_T35_K20_CallawaySantAnna": (100, 200, ["covariance"]),
    "S5_T104_K5_CallawaySantAnna": (100, 200, []),
    "S1_T104_K20_StackedDiD": (50, 100, []),
}


@pytest.fixture(scope="module")
def event_study_evidence():
    # Skip, not fail, when the file is absent (see ``evidence`` above).
    if not EVENT_STUDY_EVIDENCE.exists():
        pytest.skip(
            "benchmarks/data/placebo_dates_event_study.json is absent; regenerate it with "
            "`python benchmarks/python/placebo_dates_event_study.py --output "
            "benchmarks/data/placebo_dates_event_study.json`."
        )
    return json.loads(EVENT_STUDY_EVIDENCE.read_text())


class TestPlaceboDatesEventStudyEvidence:
    """The numbers the declared-units planning Notes of REGISTRY quote."""

    @staticmethod
    def mean(entry):
        return entry["mean"]

    def test_cells_and_their_configuration(self, event_study_evidence):
        payload = event_study_evidence
        assert payload["meta"]["complete"] is True
        assert set(payload["cells"]) == set(EVENT_STUDY_CELLS)
        for name, (histories, continuations, checks) in EVENT_STUDY_CELLS.items():
            cell = payload["cells"][name]
            assert cell["n_histories"] == histories, name
            assert cell["n_continuations"] == continuations, name
            assert cell["checks"] == checks, name
            assert cell["histories_with_surface"] == histories, name
            assert cell["planning_errors"] == [], name

    def test_every_check_passes(self, event_study_evidence):
        for name, (_, _, checks) in EVENT_STUDY_CELLS.items():
            cell = event_study_evidence["cells"][name]
            for check in checks:
                assert cell[f"{check}_check"]["holds"] is True, (name, check)

    def test_covariance(self, event_study_evidence):
        for name, cell in event_study_evidence["cells"].items():
            check = cell["covariance_check"]
            assert 0.955 <= check["median"] <= 1.027, name
            assert check["share_within"] >= 0.95, name
        short = event_study_evidence["cells"]["S1_T35_K20_CallawaySantAnna"]["covariance_check"]
        assert round(short["median"], 2) == 1.03 and round(short["share_within"], 2) == 0.95
        assert round(short["min"], 2) == 0.60 and round(short["max"], 2) == 1.40

    def test_counted_mdv_against_the_formula(self, event_study_evidence):
        formula = {}
        for name, cell in event_study_evidence["cells"].items():
            check = cell["pretrend_power_check"]
            counted = self.mean(check["counted_realized_weaker"])
            assert 0.79 <= round(counted, 2) <= 0.83, name
            formula[name] = round(self.mean(check["formula_realized_weaker"]), 2)
            ratio = self.mean(check["formula_mdv"]) / self.mean(check["mdv"])
            if cell["n_declared"] == 5:
                assert 1.10 <= ratio <= 1.24, name
        assert formula == {
            "S1_T104_K20_CallawaySantAnna": 0.79,
            "S2_T104_K20_CallawaySantAnna": 0.77,
            "S4_T104_K20_CallawaySantAnna": 0.72,
            "S1_T35_K20_CallawaySantAnna": 0.78,
            "S1_T104_K20_StackedDiD": 0.76,
            "S1_T104_K5_CallawaySantAnna": 0.9,
            "S2_T104_K5_CallawaySantAnna": 0.87,
            "S5_T104_K5_CallawaySantAnna": 0.89,
        }

    def test_withholding(self, event_study_evidence):
        for name, cell in event_study_evidence["cells"].items():
            share = self.mean(cell["withheld_share"])
            if cell["n_declared"] == 5:
                assert 0.82 <= round(share, 2) <= 0.87, name
                assert self.mean(cell["withheld_by_units_check"]) >= 0.8, name
            else:
                assert 0.04 <= round(share, 2) <= 0.12, name
        report = event_study_evidence["cells"]["S1_T104_K5_CallawaySantAnna"]["withholding_report"]
        assert round(self.mean(report["planned_no_violation_not_withheld"]), 3) == 0.515
        assert round(self.mean(report["realized_no_violation_not_withheld"]), 3) == 0.485
        report = event_study_evidence["cells"]["S1_T104_K20_CallawaySantAnna"]["withholding_report"]
        assert round(self.mean(report["planned_no_violation_not_withheld"]), 3) == 0.265
        assert round(self.mean(report["realized_no_violation_not_withheld"]), 3) == 0.262

    def test_sensitivity_rows(self, event_study_evidence):
        for name, cell in event_study_evidence["cells"].items():
            for row_name, row in cell["sensitivity_power_check"]["rows"].items():
                if row["verdict"] == "too few to judge":
                    continue
                assert row["verdict"] == "holds", (name, row_name)
                assert self.mean(row["realized_null"]) <= 0.11, (name, row_name)
                assert round(self.mean(row["mean_bound"]), 2) in (0.20, 0.35), (name, row_name)
                for side in ("realized_plus", "realized_minus"):
                    assert 0.775 <= self.mean(row[side]) <= 0.855, (name, row_name, side)

    def test_effective_count(self, event_study_evidence):
        for name, cell in event_study_evidence["cells"].items():
            for indicator, entry in cell["effective_count_check"]["indicators"].items():
                assert entry["holds"] is True, (name, indicator)
                if not entry["exempt"]:
                    assert entry["ratio"] <= 0.31, (name, indicator)


# ---------------------------------------------------------------------------
# The design lock of declared treated units: selection on shared placebo dates
# ---------------------------------------------------------------------------

LOCK_EVIDENCE = REPO_ROOT / "benchmarks" / "data" / "placebo_dates_lock.json"
# cell -> (scenario, number of candidates); 100 histories each.
LOCK_CELLS = {
    "S1_core": ("S1", 4),
    "S2_core": ("S2", 4),
    "S4_core": ("S4", 4),
    "S1_full": ("S1", 8),
    "S4_full": ("S4", 8),
}


@pytest.fixture(scope="module")
def lock_evidence():
    # Skip, not fail, when the file is absent (see ``evidence`` above).
    if not LOCK_EVIDENCE.exists():
        pytest.skip(
            "benchmarks/data/placebo_dates_lock.json is absent; regenerate it with "
            "`python benchmarks/python/placebo_dates_lock.py --output "
            "benchmarks/data/placebo_dates_lock.json`."
        )
    return json.loads(LOCK_EVIDENCE.read_text())


class TestPlaceboDatesLockEvidence:
    """The numbers `Note (lock rerun with declared units)` of REGISTRY quotes."""

    def test_cells_and_their_configuration(self, lock_evidence):
        meta = lock_evidence["meta"]
        assert meta["complete"] is True
        assert (meta["n_units"], meta["n_periods"], meta["n_declared"]) == (50, 104, 20)
        assert (meta["n_pre"], meta["n_post"], meta["draws"]) == (12, 4, 200)
        assert (meta["continuations"], meta["bootstrap"]) == (200, 2000)
        assert set(lock_evidence["cells"]) == set(LOCK_CELLS)
        for name, (scenario, n_candidates) in LOCK_CELLS.items():
            cell = lock_evidence["cells"][name]
            assert cell["n_histories"] == 100, name
            assert cell["scenario"] == scenario, name
            assert len(cell["estimators"]) == n_candidates, name

    def test_selection_effect_check(self, lock_evidence):
        """Choosing on shared dates overstates power by less than 3pp in every cell."""
        for name, cell in lock_evidence["cells"].items():
            lower = cell["selection_effect"] - 1.96 * cell["selection_effect_se"]
            assert lower == pytest.approx(cell["selection_effect_lower"]), name
            assert lower >= -0.03, name
            assert cell["selection_effect_check"] is True, name

    def test_whole_points_of_the_selection_effect(self, lock_evidence):
        lowers = [c["selection_effect_lower"] for c in lock_evidence["cells"].values()]
        derived = max(1, math.ceil(100 * max(-low for low in lowers) - 1e-9))
        assert derived == lock_evidence["meta"]["dates_selection_pp"] == 2
        assert max(-low for low in lowers) == pytest.approx(0.016, abs=5e-4)

    def test_rerun_reproduces_the_dates(self, lock_evidence):
        for name, cell in lock_evidence["cells"].items():
            assert cell["n_reruns"] == cell["n_picks"], name
            assert cell["n_rerun_reproduces_dates"] == cell["n_picks"], name
            assert cell["n_mde_repeated"] == cell["n_mde_reported_by_both"], name
            assert cell["n_mde_consistent"] == cell["n_picks"], name
            assert 80 <= cell["n_mde_reported_by_both"] <= 91, name
            assert cell["rerun_reproduces_dates_check"] is True, name

    def test_quoted_figures(self, lock_evidence):
        cells = lock_evidence["cells"]
        quoted = {
            # cell: (effect, SE, lower, chosen power, picks, no pick, verdict changes)
            "S1_core": (-0.002, 0.005, -0.011, 0.706, 100, 0, 15),
            "S2_core": (-0.004, 0.006, -0.015, 0.705, 99, 1, 19),
            "S4_core": (0.002, 0.009, -0.016, 0.758, 100, 0, 9),
            "S1_full": (0.010, 0.008, -0.005, 0.729, 100, 0, 13),
            "S4_full": (0.011, 0.008, -0.004, 0.777, 100, 0, 10),
        }
        for name, (effect, se, lower, power, picks, no_pick, flips) in quoted.items():
            cell = cells[name]
            assert cell["selection_effect"] == pytest.approx(effect, abs=5e-4), name
            assert cell["selection_effect_se"] == pytest.approx(se, abs=5e-4), name
            assert cell["selection_effect_lower"] == pytest.approx(lower, abs=5e-4), name
            assert cell["chosen_realized_power"] == pytest.approx(power, abs=5e-4), name
            assert (cell["n_picks"], cell["n_no_pick"]) == (picks, no_pick), name
            assert cell["n_units_verdict_flips"] == flips, name
            assert cell["n_picks_lost"] == 0, name
        for name in ("S1_core", "S2_core", "S4_core"):
            assert 75 <= max(cells[name]["picks"].values()) <= 86, name
        for name, ties in (("S1_full", 36), ("S4_full", 38)):
            cell = cells[name]
            assert cell["n_exact_ties"] == ties, name
            assert sorted(map(tuple, cell["near_duplicates"])) == [
                ("DifferenceInDifferences", "TwoWayFixedEffects"),
                ("ImputationDiD", "TwoStageDiD"),
                ("SunAbraham", "StackedDiD"),
            ], name
            assert cell["realized_power_overall"]["EfficientDiD"] is None, name
            assert cell["picks"]["EfficientDiD"] == 0, name
        overall = [
            value
            for cell in cells.values()
            for value in cell["realized_power_overall"].values()
            if value is not None
        ]
        chosen = [cell["chosen_realized_power"] for cell in cells.values()]
        assert 0.70 <= min(chosen) and max(chosen) <= 0.78
        assert 0.64 <= min(overall) and max(overall) < 0.78


ROLLOUT_EVIDENCE = REPO_ROOT / "benchmarks" / "data" / "placebo_dates_rollout.json"


@pytest.fixture(scope="module")
def rollout_evidence():
    # Skip, not fail, when the file is absent (see ``evidence`` above).
    if not ROLLOUT_EVIDENCE.exists():
        pytest.skip(
            "benchmarks/data/placebo_dates_rollout.json is absent; regenerate it with "
            "`python benchmarks/python/placebo_dates_rollout.py --output "
            "benchmarks/data/placebo_dates_rollout.json`."
        )
    return json.loads(ROLLOUT_EVIDENCE.read_text())


class TestPlaceboDatesRolloutEvidence:
    """The numbers `Note (rollout of declared units)` of REGISTRY quotes."""

    def test_configuration(self, rollout_evidence):
        meta = rollout_evidence["meta"]
        assert meta["complete"] is True
        assert (meta["n_units"], meta["n_periods"]) == (50, 104)
        assert (meta["n_pre"], meta["n_post"], meta["gap"]) == (12, 8, 4)
        assert meta["waves"] == {"20": [10, 10], "5": [3, 2]}
        for name, cell in rollout_evidence["size"].items():
            jackknife = name.endswith("Jackknife")
            expected = (40, 200, 25) if jackknife else (200, 500, 100)
            assert (cell["n_histories"], cell["n_draws"], cell["n_continuations"]) == expected
            assert cell["effective_count_check"]["n_effective"] == 4.25, name

    def test_only_the_selection_check_fails(self, rollout_evidence):
        checks = rollout_evidence["checks"]
        assert [name for name, passed in checks.items() if not passed] == ["selection_effect"]
        assert len(checks) == 10

    def test_quoted_size_figures(self, rollout_evidence):
        quoted = {
            # cell: (placebo dates, random units, realized, passing, power +, power -)
            "S1_T104_K20_CallawaySantAnna": (0.066, 0.066, 0.069, 0.790, 0.815, 0.759),
            "S1_T104_K20_ImputationDiD": (0.065, 0.070, 0.073, 0.685, 0.783, 0.830),
            "S1_T104_K20_StackedDiD": (0.028, 0.029, 0.029, 1.000, 0.822, 0.802),
            "S1_T104_K5_CallawaySantAnna": (0.145, 0.154, 0.166, 0.000, None, None),
            "S1_T104_K5_CallawaySantAnnaJackknife": (0.085, 0.084, 0.086, 0.525, 0.789, 0.850),
            "S1_T104_K5_ImputationDiD": (0.186, 0.189, 0.195, 0.000, None, None),
            "S2_T104_K20_CallawaySantAnna": (0.065, 0.067, 0.069, 0.755, 0.829, 0.805),
            "S2_T104_K20_ImputationDiD": (0.074, 0.070, 0.070, 0.665, 0.819, 0.822),
            "S2_T104_K20_StackedDiD": (0.020, 0.022, 0.020, 1.000, 0.805, 0.816),
            "S2_T104_K5_CallawaySantAnna": (0.158, 0.158, 0.148, 0.000, None, None),
            "S2_T104_K5_ImputationDiD": (0.178, 0.189, 0.191, 0.000, None, None),
        }
        assert set(rollout_evidence["size"]) == set(quoted)
        for name, (dates, units, realized, passing, plus, minus) in quoted.items():
            cell = rollout_evidence["size"][name]
            for key, value in (
                ("placebo_date_rate", dates),
                ("random_units_rate", units),
                ("realized_false_positive_rate", realized),
            ):
                assert cell[key]["mean"] == pytest.approx(value, abs=5.1e-4), (name, key)
            assert cell["size_controlled"]["share"] == pytest.approx(passing, abs=5.1e-4), name
            for key, value in (("positive", plus), ("negative", minus)):
                power = cell["mde_check"][f"realized_power_{key}"]["mean"]
                assert power == (value if value is None else pytest.approx(value, abs=5.1e-4)), name

    def test_quoted_selection_figures(self, rollout_evidence):
        quoted = {
            # cell: (effect, SE, lower, chosen power, verdict changes)
            "S1_rollout": (-0.027, 0.013, -0.052, 0.672, 16),
            "S4_rollout": (-0.009, 0.011, -0.030, 0.751, 24),
        }
        assert set(rollout_evidence["choice"]) == set(quoted)
        for name, (effect, se, lower, power, flips) in quoted.items():
            cell = rollout_evidence["choice"][name]
            assert cell["selection_effect"] == pytest.approx(effect, abs=5e-4), name
            assert cell["selection_effect_se"] == pytest.approx(se, abs=5e-4), name
            assert cell["selection_effect_lower"] == pytest.approx(lower, abs=5e-4), name
            assert cell["selection_effect_lower"] < -0.03, name  # the limit is missed
            assert cell["chosen_realized_power"] == pytest.approx(power, abs=5e-4), name
            assert cell["n_units_verdict_flips"] == flips, name
            assert (cell["n_picks"], cell["n_no_pick"]) == (100, 0), name
            assert cell["n_rerun_reproduces_dates"] == 100, name

    def test_dates_selection_constant(self, rollout_evidence, lock_evidence):
        """The lock warning quotes the larger of the two studies' whole points."""
        from diff_diff.design import _DATES_SELECTION_PP

        lowers = [c["selection_effect_lower"] for c in rollout_evidence["choice"].values()]
        derived = max(1, math.ceil(100 * max(-low for low in lowers) - 1e-9))
        assert derived == rollout_evidence["meta"]["dates_selection_pp"] == 6
        assert _DATES_SELECTION_PP == max(derived, lock_evidence["meta"]["dates_selection_pp"])

    def test_quoted_planning_figures(self, rollout_evidence):
        (cell,) = rollout_evidence["planning"].values()
        pretrend = cell["pretrend_power_check"]
        assert (cell["n_histories"], pretrend["n_not_withheld"]) == (100, 88)
        assert pretrend["realized_plus"]["mean"] == pytest.approx(0.811, abs=5e-4)
        assert pretrend["realized_minus"]["mean"] == pytest.approx(0.818, abs=5e-4)
        powers = [
            row[f"realized_{sign}"]["mean"]
            for row in cell["sensitivity_power_check"]["rows"].values()
            for sign in ("plus", "minus")
        ]
        assert min(powers) == pytest.approx(0.782, abs=5e-4)
        assert max(powers) == pytest.approx(0.811, abs=5.1e-4)


LOCK_SCRIPT = REPO_ROOT / "benchmarks" / "python" / "placebo_dates_lock.py"


@pytest.fixture(scope="module")
def lock_script():
    import importlib
    import os
    import sys

    if not LOCK_SCRIPT.exists():
        pytest.skip("benchmarks/python/placebo_dates_lock.py is absent.")
    saved = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    saved_path = list(sys.path)
    sys.path.insert(0, str(REPO_ROOT))
    try:
        return importlib.import_module("benchmarks.python.placebo_dates_lock")
    finally:
        sys.path[:] = saved_path
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class TestPlaceboDatesLockScript:
    @staticmethod
    def fake_lock(verdict=True, dates=True, units=True, mde=0.5, row_mde=0.5, row_verdict=None):
        import types

        return types.SimpleNamespace(
            size_controlled=verdict,
            size_checks={"placebo_dates": {"passed": dates}, "random_units": {"passed": units}},
            mde=mde,
            rerun_results=[
                {"size_controlled": verdict if row_verdict is None else row_verdict, "mde": row_mde}
            ],
        )

    def test_rerun_rule(self, lock_script):
        consistent = lock_script.rerun_consistent
        fake = self.fake_lock
        assert consistent(fake(), 0.5) is True
        assert consistent(fake(verdict=False, units=False, mde=None, row_mde=None), 0.5) is True
        assert consistent(fake(mde=None), 0.5) is False  # a passing rerun drops the MDE
        assert consistent(fake(row_mde=None), 0.5) is False  # only the row drops it
        assert consistent(fake(mde=0.6, row_mde=0.6), 0.5) is False
        # A failing verdict whose recorded checks both pass.
        assert consistent(fake(verdict=False, mde=None, row_mde=None), 0.5) is False
        assert consistent(fake(row_verdict=False), 0.5) is False
        missing = fake()
        missing.rerun_results = []
        assert consistent(missing, 0.5) is False
        # The placebo dates repeat, so their verdict cannot flip on the rerun.
        flipped = fake(verdict=False, dates=False, mde=None, row_mde=None)
        assert consistent(flipped, 0.5) is False
        # A verdict that is not recorded is not read as a failure.
        unrecorded = fake(verdict=False, units=False, mde=None, row_mde=None)
        del unrecorded.rerun_results[0]["size_controlled"]
        assert consistent(unrecorded, 0.5) is False
        unrecorded = fake()
        unrecorded.size_checks["random_units"] = {}
        assert consistent(unrecorded, 0.5) is False

    def test_same_value(self, lock_script):
        assert lock_script.same_value(float("nan"), float("nan"))
        assert lock_script.same_value(None, None)
        assert not lock_script.same_value(None, 0.0)
        assert not lock_script.same_value(0.1, 0.2)


PROCESS_EVIDENCE = REPO_ROOT / "benchmarks" / "data" / "declared_units_process.json"
CHOICE_EVIDENCE = REPO_ROOT / "benchmarks" / "data" / "declared_units_choice.json"
REAL_EVIDENCE = REPO_ROOT / "benchmarks" / "data" / "declared_units_real_panels.json"


def _load_evidence(path):
    # Installed without the benchmarks folder there is nothing to check; in a
    # checkout that has it, a missing file is an error.
    if not (REPO_ROOT / "benchmarks").exists():
        pytest.skip("this installation has no benchmarks folder")
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def process_study():
    return _load_evidence(PROCESS_EVIDENCE)


@pytest.fixture(scope="module")
def choice_study():
    return _load_evidence(CHOICE_EVIDENCE)


@pytest.fixture(scope="module")
def real_study():
    return _load_evidence(REAL_EVIDENCE)


class TestDeclaredUnitsProcessEvidence:
    """The first table of `Note (recent gap of declared units)` of REGISTRY."""

    QUOTED = {
        # cell: (passes, false positives when passing, power when passing)
        "random_K20": (0.972, 0.057, 0.829),
        "noisy_K20": (0.992, 0.055, 0.827),
        "smallest_K20": (0.995, 0.037, 0.716),
        "weak_K20": (0.360, 0.417, 0.380),
        "random_K10": (0.625, 0.077, 0.814),
        "noisy_K10": (0.775, 0.083, 0.814),
        "smallest_K10": (0.655, 0.051, 0.719),
        "weak_K10": (0.238, 0.309, 0.518),
    }

    @pytest.fixture
    def study(self, process_study):
        return process_study

    def test_configuration(self, study):
        meta = study["meta"]
        assert meta["complete"] is True
        assert (meta["n_units"], meta["n_periods"], meta["n_pre"], meta["n_post"]) == (
            50,
            104,
            12,
            4,
        )
        assert meta["limits"] == {
            "false_positives": 0.075,
            "bad_designs_pass": 0.10,
            "power": 0.75,
            "min_passing": 20,
        }
        extra = {f"{cell}_CallawaySantAnna" for cell in ("random_K20", "random_K10", "noisy_K10")}
        fives = {f"{named}_K5" for named in ("random", "noisy", "weak", "smallest")}
        did = {f"{cell}_DifferenceInDifferences" for cell in set(self.QUOTED) | fives}
        assert set(study["cells"]) == did | extra
        assert all(study["cells"][name]["n_histories"] == 400 for name in did)

    def test_quoted_figures(self, study):
        for name, (passes, false_positives, power) in self.QUOTED.items():
            cell = study["cells"][f"{name}_DifferenceInDifferences"]
            weaker = min(
                cell[f"realized_power_{side}"]["mean"] for side in ("positive", "negative")
            )
            assert cell["passes"]["share"] == pytest.approx(passes, abs=6e-4), name
            rate = cell["realized_false_positive_rate_when_passing"]["mean"]
            assert rate == pytest.approx(false_positives, abs=6e-4), name
            assert weaker == pytest.approx(power, abs=6e-4), name

    def test_five_units_and_missed_limits(self, study):
        cells = {
            name.split("_Diff")[0]: cell
            for name, cell in study["cells"].items()
            if name.endswith("DifferenceInDifferences")
        }
        fives = [cell["passes"]["share"] for name, cell in cells.items() if name.endswith("K5")]
        assert max(fives) == pytest.approx(0.0075)
        missed = {
            limit: {name for name, cell in cells.items() if cell["holds"][limit] is False}
            for limit in ("false_positives", "power", "bad_designs_pass")
        }
        weak = {"weak_K10", "weak_K20"}
        assert missed["false_positives"] == weak
        assert missed["power"] == weak | {"smallest_K10", "smallest_K20"}
        assert missed["bad_designs_pass"] == weak | {"random_K10", "noisy_K10"}


class TestChoiceOfUnitsEvidence:
    """The second table of `Note (recent gap of declared units)` of REGISTRY."""

    # rule: (passes, false effects when passing), without / with seasonality, in percent
    SIMULATED = {
        "random": ((97, 98), (5.2, 5.2)),
        "lowgrowth12": ((79, 36), (45.1, 38.0)),
        "highgrowth12": ((80, 37), (45.7, 39.5)),
        "halfgrowth12": ((97, 85), (15.6, 11.6)),
        "lowlevel12": ((98, 91), (20.6, 22.7)),
        "lowlevel52": ((98, 98), (6.0, 5.8)),
    }
    # rule: (passes, false effects of all lists), Iowa / claims, in percent
    REAL = {
        "random": ((98, 5.4), (96, 5.1)),
        "lowgrowth": ((66, 45.9), (3, 33.4)),
        "highgrowth": ((57, 49.3), (2, 37.8)),
        "halfgrowth": ((89, 20.1), (52, 16.7)),
        "lowyoy": ((79, 37.1), (65, 16.2)),
        "highyoy": ((81, 33.7), (67, 20.3)),
        "largest": ((100, 6.8), (75, 18.4)),
        "twolargest": ((98, 6.0), (96, 5.4)),
    }

    def test_simulated_configuration(self, choice_study):
        meta = choice_study["meta"]
        assert meta["complete"] is True and len(choice_study["cells"]) == 56
        assert (meta["n_units"], meta["n_periods"], meta["n_pre"], meta["n_post"]) == (
            50,
            104,
            12,
            4,
        )
        assert all(cell["n_histories"] == 1000 for cell in choice_study["cells"].values())
        compared = meta["compared_with_diagnose_design"]
        assert compared["same_verdicts"] is True and compared["largest_difference"] < 1e-9

    @pytest.mark.parametrize("rule", SIMULATED)
    def test_simulated_figures(self, choice_study, rule):
        for season, passes, rate in zip(("noseason", "season"), *self.SIMULATED[rule]):
            cell = choice_study["cells"][f"{season}_{rule}_K20"]
            assert 100 * cell["passes"]["share"] == pytest.approx(passes, abs=0.51)
            found = cell["false_positive_rate_when_passing"]["mean"]
            assert 100 * found == pytest.approx(rate, abs=0.051)

    def test_simulated_regions(self, choice_study):
        for share, regions, spread in ((0.25, 18.6, 5.4), (0.5, 26.9, 5.0)):
            for rule, quoted in (("regions", regions), ("spread", spread)):
                cell = choice_study["cells"][f"shared{share}_{rule}_K20"]
                found = cell["false_positive_rate_when_passing"]["mean"]
                assert 100 * found == pytest.approx(quoted, abs=0.051), (share, rule)

    def test_closed_form_never_scores_what_the_library_withholds(self):
        if not (REPO_ROOT / "benchmarks").exists():
            pytest.skip("this installation has no benchmarks folder")
        from benchmarks.python.declared_units_choice import diagnosis, long_frame

        rng = np.random.default_rng(0)
        noise, treated = rng.normal(size=(104, 50)), np.arange(20)
        quiet = 1e9 + noise * np.where(np.arange(104) < 72, 1.0, 2e-4)[:, None]
        with pytest.raises(ValueError, match="rounding level"):
            diagnosis(quiet, treated, 0)
        # A large shock common to all units is no reason to stop.
        noise[50] += 1e7
        mine = diagnosis(noise, treated, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = diagnose_design(
                long_frame(noise, 1),
                "y",
                "unit",
                "period",
                {"did": DifferenceInDifferences(cluster="unit")},
                cohort_periods=[101],
                treated_units=treated.tolist(),
                n_pre=12,
                power=0.8,
                n_simulations=500,
                seed=0,
                progress=False,
            )
        assert mine["passes"] is result.size_controlled["did"] is True
        assert mine["mde"] == pytest.approx(result.mde["did"], rel=1e-6)

    def test_real_configuration(self, real_study):
        meta = real_study["meta"]
        assert meta["largest_difference_from_library"] < 1e-9
        iowa, claims = meta["panels"]["iowa_sales"], meta["panels"]["state_claims"]
        assert (iowa["launch_dates"], claims["launch_dates"]) == (205, 365)
        assert (iowa["values_filled"], iowa["markets"] * iowa["weeks"]) == (234, 15600)
        assert claims["values_filled"] == 0

    @pytest.mark.parametrize("rule", REAL)
    def test_real_figures(self, real_study, rule):
        for panel, (passes, rate) in zip(("iowa_sales", "state_claims"), self.REAL[rule]):
            cell = real_study["cells"][f"{panel}_{rule}_K20"]
            assert 100 * cell["passes"]["mean"] == pytest.approx(passes, abs=0.51)
            assert 100 * cell["false_effects"]["mean"] == pytest.approx(rate, abs=0.051)

    def test_real_mean_estimates(self, real_study):
        for rule, quoted in (
            ("random", (-0.1, 0.0)),
            ("lowgrowth", (10.0, 4.8)),
            ("highgrowth", (-10.0, -5.1)),
            ("halfgrowth", (5.8, 2.7)),
            ("lowyoy", (8.2, 2.4)),
            ("highyoy", (-7.8, -2.5)),
        ):
            for panel, value in zip(("iowa_sales", "state_claims"), quoted):
                found = real_study["cells"][f"{panel}_{rule}_K20"]["mean_estimate"]["mean"]
                assert 100 * found == pytest.approx(value, abs=0.051), (panel, rule)

    def test_real_lists_that_pass_and_regions(self, real_study):
        cells = real_study["cells"]
        weak = cells["iowa_sales_lowgrowth_K20"]["false_effects_when_passing"]["mean"]
        assert 100 * weak == pytest.approx(49.6, abs=0.051)
        region = cells["state_claims_region"]
        assert 100 * region["false_effects"]["mean"] == pytest.approx(44.6, abs=0.051)
        assert 100 * region["passes"]["mean"] == pytest.approx(3.6, abs=0.051)


class TestChoosingUnitsEvidence:
    """`Note (choosing declared units)` of REGISTRY and the API page."""

    PANELS = ("state_claims", "iowa_sales", "iowa_category")
    LABELS = {
        "random": "at random",
        "pairs": "similar pairs, coin flip",
        "search_10000": "best of 10,000",
        "holdout_10000": "best of 10,000, held-back weeks",
        "corrected_10000": "best of 10,000, corrected",
        "steady_half": "random from the steadier half",
        "steadiest": "only the steadiest",
    }

    @pytest.fixture
    def study(self):
        return _load_evidence(REPO_ROOT / "benchmarks" / "data" / "market_search_comparison.json")

    @staticmethod
    def cell(study, panel, size):
        return study["cells"][f"{panel}_104w_K{size}_must_{'twfe' if size == 20 else 'twfe_bm'}"]

    def test_configuration(self, study):
        meta = study["meta"]
        assert meta["complete"] is True and len(study["cells"]) == 138
        assert meta["diagnose_design_runs"] == 42
        assert meta["largest_difference_from_library_fits"] < 1e-9
        assert meta["largest_difference_from_diagnose_design"] < 1e-9
        claims = self.cell(study, "state_claims", 20)["random"]
        assert claims["launch_dates"] == 151

    @pytest.mark.parametrize("size", [5, 10, 20])
    def test_table(self, study, size):
        text = (REPO_ROOT / "docs" / "methodology" / "REGISTRY.md").read_text(encoding="utf-8")
        for method, label in self.LABELS.items():
            start = f"  | {size} | {label} | "
            (row,) = [line for line in text.splitlines() if line.startswith(start)]
            for panel, quoted in zip(self.PANELS, row[len(start) :].rstrip(" |").split(" | ")):
                found = self.cell(study, panel, size)[method]
                values = [float(value.rstrip("%")) for value in quoted.split(" / ")]
                expected = [100 * found[key] for key in ("gain", "power", "false_effects")]
                assert values == pytest.approx(expected, abs=0.51), (panel, method)

    def test_decision(self, study):
        decision = study["decision"]
        for weeks in (52, 104, 208):
            ten = decision[f"{weeks}w_K10_M10000"]
            held = weeks == 104
            assert ten["build"] == ["search"] + ["holdout"] * held + ["corrected"]
            assert ten["promise"] == ("holdout" if held else "corrected")
            assert decision[f"{weeks}w_K20_M10000"] == {"build": [], "promise": None}
            both = {"steady": True, "as_good": True}
            assert decision[f"{weeks}w_K10_steady"] == {"steadiest": both, "steady_half": both}
            twenty = decision[f"{weeks}w_K20_steady"]
            assert not any(verdict["steady"] for verdict in twenty.values())
            five = decision[f"{weeks}w_K5_steady"]
            assert five["steadiest"] == {"steady": weeks == 208, "as_good": True}
            assert five["steady_half"] == {"steady": weeks != 52, "as_good": False}
        assert decision["52w_K5_M10000"] == {
            "build": ["search", "corrected"],
            "promise": "corrected",
        }
        for weeks in (104, 208):
            five = decision[f"{weeks}w_K5_M10000"]
            assert five == {"build": ["search", "holdout", "corrected"], "promise": "holdout"}
        text = (REPO_ROOT / "docs" / "methodology" / "REGISTRY.md").read_text(encoding="utf-8")
        missed = study["cells"]["iowa_sales_208w_K10_must_twfe_bm"]["holdout_10000"]
        assert f"{100 * missed['false_effects']:.1f}% false effects in Iowa" in text
        steadiest = [self.cell(study, "iowa_category", k)["steadiest"] for k in (5, 10, 20)]
        rates = [f"{100 * found['false_effects']:.0f}%" for found in steadiest]
        assert f"had {rates[0]}, {rates[1]} and {rates[2]} false effects" in text
        # The search's own promise is never found often enough on both panels, the corrected one is.
        for weeks in (52, 104, 208):
            for size in (5, 10):
                assert (
                    min(
                        study["cells"][f"{panel}_{weeks}w_K{size}_must_twfe_bm"]["search_10000"][
                            "power"
                        ]
                        for panel in self.PANELS[:2]
                    )
                    < 0.75
                )
                for panel in self.PANELS[:2]:
                    cell = study["cells"][f"{panel}_{weeks}w_K{size}_must_twfe_bm"]
                    assert cell["corrected_10000"]["power"] >= 0.75

    def test_held_back_weeks_do_not_decide_which_markets_are_largest(self):
        study = _import_study("market_search_comparison")
        history = np.random.default_rng(0).normal(size=(208, 50))
        for weeks, late in ((52, 0), (104, 47), (208, 69)):
            assert study.late_weeks(weeks) == late
            used = study.before_holdout(history[:weeks])
            np.testing.assert_array_equal(used, history[max(0, weeks - late - 104) : weeks - late])
        # The county list and the category come from weeks that even the first search sees.
        assert study.FIRST_WEEKS == 104 - study.late_weeks(104)

    def test_a_search_without_a_passing_list_promises_nothing(self, monkeypatch):
        study = _import_study("market_search_comparison")
        monkeypatch.setattr(study, "POOL", 100)
        monkeypatch.setattr(study, "units_check", lambda *args: (True, 0.05))
        real, history = study.score, np.random.default_rng(1).normal(size=(104, 50))

        def methods(failing_dates):
            def score(kind, changes, lists):
                passes, mde, rate = real(kind, changes, lists)
                return (passes & (len(changes) not in failing_dates)), mde, rate

            monkeypatch.setattr(study, "score", score)
            rng = np.random.default_rng(2)
            found, _ = study.choose("twfe", history, 10, np.arange(2), np.arange(0), rng, 3)
            return {name: np.isfinite(promised).all() for name, (_, promised) in found.items()}

        everything = methods(())
        assert (
            everything["holdout_100"] and everything["corrected_100"] and everything["search_100"]
        )
        # 57 weeks are searched before the held-back part: 42 placebo dates. A half has 37.
        early = methods((42,))
        assert not early["holdout_100"] and early["search_100"] and early["corrected_100"]
        halves = methods((37,))
        assert not halves["corrected_100"] and halves["search_100"] and halves["holdout_100"]

    def test_library_comparison_does_not_need_a_winner(self, monkeypatch):
        study = _import_study("market_search_comparison")
        logs = np.random.default_rng(1).normal(size=(104, 50))
        monkeypatch.setattr(study, "POOL", 100)
        monkeypatch.setattr(study, "PANELS", {"state_claims": (logs, lambda x: np.arange(5))})
        real, held = study.score, []

        def score(kind, changes, lists):
            passes, mde, rate = real(kind, changes, lists)
            return passes & (len(changes) != 42), mde, rate  # only the 57 searched weeks fail

        def choose(*args):
            found = real_choose(*args)
            held.append(found[0]["holdout_100"][1][0])
            found[0]["search_100"][1][:] *= factor
            return found

        real_choose, factor = study.choose, 1
        task = ("state_claims", 104, 10, "must", 104, "twfe_bm")
        monkeypatch.setattr(study, "score", score)
        monkeypatch.setattr(study, "choose", choose)
        gap, parts, with_mde = study.compare_with_library(task)
        assert np.isnan(held[0])
        assert gap < 1e-9 and (parts, with_mde) == (2, 2)
        factor = 2  # a promise that is not the library's number is noticed
        assert study.compare_with_library(task)[0] == np.inf

    def test_gaps_are_never_filled_from_later_weeks(self):
        logs = _import_study("market_search_comparison").logs
        weeks = pd.date_range("2014-01-06", periods=6, freq="7D")
        sales = pd.DataFrame(5.0, index=weeks, columns=range(50))
        sales.iloc[2, 7], sales.iloc[3, 7], sales.iloc[4, 7] = np.nan, 0.0, 30.0
        values, facts = logs(sales)
        assert np.exp(values[:, 7]) == pytest.approx([5, 5, 5, 5, 30, 5])
        assert facts["values_filled"] == 2
        sales.iloc[0, 7] = 0.0
        with pytest.raises(ValueError, match="no value in the first week"):
            logs(sales)

    @pytest.mark.parametrize("method", ["steadiest", "steady_half", "search_10000"])
    def test_too_few_comparable_dates_leave_a_verdict_open(self, study, method):
        script = _import_study("market_search_comparison")
        assert script.decide(study["cells"]) == study["decision"]
        cell = study["cells"]["iowa_sales_104w_K10_must_twfe_bm"][method]
        for key in ("gain", "detectable", "power"):  # what summarize() leaves out
            del cell[key]
        decision = script.decide(study["cells"])
        steady = decision["104w_K10_steady"]
        if method == "search_10000":
            verdict = {"steady": True, "as_good": None}
            assert steady == {"steadiest": verdict, "steady_half": verdict}
            assert "search" not in decision["104w_K10_M10000"]["build"]
        else:
            assert steady.pop(method) is None and None not in steady.values()
        for key in study["decision"]:
            if not key.startswith("104w_K10"):
                assert decision[key] == study["decision"][key]

    def test_figures_of_the_api_page(self, study):
        page = (REPO_ROOT / "docs" / "api" / "design.rst").read_text(encoding="utf-8")
        found = [
            100 * self.cell(study, panel, size)["search_10000"]["power"]
            for panel in self.PANELS
            for size in (5, 10, 20)
        ]
        assert f"only {min(found):.0f}% to {max(found):.0f}% of the time instead of 80%" in page
        words = " ".join(page.split())
        for method, sentence in (
            (
                "holdout_10000",
                "by {}% (claims) and {}% (all Iowa sales) with 5 markets, and by {}% and {}% with 10",
            ),
            ("steady_half", "It cut it by {}% and {}% with 5 markets, and by {}% and {}% with 10"),
        ):
            cuts = [
                f"{100 * self.cell(study, panel, size)[method]['gain']:.0f}"
                for size in (5, 10)
                for panel in self.PANELS[:2]
            ]
            assert sentence.format(*cuts) in words
        for size in (5, 10, 20):
            for method, label in (
                ("random", "at random"),
                ("holdout_10000", "by a search, judged on held-back weeks"),
                ("steady_half", "at random from the steadier half"),
                ("steadiest", "only the steadiest"),
            ):
                rates = [
                    f"     - {100 * self.cell(study, panel, size)[method]['false_effects']:.0f}%\n"
                    for panel in self.PANELS
                ]
                assert f"   * - {size}\n     - {label}\n" + "".join(rates) in page


class TestSteadierHalfEvidence:
    """`Note (choosing declared units, later data)` of REGISTRY and the rules behind it."""

    NEW = ("claims", "applications", "groceries", "iowa")

    @pytest.fixture
    def script(self):
        return _import_study("treated_unit_choice")

    @pytest.fixture
    def study(self):
        return _load_evidence(REPO_ROOT / "benchmarks" / "data" / "treated_unit_choice.json")

    @classmethod
    def cells(cls, script, cuts, false=0.05, without=None):
        """Made-up results: the same cuts in both scorings unless ``without`` is given."""

        def of(values):
            return {
                name: dict(counts=cut is not None, cut=cut, false_effects=false)
                for name, cut in zip(cls.NEW, values)
            }

        return dict(zip(script.SCORINGS, (of(cuts), of(cuts if without is None else without))))

    @pytest.mark.parametrize(
        "cuts, options, advice",
        [
            ((0.1, 0.1, 0.1, 0.1), {}, "steadier half"),  # exactly at the limit
            ((0.1, 0.1, 0.1, 0.099), {}, "none"),
            ((0.1, 0.1, 0.1, 0.1), {"false": 0.075}, "steadier half"),
            ((0.1, 0.1, 0.1, 0.1), {"false": 0.0751}, "none"),
            ((0.3, 0.3, 0.3, 0.0), {}, "steadier half"),
            ((0.3, 0.3, 0.3, -0.001), {}, "none"),  # one panel loses
            ((0.2, 0.2, 0.2, 0.2), {"without": (0.05, 0.05, 0.05, 0.05)}, "none"),
            ((0.05, 0.05, 0.05, 0.05), {"without": (0.2, 0.2, 0.2, 0.2)}, "none"),
            ((0.2, 0.2, 0.2, None), {}, "steadier half"),
            ((0.2, 0.2, None, None), {}, "not settled"),
            ((0.2, 0.2, 0.2, 0.2), {"without": (0.2, 0.2, None, None)}, "not settled"),
        ],
    )
    def test_decision_rules(self, script, cuts, options, advice):
        assert script.verdict(self.cells(script, cuts, **options))["advice"] == advice

    def test_recorded_decision_follows_from_the_cells(self, script, study):
        for k in script.COUNTS:
            cells = {
                scoring: {name: study["cells"][f"{name}_K{k}"][scoring] for name in self.NEW}
                for scoring in script.SCORINGS
            }
            assert script.verdict(cells)["advice"] == study["decision"][f"K{k}"]["advice"]

    def test_a_jump_is_flagged_and_a_common_move_is_not(self, script):
        rng = np.random.default_rng(3)
        values = rng.normal(0, 0.1, (200, 20))
        values[120:] += 1.0  # every market
        assert np.nanmax(script.jumps(values)) < script.JUMP
        values[150:154, 7] += 2.0
        flagged = script.jumps(values) > script.JUMP
        assert flagged[150, 7] and not np.delete(flagged, 7, axis=1).any()

    def test_an_error_is_one_week_far_from_both_neighbours(self, script):
        values = np.random.default_rng(4).normal(0, 0.1, (60, 10))
        values[20, 3] -= 3.0
        values[40:, 5] -= 3.0  # stays low: a change, not an error
        assert np.argwhere(script.reporting_errors(values)).tolist() == [[20, 3]]

    def test_draws_see_nothing_from_the_launch_on(self, script):
        values = np.random.default_rng(5).normal(0, 0.1, (160, 50))
        values[30, 3] -= 3.0
        lists = []
        for later in (0.0, 3.0):  # makes the week before the launch an error, or not
            changed = values.copy()
            changed[119, 4] -= 3.0
            changed[120:] += np.random.default_rng(6).normal(0, 1, (40, 50)) * later
            changed[120:, 4] -= 3.0 * (later == 0)
            panel = dict(values=changed, errors=script.reporting_errors(changed))
            history = script.history_of(panel, np.arange(50), 120)
            assert history.shape == (104, 50) and history[30 - 16, 3] > -1
            drawn, _ = script.draw_lists(history, 10, None, np.random.default_rng(7))
            lists.append(drawn)
        for draw in script.DRAWS:
            np.testing.assert_array_equal(lists[0][draw], lists[1][draw])

    def test_steadier_draw_takes_the_steadier_half(self, script):
        spread = np.linspace(0.05, 1.0, 43)
        history = np.random.default_rng(8).normal(size=(104, 43)) * spread
        lists, _ = script.draw_lists(history, 10, [41, 42], np.random.default_rng(9))
        assert (lists["all"][:, :2] == [41, 42]).all()
        assert set(lists["all"].ravel()) == set(range(43))
        half = set(lists["steadier_half"][:, 2:].ravel())
        assert len(half) == 20 and max(half) < 26

    def test_table_and_figures(self, study):
        text = (REPO_ROOT / "docs" / "methodology" / "REGISTRY.md").read_text(encoding="utf-8")
        labels = dict(all_dates="all eligible dates", without_flagged="without flagged dates")
        keys = ("cut", "power", "false_effects", "false_effects_all")
        for size in (5, 10, 20):
            for scoring, label in labels.items():
                start = f"  | {size} | {label} | "
                (row,) = [line for line in text.splitlines() if line.startswith(start)]
                quoted = row[len(start) :].rstrip(" |").split(" | ")
                for panel, cell in zip(self.NEW + ("claims_old", "iowa_old"), quoted, strict=True):
                    found = study["cells"][f"{panel}_K{size}"][scoring]
                    values = [float(v) for v in re.findall(r"-?\d+", cell)]
                    expected = [100 * found[key] for key in keys]
                    assert values == pytest.approx(expected, abs=0.51), (panel, size, scoring)
        decision = [study["decision"][f"K{k}"] for k in (5, 10, 20)]
        assert [d["advice"] for d in decision] == ["steadier half", "steadier half", "none"]
        cuts = [f"{100 * d['all_dates']['cut']:.1f}%" for d in decision]
        assert f"The average cut was {cuts[0]}, {cuts[1]} and {cuts[2]}." in text
        for key, words in (("false_effects", "had"), ("false_effects_all", "against")):
            rates = [
                f"{100 * study['cells'][f'claims_K{k}']['all_dates'][key]:.1f}%"
                for k in (5, 10, 20)
            ]
            assert f"{words} {rates[0]}, {rates[1]} and {rates[2]}" in text
        meta = study["meta"]
        assert f"{meta['library_fits']:,} library fits and {meta['diagnose_design_runs']}" in text
        for key in ("library_fits", "diagnose_design"):
            assert meta[f"largest_difference_from_{key}"] < 1e-9

    def test_figures_of_the_api_page(self, study):
        page = (REPO_ROOT / "docs" / "api" / "design.rst").read_text(encoding="utf-8")
        words = " ".join(page.split())
        cuts = [100 * study["decision"][f"K{k}"]["all_dates"]["cut"] for k in (5, 10)]
        assert f"by {cuts[0]:.0f}% on average with 5 markets and by {cuts[1]:.0f}% with 10" in words
        cell = study["cells"]["claims_K10"]["all_dates"]
        assert (
            f"{100 * cell['false_effects']:.0f}% of the time with 10 markets from the steadier half, "
            f"against {100 * cell['false_effects_all']:.0f}% with a draw from all states" in words
        )

    def test_a_source_without_launch_dates_leaves_the_others_scored(self, script, capsys):
        rng = np.random.default_rng(10)
        weeks = pd.date_range("2022-01-01", periods=150, freq="7D")
        names = ["CA", "NY", *(f"S{i}" for i in range(40))]
        full = pd.DataFrame(np.exp(rng.normal(size=(150, 42))), index=weeks, columns=names)
        # One week short of a launch date, and too short for any comparison.
        tables = {"claims": full, "groceries": full[:107], "applications": full[:15]}
        panels = {name: script.prepare(name, table) for name, table in tables.items()}
        script.print_events(tables, panels)
        assert capsys.readouterr().out.count("42 markets, 0 launch dates") == 2
        tasks = script.build_tasks(panels)
        sample = script.validation_sample(tasks)
        assert {task[0] for task in tasks} == {"claims"}
        assert {task[2] for task in sample} == set(script.COUNTS)
        script.set_panels(panels)
        cell, cuts = script.summarize("groceries", 5, {})
        assert cuts == {} and not any(cell[scoring]["counts"] for scoring in script.SCORINGS)
        assert script.validation_sample([]) == []

    def test_every_list_has_the_requested_size(self, script):
        history = np.random.default_rng(11).normal(size=(104, 38))
        lists, _ = script.draw_lists(history, 20, [0, 1], np.random.default_rng(12))
        assert {found.shape for found in lists.values()} == {(script.LISTS, 20)}
        with pytest.raises(ValueError, match="17 markets cannot fill 18 open places"):
            script.draw_lists(history[:, :37], 20, [0, 1], np.random.default_rng(12))

    def test_the_census_period_of_14_days_becomes_two_weeks(self, script):
        weeks = pd.MultiIndex.from_tuples(
            [(2020, 51), (2020, 52), (2021, 1)], names=["Year", "Week"]
        )
        table = pd.DataFrame({"CA": [7.0, 6.0, 10.0], "NY": [4.0, 3.0, 7.0]}, index=weeks)
        found = script.split_long_week(table)
        assert list(found.index) == [(2020, 51), (2020, 52), (2020, 53), (2021, 1)]
        assert found["CA"].tolist() == [7.0, 3.0, 3.0, 10.0]
        assert found["NY"].tolist() == [4.0, 1.5, 1.5, 7.0]
        pd.testing.assert_frame_equal(script.split_long_week(table[:1]), table[:1])
        with pytest.raises(ValueError, match="week 53"):
            script.split_long_week(found)

    def test_no_launch_between_the_two_halves_of_a_period(self, script):
        names = ["CA", "NY", *(f"S{i}" for i in range(20))]
        weeks = pd.MultiIndex.from_tuples(
            [(year, week) for year in range(2018, 2022) for week in range(1, 53)],
            names=["Year", "Week"],
        )
        values = np.exp(np.random.default_rng(13).normal(size=(len(weeks), 22)))
        # Start so that a launch falls on the second half: 104 weeks and two steps before it.
        table = script.split_long_week(pd.DataFrame(values, index=weeks, columns=names))[40:]
        between = table.index.get_loc((2020, 53))
        assert (between - script.HISTORY) % script.STEPS["applications"] == 0
        launches = script.prepare("applications", table)["launches"]
        assert between not in launches and {between - 6, between + 6} <= set(launches)
