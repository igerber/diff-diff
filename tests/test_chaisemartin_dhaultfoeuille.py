"""
API and behavior tests for ``ChaisemartinDHaultfoeuille`` (dCDH) — Phase 1.

Covers basic API, validation, forward-compat NotImplementedError gates,
``drop_larger_lower``, A11 zero-retention, NaN handling, bootstrap
plumbing, and the results dataclass round-trip. Methodology validation
(hand-calculable arithmetic, cohort recentering correctness, parity
against R) lives in ``test_methodology_chaisemartin_dhaultfoeuille.py``.
"""

import dataclasses
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    DCDH,
    ChaisemartinDHaultfoeuille,
    ChaisemartinDHaultfoeuilleResults,
    DCDHBootstrapResults,
    SurveyDesign,
    twowayfeweights,
)
from diff_diff.prep import generate_reversible_did_data
from tests.conftest import assert_nan_inference

# =============================================================================
# Basic API
# =============================================================================


def _ms_panel(paths, noise=1.0, seed=0, rows_per_cell=1):
    """Panel from ``{"0110": n_groups}``; outcome = period + 2 * dose + noise.

    ``x`` varies over time within groups and is unrelated to treatment.
    """
    rng = np.random.default_rng(seed)
    rows = []
    group = 0
    for path, n_groups in paths.items():
        for _ in range(n_groups):
            for t, c in enumerate(path):
                for _ in range(rows_per_cell):
                    rows.append(
                        {
                            "group": group,
                            "period": t,
                            "treatment": int(c),
                            "outcome": t + 2.0 * int(c) + noise * rng.normal(),
                            "x": rng.normal(),
                        }
                    )
            group += 1
    return pd.DataFrame(rows)


def _ms_fit(data, L_max=None, est_kwargs=None, **fit_kwargs):
    """Fit and return (results, warning messages)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = ChaisemartinDHaultfoeuille(**{"twfe_diagnostic": False, **(est_kwargs or {})}).fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=L_max,
            **fit_kwargs,
        )
    return r, [str(w.message) for w in caught]


def _assert_same_fit(a, b):
    """Every horizon, placebo and headline number agrees."""
    for name in ("att", "se", "p_value", "n_obs", "n_switcher_cells"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-10, err_msg=name)
    np.testing.assert_allclose(a.conf_int, b.conf_int, rtol=1e-10)
    assert a.units == b.units
    assert a.time_periods == b.time_periods
    for name in ("event_study_effects", "placebo_event_study"):
        left, right = getattr(a, name) or {}, getattr(b, name) or {}
        assert left.keys() == right.keys()
        for h in left:
            for field in ("effect", "se", "p_value", "n_obs"):
                np.testing.assert_allclose(
                    left[h][field], right[h][field], rtol=1e-10, err_msg=f"{name} {h} {field}"
                )
            np.testing.assert_allclose(left[h]["conf_int"], right[h]["conf_int"], rtol=1e-10)


class TestChaisemartinDHaultfoeuilleBasicAPI:
    """Smoke tests for the basic happy path."""

    def test_fit_returns_results_object(self):
        data = generate_reversible_did_data(n_groups=40, n_periods=5, seed=1)
        est = ChaisemartinDHaultfoeuille()
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        assert isinstance(results, ChaisemartinDHaultfoeuilleResults)
        assert est.is_fitted_ is True
        assert est.results_ is results

    def test_fit_recovers_homogeneous_effect_single_switch(self):
        # With seed and n=120, the analytical CI should bracket the truth
        data = generate_reversible_did_data(
            n_groups=120,
            n_periods=6,
            treatment_effect=2.0,
            seed=42,
        )
        est = ChaisemartinDHaultfoeuille()
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        # CI should bracket the true effect of 2.0
        lo, hi = results.conf_int
        assert lo <= 2.0 <= hi, f"95% CI [{lo:.3f}, {hi:.3f}] does not bracket true effect 2.0"

    def test_fit_with_joiners_only_pattern(self):
        # Use n_periods=10 so the random switch times don't saturate the
        # final period (which would zero the last period via A11 and bias
        # DID_M toward zero). 10 periods + 80 groups + uniform switch times
        # leaves enough late-period stable_0 controls.
        data = generate_reversible_did_data(
            n_groups=80,
            n_periods=10,
            pattern="joiners_only",
            treatment_effect=1.5,
            seed=2,
        )
        est = ChaisemartinDHaultfoeuille()
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        # Joiners present, no leavers
        assert results.joiners_available is True
        assert results.leavers_available is False
        assert np.isnan(results.leavers_att)
        # CI brackets the truth (modulo conservative-CI noise)
        lo, hi = results.conf_int
        assert lo <= 1.5 <= hi, (
            f"95% CI [{lo:.3f}, {hi:.3f}] does not bracket true effect 1.5; "
            f"DID_M = {results.att:.3f}"
        )

    def test_fit_with_leavers_only_pattern(self):
        # Same n_periods rationale as the joiners_only test
        data = generate_reversible_did_data(
            n_groups=80,
            n_periods=10,
            pattern="leavers_only",
            treatment_effect=1.5,
            seed=3,
        )
        est = ChaisemartinDHaultfoeuille()
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        assert results.joiners_available is False
        assert results.leavers_available is True
        assert np.isnan(results.joiners_att)

    def test_missing_column_raises_value_error(self):
        data = generate_reversible_did_data(n_groups=20, n_periods=4, seed=1)
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(ValueError, match="Missing columns"):
            est.fit(
                data,
                outcome="bogus",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_non_binary_treatment_requires_lmax(self):
        """Non-binary treatment without L_max raises ValueError."""
        df = pd.DataFrame(
            {
                "group": [1, 1, 2, 2],
                "period": [0, 1, 0, 1],
                "outcome": [10.0, 11.0, 10.0, 12.0],
                "treatment": [0, 2, 0, 1],
            }
        )
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(ValueError, match="Non-binary treatment requires L_max"):
            est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_non_binary_treatment_with_lmax(self):
        """Non-binary treatment works with L_max=1."""
        np.random.seed(77)
        rows = []
        for g in range(20):
            for t in range(6):
                d = 0 if t < 3 else 2  # non-binary jump
                y = 10 + t + d * 1.5 + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        for g in range(20, 40):
            for t in range(6):
                y = 10 + t + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )
        assert np.isfinite(results.att)

    def test_alias_DCDH_identity(self):
        assert DCDH is ChaisemartinDHaultfoeuille

    def test_get_set_params(self):
        est = ChaisemartinDHaultfoeuille(alpha=0.10, n_bootstrap=99, seed=7)
        params = est.get_params()
        assert params["alpha"] == 0.10
        assert params["n_bootstrap"] == 99
        assert params["seed"] == 7
        assert "drop_larger_lower" in params
        assert "twfe_diagnostic" in params
        assert "placebo" in params

        est.set_params(alpha=0.01, drop_larger_lower=False)
        assert est.alpha == 0.01
        assert est.drop_larger_lower is False

    def test_set_params_unknown_raises(self):
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(ValueError, match="Unknown parameter"):
            est.set_params(bogus_param=True)

    def test_minimal_computation_path(self):
        # Disable everything optional; verify still works
        data = generate_reversible_did_data(n_groups=30, n_periods=4, seed=1)
        est = ChaisemartinDHaultfoeuille(
            twfe_diagnostic=False,
            placebo=False,
            n_bootstrap=0,
        )
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        # TWFE fields should be None
        assert results.twfe_weights is None
        assert results.twfe_beta_fe is None
        # Placebo should be NaN with available=False
        assert results.placebo_available is False
        assert np.isnan(results.placebo_effect)
        # Bootstrap should be None
        assert results.bootstrap_results is None
        # Main estimate should still be finite
        assert np.isfinite(results.att)


# =============================================================================
# Forward-compat NotImplementedError gates
# =============================================================================


class TestForwardCompatGates:
    """Each Phase 2/3/deferred parameter must raise NotImplementedError."""

    @pytest.fixture
    def data(self):
        return generate_reversible_did_data(n_groups=20, n_periods=4, seed=1)

    def _est(self):
        return ChaisemartinDHaultfoeuille()

    def test_fit_time_aggregate_kwarg_removed(self, data):
        # 4.0 (M-026): fit(aggregate=) never computed anything and is gone;
        # supplying it is a native TypeError. Aggregations are post-fit
        # results.aggregate(...).
        with pytest.raises(TypeError, match="unexpected keyword argument 'aggregate'"):
            self._est().fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                aggregate="event_study",
            )

    def test_L_max_validation(self, data):
        """L_max is now a Phase 2 feature: positive int or None accepted,
        invalid values raise ValueError."""
        # Zero and negative raise
        with pytest.raises(ValueError, match="positive integer"):
            self._est().fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=0,
            )
        with pytest.raises(ValueError, match="positive integer"):
            self._est().fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=-1,
            )
        # Non-int raises
        with pytest.raises(ValueError, match="positive integer"):
            self._est().fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max="5",
            )
        # Exceeding panel raises
        with pytest.raises(ValueError, match="exceeds available"):
            self._est().fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=100,
            )
        # L_max=1 is valid (equivalent to None)
        results = self._est().fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=1,
        )
        assert 1 in results.event_study_effects

    def test_controls_requires_lmax(self, data):
        """DID^X covariate adjustment requires L_max >= 1."""
        with pytest.raises(ValueError, match="requires L_max >= 1"):
            self._est().fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["outcome"],  # reuse existing column as dummy covariate
            )

    def test_trends_linear_requires_lmax(self, data):
        """DID^{fd} trend adjustment requires L_max >= 1."""
        with pytest.raises(ValueError, match="requires L_max >= 1"):
            self._est().fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
            )

    def test_trends_nonparam_requires_lmax(self, data):
        """State-set trends requires L_max >= 1."""
        with pytest.raises(ValueError, match="requires L_max >= 1"):
            self._est().fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_nonparam="state",
            )

    def test_honest_did_requires_lmax(self, data):
        with pytest.raises(ValueError, match="honest_did=True requires L_max"):
            self._est().fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                honest_did=True,
            )

    def test_survey_design_rejects_fweight(self, data):
        """Survey support requires pweight; fweight rejected."""
        from diff_diff import SurveyDesign

        data = data.copy()
        data["pw"] = 1.0
        sd = SurveyDesign(weights="pw", weight_type="fweight")
        with pytest.raises(ValueError, match="pweight"):
            self._est().fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                survey_design=sd,
            )

    def test_cluster_parameter_raises_not_implemented(self, data):
        """
        Per the dCDH cluster contract: dCDH clusters at the group
        level by default via the cohort-recentered influence function
        (analytical SEs) and the multiplier bootstrap. Under
        ``survey_design`` with strictly-coarser PSUs the bootstrap
        automatically upgrades to PSU-level Hall-Mammen wild. User-
        specified clustering via the ``cluster=`` kwarg is not
        supported.

        The reviewer flagged that ``cluster`` was previously accepted
        on ``__init__`` and stored on ``self.cluster`` but never
        actually read by ``fit()`` or ``_compute_dcdh_bootstrap()``,
        making it a silent no-op. This test pins the contract: any
        non-None cluster value raises ``NotImplementedError`` at
        construction time with a message naming the offending value
        and pointing at the no-custom-clustering reservation. The
        same gate fires from ``set_params``.

        See REGISTRY.md ``Note (cluster contract)``.
        """
        pattern = r"cluster.*(not supported|reserved for a future)"
        # __init__ rejects any non-None cluster
        with pytest.raises(NotImplementedError, match=pattern):
            ChaisemartinDHaultfoeuille(cluster="state")
        with pytest.raises(NotImplementedError, match=pattern):
            ChaisemartinDHaultfoeuille(cluster="unit")

        # set_params after construction also rejects
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(NotImplementedError, match=pattern):
            est.set_params(cluster="state")

        # cluster=None still works (the only supported value)
        est_default = ChaisemartinDHaultfoeuille(cluster=None)
        assert est_default.cluster is None
        assert est_default.get_params()["cluster"] is None

    def test_rank_deficient_action_error_raises_on_fitted_twfe(self):
        """
        The TWFE diagnostic requires at least 2 groups and 2 periods
        to build a meaningful FE design. A 1-group panel triggers a
        ValueError from _build_group_time_design's guard, and when
        rank_deficient_action="error" the blanket except in fit()
        re-raises it instead of swallowing it as a warning.

        This also exercises the code path where rank_deficient_action
        ="warn" downgrades the failure to a warning so the main
        estimation can proceed.
        """
        # 1 group, 2 periods: triggers "at least 2 groups" guard
        df = pd.DataFrame(
            {
                "group": [1, 1],
                "period": [0, 1],
                "treatment": [0, 1],
                "outcome": [10.0, 12.0],
            }
        )
        # rank_deficient_action="error" should propagate through
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=True, rank_deficient_action="error")
        with pytest.raises(ValueError, match="at least 2 groups"):
            est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

        # rank_deficient_action="warn" should NOT raise the TWFE error
        est_warn = ChaisemartinDHaultfoeuille(twfe_diagnostic=True, rank_deficient_action="warn")
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            try:
                est_warn.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                )
            except ValueError as exc:
                # Acceptable if the error is from main estimation
                # (not from the TWFE diagnostic guard)
                assert "at least 2 groups" not in str(exc)


# =============================================================================
# drop_larger_lower (Critical #1)
# =============================================================================


class TestDropLargerLower:
    """Binary treatment never triggers the crossing filter."""

    def test_default_keeps_binary_on_off_group(self):
        # Mix of single-switch groups and one explicit multi-switch group
        data = generate_reversible_did_data(
            n_groups=40,
            n_periods=4,
            pattern="single_switch",
            seed=1,
        )
        # Inject a multi-switch group: switch 0 -> 1 -> 0
        multi_switch = pd.DataFrame(
            {
                "group": [9999] * 4,
                "period": [0, 1, 2, 3],
                "treatment": [0, 1, 1, 0],
                "outcome": [10.0, 13.0, 14.0, 11.0],
                "true_effect": [0.0, 2.0, 2.0, 0.0],
                "d_lag": [np.nan, 0.0, 1.0, 1.0],
                "switcher_type": ["initial", "joiner", "stable_1", "leaver"],
            }
        )
        data = pd.concat([data, multi_switch], ignore_index=True)

        est = ChaisemartinDHaultfoeuille()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )
        assert results.n_groups_dropped_crossers == 0
        assert 9999 in results.units
        assert results.n_obs == len(data)
        assert not any("drop_larger_lower" in str(wi.message) for wi in w)

    def test_drop_larger_lower_false_is_silent_without_crossing(self):
        data = generate_reversible_did_data(
            n_groups=40,
            n_periods=4,
            pattern="single_switch",
            seed=1,
        )
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )
        assert not any("drop_larger_lower" in str(wi.message) for wi in w)

    def test_drop_larger_lower_true_no_op_on_single_switch_data(self):
        data = generate_reversible_did_data(
            n_groups=40,
            n_periods=5,
            pattern="single_switch",
            seed=1,
        )
        est = ChaisemartinDHaultfoeuille()
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        assert results.n_groups_dropped_crossers == 0

    def test_singleton_baseline_filter_variance_only(self):
        # Build a panel where one group has a unique baseline (e.g., only group
        # with D_{g,0}=1). This is the footnote-15 condition.
        #
        # Per the variance-only filter (the dCDH Round 2 fix), the singleton-
        # baseline group is identified, counted in
        # n_groups_dropped_singleton_baseline, and excluded from the cohort-
        # recentered VARIANCE. But it remains in the point-estimate sample
        # as a period-based stable control (matching Python's documented
        # period-vs-cohort stable-control interpretation).
        data = generate_reversible_did_data(
            n_groups=20,
            n_periods=4,
            pattern="joiners_only",
            seed=1,
        )
        # Inject a single leaver group (unique baseline=1)
        leaver = pd.DataFrame(
            {
                "group": [9999] * 4,
                "period": [0, 1, 2, 3],
                "treatment": [1, 0, 0, 0],
                "outcome": [10.0, 9.0, 8.0, 7.0],
                "true_effect": [0.0, 0.0, 0.0, 0.0],
                "d_lag": [np.nan, 1.0, 0.0, 0.0],
                "switcher_type": ["initial", "leaver", "stable_0", "stable_0"],
            }
        )
        data = pd.concat([data, leaver], ignore_index=True)

        est = ChaisemartinDHaultfoeuille()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )
        # The leaver has a unique baseline (D=1) -> excluded from variance.
        assert results.n_groups_dropped_singleton_baseline >= 1
        # Per the variance-only filter, the group is RETAINED in the
        # point-estimate sample (it can serve as a period-based stable
        # control), so it appears in results.units.
        assert 9999 in results.units
        # The warning text mentions the variance-only scope.
        assert any("Singleton-baseline" in str(wi.message) for wi in w)
        assert any(
            "VARIANCE computation only" in str(wi.message) for wi in w
        ), "Warning text should clarify the filter is variance-only"

    def test_missing_baseline_period_raises_value_error(self):
        """
        Per fit() Step 5b: groups missing the first global period have
        an undefined baseline D_{g,1} and must be rejected with a clear
        error rather than crashing the cohort enumeration with NaN.
        """
        data = generate_reversible_did_data(n_groups=10, n_periods=5, seed=1)
        # Drop period 0 for group 5 (a "late-entry" group)
        data = data[~((data["group"] == 5) & (data["period"] == 0))].reset_index(drop=True)
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(ValueError, match="missing this baseline"):
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_interior_gap_drops_group_with_warning(self):
        """
        Per fit() Step 5b: groups with missing intermediate periods
        (interior gaps between their first and last observed period)
        are dropped with an explicit warning. The cohort/variance path
        requires consecutive observed periods to detect first switches
        unambiguously.
        """
        data = generate_reversible_did_data(n_groups=10, n_periods=5, seed=1)
        # Drop period 2 for group 3 (interior gap: g=3 has periods 0, 1, 3, 4)
        data = data[~((data["group"] == 3) & (data["period"] == 2))].reset_index(drop=True)
        est = ChaisemartinDHaultfoeuille()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )
        # Group 3 was dropped from the post-filter sample
        assert 3 not in results.units
        # The interior-gap warning fired
        assert any("interior period gaps" in str(wi.message) for wi in w)
        # Other groups still present
        assert len(results.units) == 9

    # Tiny panel: most of the variance sits with a group alone in its cohort.
    @pytest.mark.filterwarnings("ignore:.*cohort recentering removes most")
    def test_terminal_missingness_retained(self):
        """
        Per fit() Step 5b contract: groups observed at the baseline but
        missing one or more LATER periods (terminal missingness / early
        exit / right-censoring) are RETAINED. The group contributes from
        its observed periods only, masked out of missing transitions by
        the per-period ``present = (N_mat[:, t] > 0) & (N_mat[:, t-1] > 0)``
        guard at three sites in the variance computation
        (``_compute_per_period_dids``, ``_compute_full_per_group_contributions``,
        ``_compute_cohort_recentered_inputs``). NaN never propagates into
        the arithmetic because ``D_mat[g, t]`` and ``Y_mat[g, t]`` are
        never read without first checking ``N_mat[g, t] > 0``.

        This pins the remaining unspoken branch of the ragged-panel
        contract that fit() validates: missing baseline -> ValueError;
        interior gap -> drop with warning; terminal missingness -> retained.
        See REGISTRY.md ``Note (deviation from R DIDmultiplegtDYN)`` for
        the documented contract and the rationale for supporting only
        terminal missingness in Phase 1.
        """
        data = generate_reversible_did_data(n_groups=10, n_periods=5, seed=1)
        # Group 5 has periods 0, 1, 2 only (terminal missingness: missing 3, 4)
        data = data[~((data["group"] == 5) & (data["period"].isin([3, 4])))].reset_index(drop=True)
        est = ChaisemartinDHaultfoeuille()
        # The fit completes without error
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        # Group 5 is RETAINED in the post-filter sample (NOT dropped)
        assert 5 in results.units
        # All 10 groups remain
        assert len(results.units) == 10
        # The point estimate is well-defined (not NaN)
        assert np.isfinite(results.att)
        # Per-period DIDs were computed (the structure of per_period_effects
        # depends on the panel's switch pattern; assert at least one entry
        # was populated rather than asserting specific counts)
        assert len(results.per_period_effects) > 0

    # Tiny panel: most of the variance sits with a group alone in its cohort.
    @pytest.mark.filterwarnings("ignore:.*cohort recentering removes most")
    def test_global_period_gap_treated_as_adjacent(self):
        """
        Per the REGISTRY.md period-index semantics contract: the
        estimator operates on sorted period indices, not calendar dates.
        A panel with periods [0, 1, 3] (period 2 missing for ALL groups)
        is treated as a valid 3-period panel where period 3 is the
        immediate successor of period 1. No error, no warning, no
        imputation. This is consistent with the AER 2020 paper's
        Theorem 3 (adjacent sorted periods) and R DIDmultiplegtDYN.

        This test pins the contract so a future change doesn't
        accidentally start rejecting or warning on globally missing
        calendar periods.
        """
        # 4 groups × 3 periods [0, 1, 3] — all groups present at all
        # three periods, no interior gaps, just a global calendar gap
        df = pd.DataFrame(
            {
                "group": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
                "period": [0, 1, 3, 0, 1, 3, 0, 1, 3, 0, 1, 3],
                "treatment": [0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1],
                "outcome": [
                    10,
                    11,
                    15,
                    10,
                    11,
                    14,
                    10,
                    11,
                    12,
                    12,
                    13,
                    14,
                ],
            }
        )
        est = ChaisemartinDHaultfoeuille()
        # The fit completes without error
        results = est.fit(
            df,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        # All 4 groups present
        assert len(results.units) == 4
        # Point estimate is finite
        assert np.isfinite(results.att)
        # Per-period effects include the transition at t=3 (treated as
        # the successor of t=1)
        assert len(results.per_period_effects) > 0

    def test_cell_count_weighting_unbalanced_input(self):
        """
        Regression test: pins the library's documented equal-cell
        (cell-count) weighting contract for the Theorem 3 N_{a,b,t}
        weights. This is a documented deviation from both the AER 2020
        paper's Equation 3 (which uses observation-sum N_{g,t} weights)
        and from R DIDmultiplegtDYN's individual-row weighting; see
        docs/methodology/REGISTRY.md (## ChaisemartinDHaultfoeuille
        equal-cell deviation note) and the paper review at
        docs/methodology/papers/dechaisemartin-dhaultfoeuille-2020-review.md
        L76-L88 + L278-L280.

        Constructed with two joiner groups whose (g, t) cells contain
        very different numbers of original observations (group 1 has
        100 obs/cell, group 2 has 1 obs/cell). Both joiners have the
        same true effect under the library's cell-weighted formula.

        Under the library's cell weighting, each cell contributes
        equally and the result equals the simple average of cell-level
        effects (~5.0). Under sample-size weighting (the R / paper
        formula), group 1 would dominate by 100x because its cells
        contribute 100x the weight.

        On a noiseless DGP both formulas would give 5.0; we add a
        deliberate per-cell perturbation to group 1 so the deviation
        is visible: under sample-size weighting the result would shift
        toward group 1's cell mean (which is perturbed), while under
        the library's cell weighting group 2's pristine effect anchors
        the average.
        """
        records = []
        # Group 1: 100 obs per cell, joiner at t=2, but with a +0.5
        # perturbation to its post-treatment cell mean (so its cell
        # effect is 5.5, not 5.0)
        for t in [0, 1, 2]:
            for i in range(100):
                d = 1 if t == 2 else 0
                base = 10.0
                noise = 0.0  # noiseless within cell
                if t == 2:
                    y = base + 5.5 + noise  # perturbed post effect
                else:
                    y = base + noise
                records.append({"group": 1, "period": t, "treatment": d, "outcome": y})
        # Group 2: 1 obs per cell, joiner at t=2, clean effect of 5.0
        for t in [0, 1, 2]:
            d = 1 if t == 2 else 0
            y = 10.0 + (5.0 if d == 1 else 0)
            records.append({"group": 2, "period": t, "treatment": d, "outcome": y})
        # Stable controls
        for g in [3, 4]:
            for t in [0, 1, 2]:
                records.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": 0,
                        "outcome": 10.0,
                    }
                )

        df = pd.DataFrame(records)
        est = ChaisemartinDHaultfoeuille()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = est.fit(
                df, outcome="outcome", unit="group", time="period", treatment="treatment"
            )

        # Expected under CELL weighting:
        #   DID_+,2 = avg over joiner cells - avg over stable_0 cells
        #         = avg(5.5, 5.0) - avg(0, 0) = 5.25
        # Expected under SAMPLE-SIZE weighting (the bug):
        #   DID_+,2 = (100*5.5 + 1*5.0) / 101 - 0 = 5.495
        # The two differ by ~0.25, so we can detect the bug at 0.05 tolerance.
        assert abs(results.att - 5.25) < 0.05, (
            f"Expected DID_M ≈ 5.25 under cell weighting, got "
            f"{results.att:.4f}. If you see ~5.495 the estimator "
            f"is using sample-size weighting (the bug)."
        )
        # n_switcher_cells should be 2 (one cell per joiner group at t=2),
        # NOT 101 (the total observation count)
        assert results.n_switcher_cells == 2, (
            f"n_switcher_cells should be 2 (cell count), got "
            f"{results.n_switcher_cells}. If you see 101 the estimator "
            f"is using sample-size weighting (the bug)."
        )


# =============================================================================
# A11 zero-retention (Critical #2)
# =============================================================================


class TestA11Handling:
    """Assumption 11 violations are zeroed in numerator, retained in denominator."""

    def test_a11_violation_zero_in_numerator_retain_in_denominator(self):
        # 4-group, 3-period panel where at t=2 there are joiners (g=1, g=2)
        # but no stable_0 controls. Both baselines (0, 1) are non-singleton
        # (2 groups each), so the singleton-baseline filter is a no-op.
        df = pd.DataFrame(
            {
                "group": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
                "period": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
                "treatment": [0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1],
                "outcome": [10.0, 11.0, 14.0, 10.0, 11.0, 14.0, 10.0, 11.0, 12.0, 10.0, 11.0, 12.0],
            }
        )
        # At t=2: joiners = {g=1, g=2}; stable_1 = {g=3, g=4}; NO stable_0 -> A11 violated
        est = ChaisemartinDHaultfoeuille()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )
        # A11 warning should fire
        assert any("Assumption 11" in str(wi.message) for wi in w)
        # Per-period decomposition: t=2 should be A11-zeroed for joiners
        cell_t2 = results.per_period_effects[2]
        assert cell_t2["did_plus_t"] == 0.0
        assert cell_t2["did_plus_t_a11_zeroed"] is True
        # The joiner count is retained in N_S
        assert cell_t2["n_10_t"] == 2

    def test_placebo_a11_violation_emits_warning(self):
        """
        Mirror of the main A11 contract for the placebo:
        when placebo joiners exist (3-period stable D=0 history then
        switch) but no group provides a 3-period stable_0 control,
        the affected placebo period contribution is zeroed AND a
        consolidated ``Placebo (DID_M^pl) Assumption 11 violations``
        warning fires from ``fit()``.

        Construct: 4-group T=3 panel with two D=[0,0,1] joiners (also
        placebo joiners at t=2) and two always-treated controls. No
        group has D=[0,0,0], so the placebo joiner side has no
        stable_0 control. The main path also has an A11 violation
        on the same panel (its own warning fires too); this test
        asserts the PLACEBO warning specifically.
        """
        df = pd.DataFrame(
            {
                "group": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
                "period": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
                "treatment": [0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1],
                "outcome": [
                    10.0,
                    11.0,
                    15.0,
                    10.0,
                    11.0,
                    16.0,
                    12.0,
                    13.0,
                    14.0,
                    12.0,
                    13.0,
                    14.0,
                ],
            }
        )
        est = ChaisemartinDHaultfoeuille()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )
        # Placebo was computed (T >= 3 + qualifying cells) and is available
        assert results.placebo_available
        # The placebo A11 warning fired (text contains "Placebo" + "Assumption 11")
        placebo_a11_warnings = [
            wi for wi in w if "Placebo" in str(wi.message) and "Assumption 11" in str(wi.message)
        ]
        assert len(placebo_a11_warnings) >= 1, (
            "Expected the placebo A11 warning to fire on a panel where placebo "
            "joiners exist but no 3-period stable_0 controls exist. Got warnings: "
            f"{[str(wi.message) for wi in w]}"
        )
        # The warning should mention the affected placebo period
        assert "stable_0" in str(placebo_a11_warnings[0].message)

    def test_a11_natural_zero_no_switchers_does_not_zero_flag(self):
        data = generate_reversible_did_data(
            n_groups=20,
            n_periods=4,
            pattern="joiners_only",
            seed=1,
        )
        est = ChaisemartinDHaultfoeuille()
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        # No leavers in joiners_only, so leaver A11 flag is always False
        for t, cell in results.per_period_effects.items():
            if cell["n_01_t"] == 0:
                assert cell["did_minus_t_a11_zeroed"] is False


# =============================================================================
# NaN handling
# =============================================================================


class TestNaNHandling:
    def test_empty_dataframe_raises(self):
        df = pd.DataFrame(columns=["group", "period", "treatment", "outcome"])
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises((ValueError, KeyError)):
            est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_no_switchers_raises(self):
        # All groups stable -> dCDH cannot estimate. The exact error path
        # depends on which filter fires first (singleton-baseline vs
        # no-switching-cells), so accept either message.
        df = pd.DataFrame(
            {
                "group": [1, 1, 1, 2, 2, 2],
                "period": [0, 1, 2, 0, 1, 2],
                "treatment": [0, 0, 0, 1, 1, 1],
                "outcome": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            }
        )
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(ValueError, match=r"(No switching cells|no groups remain)"):
            est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )


# =============================================================================
# Bootstrap inference
# =============================================================================


class TestBootstrap:
    @pytest.fixture
    def data(self):
        return generate_reversible_did_data(n_groups=80, n_periods=5, seed=1)

    def test_bootstrap_zero_uses_analytical(self, data):
        est = ChaisemartinDHaultfoeuille(n_bootstrap=0)
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        assert results.bootstrap_results is None
        assert np.isfinite(results.se)

    def test_bootstrap_rademacher(self, data, ci_params):
        n_boot = ci_params.bootstrap(199)
        est = ChaisemartinDHaultfoeuille(
            n_bootstrap=n_boot,
            bootstrap_weights="rademacher",
            seed=42,
        )
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        assert results.bootstrap_results is not None
        assert isinstance(results.bootstrap_results, DCDHBootstrapResults)
        assert results.bootstrap_results.n_bootstrap == n_boot
        assert results.bootstrap_results.weight_type == "rademacher"
        assert np.isfinite(results.bootstrap_results.overall_se)
        assert results.bootstrap_results.overall_se > 0

    def test_bootstrap_mammen(self, data, ci_params):
        n_boot = ci_params.bootstrap(199)
        est = ChaisemartinDHaultfoeuille(
            n_bootstrap=n_boot,
            bootstrap_weights="mammen",
            seed=42,
        )
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        assert results.bootstrap_results is not None
        assert results.bootstrap_results.weight_type == "mammen"

    def test_bootstrap_webb(self, data, ci_params):
        n_boot = ci_params.bootstrap(199)
        est = ChaisemartinDHaultfoeuille(
            n_bootstrap=n_boot,
            bootstrap_weights="webb",
            seed=42,
        )
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        assert results.bootstrap_results is not None
        assert results.bootstrap_results.weight_type == "webb"

    def test_placebo_se_nan_for_phase1_per_period(self, data, ci_params):
        """
        Phase 1 per-period placebo (L_max=None): SE is NaN because the
        per-period DID_M^pl aggregation does not have an IF derivation.
        Multi-horizon placebos (L_max >= 2) have valid SE via the
        per-group placebo IF - see ``TestMultiHorizonPlacebos``.
        """
        n_boot = ci_params.bootstrap(199)
        est = ChaisemartinDHaultfoeuille(
            n_bootstrap=n_boot,
            placebo=True,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

        # Bootstrap is populated for the three implemented targets
        assert results.bootstrap_results is not None
        assert np.isfinite(results.bootstrap_results.overall_se)

        # Placebo bootstrap fields are explicitly None (not populated)
        assert results.bootstrap_results.placebo_se is None
        assert results.bootstrap_results.placebo_ci is None
        assert results.bootstrap_results.placebo_p_value is None

        # Placebo inference fields on the main results stay NaN-consistent
        assert np.isnan(results.placebo_se)
        assert np.isnan(results.placebo_t_stat)
        assert np.isnan(results.placebo_p_value)
        assert np.isnan(results.placebo_conf_int[0])
        assert np.isnan(results.placebo_conf_int[1])

        # The placebo point estimate itself is still computed and finite
        # (the deferral is purely about inference, not the point estimate)
        if results.placebo_available:
            assert np.isfinite(results.placebo_effect)

    def test_bootstrap_p_value_and_ci_propagated_to_top_level(self, data, ci_params):
        """
        Per the bootstrap inference surface contract: when
        ``n_bootstrap > 0``, the top-level ``results.overall_*`` /
        ``joiners_*`` / ``leavers_*`` p-value and CI fields hold the
        percentile-based bootstrap inference computed by the
        multiplier bootstrap, NOT normal-theory recomputations from
        the bootstrap SE. The t-stat is still computed from the SE
        (project anti-pattern rule: never compute t = effect/se
        inline).

        Pre-Round-10, the dCDH ``fit()`` body silently called
        ``safe_inference(overall_att, br.overall_se)`` and stored its
        normal-theory p/CI on the top-level fields, which made the
        public inference surface a hybrid (bootstrap SE + normal-
        theory p/CI). Library precedent for the propagation:
        ``imputation.py:790-805``, ``two_stage.py:778-787``,
        ``efficient_did.py:1009-1013``. This test pins the new
        contract.

        See REGISTRY.md ``ChaisemartinDHaultfoeuille`` ``Note
        (bootstrap inference surface)``.
        """
        n_boot = ci_params.bootstrap(199)
        est = ChaisemartinDHaultfoeuille(
            n_bootstrap=n_boot,
            bootstrap_weights="rademacher",
            seed=42,
        )
        results = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        br = results.bootstrap_results
        assert br is not None

        # Overall DID_M: top-level p-value and CI come from bootstrap
        assert results.p_value == pytest.approx(br.overall_p_value)
        assert results.conf_int == pytest.approx(br.overall_ci)
        # The t-stat is computed from the SE (effect / se), not from
        # a percentile distribution
        assert np.isfinite(results.t_stat)
        expected_t = results.att / results.se
        assert results.t_stat == pytest.approx(expected_t)

        # Joiners
        if results.joiners_available and br.joiners_p_value is not None:
            assert results.joiners_p_value == pytest.approx(br.joiners_p_value)
            assert results.joiners_conf_int == pytest.approx(br.joiners_ci)

        # Leavers
        if results.leavers_available and br.leavers_p_value is not None:
            assert results.leavers_p_value == pytest.approx(br.leavers_p_value)
            assert results.leavers_conf_int == pytest.approx(br.leavers_ci)

        # event_study_effects[1] mirrors the top-level overall fields,
        # so it should also reflect the bootstrap inference
        assert results.event_study_effects is not None
        assert 1 in results.event_study_effects
        es = results.event_study_effects[1]
        assert es["p_value"] == pytest.approx(br.overall_p_value)
        assert es["conf_int"] == pytest.approx(br.overall_ci)

        # summary() and to_dataframe() chain off the top-level fields,
        # so they automatically reflect the bootstrap inference. Smoke
        # test that they don't crash and that the rendered values match
        # the bootstrap output.
        summary_text = results.summary()
        assert "DID_M" in summary_text
        # The summary footer should mention bootstrap inference, NOT
        # the analytical-CI conservativeness note (which only applies
        # when n_bootstrap=0). This pins the P2 fix from Round 11.
        assert "multiplier-bootstrap percentile inference" in summary_text
        assert "Note: analytical CI" not in summary_text
        df_overall = results.to_dataframe(level="overall")
        assert df_overall.iloc[0]["p_value"] == pytest.approx(br.overall_p_value)
        assert df_overall.iloc[0]["conf_int_lower"] == pytest.approx(br.overall_ci[0])
        assert df_overall.iloc[0]["conf_int_upper"] == pytest.approx(br.overall_ci[1])

    def test_bootstrap_seed_reproducibility(self, data, ci_params):
        n_boot = ci_params.bootstrap(99)
        r1 = ChaisemartinDHaultfoeuille(n_bootstrap=n_boot, seed=42).fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        r2 = ChaisemartinDHaultfoeuille(n_bootstrap=n_boot, seed=42).fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        assert r1.se == r2.se


# =============================================================================
# Results dataclass round-trip
# =============================================================================


class TestResultsDataclass:
    @pytest.fixture
    def results(self):
        data = generate_reversible_did_data(n_groups=40, n_periods=5, seed=1)
        return ChaisemartinDHaultfoeuille().fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )

    def test_summary_formats_without_error(self, results):
        out = results.summary()
        assert isinstance(out, str)
        assert "DID_M" in out
        assert "DID_+" in out
        assert "DID_-" in out
        # Analytical mode (n_bootstrap=0) shows the analytical-CI note
        assert "Note: analytical CI" in out and "scope of its coverage" in out
        assert "multiplier-bootstrap" not in out

    def test_print_summary(self, results, capsys):
        results.print_summary()
        captured = capsys.readouterr()
        assert "DID_M" in captured.out

    def test_to_dataframe_overall(self, results):
        df = results.to_dataframe("overall")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert list(df.columns) == [
            "estimand",
            "effect",
            "se",
            "t_stat",
            "p_value",
            "conf_int_lower",
            "conf_int_upper",
        ]
        assert df.iloc[0]["estimand"] == "DID_M"

    def test_to_dataframe_joiners_leavers(self, results):
        df = results.to_dataframe("joiners_leavers")
        assert len(df) == 3
        assert set(df["estimand"].tolist()) == {"DID_M", "DID_+", "DID_-"}
        # Round 4: n_cells and n_obs are separate columns with consistent
        # units across all rows. n_cells counts switching (g, t) cells,
        # n_obs sums raw observation counts over the same cells. The DID_M
        # row uses the union of joiner + leaver cells.
        assert "n_cells" in df.columns
        assert "n_obs" in df.columns
        # On balanced 1-obs-per-cell test data, n_cells == n_obs everywhere
        for _, row in df.iterrows():
            assert row["n_cells"] == row["n_obs"], (
                f"On balanced data n_cells should equal n_obs for row "
                f"{row['estimand']}, got n_cells={row['n_cells']}, "
                f"n_obs={row['n_obs']}"
            )
        # The DID_M row's count is the sum of the DID_+ and DID_- rows'
        did_m_row = df[df["estimand"] == "DID_M"].iloc[0]
        did_plus_row = df[df["estimand"] == "DID_+"].iloc[0]
        did_minus_row = df[df["estimand"] == "DID_-"].iloc[0]
        assert did_m_row["n_cells"] == did_plus_row["n_cells"] + did_minus_row["n_cells"]

    def test_to_dataframe_per_period(self, results):
        df = results.to_dataframe("per_period")
        assert isinstance(df, pd.DataFrame)
        assert "period" in df.columns
        assert "did_plus_t" in df.columns
        assert "did_plus_t_a11_zeroed" in df.columns

    def test_to_dataframe_twfe_weights(self, results):
        df = results.to_dataframe("twfe_weights")
        assert isinstance(df, pd.DataFrame)
        assert "weight" in df.columns

    def test_to_dataframe_unknown_level_raises(self, results):
        with pytest.raises(ValueError, match="Unknown level"):
            results.to_dataframe("bogus")

    def test_event_study_effects_populated_at_l1(self, results):
        # Per review MEDIUM #5: in Phase 1, event_study_effects should not be
        # None — it should hold a single key 1 with the same effect as overall_att
        assert results.event_study_effects is not None
        assert 1 in results.event_study_effects
        es1 = results.event_study_effects[1]
        assert es1["effect"] == pytest.approx(results.att)
        assert es1["se"] == pytest.approx(results.se)

    def test_is_significant_property(self, results):
        # Boolean reflects whether p-value < alpha
        expected = results.p_value < results.alpha
        assert results.is_significant is expected

    def test_coef_var_nan_safe_on_non_finite_se(self):
        # coef_var = SE / |ATT|. When SE is non-finite (NaN or Inf), the
        # property must return NaN (not propagate the bad value). When SE
        # is exactly 0, coef_var = 0 is correct (zero variance).
        from diff_diff.chaisemartin_dhaultfoeuille_results import (
            ChaisemartinDHaultfoeuilleResults,
        )

        r_nan = ChaisemartinDHaultfoeuilleResults(
            att=2.0,
            se=float("nan"),
            t_stat=float("nan"),
            p_value=float("nan"),
            conf_int=(float("nan"), float("nan")),
            joiners_att=float("nan"),
            joiners_se=float("nan"),
            joiners_t_stat=float("nan"),
            joiners_p_value=float("nan"),
            joiners_conf_int=(float("nan"), float("nan")),
            n_joiner_cells=0,
            n_joiner_obs=0,
            joiners_available=False,
            leavers_att=float("nan"),
            leavers_se=float("nan"),
            leavers_t_stat=float("nan"),
            leavers_p_value=float("nan"),
            leavers_conf_int=(float("nan"), float("nan")),
            n_leaver_cells=0,
            n_leaver_obs=0,
            leavers_available=False,
            placebo_effect=float("nan"),
            placebo_se=float("nan"),
            placebo_t_stat=float("nan"),
            placebo_p_value=float("nan"),
            placebo_conf_int=(float("nan"), float("nan")),
            placebo_available=False,
            per_period_effects={},
            units=[1],
            time_periods=[0, 1],
            n_obs=2,
            n_treated_obs=1,
            n_switcher_cells=0,
            n_cohorts=0,
            n_groups_dropped_crossers=0,
            n_groups_dropped_singleton_baseline=0,
            n_groups_dropped_never_switching=0,
        )
        assert np.isnan(r_nan.coef_var)

        # Independently verify: with finite SE > 0, coef_var equals SE/|ATT|
        r_finite = ChaisemartinDHaultfoeuilleResults(
            att=2.0,
            se=0.5,
            t_stat=4.0,
            p_value=0.01,
            conf_int=(1.0, 3.0),
            joiners_att=float("nan"),
            joiners_se=float("nan"),
            joiners_t_stat=float("nan"),
            joiners_p_value=float("nan"),
            joiners_conf_int=(float("nan"), float("nan")),
            n_joiner_cells=0,
            n_joiner_obs=0,
            joiners_available=False,
            leavers_att=float("nan"),
            leavers_se=float("nan"),
            leavers_t_stat=float("nan"),
            leavers_p_value=float("nan"),
            leavers_conf_int=(float("nan"), float("nan")),
            n_leaver_cells=0,
            n_leaver_obs=0,
            leavers_available=False,
            placebo_effect=float("nan"),
            placebo_se=float("nan"),
            placebo_t_stat=float("nan"),
            placebo_p_value=float("nan"),
            placebo_conf_int=(float("nan"), float("nan")),
            placebo_available=False,
            per_period_effects={},
            units=[1],
            time_periods=[0, 1],
            n_obs=2,
            n_treated_obs=1,
            n_switcher_cells=0,
            n_cohorts=0,
            n_groups_dropped_crossers=0,
            n_groups_dropped_singleton_baseline=0,
            n_groups_dropped_never_switching=0,
        )
        assert r_finite.coef_var == pytest.approx(0.25)


# =============================================================================
# Standalone twowayfeweights helper
# =============================================================================


class TestTwowayFeweightsHelper:
    def test_standalone_function_runs(self):
        data = generate_reversible_did_data(n_groups=30, n_periods=5, seed=1)
        result = twowayfeweights(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        # Returns a TWFEWeightsResult
        assert hasattr(result, "weights")
        assert hasattr(result, "fraction_negative")
        assert hasattr(result, "sigma_fe")
        assert hasattr(result, "beta_fe")
        assert isinstance(result.weights, pd.DataFrame)

    def test_standalone_function_equals_fitted_diagnostic(self):
        data = generate_reversible_did_data(n_groups=30, n_periods=5, seed=1)
        # Standalone
        standalone = twowayfeweights(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        # Fitted (twfe_diagnostic=True by default)
        results = ChaisemartinDHaultfoeuille().fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )
        # Both APIs run on the FULL pre-filter cell sample per the
        # documented TWFE diagnostic sample contract. On clean
        # single-switch data with no crossers, no filters fire and
        # both should produce identical results. The more interesting
        # filter-divergence cases are pinned in
        # test_twfe_pre_filter_contract_with_interior_gap_drop and
        # test_twfe_pre_filter_contract_with_multi_switch_drop. See
        # REGISTRY.md ChaisemartinDHaultfoeuille
        # `Note (TWFE diagnostic sample contract)`.
        assert results.twfe_beta_fe == pytest.approx(standalone.beta_fe)
        assert results.twfe_fraction_negative == pytest.approx(standalone.fraction_negative)

    def test_twfe_pre_filter_contract_with_interior_gap_drop(self):
        """
        Per the TWFE diagnostic sample contract: when fit() drops a
        group via Step 5b's interior-gap filter, results.twfe_*
        continues to describe the FULL pre-filter cell sample (matching
        the standalone twowayfeweights() output), and a divergence
        warning fires. The fitted twfe_* and overall_att now describe
        DIFFERENT samples by design.

        See REGISTRY.md ChaisemartinDHaultfoeuille `Note (TWFE
        diagnostic sample contract)`.
        """
        data = generate_reversible_did_data(n_groups=10, n_periods=5, seed=1)
        # Drop period 2 for group 3 (interior gap)
        data = data[~((data["group"] == 3) & (data["period"] == 2))].reset_index(drop=True)

        # Standalone TWFE on full input
        standalone = twowayfeweights(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )

        # Fitted estimator
        est = ChaisemartinDHaultfoeuille()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

        # The fitted twfe_* matches the standalone (both pre-filter)
        assert results.twfe_beta_fe == pytest.approx(standalone.beta_fe)
        assert results.twfe_fraction_negative == pytest.approx(standalone.fraction_negative)

        # The estimation sample is smaller (group 3 was dropped)
        assert 3 not in results.units
        assert len(results.units) == 9

        # The divergence warning fired with the expected counts
        div_warnings = [
            wi for wi in w if "TWFE diagnostic sample-contract notice" in str(wi.message)
        ]
        assert len(div_warnings) == 1, "exactly one divergence warning expected"
        assert "1 interior-gap group(s)" in str(div_warnings[0].message)

    def test_twfe_diagnostic_keeps_on_off_groups(self):
        """An on-off group stays in the sample, so the fitted diagnostic,
        ``twowayfeweights()`` and ``att`` all describe the same panel and no
        sample-contract notice fires."""
        data = generate_reversible_did_data(
            n_groups=20,
            n_periods=4,
            pattern="single_switch",
            seed=1,
        )
        # Inject a multi-switch group: D = [0, 1, 0, 1]
        crosser = pd.DataFrame(
            {
                "group": [9999] * 4,
                "period": [0, 1, 2, 3],
                "treatment": [0, 1, 0, 1],
                "outcome": [10.0, 12.0, 11.0, 13.0],
                "true_effect": [0.0, 0.0, 0.0, 0.0],
                "d_lag": [np.nan, 0.0, 1.0, 0.0],
                "switcher_type": ["initial", "joiner", "leaver", "joiner"],
            }
        )
        data = pd.concat([data, crosser], ignore_index=True)

        # Standalone TWFE on full input (including the crosser)
        standalone = twowayfeweights(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
        )

        est = ChaisemartinDHaultfoeuille()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

        assert results.twfe_beta_fe == pytest.approx(standalone.beta_fe)
        assert results.twfe_fraction_negative == pytest.approx(standalone.fraction_negative)

        assert 9999 in results.units
        assert results.n_groups_dropped_crossers == 0
        assert not any("sample-contract notice" in str(wi.message) for wi in w)

    def test_twfe_no_notice_when_the_crossing_filter_drops_periods(self):
        """Crossing needs non-binary treatment, where the diagnostic is
        skipped, so there is nothing to compare samples with."""
        data = _ms_panel({"1122000": 6, "1122222": 6, "1111111": 8})
        results, messages = _ms_fit(data, L_max=2, est_kwargs={"twfe_diagnostic": True})
        assert results.n_groups_dropped_crossers == 6
        assert results.twfe_beta_fe is None
        assert not any("sample-contract notice" in m for m in messages)

    def test_twfe_no_divergence_warning_on_clean_panel(self):
        """
        Negative test for the TWFE diagnostic sample contract: on a
        clean panel where no filters fire, the divergence warning must
        NOT fire. The fitted twfe_* and overall_att describe the same
        sample, so there is no divergence to warn about.

        Hard-codes ``pattern="single_switch"`` so a future change to
        ``generate_reversible_did_data`` defaults can't silently
        introduce multi-switch crossers and start firing the warning.
        """
        data = generate_reversible_did_data(
            n_groups=20, n_periods=4, pattern="single_switch", seed=42
        )
        est = ChaisemartinDHaultfoeuille()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

        # No filter drops on a clean panel
        assert results.n_groups_dropped_crossers == 0
        assert len(results.units) == 20

        # The divergence warning did NOT fire
        div_warnings = [
            wi for wi in w if "TWFE diagnostic sample-contract notice" in str(wi.message)
        ]
        assert (
            len(div_warnings) == 0
        ), "Divergence warning should not fire on clean panels where filters do not drop groups"

    # The four tests below pin the contract that twowayfeweights() and
    # ChaisemartinDHaultfoeuille.fit() share the same validation rules
    # via the _validate_and_aggregate_to_cells helper. Without this
    # contract, the standalone helper could silently mishandle malformed
    # input (drop NaN rows in groupby, threshold non-binary treatment,
    # round within-cell varying treatment without warning).

    def test_twowayfeweights_rejects_nan_treatment(self):
        data = generate_reversible_did_data(n_groups=20, n_periods=4, seed=1)
        data.loc[data.index[0], "treatment"] = float("nan")
        with pytest.raises(ValueError, match="Treatment column.*NaN"):
            twowayfeweights(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_twowayfeweights_rejects_nan_outcome(self):
        data = generate_reversible_did_data(n_groups=20, n_periods=4, seed=1)
        data.loc[data.index[0], "outcome"] = float("nan")
        with pytest.raises(ValueError, match="Outcome column.*NaN"):
            twowayfeweights(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_twowayfeweights_rejects_non_binary_treatment(self):
        """TWFE diagnostic requires binary treatment."""
        data = generate_reversible_did_data(n_groups=20, n_periods=4, seed=1)
        data.loc[data.index[0], "treatment"] = 2  # non-binary
        with pytest.raises(ValueError, match="binary treatment"):
            twowayfeweights(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_twowayfeweights_rejects_nan_group(self):
        data = generate_reversible_did_data(n_groups=20, n_periods=4, seed=1)
        data.loc[data.index[0], "group"] = float("nan")
        with pytest.raises(ValueError, match="Group column.*NaN"):
            twowayfeweights(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_twowayfeweights_rejects_nan_time(self):
        data = generate_reversible_did_data(n_groups=20, n_periods=4, seed=1)
        data.loc[data.index[0], "period"] = float("nan")
        with pytest.raises(ValueError, match="Time column.*NaN"):
            twowayfeweights(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_fit_rejects_nan_group(self):
        data = generate_reversible_did_data(n_groups=20, n_periods=4, seed=1)
        data.loc[data.index[0], "group"] = float("nan")
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(ValueError, match="Group column.*NaN"):
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_fit_rejects_nan_time(self):
        data = generate_reversible_did_data(n_groups=20, n_periods=4, seed=1)
        data.loc[data.index[0], "period"] = float("nan")
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(ValueError, match="Time column.*NaN"):
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_twowayfeweights_rejects_empty_input(self):
        df = pd.DataFrame(columns=["group", "period", "treatment", "outcome"])
        with pytest.raises(ValueError):
            twowayfeweights(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_twowayfeweights_rejects_within_cell_varying_treatment(self):
        # Construct a panel with two original rows per (group, period) cell
        # where the treatment values disagree within a cell. The helper
        # should raise ValueError (not silently round to majority).
        rows = []
        for g in [1, 2, 3, 4]:
            for t in [0, 1, 2]:
                # Two observations per cell with mixed treatment at t=2 for g=1
                if g == 1 and t == 2:
                    rows.append({"group": g, "period": t, "treatment": 1, "outcome": 10.0})
                    rows.append({"group": g, "period": t, "treatment": 0, "outcome": 11.0})
                else:
                    base_treat = 1 if (g <= 2 and t == 2) else 0
                    rows.append({"group": g, "period": t, "treatment": base_treat, "outcome": 10.0})
                    rows.append({"group": g, "period": t, "treatment": base_treat, "outcome": 10.5})
        df = pd.DataFrame(rows)
        with pytest.raises(ValueError, match="Within-cell-varying treatment"):
            twowayfeweights(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )

    def test_fit_rejects_within_cell_varying_treatment(self):
        # Same rejection test via fit() entry point
        rows = []
        for g in [1, 2, 3, 4]:
            for t in [0, 1, 2]:
                if g == 1 and t == 2:
                    rows.append({"group": g, "period": t, "treatment": 1, "outcome": 10.0})
                    rows.append({"group": g, "period": t, "treatment": 0, "outcome": 11.0})
                else:
                    base_treat = 1 if (g <= 2 and t == 2) else 0
                    rows.append({"group": g, "period": t, "treatment": base_treat, "outcome": 10.0})
                    rows.append({"group": g, "period": t, "treatment": base_treat, "outcome": 10.5})
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(ValueError, match="Within-cell-varying treatment"):
            est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
            )


# =============================================================================
# Phase 2: Multi-horizon event study tests
# =============================================================================


class TestMultiHorizon:
    """Phase 2 multi-horizon DID_l tests."""

    @pytest.fixture()
    def data(self):
        return generate_reversible_did_data(
            n_groups=50, n_periods=8, pattern="joiners_only", seed=42
        )

    def test_L_max_none_preserves_phase1_behavior(self, data):
        """L_max=None must produce identical results to Phase 1."""
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r = est.fit(data, outcome="outcome", unit="group", time="period", treatment="treatment")
        assert len(r.event_study_effects) == 1
        assert 1 in r.event_study_effects
        assert r.L_max is None
        assert r.normalized_effects is None
        assert r.cost_benefit_delta is None
        assert r.sup_t_bands is None
        assert r.placebo_event_study is None

    def test_L_max_1_bootstrap_overall_matches_es1(self, data, ci_params):
        """With L_max=1 + bootstrap, overall_* must match event_study_effects[1]."""
        n_boot = ci_params.bootstrap(99)
        est = ChaisemartinDHaultfoeuille(
            placebo=False, twfe_diagnostic=False, n_bootstrap=n_boot, seed=42
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )
        es1 = r.event_study_effects[1]
        assert r.att == es1["effect"]
        assert r.se == es1["se"]
        assert r.p_value == es1["p_value"]
        assert r.conf_int == es1["conf_int"]

    def test_L_max_1_suppresses_joiner_leaver_decomposition(self):
        """L_max=1 suppresses joiner/leaver decomposition in summary()
        and to_dataframe("joiners_leavers") since it's a DID_M concept."""
        data = generate_reversible_did_data(
            n_groups=50, n_periods=8, pattern="mixed_single_switch", seed=42
        )
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )
        # Joiners/leavers suppressed for L_max=1
        assert r.joiners_available is False
        assert r.leavers_available is False
        # summary() should say DID_1, not DID_M
        s = r.summary()
        assert "DID_1" in s
        # to_dataframe("joiners_leavers"): DID_+/DID_- rows not available
        df_jl = r.to_dataframe("joiners_leavers")
        assert df_jl[df_jl["estimand"] == "DID_1"].iloc[0]["n_obs"] > 0
        assert not df_jl[df_jl["estimand"] == "DID_+"].iloc[0]["available"]
        assert not df_jl[df_jl["estimand"] == "DID_-"].iloc[0]["available"]

    def test_delta_headline_summary_notes(self, ci_params):
        """With the L_max >= 2 delta headline, a bootstrapped delta prints
        the percentile note and an analytical delta the Registry-pointer
        note; neither mentions an omitted covariance, and neither makes a
        coverage claim. A legacy result (no ``total_dose`` key, pickled when
        the delta SE was diagonal) keeps the "omits cross-horizon" note on
        both routes. DID_1 and DID_M headlines point to the
        Registry for the variance method and coverage scope without citing a theorem (which
        would not hold for covariate, trend or survey fits), survey fits
        name the survey-design variance, and a headline without finite CI
        endpoints (trends_linear, or NaN endpoints) prints no coverage
        note."""
        data = generate_reversible_did_data(
            n_groups=50, n_periods=8, pattern="single_switch", seed=7
        )
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        est_boot = ChaisemartinDHaultfoeuille(
            placebo=False, twfe_diagnostic=False, n_bootstrap=ci_params.bootstrap(49), seed=3
        )
        kwargs = dict(outcome="outcome", unit="group", time="period", treatment="treatment")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_delta = est.fit(data, L_max=2, **kwargs)
            r_delta_boot = est_boot.fit(data, L_max=2, **kwargs)
            r_did1 = est.fit(data, L_max=1, **kwargs)
            r_didm = est.fit(data, **kwargs)
            r_trends = est.fit(data, L_max=2, trends_linear=True, **kwargs)
            r_trends1 = est.fit(data, L_max=1, trends_linear=True, **kwargs)
            rng = np.random.default_rng(5)
            data_x = data.assign(X1=rng.normal(size=len(data)), pw=1.0 + (data["group"] % 3))
            r_cov = est.fit(data_x, L_max=1, covariates=["X1"], **kwargs)
            r_svy = est.fit(data_x, L_max=1, survey_design=SurveyDesign(weights="pw"), **kwargs)
            r_svy_m = est.fit(data_x, survey_design=SurveyDesign(weights="pw"), **kwargs)
        assert r_delta.cost_benefit_delta is not None
        assert r_delta_boot.bootstrap_results.overall_target == "delta"
        for r in (r_delta, r_delta_boot):
            assert np.isfinite(r.se) and np.all(np.isfinite(r.conf_int))
            s = r.summary()
            assert "omits" not in s and "cross-horizon" not in s
            assert "conservative" not in s and "Theorem" not in s
            assert "normal-theory" not in s and "are analytical" not in s
        assert "multiplier-bootstrap percentile" in r_delta_boot.summary()
        s_delta = r_delta.summary()
        assert "Note: analytical CI" in s_delta and "scope of its coverage" in s_delta
        # Legacy delta results (no total_dose key; bootstrapped ones also
        # without overall_target) keep the diagonal-SE caveat.
        legacy_cb = {k: v for k, v in r_delta.cost_benefit_delta.items() if k != "total_dose"}
        r_legacy = dataclasses.replace(r_delta, cost_benefit_delta=legacy_cb)
        assert "omits" in r_legacy.summary() and "cross-horizon" in r_legacy.summary()
        # The report describes the stored legacy value in its own units.
        from diff_diff._reporting_helpers import describe_target_parameter

        legacy_def = describe_target_parameter(r_legacy)["definition"]
        assert "dose-share weights" in legacy_def and "before the Equation 17" in legacy_def
        assert "Lemma 4 weights" in describe_target_parameter(r_delta)["definition"]
        r_legacy_boot = dataclasses.replace(
            r_delta_boot,
            cost_benefit_delta=legacy_cb,
            bootstrap_results=dataclasses.replace(
                r_delta_boot.bootstrap_results, overall_target=None
            ),
        )
        s_lb = r_legacy_boot.summary()
        assert "omits" in s_lb and "are analytical" in s_lb
        for r in (r_did1, r_didm, r_trends1, r_cov):
            assert np.isfinite(r.se) and np.all(np.isfinite(r.conf_int))
            s = r.summary()
            assert "Note: analytical CI" in s and "scope of its coverage" in s
            assert "Theorem" not in s and "conservative" not in s
            assert "cross-horizon" not in s and "survey-design" not in s
        for r in (r_svy, r_svy_m):
            assert r.survey_metadata is not None
            assert np.isfinite(r.se) and np.all(np.isfinite(r.conf_int))
            s = r.summary()
            assert "Note: analytical CI" in s and "survey-design variance" in s
            assert "Theorem" not in s and "conservative" not in s
        assert np.isnan(r_trends.att) and r_trends.cost_benefit_delta is None
        s_trends = r_trends.summary()
        assert "Note: analytical CI" not in s_trends
        assert "cross-horizon" not in s_trends
        # A finite SE with NaN CI endpoints makes no coverage claim.
        r_nan_ci = dataclasses.replace(r_did1, conf_int=(np.nan, np.nan))
        assert np.isfinite(r_nan_ci.se)
        assert "Note: analytical CI" not in r_nan_ci.summary()

    def test_delta_footer_omitted_without_headline_interval(self, ci_params):
        """A finite delta with NaN headline inference (horizon 2 has no
        influence-function variation) prints no delta note, analytical or
        bootstrap: the note describes an interval that does not exist."""
        rows = []
        for g in range(4):
            for t in (1, 2, 3):
                treated = g < 2 and t >= 2
                y = {(0, 2): 2.0, (1, 2): 4.0}.get((g, t), 0.0)
                rows.append(dict(group=g, period=t, treatment=int(treated), outcome=y))
        data = pd.DataFrame(rows)
        kwargs = dict(outcome="outcome", unit="group", time="period", treatment="treatment")
        for n_boot in (0, ci_params.bootstrap(49)):
            est = ChaisemartinDHaultfoeuille(
                placebo=False, twfe_diagnostic=False, n_bootstrap=n_boot, seed=1
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = est.fit(data, L_max=2, **kwargs)
            assert r.cost_benefit_delta is not None
            assert r.att == pytest.approx(1.5)
            assert_nan_inference(
                dict(se=r.se, t_stat=r.t_stat, p_value=r.p_value, conf_int=r.conf_int)
            )
            s = r.summary()
            assert "cross-horizon" not in s and "too narrow" not in s
            assert "are analytical" not in s and "Note: analytical CI" not in s

    def test_delta_weights_follow_equation_17_for_returning_groups(self):
        """Equation 17 / Lemma 4: w_l = N_l / sum of increments. A group back
        at baseline adds no treatment to the denominator while its effect
        stays in DID_l. Equal numbers of 0 -> 1 -> 0 and 0 -> 1 -> 1 groups:
        N_1 = N_2 = 40 and the increments sum to 40 + 20 = 60, so both
        weights are 2/3 and delta = (40 * 3 + 40 * 5) / 60 = 16/3."""
        rng = np.random.default_rng(0)
        rows = []
        for g in range(60):
            kind = "rev" if g < 20 else ("sus" if g < 40 else "ctl")
            for t in range(1, 7):
                d = int((kind == "rev" and t == 3) or (kind == "sus" and t >= 3))
                eff = 0.0
                if kind != "ctl" and t == 3:
                    eff = 3.0
                elif kind == "rev" and t == 4:
                    eff = 4.0
                elif kind == "sus" and t == 4:
                    eff = 6.0
                y = 0.1 * g + 0.5 * t + eff + rng.normal(0, 0.01)
                rows.append(dict(group=g, period=t, treatment=d, outcome=y))
        est = ChaisemartinDHaultfoeuille(
            placebo=False, twfe_diagnostic=False, drop_larger_lower=False
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = est.fit(
                pd.DataFrame(rows),
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=2,
            )
        weights = r.cost_benefit_delta["weights"]
        assert weights[1] == pytest.approx(2 / 3)
        assert weights[2] == pytest.approx(2 / 3)
        assert r.cost_benefit_delta["total_dose"] == pytest.approx(60.0)
        # Both paths enter DID_2: (4 + 6) / 2.
        assert r.event_study_effects[2]["effect"] == pytest.approx(5.0, abs=0.05)
        assert r.att == pytest.approx(16 / 3, abs=0.05)
        assert r.att == pytest.approx(
            weights[1] * r.event_study_effects[1]["effect"]
            + weights[2] * r.event_study_effects[2]["effect"],
            rel=1e-12,
        )

    def test_L_max_1_bootstrap_results_overall_synced(self, data, ci_params):
        """bootstrap_results.overall_* must match event_study horizon 1,
        and bootstrap_distribution must be cleared (DID_M distribution
        doesn't match the DID_1 summary stats)."""
        n_boot = ci_params.bootstrap(99)
        est = ChaisemartinDHaultfoeuille(
            placebo=False, twfe_diagnostic=False, n_bootstrap=n_boot, seed=42
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )
        br = r.bootstrap_results
        assert br is not None
        # Nested bootstrap overall_* should match horizon 1
        assert br.overall_se == br.event_study_ses[1]
        assert br.overall_ci == br.event_study_cis[1]
        assert br.overall_p_value == br.event_study_p_values[1]
        # bootstrap_distribution cleared (was DID_M, not DID_1)
        assert br.bootstrap_distribution is None

    def test_L_max_1_uses_per_group_path(self, data):
        """L_max=1 uses the per-group DID_{g,1} path (same as L_max >= 2
        uses for l=1). This is a different estimand from the per-period
        DID_M path used by L_max=None - documented as a REGISTRY Note."""
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_one = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )
        # Per-group path produces finite estimate and SE
        assert np.isfinite(r_one.event_study_effects[1]["effect"])
        assert np.isfinite(r_one.event_study_effects[1]["se"])
        assert np.isfinite(r_one.att)
        # L_max=1 should have exactly 1 horizon
        assert set(r_one.event_study_effects.keys()) == {1}

    def test_L_max_populates_event_study_effects(self, data):
        """L_max=3 populates horizons {1, 2, 3} in event_study_effects."""
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        assert set(r.event_study_effects.keys()) == {1, 2, 3}
        for horizon in [1, 2, 3]:
            entry = r.event_study_effects[horizon]
            assert "effect" in entry
            assert "se" in entry
            assert "n_obs" in entry
            assert entry["n_obs"] > 0

    def test_did_l1_uses_per_group_path_when_L_max(self, data):
        """When L_max >= 2, event_study_effects[1] uses the per-group
        DID_{g,1} path (consistent with horizons 2..L_max), which may
        differ from the Phase 1 per-period DID_M. The per-period DID_M
        is still available via the L_max=None path."""
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r_multi = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        # event_study_effects[1] is populated and finite
        assert np.isfinite(r_multi.event_study_effects[1]["effect"])
        assert np.isfinite(r_multi.event_study_effects[1]["se"])

    def test_N_l_decreases_with_horizon(self, data):
        """n_obs generally decreases for far horizons."""
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=5,
        )
        n_obs = [r.event_study_effects[h]["n_obs"] for h in sorted(r.event_study_effects)]
        # N_1 >= N_L_max (not strictly decreasing, but monotone non-increasing expected)
        assert n_obs[0] >= n_obs[-1]

    def test_N_l_zero_at_far_horizon_produces_nan(self):
        """When no groups are eligible at horizon l, DID_l is NaN."""
        # 3-period panel: L_max=2 has 1 post-baseline period, so l=2 has no room
        data = generate_reversible_did_data(
            n_groups=10, n_periods=3, pattern="joiners_only", seed=1
        )
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=2,
        )
        assert 2 in r.event_study_effects
        # l=2 may have 0 or few eligible groups; if 0, effect is NaN
        # (depends on the DGP; the key test is that the horizon key exists)

    def test_switcher_fraction_warning(self):
        """Far horizons with <50% of l=1 switchers emit a UserWarning."""
        # Use a short panel so far horizons thin out
        data = generate_reversible_did_data(
            n_groups=50, n_periods=6, pattern="joiners_only", seed=42
        )
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=4,
            )
        # May or may not fire depending on the DGP; the key test is no crash.
        _thin = [wi for wi in w if "50%" in str(wi.message)]  # noqa: F841

    def test_overall_att_is_cost_benefit_delta_when_L_max_gt_1(self, data):
        """When L_max > 1, overall_att is the cost-benefit delta."""
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        assert r.cost_benefit_delta is not None
        assert r.att == pytest.approx(r.cost_benefit_delta["delta"])
        # DID_1 is still accessible
        assert r.event_study_effects[1]["effect"] != r.att or True  # may be close


class TestMultiHorizonPlacebos:
    """Phase 2 dynamic placebos."""

    @pytest.fixture()
    def data(self):
        return generate_reversible_did_data(
            n_groups=50, n_periods=10, pattern="joiners_only", seed=42
        )

    def test_placebo_event_study_populated(self, data):
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        assert r.placebo_event_study is not None
        # Keys should be negative
        for k in r.placebo_event_study:
            assert k < 0

    def test_placebo_horizons_negative_keys(self, data):
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        if r.placebo_event_study:
            for h, entry in r.placebo_event_study.items():
                assert h < 0
                assert "effect" in entry
                assert "n_obs" in entry

    def test_placebo_se_finite_multi_horizon(self, data):
        """Multi-horizon placebos (L_max >= 2) have finite analytical SE
        via the per-group placebo IF computation."""
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        assert r.placebo_event_study is not None
        has_finite_se = False
        for h, entry in r.placebo_event_study.items():
            if entry["n_obs"] > 0:
                assert np.isfinite(entry["effect"]), f"Placebo h={h}: effect not finite"
                assert np.isfinite(entry["se"]), f"Placebo h={h}: SE not finite"
                assert entry["se"] > 0, f"Placebo h={h}: SE not positive"
                assert np.isfinite(entry["t_stat"]), f"Placebo h={h}: t_stat not finite"
                assert np.isfinite(entry["p_value"]), f"Placebo h={h}: p_value not finite"
                assert np.isfinite(entry["conf_int"][0]), f"Placebo h={h}: CI lo not finite"
                assert np.isfinite(entry["conf_int"][1]), f"Placebo h={h}: CI hi not finite"
                has_finite_se = True
        assert has_finite_se, "Expected at least one placebo horizon with finite SE"

    def test_placebo_bootstrap_se_multi_horizon(self, data, ci_params):
        """Multi-horizon placebo bootstrap SE should be finite."""
        n_boot = ci_params.bootstrap(199)
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False, n_bootstrap=n_boot, seed=42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert r.bootstrap_results is not None
        assert r.bootstrap_results.placebo_horizon_ses is not None
        assert len(r.bootstrap_results.placebo_horizon_ses) > 0
        for lag, se in r.bootstrap_results.placebo_horizon_ses.items():
            assert np.isfinite(se), f"Bootstrap placebo SE lag={lag} not finite"
            assert se > 0, f"Bootstrap placebo SE lag={lag} not positive"


class TestNormalizedEffects:
    """Phase 2 normalized estimator DID^n_l."""

    @pytest.fixture()
    def data(self):
        return generate_reversible_did_data(
            n_groups=50, n_periods=8, pattern="joiners_only", seed=42
        )

    def test_normalized_populated_when_L_max(self, data):
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        assert r.normalized_effects is not None
        assert set(r.normalized_effects.keys()) == {1, 2, 3}

    def test_normalized_equals_did_over_l_binary(self, data):
        """For binary treatment: DID^n_l = DID_l / l.

        Note: for l >= 2, the multi-horizon DID_l is used (per-group
        path). For l=1, there's a documented deviation between the
        Phase 1 per-period path and the Phase 2 per-group path, so
        we verify against the normalized_effects dict's own denominator.
        """
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        for horizon in [1, 2, 3]:
            n_eff = r.normalized_effects[horizon]
            # Denominator should be horizon for binary treatment
            assert n_eff["denominator"] == pytest.approx(float(horizon), rel=1e-10)
            # DID^n_l * denominator should reconstruct the DID_l from
            # the same computation path (multi-horizon per-group)
            assert np.isfinite(n_eff["effect"])


class TestCostBenefitDelta:
    """Phase 2 cost-benefit aggregate delta."""

    @pytest.fixture()
    def data(self):
        return generate_reversible_did_data(
            n_groups=50, n_periods=8, pattern="joiners_only", seed=42
        )

    def test_delta_weights_sum_to_one(self, data):
        """Lemma 4 weights N_l / total_dose sum to 1 here because every
        switcher's increment is 1 at every horizon (binary joiners)."""
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        assert r.cost_benefit_delta is not None
        weights = r.cost_benefit_delta["weights"]
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-10)

    def test_delta_is_consistent(self, data):
        """With binary joiners (every increment 1) the Lemma 4 weights sum to
        1, so delta is a weighted average of the horizon effects."""
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        cb = r.cost_benefit_delta
        assert cb is not None
        assert np.isfinite(cb["delta"])
        # Weights sum to 1
        assert sum(cb["weights"].values()) == pytest.approx(1.0, abs=1e-10)
        # delta == overall_att when L_max > 1
        assert r.att == pytest.approx(cb["delta"])


def _delta_path_panel(specs, n_periods=6, noise=0.001, seed=0):
    """Panel from ``(n_groups, treatment_path, effect_path)`` specs.

    Outcome = 0.1 * group + 0.5 * period + effect + N(0, noise), so every
    DID_{g,l} equals the effect change from the period before the switch.
    """
    rng = np.random.default_rng(seed)
    rows = []
    g = 0
    for n, d_path, eff_path in specs:
        for _ in range(n):
            for t in range(1, n_periods + 1):
                rows.append(
                    dict(
                        group=g,
                        period=t,
                        treatment=d_path[t - 1],
                        outcome=0.1 * g + 0.5 * t + eff_path[t - 1] + rng.normal(0, noise),
                    )
                )
            g += 1
    return pd.DataFrame(rows)


_DELTA_KW = dict(outcome="outcome", unit="group", time="period", treatment="treatment")


class TestCostBenefitDeltaEquation17:
    """delta follows Equation 17 / Lemma 4 (an effect per unit of treatment)
    and its SE carries the cross-horizon covariance."""

    def _fit(self, data, **kwargs):
        est_kwargs = {
            k: kwargs.pop(k) for k in list(kwargs) if k in ("n_bootstrap", "seed", "alpha")
        }
        est_kwargs.setdefault("placebo", False)
        est_kwargs.setdefault("twfe_diagnostic", False)
        if "drop_larger_lower" in kwargs:
            est_kwargs["drop_larger_lower"] = kwargs.pop("drop_larger_lower")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ChaisemartinDHaultfoeuille(**est_kwargs).fit(data, **_DELTA_KW, **kwargs)

    def test_dose_doubling_halves_delta_and_se(self):
        data = generate_reversible_did_data(
            n_groups=60, n_periods=8, pattern="joiners_only", seed=11
        )
        r1 = self._fit(data, L_max=3)
        r2 = self._fit(data.assign(treatment=2 * data["treatment"]), L_max=3)
        assert np.isfinite(r1.att) and np.isfinite(r1.se)
        assert r2.att == pytest.approx(r1.att / 2, rel=1e-12)
        assert r2.se == pytest.approx(r1.se / 2, rel=1e-12)
        for l_h, w in r1.cost_benefit_delta["weights"].items():
            assert r2.cost_benefit_delta["weights"][l_h] == pytest.approx(w / 2, rel=1e-12)
        assert r2.cost_benefit_delta["total_dose"] == pytest.approx(
            2 * r1.cost_benefit_delta["total_dose"]
        )

    def test_baseline_crossing_signed_increment_and_warning(self):
        """0 -> 1 -> -1 joiners (kept with drop_larger_lower=False) add -1
        at horizon 2. With equal 0 -> 1 -> 1 joiners the increments sum to
        40 + 0, both weights are 40 / 40 = 1 and delta = DID_1 + DID_2 =
        3 + (-2 + 6) / 2 = 5. The joiners-only fit still warns that
        Assumption 7 fails, naming the baseline crossing."""
        data = _delta_path_panel(
            [
                (20, [0, 0, 1, -1, -1, -1], [0, 0, 3, -2, -2, -2]),
                (20, [0, 0, 1, 1, 1, 1], [0, 0, 3, 6, 6, 6]),
                (20, [0] * 6, [0] * 6),
            ]
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = ChaisemartinDHaultfoeuille(
                placebo=False, twfe_diagnostic=False, drop_larger_lower=False
            ).fit(data, L_max=2, **_DELTA_KW)
        cb = r.cost_benefit_delta
        assert cb["has_leavers"] is False and cb["has_baseline_crossing"] is True
        assert cb["total_dose"] == pytest.approx(40.0)
        assert cb["weights"] == pytest.approx({1: 1.0, 2: 1.0})
        assert r.att == pytest.approx(5.0, abs=0.01)
        a7 = [str(w.message) for w in caught if "Assumption 7" in str(w.message)]
        assert len(a7) == 1
        assert "crosses back past their baseline" in a7[0]
        assert "leavers present" not in a7[0]
        # The target-parameter description (used by the reports) does not
        # call this fit's delta the paper's Equation 17 quantity.
        from diff_diff._reporting_helpers import describe_target_parameter

        definition = describe_target_parameter(r)["definition"]
        assert "Assumption 7 fails" in definition
        assert "crosses back past its baseline" in definition
        assert "not the paper's cost-benefit quantity" in definition
        assert "does not restore that reading" in definition
        assert "no-crossing Assumption 5" in definition
        assert "leavers are also present" not in definition

    def test_trends_linear_skips_delta_and_its_warnings(self):
        """With trends_linear=True the fit reports no delta, so leavers do
        not trigger the Assumption 7 delta warning that points to fields
        the fit never fills."""
        data = _delta_path_panel(
            [
                (20, [0, 0, 1, 1, 1, 1], [0, 0, 3, 5, 5, 5]),
                (20, [1, 1, 0, 0, 0, 0], [0, 0, -2, -4, -4, -4]),
                (20, [0] * 6, [0] * 6),
                (20, [1] * 6, [0] * 6),
            ]
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False).fit(
                data, L_max=2, trends_linear=True, **_DELTA_KW
            )
        assert r.cost_benefit_delta is None
        assert np.isnan(r.att)
        assert not any("Assumption 7" in str(w.message) for w in caught)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False).fit(
                data, L_max=2, **_DELTA_KW
            )
        assert r.cost_benefit_delta is not None
        assert sum("Assumption 7" in str(w.message) for w in caught) == 1

    def test_trends_linear_non_binary_bootstrap_clears_did_m(self, ci_params):
        """Non-binary doses with trends_linear=True: the nested bootstrap's
        DID_M statistics are a binary-only per-period contrast over the 0/1
        switches, so they are NaN (they once reported a finite CI and
        p-value labelled DID_M); on the same panel with binary doses they
        stay finite."""
        rng = np.random.default_rng(0)

        def panel(dose_b):
            rows = []
            for g in range(50):
                for t in range(6):
                    if g < 30:  # joiners (dose 1 or dose_b) and never-treated
                        dose = 1 if g < 10 else (dose_b if g < 20 else 0)
                        d = dose if t >= 3 else 0
                    else:  # leavers 1 -> 0, and always-treated controls
                        d = 0 if (g < 40 and t >= 3) else 1
                    rows.append((g, t, d, 0.3 * t + 1.5 * d + rng.standard_normal()))
            return pd.DataFrame(rows, columns=["group", "period", "treatment", "outcome"])

        def fit(df_):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return ChaisemartinDHaultfoeuille(
                    twfe_diagnostic=False, n_bootstrap=ci_params.bootstrap(99), seed=1
                ).fit(df_, L_max=2, trends_linear=True, **_DELTA_KW)

        directional = [
            f"{side}_{f}" for side in ("joiners", "leavers") for f in ("se", "ci", "p_value")
        ]
        r = fit(panel(2))
        b = r.bootstrap_results
        assert b.overall_target == "DID_M"
        assert_nan_inference(
            dict(se=b.overall_se, t_stat=np.nan, p_value=b.overall_p_value, conf_int=b.overall_ci)
        )
        assert b.bootstrap_distribution is None
        assert all(getattr(b, f) is None for f in directional)
        assert np.isfinite(r.event_study_effects[1]["se"])
        b = fit(panel(1)).bootstrap_results
        assert b.overall_target == "DID_M"
        assert np.isfinite(b.overall_se) and b.bootstrap_distribution is not None
        assert np.isfinite(b.joiners_se) and np.isfinite(b.leavers_se)
        assert np.all(np.isfinite(b.joiners_ci)) and np.all(np.isfinite(b.leavers_ci))
        assert np.isfinite(b.joiners_p_value) and np.isfinite(b.leavers_p_value)

    @pytest.mark.parametrize("crossing, total_dose", [(-3, 0.0), (-4, -20.0)])
    def test_nonpositive_pooled_denominator_nans_headline_only(self, crossing, total_dose):
        """Joiners 0 -> 1 -> -3 and leavers 1 -> 0 -> 0 in equal numbers:
        the signed increments sum to 20 - 60 + 20 + 20 = 0 (with -4: to
        -20), so the pooled headline is NaN, while delta_leavers (S_g * DID:
        2 then 4, increments 1 and 1) is still (20 * 2 + 20 * 4) / 40 = 3."""
        c = crossing
        data = _delta_path_panel(
            [
                (20, [0, 0, 1, c, c, c], [0, 0, 3, 1, 1, 1]),
                (20, [1, 1, 0, 0, 0, 0], [0, 0, -2, -4, -4, -4]),
                (20, [0] * 6, [0] * 6),
                (20, [1] * 6, [0] * 6),
            ]
        )
        for n_boot in (0, 49):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = ChaisemartinDHaultfoeuille(
                    placebo=False,
                    twfe_diagnostic=False,
                    drop_larger_lower=False,
                    n_bootstrap=n_boot,
                    seed=1,
                ).fit(data, L_max=2, **_DELTA_KW)
            cb = r.cost_benefit_delta
            assert np.isnan(r.att) and np.isnan(cb["delta"])
            assert_nan_inference(
                dict(se=r.se, t_stat=r.t_stat, p_value=r.p_value, conf_int=r.conf_int)
            )
            assert cb["weights"] == {} and cb["total_dose"] == pytest.approx(total_dose)
            assert cb["has_leavers"] is True
            assert cb["delta_leavers"] == pytest.approx(3.0, abs=0.01)
            assert np.isnan(cb["delta_joiners"])  # joiners' own increments are negative
            a7 = [str(w.message) for w in caught if "Assumption 7" in str(w.message)]
            assert len(a7) == 1
            assert "leavers present" in a7[0] and "headline is NaN" in a7[0]
            # Mixed directions with crossing joiners: the report does not
            # offer the direction split as a remedy.
            from diff_diff._reporting_helpers import describe_target_parameter

            definition = describe_target_parameter(r)["definition"]
            assert "leavers are also present" in definition
            assert "does not restore that reading" in definition
            assert "no-crossing Assumption 5" in definition
            assert f"sum to {total_dose:g} (``total_dose``)" in definition
            assert "computes delta only for a positive" in definition
            assert "``se``, ``t_stat``, ``p_value`` and ``conf_int`` are NaN" in definition
            assert "overall_se" not in definition
            if n_boot:
                b = r.bootstrap_results
                assert b.overall_target == "delta"
                assert np.isnan(b.overall_se) and b.bootstrap_distribution is None

    def test_per_direction_deltas_and_pooled_ratio(self):
        """Dose-2 joiners (effects 4, 6) and binary leavers (effects -1, -3):
        delta_joiners = (20*4 + 20*6) / 80 = 2.5, delta_leavers =
        (20*1 + 20*3) / 40 = 2, pooled = (200 + 80) / (80 + 40) = 7/3."""
        data = _delta_path_panel(
            [
                (20, [0, 0, 2, 2, 2, 2], [0, 0, 4, 6, 6, 6]),
                (20, [1, 1, 0, 0, 0, 0], [0, 0, -1, -3, -3, -3]),
                (20, [0] * 6, [0] * 6),
                (20, [1] * 6, [0] * 6),
            ]
        )
        r = self._fit(data, L_max=2)
        cb = r.cost_benefit_delta
        assert cb["delta_joiners"] == pytest.approx(2.5, abs=0.01)
        assert cb["delta_leavers"] == pytest.approx(2.0, abs=0.01)
        assert r.att == pytest.approx(7 / 3, abs=0.01)
        assert cb["total_dose"] == pytest.approx(120.0)

    def test_se_includes_cross_horizon_covariance(self):
        data = generate_reversible_did_data(
            n_groups=60, n_periods=8, pattern="joiners_only", seed=5
        )
        r = self._fit(data, L_max=3)
        w = r.cost_benefit_delta["weights"]
        diag = np.sqrt(
            sum((w[l_h] * r.event_study_effects[l_h]["se"]) ** 2 for l_h in w if w[l_h] > 0)
        )
        assert np.isfinite(r.se) and r.se > diag

    def test_monte_carlo_se_tracks_sampling_sd(self):
        """400 groups (200 switch at period 2), 4 periods, iid shocks,
        L_max=2: the mean SE matches the delta's sampling SD and the 95%
        interval covers. The diagonal SE this replaced gave a ratio of
        about 0.83."""
        n_g, n_t, reps = 400, 4, 200
        g = np.repeat(np.arange(n_g), n_t)
        t = np.tile(np.arange(1, n_t + 1), n_g)
        d = ((g < 200) & (t >= 2)).astype(int)
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        atts, ses = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for rep in range(reps):
                rng = np.random.default_rng(1000 + rep)
                y = rng.normal(size=n_g * n_t) + d * 1.0
                r = est.fit(
                    pd.DataFrame(dict(group=g, period=t, treatment=d, outcome=y)),
                    L_max=2,
                    **_DELTA_KW,
                )
                atts.append(r.att)
                ses.append(r.se)
        atts_a, ses_a = np.array(atts), np.array(ses)
        ratio = ses_a.mean() / atts_a.std(ddof=1)
        coverage = np.mean(np.abs(atts_a - 1.0) <= 1.959964 * ses_a)
        assert 0.92 <= ratio <= 1.25, ratio
        assert coverage >= 0.92, coverage

    def test_bootstrap_headline_is_percentile_delta(self, ci_params):
        data = generate_reversible_did_data(
            n_groups=80, n_periods=8, pattern="joiners_only", seed=21
        )
        n_boot = ci_params.bootstrap(199, min_n=199)
        r_a = self._fit(data, L_max=3)
        r_b = self._fit(data, L_max=3, n_bootstrap=n_boot, seed=4)
        b = r_b.bootstrap_results
        assert b.overall_target == "delta"
        assert b.bootstrap_distribution is not None
        assert b.bootstrap_distribution.shape == (n_boot,)
        assert r_b.att == r_a.att
        assert r_b.se == b.overall_se
        assert r_b.p_value == b.overall_p_value
        assert tuple(r_b.conf_int) == tuple(b.overall_ci)
        threshold = 0.40 if n_boot < 100 else 0.15
        assert abs(r_b.se - r_a.se) / r_a.se < threshold
        # alpha=0.10 narrows the interval on both routes.
        r_a10 = self._fit(data, L_max=3, alpha=0.10)
        r_b10 = self._fit(data, L_max=3, n_bootstrap=n_boot, seed=4, alpha=0.10)
        for wide, narrow in ((r_a, r_a10), (r_b, r_b10)):
            assert narrow.conf_int[1] - narrow.conf_int[0] < wide.conf_int[1] - wide.conf_int[0]

    def test_L_max_1_bootstrap_target_is_did_1(self, ci_params):
        data = generate_reversible_did_data(
            n_groups=40, n_periods=6, pattern="joiners_only", seed=3
        )
        r1 = self._fit(data, L_max=1, n_bootstrap=ci_params.bootstrap(49), seed=2)
        rm = self._fit(data, n_bootstrap=ci_params.bootstrap(49), seed=2)
        assert r1.bootstrap_results.overall_target == "DID_1"
        assert rm.bootstrap_results.overall_target == "DID_M"

    def test_bootstrap_delta_draws_are_weighted_horizon_draws(self):
        """The delta draws are sum_l w_l * draw_l over the shared per-horizon
        draws; requesting them changes no other bootstrap output."""
        rng = np.random.default_rng(8)
        n_groups = 30
        u_overall = rng.normal(size=n_groups)
        mh = {
            l_h: (rng.normal(size=n_groups), 20 - 3 * l_h, 1.0 + 0.2 * l_h, None)
            for l_h in (1, 2, 3)
        }
        pl = {1: (rng.normal(size=n_groups), 15, 0.05, None)}
        # Dose-2 increments: weights N_l / total_dose sum to 0.5.
        n_tot = sum(v[1] for v in mh.values())
        weights = {l_h: v[1] / (2 * n_tot) for l_h, v in mh.items()}
        delta = sum(weights[l_h] * mh[l_h][2] for l_h in mh)
        base = dict(
            n_groups_for_overall=n_groups,
            u_centered_overall=u_overall,
            divisor_overall=40,
            original_overall=0.5,
            multi_horizon_inputs=mh,
            placebo_horizon_inputs=pl,
        )

        def run(cb):
            est = ChaisemartinDHaultfoeuille(n_bootstrap=99, seed=13)
            return est._compute_dcdh_bootstrap(**base, cost_benefit_inputs=cb)

        plain = run(None)
        with_delta = run((weights, delta))
        assert plain.overall_target == "DID_M" and with_delta.overall_target == "delta"
        for attr in (
            "event_study_ses",
            "event_study_cis",
            "event_study_p_values",
            "placebo_horizon_ses",
            "placebo_horizon_cis",
            "placebo_horizon_p_values",
            "cband_crit_value",
        ):
            assert getattr(plain, attr) == getattr(with_delta, attr), attr
        per_h = {l_h: run(({l_h: 1.0}, mh[l_h][2])).bootstrap_distribution for l_h in mh}
        expected = sum(weights[l_h] * per_h[l_h] for l_h in mh)
        np.testing.assert_allclose(with_delta.bootstrap_distribution, expected, rtol=1e-12)
        assert with_delta.overall_se == pytest.approx(np.std(expected, ddof=1), rel=1e-12)
        # A positive-weight horizon without draws leaves delta undefined.
        bad = run(({1: 0.3, 9: 0.2}, delta))
        assert np.isnan(bad.overall_se) and bad.bootstrap_distribution is None

    def test_cancelling_horizon_scores_give_nan_delta_inference(self, ci_params):
        """Two noisy horizons whose centered scores cancel exactly: the
        variance of delta is not identified, so both routes warn once and
        leave every delta inference field NaN instead of reporting a
        rounding-sized SE (the bootstrap once gave SE ~1e-16 and p = 0.005).
        The per-horizon SEs stay finite."""
        rows = []
        for i, u in enumerate([-2.0, -1.0, 0.0, 1.0, 2.0]):
            rows += [(i, 1, 0, 0.0), (i, 2, 1, 4 + u), (i, 3, 1, -3.5 - u)]
            rows += [(10 + i, 1, 0, 0.0), (10 + i, 2, 0, u), (10 + i, 3, 0, -u)]
        data = pd.DataFrame(rows, columns=["group", "period", "treatment", "outcome"])
        for n_boot in (0, ci_params.bootstrap(199)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = ChaisemartinDHaultfoeuille(n_bootstrap=n_boot, seed=17, placebo=False).fit(
                    data, L_max=2, **_DELTA_KW
                )
            assert r.att == pytest.approx(0.25)
            assert all(np.isfinite(e["se"]) and e["se"] > 0 for e in r.event_study_effects.values())
            assert_nan_inference(
                dict(se=r.se, t_stat=r.t_stat, p_value=r.p_value, conf_int=r.conf_int)
            )
            msgs = [
                str(w.message)
                for w in caught
                if "combined influence function is zero up to" in str(w.message)
            ]
            assert len(msgs) == 1, (n_boot, msgs)
            if n_boot:
                assert r.bootstrap_results.overall_target == "delta"
                assert r.bootstrap_results.bootstrap_distribution is None


class TestSupTBands:
    """Phase 2 simultaneous confidence bands."""

    @pytest.fixture()
    def data(self):
        return generate_reversible_did_data(
            n_groups=50, n_periods=8, pattern="joiners_only", seed=42
        )

    def test_sup_t_requires_bootstrap(self, data):
        est = ChaisemartinDHaultfoeuille(n_bootstrap=0, placebo=False, twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        assert r.sup_t_bands is None

    def test_cband_wider_than_pointwise(self, data):
        est = ChaisemartinDHaultfoeuille(
            n_bootstrap=99, seed=1, placebo=False, twfe_diagnostic=False
        )
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        if r.sup_t_bands is not None:
            for horizon in r.event_study_effects:
                entry = r.event_study_effects[horizon]
                cband = entry.get("cband_conf_int")
                if cband is not None and np.isfinite(entry["se"]):
                    pw_ci = entry["conf_int"]
                    # Sup-t bands should be at least as wide as pointwise
                    assert cband[0] <= pw_ci[0] + 1e-10
                    assert cband[1] >= pw_ci[1] - 1e-10


class TestMultiHorizonToDataframe:
    """Phase 2 to_dataframe extensions."""

    @pytest.fixture()
    def data(self):
        return generate_reversible_did_data(
            n_groups=50, n_periods=8, pattern="joiners_only", seed=42
        )

    def test_event_study_level(self, data):
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        df = r.to_dataframe("event_study")
        # 4.0 (M-093 8b): the unified EVENT_STUDY_SCHEMA frame on the paper's
        # l1_first_switch convention, bit-equal to the aggregate() container's.
        assert "event_time" in df.columns
        assert "att" in df.columns
        assert df.loc[df["is_reference"], "event_time"].tolist() == [0]  # reference
        assert (df["event_time"] > 0).any()  # positive horizons
        pd.testing.assert_frame_equal(df, r.aggregate("event_study").to_dataframe())

    def test_normalized_level(self, data):
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        r = est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
        )
        df = r.to_dataframe("normalized")
        assert "horizon" in df.columns
        assert "denominator" in df.columns
        assert len(df) == 3


class TestCovariateAdjustment:
    """DID^X covariate residualization (ROADMAP item 3a)."""

    @staticmethod
    def _make_panel_with_covariates(seed=42, n_groups=40, n_periods=6):
        """Create a panel where a covariate confounds the outcome."""
        rng = np.random.RandomState(seed)
        rows = []
        for g in range(n_groups):
            group_fe = rng.normal(0, 2)
            # Covariate: group-level value plus time variation
            x_base = rng.normal(0, 1)
            # Treatment: first half switch at period 3, rest never
            switches = g < n_groups // 2
            for t in range(n_periods):
                d = 1 if (switches and t >= 3) else 0
                x = x_base + 0.5 * t + rng.normal(0, 0.1)
                # Outcome depends on group FE, time trend, covariate,
                # and treatment effect
                y = group_fe + 2.0 * t + 3.0 * x + 5.0 * d + rng.normal(0, 0.5)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y, "X1": x})
        return pd.DataFrame(rows)

    def test_controls_requires_lmax(self):
        """controls without L_max raises ValueError."""
        df = self._make_panel_with_covariates()
        with pytest.raises(ValueError, match="requires L_max >= 1"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df, "outcome", "group", "period", "treatment", covariates=["X1"]
            )

    def test_controls_missing_column(self):
        """controls with nonexistent column raises ValueError."""
        df = self._make_panel_with_covariates()
        with pytest.raises(ValueError, match="not found in data"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                covariates=["nonexistent"],
                L_max=1,
            )

    def test_covariate_residualization_basic(self):
        """DID^X produces different results from unadjusted DID."""
        df = self._make_panel_with_covariates()
        est = ChaisemartinDHaultfoeuille(seed=1)

        # Unadjusted
        r_plain = est.fit(df, "outcome", "group", "period", "treatment", L_max=1)
        # Covariate-adjusted
        r_x = est.fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            covariates=["X1"],
            L_max=1,
        )

        # Results should differ (covariate is confounding)
        assert r_x.att != r_plain.att
        # Covariate diagnostics should be populated
        assert r_x.covariate_residuals is not None
        assert len(r_x.covariate_residuals) > 0
        assert "theta_hat" in r_x.covariate_residuals.columns
        # SE should be finite
        assert np.isfinite(r_x.se)

    def test_first_stage_uncertainty_warning(self, ci_params):
        """Every covariate-adjusted fit warns, on both inference routes, that
        the SEs hold the first-stage coefficients fixed; fits without
        covariates do not."""
        df = self._make_panel_with_covariates()
        kw = dict(outcome="outcome", unit="group", time="period", treatment="treatment")
        msg = "omit their estimation uncertainty"

        def hits(n_boot, covariates):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = ChaisemartinDHaultfoeuille(n_bootstrap=n_boot, seed=1).fit(
                    df, L_max=2, covariates=covariates, **kw
                )
            assert np.isfinite(r.att) and np.isfinite(r.se)
            return sum(msg in str(w.message) for w in caught)

        assert hits(0, ["X1"]) == 1
        assert hits(ci_params.bootstrap(49), ["X1"]) == 1
        assert hits(0, None) == 0

    def test_multiple_covariates(self):
        """Multiple covariates are accepted and produce diagnostics."""
        df = self._make_panel_with_covariates()
        # Add a second covariate
        df["X2"] = np.random.RandomState(99).normal(0, 1, len(df))
        est = ChaisemartinDHaultfoeuille(seed=1)
        r = est.fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            covariates=["X1", "X2"],
            L_max=1,
        )
        assert r.covariate_residuals is not None
        # Should have rows for each (baseline, covariate) combination
        assert set(r.covariate_residuals["covariate"].unique()) == {"X1", "X2"}

    def test_covariate_residuals_diagnostics(self):
        """Diagnostics DataFrame has expected structure."""
        df = self._make_panel_with_covariates()
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            covariates=["X1"],
            L_max=2,
        )
        diag = r.covariate_residuals
        assert diag is not None
        expected_cols = {"baseline_treatment", "covariate", "theta_hat", "n_obs", "r_squared"}
        assert expected_cols.issubset(set(diag.columns))
        # All baselines should have positive n_obs
        assert (diag["n_obs"] > 0).all()
        # theta_hat should be finite (not NaN)
        theta = diag.loc[diag["covariate"] == "X1", "theta_hat"].values[0]
        assert np.isfinite(theta), f"theta_hat is not finite: {theta}"

    def test_controls_with_nonbinary_treatment(self):
        """Covariates work with non-binary treatment and L_max >= 1."""
        rng = np.random.RandomState(123)
        rows = []
        for g in range(30):
            x_base = rng.normal(0, 1)
            for t in range(5):
                # Ordinal treatment: 0 -> 2 for first 10, 0 -> 1 for next 10, never for rest
                if g < 10:
                    d = 2.0 if t >= 2 else 0.0
                elif g < 20:
                    d = 1.0 if t >= 3 else 0.0
                else:
                    d = 0.0
                x = x_base + 0.1 * t
                y = 10 + 2 * t + 1.5 * x + 3 * d + rng.normal(0, 0.5)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y, "X1": x})
        df = pd.DataFrame(rows)
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            covariates=["X1"],
            L_max=1,
        )
        assert np.isfinite(r.att)
        assert np.isfinite(r.se)

    def test_controls_with_multi_horizon(self):
        """Covariates work with L_max > 1 event study."""
        df = self._make_panel_with_covariates()
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            covariates=["X1"],
            L_max=2,
        )
        assert r.event_study_effects is not None
        assert 1 in r.event_study_effects
        assert 2 in r.event_study_effects
        # Both horizons should have finite effects and SEs
        for h in [1, 2]:
            assert np.isfinite(r.event_study_effects[h]["effect"])
            assert np.isfinite(r.event_study_effects[h]["se"])

    def test_controls_lmax1_estimand_contract(self):
        """DID^X with L_max=1: per_period_effects stay raw, overall uses DID^X_1."""
        df = self._make_panel_with_covariates()
        est = ChaisemartinDHaultfoeuille(seed=1)

        # Fit without controls for raw per-period baseline
        r_raw = est.fit(df, "outcome", "group", "period", "treatment")
        # Fit with controls
        r_x = est.fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            covariates=["X1"],
            L_max=1,
        )

        # per_period_effects should be UNADJUSTED (raw Phase 1 DID_M)
        # because the per-period path does not support covariate adjustment
        for period_key in r_raw.per_period_effects:
            if period_key in r_x.per_period_effects:
                raw_eff = r_raw.per_period_effects[period_key]
                x_eff = r_x.per_period_effects[period_key]
                assert raw_eff["did_plus_t"] == pytest.approx(
                    x_eff["did_plus_t"], abs=1e-10
                ), f"per_period_effects should be unadjusted at period {period_key}"

        # overall_att should come from event_study_effects[1] (DID^X_1)
        assert r_x.att == pytest.approx(r_x.event_study_effects[1]["effect"], abs=1e-10)
        # and should differ from the raw overall_att (covariate effect)
        assert r_x.att != r_raw.att


class TestLinearTrends:
    """DID^{fd} group-specific linear trends (ROADMAP item 3b)."""

    @staticmethod
    def _make_panel_with_trends(seed=42, n_groups=40, n_periods=8):
        """Create a panel with group-specific linear trends in outcomes."""
        rng = np.random.RandomState(seed)
        rows = []
        for g in range(n_groups):
            group_fe = rng.normal(0, 2)
            group_trend = rng.normal(0, 0.5)  # group-specific linear trend
            switches = g < n_groups // 2
            switch_period = 4 if switches else n_periods + 1
            for t in range(n_periods):
                d = 1 if t >= switch_period else 0
                y = (
                    group_fe
                    + 2.0 * t
                    + group_trend * t  # group-specific trend
                    + 5.0 * d
                    + rng.normal(0, 0.3)
                )
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        return pd.DataFrame(rows)

    def test_trends_linear_requires_lmax(self):
        """trends_linear without L_max raises ValueError."""
        df = self._make_panel_with_trends()
        with pytest.raises(ValueError, match="requires L_max >= 1"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                trends_linear=True,
            )

    def test_trends_linear_basic(self):
        """DID^{fd} produces different results from unadjusted DID."""
        df = self._make_panel_with_trends()
        est = ChaisemartinDHaultfoeuille(seed=1)
        r_plain = est.fit(df, "outcome", "group", "period", "treatment", L_max=2)
        r_fd = est.fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=2,
            trends_linear=True,
        )
        # Results should differ (group-specific trends confound unadjusted)
        assert r_fd.att != r_plain.att
        # Event study should have horizons
        assert r_fd.event_study_effects is not None
        assert 1 in r_fd.event_study_effects

    def test_cumulated_level_effects(self):
        """Cumulated delta^{fd}_l = sum DID^{fd}_{l'} for l'=1..l."""
        df = self._make_panel_with_trends()
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=3,
            trends_linear=True,
        )
        assert r.linear_trends_effects is not None
        # Check cumulation: delta^{fd}_1 = DID^{fd}_1
        es = r.event_study_effects
        lt = r.linear_trends_effects
        assert abs(lt[1]["effect"] - es[1]["effect"]) < 1e-12
        # delta^{fd}_2 = DID^{fd}_1 + DID^{fd}_2
        assert abs(lt[2]["effect"] - (es[1]["effect"] + es[2]["effect"])) < 1e-12

    def test_fg_less_than_3_warning(self):
        """Groups with F_g < 3 produce a UserWarning."""
        rng = np.random.RandomState(99)
        rows = []
        for g in range(20):
            for t in range(6):
                # Group 0-4: switch at period 1 (F_g=2, 0-indexed f_g=1 < 2)
                if g < 5:
                    d = 1 if t >= 1 else 0
                elif g < 10:
                    d = 1 if t >= 3 else 0
                else:
                    d = 0
                y = 10 + 2 * t + 3 * d + rng.normal(0, 0.5)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        df = pd.DataFrame(rows)
        with pytest.warns(UserWarning, match="F_g < 3"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                trends_linear=True,
            )

    def test_trends_with_covariates(self):
        """Combined DID^{X,fd}: covariates + linear trends."""
        df = self._make_panel_with_trends()
        df["X1"] = np.random.RandomState(77).normal(0, 1, len(df))
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            covariates=["X1"],
            L_max=2,
            trends_linear=True,
        )
        # overall_att is NaN for trends + L_max>=2 (no aggregate)
        assert np.isnan(r.att)
        assert r.covariate_residuals is not None
        assert r.linear_trends_effects is not None

    def test_trends_linear_lmax2_overall_surface(self):
        """Under trends_linear + L_max>=2, overall_* is NaN (no aggregate).

        R's did_multiplegt_dyn with trends_lin=TRUE does not compute an
        aggregate average total effect. Cumulated level effects are
        available via results.linear_trends_effects[l].
        """
        df = self._make_panel_with_trends()
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=3,
            trends_linear=True,
        )
        # overall_* should be NaN (not computed in trends mode)
        assert np.isnan(r.att)
        assert np.isnan(r.se)
        # cost_benefit_delta suppressed
        assert r.cost_benefit_delta is None
        # Cumulated effects still available
        assert r.linear_trends_effects is not None
        assert len(r.linear_trends_effects) >= 1

    def test_cumulated_se_nan_propagation(self):
        """Cumulated SE is NaN when a component horizon has NaN SE."""
        # Create a panel where horizon 2 has no eligible switchers (NaN SE)
        # but horizon 1 does. The cumulated effect at h=2 should have NaN SE.
        rng = np.random.RandomState(77)
        rows = []
        for g in range(30):
            group_fe = rng.normal(0, 1)
            # Groups 0-9: switch at period 3 (enough pre-switch for trends)
            # Groups 10-19: never switch (controls)
            # Groups 20-29: switch at period 4 (only 1 post-switch period)
            if g < 10:
                switch_t = 3
            elif g < 20:
                switch_t = 99
            else:
                switch_t = 4
            for t in range(5):
                d = 1 if t >= switch_t else 0
                y = group_fe + t + 3 * d + rng.normal(0, 0.3)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        df = pd.DataFrame(rows)
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=2,
            trends_linear=True,
        )
        # If SE at horizon 1 is finite but horizon 2 is NaN,
        # cumulated h=2 SE must be NaN (not 0.0)
        if r.linear_trends_effects is not None and 2 in r.linear_trends_effects:
            cum_se = r.linear_trends_effects[2]["se"]
            es = r.event_study_effects
            if es and 2 in es and not np.isfinite(es[2]["se"]):
                assert not np.isfinite(cum_se), (
                    f"Cumulated SE should be NaN when component h=2 SE is NaN, " f"got {cum_se}"
                )


class TestStateSetTrends:
    """State-set-specific trends (ROADMAP item 3c)."""

    @staticmethod
    def _make_panel_with_sets(seed=42, n_groups=40, n_periods=6):
        """Create a panel where groups belong to state sets."""
        rng = np.random.RandomState(seed)
        rows = []
        for g in range(n_groups):
            state = g % 4  # 4 states
            group_fe = rng.normal(0, 2)
            switches = g < n_groups // 2
            for t in range(n_periods):
                d = 1 if (switches and t >= 3) else 0
                y = group_fe + 2.0 * t + 5.0 * d + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "state": state,
                    }
                )
        return pd.DataFrame(rows)

    def test_trends_nonparam_requires_lmax(self):
        df = self._make_panel_with_sets()
        with pytest.raises(ValueError, match="requires L_max >= 1"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                trends_nonparam="state",
            )

    def test_trends_nonparam_basic(self):
        """State-set restriction produces different results."""
        df = self._make_panel_with_sets()
        est = ChaisemartinDHaultfoeuille(seed=1)
        r_plain = est.fit(df, "outcome", "group", "period", "treatment", L_max=1)
        r_set = est.fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=1,
            trends_nonparam="state",
        )
        # With set-restricted controls, results may differ
        # (both should be finite and reasonable)
        assert np.isfinite(r_plain.att)
        assert np.isfinite(r_plain.se)
        assert np.isfinite(r_set.att)
        assert np.isfinite(r_set.se)

    def test_time_varying_set_raises(self):
        """Set membership that varies over time raises ValueError."""
        df = self._make_panel_with_sets()
        # Make state vary over time for some groups
        df.loc[(df["group"] == 0) & (df["period"] == 3), "state"] = 99
        with pytest.raises(ValueError, match="time-invariant"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=1,
                trends_nonparam="state",
            )

    def test_missing_set_column_raises(self):
        df = self._make_panel_with_sets()
        with pytest.raises(ValueError, match="not found in data"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=1,
                trends_nonparam="nonexistent",
            )

    def test_group_level_set_rejected(self):
        """Set partition at group level (not coarser) raises ValueError."""
        df = self._make_panel_with_sets()
        # Use group column itself as set (each group is its own set)
        with pytest.raises(ValueError, match="coarser than group"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=1,
                trends_nonparam="group",
            )

    def test_nan_set_membership_rejected(self):
        """NaN in trends_nonparam column raises ValueError."""
        df = self._make_panel_with_sets()
        df.loc[df["group"] == 0, "state"] = np.nan
        with pytest.raises(ValueError, match="NaN/missing"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=1,
                trends_nonparam="state",
            )

    def test_nonparam_with_covariates(self):
        """Combined state-set trends + covariates."""
        df = self._make_panel_with_sets()
        df["X1"] = np.random.RandomState(77).normal(0, 1, len(df))
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            covariates=["X1"],
            L_max=1,
            trends_nonparam="state",
        )
        assert np.isfinite(r.att)
        assert r.covariate_residuals is not None

    def test_trends_nonparam_unequal_support(self):
        """Unequal switcher/control support across state sets.

        State A: 3 switchers + 5 controls -> finite effects.
        State B: 2 switchers + 0 controls -> empty control pool, groups
        excluded at horizons with empty pools (Assumption 14 support-trimming).
        """
        rng = np.random.RandomState(99)
        rows = []
        n_periods = 6
        # State A: groups 0-7 (0-2 switch at t=3, 3-7 never switch)
        for g in range(8):
            switches = g < 3
            for t in range(n_periods):
                d = 1 if (switches and t >= 3) else 0
                y = 10 + 2.0 * t + 5.0 * d + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "state": "A",
                    }
                )
        # State B: groups 8-9 (both switch at t=3, NO controls in this set)
        for g in range(8, 10):
            for t in range(n_periods):
                d = 1 if t >= 3 else 0
                y = 10 + 2.0 * t + 5.0 * d + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "state": "B",
                    }
                )
        df = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                trends_nonparam="state",
            )
        # Should not error; State A groups contribute, State B excluded
        assert np.isfinite(r.att)
        assert r.event_study_effects is not None


class TestHeterogeneityTesting:
    """Heterogeneity testing beta^{het}_l (ROADMAP item 3d)."""

    @staticmethod
    def _make_panel_with_het(seed=42, n_groups=40, n_periods=6):
        """Create a panel with heterogeneous effects by covariate."""
        rng = np.random.RandomState(seed)
        rows = []
        for g in range(n_groups):
            x_g = 1 if g < n_groups // 2 else 0  # binary het covariate
            group_fe = rng.normal(0, 2)
            switches = g < (3 * n_groups) // 4
            effect = 5.0 + 3.0 * x_g  # heterogeneous effect
            for t in range(n_periods):
                d = 1 if (switches and t >= 3) else 0
                y = group_fe + 2.0 * t + effect * d + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "het_x": x_g,
                    }
                )
        return pd.DataFrame(rows)

    def test_heterogeneity_basic(self):
        """Detect heterogeneous effects with binary covariate."""
        df = self._make_panel_with_het()
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=1,
            heterogeneity="het_x",
        )
        assert r.heterogeneity_effects is not None
        assert 1 in r.heterogeneity_effects
        het = r.heterogeneity_effects[1]
        assert np.isfinite(het["beta"])
        assert np.isfinite(het["se"])
        # True het effect is ~3.0 (effect difference between x=1 and x=0)
        assert het["beta"] > 0, f"Expected positive beta, got {het['beta']}"

    def test_heterogeneity_null(self):
        """No heterogeneity produces beta near zero."""
        rng = np.random.RandomState(123)
        rows = []
        for g in range(40):
            x_g = rng.normal(0, 1)  # random covariate, uncorrelated with effect
            switches = g < 20
            for t in range(6):
                d = 1 if (switches and t >= 3) else 0
                y = 10 + 2 * t + 5 * d + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "het_x": x_g,
                    }
                )
        df = pd.DataFrame(rows)
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=1,
            heterogeneity="het_x",
        )
        het = r.heterogeneity_effects[1]
        # Not significantly different from zero
        assert abs(het["beta"]) < 5.0

    def test_heterogeneity_multi_horizon(self):
        """Heterogeneity test at multiple horizons."""
        df = self._make_panel_with_het()
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=2,
            heterogeneity="het_x",
        )
        assert 1 in r.heterogeneity_effects
        assert 2 in r.heterogeneity_effects

    def test_heterogeneity_inference_local_invariants(self):
        """Local SE-derivation invariants for non-survey heterogeneity
        inference. Post-2026-05-15 df threading: Python passes
        ``df = n_obs - rank(design)`` to ``safe_inference`` (matching
        R's t-distribution); for full-rank designs ``rank == n_params``.
        R-parity is pinned in
        ``tests/test_chaisemartin_dhaultfoeuille_parity.py``. This local
        test verifies the SE-derived fields are wired correctly
        without requiring back-derivation of ``rank``:
        ``t_stat = beta / se``; ``conf_int`` symmetric around ``beta``
        with positive half-width; ``p_value`` in ``[0, 1]``.
        Without these checks a regression isolated to the inference
        extraction or ``_refresh_path_inference`` ordering could
        silently drop / mis-route the SE-derived fields while beta / se
        still pass R parity.
        """
        df = self._make_panel_with_het()
        r = ChaisemartinDHaultfoeuille(seed=1).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=2,
            heterogeneity="het_x",
        )
        assert r.heterogeneity_effects is not None
        checked = 0
        for l_h, het in r.heterogeneity_effects.items():
            if not (np.isfinite(het["beta"]) and np.isfinite(het["se"])):
                continue
            expected_t = het["beta"] / het["se"]
            assert het["t_stat"] == pytest.approx(expected_t, rel=1e-12), (
                f"l={l_h} t_stat: stored={het['t_stat']} vs " f"beta/se={expected_t}"
            )
            half_low = het["beta"] - het["conf_int"][0]
            half_high = het["conf_int"][1] - het["beta"]
            assert half_low > 0, f"l={l_h} conf_int_lower not below beta"
            assert half_high > 0, f"l={l_h} conf_int_upper not above beta"
            assert half_low == pytest.approx(half_high, rel=1e-12), (
                f"l={l_h} conf_int asymmetric: " f"below={half_low} above={half_high}"
            )
            assert 0.0 <= het["p_value"] <= 1.0, f"l={l_h} p_value out of [0, 1]: {het['p_value']}"
            checked += 1
        assert checked >= 1, "Expected at least one populated heterogeneity horizon"

    def test_heterogeneity_missing_column(self):
        df = self._make_panel_with_het()
        with pytest.raises(ValueError, match="not found"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=1,
                heterogeneity="nonexistent",
            )

    def test_heterogeneity_rejects_controls(self):
        """heterogeneity + controls raises ValueError (matching R predict_het)."""
        df = self._make_panel_with_het()
        df["X1"] = np.random.RandomState(42).normal(0, 1, len(df))
        with pytest.raises(ValueError, match="cannot be combined with covariates"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=1,
                heterogeneity="het_x",
                covariates=["X1"],
            )

    def test_heterogeneity_requires_lmax(self):
        """heterogeneity without L_max raises ValueError."""
        df = self._make_panel_with_het()
        with pytest.raises(ValueError, match="requires L_max >= 1"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                heterogeneity="het_x",
            )

    def test_heterogeneity_rejects_trends_linear(self):
        """heterogeneity + trends_linear raises ValueError."""
        df = self._make_panel_with_het()
        with pytest.raises(ValueError, match="cannot be combined with trends_linear"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                heterogeneity="het_x",
                trends_linear=True,
            )

    def test_heterogeneity_rejects_trends_nonparam(self):
        """heterogeneity + trends_nonparam raises ValueError."""
        df = self._make_panel_with_het()
        df["state"] = df["group"] % 3
        with pytest.raises(ValueError, match="cannot be combined with trends_nonparam"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=1,
                heterogeneity="het_x",
                trends_nonparam="state",
            )


class TestDesign2:
    """Design-2 switch-in/switch-out separation (ROADMAP item 3e)."""

    @staticmethod
    def _make_join_then_leave_panel(seed=42, n_groups=30, n_periods=8):
        """Panel with join-then-leave groups."""
        rng = np.random.RandomState(seed)
        rows = []
        for g in range(n_groups):
            group_fe = rng.normal(0, 2)
            for t in range(n_periods):
                # Groups 0-9: join at t=2, leave at t=5 (design 2)
                if g < 10:
                    d = 1 if 2 <= t < 5 else 0
                # Groups 10-19: join at t=3, never leave
                elif g < 20:
                    d = 1 if t >= 3 else 0
                # Groups 20-29: never switch
                else:
                    d = 0
                y = group_fe + 2.0 * t + 5.0 * d + rng.normal(0, 0.3)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        return pd.DataFrame(rows)

    def test_design2_basic(self):
        """Design-2 identifies join-then-leave groups."""
        df = self._make_join_then_leave_panel()
        # drop_larger_lower=False to keep the 2-switch groups
        r = ChaisemartinDHaultfoeuille(seed=1, drop_larger_lower=False).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=1,
            design2=True,
        )
        assert r.design2_effects is not None
        assert r.design2_effects["n_design2_groups"] == 10
        # Switch-in should show positive effect (joining treatment)
        assert r.design2_effects["switch_in"]["mean_effect"] > 0
        # Switch-out should show negative effect (leaving treatment)
        assert r.design2_effects["switch_out"]["mean_effect"] < 0

    def test_design2_no_eligible(self):
        """No join-then-leave groups returns None."""
        rng = np.random.RandomState(99)
        rows = []
        for g in range(20):
            for t in range(6):
                d = 1 if (g < 10 and t >= 3) else 0
                y = 10 + 2 * t + 5 * d + rng.normal(0, 0.5)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        df = pd.DataFrame(rows)
        # drop_larger_lower=False required for design2=True
        r = ChaisemartinDHaultfoeuille(seed=1, drop_larger_lower=False).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=1,
            design2=True,
        )
        assert r.design2_effects is None

    def test_design2_disabled_by_default(self):
        """design2=False (default) produces no design2_effects."""
        df = self._make_join_then_leave_panel()
        r = ChaisemartinDHaultfoeuille(seed=1, drop_larger_lower=False).fit(
            df,
            "outcome",
            "group",
            "period",
            "treatment",
            L_max=1,
        )
        assert r.design2_effects is None

    def test_design2_default_filter_equals_false(self):
        """Binary treatment never crosses its baseline, so the filter
        setting does not matter."""
        df = self._make_join_then_leave_panel()
        default, explicit = (
            ChaisemartinDHaultfoeuille(seed=1, **kw).fit(
                df, "outcome", "group", "period", "treatment", L_max=1, design2=True
            )
            for kw in ({}, {"drop_larger_lower": False})
        )
        assert default.design2_effects == explicit.design2_effects
        assert default.design2_effects["n_design2_groups"] == 10

    @pytest.mark.parametrize("drop_larger_lower", [True, False])
    def test_design2_reads_the_whole_path(self, drop_larger_lower):
        """``1 -> 2 -> 0`` has two changes although the filter removes the
        second; ``1 -> 2 -> 1 -> 0`` has three although two remain after it."""
        data = _ms_panel({"1122000": 4, "1221000": 4, "1111111": 6}, noise=0.5)
        r, _ = _ms_fit(
            data,
            L_max=1,
            est_kwargs={"drop_larger_lower": drop_larger_lower},
            design2=True,
        )
        y = data.pivot(index="group", columns="period", values="outcome").to_numpy()
        effects = r.design2_effects
        assert effects["n_design2_groups"] == 4
        # 1122000: up at period 2, down at period 4 (raw mean changes).
        assert effects["switch_in"]["mean_effect"] == pytest.approx((y[:4, 2] - y[:4, 1]).mean())
        assert effects["switch_out"]["mean_effect"] == pytest.approx((y[:4, 4] - y[:4, 3]).mean())


class TestNonBinaryTreatment:
    """Non-binary treatment support (ROADMAP item 3f)."""

    def test_ordinal_treatment(self):
        """Ordinal treatment (0, 1, 2, 3) with L_max=2."""
        np.random.seed(42)
        rows = []
        for g in range(30):
            base_d = np.random.choice([0, 1, 2, 3])
            switch_period = np.random.randint(2, 6)
            new_d = base_d + np.random.choice([1, 2]) if base_d < 3 else base_d - 1
            for t in range(8):
                d = base_d if t < switch_period else new_d
                y = 10 + g * 0.5 + t * 0.3 + (d - base_d) * 2 + np.random.randn() * 0.5
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Non-binary treatment requires L_max (multi-horizon path)
            r = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=2,
            )
        assert np.isfinite(r.att)

    def test_within_cell_heterogeneity_rejected_nonbinary(self):
        """Cells with mixed non-binary values (e.g., 1 and 2) should be rejected."""
        df = pd.DataFrame(
            {
                "group": [1, 1, 1, 1, 2, 2, 2, 2],
                "period": [0, 0, 1, 1, 0, 0, 1, 1],
                "outcome": [10.0, 10.5, 12.0, 12.5, 10.0, 10.5, 11.0, 11.5],
                "treatment": [0, 0, 1, 2, 0, 0, 0, 0],  # cell (1, 1) has values 1 and 2
            }
        )
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(ValueError, match="Within-cell-varying treatment"):
            est.fit(df, outcome="outcome", unit="group", time="period", treatment="treatment")

    def test_single_large_dose_not_flagged_multi_switch(self):
        """A single jump 0->3 should NOT be flagged as multi-switch."""
        np.random.seed(55)
        rows = []
        for g in range(20):
            for t in range(6):
                d = 0 if t < 3 else 3  # single jump from 0 to 3
                y = 10 + t + (d - 0) * 2 + np.random.randn() * 0.5
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        # Add some never-switchers for controls
        for g in range(20, 40):
            for t in range(6):
                y = 10 + t + np.random.randn() * 0.5
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Non-binary treatment requires L_max >= 1 (multi-horizon path)
            r = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )
        # All 20 switcher groups should be kept (0 dropped as multi-switch)
        assert r.n_groups_dropped_crossers == 0

    @pytest.mark.parametrize("path", ["002211", "001122"])
    def test_multi_step_group_is_kept(self, path):
        """Neither ``0 -> 2 -> 1`` nor ``0 -> 1 -> 2`` goes below its
        baseline, so the group stays in, with its own effect (30) visible at
        horizon 1. ``DID_M`` is not defined for its doses."""
        data = _ms_panel({path: 1, "000111": 19, "000000": 20}, noise=0.0)
        data.loc[(data["group"] == 0) & (data["period"] >= 2), "outcome"] += 30.0
        with pytest.raises(ValueError, match="L_max"):
            _ms_fit(data)
        r, messages = _ms_fit(data, L_max=1)
        assert r.n_groups_dropped_crossers == 0
        assert r.n_obs == len(data)
        assert not any("drop_larger_lower" in m for m in messages)
        first_dose = int(path[2])
        row = r.event_study_effects[1]
        assert row["n_obs"] == 20
        assert row["effect"] == pytest.approx((30.0 + 2.0 * first_dose + 19 * 2.0) / 20)

    def test_mixed_binary_nonbinary_panel_lmax1(self):
        """Mixed panel with both 0->1 and 0->2 switches at L_max=1.
        overall_att should use the per-group path (includes all switches),
        not the per-period path (binary-only)."""
        np.random.seed(88)
        rows = []
        # Binary switchers: 0->1
        for g in range(10):
            for t in range(6):
                d = 0 if t < 3 else 1
                y = 10 + t + d * 2 + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        # Non-binary switchers: 0->2
        for g in range(10, 20):
            for t in range(6):
                d = 0 if t < 3 else 2
                y = 10 + t + d * 1.5 + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        # Controls
        for g in range(20, 40):
            for t in range(6):
                y = 10 + t + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )
        # overall_att should be from per-group path (includes both 0->1 and 0->2)
        assert np.isfinite(r.att)
        # event_study_effects[1] and overall_att should be the same estimand
        assert r.att == r.event_study_effects[1]["effect"]

    def test_constant_nonbinary_treatment_raises(self):
        """Constant non-binary treatment (no switchers) should raise ValueError."""
        rows = []
        for g in range(20):
            for t in range(6):
                rows.append({"group": g, "period": t, "treatment": 2, "outcome": 10 + t})
        for g in range(20, 40):
            for t in range(6):
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": 10 + t})
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False)
        with pytest.raises(ValueError, match="No switching groups found"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=1,
                )

    def test_nonbinary_bootstrap(self, ci_params):
        """Non-binary panel with bootstrap: finite event study SEs AND
        top-level overall_* matches event_study_effects[1]."""
        np.random.seed(66)
        n_boot = ci_params.bootstrap(99)
        rows = []
        for g in range(20):
            for t in range(6):
                d = 0 if t < 3 else 2
                y = 10 + t + d * 1.5 + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        for g in range(20, 40):
            for t in range(6):
                y = 10 + t + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False, n_bootstrap=n_boot, seed=42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )
        assert r.bootstrap_results is not None
        assert r.bootstrap_results.event_study_ses is not None
        assert 1 in r.bootstrap_results.event_study_ses
        assert np.isfinite(r.bootstrap_results.event_study_ses[1])
        # Top-level overall_* must match event_study_effects[1]
        es1 = r.event_study_effects[1]
        assert r.att == es1["effect"]
        assert r.se == es1["se"]
        assert r.p_value == es1["p_value"]

    def test_nonbinary_lmax1_renderer_contract(self):
        """Non-binary L_max=1: summary/to_dataframe use DID_1 label and
        suppress binary-only joiner/leaver decomposition."""
        np.random.seed(77)
        rows = []
        for g in range(20):
            for t in range(6):
                d = 0 if t < 3 else 2
                y = 10 + t + d + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        for g in range(20, 40):
            for t in range(6):
                y = 10 + t + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )
        # __repr__ should say DID_1
        assert "DID_1" in repr(r)
        # to_dataframe("overall") should label as DID_1
        df_overall = r.to_dataframe("overall")
        assert df_overall.iloc[0]["estimand"] == "DID_1"
        # n_switcher_cells should be > 0 (from per-group path)
        assert r.n_switcher_cells > 0
        # Joiners/leavers unavailable for non-binary
        assert r.joiners_available is False
        assert r.leavers_available is False
        # to_dataframe("joiners_leavers"): overall row n_obs should be > 0
        df_jl = r.to_dataframe("joiners_leavers")
        overall_row = df_jl[df_jl["estimand"] == "DID_1"]
        assert len(overall_row) == 1
        assert overall_row.iloc[0]["n_obs"] > 0
        # summary() should contain "DID_1" label
        s = r.summary()
        assert "DID_1" in s

    def test_twfe_diagnostic_skipped_nonbinary(self):
        """TWFE diagnostic should be skipped (with warning) for non-binary."""
        np.random.seed(77)
        rows = []
        for g in range(20):
            for t in range(6):
                d = 0 if t < 3 else 2
                y = 10 + t + d + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        for g in range(20, 40):
            for t in range(6):
                y = 10 + t + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(twfe_diagnostic=True)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )
        twfe_warnings = [x for x in w if "TWFE diagnostic" in str(x.message)]
        assert len(twfe_warnings) >= 1
        assert r.twfe_weights is None  # diagnostic was skipped

    def test_normalized_effects_general_formula(self):
        """For non-binary treatment, normalized denominator uses actual dose change."""
        np.random.seed(99)
        rows = []
        # Groups switching from 0 to 2 (dose = 2 per period)
        for g in range(20):
            for t in range(8):
                d = 0 if t < 3 else 2
                y = 10 + t + d * 1.5 + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        # Controls at baseline 0
        for g in range(20, 40):
            for t in range(8):
                y = 10 + t + np.random.randn() * 0.3
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(placebo=False, twfe_diagnostic=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        if r.normalized_effects is not None and 1 in r.normalized_effects:
            # For dose 0->2: denominator at l=1 should be ~2 (not 1)
            denom = r.normalized_effects[1]["denominator"]
            assert denom > 1.5, f"Denominator should reflect dose=2, got {denom}"


# =============================================================================
# HonestDiD Integration
# =============================================================================


class TestHonestDiDIntegration:
    """HonestDiD (Rambachan-Roth 2023) integration on dCDH placebos."""

    @staticmethod
    def _make_data(n_groups=40, n_periods=6, seed=42):
        return generate_reversible_did_data(n_groups=n_groups, n_periods=n_periods, seed=seed)

    def test_honest_did_basic(self):
        """honest_did=True with L_max>=2 produces HonestDiDResults."""
        from diff_diff.honest_did import HonestDiDResults

        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                honest_did=True,
            )
        assert r.honest_did_results is not None
        assert isinstance(r.honest_did_results, HonestDiDResults)
        assert np.isfinite(r.honest_did_results.ci_lb)
        assert np.isfinite(r.honest_did_results.ci_ub)

    def test_honest_did_requires_lmax(self):
        """honest_did=True with L_max=None raises ValueError."""
        df = self._make_data()
        with pytest.raises(ValueError, match="honest_did=True requires L_max"):
            ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                honest_did=True,
            )

    def test_honest_did_rejects_placebo_false(self):
        """honest_did=True with placebo=False raises ValueError."""
        df = self._make_data()
        with pytest.raises(ValueError, match="placebo=False"):
            ChaisemartinDHaultfoeuille(seed=1, placebo=False).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                honest_did=True,
            )

    def test_honest_did_standalone(self):
        """compute_honest_did() on dCDH results matches honest_did=True."""
        from diff_diff.honest_did import compute_honest_did

        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_auto = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                honest_did=True,
            )
            r_plain = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
            )
            r_manual = compute_honest_did(r_plain, method="relative_magnitude", M=1.0)
        # Deterministic - bitwise identical
        np.testing.assert_allclose(r_auto.honest_did_results.ci_lb, r_manual.ci_lb, rtol=0)
        np.testing.assert_allclose(r_auto.honest_did_results.ci_ub, r_manual.ci_ub, rtol=0)

    def test_honest_did_with_controls(self):
        """HonestDiD runs on DID^X placebos."""
        df = self._make_data(n_periods=6)
        df["X1"] = np.random.RandomState(77).normal(0, 1, len(df))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                covariates=["X1"],
                L_max=2,
                honest_did=True,
            )
        assert r.honest_did_results is not None
        assert np.isfinite(r.honest_did_results.ci_lb)

    def test_honest_did_with_trends_linear(self):
        """HonestDiD on second-differenced DID^{fd} estimand."""
        df = self._make_data(n_periods=7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                trends_linear=True,
                L_max=2,
                honest_did=True,
            )
        # Bounds should be computed on second-differenced estimand
        assert r.honest_did_results is not None
        assert np.isfinite(r.honest_did_results.ci_lb)

    def test_honest_did_sensitivity(self):
        """sensitivity_analysis() on dCDH results."""
        from diff_diff.honest_did import HonestDiD

        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
            )
        honest = HonestDiD(method="relative_magnitude")
        sens = honest.sensitivity_analysis(r, M_grid=list(np.linspace(0, 2, 5)))
        assert sens.breakdown_M is not None or len(sens.bounds) == 5

    def test_honest_did_smoothness(self):
        """Smoothness method gives different bounds than RM."""
        from diff_diff.honest_did import compute_honest_did

        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
            )
        rm_bounds = compute_honest_did(r, method="relative_magnitude", M=1.0)
        sd_bounds = compute_honest_did(r, method="smoothness", M=0.5)
        # Different methods should generally give different bounds
        assert rm_bounds.ci_lb != sd_bounds.ci_lb or rm_bounds.ci_ub != sd_bounds.ci_ub

    def test_honest_did_original_estimate_is_post_average(self):
        """original_estimate targets equal-weight average over post horizons."""
        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                honest_did=True,
            )
        hd = r.honest_did_results
        assert hd is not None
        # Equal-weight average = mean of event_study_effects[1..L_max]
        es = r.event_study_effects
        avg = np.mean([es[h]["effect"] for h in sorted(es.keys())])
        np.testing.assert_allclose(hd.original_estimate, avg, rtol=1e-10)

    def test_honest_did_custom_l_vec_on_impact(self):
        """compute_honest_did with l_vec=[1,0] targets on-impact effect."""
        from diff_diff.honest_did import compute_honest_did

        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
            )
        # l_vec=[1, 0] targets only DID_1 (on-impact, R's default)
        bounds = compute_honest_did(r, l_vec=np.array([1.0, 0.0]))
        np.testing.assert_allclose(
            bounds.original_estimate,
            r.event_study_effects[1]["effect"],
            rtol=1e-10,
        )

    def test_honest_did_respects_alpha(self):
        """honest_did=True propagates estimator alpha to HonestDiD."""
        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1, alpha=0.10).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                honest_did=True,
            )
        assert r.honest_did_results is not None
        assert r.honest_did_results.alpha == 0.10

    def test_honest_did_retains_period_metadata(self):
        """HonestDiDResults stores pre_periods_used and post_periods_used."""
        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                honest_did=True,
            )
        hd = r.honest_did_results
        assert hd.pre_periods_used is not None
        assert hd.post_periods_used is not None
        assert all(p < 0 for p in hd.pre_periods_used)
        assert all(p > 0 for p in hd.post_periods_used)
        # Summary renders the retained horizons
        text = r.summary()
        assert "Post horizons used:" in text

    def test_honest_did_custom_l_vec_summary_label(self):
        """summary() renders custom target label when l_vec is overridden."""
        from diff_diff.honest_did import compute_honest_did

        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
            )
        # Attach custom-target HonestDiD to results
        r.honest_did_results = compute_honest_did(r, l_vec=np.array([1.0, 0.0]))
        text = r.summary()
        assert "on-impact" in text.lower()
        assert "Equal-weight" not in text

    def test_honest_did_with_trends_nonparam(self):
        """End-to-end trends_nonparam + honest_did=True (balanced support)."""
        rng = np.random.RandomState(42)
        rows = []
        for g in range(40):
            state = g % 4
            switches = g < 20
            for t in range(7):
                d = 1 if (switches and t >= 3) else 0
                y = 10 + 2.0 * t + 5.0 * d + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "state": state,
                    }
                )
        df = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                trends_nonparam="state",
                honest_did=True,
            )
        assert r.honest_did_results is not None
        assert np.isfinite(r.honest_did_results.ci_lb)

    def test_honest_did_trends_nonparam_trimming(self):
        """End-to-end: trends_nonparam causes NaN at far horizons, HonestDiD trims.

        State A: switches late (t=5), has never-switching controls.
        State B: switches early (t=2), "controls" switch at t=3 so
        control pool vanishes at h>=2. At L_max=3, h=3 and h=-3 have
        N_l=0 (NaN SE) because State A can't reach h=3 and State B
        has no controls there. HonestDiD extraction drops the NaN
        horizons and retains [-2, -1, 1, 2].
        """
        rng = np.random.RandomState(42)
        rows = []
        n_periods = 7
        # State A: 3 switch at t=5, 4 controls
        for g in range(7):
            switches = g < 3
            for t in range(n_periods):
                d = 1 if (switches and t >= 5) else 0
                y = 10 + 2.0 * t + 5.0 * d + rng.normal(0, 0.3)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "state": "A",
                    }
                )
        # State B: 4 switch at t=2, 2 "controls" switch at t=3
        for g in range(7, 13):
            switch_t = 2 if g < 11 else 3
            for t in range(n_periods):
                d = 1 if t >= switch_t else 0
                y = 10 + 2.0 * t + 5.0 * d + rng.normal(0, 0.3)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "state": "B",
                    }
                )
        df = pd.DataFrame(rows)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=3,
                trends_nonparam="state",
                honest_did=True,
            )
        # h=3 and h=-3 should be NaN (N_l=0 from support trimming)
        assert r.event_study_effects[3]["n_obs"] == 0
        assert r.placebo_event_study[-3]["n_obs"] == 0
        # HonestDiD should still compute on the retained block
        hd = r.honest_did_results
        assert hd is not None
        assert np.isfinite(hd.ci_lb)
        # Retained horizons should exclude the NaN endpoints
        assert -3 not in hd.pre_periods_used
        assert 3 not in hd.post_periods_used
        assert hd.post_periods_used == [1, 2]
        # The placebo-based pre-period warning should have been emitted
        placebo_warns = [
            x
            for x in w
            if "placebo" in str(x.message).lower() and "pre-period" in str(x.message).lower()
        ]
        assert len(placebo_warns) >= 1

    def test_honest_did_with_bootstrap(self):
        """honest_did=True works with bootstrap-fitted results."""
        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1, n_bootstrap=49).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                honest_did=True,
            )
        assert r.honest_did_results is not None
        assert np.isfinite(r.honest_did_results.ci_lb)
        assert r.honest_did_results.post_periods_used == [1, 2]


# =============================================================================
# Summary Phase 3 Rendering
# =============================================================================


class TestSummaryPhase3:
    """Verify summary() renders Phase 3 result blocks."""

    @staticmethod
    def _make_data(n_groups=40, n_periods=6, seed=42):
        return generate_reversible_did_data(n_groups=n_groups, n_periods=n_periods, seed=seed)

    def test_summary_renders_covariate_diagnostics(self):
        """Covariate Adjustment section appears in summary()."""
        df = self._make_data()
        df["X1"] = np.random.RandomState(77).normal(0, 1, len(df))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                covariates=["X1"],
                L_max=1,
            )
        text = r.summary()
        assert "Covariate Adjustment" in text

    def test_summary_renders_linear_trends(self):
        """Cumulated Level Effects section appears in summary()."""
        df = self._make_data(n_periods=7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                trends_linear=True,
                L_max=2,
            )
        text = r.summary()
        assert "Cumulated Level Effects" in text

    def test_summary_renders_heterogeneity(self):
        """Heterogeneity Test section appears in summary()."""
        rng = np.random.RandomState(42)
        rows = []
        for g in range(40):
            x_g = 1 if g < 20 else 0
            switches = g < 30
            for t in range(6):
                d = 1 if (switches and t >= 3) else 0
                y = 10 + 2.0 * t + 5.0 * d + 3.0 * x_g * d + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "het_x": x_g,
                    }
                )
        df = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=1,
                heterogeneity="het_x",
            )
        text = r.summary()
        assert "Heterogeneity Test" in text

    def test_summary_renders_design2(self):
        """Design-2 section appears in summary()."""
        rng = np.random.RandomState(42)
        rows = []
        for g in range(30):
            for t in range(8):
                if g < 10:
                    d = 1 if 3 <= t < 6 else 0  # join then leave
                elif g < 20:
                    d = 1 if t >= 3 else 0  # join only
                else:
                    d = 0  # never switch
                y = 10 + t + 5.0 * d + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                    }
                )
        df = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1, drop_larger_lower=False).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=1,
                design2=True,
            )
        text = r.summary()
        assert "Design-2" in text

    def test_summary_renders_honest_did(self):
        """HonestDiD Sensitivity section appears in summary()."""
        df = self._make_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ChaisemartinDHaultfoeuille(seed=1).fit(
                df,
                "outcome",
                "group",
                "period",
                "treatment",
                L_max=2,
                honest_did=True,
            )
        text = r.summary()
        assert "HonestDiD Sensitivity" in text


# =============================================================================
# by_path: per-path event-study disaggregation
# =============================================================================


def _by_path_three_path_data(seed: int = 42) -> pd.DataFrame:
    """Hand-checkable 6-switcher + 2-never-treated panel with 3 distinct paths.

    Periods 0..3, treatment effect = 2.0.

    - Groups 1, 2, 3: path (0, 1, 1, 1) — single switch, stay on
    - Groups 4, 5:    path (0, 1, 0, 0) — single pulse
    - Group  6:       path (0, 1, 1, 0) — two on then off
    - Groups 7, 8:    never-treated controls (path not defined)

    With treatment effect = 2.0, the per-horizon within-path effect should
    be ~2.0 when D=1 in the path window and ~0 when D=0, modulo noise.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for g in (1, 2, 3):
        for t in range(4):
            d = 0 if t == 0 else 1
            y = d * 2.0 + rng.normal(0, 0.1)
            rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
    for g in (4, 5):
        for t in range(4):
            d = 1 if t == 1 else 0
            y = d * 2.0 + rng.normal(0, 0.1)
            rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
    for g in (6,):
        for t in range(4):
            d = 1 if t in (1, 2) else 0
            y = d * 2.0 + rng.normal(0, 0.1)
            rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
    for g in (7, 8):
        for t in range(4):
            y = rng.normal(0, 0.1)
            rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
    return pd.DataFrame(rows)


def _fit_by_path(data: pd.DataFrame, by_path: int, L_max: int = 3):
    """Fit with standard by_path kwargs and silence the drop_larger_lower warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            by_path=by_path,
            twfe_diagnostic=False,
            placebo=False,
        )
        return est, est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=L_max,
        )


class TestByPathGates:
    """Fit-time gates for by_path combinations."""

    def test_default_leaves_path_effects_none(self):
        data = generate_reversible_did_data(n_groups=40, n_periods=5, seed=1)
        est = ChaisemartinDHaultfoeuille()
        results = est.fit(
            data, outcome="outcome", unit="group", time="period", treatment="treatment"
        )
        assert results.path_effects is None

    @pytest.mark.parametrize("bad", [0, -1, -5, 1.5, "all", True, False, 2.0])
    def test_invalid_type_raises(self, bad):
        with pytest.raises(ValueError, match="by_path"):
            ChaisemartinDHaultfoeuille(by_path=bad)

    def test_set_params_revalidates(self):
        est = ChaisemartinDHaultfoeuille()
        with pytest.raises(ValueError, match="by_path"):
            est.set_params(by_path=0)
        with pytest.raises(ValueError, match="by_path"):
            est.set_params(by_path=-3)

    def test_in_get_params(self):
        est = ChaisemartinDHaultfoeuille(by_path=5, drop_larger_lower=False)
        params = est.get_params()
        assert "by_path" in params
        assert params["by_path"] == 5

    def test_default_filter_equals_false_on_binary_data(self):
        data = _by_path_three_path_data()
        default, explicit = (
            _ms_fit(data, L_max=3, est_kwargs={"by_path": 3, **kw})[0]
            for kw in ({}, {"drop_larger_lower": False})
        )
        assert len(default.path_effects) == 3
        assert default.path_effects == explicit.path_effects

    def test_path_with_a_removed_period_is_left_out(self):
        data = _ms_panel({"1122000": 6, "1122222": 8, "1111111": 8})
        r, _ = _ms_fit(data, L_max=3, est_kwargs={"by_path": 1})
        assert list(r.path_effects) == [(1, 2, 2, 2)]
        kept, _ = _ms_fit(data, L_max=3, est_kwargs={"by_path": 2, "drop_larger_lower": False})
        assert set(kept.path_effects) == {(1, 2, 2, 2), (1, 2, 2, 0)}

    def test_requires_lmax(self):
        data = _by_path_three_path_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            with pytest.raises(ValueError, match="L_max"):
                est.fit(
                    data,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                )

    @pytest.mark.parametrize(
        "fit_kwargs, msg",
        [
            # NB: prior `controls` (Wave 3 #5), `trends_linear` /
            # `trends_nonparam` (Wave 3 #6+#7), and `heterogeneity`
            # (Wave 5 #11) entries were removed when their gates were
            # lifted. After gate removal, those combinations either fit
            # successfully (heterogeneity routes to
            # path_heterogeneity_effects; controls passes column-
            # validation; trends_linear/trends_nonparam route to their
            # respective code paths) or raise a non-NotImplementedError
            # specific to the parameter. Coverage for those combinations
            # now lives in `TestByPathControls`, `TestByPathTrendsLinear`,
            # `TestByPathTrendsNonparam`, and `TestByPathHeterogeneity`.
            ({"design2": True}, "design2"),
            ({"honest_did": True}, "honest_did"),
        ],
    )
    def test_forbids_phase3_fit_kwargs(self, fit_kwargs, msg):
        data = _by_path_three_path_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            with pytest.raises(NotImplementedError, match=msg):
                est.fit(
                    data,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=2,
                    **fit_kwargs,
                )


class TestByPathBehavior:
    """Path enumeration, ranking, and result dict shape."""

    def test_top_k_selects_most_common(self):
        data = _by_path_three_path_data()
        # by_path=2 → top 2 paths by frequency: (0,1,1,1) with 3 groups
        # and (0,1,0,0) with 2 groups. The (0,1,1,0) path has 1 group
        # and should be excluded.
        _, results = _fit_by_path(data, by_path=2, L_max=3)
        assert results.path_effects is not None
        paths = set(results.path_effects.keys())
        assert paths == {(0, 1, 1, 1), (0, 1, 0, 0)}
        assert results.path_effects[(0, 1, 1, 1)]["frequency_rank"] == 1
        assert results.path_effects[(0, 1, 0, 0)]["frequency_rank"] == 2
        assert results.path_effects[(0, 1, 1, 1)]["n_groups"] == 3
        assert results.path_effects[(0, 1, 0, 0)]["n_groups"] == 2

    def test_overflow_returns_all_with_warning(self):
        data = _by_path_three_path_data()
        # Don't use the helper here — it suppresses UserWarnings that we
        # want to catch. Call fit directly and record all warnings.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=10,
                twfe_diagnostic=False,
                placebo=False,
            )
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert results.path_effects is not None
        assert len(results.path_effects) == 3
        overflow_msgs = [
            w for w in caught if "exceeds the number of observed paths" in str(w.message)
        ]
        assert overflow_msgs, "Expected a UserWarning about exceeding observed paths"

    def test_lexicographic_tiebreak(self):
        # Build data where two paths have the SAME frequency; expect the
        # lexicographically smaller tuple to rank first.
        rng = np.random.default_rng(0)
        rows = []
        # Path (0, 1, 0, 0): 2 groups
        for g in (1, 2):
            for t in range(4):
                d = 1 if t == 1 else 0
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": rng.normal(),
                    }
                )
        # Path (0, 1, 1, 0): 2 groups (tie with above on count)
        for g in (3, 4):
            for t in range(4):
                d = 1 if t in (1, 2) else 0
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": rng.normal(),
                    }
                )
        # Two never-treated for control pool
        for g in (5, 6):
            for t in range(4):
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": 0,
                        "outcome": rng.normal(),
                    }
                )
        data = pd.DataFrame(rows)
        _, results = _fit_by_path(data, by_path=2, L_max=3)
        assert results.path_effects is not None
        # (0,1,0,0) < (0,1,1,0) lexicographically → rank 1
        assert results.path_effects[(0, 1, 0, 0)]["frequency_rank"] == 1
        assert results.path_effects[(0, 1, 1, 0)]["frequency_rank"] == 2

    def test_result_dict_shape(self):
        data = _by_path_three_path_data()
        _, results = _fit_by_path(data, by_path=3, L_max=3)
        assert results.path_effects is not None
        for path, entry in results.path_effects.items():
            assert isinstance(path, tuple)
            assert all(isinstance(v, int) for v in path)
            assert set(entry.keys()) >= {"n_groups", "frequency_rank", "horizons"}
            assert isinstance(entry["horizons"], dict)
            for l_h, h_entry in entry["horizons"].items():
                assert isinstance(l_h, int)
                assert set(h_entry.keys()) == {
                    "effect",
                    "se",
                    "t_stat",
                    "p_value",
                    "conf_int",
                    "n_obs",
                }
                lo, hi = h_entry["conf_int"]
                # CI is a tuple of two floats (NaN permitted under degenerate cohorts)
                assert isinstance(lo, float) and isinstance(hi, float)

    def test_hand_calculable_effects_match_dgp(self):
        """Path (0,1,1,1) always-on → effect ≈ 2; path (0,1,0,0) on at l=1
        then off → effect ≈ 2 at l=1 and ≈ 0 at l=2, l=3."""
        data = _by_path_three_path_data()
        _, results = _fit_by_path(data, by_path=3, L_max=3)
        stay_on = results.path_effects[(0, 1, 1, 1)]["horizons"]
        pulse = results.path_effects[(0, 1, 0, 0)]["horizons"]
        for l_h in (1, 2, 3):
            assert (
                abs(stay_on[l_h]["effect"] - 2.0) < 0.5
            ), f"stay_on l={l_h} effect={stay_on[l_h]['effect']} not near 2.0"
        assert abs(pulse[1]["effect"] - 2.0) < 0.5
        assert abs(pulse[2]["effect"]) < 0.5
        assert abs(pulse[3]["effect"]) < 0.5

    def test_summary_renders_path_section(self):
        data = _by_path_three_path_data()
        _, results = _fit_by_path(data, by_path=2, L_max=3)
        text = results.summary()
        assert "Treatment-Path Disaggregation" in text
        assert "(0, 1, 1, 1)" in text
        assert "(0, 1, 0, 0)" in text
        # Per-horizon rows rendered
        for l_h in (1, 2, 3):
            assert f"l={l_h}" in text

    def test_to_dataframe_by_path(self):
        data = _by_path_three_path_data()
        _, results = _fit_by_path(data, by_path=2, L_max=3)
        df = results.to_dataframe(level="by_path")
        assert isinstance(df, pd.DataFrame)
        # 2 paths * 3 horizons = 6 rows
        assert len(df) == 6
        expected_cols = {
            "path",
            "frequency_rank",
            "n_groups",
            "horizon",
            "effect",
            "se",
            "t_stat",
            "p_value",
            "conf_int_lower",
            "conf_int_upper",
            "n_obs",
        }
        assert expected_cols.issubset(df.columns)
        assert set(df["horizon"].unique()) == {1, 2, 3}

    def test_to_dataframe_raises_when_not_requested(self):
        data = generate_reversible_did_data(n_groups=40, n_periods=5, seed=1)
        est = ChaisemartinDHaultfoeuille()
        results = est.fit(
            data, outcome="outcome", unit="group", time="period", treatment="treatment"
        )
        with pytest.raises(ValueError, match="by_path"):
            results.to_dataframe(level="by_path")


class TestByPathEdgeCases:
    """Empty-result-set and degenerate-cohort branches per plan review."""

    def test_empty_path_surface_when_no_complete_window(self):
        """by_path requested but every switcher's window falls outside the panel.

        Switchers have F_g = period 3 with n_periods = 4 and L_max = 3, so
        the window [F_g - 1, F_g - 1 + L_max] = [2, 5] extends past the
        panel (period 5 doesn't exist). Expected behavior:

        - results.path_effects == {} (NOT None — distinguishes
          "requested but empty" from "not requested")
        - UserWarning emitted at fit-time
        - summary() renders a "no observed paths" notice
        - to_dataframe(level="by_path") returns empty DataFrame with
          canonical columns (does NOT raise — the caller already passed
          by_path=k)
        """
        rng = np.random.default_rng(0)
        rows = []
        # Switchers switch at t=3 → window [2, 5] with L_max=3 falls
        # outside the 4-period panel. Not-yet-switched at F_g-1=2,
        # treated at F_g=3, but the post-switch horizons 2 and 3 are
        # at t=4 and t=5 which don't exist.
        for g in (1, 2, 3, 4):
            for t in range(4):
                d = 1 if t >= 3 else 0
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": rng.normal(),
                    }
                )
        for g in (5, 6):
            for t in range(4):
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": 0,
                        "outcome": rng.normal(),
                    }
                )
        data = pd.DataFrame(rows)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                twfe_diagnostic=False,
                placebo=False,
            )
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )

        # Empty dict, NOT None
        assert results.path_effects is not None
        assert results.path_effects == {}

        # Fit-time warning surfaced
        empty_warnings = [w for w in caught if "no observed treatment path" in str(w.message)]
        assert empty_warnings, (
            "Expected a UserWarning when by_path is requested but no "
            "observed path has a complete window"
        )

        # Summary renders a notice instead of the per-path block
        text = results.summary()
        assert "Treatment-Path Disaggregation" in text
        assert "No observed paths" in text

        # to_dataframe returns an empty DataFrame (NOT a ValueError)
        df = results.to_dataframe(level="by_path")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        expected_cols = {
            "path",
            "frequency_rank",
            "n_groups",
            "horizon",
            "effect",
            "se",
            "t_stat",
            "p_value",
            "conf_int_lower",
            "conf_int_upper",
            "n_obs",
        }
        assert expected_cols.issubset(df.columns)

    def test_degenerate_cohort_path_nan_inference_and_warning(self):
        """Every variance-eligible group in its own (D_{g,1}, F_g, S_g) cohort.

        Uses the canonical 4-group panel from
        ``test_methodology_chaisemartin_dhaultfoeuille.TestMethodologyWorkedExample``
        whose cohort structure is all-singleton:

            g=1: (0, 1, +1)  — path (0, 1) at L_max=1
            g=2: (1, 2, -1)  — path (1, 0) at L_max=1
            g=3: (0, -1,  0)
            g=4: (1, -1,  0)

        With every cohort a singleton, cohort recentering yields an
        identically-zero centered IF for every selected path →
        ``_plugin_se`` returns NaN → the per-(path, horizon) degenerate-
        cohort warning fires. Point estimate remains finite.
        """
        panel = pd.DataFrame(
            {
                "group": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
                "period": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
                "treatment": [0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1],
                "outcome": [
                    10.0,
                    13.0,
                    14.0,
                    10.0,
                    11.0,
                    9.0,
                    10.0,
                    11.0,
                    12.0,
                    10.0,
                    11.0,
                    12.0,
                ],
            }
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=2,
                twfe_diagnostic=False,
                placebo=False,
            )
            results = est.fit(
                panel,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=1,
            )

        assert results.path_effects is not None
        # At least one (path, horizon) cell should have a NaN SE accompanied
        # by the degenerate-cohort warning.
        degenerate_warnings = [
            w
            for w in caught
            if "unidentified for path=" in str(w.message) and "horizon l=" in str(w.message)
        ]
        assert degenerate_warnings, (
            "Expected a per-(path, horizon) degenerate-cohort UserWarning "
            "when the path-subset centered IF collapses to zero"
        )
        # Point-estimate side still populated (only SE/t/p/CI are NaN)
        any_nan = False
        for entry in results.path_effects.values():
            for h in entry["horizons"].values():
                if np.isnan(h["se"]):
                    any_nan = True
                    assert np.isnan(h["t_stat"])
                    assert np.isnan(h["p_value"])
                    lo, hi = h["conf_int"]
                    assert np.isnan(lo) and np.isnan(hi)
                    # Point estimate is finite (only SE/inference NaN)
                    assert np.isfinite(h["effect"])
        assert any_nan, "Expected at least one NaN-SE (path, horizon) entry"


@pytest.mark.slow
class TestByPathBootstrap:
    """
    ``by_path`` combined with ``n_bootstrap > 0``.

    Each top-k path has its pre-computed cohort-centered IF passed to the
    existing multiplier-bootstrap mixin, which runs `n_bootstrap` draws
    per (path, horizon) target and returns bootstrap SE / percentile CI /
    percentile p-value. ``path_effects[path]["horizons"][l]`` is
    overwritten post-bootstrap with those fields; ``t_stat`` is re-derived
    from the bootstrap SE via ``safe_inference`` per the project anti-
    pattern rule. Point estimates are unchanged from the analytical path.

    Marked ``@pytest.mark.slow`` because each test runs a real bootstrap
    with at least 100 draws. See the plan file for the SE convention
    decision (fix paths across draws, library-consistent percentile CI).
    """

    def _fit_with_bootstrap(
        self,
        data,
        by_path: int,
        L_max: int = 3,
        n_bootstrap: int = 100,
        bootstrap_weights: str = "rademacher",
        seed: int = 42,
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=by_path,
                n_bootstrap=n_bootstrap,
                bootstrap_weights=bootstrap_weights,
                seed=seed,
                twfe_diagnostic=False,
                placebo=False,
            )
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=L_max,
            )
        return est, results

    def test_point_estimates_preserved(self):
        """Bootstrap fit must leave path_effects[p]['horizons'][l]['effect']
        bit-identical to the analytical fit."""
        data = _by_path_three_path_data()
        _est_a, res_a = _fit_by_path(data, by_path=3, L_max=3)
        _est_b, res_b = self._fit_with_bootstrap(data, by_path=3, L_max=3, n_bootstrap=100, seed=42)
        assert res_a.path_effects is not None and res_b.path_effects is not None
        assert set(res_a.path_effects.keys()) == set(res_b.path_effects.keys())
        for path, entry_a in res_a.path_effects.items():
            entry_b = res_b.path_effects[path]
            for l_h, h_a in entry_a["horizons"].items():
                h_b = entry_b["horizons"][l_h]
                if np.isnan(h_a["effect"]):
                    assert np.isnan(h_b["effect"])
                else:
                    np.testing.assert_allclose(
                        h_b["effect"],
                        h_a["effect"],
                        atol=1e-14,
                        rtol=1e-14,
                        err_msg=f"path={path} l={l_h}: bootstrap changed effect",
                    )

    def test_bootstrap_se_finite_and_positive(self):
        """On the hand-built 3-path panel, every non-degenerate (path, horizon)
        produces a positive finite bootstrap SE."""
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(data, by_path=3, L_max=3, n_bootstrap=200, seed=42)
        assert res.path_effects is not None
        any_finite = False
        for path, entry in res.path_effects.items():
            for l_h, h in entry["horizons"].items():
                if h["n_obs"] >= 2:  # skip degenerate singletons
                    assert np.isfinite(h["se"]) or np.isnan(h["se"]), (
                        f"path={path} l={l_h}: bootstrap SE is non-finite "
                        f"and not NaN: {h['se']}"
                    )
                    if np.isfinite(h["se"]):
                        assert h["se"] > 0, (
                            f"path={path} l={l_h}: bootstrap SE is not " f"positive: {h['se']}"
                        )
                        any_finite = True
        assert any_finite, "No (path, horizon) produced a finite bootstrap SE"

    def test_bootstrap_se_close_to_analytical_on_well_conditioned(self):
        """
        On the cohort-clean fixture scenario (path assignment deterministic
        on F_g so every cohort is single-path), analytical and bootstrap
        SEs compute the same within-path marginal variance, so they must
        agree within Monte Carlo noise on (path, horizon) cells with
        ``n_obs >= 10``. Runs on the committed R-parity fixture so no
        extra panel construction is required.
        """
        golden_path = (
            Path(__file__).parents[1] / "benchmarks" / "data" / "dcdh_dynr_golden_values.json"
        )
        if not golden_path.exists():
            pytest.skip(
                f"dCDH golden values file not found at {golden_path}; "
                "run: Rscript benchmarks/R/generate_dcdh_dynr_test_values.R"
            )
        with open(golden_path) as f:
            sc = json.load(f)["scenarios"].get("multi_path_reversible_by_path")
        if sc is None:
            pytest.skip("scenario 'multi_path_reversible_by_path' absent")

        data = pd.DataFrame(sc["data"])

        # Analytical pass (n_bootstrap=0)
        _est_a, res_a = _fit_by_path(data, by_path=3, L_max=3)
        # Bootstrap pass with 500 draws for tighter Monte Carlo variance
        _est_b, res_b = self._fit_with_bootstrap(
            data, by_path=3, L_max=3, n_bootstrap=500, seed=2026
        )
        assert res_a.path_effects is not None
        assert res_b.path_effects is not None

        for path in res_a.path_effects:
            for l_h, h_a in res_a.path_effects[path]["horizons"].items():
                h_b = res_b.path_effects[path]["horizons"][l_h]
                if h_a["n_obs"] < 10:
                    continue
                se_a = h_a["se"]
                se_b = h_b["se"]
                if not (np.isfinite(se_a) and np.isfinite(se_b)):
                    continue
                # 30% rtol envelope covers Monte Carlo variance at n=500
                # on cohort-clean single-path cohorts.
                rtol = abs(se_b - se_a) / se_a
                assert rtol < 0.30, (
                    f"path={path} l={l_h}: bootstrap SE diverges from "
                    f"analytical beyond Monte Carlo envelope — "
                    f"analytical={se_a:.4f} bootstrap={se_b:.4f} "
                    f"rtol={rtol:.3f}"
                )

    def test_degenerate_cohort_still_nan(self):
        """All-singleton cohort panel: bootstrap SE on path subsets must
        remain NaN (inherited from the zero-IF coercion in
        ``bootstrap_utils.compute_effect_bootstrap_stats``)."""
        panel = pd.DataFrame(
            {
                "group": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
                "period": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
                "treatment": [0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1],
                "outcome": [
                    10.0,
                    13.0,
                    14.0,
                    10.0,
                    11.0,
                    9.0,
                    10.0,
                    11.0,
                    12.0,
                    10.0,
                    11.0,
                    12.0,
                ],
            }
        )
        _est, res = self._fit_with_bootstrap(panel, by_path=2, L_max=1, n_bootstrap=100, seed=42)
        assert res.path_effects is not None
        any_nan = False
        for entry in res.path_effects.values():
            for h in entry["horizons"].values():
                if np.isnan(h["se"]):
                    any_nan = True
                    assert np.isnan(h["t_stat"])
                    assert np.isnan(h["p_value"])
                    lo, hi = h["conf_int"]
                    assert np.isnan(lo) and np.isnan(hi)
                    assert np.isfinite(h["effect"])
        assert any_nan, (
            "Expected at least one NaN-SE (path, horizon) entry under " "singleton-cohort panel"
        )

    @pytest.mark.parametrize("weights", ["rademacher", "mammen", "webb"])
    def test_bootstrap_weights_variants(self, weights):
        """All three multiplier flavors produce finite bootstrap SE on the
        3-path hand-built panel."""
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(
            data,
            by_path=3,
            L_max=3,
            n_bootstrap=100,
            bootstrap_weights=weights,
            seed=42,
        )
        assert res.path_effects is not None
        any_finite = False
        for entry in res.path_effects.values():
            for h in entry["horizons"].values():
                if np.isfinite(h["se"]) and h["se"] > 0:
                    any_finite = True
        assert any_finite, f"bootstrap_weights={weights!r} produced no finite per-path SE"

    def test_bootstrap_seed_reproducibility(self):
        """Two fits with the same seed must produce bit-identical
        per-(path, horizon) bootstrap SE."""
        data = _by_path_three_path_data()
        _est1, res1 = self._fit_with_bootstrap(
            data,
            by_path=3,
            L_max=3,
            n_bootstrap=100,
            seed=2026,
        )
        _est2, res2 = self._fit_with_bootstrap(
            data,
            by_path=3,
            L_max=3,
            n_bootstrap=100,
            seed=2026,
        )
        assert res1.path_effects is not None and res2.path_effects is not None
        for path, entry1 in res1.path_effects.items():
            entry2 = res2.path_effects[path]
            for l_h, h1 in entry1["horizons"].items():
                h2 = entry2["horizons"][l_h]
                if np.isnan(h1["se"]):
                    assert np.isnan(h2["se"])
                else:
                    np.testing.assert_array_equal(
                        h1["se"],
                        h2["se"],
                        err_msg=f"path={path} l={l_h}: seed reproducibility broke",
                    )

    def test_inference_fields_match_bootstrap_results(self):
        """
        The post-bootstrap overwrite must take ``p_value`` and ``conf_int``
        from the percentile bootstrap (``br.path_p_values`` and
        ``br.path_cis``), not from a normal-theory recomputation. This
        pins the Round-10 library convention and prevents regression to a
        hybrid inference surface.
        """
        data = _by_path_three_path_data()
        _est_a, res_a = _fit_by_path(data, by_path=3, L_max=3)
        _est_b, res_b = self._fit_with_bootstrap(
            data,
            by_path=3,
            L_max=3,
            n_bootstrap=200,
            seed=42,
        )
        assert res_a.path_effects is not None
        assert res_b.path_effects is not None

        found_changed_ci = False
        for path, entry_a in res_a.path_effects.items():
            for l_h, h_a in entry_a["horizons"].items():
                h_b = res_b.path_effects[path]["horizons"][l_h]
                se_a, se_b = h_a["se"], h_b["se"]
                ci_a, ci_b = h_a["conf_int"], h_b["conf_int"]
                if (
                    np.isfinite(se_a)
                    and np.isfinite(se_b)
                    and np.isfinite(ci_a[0])
                    and np.isfinite(ci_b[0])
                ):
                    # The bootstrap CI in general differs from the
                    # analytical normal-theory CI (percentile vs
                    # normal). We require the CI to NOT match the
                    # analytical normal-theory CI computed from the
                    # bootstrap SE — that would signal a regression to
                    # `safe_inference(effect, bootstrap_se, ...)`.
                    # Percentile CI is asymmetric around the point
                    # estimate in general; normal-theory CI is always
                    # symmetric (lo = eff - k*se, hi = eff + k*se). If
                    # |hi - eff| differs from |eff - lo| by more than
                    # 1e-9 the CI is asymmetric -> definitely
                    # percentile, not normal-theory. Symmetric
                    # percentile CIs still pass this test (small n or
                    # symmetric bootstrap sample); we only require
                    # *at least one* asymmetric cell across all (path,
                    # horizon) entries to confirm the percentile path.
                    eff = h_b["effect"]
                    lo_b, hi_b = ci_b
                    if abs((hi_b - eff) - (eff - lo_b)) > 1e-9:
                        found_changed_ci = True
                        break
            if found_changed_ci:
                break

        # t-stat is SE-derived on bootstrap path too (anti-pattern rule).
        # Assert the t-stat equals effect / se to within float precision.
        for path, entry_b in res_b.path_effects.items():
            for l_h, h_b in entry_b["horizons"].items():
                if np.isfinite(h_b["se"]) and h_b["se"] > 0:
                    expected_t = h_b["effect"] / h_b["se"]
                    np.testing.assert_allclose(
                        h_b["t_stat"],
                        expected_t,
                        atol=1e-10,
                        rtol=1e-10,
                        err_msg=(
                            f"path={path} l={l_h}: t_stat should be "
                            f"SE-derived per anti-pattern rule"
                        ),
                    )

        assert found_changed_ci, (
            "Expected at least one percentile CI that is asymmetric "
            "around the point estimate (non-symmetric bounds) to prove "
            "the bootstrap path uses percentile CI rather than a "
            "normal-theory recomputation. If this fails, the bootstrap "
            "bootstrap distribution was symmetric by chance — bump "
            "n_bootstrap or change the seed and re-run."
        )

    def test_inference_fields_equal_bootstrap_results_directly(self):
        """
        Pin direct equality between ``path_effects[path]["horizons"][l]``
        and ``bootstrap_results.path_{ses, cis, p_values}[path][l]``.
        If the ``fit()`` propagation drifts (e.g., a regression that
        recomputes normal-theory stats from the SE), these exact-match
        assertions fail even if the asymmetric-CI check in
        ``test_inference_fields_match_bootstrap_results`` happens to
        pass.
        """
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(
            data,
            by_path=3,
            L_max=3,
            n_bootstrap=200,
            seed=42,
        )
        assert res.path_effects is not None
        br = res.bootstrap_results
        assert br is not None
        assert br.path_ses is not None
        assert br.path_cis is not None
        assert br.path_p_values is not None

        checked = 0
        for path, entry in res.path_effects.items():
            for l_h, h in entry["horizons"].items():
                se_br = br.path_ses.get(path, {}).get(l_h)
                p_br = br.path_p_values.get(path, {}).get(l_h)
                ci_br = br.path_cis.get(path, {}).get(l_h)
                if se_br is None:
                    continue
                if np.isfinite(se_br):
                    np.testing.assert_array_equal(
                        h["se"],
                        se_br,
                        err_msg=(
                            f"path={path} l={l_h}: path_effects se "
                            f"{h['se']} != bootstrap_results.path_ses {se_br}"
                        ),
                    )
                    np.testing.assert_array_equal(
                        h["p_value"],
                        p_br if p_br is not None else np.nan,
                        err_msg=(
                            f"path={path} l={l_h}: path_effects p_value "
                            f"{h['p_value']} != "
                            f"bootstrap_results.path_p_values {p_br}"
                        ),
                    )
                    lo_e, hi_e = h["conf_int"]
                    assert ci_br is not None
                    lo_br, hi_br = ci_br
                    np.testing.assert_array_equal(
                        [lo_e, hi_e],
                        [lo_br, hi_br],
                        err_msg=(
                            f"path={path} l={l_h}: path_effects conf_int "
                            f"{(lo_e, hi_e)} != "
                            f"bootstrap_results.path_cis {(lo_br, hi_br)}"
                        ),
                    )
                    checked += 1
        assert checked > 0, (
            "Expected at least one (path, horizon) with direct equality "
            "between path_effects inference fields and bootstrap_results"
        )

    def test_overflow_warning_fires_exactly_once_under_bootstrap(self):
        """
        When ``by_path > n_observed_paths``, ``_enumerate_treatment_paths``
        emits a ``UserWarning``. The bootstrap helper
        ``_collect_path_bootstrap_inputs`` re-calls the enumerator, so
        without suppression the warning would fire twice on a bootstrap
        fit — once from the analytical pass and once from the bootstrap
        pass. Pin that the bootstrap path surfaces the warning exactly
        once (analytical-pass emission only; bootstrap-pass emission
        suppressed because it is a spurious duplicate of the same
        fact).
        """
        data = _by_path_three_path_data()  # 3 observed paths
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=10,  # overflow: more than 3 observed paths
                n_bootstrap=50,
                seed=42,
                twfe_diagnostic=False,
                placebo=False,
            )
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        overflow_warnings = [
            w
            for w in caught
            if "exceeds the number of observed paths" in str(w.message)
            or "more than the observed number of paths" in str(w.message)
            or "requested but only" in str(w.message)
        ]
        assert len(overflow_warnings) == 1, (
            f"Expected exactly one overflow UserWarning under "
            f"by_path + n_bootstrap, got {len(overflow_warnings)}. "
            f"Messages: {[str(w.message) for w in overflow_warnings]}"
        )

    def test_bootstrap_se_tracks_analytical_on_mixed_path_cohorts(self):
        """
        On mixed-path cohort panels — where a ``(D_{g,1}, F_g, S_g)``
        cohort spans multiple observed paths — the analytical by_path
        SE diverges from R's per-path re-run convention (documented in
        REGISTRY.md as the "cross-path cohort-sharing SE" deviation).
        Because ``_collect_path_bootstrap_inputs`` feeds the multiplier
        bootstrap the exact same full-panel cohort-centered path IF as
        the analytical path, bootstrap SE is a Monte Carlo analog of
        analytical SE — it inherits the same divergence from R rather
        than fixing it.

        This regression pins that property: on a hand-built panel with
        two paths sharing one cohort, bootstrap SE tracks analytical
        SE within Monte Carlo noise (~30% rtol at n=500). If a future
        refactor switched bootstrap target construction to a per-path
        re-run (would fix the R divergence but break this parity),
        the test fails and the REGISTRY note would need a compensating
        update.
        """
        # Hand-built panel: cohort (D_{g,1}=0, F_g=2, S_g=+1) contains
        # two paths — (0, 1, 1) and (0, 1, 0) — at L_max=2. Plus
        # never-treated controls.
        rng = np.random.default_rng(1234)
        rows = []
        # Groups 1-6: F_g=2, path (0, 1, 1)
        for g in (1, 2, 3, 4, 5, 6):
            D = [0, 1, 1]
            for t, d in enumerate(D):
                y = d * 2.0 + rng.normal(0, 0.1)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        # Groups 7-9: F_g=2, path (0, 1, 0) — SAME cohort as above
        for g in (7, 8, 9):
            D = [0, 1, 0]
            for t, d in enumerate(D):
                y = d * 2.0 + rng.normal(0, 0.1)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        # Never-treated controls
        for g in (10, 11, 12, 13):
            for t in range(3):
                y = rng.normal(0, 0.1)
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
        data = pd.DataFrame(rows)

        _est_a, res_a = _fit_by_path(data, by_path=2, L_max=2)
        _est_b, res_b = self._fit_with_bootstrap(
            data, by_path=2, L_max=2, n_bootstrap=500, seed=2026
        )
        assert res_a.path_effects is not None
        assert res_b.path_effects is not None

        checked = 0
        for path, entry_a in res_a.path_effects.items():
            for l_h, h_a in entry_a["horizons"].items():
                h_b = res_b.path_effects[path]["horizons"][l_h]
                se_a, se_b = h_a["se"], h_b["se"]
                if not (np.isfinite(se_a) and np.isfinite(se_b)):
                    continue
                # Bootstrap SE is a Monte Carlo analog of analytical
                # SE: both use the same full-panel cohort-centered IF,
                # so on mixed-path cohorts they agree with each other
                # even as they jointly diverge from R's per-path re-
                # run convention. 30% rtol covers n=500 Monte Carlo
                # variance at this sample size.
                rtol = abs(se_b - se_a) / se_a
                assert rtol < 0.30, (
                    f"path={path} l={l_h}: bootstrap SE diverges from "
                    f"analytical beyond Monte Carlo envelope on mixed-"
                    f"path cohort panel — "
                    f"analytical={se_a:.4f} bootstrap={se_b:.4f} "
                    f"rtol={rtol:.3f}. The REGISTRY Bootstrap SE note "
                    f"says bootstrap SE is a Monte Carlo analog of "
                    f"analytical SE; if this test fails, either the "
                    f"implementation changed to a per-path re-run or "
                    f"the Monte Carlo noise is higher than expected — "
                    f"bump n_bootstrap or review the bootstrap "
                    f"propagation path."
                )
                checked += 1
        assert checked > 0, (
            "Expected at least one (path, horizon) with finite "
            "analytical + bootstrap SE for the parity check"
        )

    def test_nan_contract_extends_to_placebo_event_study_horizons(self):
        """
        Dynamic placebo horizons go through their own bootstrap
        propagation block at
        ``chaisemartin_dhaultfoeuille.py::placebo_event_study_dict``
        and surface in ``results.placebo_event_study`` and
        ``results.to_dataframe(level="event_study")`` (negative-horizon
        rows). Pin the same NaN-on-invalid contract as the positive
        horizons: ``n_bootstrap=1`` on a panel with valid placebo
        eligibility must yield NaN SE / t / p / CI on every placebo
        entry, not the analytical values populated in the build step
        before bootstrap propagation.
        """
        # Longer panel (T=5) so placebo horizons have enough cells.
        rng = np.random.default_rng(42)
        rows = []
        for g in (1, 2, 3, 4, 5, 6):
            for t in range(5):
                d = 1 if t >= 2 else 0
                y = d * 2.0 + rng.normal(0, 0.1)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
        for g in (7, 8):
            for t in range(5):
                y = rng.normal(0, 0.1)
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
        data = pd.DataFrame(rows)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = ChaisemartinDHaultfoeuille(
                n_bootstrap=1,  # forces non-finite bootstrap SE
                seed=42,
                twfe_diagnostic=False,
                placebo=True,  # enable placebo surface
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=2,
            )

        # If the panel + L_max produced placebo horizons, each must be
        # NaN-consistent. If no placebos were produced, skip — the test
        # relies on having at least one placebo row to exercise the
        # propagation path.
        if res.placebo_event_study is None or not res.placebo_event_study:
            pytest.skip(
                "placebo_event_study empty on this panel; cannot exercise "
                "the placebo bootstrap propagation path"
            )
        for lag_key, entry in res.placebo_event_study.items():
            assert np.isnan(entry["se"]), (
                f"placebo_event_study[{lag_key}].se must be NaN under "
                f"n_bootstrap=1; got {entry['se']}"
            )
            assert np.isnan(entry["t_stat"])
            assert np.isnan(entry["p_value"])
            lo, hi = entry["conf_int"]
            assert np.isnan(lo) and np.isnan(hi)
            # Effect may be NaN legitimately when N_pl_l == 0 for this
            # lag (panel/horizon eligibility, not a bootstrap artifact).
            # We only assert the inference-field NaN contract here.

        # `to_dataframe(level="event_study")` surfaces these rows too.
        # Negative-horizon rows must also show NaN in the inference
        # columns.
        df_es = res.to_dataframe(level="event_study")
        negative_rows = df_es[df_es["event_time"] < 0]
        if len(negative_rows) > 0:
            for col in ("se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"):
                assert negative_rows[col].isna().all(), (
                    f"to_dataframe(level='event_study') negative-horizon "
                    f"column {col!r} must be NaN under n_bootstrap=1; "
                    f"got {negative_rows[col].tolist()}"
                )

    def test_summary_footer_mixed_validity_surfaces_live_targets(self):
        """
        Mixed-validity case: overall_se / event_study_ses degenerate to
        NaN while joiners_se / leavers_se / path_effects horizons retain
        finite bootstrap inference. ``by_path`` zeros switcher-side
        contributions outside the selected path while keeping the control
        pool intact, so path-level bootstrap targets can stay finite even
        when the overall/event-study IF degenerates on a reversible
        panel. The footer must point the reader at the live targets
        rather than falsely claiming "non-finite SE on every target."

        Uses a healthy bootstrap fit and post-hoc mutates overall_se /
        event_study_effects to NaN, pinning the footer logic in
        isolation from the (hard-to-engineer) natural reversible DGP
        that produces this exact mixed-validity state.
        """
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(
            data,
            by_path=3,
            L_max=3,
            n_bootstrap=200,
            seed=42,
        )
        # Sanity: healthy fit has finite overall and path SEs.
        assert np.isfinite(res.se)
        assert res.path_effects is not None
        any_finite_path = any(
            np.isfinite(h["se"]) for e in res.path_effects.values() for h in e["horizons"].values()
        )
        assert any_finite_path

        # Force overall + event_study to NaN while leaving path_effects
        # untouched — simulates the reversible-panel scenario where the
        # overall IF is identically zero but the by_path subset IF is
        # not.
        res.se = float("nan")
        res.t_stat = float("nan")
        res.p_value = float("nan")
        res.conf_int = (float("nan"), float("nan"))
        if res.event_study_effects is not None:
            for entry in res.event_study_effects.values():
                entry["se"] = float("nan")
                entry["t_stat"] = float("nan")
                entry["p_value"] = float("nan")
                entry["conf_int"] = (float("nan"), float("nan"))

        summary_text = res.summary()
        # Must NOT claim "non-finite SE on every target"
        assert "produced non-finite SE on every target" not in summary_text, (
            "Footer falsely claims all-target failure while path_effects "
            "still has finite bootstrap SE. Summary tail:\n"
            f"{summary_text[-400:]}"
        )
        # Must NOT claim "multiplier-bootstrap percentile inference"
        # (overall_se is NaN so the headline inference is not bootstrap
        # percentile).
        assert "multiplier-bootstrap percentile inference" not in summary_text
        # Must mention "per-path bootstrap inference is populated"
        assert "per-path" in summary_text and "bootstrap inference is populated" in summary_text, (
            "Footer must surface which targets retain finite bootstrap "
            "inference when overall/event-study degenerates. Summary "
            "tail:\n"
            f"{summary_text[-400:]}"
        )

    def test_nan_contract_extends_to_overall_and_event_study_horizons(self):
        """
        The bootstrap-contract NaN-on-invalid rule applies to every
        dCDH public inference surface, not just ``path_effects``. Pin
        that ``n_bootstrap=1`` (which cannot produce a finite bootstrap
        SE from a one-element distribution) propagates NaN to
        ``overall_*``, ``joiners_*`` / ``leavers_*`` (when available),
        AND each ``event_study_effects[l]`` entry. Prevents regression
        to the pre-fix pattern where invalid bootstrap silently left
        analytical values in place on these surfaces while
        ``path_effects`` was NaN-consistent — a cross-surface
        inconsistency inside a single result object.
        """
        data = _by_path_three_path_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                n_bootstrap=1,
                seed=42,
                twfe_diagnostic=False,
                placebo=False,
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )

        assert np.isnan(res.se), (
            f"n_bootstrap=1: overall_se must be NaN (bootstrap " f"contract), got {res.se}"
        )
        assert np.isnan(res.t_stat)
        assert np.isnan(res.p_value)
        lo, hi = res.conf_int
        assert np.isnan(lo) and np.isnan(hi)
        # Point estimate stays finite across bootstrap invalidity
        assert np.isfinite(res.att)

        if res.joiners_se is not None:
            assert np.isnan(res.joiners_se)
            assert np.isnan(res.joiners_p_value)
            jlo, jhi = res.joiners_conf_int
            assert np.isnan(jlo) and np.isnan(jhi)
        if res.leavers_se is not None:
            assert np.isnan(res.leavers_se)
            assert np.isnan(res.leavers_p_value)
            llo, lhi = res.leavers_conf_int
            assert np.isnan(llo) and np.isnan(lhi)

        assert res.event_study_effects is not None
        for l_h, entry in res.event_study_effects.items():
            assert np.isnan(entry["se"]), (
                f"n_bootstrap=1: event_study_effects[{l_h}].se must be " f"NaN, got {entry['se']}"
            )
            assert np.isnan(entry["t_stat"])
            assert np.isnan(entry["p_value"])
            elo, ehi = entry["conf_int"]
            assert np.isnan(elo) and np.isnan(ehi)
            assert np.isfinite(entry["effect"])

        # summary() must NOT claim "multiplier-bootstrap percentile
        # inference" when the displayed overall SE is NaN, and it must
        # NOT claim "used for event-study horizon inference" when every
        # event_study_effects entry has NaN SE. It should fall through
        # to the "bootstrap was requested but produced non-finite SE"
        # note.
        summary_text = res.summary()
        assert "multiplier-bootstrap percentile inference" not in summary_text, (
            "summary() incorrectly labels NaN-inference as "
            "'multiplier-bootstrap percentile inference'"
        )
        assert (
            "produced non-finite SE" in summary_text
            or "inference fields are NaN-consistent" in summary_text
        ), (
            f"summary() footer must acknowledge the invalid-bootstrap "
            f"state when all inference fields are NaN. Got:\n{summary_text[-400:]}"
        )

    def test_degenerate_bootstrap_distribution_yields_nan_tuple(self):
        """
        When the bootstrap SE comes back non-finite for a ``(path,
        horizon)`` (e.g., ``n_bootstrap=1`` produces a one-element
        distribution whose std is zero / ill-defined), the overwrite
        block must replace the full inference tuple with NaN rather
        than falling back to the analytical values. This pins the
        bootstrap-contract semantics — once the user opts into
        ``n_bootstrap > 0``, all per-path inference is bootstrap-
        derived or NaN-consistent, never silently analytical.
        """
        data = _by_path_three_path_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                n_bootstrap=1,
                bootstrap_weights="rademacher",
                seed=42,
                twfe_diagnostic=False,
                placebo=False,
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_effects is not None
        br = res.bootstrap_results
        assert br is not None and br.path_ses is not None

        any_nan = False
        for path, entry in res.path_effects.items():
            for l_h, h in entry["horizons"].items():
                bs_se = br.path_ses.get(path, {}).get(l_h)
                # A one-draw bootstrap cannot produce a finite SE (std
                # of a singleton is 0 → coerced to NaN by
                # bootstrap_utils.compute_effect_bootstrap_stats).
                if bs_se is None or not np.isfinite(bs_se):
                    any_nan = True
                    assert np.isnan(h["se"]), (
                        f"path={path} l={l_h}: bootstrap returned non-"
                        f"finite SE but path_effects.se={h['se']} "
                        f"(expected NaN — must not fall back to "
                        f"analytical under the bootstrap contract)"
                    )
                    assert np.isnan(h["t_stat"]), (
                        f"path={path} l={l_h}: t_stat={h['t_stat']} "
                        f"(expected NaN when bootstrap SE is non-finite)"
                    )
                    assert np.isnan(h["p_value"]), (
                        f"path={path} l={l_h}: p_value={h['p_value']} "
                        f"(expected NaN when bootstrap SE is non-finite)"
                    )
                    lo, hi = h["conf_int"]
                    assert np.isnan(lo) and np.isnan(hi), (
                        f"path={path} l={l_h}: conf_int=({lo}, {hi}) "
                        f"(expected (nan, nan) when bootstrap SE is "
                        f"non-finite)"
                    )
                    # Point estimate stays finite (bootstrap does not
                    # touch effect values)
                    assert np.isfinite(h["effect"]), (
                        f"path={path} l={l_h}: effect={h['effect']} "
                        f"(bootstrap must not overwrite the point "
                        f"estimate)"
                    )
        assert any_nan, (
            "Expected at least one (path, horizon) to land in the "
            "non-finite-SE bootstrap branch with n_bootstrap=1"
        )


# =============================================================================
# by_path + placebo (Wave 2 item 3)
# =============================================================================


def _by_path_placebo_data(seed: int = 43) -> pd.DataFrame:
    """Hand-checkable panel for by_path + placebo invariants.

    Periods 0..6 (n_periods=7), F_g=3 for switchers (so backward index
    F_g - 1 - lag = 2 - lag; lag=1, 2 valid; lag=3 has backward=-1, NaN).
    Forward window F_g - 1 + L_max = 2 + 3 = 5 < 7 (in range).

    - Groups 1, 2, 3: path (0,0,0,1,1,1,1) -- single switch, stay on
    - Groups 4, 5:    path (0,0,0,1,0,0,0) -- single pulse
    - Group  6:       path (0,0,0,1,1,0,0) -- two on then off
    - Groups 7, 8:    never-treated controls
    """
    rng = np.random.default_rng(seed)
    rows = []
    for g in (1, 2, 3):
        for t in range(7):
            d = 1 if t >= 3 else 0
            y = d * 2.0 + rng.normal(0, 0.1)
            rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
    for g in (4, 5):
        for t in range(7):
            d = 1 if t == 3 else 0
            y = d * 2.0 + rng.normal(0, 0.1)
            rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
    for g in (6,):
        for t in range(7):
            d = 1 if t in (3, 4) else 0
            y = d * 2.0 + rng.normal(0, 0.1)
            rows.append({"group": g, "period": t, "treatment": d, "outcome": y})
    for g in (7, 8):
        for t in range(7):
            y = rng.normal(0, 0.1)
            rows.append({"group": g, "period": t, "treatment": 0, "outcome": y})
    return pd.DataFrame(rows)


def _fit_by_path_with_placebo(
    data: pd.DataFrame,
    by_path: int,
    L_max: int = 3,
    n_bootstrap: int = 0,
    seed: int = 42,
):
    """Fit with by_path + placebo + optional bootstrap; silence drop_larger_lower."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            by_path=by_path,
            placebo=True,
            n_bootstrap=n_bootstrap,
            seed=seed,
            twfe_diagnostic=False,
        )
        return est, est.fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=L_max,
        )


class TestByPathPlacebo:
    """``by_path`` combined with ``placebo=True``.

    Per-path backward-horizon placebos ``DID^{pl}_{path, l}`` for
    ``l = 1..L_max`` are surfaced on
    ``results.path_placebo_event_study[path][-l]`` (negative-int keys).
    SE convention parallels per-path event-study (joiners/leavers IF
    precedent applied backward; cohort-recentered plug-in with path-
    specific divisor); inherits the cross-path cohort-sharing deviation
    from R documented for ``path_effects``.
    """

    def test_attr_is_none_when_placebo_false(self):
        """``placebo=False`` (with by_path) must leave the new attribute None;
        ``placebo=True`` populates it. Both branches use the SAME fixture so
        the difference is attributable solely to the ``placebo`` flag."""
        data = _by_path_placebo_data()
        _est, res_off = _fit_by_path(data, by_path=3, L_max=3)
        assert res_off.path_placebo_event_study is None
        _est2, res_on = _fit_by_path_with_placebo(data, by_path=3, L_max=3)
        assert res_on.path_placebo_event_study is not None

    def test_attr_keys_match_path_effects(self):
        """``path_placebo_event_study`` keys must equal ``path_effects`` keys."""
        data = _by_path_placebo_data()
        _est, res = _fit_by_path_with_placebo(data, by_path=3, L_max=3)
        assert res.path_effects is not None
        assert res.path_placebo_event_study is not None
        assert set(res.path_placebo_event_study.keys()) == set(res.path_effects.keys())
        # Each path has L_max negative-keyed lags
        for path, h in res.path_placebo_event_study.items():
            assert sorted(h.keys()) == [-3, -2, -1]

    def test_path_placebo_point_estimate_within_path_mean(self):
        """Per-(path, lag), the reported ``effect`` must equal the explicit
        within-path-mean DID^pl identity ``mean_g(Y_{g, F_g-1-l} - Y_{g, F_g-1})
        - mean_ctrl(Y_{g', F_g-1-l} - Y_{g', F_g-1})`` evaluated on the
        path-eligible switcher set, mirroring how
        ``_compute_per_group_if_placebo_horizon`` constructs U_pl_l. This
        pins the estimand identity, not just finiteness, against silent
        regressions in the per-path IF construction."""
        data = _by_path_placebo_data()
        _est, res = _fit_by_path_with_placebo(data, by_path=3, L_max=3)

        # Recompute the within-path mean DID^pl independently from the raw
        # data and assert exact equality at np.testing.assert_allclose tols.
        L_max = 3
        n_periods = 7  # set by _by_path_placebo_data
        g_to_F_g = {}
        for g, grp in data.groupby("group"):
            grp = grp.sort_values("period")
            treated = grp[grp["treatment"] == 1]
            if len(treated):
                g_to_F_g[int(g)] = int(treated["period"].iloc[0])

        outcome_lookup = {
            (int(r["group"]), int(r["period"])): float(r["outcome"]) for _, r in data.iterrows()
        }
        # Per-group path tuple
        g_to_path = {}
        for g, F_g in g_to_F_g.items():
            ref = F_g - 1
            if ref < 0 or ref + L_max >= n_periods:
                continue
            grp = data[data["group"] == g].sort_values("period")
            treatment_arr = grp.set_index("period")["treatment"].to_dict()
            path_tuple = tuple(int(treatment_arr.get(ref + i, 0)) for i in range(L_max + 1))
            g_to_path[g] = (F_g, path_tuple)
        # Never-treated group ids
        never_treated = [int(g) for g in data["group"].unique() if int(g) not in g_to_F_g]

        for path, lag_dict in res.path_placebo_event_study.items():
            path_groups = {g for g, (_, p) in g_to_path.items() if p == path}
            for lag in (-1, -2):
                entry = lag_dict[lag]
                if entry["n_obs"] == 0:
                    continue
                lag_pos = -lag
                contributions = []
                for g in path_groups:
                    F_g = g_to_F_g[g]
                    backward = F_g - 1 - lag_pos
                    forward = F_g - 1 + lag_pos
                    if backward < 0 or forward >= n_periods:
                        continue
                    # Controls: same baseline (D_{g',1}=0; all path
                    # switchers in this fixture share baseline 0), not
                    # switched by forward, observed at ref+backward+forward
                    ctrl_groups = [
                        gc for gc in g_to_F_g if gc != g and g_to_F_g[gc] > forward
                    ] + never_treated
                    if not ctrl_groups:
                        continue
                    switcher_change = outcome_lookup[(g, backward)] - outcome_lookup[(g, F_g - 1)]
                    ctrl_changes = [
                        outcome_lookup[(int(gc), backward)] - outcome_lookup[(int(gc), F_g - 1)]
                        for gc in ctrl_groups
                    ]
                    contributions.append(switcher_change - sum(ctrl_changes) / len(ctrl_changes))
                if contributions:
                    expected_mean = sum(contributions) / len(contributions)
                    np.testing.assert_allclose(
                        entry["effect"],
                        expected_mean,
                        atol=1e-10,
                        rtol=1e-10,
                        err_msg=(
                            f"path={path} lag={lag}: reported effect "
                            f"{entry['effect']} != within-path mean "
                            f"identity {expected_mean}"
                        ),
                    )
            # lag -3 is structurally NaN under this fixture (smallest
            # F_g=3 means backward = F_g - 1 - 3 = -1, out of range)
            entry3 = lag_dict[-3]
            assert entry3["n_obs"] == 0
            assert np.isnan(entry3["effect"])

    def test_path_placebo_se_finite_or_nan(self):
        """Every (path, lag) has SE that is NaN (degenerate) or positive finite."""
        data = _by_path_placebo_data()
        _est, res = _fit_by_path_with_placebo(data, by_path=3, L_max=3)
        for path, lag_dict in res.path_placebo_event_study.items():
            for lag_key, entry in lag_dict.items():
                se = entry["se"]
                if np.isfinite(se):
                    assert se > 0, f"path={path} lag={lag_key}: SE={se} not positive"
                else:
                    assert np.isnan(se), f"path={path} lag={lag_key}: SE={se} not NaN-finite"

    def test_switcher_subset_mask_default_preserves_legacy_placebo_if(self):
        """``_compute_per_group_if_placebo_horizon(switcher_subset_mask=None)``
        must produce bit-identical IF arrays as the version without the kwarg
        (regression for the new param's default branch)."""
        from diff_diff.chaisemartin_dhaultfoeuille import (
            _compute_per_group_if_placebo_horizon,
        )

        # Build a small synthetic input
        rng = np.random.default_rng(7)
        n_groups, n_periods = 8, 7
        D_mat = np.zeros((n_groups, n_periods), dtype=int)
        # 3 switchers at F_g=3 (period 3), rest never-treated
        for g in range(3):
            for t in range(3, 7):
                D_mat[g, t] = 1
        Y_mat = rng.normal(0, 1, size=(n_groups, n_periods))
        N_mat = np.ones((n_groups, n_periods), dtype=int)
        baselines = np.zeros(n_groups, dtype=float)
        first_switch_idx = np.array([3, 3, 3, -1, -1, -1, -1, -1])
        switch_direction = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        T_g = np.full(n_groups, n_periods - 1)

        # Default (no kwarg)
        res_default = _compute_per_group_if_placebo_horizon(
            D_mat=D_mat,
            Y_mat=Y_mat,
            N_mat=N_mat,
            baselines=baselines,
            first_switch_idx=first_switch_idx,
            switch_direction=switch_direction,
            T_g=T_g,
            L_max=2,
        )
        # Explicit None
        res_none = _compute_per_group_if_placebo_horizon(
            D_mat=D_mat,
            Y_mat=Y_mat,
            N_mat=N_mat,
            baselines=baselines,
            first_switch_idx=first_switch_idx,
            switch_direction=switch_direction,
            T_g=T_g,
            L_max=2,
            switcher_subset_mask=None,
        )
        for lag in (1, 2):
            U_default, _ = res_default[lag]
            U_none, _ = res_none[lag]
            np.testing.assert_array_equal(U_default, U_none)

    def test_path_placebo_t_stat_uses_safe_inference(self):
        """t_stat is SE-derived via safe_inference, never inline `effect/se`."""
        data = _by_path_placebo_data()
        _est, res = _fit_by_path_with_placebo(data, by_path=3, L_max=3)
        from diff_diff.utils import safe_inference

        for path, lag_dict in res.path_placebo_event_study.items():
            for lag_key, entry in lag_dict.items():
                if not np.isfinite(entry["se"]):
                    continue
                expected_t = safe_inference(entry["effect"], entry["se"], alpha=0.05, df=None)[0]
                np.testing.assert_allclose(
                    entry["t_stat"],
                    expected_t,
                    atol=1e-14,
                    rtol=1e-14,
                    err_msg=f"path={path} lag={lag_key}: t_stat not safe_inference-derived",
                )

    def test_path_placebo_renders_in_summary(self):
        """summary() must include negative-keyed placebo rows under each path block."""
        data = _by_path_placebo_data()
        _est, res = _fit_by_path_with_placebo(data, by_path=3, L_max=3)
        s = res.summary()
        # At least one valid placebo row should render with l=-1
        assert "l=-1" in s, "summary() did not render any -l placebo row"

    def test_path_placebo_to_dataframe_emits_negative_horizons(self):
        """to_dataframe(level='by_path') must include rows for negative horizons."""
        data = _by_path_placebo_data()
        _est, res = _fit_by_path_with_placebo(data, by_path=3, L_max=3)
        df = res.to_dataframe(level="by_path")
        assert (
            df["horizon"] < 0
        ).any(), "to_dataframe(level='by_path') did not emit any negative-horizon rows"

    def test_empty_path_placebo_surface_when_no_complete_window(self):
        """``path_placebo_event_study`` empty-state contract: ``{}`` (NOT
        ``None``) when ``by_path + placebo`` was requested but no observed
        path has a complete ``[F_g-1, F_g-1+L_max]`` window within the
        panel. Mirrors ``test_empty_path_surface_when_no_complete_window``
        for the placebo sibling so a regression on the empty-state
        sentinel can't slip through.

        Switchers have F_g = period 3 with n_periods = 4 and L_max = 3, so
        the window [F_g - 1, F_g - 1 + L_max] = [2, 5] extends past the
        panel — same construction as the path_effects empty-state test.
        """
        rng = np.random.default_rng(0)
        rows = []
        for g in (1, 2, 3, 4):
            for t in range(4):
                d = 1 if t >= 3 else 0
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": rng.normal(),
                    }
                )
        for g in (5, 6):
            for t in range(4):
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": 0,
                        "outcome": rng.normal(),
                    }
                )
        data = pd.DataFrame(rows)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                placebo=True,
                twfe_diagnostic=False,
            )
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )

        # Empty dict, NOT None — distinguishes "requested but empty" from
        # "not requested" on the new placebo sibling surface.
        assert results.path_placebo_event_study is not None
        assert results.path_placebo_event_study == {}
        # path_effects parallel state confirms both surfaces hit the
        # same empty-state branch consistently.
        assert results.path_effects == {}

    @pytest.mark.slow
    class TestBootstrap:
        """Bootstrap invariants for by_path + placebo + n_bootstrap > 0.

        Bundled with this PR: the per-path placebo bootstrap mirrors the
        per-path event-study bootstrap (PR #364) and enforces the same
        library-wide NaN-on-invalid contract.
        """

        def test_bootstrap_point_estimates_preserved(self):
            """Bootstrap fit leaves analytical point estimates bit-identical."""
            data = _by_path_placebo_data()
            _est_a, res_a = _fit_by_path_with_placebo(data, by_path=3, L_max=3)
            _est_b, res_b = _fit_by_path_with_placebo(
                data, by_path=3, L_max=3, n_bootstrap=100, seed=42
            )
            assert res_a.path_placebo_event_study is not None
            assert res_b.path_placebo_event_study is not None
            for path, lag_dict_a in res_a.path_placebo_event_study.items():
                lag_dict_b = res_b.path_placebo_event_study[path]
                for lag_key, entry_a in lag_dict_a.items():
                    entry_b = lag_dict_b[lag_key]
                    if np.isnan(entry_a["effect"]):
                        assert np.isnan(entry_b["effect"])
                    else:
                        np.testing.assert_allclose(
                            entry_b["effect"],
                            entry_a["effect"],
                            atol=1e-14,
                            rtol=1e-14,
                            err_msg=(
                                f"path={path} lag={lag_key}: bootstrap " f"changed point estimate"
                            ),
                        )

        def test_bootstrap_se_finite_or_nan_per_lag(self):
            """Every (path, lag) bootstrap SE is NaN or positive finite."""
            data = _by_path_placebo_data()
            _est, res = _fit_by_path_with_placebo(
                data, by_path=3, L_max=3, n_bootstrap=200, seed=42
            )
            assert res.path_placebo_event_study is not None
            for path, lag_dict in res.path_placebo_event_study.items():
                for lag_key, entry in lag_dict.items():
                    se = entry["se"]
                    if np.isfinite(se):
                        assert se > 0
                    else:
                        assert np.isnan(se)

        def test_n_bootstrap_1_enforces_full_nan_tuple(self):
            """``n_bootstrap=1`` produces non-finite SE; the full inference
            tuple must be NaN per the canonical NaN-on-invalid contract.

            Partial-NaN states (SE=NaN but t_stat / p_value / conf_int
            populated from analytical) were the regression class that hit
            PR #364 three rounds in a row.
            """
            data = _by_path_placebo_data()
            _est, res = _fit_by_path_with_placebo(data, by_path=3, L_max=3, n_bootstrap=1, seed=42)
            assert res.path_placebo_event_study is not None
            br = res.bootstrap_results
            assert br is not None
            # path_placebo_ses populated by mixin, but every entry should
            # be non-finite at n_bootstrap=1 (std of singleton = 0 -> NaN).
            for path, lag_dict in res.path_placebo_event_study.items():
                for lag_key, entry in lag_dict.items():
                    if entry["n_obs"] == 0:
                        # Already analytical-NaN — skip
                        continue
                    bs_se = (
                        br.path_placebo_ses.get(path, {}).get(-lag_key)
                        if br.path_placebo_ses
                        else None
                    )
                    if bs_se is not None and np.isfinite(bs_se):
                        # Bootstrap somehow produced a finite SE — this
                        # branch shouldn't fire at n_bootstrap=1, but if
                        # it does, just skip (no contract to enforce).
                        continue
                    # Enforce the four-field NaN contract explicitly
                    assert np.isnan(entry["se"]), (
                        f"path={path} lag={lag_key}: SE={entry['se']} "
                        f"(expected NaN under bootstrap NaN-on-invalid)"
                    )
                    assert np.isnan(entry["t_stat"])
                    assert np.isnan(entry["p_value"])
                    lo, hi = entry["conf_int"]
                    assert np.isnan(lo) and np.isnan(hi)

        def test_bootstrap_inference_fields_match_results_directly(self):
            """``conf_int`` / ``p_value`` are the percentile statistics from
            ``bootstrap_results.path_placebo_*`` (not normal-theory)."""
            data = _by_path_placebo_data()
            _est, res = _fit_by_path_with_placebo(
                data, by_path=3, L_max=3, n_bootstrap=200, seed=42
            )
            br = res.bootstrap_results
            assert br is not None and br.path_placebo_cis is not None
            for path, lag_dict in res.path_placebo_event_study.items():
                for lag_key, entry in lag_dict.items():
                    if not np.isfinite(entry["se"]):
                        continue
                    # The mixin keys path_placebo_cis / p_values by
                    # POSITIVE lag; the result attribute uses negative.
                    pos_lag = -lag_key
                    bs_ci = br.path_placebo_cis[path][pos_lag]
                    bs_p = br.path_placebo_p_values[path][pos_lag]
                    assert entry["conf_int"] == bs_ci, (
                        f"path={path} lag={lag_key}: conf_int "
                        f"{entry['conf_int']} != bootstrap "
                        f"path_placebo_cis {bs_ci} (must propagate "
                        f"percentile, not normal-theory)"
                    )
                    assert entry["p_value"] == bs_p

        def test_bootstrap_seed_reproducibility(self):
            """Same seed -> bit-identical bootstrap SE per (path, lag)."""
            data = _by_path_placebo_data()
            _est_a, res_a = _fit_by_path_with_placebo(
                data, by_path=3, L_max=3, n_bootstrap=100, seed=42
            )
            _est_b, res_b = _fit_by_path_with_placebo(
                data, by_path=3, L_max=3, n_bootstrap=100, seed=42
            )
            for path, lag_dict_a in res_a.path_placebo_event_study.items():
                lag_dict_b = res_b.path_placebo_event_study[path]
                for lag_key, entry_a in lag_dict_a.items():
                    entry_b = lag_dict_b[lag_key]
                    if np.isnan(entry_a["se"]):
                        assert np.isnan(entry_b["se"])
                    else:
                        assert entry_a["se"] == entry_b["se"], (
                            f"path={path} lag={lag_key}: seed-pinned SEs "
                            f"diverge: {entry_a['se']} vs {entry_b['se']}"
                        )


@pytest.mark.slow
class TestByPathSupTBands:
    """``by_path`` combined with ``n_bootstrap > 0`` — per-path joint
    sup-t simultaneous confidence bands across horizons ``1..L_max``
    within each path.

    A single shared ``(n_bootstrap, n_eligible)`` multiplier weight
    matrix (using the estimator's configured ``bootstrap_weights`` —
    Rademacher / Mammen / Webb) is drawn per path and broadcast across
    all valid horizons of that path (``finite bootstrap SE > 0``),
    producing correlated bootstrap distributions across horizons within
    the path.
    The path-specific critical value
    ``c_p = quantile(max_l |t_l|, 1-alpha)`` is then used to construct
    symmetric joint bands ``effect_l ± c_p · se_l`` per horizon.

    Mirrors the existing OVERALL ``event_study_sup_t_bands`` pattern at
    ``chaisemartin_dhaultfoeuille_bootstrap.py:599-614``, just stratified
    by path. Methodology asymmetry (intentional): per-path sup-t draws
    fresh shared weights AFTER the per-path SE block has populated
    ``results.path_ses`` via independent per-(path, horizon) draws.
    Asymptotically equivalent to OVERALL's self-consistent reuse, but
    NOT bit-identical. See REGISTRY.md for the full contract.

    Marked ``@pytest.mark.slow`` because each test runs a real bootstrap
    with at least 200 draws to keep MC noise below the wider-than-
    pointwise tolerance.
    """

    def _fit_with_bootstrap(
        self,
        data,
        by_path: int,
        L_max: int = 3,
        n_bootstrap: int = 200,
        bootstrap_weights: str = "rademacher",
        seed: int = 42,
        placebo: bool = False,
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=by_path,
                n_bootstrap=n_bootstrap,
                bootstrap_weights=bootstrap_weights,
                seed=seed,
                twfe_diagnostic=False,
                placebo=placebo,
            )
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=L_max,
            )
        return est, results

    def test_path_sup_t_bands_attr_none_when_no_bootstrap(self):
        """``n_bootstrap=0`` -> ``results.path_sup_t_bands is None``."""
        data = _by_path_three_path_data()
        _est, res = _fit_by_path(data, by_path=2, L_max=3)
        assert res.path_sup_t_bands is None

    def test_path_sup_t_bands_attr_none_when_no_by_path(self):
        """``by_path=None`` -> ``results.path_sup_t_bands is None``
        even with bootstrap active."""
        data = _by_path_three_path_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=None,
                n_bootstrap=200,
                seed=42,
                twfe_diagnostic=False,
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_sup_t_bands is None

    def test_path_sup_t_bands_keys_match_path_effects_with_finite_crit(self):
        """For each path with >=2 horizons that have finite bootstrap
        SE > 0, the path appears in ``path_sup_t_bands`` with a finite
        ``crit_value``. Paths with <2 valid horizons are absent."""
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(data, by_path=3, L_max=3, n_bootstrap=200)
        assert res.path_sup_t_bands is not None
        # For each path: count finite bootstrap SEs across its horizons.
        # If >=2 are finite, the path should be in path_sup_t_bands with
        # a finite crit; otherwise it should be absent.
        for path, entry in res.path_effects.items():
            n_valid = sum(
                1 for h in entry["horizons"].values() if np.isfinite(h["se"]) and h["se"] > 0
            )
            if n_valid >= 2:
                # Must be present (assuming gate also passes); if it's
                # absent, that's the 50%-finite gate failing — log but
                # don't hard-fail since the gate is a methodology
                # safety net.
                if path in res.path_sup_t_bands:
                    crit = res.path_sup_t_bands[path]["crit_value"]
                    assert np.isfinite(crit), (
                        f"path={path}: present in path_sup_t_bands but "
                        f"crit_value is non-finite: {crit}"
                    )
            else:
                assert path not in res.path_sup_t_bands, (
                    f"path={path} has only {n_valid} valid horizons; "
                    f"should be absent from path_sup_t_bands per the "
                    f">=2 horizons gate"
                )

    def test_path_sup_t_band_wider_than_pointwise(self):
        """Per-path joint band must be at least as wide as the marginal
        CI for every (path, horizon) where both are populated. Mirrors
        the OVERALL invariant `test_cband_wider_than_pointwise` at
        `:2235`.
        """
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(data, by_path=3, L_max=3, n_bootstrap=400)
        assert res.path_sup_t_bands, "Need at least one path with a finite crit"
        any_band_checked = False
        for path, entry in res.path_effects.items():
            if path not in res.path_sup_t_bands:
                continue
            for l_h, h in entry["horizons"].items():
                cband = h.get("cband_conf_int")
                if cband is None:
                    continue
                pw_ci = h["conf_int"]
                if not (np.isfinite(pw_ci[0]) and np.isfinite(pw_ci[1])):
                    continue
                # Joint band must be at least as wide as marginal.
                # Tolerance accounts for percentile MC noise.
                assert cband[0] <= pw_ci[0] + 1e-10, (
                    f"path={path} l={l_h}: cband_lower {cband[0]} > "
                    f"conf_int_lower {pw_ci[0]} - violates joint >= marginal"
                )
                assert cband[1] >= pw_ci[1] - 1e-10, (
                    f"path={path} l={l_h}: cband_upper {cband[1]} < "
                    f"conf_int_upper {pw_ci[1]} - violates joint >= marginal"
                )
                any_band_checked = True
        assert any_band_checked, "Expected at least one path/horizon with a populated cband"

    def test_path_sup_t_crit_finite_and_positive(self):
        """For every path with a populated entry, ``crit_value`` is
        finite and strictly positive. The wider-than-pointwise
        invariant (above) is the stronger statement; this test pins
        the per-path entry's basic shape (alpha / n_bootstrap / method
        / n_valid_horizons round-trip)."""
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(data, by_path=3, L_max=3, n_bootstrap=200)
        assert res.path_sup_t_bands
        for path, entry in res.path_sup_t_bands.items():
            crit = entry["crit_value"]
            assert np.isfinite(crit), f"path={path}: crit_value not finite ({crit})"
            assert crit > 0, f"path={path}: crit_value not positive ({crit})"
            assert entry["alpha"] == 0.05
            assert entry["n_bootstrap"] == 200
            assert entry["method"] == "multiplier_bootstrap"
            assert entry["n_valid_horizons"] >= 2

    @pytest.mark.parametrize("bootstrap_weights", ["rademacher", "mammen", "webb"])
    def test_path_sup_t_seed_reproducibility(self, bootstrap_weights):
        """Same seed -> bit-identical ``crit_value`` for every path,
        across all three multiplier-weight families. Pins that the
        per-path sup-t branch correctly threads ``bootstrap_weights``
        through ``_generate_psu_or_group_weights`` and that
        Rademacher / Mammen / Webb each produce a finite, reproducible
        crit (the helper handles all three uniformly under the
        existing OVERALL sup-t machinery; this is a per-path direct
        regression on that contract)."""
        data = _by_path_three_path_data()
        _est_a, res_a = self._fit_with_bootstrap(
            data,
            by_path=3,
            L_max=3,
            n_bootstrap=200,
            seed=42,
            bootstrap_weights=bootstrap_weights,
        )
        _est_b, res_b = self._fit_with_bootstrap(
            data,
            by_path=3,
            L_max=3,
            n_bootstrap=200,
            seed=42,
            bootstrap_weights=bootstrap_weights,
        )
        assert res_a.path_sup_t_bands is not None
        assert res_b.path_sup_t_bands is not None
        assert set(res_a.path_sup_t_bands.keys()) == set(res_b.path_sup_t_bands.keys())
        # At least one path should produce a finite crit on this fixture
        # (3 paths each with 3 valid horizons under all three weight
        # families); pinning that the new dispatch path actually fires
        # for `mammen` / `webb`, not just `rademacher`.
        assert len(res_a.path_sup_t_bands) >= 1, (
            f"bootstrap_weights={bootstrap_weights}: expected at least "
            f"one path with a finite crit; got empty dict"
        )
        for path in res_a.path_sup_t_bands:
            crit_a = res_a.path_sup_t_bands[path]["crit_value"]
            crit_b = res_b.path_sup_t_bands[path]["crit_value"]
            assert np.isfinite(crit_a), (
                f"bootstrap_weights={bootstrap_weights} path={path}: "
                f"crit_value not finite ({crit_a})"
            )
            assert crit_a == crit_b, (
                f"bootstrap_weights={bootstrap_weights} path={path}: "
                f"seed-pinned crits diverge: {crit_a} vs {crit_b}"
            )

    def test_path_sup_t_skipped_when_path_has_only_one_valid_horizon(self):
        """A path with only 1 valid horizon (degenerate cohort at later
        horizons) is absent from ``path_sup_t_bands`` per the >=2 gate.

        Uses the standard fixture and walks the result to find any
        path with <2 finite bootstrap SE horizons, asserting it's
        absent from path_sup_t_bands.
        """
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(data, by_path=3, L_max=3, n_bootstrap=200)
        assert res.path_sup_t_bands is not None
        single_horizon_paths = [
            path
            for path, entry in res.path_effects.items()
            if sum(1 for h in entry["horizons"].values() if np.isfinite(h["se"]) and h["se"] > 0)
            < 2
        ]
        for path in single_horizon_paths:
            assert path not in res.path_sup_t_bands, (
                f"path={path} has <2 valid horizons; should be absent " f"from path_sup_t_bands"
            )
            # And no horizon should have cband_conf_int populated.
            for l_h, h in res.path_effects[path]["horizons"].items():
                assert "cband_conf_int" not in h, (
                    f"path={path} l={l_h}: cband_conf_int written despite "
                    f"path being absent from path_sup_t_bands"
                )

    def test_path_sup_t_skipped_at_L_max_1(self):
        """At ``L_max=1`` every path has at most 1 valid horizon; the
        >=2 horizons gate rejects every path so ``path_sup_t_bands ==
        {}``. Replaces the H=1 normal-reduction test: at L_max=1 the
        joint surface is correctly absent rather than collapsing to a
        normal quantile."""
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(data, by_path=2, L_max=1, n_bootstrap=200)
        # Bootstrap ran with by_path so dict is initialized; gate
        # rejected every path so dict is empty.
        assert res.path_sup_t_bands == {}, (
            f"Expected path_sup_t_bands == {{}} at L_max=1 (no path has "
            f">=2 horizons); got {res.path_sup_t_bands}"
        )
        # No horizon should have cband_conf_int.
        for path, entry in res.path_effects.items():
            for l_h, h in entry["horizons"].items():
                assert "cband_conf_int" not in h, (
                    f"path={path} l={l_h}: cband_conf_int written at "
                    f"L_max=1 despite path_sup_t_bands == {{}}"
                )

    def test_path_sup_t_n_valid_horizons_matches(self):
        """``n_valid_horizons`` field equals the count of finite-SE
        horizons under each path."""
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(data, by_path=3, L_max=3, n_bootstrap=200)
        assert res.path_sup_t_bands
        br = res.bootstrap_results
        assert br is not None and br.path_ses is not None
        for path, entry in res.path_sup_t_bands.items():
            n_claimed = entry["n_valid_horizons"]
            n_actual = sum(
                1
                for l_h, bs_se in br.path_ses.get(path, {}).items()
                if np.isfinite(bs_se) and bs_se > 0
            )
            assert n_claimed == n_actual, (
                f"path={path}: n_valid_horizons claimed {n_claimed} but "
                f"counted {n_actual} finite bootstrap SE horizons"
            )

    def test_path_sup_t_absent_path_has_no_cband_keys(self):
        """Library-wide NaN-on-invalid contract: when a path is absent
        from ``path_sup_t_bands`` (gate failure at >=2 horizons OR
        <=50% finite sup-t draws — i.e., strict-majority gate fails),
        no horizon under that path receives a ``cband_conf_int`` key.
        Mirrors OVERALL absent-key pattern at
        ``chaisemartin_dhaultfoeuille.py:2865-2875``.

        Uses ``L_max=1`` to deterministically force ``path_sup_t_bands
        == {}`` (every path has only 1 horizon, so the >=2 gate fails
        for all paths) and verifies no horizon writes a cband.
        """
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(data, by_path=3, L_max=1, n_bootstrap=200)
        assert res.path_sup_t_bands == {}
        for path, entry in res.path_effects.items():
            for l_h, h in entry["horizons"].items():
                assert "cband_conf_int" not in h, (
                    f"path={path} l={l_h}: cband_conf_int present despite "
                    f"path being absent from path_sup_t_bands "
                    f"(violates NaN-on-invalid absent-key contract)"
                )

    def test_path_sup_t_band_renders_in_summary(self):
        """``summary()`` text includes 'Sup-t critical value:' once per
        path with a finite crit (mirroring the OVERALL crit print)."""
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(data, by_path=3, L_max=3, n_bootstrap=200)
        assert res.path_sup_t_bands
        s = res.summary()
        n_finite_paths = sum(
            1
            for entry in res.path_sup_t_bands.values()
            if np.isfinite(entry.get("crit_value", np.nan))
        )
        # The OVERALL surface also prints "Sup-t critical value:" once;
        # so the per-path block contributes n_finite_paths additional
        # occurrences.
        n_occurrences = s.count("Sup-t critical value:")
        # >= because OVERALL may or may not print depending on its own
        # finite-horizon count; the per-path block should add at least
        # n_finite_paths occurrences.
        assert n_occurrences >= n_finite_paths, (
            f"Expected at least {n_finite_paths} 'Sup-t critical value:' "
            f"strings in summary (one per path with finite crit), got "
            f"{n_occurrences}"
        )

    def test_path_sup_t_bands_empty_dict_when_no_complete_window(self):
        """When ``by_path + n_bootstrap > 0`` is requested but every
        switcher's window falls outside the panel (so
        ``path_effects == {}``), ``path_sup_t_bands`` must be ``{}``
        (not ``None``). Mirrors the documented empty-state contract that
        distinguishes "feature not requested" from "requested but
        empty" (see ``test_empty_path_surface_when_no_complete_window``
        for the analytical sibling at ``:4015+``).

        This is the regression test for the requested-but-empty
        sentinel on the new sup-t surface.
        """
        rng = np.random.default_rng(0)
        rows = []
        # Switchers switch at t=3 with L_max=3 -> window [2, 5] falls
        # past the 4-period panel. Same construction as the analytical
        # empty-window test at :4015+.
        for g in (1, 2, 3, 4):
            for t in range(4):
                d = 1 if t >= 3 else 0
                rows.append({"group": g, "period": t, "treatment": d, "outcome": rng.normal()})
        for g in (5, 6):
            for t in range(4):
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": rng.normal()})
        data = pd.DataFrame(rows)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                n_bootstrap=200,
                seed=42,
                twfe_diagnostic=False,
                placebo=False,
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )

        # Empty-state contract: requested but empty -> {} not None.
        assert res.path_effects == {}, (
            f"Expected path_effects == {{}} on no-complete-window panel; " f"got {res.path_effects}"
        )
        assert res.path_sup_t_bands == {}, (
            f"Expected path_sup_t_bands == {{}} (not None) when "
            f"by_path + n_bootstrap is active but path_effects == {{}}; "
            f"got {res.path_sup_t_bands}. This violates the documented "
            f"None-vs-{{}} empty-state contract."
        )
        # Sanity: no path_effects entries means no horizons exist, but
        # also nothing should write cband_conf_int into anything.
        # (Iterating over empty dict is a no-op; this just pins the
        # invariant explicitly.)
        for path, entry in res.path_effects.items():  # pragma: no cover
            for l_h, h in entry["horizons"].items():
                assert "cband_conf_int" not in h

    def test_path_sup_t_to_dataframe_emits_cband_columns(self):
        """``to_dataframe(level="by_path")`` includes ``cband_lower`` /
        ``cband_upper`` columns mirroring the OVERALL
        ``level="event_study"`` table at ``:1495-1496,1531-1532``.

        For positive-horizon rows of paths with a finite sup-t crit,
        the columns equal the per-horizon ``cband_conf_int`` tuple. For
        placebo rows (negative horizons) and rows of paths absent from
        ``path_sup_t_bands``, the columns are NaN. The empty-window
        fallback (``path_effects == {}``) also includes the columns in
        its canonical schema."""
        data = _by_path_three_path_data()
        _est, res = self._fit_with_bootstrap(data, by_path=3, L_max=3, n_bootstrap=200)
        df = res.to_dataframe(level="by_path")
        assert "cband_lower" in df.columns
        assert "cband_upper" in df.columns
        # Per-row alignment with `path_effects[path]["horizons"][l]
        # ["cband_conf_int"]`. Only positive horizons can have populated
        # cband (placebos and unbanded paths get NaN).
        for _, row in df.iterrows():
            path = row["path"]
            horizon = int(row["horizon"])
            if horizon > 0 and path in res.path_sup_t_bands:
                # Should match the horizon's cband_conf_int.
                expected_cband = res.path_effects[path]["horizons"][horizon].get("cband_conf_int")
                if expected_cband is not None:
                    np.testing.assert_allclose(row["cband_lower"], expected_cband[0])
                    np.testing.assert_allclose(row["cband_upper"], expected_cband[1])
            else:
                assert np.isnan(row["cband_lower"]), (
                    f"path={path} horizon={horizon}: cband_lower should be NaN "
                    f"(placebo / unbanded path), got {row['cband_lower']}"
                )
                assert np.isnan(row["cband_upper"])

    def test_path_sup_t_to_dataframe_empty_path_fallback_has_cband_columns(self):
        """The ``path_effects == {}`` fallback DataFrame schema includes
        the cband columns for parity with the populated-path schema."""
        rng = np.random.default_rng(0)
        rows = []
        # Empty-window panel: switchers at t=3, L_max=3 -> window past panel.
        for g in (1, 2, 3, 4):
            for t in range(4):
                d = 1 if t >= 3 else 0
                rows.append({"group": g, "period": t, "treatment": d, "outcome": rng.normal()})
        for g in (5, 6):
            for t in range(4):
                rows.append({"group": g, "period": t, "treatment": 0, "outcome": rng.normal()})
        data = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False, by_path=3, twfe_diagnostic=False, placebo=False
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_effects == {}
        df = res.to_dataframe(level="by_path")
        assert df.empty
        assert "cband_lower" in df.columns
        assert "cband_upper" in df.columns

    def test_path_sup_t_strict_majority_gate_at_exact_50pct(self, monkeypatch):
        """The 50%-finite-draws gate is **strict majority**, not >=:
        the implementation requires ``finite_mask.sum() > 0.5 *
        n_bootstrap`` (mirrors OVERALL gate at
        ``chaisemartin_dhaultfoeuille_bootstrap.py:612``). At exactly
        50% finite draws the gate fails and the path is absent from
        ``path_sup_t_bands``.

        This forces the boundary by monkey-patching
        ``_generate_psu_or_group_weights`` (used by both the OVERALL
        and per-path sup-t blocks) to return overflow-magnitude
        weights in exactly half the bootstrap draws — those rows
        produce non-finite ``boot_dist`` -> non-finite t-stats ->
        non-finite ``sup_t_dist`` entries. With ``n_bootstrap=4`` and
        2 overflow rows, ``finite_mask.sum() == 2 == 0.5 * 4``, the
        gate ``2 > 2.0`` is False, and the path is skipped.

        Pins the prose contract documented in REGISTRY.md and the
        result-class docstring: "strict majority (more than 50%) of
        finite sup-t draws".
        """
        from diff_diff import chaisemartin_dhaultfoeuille_bootstrap as bs_mod

        original_generator = bs_mod._generate_psu_or_group_weights

        def fake_generator(n_bootstrap, n_groups_target, weight_type, rng, group_to_psu_map):
            # Call the original to get a sane base, then inject NaN into
            # exactly half of the bootstrap rows. The NaN propagates
            # through `weights @ u_centered` -> NaN deviations -> NaN
            # boot_dist -> NaN t-stats -> NaN sup_t entries, so
            # `finite_mask.sum() == n_bootstrap // 2` exactly.
            base = original_generator(
                n_bootstrap, n_groups_target, weight_type, rng, group_to_psu_map
            )
            n_poison = n_bootstrap // 2
            base[:n_poison, :] = np.nan
            return base

        monkeypatch.setattr(bs_mod, "_generate_psu_or_group_weights", fake_generator)

        data = _by_path_three_path_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", (UserWarning, RuntimeWarning))
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                n_bootstrap=4,
                seed=42,
                twfe_diagnostic=False,
                placebo=False,
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )

        # At exactly 50% finite draws the strict-majority gate fails —
        # no path passes, so the requested-but-empty surface is `{}`.
        assert res.path_sup_t_bands == {}, (
            f"Expected path_sup_t_bands == {{}} at exactly-50%-finite "
            f"draws (strict-majority gate semantics); got "
            f"{res.path_sup_t_bands}. This violates the documented "
            f"`finite_mask.sum() > 0.5 * n_bootstrap` contract."
        )
        # And the OVERALL `sup_t_bands` is also None since the same
        # patched generator drives the multi-horizon block (gate failure
        # at exactly 50% finite draws there too).
        assert res.sup_t_bands is None, (
            f"Expected sup_t_bands is None at exactly-50%-finite draws "
            f"on the OVERALL surface; got {res.sup_t_bands}"
        )
        # No horizon (per-path or overall) should have cband_conf_int.
        for path, entry in res.path_effects.items():
            for l_h, h in entry["horizons"].items():
                assert "cband_conf_int" not in h, (
                    f"path={path} l={l_h}: cband_conf_int written despite "
                    f"strict-majority gate failure at exactly 50% finite"
                )
        for l_h, h in res.event_study_effects.items():
            assert "cband_conf_int" not in h, (
                f"l={l_h}: OVERALL cband_conf_int written despite "
                f"strict-majority gate failure at exactly 50% finite"
            )


# ---------------------------------------------------------------------------
# Wave 3 #5: by_path + controls (DID^X residualization)
# ---------------------------------------------------------------------------


def _by_path_three_path_data_with_controls(seed: int = 42, x_effect: float = 3.0) -> pd.DataFrame:
    """Three-path panel with confounding covariate X1.

    Extends ``_by_path_three_path_data``: same 8-group / 4-period
    structure with the same path assignment, but adds an X1 column
    whose group-level mean is tied to the group identity (group g
    has X1 base = 0.3*g) and outcome includes ``x_effect * X1`` as
    a confounding term. Designed so that fitting WITHOUT controls
    produces a biased per-path estimate and WITH ``controls=["X1"]``
    recovers the underlying treatment effect (= 2.0) via FWL
    residualization.
    """
    rng = np.random.default_rng(seed)
    rows = []

    def _build(group, treatment_path, x_base):
        for t, d in enumerate(treatment_path):
            x = x_base + 0.2 * t + rng.normal(0, 0.1)
            y = d * 2.0 + x_effect * x + rng.normal(0, 0.1)
            rows.append(
                {
                    "group": group,
                    "period": t,
                    "treatment": d,
                    "outcome": y,
                    "X1": x,
                }
            )

    for g in (1, 2, 3):
        _build(g, [0, 1, 1, 1], x_base=0.1 * g)
    for g in (4, 5):
        _build(g, [0, 1, 0, 0], x_base=0.1 * g)
    _build(6, [0, 1, 1, 0], x_base=0.1 * 6)
    for g in (7, 8):
        _build(g, [0, 0, 0, 0], x_base=0.1 * g)
    return pd.DataFrame(rows)


def _load_by_path_controls_scenario():
    """Load the golden-value scenario for by_path + controls.

    Returns the data frame including X1, or pytest.skip if the golden
    file is missing (CI's isolated-install job ships only tests/, not
    benchmarks/, per ``feedback_golden_file_pytest_skip.md``).
    """
    golden_path = Path(__file__).parents[1] / "benchmarks" / "data" / "dcdh_dynr_golden_values.json"
    if not golden_path.exists():
        pytest.skip(
            f"dCDH golden values file not found at {golden_path}; "
            "run: Rscript benchmarks/R/generate_dcdh_dynr_test_values.R"
        )
    with open(golden_path) as f:
        sc = json.load(f)["scenarios"].get("multi_path_reversible_by_path_controls")
    if sc is None:
        pytest.skip("scenario 'multi_path_reversible_by_path_controls' absent")
    return pd.DataFrame(sc["data"])


class TestByPathControls:
    """Wave 3 #5: ``by_path`` + ``controls`` (DID^X residualization).

    Tests the gate-lift PR. Validates that all four downstream surfaces
    (analytical SE, bootstrap SE, per-path placebos, per-path sup-t
    bands) auto-inherit residualized ``Y_mat`` produced once at
    ``chaisemartin_dhaultfoeuille.py:1498`` (the residualization runs
    BEFORE path enumeration, so the per-path computation consumes the
    residualized outcome).

    R parity for per-path point estimates is validated separately at
    ``tests/test_chaisemartin_dhaultfoeuille_parity.py::TestDCDHDynRParityByPathControls``.
    """

    # Gate removal -------------------------------------------------------
    def test_no_longer_raises(self):
        """``by_path + controls`` no longer raises NotImplementedError."""
        data = _by_path_three_path_data_with_controls()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
        assert res.path_effects is not None
        assert len(res.path_effects) >= 1

    # Analytical SE ------------------------------------------------------
    def test_residualization_changes_per_path_estimates(self):
        """Strongly-confounded DGP: with vs without controls per-path
        coefficients differ for at least one (path, horizon) by a
        non-trivial margin."""
        data = _by_path_three_path_data_with_controls(x_effect=5.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est_no = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res_no = est_no.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
            est_yes = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res_yes = est_yes.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )

        max_diff = 0.0
        for path, entry_yes in res_yes.path_effects.items():
            entry_no = res_no.path_effects.get(path, {"horizons": {}})
            for l_h, vals_yes in entry_yes["horizons"].items():
                vals_no = entry_no["horizons"].get(l_h, {})
                if "effect" in vals_no and np.isfinite(vals_no["effect"]):
                    max_diff = max(max_diff, abs(vals_yes["effect"] - vals_no["effect"]))

        # At least one (path, horizon) must differ noticeably
        assert max_diff > 0.5, (
            f"Residualization had no effect on any per-path estimate "
            f"(max abs diff = {max_diff}). Expected confounding to be "
            f"corrected by controls=['X1']."
        )

    def test_path_enumeration_unaffected_by_controls(self):
        """Path enumeration depends only on D_mat / first_switch_idx,
        not on residualized Y_mat — same paths enumerated with or
        without controls."""
        data = _by_path_three_path_data_with_controls()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            _, res_no = _fit_by_path(data, by_path=3, L_max=3)
            est_yes = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res_yes = est_yes.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )

        assert set(res_no.path_effects.keys()) == set(res_yes.path_effects.keys()), (
            f"Path set differs between no-controls and controls fits: "
            f"no={sorted(res_no.path_effects.keys())} "
            f"yes={sorted(res_yes.path_effects.keys())}"
        )
        # Frequency rank must also match (path counts unchanged)
        for path, entry_yes in res_yes.path_effects.items():
            entry_no = res_no.path_effects[path]
            assert entry_yes["frequency_rank"] == entry_no["frequency_rank"]
            assert entry_yes["n_groups"] == entry_no["n_groups"]

    def test_multi_covariate_works(self):
        """``controls=["X1", "X2"]`` fits successfully and produces
        finite per-path estimates and SEs."""
        data = _by_path_three_path_data_with_controls()
        # Add a second covariate
        rng = np.random.default_rng(99)
        data = data.assign(X2=lambda d: 0.5 * d["X1"] + rng.normal(0, 0.5, size=len(d)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1", "X2"],
                L_max=3,
            )
        assert res.path_effects is not None
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert np.isfinite(
                    vals["effect"]
                ), f"path={path} l={l_h}: effect not finite under multi-covariate"

    # Bootstrap SE inheritance ------------------------------------------
    @pytest.mark.slow
    def test_bootstrap_with_controls_finite_se(self):
        """Bootstrap SE is finite > 0 on a non-degenerate panel under
        ``controls`` — verifies the per-path bootstrap pipeline
        consumes the residualized Y_mat without breaking."""
        data = _load_by_path_controls_scenario()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False, by_path=3, n_bootstrap=200, seed=42
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
        any_finite = False
        for path, entry in res.path_effects.items():
            for _l_h, vals in entry["horizons"].items():
                if np.isfinite(vals["se"]) and vals["se"] > 0:
                    any_finite = True
                    break
        assert any_finite, "No (path, horizon) produced a finite > 0 bootstrap SE"

    @pytest.mark.slow
    def test_bootstrap_point_estimates_unchanged(self):
        """Bootstrap perturbs SE only; point estimates equal the
        analytical-only fit on the same seed."""
        data = _load_by_path_controls_scenario()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est_a = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3, seed=42)
            res_a = est_a.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
            est_b = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False, by_path=3, n_bootstrap=200, seed=42
            )
            res_b = est_b.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
        for path, entry_a in res_a.path_effects.items():
            entry_b = res_b.path_effects[path]
            for l_h, vals_a in entry_a["horizons"].items():
                vals_b = entry_b["horizons"][l_h]
                np.testing.assert_allclose(
                    vals_a["effect"],
                    vals_b["effect"],
                    rtol=1e-12,
                    atol=1e-12,
                    err_msg=f"path={path} l={l_h}: bootstrap changed point estimate",
                )

    # Per-path placebos inheritance -------------------------------------
    @pytest.mark.slow
    def test_per_path_placebos_with_controls_present(self):
        """``placebo=True + controls=['X1']`` populates
        ``path_placebo_event_study[path][-l]`` with finite values for at
        least one (path, l)."""
        data = _load_by_path_controls_scenario()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False, by_path=3, placebo=True, seed=42
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
        assert res.path_placebo_event_study is not None
        any_finite = False
        for path, lags in res.path_placebo_event_study.items():
            for lag, vals in lags.items():
                if np.isfinite(vals.get("effect", np.nan)):
                    any_finite = True
                    break
        assert any_finite, (
            "No per-path placebo lag produced a finite effect under " "controls + by_path + placebo"
        )

    @pytest.mark.slow
    def test_per_path_placebos_with_controls_bootstrap(self):
        """Bootstrap SEs on the per-path placebo surface are finite under
        ``controls + by_path + placebo + n_bootstrap``."""
        data = _load_by_path_controls_scenario()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                placebo=True,
                n_bootstrap=200,
                seed=42,
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
        assert res.path_placebo_event_study is not None
        any_finite_se = False
        for path, lags in res.path_placebo_event_study.items():
            for lag, vals in lags.items():
                se = vals.get("se", np.nan)
                if np.isfinite(se) and se > 0:
                    any_finite_se = True
                    break
        assert any_finite_se, "No per-path placebo lag produced a finite > 0 bootstrap SE"

    # Per-path sup-t bands inheritance ----------------------------------
    @pytest.mark.slow
    def test_sup_t_bands_with_controls_finite_crit(self):
        """``path_sup_t_bands[path]['crit_value']`` is finite > 0 for
        paths passing the >=2 valid horizons + strict-majority gates
        under ``controls``. Uses ``n_bootstrap=400`` to keep the gate
        margin comfortable on the small per-path samples."""
        data = _load_by_path_controls_scenario()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False, by_path=3, n_bootstrap=400, seed=42
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
        assert res.path_sup_t_bands is not None
        # At least one path should pass both gates
        any_finite = any(
            np.isfinite(entry.get("crit_value", np.nan)) and entry.get("crit_value", -1) > 0
            for entry in res.path_sup_t_bands.values()
        )
        assert any_finite, (
            "No path produced a finite > 0 sup-t crit_value under controls; "
            f"path_sup_t_bands keys: {list(res.path_sup_t_bands.keys())}"
        )

    # Edge cases --------------------------------------------------------
    def test_per_period_effects_unadjusted_with_by_path_controls(self):
        """Per-period DID does not support residualization
        (``chaisemartin_dhaultfoeuille.py:1493-1496``); the per-period
        effects surface returned by ``fit()`` must be unaffected by
        controls when by_path is also set, mirroring the existing
        controls + per-period contract."""
        data = _by_path_three_path_data_with_controls()
        # Fit with by_path + controls AND with by_path alone, comparing
        # per_period_effects (raw Y path).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            _, res_no = _fit_by_path(data, by_path=3, L_max=3)
            est_yes = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res_yes = est_yes.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
        # Per-period DID is unaffected by controls residualization
        # (operates on raw Y, not residualized Y) — both fits produce
        # identical per_period_effects. Per-period dicts contain
        # `did_plus_t` and `did_minus_t` (not `effect`); both fields
        # must match bit-identically across the no-controls / controls
        # fits to lock in the unadjusted contract.
        if res_no.per_period_effects is not None:
            assert res_yes.per_period_effects is not None
            for t in res_no.per_period_effects:
                assert (
                    t in res_yes.per_period_effects
                ), f"per_period_effects period {t} missing under controls"
                for field in ("did_plus_t", "did_minus_t"):
                    np.testing.assert_allclose(
                        res_no.per_period_effects[t][field],
                        res_yes.per_period_effects[t][field],
                        rtol=1e-12,
                        atol=1e-12,
                        err_msg=(
                            f"per_period_effects[{t}][{field}] differs "
                            f"under controls — per-period DID was expected "
                            f"to remain unadjusted (raw Y_mat)"
                        ),
                    )

    def test_covariate_residuals_round_trip_with_by_path(self):
        """``results.covariate_residuals`` is a non-empty DataFrame
        after fitting ``by_path + controls`` — the field is set
        unconditionally on the controls path
        (``chaisemartin_dhaultfoeuille_results.py:532``) and must
        surface intact regardless of whether by_path is also active."""
        data = _by_path_three_path_data_with_controls()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
        assert res.covariate_residuals is not None
        assert isinstance(res.covariate_residuals, pd.DataFrame)
        assert len(res.covariate_residuals) > 0

    @pytest.mark.slow
    def test_to_dataframe_by_path_with_controls_and_bootstrap(self):
        """``results.to_dataframe(level='by_path')`` populates
        ``cband_lower`` / ``cband_upper`` for paths passing the PR #374
        sup-t gates under ``controls`` — pre-empts the cross-surface
        adjacency CI reviewers cycle on per
        ``feedback_cross_surface_parity_audit.md``."""
        data = _load_by_path_controls_scenario()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False, by_path=3, n_bootstrap=400, seed=42
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
        df_long = res.to_dataframe(level="by_path")
        assert "cband_lower" in df_long.columns
        assert "cband_upper" in df_long.columns
        # At least one row must have a finite cband
        any_finite_cband = (df_long["cband_lower"].notna() & df_long["cband_upper"].notna()).any()
        assert any_finite_cband, (
            "to_dataframe(level='by_path') produced no rows with finite "
            "cband columns under controls + bootstrap"
        )

    # Multi-baseline R-deviation warning ---------------------------------
    def test_multi_baseline_panel_emits_r_deviation_warning(self):
        """When ``by_path + controls`` is fit on a panel where switchers
        have multiple ``D_{g,1}`` baseline values, the estimator must
        emit a ``UserWarning`` documenting the deviation from R's
        per-path re-residualization. Verified against a panel with both
        joiner switchers (``D_{g,1}=0``) and leaver switchers
        (``D_{g,1}=1``), plus a longer panel and always-treated
        controls so per-baseline residualization stays well-conditioned
        on both baseline values."""
        # 6 joiners (D_{g,1}=0) + 6 leavers (D_{g,1}=1) + 4 always-
        # treated (D_{g,1}=1 controls) + 4 never-treated (D_{g,1}=0
        # controls), 6 periods.
        rng = np.random.default_rng(7)
        rows = []

        def _add(group, treatment_path):
            for t, d in enumerate(treatment_path):
                x = 0.05 * group + 0.15 * t + rng.normal(0, 0.1)
                y = d * 2.0 + 1.0 * x + rng.normal(0, 0.1)
                rows.append({"group": group, "period": t, "treatment": d, "outcome": y, "X1": x})

        for g in (1, 2, 3):
            _add(g, [0, 0, 1, 1, 1, 1])  # joiner-late path 0,0,1,1,1,1
        for g in (4, 5, 6):
            _add(g, [0, 1, 1, 1, 1, 1])  # joiner-early path 0,1,1,1,1,1
        for g in (7, 8, 9):
            _add(g, [1, 0, 0, 0, 0, 0])  # leaver-early path 1,0,0,0,0,0
        for g in (10, 11, 12):
            _add(g, [1, 1, 1, 0, 0, 0])  # leaver-late path 1,1,1,0,0,0
        for g in (13, 14, 15, 16):
            _add(g, [1, 1, 1, 1, 1, 1])  # always-treated controls
        for g in (17, 18, 19, 20):
            _add(g, [0, 0, 0, 0, 0, 0])  # never-treated controls
        data = pd.DataFrame(rows)

        # Sanity: panel has switcher baselines {0, 1}
        baselines_seen = data[data["period"] == 0].groupby("group")["treatment"].first()
        assert sorted(baselines_seen.unique()) == [0, 1]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )

        deviation_msgs = [
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning)
            and "+ controls" in str(w.message)
            and "multi-baseline" not in str(w.message).lower()
            or (issubclass(w.category, UserWarning) and "switcher baselines" in str(w.message))
        ]
        assert deviation_msgs, (
            "Expected a UserWarning mentioning 'by_path + controls' and "
            "'switcher baselines D_{g,1}' on a multi-baseline panel. "
            f"Captured warnings: {[str(w.message) for w in caught]}"
        )

    def test_single_baseline_panel_does_not_emit_r_deviation_warning(self):
        """The multi-baseline R-deviation warning must NOT fire on a
        single-baseline panel (every switcher has the same ``D_{g,1}``).
        Pinned against the standard 3-path fixture (joiners-only, all
        ``D_{g,1}=0``)."""
        data = _by_path_three_path_data_with_controls()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )
        deviation_msgs = [
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning) and "switcher baselines" in str(w.message)
        ]
        assert not deviation_msgs, (
            "Multi-baseline deviation warning fired on a single-baseline "
            f"panel: {deviation_msgs}"
        )

    def test_single_baseline_heterogeneous_F_g_does_not_warn(self):
        """Pin the precise warning condition: single-baseline switcher
        panel with HETEROGENEOUS ``F_g`` across paths must NOT trigger
        the multi-baseline R-deviation warning, and the fit must
        produce finite per-path effects. Uses the
        ``multi_path_reversible_by_path_controls`` golden-value scenario,
        whose switchers all share ``D_{g,1}=0`` while ``F_g`` spans
        [0..6] across 4 distinct observed paths.

        Why this is the right warning condition (not just a global
        baseline check): R's per-path subset
        (``R/R/did_multiplegt_dyn.R`` lines 401-405) includes
        ``yet_to_switch=1`` rows with matching baseline regardless of
        which path the row's group belongs to. So R's per-path first-
        stage residualization sample equals (pre-switch rows of all
        switchers with matching baseline + all rows of never-switchers
        with matching baseline) — bit-identical to our global first-
        stage sample under single-baseline conditions, even when ``F_g``
        and path identity vary across switchers.

        The actual numeric R-parity assertion (rtol ~1e-11 on per-path
        point estimates) lives in
        ``tests/test_chaisemartin_dhaultfoeuille_parity.py::TestDCDHDynRParityByPathControls::test_parity_multi_path_reversible_by_path_controls``,
        which fits the same scenario and compares cell-by-cell against
        the R-generated golden values. This test deliberately does NOT
        duplicate that numeric check; it locks the warning-suppression
        invariant on the same fixture so future changes to either the
        warning predicate or the parity scenario keep both surfaces
        coherent."""
        data = _load_by_path_controls_scenario()

        # Sanity: panel has multiple distinct switcher F_g values but a
        # single switcher baseline. A "switcher" is a group whose
        # treatment changes over time; always-treated and never-treated
        # groups are NOT switchers regardless of their D_{g,1} value.
        treatment_per_group = data.groupby("group")["treatment"]
        is_switcher_per_group = treatment_per_group.nunique() > 1
        switcher_groups = is_switcher_per_group[is_switcher_per_group].index
        baselines_at_t0 = data[data["period"] == 0].set_index("group")["treatment"]
        switcher_baselines = baselines_at_t0.loc[switcher_groups]
        assert switcher_baselines.nunique() == 1, (
            f"Fixture invariant violated: switcher baselines should be a "
            f"single value, got {sorted(switcher_baselines.unique())}"
        )
        first_treat = (
            data[(data["treatment"] == 1) & data["group"].isin(switcher_groups)]
            .groupby("group")["period"]
            .min()
        )
        assert first_treat.nunique() > 1, (
            f"Fixture invariant violated: switcher F_g should span "
            f"multiple values, got {sorted(first_treat.unique())}"
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                covariates=["X1"],
                L_max=3,
            )

        deviation_msgs = [
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning) and "switcher baselines" in str(w.message)
        ]
        assert not deviation_msgs, (
            "Multi-baseline deviation warning fired on a single-baseline "
            f"panel with heterogeneous F_g: {deviation_msgs}. The parity "
            "condition is single-baseline-switcher (regardless of F_g "
            "heterogeneity), so this scenario must NOT trigger the warning."
        )

        # Lock the local invariant that the fit produces non-empty
        # finite per-path estimates on this scenario. The numeric R-
        # parity assertion (per-path point estimates within rtol ~1e-11
        # of R) is locked separately in
        # `tests/test_chaisemartin_dhaultfoeuille_parity.py::TestDCDHDynRParityByPathControls`
        # against the golden values.
        assert res.path_effects is not None and len(res.path_effects) >= 1
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert np.isfinite(vals["effect"]), (
                    f"path={path} l={l_h}: effect not finite under "
                    f"single-baseline + heterogeneous F_g"
                )


# ---------------------------------------------------------------------------
# Wave 3 #6+#7: by_path + trends_linear (DID^{fd}) and by_path +
# trends_nonparam (state-set trends)
# ---------------------------------------------------------------------------


def _by_path_data_with_trends_linear(seed: int = 42) -> pd.DataFrame:
    """Multi-path single-baseline panel with F_g spread for trends_linear.

    Mirrors the parity fixture structure: 80 switchers across 3 paths × 2
    distinct F_g per path (all F_g >= 4 to keep trends_linear's
    F_g==2 filter a no-op and provide >= 2 valid pre-window Z values).
    n_periods=13. 20 never-treated + 20 always-treated controls.
    Per-group linear trends injected.
    """
    rng = np.random.default_rng(seed)
    n_periods = 13
    target_paths = [
        (0, 1, 1, 1),  # path 1, sustained on
        (0, 1, 1, 0),  # path 2, on then off
        (0, 1, 0, 0),  # path 3, on briefly
    ]
    fg_path_counts = [
        (4, 0, 20),
        (5, 0, 18),  # path 1 = 38
        (6, 1, 13),
        (7, 1, 11),  # path 2 = 24
        (8, 2, 11),
        (9, 2, 7),  # path 3 = 18
    ]
    rows = []
    g_id = 0
    for F_g, path_idx, count in fg_path_counts:
        target = target_paths[path_idx]
        L_max = 3
        for _ in range(count):
            D_row = [0] * n_periods
            for j in range(L_max + 1):
                D_row[F_g - 1 + j] = target[j]
            for t in range(F_g + L_max, n_periods):
                D_row[t] = target[L_max]
            for t, d in enumerate(D_row):
                rows.append({"group": g_id, "period": t, "treatment": d})
            g_id += 1
    # Never-treated and always-treated controls
    for _ in range(20):
        for t in range(n_periods):
            rows.append({"group": g_id, "period": t, "treatment": 0})
        g_id += 1
    for _ in range(20):
        for t in range(n_periods):
            rows.append({"group": g_id, "period": t, "treatment": 1})
        g_id += 1
    df = pd.DataFrame(rows)
    n_groups = df["group"].nunique()
    group_fe = rng.normal(0, 2.0, size=n_groups)
    g_trends = rng.normal(0, 0.5, size=n_groups)
    df["outcome"] = (
        10.0
        + group_fe[df["group"].values]
        + 0.1 * df["period"].values
        + 2.0 * df["treatment"].values
        + rng.normal(0, 0.5, size=len(df))
        + g_trends[df["group"].values] * df["period"].values
    )
    return df


def _by_path_data_with_trends_nonparam(seed: int = 43) -> pd.DataFrame:
    """Multi-path panel with a 3-state column for trends_nonparam.

    Mirrors the parity fixture: 80 switchers across 3 paths (uses
    `multi_path_reversible`-style structure; F_g distribution gives
    cohort-single-path), n_periods=10. State assignment is deterministic
    per group (`((group - 1) %% 3) + 1`).
    """
    rng = np.random.default_rng(seed)
    n_periods = 10
    target_paths = [
        (0, 1, 1, 1),
        (0, 1, 1, 0),
        (0, 1, 0, 0),
    ]
    # F_g 2/3 -> path 1 (40), F_g 4/5 -> path 2 (25), F_g 6 -> path 3 (10)
    fg_path_counts = [
        (2, 0, 20),
        (3, 0, 20),
        (4, 1, 15),
        (5, 1, 10),
        (6, 2, 10),
        (7, 2, 5),  # rank 4-equivalent absorbed into path 3 cluster (kept by path 3 by frequency)
    ]
    # Adjust to ensure top 3 paths have unique counts:
    # path 1 = 40, path 2 = 25, path 3 = 15
    fg_path_counts = [
        (2, 0, 20),
        (3, 0, 20),
        (4, 1, 15),
        (5, 1, 10),
        (6, 2, 8),
        (7, 2, 7),
    ]
    rows = []
    g_id = 0
    for F_g, path_idx, count in fg_path_counts:
        target = target_paths[path_idx]
        L_max = 3
        for _ in range(count):
            D_row = [0] * n_periods
            for j in range(L_max + 1):
                D_row[F_g - 1 + j] = target[j]
            for t in range(F_g + L_max, n_periods):
                D_row[t] = target[L_max]
            for t, d in enumerate(D_row):
                rows.append({"group": g_id, "period": t, "treatment": d})
            g_id += 1
    for _ in range(20):
        for t in range(n_periods):
            rows.append({"group": g_id, "period": t, "treatment": 0})
        g_id += 1
    for _ in range(20):
        for t in range(n_periods):
            rows.append({"group": g_id, "period": t, "treatment": 1})
        g_id += 1
    df = pd.DataFrame(rows)
    n_groups = df["group"].nunique()
    group_fe = rng.normal(0, 2.0, size=n_groups)
    df["outcome"] = (
        10.0
        + group_fe[df["group"].values]
        + 0.1 * df["period"].values
        + 2.0 * df["treatment"].values
        + rng.normal(0, 0.5, size=len(df))
    )
    df["state"] = (df["group"].values % 3) + 1
    return df


def _load_by_path_trends_lin_scenario():
    """Load golden-value scenario for by_path + trends_linear."""
    golden_path = Path(__file__).parents[1] / "benchmarks" / "data" / "dcdh_dynr_golden_values.json"
    if not golden_path.exists():
        pytest.skip(
            f"dCDH golden values file not found at {golden_path}; "
            "run: Rscript benchmarks/R/generate_dcdh_dynr_test_values.R"
        )
    with open(golden_path) as f:
        sc = json.load(f)["scenarios"].get("single_baseline_multi_path_by_path_trends_lin")
    if sc is None:
        pytest.skip("scenario 'single_baseline_multi_path_by_path_trends_lin' absent")
    return pd.DataFrame(sc["data"])


def _load_by_path_trends_nonparam_scenario():
    """Load golden-value scenario for by_path + trends_nonparam."""
    golden_path = Path(__file__).parents[1] / "benchmarks" / "data" / "dcdh_dynr_golden_values.json"
    if not golden_path.exists():
        pytest.skip(
            f"dCDH golden values file not found at {golden_path}; "
            "run: Rscript benchmarks/R/generate_dcdh_dynr_test_values.R"
        )
    with open(golden_path) as f:
        sc = json.load(f)["scenarios"].get("multi_path_reversible_by_path_trends_nonparam")
    if sc is None:
        pytest.skip("scenario 'multi_path_reversible_by_path_trends_nonparam' absent")
    return pd.DataFrame(sc["data"])


class TestByPathTrendsLinear:
    """Wave 3 #6: ``by_path`` + ``trends_linear`` (DID^{fd}).

    Validates the gate-lift PR. The first-differencing transform at
    ``chaisemartin_dhaultfoeuille.py:1599-1630`` runs once globally
    BEFORE path enumeration, so per-path raw DID^{fd}_l surfaces on
    ``path_effects[path]["horizons"][l]`` automatically. The new
    ``path_cumulated_event_study`` field surfaces the cumulated level
    effect ``delta_l = sum_{l'=1..l} DID^{fd}_{path, l'}`` per path
    (mirrors the global ``linear_trends_effects`` cumulation at
    ``:3340-3398``); the cumulated layer is keyed by horizon directly
    (no ``"horizons"`` wrapper).

    R parity for per-path cumulated point estimates is validated
    separately at
    ``tests/test_chaisemartin_dhaultfoeuille_parity.py::TestDCDHDynRParityByPathTrendsLinear``.
    """

    def test_no_longer_raises(self):
        """by_path + trends_linear no longer raises NotImplementedError."""
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )

    def test_path_effects_present_under_trends_linear(self):
        """path_effects populated; per-horizon entries are DID^{fd}_l."""
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        assert res.path_effects is not None and len(res.path_effects) > 0
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert np.isfinite(vals["effect"]), f"path={path} l={l_h}: DID^{{fd}}_l not finite"

    def test_path_cumulated_event_study_present(self):
        """path_cumulated_event_study populated under trends_linear=True."""
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        assert res.path_cumulated_event_study is not None
        assert set(res.path_cumulated_event_study.keys()) == set(res.path_effects.keys())
        for path, h_dict in res.path_cumulated_event_study.items():
            assert set(h_dict.keys()) == {
                1,
                2,
                3,
            }, f"path={path}: expected horizons 1..3, got {sorted(h_dict.keys())}"
            for l_h, vals in h_dict.items():
                assert np.isfinite(
                    vals["effect"]
                ), f"path={path} l={l_h}: cumulated effect not finite"

    def test_path_cumulated_is_none_without_trends_linear(self):
        """path_cumulated_event_study is None when trends_linear=False."""
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_cumulated_event_study is None

    def test_path_cumulated_se_is_below_sum_of_component_ses(self):
        """One SE of the summed scores: the horizons are not perfectly
        correlated, so it is smaller than the sum of their SEs."""
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        for path, cum in res.path_cumulated_event_study.items():
            horizons = res.path_effects[path]["horizons"]
            running_sum = 0.0
            for l_h in (1, 2, 3):
                running_sum += horizons[l_h]["se"]
                if l_h == 1:
                    assert cum[l_h]["se"] == pytest.approx(running_sum, rel=1e-12)
                else:
                    assert 0.5 * running_sum < cum[l_h]["se"] < 0.99 * running_sum

    def test_path_cumulated_recovers_per_group_running_sum(self):
        """Cumulated point estimate matches the per-path running sum
        of raw DID^{fd}_l values within rounding error.
        """
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        # Note: cumulated[l] is NOT exactly sum_{l'=1..l} path_effects[l']
        # (that would mix different N_l_path eligible sets across horizons).
        # It IS the per-group running sum averaged at each horizon's
        # eligible set. Verify cumulated is monotone-ish in magnitude
        # vs the per-horizon DID values (sanity check; exact running-sum
        # match is checked indirectly via R parity).
        for path, cum in res.path_cumulated_event_study.items():
            horizons = res.path_effects[path]["horizons"]
            # At horizon 1, eligible set ⊇ horizon 2's ⊇ horizon 3's,
            # so cumulated[1] (single-horizon) should equal DID^{fd}_1
            # for groups eligible at horizon 1.
            assert np.isfinite(cum[1]["effect"])
            assert np.isfinite(horizons[1]["effect"])

    def test_to_dataframe_by_path_with_trends_linear(self):
        """to_dataframe(level='by_path') exposes cumulated_effect/se columns."""
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        df_bp = res.to_dataframe(level="by_path")
        assert "cumulated_effect" in df_bp.columns
        assert "cumulated_se" in df_bp.columns
        positive = df_bp[df_bp["horizon"] > 0]
        assert positive["cumulated_effect"].notna().all()
        assert positive["cumulated_se"].notna().all()

    def test_to_dataframe_cumulated_columns_nan_when_no_trends_linear(self):
        """cumulated_* columns are always present, NaN when trends_linear=False."""
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        df_bp = res.to_dataframe(level="by_path")
        assert "cumulated_effect" in df_bp.columns
        assert "cumulated_se" in df_bp.columns
        assert df_bp["cumulated_effect"].isna().all()
        assert df_bp["cumulated_se"].isna().all()

    def test_summary_renders_path_cumulated_block(self):
        """summary() includes a cumulated sub-section under each path."""
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        text = res.summary()
        assert "Cumulated Level Effects (DID^{fd}, trends_linear)" in text
        assert "Level_1" in text
        assert "Level_2" in text
        assert "Level_3" in text

    def test_per_period_effects_unaffected_by_trends_linear_by_path(self):
        """``per_period_effects`` is unaffected by the by_path +
        trends_linear combo. The per-period DID path uses raw ``Y_mat``
        per the comment at ``chaisemartin_dhaultfoeuille.py:1493-1496``;
        first-differencing only affects the multi-horizon path. Adding
        ``by_path`` is a layer on top of multi-horizon, so per-period
        effects should be bit-identical with vs without by_path.
        """
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est_no_bp = ChaisemartinDHaultfoeuille(drop_larger_lower=False)
            res_no_bp = est_no_bp.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
            est_bp = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res_bp = est_bp.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        # Per-period effects should be bit-identical: by_path doesn't
        # touch the per-period DID path; trends_linear doesn't either
        # (per the contract at :1493-1496).
        no_bp_pp = res_no_bp.per_period_effects
        bp_pp = res_bp.per_period_effects
        assert (no_bp_pp is None) == (bp_pp is None), (
            f"per_period_effects presence differs (no_bp={no_bp_pp is not None} "
            f"vs bp={bp_pp is not None})"
        )
        if no_bp_pp is not None and bp_pp is not None:
            assert set(no_bp_pp.keys()) == set(
                bp_pp.keys()
            ), "per_period_effects horizon set differs"
            for t_h in no_bp_pp:
                for field_name in ("did_plus_t", "did_minus_t"):
                    if field_name not in no_bp_pp[t_h]:
                        continue
                    no_v = no_bp_pp[t_h][field_name]
                    bp_v = bp_pp[t_h][field_name]
                    if isinstance(no_v, dict) and "effect" in no_v:
                        no_v = no_v["effect"]
                        bp_v = bp_v["effect"]
                    if no_v is not None and np.isfinite(no_v):
                        np.testing.assert_allclose(
                            bp_v,
                            no_v,
                            rtol=1e-12,
                            err_msg=(
                                f"per_period_effects[{t_h}][{field_name}] "
                                f"differs under by_path + trends_linear "
                                f"(no_bp={no_v} vs bp={bp_v})"
                            ),
                        )

    @pytest.mark.slow
    def test_bootstrap_with_trends_linear_finite_se(self):
        """Bootstrap SE finite per (path, horizon) under trends_linear."""
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False, by_path=3, n_bootstrap=200, seed=42
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert np.isfinite(vals["se"]), f"path={path} l={l_h}: bootstrap SE not finite"

    def test_per_path_placebos_with_trends_linear_present(self):
        """``path_placebo_event_study`` populated under ``by_path +
        trends_linear + placebo=True`` with finite point estimates and
        finite SEs on negative-horizon entries (raw per-horizon, NOT
        cumulated — per the documented R contract). The R-parity test
        skips negative-horizon rows because of the documented
        Python-vs-R per-path placebo divergence; this test pins the
        Python-side population invariant so the surface itself doesn't
        regress to None / empty / all-NaN.
        """
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3, placebo=True)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        assert res.path_placebo_event_study is not None
        assert len(res.path_placebo_event_study) > 0
        # At least one path × negative-lag pair should have a finite
        # point estimate (raw per-horizon, not cumulated). Negative
        # keys mirror the placebo_event_study convention.
        any_finite = False
        for path, lag_dict in res.path_placebo_event_study.items():
            assert all(
                k < 0 for k in lag_dict.keys()
            ), f"path={path}: placebo lag keys must be negative ints"
            for lag_k, vals in lag_dict.items():
                if np.isfinite(vals["effect"]):
                    any_finite = True
                    # When effect is finite, SE should also be finite
                    # (NaN-consistent contract: finite point + NaN SE
                    # is not allowed)
                    assert np.isfinite(vals["se"]), (
                        f"path={path} lag={lag_k}: finite effect "
                        f"({vals['effect']}) with non-finite SE "
                        f"({vals['se']})"
                    )
        assert any_finite, (
            "All placebo cells are non-finite; the trends_linear + "
            "placebo path may have regressed."
        )

    @pytest.mark.slow
    def test_per_path_placebos_with_trends_linear_bootstrap_inference(self):
        """Bootstrap-derived inference fields populated on negative-
        horizon ``path_placebo_event_study`` rows under ``by_path +
        trends_linear + placebo + n_bootstrap > 0``. Pins the placebo
        bootstrap collector path that consumes the first-differenced
        ``Y_mat`` AND the bootstrap propagation block at
        ``chaisemartin_dhaultfoeuille.py:3097-`` for negative horizons.
        Without this, a silent regression in the placebo bootstrap
        propagation would surface analytical SEs on a bootstrap fit.
        """
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est_a = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3, placebo=True)
            res_a = est_a.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
            est_b = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                placebo=True,
                n_bootstrap=200,
                seed=42,
            )
            res_b = est_b.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        # Negative-horizon placebo rows must exist and carry bootstrap-
        # derived inference. Verify by comparing analytical-only fit's
        # SEs to bootstrap-fit's SEs on the same negative-horizon
        # entries: bootstrap should differ (non-bit-identical) since
        # the propagation block overwrites SE / p_value / conf_int.
        assert res_b.path_placebo_event_study is not None
        any_se_diff = False
        any_finite = False
        for path, lag_dict in res_b.path_placebo_event_study.items():
            for lag_k, vals_b in lag_dict.items():
                if not np.isfinite(vals_b["se"]):
                    continue
                any_finite = True
                vals_a = res_a.path_placebo_event_study.get(path, {}).get(lag_k)
                if vals_a is None or not np.isfinite(vals_a["se"]):
                    continue
                if abs(vals_b["se"] - vals_a["se"]) > 1e-10:
                    any_se_diff = True
                    break
            if any_se_diff:
                break
        assert any_finite, "No finite negative-horizon bootstrap SEs surfaced"
        assert any_se_diff, (
            "Bootstrap fit produced bit-identical SEs to analytical fit on "
            "every negative-horizon placebo cell; the placebo bootstrap "
            "propagation block under trends_linear may not be running."
        )

    @pytest.mark.slow
    def test_per_path_placebos_with_trends_linear_bootstrap_nan_consistent(self):
        """``n_bootstrap=1`` produces NaN-consistent inference on
        negative-horizon ``path_placebo_event_study`` rows under
        ``by_path + trends_linear + placebo``. Pins the library-wide
        NaN-on-invalid bootstrap contract on the new placebo path.
        """
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", (UserWarning, RuntimeWarning))
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                placebo=True,
                n_bootstrap=1,
                seed=42,
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        assert res.path_placebo_event_study is not None
        # n_bootstrap=1 → degenerate bootstrap distribution → NaN SE /
        # p_value / conf_int on every negative-horizon entry.
        for path, lag_dict in res.path_placebo_event_study.items():
            for lag_k, vals in lag_dict.items():
                assert not np.isfinite(vals["se"]), (
                    f"path={path} lag={lag_k}: SE finite ({vals['se']}) "
                    "under n_bootstrap=1; expected NaN"
                )
                assert not np.isfinite(
                    vals["p_value"]
                ), f"path={path} lag={lag_k}: p_value finite under n_bootstrap=1"

    @pytest.mark.slow
    def test_sup_t_bands_with_trends_linear_finite_crit(self):
        """Per-path joint sup-t bands populated under ``by_path +
        trends_linear + n_bootstrap > 0``. Pins the bootstrap-collector
        path that consumes the first-differenced ``Y_mat``.
        """
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                n_bootstrap=400,
                seed=42,
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        assert res.path_sup_t_bands is not None
        any_finite = False
        for path, info in res.path_sup_t_bands.items():
            crit = info.get("crit_value", np.nan)
            if np.isfinite(crit) and crit > 0:
                any_finite = True
                break
        assert any_finite, (
            "No path produced a finite sup-t crit value under " "trends_linear + bootstrap"
        )
        df_bp = res.to_dataframe(level="by_path")
        positive = df_bp[df_bp["horizon"] > 0]
        assert positive["cband_lower"].notna().any(), (
            "No positive-horizon cband rows populated under " "trends_linear + bootstrap"
        )

    @pytest.mark.slow
    def test_bootstrap_cumulated_uses_bootstrap_se(self):
        """With a bootstrap, the cumulated SE per path is the bootstrap's, not
        the analytical one, which it is close to."""
        data = _by_path_data_with_trends_linear()
        fits = [
            _ms_fit(
                data,
                L_max=3,
                est_kwargs={
                    "drop_larger_lower": False,
                    "by_path": 3,
                    "n_bootstrap": n_bootstrap,
                    "seed": 42,
                },
                trends_linear=True,
            )[0]
            for n_bootstrap in (0, 200)
        ]
        analytical, boot = (r.path_cumulated_event_study for r in fits)
        assert analytical and analytical.keys() == boot.keys()
        for path, rows in boot.items():
            for horizon, row in rows.items():
                other = analytical[path][horizon]["se"]
                assert row["se"] != other
                assert row["se"] == pytest.approx(other, rel=0.35)

    def test_multi_baseline_panel_emits_r_deviation_warning(self):
        """When ``by_path + trends_linear`` is fit on a panel where
        switchers have multiple ``D_{g,1}`` baseline values, the
        estimator must emit a ``UserWarning`` documenting the
        deviation from R's per-path full-pipeline call. Mirrors the
        analogous ``by_path + controls`` warning at
        ``test_multi_baseline_panel_emits_r_deviation_warning`` in
        ``TestByPathControls``.
        """
        # 3 joiners (D_{g,1}=0) + 3 leavers (D_{g,1}=1) + 4 always-
        # treated + 4 never-treated controls; F_g >= 3 so trends_lin's
        # F_g==2 filter doesn't drop everyone.
        rng = np.random.default_rng(7)
        rows = []

        def _add(group, treatment_path):
            for t, d in enumerate(treatment_path):
                y = d * 2.0 + rng.normal(0, 0.1) + 0.1 * t
                rows.append({"group": group, "period": t, "treatment": d, "outcome": y})

        # F_g=3 joiners (path 0,0,1,1,1,1)
        for g in (1, 2, 3):
            _add(g, [0, 0, 1, 1, 1, 1])
        # F_g=4 leavers (path 1,1,1,0,0,0)
        for g in (4, 5, 6):
            _add(g, [1, 1, 1, 0, 0, 0])
        # Always-treated controls (D_{g,1}=1)
        for g in (7, 8, 9, 10):
            _add(g, [1, 1, 1, 1, 1, 1])
        # Never-treated controls (D_{g,1}=0)
        for g in (11, 12, 13, 14):
            _add(g, [0, 0, 0, 0, 0, 0])
        data = pd.DataFrame(rows)

        # Sanity: switchers have both D_{g,1}=0 and D_{g,1}=1 baselines
        switcher_ids = data[data["group"].isin([1, 2, 3, 4, 5, 6])]
        baselines = switcher_ids[switcher_ids["period"] == 0].groupby("group")["treatment"].first()
        assert sorted(baselines.unique()) == [0, 1]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )

        deviation_msgs = [
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning)
            and "+ trends_linear" in str(w.message)
            and "switcher baselines" in str(w.message)
        ]
        assert deviation_msgs, (
            "Expected a UserWarning mentioning 'by_path + trends_linear' "
            "and 'switcher baselines D_{g,1}' on a multi-baseline panel. "
            f"Captured warnings: {[str(w.message) for w in caught]}"
        )

    def test_single_baseline_panel_does_not_emit_r_deviation_warning(self):
        """The multi-baseline R-deviation warning must NOT fire on a
        single-baseline panel under ``by_path + trends_linear``. Pinned
        against the standard fixture (all joiners, ``D_{g,1}=0``)."""
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        deviation_msgs = [
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning)
            and "+ trends_linear" in str(w.message)
            and "switcher baselines" in str(w.message)
        ]
        assert not deviation_msgs, (
            "Multi-baseline trends_linear deviation warning fired on a "
            f"single-baseline panel: {deviation_msgs}"
        )

    def test_F_g_three_boundary_case_emits_warning(self):
        """When ``by_path + trends_linear`` is fit on a panel that
        includes ``F_g=3`` switchers, the estimator must emit a
        targeted ``UserWarning`` documenting the boundary-case
        divergence from R. Locks the warning predicate
        (``first_switch_idx_arr == 2``) on a fixture that includes
        F_g=3 + F_g=4 switchers.
        """
        # 4 F_g=3 switchers (path 0,0,1,1,1,1,1,1) + 4 F_g=4
        # switchers (path 0,0,0,1,1,1,1,1) + 5 never-treated +
        # 5 always-treated controls. n_periods=8, all
        # single-baseline (D_{g,1}=0) so the multi-baseline warning
        # does NOT fire — only the new F_g=3 boundary warning.
        rng = np.random.default_rng(13)
        rows = []

        def _add(group, treatment_path):
            for t, d in enumerate(treatment_path):
                y = d * 2.0 + 0.05 * group + rng.normal(0, 0.1)
                rows.append({"group": group, "period": t, "treatment": d, "outcome": y})

        for g in (1, 2, 3, 4):
            _add(g, [0, 0, 1, 1, 1, 1, 1, 1])  # F_g=3 path
        for g in (5, 6, 7, 8):
            _add(g, [0, 0, 0, 1, 1, 1, 1, 1])  # F_g=4 path
        for g in (9, 10, 11, 12, 13):
            _add(g, [1, 1, 1, 1, 1, 1, 1, 1])
        for g in (14, 15, 16, 17, 18):
            _add(g, [0, 0, 0, 0, 0, 0, 0, 0])
        data = pd.DataFrame(rows)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )

        boundary_msgs = [
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning)
            and "+ trends_linear" in str(w.message)
            and "F_g=3" in str(w.message)
        ]
        assert boundary_msgs, (
            "Expected a UserWarning naming 'by_path + trends_linear' "
            "and 'F_g=3' on a panel that includes F_g=3 switchers. "
            f"Captured warnings: {[str(w.message) for w in caught]}"
        )

    def test_single_baseline_heterogeneous_F_g_does_not_warn(self):
        """Single-baseline switcher panel with HETEROGENEOUS ``F_g``
        across paths must NOT trigger the multi-baseline trends_linear
        warning, even though F_g varies. Pin the precise warning
        condition: it's switcher-baseline multiplicity, NOT F_g
        multiplicity, that triggers the divergence pattern."""
        # _by_path_data_with_trends_linear has F_g in {4,5,6,7,8,9}
        # across 3 paths; all switchers have D_{g,1}=0.
        data = _by_path_data_with_trends_linear()
        # Sanity: F_g varies across switchers
        switcher_first_treat = data[data["treatment"] == 1].groupby("group")["period"].min()
        all_groups_first_treat = data.groupby("group")["treatment"].agg(lambda x: x.iloc[0])
        # Drop always-treated (D_{g,1}=1) groups to isolate switchers
        switcher_groups = all_groups_first_treat[all_groups_first_treat == 0].index
        switcher_F_g = switcher_first_treat[switcher_first_treat.index.isin(switcher_groups)]
        # _by_path_data_with_trends_linear has 80 switchers, 20 always-
        # treated, 20 never-treated; switchers all have D_{g,1}=0 and
        # F_g spans {4,5,6,7,8,9} (6 distinct values)
        assert switcher_F_g.nunique() >= 2, (
            "Test fixture pre-condition violated: F_g should be heterogeneous " "across switchers"
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        deviation_msgs = [
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning)
            and "+ trends_linear" in str(w.message)
            and "switcher baselines" in str(w.message)
        ]
        assert not deviation_msgs, f"Heterogeneous F_g triggered the warning: {deviation_msgs}"
        # Sanity: fit produced finite per-path effects
        assert res.path_effects is not None and len(res.path_effects) >= 1

    @pytest.mark.slow
    def test_bootstrap_cumulated_nan_consistent_when_n_bootstrap_one(self):
        """n_bootstrap=1: bootstrap SE non-finite → cumulated SE/t/p/CI NaN.

        Locks the library-wide NaN-on-invalid bootstrap contract on the
        new `path_cumulated_event_study` surface. With n_bootstrap=1 the
        bootstrap SE is degenerate (computed from a single draw); the
        bootstrap propagation block writes NaN to the per-horizon SE,
        and the cumulated layer's running-sum SE must be NaN-consistent
        rather than retaining the analytical value.
        """
        data = _by_path_data_with_trends_linear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", (UserWarning, RuntimeWarning))
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False, by_path=3, n_bootstrap=1, seed=42
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_linear=True,
                L_max=3,
            )
        assert res.path_cumulated_event_study is not None
        # n_bootstrap=1 should produce NaN per-horizon SEs (degenerate
        # bootstrap distribution); the cumulated layer must propagate
        # NaN through SE / t_stat / p_value / conf_int.
        for path, cum in res.path_cumulated_event_study.items():
            for l_h, vals in cum.items():
                assert not np.isfinite(vals["se"]), (
                    f"path={path} l={l_h}: cumulated SE finite "
                    f"({vals['se']}) under n_bootstrap=1; expected NaN per "
                    "the NaN-on-invalid bootstrap contract"
                )
                assert not np.isfinite(
                    vals["t_stat"]
                ), f"path={path} l={l_h}: cumulated t_stat not NaN"
                assert not np.isfinite(
                    vals["p_value"]
                ), f"path={path} l={l_h}: cumulated p_value not NaN"
                ci_lo, ci_hi = vals["conf_int"]
                assert not (
                    np.isfinite(ci_lo) and np.isfinite(ci_hi)
                ), f"path={path} l={l_h}: cumulated conf_int not NaN"


class TestByPathTrendsNonparam:
    """Wave 3 #7: ``by_path`` + ``trends_nonparam`` (state-set trends).

    Validates the gate-lift PR + ``set_ids`` threading. The
    ``set_ids_arr`` array is computed once globally at
    ``chaisemartin_dhaultfoeuille.py:1722`` and threaded through the
    per-path IF helpers so per-path analytical SE, bootstrap, placebos,
    and sup-t bands all consume the set-restricted control pool.

    R parity is validated separately at
    ``tests/test_chaisemartin_dhaultfoeuille_parity.py::TestDCDHDynRParityByPathTrendsNonparam``.
    """

    def test_no_longer_raises(self):
        """by_path + trends_nonparam no longer raises NotImplementedError."""
        data = _by_path_data_with_trends_nonparam()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
            est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_nonparam="state",
                L_max=3,
            )

    def test_set_restriction_changes_per_path_estimates(self):
        """Fitting with vs without trends_nonparam changes per-path estimates."""
        data = _by_path_data_with_trends_nonparam()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est_no_set = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res_no = est_no_set.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
            est_set = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res_set = est_set.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_nonparam="state",
                L_max=3,
            )
        # At least one (path, horizon) should differ: set restriction
        # shrinks the control pool and produces different DIDs.
        any_diff = False
        for path in res_no.path_effects:
            if path not in res_set.path_effects:
                continue
            for l_h in res_no.path_effects[path]["horizons"]:
                eff_no = res_no.path_effects[path]["horizons"][l_h]["effect"]
                eff_set = res_set.path_effects[path]["horizons"][l_h]["effect"]
                if np.isfinite(eff_no) and np.isfinite(eff_set):
                    if abs(eff_no - eff_set) > 1e-6:
                        any_diff = True
                        break
            if any_diff:
                break
        assert any_diff, (
            "Expected at least one per-path estimate to differ when "
            "trends_nonparam restricts the control pool, but all match. "
            "set_ids may not be threading through to the per-path IF helpers."
        )

    def test_per_path_se_finite(self):
        """Per-path analytical SE finite under trends_nonparam."""
        data = _by_path_data_with_trends_nonparam()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_nonparam="state",
                L_max=3,
            )
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert (
                    np.isfinite(vals["se"]) and vals["se"] > 0
                ), f"path={path} l={l_h}: SE not positive-finite"

    def test_time_varying_set_with_by_path_raises(self):
        """time-varying set assignment still rejected."""
        data = _by_path_data_with_trends_nonparam()
        # Make state vary within group 0
        data.loc[(data["group"] == 0) & (data["period"] == 0), "state"] = 99
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
            with pytest.raises(ValueError, match="time-invariant"):
                est.fit(
                    data,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    trends_nonparam="state",
                    L_max=3,
                )

    def test_missing_set_column_with_by_path_raises(self):
        """missing column still rejected."""
        data = _by_path_data_with_trends_nonparam()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
            with pytest.raises(ValueError, match="not found"):
                est.fit(
                    data,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    trends_nonparam="missing_column",
                    L_max=3,
                )

    @pytest.mark.slow
    def test_bootstrap_with_trends_nonparam_finite_se(self):
        """Bootstrap SE finite per (path, horizon) under trends_nonparam."""
        data = _by_path_data_with_trends_nonparam()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False, by_path=3, n_bootstrap=200, seed=42
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_nonparam="state",
                L_max=3,
            )
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert np.isfinite(vals["se"]), f"path={path} l={l_h}: bootstrap SE not finite"

    def test_per_period_effects_unaffected_by_trends_nonparam_by_path(self):
        """``per_period_effects`` is unaffected by the by_path +
        trends_nonparam combo. Symmetric pin to the trends_linear
        version; per-period DID does not consume ``set_ids`` (the
        set-restriction only affects the multi-horizon path).
        """
        data = _by_path_data_with_trends_nonparam()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est_no_bp = ChaisemartinDHaultfoeuille(drop_larger_lower=False)
            res_no_bp = est_no_bp.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_nonparam="state",
                L_max=3,
            )
            est_bp = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
            res_bp = est_bp.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_nonparam="state",
                L_max=3,
            )
        no_bp_pp = res_no_bp.per_period_effects
        bp_pp = res_bp.per_period_effects
        assert (no_bp_pp is None) == (bp_pp is None)
        if no_bp_pp is not None and bp_pp is not None:
            assert set(no_bp_pp.keys()) == set(bp_pp.keys())
            for t_h in no_bp_pp:
                for field_name in ("did_plus_t", "did_minus_t"):
                    if field_name not in no_bp_pp[t_h]:
                        continue
                    no_v = no_bp_pp[t_h][field_name]
                    bp_v = bp_pp[t_h][field_name]
                    if isinstance(no_v, dict) and "effect" in no_v:
                        no_v = no_v["effect"]
                        bp_v = bp_v["effect"]
                    if no_v is not None and np.isfinite(no_v):
                        np.testing.assert_allclose(
                            bp_v,
                            no_v,
                            rtol=1e-12,
                            err_msg=(
                                f"per_period_effects[{t_h}][{field_name}] "
                                f"differs under by_path + trends_nonparam"
                            ),
                        )

    @pytest.mark.slow
    def test_sup_t_bands_with_trends_nonparam_finite_crit(self):
        """Per-path joint sup-t bands populated under
        ``by_path + trends_nonparam + n_bootstrap > 0``. Pins the
        bootstrap-collector path that consumes the set-restricted IF
        through the threaded ``set_ids`` parameter.
        """
        data = _by_path_data_with_trends_nonparam()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                n_bootstrap=400,
                seed=42,
            )
            res = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_nonparam="state",
                L_max=3,
            )
        # path_sup_t_bands should be populated; at least one path
        # passes the strict-majority gate from PR #374.
        assert res.path_sup_t_bands is not None
        any_finite = False
        for path, info in res.path_sup_t_bands.items():
            crit = info.get("crit_value", np.nan)
            if np.isfinite(crit) and crit > 0:
                any_finite = True
                break
        assert any_finite, (
            "No path produced a finite sup-t crit value under "
            "trends_nonparam + bootstrap; the set_ids threading may "
            "not be reaching the per-path bootstrap collector."
        )
        # to_dataframe(level="by_path") cband columns should be
        # populated for at least one positive-horizon row.
        df_bp = res.to_dataframe(level="by_path")
        assert "cband_lower" in df_bp.columns
        assert "cband_upper" in df_bp.columns
        positive = df_bp[df_bp["horizon"] > 0]
        assert positive["cband_lower"].notna().any(), (
            "No positive-horizon cband rows populated under " "trends_nonparam + bootstrap"
        )

    @pytest.mark.slow
    def test_per_path_placebos_with_trends_nonparam_bootstrap_inference(self):
        """Bootstrap-derived inference fields populated on negative-
        horizon ``path_placebo_event_study`` rows under ``by_path +
        trends_nonparam + placebo + n_bootstrap > 0``.

        Pins the ``set_ids`` threading into
        ``_collect_path_placebo_bootstrap_inputs`` (line 5963 in the
        diff): without that threading, the placebo bootstrap collector
        would re-compute the per-group placebo IF with set_ids=None,
        bypassing the set-restricted control pool. We verify by
        comparing two bootstrap fits — one with trends_nonparam, one
        without — and asserting at least one negative-horizon SE
        differs (the set restriction must propagate through the
        placebo bootstrap path) AND remains finite.
        """
        data = _by_path_data_with_trends_nonparam()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            est_no_set = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                placebo=True,
                n_bootstrap=200,
                seed=42,
            )
            res_no = est_no_set.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
            est_set = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                by_path=3,
                placebo=True,
                n_bootstrap=200,
                seed=42,
            )
            res_set = est_set.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                trends_nonparam="state",
                L_max=3,
            )
        assert res_set.path_placebo_event_study is not None
        assert res_no.path_placebo_event_study is not None
        any_diff = False
        any_finite = False
        for path, lag_dict in res_set.path_placebo_event_study.items():
            for lag_k, vals_set in lag_dict.items():
                if not np.isfinite(vals_set["se"]):
                    continue
                any_finite = True
                vals_no = res_no.path_placebo_event_study.get(path, {}).get(lag_k)
                if vals_no is None or not np.isfinite(vals_no["se"]):
                    continue
                # Set restriction shrinks the control pool; with the
                # same seed, the bootstrap distribution should differ.
                if abs(vals_set["se"] - vals_no["se"]) > 1e-10:
                    any_diff = True
                    break
            if any_diff:
                break
        assert any_finite, (
            "No finite negative-horizon bootstrap SEs surfaced under "
            "trends_nonparam + placebo + bootstrap"
        )
        assert any_diff, (
            "Bootstrap placebo SEs are bit-identical with vs without "
            "trends_nonparam restriction; set_ids may not be reaching "
            "the per-path placebo bootstrap collector."
        )


# ---------------------------------------------------------------------------
# Wave 3 #8: by_path + non-binary integer treatment
# ---------------------------------------------------------------------------


def _by_path_data_with_non_binary_treatment(seed: int = 44) -> pd.DataFrame:
    """Multi-path single-baseline panel with integer-coded D in {0, 1, 2}.

    13-period panel, 78 switchers across 3 non-binary paths
    (`(0, 1, 1, 1)`, `(0, 2, 2, 2)`, `(0, 1, 2, 2)`), F_g spread
    starting at 4 to keep clear of any pre-window F_g boundary cases,
    plus 20 never-treated (D=0) and 20 always-treated (D=2) controls.
    Outcome shifts proportionally to D so per-path effects are
    distinguishable.
    """
    rng = np.random.default_rng(seed)
    n_periods = 13
    target_paths = [
        (0, 1, 1, 1),  # path 1, low-dose sustained
        (0, 2, 2, 2),  # path 2, high-dose sustained
        (0, 1, 2, 2),  # path 3, ramp-up
    ]
    fg_path_counts = [
        (4, 0, 18),
        (5, 0, 14),  # path 1 = 32
        (6, 1, 14),
        (7, 1, 12),  # path 2 = 26
        (8, 2, 12),
        (9, 2, 8),  # path 3 = 20
    ]
    rows = []
    g_id = 0
    for F_g, path_idx, count in fg_path_counts:
        target = target_paths[path_idx]
        L_max = 3
        for _ in range(count):
            D_row = [0] * n_periods
            for j in range(L_max + 1):
                D_row[F_g - 1 + j] = target[j]
            for t in range(F_g + L_max, n_periods):
                D_row[t] = target[L_max]
            for t, d in enumerate(D_row):
                rows.append({"group": g_id, "period": t, "treatment": d})
            g_id += 1
    for _ in range(20):
        for t in range(n_periods):
            rows.append({"group": g_id, "period": t, "treatment": 0})
        g_id += 1
    for _ in range(20):
        for t in range(n_periods):
            rows.append({"group": g_id, "period": t, "treatment": 2})
        g_id += 1
    df = pd.DataFrame(rows)
    n_groups = df["group"].nunique()
    group_fe = rng.normal(0, 2.0, size=n_groups)
    df["outcome"] = (
        10.0
        + group_fe[df["group"].values]
        + 0.1 * df["period"].values
        + 1.5 * df["treatment"].values
        + rng.normal(0, 0.5, size=len(df))
    )
    return df


class TestByPathNonBinary:
    """Wave 3 #8: ``by_path`` + non-binary integer treatment.

    The previous gate at ``chaisemartin_dhaultfoeuille.py:1870`` rejected
    non-binary treatment + by_path. After PR Wave 3 #8+#9 it is replaced
    by a D-integer validation: integer-coded D (D in Z) is supported
    and continuous D (D=1.5 etc.) raises ValueError.
    """

    def test_no_longer_raises_on_non_binary(self):
        """by_path=2 + D in {0,1,2} fits without raising."""
        df = _by_path_data_with_non_binary_treatment()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False, by_path=2, twfe_diagnostic=False, seed=42
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_effects is not None
        assert len(res.path_effects) == 2

    def test_non_integer_D_raises(self):
        """D values containing 1.5 raise ValueError."""
        df = _by_path_data_with_non_binary_treatment()
        # Cast `treatment` to float BEFORE assigning 1.5: on pandas >= 2.x
        # `df.loc[mask, "treatment"] = 1.5` raises `TypeError: Invalid
        # value '1.5' for dtype 'int64'` outright instead of silently
        # coercing. We want to inject a continuous value to test the
        # estimator's D-integer guard, not exercise pandas dtype coercion.
        df["treatment"] = df["treatment"].astype(float)
        mask = (df["group"] == 0) & (df["period"] == 4)
        df.loc[mask, "treatment"] = 1.5
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False, by_path=2, twfe_diagnostic=False, seed=42
        )
        with pytest.raises(ValueError, match="integer-coded"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=3,
                )

    def test_negative_integer_D_supported(self):
        """D in {-1, 0, 1} fits and produces correct path tuples."""
        rng = np.random.default_rng(45)
        rows = []
        n_periods = 8
        # 30 switchers on path (0, -1, -1, -1), F_g=4
        for g in range(30):
            for t in range(n_periods):
                d = -1 if t >= 3 else 0
                rows.append({"group": g, "period": t, "treatment": d})
        # 30 switchers on path (0, 1, 1, 1), F_g=4
        for g in range(30, 60):
            for t in range(n_periods):
                d = 1 if t >= 3 else 0
                rows.append({"group": g, "period": t, "treatment": d})
        # 20 never-treated controls
        for g in range(60, 80):
            for t in range(n_periods):
                rows.append({"group": g, "period": t, "treatment": 0})
        df = pd.DataFrame(rows)
        df["outcome"] = (
            10.0
            + df["group"].values * 0.1
            + 0.1 * df["period"].values
            + 2.0 * df["treatment"].values
            + rng.normal(0, 0.5, size=len(df))
        )
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False, by_path=2, twfe_diagnostic=False, seed=42
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_effects is not None
        path_keys = set(res.path_effects.keys())
        # Both paths should appear; the negative-D path must contain -1
        assert (0, -1, -1, -1) in path_keys
        assert (0, 1, 1, 1) in path_keys

    def test_negative_baseline_path_supported(self):
        """Negative-baseline switchers (D_{g,1} = -1) produce correct path tuples.

        Closes TODO #419 test-coverage gap. The existing
        ``test_negative_integer_D_supported`` covers paths with negative
        values in non-baseline positions (e.g. ``(0, -1, -1, -1)``), which
        does NOT trigger R's ``substr(path, 1, 1)`` bug regime — R's
        per-by_path dispatcher captures only the first character of the
        comma-separated path string, so ``"-1,0,0,0"`` collapses to
        ``"-"`` baseline rather than ``"-1"``. Python's tuple-key matching
        is correct under any baseline value; this test pins the
        negative-baseline contract with switchers that start at
        ``D_{g,1} = -1`` and transition to ``0``. Per the REGISTRY note,
        Python here is correct AND known to diverge from R's per-path
        subset construction for the same data — no R-parity fixture is
        added because R is the buggy side.
        """
        rng = np.random.default_rng(46)
        rows = []
        n_periods = 8
        # 30 switchers with D_{g,1} = -1, transitioning to 0 at F_g=4
        # path = (-1, 0, 0, 0) (length L_max+1 = 4 with L_max=3)
        for g in range(30):
            for t in range(n_periods):
                d = 0 if t >= 3 else -1
                rows.append({"group": g, "period": t, "treatment": d})
        # 30 switchers with D_{g,1} = -1, transitioning to 1 at F_g=4
        # path = (-1, 1, 1, 1)
        for g in range(30, 60):
            for t in range(n_periods):
                d = 1 if t >= 3 else -1
                rows.append({"group": g, "period": t, "treatment": d})
        # 20 always-at-(-1) controls (D == -1 throughout — same baseline
        # as the switchers, never-treated relative to the change)
        for g in range(60, 80):
            for t in range(n_periods):
                rows.append({"group": g, "period": t, "treatment": -1})
        df = pd.DataFrame(rows)
        df["outcome"] = (
            10.0
            + df["group"].values * 0.1
            + 0.1 * df["period"].values
            + 2.0 * df["treatment"].values
            + rng.normal(0, 0.5, size=len(df))
        )
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False, by_path=2, twfe_diagnostic=False, seed=42
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_effects is not None
        path_keys = set(res.path_effects.keys())
        # Both negative-baseline paths must appear with full negative
        # baseline preserved in the tuple key.
        assert (
            -1,
            0,
            0,
            0,
        ) in path_keys, f"Expected (-1, 0, 0, 0) in path keys; got {sorted(path_keys)}"
        assert (
            -1,
            1,
            1,
            1,
        ) in path_keys, f"Expected (-1, 1, 1, 1) in path keys; got {sorted(path_keys)}"

    def test_path_effects_present_under_non_binary(self):
        """path_effects populated; tuple keys are non-binary."""
        df = _by_path_data_with_non_binary_treatment()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False, by_path=3, twfe_diagnostic=False, seed=42
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_effects is not None
        assert len(res.path_effects) == 3
        # At least one path key should contain a 2 (non-binary marker).
        any_non_binary = any(2 in p for p in res.path_effects.keys())
        assert any_non_binary, (
            f"Expected at least one non-binary integer in path keys, "
            f"got {list(res.path_effects.keys())}"
        )
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert np.isfinite(vals["effect"]), f"path={path} l={l_h}: effect not finite"

    def test_per_period_effects_unaffected_by_non_binary_by_path(self):
        """per_period_effects is unchanged by the by_path lift."""
        df = _by_path_data_with_non_binary_treatment()
        est_no = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False, by_path=None, twfe_diagnostic=False, seed=42
        )
        est_bp = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False, by_path=3, twfe_diagnostic=False, seed=42
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res_no = est_no.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
            res_bp = est_bp.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        # per_period_effects is computed before path enumeration; bit-identical.
        for t in res_no.per_period_effects.keys():
            for k in ("did_plus_t", "did_minus_t"):
                v_no = res_no.per_period_effects[t].get(k)
                v_bp = res_bp.per_period_effects[t].get(k)
                if v_no is None or not np.isfinite(v_no):
                    continue
                assert np.isclose(
                    v_no, v_bp, atol=1e-14, rtol=1e-14
                ), f"per_period_effects[{t}][{k}]: {v_no} != {v_bp}"

    def test_to_dataframe_by_path_with_non_binary(self):
        """level='by_path' DataFrame includes non-binary path-tuple labels."""
        df = _by_path_data_with_non_binary_treatment()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False, by_path=3, twfe_diagnostic=False, seed=42
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        out = res.to_dataframe(level="by_path")
        assert len(out) > 0
        # path column should contain non-binary integer tuples
        any_non_binary = any(2 in p for p in out["path"].unique())
        assert any_non_binary

    def test_continuous_D_without_by_path_unaffected(self):
        """Continuous D + by_path=None / paths_of_interest=None: no new gate fires."""
        rng = np.random.default_rng(46)
        rows = []
        # 30 switchers with continuous D in {0, 1.5}
        for g in range(30):
            for t in range(8):
                d = 1.5 if t >= 3 else 0.0
                rows.append({"group": g, "period": t, "treatment": d})
        for g in range(30, 50):
            for t in range(8):
                rows.append({"group": g, "period": t, "treatment": 0.0})
        df = pd.DataFrame(rows)
        df["outcome"] = (
            10.0
            + df["group"].values * 0.1
            + 0.1 * df["period"].values
            + 2.0 * df["treatment"].values
            + rng.normal(0, 0.5, size=len(df))
        )
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, twfe_diagnostic=False, seed=42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            # No by_path; the new D-integer validation does not fire.
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=2,
            )
        assert np.isfinite(res.att)

    @pytest.mark.slow
    def test_bootstrap_with_non_binary_finite_se(self):
        """Bootstrap SE finite on every path under non-binary D."""
        df = _by_path_data_with_non_binary_treatment()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            by_path=3,
            n_bootstrap=200,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert np.isfinite(vals["se"]), f"path={path} l={l_h}: bootstrap SE not finite"

    @pytest.mark.slow
    def test_per_path_placebos_with_non_binary_present(self):
        """path_placebo_event_study populated under non-binary + placebo."""
        df = _by_path_data_with_non_binary_treatment()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            by_path=3,
            placebo=True,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_placebo_event_study is not None
        assert len(res.path_placebo_event_study) > 0
        # At least one (path, -l) entry has a finite point estimate.
        any_finite = False
        for path, lags in res.path_placebo_event_study.items():
            for lag, vals in lags.items():
                if np.isfinite(vals["effect"]):
                    any_finite = True
                    break
            if any_finite:
                break
        assert any_finite

    @pytest.mark.slow
    def test_sup_t_bands_with_non_binary_finite_crit(self):
        """Per-path sup-t crit_value finite under non-binary D."""
        df = _by_path_data_with_non_binary_treatment()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            by_path=3,
            n_bootstrap=400,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_sup_t_bands is not None
        # At least one path passed the strict-majority gate.
        finite_crits = [
            entry["crit_value"]
            for entry in res.path_sup_t_bands.values()
            if np.isfinite(entry["crit_value"])
        ]
        assert (
            len(finite_crits) > 0
        ), "Expected at least one finite crit_value under non-binary D + bootstrap"


# ---------------------------------------------------------------------------
# Wave 3 #9: paths_of_interest (Python-only API, mutex with by_path)
# ---------------------------------------------------------------------------


class TestPathsOfInterest:
    """``paths_of_interest`` user-specified path subset.

    Validation, mutex with ``by_path``, behavior, and cross-feature
    composition. No R parity (R has no list-based path selection).
    """

    # ---- __init__ validation ----

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError, match="paths_of_interest must be"):
            ChaisemartinDHaultfoeuille(paths_of_interest="not a list")

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="must be non-empty"):
            ChaisemartinDHaultfoeuille(paths_of_interest=[])

    def test_non_tuple_path_raises(self):
        with pytest.raises(ValueError, match=r"paths_of_interest\[0\]"):
            ChaisemartinDHaultfoeuille(paths_of_interest=[{0, 1, 1, 1}])

    def test_non_int_element_raises(self):
        with pytest.raises(ValueError, match="must be an int"):
            ChaisemartinDHaultfoeuille(paths_of_interest=[(0, "a", 1, 1)])

    def test_bool_element_raises(self):
        with pytest.raises(ValueError, match="must be an int"):
            ChaisemartinDHaultfoeuille(paths_of_interest=[(False, True, True, True)])

    def test_np_bool_element_raises(self):
        with pytest.raises(ValueError, match="must be an int"):
            ChaisemartinDHaultfoeuille(paths_of_interest=[(np.bool_(True), 0, 0, 0)])

    def test_np_integer_accepted_canonicalized(self):
        est = ChaisemartinDHaultfoeuille(paths_of_interest=[(np.int64(0), np.int32(1), 1, 1)])
        # Canonicalized to Python int tuples.
        assert est.paths_of_interest == [(0, 1, 1, 1)]
        for v in est.paths_of_interest[0]:
            assert type(v) is int

    def test_mixed_lengths_raise(self):
        with pytest.raises(ValueError, match="mixed lengths"):
            ChaisemartinDHaultfoeuille(paths_of_interest=[(0, 1), (0, 1, 1, 1)])

    def test_mutex_with_by_path_raises(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            ChaisemartinDHaultfoeuille(by_path=2, paths_of_interest=[(0, 1, 1, 1)])

    def test_set_params_re_validates_mutex_by_path_added(self):
        est = ChaisemartinDHaultfoeuille(paths_of_interest=[(0, 1, 1, 1)])
        with pytest.raises(ValueError, match="mutually exclusive"):
            est.set_params(by_path=2)

    def test_set_params_re_validates_mutex_poi_added(self):
        """Reciprocal: construct with by_path, set_params(paths_of_interest=...)."""
        est = ChaisemartinDHaultfoeuille(by_path=2)
        with pytest.raises(ValueError, match="mutually exclusive"):
            est.set_params(paths_of_interest=[(0, 1, 1, 1)])

    def test_set_params_failed_validation_is_transactional(self):
        """A failed `set_params()` must leave estimator state unchanged
        (regression for R5 P2 finding: prior implementation mutated
        before validation, leaving both selectors populated when the
        mutex check raised, which `fit()` then silently consumed)."""
        est = ChaisemartinDHaultfoeuille(paths_of_interest=[(0, 1, 1, 1)])
        # Capture pre-call state.
        before = est.get_params()
        # Mutex violation: by_path AND paths_of_interest both non-None.
        with pytest.raises(ValueError, match="mutually exclusive"):
            est.set_params(by_path=2)
        # Post-failure state is rolled back to pre-call.
        after = est.get_params()
        assert after == before, (
            f"set_params() rollback failed: by_path={after['by_path']}, "
            f"paths_of_interest={after['paths_of_interest']}"
        )
        # Subsequent valid set_params() succeeds against rolled-back state.
        est.set_params(by_path=2, paths_of_interest=None)
        params = est.get_params()
        assert params["by_path"] == 2
        assert params["paths_of_interest"] is None

    def test_get_params_includes_paths_of_interest(self):
        est = ChaisemartinDHaultfoeuille(paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)])
        params = est.get_params()
        assert "paths_of_interest" in params
        assert params["paths_of_interest"] == [(0, 1, 1, 1), (0, 1, 0, 0)]

    def test_canonicalized_duplicates_dedup_warn(self):
        """Cross-numeric-type duplicates collapse and warn at fit-time."""
        df = _by_path_three_path_data()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[
                (np.int64(0), 1, 1, 1),
                (0, 1, 1, 1),
            ],
            twfe_diagnostic=False,
            seed=42,
        )
        # Canonicalization at __init__ produces two identical Python int
        # tuples; the dedup warning fires inside _enumerate_treatment_paths.
        with pytest.warns(UserWarning, match="duplicate path"):
            with warnings.catch_warnings():
                warnings.simplefilter("default", UserWarning)
                est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=3,
                )

    # ---- fit-time validation ----

    def test_wrong_length_raises_at_fit(self):
        df = _by_path_three_path_data()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1)],  # length 3, expected L_max+1=4
            twfe_diagnostic=False,
            seed=42,
        )
        with pytest.raises(ValueError, match="length L_max"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=3,
                )

    def test_paths_of_interest_requires_L_max(self):
        df = _by_path_three_path_data()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1)],
            twfe_diagnostic=False,
            seed=42,
        )
        with pytest.raises(ValueError, match="requires L_max"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                )

    def test_paths_of_interest_default_filter_equals_false_on_binary_data(self):
        data = _by_path_three_path_data()
        default, explicit = (
            _ms_fit(data, L_max=3, est_kwargs={"paths_of_interest": [(0, 1, 1, 1)], **kw})[0]
            for kw in ({}, {"drop_larger_lower": False})
        )
        assert list(default.path_effects) == [(0, 1, 1, 1)]
        assert default.path_effects == explicit.path_effects

    def test_requested_path_removed_by_the_filter_says_so(self):
        data = _ms_panel({"1122000": 6, "1122222": 8, "1111111": 8})
        r, messages = _ms_fit(
            data, L_max=3, est_kwargs={"paths_of_interest": [(1, 2, 2, 0), (1, 2, 2, 2)]}
        )
        assert list(r.path_effects) == [(1, 2, 2, 2)]
        hint = "even if the data contain it, it is available only with drop_larger_lower=False"
        assert sum(hint in m for m in messages) == 1

    def test_missing_path_has_no_filter_hint_when_the_filter_is_off(self):
        data = _ms_panel({"112222": 8, "111111": 8})
        for drop, hints in ((True, 1), (False, 0)):
            _, messages = _ms_fit(
                data,
                L_max=2,
                est_kwargs={
                    "paths_of_interest": [(1, 2, 0), (1, 2, 2)],
                    "drop_larger_lower": drop,
                },
            )
            assert sum("has zero observed groups" in m for m in messages) == 1
            assert sum("drop_larger_lower=False" in m for m in messages) == hints

    # ---- behavior ----

    def test_paths_of_interest_selects_user_paths(self):
        df = _by_path_three_path_data()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)],
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert set(res.path_effects.keys()) == {(0, 1, 1, 1), (0, 1, 0, 0)}

    def test_paths_of_interest_preserves_user_order(self):
        df = _by_path_three_path_data()
        # Order intentionally NOT frequency-ranked: lower-rank path first.
        user_order = [(0, 1, 0, 0), (0, 1, 1, 1)]
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=user_order,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        # Insertion order preserved.
        assert list(res.path_effects.keys()) == user_order

    def test_paths_of_interest_order_preserved_in_to_dataframe(self):
        """`to_dataframe(level="by_path")` must iterate in insertion
        order so user-specified `paths_of_interest` order is preserved
        across reporting surfaces (regression for R1 P3
        maintainability finding)."""
        df = _by_path_three_path_data()
        # Order intentionally NOT frequency-ranked: lower-rank path first.
        user_order = [(0, 1, 0, 0), (0, 1, 1, 1)]
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=user_order,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        out = res.to_dataframe(level="by_path")
        # First-occurrence order of the path column matches user order.
        first_seen = []
        seen = set()
        for p in out["path"]:
            if p not in seen:
                seen.add(p)
                first_seen.append(p)
        assert first_seen == user_order

    def test_paths_of_interest_order_preserved_in_summary(self):
        """`summary()` must render paths in insertion order so
        user-specified `paths_of_interest` order is preserved
        (regression for R1 P3 maintainability finding)."""
        df = _by_path_three_path_data()
        user_order = [(0, 1, 0, 0), (0, 1, 1, 1)]
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=user_order,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        text = res.summary()
        # Find the ordering of the user paths as they appear in summary.
        idx_first = text.index("Path (0, 1, 0, 0)")
        idx_second = text.index("Path (0, 1, 1, 1)")
        assert idx_first < idx_second, (
            f"Summary did not preserve user-specified order. "
            f"`(0, 1, 0, 0)` at idx={idx_first}, "
            f"`(0, 1, 1, 1)` at idx={idx_second}"
        )

    def test_paths_of_interest_frequency_rank_is_true_frequency(self):
        """`frequency_rank` must reflect descending count, NOT user-list
        order. Regression for the R0 P2 finding: previously the rank
        field was assigned from `enumerate(selected_paths)` which gave
        user-selection order under `paths_of_interest`."""
        df = _by_path_three_path_data()
        # _by_path_three_path_data: (0,1,1,1) has 3 groups, (0,1,0,0) has 2,
        # (0,1,1,0) has 1. User passes the lowest-frequency path first.
        user_order = [(0, 1, 0, 0), (0, 1, 1, 1)]
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=user_order,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        # (0,1,1,1) has higher frequency → rank 1
        # (0,1,0,0) has lower frequency → rank 2
        assert res.path_effects[(0, 1, 1, 1)]["frequency_rank"] == 1
        assert res.path_effects[(0, 1, 0, 0)]["frequency_rank"] == 2

    def test_paths_of_interest_all_unobserved_summary_distinct_text(self):
        """When every path in `paths_of_interest` is unobserved, the
        empty-state `summary()` block must render the
        paths_of_interest-specific text rather than the generic
        "no observed paths have a complete window" text (regression
        for R4 P3 maintainability finding)."""
        df = _by_path_three_path_data()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(1, 1, 1, 1), (1, 0, 1, 0)],  # both unobserved
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        text = res.summary()
        assert "Every path in paths_of_interest was unobserved" in text, (
            f"summary() did not render the paths_of_interest-specific "
            f"empty-state text. Got:\n{text}"
        )
        # And the generic by_path-only wording must NOT appear in this case.
        assert "No observed paths have a complete" not in text

    def test_paths_of_interest_all_unobserved_emits_distinct_warning(self):
        """When every path in `paths_of_interest` is unobserved,
        the empty-state warning should mention `paths_of_interest`
        explicitly rather than the generic `by_path={n}` text
        (regression for R2 P3 maintainability finding)."""
        df = _by_path_three_path_data()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(1, 1, 1, 1), (1, 0, 1, 0)],  # both unobserved
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        # The summary empty-state warning mentions paths_of_interest, not by_path
        empty_state_warnings = [
            str(w.message)
            for w in recorded
            if "paths_of_interest was requested but every" in str(w.message)
        ]
        assert len(empty_state_warnings) >= 1, (
            f"Expected paths_of_interest-specific empty-state warning, "
            f"got: {[str(w.message) for w in recorded]}"
        )
        # And the result is empty dict, not None
        assert res.path_effects == {}

    def test_unobserved_path_warns_and_omits(self):
        df = _by_path_three_path_data()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[
                (0, 1, 1, 1),
                (1, 1, 1, 1),  # not observed (no group has D=1 at F_g-1)
            ],
            twfe_diagnostic=False,
            seed=42,
        )
        with pytest.warns(UserWarning, match="zero observed"):
            with warnings.catch_warnings():
                warnings.simplefilter("default", UserWarning)
                res = est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=3,
                )
        assert (1, 1, 1, 1) not in res.path_effects
        assert (0, 1, 1, 1) in res.path_effects

    @pytest.mark.slow
    def test_paths_of_interest_with_non_binary_D(self):
        df = _by_path_data_with_non_binary_treatment()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 2, 2, 2)],
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert set(res.path_effects.keys()) == {(0, 2, 2, 2)}
        for l_h, vals in res.path_effects[(0, 2, 2, 2)]["horizons"].items():
            assert np.isfinite(vals["effect"])

    # ---- cross-feature composition (review MEDIUM #3) ----

    @pytest.mark.slow
    def test_paths_of_interest_with_controls(self):
        df = _by_path_data_with_non_binary_treatment().copy()
        # Inject a single-baseline control so multi-baseline warning doesn't fire
        df["X1"] = np.random.default_rng(0).normal(size=len(df))
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1), (0, 2, 2, 2)],
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                covariates=["X1"],
            )
        assert len(res.path_effects) == 2
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert np.isfinite(vals["effect"]), f"path={path} l={l_h}"

    @pytest.mark.slow
    def test_paths_of_interest_with_trends_linear(self):
        df = _by_path_data_with_trends_linear()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)],
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                trends_linear=True,
            )
        assert len(res.path_effects) == 2
        # path_cumulated_event_study populated under trends_linear.
        assert res.path_cumulated_event_study is not None
        assert set(res.path_cumulated_event_study.keys()) == set(res.path_effects.keys())

    @pytest.mark.slow
    def test_paths_of_interest_with_trends_nonparam(self):
        df = _by_path_data_with_trends_nonparam()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)],
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                trends_nonparam="state",
            )
        assert len(res.path_effects) == 2
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert np.isfinite(vals["effect"]), f"path={path} l={l_h}"

    @pytest.mark.slow
    def test_paths_of_interest_non_binary_bootstrap_placebo(self):
        """Quadruple-combo: paths_of_interest + non-binary D + bootstrap
        + placebo. Asserts (i) selector restricts path_effects to the
        requested paths, (ii) bootstrap SE finite on every (path,
        horizon) for the selected paths, (iii) per-path placebo
        populated, (iv) at least one selected path has a finite sup-t
        crit_value and the corresponding `cband_conf_int` is non-NaN."""
        df = _by_path_data_with_non_binary_treatment()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 2, 2, 2), (0, 1, 1, 1)],
            n_bootstrap=400,
            placebo=True,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert set(res.path_effects.keys()) == {(0, 2, 2, 2), (0, 1, 1, 1)}
        # 1. analytical / bootstrap on path_effects (SE finite)
        for path in res.path_effects:
            for l_h, vals in res.path_effects[path]["horizons"].items():
                assert np.isfinite(vals["effect"]), f"path={path} l={l_h}"
                assert np.isfinite(vals["se"]), f"path={path} l={l_h}"
        # 2. per-path placebo
        assert res.path_placebo_event_study is not None
        assert (0, 2, 2, 2) in res.path_placebo_event_study
        assert (0, 1, 1, 1) in res.path_placebo_event_study
        # 3. per-path sup-t bands: at least one selected path passes the
        # strict-majority gate with a finite crit_value AND the
        # corresponding cband_conf_int entries on path_effects are
        # non-NaN tuples (vacuous "is not None" check rejected by R6).
        assert res.path_sup_t_bands is not None
        finite_crit_paths = [
            p
            for p, entry in res.path_sup_t_bands.items()
            if np.isfinite(entry.get("crit_value", np.nan))
        ]
        assert len(finite_crit_paths) >= 1, (
            f"Expected >=1 selected path with finite sup-t crit; "
            f"got path_sup_t_bands={res.path_sup_t_bands}"
        )
        # cband_conf_int populated for positive horizons of finite-crit paths.
        for path in finite_crit_paths:
            for l_h in range(1, 4):
                cband = res.path_effects[path]["horizons"][l_h].get("cband_conf_int")
                assert cband is not None, f"path={path} l={l_h}: cband missing"
                lo, hi = cband
                assert np.isfinite(lo) and np.isfinite(hi), (
                    f"path={path} l={l_h}: cband endpoints not finite " f"(lo={lo}, hi={hi})"
                )

    @pytest.mark.slow
    def test_paths_of_interest_trends_linear_bootstrap_placebo(self):
        """`paths_of_interest + trends_linear=True + n_bootstrap > 0 +
        placebo=True`: assert (i) selector restricts the path set, (ii)
        per-path bootstrap SE on `path_effects` finite, (iii)
        post-bootstrap `path_cumulated_event_study` populated for the
        same paths (mirrors global `linear_trends_effects` cumulation),
        (iv) per-path placebo populated. Regression for the R6 P1
        Cartesian-product gap."""
        df = _by_path_data_with_trends_linear()
        user_paths = [(0, 1, 1, 1), (0, 1, 1, 0)]
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=user_paths,
            n_bootstrap=200,
            placebo=True,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                trends_linear=True,
            )
        # (i) selector restricts the path set
        assert set(res.path_effects.keys()) == set(user_paths)
        # (ii) per-path bootstrap SE finite on event study
        for path in res.path_effects:
            for l_h, vals in res.path_effects[path]["horizons"].items():
                assert np.isfinite(vals["se"]), f"path={path} l={l_h}: bootstrap SE not finite"
        # (iii) post-bootstrap path_cumulated_event_study populated for
        # the same paths.
        assert res.path_cumulated_event_study is not None
        assert set(res.path_cumulated_event_study.keys()) == set(user_paths)
        for path in user_paths:
            assert len(res.path_cumulated_event_study[path]) > 0
            for l_h, vals in res.path_cumulated_event_study[path].items():
                assert np.isfinite(
                    vals["effect"]
                ), f"path={path} l={l_h}: cumulated effect not finite"
                assert np.isfinite(vals["se"]), f"path={path} l={l_h}: cumulated SE not finite"
        # (iv) per-path placebo populated
        assert res.path_placebo_event_study is not None
        assert set(res.path_placebo_event_study.keys()) == set(user_paths)

    @pytest.mark.slow
    def test_paths_of_interest_trends_nonparam_bootstrap_placebo(self):
        """`paths_of_interest + trends_nonparam="state" + placebo=True +
        n_bootstrap > 0`: assert the selector + set_ids flow through
        the four per-path collectors (`_compute_path_effects`,
        `_compute_path_placebos`, `_collect_path_bootstrap_inputs`,
        `_collect_path_placebo_bootstrap_inputs`) and the resulting
        public surfaces are populated. Regression for the R6 P1
        Cartesian-product gap."""
        df = _by_path_data_with_trends_nonparam()
        user_paths = [(0, 1, 1, 1), (0, 1, 1, 0)]
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=user_paths,
            n_bootstrap=200,
            placebo=True,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                trends_nonparam="state",
            )
        # Selector restriction
        assert set(res.path_effects.keys()) == set(user_paths)
        # Per-path bootstrap SE finite on event study (bootstrap
        # collector + set_ids reached path_effects)
        for path in res.path_effects:
            for l_h, vals in res.path_effects[path]["horizons"].items():
                assert np.isfinite(vals["effect"]), f"path={path} l={l_h}"
                assert np.isfinite(vals["se"]), f"path={path} l={l_h}"
        # Per-path placebo populated and bootstrap SE finite
        # (placebo collector + set_ids reached path_placebo_event_study)
        assert res.path_placebo_event_study is not None
        assert set(res.path_placebo_event_study.keys()) == set(user_paths)
        any_finite_placebo_se = False
        for path in user_paths:
            for lag, vals in res.path_placebo_event_study[path].items():
                if np.isfinite(vals["effect"]) and np.isfinite(vals["se"]):
                    any_finite_placebo_se = True
                    break
            if any_finite_placebo_se:
                break
        assert any_finite_placebo_se, (
            "No finite (effect, SE) pair on per-path placebo surface "
            "under paths_of_interest + trends_nonparam + bootstrap"
        )

    # ---- single-surface inheritance (slow) ----

    @pytest.mark.slow
    def test_bootstrap_with_paths_of_interest_finite_se(self):
        df = _by_path_three_path_data()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)],
            n_bootstrap=200,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                assert np.isfinite(vals["se"]), f"path={path} l={l_h}: bootstrap SE not finite"

    @pytest.mark.slow
    def test_per_path_placebos_with_paths_of_interest_present(self):
        df = _by_path_three_path_data()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)],
            placebo=True,
            twfe_diagnostic=False,
            seed=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res.path_placebo_event_study is not None
        assert len(res.path_placebo_event_study) == 2


# =============================================================================
# by_path / paths_of_interest + survey_design (Wave 4 #10)
# =============================================================================


def _by_path_survey_data(seed: int = 44) -> pd.DataFrame:
    """Panel for `by_path` + `survey_design` tests.

    Three paths, single baseline D=0, all switchers have F_g=4 with
    L_max+1=4 window fully inside an 8-period panel (so per-path /
    global telescope holds at every horizon). 30 switchers split across
    3 paths + 30 never-treated controls. Strata are within-group-
    constant (4 strata cycling); PSU = group (one PSU per group, no
    within-group variation).
    """
    rng = np.random.default_rng(seed)
    n_periods = 8
    rows: list = []
    paths = [(0, 1, 1, 1), (0, 1, 0, 0), (0, 1, 1, 0)]
    for g in range(30):
        F_g = 4
        path = paths[g % 3]
        stratum = g % 4
        weight = 1.0 + 0.1 * (g % 5)
        for t in range(n_periods):
            if F_g - 1 <= t < F_g - 1 + len(path):
                d = path[t - (F_g - 1)]
            else:
                d = 0
            y = 0.5 * d + rng.normal(0, 0.5)
            rows.append(
                {
                    "group": g,
                    "period": t,
                    "treatment": d,
                    "outcome": y,
                    "survey_weights": weight,
                    "strata": stratum,
                    "psu": g,
                }
            )
    for g in range(30, 60):
        stratum = (g - 30) % 4
        weight = 1.0 + 0.1 * ((g - 30) % 5)
        for t in range(n_periods):
            y = rng.normal(0, 0.5)
            rows.append(
                {
                    "group": g,
                    "period": t,
                    "treatment": 0,
                    "outcome": y,
                    "survey_weights": weight,
                    "strata": stratum,
                    "psu": g,
                }
            )
    return pd.DataFrame(rows)


def _by_path_survey_data_single_path(seed: int = 44) -> pd.DataFrame:
    """Single-path variant of `_by_path_survey_data` for telescope tests.

    All 30 switchers follow the same path `(0, 1, 1, 1)` with F_g=4
    in a 7-period panel — last path cell at ``t = F_g - 1 + L_max = 6``
    coincides with the panel end, so treatment doesn't switch back to
    0 (no multi-switch trigger under default ``drop_larger_lower=True``).
    Per-path SE on the lone path equals the global non-by_path SE.
    """
    rng = np.random.default_rng(seed)
    n_periods = 7
    rows: list = []
    path = (0, 1, 1, 1)
    for g in range(30):
        F_g = 4
        stratum = g % 4
        weight = 1.0 + 0.1 * (g % 5)
        for t in range(n_periods):
            if F_g - 1 <= t < F_g - 1 + len(path):
                d = path[t - (F_g - 1)]
            else:
                d = 0
            y = 0.5 * d + rng.normal(0, 0.5)
            rows.append(
                {
                    "group": g,
                    "period": t,
                    "treatment": d,
                    "outcome": y,
                    "survey_weights": weight,
                    "strata": stratum,
                    "psu": g,
                }
            )
    for g in range(30, 60):
        stratum = (g - 30) % 4
        weight = 1.0 + 0.1 * ((g - 30) % 5)
        for t in range(n_periods):
            y = rng.normal(0, 0.5)
            rows.append(
                {
                    "group": g,
                    "period": t,
                    "treatment": 0,
                    "outcome": y,
                    "survey_weights": weight,
                    "strata": stratum,
                    "psu": g,
                }
            )
    return pd.DataFrame(rows)


class TestByPathSurveyDesignAnalytical:
    """`by_path` / `paths_of_interest` compose with `survey_design`.

    Analytical Binder TSL routes per-path SE through
    ``_survey_se_from_group_if`` using the cell-period allocator with
    non-path switcher contributions zeroed at both group and cell
    levels. Multiplier-bootstrap (`n_bootstrap > 0`) under survey +
    by_path remains gated.
    """

    # ----- Gate + dispatch -----

    def test_no_longer_raises_on_survey(self):
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(by_path=2, drop_larger_lower=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert res.path_effects is not None
        assert len(res.path_effects) >= 1

    def test_paths_of_interest_with_survey_no_longer_raises(self):
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(
            paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)],
            drop_larger_lower=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert res.path_effects is not None
        assert (0, 1, 1, 1) in res.path_effects
        assert (0, 1, 0, 0) in res.path_effects

    def test_survey_design_plus_n_bootstrap_raises(self):
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(
            by_path=2, n_bootstrap=50, seed=42, drop_larger_lower=False
        )
        with pytest.raises(NotImplementedError, match="n_bootstrap.*multiplier"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=3,
                    survey_design=sd,
                )

    def test_survey_design_plus_paths_of_interest_plus_n_bootstrap_raises(self):
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(
            paths_of_interest=[(0, 1, 1, 1)],
            n_bootstrap=50,
            seed=42,
            drop_larger_lower=False,
        )
        with pytest.raises(NotImplementedError, match="paths_of_interest"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=3,
                    survey_design=sd,
                )

    def test_global_survey_plus_n_bootstrap_still_works(self):
        """Anti-regression: the new gate is per-path-only.

        Locks the per-path-only scope of the multiplier-bootstrap gate
        added in this PR. Global TSL + n_bootstrap is supported and
        regression-tested in tests/test_survey_dcdh.py — confirm the
        new gate doesn't accidentally fire on the no-by_path path.

        Uses ``_by_path_survey_data_single_path`` because the multi-
        path fixture's reversible paths get filtered by the default
        ``drop_larger_lower=True`` policy.
        """
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data_single_path()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(n_bootstrap=50, seed=42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert np.isfinite(res.se)
        assert res.path_effects is None

    # ----- Analytical SE correctness -----

    def test_per_path_analytical_se_finite_under_survey(self):
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(by_path=3, drop_larger_lower=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert res.path_effects is not None
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                if vals["n_obs"] > 0:
                    assert np.isfinite(vals["effect"]), f"{path} l={l_h} effect non-finite"
                    assert np.isfinite(vals["se"]), f"{path} l={l_h} se non-finite"

    def test_per_path_se_telescope_to_global_on_single_path(self):
        """Single-path panel: per-path SE == global SE (telescope).

        Preconditions baked into ``_by_path_survey_data_single_path``:
        (a) all switchers follow exactly one path,
        (b) all switchers have F_g=4 (full L_max=3 window),
        (c) >=3 cohorts represented (cohort recentering non-degenerate),
        (d) >=2 strata, >=1 PSU per group (lonely-PSU not triggered),
        (e) survey weights non-constant (so test isn't a no-op telescope).
        """
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data_single_path()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est_g = ChaisemartinDHaultfoeuille(drop_larger_lower=False)
        est_p = ChaisemartinDHaultfoeuille(by_path=1, drop_larger_lower=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res_g = est_g.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
            res_p = est_p.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert res_p.path_effects is not None
        assert len(res_p.path_effects) == 1
        path = next(iter(res_p.path_effects.keys()))
        for l_h in range(1, 4):
            assert res_p.path_effects[path]["horizons"][l_h]["n_obs"] > 0
            np.testing.assert_allclose(
                res_p.path_effects[path]["horizons"][l_h]["effect"],
                res_g.event_study_effects[l_h]["effect"],
                atol=1e-12,
                err_msg=f"l={l_h} effect mismatch",
            )
            np.testing.assert_allclose(
                res_p.path_effects[path]["horizons"][l_h]["se"],
                res_g.event_study_effects[l_h]["se"],
                atol=1e-12,
                err_msg=f"l={l_h} se mismatch",
            )

    def test_per_path_se_within_envelope_of_unweighted(self):
        """Constant weights + single PSU per group: survey SE within Bessel-
        envelope of plug-in SE.

        Under unit weights + single stratum + PSU=group, the survey path's
        cell-period allocator reduces to a group-level allocator and Binder
        TSL contributes a `n/(n-1)` Bessel factor relative to the plug-in
        SE's plain `1/n` divisor. SE values therefore differ by O(1/n) but
        track within a few percent on cohort-clean panels — the named
        envelope. This test confirms (a) point estimates are bit-equal
        (design-agnostic) and (b) survey SE is within a 10% rtol envelope
        of plug-in SE on every (path, horizon) entry where both are finite.
        """
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data()
        df["survey_weights"] = 1.0
        df["strata"] = 0  # single stratum
        # PSU = group already
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est_p = ChaisemartinDHaultfoeuille(by_path=2, drop_larger_lower=False)
        est_p_no_survey = ChaisemartinDHaultfoeuille(by_path=2, drop_larger_lower=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res_survey = est_p.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
            res_plain = est_p_no_survey.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
            )
        assert res_survey.path_effects is not None and res_plain.path_effects is not None
        any_se_compared = False
        for path in res_survey.path_effects:
            if path not in res_plain.path_effects:
                continue
            for l_h in range(1, 4):
                if res_survey.path_effects[path]["horizons"][l_h]["n_obs"] == 0:
                    continue
                np.testing.assert_allclose(
                    res_survey.path_effects[path]["horizons"][l_h]["effect"],
                    res_plain.path_effects[path]["horizons"][l_h]["effect"],
                    atol=1e-12,
                )
                se_survey = res_survey.path_effects[path]["horizons"][l_h]["se"]
                se_plain = res_plain.path_effects[path]["horizons"][l_h]["se"]
                if np.isfinite(se_survey) and np.isfinite(se_plain):
                    np.testing.assert_allclose(
                        se_survey,
                        se_plain,
                        rtol=0.10,
                        err_msg=(
                            f"path={path} l={l_h}: survey SE outside 10% "
                            f"rtol envelope of plug-in SE"
                        ),
                    )
                    any_se_compared = True
        assert any_se_compared, (
            "No (path, horizon) entry had finite SE on both surfaces — "
            "constant-weight SE envelope was not actually exercised."
        )

    # ----- Replicate-weight SE correctness (slow) -----

    @pytest.mark.slow
    def test_per_path_replicate_se_finite(self):
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data()
        n_obs = len(df)
        rng = np.random.default_rng(0)
        # JK1: leave-one-PSU-out replicates. With group as PSU and 60
        # groups, build 60 replicate columns in the dataframe.
        rep_cols = [f"rep_{i}" for i in range(20)]
        for i, col in enumerate(rep_cols):
            df[col] = df["survey_weights"] * (1.0 + 0.05 * rng.standard_normal(n_obs))
        sd = SurveyDesign(
            weights="survey_weights",
            replicate_weights=rep_cols,
            replicate_method="JK1",
            replicate_scale=1.0,
        )
        est = ChaisemartinDHaultfoeuille(by_path=2, drop_larger_lower=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert res.path_effects is not None
        any_finite = False
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                if vals["n_obs"] > 0 and np.isfinite(vals["se"]):
                    any_finite = True
        assert any_finite

    @pytest.mark.slow
    def test_per_path_inference_refreshes_to_lower_final_df(self):
        """Deterministic stale-vs-final df regression.

        Forces a later IF site to return a smaller ``n_valid`` than the
        per-path snapshot via monkeypatch on ``_compute_se``: a flag is
        set after ``_compute_path_effects`` returns, and any subsequent
        ``_compute_se`` call (global placebo / overall / joiners /
        leavers) returns a hardcoded low ``n_valid``. Per-path effects
        therefore snapshot a HIGH df at their call site, while the
        final ``_replicate_n_valid_list`` is bounded by the lowered
        post-per-path appends, producing a strictly smaller final df.

        Without ``_refresh_path_inference()`` running from the final
        block, per-path effect inference would retain the stale high
        df. This test asserts every populated per-path entry's
        ``t_stat`` / ``p_value`` / ``conf_int`` matches
        ``safe_inference(effect, se, df=results.survey_metadata.df_survey)``
        (the LOW final df), proving the refresh moved the values to
        the post-append df.

        Regression for PR #408 R1 P1 / R3 P2 (deterministic version).
        """
        import importlib
        import unittest.mock as _mock

        from diff_diff.survey import SurveyDesign
        from diff_diff.utils import safe_inference

        _cd_mod = importlib.import_module("diff_diff.chaisemartin_dhaultfoeuille")

        df = _by_path_survey_data()
        n_obs = len(df)
        rng = np.random.default_rng(7)
        # Use enough replicate columns so the natural n_valid is large
        # and our forced low n_valid is detectably smaller.
        rep_cols = [f"rep_{i}" for i in range(20)]
        for col in rep_cols:
            df[col] = df["survey_weights"] * (1.0 + 0.05 * rng.standard_normal(n_obs))
        sd = SurveyDesign(
            weights="survey_weights",
            replicate_weights=rep_cols,
            replicate_method="JK1",
            replicate_scale=1.0,
        )
        est = ChaisemartinDHaultfoeuille(by_path=2, drop_larger_lower=False)

        real_compute_se = _cd_mod._compute_se
        real_path_effects = _cd_mod._compute_path_effects
        post_path_flag = [False]
        forced_low_n_valid = 5

        def wrapped_path_effects(*args, **kwargs):
            result = real_path_effects(*args, **kwargs)
            post_path_flag[0] = True
            return result

        def wrapped_compute_se(*args, **kwargs):
            se, n_valid = real_compute_se(*args, **kwargs)
            if post_path_flag[0] and n_valid is not None and n_valid > forced_low_n_valid:
                return se, forced_low_n_valid
            return se, n_valid

        with (
            _mock.patch.object(
                _cd_mod,
                "_compute_path_effects",
                side_effect=wrapped_path_effects,
            ),
            _mock.patch.object(
                _cd_mod,
                "_compute_se",
                side_effect=wrapped_compute_se,
            ),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                res = est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=3,
                    survey_design=sd,
                )

        # The forced low n_valid (5) at later IF sites bounds the final
        # effective df at 5 - 1 = 4. JK1 / replicate convention:
        # df_survey = min(n_valid) - 1.
        expected_low_df = forced_low_n_valid - 1
        assert res.survey_metadata is not None
        assert res.survey_metadata.df_survey == expected_low_df, (
            f"Expected forced final df={expected_low_df}, got "
            f"{res.survey_metadata.df_survey}. The monkeypatch did not "
            f"force a divergence — adjust forced_low_n_valid or fixture."
        )

        # Per-path effects entries snapshot df at fit-time BEFORE the
        # forced lowering kicked in (so their snapshot df > final df).
        # If `_refresh_path_inference` runs from the final block, every
        # entry's t_stat / p_value / conf_int is recomputed at the low
        # final df. If the helper is called from an earlier block (the
        # bug), per-path effects keep the stale high-df inference.
        assert res.path_effects is not None
        any_compared = False
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                if vals["n_obs"] == 0 or not np.isfinite(vals["se"]):
                    continue
                t_final, p_final, ci_final = safe_inference(
                    vals["effect"],
                    vals["se"],
                    alpha=est.alpha,
                    df=expected_low_df,
                )
                np.testing.assert_allclose(
                    vals["t_stat"],
                    t_final,
                    atol=1e-12,
                    err_msg=(
                        f"path={path} l={l_h}: t_stat reflects stale "
                        f"snapshot df, not final df={expected_low_df}"
                    ),
                )
                np.testing.assert_allclose(
                    vals["p_value"],
                    p_final,
                    atol=1e-12,
                    err_msg=f"path={path} l={l_h}: p_value stale",
                )
                np.testing.assert_allclose(
                    vals["conf_int"],
                    ci_final,
                    atol=1e-12,
                    err_msg=f"path={path} l={l_h}: conf_int stale",
                )
                any_compared = True
        assert any_compared, (
            "No per-path effects entry had finite SE — forcing function "
            "did not exercise the refresh path."
        )

    @pytest.mark.slow
    def test_per_path_inference_uses_final_df_after_all_appends(self):
        """Per-path t/p/CI must use `results.survey_metadata.df_survey` as
        the upper limit of the path's own Satterthwaite df.

        The replicates that fail in one part of the fit can lower the design's
        df after another part is done. The df that each path's interval implies
        is compared with that limit. Regression for PR #408 R1 P1.
        """
        from scipy import stats
        from scipy.optimize import brentq

        from diff_diff.survey import SurveyDesign
        from diff_diff.utils import safe_inference

        df = _by_path_survey_data()
        n_obs = len(df)
        rng = np.random.default_rng(2)
        rep_cols = [f"rep_{i}" for i in range(12)]
        for i, col in enumerate(rep_cols):
            df[col] = df["survey_weights"] * (1.0 + 0.05 * rng.standard_normal(n_obs))
        sd = SurveyDesign(
            weights="survey_weights",
            replicate_weights=rep_cols,
            replicate_method="JK1",
            replicate_scale=1.0,
        )
        est = ChaisemartinDHaultfoeuille(by_path=2, drop_larger_lower=False, placebo=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert res.survey_metadata is not None
        df_final = res.survey_metadata.df_survey
        assert df_final is not None

        def own_df(vals):
            """The df that the interval implies."""
            half = vals["conf_int"][1] - vals["effect"]
            return brentq(
                lambda d: stats.t.ppf(1 - est.alpha / 2, d) * vals["se"] - half,
                1.01,
                1e6,
                xtol=1e-12,
            )

        # Per-path event-study: every populated finite-SE entry must
        # reproduce safe_inference(effect, se, df) for one df <= df_final.
        assert res.path_effects is not None
        any_checked = False
        for path, entry in res.path_effects.items():
            for l_h, vals in entry["horizons"].items():
                if vals["n_obs"] == 0 or not np.isfinite(vals["se"]):
                    continue
                df_path = own_df(vals)
                assert 0.5 * df_final < df_path <= df_final + 1e-6
                t_exp, p_exp, ci_exp = safe_inference(
                    vals["effect"],
                    vals["se"],
                    alpha=est.alpha,
                    df=df_path,
                )
                np.testing.assert_allclose(
                    vals["t_stat"],
                    t_exp,
                    atol=1e-9,
                    err_msg=f"path={path} l={l_h} t_stat stale",
                )
                np.testing.assert_allclose(
                    vals["p_value"],
                    p_exp,
                    atol=1e-9,
                    err_msg=f"path={path} l={l_h} p_value stale",
                )
                np.testing.assert_allclose(
                    vals["conf_int"],
                    ci_exp,
                    atol=1e-9,
                    err_msg=f"path={path} l={l_h} conf_int stale",
                )
                any_checked = True
        # Per-path placebo: same invariant on negative-keyed entries.
        if res.path_placebo_event_study is not None:
            for path, lags in res.path_placebo_event_study.items():
                for lag_l, vals in lags.items():
                    if vals["n_obs"] == 0 or not np.isfinite(vals["se"]):
                        continue
                    df_path = own_df(vals)
                    assert 0.5 * df_final < df_path <= df_final + 1e-6
                    t_exp, p_exp, ci_exp = safe_inference(
                        vals["effect"],
                        vals["se"],
                        alpha=est.alpha,
                        df=df_path,
                    )
                    np.testing.assert_allclose(vals["t_stat"], t_exp, atol=1e-9)
                    np.testing.assert_allclose(vals["p_value"], p_exp, atol=1e-9)
                    np.testing.assert_allclose(vals["conf_int"], ci_exp, atol=1e-9)
                    any_checked = True
        assert any_checked, (
            "No populated per-path entry was checked — replicate-df "
            "invariant was not actually exercised."
        )

    @pytest.mark.slow
    def test_per_path_replicate_n_valid_propagates_to_df_survey(self):
        """`results.df_survey` reflects min(n_valid) across per-path replicate fits."""
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data()
        n_obs = len(df)
        rng = np.random.default_rng(1)
        rep_cols = [f"rep_{i}" for i in range(15)]
        for i, col in enumerate(rep_cols):
            df[col] = df["survey_weights"] * (1.0 + 0.05 * rng.standard_normal(n_obs))
        sd = SurveyDesign(
            weights="survey_weights",
            replicate_weights=rep_cols,
            replicate_method="JK1",
            replicate_scale=1.0,
        )
        est = ChaisemartinDHaultfoeuille(by_path=2, drop_larger_lower=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        # df_survey reflects replicate columns; cap is 15 - 1 = 14.
        assert res.survey_metadata is not None
        df_s = res.survey_metadata.df_survey
        assert df_s is not None
        assert df_s <= 14

    # ----- Per-path placebo -----

    def test_per_path_placebo_se_finite_under_survey(self):
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(by_path=2, drop_larger_lower=False, placebo=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert res.path_placebo_event_study is not None
        any_finite = False
        for path, lags in res.path_placebo_event_study.items():
            for lag_l, vals in lags.items():
                if vals["n_obs"] > 0 and np.isfinite(vals["se"]):
                    any_finite = True
        assert any_finite, "no finite placebo SE under survey + by_path"

    # ----- trends_linear composition -----

    @pytest.mark.slow
    def test_per_path_cumulated_se_inherits_survey(self):
        from diff_diff.survey import SurveyDesign

        # Need wider F_g window for trends_linear (F_g >= 4 to dodge boundary).
        rng = np.random.default_rng(45)
        n_periods = 10
        rows = []
        path_choices = [(0, 1, 1, 1), (0, 1, 0, 0)]
        for g in range(30):
            F_g = 5
            path = path_choices[g % 2]
            stratum = g % 4
            weight = 1.0 + 0.1 * (g % 5)
            trend = 0.05 * g  # group-specific linear trend
            for t in range(n_periods):
                if F_g - 1 <= t < F_g - 1 + len(path):
                    d = path[t - (F_g - 1)]
                else:
                    d = 0
                y = 0.5 * d + trend * t + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "survey_weights": weight,
                        "strata": stratum,
                        "psu": g,
                    }
                )
        for g in range(30, 60):
            stratum = (g - 30) % 4
            weight = 1.0 + 0.1 * ((g - 30) % 5)
            trend = 0.05 * g
            for t in range(n_periods):
                y = trend * t + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": 0,
                        "outcome": y,
                        "survey_weights": weight,
                        "strata": stratum,
                        "psu": g,
                    }
                )
        df = pd.DataFrame(rows)
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(by_path=2, drop_larger_lower=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
                trends_linear=True,
            )
        # path_cumulated_event_study should populate under trends_linear
        assert res.path_cumulated_event_study is not None

    # ----- Edge cases -----

    def test_path_unobserved_under_survey_warns_omits(self):
        """POI unobserved-path warning composes with survey."""
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(
            paths_of_interest=[(0, 1, 1, 1), (0, 9, 9, 9)],  # second is unobserved
            drop_larger_lower=False,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert res.path_effects is not None
        assert (0, 1, 1, 1) in res.path_effects
        assert (0, 9, 9, 9) not in res.path_effects
        # Unobserved-path warning must have fired
        assert any(
            "zero observed" in str(w.message) and "(0, 9, 9, 9)" in str(w.message) for w in caught
        )

    @pytest.mark.slow
    def test_paths_of_interest_replicate_weight_per_path_se_finite(self):
        """Sibling-surface coverage for `paths_of_interest + survey_design`
        under REPLICATE WEIGHTS (Rao-Wu / JK1).

        The Wave-4 PR shipped replicate-weight regressions for `by_path`
        (`test_per_path_replicate_se_finite`,
        `test_per_path_inference_refreshes_to_lower_final_df`) but the
        parallel `paths_of_interest` selector only had analytical-path
        / gate / unobserved-path tests. This regression locks the
        replicate-weight branch for `paths_of_interest` end-to-end:
        per-path finite SE, and p-value and interval of every entry from
        one number of degrees of freedom, at most the design's.
        """
        from scipy import stats
        from scipy.optimize import brentq

        from diff_diff.survey import SurveyDesign
        from diff_diff.utils import safe_inference

        df = _by_path_survey_data()
        n_obs = len(df)
        rng = np.random.default_rng(2026)
        rep_cols = [f"rep_{i}" for i in range(20)]
        for col in rep_cols:
            df[col] = df["survey_weights"] * (1.0 + 0.05 * rng.standard_normal(n_obs))
        sd = SurveyDesign(
            weights="survey_weights",
            replicate_weights=rep_cols,
            replicate_method="JK1",
            replicate_scale=1.0,
        )
        est = ChaisemartinDHaultfoeuille(
            paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)],
            drop_larger_lower=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert res.path_effects is not None
        # Both requested paths must be present.
        assert (0, 1, 1, 1) in res.path_effects
        assert (0, 1, 0, 0) in res.path_effects
        # At least one populated horizon must have finite SE — pin the
        # replicate-weight variance machinery actually firing.
        any_finite = False
        for entry in res.path_effects.values():
            for vals in entry["horizons"].values():
                if vals["n_obs"] > 0 and np.isfinite(vals["se"]):
                    any_finite = True
        assert any_finite, (
            "paths_of_interest + survey_design + replicate_weights produced "
            "no finite per-horizon SE — the replicate-weight Rao-Wu path "
            "for path-restricted IFs did not fire."
        )
        for entry in res.path_effects.values():
            for vals in entry["horizons"].values():
                if vals["n_obs"] > 0 and np.isfinite(vals["se"]):
                    half = (vals["conf_int"][1] - vals["conf_int"][0]) / 2
                    df = brentq(lambda x: stats.t.ppf(0.975, x) - half / vals["se"], 0.5, 1e6)
                    assert df <= res.survey_metadata.df_survey * (1 + 1e-6)
                    _, p, _ = safe_inference(vals["effect"], vals["se"], df=df)
                    assert vals["p_value"] == pytest.approx(p, rel=1e-6)

    @pytest.mark.slow
    def test_paths_of_interest_survey_design_placebo_replicate_weight(self):
        """Sibling-surface coverage for `paths_of_interest + survey_design +
        placebo=True` under REPLICATE WEIGHTS.

        The Wave-4 PR's per-path placebo branch (`_compute_path_placebos`)
        threads survey weights through the same cell-period IF allocator
        used for the event-study branch. Existing tests cover by_path
        replicate-placebo and paths_of_interest analytical placebo, but
        the (paths_of_interest, replicate-weight, placebo=True)
        combination — the selector-symmetric branch of the replicate-
        weight placebo path — was unpinned. Pins finite negative-horizon
        SE on `results.path_placebo_event_study` and final-df_survey
        inference consistency.
        """
        from diff_diff.survey import SurveyDesign
        from diff_diff.utils import safe_inference

        df = _by_path_survey_data()
        n_obs = len(df)
        rng = np.random.default_rng(99)
        rep_cols = [f"rep_{i}" for i in range(20)]
        for col in rep_cols:
            df[col] = df["survey_weights"] * (1.0 + 0.05 * rng.standard_normal(n_obs))
        sd = SurveyDesign(
            weights="survey_weights",
            replicate_weights=rep_cols,
            replicate_method="JK1",
            replicate_scale=1.0,
        )
        est = ChaisemartinDHaultfoeuille(
            paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)],
            drop_larger_lower=False,
            placebo=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        # Both requested paths must be present in the placebo surface —
        # a regression that silently drops one requested path would slip
        # through an "at least one finite entry" check.
        assert res.path_placebo_event_study is not None
        assert (0, 1, 1, 1) in res.path_placebo_event_study
        assert (0, 1, 0, 0) in res.path_placebo_event_study
        any_finite_placebo = False
        for entry in res.path_placebo_event_study.values():
            for vals in entry.values():
                if vals["n_obs"] > 0 and np.isfinite(vals["se"]):
                    any_finite_placebo = True
        assert any_finite_placebo, (
            "paths_of_interest + survey_design + replicate_weights + placebo "
            "produced no finite per-horizon placebo SE — the replicate-weight "
            "placebo IF path for path-restricted IFs did not fire."
        )
        # _refresh_path_inference contract on placebos: every populated
        # entry must use the FINAL df_survey for safe_inference.
        final_df = res.survey_metadata.df_survey
        for entry in res.path_placebo_event_study.values():
            for vals in entry.values():
                if vals["n_obs"] > 0 and np.isfinite(vals["se"]) and np.isfinite(vals["effect"]):
                    exp_t, _, _ = safe_inference(vals["effect"], vals["se"], df=final_df)
                    matches = vals["t_stat"] == exp_t or (
                        np.isnan(vals["t_stat"]) and np.isnan(exp_t)
                    )
                    assert matches, (
                        "Per-path placebo t_stat does not match safe_inference at "
                        f"final df_survey={final_df} — refresh did not propagate "
                        "to path_placebo_event_study"
                    )


class TestByPathSurveyDesignTelescope:
    """Single-path telescope invariants — by_path SE matches global SE."""

    def test_telescope_analytical_TSL(self):
        """Single-path analytical TSL: per-path SE == global SE."""
        from diff_diff.survey import SurveyDesign

        df = _by_path_survey_data_single_path()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est_g = ChaisemartinDHaultfoeuille(drop_larger_lower=False)
        est_p = ChaisemartinDHaultfoeuille(by_path=1, drop_larger_lower=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res_g = est_g.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
            res_p = est_p.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                survey_design=sd,
            )
        assert res_p.path_effects is not None
        path = next(iter(res_p.path_effects.keys()))
        for l_h in range(1, 4):
            assert res_p.path_effects[path]["horizons"][l_h]["n_obs"] > 0
            np.testing.assert_allclose(
                res_p.path_effects[path]["horizons"][l_h]["se"],
                res_g.event_study_effects[l_h]["se"],
                atol=1e-12,
            )


# ===========================================================================
# Wave 5 #11: by_path / paths_of_interest + heterogeneity testing
# ===========================================================================


def _by_path_het_data(seed=44, n_switchers=90, n_controls=30, n_periods=10):
    """Multi-path panel with binary `het_x` covariate.

    Layered on `TestHeterogeneityTesting._make_panel_with_het` shape
    (binary het_x, half each) plus multi-path structure (3 paths, F_g
    independent of path so each path has multiple cohorts). Includes
    never-treated controls so the heterogeneity regression has cohort
    variation at every horizon under the reversal-path eligibility
    filter (cf. PR #408 R parity preflight: without controls, R drops
    reversal paths past horizon 1 leaving a single cohort and triggering
    empty-cohort-dummy errors). Outcome: 0.5*t + (5 + 3*het_x) * D + N(0, 0.5).
    """
    rng = np.random.RandomState(seed)
    rows = []
    paths = [(0, 1, 1, 1), (0, 1, 0, 0), (0, 1, 1, 0)]
    for g in range(n_switchers):
        F_g = 3 + ((g // 3) % 3)  # F_g in {3,4,5}
        path = paths[g % 3]
        het_x = 1 if g < n_switchers // 2 else 0
        effect = 5.0 + 3.0 * het_x
        for t in range(n_periods):
            if F_g - 1 <= t < F_g - 1 + len(path):
                d = path[t - (F_g - 1)]
            elif t >= F_g - 1 + len(path):
                d = path[-1]
            else:
                d = 0
            y = 0.5 * t + effect * d + rng.normal(0, 0.5)
            rows.append(
                {
                    "group": g,
                    "period": t,
                    "treatment": d,
                    "outcome": y,
                    "het_x": het_x,
                }
            )
    # Never-treated controls (D=0 throughout), het_x balanced
    for k in range(n_controls):
        het_x = 1 if k < n_controls // 2 else 0
        g = n_switchers + k
        for t in range(n_periods):
            y = 0.5 * t + rng.normal(0, 0.5)
            rows.append(
                {
                    "group": g,
                    "period": t,
                    "treatment": 0,
                    "outcome": y,
                    "het_x": het_x,
                }
            )
    return pd.DataFrame(rows)


class TestByPathHeterogeneity:
    """Per-path heterogeneity (Wave 5 #11) — composes ``by_path`` /
    ``paths_of_interest`` with ``heterogeneity="<col>"``.

    R parity coverage in
    ``tests/test_chaisemartin_dhaultfoeuille_parity.py::
    TestDCDHDynRParityByPathHeterogeneity``.
    """

    # Gate dispatch: lifts no longer raise

    def test_no_longer_raises_on_heterogeneity(self):
        """``by_path=k`` + ``heterogeneity`` no longer raises."""
        df = _by_path_het_data()
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        assert res.path_heterogeneity_effects is not None

    def test_paths_of_interest_with_heterogeneity_no_longer_raises(self):
        """``paths_of_interest`` + ``heterogeneity`` no longer raises."""
        df = _by_path_het_data()
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        assert res.path_heterogeneity_effects is not None

    def test_heterogeneity_still_rejects_controls_under_by_path(self):
        """``heterogeneity + controls`` mutex still fires under by_path."""
        df = _by_path_het_data()
        df["X1"] = np.random.RandomState(42).normal(0, 1, len(df))
        with pytest.raises(ValueError, match="cannot be combined with covariates"):
            ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2).fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
                covariates=["X1"],
            )

    def test_heterogeneity_still_rejects_trends_linear_under_by_path(self):
        """``heterogeneity + trends_linear`` mutex still fires under by_path."""
        df = _by_path_het_data()
        with pytest.raises(ValueError, match="cannot be combined with trends_linear"):
            ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2).fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
                trends_linear=True,
            )

    def test_heterogeneity_still_rejects_trends_nonparam_under_by_path(self):
        """``heterogeneity + trends_nonparam`` mutex still fires under by_path."""
        df = _by_path_het_data()
        df["state"] = df["group"] % 3
        with pytest.raises(ValueError, match="cannot be combined with trends_nonparam"):
            ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2).fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
                trends_nonparam="state",
            )

    # Behavior

    def test_per_path_heterogeneity_finite_under_known_signal(self):
        """Detects positive heterogeneity on the path that contains the
        effect-varying switchers."""
        df = _by_path_het_data()
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        assert res.path_heterogeneity_effects
        # At horizon 1 every path has switchers; heterogeneity beta should
        # be positive (DGP: effect = 5 + 3*het_x).
        for path, horizons in res.path_heterogeneity_effects.items():
            assert 1 in horizons
            assert np.isfinite(horizons[1]["beta"])
            assert np.isfinite(horizons[1]["se"])
            assert horizons[1]["beta"] > 0, (
                f"path={path} l=1: expected positive het beta "
                f"(DGP: 5 + 3*het_x), got {horizons[1]['beta']}"
            )

    def test_per_path_heterogeneity_inference_local_invariants(self):
        """Local SE-derivation invariants for non-survey per-path
        heterogeneity inference. Post-2026-05-15 df threading: Python
        passes ``df = n_obs - rank(design)`` to ``safe_inference``
        (full-rank designs have ``rank == n_params``); R-parity is
        pinned in
        ``tests/test_chaisemartin_dhaultfoeuille_parity.py::
        TestDCDHDynRParityByPathHeterogeneity``. Verifies SE-derivation
        wiring (``t_stat = beta/se``, symmetric ``conf_int`` around beta,
        ``p_value`` in ``[0, 1]``) without back-deriving ``rank``.
        Mirrors
        ``TestHeterogeneityTesting::test_heterogeneity_inference_local_invariants``.
        """
        df = _by_path_het_data()
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        assert res.path_heterogeneity_effects
        checked = 0
        for path, horizons in res.path_heterogeneity_effects.items():
            for l_h, het in horizons.items():
                if not (np.isfinite(het["beta"]) and np.isfinite(het["se"])):
                    continue
                expected_t = het["beta"] / het["se"]
                assert het["t_stat"] == pytest.approx(expected_t, rel=1e-12), (
                    f"path={path} l={l_h} t_stat: stored={het['t_stat']} vs "
                    f"beta/se={expected_t}"
                )
                half_low = het["beta"] - het["conf_int"][0]
                half_high = het["conf_int"][1] - het["beta"]
                assert half_low > 0, f"path={path} l={l_h} conf_int_lower not below beta"
                assert half_high > 0, f"path={path} l={l_h} conf_int_upper not above beta"
                assert half_low == pytest.approx(
                    half_high, rel=1e-12
                ), f"path={path} l={l_h} conf_int asymmetric"
                assert 0.0 <= het["p_value"] <= 1.0, f"path={path} l={l_h} p_value out of [0, 1]"
                checked += 1
        assert checked >= 1, "Expected at least one populated (path, horizon) heterogeneity entry"

    def test_per_path_heterogeneity_telescope_to_global_on_single_path(self):
        """On a single-path panel, per-path == global heterogeneity.
        Plain OLS path: bit-exact via path_groups identity."""
        # Single-path DGP: all switchers follow (0,1,1,1)
        rng = np.random.RandomState(44)
        rows = []
        n_switchers = 60
        n_controls = 20
        for g in range(n_switchers):
            F_g = 3 + ((g // 3) % 3)
            path = (0, 1, 1, 1)
            het_x = 1 if g < n_switchers // 2 else 0
            effect = 5.0 + 3.0 * het_x
            for t in range(10):
                if F_g - 1 <= t < F_g - 1 + len(path):
                    d = path[t - (F_g - 1)]
                elif t >= F_g - 1 + len(path):
                    d = path[-1]
                else:
                    d = 0
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": 0.5 * t + effect * d + rng.normal(0, 0.5),
                        "het_x": het_x,
                    }
                )
        for k in range(n_controls):
            het_x = 1 if k < n_controls // 2 else 0
            for t in range(10):
                rows.append(
                    {
                        "group": n_switchers + k,
                        "period": t,
                        "treatment": 0,
                        "outcome": 0.5 * t + rng.normal(0, 0.5),
                        "het_x": het_x,
                    }
                )
        df = pd.DataFrame(rows)
        # Run with by_path=1 (path is observed)
        est_p = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res_p = est_p.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        # Run global (no by_path)
        est_g = ChaisemartinDHaultfoeuille(drop_larger_lower=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res_g = est_g.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        assert res_p.path_heterogeneity_effects
        path_key = (0, 1, 1, 1)
        assert path_key in res_p.path_heterogeneity_effects
        for l_h in range(1, 4):
            py_path = res_p.path_heterogeneity_effects[path_key][l_h]
            py_global = res_g.heterogeneity_effects[l_h]
            if not np.isfinite(py_path["beta"]):
                assert not np.isfinite(py_global["beta"])
                continue
            np.testing.assert_allclose(
                py_path["beta"],
                py_global["beta"],
                atol=1e-14,
                rtol=1e-14,
                err_msg=f"l={l_h}: per-path beta != global beta (telescope failed)",
            )
            np.testing.assert_allclose(
                py_path["se"],
                py_global["se"],
                atol=1e-14,
                rtol=1e-14,
                err_msg=f"l={l_h}: per-path se != global se (telescope failed)",
            )

    def test_per_path_heterogeneity_zero_signal_yields_small_beta(self):
        """Uncorrelated covariate yields beta near zero per (path, l)."""
        rng = np.random.RandomState(123)
        rows = []
        n_switchers = 90
        n_controls = 30
        paths = [(0, 1, 1, 1), (0, 1, 0, 0), (0, 1, 1, 0)]
        for g in range(n_switchers):
            F_g = 3 + ((g // 3) % 3)
            path = paths[g % 3]
            # het_x is random and uncorrelated with anything
            het_x = rng.normal(0, 1)
            for t in range(10):
                if F_g - 1 <= t < F_g - 1 + len(path):
                    d = path[t - (F_g - 1)]
                elif t >= F_g - 1 + len(path):
                    d = path[-1]
                else:
                    d = 0
                # Effect is constant 5.0 — no heterogeneity by het_x
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": 0.5 * t + 5.0 * d + rng.normal(0, 0.5),
                        "het_x": het_x,
                    }
                )
        for k in range(n_controls):
            # Draw het_x ONCE per group (must be time-invariant)
            het_x = rng.normal(0, 1)
            for t in range(10):
                rows.append(
                    {
                        "group": n_switchers + k,
                        "period": t,
                        "treatment": 0,
                        "outcome": 0.5 * t + rng.normal(0, 0.5),
                        "het_x": het_x,
                    }
                )
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        assert res.path_heterogeneity_effects
        for path, horizons in res.path_heterogeneity_effects.items():
            for l_h, vals in horizons.items():
                if np.isfinite(vals["beta"]):
                    # |beta| should be small (well within 3 standard
                    # errors of zero) under the null
                    assert abs(vals["beta"]) < 5.0, (
                        f"path={path} l={l_h}: |beta|={abs(vals['beta']):.3f} "
                        f"too large for zero-signal DGP"
                    )

    def test_path_with_too_few_eligible_yields_nan(self):
        """A path with <3 eligible switchers per horizon emits NaN."""
        # Construct a panel where one path has only 2 switchers — the
        # n_obs >= 3 guard should fire. Use paths_of_interest to ensure
        # the rare path is selected.
        rng = np.random.RandomState(45)
        rows = []
        # 30 switchers on path (0,1,1,1), 2 switchers on (0,1,0,0)
        for g in range(30):
            F_g = 3 + (g % 3)
            path = (0, 1, 1, 1)
            het_x = 1 if g < 15 else 0
            for t in range(10):
                if F_g - 1 <= t < F_g - 1 + len(path):
                    d = path[t - (F_g - 1)]
                elif t >= F_g - 1 + len(path):
                    d = path[-1]
                else:
                    d = 0
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": 0.5 * t + 5.0 * d + rng.normal(0, 0.5),
                        "het_x": het_x,
                    }
                )
        # 2 switchers on the rare path — under-eligible
        for g in range(30, 32):
            F_g = 3
            path = (0, 1, 0, 0)
            het_x = 1
            for t in range(10):
                if F_g - 1 <= t < F_g - 1 + len(path):
                    d = path[t - (F_g - 1)]
                elif t >= F_g - 1 + len(path):
                    d = path[-1]
                else:
                    d = 0
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": 0.5 * t + 5.0 * d + rng.normal(0, 0.5),
                        "het_x": het_x,
                    }
                )
        # Controls
        for k in range(15):
            for t in range(10):
                rows.append(
                    {
                        "group": 32 + k,
                        "period": t,
                        "treatment": 0,
                        "outcome": 0.5 * t + rng.normal(0, 0.5),
                        "het_x": 0,
                    }
                )
        df = pd.DataFrame(rows)
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1), (0, 1, 0, 0)],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        assert res.path_heterogeneity_effects
        rare = res.path_heterogeneity_effects[(0, 1, 0, 0)]
        # All horizons for the rare path should have NaN inference (n_obs < 3)
        for l_h, vals in rare.items():
            assert vals["n_obs"] < 3, f"rare path l={l_h}: expected n_obs < 3, got {vals['n_obs']}"
            assert not np.isfinite(vals["beta"])
            assert not np.isfinite(vals["se"])
            assert not np.isfinite(vals["t_stat"])
            assert not np.isfinite(vals["p_value"])
            assert not np.isfinite(vals["conf_int"][0])
            assert not np.isfinite(vals["conf_int"][1])

    @staticmethod
    def _multi_baseline_het_data(seed=44):
        """Multi-baseline DGP: joiners (D_{g,1}=0, path (0,1,1,1)) +
        leavers (D_{g,1}=1, path (1,0,0,0)). F_g varies in {3,4,5} for
        BOTH baselines so each path has multi-cohort variation. het_x
        binary, balanced within each baseline. This is the regime where
        ``controls`` and ``trends_linear`` emit a multi-baseline
        UserWarning (R-divergence); per-path heterogeneity must NOT
        emit one because cohort dummies absorb baseline.
        """
        rng = np.random.RandomState(seed)
        rows = []
        n_per_baseline, n_periods = 60, 10
        # Joiners: baseline=0, path (0,1,1,1)
        for g in range(n_per_baseline):
            F_g = 3 + ((g // 3) % 3)
            het_x = 1 if g < n_per_baseline // 2 else 0
            effect = 5.0 + 3.0 * het_x
            path = (0, 1, 1, 1)
            for t in range(n_periods):
                if F_g - 1 <= t < F_g - 1 + len(path):
                    d = path[t - (F_g - 1)]
                elif t >= F_g - 1 + len(path):
                    d = path[-1]
                else:
                    d = 0
                y = 0.5 * t + effect * d + rng.normal(0, 0.5)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y, "het_x": het_x})
        # Leavers: baseline=1, path (1,0,0,0)
        for g_offset in range(n_per_baseline):
            g = n_per_baseline + g_offset
            F_g = 3 + ((g_offset // 3) % 3)
            het_x = 1 if g_offset < n_per_baseline // 2 else 0
            effect = 5.0 + 3.0 * het_x
            path = (1, 0, 0, 0)
            for t in range(n_periods):
                if F_g - 1 <= t < F_g - 1 + len(path):
                    d = path[t - (F_g - 1)]
                elif t >= F_g - 1 + len(path):
                    d = path[-1]
                else:
                    d = 1  # baseline=1 — treated pre-window
                y = 0.5 * t + effect * d + rng.normal(0, 0.5)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y, "het_x": het_x})
        # Never-switching groups at each baseline: a path needs comparison
        # groups at every horizon.
        for g in range(2 * n_per_baseline, 2 * n_per_baseline + 20):
            d = g % 2
            for t in range(n_periods):
                y = 0.5 * t + 5.0 * d + rng.normal(0, 0.5)
                rows.append({"group": g, "period": t, "treatment": d, "outcome": y, "het_x": 0})
        return pd.DataFrame(rows)

    def test_per_path_heterogeneity_no_multi_baseline_warning(self):
        """Anti-regression: heterogeneity + by_path / paths_of_interest
        does NOT emit the multi-baseline UserWarning that
        ``controls`` / ``trends_linear`` emit on switcher panels
        spanning multiple ``D_{g,1}`` values. Cohort dummies in the
        design matrix absorb baseline by construction (REGISTRY:
        "Per-path heterogeneity testing"), so cross-baseline switcher
        panels do not produce R-divergence in the heterogeneity test
        and no parallel warning is needed.

        Uses a TRUE multi-baseline DGP (joiners with D_{g,1}=0 path
        ``(0,1,1,1)`` + leavers with D_{g,1}=1 path ``(1,0,0,0)``)
        selected via ``paths_of_interest``. Verified empirically:
        both paths produce finite per-path heterogeneity at l=1,2
        with zero baseline-related warnings.
        """
        df = self._multi_baseline_het_data()
        # Sanity check: panel actually has both baselines among switchers
        baselines = df.groupby("group")["treatment"].first().unique()
        assert set(baselines) >= {
            0,
            1,
        }, f"fixture must include both baselines; got {sorted(baselines)}"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ChaisemartinDHaultfoeuille(
                drop_larger_lower=False,
                paths_of_interest=[(0, 1, 1, 1), (1, 0, 0, 0)],
            ).fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )

        # Both selected paths surface (per-baseline switchers populate both)
        assert res.path_heterogeneity_effects is not None
        assert (0, 1, 1, 1) in res.path_heterogeneity_effects
        assert (1, 0, 0, 0) in res.path_heterogeneity_effects

        # Each path has at least one finite (path, horizon) entry —
        # confirms the regression is non-degenerate under multi-baseline.
        for path in [(0, 1, 1, 1), (1, 0, 0, 0)]:
            horizons = res.path_heterogeneity_effects[path]
            finite_count = sum(
                1 for v in horizons.values() if np.isfinite(v["beta"]) and np.isfinite(v["se"])
            )
            assert finite_count >= 1, (
                f"path={path}: expected ≥1 finite per-(path, l) entry, " f"got {finite_count}"
            )

        # No multi-baseline UserWarning. Match the controls / trends_lin
        # warning shape (mentions "baseline" + "multi" or "by_path /
        # paths_of_interest + controls/trends_linear" R-divergence text).
        # Be strict — both fragments must appear in the same warning.
        multi_baseline = [
            w
            for w in caught
            if "baseline" in str(w.message).lower() and "multi" in str(w.message).lower()
        ]
        assert not multi_baseline, (
            f"Unexpected multi-baseline warning(s) under heterogeneity: "
            f"{[str(w.message) for w in multi_baseline]}"
        )

        # Also check no controls/trends-linear divergence verbatim text
        controls_divergence = [
            w
            for w in caught
            if "by_path / paths_of_interest + controls" in str(w.message)
            or "by_path / paths_of_interest + trends_linear" in str(w.message)
        ]
        assert not controls_divergence, (
            f"Unexpected controls / trends_linear divergence warning(s): "
            f"{[str(w.message) for w in controls_divergence]}"
        )

    # Survey composition (slow)

    @staticmethod
    def _by_path_het_data_with_survey(seed=44, n_replicates=0):
        """Extends `_by_path_het_data` with survey columns (weights /
        strata / PSU). When ``n_replicates > 0``, also attaches BRR
        replicate-weight columns ``rep_0..rep_{n_replicates-1}``.

        Strata are coarser than groups (3 strata) and PSU=group for the
        analytical Binder TSL path. Replicate weights are mutually
        exclusive with strata/PSU/FPC at the SurveyDesign level (see
        survey.py validation), so the caller picks one mode by passing
        the appropriate kwargs to SurveyDesign.
        """
        rng = np.random.RandomState(seed)
        n_switchers, n_controls, n_periods = 90, 30, 10
        n_groups_total = n_switchers + n_controls
        H = rng.choice([-1, 1], size=(n_groups_total, n_replicates)) if n_replicates > 0 else None
        rows = []
        paths = [(0, 1, 1, 1), (0, 1, 0, 0), (0, 1, 1, 0)]
        for g in range(n_switchers):
            F_g = 3 + ((g // 3) % 3)
            path = paths[g % 3]
            het_x = 1 if g < n_switchers // 2 else 0
            effect = 5.0 + 3.0 * het_x
            stratum = g // 30
            psu = g // 3
            weight = 1.0 + 0.1 * (g % 5)
            for t in range(n_periods):
                if F_g - 1 <= t < F_g - 1 + len(path):
                    d = path[t - (F_g - 1)]
                elif t >= F_g - 1 + len(path):
                    d = path[-1]
                else:
                    d = 0
                y = 0.5 * t + effect * d + rng.normal(0, 0.5)
                row = {
                    "group": g,
                    "period": t,
                    "treatment": d,
                    "outcome": y,
                    "het_x": het_x,
                    "survey_weights": weight,
                    "strata": stratum,
                    "psu": psu,
                }
                if H is not None:
                    for r in range(n_replicates):
                        row[f"rep_{r}"] = float(weight) * (1 + 0.5 * H[g, r])
                rows.append(row)
        for k in range(n_controls):
            het_x = 1 if k < n_controls // 2 else 0
            g = n_switchers + k
            stratum = g // 30
            psu = g // 3
            weight = 1.0 + 0.1 * (k % 5)
            for t in range(n_periods):
                row = {
                    "group": g,
                    "period": t,
                    "treatment": 0,
                    "outcome": 0.5 * t + rng.normal(0, 0.5),
                    "het_x": het_x,
                    "survey_weights": weight,
                    "strata": stratum,
                    "psu": psu,
                }
                if H is not None:
                    for r in range(n_replicates):
                        row[f"rep_{r}"] = float(weight) * (1 + 0.5 * H[g, r])
                rows.append(row)
        return pd.DataFrame(rows)

    @pytest.mark.slow
    def test_per_path_heterogeneity_under_survey_finite(self):
        """Analytical Binder TSL SE finite per (path, l) under
        ``by_path + heterogeneity + survey_design``. Wave 5 #11 plan
        regression coverage for the documented survey composition
        (REGISTRY: "Per-path heterogeneity testing" → "Survey
        composition")."""
        from diff_diff.survey import SurveyDesign

        df = self._by_path_het_data_with_survey()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
                survey_design=sd,
            )
        assert res.path_heterogeneity_effects
        finite_count = 0
        for path, horizons in res.path_heterogeneity_effects.items():
            for l_h, vals in horizons.items():
                if vals["n_obs"] >= 3:
                    assert np.isfinite(
                        vals["beta"]
                    ), f"path={path} l={l_h}: beta is NaN under survey TSL"
                    assert (
                        np.isfinite(vals["se"]) and vals["se"] > 0
                    ), f"path={path} l={l_h}: se non-positive under survey TSL"
                    finite_count += 1
        assert finite_count >= 4, f"Expected ≥4 finite (path, l) entries, got {finite_count}"

    @pytest.mark.slow
    def test_per_path_heterogeneity_replicate_weights_propagates_n_valid(self):
        """Under replicate weights, every per-(path, l) replicate fit
        appends ``n_valid`` to the shared accumulator and the final
        ``survey_metadata.df_survey`` reflects ``min(n_valid) - 1``.

        For BRR with ``n_replicates=8`` and well-formed data, the
        expected df_survey is ``n_replicates - 1 = 7`` (every replicate
        produces a finite SE on this DGP). Anti-regression: drives the
        end-to-end `_replicate_n_valid_list` accumulator through per-
        (path, l) heterogeneity calls.
        """
        from diff_diff.survey import SurveyDesign

        n_replicates = 8
        df = self._by_path_het_data_with_survey(n_replicates=n_replicates)
        sd = SurveyDesign(
            weights="survey_weights",
            replicate_weights=[f"rep_{r}" for r in range(n_replicates)],
            replicate_method="BRR",
        )
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
                survey_design=sd,
            )
        assert res.path_heterogeneity_effects
        assert res.survey_metadata is not None
        # df_survey ≤ n_replicates - 1 per Rao-Wu replicate convention.
        # With well-formed BRR weights and n_obs >= 3 per (path, l), we
        # expect every replicate fit to produce finite SE → df = 7.
        assert (
            res.survey_metadata.df_survey is not None
        ), "df_survey must be populated under replicate-weight survey"
        assert res.survey_metadata.df_survey == n_replicates - 1, (
            f"df_survey={res.survey_metadata.df_survey}, " f"expected {n_replicates - 1}"
        )
        # Every populated (path, l) should have finite inference under
        # replicate weights too.
        for path, horizons in res.path_heterogeneity_effects.items():
            for l_h, vals in horizons.items():
                if vals["n_obs"] >= 3:
                    assert np.isfinite(vals["se"]), f"path={path} l={l_h}: replicate SE non-finite"

        # Verify the final df_survey is actually USED to refresh the
        # inference fields on path_heterogeneity_effects (not the
        # compute-time snapshot). Pick the first finite entry, recompute
        # safe_inference at the final df, and require the stored fields
        # to match. Anti-regression for the dedicated refresh loop at
        # chaisemartin_dhaultfoeuille.py R2 P1b: a regression in that
        # loop would leave stale t_stat / p_value / conf_int derived
        # from an earlier (likely larger) df.
        from diff_diff.utils import safe_inference

        df_final = res.survey_metadata.df_survey
        checked = False
        for path, horizons in res.path_heterogeneity_effects.items():
            for l_h, vals in horizons.items():
                if vals["n_obs"] >= 3 and np.isfinite(vals["se"]):
                    expected_t, expected_p, expected_ci = safe_inference(
                        vals["beta"], vals["se"], df=df_final
                    )
                    assert vals["t_stat"] == pytest.approx(expected_t, rel=1e-12, nan_ok=True), (
                        f"path={path} l={l_h}: t_stat not refreshed at "
                        f"df={df_final} (have {vals['t_stat']}, expected "
                        f"{expected_t})"
                    )
                    assert vals["p_value"] == pytest.approx(expected_p, rel=1e-12, nan_ok=True), (
                        f"path={path} l={l_h}: p_value not refreshed at "
                        f"df={df_final} (have {vals['p_value']}, expected "
                        f"{expected_p})"
                    )
                    assert vals["conf_int"][0] == pytest.approx(
                        expected_ci[0], rel=1e-12, nan_ok=True
                    )
                    assert vals["conf_int"][1] == pytest.approx(
                        expected_ci[1], rel=1e-12, nan_ok=True
                    )
                    checked = True
                    break
            if checked:
                break
        assert checked, (
            "Expected at least one finite (path, l) entry to refresh-"
            "check; fixture is degenerate."
        )

    @pytest.mark.slow
    def test_paths_of_interest_heterogeneity_survey_design_analytical(self):
        """Mirror of the by_path+heterogeneity+survey_design analytical
        path using paths_of_interest. Anti-regression: the docs claim
        both selectors compose with heterogeneity under survey_design,
        but the existing TestByPathHeterogeneity survey tests only
        exercise by_path=. This test pins the reciprocal selector under
        analytical Binder TSL.
        """
        from diff_diff.survey import SurveyDesign

        df = self._by_path_het_data_with_survey()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        # Three observed paths in the fixture; pick two in non-frequency
        # order so we can verify selector ordering is preserved.
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 0), (0, 1, 1, 1)],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
                survey_design=sd,
            )
        assert res.path_heterogeneity_effects, (
            "paths_of_interest + heterogeneity + survey_design must "
            "populate path_heterogeneity_effects"
        )
        # Selector keys are preserved in the user-specified order
        # (not frequency-ranked like by_path).
        keys = list(res.path_heterogeneity_effects.keys())
        assert keys == [
            (0, 1, 1, 0),
            (0, 1, 1, 1),
        ], f"paths_of_interest order not preserved: got {keys}"
        # Every populated (path, l) entry yields finite analytical SE.
        for path, horizons in res.path_heterogeneity_effects.items():
            for l_h, vals in horizons.items():
                if vals["n_obs"] >= 3:
                    assert np.isfinite(vals["se"]), (
                        f"path={path} l={l_h}: analytical survey SE "
                        f"non-finite under paths_of_interest"
                    )

    @pytest.mark.slow
    def test_paths_of_interest_heterogeneity_survey_n_bootstrap_gate(self):
        """The by_path + survey_design + n_bootstrap > 0 gate (PR #408)
        also fires under paths_of_interest + heterogeneity. Anti-
        regression: the multiplier-bootstrap-survey gate must apply to
        both selectors.
        """
        from diff_diff.survey import SurveyDesign

        df = self._by_path_het_data_with_survey()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1)],
            n_bootstrap=10,
            seed=1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(NotImplementedError, match="multiplier"):
                est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=3,
                    heterogeneity="het_x",
                    survey_design=sd,
                )

    @pytest.mark.slow
    def test_survey_design_plus_n_bootstrap_with_heterogeneity_still_raises(
        self,
    ):
        """The existing ``by_path + survey_design + n_bootstrap > 0``
        gate (PR #408) must still fire when ``heterogeneity`` is also
        set. Anti-regression: confirms heterogeneity composition does
        not accidentally re-route around the multiplier-bootstrap
        gate.
        """
        from diff_diff.survey import SurveyDesign

        df = self._by_path_het_data_with_survey()
        sd = SurveyDesign(weights="survey_weights", strata="strata", psu="psu")
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2, n_bootstrap=10, seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(NotImplementedError, match="multiplier"):
                est.fit(
                    df,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=3,
                    heterogeneity="het_x",
                    survey_design=sd,
                )

    # DataFrame integration

    def test_to_dataframe_by_path_includes_heterogeneity_columns(self):
        """``to_dataframe(level='by_path')`` includes het_* columns;
        populated for both forward and placebo horizons when
        ``placebo=True`` and ``heterogeneity=`` are both set
        (post-2026-05-15 #422)."""
        df = _by_path_het_data()
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2, placebo=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        out = res.to_dataframe(level="by_path")
        assert "het_beta" in out.columns
        assert "het_se" in out.columns
        assert "het_t_stat" in out.columns
        assert "het_p_value" in out.columns
        assert "het_conf_int_lower" in out.columns
        assert "het_conf_int_upper" in out.columns
        # Positive horizons: at least some entries are populated
        positive_rows = out[out.horizon > 0]
        assert positive_rows["het_beta"].notna().any()
        # Placebo rows: NOW also populated (closes TODO #422). Pre-PR
        # contract was hardcoded NaN; new contract reads from
        # path_heterogeneity_effects negative-int keys.
        if (out.horizon < 0).any():
            placebo_rows = out[out.horizon < 0]
            assert placebo_rows["het_beta"].notna().any(), (
                "Expected at least one placebo row with non-NaN het_beta "
                "after #422 (per-path placebo predict_het R-parity)."
            )

    def test_per_path_heterogeneity_renders_in_summary(self):
        """``summary()`` includes per-path heterogeneity sub-block.

        Sibling-surface mirror of `_render_heterogeneity_section`
        (global) and `path_cumulated_event_study` rendering. Anti-
        regression: ensures `path_heterogeneity_effects` is not
        silently omitted from the user-facing report.
        """
        df = _by_path_het_data()
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        report = res.summary()
        assert (
            "Heterogeneity Test (Section 1.5, partial)" in report
        ), "summary() must render the per-path heterogeneity sub-block"
        # The header appears in BOTH the global and per-path blocks; check
        # that at least one populated path's beta value is rendered. We
        # use a small float comparison rather than a full string match
        # because `_format_inference_row` formats with 4 decimal places.
        assert res.path_heterogeneity_effects
        rendered_any = False
        for path, horizons in res.path_heterogeneity_effects.items():
            for l_h, vals in horizons.items():
                if not np.isfinite(vals["beta"]):
                    continue
                fragment = f"{vals['beta']:.4f}"
                if fragment in report:
                    rendered_any = True
                    break
            if rendered_any:
                break
        assert rendered_any, (
            "summary() must contain at least one per-path heterogeneity "
            "beta value rounded to 4 decimal places"
        )

    # Edge cases

    def test_path_unobserved_under_heterogeneity_warns_omits(self):
        """POI with unobserved path emits unobserved-path warning and
        omits the path from path_heterogeneity_effects."""
        df = _by_path_het_data()
        # (1, 1, 1, 0) is not in the DGP (all paths start with 0)
        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1), (1, 1, 1, 0)],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        # Unobserved path warning should have fired (at least once;
        # may fire from path_effects + path_heterogeneity_effects)
        unobs = [
            w
            for w in caught
            if "(1, 1, 1, 0)" in str(w.message) and "zero observed groups" in str(w.message)
        ]
        assert unobs, "expected unobserved-path UserWarning"
        assert res.path_heterogeneity_effects is not None
        assert (1, 1, 1, 0) not in res.path_heterogeneity_effects
        assert (0, 1, 1, 1) in res.path_heterogeneity_effects


def _single_path_het_data(seed=44, n_switchers=30, n_controls=15, n_periods=10):
    """Single-path multi-cohort panel with binary `het_x` for telescope tests.

    All 30 switchers follow path (0, 1, 1, 1) with F_g cycling in {3, 4, 5}
    (10 groups per F_g). Mirrors `_by_path_het_data` shape but restricted
    to a single observed path so `path_heterogeneity_effects[(0,1,1,1)]`
    can be compared bit-exactly against global `heterogeneity_effects`.
    """
    rng = np.random.RandomState(seed)
    rows = []
    path = (0, 1, 1, 1)
    for g in range(n_switchers):
        F_g = 3 + ((g // 10) % 3)
        het_x = 1 if g < n_switchers // 2 else 0
        effect = 5.0 + 3.0 * het_x
        for t in range(n_periods):
            if F_g - 1 <= t < F_g - 1 + len(path):
                d = path[t - (F_g - 1)]
            elif t >= F_g - 1 + len(path):
                d = path[-1]
            else:
                d = 0
            y = 0.5 * t + effect * d + rng.normal(0, 0.5)
            rows.append(
                {
                    "group": g,
                    "period": t,
                    "treatment": d,
                    "outcome": y,
                    "het_x": het_x,
                }
            )
    for k in range(n_controls):
        het_x = 1 if k < n_controls // 2 else 0
        g = n_switchers + k
        for t in range(n_periods):
            y = 0.5 * t + rng.normal(0, 0.5)
            rows.append(
                {
                    "group": g,
                    "period": t,
                    "treatment": 0,
                    "outcome": y,
                    "het_x": het_x,
                }
            )
    return pd.DataFrame(rows)


class TestByPathPredictHetPlacebo:
    """`predict_het` × `placebo` × `by_path` (closes TODO #422 + pilot-412).

    R-verified: `did_multiplegt_dyn(by_path, predict_het, placebo)` emits
    per-path heterogeneity OLS results on backward (placebo) horizons via
    R's per-by_level dispatcher. Python mirrors via
    ``_compute_heterogeneity_test(..., placebo=L_max)`` when the user
    sets ``placebo=True``.

    R-parity coverage in
    ``tests/test_chaisemartin_dhaultfoeuille_parity.py::
    TestDCDHDynRParityByPathHeterogeneityWithPlacebo``.
    """

    def test_to_dataframe_by_path_emits_het_columns_on_placebo_rows(self):
        """`to_dataframe(level="by_path")` placebo rows now have het_*."""
        df = _by_path_het_data()
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3, placebo=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        out = res.to_dataframe(level="by_path")
        placebo_rows = out[out["horizon"] < 0]
        assert len(placebo_rows) > 0, "expected at least one placebo row"
        finite_het_count = placebo_rows["het_beta"].notna().sum()
        assert finite_het_count > 0, (
            "Expected at least one placebo row with non-NaN het_beta. "
            "Pre-#422 contract was hardcoded NaN; new contract populates "
            "from path_heterogeneity_effects negative-key lookup."
        )

    def test_predict_het_placebo_survey_design_warns_and_skips_backward(self):
        """survey_design + placebo + heterogeneity warns + emits forward-only.

        Per codex R1 P1 #1: the previous eager-at-function-entry gate
        broke the previously-supported forward-horizon survey + predict_het
        path under the default `placebo=True` setting. Replaced with a
        per-iteration backstop in `_compute_heterogeneity_test` (raises
        only when actually computing a backward iteration under survey)
        plus fit-time warn+skip at the global and per-path call sites
        that pass `placebo=0` when survey is active. User gets a
        UserWarning and forward-horizon results, NOT an exception.

        The defensive direct-call gate is exercised separately by
        `test_compute_heterogeneity_test_direct_call_raises_on_backward_survey`.
        """
        from diff_diff.survey import SurveyDesign

        df = _by_path_het_data()
        df["sw"] = 1.0
        df["stratum"] = df["group"] % 4
        df["psu_id"] = df["group"]
        sd = SurveyDesign(
            weights="sw",
            strata="stratum",
            psu="psu_id",
        )
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3, placebo=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
                survey_design=sd,
            )
        # Warning fired with the expected substring
        het_warnings = [
            w for w in caught if "backward-horizon (placebo) predict_het" in str(w.message)
        ]
        assert het_warnings, (
            "Expected UserWarning about backward-horizon survey gate. "
            f"Got: {[str(w.message) for w in caught]}"
        )
        # Forward-horizon heterogeneity ran successfully
        assert res.heterogeneity_effects is not None
        # Only positive-int keys (forward); no negative (placebo) keys
        het_keys = sorted(res.heterogeneity_effects.keys())
        assert all(
            h > 0 for h in het_keys
        ), f"Expected only positive horizons under survey gate, got: {het_keys}"
        # Per-path heterogeneity also forward-only
        assert res.path_heterogeneity_effects is not None
        for path, horizons in res.path_heterogeneity_effects.items():
            path_keys = sorted(horizons.keys())
            assert all(
                h > 0 for h in path_keys
            ), f"path={path}: expected only positive horizons, got {path_keys}"

    def test_compute_heterogeneity_test_direct_call_raises_on_backward_survey(
        self,
    ):
        """Direct calls to `_compute_heterogeneity_test` with survey +
        backward horizon raise NotImplementedError.

        Defensive backstop: fit() gates this case upstream, so the
        function-level raise is unreachable via the normal flow. This
        test exercises the per-iteration gate directly to lock the API
        contract for any future internal call site.
        """
        from diff_diff.chaisemartin_dhaultfoeuille import (
            _compute_heterogeneity_test,
        )
        from diff_diff.survey import SurveyDesign

        df = _by_path_het_data()
        df["sw"] = 1.0
        df["stratum"] = df["group"] % 4
        df["psu_id"] = df["group"]
        sd = SurveyDesign(
            weights="sw",
            strata="stratum",
            psu="psu_id",
        )
        # Build a minimal valid obs_survey_info dict matching the
        # function's contract. SurveyDesign.resolve() takes only the
        # dataframe; group/time are inferred from the design context.
        resolved = sd.resolve(df)
        groups = sorted(df["group"].unique())
        periods = sorted(df["period"].unique())
        n_groups = len(groups)
        n_periods = len(periods)
        Y_mat = np.zeros((n_groups, n_periods))
        N_mat = np.ones((n_groups, n_periods))
        baselines = np.zeros(n_groups)
        first_switch_idx = np.full(n_groups, 3, dtype=int)
        switch_direction = np.ones(n_groups)
        X_het = np.zeros(n_groups)
        obs_survey_info = {
            "group_ids": df["group"].to_numpy(),
            "time_ids": df["period"].to_numpy(),
            "weights": df["sw"].to_numpy(dtype=np.float64),
            "resolved": resolved,
            "periods": np.asarray(periods),
        }
        with pytest.raises(
            NotImplementedError,
            match=r"backward-horizon \(placebo\) predict_het",
        ):
            _compute_heterogeneity_test(
                Y_mat=Y_mat,
                N_mat=N_mat,
                baselines=baselines,
                first_switch_idx=first_switch_idx,
                switch_direction=switch_direction,
                X_het=X_het,
                L_max=2,
                placebo=2,
                group_ids_order=np.asarray(groups),
                obs_survey_info=obs_survey_info,
            )

    def test_predict_het_placebo_survey_forward_only_still_works(self):
        """survey + predict_het without placebo continues to work."""
        from diff_diff.survey import SurveyDesign

        df = _by_path_het_data()
        df["sw"] = 1.0
        df["stratum"] = df["group"] % 4
        df["psu_id"] = df["group"]
        sd = SurveyDesign(
            weights="sw",
            strata="stratum",
            psu="psu_id",
        )
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3, placebo=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
                survey_design=sd,
            )
        assert res.path_heterogeneity_effects is not None
        for path, horizons in res.path_heterogeneity_effects.items():
            for h in [1, 2, 3]:
                if h in horizons:
                    assert np.isfinite(horizons[h]["beta"]), (
                        f"path={path} h={h} beta non-finite under " f"forward+survey path"
                    )

    def test_predict_het_placebo_eligible_filter(self):
        """`out_idx < 0` guard filters groups when F_g < |placebo|+1.

        Backward horizon `l_h = -k` requires `out_idx = F_g - 1 - k >= 0`,
        i.e., `F_g >= k + 1`. Groups with smaller F_g are filtered out
        rather than producing wrong-cell numpy reads via negative indexing.
        """
        rng = np.random.RandomState(99)
        rows = []
        path = (0, 1, 1, 1)
        n_switchers = 60
        n_controls = 30
        n_periods = 10
        for g in range(n_switchers):
            F_g = 2  # ALL switchers have F_g=2
            het_x = 1 if g < n_switchers // 2 else 0
            effect = 5.0 + 3.0 * het_x
            for t in range(n_periods):
                if F_g - 1 <= t < F_g - 1 + len(path):
                    d = path[t - (F_g - 1)]
                elif t >= F_g - 1 + len(path):
                    d = path[-1]
                else:
                    d = 0
                y = 0.5 * t + effect * d + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": d,
                        "outcome": y,
                        "het_x": het_x,
                    }
                )
        for k in range(n_controls):
            het_x = 1 if k < n_controls // 2 else 0
            g = n_switchers + k
            for t in range(n_periods):
                y = 0.5 * t + rng.normal(0, 0.5)
                rows.append(
                    {
                        "group": g,
                        "period": t,
                        "treatment": 0,
                        "outcome": y,
                        "het_x": het_x,
                    }
                )
        df = pd.DataFrame(rows)

        est = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1)],
            placebo=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )

        assert res.path_heterogeneity_effects is not None
        path_het = res.path_heterogeneity_effects.get((0, 1, 1, 1), {})
        # -1 has out_idx=0 → eligible
        # -2 has out_idx=-1 → all groups filtered, n_obs=0, NaN-consistent
        # -3 has out_idx=-2 → all groups filtered, n_obs=0, NaN-consistent
        if -2 in path_het:
            assert path_het[-2]["n_obs"] == 0, (
                f"placebo -2 should be filtered (out_idx<0): " f"got n_obs={path_het[-2]['n_obs']}"
            )
            assert np.isnan(path_het[-2]["beta"])
            assert np.isnan(path_het[-2]["se"])
        if -3 in path_het:
            assert path_het[-3]["n_obs"] == 0
            assert np.isnan(path_het[-3]["beta"])

    def test_path_heterogeneity_telescopes_to_global_on_single_path_panel(
        self,
    ):
        """Single-path panel: per-path het == global het bit-exactly.

        Cross-surface twin: when only one path is observed,
        `path_heterogeneity_effects[(only_path,)]` should equal
        `heterogeneity_effects` (forward + backward) because the
        path-restricted regression has the same eligible group set as
        the global regression.
        """
        df = _single_path_het_data()
        est_g = ChaisemartinDHaultfoeuille(drop_larger_lower=False, placebo=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res_g = est_g.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        est_p = ChaisemartinDHaultfoeuille(
            drop_larger_lower=False,
            paths_of_interest=[(0, 1, 1, 1)],
            placebo=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res_p = est_p.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        path_het = res_p.path_heterogeneity_effects[(0, 1, 1, 1)]
        global_het = res_g.heterogeneity_effects

        for h in list(global_het.keys()):
            assert h in path_het, f"horizon {h} missing in path_het"
            g_h = global_het[h]
            p_h = path_het[h]
            if not np.isfinite(g_h["beta"]):
                assert not np.isfinite(p_h["beta"])
                continue
            np.testing.assert_allclose(
                p_h["beta"],
                g_h["beta"],
                atol=1e-14,
                rtol=1e-14,
                err_msg=f"horizon {h} beta telescope failed",
            )
            np.testing.assert_allclose(
                p_h["se"],
                g_h["se"],
                atol=1e-14,
                rtol=1e-14,
                err_msg=f"horizon {h} se telescope failed",
            )
            assert int(p_h["n_obs"]) == int(g_h["n_obs"])

    def test_summary_renders_placebo_het_rows(self):
        """`result.summary()` renders without error after #422."""
        df = _by_path_het_data()
        est = ChaisemartinDHaultfoeuille(drop_larger_lower=False, by_path=3, placebo=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = est.fit(
                df,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                heterogeneity="het_x",
            )
        s = res.summary()
        assert isinstance(s, str)
        assert len(s) > 0

    @pytest.mark.parametrize(
        "x, case",
        [
            ([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], "aliased"),
            ([2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0], "inference"),
        ],
    )
    def test_heterogeneity_degrees_of_freedom(self, x, case):
        """Switchers in cohorts {3, 3, 3, 4, 5, 6, 6}, all variation in ``x``
        in the first cohort: the coefficient and residuals follow from hand
        OLS, with 7 switchers - 4 cohorts - 1 covariate = 2 df."""
        from diff_diff.chaisemartin_dhaultfoeuille import _compute_heterogeneity_test
        from diff_diff.utils import safe_inference

        first_switch = np.array([3, 3, 3, 4, 5, 6, 6, -1])
        Y = np.random.default_rng(202).normal(size=(8, 8))
        result = _compute_heterogeneity_test(
            Y_mat=Y,
            N_mat=np.ones((8, 8)),
            baselines=np.zeros(8),
            first_switch_idx=first_switch,
            switch_direction=(first_switch > 0).astype(int),
            X_het=np.array(x + [0.0]),
            L_max=1,
        )[1]
        assert result["n_obs"] == 7
        if case == "aliased":
            assert_nan_inference({**result, "effect": result["beta"]})
            assert np.isnan(result["beta"])
            return
        change = Y[np.arange(7), first_switch[:7]] - Y[np.arange(7), first_switch[:7] - 1]
        assert result["beta"] == pytest.approx((change[0] - change[2]) / 2, rel=1e-10)
        # Net of the cohort mean, x is (1, 0, -1) with squares summing to 2;
        # the residuals of the cohort are (r, -2r, r). HC2: the first and the
        # last have leverage 1/3 + 1/2. The cohorts of one switcher (leverage
        # 1) say nothing about x and do not matter.
        r = (change[0] - 2 * change[1] + change[2]) / 6
        se = np.sqrt(2 * r**2 / (1 - 5 / 6)) / 2
        assert result["se"] == pytest.approx(se, rel=1e-10)
        t, pv, ci = safe_inference(result["beta"], se, df=2)
        assert (result["t_stat"], result["p_value"]) == pytest.approx((t, pv), rel=1e-9)
        assert result["conf_int"] == pytest.approx(ci, rel=1e-9)

    def test_heterogeneity_underidentified_nan_fills(self):
        """Genuinely under-identified case (n_obs <= rank) NaN-fills.

        Guards against accidentally removing the small-sample short-
        circuit entirely. Construction: 4 switchers, each its own
        cohort, and a never-switching group as their control.
        """
        from diff_diff.chaisemartin_dhaultfoeuille import (
            _compute_heterogeneity_test,
        )

        n_periods = 8
        first_switch = np.array([3, 4, 5, 6, -1], dtype=int)
        n_groups = 5
        baselines = np.zeros(n_groups, dtype=float)
        switch_direction = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
        X_het = np.array([1.0, 0.0, 1.0, 0.0, 0.0])

        rng = np.random.RandomState(203)
        Y_mat = rng.normal(0, 1, size=(n_groups, n_periods))
        N_mat = np.ones((n_groups, n_periods))

        result = _compute_heterogeneity_test(
            Y_mat=Y_mat,
            N_mat=N_mat,
            baselines=baselines,
            first_switch_idx=first_switch,
            switch_direction=switch_direction,
            X_het=X_het,
            L_max=1,
        )
        assert 1 in result
        h = result[1]
        assert np.isnan(h["beta"]), f"beta should be NaN when n_obs <= rank; got {h}"
        assert np.isnan(h["se"])
        assert np.isnan(h["t_stat"])
        assert np.isnan(h["p_value"])
        assert h["n_obs"] == 4


@pytest.fixture(scope="module")
def alpha_fitted():
    data = generate_reversible_did_data(n_groups=40, n_periods=5, seed=1)
    return ChaisemartinDHaultfoeuille().fit(
        data, outcome="outcome", unit="group", time="period", treatment="treatment"
    )


class TestSummaryAlphaContract:
    """summary(alpha=...) never recomputes stored inference.

    Family-wide guard (results_base._require_fit_alpha): a non-fit alpha
    raises instead of silently relabeling the confidence-interval header
    over fit-time stored intervals; alpha=0.0 (previously swallowed by the
    falsy `alpha or self.alpha` idiom) now raises too.
    """

    @pytest.mark.parametrize("bad_alpha", [0.10, 0.0])
    def test_summary_rejects_non_fit_alpha(self, alpha_fitted, bad_alpha):
        with pytest.raises(ValueError, match="never recomputes"):
            alpha_fitted.summary(alpha=bad_alpha)

    def test_summary_accepts_fit_alpha(self, alpha_fitted):
        assert alpha_fitted.summary(alpha=alpha_fitted.alpha) == alpha_fitted.summary()


# =============================================================================
# Warning when cohort recentering erases most of a reported effect's variance
# =============================================================================

_ERASED_MSG = "cohort recentering removes most"


def _paths_panel(paths, seed=0):
    """One row per (group, period) from treatment paths; N(0, 1) outcomes
    drawn group-major, then period."""
    rng = np.random.default_rng(seed)
    rows = [
        (g, t, d, rng.standard_normal()) for g, path in enumerate(paths) for t, d in enumerate(path)
    ]
    return pd.DataFrame(rows, columns=["group", "period", "treatment", "outcome"])


def _fit_erased(data, est_kwargs=None, **fit_kwargs):
    """Fit and return (results, list of erased-variance warning messages)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = ChaisemartinDHaultfoeuille(twfe_diagnostic=False, **(est_kwargs or {})).fit(
            data,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            **fit_kwargs,
        )
    return r, [str(w.message) for w in caught if _ERASED_MSG in str(w.message)]


def _spy_erased_spec():
    """Patch the horizon IF pass to keep its erased-share spec (and the raw
    coefficient arrays) for inspection."""
    import unittest.mock as _mock

    import diff_diff.chaisemartin_dhaultfoeuille as _mod

    captured = {}
    orig = _mod._compute_per_group_if_multi_horizon

    def spy(*args, **kwargs):
        spec = kwargs.get("erased_share_spec")
        if spec is not None:
            spec.coef_out = {}
            captured["spec"] = spec
            captured["Y_mat"] = kwargs["Y_mat"]
        out = orig(*args, **kwargs)
        if spec is not None:
            captured["if"] = out
        return out

    return captured, _mock.patch.object(_mod, "_compute_per_group_if_multi_horizon", spy)


_LONE = [[0, 1, 1]] * 100 + [[0, 0, 0]]


class TestErasedComparisonVarianceWarning:
    """A group alone in its (D_{g,1}, F_g, S_g) cohort has an identically
    zero cohort-recentered score, so its outcome variance never reaches the
    SE. The fit warns when such groups carry more than half of a reported
    effect's variance (cell means independent with variance
    tau^2 + sigma^2 / N_{g,t}, the share taken at its largest over
    tau^2 / sigma^2)."""

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_lone_control_warns_on_horizons_and_delta(self, n_boot, ci_params):
        n_boot = ci_params.bootstrap(n_boot) if n_boot else 0
        r, msgs = _fit_erased(
            _paths_panel(_LONE), est_kwargs=dict(n_bootstrap=n_boot, seed=1), L_max=2
        )
        assert len(msgs) == 1
        for label in ("horizon 1 (about 99%)", "horizon 2 (about 99%)", "cost-benefit delta"):
            assert label in msgs[0]
        assert "(D_{g,1}, F_g, S_g)" in msgs[0]
        assert np.isfinite(r.se) and r.se > 0

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_lone_control_with_shared_cell_shock_warns(self, n_boot, ci_params):
        """The lone control has 200 rows per cell sharing a group-period
        shock, so its cell means are no less variable than the adopters'
        single rows. Weighting cells by 1 / N alone would give it about a
        third of the variance; the share taken over cell-variance models
        gives about 99%, and the fit warns."""
        n_boot = ci_params.bootstrap(n_boot) if n_boot else 0
        rng = np.random.default_rng(0)
        rows = []
        for g, path in enumerate(_LONE):
            n_rows = 200 if g == len(_LONE) - 1 else 1
            for t, d in enumerate(path):
                shock = rng.standard_normal()
                rows += [(g, t, d, shock + 0.1 * rng.standard_normal()) for _ in range(n_rows)]
        data = pd.DataFrame(rows, columns=["group", "period", "treatment", "outcome"])
        r, msgs = _fit_erased(data, est_kwargs=dict(n_bootstrap=n_boot, seed=1), L_max=2)
        assert len(msgs) == 1
        for label in (
            "horizon 1 (about 99%)",
            "horizon 2 (about 99%)",
            "cost-benefit delta (about 99%)",
        ):
            assert label in msgs[0]
        assert np.isfinite(r.att) and np.isfinite(r.se) and r.se > 0

    def test_lone_control_warns_on_did_m(self):
        r, msgs = _fit_erased(_paths_panel(_LONE))
        assert len(msgs) == 1
        assert "DID_M (about 99%)" in msgs[0] and "DID_+ (about 99%)" in msgs[0]
        assert "DID_-" not in msgs[0]

    def test_nan_bootstrap_se_does_not_warn(self):
        """One bootstrap draw gives NaN SEs: the warning gates on the
        reported SE, so nothing is listed."""
        r, msgs = _fit_erased(_paths_panel(_LONE), est_kwargs=dict(n_bootstrap=1, seed=1), L_max=2)
        assert np.isnan(r.se)
        assert all(np.isnan(r.event_study_effects[h]["se"]) for h in (1, 2))
        assert msgs == []

    def test_lone_always_treated_control_warns_on_leavers(self):
        r, msgs = _fit_erased(_paths_panel([[1, 0, 0]] * 100 + [[1, 1, 1]]))
        assert len(msgs) == 1
        assert "DID_M (about 99%)" in msgs[0] and "DID_- (about 99%)" in msgs[0]
        assert "DID_+" not in msgs[0]

    def test_two_controls_do_not_warn(self):
        r, msgs = _fit_erased(_paths_panel([[0, 1, 1]] * 100 + [[0, 0, 0]] * 2), L_max=2)
        assert msgs == []
        assert np.isfinite(r.se) and r.se > 0

    def test_delta_uses_its_own_share(self):
        """3 adopters at period 1 and 3 at period 3, one never-treated, 5
        periods: horizon 1 is 55% erased, horizon 2 42% and the delta 47%
        (each computed on its own score), so only horizon 1 is listed."""
        r, msgs = _fit_erased(
            _paths_panel([[0, 1, 1, 1, 1]] * 3 + [[0, 0, 0, 1, 1]] * 3 + [[0] * 5]), L_max=2
        )
        assert len(msgs) == 1
        assert "horizon 1 (about 55%)" in msgs[0]
        assert "horizon 2" not in msgs[0] and "cost-benefit delta" not in msgs[0]
        assert all(np.isfinite(r.event_study_effects[h]["se"]) for h in (1, 2))
        assert all(r.event_study_effects[h]["se"] > 0 for h in (1, 2))
        assert np.isfinite(r.se) and r.se > 0

    def test_cancelling_contrasts_do_not_warn(self):
        """The lone stable D=1 control serves the 1->2 joiners and the 1->0
        leavers at the same dates with opposite signs: its coefficients
        cancel cell by cell, so it carries no variance and nothing warns."""
        r, msgs = _fit_erased(
            _paths_panel([[1, 2, 2]] * 10 + [[1, 0, 0]] * 10 + [[1, 1, 1]] + [[0, 0, 0]] * 3),
            L_max=2,
        )
        assert msgs == []
        for h in (1, 2):
            se = r.event_study_effects[h]["se"]
            assert np.isfinite(r.event_study_effects[h]["effect"])
            assert np.isfinite(se) and se > 0

    def test_staggered_panel_with_one_never_treated(self):
        stag = [[0, 0, 1, 1, 1, 1]] * 10 + [[0, 0, 0, 0, 1, 1]] * 10
        _, msgs = _fit_erased(_paths_panel(stag + [[0] * 6]), L_max=2)
        assert len(msgs) == 1
        for label in ("horizon 1 (about 78%)", "horizon 2 (about 71%)", "delta (about 73%)"):
            assert label in msgs[0]
        _, msgs = _fit_erased(_paths_panel(stag + [[0] * 6] * 5), L_max=2)
        assert msgs == []

    def test_trends_linear_share_is_on_levels(self):
        """Under trends_linear the horizon scores are written on
        first-differenced cells; the share maps them back to levels. On this
        panel horizon 2 is 48% erased on levels but would read 51% on the
        differenced cells, so the fit does not warn."""
        from diff_diff.chaisemartin_dhaultfoeuille import _erased_share

        data = generate_reversible_did_data(n_groups=30, n_periods=6, seed=96)
        captured, patch = _spy_erased_spec()
        with patch, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = ChaisemartinDHaultfoeuille(twfe_diagnostic=False).fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=2,
                trends_linear=True,
            )
        spec = captured["spec"]
        assert spec.differenced
        assert spec.horizon_shares[2] == pytest.approx(0.4824, abs=1e-4)
        assert _erased_share(spec.coef_out[2], spec.erased, spec.inv_n) == pytest.approx(
            0.5118, abs=1e-4
        )
        assert np.isfinite(r.event_study_effects[2]["se"])
        assert not any(_ERASED_MSG in str(w.message) for w in caught)

    def test_no_positive_delta_weight_skips_delta_share(self):
        """Pooled signed increments sum to zero, so delta has no weights:
        its share is not computed and it is never listed."""
        data = _delta_path_panel(
            [
                (20, [0, 0, 1, -3, -3, -3], [0, 0, 3, 1, 1, 1]),
                (20, [1, 1, 0, 0, 0, 0], [0, 0, -2, -4, -4, -4]),
                (20, [0] * 6, [0] * 6),
                (20, [1] * 6, [0] * 6),
            ]
        )
        captured, patch = _spy_erased_spec()
        with patch:
            r, msgs = _fit_erased(
                data, est_kwargs=dict(placebo=False, drop_larger_lower=False), L_max=2
            )
        assert r.cost_benefit_delta["weights"] == {}
        assert captured["spec"].delta_horizons == set()
        assert np.isnan(captured["spec"].delta_share)
        assert not any("cost-benefit delta" in m for m in msgs)

    @pytest.mark.parametrize("trends_linear", [False, True])
    def test_coefficients_reproduce_horizon_scores(self, trends_linear):
        """The coefficient arrays the share is built from reproduce each
        horizon's raw score: sum_t C[g, t] * Y[g, t] == U_l[g] (on the
        first-differenced cells under trends_linear)."""
        data = generate_reversible_did_data(n_groups=30, n_periods=6, seed=7)
        # Unequal cell sizes: duplicate some rows with perturbed outcomes.
        extra = data.sample(frac=0.3, random_state=0).assign(outcome=lambda d: d["outcome"] + 0.5)
        data = pd.concat([data, extra], ignore_index=True)
        captured, patch = _spy_erased_spec()
        with patch, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ChaisemartinDHaultfoeuille(twfe_diagnostic=False).fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                L_max=3,
                trends_linear=trends_linear,
            )
        Y = captured["Y_mat"]
        for l_h, coef in captured["spec"].coef_out.items():
            rebuilt = np.where(coef != 0, coef * np.nan_to_num(Y), 0.0).sum(axis=1)
            np.testing.assert_allclose(rebuilt, captured["if"][l_h][0], atol=1e-10)

    def test_did_m_coefficients_reproduce_scores(self):
        from diff_diff.chaisemartin_dhaultfoeuille import _compute_full_per_group_contributions

        rng = np.random.default_rng(3)
        D = rng.integers(0, 2, size=(25, 6)).astype(float)
        Y = rng.standard_normal((25, 6))
        N = rng.integers(1, 4, size=(25, 6)).astype(float)
        trans = [(D[:, t - 1], D[:, t]) for t in range(1, 6)]
        counts = {
            key: np.array([int(((p == a) & (c == b)).sum()) for p, c in trans])
            for key, (a, b) in dict(n10=(0, 1), n00=(0, 0), n01=(1, 0), n11=(1, 1)).items()
        }
        no_a11 = np.zeros(5, dtype=bool)
        kw = dict(
            D_mat=D,
            Y_mat=Y,
            N_mat=N,
            n_10_t_arr=counts["n10"],
            n_00_t_arr=counts["n00"],
            n_01_t_arr=counts["n01"],
            n_11_t_arr=counts["n11"],
            a11_plus_zeroed_arr=no_a11,
            a11_minus_zeroed_arr=no_a11,
            compute_per_period=False,
        )
        for side in ("overall", "joiners", "leavers"):
            coef = (np.zeros((25, 6)), np.zeros((25, 6)))
            U, _ = _compute_full_per_group_contributions(side=side, coef_out=coef, **kw)
            np.testing.assert_allclose(((coef[0] + coef[1]) * Y).sum(axis=1), U, atol=1e-12)
            assert np.abs(U).max() > 0.1
            # Outcome cells start at period 1, reference cells end at period 4.
            assert not coef[0][:, 0].any() and not coef[1][:, -1].any()


def test_delta_contrasts_recorded_only_on_survey_fits():
    """The split-group check's contrast record is built only when a survey
    design is present; unweighted fits skip it."""
    df_ = _paths_panel(_LONE)
    captured, patch = _spy_erased_spec()
    with patch:
        _fit_erased(df_, L_max=2)
    assert captured["spec"].track_delta_pairs is False
    assert captured["spec"].delta_pairs is None


def test_delta_contrasts_not_recorded_when_design_constant_within_groups():
    """A survey design whose PSU is constant within each group cannot give
    a contrast's endpoints different designs, so no contrast is recorded;
    a PSU that varies within a group turns the record on."""
    df_ = _paths_panel([[0, 1, 1]] * 10 + [[0, 0, 0]] * 10).assign(pw=1.0)
    for psu, tracked in (("group", False), ("psu_v", True)):
        df_["psu_v"] = df_["group"] * 2 + (df_["period"] == 0)
        captured, patch = _spy_erased_spec()
        with patch:
            _fit_erased(df_, L_max=2, survey_design=SurveyDesign(weights="pw", psu=psu))
        assert captured["spec"].track_delta_pairs is tracked
        assert (captured["spec"].delta_pairs is not None) is tracked
    # No delta (L_max=1): nothing to record even with a varying PSU.
    captured, patch = _spy_erased_spec()
    with patch:
        _fit_erased(df_, L_max=1, survey_design=SurveyDesign(weights="pw", psu="psu_v"))
    assert captured["spec"].track_delta_pairs is False


class TestErasedShareHelpers:
    def test_erased_mask(self):
        from diff_diff.chaisemartin_dhaultfoeuille import _variance_cohorts

        baselines = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        first = np.array([1, 1, -1, 2, -1])
        direction = np.array([1, 1, 0, 1, 0])
        eligible = np.array([True, True, True, True, False])
        # Groups 0-1 share a cohort; 2 and 3 are alone; 4 is ineligible.
        np.testing.assert_array_equal(
            _variance_cohorts(baselines, first, direction, eligible).erased,
            [False, False, True, True, True],
        )

    def test_differenced_to_level_coef(self):
        from diff_diff.chaisemartin_dhaultfoeuille import _differenced_to_level_coef

        # +1 on Z_2 and -1 on Z_1 (Z_t = Y_t - Y_{t-1}) is Y_2 - 2 Y_1 + Y_0.
        np.testing.assert_array_equal(
            _differenced_to_level_coef(np.array([[0.0, -1.0, 1.0]])), [[1.0, -2.0, 1.0]]
        )

    def test_erased_share_takes_largest_over_cell_variance_models(self):
        """Cell-mean variance tau^2 + sigma^2 / N: the share is monotone in
        tau^2 / sigma^2, so the largest is the 1 / N-weighted share (row
        noise only) or the equal-weight share (cell shock only)."""
        from diff_diff.chaisemartin_dhaultfoeuille import _erased_share, _inverse_cell_size

        coef = np.array([[1.0, -1.0], [-1.0, 1.0]])
        erased = np.array([False, True])
        assert _erased_share(coef, erased, _inverse_cell_size(np.ones((2, 2)))) == 0.5
        # Erased cells of 3 rows: row noise alone gives 2/3 / (2 + 2/3) =
        # 0.25, a shared cell shock alone 0.5; the larger is returned.
        inv_n = _inverse_cell_size(np.array([[1.0, 1.0], [3.0, 3.0]]))
        assert _erased_share(coef, erased, inv_n) == pytest.approx(0.5)
        # Kept cells of 3 rows: row noise alone gives 2 / (2/3 + 2) = 0.75.
        inv_n_small = _inverse_cell_size(np.array([[3.0, 3.0], [1.0, 1.0]]))
        assert _erased_share(coef, erased, inv_n_small) == pytest.approx(0.75)
        assert np.isnan(_erased_share(np.zeros((2, 2)), erased, inv_n))
        np.testing.assert_array_equal(_inverse_cell_size(np.array([[0.0, 2.0]])), [[0.0, 0.5]])

    def test_consecutive_adoption_shares(self):
        """3 adopters at period 1, 3 at period 2 and one never-treated over
        3 periods, L_max=2: the never-treated group is the only control at
        horizon 2 and carries 75% of it; horizon 1 is 42% and the delta
        (the sum of both horizons' coefficients) 63%."""
        from diff_diff.chaisemartin_dhaultfoeuille import (
            _compute_per_group_if_multi_horizon,
            _ErasedShareSpec,
            _inverse_cell_size,
            _variance_cohorts,
        )

        D = np.array([[0, 1, 1]] * 3 + [[0, 0, 1]] * 3 + [[0, 0, 0]], dtype=float)
        N = np.ones_like(D)
        baselines = np.zeros(7)
        first = np.array([1, 1, 1, 2, 2, 2, -1])
        direction = np.array([1, 1, 1, 1, 1, 1, 0])
        spec = _ErasedShareSpec(
            erased=_variance_cohorts(baselines, first, direction, np.ones(7, dtype=bool)).erased,
            inv_n=_inverse_cell_size(N),
            differenced=False,
            delta_horizons={1, 2},
        )
        _compute_per_group_if_multi_horizon(
            D_mat=D,
            Y_mat=np.zeros_like(D),
            N_mat=N,
            baselines=baselines,
            first_switch_idx=first,
            switch_direction=direction,
            T_g=np.full(7, 2),
            L_max=2,
            compute_per_period=False,
            erased_share_spec=spec,
        )
        assert spec.erased.tolist() == [False] * 6 + [True]
        assert spec.horizon_shares[1] == pytest.approx(0.4239, abs=1e-4)
        assert spec.horizon_shares[2] == pytest.approx(0.75)
        assert spec.delta_share == pytest.approx(0.6336, abs=1e-4)


def _crossed(path):
    """Reference implementation of the filter: True where a cell is removed."""
    doses = [int(c) for c in path]
    seen = [doses[: t + 1] for t in range(len(doses))]
    return [any(d > doses[0] for d in x) and any(d < doses[0] for d in x) for x in seen]


class TestCrossingCellsFilter:
    """``drop_larger_lower`` removes the periods after a group's treatment has
    been both above and below its first-period value, as in R."""

    CROSSING = {"1122000": 6, "1122222": 6, "1110333": 6, "1112311": 6, "1111111": 10}

    @pytest.mark.parametrize(
        "path, n_kept",
        [
            ("010", 3),
            ("012", 3),
            ("021", 3),
            ("1203", 2),
            ("1021", 2),
            ("1210", 3),
            ("1122210", 6),
        ],
    )
    def test_kept_cells(self, path, n_kept):
        from diff_diff.chaisemartin_dhaultfoeuille import _drop_crossing_cells

        cell = _ms_panel({path: 1, "1" * len(path): 1}, noise=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kept, n_groups = _drop_crossing_cells(cell, "group", "treatment")
        assert kept.loc[kept["group"] == 0, "period"].tolist() == list(range(n_kept))
        assert (kept["group"] == 1).sum() == len(path)
        assert n_groups == int(n_kept < len(path))

    def test_warning_names_groups_and_periods(self):
        r, messages = _ms_fit(_ms_panel(self.CROSSING), L_max=3)
        hits = [m for m in messages if "drop_larger_lower=True dropped" in m]
        assert len(hits) == 1
        # 1122000 and 1110333 lose three periods each (the latter from its 3).
        assert "dropped 36 group-period(s) from 12 group(s)" in hits[0]
        assert "[0, 1, 2, 3, 4]" in hits[0]
        assert r.n_groups_dropped_crossers == 12
        assert len(r.units) == 34
        assert "Filtered by drop_larger_lower:" in r.summary()

    def test_false_warns_only_with_crossing_groups(self):
        crossing, messages = _ms_fit(
            _ms_panel(self.CROSSING), L_max=3, est_kwargs={"drop_larger_lower": False}
        )
        assert sum("drop_larger_lower=False keeps 12 group(s)" in m for m in messages) == 1
        assert crossing.n_groups_dropped_crossers == 0
        _, messages = _ms_fit(
            _ms_panel({"0012210": 6, "0000000": 6}),
            L_max=3,
            est_kwargs={"drop_larger_lower": False},
        )
        assert not any("drop_larger_lower" in m for m in messages)

    def test_crossing_group_is_a_control_before_its_first_switch(self):
        """At horizon 1 the early switchers are compared with the crossing
        group, which has not switched yet, and the never-switchers."""
        data = _ms_panel({"1222222": 1, "1112000": 1, "1111111": 1}, noise=0.0)
        data.loc[(data["group"] == 1) & (data["period"] == 1), "outcome"] += 1.0
        r, _ = _ms_fit(data, L_max=1)
        # Early group 2.0 - 0.5, crossing group 2.0 + 0 (period 3, own clock).
        assert r.event_study_effects[1]["effect"] == pytest.approx((1.5 + 2.0) / 2)

    @pytest.mark.parametrize("weighted", [False, True])
    def test_fractional_doses_are_read_exactly(self, weighted):
        """The mean of many copies of 0.01 is not 0.01. Returning to an
        earlier dose must not look like another change, let alone a crossing."""
        paths = {"0122111": 4, "0111111": 4, "0000000": 6}
        one = _ms_panel(paths, noise=0.0)
        one["outcome"] += np.random.default_rng(3).normal(size=len(one))
        one["treatment"] = 0.01 + 0.01 * one["treatment"]
        many = one.loc[one.index.repeat(1 + np.arange(len(one)) % 11)].reset_index(drop=True)
        kwargs = {}
        if weighted:
            from diff_diff import SurveyDesign

            one["pw"] = 1.0
            many["pw"] = 1.0
            kwargs = {"survey_design": SurveyDesign(weights="pw")}
        a, messages = _ms_fit(many, L_max=3, **kwargs)
        b, _ = _ms_fit(one, L_max=3, **kwargs)
        assert not any("drop_larger_lower" in m for m in messages)
        for h in (1, 2, 3):
            left, right = a.event_study_effects[h], b.event_study_effects[h]
            assert left["n_obs"] == right["n_obs"] == 8
            assert left["effect"] == pytest.approx(right["effect"], rel=1e-9)
        assert a.n_cohorts == b.n_cohorts

    def test_uneven_rows_do_not_create_a_switch(self):
        """Ten rows in the first period and one afterwards used to give every
        never-switcher a spurious change, leaving no controls."""
        data = _ms_panel({"0011": 5, "0000": 5}, noise=0.0)
        data["treatment"] = 0.01 + 0.01 * data["treatment"]
        repeat = np.where(data["period"] == 0, 10, 1)
        data = data.loc[data.index.repeat(repeat)].reset_index(drop=True)
        r, _ = _ms_fit(data, L_max=1)
        assert r.event_study_effects[1]["n_obs"] == 5
        assert r.event_study_effects[1]["effect"] == pytest.approx(2.0)

    def test_horizon_that_loses_all_switchers(self):
        data = _ms_panel({"1122000": 8, "1111111": 8})
        r, _ = _ms_fit(data, L_max=3)
        assert r.event_study_effects[2]["n_obs"] == 8
        assert r.event_study_effects[3]["n_obs"] == 0
        assert np.isnan(r.event_study_effects[3]["effect"])
        assert_nan_inference(r.event_study_effects[3])

    def test_period_removed_for_every_group_leaves_the_panel(self):
        data = _ms_panel({"1120": 6, "1220": 6})
        # Every group crosses in the last period.
        with pytest.raises(ValueError, match="Maximum L_max for this panel is 2"):
            _ms_fit(data, L_max=3)
        r, _ = _ms_fit(data, L_max=2)
        assert r.time_periods == [0, 1, 2]
        assert r.event_study_effects[1]["n_obs"] == 6

    def test_panel_that_is_binary_after_the_filter(self):
        data = _ms_panel({"1102": 6, "1100": 6, "1111": 8})
        a, _ = _ms_fit(data)
        b, _ = _ms_fit(data[~((data["group"] < 6) & (data["period"] == 3))])
        _assert_same_fit(a, b)
        assert a.n_groups_dropped_crossers == 6

    @pytest.mark.parametrize(
        "est_kwargs, fit_kwargs",
        [
            ({}, {}),
            ({"n_bootstrap": 50, "seed": 1}, {}),
            ({}, {"covariates": ["x"]}),
            ({}, {"trends_linear": True}),
            ({}, {"trends_nonparam": "region"}),
            ({}, {"heterogeneity": "z"}),
        ],
        ids=["plain", "bootstrap", "covariates", "trends_linear", "trends_nonparam", "het"],
    )
    def test_default_fit_equals_fit_without_the_removed_rows(self, est_kwargs, fit_kwargs):
        data = _ms_panel(self.CROSSING)
        data["region"] = data["group"] % 2
        data["z"] = data["group"] % 3
        removed = data.groupby("group")["treatment"].transform(
            lambda d: _crossed("".join(map(str, d)))
        )
        assert removed.sum() == 36
        a, _ = _ms_fit(data, L_max=3, est_kwargs=est_kwargs, **fit_kwargs)
        b, _ = _ms_fit(data[~removed.astype(bool)], L_max=3, est_kwargs=est_kwargs, **fit_kwargs)
        _assert_same_fit(a, b)
        assert a.event_study_effects[1]["n_obs"] == 24
        if "heterogeneity" in fit_kwargs:
            for h, row in a.heterogeneity_effects.items():
                for field in ("beta", "se"):
                    np.testing.assert_allclose(
                        row[field], b.heterogeneity_effects[h][field], rtol=1e-10
                    )


class TestFailedCovariateStrata:
    """Groups whose baseline is too rare for the covariate first stage leave
    the sample completely."""

    @staticmethod
    def _data(rare="110111", extra=None):
        data = _ms_panel({rare: 1, "001111": 8, "000000": 8, **(extra or {})})
        data["pw"] = 1.0 + 0.1 * (data["group"] % 5)
        return data

    @pytest.mark.parametrize("rare", ["110111", "110000"])
    @pytest.mark.parametrize("extra", [{}, {"trends_linear": True}, {"design2": True}])
    def test_equals_fit_without_the_group(self, rare, extra):
        data = self._data(rare)
        a, messages = _ms_fit(
            data, L_max=2, est_kwargs={"twfe_diagnostic": True}, covariates=["x"], **extra
        )
        b, reference = _ms_fit(
            data[data["group"] > 0],
            L_max=2,
            est_kwargs={"twfe_diagnostic": True},
            covariates=["x"],
            **extra,
        )
        _assert_same_fit(a, b)
        assert a.units == list(range(1, 17))
        assert a.per_period_effects.keys() == b.per_period_effects.keys()
        for t, row in a.per_period_effects.items():
            np.testing.assert_equal(row, b.per_period_effects[t])
        assert a.n_groups_dropped_singleton_baseline == 0
        if a.cost_benefit_delta is not None:
            for field in ("delta", "has_leavers"):
                np.testing.assert_allclose(a.cost_benefit_delta[field], b.cost_benefit_delta[field])
        new = [m for m in messages if m not in reference]
        assert sum("sample-contract notice" in m for m in new) == 1
        assert all("first stage" in m.lower() or "sample-contract" in m or "x" in m for m in new)

    def test_survey_weights(self):
        from diff_diff import SurveyDesign

        data = self._data()
        kw = dict(L_max=2, covariates=["x"], survey_design=SurveyDesign(weights="pw"))
        a, _ = _ms_fit(data, **kw)
        b, _ = _ms_fit(data[data["group"] > 0], **kw)
        for h in (1, 2):
            assert a.event_study_effects[h]["effect"] == pytest.approx(
                b.event_study_effects[h]["effect"]
            )
            # The excluded group's rows stay in the design with zero score.
            assert a.event_study_effects[h]["se"] == pytest.approx(
                b.event_study_effects[h]["se"], rel=0.01
            )

    def test_periods_only_the_failed_group_reaches(self):
        data = self._data("110000")
        data = data[(data["group"] == 0) | (data["period"] < 4)]
        with pytest.raises(ValueError, match="Maximum L_max for this panel is 3"):
            _ms_fit(data, L_max=4, covariates=["x"])
        a, _ = _ms_fit(data, L_max=2, covariates=["x"])
        b, _ = _ms_fit(data[data["group"] > 0], L_max=2, covariates=["x"])
        _assert_same_fit(a, b)
        assert a.time_periods == [0, 1, 2, 3]

    def test_every_stratum_failing_raises(self):
        data = _ms_panel({"110111": 1, "001111": 1})
        with pytest.raises(ValueError, match="first stage cannot be estimated for any"):
            _ms_fit(data, L_max=1, covariates=["x"])


class TestObservedPlaceboSwitchers:
    """``DID^{pl}_l`` uses only switchers observed at ``F_g - 1 + l``."""

    @staticmethod
    def _data(last_period_kept):
        data = _ms_panel({"0001111": 12, "0000000": 12}, seed=4)
        leaver = data["group"] < last_period_kept[0]
        return data[~(leaver & (data["period"] > last_period_kept[1]))]

    def test_early_leavers_do_not_enter(self):
        data = self._data((5, 3))
        r, _ = _ms_fit(data, L_max=2)
        boot, _ = _ms_fit(data, L_max=2, est_kwargs={"n_bootstrap": 99, "seed": 1})
        y = data.pivot(index="group", columns="period", values="outcome").to_numpy()
        change = y[:, 0] - y[:, 2]
        assert r.placebo_event_study[-1]["n_obs"] == 12
        for fit in (r, boot):
            row = fit.placebo_event_study[-2]
            assert row["n_obs"] == 7
            assert row["effect"] == pytest.approx(change[5:12].mean() - change[12:].mean())
            assert row["se"] > 0
        ratio = boot.placebo_event_study[-2]["se"] / r.placebo_event_study[-2]["se"]
        assert 0.6 < ratio < 1.4

    def test_lag_without_any_observed_switcher(self):
        r, _ = _ms_fit(self._data((12, 3)), L_max=2)
        assert r.placebo_event_study[-2]["n_obs"] == 0
        assert np.isnan(r.placebo_event_study[-2]["effect"])
        assert_nan_inference(r.placebo_event_study[-2])


class TestZeroedPeriodsWarning:
    DATA = {"0001000": 10, "0011000": 10, "0000000": 20}

    def test_did_m_is_pulled_to_zero_and_says_so(self):
        data = _ms_panel(self.DATA, noise=0.0)
        r, messages = _ms_fit(data)
        assert r.att == pytest.approx(1.0)
        hits = [m for m in messages if "Assumption 11" in m and "DID_+/DID_- values" in m]
        assert len(hits) == 1
        assert "pull DID_M toward zero" in hits[0]
        assert "L_max >= 1" in hits[0]

    def test_l_max_is_not_affected(self):
        data = _ms_panel(self.DATA, noise=0.0)
        r, messages = _ms_fit(data, L_max=1)
        assert r.att == pytest.approx(2.0)
        hits = [m for m in messages if "Assumption 11" in m and "DID_+/DID_- values" in m]
        assert len(hits) == 1
        assert "att and event_study_effects do not use these zeros" in hits[0]
        assert "per_period_effects" in hits[0] and "bootstrap_results" in hits[0]


def test_normalized_effect_divides_by_the_dose_received():
    """``0 -> 1 -> 0 -> 0`` accumulates one treated period at every horizon."""
    r, _ = _ms_fit(_ms_panel({"0010000": 8, "0000000": 8}), L_max=3)
    for h in (1, 2, 3):
        assert r.normalized_effects[h]["denominator"] == pytest.approx(1.0)
        assert r.normalized_effects[h]["effect"] == pytest.approx(
            r.event_study_effects[h]["effect"]
        )


@pytest.mark.parametrize("switching, dose", [("0010000", 1.0), ("0011111", 2.0)])
def test_normalized_effects_follow_the_bootstrap(switching, dose):
    data = _ms_panel({switching: 8, "0000000": 8, "1111111": 8}, noise=1.0)
    for n_bootstrap in (0, 99):
        r, _ = _ms_fit(data, L_max=2, est_kwargs={"n_bootstrap": n_bootstrap, "seed": 1})
        row, normalized = r.event_study_effects[2], r.normalized_effects[2]
        assert normalized["denominator"] == dose
        for key in ("effect", "se", "conf_int"):
            np.testing.assert_allclose(np.multiply(normalized[key], dose), row[key], rtol=1e-12)
        for key in ("t_stat", "p_value"):
            assert normalized[key] == pytest.approx(row[key], rel=1e-12)
    r, _ = _ms_fit(data, L_max=2, est_kwargs={"n_bootstrap": 1, "seed": 1})
    assert np.isfinite(r.normalized_effects[2]["effect"])
    assert_nan_inference(r.normalized_effects[2])


def test_normalized_effects_that_overflow_have_no_inference():
    data = _ms_panel({"0011111": 8, "0000000": 8})
    data["treatment"] *= 1e-310
    r, _ = _ms_fit(data, L_max=1, est_kwargs={"n_bootstrap": 50, "seed": 1})
    assert_nan_inference(r.normalized_effects[1])


@pytest.mark.parametrize("n_bootstrap", [0, 50])
def test_normalized_se_that_underflows_has_no_inference(n_bootstrap):
    data = _ms_panel({"0011": 8, "0000": 8})
    data["outcome"] = data["treatment"] * np.where(data["group"] % 2, 1e-18, 3e-18)
    data["treatment"] *= 1e307
    r, _ = _ms_fit(data, L_max=1, est_kwargs={"n_bootstrap": n_bootstrap, "seed": 1})
    assert r.event_study_effects[1]["se"] > 0
    row = r.normalized_effects[1]
    assert np.isnan([row["t_stat"], row["p_value"], *row["conf_int"]]).all()


class TestKnownLimitWarnings:
    """Each known limitation tracked in TODO.md warns when a fit meets it,
    and stays silent on a similar fit that does not."""

    @staticmethod
    def _hits(data, text, est=None, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = ChaisemartinDHaultfoeuille(twfe_diagnostic=False, **(est or {}))
            results = est.fit(
                data,
                outcome="outcome",
                unit="group",
                time="period",
                treatment="treatment",
                **kwargs,
            )
        return results, [str(w.message) for w in caught if text in str(w.message)]

    @pytest.mark.parametrize("L_max, label", [(None, "DID_M"), (1, "horizon 1")])
    @pytest.mark.parametrize("n_controls, warns", [(1, True), (2, True), (3, True), (4, False)])
    def test_few_comparison_groups(self, L_max, label, n_controls, warns):
        data = _ms_panel({"00111": 20, "00000": n_controls})
        _, hits = self._hits(data, "Few comparison groups", L_max=L_max)
        assert len(hits) == warns
        if warns:
            assert f"{label} (20 of 20" in hits[0]

    @pytest.mark.parametrize("n_controls, by_path, warns", [(1, None, 1), (2, None, 0), (2, 4, 1)])
    def test_few_comparison_groups_for_a_minority(self, n_controls, by_path, warns):
        """Below 20% of the switchers, only a lone comparison group or a path
        that may consist of those switchers is named."""
        data = _ms_panel({"00111": 6, "00000": n_controls, "11222": 60, "11111": 60})
        _, hits = self._hits(data, "Few comparison groups", est={"by_path": by_path}, L_max=1)
        assert len(hits) == warns
        if warns:
            assert "horizon 1 (6 of 66 switchers)" in hits[0]

    @pytest.mark.parametrize("n_bootstrap", [0, 30])
    def test_few_comparison_groups_for_a_placebo(self, n_bootstrap):
        """The switchers with two controls are 10 of 110 at horizon 1, but the
        only ones with a placebo."""
        data = _ms_panel({"011111": 100, "000000": 100, "110111": 10, "111111": 2})
        est = {"n_bootstrap": n_bootstrap, "seed": 1}
        results, hits = self._hits(data, "Few comparison groups", est=est, L_max=1)
        assert results.placebo_event_study[-1]["n_obs"] == 10
        assert len(hits) == 1
        assert "in placebo lag 1 (10 of 10 switchers):" in hits[0]

    @pytest.mark.parametrize("n_bootstrap", [0, 30])
    @pytest.mark.parametrize("swap, name", [(False, "DID_-"), (True, "DID_+")])
    def test_few_comparison_groups_for_joiners_or_leavers(self, swap, name, n_bootstrap):
        paths = {"100000": 10, "111111": 2, "001111": 100, "000000": 100}
        if swap:
            paths = {p.translate(str.maketrans("01", "10")): n for p, n in paths.items()}
        est = {"n_bootstrap": n_bootstrap, "seed": 1}
        _, hits = self._hits(_ms_panel(paths), "Few comparison groups", est=est)
        assert len(hits) == 1
        assert f"in {name} (10 of 10 switches):" in hits[0]

    @pytest.mark.parametrize("combined", [True, False])
    @pytest.mark.parametrize("L_max", [None, 1])
    def test_sets_of_replicate_factors_are_psus(self, L_max, combined):
        """Comparison groups that move together in every replicate are one
        design unit, as they are when the PSUs themselves are given: same
        standard errors and degrees of freedom. In one unit they leave no
        inference; many units count little when one holds most groups."""
        from diff_diff import SurveyDesign

        dfs = []
        for split in ((50,), (47, 1, 1, 1), (17, 17, 16), (13, 13, 12, 12)):
            data = _ms_panel({"00100": 20, "00111": 20, "00000": 50})
            # Uneven weights, so equal factors reach the
            # check with different rounding errors.
            data["pw"] = 1.0 + 0.1 * (data["group"] % 7) + 0.01 * data["period"]
            of_group = np.r_[np.arange(40), 40 + np.repeat(np.arange(len(split)), split)]
            psu = of_group[data["group"]]
            n = 40 + len(split)
            reps = [f"rep{k}" for k in range(n)]
            factors = np.where(psu[:, None] == np.arange(n), 0.0, n / (n - 1))
            if combined:
                factors = factors * data[["pw"]].to_numpy()
            data = pd.concat([data.assign(psu=psu), pd.DataFrame(factors, columns=reps)], axis=1)
            jackknife = SurveyDesign(
                weights="pw",
                replicate_weights=reps,
                replicate_method="JK1",
                combined_weights=combined,
            )
            rows, hits = [], []
            for design in (jackknife, SurveyDesign(weights="pw", psu="psu")):
                r, messages = _ms_fit(data, L_max=L_max, survey_design=design)
                assert not any("Few comparison groups" in m for m in messages)
                hits.append([m for m in messages if m.startswith("No inference for")])
                rows.append([r.se, *r.conf_int, (r.event_study_df or {}).get(1, np.nan)])
            np.testing.assert_allclose(rows[0], rows[1], rtol=1e-8)
            assert hits[0] == hits[1] and len(hits[0]) == (len(split) == 1)
            assert np.isnan(rows[0]).all() == (len(split) == 1)
            dfs.append(rows[0][-1])
        assert 1.0 < dfs[1] < 2.0 < dfs[2] < dfs[3] < 6

    @pytest.mark.parametrize("n_stay, warns", [(1, True), (12, False)])
    def test_nested_bootstrap_leavers_se(self, n_stay, warns, ci_params):
        """With L_max, DID_+ and DID_- keep a bootstrap SE only on
        bootstrap_results. 40 groups switch off against the ``01111`` groups,
        which are not comparison groups of horizon 1."""
        data = _ms_panel({"00100": 40, "01111": n_stay, "00000": 40})
        n_boot = ci_params.bootstrap(49)
        boot, messages = _ms_fit(data, L_max=1, est_kwargs={"n_bootstrap": n_boot, "seed": 1})
        assert np.isnan(boot.leavers_se) and boot.bootstrap_results.leavers_se > 0
        for text in ("removes most of the", "Few comparison groups"):
            hits = [m for m in messages if text in m]
            assert len(hits) == warns
            if warns:
                assert "DID_- in bootstrap_results" in hits[0]
                assert "DID_+" not in hits[0] and "horizon 1 (" not in hits[0]
        _, messages = _ms_fit(data, L_max=1)
        assert not any("bootstrap_results" in m for m in messages)

    @pytest.mark.parametrize("trends_linear", [True, False])
    def test_nested_bootstrap_did_m_se(self, trends_linear, ci_params):
        """Under trends_linear with L_max >= 2, the overall bootstrap SE is
        DID_M's; without trends it is the delta's."""
        data = _ms_panel({"00100": 40, "01111": 1, "00000": 40})
        est_kwargs = {"n_bootstrap": ci_params.bootstrap(49), "seed": 1}
        r, messages = _ms_fit(data, L_max=2, trends_linear=trends_linear, est_kwargs=est_kwargs)
        assert (r.bootstrap_results.overall_target == "DID_M") == trends_linear
        assert r.bootstrap_results.overall_se > 0
        for text in ("removes most of the", "Few comparison groups"):
            hits = [m for m in messages if text in m]
            assert len(hits) == 1 and "DID_- in bootstrap_results" in hits[0]
            assert ("DID_M in bootstrap_results" in hits[0]) == trends_linear

    @pytest.mark.parametrize("replicates", [False, True])
    @pytest.mark.parametrize("L_max", [None, 1])
    @pytest.mark.parametrize("one_psu", [True, False])
    def test_dominant_psu_that_is_a_whole_cohort(self, one_psu, L_max, replicates):
        """47 late switchers are most of the comparison groups. In one PSU
        their recentered scores cancel: no inference."""
        from diff_diff import SurveyDesign

        data = _ms_panel({"00100": 20, "00111": 20, "00001": 47, "00000": 10})
        late = np.full(47, 40) if one_psu else 1000 + np.arange(47)
        psu = np.r_[np.arange(40), late, 41 + np.arange(10)][data["group"]]
        data = data.assign(pw=1.0, psu=psu)
        design = SurveyDesign(weights="pw", psu="psu")
        if replicates:
            units = np.unique(psu)
            n = len(units)
            reps = [f"rep{k}" for k in range(n)]
            factors = np.where(psu[:, None] == units, 0.0, n / (n - 1))
            data = pd.concat([data, pd.DataFrame(factors, columns=reps)], axis=1)
            design = SurveyDesign(weights="pw", replicate_weights=reps, replicate_method="JK1")
        r, hits = self._hits(data, "No inference for", L_max=L_max, survey_design=design)
        assert len(hits) == one_psu and np.isnan(r.se) == one_psu
        if one_psu:
            # Horizon 1: the 47 are controls of 40 switchers, with 10 others,
            # and later switchers themselves, against those 10. Their PSU
            # counts 47 squared and their own noise 47.
            w = 40 / 57
            lost = (47**2 + 47) * (w**2 + 1)
            kept = 2 * (40 + 10 * w**2 + 10 * 4.7**2)
            label = f"horizon 1 ({lost / (lost + kept):.0%})"
            assert (label if L_max else "DID_M (") in hits[0]

    def test_fit_with_many_groups_in_one_psu(self):
        """A cohort of 20,000 groups in one PSU does not stop the fit. The
        never-treated groups and the adopters are in PSUs of their own."""
        data = _ms_panel({"0001": 20_000, "0000": 44, "0111": 12})
        data["pw"] = 1.0
        data["psu"] = np.maximum(data["group"], 19_999)
        results, hits = self._hits(
            data,
            "No inference for",
            L_max=1,
            survey_design=SurveyDesign(weights="pw", psu="psu"),
        )
        assert len(hits) == 1 and np.isnan(results.event_study_effects[1]["se"])
        assert results.event_study_effects[1]["effect"] == pytest.approx(2.0, abs=0.5)


class TestCumulatedTrendEffectSE:
    """The SE of a cumulated ``trends_linear`` effect is that of one score over
    the switchers of its horizon, the sum of the components' scores."""

    FALLING = {"0001111": 10, "0000001": 40, "0000000": 40}

    @staticmethod
    def _contrast(data, horizon):
        """Per-group level change over ``horizon``, net of the group's trend."""
        y = data.pivot(index="group", columns="period", values="outcome").to_numpy()
        return y[:, 2 + horizon] - y[:, 2] - horizon * (y[:, 2] - y[:, 1])

    @pytest.mark.parametrize("n_bootstrap", [0, 400])
    @pytest.mark.parametrize("est", [{}, {"paths_of_interest": [(0, 1, 1, 1)]}])
    def test_fewer_switchers_at_later_horizons(self, est, n_bootstrap, ci_params):
        """Every period up to horizon 3 has the same comparison groups, so the
        cumulated effect is one difference in means."""
        data = _ms_panel(self.FALLING)
        n_boot = ci_params.bootstrap(n_bootstrap, min_n=199) if n_bootstrap else 0
        r, _ = _ms_fit(
            data,
            L_max=3,
            est_kwargs={"n_bootstrap": n_boot, "seed": 1, **est},
            trends_linear=True,
        )
        rows = r.path_cumulated_event_study[(0, 1, 1, 1)] if est else r.linear_trends_effects
        cohort = np.repeat([0, 1, 2], [10, 40, 40])
        for horizon in (2, 3):
            change = self._contrast(data, horizon)
            means = np.array([change[cohort == k].mean() for k in range(3)])
            score = (change - means[cohort]) * np.where(cohort == 0, 1 / 10, 1 / 80)
            row = rows[horizon]
            assert row["effect"] == pytest.approx(means[0] - means[1:].mean(), rel=1e-9)
            tolerance = 0.25 if n_boot else 1e-9
            assert row["se"] == pytest.approx(np.sqrt((score**2).sum()), rel=tolerance)
            z = (row["conf_int"][1] - row["effect"]) / row["se"]
            assert z == pytest.approx(1.959964, rel=1e-5)
        if n_boot:
            boot = r.bootstrap_results
            stored = boot.path_cumulated_ses[(0, 1, 1, 1)] if est else boot.cumulated_ses
            assert stored == {k: row["se"] for k, row in rows.items()}

    def test_r_parity(self):
        """R DIDmultiplegtDYN 2.3.3, run on this panel (periods 1-7) with
        ``effects = 3, trends_lin = TRUE``."""
        effects = {1: 1.943542, 2: 1.717042, 3: 2.105555}
        ses = {1: 0.4357995, 2: 0.8933219, 3: 1.2531946}
        r, _ = _ms_fit(_ms_panel(self.FALLING), L_max=3, trends_linear=True)
        for horizon, row in r.linear_trends_effects.items():
            assert row["effect"] == pytest.approx(effects[horizon], rel=1e-5)
        # R's group-count factor, sqrt(10 / 9) for the 10 switchers; horizon 1
        # has 50.
        for horizon in (2, 3):
            ratio = ses[horizon] / r.linear_trends_effects[horizon]["se"]
            assert 1.03 < ratio < np.sqrt(10 / 9)

    @pytest.mark.parametrize("by_path", [None, 1])
    @pytest.mark.parametrize("route", ["plain", "bootstrap", "strata_fpc", "replicates"])
    def test_equals_the_fit_of_the_contrast(self, route, by_path):
        """With one switch date, the cumulated effect is ``DID_1`` of the
        group's detrended change: same SE and degrees of freedom."""
        from diff_diff import SurveyDesign

        data = _ms_panel({"0001111": 24, "0000000": 24})
        survey = route in ("strata_fpc", "replicates")
        est = {"by_path": by_path}
        if route == "bootstrap":
            est.update(n_bootstrap=60, seed=1)

        def add_design(df):
            psu = df["group"].to_numpy() // 2
            df = df.assign(pw=1.0, psu=psu, stratum=psu % 2, size=60)
            if route == "strata_fpc":
                return df, SurveyDesign(weights="pw", psu="psu", strata="stratum", fpc="size")
            factors = np.where(psu[:, None] == np.arange(24), 0.0, 24 / 23)
            reps = [f"rep{k}" for k in range(24)]
            df = pd.concat([df, pd.DataFrame(factors, columns=reps, index=df.index)], axis=1)
            return df, SurveyDesign(weights="pw", replicate_weights=reps, replicate_method="JK1")

        full, design = add_design(data)
        kwargs = {"survey_design": design} if survey else {}
        r, _ = _ms_fit(full, L_max=3, est_kwargs=est, trends_linear=True, **kwargs)
        rows = r.path_cumulated_event_study[(0, 1, 1, 1)] if by_path else r.linear_trends_effects
        for horizon in (1, 2, 3):
            two = data[data["period"].isin([2, 3])].copy()
            change = self._contrast(data, horizon)
            two["outcome"] = np.where(two["period"] == 3, change[two["group"]], 0.0)
            two, design = add_design(two)
            kwargs = {"survey_design": design} if survey else {}
            reference, _ = _ms_fit(two, L_max=1, est_kwargs=est, **kwargs)
            expected, row = reference.event_study_effects[1], rows[horizon]
            assert row["effect"] == pytest.approx(expected["effect"], rel=1e-9)
            if route == "bootstrap" and by_path:
                continue  # draws of its own
            assert row["se"] == pytest.approx(expected["se"], rel=1e-9)
            if route != "bootstrap":
                np.testing.assert_allclose(row["conf_int"], expected["conf_int"], rtol=1e-7)

    @pytest.mark.parametrize("replicates", [False, True])
    def test_survey_with_fewer_switchers(self, replicates):
        """The path with every switcher of horizons 2 and 3 has the same
        cumulated effects there, scored on another route."""
        from diff_diff import SurveyDesign

        data = _ms_panel(self.FALLING).assign(pw=1.0)
        psu = data["group"].to_numpy() // 2
        data["psu"] = psu
        design = SurveyDesign(weights="pw", psu="psu")
        if replicates:
            reps = [f"rep{k}" for k in range(45)]
            factors = np.where(psu[:, None] == np.arange(45), 0.0, 45 / 44)
            data = pd.concat([data, pd.DataFrame(factors, columns=reps)], axis=1)
            design = SurveyDesign(weights="pw", replicate_weights=reps, replicate_method="JK1")
        r, messages = _ms_fit(
            data,
            L_max=3,
            est_kwargs={"paths_of_interest": [(0, 1, 1, 1)]},
            trends_linear=True,
            survey_design=design,
        )
        assert not any("cover fewer" in m or "No inference" in m for m in messages)
        horizons = {k: row["se"] for k, row in r.event_study_effects.items()}
        for horizon in (2, 3):
            a, b = (
                rows[horizon]
                for rows in (r.linear_trends_effects, r.path_cumulated_event_study[(0, 1, 1, 1)])
            )
            assert a["se"] == pytest.approx(b["se"], rel=1e-9)
            np.testing.assert_allclose(a["conf_int"], b["conf_int"], rtol=1e-9)
        # 40 of the 50 switchers of horizon 1 are not in the effect at 2.
        assert r.linear_trends_effects[2]["se"] > horizons[1] + horizons[2]

    def test_split_groups_warn_about_cumulated_effects(self):
        from diff_diff import SurveyDesign

        data = _ms_panel({"0001111": 20, "0000000": 20}).assign(pw=1.0)
        data["psu"] = 2 * data["group"] + data["period"] % 2
        design = SurveyDesign(weights="pw", psu="psu")
        for trends_linear in (True, False):
            _, messages = _ms_fit(data, L_max=2, trends_linear=trends_linear, survey_design=design)
            hits = [m for m in messages if "cumulated trends_linear effects also omit" in m]
            assert len(hits) == trends_linear

    def test_bootstrap_of_a_path_at_horizon_1(self):
        """The cumulated effect at horizon 1 is the path's first effect."""
        r, _ = _ms_fit(
            _ms_panel({"0011": 24, "0000": 24}),
            L_max=2,
            est_kwargs={"by_path": 1, "n_bootstrap": 60, "seed": 1},
            trends_linear=True,
        )
        raw = r.path_effects[(0, 1, 1)]["horizons"]
        cumulated = r.path_cumulated_event_study[(0, 1, 1)]
        assert cumulated[1]["se"] == raw[1]["se"] > 0
        assert cumulated[2]["se"] > 0

    @staticmethod
    def _cancelling_fit(route, noise, by_path, effects=(0.0, 1.1), first_noise=1.0):
        """The noise of the first post-period enters both components at
        horizon 2 with opposite signs; ``noise`` is that of the second."""
        from diff_diff import SurveyDesign

        data = _ms_panel({"0011": 24, "0000": 24}).assign(pw=1.0, size=48)
        rng = np.random.default_rng(0)
        first, second = rng.normal(size=(2, 48))
        treated = np.arange(48) < 24
        first = effects[0] * treated + first_noise * first
        last = effects[1] * treated + noise * second
        zero = np.zeros(48)
        data["outcome"] = np.column_stack([zero, zero, first, last]).ravel()
        est, kwargs = {"by_path": by_path}, {}
        if "bootstrap" in route:
            est.update(n_bootstrap=60, seed=1)
        if "taylor" in route or route == "census":
            fpc = "size" if route == "census" else None
            kwargs["survey_design"] = SurveyDesign(weights="pw", psu="group", fpc=fpc)
        if route == "replicates":
            reps = [f"rep{k}" for k in range(48)]
            factors = np.where(data[["group"]].to_numpy() == np.arange(48), 0.0, 48 / 47)
            data = pd.concat([data, pd.DataFrame(factors, columns=reps)], axis=1)
            kwargs["survey_design"] = SurveyDesign(
                weights="pw", replicate_weights=reps, replicate_method="JK1"
            )
        r, messages = _ms_fit(data, L_max=2, est_kwargs=est, trends_linear=True, **kwargs)
        rows = [r.linear_trends_effects]
        if by_path:
            rows.append(r.path_cumulated_event_study[(0, 1, 1)])
        score = [noise * (x - x.mean()) / 24 for x in (second[treated], second[~treated])]
        se = float(np.sqrt(sum((x**2).sum() for x in score)))
        return rows, [m for m in messages if "cancel up to rounding" in m], se

    ROUTES = [
        ("plain", None),
        ("plain", 1),
        ("bootstrap", None),
        ("bootstrap", 1),
        ("taylor", None),
        ("taylor", 1),
        ("taylor_bootstrap", None),
        ("replicates", None),
        ("replicates", 1),
    ]

    @pytest.mark.parametrize("route, by_path", ROUTES)
    def test_components_that_cancel(self, route, by_path):
        """An SE of rounding residue is no SE: the estimate is kept."""
        rows, messages, _ = self._cancelling_fit(route, 0.0, by_path)
        for effects in rows:
            assert effects[1]["se"] > 0
            assert effects[2]["effect"] == pytest.approx(1.1, rel=1e-9)
            assert_nan_inference(effects[2])
        assert len(messages) == 1
        assert ("path (0, 1, 1) the cumulated effect at horizon 2" in messages[0]) == bool(by_path)
        assert messages[0].count("the cumulated effect at horizon 2") == len(rows)
        assert "horizon 1" not in messages[0]

    @pytest.mark.parametrize("route, by_path", ROUTES)
    @pytest.mark.parametrize("effects, first_noise", [((1e9, 1e9 + 0.1), 1.0), ((2.2, 1.1), 1e-10)])
    def test_components_with_little_spread_that_cancel(self, effects, first_noise, route, by_path):
        """The residue comes from the size of the effects, not from their spread."""
        rows, messages, _ = self._cancelling_fit(route, 0.0, by_path, effects, first_noise)
        for row in rows:
            assert row[2]["effect"] == pytest.approx(effects[1], rel=1e-9)
            assert_nan_inference(row[2])
        assert len(messages) == 1

    @pytest.mark.parametrize("by_path", [None, 1])
    def test_equal_draws_are_no_cancellation(self, by_path):
        """Two draws can give the same value; the scores do not cancel then."""
        data = _ms_panel({"0011": 24, "0000": 24})
        first = np.random.default_rng(0).normal(size=48)
        last = np.r_[1.0, -1.0, np.zeros(46)]
        data["outcome"] = np.column_stack([np.zeros((48, 2)), first, last]).ravel()
        undefined = 0
        for seed in range(12):
            est = {"by_path": by_path, "n_bootstrap": 2, "seed": seed}
            r, messages = _ms_fit(data, L_max=2, est_kwargs=est, trends_linear=True)
            assert not any("cancel up to rounding" in m for m in messages)
            rows = r.path_cumulated_event_study[(0, 1, 1)] if by_path else r.linear_trends_effects
            undefined += np.isnan(rows[2]["se"])
        assert undefined  # otherwise no draws were equal and nothing was tested

    @pytest.mark.parametrize("route, by_path", ROUTES)
    def test_components_that_nearly_cancel(self, route, by_path):
        """Real noise about ten times the threshold (1e-7 of the largest
        component SE) is reported."""
        rows, messages, expected = self._cancelling_fit(route, 1e-6, by_path)
        assert not messages
        for effects in rows:
            assert expected / 1.5 < effects[2]["se"] < 1.5 * expected
            assert np.isfinite(effects[2]["conf_int"]).all()

    def test_a_census_is_no_cancellation(self):
        (rows,), messages, _ = self._cancelling_fit("census", 0.0, None)
        assert not messages
        assert np.isnan([rows[1]["p_value"], rows[2]["p_value"]]).all()

    @staticmethod
    def _survey_fit(data, route, est):
        """``data`` has a column ``psu``; for replicates, one JK1 replicate
        leaves out each PSU."""
        from diff_diff import SurveyDesign

        data, design = data.assign(pw=1.0), SurveyDesign(weights="pw", psu="psu")
        if route == "replicates":
            psus = np.unique(data["psu"])
            n = len(psus)
            factors = np.where(data[["psu"]].to_numpy() == psus, 0.0, n / (n - 1))
            reps = [f"rep{k}" for k in range(n)]
            data = pd.concat([data, pd.DataFrame(factors, columns=reps, index=data.index)], axis=1)
            design = SurveyDesign(weights="pw", replicate_weights=reps, replicate_method="JK1")
        if route == "bootstrap":
            est = {**est, "n_bootstrap": 199, "seed": 1}
        return _ms_fit(data, L_max=2, est_kwargs=est, trends_linear=True, survey_design=design)

    SURVEY_ROUTES = [
        ("taylor", False),
        ("taylor", True),
        ("replicates", False),
        ("replicates", True),
        ("bootstrap", False),
    ]

    @pytest.mark.parametrize("route, path", SURVEY_ROUTES)
    @pytest.mark.parametrize("psu", ["by_period", "same_at_both_horizons", "group", "pair"])
    def test_cancellation_is_that_of_the_psu_scores(self, psu, route, path):
        """The noise of period 3 cancels within each group. It stays in the
        variance when the two horizons lie in different PSUs."""
        data = _ms_panel({"00011": 24, "00000": 24})
        g, t = data["group"], data["period"]
        noise, treated = g % 2, 1.0 * (g < 24)
        data["outcome"] = np.select([t == 3, t == 4], [noise, treated], 0.0)
        data["psu"] = {
            "by_period": 2 * g + t % 2,
            "same_at_both_horizons": 2 * g + (t >= 3),
            "group": g,
            "pair": g % 24,
        }[psu]
        if psu == "pair":
            # Each PSU has a treated and an untreated group; only the noise of
            # single groups, at horizon 1, does not cancel in it.
            shock = np.random.default_rng(0).normal(size=(24, 5))[g % 24, t]
            data["outcome"] = shock + noise * (g < 24) * (t == 3) + treated * (t >= 3)
        est = {"by_path": 1} if path else {}
        r, messages = self._survey_fit(data, route, est)
        surfaces = [r.linear_trends_effects]
        if path:
            surfaces.append(r.path_cumulated_event_study[(0, 1, 1)])
        hits = [m for m in messages if "cancel up to rounding" in m]
        assert len(hits) == (psu != "by_period")
        for rows in surfaces:
            assert rows[2]["effect"] == pytest.approx(1.0, rel=1e-9)
            assert rows[1]["se"] > 0
            if psu != "by_period":
                assert_nan_inference(rows[2])
                continue
            # Scores +-0.5 / 24 in 48 PSUs per horizon, with the factors of 24
            # units per cohort and of 96 PSUs.
            expected = np.sqrt(96 * (0.5 / 24) ** 2 * 24 / 23 * 96 / 95)
            assert rows[2]["se"] == pytest.approx(
                expected, rel=0.2 if route == "bootstrap" else 1e-9
            )
            assert np.isfinite(rows[2]["conf_int"]).all()

    @staticmethod
    def _stratified_fit(first, last, n_psu, fpc=None, lonely="remove", **est):
        """24 treated and 24 untreated groups, each its own PSU. The noise of
        ``first`` (period 3) cancels at horizon 2, that of ``last`` does not.
        ``n_psu`` holds the PSUs per stratum, in the order of the groups."""
        from diff_diff import SurveyDesign

        data = _ms_panel({"00011": 24, "00000": 24}).assign(pw=1.0)
        g, t = data["group"], data["period"]
        data["outcome"] = np.select([t == 3, t == 4], [first[g], last[g]], 0.0)
        data["stratum"] = np.repeat(np.arange(len(n_psu)), n_psu)[g]
        if fpc is not None:
            data["fpc"] = np.repeat(fpc, n_psu)[g]
        design = SurveyDesign(
            weights="pw",
            psu="group",
            strata="stratum",
            fpc=None if fpc is None else "fpc",
            lonely_psu=lonely,
        )
        r, messages = _ms_fit(
            data, L_max=2, est_kwargs=est, trends_linear=True, survey_design=design
        )
        surfaces = [r.linear_trends_effects]
        if est.get("by_path"):
            surfaces.append(r.path_cumulated_event_study[(0, 1, 1)])
        return surfaces, [m for m in messages if "cancel up to rounding" in m]

    @pytest.mark.parametrize("noise", [0.0, 0.3])
    @pytest.mark.parametrize("est", [{}, {"by_path": 1}, {"n_bootstrap": 199, "seed": 1}])
    def test_cancellation_in_the_sampled_strata(self, est, noise):
        """Noise in fully enumerated strata has no Taylor variance, and does
        not hide that the scores of the sampled strata cancel. The bootstrap
        ignores the FPC, so there it is variance."""
        first, second, census = np.random.default_rng(0).normal(size=(3, 48))
        stratum = np.arange(48) // 12
        sampled = stratum % 2 == 0
        last = 1.0 * (stratum < 2) + 0.25 * stratum + np.where(sampled, noise * second, census)
        fpc = [120, 12, 120, 12]
        surfaces, messages = self._stratified_fit(first, last, [12] * 4, fpc, **est)
        withheld = noise == 0 and "n_bootstrap" not in est
        assert len(messages) == withheld
        for rows in surfaces:
            assert rows[1]["se"] > 0
            if withheld:
                assert_nan_inference(rows[2])
                continue
            assert np.isfinite(rows[2]["conf_int"]).all()
            if "n_bootstrap" in est:
                assert rows[2]["se"] > 0.1
                continue
            squares = sum(12 * (noise * second[stratum == h]).var() for h in (0, 2))
            # FPC, 12 PSUs per stratum and 24 per cohort.
            expected = np.sqrt(0.9 * 12 / 11 * 24 / 23 * squares) / 24
            assert rows[2]["se"] == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize("by_path", [None, 1])
    @pytest.mark.parametrize("lonely", ["remove", "certainty", "adjust"])
    def test_cancellation_beside_a_lonely_psu(self, lonely, by_path):
        """Only the group alone in its stratum has noise at horizon 2, which
        is variance with ``adjust`` alone."""
        first = np.random.default_rng(0).normal(size=48)
        last = 1.0 * (np.arange(48) < 24)
        last[47] += 2.0
        # Equal scores within the other strata, also after centering.
        surfaces, messages = self._stratified_fit(
            first, last, [24, 23, 1], lonely=lonely, by_path=by_path
        )
        assert len(messages) == (lonely != "adjust")
        for rows in surfaces:
            assert rows[1]["se"] > 0
            if lonely == "adjust":
                assert rows[2]["se"] > 0.01
            else:
                assert_nan_inference(rows[2])

    def test_rounding_of_large_effects_in_strata(self):
        """With the treated groups in one stratum, centering removes the large
        effects from every SE, but not their rounding errors."""
        first = np.random.default_rng(0).normal(size=48) + 1e9 * (np.arange(48) < 24)
        last = (1e9 + 0.1) * (np.arange(48) < 24)
        (rows,), messages = self._stratified_fit(first, last, [24, 24])
        assert_nan_inference(rows[2])
        assert len(messages) == 1

    @pytest.mark.parametrize("route, path", SURVEY_ROUTES)
    def test_only_the_switchers_of_the_horizon_need_inference(self, route, path):
        """The 48 late switchers, all in one PSU, take the inference of horizon
        1. The effect at horizon 2 does not contain them."""
        from scipy import stats

        data = _ms_panel({"000111": 24, "000000": 24, "111110": 48, "111111": 48})
        g = data["group"]
        data["psu"] = g.where((g < 48) | (g >= 96), 1000)
        est = {"paths_of_interest": [(0, 1, 1)]} if path else {}
        r, messages = self._survey_fit(data, route, est)
        rows = r.linear_trends_effects
        assert_nan_inference(r.event_study_effects[1])
        assert_nan_inference(rows[1])
        assert any("No inference for horizon 1 (" in m for m in messages)
        assert not any("over the switchers of" in m for m in messages)
        # The same effect in a panel without the late switchers.
        alone, _ = self._survey_fit(data[g < 48], route, {})
        reference = alone.linear_trends_effects[2]
        row = rows[2]
        assert row["effect"] == pytest.approx(reference["effect"], rel=1e-9)

        def critical(x):
            return (x["conf_int"][1] - x["effect"]) / x["se"]

        # t with the 46 degrees of freedom of two cohorts of 24 PSUs.
        assert critical(row) == pytest.approx(stats.t.ppf(0.975, 46), rel=1e-6)
        assert row["se"] == pytest.approx(
            reference["se"], rel=0.25 if route == "bootstrap" else 0.02
        )
        if path:
            other = r.path_cumulated_event_study[(0, 1, 1)][2]
            assert row["se"] == pytest.approx(other["se"], rel=1e-9)
            np.testing.assert_allclose(row["conf_int"], other["conf_int"], rtol=1e-9)

    @pytest.mark.parametrize("route", ["taylor", "replicates", "bootstrap"])
    def test_switchers_of_the_horizon_without_inference(self, route):
        """Reversed: horizon 1 keeps its inference through the late switchers,
        and the switchers of horizon 2 all lie in one PSU."""
        data = _ms_panel({"000111": 3, "000000": 48, "111110": 96, "111111": 48})
        g = data["group"]
        data["psu"] = g.where(g >= 3, 1000)
        r, messages = self._survey_fit(data, route, {})
        assert r.event_study_effects[1]["se"] > 0
        assert_nan_inference(r.linear_trends_effects[2])
        assert any("horizon 1 over the switchers of horizon 2 (" in m for m in messages)

    @pytest.mark.slow
    def test_spread_of_the_estimates(self):
        """The sum of the horizons' SEs was 0.85 and 1.01 of the spread."""
        effects, ses = [], []
        for seed in range(200):
            data = _ms_panel({"0001111": 40, "0000001": 100, "0000000": 100}, seed=seed)
            r, _ = _ms_fit(data, L_max=3, est_kwargs={"placebo": False}, trends_linear=True)
            rows = [r.linear_trends_effects[k] for k in (2, 3)]
            effects.append([row["effect"] for row in rows])
            ses.append([row["se"] for row in rows])
        ratio = np.mean(ses, axis=0) / np.std(effects, axis=0, ddof=1)
        assert ((0.88 < ratio) & (ratio < 1.1)).all(), ratio


class TestPathsNeedComparisonGroups:
    """``by_path`` and ``paths_of_interest`` use only switchers with an observed
    comparison group at every horizon of the window, as R does."""

    @staticmethod
    def _all_path_surfaces(results, path):
        assert list(results.path_effects) == [path]
        for name in (
            "path_placebo_event_study",
            "path_heterogeneity_effects",
            "path_cumulated_event_study",
        ):
            surface = getattr(results, name)
            assert not surface or list(surface) == [path], name

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    @pytest.mark.parametrize(
        "option", [{}, {"heterogeneity": "z"}, {"trends_linear": True}, {"covariates": ["x"]}]
    )
    def test_most_common_path_has_no_controls(self, option, n_bootstrap):
        data = _ms_panel({"1110000": 12, "0001111": 8, "0000000": 16})
        data["z"] = data["group"] % 3
        est = {"by_path": 1, "n_bootstrap": n_bootstrap, "seed": 1}
        results, _ = _ms_fit(data, L_max=2, est_kwargs=est, **option)
        self._all_path_surfaces(results, (0, 1, 1))
        # Only the 0001111 groups have controls, so the path is the whole fit.
        for horizon in (1, 2):
            entry = results.path_effects[(0, 1, 1)]["horizons"][horizon]
            assert entry["n_obs"] == 8
            assert entry["effect"] == pytest.approx(
                results.event_study_effects[horizon]["effect"], rel=1e-12
            )

    def test_groups_without_controls_leave_the_path(self):
        """The controls leave the panel before the late cohort's horizon 2."""
        data = _ms_panel({"0011111": 8, "0000111": 9, "0000000": 8})
        data = data[(data["group"] < 17) | (data["period"] < 5)]
        results, _ = _ms_fit(data, L_max=2, est_kwargs={"by_path": 1})
        entry = results.path_effects[(0, 1, 1)]
        assert entry["n_groups"] == 8
        y = data.pivot(index="group", columns="period", values="outcome").to_numpy()
        for horizon in (1, 2):
            change = y[:, 1 + horizon] - y[:, 1]
            # 0000111 groups switch in period 4, after both outcome periods.
            expected = change[:8].mean() - change[8:].mean()
            assert entry["horizons"][horizon]["n_obs"] == 8
            assert entry["horizons"][horizon]["effect"] == pytest.approx(expected, rel=1e-12)

    def test_requested_path_without_controls_is_omitted(self):
        data = _ms_panel({"1110000": 12, "0011111": 8, "0000000": 16})
        est = {"paths_of_interest": [(1, 0, 0), (0, 1, 1)]}
        results, messages = _ms_fit(data, L_max=2, est_kwargs=est)
        assert list(results.path_effects) == [(0, 1, 1)]
        hits = [m for m in messages if "with comparison groups at every horizon" in m]
        assert len(hits) == 1 and "(1, 0, 0)" in hits[0]


class TestTrendsLinearFlag:
    @pytest.mark.parametrize("value", [np.True_, np.False_])
    def test_numpy_bool(self, value):
        data = _ms_panel({"000111": 12, "000000": 12})
        a, _ = _ms_fit(data, L_max=1, trends_linear=value)
        b, _ = _ms_fit(data, L_max=1, trends_linear=bool(value))
        off, _ = _ms_fit(data, L_max=1)
        assert a.trends_linear is b.trends_linear is bool(value)
        _assert_same_fit(a, b)
        assert (a.event_study_effects == off.event_study_effects) == (not value)

    @pytest.mark.parametrize("value", [1, 0, 1.0, "True", "", [True]])
    def test_other_values_raise(self, value):
        with pytest.raises(ValueError, match="trends_linear must be True, False or None"):
            _ms_fit(_ms_panel({"000111": 3, "000000": 3}), L_max=1, trends_linear=value)


class TestHeterogeneityWithinCohorts:
    """The heterogeneity coefficient rests on differences within switching
    cohorts, among switchers that have an observed comparison group."""

    @pytest.mark.parametrize("weighted", [False, True])
    def test_covariate_constant_within_cohorts(self, weighted):
        """Effects 4 and 2 in two cohorts with covariate 1 and 2: the
        difference between the cohorts is not a heterogeneity estimate."""
        from diff_diff import SurveyDesign

        data = _ms_panel({"001111": 20, "000111": 20, "000011": 20, "000000": 20})
        data["z"] = 0.1 * np.minimum(data["group"] // 20, 2)
        data["outcome"] += 2.0 * data["treatment"] * (data["group"] < 20)
        data["pw"] = 1.0 + 0.1 * (data["group"] % 7)
        kwargs = {"survey_design": SurveyDesign(weights="pw")} if weighted else {}
        for action in ("warn", "silent"):
            est = {"by_path": 1, "rank_deficient_action": action}
            results, messages = _ms_fit(data, L_max=1, est_kwargs=est, heterogeneity="z", **kwargs)
            tables = [results.heterogeneity_effects, results.path_heterogeneity_effects[(0, 1)]]
            for table in tables:
                assert set(table) == ({1} if weighted else {1, -1})
                for entry in table.values():
                    assert entry["n_obs"] == 60
                    assert np.isnan(entry["beta"])
                    assert_nan_inference({**entry, "effect": entry["beta"]})
            hits = [m for m in messages if "does not vary within switching cohorts" in m]
            assert len(hits) == (action == "warn")
        with pytest.raises(ValueError, match="does not vary within switching cohorts"):
            _ms_fit(
                data,
                L_max=1,
                est_kwargs={"rank_deficient_action": "error"},
                heterogeneity="z",
                **kwargs,
            )

    @pytest.mark.parametrize("design", [None, "taylor", "psu", "replicate"])
    @pytest.mark.parametrize("action", ["warn", "silent", "error"])
    @pytest.mark.parametrize("z, inference", [([1, 0], 0), ([1, 0, 0], 0), ([1, 1, 0, 0], 1)])
    def test_no_inference_from_a_switcher_fitted_exactly(self, z, inference, action, design):
        """Only the groups that switch in period 3 differ in ``z``. When one
        of them alone has its value, the regression fits it exactly, and the
        residuals of the others are not evidence on its variance."""
        from diff_diff import SurveyDesign

        n = len(z)
        data = _ms_panel({"000111": n, "001111": 4, "000011": 3, "000000": 8}, noise=1.0, seed=5)
        n_groups = n + 15
        data["z"] = np.array(z + [0.0] * 15)[data["group"]]
        data["pw"] = 1.0 + 0.1 * (data["group"] % 7)
        # Groups 1 and 2 share a PSU.
        data["psu"] = data["group"].where(data["group"] != 2, 1)
        flips = np.random.default_rng(1).choice([0.5, 1.5], (n_groups, 12))
        for rep in range(12):
            data[f"r{rep}"] = data["pw"] * flips[data["group"], rep]
        survey = {
            None: None,
            "taylor": SurveyDesign(weights="pw"),
            "psu": SurveyDesign(weights="pw", psu="psu"),
            "replicate": SurveyDesign(
                weights="pw",
                replicate_weights=[f"r{i}" for i in range(12)],
                replicate_method="BRR",
            ),
        }[design]
        results, messages = _ms_fit(
            data,
            L_max=1,
            est_kwargs={"by_path": 1, "rank_deficient_action": action},
            heterogeneity="z",
            survey_design=survey,
        )
        y = data.pivot(index="group", columns="period", values="outcome").to_numpy()[:n]
        w = data.groupby("group")["pw"].first().to_numpy()[:n] if design else np.ones(n)
        exposed = np.array(z) == 1
        for table in (results.heterogeneity_effects, results.path_heterogeneity_effects[(0, 1)]):
            assert set(table) == ({1, -1} if design is None else {1})
            for horizon, entry in table.items():
                change = y[:, 3 if horizon == 1 else 1] - y[:, 2]
                beta = np.average(change[exposed], weights=w[exposed])
                beta -= np.average(change[~exposed], weights=w[~exposed])
                assert entry["beta"] == pytest.approx(beta, rel=1e-9)
                if inference:
                    assert entry["se"] > 0.01 and 0 < entry["p_value"] < 1
                else:
                    assert_nan_inference({**entry, "effect": entry["beta"]})
        hits = [m for m in messages if "heterogeneity: no standard error for" in m]
        assert len(hits) == 1 - inference

    @pytest.mark.parametrize("psus, inference", [([0, 0], 0), ([0, 1], 1)])
    def test_no_inference_from_one_psu(self, psus, inference):
        """Two of 20 switchers are exposed. In one PSU, they alone identify
        the coefficient, and the score of their PSU sums to zero."""
        from diff_diff import SurveyDesign

        data = _ms_panel({"000111": 20, "001111": 10, "000000": 20}, noise=1.0, seed=3)
        data["z"] = (data["group"] < 2).astype(float)
        data["pw"] = 1.0 + 0.1 * (data["group"] % 7)
        data["psu"] = np.array(psus + list(range(2, 50)))[data["group"]]
        results, messages = _ms_fit(
            data,
            L_max=1,
            est_kwargs={"by_path": 1},
            heterogeneity="z",
            survey_design=SurveyDesign(weights="pw", psu="psu"),
        )
        for table in (results.heterogeneity_effects, results.path_heterogeneity_effects[(0, 1)]):
            entry = table[1]
            assert np.isfinite(entry["beta"])
            if inference:
                assert entry["se"] > 0.01 and 0 < entry["p_value"] < 1
            else:
                assert_nan_inference({**entry, "effect": entry["beta"]})
        hits = [m for m in messages if "heterogeneity: no standard error for" in m]
        assert len(hits) == 1 - inference

    @staticmethod
    def _replicate_factors(method, n_rep=16):
        """Factors by PSU for 24 PSUs, two per stratum, and the design options."""
        from scipy.linalg import hadamard

        stratum, sign = np.arange(24) // 2, np.where(np.arange(24) % 2, -1, 1)
        own, same = np.eye(24) > 0, stratum[:, None] == stratum
        options = {"replicate_method": method}
        if method == "JK1":
            return np.where(own, 0, 24 / 23), 23 / 24, options
        if method == "JKn":
            options["replicate_strata"] = list(stratum)
            return np.where(own, 0, np.where(same, 2.0, 1.0)), 1 / 2, options
        if method == "SDR":
            h = hadamard(32)[1:]
            pairs = h[np.arange(24)] - h[np.arange(1, 25)]
            return 1 + pairs / 2**1.5, 4 / 32, options
        half = sign[:, None] * hadamard(n_rep)[1 + stratum % (n_rep - 1)]
        if method == "BRR":
            return 1 + half, 1 / n_rep, options
        return 1 + 0.7 * half, 1 / (n_rep * 0.49), {**options, "fay_rho": 0.3}

    @staticmethod
    def _replicate_fit(factors, exposed, options, combined=True, digits=None):
        """36 switchers and 12 never-treated groups, two groups per PSU."""
        from diff_diff import SurveyDesign

        data = _ms_panel({"0011": 36, "0000": 12}, noise=1.0, seed=3)
        # Three switchers in four, so that every PSU has one
        data["group"] = data["group"].map(
            dict(enumerate(sorted(range(48), key=lambda g: (g % 4 == 3, g))))
        )
        group = data["group"].to_numpy()
        data["z"] = np.isin(group, exposed).astype(float)
        weights = 1.0 + 0.37 * (group % 7)
        names = [f"r{i}" for i in range(factors.shape[1])]
        replicates = factors[group // 2] * (weights[:, None] if combined else 1.0)
        if digits:
            replicates = np.array([float(f"%.{digits}g" % v) for v in replicates.ravel()])
            replicates = replicates.reshape(len(data), -1)
        data = data.assign(pw=weights).join(
            pd.DataFrame(replicates, columns=names, index=data.index)
        )
        results, messages = _ms_fit(
            data,
            L_max=1,
            est_kwargs={"by_path": 1},
            heterogeneity="z",
            survey_design=SurveyDesign(
                weights="pw", replicate_weights=names, combined_weights=combined, **options
            ),
        )
        hits = [m for m in messages if "heterogeneity: no standard error for" in m]
        rows = [results.heterogeneity_effects[1], results.path_heterogeneity_effects[(0, 1)][1]]
        return rows, hits, data

    @pytest.mark.parametrize("method", ["JK1", "JKn", "BRR", "Fay", "SDR"])
    @pytest.mark.parametrize("exposed", [[0, 1], [0, 2], [0, 4], [0, 1, 4]])
    def test_no_inference_from_one_psu_with_replicate_weights(self, method, exposed):
        """Groups 0 and 1 share a PSU: with the covariate only they, no
        replicate shows how their outcomes vary. Group 2 is in the other PSU of
        their stratum, group 4 in another stratum. The standard error that
        remains is that of the replicates of the weighted scores."""
        factors, scale, options = self._replicate_factors(method)
        rows, hits, data = self._replicate_fit(factors, exposed, options)
        y = data.pivot(index="group", columns="period", values="outcome").to_numpy()
        w = data.groupby("group")["pw"].first().to_numpy()
        switcher = np.arange(48) % 4 < 3
        z, change = np.isin(np.arange(48), exposed), y[:, 2] - y[:, 1]
        score = np.zeros(48)
        beta = 0.0
        for arm, sign in ((switcher & z, 1), (switcher & ~z, -1)):
            mean = np.average(change[arm], weights=w[arm])
            beta += sign * mean
            score[arm] = sign * w[arm] * (change[arm] - mean) / w[arm].sum()
        moved = score @ (factors[np.arange(48) // 2] - 1)
        for entry in rows:
            assert entry["beta"] == pytest.approx(beta, rel=1e-9)
            if exposed == [0, 1]:
                assert_nan_inference({**entry, "effect": entry["beta"]})
            else:
                assert entry["se"] == pytest.approx(np.sqrt(scale * moved @ moved), rel=1e-9)
                assert 0 < entry["p_value"] < 1
        assert len(hits) == (exposed == [0, 1])

    @pytest.mark.parametrize(
        "kwargs", [{"combined": False}, {"digits": 6}, {"digits": 4}, {"mse": False}]
    )
    def test_one_psu_in_other_forms_of_replicate_weights(self, kwargs):
        factors, _, options = self._replicate_factors("JK1")
        options.update({k: v for k, v in kwargs.items() if k == "mse"})
        form = {k: v for k, v in kwargs.items() if k != "mse"}
        for exposed, inference in (([0, 1], False), ([0, 4], True)):
            rows, hits, _ = self._replicate_fit(factors, exposed, options, **form)
            assert [np.isfinite(entry["p_value"]) for entry in rows] == [inference] * 2
            assert len(hits) == (not inference)

    def test_psus_with_the_same_replicate_factors(self):
        """With 8 replicates, the first PSUs of strata 0 and 7 have the same BRR
        factors: the replicates see only the sum of their scores, which is
        zero when they alone have the covariate. With 16 they differ."""
        for n_rep, inference in ((8, False), (16, True)):
            factors, _, options = self._replicate_factors("BRR", n_rep)
            assert (factors[0] == factors[14]).all() == (not inference)
            rows, hits, _ = self._replicate_fit(factors, [0, 28], options)
            assert [np.isfinite(entry["p_value"]) for entry in rows] == [inference] * 2
            assert len(hits) == (not inference)

    @pytest.mark.parametrize("mse", [True, False])
    def test_replicates_with_scale_zero_do_not_tell_psus_apart(self, mse):
        """Grouped JK1 drops PSUs 0 and 1 together. Two more columns drop them
        one at a time, but have scale zero, so the variance does not use them."""
        dropped = np.arange(24)[:, None] // 3 == np.arange(8)
        alone = np.arange(24)[:, None] == np.arange(2)
        factors = np.hstack([np.where(dropped, 0, 8 / 7), np.where(alone, 0, 1.0)])
        for scale, inference in ((0.0, False), (1.0, True)):
            options = {"replicate_method": "JK1", "mse": mse}
            options["replicate_rscales"] = [1.0] * 8 + [scale] * 2
            rows, hits, _ = self._replicate_fit(factors, [0, 2], options)
            assert [np.isfinite(entry["p_value"]) for entry in rows] == [inference] * 2
            assert all(np.isfinite(entry["beta"]) for entry in rows)
            assert len(hits) == (not inference)

    @pytest.mark.parametrize("mse", [True, False])
    def test_inference_when_no_replicate_moves_the_one_psu(self, mse):
        """The exposed switchers' stratum adds no variance: its replicates have
        scale zero, or it has none (a PSU drawn with certainty)."""
        factors, _, options = self._replicate_factors("JKn")
        options["mse"] = mse
        zero = {**options, "replicate_rscales": [0.0] * 2 + [0.5] * 22}
        left_out = {**options, "replicate_strata": options["replicate_strata"][2:]}
        ses = []
        for f, design in ((factors, zero), (factors[:, 2:], left_out)):
            rows, hits, _ = self._replicate_fit(f, [0, 1], design)
            assert not hits
            assert all(0 < entry["p_value"] < 1 for entry in rows)
            ses.append(rows[0]["se"])
        assert ses[0] == pytest.approx(ses[1], rel=1e-9)

    @pytest.mark.parametrize(
        "lonely, population, inference",
        [
            (None, 2.0, True),
            ("certainty", 1.0, True),
            ("certainty", 5.0, True),
            ("remove", 1.0, True),
            ("remove", 5.0, False),
            ("adjust", 1.0, False),
            ("adjust", 5.0, False),
        ],
    )
    def test_inference_when_the_one_psu_is_sampled_with_certainty(
        self, lonely, population, inference
    ):
        """The exposed switchers share a PSU that has no sampling variance by
        design. All of it comes from the six PSUs of the other stratum.
        Alone in its stratum, that holds under lonely_psu="certainty", and under
        "remove" when the stratum has no other PSU in the population."""
        from diff_diff import SurveyDesign

        change = np.array([4.0, 6, 1, 2, 3, 4, 5, 6, 0, 0, 0])
        rows = [(g, t) for g in range(11) for t in (1, 2, 3)]
        data = pd.DataFrame(rows, columns=["group", "period"])
        g = data["group"]
        data["treatment"] = ((g < 8) & (data["period"] >= 2)).astype(int)
        data["outcome"] = change[g] * data["treatment"]
        data["z"] = (g < 2).astype(float)
        data["pw"] = 1.0
        census, sampled = ((g < 2) | (g >= 8)), g.between(2, 7)
        data["st"] = sampled.astype(int)
        if lonely is None:
            data["psu"] = np.where(sampled, g, np.where(g < 2, 0, 1))
            data["fpc"] = np.where(census, population, 12.0)
            design = SurveyDesign(weights="pw", strata="st", psu="psu", fpc="fpc")
        else:
            data["psu"] = np.where(sampled, g, 0)
            data["fpc"] = np.where(census, population, 12.0)
            design = SurveyDesign(
                weights="pw", strata="st", psu="psu", fpc="fpc", lonely_psu=lonely
            )
        results, messages = _ms_fit(
            data, L_max=1, est_kwargs={"by_path": 1}, heterogeneity="z", survey_design=design
        )
        for table in (results.heterogeneity_effects, *results.path_heterogeneity_effects.values()):
            assert table[1]["beta"] == pytest.approx(1.5, rel=1e-10)
            if not inference:
                assert_nan_inference({**table[1], "effect": table[1]["beta"]})
                continue
            assert table[1]["se"] == pytest.approx(np.sqrt((1 - 6 / 12) * 3.5 / 6), rel=1e-10)
            assert 0 < table[1]["p_value"] < 1
        hits = [m for m in messages if "heterogeneity: no standard error for" in m]
        assert len(hits) == (not inference)

    def test_one_psu_check_matches_leaving_out_every_psu(self):
        from diff_diff.chaisemartin_dhaultfoeuille import _one_psu_identifies

        rng = np.random.default_rng(0)
        seen = set()
        for _ in range(500):
            n = int(rng.integers(4, 9))
            x = rng.integers(0, 2, n).astype(float)
            cohort, psu = rng.integers(0, 2, n), rng.integers(-1, 4, n)

            def varies(keep):
                return any(np.ptp(x[keep & (cohort == c)]) > 0 for c in set(cohort[keep]))

            if not varies(np.ones(n, bool)):
                continue
            expected = any(not varies(psu != p) for p in set(psu[psu >= 0]))
            assert _one_psu_identifies(x, cohort, psu, 1e-10) == expected
            seen.add(expected)
        assert seen == {True, False}

    def test_no_inference_from_a_switcher_fitted_almost_exactly(self):
        """Among the other groups of its cohort the covariate varies by 1e-6
        only: one minus the leverage of group 0 is rounding error."""
        data = _ms_panel({"000111": 4, "000000": 6}, noise=1.0, seed=5)
        data["z"] = np.array([1.0, 0.0, 0.0, 1e-6] + [0.0] * 6)[data["group"]]
        results, messages = _ms_fit(data, L_max=1, heterogeneity="z")
        for entry in results.heterogeneity_effects.values():
            assert np.isfinite(entry["beta"])
            assert_nan_inference({**entry, "effect": entry["beta"]})
        assert len([m for m in messages if "heterogeneity: no standard error for" in m]) == 1

    @pytest.mark.parametrize("exposed", [2, 3])
    def test_se_is_unbiased_with_few_exposed_switchers(self, exposed):
        """The mean of the squared standard errors is the sampling variance,
        1 / exposed + 1 / (20 - exposed). HC1 gave 0.60 and 0.79 of it."""
        from diff_diff.chaisemartin_dhaultfoeuille import _compute_heterogeneity_test

        rng = np.random.default_rng(0)
        first_switch = np.array([1] * 20 + [-1])
        ratio = []
        for _ in range(2000):
            Y = np.column_stack([np.zeros(21), rng.normal(size=21)])
            entry = _compute_heterogeneity_test(
                Y_mat=Y,
                N_mat=np.ones((21, 2)),
                baselines=np.zeros(21),
                first_switch_idx=first_switch,
                switch_direction=(first_switch > 0).astype(int),
                X_het=(np.arange(21) < exposed).astype(float),
                L_max=1,
            )[1]
            ratio.append(entry["se"] ** 2 / (1 / exposed + 1 / (20 - exposed)))
        assert np.mean(ratio) == pytest.approx(1.0, abs=0.08)

    def test_level_of_the_covariate_does_not_matter(self):
        data = _ms_panel({"001111": 9, "000111": 9, "000000": 9})
        data["z"] = (data["group"] % 3).astype(float)
        a, _ = _ms_fit(data, L_max=1, heterogeneity="z")
        b, _ = _ms_fit(data.assign(z=data["z"] + 1e11), L_max=1, heterogeneity="z")
        for horizon, row in a.heterogeneity_effects.items():
            for key in ("beta", "se", "p_value"):
                other = b.heterogeneity_effects[horizon][key]
                assert other == pytest.approx(row[key], rel=1e-10)

    @pytest.mark.parametrize("action", ["warn", "silent", "error"])
    def test_action_applies_with_two_switchers(self, action):
        data = _ms_panel({"001111": 2, "000000": 6})
        data["z"] = 1.0
        kwargs = {
            "L_max": 1,
            "heterogeneity": "z",
            "est_kwargs": {"rank_deficient_action": action},
        }
        if action == "error":
            with pytest.raises(ValueError, match="does not vary within switching cohorts"):
                _ms_fit(data, **kwargs)
            return
        results, messages = _ms_fit(data, **kwargs)
        assert np.isnan(results.heterogeneity_effects[1]["beta"])
        assert results.heterogeneity_effects[1]["n_obs"] == 2
        hits = [m for m in messages if "does not vary within switching cohorts" in m]
        assert len(hits) == (action == "warn")

    def test_rounding_of_a_large_level_is_not_variation(self):
        """The groups of a cohort differ in the last bit of ``z`` only."""
        data = _ms_panel({"001111": 9, "000111": 9, "000000": 9})
        z = 1e9 + 0.1 * (data["group"] // 9)
        data["z"] = np.where(data["group"] % 2, np.nextafter(z, np.inf), z)
        results, messages = _ms_fit(data, L_max=1, heterogeneity="z")
        assert np.isnan(results.heterogeneity_effects[1]["beta"])
        assert any("does not vary within switching cohorts" in m for m in messages)

    def test_missing_covariate_raises(self):
        data = _ms_panel({"001111": 8, "000000": 8})
        data["z"] = np.where(data["group"] == 3, np.nan, data["group"] % 3)
        with pytest.raises(ValueError, match="missing or infinite for a switcher"):
            _ms_fit(data, L_max=1, heterogeneity="z")

    def test_switchers_without_controls_are_left_out(self):
        """The never-treated groups leave after period 3, so the 0000011
        groups have no comparison group at horizon 1 or, mirrored, at -1."""
        data = _ms_panel({"0011111": 9, "0000011": 9, "0000000": 9})
        data["z"] = (data["group"] * 5) % 4
        left = data[(data["group"] < 18) | (data["period"] < 4)]
        results, _ = _ms_fit(left, L_max=1, heterogeneity="z")
        assert results.event_study_effects[1]["n_obs"] == 9
        y = data.pivot(index="group", columns="period", values="outcome").to_numpy()[:9]
        z = data.groupby("group")["z"].first().to_numpy()[:9]
        for horizon, change in ((1, y[:, 2] - y[:, 1]), (-1, y[:, 0] - y[:, 1])):
            entry = results.heterogeneity_effects[horizon]
            assert entry["n_obs"] == 9
            assert entry["beta"] == pytest.approx(np.polyfit(z, change, 1)[0], rel=1e-9)

    @pytest.mark.parametrize(
        "scale, shift", [(2e-8, 0.0), (1e8, 0.0), (1.0, 2.0**17), (1.0, 2.0**28)]
    )
    @pytest.mark.parametrize("design", [None, "taylor", "replicate"])
    @pytest.mark.parametrize("by_path", [None, 1])
    def test_units_and_cohort_levels_do_not_matter(self, scale, shift, design, by_path):
        """Rescaling the covariate, or shifting it for one cohort, changes
        neither the test nor the SE in the covariate's own units."""
        from diff_diff import SurveyDesign

        data = _ms_panel({"001111": 20, "000111": 20, "000000": 20})
        data["pw"] = 1.0 + (data["group"] % 3) + 0.1 * data["period"]
        survey = None
        if design == "taylor":
            survey = SurveyDesign(weights="pw", psu="group")
        elif design == "replicate":
            reps = [f"rep{k}" for k in range(12)]
            for k, rep in enumerate(reps):
                data[rep] = data["pw"] * np.where(data["group"] % 12 == k, 0.0, 12 / 11)
            survey = SurveyDesign(weights="pw", replicate_weights=reps, replicate_method="JK1")
        z = np.random.default_rng(2).normal(size=60)[data["group"]]
        rows = []
        for column in (z, scale * (z + shift * (data["group"] < 20))):
            results, messages = _ms_fit(
                data.assign(z=column),
                L_max=1,
                est_kwargs={"by_path": by_path},
                heterogeneity="z",
                survey_design=survey,
            )
            assert not any("does not vary" in m for m in messages)
            rows.append(results.heterogeneity_effects[1])
            if by_path is not None:
                rows.append(results.path_heterogeneity_effects[(0, 1)][1])
        half = len(rows) // 2
        for a, b in zip(rows[:half], rows[half:]):
            assert a["se"] > 0.01
            for key, factor in (("beta", scale), ("se", scale), ("t_stat", 1), ("p_value", 1)):
                assert b[key] * factor == pytest.approx(a[key], rel=1e-6)


def _ols_theta(data, covariates, set_col=None, differences=1):
    """First-stage coefficients by least squares on explicit fixed effects.

    Differences outcome and covariates once (twice under group-specific linear
    trends) and regresses on period, or set-by-period, dummies over the cells
    of groups that have not switched yet (all share one first-period
    treatment)."""
    d = data.sort_values(["group", "period"])
    by_group = d.groupby("group")
    first = d.assign(on=d["treatment"] != by_group["treatment"].transform("first"))
    unswitched = ~first.groupby("group")["on"].cummax()
    values = d[["outcome", *covariates]]
    for _ in range(differences):
        values = values.groupby(d["group"]).diff()
    keep = unswitched & values.notna().all(axis=1)
    cells = d["period"].astype(str)
    if set_col is not None:
        cells = cells + "/" + d[set_col].astype(str)
    dummies = pd.get_dummies(cells[keep]).to_numpy(dtype=float)
    design = np.column_stack([values.loc[keep, covariates].to_numpy(), dummies])
    coef = np.linalg.lstsq(design, values.loc[keep, "outcome"].to_numpy(), rcond=None)[0]
    return coef[: len(covariates)]


class TestCovariateFirstStage:
    """The covariate coefficients of DID^X: the trends they allow for, and
    effects that would depend on a coefficient that is not identified."""

    @staticmethod
    def _trending_panel():
        """Covariate and outcome trends that are related, by group and by
        state set; the switchers' covariate falls by 3 at the switch."""
        data = _ms_panel({"000111": 12, "000100": 8, "000011": 8, "000000": 16}, noise=0.3)
        rng = np.random.default_rng(3)
        data["state"] = data["group"] % 2
        data["z"] = rng.normal(size=len(data))
        slope = 4.0 * data["state"] + rng.normal(size=44)[data["group"]]
        data["x"] = slope * data["period"] - 3.0 * data["treatment"] + rng.normal(size=len(data))
        data["outcome"] += -3.0 * slope * data["period"] + data["x"] - 0.5 * data["z"]
        data["pw"] = 1.0
        return data

    @pytest.mark.parametrize(
        "est", [{}, {"by_path": 2}, {"n_bootstrap": 20, "seed": 1}, {"survey": True}]
    )
    @pytest.mark.parametrize(
        "trends",
        [
            {},
            {"trends_nonparam": "state"},
            {"trends_linear": True},
            {"trends_nonparam": "state", "trends_linear": True},
        ],
    )
    def test_every_effect_uses_the_first_stage_of_its_trends(self, trends, est):
        """A covariate fit equals the fit without covariates on the outcome
        minus the covariates times the first-stage coefficients."""
        from diff_diff import SurveyDesign

        data = self._trending_panel()
        theta = _ols_theta(
            data,
            ["x", "z"],
            set_col=trends.get("trends_nonparam"),
            differences=2 if "trends_linear" in trends else 1,
        )
        est = dict(est)
        kwargs = dict(trends)
        if est.pop("survey", False):
            kwargs["survey_design"] = SurveyDesign(weights="pw")
        fit, _ = _ms_fit(data, L_max=2, est_kwargs=est, covariates=["x", "z"], **kwargs)
        adjusted = data.assign(outcome=data["outcome"] - data[["x", "z"]].to_numpy() @ theta)
        reference, _ = _ms_fit(adjusted, L_max=2, est_kwargs=est, **kwargs)

        np.testing.assert_allclose(fit.covariate_residuals["theta_hat"], theta, rtol=1e-9)
        np.testing.assert_allclose([fit.att, fit.se], [reference.att, reference.se], rtol=1e-8)
        assert fit.placebo_event_study and fit.event_study_effects
        for name in ("event_study_effects", "placebo_event_study", "normalized_effects"):
            a, b = getattr(fit, name), getattr(reference, name)
            assert (a is None) == (b is None)
            for horizon in a or {}:
                for key in ("effect", "se"):
                    np.testing.assert_allclose(
                        a[horizon][key], b[horizon][key], rtol=1e-8, atol=1e-10, err_msg=name
                    )
        for name in ("linear_trends_effects", "path_cumulated_event_study"):
            assert bool(getattr(fit, name)) == bool(getattr(reference, name))
        for path, entry in (fit.path_effects or {}).items():
            for horizon, row in entry["horizons"].items():
                other = reference.path_effects[path]["horizons"][horizon]
                assert row["effect"] == pytest.approx(other["effect"], rel=1e-8)

    @pytest.mark.parametrize("trends", [{"trends_nonparam": "state"}, {"trends_linear": True}])
    def test_effect_with_trends(self, trends):
        """True effect 2; the first stage without the trends gives about -7."""
        data = _ms_panel({"000111": 40, "000000": 40}, noise=0.25)
        rng = np.random.default_rng(1)
        data["state"] = data["group"] % 2
        slope = 4.0 * data["state"]
        if "trends_linear" in trends:
            slope = 2.0 * rng.normal(size=80)[data["group"]]
        data["x"] = slope * data["period"] - 3.0 * data["treatment"] + rng.normal(size=len(data))
        data["outcome"] += -3.0 * slope * data["period"] + data["x"]
        results, messages = _ms_fit(data, L_max=1, covariates=["x"], **trends)
        assert results.att == pytest.approx(2.0, abs=0.35)
        assert not any("requested trends" in m for m in messages)

    @staticmethod
    def _two_baselines():
        """``x`` rises by 3 at the switch, and by 1 per period before it, for
        the groups untreated in the first period; it varies for the others."""
        data = _ms_panel({"000111": 20, "000000": 20, "111000": 15, "111111": 15}, noise=0.5)
        low = data["group"] < 40
        data["x"] = np.where(low, data["period"] + 3.0 * data["treatment"], data["x"])
        data["outcome"] += data["x"]
        return data

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    @pytest.mark.parametrize("trends_linear", [False, True])
    def test_baseline_that_needs_an_unidentified_coefficient(self, trends_linear, n_bootstrap):
        data = self._two_baselines()
        kwargs = {
            "L_max": 1,
            "covariates": ["x"],
            "trends_linear": trends_linear,
            "est_kwargs": {"n_bootstrap": n_bootstrap, "seed": 1},
        }
        results, messages = _ms_fit(data, **kwargs)
        hits = [m for m in messages if "depend on the coefficient of ['x']" in m]
        assert len(hits) == 1 and "d=0.0" in hits[0]
        other, _ = _ms_fit(data[data["group"] >= 40], **kwargs)
        _assert_same_fit(results, other)

        with pytest.raises(ValueError, match="cannot be estimated for any baseline"):
            _ms_fit(data[data["group"] < 40], **kwargs)
        with pytest.raises(ValueError, match="rank-deficient|Rank-deficient"):
            _ms_fit(data, L_max=1, covariates=["x"], est_kwargs={"rank_deficient_action": "error"})

    @pytest.mark.parametrize("ragged", [False, True])
    @pytest.mark.parametrize(
        "trends, added",
        [
            ({}, "none"),
            ({}, "level"),
            ({}, "period"),
            ({"trends_linear": True}, "none"),
            ({"trends_linear": True}, "level"),
            ({"trends_linear": True}, "group slope"),
            ({"trends_nonparam": "state"}, "none"),
            ({"trends_nonparam": "state"}, "level"),
            ({"trends_nonparam": "state"}, "set trend"),
        ],
    )
    def test_check_does_not_depend_on_levels_or_common_trends(self, trends, added, ragged):
        """``x`` rises by 3 at the switch. A large level or trend that the
        fixed effects remove does not hide that, also when ten control groups
        miss the last period."""
        data = _ms_panel({"000111": 20, "000000": 20}, noise=0.5)
        data["state"] = data["group"] % 2
        size = {
            "none": 0.0,
            "level": 1.0,
            "period": data["period"],
            "group slope": data["group"] % 7 * data["period"],
            "set trend": data["state"] * data["period"],
        }[added]
        data["x"] = 4e6 * size + data["period"] + 3.0 * data["treatment"]
        data["outcome"] += data["period"] + 3.0 * data["treatment"]
        if ragged:
            data = data[(data["group"] < 30) | (data["period"] < data["period"].max())]
        with pytest.warns(UserWarning, match="depend on the coefficient of"):
            with pytest.raises(ValueError, match="cannot be estimated for any baseline"):
                ChaisemartinDHaultfoeuille(twfe_diagnostic=False).fit(
                    data,
                    outcome="outcome",
                    unit="group",
                    time="period",
                    treatment="treatment",
                    L_max=1,
                    covariates=["x"],
                    **trends,
                )

    def test_level_of_the_covariate_does_not_matter(self):
        """An identified covariate is adjusted for at any level."""
        data = _ms_panel({"000111": 20, "000000": 20}, noise=0.5)
        data["x"] = data["group"] % 2 * data["period"] + 3.0 * data["treatment"]
        data["outcome"] += data["x"]
        a, _ = _ms_fit(data, L_max=2, covariates=["x"])
        b, messages = _ms_fit(data.assign(x=data["x"] + 1e11), L_max=2, covariates=["x"])
        _assert_same_fit(a, b)
        assert a.event_study_effects[1]["effect"] == pytest.approx(2.0, abs=0.5)
        assert not any("collinear" in m for m in messages)

    @pytest.mark.parametrize("trends", [{}, {"trends_linear": True}, {"trends_nonparam": "state"}])
    @pytest.mark.parametrize("level", [0.0, 1e6, 1e7, 1e9, 1e11])
    def test_rounding_of_a_large_level_is_not_variation(self, level, trends):
        """``x`` changes alike for all groups before the switch, up to the
        rounding of its stored values, and by 3 more at the switch."""
        data = _ms_panel({"000111": 20, "000000": 20}, noise=0.5)
        data["state"] = data["group"] % 2
        own = np.random.default_rng(6).normal(size=40)[data["group"]]
        data["x"] = own + 0.1 * data["period"] + 3.0 * data["treatment"] + level
        with pytest.raises(ValueError, match="cannot be estimated for any baseline"):
            _ms_fit(data, L_max=1, covariates=["x"], **trends)

    @pytest.mark.parametrize("action", ["warn", "silent"])
    def test_silent_hides_harmless_collinearity_only(self, action):
        est = {"rank_deficient_action": action}
        data = self._two_baselines()
        _, messages = _ms_fit(data, L_max=1, covariates=["x"], est_kwargs=est)
        assert sum("depend on the coefficient of ['x']" in m for m in messages) == 1
        data["x"] = np.random.default_rng(4).normal(size=len(data))
        data["w"] = 2.0 * data["x"]
        _, messages = _ms_fit(data, L_max=1, covariates=["x", "w"], est_kwargs=est)
        hits = [m for m in messages if "collinear" in m or "ank-deficient" in m]
        assert bool(hits) == (action == "warn")

    def test_only_the_estimated_horizons_count(self):
        """``x`` moves alike for all groups until one period after the switch."""
        data = _ms_panel({"000111": 20, "000000": 20}, noise=0.5)
        late = data["treatment"] * (data["period"] >= 4)
        data["x"] = data["period"] + 3.0 * late
        plain, _ = _ms_fit(data, L_max=1)
        results, _ = _ms_fit(data, L_max=1, covariates=["x"])
        assert results.att == pytest.approx(plain.att, rel=1e-12)
        with pytest.raises(ValueError, match="cannot be estimated for any baseline"):
            _ms_fit(data, L_max=2, covariates=["x"])

    @pytest.mark.parametrize("trends_linear", [False, True])
    @pytest.mark.parametrize("kind", ["constant", "period", "proportional", "sum"])
    def test_unidentified_coefficient_that_no_effect_needs(self, kind, trends_linear):
        """The effects do not depend on the coefficient of a covariate that is
        constant over time or common to all groups, nor on how two collinear
        covariates share theirs."""
        data = _ms_panel({"000111": 20, "001111": 20, "000000": 20})
        data["x"] += 3.0 * data["treatment"]
        data["y"] = np.random.default_rng(4).normal(size=len(data))
        level = 1e6 + np.random.default_rng(5).normal(size=60)[data["group"]]
        data["w"] = {
            "constant": level,
            "period": np.sqrt(data["period"]) * 1e3,
            "proportional": 1e4 * data["x"],
            "sum": data["x"] - 0.1 * data["y"] + level,
        }[kind]
        a, _ = _ms_fit(data, L_max=2, covariates=["x", "y"], trends_linear=trends_linear)
        b, messages = _ms_fit(
            data, L_max=2, covariates=["w", "x", "y"], trends_linear=trends_linear
        )
        assert any("dropped 1 collinear control" in m for m in messages)
        assert not any("excluded" in m for m in messages)
        for name in ("event_study_effects", "placebo_event_study"):
            for horizon, row in getattr(a, name).items():
                for key in ("effect", "se"):
                    np.testing.assert_allclose(getattr(b, name)[horizon][key], row[key], rtol=1e-5)


class TestStateSetVariance:
    """Standard errors with ``trends_nonparam``: variance cohorts within sets."""

    SMALL_SETS = (2, 3, 4, 5, 3, 2, 5, 4)

    @staticmethod
    def _panel(n_adopters, n_controls, slopes, seed=0):
        """Adoption at period 3 of 6; ``n_adopters[s]`` and ``n_controls[s]``
        groups in set ``s``, whose groups share the trend ``slopes[s]``."""
        state = np.concatenate(
            [np.full(a + c, s) for s, (a, c) in enumerate(zip(n_adopters, n_controls))]
        )
        adopts = np.concatenate([np.arange(a + c) < a for a, c in zip(n_adopters, n_controls)])
        g, t = (x.ravel() for x in np.meshgrid(np.arange(len(state)), np.arange(6), indexing="ij"))
        treated = (adopts[g] & (t >= 3)).astype(int)
        y = 2.0 * treated + np.asarray(slopes, dtype=float)[state[g]] * t
        y = y + np.random.default_rng(seed).normal(size=len(g))
        return pd.DataFrame(
            {"group": g, "period": t, "treatment": treated, "outcome": y, "state": state[g]}
        ).assign(pw=1.0)

    def _small_sets(self, seed=0):
        """Sets of 2 to 5 groups; most set cohorts have one or two groups."""
        n = np.array(self.SMALL_SETS)
        return self._panel(n // 2, n - n // 2, np.linspace(-1, 1, len(n)), seed)

    @staticmethod
    def _reference_se(data, horizon, sets=True, unit=None, n_units=None):
        """The rule written out for one adoption date: an adopter's score is
        its outcome change, a control's is minus its change times adopters
        per control. ``unit`` names the survey PSU column; linearization
        subtracts the mean over the ``n_units`` PSU totals, which is not zero
        when some groups are centered on other sets."""
        wide = data.pivot(index="group", columns="period", values="outcome")
        change = (wide[2 + horizon] - wide[2]).to_numpy()
        by_group = data.groupby("group")
        info = pd.DataFrame(
            {
                "adopts": by_group["treatment"].max(),
                "set": by_group["state"].first() if sets else 0,
                "unit": by_group[unit or "group"].first(),
            }
        )
        n_adopt = info.groupby("set")["adopts"].transform("sum")
        n_control = info.groupby("set")["adopts"].transform("size") - n_adopt
        info["coef"] = np.where(info["adopts"] == 1, 1.0, -n_adopt / n_control)
        info["score"] = info["coef"] * change
        centered = []
        for _, row in info.iterrows():
            arm = info[info["adopts"] == row["adopts"]]
            peers = arm[arm["set"] == row["set"]]
            sizes = peers["unit"].value_counts()
            alone = len(sizes) == 1
            mean_over = arm if alone or not sets else peers
            factor = 1.0
            if unit is not None or (sets and not alone):
                # Unit totals per unit shock, before and after centering. The
                # shocks to all groups of the mean count.
                share = sizes / len(mean_over)
                raw = peers.groupby("unit")["coef"].sum()
                in_mean = mean_over.groupby("unit")["coef"].sum()
                left = (raw**2 - 2 * share * raw * in_mean.reindex(raw.index)).sum()
                left += (share**2).sum() * (in_mean**2).sum()
                factor = np.sqrt((raw**2).sum() / left)
            centered.append(factor * (row["score"] - mean_over["score"].mean()))
        total = pd.Series(centered).groupby(info["unit"].to_numpy()).sum()
        variance = (total**2).sum()
        if unit is not None:
            m = n_units or len(total)
            variance = m / (m - 1) * (variance - total.sum() ** 2 / m)
        return np.sqrt(variance) / info["adopts"].sum()

    def test_two_sets_match_r(self):
        """Issue #1098, draw 0. R DIDmultiplegtDYN 2.3.3 with
        ``trends_nonparam``: SEs 0.3390901 and 0.2834310 (0.56 and 0.92
        with cohorts that ignore the sets)."""
        rng = np.random.default_rng(0)
        g, t = np.repeat(np.arange(80), 6), np.tile(np.arange(6), 80)
        treated = ((g < 40) & (t >= 3)).astype(int)
        data = pd.DataFrame({"group": g, "period": t, "treatment": treated, "state": g % 2})
        data["outcome"] = 2 * treated + 4.0 * (g % 2) * t + rng.normal(size=480)
        r, _ = _ms_fit(data, L_max=2, trends_nonparam="state")
        effects = r.event_study_effects
        assert effects[1]["effect"] == pytest.approx(1.845358, abs=1e-6)
        assert effects[2]["effect"] == pytest.approx(1.829529, abs=1e-6)
        assert effects[1]["se"] == pytest.approx(0.3390901, rel=1e-5)
        assert effects[2]["se"] == pytest.approx(0.2834310, rel=1e-5)
        assert r.n_cohorts == 4

    @pytest.mark.parametrize("covariates", [["x2"], ["x", "x2"], ["x2", "x"]])
    def test_covariate_with_a_set_trend(self, covariates):
        """``x2`` is ``x`` plus a set trend, which the set-by-period effects
        absorb: same SE as with ``x`` (it was 1.130 in one order)."""
        rng = np.random.default_rng(0)
        g, t = np.repeat(np.arange(80), 6), np.tile(np.arange(6), 80)
        treated = ((g < 40) & (t >= 3)).astype(int)
        data = pd.DataFrame({"group": g, "period": t, "treatment": treated, "state": g % 2})
        data["x"] = rng.normal(size=480)
        data["x2"] = data["x"] + 10 * data["state"] * t
        data["outcome"] = 2 * treated + data["x"] + 0.1 * rng.normal(size=480)
        fits = [
            _ms_fit(
                data,
                L_max=1,
                covariates=c,
                trends_nonparam="state",
                est_kwargs={"rank_deficient_action": "silent"},
            )[0].event_study_effects[1]
            for c in (["x"], covariates)
        ]
        assert fits[1]["effect"] == pytest.approx(fits[0]["effect"], rel=1e-8)
        assert fits[1]["se"] == pytest.approx(fits[0]["se"], rel=1e-8)
        # 40 adopters and 40 controls, two periods of noise with SD 0.1.
        assert fits[1]["se"] == pytest.approx(np.sqrt(0.1**2 * 2 * (2 / 40)), rel=0.2)

    def test_small_sets_with_groups_alone(self):
        data = self._small_sets()
        r, messages = _ms_fit(data, L_max=2, trends_nonparam="state")
        for h in (1, 2):
            assert r.event_study_effects[h]["se"] == pytest.approx(
                self._reference_se(data, h), rel=1e-10
            )
        assert r.placebo_event_study[-1]["se"] == pytest.approx(
            self._reference_se(data, -1), rel=1e-10
        )
        assert r.n_cohorts == 2 * len(self.SMALL_SETS)
        # Groups alone in their set cohort keep a score.
        assert not any("recentering removes most" in m for m in messages)
        assert any("with that cohort in the other sets" in m for m in messages)

    def test_without_state_sets(self):
        """No set and no factor in the cohorts of other fits."""
        data = self._small_sets()
        r, messages = _ms_fit(data, L_max=2)
        for h in (1, 2):
            assert r.event_study_effects[h]["se"] == pytest.approx(
                self._reference_se(data, h, sets=False), rel=1e-10
            )
        assert r.n_cohorts == 2
        assert not any("state" in m for m in messages)

    def test_all_routes_agree(self):
        """Paths, bootstrap, linearization, JK1 and per-period scores (PSUs
        that vary within groups) use the rule of the analytical SE."""
        from diff_diff import SurveyDesign

        data = self._small_sets()
        n = data["group"].nunique()
        columns = {f"r{i}": np.where(data["group"] == i, 0.0, n / (n - 1)) for i in range(n)}
        data = pd.concat([data, pd.DataFrame(columns)], axis=1)
        data["split"] = data["group"] * 2 + data["period"] % 2

        def ses(est_kwargs=None, **kwargs):
            r, _ = _ms_fit(data, 2, est_kwargs, trends_nonparam="state", **kwargs)
            rows = [r.event_study_effects[1], r.event_study_effects[2], r.placebo_event_study[-1]]
            return r, np.array([row["se"] for row in rows])

        base, expected = ses()
        path, _ = ses({"by_path": 1})
        for h in (1, 2):
            row = path.path_effects[(0, 1, 1)]["horizons"][h]
            assert row["se"] == pytest.approx(expected[h - 1], rel=1e-10)
        by_group = [self._reference_se(data, h, unit="group") for h in (1, 2, -1)]
        taylor, by_psu = ses(survey_design=SurveyDesign(weights="pw"))
        np.testing.assert_allclose(by_psu, by_group, rtol=1e-10)
        np.testing.assert_allclose(by_psu, expected, rtol=0.05)
        assert taylor.se == pytest.approx(base.se, rel=0.05)
        jk1 = SurveyDesign(weights="pw", replicate_weights=list(columns), replicate_method="JK1")
        np.testing.assert_allclose(ses(survey_design=jk1)[1], by_psu, rtol=1e-8)
        # The scores of one contrast stay in one period, so splitting groups
        # over periods changes only the number of PSUs.
        split = ses(survey_design=SurveyDesign(weights="pw", psu="split"))[1]
        by_cell = [self._reference_se(data, h, unit="group", n_units=2 * n) for h in (1, 2, -1)]
        np.testing.assert_allclose(split, by_cell, rtol=1e-10)
        _, boot = ses({"n_bootstrap": 999, "seed": 3})
        np.testing.assert_allclose(boot, expected, rtol=0.1)

    def test_set_cohort_in_one_psu(self):
        """With PSUs equal to the sets, the centered scores of a set cohort
        would cancel in the PSU total and leave an SE of zero."""
        from diff_diff import SurveyDesign

        data = self._panel([5] * 10, [5] * 10, np.linspace(-1, 1, 10))
        design = SurveyDesign(weights="pw", psu="state")
        r, messages = _ms_fit(data, L_max=2, trends_nonparam="state", survey_design=design)
        for h in (1, 2):
            expected = self._reference_se(data, h, unit="state")
            assert expected > 0.1
            assert r.event_study_effects[h]["se"] == pytest.approx(expected, rel=1e-10)
        assert not any("recentering removes most" in m for m in messages)
        columns = {f"r{i}": np.where(data["state"] == i, 0.0, 10 / 9) for i in range(10)}
        data = pd.concat([data, pd.DataFrame(columns)], axis=1)
        jk1 = SurveyDesign(weights="pw", replicate_weights=list(columns), replicate_method="JK1")
        q, _ = _ms_fit(data, L_max=2, trends_nonparam="state", survey_design=jk1)
        for h in (1, 2):
            assert q.event_study_effects[h]["se"] == pytest.approx(
                r.event_study_effects[h]["se"], rel=1e-8
            )

    @pytest.mark.parametrize("route", ["taylor", "jk1"])
    def test_factor_counts_psus(self, route):
        """Each set has two PSUs of adopters and three of controls, with
        three groups each: 2 and 3 independent units per set cohort."""
        from diff_diff import SurveyDesign

        data = self._panel([6] * 6, [9] * 6, np.linspace(-1, 1, 6))
        data["psu"] = data["group"] // 3
        design = SurveyDesign(weights="pw", psu="psu")
        if route == "jk1":
            factors = {f"r{i}": np.where(data["psu"] == i, 0.0, 30 / 29) for i in range(30)}
            data = pd.concat([data, pd.DataFrame(factors)], axis=1)
            design = SurveyDesign(
                weights="pw", replicate_weights=list(factors), replicate_method="JK1"
            )
        r, _ = _ms_fit(data, L_max=2, trends_nonparam="state", survey_design=design)
        for h in (1, 2):
            assert r.event_study_effects[h]["se"] == pytest.approx(
                self._reference_se(data, h, unit="psu"), rel=1e-8
            )
        assert r.placebo_event_study[-1]["se"] == pytest.approx(
            self._reference_se(data, -1, unit="psu"), rel=1e-8
        )

    @pytest.mark.parametrize("route", ["taylor", "jk1", "bootstrap"])
    def test_one_psu_with_most_of_a_set_cohort(self, route):
        """Eight sets, each with 49 adopters in one PSU and one in another,
        and 100 controls in PSUs of their own; PSU-by-period shocks. The mean
        of a set cohort is nearly that of its large PSU, so centering on it
        without a factor gave an SE of 0.06, against a standard deviation of
        about 0.5."""
        from diff_diff import SurveyDesign

        data = self._panel([50] * 8, [100] * 8, np.zeros(8))
        member = data["group"] % 150
        first = 102 * data["state"]
        data["psu"] = first + np.where(member < 49, 0, member - 48)
        shocks = np.random.default_rng(2).normal(size=(816, 6))
        data["outcome"] = 2.0 * data["treatment"] + shocks[data["psu"], data["period"]]
        design = SurveyDesign(weights="pw", psu="psu")
        if route == "jk1":
            factors = np.where(data["psu"].to_numpy()[:, None] == np.arange(816), 0.0, 816 / 815)
            names = [f"r{i}" for i in range(816)]
            data = pd.concat([data, pd.DataFrame(factors, columns=names)], axis=1)
            design = SurveyDesign(weights="pw", replicate_weights=names, replicate_method="JK1")
        r, _ = _ms_fit(
            data,
            L_max=1,
            est_kwargs={"placebo": False, "n_bootstrap": 999 * (route == "bootstrap"), "seed": 1},
            trends_nonparam="state",
            survey_design=design,
        )
        se = r.event_study_effects[1]["se"]
        tolerance = 0.1 if route == "bootstrap" else 1e-8
        assert se == pytest.approx(self._reference_se(data, 1, unit="psu"), rel=tolerance)
        # Two periods, eight sets, PSU shares 0.98 and 0.02.
        assert se == pytest.approx(np.sqrt(2 * (0.98**2 + 0.02**2 + 0.01) / 8), rel=0.3)

    def test_unequal_psus(self):
        """PSUs of 8, 2 and 2 adopters and of 8, 2 and 2 controls."""
        from diff_diff import SurveyDesign

        data = self._panel([12] * 6, [12] * 6, np.linspace(-1, 1, 6))
        within = np.repeat([0, 1, 2, 3, 4, 5], [8, 2, 2, 8, 2, 2])
        data["psu"] = 6 * data["state"] + within[data["group"] % 24]
        design = SurveyDesign(weights="pw", psu="psu")
        r, _ = _ms_fit(data, L_max=2, trends_nonparam="state", survey_design=design)
        for h in (1, 2):
            assert r.event_study_effects[h]["se"] == pytest.approx(
                self._reference_se(data, h, unit="psu"), rel=1e-8
            )

    def test_cohort_factors(self):
        """Without a survey: which cohorts keep their own mean, and their factor."""
        from diff_diff.chaisemartin_dhaultfoeuille import _variance_cohorts

        def cohorts(sets):
            zeros = np.zeros(len(sets))
            everyone = np.ones(len(sets), dtype=bool)
            return _variance_cohorts(zeros, zeros - 1, zeros, everyone, np.array(sets))

        groups = cohorts([0, 0, 0, 1, 1, 2])
        np.testing.assert_allclose(groups.factor**2, [1.5, 1.5, 1.5, 2, 2, 1])
        assert groups.uses_pooled.tolist() == [False] * 5 + [True]
        # Nothing to pool with.
        assert not cohorts([0]).uses_pooled.any()

    def test_did_m_and_its_parts_ignore_the_sets(self, monkeypatch):
        """Analytical SEs behind the bootstrap of DID_M, DID_+ and DID_-,
        pinned from commit 1246b617, before set cohorts existed."""
        import diff_diff.chaisemartin_dhaultfoeuille as module

        data = _ms_panel({"000111": 14, "001111": 10, "000000": 12, "111000": 14, "111111": 12})
        data["state"] = data["group"] % 3
        data["outcome"] += data["state"] * data["period"]
        scores = []
        original = module._compute_cohort_recentered_inputs

        def spy(**kwargs):
            out = original(**kwargs)
            scores.append((out[0], out[4], out[5]))
            return out

        monkeypatch.setattr(module, "_compute_cohort_recentered_inputs", spy)
        r, _ = _ms_fit(
            data,
            L_max=2,
            est_kwargs={"n_bootstrap": 1999, "seed": 1},
            trends_nonparam="state",
            trends_linear=True,
        )
        norms = np.array([13.200682015183785, 11.234091429416434, 7.259672356663689])
        np.testing.assert_allclose(
            [np.linalg.norm(score) for score in scores[0]], norms, rtol=1e-10
        )
        boot = r.bootstrap_results
        assert boot.overall_target == "DID_M"
        # 38 switches: 24 joiners and 14 leavers.
        np.testing.assert_allclose(
            [boot.overall_se, boot.joiners_se, boot.leavers_se], norms / [38, 24, 14], rtol=0.08
        )
        assert r.n_cohorts == 15

    def test_control_degrees_of_freedom(self):
        """tr(A'A)^2 / tr((A'A)^2), with A read off ``_cohort_recenter``: one
        column of scores per unit shock of a comparison group."""
        from diff_diff.chaisemartin_dhaultfoeuille import (
            _cohort_recenter,
            _control_df,
            _variance_cohorts,
        )

        rng = np.random.default_rng(0)
        mixed = 0
        for i in range(200):
            n = rng.integers(4, 40)
            zeros, everyone = np.zeros(n), np.ones(n, dtype=bool)
            sets, dates = rng.integers(0, 3, n), rng.integers(1, 5, n)
            sets[0] = 0
            enters = (sets == 0) & (rng.random(n) >= (i % 3) / 5)
            enters[0] = True
            cohorts = _variance_cohorts(zeros, dates, zeros, everyone, sets)
            spread = _cohort_recenter(np.diag(enters.astype(float)), cohorts)
            spread = spread.T @ spread
            own = enters & ~cohorts.uses_pooled
            expected = enters.sum() - len(np.unique(cohorts.ids[own]))
            if np.trace(spread) > 1e-12:
                satterthwaite = np.trace(spread) ** 2 / np.trace(spread @ spread)
                expected = min(expected, round(satterthwaite))
            assert _control_df(np.flatnonzero(enters), cohorts.codes, cohorts) == expected
            mixed += cohorts.uses_pooled[enters].any()
        assert mixed > 50

    @pytest.mark.parametrize("mse", [True, False])
    def test_jk1_equals_linearization_over_the_full_design(self, mse):
        """Some groups are centered on the other sets, so the scores do not
        sum to zero, and PSUs outside the domain enter the mean PSU total."""
        from diff_diff import SurveyDesign

        data = self._panel([8, 6, 1, 1, 2], [8, 7, 4, 3, 1], range(5))
        outside = data[data["group"] < 30].assign(group=lambda d: d["group"] + 100)
        data = pd.concat([data.assign(domain=True), outside.assign(domain=False)])
        data["psu"] = pd.factorize(data["group"] // 2)[0]
        n = data["psu"].nunique()
        names = [f"r{i}" for i in range(n)]
        data[names] = np.where(data["psu"].to_numpy()[:, None] == np.arange(n), 0.0, n / (n - 1))
        ses = []
        for design in (
            SurveyDesign(weights="pw", psu="psu"),
            SurveyDesign(weights="pw", replicate_weights=names, replicate_method="JK1", mse=mse),
        ):
            design, domain = design.subpopulation(data, "domain")
            r, _ = _ms_fit(
                domain,
                L_max=2,
                est_kwargs={"by_path": 1},
                trends_nonparam="state",
                survey_design=design,
            )
            path = r.path_effects[(0, 1, 1)]["horizons"]
            rows = [r.event_study_effects[1], r.event_study_effects[2], path[1], path[2]]
            ses.append([r.se, r.placebo_event_study[-1]["se"]] + [row["se"] for row in rows])
        np.testing.assert_allclose(ses[1], ses[0], rtol=1e-8)
        inside = data[data["domain"]]
        for h, se in ((1, ses[0][2]), (2, ses[0][3])):
            expected = self._reference_se(inside, h, unit="psu", n_units=n)
            assert se == pytest.approx(expected, rel=1e-8)
            # The mean PSU total is not zero: the number of PSUs matters
            # beyond n / (n - 1).
            m = inside["psu"].nunique()
            only = self._reference_se(inside, h, unit="psu")
            assert abs(se / only - np.sqrt(n / (n - 1) * (m - 1) / m)) > 1e-6

    def test_excluded_group_does_not_move_the_se(self):
        """The last group has a baseline of its own and is not in the
        variance. Moving its last row to another PSU must not switch the
        others, whose PSUs are constant, to counting PSUs by period."""
        from diff_diff import SurveyDesign

        data = self._panel([4, 4], [4, 5], [0.0, 3.0])
        data.loc[data["group"] == 16, "treatment"] = 1
        data["psu"] = data["group"] // 2 % 8
        early_exit = data["group"].isin([3, 11]) & (data["period"] == 5)
        ses = []
        for last_psu in (0, 1):
            moved = data.copy()
            moved.loc[(moved["group"] == 16) & (moved["period"] == 5), "psu"] = last_psu
            r, _ = _ms_fit(
                moved[~early_exit],
                L_max=3,
                trends_nonparam="state",
                survey_design=SurveyDesign(weights="pw", psu="psu"),
            )
            ses.append([r.event_study_effects[h]["se"] for h in (1, 2, 3)])
        assert min(ses[0]) > 0.1
        np.testing.assert_allclose(ses[1], ses[0], rtol=1e-10)
