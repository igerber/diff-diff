"""Tests for ``diff_diff.diagnostic_report.DiagnosticReport``.

Covers:
- Schema contract: every top-level key always present, stable enum values.
- Applicability matrix: per-estimator ``applicable_checks`` property.
- JSON round-trip.
- ``precomputed=`` passthrough (sensitivity).
- Pre-trends verdict thresholds (three bins).
- Power-aware tier thresholds (three bins + fallback).
- DEFF reads from ``survey_metadata`` when present.
- EfficientDiD ``hausman_pretest`` pathway.
- SDiD / TROP native diagnostics.
- Error-doesn't-break-report (diagnostic raises -> section records error).
"""

from __future__ import annotations

import json
import warnings
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from legacy_surface import legacy_standin

import diff_diff as dd
from diff_diff import (
    CallawaySantAnna,
    DiagnosticReport,
    DiagnosticReportResults,
    DifferenceInDifferences,
    EfficientDiD,
    SyntheticControl,
    SyntheticDiD,
    TwoWayFixedEffects,
    generate_did_data,
    generate_factor_data,
    generate_staggered_data,
)
from diff_diff.diagnostic_report import (
    DIAGNOSTIC_REPORT_SCHEMA_VERSION,
    _power_tier,
    _pt_verdict,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
_TOP_LEVEL_KEYS = {
    "schema_version",
    "estimator",
    "design",
    "headline_metric",
    "target_parameter",
    "design_reconciliation",
    "parallel_trends",
    "pretrends_power",
    "sensitivity",
    "placebo",
    "bacon",
    "design_effect",
    "heterogeneity",
    "epv",
    "estimator_native_diagnostics",
    "skipped",
    "warnings",
    "overall_interpretation",
    "next_steps",
}

_STATUS_ENUM = {
    "ran",
    "skipped",
    "error",
    "not_applicable",
    "not_run",
    "computed",
}


@pytest.fixture(scope="module")
def did_fit():
    warnings.filterwarnings("ignore")
    df = generate_did_data(n_units=80, n_periods=4, treatment_effect=1.5, seed=7)
    did = DifferenceInDifferences().fit(df, outcome="outcome", treatment="treated", post="post")
    return did, df


@pytest.fixture(scope="module")
def twfe_fit():
    """Static TwoWayFixedEffects fit (a scalar DiDResults) on the same panel: the
    successor fixture for the generic report tests (4.0 cut, PR 4c-i)."""
    warnings.filterwarnings("ignore")
    df = generate_did_data(n_units=80, n_periods=8, treatment_effect=1.5, seed=7)
    fit = TwoWayFixedEffects().fit(
        df, outcome="outcome", treatment="treated", unit="unit", post="post"
    )
    return fit, df


@pytest.fixture(scope="module")
def cs_fit():
    warnings.filterwarnings("ignore")
    sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
    # Use base_period='universal' so HonestDiD sensitivity can run on this
    # fixture. CS's default is 'varying', which DR now skips with a
    # methodology-critical reason (Rambachan-Roth bounds are not valid for
    # interpretation on consecutive-comparison pre-periods). See the
    # round-5 CI review on PR #318.
    # 4.0: no fit-time surface - DR derives the event study via
    # results.aggregate("event_study") (the default route).
    cs = CallawaySantAnna(base_period="universal").fit(
        sdf,
        outcome="outcome",
        unit="unit",
        time="period",
        first_treat="first_treat",
    )
    return cs, sdf


@pytest.fixture(scope="module")
def cs_raw_fit(cs_fit):
    """The RAW-FIELD route: ``cs_fit`` with the 3.x fit-time fields populated by
    hand from the container (the legacy-pickle shape). DR reads the raw field
    FIRST, so this is the precedence-route fixture."""
    cs, sdf = cs_fit
    raw = legacy_standin(cs)
    assert raw.event_study_effects is not None
    return raw, sdf


@pytest.fixture(scope="module")
def edid_fit():
    warnings.filterwarnings("ignore")
    sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
    edid = EfficientDiD().fit(
        sdf, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
    )
    return edid, sdf


@pytest.fixture(scope="module")
def sdid_fit():
    warnings.filterwarnings("ignore")
    fdf = generate_factor_data(n_units=25, n_pre=8, n_post=4, n_treated=4, seed=11)
    sdid = SyntheticDiD().fit(fdf, outcome="outcome", unit="unit", time="period", treatment="treat")
    return sdid, fdf


def _scm_panel(n_donors=4, T=8, T0=6, effect=3.0, seed=0):
    """Small balanced SCM panel: treated = convex mix of two donors + post effect."""
    rng = np.random.default_rng(seed)
    years = list(range(2000, 2000 + T))
    donors = {
        j: rng.normal(10, 2) + rng.normal(0, 0.3) * np.arange(T) + rng.normal(0, 0.15, T)
        for j in range(n_donors)
    }
    treated = 0.6 * donors[0] + 0.4 * donors[1] + rng.normal(0, 0.08, T)
    treated[T0:] += effect
    rows = []
    for j in range(n_donors):
        for t in range(T):
            rows.append({"unit": f"d{j}", "year": years[t], "y": donors[j][t], "treated": 0})
    for t in range(T):
        rows.append({"unit": "treated", "year": years[t], "y": treated[t], "treated": int(t >= T0)})
    return pd.DataFrame(rows)


@pytest.fixture  # function-scoped: some tests run in_space_placebo(), which mutates the result
def scm_fit():
    df = _scm_panel(n_donors=4)
    # Cheap optimizer settings keep the pure-Python fixture fast; the report path,
    # not solver accuracy, is what these tests exercise. Scope the warning
    # suppression to this call via catch_warnings() so it does not mutate the
    # global filter state for later tests in the same worker.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SyntheticControl(
            seed=0,
            n_starts=1,
            optimizer_options={"maxiter": 50},
        ).fit(df, "y", "treated", "unit", "year")
    return res, df


# ---------------------------------------------------------------------------
# Schema contract
# ---------------------------------------------------------------------------
class TestSchemaContract:
    """The AI-legible schema is the public promise. These tests lock it down."""

    def test_every_top_level_key_present_did(self, did_fit):
        fit, df = did_fit
        dr = DiagnosticReport(fit, data=df, outcome="outcome", treatment="treated", time="post")
        schema = dr.to_dict()
        assert set(schema.keys()) == _TOP_LEVEL_KEYS

    def test_every_top_level_key_present_cs(self, cs_fit):
        fit, sdf = cs_fit
        schema = DiagnosticReport(
            fit,
            data=sdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        ).to_dict()
        assert set(schema.keys()) == _TOP_LEVEL_KEYS

    def test_every_top_level_key_present_sdid(self, sdid_fit):
        fit, _ = sdid_fit
        schema = DiagnosticReport(fit).to_dict()
        assert set(schema.keys()) == _TOP_LEVEL_KEYS

    def test_schema_version_constant(self, twfe_fit):
        fit, _ = twfe_fit
        schema = DiagnosticReport(fit).to_dict()
        assert schema["schema_version"] == DIAGNOSTIC_REPORT_SCHEMA_VERSION
        assert DIAGNOSTIC_REPORT_SCHEMA_VERSION == "4.0"

    def test_all_statuses_use_closed_enum(self, cs_fit):
        fit, sdf = cs_fit
        schema = DiagnosticReport(
            fit,
            data=sdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        ).to_dict()
        for key in [
            "parallel_trends",
            "pretrends_power",
            "sensitivity",
            "placebo",
            "bacon",
            "design_effect",
            "heterogeneity",
            "epv",
            "estimator_native_diagnostics",
        ]:
            section = schema.get(key)
            assert isinstance(section, dict), f"{key} missing"
            assert (
                section.get("status") in _STATUS_ENUM
            ), f"{key}.status = {section.get('status')!r} not in {_STATUS_ENUM}"

    def test_json_round_trip_twfe(self, twfe_fit):
        fit, _ = twfe_fit
        dr = DiagnosticReport(fit)
        dumped = json.dumps(dr.to_dict())
        assert len(dumped) > 0
        round = json.loads(dumped)
        assert round["schema_version"] == DIAGNOSTIC_REPORT_SCHEMA_VERSION

    def test_json_round_trip_sdid(self, sdid_fit):
        fit, _ = sdid_fit
        dumped = json.dumps(DiagnosticReport(fit).to_dict())
        assert len(dumped) > 0


# ---------------------------------------------------------------------------
# Applicability matrix
# ---------------------------------------------------------------------------
class TestApplicabilityMatrix:
    """Per-estimator applicability set filtered by instance state + options."""

    def test_did_without_data_skips_pt(self, did_fit):
        fit, _ = did_fit
        dr = DiagnosticReport(fit)  # no data
        assert "parallel_trends" not in dr.applicable_checks
        assert "parallel_trends" in dr.skipped_checks
        reason = dr.skipped_checks["parallel_trends"]
        assert "data" in reason.lower()

    def test_did_with_data_runs_pt(self, did_fit):
        fit, df = did_fit
        dr = DiagnosticReport(fit, data=df, outcome="outcome", treatment="treated", time="post")
        assert "parallel_trends" in dr.applicable_checks

    def test_did_with_data_but_no_column_kwargs_skips_pt(self, did_fit):
        """Round-11 regression: ``applicable_checks`` must match the
        runner's full argument contract. 2x2 PT needs ``data`` AND
        ``outcome`` / ``time`` / ``treatment`` — not just ``data``."""
        fit, df = did_fit
        dr = DiagnosticReport(fit, data=df)  # missing column kwargs
        assert "parallel_trends" not in dr.applicable_checks
        reason = dr.skipped_checks["parallel_trends"]
        assert "outcome" in reason
        assert "time" in reason
        assert "treatment" in reason

    def test_bacon_applicability_requires_all_column_kwargs(self, cs_fit):
        """Round-11 regression: Bacon needs the full ``outcome`` / ``time``
        / ``unit`` / ``first_treat`` contract from ``BaconDecomposition.fit``."""
        fit, sdf = cs_fit
        dr = DiagnosticReport(
            fit,
            data=sdf,
            first_treat="first_treat",
            # intentionally omit outcome / time / unit
        )
        assert "bacon" not in dr.applicable_checks
        reason = dr.skipped_checks["bacon"]
        assert "outcome" in reason or "time" in reason or "unit" in reason

    def test_cs_runs_pt_and_power_and_sensitivity(self, cs_fit):
        fit, _ = cs_fit
        dr = DiagnosticReport(fit)
        applicable = set(dr.applicable_checks)
        assert "parallel_trends" in applicable
        assert "pretrends_power" in applicable
        assert "sensitivity" in applicable

    def test_cs_runs_heterogeneity(self, cs_fit):
        fit, sdf = cs_fit
        dr = DiagnosticReport(
            fit,
            data=sdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        )
        applicable = set(dr.applicable_checks)
        assert "heterogeneity" in applicable
        assert "bacon" in applicable
        assert "parallel_trends" in applicable

    def test_sdid_has_estimator_native(self, sdid_fit):
        fit, _ = sdid_fit
        dr = DiagnosticReport(fit)
        assert "estimator_native" in dr.applicable_checks

    def test_run_opt_outs_move_checks_to_skipped(self, cs_fit):
        fit, _ = cs_fit
        dr = DiagnosticReport(fit, run_sensitivity=False)
        assert "sensitivity" not in dr.applicable_checks
        assert dr.skipped_checks["sensitivity"].startswith("run_sensitivity=False")

    def test_placebo_is_reserved_and_skipped(self, did_fit):
        """Placebo is always in _CHECK_NAMES, always skipped in MVP.

        Round-26 P3: tightened from ``status in {"skipped",
        "not_applicable"}`` to exact ``status == "skipped"`` because
        both REPORTING.md §MVP scope and the implementation
        (``_compute_applicable_checks`` always seeds ``"placebo"`` into
        ``skipped``) now pin the MVP contract to a single value.
        """
        fit, df = did_fit
        dr = DiagnosticReport(fit, data=df, outcome="outcome", treatment="treated", time="post")
        placebo_section = dr.to_dict()["placebo"]
        assert placebo_section["status"] == "skipped"
        assert isinstance(placebo_section.get("reason"), str) and placebo_section["reason"]


# ---------------------------------------------------------------------------
# Precomputed passthrough
# ---------------------------------------------------------------------------
class TestPrecomputed:
    def test_precomputed_sensitivity_is_used_verbatim(self, cs_fit):
        fit, _ = cs_fit

        # Construct a minimal SensitivityResults-shaped object the formatter recognizes.
        class _FakeSens:
            M_values = np.array([0.5, 1.0])
            bounds = [(0.1, 2.0), (-0.2, 2.5)]
            robust_cis = [(0.05, 2.1), (-0.3, 2.6)]
            breakdown_M = 0.75
            method = "relative_magnitude"
            original_estimate = 1.0
            original_se = 0.2
            alpha = 0.05

        fake = _FakeSens()
        with patch("diff_diff.honest_did.HonestDiD.sensitivity_analysis") as mock:
            dr = DiagnosticReport(fit, precomputed={"sensitivity": fake})
            dr.to_dict()
            mock.assert_not_called()
        schema = dr.to_dict()
        assert schema["sensitivity"]["status"] == "ran"
        assert schema["sensitivity"]["breakdown_M"] == 0.75

    def test_precomputed_pretrends_power_parity_with_default_path(self, cs_fit):
        """Round-20 P1 regression: ``precomputed={"pretrends_power": ...}``
        must apply the same covariance-source annotation and conservative
        diagonal-fallback downgrade as ``_check_pretrends_power``. Otherwise
        the same fit can be labeled ``well_powered`` through the precomputed
        path and ``moderately_powered`` through the default path.
        """
        from diff_diff.pretrends import compute_pretrends_power

        fit, data = cs_fit

        # Precompute the power result from the same fit's event-study
        # container (4.0: the consumer takes the post-fit container). The
        # compute function records ``covariance_source`` and populates
        # ``original_results`` on the output for DR's precomputed adapter.
        es = fit.aggregate("event_study")
        pp = compute_pretrends_power(es, alpha=0.05, target_power=0.80, violation_type="linear")
        assert getattr(pp, "original_results", None) is es
        assert pp.covariance_source == "full_pre_period_vcov"

        dr_default = DiagnosticReport(fit, data=data).to_dict()
        dr_precomputed = DiagnosticReport(
            fit, data=data, precomputed={"pretrends_power": pp}
        ).to_dict()

        default_block = dr_default["pretrends_power"]
        precomp_block = dr_precomputed["pretrends_power"]

        # Both paths are "ran"; the precomputed path flags itself with
        # ``precomputed=True`` while the default path sets ``method=
        # compute_pretrends_power``.
        assert default_block["status"] == "ran"
        assert precomp_block["status"] == "ran"
        assert precomp_block.get("precomputed") is True

        # Tier and covariance_source must agree across paths so downstream
        # BR prose does not diverge based on which path produced the block.
        assert default_block["tier"] == precomp_block["tier"]
        assert default_block["covariance_source"] == precomp_block["covariance_source"]

    def test_precomputed_wald_on_singular_covariance_is_skipped(self, cs_fit):
        """A Wald PreTrendsPower result on a numerically singular covariance
        has no defined pretest: the section is ``skipped`` with the reason,
        and BusinessReport prints no NaN. The check reads the stored
        covariance, so a result with a finite (stale) MDV is skipped too."""
        import dataclasses

        from pretrends_panels import singular_event_study

        from diff_diff import BusinessReport
        from diff_diff.pretrends import compute_pretrends_power

        fit, data = cs_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pp = compute_pretrends_power(singular_event_study(), pretest_form="wald")
        assert np.isnan(pp.mdv)

        for obj in (pp, dataclasses.replace(pp, mdv=0.5, power=0.9)):
            block = DiagnosticReport(
                fit, data=data, precomputed={"pretrends_power": obj}
            ).to_dict()["pretrends_power"]
            assert block["status"] == "skipped"
            assert "numerically singular" in block["reason"]

        br = BusinessReport(fit, data=data, precomputed={"pretrends_power": pp})
        assert br.to_dict()["pre_trends"]["status"] == "computed"
        text = br.full_report()
        assert "nan" not in text.lower()
        assert "Pre-trends power not computed: Wald pre-trends test is undefined" in text
        assert "numerically singular" in text

        # Also when the parallel-trends check itself is skipped.
        dr = DiagnosticReport(
            fit, data=data, run_parallel_trends=False, precomputed={"pretrends_power": pp}
        )
        br_skip = BusinessReport(fit, data=data, diagnostics=dr)
        assert br_skip.to_dict()["pre_trends"]["status"] != "computed"
        text = br_skip.full_report()
        assert "nan" not in text.lower()
        assert "Pre-trends power not computed: Wald pre-trends test is undefined" in text

    def test_precomputed_pretrends_power_persisted_full_vcov_no_downgrade(self):
        """PR-B R3+R4 regression: a precomputed ``PreTrendsPowerResults``
        carrying ``covariance_source='full_pre_period_vcov'`` (the value
        ``compute_pretrends_power`` records post-PR-B) must NOT be
        downgraded by ``DiagnosticReport``. Locks the new contract that
        full-VCV CS / SA fits keep their ``well_powered`` tier.
        """
        from diff_diff.pretrends import PreTrendsPowerResults

        class _CSStub:
            att = 1.0
            se = 0.25
            t_stat = 4.0
            p_value = 0.001
            conf_int = (0.5, 1.5)
            alpha = 0.05
            n_obs = 400
            n_treated = 80
            n_control = 320
            survey_metadata = None
            event_study_effects = None
            event_study_vcov = np.eye(3)
            event_study_vcov_index = {-2: 0, -1: 1, 0: 2}

        stub = _CSStub()
        stub.__class__.__name__ = "CallawaySantAnnaResults"

        pp = PreTrendsPowerResults(
            power=0.80,
            mdv=0.1,
            violation_magnitude=0.1,
            violation_type="linear",
            alpha=0.05,
            target_power=0.80,
            n_pre_periods=2,
            test_statistic=np.nan,
            critical_value=1.96,
            noncentrality=np.nan,
            pre_period_effects=np.zeros(2),
            pre_period_ses=np.ones(2),
            vcov=np.eye(2),
            original_results=stub,
            covariance_source="full_pre_period_vcov",
        )

        dr = DiagnosticReport(stub, precomputed={"pretrends_power": pp})
        block = dr.to_dict()["pretrends_power"]
        assert block["status"] == "ran"
        assert block["covariance_source"] == "full_pre_period_vcov"
        assert block["tier"] == "well_powered"

    def test_precomputed_pretrends_power_legacy_missing_field_still_downgraded(self):
        """R4 regression: legacy ``PreTrendsPowerResults`` pre-PR-B has no
        ``covariance_source`` field. We cannot tell from the source-fit
        object whether the stored power was computed from full Σ_22 or
        from the diag fallback (PR-A behavior was diag even when
        ``event_study_vcov`` was attached). The adapter MUST treat the
        missing-field case as legacy-ambiguous and apply the conservative
        downgrade — otherwise an old serialized CS result silently
        upgrades to ``well_powered``.

        Pairs with the
        ``test_precomputed_pretrends_power_persisted_full_vcov_no_downgrade``
        positive case to lock both legs of the legacy-fallback contract.
        """

        # Minimal CS-shaped stub with full vcov populated.
        class _CSStub:
            att = 1.0
            se = 0.25
            t_stat = 4.0
            p_value = 0.001
            conf_int = (0.5, 1.5)
            alpha = 0.05
            n_obs = 400
            n_treated = 80
            n_control = 320
            survey_metadata = None
            event_study_effects = None
            event_study_vcov = np.eye(3)
            event_study_vcov_index = {-2: 0, -1: 1, 0: 2}

        stub = _CSStub()
        stub.__class__.__name__ = "CallawaySantAnnaResults"

        class _LegacyPPStub:
            mdv = 0.1
            violation_type = "linear"
            alpha = 0.05
            target_power = 0.80
            violation_magnitude = 0.1
            power = 0.80
            n_pre_periods = 2
            original_results = stub
            # No covariance_source attribute — simulates an old serialized
            # PreTrendsPowerResults from a pre-PR-B fit.

        dr = DiagnosticReport(stub, precomputed={"pretrends_power": _LegacyPPStub()})
        block = dr.to_dict()["pretrends_power"]
        assert block["status"] == "ran"
        # Legacy-ambiguous → conservative sentinel + downgrade applies.
        assert block["covariance_source"] == "diag_fallback_available_full_vcov_unused"
        assert block["tier"] == "moderately_powered"

    def test_precomputed_pretrends_power_consumes_persisted_cov_source(self):
        """PR-B R3 regression: the precomputed adapter must prefer the
        ``covariance_source`` recorded on ``PreTrendsPowerResults`` over
        the legacy type-based inference. Demonstrates the architectural
        fix the R3 codex review called out (provenance should be recorded
        on the result, not re-inferred from result type each time).

        Constructs a stub fit whose source-side type-based inference would
        produce the LEGACY conservative downgrade label
        ``diag_fallback_available_full_vcov_unused`` — and verifies that
        the explicit persisted ``full_pre_period_vcov`` label wins,
        keeping the ``well_powered`` tier. The legacy fallback only
        activates when the persisted field is missing or ``"unknown"``.
        """
        from diff_diff.pretrends import PreTrendsPowerResults

        class _CSStub:
            att = 1.0
            se = 0.25
            t_stat = 4.0
            p_value = 0.001
            conf_int = (0.5, 1.5)
            alpha = 0.05
            n_obs = 400
            n_treated = 80
            n_control = 320
            survey_metadata = None
            event_study_effects = None
            event_study_vcov = np.eye(3)
            event_study_vcov_index = {-2: 0, -1: 1, 0: 2}

        stub = _CSStub()
        stub.__class__.__name__ = "CallawaySantAnnaResults"

        pp = PreTrendsPowerResults(
            power=0.80,
            mdv=0.1,
            violation_magnitude=0.1,
            violation_type="linear",
            alpha=0.05,
            target_power=0.80,
            n_pre_periods=2,
            test_statistic=np.nan,
            critical_value=1.96,
            noncentrality=np.nan,
            pre_period_effects=np.zeros(2),
            pre_period_ses=np.ones(2),
            vcov=np.eye(2),
            original_results=stub,
            covariance_source="full_pre_period_vcov",
        )

        dr = DiagnosticReport(stub, precomputed={"pretrends_power": pp})
        block = dr.to_dict()["pretrends_power"]
        assert block["covariance_source"] == "full_pre_period_vcov"
        assert block["tier"] == "well_powered"

    def test_precomputed_parallel_trends_bypasses_applicability_gate(self, cs_fit):
        """Round-22 P1 regression: ``precomputed["parallel_trends"]`` was
        documented as supported but ``_instance_skip_reason`` skipped the
        PT check on applicability grounds (missing raw panel / columns
        for the event-study replay, non-replayable EfficientDiD fits,
        etc.) BEFORE the precomputed runner could fire. The fix
        short-circuits the gate when the precomputed key is present so
        advertised passthroughs actually land on the runner.
        """
        fit, _ = cs_fit
        precomputed_pt = {
            "status": "ran",
            "method": "event_study",
            "joint_p_value": 0.42,
            "n_pre_periods": 3,
            "verdict": "no_detected_violation",
        }

        # Without passing ``data`` + column kwargs, the applicability
        # gate would previously have marked PT as skipped. With the
        # precomputed override, it must land on the formatter instead.
        dr = DiagnosticReport(fit, precomputed={"parallel_trends": precomputed_pt})
        pt_block = dr.to_dict()["parallel_trends"]
        assert pt_block["status"] == "ran", (
            f"precomputed parallel_trends must bypass the applicability gate. "
            f"Got status={pt_block.get('status')}, reason={pt_block.get('reason')}"
        )

    def test_precomputed_parallel_trends_preserves_schema_shaped_joint_p(self, cs_fit):
        """Round-23 P1 regression: schema-shaped PT dicts with
        ``joint_p_value`` (the key emitted by the default DR path and
        the shape users are most likely to replay from one DR to
        another) must land on ``joint_p_value`` in the output, not
        silently fall through to ``None``. Prior formatter read only
        ``p_value``, so a dict with ``joint_p_value=0.42`` was
        degraded to ``joint_p_value=None`` / ``verdict="inconclusive"``.
        """
        fit, _ = cs_fit
        dr = DiagnosticReport(
            fit,
            precomputed={
                "parallel_trends": {
                    "joint_p_value": 0.42,
                    "test_statistic": 5.6,
                    "df": 3,
                    "method": "hausman",
                }
            },
        )
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"
        assert pt["method"] == "hausman"
        assert (
            pt["joint_p_value"] == 0.42
        ), f"joint_p_value must survive formatting; got {pt.get('joint_p_value')}"
        assert pt["test_statistic"] == 5.6
        assert pt["df"] == 3
        # Verdict must be derived from the surviving p-value, not None.
        assert pt["verdict"] != "inconclusive"

    def test_precomputed_parallel_trends_accepts_native_hausman_result(self, cs_fit):
        """Round-23 P1 regression: ``_pt_hausman`` tells users with
        non-replayable EfficientDiD fits to pass a precomputed pretest
        result, but the formatter previously rejected non-dict inputs
        outright. The ``HausmanPretestResult`` dataclass — the exact
        object ``EfficientDiD.hausman_pretest(...)`` returns — must
        now pass through with ``statistic`` / ``p_value`` / ``df``
        preserved on the schema.
        """
        from types import SimpleNamespace

        fit, _ = cs_fit
        # Mirror HausmanPretestResult: the key fields are ``statistic``,
        # ``p_value``, ``df``. Uses SimpleNamespace so the test does
        # not need EfficientDiD's construction path.
        hausman = SimpleNamespace(
            statistic=7.2,
            p_value=0.065,
            df=3,
            reject=False,
            alpha=0.05,
            att_all=1.0,
            att_post=1.05,
            recommendation="pt_all",
        )
        dr = DiagnosticReport(fit, precomputed={"parallel_trends": hausman})
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran", (
            f"Native HausmanPretestResult must be accepted; got "
            f"status={pt.get('status')}, reason={pt.get('reason')}"
        )
        assert pt["joint_p_value"] == 0.065
        # ``statistic`` on the source object maps to ``test_statistic``
        # in the emitted schema (matches the default ``_pt_hausman``
        # path that also exposes it as ``test_statistic``).
        assert pt["test_statistic"] == 7.2
        assert pt["df"] == 3

    def test_precomputed_pt_infers_slope_difference_method_for_raw_2x2_dict(self, cs_fit):
        """Round-26 P2 regression: a raw ``utils.check_parallel_trends()``
        dict (no ``method`` key, has ``trend_difference`` / p_value) must
        be recognized as the slope-difference 2x2 path and render with
        the single-statistic ``p`` label, not the generic ``joint p``
        wording that ``"precomputed"`` falls through to.
        """
        from diff_diff import BusinessReport
        from diff_diff.diagnostic_report import DiagnosticReportResults

        fit, _ = cs_fit
        raw_2x2 = {
            "treated_trend": 0.1,
            "treated_trend_se": 0.05,
            "control_trend": 0.08,
            "control_trend_se": 0.04,
            "trend_difference": 0.02,
            "trend_difference_se": 0.06,
            "t_statistic": 0.33,
            "p_value": 0.40,
            "parallel_trends_plausible": True,
        }
        dr = DiagnosticReport(fit, precomputed={"parallel_trends": raw_2x2})
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"
        assert pt["method"] == "slope_difference", (
            f"Raw check_parallel_trends dict must infer "
            f"method='slope_difference'; got {pt.get('method')!r}"
        )

        # Markdown prose must use the single-statistic ``p`` label
        # (not ``joint p``, which is Wald / Bonferroni-specific).
        br_dr = DiagnosticReportResults(
            schema=dr.to_dict(),
            interpretation="",
            applicable_checks=("parallel_trends",),
            skipped_checks={},
            warnings=(),
        )
        md = BusinessReport(fit, diagnostics=br_dr).full_report()
        pt_section = md.split("## Pre-Trends", 1)[1].split("\n## ", 1)[0]
        assert "joint p" not in pt_section
        assert "p = 0.4" in pt_section

    def test_precomputed_pt_infers_hausman_method_for_native_object(self, cs_fit):
        """Round-26 P2 regression: a native Hausman-like object without
        an explicit ``method`` tag (``HausmanPretestResult`` shape:
        ``statistic`` + ``att_all`` / ``att_post`` / ``recommendation``)
        must be recognized as the Hausman path and render with the
        single-statistic ``p`` label, not ``joint p``.
        """
        from types import SimpleNamespace

        from diff_diff import BusinessReport
        from diff_diff.diagnostic_report import DiagnosticReportResults

        fit, _ = cs_fit
        hausman_like = SimpleNamespace(
            statistic=4.5,
            p_value=0.21,
            df=3,
            reject=False,
            alpha=0.05,
            att_all=1.0,
            att_post=1.1,
            recommendation="pt_all",
            # Note: no ``method`` attribute — tests the inference path.
        )
        dr = DiagnosticReport(fit, precomputed={"parallel_trends": hausman_like})
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"
        assert pt["method"] == "hausman", (
            f"Native Hausman-like object must infer method='hausman'; " f"got {pt.get('method')!r}"
        )
        assert pt["test_statistic"] == 4.5
        assert pt["joint_p_value"] == 0.21

        # Markdown prose must use the single-statistic ``p`` label.
        br_dr = DiagnosticReportResults(
            schema=dr.to_dict(),
            interpretation="",
            applicable_checks=("parallel_trends",),
            skipped_checks={},
            warnings=(),
        )
        md = BusinessReport(fit, diagnostics=br_dr).full_report()
        pt_section = md.split("## Pre-Trends", 1)[1].split("\n## ", 1)[0]
        assert "joint p" not in pt_section
        assert "p = 0.21" in pt_section

    def test_precomputed_pt_explicit_method_wins_over_inference(self, cs_fit):
        """Explicit ``method`` in the input must never be overridden by
        the heuristic inference (defensive: e.g., a user passes a
        schema-shaped dict labeled ``method='event_study'`` where the
        ``trend_difference`` markers would otherwise suggest
        slope_difference).
        """
        fit, _ = cs_fit
        spoofed = {
            "method": "event_study",
            "joint_p_value": 0.42,
            "trend_difference": 0.02,  # would otherwise trigger slope_difference inference
        }
        dr = DiagnosticReport(fit, precomputed={"parallel_trends": spoofed})
        assert dr.to_dict()["parallel_trends"]["method"] == "event_study"

    def test_precomputed_parallel_trends_rejects_input_without_p_value(self, cs_fit):
        """Inputs without any recognized p-value field (neither
        ``joint_p_value`` nor ``p_value``) must surface a clear error,
        not silently land on ``joint_p_value=None``. Keeps the formatter
        permissive about absent ``test_statistic`` / ``df`` (2x2 PT has
        neither) while catching obviously-wrong inputs.
        """
        fit, _ = cs_fit
        dr = DiagnosticReport(fit, precomputed={"parallel_trends": {"method": "event_study"}})
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "error"
        assert "joint_p_value" in pt["reason"] or "p_value" in pt["reason"]

    def test_precomputed_bacon_bypasses_applicability_gate(self, cs_fit):
        """Round-22 P1 regression: ``precomputed["bacon"]`` was
        documented as supported but ``_instance_skip_reason`` skipped
        Bacon on applicability grounds (``data`` / column kwargs missing)
        before the runner could fire. Users with an already-computed
        ``BaconDecompositionResults`` must be able to pass it through
        without re-supplying the raw panel.
        """
        from types import SimpleNamespace

        fit, _ = cs_fit
        precomputed_bacon = SimpleNamespace(
            weights=None,
            att=1.2,
            comparison_types={},
            total_weight_later_vs_earlier=0.02,
        )

        dr = DiagnosticReport(fit, precomputed={"bacon": precomputed_bacon})
        bacon_block = dr.to_dict()["bacon"]
        assert bacon_block["status"] == "ran", (
            f"precomputed bacon must bypass the applicability gate. "
            f"Got status={bacon_block.get('status')}, reason={bacon_block.get('reason')}"
        )

    def test_precomputed_single_m_sensitivity_exposes_original_estimate_and_se(self, cs_fit):
        """Pre-emptive audit regression: ``_format_precomputed_sensitivity``
        used to drop ``original_estimate`` and ``original_se`` on the
        single-M ``HonestDiDResults`` branch, even though both
        ``SensitivityResults`` and ``HonestDiDResults`` carry those fields.
        The grid branch surfaces them via ``_format_sensitivity_results``,
        so dropping them on the single-M branch made the schema shape
        dependent on which object type the user passed. Parity fix: the
        single-M branch now carries the same fields.
        """
        from types import SimpleNamespace

        fit, _ = cs_fit
        single_m = SimpleNamespace(
            lb=0.3,
            ub=1.8,
            ci_lb=0.15,
            ci_ub=1.95,
            M=1.0,
            method="relative_magnitude",
            original_estimate=1.05,
            original_se=0.22,
            alpha=0.05,
        )

        block = DiagnosticReport(fit, precomputed={"sensitivity": single_m}).to_dict()[
            "sensitivity"
        ]
        assert block["status"] == "ran"
        assert block["conclusion"] == "single_M_precomputed"
        # Parity with the grid branch: these fields must be present and
        # reflect the passed object's values.
        assert block["original_estimate"] == 1.05
        assert block["original_se"] == 0.22


# ---------------------------------------------------------------------------
# Verdict / tier helpers
# ---------------------------------------------------------------------------
class TestJointWaldAlignment:
    """Cover the event-study PT joint-Wald vs Bonferroni fallback paths.

    These tests address the correctness-sensitive codepath in
    ``_pt_event_study`` where pre-period coefficient keys must align with
    ``event_study_vcov_index`` before the joint Wald statistic can be indexed
    into the right vcov rows/columns. When alignment fails, the code must
    fall back to Bonferroni rather than compute a Wald statistic on the
    wrong rows.
    """

    @staticmethod
    def _stub_result(pre_effects, es_vcov_index, vcov, **extra):
        """Build a minimal CallawaySantAnnaResults-shaped stub for PT tests.

        ``pre_effects`` is an iterable of ``(period_key, effect, se, p_value)``
        tuples; ``es_vcov_index`` is the ordered ``event_study_vcov_index``
        label list (or ``None``) that positions ``vcov`` rows. Returns an
        object whose class name is ``CallawaySantAnnaResults`` so DR's
        name-keyed dispatch routes it to the event-study PT path through the
        raw ``event_study_effects`` field (4.0: the calendar-keyed
        ``pre_period_effects`` + ``interaction_indices`` route died with the
        class it belonged to).
        """
        es_map = {
            k: {"effect": eff, "se": se, "p_value": p, "n_groups": 5}
            for (k, eff, se, p) in pre_effects
        }
        # One post-period row so the surface is not pre-only.
        es_map[0] = {"effect": 1.0, "se": 0.1, "p_value": 0.001, "n_groups": 5}

        class CallawaySantAnnaResults:  # noqa: D401 — test stub that mimics the real class name
            pass

        obj = CallawaySantAnnaResults()
        obj.event_study_effects = es_map
        obj.event_study_vcov_index = list(es_vcov_index) if es_vcov_index is not None else None
        obj.event_study_vcov = np.asarray(vcov, dtype=float) if vcov is not None else None
        obj.vcov = None
        obj.interaction_indices = None
        obj.att = 1.0
        obj.se = 0.1
        obj.p_value = 0.001
        obj.conf_int = (0.8, 1.2)
        obj.alpha = 0.05
        obj.n_obs = 100
        obj.n_treated = 50
        obj.n_control = 50
        obj.survey_metadata = None
        for k, v in extra.items():
            setattr(obj, k, v)
        return obj

    def test_joint_wald_runs_when_keys_align(self):
        """With aligned pre_effects + event_study_vcov_index + vcov, Wald runs
        and the computed chi-squared statistic matches the closed form."""
        pre = [(-3, 0.0, 0.5, 0.99), (-2, 0.0, 0.5, 0.99), (-1, 0.0, 0.5, 0.99)]
        es_vcov_index = [-3, -2, -1, 0]  # ordered period labels -> vcov rows
        vcov = np.diag([0.25, 0.25, 0.25, 0.25])  # SE = 0.5 for each pre-period
        stub = self._stub_result(pre, es_vcov_index, vcov)
        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"
        assert (
            pt["method"] == "joint_wald_event_study"
        ), f"Expected joint_wald_event_study with aligned keys; got {pt.get('method')}"
        # beta=0 across all periods -> test_statistic = 0 -> p = 1.0
        assert pt["test_statistic"] == pytest.approx(0.0)
        assert pt["joint_p_value"] == pytest.approx(1.0)
        assert pt["df"] == 3

    def test_joint_wald_computes_expected_statistic(self):
        """Verify the Wald statistic matches a known closed-form value."""
        # beta = [1.0, -0.5, 0.2]; vcov diagonal with variances [0.25, 0.25, 0.16]
        # -> test_statistic = 1.0^2/0.25 + 0.5^2/0.25 + 0.2^2/0.16
        #                   = 4.0 + 1.0 + 0.25 = 5.25
        pre = [(-3, 1.0, 0.5, 0.04), (-2, -0.5, 0.5, 0.30), (-1, 0.2, 0.4, 0.61)]
        es_vcov_index = [-3, -2, -1]
        vcov = np.diag([0.25, 0.25, 0.16])
        stub = self._stub_result(pre, es_vcov_index, vcov)
        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]
        assert pt["method"] == "joint_wald_event_study"
        assert pt["test_statistic"] == pytest.approx(5.25, rel=1e-6)

    def test_falls_back_to_bonferroni_without_event_study_vcov_index(self):
        pre = [(-2, 1.0, 0.5, 0.04), (-1, 0.2, 0.5, 0.69)]
        stub = self._stub_result(pre, es_vcov_index=None, vcov=np.diag([0.25, 0.25]))
        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"
        assert pt["method"] == "bonferroni", (
            "Missing event_study_vcov_index must force Bonferroni fallback, "
            "never attempt a Wald statistic on misaligned rows."
        )
        # Bonferroni: min(per-period p) * n = 0.04 * 2 = 0.08 (< 1)
        assert pt["joint_p_value"] == pytest.approx(0.08, rel=1e-6)

    def test_falls_back_to_bonferroni_when_keys_misaligned(self):
        """pre_effects has keys [-2, -1] but event_study_vcov_index uses [2019, 2020]."""
        pre = [(-2, 1.0, 0.5, 0.04), (-1, 0.2, 0.5, 0.69)]
        es_vcov_index = [2019, 2020]  # deliberately different namespace
        vcov = np.diag([0.25, 0.25])
        stub = self._stub_result(pre, es_vcov_index, vcov)
        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"
        assert pt["method"] == "bonferroni", (
            "Misaligned event_study_vcov_index must force Bonferroni fallback — "
            "the len(keys_in_vcov) == df guard should prevent the Wald path."
        )

    def test_falls_back_to_bonferroni_when_vcov_missing(self):
        pre = [(-2, 1.0, 0.5, 0.04), (-1, 0.2, 0.5, 0.69)]
        es_vcov_index = [-2, -1]
        stub = self._stub_result(pre, es_vcov_index, vcov=None)
        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]
        assert pt["method"] == "bonferroni"

    def test_joint_wald_uses_F_reference_when_survey_df_is_finite(self):
        """Round-27 P1 regression: event-study PT on a survey-backed fit
        must use an F reference distribution with denominator df =
        ``survey_metadata.df_survey`` rather than the chi-square
        reference. Chi-square over-rejects under a finite-sample
        correction; the design-based SE already reflects the effective
        sample size and the PT test must match.
        """
        from types import SimpleNamespace

        from scipy.stats import chi2
        from scipy.stats import f as f_dist

        # Same fixture as ``test_joint_wald_runs_when_keys_align`` but with
        # a survey_metadata carrying a finite df_survey.
        pre = [(-3, 1.0, 1.0, 0.32), (-2, 1.0, 1.0, 0.32), (-1, 1.0, 1.0, 0.32)]
        es_vcov_index = [-3, -2, -1, 0]
        vcov = np.eye(4)
        stub = self._stub_result(
            pre,
            es_vcov_index,
            vcov,
            survey_metadata=SimpleNamespace(df_survey=20.0),
        )

        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]

        # With beta = [1,1,1] and V = I, the Wald statistic is 3.0.
        assert pt["status"] == "ran"
        assert pt["test_statistic"] == pytest.approx(3.0, rel=1e-6)
        assert pt["df"] == 3

        # Method tag surfaces the survey branch so BR / DR prose can
        # flag the finite-sample correction. Denominator df is exposed
        # on the schema for downstream consumers.
        assert pt["method"].endswith("_survey")
        assert pt["df_denom"] == pytest.approx(20.0)

        # F statistic = W / k = 3.0 / 3 = 1.0; survey p-value uses
        # F(3, 20) instead of chi-square(3).
        expected_p_survey = float(1.0 - f_dist.cdf(1.0, dfn=3, dfd=20.0))
        expected_p_chi2 = float(1.0 - chi2.cdf(3.0, df=3))
        assert pt["joint_p_value"] == pytest.approx(expected_p_survey, rel=1e-6)
        # Chi-square would be noticeably more confident (smaller p) than
        # F under finite df; confirm the survey path isn't degenerating
        # back to chi-square.
        assert expected_p_survey > expected_p_chi2

    def test_precomputed_survey_pt_replay_preserves_df_denom(self, cs_fit):
        """Round-28 P3 regression: a schema-shaped PT block carrying the
        survey ``df_denom`` and ``_survey`` method suffix must round-trip
        through ``precomputed={"parallel_trends": ...}`` without losing
        the finite-sample provenance. Previously ``_format_precomputed_pt``
        dropped ``df_denom``, so replaying a survey-aware DR block
        silently demoted it to a chi-square-style passthrough.
        """
        fit, _ = cs_fit
        survey_pt = {
            "method": "joint_wald_event_study_survey",
            "joint_p_value": 0.18,
            "test_statistic": 5.2,
            "df": 3,
            "df_denom": 20.0,
        }
        dr = DiagnosticReport(fit, precomputed={"parallel_trends": survey_pt})
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"
        assert pt["method"] == "joint_wald_event_study_survey"
        assert pt["df_denom"] == 20.0
        assert pt["df"] == 3

    def test_dr_prose_uses_event_study_subject_for_survey_pt(self):
        """Round-29 P3 regression: DR's own ``_pt_subject_phrase`` /
        ``_pt_stat_label`` helpers previously didn't recognize the
        ``_survey`` variants, so summary / full_report prose fell
        through to the generic "Pre-treatment data" wording — BR's
        helpers were fixed last round but DR's were not. The survey
        variants must render with the event-study subject and the
        ``joint p`` label; the F-reference correction is a different
        reference distribution, not a different test.
        """
        from diff_diff.diagnostic_report import (
            _pt_stat_label,
            _pt_subject_phrase,
        )

        for method in (
            "joint_wald_survey",
            "joint_wald_event_study_survey",
        ):
            assert _pt_subject_phrase(method) == "Pre-treatment event-study coefficients", (
                f"DR subject for {method!r} must match the non-survey "
                f"event-study phrasing; got "
                f"{_pt_subject_phrase(method)!r}"
            )
            assert _pt_stat_label(method) == "joint p"

    def test_joint_wald_ignores_non_finite_survey_df(self):
        """If ``df_survey`` is NaN / inf / non-positive, fall back to
        chi-square (no finite-sample correction available).
        """
        from types import SimpleNamespace

        pre = [(-3, 1.0, 1.0, 0.32), (-2, 1.0, 1.0, 0.32), (-1, 1.0, 1.0, 0.32)]
        es_vcov_index = [-3, -2, -1, 0]
        vcov = np.eye(4)
        stub = self._stub_result(
            pre,
            es_vcov_index,
            vcov,
            survey_metadata=SimpleNamespace(df_survey=float("nan")),
        )
        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]
        # Non-finite df_survey must not taint the method tag.
        assert not pt["method"].endswith("_survey")
        assert "df_denom" not in pt


class TestNarrowedApplicabilityAndPlaceboSchema:
    """Regressions for the round-3 CI-review findings.

    * ``pretrends_power`` and ``sensitivity`` are now restricted to the
      result families that their backing helpers actually support, so
      default reports no longer land in ``error`` for SA / Imputation /
      Stacked / EfficientDiD / StaggeredTripleDiff / Wooldridge.
    * ``placebo`` is always ``status="skipped"`` in MVP regardless of
      estimator, matching the ``REPORTING.md`` contract.
    """

    def test_placebo_is_always_skipped_not_not_applicable(self, did_fit):
        fit, df = did_fit
        dr = DiagnosticReport(fit, data=df, outcome="outcome", treatment="treated", time="post")
        placebo = dr.to_dict()["placebo"]
        assert placebo["status"] == "skipped", (
            f"placebo must always be status='skipped' per REPORTING.md; "
            f"got {placebo['status']!r}"
        )

    def test_placebo_skipped_for_sdid_fit(self, sdid_fit):
        fit, _ = sdid_fit
        placebo = DiagnosticReport(fit).to_dict()["placebo"]
        assert placebo["status"] == "skipped"

    def test_sun_abraham_sensitivity_not_applicable(self):
        """SA is not in HonestDiD's adapter list; DR must not try to run it."""
        import warnings

        from diff_diff import SunAbraham, generate_staggered_data

        warnings.filterwarnings("ignore")
        sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
        fit = SunAbraham().fit(
            sdf, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
        dr = DiagnosticReport(fit)
        applicable = set(dr.applicable_checks)
        sensitivity = dr.to_dict()["sensitivity"]
        assert "sensitivity" not in applicable, (
            "SunAbrahamResults has no HonestDiD adapter; sensitivity must not "
            "be marked applicable"
        )
        assert sensitivity["status"] == "not_applicable"

    def test_n_obs_zero_reference_marker_filtered(self):
        """A GENUINE zero-count row (n_obs=0; the 3.x reference sentinel shape,
        still a non-estimable horizon today) is excluded by
        ``_collect_pre_period_coefs`` and never counted as undefined."""
        import numpy as np

        from diff_diff.diagnostic_report import _collect_pre_period_coefs

        class StackedDiDResults:
            pass

        obj = StackedDiDResults()
        obj.event_study_effects = {
            -2: {"effect": 0.1, "se": 0.3, "p_value": 0.74, "n_obs": 50},
            -1: {
                "effect": 0.0,
                "se": np.nan,
                "p_value": np.nan,
                "n_obs": 0,  # a GENUINE zero-count (non-estimable) row, not a marker
            },
            0: {"effect": 1.5, "se": 0.2, "p_value": 0.0001, "n_obs": 50},
        }
        coefs, n_dropped = _collect_pre_period_coefs(obj)
        keys = [k for (k, _, _, _) in coefs]
        assert -1 not in keys, "n_obs==0 row must be filtered out"
        assert n_dropped == 0, "a zero-count horizon is not an undefined pre-period"
        assert -2 in keys


class TestReferenceMarkerAndNaNFiltering:
    """Regression for the P0 finding that reference markers + NaN pre-periods
    were being swept into Bonferroni / Wald PT as real evidence.

    Universal-base CS / SA / ImputationDiD / Stacked event-study output
    injects a synthetic reference-period row (``effect=0``, ``se=NaN``,
    ``p_value=NaN``, ``is_reference``). Treating that row as valid
    pre-period evidence would inflate the Bonferroni denominator and
    collapse all-NaN fallbacks to a false-clean verdict.
    """

    @staticmethod
    def _cs_stub_with_reference_marker():
        import numpy as np

        class CallawaySantAnnaResults:
            pass

        obj = CallawaySantAnnaResults()
        obj.att = 1.0
        obj.se = 0.1
        obj.p_value = 0.001
        obj.conf_int = (0.8, 1.2)
        obj.alpha = 0.05
        obj.n_obs = 200
        obj.n_treated = 40
        obj.n_control = 160
        obj.survey_metadata = None
        # Two real pre-period rows + one universal-base reference row (is_reference).
        obj.event_study_effects = {
            -3: {"effect": 0.1, "se": 0.3, "p_value": 0.74, "n_groups": 5},
            -2: {"effect": -0.2, "se": 0.3, "p_value": 0.51, "n_groups": 5},
            -1: {
                "effect": 0.0,
                "se": np.nan,
                "p_value": np.nan,
                "conf_int": (np.nan, np.nan),
                "is_reference": True,
            },
            0: {"effect": 1.5, "se": 0.2, "p_value": 0.0001, "n_groups": 5},
        }
        obj.vcov = None
        obj.interaction_indices = None
        obj.event_study_vcov = None
        obj.event_study_vcov_index = None
        return obj

    def test_reference_marker_excluded_from_pt_collection(self):
        from diff_diff.diagnostic_report import _collect_pre_period_coefs

        obj = self._cs_stub_with_reference_marker()
        coefs, _ = _collect_pre_period_coefs(obj)
        keys = [k for (k, _, _, _) in coefs]
        assert -1 not in keys, (
            "Universal-base reference row (is_reference) must not appear "
            "as a valid pre-period coefficient"
        )
        assert -3 in keys and -2 in keys
        # Every returned SE must be finite.
        for _k, _eff, se, _p in coefs:
            assert np.isfinite(se), f"Non-finite SE leaked through: {se}"

    def test_all_nan_pre_periods_do_not_produce_clean_verdict(self):
        """If *every* pre-period row is a reference marker / NaN, the PT
        check must return inconclusive / skipped — never a clean p_value=1.0.
        """
        import numpy as np

        class CallawaySantAnnaResults:
            pass

        obj = CallawaySantAnnaResults()
        obj.att = 1.0
        obj.se = 0.1
        obj.p_value = 0.001
        obj.conf_int = (0.8, 1.2)
        obj.alpha = 0.05
        obj.n_obs = 200
        obj.n_treated = 40
        obj.n_control = 160
        obj.survey_metadata = None
        obj.event_study_effects = {
            -1: {
                "effect": 0.0,
                "se": np.nan,
                "p_value": np.nan,
                "is_reference": True,
            },
            0: {"effect": 1.5, "se": 0.2, "p_value": 0.0001, "n_groups": 5},
        }
        obj.vcov = None
        obj.interaction_indices = None
        obj.event_study_vcov = None
        obj.event_study_vcov_index = None
        dr = DiagnosticReport(obj, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]
        # All pre-period rows were reference markers → no valid data → skipped.
        assert pt["status"] == "skipped"
        # Verdict must not falsely say "no detected violation" when the only
        # "data" was a reference marker.
        assert pt.get("verdict") != "no_detected_violation"

    def test_undefined_pre_period_inference_yields_inconclusive_not_shrunken_bonferroni(self):
        """Round-33 P0 regression: when any pre-period has undefined
        inference (non-finite effect / SE or ``se <= 0``), the Bonferroni
        fallback must NOT silently shrink the test family on the
        remaining subset and publish a clean joint p-value. Per the
        ``safe_inference`` contract (``utils.py`` line 175), undefined
        SE yields NaN downstream; the joint PT test must be explicitly
        inconclusive so BR prose does not render a stakeholder-facing
        "parallel trends hold" verdict from a partially-undefined
        pre-period surface.
        """
        import numpy as np

        class CallawaySantAnnaResults:
            pass

        obj = CallawaySantAnnaResults()
        # One valid row + one row with undefined inference (``se == 0``
        # and a NaN p-value) on a raw ``event_study_effects`` surface.
        obj.event_study_effects = {
            -2: {"effect": 1.0, "se": 0.5, "p_value": 0.04, "n_groups": 5},
            -1: {"effect": 0.5, "se": 0.0, "p_value": np.nan, "n_groups": 5},
            0: {"effect": 1.0, "se": 0.1, "p_value": 0.001, "n_groups": 5},
        }
        obj.vcov = None
        obj.interaction_indices = None
        obj.event_study_vcov = None
        obj.event_study_vcov_index = None
        obj.att = 1.0
        obj.se = 0.1
        obj.p_value = 0.001
        obj.conf_int = (0.8, 1.2)
        obj.alpha = 0.05
        obj.n_obs = 100
        obj.n_treated = 50
        obj.n_control = 50
        obj.survey_metadata = None

        dr = DiagnosticReport(obj, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]

        # Method flagged inconclusive; joint_p None; verdict inconclusive.
        assert pt["method"] == "inconclusive"
        assert pt["joint_p_value"] is None
        assert pt["verdict"] == "inconclusive"
        # Metadata records how many pre-periods were dropped and why.
        assert pt["n_dropped_undefined"] == 1
        assert "undefined inference" in pt["reason"]

    def test_nan_headline_yields_estimation_failure_prose_not_did_not_change(self):
        """Round-36 P0 regression: a non-finite headline effect
        (``NaN`` ATT from a failed fit) previously passed the ``val is
        not None`` guard in ``_render_overall_interpretation``. Since
        ``NaN > 0`` and ``NaN < 0`` are both false, the directional
        branch fell through to "did not change" and rendered
        "did not change ... by nan (p = nan, 95% CI: nan to nan)" —
        misleading stakeholder prose on a failed fit.

        Both ``DiagnosticReport.summary()`` and
        ``to_dict()["overall_interpretation"]`` must now emit an
        explicit estimation-failure sentence instead.
        """

        class DiDResults:
            pass

        stub = DiDResults()
        stub.att = float("nan")
        stub.se = float("nan")
        stub.t_stat = float("nan")
        stub.p_value = float("nan")
        stub.conf_int = (float("nan"), float("nan"))
        stub.alpha = 0.05
        stub.n_obs = 100
        stub.n_treated = 50
        stub.n_control = 50
        stub.survey_metadata = None

        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        summary = dr.summary()
        interp = dr.to_dict()["overall_interpretation"]

        for label, prose in [("summary", summary), ("overall_interpretation", interp)]:
            lower = prose.lower()
            # Must NOT render directional / numeric prose on a NaN fit.
            assert (
                "did not change" not in lower
            ), f"{label} rendered 'did not change' on a NaN fit; got: {prose!r}"
            assert (
                "nan" not in lower
            ), f"{label} rendered 'nan' in the stakeholder-facing prose; got: {prose!r}"
            assert "by nan" not in lower
            assert "ci: nan" not in lower
            # Must name the non-finite state explicitly.
            assert (
                "non-finite" in lower or "did not produce" in lower
            ), f"{label} must emit an estimation-failure sentence; got: {prose!r}"

    def test_summary_prose_surfaces_inconclusive_pt_explicitly(self):
        """Round-35 P1 regression: when pre-trends is inconclusive
        (undefined pre-period inference), both ``BusinessReport.summary()``
        and ``DiagnosticReport.summary()`` must emit explicit inconclusive
        prose — not merely omit the PT sentence. A missing sentence was
        indistinguishable from "PT did not run" and would silently drop
        the identifying-assumption diagnostic from stakeholder output.
        """
        from diff_diff import BusinessReport

        class StackedDiDResults:
            pass

        obj = StackedDiDResults()
        obj.att = 1.0
        obj.se = 0.2
        obj.p_value = 0.001
        obj.conf_int = (0.6, 1.4)
        obj.alpha = 0.05
        obj.n_obs = 400
        obj.n_treated_units = 100
        obj.n_control_units = 300
        obj.survey_metadata = None
        obj.event_study_effects = {
            -2: {"effect": 0.1, "se": 0.2, "p_value": 0.62, "n_obs": 400},
            -1: {"effect": 0.05, "se": 0.3, "p_value": float("nan"), "n_obs": 400},
        }

        dr_summary = DiagnosticReport(obj, run_sensitivity=False, run_bacon=False).summary()
        br_summary = BusinessReport(obj).summary()

        # Both summaries must explicitly name the inconclusive state.
        for label, prose in [("DR", dr_summary), ("BR", br_summary)]:
            assert "inconclusive" in prose.lower(), (
                f"{label}.summary() must surface the inconclusive PT "
                f"state explicitly; got: {prose!r}"
            )
            # And must not offer false-clean "do not reject" wording.
            assert "do not reject parallel trends" not in prose.lower()
            assert "consistent with parallel trends" not in prose.lower()

    def test_design_effect_deff_below_95_uses_improves_precision_wording(self):
        """Round-35 P2 regression: ``deff < 0.95`` is a precision-
        improving survey design — effective N is LARGER than nominal
        N. DR emits ``band_label="improves_precision"`` and BR narrates
        "improves effective sample size" instead of "reduces".
        """
        from types import SimpleNamespace

        from diff_diff import BusinessReport

        class CallawaySantAnnaResults:
            pass

        obj = CallawaySantAnnaResults()
        obj.att = 1.0
        obj.se = 0.2
        obj.p_value = 0.001
        obj.conf_int = (0.6, 1.4)
        obj.alpha = 0.05
        obj.n_obs = 500
        obj.n_treated = 100
        obj.n_control_units = 400
        obj.event_study_effects = None
        obj.survey_metadata = SimpleNamespace(
            design_effect=0.80,
            effective_n=625.0,
            weight_type="pweight",
            n_strata=None,
            n_psu=None,
            df_survey=None,
            replicate_method=None,
        )

        # Schema: band_label surfaces the precision-improving state.
        deff_block = DiagnosticReport(obj).to_dict()["design_effect"]
        assert deff_block["band_label"] == "improves_precision"

        # Prose: BR says "improves", not "reduces".
        summary = BusinessReport(obj).summary().lower()
        assert "improves effective sample size" in summary
        assert "reduces effective sample size" not in summary

    def test_finite_se_nan_p_value_yields_inconclusive_on_bonferroni_only_surface(self):
        """Round-34 P0 regression: replicate-weight survey fits can emit
        event-study rows with finite ``effect`` / ``se`` but
        ``p_value=NaN`` when ``safe_inference`` sees ``df <= 0`` — the
        design-based SE is still defined but inference fields collapse
        to NaN per ``utils.py`` line 175. The round-33 collector filter
        (``se > 0``) lets such rows through; the Bonferroni fallback
        previously excluded NaN p-values and scaled by the reduced
        family, producing a clean joint PT verdict that BR rendered as
        "do not reject parallel trends" prose.

        Use a ``StackedDiDResults`` stub (Bonferroni-only surface: no
        ``vcov`` / ``event_study_vcov``) with one finite-inference row
        and one finite-SE / NaN-p row, and assert DR emits inconclusive.
        """
        from diff_diff import BusinessReport

        class StackedDiDResults:
            pass

        obj = StackedDiDResults()
        obj.att = 1.0
        obj.se = 0.2
        obj.p_value = 0.001
        obj.conf_int = (0.6, 1.4)
        obj.alpha = 0.05
        obj.n_obs = 400
        obj.n_treated_units = 100
        obj.n_control_units = 300
        obj.survey_metadata = None
        obj.event_study_effects = {
            -2: {"effect": 0.1, "se": 0.2, "p_value": 0.62, "n_obs": 400},
            # Finite SE but NaN p-value — models the replicate-weight
            # collapsed-df case. Previously stayed in the family but
            # was dropped from the Bonferroni denominator.
            -1: {"effect": 0.05, "se": 0.3, "p_value": float("nan"), "n_obs": 400},
        }

        dr = DiagnosticReport(obj, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]

        assert pt["method"] == "inconclusive", (
            f"Bonferroni-only surface with NaN per-period p-value must "
            f"return inconclusive; got method={pt.get('method')!r} with "
            f"joint_p={pt.get('joint_p_value')!r}"
        )
        assert pt["verdict"] == "inconclusive"
        assert pt["joint_p_value"] is None
        assert pt["n_dropped_undefined"] == 1

        # And BR must not turn that into "do not reject" / "consistent
        # with parallel trends" wording.
        br_summary = BusinessReport(obj).summary().lower()
        assert "do not reject parallel trends" not in br_summary
        assert "consistent with parallel trends" not in br_summary

    def test_zero_se_pre_period_yields_inconclusive(self):
        """Round-33 P0 regression: a pre-period row whose SE is
        zero/negative is undefined inference per the ``safe_inference``
        contract and must push the event-study PT to inconclusive.
        """

        class CallawaySantAnnaResults:
            pass

        obj = CallawaySantAnnaResults()
        obj.event_study_effects = {
            -2: {"effect": 1.0, "se": 0.5, "p_value": 0.04, "n_groups": 5},
            -1: {"effect": 0.5, "se": 0.0, "p_value": 0.99, "n_groups": 5},
            0: {"effect": 1.0, "se": 0.1, "p_value": 0.001, "n_groups": 5},
        }
        obj.vcov = None
        obj.interaction_indices = None
        obj.event_study_vcov = None
        obj.event_study_vcov_index = None
        obj.att = 1.0
        obj.se = 0.1
        obj.p_value = 0.001
        obj.conf_int = (0.8, 1.2)
        obj.alpha = 0.05
        obj.n_obs = 100
        obj.n_treated = 50
        obj.n_control = 50
        obj.survey_metadata = None

        pt = DiagnosticReport(obj, run_sensitivity=False, run_bacon=False).to_dict()[
            "parallel_trends"
        ]
        assert pt["verdict"] == "inconclusive"
        assert pt["method"] == "inconclusive"
        assert pt["n_dropped_undefined"] >= 1

    def test_all_pre_periods_undefined_yields_inconclusive_not_skipped(self):
        """Round-42 P1 regression: the twin of the partially-undefined
        case. When every pre-period row is dropped by the collector
        for undefined inference (all ``se <= 0`` or non-finite effect/SE),
        ``_collect_pre_period_coefs`` returns ``([], n_dropped_undefined > 0)``.
        The prior behavior routed through the empty-coefs ``skipped``
        path ("No pre-period event-study coefficients available"),
        which let BR drop the identifying-assumption warning and render
        a silent-PT-absent narrative. That violates the inconclusive
        contract documented in REPORTING.md: when any pre-row is
        dropped for undefined inference, the joint PT test is
        inconclusive, not skipped.
        """
        from diff_diff import BusinessReport

        class StackedDiDResults:
            pass

        obj = StackedDiDResults()
        obj.att = 1.0
        obj.se = 0.2
        obj.p_value = 0.001
        obj.conf_int = (0.6, 1.4)
        obj.alpha = 0.05
        obj.n_obs = 400
        obj.n_treated_units = 100
        obj.n_control_units = 300
        obj.survey_metadata = None
        # All pre-rows have ``se == 0`` — undefined inference per the
        # safe-inference contract (``utils.py:175``). The collector's
        # ``se > 0`` filter drops all of them, leaving pre_coefs=[]
        # with n_dropped_undefined=2 (the R42 all-undefined case).
        obj.event_study_effects = {
            -2: {
                "effect": 0.1,
                "se": 0.0,
                "p_value": 1.0,
                "n_obs": 400,
            },
            -1: {
                "effect": 0.05,
                "se": 0.0,
                "p_value": 1.0,
                "n_obs": 400,
            },
        }

        dr = DiagnosticReport(obj, run_sensitivity=False, run_bacon=False)
        # Applicability gate: PT must be marked applicable (runs as
        # inconclusive), not skipped with "no coefficients available".
        assert "parallel_trends" in dr.applicable_checks, (
            "All-undefined pre-period case must keep PT applicable so "
            "the inconclusive runner can emit the explicit "
            "n_dropped_undefined provenance. Current skipped reasons: "
            f"{dr.skipped_checks}"
        )
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran", pt
        assert pt["method"] == "inconclusive", (
            f"All-undefined pre-period family must route to the "
            f"inconclusive runner, not 'skipped'. Got status="
            f"{pt.get('status')!r}, method={pt.get('method')!r}, "
            f"reason={pt.get('reason')!r}"
        )
        assert pt["verdict"] == "inconclusive"
        assert pt["joint_p_value"] is None
        # All-undefined: n_dropped_undefined equals attempted pre-period
        # count (2 rows here), and the valid subset is empty.
        assert pt["n_dropped_undefined"] == 2
        assert pt["n_pre_periods"] == 0

        # BR must surface this as an inconclusive identifying-
        # assumption warning, not silently omit PT. The "inconclusive"
        # verdict phrasing is the load-bearing contract for
        # stakeholders.
        br_summary = BusinessReport(obj).summary().lower()
        assert "inconclusive" in br_summary, (
            f"All-undefined PT must surface 'inconclusive' in BR " f"summary. Got: {br_summary!r}"
        )
        # And must not claim PT was untested / no-coefs.
        assert "no pre-period event-study coefficients" not in br_summary
        assert "consistent with parallel trends" not in br_summary

    def test_pretrends_power_adapter_filters_zero_se_cs(self):
        """Round-33 P0 regression: CS / SA ``compute_pretrends_power``
        adapters also use the ``se > 0`` filter alongside
        ``np.isfinite(se)`` so the power analysis never includes rows
        whose per-period SE collapsed.
        """

        import numpy as np

        from diff_diff.pretrends import compute_pretrends_power
        from diff_diff.staggered import CallawaySantAnnaResults

        obj = object.__new__(CallawaySantAnnaResults)
        obj.anticipation = 0
        # Three pre-periods: two valid, one with zero SE. The valid
        # two are enough to run power analysis; the zero-SE row must
        # NOT slip into the `ses` vector and divide-by-zero.
        obj.event_study_effects = {
            -3: {"effect": 0.1, "se": 0.2, "p_value": 0.7, "n_groups": 1},
            -2: {"effect": 0.0, "se": 0.0, "p_value": float("nan"), "n_groups": 1},
            -1: {"effect": 0.0, "se": 0.2, "p_value": 0.99, "n_groups": 1},
            0: {"effect": 1.0, "se": 0.2, "p_value": 0.0, "n_groups": 1},
        }
        obj.att = 1.0
        obj.alpha = 0.05

        pp = compute_pretrends_power(obj, alpha=0.05, target_power=0.80, violation_type="linear")
        # Zero-SE row must not appear in pre_period_ses.
        assert len(pp.pre_period_ses) == 2
        assert np.all(pp.pre_period_ses > 0)


class TestPrecomputedValidation:
    """Regression for the P1 finding that ``precomputed=`` silently accepted
    keys that were never implemented. Unsupported keys now raise."""

    def test_unsupported_precomputed_key_raises(self, twfe_fit):
        fit, _ = twfe_fit
        with pytest.raises(ValueError, match="not implemented"):
            DiagnosticReport(fit, precomputed={"design_effect": object()})

    def test_supported_precomputed_keys_accepted(self, twfe_fit):
        fit, _ = twfe_fit
        # The four implemented keys should not raise at construction.
        DiagnosticReport(fit, precomputed={"parallel_trends": {"p_value": 0.5}})

    def test_mixed_supported_and_unsupported_raises(self, twfe_fit):
        fit, _ = twfe_fit
        with pytest.raises(ValueError, match="epv"):
            DiagnosticReport(fit, precomputed={"sensitivity": None, "epv": object()})


class TestSingleMSensitivityPrecomputed:
    """Single-M HonestDiDResults must NOT be narrated as full-grid robustness.

    Regression for the P0 CI-review finding that ``conclusion='single_M_precomputed'``
    was being swallowed because both renderers checked ``breakdown_M is None`` and
    fell through to the "robust across the full grid" phrasing.
    """

    def _fake_single_m(self, M=1.5, ci_lb=1.0, ci_ub=3.0):
        from types import SimpleNamespace

        return SimpleNamespace(
            M=M,
            lb=ci_lb,
            ub=ci_ub,
            ci_lb=ci_lb,
            ci_ub=ci_ub,
            method="relative_magnitude",
            alpha=0.05,
        )

    def test_dr_schema_preserves_single_m_marker(self, cs_fit):
        fit, _ = cs_fit
        dr = DiagnosticReport(fit, precomputed={"sensitivity": self._fake_single_m()})
        sens = dr.to_dict()["sensitivity"]
        assert sens["status"] == "ran"
        assert sens["conclusion"] == "single_M_precomputed"
        assert sens["breakdown_M"] is None
        assert len(sens["grid"]) == 1

    def test_dr_summary_does_not_claim_full_grid_robustness(self, cs_fit):
        fit, _ = cs_fit
        dr = DiagnosticReport(fit, precomputed={"sensitivity": self._fake_single_m()})
        summary = dr.summary()
        assert "across the entire HonestDiD grid" not in summary
        assert "robust across the grid" not in summary
        # It should narrate the single-M check honestly.
        assert "single point checked" in summary
        assert "not a breakdown" in summary or "not a grid" in summary

    def test_br_summary_does_not_claim_full_grid_robustness(self, cs_fit):
        """BR via honest_did_results= passthrough must not oversell a point check."""
        from diff_diff import BusinessReport

        fit, _ = cs_fit
        br = BusinessReport(fit, honest_did_results=self._fake_single_m())
        summary = br.summary()
        assert "full grid" not in summary
        assert "single point checked" in summary

    @pytest.mark.parametrize(
        "ends, text",
        [
            ((1.0, 3.0), "excludes zero"),
            ((-1.0, 3.0), "includes zero"),
            ((-np.inf, np.inf), "includes zero"),
            ((np.nan, np.nan), "is undefined"),
        ],
    )
    def test_texts_match_the_interval(self, cs_fit, ends, text):
        from diff_diff import BusinessReport

        fit, _ = cs_fit
        single = self._fake_single_m(M=0.0, ci_lb=ends[0], ci_ub=ends[1])
        dr = DiagnosticReport(fit, precomputed={"sensitivity": single}).summary()
        assert f"at M = 0, the robust CI {text}." in dr
        br = BusinessReport(fit, honest_did_results=single)
        assert f"at M = 0, the robust confidence interval {text}." in br.summary()
        assert f"- Robust CI at M = 0: {text}\n" in br.full_report()


class TestEPVDictBacked:
    """EPV diagnostics on fits that use the dict-of-dicts convention.

    Regression for the P0 CI-review finding that ``_check_epv`` assumed
    ``low_epv_cells`` / ``min_epv`` attributes but the library stores
    ``epv_diagnostics`` as ``{(g, t): {"is_low": ..., "epv": ...}}``.
    """

    def _make_cs_stub(self, epv_diag, threshold=10.0):
        class CallawaySantAnnaResults:
            pass

        obj = CallawaySantAnnaResults()
        obj.att = 1.0
        obj.se = 0.1
        obj.p_value = 0.001
        obj.conf_int = (0.8, 1.2)
        obj.alpha = 0.05
        obj.n_obs = 200
        obj.n_treated = 40
        obj.n_control = 160
        obj.survey_metadata = None
        obj.event_study_effects = None
        obj.epv_diagnostics = epv_diag
        obj.epv_threshold = threshold
        return obj

    def test_low_epv_cells_counted_from_is_low_flag(self):
        epv = {
            (2020, 1): {"is_low": True, "epv": 4.5},
            (2020, 2): {"is_low": False, "epv": 18.0},
            (2021, 1): {"is_low": True, "epv": 2.0},
            (2021, 2): {"is_low": False, "epv": 22.0},
        }
        stub = self._make_cs_stub(epv, threshold=10.0)
        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        section = dr.to_dict()["epv"]
        assert section["status"] == "ran"
        assert section["n_cells_low"] == 2
        assert section["n_cells_total"] == 4
        assert section["min_epv"] == pytest.approx(2.0)
        assert section["threshold"] == pytest.approx(10.0)

    def test_no_low_cells_reports_clean(self):
        epv = {(2020, 1): {"is_low": False, "epv": 15.0}}
        stub = self._make_cs_stub(epv, threshold=10.0)
        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        section = dr.to_dict()["epv"]
        assert section["n_cells_low"] == 0
        assert section["min_epv"] == pytest.approx(15.0)

    def test_threshold_read_from_results_not_hardcoded(self):
        """Pass a non-default epv_threshold and confirm DR echoes it."""
        epv = {(2020, 1): {"is_low": True, "epv": 7.0}}
        stub = self._make_cs_stub(epv, threshold=8.5)
        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        assert dr.to_dict()["epv"]["threshold"] == pytest.approx(8.5)


class TestCSEventStudyVCovSupport:
    """CS sensitivity + pretrends_power must not be skipped for absence of results.vcov.

    Regression for the P1 CI-review finding that the applicability gate required
    ``results.vcov`` but CS exposes ``event_study_vcov`` / ``event_study_vcov_index``.
    """

    def test_cs_sensitivity_runs_on_aggregated_fit(self, cs_fit):
        fit, sdf = cs_fit
        dr = DiagnosticReport(
            fit,
            data=sdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        )
        assert (
            "sensitivity" in dr.applicable_checks
        ), "CS fit with event_study aggregation must not skip sensitivity"
        sens = dr.to_dict()["sensitivity"]
        # It may run successfully or emit an error depending on data shape,
        # but it must NOT be skipped for "results.vcov not available".
        assert sens["status"] in {"ran", "error"}, sens

    def test_cs_pretrends_power_runs_on_aggregated_fit(self, cs_fit):
        fit, sdf = cs_fit
        dr = DiagnosticReport(
            fit,
            data=sdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        )
        assert (
            "pretrends_power" in dr.applicable_checks
        ), "CS fit with event_study aggregation must not skip pretrends_power"


class TestCSJointWaldViaEventStudyVCov:
    """CS PT should use joint_wald_event_study via event_study_vcov + event_study_vcov_index.

    Regression for the P1 CI-review finding that CS always fell back to Bonferroni
    even though ``event_study_vcov`` + ``event_study_vcov_index`` were available.
    """

    def _make_cs_stub_with_es_vcov(self):
        class CallawaySantAnnaResults:
            pass

        obj = CallawaySantAnnaResults()
        obj.att = 1.0
        obj.se = 0.1
        obj.p_value = 0.001
        obj.conf_int = (0.8, 1.2)
        obj.alpha = 0.05
        obj.n_obs = 200
        obj.n_treated = 40
        obj.n_control = 160
        obj.survey_metadata = None
        # Pre-period event-study entries with known coefficients + vcov.
        obj.event_study_effects = {
            -3: {"effect": 0.5, "se": 0.5, "p_value": 0.32},
            -2: {"effect": -0.5, "se": 0.5, "p_value": 0.32},
            -1: {"effect": 0.2, "se": 0.4, "p_value": 0.62},
            0: {"effect": 2.0, "se": 0.3, "p_value": 0.0001},
            1: {"effect": 2.5, "se": 0.3, "p_value": 0.0001},
        }
        obj.event_study_vcov = np.diag([0.25, 0.25, 0.16, 0.09, 0.09])
        obj.event_study_vcov_index = [-3, -2, -1, 0, 1]
        obj.vcov = None  # CS convention
        obj.interaction_indices = None
        return obj

    def test_cs_pt_uses_event_study_vcov_wald(self):
        stub = self._make_cs_stub_with_es_vcov()
        dr = DiagnosticReport(stub, run_sensitivity=False, run_bacon=False)
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"
        assert (
            pt["method"] == "joint_wald_event_study"
        ), f"Expected event-study-backed Wald; got method={pt.get('method')!r}"
        # Closed-form: 0.5^2/0.25 + (-0.5)^2/0.25 + 0.2^2/0.16 = 1 + 1 + 0.25 = 2.25
        assert pt["test_statistic"] == pytest.approx(2.25, rel=1e-6)
        assert pt["df"] == 3


class TestContinuousDiDHeadline:
    """ContinuousDiDResults exposes the canonical quintet like every other container…

    Regression for the P1 CI-review finding that both report classes missed
    ContinuousDiDResults inference fields.
    """

    def test_extract_scalar_headline_resolves_continuous_did_aliases(self):
        from diff_diff.diagnostic_report import _extract_scalar_headline

        class ContinuousDiDResults:
            pass

        obj = ContinuousDiDResults()
        obj.att = 2.5
        obj.se = 0.4
        obj.p_value = 0.00001
        obj.conf_int = (1.7, 3.3)
        obj.alpha = 0.05

        result = _extract_scalar_headline(obj)
        assert result is not None
        name, value, se, p, ci, alpha = result
        assert name == "att"
        assert value == pytest.approx(2.5)
        assert se == pytest.approx(0.4)
        assert p == pytest.approx(0.00001)
        assert ci == [pytest.approx(1.7), pytest.approx(3.3)]
        assert alpha == pytest.approx(0.05)


class TestVerdictsAndTiers:
    def test_pt_verdict_three_bins(self):
        assert _pt_verdict(0.001) == "clear_violation"
        assert _pt_verdict(0.049) == "clear_violation"
        assert _pt_verdict(0.10) == "some_evidence_against"
        assert _pt_verdict(0.29) == "some_evidence_against"
        assert _pt_verdict(0.30) == "no_detected_violation"
        assert _pt_verdict(0.99) == "no_detected_violation"
        assert _pt_verdict(None) == "inconclusive"
        assert _pt_verdict(float("nan")) == "inconclusive"

    def test_power_tier_three_bins_plus_unknown(self):
        assert _power_tier(0.1) == "well_powered"
        assert _power_tier(0.24) == "well_powered"
        assert _power_tier(0.25) == "moderately_powered"
        assert _power_tier(0.99) == "moderately_powered"
        assert _power_tier(1.0) == "underpowered"
        assert _power_tier(5.0) == "underpowered"
        assert _power_tier(None) == "unknown"
        assert _power_tier(float("nan")) == "unknown"


# ---------------------------------------------------------------------------
# EfficientDiD hausman pathway
# ---------------------------------------------------------------------------
class TestEfficientDiDHausman:
    def test_hausman_pretest_runs_with_data_kwargs(self, edid_fit):
        fit, sdf = edid_fit
        dr = DiagnosticReport(
            fit,
            data=sdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        )
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"
        assert pt["method"] == "hausman"

    def test_hausman_skipped_without_data_kwargs(self, edid_fit):
        """Without the raw panel kwargs, PT is now gated at the
        applicability level (round-10 CI review) — no method field on
        the skip section, but ``applicable_checks`` excludes
        ``parallel_trends`` and ``skipped_checks`` names it with the
        missing-kwargs reason."""
        fit, _ = edid_fit
        dr = DiagnosticReport(fit)
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "skipped"
        assert "parallel_trends" not in dr.applicable_checks
        assert "parallel_trends" in dr.skipped_checks
        assert "hausman_pretest" in dr.skipped_checks["parallel_trends"]

    @staticmethod
    def _gap_panel(seed: int = 4, n: int = 80) -> pd.DataFrame:
        """Periods 1, 3, 4, 5, 6 (period 2 missing); cohorts 3 and 4 plus controls.

        Mirrors ``TestHausmanPretest._gap_panel``: both PT-All and PT-Post list
        ``groups=[3, 4]`` from the panel, while PT-Post drops cohort 3 from its
        estimated ``group_time_effects`` (missing baseline period 2).
        """
        rng = np.random.default_rng(seed)
        rows = []
        unit = 0
        for g, effect in ((3, 6.0), (4, 2.0), (0, 0.0)):
            for _ in range(n):
                level = rng.normal()
                for t in (1, 3, 4, 5, 6):
                    y = level + 0.2 * t + rng.normal(0, 0.5)
                    if g and t >= g:
                        y += effect
                    rows.append({"unit": unit, "time": t, "first_treat": g, "y": y})
                unit += 1
        return pd.DataFrame(rows)

    def test_hausman_full_panel_records_all_cohorts_without_exclusion(self, edid_fit):
        fit, sdf = edid_fit
        dr = DiagnosticReport(
            fit,
            data=sdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        )
        d = dr.to_dict()
        pt = d["parallel_trends"]
        expected = sorted(float(g) for g in fit.groups)
        assert pt["cohorts_compared"] == expected
        assert pt["cohorts_excluded"] == []
        assert not any("left out" in w or "do not estimate" in w for w in d["warnings"])
        assert "left out" not in dr.summary()
        full = dr.full_report()
        assert "- cohorts_compared:" in full
        assert "- cohorts_excluded:" not in full

    def test_hausman_gap_panel_surfaces_left_out_cohorts_auto_and_precomputed(self):
        from diff_diff import BusinessReport, EfficientDiD

        df = self._gap_panel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_all = EfficientDiD(pt_assumption="all").fit(
                df, outcome="y", unit="unit", time="time", first_treat="first_treat"
            )
            fit_post = EfficientDiD(pt_assumption="post").fit(
                df, outcome="y", unit="unit", time="time", first_treat="first_treat"
            )
            pt_native = EfficientDiD.hausman_pretest(
                df, outcome="y", unit="unit", time="time", first_treat="first_treat"
            )
        assert pt_native.cohorts_compared == (4.0,)

        # 1) Automatic path on PT-All and PT-Post fits
        for fit in (fit_all, fit_post):
            dr = DiagnosticReport(
                fit,
                data=df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )
            d = dr.to_dict()
            pt = d["parallel_trends"]
            assert pt["method"] == "hausman"
            assert pt["cohorts_compared"] == [4.0]
            assert pt["cohorts_excluded"] == [3.0]
            hausman_warns = [w for w in pt.get("warnings", []) if "Hausman pretest" in w]
            assert len(hausman_warns) == 1
            assert "do not estimate the same cohorts" in hausman_warns[0]
            assert "cohort(s) 3" in hausman_warns[0]
            assert any("parallel_trends:" in w and "3" in w for w in d["warnings"])
            assert "comparing cohort(s) 4 only; cohort(s) 3 left out" in dr.summary()
            full = dr.full_report()
            assert "- cohorts_compared: `4`" in full
            assert "- cohorts_excluded: `3`" in full

        # 2) Precomputed native HausmanPretestResult path
        dr_pre = DiagnosticReport(fit_all, precomputed={"parallel_trends": pt_native})
        dp = dr_pre.to_dict()
        pt_p = dp["parallel_trends"]
        assert pt_p["method"] == "hausman"
        assert pt_p["cohorts_compared"] == [4.0]
        assert pt_p["cohorts_excluded"] == [3.0]
        assert any("cohort(s) 3" in w and "left out" in w for w in pt_p.get("warnings", []))
        assert any("parallel_trends:" in w and "cohort(s) 3" in w for w in dp["warnings"])
        assert "comparing cohort(s) 4 only; cohort(s) 3 left out" in dr_pre.summary()
        assert "- cohorts_excluded: `3`" in dr_pre.full_report()

        # 3) Replayed schema-dict round-trip does not duplicate warnings
        dr_replay = DiagnosticReport(
            fit_all, precomputed={"parallel_trends": dp["parallel_trends"]}
        )
        dr_replay_d = dr_replay.to_dict()
        assert dr_replay_d["parallel_trends"]["cohorts_compared"] == [4.0]
        assert dr_replay_d["parallel_trends"]["cohorts_excluded"] == [3.0]
        assert dr_replay_d["parallel_trends"]["warnings"] == pt_p["warnings"]

        # 4) BusinessReport parity on automatic and precomputed paths
        for br in (
            BusinessReport(
                fit_all,
                data=df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="first_treat",
            ),
            BusinessReport(fit_all, precomputed={"parallel_trends": pt_native}),
        ):
            bd = br.to_dict()
            assert bd["pre_trends"]["cohorts_compared"] == [4.0]
            assert bd["pre_trends"]["cohorts_excluded"] == [3.0]
            assert any(c["topic"] == "hausman_cohorts_excluded" for c in bd["caveats"])
            assert "comparing cohort(s) 4 only; cohort(s) 3 left out" in br.summary()
            br_full = br.full_report()
            assert "- Cohorts compared: `4`" in br_full
            assert "- Cohorts left out: `3`" in br_full

    def test_hausman_inconclusive_no_common_cohorts_auto_and_precomputed(self):
        from diff_diff import BusinessReport, EfficientDiD

        df = self._gap_panel()
        df_only3 = df[df["first_treat"] != 4]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_only3 = EfficientDiD(pt_assumption="all").fit(
                df_only3, outcome="y", unit="unit", time="time", first_treat="first_treat"
            )
            pt_empty = EfficientDiD.hausman_pretest(
                df_only3, outcome="y", unit="unit", time="time", first_treat="first_treat"
            )
        assert pt_empty.cohorts_compared == ()

        for dr in (
            DiagnosticReport(
                fit_only3,
                data=df_only3,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="first_treat",
            ),
            DiagnosticReport(fit_only3, precomputed={"parallel_trends": pt_empty}),
        ):
            d = dr.to_dict()
            pt = d["parallel_trends"]
            assert pt["method"] == "hausman"
            assert pt["verdict"] == "inconclusive"
            assert pt["cohorts_compared"] == []
            assert pt["cohorts_excluded"] == [3.0]
            assert any("cohort(s) 3" in w and "left out" in w for w in d["warnings"])
            summary = dr.summary()
            assert "Hausman PT-All vs PT-Post pretest is inconclusive" in summary
            assert "cohort(s) 3 left out" in summary
            assert "pre-period inference was undefined" not in summary
            full = dr.full_report()
            assert "- cohorts_compared: `none`" in full
            assert "- cohorts_excluded: `3`" in full

        br = BusinessReport(fit_only3, precomputed={"parallel_trends": pt_empty})
        br_summary = br.summary()
        assert "Hausman PT-All vs PT-Post pretest is inconclusive" in br_summary
        assert "cohort(s) 3 left out" in br_summary
        br_full = br.full_report()
        assert "p = nan" not in br_full
        assert "- Cohorts compared: `none`" in br_full
        assert "- Cohorts left out: `3`" in br_full

    def test_hausman_warning_about_few_clusters_reaches_the_user(self):
        """The report keeps the pretest's warnings and does not swallow them."""
        from diff_diff import BusinessReport

        rng = np.random.default_rng(3)
        data = pd.DataFrame(
            [(u, t, (3, 4, 0)[u % 3], u % 10) for u in range(90) for t in range(1, 7)],
            columns=["unit", "time", "ft", "cl"],
        )
        treated = (data["ft"] > 0) & (data["time"] >= data["ft"])
        data["y"] = 2.0 * treated + rng.normal(size=90)[data["unit"]] + rng.normal(size=len(data))
        cols = dict(outcome="y", unit="unit", time="time", first_treat="ft")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = EfficientDiD(cluster="cl").fit(data, **cols)
        for report in (DiagnosticReport, BusinessReport):
            with pytest.warns(UserWarning, match="Only 10 clusters"):
                schema = report(fit, data=data, **cols).to_dict()
            if report is DiagnosticReport:
                assert schema["parallel_trends"]["cohorts_excluded"] == []
                assert any("Only 10 clusters" in m for m in schema["parallel_trends"]["warnings"])

    def test_hausman_precomputed_ignores_malformed_cohorts_compared(self, edid_fit):
        from types import SimpleNamespace

        fit, _ = edid_fit
        for bad in ([True], [float("nan")], ["3"], "4"):
            stub = SimpleNamespace(
                statistic=1.2,
                p_value=0.4,
                df=1,
                recommendation="pt_all",
                cohorts_compared=bad,
            )
            dr = DiagnosticReport(fit, precomputed={"parallel_trends": stub})
            pt = dr.to_dict()["parallel_trends"]
            assert "cohorts_compared" not in pt
            assert "cohorts_excluded" not in pt

    def test_hausman_cohort_boundary_float_replay_and_json_edge_cases(self):
        import json
        from types import SimpleNamespace

        from diff_diff import BusinessReport
        from diff_diff.diagnostic_report import _hausman_cohort_fields

        # 1) Numeric boundary: warning naming only cohort 30 must NOT suppress cohort 3
        fit_3_30 = SimpleNamespace(groups=[3, 30, 40])
        comp, excl, warns = _hausman_cohort_fields(
            fit_3_30,
            raw_compared=(40.0,),
            existing_warnings=[
                "Hausman pretest: PT-All and PT-Post do not estimate the same cohorts "
                "on this panel (cohort(s) 30 are estimated under PT-All only)."
            ],
        )
        assert comp == [40.0]
        assert excl == [3.0, 30.0]
        assert any("cohort(s) 3, 30 are left out" in w for w in warns)

        # 2) Float cohorts format without losing fractional parts
        fit_float = SimpleNamespace(groups=[2020.5, 2021.5])
        comp_f, excl_f, warns_f = _hausman_cohort_fields(fit_float, raw_compared=(2021.5,))
        assert comp_f == [2021.5]
        assert excl_f == [2020.5]
        assert any("2021.5" in w and "2020.5" in w for w in warns_f)

        # 3) Replaying a schema dict into a different fit drops stale exclusions
        #    and flags cohorts in cohorts_compared absent from the new fit's groups
        fit_other = SimpleNamespace(groups=[4, 5])
        comp_r, excl_r, warns_r = _hausman_cohort_fields(
            fit_other,
            raw_compared=[4.0, 9.0],
            raw_excluded=[3.0],
        )
        assert comp_r == [4.0, 9.0]
        assert excl_r == [5.0]
        assert any("cohort(s) 5 are left out" in w for w in warns_r)
        assert any("cohort(s) 9 not present" in w for w in warns_r)

        # 4) Empty cohorts_compared with no fit.groups and an unrelated Hausman warning
        #    still emits the no-cohorts inconclusive warning; overlapping compared and
        #    explicit_excluded when fit.groups is absent stays disjoint.
        stub_no_groups = SimpleNamespace()
        comp_e, excl_e, warns_e = _hausman_cohort_fields(
            stub_no_groups,
            raw_compared=(),
            existing_warnings=["Hausman pretest: ridge regularization applied."],
        )
        assert comp_e == []
        assert excl_e is None
        assert any("compared no cohorts" in w for w in warns_e)
        comp_ov, excl_ov, _ = _hausman_cohort_fields(
            stub_no_groups,
            raw_compared=[3.0, 4.0],
            raw_excluded=[3.0, 5.0],
        )
        assert comp_ov == [3.0, 4.0]
        assert excl_ov == [5.0]

        # 5) JSON serializability on DR and BR schemas for gap panel
        df = self._gap_panel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from diff_diff import EfficientDiD

            fit_all = EfficientDiD(pt_assumption="all").fit(
                df, outcome="y", unit="unit", time="time", first_treat="first_treat"
            )
        dr = DiagnosticReport(
            fit_all,
            data=df,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )
        br = BusinessReport(
            fit_all,
            data=df,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )
        dr_json = json.loads(json.dumps(dr.to_dict()))
        br_json = json.loads(json.dumps(br.to_dict()))
        assert dr_json["parallel_trends"]["cohorts_compared"] == [4.0]
        assert dr_json["parallel_trends"]["cohorts_excluded"] == [3.0]
        assert br_json["pre_trends"]["cohorts_compared"] == [4.0]
        assert br_json["pre_trends"]["cohorts_excluded"] == [3.0]


# ---------------------------------------------------------------------------
# SDiD native
# ---------------------------------------------------------------------------
class TestSDiDNative:
    def test_sdid_pt_uses_synthetic_fit_method(self, sdid_fit):
        fit, _ = sdid_fit
        pt = DiagnosticReport(fit).to_dict()["parallel_trends"]
        assert pt["method"] == "synthetic_fit"
        assert pt["verdict"] == "design_enforced_pt"
        assert isinstance(pt.get("pre_treatment_fit_rmse"), float)
        assert np.isfinite(pt["pre_treatment_fit_rmse"])

    def test_sdid_single_pre_period_fit_is_skipped_not_nan(self):
        """A 1-pre-period SDiD fit is legal but its shape-only
        ``pre_treatment_fit`` is NaN; the PT analogue must report ``skipped``
        (never a narrative "RMSE = nan"), while the raw NaN still flows into
        the native-diagnostics data surface by the library's NaN convention."""
        rng = np.random.default_rng(3)
        rows = []
        for u in range(10):
            is_treated = 1 if u < 2 else 0
            for t in range(3):
                rows.append(
                    {
                        "unit": u,
                        "time": t,
                        "outcome": 2.0 * t + (5.0 if is_treated else 0.0) + rng.normal(0, 0.5),
                        "treated": is_treated,
                    }
                )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = dd.SyntheticDiD().fit(
                pd.DataFrame(rows),
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="time",
                post_periods=[1, 2],
            )
            assert np.isnan(fit.pre_treatment_fit)
            report = DiagnosticReport(fit).to_dict()
        pt = report["parallel_trends"]
        assert pt["status"] == "skipped"
        assert "pre_treatment_fit_rmse" not in pt
        assert "fewer than 2 pre-periods" in pt["reason"]
        native = report["estimator_native_diagnostics"]
        assert native["status"] == "ran"
        assert np.isnan(native["pre_treatment_fit"])

    def test_sdid_native_section_populated(self, sdid_fit):
        fit, _ = sdid_fit
        native = DiagnosticReport(fit).to_dict()["estimator_native_diagnostics"]
        assert native["status"] == "ran"
        assert native["estimator"] == "SyntheticDiD"
        assert "weight_concentration" in native
        assert "in_time_placebo" in native
        assert "zeta_sensitivity" in native

    def test_sdid_does_not_call_honest_did(self, sdid_fit):
        """HonestDiD sensitivity should NOT run on SDiD (native path used instead)."""
        fit, _ = sdid_fit
        with patch("diff_diff.honest_did.HonestDiD.sensitivity_analysis") as mock:
            DiagnosticReport(fit).to_dict()
            mock.assert_not_called()


class TestSCMNative:
    """Classic SCM routes to the fit-based PT analogue + native diagnostics."""

    def test_scm_applicable_checks(self, scm_fit):
        res, _ = scm_fit
        applicable = DiagnosticReport(res).applicable_checks
        assert "estimator_native" in applicable
        assert "parallel_trends" in applicable  # design-enforced fit analogue
        # SCM is not HonestDiD/heterogeneity territory (one treated unit).
        assert "sensitivity" not in applicable
        assert "heterogeneity" not in applicable

    def test_scm_pt_uses_scm_fit_method(self, scm_fit):
        res, _ = scm_fit
        pt = DiagnosticReport(res).to_dict()["parallel_trends"]
        assert pt["method"] == "scm_fit"
        assert pt["verdict"] == "design_enforced_pt"
        assert isinstance(pt.get("pre_treatment_fit_rmse"), float)

    def test_scm_native_section_populated(self, scm_fit):
        res, _ = scm_fit
        native = DiagnosticReport(res).to_dict()["estimator_native_diagnostics"]
        assert native["status"] == "ran"
        assert native["estimator"] == "SyntheticControl"
        assert isinstance(native["pre_rmspe"], float)
        assert "herfindahl" in native["weight_concentration"]
        # Placebo is opt-in: NOT auto-run inside the report.
        assert native["in_space_placebo"]["status"] == "not_run"
        # The ADH-2015 diagnostics are also opt-in: surfaced as "not_run" stubs until
        # the user calls leave_one_out() / in_time_placebo().
        assert native["leave_one_out"]["status"] == "not_run"
        assert native["in_time_placebo"]["status"] == "not_run"

    def test_scm_native_surfaces_placebo_after_optin_run(self, scm_fit):
        res, _ = scm_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res.in_space_placebo()
            native = DiagnosticReport(res).to_dict()["estimator_native_diagnostics"]
        block = native["in_space_placebo"]
        assert block["n_placebos"] == res.n_placebos
        assert block["placebo_p_value"] == pytest.approx(res.placebo_p_value)

    def test_scm_native_surfaces_leave_one_out_after_optin_run(self, scm_fit):
        res, _ = scm_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res.leave_one_out()
            native = DiagnosticReport(res).to_dict()["estimator_native_diagnostics"]
        block = native["leave_one_out"]
        assert block["status"] == "ran"
        assert block["att_range"] is not None and len(block["att_range"]) == 2

    def test_scm_native_surfaces_in_time_placebo_after_optin_run(self, scm_fit):
        res, _ = scm_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res.in_time_placebo()
            native = DiagnosticReport(res).to_dict()["estimator_native_diagnostics"]
        block = native["in_time_placebo"]
        assert block["status"] == "ran" and block["n_dates"] >= 1

    def test_scm_native_confidence_set_not_run_stub(self, scm_fit):
        # Firpo-Possebom test-inversion confidence set is opt-in, like the placebos.
        res, _ = scm_fit
        native = DiagnosticReport(res).to_dict()["estimator_native_diagnostics"]
        assert native["confidence_set"]["status"] == "not_run"

    def test_scm_native_surfaces_confidence_set_after_optin_run(self, scm_fit):
        res, _ = scm_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res.confidence_set(family="constant", gamma=0.34)  # J=4 -> gamma > 1/(J+1)
            native = DiagnosticReport(res).to_dict()["estimator_native_diagnostics"]
        block = native["confidence_set"]
        assert block["status"] in ("ran", "empty", "unbounded")
        assert block["family"] == "constant" and block["parameter"] == "c"
        assert block["gamma"] == pytest.approx(0.34)

    def test_scm_native_conformal_not_run_stub(self, scm_fit):
        # CWZ (2021) conformal inference is opt-in, like the placebos / confidence set.
        res, _ = scm_fit
        native = DiagnosticReport(res).to_dict()["estimator_native_diagnostics"]
        assert native["conformal_inference"]["status"] == "not_run"

    def test_scm_native_surfaces_conformal_after_optin_run(self, scm_fit):
        res, _ = scm_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res.conformal_test(0.0, scheme="moving_block")
            native = DiagnosticReport(res).to_dict()["estimator_native_diagnostics"]
        block = native["conformal_inference"]
        assert block["status"] == "ran"
        assert block["kind"] == "joint"
        assert block["scheme"] == "moving_block"
        assert 0.0 < block["p_value"] <= 1.0

    def test_scm_native_surfaces_pointwise_unbounded_count(self, scm_fit):
        # moving-block pointwise -> |Pi|=T0+1=7; alpha=0.05 < 1/7 -> every period unbounded.
        # The native block must surface n_unbounded so consumers see the granularity state.
        res, _ = scm_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res.conformal_confidence_intervals(alpha=0.05, scheme="moving_block")
            native = DiagnosticReport(res).to_dict()["estimator_native_diagnostics"]
        block = native["conformal_inference"]
        assert block["kind"] == "pointwise"
        assert block["n_unbounded"] == res.n_post_periods

    def test_scm_does_not_call_honest_did(self, scm_fit):
        """HonestDiD sensitivity should NOT run on SCM (fit-based / native path)."""
        res, _ = scm_fit
        with patch("diff_diff.honest_did.HonestDiD.sensitivity_analysis") as mock:
            DiagnosticReport(res).to_dict()
            mock.assert_not_called()

    def test_scm_significance_not_marked_done_until_placebo_run(self, scm_fit):
        """SCM significance is the OPT-IN in-space placebo, which DR never runs.

        Unlike SDiD/TROP (whose native block IS the sensitivity work), SCM's
        native block only reports the placebo as ``not_run``, so the in-space
        placebo next-step must persist — significance is not complete merely
        because the native diagnostics ran.
        """
        res, _ = scm_fit  # the fixture does NOT run the placebo
        schema = DiagnosticReport(res).to_dict()
        labels = " ".join(s.get("label", "") for s in schema.get("next_steps", [])).lower()
        # Target the IN-SPACE step specifically (the in-time-placebo step's label also
        # contains "placebo" but is a different, always-on ADH-2015 recommendation).
        assert "in-space placebo" in labels  # the significance recommendation surfaces

    def test_scm_placebo_step_completes_after_run(self, scm_fit):
        """Once the opt-in in-space placebo has been run, DR stops recommending it."""
        res, _ = scm_fit
        before = DiagnosticReport(res).to_dict()["next_steps"]
        assert any("in-space placebo" in s.get("label", "").lower() for s in before)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res.in_space_placebo()  # opt-in significance procedure now done
        after = DiagnosticReport(res).to_dict()["next_steps"]
        # The in-space step is suppressed; the (differently-tagged) in-time-placebo
        # and leave-one-out recommendations are unaffected.
        assert not any("in-space placebo" in s.get("label", "").lower() for s in after)

    def test_scm_rejects_precomputed_parallel_trends_and_sensitivity(self, scm_fit):
        # Like SDiD/TROP, SCM computes its PT verdict internally (the scm_fit
        # design-enforced pre-fit), so a precomputed parallel_trends p-value payload
        # is methodology-incompatible and rejected — as is sensitivity (no HonestDiD
        # analogue). SCM's PT still runs natively (scm_fit) without a precomputed input.
        res, _ = scm_fit
        with pytest.raises(ValueError, match="estimator_native_diagnostics"):
            DiagnosticReport(res, precomputed={"parallel_trends": {"joint_p_value": 0.5}})
        with pytest.raises(ValueError, match="estimator_native_diagnostics"):
            DiagnosticReport(res, precomputed={"sensitivity": {"breakdown_M": 1.0}})
        # Without a precomputed input, the native scm_fit PT verdict still renders.
        assert DiagnosticReport(res).to_dict()["parallel_trends"]["method"] == "scm_fit"

    def test_scm_pt_prose_is_scm_specific_not_sdid(self, scm_fit):
        # The design_enforced_pt prose must describe SCM's donor-weighted, single-
        # treated-unit, placebo-based identification — NOT SDiD's weighted-PT analogue.
        res, _ = scm_fit
        interp = DiagnosticReport(res).to_dict()["overall_interpretation"].lower()
        assert "in-space placebo" in interp or "donor-weighted" in interp
        assert "sdid" not in interp

    def test_scm_target_parameter_is_named(self, scm_fit):
        res, _ = scm_fit
        tp = DiagnosticReport(res).to_dict()["target_parameter"]
        assert "unrecognized" not in tp["name"].lower()
        assert "scm" in tp["name"].lower() or "synthetic control" in tp["name"].lower()

    def test_scm_generic_placebo_section_points_to_native(self, scm_fit):
        # The generic ``placebo`` section must not claim placebo is "not yet
        # implemented" for SCM — its in-space placebo IS implemented and surfaced
        # under estimator_native_diagnostics (avoids contradictory report state).
        res, _ = scm_fit
        reason = (DiagnosticReport(res).to_dict()["placebo"].get("reason") or "").lower()
        assert "not yet implemented" not in reason
        assert "in_space_placebo" in reason or "estimator_native" in reason

    def test_scm_native_marks_infeasible_placebo(self):
        # An attempted-but-infeasible placebo (here J<2) surfaces an explicit
        # status="infeasible" + reason in _scm_native, not a bare NaN p-value.
        rng = np.random.default_rng(0)
        T, T0 = 8, 6
        years = list(range(2000, 2000 + T))
        d0 = rng.normal(10, 2, T)
        treated = d0 + rng.normal(0, 0.1, T)
        treated[T0:] += 3.0
        rows = [{"unit": "d0", "year": years[t], "y": d0[t], "treated": 0} for t in range(T)]
        rows += [
            {"unit": "treated", "year": years[t], "y": treated[t], "treated": int(t >= T0)}
            for t in range(T)
        ]
        df = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SyntheticControl(seed=0, n_starts=1).fit(df, "y", "treated", "unit", "year")
            res.in_space_placebo()  # only 1 donor -> infeasible
            native = DiagnosticReport(res).to_dict()["estimator_native_diagnostics"]
        block = native["in_space_placebo"]
        assert block["status"] == "infeasible"
        assert np.isnan(block["placebo_p_value"]) and "reason" in block


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------
class TestErrorHandling:
    def test_sensitivity_error_does_not_break_report(self, cs_fit):
        """A failing diagnostic records its error in the section; the report still renders."""
        fit, _ = cs_fit

        def _raise(*args, **kwargs):
            raise RuntimeError("synthetic test failure")

        with patch("diff_diff.honest_did.HonestDiD.sensitivity_analysis", side_effect=_raise):
            dr = DiagnosticReport(fit)
            schema = dr.to_dict()
            sens = schema["sensitivity"]
            assert sens["status"] == "error"
            assert "synthetic test failure" in sens["reason"]
            # Other sections still ran.
            assert schema["parallel_trends"]["status"] == "ran"


# ---------------------------------------------------------------------------
# Overall prose
# ---------------------------------------------------------------------------
class TestOverallInterpretation:
    def test_overall_interpretation_nonempty_for_fit(self, cs_fit):
        fit, sdf = cs_fit
        dr = DiagnosticReport(
            fit,
            data=sdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        )
        prose = dr.summary()
        assert isinstance(prose, str)
        assert len(prose) > 50  # a real paragraph

    def test_full_report_has_headers(self, cs_fit):
        fit, sdf = cs_fit
        dr = DiagnosticReport(
            fit,
            data=sdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        )
        md = dr.full_report()
        assert "# Diagnostic Report" in md
        assert "## Overall Interpretation" in md
        assert "## Parallel trends" in md
        assert "## HonestDiD sensitivity" in md


class TestDRFragilePhrasingIsGridAware:
    """CI review on PR #341 R1: DR's ``overall_interpretation``
    fragile-sensitivity sentence must be gated on the actual
    evaluated grid, not just on ``breakdown_M``. ``breakdown_M`` is
    the interpolated threshold between grid points; "smallest grid
    point fails" is only a valid claim when the smallest actually-
    evaluated M has ``robust_to_zero == False``. Mirrors the BR test
    class ``TestCanonicalValidationSurfaceFixes``.
    """

    @staticmethod
    def _grid(breakdown_m, grid_rows):
        """Build a sensitivity block with a populated grid, matching
        the schema ``_check_sensitivity`` emits."""
        return {
            "status": "ran",
            "method": "relative_magnitude",
            "breakdown_M": breakdown_m,
            "conclusion": "fragile",
            "grid": [
                {
                    "M": row["M"],
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "bound_lower": 0.0,
                    "bound_upper": 0.0,
                    "robust_to_zero": row["robust_to_zero"],
                }
                for row in grid_rows
            ],
        }

    def _render(self, sens_block):
        """Call the DR overall-interpretation renderer on a minimal
        schema that has our sensitivity block and otherwise skipped
        sections (so the fragile-sensitivity branch fires alone)."""
        from diff_diff.diagnostic_report import _render_overall_interpretation

        schema = {
            "schema_version": "2.0",
            "estimator": {"class_name": "CallawaySantAnnaResults", "display_name": "CS"},
            "headline_metric": {
                "status": "ran",
                "effect": 0.5,
                "se": 0.1,
                "p_value": 0.0,
                "ci_lower": 0.3,
                "ci_upper": 0.7,
                "is_significant": True,
                "sign": "positive",
                "alpha": 0.05,
            },
            "parallel_trends": {"status": "skipped", "reason": "stub"},
            "pretrends_power": {"status": "skipped", "reason": "stub"},
            "sensitivity": sens_block,
            "placebo": {"status": "skipped", "reason": "stub"},
            "bacon": {"status": "skipped", "reason": "stub"},
            "design_effect": {"status": "skipped", "reason": "stub"},
            "heterogeneity": {"status": "skipped", "reason": "stub"},
            "epv": {"status": "skipped", "reason": "stub"},
            "estimator_native_diagnostics": {"status": "not_applicable"},
            "skipped": {},
            "warnings": [],
            "next_steps": [],
        }
        return _render_overall_interpretation(schema, {})

    def test_dr_grid_that_ends_before_the_breakdown_value(self):
        """``breakdown_M=None`` means not reached on the grid, not "robust"."""
        rows = [{"M": 0.5, "robust_to_zero": True}, {"M": 2.0, "robust_to_zero": True}]
        prose = self._render(self._grid(breakdown_m=None, grid_rows=rows))
        assert (
            "across the entire HonestDiD grid (up to M = 2); the breakdown value was not reached."
        ) in prose
        assert "robust to plausible" not in prose

    def test_dr_smallest_grid_m_fails_uses_smallest_m_wording(self):
        """Castle Doctrine pattern: grid ``[0.5, 1.0, ...]`` with M=0.5
        already non-robust. DR emits "smallest M evaluated (M = 0.5)".
        """
        sens = self._grid(
            breakdown_m=0.0,
            grid_rows=[
                {"M": 0.5, "robust_to_zero": False},
                {"M": 1.0, "robust_to_zero": False},
            ],
        )
        prose = self._render(sens)
        assert "smallest M evaluated on the sensitivity grid" in prose
        assert "M = 0.5" in prose
        assert "0x the pre-period variation" not in prose

    def test_dr_smallest_grid_m_robust_falls_through_to_multiplier(self):
        """Grid starting at M=0 with smallest point still robust.
        ``breakdown_M=0.03`` is the interpolated threshold between
        M=0 and M=0.25; DR must NOT claim the smallest grid point
        failed (it didn't) and must use the multiplier wording
        instead.
        """
        sens = self._grid(
            breakdown_m=0.03,
            grid_rows=[
                {"M": 0.0, "robust_to_zero": True},
                {"M": 0.25, "robust_to_zero": False},
            ],
        )
        prose = self._render(sens)
        assert "smallest M evaluated on the sensitivity grid" not in prose
        assert "0.03x" in prose

    def test_dr_normal_fragile_keeps_multiplier(self):
        """Normal fragile value (e.g., 0.3) still quotes the multiplier."""
        sens = self._grid(
            breakdown_m=0.3,
            grid_rows=[
                {"M": 0.5, "robust_to_zero": True},
                {"M": 1.0, "robust_to_zero": True},
            ],
        )
        prose = self._render(sens)
        assert "0.3x" in prose
        assert "smallest M evaluated on the sensitivity grid" not in prose

    def test_dr_nan_robust_cis_are_not_assessed(self):
        """Issue #1393: NaN robust CIs mean the grid could not be assessed,
        not that the interval includes zero at every M."""
        sens = self._grid(
            breakdown_m=0.0,
            grid_rows=[
                {"M": 0.5, "robust_to_zero": False},
                {"M": 1.0, "robust_to_zero": False},
            ],
        )
        for point in sens["grid"]:
            point["ci_lower"] = float("nan")
            point["ci_upper"] = float("nan")
        prose = self._render(sens)
        assert "could not be assessed" in prose
        assert "includes zero" not in prose
        assert "fragile" not in prose


@pytest.fixture(scope="module")
def undefined_fit():
    from diff_diff import SurveyDesign

    rng = np.random.default_rng(0)
    rows = []
    for u in range(90):
        g = [0, 4, 5][u % 3]
        a = rng.normal()
        for t in range(1, 8):
            rows.append((u, t, g, a + 0.2 * t + (g > 0 and t >= g) + rng.normal() * 0.5, 1.0))
    data = pd.DataFrame(rows, columns=["unit", "time", "g", "y", "w"])
    design = SurveyDesign(weights="w", strata="unit", psu="unit", lonely_psu="adjust")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = CallawaySantAnna(base_period="universal").fit(
            data, "y", "unit", "time", "g", survey_design=design
        )
    return fit, data


class TestUndefinedHonestDiDBounds:
    """Issue #1393: when HonestDiD returns NaN bounds at every grid point
    (e.g. a survey design with no residual degrees of freedom), both reports
    must say robustness could not be assessed, not that the interval
    includes zero."""

    def test_sensitivity_bounds_are_nan(self, undefined_fit):
        fit, data = undefined_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sens = DiagnosticReport(
                fit, data=data, outcome="y", unit="unit", time="time", first_treat="g"
            ).to_dict()["sensitivity"]
        assert sens["status"] == "ran"
        assert sens["grid"]
        assert all(
            np.isnan(point["ci_lower"]) and np.isnan(point["ci_upper"]) for point in sens["grid"]
        )

    def test_diagnostic_report_says_could_not_be_assessed(self, undefined_fit):
        fit, data = undefined_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = DiagnosticReport(
                fit, data=data, outcome="y", unit="unit", time="time", first_treat="g"
            )
            texts = [report.summary(), report.full_report()]
            schema = report.to_dict()
            table = report.run_all().to_dataframe().set_index("check")
        assert pd.isna(table.loc["sensitivity", "headline"])
        assert "undefined at every M" in table.loc["sensitivity", "reason"]
        assert schema["sensitivity"]["conclusion"] == "not_assessed"
        assert schema["schema_version"] == "4.0"
        assert schema["sensitivity"]["target_is_headline"] is False
        assert "robust confidence interval of the analyzed target (" in texts[0]
        for text in texts:
            assert "could not be assessed" in text
            assert "includes zero" not in text
            assert "fragile" not in text
            assert "breakdown_M" not in text

    @pytest.mark.parametrize("defined", [False, True])
    def test_pre_trends_sentence_points_only_to_defined_intervals(self, undefined_fit, defined):
        from diff_diff import BusinessReport
        from diff_diff.diagnostic_report import _render_overall_interpretation

        fit, data = undefined_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = DiagnosticReport(
                fit, data=data, outcome="y", unit="unit", time="time", first_treat="g"
            ).run_all()
            schema = dict(results.schema)
            schema["parallel_trends"] = {
                "status": "ran",
                "method": "joint_wald",
                "verdict": "no_detected_violation",
                "joint_p_value": 0.6,
            }
            schema["pretrends_power"] = {"status": "ran", "tier": "moderately_powered"}
            if defined:
                grid = [
                    dict(point, ci_lower=0.1, ci_upper=1.0, robust_to_zero=True)
                    for point in schema["sensitivity"]["grid"]
                ]
                schema["sensitivity"] = dict(schema["sensitivity"], grid=grid)
            texts = [
                _render_overall_interpretation(schema, {}),
                BusinessReport(fit, diagnostics=replace(results, schema=schema)).summary(),
            ]
        for text in texts:
            assert ("See the sensitivity analysis below" in text) is defined

    def test_business_report_headline_has_no_breakdown_value(self, undefined_fit):
        """Also when the sensitivity analysis is about the headline itself."""
        from diff_diff import BusinessReport

        fit, data = undefined_fit
        columns = dict(data=data, outcome="y", unit="unit", time="time", first_treat="g")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = DiagnosticReport(fit, **columns).run_all()
            sensitivity = results.schema["sensitivity"]
            assert sensitivity["breakdown_M"] == 0
            sensitivity["target_is_headline"] = True
            try:
                headline = BusinessReport(fit, diagnostics=results).to_dict()["headline"]
            finally:
                sensitivity["target_is_headline"] = False
        assert headline["breakdown_M"] is None

    def test_business_report_says_could_not_be_assessed(self, undefined_fit):
        from diff_diff import BusinessReport

        fit, data = undefined_fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = BusinessReport(
                fit, data=data, outcome="y", unit="unit", time="time", first_treat="g"
            )
        summary = report.summary()
        assert "could not be assessed" in summary
        assert "includes zero" not in summary
        assert "fragile" not in summary
        assert "robust confidence interval of the analyzed target (" in summary
        schema = report.to_dict()
        assert schema["schema_version"] == "5.0"
        assert schema["sensitivity"]["conclusion"] == "not_assessed"
        assert not any(c.get("topic") == "sensitivity_fragility" for c in schema["caveats"])
        full = report.full_report()
        assert "undefined at every M evaluated on the sensitivity grid" in full
        assert "Breakdown M:" not in full
        assert "Conclusion: `fragile`" not in full


# ---------------------------------------------------------------------------
# Public result class
# ---------------------------------------------------------------------------
class TestDiagnosticReportResults:
    def test_run_all_returns_dataclass(self, twfe_fit):
        fit, _ = twfe_fit
        dr = DiagnosticReport(fit)
        results = dr.run_all()
        assert isinstance(results, DiagnosticReportResults)
        assert isinstance(results.applicable_checks, tuple)
        assert isinstance(results.schema, dict)

    def test_run_all_is_idempotent(self, twfe_fit):
        fit, _ = twfe_fit
        dr = DiagnosticReport(fit)
        a = dr.run_all()
        b = dr.run_all()
        assert a is b  # cached


class TestDCDHParallelTrendsViaPlaceboEventStudy:
    """Regression for the round-6 P1 finding that dCDH was advertised as
    PT-applicable but ``_collect_pre_period_coefs`` never read
    ``placebo_event_study``, so the PT check was silently skipped even
    on fits with valid placebo horizons.
    """

    def _stub(self, with_placebo: bool):
        class ChaisemartinDHaultfoeuilleResults:
            pass

        stub = ChaisemartinDHaultfoeuilleResults()
        stub.att = 1.0
        stub.att = 1.0
        stub.se = 0.2
        stub.p_value = 0.001
        stub.conf_int = (0.6, 1.4)
        stub.alpha = 0.05
        stub.n_obs = 100
        stub.n_treated = 40
        stub.n_control = 60
        stub.survey_metadata = None
        stub.event_study_effects = None
        if with_placebo:
            stub.placebo_event_study = {
                -3: {
                    "effect": 0.05,
                    "se": 0.1,
                    "p_value": 0.62,
                    "conf_int": (-0.15, 0.25),
                    "n_obs": 40,
                },
                -2: {
                    "effect": -0.08,
                    "se": 0.09,
                    "p_value": 0.38,
                    "conf_int": (-0.26, 0.10),
                    "n_obs": 45,
                },
                -1: {
                    "effect": 0.04,
                    "se": 0.10,
                    "p_value": 0.69,
                    "conf_int": (-0.16, 0.24),
                    "n_obs": 50,
                },
            }
        else:
            stub.placebo_event_study = None
        return stub

    def test_pt_check_reads_placebo_event_study(self):
        stub = self._stub(with_placebo=True)
        dr = DiagnosticReport(stub).run_all()
        pt = dr.schema["parallel_trends"]
        assert (
            pt["status"] == "ran"
        ), f"dCDH PT check must run on a fit with placebo_event_study; got {pt}"
        # Per-period rows should come from the placebo keys (negative horizons).
        per_period = pt.get("per_period") or pt.get("periods") or []
        assert per_period, "PT output must include per-period rows"
        periods = [row.get("period") for row in per_period]
        assert all(
            isinstance(p, int) and p < 0 for p in periods
        ), f"dCDH PT must use negative placebo horizons; got {periods}"

    def test_pt_check_skips_when_no_placebo_event_study(self):
        stub = self._stub(with_placebo=False)
        dr = DiagnosticReport(stub).run_all()
        pt = dr.schema["parallel_trends"]
        assert (
            pt["status"] == "skipped"
        ), f"dCDH PT must skip when placebo_event_study is missing; got {pt}"


class TestHeterogeneityPostTreatmentOnly:
    """Regression for the round-6 P1 finding that ``_check_heterogeneity``
    was mixing pre- and post-treatment coefficients into the CV / range /
    sign-consistency summary.
    """

    def test_event_study_filters_pre_period_and_reference_markers(self):
        class CallawaySantAnnaResults:
            pass

        stub = CallawaySantAnnaResults()
        # Event study: pre horizons (rel<0), the reference row (is_reference),
        # non-finite row, and two valid post rows.
        stub.event_study_effects = {
            -2: {"effect": -3.0, "se": 0.2, "n_groups": 15},
            -1: {"effect": 0.0, "se": float("nan"), "is_reference": True},  # reference row
            0: {"effect": 1.0, "se": 0.2, "n_groups": 15},
            1: {"effect": 2.0, "se": 0.2, "n_groups": 12},
            2: {"effect": float("nan"), "se": 0.2, "n_groups": 5},  # non-finite
        }
        stub.att = 1.5
        stub.se = 0.1
        stub.p_value = 0.001
        stub.conf_int = (1.3, 1.7)
        stub.alpha = 0.05
        stub.n_obs = 100
        stub.n_treated = 40
        stub.n_control = 60
        stub.survey_metadata = None
        stub.base_period = "universal"

        dr = DiagnosticReport(
            stub,
            run_parallel_trends=False,
            run_sensitivity=False,
            run_bacon=False,
        ).run_all()
        het = dr.schema["heterogeneity"]
        assert het["status"] == "ran"
        assert het["source"] == "event_study_effects_post"
        # Only rel>=0, finite, non-reference rows: {1.0, 2.0}.
        assert het["n_effects"] == 2
        assert het["min"] == pytest.approx(1.0)
        assert het["max"] == pytest.approx(2.0)
        assert het["sign_consistent"] is True


# ---------------------------------------------------------------------------
# Round-40 P1: survey-design threading for fit-faithful replay
# ---------------------------------------------------------------------------
class TestSurveyDesignThreading:
    """Round-40 P1 CI review on PR #318: when a fitted result carries
    ``survey_metadata``, Goodman-Bacon and the simple 2x2 PT helper
    cannot be faithfully replayed without the original ``SurveyDesign``.

    DR must:
      * accept a ``survey_design`` kwarg;
      * thread it to ``BaconDecomposition.fit(survey_design=...)`` when the
        user supplies it;
      * skip Bacon with an explicit reason when ``survey_metadata`` is
        set but ``survey_design`` is not supplied;
      * skip the simple 2x2 PT check with an explicit reason on
        survey-backed ``DiDResults`` (the helper has no
        ``survey_design`` parameter).
    """

    def _did_with_survey(self):
        from types import SimpleNamespace

        class DiDResults:
            pass

        obj = DiDResults()
        obj.att = 1.0
        obj.se = 0.2
        obj.t_stat = 5.0
        obj.p_value = 0.001
        obj.conf_int = (0.6, 1.4)
        obj.alpha = 0.05
        obj.n_obs = 400
        obj.n_treated = 100
        obj.n_control = 300
        obj.survey_metadata = SimpleNamespace(
            design_effect=1.25,
            effective_n=320.0,
            weight_type="pweight",
            n_strata=None,
            n_psu=None,
            df_survey=20.0,
            replicate_method=None,
        )
        obj.inference_method = "analytical"
        return obj

    def _staggered_stub_with_survey(self):
        """Lightweight CS-like stub carrying survey_metadata for Bacon gating."""
        from types import SimpleNamespace

        class CallawaySantAnnaResults:
            pass

        obj = CallawaySantAnnaResults()
        obj.att = 1.0
        obj.se = 0.2
        obj.p_value = 0.001
        obj.conf_int = (0.6, 1.4)
        obj.alpha = 0.05
        obj.n_obs = 600
        obj.n_treated = 200
        obj.n_control_units = 400
        obj.survey_metadata = SimpleNamespace(
            design_effect=1.5,
            effective_n=400.0,
            weight_type="pweight",
            n_strata=None,
            n_psu=None,
            df_survey=30.0,
            replicate_method=None,
        )
        obj.event_study_effects = None
        return obj

    def test_survey_backed_did_skips_2x2_pt_with_reason(self):
        """Survey-backed ``DiDResults`` must skip the 2x2 PT helper
        (``utils.check_parallel_trends`` is unweighted) and produce a
        skip reason naming the survey-design replay requirement.
        """
        obj = self._did_with_survey()
        import pandas as pd

        panel = pd.DataFrame(
            {
                "outcome": [1.0, 2.0, 1.1, 2.2],
                "post": [0, 1, 0, 1],
                "treated": [0, 0, 1, 1],
            }
        )
        dr = DiagnosticReport(
            obj,
            data=panel,
            outcome="outcome",
            time="post",
            treatment="treated",
        )
        assert "parallel_trends" not in dr.applicable_checks
        reason = dr.skipped_checks["parallel_trends"]
        assert "survey design" in reason.lower()
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "skipped"

    def test_survey_backed_did_skips_2x2_pt_even_when_survey_design_supplied(self):
        """Round-41 P3 regression: supplying ``survey_design`` does NOT
        unlock the simple 2x2 PT helper. ``utils.check_parallel_trends``
        has no survey-aware variant, so the helper cannot consume the
        design even when it is available; the check is skipped
        unconditionally on a survey-backed ``DiDResults`` and the skip
        reason must point the user at the precomputed-PT opt-in rather
        than imply that ``survey_design`` would have helped.
        """
        import pandas as pd

        obj = self._did_with_survey()
        panel = pd.DataFrame(
            {
                "outcome": [1.0, 2.0, 1.1, 2.2],
                "post": [0, 1, 0, 1],
                "treated": [0, 0, 1, 1],
            }
        )
        sentinel_design = object()
        dr = DiagnosticReport(
            obj,
            data=panel,
            outcome="outcome",
            time="post",
            treatment="treated",
            survey_design=sentinel_design,
        )
        # Supplying survey_design does not unlock 2x2 PT.
        assert "parallel_trends" not in dr.applicable_checks
        reason = dr.skipped_checks["parallel_trends"]
        # Reason must point at the precomputed-PT opt-in and must not
        # claim ``survey_design`` fixes this path.
        assert "precomputed" in reason.lower()
        assert "parallel_trends" in reason.lower()
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "skipped"

    def test_survey_backed_did_with_precomputed_pt_runs(self):
        """When the user supplies ``precomputed={'parallel_trends': ...}``
        on a survey-backed DiDResults, DR must honor the override rather
        than skip with the survey-design reason.
        """
        obj = self._did_with_survey()
        precomputed_pt = {
            "p_value": 0.42,
            "treated_trend": 0.05,
            "control_trend": 0.04,
            "trend_difference": 0.01,
            "t_statistic": 0.8,
        }
        dr = DiagnosticReport(
            obj,
            precomputed={"parallel_trends": precomputed_pt},
        )
        assert "parallel_trends" in dr.applicable_checks
        pt = dr.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"

    def test_survey_backed_staggered_skips_bacon_without_survey_design(self):
        """CS-like survey-backed fit: Bacon replay must skip with a
        reason naming the survey-design requirement rather than produce
        an unweighted decomposition for a weighted estimate.
        """
        obj = self._staggered_stub_with_survey()
        import pandas as pd

        panel = pd.DataFrame(
            {
                "outcome": [1.0, 2.0, 1.1, 2.2, 1.2, 2.3, 1.3, 2.4],
                "unit": [1, 1, 2, 2, 3, 3, 4, 4],
                "period": [1, 2, 1, 2, 1, 2, 1, 2],
                "first_treat": [0, 0, 0, 0, 2, 2, 2, 2],
            }
        )
        dr = DiagnosticReport(
            obj,
            data=panel,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
        )
        assert "bacon" not in dr.applicable_checks
        reason = dr.skipped_checks["bacon"]
        assert "survey design" in reason.lower()
        assert "survey_design" in reason or "SurveyDesign" in reason
        bacon = dr.to_dict()["bacon"]
        assert bacon["status"] == "skipped"

    def test_survey_backed_staggered_threads_survey_design_to_bacon(self):
        """When ``survey_design`` is supplied, Bacon applicability flips
        back to runnable and ``BaconDecomposition.fit`` is invoked with the
        survey design. Assert via ``unittest.mock.patch`` that the
        kwarg is forwarded.
        """
        from unittest.mock import MagicMock, patch

        obj = self._staggered_stub_with_survey()
        import pandas as pd

        panel = pd.DataFrame(
            {
                "outcome": [1.0, 2.0, 1.1, 2.2, 1.2, 2.3, 1.3, 2.4],
                "unit": [1, 1, 2, 2, 3, 3, 4, 4],
                "period": [1, 2, 1, 2, 1, 2, 1, 2],
                "first_treat": [0, 0, 0, 0, 2, 2, 2, 2],
            }
        )

        sentinel_design = object()
        fake_decomp = MagicMock()
        fake_decomp.total_weight_treated_vs_never = 0.9
        fake_decomp.total_weight_earlier_vs_later = 0.05
        fake_decomp.total_weight_later_vs_earlier = 0.05
        fake_decomp.twfe_estimate = 1.1
        fake_decomp.n_timing_groups = 2

        # 2(d) PR-A (M-076): the runner constructs BaconDecomposition
        # directly, so the patch target and the assertion shape follow
        # the class split - `weights` is a CONSTRUCTOR kwarg while
        # `survey_design` stays a fit() kwarg.
        with patch("diff_diff.bacon.BaconDecomposition") as m:
            m.return_value.fit.return_value = fake_decomp
            dr = DiagnosticReport(
                obj,
                data=panel,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                survey_design=sentinel_design,
            )
            # Applicability gate passes since survey_design is supplied.
            assert "bacon" in dr.applicable_checks
            bacon = dr.to_dict()["bacon"]
            assert bacon["status"] == "ran"
            # The survey_design must be threaded through to
            # BaconDecomposition.fit as a kwarg so the replayed
            # decomposition matches the fitted design.
            assert m.called, "BaconDecomposition was not constructed"
            _, ctor_kwargs = m.call_args
            assert ctor_kwargs.get("weights") == "exact"
            assert m.return_value.fit.called, "BaconDecomposition.fit was not called"
            _, fit_kwargs = m.return_value.fit.call_args
            assert fit_kwargs.get("survey_design") is sentinel_design


# ---------------------------------------------------------------------------
# SpilloverDiD routing (Butts 2021 ring-indicator spillover-aware DiD)
# ---------------------------------------------------------------------------
class TestSpilloverDiDDiagnosticReportRouting:
    """``SpilloverDiDResults`` registration in ``_APPLICABILITY`` / ``_PT_METHOD``.

    Applicable set is TwoStageDiD's MINUS ``bacon``: ``parallel_trends``
    (event-study joint test on the pre-period coefficients of the treated-unit
    event-study series),
    ``design_effect`` (survey-weighted fits), ``heterogeneity``. ``bacon`` is
    excluded because SpilloverDiD identifies off far-away controls, not TWFE
    2x2 comparisons; ``pretrends_power`` / ``sensitivity`` / ``epv`` /
    ``estimator_native`` are likewise not applicable.
    """

    @staticmethod
    def _staggered_df():
        from tests._dgp_utils import generate_butts_staggered_dgp

        return generate_butts_staggered_dgp(seed=42)

    @staticmethod
    def _fit(df, *, event_study=True, survey_design=None):
        from diff_diff import SpilloverDiD

        est = SpilloverDiD(
            rings=[0.0, 50.0, 200.0],
            d_bar=200.0,
            conley_coords=("lat", "lon"),
            conley_metric="haversine",
            conley_cutoff_km=200.0,
            conley_lag_cutoff=0,
            vcov_type="hc1",
            event_study=event_study,
            horizon_max=2 if event_study else None,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return est.fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                first_treat="first_treat",
                survey_design=survey_design,
            )

    def _report(self, res, df):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return DiagnosticReport(
                res, data=df, outcome="y", unit="unit", time="time", first_treat="first_treat"
            )

    def test_event_study_fit_routes_pt_and_heterogeneity(self):
        df = self._staggered_df()
        res = self._fit(df)
        dr = self._report(res, df)
        schema = dr.to_dict()
        # Non-survey event-study fit: exactly PT + heterogeneity apply.
        assert set(dr.applicable_checks) == {"parallel_trends", "heterogeneity"}
        assert schema["parallel_trends"]["status"] == "ran"
        assert schema["heterogeneity"]["status"] == "ran"
        # Excluded checks (bacon deliberately excluded; the rest have no adapter).
        for chk in ("bacon", "pretrends_power", "sensitivity", "epv"):
            assert chk not in dr.applicable_checks
            assert schema[chk]["status"] == "not_applicable"

    def test_survey_fit_routes_design_effect(self):
        from diff_diff import SurveyDesign

        df = self._staggered_df().copy()
        df["w"] = 1.0
        units_sorted = sorted(df["unit"].unique())
        unit_to_psu = {u: i for i, u in enumerate(units_sorted)}
        df["psu"] = df["unit"].map(unit_to_psu)
        res = self._fit(df, survey_design=SurveyDesign(weights="w", psu="psu"))
        dr = self._report(res, df)
        schema = dr.to_dict()
        assert "design_effect" in dr.applicable_checks
        assert schema["design_effect"]["status"] == "ran"

    def test_aggregate_only_fit_skips_pt_with_estimator_aware_message(self):
        df = self._staggered_df()
        res = self._fit(df, event_study=False)
        dr = self._report(res, df)
        skipped = dr.skipped_checks
        # SpilloverDiD's event-study switch is the ``event_study=True``
        # CONSTRUCTOR kwarg, not the generic ``aggregate='event_study'`` the
        # shared staggered-estimator message points at.
        assert "parallel_trends" in skipped
        assert "event_study=True" in skipped["parallel_trends"]
        assert "aggregate='event_study'" not in skipped["parallel_trends"]
        assert "per-event-time event-study output" in skipped["parallel_trends"]
        assert "direct" not in skipped["parallel_trends"].lower()
        assert "parallel_trends" not in dr.applicable_checks
        assert "heterogeneity" in skipped
        assert "group/event-study effects" in skipped["heterogeneity"]

    def test_business_report_smoke(self):
        from diff_diff import BusinessReport

        df = self._staggered_df()
        res = self._fit(df)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            br = BusinessReport(
                res, data=df, outcome="y", unit="unit", time="time", first_treat="first_treat"
            )
            schema = br.to_dict()
        # Registration flows through to the target-parameter block; BR no
        # longer routes spillover to an empty diagnostic set.
        assert schema["target_parameter"]["aggregation"] == "spillover"
        assert schema["target_parameter"]["headline_attribute"] == "att"


class TestSpilloverDiDAnticipationPrePostSplit:
    """SpilloverDiD measures event time from ``g - anticipation``, so its
    anticipation periods already sit at ``k >= 0``. DiagnosticReport and the
    event-study plot split pre/post at 0, not at ``-anticipation``: every
    estimable lead is a pre-period."""

    @staticmethod
    def _panel():
        rng = np.random.default_rng(0)
        rows = []
        for u in range(12):
            treated = u < 6
            x = float(u) if treated else 1000.0 + 10.0 * u
            for t in range(6):
                y = (
                    0.1 * t
                    + 0.05 * u
                    + (0.8 if treated and t == 1 else 0.0)  # pre-trend violation at k=-2
                    + (1.0 if treated and t >= 3 else 0.0)
                    + rng.normal(0, 0.1)
                )
                rows.append(
                    {
                        "unit": u,
                        "time": t,
                        "x": x,
                        "y0": 0.0,
                        "ft": 5 if treated else np.inf,
                        "out": y,
                    }
                )
        return pd.DataFrame(rows)

    def _fit(self, df, horizon_max):
        from diff_diff import SpilloverDiD

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return SpilloverDiD(
                rings=[0.0, 20.0],
                conley_coords=("x", "y0"),
                conley_metric="euclidean",
                vcov_type="hc1",
                event_study=True,
                anticipation=2,
                horizon_max=horizon_max,
            ).fit(df, outcome="out", unit="unit", time="time", first_treat="ft")

    def _schema(self, res, df):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return DiagnosticReport(
                res, data=df, outcome="out", unit="unit", time="time", first_treat="ft"
            ).to_dict()

    @pytest.mark.parametrize("horizon_max,expected", [(2, [-2]), (3, [-3, -2])])
    def test_pretrends_family_uses_every_lead(self, horizon_max, expected):
        df = self._panel()
        schema = self._schema(self._fit(df, horizon_max), df)
        pt = schema["parallel_trends"]
        assert pt["status"] == "ran"
        assert sorted(p["period"] for p in pt["per_period"]) == expected
        assert pt["verdict"] == "clear_violation"

    def test_heterogeneity_uses_nonnegative_event_times_only(self):
        df = self._panel()
        res = self._fit(df, 3)
        schema = self._schema(res, df)
        post = [
            k
            for k, v in res.event_study_effects.items()
            if k >= 0 and not v.get("is_reference") and np.isfinite(v["effect"])
        ]
        assert schema["heterogeneity"]["n_effects"] == len(post) == 3

    def test_plot_and_surface_split_at_zero(self):
        from diff_diff.results_base import build_event_study_surface, event_time_post_start
        from diff_diff.visualization._event_study import _extract_plot_data

        res = self._fit(self._panel(), 3)
        assert event_time_post_start(res) == 0
        assert event_time_post_start(build_event_study_surface(res)) == 0
        for obj in (res, build_event_study_surface(res)):
            out = _extract_plot_data(obj, None, None, None, None)
            pre, post = out[3], out[4]
            assert -2 in pre and -3 in pre
            assert min(post) == 0

    def test_no_leads_skip_names_horizon_max(self):
        df = self._panel()
        schema = self._schema(self._fit(df, 1), df)
        pt = schema["parallel_trends"]
        assert pt["status"] == "skipped"
        assert "horizon_max >= 2" in pt["reason"]
        assert "Re-fit with SpilloverDiD(..., event_study=True)" not in pt["reason"]

    def test_other_producers_keep_the_anticipation_shift(self):
        from diff_diff.results_base import event_time_post_start

        class _Res:
            anticipation = 2

        assert event_time_post_start(_Res()) == -2


# ---------------------------------------------------------------------------
# Public API exposure
# ---------------------------------------------------------------------------
def test_public_api_exports():
    for name in ("DiagnosticReport", "DiagnosticReportResults", "DIAGNOSTIC_REPORT_SCHEMA_VERSION"):
        assert hasattr(dd, name), f"diff_diff must export {name}"


# ---------------------------------------------------------------------------
# ES-VCV consumers: Stacked/TwoStage now expose event_study_vcov (M-092
# follow-up), upgrading the parallel-trends check from the Bonferroni
# fallback to the joint-Wald path. Intended behavior change, CHANGELOG'd.
# ---------------------------------------------------------------------------
class TestStackedTwoStageJointWaldUpgrade:
    @staticmethod
    def _panel(seed=42):
        rng = np.random.default_rng(seed)
        rows = []
        for u in range(60):
            g = [4, 6, 0][u % 3]
            for t in range(1, 11):
                y = 1.0 + 0.1 * t + u * 0.01 + (1.5 if g and t >= g else 0.0) + rng.normal(0, 0.3)
                rows.append({"unit": u, "time": t, "outcome": y, "first_treat": g})
        return pd.DataFrame(rows)

    def test_stacked_pt_check_uses_joint_wald(self):
        from diff_diff import StackedDiD

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = StackedDiD(kappa_pre=2, kappa_post=2).fit(
                self._panel(),
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )
            rep = DiagnosticReport(res).run_all()
        pt = rep.to_dict()["parallel_trends"]
        assert pt["method"] == "joint_wald_event_study", (
            f"StackedDiD persists its full ES VCV; the PT check must take the "
            f"joint-Wald path, got {pt.get('method')}"
        )
        assert np.isfinite(pt["joint_p_value"])

    def test_two_stage_nan_vcov_row_excluded_from_pt_family(self):
        # Induce REAL Path-B horizons (two_stage.py all-filtered branch):
        # balance_e=4 drops cohort 7 (unobserved through e=4) AFTER the
        # horizon grid is built from all rows, so its exclusive deep
        # pre-horizons (-6, -5) stay estimated Stage-2 columns whose rows
        # are all balance-filtered -> NaN effect/SE and rank-guard NaN
        # rows/cols in the persisted VCV. The PT check must EXCLUDE those
        # horizons from the tested family and run the joint Wald on the
        # finite pre-period sub-block - never compute a statistic THROUGH
        # the NaN covariance entries.
        from diff_diff.two_stage import TwoStageDiD

        rng = np.random.default_rng(9)
        rows = []
        for u in range(90):
            g = [5, 7, 0][u % 3]
            for t in range(1, 11):
                y = 1.0 + 0.1 * t + u * 0.01 + (1.0 if g and t >= g else 0.0) + rng.normal(0, 0.3)
                rows.append(
                    {
                        "unit": u,
                        "time": t,
                        "outcome": y,
                        "first_treat": g,
                    }
                )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = TwoStageDiD(pretrends=True).fit(
                pd.DataFrame(rows),
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )
            # The balance_e-restricted surface reaches DR through the RAW
            # field (DR derives without balance_e): a legacy stand-in carrying
            # aggregate("event_study", balance_e=4) in the 3.x fields.
            res = legacy_standin(res, balance_e=4)
        # Path-B precondition: -6 is an estimated column with NaN inference
        # and a NaN-filled VCV row; finite pre-periods {-4, -3, -2} remain.
        assert res.event_study_effects[-6]["n_obs"] == 0
        assert not np.isfinite(res.event_study_effects[-6]["se"])
        idx = [int(h) for h in res.event_study_vcov_index]
        assert -6 in idx and -4 in idx
        pos = idx.index(-6)
        assert np.isnan(res.event_study_vcov[pos, :]).all()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = DiagnosticReport(res).run_all()
        pt = rep.to_dict()["parallel_trends"]
        assert pt["status"] == "ran"
        # Joint Wald ran on the FINITE pre-period family only: the Path-B
        # horizons (NaN se) are excluded by the collector, so the tested
        # block is finite and the p-value is a real number, never
        # NaN-contaminated by the excluded rows of the matrix.
        assert pt["method"] == "joint_wald_event_study"
        assert np.isfinite(pt["joint_p_value"])
        tested = {row["period"] for row in pt["per_period"]}
        assert tested == {-4, -3, -2}
        assert pt["df"] == 3

    @staticmethod
    def _hc2bm_fit(monkeypatch=None):
        from diff_diff import StackedDiD

        rng = np.random.default_rng(42)
        rows = []
        for u in range(60):
            g = [4, 6, 0][u % 3]
            for t in range(1, 11):
                y = 1.0 + 0.1 * t + u * 0.01 + (1.5 if g and t >= g else 0.0) + rng.normal(0, 0.3)
                rows.append({"unit": u, "time": t, "outcome": y, "first_treat": g})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return StackedDiD(kappa_pre=2, kappa_post=2, vcov_type="hc2_bm").fit(
                pd.DataFrame(rows),
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )

    def test_stacked_hc2_bm_fail_closed_pt_is_inconclusive(self, monkeypatch):
        # Provenance-laundering regression: when the BM contrast
        # DOF is unavailable, StackedDiD fails closed (finite effect/SE,
        # deliberately-NaN t/p/CI) but the persisted covariance stays
        # finite. The joint-Wald path consumes only effects + covariance,
        # so without the provenance guard it would publish a finite joint
        # p-value for inference the estimator refused to produce.
        import diff_diff.linalg as _linalg

        def _broken(*args, **kwargs):
            raise ValueError("forced BM failure")

        monkeypatch.setattr(_linalg, "_compute_cr2_bm_contrast_dof", _broken)
        res = self._hc2bm_fit()
        # Fail-closed precondition: finite effect/SE, NaN p, finite vcov.
        pre = res.event_study_effects[-2]
        assert np.isfinite(pre["effect"]) and np.isfinite(pre["se"])
        assert not np.isfinite(pre["p_value"])
        assert res.event_study_vcov is not None
        assert np.isfinite(np.diag(res.event_study_vcov)).all()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pt = DiagnosticReport(res).run_all().to_dict()["parallel_trends"]
        assert pt["method"] == "inconclusive"
        assert pt["verdict"] == "inconclusive"
        assert pt["joint_p_value"] is None
        assert pt["n_dropped_undefined"] >= 1

    def test_stacked_hc2_bm_routes_to_bonferroni_not_chi_square_wald(self):
        # Healthy hc2_bm fit: every pre-row's p-value is BM-adjusted. The
        # generic chi-square joint Wald would discard that small-sample
        # correction, so the PT check must use Bonferroni over the
        # BM-adjusted per-row p-values despite the persisted covariance
        # (REPORTING.md "hc2_bm parallel-trends policy"; AHT/HTZ tracked in
        # DEFERRED.md).
        res = self._hc2bm_fit()
        assert res.event_study_vcov is not None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pt = DiagnosticReport(res).run_all().to_dict()["parallel_trends"]
        assert pt["method"] == "bonferroni"
        assert np.isfinite(pt["joint_p_value"])

    def test_vcov_backed_nan_p_rows_force_inconclusive(self):
        # Construction-level twin of the hc2_bm case for the collapsed
        # replicate-survey df mode: retained pre-rows with finite
        # effect/SE, NaN p (safe_inference df<=0 sentinel), and a persisted
        # finite covariance. The joint-Wald provenance guard must return
        # inconclusive, never a finite p through the covariance.
        class _FakeCovBacked:
            alpha = 0.05
            vcov_type = "hc1"
            event_study_effects = {
                -3: {
                    "effect": 0.10,
                    "se": 0.05,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "conf_int": (np.nan, np.nan),
                    "n_obs": 40,
                },
                -2: {
                    "effect": 0.05,
                    "se": 0.04,
                    "t_stat": 1.25,
                    "p_value": 0.21,
                    "conf_int": (-0.03, 0.13),
                    "n_obs": 40,
                },
                -1: {
                    "effect": 0.0,
                    "se": 0.0,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "conf_int": (np.nan, np.nan),
                    "is_reference": True,
                },
                0: {
                    "effect": 0.9,
                    "se": 0.1,
                    "t_stat": 9.0,
                    "p_value": 0.0,
                    "conf_int": (0.7, 1.1),
                    "n_obs": 40,
                },
            }
            event_study_vcov = np.array(
                [[0.0025, 0.0002, 0.0001], [0.0002, 0.0016, 0.0002], [0.0001, 0.0002, 0.01]]
            )
            event_study_vcov_index = [-3, -2, 0]

        from diff_diff.diagnostic_report import DiagnosticReport as _DR

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pt = _DR(_FakeCovBacked())._pt_event_study()
        assert pt["method"] == "inconclusive"
        assert pt["joint_p_value"] is None
        assert pt["n_dropped_undefined"] == 1

    @staticmethod
    def _low_cluster_panel():
        # 12 clusters, one cohort at t=14 with a 12-lead pre window: the
        # cluster-sandwich covariance has rank bounded by the cluster-score
        # dimension, so the retained pre-period block is SINGULAR (rank <
        # n_pre) - the normal low-G/high-lead edge case.
        rng = np.random.default_rng(3)
        rows = []
        for u in range(12):
            g = 14 if u % 2 == 0 else 0
            for t in range(1, 18):
                y = 1.0 + 0.05 * t + u * 0.05 + (1.0 if g and t >= g else 0.0) + rng.normal(0, 0.3)
                rows.append({"unit": u, "time": t, "outcome": y, "first_treat": g})
        return pd.DataFrame(rows)

    def test_stacked_singular_vcov_downgrades_to_bonferroni(self):
        from diff_diff import StackedDiD

        data = self._low_cluster_panel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = StackedDiD(kappa_pre=12, kappa_post=2).fit(
                data,
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )
        # Precondition: the retained pre-period block is genuinely singular.
        V = res.event_study_vcov
        idx = res.event_study_vcov_index
        pre_idx = [i for i, h in enumerate(idx) if h < -1]
        sub = V[np.ix_(pre_idx, pre_idx)]
        sub = 0.5 * (sub + sub.T)
        assert np.linalg.matrix_rank(sub) < len(pre_idx)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pt = DiagnosticReport(res).run_all().to_dict()["parallel_trends"]
        # Rank guard: never a Wald statistic through the singular block -
        # the unguarded quadratic form here is ~ -2.5e14 with chi2 p=1.0.
        assert pt["method"] == "bonferroni"
        assert pt["test_statistic"] is None
        assert np.isfinite(pt["joint_p_value"])

    def test_two_stage_singular_vcov_downgrades_to_bonferroni(self):
        from diff_diff.two_stage import TwoStageDiD

        data = self._low_cluster_panel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = TwoStageDiD(pretrends=True).fit(
                data,
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )
            es = res.aggregate("event_study")
        V = es.vcov
        idx = es.vcov_index.tolist()
        pre_idx = [i for i, h in enumerate(idx) if h < -1 and np.isfinite(V[i, i])]
        sub = V[np.ix_(pre_idx, pre_idx)]
        sub = 0.5 * (sub + sub.T)
        assert np.linalg.matrix_rank(sub) < len(pre_idx)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pt = DiagnosticReport(res).run_all().to_dict()["parallel_trends"]
        assert pt["method"] == "bonferroni"
        assert pt["test_statistic"] is None
        assert np.isfinite(pt["joint_p_value"])

    def test_joint_wald_never_negative_statistic(self):
        # Belt-and-braces contract: a Wald statistic is a PSD quadratic
        # form. Feed a singular-but-finite covariance directly through the
        # event-study path and assert the guard rejects it rather than
        # reporting a negative statistic as chi-square p=1.0.
        rng = np.random.default_rng(0)
        A = rng.normal(size=(3, 2))
        V = A @ A.T  # PSD, rank 2 < 3

        class _FakeSingular:
            alpha = 0.05
            vcov_type = "hc1"
            event_study_effects = {
                -4: {
                    "effect": 0.10,
                    "se": float(np.sqrt(V[0, 0])),
                    "t_stat": 1.0,
                    "p_value": 0.3,
                    "conf_int": (-0.1, 0.3),
                    "n_obs": 40,
                },
                -3: {
                    "effect": 0.05,
                    "se": float(np.sqrt(V[1, 1])),
                    "t_stat": 0.5,
                    "p_value": 0.6,
                    "conf_int": (-0.1, 0.2),
                    "n_obs": 40,
                },
                -2: {
                    "effect": -0.07,
                    "se": float(np.sqrt(V[2, 2])),
                    "t_stat": -0.7,
                    "p_value": 0.5,
                    "conf_int": (-0.2, 0.1),
                    "n_obs": 40,
                },
                -1: {
                    "effect": 0.0,
                    "se": 0.0,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "conf_int": (np.nan, np.nan),
                    "is_reference": True,
                },
                0: {
                    "effect": 0.9,
                    "se": 0.1,
                    "t_stat": 9.0,
                    "p_value": 0.0,
                    "conf_int": (0.7, 1.1),
                    "n_obs": 40,
                },
            }
            event_study_vcov = V
            event_study_vcov_index = [-4, -3, -2]

        from diff_diff.diagnostic_report import DiagnosticReport as _DR2

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pt = _DR2(_FakeSingular())._pt_event_study()
        assert pt["method"] == "bonferroni"
        stat = pt["test_statistic"]
        assert stat is None or stat >= 0.0


class TestStackedAlwaysComputedSurfaceCheckFlips:
    """M-024: the always-materialized ES surface flips two DR checks on
    PLAIN StackedDiD fits (executed-verified during the plan review):
    heterogeneity always, parallel_trends at kappa_pre >= 2."""

    @staticmethod
    def _panel(seed=42):
        rng = np.random.default_rng(seed)
        rows = []
        for u in range(60):
            g = [4, 6, 0][u % 3]
            for t in range(1, 11):
                y = 1.0 + 0.1 * t + u * 0.01 + (1.5 if g and t >= g else 0.0) + rng.normal(0, 0.3)
                rows.append({"unit": u, "time": t, "outcome": y, "first_treat": g})
        return pd.DataFrame(rows)

    def _fit(self, kappa_pre):
        from diff_diff import StackedDiD

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return StackedDiD(kappa_pre=kappa_pre, kappa_post=2).fit(
                self._panel(),
                outcome="outcome",
                unit="unit",
                time="time",
                first_treat="first_treat",
            )

    def _report(self, res):
        from diff_diff.diagnostic_report import DiagnosticReport

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return DiagnosticReport(
                res,
                data=self._panel(),
                unit="unit",
                time="time",
                outcome="outcome",
                first_treat="first_treat",
            ).to_dict()

    def test_kappa_pre_2_runs_heterogeneity_and_parallel_trends(self):
        d = self._report(self._fit(kappa_pre=2))
        assert d["parallel_trends"]["status"] == "ran"
        assert d["heterogeneity"]["status"] == "ran"
        assert d["heterogeneity"]["source"] == "event_study_effects_post"

    def test_kappa_pre_1_default_heterogeneity_only(self):
        # The default kappa_pre=1 grid minus the reference has ZERO
        # estimated pre-periods, so PT stays skipped - with the M-024
        # per-type remediation, NOT the generic (now-inert for Stacked)
        # aggregate='event_study' advice.
        d = self._report(self._fit(kappa_pre=1))
        assert d["heterogeneity"]["status"] == "ran"
        pt = d["parallel_trends"]
        assert pt["status"] == "skipped"
        reason = pt.get("reason", "") + " ".join(str(v) for v in pt.values() if isinstance(v, str))
        assert "kappa_pre >= 2" in reason
        assert "aggregate='event_study'" not in reason


class TestEmittedGuidanceCanonicalNames:
    """2(d) PR-A per-site pin (user decision 2026-08-06): the executive
    summary's Bacon caveat names estimators by full class name.
    """

    def test_bacon_caveat_uses_class_names(self):
        import inspect

        import diff_diff.diagnostic_report as dr_mod

        source = inspect.getsource(dr_mod)
        assert "(CS / SA / BJS / Gardner)" not in source
        assert "heterogeneity-robust estimator (CallawaySantAnna, SunAbraham, " in source


# ---------------------------------------------------------------------------
# Derived post-fit event-study surface (results.aggregate('event_study'))
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cs_plain_fit():
    """Plain (modern, no fit-time aggregate=) CS fit — the derived-route fixture."""
    sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cs = CallawaySantAnna(base_period="universal").fit(
            sdf, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
    return cs, sdf


@pytest.fixture(scope="module")
def cs_bootstrap_plain_fit():
    # Explicit hard-coded n_bootstrap (report-suite precedent:
    # test_business_report.py's SyntheticDiD bootstrap fixture); the only
    # assertion on this fixture is the fail-closed skip, so the iteration
    # count carries no numeric meaning and is not ci_params-scaled.
    sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cs = CallawaySantAnna(base_period="universal", n_bootstrap=50, seed=1).fit(
            sdf, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
    return cs, sdf


@pytest.fixture(scope="module")
def imp_pretrends_fits():
    """(raw-field stand-in, plain fit) ImputationDiD pair, both pretrends=True.

    ``pretrends=True`` is REQUIRED for estimated pre-period horizons to
    exist at all — under the default ``pretrends=False`` the derived
    surface carries only the reference lead. Since 4.0 an analytic fit
    stores no surface, so the raw-field route is a legacy stand-in with the
    container's surface hand-set in the 3.x fields.
    """
    from diff_diff import ImputationDiD

    sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
    kw = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = ImputationDiD(pretrends=True).fit(sdf, **kw)
        assert plain.event_study_effects is None
        raw = legacy_standin(plain)
    return raw, plain, sdf


@pytest.fixture(scope="module")
def ts_pretrends_fits():
    """(raw-field stand-in, plain fit) TwoStageDiD pair, both pretrends=True."""
    from diff_diff import TwoStageDiD

    sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
    kw = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = TwoStageDiD(pretrends=True).fit(sdf, **kw)
        assert plain.event_study_effects is None
        raw = legacy_standin(plain)
    return raw, plain, sdf


class TestDerivedEventStudySurface:
    """DR obtains the ES surface from post-fit aggregate('event_study')."""

    def test_plain_cs_fit_runs_event_study_gated_checks(self, cs_plain_fit):
        cs, sdf = cs_plain_fit
        dr = DiagnosticReport(
            cs, data=sdf, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
        applicable = set(dr.applicable_checks)
        assert {"parallel_trends", "pretrends_power", "sensitivity", "heterogeneity"} <= applicable
        d = dr.run_all().to_dict()
        for check in ("parallel_trends", "pretrends_power", "sensitivity", "heterogeneity"):
            assert d[check]["status"] == "ran", (check, d[check])

    def test_plain_cs_pt_parity_with_raw_field_route(self, cs_plain_fit, cs_raw_fit):
        plain, _ = cs_plain_fit
        raw, _ = cs_raw_fit
        d_plain = DiagnosticReport(plain).run_all().to_dict()["parallel_trends"]
        d_raw = DiagnosticReport(raw).run_all().to_dict()["parallel_trends"]
        assert d_plain["method"] == "joint_wald_event_study"
        assert d_raw["method"] == "joint_wald_event_study"
        # Kit recompute is ~1 ULP off fit-time (BLAS reassociation) — NOT
        # bit-identity.
        np.testing.assert_allclose(
            d_plain["joint_p_value"], d_raw["joint_p_value"], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            d_plain["test_statistic"], d_raw["test_statistic"], rtol=1e-12, atol=1e-12
        )
        rows_plain = sorted(d_plain["per_period"], key=lambda p: p["period"])
        rows_raw = sorted(d_raw["per_period"], key=lambda p: p["period"])
        assert [p["period"] for p in rows_plain] == [p["period"] for p in rows_raw]
        for a, b in zip(rows_plain, rows_raw):
            np.testing.assert_allclose(a["coef"], b["coef"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(a["se"], b["se"], rtol=1e-12, atol=1e-12)

    def test_plain_cs_pretrends_power_parity(self, cs_plain_fit, cs_raw_fit):
        plain, _ = cs_plain_fit
        raw, _ = cs_raw_fit
        d_plain = DiagnosticReport(plain).run_all().to_dict()["pretrends_power"]
        d_raw = DiagnosticReport(raw).run_all().to_dict()["pretrends_power"]
        assert d_plain["status"] == d_raw["status"] == "ran"
        assert d_plain["covariance_source"] == "full_pre_period_vcov"
        assert d_raw["covariance_source"] == "full_pre_period_vcov"
        assert d_plain["tier"] == d_raw["tier"]
        # SciPy's Genz MVN CDF is internally randomized (~1e-5 jitter
        # between identical calls); 1e-3 is the repo's container-parity pin.
        np.testing.assert_allclose(d_plain["mdv"], d_raw["mdv"], rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(
            d_plain["power_at_violation_magnitude"],
            d_raw["power_at_violation_magnitude"],
            rtol=1e-3,
            atol=1e-3,
        )

    def test_plain_cs_sensitivity_parity(self, cs_plain_fit, cs_raw_fit):
        plain, _ = cs_plain_fit
        raw, _ = cs_raw_fit
        d_plain = DiagnosticReport(plain).run_all().to_dict()["sensitivity"]
        d_raw = DiagnosticReport(raw).run_all().to_dict()["sensitivity"]
        assert d_plain["status"] == d_raw["status"] == "ran"
        # On this fixture breakdown_M is None on BOTH routes — assert the
        # shape equality, never a numeric tolerance on it.
        assert d_plain["breakdown_M"] is None
        assert d_raw["breakdown_M"] is None
        assert len(d_plain["grid"]) == len(d_raw["grid"])
        for a, b in zip(d_plain["grid"], d_raw["grid"]):
            np.testing.assert_allclose(a["ci_lower"], b["ci_lower"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(a["ci_upper"], b["ci_upper"], rtol=1e-12, atol=1e-12)

    def test_derived_route_emits_pre_period_source(self, cs_plain_fit, cs_raw_fit):
        plain, _ = cs_plain_fit
        raw, _ = cs_raw_fit
        d_plain = DiagnosticReport(plain).run_all().to_dict()
        d_raw = DiagnosticReport(raw).run_all().to_dict()
        assert d_plain["parallel_trends"]["pre_period_source"] == "aggregate_event_study"
        assert d_plain["pretrends_power"]["pre_period_source"] == "aggregate_event_study"
        assert d_plain["sensitivity"]["pre_period_source"] == "aggregate_event_study"
        assert "pre_period_source" not in d_raw["parallel_trends"]
        assert "pre_period_source" not in d_raw["pretrends_power"]
        assert "pre_period_source" not in d_raw["sensitivity"]

    def test_bootstrap_plain_cs_derives_and_runs(self, cs_bootstrap_plain_fit):
        """Bootstrapped plain CS fits now DERIVE the event-study surface via
        the post-fit percentile-bootstrap replay (previously an explicit
        skip). The derived container carries the covariance of the
        bootstrap draws as vcov (diagonal = bootstrap se**2), so
        parallel_trends runs the joint Wald test on it and pretrends_power
        reads its pre-period sub-block."""
        cs, _ = cs_bootstrap_plain_fit
        rep = DiagnosticReport(cs).run_all()
        schema = rep.schema
        for check in ("parallel_trends", "pretrends_power", "sensitivity"):
            assert check not in rep.skipped_checks, rep.skipped_checks
            sec = schema[check]
            assert sec.get("status") == "ran"
            assert sec.get("pre_period_source") == "aggregate_event_study"
            assert "deprecated" not in str(sec)
        assert schema["parallel_trends"]["method"] == "joint_wald_event_study"
        assert schema["pretrends_power"]["covariance_source"] == "full_pre_period_vcov"

    def test_bootstrap_plain_cs_republishes_replay_warnings(self):
        """The replay re-emits the fit-time bootstrap warnings; the derived
        route records and republishes them per consuming section. Dedicated
        49-draw fixture: the low-draws warning gate is strictly < 50, so the
        shared 50-draw module fixture cannot exercise republication."""
        sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = CallawaySantAnna(base_period="universal", n_bootstrap=49, seed=1).fit(
                sdf, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
            )
            rep = DiagnosticReport(cs).run_all()
        sec = rep.schema["parallel_trends"]
        assert sec.get("status") == "ran"
        republished = " ".join(str(w) for w in (sec.get("warnings") or []))
        assert "n_bootstrap=49 is low" in republished

    def test_missing_kit_value_error_leg(self, cs_plain_fit):
        import copy

        cs, _ = cs_plain_fit
        stripped = copy.copy(cs)
        object.__setattr__(stripped, "_aggregation_kit", None)
        skipped = DiagnosticReport(stripped).run_all().skipped_checks
        # ALL three ES-gated consumers carry the accurate failure reason —
        # no availability leg may mask it with a coefficient-count message.
        for check in ("parallel_trends", "pretrends_power", "sensitivity"):
            assert check in skipped, skipped
            assert "ValueError" in skipped[check]
            assert "no aggregation kit" in skipped[check]

    def test_imputation_pretrends_replicate_not_implemented_leg(self):
        from diff_diff import ImputationDiD, SurveyDesign

        sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7).copy()
        rng = np.random.default_rng(5)
        wmap = {u: rng.uniform(0.5, 2.0) for u in sdf["unit"].unique()}
        sdf["w"] = sdf["unit"].map(wmap)
        rep_cols = []
        for r in range(8):
            col = f"rw{r}"
            rep_cols.append(col)
            jitter = {u: rng.uniform(0.1, 2.0) for u in sdf["unit"].unique()}
            sdf[col] = sdf["unit"].map(jitter) * sdf["w"]
        sd = SurveyDesign(weights="w", replicate_weights=rep_cols, replicate_method="JK1")
        imp = ImputationDiD(pretrends=True).fit(
            sdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            survey_design=sd,
        )
        skipped = DiagnosticReport(imp).run_all().skipped_checks
        # The non-bootstrap test of the "{TypeName}: {msg}" embedding.
        assert "parallel_trends" in skipped
        assert "NotImplementedError" in skipped["parallel_trends"]

    def test_wooldridge_reason_points_at_inplace_aggregate(self):
        from diff_diff import WooldridgeDiD

        sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
        w = WooldridgeDiD().fit(
            sdf, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
        skipped = DiagnosticReport(w).run_all().skipped_checks
        assert "results.aggregate(type='event_study')" in skipped["parallel_trends"]
        assert "deprecated" not in skipped["parallel_trends"]
        # DR must never auto-call Wooldridge's MUTATING aggregate.
        assert w.event_study_effects is None

    def test_staggered_triple_diff_derives_pt_post_fit(self):
        """Item 6 (rows M-014/M-140): the staggered DDD container has post-fit
        ``aggregate('event_study')``, so DR derives the pre-period surface itself
        - no "re-fit with aggregate=" advice survives, and the schema records the
        fitted design."""
        from diff_diff import TripleDifference

        sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
        sdf = sdf.assign(partition=(sdf["unit"] % 2))
        t = TripleDifference().fit(
            sdf,
            outcome="outcome",
            unit="unit",
            partition="partition",
            time="period",
            first_treat="first_treat",
        )
        dr = DiagnosticReport(t).run_all()
        assert "parallel_trends" in dr.applicable_checks
        reason = dr.skipped_checks.get("parallel_trends", "")
        assert "Re-fit" not in reason and "fit-time" not in reason
        assert "aggregate='event_study'" not in reason
        assert dr.to_dict()["design"] == "staggered"
        assert dr.to_dict()["estimator"] == "TripleDifferenceResults"

    def test_plain_imputation_twostage_continuous_heterogeneity(
        self, imp_pretrends_fits, ts_pretrends_fits
    ):
        _, imp_plain, _ = imp_pretrends_fits
        _, ts_plain, _ = ts_pretrends_fits
        for res in (imp_plain, ts_plain):
            d = DiagnosticReport(res).run_all().to_dict()["heterogeneity"]
            assert d["status"] == "ran", d
            assert d["source"] == "aggregate_event_study_post"
        from diff_diff import ContinuousDiD

        rng = np.random.default_rng(3)
        n = 200
        cdf = pd.DataFrame({"unit": np.repeat(np.arange(n), 4), "period": np.tile([1, 2, 3, 4], n)})
        cdf["first_treat"] = np.repeat(np.where(np.arange(n) % 2 == 0, 3, 0), 4)
        cdf["dose"] = np.repeat(np.where(np.arange(n) % 2 == 0, rng.uniform(0.5, 2.0, n), 0.0), 4)
        cdf["outcome"] = rng.normal(0, 1, len(cdf)) + cdf["dose"] * np.maximum(
            0, cdf["period"] - cdf["first_treat"] + 1
        ) * (cdf["first_treat"] > 0)
        c = ContinuousDiD().fit(
            cdf,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            dose="dose",
        )
        d = DiagnosticReport(c).run_all().to_dict()["heterogeneity"]
        assert d["status"] == "ran"
        assert d["source"] == "aggregate_event_study_post"

    def test_plain_imputation_twostage_pt_runs(self, imp_pretrends_fits, ts_pretrends_fits):
        _, imp_plain, _ = imp_pretrends_fits
        _, ts_plain, _ = ts_pretrends_fits
        for res in (imp_plain, ts_plain):
            d = DiagnosticReport(res).run_all().to_dict()["parallel_trends"]
            assert d["status"] == "ran", d
            assert d["pre_period_source"] == "aggregate_event_study"

    def test_twostage_without_pretrends_gets_no_pre_horizons_reason(self):
        from diff_diff import TwoStageDiD

        sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
        ts = TwoStageDiD().fit(
            sdf, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
        results = DiagnosticReport(ts).run_all()
        skipped = results.skipped_checks
        assert "no pre-periods" in skipped["parallel_trends"]
        assert "aggregate='event_study'" not in skipped["parallel_trends"]
        # A SUCCESSFUL derivation that turned out pre-empty still carries
        # the derived-route provenance on the gate-skipped section.
        pt = results.to_dict()["parallel_trends"]
        assert pt["status"] == "skipped"
        assert pt["pre_period_source"] == "aggregate_event_study"

    def test_adapter_zero_count_row_excluded(self):
        # Mirror of the raw-route pin: an n == 0, NaN-effect NON-reference
        # container row is EXCLUDED (never counted in n_dropped_undefined).
        from diff_diff.diagnostic_report import (
            _collect_pre_period_coefs,
            _surface_to_event_study_dict,
        )
        from diff_diff.results_base import EventStudyResults

        surface = EventStudyResults(
            event_time=np.array([-3, -2, -1, 0, 1]),
            att=np.array([0.1, np.nan, 0.0, 0.5, 0.6]),
            se=np.array([0.05, np.nan, np.nan, 0.1, 0.1]),
            t_stat=np.array([2.0, np.nan, np.nan, 5.0, 6.0]),
            p_value=np.array([0.04, np.nan, np.nan, 0.001, 0.001]),
            conf_int_lower=np.array([0.0, np.nan, np.nan, 0.3, 0.4]),
            conf_int_upper=np.array([0.2, np.nan, np.nan, 0.7, 0.8]),
            is_reference=np.array([False, False, True, False, False]),
            n=np.array([40.0, 0.0, np.nan, 40.0, 40.0]),
        )
        adapted = _surface_to_event_study_dict(surface)
        # Reference row (-1) and zero-count row (-2) both excluded.
        assert set(adapted) == {-3, 0, 1}
        assert all(isinstance(k, int) for k in adapted)

        class _Shell:
            event_study_effects = None
            anticipation = 0

        pre_coefs, n_dropped = _collect_pre_period_coefs(_Shell(), surface_dict=adapted)
        assert [k for (k, _, _, _) in pre_coefs] == [-3]
        assert n_dropped == 0

    def test_adapter_preserves_fractional_horizons(self):
        # CI review on PR #878 (P0): ``int(k)`` keys merged a half-step
        # calendar's ``-1.5`` into ``-1`` and ``-0.5`` into ``0``. With pre
        # p-values ``[1e-20, 0.92, 1e-30]`` only the middle row survived and
        # the PT verdict read ``p=0.92`` / no violation. Every horizon must
        # survive, labelled at its real value, hash-aligned with the
        # covariance index, and the integer-valued keys stay ``int``.
        from diff_diff.diagnostic_report import (
            _collect_pre_period_coefs,
            _event_time_key,
            _event_time_value,
            _surface_to_event_study_dict,
        )
        from diff_diff.results_base import EventStudyResults

        horizons = np.array([-1.5, -1.0, -0.5, 0.0, 0.5])
        surface = EventStudyResults(
            event_time=horizons,
            att=np.array([0.9, 0.01, 1.1, 0.5, 0.6]),
            se=np.array([0.1, 0.1, 0.1, 0.1, 0.1]),
            t_stat=np.array([9.0, 0.1, 11.0, 5.0, 6.0]),
            p_value=np.array([1e-20, 0.92, 1e-30, 0.001, 0.001]),
            conf_int_lower=np.array([0.7, -0.19, 0.9, 0.3, 0.4]),
            conf_int_upper=np.array([1.1, 0.21, 1.3, 0.7, 0.8]),
            is_reference=np.array([False] * 5),
            n=np.array([40.0] * 5),
            vcov=np.eye(5) * 0.01,
            vcov_index=list(horizons),
        )
        adapted = _surface_to_event_study_dict(surface)
        assert list(adapted) == [-1.5, -1, -0.5, 0, 0.5]
        key_types = {k: type(k) for k in adapted}
        assert key_types[-1] is int and key_types[0] is int
        assert key_types[-1.5] is float and key_types[-0.5] is float
        assert adapted[-0.5]["p_value"] == 1e-30 and adapted[-1.5]["p_value"] == 1e-20

        class _Shell:
            event_study_effects = None
            anticipation = 0

        pre_coefs, n_dropped = _collect_pre_period_coefs(_Shell(), surface_dict=adapted)
        assert n_dropped == 0
        assert [k for (k, _, _, _) in pre_coefs] == [-1.5, -1, -0.5]
        # the family's smallest p-value is the one the truncation used to drop
        assert min(p for (_, _, _, p) in pre_coefs) == 1e-30
        # covariance alignment: every retained key resolves in the vcov index
        idx_map = {k: i for i, k in enumerate(surface.vcov_index)}
        assert [idx_map[k] for (k, _, _, _) in pre_coefs] == [0, 1, 2]
        # the raw-field route (dict keyed by the surface's own float labels)
        # compares numerically too: -0.5 is a pre-period, 0.5 is not
        shell = _Shell()
        shell.event_study_effects = {
            -0.5: {"effect": 1.1, "se": 0.1, "p_value": 1e-30},
            0.5: {"effect": 0.6, "se": 0.1, "p_value": 0.001},
        }
        raw_pre, _ = _collect_pre_period_coefs(shell)
        assert [k for (k, _, _, _) in raw_pre] == [-0.5]
        # the helpers themselves
        assert _event_time_key(np.int64(-2)) == -2 and isinstance(_event_time_key(-2.0), int)
        assert _event_time_key(np.float64(-0.5)) == -0.5
        assert _event_time_value("-1.5") == -1.5
        with pytest.raises(ValueError):
            _event_time_value(float("nan"))
        with pytest.raises((TypeError, ValueError)):
            _event_time_key("2001Q1")

    def test_effect_collectors_compare_fractional_horizons_numerically(self):
        # The heterogeneity collectors share the pre/post boundary: ``-0.5``
        # is NOT a post-treatment horizon, ``0.5`` is.
        from diff_diff.diagnostic_report import DiagnosticReport
        from diff_diff.results_base import EventStudyResults

        class _Shell:
            group_effects = None
            anticipation = 0
            event_study_effects = {
                -0.5: {"effect": -7.0, "se": 0.1, "p_value": 0.5},
                0.5: {"effect": 2.0, "se": 0.1, "p_value": 0.01},
                1.0: {"effect": 3.0, "se": 0.1, "p_value": 0.01},
            }

        dr = object.__new__(DiagnosticReport)
        dr._results = _Shell()
        assert dr._collect_effect_scalars() == [2.0, 3.0]
        surface = EventStudyResults(
            event_time=np.array([-0.5, 0.5, 1.0]),
            att=np.array([-7.0, 2.0, 3.0]),
            se=np.array([0.1, 0.1, 0.1]),
            t_stat=np.array([-70.0, 20.0, 30.0]),
            p_value=np.array([0.5, 0.01, 0.01]),
            conf_int_lower=np.array([-7.2, 1.8, 2.8]),
            conf_int_upper=np.array([-6.8, 2.2, 3.2]),
            is_reference=np.array([False, False, False]),
            n=np.array([40.0, 40.0, 40.0]),
        )
        assert dr._surface_post_effect_scalars(surface) == [2.0, 3.0]

    def test_adapter_rejects_calendar_scale(self):
        from diff_diff.diagnostic_report import _surface_to_event_study_dict
        from diff_diff.results_base import EventStudyResults

        surface = EventStudyResults(
            event_time=np.array(["2001", "2002"], dtype=object),
            att=np.array([0.1, 0.2]),
            se=np.array([0.05, 0.05]),
            t_stat=np.array([2.0, 4.0]),
            p_value=np.array([0.04, 0.001]),
            conf_int_lower=np.array([0.0, 0.1]),
            conf_int_upper=np.array([0.2, 0.3]),
            is_reference=np.array([False, False]),
            n=np.array([40.0, 40.0]),
            time_scale="calendar",
            source="TwoWayFixedEffects",
            post_periods=["2002"],
        )
        with pytest.raises(ValueError, match="relative-scale"):
            _surface_to_event_study_dict(surface)

    def test_imputation_twostage_raw_vs_derived_pt_parity(
        self, imp_pretrends_fits, ts_pretrends_fits
    ):
        imp_raw, imp_plain, _ = imp_pretrends_fits
        ts_raw, ts_plain, _ = ts_pretrends_fits
        # ImputationDiD carries no event-study vcov on either route -> both
        # take the Bonferroni path; joint p compared at 1e-12.
        d_raw = DiagnosticReport(imp_raw).run_all().to_dict()["parallel_trends"]
        d_plain = DiagnosticReport(imp_plain).run_all().to_dict()["parallel_trends"]
        assert d_raw["method"] == d_plain["method"] == "bonferroni"
        np.testing.assert_allclose(
            d_plain["joint_p_value"], d_raw["joint_p_value"], rtol=1e-12, atol=1e-12
        )
        # TwoStageDiD persists the ES vcov on both routes -> joint Wald.
        d_raw = DiagnosticReport(ts_raw).run_all().to_dict()["parallel_trends"]
        d_plain = DiagnosticReport(ts_plain).run_all().to_dict()["parallel_trends"]
        assert d_raw["method"] == d_plain["method"] == "joint_wald_event_study"
        np.testing.assert_allclose(
            d_plain["test_statistic"], d_raw["test_statistic"], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            d_plain["joint_p_value"], d_raw["joint_p_value"], rtol=1e-12, atol=1e-12
        )

    @staticmethod
    def _assert_heterogeneity_parity(raw_fit, plain_fit):
        d_raw = DiagnosticReport(raw_fit).run_all().to_dict()["heterogeneity"]
        d_plain = DiagnosticReport(plain_fit).run_all().to_dict()["heterogeneity"]
        assert d_raw["source"] == "event_study_effects_post"
        assert d_plain["source"] == "aggregate_event_study_post"
        assert d_plain["n_effects"] == d_raw["n_effects"]
        assert d_plain["sign_consistent"] == d_raw["sign_consistent"]
        for key in ("min", "max", "mean", "sd", "range"):
            np.testing.assert_allclose(d_plain[key], d_raw[key], rtol=1e-12, atol=1e-12)

    def test_imputation_heterogeneity_numeric_parity(self, imp_pretrends_fits):
        imp_raw, imp_plain, _ = imp_pretrends_fits
        self._assert_heterogeneity_parity(imp_raw, imp_plain)

    def test_twostage_heterogeneity_numeric_parity(self, ts_pretrends_fits):
        ts_raw, ts_plain, _ = ts_pretrends_fits
        self._assert_heterogeneity_parity(ts_raw, ts_plain)

    def test_continuous_heterogeneity_numeric_parity(self):
        from diff_diff import ContinuousDiD

        rng = np.random.default_rng(3)
        n = 200
        cdf = pd.DataFrame({"unit": np.repeat(np.arange(n), 4), "period": np.tile([1, 2, 3, 4], n)})
        cdf["first_treat"] = np.repeat(np.where(np.arange(n) % 2 == 0, 3, 0), 4)
        cdf["dose"] = np.repeat(np.where(np.arange(n) % 2 == 0, rng.uniform(0.5, 2.0, n), 0.0), 4)
        cdf["outcome"] = rng.normal(0, 1, len(cdf)) + cdf["dose"] * np.maximum(
            0, cdf["period"] - cdf["first_treat"] + 1
        ) * (cdf["first_treat"] > 0)
        kw = dict(
            outcome="outcome", unit="unit", time="period", first_treat="first_treat", dose="dose"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plain = ContinuousDiD().fit(cdf, **kw)
            assert plain.event_study_effects is None
            raw = legacy_standin(plain)
        self._assert_heterogeneity_parity(raw, plain)

    def test_pre_period_source_on_inconclusive_derived_return(self, cs_plain_fit):
        cs, _ = cs_plain_fit
        dr = DiagnosticReport(cs)
        surface, surface_dict, _ = dr._resolve_event_study_surface()
        assert surface is not None
        # Force an undefined-inference pre row through the derived dict so
        # the runner takes the dropped-undefined inconclusive branch.
        poisoned = dict(surface_dict)
        first_pre = min(k for k in poisoned if k < 0)
        poisoned[first_pre] = {"effect": np.nan, "se": np.nan, "p_value": np.nan}
        dr._derived_es_cache = (surface, poisoned, None)
        d = dr.run_all().to_dict()["parallel_trends"]
        assert d["method"] == "inconclusive"
        assert d["pre_period_source"] == "aggregate_event_study"

    def test_anticipation_boundary_respected_on_derived_route(self):
        sdf = generate_staggered_data(n_units=120, n_periods=8, treatment_effect=1.5, seed=7)
        cs = CallawaySantAnna(base_period="universal", anticipation=1).fit(
            sdf, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
        d = DiagnosticReport(cs).run_all().to_dict()["parallel_trends"]
        assert d["status"] == "ran"
        assert d["pre_period_source"] == "aggregate_event_study"
        assert all(p["period"] < -1 for p in d["per_period"])

    def test_requested_but_empty_raw_field_is_authoritative(self):
        # Round-4 dual-review P0 pin: a results object whose raw field holds
        # the REQUESTED-but-empty {} sentinel (what a 3.x fit-time
        # balance_e=4 stored on this panel - a legacy pickle today) must
        # behave exactly as before — no silent re-derivation (which would
        # drop the restriction and report effects over cohorts the surface
        # deliberately excluded).
        import dataclasses

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
            plain = EfficientDiD().fit(
                sdf,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
            )
            # balance_e=4 retains no cohort on this 6-period panel.
            assert len(plain.aggregate("event_study", balance_e=4).event_time) == 0
        assert plain.event_study_effects is None
        e = dataclasses.replace(plain, event_study_effects={})
        assert e.event_study_effects == {}
        calls = {"n": 0}
        orig = type(e).aggregate

        def counting(self, *args, **kwargs):
            calls["n"] += 1
            return orig(self, *args, **kwargs)

        with patch.object(type(e), "aggregate", counting):
            d = DiagnosticReport(e).run_all().to_dict()
        assert d["heterogeneity"]["status"] == "skipped"
        assert calls["n"] == 0

    def test_derived_route_warnings_republished(self, cs_plain_fit):
        cs, _ = cs_plain_fit
        orig = type(cs).aggregate

        def warning_aggregate(self, *args, **kwargs):
            warnings.warn("synthetic kit-recompute caveat", UserWarning, stacklevel=2)
            return orig(self, *args, **kwargs)

        with patch.object(type(cs), "aggregate", warning_aggregate):
            d = DiagnosticReport(cs).run_all().to_dict()
        pt = d["parallel_trends"]
        assert pt["status"] == "ran"
        assert any("synthetic kit-recompute caveat" in w for w in pt.get("warnings", []))
        # Record-and-republish reaches the top-level warnings channel too.
        assert any("synthetic kit-recompute caveat" in w for w in d["warnings"])

    def test_no_mutation_after_run_all(self, cs_plain_fit):
        cs, _ = cs_plain_fit
        DiagnosticReport(cs).run_all()
        assert cs.event_study_effects is None

    def test_raw_precedence_never_calls_aggregate(self, cs_raw_fit):
        cs, _ = cs_raw_fit

        def boom(self, *args, **kwargs):
            raise AssertionError("aggregate() must not be called when the raw field is present")

        with patch.object(type(cs), "aggregate", boom):
            d = DiagnosticReport(cs).run_all().to_dict()
        assert d["parallel_trends"]["status"] == "ran"

    def test_derivation_is_cached_single_call(self, cs_plain_fit):
        cs, _ = cs_plain_fit
        calls = {"n": 0}
        orig = type(cs).aggregate

        def counting(self, *args, **kwargs):
            calls["n"] += 1
            return orig(self, *args, **kwargs)

        with patch.object(type(cs), "aggregate", counting):
            dr = DiagnosticReport(cs)
            dr.applicable_checks
            dr.run_all()
        assert calls["n"] == 1

    def test_survey_backed_raw_vs_derived_pt_parity(self):
        # Round-1 local-review P2: the derived-surface covariance composed
        # with the report-level finite-df (F(k, df_survey)) inference had
        # no direct raw-vs-derived pin.
        from diff_diff import SurveyDesign, TwoStageDiD

        rng = np.random.default_rng(9)
        sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7).copy()
        units = sdf["unit"].unique()
        sdf["w"] = sdf["unit"].map({u: rng.uniform(0.5, 2.0) for u in units})
        sdf["stratum"] = sdf["unit"].map({u: int(u) % 4 for u in units})
        sdf["psu"] = sdf["unit"]
        sd = SurveyDesign(weights="w", strata="stratum", psu="psu")
        kw = dict(
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            survey_design=sd,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs_plain = CallawaySantAnna(base_period="universal").fit(sdf, **kw)
            cs_raw = legacy_standin(cs_plain)
            ts_plain = TwoStageDiD(pretrends=True).fit(sdf, **kw)
            ts_raw = legacy_standin(ts_plain)
        for raw, plain in ((cs_raw, cs_plain), (ts_raw, ts_plain)):
            d_raw = DiagnosticReport(raw).run_all().to_dict()["parallel_trends"]
            d_plain = DiagnosticReport(plain).run_all().to_dict()["parallel_trends"]
            assert d_raw["method"] == "joint_wald_event_study_survey"
            assert d_plain["method"] == "joint_wald_event_study_survey"
            np.testing.assert_allclose(
                d_plain["test_statistic"], d_raw["test_statistic"], rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                d_plain["joint_p_value"], d_raw["joint_p_value"], rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                d_plain["df_denom"], d_raw["df_denom"], rtol=1e-12, atol=1e-12
            )
            assert d_plain["pre_period_source"] == "aggregate_event_study"
            assert "pre_period_source" not in d_raw

    def test_derived_route_error_paths_carry_provenance(self, cs_plain_fit):
        # A derived-route consumer failure must stay schema-distinguishable
        # from a raw-route one (the additive-key contract).
        cs, _ = cs_plain_fit

        def boom(*args, **kwargs):
            raise RuntimeError("synthetic consumer failure")

        with patch("diff_diff.pretrends.compute_pretrends_power", boom):
            d = DiagnosticReport(cs).run_all().to_dict()["pretrends_power"]
        assert d["status"] == "error"
        assert d["pre_period_source"] == "aggregate_event_study"

        from diff_diff.honest_did import HonestDiD

        with patch.object(HonestDiD, "sensitivity_analysis", boom):
            d = DiagnosticReport(cs).run_all().to_dict()["sensitivity"]
        assert d["status"] == "error"
        assert d["pre_period_source"] == "aggregate_event_study"

    def test_warning_then_failure_rides_skipped_section_and_top_level(self, cs_plain_fit):
        # A warning emitted by aggregate('event_study') immediately before
        # the call raises must appear BOTH on the gate-skipped consuming
        # section and in the top-level warnings channel.
        cs, _ = cs_plain_fit

        def warn_then_raise(self, *args, **kwargs):
            warnings.warn("kit caveat before failure", UserWarning, stacklevel=2)
            raise NotImplementedError("synthetic derivation failure")

        with patch.object(type(cs), "aggregate", warn_then_raise):
            results = DiagnosticReport(cs).run_all()
        d = results.to_dict()
        pt = d["parallel_trends"]
        assert pt["status"] == "skipped"
        assert "NotImplementedError" in pt["reason"]
        assert any("kit caveat before failure" in w for w in pt.get("warnings", []))
        assert any("kit caveat before failure" in w for w in d["warnings"])

    def test_successful_empty_derivation_warning_rides_skipped_section(self):
        # A successful reference-only derivation that EMITS a warning:
        # the warning appears on the gate-skipped consuming section AND at
        # the top level, and the section carries the derived provenance.
        from diff_diff import TwoStageDiD

        sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ts = TwoStageDiD().fit(
                sdf, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
            )
        orig = type(ts).aggregate

        def warn_then_succeed(self, *args, **kwargs):
            warnings.warn("reference-only surface caveat", UserWarning, stacklevel=2)
            return orig(self, *args, **kwargs)

        with patch.object(type(ts), "aggregate", warn_then_succeed):
            d = DiagnosticReport(ts).run_all().to_dict()
        pt = d["parallel_trends"]
        assert pt["status"] == "skipped"
        assert pt["pre_period_source"] == "aggregate_event_study"
        assert any("reference-only surface caveat" in w for w in pt.get("warnings", []))
        assert any("reference-only surface caveat" in w for w in d["warnings"])

    def test_wrong_container_type_warning_rides_skipped_section(self, cs_plain_fit):
        # Defensive branch: aggregate() warns and then returns a
        # non-EventStudyResults object — treated exactly like a raised
        # exception (failure recorded, warning republished on the section).
        cs, _ = cs_plain_fit

        def warn_then_wrong_type(self, *args, **kwargs):
            warnings.warn("wrong-type caveat", UserWarning, stacklevel=2)
            return {"not": "a container"}

        with patch.object(type(cs), "aggregate", warn_then_wrong_type):
            d = DiagnosticReport(cs).run_all().to_dict()
        for check in ("parallel_trends", "pretrends_power", "sensitivity"):
            assert d[check]["status"] == "skipped", d[check]
            assert "unexpected dict" in d[check]["reason"]
        pt = d["parallel_trends"]
        assert any("wrong-type caveat" in w for w in pt.get("warnings", []))
        assert any("wrong-type caveat" in w for w in d["warnings"])

    def test_user_opted_out_check_carries_no_derived_provenance(self, cs_plain_fit):
        # A run_*=False opt-out skip never consulted the resolver and must
        # stay a plain opt-out skip — no provenance, no derivation warnings
        # — while the consuming sections still carry them.
        cs, _ = cs_plain_fit
        orig = type(cs).aggregate

        def warning_aggregate(self, *args, **kwargs):
            warnings.warn("kit caveat", UserWarning, stacklevel=2)
            return orig(self, *args, **kwargs)

        with patch.object(type(cs), "aggregate", warning_aggregate):
            d = DiagnosticReport(cs, run_sensitivity=False).run_all().to_dict()
        sens = d["sensitivity"]
        assert sens["status"] == "skipped"
        assert "user opted out" in sens["reason"]
        assert "pre_period_source" not in sens
        assert "warnings" not in sens
        pt = d["parallel_trends"]
        assert pt["status"] == "ran"
        assert any("kit caveat" in w for w in pt.get("warnings", []))

    def test_derived_warning_single_copy_at_top_level(self, cs_plain_fit):
        # One derivation event -> one top-level copy, even when three
        # consuming sections each carry the section-local copy.
        cs, _ = cs_plain_fit
        orig = type(cs).aggregate

        def warning_aggregate(self, *args, **kwargs):
            warnings.warn("single-copy caveat", UserWarning, stacklevel=2)
            return orig(self, *args, **kwargs)

        with patch.object(type(cs), "aggregate", warning_aggregate):
            d = DiagnosticReport(cs).run_all().to_dict()
        for check in ("parallel_trends", "pretrends_power", "sensitivity"):
            assert any("single-copy caveat" in w for w in d[check].get("warnings", []))
        assert sum("single-copy caveat" in w for w in d["warnings"]) == 1

    @staticmethod
    def _bootstrapped_relay_fits():
        from diff_diff import ImputationDiD, TwoStageDiD

        sdf = generate_staggered_data(n_units=100, n_periods=6, treatment_effect=1.5, seed=7)
        kw = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            imp = ImputationDiD(pretrends=True, n_bootstrap=19, seed=1).fit(sdf, **kw)
            ts = TwoStageDiD(pretrends=True, n_bootstrap=19, seed=1).fit(sdf, **kw)
        return imp, ts

    def test_bootstrap_relay_heterogeneity_runs_from_group_effects(self):
        # 4.0: a bootstrapped plain ImputationDiD / TwoStageDiD fit STORES the
        # percentile event-study AND group surfaces (aggregate() relays them),
        # so DR heterogeneity RUNS - sourced from the stored ``group_effects``
        # (``_collect_effect_scalars`` reads group_effects first) - and
        # publishes numeric fields that match the relayed group container.
        for res in self._bootstrapped_relay_fits():
            assert res.bootstrap_results is not None
            assert res.event_study_effects is not None
            assert res.group_effects is not None
            het = DiagnosticReport(res).run_all().to_dict()["heterogeneity"]
            assert het["status"] == "ran", het
            assert het["source"] == "group_effects"
            grp = res.aggregate("group")
            finite = grp.att[np.isfinite(grp.att)]
            assert het["n_effects"] == finite.size > 0
            np.testing.assert_allclose(het["mean"], float(np.mean(finite)), rtol=1e-12)
            np.testing.assert_allclose(het["min"], float(np.min(finite)), rtol=1e-12)
            np.testing.assert_allclose(het["max"], float(np.max(finite)), rtol=1e-12)
            assert het["sign_consistent"] == bool(np.all(finite >= 0) or np.all(finite <= 0))

    def test_bootstrap_relay_parallel_trends_runs_on_relayed_surface(self):
        # The percentile event-study surface (pretrends=True leads) the
        # bootstrapped fit STORES - and aggregate("event_study") relays -
        # feeds DR's parallel-trends check: it RUNS. DR reads the stored raw
        # field first, so this is the raw-field route (no derived-route
        # provenance key), and the field equals the relayed container.
        for res in self._bootstrapped_relay_fits():
            es = res.aggregate("event_study")
            assert es.vcov is None  # percentile surface: no covariance
            assert ((es.event_time < -1) & np.isfinite(es.p_value)).any()
            times = es.event_time.tolist()
            for e, row in res.event_study_effects.items():
                assert row["effect"] == es.att[times.index(e)]
            pt = DiagnosticReport(res).run_all().to_dict()["parallel_trends"]
            assert pt["status"] == "ran", pt
            assert "pre_period_source" not in pt
            # No covariance -> the per-row Bonferroni path, never a joint Wald.
            assert pt["method"] == "bonferroni"
            assert np.isfinite(pt["joint_p_value"])
            assert {p["period"] for p in pt["per_period"]} == {
                int(e) for e, p in zip(es.event_time, es.p_value) if e < -1 and np.isfinite(p)
            }

    def test_bootstrap_absent_surface_heterogeneity_skips_with_context(self):
        # A bootstrapped fit WITHOUT the stored surfaces (a pre-4.0 pickle,
        # or a fit whose fail-soft materialization dropped them) fails
        # closed: BOTH raw fields cleared (the collector reads group_effects
        # first), the derivation hits the relay's absent-surface ValueError,
        # and the section publishes the context and no numeric fields.
        import dataclasses

        imp, _ = self._bootstrapped_relay_fits()
        stripped = dataclasses.replace(imp, event_study_effects=None, group_effects=None)
        with pytest.raises(ValueError, match="no stored event_study surface"):
            stripped.aggregate("event_study")
        d = DiagnosticReport(stripped).run_all().to_dict()
        het = d["heterogeneity"]
        assert het["status"] == "skipped"
        assert "aggregate('event_study')" in het["reason"]
        assert "ValueError" in het["reason"]
        assert "no stored event_study surface" in het["reason"]
        assert "n_effects" not in het
        assert "mean" not in het


# ---------------------------------------------------------------------------
# Pre-trends power tier on the 80%-power benchmark (PR #937 widening)
# ---------------------------------------------------------------------------
class TestPretrendsPowerTierBenchmark:
    """The tier table promises "80% power to detect a violation of magnitude
    M", so the tier is computed from the MDV at target 0.80 for the result's
    own pretest form, alpha, weights and covariance."""

    @staticmethod
    def _twenty_lead_nis():
        from event_study_surface_builders import calendar_surface

        from diff_diff import PreTrendsPower

        rows = {year: (0.0, 1.0) for year in range(2000, 2020)}
        rows[2021] = (1.0, 1.0)
        rows[2022] = (1.0, 1.0)
        surface = calendar_surface(rows, reference=2020, post_periods=[2021, 2022], vcov=np.eye(22))
        res = PreTrendsPower(alpha=0.10, power=0.80).fit(surface)
        assert res.mdv == 0.0  # null rejection 1 - 0.9**20 = 0.878 > 0.80
        return res

    def test_precomputed_other_target_tiers_on_benchmark(self, cs_fit):
        from diff_diff import BusinessReport, PreTrendsPower
        from diff_diff.diagnostic_report import _power_tier

        fit, data = cs_fit
        es = fit.aggregate("event_study")
        pp = PreTrendsPower(pretest_form="wald", alpha=0.10, power=0.05).fit(es)
        assert pp.mdv == 0.0
        bench = PreTrendsPower(pretest_form="wald", alpha=0.10, power=0.80).fit(es)
        dr = DiagnosticReport(fit, data=data, alpha=0.10, precomputed={"pretrends_power": pp})
        schema = dr.to_dict()
        att = abs(schema["headline_metric"]["value"])
        ratio = bench.max_abs_pre_violation / att
        block = schema["pretrends_power"]
        assert block["tier"] == _power_tier(ratio)
        assert block["tier_target_power"] == 0.80
        np.testing.assert_allclose(block["tier_mdv"], bench.mdv, rtol=1e-12)
        np.testing.assert_allclose(block["mdv_share_of_att"], ratio, rtol=1e-12)
        assert block["mdv"] == 0.0 and block["target_power"] == 0.05

        br = BusinessReport(fit, data=data, precomputed={"pretrends_power": pp})
        lifted = br.to_dict()["pre_trends"]
        for key in ("target_power", "tier_target_power", "tier_mdv", "tier_reason_code"):
            assert key in lifted
        text = br.full_report()
        assert (
            "- Minimum detectable violation (MDV, linear violation) at requested target power 0.05: 0\n"
            in text
        )
        assert f"- 80%-power benchmark MDV (linear violation): {bench.mdv:.3g}" in text
        assert (
            "- Max pre-period level deviation at the 80%-power MDV: "
            f"{bench.max_abs_pre_violation:.3g}"
        ) in text
        assert ("well-powered" in br.summary()) is (ratio < 0.25)
        sens = PreTrendsPower(pretest_form="wald", alpha=0.10, power=0.05)
        assert "met with no violation" in sens.sensitivity_to_honest_did(es)["interpretation"]

    def test_precomputed_positive_side(self, cs_fit):
        import dataclasses

        from diff_diff import BusinessReport, PreTrendsPower

        fit, data = cs_fit
        es = fit.aggregate("event_study")
        pp = PreTrendsPower(pretest_form="wald", alpha=0.10, power=0.05).fit(es)
        tight = dataclasses.replace(pp, vcov=pp.vcov * 0.25)
        block = DiagnosticReport(
            fit, data=data, alpha=0.10, precomputed={"pretrends_power": tight}
        ).to_dict()["pretrends_power"]
        assert block["tier"] == "well_powered"
        assert block["mdv_share_of_att"] < 0.20
        br = BusinessReport(fit, data=data, precomputed={"pretrends_power": tight})
        assert "well-powered" in br.summary()

    def test_zero_benchmark_default_path(self, cs_fit, monkeypatch):
        from diff_diff import BusinessReport

        fit, data = cs_fit
        res = self._twenty_lead_nis()
        monkeypatch.setattr("diff_diff.pretrends.compute_pretrends_power", lambda *a, **k: res)
        dr = DiagnosticReport(fit, data=data, alpha=0.10)
        block = dr.to_dict()["pretrends_power"]
        assert block["tier"] == "unknown"
        assert block["tier_reason_code"] == "zero_benchmark"
        assert block["mdv_share_of_att"] is None
        assert block["tier_n_pre_periods"] == 20
        assert block["tier_reason"] is not None
        dr_text = dr.summary()
        assert "NIS box test (normal cutoffs) on 20 pre-periods" in dr_text
        assert "well-powered" not in dr_text
        br = BusinessReport(fit, data=data, alpha=0.10)
        assert "NIS box test (normal cutoffs) on 20 pre-periods" in br.summary()
        assert "well-powered" not in br.summary()
        assert "NIS box test (normal cutoffs) on 20 pre-periods" in br.full_report()

    def test_zero_benchmark_precomputed_path(self, cs_fit):
        fit, data = cs_fit
        res = self._twenty_lead_nis()
        block = DiagnosticReport(fit, data=data, precomputed={"pretrends_power": res}).to_dict()[
            "pretrends_power"
        ]
        assert block["tier"] == "unknown"
        assert block["tier_reason_code"] == "zero_benchmark"
        assert block["mdv_share_of_att"] is None

    def test_power_error_full_report_renders(self, cs_fit, monkeypatch):
        from diff_diff import BusinessReport

        fit, data = cs_fit

        def boom(*a, **k):
            raise RuntimeError("stub failure")

        monkeypatch.setattr("diff_diff.pretrends.compute_pretrends_power", boom)
        br = BusinessReport(fit, data=data)
        assert br.to_dict()["pre_trends"]["target_power"] is None
        text = br.full_report()
        assert "Pre-trends power not computed" in text
        assert "requested target power" not in text

    def test_non_finite_benchmark(self, cs_fit):
        from diff_diff import PreTrendsPower

        fit, data = cs_fit
        es = fit.aggregate("event_study")
        k = len(PreTrendsPower(pretest_form="wald").fit(es).violation_weights)
        pp = PreTrendsPower(
            pretest_form="wald",
            power=0.50,
            violation_type="custom",
            violation_weights=np.zeros(k),
        ).fit(es, M=1.0)
        block = DiagnosticReport(fit, data=data, precomputed={"pretrends_power": pp}).to_dict()[
            "pretrends_power"
        ]
        assert block["tier"] == "unknown"
        assert block["tier_reason_code"] == "benchmark_not_finite"
        assert block["tier_reason"] is not None

    def test_stub_without_alpha_uses_report_alpha(self, cs_fit):
        from diff_diff import PreTrendsPower

        fit, data = cs_fit
        es = fit.aggregate("event_study")
        real = PreTrendsPower(pretest_form="wald", alpha=0.10).fit(es)

        class _NoAlphaStub:
            mdv = 0.1
            power = 0.5
            target_power = 0.50
            violation_magnitude = 0.1
            n_pre_periods = real.n_pre_periods
            pretest_form = "wald"
            violation_weights = real.violation_weights
            vcov = real.vcov

        block = DiagnosticReport(
            fit, data=data, alpha=0.10, precomputed={"pretrends_power": _NoAlphaStub()}
        ).to_dict()["pretrends_power"]
        assert block["tier_alpha"] == 0.10
        np.testing.assert_allclose(block["tier_mdv"], real.mdv, rtol=1e-12)

    def test_legacy_stub_other_target_is_unknown(self, cs_fit):
        fit, data = cs_fit

        class _LegacyStub:
            mdv = 0.1
            power = 0.5
            alpha = 0.05
            target_power = 0.50
            violation_magnitude = 0.1
            n_pre_periods = 3

        block = DiagnosticReport(
            fit, data=data, precomputed={"pretrends_power": _LegacyStub()}
        ).to_dict()["pretrends_power"]
        assert block["tier"] == "unknown"
        assert block["tier_reason_code"] == "not_recomputable"
        assert "violation_weights" in block["tier_reason"]

    def test_power_block_lifted_when_parallel_trends_skipped(self, cs_fit):
        from diff_diff import BusinessReport

        fit, data = cs_fit
        dr = DiagnosticReport(fit, data=data, run_parallel_trends=False)
        assert dr.to_dict()["pretrends_power"]["status"] == "ran"
        lifted = BusinessReport(fit, data=data, diagnostics=dr).to_dict()["pre_trends"]
        assert lifted["status"] != "computed"
        assert lifted["power_status"] == "ran"
        assert lifted["tier_target_power"] == 0.80
        assert lifted["tier_mdv"] is not None
        text = BusinessReport(fit, data=data, diagnostics=dr).full_report()
        assert "- Power tier: `" in text
        assert "- Minimum detectable violation (MDV, linear violation): " in text
        # A constant benchmark names its shape too (the full report can be the
        # only prose showing the power result when parallel trends is skipped).
        from diff_diff import PreTrendsPower

        pp_c = PreTrendsPower(violation_type="constant").fit(fit.aggregate("event_study"))
        dr_c = DiagnosticReport(
            fit, data=data, run_parallel_trends=False, precomputed={"pretrends_power": pp_c}
        )
        text_c = BusinessReport(fit, data=data, diagnostics=dr_c).full_report()
        assert "- Minimum detectable violation (MDV, constant violation): " in text_c

    def test_limited_power_sentence_names_the_benchmark_test(self, cs_fit):
        import dataclasses

        from diff_diff import BusinessReport, PreTrendsPower

        fit, data = cs_fit
        es = fit.aggregate("event_study")
        pp = PreTrendsPower(alpha=0.001, power=0.50).fit(es)
        wide = dataclasses.replace(pp, vcov=pp.vcov * 400.0)
        dr = DiagnosticReport(fit, data=data, precomputed={"pretrends_power": wide})
        block = dr.to_dict()["pretrends_power"]
        assert block["tier"] == "underpowered"
        n = block["tier_n_pre_periods"]
        label = (
            f"and a non-rejection does not prove the assumption. Pre-trends power is "
            f"measured on the NIS box test (normal cutoffs) on {n} pre-periods at alpha 0.001 "
            "against a "
            "linear violation: that test has limited power."
        )
        assert label in dr.summary()
        br = BusinessReport(fit, data=data, precomputed={"pretrends_power": wide})
        assert label in br.summary()

    def test_tier_sentences_name_the_benchmark_test(self, cs_fit):
        """The tier's benchmark (NIS by default) can differ from the displayed
        joint Wald p-value, so every tier sentence names its own test."""
        from diff_diff import BusinessReport, PreTrendsPower

        fit, data = cs_fit
        dr = DiagnosticReport(fit, data=data)
        block = dr.to_dict()["pretrends_power"]
        assert block["tier"] in ("well_powered", "moderately_powered")
        n = block["tier_n_pre_periods"]
        label = f"NIS box test (normal cutoffs) on {n} pre-periods at alpha 0.05"
        # The verdict ends its own sentence; the power sentence names its test.
        power = f". Pre-trends power is measured on the {label} against a linear violation: that test is"
        assert power in dr.summary()
        br = BusinessReport(fit, data=data)
        assert power in br.summary()
        assert f"(measured on the {label})" in br.full_report()

        es = fit.aggregate("event_study")
        pp = PreTrendsPower(pretest_form="wald", alpha=0.10).fit(es)
        dr_w = DiagnosticReport(fit, data=data, precomputed={"pretrends_power": pp})
        assert dr_w.to_dict()["pretrends_power"]["tier"] in ("well_powered", "moderately_powered")
        assert (
            "Pre-trends power is measured on the joint Wald test (chi-square reference)"
            in dr_w.summary()
        )
        assert "at alpha 0.1" in dr_w.summary()

    def test_power_not_assessed_is_not_called_limited(self, cs_fit):
        from diff_diff import BusinessReport

        fit, data = cs_fit
        dr = DiagnosticReport(fit, data=data, run_pretrends_power=False)
        schema = dr.to_dict()
        assert schema["parallel_trends"]["verdict"] == "no_detected_violation"
        assert schema["pretrends_power"]["status"] != "ran"
        text = dr.summary()
        assert "power was not assessed" in text
        assert "limited power" not in text
        assert "joint p" in text or "p =" in text
        br = BusinessReport(fit, data=data, diagnostics=dr)
        assert "power was not assessed" in br.summary()
        assert "limited power" not in br.summary()

    def test_power_not_tiered_clause(self):
        from diff_diff.diagnostic_report import _power_not_tiered_clause

        assert _power_not_tiered_clause({}, ran=False) == "pre-trends power was not assessed"
        assert "could not be recomputed" in _power_not_tiered_clause(
            {"tier_reason_code": "not_recomputable"}, ran=True
        )
        text = _power_not_tiered_clause(
            {
                "tier_mdv": 1.393,
                "tier_pretest_form": "nis",
                "tier_n_pre_periods": 3,
                "tier_alpha": 0.05,
            },
            ran=True,
        )
        assert (
            "80%-power MDV on the NIS box test (normal cutoffs) on 3 pre-periods at alpha 0.05 is 1.39"
            in text
        )
        assert "power relative to the effect is not defined" in text

    def test_wald_verdict_and_nis_power_are_separate_sentences(self):
        """Six independent unit-SE leads with t-statistics [2, 0, 0, 0, 0, 0]:
        the joint Wald test does not reject (p = 0.677), and on a linear
        violation with ATT 8 the NIS benchmark is well-powered while the Wald
        benchmark is only moderately powered. The summary must not credit the
        NIS power to the Wald non-rejection."""
        from scipy import stats

        from diff_diff import PreTrendsPower
        from diff_diff.diagnostic_report import (
            _power_tier,
            _pretrends_tier_fields,
            _render_overall_interpretation,
            _tier_section_keys,
        )
        from tests.helpers.event_study_surface_builders import calendar_surface

        est = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        rows = {t: {"effect": e, "se": 1.0} for t, e in enumerate(est)}
        rows[7] = {"effect": 8.0, "se": 1.0}
        surface = calendar_surface(rows, reference=6, post_periods=[7], vcov=np.eye(7))
        joint_p = float(stats.chi2.sf(4.0, 6))
        assert joint_p == pytest.approx(0.677, abs=1e-3)
        nis = PreTrendsPower(alpha=0.05, power=0.80).fit(surface)
        wald = PreTrendsPower(alpha=0.05, power=0.80, pretest_form="wald").fit(surface)
        assert _power_tier(nis.max_abs_pre_violation / 8.0) == "well_powered"
        assert _power_tier(wald.max_abs_pre_violation / 8.0) == "moderately_powered"
        # At the NIS 80%-power violation the Wald test has well under 80% power.
        assert wald.power_at(nis.mdv) < 0.65

        fields = _pretrends_tier_fields(nis, 8.0, 0.05)
        assert fields["tier"] == "well_powered"
        schema = {
            "estimator": {"class_name": "TwoWayFixedEffectsResults", "display_name": "TWFE"},
            "headline_metric": {"status": "skipped"},
            "parallel_trends": {
                "status": "ran",
                "verdict": "no_detected_violation",
                "joint_p_value": joint_p,
                "method": "joint_wald",
            },
            "pretrends_power": {
                "status": "ran",
                "violation_type": "linear",
                "tier": fields["tier"],
                **_tier_section_keys(fields),
            },
            "sensitivity": {"status": "skipped"},
        }
        text = _render_overall_interpretation(schema, {})
        assert "are consistent with parallel trends (joint p = 0.677). " in text
        assert (
            "Pre-trends power is measured on the NIS box test (normal cutoffs) on 6 "
            "pre-periods at alpha "
            "0.05 against a linear violation: that test is well-powered"
        ) in text
        assert "would likely have been detected by that test." in text
        assert "and the test is well-powered" not in text

        # BusinessReport: the same section through its lift and summary renderer.
        from diff_diff.business_report import _lift_pre_trends, _render_summary

        dr_schema = dict(schema)
        dr_schema["parallel_trends"] = {
            **schema["parallel_trends"],
            "n_pre_periods": 6,
            "df_denom": None,
        }
        br_pt = _lift_pre_trends(dr_schema)
        br_text = _render_summary({"headline": {}, "pre_trends": br_pt})
        assert "are consistent with parallel trends (joint p = 0.677). " in br_text
        assert (
            "Pre-trends power is measured on the NIS box test (normal cutoffs) on 6 "
            "pre-periods at alpha "
            "0.05 against a linear violation: that test is well-powered"
        ) in br_text
        assert "and the test is well-powered" not in br_text

    def test_varying_base_power_is_not_tiered(self):
        """On a varying-base CallawaySantAnna fit the pre-treatment coefficients
        are consecutive-period comparisons: a linear trend in the outcome shifts
        each of them by the same amount (on this evenly spaced grid), so a
        benchmark in those coefficients (``linear``, ``constant`` or any other
        shape) is not a level violation comparable with the effect. The tier is
        withheld (reason ``varying_base``), the MDV is still reported as a shift
        in those comparisons, and no detection claim is made; a universal-base
        fit keeps the tier and the claim."""
        from diff_diff import (
            BusinessReport,
            CallawaySantAnna,
            PreTrendsPower,
            generate_staggered_data,
        )

        sdf = generate_staggered_data(
            n_units=100, n_periods=12, cohort_periods=[8], treatment_effect=2.0, seed=0
        )
        kw = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = CallawaySantAnna().fit(sdf, **kw)
            # A linear outcome trend for the treated units shifts every
            # varying-base pre-period coefficient equally.
            slope = 0.058
            shifted = sdf.copy()
            treated = shifted["first_treat"] > 0
            shifted.loc[treated, "outcome"] += slope * shifted.loc[treated, "period"]
            fit_shifted = CallawaySantAnna().fit(shifted, **kw)
            es, es_s = fit.aggregate("event_study"), fit_shifted.aggregate("event_study")
        pre = es.event_time < 0
        pre &= ~es.is_reference
        diffs = (es_s.att - es.att)[pre]
        assert len(diffs) == 7
        np.testing.assert_allclose(diffs, slope, rtol=1e-8)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dr = DiagnosticReport(fit, data=sdf)
            block = dr.to_dict()["pretrends_power"]
            br = BusinessReport(fit, data=sdf)
            texts = (dr.summary(), br.summary())
        assert block["status"] == "ran" and block["tier_varying_base"] is True
        assert block["tier"] == "unknown" and block["tier_reason_code"] == "varying_base"
        assert block["mdv_share_of_att"] is None
        assert np.isfinite(block["mdv"]) and block["mdv"] > 0  # the MDV is still reported
        lifted = br.to_dict()["pre_trends"]
        assert lifted["tier_varying_base"] is True and lifted["power_tier"] == "unknown"
        for text in texts:
            assert "pre-trends power is not tiered" in text
            assert "consecutive-period (varying-base) comparisons" in text
            assert "would likely have been detected" not in text
        full = br.full_report()
        assert "MDV, linear violation; magnitude along the violation pattern in consecutive" in full
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pp70 = PreTrendsPower(power=0.70).fit(fit.aggregate("event_study"))
            full70 = BusinessReport(
                fit, data=sdf, precomputed={"pretrends_power": pp70}
            ).full_report()
        assert (
            "- 80%-power benchmark MDV (linear violation; magnitude along the violation pattern): "
            in full70
        )
        assert "- Max pre-period absolute shift in consecutive-period comparisons at the" in full70
        assert "level deviation" not in full70
        assert "Max pre-period shift in consecutive-period comparisons at MDV" in full
        assert "Max pre-period level deviation" not in full
        for text in texts + (full,):
            assert "every cohort shares one reference event time" in text

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_u = CallawaySantAnna(base_period="universal").fit(sdf, **kw)
            block_u = DiagnosticReport(fit_u, data=sdf).to_dict()["pretrends_power"]
        assert block_u["tier_varying_base"] is False

        # Precomputed: the benchmark's own base period decides, not the report
        # fit's, for every violation shape. A varying-base benchmark on a
        # universal-base report fit is not tiered; a universal-base benchmark is.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es_v, es_u = fit.aggregate("event_study"), fit_u.aggregate("event_study")
            cases = [(PreTrendsPower().fit(es_v), True), (PreTrendsPower().fit(es_u), False)]
            cases.append((PreTrendsPower(violation_type="constant").fit(es_v), True))
            for pp, varying in cases:
                dr_p = DiagnosticReport(fit_u, data=sdf, precomputed={"pretrends_power": pp})
                br_p = BusinessReport(fit_u, data=sdf, precomputed={"pretrends_power": pp})
                assert dr_p.to_dict()["pretrends_power"]["tier_varying_base"] is varying
                tier = dr_p.to_dict()["pretrends_power"]["tier"]
                if not varying:
                    assert tier == "well_powered"  # positive control for the detection claim
                assert (tier == "unknown") is varying
                for text in (dr_p.summary(), br_p.summary()):
                    assert ("pre-trends power is not tiered" in text) is varying
                    assert ("would likely have been detected by that test." in text) is (
                        not varying
                    )

    def test_varying_base_gapped_grid_shifts_by_observed_gap(self):
        """On a gapped grid a linear outcome trend shifts each varying-base
        comparison by the slope times the gap between its observed periods, so
        no coefficient-space benchmark is a level violation: the power tier is
        withheld."""
        from diff_diff import BusinessReport, CallawaySantAnna, generate_staggered_data

        sdf = generate_staggered_data(
            n_units=300, n_periods=12, cohort_periods=[8], treatment_effect=2.0, seed=1
        )
        sdf = sdf[sdf["period"] != 3]
        kw = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
        slope = 0.058
        shifted = sdf.copy()
        treated = shifted["first_treat"] > 0
        shifted.loc[treated, "outcome"] += slope * shifted.loc[treated, "period"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = CallawaySantAnna().fit(sdf, **kw)
            es = fit.aggregate("event_study")
            es_s = CallawaySantAnna().fit(shifted, **kw).aggregate("event_study")
            texts = (
                DiagnosticReport(fit, data=sdf).summary(),
                BusinessReport(fit, data=sdf).summary(),
            )
        pre = (es.event_time < 0) & ~es.is_reference
        shift = dict(zip(es.event_time[pre].tolist(), (es_s.att - es.att)[pre].tolist()))
        assert shift[-4] == pytest.approx(2 * slope, rel=1e-8)  # period 4 vs period 2
        for e, v in shift.items():
            if e != -4:
                assert v == pytest.approx(slope, rel=1e-8)
        for text in texts:
            assert "pre-trends power is not tiered" in text
            assert "would likely have been detected" not in text

    def test_survey_f_verdict_and_chi_square_benchmark_are_named(self):
        """Two leads, alpha 0.05, survey denominator df 8: the verdict uses an
        F(2, 8) reference while a Wald power benchmark uses chi-square, so both
        reports name each reference."""
        from scipy import stats

        from diff_diff import PreTrendsPower
        from diff_diff.business_report import (
            _lift_pre_trends,
            _render_full_report,
            _render_summary,
        )
        from diff_diff.diagnostic_report import (
            _pretrends_tier_fields,
            _render_overall_interpretation,
            _tier_section_keys,
        )
        from tests.helpers.event_study_surface_builders import calendar_surface

        rows = {0: {"effect": 0.3, "se": 1.0}, 1: {"effect": -0.2, "se": 1.0}}
        rows[3] = {"effect": 20.0, "se": 1.0}
        surface = calendar_surface(rows, reference=2, post_periods=[3], vcov=np.eye(3))
        wald = PreTrendsPower(alpha=0.05, power=0.80, pretest_form="wald").fit(surface)
        # The two rejection cutoffs on the Wald-statistic scale differ.
        assert stats.chi2.isf(0.05, 2) == pytest.approx(5.99, abs=0.01)
        assert 2 * stats.f.isf(0.05, 2, 8) == pytest.approx(8.92, abs=0.01)

        fields = _pretrends_tier_fields(wald, 20.0, 0.05)
        jp = float(stats.f.sf(0.13 / 2, 2, 8))
        schema = {
            "estimator": {"class_name": "TwoWayFixedEffectsResults", "display_name": "TWFE"},
            "headline_metric": {"status": "skipped"},
            "parallel_trends": {
                "status": "ran",
                "verdict": "no_detected_violation",
                "joint_p_value": jp,
                "method": "joint_wald_event_study_survey",
                "df_denom": 8.0,
                "n_pre_periods": 2,
            },
            "pretrends_power": {
                "status": "ran",
                "violation_type": "linear",
                "tier": fields["tier"],
                **_tier_section_keys(fields),
            },
            "sensitivity": {"status": "skipped"},
        }
        verdict = f"(joint p = {jp:.3g}, F reference with 8 denominator df)"
        bench = "joint Wald test (chi-square reference) on 2 pre-periods at alpha 0.05"
        text = _render_overall_interpretation(schema, {})
        assert verdict in text and bench in text
        br_pt = _lift_pre_trends(schema)
        br_summary = _render_summary({"headline": {}, "pre_trends": br_pt})
        assert verdict in br_summary
        assert bench in _render_summary({"headline": {}, "pre_trends": br_pt})
        full = _render_full_report({"headline": {}, "pre_trends": br_pt})
        assert verdict in full and f"(measured on the {bench})" in full

        # Every non-rejection branch carries the verdict's F reference.
        base = schema["pretrends_power"]
        variants = [
            {**base, "tier": "well_powered"},
            {**base, "tier": "moderately_powered"},
            {**base, "tier": "unknown", "tier_reason_code": "zero_benchmark"},
            {**base, "tier": "underpowered"},
            {**base, "tier": "unknown", "tier_reason_code": "not_recomputable"},
            {"status": "skipped", "reason": "stub"},
        ]
        for block in variants:
            for method in ("joint_wald_survey", "joint_wald_event_study_survey"):
                sch = {
                    **schema,
                    "parallel_trends": {**schema["parallel_trends"], "method": method},
                    "pretrends_power": block,
                }
                assert verdict in _render_overall_interpretation(sch, {}), (block, method)
                br_block = _lift_pre_trends(sch)
                assert verdict in _render_summary({"headline": {}, "pre_trends": br_block}), (
                    block,
                    method,
                )

    def test_varying_base_zero_benchmark_is_explained(self):
        from diff_diff.business_report import _lift_pre_trends, _render_full_report
        from diff_diff.diagnostic_report import _render_overall_interpretation

        pp = {
            "status": "ran",
            "violation_type": "linear",
            "tier": "unknown",
            "tier_varying_base": True,
            "tier_reason_code": "varying_base",
            "tier_reason": "varying",
            "tier_mdv": 0.0,
            "tier_pretest_form": "nis",
            "tier_alpha": 0.10,
            "tier_n_pre_periods": 22,
        }
        schema = {
            "estimator": {"class_name": "CallawaySantAnnaResults", "display_name": "CS"},
            "headline_metric": {"status": "skipped"},
            "parallel_trends": {
                "status": "ran",
                "verdict": "no_detected_violation",
                "joint_p_value": 0.5,
                "method": "joint_wald",
            },
            "pretrends_power": pp,
            "sensitivity": {"status": "skipped"},
        }
        text = _render_overall_interpretation(schema, {})
        bench = (
            "the power benchmark (NIS box test (normal cutoffs) on 22 pre-periods at alpha "
            "0.1) already rejects at least 80% of the time with no violation"
        )
        assert "pre-trends power is not tiered" in text
        assert bench in text
        from diff_diff.business_report import _render_summary

        br_pt = _lift_pre_trends(schema)
        assert bench in _render_summary({"headline": {}, "pre_trends": br_pt})
        full = _render_full_report({"headline": {}, "pre_trends": _lift_pre_trends(schema)})
        assert "rejects at least 80% of the time even with no violation" in full

    def test_varying_base_refit_advice_names_the_common_reference(self):
        """Two cohorts with a gap right before one cohort's adoption: a
        universal-base refit has no common reference event time (power analysis
        refuses it), so the varying-base advice states that requirement."""
        from diff_diff import BusinessReport, CallawaySantAnna, generate_staggered_data

        sdf = generate_staggered_data(
            n_units=120, n_periods=12, cohort_periods=[5, 8], treatment_effect=2.0, seed=0
        )
        sdf = sdf[sdf["period"] != 4]
        kw = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = CallawaySantAnna().fit(sdf, **kw)
            block = DiagnosticReport(fit, data=sdf).to_dict()["pretrends_power"]
            full = BusinessReport(fit, data=sdf).full_report()
            fit_u = CallawaySantAnna(base_period="universal").fit(sdf, **kw)
            block_u = DiagnosticReport(fit_u, data=sdf).to_dict()["pretrends_power"]
        assert block["tier_reason_code"] == "varying_base"
        assert "every cohort shares one reference event time" in block["tier_reason"]
        assert "every cohort shares one reference event time" in full
        assert block_u["status"] != "ran"


class TestSensitivityUnits:
    """A smoothness M is in outcome units: no tier, no multiple of the pre-period variation."""

    GRID = (0.0, 0.1, 1.0)

    @staticmethod
    def _fit(scale):
        rng = np.random.default_rng(0)
        rows = [
            (u, t, 3 if u < 30 else 0, scale * (rng.normal() + 2 * (u < 30) * (t >= 3)))
            for u in range(60)
            for t in range(6)
        ]
        data = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "y"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return CallawaySantAnna(base_period="universal").fit(
                data, outcome="y", unit="unit", time="period", first_treat="first_treat"
            )

    def test_smoothness_verdict_does_not_depend_on_the_outcome_scale(self):
        from diff_diff import BusinessReport

        values = []
        for scale in (1, 100):
            report = DiagnosticReport(
                self._fit(scale),
                sensitivity_method="smoothness",
                sensitivity_M_grid=[M * scale for M in self.GRID],
            )
            section = report.to_dict()["sensitivity"]
            values.append(section["breakdown_M"] / scale)
            assert section["conclusion"] == f"robust_to_M_{section['breakdown_M']:.3g}"
            sentence = f"loses the significance or sign it has at M = 0 at about M = {section['breakdown_M']:.3g} in outcome units"
            business = BusinessReport(self._fit(scale), diagnostics=report)
            for text in (report.summary(), business.summary()):
                assert sentence in text
                assert "pre-period variation" not in text and "fragile" not in text
            assert "sensitivity_fragility" not in [c["topic"] for c in business.caveats()]
        assert values[0] == pytest.approx(values[1], rel=1e-3)

    @pytest.mark.parametrize("method", ["smoothness", "combined"])
    def test_zero_is_fragile(self, method):
        from types import SimpleNamespace

        from diff_diff import BusinessReport

        sens = SimpleNamespace(
            M_values=[0.0, 1.0],
            robust_cis=[(-1.0, 1.0), (-2.0, 2.0)],
            bounds=[(0.0, 0.0), (-1.0, 1.0)],
            breakdown_M=0.0,
            method=method,
            original_estimate=0.1,
            original_se=0.5,
        )
        report = DiagnosticReport(self._fit(1), precomputed={"sensitivity": sens})
        assert report.to_dict()["sensitivity"]["conclusion"] == "fragile"
        assert "already at M = 0" in report.summary()
        business = BusinessReport(self._fit(1), diagnostics=report)
        assert "already at M = 0" in business.summary()
        (caveat,) = [c for c in business.caveats() if c["topic"] == "sensitivity_fragility"]
        assert "pre-period variation" not in caveat["message"]

    def test_combined_value_has_no_units(self):
        from diff_diff.diagnostic_report import _untiered_breakdown_sentence

        text = _untiered_breakdown_sentence({"method": "combined", "breakdown_M": 0.3})
        assert "M = 0.3 (combined restriction)" in text
        assert (
            _untiered_breakdown_sentence({"method": "relative_magnitude", "breakdown_M": 0.3})
            is None
        )
