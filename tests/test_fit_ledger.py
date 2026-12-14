"""Tests for the opt-in fit ledger (``diff_diff.FitLedger``)."""

import asyncio
import builtins
import contextlib
import contextvars
import copy
import dataclasses
import functools
import inspect
import io
import json
import re
import socket
import subprocess
import sys
import textwrap
import threading
import types
import warnings
import weakref

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from diff_diff import _base as _base_module
from diff_diff import fit_ledger
from diff_diff._base import BaseEstimator
from diff_diff.fit_ledger import FitLedger, _fingerprint, _from_json, _to_json

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def two_period():
    return dd.generate_did_data(n_units=40, n_periods=4, seed=1)


@pytest.fixture(scope="module")
def staggered():
    return dd.generate_staggered_data(n_units=60, n_periods=8, seed=3)


@pytest.fixture(scope="module")
def cs_event_study(staggered):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cs = dd.CallawaySantAnna().fit(
            staggered, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
        return cs.aggregate("event_study")


# The one-time notice on opening a ledger is tested in TestWarningAttribution.
pytestmark = pytest.mark.filterwarnings("ignore:FitLedger is open:UserWarning")

DID = dict(outcome="outcome", treatment="treated", post="post")
STAG = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")


@contextlib.contextmanager
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _wrapped(cls):
    return fit_ledger._is_wrapper(cls.__dict__["fit"])


class UserDiD(dd.DifferenceInDifferences):
    """A user subclass whose fit delegates to the library."""

    calls = 0

    def fit(self, data, **kwargs):
        UserDiD.calls += 1
        return super().fit(data, **kwargs)


# ---------------------------------------------------------------------------
# Off by default
# ---------------------------------------------------------------------------


class TestOffByDefault:
    def test_no_wrapper_without_a_ledger(self):
        for cls in fit_ledger._all_subclasses(BaseEstimator):
            if "fit" in cls.__dict__:
                assert not _wrapped(cls), cls.__name__

    def test_originals_restored_after_exit(self, two_period):
        original = dd.DifferenceInDifferences.__dict__["fit"]
        with FitLedger():
            assert _wrapped(dd.DifferenceInDifferences)
        assert dd.DifferenceInDifferences.__dict__["fit"] is original

    def test_results_identical_with_and_without(self, two_period):
        plain = dd.DifferenceInDifferences().fit(two_period, **DID)
        with FitLedger():
            recorded = dd.DifferenceInDifferences().fit(two_period, **DID)
        assert recorded.att == plain.att and recorded.se == plain.se


# ---------------------------------------------------------------------------
# What is recorded
# ---------------------------------------------------------------------------


class TestRecordsUserFits:
    def test_estimators_record_scalar_quintet(self, two_period, staggered):
        with _quiet(), FitLedger() as ledger:
            did = dd.DifferenceInDifferences().fit(two_period, **DID)
            twfe = dd.TwoWayFixedEffects().fit(two_period, unit="unit", **DID)
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            sa = dd.SunAbraham().fit(staggered, **STAG)
            imp = dd.ImputationDiD().fit(staggered, **STAG)
        entries = ledger.entries
        assert [e["class_name"] for e in entries] == [
            "DifferenceInDifferences",
            "TwoWayFixedEffects",
            "CallawaySantAnna",
            "SunAbraham",
            "ImputationDiD",
        ]
        for entry, result in zip(entries, [did, twfe, cs, sa, imp]):
            assert entry["kind"] == "estimator"
            assert entry["status"] == "ok"
            assert entry["source"] == "fit"
            assert entry["result"]["att"] == pytest.approx(float(result.att))
            assert entry["result"]["se"] == pytest.approx(float(result.se))
            assert entry["arguments"]["data"]["$frame"]["n_rows"] == (
                len(two_period) if entry["class_name"] in ("DifferenceInDifferences", "TwoWayFixedEffects") else len(staggered)
            )  # fmt: skip
            assert "recorder_error" not in entry
        assert entries[2]["params"] == _to_json_params(dd.CallawaySantAnna())
        assert ledger.verify() is None

    def test_event_study_results_record_vector(self):
        ev = dd.generate_event_study_data(n_units=60, n_pre=3, n_post=3, seed=2)
        post = sorted(ev.loc[ev["post"] == 1, "period"].unique())
        with _quiet(), FitLedger() as ledger:
            res = dd.TwoWayFixedEffects().fit(
                ev,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
                event_study=True,
                post_periods=post,
            )
        entry = ledger.entries[0]
        assert entry["result"] == {"vector": True, "n": len(res.att)}
        assert entry["arguments"]["post_periods"] == [int(p) for p in post]

    def test_diagnostics(self, staggered, cs_event_study):
        with _quiet(), FitLedger() as ledger:
            honest = dd.HonestDiD(method="relative_magnitude", M=1.0).fit(cs_event_study)
            bacon = dd.BaconDecomposition().fit(staggered, **STAG)
            power = dd.compute_pretrends_power(cs_event_study)
        kinds = [(e["class_name"], e["kind"]) for e in ledger.entries]
        assert kinds == [
            ("HonestDiD", "diagnostic"),
            ("BaconDecomposition", "diagnostic"),
            ("PreTrendsPower", "diagnostic"),
        ]
        loaded = FitLedger.from_json(ledger.to_json())
        honest_f, bacon_f, power_f = (_from_json(e["result"]["fields"]) for e in loaded.entries)
        assert honest_f["ci_lb"] == pytest.approx(honest.ci_lb)
        assert honest_f["ci_ub"] == pytest.approx(honest.ci_ub)
        assert honest_f["lb"] == pytest.approx(honest.lb) and honest_f["M"] == 1.0
        assert bacon_f["twfe_estimate"] == pytest.approx(bacon.twfe_estimate)
        assert power_f["power"] == pytest.approx(power.power)
        assert power_f["mdv"] == pytest.approx(power.mdv)
        table = loaded.to_dataframe()
        assert table.loc[1, "result_fields"]["twfe_estimate"] == pytest.approx(bacon.twfe_estimate)
        honest_input = ledger.entries[0]["arguments"]["results"]
        assert honest_input["results"] == "EventStudyResults"
        assert len(honest_input["content_digest"]) == 64

    def test_linked_input_refers_to_its_entry(self, staggered):
        ev = dd.generate_event_study_data(n_units=60, n_pre=3, n_post=3, seed=2)
        post = sorted(ev.loc[ev["post"] == 1, "period"].unique())
        with _quiet(), FitLedger() as ledger:
            es = dd.TwoWayFixedEffects().fit(
                ev,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
                event_study=True,
                post_periods=post,
            )
            dd.HonestDiD().fit(es)
        assert ledger.entries[1]["arguments"]["results"] == {"from_entry": 0}
        assert ledger.entry_for(es)["seq"] == 0

    def test_survey_design_fields_distinguish_specifications(self, two_period):
        frame = two_period.copy()
        frame["w1"] = 1.0
        frame["w2"] = np.linspace(0.5, 1.5, len(frame))
        with _quiet(), FitLedger() as ledger:
            for weights in ("w1", "w2"):
                dd.DifferenceInDifferences().fit(
                    frame, survey_design=dd.SurveyDesign(weights=weights), **DID
                )
        first, second = (e["arguments"]["survey_design"] for e in ledger.entries)
        assert first["object"] == "SurveyDesign"
        assert first["fields"]["weights"] == "w1" and second["fields"]["weights"] == "w2"


def test_lpdid_event_only_records_its_event_study_size(staggered):
    panel = staggered.copy()
    panel["treat"] = (
        (panel["first_treat"] > 0) & (panel["period"] >= panel["first_treat"])
    ).astype(int)
    kwargs = dict(outcome="outcome", unit="unit", time="period", treatment="treat")
    with _quiet(), FitLedger() as ledger:
        event_only = dd.LPDiD(pre_window=2, post_window=2).fit(panel, only_event=True, **kwargs)
        pooled = dd.LPDiD(pre_window=2, post_window=2).fit(panel, **kwargs)
    first, second = (e["result"] for e in ledger.entries)
    assert first == {"vector": True, "n": len(event_only.event_study)}
    assert second["att"] == pytest.approx(float(pooled.att))
    assert ledger.to_dataframe()["n_coefficients"].iloc[0] == len(event_only.event_study)


class TestParamsRecord:
    def test_learner_settings_distinguish_specifications(self):
        from diff_diff._learners import RidgeLearner

        low = fit_ledger._value_record(RidgeLearner(alpha=0.01))
        high = fit_ledger._value_record(RidgeLearner(alpha=100.0))
        assert low == {"object": "RidgeLearner", "params": {"alpha": 0.01}}
        assert low != high

    def test_learner_in_recorded_params(self, two_period):
        from diff_diff._learners import RidgeLearner

        class Probe(dd.DMLDiD):
            def fit(self, data, **kwargs):
                return None

        with FitLedger() as ledger:
            Probe(outcome_learner=RidgeLearner(alpha=0.01)).fit(two_period)
            Probe(outcome_learner=RidgeLearner(alpha=100.0)).fit(two_period)
        first, second = (e["params"]["outcome_learner"] for e in ledger.entries)
        assert first["params"]["alpha"] == 0.01 and second["params"]["alpha"] == 100.0

    def test_dml_fits_with_different_ridge_penalties_record_differently(self):
        from diff_diff._learners import RidgeLearner

        frame = dd.generate_staggered_data(n_units=60, n_periods=5, seed=2)
        frame["x1"] = np.random.default_rng(0).normal(size=len(frame))
        with _quiet(), FitLedger() as ledger:
            for alpha in (0.01, 100.0):
                dd.DMLDiD(outcome_learner=RidgeLearner(alpha=alpha), seed=0).fit(
                    frame, covariates=["x1"], **STAG
                )
        loaded = FitLedger.from_json(ledger.to_json())
        learners = [e["params"]["outcome_learner"] for e in loaded.entries]
        assert [lr["params"]["alpha"] for lr in learners] == [0.01, 100.0]
        assert all(e["status"] == "ok" for e in loaded.entries)

    def test_random_state_in_learner_params_is_digested(self):
        class ForestLike:
            def __init__(self, random_state=None):
                self.random_state = random_state

            def get_params(self, deep=True):
                return {"random_state": self.random_state}

        one = fit_ledger._value_record(ForestLike(np.random.RandomState(1)))
        two = fit_ledger._value_record(ForestLike(np.random.RandomState(2)))
        gen = fit_ledger._value_record(np.random.default_rng(1))
        assert one["params"]["random_state"]["object"] == "RandomState"
        assert one != two
        assert len(gen["state_sha256"]) == 64

    def test_kwargs_forwarding_learner_is_marked_incomplete(self):
        class Forwarding:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        record = fit_ledger._value_record(Forwarding(alpha=1.0))
        assert record == ["<not recordable>", "Forwarding"]

    def test_unrecordable_object_is_marked(self):
        class Opaque:
            def __init__(self, secret):
                self._hidden = secret

        assert fit_ledger._value_record(Opaque(1)) == ["<not recordable>", "Opaque"]


def _to_json_params(estimator):
    return {k: fit_ledger._safe_json(v) for k, v in estimator.get_params().items()}


# ---------------------------------------------------------------------------
# What is not recorded
# ---------------------------------------------------------------------------


class TestInternalFitsExcluded:
    def test_jackknife_refits_record_one_entry(self, staggered):
        with _quiet(), FitLedger() as ledger:
            dd.CallawaySantAnna(vcov_type="jackknife").fit(staggered, **STAG)
        assert len(ledger) == 1

    def test_decompose_records_nothing(self, staggered):
        with _quiet(), FitLedger() as ledger:
            dd.TwoWayFixedEffects().decompose(staggered, "outcome", "unit", "period", "first_treat")
        assert len(ledger) == 0

    def test_sensitivity_analysis_records_one_fit_only(self, cs_event_study):
        honest = dd.HonestDiD(method="relative_magnitude")
        with _quiet(), FitLedger() as ledger:
            honest.sensitivity_analysis(cs_event_study, M_grid=[0.0, 0.5, 1.0])
        assert len(ledger) == 0

    def test_placebo_helper_records_nothing(self, two_period):
        with _quiet(), FitLedger() as ledger:
            dd.run_placebo_test(
                two_period,
                outcome="outcome",
                treatment="treated",
                time="period",
                unit="unit",
                test_type="fake_timing",
                fake_treatment_period=1,
                post_periods=[2, 3],
            )
        assert len(ledger) == 0

    def test_diagnostic_report_adds_nothing(self, staggered):
        with _quiet(), FitLedger() as ledger:
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            dd.DiagnosticReport(cs).run_all()
        assert len(ledger) == 1

    def test_user_subclass_super_fit_records_once(self, two_period):
        with FitLedger() as ledger:
            UserDiD().fit(two_period, **DID)
        assert len(ledger) == 1
        assert ledger.entries[0]["class_name"] == "UserDiD"

    def test_simulate_power_records_nothing(self):
        before = UserDiD.calls
        with _quiet(), FitLedger() as ledger:
            dd.simulate_power(
                dd.DifferenceInDifferences(), n_units=40, n_simulations=3, seed=1, progress=False
            )
            dd.simulate_power(
                _named("DifferenceInDifferences", UserDiD)(),
                n_units=40,
                n_simulations=3,
                seed=1,
                progress=False,
            )
        assert len(ledger) == 0
        assert UserDiD.calls - before >= 3  # the user subclass really ran

    def test_diagnose_design_records_nothing(self):
        panel = dd.generate_did_data(n_units=20, n_periods=8, seed=4)[["unit", "period", "outcome"]]
        before = UserDiD.calls
        with _quiet(), FitLedger() as ledger:
            dd.diagnose_design(
                panel,
                "outcome",
                "unit",
                "period",
                {"did": _named("DifferenceInDifferences", UserDiD)()},
                cohort_periods=[5],
                n_treated=8,
                n_simulations=3,
                seed=1,
                progress=False,
            )
        assert len(ledger) == 0
        assert UserDiD.calls - before >= 3

    def test_alias_helper_inside_a_library_fit_records_nothing(self, cs_event_study):
        honest_runs = []

        class WithHonest(UserDiD):
            def fit(self, data, **kwargs):
                result = super().fit(data, **kwargs)
                honest_runs.append(dd.compute_honest_did(cs_event_study))
                return result

        with _quiet(), FitLedger() as ledger:
            dd.simulate_power(
                _named("DifferenceInDifferences", WithHonest)(),
                n_units=40,
                n_simulations=2,
                seed=1,
                progress=False,
            )
        assert len(ledger) == 0
        assert len(honest_runs) >= 2  # the alias helper really ran

    def test_dcdh_inner_honest_did_records_nothing(self):
        df = dd.generate_reversible_did_data(n_groups=40, n_periods=6, seed=42)
        with _quiet(), FitLedger() as ledger:
            result = dd.ChaisemartinDHaultfoeuille(seed=1).fit(
                df, "outcome", "group", "period", "treatment", L_max=2, honest_did=True
            )
        assert result.honest_did_results is not None  # the inner HonestDiD ran
        assert [e["class_name"] for e in ledger.entries] == ["ChaisemartinDHaultfoeuille"]

    def test_alias_helper_called_from_library_code_records_nothing(self, cs_event_study):
        code = "result = compute_honest_did(es)\n"
        namespace = {
            "__name__": "diff_diff._fake_library_caller",
            "compute_honest_did": dd.compute_honest_did,
            "es": cs_event_study,
        }
        with _quiet(), FitLedger() as ledger:
            exec(code, namespace)
        assert len(ledger) == 0
        assert namespace["result"] is not None


def _named(name, base):
    """A subclass carrying a supported estimator's class name (roster checks)."""
    return type(name, (base,), {})


class TestAliasHelpers:
    def test_each_alias_records_one_entry_with_its_source(self, cs_event_study):
        with _quiet(), FitLedger() as ledger:
            dd.compute_honest_did(cs_event_study)
            dd.compute_pretrends_power(cs_event_study)
            dd.compute_mdv(cs_event_study)
        assert [(e["class_name"], e["source"]) for e in ledger.entries] == [
            ("HonestDiD", "compute_honest_did"),
            ("PreTrendsPower", "compute_pretrends_power"),
            ("PreTrendsPower", "compute_mdv"),
        ]

    def test_rejected_arguments_record_one_error_entry_each(self, cs_event_study):
        with _quiet(), FitLedger() as ledger:
            with pytest.raises(ValueError):
                dd.compute_honest_did(cs_event_study, M=-1)
            with pytest.raises(ValueError):
                dd.compute_pretrends_power(cs_event_study, alpha=1.0)
            with pytest.raises(ValueError):
                dd.compute_mdv(cs_event_study, alpha=1.0)
        entries = ledger.entries
        assert [(e["class_name"], e["source"], e["status"]) for e in entries] == [
            ("HonestDiD", "compute_honest_did", "error"),
            ("PreTrendsPower", "compute_pretrends_power", "error"),
            ("PreTrendsPower", "compute_mdv", "error"),
        ]
        assert entries[0]["params"]["M"] == -1
        # The helper's own arguments are kept although no fit ran.
        for entry in entries:
            assert entry["arguments"]["results"]["results"] == type(cs_event_study).__name__
        assert set(entries[1]["arguments"]) == {"results", "M", "pre_periods"}
        assert set(entries[2]["arguments"]) == {"results", "pre_periods"}

    def test_alias_result_links_to_its_entry(self, cs_event_study):
        with _quiet(), FitLedger() as ledger:
            bounds = dd.compute_honest_did(cs_event_study)
        assert ledger.entry_for(bounds)["seq"] == 0


# ---------------------------------------------------------------------------
# DesignLock.fit
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def did_lock():
    panel = dd.generate_did_data(n_units=20, n_periods=8, seed=91)[["unit", "period", "outcome"]]
    with _quiet():
        lock = dd.diagnose_design(
            panel,
            "outcome",
            "unit",
            "period",
            {"did": dd.DifferenceInDifferences()},
            cohort_periods=[5],
            n_treated=8,
            n_simulations=4,
            seed=11,
            progress=False,
        ).lock(progress=False)
    frame = panel.copy()
    frame["treated"] = (frame["unit"] < 8).astype(int)
    frame["post"] = (frame["period"] >= 5).astype(int)
    return frame, lock


class TestDesignLockFit:
    def test_success_records_one_linked_entry(self, did_lock):
        frame, lock = did_lock
        with _quiet(), FitLedger() as ledger:
            reconciliation = lock.fit(frame, treatment="treated", post="post")
        assert len(ledger) == 1
        entry = ledger.entries[0]
        assert entry["source"] == "DesignLock.fit"
        assert entry["class_name"] == "DifferenceInDifferences"
        assert entry["status"] == "ok"
        assert entry["result"]["att"] == pytest.approx(float(reconciliation.results.att))
        assert ledger.entry_for(reconciliation)["seq"] == 0
        assert ledger.entry_for(reconciliation.results)["seq"] == 0

    def test_validation_failure_records_one_error_entry(self, did_lock):
        frame, lock = did_lock
        with _quiet(), FitLedger() as ledger:
            with pytest.raises(ValueError, match="pass treatment="):
                lock.fit(frame, first_treat="treated")
        (entry,) = ledger.entries
        assert entry["status"] == "error"
        assert entry["class_name"] == "DifferenceInDifferences"
        assert entry["source"] == "DesignLock.fit"
        assert entry["arguments"]["first_treat"] == "treated"
        assert entry["arguments"]["data"]["$frame"]["n_rows"] == len(frame)

    def test_failure_after_the_inner_fit_records_one_error_entry(self, did_lock, monkeypatch):
        frame, lock = did_lock

        def broken(*args, **kwargs):
            raise RuntimeError("reconcile failed")

        monkeypatch.setattr(type(lock), "_reconcile", broken)
        with _quiet(), FitLedger() as ledger:
            with pytest.raises(RuntimeError, match="reconcile failed"):
                lock.fit(frame, treatment="treated", post="post")
        (entry,) = ledger.entries
        assert entry["status"] == "error"
        assert "reconcile failed" in entry["error"]
        assert entry["arguments"]["data"]["$frame"]["n_rows"] == len(frame)

    def test_inner_fit_failure_records_one_error_entry(self, did_lock):
        frame, lock = did_lock
        with _quiet(), FitLedger() as ledger:
            with pytest.raises(Exception):
                lock.fit(frame.drop(columns="outcome"), treatment="treated", post="post")
        (entry,) = ledger.entries
        assert entry["status"] == "error"

    def test_no_ledger_no_change(self, did_lock):
        frame, lock = did_lock
        with _quiet():
            reconciliation = lock.fit(frame, treatment="treated", post="post")
        assert reconciliation.status in ("match", "deviates")


# ---------------------------------------------------------------------------
# Errors and recorder failures
# ---------------------------------------------------------------------------


class TestErrorPath:
    def test_interrupted_fit_is_recorded_and_reraised(self, two_period):
        class Interrupted(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                raise KeyboardInterrupt

        with FitLedger() as ledger:
            with pytest.raises(KeyboardInterrupt):
                Interrupted().fit(two_period, **DID)
        (entry,) = ledger.entries
        assert entry["status"] == "error" and entry["error"].startswith("KeyboardInterrupt")

    def test_summary_counts_recorder_errors_that_left_no_entry(self, two_period, monkeypatch):
        def failing_append(self, entry, links):
            raise ValueError("cannot finalize")

        with _quiet(), FitLedger() as ledger:
            monkeypatch.setattr(FitLedger, "_append", failing_append)
            dd.DifferenceInDifferences().fit(two_period, **DID)
            monkeypatch.undo()
        assert len(ledger) == 0
        assert "recorder errors:   1" in ledger.summary()
        loaded = FitLedger.from_json(ledger.to_json())
        assert "recorder errors:   1" in loaded.summary()
        assert loaded.verify() is None
        tampered = json.loads(ledger.to_json())
        tampered["header"]["recorder_errors"] = 0
        assert FitLedger.from_json(json.dumps(tampered)).verify() is not None

    def test_failed_fit_recorded_and_same_exception_reraised(self, two_period):
        seen = {}

        class Failing(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                seen["exc"] = KeyError("boom")
                raise seen["exc"]

        with FitLedger() as ledger:
            with pytest.raises(KeyError) as info:
                Failing().fit(two_period, **DID)
        assert info.value is seen["exc"]
        (entry,) = ledger.entries
        assert entry["status"] == "error" and "KeyError" in entry["error"]

    def test_missing_argument_raises_the_estimators_own_error(self, two_period):
        with pytest.raises(TypeError) as plain:
            dd.DifferenceInDifferences().fit()
        with FitLedger() as ledger:
            with pytest.raises(TypeError) as recorded:
                dd.DifferenceInDifferences().fit()
        assert str(recorded.value) == str(plain.value)
        assert ledger.entries[0]["arguments"] == {"<unbound>": True}
        assert ledger.entries[0]["status"] == "error"


class TestRecorderFailures:
    def test_awkward_frame_fits_and_fingerprints(self, two_period):
        frame = two_period.copy()
        frame["lists"] = [[i] for i in range(len(frame))]
        frame[7] = 1.0
        frame.insert(0, "dup", 0)
        frame.insert(1, "dup", 1, allow_duplicates=True)
        plain = dd.DifferenceInDifferences().fit(frame, **DID)
        with FitLedger() as ledger:
            recorded = dd.DifferenceInDifferences().fit(frame, **DID)
        assert recorded.att == plain.att
        entry = ledger.entries[0]
        assert "recorder_error" not in entry
        assert len(entry["arguments"]["data"]["$frame"]["fingerprint"]) == 64

    def test_recorder_exception_does_not_touch_the_fit(self, two_period, monkeypatch):
        def broken(result):
            raise RuntimeError("recorder bug")

        monkeypatch.setattr(fit_ledger, "_result_record", broken)
        with FitLedger() as ledger:
            with pytest.warns(UserWarning, match="could not record"):
                result = dd.DifferenceInDifferences().fit(two_period, **DID)
                dd.DifferenceInDifferences().fit(two_period, **DID)
        assert np.isfinite(result.att)
        assert all("recorder bug" in e["recorder_error"] for e in ledger.entries)

    def test_warnings_as_errors_never_replace_the_outcome(self, two_period, monkeypatch):
        def broken(result):
            raise RuntimeError("recorder bug")

        monkeypatch.setattr(fit_ledger, "_result_record", broken)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("ignore", message="FitLedger is open")
            with FitLedger() as ledger:
                result = dd.DifferenceInDifferences().fit(two_period, **DID)
                with pytest.raises(TypeError):
                    dd.DifferenceInDifferences().fit()
        assert np.isfinite(result.att)
        assert len(ledger) == 2

    def test_exec_without_module_name_is_user_code(self, two_period):
        namespace = {"dd": dd, "df": two_period, "kw": DID}
        with FitLedger() as ledger:
            exec("r = dd.DifferenceInDifferences().fit(df, **kw)", namespace)
        assert len(ledger) == 1


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------


class TestFingerprint:
    def frame(self):
        return pd.DataFrame(
            {"a": [1, 2, 3, 4], "b": [0.5, 0.25, np.nan, 1.0], "c": ["x", "y", "z", "w"]}
        )

    def test_row_and_column_order_invariant(self):
        frame = self.frame()
        assert _fingerprint(frame) == _fingerprint(frame.iloc[::-1])
        assert _fingerprint(frame) == _fingerprint(frame[["c", "a", "b"]])

    def test_detects_changes(self):
        frame = self.frame()
        base = _fingerprint(frame)
        assert _fingerprint(frame.iloc[1:]) != base
        edited = frame.copy()
        edited.loc[0, "b"] = 0.75
        assert _fingerprint(edited) != base

    @pytest.mark.parametrize("dtype", [object, "string"])
    def test_string_edit_changes_the_fingerprint(self, dtype):
        """pandas < 3 hashing stops at NUL bytes when it groups strings."""
        frame = pd.DataFrame({"s": pd.Series(["x", "y\x00a", "z", "w"], dtype=dtype)})
        base = _fingerprint(frame)
        for row, value in ((2, "edited"), (1, "y\x00b")):
            edited = frame.copy()
            edited.loc[row, "s"] = value
            assert _fingerprint(edited) != base
        assert _fingerprint(frame.iloc[::-1]) == base

    def test_int_and_string_object_cells_differ(self):
        ints = pd.DataFrame({"o": pd.Series([1, 2], dtype=object)})
        strs = pd.DataFrame({"o": pd.Series(["1", 2], dtype=object)})
        assert _fingerprint(ints) != _fingerprint(strs)

    def test_duplicate_labelled_columns_keep_their_identity(self):
        def frame(values):
            out = pd.DataFrame(values, columns=["d", "d"])
            out.insert(0, "row", range(len(out)))
            return out

        first = frame([[0, 1], [1, 0], [0, 1], [1, 0]])
        second = frame([[0, 1], [0, 1], [1, 0], [1, 0]])
        assert _fingerprint(first) != _fingerprint(second)
        # Reordering columns that share a label is a change; distinct labels are not.
        assert _fingerprint(first) != _fingerprint(first.iloc[:, [0, 2, 1]])
        assert _fingerprint(first) == _fingerprint(first.iloc[:, [1, 2, 0]])

    def test_series_argument_is_recorded_by_position(self):
        weights = pd.Series([1.0, 0.0])
        record = fit_ledger._argument_record(weights, None)
        assert record == fit_ledger._argument_record(pd.Series([1.0, 0.0]), None)
        assert record != fit_ledger._argument_record(
            weights.iloc[::-1].reset_index(drop=True), None
        )
        # Same values, same order, different index labels.
        assert record != fit_ledger._argument_record(pd.Series([1.0, 0.0], index=[5, 6]), None)

    def test_category_order_is_part_of_the_fingerprint(self):
        def frame(categories):
            time = pd.Categorical(["a", "b", "c", "a"], categories=categories, ordered=True)
            return pd.DataFrame({"t": time, "y": [1.0, 2.0, 3.0, 4.0]})

        first, second = frame(["a", "b", "c"]), frame(["b", "a", "c"])
        assert _fingerprint(first) != _fingerprint(second)
        # Row and column order stay irrelevant.
        assert _fingerprint(first) == _fingerprint(first.iloc[::-1][["y", "t"]])
        unordered = first.astype({"t": pd.CategoricalDtype(["a", "b", "c"], ordered=False)})
        assert _fingerprint(first) != _fingerprint(unordered)

    def test_duplicate_labels_with_different_dtypes_keep_position(self):
        frame = pd.DataFrame({"a": [1, 2, 3], "b": [0.5, 1.5, 2.5]})
        frame.columns = ["d", "d"]
        assert _fingerprint(frame) != _fingerprint(frame.iloc[:, [1, 0]])


# ---------------------------------------------------------------------------
# Chain, JSON and round trips
# ---------------------------------------------------------------------------


def _ledger_with(n, two_period):
    with FitLedger() as ledger:
        for _ in range(n):
            dd.DifferenceInDifferences().fit(two_period, **DID)
    return ledger


def _reload(payload):
    return FitLedger.from_json(json.dumps(payload))


class TestChain:
    def test_fresh_and_round_trip_verify(self, two_period):
        ledger = _ledger_with(3, two_period)
        assert ledger.verify() is None
        loaded = FitLedger.from_json(ledger.to_json())
        assert loaded.verify() is None
        assert loaded.entries == ledger.entries

    def test_non_finite_header_number_is_reported_not_raised(self, two_period):
        payload = _ledger_with(1, two_period).to_dict()
        text = json.dumps(payload).replace(
            json.dumps(payload["header"]["pandas_version"]), "1e309", 1
        )
        reason = FitLedger.from_json(text).verify()
        assert reason == "header holds a value that is not JSON data"

    @pytest.mark.parametrize("where", ["header", "entry"])
    def test_repeated_keys_are_rejected(self, two_period, where):
        text = _ledger_with(1, two_period).to_json()
        if where == "header":
            target = '"n_entries": 1'
            doubled = '"n_entries": 1, "n_entries": 2'
        else:
            target = '"status": "ok"'
            doubled = '"status": "error", "status": "ok"'
        assert text.count(target) == 1
        with pytest.raises(ValueError, match="appears twice"):
            FitLedger.from_json(text.replace(target, doubled))

    def test_dict_argument_shaped_like_a_frame_record(self, two_period):
        """A user dict never reads as a recorded DataFrame, before or after JSON."""
        with _quiet(), FitLedger() as ledger:
            dd.DifferenceInDifferences().fit(two_period, **DID)
            for fake in ({"data": "unexpected"}, {"$frame": {"fingerprint": "x"}}):
                with pytest.raises((TypeError, ValueError, AttributeError, KeyError)):
                    dd.DifferenceInDifferences().fit(fake, **DID)
        for reader in (ledger, FitLedger.from_json(ledger.to_json())):
            assert "distinct datasets: 1" in reader.summary()
            frame = reader.to_dataframe()
            assert frame["data_fingerprint"].notna().tolist() == [True, False, False]
            assert reader.verify() is None

    def test_unrecordable_argument_is_a_recorder_error(self, two_period):
        """A generator argument cannot be recorded: the gap is reported, not silent."""

        class Takes(dd.DifferenceInDifferences):
            def fit(self, data, extra=None, **kwargs):
                list(extra or ())
                return super().fit(data, **kwargs)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with FitLedger() as ledger:
                for name in ("x1", "x2"):
                    Takes().fit(two_period, extra=(c for c in [name]), **DID)
                Takes().fit(two_period, extra=["x1"], **DID)
        gap, again, listed = ledger.entries
        assert gap["arguments"]["extra"] == ["<not recordable>", "generator"]
        assert "arguments.extra (generator) could not be recorded" in gap["recorder_error"]
        assert "recorder_error" in again and "recorder_error" not in listed
        assert listed["arguments"]["extra"] == ["x1"]
        assert "recorder errors:   2" in ledger.summary()
        reloaded = FitLedger.from_json(ledger.to_json())
        assert "recorder errors:   2" in reloaded.summary() and reloaded.verify() is None
        assert sum("could not record part of a fit" in str(w.message) for w in caught) == 1

    def test_list_shaped_like_the_gap_marker_is_not_a_gap(self, two_period):
        class Takes(dd.DifferenceInDifferences):
            def fit(self, data, extra=None, **kwargs):
                return super().fit(data, **kwargs)

        with _quiet(), FitLedger() as ledger:
            Takes().fit(two_period, extra=["<not recordable>", "generator"], **DID)
        (entry,) = ledger.entries
        assert entry["arguments"]["extra"] == ["<not recordable>", "generator"]
        assert "recorder_error" not in entry

    def test_empty_ledger_verifies(self):
        with FitLedger() as ledger:
            pass
        assert ledger.verify() is None
        assert FitLedger.from_json(ledger.to_json()).verify() is None

    def test_edit_delete_reorder_truncate_header(self, two_period):
        payload = _ledger_with(3, two_period).to_dict()

        edited = json.loads(json.dumps(payload))
        edited["entries"][1]["result"]["att"] = 99.0
        assert "entry 1" in _reload(edited).verify()

        deleted = json.loads(json.dumps(payload))
        del deleted["entries"][1]
        assert _reload(deleted).verify() is not None

        reordered = json.loads(json.dumps(payload))
        reordered["entries"][0], reordered["entries"][1] = (
            reordered["entries"][1],
            reordered["entries"][0],
        )
        assert _reload(reordered).verify() is not None

        truncated = json.loads(json.dumps(payload))
        truncated["entries"] = truncated["entries"][:2]
        assert "count mismatch" in _reload(truncated).verify()

        truncated_and_recounted = json.loads(json.dumps(payload))
        truncated_and_recounted["entries"] = truncated_and_recounted["entries"][:2]
        truncated_and_recounted["header"]["n_entries"] = 2
        assert _reload(truncated_and_recounted).verify() is not None

        header = json.loads(json.dumps(payload))
        header["header"]["pandas_version"] = "0.0"
        assert "header" in _reload(header).verify()

    def test_malformed_exports_refused(self):
        with FitLedger() as ledger:
            pass
        payload = ledger.to_dict()
        for bad_entries in ({}, ""):
            broken = dict(payload, entries=bad_entries)
            with pytest.raises(ValueError, match="array"):
                _reload(broken)
        with pytest.raises(ValueError, match="object"):
            _reload(dict(payload, header="x"))

    def test_wrong_major_schema_refused(self, two_period):
        payload = _ledger_with(1, two_period).to_dict()
        payload["header"]["schema_version"] = "2.0"
        with pytest.raises(ValueError, match="schema version"):
            _reload(payload)

    def test_nan_inference_and_inf_params_round_trip(self, two_period):
        class NaNInference(dd.CallawaySantAnna):
            def fit(self, data, **kwargs):
                result = dd.DifferenceInDifferences().fit(data, **DID)
                nan = float("nan")
                return dataclasses.replace(
                    result, se=nan, t_stat=nan, p_value=nan, conf_int=(nan, nan)
                )

        with FitLedger() as ledger:
            NaNInference(epv_threshold=np.inf).fit(two_period)
        loaded = FitLedger.from_json(ledger.to_json())
        assert loaded.verify() is None
        row = loaded.to_dataframe().iloc[0]
        for column in ("se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"):
            assert np.isnan(row[column]), column
        params = _from_json(loaded.entries[0]["params"])
        assert params["epv_threshold"] == np.inf

    def test_strings_named_nan_stay_strings(self):
        value = {"col": "nan", "$float": "nan", "x": float("nan")}
        encoded = _to_json(value)
        json.dumps(encoded, allow_nan=False)
        decoded = _from_json(encoded)
        assert decoded["col"] == "nan"
        assert decoded["$float"] == "nan"
        assert np.isnan(decoded["x"])

    def test_entries_are_copies(self, two_period):
        ledger = _ledger_with(1, two_period)
        ledger.entries[0]["status"] = "tampered"
        assert ledger.entries[0]["status"] == "ok"
        assert ledger.verify() is None


# ---------------------------------------------------------------------------
# Context, threads and concurrency
# ---------------------------------------------------------------------------


class TestContext:
    def test_nesting_and_reentry_raise(self):
        with FitLedger():
            with pytest.raises(RuntimeError, match="do not nest"):
                with FitLedger():
                    pass
        ledger = FitLedger()
        with ledger:
            pass
        with pytest.raises(RuntimeError, match="already been entered"):
            with ledger:
                pass
        with pytest.raises(RuntimeError, match="read-only"):
            with FitLedger.from_json(ledger.to_json()):
                pass

    def test_copied_context_records_fresh_context_does_not(self, two_period):
        fit = lambda: dd.DifferenceInDifferences().fit(two_period, **DID)  # noqa: E731
        with FitLedger() as ledger:
            contextvars.copy_context().run(fit)
            contextvars.Context().run(fit)
        assert len(ledger) == 1

    def test_new_ledger_in_context_copied_from_a_closed_one(self, two_period):
        with FitLedger():
            copied = contextvars.copy_context()

        def inside():
            with FitLedger() as fresh:
                dd.DifferenceInDifferences().fit(two_period, **DID)
            return fresh

        assert len(copied.run(inside)) == 1

    def test_fit_after_exit_not_recorded(self, two_period):
        with FitLedger() as ledger:
            pass
        dd.DifferenceInDifferences().fit(two_period, **DID)
        assert len(ledger) == 0

    def test_asyncio_task_inherits(self, two_period):
        async def run_inside():
            with FitLedger() as ledger:
                await asyncio.ensure_future(_fit_async(two_period))
            return ledger

        assert len(asyncio.run(run_inside())) == 1

    def test_threads_with_copied_context_share_one_chain(self, two_period):
        with FitLedger() as ledger:
            threads = []
            for _ in range(6):
                ctx = contextvars.copy_context()
                fit = lambda: dd.DifferenceInDifferences().fit(two_period, **DID)  # noqa: E731
                threads.append(threading.Thread(target=ctx.run, args=(fit,)))
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        assert len(ledger) == 6
        assert sorted(e["seq"] for e in ledger.entries) == list(range(6))
        assert ledger.verify() is None

    def test_overlapping_ledgers_keep_wrappers_until_last_exit(self, two_period):
        first = FitLedger()
        second_done = threading.Event()
        first_exited = threading.Event()
        counts = {}

        def other():
            with FitLedger() as second:
                first_exited.wait(timeout=10)
                dd.DifferenceInDifferences().fit(two_period, **DID)
            counts["second"] = len(second)
            second_done.set()

        with first:
            thread = threading.Thread(target=contextvars.Context().run, args=(other,))
            thread.start()
        first_exited.set()
        second_done.wait(timeout=30)
        thread.join()
        assert counts["second"] == 1
        assert not _wrapped(dd.DifferenceInDifferences)

    def test_in_flight_fit_after_close_not_appended(self, two_period):
        started = threading.Event()
        release = threading.Event()

        class Slow(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                started.set()
                release.wait(timeout=10)
                return super().fit(data, **kwargs)

        with FitLedger() as ledger:
            ctx = contextvars.copy_context()
            thread = threading.Thread(target=ctx.run, args=(lambda: Slow().fit(two_period, **DID),))
            thread.start()
            started.wait(timeout=10)
        release.set()
        thread.join()
        assert len(ledger) == 0
        assert ledger.verify() is None


async def _fit_async(two_period):
    return dd.DifferenceInDifferences().fit(two_period, **DID)


# ---------------------------------------------------------------------------
# No I/O, transparency, install edge cases, provenance
# ---------------------------------------------------------------------------


class TestNoIO:
    def test_recording_and_export_touch_no_files_or_sockets(self, two_period, monkeypatch):
        calls = {"open": 0, "socket": 0}

        def no_open(*args, **kwargs):
            calls["open"] += 1
            raise AssertionError("file I/O")

        class NoSocket:
            def __init__(self, *args, **kwargs):
                calls["socket"] += 1
                raise AssertionError("network")

        with FitLedger() as ledger:
            monkeypatch.setattr(builtins, "open", no_open)
            monkeypatch.setattr(io, "open", no_open)
            monkeypatch.setattr(socket, "socket", NoSocket)
            dd.DifferenceInDifferences().fit(two_period, **DID)
            text = ledger.to_json()
            status = FitLedger.from_json(text).verify()
            monkeypatch.undo()
        assert calls == {"open": 0, "socket": 0}
        assert status is None
        assert all("recorder_error" not in e for e in ledger.entries)

    _AUDITED_FIRST_OPEN = """
import sys, linecache, warnings
import diff_diff as dd

data = dd.generate_did_data(n_units=40, n_periods=4, seed=1)
kwargs = dict(outcome="outcome", treatment="treated", post="post")

def cycle():
    with dd.FitLedger() as ledger:  # a first open: the notice is shown
        dd.DifferenceInDifferences().fit(data, **kwargs)
    return dd.FitLedger.from_json(ledger.to_json()).verify()

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cycle()  # warm the imports a fit needs
linecache.clearcache()
events = []
recording = [False]

def hook(event, args):
    if recording[0] and (event == "open" or event.startswith("socket.")):
        events.append((event, str(args[0]) if args else ""))

sys.addaudithook(hook)
recording[0] = True
status = cycle()  # default warning filters: the notice is displayed
recording[0] = False
assert status is None, status
sockets = [e for e in events if e[0].startswith("socket.")]
opened = {path for event, path in events if event == "open"}
assert not sockets, sockets
assert opened <= {__file__}, opened  # only Python reading this script's line
print("ok")
"""

    def test_first_open_with_the_notice_shown_opens_only_the_callers_source(self, tmp_path):
        """With default warnings, the only file touched is the caller's own script.

        Covers a direct ``with`` statement; a ledger entered through another
        frame (``contextlib.ExitStack``) has the notice, and the read, there.
        """
        script = tmp_path / "first_open.py"
        script.write_text(self._AUDITED_FIRST_OPEN)
        done = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, timeout=300
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert done.stdout.strip().endswith("ok")
        assert "FitLedger is open" in done.stderr  # the notice was displayed


class TestTransparency:
    def test_signature_and_docstring_while_installed(self):
        original = dd.CallawaySantAnna.__dict__["fit"]
        with FitLedger():
            wrapped = dd.CallawaySantAnna.fit
            assert inspect.signature(wrapped) == inspect.signature(original)
            assert wrapped.__doc__ == original.__doc__

    def test_classmethod_fit_left_alone(self):
        class Odd(BaseEstimator):
            def __init__(self, a=1):
                self.a = a

            @classmethod
            def fit(cls, value):
                return value * 2

        with FitLedger() as ledger:
            assert Odd.fit(3) == 6
        assert len(ledger) == 0

    def test_failed_install_patches_nothing(self, monkeypatch):
        real = fit_ledger._make_wrapper
        calls = {"n": 0}

        def fails_on_third(original):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("cannot patch")
            return real(original)

        monkeypatch.setattr(fit_ledger, "_make_wrapper", fails_on_third)
        with pytest.raises(RuntimeError, match="cannot patch"):
            with FitLedger():
                pass
        for cls in fit_ledger._all_subclasses(BaseEstimator):
            if "fit" in cls.__dict__:
                assert not _wrapped(cls), cls.__name__
        assert fit_ledger._INSTALL_COUNT == 0
        assert fit_ledger._ACTIVE.get() is None

    def test_subclass_defined_inside_the_block_is_recorded(self, two_period):
        with FitLedger() as ledger:

            class Inner(dd.DifferenceInDifferences):
                def fit(self, data, **kwargs):
                    return super().fit(data, **kwargs)

            Inner().fit(two_period, **DID)
        assert [e["class_name"] for e in ledger.entries] == ["Inner"]
        assert not _wrapped(Inner)

    def test_subclass_defined_during_installation_is_recorded(self, two_period, monkeypatch):
        """A class defined on another thread after the scan's snapshot is wrapped."""
        real_scan = fit_ledger._all_subclasses
        defined: dict = {}
        in_body = threading.Event()

        def define():
            class Late(dd.DifferenceInDifferences):
                in_body.set()

                def fit(self, data, **kwargs):
                    return super().fit(data, **kwargs)

            defined["cls"] = Late

        def scan_then_define(root):
            snapshot = real_scan(root)
            if not defined:
                worker = threading.Thread(target=define)
                worker.start()
                assert in_body.wait(timeout=10)
                worker.join(timeout=0.5)  # it now waits in the hook, or is done
                defined.setdefault("worker", worker)
            return snapshot

        monkeypatch.setattr(fit_ledger, "_all_subclasses", scan_then_define)
        with _quiet(), FitLedger() as ledger:
            defined["worker"].join(timeout=10)
            late = defined["cls"]
            assert _wrapped(late)
            late().fit(two_period, **DID)
        assert [e["class_name"] for e in ledger.entries] == ["Late"]
        assert not _wrapped(late)

    def test_user_fit_decorated_with_wraps_survives_close(self, two_period):
        """functools.wraps(Parent.fit) copies attributes; the override must stay.

        The class is defined in the first ledger and reused in the second, so
        both the first wrapping (subclass hook) and a later reinstallation are
        restored to the user's function.
        """
        base = dd.DifferenceInDifferences().fit(two_period, **DID)
        doubled = None
        for _ in range(2):
            with FitLedger() as ledger:
                if doubled is None:

                    class Doubled(dd.DifferenceInDifferences):
                        @functools.wraps(dd.DifferenceInDifferences.fit)
                        def fit(self, data, **kwargs):
                            data = data.assign(outcome=2 * data["outcome"])
                            return dd.DifferenceInDifferences.fit(self, data, **kwargs)

                    doubled = Doubled
                assert _wrapped(doubled)
                user_fit = fit_ledger._WRAPPERS[doubled.__dict__["fit"]]()
                with _quiet():
                    inside = doubled().fit(two_period, **DID)
            assert [e["class_name"] for e in ledger.entries] == ["Doubled"]
            assert doubled.__dict__["fit"] is user_fit
            after = doubled().fit(two_period, **DID)
            assert after.att == pytest.approx(2 * base.att)
            assert after.se == pytest.approx(2 * base.se)
            assert inside.att == pytest.approx(after.att)

    def test_transient_class_holding_a_wrapper_is_collected(self, two_period):
        """The wrapper registry never keeps a class alive after close."""
        import gc

        def replace_fit(cls):
            installed = cls.fit  # captures the recording wrapper

            def fit(self, *args, **kwargs):
                return installed(self, *args, **kwargs)

            cls.fit = fit
            return cls

        refs = []
        with FitLedger():
            for _ in range(5):

                @replace_fit
                class Transient(dd.DifferenceInDifferences):
                    def fit(self, data, **kwargs):
                        return super().fit(data, **kwargs)

                refs.append(weakref.ref(Transient))
            del Transient
        gc.collect()
        assert [ref() for ref in refs] == [None] * 5

    @pytest.mark.skipif(sys.version_info < (3, 10), reason="dataclass slots needs 3.10")
    def test_slotted_dataclass_subclass_is_restored(self, two_period):
        """@dataclass(slots=True) rebuilds the class with the wrapper copied in."""
        with FitLedger() as ledger:

            @dataclasses.dataclass(slots=True, init=False)
            class SlotDiD(dd.DifferenceInDifferences):
                def fit(self, data, **kwargs):
                    return dd.DifferenceInDifferences.fit(self, data, **kwargs)

            SlotDiD().fit(two_period, **DID)
        assert [e["class_name"] for e in ledger.entries] == ["SlotDiD"]
        assert not _wrapped(SlotDiD)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="A fit method saved")
            SlotDiD().fit(two_period, **DID)  # a fresh lookup calls the original

    def test_replacement_made_while_open_survives_exit(self):
        cls = dd.DifferenceInDifferences
        original = cls.__dict__["fit"]
        replacement = lambda self, *a, **k: "replaced"  # noqa: E731
        try:
            with FitLedger():
                cls.fit = replacement
            assert cls.__dict__["fit"] is replacement
        finally:
            cls.fit = original
        assert not _wrapped(cls)


class TestWarningAttribution:
    """Pins the documented effect of the wrapper on warning attribution.

    While any ledger is open, a warning raised inside ``fit`` with
    ``stacklevel=2`` is attributed to ``fit_ledger.py`` (in every context);
    before and after, to the caller. A move to a zero-frame hook is tracked
    in TODO.md; this test changes with it.
    """

    class Warns(dd.DifferenceInDifferences):
        def fit(self, *args, **kwargs):
            warnings.warn("attribution probe", UserWarning, stacklevel=2)
            return "fitted"

    def caller_file(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.Warns().fit()
        return caught[0].filename

    def module_scoped_error_raises(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=UserWarning, module=__name__)
            try:
                self.Warns().fit()
            except UserWarning:
                return True
            return False

    def test_opening_the_first_ledger_warns_once(self, two_period):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with FitLedger() as outer:
                other = contextvars.Context().run(lambda: FitLedger().__enter__())
                other.__exit__(None, None, None)  # closed from outer's context
                dd.DifferenceInDifferences().fit(two_period, **DID)
        # Closing the other ledger here left the outer one recording.
        assert [e["class_name"] for e in outer.entries] == ["DifferenceInDifferences"]
        assert outer.verify() is None
        notices = [w for w in caught if "FitLedger is open" in str(w.message)]
        assert len(notices) == 1
        assert notices[0].filename == __file__
        assert "module" in str(notices[0].message)

    def test_error_filter_on_the_notice_leaves_nothing_installed(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="FitLedger is open")
            ledger = FitLedger()
            with pytest.raises(UserWarning, match="FitLedger is open"):
                ledger.__enter__()
        assert fit_ledger._INSTALL_COUNT == 0
        assert not _wrapped(dd.DifferenceInDifferences)
        assert fit_ledger._ACTIVE.get() is None

    def test_notice_tracks_the_install_transition_across_threads(self):
        first_open = threading.Event()
        release = threading.Event()

        def hold():
            with FitLedger():
                first_open.set()
                release.wait(timeout=10)

        def notices(action):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                action()
            return sum("FitLedger is open" in str(w.message) for w in caught)

        holder = threading.Thread(target=contextvars.Context().run, args=(hold,))
        holder.start()
        first_open.wait(timeout=10)

        def open_while_installed():
            with FitLedger():
                pass

        # Wrappers already installed by the other thread: no second notice.
        assert notices(open_while_installed) == 0
        release.set()
        holder.join()
        assert fit_ledger._INSTALL_COUNT == 0
        # The next zero-to-one transition notices again, and an "error" filter
        # on it leaves nothing installed and the ledger reusable.
        ledger = FitLedger()
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="FitLedger is open")
            with pytest.raises(UserWarning):
                ledger.__enter__()
        assert fit_ledger._INSTALL_COUNT == 0 and not _wrapped(dd.DifferenceInDifferences)
        assert fit_ledger._ACTIVE.get() is None

        def reopen():
            with ledger:
                pass

        assert notices(reopen) == 1

    def test_close_between_entry_and_install_still_notices(self, staggered, monkeypatch):
        """Pause a second open just before installation, close the first, resume."""
        rcs = staggered.copy()
        rcs["unit"] = np.arange(len(rcs))
        real_install = fit_ledger._install
        paused = threading.Event()
        resume = threading.Event()

        def paused_install():
            if threading.current_thread().name == "second-opener":
                paused.set()
                resume.wait(timeout=10)
            real_install()

        monkeypatch.setattr(fit_ledger, "_install", paused_install)
        outcome = {}

        def second():
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="FitLedger is open")
                try:
                    with FitLedger():
                        outcome["opened"] = True
                except UserWarning:
                    outcome["raised"] = True

        first = FitLedger()
        first.__enter__()
        thread = threading.Thread(
            target=contextvars.Context().run, args=(second,), name="second-opener"
        )
        thread.start()
        assert paused.wait(timeout=10)
        first.__exit__(None, None, None)  # the last close: count back to zero
        resume.set()
        thread.join(timeout=10)
        assert outcome == {"raised": True}
        assert fit_ledger._INSTALL_COUNT == 0 and not _wrapped(dd.DifferenceInDifferences)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.filterwarnings("error", message="panel=False", module=__name__)
            with pytest.raises(UserWarning, match="panel=False"):
                dd.CallawaySantAnna(panel=False).fit(rcs, **STAG)

    def test_other_thread_cannot_open_while_notice_is_raised_as_error(self, staggered, monkeypatch):
        """An open from another thread during an erroring notice installs nothing."""
        rcs = staggered.copy()
        rcs["unit"] = np.arange(len(rcs))
        paused, resume = threading.Event(), threading.Event()

        def erroring_warn(message, category=UserWarning, *args, **kwargs):
            # Stand-in for an "error" filter that is slow to evaluate.
            paused.set()
            resume.wait(timeout=10)
            raise category(message)

        monkeypatch.setattr(
            fit_ledger, "warnings", types.SimpleNamespace(warn_explicit=erroring_warn)
        )
        outcome = {}

        def first():
            try:
                FitLedger().__enter__()
                outcome["first"] = "opened"
            except UserWarning:
                outcome["first"] = "raised"

        thread = threading.Thread(target=contextvars.Context().run, args=(first,))
        thread.start()
        assert paused.wait(timeout=10)
        with pytest.raises(RuntimeError, match="still delivering its opening notice"):
            with FitLedger():
                pass
        assert fit_ledger._INSTALL_COUNT == 0 and not _wrapped(dd.DifferenceInDifferences)
        resume.set()
        thread.join(timeout=10)
        assert outcome == {"first": "raised"}
        assert fit_ledger._INSTALL_COUNT == 0 and fit_ledger._NOTICE_OWNER is None
        assert not _wrapped(dd.CallawaySantAnna)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.filterwarnings("error", message="panel=False", module=__name__)
            with pytest.raises(UserWarning, match="panel=False"):
                dd.CallawaySantAnna(panel=False).fit(rcs, **STAG)

    def test_nothing_wrapped_while_a_failing_notice_is_in_flight(self, staggered, monkeypatch):
        """Opens from the notice's own handler are refused; fits elsewhere stay unwrapped."""
        rcs = staggered.copy()
        rcs["unit"] = np.arange(len(rcs))
        paused, resume = threading.Event(), threading.Event()
        seen = {}

        def stopped_by_module_filter():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                warnings.filterwarnings("error", message="panel=False", module=__name__)
                try:
                    dd.CallawaySantAnna(panel=False).fit(rcs, **STAG)
                except UserWarning:
                    return True
                return False

        def handler_then_fail(message, category=UserWarning, *args, **kwargs):
            # Stand-in for a warning handler that tries to open a ledger (also
            # one kept open past the handler), pauses, then raises before the
            # notice is delivered.
            stack = contextlib.ExitStack()
            for key, opener in (
                ("inner", lambda: FitLedger().__enter__()),
                ("kept", lambda: stack.enter_context(FitLedger())),
            ):
                try:
                    opener()
                    seen[key] = "opened"
                except RuntimeError as exc:
                    seen[key] = str(exc)
            paused.set()
            resume.wait(timeout=10)
            raise RuntimeError("handler failed")

        monkeypatch.setattr(
            fit_ledger, "warnings", types.SimpleNamespace(warn_explicit=handler_then_fail)
        )

        def first():
            try:
                FitLedger().__enter__()
                seen["first"] = "opened"
            except RuntimeError as exc:
                seen["first"] = str(exc)

        thread = threading.Thread(target=contextvars.Context().run, args=(first,))
        thread.start()
        assert paused.wait(timeout=10)
        assert seen["inner"] == seen["kept"] == fit_ledger._NOTICE_IN_FLIGHT
        assert fit_ledger._INSTALL_COUNT == 0 and not _wrapped(dd.CallawaySantAnna)
        # A fit with no ledger, while the notice is in flight, is not wrapped.
        worker = {}
        other = threading.Thread(target=lambda: worker.update(stopped=stopped_by_module_filter()))
        other.start()
        other.join(timeout=60)
        assert worker == {"stopped": True}
        with pytest.raises(RuntimeError, match="still delivering its opening notice"):
            with FitLedger():
                pass
        resume.set()
        thread.join(timeout=10)
        assert seen["first"] == "handler failed"
        assert fit_ledger._INSTALL_COUNT == 0 and fit_ledger._NOTICE_OWNER is None
        assert not _wrapped(dd.CallawaySantAnna)
        assert stopped_by_module_filter()

    # Deadlock regressions run in a child process with a hard timeout, so a
    # regression fails the test instead of hanging the test runner.
    _SAME_THREAD_HANDLER = textwrap.dedent("""
        import warnings
        import diff_diff as dd
        from diff_diff import fit_ledger

        seen = {}

        def handler(message, category, filename, lineno, file=None, line=None):
            if "FitLedger is open" in str(message):
                try:
                    with dd.FitLedger():
                        seen["inner"] = "opened"
                except RuntimeError as exc:
                    seen["inner"] = str(exc)
                seen["wrapped"] = fit_ledger._INSTALL_COUNT

        warnings.simplefilter("always")
        warnings.showwarning = handler
        with dd.FitLedger():
            seen["outer"] = fit_ledger._INSTALL_COUNT
        assert seen == {
            "inner": fit_ledger._NOTICE_IN_FLIGHT, "wrapped": 0, "outer": 1
        }, seen
        assert fit_ledger._INSTALL_COUNT == 0
        print("ok")
        """)

    _LOCK_FREE_DURING_NOTICE = textwrap.dedent("""
        import threading, warnings
        import diff_diff as dd
        from diff_diff import fit_ledger

        # While the opening notice is being shown, another thread must be able
        # to take the install lock: no diff-diff lock is held while warnings
        # machinery (filters, showwarning, logging handlers) runs.
        seen = {}

        def probe():
            got = fit_ledger._INSTALL_LOCK.acquire(timeout=5)
            if got:
                fit_ledger._INSTALL_LOCK.release()
            seen["lock_free"] = got

        def handler(message, category, filename, lineno, file=None, line=None):
            if "FitLedger is open" in str(message):
                other = threading.Thread(target=probe)
                other.start()
                other.join()

        warnings.simplefilter("always")
        warnings.showwarning = handler
        with dd.FitLedger():
            pass
        assert seen == {"lock_free": True}, seen
        assert fit_ledger._INSTALL_COUNT == 0
        print("ok")
        """)

    _OTHER_THREAD_OPENS_DURING_NOTICE = textwrap.dedent("""
        import logging, threading, warnings
        import pandas as pd
        import diff_diff as dd
        from diff_diff import fit_ledger

        # One handler shared by py.warnings and an application logger. Thread
        # B logs; its emit holds the handler lock and opens a ledger (and fits)
        # once thread A, delivering the opening notice, is about to wait for
        # that same handler lock.
        notices, outcome = [], {}
        b_in_emit, a_reached = threading.Event(), threading.Event()
        data = pd.DataFrame({
            "y": [1.0, 2.0, 1.5, 3.5, 1.1, 2.1, 1.4, 3.6],
            "treated": [0, 0, 1, 1, 0, 0, 1, 1],
            "post": [0, 1, 0, 1, 0, 1, 0, 1],
        })

        class Shared(logging.Handler):
            def emit(self, record):
                if record.name == "py.warnings":
                    if "FitLedger is open" in record.getMessage():
                        notices.append(record)
                    return
                b_in_emit.set()
                outcome["a_reached"] = a_reached.wait(timeout=30)
                try:
                    with dd.FitLedger():
                        dd.DifferenceInDifferences().fit(
                            data, outcome="y", treatment="treated", post="post"
                        )
                    outcome["b"] = "opened"
                except RuntimeError as exc:
                    outcome["b"] = str(exc)

        class Forward(logging.Handler):
            # Runs in A's thread: tries a same-thread ledger (refused while
            # the notice is in flight), then forwards the notice to the shared
            # handler and waits for its lock.
            def emit(self, record):
                try:
                    with dd.FitLedger():
                        outcome["a_inner"] = "opened"
                except RuntimeError as exc:
                    outcome["a_inner"] = str(exc)
                a_reached.set()
                shared.handle(record)

        shared = Shared()
        logging.getLogger("py.warnings").addHandler(Forward())
        logging.getLogger("app").addHandler(shared)
        for name in ("py.warnings", "app"):
            logging.getLogger(name).propagate = False
        logging.getLogger("app").setLevel(logging.INFO)
        logging.captureWarnings(True)
        warnings.simplefilter("always")

        def opener():
            b_in_emit.wait(timeout=30)
            try:
                with dd.FitLedger():
                    outcome["a_count"] = fit_ledger._INSTALL_COUNT
            except BaseException as exc:
                outcome["a"] = repr(exc)

        a = threading.Thread(target=opener)
        b = threading.Thread(target=lambda: logging.getLogger("app").info("go"))
        a.start(); b.start(); a.join(); b.join()
        assert outcome["a_reached"], outcome
        assert outcome["b"] == fit_ledger._NOTICE_IN_FLIGHT, outcome
        assert outcome.get("a_inner") == fit_ledger._NOTICE_IN_FLIGHT, outcome
        assert outcome.get("a_count") == 1 and "a" not in outcome, outcome
        assert len(notices) == 1, len(notices)
        assert fit_ledger._INSTALL_COUNT == 0 and fit_ledger._NOTICE_OWNER is None
        assert not fit_ledger._is_wrapper(dd.CallawaySantAnna.__dict__["fit"])
        print("ok")
        """)

    _RETRY_AFTER_FAILED_DELIVERY = """
import sys, types
if {pure_python!r}:
    # Use the pure-Python warnings implementation (process-wide once registry).
    sys.modules["_warnings"] = None
    for name in ("warnings", "_py_warnings"):
        sys.modules.pop(name, None)
import warnings
assert isinstance(warnings.warn_explicit, types.FunctionType) == {pure_python!r}
import diff_diff as dd
from diff_diff import fit_ledger

ACTION, FAILS = {action!r}, 2
if ACTION is not None:
    warnings.simplefilter(ACTION)
received = []

def handler(message, category, filename, lineno, file=None, line=None):
    if "FitLedger is open" not in str(message):
        return
    wrapped = fit_ledger._is_wrapper(dd.CallawaySantAnna.__dict__["fit"])
    received.append((str(message), fit_ledger._INSTALL_COUNT, wrapped, filename == "<string>"))
    if len(received) <= FAILS:
        raise RuntimeError("handler failed")

warnings.showwarning = handler
outcomes = []
for attempt in range(FAILS + 1):
    try:
        with dd.FitLedger():  # the same line every time
            outcomes.append(fit_ledger._INSTALL_COUNT)
    except RuntimeError as exc:
        outcomes.append(str(exc))
assert outcomes == ["handler failed"] * FAILS + [1], outcomes
notice = (fit_ledger._ATTRIBUTION_WARNING, 0, False, True)
assert received == [notice] * (FAILS + 1), received
assert fit_ledger._INSTALL_COUNT == 0
assert not fit_ledger._is_wrapper(dd.CallawaySantAnna.__dict__["fit"])
print("ok")
"""

    @pytest.mark.parametrize("pure_python", [False, True])
    @pytest.mark.parametrize("action", [None, "default", "module", "once"])
    def test_failed_notice_is_delivered_again_on_retry(self, action, pure_python):
        """Handlers that raised do not leave the notice marked as shown."""
        script = self._RETRY_AFTER_FAILED_DELIVERY.format(action=action, pure_python=pure_python)
        done = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert done.stdout.strip().endswith("ok")

    def test_exact_message_error_filter_refuses_every_retry(self, staggered):
        """The notice text is stable, so an exact "error" filter keeps matching."""
        rcs = staggered.copy()
        rcs["unit"] = np.arange(len(rcs))
        exact = re.escape(fit_ledger._ATTRIBUTION_WARNING) + r"\Z"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.filterwarnings("error", message=exact, category=UserWarning)
            for _ in range(2):
                with pytest.raises(UserWarning, match="FitLedger is open"):
                    with FitLedger():  # the same line both times
                        pass
                assert fit_ledger._INSTALL_COUNT == 0
                assert not _wrapped(dd.CallawaySantAnna)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.filterwarnings("error", message="panel=False", module=__name__)
            with pytest.raises(UserWarning, match="panel=False"):
                dd.CallawaySantAnna(panel=False).fit(rcs, **STAG)

    @pytest.mark.parametrize(
        "script",
        ["_SAME_THREAD_HANDLER", "_LOCK_FREE_DURING_NOTICE", "_OTHER_THREAD_OPENS_DURING_NOTICE"],
    )
    def test_opening_notice_cannot_deadlock(self, script):
        done = subprocess.run(
            [sys.executable, "-c", getattr(self, script)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert done.stdout.strip().endswith("ok")

    def test_fit_saved_in_the_block_warns_when_called_after_close(self, staggered):
        """A retained wrapper keeps its frame after close; calling it says so."""
        rcs = staggered.copy()
        rcs["unit"] = np.arange(len(rcs))
        with FitLedger():
            saved = dd.CallawaySantAnna(panel=False).fit
        assert not _wrapped(dd.CallawaySantAnna)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.filterwarnings("error", message="panel=False", module=__name__)
            saved(rcs, **STAG)  # the module-scoped filter misses the wrapped warning
        stale = [w for w in caught if "saved while a FitLedger was open" in str(w.message)]
        assert len(stale) == 1 and stale[0].filename == __file__
        # Looking the method up again calls the original, and the filter applies.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.filterwarnings("error", message="panel=False", module=__name__)
            with pytest.raises(UserWarning, match="panel=False"):
                dd.CallawaySantAnna(panel=False).fit(rcs, **STAG)

    def test_fresh_lookup_while_the_last_close_restores_is_not_stale(self, two_period, monkeypatch):
        """Another thread calling a not-yet-restored class mid-close gets no notice."""
        seen = {}

        class PausingDict(dict):
            def items(self):
                pairs = list(super().items())
                pairs.sort(key=lambda pair: pair[0] is dd.DifferenceInDifferences)
                for index, pair in enumerate(pairs):
                    if index == len(pairs) - 1:  # DiD not restored yet
                        assert _wrapped(dd.DifferenceInDifferences)
                        worker = threading.Thread(target=fresh_call, daemon=True)
                        worker.start()
                        worker.join(timeout=60)
                        assert not worker.is_alive()
                    yield pair

        def fresh_call():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")  # recorded, never raised
                try:
                    seen["att"] = dd.DifferenceInDifferences().fit(two_period, **DID).att
                except Exception as exc:  # noqa: BLE001
                    seen["error"] = exc
            seen["stale"] = [w for w in caught if "saved while" in str(w.message)]

        monkeypatch.setattr(fit_ledger, "_INSTALLED", PausingDict())
        with _quiet(), FitLedger():
            pass
        assert "error" not in seen, seen.get("error")
        assert seen["stale"] == [] and np.isfinite(seen["att"])
        assert not _wrapped(dd.DifferenceInDifferences)

    @pytest.mark.skipif(sys.version_info < (3, 10), reason="matches dataclass slots")
    def test_class_rebuilt_after_close_drops_the_copied_wrapper(self, two_period):
        """@dataclass(slots=True) rebuilds after wrapping; a close can fall between."""
        with FitLedger():

            class Rebuilt(dd.DifferenceInDifferences):
                def fit(self, data, **kwargs):
                    return dd.DifferenceInDifferences.fit(self, data, **kwargs)

            assert _wrapped(Rebuilt)
            # dataclasses._add_slots copies the namespace (wrapper included)...
            namespace = {
                k: v for k, v in Rebuilt.__dict__.items() if k not in ("__dict__", "__weakref__")
            }
        # ...and builds the new class from it; here the last close falls between.
        Rebuilt = type(Rebuilt)(Rebuilt.__name__, Rebuilt.__bases__, namespace)
        assert not _wrapped(Rebuilt)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="A fit method saved")
            assert np.isfinite(Rebuilt().fit(two_period, **DID).att)

    def test_idle_hook_runs_no_code_of_an_ordinary_class(self):
        """After close, defining a subclass never hashes or compares its ``fit``."""
        calls = []

        class Descriptor:
            def __get__(self, instance, owner=None):
                return self

            def __hash__(self):
                calls.append("hash")
                return 0

            def __eq__(self, other):
                calls.append("eq")
                return False

        with FitLedger():
            pass
        assert _base_module._SUBCLASS_HOOK is not None

        class WithDescriptor(dd.DifferenceInDifferences):
            fit = Descriptor()

        class Plain(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                return super().fit(data, **kwargs)

        assert calls == []
        assert isinstance(WithDescriptor.__dict__["fit"], Descriptor)
        assert not _wrapped(Plain)

    def test_saved_fit_notice_never_stops_the_fit(self, two_period):
        with FitLedger():
            saved = dd.DifferenceInDifferences().fit
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            assert np.isfinite(saved(two_period, **DID).att)

    def test_real_repeated_cross_section_warning(self, staggered):
        rcs = staggered.copy()
        rcs["unit"] = np.arange(len(rcs))  # one row per observation

        def fit():
            dd.CallawaySantAnna(panel=False).fit(rcs, **STAG)

        def stopped_by_module_filter():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                warnings.filterwarnings(
                    "error", message="panel=False", category=UserWarning, module=__name__
                )
                try:
                    fit()
                except UserWarning:
                    return True
                return False

        assert stopped_by_module_filter()
        with FitLedger():
            assert not stopped_by_module_filter()
            assert not contextvars.Context().run(stopped_by_module_filter)
        assert stopped_by_module_filter()

    def test_before_during_and_after(self):
        assert self.caller_file() == __file__
        assert self.module_scoped_error_raises()
        with FitLedger():
            assert self.caller_file() == fit_ledger.__file__
            assert contextvars.Context().run(self.caller_file) == fit_ledger.__file__
            assert not self.module_scoped_error_raises()
        assert self.caller_file() == __file__
        assert self.module_scoped_error_raises()


class TestProvenance:
    def test_results_digest_covers_fields_outside_to_dict(self):
        """Two dCDH results that differ only in a placebo horizon digest differently."""
        df = dd.generate_reversible_did_data(n_groups=40, n_periods=6, seed=42)
        with _quiet():
            base = dd.ChaisemartinDHaultfoeuille(seed=1).fit(
                df, "outcome", "group", "period", "treatment", L_max=2
            )
        shifted = copy.deepcopy(base)
        horizon = sorted(shifted.placebo_event_study)[0]
        row = shifted.placebo_event_study[horizon]
        row["effect"] = row["effect"] + 8.0
        assert base.to_dict() == shifted.to_dict()  # to_dict() cannot tell them apart

        def digest(result):
            return fit_ledger._argument_record(result, FitLedger())["content_digest"]

        assert digest(base) != digest(shifted)
        assert digest(base) == digest(copy.deepcopy(base))

        with _quiet(), FitLedger() as ledger:
            dd.compute_honest_did(base, M=1.0)
            dd.compute_honest_did(shifted, M=1.0)
        first, second = (e["arguments"]["results"]["content_digest"] for e in ledger.entries)
        assert first != second

    def test_results_digest_covers_the_placebo_pretest_record(self):
        """Planned-power surfaces that differ only in their per-draw pretest record."""
        from diff_diff import design as design_module

        rows = ((-3, False), (-2, False), (-1, True), (0, False))
        provenance = ("CallawaySantAnnaResults", "universal", (-1,), "e0_first_treated")
        draws = np.random.default_rng(0).normal(size=(80, 3))

        def surface(se):
            records = [((rows, provenance), draw, np.full(3, se)) for draw in draws]
            built, checks, reason = design_module._placebo_event_study(
                dd.CallawaySantAnna(), records, 0.05
            )
            assert reason is None
            return built, checks["pretest_rejection_rate"]

        (first, rate_first), (other, rate_other) = surface(1.0), surface(1.3)
        assert rate_first != rate_other
        assert set(first._placebo_pretest) == {"labels", "abs_t"}
        # Identical surfaces except for the producer-built pretest record.
        second = copy.deepcopy(first)
        second._placebo_pretest = other._placebo_pretest
        with _quiet(), FitLedger() as ledger:
            for built in (first, second):
                dd.PreTrendsPower().fit(built, pre_periods=[-2])
                dd.compute_pretrends_power(built, pre_periods=[-2])
                dd.compute_mdv(built, pre_periods=[-2])
        digests = [e["arguments"]["results"]["content_digest"] for e in ledger.entries]
        assert len(ledger) == 6 and all(e["status"] == "ok" for e in ledger.entries)
        assert len(set(digests[:3])) == 1 and len(set(digests[3:])) == 1
        assert digests[0] != digests[3]

    def test_aggregates_of_different_fits_record_different_digests(self, staggered):
        other = staggered.copy()
        other["outcome"] = other["outcome"] + np.linspace(0, 1, len(other))
        with _quiet(), FitLedger() as ledger:
            for frame in (staggered, other):
                es = dd.CallawaySantAnna().fit(frame, **STAG).aggregate("event_study")
                dd.HonestDiD().fit(es)
        digests = [
            e["arguments"]["results"]["content_digest"]
            for e in ledger.entries
            if e["class_name"] == "HonestDiD"
        ]
        assert len(digests) == 2 and digests[0] != digests[1]


class TestReading:
    def test_dataframe_and_summary(self, two_period):
        ledger = _ledger_with(2, two_period)
        frame = ledger.to_dataframe()
        assert list(frame["seq"]) == [0, 1]
        assert frame["data_fingerprint"].nunique() == 1
        text = ledger.summary()
        assert "fits recorded:     2" in text and "intact" in text
        assert repr(ledger) == "FitLedger(2 entries, closed)"
