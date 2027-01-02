"""Tests for the opt-in fit ledger (``diff_diff.FitLedger``)."""

import asyncio
import builtins
import contextlib
import contextvars
import copy
import dataclasses
import functools
import gc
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
from legacy_surface import legacy_standin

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


def _monitored(cls):
    """True while ``cls``'s own ``fit`` is enrolled with ``sys.monitoring``."""
    function = cls.__dict__.get("fit")
    code = getattr(function, "__code__", None)
    return code is not None and fit_ledger._CODES.get(id(code)) is code


_HAS_MONITORING = sys.version_info >= (3, 12)
needs_monitoring = pytest.mark.skipif(
    not _HAS_MONITORING, reason="sys.monitoring needs Python 3.12 or later"
)


@pytest.fixture(params=["wrapper", "monitoring"])
def mechanism(request, monkeypatch):
    """Run the test once per recording mechanism (monitoring on 3.12+ only)."""
    if request.param == "monitoring" and not _HAS_MONITORING:
        pytest.skip("sys.monitoring needs Python 3.12 or later")
    monkeypatch.setattr(fit_ledger, "_PREFER_MONITORING", request.param == "monitoring")
    return request.param


@pytest.fixture
def wrapper_only(monkeypatch):
    """Force the wrapper mechanism (what Python 3.11 always uses)."""
    monkeypatch.setattr(fit_ledger, "_PREFER_MONITORING", False)


def _check_enrolled(mechanism, cls):
    """Under the monitoring param, ``cls`` must really be monitored (call inside
    the ledger block): a ``fit`` that closes over test locals falls back to the
    wrapper and would test the wrong mechanism without failing."""
    if mechanism == "monitoring":
        assert _monitored(cls), f"{cls.__qualname__}.fit is not monitored"


@pytest.fixture
def monitoring_only(monkeypatch):
    if not _HAS_MONITORING:
        pytest.skip("sys.monitoring needs Python 3.12 or later")
    monkeypatch.setattr(fit_ledger, "_PREFER_MONITORING", True)


class UserDiD(dd.DifferenceInDifferences):
    """A user subclass whose fit delegates to the library."""

    calls = 0

    def fit(self, data, **kwargs):
        UserDiD.calls += 1
        return super().fit(data, **kwargs)


class _WithHonest(UserDiD):
    """Runs ``compute_honest_did`` inside its fit; state lives on the class."""

    event_study = None
    runs: list = []

    def fit(self, data, **kwargs):
        result = super().fit(data, **kwargs)
        self.runs.append(dd.compute_honest_did(self.event_study))
        return result


class UserRegression(dd.LinearRegression):
    """A user subclass whose fit delegates to the library."""

    def fit(self, X, y, **kwargs):
        return super().fit(X, y, **kwargs)


# ---------------------------------------------------------------------------
# Off by default
# ---------------------------------------------------------------------------


class TestOffByDefault:
    pytestmark = pytest.mark.usefixtures("wrapper_only")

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
    pytestmark = pytest.mark.usefixtures("mechanism")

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
        assert {k: entry["result"][k] for k in ("vector", "n")} == {
            "vector": True,
            "n": len(res.att),
        }
        coefficients = _from_json(entry["result"]["coefficients"])
        assert coefficients["key"] == [int(e) for e in res.event_time]
        for name, column in (
            ("estimate", res.att),
            ("se", res.se),
            ("p_value", res.p_value),
            ("conf_int_lower", res.conf_int_lower),
            ("conf_int_upper", res.conf_int_upper),
        ):
            np.testing.assert_array_equal(np.array(coefficients[name], dtype=float), column)
        assert np.isnan(coefficients["se"][list(res.is_reference).index(True)])
        assert entry["arguments"]["post_periods"] == [int(p) for p in post]
        restored = FitLedger.from_json(ledger.to_json())
        assert restored.verify() is None
        assert restored.entries[0]["result"] == entry["result"]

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
        assert ledger.entries[1]["arguments"]["results"] == {"$from_entry": 0}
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


@pytest.mark.usefixtures("mechanism")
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
    table = event_only.event_study
    assert {k: first[k] for k in ("vector", "n")} == {"vector": True, "n": len(table)}
    coefficients = _from_json(first["coefficients"])
    assert coefficients["key"] == table["horizon"].tolist()
    for name, column in (
        ("estimate", "coefficient"),
        ("se", "se"),
        ("p_value", "p_value"),
        ("conf_int_lower", "conf_low"),
        ("conf_int_upper", "conf_high"),
    ):
        np.testing.assert_array_equal(np.array(coefficients[name], dtype=float), table[column])
    assert "coefficients" not in second
    assert second["att"] == pytest.approx(float(pooled.att))
    assert ledger.to_dataframe()["n_coefficients"].iloc[0] == len(event_only.event_study)


class TestParamsRecord:
    pytestmark = pytest.mark.usefixtures("mechanism")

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


@pytest.mark.usefixtures("mechanism")
def test_subclass_with_a_narrower_constructor(two_period):
    """The settings it fits with are recorded, not only its arguments."""

    class Narrow(dd.DifferenceInDifferences):
        family = "hc1"

        def __init__(self, alpha=0.05):
            super().__init__(alpha=alpha, vcov_type=self.family)

    with FitLedger() as ledger:
        Narrow().fit(two_period, **DID)
        Narrow.family = "hc3"
        Narrow().fit(two_period, **DID)
    assert Narrow().get_params() == {"alpha": 0.05}
    assert [e["params"]["vcov_type"] for e in ledger.entries] == ["hc1", "hc3"]
    expected = set(dd.DifferenceInDifferences().get_params())
    assert all(set(e["params"]) == expected for e in ledger.entries)


@pytest.mark.usefixtures("mechanism")
def test_subclass_that_forwards_its_options(two_period):
    """Its ``get_params`` raises; the library class's settings are kept."""

    class Forwards(dd.DifferenceInDifferences):
        def __init__(self, **options):
            super().__init__(**options)

    with _quiet(), FitLedger() as ledger:
        Forwards(vcov_type="hc2").fit(two_period, **DID)
    (entry,) = ledger.entries
    assert entry["params"]["vcov_type"] == "hc2"
    assert "get_params" in entry["recorder_error"]


class _Nosy(dd.DifferenceInDifferences):
    """Its get_params runs ``inner`` once, while the ledger records arguments."""

    inner = None

    def get_params(self, deep=True):
        if type(self).inner is not None:
            inner, type(self).inner = type(self).inner, None
            inner()
        return super().get_params(deep=deep)


class TestInternalFitsExcluded:
    pytestmark = pytest.mark.usefixtures("mechanism")

    def test_fit_from_get_params_during_the_snapshot_is_not_recorded(self, two_period, mechanism):
        class LocalNosy(_Nosy):
            def fit(self, data, **kwargs):  # defined in a function: wrapped
                return super().fit(data, **kwargs)

        class LocalDiD(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):  # wrapped under either mechanism
                return super().fit(data, **kwargs)

        ran = []

        def library_fit():
            ran.append(dd.DifferenceInDifferences().fit(two_period, **DID))

        def wrapped_fit():
            ran.append(LocalDiD().fit(two_period, **DID))

        def worker_fit():
            worker = threading.Thread(target=contextvars.copy_context().run, args=(library_fit,))
            worker.start()
            worker.join()

        for cls in (_Nosy, LocalNosy):
            for inner in (library_fit, wrapped_fit, worker_fit):
                ran.clear()
                with FitLedger() as ledger:
                    if cls is _Nosy:
                        _check_enrolled(mechanism, dd.DifferenceInDifferences)
                    cls.inner = inner
                    cls().fit(two_period, **DID)
                assert len(ran) == 1  # the inner fit ran
                assert [e["class_name"] for e in ledger.entries] == [cls.__name__]

    def test_jackknife_refits_record_one_entry(self, staggered):
        with _quiet(), FitLedger() as ledger:
            dd.CallawaySantAnna(vcov_type="jackknife").fit(staggered, **STAG)
        assert len(ledger) == 1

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

    def test_diagnose_design_records_one_entry(self):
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
        # The call itself; none of its replicates, of a user subclass either.
        assert [entry["source"] for entry in ledger.entries] == ["diagnose_design"]
        assert UserDiD.calls - before >= 3

    def test_alias_helper_inside_a_library_fit_records_nothing(self, cs_event_study, mechanism):
        WithHonest = _WithHonest
        WithHonest.event_study = cs_event_study
        WithHonest.runs = honest_runs = []
        with _quiet(), FitLedger() as ledger:
            _check_enrolled(mechanism, WithHonest)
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
    pytestmark = pytest.mark.usefixtures("mechanism")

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

    def test_honest_did_event_study_is_recorded_as_a_fit_argument(self, cs_event_study):
        with _quiet(), FitLedger() as ledger:
            bounds = dd.compute_honest_did(cs_event_study, event_study=True)
        (entry,) = ledger.entries
        assert entry["source"] == "compute_honest_did"
        assert entry["arguments"]["event_study"] is True
        assert "event_study" not in entry["params"]
        assert ledger.entry_for(bounds)["seq"] == entry["seq"]
        assert list(bounds.event_study_bounds) == bounds.post_periods_used

    def test_alias_result_links_to_its_entry(self, cs_event_study):
        with _quiet(), FitLedger() as ledger:
            bounds = dd.compute_honest_did(cs_event_study)
        assert ledger.entry_for(bounds)["seq"] == 0


# ---------------------------------------------------------------------------
# event_study
# ---------------------------------------------------------------------------

_EVENT_STUDY_COLUMNS = dict(
    outcome="outcome", unit="unit", time="period", first_treat="first_treat"
)
_EVENT_STUDY_ESTIMATORS = (
    "CallawaySantAnna",
    "SunAbraham",
    "ImputationDiD",
    "TwoStageDiD",
    "EfficientDiD",
    "WooldridgeDiD",
    "StackedDiD",
    "LPDiD",
)


class TestEventStudy:
    pytestmark = pytest.mark.usefixtures("mechanism")

    @pytest.fixture
    def staggered(self):
        return dd.generate_staggered_data(n_units=80, n_periods=10, seed=1)

    @pytest.mark.parametrize("code", [0.0, np.inf])
    def test_one_linked_entry_per_call_with_the_callers_data(self, staggered, code):
        """The frame fitted can hold an added column; the entry must not show it."""
        frame = staggered.assign(
            first_treat=staggered["first_treat"].astype(float).replace(0.0, code)
        )
        with _quiet(), FitLedger() as ledger:
            surfaces = [
                dd.event_study(frame, **_EVENT_STUDY_COLUMNS, estimator=name)
                for name in _EVENT_STUDY_ESTIMATORS
            ]
            dd.SunAbraham().fit(frame, **_EVENT_STUDY_COLUMNS)
        entries = ledger.entries
        assert [e["class_name"] for e in entries[:-1]] == list(_EVENT_STUDY_ESTIMATORS)
        for position, (name, surface) in enumerate(zip(_EVENT_STUDY_ESTIMATORS, surfaces)):
            entry = entries[position]
            assert (entry["source"], entry["status"]) == ("event_study", "ok")
            assert "recorder_error" not in entry
            assert ledger.entry_for(surface)["seq"] == position
            if name != "LPDiD":  # its headline is a pooled estimate, not computed here
                assert np.isfinite(entry["result"]["att"])
            assert set(entry["arguments"]) == {
                "data",
                "outcome",
                "unit",
                "time",
                "first_treat",
                "estimator",
                "covariates",
                "survey_design",
            }
            assert entry["arguments"]["estimator"] == name
            assert entry["arguments"]["first_treat"] == "first_treat"
        assert ledger.to_dataframe()["data_fingerprint"].nunique() == 1
        assert FitLedger.from_json(ledger.to_json()).verify() is None

    def test_a_failed_argument_record_is_reported(self, staggered, monkeypatch):
        """The other arguments are kept, and the gap is a recorder error."""

        def broken(*args, **kwargs):
            raise RuntimeError("no fingerprint")

        monkeypatch.setattr(fit_ledger, "_fingerprint", broken)
        with _quiet(), FitLedger() as ledger:
            surface = dd.event_study(staggered, **_EVENT_STUDY_COLUMNS, estimator="SunAbraham")
        (entry,) = ledger.entries
        assert entry["status"] == "ok" and len(surface.to_dataframe()) > 0
        assert entry["arguments"]["estimator"] == "SunAbraham"
        assert entry["arguments"]["unit"] == "unit"
        assert "arguments.data" in entry["recorder_error"]

    def test_a_refused_call_records_the_library_settings_of_a_subclass(self, staggered):
        class Narrow(dd.SunAbraham):
            def __init__(self):
                super().__init__(alpha=0.1)

        with FitLedger() as ledger:
            dd.event_study(staggered, **_EVENT_STUDY_COLUMNS, estimator=Narrow())
            with pytest.raises(ValueError, match="nope"):
                dd.event_study(
                    staggered, **{**_EVENT_STUDY_COLUMNS, "unit": "nope"}, estimator=Narrow()
                )
        fitted, refused = ledger.entries
        assert (fitted["status"], refused["status"]) == ("ok", "error")
        assert refused["params"] == fitted["params"]
        assert refused["params"]["alpha"] == 0.1

    def test_a_fit_in_a_warning_handler_is_its_own_entry(self, staggered, monkeypatch):
        units = staggered["unit"].unique()
        half = np.random.default_rng(0).integers(0, 2, (len(units), 12))
        position = np.searchsorted(units, staggered["unit"])
        names = [f"rep{i}" for i in range(12)]
        data = staggered.assign(w=1.0, **{n: 2.0 * half[position, i] for i, n in enumerate(names)})
        design = dd.SurveyDesign(weights="w", replicate_weights=names, replicate_method="BRR")
        other = []

        def handler(message, *args, **kwargs):
            if "without pre-period rows" in str(message):
                other.append(dd.SunAbraham().fit(staggered, **_EVENT_STUDY_COLUMNS))

        with warnings.catch_warnings(), FitLedger() as ledger:
            warnings.simplefilter("always")
            monkeypatch.setattr(warnings, "showwarning", handler)
            surface = dd.event_study(
                data, **_EVENT_STUDY_COLUMNS, estimator="ImputationDiD", survey_design=design
            )
            monkeypatch.undo()
        assert [(e["class_name"], e["source"]) for e in ledger.entries] == [
            ("SunAbraham", "fit"),
            ("ImputationDiD", "event_study"),
        ]
        assert ledger.entry_for(other[0])["class_name"] == "SunAbraham"
        assert ledger.entry_for(surface)["class_name"] == "ImputationDiD"

    @pytest.mark.parametrize("same", [True, False], ids=["same_instance", "another_instance"])
    @pytest.mark.parametrize("by_keyword", [False, True], ids=["bound", "self_keyword"])
    def test_a_fit_while_parameters_are_read(self, staggered, monkeypatch, same, by_keyword):
        class Noisy(dd.SunAbraham):
            def get_params(self, deep=True):
                warnings.warn("reading parameters", UserWarning, stacklevel=2)
                return super().get_params(deep)

        estimator, other = Noisy(), []
        shifted = staggered.assign(
            outcome=staggered["outcome"] + 10 * staggered["treated"], only_in_handler=1
        )

        def handler(message, *args, **kwargs):
            if "reading parameters" in str(message) and not other:
                other.append(None)
                inner = estimator if same else dd.SunAbraham()
                if by_keyword:
                    other[0] = type(inner).fit(self=inner, data=shifted, **_EVENT_STUDY_COLUMNS)
                else:
                    other[0] = inner.fit(shifted, **_EVENT_STUDY_COLUMNS)

        with warnings.catch_warnings(), FitLedger() as ledger:
            warnings.simplefilter("always")
            monkeypatch.setattr(warnings, "showwarning", handler)
            surface = dd.event_study(staggered, **_EVENT_STUDY_COLUMNS, estimator=estimator)
            monkeypatch.undo()
        assert [e["source"] for e in ledger.entries] == ["fit", "event_study"]
        inner, outer = ledger.entry_for(other[0]), ledger.entry_for(surface)
        assert (inner["source"], outer["source"]) == ("fit", "event_study")
        assert inner["result"]["att"] == pytest.approx(outer["result"]["att"] + 10)
        assert "only_in_handler" in json.dumps(inner["arguments"]["data"])
        assert "only_in_handler" not in json.dumps(outer["arguments"]["data"])

    def test_unreadable_parameters_do_not_stop_the_fit(self, staggered):
        class Opaque(dd.SunAbraham):
            def get_params(self, deep=True):
                raise TypeError("no parameters")

        with _quiet(), FitLedger() as ledger:
            surface = dd.event_study(staggered, **_EVENT_STUDY_COLUMNS, estimator=Opaque())
            with pytest.raises(ValueError, match="not in data"):
                dd.event_study(
                    staggered,
                    **dict(_EVENT_STUDY_COLUMNS, time="nope"),
                    estimator=Opaque(),
                )
        fitted, refused = ledger.entries
        assert len(surface.to_dataframe()) > 0
        assert [(e["class_name"], e["status"]) for e in (fitted, refused)] == [
            ("Opaque", "ok"),
            ("Opaque", "error"),
        ]
        assert "no parameters" in fitted["recorder_error"]
        # Read from the constructor arguments instead, as for any other object.
        assert "control_group" in json.dumps(refused["params"])

    def test_an_lpdid_table_without_estimates_is_an_error_entry(self, staggered):
        never = staggered[staggered["first_treat"] == 0]
        with _quiet(), FitLedger() as ledger:
            with pytest.raises(ValueError, match="could not estimate any event time"):
                dd.event_study(never, **_EVENT_STUDY_COLUMNS, estimator="LPDiD")
        (entry,) = ledger.entries
        assert (entry["class_name"], entry["status"]) == ("LPDiD", "error")

    def test_data_is_fingerprinted_once(self, staggered, monkeypatch):
        seen = []
        original = fit_ledger._argument_record

        def counting(value, ledger):
            seen.append(isinstance(value, pd.DataFrame))
            return original(value, ledger)

        monkeypatch.setattr(fit_ledger, "_argument_record", counting)
        with _quiet(), FitLedger() as ledger:
            dd.event_study(staggered, **_EVENT_STUDY_COLUMNS, estimator="LPDiD")
        assert len(ledger) == 1
        assert sum(seen) == 1

    def test_parameters_are_those_fitted(self, staggered):
        with _quiet(), FitLedger() as ledger:
            for estimator in ("CallawaySantAnna", dd.CallawaySantAnna(alpha=0.1)):
                dd.event_study(staggered, **_EVENT_STUDY_COLUMNS, estimator=estimator)
        by_name, by_instance = (entry["params"] for entry in ledger.entries)
        assert (by_name["base_period"], by_name["alpha"]) == ("universal", 0.05)
        assert (by_instance["base_period"], by_instance["alpha"]) == ("varying", 0.1)

    def test_failures_record_one_error_entry_each(self, staggered):
        never = staggered[staggered["first_treat"] > 0]
        with _quiet(), FitLedger() as ledger:
            with pytest.raises(ValueError, match="Unknown estimator"):
                dd.event_study(staggered, **_EVENT_STUDY_COLUMNS, estimator="nope")
            with pytest.raises(TypeError, match="got the class"):
                dd.event_study(staggered, **_EVENT_STUDY_COLUMNS, estimator=dd.SunAbraham)
            with pytest.raises(ValueError, match="balance='entropy'"):
                dd.event_study(
                    staggered,
                    **_EVENT_STUDY_COLUMNS,
                    estimator=dd.StackedDiD(alpha=0.1),
                    covariates=["treated"],
                )
            with pytest.raises(ValueError, match="No never-treated units"):
                dd.event_study(never, **_EVENT_STUDY_COLUMNS, estimator="CS")
        entries = ledger.entries
        assert [(e["class_name"], e["source"], e["status"]) for e in entries] == [
            ("unknown", "event_study", "error"),
            ("unknown", "event_study", "error"),
            ("StackedDiD", "event_study", "error"),
            ("CallawaySantAnna", "event_study", "error"),
        ]
        assert [e["arguments"]["estimator"] for e in entries] == [
            "nope",
            "SunAbraham",
            "StackedDiD",
            "CS",
        ]
        assert entries[2]["params"]["alpha"] == 0.1
        assert [e["arguments"]["data"]["$frame"]["n_rows"] for e in entries] == [
            len(staggered),
            len(staggered),
            len(staggered),
            len(never),
        ]

    def test_failure_after_the_fit_records_one_error_entry(self, staggered, monkeypatch):
        from diff_diff import _event_study

        def broken(results):
            raise RuntimeError("no table")

        monkeypatch.setattr(_event_study, "build_event_study_surface", broken)
        with _quiet(), FitLedger() as ledger:
            with pytest.raises(RuntimeError, match="no table"):
                dd.event_study(staggered, **_EVENT_STUDY_COLUMNS, estimator="SunAbraham")
        (entry,) = ledger.entries
        assert (entry["class_name"], entry["status"]) == ("SunAbraham", "error")
        assert "no table" in entry["error"]

    def test_an_argument_that_cannot_be_recorded_is_reported_once(self, staggered):
        with _quiet(), FitLedger() as ledger:
            dd.event_study(
                staggered,
                **_EVENT_STUDY_COLUMNS,
                estimator="SunAbraham",
                covariates=(name for name in ["treated"]),
            )
        (entry,) = ledger.entries
        assert entry["recorder_error"].count("arguments.covariates") == 1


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
    pytestmark = pytest.mark.usefixtures("mechanism")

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
    pytestmark = pytest.mark.usefixtures("mechanism")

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

    def test_failed_fit_recorded_and_same_exception_reraised(self, two_period, mechanism):
        Failing = _Failing
        with FitLedger() as ledger:
            _check_enrolled(mechanism, Failing)
            with pytest.raises(KeyError) as info:
                Failing().fit(two_period, **DID)
        assert info.value is Failing.raised
        (entry,) = ledger.entries
        assert entry["status"] == "error" and "KeyError" in entry["error"]

    def test_missing_argument_raises_the_estimators_own_error(self, two_period):
        # Python rejects the call before fit runs, so there is nothing to record.
        with pytest.raises(TypeError) as plain:
            dd.DifferenceInDifferences().fit()
        with FitLedger() as ledger:
            with pytest.raises(TypeError) as recorded:
                dd.DifferenceInDifferences().fit()
        assert str(recorded.value) == str(plain.value)
        assert len(ledger) == 0
        assert "recorder errors:   0" in ledger.summary()


class TestRecorderFailures:
    pytestmark = pytest.mark.usefixtures("mechanism")

    def test_counting_a_swept_fit_never_warns(self):
        # Sweeps run inside other calls (an open, another fit's start), so a
        # warning handler must never run there.
        def handler(message, category, filename, lineno, file=None, line=None):
            raise KeyboardInterrupt

        ledger = FitLedger()
        frame = sys._getframe()
        targets = fit_ledger._Targets(ledger)
        pending = fit_ledger._Pending(targets, dd.DifferenceInDifferences(), "fit")
        # Two recorded fits and a busy one (no pending: not counted).
        released = [
            fit_ledger._Entry(frame, pending, None),
            fit_ledger._Entry(frame, pending, None),
            fit_ledger._Entry(frame, None, None),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = handler
            fit_ledger._deliver(released)
        assert ledger._recorder_errors == 2 and not ledger._warned
        assert released == []  # what the sweeps released is freed here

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
        assert len(ledger) == 1  # the rejected call never ran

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


class _CopiesContext(dd.DifferenceInDifferences):
    """Copies the context inside fit and fits in the copy."""

    copied: "contextvars.Context | None" = None

    def fit(self, data, **kwargs):
        type(self).copied = contextvars.copy_context()
        type(self).copied.run(lambda: dd.DifferenceInDifferences().fit(data, **kwargs))
        return super().fit(data, **kwargs)


class _Worker(dd.DifferenceInDifferences):
    """Started inside a parent fit; delegates only after the parent returns."""

    started = threading.Event()
    release = threading.Event()
    error: "BaseException | None" = None

    def fit(self, data, **kwargs):
        type(self).started.set()
        assert type(self).release.wait(timeout=30)
        return super().fit(data, **kwargs)

    @classmethod
    def reset(cls):
        cls.started = threading.Event()
        cls.release = threading.Event()
        cls.error = None


def _run_worker(copied, data, kwargs):
    try:
        copied.run(_Worker().fit, data, **kwargs)
    except BaseException as exc:  # noqa: BLE001 - reported by the test
        _Worker.error = exc


class _SpawnsWorker(dd.DifferenceInDifferences):
    """Starts ``_Worker().fit`` in a copied context, then returns first."""

    copied: "contextvars.Context | None" = None
    thread: "threading.Thread | None" = None

    def fit(self, data, **kwargs):
        cls = type(self)
        cls.copied = contextvars.copy_context()
        cls.thread = threading.Thread(target=_run_worker, args=(cls.copied, data, kwargs))
        cls.thread.start()
        assert _Worker.started.wait(timeout=30)
        return super().fit(data, **kwargs)


class _CopiesInNested(dd.DifferenceInDifferences):
    """A nested fit that copies its context."""

    copied: "contextvars.Context | None" = None

    def fit(self, data, **kwargs):
        type(self).copied = contextvars.copy_context()
        return super().fit(data, **kwargs)


class _RunsNested(dd.DifferenceInDifferences):
    """Fits in a context copied inside a nested fit that has returned."""

    def fit(self, data, **kwargs):
        _CopiesInNested().fit(data, **kwargs)
        _CopiesInNested.copied.run(lambda: dd.DifferenceInDifferences().fit(data, **kwargs))
        return super().fit(data, **kwargs)


class TestContext:
    pytestmark = pytest.mark.usefixtures("mechanism")

    def test_worker_fit_stays_part_of_its_parent_after_the_parent_returns(
        self, two_period, mechanism
    ):
        _Worker.reset()
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _SpawnsWorker)
            _check_enrolled(mechanism, _Worker)
            try:
                _SpawnsWorker().fit(two_period, **DID)
            finally:
                _Worker.release.set()
                if _SpawnsWorker.thread is not None:
                    _SpawnsWorker.thread.join(timeout=30)
            assert not _SpawnsWorker.thread.is_alive()
            assert _Worker.error is None
            # The worker's fit has returned: a new fit in its context is recorded.
            _SpawnsWorker.copied.run(lambda: dd.DifferenceInDifferences().fit(two_period, **DID))
        assert [e["class_name"] for e in ledger.entries] == [
            "_SpawnsWorker",
            "DifferenceInDifferences",
        ]

    def test_context_copied_inside_a_nested_fit_is_busy_until_the_outer_fit_returns(
        self, two_period, mechanism
    ):
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _RunsNested)
            _check_enrolled(mechanism, _CopiesInNested)
            _RunsNested().fit(two_period, **DID)
        assert [e["class_name"] for e in ledger.entries] == ["_RunsNested"]

    def test_copied_context_is_busy_only_while_its_fit_runs(self, two_period, mechanism):
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _CopiesContext)
            _CopiesContext().fit(two_period, **DID)
            assert [e["class_name"] for e in ledger.entries] == ["_CopiesContext"]
            _CopiesContext.copied.run(lambda: dd.DifferenceInDifferences().fit(two_period, **DID))
        assert [e["class_name"] for e in ledger.entries] == [
            "_CopiesContext",
            "DifferenceInDifferences",
        ]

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

    def test_in_flight_fit_after_close_not_appended(self, two_period, mechanism):
        Slow = _Slow
        Slow.started, Slow.release = threading.Event(), threading.Event()
        started, release = Slow.started, Slow.release
        with FitLedger() as ledger:
            _check_enrolled(mechanism, Slow)
            ctx = contextvars.copy_context()
            thread = threading.Thread(target=ctx.run, args=(lambda: Slow().fit(two_period, **DID),))
            thread.start()
            started.wait(timeout=10)
        release.set()
        thread.join()
        assert len(ledger) == 0
        assert ledger.verify() is None


class TestWrapperContext:
    """Context behavior that is specific to the wrapper mechanism."""

    pytestmark = pytest.mark.usefixtures("wrapper_only")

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


async def _fit_async(two_period):
    return dd.DifferenceInDifferences().fit(two_period, **DID)


# ---------------------------------------------------------------------------
# No I/O, transparency, install edge cases, provenance
# ---------------------------------------------------------------------------


class TestNoIOInProcess:
    pytestmark = pytest.mark.usefixtures("mechanism")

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
        assert len(ledger) == 1
        assert all("recorder_error" not in e for e in ledger.entries)


class TestNoIO:
    """A first open, in a fresh process, audited for file and socket use."""

    _AUDITED_FIRST_OPEN = """
import sys, linecache, warnings
import diff_diff as dd
from diff_diff import fit_ledger

fit_ledger._PREFER_MONITORING = __PREFER__

data = dd.generate_did_data(n_units=40, n_periods=4, seed=1)
kwargs = dict(outcome="outcome", treatment="treated", post="post")

def cycle():
    with dd.FitLedger() as ledger:  # a first open (the wrapper shows the notice)
        dd.DifferenceInDifferences().fit(data, **kwargs)
    return dd.FitLedger.from_json(ledger.to_json()).verify(), len(ledger)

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
status, recorded = cycle()  # default warning filters
recording[0] = False
assert status is None, status
assert recorded == 1, recorded
sockets = [e for e in events if e[0].startswith("socket.")]
opened = {path for event, path in events if event == "open"}
assert not sockets, sockets
if fit_ledger._PREFER_MONITORING:
    assert fit_ledger._MECHANISM == "monitoring"
    assert not opened, opened  # no notice, so not even the caller's line is read
else:
    assert opened <= {__file__}, opened  # only Python reading this script's line
print("ok")
"""

    def _run_first_open(self, tmp_path, prefer_monitoring):
        script = tmp_path / "first_open.py"
        script.write_text(self._AUDITED_FIRST_OPEN.replace("__PREFER__", repr(prefer_monitoring)))
        done = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, timeout=300
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert done.stdout.strip().endswith("ok")
        return done

    def test_first_open_with_the_notice_shown_opens_only_the_callers_source(self, tmp_path):
        """With default warnings, the only file touched is the caller's own script.

        Covers a direct ``with`` statement; a ledger entered through another
        frame (``contextlib.ExitStack``) has the notice, and the read, there.
        """
        done = self._run_first_open(tmp_path, prefer_monitoring=False)
        assert "FitLedger is open" in done.stderr  # the notice was displayed

    @needs_monitoring
    def test_monitoring_first_open_touches_no_files_or_sockets(self, tmp_path):
        done = self._run_first_open(tmp_path, prefer_monitoring=True)
        assert "FitLedger is open" not in done.stderr


class TestTransparency:
    pytestmark = pytest.mark.usefixtures("wrapper_only")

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

    Where the ledger wraps ``fit`` (Python 3.11, or no free
    ``sys.monitoring`` tool id), while any ledger is open a warning whose
    ``stacklevel`` count crosses the ledger's frames (two in a recorded
    call) lands that many frames short: on ``fit_ledger.py`` when it ends
    there (in every context); before and after, where it lands without a
    ledger.
    The monitoring path keeps the caller's attribution: see
    ``TestMonitoring``.
    """

    pytestmark = pytest.mark.usefixtures("wrapper_only")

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

    class WarnsAt(dd.DifferenceInDifferences):
        def fit(self, level):
            warnings.warn("level probe", UserWarning, stacklevel=level)
            return "fitted"

    class WarnsLater(dd.DifferenceInDifferences):
        def fit(self):
            warnings.warn("body probe", UserWarning, stacklevel=2)
            yield "fitted"

    class WarnsBase(dd.DifferenceInDifferences):
        def fit(self):
            warnings.warn("base probe", UserWarning, stacklevel=2)
            return "fitted"

    class Delegates(WarnsBase):
        def fit(self):
            return super().fit()

    class WarnsDeep(dd.DifferenceInDifferences):
        def fit(self):
            warnings.warn("deep probe", UserWarning, stacklevel=3)
            yield "fitted"

    class ConsumesDeep(dd.DifferenceInDifferences):
        def fit(self):
            return next(TestWarningAttribution.WarnsDeep().fit())

    def test_a_larger_stacklevel_can_name_an_enclosing_wrapper(self):
        # body (1) -> ConsumesDeep.fit (2) -> ConsumesDeep's wrapper (3)
        with FitLedger():
            assert _wrapped(self.WarnsDeep) and _wrapped(self.ConsumesDeep)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                assert self.ConsumesDeep().fit() == "fitted"
                assert next(self.WarnsDeep().fit()) == "fitted"  # not enclosed
        files = [w.filename for w in caught if "probe" in str(w.message)]
        assert files[0] == fit_ledger.__file__ and files[1] != fit_ledger.__file__

    class WarnsUp4(dd.DifferenceInDifferences):
        def fit(self):
            warnings.warn("up probe", UserWarning, stacklevel=4)
            return "fitted"

    def call_up4(self):
        # Recorded: fit (1), _record_call (2), the wrapper (3), here (4).
        return self.WarnsUp4().fit()

    def test_a_count_past_the_ledgers_frames_lands_short(self):
        def lines():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.call_up4()  # lines() is where it lands without a ledger
            return [w.lineno for w in caught if "up probe" in str(w.message)]

        without = lines()
        with FitLedger():
            assert _wrapped(self.WarnsUp4)
            during = lines()
        source = inspect.getsource(type(self).call_up4).splitlines()
        offset = next(i for i, text in enumerate(source) if "WarnsUp4().fit()" in text)
        start = type(self).call_up4.__code__.co_firstlineno
        assert during == [start + offset]
        # Without a ledger, before and after, it lands on the line that
        # called lines(), outside call_up4.
        body = range(start, start + len(source))
        assert len(without) == 1 and without[0] not in body
        after = lines()
        assert len(after) == 1 and after[0] not in body

    def test_delegated_fit_warning_names_the_wrapper(self):
        with FitLedger():
            assert _wrapped(self.WarnsBase) and _wrapped(self.Delegates)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.Delegates().fit()
        files = [w.filename for w in caught if "probe" in str(w.message)]
        assert files == [fit_ledger.__file__]

    def test_saved_generator_body_keeps_its_attribution_after_close(self):
        with FitLedger():
            saved = self.WarnsLater().fit
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert next(saved()) == "fitted"
        stale = [w for w in caught if "saved while a FitLedger was open" in str(w.message)]
        body = [w.filename for w in caught if "body probe" in str(w.message)]
        assert len(stale) == 1 and body == [__file__]

    def test_only_a_warning_that_names_the_caller_moves(self):
        with FitLedger():
            assert _wrapped(self.WarnsAt) and _wrapped(self.WarnsLater)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.WarnsAt().fit(1)  # names its own line in fit
                self.WarnsAt().fit(2)  # names fit's caller: the wrapper
                assert next(self.WarnsLater().fit()) == "fitted"  # runs later
        files = [w.filename for w in caught if "probe" in str(w.message)]
        assert files == [__file__, fit_ledger.__file__, __file__]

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

        fit_ledger._PREFER_MONITORING = False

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

        fit_ledger._PREFER_MONITORING = False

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

        fit_ledger._PREFER_MONITORING = False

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

fit_ledger._PREFER_MONITORING = False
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
    pytestmark = pytest.mark.usefixtures("mechanism")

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
            return fit_ledger._results_record(result)["content_digest"]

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
    pytestmark = pytest.mark.usefixtures("mechanism")

    def test_dataframe_and_summary(self, two_period):
        ledger = _ledger_with(2, two_period)
        frame = ledger.to_dataframe()
        assert list(frame["seq"]) == [0, 1]
        assert frame["data_fingerprint"].nunique() == 1
        text = ledger.summary()
        assert "entries recorded:  2" in text and "intact" in text
        assert repr(ledger) == "FitLedger(2 entries, closed)"


# ---------------------------------------------------------------------------
# Arguments, on both mechanisms
# ---------------------------------------------------------------------------


class _Signature(dd.DifferenceInDifferences):
    """A fit with every kind of parameter (module level, so it is monitored)."""

    def fit(self, a, /, b, c=3, *rest, d, e=5, **extra):
        return None


class _PositionalOnly(dd.DifferenceInDifferences):
    def fit(self, data, /, **kwargs):
        return None


class _Failing(dd.DifferenceInDifferences):
    raised: "KeyError | None" = None

    def fit(self, data, **kwargs):
        type(self).raised = KeyError("boom")
        raise type(self).raised


class _Slow(dd.DifferenceInDifferences):
    started = threading.Event()
    release = threading.Event()

    def fit(self, data, **kwargs):
        self.started.set()
        self.release.wait(timeout=10)
        return super().fit(data, **kwargs)


class _PositionalOnlyDefault(dd.DifferenceInDifferences):
    """``data=`` reaches ``**kwargs``: Python accepts the call."""

    def fit(self, data=None, /, **kwargs):
        return dd.DifferenceInDifferences().fit(kwargs.pop("data"), **kwargs)


class _DecoratedPositionalOnly(dd.DifferenceInDifferences):
    @functools.wraps(dd.DifferenceInDifferences.fit)
    def fit(self, data=None, /, **kwargs):
        return dd.DifferenceInDifferences().fit(kwargs.pop("data"), **kwargs)


class _PositionalOnlySkipped(dd.DifferenceInDifferences):
    """``data=`` reaches ``**kwargs`` past an unfilled positional-only ``other``
    (``Signature.bind`` from 3.12 binds it to ``data`` instead)."""

    def fit(self, other=None, data=None, /, **kwargs):
        return dd.DifferenceInDifferences().fit(kwargs.pop("data"), **kwargs)


class _DecoratedPositionalOnlySkipped(dd.DifferenceInDifferences):
    @functools.wraps(dd.DifferenceInDifferences.fit)
    def fit(self, other=None, data=None, /, **kwargs):
        return dd.DifferenceInDifferences().fit(kwargs.pop("data"), **kwargs)


class _PositionalOnlyNoVarkw(dd.DifferenceInDifferences):
    """``data=`` has nowhere to go: Python rejects the call."""

    def fit(self, other=None, data=None, /):
        return None


class _StarData(dd.DifferenceInDifferences):
    def fit(self, *data, **kwargs):
        return super().fit(kwargs.pop("data"), **kwargs)


class _StarAux(dd.DifferenceInDifferences):
    def fit(self, *data, **kwargs):
        return super().fit(kwargs.pop("aux"), **kwargs)


class _DataKeywordAndAnother(dd.DifferenceInDifferences):
    """``data=`` reaches ``**kwargs`` (recorded as ``**data``) beside another
    DataFrame keyword whose name sorts before it."""

    def fit(self, data=None, /, **kwargs):
        kwargs.pop("validation")
        return dd.DifferenceInDifferences().fit(kwargs.pop("data"), **kwargs)


# Annotations are deferred from Python 3.14: this module defines its classes
# only when they are run, so a name imported only for type checking is never
# evaluated by Python itself.
_DEFERRED_ANNOTATIONS = """
import functools
from typing import TYPE_CHECKING

import diff_diff as dd

if TYPE_CHECKING:
    from pandas import DataFrame


class Plain(dd.DifferenceInDifferences):
    def fit(self, data: DataFrame, **kwargs):
        return super().fit(data, **kwargs)


def _passes(fit):
    @functools.wraps(fit)
    def inner(self, data: DataFrame, **kwargs):
        return fit(self, data, **kwargs)

    return inner


class Decorated(dd.DifferenceInDifferences):
    @_passes
    def fit(self, data: DataFrame, **kwargs):
        return dd.DifferenceInDifferences.fit(self, data, **kwargs)
"""


class _Varargs(dd.DifferenceInDifferences):
    def fit(self, *args, **kwargs):
        return None


class _StarReceiver(dd.DifferenceInDifferences):
    """The receiver arrives in ``*args``: kept off monitoring, so wrapped."""

    def fit(*args, **kwargs):
        receiver, *rest = args
        return dd.DifferenceInDifferences.fit(receiver, *rest, **kwargs)


class _Decorated(dd.DifferenceInDifferences):
    @functools.wraps(dd.DifferenceInDifferences.fit)
    def fit(self, *args, **kwargs):
        return super().fit(*args, **kwargs)


def _cached_fit(self, x):
    return x


_CACHE_FRAME = dd.generate_did_data(n_units=20, n_periods=4, seed=5)


class _CachedFit(dd.DifferenceInDifferences):
    """A ``fit`` that is not a plain function, running no diff-diff fit."""

    fit = functools.lru_cache(maxsize=None)(_cached_fit)


class _PartialFit(dd.DifferenceInDifferences):
    """Captures the library ``fit`` when the class is defined."""

    fit = functools.partialmethod(dd.DifferenceInDifferences.fit, **DID)


class _CachedSuper(dd.DifferenceInDifferences):
    """Not a plain function; calls the library ``fit`` through the class."""

    @functools.lru_cache(maxsize=None)
    def fit(self, key):
        return super().fit(_CACHE_FRAME, **DID)


class TestNonFunctionFit:
    """A ``fit`` that is not a plain function is not watched itself."""

    pytestmark = pytest.mark.usefixtures("mechanism")

    def test_cached_fit_is_not_recorded(self):
        with FitLedger() as ledger:
            assert _CachedFit().fit(1) == 1
        assert len(ledger) == 0
        assert "recorder errors:   0" in ledger.summary()

    def test_library_fit_captured_at_class_definition(self, two_period, mechanism):
        # Recorded only where the library fit's own code is watched.
        with FitLedger() as ledger:
            _PartialFit().fit(two_period)
        expected = ["_PartialFit"] if mechanism == "monitoring" else []
        assert [e["class_name"] for e in ledger.entries] == expected

    def test_library_fit_called_through_the_class_is_recorded(self):
        with FitLedger() as ledger:
            _CachedSuper().fit("key")
        assert [e["class_name"] for e in ledger.entries] == ["_CachedSuper"]


class _NarrowDecorated(dd.DifferenceInDifferences):
    """Reports the parent's signature but accepts fewer arguments."""

    @functools.wraps(dd.DifferenceInDifferences.fit)
    def fit(self, data, outcome, treatment, post):
        return super().fit(data, outcome=outcome, treatment=treatment, post=post)


class _ReorderedDecorated(dd.DifferenceInDifferences):
    """Reports the parent's signature but takes treatment before outcome."""

    @functools.wraps(dd.DifferenceInDifferences.fit)
    def fit(self, data, treatment, outcome, post):
        return super().fit(data, outcome=outcome, treatment=treatment, post=post)


class _TwoFrames(dd.DifferenceInDifferences):
    def fit(self, other, data):
        return None


class TestArguments:
    pytestmark = pytest.mark.usefixtures("mechanism")

    def test_sentinel_defaults_are_left_out(self, two_period, staggered):
        panel = two_period.copy()
        with _quiet(), FitLedger() as ledger:
            dd.TwoWayFixedEffects().fit(panel, unit="unit", **DID)
            ddd = dd.generate_ddd_data(n_per_cell=20, seed=1)
            dd.TripleDifference().fit(
                ddd, outcome="outcome", group="group", partition="partition", post="time"
            )
        twfe, triple = ledger.entries
        assert all("recorder_error" not in e for e in (twfe, triple))
        assert "time" not in twfe["arguments"]
        assert twfe["arguments"]["post"] == "post" and twfe["arguments"]["unit"] == "unit"
        assert twfe["arguments"]["spec"] == "within"  # an ordinary default is recorded
        for name in ("time", "unit", "first_treat"):
            assert name not in triple["arguments"]

    def test_defaults_are_recorded(self, two_period):
        with FitLedger() as ledger:
            dd.DifferenceInDifferences().fit(two_period, **DID)
        arguments = ledger.entries[0]["arguments"]
        assert arguments["covariates"] is None and arguments["formula"] is None

    def test_every_parameter_kind(self, two_period, mechanism):
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _Signature)
            _Signature().fit(1, 2, 3, two_period, 9, d=4, z=7, a=10, **{"*x": 8})
        arguments = ledger.entries[0]["arguments"]
        assert list(arguments) == ["a", "b", "c", "rest", "d", "e", "z", "**a", "***x"]
        assert arguments["rest"][0]["$frame"]["n_rows"] == len(two_period)
        assert arguments["rest"][1] == 9
        assert arguments["e"] == 5
        assert ledger.to_dataframe()["n_rows"].iloc[0] == len(two_period)

    def test_positional_only_collision_keeps_both_values(self, two_period, mechanism):
        other = two_period.iloc[:20]
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _PositionalOnly)
            _PositionalOnly().fit(two_period, data=other)
        arguments = ledger.entries[0]["arguments"]
        assert arguments["data"]["$frame"]["n_rows"] == len(two_period)
        assert arguments["**data"]["$frame"]["n_rows"] == 20
        assert "distinct datasets: 2" in ledger.summary()
        # The table reports ``data``, before and after a round trip (JSON
        # sorts keys, which puts ``**data`` first).
        reloaded = FitLedger.from_json(ledger.to_json())
        assert reloaded.verify() is None
        for led in (ledger, reloaded):
            row = led.to_dataframe().iloc[0]
            assert row["n_rows"] == len(two_period)
            assert row["data_fingerprint"] == arguments["data"]["$frame"]["fingerprint"]

    def test_table_frame_order_survives_a_round_trip(self, two_period):
        with FitLedger() as ledger:
            _TwoFrames().fit(two_period.iloc[:30], two_period)
        reloaded = FitLedger.from_json(ledger.to_json())
        for led in (ledger, reloaded):
            assert led.to_dataframe()["n_rows"].iloc[0] == len(two_period)

    @pytest.mark.parametrize("cls", [_PositionalOnlyDefault, _DecoratedPositionalOnly])
    def test_keyword_naming_a_positional_only_parameter(self, two_period, cls):
        # Python binds data= into **kwargs (Signature.bind before 3.12 does not).
        with FitLedger() as ledger:
            cls().fit(data=two_period, **DID)
        assert [e["class_name"] for e in ledger.entries] == [cls.__name__]
        arguments = ledger.entries[0]["arguments"]
        # The decorated fit's reported signature names it ``data``.
        name = "data" if cls is _DecoratedPositionalOnly else "**data"
        assert arguments[name]["$frame"]["n_rows"] == len(two_period)
        assert ledger.to_dataframe()["n_rows"].iloc[0] == len(two_period)

    def test_keyword_past_an_unfilled_positional_only_parameter(self, two_period, mechanism):
        # Python leaves ``other`` and ``data`` at their defaults and passes
        # data= through **kwargs; Signature.bind from 3.12 binds it to ``data``.
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _PositionalOnlySkipped)
            _PositionalOnlySkipped().fit(data=two_period, **DID)
        (entry,) = ledger.entries
        arguments = entry["arguments"]
        assert arguments["other"] is None and arguments["data"] is None
        assert arguments["**data"]["$frame"]["n_rows"] == len(two_period)
        assert ledger.to_dataframe()["n_rows"].iloc[0] == len(two_period)

    def test_table_reports_a_data_keyword_before_other_frames(self, two_period, mechanism):
        # ``data=`` is recorded as ``**data``; the table still reports it, not
        # ``validation`` (which sorts before it by its stored name), before
        # and after a round trip.
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _DataKeywordAndAnother)
            _DataKeywordAndAnother().fit(data=two_period, validation=two_period.iloc[:30], **DID)
        arguments = ledger.entries[0]["arguments"]
        assert arguments["data"] is None
        assert arguments["validation"]["$frame"]["n_rows"] == 30
        fingerprint = arguments["**data"]["$frame"]["fingerprint"]
        reloaded = FitLedger.from_json(ledger.to_json())
        assert reloaded.verify() is None
        for led in (ledger, reloaded):
            row = led.to_dataframe().iloc[0]
            assert row["n_rows"] == len(two_period)
            assert row["data_fingerprint"] == fingerprint

    def test_table_reports_a_data_keyword_before_star_data(self, two_period, mechanism):
        # A ``*data`` parameter records its frames as a list under ``data``;
        # the table still reports the ``data=`` keyword (``**data``), before
        # and after a round trip.
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _StarData)
            _StarData().fit(two_period.iloc[:10], data=two_period, **DID)
        arguments = ledger.entries[0]["arguments"]
        assert [item["$frame"]["n_rows"] for item in arguments["data"]] == [10]
        fingerprint = arguments["**data"]["$frame"]["fingerprint"]
        reloaded = FitLedger.from_json(ledger.to_json())
        assert reloaded.verify() is None
        for led in (ledger, reloaded):
            row = led.to_dataframe().iloc[0]
            assert row["n_rows"] == len(two_period)
            assert row["data_fingerprint"] == fingerprint

    def test_table_reports_a_name_before_star_data_without_a_data_frame(
        self, two_period, mechanism
    ):
        # With no DataFrame passed as ``data``, the frames ``*data`` collects
        # sort by their name like the rest, so ``aux`` comes first, before and
        # after a round trip.
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _StarAux)
            _StarAux().fit(two_period.iloc[:10], aux=two_period, **DID)
        arguments = ledger.entries[0]["arguments"]
        assert [item["$frame"]["n_rows"] for item in arguments["data"]] == [10]
        fingerprint = arguments["aux"]["$frame"]["fingerprint"]
        reloaded = FitLedger.from_json(ledger.to_json())
        assert reloaded.verify() is None
        for led in (ledger, reloaded):
            row = led.to_dataframe().iloc[0]
            assert row["n_rows"] == len(two_period)
            assert row["data_fingerprint"] == fingerprint

    @pytest.mark.skipif(sys.version_info < (3, 14), reason="annotations are deferred from 3.14")
    @pytest.mark.parametrize("name", ["Plain", "Decorated"])
    def test_fit_with_an_annotation_that_is_not_defined(self, two_period, name):
        # Wrapped under the wrapper param; ``Decorated`` is wrapped under both.
        namespace = {"__name__": "_deferred_annotations"}
        exec(_DEFERRED_ANNOTATIONS, namespace)
        cls = namespace[name]
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="FitLedger could not record")
            with FitLedger() as ledger:
                cls().fit(two_period, **DID)
                # Python rejects this call before fit runs: no entry.
                with pytest.raises(TypeError, match="data"):
                    cls().fit()
        (entry,) = ledger.entries
        assert entry["status"] == "ok" and "recorder_error" not in entry
        assert entry["arguments"]["data"]["$frame"]["n_rows"] == len(two_period)

    def test_decorated_keyword_past_an_unfilled_positional_only_parameter(self, two_period):
        # A decorated fit records only what was passed, named by the reported
        # signature, which takes ``data`` by keyword.
        with FitLedger() as ledger:
            _DecoratedPositionalOnlySkipped().fit(data=two_period, **DID)
        (entry,) = ledger.entries
        arguments = entry["arguments"]
        assert arguments["data"]["$frame"]["n_rows"] == len(two_period)
        assert "**data" not in arguments and "other" not in arguments

    def test_keyword_naming_a_positional_only_parameter_without_kwargs(self, two_period, mechanism):
        # Python rejects the call before fit runs, so nothing is recorded.
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _PositionalOnlyNoVarkw)
            with pytest.raises(TypeError, match="positional-only"):
                _PositionalOnlyNoVarkw().fit(data=two_period)
        assert len(ledger) == 0

    def test_varargs_name_is_a_collision(self, two_period, mechanism):
        with FitLedger() as ledger:
            _check_enrolled(mechanism, _Varargs)
            _Varargs().fit(two_period, args=1)
        arguments = ledger.entries[0]["arguments"]
        assert arguments["args"][0]["$frame"]["n_rows"] == len(two_period)
        assert arguments["**args"] == 1

    def test_receiver_in_varargs(self, two_period):
        with FitLedger() as ledger:
            _StarReceiver().fit(two_period, **DID)
        (entry,) = ledger.entries
        assert entry["class_name"] == "_StarReceiver"
        assert entry["arguments"]["args"][0]["$frame"]["n_rows"] == len(two_period)
        assert ledger.to_dataframe()["n_rows"].iloc[0] == len(two_period)

    def test_keyword_receiver(self, two_period):
        estimator = dd.DifferenceInDifferences()
        with FitLedger() as ledger:
            dd.DifferenceInDifferences.fit(self=estimator, data=two_period, **DID)
        (entry,) = ledger.entries
        assert entry["status"] == "ok" and "self" not in entry["arguments"]

    def test_decorated_fit_records_only_what_was_passed(self, two_period):
        with FitLedger() as ledger:
            _Decorated().fit(two_period, **DID)
        (entry,) = ledger.entries
        assert set(entry["arguments"]) == {"data", "outcome", "treatment", "post"}
        assert "recorder_error" not in entry

    def test_decorated_fit_with_an_unknown_keyword(self, two_period):
        with FitLedger() as ledger:
            with pytest.raises(TypeError):
                _Decorated().fit(two_period, extra=1, **DID)
        (entry,) = ledger.entries
        assert entry["status"] == "error"
        assert entry["arguments"]["extra"] == 1  # bound by the decorator's own signature
        assert entry["arguments"]["args"][0]["$frame"]["n_rows"] == len(two_period)

    def test_decorated_fit_whose_own_signature_rejects_the_call(self, two_period):
        # Python rejects the call at the decorator, before fit runs: no entry.
        with FitLedger() as ledger:
            with pytest.raises(TypeError):
                _NarrowDecorated().fit(two_period, covariates=None, **DID)
        assert len(ledger) == 0

    def test_decorated_fit_with_its_own_parameter_order(self, two_period):
        expected = dd.DifferenceInDifferences().fit(two_period, **DID).att
        with FitLedger() as ledger:
            result = _ReorderedDecorated().fit(two_period, "treated", "outcome", "post")
        assert result.att == expected
        (entry,) = ledger.entries
        arguments = entry["arguments"]
        assert (arguments["treatment"], arguments["outcome"]) == ("treated", "outcome")

    @needs_monitoring
    def test_same_arguments_under_both_mechanisms(self, two_period, monkeypatch):
        calls = [
            lambda: _Signature().fit(1, 2, 3, two_period, 9, d=4, z=7, a=10, **{"*x": 8}),
            lambda: _Signature().fit(1, b=2, d=4),
            lambda: _PositionalOnly().fit(two_period, data=1),
            lambda: _PositionalOnlyDefault().fit(data=two_period, **DID),
            lambda: _PositionalOnlySkipped().fit(data=two_period, **DID),
            lambda: _Varargs().fit(two_period, 2, args=3, key=4),
            lambda: dd.DifferenceInDifferences().fit(two_period, **DID),
        ]
        recorded = {}
        for prefer in (False, True):
            monkeypatch.setattr(fit_ledger, "_PREFER_MONITORING", prefer)
            with FitLedger() as ledger:
                for call in calls:
                    call()
            assert all("recorder_error" not in e for e in ledger.entries)
            recorded[prefer] = [list(e["arguments"].items()) for e in ledger.entries]
        assert recorded[True] == recorded[False]


# ---------------------------------------------------------------------------
# The sys.monitoring mechanism (Python 3.12 and later)
# ---------------------------------------------------------------------------


class _Warns(dd.DifferenceInDifferences):
    def fit(self, *args, **kwargs):
        warnings.warn(f"monitoring probe {args[0] if args else ''}", UserWarning, stacklevel=2)
        return "fitted"


class _Gate(dd.DifferenceInDifferences):
    """A fit that blocks until released (events on the class, not a closure)."""

    started = threading.Event()
    release = threading.Event()
    fail = False

    def fit(self, data, **kwargs):
        type(self).started.set()
        assert type(self).release.wait(timeout=30)
        if type(self).fail:
            raise ValueError("gate failed")
        return super().fit(data, **kwargs)

    @classmethod
    def reset(cls, fail=False):
        cls.started = threading.Event()
        cls.release = threading.Event()
        cls.fail = fail


class _Raises(dd.DifferenceInDifferences):
    def fit(self, data, **kwargs):
        raise ValueError("raised in fit")


class _Interrupted(dd.DifferenceInDifferences):
    def fit(self, data, **kwargs):
        raise KeyboardInterrupt


def _quit_on_return(code):
    """A trace function that raises on ``code``'s return event, as pdb's quit does."""

    def local(frame, event, arg):
        if event == "return":
            raise RuntimeError("debugger quit")
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code is code else None

    return tracer


@contextlib.contextmanager
def _traced(tracer):
    """Install ``tracer`` with ``sys.settrace``, then restore the previous one
    (a coverage or debugger hook keeps working for later tests)."""
    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        yield
    finally:
        sys.settrace(previous)


class _RaisingWorker(dd.DifferenceInDifferences):
    """A worker fit that raises once released; run under a quitting tracer, its
    end is hidden from the ledger."""

    started = threading.Event()
    release = threading.Event()

    def fit(self, data, **kwargs):
        type(self).started.set()
        assert type(self).release.wait(timeout=30)
        raise ValueError("worker failed")

    @classmethod
    def reset(cls):
        cls.started = threading.Event()
        cls.release = threading.Event()


def _run_raising_worker(copied, data, kwargs):
    with _traced(_quit_on_return(_RaisingWorker.fit.__code__)):
        try:
            copied.run(_RaisingWorker().fit, data, **kwargs)
        except (RuntimeError, ValueError):
            pass


class _SpawnsRaisingWorker(dd.DifferenceInDifferences):
    """Starts a ``_RaisingWorker`` (busy: part of this fit) in a copied context."""

    copied: "contextvars.Context | None" = None
    thread: "threading.Thread | None" = None

    def fit(self, data, **kwargs):
        cls = type(self)
        cls.copied = contextvars.copy_context()
        cls.thread = threading.Thread(target=_run_raising_worker, args=(cls.copied, data, kwargs))
        cls.thread.start()
        assert _RaisingWorker.started.wait(timeout=30)
        return super().fit(data, **kwargs)


def _strand_raises(data, kwargs):
    """Run ``_Raises().fit`` with its end hidden, as quitting pdb does."""
    with _traced(_quit_on_return(_Raises.fit.__code__)):
        try:
            _Raises().fit(data, **kwargs)
        except (RuntimeError, ValueError):
            pass


class _WrappedParent(dd.DifferenceInDifferences):
    """Wrapped (decorated); strands a nested fit, then copies its context."""

    copied: "contextvars.Context | None" = None

    @functools.wraps(dd.DifferenceInDifferences.fit)
    def fit(self, data, **kwargs):
        result = super().fit(data, **kwargs)
        _strand_raises(data, kwargs)  # no monitored fit starts after this
        type(self).copied = contextvars.copy_context()
        return result


class _OuterOfStranded(dd.DifferenceInDifferences):
    """Strands a fit recorded by its own ledger in a fresh context, then returns."""

    ctx: "contextvars.Context | None" = None
    inner: "FitLedger | None" = None

    def fit(self, data, **kwargs):
        result = super().fit(data, **kwargs)
        cls = type(self)
        cls.ctx = contextvars.Context()
        cls.inner = FitLedger()
        cls.ctx.run(cls.inner.__enter__)
        cls.ctx.run(_strand_raises, data, kwargs)
        return result


class _OuterOfBusyStranded(dd.DifferenceInDifferences):
    """Strands a nested (busy) fit, then returns with no other fit started."""

    def fit(self, data, **kwargs):
        result = super().fit(data, **kwargs)
        _strand_raises(data, kwargs)
        return result


class _OuterOfBusyStranded2(dd.DifferenceInDifferences):
    """Strands a nested fit, then starts another nested fit (which sweeps it)."""

    def fit(self, data, **kwargs):
        _strand_raises(data, kwargs)
        dd.DifferenceInDifferences().fit(data, **kwargs)
        return super().fit(data, **kwargs)


class TestLiveMark:
    """``_live_mark`` sweeps before it trusts a monitored fit's mark."""

    @staticmethod
    def _chain():
        here = threading.get_ident()
        parent = fit_ledger._BusyMark(None, here + 1)  # another thread's fit
        child = fit_ledger._BusyMark(parent, here)
        return parent, child

    @staticmethod
    def _fake_sweep(calls, marks):
        here = threading.get_ident()

        def sweep(frame, deferred):
            calls.append("this thread" if frame is not None else "all threads")
            for mark in marks:
                if frame is None or mark.thread == here:
                    mark.live = False

        return sweep

    def test_sweeps_this_thread_then_all_threads(self, monkeypatch):
        parent, child = self._chain()
        calls = []
        monkeypatch.setattr(fit_ledger, "_sweep_stale", self._fake_sweep(calls, [parent, child]))
        context = contextvars.Context()
        context.run(fit_ledger._BUSY.set, child)
        assert context.run(fit_ledger._live_mark, True) is None
        assert calls == ["this thread", "all threads"]

    def test_caller_that_just_swept_this_thread_skips_it(self, monkeypatch):
        parent, child = self._chain()
        calls = []
        monkeypatch.setattr(fit_ledger, "_sweep_stale", self._fake_sweep(calls, [parent]))
        context = contextvars.Context()
        context.run(fit_ledger._BUSY.set, child)
        assert context.run(fit_ledger._live_mark, False) is child
        assert calls == []

    def test_a_refused_frame_read_keeps_the_mark(self, monkeypatch):
        parent, child = self._chain()
        calls = []
        monkeypatch.setattr(fit_ledger, "_sweep_stale", self._fake_sweep(calls, [parent, child]))

        def refuse(depth=0):
            raise RuntimeError("denied")

        context = contextvars.Context()
        context.run(fit_ledger._BUSY.set, child)
        monkeypatch.setattr(fit_ledger.sys, "_getframe", refuse)
        try:
            assert context.run(fit_ledger._live_mark, True) is child
        finally:
            monkeypatch.undo()
        assert calls == []

    def test_wrapper_marks_are_trusted_without_a_sweep(self, monkeypatch):
        calls = []
        monkeypatch.setattr(fit_ledger, "_sweep_stale", self._fake_sweep(calls, []))
        mark = fit_ledger._BusyMark()
        context = contextvars.Context()
        context.run(fit_ledger._BUSY.set, mark)
        assert context.run(fit_ledger._live_mark, True) is mark
        assert calls == []


def _idle():
    assert fit_ledger._MON_TOOL is None
    assert fit_ledger._MON_OPEN == 0 and fit_ledger._IN_FLIGHT == 0
    assert fit_ledger._STACKS == {} and fit_ledger._CODES == {}
    assert fit_ledger._AGGREGATE_CODES == {}
    assert fit_ledger._INSTALL_COUNT == 0


@needs_monitoring
class TestMonitoring:
    pytestmark = pytest.mark.usefixtures("monitoring_only")

    # -- attribution --------------------------------------------------------

    def test_warning_is_attributed_to_the_caller(self):
        with FitLedger():
            assert _monitored(_Warns)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _Warns().fit()
        assert caught[0].filename == __file__

    def test_module_scoped_error_filter_matches(self):
        with FitLedger():
            with warnings.catch_warnings():
                warnings.filterwarnings("error", category=UserWarning, module=__name__)
                with pytest.raises(UserWarning):
                    _Warns().fit()

    def test_two_call_lines_warn_twice_under_the_default_action(self):
        tag = f"dedup-{id(object())}"
        with FitLedger():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("default")
                _Warns().fit(tag)
                _Warns().fit(tag)
        assert len(caught) == 2

    def test_opening_a_ledger_emits_no_notice(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with FitLedger():
                pass
        assert not [w for w in caught if "FitLedger is open" in str(w.message)]

    # -- classes and saved methods ------------------------------------------

    def test_library_classes_are_untouched(self, two_period):
        original = dd.DifferenceInDifferences.__dict__["fit"]
        with FitLedger() as ledger:
            assert dd.DifferenceInDifferences.__dict__["fit"] is original
            assert _monitored(dd.DifferenceInDifferences)
            dd.DifferenceInDifferences().fit(two_period, **DID)
        assert len(ledger) == 1

    def test_saved_methods_and_aliases(self, two_period):
        saved_before = dd.DifferenceInDifferences().fit
        alias = dd.DifferenceInDifferences.fit
        with FitLedger() as ledger:
            saved_inside = dd.DifferenceInDifferences().fit
            saved_before(two_period, **DID)
            alias(dd.DifferenceInDifferences(), two_period, **DID)
        assert len(ledger) == 2
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            saved_inside(two_period, **DID)
        assert not caught or all("saved while a FitLedger" not in str(w.message) for w in caught)
        assert len(ledger) == 2

    def test_alias_class_is_monitored(self, two_period):
        class Alias(dd.DifferenceInDifferences):
            fit = dd.DifferenceInDifferences.fit

        with FitLedger() as ledger:
            assert _monitored(Alias)
            Alias().fit(two_period, **DID)
        assert [e["class_name"] for e in ledger.entries] == ["Alias"]

    # -- lifecycle ----------------------------------------------------------

    def test_clean_teardown(self, two_period, monkeypatch):
        with FitLedger():
            tool = fit_ledger._MON_TOOL
            codes = list(fit_ledger._CODES.values())
            assert tool is not None and codes
        _idle()
        monitoring = sys.monitoring
        assert monitoring.get_tool(tool) is None
        assert monitoring.get_events(tool) == 0
        assert all(monitoring.get_local_events(tool, code) == 0 for code in codes)

        class Counting(dict):
            calls = 0

            def get(self, *args):
                Counting.calls += 1
                return super().get(*args)

        monkeypatch.setattr(fit_ledger, "_CODES", Counting())
        dd.DifferenceInDifferences().fit(two_period, **DID)
        assert Counting.calls == 0  # no callback ran

    def test_overlapping_ledgers(self, two_period):
        first, second = FitLedger(), FitLedger()
        other = contextvars.Context()
        first.__enter__()
        other.run(second.__enter__)
        first.__exit__(None, None, None)
        assert fit_ledger._MON_TOOL is not None
        other.run(lambda: dd.DifferenceInDifferences().fit(two_period, **DID))
        assert len(second) == 1
        other.run(second.__exit__, None, None, None)
        _idle()

    def _start_gate(self, two_period, fail=False):
        _Gate.reset(fail=fail)
        ctx = contextvars.copy_context()

        def run():
            try:
                _Gate().fit(two_period, **DID)
            except ValueError:
                pass

        thread = threading.Thread(target=ctx.run, args=(run,))
        thread.start()
        assert _Gate.started.wait(timeout=30)
        return ctx, thread

    def _ledger_records(self, ctx, two_period):
        def inside():
            with FitLedger() as fresh:
                dd.DifferenceInDifferences().fit(two_period, **DID)
            return len(fresh)

        return ctx.run(inside) == 1

    def test_drain_keeps_the_tool_until_the_fit_returns(self, two_period):
        with FitLedger() as ledger:
            assert _monitored(_Gate)
            ctx, thread = self._start_gate(two_period)
        assert fit_ledger._MON_TOOL is not None and fit_ledger._IN_FLIGHT == 1
        _Gate.release.set()
        thread.join(timeout=30)
        assert len(ledger) == 0
        _idle()
        assert self._ledger_records(ctx, two_period)  # busy state not stuck

    def test_close_while_the_snapshot_runs(self, two_period, monkeypatch):
        real = fit_ledger._Pending.snapshot
        in_snapshot, resume = threading.Event(), threading.Event()

        def blocking(self, *args, **kwargs):
            in_snapshot.set()
            assert resume.wait(timeout=30)
            return real(self, *args, **kwargs)

        monkeypatch.setattr(fit_ledger._Pending, "snapshot", blocking)
        with FitLedger() as ledger:
            ctx = contextvars.copy_context()
            thread = threading.Thread(
                target=ctx.run, args=(lambda: dd.DifferenceInDifferences().fit(two_period, **DID),)
            )
            thread.start()
            assert in_snapshot.wait(timeout=30)
        assert fit_ledger._MON_TOOL is not None  # the reserved slot keeps it
        resume.set()
        thread.join(timeout=30)
        monkeypatch.setattr(fit_ledger._Pending, "snapshot", real)
        assert len(ledger) == 0
        _idle()
        assert self._ledger_records(ctx, two_period)

    def test_reopen_while_draining(self, two_period):
        with FitLedger():
            ctx, thread = self._start_gate(two_period)
        tool = fit_ledger._MON_TOOL
        with FitLedger() as second:
            assert fit_ledger._MON_TOOL == tool
            _Gate.release.set()
            thread.join(timeout=30)
            assert fit_ledger._MON_TOOL == tool  # the drained return did not tear down
            dd.DifferenceInDifferences().fit(two_period, **DID)
        assert len(second) == 1
        _idle()

    def test_failed_reopen_while_draining(self, two_period, monkeypatch):
        with FitLedger():
            ctx, thread = self._start_gate(two_period)
        code = _Gate.fit.__code__
        tool = fit_ledger._MON_TOOL

        def failing_scan(root):
            raise RuntimeError("scan failed")

        monkeypatch.setattr(fit_ledger, "_all_subclasses", failing_scan)
        with pytest.raises(RuntimeError, match="scan failed"):
            with FitLedger():
                pass
        monkeypatch.undo()
        assert sys.monitoring.get_local_events(tool, code) != 0  # still draining
        _Gate.release.set()
        thread.join(timeout=30)
        _idle()
        assert self._ledger_records(ctx, two_period)

    def test_concurrent_open(self, two_period):
        stop = threading.Event()
        errors = []

        def loop():
            try:
                while not stop.is_set():
                    dd.DifferenceInDifferences().fit(two_period, **DID)
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

        thread = threading.Thread(target=contextvars.Context().run, args=(loop,))
        thread.start()
        try:
            for _ in range(20):
                with FitLedger() as ledger:
                    dd.DifferenceInDifferences().fit(two_period, **DID)
                assert len(ledger) == 1
        finally:
            stop.set()
            thread.join(timeout=30)
        assert not errors
        _idle()

    def test_failed_setup_mid_scan_undoes_everything(self, monkeypatch):
        class Decorated(dd.DifferenceInDifferences):
            @functools.wraps(dd.DifferenceInDifferences.fit)
            def fit(self, *args, **kwargs):
                return super().fit(*args, **kwargs)

        original = Decorated.__dict__["fit"]
        boom = object()
        real_enroll = fit_ledger._enroll
        roster = [dd.DifferenceInDifferences, dd.TwoWayFixedEffects, Decorated, boom]

        def enroll(cls, newly):
            if cls is boom:
                assert len(newly) == 2 and _wrapped(Decorated)
                raise RuntimeError("scan failed")
            return real_enroll(cls, newly)

        monkeypatch.setattr(fit_ledger, "_all_subclasses", lambda root: roster)
        monkeypatch.setattr(fit_ledger, "_enroll", enroll)
        with pytest.raises(RuntimeError, match="scan failed"):
            with FitLedger():
                pass
        assert Decorated.__dict__["fit"] is original
        tool = fit_ledger._TOOL_IDS[0]
        for cls in (dd.DifferenceInDifferences, dd.TwoWayFixedEffects):
            assert sys.monitoring.get_local_events(tool, cls.fit.__code__) == 0
        _idle()

    def test_subclass_defined_while_open_is_enrolled(self, two_period):
        with FitLedger() as ledger:
            # Compiled as module-level code, so its fit is a module-level def.
            namespace = {"dd": dd}
            source = (
                "class Late(dd.DifferenceInDifferences):\n"
                "    def fit(self, data, **kwargs):\n"
                "        return dd.DifferenceInDifferences.fit(self, data, **kwargs)\n"
            )
            exec(compile(source, __file__, "exec"), namespace)
            Late = namespace["Late"]
            assert _monitored(Late)
            Late().fit(two_period, **DID)
        assert [e["class_name"] for e in ledger.entries] == ["Late"]

    def test_tools_taken(self, two_period):
        monitoring = sys.monitoring
        held = []
        try:
            for tool in fit_ledger._TOOL_IDS:
                if monitoring.get_tool(tool) is None:
                    monitoring.use_tool_id(tool, "test")
                    held.append(tool)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with FitLedger() as ledger:
                    assert fit_ledger._MECHANISM == "wrapper"
                    assert _wrapped(dd.DifferenceInDifferences)
                    dd.DifferenceInDifferences().fit(two_period, **DID)
            assert any("FitLedger is open" in str(w.message) for w in caught)
            assert len(ledger) == 1
        finally:
            for tool in held:
                monitoring.free_tool_id(tool)

    def test_first_tool_taken_uses_the_second(self, two_period):
        monitoring = sys.monitoring
        first, second = fit_ledger._TOOL_IDS
        if monitoring.get_tool(first) is not None or monitoring.get_tool(second) is not None:
            pytest.skip("tool ids in use by another tool")
        monitoring.use_tool_id(first, "test")
        try:
            with FitLedger() as ledger:
                assert fit_ledger._MON_TOOL == second
                dd.DifferenceInDifferences().fit(two_period, **DID)
            assert len(ledger) == 1
        finally:
            monitoring.free_tool_id(first)
        _idle()

    # -- fallback classes ---------------------------------------------------

    def test_decorated_subclass_is_wrapped_and_recorded_once(self, two_period):
        with FitLedger() as ledger:
            assert _wrapped(_Decorated) and not _monitored(_Decorated)
            _Decorated().fit(two_period, **DID)
        assert [e["class_name"] for e in ledger.entries] == ["_Decorated"]
        assert not _wrapped(_Decorated)

    def test_shared_code_falls_back(self, two_period):
        def passthrough(function):
            def inner(self, *args, **kwargs):
                return function(self, *args, **kwargs)

            return inner

        def make(value):
            class Built(dd.DifferenceInDifferences):
                def fit(self, data=value, **kwargs):
                    return value

            return Built.fit

        def make_function(value):
            def fit(self, data=value, **kwargs):
                return value

            return fit

        class Closure(dd.DifferenceInDifferences):
            fit = passthrough(dd.DifferenceInDifferences.fit)
            predict = passthrough(dd.DifferenceInDifferences.get_params)

        class Factory(dd.DifferenceInDifferences):
            fit = make(1)
            predict = make(2)

        class FactoryFunction(dd.DifferenceInDifferences):
            fit = make_function(1)
            predict = make_function(2)

        def make_class(label, base):
            class Made(base):
                def fit(self, label=label):
                    return label

            return Made

        # One def makes an estimator's fit and a plain helper's method.
        Made = make_class("fit", dd.DifferenceInDifferences)

        class Helper(Made):
            predict = make_class("predict", object).fit

        with FitLedger() as ledger:
            assert _wrapped(Made) and not _monitored(Made)
            assert Helper().predict() == "predict"
            for cls in (Closure, Factory, FactoryFunction):
                assert _wrapped(cls) and not _monitored(cls)
                cls().predict()
            assert len(ledger) == 0
            Closure().fit(two_period, **DID)
            Factory().fit()
            FactoryFunction().fit()
            assert Helper().fit() == "fit"
        assert [e["class_name"] for e in ledger.entries] == [
            "Closure",
            "Factory",
            "FactoryFunction",
            "Helper",
        ]

    def test_class_defined_in_a_function_is_wrapped_and_recorded(self, two_period):
        class Local(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                return super().fit(data, **kwargs)

        with FitLedger() as ledger:
            assert _wrapped(Local) and not _monitored(Local)
            assert _monitored(UserDiD)
            Local().fit(two_period, **DID)
        assert [e["class_name"] for e in ledger.entries] == ["Local"]

    # -- what monitoring does not record ------------------------------------

    def test_fit_from_a_trace_function_is_not_recorded(self, two_period):
        done = []

        def trigger():
            return None

        def tracer(frame, event, arg):
            if frame.f_code is trigger.__code__ and not done:
                done.append(dd.DifferenceInDifferences().fit(two_period, **DID))
            return None

        with FitLedger() as ledger:
            with _traced(tracer):
                trigger()
            dd.DifferenceInDifferences().fit(two_period, **DID)
        assert done and len(ledger) == 1

    # -- interruption and stranded entries ----------------------------------

    def test_keyboard_interrupt_leaves_no_state(self, two_period):
        with FitLedger() as ledger:
            with pytest.raises(KeyboardInterrupt):
                _Interrupted().fit(two_period, **DID)
            assert fit_ledger._STACKS == {} and fit_ledger._IN_FLIGHT == 0
        (entry,) = ledger.entries
        assert entry["status"] == "error" and "KeyboardInterrupt" in entry["error"]
        _idle()

    def test_stranded_entry_is_swept_and_warned_at_close(self, two_period):
        def late():
            return [w for w in caught if "could not record" in str(w.message)]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with FitLedger() as ledger:
                with _traced(_quit_on_return(_Raises.fit.__code__)):
                    with pytest.raises((RuntimeError, ValueError)):
                        _Raises().fit(two_period, **DID)
                assert fit_ledger._IN_FLIGHT == 1  # its end was never reported
                dd.DifferenceInDifferences().fit(two_period, **DID)  # sweeps it
                assert fit_ledger._IN_FLIGHT == 0
                assert "recorder errors:   1" in ledger.summary()
                assert late() == []  # a sweep never warns
        # The close warns, naming the line that closed the ledger.
        assert [w.filename for w in late()] == [__file__]
        assert [e["class_name"] for e in ledger.entries] == ["DifferenceInDifferences"]
        _idle()

    def test_a_swept_fit_is_freed_outside_the_locks(self, two_period):
        # The stranded fit's frame holds its estimator; the sweep that drops
        # the frame must not free it under the ledger's locks, where a
        # finalizer that waits on a thread opening a ledger would hang.
        outcome = {}

        def worker():
            with FitLedger() as inner:
                dd.DifferenceInDifferences().fit(two_period, **DID)
            outcome["entries"] = len(inner)

        def finalizer(_ref):
            # An empty context: a thread inherits this one where context
            # inheritance is on (free-threaded builds), and nested ledgers raise.
            thread = threading.Thread(target=contextvars.Context().run, args=(worker,))
            thread.start()
            thread.join(timeout=10)
            outcome["joined"] = not thread.is_alive()
            outcome["thread"] = thread

        # The close warns for the stranded fit (its outcome is unknown).
        with pytest.warns(UserWarning, match="could not record"):
            with FitLedger() as ledger:
                estimator = _Raises()
                ref = weakref.ref(estimator, finalizer)
                with _traced(_quit_on_return(_Raises.fit.__code__)):
                    try:
                        estimator.fit(two_period, **DID)
                    except (RuntimeError, ValueError):
                        pass
                del estimator
                assert ref() is not None  # the stranded entry keeps its frame
                dd.DifferenceInDifferences().fit(two_period, **DID)  # sweeps it
                assert ref() is None
        outcome["thread"].join(timeout=30)
        assert outcome == {"joined": True, "entries": 1, "thread": outcome["thread"]}
        assert [e["class_name"] for e in ledger.entries] == ["DifferenceInDifferences"]
        _idle()

    def test_a_sweep_of_every_thread_keeps_no_frame(self, two_period):
        # Closing sweeps every thread from a snapshot of their frames; the
        # snapshot must not outlive the sweep in a reference cycle, which
        # would keep a worker's arguments until cyclic garbage collection.
        panel = two_period.copy()
        ref = weakref.ref(panel)
        _Gate.reset()
        gc.disable()
        try:
            with FitLedger():
                # In a copy of this context: the worker's fit is recorded.
                copied = contextvars.copy_context()
                thread = threading.Thread(target=copied.run, args=(_Gate().fit, panel), kwargs=DID)
                del panel, copied
                thread.start()
                assert _Gate.started.wait(timeout=30)
            _Gate.release.set()
            thread.join(timeout=30)
            assert not thread.is_alive()
            assert ref() is None
        finally:
            gc.enable()
        _idle()

    def test_a_raising_warning_handler_interrupts_only_the_close(self, two_period):
        reached = []

        def handler(message, category, filename, lineno, file=None, line=None):
            if "could not record" in str(message):
                raise KeyboardInterrupt

        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = handler
            with pytest.raises(KeyboardInterrupt):
                with FitLedger() as ledger:
                    with _traced(_quit_on_return(_Raises.fit.__code__)):
                        with pytest.raises((RuntimeError, ValueError)):
                            _Raises().fit(two_period, **DID)
                    dd.DifferenceInDifferences().fit(two_period, **DID)  # sweeps
                    reached.append(len(ledger))  # the fit was not interrupted
            assert reached == [1]
            _idle()  # teardown was done before the warning
            with FitLedger() as again:
                dd.DifferenceInDifferences().fit(two_period, **DID)
        assert len(again) == 1
        _idle()

    def test_stranded_after_the_last_close_releases_the_tool(self, two_period):
        _Gate.reset(fail=True)

        def run():
            with _traced(_quit_on_return(_Gate.fit.__code__)):
                try:
                    _Gate().fit(two_period, **DID)
                except (RuntimeError, ValueError):
                    pass

        with FitLedger() as ledger:
            thread = threading.Thread(target=contextvars.copy_context().run, args=(run,))
            thread.start()
            assert _Gate.started.wait(timeout=30)
            assert fit_ledger._IN_FLIGHT == 1
        assert fit_ledger._MON_TOOL is not None  # draining the worker's fit
        _Gate.release.set()
        thread.join(timeout=30)
        assert not thread.is_alive()
        # The worker's exit swept its stranded fit and released the tool,
        # with no other fit started.
        assert fit_ledger._MON_TOOL is None and fit_ledger._STACKS == {}
        # Swept after its ledger closed: counted, never warned.
        assert len(ledger) == 0 and "recorder errors:   1" in ledger.summary()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with FitLedger():
                pass
        assert not [w for w in caught if "could not record" in str(w.message)]
        _idle()

    def test_thread_exit_does_not_warn_while_the_thread_exits(self, two_period):
        # A handler that joins the worker holds the warnings lock; a warning
        # issued from the worker's exit would wait on it (CPython 3.14).
        _Gate.reset(fail=True)
        outcome = {}

        def run():
            with _traced(_quit_on_return(_Gate.fit.__code__)):
                try:
                    _Gate().fit(two_period, **DID)
                except (RuntimeError, ValueError):
                    pass

        with FitLedger() as ledger:
            thread = threading.Thread(target=contextvars.copy_context().run, args=(run,))
            thread.start()
            assert _Gate.started.wait(timeout=30)

        def handler(message, category, filename, lineno, file=None, line=None):
            if "join probe" in str(message):
                _Gate.release.set()
                thread.join(timeout=10)
                outcome["joined"] = not thread.is_alive()

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                warnings.showwarning = handler
                warnings.warn("join probe", UserWarning)
        finally:
            _Gate.release.set()
        assert outcome == {"joined": True}
        assert "recorder errors:   1" in ledger.summary()
        _idle()  # released at the worker's exit

    def test_thread_exit_sweeps_only_that_threads_fits(self, two_period):
        _Gate.reset()
        outcome = {}

        def run():
            outcome["result"] = dd.DifferenceInDifferences().fit(two_period, **DID)

        def gated():
            try:
                _Gate().fit(two_period, **DID)
            except Exception as exc:  # noqa: BLE001 - reported by the test
                outcome["error"] = exc

        with FitLedger() as ledger:
            assert _monitored(_Gate)
            held = threading.Thread(target=contextvars.copy_context().run, args=(gated,))
            held.start()
            assert _Gate.started.wait(timeout=30)
            try:
                short = threading.Thread(target=contextvars.copy_context().run, args=(run,))
                short.start()
                short.join(timeout=30)
                # Another thread's exit leaves the running fit alone.
                assert fit_ledger._IN_FLIGHT == 1
            finally:
                _Gate.release.set()
                held.join(timeout=30)
        assert "error" not in outcome and "result" in outcome
        assert [e["class_name"] for e in ledger.entries] == [
            "DifferenceInDifferences",
            "_Gate",
        ]
        _idle()

    def test_recorder_error_is_delivered_outside_the_locks(self, two_period):
        outcome = {}

        def open_elsewhere():
            with FitLedger():
                pass
            outcome["opened"] = True

        def handler(message, category, filename, lineno, file=None, line=None):
            if "could not record" in str(message):
                worker = threading.Thread(target=contextvars.Context().run, args=(open_elsewhere,))
                worker.start()
                worker.join(timeout=10)
                outcome["joined"] = not worker.is_alive()

        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = handler
            with FitLedger():
                with _traced(_quit_on_return(_Raises.fit.__code__)):
                    with pytest.raises((RuntimeError, ValueError)):
                        _Raises().fit(two_period, **DID)
                dd.DifferenceInDifferences().fit(two_period, **DID)  # sweeps
            # The close warns, with the ledger's locks released.
        assert outcome == {"opened": True, "joined": True}
        _idle()

    # -- stranded fits and busy state ----------------------------------------

    def test_outer_fit_is_recorded_when_an_inner_fit_is_stranded(self, two_period):
        with _quiet(), FitLedger() as outer:
            assert _monitored(_OuterOfStranded)
            _OuterOfStranded().fit(two_period, **DID)
            _OuterOfStranded.ctx.run(_OuterOfStranded.inner.__exit__, None, None, None)
        assert [(e["class_name"], e["status"]) for e in outer.entries] == [
            ("_OuterOfStranded", "ok")
        ]
        assert "recorder errors:   0" in outer.summary()
        inner = _OuterOfStranded.inner
        assert len(inner) == 0 and "recorder errors:   1" in inner.summary()
        _idle()

    def test_outer_fit_is_recorded_when_a_nested_fit_is_stranded(self, two_period):
        with _quiet(), FitLedger() as ledger:
            assert _monitored(_OuterOfBusyStranded)
            _OuterOfBusyStranded().fit(two_period, **DID)
        assert [(e["class_name"], e["status"]) for e in ledger.entries] == [
            ("_OuterOfBusyStranded", "ok")
        ]
        assert "recorder errors:   0" in ledger.summary()
        _idle()

    def test_stranded_nested_fit_keeps_its_outer_fit_busy(self, two_period):
        with _quiet(), FitLedger() as ledger:
            assert _monitored(_OuterOfBusyStranded2)
            _OuterOfBusyStranded2().fit(two_period, **DID)
        assert [e["class_name"] for e in ledger.entries] == ["_OuterOfBusyStranded2"]
        _idle()

    @pytest.mark.parametrize("path", ["monitored", "wrapped", "helper"])
    @pytest.mark.parametrize("worker", ["busy", "recorded"])
    def test_fit_stranded_in_another_thread_leaves_its_context_free(
        self, two_period, cs_event_study, path, worker
    ):
        calls = {
            "monitored": lambda: dd.DifferenceInDifferences().fit(two_period, **DID),
            "wrapped": lambda: _Decorated().fit(two_period, **DID),
            "helper": lambda: dd.compute_pretrends_power(cs_event_study),
        }
        names = {
            "monitored": "DifferenceInDifferences",
            "wrapped": "_Decorated",
            "helper": "PreTrendsPower",
        }
        _RaisingWorker.reset()
        thread = None
        with _quiet(), FitLedger() as ledger:
            try:
                if worker == "busy":
                    assert _monitored(_SpawnsRaisingWorker)
                    _SpawnsRaisingWorker().fit(two_period, **DID)
                    copied, thread = _SpawnsRaisingWorker.copied, _SpawnsRaisingWorker.thread
                else:
                    copied = contextvars.copy_context()
                    thread = threading.Thread(
                        target=_run_raising_worker, args=(copied, two_period, DID)
                    )
                    thread.start()
                    assert _RaisingWorker.started.wait(timeout=30)
            finally:
                _RaisingWorker.release.set()
                if thread is not None:
                    thread.join(timeout=30)
            assert not thread.is_alive()
            copied.run(calls[path])
        expected = ["_SpawnsRaisingWorker"] if worker == "busy" else []
        assert [e["class_name"] for e in ledger.entries] == expected + [names[path]]
        errors = 1 if worker == "recorded" else 0
        assert f"recorder errors:   {errors}" in ledger.summary()
        _idle()

    @pytest.mark.parametrize("path", ["wrapped", "helper"])
    def test_fit_stranded_inside_a_wrapped_fit_leaves_its_context_free(
        self, two_period, cs_event_study, path
    ):
        calls = {
            "wrapped": lambda: _Decorated().fit(two_period, **DID),
            "helper": lambda: dd.compute_pretrends_power(cs_event_study),
        }
        names = {"wrapped": "_Decorated", "helper": "PreTrendsPower"}
        with _quiet(), FitLedger() as ledger:
            _WrappedParent().fit(two_period, **DID)
            assert _wrapped(_WrappedParent)
            _WrappedParent.copied.run(calls[path])
        assert [e["class_name"] for e in ledger.entries] == ["_WrappedParent", names[path]]
        _idle()

    _DENIED_FRAMES = textwrap.dedent("""
        import sys
        import diff_diff as dd
        from diff_diff import fit_ledger

        fit_ledger._PREFER_MONITORING = True
        deny = [False]

        def hook(event, args):
            if deny[0] and event in ("sys._getframe", "sys._current_frames"):
                raise RuntimeError("denied")

        sys.addaudithook(hook)

        class Plain(dd.DifferenceInDifferences):
            def fit(self, value):
                return value * 2

        with dd.FitLedger() as ledger:
            deny[0] = True
            result = Plain().fit(21)
            deny[0] = False
        assert result == 42, result
        assert len(ledger) == 0, ledger.entries
        assert fit_ledger._MON_TOOL is None and fit_ledger._IN_FLIGHT == 0

        # Reads refused from inside the fit through the close: the end is
        # hidden, and the next open and close release what it held.
        class DeniesInside(dd.DifferenceInDifferences):
            def fit(self, value):
                deny[0] = True
                return value * 2

        with dd.FitLedger() as ledger:
            result = DeniesInside().fit(21)
        stranded = [e.frame.f_code for s in fit_ledger._STACKS.values() for e in s]
        assert stranded == [DeniesInside.fit.__code__], stranded
        assert fit_ledger._MON_TOOL is not None and fit_ledger._IN_FLIGHT == 1
        deny[0] = False
        assert result == 42, result
        assert len(ledger) == 0, ledger.entries
        with dd.FitLedger():
            pass
        assert fit_ledger._MON_TOOL is None and fit_ledger._IN_FLIGHT == 0
        assert not fit_ledger._STACKS
        print("ok")
        """)

    def test_denied_frame_access_leaves_the_fit_alone(self):
        done = subprocess.run(
            [sys.executable, "-c", self._DENIED_FRAMES],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert done.stdout.strip().endswith("ok")


# ---------------------------------------------------------------------------
# LinearRegression
# ---------------------------------------------------------------------------


def _rows(n=40):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(n, 2))
    return X, 1.0 + X @ np.array([0.5, -0.25]) + rng.normal(size=n)


class TestLinearRegression:
    pytestmark = pytest.mark.usefixtures("mechanism")

    def test_one_entry_per_user_call(self, mechanism):
        X, y = _rows()
        plain = dd.LinearRegression(vcov_type="hc2").fit(X, y, df_adjustment=1)
        with FitLedger() as ledger:
            _check_enrolled(mechanism, dd.LinearRegression)
            fitted = dd.LinearRegression(vcov_type="hc2").fit(X, y, df_adjustment=1)
        np.testing.assert_allclose(fitted.coefficients_, plain.coefficients_, rtol=1e-12)
        (entry,) = ledger.entries
        assert entry["class_name"] == "LinearRegression"
        assert (entry["kind"], entry["status"], entry["source"]) == ("estimator", "ok", "fit")
        assert entry["params"]["vcov_type"] == "hc2"
        assert entry["arguments"]["df_adjustment"] == 1
        assert entry["arguments"]["X"]["array"]["shape"] == [40, 2]
        inferences = [fitted.get_inference(i) for i in range(3)]
        assert entry["result"] == {
            "vector": True,
            "n": 3,
            "coefficients": {
                "key": [0, 1, 2],
                "estimate": fitted.coefficients_.tolist(),
                "se": [fitted.get_se(i) for i in range(3)],
                "p_value": [inf.p_value for inf in inferences],
                "conf_int_lower": [inf.conf_int[0] for inf in inferences],
                "conf_int_upper": [inf.conf_int[1] for inf in inferences],
            },
        }
        assert "recorder_error" not in entry
        assert ledger.to_dataframe()["n_coefficients"].tolist() == [3]
        assert FitLedger.from_json(ledger.to_json()).verify() is None

    def test_an_se_that_is_rounding_residue(self):
        # One cluster per arm: the cluster scores sum to zero, and get_se() is NaN.
        arm = np.repeat([0.0, 1.0], 50)
        y = 2 * arm + np.random.default_rng(0).normal(size=100)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with FitLedger() as ledger:
                fitted = dd.LinearRegression(cluster_ids=arm.astype(int)).fit(arm[:, None], y)
        # Recording must not emit get_inference()'s rounding-residue warning.
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert np.isnan([fitted.get_se(0), fitted.get_se(1)]).all()
        (entry,) = ledger.entries
        assert entry["result"]["coefficients"] == {
            "key": [0, 1],
            "estimate": fitted.coefficients_.tolist(),
            "se": [{"$float": "nan"}] * 2,
            "p_value": [{"$float": "nan"}] * 2,
            "conf_int_lower": [{"$float": "nan"}] * 2,
            "conf_int_upper": [{"$float": "nan"}] * 2,
        }
        assert "recorder_error" not in entry

    def test_fits_inside_estimators_are_not_recorded(self, two_period, staggered):
        with _quiet(), FitLedger() as ledger:
            dd.DifferenceInDifferences().fit(two_period, **DID)
            dd.SunAbraham().fit(staggered, **STAG)
        assert [e["class_name"] for e in ledger.entries] == [
            "DifferenceInDifferences",
            "SunAbraham",
        ]

    @pytest.mark.parametrize(
        "form",
        [
            np.asarray,
            list,
            tuple,
            pd.Series,
            lambda v: pd.Series(v, dtype="category"),
            pd.Categorical,
            pd.Index,
            lambda v: pd.array(v, dtype="Float64"),
        ],
        ids=[
            "array", "list", "tuple", "series", "categorical series", "categorical",
            "index", "extension",
        ],  # fmt: skip
    )
    def test_no_row_value_is_stored(self, form):
        X, y = _rows()
        marked = y.copy()
        marked[7] = 12345.678
        weights = np.ones(40)
        weights[3] = 1.2345678
        with _quiet(), FitLedger() as ledger:
            try:
                dd.LinearRegression(
                    weights=form(weights), cluster_ids=form(np.arange(40.0) + 0.987654)
                ).fit(X.tolist(), form(marked), cluster_ids=form(np.arange(40.0) + 0.456789))
            except Exception:  # noqa: BLE001 - a form that fit refuses is recorded all the same
                pass
        (entry,) = ledger.entries
        stored = json.dumps([entry["params"], entry["arguments"], entry.get("result")])
        for number in ("12345.678", "1.2345678", "7.987654", "7.456789", repr(float(X[0, 0]))):
            assert number not in stored
        assert "not recordable" not in stored

    def test_categorical_series_of_a_successful_fit(self):
        X, y = _rows()
        names = pd.Series([f"person-{i // 4}" for i in range(40)], dtype="category")
        with FitLedger() as ledger:
            dd.LinearRegression(cluster_ids=names).fit(X, pd.Series(y, dtype="category"))
            dd.LinearRegression().fit(X, y, cluster_ids=names)
        assert [e["status"] for e in ledger.entries] == ["ok", "ok"]
        text = ledger.to_json()
        assert "person-" not in text and not any(repr(float(v)) in text for v in y)
        assert "recorder_error" not in ledger.entries[0]

    def test_series_with_a_multiindex(self):
        X, y = _rows()
        index = pd.MultiIndex.from_product([range(10), range(4)])
        with FitLedger() as ledger:
            dd.LinearRegression().fit(X, pd.Series(y, index=index))
            dd.LinearRegression().fit(X, y)
        one, two = ledger.entries
        assert "recorder_error" not in one
        assert one["arguments"]["y"] == two["arguments"]["y"]  # fit ignores the index

    def test_no_row_value_of_a_survey_design_is_stored(self):
        X, y = _rows()
        frame = pd.DataFrame({"w": np.linspace(1.0, 2.0, 40), "psu": np.arange(40) // 4})
        resolved = dd.SurveyDesign(weights="w", psu="psu").resolve(frame)
        with _quiet(), FitLedger() as ledger:
            dd.LinearRegression(survey_design=resolved).fit(X, y)
        (entry,) = ledger.entries
        fields = entry["params"]["survey_design"]["fields"]
        assert fields["weights"]["array"]["shape"] == [40]
        assert fields["psu"]["array"]["shape"] == [40]
        assert "recorder_error" not in entry

    def test_other_array_likes_are_left_to_the_fit(self):
        """Not stored, and not converted: ``__array__`` is the user's code."""

        @dataclasses.dataclass
        class Weights:
            first: float
            second: float
            third: float
            conversions: int = 0

            def __len__(self):
                return 3

            def __array__(self, dtype=None, copy=None):
                self.conversions += 1
                return np.array([self.first, self.second, self.third], dtype=dtype)

        X, y = np.array([[0.0], [1.0], [3.0]]), np.array([1.0, 2.0, 5.0])
        plain, watched = (Weights(1.234567, 2.345678, 3.456789) for _ in range(2))
        expected = dd.LinearRegression(weights=plain).fit(X, y)
        with _quiet(), FitLedger() as ledger:
            fitted = dd.LinearRegression(weights=watched).fit(X, y)
        np.testing.assert_allclose(fitted.coefficients_, expected.coefficients_, rtol=1e-12)
        assert watched.conversions == plain.conversions
        (entry,) = ledger.entries
        assert entry["status"] == "ok" and "recorder_error" in entry
        assert entry["params"]["weights"] == ["<not recordable>", "Weights"]
        assert not any(v in ledger.to_json() for v in ("1.234567", "2.345678", "3.456789"))

    @pytest.mark.parametrize("base", [list, pd.Series, np.ndarray], ids=lambda b: b.__name__)
    def test_subclasses_of_known_containers_are_left_to_the_fit(self, base):
        """Reading one could change what the fit then sees."""
        reads = []

        class Weights(base):
            def __array__(self, dtype=None, copy=None):
                reads.append(1)
                last = 1.0 if len(reads) == 1 else 10.0
                return np.array([1.0] * 5 + [last], dtype=dtype)

        ones = np.ones(6)
        weights = ones.view(Weights) if base is np.ndarray else Weights(ones)
        X, y = np.arange(6.0)[:, None], np.array([0.0, 1.0, 2.0, 3.0, 4.0, 12.0])
        with _quiet(), FitLedger() as ledger:
            fitted = dd.LinearRegression(weights=weights).fit(X, y)
        np.testing.assert_allclose(fitted.coefficients_[1], 2.0)
        np.testing.assert_allclose(fitted.get_se(1), 0.6914443, rtol=1e-6)
        (entry,) = ledger.entries
        assert entry["params"]["weights"] == ["<not recordable>", "Weights"]
        assert "recorder_error" in entry

    @pytest.mark.parametrize("outer", [list, tuple, lambda v: pd.Series(v, dtype=object)])
    def test_objects_inside_a_container_are_left_to_the_fit(self, outer):
        calls = []

        class Cell:
            def __float__(self):
                calls.append("float")
                return 1.0

            def __repr__(self):
                calls.append("repr")
                return "1.234567"

        y = outer([0.0, 1.0, 2.0, Cell()])
        record = fit_ledger._row_data_record(y)
        assert isinstance(record, fit_ledger._Gap)
        nested = fit_ledger._row_data_record([[0.0, 1.0], [2.0, Cell()]])
        assert isinstance(nested, fit_ledger._Gap)
        frame = fit_ledger._row_data_record(pd.DataFrame({"a": [0.0, Cell()]}))
        assert isinstance(frame, fit_ledger._Gap)
        assert calls == []

    def test_number_subclass_as_a_setting_is_left_to_the_fit(self):
        """Converting it in the ledger would change the cutoff the fit uses."""

        class Cutoff(float):
            conversions = 0

            def __float__(self):
                self.conversions += 1
                return 0.25 if self.conversions <= 2 else 2.0

        X, y = np.arange(6.0)[:, None], np.array([0.0, 1.0, 2.0, 3.0, 4.0, 12.0])
        coords = np.column_stack([np.arange(6.0), np.zeros(6)])
        plain, watched = Cutoff(1.0), Cutoff(1.0)

        def fit(cutoff):
            return dd.LinearRegression(
                vcov_type="conley",
                conley_coords=coords,
                conley_cutoff_km=cutoff,
                conley_metric="euclidean",
            ).fit(X, y)

        with _quiet():
            expected = fit(plain)
            with FitLedger() as ledger:
                fitted = fit(watched)
        assert fitted.get_se(1) == expected.get_se(1)
        assert watched.conversions == plain.conversions > 0
        (entry,) = ledger.entries
        assert entry["params"]["conley_cutoff_km"] == ["<not recordable>", "Cutoff"]
        assert "recorder_error" in entry

    def test_custom_objects_in_a_sparse_array_are_left_to_the_fit(self):
        calls = []

        class Fill(float):
            def __float__(self):
                calls.append("float")
                return 1.0

            def __array__(self, dtype=None, copy=None):
                calls.append("array")
                return np.array(1.0, dtype=dtype)

        values = np.array([2.0, 2.0, 1.0])
        filled = pd.arrays.SparseArray(values, fill_value=Fill(1.0))
        stored = pd.arrays.SparseArray(np.array([0, Fill(2.0), 0], dtype=object), fill_value=0)
        calls.clear()
        for sparse in (filled, stored):
            for value in (sparse, pd.Series(sparse), pd.DataFrame({"a": sparse})):
                assert isinstance(fit_ledger._row_data_record(value), fit_ledger._Gap)
        assert calls == []
        ordinary = pd.arrays.SparseArray(values, fill_value=2.0)
        for value in (ordinary, pd.Series(ordinary), pd.Index(ordinary)):
            assert fit_ledger._row_data_record(value)["array"]["shape"] == [3]

    @pytest.mark.parametrize(
        "value", [True, 3, 0.5, np.float32(0.5), np.int64(3), np.bool_(True), np.inf, "hc1", None]
    )
    def test_ordinary_settings_keep_their_value(self, value):
        assert fit_ledger._row_data_record(value) == fit_ledger._to_json(value)

    @pytest.mark.parametrize("gap", ["X", "y"])
    def test_no_dataset_when_one_side_is_not_recordable(self, gap):
        """A DataFrame ``X`` alone does not identify the data."""
        X, y = _rows()
        rows = {"X": pd.DataFrame(X, columns=["a", "b"]), "y": y}
        if gap == "y":
            rows["y"] = memoryview(y)
        else:
            rows["X"] = memoryview(X.copy())
            rows["y"] = pd.Series(y)
        with _quiet(), FitLedger() as ledger:
            dd.LinearRegression().fit(**rows)
        for view in (ledger, FitLedger.from_json(ledger.to_json())):
            assert view.to_dataframe()["data_fingerprint"].isna().all()
            assert re.search(r"distinct datasets: +0\b", view.summary())
            assert view.verify() is None

    def test_each_parameter_is_digested_once(self, monkeypatch):
        X, y = _rows()
        shapes = []
        original = fit_ledger._array_record
        monkeypatch.setattr(
            fit_ledger, "_array_record", lambda v: shapes.append(v.shape) or original(v)
        )
        with FitLedger():
            dd.LinearRegression(weights=np.ones(40)).fit(X, y)
        assert sorted(shapes) == [(40,), (40,), (40, 2)]

    def test_fields_of_an_unknown_dataclass_are_not_stored(self):
        @dataclasses.dataclass
        class Rows:
            first: float

        X, y = _rows()
        with _quiet(), FitLedger() as ledger:
            with pytest.raises(Exception):
                dd.LinearRegression().fit(X, Rows(1.234567))
        (entry,) = ledger.entries
        assert entry["arguments"]["y"] == ["<not recordable>", "Rows"]
        assert "recorder_error" in entry

    def test_values_that_are_not_rows_or_settings_are_marked(self):
        X, y = _rows()
        with _quiet(), FitLedger() as ledger:
            with pytest.raises(Exception):
                dd.LinearRegression().fit({"a": [12345.678]}, y)
        (entry,) = ledger.entries
        assert entry["arguments"]["X"] == ["<not recordable>", "dict"]
        assert "recorder_error" in entry

    def test_frame_rows_are_matched_by_position(self):
        """Reordering ``X`` against ``y`` changes the fit, so it changes the entry."""
        X, y = _rows()
        frame = pd.DataFrame(X, columns=["a", "b"])
        with FitLedger() as ledger:
            first = dd.LinearRegression().fit(frame, y)
            second = dd.LinearRegression().fit(frame.iloc[::-1], y)
        assert not np.allclose(first.coefficients_, second.coefficients_)
        one, two = (e["arguments"]["X"]["$frame"] for e in ledger.entries)
        assert one["fingerprint"] != two["fingerprint"]
        assert one["columns"] == ["a", "b"]
        table = ledger.to_dataframe()
        assert table["data_fingerprint"].nunique() == 2
        assert table["n_rows"].tolist() == [40, 40]
        assert re.search(r"distinct datasets: +2\b", ledger.summary())

    def test_columns_with_other_labels_are_another_dataset(self):
        X, y = _rows()
        with _quiet(), FitLedger() as ledger:
            for breaks in ([0, 1, 2], [3, 4, 5]):
                labels = pd.IntervalIndex.from_breaks(breaks)
                dd.LinearRegression().fit(pd.DataFrame(X, columns=labels), y)
        assert ledger.to_dataframe()["data_fingerprint"].nunique() == 2

    def test_arrays_count_as_one_dataset(self):
        X, y = _rows()
        with FitLedger() as ledger:
            dd.LinearRegression().fit(X, y)
            dd.LinearRegression(vcov_type="hc2").fit(X, y)
        for view in (ledger, FitLedger.from_json(ledger.to_json())):
            table = view.to_dataframe()
            assert table["data_fingerprint"].notna().all()
            assert table["data_fingerprint"].nunique() == 1
            assert table["n_rows"].tolist() == [40, 40]
            assert re.search(r"distinct datasets: +1\b", view.summary())
            assert view.verify() is None

    def test_entry_for_a_refitted_object_is_the_latest(self):
        X, y = _rows()
        with FitLedger() as ledger:
            reg = dd.LinearRegression().fit(X, y)
            assert ledger.entry_for(reg)["seq"] == 0
            reg.fit(X[:30], y[:30])
        entry = ledger.entry_for(reg)
        assert entry["seq"] == 1
        assert entry["arguments"]["y"]["array"]["shape"] == [30]

    def test_failed_fit(self):
        X, y = _rows()
        with FitLedger() as ledger:
            with pytest.raises(ValueError):
                dd.LinearRegression().fit(X, y[:10])
        (entry,) = ledger.entries
        assert entry["status"] == "error" and "result" not in entry

    def test_failed_fit_keeps_row_values_only_in_its_message(self):
        """The message is the library's own text and may quote a unit."""
        X, y = _rows()
        units = [f"person-{i // 2}" for i in range(40)]
        with FitLedger() as ledger:
            with pytest.raises(ValueError, match="person-"):
                dd.LinearRegression(
                    vcov_type="conley",
                    conley_coords=np.zeros((40, 2)),
                    conley_cutoff_km=10.0,
                    conley_time=np.arange(40) % 2,
                    conley_unit=np.array(units),
                    conley_lag_cutoff=1,
                    cluster_ids=np.arange(40),
                ).fit(X, y)
        (entry,) = json.loads(ledger.to_json())["entries"]
        assert "person-" in entry.pop("error")
        assert "person-" not in json.dumps(entry)

    def test_subclass_with_a_narrower_constructor(self):
        """The settings it fits with are recorded, not only its arguments."""

        class Narrow(dd.LinearRegression):
            family = "hc1"

            def __init__(self, alpha=0.05, **options):
                super().__init__(alpha=alpha, vcov_type=self.family, **options)

        X, y = _rows()
        with FitLedger() as ledger:
            Narrow().fit(X, y)
            Narrow.family = "hc3"
            Narrow(weights=np.full(40, 1.2345678)).fit(X, y)
        one, two = ledger.entries
        assert [e["params"]["vcov_type"] for e in (one, two)] == ["hc1", "hc3"]
        assert one["params"]["weights"] is None
        assert two["params"]["weights"]["array"]["shape"] == [40]
        assert "recorder_error" not in one and "recorder_error" not in two

    def test_user_subclass_leaves_one_entry(self):
        X, y = _rows()
        with FitLedger() as ledger:
            UserRegression(alpha=0.1).fit(X, y)
        (entry,) = ledger.entries
        assert entry["class_name"] == "UserRegression"
        assert entry["params"]["alpha"] == 0.1

    def test_restored_after_close(self):
        original = dd.LinearRegression.__dict__["fit"]
        with FitLedger():
            pass
        assert dd.LinearRegression.__dict__["fit"] is original
        assert not _monitored(dd.LinearRegression)


# ---------------------------------------------------------------------------
# Closing by hand
# ---------------------------------------------------------------------------


class TestExtraClose:
    pytestmark = pytest.mark.usefixtures("mechanism")

    def _other_still_records(self, two_period, extra_close):
        """Open a ledger, run ``extra_close`` in another context, then fit."""
        with FitLedger() as ledger:
            contextvars.Context().run(extra_close)
            dd.DifferenceInDifferences().fit(two_period, **DID)
        return len(ledger) == 1

    def test_closed_twice(self, two_period):
        def extra_close():
            other = FitLedger()
            other.__enter__()
            other.__exit__(None, None, None)
            other.__exit__(None, None, None)

        assert self._other_still_records(two_period, extra_close)

    def test_closed_without_being_opened(self, two_period):
        assert self._other_still_records(two_period, lambda: FitLedger().__exit__(None, None, None))

    def test_loaded_ledger_closed(self, two_period):
        with FitLedger() as source:
            pass
        loaded = FitLedger.from_json(source.to_json())
        assert self._other_still_records(two_period, lambda: loaded.__exit__(None, None, None))

    def test_a_close_before_opening_does_not_end_the_ledger(self, two_period):
        ledger = FitLedger()
        ledger.__exit__(None, None, None)
        with ledger:
            dd.DifferenceInDifferences().fit(two_period, **DID)
        assert len(ledger) == 1

    def test_ledgers_closed_from_another_context_are_released(self, two_period):
        """The context they were opened in must not keep them alive."""
        closed = []
        other = FitLedger()
        context = contextvars.Context()
        context.run(other.__enter__)
        for _ in range(5):
            with FitLedger() as ledger:
                contextvars.Context().run(ledger.__exit__, None, None, None)
            closed.append(weakref.ref(ledger))
        for _ in range(5):  # never closed in the context that opened them
            ledger = FitLedger()
            ledger.__enter__()
            contextvars.Context().run(ledger.__exit__, None, None, None)
            closed.append(weakref.ref(ledger))
        with FitLedger() as ledger:
            pass
        del ledger
        gc.collect()
        assert [ref() for ref in closed] == [None] * 10
        assert fit_ledger._ACTIVE.get() is None
        context.run(lambda: dd.DifferenceInDifferences().fit(two_period, **DID))
        context.run(other.__exit__, None, None, None)
        assert len(other) == 1

    def test_late_exit_does_not_close_the_next_ledger(self, two_period):
        first, second = FitLedger(), FitLedger()
        first.__enter__()
        contextvars.Context().run(first.__exit__, None, None, None)
        with second:
            first.__exit__(None, None, None)
            dd.DifferenceInDifferences().fit(two_period, **DID)
        assert len(second) == 1


# ---------------------------------------------------------------------------
# Per-coefficient results (vector results)
# ---------------------------------------------------------------------------


class _Returns(dd.DifferenceInDifferences):
    """A user estimator whose fit returns ``_Returns.value``."""

    value = None

    def fit(self, data=None):
        return _Returns.value


class _Uses(dd.DifferenceInDifferences):
    """A user estimator that takes an earlier result and returns nothing."""

    def fit(self, results):
        return None


class _PassesOn(dd.DifferenceInDifferences):
    """A user estimator whose fit returns the result it is given."""

    def fit(self, results):
        return results


def _surface(event_time, **overrides):
    n = len(event_time)
    columns = dict(
        event_time=np.asarray(event_time),
        att=np.arange(n, dtype=float),
        se=np.full(n, 0.5),
        t_stat=np.full(n, 2.0),
        p_value=np.full(n, 0.05),
        conf_int_lower=np.arange(n, dtype=float) - 1,
        conf_int_upper=np.arange(n, dtype=float) + 1,
        is_reference=np.zeros(n, dtype=bool),
        n=np.full(n, np.nan),
    )
    columns.update(overrides)
    return dd.EventStudyResults(**columns)


def _coefficients_of(entry):
    return _from_json(entry["result"]["coefficients"])


class TestCoefficients:
    pytestmark = pytest.mark.usefixtures("mechanism")

    def test_keys_in_a_repeated_hour_keep_their_instants(self):
        from zoneinfo import ZoneInfo  # pandas 1.5 resolves a zone name through pytz

        zone = ZoneInfo("America/New_York")
        early = pd.Timestamp("2024-11-03 05:00", tz="UTC").tz_convert(zone)
        late = pd.Timestamp("2024-11-03 06:00", tz="UTC").tz_convert(zone)
        record = fit_ledger._coefficients(
            np.array([early, late], dtype=object), {"estimate": [1.0, 2.0]}
        )
        first, second = (pd.Timestamp(key["$value"][1]) for key in record["key"])
        assert first == early and second == late  # the same instants

    def test_event_study_helper_adds_the_surface(self, staggered):
        with _quiet(), FitLedger() as ledger:
            surface = dd.event_study(staggered, **STAG, estimator="CallawaySantAnna")
        (entry,) = ledger.entries
        assert isinstance(entry["result"]["att"], float)  # the scalar headline stays
        coefficients = _coefficients_of(entry)
        assert coefficients["key"] == [int(e) for e in surface.event_time]
        np.testing.assert_array_equal(np.array(coefficients["estimate"], dtype=float), surface.att)
        np.testing.assert_array_equal(np.array(coefficients["se"], dtype=float), surface.se)
        np.testing.assert_array_equal(
            np.array(coefficients["conf_int_upper"], dtype=float), surface.conf_int_upper
        )
        assert "recorder_error" not in entry

    def test_heterogeneous_adoption_event_study(self):
        rng = np.random.default_rng(29)
        rows = []
        for i in range(150):
            dose = rng.uniform(0.1, 2.0)
            for t in range(5):
                d_it = dose if t >= 2 else 0.0
                rows.append((i, t, d_it, 1.2 * d_it + rng.normal(), 2))
        panel = pd.DataFrame(rows, columns=["unit", "period", "dose", "outcome", "ft"])
        with _quiet(), FitLedger() as ledger:
            res = dd.HeterogeneousAdoptionDiD().fit(
                panel, outcome="outcome", dose="dose", time="period", unit="unit", first_treat="ft"
            )
        coefficients = _coefficients_of(ledger.entries[0])
        assert coefficients["key"] == [int(e) for e in res.event_times]
        for name, column in (
            ("estimate", res.att),
            ("se", res.se),
            ("p_value", res.p_value),
            ("conf_int_lower", res.conf_int_low),
            ("conf_int_upper", res.conf_int_high),
        ):
            np.testing.assert_array_equal(np.array(coefficients[name], dtype=float), column)

    def test_rank_deficient_regression_keeps_nan(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=60)
        X = np.column_stack([x, 2 * x, rng.normal(size=60)])
        y = X[:, 0] + rng.normal(size=60)
        with _quiet(), FitLedger() as ledger:
            fitted = dd.LinearRegression().fit(X, y)
        coefficients = _coefficients_of(ledger.entries[0])
        dropped = [i for i, c in enumerate(fitted.coefficients_) if np.isnan(c)]
        assert dropped
        for i in dropped:
            for field in ("estimate", "se", "p_value", "conf_int_lower", "conf_int_upper"):
                assert np.isnan(coefficients[field][i])
        assert set(coefficients) == {
            "key",
            "estimate",
            "se",
            "p_value",
            "conf_int_lower",
            "conf_int_upper",
        }
        kept = [i for i in range(len(fitted.coefficients_)) if i not in dropped]
        for i in kept:
            inf = fitted.get_inference(i)
            assert coefficients["p_value"][i] == pytest.approx(inf.p_value)
            assert coefficients["conf_int_lower"][i] == pytest.approx(inf.conf_int[0])
            assert coefficients["conf_int_upper"][i] == pytest.approx(inf.conf_int[1])

    def test_regression_keeps_the_first_200(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(400, 250))
        y = X[:, 0] + rng.normal(size=400)
        with _quiet(), FitLedger() as ledger:
            fitted = dd.LinearRegression(include_intercept=False).fit(X, y)
        result = ledger.entries[0]["result"]
        assert result["n"] == 250
        coefficients = _from_json(result["coefficients"])
        assert coefficients["key"] == list(range(200))
        np.testing.assert_array_equal(coefficients["estimate"], fitted.coefficients_[:200])
        for field in ("se", "p_value", "conf_int_lower", "conf_int_upper"):
            assert len(coefficients[field]) == 200

    def test_regression_inference_matches_df_rules(self):
        rng = np.random.default_rng(7)
        n = 60
        X = rng.normal(size=(n, 2))
        clusters = np.repeat(np.arange(10), 6)
        y = 1.0 + 0.8 * X[:, 0] - 0.4 * X[:, 1] + rng.normal(size=n)

        strata = np.repeat([0, 1, 2], 20)
        psu = np.repeat(np.arange(12), 5)
        frame = pd.DataFrame({"s": strata, "p": psu, "w": np.ones(n)})
        survey = dd.SurveyDesign(weights="w", strata="s", psu="p").resolve(frame)

        specs = [
            dd.LinearRegression(alpha=0.10, df_convention="normal"),
            dd.LinearRegression(cluster_ids=clusters, df_convention="cluster"),
            dd.LinearRegression(cluster_ids=clusters, df_convention="residual"),
            dd.LinearRegression(vcov_type="hc2_bm"),
            dd.LinearRegression(survey_design=survey),
        ]
        with _quiet(), FitLedger() as ledger:
            fitted_list = [spec.fit(X, y) for spec in specs]

        for fitted, entry in zip(fitted_list, ledger.entries):
            coefficients = _coefficients_of(entry)
            assert set(coefficients) == {
                "key",
                "estimate",
                "se",
                "p_value",
                "conf_int_lower",
                "conf_int_upper",
            }
            for i in range(len(fitted.coefficients_)):
                inf = fitted.get_inference(i)
                assert coefficients["se"][i] == pytest.approx(inf.se)
                assert coefficients["p_value"][i] == pytest.approx(inf.p_value)
                assert coefficients["conf_int_lower"][i] == pytest.approx(inf.conf_int[0])
                assert coefficients["conf_int_upper"][i] == pytest.approx(inf.conf_int[1])
            assert "recorder_error" not in entry

    def test_regression_degenerate_df_records_without_warnings(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(20, 2))
        y = 1.0 + X[:, 0] + rng.normal(size=20)

        # Non-positive residual df: falls back to normal distribution without warning.
        # hc2 keeps a finite vcov even when df_adjustment makes residual df <= 0.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with FitLedger() as ledger:
                fitted = dd.LinearRegression(vcov_type="hc2").fit(X, y, df_adjustment=20)
        df_warnings = [w for w in caught if "Degrees of freedom is non-positive" in str(w.message)]
        assert not df_warnings
        coefficients = _coefficients_of(ledger.entries[0])
        with _quiet():
            expected = fitted.get_all_inference()
        for i, inf in enumerate(expected):
            assert np.isfinite(inf.p_value)
            assert coefficients["p_value"][i] == pytest.approx(inf.p_value)
            assert coefficients["conf_int_lower"][i] == pytest.approx(inf.conf_int[0])
            assert coefficients["conf_int_upper"][i] == pytest.approx(inf.conf_int[1])

        # Single effective cluster under df_convention="cluster": NaN inference, no warning.
        base = dd.LinearRegression(df_convention="cluster").fit(X, y)
        base.n_clusters_ = 1
        with warnings.catch_warnings(record=True) as caught_cluster:
            warnings.simplefilter("always")
            rec_cluster = _from_json(fit_ledger._coefficient_record(base))
        assert not caught_cluster
        for field in ("p_value", "conf_int_lower", "conf_int_upper"):
            assert np.isnan(rec_cluster[field]).all()
        assert np.isfinite(rec_cluster["se"]).all()

        # Replicate design with undefined survey df (rank <= 1): NaN inference, no warning.
        rep_frame = pd.DataFrame({"w": np.ones(20), "r1": np.ones(20), "r2": np.ones(20)})
        rep_design = dd.SurveyDesign(
            weights="w", replicate_weights=["r1", "r2"], replicate_method="JK1"
        ).resolve(rep_frame)
        rep_reg = dd.LinearRegression().fit(X, y)
        rep_reg.survey_design = rep_design
        rep_reg.survey_df_ = None
        with warnings.catch_warnings(record=True) as caught_rep:
            warnings.simplefilter("always")
            rec_rep = _from_json(fit_ledger._coefficient_record(rep_reg))
        assert not caught_rep
        for field in ("p_value", "conf_int_lower", "conf_int_upper"):
            assert np.isnan(rec_rep[field]).all()
        assert np.isfinite(rec_rep["se"]).all()

    def test_event_study_is_not_cut(self):
        _Returns.value = _surface(np.arange(-150, 150))
        with FitLedger() as ledger:
            _Returns().fit()
        assert len(_coefficients_of(ledger.entries[0])["key"]) == 300

    def test_zero_rows(self):
        _Returns.value = _surface(np.array([], dtype=int))
        with FitLedger() as ledger:
            _Returns().fit()
        result = ledger.entries[0]["result"]
        assert result["n"] == 0
        assert result["coefficients"] == {
            "key": [],
            "estimate": [],
            "se": [],
            "p_value": [],
            "conf_int_lower": [],
            "conf_int_upper": [],
        }

    def test_keys(self):
        stamps = pd.to_datetime(["2020-01-01", "2020-02-01"])

        class Label:
            def __str__(self):
                return "label"

        expected = {"$value": ["Timestamp", "2020-01-01 00:00:00"]}
        for keys, first in (
            (np.array([3, 4]), 3),
            (np.array(list(stamps), dtype=object), expected),
            (stamps.values.astype("datetime64[ns]"), expected),
            (np.array([Label(), Label()], dtype=object), "label"),
        ):
            _Returns.value = _surface(keys)
            with FitLedger() as ledger:
                _Returns().fit()
            restored = FitLedger.from_json(ledger.to_json())
            assert restored.entries[0]["result"]["coefficients"]["key"][0] == first
            assert "recorder_error" not in restored.entries[0]

    def test_a_failure_is_a_recorder_error(self, monkeypatch, staggered):
        def broken(result):
            raise RuntimeError("boom")

        monkeypatch.setattr(fit_ledger, "_coefficient_record", broken)
        _Returns.value = _surface(np.arange(3))
        with _quiet(), FitLedger() as ledger:
            _Returns().fit()
            dd.event_study(staggered, **STAG, estimator="CallawaySantAnna")
        for entry in ledger.entries:
            assert "coefficients" not in entry["result"]
            assert "result.coefficients: RuntimeError" in entry["recorder_error"]
        assert ledger.entries[0]["result"]["n"] == 3
        assert isinstance(ledger.entries[1]["result"]["att"], float)

    def test_dataframe_column(self, two_period):
        _Returns.value = _surface(np.arange(2), se=np.array([np.nan, 0.5]))
        with _quiet(), FitLedger() as ledger:
            _Returns().fit()
            dd.DifferenceInDifferences().fit(two_period, **DID)
        frame = FitLedger.from_json(ledger.to_json()).to_dataframe()
        first, second = frame["coefficients"]
        assert first["key"] == [0, 1] and np.isnan(first["se"][0])
        assert second is None
        assert list(frame.columns).index("coefficients") == (
            list(frame.columns).index("result_fields") + 1
        )


# ---------------------------------------------------------------------------
# Results derived by aggregate()
# ---------------------------------------------------------------------------


_ES_DEFAULTS = {"type": "event_study", "weights": None, "balance_e": None}


def _argument(entry, name="results"):
    return entry["arguments"][name]


class _OwnAggregate:
    """A class the install failure test adds to the watched classes."""

    def aggregate(self, type):  # noqa: A002
        return self


class TestDerivedResults:
    pytestmark = pytest.mark.usefixtures("mechanism")

    def test_aggregate_links_to_the_fit(self, staggered):
        with _quiet(), FitLedger() as ledger:
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            dd.HonestDiD().fit(cs.aggregate("event_study"))
        record = _argument(ledger.entries[1])
        assert record["results"] == "EventStudyResults" and "content_digest" in record
        assert record["derived_from"] == {
            "$from_entry": 0,
            "via": [
                {
                    "method": "aggregate",
                    "arguments": {"type": "event_study", "weights": None, "balance_e": None},
                }
            ],
        }
        assert FitLedger.from_json(ledger.to_json()).verify() is None

    def test_balance_e_is_encoded(self, staggered):
        with _quiet(), FitLedger() as ledger:
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            _Uses().fit(cs.aggregate(type="event_study", balance_e=np.int64(1)))
        (step,) = _argument(ledger.entries[1])["derived_from"]["via"]
        assert step["arguments"]["balance_e"] == 1
        assert type(step["arguments"]["balance_e"]) is int

    def test_event_study_surface_stays_a_plain_reference(self, staggered):
        with _quiet(), FitLedger() as ledger:
            surface = dd.event_study(staggered, **STAG, estimator="CallawaySantAnna")
            dd.HonestDiD().fit(surface)
        assert _argument(ledger.entries[1]) == {"$from_entry": 0}

    def test_wooldridge_named_while_unchanged(self, staggered):
        with _quiet(), FitLedger() as ledger:
            res = dd.WooldridgeDiD().fit(staggered, **STAG)
            _Uses().fit(res)
            boot = dd.WooldridgeDiD(n_bootstrap=19, seed=3).fit(staggered, **STAG)
            # A bootstrapped fit's default simple aggregation returns it unchanged.
            thread = threading.Thread(target=boot.aggregate, args=("simple",))
            thread.start()
            thread.join()
            _Uses().fit(boot)
        assert _argument(ledger.entries[1]) == {"$from_entry": 0}
        assert _argument(ledger.entries[3]) == {"$from_entry": 2}

    def test_changed_wooldridge_leaves_the_digest(self, staggered):
        with _quiet(), FitLedger() as ledger:
            res = dd.WooldridgeDiD().fit(staggered, **STAG)
            res.aggregate("event_study")
            _Uses().fit(res)
            other = dd.WooldridgeDiD().fit(staggered, **STAG)
            # In another thread, which has no ledger.
            thread = threading.Thread(
                target=other.aggregate, args=("simple",), kwargs={"weights": "cohort_share"}
            )
            thread.start()
            thread.join()
            _Uses().fit(other)
            third = dd.WooldridgeDiD().fit(staggered, **STAG)
            done = []

            def tracer(frame, event, arg):  # where no monitoring event fires
                if not done:
                    done.append(third.aggregate("group"))
                return None

            sys.settrace(tracer)
            try:
                (lambda: None)()
            finally:
                sys.settrace(None)
            assert done
            _Uses().fit(third)
        assert len(ledger) == 6
        for seq in (1, 3, 5):
            assert set(_argument(ledger.entries[seq])) == {"results", "content_digest"}
        assert FitLedger.from_json(ledger.to_json()).verify() is None

    def test_wooldridge_named_by_the_entry_its_content_matches(self, staggered):
        with _quiet(), FitLedger() as ledger:
            res = dd.WooldridgeDiD().fit(staggered, **STAG)
            res.aggregate("simple", weights="cohort_share")
            _PassesOn().fit(res)  # links res to entry 1 as it is now
            _Uses().fit(res)
            res.aggregate("simple", weights="cell")  # back to the fit's own state
            _Uses().fit(res)
        assert len(ledger) == 4
        assert set(_argument(ledger.entries[1])) == {"results", "content_digest"}
        assert _argument(ledger.entries[2]) == {"$from_entry": 1}
        assert set(_argument(ledger.entries[3])) == {"results", "content_digest"}
        assert FitLedger.from_json(ledger.to_json()).verify() is None

    def test_a_digest_noted_for_another_entry_is_not_used(self, staggered, monkeypatch):
        real = fit_ledger._note_linked
        calls = []

        def note(target, digests, link, find):
            calls.append(target)
            if len(calls) > 1:
                raise RuntimeError("boom")
            return real(target, digests, link, find)

        monkeypatch.setattr(fit_ledger, "_note_linked", note)
        with _quiet(), FitLedger() as ledger:
            res = dd.WooldridgeDiD().fit(staggered, **STAG)
            res.aggregate("simple", weights="cohort_share")
            _PassesOn().fit(res)  # linked to entry 1; its digest is not noted
            res.aggregate("simple", weights="cell")  # the content entry 0 recorded
            _Uses().fit(res)
        assert ledger._recorder_errors == 1
        assert set(_argument(ledger.entries[2])) == {"results", "content_digest"}

    def test_a_link_published_meanwhile_keeps_its_own_digest(self, staggered, monkeypatch):
        real = fit_ledger._note_linked
        calls = []

        def note(target, digests, link, find):
            calls.append(link)
            if len(calls) == 2:  # the first pass-through, linked but not noted yet
                context = contextvars.copy_context()

                def other():
                    res.aggregate("simple", weights="cohort_share")
                    _PassesOn().fit(res)

                thread = threading.Thread(target=context.run, args=(other,))
                thread.start()
                thread.join()
            return real(target, digests, link, find)

        monkeypatch.setattr(fit_ledger, "_note_linked", note)
        with _quiet(), FitLedger() as ledger:
            res = dd.WooldridgeDiD().fit(staggered, **STAG)
            _PassesOn().fit(res)
            _Uses().fit(res)  # the content entry 2 recorded
            res.aggregate("simple", weights="cell")  # the content entries 0 and 1 recorded
            _Uses().fit(res)
        assert len(ledger) == 5 and len(calls) == 3
        assert _argument(ledger.entries[3]) == {"$from_entry": 2}
        assert set(_argument(ledger.entries[4])) == {"results", "content_digest"}

    def test_a_collected_ledger_leaves_no_mark(self, staggered):
        with _quiet():
            res = dd.WooldridgeDiD().fit(staggered, **STAG)
        for _ in range(3):
            with _quiet(), FitLedger():
                _PassesOn().fit(res)
        gc.collect()
        assert fit_ledger._held(fit_ledger._LINKED_DIGESTS, res)[1] == {}

    def test_wooldridge_aggregate_is_not_watched(self, staggered):
        from diff_diff.wooldridge_results import WooldridgeDiDResults

        original = WooldridgeDiDResults.__dict__["aggregate"]
        with _quiet(), FitLedger():
            assert WooldridgeDiDResults.__dict__["aggregate"] is original
            assert id(original.__code__) not in fit_ledger._AGGREGATE_CODES

    def test_source_collected_still_named(self, staggered):
        via = [{"method": "aggregate", "arguments": _ES_DEFAULTS}]
        with _quiet(), FitLedger() as ledger:
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            surface = cs.aggregate("event_study")
            del cs
            gc.collect()
            dd.HonestDiD().fit(surface)
            # The source is a temporary here: gone before HonestDiD records.
            dd.HonestDiD().fit(
                dd.CallawaySantAnna().fit(staggered, **STAG).aggregate("event_study")
            )
        assert _argument(ledger.entries[1])["derived_from"] == {"$from_entry": 0, "via": via}
        assert _argument(ledger.entries[3])["derived_from"] == {"$from_entry": 2, "via": via}

    def test_source_recorded_again_keeps_the_first_entry(self, staggered):
        via = [{"method": "aggregate", "arguments": _ES_DEFAULTS}]
        with _quiet(), FitLedger() as ledger:
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            surface = cs.aggregate("event_study")
            _PassesOn().fit(cs)  # links cs to entry 1 as well
            _Uses().fit(surface)
            del cs
            gc.collect()
            _Uses().fit(surface)
        for seq in (2, 3):
            assert _argument(ledger.entries[seq])["derived_from"] == {
                "$from_entry": 0,
                "via": via,
            }

    def test_source_recorded_after_aggregate_is_not_named(self, staggered):
        with _quiet():
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
        with _quiet(), FitLedger() as ledger:
            surface = cs.aggregate("event_study")
            _PassesOn().fit(cs)  # links cs only now
            _Uses().fit(surface)
            del cs
            gc.collect()
            _Uses().fit(surface)
        for seq in (1, 2):
            assert set(_argument(ledger.entries[seq])) == {"results", "content_digest"}

    def test_source_in_another_ledger_is_not_named(self, staggered):
        with _quiet(), FitLedger():
            surface = dd.CallawaySantAnna().fit(staggered, **STAG).aggregate("event_study")
        with _quiet(), FitLedger() as ledger:
            dd.HonestDiD().fit(surface)
        assert set(_argument(ledger.entries[0])) == {"results", "content_digest"}

    def test_unlinked_receiver_leaves_the_digest(self, staggered):
        with _quiet():
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
        with _quiet(), FitLedger() as ledger:
            dd.HonestDiD().fit(cs.aggregate("event_study"))
        assert set(_argument(ledger.entries[0])) == {"results", "content_digest"}

    def test_nothing_kept_without_a_ledger(self, staggered):
        with _quiet():
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            surface = cs.aggregate("event_study")
        assert fit_ledger._derivation(surface) is None

    def test_a_failure_is_counted_and_aggregate_returns(self, staggered, monkeypatch):
        with _quiet(), FitLedger() as ledger:
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)

            def broken(value, depth=0):
                raise RuntimeError("boom")

            monkeypatch.setattr(fit_ledger, "_value_record", broken)
            surface = cs.aggregate("event_study")
            monkeypatch.undo()
        assert isinstance(surface, dd.EventStudyResults)
        assert fit_ledger._derivation(surface) is None
        assert ledger._recorder_errors == 1

    def test_restored_after_close(self):
        from diff_diff.aggregation import AggregationMixin

        original = AggregationMixin.__dict__["aggregate"]
        with FitLedger():
            pass
        assert AggregationMixin.__dict__["aggregate"] is original
        assert fit_ledger._AGG_INSTALLED == {} and fit_ledger._AGG_LIVE == set()


class TestDerivedMechanisms:
    def test_wrapper_install_failure_restores_everything(self, wrapper_only, monkeypatch):
        from diff_diff.aggregation import AggregationMixin

        original = AggregationMixin.__dict__["aggregate"]
        own = _OwnAggregate.__dict__["aggregate"]
        fit_original = dd.DifferenceInDifferences.__dict__["fit"]
        real = fit_ledger._patch_aggregate

        def patch(cls):
            if cls is _OwnAggregate:
                assert AggregationMixin.__dict__["aggregate"] is not original
                raise RuntimeError("patch failed")
            return real(cls)

        monkeypatch.setattr(
            fit_ledger, "_aggregate_classes", lambda: [AggregationMixin, _OwnAggregate]
        )
        monkeypatch.setattr(fit_ledger, "_patch_aggregate", patch)
        with pytest.raises(RuntimeError, match="patch failed"):
            with _quiet(), FitLedger():
                pass
        assert AggregationMixin.__dict__["aggregate"] is original
        assert _OwnAggregate.__dict__["aggregate"] is own
        assert dd.DifferenceInDifferences.__dict__["fit"] is fit_original
        assert fit_ledger._AGG_INSTALLED == {} and not fit_ledger._PATCHED

    @needs_monitoring
    def test_saved_wrapper_under_monitoring(self, monkeypatch, staggered):
        from diff_diff.aggregation import AggregationMixin

        original = AggregationMixin.__dict__["aggregate"]
        monkeypatch.setattr(fit_ledger, "_PREFER_MONITORING", False)
        with _quiet(), FitLedger():
            saved = AggregationMixin.__dict__["aggregate"]  # the wrapper
        monkeypatch.setattr(fit_ledger, "_PREFER_MONITORING", True)
        assert saved is not original
        with _quiet(), FitLedger() as ledger:
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            _Uses().fit(saved(cs, "event_study"))
        assert _argument(ledger.entries[1])["derived_from"] == {
            "$from_entry": 0,
            "via": [{"method": "aggregate", "arguments": _ES_DEFAULTS}],
        }

    @needs_monitoring
    def test_monitoring_teardown_clears_aggregate_codes(self, monitoring_only):
        with FitLedger():
            codes = list(fit_ledger._AGGREGATE_CODES.values())
            tool = fit_ledger._MON_TOOL
            assert len(codes) == 1
        _idle()
        assert all(sys.monitoring.get_local_events(tool, code) == 0 for code in codes)

    @needs_monitoring
    def test_failed_setup_after_aggregate_enrolled(self, monitoring_only, monkeypatch):
        from diff_diff.aggregation import AggregationMixin

        real = fit_ledger._enroll_aggregate

        def enroll(cls, newly):
            real(cls, newly)
            assert newly  # its code is enrolled
            raise RuntimeError("scan failed")

        monkeypatch.setattr(fit_ledger, "_enroll_aggregate", enroll)
        with pytest.raises(RuntimeError, match="scan failed"):
            with FitLedger():
                pass
        tool = fit_ledger._TOOL_IDS[0]
        code = AggregationMixin.__dict__["aggregate"].__code__
        assert sys.monitoring.get_local_events(tool, code) == 0
        _idle()


def test_older_schema_exports_load(two_period):
    with FitLedger() as ledger:
        dd.DifferenceInDifferences().fit(two_period, **DID)
    export = json.loads(ledger.to_json())
    assert export["header"]["schema_version"] == "1.3"
    for older in ("1.2", "1.1", "1.0"):
        export["header"]["schema_version"] = older
        assert len(FitLedger.from_json(json.dumps(export))) == 1


# ---------------------------------------------------------------------------
# Robustness helpers: one entry per call
# ---------------------------------------------------------------------------

PLACEBO = dict(outcome="outcome", treatment="treated", unit="unit")
TIMING = dict(outcome="outcome", treatment="treated", time="period")
STAG_ARGS = ("outcome", "unit", "period", "first_treat")


@pytest.fixture(scope="module")
def placebo_diagnosis():
    """A small design diagnosis that recorded a placebo event study."""
    rng = np.random.default_rng(0)
    panel = pd.DataFrame(
        [(unit, time, rng.normal()) for unit in range(40) for time in range(1, 10)],
        columns=["id", "t", "y"],
    )
    with _quiet():
        return dd.diagnose_design(
            panel,
            outcome="y",
            unit="id",
            time="t",
            estimators=[dd.CallawaySantAnna(base_period="universal")],
            cohort_periods=[6],
            treatment_fraction=0.25,
            n_simulations=20,
            seed=1,
            event_study=True,
            progress=False,
        )


def _only_entry(ledger, source, class_name):
    """The single entry of a ledger, checked as a helper's."""
    assert ledger.verify() is None
    (entry,) = ledger.entries
    assert (entry["source"], entry["class_name"]) == (source, class_name)
    assert (entry["kind"], entry["status"]) == ("diagnostic", "ok")
    assert "recorder_error" not in entry
    return entry


def _decoded(entry, part):
    return _from_json(entry["result"][part])


def _same(found, expected):
    """Equality of recorded and returned numbers, NaN included."""
    np.testing.assert_array_equal(np.asarray(found, dtype=float), np.asarray(expected, dtype=float))


def _check_placebo_fields(entry, result):
    fields = _decoded(entry, "fields")
    for name in ("placebo_effect", "se", "t_stat", "p_value"):
        _same(fields[name], getattr(result, name))
    _same(fields["conf_int"], result.conf_int)
    assert fields["test_type"] == result.test_type
    assert fields["is_significant"] == bool(result.is_significant)
    assert "grid" not in entry["result"]


class TestRobustnessHelpers:
    """Each helper called from user code leaves one entry; its fits none."""

    pytestmark = pytest.mark.usefixtures("mechanism")

    # -- the placebo helpers

    def test_run_placebo_test(self, two_period):
        with _quiet(), FitLedger() as ledger:
            result = dd.run_placebo_test(
                two_period,
                outcome="outcome",
                treatment="treated",
                time="period",
                unit="unit",
                test_type="fake_timing",
                fake_treatment_period=1,
                post_periods=[2, 3],
                rank_deficient_action="silent",
            )
        entry = _only_entry(ledger, "run_placebo_test", "DifferenceInDifferences")
        assert entry["params"] is None
        arguments = entry["arguments"]
        assert arguments["test_type"] == "fake_timing" and arguments["alpha"] == 0.05
        assert arguments["n_permutations"] == 1000  # a default
        assert arguments["rank_deficient_action"] == "silent"
        assert "estimator_kwargs" not in arguments
        assert arguments["data"]["$frame"]["n_rows"] == len(two_period)
        _check_placebo_fields(entry, result)
        assert ledger.entry_for(result) == entry

    def test_placebo_timing_test(self, two_period):
        with _quiet(), FitLedger() as ledger:
            result = dd.placebo_timing_test(
                two_period, **TIMING, fake_treatment_period=1, post_periods=[2, 3]
            )
        entry = _only_entry(ledger, "placebo_timing_test", "DifferenceInDifferences")
        assert entry["arguments"]["fake_treatment_period"] == 1
        assert entry["arguments"]["alpha"] == 0.05
        _check_placebo_fields(entry, result)

    def test_placebo_group_test(self, two_period):
        never = two_period.loc[two_period["treated"] == 0, "unit"].unique()[:8].tolist()
        with _quiet(), FitLedger() as ledger:
            result = dd.placebo_group_test(
                two_period,
                outcome="outcome",
                time="period",
                unit="unit",
                fake_treated_units=never,
                post_periods=[2, 3],
                treatment="treated",
            )
        entry = _only_entry(ledger, "placebo_group_test", "DifferenceInDifferences")
        assert entry["arguments"]["fake_treated_units"] == never
        assert entry["arguments"]["alpha"] == 0.05
        _check_placebo_fields(entry, result)

    def test_fake_group_units_are_not_in_the_result(self, two_period):
        """The result names the units it used; a long selector is a digest, so
        the result record must not spell out the few that were in the data."""
        data = two_period.assign(unit=two_period["unit"] + 880000)
        used = data.loc[data["treated"] == 0, "unit"].unique()[:2].tolist()
        with _quiet(), FitLedger() as ledger:
            result = dd.placebo_group_test(
                data,
                outcome="outcome",
                time="period",
                unit="unit",
                fake_treated_units=used + list(range(1, 200)),
                post_periods=[2, 3],
                treatment="treated",
            )
        assert result.fake_group == used
        entry = _only_entry(ledger, "placebo_group_test", "DifferenceInDifferences")
        assert entry["arguments"]["fake_treated_units"]["long"]["length"] == 201
        assert "fake_group" not in entry["result"]["fields"]
        assert not any(str(unit) in ledger.to_json() for unit in used)

    def test_permutation_test(self, two_period):
        with _quiet(), FitLedger() as ledger:
            result = dd.permutation_test(
                two_period, **PLACEBO, post="post", n_permutations=20, seed=1
            )
        entry = _only_entry(ledger, "permutation_test", "DifferenceInDifferences")
        assert (entry["arguments"]["n_permutations"], entry["arguments"]["seed"]) == (20, 1)
        assert entry["arguments"]["alpha"] == 0.05
        _check_placebo_fields(entry, result)
        assert _decoded(entry, "fields")["original_effect"] == result.original_effect

    def test_leave_one_out_test(self, two_period):
        with _quiet(), FitLedger() as ledger:
            result = dd.leave_one_out_test(two_period, **PLACEBO, post="post")
        entry = _only_entry(ledger, "leave_one_out_test", "DifferenceInDifferences")
        assert entry["arguments"]["alpha"] == 0.05
        _check_placebo_fields(entry, result)

    def test_run_all_placebo_tests(self, two_period):
        with _quiet(), FitLedger() as ledger:
            results = dd.run_all_placebo_tests(
                two_period,
                **PLACEBO,
                time="period",
                pre_periods=[0, 1, "secret-label"],
                post_periods=[2, 3],
                n_permutations=20,
                seed=1,
            )
        entry = _only_entry(ledger, "run_all_placebo_tests", "DifferenceInDifferences")
        assert entry["arguments"]["n_permutations"] == 20
        assert "fields" not in entry["result"]
        grid = _decoded(entry, "grid")
        columns = grid["columns"]
        assert grid["n"] == len(results) == 4
        assert columns["key"] == list(results)
        for row, (key, result) in enumerate(results.items()):
            if isinstance(result, dict):
                assert key == "fake_timing_secret-label"
                assert columns["error_type"][row] == result["error_type"]
                assert columns["test_type"][row] == "fake_timing"
                assert columns["is_significant"][row] is None
                assert np.isnan(columns["placebo_effect"][row])
                assert np.isnan(columns["conf_int_lower"][row])
                assert result["error"] not in ledger.to_json()
                continue
            assert columns["error_type"][row] is None
            assert columns["test_type"][row] == result.test_type
            assert columns["is_significant"][row] is bool(result.is_significant)
            for name in ("placebo_effect", "original_effect", "se", "t_stat", "p_value"):
                _same(columns[name][row], getattr(result, name))
            _same([columns[f"conf_int_{end}"][row] for end in ("lower", "upper")], result.conf_int)
            assert ledger.entry_for(result) == entry

    # -- decompose and the Hausman pretest

    def test_decompose(self, staggered):
        with _quiet(), FitLedger() as ledger:
            result = dd.TwoWayFixedEffects(alpha=0.1).decompose(staggered, *STAG_ARGS)
        entry = _only_entry(ledger, "TwoWayFixedEffects.decompose", "TwoWayFixedEffects")
        assert entry["params"] is None  # it ignores the estimator's settings
        assert entry["arguments"]["weights"] == "exact"  # a default
        assert _decoded(entry, "fields")["twfe_estimate"] == result.twfe_estimate
        assert ledger.entry_for(result) == entry

    def test_hausman_pretest(self, staggered):
        with _quiet(), FitLedger() as ledger:
            result = dd.EfficientDiD.hausman_pretest(staggered, **STAG, omega_ridge=1e-6)
        entry = _only_entry(ledger, "EfficientDiD.hausman_pretest", "EfficientDiD")
        assert entry["params"] is None
        arguments = entry["arguments"]
        assert arguments["omega_ridge"] == 1e-6 and "nuisance_kwargs" not in arguments
        assert arguments["control_group"] == "never_treated" and "cls" not in arguments
        fields = _decoded(entry, "fields")
        for name in ("statistic", "p_value", "df", "att_all", "att_post"):
            _same(fields[name], getattr(result, name))
        assert fields["recommendation"] == result.recommendation
        assert ledger.entry_for(result) == entry

    @pytest.mark.parametrize(
        "cohorts, compared",
        [
            ((1, 3, 5, 11), [11.0]),  # 1: no pre-period in either fit; 3, 5: no g - 1
            ((1, 7, 9), []),  # nothing left to compare
            ((8, 10, 11), [8.0, 10.0, 11.0]),
        ],
    )
    def test_hausman_pretest_names_the_cohorts_it_compares(self, cohorts, compared):
        """The entry says which cohorts the p-value covers, without the warnings."""
        rng = np.random.default_rng(3)
        rows = [
            (f"{g}-{i}", t, g, rng.normal() + 2 * (g > 0 and t >= g))
            for g in (0, *cohorts)
            for i in range(30)
            for t in (1, 3, 5, 7, 9, 10, 11)
        ]
        panel = pd.DataFrame(rows, columns=["unit", "period", "g", "y"])
        with _quiet(), FitLedger() as ledger:
            result = dd.EfficientDiD.hausman_pretest(
                panel, outcome="y", unit="unit", time="period", first_treat="g"
            )
        assert result.cohorts_compared == tuple(compared)
        loaded = FitLedger.from_json(ledger.to_json())
        entry = _only_entry(loaded, "EfficientDiD.hausman_pretest", "EfficientDiD")
        fields = _decoded(entry, "fields")
        assert fields["cohorts_compared"] == compared
        assert np.isfinite(fields["p_value"]) == bool(compared)
        if not compared:
            assert "grid" not in entry["result"] and result.gt_details is None
            return
        grid = _decoded(entry, "grid")
        assert grid["n"] == len(result.gt_details)
        assert grid["columns"] == result.gt_details.to_dict("list")
        assert grid["columns"]["relative_period"][0] == 0

    def test_hausman_pretest_on_a_subclass_with_its_own_fit(self, staggered):
        calls = UserEfficientDiD.calls
        with _quiet(), FitLedger() as ledger:
            UserEfficientDiD.hausman_pretest(staggered, **STAG)
        _only_entry(ledger, "EfficientDiD.hausman_pretest", "UserEfficientDiD")
        assert UserEfficientDiD.calls == calls + 2

    # -- HonestDiD

    def test_sensitivity_analysis(self, cs_event_study):
        honest = dd.HonestDiD(method="relative_magnitude", alpha=0.1)
        with _quiet(), FitLedger() as ledger:
            result = honest.sensitivity_analysis(cs_event_study, M_grid=[0.0, 0.5, 1.0])
        entry = _only_entry(ledger, "HonestDiD.sensitivity_analysis", "HonestDiD")
        assert entry["params"]["alpha"] == 0.1
        assert entry["params"]["method"] == "relative_magnitude"
        assert set(entry["arguments"]) == {"results", "M_grid"}
        assert entry["arguments"]["M_grid"] == [0.0, 0.5, 1.0]
        fields = _decoded(entry, "fields")
        assert fields["breakdown_M"] == result.breakdown_M
        assert fields["original_estimate"] == result.original_estimate
        self.check_sensitivity_grid(entry, result)
        assert ledger.entry_for(result) == entry

    @staticmethod
    def check_sensitivity_grid(entry, result):
        grid = _decoded(entry, "grid")
        assert grid["n"] == len(result.M_values)
        _same(grid["columns"]["M"], result.M_values)
        for name, pairs, end in (
            ("bound_lower", result.bounds, 0),
            ("bound_upper", result.bounds, 1),
            ("ci_lower", result.robust_cis, 0),
            ("ci_upper", result.robust_cis, 1),
        ):
            _same(grid["columns"][name], [pair[end] for pair in pairs])

    def test_sensitivity_analysis_defaults_and_empty_grid(self, cs_event_study):
        honest = dd.HonestDiD()
        with _quiet(), FitLedger() as ledger:
            honest.sensitivity_analysis(cs_event_study)
            with pytest.raises(ValueError, match="M_grid is empty"):
                honest.sensitivity_analysis(cs_event_study, M_grid=[])
        default, empty = ledger.entries
        assert default["arguments"]["M_grid"] is None
        assert default["result"]["grid"]["n"] > 0
        assert empty["status"] == "error" and "M_grid is empty" in empty["error"]
        assert "result" not in empty

    def test_breakdown_value(self, cs_event_study):
        honest = dd.HonestDiD()
        with _quiet(), FitLedger() as ledger:
            value = honest.breakdown_value(cs_event_study, tol=0.1)
        entry = _only_entry(ledger, "HonestDiD.breakdown_value", "HonestDiD")
        assert entry["arguments"]["tol"] == 0.1
        assert entry["result"] == {"fields": {"value": value}}

    @pytest.mark.parametrize("covers", [True, False], ids=["zero", "none"])
    def test_breakdown_value_at_the_ends(self, cs_event_study, monkeypatch, covers):
        ends = types.SimpleNamespace(ci_lb=-1.0 if covers else 1.0, ci_ub=2.0)
        monkeypatch.setattr(dd.HonestDiD, "fit", lambda self, results, M=None: ends)
        with _quiet(), FitLedger() as ledger:
            value = dd.HonestDiD().breakdown_value(cs_event_study)
        assert value == (0.0 if covers else None)
        entry = _only_entry(ledger, "HonestDiD.breakdown_value", "HonestDiD")
        assert entry["result"] == {"fields": {"value": value}}

    def test_power_by_M(self, placebo_diagnosis):
        with _quiet(), FitLedger() as ledger:
            table = dd.HonestDiD().power_by_M(placebo_diagnosis, M_grid=[0.0, 1.0], progress=False)
        entry = _only_entry(ledger, "HonestDiD.power_by_M", "HonestDiD")
        assert entry["arguments"]["power"] == 0.8  # a default
        assert entry["arguments"]["effect_size"] is None
        grid = _decoded(entry, "grid")
        assert grid["n"] == 2 and list(grid["columns"]) == list(table.columns)
        for name in table.columns:
            _same(grid["columns"][name], table[name])
        assert all(type(value) is bool for value in grid["columns"]["size_controlled"])
        assert ledger.entry_for(table) == entry
        assert ledger.entry_for(table.copy()) is None

    def test_sensitivity_plot(self, cs_event_study):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, ax = plt.subplots()
        try:
            with _quiet(), FitLedger() as ledger:
                returned = dd.sensitivity_plot(
                    cs_event_study, M_grid=[0.0, 1.0], ax=ax, show_original=False
                )
            assert returned is ax
        finally:
            plt.close(figure)
        entry = _only_entry(ledger, "sensitivity_plot", "HonestDiD")
        assert entry["params"] is None
        assert set(entry["arguments"]) == {"results", "method", "M_grid", "alpha", "show_original"}
        with _quiet():
            expected = dd.HonestDiD().sensitivity_analysis(cs_event_study, M_grid=[0.0, 1.0])
        self.check_sensitivity_grid(entry, expected)
        assert _decoded(entry, "fields")["original_estimate"] == expected.original_estimate

    # -- PreTrendsPower

    def test_power_at(self, cs_event_study):
        with _quiet(), FitLedger() as ledger:
            value = dd.PreTrendsPower(alpha=0.1).power_at(cs_event_study, M=0.2)
        entry = _only_entry(ledger, "PreTrendsPower.power_at", "PreTrendsPower")
        assert entry["params"]["alpha"] == 0.1
        assert entry["arguments"]["M"] == 0.2 and entry["arguments"]["pre_periods"] is None
        assert entry["result"] == {"fields": {"value": value}}

    def test_sensitivity_to_honest_did(self, cs_event_study):
        with _quiet(), FitLedger() as ledger:
            values = dd.PreTrendsPower().sensitivity_to_honest_did(cs_event_study)
        entry = _only_entry(ledger, "PreTrendsPower.sensitivity_to_honest_did", "PreTrendsPower")
        assert _decoded(entry, "fields") == values

    @pytest.mark.parametrize("branch", ["singular", "zero_mdv", "infinite_mdv"])
    def test_non_finite_values_are_recorded(self, cs_event_study, monkeypatch, branch):
        """The strict JSON encoder refuses a raw NaN or inf: an untagged one
        would lose the whole entry."""
        power = dd.PreTrendsPower(pretest_form="wald")
        fitted = power.fit(cs_event_study)
        if branch == "singular":
            size = len(fitted.pre_period_ses)
            changed = dataclasses.replace(
                fitted, vcov=np.ones((size, size)), mdv=np.nan, power=np.nan
            )
        else:
            mdv = 0.0 if branch == "zero_mdv" else np.inf
            changed = dataclasses.replace(fitted, mdv=mdv, power=np.nan)
        monkeypatch.setattr(dd.PreTrendsPower, "fit", lambda self, *a, **k: changed)
        with _quiet(), FitLedger() as ledger:
            value = power.power_at(cs_event_study, M=1.0)
            values = power.sensitivity_to_honest_did(cs_event_study)
        assert np.isnan(value) and not np.isfinite(values["mdv_in_ses"])
        assert ledger.verify() is None
        first, second = ledger.entries
        assert first["result"] == {"fields": {"value": {"$float": "nan"}}}
        fields = _decoded(second, "fields")
        assert set(fields) == set(values)
        for name in ("mdv", "max_abs_pre_violation", "max_pre_se", "mdv_in_ses"):
            _same(fields[name], values[name])
        assert FitLedger.from_json(ledger.to_json()).verify() is None

    # -- what they have in common

    def test_the_results_argument_names_its_fit(self, staggered):
        with _quiet(), FitLedger() as ledger:
            fitted = dd.CallawaySantAnna().fit(staggered, **STAG)
            fitted_table = dd.event_study(
                staggered, **_EVENT_STUDY_COLUMNS, estimator="CallawaySantAnna"
            )
            dd.HonestDiD().breakdown_value(fitted_table, tol=1.0)
            dd.PreTrendsPower().power_at(fitted.aggregate("event_study"), M=0.1)
        direct, derived = [entry["arguments"]["results"] for entry in ledger.entries[2:]]
        assert direct == {"$from_entry": 1}
        assert derived["derived_from"]["$from_entry"] == 0

    def test_a_failed_call_is_an_error_entry(self, cs_event_study):
        with FitLedger() as ledger:
            with pytest.raises(ValueError, match="non-negative"):
                dd.HonestDiD().sensitivity_analysis(cs_event_study, M_grid=[-1.0])
        (entry,) = ledger.entries
        assert (entry["status"], entry["kind"]) == ("error", "other")
        assert entry["source"] == "HonestDiD.sensitivity_analysis"
        assert entry["error"].startswith("ValueError: M must be non-negative")
        assert "result" not in entry and entry["arguments"]["M_grid"] == [-1.0]

    def test_a_call_python_rejects_leaves_no_entry(self):
        with FitLedger() as ledger:
            with pytest.raises(TypeError):
                dd.HonestDiD().sensitivity_analysis()
        assert len(ledger) == 0

    def test_a_result_that_cannot_be_recorded(self, cs_event_study, monkeypatch):
        def broken(value):
            raise RuntimeError("broken")

        monkeypatch.setattr(fit_ledger, "_helper_result_record", broken)
        with warnings.catch_warnings(record=True), FitLedger() as ledger:
            warnings.simplefilter("always")
            value = dd.PreTrendsPower().power_at(cs_event_study, M=0.2)
        (entry,) = ledger.entries
        assert entry["status"] == "ok" and "result" not in entry
        assert "broken" in entry["recorder_error"]
        with _quiet():
            assert value == dd.PreTrendsPower().power_at(cs_event_study, M=0.2)

    def test_an_argument_that_cannot_be_recorded(self, cs_event_study):
        with _quiet(), FitLedger() as ledger:
            with pytest.raises((TypeError, ValueError)):
                dd.HonestDiD().sensitivity_analysis(cs_event_study, M_grid=object())
        (entry,) = ledger.entries
        assert "arguments.M_grid" in entry["recorder_error"]

    def test_an_interrupted_snapshot_leaves_nothing_in_progress(self, two_period, cs_event_study):
        class Interrupted(dd.HonestDiD):
            def get_params(self, deep=True):
                raise KeyboardInterrupt

        with _quiet(), FitLedger() as ledger:
            with pytest.raises(KeyboardInterrupt):
                Interrupted().breakdown_value(cs_event_study)
            assert fit_ledger._first_live() is None
            dd.DifferenceInDifferences().fit(two_period, **DID)
        assert [entry["source"] for entry in ledger.entries] == ["fit"]

    def test_a_fit_from_get_params_is_not_recorded(self, two_period, cs_event_study):
        ran = []

        class Noisy(dd.HonestDiD):
            def get_params(self, deep=True):
                ran.append(dd.DifferenceInDifferences().fit(two_period, **DID))
                return super().get_params(deep=deep)

        with _quiet(), FitLedger() as ledger:
            Noisy().breakdown_value(cs_event_study, tol=1.0)
        assert ran
        _only_entry(ledger, "HonestDiD.breakdown_value", "Noisy")

    def test_a_helper_inside_a_users_fit_is_part_of_it(self, two_period, cs_event_study):
        values = []

        class Checks(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                values.append(dd.HonestDiD().breakdown_value(cs_event_study, tol=1.0))
                return super().fit(data, **kwargs)

        with _quiet(), FitLedger() as ledger:
            Checks().fit(two_period, **DID)
        assert len(values) == 1
        assert [entry["class_name"] for entry in ledger.entries] == ["Checks"]

    def test_a_fit_in_a_warning_handler_is_its_own_entry(self, two_period, monkeypatch):
        treated = two_period.loc[two_period["treated"] == 1, "unit"].iloc[0]
        never = two_period.loc[two_period["treated"] == 0, "unit"].unique()[:8].tolist()

        def handler(message, *args, **kwargs):
            if "themselves ever real-treated" in str(message):
                dd.DifferenceInDifferences().fit(two_period, **DID)

        with warnings.catch_warnings(), FitLedger() as ledger:
            warnings.simplefilter("always")
            monkeypatch.setattr(warnings, "showwarning", handler)
            dd.placebo_group_test(
                two_period,
                outcome="outcome",
                time="period",
                unit="unit",
                fake_treated_units=[treated, *never],
                post_periods=[2, 3],
                treatment="treated",
            )
            monkeypatch.undo()
        assert [entry["source"] for entry in ledger.entries] == ["fit", "placebo_group_test"]

    def test_without_a_ledger_nothing_is_read(self, cs_event_study, monkeypatch):
        honest = dd.HonestDiD()
        with _quiet(), FitLedger():
            recorded = honest.sensitivity_analysis(cs_event_study, M_grid=[0.0, 1.0])
        monkeypatch.setattr(fit_ledger, "_Pending", None)
        monkeypatch.setattr(fit_ledger, "_targets", None)
        with _quiet():
            plain = honest.sensitivity_analysis(cs_event_study, M_grid=[0.0, 1.0])
        assert plain.robust_cis == recorded.robust_cis and plain.bounds == recorded.bounds

    def test_read_outs(self, cs_event_study):
        with _quiet(), FitLedger() as ledger:
            result = dd.HonestDiD().sensitivity_analysis(cs_event_study, M_grid=[0.0, 1.0])
            dd.PreTrendsPower().power_at(cs_event_study, M=0.2)
        frame = ledger.to_dataframe()
        assert frame.loc[0, "grid"]["n"] == 2
        assert frame.loc[0, "grid"]["columns"]["M"] == [0.0, 1.0]
        assert frame.loc[0, "result_fields"]["original_se"] == result.original_se
        assert frame.loc[1, "grid"] is None
        loaded = FitLedger.from_json(ledger.to_json())
        assert loaded.verify() is None and loaded.entries == ledger.entries
        assert "entries recorded:  2" in ledger.summary()
        assert "diagnostics:     2" in ledger.summary()


class UserEfficientDiD(dd.EfficientDiD):
    calls = 0

    def fit(self, *args, **kwargs):
        UserEfficientDiD.calls += 1
        return super().fit(*args, **kwargs)


def test_none_finds_no_entry(two_period):
    """Nor does it once a recorded result is gone and its reference is dead."""
    with FitLedger() as ledger:
        dd.DifferenceInDifferences().fit(two_period, **DID)
    gc.collect()
    assert len(ledger) == 1 and ledger.entry_for(None) is None


def test_a_long_grid_keeps_its_length():
    values = [0.0, np.nan, np.inf] + [1.0] * 300
    record = fit_ledger._helper_result_record(pd.DataFrame({"M": values, "ok": True}))
    assert record["grid"]["n"] == 303
    assert [len(column) for column in record["grid"]["columns"].values()] == [200, 200]
    assert record["grid"]["columns"]["M"][:3] == [0.0, {"$float": "nan"}, {"$float": "inf"}]
    assert record["grid"]["columns"]["ok"][0] is True


class TestHelperWarnings:
    """A recorded helper's warnings name the line that called it."""

    @staticmethod
    def attribution(call, text):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        (found,) = [w for w in caught if text in str(w.message)]
        return found.filename, found.lineno

    @pytest.mark.parametrize("case", ["placebo_group", "power_by_M", "hausman"])
    def test_a_helpers_own_warning(self, mechanism, two_period, placebo_diagnosis, case):
        units = two_period.groupby("unit")["treated"].max()
        fake = [units.index[units == 1][0], *units.index[units == 0][:8]]
        groups = dict(fake_treated_units=fake, post_periods=[2, 3])
        early = dd.generate_staggered_data(n_units=40, n_periods=6, seed=3)
        early["first_treat"] = np.where(early["first_treat"] > 0, 1, 0)
        early = early[early["period"] >= 1]

        panel = dict(outcome="outcome", time="period", unit="unit", treatment="treated")
        honest = dd.HonestDiD(method="smoothness", alpha=0.01)

        def placebo_group():
            return dd.placebo_group_test(two_period, **panel, **groups)

        def power_by_M():
            return honest.power_by_M(placebo_diagnosis, M_grid=[0.0], progress=False)

        def hausman():
            return dd.EfficientDiD.hausman_pretest(early, **STAG)

        call, text = {
            "placebo_group": (placebo_group, "themselves ever real-treated"),
            "power_by_M": (power_by_M, "No planned power or MDE is reported"),
            "hausman": (hausman, "Hausman pretest"),
        }[case]
        expected = (__file__, call.__code__.co_firstlineno + 1)
        assert self.attribution(call, text) == expected
        with FitLedger() as ledger:
            assert self.attribution(call, text) == expected
        assert len(ledger) == 1

    def test_a_warning_from_a_fit_inside_a_helper(self, mechanism, staggered):
        with _quiet():
            # Too few draws for a covariance: the diagonal fallback warns.
            fitted = legacy_standin(
                dd.CallawaySantAnna(n_bootstrap=5, seed=1, base_period="universal").fit(
                    staggered, **STAG
                )
            )

        def call():
            return dd.HonestDiD().sensitivity_analysis(fitted, M_grid=[0.0])

        text = "uses a diagonal covariance matrix"

        def attributions():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                call()
            return {(w.filename, w.lineno) for w in caught if text in str(w.message)}

        expected = {(__file__, call.__code__.co_firstlineno + 1)}
        assert attributions() == expected
        with FitLedger() as ledger:
            found = attributions()
        assert len(ledger) == 1
        if mechanism == "monitoring":
            assert found == expected
        else:
            # The wrapper around ``fit`` adds a frame, as for any ``fit``.
            assert {name for name, _ in found} == {inspect.getfile(dd.HonestDiD)}
