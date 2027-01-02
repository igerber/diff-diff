"""The design lock in the fit ledger: the two design steps as entries, the lock
named by ``DesignLock.fit``, and ``FitLedger.report(lock=...)``."""

import dataclasses
import json
import os
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from diff_diff import FitLedger, _ledger_files, design, fit_ledger

REPO = os.path.dirname(os.path.dirname(os.path.abspath(dd.__file__)))
COLUMNS = dict(outcome="y", unit="unit", time="period")
STAG = dict(COLUMNS, first_treat="g")
TWO = dict(outcome="y", treatment="d", post="post", unit="unit")
pytestmark = pytest.mark.filterwarnings("ignore")


def make_data(n_units=40, n_periods=8, adoption=7, seed=3):
    rng = np.random.default_rng(seed)
    units, periods = np.meshgrid(np.arange(n_units), np.arange(1, n_periods + 1), indexing="ij")
    data = pd.DataFrame({"unit": units.ravel(), "period": periods.ravel()})
    data["g"] = np.where(data["unit"] < n_units // 2, adoption, 0)
    data["d"] = (data["g"] > 0).astype(int)
    data["post"] = (data["period"] >= adoption).astype(int)
    data["x"] = np.repeat(rng.normal(size=n_units), n_periods)
    data["y"] = rng.normal(size=len(data)) + data["d"] * data["post"]
    return data


@pytest.fixture(scope="module")
def data():
    return make_data()


def diagnose(data, estimators=None, **changes):
    settings = dict(
        COLUMNS,
        estimators=estimators or {"cs": dd.CallawaySantAnna()},
        first_treat="g",
        cohort_periods=[5],
        n_treated=15,
        n_simulations=4,
        seed=1,
        progress=False,
    )
    settings.update(changes)
    return dd.diagnose_design(data, **settings)


@pytest.fixture(scope="module")
def lock(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return diagnose(data).lock(progress=False)


def relock(lock, **changes):
    """``lock`` with other fields and a digest that fits them."""
    changed = dataclasses.replace(lock, **changes)
    return dataclasses.replace(changed, sha256=design._lock_digest(changed._payload()))


def lock_for(lock, name, **changes):
    """A lock of the class ``name`` with its default settings."""
    params = design._json_value(getattr(dd, name)().get_params(), "params")
    return relock(lock, estimator_name=name, params=params, label=name, **changes)


def columns_for(name):
    return TWO if name in design._COMMON_TIMING_ESTIMATORS else STAG


def part(text, heading="Locked design"):
    parts = text.split("\n### ")
    return next((p for p in parts if p.startswith(heading + "\n")), None)


def presented(ledger, lock, row=0):
    """What the section says about a presented row."""
    start = f"- Presented row {row} "
    (line,) = [
        line for line in part(ledger.report(row, lock=lock)).splitlines() if line.startswith(start)
    ]
    return line[len(start) :]


def edited(ledger, change):
    held = ledger.to_dict()
    change(held["entries"])
    return FitLedger.from_json(json.dumps(held))


def without_lock(ledger, rows, **header):
    """An intact ledger whose ``rows`` do not name a lock, as before schema 1.3."""
    held = ledger.to_dict()
    held["header"].update(header)
    previous = ""
    for row, entry in enumerate(held["entries"]):
        if row in rows:
            entry.pop("lock", None)
        entry["prev_digest"] = previous
        previous = entry["digest"] = _ledger_files.entry_digest(entry)
    held["header"]["head_digest"] = fit_ledger._head_digest(held["header"], previous)
    loaded = FitLedger.from_json(json.dumps(held))
    assert loaded.verify() is None
    return loaded


# ---------------------------------------------------------------------------
# The two design steps
# ---------------------------------------------------------------------------


class TestDesignSteps:
    def test_diagnosis_and_lock(self, data):
        estimators = {"cs": dd.CallawaySantAnna(), "imp": dd.ImputationDiD()}
        with FitLedger() as ledger:
            result = diagnose(data, estimators, power=0.8)
            made = result.lock("cs", data=data, progress=False, estimand="The effect.")
        first, second = ledger.entries
        assert ledger.verify() is None
        for entry in ledger.entries:
            assert (entry["status"], entry["kind"]) == ("ok", "diagnostic")
            assert "recorder_error" not in entry
        assert (first["class_name"], first["source"]) == ("DesignDiagnosis", "diagnose_design")
        assert first["result"]["fields"] == {
            name: getattr(result, name)
            for name in ("data_sha256", "n_units", "n_periods", "n_obs", "seed", "alpha")
        }
        assert first["result"]["grid"] == {
            "n": 2,
            "columns": {
                "label": ["cs", "imp"],
                "estimator": ["CallawaySantAnna", "ImputationDiD"],
                "size_controlled": list(result.size_controlled.values()),
                "mde": [v if np.isfinite(v) else None for v in result.mde.values()],
                "no_effect_rejection_rate": [
                    cells[0].rejection_rate for cells in result.power_results.values()
                ],
            },
        }
        assert (second["class_name"], second["source"]) == (
            "DesignLock",
            "DesignDiagnosisResults.lock",
        )
        assert second["result"]["fields"] == {
            "lock_sha256": made.sha256,
            "label": "cs",
            "estimator": "CallawaySantAnna",
            "size_controlled": made.size_controlled,
            "mde": made.mde,
            "rerun": True,
            "estimand": "The effect.",
        }
        assert second["arguments"]["diagnosis"] == {"$from_entry": 0}
        assert ledger.entry_for(result)["seq"] == 0 and ledger.entry_for(made)["seq"] == 1

    def test_declared_units(self):
        panel = make_data(n_units=12, n_periods=16, adoption=99)
        with FitLedger() as ledger:
            result = diagnose(
                panel,
                first_treat=None,
                cohort_periods=[15],
                n_treated=None,
                treated_units=[1, 2, 3, 4],
                n_pre=2,
                n_simulations=81,
            )
            result.lock(progress=False)
        first, second = ledger.entries
        checks = result.to_dict()["size_checks"]["cs"]
        columns = first["result"]["grid"]["columns"]
        assert "no_effect_rejection_rate" not in columns
        for name in ("placebo_dates", "random_units"):
            assert columns[f"{name}_rejection_rate"] == [checks[name]["rejection_rate"]]
            assert columns[f"{name}_passed"] == [checks[name]["passed"]]
        assert first["arguments"]["treated_units"] == [1, 2, 3, 4]
        assert second["result"]["fields"]["rerun"] is False

    def test_values_that_do_not_exist(self, data):
        result = diagnose(data)
        result.power_results["cs"][0].rejection_rate = float("nan")
        record = fit_ledger._helper_result_record(result)
        assert record["grid"]["columns"]["mde"] == [None]
        assert record["grid"]["columns"]["no_effect_rejection_rate"] == [None]
        with FitLedger() as ledger:
            diagnose(data).lock(progress=False)
        again = FitLedger.from_json(ledger.to_json())
        assert again.verify() is None and again.report() == ledger.report()
        steps = part(ledger.report(), "Design steps")
        header, _line, row = [x for x in steps.splitlines() if x.startswith("|")][-3:]
        cells = dict(zip(header.split(" | "), row.split(" | ")))
        assert cells["`mde`"] == "-"

    def test_failed_calls(self, data):
        result = diagnose(data)
        with FitLedger() as ledger:
            with pytest.raises(ValueError):
                diagnose(data, n_simulations=0)
            with pytest.raises(ValueError):
                result.lock("nope")
            with pytest.raises(ValueError, match="estimand"):
                result.lock(estimand="")
        assert [entry["status"] for entry in ledger.entries] == ["error"] * 3
        assert not any("result" in entry for entry in ledger.entries)
        text = ledger.report()
        assert part(text, "Design steps") is None
        assert "`DesignDiagnosis (diagnose_design)`" in part(text, "Failed calls")

    def test_not_recorded(self, data):
        with FitLedger() as ledger:
            pass
        diagnose(data).lock(progress=False)
        assert len(ledger) == 0
        calls = {"__name__": "diff_diff.somewhere", "diagnose": dd.diagnose_design}
        exec("def run(*a, **k):\n    return diagnose(*a, **k).lock(progress=False)", calls)
        with FitLedger() as ledger:
            calls["run"](
                data,
                **COLUMNS,
                estimators=[dd.CallawaySantAnna()],
                first_treat="g",
                cohort_periods=[5],
                n_treated=15,
                n_simulations=2,
                seed=1,
                progress=False,
            )
        assert len(ledger) == 0

    def test_rows_after_adoption_are_not_read(self, data, monkeypatch):
        other = data.copy()
        other.loc[other["period"] >= 7, "y"] += 100.0
        read = []
        real = fit_ledger._fingerprint
        monkeypatch.setattr(fit_ledger, "_fingerprint", lambda f: read.append(1) or real(f))
        found = []
        for frame in (data, other):
            with FitLedger() as ledger:
                diagnose(frame, {"a": dd.CallawaySantAnna(), "b": dd.SunAbraham()}).lock(
                    "a", data=frame, progress=False
                )
            entries = json.loads(ledger.to_json())["entries"]
            for entry in entries:
                for name in ("recorded_at", "digest", "prev_digest"):
                    entry.pop(name)
            found.append(entries)
        assert found[0] == found[1] and not read

    def test_a_table_in_the_wrong_place(self, data, monkeypatch):
        def refuse(*args):
            raise AssertionError("read")

        result = diagnose(data)
        monkeypatch.setattr(fit_ledger, "_fingerprint", refuse)
        monkeypatch.setattr(fit_ledger, "_array_record", refuse)
        with FitLedger() as ledger:
            for table in (data, data["y"], data.to_numpy()):
                with pytest.raises(Exception):
                    diagnose(data, n_treated=None, treated_units=table, n_pre=2)
            with pytest.raises(Exception):
                result.lock(data)
        units = [entry["arguments"].get("treated_units") for entry in ledger.entries]
        assert units[:3] == [["<not recordable>", n] for n in ("DataFrame", "Series", "ndarray")]
        assert ledger.entries[3]["arguments"]["label"] == ["<not recordable>", "DataFrame"]

    @pytest.mark.parametrize("recording", [False, True])
    def test_warnings_name_the_caller(self, data, recording):
        def run():
            estimator = dd.CallawaySantAnna(n_bootstrap=20)
            result = diagnose_here(estimator)
            result.lock(progress=False)

        def diagnose_here(estimator):
            return dd.diagnose_design(
                data,
                **STAG,
                estimators=[estimator],
                cohort_periods=[5],
                n_treated=2,
                n_simulations=2,
                seed=1,
                progress=False,
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if recording:
                with FitLedger():
                    run()
            else:
                run()
        texts = [
            w for w in caught if "seed=None" in str(w.message) or "size check" in str(w.message)
        ]
        assert texts and {w.filename for w in texts} == {__file__}

    def test_summary(self, data, lock):
        with FitLedger() as ledger:
            dd.CallawaySantAnna().fit(data, **STAG)
        assert "design steps" not in ledger.summary()
        with FitLedger() as ledger:
            diagnose(data).lock(progress=False)
            dd.run_placebo_test(
                data, "y", "d", "period", test_type="permutation", unit="unit",
                post_periods=[7, 8], n_permutations=5, seed=1,
            )  # fmt: skip
        assert "    diagnostics:     1\n    design steps:    2\n" in ledger.summary()

    def test_equal_diagnoses_share_a_row(self, data):
        with FitLedger() as ledger:
            for _ in range(2):
                made = diagnose(data).lock(progress=False)
        text = ledger.report(lock=made)
        assert "| 0, 2 |" in part(text, "Design steps") and "| 1, 3 |" in text
        assert (
            "Lock made: row 1, the first of rows 1, 3. 1 call of `diagnose_design` is recorded "
            "before it, 1 after it." in part(text)
        )
        assert part(text, "Checks") is None and part(text, "Specifications") is None

    def test_cannot_be_presented(self, data):
        with FitLedger() as ledger:
            result = diagnose(data)
            made = result.lock(progress=False)
        for item in (0, 1, result, made, ledger.entries[1]):
            with pytest.raises(ValueError, match="is a design step"):
                ledger.report(item)


# ---------------------------------------------------------------------------
# DesignLock.fit
# ---------------------------------------------------------------------------


class TestLockFit:
    def test_the_lock_is_named(self, data, lock):
        with FitLedger() as ledger:
            done = lock.fit(data, first_treat="g")
            with pytest.raises(ValueError):
                lock.fit(data, treatment="d")
            with pytest.raises(Exception):
                lock.fit(data.drop(columns="y"), first_treat="g")
        found = [entry["lock"] for entry in ledger.entries]
        # The diagnosis had 15 placebo units and adoption in period 5; the study has 20 and 7.
        assert found[0] == {
            "sha256": lock.sha256,
            "status": "deviates",
            "choices": "match",
            "design": "deviates",
            "differs": {
                "choices": [],
                "design": [{"item": "n_treated", "locked": 15, "realized": 20}],
            },
            "not_checked": [],
        }
        assert done.status == "deviates"
        assert found[1:] == [{"sha256": lock.sha256, "status": None}] * 2
        assert ledger.verify() is None
        # The arguments are still those of the fit.
        assert ledger.entries[0]["arguments"]["first_treat"] == "g"
        assert ledger.entries[0]["arguments"]["outcome"] == "y"
        failed = "`DesignLock.fit` failed: rows 1, 2."
        assert failed in part(ledger.report(lock=lock))
        assert failed not in part(ledger.report(lock=relock(lock, seed=9)))

    def test_a_fit_in_a_warning_handler_is_its_own(self, data, lock, monkeypatch):
        real = design._numeric_calendar

        asked = []

        def warn_first(*args):
            if not asked:
                asked.append(True)
                warnings.warn("look")
            return real(*args)

        def handler(message, *args, **kwargs):
            if str(message) == "look":
                dd.SunAbraham().fit(data, **STAG)

        monkeypatch.setattr(design, "_numeric_calendar", warn_first)
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            monkeypatch.setattr(warnings, "showwarning", handler)
            with FitLedger() as ledger:
                lock.fit(data, first_treat="g")
        first, second = ledger.entries
        assert (first["class_name"], first["source"]) == ("SunAbraham", "fit")
        assert "lock" not in first
        assert second["class_name"] == "CallawaySantAnna"
        assert second["lock"]["sha256"] == lock.sha256


# ---------------------------------------------------------------------------
# Which fit is which
# ---------------------------------------------------------------------------


class TestRelations:
    @pytest.mark.parametrize("name", design._SUPPORTED_ESTIMATORS)
    def test_every_estimator(self, data, lock, name):
        made, columns = lock_for(lock, name), columns_for(name)
        # Stacked DiD takes covariates only with this setting.
        extra = {"balance": "entropy"} if name == "StackedDiD" else {}
        with FitLedger() as ledger:
            getattr(dd, name)().fit(data, **columns)
            getattr(dd, name)(alpha=0.1).fit(data, **columns)
            getattr(dd, name)(**extra).fit(data, covariates=["x"], **columns)
        same = "has the locked settings but was fitted outside the lock."
        assert presented(ledger, made, 0) == same
        assert presented(ledger, made, 1).endswith("It differs in `alpha`.")
        names = ", ".join(f"`{key}`" for key in [*extra, "covariates"])
        assert presented(ledger, made, 2).endswith(f"It differs in {names}.")
        with_x = relock(
            made, estimator_kwargs={"covariates": ["x"]}, params={**made.params, **extra}
        )
        assert presented(ledger, with_x, 0).endswith(f"It differs in {names} (not passed).")
        assert presented(ledger, with_x, 2) == same

    def test_values(self, data, lock):
        whole = relock(lock, params={**lock.params, "n_bootstrap": 0.0})
        with FitLedger() as ledger:
            dd.CallawaySantAnna().fit(data, **STAG)
        assert presented(ledger, whole).startswith("has the locked settings")
        flag = relock(whole, params={**whole.params, "n_bootstrap": False})
        assert presented(ledger, flag).endswith("It differs in `n_bootstrap`.")

    def test_names_on_one_side(self, data, lock):
        params = {k: v for k, v in lock.params.items() if k != "alpha"}
        with FitLedger() as ledger:
            dd.CallawaySantAnna().fit(data, **STAG)
        assert presented(ledger, relock(lock, params={**params, "new": 1})).endswith(
            "It differs in `new` (not recorded), `alpha` (not in the lock)."
        )

    def test_unit_of_two_by_two(self, data, lock):
        made = lock_for(lock, "DifferenceInDifferences")
        columns = {k: v for k, v in TWO.items() if k != "unit"}
        with FitLedger() as ledger:
            dd.DifferenceInDifferences().fit(data, **columns)
            dd.DifferenceInDifferences().fit(data, formula="y ~ d * post", unit="unit")
        assert presented(ledger, made, 0).endswith("It differs in `unit` (not passed).")
        # The formula is not read: it can name the locked columns.
        assert presented(ledger, made, 1) == (
            "is not the locked analysis. What cannot be compared: `formula`, `outcome`."
        )

    def test_what_cannot_be_compared(self, data, lock):
        with_x = relock(lock, estimator_kwargs={"covariates": ["x"]})

        def change(arguments=None, params=None, **entry):
            def apply(entries):
                entries[0]["arguments"].update(arguments or {})
                entries[0]["params"].update(params or {})
                entries[0].update(entry)

            return edited(ledger, apply)

        with FitLedger() as ledger:
            dd.CallawaySantAnna().fit(data, covariates=["x"], **STAG)
        digest = fit_ledger._array_record(np.array(["x"]))
        unknown = "What cannot be compared: "
        for changed, expected in (
            (change({"covariates": digest}), unknown + "`covariates`."),
            (change({"covariates": ["<not recordable>", "Odd"]}), unknown + "`covariates`."),
            (change(params={"alpha": ["<not recordable>", "Odd"]}), unknown + "`alpha`."),
            (change(params=None, arguments=None), None),
            (
                change({"covariates": digest}, {"alpha": 0.1}),
                f"It differs in `alpha`. {unknown}`covariates`.",
            ),
        ):
            text = presented(changed, with_x)
            assert text.endswith(expected) if expected else "has the locked settings" in text
        nothing = edited(ledger, lambda e: e[0].update(params=None, arguments=None))
        assert presented(nothing, with_x).endswith(
            unknown + "`params` (not recorded), `arguments` (not recorded)."
        )
        # A digest is never None, and a tuple of many values equals the list.
        assert presented(change({"covariates": digest}), lock).endswith("in `covariates`.")
        many = [f"x{i}" for i in range(300)]
        long_lock = relock(lock, estimator_kwargs={"covariates": many})
        as_tuple = change({"covariates": fit_ledger._value_record(tuple(many))})
        assert presented(as_tuple, long_lock).startswith("has the locked settings")
        shorter = change({"covariates": fit_ledger._value_record(tuple(many[:-1]))})
        assert presented(shorter, long_lock).endswith("It differs in `covariates`.")

    def test_other_ways_to_fit(self, data, lock):
        another = relock(lock, seed=9)
        with FitLedger() as ledger:
            another.fit(data, first_treat="g")
            dd.SunAbraham().fit(data, **STAG)
            table = dd.event_study(data, **STAG, estimator=dd.CallawaySantAnna())
            fitted = dd.CallawaySantAnna().fit(data, **STAG)
            dd.compute_honest_did(fitted.aggregate("event_study"))
        assert ledger.entry_for(table)["seq"] == 2
        no = "is not the locked analysis. "
        by = f"{no}It was run by another lock ({another.sha256[:8]})."
        assert presented(ledger, lock, 0) == f"{by} Its settings are the same."
        wider = relock(lock, params={**lock.params, "alpha": 0.1})
        assert presented(ledger, wider, 0) == f"{by} It differs in `alpha`."
        assert presented(ledger, lock_for(lock, "SunAbraham"), 0) == (
            f"{by} It is a `CallawaySantAnna` fit."
        )
        assert presented(ledger, lock, 1) == f"{no}It is a `SunAbraham` fit."
        assert presented(ledger, lock, 2) == (
            f"{no}It was made through `event_study`; its settings are not compared."
        )
        assert presented(ledger, lock, 4) == (
            "is a check, run on row 3, `aggregate(type=event_study)`."
        )
        assert "- Other design locks in the records: 1." in part(ledger.report(lock=lock))

    def test_checks_without_a_row(self, data, lock):
        elsewhere = dd.CallawaySantAnna().fit(data, **STAG).aggregate("event_study")
        with FitLedger() as ledger:
            dd.compute_honest_did(elsewhere)
            dd.run_placebo_test(
                data, "y", "d", "period", test_type="permutation", unit="unit",
                post_periods=[7, 8], n_permutations=5, seed=1,
            )  # fmt: skip
        assert "whose entry is not known" in presented(ledger, lock, 0)
        assert presented(ledger, lock, 1) == "is a check, run on data A."


# ---------------------------------------------------------------------------
# The section
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def study(data):
    """A fit, a diagnosis, a lock, the locked fit and two more fits."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with FitLedger() as ledger:
            dd.CallawaySantAnna().fit(data, **STAG)
            made = diagnose(data).lock(progress=False, estimand="The effect of `g` | on <b>y</b>.")
            lock_result = made.fit(data, first_treat="g")
            dd.CallawaySantAnna(control_group="not_yet_treated").fit(data, **STAG)
            dd.CallawaySantAnna().fit(data, **STAG)
    return ledger, made, lock_result


class TestSection:
    def test_all_of_it(self, study):
        ledger, made, result = study
        text = ledger.report(result, lock=made)
        assert text.index("### Locked design") < text.index("### Specifications")
        assert part(text).rstrip("\n").splitlines()[2:] == [
            f"Lock `{made.sha256[:8]}`: `CallawaySantAnna`, label `cs`. Estimand stated in the "
            f"lock (not checked): {dd._ledger_report.code(made.estimand)}.",
            "",
            "- Lock made: row 2. 1 call of `diagnose_design` is recorded before it.",
            "- Locked analysis: row 3, run by `DesignLock.fit` with the locked estimator, "
            "settings and columns. Its data differ from the diagnosed panel in: treated units "
            "(20, diagnosed 15).",
            "- Same settings, fitted outside the lock: row 0, before the lock; row 5, after the "
            "lock. Their data and realized design are not compared here; "
            "`DesignLock.reconcile` does that.",
            "- Fits recorded, the locked analysis aside: 1 before the lock, 2 after it. Each "
            "recorded call counts, also where equal ones share a row below.",
            "- Presented row 3 is the locked analysis.",
            "",
            "An entry is recorded when its call ends, and before and after mean the order of the "
            "entries. That order does not prove when the design was fixed.",
        ]
        assert "pre-specified" not in text
        # Without a lock nothing else changes, and an export says the same.
        assert ledger.report(result) == text.replace("### " + part(text) + "\n", "")
        again = FitLedger.from_json(ledger.to_json())
        assert again.report(3, lock=made) == text

    def test_lock_not_in_the_records(self, study):
        ledger, made, _result = study
        other = relock(made, seed=77)
        text = part(ledger.report([3, 4], lock=other))
        assert "The records do not show when the lock was made" in text
        assert "1 call of `diagnose_design` is recorded." in text
        assert "The locked analysis is not in the records." in text
        assert "Same settings, fitted outside the lock: rows 0, 5. Their" in text
        assert "the locked analysis aside: 4. Each" in text
        assert "Other design locks in the records: 1." in text
        assert "before the lock" not in text and "That order" not in text
        assert text.count("- Presented row") == 2
        assert "It states no estimand." in part(ledger.report(lock=relock(made, estimand=None)))

    def test_an_older_ledger_does_not_name_the_lock(self, study):
        _ledger, made, _result = study
        older = without_lock(_ledger, range(len(_ledger)), schema_version="1.2")
        text = part(older.report(3, lock=made))
        assert "- No recorded fit names this lock." in text
        line = "- Run by a lock that the record does not name: row 3. This can be the locked"
        assert line in text and "aside: 1 before the lock, 2 after it." in text
        assert "- Presented row 3 was run by a lock that the record does not name." in text

    def test_a_linked_fit_beside_an_older_one(self, data, lock):
        with FitLedger() as ledger:
            lock.fit(data, first_treat="g")
            lock.fit(data, first_treat="g")
            dd.SunAbraham().fit(data, **STAG)
        text = part(without_lock(ledger, [0]).report(lock=lock))
        assert "- Locked analysis: row 1, run by `DesignLock.fit`" in text
        assert "- Run by a lock that the record does not name: row 0." in text
        assert "the locked analysis aside: 1." in text

    def test_an_older_locked_fit_that_cannot_be_this_one(self, data, lock):
        other = lock_for(lock, "SunAbraham")
        wider = relock(lock, params={**lock.params, "alpha": 0.1})
        with FitLedger() as ledger:
            for made in (other, wider, lock):
                made.fit(data, first_treat="g")
        older = without_lock(ledger, range(3), schema_version="1.2")
        assert presented(older, lock, 0).endswith("It is a `SunAbraham` fit.")
        assert presented(older, lock, 1).endswith("It differs in `alpha`.")
        text = part(older.report(lock=lock))
        assert "- Run by a lock that the record does not name: row 2." in text
        assert "the locked analysis aside: 2." in text

    def test_a_lock_that_only_a_failed_fit_names(self, data, lock):
        with FitLedger() as ledger:
            with pytest.raises(ValueError):
                relock(lock, seed=9).fit(data, treatment="d")
        text = part(ledger.report(lock=lock))
        assert "- Other design locks in the records: 1." in text
        assert "they hold no entry for it" in text

    def test_two_locked_fits(self, data, lock):
        with FitLedger() as ledger:
            lock.fit(data, first_treat="g")
            lock.fit(data[data["unit"] != 0], first_treat="g")
        start = "run by `DesignLock.fit` with the locked estimator, settings and columns. Its data"
        lines = part(ledger.report(lock=lock)).splitlines()
        assert [line for line in lines if line.startswith("- Locked analysis")] == [
            f"- Locked analysis: row 0, {start} differ from the diagnosed panel in: treated "
            "units (20, diagnosed 15).",
            f"- Locked analysis: row 1, {start} differ from the diagnosed panel in: the rows of "
            "the diagnosed periods, units (39, diagnosed 40), treated units (19, diagnosed 15).",
        ]

    def test_an_entry_without_the_details(self, data, lock, monkeypatch):
        """The details cannot be built: the fit still returns, and the entry has the status."""

        def broken(self):
            raise RuntimeError("no")

        monkeypatch.setattr(dd.DesignReconciliationResults, "_ledger_record", broken)
        with FitLedger() as ledger:
            done = lock.fit(data, first_treat="g")
        assert np.isfinite(done.results.att)
        (entry,) = ledger.entries
        assert entry["lock"] == {"sha256": lock.sha256, "status": "deviates"}
        assert "lock: RuntimeError" in entry["recorder_error"] and ledger.verify() is None
        assert (
            "- Locked analysis: row 0, run by `DesignLock.fit`; its checks against the lock: "
            "deviates.\n" in part(ledger.report(lock=lock))
        )

    def test_the_same_fit_before_and_after_the_details_is_one_row(self, data, lock):
        with FitLedger() as ledger:
            lock.fit(data, first_treat="g")
            lock.fit(data, first_treat="g")

        def older(entries):
            for name in ("choices", "design", "differs", "not_checked"):
                del entries[0]["lock"][name]

        assert "| 0, 1 |" in part(edited(ledger, older).report(), "Specifications")

    @pytest.mark.parametrize(
        "details, text",
        [
            (
                dict(status="match", choices="match", design="match"),
                " with the locked estimator, settings and columns. Its data and design match the "
                "diagnosed panel on the checks that were run.",
            ),
            (
                dict(
                    choices="deviates",
                    design="match",
                    differs={"choices": ["alpha"], "design": []},
                    not_checked=["n_pre"],
                ),
                ", but it differs from the lock in: `alpha`. Its data and design match the "
                "diagnosed panel on the checks that were run. Not checked: `n_pre`.",
            ),
            (
                dict(
                    differs={
                        "choices": [],
                        "design": [
                            {"item": "is_balanced", "locked": True, "realized": False},
                            {"item": "a later item", "locked": 1, "realized": 2},
                            {"item": "n_cohorts", "explained": True},
                        ],
                    }
                ),
                " with the locked estimator, settings and columns. Its data differ from the "
                "diagnosed panel in: balanced panel (no, diagnosed yes), `a later item` (2, "
                "diagnosed 1). Not matching the lock for a reason that `DesignLock.reconcile` "
                "gives: adoption cohorts.",
            ),
        ],
    )
    def test_what_the_line_says(self, study, details, text):
        ledger, made, _result = study
        empty = {"choices": [], "design": []}
        if details.get("status") == "match":
            details = {**details, "differs": empty}
        report = edited(ledger, lambda e: e[3]["lock"].update(details)).report(lock=made)
        assert f"- Locked analysis: row 3, run by `DesignLock.fit`{text}\n" in part(report)

    @pytest.mark.parametrize(
        "change",
        [
            lambda held: held.pop("differs"),
            lambda held: held.update(design="fine"),
            lambda held: held.update(design="match"),
            lambda held: held.update(choices="deviates"),
            lambda held: held.update(status="match"),
            lambda held: held.update(not_checked=[1]),
            lambda held: held["differs"].update(design=["n_units"]),
            lambda held: held["differs"]["design"][0].pop("locked"),
            lambda held: held["differs"]["design"][0].update(locked="<b>"),
            lambda held: held["differs"]["design"][0].update(locked=2**70),
            lambda held: held["differs"]["design"][0].update(locked=[1] * 21),
        ],
    )
    def test_details_that_cannot_be_right(self, study, change):
        ledger, made, _result = study
        text = edited(ledger, lambda e: change(e[3]["lock"])).report(lock=made)
        assert "- Row 3" in part(text, "Entries that cannot be read")

    def test_no_unit_name_or_error_text_in_the_details(self):
        frame = make_data(n_periods=40, adoption=39)
        frame["unit"] = [f"secret{unit}" for unit in frame["unit"]]
        units = [f"secret{unit}" for unit in range(5)]
        made = diagnose(
            frame.loc[frame["period"] < 39, ["unit", "period", "y"]],
            first_treat=None,
            cohort_periods=[37],
            n_treated=None,
            treated_units=units,
            n_pre=4,
            n_simulations=90,
        ).lock(progress=False)
        frame["g"] = np.where(frame["unit"].isin(units[1:] + ["secret9"]), 39, 0)
        with FitLedger() as ledger:
            made.fit(frame, first_treat="g")
            made.fit(frame[~frame["unit"].eq("secret1")], first_treat="g")
        first, second = (entry["lock"]["differs"]["design"] for entry in ledger.entries)
        assert first == [{"item": "treated_units"}]
        assert {"item": "treated_units"} in second
        assert "secret" not in json.dumps([entry["lock"] for entry in ledger.entries])

    def test_two_locks_never_share_a_row(self, data, lock):
        with FitLedger() as ledger:
            lock.fit(data, first_treat="g")
            relock(lock, seed=9).fit(data, first_treat="g")
            lock.fit(data, first_treat="g")
        specifications = part(ledger.report(), "Specifications")
        assert "| 0, 2 |" in specifications and "| 1 |" in specifications

    @pytest.mark.parametrize(
        "value", [3, {}, {"sha256": 1, "status": None}, {"sha256": "ab", "status": "fine"}]
    )
    def test_an_edited_lock_key(self, study, value):
        ledger, made, _result = study
        text = edited(ledger, lambda e: e[3].update(lock=value)).report(lock=made)
        assert "- Row 3" in part(text, "Entries that cannot be read")
        assert "so the counts in this part are not reliable" in part(text)
        assert "at least" not in part(text)

    def test_filter(self, study):
        ledger, made, _result = study
        since = ledger.entries[3]["recorded_at"]
        text = part(ledger.report(lock=made, since=since))
        assert "Lock made: row 2 (left out by the filter)." in text
        assert "row 0 (left out by the filter), before the lock; row 5, after the lock" in text
        assert "1 before the lock, 2 after it." in text
        assert "cover all readable entries, whatever the filters" in text

    @pytest.mark.parametrize(
        "wrong, message",
        [
            (lambda lock: "lock.json", "lock takes a DesignLock, not a str"),
            (lambda lock: dataclasses.replace(lock, seed=5), "was edited"),
            (lambda lock: relock(lock, estimator_name="Nope"), "is not one of"),
            (lambda lock: relock(lock, estimator_name=5), "is not one of"),
            (lambda lock: relock(lock, params=[1]), "wrong type in params"),
            (lambda lock: relock(lock, estimand=5), "wrong type in estimand"),
        ],
    )
    def test_refused(self, study, wrong, message):
        ledger, made, _result = study
        with pytest.raises(ValueError, match=message):
            ledger.report(lock=wrong(made))


# ---------------------------------------------------------------------------
# Projects and the command line
# ---------------------------------------------------------------------------

PLAN = """
import sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, sys.argv[1])
import diff_diff as dd
from test_ledger_lock import STAG, diagnose, make_data

data = make_data()
dd.CallawaySantAnna().fit(data, **STAG)
lock = diagnose(data).lock(progress=False)
with open("lock.json", "w", encoding="utf-8") as handle:
    handle.write(lock.to_json())
"""
RUN = """
import sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, sys.argv[1])
import diff_diff as dd
from test_ledger_lock import STAG, make_data

data = make_data()
with open("lock.json", encoding="utf-8") as handle:
    lock = dd.DesignLock.from_json(handle.read())
lock.fit(data, first_treat="g")
dd.SunAbraham().fit(data, **STAG)
"""


def python(*args, cwd, code=0):
    drop = {
        _ledger_files.VARIABLE,
        _ledger_files.LABEL_VARIABLE,
        *_ledger_files.SESSION_VARIABLES,
    }
    env = {key: value for key, value in os.environ.items() if key not in drop}
    env.update(PYTHONPATH=REPO, PYTHONIOENCODING="utf-8")
    done = subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert done.returncode == code, done.stderr
    return done


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("lock").resolve()
    python("-m", "diff_diff", "ledger", "on", str(root), cwd=root)
    for name, text in (("plan.py", PLAN), ("run.py", RUN)):
        (root / name).write_text(textwrap.dedent(text))
        python(name, os.path.dirname(os.path.abspath(__file__)), cwd=root)
    return root


class TestProject:
    def report(self, root, *args, code=0):
        return python("-m", "diff_diff", "ledger", "report", *args, cwd=root, code=code)

    def test_two_processes(self, project):
        lock = dd.DesignLock.from_json((project / "lock.json").read_text())
        ledger = FitLedger.from_project(str(project))
        text = ledger.report(4, lock=lock)
        locked = part(text)
        assert "Lock made: row 2. 1 call of `diagnose_design` is recorded before it." in locked
        assert "Locked analysis: row 3" in locked
        assert "1 before the lock, 1 after it." in locked
        assert "it comes from the local clock of each" in locked
        assert "- Presented row 4 is not the locked analysis. It is a `SunAbraham` fit." in locked
        done = self.report(project, "--lock", "lock.json", "--presented", "4")
        assert done.stdout == text + "\n" and not done.stderr
        assert (
            "design steps:    2" in python("-m", "diff_diff", "ledger", "show", cwd=project).stdout
        )

    def test_a_lock_made_while_a_fit_is_reconciled(self, data, lock, tmp_path, monkeypatch):
        """The entry of ``lock.fit`` gets the time its call ends, not its inner fit."""
        diagnosis = diagnose(data)
        real, made = design.DesignLock._reconcile, []

        def slow(*args, **kwargs):
            made.append(diagnosis.lock(progress=False))
            return real(*args, **kwargs)

        for name in (_ledger_files.VARIABLE, _ledger_files.LABEL_VARIABLE):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(design.DesignLock, "_reconcile", slow)
        try:
            FitLedger.project_on()
            with FitLedger() as ledger:
                relock(lock, seed=9).fit(data, first_treat="g")
            records = FitLedger.from_project()
        finally:
            fit_ledger._stop_project()
        for found in (ledger, records):
            assert [entry["class_name"] for entry in found.entries] == [
                "DesignLock",
                "CallawaySantAnna",
            ]
            assert "0 before the lock, 1 after it." in part(found.report(lock=made[0]))

    def test_files_that_hold_no_lock(self, project):
        lock = dd.DesignLock.from_json((project / "lock.json").read_text())
        for index, (content, message) in enumerate(
            (
                (None, "No such file"),
                ("{", "--lock"),
                ("[1]", "read from a dictionary"),
                ("{}", "missing key"),
                (b"\xff\xfe\x00", "--lock"),
                (relock(lock, estimator_name="Nope").to_json(), "is not one of"),
                (relock(lock, estimator_name=5).to_json(), "is not one of"),
                (lock.to_json().replace('"seed": 1', '"seed": 2'), "was edited"),
            )
        ):
            path = project / f"wrong{index}.json"
            if isinstance(content, bytes):
                path.write_bytes(content)
            elif content is not None:
                path.write_text(content)
            done = self.report(project, "--lock", path.name, code=2)
            assert not done.stdout and message in done.stderr
            assert len(done.stderr.splitlines()) == 1
