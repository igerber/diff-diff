"""``FitLedger.report``: the section that lists every recorded entry."""

import copy
import json
import os
import re
import subprocess
import sys
import textwrap
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from diff_diff import FitLedger, _ledger_files, _ledger_report, diagnostics, fit_ledger

REPO = os.path.dirname(os.path.dirname(os.path.abspath(dd.__file__)))
VARIABLE = _ledger_files.VARIABLE
LABEL = _ledger_files.LABEL_VARIABLE
DID = dict(outcome="outcome", treatment="treated", post="post")
DAMAGED = "**The records are damaged or incomplete, so entries can be missing here**"
STAG = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def two_period():
    return dd.generate_did_data(n_units=20, n_periods=4, seed=1)


@pytest.fixture(scope="module")
def staggered():
    return dd.generate_staggered_data(n_units=60, n_periods=6, seed=1)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    root = root.resolve()
    for name in (VARIABLE, LABEL, *_ledger_files.SESSION_VARIABLES):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(root)
    yield root
    fit_ledger._stop_project()


@pytest.fixture
def project(folder):
    FitLedger.project_on()
    return folder


def fit(data, **settings):
    return dd.DifferenceInDifferences(**settings).fit(data, **DID)


class Uses(dd.DifferenceInDifferences):
    """Takes an earlier result, and returns nothing the ledger knows."""

    def fit(self, data, results=None, other=None):
        return None


class NaNInference(dd.DifferenceInDifferences):
    def fit(self, data, *args, **kwargs):
        result = super().fit(data, **DID)
        result.se = result.t_stat = result.p_value = np.nan
        result.conf_int = (np.nan, np.nan)
        return result


# -- reading the section ----------------------------------------------------


def part(text, heading):
    """The lines under ``### heading``, or None when the section has none."""
    parts = re.split(r"^### ", text, flags=re.M)[1:]
    return next((p.split("\n", 1)[1] for p in parts if p.startswith(heading + "\n")), None)


def table(text, heading):
    """The first table under ``heading`` as dicts by column name."""
    lines = (part(text, heading) or "").splitlines()
    rows = []
    for line in lines:
        if line.startswith("|"):
            rows.append([c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]])
        elif rows:
            break
    return [dict(zip(rows[0], cells)) for cells in rows[2:]]


def numbers(cell):
    return [int(n) for n in re.findall(r"\d+", cell)]


def own_rows(text):
    """The row numbers each entry is listed by, over all parts."""
    found = []
    for heading in ("Specifications", "Checks", "Failed calls"):
        for row in table(text, heading):
            found += numbers(row["Row"])
    for line in (part(text, "Entries that cannot be read") or "").splitlines():
        if line.startswith("- Row "):
            found += numbers(line)
    return found


def files(root):
    return sorted((root / ".diff-diff" / "records").glob("*.jsonl"))


def rewrite(path, change, digests=False):
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    change(lines)
    if digests:
        previous = ""
        for line in lines:
            line["prev_digest"] = previous
            previous = line["digest"] = _ledger_files.entry_digest(line)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def loaded(ledger, change):
    """``ledger`` exported, edited by ``change(entries)`` and loaded again."""
    held = ledger.to_dict()
    change(held["entries"])
    return FitLedger.from_json(json.dumps(held))


# ---------------------------------------------------------------------------


class TestSettings:
    def test_one_parameter_covariates_and_data(self, staggered):
        with FitLedger() as ledger:
            dd.CallawaySantAnna().fit(staggered, **STAG)
            dd.CallawaySantAnna(control_group="not_yet_treated").fit(staggered, **STAG)
            dd.CallawaySantAnna().fit(staggered[staggered.unit != 0], **STAG)
        text = ledger.report()
        rows = table(text, "Specifications")
        assert [row["Settings that differ"] for row in rows] == [
            "`control_group=never_treated`",
            "`control_group=not_yet_treated`",
            "`control_group=never_treated`",
        ]
        assert [row["Data"] for row in rows] == ["A", "A", "B"]
        assert f"A: {len(staggered)} rows" in text and f"B: {len(staggered) - 6} rows" in text
        assert "`base_period=varying`" in text and "covariates" not in text

    def test_covariates(self, two_period):
        data = two_period.assign(x=np.arange(len(two_period)) % 7)
        with FitLedger() as ledger:
            fit(data)
            dd.DifferenceInDifferences().fit(data, **DID, covariates=["x"])
        rows = table(ledger.report(), "Specifications")
        assert [row["Settings that differ"] for row in rows] == [
            "`covariates=None`",
            '`covariates=["x"]`',
        ]

    def test_an_argument_only_one_fit_was_given(self, two_period):
        class Extra(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                return super().fit(data, **DID)

        with FitLedger() as ledger:
            Extra().fit(two_period)
            Extra().fit(two_period, note=None)
        rows = table(ledger.report(), "Specifications")
        assert [row["Settings that differ"] for row in rows] == ["`note` not passed", "`note=None`"]

    def test_triple_difference_designs(self):
        pooled = dd.generate_ddd_data(n_per_cell=20, seed=1)
        panel = dd.generate_staggered_ddd_data(n_units=80, seed=1)
        with FitLedger() as ledger:
            dd.TripleDifference().fit(
                pooled, outcome="outcome", group="group", partition="partition", post="time"
            )
            dd.TripleDifference().fit(
                panel,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                partition="eligibility",
            )
        first, second = (
            row["Settings that differ"] for row in table(ledger.report(), "Specifications")
        )
        assert "`group=group`" in first and "`partition=partition`" in first
        assert "`first_treat=first_treat`" in second and "`partition=eligibility`" in second

    def test_a_value_that_differs_between_estimators(self, two_period):
        with FitLedger() as ledger:
            fit(two_period, alpha=0.1)
            dd.TwoWayFixedEffects().fit(two_period, **DID, unit="unit")
        first, second = (
            row["Settings that differ"] for row in table(ledger.report(), "Specifications")
        )
        assert "`alpha=0.1`" in first and "`alpha=0.05`" in second

    def test_a_name_in_constructor_and_fit(self, staggered):
        X, y = np.c_[np.ones(20), np.arange(20.0)], np.arange(20.0) ** 1.5
        clusters = np.arange(20) // 4
        with FitLedger() as ledger:
            dd.LinearRegression(cluster_ids=clusters).fit(X, y)
            study = dd.CallawaySantAnna().fit(staggered, **STAG).aggregate("event_study")
            dd.HonestDiD(M=1.0).fit(study, M=2.0)
        text = ledger.report()
        assert re.search(r"`cluster_ids \(constructor\)=array 20 \([0-9a-f]{8}\)`", text)
        assert "`M (constructor)=1.0`" in text and "`M (fit)=2.0`" in text

    def test_objects(self, staggered):
        from diff_diff import SurveyDesign

        data = staggered.assign(w=1.0 + staggered.unit % 3)

        class Learner:
            def __init__(self, depth=3):
                self.depth = depth

        with FitLedger() as ledger:
            dd.CallawaySantAnna().fit(data, **STAG, survey_design=SurveyDesign(weights="w"))
            Uses().fit(two := data.head(3), other=Learner(depth=4))
            Uses().fit(two, other=[1, float("nan"), pd.Timestamp("2020-01-02")])
            Uses().fit(two, other=list(range(500)))
        text = ledger.report()
        assert "`survey_design=SurveyDesign(" in text and "weights=w" in text
        assert "`other=Learner(depth=4)`" in text
        assert "`other=[1, nan, Timestamp(2020-01-02 00:00:00)]`" in text
        assert re.search(r"`other=list of 500 \([0-9a-f]{8}\)`", text)

    def test_different_values_never_look_the_same(self, two_period):
        long = "x" * 400
        values = [
            None, "None", 1, 1.0, True, "1", "", " ", "a`b", "a'b", "a\nb", "a b", "a|b",
            long + "1", long + "2", ["a, b"], ["a", "b"], "row 1", {"$from_entry": 0},
        ]  # fmt: skip
        with FitLedger() as ledger:
            for value in values:
                Uses().fit(two_period, other=value)
        cells = [row["Settings that differ"] for row in table(ledger.report(), "Specifications")]
        assert len(set(cells)) == len(values)
        assert "from row" not in "".join(cells)


class TestListing:
    @pytest.fixture(scope="class")
    def every_kind(self, two_period, staggered):
        with warnings.catch_warnings(), FitLedger() as ledger:
            warnings.simplefilter("ignore")
            fit(two_period)
            fit(two_period)  # equal to the first
            NaNInference().fit(two_period)
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            study = cs.aggregate("event_study")
            dd.HonestDiD().fit(study)
            dd.HonestDiD().sensitivity_analysis(study, M_grid=[0, 1])
            dd.HonestDiD().sensitivity_analysis(study, M_grid=list(np.linspace(0, 2, 21)))
            with pytest.raises(ValueError):
                dd.DifferenceInDifferences().fit(
                    two_period, outcome="wage of unit 12", treatment="treated", post="post"
                )
            dd.LinearRegression().fit(
                np.random.default_rng(0).normal(size=(300, 220)), np.ones(300)
            )
            diagnostics.permutation_test(two_period, **DID, unit="unit", n_permutations=10, seed=1)
            diagnostics.leave_one_out_test(two_period, **DID, unit="unit")
            Uses().fit(two_period, other=(i for i in range(2)))
            Uses().fit(two_period, other=(i for i in range(2)))
            treat = (staggered.first_treat > 0) & (staggered.period >= staggered.first_treat)
            dd.LPDiD(pre_window=2, post_window=2).fit(
                staggered.assign(treat=treat.astype(int)),
                outcome="outcome",
                unit="unit",
                time="period",
                treatment="treat",
                only_event=True,
            )
        return ledger

    def test_every_entry_once(self, every_kind):
        text = every_kind.report()
        assert sorted(own_rows(text)) == list(range(len(every_kind)))
        assert text.splitlines()[2] == f"{len(every_kind)} entries: every one that was recorded."

    def test_every_setting_is_shown(self, every_kind):
        text = every_kind.report()
        for entry in every_kind.entries:
            for name, value in (entry["params"] or {}).items():
                assert value is None or f"`{name}" in text, name

    def test_repeats(self, every_kind):
        rows = [row["Row"] for row in table(every_kind.report(), "Specifications")]
        assert rows[0] == "0, 1"
        entries = every_kind.entries
        generators = [i for i, e in enumerate(entries) if "recorder_error" in e]
        assert len(generators) == 2 and all(str(i) in rows for i in generators)

    def test_a_different_result_is_a_row_of_its_own(self, two_period):
        with FitLedger() as ledger:
            fit(two_period)
            fit(two_period)
        edited = loaded(ledger, lambda entries: entries[1]["result"].update(att=9.0))
        assert [row["Row"] for row in table(edited.report(), "Specifications")] == ["0", "1"]

    def test_no_result_recorded(self, two_period):
        with FitLedger() as ledger:
            Uses().fit(two_period)
            Uses().fit(two_period)
        rows = table(ledger.report(), "Specifications")
        assert [(row["Row"], row["Estimate"]) for row in rows] == [
            ("0", "not recorded"),
            ("1", "not recorded"),
        ]

    def test_undefined_and_vector_results(self, every_kind):
        rows = {row["Row"]: row for row in table(every_kind.report(), "Specifications")}
        undefined = rows["2"]
        assert (undefined["SE"], undefined["p-value"]) == ("nan", "nan")
        assert undefined["95% CI"] == "[nan, nan]"
        cells = [row["Estimate"] for row in rows.values()]
        assert any("221 coefficients" in c and "the first 200 are recorded" in c for c in cells)
        assert any(re.match(r"\d+ coefficients, in `to_dataframe", c) for c in cells)

    def test_levels(self, two_period):
        with FitLedger() as ledger:
            fit(two_period)
            fit(two_period, alpha=0.1)
        rows = table(ledger.report(), "Specifications")
        assert rows[0]["CI"].endswith("(95%)") and rows[1]["CI"].endswith("(90%)")
        edited = loaded(ledger, lambda entries: [e["params"].pop("alpha") for e in entries])
        assert "(level not recorded)" not in table(ledger.report(), "Specifications")[0]["CI"]
        cells = [row["CI"] for row in table(edited.report(), "Specifications")]
        assert all(cell.endswith("(level not recorded)") for cell in cells)

    def test_failed_call(self, every_kind):
        (row,) = table(every_kind.report(), "Failed calls")
        assert row["Error"] == "`ValueError`" and row["Data"] == "A"
        assert "Missing columns" not in every_kind.report()

    def test_error_texts_are_not_printed(self, two_period, monkeypatch):
        def broken(*_args):
            raise ValueError("wage 98765 of unit 12")

        monkeypatch.setattr(fit_ledger, "_result_record", broken)
        with FitLedger() as ledger:
            fit(two_period)
        assert "98765" in ledger.entries[0]["recorder_error"]
        text = ledger.report()
        assert "98765" not in text and "recorded only in part" in text
        assert "1 fit was recorded only in part" in part(text, "What this list can miss")

    def test_what_could_not_be_recorded(self, every_kind):
        rows = table(every_kind.report(), "Specifications")
        cells = [row["Settings that differ"] for row in rows if "generator" in str(row)]
        assert len(cells) == 2
        for cell in cells:
            assert "`other=<not recorded: generator>`" in cell
            assert cell.endswith("recorded only in part")

    def test_checks(self, every_kind):
        text = every_kind.report()
        rows = table(text, "Checks")
        source = next(
            i for i, e in enumerate(every_kind.entries) if e["class_name"] == "CallawaySantAnna"
        )
        honest = [row for row in rows if "HonestDiD" in row["Check"]]
        assert len(honest) == 3
        for row in honest:
            assert row["Run on"] == f"row {source}, `aggregate(type=event_study)`"
        assert "2 rows, below" in honest[1]["Recorded numbers"]
        assert '21 rows, in `to_dataframe()["grid"]`' in honest[2]["Recorded numbers"]
        assert "| `M` | `bound_lower` |" in text
        permutation = next(row for row in rows if "permutation" in row["Check"])
        assert permutation["Run on"] == "data A"
        assert "`p_value=" in permutation["Recorded numbers"]
        assert "For a `permutation` test, `se` and `conf_int`" in text
        assert "For a `leave_one_out` test, `se` and `conf_int`" in text

    def test_a_grid_of_twenty_rows_is_printed(self, staggered):
        with FitLedger() as ledger:
            study = dd.CallawaySantAnna().fit(staggered, **STAG).aggregate("event_study")
            dd.HonestDiD().sensitivity_analysis(study, M_grid=list(np.linspace(0, 2, 20)))
        assert "20 rows, below" in ledger.report()
        assert "For a `" not in ledger.report()

    def test_mixed_positional_arguments(self, two_period):
        class Windowed(dd.DifferenceInDifferences):
            def fit(self, *args):
                return super().fit(args[0], **DID)

        with FitLedger() as ledger:
            first = fit(two_period)
            for window in (2, 4):
                Windowed().fit(two_period, first, window)
        rows = table(ledger.report(), "Specifications")
        assert [row["Settings that differ"] for row in rows[1:]] == ["`args[2]=2`", "`args[2]=4`"]
        assert [row["Data"] for row in rows] == ["A", "A (`args[0]`)", "A (`args[0]`)"]
        assert "`args[1]` from row 0" in ledger.report()
        # A check with the same arguments: its source, data and window are all shown.
        checks = loaded(ledger, lambda entries: [e.update(kind="diagnostic") for e in entries[1:]])
        rows = table(checks.report(), "Checks")
        assert [row["Run on"] for row in rows] == ["row 0; data A (`args[0]`)"] * 2
        assert [row["Settings that differ"] for row in rows] == ["`args[2]=2`", "`args[2]=4`"]

    def test_event_study_function(self, staggered):
        with FitLedger() as ledger:
            study = dd.event_study(staggered, estimator="CS", **STAG)
        entry = ledger.entries[0]["result"]
        (row,) = table(ledger.report(study), "Specifications")
        n = len(study.event_time)
        # The number is the overall ATT, not one of the estimates returned.
        assert row["Estimate"] == (
            f"{entry['att']:.4g} (overall ATT; {n} event-time estimates in "
            '`to_dataframe()["coefficients"]`)'
        )
        assert row["SE"] == f"{entry['se']:.4g}"

    def test_a_result_that_was_not_traced(self, staggered):
        study = dd.CallawaySantAnna().fit(staggered, **STAG).aggregate("event_study")
        with FitLedger() as ledger:
            dd.HonestDiD().fit(study)
        (row,) = table(ledger.report(), "Checks")
        assert re.fullmatch(
            r"`EventStudyResults` \([0-9a-f]{8}\), whose entry is not known", row["Run on"]
        )

    def test_placebo_battery(self, two_period):
        with FitLedger() as ledger:
            diagnostics.run_placebo_test(
                two_period,
                outcome="outcome",
                treatment="treated",
                time="period",
                unit="unit",
                post_periods=[2, 3],
                test_type="leave_one_out",
            )
        assert "For a `leave_one_out` test" in ledger.report()

    def test_empty(self):
        text = FitLedger().report()
        assert "No fits are recorded." in text and part(text, "Specifications") is None
        text = FitLedger().report(since="2026-01-01")
        assert "No fits are recorded; the filter was recorded since `2026-01-01" in text

    def test_edited_text_never_breaks_the_encoding(self, every_kind, two_period):
        # Any one text of a record replaced by text that UTF-8 cannot hold.
        earlier = fit(two_period)
        with FitLedger() as ledger:
            Uses().fit(two_period, results=earlier)
        whole = json.loads(every_kind.to_json())
        whole["entries"] += json.loads(ledger.to_json())["entries"]

        def places(value, at=()):
            for key, item in (
                value.items()
                if isinstance(value, dict)
                else enumerate(value) if isinstance(value, list) else ()
            ):
                yield from places(item, (*at, key))
                if isinstance(item, str):
                    yield (*at, key)

        found = {}
        for at in places(whole["entries"]):
            found.setdefault((whole["entries"][at[0]]["class_name"], *at[1:]), at)
        assert any(at[-1] == "content_digest" for at in found.values())
        for at in found.values():
            edited = json.loads(json.dumps(whole))
            target = edited["entries"]
            for key in at[:-1]:
                target = target[key]
            target[at[-1]] = "ab\ud800`|cd"
            text = FitLedger.from_json(json.dumps(edited)).report()
            assert "\ud800" not in text, at

    def test_same_after_an_export(self, every_kind):
        assert FitLedger.from_json(every_kind.to_json()).report() == every_kind.report()

    def test_no_side_effects(self, every_kind, folder):
        before = copy.deepcopy(every_kind.to_dict())
        with FitLedger() as other:
            every_kind.report(0)
        assert every_kind.to_dict() == before and len(other) == 0
        assert list(folder.iterdir()) == []


class TestPresented:
    def test_result_entry_and_row(self, two_period):
        with FitLedger() as ledger:
            first = fit(two_period)
            fit(two_period, alpha=0.1)
        texts = {
            ledger.report(item)
            for item in (first, ledger.entry_for(first), ledger.entries[0], 0, np.int64(0), [first])
        }
        (text,) = texts
        assert "Presented, as marked by the author: row 0." in text
        assert table(text, "Specifications")[0]["Row"] == "**0**"
        assert "No entry is marked" in ledger.report()
        assert "row 0; row 1." in ledger.report([first, 1, 0])

    def test_loaded(self, two_period):
        with FitLedger() as ledger:
            result = fit(two_period)
        again = FitLedger.from_json(ledger.to_json())
        assert again.report(again.entries[0]) == again.report(0) == ledger.report(result)
        with pytest.raises(ValueError, match="row number"):
            again.report(result)
        with pytest.raises(ValueError, match="entry_for"):
            again.report(again.entry_for(result))

    def test_a_merged_row(self, two_period):
        with FitLedger() as ledger:
            fit(two_period)
            second = fit(two_period)
        assert table(ledger.report(second), "Specifications")[0]["Row"] == "0, **1**"

    def test_aggregate(self, staggered):
        with FitLedger() as ledger:
            result = dd.CallawaySantAnna().fit(staggered, **STAG)
            study = result.aggregate("event_study")
        text = ledger.report(study, "The effect\nat horizon 2, *averaged*.")
        assert "row 0 (through `aggregate(type=event_study)`)" in text
        assert "(author's statement, not checked): The effect at horizon 2, *averaged*." in text
        with pytest.raises(ValueError, match=r"the result that fit\(\) returned"):
            ledger.report(result.aggregate("event_study"))  # nothing recorded then

    def test_a_check(self, staggered):
        with FitLedger() as ledger:
            study = dd.CallawaySantAnna().fit(staggered, **STAG).aggregate("event_study")
            bounds = dd.HonestDiD().fit(study)
        assert table(ledger.report(bounds), "Checks")[0]["Row"] == "**1**"

    def test_wooldridge_changed_in_place(self, staggered):
        with FitLedger() as ledger:
            result = dd.WooldridgeDiD().fit(staggered, **STAG)
        assert "by the author: row 0." in ledger.report(result)
        result.aggregate("simple", weights="cohort_share")
        assert "row 0 (the result was changed after it was recorded)" in ledger.report(result)
        fit_ledger._LINKED_DIGESTS.pop(id(result))
        assert "row 0 (whether the result was changed" in ledger.report(result)

    @pytest.mark.parametrize("where", ["with", "project"])
    def test_a_regression_fitted_again(self, project, where):
        rng = np.random.default_rng(0)
        X, noise = rng.normal(size=(50, 1)), rng.normal(size=50)
        regression = dd.LinearRegression(vcov_type="hc2")
        with FitLedger() as single:
            regression.fit(X, 3 * X[:, 0] + noise)
            regression.fit(X, 5 * X[:, 0] + noise)

        def report(presented):
            return (FitLedger.from_project() if where == "project" else single).report(presented)

        FitLedger.project_off()
        assert "marked by the author: row 1." in report(regression)
        array = regression.coefficients_
        assert single.entry_for(array) is None  # no result of its own
        with pytest.raises(ValueError, match="the ndarray is not recorded"):
            report(array)
        # Not recorded: refitting with the same arguments leaves the recorded
        # coefficients identical, yet report() still refuses the reused object.
        before = fit_ledger._coefficient_record(regression)
        regression.fit(X, 5 * X[:, 0] + noise)
        assert fit_ledger._coefficient_record(regression) == before
        with pytest.raises(ValueError, match="LinearRegression only until it is fitted again"):
            report(regression)
        # Changing df_adjustment changes the recorded p-values and intervals.
        regression.fit(X, 5 * X[:, 0] + noise, df_adjustment=4)
        after = fit_ledger._coefficient_record(regression)
        assert after["estimate"] == before["estimate"] and after["se"] == before["se"]
        assert after["p_value"] != before["p_value"]
        assert "marked by the author: row 1." in report(1)

    def test_a_regression_recorded_elsewhere_since(self):
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(50, 1)), rng.normal(size=50)
        regression = dd.LinearRegression()
        with FitLedger() as first:
            regression.fit(X, y)
        with FitLedger() as second:
            regression.fit(X, y + X[:, 0])
        assert "marked by the author: row 0." in second.report(regression)
        with pytest.raises(ValueError, match="is not recorded in this ledger"):
            first.report(regression)

    def test_a_project(self, project, two_period, tmp_path):
        first = fit(two_period)
        fit(two_period, alpha=0.1)
        ledger = FitLedger.from_project()
        text = ledger.report(first)
        assert table(text, "Specifications")[0]["Row"] == "**0**"
        assert ledger.report(ledger.entries[0]) == ledger.report(0) == text
        assert FitLedger.from_json(ledger.to_json()).report(first) == text
        other = tmp_path / "other"
        other.mkdir()
        FitLedger.project_on(other)  # the process moves on
        fit(two_period)
        again = FitLedger.from_project(project).report(first)
        assert table(again, "Specifications") == table(text, "Specifications")
        with pytest.raises(ValueError, match="only to the process"):
            FitLedger.from_project(other).report(first)
        with pytest.raises(ValueError, match="only to the process"):
            ledger.report(copy.copy(first))

    @needs_fork
    def test_a_forked_child(self, project, two_period):
        script = project / "a.py"
        script.write_text(textwrap.dedent("""
                import os
                import diff_diff as dd
                data = dd.generate_did_data(n_units=20, n_periods=4, seed=1)
                fit = dd.DifferenceInDifferences().fit
                result = fit(data, outcome="outcome", treatment="treated", post="post")
                child = os.fork()
                if child == 0:
                    text = dd.FitLedger.from_project().report(result)
                    os._exit(0 if "author: row 0." in text else 1)
                assert os.waitpid(child, 0)[1] == 0
                """))
        env = {**os.environ, "PYTHONPATH": REPO}
        done = subprocess.run(
            [sys.executable, "-W", "ignore", str(script)],
            env=env, cwd=project, capture_output=True, text=True, timeout=300,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr

    @pytest.mark.parametrize(
        "item, message",
        [
            (None, "entry_for"),
            ([0, None], "entry_for"),
            ([], "empty list"),
            (True, "not True"),
            (1.5, "row number"),
            ("0", "not '0'"),
            (-1, "no row -1"),
            (7, "2 entries"),
            ({"a": 1}, "the results in the dict"),
            ({"seq": 0, "digest": "ab"}, "that entry is not recorded"),
            (object(), "the object is not recorded"),
            (1, "failed"),
        ],
    )
    def test_refused(self, two_period, item, message):
        with FitLedger() as ledger:
            fit(two_period)
            with pytest.raises(ValueError):
                dd.DifferenceInDifferences().fit(two_period, outcome="nope", treatment="treated")
        with pytest.raises(ValueError, match=re.escape(message)):
            ledger.report(item)

    def test_results_in_a_dict(self, two_period):
        kwargs = dict(outcome="outcome", treatment="treated", time="period", unit="unit")
        with FitLedger() as ledger:
            tests = diagnostics.run_all_placebo_tests(
                two_period,
                pre_periods=[0, 1],
                post_periods=[2, 3],
                n_permutations=5,
                seed=1,
                **kwargs,
            )
        assert len(ledger) == 1
        with pytest.raises(ValueError, match="the results in the dict"):
            ledger.report(tests)
        held = next(test for test in tests.values() if not isinstance(test, dict))
        assert table(ledger.report(held), "Checks")[0]["Row"] == "**0**"

    @pytest.mark.parametrize("derivation", ["", " ", 3])
    def test_derivation(self, two_period, derivation):
        with FitLedger() as ledger:
            fit(two_period)
        with pytest.raises(ValueError, match="needs presented"):
            ledger.report(derivation="x")
        with pytest.raises(ValueError, match="must be a sentence"):
            ledger.report(0, derivation)


@pytest.fixture
def runs(folder, two_period, staggered, monkeypatch):
    """Two runs of the same work under different labels: a fit, a check of it."""
    for label in ("wage/a", "wage/[b]"):
        monkeypatch.setenv(LABEL, label)
        FitLedger.project_on()
        study = dd.CallawaySantAnna().fit(staggered, **STAG).aggregate("event_study")
        dd.HonestDiD().fit(study)
        fit_ledger._stop_project()
    monkeypatch.delenv(LABEL)
    return folder


class TestProjects:
    def test_rows_across_runs(self, runs):
        text = FitLedger.from_project().report()
        assert [row["Row"] for row in table(text, "Specifications")] == ["0, 2"]
        (check,) = table(text, "Checks")
        assert check["Row"] == "1, 3"
        assert "row 0, `aggregate" in check["Run on"] and "row 2, `aggregate" in check["Run on"]

    def test_label(self, runs):
        ledger = FitLedger.from_project()
        text = ledger.report(label="wage/a")
        assert "2 entries match label `wage/a`; 2 of the 4 recorded are left out." in text
        assert sorted(own_rows(text)) == [0, 1]
        assert own_rows(ledger.report(label="wage/[b]")) == [2, 3]
        assert len(own_rows(ledger.report(label="wage/*"))) == 4
        assert len(own_rows(ledger.report(label=["wage/a", "wage/?b?"]))) == 4
        assert "0 entries match label `w`; 4 of the 4" in ledger.report(label="w")
        assert len(own_rows(ledger.report(script="*"))) == 4
        with pytest.raises(ValueError, match="left out by the filters"):
            ledger.report(0, label="wage/[b]")
        for wrong in ([], 3, [3]):
            with pytest.raises(ValueError, match="label"):
                ledger.report(label=wrong)

    def test_an_entry_without_a_label(self, project, two_period):
        fit(two_period)
        assert "1 of the 1 recorded are left out" in FitLedger.from_project().report(label="*")

    def test_since(self, runs):
        ledger = FitLedger.from_project()
        text = ledger.entries[2]["recorded_at"]
        time = datetime.fromisoformat(text)
        for since in (
            text, text.replace("+00:00", ""), text.replace("+00:00", "Z"), time,
            time.astimezone(timezone(timedelta(hours=5))),
        ):  # fmt: skip
            assert sorted(own_rows(ledger.report(since=since))) == [2, 3]
        with pytest.raises(ValueError, match="without a time zone"):
            ledger.report(since=time.replace(tzinfo=None))
        for wrong in ("yesterday", 3):
            with pytest.raises(ValueError, match="must be a time"):
                ledger.report(since=wrong)

    def test_a_source_that_is_left_out_or_missing(self, runs):
        ledger = FitLedger.from_project()
        since = ledger.entries[3]["recorded_at"]
        (check,) = table(ledger.report(since=since), "Checks")
        assert check["Run on"].startswith("row 2, left out by the filter")
        path = next(path for path in files(runs) if '"wage/a"' in path.read_text())
        rewrite(path, lambda lines: lines.pop(1))
        text = FitLedger.from_project().report()
        assert "an entry that is not in the records" in text
        assert "The records do not verify" in part(text, "What this list can miss")

    def test_copies_that_differ(self, project, two_period, staggered):
        result = dd.CallawaySantAnna().fit(staggered, **STAG)
        dd.HonestDiD().fit(result.aggregate("event_study"))
        (path,) = files(project)
        other = path.with_name("20200101T000000Z-copy.jsonl")
        other.write_text(path.read_text())

        def change(lines):
            lines[0]["label"] = "copy"
            lines[1]["result"]["att"] = 9.0

        rewrite(other, change, digests=True)
        ledger = FitLedger.from_project()
        assert len(ledger) == 4
        with pytest.raises(ValueError, match="matches rows"):
            ledger.report(result)
        text = ledger.report(0)
        assert "ambiguous: rows " in table(text, "Checks")[0]["Run on"]
        assert len(own_rows(ledger.report(label="copy"))) == 4  # either copy's label counts

    def test_a_with_ledger_has_no_labels(self, two_period):
        with FitLedger() as ledger:
            fit(two_period)
        with pytest.raises(ValueError, match="project ledger"):
            ledger.report(label="a")
        assert "1 entry matches recorded since" in ledger.report(since="2020-01-01")


class TestNotes:
    def notes(self, text):
        return part(text, "What this list can miss")

    def test_a_sound_ledger(self, two_period):
        with FitLedger() as ledger:
            fit(two_period)
            assert "still open" in self.notes(ledger.report())
        assert self.notes(ledger.report()).count("\n- ") == 1
        assert "while recording was on" in self.notes(ledger.report())

    @pytest.mark.parametrize(
        "change",
        [
            lambda e: e.update(result="edited"),
            lambda e: e.update(result={"att": "x"}),
            lambda e: e.update(result={"att": 1.0, "conf_int": 3}),
            lambda e: e.update(result={"vector": True}),
            lambda e: e.update(result={"grid": {"n": 3, "columns": {"M": [1]}}}),
            lambda e: e.update(kind="diagnostic", result={"grid": {"n": 3, "columns": {}}}),
            lambda e: e.update(result={"grid": {"n": 0, "columns": {"M": [1, 2]}}}),
            lambda e: e.update(result={"vector": True, "n": 1, "coefficients": {"key": [0, 1]}}),
            lambda e: e.update(params="x"),
            lambda e: e.update(status="fine"),
            lambda e: e.pop("recorded_at"),
            lambda e: e.update(seq="0"),
            lambda e: e.update(arguments={"results": {"$from_entry": "a"}}),
            lambda e: e.update(arguments={"results": {"results": "A", "derived_from": 3}}),
        ],
    )
    def test_an_entry_that_cannot_be_read(self, two_period, change):
        with FitLedger() as ledger:
            fit(two_period)
            fit(two_period, alpha=0.1)
        edited = loaded(ledger, lambda entries: change(entries[0]))
        text = edited.report(since="2099-01-01")
        assert "- Row 0" in part(text, "Entries that cannot be read")  # whatever the filter
        text = edited.report()
        assert own_rows(text) == [1, 0] and "do not verify" in self.notes(text)
        with pytest.raises(ValueError, match="cannot be read"):
            edited.report(0)

    @pytest.mark.parametrize("place", ["params", "nested", "status"])
    def test_a_reference_that_is_none(self, two_period, place):
        with FitLedger() as ledger:
            for alpha in (0.05, 0.1):
                dd.DifferenceInDifferences(alpha=alpha).fit(two_period, **DID)
        exported = json.loads(ledger.to_json())
        reference = {"$from_entry": "first"}
        first = exported["entries"][0]
        if place == "nested":
            first["arguments"]["extra"] = [[reference]]
        else:
            first["params"]["cluster"] = reference
        if place == "status":
            first["status"] = "error"
        text = FitLedger.from_json(json.dumps(exported)).report()
        assert "### Entries that cannot be read\n\n- Row 0\n" in text
        assert [row["Row"] for row in table(text, "Specifications")] == ["1"]

    def test_entries_that_are_no_objects(self, two_period):
        with FitLedger() as ledger:
            fit(two_period)
        edited = loaded(ledger, lambda entries: entries.append("x"))
        assert own_rows(edited.report()) == [0, 1]

    def test_lines_that_are_no_entry(self, project, two_period):
        for alpha in (0.05, 0.1, 0.2):
            fit(two_period, alpha=alpha)
        (path,) = files(project)
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        for line in lines[1:3]:
            del line["line"]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        text = FitLedger.from_project().report()
        listed = part(text, "Entries that cannot be read")
        assert f"`{path.name}`, line 2" in listed and f"`{path.name}`, line 3" in listed
        assert text.splitlines()[2].startswith(f"1 entry. {DAMAGED}")
        assert own_rows(text) == [0]

    @pytest.mark.parametrize("damage", ["relabelled", "cut off", "file gone", "empty file"])
    def test_never_called_complete_when_a_check_fails(self, project, two_period, damage):
        for alpha in (0.05, 0.1, 0.2):
            fit(two_period, alpha=alpha)
        (path,) = files(project)
        assert "3 entries: every one that was recorded." in FitLedger.from_project().report()
        whole = path.read_text()
        kept = 3
        if damage == "relabelled":
            lines = [json.loads(line) for line in whole.splitlines()]
            lines[2]["line"], lines[3]["line"] = "limit", "end"
            path.write_text("".join(json.dumps(line) + "\n" for line in lines))
            kept = 1
        elif damage == "cut off":
            path.write_text(whole + '{"line": "en')
        elif damage == "empty file":
            (path.parent / f"20990101T000000Z-{'0' * 16}.jsonl").write_text("")
        else:
            lines = [json.loads(line) for line in whole.splitlines()]
            lines[0]["continues"] = {"run": "0" * 12, "lost": 0}
            path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        for given in ({}, {"since": "2020-01-01"}):
            text = FitLedger.from_project().report(**given)
            assert DAMAGED in text.splitlines()[2]
            assert "every one that was recorded" not in text
            assert own_rows(text) == list(range(kept))
            changed = {"relabelled": (3, 4), "file gone": (1,)}.get(damage, ())
            note = "; ".join(f"`{path.name}`, line {n}" for n in changed)
            assert (f"- Changed after they were recorded: {note}." in text) == bool(changed)

    def test_every_changed_line_is_named(self, project, two_period):
        # Also entries that are still listed, and a line whose digest is gone.
        for alpha in (0.05, 0.1, 0.2):
            fit(two_period, alpha=alpha)
        (path,) = files(project)
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        lines[1]["result"]["att"] = 99.0
        del lines[3]["digest"]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        text = FitLedger.from_project().report()
        note = f"`{path.name}`, line 2; `{path.name}`, line 4."
        assert f"- Changed after they were recorded: {note}" in text
        assert own_rows(text) == [0, 1, 2]
        # A shorter copy adds no entry, but its lines are named too.
        copy = path.with_name("z-copy.jsonl")
        copy.write_text("".join(path.read_text().splitlines(keepends=True)[:3]))
        text = FitLedger.from_project().report()
        assert f"{note[:-1]}; `{copy.name}`, line 2." in text
        assert own_rows(text) == [0, 1, 2]

    def test_a_line_that_is_not_json(self, project, two_period):
        fit(two_period)
        fit(two_period)
        (path,) = files(project)
        lines = path.read_text().splitlines(True)
        path.write_text("".join([lines[0], "broken\n", lines[2]]) + '{"line": "en')
        text = FitLedger.from_project().report()
        assert f"`{path.name}`, line 2" in part(text, "Entries that cannot be read")
        assert f"The last line of `{path.name}` is incomplete" in self.notes(text)
        assert own_rows(text) == [0]

    @pytest.mark.parametrize(
        "line", [{"line": "start"}, {"line": "start", "continues": {"run": []}}]
    )
    def test_a_broken_start_line(self, project, two_period, line):
        fit(two_period)
        (path,) = files(project)
        rewrite(path, lambda lines: lines.__setitem__(0, line))
        text = FitLedger.from_project().report()
        assert own_rows(text) == [0] and "do not verify" in self.notes(text)

    def test_limits_and_closing(self, project, two_period):
        config = project / ".diff-diff" / "config.json"
        held = {**json.loads(config.read_text()), "max_entries_per_process": 1}
        config.write_text(json.dumps(held))
        for _ in range(3):
            fit(two_period)
        notes = self.notes(FitLedger.from_project().report())
        assert "At least 1 fit past the entry limit" in notes
        assert "1 process has not closed its records" in notes
        fit_ledger._stop_project()
        notes = self.notes(FitLedger.from_project().report())
        assert "- 2 fits past the entry limit" in notes and "closed" not in notes
        assert "cover the whole project" in notes

    def test_fits_not_written_and_missing_files(self, project, two_period):
        fit(two_period)
        fit_ledger._stop_project()
        FitLedger.project_on()
        fit(two_period)
        fit_ledger._stop_project()
        first, second = sorted(files(project), key=lambda p: len(p.read_text()))
        rewrite(second, lambda lines: lines[0].update(lost=2), digests=True)
        first.unlink()
        notes = self.notes(FitLedger.from_project().report())
        assert "2 fits could not be written" in notes
        assert "Missing from the records: `the file of run" in notes

    def test_notes_that_cannot_be_made(self, project, two_period, monkeypatch):
        fit(two_period)
        ledger = FitLedger.from_project()

        def broken(_runs):
            raise KeyError("x")

        monkeypatch.setattr(_ledger_files, "overview", broken)
        text = ledger.report()
        assert "a record is damaged" in self.notes(text) and own_rows(text) == [0]


NASTY = "a|b`c`\n<b>x</b> [l](https://e.org) ![i](https://e.org/i.png) https://e.org \ud800"


class TestEscaping:
    def outside_code(self, text):
        return re.sub(r"`[^`\n]*`", "", text)

    def test_columns_and_values(self, two_period):
        # Without the half character: pandas with pyarrow refuses it in a column name.
        name = NASTY.replace("\ud800", "")
        data = two_period.rename(columns={"outcome": name})
        with FitLedger() as ledger:
            dd.DifferenceInDifferences().fit(data, outcome=name, treatment="treated", post="post")
            fit(two_period)
        text = ledger.report()
        assert len(table(text, "Specifications")) == 2
        rest = self.outside_code(text)
        for mark in ("<b>", "https:", "[l]"):
            assert mark not in rest
        text.encode("utf-8")

    def test_labels(self, folder, two_period, monkeypatch):
        FitLedger.project_on()
        fit(two_period)
        fit_ledger._stop_project()
        (path,) = files(folder)
        rewrite(path, lambda lines: lines[0].update(label=NASTY), digests=True)
        text = FitLedger.from_project().report(label=NASTY)
        assert own_rows(text) == [0] and "https:" not in self.outside_code(text)
        text.encode("utf-8")

    def test_code(self):
        assert _ledger_report.code("a_b") == "`a_b`"
        assert re.fullmatch(r"`a'b` \([0-9a-f]{8}\)", _ledger_report.code("a`b"))
