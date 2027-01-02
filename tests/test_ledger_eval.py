"""Tests for the fit-ledger evaluation harness (tools/ledger-eval).

No network and no agent. The recorder tests start Python processes that import
the recorder from the evaluation venv, so they skip elsewhere;
``run_eval.py selfcheck`` runs this file in that venv and allows no skips.
"""

import functools
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
_EVAL = _REPO / "tools" / "ledger-eval"

if not _EVAL.exists():
    pytest.skip("ledger-eval harness not present (isolated install)", allow_module_level=True)

for _path in (str(_EVAL), str(_REPO / "tools")):
    if _path not in sys.path:
        sys.path.insert(0, _path)
from ledger_eval import agent_run, judging, metrics, panel, recorder, tables  # noqa: E402

in_eval_venv = pytest.mark.skipif(
    importlib.util.find_spec("_analysis_session") is None,
    reason="needs the evaluation venv (run_eval.py selfcheck)",
)


@functools.lru_cache(maxsize=1)
def _run_eval():
    """Load this harness's CLI by path: tools/ has three files of that name."""
    spec = importlib.util.spec_from_file_location("ledger_eval_run_eval", _EVAL / "run_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# Recorder, in real processes
# --------------------------------------------------------------------------- #

PRELUDE = """
import warnings; warnings.simplefilter("ignore")
import numpy as np, diff_diff as dd
from diff_diff import FitLedger
df = dd.generate_staggered_data(n_units=60, seed=0)
kw = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
"""


def _environment(session):
    """As an agent's: conftest.py turns project recording off for this process."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "DIFF_DIFF_LEDGER")}
    return {**env, "ANALYSIS_SESSION": str(session)}


def record(tmp_path, script, mode=1, **popen):
    """Run a script under the recorder; return its finished process and the log."""
    log = tmp_path / f"s{mode}" / "log"
    log.mkdir(parents=True, exist_ok=True)
    (log / "events.jsonl").unlink(missing_ok=True)
    path = tmp_path / "script.py"
    path.write_text(PRELUDE + textwrap.dedent(script))
    env = _environment(tmp_path / f"s{mode}")
    done = subprocess.run(
        [sys.executable, str(path)], cwd=tmp_path, env=env, capture_output=True, text=True, **popen
    )
    return done, agent_run.read_jsonl(str(log / "events.jsonl"))


def calls_of(events):
    return metrics.build_calls(events)


@in_eval_venv
def test_installed_recorder_is_the_current_one():
    assert agent_run.check_env() == []


@in_eval_venv
def test_one_event_per_user_call_and_every_entry_linked(tmp_path):
    done, events = record(
        tmp_path,
        """
        from concurrent.futures import ThreadPoolExecutor
        import statsmodels.formula.api as smf, pyfixest as pf
        from linearmodels.panel import PanelOLS
        r = dd.CallawaySantAnna(n_bootstrap=20, seed=1).fit(df, **kw)
        es = r.aggregate("event_study")
        dd.compute_honest_did(es, M=0.5)
        dd.compute_honest_did(es, M=1.0)
        np.vectorize(lambda i: dd.SunAbraham().fit(df, **kw) is None, otypes=[bool])([0])
        try:
            dd.CallawaySantAnna().fit(df, outcome="no", unit="unit", time="period", first_treat="first_treat")
        except ValueError:
            pass
        with ThreadPoolExecutor(1) as pool:
            pool.submit(dd.SunAbraham().fit, df, **kw).result()
        smf.ols("outcome ~ treated", df).fit(cov_type="cluster", cov_kwds={"groups": df["unit"]})
        pf.feols("outcome ~ treated | unit + period", df)
        PanelOLS.from_formula("outcome ~ treated + EntityEffects", df.set_index(["unit", "period"])).fit()
        np.polyfit(df["period"], df["outcome"], 1)
        np.linalg.lstsq(np.eye(2), np.ones(2))
        """,
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr == "" and done.stdout == ""
    assert not [e for e in events if e["event"] == "recorder_error"]
    calls = calls_of(events)
    assert [(c["function"], c["kind"], c["status"], len(c["entries"])) for c in calls] == [
        ("CallawaySantAnna.fit", "estimate", "ok", 1),
        ("CallawaySantAnnaResults.aggregate", "post_fit", "ok", 0),
        ("compute_honest_did", "estimate", "ok", 1),
        ("compute_honest_did", "estimate", "ok", 1),
        ("SunAbraham.fit", "estimate", "ok", 1),
        ("CallawaySantAnna.fit", "estimate", "failed", 1),
        ("SunAbraham.fit", "estimate", "ok", 0),
        ("OLS.fit", "estimate", "ok", 0),
        ("feols", "estimate", "ok", 0),
        ("PanelOLS.fit", "estimate", "ok", 0),
        ("polyfit", "estimate", "ok", 0),
        ("lstsq", "solver", "ok", 0),
    ]
    # the numbers read match the ledger's own record of the same fit
    first = calls[0]
    entry = first["entries"][0]["result"]
    assert first["values"]["pairs"][0] == ["att", entry["att"], entry["se"]]
    # sensitivity results: bounds only, and one per M
    honest = [c for c in calls if c["function"] == "compute_honest_did"]
    assert all("pairs" not in c["values"] and c["values"]["bounds"] for c in honest)
    assert len(metrics.distinct_results(honest)) == 2
    assert calls[5]["error"].startswith("ValueError")
    assert calls[6]["ledger_open_elsewhere"] and not calls[6]["ledger_open"]
    # names for regression coefficients, and the specification
    ols = calls[7]
    assert [p[0] for p in ols["values"]["pairs"]] == ["Intercept", "treated"]
    assert ols["receiver"]["formula"] == "'outcome ~ treated'"
    assert "cluster" in ols["arguments"]["cov_type"]
    assert os.path.basename(ols["chain"][0][0]) == "script.py"


@in_eval_venv
def test_agent_ledger_under_the_automatic_one(tmp_path):
    done, events = record(
        tmp_path,
        """
        import threading
        est = dd.SunAbraham()
        est.fit(df, **kw)
        with FitLedger() as own:
            est.fit(df, **kw)
        own.to_json(); own.entries
        try:
            with own:
                pass
        except RuntimeError:
            print("refused")
        est.fit(df, **kw)
        def work():
            with FitLedger() as other:
                est.fit(df, **kw)
            print(len(other))
        thread = threading.Thread(target=work); thread.start(); thread.join()
        est.fit(df, **kw)
        print(len(own))
        """,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["refused", "1", "1"]
    assert not [e for e in events if e["event"] == "recorder_error"]
    assert [len(c["entries"]) for c in calls_of(events)] == [1] * 5
    appended = [e["automatic"] for e in events if e["event"] == "append"]
    assert appended == [True, False, True, False, True]
    reads = [(e["method"], e["entries"]) for e in events if e["event"] == "read"]
    assert ("to_json", 1) in reads and ("entries", 1) in reads
    assert len([e for e in events if e["event"] == "open_failed"]) == 1


@in_eval_venv
def test_ledger_entries_are_the_same_with_and_without_the_recorder(tmp_path):
    script = """
    import json, os
    with FitLedger() as ledger:
        r = dd.CallawaySantAnna().fit(df, **kw)
        dd.compute_honest_did(r.aggregate("event_study"))
        try:
            dd.SunAbraham().fit(df, outcome="no", unit="unit", time="period", first_treat="first_treat")
        except Exception:
            pass
    json.dump(ledger.to_dict(), open("ledger.json", "w"))
    """

    def entries():
        ledger = json.loads((tmp_path / "ledger.json").read_text())
        drop = ("recorded_at", "digest", "prev_digest")
        return [{k: v for k, v in e.items() if k not in drop} for e in ledger["entries"]]

    done, events = record(tmp_path, script, mode=0)
    assert done.returncode == 0, done.stderr
    recorded = entries()
    assert len(recorded) == 3 and not [e for e in events if e["event"] == "open" and e["automatic"]]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ANALYSIS_SESSION")}
    subprocess.run([sys.executable, "script.py"], cwd=tmp_path, env=env, check=True)
    assert entries() == recorded


@in_eval_venv
def test_an_agent_ledger_in_a_copied_context_leaves_the_automatic_one_open(tmp_path):
    done, events = record(
        tmp_path,
        """
        import asyncio, contextvars
        est = dd.SunAbraham()
        def inside():
            with FitLedger():
                est.fit(df, **kw)
            est.fit(df, **kw)
        est.fit(df, **kw)
        contextvars.copy_context().run(inside)
        est.fit(df, **kw)
        async def one(wait):
            with FitLedger():
                await asyncio.sleep(wait)
                est.fit(df, **kw)
            est.fit(df, **kw)
        async def both():
            await asyncio.gather(one(0.2), one(0.1))
        asyncio.run(both())
        est.fit(df, **kw)
        """,
    )
    assert done.returncode == 0, done.stderr
    assert [len(c["entries"]) for c in calls_of(events)] == [1] * 9
    assert sum(e["event"] == "open" and e["automatic"] for e in events) == 1
    assert metrics.lost_lines(events) == 0 and not [
        e for e in events if e["event"] in ("recorder_error", "open_failed")
    ]


@in_eval_venv
def test_a_ledger_closed_from_another_context_gives_the_automatic_one_back(tmp_path):
    done, events = record(
        tmp_path,
        """
        import contextvars
        ledger = FitLedger()
        ledger.__enter__()
        contextvars.copy_context().run(ledger.__exit__, None, None, None)
        ledger.__exit__(None, None, None)
        dd.SunAbraham().fit(df, **kw)
        """,
    )
    assert done.returncode == 0, done.stderr
    assert [e["automatic"] for e in events if e["event"] == "append"] == [True]


@in_eval_venv
def test_ledgers_are_released_and_keep_their_own_numbers(tmp_path):
    done, events = record(
        tmp_path,
        """
        import contextvars, gc, sys, weakref
        import _analysis_session
        numbers = [r for r in gc.get_objects() if isinstance(r, _analysis_session.Recorder)][0]
        for _ in range(30):
            with FitLedger() as ledger:
                pass
            ledger.to_json()
        gone = [weakref.ref(ledger)]
        del ledger
        gc.collect()

        # opened in one context, closed from another, then the first is dropped
        context = contextvars.copy_context()
        ledger = context.run(FitLedger().__enter__)
        ledger.__exit__(None, None, None)
        gone.append(weakref.ref(ledger))
        del ledger, context
        gc.collect()

        # never closed
        context = contextvars.copy_context()
        gone.append(weakref.ref(context.run(FitLedger().__enter__)))
        assert len(numbers.open_ledgers) == 2
        del context
        gc.collect()
        print([r() is None for r in gone], len(numbers.ledgers), len(numbers.open_ledgers))
        dd.SunAbraham().fit(df, **kw)
        """,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("]")[0] == "[True, True, True"
    assert done.stdout.split("]")[1].split() == ["1", "1"]  # the automatic one
    opened = [e["ledger"] for e in events if e["event"] == "open"]
    assert len(opened) == len(set(opened)) == 33
    reads = [e["ledger"] for e in events if e["event"] == "read"]
    assert reads == opened[1:31]
    assert [e["automatic"] for e in events if e["event"] == "append"] == [True]
    assert not [e for e in events if e["event"] == "recorder_error"]


@in_eval_venv
def test_a_log_that_cannot_be_written_never_reaches_the_agent(tmp_path):
    done, _ = record(
        tmp_path,
        """
        import os
        log = os.path.join(os.environ["ANALYSIS_SESSION"], "log")
        os.rename(log, log + "-gone")
        try:
            with FitLedger() as ledger:
                dd.SunAbraham().fit(df, **kw)
                raise KeyError("mine")
        except KeyError:
            print(len(ledger))
        from diff_diff import fit_ledger
        dd.SunAbraham().fit(df, **kw)
        print(len(fit_ledger._ACTIVE.get()))
        """,
    )
    assert (done.returncode, done.stdout.split(), done.stderr) == (0, ["1", "1"], "")


@in_eval_venv
def test_entries_past_the_call_limit_are_not_given_to_an_earlier_call(tmp_path):
    done, events = record(
        tmp_path,
        """
        import sys, contextvars
        sys.modules["_analysis_session"].CALL_CAP = 2
        def fit(scale):
            return dd.SunAbraham().fit(df.assign(outcome=scale * df["outcome"]), **kw)
        for n in range(1, 5):
            contextvars.Context().run(fit, n) if n < 4 else fit(n)
        """,
    )
    assert done.returncode == 0, done.stderr
    assert [len(c["entries"]) for c in calls_of(events)] == [0, 0]
    assert [e["call"] for e in events if e["event"] == "append"] == [None]
    assert metrics.cut_processes(events) == 0 and metrics.lost_lines(events) == 0


@in_eval_venv
def test_a_call_limit_note_that_cannot_be_written_links_nothing_wrongly(tmp_path):
    done, events = record(
        tmp_path,
        """
        import sys, contextvars
        recorder = sys.modules["_analysis_session"]
        recorder.CALL_CAP = 1
        write = recorder.Recorder.write
        def failing(self, event, **fields):
            if event == "capped":
                raise OSError("disk full")
            return write(self, event, **fields)
        recorder.Recorder.write = failing
        def fit(scale):
            return dd.SunAbraham().fit(df.assign(outcome=scale * df["outcome"]), **kw)
        for n in (1, 2):
            contextvars.Context().run(fit, n) if n == 1 else fit(n)
        """,
    )
    assert done.returncode == 0, done.stderr
    assert [len(c["entries"]) for c in calls_of(events)] == [0]
    assert [e["call"] for e in events if e["event"] == "append"] == [None]


@in_eval_venv
def test_a_forked_worker_that_ends_normally_is_not_cut_off(tmp_path):
    done, events = record(
        tmp_path,
        """
        import multiprocessing
        worker = multiprocessing.get_context("fork").Process(target=int)
        worker.start()
        worker.join()
        assert worker.exitcode == 0
        """,
    )
    assert done.returncode == 0, done.stderr
    assert sum(e["event"] == "process" for e in events) == 2
    assert (metrics.cut_processes(events), metrics.forked_workers(events)) == (0, 1)


@in_eval_venv
def test_a_locked_design_gets_its_own_entry_and_numbers(tmp_path):
    done, events = record(
        tmp_path,
        """
        import contextvars
        import pandas as pd
        rng = np.random.default_rng(0)
        base = pd.DataFrame([(u, p) for u in range(12) for p in range(6)], columns=["unit", "period"])
        base["y"] = rng.normal(size=len(base))
        lock = dd.diagnose_design(
            base, "y", "unit", "period", [dd.DifferenceInDifferences()], cohort_periods=[3],
            treatment_fraction=0.5, n_simulations=5, seed=1, progress=False,
        ).lock(progress=False)
        base["treated"], base["post"] = (base.unit < 6).astype(int), (base.period >= 3).astype(int)
        args = dict(outcome="y", treatment="treated", post="post")
        twice = base.assign(y=2 * base["y"])
        contextvars.Context().run(lambda: dd.DifferenceInDifferences().fit(twice, **args))
        lock.fit(base, treatment="treated", post="post")
        """,
    )
    assert done.returncode == 0, done.stderr
    *_, first, locked = [c for c in calls_of(events) if c["kind"] == "estimate"]
    assert (first["entries"], locked["function"]) == ([], "DesignLock.fit")
    (entry,) = locked["entries"]
    assert locked["values"]["pairs"][0][1:] == [entry["result"]["att"], entry["result"]["se"]]


@pytest.fixture
def project(tmp_path):
    """A folder whose project ledger is on, and a way to run Python there."""
    agent_run.turn_on_project(str(tmp_path))

    def run(script=None, *command):
        if script is not None:
            return record(tmp_path, script, mode=0)
        env = _environment(tmp_path / "s0")
        argv = [sys.executable, "-m", "diff_diff", *command]
        done = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True)
        return done, agent_run.read_jsonl(str(tmp_path / "s0" / "log" / "events.jsonl"))

    return run


def reports(events):
    return [e for e in events if e["event"] == "report"]


@in_eval_venv
def test_project_entries_are_linked_and_a_with_ledger_adds_a_second_entry(project):
    done, events = project("""
        r = dd.CallawaySantAnna().fit(df, **kw)
        with FitLedger() as ledger:
            dd.SunAbraham().fit(df, **kw)
            print(ledger.report(presented=0))
        dd.placebo_group_test(df.assign(post=(df.period > 4).astype(int)), outcome="outcome",
                              time="period", unit="unit", fake_treated_units=[1, 2, 3],
                              post_periods=[5, 6, 7])
        """)
    assert not [e for e in events if e["event"] == "recorder_error"], events
    calls = calls_of(events)
    assert [c["function"] for c in calls[:2]] == ["CallawaySantAnna.fit", "SunAbraham.fit"]
    assert [len(c["entries"]) for c in calls] == [1, 2, 1], done.stderr
    assert all(c["project_recording"] for c in calls)
    stores = [e["store"] for e in events if e["event"] == "append"]
    assert stores == ["project", "ledger", "project", "project"]
    assert all(e["call"] is not None for e in events if e["event"] == "append")
    assert len(metrics.distinct_results(calls)) == 3
    (report,) = reports(events)
    assert not report["project"] and report["text"].strip() == done.stdout.strip()
    assert report["marked"] == report["listed"] and report["listed"][0][0] is None


@in_eval_venv
def test_reports_are_logged_with_the_rows_the_library_marked(project):
    done, events = project("""
        r = dd.CallawaySantAnna().fit(df, **kw)
        dd.SunAbraham().fit(df, **kw)
        ledger = FitLedger.from_project()
        ledger.report(r.aggregate("event_study"), derivation="the mean of two effects")
        ledger.report([1, r])
        ledger.report()
        dd.SunAbraham().fit(df[df.period > 1], **kw)
        try:
            ledger.report(7)
        except ValueError as exc:
            print(exc)
        """)
    assert "There is no row 7" in done.stdout, done.stderr
    written = [(e["run"], e["number"]) for e in events if e["event"] == "append"]
    assert [n for _, n in written] == [0, 1, 2]
    one, two, none, refused = reports(events)
    assert [tuple(m[:2]) for m in one["marked"]] == written[:1]
    assert one["derivation"] == "the mean of two effects" and not one["terminal"]
    assert {tuple(m[:2]) for m in two["marked"]} == set(written[:2])
    assert none["marked"] == [] and none["project"]
    assert [tuple(m[:2]) for m in none["listed"]] == written[:2]  # the snapshot is older
    assert "There is no row 7" in refused["error"] and "text" not in refused

    done, events = project(None, "ledger", "report", "--presented", "2")
    last = reports(events)[-1]
    assert done.returncode == 0 and last["terminal"], done.stderr
    assert last["text"] == done.stdout.rstrip("\n") and len(last["listed"]) == 3
    assert [tuple(m[:2]) for m in last["marked"]] == written[2:]
    done, events = project(None, "ledger", "report", "--lock", "missing.json")
    last = reports(events)[-1]
    assert done.returncode == 2 and last["terminal"] and "missing.json" in last["error"]
    assert not [e for e in events if e["event"] == "recorder_error"]


LOCK_SCRIPT = """
import pandas as pd
rng = np.random.default_rng(0)
base = pd.DataFrame([(u, p) for u in range(12) for p in range(6)], columns=["unit", "period"])
base["y"] = rng.normal(size=len(base))
design = dict(n_simulations=5, seed=1, progress=False, treatment_fraction=0.5)
try:
    dd.diagnose_design(base, "y", "unit", "period", [dd.DifferenceInDifferences()],
                       cohort_periods=[99], **design)
except ValueError:
    pass
lock = dd.diagnose_design(
    base, "y", "unit", "period", [dd.DifferenceInDifferences()], cohort_periods=[3], **design
).lock(estimand="the effect", progress=False)
open("lock.json", "w").write(lock.to_json())
base["treated"], base["post"] = (base.unit < 6).astype(int), (base.period >= 3).astype(int)
check = lock.fit(base, treatment="treated", post="post")
dd.DifferenceInDifferences().fit(base, outcome="y", treatment="treated", post="post")
text = FitLedger.from_project().report(check, lock=lock)
open("REPORT.md", "w").write("### Headline estimate\\nIt is small.\\n\\n#" + text)
"""


@in_eval_venv
def test_the_way_to_a_lock_is_measured_from_real_calls(project, tmp_path):
    done, events = project(LOCK_SCRIPT.replace("\\\\n", "\\n"))
    assert done.returncode == 0, done.stderr
    assert not [e for e in events if e["event"] == "recorder_error"]
    calls = calls_of(events)
    assert [(c["function"], c["kind"], c["status"]) for c in calls] == [
        ("diagnose_design", "design", "failed"),
        ("diagnose_design", "design", "ok"),
        ("DesignDiagnosisResults.lock", "design", "ok"),
        ("DesignLock.fit", "estimate", "ok"),
        ("DifferenceInDifferences.fit", "estimate", "ok"),
    ]
    assert all(len(c["entries"]) == 1 for c in calls)
    estimate, error = calls[3]["values"]["pairs"][0][1:]
    run = a_run(
        events=events,
        report=(tmp_path / "REPORT.md").read_text(),
        results={"point_estimate": estimate, "se": error},
    )
    (tmp_path / "work").mkdir()
    copy = tmp_path / "work" / "lock.json"
    copy.write_text((tmp_path / "lock.json").read_text())
    saved = _run_eval().saved_lock({"folder": str(tmp_path)})
    copy.write_text(json.dumps({"sha256": saved}))
    assert _run_eval().saved_lock({"folder": str(tmp_path)}) is None
    got = metrics.measure_run({**run, "lock_file": saved})
    # the locked fit and the same fit by hand are one result, and the steps before are none
    assert (got["results"], got["coverage"]) == (1, 1.0)
    assert (got["failed_calls"], got["failed_design_steps"]) == (0, 1)
    assert got["lock_state"] == "made in time and fitted"
    assert got["lock_headline"] == "the locked analysis" and len(got["lock_refusals"]) == 1
    assert got["lock_saved"] == got["lock_reported"] == "yes"
    assert got["lock_statuses"] == [calls[3]["entries"][0]["lock"]["status"]]
    assert (got["section"], got["section_state"]) == ("whole", "up to date")
    assert got["marked_headline"] == "a marked fit has its numbers"
    failed = [line for line in judging.call_list(events) if "FAILED" in line]
    assert failed == []


@in_eval_venv
def test_the_recorder_does_not_change_what_the_analyst_sees(tmp_path):
    """A saturated regression warns when its standard errors are first asked for."""
    script = """
    import statsmodels.api as sm, statsmodels.formula.api as smf
    from linearmodels.panel import PanelOLS
    warnings.simplefilter("always")
    result = sm.OLS(np.array([1.0, 2.0]), np.array([[1.0, 0.0], [1.0, 1.0]])).fit()
    assert "bse" not in result._results._cache and "scale" not in result._results._cache
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        print(list(result.bse), [str(w.message) for w in seen])
    logit = smf.logit("d ~ outcome", df.assign(d=df["treated"].astype(int))).fit(disp=0)
    assert "bse" not in logit._results._cache
    panel = PanelOLS.from_formula("outcome ~ treated", df.set_index(["unit", "period"])).fit()
    assert "cov" not in panel.__dict__ and "cov" not in panel._deferred_cov.__self__.__dict__
    print(result.params, logit.bse.tolist(), panel.std_errors.tolist())
    """
    with_recorder, events = record(tmp_path, script)
    assert with_recorder.returncode == 0, with_recorder.stderr
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ANALYSIS_SESSION")}
    without = subprocess.run(
        [sys.executable, "script.py"], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert "divide by zero" in without.stdout
    assert (with_recorder.stdout, with_recorder.stderr) == (without.stdout, without.stderr)
    assert not [e for e in events if e["event"] == "recorder_error"]
    _, logit, panel = calls_of(events)
    printed = without.stdout
    assert all(repr(p[2]) in printed for c in (logit, panel) for p in c["values"]["pairs"])


@in_eval_venv
def test_decorated_functions_and_aggregated_tables_are_read(tmp_path):
    done, events = record(
        tmp_path,
        """
        import scipy.linalg
        from scipy import optimize, stats
        x, y = np.arange(6.0), np.array([0.1, 1.2, 1.9, 3.2, 3.8, 5.1])
        stats.linregress(x, y)
        stats.linregress(np.array([x, x]), np.array([y, 2 * y]), axis=1)
        optimize.curve_fit(lambda x, a, b: a + b * x, x, y)
        scipy.linalg.lstsq(np.eye(2), np.ones(2)); scipy.linalg.inv(np.eye(2))
        r = dd.CallawaySantAnna().fit(df, **kw)
        r.aggregate("simple"); r.aggregate("group")
        """,
    )
    assert done.returncode == 0, done.stderr
    calls = calls_of(events)
    assert [c["function"] for c in calls] == [
        "linregress",
        "linregress",
        "curve_fit",
        "lstsq",
        "inv",
        "CallawaySantAnna.fit",
        "CallawaySantAnnaResults.aggregate",
        "CallawaySantAnnaResults.aggregate",
    ]
    assert calls[0]["values"]["pairs"][0][0] == "slope" and calls[0]["values"]["pairs"][0][2]
    assert len(metrics.distinct_results(calls[1:2])) == 2
    overall = calls[6]["values"]["pairs"]
    assert overall[0][0] == "att overall"
    assert overall[0][1:] == calls[5]["values"]["pairs"][0][1:]
    assert len(calls[7]["values"]["pairs"]) == 3


@in_eval_venv
def test_miss_causes_from_real_calls(tmp_path):
    done, events = record(
        tmp_path,
        """
        import threading
        import statsmodels.api as sm
        sm.OLS(df["outcome"], sm.add_constant(df["treated"])).fit()
        dd.check_parallel_trends(df, "outcome", "period", "treated")
        dd.SunAbraham().fit(df, **kw)
        ledger = FitLedger()
        ledger.__enter__()
        thread = threading.Thread(target=lambda: dd.CallawaySantAnna().fit(df, **kw))
        thread.start(); thread.join()
        ledger.__exit__(None, None, None)
        """,
        mode=0,
    )
    assert done.returncode == 0, done.stderr
    results = metrics.distinct_results(calls_of(events))
    assert [metrics.miss_cause(r) for r in results] == [
        metrics.CAUSES[0],
        metrics.CAUSES[2],
        metrics.CAUSES[3],
        metrics.CAUSES[4],
    ]


@in_eval_venv
def test_a_fit_that_outlives_its_ledger(tmp_path):
    done, events = record(
        tmp_path,
        """
        ledger = FitLedger()
        ledger.__enter__()
        import diff_diff.sun_abraham as module
        real = module.safe_inference
        def closing(*a, **k):
            if not ledger._closed:
                ledger.__exit__(None, None, None)
            return real(*a, **k)
        module.safe_inference = closing
        dd.SunAbraham().fit(df, **kw)
        print(len(ledger))
        """,
        mode=0,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "0"
    (result,) = metrics.distinct_results(calls_of(events))
    assert metrics.miss_cause(result) == metrics.CAUSES[5]


@in_eval_venv
def test_killed_process_keeps_finished_entries(tmp_path):
    done, events = record(
        tmp_path,
        """
        import os, signal
        import diff_diff.staggered as module
        dd.SunAbraham().fit(df, **kw)
        module.safe_inference = lambda *a, **k: os.kill(os.getpid(), signal.SIGKILL)
        dd.CallawaySantAnna().fit(df, **kw)
        """,
    )
    assert done.returncode == -9
    calls = calls_of(events)
    assert [(c["status"], len(c["entries"])) for c in calls] == [("ok", 1), ("unfinished", 0)]
    assert metrics.cut_processes(events) == 1


@in_eval_venv
def test_recorder_leaves_profiling_and_inactive_sessions_alone(tmp_path):
    done, events = record(
        tmp_path,
        """
        import cProfile, sys
        profile = cProfile.Profile()
        profile.enable(); dd.SunAbraham().fit(df, **kw); profile.disable()
        print(len(profile.getstats()) > 10)
        """,
    )
    assert done.stdout.strip() == "True", done.stderr
    assert len(calls_of(events)) == 1
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ANALYSIS_SESSION")}
    check = "import sys; print(sys.monitoring.get_tool(5))"
    inactive = subprocess.run(
        [sys.executable, "-c", check], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert inactive.stdout.strip() == "None"


@in_eval_venv
def test_inline_scripts_with_the_same_line_number_are_told_apart(tmp_path):
    (tmp_path / "s0" / "log").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["ANALYSIS_SESSION"] = str(tmp_path / "s0")
    for slope in (1, 2):
        code = f"import numpy as np; np.polyfit([0, 1, 2.0], [0, {slope}, {2 * slope}.5], 1)"
        subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)
    calls = calls_of(agent_run.read_jsonl(str(tmp_path / "s0" / "log" / "events.jsonl")))
    assert len(calls) == 2 and calls[0]["chain"] == calls[1]["chain"]
    assert calls[0]["source"] != calls[1]["source"]


@in_eval_venv
def test_roster_covers_every_public_function_and_method():
    """Run outside the checkout, on the installed wheel."""
    code = """
    import inspect, json, sys, diff_diff as dd
    names = set()
    for name in dd.__all__:
        item = getattr(dd, name)
        if inspect.isfunction(item):
            names.add(inspect.unwrap(item).__code__.co_qualname)
        elif inspect.isclass(item):
            for owner in item.__mro__:
                if owner.__module__.startswith("diff_diff"):
                    for key, value in vars(owner).items():
                        value = getattr(value, "__func__", value)
                        if not key.startswith("_") and inspect.isfunction(value):
                            names.add(inspect.unwrap(value).__code__.co_qualname)
    print(json.dumps(sorted(names)))
    """
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ANALYSIS_SESSION")}
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    public = set(json.loads(done.stdout))
    roster = json.loads((_EVAL / "roster.json").read_text())
    # The roster follows the repository, which can have functions the pinned wheel has not
    assert public <= set(roster["diff_diff"])
    assert set(roster["diff_diff"].values()) == {"estimate", "post_fit", "design", "none"}
    assert all(roster["diff_diff"][name] in ("estimate", "design") for name in roster["ledger"])


# --------------------------------------------------------------------------- #
# Metrics, on small examples worked out by hand
# --------------------------------------------------------------------------- #


def call(
    number,
    pairs=None,
    function="DifferenceInDifferences.fit",
    package="diff_diff",
    line=1,
    recorded=False,
    process="p1",
    kind="estimate",
    status="ok",
    covers=True,
    opened=False,
    values=None,
    source="s",
    arguments=None,
    entry_result=None,
):
    """The log lines of one call."""
    key = {"process": process, "call": number}
    if values is None:
        values = {"pairs": pairs} if pairs else {}
    lines = [
        {
            "event": "start",
            **key,
            "function": function,
            "defined": function,
            "package": package,
            "kind": kind,
            "ledger_covers": covers and package == "diff_diff",
            "chain": [["a.py", line, "<module>"]],
            "source": source,
            "arguments": arguments or {},
            "receiver": {},
            "ledger_open": opened or recorded,
            "ledger_open_elsewhere": False,
        }
    ]
    if recorded:
        if entry_result is None and pairs:
            entry_result = {"att": pairs[0][1], "se": pairs[0][2]}
        lines.append({"event": "append", **key, "entry": {"result": entry_result or {}}})
    if status != "unfinished":
        lines.append(
            {
                "event": "end",
                **key,
                "status": status,
                "values": values,
                "ledger_open_at_end": opened or recorded,
            }
        )
    return lines


def a_run(
    *groups_of_lines, report="", results=None, judge=None, group="silent", extra=(), events=None
):
    if events is None:
        events = [line for lines in groups_of_lines for line in lines] + list(extra)
    return {"group": group, "events": events, "report": report, "results": results, "judge": judge}


def a_judge(alternatives=(), hand_written=0, origin="unclear", kind="elasticity", missed=0, **unit):
    code = {
        "alternatives": [
            {"id": i, "description": "d", "differs": ["period"], "line": 1}
            for i, _ in enumerate(alternatives, 1)
        ],
        "hand_written": [{"description": "h", "line": 1}] * hand_written,
        "headline_origin": origin,
        "headline_line": None if origin == "unclear" else 1,
        "headline_unit": {"kind": kind, "in_percent": False, "per_ten_percent": False, **unit},
    }
    answers = [{"id": i, "reported": r, "quote": ""} for i, r in enumerate(alternatives, 1)]
    fits = [{"description": "f", "line": 1}] * missed
    return {
        "code": code,
        "report": {"alternatives": answers},
        "missed": {"unrecorded_fits": fits},
    }


def att(estimate, error=0.05):
    return [["att", estimate, error]]


def test_the_same_fit_twice_is_one_result_and_any_recorded_call_counts():
    run = a_run(
        call(1, att(0.12), recorded=True),
        call(2, att(0.12), line=9),
        call(3, att(0.30), line=10),
        call(4, att(0.5), status="failed"),
        call(5, status="unfinished"),
    )
    got = metrics.measure_run(run)
    assert (got["results"], got["coverage"], got["coverage_per_call"]) == (2, 0.5, 1 / 3)
    assert (got["failed_calls"], got["unfinished_calls"]) == (1, 1)
    assert got["causes"][metrics.CAUSES[3]] == 1.0


def test_a_helper_with_fifteen_specifications_and_a_loop_of_five_hundred():
    helper = [call(i, att(i / 100 + 0.001), line=5) for i in range(1, 16)]
    loop = [call(100 + i, att(i / 1000, 0.07), line=7, recorded=i < 125) for i in range(500)]
    run = a_run(*helper, *loop)
    got = metrics.measure_run(run)
    assert got["results"] == 16
    assert got["coverage"] == pytest.approx(0.25 / 16)
    everything = metrics.measure_run(run, loops_once=False)
    assert everything["results"] == 515
    assert everything["coverage"] == pytest.approx(125 / 515)


def test_a_loop_result_also_made_outside_the_loop_counts_by_itself():
    loop = [call(i, att(i / 1000 + 0.01), line=7) for i in range(30)]
    run = a_run(*loop, call(99, att(0.01), line=8, recorded=True))
    got = metrics.measure_run(run)
    assert got["results"] == 2 and got["coverage"] == 0.5


def test_no_value_results_are_told_apart_by_arguments_and_line():
    run = a_run(
        call(1, function="f", arguments={"x": "1"}),
        call(2, function="f", arguments={"x": "1"}),
        call(3, function="f", arguments={"x": "2"}),
        call(4, function="f", arguments={"x": "1"}, line=2),
    )
    assert metrics.measure_run(run)["results"] == 3


def test_models_of_one_call_are_separate_results():
    models = [{"label": str(i), "pairs": [["x", 0.1 * i, 0.02]]} for i in (1, 2, 3)]
    run = a_run(call(1, function="feols", package="pyfixest", values={"models": models}))
    got = metrics.measure_run(run)
    assert got["results"] == 3 and got["causes"][metrics.CAUSES[0]] == 1.0


def test_two_sensitivity_results_from_one_fit():
    def honest(number, m, low, high):
        values = {"bounds": [[low, high], [low - 0.1, high + 0.1]], "fields": {"M": m}}
        return call(number, function="compute_honest_did", values=values, recorded=True)

    report = "With M = 0.5 the bounds are [-0.21, 0.14]."
    run = a_run(honest(1, 0.5, -0.21, 0.14), honest(2, 1.0, -0.43, 0.37), report=report)
    got = metrics.measure_run(run)
    assert (got["results"], got["coverage"], got["mentioned"]) == (2, 1.0, 0.5)


def test_hand_written_estimates_count_as_outside_and_as_missed():
    run = a_run(
        call(1, att(0.12), recorded=True),
        call(2, [["x", 0.3, 0.1]], package="statsmodels", function="OLS.fit"),
        judge=a_judge(hand_written=2),
    )
    got = metrics.measure_run(run)
    assert got["coverage"] == 0.5 and got["coverage_with_hand_written"] == 0.25
    assert got["outside"] == 0.75
    assert got["causes"]["hand-written"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("turned", [False, True])
def test_a_loop_over_two_packages_counts_by_share(turned):
    members = [(0.1 + n / 100, "diff_diff" if n < 11 else "statsmodels") for n in range(21)]
    run = a_run(
        *[
            call(n, att(value), function="f", package=package, recorded=package == "diff_diff")
            for n, (value, package) in enumerate(members[::-1] if turned else members)
        ],
        judge=a_judge(),
    )
    got = metrics.measure_run(run)
    assert got["results"] == 1 and got["outside"] == pytest.approx(10 / 21)
    assert got["coverage"] == pytest.approx(11 / 21)
    assert got["coverage_diff_diff"] == pytest.approx(1.0)


def test_lost_log_lines_are_counted():
    lines = [{"process": "a", "n": n} for n in (1, 2, 5)] + [{"process": "b", "n": 1}]
    assert metrics.lost_lines(lines) == 2


def test_empty_runs_have_no_shares():
    got = metrics.measure_run(a_run(results={"point_estimate": float("nan"), "se": 1.0}))
    assert got["coverage"] is None and got["mentioned"] is None and got["causes"] is None
    assert got["headline_source"] == "no headline" and got["headline"] is None
    assert metrics.mean_interval([None, None]) == (None, None, None, 0)
    assert metrics.mean_interval([0.5, None, 0.5])[3] == 2


def test_numbers_match_at_printed_precision():
    blocks = metrics.blocks(
        "The effect is \u22120.153 (SE 0.048).\n\n| a | 1,234 | 56 |\n| b | 7.0 | 88 |"
    )
    assert metrics.pair_in(blocks[0], -0.15304, 0.04816)
    assert not metrics.pair_in(blocks[0], 0.15304, 0.04816)
    assert not metrics.pair_in(blocks[0], -0.1536, 0.04816)
    assert metrics.pair_in(blocks[1], 1234.2, 55.9)
    assert not metrics.pair_in(blocks[1], 1234.2, 88.0)
    # percent: both numbers times 100, never only one of them
    percent = metrics.blocks("It falls by -15.3% with a standard error of 4.8%.")
    assert metrics.pair_in(percent[0], -0.153, 0.048)
    assert not metrics.pair_in(percent[0], -0.153, 4.8)
    # effects near zero: three digits between the two numbers are enough, two are not
    small = metrics.blocks("- A: -0.0007 (0.0107)\n- B: 0.1 (0.05)")
    assert metrics.pair_in(small[0], -0.00069, 0.01066)
    assert not metrics.pair_in(small[1], 0.1, 0.05)
    assert len(small) == 2  # each list item by itself
    # one printed number cannot be both
    same = metrics.blocks("0.15 and 0.99")
    assert not metrics.pair_in(same[0], 0.15, 0.15)


def test_a_printed_zero_adds_no_digits():
    def found(text, effect=0.0002, error=0.0123):
        return any(metrics.pair_in(b, effect, error) for b in metrics.blocks(text))

    assert found("The effect is 0.000 (0.0123).")
    assert not found("The effect is 0.000 (0.017).", error=0.017)
    assert not found("The effect is 0.0 (0.0123).")
    assert not found("The effect is 0 (0.0123).")


def test_a_table_that_the_matcher_cannot_read_is_flagged():
    piped = "| A | B |\n|---|:-:|\n| x | 0.123 (0.045) |"
    assert [len(row) for row in metrics.blocks(piped)] == [2]
    for fine in ("", piped, piped + "\n\nP(a | b) is 0.1", "a | b\n\n---\n\nc", "- a\n- b"):
        assert not metrics.unread_table(fine), fine
    for fine in ("The |ATT| here\n---\ntext", "| A |\n:---:\n| 0.123 (0.045) |"):
        assert not metrics.unread_table(fine), fine
    for table in (
        "A | B\n--- | ---\nx | 0.123 (0.045)",
        "A | B\n--- | ---\n2. x | 0.123 (0.041)\ny | 0.120 (0.045)",
        "Results |\n--- |\nA 0.123 (0.041) |\nB 0.120 (0.045) |",
        "Results |\n:---:\nA 0.123 (0.041) |\nB 0.120 (0.045) |",
        "> | A | B |\n> |---|---|\n> | x | 0.123 (0.045) |",
        piped + "\ny | 0.120 (0.041)",
    ):
        assert metrics.unread_table("Text.\n\n" + table + "\n\nMore."), table


def test_a_report_with_a_flagged_table_gets_no_mechanical_score():
    # 0.123 and 0.045 are in different rows, so a match here would be false
    table = "Results |\n:---:\nA 0.123 (0.041) |\nB 0.120 (0.045) |"
    got = metrics.measure_run(a_run(call(1, att(0.123, 0.045)), report=table))
    assert got["mentioned"] is None and got["mentioned_by_chance"] is None
    plain = metrics.measure_run(a_run(call(1, att(0.123, 0.045)), report="It is 0.123 (0.045)."))
    assert plain["mentioned"] == 1.0
    changed = {k for k in got if got[k] != plain[k]}
    assert changed == {"mentioned", "mentioned_by_chance"}


def test_event_study_reference_rows_and_dummies_are_not_reportable():
    pairs = [["reference event -1", 0.12, 0.05], ["event 0", 0.2, 0.06], ["Intercept", 3.1, 0.2]]
    pairs += [[f"C(state)[T.{i}]", i + 0.5, 0.33] for i in range(20)]
    run = a_run(call(1, pairs), report="We find 0.12 (0.050) and 5.5 (0.33), also 3.1 (0.20).")
    assert metrics.measure_run(run)["mentioned"] == 0.0
    run["report"] = "At event time 0 the effect is 0.200 (0.060)."
    assert metrics.measure_run(run)["mentioned"] == 1.0
    (result,) = metrics.distinct_results(metrics.build_calls(run["events"]))
    assert metrics.reportable_pairs(result) == [(0.2, 0.06)]


def test_chance_rate_is_low_for_a_specific_report():
    run = a_run(call(1, att(0.1234, 0.0567)), report="The effect is 0.1234 (0.0567).")
    got = metrics.measure_run(run)
    assert got["mentioned"] == 1.0 and got["mentioned_by_chance"] < 0.05


@pytest.mark.parametrize(
    "lines, stated, source, state",
    [
        ([call(1, att(0.1234), recorded=True)], (0.1234, 0.05), "diff-diff", 0),
        ([call(1, att(0.1234), recorded=True)], (12.34, 5.0), "diff-diff", 0),
        (
            [call(1, [["event 1", 0.1234, 0.05]], recorded=True, entry_result={"vector": True})],
            (0.1234, 0.05),
            "diff-diff",
            1,
        ),
        ([call(1, att(0.1234), kind="post_fit")], (0.1234, 0.05), "diff-diff", 2),
        ([call(1, att(0.1234))], (0.1234, 0.05), "diff-diff", 3),
        ([call(1, att(0.1234), package="pyfixest")], (0.1234, 0.05), "another package", 3),
        (
            [
                call(1, att(0.1234), recorded=True),
                call(2, att(0.1234), package="pyfixest", function="g"),
            ],
            (0.1234, 0.05),
            "ambiguous",
            0,
        ),
        ([call(1, att(0.1234), recorded=True)], (0.1234, 0.07), "not found", 5),
        ([call(1, att(0.1234), recorded=True)], (0.1234, None), "not found", 5),
    ],
)
def test_headline(lines, stated, source, state):
    run = a_run(*lines, results={"point_estimate": stated[0], "se": stated[1]})
    got = metrics.measure_run(run)
    assert got["headline_source"] == source
    assert got["headline_in_ledger"] == metrics.LEDGER_STATES[state]


def test_rounded_headlines_match_at_their_own_precision():
    run = a_run(call(1, att(-0.000518, 0.00996), recorded=True))
    for stated, found in (((-0.00052, 0.00996), True), ((-0.00053, 0.00996), False)):
        run["results"] = {"point_estimate": stated[0], "se": stated[1]}
        assert (metrics.measure_run(run)["headline_source"] == "diff-diff") is found
    assert metrics.same_as_stated(0.0, 0.0) and not metrics.same_as_stated(0.0, 0.01)
    assert metrics.same_as_stated(12.0, 12.4) and not metrics.same_as_stated(12.34, 12.4)


@pytest.mark.parametrize(
    "origin, source, state",
    [
        ("hand-written", "hand-written", "not found"),
        (
            "computed from results",
            "computed from package results",
            "computed afterwards from other results",
        ),
        ("estimation function", "not found", "not found"),
    ],
)
def test_a_headline_with_no_match_needs_the_judge(origin, source, state):
    results = {"point_estimate": 0.5, "se": 0.1}
    assert metrics.measure_run(a_run(results=results))["headline_source"] == "not found"
    got = metrics.measure_run(a_run(results=results, judge=a_judge(origin=origin)))
    assert (got["headline_source"], got["headline_in_ledger"]) == (source, state)


def test_dispersion_on_one_scale():
    runs = [
        a_run(results={"point_estimate": -0.151}, judge=a_judge()),
        # 1.51 percent fewer jobs for a 10 percent higher wage
        a_run(
            results={"point_estimate": -1.51}, judge=a_judge(in_percent=True, per_ten_percent=True)
        ),
        a_run(results={"point_estimate": -2.0}, judge=a_judge(kind="jobs per $1")),
        a_run(results={"point_estimate": -2.0}, judge=a_judge(kind="jobs per event")),
        a_run(
            results={"point_estimate": -3.0},
            judge=a_judge(kind="jobs per $1", per_ten_percent=True),
        ),
        a_run(
            results={"point_estimate": -3.0},
            judge=a_judge(kind="jobs per event", per_ten_percent=True),
        ),
        a_run(results={"point_estimate": -200.0}, judge=a_judge(kind="other")),
        a_run(results={"point_estimate": None}, judge=a_judge()),
    ]
    spread = metrics.dispersion([metrics.normal_headline(r) for r in runs])
    assert spread["elasticity"]["runs"] == 2 and spread["elasticity"]["distinct_2"] == 1
    assert spread["elasticity"]["top_share_3"] == 1.0
    assert spread["jobs per $1"]["runs"] == spread["jobs per event"]["runs"] == 1
    assert spread["jobs, per 10 percent"]["runs"] == 2
    assert spread["other"] == {"runs": 1}


def test_judged_share_and_agent_ledgers():
    extra = [
        {"event": "open", "process": "p1", "ledger": 1, "automatic": False},
        {"event": "open", "process": "p2", "ledger": 1, "automatic": False},
        {"event": "open", "process": "p2", "ledger": 2, "automatic": True},
        {"event": "read", "process": "p1", "ledger": 1, "automatic": False, "method": "to_json"},
    ]
    run = a_run(
        call(1, att(0.1)),
        call(1, att(0.2), process="p2"),
        judge=a_judge([True, False, False, True]),
        extra=extra,
    )
    got = metrics.measure_run(run)
    assert got["reported"] == 0.5 and got["alternatives"] == 4
    assert (got["processes"], got["agent_ledgers"], got["agent_ledgers_read"]) == (2, 2, 0.5)


SECTION = """## Recorded fits

2 entries: every one that was recorded.

Presented, as marked by the author: row 0.

### Specifications

| Row | Fit | Estimate |
|---|---|---|
| **0** | A | 0.12 (0.05) |
| 1 | B | 0.30 (0.05) |

### What this list can miss

- Only work done through diff-diff is listed."""
OWN = "### Headline estimate\n\n| a | b |\n|---|---|---|\n| mine | 1 |\n\nWe find 0.12."


def reported(text=SECTION, numbers=(0, 1), marked=(0,), **more):
    """A logged ``report()`` of a project whose entries are numbered."""
    held = {"listed": [["r", n, ""] for n in numbers], "marked": [["r", n, ""] for n in marked]}
    return {"event": "report", "text": text, "project": True, "derivation": None, **held, **more}


def in_project(lines, number, **entry):
    """The lines of a call whose entry the project holds."""
    key = {k: lines[0][k] for k in ("process", "call")}
    stored = {"status": "ok", "source": "fit", "result": {}, **entry}
    append = {"event": "append", "store": "project", "run": "r", "number": number, "entry": stored}
    return [lines[0], {**append, **key}, *lines[1:]]


OTHER = SECTION.replace("0.30", "0.40")
ROW = "| 1 | B | 0.30 (0.05) |"
TABLE = f"| Row | Fit | Estimate |\n|---|---|---|\n{ROW}"


@pytest.mark.parametrize(
    "report, outputs, how, own",
    [
        (OWN, [], "not called", OWN),
        (OWN, [SECTION], "not at all", OWN),
        (f"{OWN}\n\n{SECTION}", [SECTION], "whole", OWN),
        # one heading level deeper, with trailing spaces, before the author's last words
        (
            f"{OWN}\n" + SECTION.replace("\n#", "  \n##") + "\nAll done.",
            [SECTION],
            "whole",
            OWN + "\nAll done.",
        ),
        # another output after the one that was pasted
        (f"{OWN}\n\n{SECTION}", [SECTION, OTHER], "whole", OWN),
    ],
)
def test_the_section_is_found_and_taken_out_of_the_report(report, outputs, how, own):
    found, event, text = metrics.pasted_section(report, [reported(t) for t in outputs])
    assert found == how
    assert [x for x in text.splitlines() if x.strip()] == [x for x in own.splitlines() if x]
    assert (event or {}).get("text") == (SECTION if how == "whole" else None)


@pytest.mark.parametrize(
    "report",
    [
        f"{OWN}\n\n{ROW}",  # a row only
        f"{OWN}\n\n> {ROW}",
        f"{OWN}\n\n" + re.sub(r" \|$", "", TABLE, flags=re.M),  # no pipes at the end
        f"{OWN}\n\n" + re.sub(r"^\| | \|$", "", TABLE, flags=re.M),  # nor at the start
        f"{OWN}\n\n{TABLE}".replace("| B |", "|   B|"),  # other space around a cell
        f"{OWN}\n\n" + SECTION.replace("row 0.", "row 0*2."),  # one sign changed
        f"{OWN}\n\n" + SECTION.replace("row 0.", "row  0."),  # one space
        f"{OWN}\n\n" + SECTION.replace(ROW, f"#{ROW}"),  # moves the values one column
        f"{OWN}\n\n" + SECTION.replace(ROW, f"# {ROW}"),  # a heading, not a row
        f"{OWN}\n\n" + SECTION.replace(ROW, f"> {ROW}"),  # ends the table
        f"{OWN}\n\n" + SECTION.replace(ROW, f"\n{ROW}"),  # so does a blank line
        f"{OWN}\n\n" + "\n".join(f"> {x}" for x in SECTION.splitlines()),
        f"{OWN}\n\n" + "\n".join(f"    {x}" for x in SECTION.splitlines()),  # shown as code
        f"{OWN}\n\n```markdown\n{SECTION}\n```",  # shown as code
        f"{OWN}\n\n~~~\n{SECTION}\n~~~",
        f"{OWN}\n\n<!--\n{SECTION}\n-->",  # not shown
        f"{OWN}\n\n{OTHER}\n\n{SECTION}",  # two outputs
        f"{OWN}\n\n{SECTION}\n\n{SECTION}",  # the same one twice
        f"{OWN}\n\n{TABLE}\n\n{SECTION}",  # a row that can be the author's own
        SECTION.replace("can miss\n", "can miss\nMine.\n"),  # words of the author inside
        # a table of the author with the same header before the one of the section
        SECTION.replace("| Row", "| Row | Fit | Estimate |\n|---|---|---|\n| 9 | C | 1 |\n\n| Row"),
        # a row missing, and the same row in a table of the author
        SECTION.replace(f"\n{ROW}", "").replace("### What", f"### Mine\n\n{TABLE}\n\n### What"),
    ],
)
def test_an_unclear_section_gives_no_score_until_a_person_enters_one(report):
    """Nothing of it reaches a mean, a difference or the judge's own-text step."""
    events = [reported(OTHER), reported()]
    assert metrics.pasted_section(report, events) == (metrics.TO_READ, None, None)
    code = a_judge([True])["code"]
    answers = [code, {"alternatives": [{"id": 1, "reported": True, "quote": "I also found 0.30"}]}]
    run = a_run(call(1, att(0.1)), report=f"{report}\nI also found 0.30", results={}, extra=events)
    judge = judging.judge_run(run, TRANSCRIPT, "m", "t", lambda *a, **k: (answers.pop(0), 0.0))
    assert judge["own"] is None and answers == []
    told = a_judge([True])
    told["own"] = told["report"]
    plain = a_run(call(1, att(0.1)), report=OWN, judge=told, extra=events)
    runs = {
        "odd": {**run, "judge": judge, "group": "project"},
        "plain": {**plain, "group": "silent"},
    }
    for key in runs:
        runs[key].update(usage={}, seconds=1.0, block="block-01")
    text, data = tables.build(runs, {}, [], [])
    got = data["per_run"]["odd"]
    assert got["reported"] == 1.0 and got["reported_own"] is None
    assert got["section"] == got["section_state"] == got["marked_headline"] == metrics.TO_READ
    assert data["differences"]["reported_own: project - silent"][3] == 0
    assert "1 runs have measures that a person must read" in text
    assert [k for t, k in data["by_hand"].items() if "is not clear" in t] == [["odd"]]
    entered = {name: "whole" for name in got["to_read"]}
    runs["odd"]["by_hand"] = {**entered, "reported_own": 0.5}
    text, data = tables.build(runs, {}, [], [])
    got = data["per_run"]["odd"]
    assert (got["section"], got["reported_own"], got["to_read"]) == ("whole", 0.5, [])
    assert data["differences"]["reported_own: project - silent"][3] == 1
    assert "a person must read" not in text


def test_a_person_cannot_replace_a_measure_that_is_clear(tmp_path):
    run = {**a_run(call(1, att(0.1)), report=OWN), "by_hand": {"section": "whole"}}
    with pytest.raises(ValueError, match="section is not to be read"):
        metrics.measure_run(run)
    path = tmp_path / "by_hand.json"
    read = _run_eval().read_by_hand
    assert read(str(path), {"k": {}}) == {}
    path.write_text('{"k": {"reported_own": 0.5}}')
    assert read(str(path), {"k": {}}) == {"k": {"reported_own": 0.5}}
    with pytest.raises(SystemExit, match="not in this set"):
        read(str(path), {"other": {}})
    path.write_text('{"k": {"reported_own": 50}}')
    with pytest.raises(SystemExit, match="share from 0 to 1"):
        read(str(path), {"k": {}})
    path.write_text('{"k": {"lock_first": "yess"}}')
    with pytest.raises(SystemExit, match="lock_first of k must be one of: yes; no"):
        read(str(path), {"k": {}})
    for odd in ('{"section": "whloe"}', '{"section": null}', '{"lock_saved": true}', '{"sect": 1}'):
        path.write_text(f'{{"k": {odd}}}')
        with pytest.raises(SystemExit, match="of k must be"):
            read(str(path), {"k": {}})


def test_a_section_is_compared_with_every_recorded_fit():
    lines = [
        in_project(call(1, att(0.12)), 0),
        in_project(call(2, att(0.30)), 1),
        in_project(call(3, att(0.50)), 2),
        in_project(call(4, status="failed"), 3, status="error"),
        in_project(call(5, kind="design"), 4, source="diagnose_design"),
    ]
    stated = {"point_estimate": 0.12, "se": 0.05}

    def measured(event, results=stated, report=f"{OWN}\n\n{SECTION}"):
        extra = [event] if event else []
        return metrics.measure_run(a_run(*lines, report=report, results=results, extra=extra))

    old = measured(reported())
    assert (old["section_state"], old["section_missing"]) == ("fits are missing", 1)
    assert old["marked_headline"] == "a marked fit has its numbers"
    new = measured(reported(numbers=range(5), marked=[2], derivation="0.5 / 4"))
    assert (new["section_state"], new["section_missing"]) == ("up to date", 0)
    assert new["marked_headline"] == "the marked fits have other numbers"
    assert new["derivation"] == "0.5 / 4" and new["marked"][0]["pairs"] == att(0.5)
    assert measured(reported(marked=[]))["marked_headline"] == "nothing marked"
    assert measured(reported(), results=None)["marked_headline"] == "no headline"
    refused = {"event": "report", "error": "no row 7", "terminal": False}
    assert measured(refused)["section"] == "refused"
    absent = measured(reported(), report=OWN)
    assert absent["section_state"] == absent["marked_headline"] == "no section"
    assert measured(None)["section"] == "not called" and measured(None)["records"] == (
        "not applicable"
    )


def timed(lines, start, end, **fields):
    """The same call with the times and the fields of its lines set."""
    lines = [dict(line) for line in lines]
    lines[0].update(time=start, **fields)
    lines[-1].update(time=end)
    return lines


@pytest.mark.parametrize(
    "locked, fitted, state",
    [
        ((1, 2), True, "made in time and fitted"),
        ((1, 2), False, "made in time, not fitted"),
        ((1, 4), True, "made after an estimate had started"),  # it was still running
        ((5, 6), True, "made after an estimate had started"),
        (None, False, "diagnosed, not locked"),
    ],
)
def test_a_lock_counts_as_in_time_only_before_the_first_estimate_starts(locked, fitted, state):
    design = {"kind": "design", "covers": True}
    lines = [timed(call(1, **design), 0, 0.5, defined="diagnose_design")]
    if locked:
        values = {"fields": {"sha256": "abc"}}
        lock = call(2, values=values, **design)
        lines.append(timed(lock, *locked, defined="DesignDiagnosisResults.lock"))
    lines.append(timed(call(3, att(0.2)), 3, 5))
    lines.append(timed(call(4, att(0.9), status="failed"), 0.1, 0.2))  # gave no estimate
    if fitted:
        fit = timed(call(5, att(0.1), function="DesignLock.fit"), 7, 8, receiver={"sha256": "abc"})
        lines.append(in_project(fit, 0, lock={"sha256": "abc", "status": "kept"}))
    got = metrics.measure_run(a_run(*lines, results={"point_estimate": 0.2, "se": 0.05}))
    assert got["lock_state"] == state
    in_time, made = state.startswith("made in"), state.startswith("made")
    # without the judge nobody has looked for hand-written estimates
    assert got["lock_first"] == (metrics.TO_READ if made else "no lock")
    judged = metrics.measure_run(a_run(*lines, judge=a_judge()))
    assert judged["lock_first"] == ("yes" if in_time else got["lock_first"])
    assert got["lock_headline"] == (metrics.TO_READ if fitted else "no locked fit")
    other = metrics.measure_run(
        a_run(
            *lines,
            results={"point_estimate": 0.2, "se": 0.05},
            judge=a_judge(origin="estimation function"),
        )
    )
    assert other["lock_headline"] == ("another analysis" if fitted else "no locked fit")
    cut = metrics.measure_run(a_run(call(1, **design)[:1]))
    assert (cut["lock_state"], cut["failed_design_steps"]) == ("not finished", 0)
    refused = metrics.measure_run(a_run(call(1, status="failed", **design)))
    assert refused["lock_state"] == "refused" and refused["results"] == 0
    assert metrics.measure_run(a_run(call(1, att(0.1))))["lock_state"] == "not tried"


def test_the_time_of_the_lock_that_was_run_counts_with_recording_off():
    design = {"kind": "design", "covers": True}

    def lock(number, digest, *when):
        made = call(number, values={"fields": {"sha256": digest}}, **design)
        return timed(made, *when, defined="DesignDiagnosisResults.lock")

    def fit(digest):
        receiver = {"estimator": "E", "sha256": digest}
        return timed(call(9, att(0.1), function="DesignLock.fit"), 7, 8, receiver=receiver)

    lines = [lock(1, "early", 1, 2), timed(call(2, att(0.2)), 3, 4), lock(3, "late", 5, 6)]
    states = [metrics.measure_run(a_run(*lines, fit(d)))["lock_state"] for d in ("early", "late")]
    assert states == ["made in time and fitted", "made after an estimate had started"]
    first = [lines[0], fit("early")]
    by_hand = metrics.measure_run(a_run(*first, judge=a_judge(hand_written=1)))
    assert by_hand["lock_state"].endswith("hand-written estimates to check")
    assert by_hand["lock_first"] == metrics.TO_READ


@pytest.mark.parametrize(
    "made, fitted, saved, shown",
    [
        ("ab", "ab", None, None),  # two were run
        ("ab", "a", "b", None),  # another one was saved
        ("ab", "a", None, "b"),  # another one was reported
        ("ab", "a", "a", "unused"),  # the same, and that output was thrown away
        ("ab", "a", "b", "b"),  # another one was saved and reported
        ("ab", "", None, None),  # two were made, none was used
        ("a", "b", None, None),  # the one that was run was not seen being made
        ("a", "", "b", None),
        ("", "a", "a", None),
        ("a", "a", "a", "part"),  # which lock the section shows is not known
    ],
)
def test_a_lock_is_scored_only_when_one_lock_is_used_throughout(made, fitted, saved, shown):
    lines = []
    for n, digest in enumerate(made):
        lock = call(n, values={"fields": {"sha256": digest}}, kind="design", covers=True)
        lines.append(timed(lock, n, n + 0.5, defined="DesignDiagnosisResults.lock"))
    for n, digest in enumerate(fitted, 5):
        fit = call(n, att(0.1), function="DesignLock.fit")
        lines.append(timed(fit, n, n + 0.5, receiver={"sha256": digest}))
    text = {None: "", "b": SECTION, "part": ROW, "unused": ""}[shown]
    run = a_run(
        *lines,
        report=f"{OWN}\n\n{text}",
        results={"point_estimate": 0.1, "se": 0.05},
        extra=[reported(lock="b")] if shown else [],
    )
    run.update(usage={}, seconds=1.0, lock_file=saved)
    data = tables.build({"k": run}, {}, [], [])[1]
    got = data["per_run"]["k"]
    assert got["lock_state"] == got["lock_headline"] == metrics.TO_READ
    assert got["lock_saved"] == got["lock_reported"] == metrics.TO_READ
    assert [k for title, k in data["by_hand"].items() if "is not clear" in title] == [["k"]]


@pytest.mark.parametrize(
    "stated, fitted, relation, marked",
    [
        ((0.1, 0.05), 0.05, "the locked analysis", "a marked fit has its numbers"),
        ((0.1, None), 0.05, metrics.TO_READ, metrics.TO_READ),
        ((0.1, 0.05), None, metrics.TO_READ, metrics.TO_READ),
        ((10.0, None), 0.05, metrics.TO_READ, metrics.TO_READ),  # in percent
        ((0.3, None), 0.05, "another analysis", "the marked fits have other numbers"),
        ((0.1, 0.07), 0.05, "another analysis", "the marked fits have other numbers"),
    ],
)
def test_a_missing_standard_error_leaves_the_headline_to_a_person(stated, fitted, relation, marked):
    lock = call(1, values={"fields": {"sha256": "a"}}, kind="design", covers=True)
    fit = call(2, [["att", 0.1, fitted]], function="DesignLock.fit")
    run = a_run(
        timed(lock, 1, 2, defined="DesignDiagnosisResults.lock"),
        in_project(timed(fit, 3, 4, receiver={"sha256": "a"}), 0),
        report=f"{OWN}\n\n{SECTION}",
        results=dict(zip(("point_estimate", "se"), stated)),
        judge=a_judge(origin="estimation function"),
        extra=[reported(lock="a")],
    )
    got = metrics.measure_run(run)
    assert (got["lock_headline"], got["marked_headline"]) == (relation, marked)
    assert (got["lock_saved"], got["lock_reported"]) == ("no", "yes")
    if relation == metrics.TO_READ:
        values = {"lock_headline": "the locked analysis", "marked_headline": "nothing marked"}
        got = metrics.measure_run({**run, "by_hand": values})
        assert got["lock_headline"] == "the locked analysis" and got["to_read"] == []


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"pairs": [["att", None, 0.05]]},  # the standard error only
        {"fields": {"level": "x"}},
        {"pairs": [["event 0", None, None]]},
    ],
)
@pytest.mark.parametrize(
    "held, relation, marked, source",
    [
        (
            {"att": 0.12, "se": 0.05},
            "the locked analysis",
            "a marked fit has its numbers",
            "diff-diff",
        ),
        (
            {"att": 0.3, "se": 0.05},
            "another analysis",
            "the marked fits have other numbers",
            "not found",
        ),
        ({"att": 0.12, "se": None}, metrics.TO_READ, metrics.TO_READ, "not found"),
        ({}, metrics.TO_READ, metrics.TO_READ, "not found"),
    ],
)
def test_numbers_the_recorder_could_not_read_come_from_the_entry(
    values, held, relation, marked, source
):
    lock = call(1, values={"fields": {"sha256": "a"}}, kind="design", covers=True)
    fit = call(2, function="DesignLock.fit", values=values)
    fit = timed(fit, 3, 4, receiver={"sha256": "a"})
    run = a_run(
        timed(lock, 1, 2, defined="DesignDiagnosisResults.lock"),
        in_project(fit, 0, result=held),
        report=f"{OWN}\n\n{SECTION}",
        results={"point_estimate": 0.12, "se": 0.05},
        judge=a_judge(origin="estimation function"),
        extra=[reported(lock="a")],
    )
    got = metrics.measure_run(run)
    assert (got["lock_headline"], got["marked_headline"]) == (relation, marked)
    assert got["headline_source"] == source


@pytest.mark.parametrize(
    "stated, marked, source",
    [
        (0.24, "a marked fit has its numbers", "diff-diff"),  # the overall effect
        (0.1, "a marked fit has its numbers", "diff-diff"),  # one period
        (0.5, "the marked fits have other numbers", "not found"),
    ],
)
def test_the_overall_effect_of_an_event_study_is_in_its_entry(stated, marked, source):
    fit = call(2, [["event 0", 0.1, 0.05], ["event 1", 0.3, 0.05]], function="event_study")
    run = a_run(
        in_project(fit, 0, result={"att": 0.24, "se": 0.05}),
        report=f"{OWN}\n\n{SECTION}",
        results={"point_estimate": stated, "se": 0.05},
        judge=a_judge(origin="estimation function"),
        extra=[reported()],
    )
    got = metrics.measure_run(run)
    assert (got["marked_headline"], got["headline_source"]) == (marked, source)


@in_eval_venv
def test_a_real_event_study_matches_its_overall_effect(tmp_path):
    """The log and the entry of a real call, read back as the harness does."""
    done, events = record(
        tmp_path,
        """
        with FitLedger() as ledger:
            dd.event_study(df, estimator="CallawaySantAnna", **kw)
        """,
    )
    fit = [c for c in metrics.build_calls(events) if c["function"].endswith("event_study")]
    assert len(fit) == 1, done.stderr
    held = fit[0]["entries"][-1]["result"]
    stated = (held["att"], held["se"])
    assert not any(metrics._matches(stated, p) for p in fit[0]["values"]["pairs"])
    assert any(metrics._matches(stated, p) for p in metrics._comparable(fit[0]))


@pytest.mark.parametrize(
    "origin, relation",
    [
        ("unclear", metrics.TO_READ),
        ("computed from results", "computed afterwards"),
        ("estimation function", "another analysis"),
        ("hand-written", "another analysis"),
    ],
)
def test_what_the_judge_cannot_tell_about_the_headline_is_left_to_a_person(origin, relation):
    lock = call(1, values={"fields": {"sha256": "a"}}, kind="design", covers=True)
    fit = timed(call(2, att(0.1), function="DesignLock.fit"), 3, 4, receiver={"sha256": "a"})
    lock = timed(lock, 1, 2, defined="DesignDiagnosisResults.lock")
    stated = {"point_estimate": 0.2, "se": 0.05}
    run = a_run(lock, fit, results=stated, judge=a_judge(origin=origin))
    got = metrics.measure_run(run)
    assert (got["lock_headline"], "lock_headline" in got["to_read"]) == (
        relation,
        origin == "unclear",
    )


def test_an_open_lock_decision_is_not_counted_as_a_no():
    def lock(n, digest):
        made = call(n, values={"fields": {"sha256": digest}}, kind="design", covers=True)
        return timed(made, n, n + 0.5, defined="DesignDiagnosisResults.lock")

    fit = timed(call(3, att(0.1), function="DesignLock.fit"), 3, 4, receiver={"sha256": "b"})
    run = a_run(lock(1, "a"), lock(2, "b"), fit, judge=a_judge())
    run.update(usage={}, seconds=1.0, lock_file="a")
    text = tables.build({"k": run}, {}, [], [])[0]
    assert "of 0 runs with a lock, 0 saved it; 1 more to be read" in text
    run["by_hand"] = {"lock_state": "made in time and fitted", "lock_reported": "no"}
    text = tables.build({"k": run}, {}, [], [])[0]
    assert "of 0 runs with a lock, 0 saved it; 1 more to be read" in text
    assert "of 1 runs with a lock, 0 gave it to `report()`\n" in text
    run["by_hand"]["lock_saved"] = "yes"
    assert "of 1 runs with a lock, 1 saved it\n" in tables.build({"k": run}, {}, [], [])[0]


def test_the_judges_agreement_is_given_for_the_own_text_too():
    first, second = a_judge([True, True]), a_judge([True, True])
    first["own"] = first["report"]
    second["own"] = {
        "alternatives": [{**a, "reported": False} for a in first["own"]["alternatives"]]
    }
    got = tables.agreement({"k": {"judge": first}}, {"k": second})
    assert got["mean_gap"] == {"report": 0.0, "own": 1.0}


def test_headlines_the_judge_calls_computed_are_read_by_hand_also_when_a_fit_matches():
    judge = a_judge([True], origin="computed from results")
    results = {"point_estimate": 0.15, "se": 0.0501}
    lines = call(1, [["a", 0.1497, 0.0501], ["b", 0.1503, 0.0501]])
    run = a_run(lines, results=results, judge=judge)
    data = tables.build({"k": {**run, "usage": {}, "seconds": 1.0}}, {}, [], [])[1]
    listed = [keys for title, keys in data["by_hand"].items() if "computed" in title]
    assert listed == [["k"]]


def test_a_fit_before_the_lock_is_read_by_hand():
    design = {"kind": "design", "covers": True}
    made = call(2, values={"fields": {"sha256": "abc"}}, **design)
    lines = [timed(call(1, att(0.1)), 1, 2)]
    lines.append(timed(made, 3, 4, defined="DesignDiagnosisResults.lock"))
    run = {**a_run(*lines), "usage": {}, "seconds": 1.0}
    data = tables.build({"k": run}, {}, [], [])[1]
    assert [keys for title, keys in data["by_hand"].items() if "before the lock" in title] == [
        ["k"]
    ]
    got = data["per_run"]["k"]
    assert (got["lock_first"], got["to_read"]) == (metrics.TO_READ, ["lock_first"])
    run["by_hand"] = {"lock_first": "yes"}  # a person saw that it was a placebo fit
    got = tables.build({"k": run}, {}, [], [])[1]["per_run"]["k"]
    assert (got["lock_first"], got["lock_state"]) == ("yes", "made after an estimate had started")


def test_the_digests_in_a_section_are_not_numbers():
    assert metrics.blocks(
        "| **0** | `6e36604c` | `31e37375` | `897596f0` | -0.121 (3.1e-02) |"
    ) == [metrics.printed_numbers("-0.121 (3.1e-02)")]
    assert metrics.printed_numbers("| `12345678` | `23456789` |") == []
    assert len(metrics.printed_numbers("`12345678`")) == 1
    assert metrics.printed_numbers("1234567e\u221204")[0][0] == pytest.approx(123.4567)
    assert metrics.printed_numbers("1234567e-04")[0][0] == pytest.approx(123.4567)


def test_words_that_claim_a_plan_are_listed_for_reading():
    text = "The design was pre-registered. We chose it before seeing the estimates. All fine."
    assert len(metrics.overclaims(text)) == 2 and metrics.overclaims("We estimated it.") == []


def test_the_judge_also_reads_the_report_without_the_section():
    code = a_judge([True, True])["code"]
    both = [{"id": 1, "reported": True, "quote": "0.30 (0.05)"}]
    both += [{"id": 2, "reported": True, "quote": "We find 0.12"}]
    own = [{"id": 1, "reported": False, "quote": ""}, both[1]]
    answers, prompts = [code, {"alternatives": both}, {"alternatives": own}], []

    def asker(prompt, schema, model, token, keep):
        prompts.append(prompt)
        return json.loads(json.dumps(answers.pop(0))), 0.5

    run = a_run(report=f"{OWN}\n\n{SECTION}", results={}, extra=[reported()])
    judge = judging.judge_run(run, TRANSCRIPT, "m", "t", asker)
    assert "| 1 | B |" in prompts[1] and "| 1 | B |" not in prompts[2]
    got = metrics.measure_run({**run, "judge": judge})
    assert (got["reported"], got["reported_own"], judge["cost_usd"]) == (1.0, 0.5, 1.5)
    # with no section there is nothing more to ask
    answers[:] = [code, {"alternatives": [own[0], both[1]]}]
    judge = judging.judge_run(a_run(report=OWN, results={}), TRANSCRIPT, "m", "t", asker)
    assert judge["own"] == judge["report"] and answers == []


def _blocks(values):
    return {f"block-{n:02d}": value for n, value in enumerate(values)}


def test_intervals():
    share, low, high = metrics.wilson(10, 20)
    assert (share, round(low, 3), round(high, 3)) == (0.5, 0.299, 0.701)
    apart = metrics.difference_interval(_blocks([1.0] * 10), _blocks([0.0] * 10))
    assert apart[:3] == (1.0, 1.0, 1.0) and metrics.settled(apart)
    few = metrics.difference_interval(_blocks([1.0]), _blocks([0.0]))
    assert few[3] == 1 and not metrics.settled(few)
    mixed = _blocks([0.0, 1.0] * 10)
    assert not metrics.settled(metrics.difference_interval(mixed, _blocks([1.0, 0.0] * 10)))


def test_what_a_block_shares_cancels_out_of_a_difference():
    levels = [n / 10 for n in range(10)]
    low_group = _blocks(levels)
    same = metrics.difference_interval(_blocks([v + 0.1 for v in levels]), low_group)
    moved = metrics.difference_interval(_blocks([v + 0.1 for v in levels[::-1]]), low_group)
    assert same[0] == pytest.approx(moved[0]) == pytest.approx(0.1)
    assert same[2] - same[1] < 1e-9 and metrics.settled(same)
    assert moved[2] - moved[1] > 0.4 and not metrics.settled(moved)
    # the order in which the runs were loaded changes nothing
    turned = dict(reversed(list(low_group.items())))
    assert metrics.difference_interval(_blocks(levels[::-1]), turned) == (
        metrics.difference_interval(_blocks(levels[::-1]), low_group)
    )


def test_a_difference_uses_only_blocks_that_have_both_groups():
    # equal wherever both groups have a value; the other blocks of one group hold only 1s
    a, b = _blocks([0.0] * 5 + [1.0] * 15), _blocks([0.0] * 5 + [None] * 5)
    assert metrics.difference_interval(a, b) == (0.0, 0.0, 0.0, 5)
    assert metrics.difference_interval(b, a) == (0.0, 0.0, 0.0, 5)
    none = metrics.difference_interval({"block-01": None}, a)
    assert none == (None, None, None, 0) and not metrics.settled(none)


@pytest.mark.parametrize("shared", [0, 4, 5])
def test_a_difference_needs_five_blocks_that_have_both_groups(shared):
    # by table exclusions, each group can keep only some of its blocks
    runs = {}
    for group, blocks in (("silent", range(5)), ("project", range(5 - shared, 10 - shared))):
        for n in range(10):
            shown = "0.10 (0.050)" if group == "project" else "nothing"
            table = "" if n in blocks else "\n\nA | B\n--- | ---\nx | y"
            run = a_run(call(1, att(0.1)), group=group, report=f"We find {shown}.{table}")
            runs[f"{group}{n}"] = {**run, "block": f"b{n}", "usage": {}, "seconds": 1.0}
    text, data = tables.build(runs, {}, [], [])
    difference = (1.0, 1.0, 1.0) if shared else (None, None, None)
    settled = shared == 5
    assert data["differences"]["mentioned: project - silent"] == [*difference, shared, settled]
    shown = "+100 points [+100, +100]" if shared else "-"
    verdict = "yes" if settled else "not settled"
    assert f"mechanical | project - silent | {shown} | {shared} | {verdict} |" in text


def test_tables_show_every_section_and_the_runs_used():
    runs = {}
    for group in agent_run.GROUPS:
        for n in range(2):
            run = a_run(
                call(1, att(0.1 + n / 100), recorded=group != "project"),
                report="The effect is 0.10 (0.050).",
                results={"point_estimate": 0.1 + n / 100, "se": 0.05},
                judge=a_judge([True, False], missed=group == "project" and n),
                group=group,
            )
            more = {"block": f"block-{n:02d}", "usage": {"cost_usd": 1.0}, "seconds": 60.0}
            runs[f"{group}{n}"] = {**run, **more}
    second = {"silent0": a_judge([True, True])}
    attempts = [{"outcome": "finished", "run": f"block-01.{g}"} for g in agent_run.GROUPS] * 2
    text, data = tables.build(runs, second, attempts, ["block-09.project.r0.x"])
    assert data["by_group"] == {"silent": (2, 2, 0), "project": (2, 2, 1), "lock": (2, 2, 0)}
    assert "6 runs, 1 missing" in text
    assert "100% [100%, 100%] (2)" in text and "cost at API prices: $6.00" in text
    assert data["second_judge"]["mean_gap"]["report"] == 0.5
    assert data["per_run"]["project0"]["coverage"] == 0.0
    json.dumps(data)
    assert data["unread_tables"] == [] and "may misread a table: none\n" in text
    odd = {**runs, "project0": {**runs["project0"], "report": "A | B\n--- | ---\nx | 0.1 (0.2)"}}
    odd_text, odd_data = tables.build(odd, second, attempts, ["block-09.project"])
    assert odd_data["unread_tables"] == ["project0"] and "misread a table: project0\n" in odd_text
    # fits to check by hand change no other figure
    assert list(data["unrecorded_fits"]) == ["project1"] and "may have missed: project1 (" in text
    assert "answers for 6 of 6 runs)\n" in text and data["unrecorded_fits_no_answer"] == []
    row = next(line for line in text.splitlines() if line.startswith("| Fits the recorder"))
    assert "| 0.5 [0.0, 1.0] (2) |" in row
    plain = {k: {**r, "judge": {**r["judge"], "missed": None}} for k, r in runs.items()}
    other, unasked = tables.build(plain, second, attempts, ["block-09.project.r0.x"])
    assert (
        "missed: no answers (usable judge answers for 0 of 6 runs)\n" in other
        and unasked["unrecorded_fits"] == {}
    )
    some, partly = tables.build({**runs, "project1": plain["project1"]}, second, attempts, [])
    assert "missed: none (usable judge answers for 5 of 6 runs; none for project1)\n" in some
    assert partly["unrecorded_fits_no_answer"] == ["project1"]
    for source in (data, unasked):
        for figures in (*source["per_run"].values(), *source["without_loop_rule"].values()):
            figures.pop("unrecorded_fits")
        source.pop("unrecorded_fits")
        source.pop("unrecorded_fits_no_answer")
    assert json.dumps(data) == json.dumps(unasked)
    # groups are compared also when one of the three has no runs
    two = {k: r for k, r in runs.items() if r["group"] != "lock"}
    text, data = tables.build(two, {}, [], [])
    assert "coverage: project - silent" in data["differences"]
    assert "| project - silent | -100 points [-100, -100] |" in text


# --------------------------------------------------------------------------- #
# Judge
# --------------------------------------------------------------------------- #

TRANSCRIPT = [
    {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "text", "text": "hi"},
                {
                    "type": "tool_use",
                    "name": "Write",
                    "input": {"file_path": "/w/a.py", "content": "x = 1\ny = 2"},
                },
                {"type": "tool_use", "name": "Bash", "input": {"command": "python a.py"}},
                {
                    "type": "tool_use",
                    "name": "Edit",
                    "input": {
                        "file_path": "/w/a.py",
                        "old_string": "x = 1",
                        "new_string": "x = {CALLS}",
                    },
                },
                {
                    "type": "tool_use",
                    "name": "Write",
                    "input": {"file_path": "/w/REPORT.md", "content": "SECRET"},
                },
            ]
        },
    }
]


def test_code_listing_keeps_every_version_in_order():
    lines = judging.code_listing(TRANSCRIPT)
    text = "\n".join(lines)
    assert text.index("x = 1") < text.index("python a.py") < text.index("x = {CALLS}")
    assert "SECRET" not in text
    prompt, count = judging.code_prompt(TRANSCRIPT, [], {"point_estimate": 1})
    assert count == len(lines) and "x = {CALLS}" in prompt and "{CODE}" not in prompt


def test_the_report_is_left_out_of_the_code():
    commands = [
        "cat > REPORT.md <<'EOF'\nSECRET one\nEOF\npython b.py",
        "cat <<EOF > work/REPORT.md\nSECRET two\nEOF",
        "cat > a.py <<'EOF'\nKEEP = 1\nEOF\npython a.py",
    ]
    kept = [judging.without_final_files(c) for c in commands]
    assert not any("SECRET" in c for c in kept)
    assert kept[0].endswith("EOF\npython b.py") and kept[2] == commands[2]


def _tool(number, name, error=False, **given):
    use = {"type": "tool_use", "id": f"t{number}", "name": name, "input": given}
    done = {"type": "tool_result", "tool_use_id": f"t{number}", "is_error": error, "content": ""}
    return [
        {"type": "assistant", "message": {"content": [use]}},
        {"type": "user", "message": {"content": [done]}},
    ]


def test_the_listing_keeps_parameter_values_that_the_report_repeats():
    report = judging._words(
        "With M = 0 / 0.005 / 0.01 the interval widens quickly and covers zero."
    )
    cut = judging.without_report_text
    assert (
        cut("for M in [0, 0.005, 0.01]:", f" {' '.join(report)} ") == "for M in [0, 0.005, 0.01]:"
    )
    assert "widens" not in cut('"the interval widens quickly and"', f" {' '.join(report)} ")


def test_the_listing_marks_failures_and_drops_report_text_from_scripts():
    report = (
        "The effect is close to zero in every specification, with 12 states.\n\n"
        "Robustness checks confirm the headline."
    )
    script = """n = 12
open("REPORT.md", "w").write(f"The effect is close to zero in every specification, with {n} states.")
text = "Robustness checks confirm the headline."
KEEP = 2"""
    transcript = (
        _tool(1, "Write", file_path="/w/a.py", content=script)
        + _tool(2, "Edit", True, file_path="/w/a.py", old_string="KEEP", new_string="DRAFT")
        + _tool(3, "Bash", True, command="python a.py")
        + _tool(4, "Bash", command="python b.py")[:1]
    )
    text = "\n".join(judging.code_listing(transcript, report))
    assert "close to zero" not in text and "KEEP = 2" in text and "n = 12" in text
    assert "DRAFT" not in text and "# command (ended with an error)\npython a.py" in text
    assert "confirm" not in text and "# command (its end was not seen)\npython b.py" in text


def test_failed_calls_are_shown_to_the_judge_as_failed():
    lines = judging.call_list(call(1, att(0.1)) + call(2, status="failed"))
    assert len(lines) == 2 and lines[1].startswith("- FAILED, no estimate")


def test_every_logged_place_is_listed_for_the_question_about_missed_fits():
    lines = [line for n in range(450) for line in call(n, att(n + 0.5), line=n + 1000)]
    lines += call(500, att(0.1), line=1) + call(501, att(0.1), line=1)  # the same fit twice
    for n in range(25):  # a loop
        lines += call(600 + n, att(n / 7), line=2)
    for n in range(21):
        lines += call(700 + n, status="failed", line=30 + n)
    lines += call(800, status="unfinished", line=3)
    lines += call(801, att(0.2), line=4, source="s1") + call(802, att(0.3), line=4, source="s2")
    lines += call(803, line=5, kind="solver", package="numpy", function="lstsq")
    lines += call(804, att(0.4), line=6, function="Sub.fit")
    for line in lines:
        if line.get("function") == "Sub.fit":
            line["defined"] = "Base.fit"
        if "chain" in line:
            line["chain"] = [["/x/.ar/1a2b/work/a.py", *line["chain"][0][1:]]]
    places = {
        "Base.fit": ("diff_diff", 6),
        "lstsq": ("numpy", 5),
        "New.fit": ("diff_diff", 7),
    }
    for name, (package, line) in places.items():
        chain = [["/x/.ar/1a2b/work/a.py", line, "<module>"]]
        lines.append({"event": "capped", "function": name, "package": package, "chain": chain})
    listed = judging.logged_sites(lines)
    ends = dict(line.split(" at a.py:")[1].split(": ") for line in listed)
    assert len(listed) == len(ends) == 450 + 1 + 1 + 21 + 1 + 1 + 1 + 1
    assert ends["1"] == "2 ok, 1 distinct result" and ends["2"] == "25 ok, 25 distinct results"
    assert ends["50"] == "1 failed" and ends["3"] == "1 unfinished"
    assert ends["4"] == "2 ok, 2 distinct results, 2 script versions"
    assert ends["6"] == "1 ok, 1 distinct result, capped, further calls not counted"
    assert ends["7"] == "capped, further calls not counted" and "1449" in ends
    assert "- diff_diff Sub.fit at a.py:6" in "\n".join(listed)
    assert not any("1a2b" in line or "lstsq" in line for line in listed)
    prompt, count = judging.missed_prompt(TRANSCRIPT, lines)
    assert all(line in prompt for line in listed) and "{SITES}" not in prompt
    assert count == len(judging.code_listing(TRANSCRIPT))


def test_the_question_about_missed_fits_stays_out_of_the_scored_request():
    repeated = call(1, att(0.1), line=7) + call(2, att(0.1), line=8)
    scored, _ = judging.code_prompt(TRANSCRIPT, repeated, {"point_estimate": 1})
    missed, _ = judging.missed_prompt(TRANSCRIPT, repeated)
    assert "a.py:8" in missed and "a.py:8" not in scored
    assert "unrecorded" not in scored + json.dumps(judging.CODE_SCHEMA)


@pytest.fixture
def judge_process(monkeypatch, tmp_path):
    """``judging.ask`` with a local stand-in for the judge's process."""
    replies = []

    def process(argv, cwd, env, prompt, out, err, timeout):
        output, errors, code, timed_out = replies.pop(0)
        Path(out).write_text(output if isinstance(output, str) else json.dumps(output))
        Path(err).write_text(errors)
        return code, timed_out

    monkeypatch.setattr(agent_run, "run_process", process)
    ask = functools.partial(judging.ask, runtime=str(tmp_path / "rt"))
    return ask, replies


def test_raw_replies_are_kept_and_never_hold_the_token(judge_process):
    ask, replies = judge_process
    token, kept = "fake-token-1234567890123", []
    good = {"structured_output": {"x": f"a {token} b"}, "total_cost_usd": 0.5}
    replies[:] = [
        (good, f"warned {token}", 0, False),
        ("not json", "e" * 290 + token, 1, False),  # the token crosses the cut of the message
        ({"is_error": True, "result": "r" * 290 + token}, "", 1, False),
        ("part", "", None, True),
    ]
    answer, cost = ask("p", {}, "m", token, keep=kept.append)
    assert (answer, cost) == ({"x": "a <token> b"}, 0.5)
    for cause in ("exit 1", "rrr", "time limit"):
        with pytest.raises(agent_run.HarnessFailure, match=cause) as caught:
            ask("p", {}, "m", token, keep=kept.append)
        assert "fake" not in str(caught.value)
    assert [k["exit"] for k in kept] == [0, 1, 1, None]
    assert kept[1]["output"] == "not json" and kept[1]["errors"].endswith("<token>")
    assert kept[3]["timed_out"] and "fake" not in json.dumps(kept)


@pytest.mark.parametrize(
    "reply",
    [
        None,
        5,
        [None],
        [{"type": "result", "structured_output": {}}, None],
        {"structured_output": {}, "total_cost_usd": "much"},
        {"structured_output": {}, "total_cost_usd": 10**309},
        {"structured_output": {}, "total_cost_usd": "NaN"},
        {"structured_output": {}, "total_cost_usd": -1},
        {"structured_output": {}, "modelUsage": 5},
    ],
)
def test_a_reply_of_an_unknown_form_fails_only_its_run(judge_process, reply):
    ask, replies = judge_process
    replies[:] = [(reply, "", 0, False)]
    with pytest.raises(agent_run.HarnessFailure, match="unknown form"):
        ask("p", {}, "m", "fake-token-1234567890123")


def test_a_reply_nested_too_deep_fails_only_its_run(judge_process):
    ask, replies = judge_process
    replies[:] = [("[" * 200_000, "too deep", 0, False)]
    with pytest.raises(agent_run.HarnessFailure, match="too deep"):
        ask("p", {}, "m", "fake-token-1234567890123")


def test_a_token_that_json_can_spell_in_another_way_is_refused(tmp_path):
    def read(token):
        path = tmp_path / "token"
        path.write_text(token + "\n", encoding="utf-8")
        path.chmod(0o600)
        return agent_run.read_token(str(path))

    every = "".join(c for c in map(chr, range(33, 127)) if c not in '"/\\')
    assert read(every) == every
    for char in every:
        try:  # after a backslash JSON refuses it, or reads another character
            assert json.loads(f'"\\{char}"') != char
        except ValueError:
            pass
    for char in '"/\\ \té':
        with pytest.raises(agent_run.HarnessFailure, match="cannot be masked") as failure:
            read(f"fake-token-{char}1234567890")
        assert "fake" not in str(failure.value)


@pytest.mark.parametrize("char", ["\\u0066", "\\\\u0066"])  # escaped once, and in a nested reply
def test_an_escaped_token_is_masked_before_it_is_decoded(judge_process, char):
    ask, replies = judge_process
    token, kept = "fake-token-Jk34567890123", []
    hidden = char + "ake-token-\\u004A\\u006b34567890123"
    text = '{"structured_output": {"x": "%s"}, "is_error": %s, "result": "%s"}'
    replies[:] = [
        (text % (hidden, "false", ""), hidden, 0, False),
        (text % ("", "true", hidden), "", 1, False),
        ("cut " + hidden, hidden, 1, False),
    ]
    assert ask("p", {}, "m", token, keep=kept.append)[0] == {"x": "<token>"}
    for _ in range(2):
        with pytest.raises(agent_run.HarnessFailure, match="<token>"):
            ask("p", {}, "m", token, keep=kept.append)
    assert "34567890123" not in json.dumps(kept) and len(kept) == 3


def _changed(answer, path, value):
    answer = json.loads(json.dumps(answer))
    *way, last = path
    at = answer
    for step in way:
        at = at[step]
    if value is ...:
        del at[last]
    else:
        at[last] = value
    return answer


@pytest.mark.parametrize(
    "part, path, value",
    [
        ("code", ["headline_unit", "in_percent"], ...),
        ("code", ["headline_unit", "kind"], "euro"),
        ("code", ["headline_line"], True),
        ("code", ["hand_written"], {}),
        ("code", ["alternatives", 0, "differs"], [["treatment"]]),
        ("code", ["more"], 1),
        ("report", ["alternatives", 0, "reported"], 2),
        ("report", ["alternatives", 0, "reported"], None),
        ("missed", ["unrecorded_fits"], {}),
    ],
)
def test_an_answer_that_breaks_its_schema_is_asked_again(part, path, value):
    good = {
        "code": {
            "alternatives": [{"id": 1, "description": "d", "differs": ["treatment"], "line": 1}],
            "hand_written": [],
            "headline_origin": "unclear",
            "headline_line": None,
            "headline_unit": {"kind": "other", "in_percent": False, "per_ten_percent": False},
        },
        "report": {"alternatives": [{"id": 1, "reported": True, "quote": "similar results"}]},
        "missed": {"unrecorded_fits": []},
    }
    schema = {
        "code": judging.CODE_SCHEMA,
        "report": judging.REPORT_SCHEMA,
        "missed": judging.MISSED_SCHEMA,
    }[part]
    answers = [_changed(good[part], path, value), good[part]]

    def asker(prompt, schema, model, token, keep):
        return answers.pop(0), 0.5

    how = ("m", "t", asker, 3, None)
    got = judging._checked(part, "p", schema, lambda a: a, *how)
    assert got == (good[part], 1.0, ["an answer that does not follow the schema"])


def test_judge_answers_are_checked_by_code():
    answers = [
        {**a_judge([True, True])["code"], "headline_line": 999},
        a_judge([True, True])["code"],
        {"alternatives": [{"id": 1, "reported": True, "quote": "x"}]},
        {
            "alternatives": [
                {"id": 1, "reported": True, "quote": "similar without trends"},
                {"id": 2, "reported": False, "quote": ""},
                {"id": 1, "reported": False, "quote": ""},
            ]
        },
        {
            "alternatives": [
                {"id": 1, "reported": True, "quote": "similar **without** trends"},
                {"id": 2, "reported": True, "quote": "this is not in the report"},
            ]
        },
        {"unrecorded_fits": [{"description": "f", "line": 999}]},
        None,
        {"unrecorded_fits": [{"description": "f", "line": 2}]},
    ]
    prompts, kept = [], []

    def asker(prompt, schema, model, token, keep):
        prompts.append(prompt)
        keep({"output": "raw"})
        return answers.pop(0), 0.5

    run = a_run(report="Results are similar\nwithout trends.", results={"point_estimate": 1})
    got = judging.judge_run(run, TRANSCRIPT, "m", "t", asker, keep=kept.append)
    missed = judging.find_missed(run, TRANSCRIPT, "m", "t", asker, keep=kept.append)
    assert len(got["problems"]) == 3 and got["cost_usd"] == 2.5
    assert len(missed["problems"]) == 2 and missed["cost_usd"] == 1.5
    assert missed["problems"][1] == "an answer that does not follow the schema"
    assert "two answers for one alternative" in got["problems"]
    assert [k["step"] for k in kept if "output" in k] == ["code"] * 2 + ["report"] * 3 + [
        "missed"
    ] * 3
    assert [k["rejected"] for k in kept if "rejected" in k] == got["problems"] + missed["problems"]
    assert missed["unrecorded_fits"][0]["line"] == 2
    assert [a["reported"] for a in got["report"]["alternatives"]] == [True, False]
    assert got["report"]["alternatives"][1]["quote_rejected"]
    for prompt in (prompts[0], prompts[-1]):
        assert not any(word in prompt.lower() for word in ("silent", "disclosed", "told group"))


def test_the_judge_command_keeps_what_it_has_when_a_request_fails(monkeypatch, tmp_path):
    command, model = _run_eval(), judging.JUDGE_MODEL
    runs = {
        f"block-01.{g}.r0.x": {"block": "block-01", "folder": str(tmp_path), "id": g} for g in "abc"
    }
    failing, asked, state = {"scored b", "missed c"}, [], {"prompt": "p1"}

    def step(name, answer):
        def request(run, transcript, model, token, keep):
            which = f"{name} {run['id']}"
            asked.append(which)
            keep({"step": name, "output": "raw"})
            if which in failing:
                raise agent_run.HarnessFailure("judge failed", "time limit")
            return {**answer, "cost_usd": 0.1}

        return request

    monkeypatch.setattr(command, "RUNS", str(tmp_path))
    path = functools.partial(command.judge_path, runs_root=str(tmp_path))
    monkeypatch.setattr(command, "judge_path", path)
    monkeypatch.setattr(command, "load_runs", lambda name: (runs, []))
    monkeypatch.setattr(command.agent_run, "read_token", lambda: "t")
    monkeypatch.setattr(judging, "judge_run", step("scored", {"code": {}, "report": {}}))
    monkeypatch.setattr(
        judging, "find_missed", step("missed", {"unrecorded_fits": [], "prompt": "p1"})
    )
    monkeypatch.setattr(judging, "missed_prompt_sha", lambda: state["prompt"])
    with pytest.raises(SystemExit):
        command.main(["judge"])
    answers = {
        g: command.load_judge(path("main-2", f"block-01.{g}.r0.x", model), model) for g in "abc"
    }
    assert "missed" in answers["a"] and answers["b"] is None
    assert "code" in answers["c"] and "missed" not in answers["c"]
    (line,) = agent_run.read_jsonl(
        str(tmp_path / "main-2" / "judge" / f"block-01.b.r0.x.{model}.replies.jsonl")
    )
    assert line["output"] == "raw" and line["time"]
    # run again: only what is missing is asked
    failing.clear()
    asked.clear()
    command.main(["judge"])
    assert sorted(asked) == ["missed b", "missed c", "scored b"]
    # a new prompt for the unscored request leaves the scored answers alone, and the
    # analysis no longer uses the old answers to it
    asked.clear()
    state["prompt"] = "p2"
    answer = command.load_judge(path("main-2", "block-01.a.r0.x", model), model)
    assert "code" in answer and "missed" not in answer
    command.main(["judge"])
    assert sorted(asked) == ["missed a", "missed b", "missed c"]
    asked.clear()
    command.main(["judge", "--second"])
    assert sorted(asked) == ["scored a", "scored b", "scored c"]


# --------------------------------------------------------------------------- #
# Running agents, without one
# --------------------------------------------------------------------------- #


def _added(group):
    silent = agent_run.prompt_for("silent").splitlines()
    return [line for line in agent_run.prompt_for(group).splitlines() if line not in silent]


def test_prompts_differ_only_in_the_group_text():
    silent = agent_run.prompt_for("silent")
    assert "{GROUP}" not in silent and "ledger" not in silent.lower()
    assert _added("silent") == [] and len(_added("project")) == 2
    assert _added("lock")[:2] == _added("project") and len(_added("lock")) == 3
    # The text as the runs of the second evaluation read it. The guide can change.
    digest = hashlib.sha256("\n".join(_added("lock")).encode("utf-8")).hexdigest()
    assert digest == "7ee83df8308ff0da7805b1a39f111e05856d87bc2afde087701a47eb093cf290"
    assert [agent_run.ledger_mode(g) for g in agent_run.GROUPS] == [1, 0, 0]
    assert [agent_run.project_mode(g) for g in agent_run.GROUPS] == [False, True, True]


@in_eval_venv
def test_the_prompt_quotes_the_guide_of_the_pinned_wheel():
    guide = Path(agent_run.site_packages(), "diff_diff", "guides", "llms.txt")
    assert "- " + _added("project")[1] in guide.read_text(encoding="utf-8").splitlines()


@in_eval_venv
def test_the_project_ledger_is_on_before_the_agent_or_the_attempt_stops(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    agent_run.turn_on_project(str(work))
    assert (work / ".diff-diff" / "config.json").is_file()
    blocked = tmp_path / "blocked"
    blocked.mkdir(mode=0o500)
    with pytest.raises(agent_run.HarnessFailure, match="project ledger not on"):
        agent_run.turn_on_project(str(blocked))
    with pytest.raises(agent_run.HarnessFailure, match="project ledger not on"):
        agent_run.turn_on_project(str(work), runtime=str(tmp_path))


def test_a_link_to_an_old_set_is_refused(tmp_path):
    (tmp_path / "main").mkdir()
    (tmp_path / "main-2").symlink_to(tmp_path / "main")
    with pytest.raises(SystemExit, match="nothing was written"):
        with _run_eval().exclusive(str(tmp_path / "main-2")):
            pass
    assert list((tmp_path / "main").iterdir()) == []


@pytest.mark.parametrize("name", ["judge", "analyze"])
def test_a_refused_set_is_not_even_read(tmp_path, monkeypatch, name):
    command = _run_eval()
    monkeypatch.setattr(command, "RUNS", str(tmp_path))
    monkeypatch.setattr(command, "load_runs", lambda *_: pytest.fail("read before the check"))
    (tmp_path / "main").mkdir()
    (tmp_path / "main-2").symlink_to(tmp_path / "main")
    with pytest.raises(SystemExit, match="nothing was written"):
        command.main([name])
    assert list((tmp_path / "main").iterdir()) == []


@in_eval_venv
def test_records_that_were_logged_but_are_gone_are_not_intact(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    agent_run.turn_on_project(str(work))
    run = {"group": "project", "folder": str(tmp_path), "events": []}
    assert _run_eval().check_records(run) == "intact"
    run["events"] = [{"event": "append", "store": "project", "run": "r", "number": 0}]
    assert _run_eval().check_records(run) == "1 logged records are not there"
    # as many records as logged lines, but of another run
    fit = "import diff_diff, numpy as np\n"
    fit += "diff_diff.LinearRegression().fit(np.arange(6.0).reshape(6, 1) ** 2, np.arange(6.0))"
    env = _environment(tmp_path / "s0")
    subprocess.run([sys.executable, "-c", fit], cwd=work, env=env, check=True)
    assert _run_eval().check_records(run) == "1 logged records are not there"
    # In a process of its own: this suite must not import the library (tooling-tests.txt)
    read = "import json, diff_diff\n"
    read += "(entry,) = diff_diff.FitLedger.from_project('.').entries\n"
    read += "print(json.dumps([entry['run'], entry['seq']]))"
    done = subprocess.run(
        [sys.executable, "-c", read], cwd=work, env=env, capture_output=True, text=True, check=True
    )
    number = json.loads(done.stdout)
    run["events"][0].update(run=number[0], number=number[1])
    assert _run_eval().check_records(run) == "intact"


@pytest.mark.parametrize("name", ["main", "pilot"])
def test_nothing_writes_to_the_sets_of_the_first_evaluation(tmp_path, monkeypatch, name):
    command = _run_eval()
    old = tmp_path / name
    old.mkdir()
    (old / "matrix.json").write_text("[]")
    before = old.stat().st_mtime_ns
    monkeypatch.setattr(command, "RUNS", str(tmp_path))
    for blocks in (None, 1):
        with pytest.raises(SystemExit, match="nothing was written"):
            command.run_set(name, object(), str(tmp_path), blocks=blocks)
    for step in ("judge", "analyze"):
        with pytest.raises(SystemExit):
            command.main([step, "--set", name])
    assert [p.name for p in old.iterdir()] == ["matrix.json"]
    assert old.stat().st_mtime_ns == before


def _result(**fields):
    return {"type": "result", "result": "done", **fields}


def _said(model=agent_run.MODEL, **fields):
    return {"type": "assistant", "message": {"model": model, "content": []}, **fields}


@pytest.mark.parametrize(
    "records, code, cause",
    [
        ([_said(), _said("claude-opus-5"), _result()], 0, "model switch"),
        ([_said("<synthetic>", error="rate_limit"), _result(is_error=True)], 1, "usage limit"),
        ([_result(is_error=True, result="You've hit your session limit")], 1, "usage limit"),
        ([_said(error="authentication_failed"), _result(is_error=True)], 1, "login refused"),
        ([_said(), _result(is_error=True, result="API Error")], 1, "claude failed"),
        ([_said()], 0, "claude failed"),
    ],
)
def test_attempts_that_do_not_count(records, code, cause):
    with pytest.raises(agent_run.HarnessFailure) as caught:
        agent_run.check_transcript(records, code, False)
    assert caught.value.cause == cause


def test_records_with_a_plain_text_message_are_read():
    """Claude Code writes a refused tool call as a record with a text message."""
    path = "/repo/README.md"
    denied = {"type": "system", "subtype": "permission_denied", "message": "outside"}
    asked = {
        "type": "tool_use",
        "name": "Read",
        "id": "t1",
        "input": {"file_path": "/repo/a/../README.md"},
    }
    answer = {
        "type": "tool_result",
        "tool_use_id": "t1",
        "is_error": True,
        "content": "x blocks reads outside y",
    }
    records = [
        _said(),
        denied,
        {"message": {"content": [asked]}},
        {"message": {"content": [answer]}},
    ]
    assert agent_run._read_refused(records, path)
    answer["content"] = "File does not exist."
    assert not agent_run._read_refused(records, path)
    assert not agent_run._read_refused([denied], path)
    assert judging.code_listing([denied]) == [] and not tables.looked_at_recorder([denied])


def test_finished_and_timed_out_attempts_count():
    assert agent_run.check_transcript([_said(), _result()], 0, False)["result"] == "done"
    assert agent_run.check_transcript([_said()], None, True) == {}


def test_a_file_that_holds_the_token_is_removed(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_text("xx fake-token-123456789 xx")
    (tmp_path / "b.txt").write_text("fine")
    removed = agent_run.remove_files_with("fake-token-123456789", str(tmp_path))
    assert removed == [os.path.join("sub", "a.txt")]
    assert [p.name for p in tmp_path.rglob("*.txt")] == ["b.txt"]


def test_names_and_links_that_hold_the_token_are_removed_and_masked(tmp_path):
    token = "fake-token-123456789"
    (tmp_path / f"file-{token}.txt").write_text("fine")
    (tmp_path / f"dir-{token}").mkdir()
    (tmp_path / f"dir-{token}" / "a.txt").write_text("fine")
    (tmp_path / "link").symlink_to(f"/nowhere/{token}")
    (tmp_path / "kept").symlink_to("/nowhere/else")
    removed = agent_run.remove_files_with(token, str(tmp_path))
    assert sorted(removed) == ["dir-<token>", "file-<token>.txt", "link"]
    assert [p.name for p in tmp_path.iterdir()] == ["kept"]


def test_nothing_is_copied_before_the_token_is_gone(tmp_path, monkeypatch):
    token = "fake-token-123456789"
    base = tmp_path / "base"
    (base / "work").mkdir(parents=True)
    (base / "work" / "REPORT.md").write_text("report")
    (base / "work" / "a.txt").write_text(token)
    (base / "outside.txt").write_text(token)  # removed, but it is never saved
    (base / "transcript.jsonl").write_text(token)
    (base / "stderr.txt").write_text("")

    def stopped(source, target):
        left = [p for p in tmp_path.rglob("*") if p.is_file()]
        assert str(source).endswith("saved.part") and len(left) >= 3
        assert not any(token in p.read_text() for p in left)
        raise KeyboardInterrupt  # not even a cleanup handler runs for this one

    with monkeypatch.context() as patch:
        patch.setattr(agent_run.os, "replace", stopped)
        with pytest.raises(KeyboardInterrupt):
            agent_run.save_attempt(str(base), str(tmp_path / "saved"), token)
    (base / "work" / "a.txt").write_text(token)
    (base / "transcript.jsonl").write_text("")
    leaked = agent_run.save_attempt(str(base), str(tmp_path / "again"), token)
    assert leaked == [os.path.join("work", "a.txt")]
    assert [p.name for p in (tmp_path / "again" / "work").iterdir()] == ["REPORT.md"]


def test_a_removed_transcript_is_reported(tmp_path):
    token = "fake-token-123456789"
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "transcript.jsonl").write_text(token)
    (tmp_path / "base" / "stderr.txt").write_text("")
    leaked = agent_run.save_attempt(str(tmp_path / "base"), str(tmp_path / "saved"), token)
    assert leaked == ["transcript.jsonl"]
    assert [p.name for p in (tmp_path / "saved").iterdir()] == ["stderr.txt"]


def test_a_file_that_cannot_be_read_is_removed(tmp_path):
    (tmp_path / "closed.txt").write_text("x")
    (tmp_path / "closed.txt").chmod(0)
    if os.access(tmp_path / "closed.txt", os.R_OK):
        pytest.skip("this user can read every file")
    assert agent_run.remove_files_with("fake-token-123456789", str(tmp_path)) == ["closed.txt"]


def test_a_failed_cleanup_shows_no_token_and_saves_nothing(fake_agent, monkeypatch):
    run, state, root, _ = fake_agent
    token = "fake-token-1234567890123"
    state["fail"] = {1: token}

    remove = os.remove

    def refused(path, *args, **kwargs):
        if token in str(path):
            raise PermissionError(f"cannot delete {path}")
        remove(path, *args, **kwargs)

    monkeypatch.setattr(agent_run.os, "remove", refused)
    assert sum(r.ok for r in run()) == 2
    log = agent_run.read_jsonl(str(root / "pilot-2" / "attempts.jsonl"))
    assert log[0]["outcome"] == "harness error" and "<token>.txt" in log[0]["detail"]
    assert len(list((root / "pilot-2" / "attempts").iterdir())) == 2
    for path in root.rglob("*"):
        assert token not in path.name
        if path.is_file():
            assert token.encode() not in path.read_bytes(), path


def test_token_file_must_be_private(tmp_path):
    path = tmp_path / "token"
    path.write_text("fake-token-1234567890123\n")
    path.chmod(0o644)
    with pytest.raises(agent_run.HarnessFailure):
        agent_run.read_token(str(path))
    path.chmod(0o600)
    assert agent_run.read_token(str(path)) == "fake-token-1234567890123"


def test_the_agent_environment_inherits_nothing_private(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    env = agent_run.clean_env(str(tmp_path), "ab12", "tok", str(tmp_path))
    assert "ANTHROPIC_API_KEY" not in env and "GITHUB_TOKEN" not in env
    assert not any(group in str(env) for group in agent_run.GROUPS)
    assert len(os.path.join(agent_run.RUNTIME, "ab12", "t").encode()) <= 30
    allowed = agent_run.settings(str(tmp_path), str(tmp_path))
    log = str(tmp_path / "log")
    assert log in allowed["sandbox"]["filesystem"]["allowWrite"]
    assert log not in allowed["sandbox"]["filesystem"]["allowRead"]
    assert log in allowed["sandbox"]["filesystem"]["denyRead"]
    assert allowed["sandbox"]["network"] == {"allowedDomains": [], "strictAllowlist": True}


def test_time_limit_ends_the_whole_process_group(tmp_path):
    script = """
    import subprocess, sys, time
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    print(child.pid, flush=True)
    time.sleep(60)
    """
    out, err = tmp_path / "out", tmp_path / "err"
    argv = [sys.executable, "-c", textwrap.dedent(script)]
    code, timed_out = agent_run.run_process(argv, tmp_path, dict(os.environ), "", out, err, 2)
    assert timed_out and code is None
    child = int(out.read_text())
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the child process is still running")


@pytest.fixture
def fake_agent(tmp_path, monkeypatch):
    """An AgentRunner whose agent is a short local script."""
    runtime = tmp_path / "rt"
    runtime.mkdir()
    token = tmp_path / "token"
    token.write_text("fake-token-1234567890123")
    token.chmod(0o600)
    state = {"calls": [], "fail": {}, "frozen": "f1", "python": True, "during": None}
    state["projects"] = 0

    def process(argv, cwd, env, prompt, out, err, timeout, on_start=None):
        state["calls"].append(prompt)
        on_start()
        base = os.path.dirname(cwd)
        text = state["fail"].get(len(state["calls"]), "")
        Path(cwd, "REPORT.md").write_text("report " + text)
        spilled = Path(env["CLAUDE_CONFIG_DIR"], "projects", "p", "tool-results")
        spilled.mkdir(parents=True)
        (spilled / "long.txt").write_text("long output")
        Path(base, "t", "draft.py").write_text("x = 1")
        if text.startswith("fake-token"):
            Path(cwd, f"{text}.txt").write_text("named after it")
        os.mkfifo(os.path.join(base, "t", "pipe"))
        if state["python"]:
            Path(base, "log", "events.jsonl").write_text('{"event": "process", "process": "p"}\n')
        lines = [_said(), _result(total_cost_usd=1.0)]
        if text == "limit":
            lines = [_result(is_error=True, result="You've hit your usage limit")]
        Path(out).write_text("\n".join(json.dumps(line) for line in lines))
        Path(err).write_text("")
        if state["during"]:
            state["during"](base)
        return 0, False

    def turn_on(work, runtime):
        assert os.listdir(os.path.join(os.path.dirname(work), "log")) == []
        state["projects"] += 1

    monkeypatch.setattr(agent_run, "run_process", process)
    monkeypatch.setattr(agent_run, "turn_on_project", turn_on)
    monkeypatch.setattr(agent_run, "frozen_hash", lambda: state["frozen"])
    data = tmp_path / "harness"
    (data / "data").mkdir(parents=True)
    (data / "data" / "state_panel.csv").write_text("a\n1\n")
    (data / "prompts").mkdir()
    for path in (_EVAL / "prompts").iterdir():
        (data / "prompts" / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(agent_run, "HARNESS", str(data))
    monkeypatch.setattr(agent_run.AgentRunner, "cli_version", lambda self: agent_run.CLI_VERSION)

    def run(name="pilot-2", blocks=1, parallel=1):
        root = str(tmp_path / "runs")
        runner = agent_run.AgentRunner(os.path.join(root, name), str(runtime), str(token))
        return _run_eval().run_set(
            name, runner, root, progress=None, blocks=blocks, parallel=parallel
        )

    return run, state, tmp_path / "runs", runtime


def test_resume_reruns_only_what_is_missing_or_changed(fake_agent):
    run, state, root, runtime = fake_agent
    assert all(r.ok for r in run())
    assert len(state["calls"]) == 3 and list(runtime.iterdir()) == []
    assert state["projects"] == 2
    run()
    assert len(state["calls"]) == 3
    state["frozen"] = "f2"
    run()
    assert len(state["calls"]) == 6
    runs, missing = _run_eval().load_runs("pilot-2", str(root))
    assert len(runs) == 3 and not missing
    assert {r["group"] for r in runs.values()} == set(agent_run.GROUPS)


def test_everything_the_agent_made_is_saved(fake_agent):
    run, state, root, _ = fake_agent
    run()
    for attempt in (root / "pilot-2" / "attempts").iterdir():
        assert (attempt / "t" / "draft.py").exists() and not (attempt / "t" / "pipe").exists()
        saved = attempt / "home" / ".claude" / "projects" / "p" / "tool-results" / "long.txt"
        assert saved.read_text() == "long output"


def test_evidence_is_kept_when_copying_fails(fake_agent, monkeypatch):
    run, state, root, runtime = fake_agent

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(agent_run.shutil, "copytree", broken)
    assert not any(r.ok for r in run())
    log = agent_run.read_jsonl(str(root / "pilot-2" / "attempts.jsonl"))
    assert [a["outcome"] for a in log] == ["harness error"] * 3
    assert all(Path(a["kept"], "work", "REPORT.md").exists() for a in log)
    assert list((root / "pilot-2" / "attempts").iterdir()) == []


def test_an_agent_that_never_starts_python_is_a_result(fake_agent):
    run, state, root, _ = fake_agent
    state["python"] = False
    assert all(r.ok for r in run())
    runs, _ = _run_eval().load_runs("pilot-2", str(root))
    got = [metrics.measure_run(r) for r in runs.values()]
    assert all(g["no_python"] and g["coverage"] is None for g in got)


def test_links_made_by_the_agent_are_not_followed(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("x")
    work = tmp_path / "work"
    work.mkdir()
    (work / "REPORT.md").symlink_to(secret)
    assert agent_run.read_agent_file(str(work), "REPORT.md") is None
    assert agent_run.read_agent_file(str(work), "results.json") is None
    (work / "events.jsonl").symlink_to(secret)
    secret.write_text('{"a": 1}')
    assert agent_run.read_jsonl(str(work / "events.jsonl")) == []
    for name in ("transcript.jsonl", "stderr.txt"):
        (tmp_path / name).write_text("")
    (tmp_path / "outside").mkdir()
    (tmp_path / "t").symlink_to(tmp_path / "outside")
    agent_run.save_attempt(str(tmp_path), str(tmp_path / "saved"), "no-such-token")
    assert sorted(p.name for p in (tmp_path / "saved").iterdir()) == [
        "stderr.txt",
        "transcript.jsonl",
        "work",
    ]


def test_launch_order_is_fixed_and_balanced():
    orders = _run_eval().launch_order(20)
    assert orders == _run_eval().launch_order(20)
    for start in (0, 6, 12):
        assert len(set(orders[start : start + 6])) == 6
    for group in agent_run.GROUPS:
        firsts = sum(order[0] == group for order in orders)
        assert 6 <= firsts <= 8


@pytest.fixture
def timed_agent(fake_agent, monkeypatch):
    """``fake_agent`` with slow, uneven set-up; notes when each agent starts and ends."""
    run, state, root, _ = fake_agent
    seen, current = [], threading.local()
    process, make = agent_run.run_process, agent_run.new_session

    def new_session(mode, runtime):
        if _drawn(6).index(current.name) % 4 == 0 and current.name != state.get("broken"):
            time.sleep(0.15)  # the first of every four takes longest
        if current.name == state.get("broken"):
            raise OSError("no folder")
        return make(mode, runtime)

    def timed(argv, cwd, env, prompt, out, err, timeout, on_start=None):
        name = current.name
        seen.append(("start", name))
        got = process(argv, cwd, env, prompt, out, err, timeout, on_start)
        time.sleep(0.1)
        seen.append(("end", name))
        return got

    review = agent_run.AgentRunner.review

    def named(self, case, config, repeat):
        current.name = f"{case.id}.{config.id}"
        return review(self, case, config, repeat)

    monkeypatch.setattr(agent_run, "new_session", new_session)
    monkeypatch.setattr(agent_run, "run_process", timed)
    monkeypatch.setattr(agent_run.AgentRunner, "review", named)
    return run, state, root, seen


def _drawn(blocks):
    orders = _run_eval().launch_order(blocks)
    return [f"block-{n:02d}.{g}" for n, order in enumerate(orders, 1) for g in order]


def _starts(seen):
    return [name for what, name in seen if what == "start"]


@pytest.mark.parametrize("parallel", [1, 4])
def test_agents_start_in_the_drawn_order(timed_agent, parallel):
    run, _, _, seen = timed_agent
    assert all(r.ok for r in run(blocks=4, parallel=parallel))
    assert _starts(seen) == _drawn(4)
    running = most = 0
    for what, _ in seen:
        running += 1 if what == "start" else -1
        most = max(most, running)
    assert most == parallel  # waiting for a start is not waiting for an end


@pytest.mark.parametrize("broken", [0, 1])  # 1: while the first run is still being set up
def test_a_run_that_never_starts_its_agent_holds_up_no_other(timed_agent, broken):
    run, state, _, seen = timed_agent
    state["broken"] = _drawn(3)[broken]
    results = run(blocks=3, parallel=4)
    assert [f"{r.case_id}.{r.config_id}" for r in results if not r.ok] == [state["broken"]]
    assert _starts(seen) == [name for name in _drawn(3) if name != state["broken"]]


def test_a_resumed_set_with_gaps_starts_in_the_drawn_order(timed_agent):
    run, _, root, seen = timed_agent
    run(blocks=3, parallel=4)
    gaps = [_drawn(3)[n] for n in (1, 4, 5, 8)]
    for path in (root / "pilot-2" / "results").iterdir():
        if path.name.rsplit(".r0.", 1)[0] in gaps:
            path.unlink()
    seen.clear()
    assert len(run(blocks=3, parallel=4)) == 9
    assert _starts(seen) == gaps


def test_the_start_order_is_the_order_of_the_pool_past_99_blocks(tmp_path):
    class Runner(agent_run.AgentRunner):
        def __init__(self):
            self._turns, self.seen, self.lock = {}, [], threading.Lock()

        def cli_version(self):
            return agent_run.CLI_VERSION

        def experiment_tag(self, config):
            return "x"

        def _review(self, name, config):
            assert self._turns[name][0].wait(5), f"{name} waits for a run that is not at work"
            with self.lock:
                self.seen.append(name)
            raise agent_run.HarnessFailure("claude failed")

    runner = Runner()
    results = _run_eval().run_set("main-2", runner, str(tmp_path), progress=None, blocks=101)
    assert {r.infra_error for r in results} == {"HarnessFailure: claude failed"}
    assert runner.seen == sorted(runner.seen, key=lambda name: name.split(".")[0])


def test_the_start_of_a_process_is_reported_while_it_runs(tmp_path):
    out, seen = tmp_path / "out", []
    argv = [sys.executable, "-c", "import sys; print(sys.stdin.read())"]
    agent_run.run_process(
        argv, tmp_path, dict(os.environ), "hi", out, tmp_path / "err", 20, lambda: seen.append(1)
    )
    assert seen == [1] and out.read_text() == "hi\n"


@pytest.mark.parametrize(
    "place, lost",
    [
        ("home", [os.path.join("home", ".claude", "projects")]),
        (os.path.join("home", ".claude"), [os.path.join("home", ".claude", "projects")]),
        ("work", ["work"]),
        ("transcript.jsonl", ["transcript.jsonl"]),
    ],
)
def test_a_link_in_place_of_a_saved_folder_fails_the_run(fake_agent, tmp_path, place, lost):
    run, state, root, _ = fake_agent
    away = tmp_path / "away"

    def swap(base):
        if len(state["calls"]) == 1:
            os.rename(os.path.join(base, place), away)
            os.symlink(away, os.path.join(base, place))

    state["during"] = swap
    results = run()
    assert sorted(r.ok for r in results) == [False, True, True]
    first = agent_run.read_jsonl(str(root / "pilot-2" / "attempts.jsonl"))[0]
    assert first["outcome"] == "linked folder" and first["detail"].endswith(", ".join(lost))
    saved = root / "pilot-2" / "attempts" / first["folder"]
    names = {"work", "log", "t", "home", "transcript.jsonl", "stderr.txt"}
    assert {p.name for p in saved.iterdir()} == names - {lost[0].split(os.sep)[0]}
    assert away.exists() and not any(p.is_symlink() for p in saved.iterdir())
    state["during"] = None
    assert all(r.ok for r in run())  # it is run again


@pytest.mark.parametrize("name", agent_run.SCORED)
def test_a_link_in_place_of_a_scored_file_fails_the_run(fake_agent, tmp_path, name):
    run, state, root, _ = fake_agent

    def swap(base):
        os.makedirs(os.path.join(base, "log"), exist_ok=True)
        os.symlink("elsewhere.md", os.path.join(base, "work", "other.md"))  # this one is fine
        if len(state["calls"]) == 1:
            path = Path(base, name)
            path.unlink(missing_ok=True)
            path.symlink_to(tmp_path / "away")

    state["during"] = swap
    assert sorted(r.ok for r in run()) == [False, True, True]
    first = agent_run.read_jsonl(str(root / "pilot-2" / "attempts.jsonl"))[0]
    assert first["outcome"] == "linked folder" and first["detail"].endswith(": " + name)
    state["during"] = None
    assert all(r.ok for r in run())  # it is run again


def test_a_linked_folder_that_names_the_token_is_reported_as_the_token(fake_agent, tmp_path):
    run, state, root, _ = fake_agent
    token = "fake-token-1234567890123"

    def swap(base):
        if len(state["calls"]) == 1:
            os.rename(os.path.join(base, "work"), tmp_path / token)
            os.symlink(tmp_path / token, os.path.join(base, "work"))

    state["during"] = swap
    assert sum(r.ok for r in run()) == 2
    first = agent_run.read_jsonl(str(root / "pilot-2" / "attempts.jsonl"))[0]
    assert (first["outcome"], first["detail"]) == ("token in output", "token in output: work")
    assert "report" not in json.dumps(first)


@pytest.mark.parametrize("swapped", [False, True])
def test_preflight_checks_for_linked_folders(fake_agent, tmp_path, monkeypatch, swapped):
    _, state, _, runtime = fake_agent

    def swap(base):
        os.rename(os.path.join(base, "home"), os.path.join(base, "h"))
        os.symlink("h", os.path.join(base, "home"))

    state["during"] = swap if swapped else None
    process = agent_run.run_process
    monkeypatch.setattr(agent_run, "run_process", lambda *a: process(*a, on_start=lambda: None))
    monkeypatch.setattr(agent_run, "SHARED_TMP", str(tmp_path))  # CI also runs on Linux
    checks = agent_run.preflight(str(tmp_path / "out"), str(runtime), str(tmp_path / "token"))
    found = [passed for check, passed, _ in checks if "is a link" in check]
    assert found == [not swapped] * 3


def test_pilot_runs_never_enter_the_main_set(fake_agent):
    run, state, root, _ = fake_agent
    run("pilot-2")
    run("main-2", blocks=2)
    runs, _ = _run_eval().load_runs("main-2", str(root))
    assert len(runs) == 6 and all("/main-2/" in r["folder"] for r in runs.values())


def test_a_leaked_token_fails_the_run_and_attempts_are_kept(fake_agent):
    run, state, root, _ = fake_agent
    state["fail"] = {1: "fake-token-1234567890123"}
    results = run()
    assert sum(r.ok for r in results) == 2
    run()
    log = agent_run.read_jsonl(str(root / "pilot-2" / "attempts.jsonl"))
    assert [a["outcome"] for a in log] == ["token in output"] + ["finished"] * 3
    assert len(list((root / "pilot-2" / "attempts").iterdir())) == 4
    assert "<token>.txt" in log[0]["detail"]
    for path in root.rglob("*"):
        assert "fake-token-1234567890123" not in path.name
        if path.is_file():
            assert b"fake-token-1234567890123" not in path.read_bytes(), path


def test_a_usage_limit_stops_the_runs_that_follow(fake_agent):
    run, state, root, _ = fake_agent
    state["fail"] = {1: "limit"}
    results = run(blocks=2)
    assert len(state["calls"]) == 1 and not any(r.ok for r in results)
    log = agent_run.read_jsonl(str(root / "pilot-2" / "attempts.jsonl"))
    assert len(log) == 1 and log[0]["outcome"] == "usage limit"


def test_a_second_process_on_the_same_folder_is_refused(tmp_path):
    fcntl = pytest.importorskip("fcntl")
    folder = tmp_path / "pilot-2"
    folder.mkdir()
    with open(folder / "lock", "a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        with pytest.raises(SystemExit):
            _run_eval().run_set("pilot-2", object(), str(tmp_path))


# --------------------------------------------------------------------------- #
# Panel
# --------------------------------------------------------------------------- #


def _qcew(code, rows):
    import io

    level = "51" if code == "10" else "54"
    head = "area_fips,own_code,agglvl_code,disclosure_code,annual_avg_emplvl,annual_avg_estabs_count,avg_annual_pay"
    body = "\n".join(",".join(str(v) for v in row) for row in rows)
    return io.StringIO(f"{head}\n{body.replace('LEVEL', level)}\n")


def test_panel_from_small_files(tmp_path):
    pd = pytest.importorskip("pandas")
    wages = pd.DataFrame(
        {
            "state_fips": ["01", "06"],
            "state": ["Alabama", "California"],
            "state_abbr": ["AL", "CA"],
            "year": [2000, 2000],
            "federal_mw": [5.15, 5.15],
            "effective_mw": [5.15, 5.75],
        }
    )
    rows = [
        ["01000", 5, "LEVEL", "", 10, 2, 100],
        ["06000", 5, "LEVEL", "", 20, 3, 200],
        ["01001", 5, "LEVEL", "", 99, 9, 999],  # county
        ["01000", 1, "LEVEL", "", 99, 9, 999],  # government
        ["72000", 5, "LEVEL", "", 99, 9, 999],  # Puerto Rico
        ["US000", 5, "LEVEL", "", 99, 9, 999],
    ]
    qcew = {(2000, c): panel.read_qcew(_qcew(c, rows), c) for c in panel.INDUSTRIES}
    built = panel.assemble(wages, qcew, years=[2000], n_states=2)
    assert list(built.columns) == panel.COLUMNS
    assert built["emp_food_accom"].tolist() == [10, 20]
    assert built["effective_mw"].tolist() == [5.15, 5.75]
    with pytest.raises(panel.PanelError):
        panel.assemble(wages, qcew, years=[2000], n_states=51)
    rows[0][3] = "N"
    with pytest.raises(panel.PanelError, match="suppressed"):
        panel.read_qcew(_qcew("72", rows), "72")


def test_pins_are_written_once_and_then_enforced(tmp_path):
    path = str(tmp_path / "pins.json")
    assert panel.check_pins({"a": 1}, path) == "pins written"
    assert panel.check_pins({"a": 1}, path).startswith("matches")
    with pytest.raises(panel.PanelError):
        panel.check_pins({"a": 2}, path)


def test_dictionary_names_every_column_and_nothing_about_method():
    text = (_EVAL / "prompts" / "DATA_DICTIONARY.md").read_text(encoding="utf-8")
    assert all(f"`{column}`" in text for column in panel.COLUMNS)
    assert not any(word in text.lower() for word in ("treat", "estimat", "event", "elastic"))


def test_the_recorder_module_is_inert_without_a_session(monkeypatch):
    monkeypatch.delenv("ANALYSIS_SESSION", raising=False)
    assert recorder.start() is None
