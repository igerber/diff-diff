"""The project ledger: recording the user turns on once for a project.

Most tests run real scripts in temporary projects. Tests that only need one
process use the ``project`` fixture, which ends this process's recording after
the test.
"""

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from diff_diff import FitLedger, _ledger_files, fit_ledger

VARIABLE = _ledger_files.VARIABLE
LABEL = _ledger_files.LABEL_VARIABLE
REPO = os.path.dirname(os.path.dirname(os.path.abspath(dd.__file__)))
DID = dict(outcome="outcome", treatment="treated", post="post")

needs_monitoring = pytest.mark.skipif(sys.version_info < (3, 12), reason="needs sys.monitoring")
needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
needs_posix = pytest.mark.skipif(os.name != "posix", reason="POSIX owners and modes")
needs_unprivileged = pytest.mark.skipif(
    not hasattr(os, "getuid") or os.getuid() == 0, reason="root ignores file modes"
)
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

# Takes both tool ids before diff_diff is imported, so every fit is wrapped.
TAKE_TOOL_IDS = """
import sys
if sys.version_info >= (3, 12):
    sys.monitoring.use_tool_id(3, "other")
    sys.monitoring.use_tool_id(4, "other")
"""
HEAD = """
import os, sys, warnings
import numpy as np
import diff_diff as dd
data = dd.generate_did_data(n_units=20, n_periods=4, seed=1)
DID = dict(outcome="outcome", treatment="treated", post="post")
def fit(**settings):
    return dd.DifferenceInDifferences(**settings).fit(data, **DID)
"""


def environment(**extra):
    """The child's environment, without this suite's and this session's settings."""
    drop = {VARIABLE, LABEL, *_ledger_files.SESSION_VARIABLES}
    env = {key: value for key, value in os.environ.items() if key not in drop}
    env["PYTHONPATH"] = REPO
    env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"] = "1"
    env.update({key: str(value) for key, value in extra.items()})
    return env


def write_script(folder, name, body, head=HEAD):
    path = folder / name
    path.write_text(head + textwrap.dedent(body))
    return path


def start(path, cwd=None, python=(), **extra):
    return subprocess.Popen(
        [sys.executable, *python, str(path)],
        cwd=str(cwd if cwd is not None else path.parent),
        env=environment(**extra),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def finish(process, code=0):
    out, err = process.communicate(timeout=300)
    assert process.returncode == code, err[-3000:]
    return subprocess.CompletedProcess(process.args, process.returncode, out, err)


def run(path, cwd=None, python=(), code=0, **extra):
    return finish(start(path, cwd, python, **extra), code)


def git(*args, cwd):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
    )


def files(root):
    return sorted((root / ".diff-diff" / "records").glob("*.jsonl"))


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def link(target, path):
    try:
        os.symlink(str(target), str(path), target_is_directory=os.path.isdir(str(target)))
    except (OSError, NotImplementedError):
        pytest.skip("links cannot be made here")


PRIVATE_BLOCK = "".join(
    f"{line}\n" for line in (_ledger_files.IGNORE_BEGIN, "*", _ledger_files.IGNORE_END)
)
SHARED_BLOCK = "".join(
    f"{line}\n"
    for line in (
        _ledger_files.IGNORE_BEGIN, "/records", "!/.gitignore", "!/config.json",
        _ledger_files.IGNORE_END,
    )
)  # fmt: skip


def set_config(root, **values):
    path = root / ".diff-diff" / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **values}))


@pytest.fixture
def two_period():
    return dd.generate_did_data(n_units=20, n_periods=4, seed=1)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An empty working folder with no variable set and no recording left over."""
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
    """A project that records, in this process too."""
    FitLedger.project_on()
    return folder


@pytest.fixture
def scripts(folder):
    """A project that records, but not in this process."""
    _ledger_files.turn_on()
    return folder


def fit(data, **settings):
    return dd.DifferenceInDifferences(**settings).fit(data, **DID)


# ---------------------------------------------------------------------------
# Off by default
# ---------------------------------------------------------------------------


class TestOffByDefault:
    def test_nothing_is_written_or_said(self, tmp_path):
        body = """
        fit()
        print(dd.fit_ledger._RECORDER, dd.fit_ledger._INSTALL_COUNT)
        """
        audit = """
import sys
written = []
def hook(event, args):
    if event == "open" and ".diff-diff" in str(args[0]):
        written.append(args[0])
sys.addaudithook(hook)
"""
        path = write_script(tmp_path, "a.py", body + "\n        assert not written\n", audit + HEAD)
        done = run(path)
        assert done.stdout.split() == ["None", "0"]
        assert "diff-diff:" not in done.stderr
        assert [p.name for p in tmp_path.iterdir()] == ["a.py"]

    def test_a_process_without_a_fit_leaves_nothing(self, scripts):
        done = run(write_script(scripts, "a.py", ""))
        # The notice comes with a recorded fit, also where ``fit`` is wrapped.
        assert done.stderr == ""
        assert not (scripts / ".diff-diff" / "records").exists()


# ---------------------------------------------------------------------------
# Several processes
# ---------------------------------------------------------------------------


class TestSeveralProcesses:
    def test_scripts(self, scripts):
        for name, count in (("a.py", 6), ("b.py", 4), ("c.py", 1)):
            path = write_script(scripts, name, f"for _ in range({count}): fit()\n")
            done = run(path, CLAUDE_CODE_SESSION_ID="s-1", DIFF_DIFF_LEDGER_LABEL=name[0])
            assert done.stderr.count("diff-diff: recording fits in") == 1
        ledger = FitLedger.from_project()
        table = ledger.to_dataframe()
        assert len(ledger) == len(table) == 11
        assert ledger.verify() is None
        assert table["process"].nunique() == 3
        assert list(table["script"]) == ["a.py"] * 6 + ["b.py"] * 4 + ["c.py"]
        assert set(table["label"]) == {"a", "b", "c"} and set(table["session"]) == {"s-1"}
        text = ledger.summary()
        assert "processes:         3 (0 not closed)" in text
        assert "a.py, b.py, c.py" in text

    @needs_git
    def test_agents_at_once(self, folder):
        git("init", "-q", cwd=folder)
        git("commit", "-q", "--allow-empty", "-m", "x", cwd=folder)
        other = folder.parent / "worktree"
        git("worktree", "add", "-q", str(other), cwd=folder)
        elsewhere = folder.parent / "elsewhere"
        elsewhere.mkdir()
        _ledger_files.turn_on()
        started = []
        for number in range(8):
            place = (folder, other, elsewhere)[min(number % 4, 2)]
            path = write_script(place, f"s{number}.py", "for _ in range(5): fit()\n")
            extra = {VARIABLE: folder} if place is elsewhere else {}
            started.append(start(path, DIFF_DIFF_LEDGER_LABEL=f"agent{number}", **extra))
        for process in started:
            finish(process)
        ledger = FitLedger.from_project()
        assert ledger.verify() is None
        counts = ledger.to_dataframe()["label"].value_counts()
        assert dict(counts) == {f"agent{number}": 5 for number in range(8)}
        assert len(files(folder)) == 8 and not (other / ".diff-diff").exists()

    def test_threads(self, scripts):
        body = """
        import threading
        workers = [threading.Thread(target=lambda: [fit() for _ in range(5)]) for _ in range(6)]
        [w.start() for w in workers]
        [w.join() for w in workers]
        """
        run(write_script(scripts, "a.py", body))
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (30, None)

    @pytest.mark.parametrize("method", ["fork", "spawn", "forkserver"])
    def test_multiprocessing_workers_close_their_file(self, scripts, method):
        import multiprocessing

        if method not in multiprocessing.get_all_start_methods():
            pytest.skip(f"no {method}")
        body = """
        import multiprocessing
        def work(i):
            fit()
        if __name__ == "__main__":
            fit()
            context = multiprocessing.get_context("METHOD")
            workers = [context.Process(target=work, args=(i,)) for i in range(2)]
            [w.start() for w in workers]
            [w.join() for w in workers]
        """.replace("METHOD", method)
        # Started elsewhere: the workers find the project through the script too.
        run(write_script(scripts, "a.py", body), cwd=scripts.parent, python=("-W", "ignore"))
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (3, None)
        assert "processes:         3 (0 not closed)" in ledger.summary()
        assert set(ledger.to_dataframe()["script"]) == {"a.py"}
        parents = {lines(path)[0]["parent"] for path in files(scripts)}
        assert (parents != {None}) == (method == "fork")

    @pytest.mark.parametrize("method", ["spawn", "forkserver"])
    def test_workers_after_a_switch_and_an_opt_out(self, tmp_path, method):
        """Spawned workers follow each project_on() and an opt-out in the
        parent; a forkserver's workers keep the environment it started with (as
        documented)."""
        import multiprocessing

        if method not in multiprocessing.get_all_start_methods():
            pytest.skip(f"no {method}")
        a, b, plain = tmp_path / "a", tmp_path / "b", tmp_path / "plain"
        for folder in (a, b, plain):
            folder.mkdir()
        body = f"""
        import multiprocessing
        def work():
            fit()
        def worker(context):
            process = context.Process(target=work)
            process.start()
            process.join()
            assert process.exitcode == 0, process.exitcode
        if __name__ == "__main__":
            context = multiprocessing.get_context("{method}")
            dd.FitLedger.project_on({str(a)!r})
            worker(context)
            dd.FitLedger.project_on({str(b)!r})
            worker(context)
            os.environ["{VARIABLE}"] = "off"
            worker(context)
        """
        run(write_script(plain, "a.py", body), python=("-W", "ignore"))
        counts = (len(FitLedger.from_project(a)), len(FitLedger.from_project(b)))
        assert counts == ((1, 1) if method == "spawn" else (3, 0))

    @pytest.mark.parametrize("named", ["path", "variable"])
    def test_a_folder_name_that_ends_in_a_space(self, tmp_path, named):
        """Children go to "analysis" plus a trailing space, not to its sibling
        "analysis". A no-break space: Windows drops a trailing ASCII space from
        a folder name, and Python's strip() removes both."""
        spaced, plain = tmp_path / "analysis\u00a0", tmp_path / "analysis"
        for folder in (spaced, plain):
            folder.mkdir()
            _ledger_files.turn_on(folder)
        child = write_script(tmp_path, "child.py", "fit()\n")
        argument = repr(str(spaced)) if named == "path" else ""
        body = f"""
        import subprocess
        before = os.environ.get("{VARIABLE}")
        dd.FitLedger.project_on({argument})
        done = subprocess.run([sys.executable, {str(child)!r}], cwd={str(tmp_path)!r})
        assert done.returncode == 0
        dd.FitLedger.project_off()
        print("restored", os.environ.get("{VARIABLE}") == before)
        """
        extra = {} if named == "path" else {VARIABLE: "analysis\u00a0"}
        done = run(write_script(tmp_path, "a.py", body), python=("-W", "ignore"), **extra)
        assert done.stdout.split() == ["restored", "True"]
        assert (len(FitLedger.from_project(spaced)), len(FitLedger.from_project(plain))) == (1, 0)

    @pytest.mark.parametrize("variable", [None, "full", "relative", "off"])
    @pytest.mark.parametrize("parent_in", ["a", "elsewhere"])
    def test_a_child_started_in_another_project(self, tmp_path, parent_in, variable):
        """After project_on() without a path, a child started in project B
        records to B when the parent found A from its working directory, and to
        A when it found A through the folder of its script (the variable)."""
        a, b, elsewhere = tmp_path / "a", tmp_path / "b", tmp_path / "elsewhere"
        for folder in (a, b, elsewhere):
            folder.mkdir()
        _ledger_files.turn_on(a)
        _ledger_files.turn_on(b)
        child = write_script(b, "child.py", "fit()\n")
        body = f"""
        import subprocess
        dd.FitLedger.project_on()
        done = subprocess.run([sys.executable, {str(child)!r}], cwd={str(b)!r})
        assert done.returncode == 0
        """
        parent = write_script(a, "parent.py", body)
        cwd = a if parent_in == "a" else elsewhere
        value = {None: None, "full": str(a), "relative": os.path.relpath(a, cwd), "off": "off"}
        extra = {} if variable is None else {VARIABLE: value[variable]}
        run(parent, cwd=cwd, python=("-W", "ignore"), **extra)
        counts = (len(FitLedger.from_project(a)), len(FitLedger.from_project(b)))
        if variable == "off":
            assert counts == (0, 0)
        elif variable is None and parent_in == "a":
            assert counts == (0, 1)
        else:
            assert counts == (1, 0)

    @needs_fork
    def test_fork_while_another_thread_holds_a_lock(self, scripts):
        body = """
        import threading
        from diff_diff import fit_ledger
        first = fit()
        held, done = threading.Event(), threading.Event()
        def hold():
            with fit_ledger._MON_LOCK, fit_ledger._RECORDER._lock:
                held.set()
                done.wait()
        thread = threading.Thread(target=hold)
        thread.start()
        held.wait()
        child = os.fork()
        if child == 0:
            fit()
            fit_ledger._RECORDER.close()
            os._exit(0)
        _, status = os.waitpid(child, 0)
        done.set()
        thread.join()
        assert status == 0
        """
        run(write_script(scripts, "a.py", body), python=("-W", "ignore"))
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (2, None)

    @needs_fork
    @pytest.mark.parametrize("head", ["", TAKE_TOOL_IDS], ids=["default", "wrapper"])
    @pytest.mark.parametrize("child_off", [False, True], ids=["records", "off"])
    def test_fork_while_another_thread_writes_to_stderr(self, scripts, head, child_off):
        """The fork hook writes nothing: a child that records to another project
        than its parent gives the notice with its first recorded fit, and none
        when it turned recording off before."""
        other = scripts.parent / "other"
        other.mkdir()
        _ledger_files.turn_on(other)
        body = f"""
        import threading, time
        fit()
        os.chdir({str(other)!r})
        real = sys.stderr
        class Locked:
            lock = threading.Lock()
            def write(self, text):
                with self.lock:
                    real.write(text)
            def flush(self):
                pass
        sys.stderr = Locked()
        held, done = threading.Event(), threading.Event()
        def hold():
            with Locked.lock:
                held.set()
                done.wait()
        thread = threading.Thread(target=hold)
        thread.start()
        held.wait()
        child = os.fork()
        if child == 0:
            sys.stderr = real
            if {child_off!r}:
                os.environ["{VARIABLE}"] = "off"
            fit()
            dd.fit_ledger._RECORDER.close()
            os._exit(0)
        for _ in range(300):
            finished, status = os.waitpid(child, os.WNOHANG)
            if finished:
                break
            time.sleep(0.1)
        else:
            os.kill(child, 9)
        done.set()
        thread.join()
        sys.stderr = real
        assert finished and status == 0
        """
        done = run(write_script(scripts, "a.py", body, head=head + HEAD), python=("-W", "ignore"))
        assert len(FitLedger.from_project(scripts)) == 1
        assert len(FitLedger.from_project(other)) == (not child_off)
        assert (f"recording fits in {other} " in done.stderr) == (not child_off)

    @needs_fork
    @pytest.mark.parametrize("named", ["absent", "off"])
    def test_a_worker_says_why_it_records_nothing(self, tmp_path, named):
        """As a new process would: a parent with nothing to record names a
        folder in the variable, then forks; the worker's first fit says why it
        records nothing there."""
        plain, target = tmp_path / "plain", tmp_path / "target"
        plain.mkdir()
        target.mkdir()
        if named == "off":
            _ledger_files.turn_on(target)
            _ledger_files.turn_off(target)
        body = f"""
        os.environ["{VARIABLE}"] = {str(target)!r}
        child = os.fork()
        if child == 0:
            fit()
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        """
        done = run(write_script(plain, "a.py", body), python=("-W", "ignore"))
        assert done.stderr.count("where recording is not on") == 1
        assert not (plain / ".diff-diff").exists()

    @needs_fork
    @pytest.mark.parametrize("child_off", [False, True], ids=["child_on", "child_off"])
    @pytest.mark.parametrize("head", ["", TAKE_TOOL_IDS], ids=["default", "wrapper"])
    def test_fork_while_stderr_waits_on_a_full_pipe(self, scripts, head, child_off):
        """Python's own stderr, its lock held at the fork by a thread whose
        write waits on a full pipe: the child still fits, and its notice reaches
        the pipe once the pipe is read."""
        other = scripts.parent / "other"
        other.mkdir()
        _ledger_files.turn_on(other)
        body = f"""
        import select, threading, time
        fit()
        os.chdir({str(other)!r})
        r, w = os.pipe()
        saved = os.dup(2)
        os.dup2(w, 2)
        writer = threading.Thread(target=lambda: (sys.stderr.write("x" * 300000), sys.stderr.flush()))
        writer.start()
        time.sleep(0.5)
        child = os.fork()
        if child == 0:
            if {child_off!r}:
                os.environ["{VARIABLE}"] = "off"
            fit()
            if dd.fit_ledger._RECORDER is not None:
                dd.fit_ledger._RECORDER.close()
            os._exit(0)
        data, stop = [], threading.Event()
        def drain():
            while not stop.is_set():
                if select.select([r], [], [], 0.1)[0]:
                    data.append(os.read(r, 65536))
        drainer = threading.Thread(target=drain)
        drainer.start()
        for _ in range(300):
            finished, status = os.waitpid(child, os.WNOHANG)
            if finished:
                break
            time.sleep(0.1)
        else:
            os.kill(child, 9)
        writer.join(20)
        time.sleep(0.3)
        stop.set()
        drainer.join()
        os.dup2(saved, 2)
        print("finished", bool(finished) and status == 0)
        print("notice", b"recording fits in" in b"".join(data))
        """
        done = run(write_script(scripts, "a.py", body, head=head + HEAD), python=("-W", "ignore"))
        assert done.stdout.split() == ["finished", "True", "notice", str(not child_off)]
        assert len(FitLedger.from_project(other)) == (not child_off)

    @needs_fork
    @pytest.mark.parametrize("head", ["", TAKE_TOOL_IDS], ids=["default", "wrapper"])
    def test_fork_inside_a_running_fit(self, scripts, head):
        """The child's later fits are its own, also in a context copied from a
        fit that runs in another thread of the parent."""
        body = """
        import contextvars, threading
        copied, release = [], threading.Event()
        class Slow(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                copied.append(contextvars.copy_context())
                ready.set()
                release.wait()
                return super().fit(data, **kwargs)
        class Forks(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                self.child = os.fork()
                return super().fit(data, **kwargs)
        ready = threading.Event()
        thread = threading.Thread(target=lambda: Slow().fit(data, **DID))
        thread.start()
        ready.wait()
        estimator = Forks()
        estimator.fit(data, **DID)
        if estimator.child == 0:
            fit()
            copied[0].run(fit)
            dd.fit_ledger._RECORDER.close()
            os._exit(0)
        _, status = os.waitpid(estimator.child, 0)
        release.set()
        thread.join()
        assert status == 0
        """
        run(write_script(scripts, "a.py", body, head + HEAD), python=("-W", "ignore"))
        ledger = FitLedger.from_project()
        assert ledger.verify() is None
        names = {}
        for entry in ledger.entries:
            names.setdefault(entry["run"], []).append(entry["class_name"])
        assert sorted(map(sorted, names.values())) == [
            ["DifferenceInDifferences", "DifferenceInDifferences", "Forks"],
            ["Forks", "Slow"],
        ]

    @needs_fork
    @pytest.mark.parametrize("head", ["", TAKE_TOOL_IDS], ids=["default", "wrapper"])
    def test_a_fit_running_at_the_fork_counts_in_the_child(self, scripts, head):
        """With a limit of one, the child records the fit it inherited and
        counts its own next fit as over the limit."""
        config = scripts / ".diff-diff" / "config.json"
        setting = json.loads(config.read_text())
        config.write_text(json.dumps({**setting, "max_entries_per_process": 1}))
        body = """
        class Forks(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                self.child = os.fork()
                return super().fit(data, **kwargs)
        estimator = Forks()
        estimator.fit(data, **DID)
        if estimator.child == 0:
            fit()
            dd.fit_ledger._RECORDER.close()
            os._exit(0)
        _, status = os.waitpid(estimator.child, 0)
        assert status == 0
        """
        run(write_script(scripts, "a.py", body, head + HEAD), python=("-W", "ignore"))
        ledger = FitLedger.from_project()
        assert ledger.verify() is None
        assert [entry["class_name"] for entry in ledger.entries] == ["Forks", "Forks"]
        ends = [
            line
            for run in ledger.to_dict()["runs"]
            for line in run["lines"]
            if line["line"] == "end"
        ]
        assert sorted(end["n_over_limit"] for end in ends) == [0, 1]

    @needs_fork
    @pytest.mark.parametrize("head", ["", TAKE_TOOL_IDS], ids=["default", "wrapper"])
    def test_a_fork_by_the_notice_counts_in_the_child(self, scripts, head):
        """A sys.stderr that forks while the notice is written: the fit that
        printed it counts in the child too (limit one)."""
        config = scripts / ".diff-diff" / "config.json"
        setting = json.loads(config.read_text())
        config.write_text(json.dumps({**setting, "max_entries_per_process": 1}))
        body = """
        # Each notice forks, twice: in the parent, and in the child as its
        # slot for the inherited fit prints the child's notice.
        top, children = os.getpid(), []
        class Handler:
            def write(self, text):
                if "recording fits" in text and len(children) < 2:
                    children.append(os.fork())
            def flush(self):
                pass
        sys.stderr = Handler()
        fit()
        for child in children:
            if child:
                _, status = os.waitpid(child, 0)
                assert status == 0
        if os.getpid() != top:
            fit()
            dd.fit_ledger._RECORDER.close()
            os._exit(0)
        """
        run(write_script(scripts, "a.py", body, head + HEAD), python=("-W", "ignore"))
        ledger = FitLedger.from_project()
        assert ledger.verify() is None
        runs = ledger.to_dict()["runs"]
        assert len(runs) == 3
        for record in runs:
            assert sum(line["line"] == "entry" for line in record["lines"]) == 1
        ends = [
            line
            for run in ledger.to_dict()["runs"]
            for line in run["lines"]
            if line["line"] == "end"
        ]
        assert sorted(end["n_over_limit"] for end in ends) == [0, 1, 1]

    @needs_fork
    def test_a_child_refers_to_its_parents_result(self, scripts):
        body = """
        class Uses(dd.DifferenceInDifferences):
            def fit(self, data, results):
                return None
        result = fit()
        child = os.fork()
        if child == 0:
            Uses().fit(data, result)
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        """
        run(write_script(scripts, "a.py", body), python=("-W", "ignore"))
        parent, child = FitLedger.from_project().entries
        assert child["arguments"]["results"] == {"$from_entry": 0, "run": parent["run"]}
        assert child["run"] != parent["run"]

    @pytest.mark.parametrize("ending", ["os._exit(3)", "os.kill(os.getpid(), 9)"])
    def test_a_killed_process_is_not_closed(self, scripts, ending):
        if os.name != "posix" and "kill" in ending:
            pytest.skip("POSIX signals")
        path = write_script(scripts, "a.py", f"fit()\n{ending}\n")
        run(path, code=3 if "_exit" in ending else -9)
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (1, None)
        assert "1 (1 not closed)" in ledger.summary()


# ---------------------------------------------------------------------------
# Finding the project, on and off
# ---------------------------------------------------------------------------


class TestOnAndOff:
    @pytest.mark.parametrize("value", ["off", "OFF", "0", "false", "No"])
    def test_variable_off(self, scripts, value):
        done = run(write_script(scripts, "a.py", "fit()"), **{VARIABLE: value})
        assert done.stderr == "" and files(scripts) == []

    @needs_fork
    def test_variable_turned_off_for_forked_workers(self, scripts):
        body = f"""
        fit()
        os.environ["{VARIABLE}"] = "off"
        child = os.fork()
        if child == 0:
            fit()
            assert dd.fit_ledger._RECORDER is None
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        fit()
        del os.environ["{VARIABLE}"]
        fit()
        """
        run(write_script(scripts, "a.py", body), python=("-W", "ignore"))
        assert (len(FitLedger.from_project()), len(files(scripts))) == (2, 1)

    @needs_fork
    @pytest.mark.parametrize("on", [True, False])
    def test_variable_names_another_project_for_forked_workers(self, scripts, on):
        other = scripts.parent / "other"
        other.mkdir()
        _ledger_files.turn_on(other)
        if not on:
            _ledger_files.turn_off(other)
        body = f"""
        fit()
        os.environ["{VARIABLE}"] = {str(other)!r}
        child = os.fork()
        if child == 0:
            fit()
            if dd.fit_ledger._RECORDER is not None:
                dd.fit_ledger._RECORDER.close()
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        fit()
        """
        done = run(write_script(scripts, "a.py", body), python=("-W", "ignore"))
        assert len(FitLedger.from_project(other)) == on
        assert ("where recording is not on" in done.stderr) == (not on)
        ledger = FitLedger.from_project(scripts)
        assert (len(ledger), ledger.verify()) == (2, None)

    @needs_fork
    @pytest.mark.parametrize("clear", ["del", "empty"])
    @pytest.mark.parametrize("here", [True, False])
    def test_variable_removed_for_forked_workers(self, scripts, clear, here):
        """A worker forked after the variable is removed chooses its project as
        a new process would: the one it runs in, not the one named before."""
        other = scripts.parent / "other"
        other.mkdir()
        _ledger_files.turn_on(other)
        if not here:
            _ledger_files.turn_off(scripts)
        remove = (
            f'del os.environ["{VARIABLE}"]' if clear == "del" else f'os.environ["{VARIABLE}"] = ""'
        )
        body = f"""
        dd.FitLedger.project_on({str(other)!r})
        {remove}
        child = os.fork()
        if child == 0:
            fit()
            if dd.fit_ledger._RECORDER is not None:
                dd.fit_ledger._RECORDER.close()
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        fit()
        """
        run(write_script(scripts, "a.py", body), python=("-W", "ignore"))
        assert len(FitLedger.from_project(other)) == 1
        assert len(FitLedger.from_project(scripts)) == here

    @needs_fork
    @pytest.mark.parametrize("case", ["cleared, another turned off", "restored", "off cleared"])
    def test_forked_workers_choose_as_a_new_process(self, scripts, case):
        """Whatever changed since the import, a forked worker records where a
        process started at the fork would."""
        other, restored = scripts.parent / "other", scripts.parent / "restored"
        for path in (other, restored):
            path.mkdir()
            _ledger_files.turn_on(path)
        steps = {
            "cleared, another turned off": f"""
        dd.FitLedger.project_on({str(other)!r})
        del os.environ["{VARIABLE}"]
        dd.FitLedger.project_off({str(restored)!r})
        """,
            "restored": f"""
        dd.FitLedger.project_on({str(other)!r})
        dd.FitLedger.project_off({str(other)!r})
        """,
            "off cleared": f"""
        del os.environ["{VARIABLE}"]
        """,
        }[case]
        body = steps + """
        child = os.fork()
        if child == 0:
            fit()
            if dd.fit_ledger._RECORDER is not None:
                dd.fit_ledger._RECORDER.close()
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        """
        extra = {
            "cleared, another turned off": {},
            "restored": {VARIABLE: str(restored)},
            "off cleared": {VARIABLE: "off"},
        }[case]
        run(write_script(scripts, "a.py", body), python=("-W", "ignore"), **extra)
        expected = {"restored": restored}.get(case, scripts)
        for path in (scripts, other, restored):
            assert len(FitLedger.from_project(path)) == (path == expected), path

    @needs_fork
    def test_variable_set_during_a_fit_that_forks(self, scripts):
        other = scripts.parent / "other"
        other.mkdir()
        _ledger_files.turn_on(other)
        body = f"""
        class Forks(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                os.environ["{VARIABLE}"] = {str(other)!r}
                self.child = os.fork()
                return super().fit(data, **kwargs)
        estimator = Forks()
        estimator.fit(data, **DID)
        if estimator.child == 0:
            fit()
            dd.fit_ledger._RECORDER.close()
            os._exit(0)
        assert os.waitpid(estimator.child, 0)[1] == 0
        """
        run(write_script(scripts, "a.py", body), python=("-W", "ignore"))
        assert list(FitLedger.from_project(scripts).to_dataframe()["class_name"]) == ["Forks"]
        ledger = FitLedger.from_project(other)
        names = list(ledger.to_dataframe()["class_name"])
        assert (names, ledger.verify()) == (["DifferenceInDifferences"], None)

    @needs_fork
    @pytest.mark.parametrize("head", ["", TAKE_TOOL_IDS], ids=["default", "wrapper"])
    def test_a_fit_that_changes_project_and_forks(self, scripts, head):
        roots = []
        for name in ("b", "c"):
            (scripts.parent / name).mkdir()
            roots.append(scripts.parent / name)
            _ledger_files.turn_on(roots[-1])
        body = f"""
        class Forks(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                dd.FitLedger.project_on({str(roots[0])!r})
                os.environ["{VARIABLE}"] = {str(roots[1])!r}
                self.child = os.fork()
                return super().fit(data, **kwargs)
        estimator = Forks()
        estimator.fit(data, **DID)
        if estimator.child == 0:
            fit()
            sys.exit()  # runs the exit handlers, also those of the parent
        assert os.waitpid(estimator.child, 0)[1] == 0
        fit()
        """
        run(write_script(scripts, "a.py", body, head + HEAD), python=("-W", "ignore"))
        for root, names in zip((scripts, *roots), (["Forks"], ["D"], ["D"])):
            ledger = FitLedger.from_project(root)
            assert ledger.verify() is None
            assert [e["class_name"][: len(n)] for e, n in zip(ledger.entries, names)] == names
            assert len(ledger) == 1 and "0 not closed" in ledger.summary()

    @needs_fork
    def test_variable_set_where_the_parent_does_not_record(self, scripts):
        absent = scripts.parent / "absent"
        body = f"""
        def worker():
            child = os.fork()
            if child == 0:
                fit()
                if dd.fit_ledger._RECORDER is not None:
                    dd.fit_ledger._RECORDER.close()
                os._exit(0)
            assert os.waitpid(child, 0)[1] == 0
        worker()
        os.environ["{VARIABLE}"] = {str(scripts)!r}
        worker()
        fit()
        """
        path = write_script(scripts.parent, "a.py", body)
        done = run(path, python=("-W", "ignore"), **{VARIABLE: absent})
        assert done.stderr.count("where recording is not on") == 1
        ledger = FitLedger.from_project(scripts)
        assert (len(ledger), ledger.verify()) == (1, None)

    @needs_fork
    def test_variable_turned_off_during_a_fit_that_forks(self, scripts):
        body = f"""
        class Forks(dd.DifferenceInDifferences):
            def fit(self, data, **kwargs):
                os.environ["{VARIABLE}"] = "off"
                self.child = os.fork()
                if self.child:
                    del os.environ["{VARIABLE}"]
                return super().fit(data, **kwargs)
        estimator = Forks()
        estimator.fit(data, **DID)
        if estimator.child == 0:
            fit()
            assert dd.fit_ledger._RECORDER is None
            os._exit(0)
        assert os.waitpid(estimator.child, 0)[1] == 0
        """
        run(write_script(scripts, "a.py", body), python=("-W", "ignore"))
        assert (len(FitLedger.from_project()), len(files(scripts))) == (1, 1)

    def test_empty_variable_is_unset(self, scripts):
        run(write_script(scripts, "a.py", "fit()"), **{VARIABLE: ""})
        assert len(files(scripts)) == 1

    @pytest.mark.parametrize("suffix", ["", "/.diff-diff"])
    def test_variable_names_the_project(self, scripts, suffix):
        path = write_script(scripts.parent, "a.py", "fit()")
        run(path, **{VARIABLE: f"{scripts}{suffix}"})
        (row,) = FitLedger.from_project().to_dataframe().to_dict("records")
        assert row["script"] == "a.py"

    def test_variable_names_a_folder_that_does_not_record(self, scripts):
        other = scripts.parent / "other"
        other.mkdir()
        done = run(write_script(scripts, "a.py", "fit()"), **{VARIABLE: other})
        assert done.stderr.count("\n") == 1
        assert f"names {other}, where recording is not on" in done.stderr
        assert files(scripts) == [] and list(other.iterdir()) == []

    def test_a_relative_variable_is_resolved_at_import(self, scripts):
        path = write_script(scripts.parent, "a.py", "os.chdir('/')\nfit()\n")
        run(path, **{VARIABLE: "project"})
        assert len(files(scripts)) == 1

    def test_script_started_from_another_folder(self, scripts):
        sub = scripts / "sub"
        sub.mkdir()
        run(write_script(sub, "a.py", "fit()"), cwd=scripts.parent)
        assert list(FitLedger.from_project().to_dataframe()["script"]) == ["sub/a.py"]

    def test_off_and_on_reach_a_running_process(self, project, two_period):
        fit(two_period)
        _ledger_files.turn_off()
        fit(two_period)
        _ledger_files.turn_on()
        fit(two_period)
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (2, None)

    def test_the_limit_goes_on_after_a_return_to_the_project(self, project, two_period):
        config = project / ".diff-diff" / "config.json"
        config.write_text(
            json.dumps({**json.loads(config.read_text()), "max_entries_per_process": 1})
        )
        other = project.parent / "other"
        other.mkdir()
        fit(two_period)
        FitLedger.project_on(other)
        fit(two_period)
        FitLedger.project_on(project)
        fit(two_period)
        fit_ledger._stop_project()
        ledger = FitLedger.from_project(project)
        assert (len(ledger), ledger.verify()) == (1, None)
        text = ledger.summary()
        assert "processes:         1 (0 not closed)" in text and "1 over the limit" in text
        assert len(FitLedger.from_project(other)) == 1

    def test_fits_past_the_limit_are_counted_after_a_return(self, project, two_period):
        set_config(project, max_entries_per_process=1)
        other = project.parent / "other"
        other.mkdir()
        fit(two_period)
        fit(two_period)  # past the limit, before the move
        FitLedger.project_on(other)
        FitLedger.project_on(project)
        fit(two_period)
        fit(two_period)
        assert "at least 2 over the limit" in FitLedger.from_project(project).summary()
        FitLedger.project_off(project)
        fit_ledger._stop_project()
        ledger = FitLedger.from_project(project)
        assert (len(ledger), ledger.verify()) == (1, None)
        assert "  not recorded:      3 over the limit" in ledger.summary()

    @needs_fork
    def test_the_last_of_two_overlapping_calls_wins(self, scripts):
        """While project_on(A) gives its notice, project_on(B) completes in
        another thread: this process and its workers both record to B."""
        a, b = scripts.parent / "a", scripts.parent / "b"
        a.mkdir()
        b.mkdir()
        body = f"""
        import threading
        writing, go = threading.Event(), threading.Event()
        real = sys.stderr
        class Handler:
            def write(self, text):
                if {str(a)!r} in text:
                    writing.set()
                    assert go.wait(20)
                real.write(text)
            def flush(self):
                pass
        fit()
        sys.stderr = Handler()
        first = threading.Thread(target=dd.FitLedger.project_on, args=({str(a)!r},))
        first.start()
        assert writing.wait(20)
        dd.FitLedger.project_on({str(b)!r})
        go.set()
        first.join()
        sys.stderr = real
        print("variable", os.environ["{VARIABLE}"])
        fit()
        child = os.fork()
        if child == 0:
            fit()
            dd.fit_ledger._RECORDER.close()
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        """
        head = TAKE_TOOL_IDS + HEAD
        done = run(write_script(scripts, "a.py", body, head), python=("-W", "ignore"))
        assert os.path.realpath(done.stdout.split()[1]) == os.path.realpath(b)
        assert len(FitLedger.from_project(a)) == 0
        assert len(FitLedger.from_project(b)) == 2

    @needs_fork
    def test_project_off_and_project_on_in_two_threads(self, scripts):
        """project_off(A) in one thread cannot undo, for the workers, a
        project_on(B) made in another meanwhile (the working folder here has a
        project of its own)."""
        a, b = scripts.parent / "a", scripts.parent / "b"
        a.mkdir()
        b.mkdir()
        body = f"""
        import threading
        dd.FitLedger.project_on({str(b)!r})
        dd.FitLedger.project_on({str(a)!r})
        inside, go = threading.Event(), threading.Event()
        real = dd._ledger_files.children_unfollow
        def paused(*args, **kwargs):
            # Check and change happen under the lock a switch takes.
            print("locked", dd.fit_ledger._PROJECT_LOCK.locked())
            inside.set()
            assert go.wait(20)
            real(*args, **kwargs)
        dd._ledger_files.children_unfollow = paused
        off = threading.Thread(target=dd.FitLedger.project_off, args=({str(a)!r},))
        off.start()
        assert inside.wait(20)
        on = threading.Thread(target=dd.FitLedger.project_on, args=({str(b)!r},))
        on.start()
        go.set()
        off.join(20)
        on.join(20)
        child = os.fork()
        if child == 0:
            fit()
            dd.fit_ledger._RECORDER.close()
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        fit()
        """
        done = run(
            write_script(scripts, "a.py", body, TAKE_TOOL_IDS + HEAD), python=("-W", "ignore")
        )
        assert done.stdout.split() == ["locked", "True"]
        assert len(FitLedger.from_project(b)) == 2
        assert len(FitLedger.from_project(scripts)) == 0

    def test_the_notice_can_wait_for_another_thread(self, scripts):
        other = scripts.parent / "other"
        other.mkdir()
        body = f"""
        lock, held, writing = threading.Lock(), threading.Event(), threading.Event()
        class Handler:
            def write(self, text):
                writing.set()
                assert held.wait(20)
                print("notice", lock.acquire(timeout=20))
                lock.release()
            def flush(self):
                pass
        def second():
            assert writing.wait(20)
            with lock:
                held.set()
                try:
                    dd.FitLedger.project_on({str(other)!r})
                except RuntimeError as error:
                    print("second", "notice" in str(error))
        dd.fit_ledger._stop_project()
        thread = threading.Thread(target=second)
        thread.start()
        stderr, sys.stderr = sys.stderr, Handler()
        dd.FitLedger.project_on()
        sys.stderr = stderr
        thread.join()
        print("variable", os.environ.get("{VARIABLE}"))
        fit()
        """
        head = TAKE_TOOL_IDS + "import threading\n" + HEAD
        done = run(write_script(scripts, "a.py", body, head), python=("-W", "ignore"))
        assert done.stdout.split("\n")[:3] == ["second True", "notice True", "variable None"]
        assert len(FitLedger.from_project(scripts)) == 1
        # The refused call changed nothing: no setting there, no variable for children.
        assert not (other / ".diff-diff").exists()

    @pytest.mark.parametrize("existing", [False, True])
    def test_a_refused_call_from_the_notice_changes_nothing(self, scripts, existing):
        """project_on() called by the stderr that shows the notice is refused,
        and the setting it would have saved is put back as it was."""
        other = scripts.parent / "other"
        other.mkdir()
        if existing:
            _ledger_files.turn_on(other)
            _ledger_files.turn_off(other)
        before = sorted(p.name for p in other.rglob("*"))
        files = [other / ".diff-diff" / name for name in (".gitignore", "config.json")]
        config = files[1].read_text() if existing else None
        if existing:
            for path in files:
                path.chmod(0o600)
            modes = [path.stat().st_mode for path in files]  # 0o666 on Windows
        body = f"""
        class Handler:
            def write(self, text):
                try:
                    dd.FitLedger.project_on({str(other)!r}, shared=False)
                except RuntimeError:
                    print("refused")
            def flush(self):
                pass
        dd.fit_ledger._stop_project()
        stderr, sys.stderr = sys.stderr, Handler()
        dd.FitLedger.project_on()
        fit()
        sys.stderr = stderr
        print("variable", os.environ.get("{VARIABLE}"))
        """
        head = TAKE_TOOL_IDS + HEAD
        done = run(write_script(scripts, "a.py", body, head), python=("-W", "ignore"))
        assert done.stdout.split("\n")[:2] == ["refused", "variable None"]
        assert len(FitLedger.from_project(scripts)) == 1
        assert sorted(p.name for p in other.rglob("*")) == before
        if existing:
            assert (other / ".diff-diff" / "config.json").read_text() == config
            assert [path.stat().st_mode for path in files] == modes

    @pytest.mark.parametrize("own_stderr", [True, False])
    def test_why_nothing_is_recorded_is_said_at_import(self, tmp_path, own_stderr):
        """A line about a project that does not record comes at import, also on
        a sys.stderr of the user's own (as in Jupyter): no fit would bring it."""
        off = tmp_path / "off"
        off.mkdir()
        _ledger_files.turn_on(off)
        _ledger_files.turn_off(off)
        body = f"""
        import atexit, sys
        lines, imported = [], False
        class Handler:
            def write(self, text):
                lines.append((imported, "not recorded" in text))
            def flush(self):
                pass
        atexit.register(lambda: print(lines))
        if {own_stderr!r}:
            sys.stderr = Handler()
        import diff_diff
        imported = True
        sys.stderr.write("imported\\n")
        """
        done = run(write_script(tmp_path, "a.py", body, head=""), **{VARIABLE: str(off)})
        if own_stderr:
            assert done.stdout.strip() == "[(False, True), (True, False)]"
        else:
            assert done.stderr.index("not recorded") < done.stderr.index("imported")

    def test_a_setting_that_failed_to_read_is_read_again(
        self, project, two_period, monkeypatch, capsys
    ):
        """A read that fails (here once) is tried again at the next fit, though
        the file did not change; the problem is said once."""
        real, calls = _ledger_files.read_setting, []

        def once(target):
            calls.append(target)
            if len(calls) <= 2:
                try:
                    raise PermissionError("busy")
                except PermissionError as exc:
                    raise _ledger_files.LedgerFolderError(
                        f"{target.config} cannot be read (PermissionError)"
                    ) from exc
            return real(target)

        monkeypatch.setattr(_ledger_files, "read_setting", once)
        fit_ledger._RECORDER._cached = (None, None)
        fit(two_period)
        fit(two_period)
        fit(two_period)
        fit_ledger._stop_project()
        assert len(FitLedger.from_project(project)) == 1
        assert capsys.readouterr().err.count("cannot be read") == 1

    def test_a_setting_that_cannot_be_checked_is_said(
        self, project, two_period, monkeypatch, capsys
    ):
        """A failure other than a removed folder does not pass in silence: it is
        said once while it lasts, and the fits run."""
        config, real = str(project / ".diff-diff" / "config.json"), os.stat
        failing = [True]

        def checked(path, *args, **kwargs):
            if failing[0] and os.fspath(path) == config:
                raise PermissionError("denied")
            return real(path, *args, **kwargs)

        fit(two_period)
        monkeypatch.setattr(_ledger_files.os, "stat", checked)
        assert fit(two_period).att == fit(two_period).att
        failing[0] = False
        fit(two_period)
        fit_ledger._stop_project()
        err = capsys.readouterr().err
        assert err.count("cannot be checked (PermissionError)") == 1
        assert len(FitLedger.from_project(project)) == 2

    def test_a_removed_folder_is_not_created_again(self, project, two_period):
        fit(two_period)
        shutil.rmtree(project / ".diff-diff")
        fit(two_period)
        fit_ledger._stop_project()
        assert list(project.iterdir()) == []

    def test_project_on_while_the_variable_is_off(self, folder, monkeypatch, capsys, two_period):
        monkeypatch.setenv(VARIABLE, "off")
        assert FitLedger.project_on() == str(folder)
        fit(two_period)
        assert "not in this process" in capsys.readouterr().err
        assert files(folder) == [] and os.environ[VARIABLE] == "off"
        assert len(FitLedger.from_project()) == 0

    def test_no_project(self, folder):
        for call in (FitLedger.from_project, FitLedger.project_off):
            with pytest.raises(FileNotFoundError, match="project_on"):
                call()
        with pytest.raises(FileNotFoundError, match="does not exist"):
            FitLedger.project_on(folder / "absent")
        with pytest.raises(TypeError, match="shared"):
            FitLedger.project_on(shared="yes")
        assert list(folder.iterdir()) == []

    @pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
    def test_rewritten_settings_keep_their_mode(self, folder):
        previous = os.umask(0o022)
        try:
            FitLedger.project_on()
            settings = [folder / ".diff-diff" / name for name in ("config.json", ".gitignore")]
            for path in settings:
                path.chmod(0o600)
            FitLedger.project_off()
            FitLedger.project_on(shared=True)
        finally:
            os.umask(previous)
        assert [path.stat().st_mode & 0o777 for path in settings] == [0o600, 0o600]
        assert "records" in settings[1].read_text()  # rewritten as shared

    def test_other_settings_are_kept(self, project):
        set_config(project, max_entries_per_process=7, note="ours")
        FitLedger.project_off()
        FitLedger.project_on()
        config = json.loads((project / ".diff-diff" / "config.json").read_text())
        expected = {"schema": 1, "recording": True, "max_entries_per_process": 7, "note": "ours"}
        assert config == expected

    def test_moving_to_another_project(self, project, two_period, monkeypatch):
        first = fit(two_period)
        other = project.parent / "other"
        other.mkdir()
        monkeypatch.setenv(VARIABLE, str(project))
        assert FitLedger.project_on(other) == str(other)
        assert os.environ[VARIABLE] == str(other)
        fit(two_period)
        assert lines(files(project)[0])[-1]["line"] == "end"
        assert fit_ledger._RECORDER.links.get(first) is None
        assert (len(FitLedger.from_project(project)), len(FitLedger.from_project(other))) == (1, 1)
        FitLedger.project_off(other)
        assert os.environ[VARIABLE] == str(project)

    def test_children_follow_an_explicit_path(self, folder):
        other = folder.parent / "other"
        other.mkdir()
        body = f"""
        import multiprocessing, subprocess
        def work():
            fit()
        if __name__ == "__main__":
            dd.FitLedger.project_on({str(other)!r})
            fit()
            worker = multiprocessing.get_context("spawn").Process(target=work)
            worker.start()
            worker.join()
            subprocess.run([sys.executable, "child.py"], check=True)
            dd.FitLedger.project_off({str(other)!r})
            assert "{VARIABLE}" not in os.environ
        """
        write_script(folder, "child.py", "fit()")
        run(write_script(folder, "a.py", body))
        ledger = FitLedger.from_project(other)
        assert (len(ledger), ledger.verify()) == (3, None)
        assert not (folder / ".diff-diff").exists()

    def test_children_elsewhere_follow_a_named_project(self, scripts):
        elsewhere = scripts.parent / "elsewhere"
        elsewhere.mkdir()
        child = write_script(elsewhere, "child.py", "fit()")
        body = f"""
        import subprocess
        dd.FitLedger.project_on({str(scripts)!r})
        subprocess.run([sys.executable, {str(child)!r}], cwd={str(elsewhere)!r}, check=True)
        dd.FitLedger.project_off()
        assert "{VARIABLE}" not in os.environ
        """
        run(write_script(scripts, "a.py", body))
        assert list(FitLedger.from_project().to_dataframe()["script"]) == ["child.py"]


@needs_git
class TestGit:
    @pytest.fixture
    def main(self, folder):
        git("init", "-q", cwd=folder)
        (folder / "sub").mkdir()
        (folder / "sub" / "x").write_text("x")
        git("add", "-A", cwd=folder)
        git("commit", "-q", "-m", "x", cwd=folder)
        return folder

    @staticmethod
    def worktree(main):
        path = main.parent / "worktree"
        git("worktree", "add", "-q", str(path), cwd=main)
        return path

    @staticmethod
    def status(root):
        done = subprocess.run(
            ["git", "status", "--porcelain", "-uall"], cwd=str(root), capture_output=True, text=True
        )
        return done.stdout.split()

    def test_created_at_the_root_of_the_checkout(self, main, monkeypatch):
        monkeypatch.chdir(main / "sub")
        assert _ledger_files.turn_on().root == str(main)
        assert _ledger_files.find().root == str(main)

    def test_a_worktree_uses_the_main_checkout(self, main, monkeypatch):
        tree = self.worktree(main)
        monkeypatch.chdir(tree / "sub")
        assert _ledger_files.turn_on().root == str(main)
        assert _ledger_files.find().root == str(main)
        assert self.status(tree) == []

    def test_a_project_in_a_subfolder(self, main, monkeypatch):
        tree = self.worktree(main)
        _ledger_files.turn_on(main / "sub")
        monkeypatch.chdir(tree / "sub")
        assert _ledger_files.find().root == str(main / "sub")
        monkeypatch.chdir(tree)
        assert _ledger_files.find() is None

    def test_a_shared_setting_has_one_state(self, main, monkeypatch):
        _ledger_files.turn_on(shared=True)
        assert self.status(main) == [
            "??", ".diff-diff/.gitignore", "??", ".diff-diff/config.json"
        ]  # fmt: skip
        git("add", "-A", cwd=main)
        git("commit", "-q", "-m", "ledger", cwd=main)
        tree = self.worktree(main)
        _ledger_files.turn_off()
        path = write_script(tree, "a.py", "fit()")
        assert run(path).stderr == ""
        assert _ledger_files.read_setting(_ledger_files.Project(str(tree), "")).recording
        monkeypatch.chdir(tree)
        assert _ledger_files.turn_on().root == str(main)
        run(path)
        assert len(files(main)) == 1 and not (tree / ".diff-diff" / "records").exists()
        assert "records" not in " ".join(self.status(main))

    def test_shared(self, main):
        ignore = main / ".diff-diff" / ".gitignore"
        _ledger_files.turn_on()
        assert self.status(main) == []
        for shared, rules in (
            (True, SHARED_BLOCK),
            (None, SHARED_BLOCK),
            (False, PRIVATE_BLOCK),
            (None, PRIVATE_BLOCK),
        ):
            _ledger_files.turn_on(shared=shared)
            assert ignore.read_text() == rules

    def test_a_new_project_is_private_next_to_an_old_ignore_file(self, main):
        _ledger_files.turn_on(shared=True)
        (main / ".diff-diff" / "config.json").unlink()
        _ledger_files.turn_on()
        assert self.status(main) == []

    def test_lines_of_the_user_in_the_ignore_file_are_kept(self, main):
        ignore = main / ".diff-diff" / ".gitignore"
        ignore.parent.mkdir()
        ignore.write_bytes(b"# caf\xe9\n!config.json\nnotes.txt")
        own = b"# caf\xe9\n!config.json\nnotes.txt\n"
        _ledger_files.turn_on()
        assert ignore.read_bytes() == own + PRIVATE_BLOCK.encode()
        assert self.status(main) == []
        _ledger_files.turn_on(shared=True)
        assert ignore.read_bytes() == own + SHARED_BLOCK.encode()
        _ledger_files.turn_on(shared=False)
        assert ignore.read_bytes() == own + PRIVATE_BLOCK.encode()

    def test_an_incomplete_block_keeps_the_lines_after_it(self, main):
        ignore = main / ".diff-diff" / ".gitignore"
        ignore.parent.mkdir()
        ignore.write_text(f"mine\n{_ledger_files.IGNORE_BEGIN}\n*\nalso mine\n")
        _ledger_files.turn_on(shared=True)
        assert ignore.read_text() == "mine\n*\nalso mine\n" + SHARED_BLOCK
        _ledger_files.turn_on(shared=False)
        assert ignore.read_text() == "mine\n*\nalso mine\n" + PRIVATE_BLOCK

    def test_an_incomplete_block_before_a_complete_one(self, main):
        ignore = main / ".diff-diff" / ".gitignore"
        ignore.parent.mkdir()
        ignore.write_text(f"{_ledger_files.IGNORE_BEGIN}\nnotes/\n" + PRIVATE_BLOCK)
        (main / ".diff-diff" / "notes").mkdir()
        (main / ".diff-diff" / "notes" / "config.json").write_text("private")
        _ledger_files.turn_on(shared=True)
        assert ignore.read_text() == "notes/\n" + SHARED_BLOCK
        assert ".diff-diff/notes/config.json" not in self.status(main)

    def test_the_users_lines_are_kept_byte_for_byte(self, main):
        ignore = main / ".diff-diff" / ".gitignore"
        ignore.parent.mkdir()
        own = "notes\r\nodd\u2028name\r\nlast"
        ignore.write_bytes(own.encode())
        _ledger_files.turn_on(shared=True)
        assert ignore.read_bytes() == (own + "\n" + SHARED_BLOCK).encode()
        _ledger_files.turn_on(shared=False)
        assert ignore.read_bytes() == (own + "\n" + PRIVATE_BLOCK).encode()

    def test_a_wildcard_of_the_user_is_kept(self, main, two_period, monkeypatch):
        """A "*" and an exception of the user's own stay as written: private,
        nothing in the folder goes to git; shared, only the setting and the
        ignore file do."""
        ignore = main / ".diff-diff" / ".gitignore"
        ignore.parent.mkdir()
        ignore.write_text("*\n!README.md\n")
        (main / ".diff-diff" / "notes.txt").write_text("private")
        (main / ".diff-diff" / "notes").mkdir()
        (main / ".diff-diff" / "notes" / "config.json").write_text("private")
        (main / ".diff-diff" / "notes" / ".gitignore").write_text("")
        (main / ".diff-diff" / "README.md").write_text("ours")
        _ledger_files.turn_on()
        assert ignore.read_text() == "*\n!README.md\n" + PRIVATE_BLOCK
        assert self.status(main) == []
        _ledger_files.turn_on(shared=True)
        monkeypatch.chdir(main)
        FitLedger.project_on()
        fit(two_period)
        fit_ledger._stop_project()
        assert len(files(main)) == 1
        assert ignore.read_text() == "*\n!README.md\n" + SHARED_BLOCK
        # The user's own exception holds again; their notes and the records do not.
        assert self.status(main) == [
            "??", ".diff-diff/.gitignore", "??", ".diff-diff/README.md",
            "??", ".diff-diff/config.json",
        ]  # fmt: skip

    def test_submodule_and_bare_repository(self, main, monkeypatch):
        outer = main.parent / "outer"
        outer.mkdir()
        git("init", "-q", cwd=outer)
        git("-c", "protocol.file.allow=always", "submodule", "add", "-q", str(main), "m", cwd=outer)
        monkeypatch.chdir(outer / "m" / "sub")
        assert _ledger_files.turn_on().root == str(outer / "m")
        bare, tree = main.parent / "bare.git", main.parent / "tree"
        git("clone", "-q", "--bare", str(main), str(bare), cwd=main)
        git("worktree", "add", "-q", str(tree), cwd=bare)
        monkeypatch.chdir(tree / "sub")
        assert _ledger_files.turn_on().root == str(tree)


# ---------------------------------------------------------------------------
# Containment
# ---------------------------------------------------------------------------


class TestContainment:
    def test_a_project_under_a_linked_parent(self, scripts):
        alias = scripts.parent / "alias"
        link(scripts, alias)
        run(write_script(scripts, "a.py", "fit()"), cwd=alias)
        run(write_script(scripts, "b.py", "fit()"), cwd="/", **{VARIABLE: alias})
        assert len(FitLedger.from_project(alias)) == 2

    @pytest.mark.parametrize("name", [".", "records", ".gitignore", "config.json"])
    def test_links_are_refused(self, scripts, name):
        inside = scripts / ".diff-diff" if name == "." else scripts / ".diff-diff" / name
        target = scripts.parent / "target"
        if name == "records":
            target.mkdir()
        else:
            shutil.move(str(inside), str(target))
        link(target, inside)
        before = {p: p.read_bytes() for p in scripts.parent.rglob("*") if p.is_file()}
        done = run(write_script(scripts.parent, "a.py", "fit()"), cwd=scripts)
        assert done.stderr.count("\n") == 1 and "is a link" in done.stderr
        for call in (FitLedger.project_on, FitLedger.project_off, FitLedger.from_project):
            with pytest.raises(OSError, match="is a link"):
                call()
        (scripts.parent / "a.py").unlink()
        assert before == {p: p.read_bytes() for p in scripts.parent.rglob("*") if p.is_file()}

    @pytest.mark.parametrize("name", [".", "records"])
    def test_junctions_are_refused(self, scripts, name, monkeypatch):
        inside = scripts / ".diff-diff" if name == "." else scripts / ".diff-diff" / name
        target = scripts.parent / "target"
        if os.name == "nt":
            import _winapi

            if name == ".":
                shutil.move(str(inside), str(target))
            else:
                target.mkdir()
            _winapi.CreateJunction(str(target), str(inside))
            before = sorted(target.rglob("*"))
            run(write_script(scripts, "a.py", "fit()"))
            assert sorted(target.rglob("*")) == before
        else:
            real = os.lstat

            class Junction:
                st_mode = 0o40777
                st_reparse_tag = 0xA0000003
                st_uid = os.getuid()

            monkeypatch.setattr(
                os, "lstat", lambda path, **k: Junction if path == str(inside) else real(path, **k)
            )
        with pytest.raises(OSError, match="is a link"):
            FitLedger.project_on()

    @pytest.mark.parametrize(
        "text",
        ["", "[]", "{}", '{"schema": 2, "recording": true}', '{"schema": 1, "recording": "yes"}',
         '{"schema": 1, "recording": true, "max_entries_per_process": 0}'],
    )  # fmt: skip
    def test_malformed_setting(self, scripts, text):
        config = scripts / ".diff-diff" / "config.json"
        config.write_text(text)
        done = run(write_script(scripts, "a.py", "fit()"))
        assert done.stderr.count("\n") == 1 and "fits are not recorded" in done.stderr
        with pytest.raises(OSError, match="config.json"):
            FitLedger.project_on()
        assert config.read_text() == text and files(scripts) == []

    def test_a_records_folder_replaced_while_running(self, project, two_period):
        fit(two_period)
        records, other = project / ".diff-diff" / "records", project.parent / "other"
        (path,) = files(project)
        other.mkdir()
        (other / path.name).write_text("theirs\n")
        records.rename(project.parent / "moved")
        link(other, records)
        fit(two_period)
        fit_ledger._stop_project()
        assert [p.read_text() for p in other.iterdir()] == ["theirs\n"]

    def test_a_records_folder_moved_away_behind_a_link(self, project, two_period):
        fit(two_period)
        records, moved = project / ".diff-diff" / "records", project.parent / "moved"
        records.rename(moved)
        before = {p: p.read_text() for p in moved.iterdir()}
        link(moved, records)
        fit(two_period)
        fit_ledger._stop_project()
        assert {p: p.read_text() for p in moved.iterdir()} == before

    @needs_git
    def test_records_stay_out_of_git_without_an_ignore_file(self, scripts):
        git("init", "-q", cwd=scripts)
        (scripts / ".diff-diff" / ".gitignore").write_text("other\n")
        run(write_script(scripts, "a.py", "fit()"))
        assert len(files(scripts)) == 1
        assert "records" not in " ".join(TestGit.status(scripts))

    @needs_posix
    def test_a_folder_of_another_user_is_ignored(self, scripts, monkeypatch, capsys):
        user = os.getuid()
        monkeypatch.setattr(os, "getuid", lambda: user + 1)
        monkeypatch.setattr(_ledger_files, "_IGNORED", set())
        assert _ledger_files.find() is None and _ledger_files.find() is None
        error = capsys.readouterr().err
        assert error.count("\n") == 1 and f"{VARIABLE}={scripts}" in error
        monkeypatch.setenv(VARIABLE, str(scripts))
        assert _ledger_files.find().root == str(scripts)

    @needs_posix
    def test_records_are_private_to_the_user(self, project, two_period):
        fit(two_period)
        assert files(project)[0].stat().st_mode & 0o777 == 0o600


# ---------------------------------------------------------------------------
# A ``with`` ledger and the project at once
# ---------------------------------------------------------------------------


@pytest.fixture(params=["wrapper", pytest.param("monitoring", marks=needs_monitoring)])
def mechanism(request, monkeypatch):
    monkeypatch.setattr(fit_ledger, "_PREFER_MONITORING", request.param == "monitoring")
    return request.param


class _WarnsUp3(dd.DifferenceInDifferences):
    def fit(self, *args, **kwargs):
        warnings.warn("frame probe", UserWarning, stacklevel=3)
        return super().fit(*args, **kwargs)


class TestFramesOfAnUnrecordedFit:
    """Where ``fit`` is wrapped, a fit that nothing records runs one frame below
    the wrapper, as the docs say: ``stacklevel=3`` names this file, not
    ``fit_ledger.py``. While it is recorded, or counted past the limit, there
    are two."""

    def probe(self, two_period):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _WarnsUp3().fit(two_period, **DID)
        return [w.filename for w in caught if "frame probe" in str(w.message)]

    @pytest.mark.parametrize("stop", ["project_off", "variable"])
    def test_one_frame(self, stop, folder, two_period, monkeypatch):
        monkeypatch.setattr(fit_ledger, "_PREFER_MONITORING", False)
        FitLedger.project_on()
        assert self.probe(two_period) == [fit_ledger.__file__]  # recorded
        if stop == "project_off":
            FitLedger.project_off()
        else:
            monkeypatch.setenv(VARIABLE, "off")
        assert self.probe(two_period) == [__file__]


class TestBothTargets:
    def test_one_fit_reaches_both(self, mechanism, project, two_period, monkeypatch):
        read = []
        original = fit_ledger._fingerprint
        monkeypatch.setattr(
            fit_ledger, "_fingerprint", lambda frame: read.append(1) or original(frame)
        )
        fit(two_period)
        with FitLedger() as ledger:
            assert len(read) == 1
            fit(two_period)
            assert len(read) == 2  # once per fit, not per target
            with pytest.raises(ValueError):
                dd.DifferenceInDifferences().fit(two_period, outcome="absent", treatment="t")
        stored = FitLedger.from_project()
        assert ledger.verify() is None and stored.verify() is None
        assert (len(ledger), len(stored)) == (2, 3)
        mine, theirs = ledger.entries[0], stored.entries[1]
        assert mine["seq"] == 0 and theirs["seq"] == 1
        for key in ("params", "arguments", "result", "class_name", "status"):
            assert mine[key] == theirs[key]
        assert ledger.entries[1]["error"].startswith("ValueError: ")
        assert stored.entries[2]["error"] == "ValueError"
        fit(two_period)  # closing the last ``with`` does not stop the project
        assert len(FitLedger.from_project()) == 4

    def test_references(self, mechanism, project, two_period):
        before = fit(two_period)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FitLedger() as ledger:
                _Any().fit(two_period, before, results=before)
                inside = fit(two_period)
                _Any().fit(two_period, inside, results=inside)
        stored = FitLedger.from_project().entries
        first = stored[0]["run"]
        for entries, at, expected in (
            (ledger.entries, 2, {"$from_entry": 1}),
            (stored, 1, {"$from_entry": 0, "run": first}),
            (stored, 3, {"$from_entry": 2, "run": first}),
        ):
            arguments = entries[at]["arguments"]
            assert arguments["results"] == expected and arguments["args"] == [expected]
        unknown = ledger.entries[0]["arguments"]["results"]
        assert set(unknown) == {"results", "content_digest"}

    def test_robustness_helpers(self, mechanism, project, two_period):
        staggered = dd.generate_staggered_data(n_units=40, n_periods=8, seed=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = dd.event_study(
                staggered,
                outcome="outcome",
                unit="unit",
                time="period",
                first_treat="first_treat",
                estimator="CallawaySantAnna",
            )
            sensitivity = dd.HonestDiD().sensitivity_analysis(fitted, M_grid=[0.0, 1.0])
            placebos = dd.run_all_placebo_tests(
                two_period,
                outcome="outcome",
                treatment="treated",
                time="period",
                unit="unit",
                pre_periods=[0, 1, "secret"],
                post_periods=[2, 3],
                n_permutations=10,
                seed=1,
            )
        stored = FitLedger.from_project()
        assert stored.verify() is None
        first, second, third = stored.entries
        assert second["source"] == "HonestDiD.sensitivity_analysis"
        assert second["arguments"]["results"] == {"$from_entry": 0, "run": first["run"]}
        frame = stored.to_dataframe()
        assert frame.loc[1, "grid"]["columns"]["ci_lower"] == [
            interval[0] for interval in sensitivity.robust_cis
        ]
        assert third["source"] == "run_all_placebo_tests"
        assert frame.loc[2, "n_rows"] == len(two_period)
        columns = frame.loc[2, "grid"]["columns"]
        assert columns["key"] == list(placebos)
        failed = placebos["fake_timing_secret"]
        assert columns["error_type"][columns["key"].index("fake_timing_secret")] == (
            failed["error_type"]
        )
        (path,) = files(project)
        assert failed["error"] not in path.read_text()
        FitLedger.project_off()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dd.HonestDiD().sensitivity_analysis(fitted, M_grid=[0.0])
        assert len(FitLedger.from_project()) == 3

    def test_a_linked_result_is_not_read_again(self, mechanism, folder, two_period, monkeypatch):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FitLedger() as ledger:
                result = fit(two_period)
                monkeypatch.setattr(fit_ledger, "_results_record", lambda value: 1 / 0)
                _Any().fit(two_period, result)
        assert ledger.entries[1]["arguments"]["args"] == [{"$from_entry": 0}]

    def test_event_study_records_the_callers_arguments_in_both(self, mechanism, project):
        """``event_study`` fits a copy of the data that can hold an added
        column: both targets record the caller's own arguments instead."""
        staggered = dd.generate_staggered_data(n_units=60, n_periods=8, seed=3)
        columns = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FitLedger() as ledger:
                dd.event_study(staggered, **columns, estimator="SunAbraham")
                with pytest.raises(ValueError, match="Unknown estimator"):
                    dd.event_study(staggered, **columns, estimator="nope")
        stored = FitLedger.from_project()
        assert ledger.verify() is None and stored.verify() is None
        assert len(ledger) == len(stored) == 2
        for mine, theirs in zip(ledger.entries, stored.entries):
            assert (theirs["source"], theirs["class_name"]) == ("event_study", mine["class_name"])
            assert mine["arguments"] == theirs["arguments"]
            assert "recorder_error" not in theirs
        ok, failed = stored.entries
        assert (ok["status"], failed["status"]) == ("ok", "error")
        assert ok["arguments"]["estimator"] == "SunAbraham"
        assert ok["arguments"]["data"] == fit_ledger._frame_record(staggered)

    def test_event_study_reads_the_data_only_when_recorded(self, mechanism, project, monkeypatch):
        staggered = dd.generate_staggered_data(n_units=60, n_periods=8, seed=3)
        columns = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
        read = []
        original = fit_ledger._fingerprint
        monkeypatch.setattr(
            fit_ledger, "_fingerprint", lambda frame: read.append(1) or original(frame)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dd.event_study(staggered, **columns, estimator="SunAbraham")
            assert len(read) == 1
            FitLedger.project_off()
            dd.event_study(staggered, **columns, estimator="SunAbraham")
            assert len(read) == 1
            FitLedger.project_on()
            set_config(project, max_entries_per_process=1)
            dd.event_study(staggered, **columns, estimator="SunAbraham")
            assert len(read) == 1  # past the limit
        assert len(FitLedger.from_project()) == 1

    def test_event_study_survives_a_failing_check(self, mechanism, project, monkeypatch):
        staggered = dd.generate_staggered_data(n_units=60, n_periods=8, seed=3)
        columns = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")

        def broken(self):
            raise RecursionError("deep config")

        monkeypatch.setattr(_ledger_files.Recorder, "accepting", broken)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FitLedger() as ledger:
                surface = dd.event_study(staggered, **columns, estimator="SunAbraham")
        assert len(surface.to_dataframe()) > 0
        (entry,) = ledger.entries
        assert entry["arguments"]["estimator"] == "SunAbraham"

    def test_a_locked_fit_that_fails_before_any_fit(self, mechanism, project):
        panel = dd.generate_did_data(n_units=20, n_periods=8, seed=91)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lock = dd.diagnose_design(
                panel[["unit", "period", "outcome"]], "outcome", "unit", "period",
                {"did": dd.DifferenceInDifferences()}, cohort_periods=[5], n_treated=8,
                n_simulations=4, seed=11, progress=False,
            ).lock(progress=False)  # fmt: skip
            with FitLedger() as ledger:
                with pytest.raises(TypeError):
                    lock.fit([{"y": 12345.5, "u": "patient-1"}], first_treat="g")
        # The project holds the diagnosis and the lock as well.
        (mine,), (*steps, theirs) = ledger.entries, FitLedger.from_project().entries
        assert [step["class_name"] for step in steps] == ["DesignDiagnosis", "DesignLock"]
        assert mine["error"].startswith("TypeError: ") and theirs["error"] == "TypeError"
        assert theirs["arguments"]["data"] == ["<not recordable>", "list"]
        assert "patient-1" not in files(project)[0].read_text()
        assert "12345.5" not in json.dumps(mine)


# ---------------------------------------------------------------------------
# Writes that fail
# ---------------------------------------------------------------------------


class TestFailedWrites:
    @pytest.fixture
    def short_once(self, monkeypatch):
        """``cut(n)``: the next ``n`` writes to a record file are cut short."""
        real, left = os.write, [0]

        def write(descriptor, data):
            if left[0] > 0 and data.startswith(b"{"):
                left[0] -= 1
                return real(descriptor, data[:20])
            return real(descriptor, data)

        monkeypatch.setattr(os, "write", write)
        return lambda count: left.__setitem__(0, count)

    def test_a_short_write(self, project, two_period, short_once, capsys):
        fit(two_period)
        short_once(1)
        fit(two_period)
        fit(two_period)
        fit_ledger._stop_project()
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (3, None)
        assert "processes:         1 (0 not closed)" in ledger.summary()
        old, new = sorted(files(project), key=lambda path: len(path.read_text()))
        assert lines(new)[0]["continues"]["run"] == old.stem.rpartition("-")[2]
        assert "could not be written" not in capsys.readouterr().err

    def test_a_failed_close_does_not_record_a_fit_twice(self, project, two_period, monkeypatch):
        fit(two_period)
        real = os.close

        def close(descriptor):
            real(descriptor)
            raise OSError("close")

        with monkeypatch.context() as patch:
            patch.setattr(os, "close", close)
            assert fit_ledger._RECORDER.append({"class_name": "X"}) is not None
        fit(two_period)
        ledger = FitLedger.from_project()
        assert (len(ledger), len(files(project)), ledger.verify()) == (3, 1, None)

    @pytest.mark.parametrize("reached", [True, False])
    def test_close_and_the_check_after_it_fail(self, project, two_period, monkeypatch, reached):
        fit(two_period)
        real_close, real_write = os.close, os.write

        def close(descriptor):
            real_close(descriptor)
            raise OSError("close")

        def unreadable(*args, **kwargs):
            raise OSError("read")

        def write(descriptor, data):
            return real_write(descriptor, data) if reached else len(data)

        with monkeypatch.context() as patch:
            patch.setattr(os, "close", close)
            patch.setattr(os, "write", write)
            patch.setattr(_ledger_files, "open", unreadable, raising=False)
            assert fit_ledger._RECORDER.append({"class_name": "X"}) is not None
        fit(two_period)
        ledger = FitLedger.from_project()
        assert (len(ledger), len(files(project))) == (3 if reached else 2, 1)
        assert (ledger.verify() is None) == reached

    def test_a_file_that_could_not_be_started_is_never_seen(self, project, two_period, monkeypatch):
        other = _ledger_files.Recorder(_ledger_files.find(), {})
        real, calls = os.write, []

        def write(descriptor, data):
            if not calls:
                calls.append(1)
                real(descriptor, data[:20])
                assert other.append({"class_name": "X"}) is not None
                return 20
            return real(descriptor, data)

        monkeypatch.setattr(os, "write", write)
        fit(two_period)
        fit(two_period)
        other.close()
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (3, None)
        records = project / ".diff-diff" / "records"
        assert sorted(p.suffix for p in records.iterdir()) == ["", ".jsonl", ".jsonl"]

    def test_a_file_name_that_is_taken(self, project, two_period, monkeypatch):
        fit(two_period)
        fit_ledger._stop_project()
        FitLedger.project_on()
        (first,) = files(project)
        text, now = first.read_text(), _ledger_files._now()
        taken = first.with_name(f"{now:%Y%m%dT%H%M%S}Z-{'0' * 16}.jsonl")
        first.rename(taken)
        names = iter(["0" * 16, "1" * 16])
        monkeypatch.setattr(_ledger_files.secrets, "token_hex", lambda size: next(names))
        monkeypatch.setattr(_ledger_files, "_now", lambda: now)
        fit(two_period)
        assert taken.read_text() == text
        assert [len(lines(path)) for path in files(project)] == [3, 2]

    def test_an_entry_that_cannot_be_written_is_counted(
        self, project, two_period, short_once, capsys
    ):
        fit(two_period)
        short_once(2)  # the entry, then the start of the new file
        fit(two_period)
        fit_ledger._stop_project()  # the last fit of the process
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (1, None)
        assert "0 over the limit, 1 not written" in ledger.summary()
        assert capsys.readouterr().err.count("could not be written") == 1

    def test_the_last_slot_of_the_limit(self, project, two_period, short_once):
        set_config(project, max_entries_per_process=2)
        fit(two_period)
        short_once(1)
        for _ in range(3):
            fit(two_period)
        fit_ledger._stop_project()
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (2, None)
        assert "2 over the limit, 0 not written" in ledger.summary()

    def test_a_deleted_file_is_named(self, project, two_period):
        fit(two_period)
        (path,) = files(project)
        path.unlink()
        fit(two_period)
        ledger = FitLedger.from_project()
        assert len(ledger) == 1
        missing = f"the file of run {path.stem.rpartition('-')[2]} is missing"
        assert ledger.verify() == missing and missing in ledger.summary()

    @needs_unprivileged
    def test_a_read_only_folder(self, project, two_period, capsys):
        records = project / ".diff-diff" / "records"
        records.mkdir()
        records.chmod(0o500)
        try:
            expected = fit(two_period).att
            assert fit(two_period).att == expected
        finally:
            records.chmod(0o700)
        assert capsys.readouterr().err.count("could not be written") == 1
        fit(two_period)
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (1, None)
        assert "2 not written" in ledger.summary()

    def test_a_cut_off_first_line(self, project, two_period):
        fit(two_period)
        fit_ledger._stop_project()
        (project / ".diff-diff" / "records" / "20200101T000000Z-aa.jsonl").write_text(
            '{"line": "st'
        )
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (1, None)
        assert "empty files:       1" in ledger.summary()


# ---------------------------------------------------------------------------
# Reading, checking, exporting
# ---------------------------------------------------------------------------


@pytest.fixture
def two_runs(folder, two_period):
    """Two closed files; the second has seen the first."""
    for _ in range(2):
        FitLedger.project_on()
        for alpha in (0.05, 0.1, 0.2):
            fit(two_period, alpha=alpha)
        fit_ledger._stop_project()
    return sorted(files(folder), key=lambda path: len(lines(path)[0]["seen"]))


class _NaN(dd.DifferenceInDifferences):
    def fit(self, data, *args, **kwargs):
        result = super().fit(data, **DID)
        result.se = result.t_stat = result.p_value = np.nan
        result.conf_int = (np.nan, np.nan)
        return result


class TestReading:
    def test_tampering(self, two_runs):
        path = two_runs[0]
        good = path.read_text().splitlines()

        def check(changed):
            path.write_text("".join(line + "\n" for line in changed))
            return FitLedger.from_project().verify()

        assert check(good) is None and len(good) == 5
        assert "contents changed" in check([good[0], good[1].replace("0.05", "0.06"), *good[2:]])
        assert "chain broken" in check([good[0], good[2], good[1], *good[3:]])
        assert "chain broken" in check([good[0], *good[2:]])
        assert "chain broken" in check([good[0], good[1], good[4], *good[2:4]])
        assert "not a ledger line" in check([*good[:4], "{]"])
        counts = json.loads(good[4])
        counts["n_entries"] = 2
        assert "contents changed" in check([*good[:4], json.dumps(counts)])
        counts["digest"] = _ledger_files.entry_digest(counts)
        assert "says 2 entries, found 3" in check([*good[:4], json.dumps(counts)])
        repeated = good[1].replace("{", '{"seq": 0, ', 1)
        assert "not a ledger line" in check([good[0], repeated, *good[2:]])
        assert check(good) is None

    def test_a_moved_end_line_with_new_digests(self, two_runs):
        start, first, *rest, end = lines(two_runs[0])
        previous, text = "", ""
        for line in (start, first, {**end, "n_entries": 1}, *rest):
            line["prev_digest"] = previous
            line["digest"] = previous = _ledger_files.entry_digest(line)
            text += json.dumps(line) + "\n"
        two_runs[0].write_text(text)
        assert "out of place" in FitLedger.from_project().verify()

    def test_a_file_another_one_has_seen(self, two_runs):
        older, newer = two_runs
        text = older.read_text()
        name = older.stem.rpartition("-")[2]
        older.write_text("".join(text.splitlines(True)[:3]))
        assert FitLedger.from_project().verify() == (
            f"the file of run {name} is shorter than when it was seen"
        )
        older.unlink()
        assert FitLedger.from_project().verify() == f"the file of run {name} is missing"
        older.write_text(text)
        assert FitLedger.from_project().verify() is None
        # Nothing has seen the newest file: cut short, it reads as not closed.
        newer.write_text("".join(newer.read_text().splitlines(True)[:3]))
        ledger = FitLedger.from_project()
        assert ledger.verify() is None and "2 (1 not closed)" in ledger.summary()

    def test_a_number_that_json_cannot_hold(self, two_runs):
        text = two_runs[0].read_text().splitlines()
        text[1] = text[1].replace('"seq":0', '"seq":1e400')
        two_runs[0].write_text("\n".join(text) + "\n")
        assert "line 2: not a ledger line" in FitLedger.from_project().verify()

    @needs_fork
    def test_a_missing_file_that_an_entry_refers_to(self, scripts):
        body = """
        class Uses(dd.DifferenceInDifferences):
            def fit(self, data, results):
                return None
        result = fit()
        child = os.fork()
        if child == 0:
            Uses().fit(data, result)
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        """
        run(write_script(scripts, "a.py", body), python=("-W", "ignore"))
        (parent,) = [path for path in files(scripts) if lines(path)[0]["parent"] is None]
        (child,) = [path for path in files(scripts) if path != parent]
        text = parent.read_text()
        name = parent.stem.rpartition("-")[2]
        ledger = FitLedger.from_project()
        assert ledger.verify() is None
        unseen = json.loads(ledger.to_json())["runs"]
        for run_record in unseen:
            run_record["lines"][0]["seen"] = []
        alone = [r for r in unseen if r["file"] == child.name]
        assert _ledger_files.missing_files(alone) == [f"the file of run {name} is missing"]
        cut = [
            {**r, "lines": r["lines"][: 1 if r["file"] == parent.name else None]} for r in unseen
        ]
        assert _ledger_files.missing_files(cut) == [
            f"the file of run {name} has no entry 0, which another fit used"
        ]
        parent.unlink()
        assert FitLedger.from_project().verify() == f"the file of run {name} is missing"
        parent.write_text(text)
        assert FitLedger.from_project().verify() is None

    def test_a_setting_that_looks_like_a_reference(self, project, two_period):
        plain = {"from_entry": 0, "run": "cafe20261220beef"}
        tagged = {"$from_entry": 0, "run": "cafe20261220beef"}
        _Any().fit(two_period, covariates=plain, other=tagged)
        ledger = FitLedger.from_project()
        recorded = ledger.entries[0]["arguments"]
        assert recorded["covariates"] == plain
        assert recorded["other"] == {"$$from_entry": 0, "run": "cafe20261220beef"}
        assert ledger.verify() is None

    def test_copies(self, two_runs):
        text = two_runs[1].read_text()
        copy = two_runs[1].with_name("copy.jsonl")
        copy.write_text("".join(text.splitlines(True)[:3]))
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (6, None)
        assert "processes:         2 (0 not closed)" in ledger.summary()
        start, *_ = lines(two_runs[1])
        start["label"] = "other"
        start["digest"] = _ledger_files.entry_digest(start)
        copy.write_text(json.dumps(start) + "\n")
        assert "differ" in FitLedger.from_project().verify()

    def test_a_renamed_copy_that_a_later_process_finds(self, project, two_period):
        fit(two_period)
        fit_ledger._stop_project()
        (first,) = files(project)
        copy = first.with_name("copy.jsonl")
        shutil.copy(str(first), str(copy))
        FitLedger.project_on()
        fit(two_period)
        assert FitLedger.from_project().verify() is None
        copy.unlink()
        assert FitLedger.from_project().verify() is None

    @pytest.mark.parametrize("name", ["00.jsonl", "zz.jsonl"])
    def test_a_shorter_copy_next_to_the_file(self, project, two_period, name):
        fit(two_period)
        (first,) = files(project)
        start, *_ = first.read_text().splitlines(True)
        fit_ledger._RECORDER._abandon()  # as after a failed write
        fit(two_period)
        fit_ledger._stop_project()
        FitLedger.project_on()
        fit(two_period)  # has seen both files
        records = first.parent
        (records / name).write_text(start)
        assert FitLedger.from_project().verify() is None
        (records / name).write_text(first.read_text())
        first.write_text(start)
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (3, None)

    def test_export(self, project, two_period):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit(two_period)
            _NaN().fit(two_period)
            files(project)[0].unlink()  # the next entry goes to a file that continues
            fit(two_period)
            fit_ledger._stop_project()
            FitLedger.project_on()
            _NaN().fit(two_period)
        ledger = FitLedger.from_project()
        loaded = FitLedger.from_json(ledger.to_json())
        assert loaded.verify() == ledger.verify() and "is missing" in loaded.verify()
        assert loaded.summary() == ledger.summary()
        assert loaded.to_dict() == ledger.to_dict() == json.loads(ledger.to_json())
        assert set(ledger.to_dict()) == {"header", "runs"}
        pd.testing.assert_frame_equal(loaded.to_dataframe(), ledger.to_dataframe())
        row = loaded.to_dataframe().iloc[-1]
        inference = ["se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"]
        assert list(row[inference].isna()) == [True] * 5
        payload = json.loads(ledger.to_json())
        payload["runs"].pop()
        assert FitLedger.from_json(json.dumps(payload)).verify() is not None
        with pytest.raises(RuntimeError, match="read-only"):
            loaded.__enter__()
        assert loaded.entry_for(object()) is None
        assert repr(loaded) == "FitLedger(2 entries, read-only)"

    @pytest.mark.parametrize(
        "runs",
        [
            None,
            {},
            [1],
            [{}],
            [{"file": 1, "size": 2, "lines": 3, "cut_off": 4}],
            [{"file": "a", "size": "2", "lines": [1]}, {"file": "a", "size": [], "lines": [1]}],
        ],
    )
    def test_malformed_exports(self, runs):
        header = {"kind": "project", "schema_version": "1.0"}
        text = json.dumps({"header": header, "runs": runs})
        try:
            ledger = FitLedger.from_json(text)
        except ValueError as exc:
            assert "Not a FitLedger export" in str(exc)
        else:
            assert ledger.verify() == "holds a value that is not ledger data"
            assert len(ledger) == 0 and "entries recorded:  0" in ledger.summary()


# ---------------------------------------------------------------------------
# What the files never hold
# ---------------------------------------------------------------------------


class _Any(dd.DifferenceInDifferences):
    def fit(self, data, *args, **kwargs):
        return None


class TestPrivacy:
    def test_nothing_private_in_the_files(self, project, two_period):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = [{"unit": "patient-7", "y": 98765.5}]
            _Any().fit(rows)
            _Any().fit({"unit": ["patient-7"]}, aux=np.array([98765.5]))
            names = pd.Series(pd.Categorical(["patient-7", "b"] * 2))
            _Any().fit(two_period, weights=names, many=[98765.5] * 300)
            _Any().fit(two_period, nested={"w": np.array([98765.5]), "unit": "named-unit"})

            class Forwards(dd.DifferenceInDifferences):
                def fit(self, *args, **kwargs):
                    return None

            @dataclasses.dataclass
            class Panel:
                rows: list

            Forwards().fit(rows, {"unit": ["patient-7"]}, ["patient-7"], Panel(rows), "name")

            class Raises(dd.DifferenceInDifferences):
                def fit(self, data, **kwargs):
                    raise ValueError("unit patient-7 has 98765.5")

            with pytest.raises(ValueError):
                Raises().fit(two_period)
        text = files(project)[0].read_text()
        assert "patient-7" not in text and "98765.5" not in text
        assert "named-unit" in text  # a setting is saved as given
        entries = FitLedger.from_project().entries
        assert len(entries) == 6
        gap = "<not recordable>"
        assert entries[4]["arguments"]["args"] == [
            [gap, "list"],
            [gap, "dict"],
            [gap, "list"],
            [gap, "Panel"],
            "name",
        ]
        assert entries[0]["arguments"]["data"] == ["<not recordable>", "list"]
        assert entries[2]["arguments"]["many"]["long"]["length"] == 300

    def test_custom_weights_of_honest_did(self, project):
        data = dd.generate_staggered_data(n_units=60, n_periods=6, seed=1)
        keys = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = dd.CallawaySantAnna().fit(data, **keys).aggregate("event_study")
            count = len(dd.compute_honest_did(result).post_periods_used)
            weights = np.arange(1.0, count + 1) + 0.123456
            assert "1.123456" in dd.compute_honest_did(result, l_vec=weights).target_label
        text = files(project)[0].read_text()
        assert '"target_label":"Custom l_vec"' in text
        assert "1.123456" not in text

    def test_command_line_user_and_paths(self, scripts):
        path = write_script(scripts.parent, "outside.py", "fit()")
        process = subprocess.run(
            [sys.executable, str(path), "--user-text", "hunter2"],
            cwd=str(scripts), env=environment(), capture_output=True, text=True,
        )  # fmt: skip
        assert process.returncode == 0, process.stderr
        subprocess.run(
            [sys.executable, "-c", HEAD + "fit()  # hunter2"],
            cwd=str(scripts), env=environment(), check=True, capture_output=True,
        )  # fmt: skip
        text = "".join(path.read_text() for path in files(scripts))
        for private in ("hunter2", str(scripts.parent), os.path.expanduser("~")):
            assert private not in text
        assert [lines(p)[0]["script"] for p in files(scripts)].count("outside.py") == 1
        assert set(FitLedger.from_project().to_dataframe()["script"]) == {"outside.py", "-c"}


class TestRecords:
    @pytest.mark.parametrize(
        "value", [list(range(201)), tuple(range(201)), set(range(201)), {str(i): i for i in range(201)},
                  [list(range(70))] * 3]
    )  # fmt: skip
    def test_long_containers(self, value):
        record = fit_ledger._value_record(value)
        assert record["long"]["length"] == len(value)
        assert record["long"]["type"] == type(value).__name__
        shorter = type(value)(list(value.items())[:-1]) if isinstance(value, dict) else None
        if shorter is None:
            shorter = type(value)(list(value)[:-1])
        assert fit_ledger._value_record(shorter) != record

    def test_short_containers_stay(self):
        assert fit_ledger._value_record(list(range(200))) == list(range(200))
        assert fit_ledger._value_record({"a": [1, 2]}) == {"a": [1, 2]}

    def test_a_long_container_with_a_gap_is_a_gap(self):
        value = [object() for _ in range(201)]
        assert fit_ledger._value_record(value) == ["<not recordable>", "list"]

    def test_a_list_that_holds_itself(self):
        value = []
        value.append(value)
        record = fit_ledger._value_record(value)
        assert record == ["<not recordable>", "list"]

    def test_arrays_are_digests_everywhere(self):
        one, two = (fit_ledger._value_record({"w": [np.array([x, 2.5])]}) for x in (1.5, 1.6))
        assert one["w"][0]["array"]["shape"] == [2] and one != two
        assert "2.5" not in json.dumps(one)

    def test_nested_arrays_are_hashed_as_bytes(self, monkeypatch):
        shapes = []
        original = fit_ledger._array_record
        monkeypatch.setattr(
            fit_ledger, "_array_record", lambda v: shapes.append(v.shape) or original(v)
        )
        record = fit_ledger._content_record({"draws": {"t": np.ones((50, 4))}}, 0, set())
        assert shapes == [(50, 4)] and "1.0" not in json.dumps(record)


# ---------------------------------------------------------------------------
# The notice, robustness and the limit
# ---------------------------------------------------------------------------


class TestNotice:
    @pytest.mark.parametrize("head", ["", TAKE_TOOL_IDS], ids=["default", "wrapper"])
    @pytest.mark.parametrize("fits", [0, 2])
    def test_nothing_is_written_at_import(self, scripts, head, fits):
        """The import writes nothing to stderr (it holds Python's import lock):
        the notice comes with the first recorded fit."""
        body = 'sys.stderr.write("imported\\n")\n' + "fit()\n" * fits
        done = run(write_script(scripts, "a.py", body, head + HEAD))
        lines = done.stderr.splitlines()
        assert lines[0] == "imported"
        assert len(lines) == 1 + (fits > 0)
        if fits:
            assert lines[1].startswith("diff-diff: recording fits in ")

    @pytest.mark.parametrize("head", ["", TAKE_TOOL_IDS], ids=["default", "wrapper"])
    def test_once_per_process(self, folder, head):
        body = """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with dd.FitLedger() as ledger:
                fit()
                dd.FitLedger.project_on()
                fit()
        fit()
        with dd.FitLedger():
            fit()
        """
        done = run(write_script(folder, "a.py", body, head + HEAD))
        assert done.stderr.count("diff-diff: recording fits in") == 1
        wrapped = bool(head) or sys.version_info < (3, 12)
        assert ("can point to diff_diff/fit_ledger.py" in done.stderr) == wrapped
        assert "FitLedger is open" not in done.stderr  # the notice stands in for it
        assert len(FitLedger.from_project()) == 3

    @pytest.mark.parametrize("head", ["", TAKE_TOOL_IDS], ids=["default", "wrapper"])
    @pytest.mark.parametrize("stderr", ["", "sys.stderr = None"], ids=["stderr", "no-stderr"])
    def test_nothing_about_it_can_stop_a_fit(self, scripts, head, stderr):
        path = write_script(
            scripts, "a.py", "print(repr(fit().att), repr(fit().se))\n", f"import sys\n{stderr}\n{head}{HEAD}"
        )  # fmt: skip
        recorded = run(path, python=("-W", "error::UserWarning"))
        plain = run(path, python=("-W", "error::UserWarning"), **{VARIABLE: "off"})
        assert recorded.stdout == plain.stdout
        assert len(FitLedger.from_project()) == 2


class TestLimit:
    def test_only_counted_past_the_limit(self, project, two_period, monkeypatch):
        set_config(project, max_entries_per_process=3)
        read = []
        original = fit_ledger._fingerprint
        monkeypatch.setattr(
            fit_ledger, "_fingerprint", lambda frame: read.append(1) or original(frame)
        )
        for _ in range(8):
            fit(two_period)
        assert "at least 1 over the limit" in FitLedger.from_project().summary()
        fit_ledger._stop_project()
        (path,) = files(project)
        kinds = [line["line"] for line in lines(path)]
        assert kinds == ["start", "entry", "entry", "entry", "limit", "end"] and len(read) == 3
        assert lines(path)[-1]["n_over_limit"] == 5
        ledger = FitLedger.from_project()
        assert ledger.verify() is None and "5 over the limit" in ledger.summary()

    def test_a_killed_process_past_the_limit(self, scripts):
        set_config(scripts, max_entries_per_process=1)
        run(write_script(scripts, "a.py", "fit(); fit(); fit(); os._exit(3)\n"), code=3)
        text = FitLedger.from_project().summary()
        assert "at least 1 over the limit" in text and "1 (1 not closed)" in text

    def test_threads_share_the_limit(self, project, two_period):
        set_config(project, max_entries_per_process=10)
        workers = [
            threading.Thread(target=lambda: [fit(two_period) for _ in range(5)]) for _ in range(4)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        fit_ledger._stop_project()
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (10, None)

    def test_results_are_not_kept_alive(self, project, two_period):
        links = fit_ledger._RECORDER.links._known
        held = fit(two_period)
        for _ in range(20):
            fit(two_period)
        import gc

        gc.collect()
        assert len(links) == 1 and fit_ledger._RECORDER.links.get(held)["$from_entry"] == 0


# ---------------------------------------------------------------------------
# Per-coefficient results and results derived by aggregate()
# ---------------------------------------------------------------------------

STAG = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")


@pytest.fixture(scope="module")
def staggered():
    return dd.generate_staggered_data(n_units=40, n_periods=6, seed=3)


class TestCoefficientsAndDerived:
    def test_coefficients_round_trip(self, project):
        ev = dd.generate_event_study_data(n_units=40, n_pre=3, n_post=3, seed=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = dd.TwoWayFixedEffects().fit(
                ev,
                outcome="outcome",
                treatment="treated",
                unit="unit",
                time="period",
                event_study=True,
                post_periods=sorted(ev.loc[ev["post"] == 1, "period"].unique()),
            )
        ledger = FitLedger.from_project()
        assert ledger.verify() is None
        coefficients = ledger.to_dataframe()["coefficients"][0]
        assert coefficients["key"] == [int(e) for e in res.event_time]
        np.testing.assert_array_equal(np.array(coefficients["se"], dtype=float), res.se)
        assert np.isnan(coefficients["se"]).any()  # the reference row

    def test_derived_from_names_the_run(self, project, staggered):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            _Any().fit(None, cs.aggregate(type="event_study", balance_e=np.int64(1)))
        ledger = FitLedger.from_project()
        assert ledger.verify() is None
        first, second = ledger.entries
        derived = second["arguments"]["args"][0]["derived_from"]
        assert derived["$from_entry"] == first["seq"] and derived["run"] == first["run"]
        assert derived["via"][0]["arguments"]["balance_e"] == 1

    def test_nothing_kept_while_recording_is_off(self, project, staggered):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            FitLedger.project_off()
            surface = cs.aggregate("event_study")
            FitLedger.project_on()
            _Any().fit(None, surface)
        assert fit_ledger._derivation(surface) is None
        record = FitLedger.from_project().entries[1]["arguments"]["args"][0]
        assert set(record) == {"results", "content_digest"}

    def test_nothing_kept_for_the_project_while_off_under_a_ledger(
        self, mechanism, project, staggered
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            FitLedger.project_off()
            with FitLedger() as ledger:
                surface = cs.aggregate("event_study")
            FitLedger.project_on()
            _Any().fit(None, surface)
        assert len(ledger) == 0
        record = FitLedger.from_project().entries[1]["arguments"]["args"][0]
        assert set(record) == {"results", "content_digest"}

    def test_a_collected_source_is_still_named(self, project, staggered):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _Any().fit(None, dd.CallawaySantAnna().fit(staggered, **STAG).aggregate("event_study"))
        first, second = FitLedger.from_project().entries
        derived = second["arguments"]["args"][0]["derived_from"]
        assert (derived["$from_entry"], derived["run"]) == (first["seq"], first["run"])

    def test_source_recorded_after_aggregate_is_not_named(self, mechanism, project, staggered):
        class PassesOn(dd.DifferenceInDifferences):
            def fit(self, results):
                return results

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            FitLedger.project_off()
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            FitLedger.project_on()
            surface = cs.aggregate("event_study")
            PassesOn().fit(cs)
            _Any().fit(None, surface)
        _passed, used = FitLedger.from_project().entries
        assert set(used["arguments"]["args"][0]) == {"results", "content_digest"}

    def test_source_recorded_again_keeps_the_first_entry(self, mechanism, project, staggered):
        class PassesOn(dd.DifferenceInDifferences):
            def fit(self, results):
                return results

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            surface = cs.aggregate("event_study")
            PassesOn().fit(cs)
            _Any().fit(None, surface)
        first, _passed, used = FitLedger.from_project().entries
        derived = used["arguments"]["args"][0]["derived_from"]
        assert (derived["$from_entry"], derived["run"]) == (first["seq"], first["run"])

    def test_wooldridge_named_by_the_entry_its_content_matches(self, mechanism, project, staggered):
        class PassesOn(dd.DifferenceInDifferences):
            def fit(self, results):
                return results

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = dd.WooldridgeDiD().fit(staggered, **STAG)
            res.aggregate("simple", weights="cohort_share")
            PassesOn().fit(res)
            _Any().fit(None, res)
            res.aggregate("simple", weights="cell")
            _Any().fit(None, res)
        entries = FitLedger.from_project().entries
        assert len(entries) == 4
        passed, named, changed = (e["arguments"] for e in entries[1:])
        assert set(passed["results"]) == {"results", "content_digest"}
        assert (named["args"][0]["$from_entry"], named["args"][0]["run"]) == (
            entries[1]["seq"],
            entries[1]["run"],
        )
        assert set(changed["args"][0]) == {"results", "content_digest"}

    def test_a_link_published_meanwhile_keeps_its_own_digest(
        self, mechanism, project, staggered, monkeypatch
    ):
        class PassesOn(dd.DifferenceInDifferences):
            def fit(self, results):
                return results

        real = fit_ledger._note_linked
        calls = []

        def note(target, digests, link, find):
            calls.append(link)
            if len(calls) == 2:  # the first pass-through, linked but not noted yet

                def other():
                    res.aggregate("simple", weights="cohort_share")
                    PassesOn().fit(res)

                thread = threading.Thread(target=other)
                thread.start()
                thread.join()
            return real(target, digests, link, find)

        monkeypatch.setattr(fit_ledger, "_note_linked", note)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = dd.WooldridgeDiD().fit(staggered, **STAG)
            PassesOn().fit(res)
            _Any().fit(None, res)
            res.aggregate("simple", weights="cell")
            _Any().fit(None, res)
        entries = FitLedger.from_project().entries
        assert len(entries) == 5 and len(calls) == 3
        named = entries[3]["arguments"]["args"][0]
        assert (named["$from_entry"], named["run"]) == (entries[2]["seq"], entries[2]["run"])
        assert set(entries[4]["arguments"]["args"][0]) == {"results", "content_digest"}

    def test_changed_wooldridge_leaves_the_digest(self, mechanism, project, staggered):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = dd.WooldridgeDiD().fit(staggered, **STAG)
            _Any().fit(None, res)
            FitLedger.project_off()
            res.aggregate("simple", weights="cohort_share")
            FitLedger.project_on()
            _Any().fit(None, res)
        first, second, third = FitLedger.from_project().entries
        named = second["arguments"]["args"][0]
        assert (named["$from_entry"], named["run"]) == (first["seq"], first["run"])
        assert set(third["arguments"]["args"][0]) == {"results", "content_digest"}

    def test_another_project_never_names_this_one(self, project, staggered):
        other = project.parent / "other"
        other.mkdir()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = dd.CallawaySantAnna().fit(staggered, **STAG)
            surface = cs.aggregate("event_study")
            FitLedger.project_on(other)
            _Any().fit(None, surface)
        fit_ledger._stop_project()
        record = FitLedger.from_project(other).entries[0]["arguments"]["args"][0]
        assert set(record) == {"results", "content_digest"}

    @needs_fork
    def test_fork_while_another_thread_derives(self, scripts):
        """The fork hook replaces the lock of the derived-results registry; the
        child's entry names the parent's file, and a missing parent file is
        found through that nested reference alone."""
        body = """
        import threading
        from diff_diff import fit_ledger
        panel = dd.generate_staggered_data(n_units=40, n_periods=6, seed=3)
        cs = dd.CallawaySantAnna().fit(
            panel, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
        held, done = threading.Event(), threading.Event()
        def hold():
            with fit_ledger._DERIVED_LOCK:
                held.set()
                done.wait()
        thread = threading.Thread(target=hold)
        thread.start()
        held.wait()
        child = os.fork()
        if child == 0:
            dd.HonestDiD().fit(cs.aggregate("event_study"))
            fit_ledger._RECORDER.close()
            os._exit(0)
        _, status = os.waitpid(child, 0)
        done.set()
        thread.join()
        assert status == 0
        """
        run(write_script(scripts, "a.py", body), python=("-W", "ignore"))
        ledger = FitLedger.from_project()
        assert (len(ledger), ledger.verify()) == (2, None)
        (parent,) = [path for path in files(scripts) if lines(path)[0]["parent"] is None]
        by_class = {entry["class_name"]: entry for entry in ledger.entries}
        fit_entry, honest = by_class["CallawaySantAnna"], by_class["HonestDiD"]
        derived = honest["arguments"]["results"]["derived_from"]
        assert (derived["$from_entry"], derived["run"]) == (fit_entry["seq"], fit_entry["run"])
        name = parent.stem.rpartition("-")[2]
        # Only the nested reference names entry 0 of the parent's run: keep the
        # parent's start line (the child's parent check passes) and forget
        # what each file saw.
        unseen = json.loads(ledger.to_json())["runs"]
        for run_record in unseen:
            run_record["lines"][0]["seen"] = []
        cut = [
            {**r, "lines": r["lines"][: 1 if r["file"] == parent.name else None]} for r in unseen
        ]
        assert _ledger_files.missing_files(cut) == [
            f"the file of run {name} has no entry {fit_entry['seq']}, which another fit used"
        ]
        parent.unlink()
        assert FitLedger.from_project().verify() == f"the file of run {name} is missing"
