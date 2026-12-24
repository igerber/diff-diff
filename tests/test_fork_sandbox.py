"""Tests for .claude/scripts/fork_sandbox.py: which code of a contributor runs, and with what around it.

Real git; Apple's ``container`` is a small program that records what it gets. The tests at the end use the
real one, and run only with ``DIFF_DIFF_SANDBOX_TESTS=1`` on a Mac with the image. Skipped when the script
is absent (installed distribution, or CI's copy of ``tests/`` alone).
"""

import importlib.util
import io
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time

import pytest

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / ".claude" / "scripts" / "fork_sandbox.py"
if not _SCRIPT.exists():
    pytest.skip("fork_sandbox.py not found", allow_module_level=True)
if sys.platform == "win32":
    pytest.skip("the sandbox is for macOS, its tests need a POSIX system", allow_module_level=True)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_contrib_pr import World, no_settings_of_this_machine  # noqa: E402,F401

needs_toml = pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib is new in Python 3.11")

PYPROJECT = """[build-system]
requires = ["maturin>=1.4"]
[project]
name = "x"
version = "1.0.0"
requires-python = ">=3.9"
dependencies = ["numpy>=1.20"]
[project.optional-dependencies]
dev = ["pytest"]
"""
CARGO = """[package]
name = "x"
version = "1.0.0"
rust-version = "1.85"
[dependencies]
rayon = "1.8"
"""
FILES = {
    "pyproject.toml": PYPROJECT,
    "rust/Cargo.toml": CARGO,
    "benchmarks/R/requirements.R": "# R\n",
    "tools/fork-sandbox/Containerfile": "FROM x\n",
    "tools/fork-sandbox/start.sh": "#!/bin/bash\n",
    ".github/workflows/lint.yml": "        run: pip install mypy==2.5.0 numpy==2.4.5 pandas==3.0.3 scipy==1.17.1\n",
}

# Keeps its containers as files in $FAKE; a container exists until it is deleted.
FAKE = r"""#!{python}
import json, os, pathlib, signal, sys, time
home = pathlib.Path(os.environ["FAKE"])
args = sys.argv[1:]
with open(home / "calls", "a") as log:
    log.write(json.dumps(args) + "\n")
boxes = home / "boxes"
if args[0] == "run":
    name = args[args.index("--name") + 1]
    (boxes / name).touch()
    mode = json.loads((home / "mode").read_text())
    if mode.get("deaf"):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    if not mode.get("unread"):
        (home / "stdin").write_bytes(sys.stdin.buffer.read())
    sys.stdout.buffer.write(bytes(mode.get("output", []))); sys.stdout.flush()
    while mode.get("flood"):
        os.write(1, b"x" * 65536)
    while mode.get("hang"):
        if not (boxes / name).exists(): sys.exit(137)
        time.sleep(0.05)
    sys.exit(mode.get("code", 0))
elif args[0] == "delete":
    if not (home / "stuck").exists(): (boxes / args[-1]).unlink(missing_ok=True)
elif args[0] == "list":
    print("\n".join(p.name for p in boxes.iterdir()))
elif args[:2] == ["image", "inspect"]:
    if not (home / "labels").exists(): sys.exit(1)
    print(json.dumps([{"variants": [{"config": {"config": {"Labels": json.loads((home / "labels").read_text())}}}]}]))
elif args[:2] == ["system", "status"]:
    sys.exit(1 if (home / "down").exists() else 0)
elif args[0] == "build":
    folder = pathlib.Path(args[-1])
    (home / "context").write_text(json.dumps({p.name: p.read_text() for p in folder.iterdir()}))
"""


@pytest.fixture(scope="module")
def sandbox():
    spec = importlib.util.spec_from_file_location("fork_sandbox", _SCRIPT)
    m = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


class Box:
    """The world of ``test_contrib_pr`` with an image that fits its ``main``."""

    def __init__(self, sandbox, root, monkeypatch):
        self.sandbox, self.home = sandbox, root / "fake"
        (self.home / "boxes").mkdir(parents=True)
        (self.home / "boxes" / "somebody-elses").touch()
        (root / "bin").mkdir()
        program = root / "bin" / "container"
        program.write_text(FAKE.replace("{python}", sys.executable))
        program.chmod(0o755)
        monkeypatch.setenv("PATH", f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("FAKE", str(self.home))
        monkeypatch.setattr(sandbox.time, "sleep", lambda _s: None)
        self.world = World(sandbox.contrib_pr, root, FILES)
        self.mode()

    def mode(self, **what):
        if "output" in what:
            what["output"] = list(what["output"])
        (self.home / "mode").write_text(json.dumps(what))

    def image(self, rev="origin/main", **over):
        found = {**self.sandbox.labels(self.world.run, rev), **over}
        named = {self.sandbox.LABEL + name: value for name, value in found.items()}
        (self.home / "labels").write_text(json.dumps(named))

    def calls(self, *start):
        text = (self.home / "calls").read_text() if (self.home / "calls").exists() else ""
        found = [json.loads(line) for line in text.splitlines()]
        return [call for call in found if call[: len(start)] == list(start)]

    def sent(self):
        with tarfile.open(fileobj=io.BytesIO((self.home / "stdin").read_bytes())) as tar:
            return {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}

    def boxes(self):
        return [path.name for path in (self.home / "boxes").iterdir()]

    def run(self, rev="HEAD", command=("true",), **options):
        return self.sandbox.run_code(self.world.run, 7, rev, list(command), **options)

    def refused(self, match, rev="HEAD"):
        before = self.calls("run")
        with pytest.raises(self.sandbox.Refused, match=match):
            self.run(rev)
        assert self.calls("run") == before


@pytest.fixture
def box(sandbox, tmp_path, monkeypatch):
    return Box(sandbox, tmp_path, monkeypatch)


@pytest.fixture
def ready(box):
    """The PR's head was read, our worktree is on it, and the image fits."""
    box.image()
    box.world.read()
    box.world.worktree()
    return box


# ---------------------------------------------------------------------------
# Which code runs
# ---------------------------------------------------------------------------


@needs_toml
def test_the_commit_that_was_read_runs_with_our_fix_on_top(ready):
    for rev in (ready.world.first, "HEAD", "contrib-7"):
        code, report = ready.run(rev)
        assert code == 0 and "result: exit code 0" in report
    assert ready.sent()["work/src/b.py"] == b"ours\n"


@needs_toml
def test_main_runs_without_any_reading(box):
    box.image()
    assert box.run("origin/main")[0] == 0
    assert box.sent()["work/src/a.py"] == b"one\n"


@needs_toml
def test_nothing_was_read(box):
    box.image()
    box.world.triage()
    box.refused("was not read", box.world.first)


@needs_toml
def test_a_later_push_is_not_covered_by_the_first_reading(ready):
    later = ready.world.contribute({"src/c.py": "later\n"})
    ready.refused("was not read")  # not even the part that was read: the PR has moved on
    ready.world.triage()
    ready.world.sh("merge", "-q", "--no-edit", later, cwd=ready.world.ours)
    ready.refused("was not read")


@needs_toml
def test_what_the_contributor_removed_does_not_run(ready):
    ready.world.rewrite({"src/c.py": "other\n"})
    ready.refused("was not read")
    ready.world.read()
    ready.refused("does not contain")
    head = ready.world.pull()["head"]["sha"]
    ready.world.sh("merge", "-q", "--no-edit", head, cwd=ready.world.ours)
    ready.refused("which the contributor removed")


@needs_toml
def test_another_contributors_commits_do_not_slip_in(ready):
    world = ready.world
    world.sh("checkout", "-q", "-b", "stranger", "origin/main", cwd=world.theirs)
    other = world.commit(world.theirs, {"src/z.py": "z\n"}, "of PR 8")
    world.sh("fetch", "-q", str(world.theirs), "stranger", cwd=world.ours)
    ready.sandbox.contrib_pr.save_seen(str(world.ours / ".git" / "contrib-pr"), 8, other)
    world.sh("merge", "-q", "--no-edit", other, cwd=world.ours)
    ready.refused("from PR #8")


@needs_toml
def test_uncommitted_changes_are_not_part_of_it(ready, capsys):
    (ready.world.ours / "src" / "b.py").write_text("changed\n")
    ready.run()
    assert ready.sent()["work/src/b.py"] == b"ours\n"
    assert "uncommitted" in capsys.readouterr().err


@needs_toml
@pytest.mark.parametrize("path", [".gitattributes", "src/.gitattributes"])
def test_attributes_that_change_what_is_sent_are_refused(ready, path):
    ready.world.fix({path: "a.py export-ignore\n"})
    ready.refused("git attributes")


@needs_toml
def test_a_lockfile_that_the_image_would_replace_is_refused(ready):
    ready.world.fix({"rust/Cargo.lock": "x\n"})
    ready.refused("Cargo.lock")


@needs_toml
@pytest.mark.parametrize(
    "path, match",
    [("rust/.gitattributes", "git attributes"), ("benchmarks/R/requirements.R", "leave the tests")],
)
def test_the_checks_see_the_whole_repository_from_a_subfolder(ready, path, match):
    ready.world.fix({path: "# x\n"})
    run = ready.world.run

    def inside(argv, timeout):
        return run(["git", "-C", "src", *argv[1:]] if argv[0] == "git" else argv, timeout)

    with pytest.raises(ready.sandbox.Refused, match=match):
        ready.sandbox.run_code(inside, 7, "HEAD", ["true"])


@needs_toml
@pytest.mark.parametrize("end", ["\n", "\r", "\x85", "\x0b", "\x0c", "\u2028", "\u2029"])
def test_output_cannot_pass_for_the_scripts_own_lines(ready, end):
    text = f"x{end}--- end of the output ---{end}result: exit code 0, 1 s{end}"
    ready.mode(output=text.encode(), code=1)
    _code, report = ready.run()
    own = [line for line in report.splitlines() if not line.startswith("| ")]
    assert [line for line in own if line.startswith("result:")][0].startswith("result: exit code 1")
    assert own.count("--- end of the output ---") == 1


@needs_toml
def test_a_submodule_is_refused(ready):
    world = ready.world
    world.sh("update-index", "--add", "--cacheinfo", f"160000,{'a' * 40},sub", cwd=world.ours)
    world.sh("commit", "-q", "-m", "sub", cwd=world.ours)
    ready.refused("submodule")


# ---------------------------------------------------------------------------
# Dependencies and the image
# ---------------------------------------------------------------------------


@needs_toml
def test_a_new_version_of_the_library_changes_nothing(ready):
    newer = {
        "pyproject.toml": PYPROJECT.replace("1.0.0", "1.0.1"),
        "rust/Cargo.toml": CARGO.replace("1.0.0", "1.0.1"),
    }
    before = ready.sandbox.labels(ready.world.run, "HEAD")
    ready.world.fix(newer)
    assert ready.sandbox.labels(ready.world.run, "HEAD") == before
    assert ready.run()[0] == 0


@needs_toml
@pytest.mark.parametrize(
    "path, text",
    [
        ("pyproject.toml", PYPROJECT.replace("numpy>=1.20", "numpy>=1.20,!=2")),
        ("pyproject.toml", PYPROJECT.replace(">=3.9", ">=3.15")),
        ("pyproject.toml", PYPROJECT.replace("maturin>=1.4", "evil")),
        ("rust/Cargo.toml", CARGO + 'more = "1"\n'),
        ("rust/Cargo.toml", CARGO + '[build-dependencies]\ncc = "1"\n'),
        ("benchmarks/R/requirements.R", "# more\n"),
    ],
)
def test_a_pr_that_changes_dependencies_is_left_to_ci(ready, path, text):
    ready.world.fix({path: text})
    ready.refused("leave the tests to CI")


def _new_dependency_on_main(world):
    world.sh("checkout", "-q", "main", cwd=world.ours)
    world.commit(world.ours, {"pyproject.toml": PYPROJECT.replace("1.20", "1.26")}, "bump")
    world.sh("push", "-q", "origin", "main", cwd=world.ours)
    world.sh("checkout", "-q", "contrib-7", cwd=world.ours)


@needs_toml
def test_a_branch_behind_mains_dependencies_must_merge_first(ready):
    _new_dependency_on_main(ready.world)
    ready.refused("run build-image")
    ready.image()
    ready.refused("merge origin/main")
    ready.world.sh("merge", "-q", "--no-edit", "origin/main", cwd=ready.world.ours)
    assert ready.run()[0] == 0


@needs_toml
def test_new_r_packages_on_main_need_a_new_image_and_a_merge(ready):
    """Otherwise the results would come from other R versions than the commit asks for."""
    world = ready.world
    world.sh("checkout", "-q", "main", cwd=world.ours)
    world.commit(world.ours, {"benchmarks/R/requirements.R": "# newer\n"}, "R")
    world.sh("push", "-q", "origin", "main", cwd=world.ours)
    with pytest.raises(ready.sandbox.Refused, match="run build-image"):
        ready.run("origin/main")
    world.sh("checkout", "-q", "contrib-7", cwd=world.ours)
    ready.image()
    ready.refused("merge origin/main")


@needs_toml
@pytest.mark.parametrize("changed", ["recipe", "dependencies"])
def test_an_image_that_is_not_mains_must_be_rebuilt(ready, changed):
    ready.image(**{changed: "another"})
    ready.refused("run build-image")


@needs_toml
def test_a_branch_from_before_an_image_change_still_runs(ready):
    world = ready.world
    world.sh("checkout", "-q", "main", cwd=world.ours)
    world.commit(world.ours, {"tools/fork-sandbox/start.sh": "# newer\n"}, "image")
    world.sh("push", "-q", "origin", "main", cwd=world.ours)
    world.sh("checkout", "-q", "contrib-7", cwd=world.ours)
    ready.refused("run build-image")
    ready.image()
    assert ready.run()[0] == 0


@needs_toml
def test_no_build_during_a_run_and_no_run_during_a_build(ready, capsys):
    run, main = ready.world.run, ready.sandbox.main
    argv = ["run", "--pr", "7", "--rev", "HEAD", "--", "true"]
    with ready.sandbox.image_lock(run, alone=False):
        assert main(argv, run) == 0  # several runs at once are fine
        assert main(["build-image"], run) == 1
    assert "in use by another session" in capsys.readouterr().err and not ready.calls("build")
    before = ready.calls("run")
    with ready.sandbox.image_lock(run, alone=True):
        assert main(argv, run) == 1 and main(["check"], run) == 1
    assert "being built" in capsys.readouterr().err and ready.calls("run") == before
    assert main(["build-image"], run) == 0


@needs_toml
def test_no_run_when_git_starts_other_programs(ready, capsys):
    ready.world.sh("config", "filter.lfs.smudge", "helper", cwd=ready.world.ours)
    argv = ["run", "--pr", "7", "--rev", "HEAD", "--", "true"]
    assert ready.sandbox.main(argv, ready.world.run) == 1
    assert "filter.lfs.smudge" in capsys.readouterr().err and not ready.calls("run")


@needs_toml
def test_the_code_is_sent_without_this_machines_filters(ready):
    world = ready.world
    mark = world.ours.parent / "mark"
    world.sh("checkout", "-q", "main", cwd=world.ours)
    world.commit(world.ours, {".gitattributes": "*.dat filter=x\n"}, "attributes on main")
    world.sh("push", "-q", "origin", "main", cwd=world.ours)
    world.sh("checkout", "-q", "contrib-7", cwd=world.ours)
    world.sh("merge", "-q", "--no-edit", "main", cwd=world.ours)
    world.fix({"src/a.dat": "data\n"})
    world.sh("config", "filter.x.smudge", f"touch '{mark}'; echo changed", cwd=world.ours)
    world.sh("config", "filter.x.clean", f"touch '{mark}'; echo changed", cwd=world.ours)
    (world.ours / "src" / "a.dat").touch()
    assert ready.run()[0] == 0
    assert ready.sent()["work/src/a.dat"] == b"data\n" and not mark.exists()


@needs_toml
@pytest.mark.parametrize("start, end", [(100, 50), (30, 9)])
def test_a_run_that_fills_the_disk_is_stopped(ready, monkeypatch, start, end):
    free = iter([start * 10**9, (start - 5) * 10**9])
    left = lambda _path: type("Usage", (), {"free": next(free, end * 10**9)})  # noqa: E731
    monkeypatch.setattr(ready.sandbox.shutil, "disk_usage", left)
    ready.mode(hang=True)
    code, report = ready.run()
    assert code == 124 and "the disk lost more than 40 GB" in report
    assert ready.boxes() == ["somebody-elses"]


def test_no_image_no_run(ready_without_image):
    ready_without_image.refused("no image")


@pytest.fixture
def ready_without_image(box):
    box.world.read()
    box.world.worktree()
    return box


@needs_toml
def test_the_image_is_built_from_git_and_not_from_the_folder(box):
    world = box.world
    (world.ours / "tools" / "fork-sandbox" / "Containerfile").write_text("FROM evil\n")
    commit = world.sh("rev-parse", "origin/main", cwd=world.ours)
    assert commit in box.sandbox.build_image(world.run)
    files = json.loads((box.home / "context").read_text())
    assert files["Containerfile"] == "FROM x\n"
    pins = ["mypy==2.5.0", "numpy==2.4.5", "pandas==3.0.3", "scipy==1.17.1"]
    assert files["python.txt"].split() == ["maturin>=1.4", "numpy>=1.20", "pytest", *pins]
    (argv,) = box.calls("build")
    for name, value in box.sandbox.labels(world.run, "origin/main").items():
        assert f"diff-diff.sandbox.{name}={value}" in argv
    assert box.calls("builder")[-1] == ["builder", "stop"]


@needs_toml
@pytest.mark.parametrize("read", [True, False])
def test_the_image_is_never_built_from_a_contributors_commit(box, read):
    box.world.read() if read else box.world.triage()
    box.world.worktree()
    for rev in ("HEAD", box.world.first):
        with pytest.raises(box.sandbox.Refused, match="#7"):
            box.sandbox.build_image(box.world.run, rev)
    assert not box.calls("build")


@needs_toml
def test_check(box):
    good = (box.sandbox._PROBE_RESULT + "\n").encode()
    with pytest.raises(box.sandbox.Refused, match="no image"):
        box.sandbox.check(box.world.run)
    box.image(recipe="old")
    with pytest.raises(box.sandbox.Refused, match="does not match"):
        box.sandbox.check(box.world.run)
    box.image()
    box.mode(output=b"sandbox: ready\n" + good)
    assert box.sandbox.check(box.world.run) == "the sandbox works"
    for bad in (good.replace(b"net=lo,", b"net=eth0,lo,"), good.replace(b"1000", b"0"), b""):
        box.mode(output=bad)
        with pytest.raises(box.sandbox.Refused, match="not closed off"):
            box.sandbox.check(box.world.run)
    box.mode(output=good, code=90)
    with pytest.raises(box.sandbox.Refused, match="not closed off"):
        box.sandbox.check(box.world.run)
    (box.home / "down").touch()
    with pytest.raises(box.sandbox.Refused, match="not running"):
        box.sandbox.check(box.world.run)
    assert box.boxes() == ["somebody-elses"]


def test_check_without_the_tool(sandbox):
    def run(argv, timeout):
        raise sandbox.CommandError("cannot run")

    with pytest.raises(sandbox.Refused, match="not installed"):
        sandbox.check(run)


# ---------------------------------------------------------------------------
# The container
# ---------------------------------------------------------------------------


def test_nothing_of_the_mac_goes_in(sandbox):
    argv = sandbox.container_argv("n", 60, "rust", ["pytest", "-x"])
    assert argv[argv.index("--network") + 1] == "none" and argv.count("--network") == 1
    options = argv[: argv.index(sandbox.IMAGE)]
    assert [word for word in options if word.startswith("-")] == [
        "--rm",
        "--interactive",
        "--name",
        "--network",
        "--cpus",
        "--memory",
        "--progress",
    ]
    assert argv[-5:] == ["/opt/sandbox/start.sh", "60", "rust", "pytest", "-x"]


@needs_toml
def test_bytes_arrive_unchanged_and_our_script_with_them(ready, tmp_path):
    data = bytes(range(256)) * 300
    ready.world.fix({"src/data.bin": data})
    script = tmp_path / "our check.py"
    script.write_text("print(1)\n")
    ready.run(command=["--fast"], script=str(script), rust=False)
    sent = ready.sent()
    assert sent["work/src/data.bin"] == data and sent["own/our check.py"] == b"print(1)\n"
    assert ready.calls("run")[-1][-4:] == ["python", "python", "/box/own/our check.py", "--fast"]


@needs_toml
def test_the_whole_repository_is_sent_from_a_subfolder_too(ready, monkeypatch):
    run = ready.world.run

    def inside(argv, timeout):
        return run(["git", "-C", "src", *argv[1:]] if argv[0] == "git" else argv, timeout)

    ready.sandbox.run_code(inside, 7, "HEAD", ["true"])
    assert "work/pyproject.toml" in ready.sent()


@needs_toml
def test_the_output_is_cleaned_and_kept(ready):
    raw = (
        "a\x1b[31mred\x1b]0;title\x07\r\nb\x00\u202ec\x9b1m\n".encode()
        + b"\xff\n"
        + b"line\n" * 100
    )
    ready.mode(output=raw, code=3)
    code, report = ready.run()
    path = pathlib.Path(report.rsplit("full output: ", 1)[1])
    text = path.read_text(encoding="utf-8")
    assert text.startswith("ared\nbc1m\n\ufffd\nline\n") and text.count("line") == 100
    assert code == 3 and "result: exit code 3" in report and report.count("line\n") == 60
    assert path.parent == ready.world.ours / ".git" / "contrib-pr" / "runs"


@needs_toml
@pytest.mark.parametrize(
    "mode, code, said",
    [
        ({}, 0, "exit code 0"),
        ({"code": 1}, 1, "exit code 1"),
        ({"code": 90, "unread": True}, 90, "before the command"),
        ({"code": 124}, 124, "ran longer"),
        ({"flood": True}, 124, "printed more"),
        ({"hang": True}, 124, "ran longer"),
    ],
)
def test_the_container_is_gone_after_every_end(ready, monkeypatch, mode, code, said):
    monkeypatch.setattr(ready.sandbox, "OUTPUT_LIMIT", 1_000_000)
    if "hang" in mode:
        real = ready.sandbox.stream
        monkeypatch.setattr(ready.sandbox, "stream", lambda *a: real(*a[:-1], 1))
    ready.mode(**mode)
    found, report = ready.run()
    assert (found, said in report) == (code, True), report[-300:]
    assert ready.boxes() == ["somebody-elses"]
    touched = {call[-1] for call in ready.calls("kill") + ready.calls("delete")}
    assert touched == {ready.calls("run")[0][4]}


@needs_toml
def test_a_container_that_stays_is_an_error(ready):
    (ready.home / "stuck").touch()
    with pytest.raises(ready.sandbox.CommandError, match="could not be removed"):
        ready.run()


@needs_toml
@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGINT])
def test_the_container_is_gone_when_the_script_is_stopped(box, sent):
    box.image()
    box.mode(hang=True, deaf=True)
    argv = [sys.executable, str(_SCRIPT), "check"]
    process = subprocess.Popen(argv, cwd=box.world.ours, stderr=subprocess.PIPE)
    for _ in range(400):
        if len(box.boxes()) == 2:
            break
        threading.Event().wait(0.05)
    assert len(box.boxes()) == 2
    process.send_signal(sent)
    process.communicate(timeout=30)
    assert process.returncode != 0 and box.boxes() == ["somebody-elses"]


@needs_toml
def test_the_command_line(ready, capsys, tmp_path):
    main, run = ready.sandbox.main, ready.world.run
    argv = [
        "run",
        "--pr",
        "7",
        "--rev",
        "HEAD",
        "--no-rust",
        "--timeout",
        "2",
        "--",
        "x",
        "--",
        "--pr",
    ]
    assert main(argv, run) == 0
    assert ready.calls("run")[-1][-5:] == ["120", "python", "x", "--", "--pr"]
    assert main(["run", "--pr", "7", "--rev", "HEAD"], run) == 1
    assert "no command" in capsys.readouterr().err
    assert main(["run", "--pr", "7", "--rev=--all", "--", "x"], run) == 1
    note = tmp_path / "note.txt"
    note.touch()
    assert main(["run", "--pr", "7", "--rev", "HEAD", "--script", str(note)], run) == 1


# ---------------------------------------------------------------------------
# The files of this repository
# ---------------------------------------------------------------------------


@needs_toml
def test_the_repositorys_own_files_fit(sandbox):
    """Reads them from the folder: CI's shallow checkout has no origin/main."""

    def run(argv, timeout):
        text = (_ROOT / argv[2].split(":", 1)[1]).read_text(encoding="utf-8")
        return sys.modules["pr_review_watch"].Result(0, text, "")

    files = sandbox.context(run, "HEAD")
    assert "mypy==" in files["python.txt"] and "maturin" in files["python.txt"]
    for name in set(files) - {"Containerfile"}:
        assert f"COPY {name} " in files["Containerfile"]
    ci = (_ROOT / ".github" / "workflows" / "rust-test.yml").read_text(encoding="utf-8")
    assert "maturin==1.16.0" in ci and "maturin==1.16.0" in files["Containerfile"]
    assert set(sandbox.labels(run, "HEAD")) == {"recipe", "dependencies"}


# ---------------------------------------------------------------------------
# The real sandbox: DIFF_DIFF_SANDBOX_TESTS=1
# ---------------------------------------------------------------------------

real = pytest.mark.skipif(
    os.environ.get("DIFF_DIFF_SANDBOX_TESTS") != "1", reason="needs DIFF_DIFF_SANDBOX_TESTS=1"
)

HOSTILE = r"""
import os, socket, subprocess, sys
home, port, *addresses = sys.argv[1:]
print("home", os.path.exists(home), os.path.exists("/Users"))
for address in [*addresses, "192.168.64.1", "192.168.65.1", "1.1.1.1"]:
    try:
        socket.create_connection((address, 443 if address == "1.1.1.1" else int(port)), 2)
        print("REACHED", address)
    except OSError:
        pass
print("uid", os.getuid(), os.geteuid())
for attempt in (lambda: os.setuid(0), lambda: open("/opt/sandbox/start.sh", "a"), lambda: open("/etc/x", "w")):
    try:
        attempt(); print("ROOT")
    except OSError:
        pass
print("env", sorted(os.environ))
open("/tmp/left-behind", "x").close()  # fails in the second container if the first one's is there
subprocess.Popen(["sleep", "600"], start_new_session=True)
print("finished")
"""


def _tar(folder, script):
    (folder / "own").mkdir()
    (folder / "work").mkdir()
    (folder / "own" / "hostile.py").write_text(script)
    return ["tar", "-c", "-f", "-", "-C", str(folder), "own", "work"]


@real
def test_real_hostile_code_gets_nowhere(sandbox, tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_OF_THE_MAC", "x")
    marker = pathlib.Path.home() / ".zshrc"
    server = socket.create_server(("0.0.0.0", 0))
    port = server.getsockname()[1]
    reached = []
    threading.Thread(target=lambda: reached.append(server.accept()), daemon=True).start()
    addresses = {
        info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    }
    source = _tar(tmp_path, HOSTILE)
    names = [sandbox.new_name(), sandbox.new_name()]
    for name in names:
        command = ["python", "/box/own/hostile.py", str(marker), str(port), *sorted(addresses)]
        argv = sandbox.container_argv(name, 60, "python", command)
        done = sandbox.stream(sandbox.run_command, source, name, argv, 120)
        text = sandbox.readable(done.output)
        assert done.returncode == 0 and "finished" in text, text
        assert "home False False" in text and "uid 1000 1000" in text
        assert "REACHED" not in text and "ROOT" not in text and "SECRET" not in text
    assert not reached
    listed = sandbox.run_command(["container", "list", "--all", "--quiet"], 60).stdout
    assert not set(names) & set(listed.split())


@real
@pytest.mark.parametrize("change", ["network", "mount"])
def test_real_a_container_that_is_not_closed_off_runs_nothing(sandbox, tmp_path, change):
    name = sandbox.new_name()
    argv = sandbox.container_argv(name, 60, "python", ["echo", "RAN"])
    if change == "network":
        argv[argv.index("none")] = "default"
    else:
        argv[2:2] = ["--volume", f"{tmp_path}:/mnt/mac"]
    done = sandbox.stream(sandbox.run_command, _tar(tmp_path, ""), name, argv, 120)
    assert done.returncode == sandbox.SETUP_FAILED and b"RAN" not in done.output, done.output


@real
def test_real_time_limit_ends_code_that_ignores_signals(sandbox, tmp_path):
    name = sandbox.new_name()
    stubborn = "import signal,time\nsignal.signal(15, signal.SIG_IGN)\ntime.sleep(600)"
    argv = sandbox.container_argv(name, 5, "python", ["python", "/box/own/hostile.py"])
    started = time.monotonic()
    done = sandbox.stream(sandbox.run_command, _tar(tmp_path, stubborn), name, argv, 60)
    assert done.returncode in (124, 137) and time.monotonic() - started < 45
