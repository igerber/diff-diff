"""The command line: ``python -m diff_diff ledger on|off|show|status``.

The commands run as real processes in temporary folders, with the suite's and
this session's ledger variables removed from their environment.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
import textwrap

import pytest

import diff_diff as dd
from diff_diff import FitLedger, _ledger_files

VARIABLE = _ledger_files.VARIABLE
LABEL = _ledger_files.LABEL_VARIABLE
REPO = os.path.dirname(os.path.dirname(os.path.abspath(dd.__file__)))
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

SCRIPT = """
import numpy as np
import diff_diff as dd

data = dd.generate_did_data(n_units=20, n_periods=4, seed=1)
DID = dict(outcome="outcome", treatment="treated", post="post")


class NaNInference(dd.DifferenceInDifferences):
    def fit(self, data, *args, **kwargs):
        result = super().fit(data, **DID)
        result.se = result.t_stat = result.p_value = np.nan
        result.conf_int = (np.nan, np.nan)
        return result


dd.DifferenceInDifferences().fit(data, **DID)
NaNInference().fit(data)
try:
    dd.DifferenceInDifferences().fit(data, outcome="missing", treatment="treated", post="post")
except Exception:
    pass
rng = np.random.default_rng(0)
dd.LinearRegression().fit(rng.normal(size=(30, 2)), rng.normal(size=30))
"""


def hint(action, path):
    """The command the CLI prints for ``action`` on the folder ``path``."""
    if os.name == "nt":
        return f"python -m diff_diff ledger {action} PATH, with the project folder as PATH"
    return f"python -m diff_diff ledger {action} {shlex.quote(str(path))}"


def environment(**extra):
    drop = {VARIABLE, LABEL, *_ledger_files.SESSION_VARIABLES}
    env = {key: value for key, value in os.environ.items() if key not in drop}
    env["PYTHONPATH"] = REPO
    env.update({key: str(value) for key, value in extra.items()})
    return env


def ledger(*args, cwd, code=0, **extra):
    done = subprocess.run(
        [sys.executable, "-m", "diff_diff", *args],
        cwd=str(cwd),
        env=environment(**extra),
        capture_output=True,
        text=True,
        # Decode as the child writes: PYTHONIOENCODING when the test sets it.
        encoding=str(extra.get("PYTHONIOENCODING", "")).split(":")[0] or None,
        timeout=300,
    )
    assert done.returncode == code, (done.stdout, done.stderr)
    assert "Traceback" not in done.stderr, done.stderr
    return done


def run_script(folder, name="analysis.py", body=SCRIPT, **extra):
    path = folder / name
    path.write_text(textwrap.dedent(body))
    done = subprocess.run(
        [sys.executable, str(path)],
        cwd=str(folder),
        env=environment(**extra),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    return done


def records(root):
    return sorted((root / ".diff-diff" / "records").glob("*.jsonl"))


def config(root):
    return json.loads((root / ".diff-diff" / "config.json").read_text())


def rewrite(path, change):
    """Apply ``change`` to the parsed lines of a record file, keeping their digests."""
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    change(lines)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    return root.resolve()


class TestOnOffStatus:
    def test_no_command(self, folder):
        done = ledger(cwd=folder, code=2)
        assert done.stderr.startswith("usage: python -m diff_diff")
        assert "usage: python -m diff_diff ledger" in ledger("ledger", cwd=folder, code=2).stderr

    def test_absent(self, folder):
        for action in ("off", "show", "status"):
            done = ledger("ledger", action, cwd=folder, code=1)
            assert done.stdout == ""
            assert "No project ledger found" in done.stderr
            assert done.stderr.rstrip().endswith("Turn it on with: python -m diff_diff ledger on")
        named = folder / "elsewhere"
        named.mkdir()
        done = ledger("ledger", "show", str(named), cwd=folder, code=1)
        assert f"at {named}" in done.stderr
        assert done.stderr.rstrip().endswith(hint("on", named))
        assert not (folder / ".diff-diff").exists()
        assert not (named / ".diff-diff").exists()

    def test_on_status_off(self, folder):
        done = ledger("ledger", "on", cwd=folder)
        assert done.stdout.splitlines()[0] == f"Recording is on for {folder}"
        assert "Git ignores the .diff-diff folder." in done.stdout
        assert "python -m diff_diff ledger off" in done.stdout
        assert done.stderr == ""
        assert config(folder)["recording"] is True

        status = ledger("ledger", "status", cwd=folder)
        assert f"Project:       {folder} (found from the working directory)" in status.stdout
        assert "Recording:     on" in status.stdout
        assert "Record files:  0" in status.stdout  # records/ comes with the first fit
        assert status.stderr == ""

        run_script(folder)
        assert "Record files:  1" in ledger("ledger", "status", cwd=folder).stdout

        done = ledger("ledger", "off", cwd=folder)
        assert done.stdout.splitlines()[0] == f"Recording is off for {folder}"
        assert "The records are kept" in done.stdout
        assert config(folder)["recording"] is False
        assert "Recording:     off" in ledger("ledger", "status", cwd=folder).stdout
        assert len(records(folder)) == 1

    def test_path_that_does_not_exist(self, folder):
        missing = folder / "missing"
        done = ledger("ledger", "on", str(missing), cwd=folder, code=1)
        assert done.stderr.strip() == f"The project folder {missing} does not exist."

    def test_the_command_records_nothing(self, folder):
        ledger("ledger", "on", cwd=folder)
        for action in ("status", "show", "on"):
            done = ledger("ledger", action, cwd=folder)
            assert "recording fits" not in done.stderr
        assert records(folder) == []

    def test_shell_variable_off(self, folder):
        done = ledger("ledger", "on", cwd=folder, **{VARIABLE: "off"})
        assert "is off in this shell" in done.stderr
        assert config(folder)["recording"] is True
        status = ledger("ledger", "status", cwd=folder, **{VARIABLE: "off"})
        assert "is off in this shell" in status.stderr

    def test_shell_variable_names_another_project(self, folder):
        other = folder / "other"
        other.mkdir()
        here = folder / "here"
        here.mkdir()
        ledger("ledger", "on", str(other), cwd=folder)
        done = ledger("ledger", "on", str(here), cwd=folder, **{VARIABLE: str(other)})
        assert f"names {other}: processes started from it record there" in done.stderr
        # The printed commands name this project, as the shell's variable sends a
        # bare command to the other one.
        assert f"Turn it off with: {hint('off', here)}" in done.stdout
        done = ledger("ledger", "off", str(here), cwd=folder, **{VARIABLE: str(other)})
        assert done.stdout.rstrip().endswith(hint("show", here))
        assert config(other)["recording"] is True
        status = ledger("ledger", "status", cwd=folder, **{VARIABLE: str(other)})
        assert f"Project:       {other} (named by {VARIABLE})" in status.stdout
        assert status.stderr == ""

    @pytest.mark.skipif(os.name == "nt", reason="POSIX shell quoting")
    def test_printed_commands_quote_the_folder(self, folder):
        spaced = folder / "my project"
        spaced.mkdir()
        done = ledger("ledger", "on", str(spaced), cwd=folder)
        line = [text for text in done.stdout.splitlines() if text.startswith("Turn it off")][0]
        command = shlex.split(line.split(": ", 1)[1])
        assert command == ["python", "-m", "diff_diff", "ledger", "off", str(spaced)]
        ledger(*command[3:], cwd=folder)
        assert config(spaced)["recording"] is False
        # From inside the project, the bare command finds it.
        done = ledger("ledger", "on", cwd=spaced)
        assert "Turn it off with: python -m diff_diff ledger off\n" in done.stdout

    def test_shell_variable_names_a_project_that_is_off(self, folder):
        ledger("ledger", "on", cwd=folder)
        ledger("ledger", "off", cwd=folder)
        done = ledger("ledger", "on", cwd=folder, **{VARIABLE: str(folder)})
        # The import says what is true before the command turns recording on.
        assert "fits are not recorded" in done.stderr
        assert done.stdout.splitlines()[0] == f"Recording is on for {folder}"
        assert config(folder)["recording"] is True

    @needs_git
    def test_git_root_and_sharing(self, folder):
        subprocess.run(["git", "init", "-q"], cwd=str(folder), check=True)
        sub = folder / "analysis"
        sub.mkdir()
        done = ledger("ledger", "on", cwd=sub)
        assert done.stdout.splitlines()[0] == f"Recording is on for {folder}"
        setting = os.path.join(".diff-diff", "config.json")

        def ignored():
            return (
                subprocess.run(
                    ["git", "check-ignore", "-q", setting], cwd=str(folder), check=False
                ).returncode
                == 0
            )

        assert ignored()
        done = ledger("ledger", "on", "--shared", cwd=sub)
        assert "Git may track .diff-diff/config.json" in done.stdout
        assert not ignored()
        assert "may track" in ledger("ledger", "status", cwd=sub).stdout
        ledger("ledger", "on", "--no-shared", cwd=sub)
        assert ignored()
        ledger("ledger", "on", cwd=sub)  # keeps what it has
        assert ignored()

    @needs_git
    @pytest.mark.skipif(os.name == "nt", reason="the POSIX command names the folder")
    def test_setting_committed_before_going_private(self, tmp_path):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]

        def committed(root, *paths):
            subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
            ledger("ledger", "on", "--shared", str(root), cwd=tmp_path)
            subprocess.run(["git", "add", *paths], cwd=str(root), check=True)
            subprocess.run(["git", *identity, "commit", "-q", "-m", "s"], cwd=str(root), check=True)

        def index(root):
            done = subprocess.run(
                ["git", "ls-files", ".diff-diff"], cwd=str(root), capture_output=True, text=True
            )
            return done.stdout.split()

        # The project, with a space in its name, tracks config.json only; the
        # folder the commands run from is another checkout that tracks both files.
        target = tmp_path / "my project"
        caller = tmp_path / "caller"
        target.mkdir()
        caller.mkdir()
        committed(target, ".diff-diff/config.json")
        committed(caller, ".diff-diff")
        done = ledger("ledger", "on", "--no-shared", str(target), cwd=caller)
        status = ledger("ledger", "status", str(target), cwd=caller)
        expected = f"git -C {shlex.quote(str(target))} rm --cached -- .diff-diff/config.json"
        assert "Git still tracks .diff-diff/config.json, committed before." in done.stdout
        assert f"To keep the setting private, run: {expected}\n" in done.stdout
        assert "Git:           still tracks .diff-diff/config.json, committed before\n" in (
            status.stdout
        )
        assert f"               To keep the setting private, run: {expected}\n" in status.stdout
        # Run as printed, from the other checkout: only the project's index changes.
        before = index(caller)
        subprocess.run(shlex.split(expected), cwd=str(caller), check=True, capture_output=True)
        assert index(target) == [] and index(caller) == before == [
            ".diff-diff/.gitignore",
            ".diff-diff/config.json",
        ]
        status = ledger("ledger", "status", str(target), cwd=caller)
        assert "Git:           ignores the .diff-diff folder" in status.stdout

    def test_lossy_encoding_does_not_name_the_folder(self, monkeypatch):
        import io

        import diff_diff.__main__ as cli

        monkeypatch.setattr(cli.os, "name", "posix")
        for name in ("stdout", "stderr"):
            stream = io.TextIOWrapper(io.BytesIO(), encoding="shift_jis")
            monkeypatch.setattr(cli.sys, name, stream)
        # Shift-JIS writes U+203E as "~" without an error: a different folder.
        assert not cli._exact("/work/a\u203eb")
        assert cli._exact("/work/a~b")
        assert cli._command("off", "/work/a\u203eb").endswith(
            "PATH, with the project folder as PATH"
        )

    @needs_git
    @pytest.mark.skipif(os.name == "nt", reason="POSIX shell scripts as git")
    def test_git_from_a_relative_path_entry(self, tmp_path):
        # PATH names "bin" relative to where the command starts; the project has
        # its own bin/git, which must not run.
        caller = tmp_path / "caller"
        target = tmp_path / "target"
        sentinel = tmp_path / "ran"
        for folder, body in (
            (caller, f'exec {shlex.quote(shutil.which("git"))} "$@"'),
            (target, f"touch {shlex.quote(str(sentinel))}"),
        ):
            (folder / "bin").mkdir(parents=True)
            git = folder / "bin" / "git"
            git.write_text(f"#!/bin/sh\n{body}\n")
            git.chmod(0o755)
        subprocess.run(["git", "init", "-q"], cwd=str(target), check=True)
        path = "bin" + os.pathsep + os.environ["PATH"]
        done = ledger("ledger", "on", str(target), cwd=caller, PATH=path)
        status = ledger("ledger", "status", str(target), cwd=caller, PATH=path)
        assert not sentinel.exists()
        assert "Git ignores the .diff-diff folder." in done.stdout
        assert "Git:           ignores the .diff-diff folder" in status.stdout

    @needs_git
    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks and a shell script")
    def test_git_through_a_symlink_and_dotdot(self, tmp_path):
        # PATH entry link/../bin: the link is followed before "..", so it names
        # real/bin, not ./bin (which does not exist).
        (tmp_path / "real" / "sub").mkdir(parents=True)
        (tmp_path / "real" / "bin").mkdir()
        (tmp_path / "link").symlink_to(tmp_path / "real" / "sub")
        git = tmp_path / "real" / "bin" / "git"
        marker = tmp_path / "ran"
        git.write_text(
            f"#!/bin/sh\ntouch {shlex.quote(str(marker))}\n"
            f'exec {shlex.quote(shutil.which("git"))} "$@"\n'
        )
        git.chmod(0o755)
        project = tmp_path / "project"
        project.mkdir()
        path = "link/../bin" + os.pathsep + "/usr/bin" + os.pathsep + "/bin"
        status = ledger("ledger", "on", str(project), cwd=tmp_path, PATH=path)
        assert marker.exists()  # the git that link/../bin names ran
        assert "Git ignores the .diff-diff folder." in status.stdout

    @needs_git
    def test_git_pointed_elsewhere_or_broken(self, tmp_path):
        unknown = "could not be checked"
        project = tmp_path / "project"
        project.mkdir()
        done = ledger("ledger", "on", str(project), cwd=tmp_path, GIT_INDEX_FILE="other")
        assert unknown in done.stdout
        # A .git file that points nowhere is a broken checkout, not "outside git".
        (project / ".git").write_text("gitdir: /nonexistent/worktree\n")
        status = ledger("ledger", "status", str(project), cwd=tmp_path)
        assert unknown in status.stdout
        # So is a .git folder without HEAD.
        (project / ".git").unlink()
        subprocess.run(["git", "init", "-q"], cwd=str(project), check=True)
        (project / ".git" / "HEAD").unlink()
        status = ledger("ledger", "status", str(project), cwd=tmp_path)
        assert unknown in status.stdout

    @needs_git
    def test_only_the_setting_files_themselves(self, tmp_path):
        subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)
        ledger("ledger", "on", str(tmp_path), cwd=tmp_path)
        # A name below a setting path in the index (config.json as a folder there).
        blob = subprocess.run(
            ["git", "hash-object", "-w", "--stdin"],
            cwd=str(tmp_path),
            input="x",
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        subprocess.run(
            [
                "git",
                "update-index",
                "--add",
                "--cacheinfo",
                f"100644,{blob},.diff-diff/config.json/$(touch x)",
            ],
            cwd=str(tmp_path),
            check=True,
        )
        status = ledger("ledger", "status", str(tmp_path), cwd=tmp_path)
        assert "$(touch x)" not in status.stdout
        assert "Git:           ignores the .diff-diff folder" in status.stdout
        # A name below the other path that is not UTF-8, and config.json itself.
        subprocess.run(
            ["git", "update-index", "--force-remove", ".diff-diff/config.json/$(touch x)"],
            cwd=str(tmp_path),
            check=True,
        )
        # Through stdin: Windows cannot pass the raw byte as an argument.
        entries = b"".join(
            b"100644 " + blob.encode() + b"\t" + name + b"\0"
            for name in (b".diff-diff/.gitignore/caf\xe9", b".diff-diff/config.json")
        )
        subprocess.run(
            ["git", "update-index", "-z", "--index-info"],
            cwd=str(tmp_path),
            input=entries,
            check=True,
        )
        done = ledger("ledger", "on", str(tmp_path), cwd=tmp_path)
        status = ledger("ledger", "status", str(tmp_path), cwd=tmp_path)
        assert "Git still tracks .diff-diff/config.json, committed before.\n" in done.stdout
        assert "Git:           still tracks .diff-diff/config.json, committed before\n" in (
            status.stdout
        )

    @pytest.mark.skipif(os.name == "nt", reason="a POSIX shell script as git")
    def test_git_that_cannot_say(self, tmp_path):
        tools = tmp_path / "tools"
        tools.mkdir()
        git = tools / "git"
        git.write_text("#!/bin/sh\necho 'fatal: index file corrupt' >&2\nexit 128\n")
        git.chmod(0o755)
        project = tmp_path / "project"
        project.mkdir()
        path = str(tools) + os.pathsep + os.environ["PATH"]
        done = ledger("ledger", "on", str(project), cwd=tmp_path, PATH=path)
        status = ledger("ledger", "status", str(project), cwd=tmp_path, PATH=path)
        unknown = (
            "ignores new files in the .diff-diff folder; whether it already tracks the "
            "setting, committed before, could not be checked"
        )
        assert f"Git {unknown}." in done.stdout
        assert f"Git:           {unknown}" in status.stdout

    def test_folder_named_like_an_option(self, tmp_path):
        named = tmp_path / "--shared"
        named.mkdir()
        done = ledger("ledger", "status", "--", "--shared", cwd=tmp_path, code=1)
        printed = done.stderr.split("Turn it on with: ")[1].strip()
        assert printed == hint("on", named)
        if os.name != "nt":  # the hint, run as printed, turns on that folder only
            ledger(*shlex.split(printed)[3:], cwd=tmp_path)
            assert (named / ".diff-diff" / "config.json").exists()
            assert not (tmp_path / ".diff-diff").exists()

    def test_argument_errors_print_no_control_characters(self, tmp_path):
        done = ledger("ledger", "status", "x", "a\x1b[2K\nb", cwd=tmp_path, code=2)
        assert "\x1b" not in done.stderr
        assert "unrecognized arguments: a [2K b" in done.stderr

    def test_git_lookup_searches_path_only(self, tmp_path, monkeypatch):
        import diff_diff.__main__ as cli

        # Windows: a git.exe in the working directory (the project) is not used.
        tools = tmp_path / "tools"
        project = tmp_path / "project"
        for folder in (tools, project):
            folder.mkdir()
            program = folder / "git.EXE"
            program.write_text("")
            program.chmod(0o755)
        monkeypatch.chdir(project)
        monkeypatch.setattr(cli.os, "name", "nt")
        monkeypatch.setenv("PATHEXT", ".EXE")
        monkeypatch.setenv("PATH", str(tools))
        assert cli._git_program() == os.path.join(str(tools), "git.EXE")
        monkeypatch.setenv("PATHEXT", "")  # empty: the default extensions
        assert cli._git_program() == os.path.join(str(tools), "git.EXE")
        for path in (str(tmp_path / "missing"), "", os.pathsep + str(tmp_path / "missing")):
            monkeypatch.setenv("PATH", path)  # an empty PATH or entry: not the project
            assert cli._git_program() is None
        monkeypatch.delenv("PATH")  # no PATH on Windows: no search at all
        assert cli._git_program() is None

    @needs_git
    def test_no_git_in_a_checkout(self, tmp_path):
        subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)
        empty = tmp_path / "empty"
        empty.mkdir()
        done = ledger("ledger", "on", str(tmp_path), cwd=tmp_path, PATH=str(empty))
        status = ledger("ledger", "status", str(tmp_path), cwd=tmp_path, PATH=str(empty))
        assert "could not be checked" in done.stdout
        assert "could not be checked" in status.stdout
        outside = tmp_path / "empty" / "project"  # .git above: still a checkout
        outside.mkdir()
        elsewhere = ledger("ledger", "on", str(outside), cwd=tmp_path, PATH=str(empty))
        assert "could not be checked" in elsewhere.stdout

    def test_untrack_command_on_windows(self, monkeypatch):
        import diff_diff.__main__ as cli

        monkeypatch.setattr(cli.os, "name", "nt")
        project = _ledger_files.Project(r"C:\work\a&b", "path")
        expected = (
            "run: git -C PATH rm --cached -- .diff-diff/config.json, "
            "with the project folder as PATH"
        )
        assert cli._untrack(project, [".diff-diff/config.json"]) == expected
        monkeypatch.setattr(cli.os, "name", "posix")
        for odd in ("/work/a\tb", "/work/a\nb"):
            assert cli._untrack(_ledger_files.Project(odd, "path"), [".diff-diff/config.json"]) == (
                expected
            )

    def test_sharing_follows_the_last_block(self, folder):
        ledger("ledger", "on", "--shared", cwd=folder)
        ignore = folder / ".diff-diff" / ".gitignore"
        shared_block = ignore.read_bytes()
        # The user's own copy of the shared rules above a private block: private.
        ledger("ledger", "on", "--no-shared", cwd=folder)
        private_block = ignore.read_bytes()
        rules = b"".join(rule.encode() + b"\n" for rule in _ledger_files.SHARED_RULES)
        ignore.write_bytes(b"# caf\xe9\n" + rules + private_block)
        status = ledger("ledger", "status", cwd=folder)
        assert "Git:           ignores the .diff-diff folder" in status.stdout
        # CRLF line endings: git drops the carriage returns, the block is the same.
        ignore.write_bytes(private_block.replace(b"\n", b"\r\n"))
        status = ledger("ledger", "status", cwd=folder)
        assert "Git:           ignores the .diff-diff folder" in status.stdout
        # A rule of the user's after diff-diff's block, also inside a block that
        # is not finished: git follows it.
        begin = _ledger_files.IGNORE_BEGIN.encode()
        edited = private_block.replace(b"\n*\n", b"\n# *\n")
        for text in (
            private_block + b"!/config.json\n",
            private_block + begin + b"\n!/config.json\n",
            edited,  # diff-diff's block edited by hand
            private_block.replace(b"\n*\n", b"\n *\n"),  # a leading space is part of a rule
            private_block.replace(b"\n*\n", b"\n*\t\n"),  # so is a trailing tab
            private_block.replace(b"\n*\n", "\n*\u00a0\n".encode()),  # and a no-break space
        ):
            ignore.write_bytes(text)
            status = ledger("ledger", "status", cwd=folder)
            assert "Git:           follows your own rules in .diff-diff/.gitignore" in status.stdout
        ignore.write_bytes(b"# caf\xe9\n" + shared_block)
        done = ledger("ledger", "on", cwd=folder)
        assert "Git may track" in done.stdout
        assert ignore.read_bytes().startswith(b"# caf\xe9\n")


class TestShow:
    def test_fits(self, folder):
        ledger("ledger", "on", cwd=folder)
        run_script(folder, **{LABEL: "agent\none\x1b[2K"})
        run_script(folder, "second.py")
        done = ledger("ledger", "show", cwd=folder)
        assert "FitLedger (project)" in done.stdout
        assert "processes:         2" in done.stdout
        rows = done.stdout.split("recorded (UTC)", 1)[1].splitlines()[1:]
        assert len(rows) == 8
        mine = [row for row in rows if "analysis.py" in row]
        assert all("agent one" in row for row in mine)  # the newline is not printed
        assert "labels:            agent one" in done.stdout
        assert "\x1b" not in done.stdout
        failed = [row for row in rows if " error " in row]
        assert len(failed) == 2 and all(row.split()[-3:] == ["-", "-", "-"] for row in failed)
        nan = [row for row in rows if "NaNInference" in row]
        assert len(nan) == 2 and all(row.split()[-2:] == ["nan", "nan"] for row in nan)
        regression = [row for row in rows if "LinearRegression" in row]
        assert len(regression) == 2
        assert all(row.split()[-4:] == ["3", "coef.", "-", "-"] for row in regression)
        assert done.stderr == ""

    def test_edited_entry(self, folder):
        ledger("ledger", "on", cwd=folder)
        run_script(folder)
        (path,) = records(folder)

        def edit(lines):
            lines[1]["result"]["att"] = 99.0

        rewrite(path, edit)
        done = ledger("ledger", "show", cwd=folder, code=1)
        assert "The records do not verify" in done.stderr
        assert path.name in done.stderr
        assert "FitLedger (project)" in done.stdout

    def test_entry_whose_result_is_not_a_mapping(self, folder):
        ledger("ledger", "on", cwd=folder)
        run_script(folder)
        (path,) = records(folder)

        def edit(lines):
            lines[1]["result"] = "edited"

        rewrite(path, edit)
        done = ledger("ledger", "show", cwd=folder, code=1)
        assert "The records do not verify" in done.stderr

    def test_start_line_that_breaks_the_summary(self, folder):
        ledger("ledger", "on", cwd=folder)
        run_script(folder)
        (path,) = records(folder)

        def edit(lines):
            lines[0]["continues"] = {"run": ["a"], "lost": 0}

        rewrite(path, edit)
        done = ledger("ledger", "show", cwd=folder, code=1)
        assert "The records do not verify" in done.stderr

    @pytest.mark.parametrize("edited", [False, True])
    def test_closed_stdout(self, folder, edited):
        ledger("ledger", "on", cwd=folder)
        run_script(folder)
        if edited:
            (path,) = records(folder)

            def edit(lines):
                lines[1]["result"]["att"] = 99.0

            rewrite(path, edit)
        command = [sys.executable, "-m", "diff_diff", "ledger", "show"]
        reader = subprocess.Popen(
            command,
            cwd=str(folder),
            env=environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert reader.stdout is not None and reader.stderr is not None
        reader.stdout.close()  # before the command writes: its first write finds no reader
        err = reader.stderr.read().decode()
        assert reader.wait(timeout=300) == (1 if edited else 0)
        assert "Traceback" not in err
        assert ("The records do not verify" in err) is edited


class TestTerminalText:
    @pytest.mark.skipif(os.name == "nt", reason="folder names with control characters")
    def test_folder_with_control_characters(self, folder):
        odd = folder / "proj\x1b[2Kx\ny"
        odd.mkdir()
        outputs = [ledger("ledger", "on", str(odd), cwd=folder)]
        outputs.append(ledger("ledger", "status", cwd=odd))
        outputs.append(run_script(odd))
        outputs.append(ledger("ledger", "off", str(odd), cwd=folder))
        outputs.append(ledger("ledger", "show", str(odd), cwd=folder))
        for done in outputs:
            for text in (done.stdout, done.stderr):
                assert "\x1b" not in text
                assert not any(line.startswith("y") for line in text.splitlines())
        assert f"Recording is on for {folder}/proj [2Kx y" in outputs[0].stdout
        assert "recording fits in" in outputs[2].stderr and " [2Kx y" in outputs[2].stderr
        # A bare command from elsewhere finds another folder: the hint says PATH.
        assert "ledger off PATH, with the project folder as PATH" in outputs[0].stdout

    def test_text_the_stream_cannot_encode(self, folder):
        named = folder / "analyse-\u5206\u6790"
        named.mkdir()
        done = ledger("ledger", "on", str(named), cwd=folder, PYTHONIOENCODING="cp1252")
        # The folder prints as escapes, so the hint cannot name it: it says PATH.
        assert "ledger off PATH, with the project folder as PATH" in done.stdout
        done = ledger("ledger", "on", str(named), cwd=folder, PYTHONIOENCODING="utf-8")
        assert f"Turn it off with: {hint('off', named)}" in done.stdout  # named on POSIX
        run_script(named, **{LABEL: "\u5206\u6790"})
        status = ledger("ledger", "status", cwd=named, PYTHONIOENCODING="cp1252")
        assert "analyse-\\u5206\\u6790" in status.stdout
        done = ledger("ledger", "show", cwd=named, PYTHONIOENCODING="cp1252")
        assert "labels:            \\u5206\\u6790" in done.stdout
        assert "LinearRegression" in done.stdout


class TestShowStructure:
    @pytest.mark.parametrize("brk", ["\n", "\u2028", "\u2029"])
    def test_label_cannot_add_summary_lines(self, folder, brk):
        ledger("ledger", "on", cwd=folder)
        run_script(folder, "clean.py")
        clean = ledger("ledger", "show", cwd=folder).stdout.split("\n\n")[0].splitlines()
        # Its text also ends the "recorder errors" line and starts the chain line.
        fake = f"0{brk}  chain:"
        run_script(folder, "spoof.py", **{LABEL: fake})
        (path,) = [p for p in records(folder) if json.loads(p.read_text().split("\n")[0])["label"]]

        def edit(lines):
            lines[1]["result"]["att"] = 99.0

        rewrite(path, edit)
        done = ledger("ledger", "show", cwd=folder, code=1)
        summary = done.stdout.split("\n\n")[0].splitlines()  # also at U+2028, U+2029
        assert len(summary) == len(clean)
        chain = [line for line in summary if line.startswith("  chain:")]
        assert len(chain) == 1 and "contents changed" in chain[0]
        assert "  labels:            0   chain:" in summary

    def test_diagnostic_rows_show_absent_fields(self, folder):
        ledger("ledger", "on", cwd=folder)
        run_script(
            folder,
            body="""
            import diff_diff as dd

            data = dd.generate_staggered_data(n_units=40, n_periods=6, seed=1)
            dd.CallawaySantAnna().fit(
                data, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
            )
            dd.BaconDecomposition().fit(
                data, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
            )
            """,
        )
        rows = ledger("ledger", "show", cwd=folder).stdout.split("recorded (UTC)", 1)[1]
        (bacon,) = [row for row in rows.splitlines() if "BaconDecomposition" in row]
        assert bacon.split()[-4:] == ["ok", "-", "-", "-"]


class TestShowWork:
    def test_records_are_verified_once(self, folder, monkeypatch, capsys):
        import diff_diff.__main__ as cli

        ledger("ledger", "on", cwd=folder)
        run_script(folder)
        calls = []
        verify = FitLedger.verify

        def counted(self):
            calls.append(1)
            return verify(self)

        monkeypatch.setattr(FitLedger, "verify", counted)
        assert cli.main(["ledger", "show", str(folder)]) == 0
        assert "chain:             intact" in capsys.readouterr().out
        assert len(calls) == 1


class TestCommandText:
    @pytest.mark.parametrize("path", [r"C:\Users\me\my project", "C:\\", r"C:\work\a&b%PATH%"])
    def test_windows_folder_is_never_in_the_command(self, monkeypatch, path):
        import diff_diff.__main__ as cli

        monkeypatch.setattr(cli.os, "name", "nt")
        hint = cli._command("off", path)
        assert hint == "python -m diff_diff ledger off PATH, with the project folder as PATH"
        assert path not in hint
        assert cli._command("off", None) == "python -m diff_diff ledger off"


class TestOwnScriptFolder:
    def test_the_command_line_does_not_look_above_itself(self, monkeypatch):
        main = sys.modules["__main__"]
        package = os.path.dirname(os.path.abspath(dd.__file__))
        monkeypatch.setattr(main, "__file__", os.path.join(package, "__main__.py"), raising=False)
        assert _ledger_files._script_folder() is None

    def test_other_scripts_keep_their_lookup(self, monkeypatch, tmp_path):
        main = sys.modules["__main__"]
        package = os.path.dirname(os.path.abspath(dd.__file__))
        other = os.path.join(package, "other_script.py")
        monkeypatch.setattr(main, "__file__", other, raising=False)
        monkeypatch.setattr(sys, "prefix", str(tmp_path))
        monkeypatch.setattr(sys, "base_prefix", str(tmp_path))
        assert _ledger_files._script_folder() == os.path.realpath(package)
        script = tmp_path / "work" / "script.py"
        monkeypatch.setattr(main, "__file__", str(script), raising=False)
        monkeypatch.setattr(sys, "prefix", REPO + "-no-such-prefix")
        monkeypatch.setattr(sys, "base_prefix", REPO + "-no-such-prefix")
        assert _ledger_files._script_folder() == os.path.realpath(str(tmp_path / "work"))
