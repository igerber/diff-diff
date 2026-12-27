"""The command line: ``python -m diff_diff ledger on|off|show|report|status``.

The commands run as real processes in temporary folders, with the suite's and
this session's ledger variables removed from their environment.
"""

import errno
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
        committed = (
            "Files already in git's index (committed or staged) stay there; in the "
            'project folder, git ls-files -- ":(icase).diff-diff" lists them.'
        )
        assert f"Git ignores new files in the .diff-diff folder. {committed}\n" in done.stdout
        assert "python -m diff_diff ledger off" in done.stdout
        assert done.stderr == ""
        assert config(folder)["recording"] is True

        status = ledger("ledger", "status", cwd=folder)
        assert f"Project:       {folder} (found from the working directory)" in status.stdout
        assert "Recording:     on" in status.stdout
        assert (
            f"Git:           ignores new files in the .diff-diff folder\n               {committed}\n"
            in (status.stdout)
        )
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

    @needs_git
    def test_printed_git_command_lists_indexed_files_in_any_case(self, tmp_path):
        subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)
        subprocess.run(["git", "config", "core.ignorecase", "true"], cwd=str(tmp_path), check=True)
        blob = subprocess.run(
            ["git", "hash-object", "-w", "--stdin"],
            cwd=str(tmp_path),
            input="x",
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        indexed = [".Diff-Diff/Config.json", ".Diff-Diff/records/example.jsonl"]
        for name in indexed:
            subprocess.run(
                ["git", "update-index", "--add", "--cacheinfo", f"100644,{blob},{name}"],
                cwd=str(tmp_path),
                check=True,
            )
        for args in (["on", "--no-shared"], ["on", "--shared"], ["status"]):
            done = ledger("ledger", *args, str(tmp_path), cwd=tmp_path)
            printed = done.stdout.split("in the project folder, ")[1].split(" lists them.")[0]
            listed = subprocess.run(
                shlex.split(printed),
                cwd=str(tmp_path),
                capture_output=True,
                text=True,
                check=True,
            ).stdout.split()
            assert listed == indexed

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
        assert "Git:           ignores new files in the .diff-diff folder" in status.stdout
        # CRLF line endings: git drops the carriage returns, the block is the same.
        ignore.write_bytes(private_block.replace(b"\n", b"\r\n"))
        status = ledger("ledger", "status", cwd=folder)
        assert "Git:           ignores new files in the .diff-diff folder" in status.stdout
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
        assert [row.split()[0] for row in rows] == [str(number) for number in range(8)]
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

    def test_an_entry_not_made_by_fit_names_its_function(self, folder):
        ledger("ledger", "on", cwd=folder)
        body = """
import warnings
import diff_diff as dd
warnings.simplefilter("ignore")
data = dd.generate_staggered_data(n_units=40, n_periods=8, seed=3)
fitted = dd.event_study(
    data,
    outcome="outcome",
    unit="unit",
    time="period",
    first_treat="first_treat",
    estimator="CallawaySantAnna",
)
dd.PreTrendsPower().power_at(fitted, M=0.2)
dd.PreTrendsPower().fit(fitted)
"""
        run_script(folder, body=body)
        done = ledger("ledger", "show", cwd=folder)
        rows = done.stdout.split("recorded (UTC)", 1)[1].splitlines()[1:]
        assert "CallawaySantAnna (event_study)" in rows[0]
        assert "PreTrendsPower (PreTrendsPower.power_at)" in rows[1]
        assert rows[1].split()[-4:] == ["ok", "-", "-", "-"]
        assert "PreTrendsPower" in rows[2] and "(" not in rows[2]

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

    @pytest.mark.parametrize("unbuffered", [False, True])
    @pytest.mark.parametrize(
        "args, code, recording",
        [
            (("on",), 0, True),
            (("off",), 0, False),
            (("status",), 0, True),
            (("show",), 0, True),
            (("show", "edited"), 1, True),
            (("show", "--help"), 0, True),
            (("report",), 0, True),
            (("report", "edited"), 1, True),
            (("report", "--help"), 0, True),
        ],
    )
    def test_closed_stdout(self, folder, args, code, recording, unbuffered):
        # Whether the pipe error comes at a write (``-u``) or at the last flush,
        # the command finishes and keeps the exit code of what it did: ``on`` and
        # ``off`` report the setting they saved.
        ledger("ledger", "on", cwd=folder)
        run_script(folder)
        if args == ("on",):
            ledger("ledger", "off", cwd=folder)  # so that ``on`` has a setting to save
        edited = "edited" in args
        if edited:
            (path,) = records(folder)

            def edit(lines):
                lines[1]["result"]["att"] = 99.0

            rewrite(path, edit)
            args = args[:1]
        flags = ["-u"] if unbuffered else []
        command = [sys.executable, *flags, "-m", "diff_diff", "ledger", *args]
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
        assert reader.wait(timeout=300) == code, err
        assert "Traceback" not in err and "Exception ignored" not in err
        assert ("The records do not verify" in err) is edited
        project = _ledger_files.find(str(folder))
        assert project is not None
        assert _ledger_files.read_setting(project).recording is recording

    @pytest.mark.skipif(os.name == "nt", reason="closes descriptor 1 in the child")
    @pytest.mark.parametrize("args, code", [(("--help",), 0), (("bogus",), 2)])
    def test_without_stdout(self, folder, args, code):
        # Started with stdout closed (``1>&-``), Python has no sys.stdout: the
        # parser's exit codes stay.
        done = subprocess.run(
            [sys.executable, "-m", "diff_diff", "ledger", *args],
            cwd=str(folder),
            env=environment(),
            stderr=subprocess.PIPE,
            preexec_fn=lambda: os.close(1),
            timeout=300,
        )
        err = done.stderr.decode()
        assert done.returncode == code, err
        assert "Traceback" not in err

    def test_each_run_starts_with_its_own_stdout(self, monkeypatch, capsys):
        import diff_diff.__main__ as cli

        monkeypatch.setattr(cli, "_stdout_gone", True)  # as a run with a closed stdout leaves it
        with pytest.raises(SystemExit):
            cli.main(["ledger", "status", "--help"])
        assert "usage:" in capsys.readouterr().out

    def test_reader_gone_on_windows(self, monkeypatch):
        # Windows reports a write to a pipe whose reader closed as EINVAL.
        import diff_diff.__main__ as cli

        einval = OSError(errno.EINVAL, "Invalid argument")
        assert cli._reader_gone(BrokenPipeError())
        monkeypatch.setattr(cli.os, "name", "posix")
        assert not cli._reader_gone(einval)
        monkeypatch.setattr(cli.os, "name", "nt")
        assert cli._reader_gone(einval)
        assert not cli._reader_gone(OSError(errno.ENOSPC, "No space left on device"))

    def test_failed_stderr_write_is_not_a_closed_stdout(self, folder, monkeypatch):
        # A message that cannot be written to stderr ends the command with an
        # error; stdout, which still works, is not redirected.
        import diff_diff.__main__ as cli

        class Gone:
            def write(self, text):
                raise OSError(errno.EINVAL, "Invalid argument")

            def flush(self):
                pass

        redirected = []

        class WindowsOs:  # the module's os, as on Windows, recording dup2
            name = "nt"

            def __getattr__(self, attribute):
                return getattr(os, attribute)

            def dup2(self, *args):
                redirected.append(args)

        missing = str(folder / "missing")
        monkeypatch.setattr(cli.sys, "argv", ["diff_diff", "ledger", "status", missing])
        monkeypatch.setattr(cli.sys, "stderr", Gone())
        monkeypatch.setattr(cli, "os", WindowsOs())
        with pytest.raises(OSError):
            cli._run()
        assert redirected == []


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

    def test_coefficient_count_is_a_whole_number(self):
        import numpy as np
        import pandas as pd

        import diff_diff.__main__ as cli

        class Stub:
            entries = [
                {"result": {"n_coefficients": 10001}},
                {"result": {"att": 2.0, "se": 0.5, "p_value": 0.01}},
            ]

            def to_dataframe(self):
                return pd.DataFrame(
                    {
                        "recorded_at": ["2026-12-22T10:00:00"] * 2,
                        "status": ["ok", "ok"],
                        "n_coefficients": [np.int64(10001), np.nan],
                        "att": [np.nan, 2.0],
                        "se": [np.nan, 0.5],
                        "p_value": [np.nan, 0.01],
                    }
                )

        rows = cli._fit_lines(Stub())
        assert rows[1][-3:] == ["10001 coef.", "-", "-"]
        assert rows[2][-3:] == ["2", "0.5", "0.01"]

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


class TestReport:
    @pytest.fixture
    def two_scripts(self, folder):
        ledger("ledger", "on", cwd=folder)
        run_script(folder, **{LABEL: "wage/a"})
        run_script(folder, "second.py", **{LABEL: "price"})
        return folder

    def test_prints_what_the_method_returns(self, two_scripts):
        done = ledger("ledger", "report", cwd=two_scripts)
        records_read = FitLedger.from_project(str(two_scripts))
        assert done.stdout == records_read.report() + "\n"
        assert done.stderr == ""
        assert ledger("ledger", "report", str(two_scripts), cwd="/").stdout == done.stdout

    def test_options(self, two_scripts):
        args = ["--label", "wage/*", "--label", "none", "--script", "analysis.py"]
        args += ["--since", "2020-01-01", "--presented", "0", "--presented", "1"]
        args += ["--derivation", "Their mean."]
        done = ledger("ledger", "report", *args, cwd=two_scripts)
        expected = FitLedger.from_project(str(two_scripts)).report(
            [0, 1],
            "Their mean.",
            label=["wage/*", "none"],
            script="analysis.py",
            since="2020-01-01",
        )
        assert done.stdout == expected + "\n"
        assert "4 of the 8 recorded are left out" in done.stdout

    @pytest.mark.parametrize(
        "args, message",
        [
            (("--since", "yesterday"), "yesterday"),
            (("--presented", "99"), "99"),
            (("--presented", "2"), "failed"),
            (("--presented", "0", "--label", "price"), "Row 0 is left out"),
            (("--derivation", "Their mean."), "presented"),
            (("--presented", "first"), "usage:"),
        ],
    )
    def test_wrong_arguments(self, two_scripts, args, message):
        done = ledger("ledger", "report", *args, cwd=two_scripts, code=2)
        assert done.stdout == ""
        assert message in done.stderr
        if message != "usage:":
            assert len(done.stderr.splitlines()) == 1

    def test_no_project(self, folder):
        done = ledger("ledger", "report", cwd=folder, code=1)
        assert done.stdout == "" and "Traceback" not in done.stderr

    def test_edited_records(self, two_scripts):
        path = records(two_scripts)[0]

        def edit(lines):
            lines[1]["result"] = 5

        rewrite(path, edit)
        done = ledger("ledger", "report", cwd=two_scripts, code=1)
        assert "The records do not verify" in done.stderr
        assert "### Entries that cannot be read" in done.stdout
        assert "### Specifications" in done.stdout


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
