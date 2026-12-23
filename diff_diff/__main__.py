"""
The diff-diff command line: ``python -m diff_diff ledger on|off|show|status``.

Turns the project ledger on and off and reads it from a terminal, as
:meth:`FitLedger.project_on`, :meth:`FitLedger.project_off` and
:meth:`FitLedger.from_project` do from Python. Results go to stdout, problems
to stderr. Exit codes: 0 done, 1 no project ledger or a problem with it, 2
wrong arguments.
"""

import argparse
import math
import numbers
import os
import shlex
import subprocess
import sys
from typing import Any, List, NoReturn, Optional

from diff_diff import _ledger_files
from diff_diff.fit_ledger import FitLedger

PROG = "python -m diff_diff"
# Control characters, line separators and bidirectional overrides print as
# spaces: record files are text anyone could have edited, and folder names
# can hold them too.
_CONTROL = _ledger_files._CONTROL
_FOUND = {
    "path": "the folder given",
    "variable": f"named by {_ledger_files.VARIABLE}",
    "working directory": "found from the working directory",
    "script": "found from the running script",
}


class _Failure(Exception):
    """A problem to report on stderr, with exit code 1."""


class _Closed(Exception):
    """The reader of stdout went away; ``code`` is the exit code to keep."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


class _Parser(argparse.ArgumentParser):
    """An argument parser whose error messages, which repeat the arguments (a
    folder name among them), print control characters as spaces."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: error: {_safe(message)}\n")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog=PROG,
        description="diff-diff from a terminal. Nothing leaves the machine.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    commands.required = True
    ledger = commands.add_parser(
        "ledger",
        help="the project ledger: a record of the fits of every process in a project",
        description=(
            "The project ledger records the fits of every Python process in a project that "
            "imports diff-diff, once the user turns it on. It is off by default."
        ),
    )
    actions = ledger.add_subparsers(dest="action", metavar="ACTION")
    actions.required = True
    path_help = (
        "the project folder (default: the folder DIFF_DIFF_LEDGER names, else the project "
        "at or above the working directory)"
    )
    on = actions.add_parser(
        "on",
        help="turn recording on for a project",
        description=(
            "Turn recording on for a project. Without PATH and without an existing project, "
            "the project is created at the root of the git checkout (the main one for a "
            "worktree), else in the working directory."
        ),
    )
    on.add_argument("path", nargs="?", metavar="PATH", help=path_help)
    on.add_argument(
        "--shared",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "let git track the setting (never the records), or with --no-shared keep it out "
            "of git; by default an existing project keeps what it has and a new one is not "
            "shared"
        ),
    )
    for name, text in (
        ("off", "turn recording off for a project; the records are kept"),
        ("show", "list every fit recorded in a project, from all its processes"),
        ("status", "say which project is in use and whether it records"),
    ):
        command = actions.add_parser(name, help=text, description=text[0].upper() + text[1:] + ".")
        command.add_argument("path", nargs="?", metavar="PATH", help=path_help)
    return parser


def _out(text: str = "") -> None:
    # Paths and record texts are made safe where they are put in; this keeps
    # any control character that is left off the terminal, line breaks aside.
    sys.stdout.write("\n".join(_safe(line) for line in text.split("\n")) + "\n")


def _err(text: str) -> None:
    sys.stderr.write(_safe(text) + "\n")  # each message is one line


def _safe(text: str) -> str:
    """``text`` with control characters, line breaks included, as spaces."""
    return _CONTROL.sub(" ", text)


def _exact(path: str) -> bool:
    """Whether a command can name ``path`` so that the shell gets it back exactly:
    POSIX quoting (no quoting suits every Windows shell), no control characters
    (printed as spaces), and a path the encoding of the output gives back as it
    is (others print as escapes, and some encodings swap characters)."""
    if os.name == "nt" or _CONTROL.search(path):
        return False
    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, "encoding", None) or "utf-8"
        try:
            if path.encode(encoding).decode(encoding) != path:
                return False
        except (UnicodeError, LookupError):
            return False
    return True


# How a hint ends when it cannot name the folder; the message around it does.
_AS_PATH = ", with the project folder as PATH"


def _command(action: str, path: Optional[str]) -> str:
    """The command for ``action``, with the folder when ``path`` is given and can
    be named exactly (``_exact``); else it says PATH."""
    command = f"{PROG} ledger {action}"
    if path is None:
        return command
    if _exact(path):
        return f"{command} {shlex.quote(path)}"
    return f"{command} PATH{_AS_PATH}"


def _next_command(action: str, project: _ledger_files.Project) -> str:
    """The command for ``action`` on ``project``: with its folder, unless the
    same command without one finds this project."""
    try:
        found = _ledger_files.find(None)
    except OSError:
        found = None
    same = found is not None and found.root == project.root
    return _command(action, None if same else project.root)


def _require(path: Optional[str]) -> _ledger_files.Project:
    try:
        return _ledger_files.require(path)
    except FileNotFoundError:
        # The hint names the full path: one starting with "-" would be an option.
        full = os.path.abspath(os.path.expanduser(path)) if path is not None else None
        where = f" at {full}" if full is not None else ""
        raise _Failure(
            f"No project ledger found{where}. Turn it on with: {_command('on', full)}"
        ) from None


def _shared(project: _ledger_files.Project) -> Optional[bool]:
    """Whether the project's ignore file lets git track the setting: diff-diff's
    last complete block decides, as it comes last. None when there is no such
    block, it was edited, or rules of the user's come after it: then git
    follows those."""
    try:
        with open(project.ignore, encoding="utf-8", errors="surrogateescape", newline="") as handle:
            # Git drops a carriage return at the end of a line, then trailing
            # spaces (only spaces); the rest is part of the rule.
            lines = [
                (line[:-1] if line.endswith("\r") else line).rstrip(" ")
                for line in handle.read().split("\n")
            ]
    except OSError:
        return None
    block: Optional[List[str]] = None
    last: Optional[List[str]] = None
    after: List[str] = []  # the user's rules after diff-diff's last block
    for line in lines:
        if line.strip() == _ledger_files.IGNORE_BEGIN:
            if block is not None:  # a block without its end: the user's lines
                after.extend(rule for rule in block if rule and not rule.startswith("#"))
            block = []
        elif block is not None and line.strip() == _ledger_files.IGNORE_END:
            last, block, after = block, None, []
        elif block is not None:
            block.append(line)
        elif line and not line.startswith("#"):
            after.append(line)
    if block is not None:
        after.extend(rule for rule in block if rule and not rule.startswith("#"))
    if after or last is None:
        return None
    if tuple(last) == tuple(_ledger_files.SHARED_RULES):
        return True
    if tuple(last) == tuple(_ledger_files.PRIVATE_RULES):
        return False
    return None  # a block edited by hand


_SETTING_FILES = (".diff-diff/config.json", ".diff-diff/.gitignore")


# Variables that point git at another repository or index than the folder's.
_GIT_REDIRECTS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")


def _git_marker(folder: str) -> bool:
    """Whether ``folder`` or a folder above it holds a .git entry."""
    while True:
        if os.path.lexists(os.path.join(folder, ".git")):
            return True
        parent = os.path.dirname(folder)
        if parent == folder:
            return False
        folder = parent


def _git_program() -> Optional[str]:
    """The git that PATH names, as an absolute path (the command runs git in
    the project folder). Only the PATH entries are searched: on Windows,
    ``shutil.which`` would look in the working directory first."""
    path = os.environ.get("PATH")
    if os.name == "nt":
        extensions = (os.environ.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD").split(";")
        names = ["git" + ext for ext in extensions if ext]
    else:
        names = ["git"]
        path = os.defpath if path is None else path
    # No PATH on Windows (its default starts with "."), an empty one, or an empty
    # entry: no search in the working directory.
    entries = [entry for entry in (path or "").split(os.pathsep) if entry]
    for entry in entries:
        # A relative entry is relative to the working directory; joined as it
        # is, without collapsing "..".
        folder = os.path.join(os.getcwd(), entry)
        for name in names:
            candidate = os.path.join(folder, name)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def _tracked(project: _ledger_files.Project) -> Optional[List[str]]:
    """The setting files that git already tracks (committed before): empty
    without git or outside a git checkout, None when git cannot say (also when
    a variable of this shell points git at another repository or index)."""
    git = _git_program()
    if git is None:
        # Without git nothing can be checked; outside a checkout nothing is tracked.
        return None if _git_marker(project.root) else []
    if any(name in os.environ for name in _GIT_REDIRECTS):
        return None
    try:
        done = subprocess.run(
            [git, "ls-files", "-z", "--", *_SETTING_FILES],
            cwd=project.root,
            capture_output=True,
            timeout=30,
            env={**os.environ, "LC_ALL": "C"},  # git's messages in English
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode == 0:
        # Only the two files themselves: a pathspec also matches names below
        # it. Bytes, since git gives names as they are, in any encoding.
        names = set(done.stdout.split(b"\0"))
        return [name for name in _SETTING_FILES if name.encode() in names]
    # Outside any checkout, unless a .git marker above says the checkout is
    # there but broken.
    outside = b"not a git repository (or any of the parent directories)"
    return [] if outside in done.stderr and not _git_marker(project.root) else None


def _untrack(project: _ledger_files.Project, tracked: List[str]) -> str:
    """The command that stops git tracking the setting files of ``project``,
    bound to its folder with ``git -C`` wherever it runs: the folder itself when
    it can be named exactly (``_exact``), else PATH."""
    files = " ".join(tracked)  # fixed names under .diff-diff, relative to the folder
    if _exact(project.root):
        return f"run: git -C {shlex.quote(project.root)} rm --cached -- {files}"
    return f"run: git -C PATH rm --cached -- {files}{_AS_PATH}"


def _git_line(project: _ledger_files.Project) -> str:
    """How git treats the project's .diff-diff folder; a second line, with the
    command to run, when git still tracks the setting."""
    shared = _shared(project)
    tracked = _tracked(project) if shared is False else []
    if tracked is None:
        return (
            "ignores new files in the .diff-diff folder; whether it already tracks the "
            "setting, committed before, could not be checked"
        )
    if tracked:
        return (
            f"still tracks {', '.join(tracked)}, committed before\n"
            f"To keep the setting private, {_untrack(project, tracked)}"
        )
    if shared is None:
        return "follows your own rules in .diff-diff/.gitignore"
    if shared:
        return "may track .diff-diff/config.json and .diff-diff/.gitignore, never the records"
    return "ignores the .diff-diff folder"


def _shell_note(project: Optional[_ledger_files.Project]) -> Optional[str]:
    """What DIFF_DIFF_LEDGER in this shell does to processes started from it,
    when that differs from recording to ``project``."""
    variable = _ledger_files.VARIABLE
    if _ledger_files.variable_is_off():
        return f"{variable} is off in this shell: processes started from it are not recorded."
    named = _ledger_files.variable_folder()
    if named is not None and (project is None or named != project.root):
        named_project = _ledger_files.Project(named, "variable")
        try:
            records = named_project.exists() and _ledger_files.read_setting(named_project).recording
        except OSError:
            records = False
        if records:
            return (
                f"{variable} in this shell names {named}: processes started from it record there."
            )
        return (
            f"{variable} in this shell names {named}, where recording is not on: processes "
            "started from it are not recorded."
        )
    return None


def _record_files(project: _ledger_files.Project) -> int:
    """The record files that FitLedger.from_project reads."""
    try:
        names = os.listdir(project.records)
    except FileNotFoundError:
        return 0  # the folder appears with the first recorded fit
    count = 0
    for name in names:
        path = os.path.join(project.records, name)
        if (
            name.endswith(_ledger_files.SUFFIX)
            and not os.path.islink(path)
            and os.path.isfile(path)
        ):
            count += 1
    return count


def _on(path: Optional[str], shared: Optional[bool]) -> int:
    project = _ledger_files.turn_on(path, shared)
    _out(f"Recording is on for {_safe(project.root)}")
    _out(
        "Python processes that work in this project and import diff-diff now record their "
        "fits in .diff-diff/records. A process that is already running and recorded before "
        "resumes at its next fit; one that started while recording was off records after a "
        "restart."
    )
    git, *command = _git_line(project).split("\n")
    _out(f"Git {git}.")
    for line in command:
        _out(line)
    _out(f"Turn it off with: {_next_command('off', project)}")
    note = _shell_note(project)
    if note is not None:
        _err(note)
    return 0


def _off(path: Optional[str]) -> int:
    project = _require(path)
    _ledger_files.turn_off(project.root)
    _out(f"Recording is off for {_safe(project.root)}")
    _out(
        "Processes that are running stop recording before their next fit. The records are "
        f"kept: {_next_command('show', project)}"
    )
    return 0


def _status(path: Optional[str]) -> int:
    project = _ledger_files.find(path)
    if project is None:
        if path is not None:
            where = f"at {os.path.abspath(os.path.expanduser(path))}"
        else:
            named = _ledger_files.variable_folder()
            if named is not None:
                where = f"at {named} (named by {_ledger_files.VARIABLE})"
            else:
                where = f"at or above {os.getcwd()}"
        note = _shell_note(None)
        if note is not None:
            _err(note)
        full = os.path.abspath(os.path.expanduser(path)) if path is not None else None
        raise _Failure(f"No project ledger found {where}. Turn it on with: {_command('on', full)}")
    setting = _ledger_files.read_setting(project)
    _out(f"Project:       {_safe(project.root)} ({_FOUND.get(project.how, project.how)})")
    _out(f"Recording:     {'on' if setting.recording else 'off'}")
    git, *command = _git_line(project).split("\n")
    _out(f"Git:           {git}")
    for line in command:
        _out(f"               {line}")
    _out(f"Record files:  {_record_files(project)}")
    note = _shell_note(project)
    if note is not None:
        _err(note)
    return 0


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return _safe(str(value))


def _number(value: Any) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    return "nan" if math.isnan(number) else f"{number:.4g}"


def _fit_lines(ledger: FitLedger) -> List[List[str]]:
    rows = [["recorded (UTC)", "script", "label", "class", "status", "att", "se", "p-value"]]
    frame = ledger.to_dataframe()
    for row, entry in zip(frame.to_dict("records"), ledger.entries):
        when = _text(row.get("recorded_at"))[:19].replace("T", " ")
        # A field the entry does not hold prints "-"; one it holds as undefined, "nan".
        result = entry.get("result")
        held = result if isinstance(result, dict) else {}

        def field(name: str) -> str:
            return _number(row.get(name)) if name in held else "-"

        if row.get("status") != "ok":
            att = se = p_value = "-"
        else:
            count = row.get("n_coefficients")
            if isinstance(count, numbers.Real) and math.isfinite(count):
                # A vector result has no single att, se or p-value.
                att, se, p_value = f"{round(float(count))} coef.", "-", "-"
            else:
                att, se, p_value = field("att"), field("se"), field("p_value")
        rows.append(
            [
                when,
                _text(row.get("script")),
                _text(row.get("label")),
                _text(row.get("class_name")),
                _text(row.get("status")),
                att,
                se,
                p_value,
            ]
        )
    return rows


def _show(path: Optional[str]) -> int:
    ledger = FitLedger.from_project(_require(path).root)
    problem = ledger.verify()
    code = 0 if problem is None else 1
    # Problems go to stderr first, so that they are seen, and the exit code is
    # kept, also when the reader of stdout goes away (``ledger show | head``).
    if problem is not None:
        _err(f"The records do not verify: {_safe(problem)}")
    try:
        summary: Optional[str] = ledger._summary_text(_safe, problem)
    except Exception as exc:  # noqa: BLE001 - an edited file must not end in a traceback
        _err(f"The summary cannot be shown ({type(exc).__name__}).")
        summary = None
        code = 1
    try:
        rows = _fit_lines(ledger)
    except Exception as exc:  # noqa: BLE001
        _err(f"The fits cannot be listed ({type(exc).__name__}).")
        rows = []
        code = 1
    try:
        if summary is not None:
            _out(summary)
        if len(rows) > 1:
            widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
            _out()
            for row in rows:
                _out("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
        sys.stdout.flush()
    except BrokenPipeError:
        raise _Closed(code) from None
    return code


def main(argv: Optional[List[str]] = None) -> int:
    """Run the command line; returns the exit code."""
    arguments = _parser().parse_args(argv)
    try:
        if arguments.action == "on":
            return _on(arguments.path, arguments.shared)
        if arguments.action == "off":
            return _off(arguments.path)
        if arguments.action == "show":
            return _show(arguments.path)
        return _status(arguments.path)
    except _Failure as exc:
        _err(str(exc))
        return 1
    except FileNotFoundError as exc:
        _err(str(exc))
        return 1
    except OSError as exc:  # LedgerFolderError included
        _err(str(exc) or type(exc).__name__)
        return 1


def _run() -> int:
    # A character the stream cannot encode (a label on a cp1252 stream) prints
    # as an escape rather than ending the command.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="backslashreplace")
            except (OSError, ValueError):
                pass
    try:
        code = main()
        sys.stdout.flush()
    except (BrokenPipeError, _Closed) as exc:
        # The reader of stdout went away (``ledger show | head``): end quietly,
        # with the exit code of what the command found.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return exc.code if isinstance(exc, _Closed) else 0
    return code


if __name__ == "__main__":
    sys.exit(_run())
