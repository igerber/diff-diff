"""Files of the project ledger: the folder, the setting, the writer and the reader.

A project records its fits when its ``.diff-diff/config.json`` says so. Each
Python process then writes its own file in ``.diff-diff/records``, one JSON
object per line, chained by digest. ``fit_ledger.py`` decides what is recorded
and turns it into entries; this module only finds the project, writes the
lines and reads them back. Nothing is sent anywhere.

Two rules keep the writes where the user asked for them: a folder is created
only by :func:`turn_on`, and a ledger file or folder that is a link is refused.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import secrets
import stat
import sys
import threading
import weakref
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

FOLDER = ".diff-diff"
CONFIG = "config.json"
IGNORE = ".gitignore"
RECORDS = "records"
SUFFIX = ".jsonl"
_RECORD_NAME = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{16}" + re.escape(SUFFIX))

VARIABLE = "DIFF_DIFF_LEDGER"
LABEL_VARIABLE = "DIFF_DIFF_LEDGER_LABEL"
OFF_VALUES = frozenset({"off", "0", "false", "no"})
# Variable that holds a session ID, and the tool that sets it.
SESSION_VARIABLES = {"CLAUDE_CODE_SESSION_ID": "claude-code"}

# Key of a reference to an earlier entry. Reserved: a key of the user's own that
# starts with "$" is recorded with a second one.
REFERENCE = "$from_entry"
PROJECT_SCHEMA = 1
DEFAULT_LIMIT = 10000
SEEN_FILES = 20
_MAX_TEXT = 200

# The ignore file of records/, and the rules diff-diff keeps in the project's
# ignore file, in a marked block at its end (lines of the user's own stay above).
PRIVATE_IGNORE = "*\n"
IGNORE_BEGIN = "# diff-diff: rules for the project ledger (diff-diff rewrites this block)"
IGNORE_END = "# diff-diff: end"
PRIVATE_RULES = ("*",)
# Shared: only the setting and this file may go to git, even after a "*" of
# the user's own. Anchored ("/"), so files of the same name deeper down keep
# whatever the user's rules say.
SHARED_RULES = ("/records", "!/.gitignore", "!/config.json")

_CREATE = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | os.O_APPEND
    | getattr(os, "O_BINARY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
# No O_CREAT: a file deleted while the process runs is noticed, not recreated.
_APPEND = _CREATE & ~(os.O_CREAT | os.O_EXCL)

# stat.IO_REPARSE_TAG_MOUNT_POINT, which exists only on Windows.
_JUNCTION = 0xA0000003

try:
    # A relative folder in the variable refers to this one.
    _IMPORT_CWD: Optional[str] = os.getcwd()
except OSError:
    _IMPORT_CWD = None


class LedgerFolderError(OSError):
    """The project ledger's folder or setting cannot be used."""


def canonical(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True
    )


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def entry_digest(entry: Dict[str, Any]) -> str:
    """Digest of an entry or line, over everything but the digest itself."""
    return sha256(canonical({key: value for key, value in entry.items() if key != "digest"}))


def unchanged(line: Dict[str, Any]) -> bool:
    """Whether a line of a record file still has the digest it was written with."""
    try:
        return bool(entry_digest(line) == line.get("digest"))
    except (TypeError, ValueError, RecursionError):
        return False


# Lines written while held back (in the fork hook, and while the import starts
# recording), written before the next line or as the next fit starts. Writing
# there could wait on the stream: in the hook, forever if another thread of the
# parent was writing at the fork; at import, while Python's import lock is held.
_HELD: List[str] = []
_HOLDING = False
# True in a forked child (set by the fork hook). The lock of the inherited
# ``sys.stderr`` may be held forever there (by a thread of the parent that was
# writing at the fork), so lines go to its file directly (see ``_write``).
FORKED = False


def hold(holding: bool) -> bool:
    """Hold back lines from now on (True), or no longer (False); returns the
    state before. A recorder's notice held back comes with its first recorded
    fit (see ``Recorder.announce``)."""
    global _HOLDING
    before, _HOLDING = _HOLDING, holding
    return before


def release() -> None:
    """Write the lines held back."""
    while _HELD:
        _write(_HELD.pop(0))


atexit.register(release)  # lines still held back at the exit


def say(text: str) -> None:
    """One line on stderr. Never raises: a notice must not stop a fit or an import."""
    if _HOLDING:
        _HELD.append(text)
        return
    release()
    _write(text)


def direct() -> bool:
    """Whether ``_write`` goes to the file of Python's own stderr, without the
    stream's lock (in a forked child)."""
    stream = sys.stderr
    return FORKED and stream is not None and stream is sys.__stderr__


# Control characters (C0, DEL, C1), line separators and bidirectional
# overrides, which can move or hide text on a terminal: a folder name in a
# notice can hold them.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069]")


def _write(text: str) -> None:
    line = f"diff-diff: {_CONTROL.sub(' ', text)}\n"
    try:
        stream = sys.stderr
        if stream is None:
            return
        if direct():
            # Python's own stream: its file, without its lock (see FORKED).
            data = line.encode(stream.encoding or "utf-8", "backslashreplace")
            fd = stream.fileno()
            while data:
                data = data[os.write(fd, data) :]
            return
        stream.write(line)
        stream.flush()
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Finding the project
# ---------------------------------------------------------------------------


def _is_link(path: str) -> bool:
    """Whether ``path`` is a symbolic link or a Windows directory junction."""
    try:
        status = os.lstat(path)
    except OSError:
        return False
    # ``os.path.isjunction`` needs Python 3.12.
    tag = getattr(status, "st_reparse_tag", 0)
    return stat.S_ISLNK(status.st_mode) or tag == _JUNCTION


class Project:
    """A project folder. ``how`` says how it was found."""

    __slots__ = ("root", "how")

    def __init__(self, root: str, how: str) -> None:
        self.root = root
        self.how = how

    @property
    def folder(self) -> str:
        return os.path.join(self.root, FOLDER)

    @property
    def config(self) -> str:
        return os.path.join(self.folder, CONFIG)

    @property
    def ignore(self) -> str:
        return os.path.join(self.folder, IGNORE)

    @property
    def records(self) -> str:
        return os.path.join(self.folder, RECORDS)

    def exists(self) -> bool:
        return os.path.lexists(self.config)

    def refuse_links(self) -> None:
        """Raise when a ledger file or folder is a link: writing through one
        would reach a place the user did not choose."""
        for path in (self.folder, self.records, self.ignore, self.config):
            if _is_link(path):
                raise LedgerFolderError(f"{path} is a link; the project ledger does not use links")


class Setting(NamedTuple):
    recording: bool
    limit: int


def read_config(project: Project) -> Dict[str, Any]:
    """The content of ``config.json``; ``LedgerFolderError`` when unusable."""
    project.refuse_links()
    try:
        with open(project.config, encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError) as exc:
        raise LedgerFolderError(f"{project.config} cannot be read ({type(exc).__name__})") from exc
    limit = config.get("max_entries_per_process", DEFAULT_LIMIT) if type(config) is dict else None
    if (
        type(config) is not dict
        or config.get("schema") != PROJECT_SCHEMA
        or type(config.get("recording")) is not bool
        or type(limit) is not int
        or limit < 1
    ):
        raise LedgerFolderError(f"{project.config} is not a project ledger setting")
    return config


def read_setting(project: Project) -> Setting:
    config = read_config(project)
    return Setting(config["recording"], config.get("max_entries_per_process", DEFAULT_LIMIT))


def variable_is_off() -> bool:
    return os.environ.get(VARIABLE, "").strip().lower() in OFF_VALUES


def _named_folder(path: Any, base: Optional[str]) -> str:
    """The real path of a project folder given as itself or as its ``.diff-diff``."""
    text = os.path.expanduser(os.fspath(path))
    if base is not None:
        text = os.path.join(base, text)
    text = os.path.abspath(text)
    if os.path.basename(text) == FOLDER:
        text = os.path.dirname(text)
    return os.path.realpath(text)


def variable_folder(value: Optional[str] = None) -> Optional[str]:
    """The project folder the variable names (or ``value``, if given), or None.
    A path is taken as written: a folder name can end in a space."""
    text = os.environ.get(VARIABLE, "") if value is None else value
    if not text.strip() or text.strip().lower() in OFF_VALUES:
        return None
    return _named_folder(text, _IMPORT_CWD)


def _read_line(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.readline().strip()
    except OSError:
        return None


def _git_roots(start: str) -> Tuple[Optional[str], Optional[str]]:
    """(root of the checkout that holds ``start``, its main checkout if it is a
    worktree). Reads the ``.git`` file and ``commondir``; does not run git."""
    folder = start
    while True:
        marker = os.path.join(folder, ".git")
        if os.path.isdir(marker):
            return folder, None
        if os.path.isfile(marker):
            break
        parent = os.path.dirname(folder)
        if parent == folder:
            return None, None
        folder = parent
    line = _read_line(marker) or ""
    if not line.startswith("gitdir:"):
        return folder, None
    git_dir = os.path.join(folder, line[len("gitdir:") :].strip())
    # Only a worktree has ``commondir`` (a submodule does not). It names the
    # main checkout's ``.git``, or a bare repository, which has no checkout.
    common = _read_line(os.path.join(git_dir, "commondir"))
    if not common:
        return folder, None
    shared = os.path.realpath(os.path.join(git_dir, common))
    main = os.path.dirname(shared)
    if os.path.basename(shared) != ".git" or not os.path.isdir(shared) or main == folder:
        return folder, None
    return folder, main


def _candidates(start: str) -> List[str]:
    """``start`` and each folder above it. A folder inside a git worktree comes
    after the folder at the same place in the main checkout."""
    root, main = _git_roots(start)
    found: List[str] = []
    folder = start
    inside = main is not None
    while True:
        if inside and main is not None and root is not None:
            found.append(os.path.normpath(os.path.join(main, os.path.relpath(folder, root))))
        found.append(folder)
        if folder == root:
            inside = False
        parent = os.path.dirname(folder)
        if parent == folder:
            return found
        folder = parent


def _owned_by_user(project: Project) -> bool:
    if not hasattr(os, "getuid"):
        return True
    user = os.getuid()
    return all(os.lstat(path).st_uid == user for path in (project.folder, project.config))


_IGNORED: "set[str]" = set()


def _search(start: str, how: str) -> Optional[Project]:
    for folder in _candidates(start):
        project = Project(folder, how)
        if not project.exists():
            continue
        if _owned_by_user(project):
            return project
        if folder not in _IGNORED:
            _IGNORED.add(folder)
            say(
                f"ignoring {project.folder}, which belongs to another user "
                f"(to use it, set {VARIABLE}={folder})"
            )
    return None


def _main_file() -> Optional[str]:
    """The script Python was started with, or None."""
    path = getattr(sys.modules.get("__main__"), "__file__", None)
    if not path:
        # A multiprocessing child that is still running the parent's script.
        frame: Any = sys._getframe()
        while frame is not None and not path:
            if frame.f_globals.get("__name__") == "__mp_main__":
                path = frame.f_globals.get("__file__")
            frame = frame.f_back
    return os.path.abspath(path) if isinstance(path, str) else None


def _inside(path: str, folder: str) -> bool:
    folder = folder.rstrip(os.sep)
    return bool(folder) and (path == folder or path.startswith(folder + os.sep))


# The package's own command line (diff_diff/__main__.py).
_OWN_MAIN = os.path.realpath(os.path.join(os.path.dirname(__file__), "__main__.py"))


def _script_folder() -> Optional[str]:
    path = _main_file()
    if path is None:
        return None
    if os.path.realpath(path) == _OWN_MAIN:
        # ``python -m diff_diff`` looks from the working directory only, also
        # where the package sits inside a project (an editable install).
        return None
    folder = os.path.realpath(os.path.dirname(path))
    # A tool installed with Python (pytest, a notebook kernel) is not a script
    # of the project whose environment it happens to live in.
    if any(_inside(folder, os.path.realpath(p)) for p in {sys.prefix, sys.base_prefix}):
        return None
    return folder


def _working_folder() -> Optional[str]:
    try:
        return os.path.realpath(os.getcwd())
    except OSError:
        return None


def find(path: Any = None, scripts: bool = True) -> Optional[Project]:
    """The project in use, whether it records or not; None when there is none."""
    if path is not None:
        project = Project(_named_folder(path, None), "path")
        return project if project.exists() else None
    named = variable_folder()
    if named is not None:
        project = Project(named, "variable")
        return project if project.exists() else None
    for start, how in (
        (_working_folder(), "working directory"),
        (_script_folder() if scripts else None, "script"),
    ):
        found = _search(start, how) if start is not None else None
        if found is not None:
            return found
    return None


def require(path: Any = None) -> Project:
    project = find(path)
    if project is None:
        where = f" at {_named_folder(path, None)}" if path is not None else ""
        raise FileNotFoundError(
            f"No project ledger found{where}. FitLedger.project_on() turns recording on."
        )
    return project


def _new_project(path: Any) -> Project:
    if path is not None:
        root = _named_folder(path, None)
    else:
        named = variable_folder()
        if named is not None:
            root = named
        else:
            start = os.path.realpath(os.getcwd())
            checkout, main = _git_roots(start)
            root = main or checkout or start
    if not os.path.isdir(root):
        raise FileNotFoundError(f"The project folder {root} does not exist.")
    return Project(root, "path")


# ---------------------------------------------------------------------------
# Turning recording on and off
# ---------------------------------------------------------------------------


def _replace(path: str, text: str) -> None:
    """Write through a temporary file, so no reader sees half a file. A file
    that is replaced keeps its permissions."""
    try:
        mode: Optional[int] = stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        mode = None
    temporary = f"{path}.{secrets.token_hex(4)}"
    descriptor = os.open(temporary, _CREATE, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            if mode is not None and hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), mode)
            handle.write(text.encode("utf-8", "surrogateescape"))
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _write_config(project: Project, config: Dict[str, Any]) -> None:
    _replace(project.config, json.dumps(config, indent=2) + "\n")


def _ignore_text(project: Project, shared: bool) -> str:
    """The ignore file with diff-diff's block last, where it overrides the lines
    above. Lines of the user's own are kept as they are, in their order."""
    try:
        with open(project.ignore, encoding="utf-8", errors="surrogateescape", newline="") as handle:
            text = handle.read()
    except FileNotFoundError:
        text = ""
    # Lines as git reads them: split at "\n" only, so a "\r" or another line
    # separator in a line of the user's stays as it is.
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    # Only complete blocks are diff-diff's: a start with no end before the
    # next start or the end of the file (the end deleted by hand) keeps the
    # lines after it, as the user's.
    own: List[str] = []
    block: Optional[List[str]] = None
    for line in lines:
        if line.strip() == IGNORE_BEGIN:
            if block is not None:
                own.extend(block[1:])
            block = [line]
        elif block is not None:
            block.append(line)
            if line.strip() == IGNORE_END:
                block = None
        else:
            own.append(line)
    if block is not None:
        own.extend(block[1:])
    block = [IGNORE_BEGIN, *(SHARED_RULES if shared else PRIVATE_RULES), IGNORE_END]
    return "".join(f"{line}\n" for line in own + block)


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8", errors="surrogateescape", newline="") as handle:
            return handle.read()
    except FileNotFoundError:
        return None


def _restorer(project: Project) -> Callable[[], None]:
    """What puts the setting and the ignore file back as they are now (and
    removes ``.diff-diff`` again if it does not exist yet)."""
    folder_existed = os.path.isdir(project.folder)
    before = {path: _read_text(path) for path in (project.ignore, project.config)}
    modes = {path: os.stat(path).st_mode for path, text in before.items() if text is not None}

    def restore() -> None:
        for path, text in before.items():
            if text is None:
                if os.path.lexists(path):
                    os.unlink(path)
            else:
                if _read_text(path) != text:
                    _replace(path, text)
                if os.stat(path).st_mode != modes[path]:
                    os.chmod(path, stat.S_IMODE(modes[path]))
        if not folder_existed:
            try:
                os.rmdir(project.folder)  # only if nothing else is in it
            except OSError:
                pass

    return restore


def turn_on(
    path: Any = None,
    shared: Optional[bool] = None,
    undo: Optional[List[Callable[[], None]]] = None,
) -> Project:
    """Save that the project records its fits, creating its folder if needed.
    With ``undo``, appends what puts things back as they were."""
    if shared is not None and type(shared) is not bool:
        raise TypeError(f"shared must be True, False or None, got {type(shared).__name__}.")
    project = find(path) or _new_project(path)
    project.refuse_links()
    if undo is not None:
        undo.append(_restorer(project))
    is_new = not project.exists()
    config: Dict[str, Any] = {
        "schema": PROJECT_SCHEMA,
        "recording": True,
        "max_entries_per_process": DEFAULT_LIMIT,
    }
    if is_new:
        os.makedirs(project.folder, exist_ok=True)
    else:
        config = {**read_config(project), "recording": True}
    # The ignore file first: git never sees a setting it would add by mistake.
    # One left over from an earlier project does not make a new one shared.
    if shared is not None or is_new or not os.path.exists(project.ignore):
        _replace(project.ignore, _ignore_text(project, bool(shared)))
    _write_config(project, config)
    return project


def turn_off(path: Any = None) -> Project:
    project = require(path)
    _write_config(project, {**read_config(project), "recording": False})
    return project


# The variable's value before ``project_on()`` set it for child processes.
_FOLLOWED: Optional[Tuple[str, Optional[str]]] = None


def children_unfollow(project: Optional[Project] = None) -> None:
    """Undo :func:`children_follow` (for ``project``, or any), unless the
    variable was changed since."""
    global _FOLLOWED
    if _FOLLOWED is None or (project is not None and project.root != _FOLLOWED[0]):
        return
    root, before = _FOLLOWED
    _FOLLOWED = None
    if os.environ.get(VARIABLE) == root:
        if before is None:
            del os.environ[VARIABLE]
        else:
            os.environ[VARIABLE] = before


def _found_by_children(value: Optional[str]) -> Optional[Project]:
    """What ``find(scripts=False)`` gives with the variable set to ``value``."""
    named = variable_folder(value) if value is not None else None
    if named is not None:
        project = Project(named, "variable")
        return project if project.exists() else None
    start = _working_folder()
    return _search(start, "working directory") if start is not None else None


def children_follow(project: Project, explicit: bool) -> None:
    """Make child processes record to ``project``: set the variable to its full
    path unless the lookup from the working directory finds it without the
    variable (a child may run anywhere, and resolves a relative value from its
    own folder)."""
    global _FOLLOWED
    # The variable goes from its old value to its new one in one assignment,
    # so a child started meanwhile sees one or the other, never neither.
    before = os.environ.get(VARIABLE)
    if _FOLLOWED is not None and before == _FOLLOWED[0]:
        before = _FOLLOWED[1]  # what it was before this process set it
    found = None if explicit else _found_by_children(before)
    if explicit or found is None or found.root != project.root or found.how == "variable":
        _FOLLOWED = (project.root, before)
        os.environ[VARIABLE] = project.root
    else:
        _FOLLOWED = None
        if before is None:
            os.environ.pop(VARIABLE, None)
        elif os.environ.get(VARIABLE) != before:
            os.environ[VARIABLE] = before


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def script_name(root: str) -> Optional[str]:
    """What the process runs: a path inside the project, or a bare file name.

    Never the command line or an absolute path.
    """
    main = sys.modules.get("__main__")
    module = getattr(getattr(main, "__spec__", None), "name", None)
    if "ipykernel" in sys.modules and (module or "").startswith("ipykernel"):
        return "notebook"
    if module and module != "__main__":
        name = module[: -len(".__main__")] if module.endswith(".__main__") else module
        return f"-m {name}"[:_MAX_TEXT]
    path = _main_file()
    if path is None:
        argument = sys.argv[0] if getattr(sys, "argv", None) else ""
        if argument == "-c":
            return "-c"
        return "interactive" if hasattr(sys, "ps1") else "stdin"
    real = os.path.realpath(path)
    if _inside(real, root):
        return os.path.relpath(real, root).replace(os.sep, "/")[:_MAX_TEXT]
    return os.path.basename(path)[:_MAX_TEXT]


def _session() -> Optional[Dict[str, str]]:
    for variable, tool in SESSION_VARIABLES.items():
        value = os.environ.get(variable, "").strip()
        if value:
            return {"tool": tool, "id": value[:_MAX_TEXT]}
    return None


def _now() -> datetime:
    return datetime.now(timezone.utc)


class _Run:
    """The file this process is writing."""

    __slots__ = ("id", "path", "file", "last", "n_entries", "sound")

    def __init__(self, run_id: str, path: str, file: Tuple[int, int], last: str) -> None:
        self.id = run_id
        self.path = path
        # Device and inode: the path may lead to another file later on.
        self.file = file
        self.last = last
        self.n_entries = 0
        # False while a write is under way: an interrupted one may have
        # reached the file, so the file is then not used again.
        self.sound = True


class Recorder:
    """Writes one process's entries to a project. Thread-safe.

    No method raises for a file that cannot be written: the loss is counted,
    said once on stderr, and written to the next file that can be.
    """

    def __init__(self, project: Project, versions: Dict[str, str]) -> None:
        self.project = project
        self._versions = versions
        self._parent: Optional[str] = None
        self._cached: Tuple[Any, Optional[Setting]] = (None, None)
        self._said: Optional[str] = None  # the last problem with the setting, said once
        self.links = Links()
        self._reset()

    def _reset(self) -> None:
        # A copy in a forked child writes nothing unless after_fork() ran there:
        # its file is the parent's, and its lock may be held for ever.
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._run: Optional[_Run] = None
        self._process: Optional[str] = None
        self._continues: Optional[Dict[str, str]] = None
        self._reserved = 0
        self._over = 0
        self._limit_written = False
        self._lost = 0
        self._errors = 0
        self._complained = False
        self._exit_registered = False
        self.announced = False
        self._wrapped_notice = False

    def after_fork(self) -> None:
        """In a forked child: start afresh, naming the parent's file."""
        run = self._run
        if run is not None:
            self._parent = run.id
        elif self._continues is not None:
            self._parent = self._continues["run"]
        self._reset()

    # -- before a fit -------------------------------------------------------

    def _setting(self) -> Optional[Setting]:
        """The project's setting, or None when it does not record now."""
        # The variable can also be set after the import, or in a fork.
        if self._pid != os.getpid() or variable_is_off():
            return None
        try:
            status = os.stat(self.project.config)
        except (FileNotFoundError, NotADirectoryError):
            return None  # turned off by removing the folder
        except OSError as exc:
            # Any other failure is said, once while it lasts; the fit runs.
            text = (
                f"fits are not recorded: {self.project.config} cannot be checked"
                f" ({type(exc).__name__})"
            )
            if text != self._said:
                say(text)
                self._said = text
            return None
        key = (status.st_ino, status.st_mtime_ns, status.st_size)
        if self._cached[0] != key:
            try:
                setting: Optional[Setting] = read_setting(self.project)
            except LedgerFolderError as exc:
                text = f"fits are not recorded: {exc}"
                if text != self._said:
                    say(text)
                    self._said = text
                if isinstance(exc.__cause__, OSError):
                    return None  # may pass: read again at the next fit
                setting = None
            else:
                self._said = None
            self._cached = (key, setting)
        setting = self._cached[1]
        return setting if setting is not None and setting.recording else None

    def recording(self) -> bool:
        """Whether the project records now (its limit aside)."""
        return self._setting() is not None

    def accepting(self) -> bool:
        """Whether a fit would be recorded now (takes no slot)."""
        setting = self._setting()
        return setting is not None and self._reserved < setting.limit

    def reserve(self) -> bool:
        """Whether to record the fit that is about to start (it then has a slot)."""
        setting = self._setting()
        if setting is None:
            return False
        with self._lock:
            reserved = self._reserved < setting.limit
            if reserved:
                self._reserved += 1
            else:
                self._over += 1
                if not self._limit_written and (self._run or self._open_run()) is not None:
                    self._limit_written = self._write({"line": "limit", "limit": setting.limit})
        if reserved:
            self.announce()
        return reserved

    def announce(self, wrapped: bool = False) -> None:
        if self.announced:
            return
        self._wrapped_notice = self._wrapped_notice or wrapped
        if _HOLDING:
            # In the fork hook: the child's first recorded fit says it (reserve).
            return
        self.announced = True
        text = f"recording fits in {self.project.root} (off: {VARIABLE}=off)"
        if self._wrapped_notice:
            text += (
                "; warnings raised inside fit() or aggregate() can point to "
                "diff_diff/fit_ledger.py "
                "instead of your code"
            )
        say(text)

    # -- after a fit --------------------------------------------------------

    def append(self, entry: Dict[str, Any]) -> Optional[Tuple[str, int]]:
        """Write an entry; its run and number, or None when it was not written."""
        canonical(entry)  # raises here, before anything is written
        if self._pid != os.getpid() or variable_is_off() or not self.project.exists():
            return None  # turned off, or removed (do not create it again)
        with self._lock:
            if "recorder_error" in entry:
                self._errors += 1
            for _attempt in range(2):
                run = self._run if self._run is not None else self._open_run()
                if run is None:
                    continue
                number = run.n_entries
                if self._write({**entry, "line": "entry", "seq": number}):
                    run.n_entries += 1
                    return run.id, number
            self._lost += 1
            complain = not self._complained
            self._complained = True
        if complain:
            say(f"a fit could not be written to {self.project.records}; the fit is not affected")
        return None

    def count_error(self) -> None:
        if self._pid == os.getpid():
            with self._lock:
                self._errors += 1

    def close(self) -> None:
        """Write the end line (at exit, or when the process changes project)."""
        if self._pid != os.getpid():
            return
        recording = self._setting() is not None
        with self._lock:
            unreported = self._lost or self._errors or self._over
            if self._run is None and unreported and recording:
                self._open_run()
            run = self._run
            if run is None:
                return
            if self._write(
                {
                    "line": "end",
                    "recorded_at": _now().isoformat(),
                    "n_entries": run.n_entries,
                    "n_over_limit": self._over,
                    "recorder_errors": self._errors,
                }
            ):
                self._over = 0
                self._errors = 0
                # Fits past the limit after this (on a return to the project)
                # are announced again, in the file they continue in.
                self._limit_written = False
                self._abandon()

    # -- the file (caller holds the lock) -----------------------------------

    def _abandon(self) -> None:
        run = self._run
        if run is not None:
            self._continues = {"run": run.id, "digest": run.last}
            self._run = None

    def _write(self, line: Dict[str, Any]) -> bool:
        run = self._run
        if run is None:
            return False
        if not run.sound:
            self._abandon()
            return False
        body = {**line, "prev_digest": run.last}
        body["digest"] = entry_digest(body)
        data = (canonical(body) + "\n").encode("ascii")
        run.sound = False
        written = -1
        try:
            self.project.refuse_links()
            descriptor = os.open(run.path, _APPEND)
            try:
                same = _identity(descriptor) == run.file
                written = os.write(descriptor, data) if same else -1
            finally:
                os.close(descriptor)
        except OSError:
            # Closing can fail after the line has reached the file. Only a line
            # that is known to be missing is written again, or the fit would be
            # recorded twice; verify() notices one that is missing after all.
            if written == len(data) and _is_missing(run.path, data):
                written = -1
        if written != len(data):
            self._abandon()
            return False
        run.last = body["digest"]
        run.sound = True
        return True

    def _open_run(self) -> Optional[_Run]:
        self._register_exit()
        path = None
        try:
            self.project.refuse_links()
            records = self.project.records
            try:
                os.mkdir(records)  # not makedirs: never recreate the project
            except FileExistsError:
                pass
            # Keeps the records out of git whatever the project's ignore file says.
            ignore = os.path.join(records, IGNORE)
            if not os.path.lexists(ignore):
                _replace(ignore, PRIVATE_IGNORE)
            seen = _newest_files(records)
            now = _now()
            run_id = secrets.token_hex(8)
            label = os.environ.get(LABEL_VARIABLE, "").strip()[:_MAX_TEXT]
            body: Dict[str, Any] = {
                "line": "start",
                "schema": PROJECT_SCHEMA,
                "run": run_id,
                "process": self._process or run_id,
                "recorded_at": now.isoformat(),
                "versions": self._versions,
                "script": script_name(self.project.root),
                "label": label or None,
                "session": _session(),
                "parent": self._parent,
                "continues": self._continues,
                "lost": self._lost,
                "seen": seen,
                "prev_digest": "",
            }
            body["digest"] = entry_digest(body)
            data = (canonical(body) + "\n").encode("ascii")
            target = os.path.join(records, f"{now:%Y%m%dT%H%M%S}Z-{run_id}{SUFFIX}")
            # Under its own name only once it is complete: other processes note
            # the files they see, and this one is removed again if it fails.
            unfinished = target + ".new"
            descriptor = os.open(unfinished, _CREATE, 0o600)
            path = unfinished
            try:
                file = _identity(descriptor)
                if os.write(descriptor, data) != len(data):
                    raise OSError("short write")
            finally:
                os.close(descriptor)
            if os.path.lexists(target):  # POSIX would replace it
                raise FileExistsError(target)
            os.rename(unfinished, target)
        except (OSError, ValueError):
            if path is not None:
                # This process just created it and it holds no record.
                try:
                    os.unlink(path)
                except OSError:
                    pass
            return None
        self._process = body["process"]
        self._continues = None
        self._lost = 0
        self._run = _Run(run_id, target, file, body["digest"])
        return self._run

    def _register_exit(self) -> None:
        if self._exit_registered:
            return
        self._exit_registered = True
        try:
            process = sys.modules.get("multiprocessing.process")
            if process is not None and process.parent_process() is not None:
                # Python 3.11-3.12 skip atexit handlers in these children.
                from multiprocessing import util

                util.Finalize(None, self.close, exitpriority=-100)
            else:
                atexit.register(self.close)
        except Exception:  # noqa: BLE001 - the file then has no end line
            pass


def _is_missing(path: str, data: bytes) -> bool:
    """Whether the file is known not to end with ``data``."""
    try:
        with open(path, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            handle.seek(max(0, size - len(data)))
            return handle.read() != data
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _identity(descriptor: int) -> Tuple[int, int]:
    status = os.fstat(descriptor)
    return status.st_dev, status.st_ino


def _names(records: str) -> List[str]:
    """Record files, oldest first (their names start with the time)."""
    return sorted(name for name in os.listdir(records) if name.endswith(SUFFIX))


def _newest_files(records: str) -> List[Dict[str, Any]]:
    seen = []
    for name in reversed(_names(records)):
        if len(seen) == SEEN_FILES:
            break
        if not _RECORD_NAME.fullmatch(name):
            continue  # a renamed copy: its name does not say which run it is
        try:
            size = os.lstat(os.path.join(records, name)).st_size
        except OSError:
            continue
        if size > 0:  # an empty file may be one that is removed again
            seen.append({"file": name, "size": size})
    return seen


class Links:
    """Which run and entry number an earlier results object was recorded as.

    Holds no object alive, and forgets one when it is freed.
    """

    def __init__(self) -> None:
        self._known: Dict[int, Tuple["weakref.ref[Any]", str, int]] = {}

    def add(self, obj: Any, run: str, number: int) -> None:
        key = id(obj)
        known = self._known

        def forget(reference: Any) -> None:
            current = known.get(key)
            if current is not None and current[0] is reference:
                known.pop(key, None)

        try:
            known[key] = (weakref.ref(obj, forget), run, number)
        except TypeError:
            pass

    def get(self, obj: Any) -> Optional[Dict[str, Any]]:
        current = self._known.get(id(obj))
        if current is None or current[0]() is not obj:
            return None
        return {REFERENCE: current[2], "run": current[1]}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _no_constant(name: str) -> Any:
    raise ValueError(name)


def _finite(text: str) -> float:
    value = float(text)
    if value in (float("inf"), float("-inf")):
        raise ValueError(text)
    return value


def unique_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """``object_pairs_hook`` that rejects a repeated key: ``json.loads`` would
    keep the last value, so an edit could pass while another reader sees it."""
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(
                f"Not a valid FitLedger export: key {key!r} appears twice in one object."
            )
        out[key] = value
    return out


def read_runs(project: Project) -> List[Dict[str, Any]]:
    """One record per file: ``file``, ``size``, ``lines`` and ``cut_off``."""
    project.refuse_links()
    try:
        names = _names(project.records)  # all names before any file is opened
    except FileNotFoundError:
        return []
    runs = []
    for name in names:
        path = os.path.join(project.records, name)
        if _is_link(path) or not os.path.isfile(path):
            continue
        with open(path, "rb") as handle:
            data = handle.read()
        *complete, rest = data.split(b"\n")
        lines: List[Any] = []
        for raw in complete:
            text = raw.decode("utf-8", "replace")
            try:
                lines.append(
                    json.loads(
                        text,
                        object_pairs_hook=unique_keys,
                        parse_constant=_no_constant,
                        parse_float=_finite,
                    )
                )
            except (ValueError, RecursionError):
                lines.append(text)
        runs.append({"file": name, "size": len(data), "lines": lines, "cut_off": bool(rest)})
    return runs


def _lines(run: Any, kind: str) -> List[Dict[str, Any]]:
    lines = run.get("lines") if isinstance(run, dict) else None
    if not isinstance(lines, list):
        return []
    return [line for line in lines if isinstance(line, dict) and line.get("line") == kind]


def start_of(run: Any) -> Dict[str, Any]:
    found = _lines(run, "start")
    return found[0] if found else {}


def run_id(run: Any) -> str:
    """The run's id: from its first line, or from the file name without one."""
    known = start_of(run).get("run")
    if isinstance(known, str):
        return known
    name = str(run.get("file", "")) if isinstance(run, dict) else ""
    return name[: -len(SUFFIX)].rpartition("-")[2] if name.endswith(SUFFIX) else name


def distinct_runs(runs: List[Any]) -> Tuple[List[Any], List[str]]:
    """Runs with copies of one run counted once, and the ids of copies that differ."""
    kept: List[Any] = []
    place: Dict[str, int] = {}
    conflicts: List[str] = []
    for run in runs:
        identity = run_id(run)
        if identity not in place:
            place[identity] = len(kept)
            kept.append(run)
            continue
        held = kept[place[identity]]
        shorter, longer = sorted(
            (held, run), key=lambda item: (len(item.get("lines") or []), item.get("size") or 0)
        )
        short_lines = shorter.get("lines") or []
        if short_lines == (longer.get("lines") or [])[: len(short_lines)]:
            kept[place[identity]] = longer
        else:
            conflicts.append(identity)
            kept.append(run)
    return kept, conflicts


def entries_of(runs: List[Any]) -> List[Dict[str, Any]]:
    """The entries of all runs in time order, each with the run it belongs to."""
    found = []
    for run in runs:
        identity = run_id(run)
        for line in _lines(run, "entry"):
            entry = {key: value for key, value in line.items() if key != "line"}
            entry["run"] = identity
            found.append(entry)
    return sorted(found, key=lambda entry: str(entry.get("recorded_at")))


def _verify_lines(run: Dict[str, Any]) -> Optional[str]:
    name = run["file"]
    previous = ""
    n_entries = 0
    ended = False
    for index, line in enumerate(run["lines"]):
        where = f"{name}, line {index + 1}"
        if not isinstance(line, dict):
            return f"{where}: not a ledger line"
        if line.get("prev_digest") != previous:
            return f"{where}: chain broken (an earlier line was changed, moved or removed)"
        if entry_digest(line) != line.get("digest"):
            return f"{where}: contents changed"
        previous = line["digest"]
        kind = line.get("line")
        if ended or (kind == "start") != (index == 0):
            return f"{where}: out of place"
        if kind == "entry":
            if line.get("seq") != n_entries:
                return f"{where}: has seq {line.get('seq')!r}, expected {n_entries}"
            n_entries += 1
        elif kind == "end":
            if line.get("n_entries") != n_entries:
                return f"{where}: says {line.get('n_entries')!r} entries, found {n_entries}"
            ended = True
        elif kind not in ("start", "limit"):
            return f"{where}: unknown kind of line"
    if ended and run["cut_off"]:
        return f"{name}: text after the end line"
    return None


def _references(run: Any) -> List[Tuple[str, Any]]:
    """Run and entry number of each earlier result that the run's fits used."""
    found = []
    for line in _lines(run, "entry"):
        arguments = line.get("arguments")
        for value in arguments.values() if isinstance(arguments, dict) else ():
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, dict) and isinstance(item.get("derived_from"), dict):
                    item = item["derived_from"]  # a result computed from that entry's
                if isinstance(item, dict) and REFERENCE in item:
                    found.append((str(item["run"]), item[REFERENCE]))
    return found


def missing_files(runs: List[Any]) -> List[str]:
    """Files that another file names and that are gone or shorter than then.
    Of several copies of one run, the longest counts."""
    runs = distinct_runs(runs)[0]
    sizes = {run_id(run): run["size"] for run in runs}
    digests = {
        run_id(run): {line.get("digest") for line in run["lines"] if isinstance(line, dict)}
        for run in runs
    }
    numbers = {run_id(run): {line.get("seq") for line in _lines(run, "entry")} for run in runs}
    problems: Dict[str, str] = {}
    for run in runs:
        start = start_of(run)
        parent = start.get("parent")
        if parent is not None and parent not in digests:
            problems.setdefault(parent, "is missing")
        for identity, number in _references(run):
            if identity not in numbers:
                problems.setdefault(identity, "is missing")
            elif number not in numbers[identity]:
                problems.setdefault(identity, f"has no entry {number}, which another fit used")
        before = start.get("continues")
        if before is not None:
            if before["run"] not in digests:
                problems.setdefault(before["run"], "is missing")
            elif before["digest"] not in digests[before["run"]]:
                problems.setdefault(before["run"], "is shorter than when it was written")
        for other in start.get("seen", []):
            identity = other["file"][: -len(SUFFIX)].rpartition("-")[2]
            if identity not in sizes:
                problems.setdefault(identity, "is missing")
            elif sizes[identity] < other["size"]:
                problems.setdefault(identity, "is shorter than when it was seen")
    return [f"the file of run {identity} {problem}" for identity, problem in problems.items()]


def header_digest(header: Dict[str, Any], runs: List[Any]) -> str:
    body = {key: value for key, value in header.items() if key != "digest"}
    # One digest per file, so that only one file at a time is held as text.
    return sha256(canonical({"header": body, "runs": [sha256(canonical(run)) for run in runs]}))


def verify(header: Dict[str, Any], runs: List[Any]) -> Optional[str]:
    """None when every line, file and count fits together, else the first problem."""
    try:
        for run in runs:
            problem = _verify_lines(run)
            if problem is not None:
                return problem
        _kept, conflicts = distinct_runs(runs)
        if conflicts:
            return f"two files of run {conflicts[0]} differ"
        problems = missing_files(runs)
        if problems:
            return problems[0]
        if header.get("n_runs") != len(runs):
            return f"header says {header.get('n_runs')!r} files, found {len(runs)}"
        if header.get("digest") != header_digest(header, runs):
            return "header changed, or files changed after the export"
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return "holds a value that is not ledger data"
    return None


class Overview(NamedTuple):
    processes: int
    not_closed: int
    not_started: int
    scripts: List[str]
    labels: List[str]
    over_limit: int
    over_unknown: bool  # a run past its limit has not closed: at least that many
    lost: int
    recorder_errors: int


def overview(runs: List[Any]) -> Overview:
    """Counts for ``summary()``, over :func:`distinct_runs`."""

    def number(line: Dict[str, Any], name: str) -> int:
        value = line.get(name)
        return value if type(value) is int else 0

    starts = [start_of(run) for run in runs]
    continued = {
        start["continues"].get("run")
        for start in starts
        if isinstance(start.get("continues"), dict)
    }
    started = [run for run, start in zip(runs, starts) if start]
    ends = [end for run in started for end in _lines(run, "end")]
    # Per process: entries that carry an error, and the count in its end line
    # (which also covers fits that left no entry, but is absent if it was killed).
    carried: Dict[str, int] = {}
    counted: Dict[str, int] = {}
    for run in started:
        process = str(start_of(run).get("process"))
        carried[process] = carried.get(process, 0) + sum(
            "recorder_error" in entry for entry in _lines(run, "entry")
        )
        counted[process] = counted.get(process, 0) + sum(
            number(end, "recorder_errors") for end in _lines(run, "end")
        )
    # A run not closed yet, or killed, that is past its limit: at least one fit
    # was not recorded, and its count is in no end line. The limit line can be
    # in an earlier file the run continues, back to the last end line.
    by_id = {run_id(run): run for run in started}
    pending = 0
    for run in started:
        if _lines(run, "end") or run_id(run) in continued:
            continue
        seen: set = set()
        link: Any = run
        while link is not None and run_id(link) not in seen:
            seen.add(run_id(link))
            if _lines(link, "limit"):
                pending += 1
                break
            before = start_of(link).get("continues")
            link = by_id.get(before.get("run")) if isinstance(before, dict) else None
            if link is not None and _lines(link, "end"):
                break
    return Overview(
        processes=len(carried),
        not_closed=sum(
            1 for run in started if not _lines(run, "end") and run_id(run) not in continued
        ),
        not_started=len(runs) - len(started),
        scripts=sorted({str(s["script"]) for s in starts if s.get("script")}),
        labels=sorted({str(s["label"]) for s in starts if s.get("label")}),
        # The limit line is written at the first fit past the limit.
        over_limit=sum(number(end, "n_over_limit") for end in ends) + pending,
        over_unknown=bool(pending),
        lost=sum(number(start, "lost") for start in starts),
        recorder_errors=sum(max(carried[p], counted[p]) for p in carried),
    )
