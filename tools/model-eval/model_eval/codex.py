"""Runs Codex sessions for writing, reviewing and grading, without access to the home folder."""

import contextlib
import os
import subprocess
import sys
import tempfile
import time

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(os.path.dirname(HARNESS), d) for d in ("", "reviewer-eval")]

from adapters import codex_reviewer  # noqa: E402

HOMES = os.path.join(HARNESS, "runs", "codex-homes")  # with a copy of the login
# Raw transcripts of running and failed attempts; they name the model.
ATTEMPTS = ("/Users/Shared/dde", "/Users/Shared/diff-diff-eval/faults")
GRADING = "/Users/Shared/diff-diff-eval/grading"
MODEL, EFFORT = "gpt-6.2-sol", "xhigh"


def config_toml(folder):
    """Shell commands may write in ``folder`` only, read nothing else of the home and harness folders, and use no network."""
    home = os.path.expanduser("~")
    return f"""default_permissions = "contained"
approval_policy = "never"
[features]
apps = false
[permissions.contained.filesystem]
":root" = "read"
"{home}" = "none"
"{HARNESS}" = "none"
"{folder}" = "write"
"{folder}/sources" = "read"
"{folder}/plan" = "read"
":tmpdir" = "write"
[permissions.contained.network]
enabled = false
"""


@contextlib.contextmanager
def session_home(folder):
    """The isolated Codex home of the reviewer harness, with this module's permissions.

    It holds a copy of the Codex login, so it is created in the blocked home folder and not
    in the system's temporary folder, which the sessions' commands can read.
    """
    os.makedirs(HOMES, mode=0o700, exist_ok=True)
    old_config, old_temp = codex_reviewer.ISOLATED_CONFIG_TOML, tempfile.tempdir
    codex_reviewer.ISOLATED_CONFIG_TOML = config_toml(os.path.realpath(folder))
    tempfile.tempdir = HOMES
    try:
        with codex_reviewer.isolated_codex_home() as home:
            tempfile.tempdir = old_temp
            yield home
    finally:
        codex_reviewer.ISOLATED_CONFIG_TOML, tempfile.tempdir = old_config, old_temp


def argv(resume=None, effort=EFFORT, only=None):
    """``only``: the one folder of ``GRADING`` that the session may see and write."""
    args = ["codex", "exec", *(["resume"] if resume else []), "--skip-git-repo-check",
            "--model", MODEL, "-c", f"model_reasoning_effort={effort}"]  # fmt: skip
    return [*args, "-c", 'default_permissions="one"', *profile(only)] if only else args


def profile(only, fixed=()):
    """Settings of the permission profile ``one``: write in ``only``, no network, no home folder,
    and nothing of the harness: keys, saved runs with their arms, the login.

    ``fixed``: folders in ``only`` that can be read and not changed.
    """
    rules = f'":root"="read", "{os.path.expanduser("~")}"="none", "{GRADING}"="none", "{HARNESS}"="none", '
    rules += "".join(f'"{path}"="none", ' for path in ATTEMPTS)
    rules += f'"{only}"="write", ":tmpdir"="write"'
    rules += "".join(f', "{only}/{name}"="read"' for name in fixed)
    return ["-c", "permissions.one.network.enabled=false",
            "-c", f"permissions.one.filesystem={{{rules}}}"]  # fmt: skip


def sandbox(only, fixed=()):
    """Prefix that runs a plain command under the same limits."""
    return ["codex", "sandbox", *profile(os.path.realpath(only), fixed), "-P", "one", "--"]


def run(prompt, folder, name, timeout=3600, resume=None, effort=EFFORT, confined=False):
    """One session, or one more turn of ``resume``. Only the last message is returned."""
    logs = os.path.join(folder, "logs")
    os.makedirs(logs, exist_ok=True)
    last = os.path.join(logs, f"{name}.last.txt")
    started = time.time()
    with open(os.path.join(logs, f"{name}.log"), "w", encoding="utf-8") as log:
        args = argv(resume, effort, os.path.realpath(folder) if confined else None)
        done = subprocess.run(
            [*args, "-o", last, *([resume] if resume else []), "-"], input=prompt, text=True,
            stdout=log, stderr=log, timeout=timeout, cwd=folder,
            env={**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"},
        )  # fmt: skip
    if done.returncode:
        raise RuntimeError(f"codex {name}: exit {done.returncode}, see its log")
    with open(last, encoding="utf-8") as fh:
        return fh.read().strip(), round(time.time() - started)
