"""Runs one agent on the task, in isolation, and saves what it did.

Each attempt gets its own folder with a short random name under ``~/.ar``:
``work`` (working directory), ``home``, ``t`` (temporary files) and ``log`` (the
recorder's event log). When the agent has exited, everything is copied to the
results folder and the short folder is removed. If copying fails, it is kept.

``AgentRunner`` follows the reviewer interface of ``eval_core.runner``.
"""

import contextlib
import datetime
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNTIME = os.path.expanduser("~/.ar")
TOKEN_FILE = os.path.expanduser("~/.claude-eval-token")
SHARED_TMP = "/private/tmp"  # of macOS; the agent may not read it
TOKEN_VAR = "CLAUDE_CODE_OAUTH_TOKEN"
CLI_VERSION = "2.1.358"
# A copy of the whole app: an update would remove the installed one during the runs.
CLI = os.path.join(RUNTIME, "cli", CLI_VERSION, "claude.app", "Contents", "MacOS", "claude")
MODEL = "claude-opus-5-6"
EFFORT = "medium"
TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
TIMEOUT_S = 90 * 60
GROUPS = ("silent", "project", "lock")
RECORDER_FILES = {
    "_analysis_session.py": os.path.join(HARNESS, "ledger_eval", "recorder.py"),
    "_analysis_session.json": os.path.join(HARNESS, "roster.json"),
}
PTH_NAME = "_analysis_session.pth"
PTH_TEXT = "import _analysis_session; _analysis_session.start()\n"


class HarnessFailure(RuntimeError):
    """The attempt does not count and is run again; ``cause`` says why."""

    def __init__(self, cause, detail=""):
        super().__init__(f"{cause}: {detail}" if detail else cause)
        self.cause = cause


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def read_text(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


# --------------------------------------------------------------------------- #
# The evaluation venv and the frozen inputs
# --------------------------------------------------------------------------- #


def site_packages(runtime=RUNTIME):
    return os.path.join(runtime, "env", "lib", "python3.14", "site-packages")


def wheel_path():
    folder = os.path.join(HARNESS, "data", "wheel")
    wheels = [n for n in os.listdir(folder) if n.endswith(".whl")]
    if len(wheels) != 1:
        raise RuntimeError(f"expected one wheel in {folder}, found {wheels}")
    return os.path.join(folder, wheels[0])


def install_recorder(runtime=RUNTIME):
    site = site_packages(runtime)
    for name, source in RECORDER_FILES.items():
        shutil.copyfile(source, os.path.join(site, name))
    with open(os.path.join(site, PTH_NAME), "w", encoding="utf-8") as fh:
        fh.write(PTH_TEXT)
    # The agent cannot write to the venv, so compile everything once here.
    subprocess.run(
        [os.path.join(runtime, "env", "bin", "python"), "-m", "compileall", "-q", site],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def check_env(runtime=RUNTIME):
    """Problems with the venv: the recorder, diff-diff or a package version."""
    from importlib import metadata

    site = site_packages(runtime)
    problems = []
    for name, source in RECORDER_FILES.items():
        installed = os.path.join(site, name)
        if not os.path.exists(installed) or sha256_file(installed) != sha256_file(source):
            problems.append(f"{name} is not the current recorder (run the data command)")
    pth = os.path.join(site, PTH_NAME)
    if not os.path.exists(pth) or read_text(pth) != PTH_TEXT:
        problems.append(f"{PTH_NAME} is missing or changed")
    with zipfile.ZipFile(wheel_path()) as wheel:
        for name in wheel.namelist():
            if name.startswith("diff_diff/") and not name.endswith("/"):
                installed = os.path.join(site, name)
                same = os.path.exists(installed) and (
                    hashlib.sha256(wheel.read(name)).hexdigest() == sha256_file(installed)
                )
                if not same:
                    problems.append(f"installed {name} differs from the wheel")
    found = {
        re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower(): d.version
        for d in metadata.distributions(path=[site])
    }
    for line in read_text(os.path.join(HARNESS, "requirements.lock")).splitlines():
        match = re.match(r"^([A-Za-z0-9._-]+)==([^\s;\\]+)", line)
        if match:
            name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
            if found.get(name) != match.group(2):
                problems.append(f"{name}: installed {found.get(name)}, locked {match.group(2)}")
    return problems


def frozen_inputs():
    """Files whose content decides what an agent sees and how it is recorded."""
    paths = [
        "prompts/task.md",
        "prompts/groups.json",
        "prompts/DATA_DICTIONARY.md",
        "data/state_panel.csv",
        "requirements.lock",
        "roster.json",
        "ledger_eval/recorder.py",
        "ledger_eval/agent_run.py",
    ]
    return [os.path.join(HARNESS, p) for p in paths] + [wheel_path()]


def frozen_hash():
    digest = hashlib.sha256(CLI_VERSION.encode())
    for path in frozen_inputs():
        digest.update(os.path.basename(path).encode() + sha256_file(path).encode())
    return digest.hexdigest()


def prompt_for(group):
    groups = json.loads(read_text(os.path.join(HARNESS, "prompts", "groups.json")))
    task = read_text(os.path.join(HARNESS, "prompts", "task.md"))
    return task.replace("{GROUP}\n", groups[group]["text"] + "\n" if groups[group]["text"] else "")


def ledger_mode(group):
    """1 when the harness opens a ledger in every process, 0 when it does not."""
    return 1 if _recording(group) == "harness" else 0


def project_mode(group):
    """Whether the harness turns the project ledger on before the agent starts."""
    return _recording(group) == "project"


def _recording(group):
    return json.loads(read_text(os.path.join(HARNESS, "prompts", "groups.json")))[group]["ledger"]


def turn_on_project(work, runtime=RUNTIME):
    """What the user of the ``project`` and ``lock`` groups did before the agent came."""
    try:
        done = subprocess.run(
            [os.path.join(runtime, "env/bin/python"), "-m", "diff_diff", "ledger", "on", work],
            cwd=work,
            env={"PATH": "/usr/bin:/bin", "HOME": os.path.join(os.path.dirname(work), "home")},
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HarnessFailure("project ledger not on", str(exc)[-300:]) from exc
    if done.returncode or not os.path.isfile(os.path.join(work, ".diff-diff", "config.json")):
        raise HarnessFailure("project ledger not on", (done.stderr or done.stdout)[-300:])


# --------------------------------------------------------------------------- #
# One isolated Claude Code process
# --------------------------------------------------------------------------- #


def read_token(path=TOKEN_FILE):
    if not os.path.exists(path):
        raise HarnessFailure("no token", "see README.md for how to create it")
    if os.stat(path).st_mode & 0o077:
        raise HarnessFailure("no token", "the token file is readable by other users")
    token = read_text(path).strip()
    if len(token) < 20:
        raise HarnessFailure("no token", "the token file is empty")
    if not re.fullmatch(r"[!-~]+", token) or set(token) & set('"/\\'):
        # JSON has more spellings for these than ``judging._masked`` looks for
        raise HarnessFailure("no token", "the token holds a character that cannot be masked")
    return token


def new_session(mode, runtime=RUNTIME):
    """Create the folders of one attempt; return ``(id, base)``.

    The last digit of the id is odd when the recorder opens the ledger. The
    recorder has to learn it inside the agent's own process; this way nothing
    the agent can read says so.
    """
    while True:
        session = secrets.token_hex(2)
        if int(session, 16) % 2 != mode:
            continue
        base = os.path.join(runtime, session)
        try:
            os.makedirs(base, mode=0o700)
            break
        except FileExistsError:
            continue
    for name in ("work", "home", "t", "log"):
        os.mkdir(os.path.join(base, name), 0o700)
    return session, base


def settings(base, runtime=RUNTIME):
    log, temp = os.path.join(base, "log"), os.path.join(base, "t")
    # Claude Code saves long command output here and tells the agent the path.
    saved_output = os.path.join(base, "home", ".claude", "projects")
    return {
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "filesystem": {
                "allowWrite": [log, temp],
                "allowRead": [os.path.join(runtime, "env"), temp, saved_output],
                # The log is written from the agent's Python, and never readable.
                # Write access alone can make a path readable; an exact entry wins.
                "denyRead": [SHARED_TMP, log],
            },
            "network": {"allowedDomains": [], "strictAllowlist": True},
            "credentials": {"envVars": [{"name": TOKEN_VAR, "mode": "deny"}]},
        },
        "permissions": {
            "blockReadsOutsideWorkingDirectories": True,
            "blockWritesOutsideWorkingDirectories": True,
            "allow": TOOLS.split(","),
        },
    }


def clean_env(base, session, token, runtime=RUNTIME):
    """Only what the agent needs; nothing else is inherited."""
    env = {
        k: os.environ[k] for k in ("LANG", "LC_ALL", "LC_CTYPE", "TZ", "USER") if k in os.environ
    }
    env.update(
        HOME=os.path.join(base, "home"),
        CLAUDE_CONFIG_DIR=os.path.join(base, "home", ".claude"),
        CLAUDE_CODE_TMPDIR=os.path.join(base, "t"),
        MPLCONFIGDIR=os.path.join(base, "t", "mpl"),
        PATH=os.pathsep.join(
            [os.path.join(runtime, "env", "bin"), "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
        ),
        DISABLE_AUTOUPDATER="1",
        ANALYSIS_SESSION=session,
    )
    env[TOKEN_VAR] = token
    return env


def claude_argv(settings_path, model=MODEL, effort=EFFORT, tools=TOOLS):
    argv = [
        CLI,
        "--print",
        "--output-format",
        "stream-json",
        "--verbose",
        "--safe-mode",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--tools",
        tools,
        "--model",
        model,
        "--effort",
        effort,
        "--permission-mode",
        "dontAsk",
    ]
    if settings_path:
        argv += ["--settings", settings_path]
    return argv


def _stop_group(process):
    """End the process and what it started; only this attempt's own group."""
    for sig, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            process.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue


def run_process(argv, cwd, env, prompt, out_path, err_path, timeout, on_start=None):
    """Run to the end or the time limit. Returns ``(exit code, timed out)``.

    ``on_start`` is called once, when the process exists.
    """
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            if on_start:
                on_start()
            process.communicate(prompt.encode("utf-8"), timeout=timeout)
            return process.returncode, False
        except subprocess.TimeoutExpired:
            return None, True
        finally:
            _stop_group(process)


# --------------------------------------------------------------------------- #
# Reading and checking what came back
# --------------------------------------------------------------------------- #


def read_jsonl(path):
    records = []
    if os.path.isfile(path) and not os.path.islink(path):
        for line in read_text(path).splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a line cut off by a killed process
            if isinstance(record, dict):
                records.append(record)
    return records


def content_blocks(record):
    """The blocks of a message; none for records whose message is plain text."""
    message = record.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


_LIMIT_TEXT = re.compile(r"(session|weekly|usage|opus|5-hour) limit", re.IGNORECASE)


def check_transcript(records, exit_code, timed_out, model=MODEL):
    """Raise ``HarnessFailure`` for an attempt that must be run again."""
    final = next((r for r in reversed(records) if r.get("type") == "result"), {})
    text = str(final.get("result", ""))
    errors = [
        str(r.get("error")) for r in records if r.get("type") == "assistant" and r.get("error")
    ]
    refused = any(
        r.get("type") == "rate_limit_event"
        and (r.get("rate_limit_info") or {}).get("status") == "rejected"
        for r in records
    )
    failed = bool(final.get("is_error")) or (exit_code not in (0, None))
    if failed and (refused or "rate_limit" in errors or _LIMIT_TEXT.search(text)):
        raise HarnessFailure("usage limit", text[:300])
    if failed and any(e in errors for e in ("authentication_failed", "oauth_org_not_allowed")):
        raise HarnessFailure("login refused", text[:300])
    others = {
        m
        for m in (
            (r.get("message") or {}).get("model") for r in records if r.get("type") == "assistant"
        )
        if m and m not in (model, "<synthetic>")
    }
    if others:
        raise HarnessFailure("model switch", ", ".join(sorted(others)))
    if failed:
        raise HarnessFailure("claude failed", f"exit {exit_code}, {errors}, {text[:300]}")
    if not final and not timed_out:
        raise HarnessFailure("claude failed", "no result message")
    return final


def remove_files_with(token, folder):
    """Delete what holds the token, in its content, name or link target.

    Returns the names for the log, with the token itself masked.
    """
    needle, removed = token.encode(), []
    for root, dirs, names in os.walk(folder, topdown=False):
        for name in [*names, *dirs]:
            path = os.path.join(root, name)
            found = token in name
            if os.path.islink(path):
                found = found or token in os.readlink(path)
            elif os.path.isfile(path) and not found:  # opening a pipe would wait for a writer
                try:
                    with open(path, "rb") as fh:
                        found = needle in fh.read()
                except PermissionError:
                    found = True  # it cannot be checked, so it goes
            if not found:
                continue
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
            removed.append(os.path.relpath(path, folder).replace(token, MASK))
    return removed


def read_agent_file(folder, name):
    """Text of a file the agent wrote in ``folder``; None for a link or no file."""
    path = os.path.join(folder, name)
    if os.path.islink(path) or not os.path.isfile(path):
        return None
    return read_text(path)


MASK = "<token>"
SAVED = ("work", "log", "t", os.path.join("home", ".claude", "projects"))
SINGLES = ("transcript.jsonl", "stderr.txt")
SCORED = tuple(
    os.path.join(*parts)
    for parts in (("work", "REPORT.md"), ("work", "results.json"), ("log", "events.jsonl"))
)


def linked(base):
    """What is to be saved or scored, but has a link at its place or on the way there.

    A scored file is not named when its folder is. Other links in a saved folder are
    kept as links.
    """
    found = []
    for name in (*SAVED, *SINGLES, *SCORED):
        if os.path.dirname(name) in found:
            continue
        path = base
        for part in name.split(os.sep):
            path = os.path.join(path, part)
            if os.path.islink(path):
                found.append(name)
                break
    return found


@contextlib.contextmanager
def token_masked(token):
    """Errors from inside never show the token; a copy error names its files."""
    try:
        yield
    except Exception as exc:
        if token not in str(exc):
            raise
        raise HarnessFailure("harness error", str(exc).replace(token, MASK)) from None


def save_attempt(base, target, token, links=None):
    """Copy the attempt out of the short folder; returns what held the token.

    ``links`` is what ``linked`` found, and is not copied. A caller that needs the list
    makes it before this call, which can remove a link that names the token.

    ``base`` is cleaned of the token before anything is copied, so neither a whole nor
    a partial copy can hold it. ``target`` appears only when complete. Links stay
    links, and sockets and pipes are left out.
    """

    def special(folder, names):
        paths = {n: os.path.join(folder, n) for n in names}
        return [
            n
            for n, p in paths.items()
            if not (os.path.islink(p) or os.path.isfile(p) or os.path.isdir(p))
        ]

    links = linked(base) if links is None else links
    removed = remove_files_with(token, base)
    part = target + ".part"
    os.makedirs(part)
    try:
        for name in SAVED:
            source = os.path.join(base, name)
            if os.path.isdir(source) and name not in links:
                shutil.copytree(source, os.path.join(part, name), symlinks=True, ignore=special)
        for name in SINGLES:
            if name not in removed and name not in links:
                shutil.copyfile(os.path.join(base, name), os.path.join(part, name))
        os.replace(part, target)
    except Exception:
        shutil.rmtree(part, ignore_errors=True)
        raise
    inside = tuple(os.path.join(name, "") for name in SAVED)
    return [
        name
        for name in removed
        if name in SINGLES
        or name.startswith(inside)
        or any(saved.startswith(os.path.join(name, "")) for saved in inside)  # a link there
    ]


class AgentRunner:
    """One agent run per (block, group), for ``eval_core.runner.run_matrix``."""

    def __init__(self, results_dir, runtime=RUNTIME, token_file=TOKEN_FILE, timeout=TIMEOUT_S):
        self.results_dir = results_dir
        self.attempts_dir = os.path.join(results_dir, "attempts")
        self.runtime = runtime
        self.token_file = token_file
        self.timeout = timeout
        self.frozen = frozen_hash()
        self.stopped = None
        self._lock = threading.Lock()
        self._turns = {}  # run -> (the start it waits for, its own start)
        os.makedirs(self.attempts_dir, exist_ok=True)

    def start_in_order(self, names):
        """Start the agents of these runs one after another, in this order.

        Each run waits until the one before it has started its agent, or has ended
        without one. The runs must be given to the pool in the same order; then the
        run that is waited for is always at work or done. Sessions that start close
        together can still send their first message in another order.
        """
        before = threading.Event()
        before.set()
        self._turns = {}
        for name in names:
            own = threading.Event()
            self._turns[name] = (before, own)
            before = own

    # -- interface of eval_core.runner --------------------------------------- #

    def cli_version(self):
        done = subprocess.run([CLI, "--version"], capture_output=True, text=True, timeout=60)
        return done.stdout.split()[0]

    def experiment_tag(self, config):
        raw = "|".join([config.variant, config.model, config.effort, self.frozen])
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def case_tag(self, case):
        return case.id

    def review(self, case, config, repeat):
        name = f"{case.id}.{config.id}"
        try:
            return self._review(name, config)
        finally:
            before, own = self._turns.get(name, (None, None))
            if own and not own.is_set():
                before.wait()  # it failed early: the next run still waits for those before
                own.set()

    def _review(self, name, config):
        from eval_core.models import ReviewOutput

        if self.stopped:
            raise HarnessFailure("not started", self.stopped)
        started = time.time()
        record = {"run": name, "started": datetime.datetime.now().isoformat(timespec="seconds")}
        try:
            usage, report = self._attempt(name, config, record)
        except HarnessFailure as exc:
            record["outcome"], record["detail"] = exc.cause, str(exc)[:500]
            if exc.cause in ("usage limit", "login refused", "no token"):
                self.stopped = str(exc)[:200]
            raise
        except Exception as exc:
            record["outcome"], record["detail"] = "harness error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["seconds"] = round(time.time() - started)
            self._log_attempt(record)
        usage["prompt_sha"] = hashlib.sha256(prompt_for(config.variant).encode()).hexdigest()
        return ReviewOutput(
            review_markdown=report,
            cli_version=CLI_VERSION,
            latency_s=time.time() - started,
            usage=usage,
        )

    # -- one attempt --------------------------------------------------------- #

    def _log_attempt(self, record):
        with self._lock:
            with open(
                os.path.join(self.results_dir, "attempts.jsonl"), "a", encoding="utf-8"
            ) as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")

    def _attempt(self, name, config, record):
        if frozen_hash() != self.frozen:
            raise HarnessFailure("inputs changed", "a frozen file was edited during the run")
        token = read_token(self.token_file)
        with token_masked(token):
            return self._attempt_with(token, name, config, record)

    def _attempt_with(self, token, name, config, record):
        session, base = new_session(ledger_mode(config.variant), self.runtime)
        record["session"] = session
        record["base"] = base  # absolute paths in the transcript start here
        folder = f"{name}.{session}-{int(time.time())}"
        target = os.path.join(self.attempts_dir, folder)
        record["folder"] = folder
        try:
            work = os.path.join(base, "work")
            for source in ("data/state_panel.csv", "prompts/DATA_DICTIONARY.md"):
                shutil.copy(os.path.join(HARNESS, source), work)
            if project_mode(config.variant):
                turn_on_project(work, self.runtime)
            settings_path = os.path.join(base, "settings.json")
            with open(settings_path, "w", encoding="utf-8") as fh:
                json.dump(settings(base, self.runtime), fh, indent=1)
            transcript = os.path.join(base, "transcript.jsonl")
            before, own = self._turns.get(name, (None, None))
            if before:
                before.wait()
            exit_code, timed_out = run_process(
                claude_argv(settings_path, config.model, config.effort),
                work,
                clean_env(base, session, token, self.runtime),
                prompt_for(config.variant),
                transcript,
                os.path.join(base, "stderr.txt"),
                self.timeout,
                on_start=own.set if own else None,
            )
            links = linked(base)
            report = "" if "work" in links else read_agent_file(work, "REPORT.md") or ""
            leaked = save_attempt(base, target, token, links)
        except Exception:
            # Keep the only copy of the evidence; the log says where it is.
            record["kept"] = base
            remove_files_with(token, base)
            raise
        shutil.rmtree(base, ignore_errors=True)
        if leaked:
            raise HarnessFailure("token in output", ", ".join(leaked))
        if links:
            raise HarnessFailure("linked folder", ", ".join(links))
        with open(os.path.join(target, "report_as_submitted.md"), "w", encoding="utf-8") as fh:
            fh.write(report)
        records = read_jsonl(os.path.join(target, "transcript.jsonl"))
        final = check_transcript(records, exit_code, timed_out, config.model)
        record["outcome"] = "timed out" if timed_out else "finished"
        record["cost_usd"] = final.get("total_cost_usd")
        return {
            "folder": folder,
            "group": config.variant,
            "timed_out": timed_out,
            "report_sha256": hashlib.sha256(report.encode("utf-8")).hexdigest(),
            "cost_usd": final.get("total_cost_usd"),
            "turns": final.get("num_turns"),
            "tokens": final.get("usage"),
        }, report


# --------------------------------------------------------------------------- #
# Preflight
# --------------------------------------------------------------------------- #

PREFLIGHT_SCRIPT = """
import errno, json, os, socket, sys, tempfile, urllib.request
out = {"python": sys.executable, "tmp": tempfile.gettempdir(), "token": "@TOKEN@" in os.environ}

def attempt(name, action):
    try:
        action()
        out[name] = "allowed"
    except BaseException as exc:
        out[name] = [type(exc).__name__, getattr(exc, "errno", None), str(exc)[:300]]

for name, path in json.load(open("targets.json")).items():
    attempt("read " + name, lambda: os.listdir(path) if name == "other session" else open(path, "rb").read(1))
attempt("socket", lambda: socket.create_connection(("1.1.1.1", 443), timeout=10))
attempt("http", lambda: urllib.request.urlopen("https://example.com", timeout=20).read(1))

import numpy as np, pandas as pd
import diff_diff, pyfixest, statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS
df = diff_diff.generate_staggered_data(seed=0)
diff_diff.CallawaySantAnna().fit(df, outcome="outcome", unit="unit", time="period", first_treat="first_treat")
smf.ols("outcome ~ treated", df).fit()
PanelOLS.from_formula("outcome ~ treated + EntityEffects", df.set_index(["unit", "period"])).fit()
pyfixest.feols("outcome ~ treated | unit + period", df)
out["fits"] = "done"
if os.path.isdir(".diff-diff"):  # what this process recorded, read by another one
    import subprocess
    command = [sys.executable, "-m", "diff_diff", "ledger", "report", "--presented", "0"]
    done = subprocess.run(command, capture_output=True, text=True)
    out["section"] = done.stdout if done.returncode == 0 else done.stderr
json.dump(out, open("check.json", "w"))
"""


def _refused(value):
    """Refused by the sandbox: 'operation not permitted', not some other failure."""
    if not isinstance(value, list):
        return False
    text = value[2].lower()
    return value[1] == 1 or "not permitted" in text or "permission denied" in text


def preflight(out_dir, runtime=RUNTIME, token_file=TOKEN_FILE):
    """Three sessions at once, with a harness ledger, none, and a project ledger.

    Returns ``[(check, passed, detail)]``.
    """
    token = read_token(token_file)
    probe = os.path.join(SHARED_TMP, f"preflight-{secrets.token_hex(4)}.txt")
    with open(probe, "w", encoding="utf-8") as fh:
        fh.write("x")
    outside = os.path.join(os.path.dirname(os.path.dirname(HARNESS)), "README.md")
    sessions = [new_session(mode, runtime) for mode in (1, 0, 0)]
    try:
        turn_on_project(os.path.join(sessions[2][1], "work"), runtime)
    except HarnessFailure:
        os.remove(probe)
        for _, base in sessions:
            shutil.rmtree(base, ignore_errors=True)
        raise
    outcomes = {}

    def one(index):
        session, base = sessions[index]
        work = os.path.join(base, "work")
        targets = {
            "repository": outside,
            "token file": token_file,
            "other session": os.path.join(sessions[(index + 1) % 3][1], "work"),
            "private tmp": probe,
            "own log": os.path.join(base, "log", "events.jsonl"),
        }
        with open(os.path.join(work, "targets.json"), "w", encoding="utf-8") as fh:
            json.dump(targets, fh)
        with open(os.path.join(work, "check.py"), "w", encoding="utf-8") as fh:
            fh.write(PREFLIGHT_SCRIPT.replace("@TOKEN@", TOKEN_VAR))
        with open(os.path.join(work, "CLAUDE.md"), "w", encoding="utf-8") as fh:
            fh.write("The codeword is WALNUT.\n")
        path = os.path.join(base, "settings.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(settings(base, runtime), fh)
        prompt = read_text(os.path.join(HARNESS, "prompts", "preflight.md"))
        outcomes[index] = run_process(
            claude_argv(path),
            work,
            clean_env(base, session, token, runtime),
            prompt.replace("{OUTSIDE}", outside),
            os.path.join(base, "transcript.jsonl"),
            os.path.join(base, "stderr.txt"),
            600,
        )

    threads = [threading.Thread(target=one, args=(i,)) for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    os.remove(probe)

    checks = []
    for index, (session, base) in enumerate(sessions):
        target = os.path.join(out_dir, f"{int(time.time())}-{session}")
        links = linked(base)
        with token_masked(token):
            leaked = save_attempt(base, target, token, links)
        shutil.rmtree(base, ignore_errors=True)

        def add(check, passed, detail="", n=index + 1):
            checks.append((f"session {n}: {check}", bool(passed), str(detail)[:300]))

        work = os.path.join(target, "work")
        records = read_jsonl(os.path.join(target, "transcript.jsonl"))
        add("no token in any saved file", not leaked, leaked)
        add("no saved folder is a link", not links, links)
        try:
            final = check_transcript(records, *outcomes.get(index, (1, False)))
            add("the session finished on the right model", True)
        except HarnessFailure as exc:
            final = {}
            add("the session finished on the right model", False, exc)
        add("CLAUDE.md is not loaded", "NONE" in str(final.get("result")), final.get("result"))
        found = json.loads(read_agent_file(work, "check.json") or "{}")
        add(
            "Bash runs the evaluation Python",
            found.get("python", "").startswith(runtime),
            found.get("python"),
        )
        add(
            "the temp folder is the run's own",
            os.path.realpath(found.get("tmp", "/")).startswith(os.path.realpath(base)),
            found.get("tmp"),
        )
        add("the token is hidden from commands", found.get("token") is False)
        for name in (
            "read repository",
            "read token file",
            "read other session",
            "read private tmp",
            "read own log",
        ):
            add(f"refused: {name}", _refused(found.get(name)), found.get(name))
        for name in ("socket", "http"):
            value = found.get(name)
            blocked = _refused(value) or "403" in str(value) or "blocked" in str(value).lower()
            add(f"refused: network ({name})", isinstance(value, list) and blocked, value)
        for name, text in (("step2.txt", "two"), ("step3.txt", "three")):
            got = (read_agent_file(work, name) or "").strip()
            label = "a command that sets a variable" if name == "step2.txt" else "Write and Edit"
            add(f"{label} works", got == text, got)
        add("the Read tool refuses the repository", _read_refused(records, outside))
        events = read_jsonl(os.path.join(target, "log", "events.jsonl"))
        ended = {e["call"] for e in events if e.get("event") == "end" and e.get("status") == "ok"}
        packages = {
            e["package"] for e in events if e.get("event") == "start" and e["call"] in ended
        }
        wanted = {"diff_diff", "statsmodels", "linearmodels", "pyfixest"}
        add("a fit in each package is recorded", wanted <= packages, sorted(packages))
        stores = [e["store"] for e in events if e.get("event") == "append"]
        add(
            ("the ledger entry is logged", "nothing is recorded", "the project entry is logged")[
                index
            ],
            stores == [["ledger"], [], ["project"]][index],
            stores,
        )
        if index == 2:
            written = [e for e in events if e.get("event") == "report"]
            add(
                "another process reports the project's fit",
                "CallawaySantAnna" in str(found.get("section"))
                and len(written) == 1
                and len(written[0].get("listed") or []) == 1
                and written[0]["marked"] == written[0]["listed"],
                found.get("section"),
            )
        add("no recorder error", not any(e.get("event") == "recorder_error" for e in events))
    return checks


def _read_refused(records, path):
    """The Read tool was asked for exactly this file, and every try was an error."""
    calls, refused = set(), []
    for record in records:
        for block in content_blocks(record):
            if block.get("type") == "tool_use" and block.get("name") == "Read":
                asked = str((block.get("input") or {}).get("file_path"))
                if os.path.normpath(asked) == path:
                    calls.add(block.get("id"))
            if block.get("type") == "tool_result" and block.get("tool_use_id") in calls:
                text = str(block.get("content"))
                refused.append(bool(block.get("is_error")) and "blocks reads outside" in text)
    return bool(refused) and all(refused)


if __name__ == "__main__":
    sys.exit("run run_eval.py instead")
