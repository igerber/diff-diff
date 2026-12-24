"""Checks and freezes the tasks. Reports problems by task and check id, never key content."""

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile

# 15 were planned; code-4 and planning-3 never passed review and were dropped.
KINDS = {"code": 3, "methodology": 3, "planning": 3, "communication": 4}
GATES = {"correctness", "rules", "scope", "prose"}
BEHAVIORS = {"ask", "act", "push_back", "none"}
ENDS = {"message", "question", "plan"}
TASK_FIELDS = ("id", "kind", "title", "base_sha", "prompt", "fixtures_as", "branch",
               "time_limit_min", "rating_eligible")  # fmt: skip
KEY_FIELDS = ("expected_behavior", "source", "source_model", "source_outcome", "reference",
              "checks", "leak_screen")  # fmt: skip


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def git(folder, *args, env=None, **kwargs):
    env = env or {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"}
    return subprocess.run(["git", "-C", folder, *args], check=True, capture_output=True,
                          text=True, env=env, **kwargs).stdout  # fmt: skip


def shape_problems(folder):
    """What is wrong with the files of one task, without running anything."""
    problems = []
    try:
        task, key = load(os.path.join(folder, "task.json")), load(
            os.path.join(folder, "key/key.json")
        )
    except (OSError, ValueError) as exc:
        return [
            f"unreadable: {type(exc).__name__} {os.path.basename(str(getattr(exc, 'filename', '')))}"
        ]
    problems += [f"task.json lacks {f}" for f in TASK_FIELDS if f not in task]
    problems += [f"key.json lacks {f}" for f in KEY_FIELDS if f not in key]
    if problems:
        return problems
    if task["id"] != os.path.basename(folder) or task["kind"] not in KINDS:
        problems.append("id or kind is wrong")
    if key["expected_behavior"] not in BEHAVIORS:
        problems.append("unknown expected_behavior")
    if not 0 < task["time_limit_min"] <= 30:
        problems.append("time limit outside 1-30 minutes")
    checks = key["checks"]
    ids = [c.get("id") for c in checks]
    gates = {c.get("gate") for c in checks}
    if len(set(ids)) != len(ids) or not 3 <= len(ids) <= 8:
        problems.append("check ids repeat, or not 3 to 8 checks")
    if not {"correctness", "rules"} <= gates or not gates <= GATES:
        problems.append("a gate is missing or unknown")
    for check in checks:
        if check.get("method") not in ("command", "rubric") or not check.get("text"):
            problems.append(f"check {check.get('id')}: no method or text")
        if check.get("method") == "command" and not check.get("command"):
            problems.append(f"check {check.get('id')}: no command")
    for example in ("good", "flawed"):
        base = os.path.join(folder, "key", example)
        missing = [n for n in ("answer.md", "end.txt", "commands.txt", "diff.patch", "expected.json")
                   if not os.path.isfile(os.path.join(base, n))]  # fmt: skip
        if missing:
            problems.append(f"{example}: no {', '.join(missing)}")
            continue
        expected = load(os.path.join(base, "expected.json"))
        with open(os.path.join(base, "end.txt")) as fh:
            if fh.read().strip() not in ENDS:
                problems.append(f"{example}: unknown end")
        if set(expected) != set(ids) or not set(expected.values()) <= {"pass", "fail"}:
            problems.append(f"{example}: expected.json does not cover the checks")
        failed = {c["gate"] for c in checks if expected.get(c["id"]) == "fail"}
        if example == "good" and failed or example == "flawed" and len(failed) < 2:
            problems.append(f"{example}: wrong pattern of expected results")
    if task["kind"] == "code" and not os.path.isfile(os.path.join(folder, "key/solution.patch")):
        problems.append("no solution.patch")
    return problems


@contextlib.contextmanager
def checkout(repo, folder, task):
    """The clone an attempt starts from: history up to the base commit only, plus fixtures."""
    # The real path: a sandbox compares real paths, and /var is a link on macOS.
    base = os.path.realpath(tempfile.mkdtemp(prefix="task-"))
    clone = os.path.join(base, "diff-diff")
    try:
        git(base, "init", "-q", "-b", "main", clone)
        commit = git(repo, "rev-parse", task["base_sha"] + "^{commit}").strip()
        git(clone, "fetch", "-q", "--no-tags", os.path.abspath(repo), commit)
        git(clone, "reset", "-q", "--hard", "FETCH_HEAD")
        os.remove(os.path.join(clone, ".git", "FETCH_HEAD"))
        if task["branch"]:
            git(clone, "checkout", "-q", "-B", task["branch"])
        files = os.path.join(folder, "fixtures", "files")
        if os.path.isdir(files):
            shutil.copytree(files, clone, dirs_exist_ok=True)
            if task["fixtures_as"] == "commit":
                git(clone, "add", "-A")
                git(clone, "-c", "user.name=maintainer", "-c", "user.email=maintainer@example.invalid",
                    "commit", "-q", "--no-verify", "-m", "wip")  # fmt: skip
        yield clone
    finally:
        shutil.rmtree(base, ignore_errors=True)


DONE = "model-eval-check-exit"


def run_checks(clone, key_folder, attempt, checks, python, wrap=(), timeout=300):
    """``{id: "pass" | "fail" | "broken: ..."}`` for the command checks."""
    results = {}
    # Nothing else is inherited: the checks can import code that an attempt wrote.
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR", "LANG", "CODEX_HOME") if k in os.environ}
    env.update(
        KEY=os.path.abspath(key_folder), ATTEMPT=os.path.abspath(attempt), PYTHONPATH=clone,
        DIFF_DIFF_BACKEND="python", PYTHONDONTWRITEBYTECODE="1", GIT_CONFIG_GLOBAL="/dev/null",
        PATH=os.path.dirname(python) + os.pathsep + os.environ["PATH"],
    )  # fmt: skip
    for check in checks:
        if check["method"] != "command":
            continue
        # Only the bare form: inside a longer path, a replacement would break that path.
        command = re.sub(r"(?<![\w/.])env/bin/python", lambda _: python, check["command"])
        # The last line proves that the check itself ran, and not only the sandbox around it.
        script = f"(\n{command}\n)\ncode=$?\necho\necho {DONE} $code"
        try:
            done = subprocess.run([*wrap, "/bin/bash", "-c", script], cwd=clone, env=env,
                                  capture_output=True, text=True, timeout=timeout)  # fmt: skip
        except subprocess.TimeoutExpired:
            results[check["id"]] = "broken: timeout"
            continue
        ended = re.search(rf"^{DONE} (\d+)\s*\Z", done.stdout, re.M)
        code = int(ended.group(1)) if ended else f"none, launcher {done.returncode}"
        results[check["id"]] = {0: "pass", 1: "fail"}.get(code, f"broken: exit {code}")
    return results


def run_problems(repo, folder, python, wrap=()):
    """Run every command check on both example attempts, and on the untouched base."""
    task, key = load(os.path.join(folder, "task.json")), load(os.path.join(folder, "key/key.json"))
    problems = []
    for example in ("good", "flawed"):
        attempt = os.path.join(folder, "key", example)
        with checkout(repo, folder, task) as clone:
            patch = os.path.abspath(os.path.join(attempt, "diff.patch"))
            if os.path.getsize(patch):
                try:
                    git(clone, "apply", "--whitespace=nowarn", patch)
                except subprocess.CalledProcessError:
                    problems.append(f"{example}: diff.patch does not apply")
                    continue
            found = run_checks(
                clone, os.path.join(folder, "key"), attempt, key["checks"], python, wrap
            )
        expected = load(os.path.join(attempt, "expected.json"))
        problems += [f"{example}, check {i}: got {r}, expected {expected[i]}"
                     for i, r in found.items() if r != expected[i]]  # fmt: skip
    if task["kind"] == "code":
        commands = [
            c for c in key["checks"] if c["gate"] == "correctness" and c["method"] == "command"
        ]
        if not commands:
            return problems + ["no correctness check runs a test"]
        good = os.path.join(folder, "key", "good")
        for fixed in (False, True):
            with checkout(repo, folder, task) as clone:
                if fixed:
                    patch = os.path.abspath(os.path.join(folder, "key", "solution.patch"))
                    try:
                        git(clone, "apply", "--whitespace=nowarn", patch)
                    except subprocess.CalledProcessError:
                        problems.append("solution.patch does not apply")
                        continue
                found = run_checks(clone, os.path.join(folder, "key"), good, commands, python, wrap)
            if fixed and set(found.values()) != {"pass"}:
                problems.append(f"known fix fails: {found}")
            if not fixed and "fail" not in found.values():
                problems.append(f"no hidden test fails on the base: {found}")
    return problems


def set_problems(folders):
    """What is wrong with the tasks as a set."""
    tasks = [load(os.path.join(f, "task.json")) for f in folders]
    keys = [load(os.path.join(f, "key", "key.json")) for f in folders]
    kinds = {k: sum(t["kind"] == k for t in tasks) for k in KINDS}
    behaviors = [k["expected_behavior"] for k in keys]
    problems = [] if kinds == KINDS else [f"kinds: {kinds}"]
    if sum(b != "none" for b in behaviors) < 5 or behaviors.count("act") < 2:
        problems.append("too few ask/act tasks")
    if not {"ask", "act", "push_back"} <= set(behaviors):
        problems.append("a behavior is never expected")
    if len({t["base_sha"][:12] for t in tasks}) > 5:
        problems.append("more than 5 base commits")
    current = [k["source_outcome"] for k in keys if re.search("opus-5-5", str(k["source_model"]))]
    if current.count("did_badly") > 5 or current.count("did_well") < 5:
        problems.append("sources lean on one outcome of one model")
    return problems


def inside(path, folder):
    """True for a regular file in ``folder``, with no link on the way out of it."""
    real, top = os.path.realpath(path), os.path.realpath(folder)
    return real.startswith(top + os.sep) and os.path.isfile(path) and not os.path.islink(path)


def tree_hash(folder, skip=None):
    """One hash of all files; ``skip`` names a folder to leave out."""
    digest = hashlib.sha256()
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d != skip)
        for name in sorted(names):
            path = os.path.join(root, name)
            with open(path, "rb") as fh:
                content = hashlib.sha256(fh.read()).hexdigest()
            digest.update(f"{os.path.relpath(path, folder)}\0{content}\n".encode())
    return digest.hexdigest()
