#!/usr/bin/env python3
"""The mechanical steps of a release from a branch.

Why this exists
---------------
A release is cut on the branch ``release-X.Y.Z``, so ``main`` stays open while the tests run.
``/bump-version`` (``.claude/commands/bump-version.md``) has the steps and says when the user is
asked. The checks that are easy to get wrong live here: that a green result belongs to exactly
the commit being tagged, that the notes and versions in that commit are the released ones, and
that nothing is published twice. A ``v*`` tag cannot be moved or deleted, and PyPI never takes
a second upload of a version.

Subcommands, in order::

    base        are main's own test runs green at the commit to release from?
    start       run the full checks on the release branch's head
    watch       wait until they pass, or until one fails
    publish     check everything, then create the tag and the GitHub release (starts the upload)
    verify      wait for the upload, and compare PyPI's files with the expected ones
    merge-back  merge the release PR into main with a merge commit

``publish`` cannot know that the user agreed or that every P0/P1 finding has a ruling. Those
are rules of the command. ``publish --dry-run`` makes every check and publishes nothing.

All ``gh`` and ``git`` calls are argv lists with a time limit.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pr_review_watch import (  # noqa: E402
    FREEZE_LABEL,
    CommandError,
    Runner,
    _json,
    _out,
    _pr_numbers,
    fetch_comments,
    find_review,
    is_ancestor,
    run_command,
)


class Check(NamedTuple):
    workflow: str
    inputs: List[str]
    title: Optional[str]  # what the run's title must be, when the title says what it tested


# What must pass on the exact commit that is tagged.
CHECKS = (
    Check("rust-test.yml", ["-f", "lane=full"], "Rust Backend Tests (lane full)"),
    Check("release-build-check.yml", [], None),
    Check("docs-tests.yml", [], None),
    Check("notebooks.yml", [], None),
    Check("tooling-tests.yml", [], None),
)
# What runs when something merges to main.
MAIN_WORKFLOWS = (
    "lint.yml",
    "rust-test.yml",
    "docs-tests.yml",
    "notebooks.yml",
    "tooling-tests.yml",
    "mmm-interop.yml",
)
# What the label starts on the release PR, which always changes `pyproject.toml`.
PR_WORKFLOWS = (*(check.workflow for check in CHECKS), "mmm-interop.yml")
# The required checks of main's branch protection.
CI_GATE, LINT_GATE = "CI Gate / CI Gate", "Lint / Lint Gate"
# Reports an uneven split of the fallback tests. `continue-on-error` keeps its run green.
ADVISORY_JOBS = {"Fallback balance"}
WHEEL_PLATFORMS = ("manylinux_2_28_x86_64", "manylinux_2_28_aarch64", "macosx_11_0_arm64")
WHEEL_PLATFORMS += ("win_amd64",)

POLL_S = 120
LISTED_S = 5 * 60
APPEAR_S = 10 * 60
DEADLINE_S = 5 * 60 * 60
PYPI_S = 15 * 60
MAX_CONSECUTIVE_FAILURES = 10
PUBLISH_TIMEOUT_S = 120
# GitHub takes 125,000 characters, and its own list of pull requests is added to ours.
MAX_NOTES = 90_000

_ACTIVE = "active"
_BAD = {"failure", "cancelled", "timed_out", "startup_failure", "action_required", "stale"}


class Refused(RuntimeError):
    """A check does not hold; the message says which."""


class Unknown(RuntimeError):
    """The release may or may not exist now."""


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def branch_of(version: str) -> str:
    return f"release-{version}"


def remote_sha(run: Runner, ref: str) -> Optional[str]:
    """What ``origin`` has at the full ref ``ref`` now; None when it does not exist."""
    # For an annotated tag, the `^{}` line names the commit.
    lines = _out(run, ["git", "ls-remote", "origin", ref, f"{ref}^{{}}"]).splitlines()
    found = {name: sha for sha, name in (line.split("\t") for line in lines)}
    return found.get(f"{ref}^{{}}", found.get(ref))


def workflow_runs(run: Runner, workflow: str, **query: str) -> List[Dict[str, Any]]:
    """Newest first."""
    params = "&".join(f"{key}={value}" for key, value in query.items())
    path = f"repos/{{owner}}/{{repo}}/actions/workflows/{workflow}/runs?{params}&per_page=50"
    return sorted(_json(run, ["gh", "api", path])["workflow_runs"], key=lambda r: -r["id"])


def outcome(workflow_run: Optional[Dict[str, Any]]) -> str:
    if workflow_run is None:
        return "missing"
    if workflow_run["status"] != "completed":
        return _ACTIVE
    return workflow_run["conclusion"] or "unknown"


def check_runs(run: Runner, version: str, commit: str) -> Dict[str, Optional[Dict[str, Any]]]:
    """For each required check, its newest run on exactly ``commit``."""
    found: Dict[str, Optional[Dict[str, Any]]] = {}
    for check in CHECKS:
        runs = workflow_runs(
            run, check.workflow, event="workflow_dispatch", branch=branch_of(version)
        )
        found[check.workflow] = next(
            (
                r
                for r in runs
                if r["head_sha"] == commit and check.title in (None, r["display_title"])
            ),
            None,
        )
    return found


def triggers_changed(run: Runner, workflow: str, since: str, commit: str) -> bool:
    """Whether a push to main with the changes ``since..commit`` starts the workflow."""
    if since == commit:
        return False
    text = _out(run, ["git", "show", f"{commit}:.github/workflows/{workflow}"])
    push = re.search(r"^  push:\n((?:    .*\n|\s*\n|\s*#.*\n)*)", text, re.MULTILINE)
    if push is None:
        raise CommandError(f"{workflow} has no push trigger")
    if "    paths" not in push[1]:
        return True  # it runs for every push
    patterns = re.findall(r"^      - '([^']+)'$", push[1], re.MULTILINE)
    # An entry in another form must not be dropped silently. The other list is `branches`.
    entries = len(re.findall(r"^ *-", push[1], re.MULTILINE))
    if len(patterns) != entries or "\n    branches: [main]\n" not in f"\n{push[1]}":
        raise CommandError(f"the push paths of {workflow} cannot be read")
    # Each pattern means the same as git's `glob` ones, and for GitHub the last match decides.
    files: Set[str] = set()
    diff = ["git", "diff", "--name-only", "--no-renames", "-z", since, commit, "--"]
    for pattern in patterns:
        matched = set(_out(run, [*diff, f":(top,glob){pattern.lstrip('!')}"]).split("\0")) - {""}
        files = files - matched if pattern.startswith("!") else files | matched
    return bool(files)


def pr_checks(run: Runner, number: int) -> List[Tuple[str, str]]:
    """The PR's checks: "workflow / name", and pass, fail, pending, skipping or cancel."""
    # Exits non-zero for red or pending checks, but prints them all the same.
    result = run(["gh", "pr", "checks", str(number), "--json", "workflow,name,bucket"], 60)
    try:
        return [(f"{c['workflow']} / {c['name']}", c["bucket"]) for c in json.loads(result.stdout)]
    except ValueError:
        raise CommandError(f"the checks of PR #{number} cannot be read") from None


def failed_jobs(run: Runner, run_id: int) -> List[str]:
    path = f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/jobs?per_page=100"
    jobs = _json(run, ["gh", "api", path])["jobs"]
    return [
        f"{job['name']} ({job['conclusion']}) {job['html_url']}"
        for job in jobs
        if job["conclusion"] in _BAD and job["name"] not in ADVISORY_JOBS
    ]


def release_pr(run: Runner, version: str, state: str = "open") -> Dict[str, Any]:
    fields = "number,url,headRefOid,baseRefName,isCrossRepository,mergeable,labels"
    argv = ["gh", "pr", "list", "--head", branch_of(version), "--state", state, "--json", fields]
    prs = [p for p in _json(run, argv) if not p["isCrossRepository"] and p["baseRefName"] == "main"]
    if len(prs) != 1:
        raise Refused(f"{len(prs)} {state} PRs from {branch_of(version)} to main, expected one")
    return prs[0]


# ---------------------------------------------------------------------------
# The content of the release commit
# ---------------------------------------------------------------------------


def notes_section(changelog: str, version: str) -> Optional[re.Match[str]]:
    """The version's section of the changelog: its date and its text."""
    header = rf"^## \[{re.escape(version)}\] - (?P<date>\d{{4}}-\d\d-\d\d)[ ]*\n"
    return re.search(rf"{header}(?P<text>.*?)(?=^## \[|^\[|\Z)", changelog, re.M | re.S)


def content_problems(run: Runner, version: str, commit: str, today: str) -> List[str]:
    """What is wrong with the versions, dates and notes in ``commit``."""

    def show(path: str) -> str:
        return _out(run, ["git", "show", f"{commit}:{path}"])

    problems = []
    quoted = re.escape(version)
    for path, line in (
        ("diff_diff/__init__.py", rf'__version__ = "{quoted}"'),
        ("pyproject.toml", rf'version = "{quoted}"'),
        ("rust/Cargo.toml", rf'version = "{quoted}"'),
        ("diff_diff/guides/llms-full.txt", rf"- Version: {quoted}"),
        ("CITATION.cff", rf'version: "{quoted}"'),
        ("CITATION.cff", rf'date-released: "{today}"'),
    ):
        if not re.search(rf"^{line}$", show(path), re.MULTILINE):
            problems.append(f"{path} has no line {line.replace(chr(92), '')!r}")
    changelog = show("CHANGELOG.md")
    section = notes_section(changelog, version)
    if section is None or not section["text"].strip():
        problems.append(f"CHANGELOG.md has no notes for {version}")
    elif section["date"] != today:
        problems.append(f"CHANGELOG.md dates {version} {section['date']}, today is {today}")
    if not re.search(rf"^\[{quoted}\]: \S+$", changelog, re.MULTILINE):
        problems.append(f"CHANGELOG.md has no comparison link for {version}")
    names = _out(run, ["git", "ls-tree", "--name-only", commit, "changelog.d/"]).split()
    left = [n for n in names if n != "changelog.d/README.md"]
    if left:
        problems.append(f"uncompiled release notes: {', '.join(left)}")
    return problems


def release_body(run: Runner, version: str, commit: str) -> str:
    changelog = _out(run, ["git", "show", f"{commit}:CHANGELOG.md"])
    section = notes_section(changelog, version)
    assert section is not None  # content_problems() came first
    text = section["text"].strip()
    if len(text) <= MAX_NOTES:
        return text + "\n"
    repo = _json(run, ["gh", "api", "repos/{owner}/{repo}"])
    return f"See the [release notes]({repo['html_url']}/blob/v{version}/CHANGELOG.md).\n"


def expected_files(run: Runner, version: str) -> Set[str]:
    """The files PyPI must have: a wheel per Python and platform, and the source package."""
    tag = f"refs/tags/v{version}"
    _out(run, ["git", "fetch", "--quiet", "--no-tags", "origin", tag])
    project = _out(run, ["git", "show", f"{remote_sha(run, tag)}:pyproject.toml"])
    pythons = re.findall(r'"Programming Language :: Python :: 3\.(\d+)"', project)
    if not pythons:
        raise Refused("pyproject.toml names no Python versions")
    files = {
        f"diff_diff-{version}-cp3{py}-cp3{py}-{platform}.whl"
        for py in pythons
        for platform in WHEEL_PLATFORMS
    }
    return files | {f"diff_diff-{version}.tar.gz"}


def pypi_files(version: str) -> Set[str]:
    """The files PyPI has for this version; empty when it does not know the version."""
    url = f"https://pypi.org/pypi/diff-diff/{version}/json"
    request = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return {entry["filename"] for entry in json.load(response)["urls"]}
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return set()
        raise CommandError(f"PyPI answered {exc.code}") from None
    except (OSError, ValueError, KeyError) as exc:
        raise CommandError(f"PyPI cannot be read: {exc}") from None


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


class Release:
    def __init__(
        self,
        run: Runner = run_command,
        pypi: Callable[[str], Set[str]] = pypi_files,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        today: Callable[[], datetime.date] = datetime.date.today,
        say: Callable[[str], None] = print,
    ):
        self.run, self.pypi, self.clock, self.sleep = run, pypi, clock, sleep
        self.today, self.say = today, say

    def _until(
        self, look: Callable[[], Optional[int]], deadline_s: float, poll_s: float = POLL_S
    ) -> int:
        """Repeat ``look`` until it returns an exit code. A few failed reads are ridden out."""
        end = self.clock() + deadline_s
        failures = 0
        while True:
            try:
                code = look()
                failures = 0
            except CommandError as exc:
                code, failures = None, failures + 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise CommandError(f"{failures} failed reads in a row, last: {exc}") from None
            if code is not None:
                return code
            if self.clock() >= end:
                self.say("outcome: timeout")
                return 1
            self.sleep(poll_s)

    def base(self, commit: Optional[str]) -> int:
        _out(self.run, ["git", "fetch", "--quiet", "origin", "main"])
        main = _out(self.run, ["git", "rev-parse", "refs/remotes/origin/main"]).strip()
        commit = commit or main
        if not is_ancestor(self.run, commit, main):
            raise Refused(f"{commit} is not on origin/main")
        if self.run(["git", "cat-file", "-e", f"{commit}:.claude/scripts/release.py"], 60)[0]:
            raise Refused(f"{commit} is too old to be released with this script")

        def newest(workflow: str, **query: str) -> Optional[Dict[str, Any]]:
            for r in workflow_runs(self.run, workflow, branch="main", **query):
                known = self.run(["git", "cat-file", "-e", r["head_sha"]], 60).returncode == 0
                if known and is_ancestor(self.run, r["head_sha"], commit):
                    return r
            return None

        states = {f"{w} (merge)": newest(w, event="push") for w in MAIN_WORKFLOWS}
        states["rust-test.yml (nightly)"] = newest("rust-test.yml", event="schedule")
        self.say(f"commit: {commit}\nmain: {main}")
        ok = True
        # An older run still speaks for the commit when nothing since then starts the workflow.
        for workflow in MAIN_WORKFLOWS:
            r = states[f"{workflow} (merge)"]
            if r and triggers_changed(self.run, workflow, r["head_sha"], commit):
                self.say(f"{workflow}: no run yet for the changes since {r['head_sha'][:8]}")
                ok = False
        for name, r in states.items():
            state = outcome(r)
            ok = ok and state == "success"
            self.say(f"{name}: {state}" + (f" at {r['head_sha'][:8]} {r['html_url']}" if r else ""))
        self.say(f"outcome: {'green' if ok else 'not green'}")
        return 0 if ok else 1

    def _head(self, version: str) -> str:
        sha = remote_sha(self.run, f"refs/heads/{branch_of(version)}")
        if sha is None:
            raise Refused(f"origin has no branch {branch_of(version)}")
        return sha

    def start(self, version: str) -> int:
        commit = self._head(version)
        local = _out(self.run, ["git", "rev-parse", "HEAD"]).strip()
        if local != commit:
            raise Refused(f"HEAD is {local}, but {branch_of(version)} on origin is {commit}")
        problems = content_problems(self.run, version, commit, self.today().isoformat())
        if problems:
            raise Refused("; ".join(problems))
        current = check_runs(self.run, version, commit)
        started: Dict[str, int] = {}
        for check in CHECKS:
            # Runs of an earlier commit prove nothing any more and hold runners.
            old = workflow_runs(
                self.run, check.workflow, event="workflow_dispatch", branch=branch_of(version)
            )
            for r in old:
                if r["head_sha"] != commit and outcome(r) == _ACTIVE:
                    # It may have finished meanwhile, so a failure here does not matter.
                    self.run(["gh", "run", "cancel", str(r["id"])], 60)
                    self.say(f"{check.workflow}: cancelled the run of {r['head_sha'][:8]}")
            state = outcome(current[check.workflow])
            if state in (_ACTIVE, "success"):
                self.say(f"{check.workflow}: already {state}")
                continue
            argv = ["gh", "workflow", "run", check.workflow, "--ref", branch_of(version)]
            _out(self.run, [*argv, *check.inputs])
            before = current[check.workflow]
            started[check.workflow] = before["id"] if before else 0
            self.say(f"{check.workflow}: started")
        self.say(f"commit: {commit}")

        # GitHub lists a new run only after some seconds. Without this wait, `watch` could
        # report the failed run that the new one replaces.
        def listed() -> Optional[int]:
            runs = check_runs(self.run, version, commit)
            newest = {name: (runs[name] or {"id": 0})["id"] for name in started}
            return 0 if all(newest[name] > old for name, old in started.items()) else None

        return self._until(listed, LISTED_S, poll_s=5)

    def watch(self, version: str) -> int:
        commit = self._head(version)
        begin = self.clock()

        def look() -> Optional[int]:
            runs = check_runs(self.run, version, commit)
            states = {name: outcome(r) for name, r in runs.items()}
            failed = []
            for name, r in runs.items():
                if r is None:
                    continue
                if states[name] != "success":
                    jobs = failed_jobs(self.run, r["id"])
                    if states[name] != _ACTIVE and not jobs:
                        jobs = [f"run {states[name]} {r['html_url']}"]
                    failed += [f"{name}: {job}" for job in jobs]
            waiting = [n for n, s in states.items() if s in (_ACTIVE, "missing")]
            # GitHub lists a new run only after a while.
            lost = "missing" in states.values() and self.clock() - begin >= APPEAR_S
            if not failed and not lost and waiting:
                return None
            self.say(f"commit: {commit}")
            for name, state in states.items():
                self.say(f"{name}: {state}")
            for line in failed:
                self.say(f"failed: {line}")
            good = not failed and not waiting
            self.say(f"outcome: {'passed' if good else 'failed' if failed else 'missing'}")
            return 0 if good else 1

        return self._until(look, DEADLINE_S)

    def _release_exists(self, tag: str) -> bool:
        argv = ["gh", "api", f"repos/{{owner}}/{{repo}}/releases/tags/{tag}"]
        result = self.run(argv, 60)
        if result.returncode != 0 and "HTTP 404" not in result.stderr:
            raise CommandError(f"the release {tag} cannot be looked up")
        return result.returncode == 0

    def publish(self, version: str, commit: str, dry_run: bool) -> int:
        tag = f"v{version}"
        _out(self.run, ["git", "fetch", "--quiet", "--no-tags", "origin", branch_of(version)])
        head = self._head(version)
        if head != commit:
            raise Refused(f"{branch_of(version)} is at {head}, not at {commit}")
        problems = []
        tagged = remote_sha(self.run, f"refs/tags/{tag}")
        if tagged not in (None, commit):
            problems.append(f"the tag {tag} exists at {tagged}")
        if self._release_exists(tag):
            problems.append(f"the release {tag} exists")
        if self.pypi(version):
            problems.append(f"PyPI already has {version}")
        # An existing tag cannot move to a commit with a newer date, so it keeps its own.
        cited = _out(self.run, ["git", "show", f"{commit}:CITATION.cff"])
        dated = re.search(r'^date-released: "([\d-]+)"$', cited, re.MULTILINE)
        day = dated[1] if tagged == commit and dated else self.today().isoformat()
        problems += content_problems(self.run, version, commit, day)
        for name, r in check_runs(self.run, version, commit).items():
            if outcome(r) != "success":
                problems.append(f"{name} is {outcome(r)} on {commit}")
        # The checks are those of the PR's newest commit, so its head is read after them.
        number = release_pr(self.run, version)["number"]
        checks = pr_checks(self.run, number)
        pr = release_pr(self.run, version)
        if (pr["number"], pr["headRefOid"]) != (number, commit):
            problems.append(f"PR #{pr['number']} is at {pr['headRefOid']}")
        if find_review(fetch_comments(self.run, pr["number"]), commit) is None:
            problems.append(f"PR #{pr['number']} has no AI review of {commit}")
        lint = [b for name, b in checks if name == LINT_GATE]
        if set(lint) != {"pass"}:
            problems.append(f"Lint Gate is {' and '.join(lint) or 'missing'}")
        if problems:
            raise Refused("; ".join(problems))
        body = release_body(self.run, version, commit)
        if dry_run:
            self.say(
                f"ready: {tag}\ncommit: {commit}\npr: {pr['url']}\nnotes: {len(body)} characters"
            )
            return 0

        # The tag first: with a tag that someone else just made, GitHub would ignore `--target`
        # and publish that one. Creating a ref fails when it exists, and `v*` tags cannot move.
        if tagged is None:
            ref = ["-f", f"ref=refs/tags/{tag}", "-f", f"sha={commit}"]
            try:
                _out(self.run, ["gh", "api", "repos/{owner}/{repo}/git/refs", *ref])
                error = ""
            except CommandError as exc:
                error = f": {exc}"
            # The answer may be lost although the tag was made, so the tag itself decides.
            try:
                tagged = remote_sha(self.run, f"refs/tags/{tag}")
            except CommandError as exc:
                raise Unknown(f"the tag {tag} may exist at {commit}: {exc}") from None
            if tagged is None:
                raise Unknown(f"the tag {tag} is not there, but may still appear{error}")
            if tagged != commit:
                raise Refused(f"the tag {tag} is at {tagged}, not at {commit}{error}")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "notes.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(body)
            argv = ["gh", "release", "create", tag, "--verify-tag", "--title", tag]
            argv += ["--generate-notes", "--notes-file", path]
            try:
                url = _out(self.run, argv, PUBLISH_TIMEOUT_S).strip()
            except CommandError as exc:
                raise Unknown(f"the tag {tag} exists, the release may not: {exc}") from None
        self.say(f"published: {url}\ncommit: {commit}")
        return 0

    def verify(self, version: str) -> int:
        expected = expected_files(self.run, version)
        begin = self.clock()
        uploaded_at: List[float] = []

        def look() -> Optional[int]:
            runs = workflow_runs(self.run, "publish.yml", event="release", branch=f"v{version}")
            state = outcome(runs[0] if runs else None)
            if state == _ACTIVE or (state == "missing" and self.clock() - begin < APPEAR_S):
                return None
            if state != "success":
                self.say(f"publish.yml: {state}" + (f" {runs[0]['html_url']}" if runs else ""))
                self.say("outcome: failed")
                return 1
            uploaded_at.append(self.clock())  # the first entry counts
            files = self.pypi(version)
            missing = sorted(expected - files)
            # PyPI's answer can lag a few minutes behind the upload.
            if missing and self.clock() - uploaded_at[0] < PYPI_S:
                return None
            for name in missing:
                self.say(f"missing on PyPI: {name}")
            for name in sorted(files - expected):
                self.say(f"unexpected on PyPI: {name}")
            good = files == expected
            self.say(f"files: {len(files)} of {len(expected)}")
            self.say(f"outcome: {'complete' if good else 'different'}")
            return 0 if good else 1

        return self._until(look, DEADLINE_S)

    def merge_back(self, version: str, approved_pr: int, head: str) -> int:
        tagged = remote_sha(self.run, f"refs/tags/v{version}")
        if tagged is None:
            raise Refused(f"v{version} is not published")
        runs = workflow_runs(self.run, "publish.yml", event="release", branch=f"v{version}")
        if outcome(runs[0] if runs else None) != "success":
            raise Refused(f"the upload of {version} did not succeed")
        if self.pypi(version) != expected_files(self.run, version):
            raise Refused(f"PyPI does not have exactly the expected files of {version}")
        pr = release_pr(self.run, version)
        number = str(pr["number"])
        if (pr["number"], pr["headRefOid"]) != (approved_pr, head):
            raise Refused(f"the release PR is #{number} at {pr['headRefOid']}")
        _out(
            self.run, ["git", "fetch", "--quiet", "--no-tags", "origin", branch_of(version), tagged]
        )
        problems = []
        if not is_ancestor(self.run, tagged, head):
            problems.append(f"PR #{number} does not contain the released commit {tagged}")
        if FREEZE_LABEL not in [label["name"] for label in pr["labels"]]:
            problems.append(f"PR #{number} has no label {FREEZE_LABEL}")
        if pr["mergeable"] != "MERGEABLE":
            problems.append(f"GitHub says PR #{number} is {pr['mergeable']}")
        # `CI Gate` only looks at the label, so the test runs are looked up by name. A run that a
        # missing or unrelated label skipped is not a result.
        for workflow in PR_WORKFLOWS:
            source = {"branch": branch_of(version), "head_sha": head}
            runs = workflow_runs(self.run, workflow, event="pull_request", **source)
            # GitHub links the runs of an open PR from this repository to it.
            runs = [r for r in runs if pr["number"] in _pr_numbers(r)]
            state = outcome(next((r for r in runs if r["conclusion"] != "skipped"), None))
            if state != "success":
                problems.append(f"{workflow} is {state} on PR #{number}")
        checks = pr_checks(self.run, pr["number"])
        for gate in (CI_GATE, LINT_GATE):
            if gate not in [name for name, _ in checks]:
                problems.append(f"{gate} is missing")
        for name, bucket in checks:
            if bucket != "pass" and (bucket != "skipping" or name in (CI_GATE, LINT_GATE)):
                problems.append(f"{name} is {bucket}")
        if problems:
            raise Refused("; ".join(problems))
        # A merge commit, so that main's history contains the tag.
        _out(self.run, ["gh", "pr", "merge", number, "--merge", "--match-head-commit", head], 120)
        self.say(f"merged: {pr['url']}")
        return 0


def origin_repository(run: Runner) -> str:
    url = _out(run, ["git", "remote", "get-url", "origin"]).strip()
    match = re.fullmatch(
        r"(?:https://(?:[^/@]+@)?github\.com/|(?:ssh://)?git@github\.com[:/])"
        r"([\w.-]+/[\w.-]+?)(?:\.git)?/?",
        url,
    )
    if match is None:
        raise Refused("origin is not a repository on GitHub")
    return match[1]


def _version(text: str) -> str:
    if not re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", text):
        raise argparse.ArgumentTypeError("must be X.Y.Z")
    return text


def _commit(text: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", text):
        raise argparse.ArgumentTypeError("must be a full 40-character commit SHA")
    return text


def main(argv: Optional[List[str]] = None, release: Optional[Release] = None) -> int:
    parser = argparse.ArgumentParser(description="The mechanical steps of a release.")
    sub = parser.add_subparsers(dest="command", required=True)
    base = sub.add_parser("base", help="is main green at the commit to release from?")
    base.add_argument("--commit", type=_commit, help="default: origin/main")
    for name, text in (
        ("start", "run the full checks on the release branch"),
        ("watch", "wait for them"),
        ("publish", "create the tag and the GitHub release"),
        ("verify", "wait for the upload and check PyPI's files"),
        ("merge-back", "merge the release PR into main"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--version", type=_version, required=True)
        if name in ("publish", "merge-back"):
            p.add_argument("--commit", type=_commit, required=True, help="what the user approved")
        if name == "merge-back":
            p.add_argument("--pr", type=int, required=True)
        if name == "publish":
            p.add_argument("--dry-run", action="store_true", help="check only")
    args = parser.parse_args(argv)
    try:
        if release is None:
            # `gh` must act on the repository that git reads, whatever its own default is.
            os.environ["GH_REPO"] = origin_repository(run_command)
            os.environ["GH_HOST"] = "github.com"
            release = Release()
        if args.command == "base":
            return release.base(args.commit)
        if args.command == "publish":
            return release.publish(args.version, args.commit, args.dry_run)
        if args.command == "merge-back":
            return release.merge_back(args.version, args.pr, args.commit)
        return {
            "start": release.start,
            "watch": release.watch,
            "verify": release.verify,
        }[
            args.command
        ](args.version)
    except (Refused, CommandError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    except Unknown as exc:
        print(f"result unknown: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
