#!/usr/bin/env python3
"""Facts about a contributor's pull request, for ``.claude/commands/contrib-pr.md``.

``triage`` fetches the PR's head, saves its full diff to a file, and prints what decides how to go on.
``mark-read`` records that a commit was read, so that a later session knows it. ``outgoing`` runs in
the contributor's worktree right before the maintainer is asked for a push: it checks what a push to
someone else's branch must meet, and prints the command. This script changes no branch and never
pushes, comments, labels or approves anything.

A PR's titles, branch names and files are written by a stranger: they are data here, passed as argv
lists, printed on one line without control characters, and never put into a shell command unless they
match a strict pattern.

Run it from the maintainer's own checkout, by absolute path, also when the current directory is the
contributor's worktree.

State: ``<git common dir>/contrib-pr/``, shared by all worktrees: the saved diffs, and
``pr-<N>.json`` with ``{"read": [...], "seen": [...]}``, oldest first. *Seen* are the PR heads that
triage fetched, read or not: ``contributor_prs`` tells by them whose code a commit holds, for the
local review (``openai_review.py``) and the sandbox (``fork_sandbox.py``).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shlex
import subprocess
import sys
import unicodedata
import urllib.parse
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import backlog  # noqa: E402
from pr_review_watch import (  # noqa: E402
    FREEZE_LABEL,
    CommandError,
    Refused,
    Runner,
    _json,
    _out,
    _pr_number,
    _sha,
    fetch_repo,
    is_ancestor,
    last_reviewed_commit,
    run_command,
    scan_for_secrets,
)

FETCH_TIMEOUT_S = 300
MAX_ISSUES = 10
MAIN_REF = "refs/remotes/origin/main"

_FULL_SHA = re.compile(r"[0-9a-f]{40}")

_FORK_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+")
_BRANCH_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._/-]*")
# Files that an agent, CI or git obeys. In any folder: agents also read them from subfolders. Git
# attributes choose which of this machine's filters run on a checkout, Git LFS for example; a hook of
# pre-commit, if installed, runs what its file names. The last two choose what the Node setup
# of CI's AI review caches, and where.
_AGENT_FILE = re.compile(
    r"(^|/)(\.claude|\.codex|\.agents|\.github)(/|$)|(^|/)(\.mcp\.json|CLAUDE(\.local)?\.md|AGENTS(\.override)?\.md|\.gitattributes|\.pre-commit-config\.yaml)$|^(package\.json|\.npmrc)$",
    re.IGNORECASE,
)
# Files that run, or change what runs, on install, build or test. A Python file at the top can also
# take the place of a module of the same name for anything that runs there.
_READ_CLOSELY = re.compile(
    r"(^|/)(pyproject\.toml|setup\.(py|cfg)|Cargo\.(toml|lock)|build\.rs|conftest\.py|pytest\.ini"
    r"|tox\.ini|Makefile|\.gitmodules)$|(^|/)\.cargo/|\.pth$|^[^/]+\.py$",
    re.IGNORECASE,
)
# May change after the last local review. Not `docs/`: CI runs the code in some of its pages.
# The strict name keeps out files that agents obey, such as an AGENTS.md there.
_FRAGMENT = re.compile(r"changelog\.d/[0-9]{8}-[a-z0-9-]+\.md")
# Two PRs that change the same one can affect each other.
_LIBRARY = re.compile(r"^(diff_diff/.+\.py|rust/.+)$")
# No change of ``main`` here can change a PR's test results. Anything else might: CI also runs code
# in `docs/` and reads reference values in `benchmarks/`.
_NOT_TESTED = re.compile(r"^(\.claude/.+|changelog\.d/.+|[^/]+\.md)$")


class Change(NamedTuple):
    status: str
    mode: str
    path: str


def _plain(text: str) -> str:
    """One line without control or invisible formatting characters."""
    return "".join(
        " " if char.isspace() else char
        for char in text
        if char.isspace() or unicodedata.category(char)[0] != "C"
    ).strip()


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def state_dir(run: Runner) -> str:
    common = _out(run, ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"]).strip()
    return os.path.join(common, "contrib-pr")


def _load(folder: str, number: int) -> Dict[str, List[str]]:
    try:
        with open(os.path.join(folder, f"pr-{number}.json"), encoding="utf-8") as handle:
            data = json.load(handle)
        found = {"read": list(data["read"]), "seen": list(data.get("seen", []))}
        if not all(_FULL_SHA.fullmatch(sha) for shas in found.values() for sha in shas):
            raise ValueError("not a commit id")
        return found
    except FileNotFoundError:
        return {"read": [], "seen": []}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CommandError(f"the record of PR #{number} is unreadable: {exc}") from None


def load_read(folder: str, number: int) -> List[str]:
    return _load(folder, number)["read"]


def _add(folder: str, number: int, name: str, sha: str, last: bool = False) -> None:
    """Add ``sha`` to a list of the record; with ``last``, also when it is there but not at the end.

    Locked from reading to writing: another session can work on the same PR.
    """
    import fcntl  # not on Windows, where others import this file

    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"pr-{number}.json")
    with open(os.path.join(folder, "lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # closing the file releases it
        record = _load(folder, number)
        if sha in (record[name][-1:] if last else record[name]):
            return
        record[name].append(sha)
        with open(f"{path}.tmp", "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        os.replace(f"{path}.tmp", path)


def save_read(folder: str, number: int, sha: str) -> None:
    _add(folder, number, "read", sha, last=True)


def save_seen(folder: str, number: int, sha: str) -> None:
    _add(folder, number, "seen", sha)


def _commits(run: Runner, include: List[str], exclude: List[str]) -> Set[str]:
    argv = ["git", "rev-list", *include, "--not", *exclude, "--"]
    return set(_out(run, argv, FETCH_TIMEOUT_S).split())


def _owners(run: Runner, commits: Set[str], main_ref: str) -> Dict[int, Set[str]]:
    """Which of ``commits`` came with which contributor's PR, by the heads on record."""
    folder = state_dir(run)
    found = {}
    names = os.listdir(folder) if commits and os.path.isdir(folder) else []
    numbers = [int(m.group(1)) for m in (re.fullmatch(r"pr-(\d+)\.json", n) for n in names) if m]
    for number in sorted(numbers):
        heads = {sha for shas in _load(folder, number).values() for sha in shas}
        # A head that is not in the object store cannot be in any commit's history.
        known = [
            sha
            for sha in sorted(heads)
            if run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], FETCH_TIMEOUT_S).returncode == 0
        ]
        shared = commits & _commits(run, known, [main_ref]) if known else set()
        if shared:
            found[number] = shared
    return found


def contributor_prs(run: Runner, commit: str, main_ref: str = MAIN_REF) -> List[int]:
    """The PRs whose commits ``commit`` holds and ``main`` does not. Read or not makes no difference.

    By commits, not by the branch's settings: a push with ``-u`` or a rename changes those.
    """
    if not os.path.isdir(state_dir(run)):
        return []
    return sorted(_owners(run, _commits(run, [commit], [main_ref]), main_ref))


def _strangers(run: Runner, include: str, exclude: List[str]) -> List[str]:
    """Commits that were not made with this repository's ``user.email``.

    For a contributor's commits that were fetched without triage, so nothing is on record about them. A
    committer's address can be faked: the record is what holds against that.
    """
    ours = run(["git", "config", "--get", "user.email"], FETCH_TIMEOUT_S).stdout.strip().lower()
    argv = ["git", "log", "--format=%H %ce", include, "--not", *exclude, "--"]
    found = (line.partition(" ") for line in _out(run, argv, FETCH_TIMEOUT_S).splitlines())
    return [sha for sha, _, email in found if not ours or email.strip().lower() != ours]


def foreign(run: Runner, commit: str, main_ref: str = MAIN_REF) -> str:
    """Whose code ``commit`` holds that is neither on ``main`` nor ours; empty when there is none."""
    numbers = contributor_prs(run, commit, main_ref)
    if numbers:
        return "PR " + ", ".join(f"#{number}" for number in numbers)
    others = _strangers(run, commit, [main_ref])
    return f"{others[0]} is not committed by you" if others else ""


def merge_base(run: Runner, main_ref: str, commit: str) -> str:
    """The commit that a PR's diff starts from.

    With more than one, a diff from either can hide that the branch undoes something on ``main``.
    """
    found = _out(run, ["git", "merge-base", "--all", main_ref, commit]).split()
    if len(found) != 1:
        raise Refused("it has more than one starting point on main: ask for a rebase onto main")
    return found[0]


def require_read(
    run: Runner, number: int, pr: Dict[str, Any], commit: str, main_ref: str, name: str = "HEAD"
) -> str:
    """The PR's head, when ``commit`` holds that, all of it was read, and nothing else is foreign."""
    read = load_read(state_dir(run), number)
    head = pr["head"]["sha"]
    if not read or read[-1] != head:
        raise Refused(f"the PR's head {head} was not read: run triage")
    if not is_ancestor(run, head, commit):
        raise Refused(f"{name} does not contain the PR's head")
    # After a force-push, a branch that still holds the old commits would bring them back.
    for owner, shas in _owners(run, _commits(run, [commit], [head, main_ref]), main_ref).items():
        what = "which the contributor removed" if owner == number else f"which is from PR #{owner}"
        raise Refused(f"{name} contains {min(shas)}, {what}: start a new branch")
    for sha in _strangers(run, commit, [head, main_ref]):
        raise Refused(f"{name} contains {sha}, which was not read and is not committed by you")
    return head


def diff_path(folder: str, number: int, sha: str, since: str = "") -> str:
    part = f"{since[:12]}-to-" if since else ""
    return os.path.join(folder, f"pr-{number}-{part}{sha[:12]}.diff")


# ---------------------------------------------------------------------------
# GitHub and git
# ---------------------------------------------------------------------------


def refuse_helpers(run: Runner) -> None:
    """Stop when git is set up to start other programs, which some of the steps would let it do.

    ``quiet_git`` covers this script, the sandbox and the pushes. The local review, ``premerge_scan.py`` and
    ``pr_review_watch.py`` use ordinary git in the contributor's worktree. They need the same first.
    """
    kinds = r"^(filter|hook)\.|^diff\.external$|^diff\..*\.(command|textconv)$|^merge\..*\.driver$"
    listed = run(["git", "config", "--name-only", "-z", "--get-regexp", kinds], FETCH_TIMEOUT_S)
    if listed.returncode not in (0, 1):  # 1: there is none
        raise CommandError("git's settings could not be listed")
    found = {_plain(key) for key in listed.stdout.split("\0") if key}
    found |= {"GIT_EXTERNAL_DIFF"} & set(os.environ)
    # A yes or no is git's own file watcher; anything else is a program that `git status` starts.
    watcher = run(["git", "config", "--get", "core.fsmonitor"], FETCH_TIMEOUT_S)
    if watcher.returncode not in (0, 1):
        raise CommandError("git's settings could not be listed")
    if watcher.stdout.strip().lower() not in (
        "",
        "true",
        "false",
        "yes",
        "no",
        "on",
        "off",
        "1",
        "0",
    ):
        found.add("core.fsmonitor")
    if found:
        raise Refused(
            f"git here starts other programs by itself: {', '.join(sorted(found))}. The local review, the "
            "pattern scan and the review watcher would let them work on a contributor's files. Before "
            "anything else, make those three use contrib_pr.quiet_git, then drop this check"
        )


def quiet_git(run: Runner, target: Sequence[str] = ()) -> List[str]:
    """``git`` with options that keep it from starting other programs of this machine on their files.

    Hooks could run the contributor's code; filters, such as Git LFS, could fetch what it names.
    ``target`` is a ``-C FOLDER`` of the command: that worktree can have settings of its own.
    """
    common = _out(
        run, ["git", *target, "rev-parse", "--path-format=absolute", "--git-common-dir"]
    ).strip()
    attributes = os.path.join(common, "info", "attributes")
    if os.path.lexists(attributes):  # no option turns this file off
        raise Refused(f"{attributes} changes how git treats files: move it away first")
    argv = ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.attributesFile=/dev/null"]
    argv += ["-c", "core.fsmonitor=false"]
    # Both can also be defined in git's configuration, where only their own names turn them off.
    names = ["git", *target, "config", "--name-only", "-z", "--get-regexp", r"^(filter|hook)\."]
    listed = run(names, FETCH_TIMEOUT_S)
    if listed.returncode not in (0, 1):  # 1: there is none
        raise CommandError("git's filters and hooks could not be listed")
    off = {
        "filter": ("smudge=", "clean=", "process=", "required=false"),
        "hook": ("enabled=false",),
    }
    for name in sorted({key.rpartition(".")[0] for key in listed.stdout.split("\0") if "." in key}):
        if "=" in name:
            raise Refused(f"git's {_plain(name)} cannot be turned off: its name has a `=`")
        for setting in off[name.split(".", 1)[0]] if "." in name else ():
            argv += ["-c", f"{name}.{setting}"]
    return argv


def fetch_pr(run: Runner, number: int) -> Dict[str, Any]:
    return _json(run, ["gh", "api", f"repos/{{owner}}/{{repo}}/pulls/{number}"])


def fork_name(pr: Dict[str, Any]) -> str:
    """``owner/name`` of the contributor's repository; empty when it is gone."""
    return (pr["head"]["repo"] or {}).get("full_name") or ""


def origin_address(run: Runner, repo: Dict[str, Any], name: str = "") -> str:
    """What ``origin`` pushes to, which must be ``repo``; with ``name``, the same for that fork."""
    urls = _out(run, ["git", "remote", "get-url", "--push", "--all", "origin"]).split()
    host = re.escape(re.sub(r"^https?://", "", repo["html_url"]).split("/", 1)[0])
    full = re.escape(repo["full_name"])
    form = rf"(https://{host}/|ssh://(?:[\w.-]+@)?{host}(?::22)?/|(?:[\w.-]+@)?{host}:){full}((?:\.git)?/?)"
    match = re.fullmatch(form, urls[0], re.IGNORECASE | re.ASCII) if len(urls) == 1 else None
    if match is None:
        raise Refused(f"origin must push to {repo['html_url']} and only there, without a login")
    return f"{match.group(1)}{name or repo['full_name']}{match.group(2)}"


def refuse_rewritten(run: Runner, address: str) -> None:
    """Refuse when a git setting (``insteadOf``) would send a push for ``address`` elsewhere."""
    argv = ["git", "config", "-z", "--get-regexp", r"^url\..*\.(push)?insteadof$"]
    result = run(argv, FETCH_TIMEOUT_S)
    if result.returncode not in (0, 1):  # 1: no such setting
        raise CommandError("git's address rules could not be read")
    for entry in filter(None, result.stdout.split("\0")):
        if address.startswith(entry.split("\n", 1)[-1]):
            raise Refused("a git setting (insteadOf) would redirect the push: push by hand")


def fetch_head(run: Runner, number: int, sha: str, main: str) -> None:
    """Bring ``origin/<main>`` up to date and the PR's head into the object store."""
    ref = f"refs/pull/{number}/head"
    fetch = ["git", "fetch", "--quiet", "--no-tags", "--no-write-fetch-head", "origin"]
    _out(run, [*fetch, f"+refs/heads/{main}:refs/remotes/origin/{main}", ref], FETCH_TIMEOUT_S)
    found = _out(run, ["git", "ls-remote", "origin", ref]).split()
    if not found or found[0] != sha:
        raise CommandError("the PR's head moved during the fetch: run triage again")
    _out(run, ["git", "cat-file", "-e", f"{sha}^{{commit}}"])


# `--no-renames` lists both paths of a move. The options keep local git settings out of the diff.
_DIFF = ["git", "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames"]
_DIFF += ["--ignore-submodules=none"]


def save_diff(run: Runner, path: str, old: str, new: str) -> str:
    text = _out(run, [*_DIFF, "--full-index", old, new, "--"], FETCH_TIMEOUT_S)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return text


def changes(run: Runner, old: str, new: str) -> Tuple[List[Change], List[str]]:
    """The changed files, and the binary ones among them."""
    raw = _out(run, [*_DIFF, "--raw", "-z", old, new, "--"]).split("\0")
    found = []
    for meta, path in zip(raw[::2], raw[1::2]):
        fields = meta.split()
        found.append(Change(status=fields[4][0], mode=fields[1], path=path))
    counts = _out(run, [*_DIFF, "--numstat", "-z", old, new, "--"]).split("\0")
    return found, [line.split("\t", 2)[2] for line in counts if line.startswith("-\t-\t")]


# ---------------------------------------------------------------------------
# triage
# ---------------------------------------------------------------------------


def flags(pr: Dict[str, Any], files: List[Change], binary: List[str], diff: str, main: str):
    """``(reasons to stop, reasons to read closely)``."""
    stop, closely = [], []
    if pr["state"] != "open":
        stop.append("the PR is " + ("merged" if pr.get("merged_at") else "closed"))
    if pr["base"]["ref"] != main:
        stop.append(f"the PR targets {_plain(pr['base']['ref'])}, not {main}")
    if not fork_name(pr):
        stop.append("the contributor's repository was deleted")
    for change in files:
        name = _plain(change.path)
        if _AGENT_FILE.search(change.path):
            stop.append(f"changes what agents, CI or git obey: {name}")
        elif _READ_CLOSELY.search(change.path):
            closely.append(f"runs on install, build or test: {name}")
        # Can lead out of the worktree. CI's AI review refuses it, too.
        if change.mode == "120000":
            stop.append(f"a symbolic link: {name}")
    closely += [f"not shown in the diff: {what}" for what in not_shown(files, binary, diff)]
    # Characters that show code in another order than it runs, or hide it.
    if any(unicodedata.category(char) == "Cf" for char in diff if ord(char) > 127):
        closely.append("invisible formatting characters in the diff")
    return stop, closely


def not_shown(files: List[Change], binary: List[str], diff: str) -> List[str]:
    """What a reader of the saved diff does not see."""
    found = [f"binary file {_plain(path)}" for path in binary]
    found += [f"submodule {_plain(c.path)}" for c in files if c.mode == "160000"]
    # The runner puts this character in place of bytes that are not UTF-8.
    if "\ufffd" in diff:
        found.append("bytes that are not UTF-8, shown as \ufffd in the diff")
    return found


def suggest_tier(files: List[Change], diff: str) -> str:
    reasons = []
    for change in files:
        in_library = change.path.startswith("diff_diff/") and change.path.endswith(".py")
        if change.path == "diff_diff/__init__.py":
            reasons.append("changes the public exports")
        elif in_library and change.status == "A":
            reasons.append(f"new module {_plain(change.path)}")
        elif change.path.startswith("docs/methodology/papers/"):
            reasons.append("changes a paper review")
    library = re.split(r"^diff --git ", diff, flags=re.MULTILINE)
    library = [part for part in library if part.startswith("a/diff_diff/")]
    if any(re.search(r"^[+-]\s*def __init__\(", part, re.MULTILINE) for part in library):
        reasons.append("changes a constructor")
    if reasons:
        return f"full ({'; '.join(sorted(set(reasons)))})"
    return "light (no sign of a new estimator, parameter or export; check the diff)"


def _waits(item: Dict[str, Any]) -> bool:
    return "action_required" in (item["status"], item["conclusion"]) or item["status"] == "waiting"


def workflow_runs(run: Runner, pr: Dict[str, Any]) -> List[Dict[str, Any]]:
    """All runs of the PR's head, by workflow, oldest first.

    None is left out: a label change starts another run that skips its jobs or is cancelled, so the
    newest run of a workflow need not be the one that tested.
    Only runs of the contributor's branch: another PR can share the commit.
    """
    path = f"repos/{{owner}}/{{repo}}/actions/runs?head_sha={pr['head']['sha']}&per_page=100"
    found = [
        item
        for item in _json(run, ["gh", "api", path])["workflow_runs"]
        if item["head_branch"] == pr["head"]["ref"]
        and ((item.get("head_repository") or {}).get("full_name") or "") == fork_name(pr)
        and item["event"] == "pull_request"
        and item["created_at"] >= pr["created_at"]
    ]
    return sorted(found, key=lambda item: (item["name"], item["id"]))


def twin_prs(run: Runner, pr: Dict[str, Any]) -> List[int]:
    """Other PRs from the same branch that were open at the same time as this one.

    GitHub names no PR on the runs of a fork, so their runs cannot be told apart. The commit does not
    help: a branch can go back to one that it had before.
    """
    head = urllib.parse.quote(f"{fork_name(pr).split('/')[0]}:{pr['head']['ref']}", safe="")
    path = f"repos/{{owner}}/{{repo}}/pulls?state=all&per_page=100&head={head}"
    found = _json(run, ["gh", "api", path])
    return sorted(
        item["number"]
        for item in found
        if item["number"] != pr["number"] and (item["closed_at"] or "9") >= pr["created_at"]
    )


def issue_lines(run: Runner, pr: Dict[str, Any], repo: str) -> List[str]:
    """The issues the PR closes or mentions, and who else is on them."""
    number = pr["number"]
    argv = ["gh", "pr", "view", str(number), "--json", "closingIssuesReferences"]
    ours = f"/{repo}/issues/".lower()
    links = _json(run, argv)["closingIssuesReferences"]
    closes = {item["number"] for item in links if ours in item["url"].lower()}
    text = f"{pr['title']}\n{pr['body'] or ''}"
    mentions = {int(found) for found in re.findall(r"(?<![\w/])#([1-9]\d{0,8})\b", text)}
    wanted = sorted(closes) + sorted(mentions - closes - {number})
    lines = []
    for item in wanted[:MAX_ISSUES]:
        verb = "closes" if item in closes else "mentions"
        # A mentioned number can be a PR, or nothing at all.
        found = run(["gh", "api", f"repos/{repo}/issues/{item}"], backlog.CALL_TIMEOUT_S)
        if found.returncode != 0:
            if "404" in found.stderr:
                continue
            lines.append(f"{verb} #{item}: could not be read")
            continue
        listed = json.loads(found.stdout)
        if "pull_request" in listed:
            continue
        closed = "" if listed["state"] == "open" else ", ALREADY CLOSED"
        issue = backlog.fetch_issue_activity(repo, item)
        if issue is None:
            continue
        holders = [f"@{person['login']}" for person in issue["assignees"]["nodes"]]
        prs = backlog.prs_on_it(issue, repo, ignore=number)
        others = "could not be checked"
        if prs is not None:
            others = ", ".join(f"#{other}" for other in prs) or "none"
        lines.append(
            f"{verb} #{item} ({_plain(issue['title'])}){closed}; assigned to {', '.join(holders) or 'nobody'}; "
            f"other open PRs: {others}"
        )
    if len(wanted) > MAX_ISSUES:
        lines.append(f"{len(wanted) - MAX_ISSUES} more numbers not looked up")
    return lines


def same_files(run: Runner, number: int, files: List[Change]) -> List[str]:
    """Other open PRs that change the same library files."""
    ours = {change.path for change in files if _LIBRARY.search(change.path)}
    if not ours:
        return []
    argv = ["gh", "pr", "list", "--state", "open", "--limit", "200", "--json", "number,files"]
    lines = []
    for item in sorted(_json(run, argv), key=lambda item: item["number"]):
        shared = sorted(ours & {entry["path"] for entry in item["files"]})
        if shared and item["number"] != number:
            lines.append(f"#{item['number']} ({', '.join(map(_plain, shared))})")
    return lines


def tested_main(run: Runner, number: int, sha: str, main: str) -> str:
    """Which ``main`` a new CI run would test the PR with. An earlier run can have had another one.

    GitHub makes a test merge when the PR gets a commit, and a label can start a run with that old one.
    """
    ref = f"refs/pull/{number}/merge"
    found = _out(run, ["git", "ls-remote", "origin", ref]).split()
    if not found:
        return "GitHub has not made a test merge yet"
    fetch = ["git", "fetch", "--quiet", "--no-tags", "--no-write-fetch-head", "origin", ref]
    _out(run, fetch, FETCH_TIMEOUT_S)
    parents = _out(run, ["git", "rev-parse", f"{found[0]}^1", f"{found[0]}^2"]).split()
    if parents[1] != sha:
        return "GitHub has not made a test merge of this commit"
    published = f"refs/remotes/origin/{main}"
    if parents[0] == _out(run, ["git", "rev-parse", published]).strip():
        return "current"
    newer, _ = changes(run, parents[0], published)
    count = sum(not _NOT_TESTED.search(change.path) for change in newer)
    if not count:
        return f"as of {parents[0][:8]}, only process files changed since"
    return f"OLD, as of {parents[0][:8]}: {count} files that can matter changed since"


def triage(run: Runner, number: int) -> str:
    repo = fetch_repo(run)
    main = repo["default_branch"]
    pr = fetch_pr(run, number)
    if fork_name(pr) == repo["full_name"]:
        raise Refused("this PR comes from this repository, not from a fork")
    origin_address(run, repo)
    sha = pr["head"]["sha"]
    folder = state_dir(run)
    save_seen(folder, number, sha)  # before the fetch: from then on the commit can be used here
    fetch_head(run, number, sha, main)

    base = merge_base(run, f"refs/remotes/origin/{main}", sha)
    path = diff_path(folder, number, sha)
    diff = save_diff(run, path, base, sha)
    files, binary = changes(run, base, sha)
    stop, closely = flags(pr, files, binary, diff, main)

    login = pr["user"]["login"]
    argv = ["gh", "pr", "list", "--state", "all", "--author", login, "--json", "number"]
    earlier = [item for item in _json(run, argv) if item["number"] != number]
    created = datetime.datetime.fromisoformat(pr["created_at"].replace("Z", "+00:00"))
    age = (datetime.datetime.now(datetime.timezone.utc) - created).days
    conflicts = {True: "none", False: "yes"}.get(pr["mergeable"], "GitHub has not said yet")
    behind = _out(run, ["git", "rev-list", "--count", f"{sha}..refs/remotes/origin/{main}"]).strip()
    fragment = any(
        re.fullmatch(r"changelog\.d/(?!README)[^/]+\.md", change.path) and change.status != "D"
        for change in files
    )
    # Both are only hints: a failed lookup must not hide the rest.
    try:
        tested = tested_main(run, number, sha, main)
    except CommandError:
        tested = "unknown, the lookup failed"
    try:
        shared = same_files(run, number, files)
    except CommandError:
        shared = ["unknown, the lookup failed"]
    lines = [
        f"pr: {number} ({pr['state']}) {_plain(pr['title'])}",
        f"author: @{login}, {'first PR here' if not earlier else f'{len(earlier)} other PRs here'}",
        f"opened: {age} days ago",
        f"head: {sha}",
        f"full diff: {path} ({len(files)} files)",
    ]
    read = load_read(folder, number)
    if not read:
        lines.append("read before: no")
    elif read[-1] == sha:
        lines.append("read before: yes, this commit")
    elif is_ancestor(run, read[-1], sha):
        since = diff_path(folder, number, sha, read[-1])
        save_diff(run, since, read[-1], sha)
        lines.append(f"read before: up to {read[-1]}; new since then: {since}")
    else:
        lines.append(f"read before: {read[-1]}. HISTORY REWRITTEN: read the full diff again")
    lines += [
        f"conflicts with {main}: {conflicts} ({behind} commits behind)",
        f"maintainers may push: {'yes' if pr['maintainer_can_modify'] else 'NO'}",
        f"{FREEZE_LABEL}: {'yes' if _frozen(pr) else 'no'}",
        f"changelog fragment: {'yes' if fragment else 'no'}",
        f"suggested tier: {suggest_tier(files, diff)}",
        f"{main} that a new CI run tests with: {tested}",
        *(f"issue: {line}" for line in issue_lines(run, pr, repo["full_name"])),
        *(f"same library files: {line}" for line in shared),
        *(f"STOP: {reason}" for reason in stop),
        *(f"read closely: {reason}" for reason in closely),
    ]
    if not stop and read[-1:] == [sha]:
        lines.append(f"CI REVIEW: the maintainer can comment: /ai-review {sha}")
    twins = twin_prs(run, pr) if fork_name(pr) else []
    if twins:
        same = ", ".join(f"#{other}" for other in twins)
        lines.append(f"check: UNKNOWN, look at the PR's page: {same} came from the same branch")
        return "\n".join(lines)
    runs = workflow_runs(run, pr)
    for item in runs:
        if _waits(item):
            lines.append(f"WAITS FOR APPROVAL: {item['name']} {item['html_url']}")
        else:
            lines.append(f"check: {item['name']}: {item['conclusion'] or item['status']}")
    if not runs:
        lines.append("check: no run for this commit yet")
    return "\n".join(lines)


def _frozen(pr: Dict[str, Any]) -> bool:
    return any(label["name"] == FREEZE_LABEL for label in pr["labels"])


# ---------------------------------------------------------------------------
# mark-read
# ---------------------------------------------------------------------------


def mark_read(run: Runner, number: int, sha: str, unseen_inspected: bool = False) -> str:
    folder = state_dir(run)
    try:
        with open(diff_path(folder, number, sha), encoding="utf-8") as handle:
            diff = handle.read()
    except FileNotFoundError:
        raise Refused("triage has not saved a diff of this commit: it was not read") from None
    main = fetch_repo(run)["default_branch"]
    base = merge_base(run, f"refs/remotes/origin/{main}", sha)
    files, binary = changes(run, base, sha)
    if any(_AGENT_FILE.search(change.path) for change in files):
        raise Refused("it changes what agents, CI or git obey, so it must not be checked out here")
    unseen = not_shown(files, binary, diff)
    if unseen and not unseen_inspected:
        raise Refused(f"not shown in the diff: {'; '.join(unseen)}")
    save_read(folder, number, sha)
    return f"marked as read: {sha}"


# ---------------------------------------------------------------------------
# outgoing
# ---------------------------------------------------------------------------


def only_changelog_since_review(run: Runner, head: str) -> bool:
    """Whether HEAD differs from the last commit local review saw in changelog fragments only."""
    reviewed = last_reviewed_commit(run)
    if not reviewed or not is_ancestor(run, reviewed, head):
        return False
    files, binary = changes(run, reviewed, head)
    return not binary and all(
        _FRAGMENT.fullmatch(change.path) and change.mode in ("100644", "000000") for change in files
    )


def outgoing(run: Runner, number: int) -> str:
    """Check a push to the contributor's branch, and return its command."""
    repo = fetch_repo(run)
    pr = fetch_pr(run, number)
    name, branch = fork_name(pr), pr["head"]["ref"]
    if pr["state"] != "open":
        raise Refused("the PR is not open")
    if pr["base"]["ref"] != repo["default_branch"]:
        raise Refused(f"the PR does not target {repo['default_branch']}")
    if not name:
        raise Refused("the contributor's repository was deleted")
    if name == repo["full_name"]:
        raise Refused("this PR comes from this repository, not from a fork")
    if not pr["maintainer_can_modify"]:
        raise Refused(
            "the contributor does not allow maintainers to push: put the fixes in a reply"
        )
    if _frozen(pr):
        raise Refused(f"the PR is labelled {FREEZE_LABEL}")
    if not _FORK_NAME.fullmatch(name) or not _BRANCH_NAME.fullmatch(branch) or ".." in branch:
        raise Refused("unusual repository or branch name: the maintainer must push by hand")

    head = _out(run, ["git", "rev-parse", "HEAD"]).strip()
    published = f"refs/remotes/origin/{repo['default_branch']}"
    theirs = require_read(run, number, pr, head, published)
    if _out(run, [*quiet_git(run), "status", "--porcelain"]).strip():
        raise Refused("the working tree has uncommitted or untracked files")
    if head == theirs:
        raise Refused("there is nothing to push")
    unreviewed = last_reviewed_commit(run) != head
    if unreviewed and not only_changelog_since_review(run, head):
        raise Refused("local review has not seen this commit")

    ours = [head, "--not", theirs, published]
    hits = scan_for_secrets(run, head, [theirs, published])
    # A subject that may hold a credential must not get into the output.
    form = "%h (subject not shown)" if "(a commit message)" in hits else "%h %an: %s"
    log = _out(run, ["git", "log", f"--format={form}", *ours, "--"])
    lines = [f"commits to push to {name}, branch {branch}:"]
    lines += [f"  {_plain(line)}" for line in log.splitlines()]
    if unreviewed:
        lines.append("since the last local review, only changelog fragments changed")
    lines += [f"POSSIBLE SECRET, the maintainer must look: {_plain(hit)}" for hit in hits]
    ref = f"refs/heads/{branch}"
    # HEAD contains the leased commit, so the lease rewrites nothing. It makes git refuse when the
    # branch moved, was rewound or was deleted since it was read.
    # This branch only, whatever `push.followTags` and `push.recurseSubmodules` say.
    argv = [
        *quiet_git(run),
        "push",
        "--no-follow-tags",
        "--recurse-submodules=no",
    ]
    argv += [f"--force-with-lease={ref}:{theirs}"]
    address = origin_address(run, repo, name)
    refuse_rewritten(run, address)
    argv += [address, f"{head}:{ref}"]
    return "\n".join([*lines, "command, only after the maintainer's yes:", shlex.join(argv)])


def main(argv: Optional[List[str]] = None, run: Runner = run_command) -> int:
    words = sys.argv[1:] if argv is None else argv
    if words[:1] == ["git"]:
        try:
            target = words[1:3] if words[1:2] == ["-C"] else []
            return subprocess.run([*quiet_git(run, target), *words[1:]]).returncode
        except (Refused, CommandError) as exc:
            print(f"git: {exc}", file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(
        description="Facts about a contributor's pull request.",
        epilog="`git ARGUMENTS` runs git without this machine's hooks and filters.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("triage", "save the PR's diff and print the facts about it"),
        ("mark-read", "record that the diff of a commit was read"),
        ("outgoing", "check HEAD for a push to the contributor's branch and print the command"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--pr", type=_pr_number, required=True)
        if name == "mark-read":
            command.add_argument("--sha", type=_sha, required=True)
            command.add_argument(
                "--unseen-inspected",
                action="store_true",
                help="what the diff does not show was inspected on its own",
            )
    args = parser.parse_args(words)
    try:
        refuse_helpers(run)
        if args.command == "triage":
            print(triage(run, args.pr))
        elif args.command == "mark-read":
            print(mark_read(run, args.pr, args.sha, args.unseen_inspected))
        else:
            print(outgoing(run, args.pr))
    except (Refused, CommandError, backlog.SnapshotError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
