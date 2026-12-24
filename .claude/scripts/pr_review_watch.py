#!/usr/bin/env python3
"""Wait for a PR's CI AI review, and make the pushes that answer it.

Why this exists
---------------
After a push, the ``AI PR Review (Codex)`` workflow posts its review as a PR comment a few
minutes later. ``watch`` waits for that comment without any model usage: it runs as a
background command, and its exit wakes the session that started it. The session then
follows ``.claude/commands/address-ci-review.md``, which holds the rules for what may be
fixed without the user.

``push`` is the only way that loop pushes. The mechanical checks on an unattended push
live here and not in the command text: the cap on autonomous pushes, the ``ready-for-ci``
freeze, a clean tree, a local review of exactly this commit, a secret scan, and a lease
on the remote head. Whether every P0/P1 finding has a ruling is a rule of the command;
this script cannot check it.

Both subcommands act on the worktree of the current directory, so a copy of this file in
another checkout can serve a branch that does not have it yet.

All ``gh`` and ``git`` calls are argv lists with a time limit. PR titles, branch names and
review text are only ever data.

On a PR from a fork a push starts no review: the maintainer's comment ``/ai-review <commit>`` does.
``watch`` then follows the run of that comment, and nothing may be pushed unattended.

State: ``<git common dir>/ci-review-watch/pr-<N>.json`` with ``{"autonomous_shas": [...]}``.
The common dir is shared by all worktrees, so removing one does not reset the count.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import secrets
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple

MAX_AUTONOMOUS_PUSHES = 4
FREEZE_LABEL = "ready-for-ci"
WORKFLOW_FILE = "ai_pr_review.yml"
REVIEW_AUTHOR = "github-actions[bot]"

POLL_S = 60
GRACE_S = 120
NO_RUN_S = 10 * 60
DEADLINE_S = 45 * 60
MAX_CONSECUTIVE_FAILURES = 10
CALL_TIMEOUT_S = 60
PUSH_TIMEOUT_S = 300

# Same patterns as `.claude/commands/pre-merge-check.md` Section 2.6, the canonical copy
# (equality is tested).
SECRET_CONTENT_PATTERN = (
    "(AKIA[A-Z0-9]{16}|ghp_[a-zA-Z0-9]{36}|sk-[a-zA-Z0-9]{48}|gho_[a-zA-Z0-9]{36}"
    "|[Aa][Pp][Ii][_-]?[Kk][Ee][Yy][[:space:]]*[=:]"
    "|[Ss][Ee][Cc][Rr][Ee][Tt][_-]?[Kk][Ee][Yy][[:space:]]*[=:]"
    "|[Pp][Aa][Ss][Ss][Ww][Oo][Rr][Dd][[:space:]]*[=:]"
    "|[Pp][Rr][Ii][Vv][Aa][Tt][Ee][_-]?[Kk][Ee][Yy]"
    "|[Bb][Ee][Aa][Rr][Ee][Rr][[:space:]]+[a-zA-Z0-9_-]+"
    "|[Tt][Oo][Kk][Ee][Nn][[:space:]]*[=:])"
)
SECRET_FILENAME_PATTERN = r"(\.env|credentials|secret|\.pem|\.key|\.p12|\.pfx|id_rsa|id_ed25519)$"

_FULL_SHA = re.compile(r"[0-9a-f]{40}")
# Written by the workflow at the start of the comment, so review text cannot match.
_REVIEW_HEADERS = (
    re.compile(
        r"<!-- ai-pr-review:codex:(?:auto|rerun:\d+) -->\n<!-- ai-pr-review:head:([0-9a-f]{40}) -->"
    ),
    # Reruns from before the hidden line existed.
    re.compile(
        r"<!-- ai-pr-review:codex:rerun:\d+ -->\s+\U0001f501[^\n]*\s+"
        r"\*\*Head SHA:\*\* `([0-9a-f]{40})`"
    ),
)

_PR_FIELDS = (
    "number,state,title,createdAt,headRefOid,headRefName,baseRefName,isCrossRepository,labels,"
    "mergeable"
)


class CommandError(RuntimeError):
    """A gh/git call failed, timed out, or returned something unreadable."""


class Refused(RuntimeError):
    """``push`` will not push; the message is the reason."""


class PushRejected(CommandError):
    """The remote said that it did not update the branch."""


class PushUnknown(RuntimeError):
    """``git push`` failed, and the remote does not show whether the commit landed."""


class Result(NamedTuple):
    returncode: int
    stdout: str
    stderr: str


Runner = Callable[[List[str], int], Result]


def _name(argv: List[str]) -> str:
    """``argv`` for a message: program and subcommand, without option values."""
    words = argv[1:]
    while words[:1] == ["-c"]:
        words = words[2:]
    return f"`{' '.join([argv[0], *words[:2]])}`"


def run_command(argv: List[str], timeout: int) -> Result:
    """Run an argv list (never a shell). A timeout is a :class:`CommandError`."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GH_PROMPT_DISABLED="1")
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            timeout=timeout,
            env=env,
            stdin=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        raise CommandError(f"{_name(argv)} timed out after {timeout} s") from None
    except OSError as exc:
        raise CommandError(f"cannot run `{argv[0]}`: {exc}") from None
    return Result(proc.returncode, proc.stdout, proc.stderr)


def _failure(argv: List[str], result: Result) -> str:
    """A message for a failed call, without any login from a URL in its output."""
    detail = re.sub(r"://[^/\s]*@", "://", (result.stderr or result.stdout).strip())
    return f"{_name(argv)} failed ({result.returncode}): {detail[-500:]}"


def _out(run: Runner, argv: List[str], timeout: int = CALL_TIMEOUT_S) -> str:
    result = run(argv, timeout)
    if result.returncode != 0:
        raise CommandError(_failure(argv, result))
    return result.stdout


def _json(run: Runner, argv: List[str]) -> Any:
    text = _out(run, argv)
    try:
        return json.loads(text)
    except ValueError:
        raise CommandError(f"{_name(argv)} did not return JSON") from None


# ---------------------------------------------------------------------------
# GitHub reads
# ---------------------------------------------------------------------------


def fetch_pr(run: Runner, number: int) -> Dict[str, Any]:
    return _json(run, ["gh", "pr", "view", str(number), "--json", _PR_FIELDS])


def fetch_repo(run: Runner) -> Dict[str, Any]:
    return _json(run, ["gh", "api", "repos/{owner}/{repo}"])


def fetch_comments(run: Runner, number: int) -> List[Dict[str, Any]]:
    # REST, not `gh pr view --json comments`: that one has no updated-at and drops the
    # "[bot]" suffix from the author. `--paginate` merges the pages into one array.
    path = f"repos/{{owner}}/{{repo}}/issues/{number}/comments?per_page=100"
    return _json(run, ["gh", "api", "--paginate", path])


def fetch_run(run: Runner, pr: Dict[str, Any], sha: str) -> Optional[Dict[str, Any]]:
    """The newest push-triggered review run for ``sha`` in this PR, if any."""
    path = (
        f"repos/{{owner}}/{{repo}}/actions/workflows/{WORKFLOW_FILE}/runs"
        f"?event=pull_request&head_sha={sha}&per_page=100"
    )
    runs = _json(run, ["gh", "api", path])["workflow_runs"]
    runs = [
        r
        for r in runs
        # An earlier PR may have had the same branch and commit.
        if r["head_branch"] == pr["headRefName"]
        and r["created_at"] >= pr["createdAt"]
        and (not _pr_numbers(r) or pr["number"] in _pr_numbers(r))
    ]
    if not runs:
        return None
    newest = max(runs, key=lambda r: r["id"])
    if _pr_numbers(newest) != [pr["number"]]:
        # Possibly the run of another open PR with this branch: do not act on its result.
        return {**newest, "conclusion": None}
    return newest


def fetch_fork_request(
    run: Runner, pr: Dict[str, Any], comments: List[Dict[str, Any]]
) -> Tuple[Optional[int], str, Optional[Dict[str, Any]]]:
    """The newest ``/ai-review`` comment of a maintainer: its ID, its text, and the run it started.

    Such a run belongs to the default branch and names no PR; the workflow's ``run-name`` puts the
    PR, the comment's ID and its text into the title. That is the text as posted, so it counts more
    than the comment, which can be edited later. The run of any other comment is skipped and has the
    PR's title, which the contributor writes, so skipped runs do not count.
    """
    # GitHub's `startsWith` ignores case, so `/AI-Review` starts a run too, which then refuses.
    asked = [
        c
        for c in comments
        if (c["body"] or "").lower().startswith("/ai-review")
        and c["author_association"] in ("OWNER", "MEMBER", "COLLABORATOR")
    ]
    newest = max(asked, key=lambda c: c["id"], default=None)
    since = newest["created_at"] if newest else pr["createdAt"]
    path = (
        f"repos/{{owner}}/{{repo}}/actions/workflows/{WORKFLOW_FILE}/runs"
        f"?event=issue_comment&per_page=100&created=%3E%3D{since}"
    )
    title = re.compile(rf"AI review of #{pr['number']}, comment (\d+): (.*)", re.DOTALL)
    found = (newest["id"], newest["body"], None) if newest else (None, "", None)
    for page in _json(run, ["gh", "api", "--paginate", "--slurp", path]):
        for r in page["workflow_runs"]:
            match = title.fullmatch(r["display_title"])
            if match and r["conclusion"] != "skipped" and int(match[1]) >= (found[0] or 0):
                found = (int(match[1]), match[2], r)
    return found


def find_fork_review(
    comments: List[Dict[str, Any]], sha: str, review_run: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """The review of ``sha`` that this run posted, in its latest attempt."""
    start = (
        f"<!-- ai-pr-review:codex:rerun:{review_run['id']} -->\n"
        f"<!-- ai-pr-review:head:{sha} -->\n"
        f"<!-- ai-pr-review:attempt:{review_run['run_attempt']} -->\n"
    )
    for comment in comments:
        by_bot = (comment["user"] or {}).get("login") == REVIEW_AUTHOR
        if by_bot and (comment["body"] or "").startswith(start):
            return comment
    return None


def _pr_numbers(review_run: Dict[str, Any]) -> List[int]:
    """The open PRs GitHub links a run to; empty when it does not say."""
    return [p["number"] for p in review_run["pull_requests"]]


def find_review(
    comments: List[Dict[str, Any]], sha: str, since: str = ""
) -> Optional[Dict[str, Any]]:
    """The newest bot comment whose header, written by the workflow, names ``sha``.

    Comments last written before ``since`` do not count.
    """
    reviews = []
    for comment in comments:
        headers = [pattern.match(comment["body"] or "") for pattern in _REVIEW_HEADERS]
        by_bot = (comment["user"] or {}).get("login") == REVIEW_AUTHOR
        if not by_bot or comment["updated_at"] < since:
            continue
        if any(header and header.group(1) == sha for header in headers):
            reviews.append(comment)
    return max(reviews, key=lambda c: (c["updated_at"], c["id"])) if reviews else None


# ---------------------------------------------------------------------------
# Push count and eligibility
# ---------------------------------------------------------------------------


def state_path(run: Runner, number: int) -> str:
    common = _out(run, ["git", "rev-parse", "--git-common-dir"]).strip()
    return os.path.join(os.path.abspath(common), "ci-review-watch", f"pr-{number}.json")


def load_autonomous(path: str) -> Optional[List[str]]:
    """Commits pushed autonomously since the user last decided; None if unreadable."""
    try:
        with open(path, encoding="utf-8") as f:
            shas = json.load(f)["autonomous_shas"]
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(shas, list) or not all(isinstance(s, str) for s in shas):
        return None
    return shas


def save_autonomous(path: str, shas: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"autonomous_shas": shas}, f)
    os.replace(tmp, path)


def ineligible_reason(
    pr: Dict[str, Any],
    default_branch: str,
    autonomous: Optional[List[str]],
    user_directed: bool = False,
) -> Optional[str]:
    """Why Claude may not push to this PR unattended, or None if it may.

    ``user_directed`` lifts the cap only.
    """
    if pr["state"] != "OPEN":
        return f"the PR is {pr['state'].lower()}"
    if pr["isCrossRepository"]:
        return "the PR comes from a fork"
    if any(label["name"] == FREEZE_LABEL for label in pr["labels"]):
        return f"the PR is labelled {FREEZE_LABEL}"
    if pr["baseRefName"] != default_branch:
        return f"the PR does not target {default_branch}, which local review compares against"
    if autonomous is None:
        return "the saved push count is unreadable"
    if not user_directed and len(autonomous) >= MAX_AUTONOMOUS_PUSHES:
        return f"cap reached: {len(autonomous)} of {MAX_AUTONOMOUS_PUSHES} autonomous pushes used"
    return None


# ---------------------------------------------------------------------------
# watch
# ---------------------------------------------------------------------------


class Watcher:
    """One ``watch`` run. ``clock`` and ``sleep`` are injectable for tests."""

    def __init__(
        self,
        run: Runner,
        number: int,
        sha: Optional[str],
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.run = run
        self.number = number
        self.sha = sha
        self.clock = clock
        self.sleep = sleep
        self.started = clock()
        self.succeeded_at: Optional[float] = None
        self.ended: Optional[Tuple[int, int]] = None
        self.request_id: Optional[int] = None
        self.requested_at = self.started
        self.hint = ""

    def check_fork(
        self, pr: Dict[str, Any]
    ) -> Tuple[Optional[str], Dict[str, Any], Optional[Dict[str, Any]]]:
        """:meth:`check` for a PR from a fork, whose review a comment starts."""
        sha = self.sha or ""
        default_branch = fetch_repo(self.run)["default_branch"]
        if pr["baseRefName"] != default_branch:
            # An older review compared the commit with the default branch.
            self.hint = (
                f"the PR targets {pr['baseRefName']}; CI reviews it only for {default_branch}"
            )
            return "review_failed", pr, None
        comments = fetch_comments(self.run, self.number)
        request_id, text, review_run = fetch_fork_request(self.run, pr, comments)
        exact = text.strip() == f"/ai-review {sha}"
        if exact and request_id != self.request_id:
            if self.request_id is not None:
                self.requested_at = self.clock()  # a newer comment: its run needs time to show up
            self.request_id = request_id
        if review_run is None or not exact:
            if self.clock() - self.requested_at < NO_RUN_S:
                return None, pr, None
            what = "the newest `/ai-review` comment is not exactly"
            if exact:
                what = "GitHub lists no run for the comment"
            self.hint = f"{what} `/ai-review {sha}`"
            return "review_failed", pr, None
        review = find_fork_review(comments, sha, review_run)
        if review is not None:
            return "review", pr, review
        self.hint = f"see {review_run['html_url']}"
        if review_run["conclusion"] in ("success", "cancelled"):
            # The comment, or the run that replaces this one, can take a moment to show up.
            this_try = (review_run["id"], review_run["run_attempt"])
            if self.succeeded_at is None or self.ended != this_try:
                self.succeeded_at, self.ended = self.clock(), this_try
            waited = self.clock() - self.succeeded_at >= GRACE_S
            return ("review_failed" if waited else None), pr, None
        self.succeeded_at = None
        return ("review_failed" if review_run["conclusion"] else None), pr, None

    def check(self) -> Tuple[Optional[str], Dict[str, Any], Optional[Dict[str, Any]]]:
        """One look at GitHub: ``(outcome or None, pr, review comment or None)``."""
        pr = fetch_pr(self.run, self.number)
        if self.sha is None:
            self.sha = pr["headRefOid"]
        if pr["state"] != "OPEN":
            return "pr_closed", pr, None

        past_grace = self.clock() - self.started >= GRACE_S
        if pr["headRefOid"] != self.sha:
            # GitHub can lag a push, so a different head is believed only after a while.
            return ("superseded" if past_grace else None), pr, None
        if pr["isCrossRepository"]:
            return self.check_fork(pr)

        review_run = fetch_run(self.run, pr, self.sha)
        # If the same commit is reviewed again, such as after a reopen, wait for the new review.
        since = ""
        if review_run and _pr_numbers(review_run) == [self.number]:
            since = review_run["run_started_at"]
        review = find_review(fetch_comments(self.run, self.number), self.sha, since)
        if review is not None:
            return "review", pr, review

        conclusion = review_run.get("conclusion") if review_run else None
        # A cancelled run is still pending: an `/ai-review` comment cancels the run and
        # posts its own review of the same head.
        failed = conclusion not in (None, "", "success", "cancelled")
        if pr["mergeable"] == "CONFLICTING" and (review_run is None or failed):
            # Right after a push GitHub can still report the old head's mergeability.
            return ("conflict" if past_grace else None), pr, None
        if failed:
            return "review_failed", pr, None
        if conclusion == "success":
            if self.succeeded_at is None:
                self.succeeded_at = self.clock()
            elif self.clock() - self.succeeded_at >= GRACE_S:
                return "review_failed", pr, None
        return None, pr, None

    def report(self, outcome: str, pr: Dict[str, Any], review: Optional[Dict[str, Any]]) -> str:
        autonomous = load_autonomous(state_path(self.run, self.number))
        reason = ineligible_reason(pr, fetch_repo(self.run)["default_branch"], autonomous)
        used = "unknown" if autonomous is None else str(len(autonomous))
        lines = [
            f"outcome: {outcome}",
            f"pr: {self.number}",
            f"sha: {self.sha}",
            f"mergeable: {pr['mergeable']}",
            f"autonomous pushes used: {used} of {MAX_AUTONOMOUS_PUSHES}",
            f"eligible: {'yes' if reason is None else f'no ({reason})'}",
        ]
        if review is not None:
            lines.append(f"review file: {self.save_review(review['body'])}")
            lines.append(f"review url: {review['html_url']}")
        elif outcome == "review_failed" and self.hint:
            lines.append(f"reason: {self.hint}")
        return "\n".join(lines)

    def save_review(self, body: str) -> str:
        top = _out(self.run, ["git", "rev-parse", "--show-toplevel"]).strip()
        folder = os.path.join(top, ".claude", "reviews")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"ci-review-pr{self.number}-{(self.sha or '')[:8]}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(body.rstrip() + "\n")
        return path

    def watch(self, once: bool = False) -> int:
        failures = 0
        while True:
            timed_out = self.clock() - self.started >= DEADLINE_S
            try:
                outcome, pr, review = self.check()
                if outcome is None and once:
                    outcome = "pending"
                elif outcome is None and timed_out:
                    outcome = "timeout"
                if outcome is not None:
                    print(self.report(outcome, pr, review), flush=True)
                    return 0
                failures = 0
            except CommandError as exc:
                failures += 1
                if once or timed_out or failures >= MAX_CONSECUTIVE_FAILURES:
                    print(
                        f"outcome: error\npr: {self.number}\nsha: {self.sha}\n"
                        f"failed checks in a row: {failures}\nlast error: {exc}",
                        flush=True,
                    )
                    return 1
            self.sleep(POLL_S)


# ---------------------------------------------------------------------------
# push
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def push_lock(path: str) -> Iterator[None]:
    """Let one push per PR run at a time, so that none loses another's count."""
    import fcntl  # POSIX only; imported here so that the module loads anywhere

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(f"{path}.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Refused("another push to this PR is running") from None
        yield


class Destination:
    """The PR's repository, as one fixed address for every read and write of a push.

    The address is what ``origin`` pushes to, after checking that it is the repository ``gh``
    read the PR from. Git gets it as the rewrite target of a random name. It rewrites an
    address only once and the longest match wins, so no configured rule applies, and a later
    change to ``origin`` has no effect. Newer versions of git update ``origin``'s tracking
    branch after the push; with older ones the next fetch does.
    """

    def __init__(self, run: Runner, repo: Dict[str, Any]) -> None:
        self.run = run
        host, name = re.sub(r"^https?://", "", repo["html_url"]).split("/", 1)
        host, name = re.escape(host), re.escape(name)
        user = r"[\w.-]+@"
        # No user part for https: it can hold a token, which git could print in an error.
        wanted = (
            rf"https://{host}/{name}(\.git)?/?"
            rf"|ssh://({user})?{host}(:22)?/{name}(\.git)?/?"
            rf"|({user})?{host}:{name}(\.git)?/?"
        )
        urls = _out(run, ["git", "remote", "get-url", "--push", "--all", "origin"]).split()
        if len(urls) != 1 or not re.fullmatch(wanted, urls[0], re.IGNORECASE | re.ASCII):
            raise Refused(
                f"origin must push to {repo['html_url']} and only there, without credentials "
                "in the address"
            )
        self.name = f"ci-review-{secrets.token_hex(8)}:pr"
        self.config = []
        for rule in ("insteadOf", "pushInsteadOf"):
            self.config += ["-c", f"url.{urls[0]}.{rule}={self.name}"]

    def git(self, command: str, *args: str, timeout: int = CALL_TIMEOUT_S) -> str:
        return _out(self.run, ["git", *self.config, command, *args], timeout)

    def head(self, ref: str) -> str:
        """The destination's commit for ``ref``."""
        fields = self.git("ls-remote", self.name, ref).split()
        if not fields:
            raise CommandError(f"the remote has no {ref}")
        return fields[0]

    def fetch(self, ref: str) -> str:
        """The same, with its history made available locally (no ref is changed)."""
        sha = self.head(ref)
        self.git("fetch", "--quiet", "--no-tags", "--no-write-fetch-head", self.name, ref)
        return sha

    def push(self, sha: str, ref: str, expect: str) -> None:
        lease = f"--force-with-lease={ref}:{expect}"
        # This branch only, whatever `push.followTags` and `push.recurseSubmodules` say.
        only = ["--no-follow-tags", "--recurse-submodules=no"]
        argv = ["git", *self.config, "push", "--porcelain", *only, lease, self.name]
        argv.append(f"{sha}:{ref}")
        result = self.run(argv, PUSH_TIMEOUT_S)
        if result.returncode != 0:
            status = rf"^!\t\S*:{re.escape(ref)}\t(\[(remote )?rejected\].*)"
            rejected = re.search(status, result.stdout, re.MULTILINE)
            if rejected:
                raise PushRejected(f"git push: {rejected.group(1)}")
            raise CommandError(_failure(argv, result))


def scan_for_secrets(run: Runner, head: str, exclude: List[str]) -> List[str]:
    """Where ``head``'s unpushed commits match a secret pattern: files, by content or by
    name, and commit messages.

    Looks at each commit, so a secret added and later removed is still found.
    ``--remerge-diff`` shows what a merge commit itself introduced, without repeating
    everything it brought in from the other branch.
    """
    log = ["git", "log", "--remerge-diff", "--name-only", "--format=", "-z"]
    commits = [head, "--not", *exclude, "--"]
    # `--text` because `-G` ignores binary files without it.
    by_content = _out(run, [*log, "--text", "-G", SECRET_CONTENT_PATTERN, *commits])
    by_name = _out(run, [*log, *commits])
    name_pattern = re.compile(SECRET_FILENAME_PATTERN, re.IGNORECASE)
    content_pattern = re.compile(SECRET_CONTENT_PATTERN.replace("[[:space:]]", r"\s"))
    hits = {name.strip("\n") for name in by_content.split("\0")}
    for name in (n.strip("\n") for n in by_name.split("\0")):
        if name_pattern.search(name) or content_pattern.search(name):
            hits.add(name)
    # A name that looks like a credential is described, not shown.
    unnamed = "(a file whose name looks like a credential)"
    found = {unnamed if content_pattern.search(hit) else hit for hit in hits - {""}}
    if content_pattern.search(_out(run, ["git", "log", "--format=%B", *commits])):
        found.add("(a commit message)")
    if _out(run, ["git", "rev-list", "--min-parents=3", *commits]):
        found.add("(a merge of three or more commits, which git cannot scan)")
    return sorted(found)


def is_ancestor(run: Runner, ancestor: str, descendant: str) -> bool:
    argv = ["git", "merge-base", "--is-ancestor", ancestor, descendant]
    result = run(argv, CALL_TIMEOUT_S)
    if result.returncode not in (0, 1):
        raise CommandError(_failure(argv, result))
    return result.returncode == 0


def last_reviewed_commit(run: Runner) -> Optional[str]:
    top = _out(run, ["git", "rev-parse", "--show-toplevel"]).strip()
    try:
        with open(
            os.path.join(top, ".claude", "reviews", "review-state.json"), encoding="utf-8"
        ) as f:
            return json.load(f).get("last_reviewed_commit")
    except (OSError, ValueError, AttributeError):
        return None


def push(
    run: Runner,
    number: int,
    expect_remote: str,
    rebased: bool = False,
    user_directed: bool = False,
    secrets_confirmed: Optional[str] = None,
    unreviewed_confirmed: bool = False,
) -> str:
    """Check everything, then push HEAD to the PR's branch. Raises :class:`Refused`."""
    path = state_path(run, number)
    with push_lock(path):
        return _push_locked(
            run,
            number,
            expect_remote,
            path,
            rebased,
            user_directed,
            secrets_confirmed,
            unreviewed_confirmed,
        )


def _push_locked(
    run: Runner,
    number: int,
    expect_remote: str,
    path: str,
    rebased: bool,
    user_directed: bool,
    secrets_confirmed: Optional[str],
    unreviewed_confirmed: bool,
) -> str:
    previous = load_autonomous(path)
    repo = fetch_repo(run)
    default_branch = repo["default_branch"]

    def check_pr() -> Dict[str, Any]:
        pr = fetch_pr(run, number)
        reason = ineligible_reason(pr, default_branch, previous, user_directed)
        if reason is not None:
            raise Refused(reason)
        if pr["headRefOid"] != expect_remote:
            raise Refused(f"the PR head is {pr['headRefOid']}, not {expect_remote}")
        return pr

    branch = check_pr()["headRefName"]
    assert previous is not None  # an unreadable count is ineligible
    destination = Destination(run, repo)

    current = run(["git", "symbolic-ref", "--short", "HEAD"], CALL_TIMEOUT_S).stdout.strip()
    if current != branch:
        raise Refused(f"the current branch is {current or 'detached'}, not the PR's {branch}")
    if _out(run, ["git", "status", "--porcelain"]).strip():
        raise Refused("the working tree has uncommitted or untracked files")

    head = _out(run, ["git", "rev-parse", "HEAD"]).strip()
    base = _out(run, ["git", "rev-parse", f"refs/remotes/origin/{default_branch}"]).strip()
    if head == expect_remote:
        raise Refused("there is nothing to push")
    if rebased:
        if not is_ancestor(run, base, head):
            raise Refused(f"HEAD is not based on origin/{default_branch}")
    elif not is_ancestor(run, expect_remote, head):
        raise Refused("HEAD does not contain the PR's current head (use --rebased after a rebase)")

    if not unreviewed_confirmed and last_reviewed_commit(run) != head:
        raise Refused("local review has not seen this commit")
    if secrets_confirmed != head:
        # Skip only what the destination itself has, not what `origin/<default>` says it has.
        published = destination.fetch(f"refs/heads/{default_branch}")
        hits = scan_for_secrets(run, head, [expect_remote, published])
        if hits:
            where = ", ".join(map(repr, hits))
            raise Refused(f"possible secrets in unpushed commits up to {head}: {where}")

    # The label may have been added while the checks above ran. This is the last look: GitHub
    # itself does not refuse a push to a labelled PR, so one added from here on is missed.
    check_pr()

    # Recorded before the push and kept if it fails, because a failure can be reported for a
    # push that landed. Trying the same commit again does not count twice.
    updated = previous if head in previous else [*previous, head]
    if not user_directed:
        save_autonomous(path, updated)
    ref = f"refs/heads/{branch}"
    try:
        destination.push(head, ref, expect_remote)
    except PushRejected as exc:
        raise Refused(str(exc)) from None
    except CommandError as exc:
        try:
            actual = destination.head(ref)
        except CommandError:
            raise PushUnknown(f"{ref} cannot be read: {exc}") from None
        if actual != head:
            raise PushUnknown(f"{ref} is at {actual}: {exc}") from None
    if user_directed:
        updated = []
        save_autonomous(path, updated)

    return (
        f"pushed: {head}\npr: {number}\n"
        f"autonomous pushes used: {len(updated)} of {MAX_AUTONOMOUS_PUSHES}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _pr_number(text: str) -> int:
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise argparse.ArgumentTypeError("must be a PR number")
    return int(text)


def _sha(text: str) -> str:
    if not _FULL_SHA.fullmatch(text):
        raise argparse.ArgumentTypeError("must be a full 40-character commit SHA")
    return text


def main(argv: Optional[List[str]] = None, run: Runner = run_command) -> int:
    parser = argparse.ArgumentParser(description="Wait for a PR's CI AI review, or answer it.")
    sub = parser.add_subparsers(dest="command", required=True)

    w = sub.add_parser("watch", help="wait until the review of a pushed commit is posted")
    w.add_argument("--pr", type=_pr_number, required=True)
    w.add_argument("--sha", type=_sha, help="pushed commit (default: the PR's current head)")
    w.add_argument("--once", action="store_true", help="look once and report `pending` if not done")

    p = sub.add_parser("push", help="push HEAD to the PR if every check passes")
    p.add_argument("--pr", type=_pr_number, required=True)
    p.add_argument(
        "--expect-remote", type=_sha, required=True, help="the PR head that `watch` printed"
    )
    p.add_argument(
        "--rebased", action="store_true", help="HEAD was rebased onto the default branch"
    )
    p.add_argument(
        "--user-directed",
        action="store_true",
        help="the user decided on this push: ignore the cap and restart the count",
    )
    p.add_argument(
        "--secrets-confirmed",
        type=_sha,
        metavar="SHA",
        help="the user looked at what the secret scan listed for this commit",
    )
    p.add_argument(
        "--unreviewed-confirmed",
        action="store_true",
        help="the user said to push without a further local review",
    )
    args = parser.parse_args(argv)

    if args.command == "watch":
        return Watcher(run, args.pr, args.sha).watch(once=args.once)
    try:
        print(
            push(
                run,
                args.pr,
                args.expect_remote,
                rebased=args.rebased,
                user_directed=args.user_directed,
                secrets_confirmed=args.secrets_confirmed,
                unreviewed_confirmed=args.unreviewed_confirmed,
            )
        )
    except (Refused, CommandError) as exc:
        print(f"not pushed: {exc}", file=sys.stderr)
        return 1
    except PushUnknown as exc:
        print(f"push result unknown: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
