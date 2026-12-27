"""Tests for .claude/scripts/pr_review_watch.py — the CI review watcher, its push and `ready`.

``watch`` runs against canned GitHub answers and a fake clock. ``push`` runs real git in a
temporary repository with a local bare remote; only the ``gh`` calls are canned. Skipped
when the script is absent (installed distribution, or CI's copy of ``tests/`` alone);
``test_command_contract.py`` checks that a repo checkout has it.
"""

import importlib.util
import json
import pathlib
import re
import subprocess

import pytest


def _find_script():
    cand = (
        pathlib.Path(__file__).resolve().parent.parent
        / ".claude"
        / "scripts"
        / "pr_review_watch.py"
    )
    if cand.exists():
        return cand
    try:
        root = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        cand = pathlib.Path(root) / ".claude" / "scripts" / "pr_review_watch.py"
        if cand.exists():
            return cand
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return None


_SCRIPT = _find_script()
pytestmark = pytest.mark.skipif(_SCRIPT is None, reason="pr_review_watch.py not found")

SHA = "a" * 40
OTHER = "b" * 40
BRANCH = "fix/thing"
LATER = "2026-12-19T10:05:00Z"
LATEST = "2026-12-19T10:30:00Z"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("pr_review_watch", _SCRIPT)
    m = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def _pr(**over):
    pr = {
        "number": 7,
        "state": "OPEN",
        "title": "Fix `thing`",
        "createdAt": "2026-12-19T10:00:00Z",
        "headRefOid": SHA,
        "headRefName": BRANCH,
        "baseRefName": "main",
        "isCrossRepository": False,
        "labels": [],
        "mergeable": "MERGEABLE",
    }
    pr.update(over)
    return pr


def _run(conclusion="success", run_id=1, branch=BRANCH, created="2026-12-19T10:00:05Z", prs=(7,)):
    return {
        "id": run_id,
        "head_branch": branch,
        "created_at": created,
        "conclusion": conclusion,
        "run_started_at": created,
        "pull_requests": [{"number": n} for n in prs],
    }


def _comment(
    sha,
    cid=1,
    login="github-actions[bot]",
    text="Findings",
    first=False,
    hidden_line=True,
    updated=LATER,
):
    """A review comment as the workflow writes it.

    Without ``hidden_line`` it is the older format, where a first review names no commit.
    """
    lines = [f"<!-- ai-pr-review:codex:{'auto' if first else f'rerun:{cid}'} -->"]
    if hidden_line:
        lines.append(f"<!-- ai-pr-review:head:{sha} -->")
    lines.append("")
    if not first:
        lines += ["\U0001f501 **AI review rerun** (requested by @x)", ""]
    if hidden_line or not first:
        lines += [f"**Head SHA:** `{sha}`", "", "---"]
    return {
        "id": cid,
        "user": {"login": login},
        "author_association": "NONE",
        "updated_at": updated,
        "body": "\n".join([*lines, text]),
        "html_url": f"https://example.test/{cid}",
    }


SINCE = "2026-12-19T10:00:00Z"  # of the comment that asks for a fork's review


class GitHub:
    """Canned gh answers and a fake clock. ``at`` changes the answers at a given time."""

    def __init__(self, mod, tmp_path, pr=None, comments=(), runs=()):
        self.mod = mod
        self.tmp_path = tmp_path
        self.pr = pr or _pr()
        self.comments = list(comments)
        self.runs = list(runs)
        self.now = 0.0
        self.events = []
        self.errors = 0
        self.hang = False
        self.started = "Sat Dec 26 18:40:28 2026"
        self.diff_comments = []
        self.timeline = [{"event": "labeled", "created_at": "2030-01-01T00:00:00Z"}]

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        while self.events and self.events[0][0] <= self.now:
            self.events.pop(0)[1]()

    def at(self, when, **attrs):
        self.events.append((when, lambda: [setattr(self, k, v) for k, v in attrs.items()]))

    def __call__(self, argv, timeout):
        if argv[0] == "env":
            assert argv[1:5] == ["LC_ALL=C", "ps", "-o", "lstart="]
            return self.mod.Result(0, f"{self.started}    \n", "")
        if argv[0] == "git":
            answer = {
                "--git-common-dir": self.tmp_path / ".git",
                "--show-toplevel": self.tmp_path,
            }[argv[2]]
            return self.mod.Result(0, f"{answer}\n", "")
        if self.hang:
            raise self.mod.CommandError("`gh` timed out after 60 s")
        if self.errors > 0:
            self.errors -= 1
            return self.mod.Result(1, "", "HTTP 502")
        if argv[:3] == ["gh", "pr", "view"]:
            data = self.pr
        elif argv[-1] == "repos/{owner}/{repo}":
            data = {"default_branch": "main"}
        elif "/events" in argv[-1]:
            assert "--paginate" in argv
            data = self.timeline
        elif "/pulls/7/comments" in argv[-1]:
            assert "--paginate" in argv
            data = self.diff_comments
        elif "/comments" in argv[-1]:
            assert "--paginate" in argv
            data = self.comments
        else:
            fork = self.pr["isCrossRepository"]
            query = "event=issue_comment" if fork else f"event=pull_request&head_sha={SHA}"
            assert f"runs?{query}&" in argv[-1]
            data = {"workflow_runs": self.runs}
            if fork:
                assert "--slurp" in argv and argv[-1].endswith(f"&created=%3E%3D{SINCE}")
                data = [{"workflow_runs": self.runs[:1]}, {"workflow_runs": self.runs[1:]}]
        return self.mod.Result(0, json.dumps(data), "")


@pytest.fixture
def github(mod, tmp_path):
    def make(**kw):
        return GitHub(mod, tmp_path, **kw)

    return make


def _watch(gh, capsys, sha=SHA, once=False):
    rc = gh.mod.Watcher(gh, 7, sha, clock=gh.clock, sleep=gh.sleep).watch(once=once)
    out = capsys.readouterr().out
    return rc, dict(line.split(": ", 1) for line in out.strip().splitlines())


# ---------------------------------------------------------------------------
# watch
# ---------------------------------------------------------------------------


def test_review_arriving_later_is_reported_and_saved(github, capsys, tmp_path):
    gh = github(runs=[_run(conclusion=None)])
    gh.at(180, comments=[_comment(SHA, cid=9, text="## Overall assessment")], runs=[_run()])
    rc, out = _watch(gh, capsys)
    assert rc == 0 and gh.now == 180
    assert out["outcome"] == "review"
    assert out["sha"] == SHA
    assert out["mergeable"] == "MERGEABLE"
    assert out["autonomous pushes used"] == "0 of 4"
    assert out["eligible"] == "yes"
    assert out["review url"] == "https://example.test/9"
    saved = pathlib.Path(out["review file"])
    assert saved == tmp_path / ".claude" / "reviews" / (
        f"ci-review-pr7-{SHA[:8]}-{out['review id']}.md"
    )
    assert "## Overall assessment" in saved.read_text(encoding="utf-8")


def test_default_sha_is_the_pr_head(github, capsys):
    _, out = _watch(github(comments=[_comment(SHA)]), capsys, sha=None, once=True)
    assert (out["outcome"], out["sha"]) == ("review", SHA)


def test_newest_review_of_the_sha_wins(github, capsys):
    comments = [_comment(SHA, cid=3), _comment(SHA, cid=5), _comment(OTHER, cid=8)]
    _, out = _watch(github(comments=comments), capsys, once=True)
    assert out["review url"].endswith("/5")


def test_match_far_down_a_long_comment_list(github, capsys):
    comments = [_comment(OTHER, cid=i) for i in range(1, 250)] + [_comment(SHA, cid=250)]
    _, out = _watch(github(comments=comments), capsys, once=True)
    assert out["review url"].endswith("/250")


@pytest.mark.parametrize("conclusion", [None, "success"], ids=["running", "just-done"])
def test_older_review_of_the_same_commit_does_not_end_the_wait(github, capsys, conclusion):
    """The PR was reopened: the same commit is reviewed again."""
    old = _comment(SHA, cid=1, updated="2026-12-18T10:00:00Z")
    gh = github(comments=[old], runs=[_run(conclusion)])
    gh.at(60, comments=[old, _comment(SHA, cid=2)], runs=[_run()])
    _, out = _watch(gh, capsys)
    assert out["review url"].endswith("/2") and gh.now == 60


def test_first_review_updated_in_place_beats_an_older_rerun(github, capsys):
    updated = _comment(SHA, cid=1, first=True)
    rerun = _comment(SHA, cid=2, updated="2026-12-18T10:00:00Z")
    _, out = _watch(github(comments=[updated, rerun], runs=[_run()]), capsys, once=True)
    assert out["review url"].endswith("/1")


def test_rerun_in_the_older_format(github, capsys):
    _, out = _watch(github(comments=[_comment(SHA, hidden_line=False)]), capsys, once=True)
    assert out["outcome"] == "review"


def test_a_newer_run_of_another_pr_does_not_hide_this_prs_result(github, capsys):
    gh = github(runs=[_run("failure", run_id=1), _run(None, run_id=2, prs=(4,))])
    _, out = _watch(gh, capsys, once=True)
    assert out["outcome"] == "review_failed"


@pytest.mark.parametrize("prs", [(4, 7), ()], ids=["shared", "unknown"])
def test_result_of_a_run_that_may_be_another_prs_is_not_used(github, capsys, prs):
    gh = github(pr=_pr(mergeable="CONFLICTING"), runs=[_run("failure", prs=prs)])
    gh.at(300, comments=[_comment(SHA)])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review" and gh.now == 300


def test_first_review_of_a_pr(github, capsys):
    _, out = _watch(github(comments=[_comment(SHA, first=True)]), capsys, once=True)
    assert out["outcome"] == "review"


@pytest.mark.parametrize(
    "comment",
    [
        _comment(OTHER),
        _comment(OTHER, first=True),
        _comment(SHA, login="someone"),
        _comment(SHA, first=True, hidden_line=False),
        _comment(
            SHA, first=True, hidden_line=False, text=f"**Head SHA:** `{SHA}`\n\n---\nFindings"
        ),
        _comment(
            SHA,
            first=True,
            hidden_line=False,
            text=f"<!-- ai-pr-review:head:{SHA} -->\n\nFindings",
        ),
        _comment(OTHER, text=f"<!-- ai-pr-review:head:{SHA} -->\n\n**Head SHA:** `{SHA}`"),
    ],
    ids=[
        "other-sha",
        "late-opening",
        "other-author",
        "old-first",
        "old-prose",
        "old-prose-hidden",
        "quoted",
    ],
)
def test_not_a_review_of_this_commit(github, capsys, comment):
    _, out = _watch(github(comments=[comment], runs=[_run()]), capsys, once=True)
    assert out["outcome"] == "pending"


@pytest.mark.parametrize(
    "over",
    [{"branch": "other"}, {"created": "2026-12-01T10:00:00Z"}, {"prs": (4,)}],
    ids=["other-branch", "earlier-pr", "other-open-pr"],
)
def test_runs_of_another_pr_with_the_same_commit_are_ignored(github, capsys, over):
    _, out = _watch(github(runs=[_run("failure", **over)]), capsys, once=True)
    assert out["outcome"] == "pending"


def test_run_failure(github, capsys):
    gh = github(runs=[_run("success", run_id=5), _run("failure", run_id=6)])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review_failed" and gh.now == 0


def test_success_without_a_comment_fails_after_the_grace_period(github, capsys):
    gh = github(runs=[_run()])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review_failed" and gh.now == 120


def test_cancelled_run_keeps_waiting(github, capsys):
    gh = github(runs=[_run("cancelled")])
    gh.at(600, comments=[_comment(SHA)])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review" and gh.now == 600


@pytest.mark.parametrize("runs", [[], [_run("failure")]], ids=["no-run", "failed-run"])
def test_conflict_after_the_grace_period(github, capsys, runs):
    gh = github(pr=_pr(mergeable="CONFLICTING"), runs=runs)
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "conflict" and gh.now == 120


def test_stale_conflict_right_after_a_push_is_ignored(github, capsys):
    gh = github(pr=_pr(mergeable="CONFLICTING"))
    gh.at(60, pr=_pr(), runs=[_run(conclusion=None)])
    gh.at(240, comments=[_comment(SHA)])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review"


def test_conflict_is_not_reported_while_a_run_is_active(github, capsys):
    gh = github(pr=_pr(mergeable="CONFLICTING"), runs=[_run(conclusion=None)])
    gh.at(300, comments=[_comment(SHA)])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review" and out["mergeable"] == "CONFLICTING"


def test_superseded_only_after_the_grace_period(github, capsys):
    gh = github(pr=_pr(headRefOid=OTHER))
    _, out = _watch(gh, capsys)
    assert (out["outcome"], out["sha"]) == ("superseded", SHA) and gh.now == 120


def test_lagging_head_is_not_superseded(github, capsys):
    gh = github(pr=_pr(headRefOid=OTHER))
    gh.at(60, pr=_pr(), comments=[_comment(SHA)])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review"


@pytest.mark.parametrize("state", ["MERGED", "CLOSED"])
def test_closed_pr(github, capsys, state):
    _, out = _watch(github(pr=_pr(state=state)), capsys)
    assert out["outcome"] == "pr_closed"
    assert out["eligible"] == f"no (the PR is {state.lower()})"


# A PR from a fork: the maintainer's comment starts the review -----------------------


FORK = _pr(isCrossRepository=True)


def _fork_run(run_id=1, conclusion=None, sha=SHA, title=None, request=100, attempt=1):
    return {
        "id": run_id,
        "run_attempt": attempt,
        "conclusion": conclusion,
        "display_title": title or f"AI review of #7, comment {request}: /ai-review {sha}",
        "html_url": f"https://example.test/run/{run_id}",
    }


def _fork_comment(run_id=1, attempt=1):
    lines = [f"codex:rerun:{run_id}", f"head:{SHA}", f"attempt:{attempt}"]
    body = "\n".join(f"<!-- ai-pr-review:{line} -->" for line in lines) + "\n\nfindings"
    url = f"https://example.test/{run_id}/{attempt}"
    return {**_comment(SHA), "body": body, "html_url": url}


def _request(cid=100, body=f"/ai-review {SHA}", by="OWNER"):
    return {
        "id": cid,
        "user": {"login": "maintainer"},
        "author_association": by,
        "body": body,
        "created_at": SINCE,
        "updated_at": SINCE,
    }


def test_fork_review(github, capsys):
    gh = github(pr=FORK, comments=[_request()])
    gh.at(120, runs=[_fork_run()])
    gh.at(300, runs=[_fork_run(1, "success")], comments=[_request(), _fork_comment(1)])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review" and gh.now == 300
    assert out["eligible"] == "no (the PR comes from a fork)"
    assert pathlib.Path(out["review file"]).exists()


def test_fork_review_on_a_conflicting_pr(github, capsys):
    gh = github(
        pr=_pr(isCrossRepository=True, mergeable="CONFLICTING"),
        runs=[_fork_run()],
        comments=[_request()],
    )
    gh.at(300, runs=[_fork_run(1, "success")], comments=[_request(), _fork_comment(1)])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review" and out["mergeable"] == "CONFLICTING"


@pytest.mark.parametrize("old", ["success", "failure", "cancelled"])
def test_fork_second_review_of_a_commit_is_not_the_first(github, capsys, old):
    """The new run may show up late; until then the first one is not an answer."""
    first = _fork_run(1, old, request=100)
    comments = [_request(100), _fork_comment(1), _request(101)]
    _, out = _watch(github(pr=FORK, runs=[first], comments=comments), capsys, once=True)
    assert out["outcome"] == "pending"
    gh = github(pr=FORK, runs=[first], comments=comments)
    gh.at(300, runs=[_fork_run(2, request=101), first])
    done = [_fork_run(2, "success", request=101), first]
    gh.at(480, runs=done, comments=[*comments, _fork_comment(2)])
    _, out = _watch(gh, capsys)
    assert out["review url"].endswith("/2/1") and gh.now == 480


def test_fork_review_that_was_done_before_the_watch(github, capsys):
    comments = [_request(), _fork_comment(1)]
    gh = github(pr=FORK, runs=[_fork_run(1, "success")], comments=comments)
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review" and gh.now == 0


@pytest.mark.parametrize(
    "request_",
    [_request(by="CONTRIBUTOR"), _request(body=f"/ai-review {OTHER}"), _request(body="/ai-review")],
)
def test_fork_comment_that_starts_nothing(github, capsys, request_):
    gh = github(pr=FORK, comments=[request_])
    _, out = _watch(gh, capsys)
    assert (out["outcome"], gh.now) == ("review_failed", 600)
    assert "is not exactly" in out["reason"]


@pytest.mark.parametrize("newer", [f"/ai-review {SHA[:8]}", f"/AI-Review {SHA}"])
def test_fork_newest_comment_decides(github, capsys, newer):
    """A newer, mistyped comment cancels the review of the older one."""
    comments = [_request(100), _fork_comment(1), _request(101, body=newer)]
    refused = _fork_run(2, "failure", title=f"AI review of #7, comment 101: {newer}")
    for runs in ([_fork_run(1, "success")], [refused, _fork_run(1, "success")]):
        _, out = _watch(github(pr=FORK, runs=runs, comments=comments), capsys)
        assert out["outcome"] == "review_failed" and "is not exactly" in out["reason"]


@pytest.mark.parametrize("edited", ["thanks, done", f"/ai-review {SHA}\n\nThanks!"])
def test_fork_comment_edited_after_it_started_the_review(github, capsys, edited):
    """The run keeps the text as posted, so neither its own review nor an older one is mixed up."""
    comments = [_request(100), _fork_comment(1), _request(101, body=edited)]
    runs = [_fork_run(2, request=101), _fork_run(1, "success")]
    gh = github(pr=FORK, runs=runs, comments=comments)
    done = [_fork_run(2, "success", request=101), _fork_run(1, "success")]
    gh.at(300, runs=done, comments=[*comments, _fork_comment(2)])
    _, out = _watch(gh, capsys)
    assert out["review url"].endswith("/2/1") and gh.now == 300


def test_fork_retargeted_after_the_review(github, capsys):
    pr = _pr(isCrossRepository=True, baseRefName="release")
    comments = [_request(), _fork_comment(1)]
    _, out = _watch(github(pr=pr, runs=[_fork_run(1, "success")], comments=comments), capsys)
    assert out["outcome"] == "review_failed" and "targets release" in out["reason"]


def test_fork_run_repeated_by_hand_on_github(github, capsys):
    """Both attempts have the same run ID, and here also the same times."""
    comments = [_request(), _fork_comment(1, 1)]
    gh = github(pr=FORK, runs=[_fork_run(attempt=2)], comments=comments)
    done = [_fork_run(1, "success", attempt=2)]
    gh.at(300, runs=done, comments=[*comments, _fork_comment(1, 2)])
    _, out = _watch(gh, capsys)
    assert out["review url"].endswith("/1/2") and gh.now == 300


def test_fork_failure_is_reported_at_once(github, capsys):
    gh = github(pr=FORK, runs=[_fork_run()], comments=[_request()])
    gh.at(60, runs=[_fork_run(1, "failure")])
    _, out = _watch(gh, capsys)
    assert (out["outcome"], gh.now) == ("review_failed", 60)
    assert out["reason"] == "see https://example.test/run/1"


@pytest.mark.parametrize("conclusion", ["success", "cancelled"])
def test_fork_run_that_ends_without_a_review(github, capsys, conclusion):
    gh = github(pr=FORK, runs=[_fork_run()], comments=[_request()])
    gh.at(60, runs=[_fork_run(1, conclusion)])
    _, out = _watch(gh, capsys)
    assert (out["outcome"], gh.now) == ("review_failed", 180)


def test_fork_run_replaced_by_a_newer_comment(github, capsys):
    """The wait for the comment starts anew with the new run."""
    old = _fork_run(1, "cancelled", request=100)
    gh = github(pr=FORK, runs=[old], comments=[_request(100)])
    gh.at(60, comments=[_request(100), _request(101)])
    done = [_fork_run(2, "success", request=101), old]
    gh.at(180, runs=done)
    gh.at(240, comments=[_request(100), _request(101), _fork_comment(2)])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review" and gh.now == 240


def test_fork_newer_comment_late_in_the_watch(github, capsys):
    """Its run gets the full time to show up, however long the watch has been going."""
    gh = github(pr=FORK, runs=[_fork_run(1)], comments=[_request(100)])
    gh.at(660, comments=[_request(100), _request(101)])
    done = [_fork_run(2, "success", request=101), _fork_run(1, "cancelled")]
    gh.at(720, runs=done, comments=[_request(100), _request(101), _fork_comment(2)])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "review" and gh.now == 720


def test_fork_without_a_run_for_the_commit(github, capsys):
    others = [
        _fork_run(5, "failure", sha=OTHER),
        _fork_run(6, "failure", title="AI review of #7: /ai-review"),
        # An ordinary comment on a PR that the contributor titled like a review run.
        _fork_run(7, "skipped"),
    ]
    gh = github(pr=FORK, runs=others, comments=[_request()])
    _, out = _watch(gh, capsys)
    assert (out["outcome"], gh.now) == ("review_failed", 600)
    assert f"/ai-review {SHA}" in out["reason"]
    _, out = _watch(github(pr=FORK, runs=others, comments=[_request()]), capsys, once=True)
    assert out["outcome"] == "pending"


def test_fork_pushed_to_after_the_comment(github, capsys):
    gh = github(pr=_pr(isCrossRepository=True, headRefOid=OTHER), runs=[_fork_run(1, "failure")])
    _, out = _watch(gh, capsys)
    assert out["outcome"] == "superseded"


def test_deadline(github, capsys):
    gh = github(runs=[_run(conclusion=None)])
    rc, out = _watch(gh, capsys)
    assert (rc, out["outcome"]) == (0, "timeout") and gh.now == 45 * 60


def test_transient_errors_are_retried(github, capsys):
    gh = github(comments=[_comment(SHA)])
    gh.errors = 9
    rc, out = _watch(gh, capsys)
    assert (rc, out["outcome"]) == (0, "review")


@pytest.mark.parametrize("kind", ["error", "hang"])
def test_gives_up_after_ten_failures_in_a_row(github, capsys, kind):
    gh = github(comments=[_comment(SHA)])
    if kind == "error":
        gh.errors = 10
    else:
        gh.hang = True
    rc, out = _watch(gh, capsys)
    assert (rc, out["outcome"], out["failed checks in a row"]) == (1, "error", "10")
    assert ("502" if kind == "error" else "timed out") in out["last error"]


def test_once_reports_an_error_immediately(github, capsys):
    gh = github()
    gh.errors = 1
    rc, out = _watch(gh, capsys, once=True)
    assert (rc, out["outcome"]) == (1, "error") and gh.now == 0


def test_watching_never_changes_the_count(github, capsys, mod, tmp_path):
    state = tmp_path / ".git" / "ci-review-watch" / "pr-7.json"
    mod.save_autonomous(str(state), [OTHER, SHA])
    before = state.read_bytes()
    for _ in range(3):
        _, out = _watch(github(comments=[_comment(SHA)]), capsys, once=True)
        assert out["autonomous pushes used"] == "2 of 4"
    assert state.read_bytes() == before


# ---------------------------------------------------------------------------
# Eligibility and state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "over, autonomous, text",
    [
        ({"state": "MERGED"}, [], "merged"),
        ({"isCrossRepository": True}, [], "fork"),
        ({"labels": [{"name": "docs"}, {"name": "ready-for-ci"}]}, [], "ready-for-ci"),
        ({"baseRefName": "develop"}, [], "target main"),
        ({}, None, "unreadable"),
        ({}, ["1", "2", "3", "4"], "cap reached"),
    ],
)
def test_ineligible(mod, over, autonomous, text):
    assert text in mod.ineligible_reason(_pr(**over), "main", autonomous)


def test_eligible(mod):
    labelled = _pr(labels=[{"name": "docs"}])
    assert mod.ineligible_reason(labelled, "main", ["1", "2", "3"]) is None


def test_user_directed_lifts_only_the_cap(mod):
    full = ["1", "2", "3", "4"]
    assert mod.ineligible_reason(_pr(), "main", full, user_directed=True) is None
    frozen = _pr(labels=[{"name": "ready-for-ci"}])
    assert "ready-for-ci" in mod.ineligible_reason(frozen, "main", full, user_directed=True)


@pytest.mark.parametrize("text", ["", "not json", "[]", "{}", '{"autonomous_shas": 3}'])
def test_unreadable_count_is_not_zero(mod, tmp_path, text):
    path = tmp_path / "pr-7.json"
    assert mod.load_autonomous(str(path)) == []
    path.write_text(text)
    assert mod.load_autonomous(str(path)) is None


# ---------------------------------------------------------------------------
# ready, and the files AgentSpire reads
# ---------------------------------------------------------------------------


def _review(text="## Overall assessment\n\n\u2705 Looks good", **over):
    return _comment(SHA, cid=9, text=text, **over)


def _record(mod, gh, *args, review=None):
    """`ready` for the review that `gh` has now, or for ``review``."""
    if review is None:
        found = mod.Watcher(gh, 7, SHA).check()[2]
        review = mod.review_revision(found) if found else "none"
    return mod.ready(gh, 7, SHA, review, *args)


def _ready_file(tmp_path):
    return tmp_path / ".git" / "agentspire" / "ready-7.json"


@pytest.mark.parametrize(
    "text, verdict",
    [
        ("## Overall assessment\n\n\u2705 Looks good. One P2 finding.", "looks_good"),
        ("## Overall Assessment\n\n\u26a0\ufe0f **Needs changes** \u2014 One P1.", "needs_changes"),
        ("# Overall assessment\n\n\u26d4 **Blocker** \u2014 It looks good, but", "blocker"),
        ("# Overall assessment \u2014 \u26d4 Blocker\n\n## Executive summary", "blocker"),
        ("**Overall assessment:** \u2705 Looks good", "looks_good"),
        ("## Overall assessment\n\nProvisional: \u2705 Looks good", None),
        ("## Overall assessment", None),
        ("## Overall assessment\n\n\u2705 Looks goodish", None),
        ("## **Overall Assessment**\n\n\u2705 Looks good", "looks_good"),
        ("## _Overall assessment_\n\u26d4 Blocker", "blocker"),
        ("## Overall assessment\n\u26d4 Blocker\n```md\n## Overall assessment\n```", "blocker"),
        ("````\n```\n## Overall assessment\nLooks good\n````", None),
        ("# \u26d4 Blocker\n\n## Findings\n\n## Looks good otherwise", "blocker"),
        ("# Review\n\n## \u26d4 Blocker", None),
        ("# \u26d4 Blocker\n# \u2705 Looks good", None),
        ("Overall assessment\n---\n\n\u26d4 Blocker", "blocker"),
        ("Overall assessment\n===\n\u2705 Looks good\n\n---\n\nMore", "looks_good"),
        ("## Overall assessment\n\u26d4 Blocker\n\n    ## Overall assessment\n", "blocker"),
        ("## Overall assessment\n\n    Looks good", None),
        ("## Overall assessment\n\n~~Looks good~~ **Needs changes**", None),
        ("## Overall assessment: ~~Looks good~~ Blocker", None),
        ("## Overall assessment\n\n~Looks good~ **Blocker**", None),
        ("## Overall assessment\n\n~~Looks good\npending tests~~ **Blocker**", None),
        ("## Overall assessment\n\n✅ **~~Looks good~~** Blocker", None),
        ("## Overall assessment\n\nLooks good (~3 notes)", "looks_good"),
        ("## Overall assessment\n\n> ✅ Looks good\n\n⚠️ Needs changes", None),
        ("# ⛔ Blocker\n\n<!--\n## Overall assessment\n\nLooks good\n-->", "blocker"),
        ("## Overall assessment\n\n<!-- Looks good --> Blocker", "blocker"),
        ("# ⛔ Blocker\n\n- before:\n\n  ## Overall assessment\n\n  Looks good", None),
        ("# ⛔ Blocker\n\n`<!--` is left\n\n## Overall assessment\n\nLooks good\n-->", None),
        ("# ✅ Looks good\n\n## Overall assessment\n\nLooks good", "looks_good"),
        ("Overall *assessment*\n---\n\n\u26d4 Blocker", "blocker"),
        ("**Overall assessment**\n---\n\n\u26d4 Blocker", "blocker"),
        (
            "## Overall assessment\n\u26d4 Blocker\n```\nx\n```\n    ## Overall assessment",
            "blocker",
        ),
        ("The overall assessment is \u2705 Looks good", None),
        ("## Overall assessment\n\u2705 Looks good\n## Overall assessment\n\u26d4 Blocker", None),
    ],
)
def test_verdict_of_a_review(mod, text, verdict):
    assert mod.read_verdict(_review(text)["body"]) == verdict


def test_verdicts_are_the_words_the_reviewer_is_told_to_use(mod):
    path = _SCRIPT.parent.parent.parent / ".github" / "codex" / "prompts" / "pr_review.md"
    section = path.read_text(encoding="utf-8").split("## Assessment Criteria", 1)[1]
    section = section.split("\n## ", 1)[0]
    said = re.findall(r"^\W+(\w[\w ]+?) \u2014 ", section, re.MULTILINE)
    assert sorted(said) == sorted(mod.VERDICTS)


def test_ready_is_recorded_whole(github, mod, tmp_path):
    said = _record(mod, github(comments=[_review()]))
    value = json.loads(_ready_file(tmp_path).read_text(encoding="utf-8"))
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value.pop("at"))
    assert value == {
        "v": 1,
        "pr": 7,
        "sha": SHA,
        "base": "main",
        "verdict": "looks_good",
        "reason": "",
        "url": "https://example.test/9",
        "review": mod.review_revision(_review()),
    }
    assert "verdict: looks_good" in said
    assert [f.name for f in _ready_file(tmp_path).parent.iterdir()] == ["ready-7.json"]


@pytest.mark.parametrize("words", ["Needs changes", "Blocker"])
def test_ready_without_looks_good_needs_the_reason(github, mod, tmp_path, words):
    gh = github(comments=[_review(f"## Overall assessment\n\n{words}")])
    with pytest.raises(mod.Refused, match=f'says "{words}".*--reason-file'):
        _record(mod, gh, " \n\u200b\n")
    assert not _ready_file(tmp_path).exists()
    _record(mod, gh, "Not from\tthis PR:\x1b[31m main does it too.\r\n\n\n\nFiled.\u202e\n")
    value = json.loads(_ready_file(tmp_path).read_text(encoding="utf-8"))
    assert value["reason"] == "Not from this PR:[31m main does it too.\n\nFiled."


@pytest.mark.parametrize(
    "case, match",
    [
        ({"pr": _pr(state="MERGED"), "comments": [_review()]}, "merged"),
        ({"pr": _pr(headRefOid=OTHER), "comments": [_review()]}, "the PR head is b{40}"),
        ({"comments": []}, "posted no review"),
        ({"comments": [_comment(OTHER, text="Looks good")]}, "posted no review"),
        ({"comments": [_review(login="someone")]}, "posted no review"),
        ({"comments": [], "runs": [_run("failure")]}, "review_failed"),
        ({"pr": _pr(mergeable="CONFLICTING"), "comments": [_review()]}, "CONFLICTING"),
        ({"pr": _pr(mergeable="UNKNOWN"), "comments": [_review()]}, "UNKNOWN"),
        ({"comments": [_review("Findings")]}, "cannot be read"),
    ],
)
def test_ready_is_refused(github, mod, tmp_path, case, match):
    with pytest.raises(mod.Refused, match=match):
        _record(mod, github(**case), "It is ready.")
    assert not _ready_file(tmp_path).exists()


def test_ready_waits_for_the_newer_review_of_the_same_commit(github, mod):
    old = _review(updated="2026-12-18T10:00:00Z")
    with pytest.raises(mod.Refused, match="posted no review"):
        _record(mod, github(comments=[old], runs=[_run(None)]))


BLOCKER = "## Overall assessment\n\nBlocker"


@pytest.mark.parametrize("newer", ["another comment", "the same comment"])
def test_a_ruling_is_never_recorded_for_a_later_review(github, mod, tmp_path, newer):
    ruled_on = mod.review_revision(_review("## Overall assessment\n\nNeeds changes"))
    comments = [_review(BLOCKER)]
    if newer == "another comment":
        old = _review("## Overall assessment\n\nNeeds changes", updated="2026-12-18T10:00:00Z")
        comments = [old, _comment(SHA, cid=10, text=BLOCKER)]
    with pytest.raises(mod.Refused, match="rule on it"):
        _record(mod, github(comments=comments), "Main does it too.", review=ruled_on)
    assert not _ready_file(tmp_path).exists()


@pytest.mark.parametrize("by", ["ready", "watch"])
def test_a_record_goes_with_its_review(github, mod, tmp_path, capsys, by):
    _record(mod, github(comments=[_review()]))
    _watch(github(comments=[_review()]), capsys, once=True)
    assert _ready_file(tmp_path).exists()
    gh = github(comments=[_review(BLOCKER)])
    if by == "watch":
        _watch(gh, capsys, once=True)
    else:
        with pytest.raises(mod.Refused, match="--reason-file"):
            _record(mod, gh)
    assert not _ready_file(tmp_path).exists()


def test_a_record_goes_when_the_commit_is_being_reviewed_again(github, mod, tmp_path, capsys):
    old = _review(updated="2026-12-18T10:00:00Z")
    _record(mod, github(comments=[old], runs=[]))
    _watch(github(comments=[old], runs=[_run(None)]), capsys, once=True)
    assert not _ready_file(tmp_path).exists()


@pytest.mark.parametrize("by", ["ready", "watch"])
def test_an_older_commit_leaves_the_record_of_the_new_one(github, mod, tmp_path, capsys, by):
    _record(mod, github(comments=[_review()]))
    gh = github(comments=[_review()])
    if by == "watch":
        _watch(gh, capsys, sha=OTHER, once=True)
    else:
        with pytest.raises(mod.Refused, match="the PR head is"):
            mod.ready(gh, 7, OTHER, "9-0")
    assert _ready_file(tmp_path).exists()


@pytest.mark.parametrize("event", ["base_ref_changed", "automatic_base_change_succeeded"])
@pytest.mark.parametrize(
    "retargeted, is_refused",
    [
        ("2026-12-19T10:00:05Z", True),
        ("2026-12-19T10:06:00Z", True),
        ("2026-12-19T10:00:04Z", False),
    ],
)
def test_only_a_commit_ci_first_saw_after_a_retarget_counts(
    github, mod, tmp_path, event, retargeted, is_refused
):
    """However late its review comes: that says nothing about the base it was made against."""
    gh = github(comments=[_review(updated="2026-12-20T10:00:00Z")], runs=[_run()])
    gh.timeline.append({"event": event, "created_at": retargeted})
    if is_refused:
        with pytest.raises(mod.Refused, match="another base"):
            _record(mod, gh)
    else:
        _record(mod, gh)
    assert _ready_file(tmp_path).exists() is not is_refused


def test_a_look_that_agrees_leaves_the_record(github, mod, tmp_path):
    seen = _review(updated="2026-12-19T10:01:00Z")
    gh = github(comments=[seen, _comment(SHA, cid=10, text="## Overall assessment\n\nLooks good")])
    _record(mod, gh)
    mod.drop_superseded_ready(gh, 7, SHA)
    mod.drop_superseded_ready(gh, 7, "b" * 40)
    assert _ready_file(tmp_path).exists()


@pytest.mark.parametrize("where", ["conversation", "diff"])
def test_watch_drops_a_record_once_another_review_is_asked_for(
    github, mod, capsys, tmp_path, where
):
    gh = github(comments=[_review()])
    _record(mod, gh)
    asked = {**_comment(SHA, cid=20, login="x"), "body": "/AI-Review"}
    asked.update(created_at="2026-12-19T10:06:00Z", author_association="OWNER")
    (gh.comments if where == "conversation" else gh.diff_comments).append(asked)
    _watch(gh, capsys, once=True)
    assert not _ready_file(tmp_path).exists()


ASKED = {
    **_comment(SHA, cid=20, login="x"),
    "body": "/ai-review",
    "created_at": "2026-12-19T10:06:00Z",
    "author_association": "OWNER",
}


@pytest.mark.parametrize(
    "then",
    [
        [_review(), _comment(SHA, cid=10, text=BLOCKER, updated=LATEST)],
        [_review(), _comment(SHA, cid=10, text=BLOCKER)],  # in the same second
        [_review(), ASKED],
        [],
    ],
    ids=["newer", "same second", "asked for", "deleted"],
)
@pytest.mark.parametrize("at_read", [1, 2])
def test_ready_goes_by_what_it_read_last(github, mod, tmp_path, then, at_read):
    """What comes during the look neither leaves the old record nor writes it again."""
    gh = github(comments=[_review()])
    _record(mod, gh)
    reads = []

    def look(argv, timeout):
        if "/issues/7/comments" in argv[-1]:
            reads.append(argv)
            if len(reads) == at_read:
                gh.comments = then
        return gh(argv, timeout)

    with pytest.raises(mod.Refused):
        mod.ready(look, 7, SHA, mod.review_revision(_review()))
    assert len(reads) == 2 or not then
    assert not _ready_file(tmp_path).exists()


@pytest.mark.parametrize("by", ["watch", "ready"])
@pytest.mark.parametrize(
    "events",
    [
        [("reopened", "2026-12-19T10:20:00Z")],
        [
            ("base_ref_changed", "2026-12-19T10:20:00Z"),
            ("base_ref_changed", "2026-12-19T10:21:00Z"),
        ],
    ],
    ids=["reopened", "retargeted and back"],
)
def test_a_record_does_not_outlive_a_reopening_or_a_retarget(
    github, mod, capsys, tmp_path, by, events
):
    gh = github(comments=[_review()])
    _record(mod, gh)
    gh.timeline += [{"event": event, "created_at": when} for event, when in events]
    if by == "watch":
        _watch(gh, capsys, once=True)
    else:
        with pytest.raises(mod.Refused):
            _record(mod, gh)
    assert not _ready_file(tmp_path).exists()


def test_ready_on_a_fork_keeps_to_the_run_that_counts(github, mod, tmp_path):
    """An older run that writes last does not take the place of the newest request's."""
    current = {**_fork_comment(2), "id": 30}
    late = {**_fork_comment(1), "id": 31, "updated_at": "2026-12-19T10:09:00Z"}
    current["body"] += "\n\n## Overall assessment\n\nBlocker"
    late["body"] += "\n\n## Overall assessment\n\nLooks good"
    runs = [_fork_run(2, "success", request=101), _fork_run(1, "success", request=100)]
    comments = [_request(100), _request(101), current, late]
    gh = github(pr=FORK, runs=runs, comments=comments)
    with pytest.raises(mod.Refused, match="read it and rule on it"):
        _record(mod, gh, review=mod.review_revision(late))
    _record(mod, gh, "It is wrong.", review=mod.review_revision(current))
    value = json.loads(_ready_file(tmp_path).read_text(encoding="utf-8"))
    assert value["verdict"] == "blocker"


@pytest.mark.parametrize("state, stays", [("CONFLICTING", False), ("UNKNOWN", True)])
def test_a_conflict_ends_a_record(github, mod, tmp_path, state, stays):
    gh = github(comments=[_review()])
    _record(mod, gh)
    gh.pr = _pr(mergeable=state)
    with pytest.raises(mod.Refused, match=state):
        _record(mod, gh)
    assert _ready_file(tmp_path).exists() is stays


@pytest.mark.parametrize("broken", ["gh", "file"])
def test_a_review_is_reported_when_the_record_cannot_be_checked(
    github, mod, tmp_path, capsys, monkeypatch, broken
):
    gh = github(comments=[_review()])
    _record(mod, gh)

    def look(argv, timeout):
        is_out = broken == "gh" and "/events" in argv[-1]
        return mod.Result(1, "", "HTTP 502") if is_out else gh(argv, timeout)

    def no_lock(run, number):
        raise PermissionError("the lock")

    if broken == "file":
        monkeypatch.setattr(mod, "ready_lock", no_lock)

    assert mod.main(["watch", "--pr", "7", "--sha", SHA, "--once"], run=look) == 0
    printed = capsys.readouterr().out
    assert "outcome: review" in printed and "note: the ready file was not checked" in printed
    assert _ready_file(tmp_path).exists()


def test_after_a_retarget_a_run_has_to_name_the_pr(github, mod):
    gh = github(comments=[_review()], runs=[_run(prs=())])
    gh.timeline.append({"event": "base_ref_changed", "created_at": "2026-12-19T09:00:00Z"})
    with pytest.raises(mod.Refused, match="another base"):
        _record(mod, gh)


def test_a_record_written_during_the_look_is_the_one_compared(github, mod, tmp_path):
    """The lock is held from the look to the removal, so a writer waits for both."""
    import fcntl

    _record(mod, github(comments=[_review()]))
    gh = github(comments=[_review(BLOCKER)])
    held = []

    def look(argv, timeout):
        lock = tmp_path / ".git" / "ci-review-watch" / "ready-7.lock"
        if argv[0] == "gh":
            with open(lock, "w") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held.append(False)
                except OSError:
                    held.append(True)
        return gh(argv, timeout)

    mod.drop_superseded_ready(look, 7, SHA)
    assert held and all(held)
    assert not _ready_file(tmp_path).exists()


def test_a_reopened_pr_does_not_hide_that_ci_saw_the_commit_before_the_retarget(github, mod):
    runs = [_run(), _run(run_id=2, created="2026-12-19T10:30:00Z")]
    gh = github(comments=[_review(updated="2026-12-19T10:40:00Z", first=True)], runs=runs)
    gh.timeline.append({"event": "base_ref_changed", "created_at": "2026-12-19T10:20:00Z"})
    with pytest.raises(mod.Refused, match="another base"):
        _record(mod, gh)


@pytest.mark.parametrize("where", ["conversation", "diff"])
@pytest.mark.parametrize(
    "who, words, created, is_refused",
    [
        ("OWNER", "/ai-review", "2026-12-19T10:06:00Z", True),
        ("MEMBER", "/AI-Review please", "2026-12-19T10:06:00Z", True),
        ("NONE", "/ai-review", "2026-12-19T10:06:00Z", False),
        ("OWNER", "see /ai-review", "2026-12-19T10:06:00Z", False),
        ("OWNER", "/ai-review", "2026-12-19T10:05:00Z", True),  # the same second
        ("OWNER", "/ai-review", "2026-12-19T10:04:00Z", False),
    ],
)
def test_ready_waits_for_a_review_asked_for_since(
    github, mod, tmp_path, where, who, words, created, is_refused
):
    asked = {**_comment(SHA, cid=20, login="x"), "body": words, "created_at": created}
    asked["author_association"] = who
    _record(mod, github(comments=[_review()]))
    gh = github(comments=[_review()])
    if where == "diff":
        gh.diff_comments = [asked]
    else:
        gh.comments.append(asked)
    if is_refused:
        with pytest.raises(mod.Refused, match="asked for since"):
            _record(mod, gh)
    else:
        _record(mod, gh)
    assert _ready_file(tmp_path).exists() is not is_refused


def test_a_review_saved_twice_is_never_half_there(github, mod, capsys, monkeypatch):
    gh = github(comments=[_review()])
    _, out = _watch(gh, capsys, once=True)
    path = pathlib.Path(out["review file"])
    whole, seen = path.read_text(encoding="utf-8"), []
    replace = mod.os.replace

    def look_first(source, target):
        seen.append(path.read_text(encoding="utf-8"))
        replace(source, target)

    monkeypatch.setattr(mod.os, "replace", look_first)
    _watch(gh, capsys, once=True)
    assert seen == [whole] and path.read_text(encoding="utf-8") == whole


def test_a_slower_watch_does_not_overwrite_what_another_printed(github, mod, capsys):
    _, newer = _watch(github(comments=[_review(BLOCKER)]), capsys, once=True)
    _, older = _watch(github(comments=[_review()]), capsys, once=True)
    assert newer["review file"] != older["review file"]
    assert "Blocker" in pathlib.Path(newer["review file"]).read_text(encoding="utf-8")


def test_watch_prints_what_ready_asks_for(github, mod, capsys):
    gh = github(comments=[_review()])
    _, out = _watch(gh, capsys, once=True)
    assert mod.main(["ready", "--pr", "7", "--sha", SHA, "--review", out["review id"]], run=gh) == 0


def test_ready_for_a_contributors_pr(github, mod, tmp_path):
    review = dict(_fork_comment(1))
    review["body"] += "\n## Overall assessment\n\nLooks good"
    gh = github(pr=FORK, runs=[_fork_run(1, "success")], comments=[_request(), review])
    _record(mod, gh)
    assert json.loads(_ready_file(tmp_path).read_text(encoding="utf-8"))["sha"] == SHA


def test_a_reason_is_never_cut(github, mod, tmp_path):
    gh = github(comments=[_review()])
    with pytest.raises(mod.Refused, match="1201 characters"):
        _record(mod, gh, "x" * 1201)
    _record(mod, gh, "x" * 1200)


def test_cli_ready(github, mod, tmp_path, capsys):
    gh = github(comments=[_review("## Overall assessment\n\nBlocker")])
    review = mod.review_revision(_review("## Overall assessment\n\nBlocker"))
    argv = ["ready", "--pr", "7", "--sha", SHA, "--review", review]
    assert mod.main(argv, run=gh) == 1
    assert "not recorded: the review says" in capsys.readouterr().err
    assert mod.main([*argv, "--reason-file", str(tmp_path / "none")], run=gh) == 1
    reason = tmp_path / "reason.txt"
    reason.write_text("Main does the same.", encoding="utf-8")
    assert mod.main([*argv, "--reason-file", str(reason)], run=gh) == 0
    assert "verdict: blocker" in capsys.readouterr().out


def _watching_file(tmp_path, pid):
    return tmp_path / ".git" / "agentspire" / f"watching-7-{pid}.json"


def test_watching_is_said_while_it_lasts(github, mod, tmp_path):
    path = _watching_file(tmp_path, mod.os.getpid())
    gh = github()
    with mod.said_to_agentspire(gh, 7):
        value = json.loads(path.read_text(encoding="utf-8"))
        assert value["pid"] == mod.os.getpid() and value["v"] == 1 and value["pr"] == 7
        begun = mod.time.strptime("2026-12-26 18:40:28", "%Y-%m-%d %H:%M:%S")
        assert value["started"] == int(mod.time.mktime(begun))
    assert not path.exists()
    with pytest.raises(KeyboardInterrupt):
        with mod.said_to_agentspire(gh, 7):
            raise KeyboardInterrupt
    assert not path.exists()


def test_two_watches_each_have_their_own_file(github, mod, tmp_path, monkeypatch):
    first, second = _watching_file(tmp_path, 101), _watching_file(tmp_path, 102)
    monkeypatch.setattr(mod.os, "kill", lambda pid, signal: None)
    monkeypatch.setattr(mod.os, "getpid", lambda: 101)
    a = mod.said_to_agentspire(github(), 7)
    a.__enter__()
    monkeypatch.setattr(mod.os, "getpid", lambda: 102)
    b = mod.said_to_agentspire(github(), 7)
    b.__enter__()
    assert first.exists() and second.exists()
    b.__exit__(None, None, None)
    assert first.exists() and not second.exists()
    a.__exit__(None, None, None)
    assert not first.exists()


@pytest.mark.parametrize(
    "state, stays", [("gone", False), ("used again", False), ("no answer", True)]
)
def test_what_a_killed_watch_left_is_removed(github, mod, tmp_path, monkeypatch, state, stays):
    left = _watching_file(tmp_path, 101)
    left.parent.mkdir(parents=True)
    left.write_text('{"v": 1, "pr": 7, "pid": 101, "started": 5}', encoding="utf-8")
    other = left.with_name("watching-77-101.json")
    other.write_text("{}", encoding="utf-8")
    gh = github()

    def kill(pid, signal):
        assert (pid, signal) == (101, 0)
        if state == "gone":
            raise ProcessLookupError

    def run(argv, timeout):
        if state == "no answer" and argv[-1] == "101":
            raise mod.CommandError("timed out")
        return gh(argv, timeout)

    monkeypatch.setattr(mod.os, "kill", kill)
    with mod.said_to_agentspire(run, 7):
        assert left.exists() is stays and other.exists()


@pytest.mark.parametrize("broken", ["ps", "folder"])
def test_a_watch_goes_on_when_it_cannot_be_said(github, mod, tmp_path, capsys, broken):
    gh = github(comments=[_review()])
    if broken == "ps":
        gh.started = "no such process"
    else:
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "agentspire").write_text("a file", encoding="utf-8")
    assert mod.main(["watch", "--pr", "7", "--sha", SHA], run=gh) == 0
    assert "outcome: review" in capsys.readouterr().out


def test_the_real_start_of_this_process(mod):
    if mod.sys.platform == "win32":
        pytest.skip("no ps")
    began = mod.process_start(mod.run_command, mod.os.getpid())
    assert 0 <= mod.time.time() - began < 24 * 3600


# ---------------------------------------------------------------------------
# push
# ---------------------------------------------------------------------------


class Repo:
    """A clone on a PR branch with one pushed commit, and a bare ``origin``."""

    def __init__(self, mod, root):
        self.mod = mod
        self.origin = root / "origin.git"
        self.dir = root / "work"
        self.extra = {}
        self.argvs = []
        self.before_push = None
        self.fail_push = None
        self.repo = "example.test/owner/repo"
        self.url = self.push_urls = "https://example.test/owner/repo.git"
        self._sh("git", "init", "-q", "--bare", "-b", "main", str(self.origin), cwd=root)
        self._sh("git", "clone", "-q", str(self.origin), str(self.dir), cwd=root)
        self.git("checkout", "-q", "-b", "main")
        (self.dir / ".gitignore").write_text(".claude/reviews/\n")
        self.commit("a.txt", "one\n")
        self.git("push", "-q", "origin", "main")
        self.git("checkout", "-q", "-b", BRANCH)
        self.pushed = self.commit("a.txt", "two\n")
        self.git("push", "-q", "origin", BRANCH)

    def _sh(self, *argv, cwd=None):
        ident = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
        argv = [argv[0], *ident, "-c", "commit.gpgsign=false", *argv[1:]]
        proc = subprocess.run(argv, cwd=cwd or self.dir, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.strip()

    def git(self, *args, cwd=None):
        return self._sh("git", *args, cwd=cwd)

    def commit(self, name, text):
        (self.dir / name).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", f"change {name}")
        return self.git("rev-parse", "HEAD")

    def review(self, sha=None, cwd=None):
        folder = (cwd or self.dir) / ".claude" / "reviews"
        folder.mkdir(parents=True, exist_ok=True)
        sha = sha or self.git("rev-parse", "HEAD", cwd=cwd)
        (folder / "review-state.json").write_text(json.dumps({"last_reviewed_commit": sha}))

    def remote(self, branch=BRANCH):
        return self.git("rev-parse", f"refs/heads/{branch}", cwd=self.origin)

    @property
    def state(self):
        return self.dir / ".git" / "ci-review-watch" / "pr-7.json"

    def count(self):
        return self.mod.load_autonomous(str(self.state))

    def runner(self, cwd=None):
        def run(argv, timeout):
            if argv[0] == "gh":
                if argv[1] == "pr":
                    data = _pr(headRefOid=self.remote(), **self.extra)
                else:
                    data = {"default_branch": "main", "html_url": f"https://{self.repo}"}
                return self.mod.Result(0, json.dumps(data), "")
            self.argvs.append(argv)
            # The bare repository stands in for the address of the PR's repository.
            argv = [a.replace(self.url, str(self.origin)) for a in argv]
            if "push" in argv:
                if self.before_push:
                    self.before_push()
                if self.fail_push:
                    return self.fail_push(argv)
            if argv[:3] == ["git", "remote", "get-url"]:
                assert "--push" in argv
                return self.mod.Result(0, self.push_urls + "\n", "")
            proc = subprocess.run(argv, cwd=cwd or self.dir, capture_output=True, text=True)
            out = proc.stdout
            if argv[1:] == ["rev-parse", "--git-common-dir"]:
                out = str((cwd or self.dir) / out.strip())
            return self.mod.Result(proc.returncode, out, proc.stderr)

        return run

    def push(self, expect=None, cwd=None, **flags):
        return self.mod.push(self.runner(cwd), 7, expect or self.pushed, **flags)


@pytest.fixture
def repo(mod, tmp_path):
    return Repo(mod, tmp_path)


def _ready(repo):
    """A reviewed fix commit on top of the pushed head."""
    head = repo.commit("a.txt", "three\n")
    repo.review()
    return head


def _assert_refused(repo, match, **kw):
    remote, count = repo.remote(), repo.count()
    with pytest.raises(repo.mod.Refused, match=match):
        repo.push(**kw)
    assert repo.remote() == remote
    assert repo.count() == count


def test_push_updates_the_branch_and_the_count(repo):
    head = _ready(repo)
    assert f"pushed: {head}" in repo.push()
    assert repo.remote() == head
    assert repo.count() == [head]


def test_four_pushes_then_refused(repo):
    expect = repo.pushed
    for i in range(4):
        head = repo.commit("a.txt", f"fix {i}\n")
        repo.review()
        repo.push(expect)
        expect = head
    repo.commit("a.txt", "fifth\n")
    repo.review()
    _assert_refused(repo, "cap reached", expect=expect)


def test_user_directed_push_restarts_the_count(repo):
    repo.mod.save_autonomous(str(repo.state), ["1", "2", "3", "4"])
    head = _ready(repo)
    repo.push(user_directed=True)
    assert repo.remote() == head
    assert repo.count() == []


def test_refuses_a_frozen_pr_even_when_user_directed(repo):
    _ready(repo)
    repo.extra = {"labels": [{"name": "ready-for-ci"}]}
    _assert_refused(repo, "ready-for-ci", user_directed=True)


def test_label_added_during_the_checks_is_noticed(repo, monkeypatch):
    _ready(repo)

    def scan(*_args):
        repo.extra = {"labels": [{"name": "ready-for-ci"}]}
        return []

    monkeypatch.setattr(repo.mod, "scan_for_secrets", scan)
    _assert_refused(repo, "ready-for-ci")


def test_refuses_unreadable_count(repo):
    _ready(repo)
    repo.state.parent.mkdir()
    repo.state.write_text("garbage")
    _assert_refused(repo, "unreadable")


def test_refuses_when_the_pr_head_is_not_the_reviewed_one(repo):
    _ready(repo)
    _assert_refused(repo, "the PR head is", expect=OTHER)


def test_refuses_another_branch_and_detached_head(repo):
    _ready(repo)
    repo.git("checkout", "-q", "-b", "elsewhere")
    _assert_refused(repo, "current branch is elsewhere")
    repo.git("checkout", "-q", "--detach")
    _assert_refused(repo, "current branch is detached")


@pytest.mark.parametrize("name", ["a.txt", "new.txt"], ids=["modified", "untracked"])
def test_refuses_a_dirty_tree(repo, name):
    _ready(repo)
    (repo.dir / name).write_text("someone is editing\n")
    _assert_refused(repo, "uncommitted or untracked")


def test_refuses_when_there_is_nothing_to_push(repo):
    repo.review()
    _assert_refused(repo, "nothing to push")


def test_refuses_a_commit_local_review_has_not_seen(repo):
    _ready(repo)
    head = repo.commit("a.txt", "after the review\n")
    _assert_refused(repo, "local review has not seen")
    repo.push(unreviewed_confirmed=True)
    assert repo.remote() == head


def _rebase_onto_new_main(repo):
    repo.git("checkout", "-q", "main")
    repo.commit("b.txt", "from main\n")
    repo.git("push", "-q", "origin", "main")
    repo.git("checkout", "-q", BRANCH)
    repo.git("rebase", "-q", "origin/main")
    repo.review()
    return repo.git("rev-parse", "HEAD")


def test_rebased_branch_needs_the_flag(repo):
    head = _rebase_onto_new_main(repo)
    _assert_refused(repo, "does not contain the PR's current head")
    repo.push(rebased=True)
    assert repo.remote() == head


def test_rebased_branch_must_be_on_the_default_branch(repo):
    _rebase_onto_new_main(repo)
    repo.git("reset", "-q", "--hard", "origin/main~1")
    repo.commit("a.txt", "old base\n")
    repo.review()
    _assert_refused(repo, "not based on origin/main", rebased=True)


def test_push_by_someone_else_is_not_overwritten(repo, tmp_path):
    _ready(repo)
    other = tmp_path / "other"
    repo.git("clone", "-q", "-b", BRANCH, str(repo.origin), str(other), cwd=tmp_path)
    (other / "c.txt").write_text("theirs\n")
    repo.git("add", "-A", cwd=other)
    repo.git("commit", "-q", "-m", "theirs", cwd=other)
    theirs = repo.git("rev-parse", "HEAD", cwd=other)
    repo.before_push = lambda: repo.git("push", "-q", "origin", BRANCH, cwd=other)
    with pytest.raises(repo.mod.Refused, match="rejected"):
        repo.push()
    assert repo.remote() == theirs


@pytest.mark.parametrize("user_directed", [False, True])
def test_failed_push_never_lowers_the_count(repo, user_directed):
    """The failure may be reported for a push that landed."""
    repo.mod.save_autonomous(str(repo.state), ["1"])
    head = _ready(repo)
    status = f"!\tabc:refs/heads/{BRANCH}\t[remote rejected] (hook declined)\nDone\n"
    repo.fail_push = lambda argv: repo.mod.Result(1, status, "")
    for _ in range(2):  # trying the same commit again does not count twice
        with pytest.raises(repo.mod.Refused, match="hook declined"):
            repo.push(user_directed=user_directed)
        assert repo.count() == (["1"] if user_directed else ["1", head])
    assert repo.remote() == repo.pushed
    repo.fail_push = None
    repo.push(user_directed=user_directed)
    assert repo.count() == ([] if user_directed else ["1", head])


def test_push_that_timed_out_after_landing_counts(repo):
    head = _ready(repo)

    def lands_then_times_out(argv):
        subprocess.run(argv, cwd=repo.dir, check=True, capture_output=True)
        raise repo.mod.CommandError("timed out")

    repo.fail_push = lands_then_times_out
    assert f"pushed: {head}" in repo.push()
    assert repo.count() == [head]


def test_dying_during_a_user_directed_push_does_not_clear_the_count(repo):
    repo.mod.save_autonomous(str(repo.state), ["1", "2", "3", "4"])
    _ready(repo)

    def killed(argv):
        raise KeyboardInterrupt

    repo.fail_push = killed
    with pytest.raises(KeyboardInterrupt):
        repo.push(user_directed=True)
    assert repo.count() == ["1", "2", "3", "4"]


def test_only_one_push_per_pr_at_a_time(repo):
    _ready(repo)
    with repo.mod.push_lock(str(repo.state)):
        _assert_refused(repo, "another push")
    repo.push()


@pytest.mark.parametrize(
    "urls",
    [
        "https://example.test/owner/other.git",
        "https://mirror.test/owner/repo.git",
        "https://mirror.test/example.test/owner/repo.git",
        "https://mirror.test?@example.test/owner/repo.git",
        "https://mirror.test#@example.test/owner/repo.git",
        "https://example.test:8443/owner/repo.git",
        "mirror.test:x@example.test:owner/repo.git",
        "http://example.test/owner/repo.git",
        "https://user:hunter2@example.test/owner/repo.git",
        "https://hunter2@example.test/owner/repo.git",
        "https://example.test/owner/repo.git\nhttps://example.test/owner/copy.git",
    ],
)
def test_origin_must_push_to_the_pr_repository_and_only_there(repo, urls):
    _ready(repo)
    repo.push_urls = urls
    with pytest.raises(repo.mod.Refused, match="origin must push to") as exc:
        repo.push()
    assert "hunter2" not in str(exc.value)
    assert repo.remote() == repo.pushed and repo.count() == []


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/Owner/repo.git",
        "https://github.com/owner/repo",
        "git@github.com:owner/repo.git",
        "ssh://git@github.com/owner/repo.git/",
        "ssh://git@github.com:22/owner/repo.git",
    ],
)
def test_accepted_forms_of_the_origin_url(mod, url):
    repo = {"html_url": "https://github.com/owner/repo"}
    destination = mod.Destination(lambda *a: mod.Result(0, url + "\n", ""), repo)
    assert destination.config[1].startswith(f"url.{url}.insteadOf=")


@pytest.fixture
def elsewhere(repo, tmp_path):
    """Another repository whose PR branch is at the same commit, so a lease would match."""
    path = tmp_path / "elsewhere.git"
    repo.git("clone", "-q", "--bare", str(repo.origin), str(path), cwd=tmp_path)
    return path


@pytest.mark.parametrize("rule", ["insteadOf", "pushInsteadOf"])
def test_git_url_rules_cannot_redirect_the_push(repo, elsewhere, rule):
    head = _ready(repo)
    for prefix in (str(repo.origin), "ci-review-"):
        repo.git("config", "--add", f"url.{elsewhere}.{rule}", prefix)
    repo.push()
    assert repo.remote() == head
    assert repo.git("rev-parse", BRANCH, cwd=elsewhere) == repo.pushed


def test_the_pinned_name_cannot_be_known_in_advance(repo):
    """A rule for exactly that name would win over the script's own."""
    data = {"html_url": f"https://{repo.repo}"}
    names = {repo.mod.Destination(repo.runner(), data).name for _ in range(2)}
    assert len(names) == 2


def test_nothing_but_the_branch_is_pushed(repo):
    _ready(repo)
    repo.git("tag", "-a", "v1", "-m", "v1")
    repo.git("config", "push.followTags", "true")
    repo.git("config", "push.recurseSubmodules", "on-demand")
    before = set(repo.git("for-each-ref", "--format=%(refname)", cwd=repo.origin).split())
    repo.push()
    after = set(repo.git("for-each-ref", "--format=%(refname)", cwd=repo.origin).split())
    assert after == before


def test_changing_origin_during_the_push_cannot_redirect_it(repo, elsewhere):
    head = _ready(repo)
    repo.before_push = lambda: repo.git("remote", "set-url", "origin", str(elsewhere))
    repo.push()
    assert repo.remote() == head
    assert repo.git("rev-parse", BRANCH, cwd=elsewhere) == repo.pushed


# Assembled at runtime so this file does not trip the scan it tests.
_FAKE_SECRET = "AKIA" + "ABCDEFGH" + "12345678"


def test_secret_added_and_removed_is_still_found(repo):
    repo.commit("conf.txt", _FAKE_SECRET + "\n")
    head = repo.commit("conf.txt", "clean\n")
    repo.review()
    with pytest.raises(repo.mod.Refused, match="conf.txt") as exc:
        repo.push()
    assert _FAKE_SECRET not in str(exc.value)
    assert repo.remote() == repo.pushed
    _assert_refused(repo, "conf.txt", secrets_confirmed=OTHER)  # confirmed for another commit
    repo.push(secrets_confirmed=head)
    assert repo.remote() == head


def test_secret_in_a_binary_file_is_found(repo):
    repo.commit("data.bin", "\0\1" + _FAKE_SECRET)
    repo.review()
    _assert_refused(repo, "data.bin")


def test_secret_in_a_commit_message_is_found(repo):
    repo.git("commit", "-q", "--allow-empty", "-m", f"use {_FAKE_SECRET}")
    repo.review()
    _assert_refused(repo, "a commit message")


def test_credential_in_a_file_name_is_not_shown(repo):
    repo.commit(_FAKE_SECRET + ".pem", "x\n")
    repo.review()
    with pytest.raises(repo.mod.Refused, match="looks like a credential") as exc:
        repo.push()
    assert _FAKE_SECRET not in str(exc.value)


def test_credential_only_in_a_file_name_is_found(repo):
    repo.commit(f"note-{_FAKE_SECRET}.txt", "harmless\n")
    repo.review()
    _assert_refused(repo, "looks like a credential")


def test_sensitive_file_name_is_found(repo):
    repo.commit("server.PEM", "x\n")
    repo.review()
    _assert_refused(repo, "server.PEM")


def _merge_main(repo, resolution):
    repo.git("checkout", "-q", "main")
    repo.commit("from_main.txt", "pass" + "word = 1\n")
    repo.git("push", "-q", "origin", "main")
    repo.git("checkout", "-q", BRANCH)
    repo.git("merge", "-q", "--no-commit", "--no-ff", "main")
    if resolution:
        (repo.dir / "a.txt").write_text(resolution)
    repo.git("add", "-A")
    repo.git("commit", "-q", "-m", "merge")
    repo.review()


def test_secret_introduced_by_a_merge_commit_is_found(repo):
    _merge_main(repo, _FAKE_SECRET + "\n")
    _assert_refused(repo, r"unpushed commits up to \w+: 'a\.txt'$")


def test_merge_of_several_branches_is_refused(repo):
    """git cannot show what such a merge introduced."""
    start = repo.git("rev-parse", "HEAD").strip()
    for name in ("one", "two"):
        repo.git("checkout", "-q", "-b", name, start)
        repo.commit(f"{name}.txt", "x")
    repo.git("checkout", "-q", BRANCH)
    repo.commit("own.txt", "x")
    repo.git("merge", "-q", "--no-commit", "one", "two")
    repo.commit("merged.txt", _FAKE_SECRET)
    assert len(repo.git("log", "-1", "--format=%P").split()) == 3
    repo.review()
    _assert_refused(repo, "a merge of three or more commits")


def test_merged_default_branch_content_is_not_reported(repo):
    _merge_main(repo, None)
    repo.push()
    assert repo.remote() == repo.git("rev-parse", "HEAD")


def test_the_scan_covers_the_commit_that_is_pushed(repo, monkeypatch):
    """Another process moves HEAD after the checks started."""
    repo.commit("conf.txt", _FAKE_SECRET + "\n")
    repo.review()
    scan = repo.mod.scan_for_secrets

    def move_head_then_scan(*args):
        repo.git("reset", "-q", "--hard", repo.pushed)
        return scan(*args)

    monkeypatch.setattr(repo.mod, "scan_for_secrets", move_head_then_scan)
    _assert_refused(repo, "conf.txt")


def test_the_scan_skips_only_what_the_destination_has(repo):
    """``origin/main`` claims a commit that the PR's repository does not have."""
    repo.commit("conf.txt", _FAKE_SECRET + "\n")
    repo.git("update-ref", "refs/remotes/origin/main", "HEAD")
    repo.commit("a.txt", "three\n")
    repo.review()
    _assert_refused(repo, "conf.txt")


def test_git_error_in_the_secret_scan_is_not_a_clean_result(repo):
    with pytest.raises(repo.mod.CommandError):
        repo.mod.scan_for_secrets(repo.runner(), "HEAD", ["no-such-ref"])


def test_count_is_shared_between_worktrees(repo, tmp_path):
    first = _ready(repo)
    repo.push()
    repo.git("checkout", "-q", "main")
    second_tree = tmp_path / "second"
    repo.git("worktree", "add", "-q", str(second_tree), BRANCH)
    (second_tree / "a.txt").write_text("four\n")
    repo.git("commit", "-q", "-am", "more", cwd=second_tree)
    repo.review(cwd=second_tree)
    second = repo.git("rev-parse", "HEAD", cwd=second_tree)
    repo.push(first, cwd=second_tree)
    repo.git("worktree", "remove", "--force", str(second_tree))
    assert repo.count() == [first, second]


def test_push_names_the_remote_commit_and_lease(repo):
    head = _ready(repo)
    repo.push()
    (argv,) = [a for a in repo.argvs if "push" in a]
    ref = f"refs/heads/{BRANCH}"
    name = argv[-2]
    assert re.fullmatch(r"ci-review-[0-9a-f]{16}:pr", name)
    assert argv == [
        *["git", "-c", f"url.{repo.url}.insteadOf={name}"],
        *["-c", f"url.{repo.url}.pushInsteadOf={name}", "push"],
        *["--porcelain", "--no-follow-tags", "--recurse-submodules=no"],
        *[f"--force-with-lease={ref}:{repo.pushed}", name, f"{head}:{ref}"],
    ]


# ---------------------------------------------------------------------------
# CLI and parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["watch", "--pr", "$(id)"],
        ["watch", "--pr", "7", "--sha", "abc123"],
        ["push", "--pr", "7"],
        ["push", "--pr", "7", "--expect-remote", "HEAD"],
    ],
)
def test_cli_rejects_malformed_values(mod, argv):
    with pytest.raises(SystemExit) as exc:
        mod.main(argv, run=lambda *a: pytest.fail("nothing may run"))
    assert exc.value.code == 2


def test_cli_push_reports_a_refusal(repo, capsys):
    rc = repo.mod.main(["push", "--pr", "7", "--expect-remote", OTHER], run=repo.runner())
    assert rc == 1
    assert capsys.readouterr().err.startswith("not pushed: the PR head is")


def test_real_rejection_is_recognized(repo):
    _ready(repo)
    hook = repo.origin / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    with pytest.raises(repo.mod.Refused, match="rejected"):
        repo.push()


@pytest.mark.parametrize("stderr", [None, "a hook printed [rejected]\nthe remote end hung up"])
def test_old_tip_after_a_lost_connection_is_not_proof_of_failure(repo, stderr):
    head = _ready(repo)

    def cut_off(argv):
        if stderr is None:
            raise repo.mod.CommandError("timed out")
        return repo.mod.Result(128, "", stderr)

    repo.fail_push = cut_off
    with pytest.raises(repo.mod.PushUnknown):
        repo.push()
    assert repo.remote() == repo.pushed and repo.count() == [head]


def test_cli_says_when_the_result_of_a_push_is_unknown(repo, capsys):
    _ready(repo)

    def connection_lost(argv):
        repo.origin.rename(repo.origin.with_name("gone.git"))
        return repo.mod.Result(1, "", "network")

    repo.fail_push = connection_lost
    rc = repo.mod.main(["push", "--pr", "7", "--expect-remote", repo.pushed], run=repo.runner())
    assert rc == 1
    assert capsys.readouterr().err.startswith("push result unknown:")


def test_run_command_times_out(mod):
    with pytest.raises(mod.CommandError, match="timed out"):
        mod.run_command(["sleep", "5"], timeout=1)


def test_messages_leave_out_logins(mod):
    for url in ("https://user:hunter2@example.test/r", "https://hunter2@example.test/r"):
        with pytest.raises(mod.CommandError, match="://example.test/r") as exc:
            mod._out(lambda *a: mod.Result(128, "", f"fatal: unable to access '{url}'"), ["git"])
        assert "hunter2" not in str(exc.value)


def test_messages_leave_out_option_values(mod):
    assert mod._name(["git", "-c", "url.x.insteadOf=y", "-c", "a=b", "push", "n"]) == "`git push n`"


def test_secret_patterns_match_the_canonical_copy(mod):
    text = (_SCRIPT.parent.parent / "commands" / "pre-merge-check.md").read_text(encoding="utf-8")
    section = text.split("#### 2.6", 1)[1]
    content = re.search(r'^-G "(.+)"$', section, re.MULTILINE).group(1)
    names = re.search(r'^grep -iE "(.+)"$', section, re.MULTILINE).group(1)
    assert mod.SECRET_CONTENT_PATTERN == content
    assert mod.SECRET_FILENAME_PATTERN == names


def test_the_workflow_writes_the_header_the_watcher_reads(mod):
    """Build the comment from the workflow's own templates, for a first review and a rerun."""
    path = _SCRIPT.parent.parent.parent / ".github" / "workflows" / "ai_pr_review.yml"
    text = path.read_text(encoding="utf-8")

    def template(pattern):
        raw = re.search(pattern, text).group(1)
        raw = raw.replace("${process.env.HEAD_SHA}", SHA).replace("${topLine}", "{rerun}")
        return raw.replace("\\n", "\n").replace("\\`", "`")

    header = template(r"const header = `(.*)`;")
    rerun = template(r"\? `(\U0001f501.*)`\n")
    hidden = template(r"const headMarker = `(.*)`;")
    attempt = "<!-- ai-pr-review:attempt:1 -->"
    markers = "${isRerun ? rerunMarker : marker}\\n${headMarker}\\n${attemptMarker}"
    assert f"const body = `{markers}\\n\\n${{header}}${{msg}}`" in text
    for marker, line in (("auto", ""), ("rerun:1", rerun)):
        visible = header.replace("{rerun}", line)
        assert f"**Head SHA:** `{SHA}`" in visible
        body = f"<!-- ai-pr-review:codex:{marker} -->\n{hidden}\n{attempt}\n\n{visible}Findings"
        comment = dict(_comment(SHA), body=body)
        assert mod.find_review([comment], SHA) is comment
