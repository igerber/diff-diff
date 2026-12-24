"""Tests for .claude/scripts/contrib_pr.py: what the maintainer learns about a contributor's PR.

Real git with local repositories: ``base.git`` is this project, ``fork.git`` the contributor's copy.
Only the ``gh`` calls are canned. Skipped when the script is absent (installed distribution, or CI's
copy of ``tests/`` alone).
"""

import importlib.util
import json
import pathlib
import shlex
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _on_it_cases import connection, links  # noqa: E402
from _on_it_cases import pr as linked_pr

_SCRIPT = pathlib.Path(__file__).resolve().parent.parent / ".claude" / "scripts" / "contrib_pr.py"
pytestmark = pytest.mark.skipif(not _SCRIPT.exists(), reason="contrib_pr.py not found")

BASE, FORK = "igerber/diff-diff", "helper/diff-diff"
BASE_URL, FORK_URL = f"https://github.com/{BASE}.git", f"https://github.com/{FORK}.git"
BRANCH = "fix/thing"
CREATED = "2026-12-20T00:00:00Z"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("contrib_pr", _SCRIPT)
    m = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


class World:
    """The project, a fork with an open PR, and the maintainer's clone on ``main``."""

    def __init__(self, mod, root):
        self.mod = mod
        self.base, self.fork = root / "base.git", root / "fork.git"
        self.theirs, self.ours = root / "theirs", root / "ours"
        self.over, self.runs, self.issues, self.closes = {}, [], {}, []
        self.earlier, self.twins, self.elsewhere, self.closed = [], [], [], []
        self.moved = False
        self.argvs = []
        self.sh("init", "-q", "--bare", "-b", "main", str(self.base), cwd=root)
        self.sh("clone", "-q", str(self.base), str(self.ours), cwd=root)
        self.sh("checkout", "-q", "-b", "main", cwd=self.ours)
        self.commit(self.ours, {"src/a.py": "one\n", ".gitignore": ".claude/reviews/\n"}, "start")
        self.sh("push", "-q", "origin", "main", cwd=self.ours)
        self.sh("clone", "-q", "--bare", str(self.base), str(self.fork), cwd=root)
        self.sh("clone", "-q", str(self.fork), str(self.theirs), cwd=root)
        self.sh("checkout", "-q", "-b", BRANCH, cwd=self.theirs)
        self.first = self.contribute({"src/a.py": "two\n"}, "their fix")

    def sh(self, *args, cwd):
        ident = [
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.test",
            "-c",
            "commit.gpgsign=false",
        ]
        done = subprocess.run(["git", *ident, *args], cwd=cwd, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def commit(self, folder, files, message):
        for name, text in files.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
        self.sh("add", "-A", "-f", cwd=folder)
        self.sh("commit", "-q", "-m", message, cwd=folder)
        return self.sh("rev-parse", "HEAD", cwd=folder)

    def publish(self):
        """The contributor's branch as it is now becomes the PR's head."""
        self.sh("push", "-q", "-f", "origin", BRANCH, cwd=self.theirs)
        self.sh("push", "-q", "-f", str(self.base), "HEAD:refs/pull/7/head", cwd=self.theirs)
        return self.sh("rev-parse", "HEAD", cwd=self.theirs)

    def contribute(self, files, message="more"):
        self.commit(self.theirs, files, message)
        return self.publish()

    def rewrite(self, files):
        """The contributor drops the commits so far and force-pushes another one."""
        self.sh("reset", "-q", "--hard", "origin/main", cwd=self.theirs)
        return self.contribute(files, "another fix")

    def fork_head(self):
        return self.sh("rev-parse", f"refs/heads/{BRANCH}", cwd=self.fork)

    def pull(self):
        head = self.sh("rev-parse", "refs/pull/7/head", cwd=self.base)
        data = {
            "number": 7,
            "state": "open",
            "merged_at": None,
            "title": "Fix `thing`",
            "body": "",
            "created_at": CREATED,
            "user": {"login": "helper"},
            "labels": [],
            "mergeable": True,
            "maintainer_can_modify": True,
            "base": {"ref": "main"},
            "head": {"ref": BRANCH, "sha": head, "repo": {"full_name": FORK}},
        }
        data.update(self.over)
        return data

    def _gh(self, argv):
        ok = lambda data: self.mod_result(0, json.dumps(data), "")  # noqa: E731
        if argv[1:3] == ["pr", "view"]:
            url = "https://github.com/{}/issues/{}"
            items = [(BASE, n) for n in self.closes] + [("other/repo", n) for n in self.elsewhere]
            links = [{"number": n, "url": url.format(repo, n)} for repo, n in items]
            return ok({"closingIssuesReferences": links})
        if argv[1:3] == ["pr", "list"]:
            return ok([{"number": n} for n in [7, *self.earlier]])
        assert argv[1] == "api" and len(argv) == 3, argv
        path = argv[2]
        if path == "repos/{owner}/{repo}":
            url = f"https://github.com/{BASE}"
            return ok({"full_name": BASE, "default_branch": "main", "html_url": url})
        if path == "repos/{owner}/{repo}/pulls/7":
            return ok(self.pull())
        if "/pulls?" in path:
            assert path.endswith("&head=helper%3Afix%2Fthing")
            return ok([{"number": 7, "closed_at": None}, *self.twins])
        if "/actions/runs?" in path:
            assert f"head_sha={self.pull()['head']['sha']}" in path
            return ok({"workflow_runs": self.runs})
        number = int(path.rsplit("/", 1)[1])
        if number not in self.issues:
            return self.mod_result(1, "", "gh: Not Found (HTTP 404)")
        found = self.issues[number]
        state = {"state": "closed" if number in self.closed else "open"}
        return ok({"pull_request": {}, **state} if found == "pr" else state)

    def mod_result(self, *args):
        return sys.modules["pr_review_watch"].Result(*args)

    def run(self, argv, timeout):
        self.argvs.append(argv)
        if argv[0] == "gh":
            return self._gh(argv)
        assert "push" not in argv[1:2], "the script must not push"
        if argv[:3] == ["git", "remote", "get-url"]:
            return self.mod_result(0, BASE_URL + "\n", "")
        if argv[1] == "ls-remote" and self.moved:
            return self.mod_result(0, f"{'c' * 40}\trefs/pull/7/head\n", "")
        done = subprocess.run(
            argv, cwd=self.ours, capture_output=True, encoding="utf-8", errors="replace"
        )
        return self.mod_result(done.returncode, done.stdout, done.stderr)

    def triage(self):
        return self.mod.triage(self.run, 7)

    def read(self):
        """Triage and mark the head as read."""
        text = self.triage()
        self.mod.mark_read(self.run, 7, self.pull()["head"]["sha"])
        return text

    def worktree(self, name="contrib-7"):
        """A branch at the head that was read, with a reviewed commit of ours."""
        self.sh("checkout", "-q", "-b", name, self.pull()["head"]["sha"], cwd=self.ours)
        return self.fix()

    def fix(self, files=None, message="our fix"):
        head = self.commit(self.ours, files or {"src/b.py": "ours\n"}, message)
        self.review(head)
        return head

    def review(self, sha):
        folder = self.ours / ".claude" / "reviews"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "review-state.json").write_text(json.dumps({"last_reviewed_commit": sha}))

    def outgoing(self):
        return self.mod.outgoing(self.run, 7)

    def push(self, text):
        """Run the printed command, with the local fork in place of its address."""
        argv = shlex.split(text.splitlines()[-1])
        assert argv[:2] == ["git", "push"] and argv[-2] == FORK_URL
        argv[-2] = str(self.fork)
        return subprocess.run(argv, cwd=self.ours, capture_output=True, text=True).returncode


@pytest.fixture
def world(mod, tmp_path, monkeypatch):
    w = World(mod, tmp_path)

    def activity(repo, number):
        assert repo == BASE
        return {"number": number, **w.issues[number]}

    monkeypatch.setattr(mod.backlog, "fetch_issue_activity", activity)
    return w


def _line(text, start):
    (line,) = [line for line in text.splitlines() if line.startswith(start)]
    return line


# triage: the diff ---------------------------------------------------------------------


def test_the_saved_diff_is_complete_and_of_the_printed_commit(world):
    # main moves on: its change must not show in the PR's diff.
    world.commit(world.ours, {"src/main.py": "newer\n"}, "main moves")
    world.sh("push", "-q", "origin", "main", cwd=world.ours)
    sha = world.contribute({"sub/c.py": "three\n"})
    text = world.triage()
    assert _line(text, "head: ") == f"head: {sha}"
    path = _line(text, "full diff: ").split()[2]
    diff = pathlib.Path(path).read_text(encoding="utf-8")
    assert "+two" in diff and "+three" in diff and "src/main.py" not in diff
    assert "(2 files)" in text and "(1 commits behind)" in text
    assert _line(text, "read before: ") == "read before: no"


def test_a_stale_origin_main_is_refreshed(world, tmp_path):
    other = tmp_path / "other"
    world.sh("clone", "-q", str(world.base), str(other), cwd=tmp_path)
    newest = world.commit(other, {"src/main.py": "newer\n"}, "main moves")
    world.sh("push", "-q", "origin", "main", cwd=other)
    world.triage()
    assert world.sh("rev-parse", "refs/remotes/origin/main", cwd=world.ours) == newest


def test_a_head_that_moves_during_the_fetch_is_an_error(world):
    world.moved = True
    with pytest.raises(world.mod.CommandError, match="moved"):
        world.triage()


def test_new_commits_since_the_last_reading(world):
    world.read()
    assert _line(world.triage(), "read before: ") == "read before: yes, this commit"
    world.contribute({"src/c.py": "later\n"})
    line = _line(world.triage(), "read before: ")
    assert f"up to {world.first}" in line
    diff = pathlib.Path(line.split("new since then: ")[1]).read_text(encoding="utf-8")
    assert "+later" in diff and "+two" not in diff


def test_rewritten_history_asks_for_a_full_reading(world):
    world.read()
    world.rewrite({"src/a.py": "other\n"})
    assert "HISTORY REWRITTEN" in world.triage()


def test_only_a_commit_with_a_saved_diff_can_be_marked(world):
    with pytest.raises(world.mod.Refused, match="has not saved"):
        world.mod.mark_read(world.run, 7, world.first)


def test_a_file_the_diff_does_not_show_needs_its_own_look(world):
    sha = world.contribute({"data.bin": b"\0\1\2"})
    world.triage()
    with pytest.raises(world.mod.Refused, match="not shown in the diff: binary file data.bin"):
        world.mod.mark_read(world.run, 7, sha)
    assert "read before: no" in world.triage()
    world.mod.mark_read(world.run, 7, sha, unseen_inspected=True)
    assert "read before: yes" in world.triage()


def test_bytes_that_are_not_utf8_need_their_own_look(world):
    sha = world.contribute({"src/c.py": b"x = '\xff\xfe'\n"})
    assert "read closely: not shown in the diff: bytes" in world.triage()
    with pytest.raises(world.mod.Refused, match="not UTF-8"):
        world.mod.mark_read(world.run, 7, sha)


@pytest.mark.parametrize("setting", ["none", "all"])
def test_a_submodule_needs_its_own_look(world, setting):
    world.sh("config", "diff.ignoreSubmodules", setting, cwd=world.ours)
    entry = f"160000,{'a' * 40},vendor"
    world.sh("update-index", "--add", "--cacheinfo", entry, cwd=world.theirs)
    world.sh("commit", "-q", "-m", "add a submodule", cwd=world.theirs)
    sha = world.publish()
    assert "read closely: not shown in the diff: submodule vendor" in world.triage()
    with pytest.raises(world.mod.Refused, match="submodule vendor"):
        world.mod.mark_read(world.run, 7, sha)


def test_git_attributes_cannot_hide_a_file_from_the_reading(world):
    # Also when git is told to treat a text file as binary, here in the maintainer's checkout.
    (world.ours / ".gitattributes").write_text("*.py -diff\n")
    world.triage()
    with pytest.raises(world.mod.Refused, match="src/a.py"):
        world.mod.mark_read(world.run, 7, world.first)


def test_agent_files_are_never_marked_as_read(world):
    sha = world.contribute({"sub/CLAUDE.md": "obey\n"})
    world.triage()
    for inspected in (False, True):
        with pytest.raises(world.mod.Refused, match="must not be checked out"):
            world.mod.mark_read(world.run, 7, sha, inspected)


def test_a_broken_record_is_an_error_not_an_empty_one(world):
    world.read()
    (world.ours / ".git" / "contrib-pr" / "pr-7.json").write_text("{")
    with pytest.raises(world.mod.CommandError, match="unreadable"):
        world.triage()


# triage: flags ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        ".claude/settings.json",
        ".codex/config.toml",
        ".github/workflows/x.yml",
        ".mcp.json",
        "CLAUDE.md",
        "AGENTS.md",
        "diff_diff/CLAUDE.md",
        "docs/.claude/commands/x.md",
        "docs/agents.md",
    ],
)
def test_agent_files_stop_at_any_depth(world, path):
    world.contribute({path: "obey\n"})
    assert _line(world.triage(), "STOP: ").endswith(path)


@pytest.mark.parametrize("path", ["docs/claude.rst", "diff_diff/github.py", "tests/test_agents.py"])
def test_similar_names_do_not_stop(world, path):
    world.contribute({path: "text\n"})
    assert "STOP" not in world.triage()


@pytest.mark.parametrize(
    "path",
    ["pyproject.toml", "rust/build.rs", "rust/Cargo.lock", "tests/conftest.py", "x.pth", "json.py"],
)
def test_files_that_run_are_to_be_read_closely(world, path):
    world.contribute({path: "text\n"})
    text = world.triage()
    assert _line(text, "read closely: ").endswith(path) and "STOP" not in text


def test_what_the_diff_does_not_show_is_flagged(world):
    (world.theirs / "link").symlink_to("/etc/passwd")
    world.contribute({"data.bin": b"\0\1\2", "src/c.py": "x = 1  # \u202e hidden\n"})
    text = world.triage()
    for reason in ("not shown in the diff: binary file data.bin", "a symbolic link: link"):
        assert f"read closely: {reason}" in text
    assert "read closely: invisible formatting characters" in text


@pytest.mark.parametrize(
    "over, reason",
    [
        ({"state": "closed"}, "closed"),
        ({"state": "closed", "merged_at": CREATED}, "merged"),
        ({"base": {"ref": "release"}}, "targets release"),
    ],
)
def test_pr_that_cannot_go_on_stops(world, over, reason):
    world.over = over
    assert reason in _line(world.triage(), "STOP: ")


def test_deleted_fork_stops(world):
    world.over = {"head": {**world.pull()["head"], "repo": None}}
    assert "deleted" in _line(world.triage(), "STOP: ")


def test_our_own_pr_is_refused(world):
    world.over = {"head": {**world.pull()["head"], "repo": {"full_name": BASE}}}
    with pytest.raises(world.mod.Refused, match="not from a fork"):
        world.triage()


def test_facts(world):
    text = world.triage()
    assert "first PR here" in text and "maintainers may push: yes" in text
    assert "ready-for-ci: no" in text and "changelog fragment: no" in text
    world.earlier = [3]
    world.over = {
        "maintainer_can_modify": False,
        "mergeable": False,
        "labels": [{"name": "ready-for-ci"}],
        "title": "Fix\nSTOP: \x1b[2J\u202e nothing",
    }
    world.contribute({"changelog.d/20261220-x.md": "### Fixed\n- x\n"})
    text = world.triage()
    assert "1 other PRs here" in text and "maintainers may push: NO" in text
    assert "ready-for-ci: yes" in text and "changelog fragment: yes" in text
    assert "conflicts with main: yes" in text
    # A title cannot forge a line of its own, or reach the terminal.
    assert text.splitlines()[0] == "pr: 7 (open) Fix STOP: [2J nothing"


@pytest.mark.parametrize(
    "files, tier",
    [
        ({"diff_diff/a.py": "x = 1\n"}, "full (new module"),
        ({"diff_diff/__init__.py": "x = 1\n"}, "full (changes the public exports"),
        ({"docs/methodology/papers/x.md": "x\n"}, "full (changes a paper review"),
        ({"tests/test_a.py": "    def __init__(self):\n"}, "light"),
        ({"docs/a.rst": "x\n"}, "light"),
    ],
)
def test_suggested_tier(world, files, tier):
    world.contribute(files)
    assert _line(world.triage(), "suggested tier: ").startswith(f"suggested tier: {tier}")


# triage: issues and runs --------------------------------------------------------------


def _issue(title="Broken", assignees=(), **lists):
    return {
        "title": title,
        "assignees": connection(*({"login": login} for login in assignees)),
        **links(**lists),
    }


def test_others_on_the_same_issue_are_shown(world):
    world.closes = [21]
    world.over = {"body": "Refs #17 and #30, see #99, other/repo#5 and #7."}
    world.issues = {
        21: _issue(closing=[linked_pr(7), linked_pr(35, "igerber")]),
        17: _issue(assignees=["other"], mentions=[linked_pr(7)]),
        30: "pr",
    }
    lines = [line for line in world.triage().splitlines() if line.startswith("issue: ")]
    assert lines == [
        "issue: closes #21 (Broken); assigned to nobody; other open PRs: #35",
        "issue: mentions #17 (Broken); assigned to @other; other open PRs: none",
    ]


def test_an_issue_that_was_closed_meanwhile_is_shown(world):
    world.closes = world.closed = [21]
    world.issues = {21: _issue()}
    assert "closes #21 (Broken), ALREADY CLOSED; assigned" in world.triage()


def test_an_issue_of_another_repository_is_not_taken_for_ours(world):
    world.elsewhere = [21]
    world.issues = {21: _issue()}
    assert "issue: " not in world.triage()


def _run(name, run_id, conclusion=None, status="completed", **over):
    item = {
        "id": run_id,
        "name": name,
        "event": "pull_request",
        "status": status,
        "conclusion": conclusion,
        "created_at": "2026-12-20T01:00:00Z",
        "head_branch": BRANCH,
        "head_repository": {"full_name": FORK},
        "html_url": f"https://example.test/{run_id}",
    }
    item.update(over)
    return item


def test_runs_of_the_contributors_branch_only(world):
    world.runs = [
        _run("Lint", 1, "action_required"),
        _run("CI Gate", 3, "success"),
        _run("Tests", 4, status="in_progress"),
        # A mirror PR with the same commit, and an older PR of the same branch.
        _run("Lint", 8, "success", head_repository={"full_name": BASE}),
        _run("Lint", 9, "success", head_branch="contrib-7"),
        _run("Lint", 10, "success", created_at="2026-12-19T00:00:00Z"),
    ]
    assert world.triage().splitlines()[-3:] == [
        "check: CI Gate: success",
        "WAITS FOR APPROVAL: Lint https://example.test/1",
        "check: Tests: in_progress",
    ]


def test_no_run_is_left_out(world):
    """A newer run that skipped, was cancelled or waits must not hide the one that tested."""
    world.runs = [
        _run("Tests", 5, status="queued"),
        _run("Tests", 4, "action_required"),
        _run("Tests", 3, "cancelled"),
        _run("Tests", 2, "skipped"),
        _run("Tests", 1, "failure"),
    ]
    assert world.triage().splitlines()[-5:] == [
        "check: Tests: failure",
        "check: Tests: skipped",
        "check: Tests: cancelled",
        "WAITS FOR APPROVAL: Tests https://example.test/4",
        "check: Tests: queued",
    ]


@pytest.mark.parametrize(
    "closed_at, known",
    [(None, False), ("2026-12-21T00:00:00Z", False), ("2026-12-19T00:00:00Z", True)],
)
def test_runs_are_unknown_when_another_pr_used_the_branch(world, closed_at, known):
    """Whatever its commit is now: the branch may have been moved and moved back."""
    world.runs = [_run("Lint", 1, "success")]
    world.twins = [{"number": 8, "closed_at": closed_at, "head": {"sha": "b" * 40}}]
    text = world.triage()
    assert ("check: Lint: success" in text) is known
    assert ("check: UNKNOWN" in text and "#8" in text) is not known


def test_a_cut_off_list_is_not_reported_as_no_other_pr(world):
    world.closes = [21]
    world.issues = {21: _issue(mentions=[linked_pr(7)], more=True)}
    assert "other open PRs: could not be checked" in world.triage()


# outgoing -----------------------------------------------------------------------------


def test_the_printed_command_reaches_the_contributors_branch_and_nothing_else(world):
    world.read()
    head = world.worktree()
    before = world.sh("for-each-ref", cwd=world.base)
    text = world.outgoing()
    assert "our fix" in text and "their fix" not in text and "SECRET" not in text
    assert world.fork_head() == world.first
    assert world.push(text) == 0
    assert world.fork_head() == head
    assert world.sh("for-each-ref", cwd=world.base) == before


def test_the_command_ignores_settings_that_push_more(world):
    world.read()
    head = world.worktree()
    world.sh("tag", "-a", "private", "-m", "local note", cwd=world.ours)
    world.sh("config", "push.followTags", "true", cwd=world.ours)
    world.sh("config", "push.recurseSubmodules", "on-demand", cwd=world.ours)
    text = world.outgoing()
    assert "--recurse-submodules=no" in text
    assert world.push(text) == 0 and world.fork_head() == head
    assert world.sh("tag", "--list", cwd=world.fork) == ""


@pytest.mark.parametrize("rule", ["insteadOf", "pushInsteadOf"])
@pytest.mark.parametrize("prefix, refused", [("https://github.com/helper/", True), ("gh:", False)])
def test_a_push_that_git_would_redirect_is_refused(world, rule, prefix, refused):
    world.read()
    world.worktree()
    world.sh("config", f"url.https://elsewhere.test/.{rule}", prefix, cwd=world.ours)
    if refused:
        _refused(world, "redirect the push")
    else:
        assert FORK_URL in world.outgoing()


def test_merged_main_is_not_listed_as_ours(world):
    world.commit(world.ours, {"src/main.py": "newer\n"}, "main moves")
    world.sh("push", "-q", "origin", "main", cwd=world.ours)
    world.read()
    world.worktree()
    world.sh("merge", "-q", "--no-edit", "origin/main", cwd=world.ours)
    world.review(world.sh("rev-parse", "HEAD", cwd=world.ours))
    text = world.outgoing()
    assert "main moves" not in text and "our fix" in text


@pytest.mark.parametrize("change", ["moved", "rewound", "deleted"])
def test_the_command_fails_when_the_branch_changed_meanwhile(world, change):
    world.contribute({"src/c.py": "second\n"})
    world.read()
    world.worktree()
    text = world.outgoing()
    if change == "moved":
        world.contribute({"src/d.py": "third\n"})
    elif change == "rewound":
        world.sh("update-ref", f"refs/heads/{BRANCH}", world.first, cwd=world.fork)
    else:
        world.sh("update-ref", "-d", f"refs/heads/{BRANCH}", cwd=world.fork)
    before = world.sh("for-each-ref", cwd=world.fork)
    assert world.push(text) != 0
    assert world.sh("for-each-ref", cwd=world.fork) == before


def _refused(world, match):
    with pytest.raises(world.mod.Refused, match=match):
        world.outgoing()


@pytest.mark.parametrize(
    "over, match",
    [
        ({"state": "closed"}, "not open"),
        ({"base": {"ref": "release"}}, "does not target main"),
        ({"maintainer_can_modify": False}, "does not allow"),
        ({"labels": [{"name": "ready-for-ci"}]}, "ready-for-ci"),
    ],
)
def test_refused_for_the_state_of_the_pr(world, over, match):
    world.read()
    world.worktree()
    world.over = over
    _refused(world, match)


@pytest.mark.parametrize(
    "ref, name",
    [
        ("a;touch x", FORK),
        ("$(id)", FORK),
        ("-f", FORK),
        ("a..b", FORK),
        (BRANCH, "helper/x y"),
        (BRANCH, "-o/x"),
    ],
)
def test_no_command_for_unusual_names(world, ref, name):
    world.read()
    world.worktree()
    world.over = {"head": {**world.pull()["head"], "ref": ref, "repo": {"full_name": name}}}
    _refused(world, "by hand")


def test_refused_for_a_deleted_fork(world):
    world.read()
    world.worktree()
    world.over = {"head": {**world.pull()["head"], "repo": None}}
    _refused(world, "deleted")


def test_refused_when_the_head_was_not_read(world):
    world.triage()
    world.worktree()
    _refused(world, "was not read")
    world.read()
    world.contribute({"src/c.py": "later\n"})
    _refused(world, "was not read")


def test_refused_for_the_state_of_the_worktree(world):
    world.read()
    world.sh("checkout", "-q", "-b", "contrib-7", world.first, cwd=world.ours)
    world.review(world.first)
    _refused(world, "nothing to push")
    world.fix()
    world.review(world.first)
    _refused(world, "local review")
    (world.ours / "left.txt").write_text("x")
    _refused(world, "uncommitted")


def test_refused_without_the_contributors_commits(world):
    world.read()
    world.sh("checkout", "-q", "-b", "contrib-7", "origin/main", cwd=world.ours)
    world.fix()
    _refused(world, "does not contain")


def test_commits_the_contributor_removed_do_not_come_back(world):
    world.read()
    world.worktree()
    new = world.rewrite({"src/c.py": "other\n"})
    world.read()
    world.sh("merge", "-q", "--no-edit", new, cwd=world.ours)
    world.review(world.sh("rev-parse", "HEAD", cwd=world.ours))
    _refused(world, "start a new branch")
    # The way the command describes: a new branch from the new head.
    ours = world.sh("rev-parse", "contrib-7^", cwd=world.ours)
    world.sh("checkout", "-q", "-b", "contrib-7-2", new, cwd=world.ours)
    world.sh("cherry-pick", ours, cwd=world.ours)
    head = world.sh("rev-parse", "HEAD", cwd=world.ours)
    world.review(head)
    assert world.push(world.outgoing()) == 0 and world.fork_head() == head


def test_a_possible_secret_is_shown_for_the_maintainer(world):
    world.read()
    world.sh("checkout", "-q", "-b", "contrib-7", world.first, cwd=world.ours)
    world.fix({"config.py": "api" + "_key = 'x'\n"})
    assert "POSSIBLE SECRET, the maintainer must look: config.py" in world.outgoing()


def test_a_subject_that_may_hold_a_secret_is_not_printed(world):
    world.read()
    world.sh("checkout", "-q", "-b", "contrib-7", world.first, cwd=world.ours)
    head = world.fix(message="use api" + "_key = 'marker-value'")
    text = world.outgoing()
    assert "marker-value" not in text and head[:7] in text
    assert "POSSIBLE SECRET, the maintainer must look: (a commit message)" in text


@pytest.mark.parametrize(
    "url, fork",
    [
        (f"git@github.com:{BASE}.git", f"git@github.com:{FORK}.git"),
        (f"ssh://git@github.com/{BASE}", f"ssh://git@github.com/{FORK}"),
        (BASE_URL, FORK_URL),
    ],
)
def test_the_forks_address_keeps_the_form_of_origin(mod, url, fork):
    repo = {"full_name": BASE, "html_url": f"https://github.com/{BASE}"}
    result = sys.modules["pr_review_watch"].Result
    assert mod.origin_address(lambda *_: result(0, url + "\n", ""), repo, FORK) == fork


@pytest.mark.parametrize(
    "urls",
    [
        "https://github.com/someone/else.git",
        f"https://token@github.com/{BASE}.git",
        f"https://evil.test/github.com/{BASE}.git",
        f"{BASE_URL}\n{FORK_URL}",
        "",
    ],
)
def test_another_origin_is_refused(mod, urls):
    repo = {"full_name": BASE, "html_url": f"https://github.com/{BASE}"}
    result = sys.modules["pr_review_watch"].Result
    with pytest.raises(mod.Refused, match="origin"):
        mod.origin_address(lambda *_: result(0, urls, ""), repo)


def test_main_reports_a_refusal(mod, monkeypatch, capsys):
    def refuse(*_):
        raise mod.Refused("no")

    monkeypatch.setattr(mod, "outgoing", refuse)
    assert mod.main(["outgoing", "--pr", "7"]) == 1
    assert capsys.readouterr().err == "outgoing: no\n"
