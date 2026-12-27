"""Tests for .claude/scripts/contrib_pr.py: what the maintainer learns about a contributor's PR.

Real git with local repositories: ``base.git`` is this project, ``fork.git`` the contributor's copy.
Only the ``gh`` calls are canned. Skipped when the script is absent (installed distribution, or CI's
copy of ``tests/`` alone).
"""

import importlib.util
import json
import os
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


@pytest.fixture(autouse=True)
def no_settings_of_this_machine(monkeypatch):
    """CI's runners have Git LFS, which the scripts refuse."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("GIT_EXTERNAL_DIFF", raising=False)


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("contrib_pr", _SCRIPT)
    m = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


class World:
    """The project, a fork with an open PR, and the maintainer's clone on ``main``."""

    def __init__(self, mod, root, files=None):
        self.mod = mod
        self.base, self.fork = root / "base.git", root / "fork.git"
        self.theirs, self.ours = root / "theirs", root / "ours"
        self.over, self.runs, self.issues, self.closes = {}, [], {}, []
        self.earlier, self.twins, self.elsewhere, self.closed = [], [], [], []
        self.moved, self.others = False, {}
        self.argvs = []
        self.sh("init", "-q", "--bare", "-b", "main", str(self.base), cwd=root)
        self.sh("clone", "-q", str(self.base), str(self.ours), cwd=root)
        self.sh("config", "user.email", "t@example.test", cwd=self.ours)
        self.sh("checkout", "-q", "-b", "main", cwd=self.ours)
        self.commit(
            self.ours,
            {"src/a.py": "one\n", ".gitignore": ".claude/reviews/\n", **(files or {})},
            "start",
        )
        self.sh("push", "-q", "origin", "main", cwd=self.ours)
        self.sh("clone", "-q", "--bare", str(self.base), str(self.fork), cwd=root)
        self.sh("clone", "-q", str(self.fork), str(self.theirs), cwd=root)
        self.sh("checkout", "-q", "-b", BRANCH, cwd=self.theirs)
        self.first = self.contribute({"src/a.py": "two\n"}, "their fix")

    def sh(self, *args, cwd):
        who = "helper" if cwd == self.theirs else "t"
        ident = [
            "-c",
            "user.name=t",
            "-c",
            f"user.email={who}@example.test",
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

    def test_merge(self):
        """GitHub's test merge of the PR's head with ``main`` as it is now."""
        main, head = (
            self.sh("rev-parse", ref, cwd=self.base)
            for ref in ("refs/heads/main", "refs/pull/7/head")
        )
        parents = ["-p", main, "-p", head]
        made = self.sh("commit-tree", f"{head}^{{tree}}", *parents, "-m", "test", cwd=self.base)
        self.sh("update-ref", "refs/pull/7/merge", made, cwd=self.base)
        return main

    def newer_main(self, files):
        self.commit(self.ours, files, "newer main")
        self.sh("push", "-q", "origin", "HEAD:refs/heads/main", cwd=self.ours)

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
        if argv[1:3] == ["pr", "list"] and argv[-1] == "number,files":
            assert argv[argv.index("--state") + 1] == "open"
            return ok(
                [{"number": n, "files": [{"path": p} for p in ps]} for n, ps in self.others.items()]
            )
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
        assert "push" not in argv, "the script must not push"
        if argv[:3] == ["git", "remote", "get-url"]:
            return self.mod_result(0, BASE_URL + "\n", "")
        if argv[1] == "ls-remote" and self.moved and argv[-1].endswith("/head"):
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
        assert argv[:3] == ["git", "-c", "core.hooksPath=/dev/null"] and argv[-2] == FORK_URL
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


def test_the_comment_for_the_ci_review_names_a_commit_that_was_read(world):
    assert "CI REVIEW" not in world.triage()
    world.read()
    line = _line(world.triage(), "CI REVIEW: ")
    assert line.endswith(f": /ai-review {world.first}")
    world.contribute({"src/c.py": "later\n"})
    assert "CI REVIEW" not in world.triage()


def test_no_comment_for_the_ci_review_of_a_pr_that_stops(world):
    world.read()
    world.over = {"base": {"ref": "release"}}
    text = world.triage()
    assert "STOP" in text and "read before: yes, this commit" in text and "CI REVIEW" not in text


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
        ".gitattributes",
        "docs/.gitattributes",
        ".agents/skills/x/SKILL.md",
        ".pre-commit-config.yaml",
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
    assert "read closely: not shown in the diff: binary file data.bin" in text
    assert "STOP: a symbolic link: link" in text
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


def test_the_main_that_ci_tests_with(world):
    start = "main that a new CI run tests with: "
    assert _line(world.triage(), start) == start + "GitHub has not made a test merge yet"
    old = world.test_merge()[:8]
    assert _line(world.triage(), start) == start + "current"
    world.newer_main({"CONTRIBUTING.md": "x\n", "changelog.d/20261226-a.md": "x\n"})
    assert f"as of {old}, only process files changed" in _line(world.triage(), start)
    for count, path in enumerate(
        ("docs/quickstart.rst", "benchmarks/data/a.json", "tests/test_a.py", "diff_diff/a.py"), 1
    ):
        world.newer_main({path: "x = 1\n"})
        assert f"OLD, as of {old}: {count} files" in _line(world.triage(), start)
    world.contribute({"src/a.py": "three\n"})
    assert "not made a test merge of this commit" in _line(world.triage(), start)


def test_a_failed_hint_does_not_hide_the_rest(world):
    world.contribute({"diff_diff/a.py": "x = 1\n", "CLAUDE.md": "obey\n"})
    world.test_merge()
    real = world.run

    def run(argv, timeout):
        if argv[-1] == "refs/pull/7/merge" and "fetch" in argv or argv[-1] == "number,files":
            return world.mod_result(1, "", "gone")
        return real(argv, timeout)

    text = world.mod.triage(run, 7)
    assert text.count("unknown, the lookup failed") == 2
    assert "STOP: changes what agents" in text and "check: " in text


def test_open_prs_that_change_the_same_library_files(world):
    world.contribute({"diff_diff/a.py": "x = 1\n", "docs/methodology/REGISTRY.md": "x\n"})
    world.others = {
        7: ["diff_diff/a.py"],
        8: ["docs/methodology/REGISTRY.md"],
        9: ["diff_diff/b.py", "diff_diff/a.py"],
    }
    assert _line(world.triage(), "same library") == "same library files: #9 (diff_diff/a.py)"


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


@pytest.mark.parametrize(
    "path, accepted",
    [
        ("changelog.d/20261226-x.md", True),
        ("changelog.d/README.md", False),
        ("changelog.d/a/x.md", False),
        ("changelog.d/AGENTS.md", False),
        ("docs/quickstart.rst", False),  # CI runs its code
        ("CLAUDE.md", False),
        ("src/b.py", False),
    ],
)
def test_only_the_changelog_may_change_after_the_last_review(world, path, accepted):
    world.read()
    world.worktree()
    target = world.ours / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("changed\n")
    # Not `world.fix`: it would commit the review's own state file as well.
    world.sh("add", path, cwd=world.ours)
    world.sh("commit", "-q", "-m", "later edit", "--", path, cwd=world.ours)
    if accepted:
        text = world.outgoing()
        assert "only changelog fragments changed" in text and world.push(text) == 0
    else:
        _refused(world, "local review")


def test_a_changelog_on_another_line_of_history_needs_a_review(world):
    world.read()
    world.worktree()
    other = world.sh("rev-parse", "origin/main", cwd=world.ours)
    world.sh("checkout", "-q", "-b", "other", other, cwd=world.ours)
    reviewed = world.commit(world.ours, {"changelog.d/a.md": "x\n"}, "elsewhere")
    world.sh("checkout", "-q", "contrib-7", cwd=world.ours)
    world.review(reviewed)
    _refused(world, "local review")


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


def test_a_commit_between_two_pushes_that_was_removed_does_not_come_back(world):
    """The branch holds a commit of the old history, but not the old head itself."""
    between = world.first
    world.contribute({"src/c.py": "more\n"})
    world.read()
    world.rewrite({"src/d.py": "other\n"})
    world.read()
    world.worktree()
    world.sh("merge", "-q", "--no-edit", between, cwd=world.ours)
    world.review(world.sh("rev-parse", "HEAD", cwd=world.ours))
    _refused(world, "which the contributor removed")


def _whose(world, commit="HEAD"):
    return world.mod.contributor_prs(world.run, commit)


def test_a_fetched_commit_counts_as_the_contributors_before_it_is_read(world):
    assert _whose(world) == []
    world.triage()
    assert _whose(world) == [] and _whose(world, world.first) == [7]
    world.worktree()
    assert _whose(world) == [7]


def test_neither_a_push_nor_a_rename_hides_whose_commits_they_are(world):
    world.read()
    world.worktree()
    world.sh("push", "-q", "-u", "origin", "contrib-7", cwd=world.ours)
    world.sh("branch", "-m", "innocent", cwd=world.ours)
    assert _whose(world) == [7]


def test_a_rewritten_head_still_belongs_to_the_contributor(world):
    world.read()
    new = world.rewrite({"src/c.py": "other\n"})
    world.triage()
    assert _whose(world, new) == [7] and _whose(world, world.first) == [7]


def test_merged_commits_are_ours(world):
    world.read()
    world.sh("push", "-q", "origin", f"{world.first}:refs/heads/main", cwd=world.ours)
    world.triage()
    assert _whose(world, world.first) == []


def test_commits_fetched_without_triage_are_foreign_too(world):
    world.sh("fetch", "-q", "origin", "refs/pull/7/head", cwd=world.ours)
    world.sh("checkout", "-q", "-b", "by-hand", "FETCH_HEAD", cwd=world.ours)
    world.fix()
    assert _whose(world) == []
    assert world.mod.foreign(world.run, "HEAD") == f"{world.first} is not committed by you"
    world.triage()
    assert world.mod.foreign(world.run, "HEAD") == "PR #7"
    world.sh("checkout", "-q", "-b", "ours", "origin/main", cwd=world.ours)
    world.fix({"src/n.py": "n\n"})
    assert world.mod.foreign(world.run, "HEAD") == ""
    world.sh("config", "user.email", "", cwd=world.ours)
    assert "not committed by you" in world.mod.foreign(world.run, "HEAD")


def test_somebody_elses_commit_on_top_of_the_read_one_is_refused(world):
    world.read()
    world.worktree()
    world.sh("checkout", "-q", "-b", "stranger", "origin/main", cwd=world.theirs)
    world.commit(world.theirs, {"src/z.py": "z\n"}, "unknown")
    world.sh("fetch", "-q", str(world.theirs), "stranger", cwd=world.ours)
    world.sh("merge", "-q", "--no-edit", "FETCH_HEAD", cwd=world.ours)
    world.review(world.sh("rev-parse", "HEAD", cwd=world.ours))
    _refused(world, "not read and is not committed by you")


@pytest.fixture
def traps(world, monkeypatch):
    """Hooks and a filter on this machine that leave a mark, and a file of the PR that they match."""
    ours, marks = world.ours, world.ours.parent / "marks"
    marks.mkdir()
    world.commit(ours, {".gitattributes": "*.dat filter=lfs.x\n"}, "attributes on main")
    world.sh("push", "-q", "origin", "main", cwd=ours)
    world.sh("pull", "-q", "--no-rebase", str(world.base), "main", cwd=world.theirs)
    world.contribute({"src/a.dat": "data\n"})
    for name in ("post-checkout", "pre-commit", "post-merge", "pre-merge-commit", "pre-push"):
        hook = ours / ".git" / "hooks" / name
        hook.parent.mkdir(exist_ok=True)
        hook.write_text(f"#!/bin/sh\ntouch '{marks}/{name}'\n")
        hook.chmod(0o755)
    for way in ("smudge", "clean"):
        world.sh("config", f"filter.lfs.x.{way}", f"touch '{marks}/{way}'; cat", cwd=ours)
    world.sh("config", "filter.lfs.x.required", "true", cwd=ours)
    # Known to git since 2.54; older versions ignore it.
    world.sh("config", "hook.by.name.command", f"touch '{marks}/configured'", cwd=ours)
    for event in ("pre-commit", "post-checkout", "pre-push"):
        world.sh("config", "--add", "hook.by.name.event", event, cwd=ours)
    for key, value in (("user.name", "t"), ("commit.gpgsign", "false")):
        world.sh("config", key, value, cwd=ours)
    monkeypatch.chdir(ours)
    return marks


def test_git_in_a_contributors_worktree_starts_no_other_program(world, traps):
    head = world.pull()["head"]["sha"]
    world.read()
    tree = world.ours.parent / "tree"

    def git(*argv):
        assert world.mod.main(["git", *argv], world.run) == 0

    for path in traps.iterdir():
        path.unlink()
    git("worktree", "add", "-q", "-b", "c", "--", str(tree), head)
    assert not list(traps.iterdir())
    world.commit(world.ours, {"src/new.py": "n\n"}, "main moves")
    for path in traps.iterdir():  # from the line before, which is ordinary git
        path.unlink()
    git("-C", str(tree), "merge", "-q", "--no-edit", "main")
    (tree / "src" / "b.dat").write_text("more\n")
    git("-C", str(tree), "add", "-A")
    git("-C", str(tree), "commit", "-q", "-m", "ours")
    assert (tree / "src" / "a.dat").read_text() == "data\n"
    assert not list(traps.iterdir())
    # The traps do work: the same with ordinary git.
    world.sh("worktree", "add", "-q", "-b", "d", str(tree) + "2", "c", cwd=world.ours)
    assert {path.name for path in traps.iterdir()} >= {"post-checkout", "smudge"}


def test_settings_of_the_target_worktree_alone_are_turned_off_too(world, traps):
    ours, tree = world.ours, world.ours.parent / "tree"
    world.read()
    world.sh("config", "extensions.worktreeConfig", "true", cwd=ours)
    world.sh("worktree", "add", "-q", "-b", "c", str(tree), "origin/main", cwd=ours)
    for way in ("smudge", "clean"):
        world.sh("config", "--unset", f"filter.lfs.x.{way}", cwd=ours)
        world.sh("config", "--worktree", f"filter.lfs.x.{way}", f"touch '{traps}/{way}'", cwd=tree)
    for path in traps.iterdir():
        path.unlink()
    head = world.pull()["head"]["sha"]
    argv = ["git", "-C", str(tree), "merge", "-q", "--no-edit", head]
    assert world.mod.main(argv, world.run) == 0
    assert (tree / "src" / "a.dat").read_text() == "data\n" and not list(traps.iterdir())


def test_the_worktrees_own_settings_stop_hook_files(world, traps, monkeypatch):
    """The `git config` lines of step 4 as written, in a new clone, then ordinary git commands."""
    guide = pathlib.Path(world.mod.__file__).parent.parent / "commands" / "contrib-pr.md"
    step = guide.read_text().split("### 4. Worktree")[1].split("### 5.")[0]
    lines = [x.strip().replace(" &&", "") for x in step.splitlines() if " config " in x[:30]]
    tree = world.ours.parent / "tree"
    world.sh("config", "--remove-section", "hook.by.name", cwd=world.ours)
    world.sh("worktree", "add", "-q", "-b", "contrib-7", str(tree), "origin/main", cwd=world.ours)
    monkeypatch.setenv("WT", str(tree))
    monkeypatch.setenv("PR", "7")
    subprocess.run(["bash", "-ec", "\n".join(lines)], cwd=world.ours, check=True)
    assert len(lines) == 6
    # With this setting, git would take the main checkout for the new worktree.
    world.sh("config", "core.worktree", str(world.ours), cwd=world.ours)
    stopped = subprocess.run(["bash", "-ec", "\n".join(lines)], cwd=world.ours)
    assert stopped.returncode != 0
    world.sh("config", "--unset", "core.worktree", cwd=world.ours)
    for path in traps.iterdir():
        path.unlink()
    world.commit(tree, {"src/n.py": "n\n"}, "ours")
    world.sh("push", "-q", str(world.fork), "HEAD:refs/heads/c", cwd=tree)
    assert not {path.name for path in traps.iterdir()} & {"pre-commit", "pre-push"}


def test_the_push_starts_no_other_program_either(world, traps):
    world.read()
    world.worktree()
    for path in traps.iterdir():
        path.unlink()
    assert world.push(world.outgoing()) == 0
    assert not list(traps.iterdir())


def test_attributes_that_cannot_be_turned_off_are_refused(world, traps, capsys):
    info = world.ours / ".git" / "info" / "attributes"
    info.parent.mkdir(exist_ok=True)
    info.write_text("* filter=x\n")
    assert world.mod.main(["git", "status"], world.run) == 1
    info.unlink()
    world.sh("config", "filter.a=b.smudge", "cat", cwd=world.ours)
    assert world.mod.main(["git", "status"], world.run) == 1
    assert "move it away" in (err := capsys.readouterr().err) and "cannot be turned off" in err


@pytest.mark.parametrize(
    "key",
    [
        "filter.lfs.smudge",
        "hook.x.command",
        "diff.external",
        "diff.x.y.textconv",
        "merge.x.driver",
        "core.fsmonitor",
    ],
)
def test_a_helper_program_set_up_later_stops_everything(world, key, capsys):
    """Nobody has to remember it: the other scripts would let it work on the contributor's files."""
    main = world.mod.main
    assert main(["triage", "--pr", "7"], world.run) == 0
    world.sh("config", key, "helper", cwd=world.ours)
    before = len(world.argvs)
    for argv in (["triage"], ["mark-read", "--sha", world.first], ["outgoing"]):
        assert main([*argv, "--pr", "7"], world.run) == 1
        assert f"starts other programs by itself: {key}." in capsys.readouterr().err
    assert not [argv for argv in world.argvs[before:] if "fetch" in argv]


def test_gits_own_file_watcher_is_no_helper(world):
    world.sh("config", "core.fsmonitor", "true", cwd=world.ours)
    assert world.mod.main(["triage", "--pr", "7"], world.run) == 0


def test_a_diff_helper_in_the_environment_stops_too(world, monkeypatch, capsys):
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", "helper")
    assert world.mod.main(["triage", "--pr", "7"], world.run) == 1
    assert "GIT_EXTERNAL_DIFF" in capsys.readouterr().err


def test_the_exit_code_of_git_is_kept(world, monkeypatch):
    monkeypatch.chdir(world.ours)
    assert world.mod.main(["git", "rev-parse", "-q", "--verify", "nothing"], world.run) == 1


def test_two_starting_points_on_main_are_refused(world):
    """A diff from one of them would not show that the PR undoes what the other one brought."""
    ours, theirs = world.ours, world.theirs
    start = world.sh("rev-parse", "main", cwd=ours)
    side = world.commit(ours, {"src/m.py": "m\n"}, "on main")
    world.sh("checkout", "-q", "-b", "feature", start, cwd=ours)
    feature = world.commit(ours, {"src/tool.py": "new\n"}, "feature")
    world.sh("checkout", "-q", "main", cwd=ours)
    world.sh("merge", "-q", "--no-ff", "--no-edit", "feature", cwd=ours)
    world.sh("push", "-q", "origin", "main", cwd=ours)
    world.sh("fetch", "-q", str(ours), "main", cwd=theirs)
    argv = ["commit-tree", "-p", side, "-p", feature, "-m", "x", f"{side}^{{tree}}"]
    world.sh("reset", "-q", "--hard", world.sh(*argv, cwd=theirs), cwd=theirs)
    world.publish()
    with pytest.raises(world.mod.Refused, match="more than one starting point"):
        world.triage()


@pytest.mark.parametrize("text", ["{", "[]", '{"read": ["--all"]}', '{"read": [], "seen": 3}'])
def test_an_unreadable_record_is_an_error_for_whose_commits(world, text):
    world.triage()
    (world.ours / ".git" / "contrib-pr" / "pr-8.json").write_text(text)
    with pytest.raises(world.mod.CommandError, match="unreadable"):
        _whose(world, world.first)


def test_two_sessions_do_not_lose_each_others_entries(world):
    """Each process adds its own commits; without a lock most of them would go missing."""
    folder = world.ours / ".git" / "contrib-pr"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import contrib_pr as c\n"
        "for i in range(40): getattr(c, sys.argv[3])(sys.argv[2], 7, sys.argv[4] * 38 + f'{i:02d}')"
    )
    scripts = str(pathlib.Path(world.mod.__file__).parent)
    who = [("save_seen", "a"), ("save_seen", "b"), ("save_read", "c")]
    argvs = [[sys.executable, "-c", code, scripts, str(folder), *one] for one in who]
    running = [subprocess.Popen(argv) for argv in argvs]
    assert [process.wait(timeout=60) for process in running] == [0, 0, 0]
    record = json.loads((folder / "pr-7.json").read_text())
    assert (len(record["seen"]), len(record["read"])) == (80, 40)


def test_a_record_of_the_first_version_is_still_read(world):
    world.read()
    path = world.ours / ".git" / "contrib-pr" / "pr-7.json"
    path.write_text(json.dumps({"read": [world.first]}))
    assert _whose(world, world.first) == [7]
    assert "yes, this commit" in _line(world.triage(), "read before")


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
