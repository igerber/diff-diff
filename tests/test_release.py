"""Tests for .claude/scripts/release.py, the mechanical steps of a release.

The git side is real: a temporary repository with a local bare remote. Only the ``gh`` calls,
PyPI and the clock are canned. Skipped when the script is absent (installed distribution, or
CI's copy of ``tests/`` alone).
"""

import datetime
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / ".claude" / "scripts" / "release.py"
pytestmark = pytest.mark.skipif(not _SCRIPT.exists(), reason="release.py not found")

VERSION = "4.4.0"
BRANCH = "release-4.4.0"
TODAY = datetime.date(2026, 12, 30)
FILES = {
    "diff_diff/__init__.py": f'__version__ = "{VERSION}"\n',
    "pyproject.toml": (
        f'version = "{VERSION}"\n'
        '    "Programming Language :: Python :: 3",\n'
        '    "Programming Language :: Python :: 3.11",\n'
        '    "Programming Language :: Python :: 3.12",\n'
    ),
    "rust/Cargo.toml": f'[package]\nversion = "{VERSION}"\n',
    "diff_diff/guides/llms-full.txt": f"- Version: {VERSION}\n",
    "CITATION.cff": f'version: "{VERSION}"\ndate-released: "2026-12-30"\n',
    "CHANGELOG.md": (
        "# Changelog\n\n## [Unreleased]\n\npointer\n\n"
        f"## [{VERSION}] - 2026-12-30\n\n### Fixed\n- **A fix**: text.\n\n"
        "## [4.3.0] - 2026-12-25\n\n### Fixed\n- old\n\n"
        f"[{VERSION}]: https://example.test/compare/v4.3.0...v{VERSION}\n"
    ),
    "changelog.d/README.md": "how to\n",
}


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("release", _SCRIPT)
    m = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def _git(cwd, *args):
    config = ["-c", "user.name=t", "-c", "user.email=t@example.test", "-c", "commit.gpgsign=false"]
    argv = ["git", *config, *args]
    return subprocess.run(argv, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


class World:
    """A repository with a release branch, and canned answers for everything else."""

    def __init__(self, mod, tmp_path):
        self.mod = mod
        self.origin, self.repo = tmp_path / "origin.git", tmp_path / "repo"
        _git(tmp_path, "init", "-q", "--bare", str(self.origin))
        _git(tmp_path, "init", "-q", "-b", "main", str(self.repo))
        _git(self.repo, "remote", "add", "origin", str(self.origin))
        before = {"diff_diff/__init__.py": '__version__ = "4.3.0"\n'}
        for name in mod.MAIN_WORKFLOWS:
            text = (_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
            before[f".github/workflows/{name}"] = text
        self.base = self.commit({**before, ".claude/scripts/release.py": "\n"}, "base")
        _git(self.repo, "push", "-q", "origin", "main")
        _git(self.repo, "switch", "-q", "-c", BRANCH)
        self.head = self.commit(FILES, "release")
        _git(self.repo, "push", "-q", "origin", BRANCH)
        self.runs = {c.workflow: [self.a_run(title=c.title)] for c in mod.CHECKS}
        self.jobs = []
        self.reviewed = [self.head]
        self.pypi = set()
        self.pr = {
            "number": 9,
            "url": "https://example.test/pr/9",
            "headRefOid": self.head,
            "baseRefName": "main",
            "isCrossRepository": False,
            "mergeable": "MERGEABLE",
            "labels": [{"name": "ready-for-ci"}],
        }
        self.checks = {mod.CI_GATE: "pass", mod.LINT_GATE: "pass", "T / Tests": "pass"}
        self.checks["T / x"] = "skipping"
        self.first_checks = []
        self.create = "ok"
        self.released = False
        self.calls, self.said, self.notes = [], [], None
        self.now = 0.0
        self.on_sleep = lambda: None
        self.release = mod.Release(
            run=self.run,
            pypi=lambda version: self.pypi,
            clock=lambda: self.now,
            sleep=self.sleep,
            today=lambda: TODAY,
            say=self.said.append,
        )

    def commit(self, files, message):
        for name, text in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", message)
        return _git(self.repo, "rev-parse", "HEAD")

    def push(self, files):
        """A new commit on the release branch, with everything about it green."""
        self.head = self.commit(files, "change")
        _git(self.repo, "push", "-q", "origin", BRANCH)
        self.runs = {c.workflow: [self.a_run(title=c.title)] for c in self.mod.CHECKS}
        self.reviewed = [self.head]
        self.pr["headRefOid"] = self.head

    def a_run(self, sha=None, conclusion="success", run_id=1, title=None):
        return {
            "id": run_id,
            "head_sha": sha or self.head,
            "status": "completed" if conclusion else "in_progress",
            "conclusion": conclusion,
            "head_branch": BRANCH,
            "pull_requests": [{"number": 9}],
            "display_title": title or "a title",
            "html_url": f"https://example.test/run/{run_id}",
        }

    def sleep(self, seconds):
        self.now += seconds
        self.on_sleep()

    def run(self, argv, timeout):
        result = sys.modules["pr_review_watch"].Result
        if argv[0] == "git":
            p = subprocess.run(argv, cwd=self.repo, capture_output=True, text=True)
            return result(p.returncode, p.stdout, p.stderr)
        self.calls.append(argv)
        line = " ".join(argv)
        if "/jobs?" in line:
            return result(0, json.dumps({"jobs": self.jobs}), "")
        if "/actions/workflows/" in line:
            workflow = line.split("/actions/workflows/")[1].split("/")[0]
            runs = self.runs.get(workflow, [])
            if f"branch={BRANCH}&" in line:
                runs = [r for r in runs if r["head_branch"] == BRANCH]
            return result(0, json.dumps({"workflow_runs": runs}), "")
        if "/comments?" in line:
            bodies = [
                f"<!-- ai-pr-review:codex:auto -->\n<!-- ai-pr-review:head:{sha} -->\nfine"
                for sha in self.reviewed
            ]
            comments = [
                {"id": i, "user": {"login": "github-actions[bot]"}, "updated_at": "", "body": b}
                for i, b in enumerate(bodies)
            ]
            return result(0, json.dumps(comments), "")
        if argv[:3] == ["gh", "pr", "list"]:
            return result(0, json.dumps([self.pr] if self.pr else []), "")
        if argv[:3] == ["gh", "pr", "checks"]:
            checks = [
                dict(zip(("workflow", "name"), name.split(" / ")), bucket=bucket)
                for name, bucket in [*self.first_checks, *self.checks.items()]
            ]
            return result(0 if set(self.checks.values()) <= {"pass"} else 8, json.dumps(checks), "")
        if "/releases/tags/" in line:
            return result(0, "{}", "") if self.released else result(1, "", "gh: (HTTP 404)")
        if argv[2:3] == ["repos/{owner}/{repo}/git/refs"]:
            ref, sha = argv[4].split("=")[1], argv[6].split("=")[1]
            if self.create == "late":
                return result(1, "", "timed out")
            if self.create == "race":
                sha = self.base
            _git(self.repo, "push", "-q", "origin", f"{sha}:{ref}")
            if self.create in ("race", "lost"):
                return result(1, "", "HTTP 422")
            return result(0, "", "")
        if argv[:3] == ["gh", "release", "create"]:
            path = argv[argv.index("--notes-file") + 1]
            self.notes = pathlib.Path(path).read_text(encoding="utf-8")
            self.released = self.create != "error"
            return result(
                0 if self.create in ("ok", "lost") else 1, "https://example.test/r\n", "HTTP 502"
            )
        if argv[:3] in (["gh", "workflow", "run"], ["gh", "run", "cancel"], ["gh", "pr", "merge"]):
            return result(0, "", "")
        raise AssertionError(f"unexpected call: {line}")

    def did(self, *words):
        return [c for c in self.calls if c[1 : 1 + len(words)] == list(words)]

    def tag(self):
        _git(self.repo, "push", "-q", "origin", f"{self.head}:refs/tags/v{VERSION}")


@pytest.fixture
def world(mod, tmp_path):
    return World(mod, tmp_path)


class TestPublish:
    def publish(self, world, commit=None, dry_run=False):
        return world.release.publish(VERSION, commit or world.head, dry_run)

    def test_creates_tag_and_release_on_the_tested_commit(self, world):
        assert self.publish(world) == 0
        (call,) = world.did("release", "create")
        assert call[3] == "v4.4.0"
        assert "--verify-tag" in call and "--generate-notes" in call
        # This version's notes only: no header, no older section, no links.
        assert world.notes == "### Fixed\n- **A fix**: text.\n"
        assert _git(world.origin, "rev-parse", "v4.4.0") == world.head

    def test_main_may_move_on(self, world):
        _git(world.repo, "switch", "-q", "main")
        world.commit({"changelog.d/20261231-new.md": "### Fixed\n- new\n"}, "new work")
        _git(world.repo, "push", "-q", "origin", "main")
        assert self.publish(world) == 0
        assert "new" not in world.notes

    def test_dry_run_publishes_nothing(self, world):
        assert self.publish(world, dry_run=True) == 0
        assert not world.did("release")

    @pytest.mark.parametrize("workflow", range(5))
    @pytest.mark.parametrize("state", ["failure", None, "missing", "older commit"])
    def test_every_check_must_pass_on_this_commit(self, world, mod, workflow, state):
        check = mod.CHECKS[workflow]
        if state == "missing":
            runs = []
        elif state == "older commit":
            runs = [world.a_run(sha=world.base, title=check.title)]
        else:
            runs = [
                world.a_run(conclusion=state, run_id=2, title=check.title),
                world.a_run(title=check.title),
            ]
        world.runs[check.workflow] = runs
        with pytest.raises(mod.Refused, match=check.workflow):
            self.publish(world)
        assert not world.did("release")

    def test_a_run_of_the_small_lane_does_not_count(self, world, mod):
        world.runs["rust-test.yml"] = [world.a_run(title="Rust Backend Tests (lane pr)")]
        with pytest.raises(mod.Refused, match="rust-test.yml is missing"):
            self.publish(world)

    @pytest.mark.parametrize(
        "name, text, message",
        [
            ("diff_diff/__init__.py", '__version__ = "4.3.0"\n', "__init__"),
            ("pyproject.toml", 'version = "4x4.0"\n', "pyproject"),
            ("rust/Cargo.toml", 'version = "4.3.0"\n', "Cargo"),
            ("diff_diff/guides/llms-full.txt", "- Version: 4.3.0\n", "llms-full"),
            ("CITATION.cff", f'version: "{VERSION}"\ndate-released: "2026-12-29"\n', "CITATION"),
            ("CHANGELOG.md", FILES["CHANGELOG.md"].replace("12-30", "12-29"), "2026-12-29, today"),
            ("CHANGELOG.md", "# Changelog\n", "no notes"),
            ("changelog.d/20261230-late.md", "### Fixed\n- late\n", "20261230-late.md"),
        ],
    )
    def test_the_commit_must_hold_the_release(self, world, mod, name, text, message):
        world.push({name: text})
        with pytest.raises(mod.Refused, match=message):
            self.publish(world)
        assert not world.did("release")

    @pytest.mark.parametrize("dry_run", [True, False])
    @pytest.mark.parametrize("change", [{"headRefOid": "f" * 40}, {"number": 10}])
    def test_checks_of_another_commit_or_pr_do_not_count(self, world, mod, change, dry_run):
        real = world.run

        def run(argv, timeout):
            if argv[:3] == ["gh", "pr", "checks"]:
                world.pr.update(change)  # just before the checks are read
            return real(argv, timeout)

        world.release.run = run
        with pytest.raises(mod.Refused, match=r"PR #\d+ is at"):
            self.publish(world, dry_run=dry_run)
        assert not world.did("api", "repos/{owner}/{repo}/git/refs")

    def test_other_refusals(self, world, mod):
        with pytest.raises(mod.Refused, match="not at"):
            self.publish(world, commit=world.base)
        world.reviewed = [world.base]
        with pytest.raises(mod.Refused, match="no AI review"):
            self.publish(world)
        world.reviewed = [world.head]
        world.pypi = {"diff_diff-4.4.0.tar.gz"}
        with pytest.raises(mod.Refused, match="PyPI already has"):
            self.publish(world)
        world.pypi = set()
        world.checks[mod.LINT_GATE] = "pending"
        with pytest.raises(mod.Refused, match="Lint Gate is pending"):
            self.publish(world)
        del world.checks[mod.LINT_GATE]
        world.checks["Other / Lint Gate"] = "pass"
        with pytest.raises(mod.Refused, match="Lint Gate is missing"):
            self.publish(world)
        world.checks[mod.LINT_GATE] = "pass"
        world.pr["baseRefName"] = "other"
        with pytest.raises(mod.Refused, match="0 open PRs"):
            self.publish(world)
        world.pr["baseRefName"] = "main"
        world.released = True
        with pytest.raises(mod.Refused, match="the release v4.4.0 exists"):
            self.publish(world)
        world.released = False
        _git(world.repo, "push", "-q", "origin", f"{world.base}:refs/tags/v{VERSION}")
        with pytest.raises(mod.Refused, match="the tag v4.4.0 exists at"):
            self.publish(world)
        assert not world.did("release")

    def test_a_tag_made_meanwhile_publishes_nothing(self, world, mod):
        world.create = "race"
        with pytest.raises(mod.Refused, match="not at .*422"):
            self.publish(world)
        assert not world.did("release")

    def test_a_lost_answer_after_the_tag_was_made(self, world):
        world.create = "lost"
        assert self.publish(world) == 0

    def test_a_tag_that_cannot_be_read_back_is_not_a_refusal(self, world, mod, capsys):
        real = world.run

        def run(argv, timeout):
            if argv[:2] == ["git", "ls-remote"] and world.did(
                "api", "repos/{owner}/{repo}/git/refs"
            ):
                raise mod.CommandError("timed out")
            return real(argv, timeout)

        world.release.run = run
        argv = ["publish", "--version", VERSION, "--commit", world.head]
        assert mod.main(argv, world.release) == 2
        assert "may exist" in capsys.readouterr().err
        world.release.run = real
        assert mod.main(argv, world.release) == 0

    def test_a_tag_that_is_not_there_yet_is_not_a_refusal(self, world, mod):
        world.create = "late"
        argv = ["publish", "--version", VERSION, "--commit", world.head]
        assert mod.main(argv, world.release) == 2
        world.create = "ok"
        world.tag()
        assert mod.main(argv, world.release) == 0

    def test_a_reserved_tag_is_published_on_the_next_day(self, world, mod):
        world.release.today = lambda: TODAY + datetime.timedelta(days=1)
        with pytest.raises(mod.Refused, match="today is 2026-12-31"):
            self.publish(world)
        world.tag()
        assert self.publish(world) == 0

    @pytest.mark.parametrize("answer", ["error", "error after creating"])
    def test_after_an_unclear_result_the_command_can_be_repeated(self, world, mod, answer, capsys):
        world.create = answer
        argv = ["publish", "--version", VERSION, "--commit", world.head]
        assert mod.main(argv, world.release) == 2
        assert "result unknown" in capsys.readouterr().err
        world.create = "ok"
        if answer == "error":  # it goes on from the tag
            assert mod.main(argv, world.release) == 0
            assert len(world.did("release", "create")) == 2
        else:
            assert mod.main(argv, world.release) == 1
            assert "the release v4.4.0 exists" in capsys.readouterr().err

    def test_long_notes_become_a_link(self, world, mod, monkeypatch):
        monkeypatch.setattr(mod, "MAX_NOTES", 5)
        real = world.run

        def run(argv, timeout):
            if argv == ["gh", "api", "repos/{owner}/{repo}"]:
                return sys.modules["pr_review_watch"].Result(0, '{"html_url": "https://h"}', "")
            return real(argv, timeout)

        world.release.run = run
        assert self.publish(world) == 0
        assert world.notes == "See the [release notes](https://h/blob/v4.4.0/CHANGELOG.md).\n"


class TestStartAndWatch:
    def test_start_runs_what_is_missing_and_cancels_older_commits(self, world):
        title = "Rust Backend Tests (lane full)"
        world.runs["rust-test.yml"] = [
            world.a_run(sha=world.base, conclusion=None, run_id=5, title=title)
        ]
        world.runs["docs-tests.yml"] = [world.a_run(conclusion="failure", run_id=6)]
        world.runs["notebooks.yml"] = [world.a_run(conclusion=None, run_id=7)]

        def listed():
            world.runs["rust-test.yml"].append(world.a_run(conclusion=None, run_id=20, title=title))
            world.runs["docs-tests.yml"].append(world.a_run(conclusion=None, run_id=21))

        world.on_sleep = listed
        assert world.release.start(VERSION) == 0
        assert world.now > 0  # it waited until GitHub listed them
        assert [c[3] for c in world.did("run", "cancel")] == ["5"]
        started = world.did("workflow", "run")
        assert [c[3] for c in started] == ["rust-test.yml", "docs-tests.yml"]
        assert started[0][4:] == ["--ref", BRANCH, "-f", "lane=full"]

    def test_start_refuses_an_unpushed_or_wrong_commit(self, world, mod):
        world.push({"CITATION.cff": "nothing\n"})
        with pytest.raises(mod.Refused, match="CITATION"):
            world.release.start(VERSION)
        world.commit({"a": "b"}, "not pushed")
        with pytest.raises(mod.Refused, match="HEAD is"):
            world.release.start(VERSION)
        assert not world.did("workflow")

    def test_watch_waits_and_passes(self, world):
        run = world.a_run(conclusion=None)
        world.runs["notebooks.yml"] = [run]
        world.jobs = [{"name": "Fallback balance", "conclusion": "failure", "html_url": "u"}]
        world.on_sleep = lambda: run.update(status="completed", conclusion="success")
        assert world.release.watch(VERSION) == 0
        assert world.now > 0 and world.said[-1] == "outcome: passed"

    def test_watch_stops_at_the_first_failed_job(self, world):
        world.runs["notebooks.yml"] = [world.a_run(conclusion=None)]
        world.jobs = [{"name": "Execute", "conclusion": "failure", "html_url": "u"}]
        assert world.release.watch(VERSION) == 1
        assert world.now == 0 and world.said[-1] == "outcome: failed"
        assert "failed: notebooks.yml: Execute (failure) u" in world.said

    def test_watch_reports_a_run_that_never_appears(self, world):
        world.runs["notebooks.yml"] = []
        assert world.release.watch(VERSION) == 1
        assert world.said[-1] == "outcome: missing"

    def test_a_few_failed_reads_are_ridden_out(self, world, mod):
        real, failures = world.run, [3]

        def run(argv, timeout):
            if argv[0] == "gh" and failures[0]:
                failures[0] -= 1
                raise mod.CommandError("timed out")
            return real(argv, timeout)

        world.release.run = run
        assert world.release.watch(VERSION) == 0
        failures[0] = 1000
        with pytest.raises(mod.CommandError, match="10 failed reads"):
            world.release.watch(VERSION)


class TestBase:
    @pytest.fixture
    def green(self, world, mod):
        world.runs = {w: [world.a_run(sha=world.base)] for w in mod.MAIN_WORKFLOWS}
        return world

    def test_green(self, green):
        assert green.release.base(None) == 0
        assert green.said[0].startswith(f"commit: {green.base}\n")

    @pytest.mark.parametrize("conclusion", ["failure", None])
    def test_a_red_or_unfinished_run_is_not_green(self, green, conclusion):
        green.runs["docs-tests.yml"] = [green.a_run(sha=green.base, conclusion=conclusion)]
        assert green.release.base(None) == 1

    def test_a_commit_without_runs_of_its_own_is_not_green(self, green):
        # Right after a merge GitHub may still list only the runs of the commit before.
        _git(green.repo, "switch", "-q", "main")
        later = green.commit({"NOTES.md": "x\n"}, "later")
        _git(green.repo, "push", "-q", "origin", "main")
        assert green.release.base(None) == 1
        # Lint runs for every push. The others do not run for this file.
        green.runs["lint.yml"].append(green.a_run(sha=later, run_id=9))
        assert green.release.base(None) == 0

    def test_a_missing_run_for_a_relevant_change_is_not_green(self, green):
        _git(green.repo, "switch", "-q", "main")
        later = green.commit({"diff_diff/mmm.py": "x = 1\n"}, "later")
        _git(green.repo, "push", "-q", "origin", "main")
        for name in ("lint.yml", "rust-test.yml", "docs-tests.yml", "notebooks.yml"):
            green.runs[name].append(green.a_run(sha=later, run_id=9))
        assert green.release.base(None) == 1
        told = [line for line in green.said if "no run yet" in line]
        assert [line.split(":")[0] for line in told] == ["mmm-interop.yml"]
        green.runs["mmm-interop.yml"].append(green.a_run(sha=later, run_id=9))
        assert green.release.base(None) == 0

    def test_an_empty_commit_needs_its_own_lint_run(self, green):
        _git(green.repo, "switch", "-q", "main")
        _git(green.repo, "commit", "-q", "--allow-empty", "-m", "empty")
        _git(green.repo, "push", "-q", "origin", "main")
        assert green.release.base(None) == 1

    def test_an_unreadable_trigger_is_an_error(self, green, mod):
        _git(green.repo, "switch", "-q", "main")
        name = ".github/workflows/rust-test.yml"
        text = (green.repo / name).read_text(encoding="utf-8")
        for form in (f'- "{name}"', f"-\n        '{name}'"):
            later = green.commit({name: text.replace(f"- '{name}'", form)}, "another form")
            with pytest.raises(mod.CommandError, match="cannot be read"):
                mod.triggers_changed(green.run, "rust-test.yml", green.base, later)

    def test_the_last_matching_pattern_decides(self, green, mod):
        name, path = ".github/workflows/rust-test.yml", "tests/test_tracking_files.py"
        text = (green.repo / name).read_text(encoding="utf-8")
        again = text.replace(f"      - '!{path}'\n", f"      - '!{path}'\n      - '{path}'\n")
        since = green.commit({name: again}, "included again")
        later = green.commit({path: "x = 1\n"}, "later")
        assert mod.triggers_changed(green.run, "rust-test.yml", since, later)

    def test_excluded_paths_start_nothing(self, green, mod):
        _git(green.repo, "switch", "-q", "main")
        later = green.commit({"tests/test_tracking_files.py": "x = 1\n"}, "later")
        changed = [
            w for w in mod.MAIN_WORKFLOWS if mod.triggers_changed(green.run, w, green.base, later)
        ]
        assert changed == ["lint.yml", "docs-tests.yml", "tooling-tests.yml"]

    def test_a_commit_from_before_the_script_is_refused(self, green, mod):
        _git(green.repo, "switch", "-q", "main")
        _git(green.repo, "rm", "-q", ".claude/scripts/release.py")
        green.commit({}, "without it")
        _git(green.repo, "push", "-q", "origin", "main")
        with pytest.raises(mod.Refused, match="too old"):
            green.release.base(None)

    def test_only_runs_at_or_before_the_commit_count(self, green, mod):
        _git(green.repo, "switch", "-q", "main")
        later = green.commit({"x": "y"}, "later")
        _git(green.repo, "push", "-q", "origin", "main")
        green.runs["rust-test.yml"].append(green.a_run(sha=later, conclusion="failure", run_id=9))
        assert green.release.base(None) == 1
        assert green.release.base(green.base) == 0
        with pytest.raises(mod.Refused, match="not on origin/main"):
            green.release.base(green.head)


def _upload(world):
    world.tag()
    world.runs.update({"publish.yml": [world.a_run()], "mmm-interop.yml": [world.a_run()]})
    platforms = ("manylinux_2_28_x86_64", "manylinux_2_28_aarch64", "macosx_11_0_arm64")
    world.pypi = {"diff_diff-4.4.0.tar.gz"} | {
        f"diff_diff-4.4.0-cp{py}-cp{py}-{platform}.whl"
        for py in ("311", "312")
        for platform in (*platforms, "win_amd64")
    }
    return world


@pytest.fixture
def uploaded(world):
    return _upload(world)


class TestVerify:
    def test_complete(self, uploaded):
        assert uploaded.release.verify(VERSION) == 0
        assert "files: 9 of 9" in uploaded.said

    def test_waits_for_pypi_then_names_what_is_missing(self, uploaded):
        wheel = "diff_diff-4.4.0-cp312-cp312-win_amd64.whl"
        uploaded.pypi.remove(wheel)
        assert uploaded.release.verify(VERSION) == 1
        assert uploaded.now >= 15 * 60
        assert f"missing on PyPI: {wheel}" in uploaded.said

    def test_failed_upload(self, uploaded):
        uploaded.runs["publish.yml"] = [uploaded.a_run(conclusion="failure")]
        assert uploaded.release.verify(VERSION) == 1
        assert uploaded.said[-1] == "outcome: failed"


class TestMergeBack:
    def test_merges_with_a_merge_commit(self, uploaded):
        # A later label event starts runs that skip everything.
        uploaded.runs["notebooks.yml"].append(uploaded.a_run(conclusion="skipped", run_id=9))
        assert uploaded.release.merge_back(VERSION, 9, uploaded.head) == 0
        (call,) = uploaded.did("pr", "merge")
        assert call[3:] == ["9", "--merge", "--match-head-commit", uploaded.head]

    def test_not_before_the_release(self, world, mod):
        with pytest.raises(mod.Refused, match="not published"):
            world.release.merge_back(VERSION, 9, world.head)

    @pytest.mark.parametrize(
        "change, message",
        [
            (lambda w: w.pypi.clear(), "exactly the expected files"),
            (lambda w: w.pypi.add("extra.whl"), "exactly the expected files"),
            (lambda w: w.runs.update({"publish.yml": []}), "did not succeed"),
            (lambda w: w.runs.update({"mmm-interop.yml": []}), "mmm-interop.yml is missing"),
            (lambda w: w.checks.update({"T / Tests": "pending"}), "Tests is pending"),
            (lambda w: w.checks.update({"T / Tests": "fail"}), "Tests is fail"),
            (lambda w: w.checks.pop(w.mod.CI_GATE), "CI Gate is missing"),
            (lambda w: w.checks.update({w.mod.CI_GATE: "skipping"}), "CI Gate is skipping"),
            (lambda w: w.runs.update({"rust-test.yml": []}), "rust-test.yml is missing"),
            (
                lambda w: w.runs["rust-test.yml"][0].update(pull_requests=[{"number": 8}]),
                "rust-test.yml is missing",
            ),
            (
                lambda w: w.runs["rust-test.yml"][0].update(pull_requests=[]),
                "rust-test.yml is missing",
            ),
            (
                lambda w: w.runs["rust-test.yml"][0].update(
                    head_branch="other", pull_requests=[{"number": 8}, {"number": 9}]
                ),
                "rust-test.yml is missing",
            ),
            (
                lambda w: w.first_checks.append(("T / Tests", "fail")),
                "Tests is fail",
            ),
            (lambda w: w.pr.update(mergeable="CONFLICTING"), "CONFLICTING"),
            (lambda w: w.pr.update(labels=[]), "no label"),
            (lambda w: w.pr.update(number=10), "the release PR is #10"),
            (lambda w: w.pr.update(headRefOid=w.base), "the release PR is #9 at"),
        ],
    )
    def test_refusals(self, uploaded, mod, change, message):
        change(uploaded)
        with pytest.raises(mod.Refused, match=message):
            uploaded.release.merge_back(VERSION, 9, uploaded.head)
        assert not uploaded.did("pr", "merge")

    def test_an_approved_newer_head_must_contain_the_release(self, uploaded, mod):
        uploaded.pr["headRefOid"] = uploaded.base
        with pytest.raises(mod.Refused, match="does not contain the released commit"):
            uploaded.release.merge_back(VERSION, 9, uploaded.base)


@pytest.mark.parametrize(
    "url, name",
    [
        ("https://github.com/o/r.git", "o/r"),
        ("git@github.com:o/r.git", "o/r"),
        ("ssh://git@github.com/o/r.x", "o/r.x"),
        ("https://user@github.com/o/r", "o/r"),
        ("https://notgithub.com/o/r", None),
        ("/tmp/origin.git", None),
        ("https://mirror.test/github.com/o/r", None),
    ],
)
def test_gh_uses_the_repository_of_origin(mod, monkeypatch, url, name):
    result = sys.modules["pr_review_watch"].Result
    seen = []

    class Fake:
        def base(self, commit):
            assert os.environ["GH_HOST"] == "github.com"
            seen.append(os.environ["GH_REPO"])
            return 0

    monkeypatch.setenv("GH_REPO", "other/repo")
    monkeypatch.setenv("GH_HOST", "other.test")
    monkeypatch.setattr(mod, "run_command", lambda argv, timeout: result(0, url + "\n", ""))
    monkeypatch.setattr(mod, "Release", Fake)
    assert mod.main(["base"]) == (0 if name else 1)
    assert seen == ([name] if name else [])


class TestAgainstTheRepository:
    def test_every_check_can_be_started_by_hand(self, mod):
        for check in mod.CHECKS:
            text = (_ROOT / ".github" / "workflows" / check.workflow).read_text(encoding="utf-8")
            triggers = text.split("\non:\n", 1)[1].split("\njobs:\n", 1)[0]
            assert "\n  workflow_dispatch:" in triggers, check.workflow

    def test_the_last_release_would_pass(self, mod):
        """The patterns match the real files, at the version and date they hold now."""
        shown = {}

        def run(argv, timeout):
            result = sys.modules["pr_review_watch"].Result
            if argv[1] == "ls-tree":
                return result(0, "changelog.d/README.md\n", "")
            path = argv[2].split(":", 1)[1]
            shown[path] = (_ROOT / path).read_text(encoding="utf-8")
            return result(0, shown[path], "")

        text = (_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        version = text.split('\nversion: "')[1].split('"')[0]
        date = text.split('\ndate-released: "')[1].split('"')[0]
        assert mod.content_problems(run, version, "HEAD", date) == []
        assert len(mod.release_body(run, version, "HEAD")) > 100

    def test_wheel_platforms_match_the_build(self, mod):
        text = (_ROOT / ".github" / "workflows" / "build-wheels.yml").read_text(encoding="utf-8")
        for name in ("manylinux_2_28", "x86_64", "aarch64", "macos", "windows"):
            assert name in text
        assert len(set(mod.WHEEL_PLATFORMS)) == 4

    def test_the_command_publishes_only_through_the_script(self):
        text = (_ROOT / ".claude" / "commands" / "bump-version.md").read_text(encoding="utf-8")
        for step in ("base", "start", "watch", "publish", "verify", "merge-back"):
            assert f"python3 .claude/scripts/release.py {step}" in text
        for direct in ("gh release create", "gh pr merge", "git tag"):
            assert direct not in text
        ask, publish = text.index("### 8. Ask"), text.index("### 9. Publish")
        assert ask < text.index("**End the turn.**") < publish
        real = "release.py publish --version VERSION --commit COMMIT\n"
        assert text.index(real) > publish
