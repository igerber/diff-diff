"""Tests for the AI review of a PR from a fork (.github/workflows/ai_pr_review.yml).

They run the workflow's own scripts: the JavaScript in ``node`` against a fake GitHub, the shell steps in
``bash`` on a small repository. Skipped without the workflow (installed distribution, or CI's copy of
``tests/`` alone) and on Windows. Without ``node``, those tests skip on a developer's machine and fail in CI.
"""

import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import textwrap

import pytest

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_WORKFLOW = _ROOT / ".github" / "workflows" / "ai_pr_review.yml"
_SCRIPTS = _ROOT / ".claude" / "scripts"
pytestmark = pytest.mark.skipif(
    not _WORKFLOW.exists() or not _SCRIPTS.exists() or os.name == "nt",
    reason="needs a checkout and a POSIX shell",
)

REPO = "owner/repo"
HEAD, OTHER, BASE, MAIN, MERGE_BASE = (char * 40 for char in "abcde")
RUN_ID = 4711
BOT = "github-actions[bot]"


def _step(name):
    text = _WORKFLOW.read_text(encoding="utf-8")
    (block,) = re.findall(
        rf"^      - name: {re.escape(name)}\n((?:        .*\n|\s*\n)+)", text, re.MULTILINE
    )
    return block


def _body(name, key):
    """The dedented text of a step's ``script: |`` or ``run: |``."""
    (match,) = re.finditer(rf"^( *){key}: \|\n((?:\1 +.*\n|\s*\n)+)", _step(name), re.MULTILINE)
    return textwrap.dedent(match.group(2))


def _module(name):
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_HARNESS = """
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
Object.assign(process.env, input.env || {});
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const result = { outputs: {}, calls: [], failed: null };
const change = (name) => async (args) => { result.calls.push([name, args]); };
const listComments = () => {};
const github = {
  rest: {
    pulls: { get: async ({ pull_number }) => {
      if (pull_number !== 7) throw new Error('unexpected PR');
      return { data: input.pr };
    } },
    repos: { compareCommitsWithBasehead: async ({ basehead }) => {
      result.calls.push(['compare', basehead]);
      return { data: { merge_base_commit: { sha: input.mergeBase } } };
    } },
    issues: { listComments, createComment: change('create'), updateComment: change('update') },
  },
  paginate: async (route) => {
    if (route !== listComments) throw new Error('unexpected list');
    return input.comments;
  },
};
const core = { setOutput: (k, v) => { result.outputs[k] = v; }, notice() {}, info() {} };
new AsyncFunction('github', 'context', 'core', input.script)(github, input.context, core)
  .catch((error) => { result.failed = error.message; })
  .then(() => console.log(JSON.stringify(result)));
"""


def _node(**given):
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI"):
            pytest.fail("node is missing in CI: tooling-tests.yml and rust-test.yml must set it up")
        pytest.skip("node not installed")
    done = subprocess.run(
        [node, "-e", _HARNESS],
        input=json.dumps(given),
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


# Which PR is reviewed ----------------------------------------------------------------


def _pr(fork=True, **over):
    pr = {
        "title": "Fix x",
        "body": "Fixes #1",
        "state": "open",
        "base": {"sha": BASE, "ref": "main"},
        "head": {"sha": HEAD, "ref": "fix", "repo": {"full_name": "them/repo" if fork else REPO}},
    }
    pr.update(over)
    return pr


def _resolve(pr, comment=f"/ai-review {HEAD}", event="issue_comment"):
    payload = {"repository": {"default_branch": "main"}}
    if event == "issue_comment":
        payload.update(issue={"number": 7}, comment={"body": comment})
    else:
        payload["pull_request"] = {"number": 7}
        if event == "pull_request_review_comment":
            payload["comment"] = {"body": comment}
    owner, repo = REPO.split("/")
    return _node(
        script=_body("Resolve PR number + metadata", "script"),
        context={
            "repo": {"owner": owner, "repo": repo},
            "payload": payload,
            "eventName": event,
            "sha": MAIN,
        },
        pr=pr,
        mergeBase=MERGE_BASE,
    )


@pytest.mark.parametrize("comment", [f"/ai-review {HEAD}", f"/ai-review {HEAD}\r\n"])
def test_a_fork_is_reviewed_at_the_commit_the_comment_names(comment):
    result = _resolve(_pr(), comment)
    assert result["failed"] is None
    out = result["outputs"]
    assert (out["is_fork"], out["head_sha"], out["head_repo_full_name"]) == (
        "true",
        HEAD,
        "them/repo",
    )
    # Compared with where the branch left `main`; prompt and scripts from `main` as it is now.
    assert (out["base_sha"], out["tools_sha"]) == (MERGE_BASE, MAIN)
    assert result["calls"] == [["compare", f"{MAIN}...{HEAD}"]]


@pytest.mark.parametrize(
    "comment",
    [
        "/ai-review",
        f"/ai-review {HEAD[:12]}",
        f"/ai-review {HEAD} please",
        f"/ai-review {HEAD}\nthanks",
        f"/ai-review  {HEAD}",
        f"/ai-review-now {HEAD}",
    ],
)
def test_a_fork_needs_exactly_one_full_commit(comment):
    result = _resolve(_pr(), comment)
    assert "must be exactly" in result["failed"] and result["outputs"] == {}


@pytest.mark.parametrize(
    "over, reason",
    [
        ({"state": "closed"}, "not open"),
        ({"base": {"sha": BASE, "ref": "release"}}, "default branch"),
        ({"head": {"sha": HEAD, "ref": "fix", "repo": None}}, "deleted"),
        ({"head": {"sha": OTHER, "ref": "fix", "repo": {"full_name": "them/repo"}}}, OTHER),
    ],
)
def test_a_fork_that_is_refused(over, reason):
    result = _resolve(_pr(**over))
    assert reason in result["failed"] and result["outputs"] == {}


@pytest.mark.parametrize("event", ["pull_request", "pull_request_review_comment"])
def test_only_a_comment_on_the_pr_itself_starts_a_forks_review(event):
    result = _resolve(_pr(), event=event)
    assert "comment on the PR itself" in result["failed"] and result["outputs"] == {}


@pytest.mark.parametrize("event", ["pull_request", "pull_request_review_comment", "issue_comment"])
@pytest.mark.parametrize("state", ["open", "closed"])
def test_our_own_prs_need_no_commit(event, state):
    result = _resolve(_pr(fork=False, state=state), "/ai-review again, please", event)
    assert result["failed"] is None
    # From the PR's base, not `context.sha`: on `pull_request` that is GitHub's test merge.
    assert result["calls"] == [["compare", f"{BASE}...{HEAD}"]]
    assert result["outputs"] == {
        "number": 7,
        "title": "Fix x",
        "body": "Fixes #1",
        "base_sha": MERGE_BASE,
        "tools_sha": BASE,
        "head_sha": HEAD,
        "head_repo_full_name": REPO,
        "state": state,
        "is_fork": "false",
    }


# The comment -------------------------------------------------------------------------


def _post(event="issue_comment", action="created", fork=True, comments=(), text="## Findings"):
    owner, repo = REPO.split("/")
    env = {"PR_NUMBER": "7", "HEAD_SHA": HEAD, "IS_FORK": str(fork).lower()}
    env.update(CODEX_FINAL_MESSAGE=text, GITHUB_RUN_ID=str(RUN_ID), GITHUB_RUN_ATTEMPT="2")
    result = _node(
        script=_body("Post PR comment (new on every event except initial open)", "script"),
        context={
            "repo": {"owner": owner, "repo": repo},
            "payload": {"action": action},
            "eventName": event,
            "actor": "maintainer",
        },
        env=env,
        comments=list(comments),
    )
    if not text.strip():
        return result
    assert result["failed"] is None
    ((call, args),) = result["calls"]
    return call, args


def test_the_review_of_a_fork_tells_the_contributor_what_it_is():
    marked = {"id": 1, "user": {"login": BOT}, "body": "<!-- ai-pr-review:codex:auto -->"}
    call, args = _post(comments=[marked])
    assert call == "create" and args["issue_number"] == 7
    assert "You do not need to act on it" in args["body"] and "rerun**" not in args["body"]
    assert args["body"].endswith("## Findings")
    watch = _module("pr_review_watch")
    comment = {"id": 2, "user": {"login": BOT}, "updated_at": "2", "body": args["body"]}
    run = {"id": RUN_ID, "run_attempt": 2}
    assert watch.find_fork_review([comment], HEAD, run) is comment
    assert watch.find_fork_review([comment], HEAD, dict(run, id=RUN_ID + 1)) is None
    assert watch.find_fork_review([comment], HEAD, dict(run, run_attempt=1)) is None
    assert watch.find_fork_review([comment], OTHER, run) is None
    assert watch.find_fork_review([dict(comment, user={"login": "x"})], HEAD, run) is None


@pytest.mark.parametrize("text", ["", " \n"])
def test_a_review_without_text_fails_the_job(text):
    result = _post(text=text)
    assert "no text" in result["failed"] and result["calls"] == []


def test_the_first_review_of_our_own_pr_updates_only_the_bots_comment():
    marker = "<!-- ai-pr-review:codex:auto -->"
    copied = {"id": 1, "user": {"login": "someone"}, "body": f"quote: {marker}"}
    ours = {"id": 2, "user": {"login": BOT}, "body": marker}
    opened = {"event": "pull_request", "action": "opened", "fork": False}
    assert _post(**opened, comments=[copied])[0] == "create"
    call, args = _post(**opened, comments=[copied, ours])
    assert call == "update" and args["comment_id"] == 2
    assert "You do not need to act" not in args["body"] and "rerun" not in args["body"]


def test_a_rerun_on_our_own_pr_says_so():
    call, args = _post(event="pull_request", action="synchronize", fork=False)
    assert call == "create" and "AI review rerun** (requested by @maintainer)" in args["body"]


# The files a fork may not change -----------------------------------------------------


@pytest.fixture
def repo(tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "PYTHONSAFEPATH": "1",
    }

    def git(*words):
        ident = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
        done = subprocess.run(
            ["git", *ident, *words], cwd=folder, env=env, check=True, capture_output=True
        )
        return done.stdout.decode().strip()

    git("init", "-q")
    for path in ("src/a.py", ".claude/old.md"):
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text("one\n" * 20)
    git("add", "-A")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")

    def check(base_sha=base):
        git("add", "-A")
        git("commit", "-qm", "change", "--allow-empty")
        # The list goes to a fixed path under /tmp: give this test its own.
        script = _body("Refuse files of a fork that steer the review", "run")
        assert script.count("/tmp/changed_files") == 2
        script = script.replace("/tmp/changed_files", str(tmp_path / "changed_files"))
        return subprocess.run(
            ["bash", "-e", "-c", script],
            cwd=folder,
            env={**env, "BASE_SHA": base_sha, "HEAD_SHA": git("rev-parse", "HEAD")},
            capture_output=True,
            encoding="utf-8",
        )

    check.folder, check.git = folder, git
    return check


def test_an_ordinary_pr_passes_the_file_check(repo):
    (repo.folder / "src/a.py").write_text("two\n")
    (repo.folder / "docs.github.md").write_text("x\n")
    done = repo()
    assert (done.returncode, done.stderr) == (0, "")


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/x.yml",
        ".claude/settings.json",
        "sub/.codex/config.toml",
        ".agents/skills/x",
        "AGENTS.md",
        "docs/agents.override.md",
        "sub/Claude.md",
        ".mcp.json",
        "sub/.gitattributes",
        ".github\nx/AGENTS.md",
        "é/AGENTS.md",
        "package.json",
        ".npmrc",
    ],
)
def test_a_file_that_steers_the_review_stops_it(repo, path):
    (repo.folder / path).parent.mkdir(parents=True, exist_ok=True)
    (repo.folder / path).write_text("x\n")
    done = repo()
    assert done.returncode != 0 and "obey" in done.stderr


def test_moving_or_deleting_such_a_file_stops_it_too(repo):
    repo.git("mv", ".claude/old.md", "src/new.md")
    assert "obey: '.claude/old.md'" in repo().stderr


@pytest.mark.parametrize("path", ["docs/tutorials/01.ipynb", "docs/tutorials", "x"])
def test_a_link_stops_it(repo, path):
    (repo.folder / path).parent.mkdir(parents=True, exist_ok=True)
    (repo.folder / path).symlink_to("/etc/passwd")
    done = repo()
    assert done.returncode != 0 and "symbolic link" in done.stderr


def test_an_early_match_in_a_long_list_stops_it(repo):
    (repo.folder / ".agents").write_text("x\n")
    (repo.folder / "many").mkdir()
    for i in range(3000):
        (repo.folder / "many" / f"a-rather-long-file-name-{i:06}.txt").touch()
    assert repo().returncode != 0


def test_a_list_that_cannot_be_made_or_is_empty_stops_it(repo):
    assert repo(base_sha=OTHER).returncode != 0
    assert repo(base_sha=repo.git("rev-parse", "HEAD~1")).returncode != 0


def test_the_file_pattern_is_the_one_triage_uses():
    script = _body("Refuse files of a fork that steer the review", "run")
    assert f'r"{_module("contrib_pr")._AGENT_FILE.pattern}"' in script


# The title of the run ----------------------------------------------------------------


def _title(body, association="OWNER", on_pr=True, event="issue_comment"):
    """Evaluate the workflow's ``run-name``; GitHub shows the PR's title when it is blank."""
    text = _WORKFLOW.read_text(encoding="utf-8")
    expr = re.search(r"^run-name: >-\n  \$\{\{(.*?)\}\}$", text, re.MULTILINE | re.DOTALL).group(1)
    values = {
        "github.event.issue.pull_request": "{}" if on_pr else None,
        "github.event.issue.number": 7,
        "github.event.comment.id": 55,
        "github.event.comment.body": body,
        "github.event.comment.author_association": association,
        "github.event_name": event,
    }
    names = {f"v{i}": value for i, value in enumerate(values.values())}
    for i, name in enumerate(values):
        expr = expr.replace(name, f"v{i}")
    expr = " ".join(expr.split()).replace("&&", "and").replace("||", "or").replace("null", "None")
    functions = {
        "startsWith": lambda value, prefix: value.startswith(prefix),
        "contains": lambda items, item: item in items,
        "fromJSON": json.loads,
        "format": lambda form, *args: form.format(*args),
    }
    return eval(expr, {"__builtins__": {}}, {**functions, **names})


@pytest.mark.parametrize("ending", ["", "\r\n"])
def test_the_watcher_finds_the_run_by_the_title_the_workflow_gives_it(ending):
    watch = _module("pr_review_watch")
    text = f"/ai-review {HEAD}{ending}"
    run = {"id": 1, "conclusion": None, "display_title": _title(text)}

    def gh(argv, timeout):
        assert "/ai_pr_review.yml/runs?event=issue_comment&" in argv[-1]
        return watch.Result(0, json.dumps([{"workflow_runs": [run]}]), "")

    def request(number):
        return watch.fetch_fork_request(gh, {"number": number, "createdAt": "2"}, [])

    assert request(7) == (55, text, run)
    assert request(77) == (None, "", None)


@pytest.mark.parametrize(
    "over",
    [
        {"association": "NONE"},
        {"body": "thanks!"},
        {"on_pr": False},
        {"event": "pull_request_review_comment"},
    ],
)
def test_other_runs_keep_githubs_title(over):
    assert _title(**{"body": f"/ai-review {HEAD}", **over}).strip() == ""
