"""Tests for .github/workflows/claim-issue.yml: ``/claim`` and ``/unclaim`` on an issue.

The workflow's own script runs in ``node`` against a fake GitHub. Skipped when the workflow is absent
(installed distribution, or CI's copy of ``tests/`` alone). Without ``node`` the script tests skip on
a developer's machine and fail in CI.
"""

import copy
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import textwrap

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _on_it_cases import CASES, ISSUE, OWNER, REPO, connection, links, pr  # noqa: E402

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_WORKFLOW = _ROOT / ".github" / "workflows" / "claim-issue.yml"
pytestmark = pytest.mark.skipif(not _WORKFLOW.exists(), reason="claim-issue.yml not found")

ME = "newcomer"
NUMBER = ISSUE


def _script(text):
    """The dedented text of the workflow's one ``script: |`` block (no PyYAML in the test deps)."""
    (match,) = re.finditer(r"^( *)script: \|\n((?:\1 +.*\n|\s*\n)+)", text, re.MULTILINE)
    return textwrap.dedent(match.group(2))


# Runs the script as actions/github-script does, and prints the calls that change something.
_HARNESS = """
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const calls = [];
const change = (name) => async (args) => {
  calls.push([name, args]);
  return { data: { assignees: input.assignable && args.assignees
    ? args.assignees.map((login) => ({ login })) : [] } };
};
const listForRepo = () => {};
const github = {
  rest: { issues: {
    createComment: change('comment'), addAssignees: change('assign'),
    removeAssignees: change('unassign'), listForRepo,
    get: async () => ({ data: { assignees: input.issue.assignees.nodes } }),
  } },
  paginate: async (route, args) => {
    if (route !== listForRepo || args.assignee !== input.login || args.state !== 'open'
      || args.labels !== 'backlog') throw new Error('unexpected list');
    if (input.fail === 'list') throw new Error('HTTP 502');
    return input.held;
  },
  graphql: async (query, variables) => {
    if (variables.number !== input.number) throw new Error('unexpected issue');
    if (input.fail === 'issue') throw new Error('HTTP 502');
    return { repository: { issue: input.issue } };
  },
};
const context = {
  repo: { owner: input.owner, repo: input.repo },
  payload: { issue: { number: input.number },
    comment: { body: input.body, user: { login: input.login } } },
};
const core = { info() {}, warning() {} };
new AsyncFunction('github', 'context', 'core', input.script)(github, context, core)
  .then(() => console.log(JSON.stringify(calls)))
  .catch((error) => { console.error(error); process.exit(1); });
"""


def _issue(**over):
    issue = {
        "state": "OPEN",
        "author": {"login": OWNER},
        "labels": connection({"name": "backlog"}, {"name": "priority: low"}),
        "assignees": connection(),
        **links(),
    }
    issue.update(over)
    return issue


def _labels(*names):
    return connection(*({"name": name} for name in names))


@pytest.fixture
def comment():
    """``comment(body, issue)`` returns ``[(call, arguments)]``."""
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI"):
            pytest.fail("node is missing in CI: tooling-tests.yml and rust-test.yml must set it up")
        pytest.skip("node not installed")

    def run(body="/claim", issue=None, held=(), assignable=True, fail=""):
        owner, repo = REPO.split("/")
        given = {
            "script": _script(_WORKFLOW.read_text(encoding="utf-8")),
            "owner": owner,
            "repo": repo,
            "number": NUMBER,
            "login": ME,
            "body": body,
            "issue": issue or _issue(),
            "held": list(held),
            "assignable": assignable,
            "fail": fail,
        }
        done = subprocess.run(
            [node, "-e", _HARNESS],
            input=json.dumps(given),
            capture_output=True,
            encoding="utf-8",
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        return [(name, args) for name, args in json.loads(done.stdout)]

    return run


def _refused(calls):
    """The one reply of a refused claim."""
    ((name, args),) = calls
    assert name == "comment" and args["body"].startswith(f"@{ME} ")
    assert args["issue_number"] == NUMBER
    return args["body"]


def test_claim_assigns_and_welcomes(comment):
    assign, reply = comment()
    assert assign[0] == "assign" and assign[1]["assignees"] == [ME]
    assert assign[1]["issue_number"] == NUMBER
    assert reply[0] == "comment"
    for text in ("this issue is yours", "#contributing-a-fix", f"Fixes #{NUMBER}", "/unclaim"):
        assert text in reply[1]["body"]
    assert "within a week" in reply[1]["body"] and "two weeks" in reply[1]["body"]


@pytest.mark.parametrize("body", ["/claim  ", "/claim\r\nI would like to try this"])
def test_only_the_first_line_counts(comment, body):
    assert comment(body)[0][0] == "assign"


@pytest.mark.parametrize("body", ["/claimed", "/claim this", "/claim-it", "/unclaimed"])
def test_other_words_do_nothing(comment, body):
    assert comment(body) == []


@pytest.mark.parametrize(
    "over, text",
    [
        ({"state": "CLOSED"}, "closed"),
        ({"labels": _labels("bug")}, "backlog"),
        ({"author": {"login": "someone"}}, "backlog"),
        ({"author": None}, "backlog"),
        ({"labels": _labels("backlog", "blocked")}, "waits for something"),
        ({"labels": _labels("backlog", "priority: high")}, "high-priority"),
        ({"assignees": connection({"login": "other"})}, "already working"),
        ({"assignees": connection({"login": ME.upper()})}, "already yours"),
    ],
)
def test_refused(comment, over, text):
    assert text in _refused(comment(issue=_issue(**over)))


@pytest.mark.parametrize("name", CASES)
def test_someone_is_on_it(comment, name):
    lists, numbers = CASES[name]
    calls = comment(issue=_issue(**copy.deepcopy(lists)))
    if numbers == []:
        assert calls[0][0] == "assign"
    elif numbers is None:
        assert "could not check" in _refused(calls)
    else:
        reply = _refused(calls)
        assert re.findall(r"#(\d+)", reply.split("[How")[0]) == [str(n) for n in numbers]


def test_ones_own_pull_request_is_no_obstacle(comment):
    lists = links(closing=[pr(5, ME)], mentions=[pr(5, ME)])
    assert comment(issue=_issue(**lists))[0][0] == "assign"


def test_one_claim_at_a_time(comment):
    assert "#40" in _refused(comment(held=[{"number": 40}]))
    # A pull request assigned to the person is not a claim.
    assert comment(held=[{"number": 41, "pull_request": {}}])[0][0] == "assign"


@pytest.mark.parametrize("fail", ["list", "issue"])
def test_failed_lookup_assigns_nobody(comment, fail):
    assert "could not check" in _refused(comment(fail=fail))


@pytest.mark.parametrize("part", ["labels", "assignees", "closing", "mentions"])
def test_incomplete_list_assigns_nobody(comment, part):
    issue = _issue()
    issue[part]["pageInfo"]["hasNextPage"] = True
    assert "could not check" in _refused(comment(issue=issue))


def test_assignment_that_github_ignores_is_not_a_welcome(comment):
    calls = comment(assignable=False)
    assert [name for name, _ in calls] == ["assign", "comment"]
    assert "did not let me assign you" in calls[1][1]["body"]


def test_unclaim_releases_only_the_commenter(comment):
    issue = _issue(assignees=connection({"login": ME}, {"login": "other"}))
    unassign, reply = comment("/unclaim", issue)
    assert unassign[0] == "unassign" and unassign[1]["assignees"] == [ME]
    assert "you are no longer assigned" in reply[1]["body"]


def test_unclaim_of_someone_elses_issue(comment):
    issue = _issue(assignees=connection({"login": "other"}))
    assert "not assigned to you" in _refused(comment("/unclaim", issue))


def test_workflow_can_do_very_little():
    text = _WORKFLOW.read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert re.findall(r"^on:\n((?:  .*\n)+)", code, re.MULTILINE) == [
        "  issue_comment:\n    types: [created]\n"
    ]
    # One permissions block, at the top, with exactly these two entries.
    assert code.count("permissions:") == 1
    block = re.search(r"^permissions:\n((?:  .*\n)+)", code, re.MULTILINE).group(1)
    assert block.split("\n")[:-1] == ["  issues: write", "  pull-requests: read"]
    uses = re.findall(r"uses: (\S+)", code)
    assert len(uses) == 1 and re.fullmatch(r"actions/github-script@[0-9a-f]{40}", uses[0])
    assert "secrets." not in code and not re.search(r"^\s*(- )?run:", code, re.MULTILINE)
    assert "${{" not in _script(text)
    # The same pin as the AI review workflow.
    assert uses[0] in (_WORKFLOW.parent / "ai_pr_review.yml").read_text(encoding="utf-8")
    condition = code[code.index("    if: >-") : code.index("    runs-on:")]
    assert "github.event.issue.pull_request == null" in condition
    assert "github.event.comment.user.type != 'Bot'" in condition


def test_all_claims_take_turns_and_none_is_dropped():
    """One queue for all issues: per issue, one person's two claims would run side by side."""
    text = _WORKFLOW.read_text(encoding="utf-8")
    block = re.search(r"^    concurrency:\n((?:      .*\n)+)", text, re.MULTILINE).group(1)
    assert [line.strip() for line in block.splitlines()] == [
        "group: claim-issue",
        "cancel-in-progress: false",
        "queue: max",
    ]
