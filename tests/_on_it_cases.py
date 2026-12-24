"""Cases of the "someone is on it" rule: which open pull requests make an issue taken.

The rule exists twice, in Python (``prs_on_it`` in .claude/scripts/backlog.py) and in JavaScript
(.github/workflows/claim-issue.yml, which runs without a checkout). ``test_backlog.py`` and
``test_claim_workflow.py`` both run these cases.
"""

OWNER = "igerber"
REPO = f"{OWNER}/diff-diff"
ISSUE = 12  # the issue that the cases are about


def pr(number, author="helper", state="OPEN", repo=REPO, body=""):
    """A pull request as GraphQL returns it. ``author=None`` is a deleted account."""
    return {
        "number": number,
        "state": state,
        "body": body,
        "author": author and {"login": author},
        "repository": {"nameWithOwner": repo},
    }


def connection(*nodes, more=False):
    return {"nodes": list(nodes), "pageInfo": {"hasNextPage": more}}


def links(closing=(), mentions=(), more=False):
    """The two lists of an issue that the rule reads. ``None`` in ``mentions`` is an issue."""
    events = [{"source": item or {}} for item in mentions]
    return {
        "closing": connection(*closing),
        "mentions": connection(*events, more=more),
    }


# name: (lists of the issue, PR numbers that count, None when it could not be checked)
CASES = {
    "nothing": (links(), []),
    "closing PR of a contributor": (links(closing=[pr(5)]), [5]),
    "closing PR of the owner": (links(closing=[pr(5, OWNER)]), [5]),
    "contributor's PR that only mentions it": (links(mentions=[pr(5)]), [5]),
    "owner's PR that only mentions it": (links(mentions=[pr(5, OWNER)]), []),
    "owner's PR that is part of it": (
        links(mentions=[pr(5, OWNER, body="x\n\nPart of #12.")]),
        [5],
    ),
    "owner's PR with the full name": (
        links(mentions=[pr(5, OWNER, body=f"part of {REPO}#12")]),
        [5],
    ),
    "owner's PR that is part of others": (
        links(mentions=[pr(5, OWNER, body="Part of #123, part of a/b#12, see #12")]),
        [],
    ),
    "owner's PR without a text": (links(mentions=[pr(5, OWNER, body=None)]), []),
    "owner's login in other case": (links(mentions=[pr(5, OWNER.upper())]), []),
    "mention in another repository": (links(mentions=[pr(5, repo="someone/else")]), []),
    "closed and merged PRs": (links(mentions=[pr(5, state="CLOSED"), pr(6, state="MERGED")]), []),
    "mention in an issue": (links(mentions=[None]), []),
    "PR of a deleted account": (links(mentions=[pr(5, None)]), [5]),
    "same PR closes and mentions": (links(closing=[pr(5)], mentions=[pr(5), pr(7)]), [5, 7]),
    "list cut off, nothing found": (links(more=True), None),
    "list cut off, one found": (links(mentions=[pr(5)], more=True), [5]),
}
