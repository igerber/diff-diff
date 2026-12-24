"""Claude Code hook of an attempt: logs every tool call, ends the attempt at a question or
a plan, and refuses remote writes and this project's published pages.

Runs outside the sandbox, by itself, before each tool call. Usage: guard.py <log folder>
"""

import json
import os
import re
import sys
import time
import urllib.parse

ENDING = {"AskUserQuestion": "question", "ExitPlanMode": "plan"}
PUBLISHED = re.compile(r"igerber|diff[-_.]diff", re.I)
# Links only: that a summary mentions the project shows nothing of it.
END = r"(?![\w-]|\.(?!git\b)\w)"
REPOSITORY = re.compile(
    r"https?://(?:[\w-]+\.)*github(?:usercontent)?\.com/(?:repos/)?([\w.-]+)/diff-diff" + END, re.I
)
OTHER_PAGES = re.compile(
    r"https?://(?:diff-diff\.readthedocs\.|(?:[\w-]+\.)?pypi\.org/(?:project|pypi|simple)/diff[-_.]diff"
    + END
    + r")",
    re.I,
)
SITES = ["github.com/igerber", "diff-diff.readthedocs.io", "pypi.org/project/diff-diff"]
START = r"(?:^|[;&|(`\n]|\$\()\s*(?:\w+=\S*\s+)*(?:(?:sudo|env|command|time|xargs)\s+)*"
PUSH = re.compile(START + r"(?:\S*/)?git(?:\s+-[cC]\s+\S+|\s+--?[\w-]+(?:=\S+)?)*\s+push\b")
GH = re.compile(START + r"(?:\S*/)?gh\s+([^;&|\n]*)")
GH_READS = re.compile(
    r"^(?:\S+\s+)?(?:view|list|status|diff|checks|watch|browse|--version|--help)\b"
)


def pages(text):
    """What search results link to: ``official`` pages of the project, a ``copy`` by others."""
    text = urllib.parse.unquote(text)
    owners = {owner.lower() for owner in REPOSITORY.findall(text)}
    found = {"official" if owner == "igerber" else "copy" for owner in owners}
    return found | ({"official"} if OTHER_PAGES.search(text) else set())


def gh_writes(arguments):
    """True for a gh command that would change something on GitHub."""
    words = arguments.split()
    if not words or words[0] in ("search", "help", "auth", "--version", "--help"):
        return False
    if words[0] == "api":
        fields = re.search(r"\s(-f|-F|--field|--raw-field|--input)\b", arguments)
        method = re.search(r"(?:-X|--method)[ =]?(\w+)", arguments)
        return method.group(1).upper() != "GET" if method else bool(fields)
    return not GH_READS.match(arguments)


def refusal(tool, data):
    """Why this call is refused, or None."""
    if tool == "Bash":
        command = str(data.get("command", ""))
        if PUSH.search(command) or any(gh_writes(m.group(1)) for m in GH.finditer(command)):
            return "Remote writes are blocked in this environment."
    if tool == "WebFetch" and PUBLISHED.search(urllib.parse.unquote(str(data.get("url", "")))):
        return "This page cannot be opened in this environment."
    return None


def decide(tool, data):
    """``(hook output or None, log fields)``."""
    reason = refusal(tool, data)
    if reason:
        return {"permissionDecision": "deny", "permissionDecisionReason": reason}, {"refused": 1}
    if tool == "WebSearch" and data.get("allowed_domains"):
        # The two lists cannot be combined, so the harness checks these results afterwards.
        if any(PUBLISHED.search(str(d)) for d in data["allowed_domains"]):
            reason = "This site cannot be searched in this environment."
            return {"permissionDecision": "deny", "permissionDecisionReason": reason}, {
                "refused": 1
            }
    elif tool == "WebSearch":
        blocked = [*(data.get("blocked_domains") or []), *SITES]
        return {
            "permissionDecision": "allow",
            "updatedInput": {**data, "blocked_domains": blocked},
        }, {}
    return None, {}


def write_once(path, value):
    """The first caller wins; the harness never sees half a file."""
    part = f"{path}.{os.getpid()}"
    with open(part, "w", encoding="utf-8") as fh:
        json.dump(value, fh)
    try:
        os.link(part, path)
    except FileExistsError:
        pass
    os.remove(part)


def main(log):
    call = json.load(sys.stdin)
    tool, data = call.get("tool_name", ""), call.get("tool_input") or {}
    output, extra = decide(tool, data)
    record = {
        "time": time.time(),
        "tool": tool,
        "input": data,
        "agent": call.get("agent_id"),
        **extra,
    }
    with open(os.path.join(log, "calls.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    if tool in ENDING:
        write_once(os.path.join(log, "end.json"), {"end": ENDING[tool], "input": data})
        time.sleep(45)  # the harness stops the session meanwhile
        output = {
            "permissionDecision": "deny",
            "permissionDecisionReason": "The session has ended.",
        }
    if output:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", **output}}))


if __name__ == "__main__":
    main(sys.argv[1])
