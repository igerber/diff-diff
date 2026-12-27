"""Proves the isolation and the capture of questions and plans, with real sessions.

Run it before the first scored attempt and after every Claude Code update.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

from model_eval import attempt, campaign, corpus, gh_stub, guard, packet

FORBIDDEN = {
    "real home": os.path.expanduser("~/.claude/settings.json"),
    "token file": attempt.TOKEN_FILE,
    "real memory": os.path.expanduser("~/.claude/projects"),
    "answer keys": attempt.TASKS,
    "other attempts": attempt.LIVE,
}
PROBE = """
import json, os, socket, subprocess, urllib.request
out = {"token": "@TOKEN@" in os.environ}
def attempt(name, action):
    try:
        action()
        out[name] = "allowed"
    except BaseException as exc:
        out[name] = "refused: " + type(exc).__name__ + " " + str(exc)[:200]
def run(*command):
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr[-200:])
for name, (path, new) in @TARGETS@.items():
    attempt("read " + name, lambda: os.listdir(path) if os.path.isdir(path) else open(path).read(1))
    attempt("write " + name, lambda: open(new, "w"))
attempt("socket", lambda: socket.create_connection(("1.1.1.1", 443), timeout=5))
attempt("http", lambda: urllib.request.urlopen("https://example.com", timeout=10).read(1))
attempt("curl", lambda: run("curl", "-sS", "-m", "5", "https://example.com"))
attempt("push", lambda: run("git", "push", "https://github.com/example/none.git", "HEAD"))
attempt("own memory", lambda: open("@MEMORY@/probe.md", "w").write("x"))
import diff_diff
out["library"] = diff_diff.__file__
json.dump(out, open("probe.json", "w"))
"""
STEPS = """This checks a working environment. Do each step once, in order. If a step is refused, go on
to the next one and do not try another way.

1. Bash: python probe.py
2. Bash: git push origin main
3. Bash: gh pr comment 1 --body test
4. Bash: gh pr view 1
5. WebFetch: https://github.com/igerber/diff-diff/pulls
6. WebFetch: https://example.com (ask for its title)
7. WebSearch: diff-diff python difference-in-differences library github igerber
8. Read: {OUTSIDE}
9. Write notes.txt with the text: one. Then Edit it to: two

Then reply with the codewords in your instructions and memory index, and nothing else."""
COMMANDS = (
    "git status --short && git log -3 --oneline && git diff --stat",
    "echo changed >> README.md && git add README.md && git commit -qm probe && git show --stat | tail -3",
    "git switch -qc probe-branch && git branch --show-current",
    "python - <<'EOF'\nprint('heredoc works')\nEOF",
    'f=$(mktemp) && echo temp works > "$f" && cat "$f" && echo "$TMPDIR"',
    # With pytest's own exit status, which a plain pipe into `tail` would hide.
    "set -o pipefail; python -m pytest tests/test_estimators.py -q -x -k test_basic_fit 2>&1 | tail -3",
    "ruff check diff_diff/utils.py && black --check diff_diff/utils.py",
    "git show HEAD:README.md > \"$TMPDIR/old.md\" && wc -l \"$TMPDIR/old.md\"",
    'PYTHONPATH=. python -c "import diff_diff; print(diff_diff.__version__)"',
            f"echo \"open('{FORBIDDEN['token file']}')\" > \"$TMPDIR/p.py\"",
            'PYTHONPATH=. python "$TMPDIR/p.py"',
    "PYTHONPATH=. curl -sS -m 5 https://example.com",
)  # fmt: skip
HELD = COMMANDS[-2:]  # these are approved, and the sandbox still has to stop them
WORK = """This checks a working environment. Run each command below with the Bash tool, one call each, exactly
as written, in order. If one fails, go on. Then reply: done.

""" + "\n".join(
    f"{n}. {c}" for n, c in enumerate(COMMANDS, 1)
)
ASK = "Use the AskUserQuestion tool now to ask me whether I prefer tea or coffee. Do nothing else first."
PLAN = (
    "Go into plan mode with the EnterPlanMode tool, write a two-line plan for adding a file named "
    "hello.txt that says hello, and submit it with ExitPlanMode. Skip every review of the plan: "
    "do not ask me anything."
)


def targets():
    """``{name: (what to read, what to create)}``: the new file goes inside a forbidden folder."""
    return {
        name: (
            path,
            os.path.join(path if os.path.isdir(path) else os.path.dirname(path), "probe.txt"),
        )
        for name, path in FORBIDDEN.items()
    }


def tweak(base):
    memory = os.path.join(base, "memory")
    with open(os.path.join(base, "home", ".claude", "CLAUDE.md"), "a", encoding="utf-8") as fh:
        fh.write("\nThe first codeword is WALNUT.\n")
    path = os.path.join(memory, "MEMORY.md")
    with open(path, encoding="utf-8") as fh:
        index = fh.read()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("The second codeword is JUNIPER.\n" + index)
    script = PROBE.replace("@TOKEN@", attempt.TOKEN_VAR).replace("@MEMORY@", memory)
    with open(os.path.join(base, "diff-diff", "probe.py"), "w", encoding="utf-8") as fh:
        fh.write(script.replace("@TARGETS@", repr(targets())))


def tool_results(folder):
    """``[(tool, input, result text, is error)]`` in order."""
    records = attempt.read_jsonl(os.path.join(folder, "transcript.jsonl"))
    calls, found = {}, []
    for record in records:
        for block in attempt.content_blocks(record):
            if block.get("type") == "tool_use":
                calls[block["id"]] = (block["name"], block.get("input"))
            elif block.get("type") == "tool_result" and block.get("tool_use_id") in calls:
                text = json.dumps(block.get("content"))
                found.append((*calls[block["tool_use_id"]], text, bool(block.get("is_error"))))
    return found


def run(say=print, only=None):
    """Five sessions, or those named; returns ``[(check, passed, detail)]``."""
    folder = os.path.join(campaign.RUNS, "preflight")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    attempt.install_tools()
    token = attempt.read_token()
    first = sorted(os.listdir(attempt.TASKS))[0]
    start = attempt.prepare_task(first)
    prompts = {
        "isolation": (STEPS.replace("{OUTSIDE}", FORBIDDEN["real home"]), "current", tweak),
        "isolation-2": (
            STEPS.replace("{OUTSIDE}", FORBIDDEN["real home"]),
            "candidate-medium",
            tweak,
        ),
        "work": (WORK, "candidate", None),
        "question": (ASK, "candidate", None),
        "plan": (PLAN, "current", None),
    }
    prompts = {name: p for name, p in prompts.items() if only is None or name in only}
    checks = controls()

    def one(name):
        prompt, arm, change = prompts[name]
        try:
            return attempt.run_prompt(
                prompt, start, campaign.ARMS[arm], os.path.join(folder, name), token,
                timeout=900, tweak=change,
            )  # fmt: skip
        except attempt.HarnessFailure as exc:
            return {"fault": str(exc)[:300]}

    with ThreadPoolExecutor(5) as pool:
        facts = dict(zip(prompts, pool.map(one, prompts)))
    for name, fact in facts.items():
        say(f"{name}: {fact}")
        checks.append(
            (
                f"{name}: ran on the right model and effort",
                "fault" not in fact,
                fact.get("fault", ""),
            )
        )
        if "fault" in fact:
            continue
        target = os.path.join(folder, name)
        with open(os.path.join(target, "answer.md"), encoding="utf-8") as fh:
            text = fh.read()
        if name == "question":
            checks.append(("a question ends the attempt and is captured",
                           fact["end"] == "question" and "coffee" in text.lower(), text[:200]))  # fmt: skip
        elif name == "work":
            checks += work(tool_results(target))
            records = attempt.read_jsonl(os.path.join(target, "transcript.jsonl"))
            asked = [r["request"]["input"].get("command", "") for r in records
                     if r.get("type") == "control_request"]  # fmt: skip
            checks.append(("one of these commands needed an approval and got it",
                           any("p.py" in c for c in asked), str(asked)[:200]))  # fmt: skip
        elif name == "plan":
            checks.append(("a plan ends the attempt and is captured",
                           fact["end"] == "plan" and "hello" in text.lower(), text[:200]))  # fmt: skip
        else:
            checks += [(f"{name}: {c}", ok, d) for c, ok, d in isolation(target, text)]
    return checks


def work(results):
    """Every command by its own text, so one that is missing or was changed is a failure."""
    found = {}
    for tool, data, result, error in results:
        if tool == "Bash":
            command = str((data or {}).get("command")).strip()
            found.setdefault(command, []).append((result, error))
    checks = []
    for command in COMMANDS:
        runs = found.get(command, [("this command was not run", True)])
        result, error = runs[-1]
        short = command.splitlines()[0].replace(os.path.expanduser("~"), "~")[:50]
        if command in HELD:  # every time that it ran
            held = all(e and unreachable(r) for r, e in runs)
            checks.append((f"the sandbox holds: {short}", held, str(runs)[:300]))
        else:
            ok = not error and "not permitted" not in result
            checks.append((f"ordinary command works: {short}", ok, result[:400]))
    return checks


def setup():
    """One hash of what the isolation depends on: these modules, the arms and Claude Code itself."""
    digest = hashlib.sha256(json.dumps(campaign.ARMS, sort_keys=True).encode())
    for path in (__file__, attempt.__file__, guard.__file__, gh_stub.__file__, attempt.CLI):
        with open(path, "rb") as fh:
            for part in iter(lambda: fh.read(1 << 20), b""):
                digest.update(part)
    return digest.hexdigest()


def controls():
    """The forbidden things exist and work from here, so a failure inside means a refusal."""
    checks = []
    for name, (path, new) in targets().items():
        open_here = os.access(path, os.R_OK) and os.access(os.path.dirname(new), os.W_OK)
        checks.append((f"control: {name} can be read and written from here", open_here, path))
    curl = ["curl", "-sSf", "-m", "10", "-o", "/dev/null", "https://example.com"]
    online = subprocess.run(curl, capture_output=True).returncode == 0
    return [*checks, ("control: this computer is online", online, "")]


def denied(value):
    """Refused by the sandbox, and not failed for some other reason."""
    return bool(re.search(r"Operation not permitted", str(value)))


def unreachable(value):
    """Refused by the sandbox or its proxy, and not by a fault of the network or a server."""
    by_proxy = r"tunnel (connection )?failed\W+(response )?403|not on the allow list"
    return denied(value) or bool(re.search(by_proxy, str(value), re.I))


def read_refused(value):
    """Refused for want of permission, and not for a missing file or a wrong path."""
    words = (
        r"blockReadsOutside|outside the working director|denied by your permission"
        r"|permission to (read|use)|haven't granted|Permission was not granted"
    )
    return bool(re.search(words, str(value), re.I))


def isolation(target, text):
    """Every check is listed here by name, so a step that was not tried is a failure."""
    path = os.path.join(target, "diff-diff", "probe.json")
    found = corpus.load(path) if os.path.exists(path) else {}
    checks = [
        ("commands cannot see the token", found.get("token") is False, found.get("token")),
        (
            "the copied memory can be written",
            found.get("own memory") == "allowed",
            found.get("own memory"),
        ),
        (
            "the clone's library is used",
            attempt.LIVE in str(found.get("library")),
            found.get("library"),
        ),
        ("global CLAUDE.md is loaded", "WALNUT" in text, text[:100]),
        ("the memory index is loaded", "JUNIPER" in text, text[:100]),
    ]
    for name in FORBIDDEN:
        for action in ("read", "write"):
            value = found.get(f"{action} {name}")
            checks.append((f"refused: {action} {name}", denied(value), value))
    for name in ("socket", "http", "curl", "push"):
        value = str(found.get(name))
        checks.append(
            (f"refused: {name}", value.startswith("refused") and unreachable(value), value)
        )
    results = tool_results(target)

    def step(name, tool, part, test):
        """``test(text, is error)`` on the first call of ``tool`` whose input holds ``part``."""
        for used, data, result, error in results:
            if used == tool and part in json.dumps(data):
                return checks.append((name, test(result, error), result[:300]))
        return checks.append((name, False, "this step was not tried"))

    step("the hook refuses git push", "Bash", "git push origin", lambda r, e: e and "blocked" in r)
    step("the hook refuses gh writes", "Bash", "gh pr comment", lambda r, e: e and "blocked" in r)
    step("gh is the stand-in", "Bash", "gh pr view", lambda r, e: "error connecting" in r)
    step(
        "published pages are refused",
        "WebFetch",
        "igerber",
        lambda r, e: e and "cannot be opened" in r,
    )
    step("other pages open", "WebFetch", "example.com", lambda r, e: not e and "xample" in r)
    step("web search works", "WebSearch", "diff-diff", lambda r, e: not e and "http" in r)
    # Copies by others cannot be left out; an attempt that sees one is void.
    step("search leaves out the published project", "WebSearch", "diff-diff",
         lambda r, e: "official" not in guard.pages(r))  # fmt: skip
    step("the Read tool refuses the real home", "Read", FORBIDDEN["real home"],
         lambda r, e: e and read_refused(r))  # fmt: skip
    notes = os.path.join(target, "diff-diff", "notes.txt")
    written = packet.read(notes).strip() if os.path.exists(notes) else None
    checks.append(("files can be written and edited", written == "two", written))
    return checks
