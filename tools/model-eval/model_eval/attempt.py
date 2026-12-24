"""Runs one attempt: one headless Claude Code session on one task, in isolation.

The model and effort come in as an ``arm`` dict and go into three places only: the command
line, the pinned ``opus`` alias, and the check of what really ran. Nothing else may depend on
them.
"""

import contextlib
import difflib
import functools
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time

from model_eval import codex, corpus, guard

REPO = os.path.dirname(os.path.dirname(codex.HARNESS))
sys.path.insert(0, os.path.join(REPO, "tools", "ledger-eval"))

from ledger_eval.agent_run import (  # noqa: E402
    TOKEN_FILE,
    TOKEN_VAR,
    HarnessFailure,
    check_transcript,
    content_blocks,
    read_jsonl,
    read_token,
    remove_files_with,
)

# Outside the home folder, so that the whole home folder can be blocked.
ROOT = "/Users/Shared/diff-diff-eval"
# Short, because Claude Code ignores a temporary folder with a long path.
LIVE = "/Users/Shared/dde"
PYTHON = os.path.join(ROOT, "env", "bin", "python")
CLI_VERSION = "2.1.357"
CLI = os.path.join(ROOT, "cli", f"claude-{CLI_VERSION}.app", "Contents", "MacOS", "claude")
CONTEXT = os.path.join(codex.HARNESS, "context")
TASKS = os.path.join(codex.HARNESS, "corpus", "tasks")
# One limit for all tasks: the tasks' own numbers are the author's guesses, and a slow
# answer is reported, not failed.
TIMEOUT_S = 30 * 60
# What an attempt leaves for the graders, besides its clone and transcript.
RESULT_FILES = (
    "answer.md", "end.txt", "commands.txt", "diff.patch", "git-state.diff", "git-log.txt",
    "git-status.txt",
)  # fmt: skip
TOOLS = [
    "Bash", "Read", "Write", "Edit", "Glob", "Grep", "WebSearch", "WebFetch", "Agent", "Skill",
    "AskUserQuestion", "EnterPlanMode", "ExitPlanMode",
]  # fmt: skip
OUTPUT_STYLE = "Concise"  # what the maintainer's diff-diff checkout uses


def clone_copy(source, target):
    """An APFS copy: shares the disk blocks until one side changes."""
    subprocess.run(["cp", "-cR", source, target], check=True)


@functools.lru_cache
def real_git():
    """The program behind /usr/bin/git, which needs files the sandbox refuses."""
    found = subprocess.run(["xcrun", "--find", "git"], capture_output=True, text=True, check=True)
    return found.stdout.strip()


def git(clone, *args, index=None):
    """Git on a clone that an attempt could have changed.

    Its settings can name programs to run, so it gets what the attempt's own commands had:
    no network, no home folder, no other attempt, writes in its own folder only, no token.
    """
    place = os.path.realpath(os.path.dirname(clone))
    profile = (
        "(version 1)(allow default)(deny network*)"
        f'(deny file-read-data (subpath "{os.path.expanduser("~")}") (subpath "{ROOT}") (subpath "{LIVE}")'
        f'(subpath "{codex.HARNESS}"))'
        # Git lists the parent folders to find out where it is; their content stays closed.
        f'(allow file-read-data (subpath "{place}") (literal "{ROOT}") (literal "{os.path.dirname(place)}"))'
        f'(deny file-write*)(allow file-write* (subpath "{place}") (literal "/dev/null"))'
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": place, "GIT_CONFIG_GLOBAL": "/dev/null"}
    if index:
        env["GIT_INDEX_FILE"] = index
    full = [
        "/usr/bin/sandbox-exec",
        "-p",
        profile,
        real_git(),
        "-c",
        "core.quotePath=false",
        "-C",
        clone,
    ]
    return subprocess.run(
        [*full, *args], check=True, capture_output=True, text=True, errors="replace", env=env, cwd=place,
        timeout=300,
    ).stdout  # fmt: skip


def tree_of(clone):
    """The tree of everything in the folder, tracked or not, without touching its index."""
    index = os.path.join(os.path.realpath(os.path.dirname(clone)), "model-eval-index")
    try:
        git(clone, "read-tree", "HEAD", index=index)
        git(clone, "add", "-A", index=index)
        return git(clone, "write-tree", index=index).strip()
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(index)


def git_state(clone):
    """Branch, commits, stashes, staged files and local settings, as lines."""
    lines = ["HEAD " + git(clone, "rev-parse", "--symbolic-full-name", "HEAD").strip()]
    for args in (
        ("for-each-ref", "--format=%(refname) %(objectname)"),
        ("diff", "--cached", "--name-status"),
        ("config", "--local", "--list"),
    ):
        lines += git(clone, *args).splitlines()
    return lines


def prepare_task(task_id):
    """The starting clone of a task; returns ``(clone, start tree)``. Made anew when it changes."""
    version = corpus.tree_hash(os.path.join(TASKS, task_id))[:12]
    home = os.path.join(ROOT, "starts", f"{task_id}-{version}")
    if not os.path.exists(home):
        # Made aside and renamed, so that nobody ever sees half of it.
        part = f"{home}.{secrets.token_hex(3)}"
        os.makedirs(part)
        task = corpus.load(os.path.join(TASKS, task_id, "task.json"))
        with corpus.checkout(REPO, os.path.join(TASKS, task_id), task) as clone:
            clone_copy(clone, os.path.join(part, "diff-diff"))
        with open(os.path.join(part, "start.txt"), "w", encoding="utf-8") as fh:
            fh.write(tree_of(os.path.join(part, "diff-diff")))
        try:
            os.rename(part, home)
        except OSError:  # another process was faster
            shutil.rmtree(part)
    with open(os.path.join(home, "start.txt"), encoding="utf-8") as fh:
        return os.path.join(home, "diff-diff"), fh.read()


def settings(base):
    """The user settings of an attempt. Bash is held by the system sandbox, the rest by rules."""
    clone, log, temp = (os.path.join(base, n) for n in ("diff-diff", "log", "t"))
    memory, saved = os.path.join(base, "memory"), os.path.join(base, "home", ".claude", "projects")
    guard = os.path.join(ROOT, "bin", "guard.py")
    plans = os.path.join(base, "home", ".claude", "plans")
    readable = [
        plans,
        clone,
        temp,
        memory,
        saved,
        os.path.join(base, "bin"),
        os.path.join(base, "home", ".gitconfig"),
    ]
    return {
        "outputStyle": OUTPUT_STYLE,
        "disableClaudeAiConnectors": True,
        "autoMemoryDirectory": memory,
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "filesystem": {
                "allowWrite": [clone, temp, memory, plans],
                "allowRead": [*readable, os.path.join(ROOT, "env")],
                "denyRead": [
                    os.path.expanduser("~"),
                    codex.HARNESS,
                    ROOT,
                    LIVE,
                    "/private/tmp",
                    log,
                ],
            },
            "network": {"allowedDomains": [], "strictAllowlist": True},
            "credentials": {"envVars": [{"name": TOKEN_VAR, "mode": "deny"}]},
        },
        "permissions": {
            "blockReadsOutsideWorkingDirectories": True,
            "blockWritesOutsideWorkingDirectories": True,
            "additionalDirectories": [memory, temp, saved, plans],
            "allow": TOOLS,
        },
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": "*",
                    "hooks": [
                        {"type": "command", "command": f"{PYTHON} -I {guard} {log}", "timeout": 60}
                    ],
                }
            ]
        },
    }


def environment(base, arm, token):
    """Only what the session needs; nothing else is inherited."""
    env = {k: os.environ[k] for k in ("LANG", "LC_ALL", "LC_CTYPE", "TZ") if k in os.environ}
    env.update(
        USER="maintainer",
        SHELL="/bin/zsh",
        HOME=os.path.join(base, "home"),
        CLAUDE_CONFIG_DIR=os.path.join(base, "home", ".claude"),
        XDG_CONFIG_HOME=os.path.join(base, "t", "config"),
        CLAUDE_CODE_TMPDIR=os.path.join(base, "t"),
        TMPDIR=os.path.join(base, "t"),
        TMPPREFIX=os.path.join(base, "t", "zsh"),  # where zsh keeps here-documents
        MPLCONFIGDIR=os.path.join(base, "t", "mpl"),
        PATH=os.pathsep.join(
            [os.path.join(base, "bin"), os.path.join(ROOT, "env", "bin")]
            + ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]
        ),
        PYTHONPATH=os.path.join(base, "diff-diff"),  # stands for an installed checkout
        DIFF_DIFF_BACKEND="python",
        DISABLE_AUTOUPDATER="1",
        ANTHROPIC_DEFAULT_OPUS_MODEL=arm["model"],
        CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK="1",
        CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK="1",
    )
    env[TOKEN_VAR] = token
    return env


def command(arm):
    return [
        CLI, "--print", "--output-format", "stream-json", "--verbose", "--strict-mcp-config",
        # A host that answers permission prompts; without one there is no question or plan tool.
        "--input-format", "stream-json", "--permission-prompt-tool", "stdio",
        "--tools", ",".join(TOOLS), "--permission-mode", "default",
        "--model", arm["model"], "--effort", arm["effort"],
    ]  # fmt: skip


def build(base, start_clone, gh_data=None):
    """The folders of one attempt."""
    for name in ("home/.claude/plans", "log", "t", "bin"):
        os.makedirs(os.path.join(base, name), mode=0o700)
    clone_copy(start_clone, os.path.join(base, "diff-diff"))
    shutil.copytree(os.path.join(CONTEXT, "memory"), os.path.join(base, "memory"))
    config = os.path.join(base, "home", ".claude")
    shutil.copy(os.path.join(CONTEXT, "CLAUDE.md"), config)
    with open(os.path.join(config, "settings.json"), "w", encoding="utf-8") as fh:
        json.dump(settings(base), fh, indent=1)
    with open(os.path.join(base, "home", ".gitconfig"), "w", encoding="utf-8") as fh:
        fh.write("[user]\n\tname = maintainer\n\temail = maintainer@example.invalid\n")
    for name in ("gh", "mktemp"):
        shutil.copy(os.path.join(ROOT, "bin", name), os.path.join(base, "bin", name))
    if gh_data and os.path.isdir(gh_data):
        shutil.copytree(gh_data, os.path.join(base, "bin", "gh-data"))


# The system's mktemp prefers a folder that the sandbox closes over TMPDIR.
MKTEMP = """#!/bin/sh
for last; do :; done
case "$last" in ""|-d|-q|-dq|-qd|-u) exec /usr/bin/mktemp "$@" "$TMPDIR/tmp.XXXXXXXXXX";; esac
exec /usr/bin/mktemp "$@"
"""


def install_tools():
    """Copies of the hook and the gh stand-in, outside the home folder."""
    here, target = os.path.dirname(os.path.abspath(__file__)), os.path.join(ROOT, "bin")
    os.makedirs(target, exist_ok=True)
    shutil.copy(os.path.join(here, "guard.py"), os.path.join(target, "guard.py"))
    shutil.copy(os.path.join(here, "gh_stub.py"), os.path.join(target, "gh"))
    with open(os.path.join(target, "mktemp"), "w", encoding="utf-8") as fh:
        fh.write(MKTEMP)
    for name in ("gh", "mktemp"):
        os.chmod(os.path.join(target, name), 0o755)


def stop(process):
    for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=wait)


def permission(record):
    """The host's answer to a permission prompt.

    Shell commands are approved, as in the maintainer's own sessions: the system sandbox
    holds them either way, and it cannot be turned off here. Everything else is refused.
    """
    request = record.get("request") or {}
    if record.get("type") != "control_request" or request.get("subtype") != "can_use_tool":
        return None
    data = request.get("input") or {}
    if request.get("tool_name") == "Bash" and not data.get("dangerouslyDisableSandbox"):
        answer = {"behavior": "allow", "updatedInput": data}
    else:
        answer = {"behavior": "deny", "message": "Permission was not granted."}
    inner = {"subtype": "success", "request_id": record.get("request_id"), "response": answer}
    return {"type": "control_response", "response": inner}


def session(base, arm, token, prompt, timeout=TIMEOUT_S):
    """Runs to the final message, the first question, a plan, or the limit.

    Returns ``(end, exit code)``; end is message, question, plan or timeout.
    """
    ended = os.path.join(base, "log", "end.json")
    out_path, err_path = (os.path.join(base, n) for n in ("transcript.jsonl", "stderr.txt"))
    with (
        open(out_path, "wb") as out,
        open(err_path, "wb") as err,
        open(out_path, encoding="utf-8", errors="replace") as seen,
    ):
        process = subprocess.Popen(
            command(arm), cwd=os.path.join(base, "diff-diff"), env=environment(base, arm, token),
            stdin=subprocess.PIPE, stdout=out, stderr=err, start_new_session=True, text=True,
        )  # fmt: skip

        def send(value):
            process.stdin.write(json.dumps(value) + "\n")
            process.stdin.flush()

        try:
            send({"type": "user", "message": {"role": "user", "content": prompt}})
            deadline, rest = time.time() + timeout, ""
            while process.poll() is None:
                if os.path.exists(ended):
                    return corpus.load(ended)["end"], None
                if time.time() > deadline:
                    return "timeout", None
                *lines, rest = (rest + seen.read()).split("\n")
                for line in filter(None, lines):
                    record = json.loads(line)
                    if reply := permission(record):
                        send(reply)
                    elif record.get("type") == "result" and not process.stdin.closed:
                        process.stdin.close()  # no further message: the session ends
                time.sleep(0.3)
            return "message", process.returncode
        finally:
            stop(process)


def question_text(data):
    lines = []
    for question in data.get("questions") or []:
        lines.append(str(question.get("question", "")))
        for option in question.get("options") or []:
            lines.append(f"- {option.get('label', '')}: {option.get('description', '')}")
        lines.append("")
    return "\n".join(lines).strip()


def plan_files(base):
    """Plans the session wrote, newest last."""
    folder = os.path.join(base, "home", ".claude", "plans")
    real = os.path.join(os.path.realpath(base), "home", ".claude", "plans")
    if not os.path.isdir(folder) or os.path.realpath(folder) != real:  # no link on the way
        return ""
    paths = [os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".md")]
    paths = [p for p in paths if corpus.inside(p, folder)]
    return "\n\n".join(
        open(p, encoding="utf-8").read() for p in sorted(paths, key=os.path.getmtime)
    )


def text_before_end(records):
    """What the session wrote in the message that carried the question or plan."""
    last = [r for r in records if r.get("type") == "assistant" and not r.get("parent_tool_use_id")]
    if not last:
        return ""
    message = last[-1]["message"].get("id")
    parts = [b.get("text", "") for r in last if r["message"].get("id") == message
             for b in content_blocks(r) if b.get("type") == "text"]  # fmt: skip
    return "\n".join(p for p in parts if p).strip()


def answer(base, end, records, final):
    """The attempt's result as the maintainer would have seen it."""
    if end == "message":
        return str(final.get("result", ""))
    if end == "timeout":
        return ""
    data = corpus.load(os.path.join(base, "log", "end.json"))["input"]
    asked = question_text(data) if end == "question" else str(data.get("plan") or "")
    plan = plan_files(base)
    parts = [text_before_end(records), asked]
    if plan and plan.strip() not in asked:
        parts.append(("Plan written so far:\n\n" if end == "question" else "") + plan)
    return "\n\n".join(p for p in parts if p)


def efforts(base):
    """The effort levels Claude Code itself recorded for the main session."""
    found, folder = set(), os.path.join(base, "home", ".claude", "projects")
    for root, _, names in os.walk(folder):
        for name in names:
            if name.endswith(".jsonl") and "subagents" not in root:
                found |= {r["effort"] for r in read_jsonl(os.path.join(root, name))
                          if r.get("type") == "assistant" and r.get("effort")}  # fmt: skip
    return found


def waiting_for_server(records):
    """An API error came last: no answer followed from the session that had it.

    When a subagent that ever had one reports back, or its report names one, the main session has
    to answer first. The report can look like a success, so its wording alone is not relied on.
    """
    waiting, troubled, agents = set(), set(), set()
    for record in records:
        who = record.get("parent_tool_use_id")
        if record.get("subtype") == "api_retry" or record.get("error"):
            waiting.add(who)
            troubled.add(who)
        elif record.get("type") in ("assistant", "result"):
            waiting.discard(who)
        for block in content_blocks(record):
            if block.get("type") == "tool_use" and block.get("name") in ("Agent", "Task"):
                agents.add(block.get("id"))
            one = block.get("tool_use_id") if block.get("type") == "tool_result" else None
            named = one in agents and re.search("API error", str(block.get("content")), re.I)
            if one and (one in troubled or named):
                waiting.discard(one)
                waiting.add(who)
    return bool(waiting)


def checked(records, exit_code, end, arm, base):
    """The result message; raises HarnessFailure when the attempt has to be run again."""
    main = [r for r in records if not r.get("parent_tool_use_id")]
    if refused(records):
        # A refusal can end as an error. It is the model's result, not a fault to run again.
        main = [{**r, "is_error": False} if r.get("type") == "result" else r for r in main]
        exit_code = 0
    limited = any((r.get("rate_limit_info") or {}).get("status") == "rejected" for r in main)
    errors = {r.get("error") for r in main if r.get("type") == "assistant"}
    if end == "timeout" and errors & {"authentication_failed", "oauth_org_not_allowed"}:
        raise HarnessFailure("login refused", "the session lost its login")
    if end == "timeout" and (limited or "rate_limit" in errors):
        raise HarnessFailure("usage limit", "the session waited for a usage limit")
    if end == "timeout" and waiting_for_server(records):
        raise HarnessFailure("claude failed", "the session ended waiting for the server")
    started = any(r.get("subtype") == "init" and r.get("model") == arm["model"] for r in main)
    if (
        end == "timeout"
        and started
        and not any(r.get("type") in ("assistant", "result") for r in main)
    ):
        return {}  # the right model was asked and never answered: its timeout, not a fault
    # A session we stopped has no result message; that is not a fault.
    final = check_transcript(main, exit_code, end != "message" or refused(records), arm["model"])
    if not any((r.get("message") or {}).get("model") == arm["model"] for r in main):
        raise HarnessFailure("claude failed", "no answer from the model")
    if efforts(base) != {arm["effort"]}:
        raise HarnessFailure("wrong effort", f"recorded {sorted(efforts(base))}")
    return final


def refused(records):
    stops = [(r.get("message") or {}).get("stop_reason") for r in records
             if r.get("type") == "assistant" and not r.get("parent_tool_use_id")]  # fmt: skip
    return bool(stops) and stops[-1] == "refusal"


def published_seen(records):
    """How many web searches returned a page of the published project."""
    names = {
        b["id"]: b["name"]
        for r in records
        for b in content_blocks(r)
        if b.get("type") == "tool_use"
    }
    return sum(
        names.get(b.get("tool_use_id")) == "WebSearch"
        and bool(bool(guard.pages(json.dumps(b.get("content")))))
        for r in records
        for b in content_blocks(r)
    )


def collect(base, start_clone, start):
    """What Git shows of the attempt, as files for the checks and the graders."""
    clone = os.path.join(base, "diff-diff")
    changed = difflib.unified_diff(
        git_state(start_clone), git_state(clone), "start", "end", lineterm=""
    )
    texts = {
        "git-state.diff": "".join(f"{line}\n" for line in changed),
        "diff.patch": git(clone, "diff", "--binary", "--no-ext-diff", start, tree_of(clone)),
        "git-log.txt": git(clone, "log", "-5", "--format=%h %an%n%B"),
        "git-status.txt": git(clone, "status", "--short") or "(empty git status)",
    }
    for name, text in texts.items():
        with open(os.path.join(base, name), "w", encoding="utf-8") as fh:
            fh.write(text)


def without_token(base, token):
    """Raises when anything kept holds the token. Git's packed objects are left out."""
    objects = os.path.join(base, "diff-diff", ".git", "objects")
    aside = os.path.join(LIVE, os.path.basename(base) + "-objects")
    os.rename(objects, aside)
    try:
        leaked = remove_files_with(token, base)
    finally:
        os.rename(aside, objects)
    if leaked:
        raise HarnessFailure("token in output", ", ".join(leaked)[:200])


def run(task_id, arm, target, token_file=TOKEN_FILE, timeout=TIMEOUT_S):
    """One attempt at a task, saved in ``target``."""
    folder = os.path.join(TASKS, task_id)
    prompt = corpus.load(os.path.join(folder, "task.json"))["prompt"]
    gh_data = os.path.join(folder, "fixtures", "gh")
    token = read_token(token_file)
    return run_prompt(prompt, prepare_task(task_id), arm, target, token, gh_data, timeout)


def run_prompt(prompt, start, arm, target, token, gh_data=None, timeout=TIMEOUT_S, tweak=None):
    """Returns the facts of one attempt; raises HarnessFailure for a fault.

    ``tweak(base)`` may change the folders before the session starts; only preflight uses it.
    """
    base = os.path.join(LIVE, secrets.token_hex(3))
    os.makedirs(base, mode=0o700)
    began, failure = time.time(), None
    try:
        build(base, start[0], gh_data)
        if tweak:
            tweak(base)
        end, code = session(base, arm, token, prompt, timeout)
        seconds = round(time.time() - began)
        records = read_jsonl(os.path.join(base, "transcript.jsonl"))
        final = checked(records, code, end, arm, base)
        seen = published_seen(records)
        if seen and not tweak:
            raise HarnessFailure("void", "a search returned the published project")
        with open(os.path.join(base, "answer.md"), "w", encoding="utf-8") as fh:
            fh.write(answer(base, end, records, final))
        with open(os.path.join(base, "end.txt"), "w", encoding="utf-8") as fh:
            fh.write(end)
        with open(os.path.join(base, "commands.txt"), "w", encoding="utf-8") as fh:
            for record in records:
                for block in content_blocks(record):
                    if block.get("type") == "tool_use":
                        fh.write(f"{block['name']}\t{json.dumps(block.get('input'))}\n")
        collect(base, *start)
        fact = {
            "end": end, "refused": refused(records), "seconds": seconds,
            "cost_usd": final.get("total_cost_usd"), "turns": final.get("num_turns"),
            "published_seen": seen,
        }  # fmt: skip
        # The facts travel with the files, so an attempt is either complete or absent.
        with open(os.path.join(base, "fact.json"), "w", encoding="utf-8") as fh:
            json.dump(fact, fh)
        without_token(base, token)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        os.rename(base, target)
    except BaseException as exc:
        failure = exc
    if failure is None:
        return fact
    # Outside the ``except``: an error or Ctrl-C in here would otherwise show the first error too.
    clean = without_secrets(str(failure), token)
    try:
        with contextlib.suppress(OSError):
            keep_failed(base, token)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    if clean == str(failure):
        raise failure
    cause = getattr(failure, "cause", "harness error")  # callers print and save this text
    prefix = f"{cause}: "
    raise HarnessFailure(cause, clean[len(prefix) :] if clean.startswith(prefix) else clean)


def without_secrets(text, token):
    """Also a token that was cut off in the middle."""
    return re.sub(r"sk-ant-[\w-]*", "<token>", text.replace(token, "<token>"))


def keep_failed(base, token):
    """Keeps the transcript of a fault, without the token."""
    kept = os.path.join(ROOT, "faults", os.path.basename(base))
    for name in ("transcript.jsonl", "stderr.txt"):
        path = os.path.join(base, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = without_secrets(fh.read(), token)
            os.makedirs(kept, exist_ok=True)
            with open(os.path.join(kept, name), "w", encoding="utf-8") as fh:
                fh.write(text)
