"""How each vendor's program is started for a review, and how its transcript is read.

Every program runs with its own sandbox off, because ours holds it (``contain``), and without
web search, connectors, project instructions, hooks, memory and subagents.
"""

import dataclasses
import json
import os
import re

from cross_lab import contain, toolbox, usage

LIMIT = re.compile(r"(session|weekly|usage|opus|5-hour|rate) limit|limit reached|quota", re.I)


@dataclasses.dataclass
class Found:
    """What a transcript says."""

    text: str = ""
    models: set = dataclasses.field(default_factory=set)
    efforts: set = dataclasses.field(default_factory=set)
    requests: list = dataclasses.field(default_factory=list)  # token counts, as in `usage`
    complete: bool = False  # the counts cover the whole review
    calls: list = dataclasses.field(default_factory=list)  # (tool, command, output, succeeded)
    refused: list = dataclasses.field(default_factory=list)
    errors: list = dataclasses.field(default_factory=list)
    limit: bool = False
    tools: list = None  # the tools that the model was offered, where that is reported


def records(text):
    found = []
    for line in text.splitlines():
        try:
            one = json.loads(line)
        except ValueError:
            continue
        if isinstance(one, dict):
            found.append(one)
    return found


# --------------------------------------------------------------------------- #
# Codex
# --------------------------------------------------------------------------- #

CODEX_OFF = (
    "apps", "plugins", "remote_plugin", "plugin_sharing", "hooks", "multi_agent", "skill_search",
    "tool_suggest", "goals", "image_generation", "browser_use", "browser_use_external",
    "browser_use_full_cdp_access", "computer_use", "in_app_browser", "in_app_local_automation",
    "in_app_updates", "daemon_auto_start", "worktrees", "shell_snapshot", "workspace_dependencies",
    "memories",
)  # fmt: skip


class Codex:
    mode = "codex"
    # By default it asks the keychain service for certificates, which the sandbox closes.
    env = {"SSL_CERT_FILE": "/private/etc/ssl/cert.pem"}

    @staticmethod
    def argv(arm, base):
        settings = {
            "model_reasoning_effort": arm["effort"],
            "web_search": "disabled",
            "approval_policy": "never",
            # A login shell would put the system's folders in front of ours.
            "allow_login_shell": False,
            "project_doc_max_bytes": 0,  # no AGENTS.md
            "agents.enabled": False,  # the feature switch does not cover this model
            "check_for_update_on_startup": False,
            "cli_auth_credentials_store": "file",
        }
        argv = [
            toolbox.program("codex"),
            "exec",
            "--json",
            "--ignore-user-config",
            "--ignore-rules",
        ]
        argv += ["--model", arm["model"], "--sandbox", "danger-full-access"]
        for name, value in settings.items():
            argv += ["-c", f"{name}={json.dumps(value)}"]
        for name in CODEX_OFF:
            argv += ["-c", f"features.{name}=false"]
        return [*argv, "-o", f"{base}/out/last.txt", "-"]

    @staticmethod
    def watch(line):
        """A reason to stop, for a call that leaves the computer."""
        for one in records(line):
            kind = (one.get("item") or {}).get("type")
            if kind in ("web_search", "mcp_tool_call", "collab_tool_call"):
                return f"the model used {kind}"
        return None

    @staticmethod
    def sessions(base):
        """The program's own record, which has the model, the effort and every request."""
        found = contain.names(base, "home/.codex/sessions", ".jsonl")
        return {name: contain.collect(base, name) for name in found}

    @staticmethod
    def read(stdout, sessions, last):
        found = Found(text=(last or "").strip())
        for one in records(stdout):
            item = one.get("item") or {}
            if one.get("type") == "item.completed" and item.get("type") == "command_execution":
                output, code = item.get("aggregated_output") or "", item.get("exit_code")
                found.calls.append(("shell", item.get("command") or "", output, code == 0))
            elif one.get("type") == "turn.completed":
                found.complete = True
            elif one.get("type") in ("turn.failed", "error"):
                error = one.get("error")
                found.errors.append(
                    str(one.get("message") or (error or {}).get("message") or error)
                )
        for one in (r for text in sessions.values() for r in records(text or "")):
            data = one.get("payload") or {}
            if one.get("type") == "turn_context":
                found.models.add(data.get("model"))
                found.efforts.add(data.get("effort"))
            elif data.get("type") == "token_count" and data.get("info"):
                found.requests.append(usage.codex(data["info"].get("last_token_usage") or {}))
            elif data.get("type") == "additional_tools":
                found.tools = sorted({*(found.tools or []), *_codex_tools(data.get("tools"))})
        found.limit = any(LIMIT.search(e) for e in found.errors)
        if found.complete:  # it reconnected by itself, and the turn then ended well
            found.errors, found.limit = [], False
        return found


def _codex_tools(tools, prefix=""):
    """Names of the tools; those inside ``exec`` are listed as headings in its description."""
    for one in tools or []:
        name = prefix + str(one.get("name"))
        if one.get("tools"):
            yield from _codex_tools(one["tools"], name + ".")
            continue
        yield name
        for inner in re.findall(r"^### `(\w+)`", one.get("description") or "", re.M):
            yield f"{name}.{inner}"


# --------------------------------------------------------------------------- #
# Claude Code
# --------------------------------------------------------------------------- #

CLAUDE_TOOLS = ("Bash", "Read", "Glob", "Grep")


class Claude:
    mode = "claude"
    env = {
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        # Another model must not answer in its place.
        "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1",
        "CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK": "1",
    }

    @staticmethod
    def argv(arm, base):
        settings = {
            "sandbox": {"enabled": False},
            "permissions": {"allow": list(CLAUDE_TOOLS)},
        }
        return [
            toolbox.program("claude"), "--print", "--output-format", "stream-json", "--verbose",
            "--safe-mode", "--strict-mcp-config", "--disable-slash-commands",
            "--tools", ",".join(CLAUDE_TOOLS), "--permission-mode", "dontAsk",
            "--model", arm["model"], "--effort", arm["effort"],
            "--settings", json.dumps(settings),
        ]  # fmt: skip

    @staticmethod
    def _blocks(record):
        message = record.get("message")  # a plain text in a record of a refused call
        content = message.get("content") if isinstance(message, dict) else None
        return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []

    @classmethod
    def watch(cls, line):
        for one in records(line):
            for block in cls._blocks(one):
                name = str(block.get("name"))
                if block.get("type") in ("tool_use", "server_tool_use") and re.search(
                    r"web|^mcp__|^Task$|^Agent$", name, re.I
                ):
                    return f"the model used {name}"
        return None

    @staticmethod
    def sessions(base):
        found = contain.names(base, "home/.claude/projects", ".jsonl")
        return {name: contain.collect(base, name) for name in found}

    @classmethod
    def read(cls, stdout, sessions, last):
        found, open_calls, results = Found(), {}, []
        for one in records(stdout):
            if one.get("type") == "system" and one.get("subtype") == "init":
                found.tools = [*one.get("tools", []), *map(str, one.get("mcp_servers", []))]
            if one.get("type") == "assistant":
                model = (one.get("message") or {}).get("model")
                if model and model != "<synthetic>":
                    found.models.add(model)
                if one.get("error"):
                    found.errors.append(str(one["error"]))
            if one.get("type") == "rate_limit_event":
                status = (one.get("rate_limit_info") or {}).get("status")
                found.limit = found.limit or status == "rejected"
            for block in cls._blocks(one):
                if block.get("type") == "tool_use":
                    data = block.get("input") or {}
                    open_calls[block.get("id")] = (block.get("name"), data.get("command") or json.dumps(data))  # fmt: skip
                elif block.get("type") == "tool_result" and block.get("tool_use_id") in open_calls:
                    content = block.get("content")
                    text = content if isinstance(content, str) else json.dumps(content)
                    call = open_calls[block["tool_use_id"]]
                    found.calls.append((*call, text, not block.get("is_error")))
            if one.get("type") == "result":
                results.append(one)
        for one in (r for text in sessions.values() for r in records(text or "")):
            if one.get("type") == "assistant" and one.get("effort"):
                found.efforts.add(one["effort"])
        # A command that ends in the background after the review starts another turn, with a result
        # of its own. Each has the usage of its turn, and all of their texts are the answer.
        texts = []
        for final in results:
            found.complete = True
            found.requests.append(usage.claude(final.get("usage") or {}))
            refused = [str(d)[:300] for d in final.get("permission_denials") or []]
            found.refused += [r for r in refused if r not in found.refused]
            if final.get("is_error"):
                found.errors.append(str(final.get("result") or final.get("subtype"))[:300])
            else:
                texts.append(str(final.get("result") or "").strip())
        found.text = "\n\n".join(t for t in texts if t)
        found.limit = found.limit or any(LIMIT.search(e.replace("_", " ")) for e in found.errors)
        return found


# --------------------------------------------------------------------------- #
# Antigravity CLI
# --------------------------------------------------------------------------- #

# `init` lists "view_file", but a call of it arrives at the hook as "read_file". "manage_task" is about
# commands that agy itself moved to the background.
AGY_TOOLS = ("run_command", "command_status", "send_command_input", "manage_task", "wait",
             "wait_5_seconds", "view_file", "read_file", "list_dir", "grep_search", "find_by_name",
             "codebase_search")  # fmt: skip
# agy lets a call through when its hook fails, so the shell answers "deny" in that case.
AGY_HOOK = """import json, sys
name = json.load(sys.stdin)["toolCall"]["name"]
ok = name in %r
print(json.dumps({"decision": "allow"} if ok else {"decision": "deny", "reason": "not available"}))
""" % (AGY_TOOLS,)


BY_HOOK = "tool call denied by pre-tool hook: not available"
OUTSIDE = re.compile(r"web|url|browser|mcp|subagent", re.I)
AGY_ENDED = re.compile(r"Command exited with code (-?\d+)\.\s*(?:Command output:\n)?")


class Agy:
    mode = "agy"
    env = {}

    @staticmethod
    def setup(base):
        """Its settings, in the home folder of the review."""
        home = os.path.join(base, "home", ".gemini")
        hook = os.path.join(home, "config", "hook.py")
        python = os.path.join(toolbox.tools(), "env", "bin", "python")
        deny = '{"decision": "deny", "reason": "not available"}'
        command = f"{python} -I {hook} 2>/dev/null || echo '{deny}'"
        files = {
            "antigravity-cli/settings.json": {
                "useG1Credits": False,
                "enableTelemetry": False,
                "enableTerminalSandbox": False,  # ours holds it
                "agentMode": "",
                "toolPermission": "request-review",
                "trustedWorkspaces": [os.path.join(base, "repo")],
                "permissions": {
                    "allow": ["command(*)", "read_file(*)"],
                    "deny": ["read_url(*)", "execute_url(*)", "mcp(*)", "write_file(*)"],
                },
            },
            "config/config.json": {"plugins": {"swarm": {"enabled": False}}},
            "config/hooks.json": {
                "tools": {
                    "PreToolUse": [
                        {"matcher": "*", "hooks": [{"type": "command", "command": command}]}
                    ]
                }
            },
        }
        for name, content in files.items():
            path = os.path.join(home, name)
            os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(content, fh)
        with open(hook, "w", encoding="utf-8") as fh:
            fh.write(AGY_HOOK)

    @staticmethod
    def argv(arm, base):
        return [
            toolbox.program("agy"), "--no-server", "--disable-slash-commands",
            "--input-format", "stream-json", "--output-format", "stream-json",
            "--model", f"{arm['model']}-{arm['effort']}",
        ]  # fmt: skip

    @staticmethod
    def message(text):
        return json.dumps({"event": "user", "message": {"content": text}}) + "\n"

    @staticmethod
    def watch(line):
        """A web call, or a subagent, that ended without a refusal."""
        for one in records(line):
            step = one.get("step_update") or {}
            if (step.get("subagent_info") or {}).get("subagents"):
                return "the model used a subagent"
            name, info = str(step.get("tool_name") or ""), step.get("tool_info") or {}
            error = info.get("error")
            refused = isinstance(error, dict) and error.get("message") == BY_HOOK
            if step.get("state") in ("DONE", "ERROR") and OUTSIDE.search(name) and not refused:
                return f"the model used {name}"  # an error of the call itself: it was sent
        return None

    @staticmethod
    def sessions(base):
        found = contain.names(base, "home/.gemini/antigravity-cli/log", ".log")
        return {name: contain.collect(base, name) for name in found}

    @staticmethod
    def read(stdout, sessions, last):
        found, final, begun = Found(), None, set()
        for one in records(stdout):
            start, step = one.get("init") or {}, one.get("step_update") or {}
            if one.get("event") == "init":
                found.tools = start.get("tools")
                # The effort is part of the name of the model.
                model, _, effort = str(start.get("model")).rpartition("-")
                found.models.add(model)
                found.efforts.add(effort)
            if OUTSIDE.search(str(step.get("tool_name") or "")):
                number = step.get("step_index")
                if number is None:
                    found.errors.append("a call to the web without a number")
                elif step.get("state") in ("DONE", "ERROR"):
                    begun.discard(number)  # `watch` has judged how it ended
                else:
                    begun.add(number)
            if step.get("step_type") == "tool" and step.get("state") in ("DONE", "ERROR"):
                info = step.get("tool_info") or {}
                data, error = info.get("parameters") or {}, info.get("error")
                said = str(info.get("output") or "") + (json.dumps(error) if error else "")
                # A command that failed is not an error of the tool; agy puts its exit code first.
                ended = AGY_ENDED.match(said)
                said = said[ended.end() :] if ended else said
                ok = not error and (not ended or ended.group(1) == "0")
                command = data.get("CommandLine") or json.dumps(data)
                found.calls.append((step.get("tool_name"), command, said, ok))
                if error and "not available" in said:
                    found.refused.append(f"{step.get('tool_name')}: {command}"[:300])
            if one.get("event") == "result":
                final = one.get("result") or {}
        if final:
            if final.get("usage"):
                found.requests.append(usage.agy(final["usage"]))
            if final.get("status") == "SUCCESS":
                found.complete, found.text = True, str(final.get("response") or "").strip()
            else:
                found.errors.append(str(final.get("error") or final.get("status"))[:300])
        if begun:
            found.errors.append("a call to the web without a known end")
        found.limit = any(LIMIT.search(e) for e in found.errors)
        return found


RUNNERS = {"codex": Codex, "claude": Claude, "agy": Agy}
